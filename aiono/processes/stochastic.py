"""Tier-1 online GPU stochastic, heavy-tail, event, and morphology root generators.

All nodes emit ``[B, C, H + L]`` latent signals (plus an optional default
``ChannelContract``) with analytical scaling (zero whole-window standardization),
fixed RNG consumption (no data-dependent retry loops), and full compatibility
with ``PackedMixtureNode``.

Design notes:
    - ``FFTArmaNode`` and ``TSINode`` draw from ideas in ``Abel-ai-lab/Simons``
      (``6e90b7ed``, Apache-2.0), replacing chunked ``exp/log`` scans with
      ``blelloch_affine_scan`` and oversampled 7-smooth FFT buffers.
    - ``SpikeEventNode`` is a clean-room implementation (no code copied from
      ``CauKerV2``) without global ``robust_normalize``.
    - ``CounterResetNode`` targets monotonic observability counters with resets,
      and ``AnalyticMorphPulseNode`` targets general multiphasic pulse
      morphology with zero real-ECG leakage.

Lean: ``lean/Aiono/Stochastic/Variance.lean``, ``lean/Aiono/GP/{Circulant,Sampling}.lean``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import torch
import torch.nn.functional as F

from ._scan import _autocast_device_type, _fp32_no_autocast, blelloch_affine_scan, parallel_markov_chain
from ._tier1_common import (
    emit_root_outputs,
    next_7_smooth,
    record_tier1_meta,
    sample_hermitian_unit_noise,
    sample_log_uniform_range,
    sample_normalized_probs,
    sample_uniform_range,
    validate_range,
    validate_tier1_dims,
    validate_unique_names,
)
from .gp import SpectralGPNode
from .graph import (
    PackedMixtureNode,
    ProcessNode,
    ProcessState,
    _HostProbsCache,
    _derive_host_seed_from_rng,
    _normalize_host_probs,
    _stable_name_salt,
)

SUPPORTED_HEAVY_TAILS: tuple[str, ...] = (
    "student_t",
    "levy",
    "pareto",
    "gamma",
    "poisson",
    "negbin",
    "intermittent",
)
SUPPORTED_STEP_MODES: tuple[str, ...] = ("step", "ramp", "plateau", "sigmoid")
DEFAULT_WAVE_MODES: tuple[str, ...] = ("sawtooth", "square", "triangle", "rhythm_mix")
SUPPORTED_WAVE_MODES: tuple[str, ...] = DEFAULT_WAVE_MODES + ("polyrhythm", "am_fm")


def _sample_standardized_student_t(
    shape: tuple[int, ...],
    df: torch.Tensor,
    *,
    rng: torch.Generator,
    device: torch.device,
    clip_abs: float | None = 30.0,
) -> torch.Tensor:
    """Sample approximately unit-variance Student-t innovations (requires ``df > 2``).

    When clipped to ``[-clip_abs, clip_abs]``, extreme low-``df`` values lose
    tail variance; ``GarchNode`` constrains ``df >= 2.5`` and uses ``clip_abs=30.0``.
    """
    z = torch.randn(shape, generator=rng, device=device, dtype=torch.float32)  # [*shape]
    conc = (0.5 * df).expand(shape).contiguous()  # [*shape]
    gamma_draw = torch._standard_gamma(conc, generator=rng).clamp(min=1e-6)  # [*shape]
    chi2 = 2.0 * gamma_draw  # [*shape]
    raw_t = z / torch.sqrt(chi2 / df)  # [*shape]
    scale = torch.sqrt((df - 2.0) / df)  # [*shape] or broadcast
    out = raw_t * scale  # [*shape]
    if clip_abs is not None:
        out = out.clamp(-clip_abs, clip_abs)
    return out


class FFTArmaNode(ProcessNode):
    """Strictly causal linear-convolution ARMA / SARIMA root emitting ``[B, C, H + L]``.

    Uses exact closed-form causal AR(2) conjugate-pole impulse responses and
    sparse seasonal AR impulse responses convolved linearly on zero-padded
    7-smooth FFT buffers (``conv_len >= 2 * (H + L)``) so circular wrap-around
    into ``[0, H + L)`` is mathematically impossible.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        ar_pairs: int = 2,
        ma_order: int = 2,
        ar_radius_range: tuple[float, float] = (0.2, 0.94),
        ma_coeff_std: float = 0.4,
        seasonal_prob: float = 0.35,
        seasonal_coeff_range: tuple[float, float] = (0.2, 0.75),
        seasonal_period_range: tuple[int, int] | None = None,
        diff_prob: float = 0.0,
        frac_diff_prob: float = 0.0,
        frac_diff_d_range: tuple[float, float] = (0.05, 0.90),
        real_pole_prob: float = 0.0,
        real_pole_range: tuple[float, float] = (-0.92, 0.95),
        seasonal_ma_prob: float = 0.0,
        seasonal_ma_coeff_range: tuple[float, float] = (-0.6, 0.6),
        fft_oversample: int = 2,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "FFTArmaNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        if ar_pairs < 0 or ma_order < 0:
            raise ValueError("ar_pairs and ma_order must be non-negative.")
        if fft_oversample < 2:
            raise ValueError(f"fft_oversample must be >= 2, got {fft_oversample}.")
        radius_low, radius_high = validate_range(
            ar_radius_range, name="ar_radius_range", positive=True
        )
        if radius_high >= 0.99:
            raise ValueError(f"ar_radius_range high must be < 0.99 for stationarity, got {radius_high}.")
        s_low, s_high = validate_range(
            seasonal_coeff_range, name="seasonal_coeff_range", positive=False
        )
        if s_high >= 0.95 or s_low <= -0.95:
            raise ValueError(
                f"seasonal_coeff_range must lie strictly inside (-0.95, 0.95), got {seasonal_coeff_range}."
            )
        for prob_name, prob_val in (
            ("seasonal_prob", seasonal_prob),
            ("diff_prob", diff_prob),
            ("frac_diff_prob", frac_diff_prob),
            ("real_pole_prob", real_pole_prob),
            ("seasonal_ma_prob", seasonal_ma_prob),
        ):
            if not (0.0 <= float(prob_val) <= 1.0):
                raise ValueError(f"{prob_name} must lie in [0, 1], got {prob_val}.")
        fd_lo, fd_hi = validate_range(frac_diff_d_range, name="frac_diff_d_range", positive=True)
        if fd_hi >= 1.0:
            raise ValueError(
                f"frac_diff_d_range must lie strictly inside (0, 1), got {frac_diff_d_range}."
            )
        rp_lo, rp_hi = validate_range(real_pole_range, name="real_pole_range", positive=False)
        if rp_lo <= -1.0 or rp_hi >= 1.0:
            raise ValueError(
                f"real_pole_range must lie strictly inside (-1, 1), got {real_pole_range}."
            )
        sma_lo, sma_hi = validate_range(
            seasonal_ma_coeff_range, name="seasonal_ma_coeff_range", positive=False
        )
        if sma_lo <= -1.0 or sma_hi >= 1.0:
            raise ValueError(
                f"seasonal_ma_coeff_range must lie strictly inside (-1, 1), got {seasonal_ma_coeff_range}."
            )
        if seasonal_period_range is None:
            max_period = max(4, min(64, seq_len // 4))
            period_bounds = (4, max_period)
        else:
            period_bounds = (int(seasonal_period_range[0]), int(seasonal_period_range[1]))
            if period_bounds[0] < 2 or period_bounds[1] < period_bounds[0]:
                raise ValueError(f"Invalid seasonal_period_range {seasonal_period_range}.")

        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.ar_pairs = ar_pairs
        self.ma_order = ma_order
        self.ar_radius_range = (radius_low, radius_high)
        self.ma_coeff_std = float(ma_coeff_std)
        self.seasonal_prob = float(seasonal_prob)
        self.seasonal_coeff_range = (s_low, s_high)
        self.seasonal_period_range = period_bounds
        self.diff_prob = float(diff_prob)
        self.frac_diff_prob = float(frac_diff_prob)
        self.frac_diff_d_range = (fd_lo, fd_hi)
        self.real_pole_prob = float(real_pole_prob)
        self.real_pole_range = (rp_lo, rp_hi)
        self.seasonal_ma_prob = float(seasonal_ma_prob)
        self.seasonal_ma_coeff_range = (sma_lo, sma_hi)
        self.fft_len = next_7_smooth(max(fft_oversample * total_len, 64))
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

        self.register_buffer("time_idx", torch.arange(total_len, dtype=torch.int64))

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Sample strictly causal ARMA/SARIMA series with analytical IR variance scaling."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        shape_bcl = (batch_size, self.channels, self.total_len)

        with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
            cur = torch.randn(shape_bcl, generator=rng, device=device, dtype=torch.float32)  # [B, C, H + L]
            ir_accum = torch.zeros(shape_bcl, device=device, dtype=torch.float32)  # [B, C, H + L]
            ir_accum[:, :, 0] = 1.0

            lags_k = self.time_idx.to(device=device, dtype=torch.float32)[None, None, :]  # [1, 1, H + L]
            for _ in range(self.ar_pairs):
                radius = sample_uniform_range(
                    self.ar_radius_range, shape_bc, rng=rng, device=device
                )[:, :, None]  # [B, C, 1]
                angle = sample_uniform_range(
                    (0.08, math.pi - 0.08), shape_bc, rng=rng, device=device
                )[:, :, None]  # [B, C, 1]
                # Exact closed-form causal impulse response for (1 - 2r cos(theta) z^-1 + r^2 z^-2)^-1.
                h_pair = radius.pow(lags_k) * (
                    torch.sin((lags_k + 1.0) * angle) / torch.sin(angle).clamp(min=1e-4)
                )  # [B, C, H + L]
                h_fft = torch.fft.rfft(h_pair, n=self.fft_len, dim=-1)  # [B, C, F]
                cur = torch.fft.irfft(
                    torch.fft.rfft(cur, n=self.fft_len, dim=-1) * h_fft,
                    n=self.fft_len,
                    dim=-1,
                )[:, :, : self.total_len]
                ir_accum = torch.fft.irfft(
                    torch.fft.rfft(ir_accum, n=self.fft_len, dim=-1) * h_fft,
                    n=self.fft_len,
                    dim=-1,
                )[:, :, : self.total_len]

            s_on = (
                torch.rand(shape_bc, generator=rng, device=device) < self.seasonal_prob
            ).to(dtype=torch.float32)  # [B, C]
            s_coeff = (
                sample_uniform_range(self.seasonal_coeff_range, shape_bc, rng=rng, device=device)
                * s_on
            )[:, :, None]  # [B, C, 1]
            s_period = torch.randint(
                self.seasonal_period_range[0],
                self.seasonal_period_range[1] + 1,
                shape_bc,
                generator=rng,
                device=device,
                dtype=torch.int64,
            )[:, :, None]  # [B, C, 1]
            max_m = math.ceil(self.total_len / self.seasonal_period_range[0])
            m_idx = torch.arange(max_m, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, M]
            pos = m_idx * s_period  # [B, C, M]
            valid_m = (pos < self.total_len) & ((m_idx == 0) | s_on[:, :, None].bool())  # [B, C, M]
            safe_pos = torch.where(valid_m, pos, torch.zeros_like(pos))
            seas_vals = torch.where(
                valid_m,
                s_coeff.pow(m_idx.to(dtype=torch.float32)),
                torch.zeros((*shape_bc, max_m), device=device, dtype=torch.float32),
            )  # [B, C, M]
            h_seas = torch.zeros(shape_bcl, device=device, dtype=torch.float32)  # [B, C, H + L]
            h_seas.scatter_add_(dim=-1, index=safe_pos, src=seas_vals)
            hs_fft = torch.fft.rfft(h_seas, n=self.fft_len, dim=-1)  # [B, C, F]
            cur = torch.fft.irfft(
                torch.fft.rfft(cur, n=self.fft_len, dim=-1) * hs_fft,
                n=self.fft_len,
                dim=-1,
            )[:, :, : self.total_len]
            ir_accum = torch.fft.irfft(
                torch.fft.rfft(ir_accum, n=self.fft_len, dim=-1) * hs_fft,
                n=self.fft_len,
                dim=-1,
            )[:, :, : self.total_len]

            if self.ma_order > 0 and self.ma_coeff_std > 0.0:
                cur_ma = cur
                ir_ma = ir_accum
                for lag_idx in range(1, self.ma_order + 1):
                    coeff = (
                        torch.randn(shape_bc, generator=rng, device=device, dtype=torch.float32)
                        * self.ma_coeff_std
                    )[:, :, None]  # [B, C, 1]
                    if lag_idx < self.total_len:
                        cur_ma = cur_ma + coeff * F.pad(cur[:, :, :-lag_idx], (lag_idx, 0))
                        ir_ma = ir_ma + coeff * F.pad(ir_accum[:, :, :-lag_idx], (lag_idx, 0))
                cur = cur_ma
                ir_accum = ir_ma

            extra_arma_meta: dict[str, Any] = {}
            if self.real_pole_prob > 0.0:
                pole_on = torch.rand(shape_bc, generator=rng, device=device) < self.real_pole_prob  # [B, C]
                pole_phi = (
                    sample_uniform_range(self.real_pole_range, shape_bc, rng=rng, device=device)
                    * pole_on.to(dtype=torch.float32)
                )  # [B, C]
                pole_a = pole_phi[:, :, None].expand(shape_bcl)  # [B, C, H + L]
                cur = blelloch_affine_scan(pole_a, cur, use_float64=True)
                ir_accum = blelloch_affine_scan(pole_a, ir_accum, use_float64=True)
                extra_arma_meta["real_pole_phi"] = pole_phi

            if self.seasonal_ma_prob > 0.0:
                sma_on = torch.rand(shape_bc, generator=rng, device=device) < self.seasonal_ma_prob  # [B, C]
                sma_coeff = (
                    sample_uniform_range(
                        self.seasonal_ma_coeff_range, shape_bc, rng=rng, device=device
                    )
                    * sma_on.to(dtype=torch.float32)
                )  # [B, C]
                t_idx_i64 = self.time_idx.to(device=device, dtype=torch.int64)[None, None, :]  # [1, 1, H + L]
                lag_pos = t_idx_i64 - s_period  # [B, C, H + L]
                valid_lag = lag_pos >= 0  # [B, C, H + L]
                safe_lag = lag_pos.clamp(min=0)  # [B, C, H + L]
                cur_shift = torch.where(
                    valid_lag, torch.gather(cur, dim=-1, index=safe_lag), torch.zeros_like(cur)
                )
                ir_shift = torch.where(
                    valid_lag,
                    torch.gather(ir_accum, dim=-1, index=safe_lag),
                    torch.zeros_like(ir_accum),
                )
                cur = cur + sma_coeff[:, :, None] * cur_shift
                ir_accum = ir_accum + sma_coeff[:, :, None] * ir_shift
                extra_arma_meta["seasonal_ma_coeff"] = sma_coeff

            frac_on: torch.Tensor | None = None
            if self.frac_diff_prob > 0.0:
                frac_on = (
                    torch.rand(shape_bc, generator=rng, device=device) < self.frac_diff_prob
                )  # [B, C]
                frac_d = sample_uniform_range(
                    self.frac_diff_d_range, shape_bc, rng=rng, device=device
                )  # [B, C]
                # Guard inactive entries away from 0 to avoid lgamma(0) -> NaN.
                d_safe = torch.where(
                    frac_on, frac_d, torch.full_like(frac_d, 0.5)
                ).to(dtype=torch.float64)[:, :, None]  # [B, C, 1]
                k_f64 = self.time_idx.to(device=device, dtype=torch.float64)[None, None, :]  # [1, 1, H + L]
                h_frac = torch.exp(
                    torch.lgamma(k_f64 + d_safe) - torch.lgamma(d_safe) - torch.lgamma(k_f64 + 1.0)
                )  # [B, C, H + L]
                h_frac[:, :, 0] = 1.0
                hf_fft = torch.fft.rfft(h_frac, n=self.fft_len, dim=-1)  # [B, C, F]
                cur_frac = torch.fft.irfft(
                    torch.fft.rfft(cur.to(dtype=torch.float64), n=self.fft_len, dim=-1) * hf_fft,
                    n=self.fft_len,
                    dim=-1,
                )[:, :, : self.total_len].to(dtype=torch.float32)
                ir_frac = torch.fft.irfft(
                    torch.fft.rfft(ir_accum.to(dtype=torch.float64), n=self.fft_len, dim=-1)
                    * hf_fft,
                    n=self.fft_len,
                    dim=-1,
                )[:, :, : self.total_len].to(dtype=torch.float32)
                cur = torch.where(frac_on[:, :, None], cur_frac, cur)
                ir_accum = torch.where(frac_on[:, :, None], ir_frac, ir_accum)
                extra_arma_meta["frac_diff_active"] = frac_on
                extra_arma_meta["frac_diff_d"] = torch.where(
                    frac_on, frac_d, torch.zeros_like(frac_d)
                )

            # Single unified finite-horizon causal IR norm across all enabled factors.
            ir_norm = ir_accum.square().sum(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)  # [B, C, 1]
            signal = cur / ir_norm  # [B, C, H + L]

            if self.diff_prob > 0.0:
                integrate_mask = (
                    torch.rand(shape_bc, generator=rng, device=device) < self.diff_prob
                )  # [B, C]
                if frac_on is not None:
                    integrate_mask = integrate_mask & ~frac_on
                integrated = torch.cumsum(signal, dim=-1) / math.sqrt(float(max(self.seq_len, 1)))  # [B, C, H + L]
                signal = torch.where(integrate_mask[:, :, None], integrated, signal)

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        arma_payload: dict[str, Any] = {
            "ar_pairs": self.ar_pairs,
            "ma_order": self.ma_order,
            "seasonal_period": s_period.squeeze(-1),
            "history_len": self.history_len,
            "seq_len": self.seq_len,
        }
        arma_payload.update(extra_arma_meta)
        record_tier1_meta(state, node_key=self.node_name, payload=arma_payload)
        return state


class TSINode(ProcessNode):
    """Fast O(T) additive/multiplicative Trend + Seasonality + Irregularity root."""

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        multiplicative_prob: float = 0.35,
        ar_phi_range: tuple[float, float] = (0.3, 0.92),
        num_harmonics: int = 3,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "TSINode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        if not (0.0 <= float(multiplicative_prob) <= 1.0):
            raise ValueError("multiplicative_prob must lie in [0, 1].")
        if num_harmonics < 0:
            raise ValueError(f"num_harmonics must be non-negative, got {num_harmonics}.")
        phi_low, phi_high = validate_range(ar_phi_range, name="ar_phi_range", positive=False)
        if phi_low <= -1.0 or phi_high >= 1.0:
            raise ValueError(f"ar_phi_range must lie strictly inside (-1, 1), got {ar_phi_range}.")
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.multiplicative_prob = float(multiplicative_prob)
        self.ar_phi_range = (phi_low, phi_high)
        self.num_harmonics = num_harmonics
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

        t_idx = torch.arange(total_len, dtype=torch.int64)  # [H + L]
        t_rel = (t_idx.to(dtype=torch.float32) - float(history_len)) / float(max(seq_len, 1))  # [H + L]
        self.register_buffer("time_idx", t_idx)
        self.register_buffer("time_rel", t_rel)

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` Trend + Seasonality + Irregularity signals."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        t_rel = self.time_rel.to(device=device, dtype=torch.float32)[None, None, :]  # [1, 1, H + L]
        t_f64 = self.time_idx.to(device=device, dtype=torch.float64)[None, None, :]  # [1, 1, H + L]

        slope = torch.randn(shape_bc, generator=rng, device=device) * 0.8  # [B, C]
        quad = torch.randn(shape_bc, generator=rng, device=device) * 0.3  # [B, C]
        offset = torch.randn(shape_bc, generator=rng, device=device) * 0.3  # [B, C]
        trend = offset[:, :, None] + slope[:, :, None] * t_rel + quad[:, :, None] * (t_rel * t_rel)  # [B, C, H + L]

        seasonal = torch.zeros(
            (batch_size, self.channels, self.total_len), device=device, dtype=torch.float32
        )  # [B, C, H + L]
        amp_scale = 1.0 / math.sqrt(float(max(self.num_harmonics, 1)))
        for _ in range(self.num_harmonics):
            period = sample_log_uniform_range(
                (10.0, float(max(24, self.seq_len // 2))),
                shape_bc,
                rng=rng,
                device=device,
            )[:, :, None]  # [B, C, 1]
            phase = sample_uniform_range(
                (0.0, 2.0 * math.pi), shape_bc, rng=rng, device=device
            )[:, :, None]  # [B, C, 1]
            amp = sample_uniform_range((0.2, 0.9), shape_bc, rng=rng, device=device)[:, :, None]  # [B, C, 1]
            frac = torch.remainder(t_f64 / period.to(dtype=torch.float64), 1.0)  # [B, C, H + L]
            angle = (2.0 * math.pi * frac).to(dtype=torch.float32) + phase  # [B, C, H + L]
            seasonal = seasonal + (amp * amp_scale) * torch.sin(angle)

        phi = sample_uniform_range(self.ar_phi_range, shape_bc, rng=rng, device=device)  # [B, C]
        innov_std = torch.sqrt((1.0 - phi * phi).clamp(min=1e-4)) * 0.35  # [B, C]
        eps = torch.randn(
            (batch_size, self.channels, self.total_len), generator=rng, device=device
        ) * innov_std[:, :, None]  # [B, C, H + L]
        coeff_a = phi[:, :, None].expand_as(eps)  # [B, C, H + L]
        irregular = blelloch_affine_scan(coeff_a, eps)  # [B, C, H + L]

        additive = trend + seasonal + irregular  # [B, C, H + L]
        multiplicative = (1.0 + 0.35 * torch.tanh(trend)) * (seasonal + irregular)  # [B, C, H + L]
        mult_mask = (
            torch.rand(shape_bc, generator=rng, device=device) < self.multiplicative_prob
        )[:, :, None]  # [B, C, 1]
        signal = torch.where(mult_mask, multiplicative, additive)  # [B, C, H + L]

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"history_len": self.history_len, "seq_len": self.seq_len},
        )
        return state


class RegimeOUNode(ProcessNode):
    """Regime-switching Ornstein-Uhlenbeck SDE via parallel Markov & affine scans."""

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        num_regimes: int = 2,
        dt: float = 1.0,
        theta_range: tuple[float, float] = (0.03, 0.45),
        mu_std: float = 1.0,
        sigma_range: tuple[float, float] = (0.2, 1.0),
        stay_prob_range: tuple[float, float] = (0.94, 0.995),
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "RegimeOUNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        if num_regimes < 2:
            raise ValueError(f"num_regimes must be >= 2, got {num_regimes}.")
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}.")
        stay_low, stay_high = validate_range(stay_prob_range, name="stay_prob_range", positive=True)
        if stay_high >= 1.0:
            raise ValueError(f"stay_prob_range high must be < 1.0, got {stay_high}.")

        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.num_regimes = num_regimes
        self.dt = float(dt)
        self.theta_range = validate_range(theta_range, name="theta_range", positive=True)
        self.mu_std = float(mu_std)
        self.sigma_range = validate_range(sigma_range, name="sigma_range", positive=True)
        self.stay_prob_range = (stay_low, stay_high)
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` regime-switching OU paths."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        r_count = self.num_regimes

        stay_prob = sample_uniform_range(
            self.stay_prob_range, (*shape_bc, r_count), rng=rng, device=device
        )  # [B, C, R]
        off_prob = (1.0 - stay_prob) / float(r_count - 1)  # [B, C, R]
        eye = torch.eye(r_count, device=device, dtype=torch.bool)[None, None, :, :]  # [1, 1, R, R]
        trans = torch.where(eye, stay_prob[..., None], off_prob[..., None])  # [B, C, R, R]
        init_state = torch.randint(
            0, r_count, shape_bc, generator=rng, device=device, dtype=torch.int64
        )  # [B, C]
        regimes = parallel_markov_chain(trans, init_state, self.total_len, rng=rng)  # [B, C, H + L]

        theta_r = sample_log_uniform_range(
            self.theta_range, (*shape_bc, r_count), rng=rng, device=device
        )  # [B, C, R]
        mu_r = (
            torch.randn((*shape_bc, r_count), generator=rng, device=device, dtype=torch.float32)
            * self.mu_std
        )  # [B, C, R]
        sigma_r = sample_uniform_range(
            self.sigma_range, (*shape_bc, r_count), rng=rng, device=device
        )  # [B, C, R]

        theta_t = torch.gather(theta_r, dim=-1, index=regimes)  # [B, C, H + L]
        mu_t = torch.gather(mu_r, dim=-1, index=regimes)  # [B, C, H + L]
        sigma_t = torch.gather(sigma_r, dim=-1, index=regimes)  # [B, C, H + L]

        coeff_a = torch.exp(-theta_t * self.dt)  # [B, C, H + L]
        one_minus_a = -torch.expm1(-theta_t * self.dt)  # [B, C, H + L]
        one_minus_a2 = -torch.expm1(-2.0 * theta_t * self.dt)  # [B, C, H + L]
        exact_std = sigma_t * torch.sqrt(one_minus_a2 / (2.0 * theta_t))  # [B, C, H + L]
        noise = torch.randn(
            (batch_size, self.channels, self.total_len), generator=rng, device=device
        )  # [B, C, H + L]
        bias_b = mu_t * one_minus_a + exact_std * noise  # [B, C, H + L]
        init_mu = torch.gather(mu_r, dim=-1, index=init_state[..., None]).squeeze(-1)  # [B, C]
        init_var = (
            torch.gather(sigma_r, dim=-1, index=init_state[..., None]).squeeze(-1).square()
            / (2.0 * torch.gather(theta_r, dim=-1, index=init_state[..., None]).squeeze(-1))
        )  # [B, C]
        y0 = init_mu + torch.sqrt(init_var) * torch.randn(
            shape_bc, generator=rng, device=device
        )  # [B, C]
        signal = blelloch_affine_scan(coeff_a, bias_b, y0=y0)  # [B, C, H + L]

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={
                "theta": theta_r,
                "mu": mu_r,
                "sigma": sigma_r,
                "stay_prob": stay_prob,
                "history_len": self.history_len,
                "seq_len": self.seq_len,
            },
        )
        return state


class GarchNode(ProcessNode):
    """GARCH(1,1) & GJR-GARCH volatility clustering root via ``blelloch_affine_scan``."""

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        persistence_range: tuple[float, float] = (0.55, 0.97),
        gjr_prob: float = 0.5,
        student_t_prob: float = 0.5,
        df_range: tuple[float, float] = (3.5, 10.0),
        target_std_range: tuple[float, float] = (0.7, 1.3),
        integrate_prob: float = 0.0,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "GarchNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        pers_low, pers_high = validate_range(persistence_range, name="persistence_range", positive=True)
        if pers_high >= 0.995:
            raise ValueError(f"persistence_range high must be < 0.995, got {pers_high}.")
        df_low, df_high = validate_range(df_range, name="df_range", positive=True)
        if df_low < 2.5:
            raise ValueError(
                f"df_range low must be >= 2.5 for stable variance targeting, got {df_low}."
            )
        for name, val in (
            ("gjr_prob", gjr_prob),
            ("student_t_prob", student_t_prob),
            ("integrate_prob", integrate_prob),
        ):
            if not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"{name} must lie in [0, 1], got {val}.")

        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.persistence_range = (pers_low, pers_high)
        self.gjr_prob = float(gjr_prob)
        self.student_t_prob = float(student_t_prob)
        self.df_range = (df_low, df_high)
        self.target_std_range = validate_range(
            target_std_range, name="target_std_range", positive=True
        )
        self.integrate_prob = float(integrate_prob)
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Solve ``h_t = omega + (alpha + gamma * I[z_{t-1}<0]) z_{t-1}^2 h_{t-1} + beta h_{t-1}``."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        shape_bcl = (batch_size, self.channels, self.total_len)

        rho = sample_uniform_range(self.persistence_range, shape_bc, rng=rng, device=device)  # [B, C]
        alpha_frac = sample_uniform_range((0.05, 0.25), shape_bc, rng=rng, device=device)  # [B, C]
        gjr_on = (
            torch.rand(shape_bc, generator=rng, device=device) < self.gjr_prob
        ).to(dtype=torch.float32)  # [B, C]
        gamma_half_frac = (
            sample_uniform_range((0.02, 0.15), shape_bc, rng=rng, device=device) * gjr_on
        )  # [B, C]
        alpha = rho * alpha_frac  # [B, C]
        gamma = 2.0 * rho * gamma_half_frac  # [B, C]
        beta = rho - alpha - 0.5 * gamma  # [B, C]
        target_var = sample_uniform_range(
            self.target_std_range, shape_bc, rng=rng, device=device
        ).square()  # [B, C]
        omega = target_var * (1.0 - rho)  # [B, C]

        gauss_z = torch.randn(shape_bcl, generator=rng, device=device, dtype=torch.float32)  # [B, C, H + L]
        df = sample_uniform_range(self.df_range, shape_bc, rng=rng, device=device)  # [B, C]
        if self.student_t_prob > 0.0:
            stud_z = _sample_standardized_student_t(
                shape_bcl, df[:, :, None], rng=rng, device=device, clip_abs=30.0
            )  # [B, C, H + L]
            use_t = (
                torch.rand(shape_bc, generator=rng, device=device) < self.student_t_prob
            )[:, :, None]  # [B, C, 1]
            innovations = torch.where(use_t, stud_z, gauss_z)  # [B, C, H + L]
        else:
            innovations = gauss_z

        prev_z = torch.cat(
            [
                torch.zeros((*shape_bc, 1), device=device, dtype=torch.float32),
                innovations[:, :, :-1],
            ],
            dim=-1,
        )  # [B, C, H + L]
        prev_z_sq = prev_z * prev_z  # [B, C, H + L]
        neg_ind = (prev_z < 0.0).to(dtype=torch.float32)  # [B, C, H + L]
        coeff_a = (
            (alpha[:, :, None] + gamma[:, :, None] * neg_ind) * prev_z_sq + beta[:, :, None]
        )  # [B, C, H + L]
        bias_b = omega[:, :, None].expand(shape_bcl).contiguous()  # [B, C, H + L]
        # Start at stationary unconditional variance target_var.
        coeff_a = coeff_a.clone()
        coeff_a[:, :, 0] = 0.0
        bias_b = bias_b.clone()
        bias_b[:, :, 0] = target_var

        # Use float64 scan so bursts of heavy-tailed shocks never overflow float32.
        cond_var = blelloch_affine_scan(coeff_a, bias_b, use_float64=True)  # [B, C, H + L]
        cond_std = torch.sqrt(cond_var.clamp(min=1e-8, max=1e8))  # [B, C, H + L]
        signal = cond_std * innovations  # [B, C, H + L]

        if self.integrate_prob > 0.0:
            int_mask = (
                torch.rand(shape_bc, generator=rng, device=device) < self.integrate_prob
            )[:, :, None]  # [B, C, 1]
            integrated = torch.cumsum(signal, dim=-1) / math.sqrt(float(max(self.seq_len, 1)))  # [B, C, H + L]
            signal = torch.where(int_mask, integrated, signal)

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={
                "alpha": alpha,
                "gamma": gamma,
                "beta": beta,
                "omega": omega,
                "history_len": self.history_len,
                "seq_len": self.seq_len,
            },
        )
        return state


class StochasticVolNode(ProcessNode):
    """Log-AR stochastic volatility / EGARCH root via ``blelloch_affine_scan``."""

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        phi_range: tuple[float, float] = (0.75, 0.98),
        sigma_eta_range: tuple[float, float] = (0.1, 0.45),
        egarch_prob: float = 0.4,
        leverage_range: tuple[float, float] = (-0.35, -0.05),
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "StochasticVolNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        phi_low, phi_high = validate_range(phi_range, name="phi_range", positive=True)
        if phi_high >= 0.999:
            raise ValueError(f"phi_range high must be < 0.999, got {phi_high}.")
        if not (0.0 <= float(egarch_prob) <= 1.0):
            raise ValueError("egarch_prob must lie in [0, 1].")
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.phi_range = (phi_low, phi_high)
        self.sigma_eta_range = validate_range(sigma_eta_range, name="sigma_eta_range", positive=True)
        self.egarch_prob = float(egarch_prob)
        self.leverage_range = validate_range(leverage_range, name="leverage_range", positive=False)
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` log-AR SV / EGARCH returns with analytical variance."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        shape_bcl = (batch_size, self.channels, self.total_len)

        phi = sample_uniform_range(self.phi_range, shape_bc, rng=rng, device=device)  # [B, C]
        sigma_eta = sample_uniform_range(
            self.sigma_eta_range, shape_bc, rng=rng, device=device
        )  # [B, C]
        lev_on = (
            torch.rand(shape_bc, generator=rng, device=device) < self.egarch_prob
        ).to(dtype=torch.float32)  # [B, C]
        leverage = (
            sample_uniform_range(self.leverage_range, shape_bc, rng=rng, device=device) * lev_on
        )  # [B, C]

        # Include EGARCH forcing variance: Var(0.25*(|z|-sqrt(2/pi)) + leverage*z)
        # = 0.0625*(1 - 2/pi) + leverage^2 (|z| and z are uncorrelated for symmetric z).
        egarch_var = lev_on * (0.0625 * (1.0 - 2.0 / math.pi) + leverage.square())  # [B, C]
        stat_var = (sigma_eta.square() + egarch_var) / (1.0 - phi.square()).clamp(min=1e-4)  # [B, C]
        mu = -0.5 * stat_var  # [B, C] (so E[exp(log_var)] ~= 1 analytically)

        z = torch.randn(shape_bcl, generator=rng, device=device, dtype=torch.float32)  # [B, C, H + L]
        eta = torch.randn(shape_bcl, generator=rng, device=device, dtype=torch.float32)  # [B, C, H + L]
        # Draw a stationary pre-sample innovation so t=0 has exact zero-mean EGARCH forcing
        # and matching stationary variance even when history_len == 0.
        z_prev0 = torch.randn((*shape_bc, 1), generator=rng, device=device, dtype=torch.float32)  # [B, C, 1]
        prev_z = torch.cat([z_prev0, z[:, :, :-1]], dim=-1)  # [B, C, H + L]
        # E[|N(0,1)|] = sqrt(2 / pi)
        egarch_shock = (
            0.25 * (prev_z.abs() - math.sqrt(2.0 / math.pi)) + leverage[:, :, None] * prev_z
        ) * lev_on[:, :, None]  # [B, C, H + L]
        forcing = mu[:, :, None] * (1.0 - phi[:, :, None]) + sigma_eta[:, :, None] * eta + egarch_shock  # [B, C, H + L]
        y0 = mu + torch.sqrt(stat_var) * torch.randn(shape_bc, generator=rng, device=device)  # [B, C]
        log_var = blelloch_affine_scan(phi[:, :, None].expand(shape_bcl), forcing, y0=y0)  # [B, C, H + L]
        signal = torch.exp(0.5 * log_var.clamp(-10.0, 10.0)) * z  # [B, C, H + L]

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"phi": phi, "sigma_eta": sigma_eta, "leverage": leverage},
        )
        return state


class AdditiveETSNode(ProcessNode):
    """Custom damped additive level-trend-seasonal state-space root.

    Uses a damped level multiplier (``0.995``), damped trend, independent
    damped seasonal innovations, and additive observation noise solved in
    parallel via ``blelloch_affine_scan`` (not textbook Holt-Winters ETS).
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        seasonal_period: int = 24,
        seasonal_period_range: tuple[int, int] | None = None,
        alpha_range: tuple[float, float] = (0.05, 0.35),
        beta_range: tuple[float, float] = (0.005, 0.05),
        gamma_range: tuple[float, float] = (0.02, 0.2),
        damping_range: tuple[float, float] = (0.85, 0.98),
        seasonal_damping_range: tuple[float, float] = (0.88, 0.99),
        secondary_seasonal_period_range: tuple[int, int] | None = None,
        secondary_gamma_range: tuple[float, float] = (0.02, 0.20),
        multiplicative_prob: float = 0.0,
        log_clamp_abs: float = 4.0,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "AdditiveETSNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        if seasonal_period < 2:
            raise ValueError(f"seasonal_period must be >= 2, got {seasonal_period}.")

        def _validate_period_range(
            raw_range: tuple[int, int] | None, *, name: str
        ) -> tuple[int, int] | None:
            if raw_range is None:
                return None
            if len(raw_range) != 2:
                raise ValueError(f"{name} must be a 2-tuple (low, high), got {raw_range!r}.")
            p_lo, p_hi = raw_range
            if (
                isinstance(p_lo, bool)
                or isinstance(p_hi, bool)
                or not isinstance(p_lo, int)
                or not isinstance(p_hi, int)
            ):
                raise TypeError(f"{name} entries must be ints.")
            if p_lo < 2 or p_hi < p_lo:
                raise ValueError(f"{name} must satisfy 2 <= low <= high, got {raw_range!r}.")
            return (p_lo, p_hi)

        resolved_period_range = _validate_period_range(
            seasonal_period_range, name="seasonal_period_range"
        )
        resolved_secondary_range = _validate_period_range(
            secondary_seasonal_period_range, name="secondary_seasonal_period_range"
        )
        if not (0.0 <= float(multiplicative_prob) <= 1.0):
            raise ValueError(
                f"multiplicative_prob must lie in [0, 1], got {multiplicative_prob}."
            )
        if float(log_clamp_abs) <= 0.0 or not math.isfinite(float(log_clamp_abs)):
            raise ValueError(f"log_clamp_abs must be finite and positive, got {log_clamp_abs}.")
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.seasonal_period = seasonal_period
        self.seasonal_period_range = resolved_period_range
        self.secondary_seasonal_period_range = resolved_secondary_range
        self.alpha_range = validate_range(alpha_range, name="alpha_range", positive=True)
        self.beta_range = validate_range(beta_range, name="beta_range", positive=True)
        self.gamma_range = validate_range(gamma_range, name="gamma_range", positive=True)
        self.secondary_gamma_range = validate_range(
            secondary_gamma_range, name="secondary_gamma_range", positive=True
        )
        d_low, d_high = validate_range(damping_range, name="damping_range", positive=True)
        sd_low, sd_high = validate_range(
            seasonal_damping_range, name="seasonal_damping_range", positive=True
        )
        if d_high >= 1.0 or sd_high >= 1.0:
            raise ValueError("damping_range and seasonal_damping_range high must be < 1.0.")
        self.damping_range = (d_low, d_high)
        self.seasonal_damping_range = (sd_low, sd_high)
        self.multiplicative_prob = float(multiplicative_prob)
        self.log_clamp_abs = float(log_clamp_abs)
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

    def _sample_strided_seasonal(
        self,
        *,
        period_range: tuple[int, int],
        gamma: torch.Tensor,
        phi_s: torch.Tensor,
        eps_s: torch.Tensor,
        shape_bc: tuple[int, int],
        shape_bcl: tuple[int, int, int],
        rng: torch.Generator,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact strided doubling scan for per-(b, c) seasonal periods."""
        p_lo, p_hi = period_range
        periods = torch.randint(
            p_lo, p_hi + 1, shape_bc, generator=rng, device=device, dtype=torch.int64
        )  # [B, C]
        s_init_full = torch.randn(shape_bcl, generator=rng, device=device) * 0.5  # [B, C, H + L]
        t_idx = torch.arange(self.total_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, H + L]
        u_in = gamma[:, :, None] * eps_s  # [B, C, H + L]
        seasonal = torch.where(
            t_idx < periods[:, :, None],
            phi_s[:, :, None] * s_init_full + u_in,
            u_in,
        )  # [B, C, H + L]
        shift_step = 0
        while (p_lo << shift_step) < self.total_len:
            lag = (periods << shift_step)[:, :, None]  # [B, C, 1]
            has_prev = t_idx >= lag  # [B, C, H + L]
            src_idx = (t_idx - lag).clamp(min=0)  # [B, C, H + L]
            prev_val = torch.gather(seasonal, dim=-1, index=src_idx)  # [B, C, H + L]
            a_pow = phi_s.pow(float(1 << shift_step))[:, :, None]  # [B, C, 1]
            seasonal = torch.where(has_prev, seasonal + a_pow * prev_val, seasonal)
            shift_step += 1
        return seasonal, periods

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Solve damped level, trend, and seasonal state equations via parallel scans."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        shape_bcl = (batch_size, self.channels, self.total_len)

        alpha = sample_uniform_range(self.alpha_range, shape_bc, rng=rng, device=device)  # [B, C]
        beta = sample_uniform_range(self.beta_range, shape_bc, rng=rng, device=device)  # [B, C]
        gamma = sample_uniform_range(self.gamma_range, shape_bc, rng=rng, device=device)  # [B, C]
        phi = sample_uniform_range(self.damping_range, shape_bc, rng=rng, device=device)  # [B, C]
        phi_s = sample_uniform_range(
            self.seasonal_damping_range, shape_bc, rng=rng, device=device
        )  # [B, C]

        eps = torch.randn(shape_bcl, generator=rng, device=device, dtype=torch.float32)  # [B, C, H + L]
        eps_s = torch.randn(shape_bcl, generator=rng, device=device, dtype=torch.float32)  # [B, C, H + L]

        trend = blelloch_affine_scan(
            phi[:, :, None].expand(shape_bcl),
            beta[:, :, None] * eps,
        )  # [B, C, H + L]
        prev_trend = torch.cat(
            [torch.zeros((*shape_bc, 1), device=device), trend[:, :, :-1]],
            dim=-1,
        )  # [B, C, H + L]
        level_step = phi[:, :, None] * prev_trend + alpha[:, :, None] * eps  # [B, C, H + L]
        level = blelloch_affine_scan(
            torch.full(shape_bcl, 0.995, device=device, dtype=torch.float32),
            level_step,
        )  # [B, C, H + L]

        if self.seasonal_period_range is None:
            period = self.seasonal_period
            num_blocks = math.ceil(self.total_len / period)
            padded_len = num_blocks * period
            s_in = F.pad(gamma[:, :, None] * eps_s, (0, padded_len - self.total_len))  # [B, C, K * m]
            # Permute to [B, C, m, K] so the associative scan strides cleanly by seasonal period m.
            s_grid = s_in.view(batch_size, self.channels, num_blocks, period).permute(0, 1, 3, 2)  # [B, C, m, K]
            s_coeff = phi_s[:, :, None, None].expand_as(s_grid)  # [B, C, m, K]
            s_init = torch.randn(
                (batch_size, self.channels, period), generator=rng, device=device
            ) * 0.5  # [B, C, m]
            s_out = blelloch_affine_scan(s_coeff, s_grid, y0=s_init)  # [B, C, m, K]
            seasonal = s_out.permute(0, 1, 3, 2).reshape(batch_size, self.channels, padded_len)[
                :, :, : self.total_len
            ]  # [B, C, H + L]
            recorded_period: int | torch.Tensor = period
        else:
            seasonal, recorded_period = self._sample_strided_seasonal(
                period_range=self.seasonal_period_range,
                gamma=gamma,
                phi_s=phi_s,
                eps_s=eps_s,
                shape_bc=shape_bc,
                shape_bcl=shape_bcl,
                rng=rng,
                device=device,
            )

        extra_ets_meta: dict[str, Any] = {}
        if self.secondary_seasonal_period_range is not None:
            gamma2 = sample_uniform_range(
                self.secondary_gamma_range, shape_bc, rng=rng, device=device
            )  # [B, C]
            eps_s2 = torch.randn(shape_bcl, generator=rng, device=device, dtype=torch.float32)  # [B, C, H + L]
            seasonal2, period2 = self._sample_strided_seasonal(
                period_range=self.secondary_seasonal_period_range,
                gamma=gamma2,
                phi_s=phi_s,
                eps_s=eps_s2,
                shape_bc=shape_bc,
                shape_bcl=shape_bcl,
                rng=rng,
                device=device,
            )
            seasonal = seasonal + seasonal2
            extra_ets_meta["secondary_gamma"] = gamma2
            extra_ets_meta["secondary_seasonal_period"] = period2

        # Note: level already integrates phi * prev_trend, so never double-add trend.
        add_signal = level + seasonal + 0.3 * eps  # [B, C, H + L]
        if self.multiplicative_prob > 0.0:
            mult_on = (
                torch.rand(shape_bc, generator=rng, device=device) < self.multiplicative_prob
            )  # [B, C]
            log_mult = torch.exp(add_signal.clamp(-self.log_clamp_abs, self.log_clamp_abs))
            signal = torch.where(mult_on[:, :, None], log_mult, add_signal)
            extra_ets_meta["multiplicative_active"] = mult_on
        else:
            signal = add_signal

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        ets_payload: dict[str, Any] = {
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "phi": phi,
            "seasonal_period": recorded_period,
        }
        ets_payload.update(extra_ets_meta)
        record_tier1_meta(state, node_key=self.node_name, payload=ets_payload)
        return state


class JumpDiffusionNode(ProcessNode):
    """Merton / clipped Kou compound-Poisson jump-diffusion root on GPU.

    Kou double-exponential draws clamp ``u_exp`` to ``[1e-6, 1 - 1e-6]`` and cap
    jumps at ``max_kou_jumps_per_step``.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        diffusion_std_range: tuple[float, float] = (0.3, 1.0),
        jump_rate_range: tuple[float, float] = (0.005, 0.04),
        jump_scale_range: tuple[float, float] = (1.5, 4.0),
        kou_prob: float = 0.5,
        kou_up_prob: float = 0.5,
        max_kou_jumps_per_step: int = 4,
        integrate: bool = True,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "JumpDiffusionNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        if not (0.0 <= float(kou_prob) <= 1.0) or not (0.0 <= float(kou_up_prob) <= 1.0):
            raise ValueError("kou_prob and kou_up_prob must lie in [0, 1].")
        if max_kou_jumps_per_step < 1:
            raise ValueError("max_kou_jumps_per_step must be >= 1.")
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.diffusion_std_range = validate_range(
            diffusion_std_range, name="diffusion_std_range", positive=True
        )
        self.jump_rate_range = validate_range(jump_rate_range, name="jump_rate_range", positive=True)
        self.jump_scale_range = validate_range(
            jump_scale_range, name="jump_scale_range", positive=True
        )
        self.kou_prob = float(kou_prob)
        self.kou_up_prob = float(kou_up_prob)
        self.max_kou_jumps_per_step = max_kou_jumps_per_step
        self.integrate = bool(integrate)
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit Merton or Kou jump-diffusion increments or integrated paths."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        shape_bcl = (batch_size, self.channels, self.total_len)

        diff_std = sample_uniform_range(
            self.diffusion_std_range, shape_bc, rng=rng, device=device
        )  # [B, C]
        rate = sample_uniform_range(self.jump_rate_range, shape_bc, rng=rng, device=device)  # [B, C]
        jump_scale = sample_uniform_range(
            self.jump_scale_range, shape_bc, rng=rng, device=device
        )  # [B, C]
        brownian = (
            torch.randn(shape_bcl, generator=rng, device=device, dtype=torch.float32)
            * diff_std[:, :, None]
        )  # [B, C, H + L]

        jump_counts = torch.poisson(
            rate[:, :, None].expand(shape_bcl), generator=rng
        )  # [B, C, H + L]

        # Merton Gaussian compound Poisson jump sum: N(J * mu_J, J * sigma_J^2)
        merton_mu = torch.randn(shape_bc, generator=rng, device=device) * (0.25 * jump_scale)  # [B, C]
        merton_jumps = (
            jump_counts * merton_mu[:, :, None]
            + torch.sqrt(jump_counts)
            * jump_scale[:, :, None]
            * torch.randn(shape_bcl, generator=rng, device=device)
        )  # [B, C, H + L]

        # Kou asymmetric double-exponential jumps using fixed slot count.
        use_kou = (
            torch.rand(shape_bc, generator=rng, device=device) < self.kou_prob
        )[:, :, None]  # [B, C, 1]
        eta_up = sample_uniform_range((0.6, 1.8), shape_bc, rng=rng, device=device)[:, :, None]  # [B, C, 1]
        eta_dn = sample_uniform_range((0.6, 1.8), shape_bc, rng=rng, device=device)[:, :, None]  # [B, C, 1]
        kou_jumps = torch.zeros(shape_bcl, device=device, dtype=torch.float32)  # [B, C, H + L]
        for slot_idx in range(self.max_kou_jumps_per_step):
            active = jump_counts > float(slot_idx)  # [B, C, H + L]
            u_exp = torch.rand(shape_bcl, generator=rng, device=device).clamp(min=1e-6, max=1.0 - 1e-6)  # [B, C, H + L]
            exp_draw = -torch.log(1.0 - u_exp)  # [B, C, H + L]
            is_up = torch.rand(shape_bcl, generator=rng, device=device) < self.kou_up_prob  # [B, C, H + L]
            signed = torch.where(is_up, exp_draw / eta_up, -exp_draw / eta_dn) * jump_scale[:, :, None]  # [B, C, H + L]
            kou_jumps = kou_jumps + torch.where(active, signed, torch.zeros_like(signed))

        increments = brownian + torch.where(use_kou, kou_jumps, merton_jumps)  # [B, C, H + L]
        if self.integrate:
            signal = torch.cumsum(increments, dim=-1) / math.sqrt(float(max(self.seq_len, 1)))  # [B, C, H + L]
        else:
            signal = increments

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        kou_overflow_rate = (
            (jump_counts > float(self.max_kou_jumps_per_step)).to(dtype=torch.float32).mean(dim=-1)
            * use_kou.squeeze(-1).to(dtype=torch.float32)
        )  # [B, C]
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={
                "jump_rate": rate,
                "jump_scale": jump_scale,
                "integrate": self.integrate,
                "kou_overflow_rate": kou_overflow_rate,
            },
        )
        return state


class HeavyTailNode(ProcessNode):
    """Heavy-tailed and count/intermittent process root (7 distribution families)."""

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        distributions: Sequence[str] = SUPPORTED_HEAVY_TAILS,
        weights: Sequence[float] | None = None,
        clip_abs: float = 50.0,
        pack_distributions: bool = False,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "HeavyTailNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        dist_tuple = tuple(distributions)
        validate_unique_names(
            dist_tuple, allowed=SUPPORTED_HEAVY_TAILS, context="HeavyTailNode"
        )
        if clip_abs <= 0.0:
            raise ValueError(f"clip_abs must be positive, got {clip_abs}.")
        if not isinstance(pack_distributions, bool):
            raise TypeError(
                f"pack_distributions must be a bool, got {type(pack_distributions).__name__}."
            )
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.distributions = dist_tuple
        self.clip_abs = float(clip_abs)
        self.pack_distributions = pack_distributions
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name
        self._pack_salt = _stable_name_salt(f"heavy_tail_pack:{node_name}")
        probs = sample_normalized_probs(weights, len(dist_tuple), name="HeavyTailNode")
        self.register_buffer("dist_probs", probs)
        host_probs = _normalize_host_probs(self.dist_probs, name="HeavyTailNode")
        self._probs_cache = _HostProbsCache(host_probs, self.dist_probs)

    def _get_host_dist_probs(self) -> tuple[float, ...]:
        return self._probs_cache.get(self.dist_probs, name="HeavyTailNode")

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if hasattr(self, "_probs_cache") and isinstance(self.dist_probs, torch.Tensor):
            self._probs_cache.flush_for_pickle(self.dist_probs, name="HeavyTailNode")
        result = super()._apply(fn, recurse=recurse)
        if hasattr(self, "_probs_cache") and isinstance(self.dist_probs, torch.Tensor):
            self._probs_cache.rebind_after_apply(self.dist_probs)
        return result

    def __getstate__(self) -> dict[str, Any]:
        if hasattr(self, "_probs_cache") and isinstance(self.dist_probs, torch.Tensor):
            self._probs_cache.flush_for_pickle(self.dist_probs, name="HeavyTailNode")
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if hasattr(self, "dist_probs") and isinstance(self.dist_probs, torch.Tensor):
            if hasattr(self, "_probs_cache"):
                self._probs_cache.rebind_after_apply(self.dist_probs)
            else:
                self._probs_cache = _HostProbsCache(
                    _normalize_host_probs(self.dist_probs, name="HeavyTailNode"),
                    self.dist_probs,
                )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        raw_probs = state_dict.get(prefix + "dist_probs")
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if hasattr(self, "_probs_cache") and isinstance(self.dist_probs, torch.Tensor):
            self._probs_cache.on_load_state_dict(
                raw_probs, self.dist_probs, name="HeavyTailNode"
            )

    def _sample_distribution(
        self,
        dist_name: str,
        param_shape: tuple[int, ...],
        out_shape: tuple[int, ...],
        *,
        rng: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        if dist_name == "student_t":
            df = sample_uniform_range((2.5, 6.0), param_shape, rng=rng, device=device)
            return _sample_standardized_student_t(
                out_shape, df, rng=rng, device=device, clip_abs=self.clip_abs
            )
        if dist_name == "levy":
            alpha = sample_uniform_range((1.25, 1.9), param_shape, rng=rng, device=device)
            v = sample_uniform_range(
                (-0.5 * math.pi + 1e-4, 0.5 * math.pi - 1e-4), out_shape, rng=rng, device=device
            )
            u_w = torch.rand(out_shape, generator=rng, device=device).clamp(min=1e-6, max=1.0 - 1e-6)
            w_exp = -torch.log(1.0 - u_w)
            cos_v = torch.cos(v).clamp(min=1e-6)
            term1 = torch.sin(alpha * v) / cos_v.pow(1.0 / alpha)
            cos_rem = torch.cos((1.0 - alpha) * v).clamp(min=1e-6)
            term2 = (cos_rem / w_exp).pow((1.0 - alpha) / alpha)
            return (term1 * term2).clamp(-self.clip_abs, self.clip_abs)
        if dist_name == "pareto":
            shape_p = sample_uniform_range((1.5, 4.0), param_shape, rng=rng, device=device)
            u = torch.rand(out_shape, generator=rng, device=device).clamp(min=1e-6, max=1.0 - 1e-6)
            return (u.pow(-1.0 / shape_p) - 1.0).clamp(max=self.clip_abs)
        if dist_name == "gamma":
            conc = sample_log_uniform_range((0.4, 5.0), param_shape, rng=rng, device=device)
            draw = torch._standard_gamma(
                conc.expand(out_shape).contiguous(), generator=rng
            ) / torch.sqrt(conc)
            return draw.clamp(max=self.clip_abs)
        if dist_name == "poisson":
            rate = sample_log_uniform_range((0.3, 12.0), param_shape, rng=rng, device=device)
            return torch.poisson(rate.expand(out_shape), generator=rng).clamp(max=self.clip_abs)
        if dist_name == "negbin":
            r_disp = sample_log_uniform_range((0.5, 6.0), param_shape, rng=rng, device=device)
            mean_nb = sample_log_uniform_range((0.5, 10.0), param_shape, rng=rng, device=device)
            gamma_rate = torch._standard_gamma(
                r_disp.expand(out_shape).contiguous(), generator=rng
            ) * (mean_nb / r_disp)
            return torch.poisson(gamma_rate.clamp(min=0.0, max=200.0), generator=rng).clamp(
                max=self.clip_abs
            )
        active_p = sample_uniform_range((0.02, 0.25), param_shape, rng=rng, device=device)
        mask = torch.rand(out_shape, generator=rng, device=device) < active_p
        size = torch.exp(torch.randn(out_shape, generator=rng, device=device) * 0.6).clamp(
            max=self.clip_abs
        )
        return torch.where(mask, size, torch.zeros_like(size))

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` heavy-tailed, count, or intermittent sparse pulses."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        shape_bcl = (batch_size, self.channels, self.total_len)

        if self.pack_distributions:
            host_seed = _derive_host_seed_from_rng(
                rng, state, salt=self._pack_salt, device=device
            )
            cpu_gen = torch.Generator(device="cpu").manual_seed(host_seed)
            host_probs = torch.tensor(self._get_host_dist_probs(), dtype=torch.float64)
            dist_ids_cpu = torch.multinomial(
                host_probs,
                num_samples=batch_size * self.channels,
                replacement=True,
                generator=cpu_gen,
            )  # cpu int64[B * C]
            slots_by_dist: list[list[int]] = [[] for _ in self.distributions]
            for flat_pos, did in enumerate(dist_ids_cpu.tolist()):
                slots_by_dist[did].append(flat_pos)
            dist_ids = (
                dist_ids_cpu.reshape(shape_bc)
                if device.type == "cpu"
                else dist_ids_cpu.reshape(shape_bc).to(device=device)
            )  # [B, C]
            signal_flat = torch.zeros(
                (batch_size * self.channels, self.total_len),
                device=device,
                dtype=torch.float32,
            )  # [B*C, H + L]
            for dist_idx, dist_name in enumerate(self.distributions):
                slots = slots_by_dist[dist_idx]
                if not slots:
                    continue
                d_idx = torch.tensor(slots, device=device, dtype=torch.int64)  # [M_d]
                draw = self._sample_distribution(
                    dist_name,
                    (len(slots), 1),
                    (len(slots), self.total_len),
                    rng=rng,
                    device=device,
                )  # [M_d, H + L]
                signal_flat[d_idx] = draw
            signal = signal_flat.reshape(shape_bcl)  # [B, C, H + L]
        else:
            dist_ids = torch.multinomial(
                self.dist_probs.to(device=device, dtype=torch.float32),
                num_samples=batch_size * self.channels,
                replacement=True,
                generator=rng,
            ).reshape(shape_bc)  # [B, C]
            signal = torch.zeros(shape_bcl, device=device, dtype=torch.float32)  # [B, C, H + L]
            param_shape = (batch_size, self.channels, 1)
            # Preserve exact v1 canonical draw order independent of caller tuple ordering.
            for dist_name in SUPPORTED_HEAVY_TAILS:
                if dist_name not in self.distributions:
                    continue
                idx = self.distributions.index(dist_name)
                draw = self._sample_distribution(
                    dist_name, param_shape, shape_bcl, rng=rng, device=device
                )
                signal = torch.where((dist_ids == idx)[:, :, None], draw, signal)

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"distributions": list(self.distributions), "dist_ids": dist_ids},
        )
        return state


class StepChangepointNode(ProcessNode):
    """Piecewise-constant levels, ramps, plateaus, and sigmoids."""

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        max_changepoints: int = 5,
        modes: Sequence[str] = SUPPORTED_STEP_MODES,
        level_std: float = 1.0,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "StepChangepointNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        if max_changepoints < 1:
            raise ValueError("max_changepoints must be >= 1.")
        mode_tuple = tuple(modes)
        validate_unique_names(
            mode_tuple, allowed=SUPPORTED_STEP_MODES, context="StepChangepointNode"
        )
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.max_changepoints = max_changepoints
        self.modes = mode_tuple
        self.level_std = float(level_std)
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

        t_norm = torch.arange(total_len, dtype=torch.float32) / float(max(total_len - 1, 1))  # [H + L]
        self.register_buffer("time_norm", t_norm)

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` piecewise step, ramp, plateau, or sigmoid series."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        t_norm = self.time_norm.to(device=device, dtype=torch.float32)[None, None, :]  # [1, 1, H + L]

        mode_ids = torch.randint(
            0, len(self.modes), shape_bc, generator=rng, device=device, dtype=torch.int64
        )  # [B, C]
        signal = torch.zeros(
            (batch_size, self.channels, self.total_len), device=device, dtype=torch.float32
        )  # [B, C, H + L]

        # Shared random sorted changepoint positions covering nearly the full window.
        cps, _ = torch.sort(
            sample_uniform_range(
                (0.02, 0.98), (*shape_bc, self.max_changepoints), rng=rng, device=device
            ),
            dim=-1,
        )  # [B, C, Kcp]
        levels = (
            torch.randn((*shape_bc, self.max_changepoints + 1), generator=rng, device=device)
            * self.level_std
        )  # [B, C, Kcp + 1]

        t_exp = t_norm.expand(batch_size, self.channels, self.total_len).contiguous()  # [B, C, H + L]

        if "step" in self.modes:
            idx = self.modes.index("step")
            seg_idx = torch.searchsorted(cps, t_exp)  # [B, C, H + L]
            draw = torch.gather(levels, dim=-1, index=seg_idx)  # [B, C, H + L]
            signal = torch.where((mode_ids == idx)[:, :, None], draw, signal)

        if "ramp" in self.modes:
            idx = self.modes.index("ramp")
            knots = torch.cat(
                [
                    torch.zeros((*shape_bc, 1), device=device),
                    cps,
                    torch.ones((*shape_bc, 1), device=device),
                ],
                dim=-1,
            )  # [B, C, Kcp + 2]
            vals = (
                torch.randn((*shape_bc, self.max_changepoints + 2), generator=rng, device=device)
                * self.level_std
            )  # [B, C, Kcp + 2]
            right_idx = torch.searchsorted(knots, t_exp, right=True).clamp(
                min=1, max=self.max_changepoints + 1
            )  # [B, C, H + L]
            left_idx = right_idx - 1  # [B, C, H + L]
            t0 = torch.gather(knots, dim=-1, index=left_idx)
            t1 = torch.gather(knots, dim=-1, index=right_idx)
            v0 = torch.gather(vals, dim=-1, index=left_idx)
            v1 = torch.gather(vals, dim=-1, index=right_idx)
            frac = ((t_exp - t0) / (t1 - t0).clamp(min=1e-5)).clamp(0.0, 1.0)
            draw = v0 + frac * (v1 - v0)  # [B, C, H + L]
            signal = torch.where((mode_ids == idx)[:, :, None], draw, signal)

        if "plateau" in self.modes:
            idx = self.modes.index("plateau")
            start = sample_uniform_range((0.1, 0.55), shape_bc, rng=rng, device=device)[:, :, None]  # [B, C, 1]
            width = sample_uniform_range((0.1, 0.35), shape_bc, rng=rng, device=device)[:, :, None]  # [B, C, 1]
            base = (torch.randn(shape_bc, generator=rng, device=device) * 0.4 * self.level_std)[:, :, None]
            height = (torch.randn(shape_bc, generator=rng, device=device) * self.level_std)[:, :, None]
            draw = base + height * ((t_norm >= start) & (t_norm < (start + width))).to(torch.float32)  # [B, C, H + L]
            signal = torch.where((mode_ids == idx)[:, :, None], draw, signal)

        if "sigmoid" in self.modes:
            idx = self.modes.index("sigmoid")
            draw = torch.zeros_like(signal)
            for cp_idx in range(min(3, self.max_changepoints)):
                center = cps[:, :, cp_idx : cp_idx + 1]  # [B, C, 1]
                amp = (
                    torch.randn(shape_bc, generator=rng, device=device)
                    * self.level_std
                    / math.sqrt(float(min(3, self.max_changepoints)))
                )[:, :, None]  # [B, C, 1]
                steep = sample_log_uniform_range((10.0, 80.0), shape_bc, rng=rng, device=device)[:, :, None]
                draw = draw + amp * torch.sigmoid(steep * (t_norm - center))
            signal = torch.where((mode_ids == idx)[:, :, None], draw, signal)

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"modes": list(self.modes), "mode_ids": mode_ids},
        )
        return state


class SpikeEventNode(ProcessNode):
    """Clean-room isolated spikes, bursts, shocks, and exponential recovery.

    Written clean-room without copying ``CauKerV2`` and without global
    ``robust_normalize``. Uses ``blelloch_affine_scan`` for exact exponential
    recovery on GPU.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        spike_prob_range: tuple[float, float] = (0.002, 0.025),
        burst_prob: float = 0.4,
        burst_len_range: tuple[int, int] = (4, 16),
        amplitude_range: tuple[float, float] = (0.8, 3.5),
        decay_range: tuple[float, float] = (0.0, 0.92),
        background_std: float = 0.08,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "SpikeEventNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        p_low, p_high = validate_range(spike_prob_range, name="spike_prob_range", positive=True)
        if p_high > 1.0:
            raise ValueError(f"spike_prob_range high must be <= 1.0, got {p_high}.")
        d_low, d_high = validate_range(decay_range, name="decay_range", positive=False)
        if d_high >= 0.999:
            raise ValueError(f"decay_range high must be < 0.999, got {d_high}.")
        if burst_len_range[0] < 1 or burst_len_range[1] < burst_len_range[0]:
            raise ValueError(f"Invalid burst_len_range {burst_len_range}.")
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.spike_prob_range = (p_low, p_high)
        self.burst_prob = float(burst_prob)
        self.burst_len_range = (int(burst_len_range[0]), int(burst_len_range[1]))
        self.amplitude_range = validate_range(amplitude_range, name="amplitude_range", positive=True)
        self.decay_range = (d_low, d_high)
        self.background_std = float(background_std)
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name
        self.register_buffer("time_idx", torch.arange(total_len, dtype=torch.int64))

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` spikes, bursts, shocks, and recovery trajectories."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        shape_bcl = (batch_size, self.channels, self.total_len)

        spike_prob = sample_log_uniform_range(
            self.spike_prob_range, shape_bc, rng=rng, device=device
        )[:, :, None]  # [B, C, 1]
        base_spikes = torch.rand(shape_bcl, generator=rng, device=device) < spike_prob  # [B, C, H + L]

        # Optional short burst window with elevated local spike probability.
        burst_on = torch.rand(shape_bc, generator=rng, device=device) < self.burst_prob  # [B, C]
        burst_len = torch.randint(
            self.burst_len_range[0],
            self.burst_len_range[1] + 1,
            shape_bc,
            generator=rng,
            device=device,
            dtype=torch.int64,
        )  # [B, C]
        max_start = max(1, self.total_len - self.burst_len_range[1])
        burst_start = torch.randint(
            0, max_start, shape_bc, generator=rng, device=device, dtype=torch.int64
        )  # [B, C]
        t_idx = self.time_idx.to(device=device)[None, None, :]  # [1, 1, H + L]
        in_burst = (
            burst_on[:, :, None]
            & (t_idx >= burst_start[:, :, None])
            & (t_idx < (burst_start + burst_len)[:, :, None])
        )  # [B, C, H + L]
        burst_spikes = in_burst & (torch.rand(shape_bcl, generator=rng, device=device) < 0.45)  # [B, C, H + L]

        active = base_spikes | burst_spikes  # [B, C, H + L]
        signs = torch.where(
            torch.rand(shape_bcl, generator=rng, device=device) < 0.5,
            torch.ones(shape_bcl, device=device),
            -torch.ones(shape_bcl, device=device),
        )  # [B, C, H + L]
        amps = sample_uniform_range(self.amplitude_range, shape_bcl, rng=rng, device=device)  # [B, C, H + L]
        shocks = torch.where(active, signs * amps, torch.zeros(shape_bcl, device=device))  # [B, C, H + L]

        decay = sample_uniform_range(self.decay_range, shape_bc, rng=rng, device=device)  # [B, C]
        recovered = blelloch_affine_scan(decay[:, :, None].expand(shape_bcl), shocks)  # [B, C, H + L]
        if self.background_std > 0.0:
            recovered = recovered + self.background_std * torch.randn(
                shape_bcl, generator=rng, device=device
            )

        emit_root_outputs(
            state,
            latent=recovered,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"decay": decay, "spike_prob": spike_prob.squeeze(-1)},
        )
        return state


class NonSinusoidalWaveNode(ProcessNode):
    """Sawtooth, variable-duty square, triangle, and multi-layer rhythm waves."""

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        modes: Sequence[str] = DEFAULT_WAVE_MODES,
        period_range: tuple[float, float] = (12.0, 96.0),
        duty_range: tuple[float, float] = (0.15, 0.85),
        amplitude_range: tuple[float, float] = (0.6, 1.4),
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "NonSinusoidalWaveNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        mode_tuple = tuple(modes)
        validate_unique_names(
            mode_tuple, allowed=SUPPORTED_WAVE_MODES, context="NonSinusoidalWaveNode"
        )
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.modes = mode_tuple
        self.period_range = validate_range(period_range, name="period_range", positive=True)
        d_low, d_high = validate_range(duty_range, name="duty_range", positive=True)
        if d_high >= 1.0:
            raise ValueError(f"duty_range high must be < 1.0, got {d_high}.")
        self.duty_range = (d_low, d_high)
        self.amplitude_range = validate_range(amplitude_range, name="amplitude_range", positive=True)
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name
        self.register_buffer("time_idx", torch.arange(total_len, dtype=torch.int64))

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` non-sinusoidal waves and multi-layer rhythms."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        t_f64 = self.time_idx.to(device=device, dtype=torch.float64)[None, None, :]  # [1, 1, H + L]

        mode_ids = torch.randint(
            0, len(self.modes), shape_bc, generator=rng, device=device, dtype=torch.int64
        )  # [B, C]
        period = sample_log_uniform_range(self.period_range, shape_bc, rng=rng, device=device)[:, :, None]  # [B, C, 1]
        phase0 = sample_uniform_range((0.0, 1.0), shape_bc, rng=rng, device=device)[:, :, None]  # [B, C, 1]
        duty = sample_uniform_range(self.duty_range, shape_bc, rng=rng, device=device)[:, :, None]  # [B, C, 1]
        amp = sample_uniform_range(self.amplitude_range, shape_bc, rng=rng, device=device)[:, :, None]  # [B, C, 1]

        p_f64 = period.to(dtype=torch.float64)  # [B, C, 1]
        ph0_f64 = phase0.to(dtype=torch.float64)  # [B, C, 1]
        frac_f64 = torch.remainder(t_f64 / p_f64 + ph0_f64, 1.0)  # [B, C, H + L]
        # Use float32 predecessor of 1.0 (math.nextafter(1.0, 0.0) rounds back to 1.0 in fp32).
        fp32_below_one = 1.0 - 2.0**-24
        frac = frac_f64.to(dtype=torch.float32).clamp(
            min=0.0, max=fp32_below_one
        )  # [B, C, H + L]
        signal = torch.zeros_like(frac)

        if "sawtooth" in self.modes:
            idx = self.modes.index("sawtooth")
            draw = 2.0 * frac - 1.0  # [B, C, H + L]
            signal = torch.where((mode_ids == idx)[:, :, None], draw, signal)

        if "square" in self.modes:
            idx = self.modes.index("square")
            draw = torch.where(frac < duty, torch.ones_like(frac), -torch.ones_like(frac))  # [B, C, H + L]
            signal = torch.where((mode_ids == idx)[:, :, None], draw, signal)

        if "triangle" in self.modes:
            idx = self.modes.index("triangle")
            draw = 4.0 * torch.abs(frac - 0.5) - 1.0  # [B, C, H + L]
            signal = torch.where((mode_ids == idx)[:, :, None], draw, signal)

        if "rhythm_mix" in self.modes:
            idx = self.modes.index("rhythm_mix")
            mod_period = period * sample_uniform_range(
                (2.0, 5.0), shape_bc, rng=rng, device=device
            )[:, :, None]  # [B, C, 1]
            mod_phase = sample_uniform_range(
                (0.0, 2.0 * math.pi), shape_bc, rng=rng, device=device
            )[:, :, None]  # [B, C, 1]
            fm_index = sample_uniform_range((0.4, 2.0), shape_bc, rng=rng, device=device)[:, :, None]  # [B, C, 1]
            mod_frac = torch.remainder(
                t_f64 / mod_period.to(dtype=torch.float64)
                + mod_phase.to(dtype=torch.float64) / (2.0 * math.pi),
                1.0,
            )  # [B, C, H + L]
            mod_angle = (2.0 * math.pi * mod_frac).to(dtype=torch.float32)  # [B, C, H + L]
            mod_sin = torch.sin(mod_angle)
            carrier_phase = (2.0 * math.pi * frac_f64).to(dtype=torch.float32) + fm_index * mod_sin
            carrier2_frac = torch.remainder((2.0 * t_f64) / p_f64 + 2.0 * ph0_f64, 1.0)
            carrier2_phase = (
                (2.0 * math.pi * carrier2_frac).to(dtype=torch.float32)
                + 2.0 * fm_index * mod_sin
            )
            env = 0.55 + 0.45 * mod_sin
            draw = env * (0.7 * torch.sin(carrier_phase) + 0.3 * torch.sin(carrier2_phase))
            signal = torch.where((mode_ids == idx)[:, :, None], draw, signal)

        if "polyrhythm" in self.modes:
            idx = self.modes.index("polyrhythm")
            ratio = sample_uniform_range((1.25, 3.75), shape_bc, rng=rng, device=device)[:, :, None]  # [B, C, 1]
            p2_f64 = p_f64 * ratio.to(dtype=torch.float64)  # [B, C, 1] (strictly distinct period)
            ph2_f64 = sample_uniform_range((0.0, 1.0), shape_bc, rng=rng, device=device).to(
                dtype=torch.float64
            )[:, :, None]  # [B, C, 1]
            frac2 = torch.remainder(t_f64 / p2_f64 + ph2_f64, 1.0).to(dtype=torch.float32).clamp(
                min=0.0, max=fp32_below_one
            )
            mix_w = sample_uniform_range((0.35, 0.65), shape_bc, rng=rng, device=device)[:, :, None]
            wave1 = torch.sin((2.0 * math.pi * frac_f64).to(dtype=torch.float32))
            wave2 = 4.0 * torch.abs(frac2 - 0.5) - 1.0
            draw = mix_w * wave1 + (1.0 - mix_w) * wave2
            signal = torch.where((mode_ids == idx)[:, :, None], draw, signal)

        if "am_fm" in self.modes:
            idx = self.modes.index("am_fm")
            fm_period_f64 = p_f64 * sample_uniform_range(
                (2.5, 6.0), shape_bc, rng=rng, device=device
            ).to(dtype=torch.float64)[:, :, None]
            fm_phase_f64 = sample_uniform_range((0.0, 1.0), shape_bc, rng=rng, device=device).to(
                dtype=torch.float64
            )[:, :, None]
            # Keep fm_depth < 1 so instantaneous frequency f_t stays strictly positive.
            fm_depth = sample_uniform_range((0.1, 0.45), shape_bc, rng=rng, device=device).to(
                dtype=torch.float64
            )[:, :, None]
            am_period_f64 = p_f64 * sample_uniform_range(
                (3.0, 8.0), shape_bc, rng=rng, device=device
            ).to(dtype=torch.float64)[:, :, None]
            am_phase_f64 = sample_uniform_range((0.0, 1.0), shape_bc, rng=rng, device=device).to(
                dtype=torch.float64
            )[:, :, None]
            am_depth = sample_uniform_range((0.2, 0.7), shape_bc, rng=rng, device=device)[:, :, None]

            mod_angle = 2.0 * math.pi * torch.remainder(t_f64 / fm_period_f64 + fm_phase_f64, 1.0)
            inst_freq = (1.0 / p_f64) * (1.0 + fm_depth * torch.sin(mod_angle))  # [B, C, H + L] > 0
            # Exclusive prefix integral in float64 modulo 1.0.
            cum_phase = torch.remainder(
                torch.cumsum(inst_freq, dim=-1) - inst_freq + ph0_f64,
                1.0,
            )  # [B, C, H + L]
            am_angle = (
                2.0 * math.pi * torch.remainder(t_f64 / am_period_f64 + am_phase_f64, 1.0)
            ).to(dtype=torch.float32)
            env = 1.0 + am_depth * torch.sin(am_angle)
            draw = env * torch.sin((2.0 * math.pi * cum_phase).to(dtype=torch.float32))
            signal = torch.where((mode_ids == idx)[:, :, None], draw, signal)

        signal = signal * amp  # [B, C, H + L]
        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"modes": list(self.modes), "mode_ids": mode_ids, "period": period.squeeze(-1)},
        )
        return state


class CounterResetNode(ProcessNode):
    """Monotonic rate accumulation with sharp resets to zero (observability counters).

    Solves ``y_t = (1 - reset_t) * (y_{t-1} + rate_t)`` via ``blelloch_affine_scan``.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        rate_range: tuple[float, float] = (0.01, 0.08),
        reset_prob_range: tuple[float, float] = (0.002, 0.015),
        burst_prob: float = 0.03,
        burst_multiplier_range: tuple[float, float] = (2.0, 5.0),
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "CounterResetNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        rp_low, rp_high = validate_range(reset_prob_range, name="reset_prob_range", positive=True)
        if rp_high > 1.0:
            raise ValueError(f"reset_prob_range high must be <= 1.0, got {rp_high}.")
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.rate_range = validate_range(rate_range, name="rate_range", positive=True)
        self.reset_prob_range = (rp_low, rp_high)
        self.burst_prob = float(burst_prob)
        self.burst_multiplier_range = validate_range(
            burst_multiplier_range, name="burst_multiplier_range", positive=True
        )
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` monotonic counters with sharp zero resets."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        shape_bcl = (batch_size, self.channels, self.total_len)

        base_rate = sample_log_uniform_range(self.rate_range, shape_bc, rng=rng, device=device)[:, :, None]  # [B, C, 1]
        jitter = torch.rand(shape_bcl, generator=rng, device=device) * 0.8 + 0.6  # [B, C, H + L]
        burst_mask = torch.rand(shape_bcl, generator=rng, device=device) < self.burst_prob  # [B, C, H + L]
        burst_mult = sample_uniform_range(
            self.burst_multiplier_range, shape_bcl, rng=rng, device=device
        )  # [B, C, H + L]
        increments = base_rate * jitter * torch.where(
            burst_mask, burst_mult, torch.ones_like(burst_mult)
        )  # [B, C, H + L]

        reset_prob = sample_log_uniform_range(
            self.reset_prob_range, shape_bc, rng=rng, device=device
        )[:, :, None]  # [B, C, 1]
        resets = torch.rand(shape_bcl, generator=rng, device=device) < reset_prob  # [B, C, H + L]
        coeff_a = torch.where(resets, torch.zeros_like(increments), torch.ones_like(increments))  # [B, C, H + L]
        bias_b = torch.where(resets, torch.zeros_like(increments), increments)  # [B, C, H + L]
        signal = blelloch_affine_scan(coeff_a, bias_b)  # [B, C, H + L]

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"base_rate": base_rate.squeeze(-1), "reset_prob": reset_prob.squeeze(-1)},
        )
        return state


class AnalyticMorphPulseNode(ProcessNode):
    """Renewal-process beats convolved causally with random 3-5 Gaussian templates.

    Targets sharp multiphasic pulse morphology (UCR-style / cardiac-like shapes)
    with zero real-ECG leakage. Uses left-padded grouped ``conv1d`` so impulses
    affect strictly causal future support ``[t, t + kernel_len - 1]``.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        beat_period_range: tuple[float, float] = (28.0, 96.0),
        ibi_jitter_std: float = 0.12,
        kernel_len: int = 65,
        max_gaussians: int = 5,
        min_gaussians: int = 3,
        amplitude_range: tuple[float, float] = (0.8, 1.4),
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "AnalyticMorphPulseNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=channels)
        p_low, p_high = validate_range(beat_period_range, name="beat_period_range", positive=True)
        if p_low < 8.0:
            raise ValueError(f"beat_period_range low must be >= 8.0, got {p_low}.")
        if kernel_len < 5:
            raise ValueError(f"kernel_len must be >= 5, got {kernel_len}.")
        if min_gaussians < 1 or max_gaussians < min_gaussians:
            raise ValueError("Require 1 <= min_gaussians <= max_gaussians.")

        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.beat_period_range = (p_low, p_high)
        self.ibi_jitter_std = float(ibi_jitter_std)
        self.kernel_len = kernel_len
        self.min_gaussians = min_gaussians
        self.max_gaussians = max_gaussians
        self.max_beats = max(4, int(math.ceil(total_len / (0.5 * p_low))) + 4)
        self.amplitude_range = validate_range(amplitude_range, name="amplitude_range", positive=True)
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name
        self.register_buffer("kernel_grid", torch.linspace(0.0, 1.0, steps=kernel_len))

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` causally convolved renewal-process morph pulses."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        bc_total = batch_size * self.channels

        period = sample_uniform_range(self.beat_period_range, shape_bc, rng=rng, device=device)  # [B, C]
        init_offset = torch.rand(shape_bc, generator=rng, device=device) * period  # [B, C]
        jitter = torch.randn((*shape_bc, self.max_beats), generator=rng, device=device) * self.ibi_jitter_std
        ibis = (period[:, :, None] * (1.0 + jitter)).clamp(min=4.0)  # [B, C, Mb]
        cum_ibis = torch.cumsum(ibis, dim=-1) - ibis  # [B, C, Mb]
        beat_times = torch.round(init_offset[:, :, None] + cum_ibis).to(dtype=torch.int64)  # [B, C, Mb]
        valid = (beat_times >= 0) & (beat_times < self.total_len)  # [B, C, Mb]
        safe_idx = beat_times.clamp(min=0, max=self.total_len - 1)  # [B, C, Mb]
        beat_amp = sample_uniform_range(
            self.amplitude_range, (*shape_bc, self.max_beats), rng=rng, device=device
        )  # [B, C, Mb]
        beat_amp = torch.where(valid, beat_amp, torch.zeros_like(beat_amp))  # [B, C, Mb]

        impulses = torch.zeros(
            (batch_size, self.channels, self.total_len), device=device, dtype=torch.float32
        )  # [B, C, H + L]
        impulses.scatter_add_(dim=-1, index=safe_idx, src=beat_amp)

        # Build randomized 3-5 Gaussian multiphasic template per (b, c).
        num_active = torch.randint(
            self.min_gaussians,
            self.max_gaussians + 1,
            shape_bc,
            generator=rng,
            device=device,
            dtype=torch.int64,
        )  # [B, C]
        slot_idx = torch.arange(self.max_gaussians, device=device)[None, None, :]  # [1, 1, G]
        slot_active = (slot_idx < num_active[:, :, None]).to(dtype=torch.float32)  # [B, C, G]
        centers = sample_uniform_range(
            (0.12, 0.88), (*shape_bc, self.max_gaussians), rng=rng, device=device
        )  # [B, C, G]
        widths = sample_uniform_range(
            (0.025, 0.11), (*shape_bc, self.max_gaussians), rng=rng, device=device
        )  # [B, C, G]
        weights = (
            torch.randn((*shape_bc, self.max_gaussians), generator=rng, device=device) * slot_active
        )  # [B, C, G]

        grid = self.kernel_grid.to(device=device, dtype=torch.float32)[None, None, None, :]  # [1, 1, 1, K]
        gaussians = torch.exp(
            -0.5 * ((grid - centers[:, :, :, None]) / widths[:, :, :, None]) ** 2
        )  # [B, C, G, K]
        kernels = (weights[:, :, :, None] * gaussians).sum(dim=2)  # [B, C, K]
        # Analytical template-only norm normalization (does not inspect generated signal).
        template_norm = kernels.square().sum(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)  # [B, C, 1]
        kernels = kernels / template_norm  # [B, C, K]

        # Flip for true causal convolution in conv1d (cross-correlation).
        kernels_flipped = kernels.flip(dims=(-1,)).reshape(bc_total, 1, self.kernel_len)  # [B*C, 1, K]
        padded_impulses = F.pad(
            impulses.reshape(1, bc_total, self.total_len),
            (self.kernel_len - 1, 0),
        )  # [1, B*C, H + L + K - 1]
        convolved = F.conv1d(padded_impulses, kernels_flipped, groups=bc_total)  # [1, B*C, H + L]
        signal = convolved.reshape(batch_size, self.channels, self.total_len)  # [B, C, H + L]

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"period": period, "num_gaussians": num_active},
        )
        return state


def build_tier1_root_mixture(
    *,
    seq_len: int,
    history_len: int,
    channels: int = 1,
    weights: Sequence[float] | None = None,
    family_key: str = "root_family_id",
    out_key: str = "latent",
    contract_out_key: str = "channel_contract",
    schedule_mode: Literal["multinomial", "deterministic_quota"] = "multinomial",
    validate_branch_isolation: bool = True,
    validate_intermediate_contracts: bool = True,
    pack_kernels: bool = False,
    pack_distributions: bool = False,
) -> PackedMixtureNode:
    """Assemble all Tier-1 GPU root families inside a ``PackedMixtureNode``."""
    families: dict[str, ProcessNode] = {
        "spectral_gp": SpectralGPNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            pack_kernels=pack_kernels,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "fft_arma": FFTArmaNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            diff_prob=0.2,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "tsi": TSINode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "regime_ou": RegimeOUNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "garch": GarchNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "stoch_vol": StochasticVolNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "ets": AdditiveETSNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "jump_diff": JumpDiffusionNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "heavy_tail": HeavyTailNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            pack_distributions=pack_distributions,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "step_cp": StepChangepointNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "spike_event": SpikeEventNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "nonsin_wave": NonSinusoidalWaveNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "counter_reset": CounterResetNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
        "morph_pulse": AnalyticMorphPulseNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            out_key=out_key,
            contract_out_key=contract_out_key,
        ),
    }
    output_keys = {out_key, contract_out_key}
    return PackedMixtureNode(
        families=families,
        weights=weights,
        output_keys=output_keys,
        family_key=family_key,
        history_len=history_len,
        schedule_mode=schedule_mode,
        validate_branch_isolation=validate_branch_isolation,
        validate_intermediate_contracts=validate_intermediate_contracts,
    )


def _build_v2_root_mixture(
    *,
    seq_len: int,
    history_len: int,
    channels: int = 1,
    weights: Sequence[float] | None = None,
    family_key: str = "root_family_id",
    out_key: str = "latent",
    contract_out_key: str = "channel_contract",
    schedule_mode: Literal["multinomial", "deterministic_quota"] = "multinomial",
    validate_branch_isolation: bool = True,
    validate_intermediate_contracts: bool = True,
    pack_kernels: bool = False,
    pack_distributions: bool = False,
    include_extended_gp: bool = True,
    use_per_channel_mixture: bool = False,
    emit_family_label: bool = False,
    dirichlet_mixup_prob: float = 0.0,
    dirichlet_mixup_max_components: int = 3,
    dirichlet_mixup_alpha: float = 1.0,
    dirichlet_mixup_crossfade_prob: float = 0.5,
) -> Any:
    """Build the shared v2 Tier-1 root mixture across all 17 online root families.

    Includes all 14 legacy families from ``build_tier1_root_mixture`` plus
    Phase 6C ``FluidQueueNode``, ``IntermittentDemandNode``, and
    ``ForecastPFNNode``, with optional ``PerChannelRootMixtureNode`` and
    ``RootDirichletMixupNode``. Leaves legacy ``build_tier1_root_mixture``
    defaults untouched.
    """
    from .gp import EXTENDED_GP_KERNELS, SUPPORTED_GP_KERNELS
    from .roots_v2 import (
        FluidQueueNode,
        ForecastPFNNode,
        IntermittentDemandNode,
        PerChannelRootMixtureNode,
        RootDirichletMixupNode,
    )

    if not (0.0 <= float(dirichlet_mixup_prob) <= 1.0):
        raise ValueError(
            f"dirichlet_mixup_prob must lie in [0, 1], got {dirichlet_mixup_prob}."
        )
    if (
        float(dirichlet_mixup_prob) > 0.0
        and use_per_channel_mixture
        and emit_family_label
    ):
        raise ValueError(
            "dirichlet_mixup_prob > 0 cannot be combined with "
            "PerChannelRootMixtureNode(emit_family_label=True) because "
            "RootDirichletMixupNode rejects roots that emit y labels."
        )

    def _make_families(fam_channels: int) -> dict[str, ProcessNode]:
        gp_kernels = EXTENDED_GP_KERNELS if include_extended_gp else SUPPORTED_GP_KERNELS
        gp_comp_prob = 0.25 if include_extended_gp else 0.0
        return {
            "spectral_gp": SpectralGPNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                kernels=gp_kernels,
                compositional_prob=gp_comp_prob,
                pack_kernels=pack_kernels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "fft_arma": FFTArmaNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                diff_prob=0.2,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "tsi": TSINode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "regime_ou": RegimeOUNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "garch": GarchNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "stoch_vol": StochasticVolNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "ets": AdditiveETSNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "jump_diff": JumpDiffusionNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "heavy_tail": HeavyTailNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                pack_distributions=pack_distributions,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "step_cp": StepChangepointNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "spike_event": SpikeEventNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "nonsin_wave": NonSinusoidalWaveNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "counter_reset": CounterResetNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "morph_pulse": AnalyticMorphPulseNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "fluid_queue": FluidQueueNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                coupled_observables=False,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "intermittent_demand": IntermittentDemandNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
            "forecast_pfn": ForecastPFNNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=fam_channels,
                out_key=out_key,
                contract_out_key=contract_out_key,
            ),
        }

    output_keys = {out_key, contract_out_key}

    def _make_base_root(sub_family_key: str) -> Any:
        if use_per_channel_mixture:
            return PerChannelRootMixtureNode(
                families=_make_families(1),
                channels=channels,
                weights=weights,
                schedule_mode=schedule_mode,
                emit_family_label=emit_family_label,
                out_key=out_key,
                contract_out_key=contract_out_key,
            )
        return PackedMixtureNode(
            families=_make_families(channels),
            weights=weights,
            output_keys=output_keys,
            family_key=sub_family_key,
            history_len=history_len,
            schedule_mode=schedule_mode,
            validate_branch_isolation=validate_branch_isolation,
            validate_intermediate_contracts=validate_intermediate_contracts,
        )

    mixup_p = float(dirichlet_mixup_prob)
    if mixup_p == 0.0:
        return _make_base_root(family_key)
    if mixup_p == 1.0:
        return RootDirichletMixupNode(
            base_root=_make_base_root(family_key),
            max_components=dirichlet_mixup_max_components,
            alpha=dirichlet_mixup_alpha,
            crossfade_prob=dirichlet_mixup_crossfade_prob,
            in_key=out_key,
            out_key=out_key,
            contract_key=contract_out_key,
        )
    return PackedMixtureNode(
        families={
            "base": _make_base_root(family_key),
            "mixup": RootDirichletMixupNode(
                base_root=_make_base_root(f"{family_key}_inner"),
                max_components=dirichlet_mixup_max_components,
                alpha=dirichlet_mixup_alpha,
                crossfade_prob=dirichlet_mixup_crossfade_prob,
                in_key=out_key,
                out_key=out_key,
                contract_key=contract_out_key,
            ),
        },
        weights=[1.0 - mixup_p, mixup_p],
        output_keys=output_keys,
        family_key=f"{family_key}_mixup",
        history_len=history_len,
        schedule_mode=schedule_mode,
        validate_branch_isolation=validate_branch_isolation,
        validate_intermediate_contracts=validate_intermediate_contracts,
    )
