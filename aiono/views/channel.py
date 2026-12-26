"""Post-crop RF observation channel views preserving I/Q and causality invariants.

Provides:
    - ``RFChannelView``: strictly memoryless post-crop RF impairments (CFO in
      ``float64``, Wiener phase noise, receiver I/Q gain/phase imbalance,
      memoryless Rapp envelope PA, co-channel CW/chirp jammer, noise-floor-first
      AWGN with retrospective realized-SNR logging).
    - ``IQToPassbandView``: strictly causal ``[B, 2M, L] -> [B, M, L]`` upconversion
      ``sqrt(2) * Re(z * exp(j 2π f_c t))`` with anti-aliasing validation and
      contract collapse.
    - ``ComplexPowerNormalizeView``: joint per-pair RMS normalization over
      ``t < min(origin, future_cutoff)`` (no per-channel centering, equal I/Q
      gain commuting with CFO, ``firewall_has_origin_fitted_transform = True``,
      rejects upstream ``VariatePermutationView``).

Lean: ``lean/Aiono/Spectral/RF.lean``.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch

from ..core.rng import rng_make_generator
from ..core.types import ChannelContract, LatentState, Observation
from ..core.utils import utils_extract_process_meta
from ..processes._scan import _autocast_device_type
from ..processes._tier1_common import sample_uniform_range, validate_range
from ._signal import views_invalidate_binary, views_propagate_firewall_meta
from .artifacts import _check_input_firewall
from .base import View

_TWO_PI: float = 2.0 * math.pi


def _validate_iq_pair_contract(contract: ChannelContract, *, name: str) -> None:
    """Enforce pair-aligned masks across ``(2m, 2m + 1)`` for stacked I/Q contracts."""
    channels = int(contract.channel_mask.shape[1])
    if channels % 2 != 0:
        raise ValueError(
            f"{name} requires even channel count C=2M for representation='iq', got C={channels}."
        )
    for field_name, tensor in (
        ("channel_mask", contract.channel_mask),
        ("target_mask", contract.target_mask),
        ("known_future_mask", contract.known_future_mask),
        ("future_cutoff", contract.future_cutoff),
        ("obs_mask", contract.obs_mask),
    ):
        if bool(torch.any(tensor[:, 0::2, ...] != tensor[:, 1::2, ...]).item()):
            raise ValueError(
                f"{name} requires pair-aligned {field_name} across I/Q channels (2m, 2m+1)."
            )


def _extract_upstream_noise_floor_std(
    process_meta: dict[str, Any],
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Find ``rf_noise_floor_std`` emitted under ``tier1_params`` by ``RFModulationNode``."""
    found: list[tuple[str, torch.Tensor]] = []
    t1 = process_meta.get("tier1_params")
    if isinstance(t1, dict):
        for node_key, payload in t1.items():
            if isinstance(payload, dict) and isinstance(payload.get("rf_noise_floor_std"), torch.Tensor):
                found.append((node_key, payload["rf_noise_floor_std"]))
    if not found:
        return None
    if len(found) > 1:
        names = [name for name, _ in found]
        raise ValueError(
            f"RFChannelView found multiple upstream rf_noise_floor_std entries {names}; "
            "pass noise_floor_std_range explicitly."
        )
    noise_std = found[0][1].to(device=device, dtype=torch.float32)
    if noise_std.shape != (batch_size,):
        raise ValueError(
            f"Upstream rf_noise_floor_std shape {tuple(noise_std.shape)} does not match "
            f"batch_size={batch_size}."
        )
    return noise_std


class RFChannelView(View):
    """Apply memoryless post-crop RF impairments with noise-floor-first AWGN.

    Memoryful effects (multipath FIR, RIR, bandpass filters) MUST execute as
    pre-crop ``ProcessOp`` nodes before ``HistoryCropNode(H)`` (R2). Complex
    impairments (CFO, Wiener phase noise, I/Q gain/phase imbalance, Rapp
    envelope PA) require ``representation="iq"`` and fail fast on
    ``representation="passband"`` (R6).

    Realized finite-window SNR is computed strictly *after* adding noise and
    logged retrospectively in ``meta["samples"]`` (never used to rescale AWGN).

    Lean: ``lean/Aiono/Spectral/RF.lean``.
    """

    def __init__(
        self,
        *,
        representation: Literal["iq", "passband"] = "iq",
        cfo_range: tuple[float, float] = (0.0, 0.0),
        phase_noise_std_range: tuple[float, float] = (0.0, 0.0),
        iq_gain_imbalance_db_range: tuple[float, float] = (0.0, 0.0),
        iq_phase_imbalance_rad_range: tuple[float, float] = (0.0, 0.0),
        rapp_smoothness: float | None = None,
        rapp_saturation_amp_range: tuple[float, float] = (1.0, 2.0),
        jammer_prob: float = 0.0,
        jammer_jsr_db_range: tuple[float, float] = (-10.0, 10.0),
        noise_floor_std_range: tuple[float, float] | None = None,
        add_awgn: bool = True,
        initial_phase_random: bool = True,
    ) -> None:
        super().__init__()
        if representation not in ("iq", "passband"):
            raise ValueError(
                f"RFChannelView representation must be 'iq' or 'passband', got {representation!r}."
            )
        self.representation = representation
        self.cfo_range = validate_range(cfo_range, name="cfo_range")
        self.phase_noise_std_range = validate_range(
            phase_noise_std_range, name="phase_noise_std_range"
        )
        if self.phase_noise_std_range[0] < 0.0:
            raise ValueError(
                f"phase_noise_std_range low must be >= 0, got {self.phase_noise_std_range}."
            )
        self.iq_gain_imbalance_db_range = validate_range(
            iq_gain_imbalance_db_range, name="iq_gain_imbalance_db_range"
        )
        self.iq_phase_imbalance_rad_range = validate_range(
            iq_phase_imbalance_rad_range, name="iq_phase_imbalance_rad_range"
        )
        if rapp_smoothness is not None:
            if isinstance(rapp_smoothness, bool) or not math.isfinite(float(rapp_smoothness)) or float(rapp_smoothness) <= 0.0:
                raise ValueError(
                    f"rapp_smoothness must be finite and > 0 (or None), got {rapp_smoothness!r}."
                )
            self.rapp_smoothness: float | None = float(rapp_smoothness)
        else:
            self.rapp_smoothness = None
        self.rapp_saturation_amp_range = validate_range(
            rapp_saturation_amp_range, name="rapp_saturation_amp_range", positive=True
        )
        if not (0.0 <= float(jammer_prob) <= 1.0):
            raise ValueError(f"jammer_prob must lie in [0, 1], got {jammer_prob!r}.")
        self.jammer_prob = float(jammer_prob)
        self.jammer_jsr_db_range = validate_range(jammer_jsr_db_range, name="jammer_jsr_db_range")
        self.noise_floor_std_range = (
            None
            if noise_floor_std_range is None
            else validate_range(noise_floor_std_range, name="noise_floor_std_range", positive=True)
        )
        if not isinstance(add_awgn, bool):
            raise TypeError(f"add_awgn must be a bool, got {type(add_awgn).__name__}.")
        if not isinstance(initial_phase_random, bool):
            raise TypeError(
                f"initial_phase_random must be a bool, got {type(initial_phase_random).__name__}."
            )
        self.add_awgn = add_awgn
        self.initial_phase_random = initial_phase_random

        has_complex_impairment = (
            self.cfo_range != (0.0, 0.0)
            or self.phase_noise_std_range != (0.0, 0.0)
            or self.iq_gain_imbalance_db_range != (0.0, 0.0)
            or self.iq_phase_imbalance_rad_range != (0.0, 0.0)
            or self.rapp_smoothness is not None
        )
        if self.representation == "passband" and has_complex_impairment:
            raise ValueError(
                "RFChannelView(representation='passband') does not support complex impairments "
                "(cfo_range, phase_noise_std_range, iq_gain_imbalance_db_range, "
                "iq_phase_imbalance_rad_range, rapp_smoothness). Use representation='iq' "
                "before IQToPassbandView."
            )

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Apply memoryless RF impairments and noise-floor-first AWGN to an Observation."""
        if isinstance(input_state, LatentState):
            raise TypeError("RFChannelView expects an Observation, got LatentState.")
        process_meta = utils_extract_process_meta(input_state.meta)
        contract_dropped = _check_input_firewall(input_state.meta, name="RFChannelView")
        signal = input_state.x  # [B, C, L]
        if signal.ndim != 3:
            raise ValueError(
                f"RFChannelView expects x with shape [B, C, L], got {tuple(signal.shape)}."
            )
        if signal.is_complex() or not signal.is_floating_point():
            raise TypeError(
                f"RFChannelView expects real floating-point stacked tensor, got {signal.dtype}."
            )
        contract = input_state.contract
        if contract is not None:
            contract.validate_for_signal(signal, name="RFChannelView")

        batch_size, channels, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        if self.noise_floor_std_range is not None:
            noise_floor_std = sample_uniform_range(
                self.noise_floor_std_range,
                (batch_size,),
                rng=generator,
                device=device,
                dtype=torch.float32,
            )  # [B]
        else:
            upstream_std = _extract_upstream_noise_floor_std(
                process_meta, batch_size=batch_size, device=device
            )
            if upstream_std is None:
                raise ValueError(
                    "RFChannelView requires noise_floor_std_range when upstream "
                    "tier1_params does not provide rf_noise_floor_std."
                )
            noise_floor_std = upstream_std  # [B]

        samples_meta: dict[str, Any] = {
            "noise_floor_std": noise_floor_std,
        }

        with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
            if self.representation == "iq":
                if channels % 2 != 0:
                    raise ValueError(
                        f"RFChannelView(representation='iq') requires even C=2M, got C={channels}."
                    )
                if contract is not None:
                    _validate_iq_pair_contract(contract, name="RFChannelView")
                num_pairs = channels // 2
                sig_re = signal[:, 0::2, :].to(dtype=torch.float64)  # [B, M, L]
                sig_im = signal[:, 1::2, :].to(dtype=torch.float64)  # [B, M, L]

                # 1. Memoryless Rapp envelope SSPA.
                if self.rapp_smoothness is not None:
                    sat_amp = sample_uniform_range(
                        self.rapp_saturation_amp_range,
                        (batch_size, num_pairs),
                        rng=generator,
                        device=device,
                        dtype=torch.float64,
                    )  # [B, M]
                    env_mag = torch.sqrt(sig_re.square() + sig_im.square())  # [B, M, L]
                    p_exp = 2.0 * self.rapp_smoothness
                    denom = torch.pow(
                        1.0 + torch.pow(env_mag / sat_amp[:, :, None], p_exp),
                        1.0 / p_exp,
                    )  # [B, M, L]
                    sig_re = sig_re / denom
                    sig_im = sig_im / denom
                    samples_meta["rapp_saturation_amp"] = sat_amp.to(dtype=torch.float32)

                # 2. CFO + Wiener phase noise (float64 phase accumulator mod 2pi).
                cfo = sample_uniform_range(
                    self.cfo_range, (batch_size, num_pairs), rng=generator, device=device, dtype=torch.float64
                )  # [B, M]
                pn_std = sample_uniform_range(
                    self.phase_noise_std_range,
                    (batch_size, num_pairs),
                    rng=generator,
                    device=device,
                    dtype=torch.float64,
                )  # [B, M]
                if self.initial_phase_random and (
                    self.cfo_range != (0.0, 0.0) or self.phase_noise_std_range != (0.0, 0.0)
                ):
                    phi0 = sample_uniform_range(
                        (0.0, _TWO_PI), (batch_size, num_pairs), rng=generator, device=device, dtype=torch.float64
                    )  # [B, M]
                else:
                    phi0 = torch.zeros((batch_size, num_pairs), dtype=torch.float64, device=device)

                if self.cfo_range != (0.0, 0.0) or self.phase_noise_std_range != (0.0, 0.0):
                    t_idx = torch.arange(seq_len, dtype=torch.float64, device=device)[None, None, :]  # [1, 1, L]
                    phase = phi0[:, :, None] + _TWO_PI * cfo[:, :, None] * t_idx  # [B, M, L]
                    if self.phase_noise_std_range != (0.0, 0.0):
                        pn_steps = torch.randn(
                            (batch_size, num_pairs, seq_len),
                            generator=generator,
                            device=device,
                            dtype=torch.float64,
                        ) * pn_std[:, :, None]  # [B, M, L]
                        phase = phase + torch.cumsum(pn_steps, dim=-1)
                    wrapped = torch.remainder(phase, _TWO_PI)  # [B, M, L]
                    rot_cos = torch.cos(wrapped)
                    rot_sin = torch.sin(wrapped)
                    next_re = sig_re * rot_cos - sig_im * rot_sin
                    next_im = sig_re * rot_sin + sig_im * rot_cos
                    sig_re, sig_im = next_re, next_im
                samples_meta["cfo_cycles_per_sample"] = cfo.to(dtype=torch.float32)
                samples_meta["phase_noise_std"] = pn_std.to(dtype=torch.float32)

                # 3. Receiver I/Q gain and quadrature phase imbalance (memoryless).
                gain_db = sample_uniform_range(
                    self.iq_gain_imbalance_db_range,
                    (batch_size, num_pairs),
                    rng=generator,
                    device=device,
                    dtype=torch.float64,
                )  # [B, M]
                phase_imb = sample_uniform_range(
                    self.iq_phase_imbalance_rad_range,
                    (batch_size, num_pairs),
                    rng=generator,
                    device=device,
                    dtype=torch.float64,
                )  # [B, M]
                if self.iq_gain_imbalance_db_range != (0.0, 0.0) or self.iq_phase_imbalance_rad_range != (0.0, 0.0):
                    g_i = torch.pow(10.0, gain_db / 40.0)[:, :, None]  # [B, M, 1]
                    g_q = torch.pow(10.0, -gain_db / 40.0)[:, :, None]  # [B, M, 1]
                    cos_p = torch.cos(phase_imb)[:, :, None]
                    sin_p = torch.sin(phase_imb)[:, :, None]
                    imb_re = g_i * sig_re
                    imb_im = g_q * (sig_im * cos_p + sig_re * sin_p)
                    sig_re, sig_im = imb_re, imb_im
                samples_meta["iq_gain_imbalance_db"] = gain_db.to(dtype=torch.float32)
                samples_meta["iq_phase_imbalance_rad"] = phase_imb.to(dtype=torch.float32)

                # 4. Optional co-channel CW/chirp jammer calibrated strictly to noise floor sigma^2.
                if self.jammer_prob > 0.0:
                    has_jammer = (
                        torch.rand((batch_size, num_pairs), generator=generator, device=device)
                        < self.jammer_prob
                    )  # [B, M]
                    jsr_db = sample_uniform_range(
                        self.jammer_jsr_db_range,
                        (batch_size, num_pairs),
                        rng=generator,
                        device=device,
                        dtype=torch.float64,
                    )  # [B, M]
                    j_amp = noise_floor_std.to(dtype=torch.float64)[:, None] * torch.pow(
                        10.0, jsr_db / 20.0
                    )  # [B, M]
                    j_amp = torch.where(has_jammer, j_amp, torch.zeros_like(j_amp))
                    j_freq = sample_uniform_range(
                        (-0.35, 0.35), (batch_size, num_pairs), rng=generator, device=device, dtype=torch.float64
                    )
                    j_phase0 = sample_uniform_range(
                        (0.0, _TWO_PI), (batch_size, num_pairs), rng=generator, device=device, dtype=torch.float64
                    )
                    t_idx = torch.arange(seq_len, dtype=torch.float64, device=device)[None, None, :]
                    j_phase = torch.remainder(j_phase0[:, :, None] + _TWO_PI * j_freq[:, :, None] * t_idx, _TWO_PI)
                    sig_re = sig_re + j_amp[:, :, None] * torch.cos(j_phase)
                    sig_im = sig_im + j_amp[:, :, None] * torch.sin(j_phase)
                    samples_meta["jammer_active"] = has_jammer
                    samples_meta["jammer_jsr_db"] = jsr_db.to(dtype=torch.float32)

                # 5. Noise-floor-first complex AWGN: E[n_I^2] = E[n_Q^2] = sigma^2 / 2.
                if self.add_awgn:
                    per_comp_std = noise_floor_std.to(dtype=torch.float64)[:, None, None] / math.sqrt(2.0)
                    noise_re = torch.randn(
                        (batch_size, num_pairs, seq_len),
                        generator=generator,
                        device=device,
                        dtype=torch.float64,
                    ) * per_comp_std
                    noise_im = torch.randn(
                        (batch_size, num_pairs, seq_len),
                        generator=generator,
                        device=device,
                        dtype=torch.float64,
                    ) * per_comp_std
                    out_re = sig_re + noise_re
                    out_im = sig_im + noise_im
                    # Strictly retrospective realized finite-window SNR logging.
                    if seq_len > 0:
                        sig_pow = (sig_re.square() + sig_im.square()).mean(dim=-1)  # [B, M]
                        noi_pow = (noise_re.square() + noise_im.square()).mean(dim=-1)  # [B, M]
                        realized_snr_db = 10.0 * torch.log10(
                            sig_pow.clamp(min=1e-24) / noi_pow.clamp(min=1e-24)
                        )  # [B, M]
                        samples_meta["realized_snr_db"] = realized_snr_db.to(dtype=torch.float32)
                else:
                    out_re, out_im = sig_re, sig_im

                out_x = torch.empty_like(signal)  # [B, 2M, L]
                out_x[:, 0::2, :] = out_re.to(dtype=signal.dtype)
                out_x[:, 1::2, :] = out_im.to(dtype=signal.dtype)
            else:
                # representation == "passband" (strictly real impairments only)
                sig_r = signal.to(dtype=torch.float64)  # [B, M, L]
                if self.jammer_prob > 0.0:
                    has_jammer = (
                        torch.rand((batch_size, channels), generator=generator, device=device)
                        < self.jammer_prob
                    )  # [B, M]
                    jsr_db = sample_uniform_range(
                        self.jammer_jsr_db_range,
                        (batch_size, channels),
                        rng=generator,
                        device=device,
                        dtype=torch.float64,
                    )
                    j_amp = (
                        noise_floor_std.to(dtype=torch.float64)[:, None]
                        * math.sqrt(2.0)
                        * torch.pow(10.0, jsr_db / 20.0)
                    )
                    j_amp = torch.where(has_jammer, j_amp, torch.zeros_like(j_amp))
                    j_freq = sample_uniform_range(
                        (0.05, 0.45), (batch_size, channels), rng=generator, device=device, dtype=torch.float64
                    )
                    j_phase0 = sample_uniform_range(
                        (0.0, _TWO_PI), (batch_size, channels), rng=generator, device=device, dtype=torch.float64
                    )
                    t_idx = torch.arange(seq_len, dtype=torch.float64, device=device)[None, None, :]
                    j_phase = torch.remainder(j_phase0[:, :, None] + _TWO_PI * j_freq[:, :, None] * t_idx, _TWO_PI)
                    sig_r = sig_r + j_amp[:, :, None] * torch.cos(j_phase)
                    samples_meta["jammer_active"] = has_jammer
                    samples_meta["jammer_jsr_db"] = jsr_db.to(dtype=torch.float32)

                if self.add_awgn:
                    noise_r = torch.randn(
                        (batch_size, channels, seq_len),
                        generator=generator,
                        device=device,
                        dtype=torch.float64,
                    ) * noise_floor_std.to(dtype=torch.float64)[:, None, None]
                    out_r = sig_r + noise_r
                    if seq_len > 0:
                        sig_pow = sig_r.square().mean(dim=-1)  # [B, M]
                        noi_pow = noise_r.square().mean(dim=-1)  # [B, M]
                        realized_snr_db = 10.0 * torch.log10(
                            sig_pow.clamp(min=1e-24) / noi_pow.clamp(min=1e-24)
                        )
                        samples_meta["realized_snr_db"] = realized_snr_db.to(dtype=torch.float32)
                else:
                    out_r = sig_r
                out_x = out_r.to(dtype=signal.dtype)  # [B, M, L]

        out_contract = views_invalidate_binary(contract, True)
        meta: dict[str, Any] = {
            "view": "RFChannelView",
            "representation": self.representation,
            "seed": seed,
            "samples": samples_meta,
            "process": process_meta,
        }
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=out_x,
            meta=meta,
            contract=out_contract,
            preserve_alignment=True,
        )


class IQToPassbandView(View):
    """Strictly causal I/Q upconversion ``[B, 2M, L] -> [B, M, L]`` with anti-aliasing guard.

    Computes ``y_m[t] = sqrt(2) * (I_m[t] * cos(2π f_c t + phi_0) - Q_m[t] * sin(2π f_c t + phi_0))``
    in ``float64`` (preserving average power) and collapses the pair-aligned
    ``ChannelContract`` from ``2M`` channels to ``M``.

    Enforces ``bandwidth / 2 < carrier_freq < 0.5 - bandwidth / 2`` (R6).
    """

    def __init__(
        self,
        *,
        carrier_freq: float,
        bandwidth: float,
        initial_phase: float = 0.0,
    ) -> None:
        super().__init__()
        if isinstance(carrier_freq, bool) or not math.isfinite(float(carrier_freq)):
            raise ValueError(f"carrier_freq must be finite, got {carrier_freq!r}.")
        if isinstance(bandwidth, bool) or not math.isfinite(float(bandwidth)) or float(bandwidth) <= 0.0:
            raise ValueError(f"bandwidth must be finite and > 0, got {bandwidth!r}.")
        if isinstance(initial_phase, bool) or not math.isfinite(float(initial_phase)):
            raise ValueError(f"initial_phase must be finite, got {initial_phase!r}.")
        fc = float(carrier_freq)
        bw = float(bandwidth)
        if not (0.5 * bw < fc < 0.5 - 0.5 * bw):
            raise ValueError(
                f"IQToPassbandView anti-aliasing violation: require "
                f"BW/2 ({0.5 * bw:.4f}) < carrier_freq ({fc:.4f}) < 0.5 - BW/2 ({0.5 - 0.5 * bw:.4f})."
            )
        self.carrier_freq = fc
        self.bandwidth = bw
        self.initial_phase = float(initial_phase)

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Upconvert stacked I/Q pairs ``[B, 2M, L]`` to real passband ``[B, M, L]``."""
        if isinstance(input_state, LatentState):
            raise TypeError("IQToPassbandView expects an Observation, got LatentState.")
        process_meta = utils_extract_process_meta(input_state.meta)
        contract_dropped = _check_input_firewall(input_state.meta, name="IQToPassbandView")
        signal = input_state.x  # [B, 2M, L]
        if signal.ndim != 3:
            raise ValueError(
                f"IQToPassbandView expects x [B, 2M, L], got {tuple(signal.shape)}."
            )
        if signal.is_complex() or not signal.is_floating_point():
            raise TypeError(
                f"IQToPassbandView expects real floating-point stacked I/Q tensor, got {signal.dtype}."
            )
        batch_size, channels, seq_len = signal.shape
        if channels % 2 != 0:
            raise ValueError(
                f"IQToPassbandView requires even channel count C=2M, got C={channels}."
            )
        contract = input_state.contract
        if contract is not None:
            contract.validate_for_signal(signal, name="IQToPassbandView")
            _validate_iq_pair_contract(contract, name="IQToPassbandView")

        with torch.amp.autocast(device_type=_autocast_device_type(signal.device), enabled=False):
            sig_re = signal[:, 0::2, :].to(dtype=torch.float64)  # [B, M, L]
            sig_im = signal[:, 1::2, :].to(dtype=torch.float64)  # [B, M, L]
            t_idx = torch.arange(seq_len, dtype=torch.float64, device=signal.device)[None, None, :]  # [1, 1, L]
            phase = torch.remainder(
                self.initial_phase + _TWO_PI * self.carrier_freq * t_idx, _TWO_PI
            )  # [1, 1, L]
            passband = math.sqrt(2.0) * (
                sig_re * torch.cos(phase) - sig_im * torch.sin(phase)
            )  # [B, M, L]
            out_x = passband.to(dtype=signal.dtype)

        out_contract: ChannelContract | None = None
        if contract is not None:
            assert contract.is_categorical is not None
            out_contract = ChannelContract(
                channel_mask=contract.channel_mask[:, 0::2],
                target_mask=contract.target_mask[:, 0::2],
                known_future_mask=contract.known_future_mask[:, 0::2],
                is_binary=torch.zeros((batch_size, channels // 2), dtype=torch.bool, device=signal.device),
                obs_mask=contract.obs_mask[:, 0::2, :],
                origin=contract.origin,
                future_cutoff=contract.future_cutoff[:, 0::2],
                is_categorical=torch.zeros((batch_size, channels // 2), dtype=torch.bool, device=signal.device),
            )
            out_contract.validate_for_signal(out_x, name="IQToPassbandView")

        meta: dict[str, Any] = {
            "view": "IQToPassbandView",
            "representation": "passband",
            "carrier_freq": self.carrier_freq,
            "bandwidth": self.bandwidth,
            "process": process_meta,
        }
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=out_x,
            meta=meta,
            contract=out_contract,
            preserve_alignment=True,
        )


class ComplexPowerNormalizeView(View):
    """Joint per-pair RMS normalization over ``t < min(origin, future_cutoff)`` (R6).

    Applies identical real gain to ``I`` and ``Q`` without per-channel centering
    so complex constellation symmetry and CFO phase-rotation equivariance are
    preserved. Marks ``firewall_has_origin_fitted_transform = True`` and rejects
    any upstream ``VariatePermutationView``.

    Lean: ``lean/Aiono/Spectral/RF.lean`` (CFO power invariance and equal-gain
    commutativity iff ``g_I == g_Q``).
    """

    def __init__(self, *, return_stats_in_meta: bool = True) -> None:
        super().__init__()
        if not isinstance(return_stats_in_meta, bool):
            raise TypeError(
                f"return_stats_in_meta must be a bool, got {type(return_stats_in_meta).__name__}."
            )
        self.return_stats_in_meta = return_stats_in_meta

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Scale each I/Q pair jointly by its causal prefix RMS."""
        if isinstance(input_state, LatentState):
            raise TypeError("ComplexPowerNormalizeView expects an Observation, got LatentState.")
        process_meta = utils_extract_process_meta(input_state.meta)
        contract_dropped = _check_input_firewall(
            input_state.meta, name="ComplexPowerNormalizeView"
        )
        prior_views = input_state.meta.get("views")
        has_upstream_perm = input_state.meta.get("view") == "VariatePermutationView" or (
            isinstance(prior_views, list)
            and any(
                isinstance(entry, dict) and entry.get("view") == "VariatePermutationView"
                for entry in prior_views
            )
        )
        if has_upstream_perm:
            raise ValueError(
                "ComplexPowerNormalizeView cannot follow VariatePermutationView "
                "(apply ComplexPowerNormalizeView before channel permutation)."
            )

        signal = input_state.x  # [B, 2M, L]
        if signal.ndim != 3:
            raise ValueError(
                f"ComplexPowerNormalizeView expects x [B, 2M, L], got {tuple(signal.shape)}."
            )
        if signal.is_complex() or not signal.is_floating_point():
            raise TypeError(
                f"ComplexPowerNormalizeView expects real floating-point stacked I/Q tensor, "
                f"got {signal.dtype}."
            )
        batch_size, channels, seq_len = signal.shape
        if channels % 2 != 0:
            raise ValueError(
                f"ComplexPowerNormalizeView requires even channel count C=2M, got C={channels}."
            )
        contract = input_state.contract
        if contract is not None:
            contract.validate_for_signal(signal, name="ComplexPowerNormalizeView")
            _validate_iq_pair_contract(contract, name="ComplexPowerNormalizeView")

        with torch.amp.autocast(device_type=_autocast_device_type(signal.device), enabled=False):
            sig_re = signal[:, 0::2, :].to(dtype=torch.float64)  # [B, M, L]
            sig_im = signal[:, 1::2, :].to(dtype=torch.float64)  # [B, M, L]
            if contract is not None:
                t_idx = torch.arange(seq_len, device=signal.device)[None, None, :]  # [1, 1, L]
                pair_cutoff = torch.minimum(
                    contract.origin[:, None], contract.future_cutoff[:, 0::2]
                )  # [B, M]
                pair_obs = contract.obs_mask[:, 0::2, :] & contract.obs_mask[:, 1::2, :]  # [B, M, L]
                pair_active = contract.channel_mask[:, 0::2]  # [B, M]
                stats_mask = (
                    pair_obs
                    & pair_active[:, :, None]
                    & (t_idx < pair_cutoff[:, :, None])
                    & torch.isfinite(sig_re)
                    & torch.isfinite(sig_im)
                )  # [B, M, L]
            else:
                stats_mask = torch.isfinite(sig_re) & torch.isfinite(sig_im)  # [B, M, L]
                pair_active = torch.ones(
                    (batch_size, channels // 2), dtype=torch.bool, device=signal.device
                )

            safe_re = torch.where(stats_mask, sig_re, torch.zeros_like(sig_re))
            safe_im = torch.where(stats_mask, sig_im, torch.zeros_like(sig_im))
            max_abs = torch.maximum(safe_re.abs(), safe_im.abs()).amax(dim=-1, keepdim=True)  # [B, M, 1]
            safe_pre = torch.where(max_abs > 0.0, max_abs, torch.ones_like(max_abs))
            scaled_re = safe_re / safe_pre
            scaled_im = safe_im / safe_pre
            count = stats_mask.sum(dim=-1, keepdim=True)  # [B, M, 1]
            safe_count = count.clamp(min=1).to(dtype=torch.float64)
            mean_sq_scaled = (scaled_re.square() + scaled_im.square()).sum(
                dim=-1, keepdim=True
            ) / safe_count  # [B, M, 1]
            rms_scaled = torch.sqrt(mean_sq_scaled)
            rms = rms_scaled * safe_pre  # [B, M, 1]
            min_rms = 16.0 * torch.finfo(signal.dtype).eps * max_abs
            valid = pair_active[:, :, None] & (count > 0) & (rms > min_rms)  # [B, M, 1]
            scale_f64 = torch.where(valid, rms, torch.ones_like(rms))  # [B, M, 1]

            norm_re_unscaled = sig_re / scale_f64
            norm_im_unscaled = sig_im / scale_f64
            norm_re_scaled = (sig_re / safe_pre) / torch.where(valid, rms_scaled, torch.ones_like(rms_scaled))
            norm_im_scaled = (sig_im / safe_pre) / torch.where(valid, rms_scaled, torch.ones_like(rms_scaled))
            use_scaled = valid & (safe_pre > 1e150)
            norm_re = torch.where(use_scaled, norm_re_scaled, norm_re_unscaled)
            norm_im = torch.where(use_scaled, norm_im_scaled, norm_im_unscaled)
            apply_mask = valid & pair_obs if contract is not None else valid
            norm_re = torch.where(apply_mask, norm_re, sig_re)
            norm_im = torch.where(apply_mask, norm_im, sig_im)

            out_x = torch.empty_like(signal)  # [B, 2M, L]
            out_x[:, 0::2, :] = norm_re.to(dtype=signal.dtype)
            out_x[:, 1::2, :] = norm_im.to(dtype=signal.dtype)

        meta: dict[str, Any] = {
            "view": "ComplexPowerNormalizeView",
            "firewall_has_origin_fitted_transform": True,
            "process": process_meta,
        }
        if self.return_stats_in_meta:
            meta["samples"] = {
                "scale": scale_f64.squeeze(-1),
            }
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=out_x,
            meta=meta,
            contract=contract,
            preserve_alignment=True,
        )
