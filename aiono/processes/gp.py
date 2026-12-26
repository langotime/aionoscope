"""Tier-1 batched spectral Gaussian Process root generator on GPU.

Design note:
    Inspired by the spectral GP formulation in ``Abel-ai-lab/Simons``
    (``6e90b7ed``, Apache-2.0). This clean-room PyTorch implementation uses
    oversampled 7-smooth cuFFT buffers (``fft_len >= 2 * (H + L)``) with
    analytical Parseval variance normalization (zero whole-window
    standardization, zero Cholesky decompositions, and zero PD retry syncs),
    plus exact Davies-Harte circulant embedding for fGn/fBm.

Lean: ``lean/Aiono/GP/{Kernels,Circulant,Sampling}.lean``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from ._scan import _autocast_device_type
from ._tier1_common import (
    emit_root_outputs,
    next_7_smooth,
    parseval_unit_variance_irfft,
    record_tier1_meta,
    sample_hermitian_unit_noise,
    sample_log_uniform_range,
    sample_normalized_probs,
    sample_uniform_range,
    validate_range,
    validate_tier1_dims,
    validate_unique_names,
)
from .graph import (
    ProcessNode,
    ProcessState,
    _HostProbsCache,
    _derive_host_seed_from_rng,
    _normalize_host_probs,
    _stable_name_salt,
)
from ..core.rng import rng_derive_seed

SUPPORTED_GP_KERNELS: tuple[str, ...] = (
    "rbf",
    "matern05",
    "matern15",
    "matern25",
    "periodic",
    "fgn",
    "fbm",
)
EXTENDED_GP_KERNELS: tuple[str, ...] = SUPPORTED_GP_KERNELS + ("rq",)
SUPPORTED_COMPOSITIONAL_OPS: tuple[str, ...] = ("add", "mul")
_STATIONARY_SPECTRAL_KERNELS = frozenset({"rbf", "matern05", "matern15", "matern25"})


class SpectralGPNode(ProcessNode):
    """Generate ``[B, C, H + L]`` Gaussian Process samples via batched 7-smooth FFT.

    Covers RBF, Matérn (``nu in {0.5, 1.5, 2.5}``), random-phase Periodic
    harmonics, exact Davies-Harte fGn/fBm (``H in [0.1, 0.9]``), opt-in
    circulant-embedding Rational Quadratic (``"rq"``, using PSD eigenvalue
    clamping renormalized to exact unit marginal variance whenever negative
    eigenvalues occur, e.g. large ``ell`` relative to ``T`` or the 16,384
    padding cap; covariance tails are approximate when clamped), and opt-in online
    stationary composition (``"+"`` / ``"*"`` before trends and white noise;
    note that products of independent unit-variance Gaussians are non-Gaussian
    with unit marginal variance). All scaling is analytical (Parseval energy /
    theoretical variance) with no whole-window standardization.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        kernels: Sequence[str] = SUPPORTED_GP_KERNELS,
        kernel_weights: Sequence[float] | None = None,
        lengthscale_range: tuple[float, float] | None = None,
        lengthscale_frac_range: tuple[float, float] | None = None,
        period_range: tuple[float, float] | None = None,
        period_frac_range: tuple[float, float] | None = None,
        periodic_smoothness_range: tuple[float, float] = (0.7, 2.5),
        num_harmonics: int = 8,
        hurst_range: tuple[float, float] = (0.15, 0.85),
        alpha_range: tuple[float, float] = (0.3, 4.0),
        compositional_prob: float = 0.0,
        compositional_ops: Sequence[str] = SUPPORTED_COMPOSITIONAL_OPS,
        fft_oversample: int = 2,
        linear_trend_prob: float = 0.25,
        linear_trend_std: float = 0.5,
        quad_trend_prob: float = 0.15,
        quad_trend_std: float = 0.3,
        white_noise_std_range: tuple[float, float] = (0.0, 0.1),
        pack_kernels: bool = False,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "SpectralGPNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
        )
        kernel_tuple = tuple(kernels)
        validate_unique_names(
            kernel_tuple, allowed=EXTENDED_GP_KERNELS, context="SpectralGPNode"
        )
        comp_ops_tuple = tuple(compositional_ops)
        validate_unique_names(
            comp_ops_tuple,
            allowed=SUPPORTED_COMPOSITIONAL_OPS,
            context="SpectralGPNode.compositional_ops",
        )
        if not (0.0 <= float(compositional_prob) <= 1.0):
            raise ValueError(
                f"compositional_prob must lie in [0, 1], got {compositional_prob}."
            )
        if float(compositional_prob) > 0.0 and not any(
            name != "fbm" for name in kernel_tuple
        ):
            raise ValueError(
                "SpectralGPNode compositional_prob > 0 requires at least one stationary "
                "kernel (non-'fbm') in kernels."
            )
        if isinstance(fft_oversample, bool) or not isinstance(fft_oversample, int):
            raise TypeError(f"fft_oversample must be an int, got {type(fft_oversample).__name__}.")
        if fft_oversample < 2:
            raise ValueError(
                f"fft_oversample must be >= 2 to prevent circular wrap-around, got {fft_oversample}."
            )
        if isinstance(num_harmonics, bool) or not isinstance(num_harmonics, int) or num_harmonics < 1:
            raise ValueError(f"num_harmonics must be a positive int, got {num_harmonics!r}.")
        for prob_name, prob_val in (
            ("linear_trend_prob", linear_trend_prob),
            ("quad_trend_prob", quad_trend_prob),
        ):
            if not (0.0 <= float(prob_val) <= 1.0):
                raise ValueError(f"{prob_name} must lie in [0, 1], got {prob_val}.")
        for std_name, std_val in (
            ("linear_trend_std", linear_trend_std),
            ("quad_trend_std", quad_trend_std),
        ):
            if float(std_val) < 0.0:
                raise ValueError(f"{std_name} must be non-negative, got {std_val}.")

        hurst_low, hurst_high = validate_range(hurst_range, name="hurst_range", positive=True)
        if not (0.1 <= hurst_low and hurst_high <= 0.9):
            raise ValueError(
                f"hurst_range must lie inside [0.1, 0.9], got {hurst_range}."
            )

        if lengthscale_range is not None and lengthscale_frac_range is not None:
            raise ValueError(
                "Specify either lengthscale_range or lengthscale_frac_range, not both."
            )
        if period_range is not None and period_frac_range is not None:
            raise ValueError(
                "Specify either period_range or period_frac_range, not both."
            )
        if lengthscale_frac_range is not None:
            ls_flo, ls_fhi = validate_range(
                lengthscale_frac_range, name="lengthscale_frac_range", positive=True
            )
            ls_lo = max(1.0, ls_flo * float(seq_len))
            ls_hi = max(ls_lo, ls_fhi * float(seq_len))
            resolved_ls = (ls_lo, ls_hi)
        else:
            resolved_ls = validate_range(
                (4.0, 64.0) if lengthscale_range is None else lengthscale_range,
                name="lengthscale_range",
                positive=True,
            )
        if period_frac_range is not None:
            p_flo, p_fhi = validate_range(
                period_frac_range, name="period_frac_range", positive=True
            )
            p_lo = max(2.0, p_flo * float(seq_len))
            p_hi = max(p_lo, p_fhi * float(seq_len))
            resolved_p = (p_lo, p_hi)
        else:
            resolved_p = validate_range(
                (12.0, 128.0) if period_range is None else period_range,
                name="period_range",
                positive=True,
            )

        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.kernels = kernel_tuple
        self.lengthscale_range = resolved_ls
        self.period_range = resolved_p
        ps_lo, ps_hi = validate_range(
            periodic_smoothness_range, name="periodic_smoothness_range", positive=True
        )
        ps_lo_f32 = float(torch.tensor(ps_lo, dtype=torch.float32).item())
        ps_hi_f32 = float(torch.tensor(ps_hi, dtype=torch.float32).item())
        if not (ps_lo_f32 > 0.0 and math.isfinite(ps_hi_f32)):
            raise ValueError(
                "periodic_smoothness_range must remain finite and strictly positive in float32, "
                f"got {periodic_smoothness_range}."
            )
        self.periodic_smoothness_range = (ps_lo, ps_hi)
        self.num_harmonics = num_harmonics
        self.hurst_range = (hurst_low, hurst_high)
        self.alpha_range = validate_range(alpha_range, name="alpha_range", positive=True)
        self.compositional_prob = float(compositional_prob)
        self.compositional_ops = comp_ops_tuple
        self.fft_len = next_7_smooth(max(fft_oversample * total_len, 64))
        self.dh_pad_len = next_7_smooth(total_len)
        self.linear_trend_prob = float(linear_trend_prob)
        self.linear_trend_std = float(linear_trend_std)
        self.quad_trend_prob = float(quad_trend_prob)
        self.quad_trend_std = float(quad_trend_std)
        self.white_noise_std_range = validate_range(
            white_noise_std_range, name="white_noise_std_range", positive=False
        )
        if not isinstance(pack_kernels, bool):
            raise TypeError(
                f"pack_kernels must be a bool, got {type(pack_kernels).__name__}."
            )
        self.pack_kernels = pack_kernels
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name
        self._pack_salt = _stable_name_salt(f"spectral_gp_pack:{node_name}")

        probs = sample_normalized_probs(
            kernel_weights, len(self.kernels), name="SpectralGPNode"
        )
        self.register_buffer("kernel_probs", probs)
        host_probs = _normalize_host_probs(self.kernel_probs, name="SpectralGPNode")
        self._probs_cache = _HostProbsCache(host_probs, self.kernel_probs)
        omega = 2.0 * math.pi * torch.fft.rfftfreq(self.fft_len, d=1.0)  # [fft_len // 2 + 1]
        self.register_buffer("omega", omega.to(dtype=torch.float32))
        t_idx = torch.arange(total_len, dtype=torch.int64)  # [H + L]
        self.register_buffer("time_idx", t_idx)
        t_rel = (t_idx.to(dtype=torch.float32) - float(history_len)) / float(max(seq_len, 1))  # [H + L]
        self.register_buffer("time_rel", t_rel)
        dh_lags = torch.arange(self.dh_pad_len + 1, dtype=torch.int64)  # [pad + 1]
        self.register_buffer("dh_lags", dh_lags)
        # Non-persistent extended circulant grid for long-lengthscale RQ kernels (zero impact on legacy state_dict).
        # Guarantee rq_pad_len >= dh_pad_len >= total_len even when 8 * total_len exceeds the 16,384 cap.
        rq_pad_len = max(
            self.dh_pad_len,
            next_7_smooth(min(max(8 * total_len, 8 * int(math.ceil(resolved_ls[1]))), 16384)),
        )
        self.rq_pad_len = rq_pad_len
        if "rq" in self.kernels:
            self.register_buffer(
                "rq_lags",
                torch.arange(rq_pad_len + 1, dtype=torch.int64),
                persistent=False,
            )

    def _get_host_kernel_probs(self) -> tuple[float, ...]:
        return self._probs_cache.get(self.kernel_probs, name="SpectralGPNode")

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if hasattr(self, "_probs_cache") and isinstance(self.kernel_probs, torch.Tensor):
            self._probs_cache.flush_for_pickle(self.kernel_probs, name="SpectralGPNode")
        result = super()._apply(fn, recurse=recurse)
        if hasattr(self, "_probs_cache") and isinstance(self.kernel_probs, torch.Tensor):
            self._probs_cache.rebind_after_apply(self.kernel_probs)
        return result

    def __getstate__(self) -> dict[str, Any]:
        if hasattr(self, "_probs_cache") and isinstance(self.kernel_probs, torch.Tensor):
            self._probs_cache.flush_for_pickle(self.kernel_probs, name="SpectralGPNode")
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if hasattr(self, "kernel_probs") and isinstance(self.kernel_probs, torch.Tensor):
            if hasattr(self, "_probs_cache"):
                self._probs_cache.rebind_after_apply(self.kernel_probs)
            else:
                self._probs_cache = _HostProbsCache(
                    _normalize_host_probs(self.kernel_probs, name="SpectralGPNode"),
                    self.kernel_probs,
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
        raw_probs = state_dict.get(prefix + "kernel_probs")
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if hasattr(self, "_probs_cache") and isinstance(self.kernel_probs, torch.Tensor):
            self._probs_cache.on_load_state_dict(
                raw_probs, self.kernel_probs, name="SpectralGPNode"
            )

    def _sample_stationary_spectral(
        self,
        kernel_ids: torch.Tensor,
        lengthscales: torch.Tensor,
        *,
        rng: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        omega_sq = (self.omega.to(device=device, dtype=torch.float32) ** 2)[None, None, :]  # [1, 1, F]
        ls = lengthscales[:, :, None]  # [B, C, 1]
        ls_sq = ls * ls  # [B, C, 1]
        psd = torch.zeros(
            (*kernel_ids.shape, self.omega.shape[0]),
            device=device,
            dtype=torch.float32,
        )  # [B, C, F]

        for idx, kernel_name in enumerate(self.kernels):
            if kernel_name not in _STATIONARY_SPECTRAL_KERNELS:
                continue
            if kernel_name == "rbf":
                k_psd = torch.exp(-0.5 * ls_sq * omega_sq)  # [B, C, F]
            elif kernel_name == "matern05":
                k_psd = 1.0 / (1.0 + ls_sq * omega_sq)  # [B, C, F]
            elif kernel_name == "matern15":
                lam_sq = 3.0 / ls_sq  # [B, C, 1]
                k_psd = (lam_sq / (lam_sq + omega_sq)) ** 2  # [B, C, F]
            elif kernel_name == "matern25":
                lam_sq = 5.0 / ls_sq  # [B, C, 1]
                k_psd = (lam_sq / (lam_sq + omega_sq)) ** 3  # [B, C, F]
            else:
                raise ValueError(
                    f"Unexpected stationary spectral kernel '{kernel_name}' in SpectralGPNode."
                )
            mask = (kernel_ids == idx)[:, :, None]  # [B, C, 1]
            psd = torch.where(mask, k_psd, psd)  # [B, C, F]

        # For non-stationary rows, substitute unit flat spectrum so Parseval denom stays positive.
        stationary_ids = [
            idx for idx, name in enumerate(self.kernels) if name in _STATIONARY_SPECTRAL_KERNELS
        ]
        is_stationary = torch.zeros_like(kernel_ids, dtype=torch.bool)  # [B, C]
        for idx in stationary_ids:
            is_stationary = is_stationary | (kernel_ids == idx)
        psd = torch.where(is_stationary[:, :, None], psd, torch.ones_like(psd))  # [B, C, F]

        full = parseval_unit_variance_irfft(psd, self.fft_len, rng=rng, device=device)  # [B, C, fft_len]
        return full[:, :, : self.total_len]  # [B, C, H + L]

    def _sample_periodic_harmonics(
        self,
        batch_size: int,
        periods: torch.Tensor,
        smoothness: torch.Tensor,
        *,
        rng: torch.Generator,
        device: torch.device,
        channels: int | None = None,
    ) -> torch.Tensor:
        num_channels = self.channels if channels is None else channels
        h_f64_1d = torch.arange(
            1, self.num_harmonics + 1, device=device, dtype=torch.float64
        )  # [Nh]
        s_f64 = smoothness.to(dtype=torch.float64)[:, :, None]  # [B, C, 1]
        log_w = -0.5 * (h_f64_1d[None, None, :] / s_f64).square() - 2.0 * torch.log(
            h_f64_1d[None, None, :]
        )  # [B, C, Nh]
        weights = torch.softmax(log_w, dim=-1).to(dtype=torch.float32)  # [B, C, Nh]
        stds = torch.sqrt(weights)  # [B, C, Nh]

        cos_coeffs = torch.randn(
            (batch_size, num_channels, self.num_harmonics),
            generator=rng,
            device=device,
            dtype=torch.float32,
        ) * stds  # [B, C, Nh]
        sin_coeffs = torch.randn(
            (batch_size, num_channels, self.num_harmonics),
            generator=rng,
            device=device,
            dtype=torch.float32,
        ) * stds  # [B, C, Nh]

        t_f64 = self.time_idx.to(device=device, dtype=torch.float64)[None, None, None, :]  # [1, 1, 1, H + L]
        p_f64 = periods.to(dtype=torch.float64)[:, :, None, None]  # [B, C, 1, 1]
        h_f64 = h_f64_1d[None, None, :, None]  # [1, 1, Nh, 1]
        frac = torch.remainder((t_f64 * h_f64) / p_f64, 1.0)  # [B, C, Nh, H + L]
        angles = (2.0 * math.pi * frac).to(dtype=torch.float32)  # [B, C, Nh, H + L]
        signal = (
            cos_coeffs[:, :, :, None] * torch.cos(angles)
            + sin_coeffs[:, :, :, None] * torch.sin(angles)
        ).sum(dim=2)  # [B, C, H + L]
        return signal

    def _sample_fgn_davies_harte(
        self,
        hurst: torch.Tensor,
        *,
        rng: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        # Compute fGn autocovariance in float64 to avoid catastrophic cancellation at large lags.
        lags = self.dh_lags.to(device=device, dtype=torch.float64)[None, None, :]  # [1, 1, pad + 1]
        two_h = (2.0 * hurst.to(dtype=torch.float64))[:, :, None]  # [B, C, 1]
        gamma = 0.5 * (
            (lags + 1.0).pow(two_h)
            - 2.0 * lags.pow(two_h)
            + (lags - 1.0).abs().pow(two_h)
        )  # [B, C, pad + 1]
        first_row = torch.cat(
            [gamma, gamma[:, :, 1:-1].flip(dims=(-1,))],
            dim=-1,
        )  # [B, C, 2 * pad]
        dh_len = int(first_row.shape[-1])
        eigvals = torch.fft.rfft(first_row, dim=-1).real.clamp(min=0.0).to(dtype=torch.float32)  # [B, C, pad + 1]
        noise = sample_hermitian_unit_noise(
            hurst.shape,
            dh_len,
            rng=rng,
            device=device,
            dtype=torch.float32,
        )  # [B, C, pad + 1]
        fgn_full = torch.fft.irfft(noise * torch.sqrt(eigvals), n=dh_len, norm="ortho")  # [B, C, 2 * pad]
        return fgn_full[:, :, : self.total_len]  # [B, C, H + L]

    def _sample_rq_circulant(
        self,
        lengthscales: torch.Tensor,
        alpha: torch.Tensor,
        *,
        rng: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        """Circulant embedding of ``k_RQ(tau) = (1 + tau^2 / (2 alpha ell^2))^(-alpha)`` on an extended grid."""
        lags = self.rq_lags.to(device=device, dtype=torch.float64)[None, None, :]  # [1, 1, rq_pad + 1]
        alpha_f64 = alpha.to(dtype=torch.float64)[:, :, None]  # [B, C, 1]
        ls_f64 = lengthscales.to(dtype=torch.float64)[:, :, None]  # [B, C, 1]
        denom = 2.0 * alpha_f64 * ls_f64 * ls_f64  # [B, C, 1]
        gamma = (1.0 + (lags * lags) / denom).pow(-alpha_f64)  # [B, C, pad + 1]
        first_row = torch.cat(
            [gamma, gamma[:, :, 1:-1].flip(dims=(-1,))],
            dim=-1,
        )  # [B, C, 2 * pad]
        dh_len = int(first_row.shape[-1])
        raw_eigs = torch.fft.rfft(first_row, dim=-1).real.clamp(min=0.0)  # [B, C, pad + 1]
        # Renormalize clamped PSD spectrum to exact unit marginal variance.
        full_var = (
            raw_eigs[:, :, 0]
            + 2.0 * raw_eigs[:, :, 1:-1].sum(dim=-1)
            + raw_eigs[:, :, -1]
        ) / float(dh_len)  # [B, C]
        var_scale = torch.where(
            full_var > 0.0,
            full_var.clamp(min=1e-12).rsqrt(),
            torch.ones_like(full_var),
        )[:, :, None]
        eigvals = (raw_eigs * var_scale * var_scale).to(dtype=torch.float32)  # [B, C, pad + 1]
        noise = sample_hermitian_unit_noise(
            alpha.shape,
            dh_len,
            rng=rng,
            device=device,
            dtype=torch.float32,
        )  # [B, C, pad + 1]
        rq_full = torch.fft.irfft(noise * torch.sqrt(eigvals), n=dh_len, norm="ortho")  # [B, C, 2 * pad]
        return rq_full[:, :, : self.total_len]  # [B, C, H + L]

    def _sample_kernel_component(
        self,
        *,
        batch_size: int,
        device: torch.device,
        rng: torch.Generator,
        host_seed: int | None,
        stationary_only: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        shape_bc = (batch_size, self.channels)
        has_rq = "rq" in self.kernels

        def _stationary_weights_host() -> tuple[float, ...]:
            raw = self._get_host_kernel_probs()
            if not stationary_only:
                return raw
            filtered = [0.0 if name == "fbm" else w for name, w in zip(self.kernels, raw, strict=True)]
            total = sum(filtered)
            if total <= 0.0:
                eligible = [1.0 if name != "fbm" else 0.0 for name in self.kernels]
                total = sum(eligible)
                filtered = eligible
            return tuple(w / total for w in filtered)

        def _stationary_weights_dev() -> torch.Tensor:
            probs = self.kernel_probs.to(device=device, dtype=torch.float32)
            if not stationary_only:
                return probs
            keep = torch.tensor(
                [name != "fbm" for name in self.kernels],
                device=device,
                dtype=torch.bool,
            )  # [K]
            filtered = torch.where(keep, probs, torch.zeros_like(probs))
            total = filtered.sum()
            fallback = keep.to(dtype=torch.float32)
            use = torch.where(total > 0.0, filtered, fallback)
            return use / use.sum().clamp(min=1e-12)

        if self.pack_kernels:
            assert host_seed is not None
            lengthscales = sample_log_uniform_range(
                self.lengthscale_range, shape_bc, rng=rng, device=device
            )  # [B, C]
            periods = sample_log_uniform_range(
                self.period_range, shape_bc, rng=rng, device=device
            )  # [B, C]
            smoothness = sample_uniform_range(
                self.periodic_smoothness_range, shape_bc, rng=rng, device=device
            )  # [B, C]
            hurst = sample_uniform_range(
                self.hurst_range, shape_bc, rng=rng, device=device
            )  # [B, C]
            rq_alpha = (
                sample_log_uniform_range(self.alpha_range, shape_bc, rng=rng, device=device)
                if has_rq
                else None
            )  # [B, C] or None

            cpu_gen = torch.Generator(device="cpu").manual_seed(host_seed)
            host_probs = torch.tensor(_stationary_weights_host(), dtype=torch.float64)
            kernel_ids_cpu = torch.multinomial(
                host_probs,
                num_samples=batch_size * self.channels,
                replacement=True,
                generator=cpu_gen,
            )  # cpu int64[B * C]
            kernel_ids_list = kernel_ids_cpu.tolist()
            kernel_ids = (
                kernel_ids_cpu.reshape(shape_bc)
                if device.type == "cpu"
                else kernel_ids_cpu.reshape(shape_bc).to(device=device)
            )  # [B, C]

            stat_slots: list[int] = []
            stat_kids: list[int] = []
            per_slots: list[int] = []
            frac_slots: list[int] = []
            fbm_local_positions: list[int] = []
            rq_slots: list[int] = []
            for flat_pos, kid in enumerate(kernel_ids_list):
                kname = self.kernels[kid]
                if kname in _STATIONARY_SPECTRAL_KERNELS:
                    stat_slots.append(flat_pos)
                    stat_kids.append(kid)
                elif kname == "periodic":
                    per_slots.append(flat_pos)
                elif kname in ("fgn", "fbm"):
                    if kname == "fbm":
                        fbm_local_positions.append(len(frac_slots))
                    frac_slots.append(flat_pos)
                elif kname == "rq":
                    rq_slots.append(flat_pos)
                else:
                    raise ValueError(f"Unsupported kernel '{kname}' in SpectralGPNode.")

            total_slots = batch_size * self.channels
            signal_flat = torch.zeros(
                (total_slots, self.total_len),
                device=device,
                dtype=torch.float32,
            )  # [B*C, H + L]

            if stat_slots:
                s_idx = torch.tensor(stat_slots, device=device, dtype=torch.int64)  # [M_stat]
                s_k = torch.tensor(stat_kids, device=device, dtype=torch.int64)[:, None]  # [M_stat, 1]
                s_ls = lengthscales.reshape(-1)[s_idx][:, None]  # [M_stat, 1]
                stat_out = self._sample_stationary_spectral(
                    s_k, s_ls, rng=rng, device=device
                ).squeeze(1)  # [M_stat, H + L]
                signal_flat[s_idx] = stat_out

            if per_slots:
                p_idx = torch.tensor(per_slots, device=device, dtype=torch.int64)  # [M_per]
                p_per = periods.reshape(-1)[p_idx][:, None]  # [M_per, 1]
                p_sm = smoothness.reshape(-1)[p_idx][:, None]  # [M_per, 1]
                per_out = self._sample_periodic_harmonics(
                    len(per_slots),
                    p_per,
                    p_sm,
                    rng=rng,
                    device=device,
                    channels=1,
                ).squeeze(1)  # [M_per, H + L]
                signal_flat[p_idx] = per_out

            if frac_slots:
                f_idx = torch.tensor(frac_slots, device=device, dtype=torch.int64)  # [M_frac]
                f_h = hurst.reshape(-1)[f_idx][:, None]  # [M_frac, 1]
                fgn_out = self._sample_fgn_davies_harte(
                    f_h, rng=rng, device=device
                ).squeeze(1)  # [M_frac, H + L]
                if fbm_local_positions:
                    fbm_pos = torch.tensor(
                        fbm_local_positions, device=device, dtype=torch.int64
                    )  # [M_fbm]
                    fbm_scale = float(max(self.seq_len, 1)) ** (-f_h[fbm_pos, 0:1])  # [M_fbm, 1]
                    fgn_out[fbm_pos] = torch.cumsum(fgn_out[fbm_pos], dim=-1) * fbm_scale
                signal_flat[f_idx] = fgn_out

            if rq_slots:
                assert rq_alpha is not None
                r_idx = torch.tensor(rq_slots, device=device, dtype=torch.int64)  # [M_rq]
                r_ls = lengthscales.reshape(-1)[r_idx][:, None]  # [M_rq, 1]
                r_alpha = rq_alpha.reshape(-1)[r_idx][:, None]  # [M_rq, 1]
                rq_out = self._sample_rq_circulant(
                    r_ls, r_alpha, rng=rng, device=device
                ).squeeze(1)  # [M_rq, H + L]
                signal_flat[r_idx] = rq_out

            signal = signal_flat.reshape(batch_size, self.channels, self.total_len)  # [B, C, H + L]
        else:
            # Exact v1 draw order: kernel_ids FIRST, then lengthscales/periods/smoothness/hurst (+ alpha if "rq").
            kernel_ids = torch.multinomial(
                _stationary_weights_dev(),
                num_samples=batch_size * self.channels,
                replacement=True,
                generator=rng,
            ).reshape(shape_bc)  # [B, C]
            lengthscales = sample_log_uniform_range(
                self.lengthscale_range, shape_bc, rng=rng, device=device
            )  # [B, C]
            periods = sample_log_uniform_range(
                self.period_range, shape_bc, rng=rng, device=device
            )  # [B, C]
            smoothness = sample_uniform_range(
                self.periodic_smoothness_range, shape_bc, rng=rng, device=device
            )  # [B, C]
            hurst = sample_uniform_range(
                self.hurst_range, shape_bc, rng=rng, device=device
            )  # [B, C]
            rq_alpha = (
                sample_log_uniform_range(self.alpha_range, shape_bc, rng=rng, device=device)
                if has_rq
                else None
            )  # [B, C] or None

            signal = torch.zeros(
                (batch_size, self.channels, self.total_len),
                device=device,
                dtype=torch.float32,
            )  # [B, C, H + L]

            has_stationary = any(name in _STATIONARY_SPECTRAL_KERNELS for name in self.kernels)
            if has_stationary:
                stat_signal = self._sample_stationary_spectral(
                    kernel_ids, lengthscales, rng=rng, device=device
                )  # [B, C, H + L]
                stat_mask = torch.zeros(shape_bc, dtype=torch.bool, device=device)  # [B, C]
                for idx, name in enumerate(self.kernels):
                    if name in _STATIONARY_SPECTRAL_KERNELS:
                        stat_mask = stat_mask | (kernel_ids == idx)
                signal = torch.where(stat_mask[:, :, None], stat_signal, signal)

            if "periodic" in self.kernels:
                per_idx = self.kernels.index("periodic")
                per_signal = self._sample_periodic_harmonics(
                    batch_size, periods, smoothness, rng=rng, device=device
                )  # [B, C, H + L]
                signal = torch.where((kernel_ids == per_idx)[:, :, None], per_signal, signal)

            if "fgn" in self.kernels or "fbm" in self.kernels:
                fgn_signal = self._sample_fgn_davies_harte(hurst, rng=rng, device=device)  # [B, C, H + L]
                if "fgn" in self.kernels:
                    fgn_idx = self.kernels.index("fgn")
                    signal = torch.where((kernel_ids == fgn_idx)[:, :, None], fgn_signal, signal)
                if "fbm" in self.kernels:
                    fbm_idx = self.kernels.index("fbm")
                    fbm_scale = float(max(self.seq_len, 1)) ** (-hurst[:, :, None])  # [B, C, 1]
                    fbm_signal = torch.cumsum(fgn_signal, dim=-1) * fbm_scale  # [B, C, H + L]
                    signal = torch.where((kernel_ids == fbm_idx)[:, :, None], fbm_signal, signal)

            if has_rq:
                assert rq_alpha is not None
                rq_idx = self.kernels.index("rq")
                rq_signal = self._sample_rq_circulant(
                    lengthscales, rq_alpha, rng=rng, device=device
                )  # [B, C, H + L]
                signal = torch.where((kernel_ids == rq_idx)[:, :, None], rq_signal, signal)

        return signal, kernel_ids, lengthscales, periods, hurst, rq_alpha

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` spectral GP samples with analytical scaling."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)

        with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
            host_seed = (
                _derive_host_seed_from_rng(rng, state, salt=self._pack_salt, device=device)
                if self.pack_kernels
                else None
            )
            signal, kernel_ids, lengthscales, periods, hurst, rq_alpha = (
                self._sample_kernel_component(
                    batch_size=batch_size,
                    device=device,
                    rng=rng,
                    host_seed=host_seed,
                    stationary_only=False,
                )
            )

            comp_payload: dict[str, Any] = {}
            if self.compositional_prob > 0.0:
                secondary_seed = (
                    rng_derive_seed(host_seed, 2654435761)
                    if host_seed is not None
                    else None
                )
                signal2, kernel_ids2, _, _, _, rq_alpha2 = self._sample_kernel_component(
                    batch_size=batch_size,
                    device=device,
                    rng=rng,
                    host_seed=secondary_seed,
                    stationary_only=True,
                )
                # Exclude non-stationary fBm from composition; compose strictly before trends/white noise.
                if "fbm" in self.kernels:
                    fbm_idx = self.kernels.index("fbm")
                    primary_eligible = kernel_ids != fbm_idx  # [B, C]
                else:
                    primary_eligible = torch.ones(shape_bc, dtype=torch.bool, device=device)
                comp_active = (
                    (torch.rand(shape_bc, generator=rng, device=device) < self.compositional_prob)
                    & primary_eligible
                )  # [B, C]
                comp_op_ids = torch.randint(
                    0,
                    len(self.compositional_ops),
                    shape_bc,
                    generator=rng,
                    device=device,
                    dtype=torch.int64,
                )  # [B, C]
                composed = signal
                if "add" in self.compositional_ops:
                    add_id = self.compositional_ops.index("add")
                    add_sig = (signal + signal2) / math.sqrt(2.0)  # [B, C, H + L]
                    composed = torch.where((comp_op_ids == add_id)[:, :, None], add_sig, composed)
                if "mul" in self.compositional_ops:
                    mul_id = self.compositional_ops.index("mul")
                    mul_sig = signal * signal2  # [B, C, H + L] (non-Gaussian, unit marginal var)
                    composed = torch.where((comp_op_ids == mul_id)[:, :, None], mul_sig, composed)
                signal = torch.where(comp_active[:, :, None], composed, signal)
                comp_payload = {
                    "secondary_kernel_ids": kernel_ids2,
                    "composition_active": comp_active,
                    "composition_op_ids": comp_op_ids,
                    "composition_ops": list(self.compositional_ops),
                }
                if rq_alpha2 is not None:
                    comp_payload["secondary_rq_alpha"] = rq_alpha2

            t_rel = self.time_rel.to(device=device, dtype=torch.float32)[None, None, :]  # [1, 1, H + L]
            if self.linear_trend_prob > 0.0 and self.linear_trend_std > 0.0:
                lin_on = (
                    torch.rand(shape_bc, generator=rng, device=device) < self.linear_trend_prob
                ).to(dtype=torch.float32)  # [B, C]
                lin_slope = (
                    torch.randn(shape_bc, generator=rng, device=device)
                    * self.linear_trend_std
                    * lin_on
                )  # [B, C]
                signal = signal + lin_slope[:, :, None] * t_rel

            if self.quad_trend_prob > 0.0 and self.quad_trend_std > 0.0:
                quad_on = (
                    torch.rand(shape_bc, generator=rng, device=device) < self.quad_trend_prob
                ).to(dtype=torch.float32)  # [B, C]
                quad_coeff = (
                    torch.randn(shape_bc, generator=rng, device=device)
                    * self.quad_trend_std
                    * quad_on
                )  # [B, C]
                signal = signal + quad_coeff[:, :, None] * (t_rel * t_rel)

            white_std = sample_uniform_range(
                self.white_noise_std_range, shape_bc, rng=rng, device=device
            )  # [B, C]
            if self.white_noise_std_range[1] > 0.0:
                white = torch.randn(
                    (batch_size, self.channels, self.total_len),
                    generator=rng,
                    device=device,
                    dtype=torch.float32,
                )  # [B, C, H + L]
                signal = signal + white * white_std[:, :, None]

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        payload: dict[str, Any] = {
            "kernels": list(self.kernels),
            "kernel_ids": kernel_ids,
            "lengthscales": lengthscales,
            "periods": periods,
            "hurst": hurst,
            "white_noise_std": white_std,
            "history_len": self.history_len,
            "seq_len": self.seq_len,
        }
        if rq_alpha is not None:
            payload["rq_alpha"] = rq_alpha
        if comp_payload:
            payload.update(comp_payload)
        record_tier1_meta(state, node_key=self.node_name, payload=payload)
        return state
