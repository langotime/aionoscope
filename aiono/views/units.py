from __future__ import annotations

from typing import Any, Literal

import torch

from ..core.samplers import ConstantSampler, SamplerLike, sampler_from_value, sampler_sample
from ..core.rng import rng_make_generator
from ..core.types import LatentState, Observation
from ..core.utils import utils_extract_process_meta
from .base import View
from ._signal import (
    views_extract_contract,
    views_extract_signal,
    views_has_event_stream,
    views_invalidate_binary,
    views_propagate_firewall_meta,
)


class UnitsAbsoluteView(View):
    """A view that represents the signal in its original, absolute units.

    This view acts as a passthrough, using `_extract_signal` to get a concrete
    signal (either by summing a latent state or using an existing observation)
    and wrapping it in a new `Observation` with appropriate metadata. It's a
    baseline for comparing against other unit transformations.
    """

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Extract the signal and return it in an `Observation`.

        Args:
            input_state: The `LatentState` or `Observation` to process.
            rng: This parameter is ignored.

        Returns:
            An `Observation` with the signal in absolute units. `x` has shape
            `[B, C, L]`.
        """
        signal, labels, process_meta = views_extract_signal(input_state, name="UnitsAbsoluteView")
        contract = views_extract_contract(input_state, signal, name="UnitsAbsoluteView")
        observed_signal = signal  # [B, C, L]

        meta = {
            "view": "UnitsAbsoluteView",
            "units": "absolute",
            "process": process_meta,
        }
        views_propagate_firewall_meta(input_state, meta)
        return Observation(x=observed_signal, y=labels, meta=meta, contract=contract)


class UnitsPercentOfCapacityView(View):
    """A view that scales the signal to be a percentage of a random capacity.

    This module simulates a common scenario in monitoring systems where a metric
    is represented not in absolute terms, but as a percentage of a total
    capacity (e.g., CPU usage, disk space).

    For each sample in the batch, a `capacity` value is sampled uniformly from
    `[capacity_min, capacity_max]`. The signal is then transformed by
    `x_percent = 100 * x_absolute / capacity`.

    Args:
        capacity_min: Sampler for the minimum capacity value.
        capacity_max: Sampler for the maximum capacity value.
    """

    def __init__(
        self,
        *,
        capacity_min: SamplerLike[float],
        capacity_max: SamplerLike[float],
    ) -> None:
        """Initialize the capacity range for percent scaling."""
        super().__init__()
        capacity_min_sampler = sampler_from_value(capacity_min, name="capacity_min")
        capacity_max_sampler = sampler_from_value(capacity_max, name="capacity_max")
        if isinstance(capacity_min_sampler, ConstantSampler) and capacity_min_sampler.value <= 0:
            raise ValueError(
                f"capacity_min must be positive, got {capacity_min_sampler.value}."
            )
        if isinstance(capacity_max_sampler, ConstantSampler) and capacity_max_sampler.value <= 0:
            raise ValueError(
                f"capacity_max must be positive, got {capacity_max_sampler.value}."
            )
        if (
            isinstance(capacity_min_sampler, ConstantSampler)
            and isinstance(capacity_max_sampler, ConstantSampler)
            and capacity_max_sampler.value <= capacity_min_sampler.value
        ):
            raise ValueError("capacity_max must be greater than capacity_min.")
        self.capacity_min = capacity_min
        self.capacity_max = capacity_max
        self.capacity_min_sampler = capacity_min_sampler
        self.capacity_max_sampler = capacity_max_sampler

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Apply the percentage-of-capacity transformation.

        Args:
            input_state: The `LatentState` or `Observation` to process.
            rng: An optional `torch.Generator` for reproducibility.

        Returns:
            An `Observation` where `x` is the signal scaled to a percentage,
            with shape `[B, C, L]`.
        """
        signal, labels, process_meta = views_extract_signal(
            input_state, name="UnitsPercentOfCapacityView"
        )
        contract = views_extract_contract(input_state, signal, name="UnitsPercentOfCapacityView")
        device = signal.device

        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        capacity_min = sampler_sample(
            sampler=self.capacity_min_sampler,
            shape=(signal.shape[0],),
            rng=generator,
            device=device,
            dtype=torch.float32,
            name="capacity_min",
        )  # [B]
        capacity_max = sampler_sample(
            sampler=self.capacity_max_sampler,
            shape=(signal.shape[0],),
            rng=generator,
            device=device,
            dtype=torch.float32,
            name="capacity_max",
        )  # [B]
        if torch.any(capacity_min <= 0) or torch.any(capacity_max <= 0):
            raise ValueError("capacity_min/max must be positive for all samples.")
        if torch.any(capacity_max <= capacity_min):
            raise ValueError("capacity_max must be greater than capacity_min for all samples.")

        # Sample a capacity for each item in the batch
        capacity = torch.rand(
            (signal.shape[0], 1, 1),
            generator=generator,
            device=device,
        )  # [B, 1, 1]
        capacity = capacity_min[:, None, None] + (
            capacity_max - capacity_min
        )[:, None, None] * capacity  # [B, 1, 1]

        observed_signal = 100.0 * signal / capacity  # [B, C, L]
        output_contract = views_invalidate_binary(contract, True)

        samples = {
            "capacity_min": capacity_min,
            "capacity_max": capacity_max,
        }
        spec = {
            "capacity_min": self.capacity_min_sampler.spec(),
            "capacity_max": self.capacity_max_sampler.spec(),
        }
        meta = {
            "view": "UnitsPercentOfCapacityView",
            "units": "percent",
            "seed": seed,
            "capacity_min": capacity_min,
            "capacity_max": capacity_max,
            "capacity": capacity,
            "samples": samples,
            "spec": spec,
            "process": process_meta,
        }
        views_propagate_firewall_meta(input_state, meta)
        return Observation(x=observed_signal, y=labels, meta=meta, contract=output_contract)


class ClippingView(View):
    """A view that clips signal values to a specified min/max range.

    This module simulates sensor saturation by enforcing hard limits on the
    signal's amplitude. Any values below `min_value` are set to `min_value`,
    and any values above `max_value` are set to `max_value`.

    Args:
        min_value: Sampler for the clipping minimum.
        max_value: Sampler for the clipping maximum.
    """

    def __init__(
        self,
        *,
        min_value: SamplerLike[float],
        max_value: SamplerLike[float],
    ) -> None:
        """Initialize clipping bounds."""
        super().__init__()
        min_value_sampler = sampler_from_value(min_value, name="min_value")
        max_value_sampler = sampler_from_value(max_value, name="max_value")
        if (
            isinstance(min_value_sampler, ConstantSampler)
            and isinstance(max_value_sampler, ConstantSampler)
            and max_value_sampler.value <= min_value_sampler.value
        ):
            raise ValueError("max_value must be greater than min_value.")
        self.min_value = min_value
        self.max_value = max_value
        self.min_value_sampler = min_value_sampler
        self.max_value_sampler = max_value_sampler

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Apply clipping to the signal.

        This method expects an `Observation` as input.

        Args:
            input_state: An `Observation` object.
            rng: An optional `torch.Generator` for reproducibility.

        Returns:
            An `Observation` where `x` is the clipped signal, with the same
            shape as the input `[B, C, L]`.
        """
        if isinstance(input_state, LatentState):
            raise TypeError("ClippingView expects an Observation, got LatentState.")

        process_meta = utils_extract_process_meta(input_state.meta)
        contract = input_state.contract
        if contract is not None:
            contract.validate_for_signal(input_state.x, name="ClippingView")
        generator, seed, _ = rng_make_generator(rng=rng, device=input_state.x.device)
        batch_size = input_state.x.shape[0]
        min_value = sampler_sample(
            sampler=self.min_value_sampler,
            shape=(batch_size,),
            rng=generator,
            device=input_state.x.device,
            dtype=torch.float32,
            name="min_value",
        )  # [B]
        max_value = sampler_sample(
            sampler=self.max_value_sampler,
            shape=(batch_size,),
            rng=generator,
            device=input_state.x.device,
            dtype=torch.float32,
            name="max_value",
        )  # [B]
        if torch.any(max_value <= min_value):
            raise ValueError("max_value must be greater than min_value for all samples.")
        observed_signal = torch.clamp(
            input_state.x,
            min=min_value[:, None, None],
            max=max_value[:, None, None],
        )  # [B, C, L]
        if contract is not None:
            assert contract.is_categorical is not None
            cat_mask = contract.is_categorical[:, :, None]  # [B, C, 1]
            observed_signal = torch.where(cat_mask, input_state.x, observed_signal)  # [B, C, L]
            bin_applied = (
                ((min_value > 0.0) | (max_value < 1.0))[:, None] & ~contract.is_categorical
            )  # [B, C]
            output_contract = contract.replace(
                is_binary=contract.is_binary & ~bin_applied,
            )
        else:
            output_contract = None
        samples = {
            "min_value": min_value,
            "max_value": max_value,
        }
        spec = {
            "min_value": self.min_value_sampler.spec(),
            "max_value": self.max_value_sampler.spec(),
        }
        meta = {
            "view": "ClippingView",
            "min_value": min_value,
            "max_value": max_value,
            "seed": seed,
            "samples": samples,
            "spec": spec,
            "process": process_meta,
        }
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=observed_signal,
            meta=meta,
            contract=output_contract,
            preserve_alignment=True,
        )


class NormalizeView(View):
    """A view that normalizes the signal to have zero mean and unit variance.

    When ``contract`` is present:
      - ``scope="history"`` (default): computes ``loc``/``scale`` strictly over
        observed finite entries with ``t < min(origin, future_cutoff)``.
      - ``scope="all_available"`` (**forecast-only**): includes observed finite
        entries up to ``future_cutoff`` on ``known_future_mask`` channels
        (targets/past-only stay strictly pre-``origin``). Place **after**
        availability-changing views (e.g., ``FutureCutoffView``,
        ``CorrelatedDropoutView``).
      - ``center_constant_channels=True`` (default): sets ``loc=mean, scale=1``
        for active continuous constant-history channels so histories center at
        ``0.0`` while preserving future deviations.
      - ``use_arcsinh=True``: applies ``torch.asinh`` after affine scaling on
        active continuous channels.
    """

    def __init__(
        self,
        *,
        use_arcsinh: bool = False,
        scope: Literal["history", "all_available"] = "history",
        center_constant_channels: bool = True,
        return_stats_in_meta: bool = True,
    ) -> None:
        super().__init__()
        if scope not in ("history", "all_available"):
            raise ValueError(
                f"NormalizeView scope must be 'history' or 'all_available', got {scope!r}."
            )
        for name, flag in (
            ("use_arcsinh", use_arcsinh),
            ("center_constant_channels", center_constant_channels),
            ("return_stats_in_meta", return_stats_in_meta),
        ):
            if not isinstance(flag, bool):
                raise TypeError(f"{name} must be a bool, got {type(flag).__name__}.")
        self.use_arcsinh = use_arcsinh
        self.scope = scope
        self.center_constant_channels = center_constant_channels
        self.return_stats_in_meta = return_stats_in_meta

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Apply channel-wise normalization.

        This method expects an `Observation` as input.

        Args:
            input_state: An `Observation` object.
            rng: This parameter is ignored.

        Returns:
            An `Observation` object where `x` is the normalized signal, with
            the same shape as the input `[B, C, L]`.
        """
        if isinstance(input_state, LatentState):
            raise TypeError("NormalizeView expects an Observation, got LatentState.")
        if views_has_event_stream(input_state.meta):
            raise TypeError(
                "NormalizeView expects a dense signal Observation [B, C, L], not EventStreamView output."
            )

        process_meta = utils_extract_process_meta(input_state.meta)
        contract = input_state.contract
        meta: dict[str, Any] = {
            "view": "NormalizeView",
            "firewall_has_origin_fitted_transform": True,
            "process": process_meta,
        }
        if input_state.x.is_complex():
            raise ValueError(
                f"NormalizeView does not support complex inputs, got {input_state.x.dtype}."
            )
        if contract is None:
            if not input_state.x.is_floating_point():
                raise ValueError(
                    "NormalizeView requires a floating-point tensor when contract is None, "
                    f"got {input_state.x.dtype}."
                )
            work_x_f64 = input_state.x.to(dtype=torch.float64)  # [B, C, L]
            safe_count_f64 = float(work_x_f64.shape[-1])
            max_abs_f64 = work_x_f64.abs().amax(dim=-1, keepdim=True)  # [B, C, 1]
            safe_scale_f64 = torch.where(
                (max_abs_f64 > 0.0) & torch.isfinite(max_abs_f64),
                max_abs_f64,
                torch.ones_like(max_abs_f64),
            )  # [B, C, 1]
            scaled_x_f64 = work_x_f64 / safe_scale_f64  # [B, C, L]
            mean_scaled_f64 = scaled_x_f64.sum(dim=-1, keepdim=True) / safe_count_f64  # [B, C, 1]
            mean_f64 = mean_scaled_f64 * safe_scale_f64  # [B, C, 1]
            var_scaled_f64 = (
                (scaled_x_f64 - mean_scaled_f64).square().sum(dim=-1, keepdim=True) / safe_count_f64
            )  # [B, C, 1]
            std_scaled_f64 = var_scaled_f64.sqrt()  # [B, C, 1]
            std_f64 = std_scaled_f64 * safe_scale_f64  # [B, C, 1]
            if torch.any(std_f64 <= 0):
                # Add a small epsilon for numerical stability if needed, or raise.
                # For synthetic data, std should ideally not be zero.
                raise ValueError("NormalizeView requires positive std for normalization.")
            # Use scaled coordinates for extreme magnitudes (> 1e150) so x - mean never overflows
            # float64 while keeping 1e-8 / scale free of subnormal overflow on tiny inputs.
            normalized_unscaled = (work_x_f64 - mean_f64) / (std_f64 + 1e-8)  # [B, C, L]
            normalized_scaled = (scaled_x_f64 - mean_scaled_f64) / (
                std_scaled_f64 + 1e-8 / safe_scale_f64
            )  # [B, C, L]
            normalized_f64 = torch.where(
                safe_scale_f64 > 1e150, normalized_scaled, normalized_unscaled
            )  # [B, C, L]
            if self.use_arcsinh:
                normalized_f64 = torch.asinh(normalized_f64)
            observed_signal = normalized_f64.to(dtype=input_state.x.dtype)  # [B, C, L]
        else:
            contract.validate_for_signal(input_state.x, name="NormalizeView")
            seq_len = input_state.x.shape[2]
            obs_mask = contract.obs_mask  # [B, C, L]
            time_idx = torch.arange(seq_len, device=input_state.x.device)[None, None, :]  # [1, 1, L]
            hist_cutoff = torch.minimum(
                contract.origin[:, None],
                contract.future_cutoff,
            )  # [B, C]
            if self.scope == "all_available":
                eff_cutoff = torch.where(
                    contract.known_future_mask,
                    contract.future_cutoff,
                    hist_cutoff,
                )  # [B, C]
            else:
                eff_cutoff = hist_cutoff
            work_x = (
                input_state.x
                if input_state.x.is_floating_point()
                else input_state.x.to(torch.float32)
            )  # [B, C, L]
            stats_mask = (
                obs_mask
                & contract.channel_mask[:, :, None]
                & (time_idx < eff_cutoff[:, :, None])
            )  # [B, C, L]
            if work_x.is_floating_point():
                stats_mask = stats_mask & torch.isfinite(work_x)
            # Accumulate in float64 with max-abs pre-scaling so float16/bfloat16 counts
            # and extreme finite magnitudes (e.g. float16 20000, len 65536, float64 1e308)
            # never overflow to NaN.
            work_x_f64 = work_x.to(dtype=torch.float64)  # [B, C, L]
            safe_x_f64 = torch.where(
                stats_mask,
                work_x_f64,
                torch.zeros_like(work_x_f64),
            )  # [B, C, L]
            count = stats_mask.sum(dim=-1, keepdim=True)  # [B, C, 1]
            safe_count_f64 = count.clamp(min=1).to(dtype=torch.float64)  # [B, C, 1]
            max_abs_f64 = safe_x_f64.abs().amax(dim=-1, keepdim=True)  # [B, C, 1]
            safe_scale_f64 = torch.where(
                max_abs_f64 > 0.0,
                max_abs_f64,
                torch.ones_like(max_abs_f64),
            )  # [B, C, 1]
            scaled_x_f64 = safe_x_f64 / safe_scale_f64  # [B, C, L] in [-1, 1]
            mean_scaled_f64 = scaled_x_f64.sum(dim=-1, keepdim=True) / safe_count_f64  # [B, C, 1]
            mean_f64 = mean_scaled_f64 * safe_scale_f64  # [B, C, 1]
            diff_scaled_f64 = torch.where(
                stats_mask,
                scaled_x_f64 - mean_scaled_f64,
                torch.zeros_like(scaled_x_f64),
            )  # [B, C, L] in [-2, 2]
            var_scaled_f64 = (
                diff_scaled_f64.square().sum(dim=-1, keepdim=True) / safe_count_f64
            )  # [B, C, 1]
            std_scaled_f64 = var_scaled_f64.sqrt()  # [B, C, 1]
            std_f64 = std_scaled_f64 * safe_scale_f64  # [B, C, 1]
            min_std_f64 = 16.0 * torch.finfo(work_x.dtype).eps * max_abs_f64  # [B, C, 1]
            assert contract.is_categorical is not None
            active = (
                contract.channel_mask & ~contract.is_binary & ~contract.is_categorical
            )[:, :, None]  # [B, C, 1]
            nonconst_mask = active & (count > 0) & (std_f64 > min_std_f64)  # [B, C, 1]
            const_mask = active & (count > 0) & (std_f64 <= min_std_f64)  # [B, C, 1]
            transform_mask = (
                (nonconst_mask | const_mask) if self.center_constant_channels else nonconst_mask
            )  # [B, C, 1]
            if not input_state.x.is_floating_point() and torch.any(transform_mask):
                raise ValueError(
                    "NormalizeView requires a floating-point tensor for active continuous channels, "
                    f"got {input_state.x.dtype}."
                )
            loc_f64 = torch.where(transform_mask, mean_f64, torch.zeros_like(mean_f64))  # [B, C, 1]
            scale_f64 = torch.where(
                nonconst_mask, std_f64 + 1e-8, torch.ones_like(std_f64)
            )  # [B, C, 1]
            normalized_unscaled = (work_x_f64 - loc_f64) / scale_f64  # [B, C, L]
            normalized_scaled = (
                (work_x_f64 / safe_scale_f64) - mean_scaled_f64
            ) / (std_scaled_f64 + 1e-8 / safe_scale_f64)  # [B, C, L]
            normalized_f64 = torch.where(
                nonconst_mask & (safe_scale_f64 > 1e150),
                normalized_scaled,
                normalized_unscaled,
            )  # [B, C, L]
            if self.use_arcsinh:
                normalized_f64 = torch.asinh(normalized_f64)
            normalized = normalized_f64.to(dtype=work_x.dtype)  # [B, C, L]
            if input_state.x.is_floating_point():
                observed_signal = torch.where(
                    transform_mask & obs_mask,
                    normalized,
                    input_state.x,
                )  # [B, C, L]
            else:
                observed_signal = input_state.x
            if self.return_stats_in_meta:
                # Preserve exact float64 working statistics so metadata matches the applied transform.
                meta["samples"] = {
                    "loc": loc_f64.squeeze(-1),
                    "scale": scale_f64.squeeze(-1),
                    "use_arcsinh": self.use_arcsinh,
                    "scope": self.scope,
                }

        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=observed_signal,
            meta=meta,
            contract=contract,
            preserve_alignment=True,
        )
