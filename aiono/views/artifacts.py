"""Tier-1 observation artifact views preserving Phase 0 ``ChannelContract`` rules.

All views transform an ``Observation`` via ``Observation.with_updates(...)``,
respect ``ChannelContract`` polarity (``obs_mask == True`` = observed), keep
operations strictly causal, and leave v1 ``MissingnessView`` untouched.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from typing import Any

import torch

from ..core.rng import rng_derive_seed, rng_make_generator
from ..core.samplers import (
    ConstantSampler,
    SamplerLike,
    sampler_from_value,
    sampler_sample,
    sampler_sample_scalar,
)
from ..core.types import ChannelContract, LatentState, Observation
from ..core.utils import utils_extract_process_meta, utils_invalidate_oracle_meta
from ..processes._scan import _autocast_device_type
from .base import View

SUPPORTED_QUANT_MODES: tuple[str, ...] = (
    "uniform",
    "fixed_quantile",
    "causal_minmax",
    "causal_quantile",
    "power_law",
)


def _check_input_firewall(input_meta: dict[str, Any], *, name: str) -> bool:
    """Reject EventStreamView inputs and propagate upstream ``contract_dropped`` flags."""
    views = input_meta.get("views")
    entries: list[dict[str, Any]] = []
    if isinstance(views, list):
        entries = [entry for entry in views if isinstance(entry, dict)]
    elif input_meta.get("view") is not None:
        entries = [input_meta]

    contract_dropped = input_meta.get("contract_dropped") is True
    for entry in entries:
        if entry.get("view") == "EventStreamView":
            raise TypeError(
                f"{name} expects a dense signal Observation [B, C, L], not EventStreamView output."
            )
        if entry.get("contract_dropped") is True:
            contract_dropped = True
    return contract_dropped


def _sample_scalar_int_fast(
    sampler: object,
    *,
    rng: torch.Generator,
    device: torch.device,
    name: str,
) -> tuple[torch.Tensor, int]:
    """Read constant int samplers directly on host without GPU-to-CPU ``.item()`` sync."""
    if isinstance(sampler, ConstantSampler):
        val = int(sampler.value)
        return torch.tensor([val], dtype=torch.int64, device=device), val
    tensor, raw = sampler_sample_scalar(
        sampler=sampler,  # type: ignore[arg-type]
        rng=rng,
        device=device,
        dtype=torch.int64,
        name=name,
    )
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be an integer.")
    return tensor, int(raw)


def _validate_prob_sampler(sampler: object, *, name: str) -> None:
    if isinstance(sampler, ConstantSampler) and not (0.0 <= float(sampler.value) <= 1.0):
        raise ValueError(f"{name} must lie in [0, 1], got {sampler.value}.")


def _validate_nonneg_int_sampler(sampler: object, *, name: str, minimum: int = 0) -> None:
    if isinstance(sampler, ConstantSampler):
        if isinstance(sampler.value, bool) or not isinstance(sampler.value, int):
            raise ValueError(f"{name} must be an integer, got {sampler.value!r}.")
        if sampler.value < minimum:
            raise ValueError(f"{name} must be >= {minimum}, got {sampler.value}.")


class CorrelatedDropoutView(View):
    """Apply MCAR point dropout, contiguous block gaps, and correlated channel outages.

    Updates ``contract.obs_mask`` cleanly for all missing positions. Defaults to
    ``fill_mode="nan"`` in ``Observation.x``; ``ModelInput.from_observation``
    masks ``~obs_mask`` entries to zero before exposing tensors to models.
    """

    def __init__(
        self,
        *,
        point_dropout_prob: SamplerLike[float] = 0.0,
        block_prob: SamplerLike[float] = 0.0,
        block_length: SamplerLike[int] = 0,
        outage_prob: SamplerLike[float] = 0.0,
        outage_length: SamplerLike[int] = 0,
        outage_channel_frac: SamplerLike[float] = 0.5,
        fill_mode: str = "nan",
    ) -> None:
        super().__init__()
        if fill_mode not in ("nan", "zero"):
            raise ValueError(f"fill_mode must be 'nan' or 'zero', got {fill_mode!r}.")
        self.point_dropout_sampler = sampler_from_value(
            point_dropout_prob, name="point_dropout_prob"
        )
        self.block_prob_sampler = sampler_from_value(block_prob, name="block_prob")
        self.block_length_sampler = sampler_from_value(block_length, name="block_length")
        self.outage_prob_sampler = sampler_from_value(outage_prob, name="outage_prob")
        self.outage_length_sampler = sampler_from_value(outage_length, name="outage_length")
        self.outage_channel_frac_sampler = sampler_from_value(
            outage_channel_frac, name="outage_channel_frac"
        )
        _validate_prob_sampler(self.point_dropout_sampler, name="point_dropout_prob")
        _validate_prob_sampler(self.block_prob_sampler, name="block_prob")
        _validate_prob_sampler(self.outage_prob_sampler, name="outage_prob")
        _validate_prob_sampler(self.outage_channel_frac_sampler, name="outage_channel_frac")
        _validate_nonneg_int_sampler(self.block_length_sampler, name="block_length")
        _validate_nonneg_int_sampler(self.outage_length_sampler, name="outage_length")
        self.fill_mode = fill_mode

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Apply point, block, and correlated multi-channel outage dropouts."""
        if isinstance(input_state, LatentState):
            raise TypeError("CorrelatedDropoutView expects an Observation, got LatentState.")
        process_meta = utils_extract_process_meta(input_state.meta)
        contract_dropped = _check_input_firewall(input_state.meta, name="CorrelatedDropoutView")
        signal = input_state.x  # [B, C, L]
        if signal.ndim != 3:
            raise ValueError(
                f"CorrelatedDropoutView expects x with shape [B, C, L], got {tuple(signal.shape)}."
            )
        contract = input_state.contract
        if contract is not None:
            contract.validate_for_signal(signal, name="CorrelatedDropoutView")

        batch_size, channels, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        point_p = sampler_sample(
            sampler=self.point_dropout_sampler,
            shape=(batch_size,),
            rng=generator,
            device=device,
            dtype=torch.float32,
            name="point_dropout_prob",
        )  # [B]
        block_p = sampler_sample(
            sampler=self.block_prob_sampler,
            shape=(batch_size,),
            rng=generator,
            device=device,
            dtype=torch.float32,
            name="block_prob",
        )  # [B]
        outage_p = sampler_sample(
            sampler=self.outage_prob_sampler,
            shape=(batch_size,),
            rng=generator,
            device=device,
            dtype=torch.float32,
            name="outage_prob",
        )  # [B]
        outage_frac = sampler_sample(
            sampler=self.outage_channel_frac_sampler,
            shape=(batch_size,),
            rng=generator,
            device=device,
            dtype=torch.float32,
            name="outage_channel_frac",
        )  # [B]
        block_len_t, block_len = _sample_scalar_int_fast(
            self.block_length_sampler, rng=generator, device=device, name="block_length"
        )
        outage_len_t, outage_len = _sample_scalar_int_fast(
            self.outage_length_sampler, rng=generator, device=device, name="outage_length"
        )
        if block_len < 0 or block_len > seq_len:
            raise ValueError(f"block_length {block_len} must lie in [0, {seq_len}].")
        if outage_len < 0 or outage_len > seq_len:
            raise ValueError(f"outage_length {outage_len} must lie in [0, {seq_len}].")
        prob_checks: list[tuple[str, torch.Tensor]] = []
        for pname, psampler, ptensor in (
            ("point_dropout_prob", self.point_dropout_sampler, point_p),
            ("block_prob", self.block_prob_sampler, block_p),
            ("outage_prob", self.outage_prob_sampler, outage_p),
            ("outage_channel_frac", self.outage_channel_frac_sampler, outage_frac),
        ):
            if not isinstance(psampler, ConstantSampler):
                prob_checks.append((pname, torch.any((ptensor < 0.0) | (ptensor > 1.0))))
        if prob_checks:
            flags = torch.stack([flag for _, flag in prob_checks])
            if torch.any(flags):
                for (pname, _), bad in zip(prob_checks, flags.tolist(), strict=True):
                    if bad:
                        raise ValueError(f"{pname} must lie in [0, 1].")

        # 1. MCAR point dropout (fixed RNG shape).
        keep_point = (
            torch.rand((batch_size, channels, seq_len), generator=generator, device=device)
            >= point_p[:, None, None]
        )  # [B, C, L]

        time_idx = torch.arange(seq_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, L]

        # 2. Contiguous per-channel block gap.
        apply_block = (
            torch.rand((batch_size, channels), generator=generator, device=device)
            < block_p[:, None]
        )  # [B, C]
        max_block_start = max(1, seq_len - block_len + 1)
        block_start = torch.randint(
            0, max_block_start, (batch_size, channels), generator=generator, device=device
        )  # [B, C]
        in_block = (
            apply_block[:, :, None]
            & (time_idx >= block_start[:, :, None])
            & (time_idx < (block_start[:, :, None] + block_len))
        )  # [B, C, L]
        keep_block = ~in_block  # [B, C, L]

        # 3. Correlated multi-channel outage sharing one time window per sample.
        apply_outage = (
            torch.rand((batch_size,), generator=generator, device=device) < outage_p
        )  # [B]
        max_outage_start = max(1, seq_len - outage_len + 1)
        outage_start = torch.randint(
            0, max_outage_start, (batch_size,), generator=generator, device=device
        )  # [B]
        primary_ch = torch.randint(
            0, channels, (batch_size,), generator=generator, device=device, dtype=torch.int64
        )  # [B]
        ch_idx = torch.arange(channels, device=device, dtype=torch.int64)[None, :]  # [1, C]
        affected_ch = (
            (torch.rand((batch_size, channels), generator=generator, device=device) < outage_frac[:, None])
            | (ch_idx == primary_ch[:, None])
        )  # [B, C]
        if outage_len == 0:
            in_outage = torch.zeros((batch_size, channels, seq_len), dtype=torch.bool, device=device)
        else:
            in_outage_t = (time_idx >= outage_start[:, None, None]) & (
                time_idx < (outage_start[:, None, None] + outage_len)
            )  # [B, 1, L]
            in_outage = apply_outage[:, None, None] & affected_ch[:, :, None] & in_outage_t  # [B, C, L]
        keep_mask = keep_point & keep_block & ~in_outage  # [B, C, L]

        fill_val = float("nan") if self.fill_mode == "nan" else 0.0
        fill_tensor = torch.full_like(signal, fill_val)
        out_x = torch.where(keep_mask, signal, fill_tensor)  # [B, C, L]
        out_contract = (
            contract.replace(obs_mask=contract.obs_mask & keep_mask)
            if contract is not None
            else None
        )

        meta = {
            "view": "CorrelatedDropoutView",
            "seed": seed,
            "fill_mode": self.fill_mode,
            "samples": {
                "point_dropout_prob": point_p,
                "block_prob": block_p,
                "block_length": block_len_t,
                "outage_prob": outage_p,
                "outage_length": outage_len_t,
                "outage_channel_frac": outage_frac,
            },
            "spec": {
                "point_dropout_prob": self.point_dropout_sampler.spec(),
                "block_prob": self.block_prob_sampler.spec(),
                "block_length": self.block_length_sampler.spec(),
                "outage_prob": self.outage_prob_sampler.spec(),
                "outage_length": self.outage_length_sampler.spec(),
                "outage_channel_frac": self.outage_channel_frac_sampler.spec(),
            },
            "process": process_meta,
        }
        if contract_dropped:
            meta["contract_dropped"] = True
        return input_state.with_updates(x=out_x, meta=meta, contract=out_contract)


class PersistentSampleHoldView(View):
    """Vectorized persistent forward-fill (``cummax + gather``) for multi-step holds.

    Supports both random asynchronous holds (``hold_prob``) and mixed-rate
    per-channel sensor sampling strides (``channel_strides`` or
    ``min_stride``/``max_stride``). Leaves v1 ``MissingnessView`` 1-step hold
    untouched.
    """

    def __init__(
        self,
        *,
        hold_prob: SamplerLike[float] = 0.0,
        channel_strides: Sequence[int] | None = None,
        min_stride: int = 1,
        max_stride: int = 1,
        mark_held_observed: bool = False,
        fill_leading_nan: bool = False,
    ) -> None:
        super().__init__()
        self.hold_prob_sampler = sampler_from_value(hold_prob, name="hold_prob")
        _validate_prob_sampler(self.hold_prob_sampler, name="hold_prob")
        if channel_strides is not None:
            strides = tuple(int(s) for s in channel_strides)
            if not strides or any(s < 1 for s in strides):
                raise ValueError(f"channel_strides must be positive ints, got {channel_strides!r}.")
            self.channel_strides: tuple[int, ...] | None = strides
        else:
            self.channel_strides = None
        if min_stride < 1 or max_stride < min_stride:
            raise ValueError(f"Require 1 <= min_stride <= max_stride, got ({min_stride}, {max_stride}).")
        self.min_stride = min_stride
        self.max_stride = max_stride
        self.mark_held_observed = bool(mark_held_observed)
        self.fill_leading_nan = bool(fill_leading_nan)

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Apply O(L) vectorized persistent zero-order hold across time."""
        if isinstance(input_state, LatentState):
            raise TypeError("PersistentSampleHoldView expects an Observation, got LatentState.")
        process_meta = utils_extract_process_meta(input_state.meta)
        contract_dropped = _check_input_firewall(input_state.meta, name="PersistentSampleHoldView")
        signal = input_state.x  # [B, C, L]
        if signal.ndim != 3:
            raise ValueError(
                f"PersistentSampleHoldView expects x with shape [B, C, L], got {tuple(signal.shape)}."
            )
        contract = input_state.contract
        if contract is not None:
            contract.validate_for_signal(signal, name="PersistentSampleHoldView")

        batch_size, channels, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        hold_p = sampler_sample(
            sampler=self.hold_prob_sampler,
            shape=(batch_size,),
            rng=generator,
            device=device,
            dtype=torch.float32,
            name="hold_prob",
        )  # [B]
        if not isinstance(self.hold_prob_sampler, ConstantSampler) and torch.any(
            (hold_p < 0.0) | (hold_p > 1.0)
        ):
            raise ValueError("hold_prob must lie in [0, 1].")

        time_idx = torch.arange(seq_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, L]

        if self.channel_strides is not None:
            if len(self.channel_strides) != channels:
                raise ValueError(
                    f"channel_strides length {len(self.channel_strides)} must match C={channels}."
                )
            strides = torch.tensor(self.channel_strides, device=device, dtype=torch.int64)[None, :].expand(
                batch_size, -1
            )  # [B, C]
        elif self.max_stride > 1:
            strides = torch.randint(
                self.min_stride,
                self.max_stride + 1,
                (batch_size, channels),
                generator=generator,
                device=device,
                dtype=torch.int64,
            )  # [B, C]
        else:
            strides = torch.ones((batch_size, channels), device=device, dtype=torch.int64)  # [B, C]

        phase = (
            torch.rand((batch_size, channels), generator=generator, device=device)
            * strides.to(dtype=torch.float32)
        ).to(dtype=torch.int64)  # [B, C]
        stride_sample_mask = ((time_idx + phase[:, :, None]) % strides[:, :, None]) == 0  # [B, C, L]

        async_keep = (
            torch.rand((batch_size, channels, seq_len), generator=generator, device=device)
            >= hold_p[:, None, None]
        )  # [B, C, L]
        sample_mask = stride_sample_mask & async_keep  # [B, C, L]
        if contract is not None:
            sample_mask = sample_mask & contract.obs_mask  # [B, C, L]

        safe_x = torch.where(sample_mask, signal, torch.zeros_like(signal))  # [B, C, L]
        cand_idx = torch.where(
            sample_mask,
            time_idx.expand(batch_size, channels, seq_len),
            torch.full((batch_size, channels, seq_len), -1, device=device, dtype=torch.int64),
        )  # [B, C, L]
        last_valid_idx, _ = torch.cummax(cand_idx, dim=-1)  # [B, C, L]
        has_prev = last_valid_idx >= 0  # [B, C, L]
        gather_idx = last_valid_idx.clamp(min=0)  # [B, C, L]
        held_x = torch.gather(safe_x, dim=-1, index=gather_idx)  # [B, C, L]
        lead_fill = float("nan") if self.fill_leading_nan else 0.0
        out_x = torch.where(has_prev, held_x, torch.full_like(signal, lead_fill))  # [B, C, L]

        if contract is None:
            out_contract = None
        else:
            new_obs = has_prev if self.mark_held_observed else sample_mask  # [B, C, L]
            out_contract = contract.replace(obs_mask=new_obs)

        meta = {
            "view": "PersistentSampleHoldView",
            "seed": seed,
            "mark_held_observed": self.mark_held_observed,
            "samples": {"hold_prob": hold_p, "strides": strides},
            "spec": {"hold_prob": self.hold_prob_sampler.spec()},
            "process": process_meta,
        }
        if contract_dropped:
            meta["contract_dropped"] = True
        return input_state.with_updates(x=out_x, meta=meta, contract=out_contract)


class DiscretizationView(View):
    """Value quantization plus causal time freezes, staircases, and duty cycles.

    Invariant:
        ``DiscretizationView`` **never** flips ``contract.is_binary`` to
        ``True`` (even when ``num_levels == 2``).
    """

    def __init__(
        self,
        *,
        num_levels: SamplerLike[int] = 16,
        mode: str = "uniform",
        value_range: tuple[float, float] = (-4.0, 4.0),
        mu_law: float = 255.0,
        quantile_scale: float = 1.0,
        staircase_stride: SamplerLike[int] = 1,
        freeze_prob: SamplerLike[float] = 0.0,
        freeze_length: SamplerLike[int] = 0,
        duty_period: int = 0,
        duty_cycle: float = 1.0,
    ) -> None:
        super().__init__()
        if mode not in SUPPORTED_QUANT_MODES:
            raise ValueError(
                f"Unsupported DiscretizationView mode '{mode}'; allowed={SUPPORTED_QUANT_MODES}."
            )
        if value_range[1] <= value_range[0]:
            raise ValueError(f"value_range must satisfy high > low, got {value_range}.")
        if mu_law <= 0.0:
            raise ValueError(f"mu_law must be positive, got {mu_law}.")
        if quantile_scale <= 0.0:
            raise ValueError(f"quantile_scale must be positive, got {quantile_scale}.")
        if duty_period < 0:
            raise ValueError(f"duty_period must be non-negative, got {duty_period}.")
        if not (0.0 < duty_cycle <= 1.0):
            raise ValueError(f"duty_cycle must lie in (0, 1], got {duty_cycle}.")

        self.num_levels_sampler = sampler_from_value(num_levels, name="num_levels")
        self.staircase_stride_sampler = sampler_from_value(staircase_stride, name="staircase_stride")
        self.freeze_prob_sampler = sampler_from_value(freeze_prob, name="freeze_prob")
        self.freeze_length_sampler = sampler_from_value(freeze_length, name="freeze_length")
        _validate_nonneg_int_sampler(self.num_levels_sampler, name="num_levels", minimum=2)
        _validate_nonneg_int_sampler(self.staircase_stride_sampler, name="staircase_stride", minimum=1)
        _validate_prob_sampler(self.freeze_prob_sampler, name="freeze_prob")
        _validate_nonneg_int_sampler(self.freeze_length_sampler, name="freeze_length", minimum=0)

        self.mode = mode
        self.value_range = (float(value_range[0]), float(value_range[1]))
        self.mu_law = float(mu_law)
        self.quantile_scale = float(quantile_scale)
        self.duty_period = duty_period
        self.duty_cycle = float(duty_cycle)

    def _quantize_values(
        self,
        signal: torch.Tensor,
        *,
        num_levels: int,
        contract: ChannelContract | None,
    ) -> torch.Tensor:
        device = signal.device
        with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
            work_x = (
                signal.to(dtype=torch.float32)
                if (
                    not signal.is_floating_point()
                    or signal.dtype in (torch.float16, torch.bfloat16)
                )
                else signal
            )
            low, high = self.value_range
            span = high - low

            if self.mode == "uniform":
                clamped = work_x.clamp(low, high)
                step = span / float(num_levels - 1)
                quant = torch.round((clamped - low) / step) * step + low
                quant = torch.where(torch.isfinite(work_x), quant, work_x)
            elif self.mode == "power_law":
                half = 0.5 * span
                center = 0.5 * (low + high)
                norm = ((work_x - center) / half).clamp(-1.0, 1.0)
                log_denom = math.log1p(self.mu_law)
                comp = torch.sign(norm) * torch.log1p(self.mu_law * norm.abs()) / log_denom
                step = 2.0 / float(num_levels - 1)
                comp_q = torch.round((comp + 1.0) / step) * step - 1.0
                inv = torch.sign(comp_q) * (torch.expm1(comp_q.abs() * log_denom) / self.mu_law)
                quant = inv * half + center
                quant = torch.where(torch.isfinite(work_x), quant, work_x)
            elif self.mode == "fixed_quantile":
                probs = (
                    torch.arange(num_levels, device=device, dtype=torch.float32) + 0.5
                ) / float(num_levels)  # [Q]
                centers = torch.special.ndtri(probs) * self.quantile_scale  # [Q]
                edges = 0.5 * (centers[:-1] + centers[1:])  # [Q - 1]
                bins = torch.bucketize(work_x.contiguous(), edges)  # [B, C, L]
                mapped = centers[bins]
                quant = torch.where(torch.isfinite(work_x), mapped, work_x)
            else:
                # mode in ("causal_minmax", "causal_quantile"): requires ChannelContract.
                if contract is None:
                    raise ValueError(
                        f"DiscretizationView(mode={self.mode!r}) requires a ChannelContract."
                    )
                obs = (
                    contract.obs_mask
                    & contract.channel_mask[:, :, None]
                    & torch.isfinite(work_x)
                )  # [B, C, L]
                pos_inf = torch.full_like(work_x, float("inf"))
                neg_inf = torch.full_like(work_x, float("-inf"))
                run_min = torch.cummin(torch.where(obs, work_x, pos_inf), dim=-1).values  # [B, C, L]
                run_max = torch.cummax(torch.where(obs, work_x, neg_inf), dim=-1).values  # [B, C, L]
                valid = obs & torch.isfinite(run_min) & torch.isfinite(run_max) & (run_max > run_min)
                safe_min = torch.where(valid, run_min, torch.full_like(run_min, low))
                safe_span = torch.where(valid, run_max - run_min, torch.full_like(run_min, span))
                step = safe_span / float(num_levels - 1)
                q_minmax_vals = (
                    torch.round(
                        ((work_x - safe_min) / step.clamp(min=1e-6)).clamp(
                            0.0, float(num_levels - 1)
                        )
                    )
                    * step
                    + safe_min
                )
                q_minmax = torch.where(valid, q_minmax_vals, work_x)

                if self.mode == "causal_minmax":
                    quant = q_minmax
                else:
                    # True strictly step-wise causal quantiles over dyadic checkpoints t_k = 8, 16, 32, ...
                    # On [t_k, t_{k+1}), bin edges & centers depend strictly on observed finite x[..., :t_k],
                    # falling back to causal_minmax whenever t < 8 or < 8 valid observations exist.
                    seq_len = int(work_x.shape[-1])
                    quant = q_minmax.clone()
                    if seq_len > 8:
                        center_probs = (
                            torch.arange(num_levels, device=device, dtype=torch.float32) + 0.5
                        ) / float(num_levels)  # [Q]
                        edge_probs = (
                            torch.arange(1, num_levels, device=device, dtype=torch.float32)
                        ) / float(num_levels)  # [Q - 1]
                        t_k = 8
                        while t_k < seq_len:
                            t_next = min(seq_len, t_k * 2)
                            prefix = work_x[:, :, :t_k]  # [B, C, t_k]
                            p_obs = obs[:, :, :t_k]  # [B, C, t_k]
                            n_valid = p_obs.sum(dim=-1)  # [B, C]
                            has_enough = n_valid >= 8  # [B, C]
                            sorted_p, _ = torch.sort(
                                torch.where(p_obs, prefix, torch.full_like(prefix, float("inf"))),
                                dim=-1,
                            )  # [B, C, t_k]
                            max_idx = (n_valid - 1).clamp(min=0)  # [B, C]

                            def _gather_quantiles(probs_1d: torch.Tensor) -> torch.Tensor:
                                pos = probs_1d[None, None, :] * max_idx[:, :, None].to(
                                    dtype=torch.float32
                                )  # [B, C, K]
                                lo = torch.floor(pos).to(dtype=torch.int64).clamp(0, t_k - 1)
                                hi = torch.ceil(pos).to(dtype=torch.int64).clamp(0, t_k - 1)
                                hi = torch.minimum(hi, max_idx[:, :, None])
                                frac = (pos - lo.to(dtype=torch.float32)).clamp(0.0, 1.0)
                                v_lo = torch.gather(sorted_p, dim=-1, index=lo)
                                v_hi = torch.gather(sorted_p, dim=-1, index=hi)
                                raw_q = v_lo + frac * (v_hi - v_lo)
                                return torch.where(
                                    has_enough[:, :, None] & torch.isfinite(raw_q),
                                    raw_q,
                                    torch.zeros_like(raw_q),
                                )

                            centers = _gather_quantiles(center_probs)  # [B, C, Q]
                            edges = _gather_quantiles(edge_probs)  # [B, C, Q - 1]
                            seg = work_x[:, :, t_k:t_next]  # [B, C, S]
                            seg_obs = obs[:, :, t_k:t_next]  # [B, C, S]
                            safe_seg = torch.where(seg_obs, seg, torch.zeros_like(seg)).contiguous()
                            bins = torch.searchsorted(edges.contiguous(), safe_seg)  # [B, C, S]
                            q_seg = torch.gather(
                                centers, dim=-1, index=bins.clamp(0, num_levels - 1)
                            )  # [B, C, S]
                            use_q = has_enough[:, :, None] & seg_obs
                            quant[:, :, t_k:t_next] = torch.where(
                                use_q, q_seg, q_minmax[:, :, t_k:t_next]
                            )
                            t_k = t_next

            # Never corrupt declared binary channels ({0, 1}) with continuous bin centers.
            if contract is not None:
                quant = torch.where(contract.is_binary[:, :, None], signal, quant)
            return quant

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Quantize values and apply causal time discretization while keeping ``is_binary`` intact."""
        if isinstance(input_state, LatentState):
            raise TypeError("DiscretizationView expects an Observation, got LatentState.")
        process_meta = utils_extract_process_meta(input_state.meta)
        contract_dropped = _check_input_firewall(input_state.meta, name="DiscretizationView")
        signal = input_state.x  # [B, C, L]
        if signal.ndim != 3:
            raise ValueError(
                f"DiscretizationView expects x with shape [B, C, L], got {tuple(signal.shape)}."
            )
        contract = input_state.contract
        if contract is not None:
            contract.validate_for_signal(signal, name="DiscretizationView")

        batch_size, channels, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        levels_t, num_levels = _sample_scalar_int_fast(
            self.num_levels_sampler, rng=generator, device=device, name="num_levels"
        )
        stride_t, stride = _sample_scalar_int_fast(
            self.staircase_stride_sampler, rng=generator, device=device, name="staircase_stride"
        )
        freeze_len_t, freeze_len = _sample_scalar_int_fast(
            self.freeze_length_sampler, rng=generator, device=device, name="freeze_length"
        )
        freeze_p = sampler_sample(
            sampler=self.freeze_prob_sampler,
            shape=(batch_size,),
            rng=generator,
            device=device,
            dtype=torch.float32,
            name="freeze_prob",
        )  # [B]
        if num_levels < 2:
            raise ValueError(f"num_levels must be >= 2, got {num_levels}.")
        if stride < 1:
            raise ValueError(f"staircase_stride must be >= 1, got {stride}.")
        if freeze_len < 0 or freeze_len > seq_len:
            raise ValueError(f"freeze_length {freeze_len} must lie in [0, {seq_len}].")
        if not isinstance(self.freeze_prob_sampler, ConstantSampler) and torch.any(
            (freeze_p < 0.0) | (freeze_p > 1.0)
        ):
            raise ValueError("freeze_prob must lie in [0, 1].")

        out_x = self._quantize_values(signal, num_levels=num_levels, contract=contract)  # [B, C, L]
        out_obs = contract.obs_mask if contract is not None else None
        if out_obs is not None:
            out_x = torch.where(out_obs, out_x, signal)

        time_idx = torch.arange(seq_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, L]

        # Causal staircase hold: index (t // stride) * stride <= t.
        if stride > 1:
            stair_idx = ((time_idx // stride) * stride).expand(batch_size, channels, seq_len)  # [B, C, L]
            out_x = torch.gather(out_x, dim=-1, index=stair_idx)
            if out_obs is not None:
                out_obs = torch.gather(out_obs, dim=-1, index=stair_idx)

        # Causal contiguous time freeze: repeat value at freeze_start <= t.
        apply_freeze = (
            torch.rand((batch_size, channels), generator=generator, device=device)
            < freeze_p[:, None]
        )  # [B, C]
        max_start = max(1, seq_len - freeze_len + 1)
        freeze_start = torch.randint(
            0, max_start, (batch_size, channels), generator=generator, device=device
        )  # [B, C]
        if freeze_len > 0:
            in_freeze = (
                apply_freeze[:, :, None]
                & (time_idx >= freeze_start[:, :, None])
                & (time_idx < (freeze_start[:, :, None] + freeze_len))
            )  # [B, C, L]
            freeze_idx = torch.where(
                in_freeze,
                freeze_start[:, :, None].expand(batch_size, channels, seq_len),
                time_idx.expand(batch_size, channels, seq_len),
            )  # [B, C, L]
            out_x = torch.gather(out_x, dim=-1, index=freeze_idx)
            if out_obs is not None:
                out_obs = torch.gather(out_obs, dim=-1, index=freeze_idx)

        # Causal periodic duty-cycle gating.
        if self.duty_period > 0:
            on_len = max(1, int(round(self.duty_cycle * self.duty_period)))
            active = (time_idx % self.duty_period) < on_len  # [1, 1, L]
            if out_obs is not None:
                out_x = torch.where(active | ~out_obs, out_x, torch.zeros_like(out_x))
            else:
                out_x = torch.where(active, out_x, torch.zeros_like(out_x))

        # NEVER flip contract.is_binary to True!
        out_contract = (
            contract.replace(obs_mask=out_obs) if (contract is not None and out_obs is not None) else contract
        )
        meta = {
            "view": "DiscretizationView",
            "seed": seed,
            "mode": self.mode,
            "duty_period": self.duty_period,
            "duty_cycle": self.duty_cycle,
            "samples": {
                "num_levels": levels_t,
                "staircase_stride": stride_t,
                "freeze_prob": freeze_p,
                "freeze_length": freeze_len_t,
            },
            "spec": {
                "num_levels": self.num_levels_sampler.spec(),
                "staircase_stride": self.staircase_stride_sampler.spec(),
                "freeze_prob": self.freeze_prob_sampler.spec(),
                "freeze_length": self.freeze_length_sampler.spec(),
            },
            "process": process_meta,
        }
        if contract_dropped:
            meta["contract_dropped"] = True
        return input_state.with_updates(x=out_x, meta=meta, contract=out_contract)


class FutureCutoffView(View):
    """Randomly truncate ``known_future`` covariate availability past ``origin``.

    With per-channel probability ``p_future_cut``, selects a cutoff
    ``c in [origin + min_future_len, existing_cutoff]`` (strictly truncating
    whenever ``existing_cutoff > origin + min_future_len``), updates
    ``contract.future_cutoff``, and clears ``contract.obs_mask`` for
    ``t >= c`` on truncated ``known_future`` channels. Leaves ``Observation.x``
    unchanged so ``ModelInput.from_observation`` masks unavailable positions
    while retaining ground truth on the ``Observation``.
    """

    def __init__(
        self,
        *,
        p_future_cut: SamplerLike[float] = 0.0,
        min_future_len: int = 0,
    ) -> None:
        super().__init__()
        self.p_future_cut_sampler = sampler_from_value(p_future_cut, name="p_future_cut")
        _validate_prob_sampler(self.p_future_cut_sampler, name="p_future_cut")
        if isinstance(min_future_len, bool) or not isinstance(min_future_len, int):
            raise TypeError(
                f"min_future_len must be an int, got {type(min_future_len).__name__}."
            )
        if min_future_len < 0:
            raise ValueError(f"min_future_len must be non-negative, got {min_future_len}.")
        self.min_future_len = min_future_len

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Update ``contract.future_cutoff`` and ``contract.obs_mask`` for future-known channels."""
        if isinstance(input_state, LatentState):
            raise TypeError("FutureCutoffView expects an Observation, got LatentState.")
        process_meta = utils_extract_process_meta(input_state.meta)
        _check_input_firewall(input_state.meta, name="FutureCutoffView")
        signal = input_state.x  # [B, C, L]
        if signal.ndim != 3:
            raise ValueError(
                f"FutureCutoffView expects x with shape [B, C, L], got {tuple(signal.shape)}."
            )
        contract = input_state.contract
        if contract is None:
            raise ValueError("FutureCutoffView requires an Observation with a ChannelContract.")
        contract.validate_for_signal(signal, name="FutureCutoffView")

        batch_size, channels, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        cut_p = sampler_sample(
            sampler=self.p_future_cut_sampler,
            shape=(batch_size,),
            rng=generator,
            device=device,
            dtype=torch.float32,
            name="p_future_cut",
        )  # [B]
        if not isinstance(self.p_future_cut_sampler, ConstantSampler) and torch.any(
            (cut_p < 0.0) | (cut_p > 1.0)
        ):
            raise ValueError("p_future_cut must lie in [0, 1].")

        eligible = contract.channel_mask & contract.known_future_mask  # [B, C]
        draw = torch.rand((batch_size, channels), generator=generator, device=device)  # [B, C]
        do_cut = eligible & (draw < cut_p[:, None])  # [B, C]

        existing = contract.future_cutoff  # [B, C]
        low = torch.minimum(
            contract.origin[:, None] + self.min_future_len,
            existing,
        ).clamp(min=0)  # [B, C]
        span = (existing - low).clamp(min=0)  # [B, C]
        u_cut = torch.rand((batch_size, channels), generator=generator, device=device)  # [B, C]
        # Sample in [low, existing - 1] whenever span > 0 so cutting genuinely truncates.
        sampled_offset = torch.floor(u_cut * span.to(dtype=torch.float32)).to(dtype=torch.int64)
        sampled_cutoff = torch.where(
            span > 0,
            torch.minimum(low + sampled_offset, existing - 1),
            existing,
        )  # [B, C]
        new_cutoff = torch.where(do_cut, sampled_cutoff, existing)  # [B, C]

        time_idx = torch.arange(seq_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, L]
        post_cut = eligible[:, :, None] & (time_idx >= new_cutoff[:, :, None])  # [B, C, L]
        new_obs_mask = contract.obs_mask & ~post_cut  # [B, C, L]

        out_contract = contract.replace(
            obs_mask=new_obs_mask,
            future_cutoff=new_cutoff,
        )
        updated_process_meta = dict(process_meta)
        invalidated = utils_invalidate_oracle_meta(
            updated_process_meta, reason="FutureCutoffView"
        )
        meta = {
            "view": "FutureCutoffView",
            "seed": seed,
            "min_future_len": self.min_future_len,
            "samples": {
                "p_future_cut": cut_p,
                "future_cutoff": new_cutoff,
            },
            "spec": {
                "p_future_cut": self.p_future_cut_sampler.spec(),
            },
            "process": updated_process_meta,
        }
        if invalidated:
            meta["oracle_valid"] = False
        return input_state.with_updates(meta=meta, contract=out_contract)


def _validate_perm_tensor(perm: torch.Tensor, *, name: str) -> None:
    if not isinstance(perm, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(perm).__name__}.")
    if perm.dtype != torch.int64:
        raise ValueError(f"{name} must have dtype torch.int64, got {perm.dtype}.")
    if perm.ndim not in (1, 2):
        raise ValueError(f"{name} must have shape [C] or [B, C], got {tuple(perm.shape)}.")
    if perm.shape[-1] > 0:
        check = perm[None, :] if perm.ndim == 1 else perm
        sorted_p, _ = torch.sort(check, dim=1)
        expected = torch.arange(check.shape[1], device=check.device, dtype=torch.int64)[None, :].expand_as(check)
        if bool(torch.any(sorted_p != expected).item()):
            raise ValueError(
                f"{name} rows must each be a permutation of 0..{check.shape[1] - 1}."
            )


class VariatePermutationView(View):
    """Permute variate channels per row via ``x_out[b, i] = x[b, perm[b, i]]``.

    Preserves canonical process metadata untouched (tagged with
    ``"channel_coordinates": "canonical"`` on the shallow copy), stores ``perm``
    and ``inv_perm`` in its own view metadata, permutes ``ChannelContract`` via
    ``contract.permute_channels(perm)``, and replaces ``y["covariate_roles"]``
    with a full-width permuted ``y["channel_roles"]: int64[B, C]`` (using
    sentinel ``-1`` for target and inactive slots).
    """

    def __init__(
        self,
        *,
        fixed_perm: torch.Tensor | None = None,
        share_across_views: bool = False,
    ) -> None:
        super().__init__()
        if fixed_perm is not None:
            _validate_perm_tensor(fixed_perm, name="VariatePermutationView.fixed_perm")
            self.register_buffer("fixed_perm", fixed_perm.detach().clone())
        else:
            self.fixed_perm: torch.Tensor | None = None
        if not isinstance(share_across_views, bool):
            raise TypeError(
                f"share_across_views must be a bool, got {type(share_across_views).__name__}."
            )
        self.share_across_views = share_across_views

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Apply per-row channel permutation to ``x``, ``contract``, and role labels."""
        if isinstance(input_state, LatentState):
            raise TypeError("VariatePermutationView expects an Observation, got LatentState.")
        process_meta = utils_extract_process_meta(input_state.meta)
        contract_dropped = _check_input_firewall(input_state.meta, name="VariatePermutationView")
        signal = input_state.x  # [B, C, L]
        if signal.ndim != 3:
            raise ValueError(
                f"VariatePermutationView expects x with shape [B, C, L], got {tuple(signal.shape)}."
            )
        contract = input_state.contract
        if contract is not None:
            contract.validate_for_signal(signal, name="VariatePermutationView")

        batch_size, channels, seq_len = signal.shape
        device = signal.device

        if self.fixed_perm is not None:
            fp = self.fixed_perm.to(device=device, dtype=torch.int64)
            if fp.ndim == 1:
                if fp.shape[0] != channels:
                    raise ValueError(
                        f"fixed_perm length {fp.shape[0]} does not match C={channels}."
                    )
                perm = fp[None, :].expand(batch_size, channels).contiguous()  # [B, C]
            else:
                if fp.shape != (batch_size, channels):
                    raise ValueError(
                        f"fixed_perm shape {tuple(fp.shape)} does not match {(batch_size, channels)}."
                    )
                perm = fp.contiguous()  # [B, C]
            seed = None
        else:
            if self.share_across_views:
                proc_seed = process_meta.get("seed")
                if isinstance(proc_seed, bool) or not isinstance(proc_seed, int):
                    raise ValueError(
                        "VariatePermutationView(share_across_views=True) requires "
                        "integer process_meta['seed'] from ProcessGraph."
                    )
                seed = rng_derive_seed(proc_seed, 902101)
                generator = torch.Generator(device=device).manual_seed(seed)
            else:
                generator, seed, _ = rng_make_generator(rng=rng, device=device)
            perm = torch.argsort(
                torch.rand((batch_size, channels), generator=generator, device=device),
                dim=1,
            )  # [B, C]

        ch_arange = torch.arange(channels, device=device, dtype=torch.int64)[None, :].expand(
            batch_size, channels
        )  # [B, C]
        inv_perm = torch.empty_like(perm)  # [B, C]
        inv_perm.scatter_(dim=1, index=perm, src=ch_arange)

        perm_3d = perm[:, :, None].expand(batch_size, channels, seq_len)  # [B, C, L]
        out_x = torch.gather(signal, dim=1, index=perm_3d)  # [B, C, L]
        out_contract = contract.permute_channels(perm) if contract is not None else None

        # Never mutate input_state.y or shared process_meta in place.
        y_out = dict(input_state.y)
        if "covariate_roles" in y_out:
            cov_roles = y_out["covariate_roles"]
            if not isinstance(cov_roles, torch.Tensor) or cov_roles.ndim != 2:
                raise ValueError(
                    "y['covariate_roles'] must be a 2-D Tensor [B, C_cov], "
                    f"got {type(cov_roles).__name__} with shape {getattr(cov_roles, 'shape', None)}."
                )
            if cov_roles.shape[0] != batch_size:
                raise ValueError(
                    f"y['covariate_roles'] batch size {cov_roles.shape[0]} "
                    f"does not match signal batch size {batch_size}."
                )
            num_cov = int(cov_roles.shape[1])
            roles_meta = process_meta.get("covariate_roles")
            num_tgt_raw = roles_meta.get("num_targets") if isinstance(roles_meta, dict) else None
            if isinstance(num_tgt_raw, int) and not isinstance(num_tgt_raw, bool):
                cov_start = num_tgt_raw
                if cov_start + num_cov != channels:
                    raise ValueError(
                        f"covariate_roles width {num_cov} + num_targets {cov_start} "
                        f"does not match C={channels}."
                    )
            elif num_cov <= channels:
                cov_start = channels - num_cov
            else:
                raise ValueError(
                    f"covariate_roles width {num_cov} exceeds C={channels}."
                )
            full_roles = torch.full(
                (batch_size, channels), -1, dtype=cov_roles.dtype, device=cov_roles.device
            )  # [B, C]
            full_roles[:, cov_start : cov_start + num_cov] = cov_roles
            if contract is not None:
                full_roles = torch.where(
                    contract.channel_mask.to(device=full_roles.device),
                    full_roles,
                    torch.full_like(full_roles, -1),
                )
            y_out["channel_roles"] = torch.gather(
                full_roles, dim=1, index=perm.to(device=full_roles.device)
            )  # [B, C]
            y_out.pop("covariate_roles", None)
        elif "channel_roles" in y_out:
            prev_roles = y_out["channel_roles"]
            if isinstance(prev_roles, torch.Tensor) and prev_roles.shape == (batch_size, channels):
                y_out["channel_roles"] = torch.gather(
                    prev_roles, dim=1, index=perm.to(device=prev_roles.device)
                )  # [B, C]

        prev_views = input_state.meta.get("views")
        prior_perm_count = 0
        if isinstance(prev_views, list):
            prior_perm_count = sum(
                1
                for entry in prev_views
                if isinstance(entry, dict) and entry.get("view") == "VariatePermutationView"
            )
        elif input_state.meta.get("view") == "VariatePermutationView":
            prior_perm_count = 1

        out_process_meta = {**process_meta, "channel_coordinates": "canonical"}
        meta: dict[str, Any] = {
            "view": "VariatePermutationView",
            "seed": seed,
            "perm": perm,
            "inv_perm": inv_perm,
            "channel_coordinates": "permuted",
            "process": out_process_meta,
        }
        if prior_perm_count > 0:
            meta["stacked_permutation"] = True
        if contract_dropped:
            meta["contract_dropped"] = True
        return input_state.with_updates(x=out_x, y=y_out, meta=meta, contract=out_contract)
