"""Covariate drivers, hidden causal role linking, effects, and forecast noise.

Design notes:
    Clean-room PyTorch implementations inspired by Apache-2.0 references:
    - ``Nixtla/synforecast/groups/`` (``8e13c9b7``) for matched causal/decoy
      driver roles (``genuine_driver``, ``confounded_proxy``, ``consequence``,
      ``indirect_cause``, ``independent_decoy``).
    - ``Abel-ai-lab/Simons/calendar.py`` (``6e90b7ed``) for recoverable Fourier
      calendar harmonics enforcing ``period <= L / 2``.

Firewall invariant:
    Hidden causal roles, DAG edges, lags/leads, latent confounders, and true
    pre-noise covariate trajectories live strictly in ``state.meta`` /
    ``state.data`` / ``state.y`` and NEVER appear in ``ChannelContract`` or
    ``ModelInput``. ``consequence`` channels NEVER receive
    ``known_future_mask=True``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from ..core.types import ChannelContract
from ._scan import _autocast_device_type, _fp32_no_autocast, blelloch_affine_scan
from ._tier1_common import (
    sample_log_uniform_range,
    sample_normalized_probs,
    sample_uniform_range,
    validate_range,
    validate_tier1_dims,
    validate_unique_names,
)
from .graph import ProcessNode, ProcessState

SUPPORTED_DRIVER_FAMILIES: tuple[str, ...] = (
    "step",
    "gauss",
    "piecewise",
    "promo",
    "price",
    "schedule",
    "setpoint",
    "rare_precedent",
    "calendar",
)
BINARY_DRIVER_FAMILIES: tuple[str, ...] = ("promo", "schedule", "rare_precedent")
CONTINUOUS_DRIVER_FAMILIES: tuple[str, ...] = (
    "step",
    "gauss",
    "piecewise",
    "price",
    "setpoint",
    "calendar",
)
EXACT_FORECAST_FAMILIES: tuple[str, ...] = ("schedule", "price", "setpoint")

SUPPORTED_COVARIATE_ROLES: tuple[str, ...] = (
    "genuine_driver",
    "confounded_proxy",
    "consequence",
    "indirect_cause",
    "independent_decoy",
)
COVARIATE_ROLE_TO_ID: dict[str, int] = {
    role: idx for idx, role in enumerate(SUPPORTED_COVARIATE_ROLES)
}

_DEFAULT_CALENDAR_PERIODS: tuple[int, ...] = (7, 12, 14, 24, 28, 30, 52, 96, 168, 365)


def _resolve_calendar_periods(
    *,
    seq_len: int,
    calendar_periods: Sequence[int] | None,
) -> tuple[int, ...]:
    """Validate explicit calendar periods or select recoverable defaults (``2 <= P <= L/2``)."""
    max_period = seq_len // 2
    if max_period < 2:
        raise ValueError(
            f"Recoverable calendar/schedule drivers require seq_len >= 4 (period <= L/2), "
            f"got seq_len={seq_len}."
        )
    if calendar_periods is not None:
        if not calendar_periods:
            raise ValueError("calendar_periods must be non-empty when provided.")
        resolved: list[int] = []
        for period in calendar_periods:
            if isinstance(period, bool) or not isinstance(period, int):
                raise TypeError(
                    f"calendar_periods entries must be ints, got {type(period).__name__}."
                )
            if period < 2 or period > max_period:
                raise ValueError(
                    f"Calendar period {period} violates recoverability contract "
                    f"2 <= period <= seq_len // 2 ({max_period}) for seq_len={seq_len}."
                )
            resolved.append(period)
        return tuple(resolved)

    defaults = tuple(p for p in _DEFAULT_CALENDAR_PERIODS if 2 <= p <= max_period)
    if defaults:
        return defaults
    fallback = sorted({max(2, seq_len // 4), max_period})
    return tuple(p for p in fallback if 2 <= p <= max_period)


def _resolve_shared_origin(
    state: ProcessState,
    *,
    batch_size: int,
    seq_len: int,
    history_len: int,
    origin_frac_range: tuple[float, float],
    sample_origin: bool,
    target_contract_key: str | None,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Return the single process-owned ``origin: int64[B]`` shared across nodes and views."""
    existing_contract: ChannelContract | None = None
    if target_contract_key is not None and target_contract_key in state.data:
        raw = state.data[target_contract_key]
        if not isinstance(raw, ChannelContract):
            raise TypeError(
                f"Expected '{target_contract_key}' to be a ChannelContract, "
                f"got {type(raw).__name__}."
            )
        existing_contract = raw

    if (existing_contract is not None and state.meta.get("origin_sampled") is True) or (
        not sample_origin and existing_contract is not None
    ):
        return existing_contract.origin

    if not sample_origin:
        # Fixed mid-window origin inside [H, H + L] when no upstream contract exists.
        low_f, high_f = origin_frac_range
        frac = 0.5 * (low_f + high_f)
        origin_val = history_len + int(round(frac * float(seq_len)))
        origin = torch.full(
            (batch_size,),
            max(history_len, min(history_len + seq_len, origin_val)),
            dtype=torch.int64,
            device=device,
        )  # [B]
        state.meta["origin_sampled"] = True
        return origin

    low_f, high_f = origin_frac_range
    frac = sample_uniform_range((low_f, high_f), (batch_size,), rng=rng, device=device)  # [B]
    origin = history_len + torch.round(frac * float(seq_len)).to(dtype=torch.int64)  # [B]
    origin = origin.clamp(min=history_len, max=history_len + seq_len)
    state.meta["origin_sampled"] = True
    if existing_contract is not None and target_contract_key is not None:
        state.data[target_contract_key] = existing_contract.replace(
            origin=origin,
            future_cutoff=torch.minimum(existing_contract.future_cutoff, origin[:, None]),
        )
    return origin


def _gen_step_driver(
    batch_size: int,
    channels: int,
    total_len: int,
    *,
    num_steps_range: tuple[int, int],
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    max_jumps = num_steps_range[1]
    time_idx = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, T]
    # Sorted changepoints; pad inactive jumps past total_len.
    jump_pos = torch.randint(
        1, max(2, total_len), (batch_size, channels, max_jumps), generator=rng, device=device
    )  # [B, C, J]
    jump_pos, _ = torch.sort(jump_pos, dim=-1)
    jump_count = torch.randint(
        num_steps_range[0],
        num_steps_range[1] + 1,
        (batch_size, channels, 1),
        generator=rng,
        device=device,
    )  # [B, C, 1]
    slot = torch.arange(max_jumps, device=device)[None, None, :]  # [1, 1, J]
    active_jumps = (slot < jump_count).to(dtype=torch.float32)  # [B, C, J]
    seg_idx = (time_idx[:, :, :, None] >= jump_pos[:, :, None, :]) & (active_jumps[:, :, None, :] > 0.0)
    bucket = seg_idx.sum(dim=-1)  # [B, C, T]
    levels = torch.randn((batch_size, channels, max_jumps + 1), generator=rng, device=device)  # [B, C, J+1]
    return torch.gather(levels, dim=-1, index=bucket)  # [B, C, T]


def _gen_gauss_driver(
    batch_size: int,
    channels: int,
    total_len: int,
    *,
    num_events: int,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    t = torch.arange(total_len, device=device, dtype=torch.float32)[None, None, :, None]  # [1, 1, T, 1]
    centers = sample_uniform_range(
        (0.0, float(max(1, total_len - 1))),
        (batch_size, channels, 1, num_events),
        rng=rng,
        device=device,
    )  # [B, C, 1, E]
    min_sigma = max(1.5, 0.01 * float(total_len))
    max_sigma = max(min_sigma + 0.5, 0.08 * float(total_len))
    sigmas = sample_log_uniform_range(
        (min_sigma, max_sigma),
        (batch_size, channels, 1, num_events),
        rng=rng,
        device=device,
    )  # [B, C, 1, E]
    signs = torch.where(
        torch.rand((batch_size, channels, 1, num_events), generator=rng, device=device) < 0.5,
        -torch.ones((1,), device=device),
        torch.ones((1,), device=device),
    )
    amps = signs * sample_uniform_range(
        (0.7, 1.8), (batch_size, channels, 1, num_events), rng=rng, device=device
    )  # [B, C, 1, E]
    active = (
        torch.rand((batch_size, channels, 1, num_events), generator=rng, device=device) < 0.75
    ).to(dtype=torch.float32)  # [B, C, 1, E]
    # Guarantee at least one Gaussian pulse per channel.
    active[:, :, :, 0] = 1.0
    bell = torch.exp(-0.5 * ((t - centers) / sigmas).square())  # [B, C, T, E]
    return (amps * active * bell).sum(dim=-1)  # [B, C, T]


def _gen_piecewise_driver(
    batch_size: int,
    channels: int,
    total_len: int,
    *,
    num_segments: int,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    num_knots = num_segments + 1
    if total_len < 2:
        return torch.randn((batch_size, channels, 1), generator=rng, device=device).expand(
            batch_size, channels, total_len
        )
    inner = torch.rand(
        (batch_size, channels, max(0, num_knots - 2)), generator=rng, device=device
    ) * float(total_len - 1)  # [B, C, K-2]
    inner, _ = torch.sort(inner, dim=-1)
    start_k = torch.zeros((batch_size, channels, 1), device=device, dtype=torch.float32)
    end_k = torch.full((batch_size, channels, 1), float(total_len - 1), device=device, dtype=torch.float32)
    knots = torch.cat([start_k, inner, end_k], dim=-1).contiguous()  # [B, C, K]
    values = torch.randn((batch_size, channels, num_knots), generator=rng, device=device)  # [B, C, K]
    t_query = torch.arange(total_len, device=device, dtype=torch.float32)[None, None, :].expand(
        batch_size, channels, total_len
    ).contiguous()  # [B, C, T]
    right = torch.searchsorted(knots, t_query).clamp(min=1, max=num_knots - 1)  # [B, C, T]
    left = right - 1
    x0 = torch.gather(knots, dim=-1, index=left)
    x1 = torch.gather(knots, dim=-1, index=right)
    y0 = torch.gather(values, dim=-1, index=left)
    y1 = torch.gather(values, dim=-1, index=right)
    alpha = ((t_query - x0) / (x1 - x0).clamp(min=1e-5)).clamp(0.0, 1.0)
    return y0 + alpha * (y1 - y0)  # [B, C, T]


def _gen_promo_driver(
    batch_size: int,
    channels: int,
    total_len: int,
    *,
    num_pulses: int,
    max_width: int,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    time_idx = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, :, None]  # [1, 1, T, 1]
    width_hi = max(1, min(max_width, max(1, total_len // 12)))
    widths = torch.randint(
        1, width_hi + 1, (batch_size, channels, 1, num_pulses), generator=rng, device=device
    )  # [B, C, 1, P]
    max_start = max(1, total_len - width_hi + 1)
    starts = torch.randint(
        0, max_start, (batch_size, channels, 1, num_pulses), generator=rng, device=device
    )  # [B, C, 1, P]
    active = torch.rand((batch_size, channels, 1, num_pulses), generator=rng, device=device) < 0.7
    active[:, :, :, 0] = True
    on_mask = active & (time_idx >= starts) & (time_idx < (starts + widths))  # [B, C, T, P]
    return on_mask.any(dim=-1).to(dtype=torch.float32)  # [B, C, T]


def _gen_price_driver(
    batch_size: int,
    channels: int,
    total_len: int,
    *,
    num_steps_range: tuple[int, int],
    price_range: tuple[float, float],
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    max_jumps = num_steps_range[1]
    time_idx = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, T]
    jump_pos = torch.randint(
        1, max(2, total_len), (batch_size, channels, max_jumps), generator=rng, device=device
    )
    jump_pos, _ = torch.sort(jump_pos, dim=-1)
    jump_count = torch.randint(
        num_steps_range[0],
        num_steps_range[1] + 1,
        (batch_size, channels, 1),
        generator=rng,
        device=device,
    )
    slot = torch.arange(max_jumps, device=device)[None, None, :]
    active_jumps = slot < jump_count
    bucket = ((time_idx[:, :, :, None] >= jump_pos[:, :, None, :]) & active_jumps[:, :, None, :]).sum(dim=-1)
    levels = sample_uniform_range(
        price_range, (batch_size, channels, max_jumps + 1), rng=rng, device=device
    )  # [B, C, J+1]
    return torch.gather(levels, dim=-1, index=bucket)  # [B, C, T]


def _gen_schedule_driver(
    batch_size: int,
    channels: int,
    total_len: int,
    *,
    periods: tuple[int, ...],
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    period_table = torch.tensor(periods, device=device, dtype=torch.int64)  # [P]
    p_idx = torch.randint(
        0, len(periods), (batch_size, channels), generator=rng, device=device
    )  # [B, C]
    chosen_p = period_table[p_idx]  # [B, C]
    duty = sample_uniform_range((0.2, 0.6), (batch_size, channels), rng=rng, device=device)  # [B, C]
    on_len = torch.clamp(torch.round(duty * chosen_p.to(torch.float32)).to(torch.int64), min=1)  # [B, C]
    on_len = torch.minimum(on_len, (chosen_p - 1).clamp(min=1))
    phase = (
        torch.rand((batch_size, channels), generator=rng, device=device)
        * chosen_p.to(torch.float32)
    ).to(dtype=torch.int64)  # [B, C]
    t = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, T]
    return (((t + phase[:, :, None]) % chosen_p[:, :, None]) < on_len[:, :, None]).to(
        dtype=torch.float32
    )  # [B, C, T]


def _gen_setpoint_driver(
    batch_size: int,
    channels: int,
    total_len: int,
    *,
    num_steps_range: tuple[int, int],
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    levels_vocab = torch.tensor([-1.5, -0.75, 0.0, 0.75, 1.5], device=device, dtype=torch.float32)
    max_jumps = num_steps_range[1]
    time_idx = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, :]
    jump_pos = torch.randint(
        1, max(2, total_len), (batch_size, channels, max_jumps), generator=rng, device=device
    )
    jump_pos, _ = torch.sort(jump_pos, dim=-1)
    jump_count = torch.randint(
        num_steps_range[0],
        num_steps_range[1] + 1,
        (batch_size, channels, 1),
        generator=rng,
        device=device,
    )
    slot = torch.arange(max_jumps, device=device)[None, None, :]
    active_jumps = slot < jump_count
    bucket = ((time_idx[:, :, :, None] >= jump_pos[:, :, None, :]) & active_jumps[:, :, None, :]).sum(dim=-1)
    level_ids = torch.randint(
        0, len(levels_vocab), (batch_size, channels, max_jumps + 1), generator=rng, device=device
    )
    levels = levels_vocab[level_ids]  # [B, C, J+1]
    return torch.gather(levels, dim=-1, index=bucket)  # [B, C, T]


def _gen_rare_precedent_driver(
    batch_size: int,
    channels: int,
    total_len: int,
    *,
    origin: torch.Tensor,
    count_range: tuple[int, int],
    width_range: tuple[int, int],
    post_prob: float,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Emit sparse binary ``{0, 1}`` flags with strictly identical prevalence parameters."""
    time_idx = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, T]
    max_hist = count_range[1]
    hist_count = torch.randint(
        count_range[0],
        count_range[1] + 1,
        (batch_size, channels, 1),
        generator=rng,
        device=device,
    )  # [B, C, 1]
    widths_h = torch.randint(
        width_range[0],
        width_range[1] + 1,
        (batch_size, channels, max_hist),
        generator=rng,
        device=device,
    )  # [B, C, K]
    origin_exp = origin[:, None, None]  # [B, 1, 1]
    avail_h = (origin_exp - widths_h).clamp(min=0)  # [B, C, K]
    starts_h = torch.floor(
        torch.rand((batch_size, channels, max_hist), generator=rng, device=device)
        * (avail_h.to(torch.float32) + 1.0)
    ).to(dtype=torch.int64)  # [B, C, K]
    starts_h = torch.minimum(starts_h, avail_h)
    slot = torch.arange(max_hist, device=device)[None, None, :]
    valid_h = (slot < hist_count) & (origin_exp >= widths_h)  # [B, C, K]
    hist_on = (
        valid_h[:, :, None, :]
        & (time_idx[:, :, :, None] >= starts_h[:, :, None, :])
        & (time_idx[:, :, :, None] < (starts_h + widths_h)[:, :, None, :])
    ).any(dim=-1)  # [B, C, T]

    # Optional single post-origin event with identical post_prob across roles.
    width_f = torch.randint(
        width_range[0], width_range[1] + 1, (batch_size, channels), generator=rng, device=device
    )  # [B, C]
    rem_f = (total_len - origin[:, None] - width_f).clamp(min=0)  # [B, C]
    offset_f = torch.floor(
        torch.rand((batch_size, channels), generator=rng, device=device)
        * (rem_f.to(torch.float32) + 1.0)
    ).to(dtype=torch.int64)
    offset_f = torch.minimum(offset_f, rem_f)
    start_f = origin[:, None] + offset_f  # [B, C]
    fire_f = (
        (torch.rand((batch_size, channels), generator=rng, device=device) < post_prob)
        & ((total_len - origin[:, None]) >= width_f)
    )  # [B, C]
    post_on = (
        fire_f[:, :, None]
        & (time_idx >= start_f[:, :, None])
        & (time_idx < (start_f + width_f)[:, :, None])
    )  # [B, C, T]
    return (hist_on | post_on).to(dtype=torch.float32)  # [B, C, T]


def _gen_calendar_driver(
    batch_size: int,
    channels: int,
    total_len: int,
    *,
    periods: tuple[int, ...],
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Emit recoverable unit-RMS Fourier calendar harmonics (``period <= L / 2``)."""
    period_table = torch.tensor(periods, device=device, dtype=torch.float32)  # [P]
    p_idx = torch.randint(
        0, len(periods), (batch_size, channels), generator=rng, device=device
    )  # [B, C]
    chosen_p = period_table[p_idx]  # [B, C]
    coeff_sin = torch.randn((batch_size, channels), generator=rng, device=device)
    coeff_cos = torch.randn((batch_size, channels), generator=rng, device=device)
    # Analytical RMS normalization: E[(a sin + b cos)^2] = 0.5 * (a^2 + b^2).
    norm = torch.sqrt(0.5 * (coeff_sin.square() + coeff_cos.square())).clamp(min=1e-6)
    coeff_sin = coeff_sin / norm
    coeff_cos = coeff_cos / norm
    t = torch.arange(total_len, device=device, dtype=torch.float32)[None, None, :]  # [1, 1, T]
    angle = (2.0 * math.pi) * t / chosen_p[:, :, None]  # [B, C, T]
    signal = coeff_sin[:, :, None] * torch.sin(angle) + coeff_cos[:, :, None] * torch.cos(angle)
    return signal, chosen_p.to(dtype=torch.int64)


def _generate_drivers_by_family_ids(
    family_ids: torch.Tensor,
    *,
    families: tuple[str, ...],
    total_len: int,
    origin: torch.Tensor,
    calendar_periods: tuple[int, ...] | None,
    rare_count_range: tuple[int, int],
    rare_width_range: tuple[int, int],
    rare_post_prob: float,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized generation of all requested driver families selected by ``family_ids [B, C]``.

    Returns:
        ``(drivers [B, C, T], is_binary [B, C], exact_mask [B, C], cal_periods [B, C])``.
        Non-calendar channels record ``cal_periods == 0``.
    """
    batch_size, channels = family_ids.shape
    out = torch.zeros((batch_size, channels, total_len), device=device, dtype=torch.float32)  # [B, C, T]
    is_binary = torch.zeros((batch_size, channels), device=device, dtype=torch.bool)  # [B, C]
    exact_mask = torch.zeros((batch_size, channels), device=device, dtype=torch.bool)  # [B, C]
    cal_periods_out = torch.zeros((batch_size, channels), device=device, dtype=torch.int64)  # [B, C]

    for fam_idx, fam_name in enumerate(families):
        mask = family_ids == fam_idx  # [B, C]
        if fam_name == "step":
            cand = _gen_step_driver(
                batch_size, channels, total_len, num_steps_range=(1, 4), rng=rng, device=device
            )
        elif fam_name == "gauss":
            cand = _gen_gauss_driver(
                batch_size, channels, total_len, num_events=3, rng=rng, device=device
            )
        elif fam_name == "piecewise":
            cand = _gen_piecewise_driver(
                batch_size, channels, total_len, num_segments=4, rng=rng, device=device
            )
        elif fam_name == "promo":
            cand = _gen_promo_driver(
                batch_size, channels, total_len, num_pulses=3, max_width=8, rng=rng, device=device
            )
        elif fam_name == "price":
            cand = _gen_price_driver(
                batch_size,
                channels,
                total_len,
                num_steps_range=(1, 4),
                price_range=(0.6, 1.4),
                rng=rng,
                device=device,
            )
        elif fam_name == "schedule":
            assert calendar_periods is not None
            cand = _gen_schedule_driver(
                batch_size, channels, total_len, periods=calendar_periods, rng=rng, device=device
            )
        elif fam_name == "setpoint":
            cand = _gen_setpoint_driver(
                batch_size, channels, total_len, num_steps_range=(1, 3), rng=rng, device=device
            )
        elif fam_name == "rare_precedent":
            cand = _gen_rare_precedent_driver(
                batch_size,
                channels,
                total_len,
                origin=origin,
                count_range=rare_count_range,
                width_range=rare_width_range,
                post_prob=rare_post_prob,
                rng=rng,
                device=device,
            )
        else:
            # fam_name == "calendar"
            assert calendar_periods is not None
            cand, chosen_p = _gen_calendar_driver(
                batch_size, channels, total_len, periods=calendar_periods, rng=rng, device=device
            )
            cal_periods_out = torch.where(mask, chosen_p, cal_periods_out)

        out = torch.where(mask[:, :, None], cand, out)
        if fam_name in BINARY_DRIVER_FAMILIES:
            is_binary = is_binary | mask
        if fam_name in EXACT_FORECAST_FAMILIES:
            exact_mask = exact_mask | mask

    return out, is_binary, exact_mask, cal_periods_out


def _validate_rare_params(
    *,
    rare_count_range: tuple[int, int],
    rare_width_range: tuple[int, int],
    rare_post_prob: float,
) -> tuple[tuple[int, int], tuple[int, int], float]:
    if len(rare_count_range) != 2 or rare_count_range[0] < 1 or rare_count_range[1] < rare_count_range[0]:
        raise ValueError(
            f"rare_count_range must satisfy 1 <= low <= high, got {rare_count_range!r}."
        )
    if len(rare_width_range) != 2 or rare_width_range[0] < 1 or rare_width_range[1] < rare_width_range[0]:
        raise ValueError(
            f"rare_width_range must satisfy 1 <= low <= high, got {rare_width_range!r}."
        )
    prob = float(rare_post_prob)
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"rare_post_prob must lie in [0, 1], got {rare_post_prob}.")
    return (int(rare_count_range[0]), int(rare_count_range[1])), (
        int(rare_width_range[0]),
        int(rare_width_range[1]),
    ), prob


def _shift_causal_per_pair(
    signal: torch.Tensor,
    lags: torch.Tensor,
    max_lag: int,
) -> torch.Tensor:
    """Gather ``signal[b, src, t - lag]`` strictly causally with zero left-padding."""
    batch_size, src_channels, total_len = signal.shape
    if max_lag == 0:
        return signal[:, :, :, None]  # unused helper guard
    padded = F.pad(signal, (max_lag, 0))  # [B, src, T + max_lag]
    t = torch.arange(total_len, device=signal.device, dtype=torch.int64)  # [T]
    # lags: [B, dst, src]
    idx = (max_lag + t[None, None, None, :] - lags[:, :, :, None]).clamp(0, total_len + max_lag - 1)
    expanded = padded[:, None, :, :].expand(batch_size, lags.shape[1], src_channels, total_len + max_lag)
    return torch.gather(expanded, dim=-1, index=idx)  # [B, dst, src, T]


def _causal_shift_1d_batch(signal: torch.Tensor, lags: torch.Tensor, max_lag: int) -> torch.Tensor:
    """Shift ``signal [B, C, T]`` by per-`(b, c)` non-negative integer ``lags [B, C]``."""
    batch_size, channels, total_len = signal.shape
    if max_lag == 0:
        return signal
    padded = F.pad(signal, (max_lag, 0))  # [B, C, T + max_lag]
    t = torch.arange(total_len, device=signal.device, dtype=torch.int64)[None, None, :]  # [1, 1, T]
    idx = max_lag + t - lags[:, :, None]  # [B, C, T]
    return torch.gather(padded, dim=-1, index=idx)  # [B, C, T]


def _causal_shift_const(signal: torch.Tensor, lag: int) -> torch.Tensor:
    if lag == 0:
        return signal
    total_len = int(signal.shape[-1])
    if lag >= total_len:
        return torch.zeros_like(signal)
    return F.pad(signal[..., :-lag], (lag, 0))


class CovariateDriversNode(ProcessNode):
    """Pure-PyTorch GPU covariate driver generator emitting ``[B, C_cov, H + L]``.

    Supports all 9 driver families: ``step``, ``gauss``, ``piecewise``,
    ``promo``, ``price``, ``schedule``, ``setpoint``, ``rare_precedent``, and
    recoverable ``calendar`` harmonics (enforcing ``period <= L / 2``).
    Declares ``is_binary`` explicitly at creation and shares the single
    process-owned ``origin: int64[B]``.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int,
        num_covariates: int,
        families: Sequence[str] = SUPPORTED_DRIVER_FAMILIES,
        weights: Sequence[float] | None = None,
        channel_families: Sequence[str] | None = None,
        known_future_prob: float = 0.5,
        known_future_mask: Sequence[bool] | None = None,
        calendar_periods: Sequence[int] | None = None,
        rare_count_range: tuple[int, int] = (1, 2),
        rare_width_range: tuple[int, int] = (1, 4),
        rare_post_prob: float = 0.5,
        origin_frac_range: tuple[float, float] = (0.35, 0.75),
        sample_origin: bool = True,
        target_contract_key: str | None = "channel_contract",
        out_key: str = "covariates",
        contract_out_key: str = "covariate_contract",
        node_name: str = "CovariateDriversNode",
    ) -> None:
        super().__init__()
        self.total_len = validate_tier1_dims(
            seq_len=seq_len, history_len=history_len, channels=num_covariates
        )
        self.seq_len = seq_len
        self.history_len = history_len
        self.num_covariates = num_covariates
        fam_tuple = tuple(families)
        validate_unique_names(
            fam_tuple, allowed=SUPPORTED_DRIVER_FAMILIES, context="CovariateDriversNode"
        )
        self.families = fam_tuple
        if channel_families is not None:
            cf = tuple(channel_families)
            if len(cf) != num_covariates:
                raise ValueError(
                    f"channel_families length {len(cf)} must match num_covariates={num_covariates}."
                )
            unknown = [name for name in cf if name not in fam_tuple]
            if unknown:
                raise ValueError(
                    f"channel_families entries {unknown} must be in families={fam_tuple}."
                )
            self.channel_families: tuple[str, ...] | None = cf
        else:
            self.channel_families = None

        probs = sample_normalized_probs(weights, len(fam_tuple), name="CovariateDriversNode")
        self.register_buffer("family_probs", probs)

        if not (0.0 <= float(known_future_prob) <= 1.0):
            raise ValueError(f"known_future_prob must lie in [0, 1], got {known_future_prob}.")
        self.known_future_prob = float(known_future_prob)
        if known_future_mask is not None:
            kf = tuple(bool(v) for v in known_future_mask)
            if len(kf) != num_covariates:
                raise ValueError(
                    f"known_future_mask length {len(kf)} must match num_covariates={num_covariates}."
                )
            self.fixed_known_future: tuple[bool, ...] | None = kf
        else:
            self.fixed_known_future = None

        needs_periods = any(f in ("calendar", "schedule") for f in fam_tuple) or (
            calendar_periods is not None
        )
        self.calendar_periods: tuple[int, ...] | None = (
            _resolve_calendar_periods(seq_len=seq_len, calendar_periods=calendar_periods)
            if needs_periods
            else None
        )
        self.rare_count_range, self.rare_width_range, self.rare_post_prob = _validate_rare_params(
            rare_count_range=rare_count_range,
            rare_width_range=rare_width_range,
            rare_post_prob=rare_post_prob,
        )
        low_o, high_o = validate_range(origin_frac_range, name="origin_frac_range")
        if not (0.0 <= low_o <= high_o <= 1.0):
            raise ValueError(
                f"origin_frac_range must lie in [0, 1], got {origin_frac_range!r}."
            )
        self.origin_frac_range = (low_o, high_o)
        self.sample_origin = bool(sample_origin)
        self.target_contract_key = target_contract_key
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit covariate drivers ``[B, C_cov, H + L]`` and matching ``ChannelContract``."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        origin = _resolve_shared_origin(
            state,
            batch_size=batch_size,
            seq_len=self.seq_len,
            history_len=self.history_len,
            origin_frac_range=self.origin_frac_range,
            sample_origin=self.sample_origin,
            target_contract_key=self.target_contract_key,
            rng=rng,
            device=device,
        )  # [B]

        if self.channel_families is not None:
            ids = torch.tensor(
                [self.families.index(name) for name in self.channel_families],
                device=device,
                dtype=torch.int64,
            )[None, :].expand(batch_size, self.num_covariates)  # [B, C_cov]
        else:
            probs = self.family_probs.to(device=device, dtype=torch.float32)  # [F]
            sampled = torch.multinomial(
                probs,
                num_samples=batch_size * self.num_covariates,
                replacement=True,
                generator=rng,
            )  # [B * C_cov]
            ids = sampled.view(batch_size, self.num_covariates).to(dtype=torch.int64)  # [B, C_cov]

        drivers, is_binary, exact_mask, cal_periods = _generate_drivers_by_family_ids(
            ids,
            families=self.families,
            total_len=self.total_len,
            origin=origin,
            calendar_periods=self.calendar_periods,
            rare_count_range=self.rare_count_range,
            rare_width_range=self.rare_width_range,
            rare_post_prob=self.rare_post_prob,
            rng=rng,
            device=device,
        )

        if self.fixed_known_future is not None:
            known_future = torch.tensor(
                self.fixed_known_future, device=device, dtype=torch.bool
            )[None, :].expand(batch_size, self.num_covariates).contiguous()  # [B, C_cov]
        else:
            known_future = (
                torch.rand((batch_size, self.num_covariates), generator=rng, device=device)
                < self.known_future_prob
            )  # [B, C_cov]

        channel_mask = torch.ones((batch_size, self.num_covariates), dtype=torch.bool, device=device)
        target_mask = torch.zeros((batch_size, self.num_covariates), dtype=torch.bool, device=device)
        obs_mask = torch.ones(
            (batch_size, self.num_covariates, self.total_len), dtype=torch.bool, device=device
        )
        future_cutoff = torch.where(
            known_future,
            torch.full((batch_size, self.num_covariates), self.total_len, dtype=torch.int64, device=device),
            origin[:, None].expand(batch_size, self.num_covariates),
        )  # [B, C_cov]
        cov_contract = ChannelContract._construct_unchecked(
            channel_mask=channel_mask,
            target_mask=target_mask,
            known_future_mask=known_future,
            is_binary=is_binary,
            obs_mask=obs_mask,
            origin=origin,
            future_cutoff=future_cutoff,
        )

        state.data[self.out_key] = drivers
        state.data[self.contract_out_key] = cov_contract
        state.data["_covariate_driver_meta"] = {
            "exact_mask": exact_mask,
            "driver_family_ids": ids,
            "driver_family_names": list(self.families),
            "calendar_periods": cal_periods,
        }
        state.meta.setdefault("covariate_drivers", {})[self.node_name] = {
            "driver_family_names": list(self.families),
            "driver_family_ids": ids,
            "calendar_periods": cal_periods,
            "rare_count_range": list(self.rare_count_range),
            "rare_width_range": list(self.rare_width_range),
            "rare_post_prob": self.rare_post_prob,
        }
        return state


class LinkedDriversNode(ProcessNode):
    """Build matched-marginal covariates spanning all 5 hidden causal roles.

    Roles:
        - ``genuine_driver``: exogenous driver causally affecting targets.
        - ``confounded_proxy``: shares latent factor ``u_t`` with targets (zero
          direct causal effect on targets).
        - ``consequence``: causally driven by targets with lag ``>= 1``.
          **Hard ban:** ``known_future_mask`` is always forced to ``False``.
        - ``indirect_cause``: causally drives an intermediate ``genuine_driver``
          channel with lag ``>= 1``.
        - ``independent_decoy``: independent draw from the **exact same marginal
          family, sparsity, and availability distribution** as a paired
          ``genuine_driver`` channel, with zero causal or predictive link.

    Firewall:
        Hidden causal roles are stored strictly inside
        ``state.meta["covariate_roles"]`` (and optional ``state.y["covariate_roles"]``),
        never in ``ChannelContract`` or ``ModelInput``.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int,
        roles: Sequence[str] | None = None,
        num_covariates: int = 5,
        families: Sequence[str] = SUPPORTED_DRIVER_FAMILIES,
        weights: Sequence[float] | None = None,
        channel_families: Sequence[str] | None = None,
        known_future_prob: float = 0.5,
        known_future_override: Sequence[bool] | None = None,
        calendar_periods: Sequence[int] | None = None,
        rare_count_range: tuple[int, int] = (1, 2),
        rare_width_range: tuple[int, int] = (1, 4),
        rare_post_prob: float = 0.5,
        origin_frac_range: tuple[float, float] = (0.35, 0.75),
        sample_origin: bool = True,
        confounder_phi_range: tuple[float, float] = (0.75, 0.94),
        proxy_confound_weight: float = 0.85,
        proxy_lag_range: tuple[int, int] = (0, 3),
        indirect_lag_range: tuple[int, int] = (1, 6),
        indirect_weight_range: tuple[float, float] = (0.5, 1.0),
        consequence_lag_range: tuple[int, int] = (1, 8),
        consequence_weight_range: tuple[float, float] = (0.5, 1.0),
        emit_role_label: bool = True,
        target_key: str = "latent",
        target_contract_key: str | None = "channel_contract",
        out_key: str = "covariates",
        contract_out_key: str = "covariate_contract",
        link_state_key: str = "_covariate_link_state",
        node_name: str = "LinkedDriversNode",
    ) -> None:
        super().__init__()
        if roles is None:
            if isinstance(num_covariates, bool) or not isinstance(num_covariates, int) or num_covariates < 1:
                raise ValueError(f"num_covariates must be a positive int, got {num_covariates!r}.")
            resolved_roles = tuple(
                SUPPORTED_COVARIATE_ROLES[idx % len(SUPPORTED_COVARIATE_ROLES)]
                for idx in range(num_covariates)
            )
        else:
            resolved_roles = tuple(roles)
            if not resolved_roles:
                raise ValueError("roles must be non-empty when provided.")
            unknown_roles = [r for r in resolved_roles if r not in SUPPORTED_COVARIATE_ROLES]
            if unknown_roles:
                raise ValueError(
                    f"Unsupported covariate roles {unknown_roles}; "
                    f"allowed={SUPPORTED_COVARIATE_ROLES}."
                )
        num_cov = len(resolved_roles)
        self.total_len = validate_tier1_dims(
            seq_len=seq_len, history_len=history_len, channels=num_cov
        )
        self.seq_len = seq_len
        self.history_len = history_len
        self.roles = resolved_roles
        self.num_covariates = num_cov

        self.genuine_indices = tuple(i for i, r in enumerate(resolved_roles) if r == "genuine_driver")
        self.proxy_indices = tuple(i for i, r in enumerate(resolved_roles) if r == "confounded_proxy")
        self.consequence_indices = tuple(i for i, r in enumerate(resolved_roles) if r == "consequence")
        self.indirect_indices = tuple(i for i, r in enumerate(resolved_roles) if r == "indirect_cause")
        self.decoy_indices = tuple(i for i, r in enumerate(resolved_roles) if r == "independent_decoy")

        if self.indirect_indices and not self.genuine_indices:
            raise ValueError(
                "LinkedDriversNode role 'indirect_cause' requires at least one "
                "'genuine_driver' channel to act as an intermediate."
            )

        fam_tuple = tuple(families)
        validate_unique_names(
            fam_tuple, allowed=SUPPORTED_DRIVER_FAMILIES, context="LinkedDriversNode"
        )
        self.families = fam_tuple
        self.continuous_families = tuple(f for f in fam_tuple if f in CONTINUOUS_DRIVER_FAMILIES)
        if (self.proxy_indices or self.consequence_indices) and not self.continuous_families:
            raise ValueError(
                "LinkedDriversNode requires at least one continuous driver family when "
                "'confounded_proxy' or 'consequence' roles are present."
            )
        if self.indirect_indices and not self.continuous_families:
            raise ValueError(
                "LinkedDriversNode requires at least one continuous driver family when "
                "'indirect_cause' is present."
            )

        if channel_families is not None:
            cf = tuple(channel_families)
            if len(cf) != num_cov:
                raise ValueError(
                    f"channel_families length {len(cf)} must match len(roles)={num_cov}."
                )
            unknown_cf = [name for name in cf if name not in fam_tuple]
            if unknown_cf:
                raise ValueError(f"channel_families entries {unknown_cf} must be in families={fam_tuple}.")
            for idx in (*self.proxy_indices, *self.consequence_indices):
                if cf[idx] in BINARY_DRIVER_FAMILIES:
                    raise ValueError(
                        f"Role '{resolved_roles[idx]}' at channel {idx} must use a continuous "
                        f"driver family, got binary family '{cf[idx]}'."
                    )
            self.channel_families: tuple[str, ...] | None = cf
        else:
            self.channel_families = None

        probs = sample_normalized_probs(weights, len(fam_tuple), name="LinkedDriversNode")
        self.register_buffer("family_probs", probs)

        if not (0.0 <= float(known_future_prob) <= 1.0):
            raise ValueError(f"known_future_prob must lie in [0, 1], got {known_future_prob}.")
        self.known_future_prob = float(known_future_prob)
        if known_future_override is not None:
            kf = tuple(bool(v) for v in known_future_override)
            if len(kf) != num_cov:
                raise ValueError(
                    f"known_future_override length {len(kf)} must match len(roles)={num_cov}."
                )
            for idx in self.consequence_indices:
                if kf[idx]:
                    raise ValueError(
                        f"Consequence covariate channel {idx} MUST NOT have known_future_mask=True."
                    )
            self.known_future_override: tuple[bool, ...] | None = kf
        else:
            self.known_future_override = None

        needs_periods = any(f in ("calendar", "schedule") for f in fam_tuple) or (
            calendar_periods is not None
        )
        self.calendar_periods: tuple[int, ...] | None = (
            _resolve_calendar_periods(seq_len=seq_len, calendar_periods=calendar_periods)
            if needs_periods
            else None
        )
        self.rare_count_range, self.rare_width_range, self.rare_post_prob = _validate_rare_params(
            rare_count_range=rare_count_range,
            rare_width_range=rare_width_range,
            rare_post_prob=rare_post_prob,
        )
        low_o, high_o = validate_range(origin_frac_range, name="origin_frac_range")
        if not (0.0 <= low_o <= high_o <= 1.0):
            raise ValueError(f"origin_frac_range must lie in [0, 1], got {origin_frac_range!r}.")
        self.origin_frac_range = (low_o, high_o)
        self.sample_origin = bool(sample_origin)

        phi_lo, phi_hi = validate_range(confounder_phi_range, name="confounder_phi_range", positive=True)
        if phi_hi >= 0.995:
            raise ValueError(f"confounder_phi_range high must be < 0.995, got {phi_hi}.")
        self.confounder_phi_range = (phi_lo, phi_hi)
        if not (0.0 < float(proxy_confound_weight) < 1.0):
            raise ValueError(
                f"proxy_confound_weight must lie in (0, 1), got {proxy_confound_weight}."
            )
        self.proxy_confound_weight = float(proxy_confound_weight)

        for name, pair, min_low in (
            ("proxy_lag_range", proxy_lag_range, 0),
            ("indirect_lag_range", indirect_lag_range, 1),
            ("consequence_lag_range", consequence_lag_range, 1),
        ):
            if len(pair) != 2 or pair[0] < min_low or pair[1] < pair[0]:
                raise ValueError(f"{name} must satisfy {min_low} <= low <= high, got {pair!r}.")
        self.proxy_lag_range = (int(proxy_lag_range[0]), int(proxy_lag_range[1]))
        self.indirect_lag_range = (int(indirect_lag_range[0]), int(indirect_lag_range[1]))
        self.consequence_lag_range = (int(consequence_lag_range[0]), int(consequence_lag_range[1]))
        self.indirect_weight_range = validate_range(
            indirect_weight_range, name="indirect_weight_range", positive=True
        )
        self.consequence_weight_range = validate_range(
            consequence_weight_range, name="consequence_weight_range", positive=True
        )
        self.emit_role_label = bool(emit_role_label)
        self.target_key = target_key
        self.target_contract_key = target_contract_key
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.link_state_key = link_state_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Sample matched drivers across all configured causal roles."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        origin = _resolve_shared_origin(
            state,
            batch_size=batch_size,
            seq_len=self.seq_len,
            history_len=self.history_len,
            origin_frac_range=self.origin_frac_range,
            sample_origin=self.sample_origin,
            target_contract_key=self.target_contract_key,
            rng=rng,
            device=device,
        )  # [B]

        # Build indirect_cause -> intermediate genuine_driver mapping deterministically.
        indirect_edges: list[tuple[int, int]] = []
        intermediate_set: set[int] = set()
        for k, src_idx in enumerate(self.indirect_indices):
            dst_idx = self.genuine_indices[k % len(self.genuine_indices)]
            indirect_edges.append((src_idx, dst_idx))
            intermediate_set.add(dst_idx)

        # Build matched decoy -> genuine_driver pairs so family & sparsity match identically.
        matched_decoy_pairs: dict[int, int] = {}
        if self.genuine_indices:
            for k, dec_idx in enumerate(self.decoy_indices):
                matched_decoy_pairs[dec_idx] = self.genuine_indices[k % len(self.genuine_indices)]

        fam_probs = self.family_probs.to(device=device, dtype=torch.float32)  # [F]
        cont_indices = [self.families.index(f) for f in self.continuous_families]
        cont_probs = fam_probs[cont_indices]
        cont_probs = cont_probs / cont_probs.sum().clamp(min=1e-12)
        cont_table = torch.tensor(cont_indices, device=device, dtype=torch.int64)

        ids = torch.empty((batch_size, self.num_covariates), device=device, dtype=torch.int64)  # [B, C_cov]
        if self.channel_families is not None:
            for c_idx, fam_name in enumerate(self.channel_families):
                if c_idx in intermediate_set and fam_name in BINARY_DRIVER_FAMILIES:
                    raise ValueError(
                        f"Intermediate genuine_driver channel {c_idx} driven by 'indirect_cause' "
                        f"must use a continuous family, got '{fam_name}'."
                    )
                ids[:, c_idx] = self.families.index(fam_name)
        else:
            for c_idx, role in enumerate(self.roles):
                if role == "independent_decoy" and c_idx in matched_decoy_pairs:
                    continue  # copy from paired genuine_driver below
                if role in ("confounded_proxy", "consequence") or c_idx in intermediate_set:
                    drawn = torch.multinomial(
                        cont_probs, num_samples=batch_size, replacement=True, generator=rng
                    )
                    ids[:, c_idx] = cont_table[drawn]
                else:
                    ids[:, c_idx] = torch.multinomial(
                        fam_probs, num_samples=batch_size, replacement=True, generator=rng
                    )
            for dec_idx, gen_idx in matched_decoy_pairs.items():
                ids[:, dec_idx] = ids[:, gen_idx]

        # Generate independent raw driver trajectories from matched family IDs.
        raw_drivers, is_binary, exact_mask, cal_periods = _generate_drivers_by_family_ids(
            ids,
            families=self.families,
            total_len=self.total_len,
            origin=origin,
            calendar_periods=self.calendar_periods,
            rare_count_range=self.rare_count_range,
            rare_width_range=self.rare_width_range,
            rare_post_prob=self.rare_post_prob,
            rng=rng,
            device=device,
        )

        # Availability mask: matched between genuine_driver & paired decoy; HARD BAN on consequence.
        if self.known_future_override is not None:
            known_future = torch.tensor(
                self.known_future_override, device=device, dtype=torch.bool
            )[None, :].expand(batch_size, self.num_covariates).clone()  # [B, C_cov]
        else:
            known_future = (
                torch.rand((batch_size, self.num_covariates), generator=rng, device=device)
                < self.known_future_prob
            )  # [B, C_cov]
            # Calendar harmonics default to known_future=True for realistic anticipation support.
            if "calendar" in self.families:
                cal_idx = self.families.index("calendar")
                known_future = known_future | (ids == cal_idx)
            for dec_idx, gen_idx in matched_decoy_pairs.items():
                known_future[:, dec_idx] = known_future[:, gen_idx]
        for conseq_idx in self.consequence_indices:
            known_future[:, conseq_idx] = False

        # Hard invariant check before constructing contract.
        if self.consequence_indices:
            assert not bool(known_future[:, list(self.consequence_indices)].any().item())

        drivers = raw_drivers.clone()  # [B, C_cov, H + L]

        # 1. Sample latent common confounder u_t for confounded_proxy <-> target association.
        confounder_u: torch.Tensor | None = None
        proxy_target_weights: torch.Tensor | None = None
        if self.proxy_indices:
            phi = sample_uniform_range(
                self.confounder_phi_range, (batch_size, 1, 1), rng=rng, device=device
            )
            gain = torch.sqrt((1.0 - phi * phi).clamp(min=1e-4))
            innov = torch.randn((batch_size, 1, self.total_len), generator=rng, device=device)
            confounder_u = blelloch_affine_scan(
                phi.expand(batch_size, 1, self.total_len),
                gain * innov,
            )  # [B, 1, H + L]
            proxy_lags = torch.randint(
                self.proxy_lag_range[0],
                self.proxy_lag_range[1] + 1,
                (batch_size, len(self.proxy_indices)),
                generator=rng,
                device=device,
                dtype=torch.int64,
            )  # [B, n_proxy]
            proxy_signs = torch.where(
                torch.rand((batch_size, len(self.proxy_indices)), generator=rng, device=device) < 0.5,
                -torch.ones((1,), device=device),
                torch.ones((1,), device=device),
            )
            u_rep = confounder_u.expand(batch_size, len(self.proxy_indices), self.total_len)
            u_shifted = _causal_shift_1d_batch(u_rep, proxy_lags, self.proxy_lag_range[1])
            self_w = math.sqrt(1.0 - self.proxy_confound_weight * self.proxy_confound_weight)
            for k, p_idx in enumerate(self.proxy_indices):
                drivers[:, p_idx, :] = (
                    self_w * raw_drivers[:, p_idx, :]
                    + self.proxy_confound_weight * proxy_signs[:, k : k + 1] * u_shifted[:, k, :]
                )
            # Target loadings sampled unconditionally here when target count is known.
            if self.target_key in state.data:
                num_tgt = int(state.data[self.target_key].shape[1])
                proxy_target_weights = (
                    torch.randn((batch_size, num_tgt), generator=rng, device=device) * 0.6
                )  # [B, C_tgt]
                # Ensure non-negligible confounding sign magnitude.
                sign_pt = torch.where(proxy_target_weights >= 0.0, 1.0, -1.0)
                proxy_target_weights = sign_pt * proxy_target_weights.abs().clamp(min=0.35, max=1.0)

        # 2. Sample indirect_cause -> intermediate genuine_driver structural links.
        indirect_specs: list[dict[str, Any]] = []
        intermediate_base: dict[int, torch.Tensor] = {
            dst: raw_drivers[:, dst, :].clone() for dst in sorted(intermediate_set)
        }
        if indirect_edges:
            ind_lags = torch.randint(
                self.indirect_lag_range[0],
                self.indirect_lag_range[1] + 1,
                (batch_size, len(indirect_edges)),
                generator=rng,
                device=device,
                dtype=torch.int64,
            )  # [B, n_ind]
            ind_mag = sample_uniform_range(
                self.indirect_weight_range,
                (batch_size, len(indirect_edges)),
                rng=rng,
                device=device,
            )
            ind_sign = torch.where(
                torch.rand((batch_size, len(indirect_edges)), generator=rng, device=device) < 0.5,
                -torch.ones((1,), device=device),
                torch.ones((1,), device=device),
            )
            ind_w = ind_sign * ind_mag  # [B, n_ind]
            for k, (src_idx, dst_idx) in enumerate(indirect_edges):
                src_lag = ind_lags[:, k : k + 1]  # [B, 1]
                shifted_src = _causal_shift_1d_batch(
                    drivers[:, src_idx : src_idx + 1, :], src_lag, self.indirect_lag_range[1]
                ).squeeze(1)  # [B, H + L]
                drivers[:, dst_idx, :] = drivers[:, dst_idx, :] + ind_w[:, k : k + 1] * shifted_src
                is_binary[:, dst_idx] = False
                indirect_specs.append(
                    {"src": src_idx, "dst": dst_idx, "lags": ind_lags[:, k], "weights": ind_w[:, k]}
                )

        # 3. Sample consequence structural parameters (and initial values if targets exist).
        conseq_base: torch.Tensor | None = None
        conseq_lags: torch.Tensor | None = None
        conseq_weights: torch.Tensor | None = None
        if self.consequence_indices:
            n_conseq = len(self.consequence_indices)
            conseq_base = raw_drivers[:, list(self.consequence_indices), :].clone()  # [B, n_c, T]
            if self.target_key in state.data:
                tgt_tensor = state.data[self.target_key]  # [B, C_tgt, T]
                num_tgt = int(tgt_tensor.shape[1])
                conseq_lags = torch.randint(
                    self.consequence_lag_range[0],
                    self.consequence_lag_range[1] + 1,
                    (batch_size, n_conseq, num_tgt),
                    generator=rng,
                    device=device,
                    dtype=torch.int64,
                )  # [B, n_c, C_tgt]
                conseq_mag = sample_uniform_range(
                    self.consequence_weight_range,
                    (batch_size, n_conseq, num_tgt),
                    rng=rng,
                    device=device,
                )
                conseq_sign = torch.where(
                    torch.rand((batch_size, n_conseq, num_tgt), generator=rng, device=device) < 0.5,
                    -torch.ones((1,), device=device),
                    torch.ones((1,), device=device),
                )
                conseq_weights = (conseq_sign * conseq_mag) / math.sqrt(float(num_tgt))  # [B, n_c, C_tgt]
                shifted_tgt = _shift_causal_per_pair(
                    tgt_tensor, conseq_lags, self.consequence_lag_range[1]
                )  # [B, n_c, C_tgt, T]
                conseq_resp = (conseq_weights[:, :, :, None] * shifted_tgt).sum(dim=2)  # [B, n_c, T]
                drivers[:, list(self.consequence_indices), :] = conseq_base + conseq_resp

        # Record calendar channels that are uncoupled decoys by role.
        uncoupled_calendar: list[int] = []
        if "calendar" in self.families:
            cal_idx = self.families.index("calendar")
            for c_idx in self.decoy_indices:
                if bool((ids[:, c_idx] == cal_idx).any().item()):
                    uncoupled_calendar.append(c_idx)

        role_ids = torch.tensor(
            [COVARIATE_ROLE_TO_ID[role] for role in self.roles],
            device=device,
            dtype=torch.int64,
        )[None, :].expand(batch_size, self.num_covariates).contiguous()  # [B, C_cov]

        channel_mask = torch.ones((batch_size, self.num_covariates), dtype=torch.bool, device=device)
        target_mask = torch.zeros((batch_size, self.num_covariates), dtype=torch.bool, device=device)
        obs_mask = torch.ones(
            (batch_size, self.num_covariates, self.total_len), dtype=torch.bool, device=device
        )
        future_cutoff = torch.where(
            known_future,
            torch.full((batch_size, self.num_covariates), self.total_len, dtype=torch.int64, device=device),
            origin[:, None].expand(batch_size, self.num_covariates),
        )  # [B, C_cov]
        cov_contract = ChannelContract._construct_unchecked(
            channel_mask=channel_mask,
            target_mask=target_mask,
            known_future_mask=known_future,
            is_binary=is_binary,
            obs_mask=obs_mask,
            origin=origin,
            future_cutoff=future_cutoff,
        )

        state.data[self.out_key] = drivers
        state.data[self.contract_out_key] = cov_contract
        state.data[self.link_state_key] = {
            "roles": list(self.roles),
            "role_ids": role_ids,
            "driver_family_ids": ids,
            "driver_family_names": list(self.families),
            "exact_mask": exact_mask,
            "calendar_periods": cal_periods,
            "genuine_indices": list(self.genuine_indices),
            "proxy_indices": list(self.proxy_indices),
            "consequence_indices": list(self.consequence_indices),
            "indirect_indices": list(self.indirect_indices),
            "decoy_indices": list(self.decoy_indices),
            "matched_decoy_pairs": dict(matched_decoy_pairs),
            "confounder_u": confounder_u,
            "proxy_target_weights": proxy_target_weights,
            "indirect_specs": indirect_specs,
            "indirect_max_lag": self.indirect_lag_range[1],
            "intermediate_base": intermediate_base,
            "consequence_base": conseq_base,
            "consequence_lags": conseq_lags,
            "consequence_weights": conseq_weights,
            "consequence_max_lag": self.consequence_lag_range[1],
        }
        state.meta["covariate_roles"] = {
            "role_names": list(self.roles),
            "role_vocab": list(SUPPORTED_COVARIATE_ROLES),
            "role_ids": role_ids,
            "driver_family_names": list(self.families),
            "driver_family_ids": ids,
            "matched_decoy_pairs": dict(matched_decoy_pairs),
            "indirect_edges": [
                {"src": s["src"], "dst": s["dst"], "lags": s["lags"]}
                for s in indirect_specs
            ],
            "consequence_lags": conseq_lags,
            "calendar_periods": cal_periods,
            "uncoupled_calendar_channels": uncoupled_calendar,
            "rare_count_range": list(self.rare_count_range),
            "rare_width_range": list(self.rare_width_range),
            "rare_post_prob": self.rare_post_prob,
        }
        if self.emit_role_label:
            state.y["covariate_roles"] = role_ids
        return state
