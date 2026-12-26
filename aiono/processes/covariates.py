"""Covariate drivers, hidden causal role linking, effects, and forecast noise.

Design notes:
    Clean-room PyTorch implementations inspired by Apache-2.0 references:
    - ``Nixtla/synforecast/groups/`` (``8e13c9b7``) for matched causal/decoy
      driver roles (``genuine_driver``, ``confounded_proxy``, ``consequence``,
      ``indirect_cause``, ``independent_decoy``).
    - ``Abel-ai-lab/Simons/calendar.py`` (``6e90b7ed``) for recoverable Fourier
      calendar harmonics enforcing ``period <= L / 2``.

Firewall invariant:
    Hidden causal roles, DAG edges, lags/leads, latent confounders, analytical
    driver scales, and true pre-noise covariate trajectories live strictly in
    ``state.meta`` / ``state.data`` / ``state.y`` and NEVER appear in
    ``ChannelContract`` or ``ModelInput``. ``consequence`` channels NEVER
    receive ``known_future_mask=True``.

Lean: ``lean/Aiono/Causal/{Interventions,Planner}.lean``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from ..core.pipeline import SynthPipeline

from ..core.rng import rng_derive_seed
from ..core.types import (
    ChannelContract,
    InterventionSet,
    InterventionSpec,
    UPSTREAM_TARGET_COUPLING_KEYS,
    apply_channel_intervention,
    sanitize_category_codes,
)
from ..core.utils import utils_invalidate_oracle_meta
from ._scan import _fp32_no_autocast, blelloch_affine_scan
from ._tier1_common import (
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
    _collect_required_history_len,
    _derive_host_seed_from_rng,
    _has_disqualifying_role_meta,
    _normalize_host_probs,
    _propagate_signal_lineage,
    _record_required_history_len,
    _stable_name_salt,
)

DEFAULT_DRIVER_FAMILIES: tuple[str, ...] = (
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
SUPPORTED_DRIVER_FAMILIES: tuple[str, ...] = (*DEFAULT_DRIVER_FAMILIES, "categorical")
BINARY_DRIVER_FAMILIES: tuple[str, ...] = ("promo", "schedule", "rare_precedent")
CATEGORICAL_DRIVER_FAMILIES: tuple[str, ...] = ("categorical",)
CONTINUOUS_DRIVER_FAMILIES: tuple[str, ...] = (
    "step",
    "gauss",
    "piecewise",
    "price",
    "setpoint",
    "calendar",
)
EXACT_FORECAST_FAMILIES: tuple[str, ...] = ("schedule", "price", "setpoint", "calendar")
_DRIVER_ANALYTICAL_SCALES: dict[str, float] = {
    "step": 1.0,
    "gauss": 1.0,
    "piecewise": 1.0,
    "promo": 1.0,
    "price": 0.25,
    "schedule": 1.0,
    "setpoint": 1.0,
    "rare_precedent": 1.0,
    "calendar": 1.0,
    "categorical": 1.0,
}
_DEFAULT_CAT_NUM_CLASSES_RANGE: tuple[int, int] = (3, 12)
_DEFAULT_CAT_UNSEEN_PROB: float = 0.25
_DEFAULT_CAT_STAY_PROB_RANGE: tuple[float, float] = (0.75, 0.96)

from .calendar import ALL_COVARIATE_ROLES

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
COUPLED_COVARIATE_ROLE: str = "coupled_covariate"
COUPLED_COVARIATE_ROLE_ID: int = 6
EXTENDED_COVARIATE_ROLES: tuple[str, ...] = ALL_COVARIATE_ROLES + (COUPLED_COVARIATE_ROLE,)
_ADDITIVE_EFFECT_MODES: frozenset[str] = frozenset(
    {"additive_shift", "rebound", "pairwise_gate"}
)
SUPPORTED_EFFECT_MODES: tuple[str, ...] = (
    "additive_shift",
    "multiplicative_closure",
    "capacity_clip",
    "rebound",
    "pairwise_gate",
)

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
    total_len = history_len + seq_len
    existing_contract: ChannelContract | None = None
    if target_contract_key is not None and target_contract_key in state.data:
        raw = state.data[target_contract_key]
        if not isinstance(raw, ChannelContract):
            raise TypeError(
                f"Expected '{target_contract_key}' to be a ChannelContract, "
                f"got {type(raw).__name__}."
            )
        existing_contract = raw

    # Reuse authoritative origin if already sampled in this process state.
    if "_shared_origin" in state.data:
        shared = state.data["_shared_origin"]
        if isinstance(shared, torch.Tensor) and shared.shape == (batch_size,):
            if existing_contract is not None and target_contract_key is not None:
                if not torch.equal(existing_contract.origin, shared):
                    state.data[target_contract_key] = existing_contract.replace(
                        origin=shared,
                        future_cutoff=torch.minimum(existing_contract.future_cutoff, shared[:, None]),
                    )
            return shared

    # Preserve an explicitly assigned non-placeholder upstream origin (default_univariate sets origin=T).
    if existing_contract is not None:
        is_placeholder = (
            state.meta.get("origin_sampled") is not True
            and bool((existing_contract.origin == total_len).all().item())
        )
        if state.meta.get("origin_sampled") is True or not sample_origin or not is_placeholder:
            state.data["_shared_origin"] = existing_contract.origin
            state.meta["origin_sampled"] = True
            return existing_contract.origin

    if not sample_origin:
        low_f, high_f = origin_frac_range
        frac = 0.5 * (low_f + high_f)
        origin_val = history_len + int(round(frac * float(seq_len)))
        origin = torch.full(
            (batch_size,),
            max(history_len, min(total_len, origin_val)),
            dtype=torch.int64,
            device=device,
        )  # [B]
    else:
        low_f, high_f = origin_frac_range
        frac = sample_uniform_range((low_f, high_f), (batch_size,), rng=rng, device=device)  # [B]
        origin = history_len + torch.round(frac * float(seq_len)).to(dtype=torch.int64)  # [B]
        origin = origin.clamp(min=history_len, max=total_len)

    state.data["_shared_origin"] = origin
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
    period_table_buf: torch.Tensor | None = None,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    period_table = (
        period_table_buf.to(device=device, dtype=torch.int64)
        if period_table_buf is not None
        else torch.tensor(periods, device=device, dtype=torch.int64)
    )  # [P]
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
    levels_vocab_buf: torch.Tensor | None = None,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    levels_vocab = (
        levels_vocab_buf.to(device=device, dtype=torch.float32)
        if levels_vocab_buf is not None
        else torch.tensor([-1.5, -0.75, 0.0, 0.75, 1.5], device=device, dtype=torch.float32)
    )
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
    history_len: int,
    count_range: tuple[int, int],
    width_range: tuple[int, int],
    post_prob: float,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Emit sparse binary ``{0, 1}`` flags with matched prevalence inside the visible window."""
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
    # Place historical precedents inside visible [history_len, origin) when space permits.
    hist_lo = torch.where(
        (origin_exp - history_len) >= widths_h,
        torch.full_like(widths_h, history_len),
        torch.zeros_like(widths_h),
    )  # [B, C, K]
    avail_span = (origin_exp - hist_lo - widths_h).clamp(min=0)  # [B, C, K]
    starts_h = hist_lo + torch.floor(
        torch.rand((batch_size, channels, max_hist), generator=rng, device=device)
        * (avail_span.to(torch.float32) + 1.0)
    ).to(dtype=torch.int64)  # [B, C, K]
    starts_h = torch.minimum(starts_h, (origin_exp - widths_h).clamp(min=0))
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
    period_table_buf: torch.Tensor | None = None,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Emit recoverable unit-RMS Fourier calendar harmonics (``period <= L / 2``)."""
    period_table = (
        period_table_buf.to(device=device, dtype=torch.int64)
        if period_table_buf is not None
        else torch.tensor(periods, device=device, dtype=torch.int64)
    )  # [P]
    p_idx = torch.randint(
        0, len(periods), (batch_size, channels), generator=rng, device=device
    )  # [B, C]
    chosen_p = period_table[p_idx]  # [B, C] int64
    coeff_sin = torch.randn((batch_size, channels), generator=rng, device=device)
    coeff_cos = torch.randn((batch_size, channels), generator=rng, device=device)
    # Analytical RMS normalization: E[(a sin + b cos)^2] = 0.5 * (a^2 + b^2).
    norm = torch.sqrt(0.5 * (coeff_sin.square() + coeff_cos.square())).clamp(min=1e-6)
    coeff_sin = coeff_sin / norm
    coeff_cos = coeff_cos / norm
    # At Nyquist period=2, sin(pi*t) == 0 identically; emit exact unit-amplitude cosine.
    is_nyquist = chosen_p == 2
    nyq_sign = torch.where(coeff_cos >= 0.0, torch.ones_like(coeff_cos), -torch.ones_like(coeff_cos))
    coeff_sin = torch.where(is_nyquist, torch.zeros_like(coeff_sin), coeff_sin)
    coeff_cos = torch.where(is_nyquist, nyq_sign, coeff_cos)

    # Exact integer modulo + fp64 phase division prevents fp32 phase collapse at large t.
    t_int = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, T]
    phase_int = torch.remainder(t_int, chosen_p[:, :, None])  # [B, C, T] int64
    angle = (
        (2.0 * math.pi)
        * phase_int.to(dtype=torch.float64)
        / chosen_p.to(dtype=torch.float64)[:, :, None]
    ).to(dtype=torch.float32)  # [B, C, T]
    signal = coeff_sin[:, :, None] * torch.sin(angle) + coeff_cos[:, :, None] * torch.cos(angle)
    return signal, chosen_p


def _validate_cat_params(
    *,
    cat_num_classes_range: tuple[int, int],
    cat_unseen_prob: float,
    cat_stay_prob_range: tuple[float, float],
) -> tuple[tuple[int, int], float, tuple[float, float]]:
    if (
        len(cat_num_classes_range) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) for v in cat_num_classes_range)
        or cat_num_classes_range[0] < 3
        or cat_num_classes_range[1] < cat_num_classes_range[0]
    ):
        raise ValueError(
            "cat_num_classes_range must satisfy 3 <= low <= high with int bounds, "
            f"got {cat_num_classes_range!r}."
        )
    unseen_p = float(cat_unseen_prob)
    if not math.isfinite(unseen_p) or not (0.0 <= unseen_p <= 1.0):
        raise ValueError(f"cat_unseen_prob must lie in [0, 1], got {cat_unseen_prob!r}.")
    stay_lo, stay_hi = validate_range(cat_stay_prob_range, name="cat_stay_prob_range", positive=True)
    if stay_hi >= 1.0:
        raise ValueError(f"cat_stay_prob_range high must be < 1.0, got {stay_hi}.")
    return (int(cat_num_classes_range[0]), int(cat_num_classes_range[1])), unseen_p, (stay_lo, stay_hi)


def _gen_categorical_driver(
    batch_size: int,
    channels: int,
    total_len: int,
    *,
    origin: torch.Tensor,
    num_classes_range: tuple[int, int],
    unseen_prob: float,
    stay_prob_range: tuple[float, float],
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Emit nominal discrete integer category codes ``0..K-1`` (plus optional post-origin unseen ``K``).

    Generates persistent regime runs (75%) or repeating nominal schedules (25%)
    with zero ordinal semantics; unseen category code ``K`` appears strictly at
    ``t >= origin`` and handles ``origin == total_len`` without empty-range crashes.
    """
    k_lo, k_hi = num_classes_range
    k_classes = torch.randint(
        k_lo, k_hi + 1, (batch_size, channels), generator=rng, device=device, dtype=torch.int64
    )  # [B, C]
    stay_p = sample_uniform_range(stay_prob_range, (batch_size, channels), rng=rng, device=device)  # [B, C]
    switches = torch.rand((batch_size, channels, total_len), generator=rng, device=device) > stay_p[:, :, None]
    switches[:, :, 0] = False
    seg_ids = torch.cumsum(switches.to(dtype=torch.int64), dim=-1)  # [B, C, T]
    run_draws = torch.rand((batch_size, channels, total_len), generator=rng, device=device)  # [B, C, T]
    run_codes = torch.floor(run_draws * k_classes[:, :, None].to(dtype=torch.float32)).to(dtype=torch.int64)
    run_codes = torch.minimum(run_codes, k_classes[:, :, None] - 1)
    markov_vals = torch.gather(run_codes, dim=-1, index=seg_ids)  # [B, C, T]

    # Periodic nominal schedule branch over a randomly permuted cycle of 0..K-1.
    max_period = max(2, min(total_len, 16))
    sched_period = torch.randint(
        2, max_period + 1, (batch_size, channels), generator=rng, device=device, dtype=torch.int64
    )  # [B, C]
    sched_phase = torch.floor(
        torch.rand((batch_size, channels), generator=rng, device=device)
        * sched_period.to(dtype=torch.float32)
    ).to(dtype=torch.int64)  # [B, C]
    time_idx = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, T]
    cyc_idx = torch.remainder(time_idx + sched_phase[:, :, None], sched_period[:, :, None])  # [B, C, T]
    cyc_draws = torch.rand((batch_size, channels, max_period), generator=rng, device=device)
    cyc_codes = torch.floor(cyc_draws * k_classes[:, :, None].to(dtype=torch.float32)).to(dtype=torch.int64)
    cyc_codes = torch.minimum(cyc_codes, k_classes[:, :, None] - 1)
    sched_vals = torch.gather(cyc_codes, dim=-1, index=cyc_idx)  # [B, C, T]

    use_sched = torch.rand((batch_size, channels), generator=rng, device=device) < 0.25  # [B, C]
    vals = torch.where(use_sched[:, :, None], sched_vals, markov_vals)  # [B, C, T]

    if unseen_prob > 0.0:
        max_w = max(1, min(6, total_len))
        width_u = torch.randint(
            1, max_w + 1, (batch_size, channels), generator=rng, device=device, dtype=torch.int64
        )  # [B, C]
        rem_f = (total_len - origin[:, None] - width_u).clamp(min=0)  # [B, C]
        offset_u = torch.floor(
            torch.rand((batch_size, channels), generator=rng, device=device)
            * (rem_f.to(dtype=torch.float32) + 1.0)
        ).to(dtype=torch.int64)
        offset_u = torch.minimum(offset_u, rem_f)
        start_u = origin[:, None] + offset_u  # [B, C]
        fire_u = (
            (torch.rand((batch_size, channels), generator=rng, device=device) < unseen_prob)
            & ((total_len - origin[:, None]) >= width_u)
        )  # [B, C]
        post_u = (
            fire_u[:, :, None]
            & (time_idx >= start_u[:, :, None])
            & (time_idx < (start_u + width_u)[:, :, None])
        )  # [B, C, T]
        vals = torch.where(post_u, k_classes[:, :, None], vals)

    return vals.to(dtype=torch.float32)  # [B, C, T]


def _sample_single_driver_family(
    fam_name: str,
    batch_size: int,
    channels: int,
    total_len: int,
    *,
    history_len: int,
    origin: torch.Tensor,
    calendar_periods: tuple[int, ...] | None,
    period_table_buf: torch.Tensor | None,
    setpoint_levels_buf: torch.Tensor | None,
    rare_count_range: tuple[int, int],
    rare_width_range: tuple[int, int],
    rare_post_prob: float,
    cat_num_classes_range: tuple[int, int] = _DEFAULT_CAT_NUM_CLASSES_RANGE,
    cat_unseen_prob: float = _DEFAULT_CAT_UNSEEN_PROB,
    cat_stay_prob_range: tuple[float, float] = _DEFAULT_CAT_STAY_PROB_RANGE,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if fam_name == "step":
        return (
            _gen_step_driver(
                batch_size, channels, total_len, num_steps_range=(1, 4), rng=rng, device=device
            ),
            None,
        )
    if fam_name == "gauss":
        return (
            _gen_gauss_driver(
                batch_size, channels, total_len, num_events=3, rng=rng, device=device
            ),
            None,
        )
    if fam_name == "piecewise":
        return (
            _gen_piecewise_driver(
                batch_size, channels, total_len, num_segments=4, rng=rng, device=device
            ),
            None,
        )
    if fam_name == "promo":
        return (
            _gen_promo_driver(
                batch_size, channels, total_len, num_pulses=3, max_width=8, rng=rng, device=device
            ),
            None,
        )
    if fam_name == "price":
        return (
            _gen_price_driver(
                batch_size,
                channels,
                total_len,
                num_steps_range=(1, 4),
                price_range=(0.6, 1.4),
                rng=rng,
                device=device,
            ),
            None,
        )
    if fam_name == "schedule":
        assert calendar_periods is not None
        return (
            _gen_schedule_driver(
                batch_size,
                channels,
                total_len,
                periods=calendar_periods,
                period_table_buf=period_table_buf,
                rng=rng,
                device=device,
            ),
            None,
        )
    if fam_name == "setpoint":
        return (
            _gen_setpoint_driver(
                batch_size,
                channels,
                total_len,
                num_steps_range=(1, 3),
                levels_vocab_buf=setpoint_levels_buf,
                rng=rng,
                device=device,
            ),
            None,
        )
    if fam_name == "rare_precedent":
        return (
            _gen_rare_precedent_driver(
                batch_size,
                channels,
                total_len,
                origin=origin,
                history_len=history_len,
                count_range=rare_count_range,
                width_range=rare_width_range,
                post_prob=rare_post_prob,
                rng=rng,
                device=device,
            ),
            None,
        )
    if fam_name == "categorical":
        return (
            _gen_categorical_driver(
                batch_size,
                channels,
                total_len,
                origin=origin,
                num_classes_range=cat_num_classes_range,
                unseen_prob=cat_unseen_prob,
                stay_prob_range=cat_stay_prob_range,
                rng=rng,
                device=device,
            ),
            None,
        )
    assert calendar_periods is not None
    return _gen_calendar_driver(
        batch_size,
        channels,
        total_len,
        periods=calendar_periods,
        period_table_buf=period_table_buf,
        rng=rng,
        device=device,
    )


def _generate_drivers_by_family_ids(
    family_ids: torch.Tensor,
    *,
    families: tuple[str, ...],
    total_len: int,
    history_len: int,
    origin: torch.Tensor,
    calendar_periods: tuple[int, ...] | None,
    period_table_buf: torch.Tensor | None = None,
    setpoint_levels_buf: torch.Tensor | None = None,
    rare_count_range: tuple[int, int],
    rare_width_range: tuple[int, int],
    rare_post_prob: float,
    cat_num_classes_range: tuple[int, int] = _DEFAULT_CAT_NUM_CLASSES_RANGE,
    cat_unseen_prob: float = _DEFAULT_CAT_UNSEEN_PROB,
    cat_stay_prob_range: tuple[float, float] = _DEFAULT_CAT_STAY_PROB_RANGE,
    pack_families: bool = False,
    host_family_ids_cpu: torch.Tensor | None = None,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized or packed generation of driver families selected by ``family_ids [B, C]``.

    Returns:
        ``(drivers [B, C, T], is_binary [B, C], is_categorical [B, C], exact_mask [B, C], cal_periods [B, C], scales [B, C])``.
    """
    batch_size, channels = family_ids.shape
    num_families = len(families)

    if pack_families and channels > 1 and num_families > 1:
        total_slots = batch_size * channels
        if host_family_ids_cpu is not None:
            flat_cpu_list = host_family_ids_cpu.reshape(-1).tolist()
            slots_by_fam: list[list[int]] = [[] for _ in range(num_families)]
            for flat_pos, fid in enumerate(flat_cpu_list):
                slots_by_fam[fid].append(flat_pos)
            slot_indices_by_fam: list[torch.Tensor | None] = [
                (
                    torch.tensor(slots, device=device, dtype=torch.int64)
                    if slots
                    else None
                )
                for slots in slots_by_fam
            ]
        else:
            # At most one batched bincount sync + argsort (never per-family nonzero).
            flat_ids = family_ids.reshape(-1)  # [B * C]
            counts_list = torch.bincount(flat_ids, minlength=num_families).tolist()
            order = torch.argsort(flat_ids, stable=True)  # [B * C]
            slot_indices_by_fam = []
            offset = 0
            for count in counts_list:
                cnt = int(count)
                slot_indices_by_fam.append(order[offset : offset + cnt] if cnt > 0 else None)
                offset += cnt

        out_flat = torch.zeros((total_slots, total_len), device=device, dtype=torch.float32)
        is_binary_flat = torch.zeros((total_slots,), device=device, dtype=torch.bool)
        is_cat_flat = torch.zeros((total_slots,), device=device, dtype=torch.bool)
        exact_mask_flat = torch.zeros((total_slots,), device=device, dtype=torch.bool)
        cal_periods_flat = torch.zeros((total_slots,), device=device, dtype=torch.int64)
        scales_flat = torch.ones((total_slots,), device=device, dtype=torch.float32)

        for fam_idx, fam_name in enumerate(families):
            f_idx = slot_indices_by_fam[fam_idx]
            if f_idx is None:
                continue
            m_count = int(f_idx.shape[0])
            origin_slots = (
                origin.index_select(0, torch.div(f_idx, channels, rounding_mode="floor"))
                if fam_name in ("rare_precedent", "categorical")
                else origin
            )
            cand, chosen_p = _sample_single_driver_family(
                fam_name,
                m_count,
                1,
                total_len,
                history_len=history_len,
                origin=origin_slots,
                calendar_periods=calendar_periods,
                period_table_buf=period_table_buf,
                setpoint_levels_buf=setpoint_levels_buf,
                rare_count_range=rare_count_range,
                rare_width_range=rare_width_range,
                rare_post_prob=rare_post_prob,
                cat_num_classes_range=cat_num_classes_range,
                cat_unseen_prob=cat_unseen_prob,
                cat_stay_prob_range=cat_stay_prob_range,
                rng=rng,
                device=device,
            )
            out_flat[f_idx] = cand.squeeze(1)
            if chosen_p is not None:
                cal_periods_flat[f_idx] = chosen_p.squeeze(1)
            scales_flat[f_idx] = _DRIVER_ANALYTICAL_SCALES[fam_name]
            if fam_name in BINARY_DRIVER_FAMILIES:
                is_binary_flat[f_idx] = True
            if fam_name in CATEGORICAL_DRIVER_FAMILIES:
                is_cat_flat[f_idx] = True
            if fam_name in EXACT_FORECAST_FAMILIES:
                exact_mask_flat[f_idx] = True

        return (
            out_flat.reshape(batch_size, channels, total_len),
            is_binary_flat.reshape(batch_size, channels),
            is_cat_flat.reshape(batch_size, channels),
            exact_mask_flat.reshape(batch_size, channels),
            cal_periods_flat.reshape(batch_size, channels),
            scales_flat.reshape(batch_size, channels),
        )

    out = torch.zeros((batch_size, channels, total_len), device=device, dtype=torch.float32)  # [B, C, T]
    is_binary = torch.zeros((batch_size, channels), device=device, dtype=torch.bool)  # [B, C]
    is_categorical = torch.zeros((batch_size, channels), device=device, dtype=torch.bool)  # [B, C]
    exact_mask = torch.zeros((batch_size, channels), device=device, dtype=torch.bool)  # [B, C]
    cal_periods_out = torch.zeros((batch_size, channels), device=device, dtype=torch.int64)  # [B, C]
    scales_out = torch.ones((batch_size, channels), device=device, dtype=torch.float32)  # [B, C]

    for fam_idx, fam_name in enumerate(families):
        mask = family_ids == fam_idx  # [B, C]
        cand, chosen_p = _sample_single_driver_family(
            fam_name,
            batch_size,
            channels,
            total_len,
            history_len=history_len,
            origin=origin,
            calendar_periods=calendar_periods,
            period_table_buf=period_table_buf,
            setpoint_levels_buf=setpoint_levels_buf,
            rare_count_range=rare_count_range,
            rare_width_range=rare_width_range,
            rare_post_prob=rare_post_prob,
            cat_num_classes_range=cat_num_classes_range,
            cat_unseen_prob=cat_unseen_prob,
            cat_stay_prob_range=cat_stay_prob_range,
            rng=rng,
            device=device,
        )
        if chosen_p is not None:
            cal_periods_out = torch.where(mask, chosen_p, cal_periods_out)
        out = torch.where(mask[:, :, None], cand, out)
        scales_out = torch.where(
            mask,
            torch.full_like(scales_out, _DRIVER_ANALYTICAL_SCALES[fam_name]),
            scales_out,
        )
        if fam_name in BINARY_DRIVER_FAMILIES:
            is_binary = is_binary | mask
        if fam_name in CATEGORICAL_DRIVER_FAMILIES:
            is_categorical = is_categorical | mask
        if fam_name in EXACT_FORECAST_FAMILIES:
            exact_mask = exact_mask | mask

    return out, is_binary, is_categorical, exact_mask, cal_periods_out, scales_out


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
    padded = F.pad(signal, (max_lag, 0))  # [B, src, T + max_lag]
    t = torch.arange(total_len, device=signal.device, dtype=torch.int64)  # [T]
    idx = (max_lag + t[None, None, None, :] - lags[:, :, :, None]).clamp(0, total_len + max_lag - 1)
    expanded = padded[:, None, :, :].expand(batch_size, lags.shape[1], src_channels, total_len + max_lag)
    return torch.gather(expanded, dim=-1, index=idx)  # [B, dst, src, T]


def _causal_shift_1d_batch(signal: torch.Tensor, lags: torch.Tensor, max_lag: int) -> torch.Tensor:
    """Shift ``signal [B, C, T]`` by per-``(b, c)`` non-negative integer ``lags [B, C]``."""
    _, _, total_len = signal.shape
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


def _intervention_preserves_binary(spec: InterventionSpec) -> bool:
    """Return True only when ``spec`` preserves ``{0, 1}`` support without inspecting future values."""
    if spec.mode == "zero":
        return True
    if spec.mode == "constant":
        return spec.value in (0.0, 1.0)
    if spec.mode == "shift":
        return spec.value == 0.0
    if spec.mode == "scale":
        return spec.value in (0.0, 1.0)
    if spec.mode == "permute_batch":
        # Handled per destination row using donor's is_binary flag.
        return False
    # mode == "replace_tensor": never inspect floating-point replacement values across time/batch.
    rep = spec.replacement
    return rep is not None and rep.dtype == torch.bool


def _update_is_binary_after_intervention(
    is_binary: torch.Tensor,
    spec: InterventionSpec,
    *,
    channel_mask: torch.Tensor,
    batch_perm: torch.Tensor | None,
) -> torch.Tensor:
    """Update ``is_binary [B, C]`` safely without leaking future/cross-row replacement values."""
    ch = spec.target_channel
    ch_valid = channel_mask[:, ch]  # [B]
    if spec.mode == "permute_batch":
        assert batch_perm is not None
        donor_bin = is_binary.index_select(0, batch_perm)[:, ch]  # [B]
        full_window = spec.t_start is None and spec.t_end is None
        next_col = donor_bin if full_window else (is_binary[:, ch] & donor_bin)
        out = is_binary.clone()
        out[:, ch] = torch.where(ch_valid, next_col, is_binary[:, ch])
        return out
    if _intervention_preserves_binary(spec):
        return is_binary
    out = is_binary.clone()
    out[:, ch] = torch.where(ch_valid, torch.zeros_like(is_binary[:, ch]), is_binary[:, ch])
    return out


def _intervention_preserves_categorical(spec: InterventionSpec, *, max_valid_code: int) -> bool:
    """Return True only when ``spec`` preserves valid integer category codes without inspecting tensor values."""
    if spec.mode == "zero":
        return True
    if spec.mode == "constant":
        val = float(spec.value)
        return math.isfinite(val) and val == math.floor(val) and 0.0 <= val <= float(max_valid_code)
    if spec.mode == "shift":
        return spec.value == 0.0
    if spec.mode == "scale":
        return spec.value in (0.0, 1.0)
    # replace_tensor ALWAYS clears is_categorical without inspecting values; permute_batch uses donor flag.
    return False


def _update_is_categorical_after_intervention(
    is_categorical: torch.Tensor,
    spec: InterventionSpec,
    *,
    channel_mask: torch.Tensor,
    batch_perm: torch.Tensor | None,
    max_valid_code: int,
) -> torch.Tensor:
    """Update ``is_categorical [B, C]`` safely without leaking future/cross-row replacement values."""
    ch = spec.target_channel
    ch_valid = channel_mask[:, ch]  # [B]
    if spec.mode == "permute_batch":
        assert batch_perm is not None
        donor_cat = is_categorical.index_select(0, batch_perm)[:, ch]  # [B]
        full_window = spec.t_start is None and spec.t_end is None
        next_col = donor_cat if full_window else (is_categorical[:, ch] & donor_cat)
        out = is_categorical.clone()
        out[:, ch] = torch.where(ch_valid, next_col, is_categorical[:, ch])
        return out
    if _intervention_preserves_categorical(spec, max_valid_code=max_valid_code):
        return is_categorical
    out = is_categorical.clone()
    out[:, ch] = torch.where(
        ch_valid, torch.zeros_like(is_categorical[:, ch]), is_categorical[:, ch]
    )
    return out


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
        families: Sequence[str] = DEFAULT_DRIVER_FAMILIES,
        weights: Sequence[float] | None = None,
        channel_families: Sequence[str] | None = None,
        known_future_prob: float = 0.5,
        known_future_mask: Sequence[bool] | None = None,
        calendar_periods: Sequence[int] | None = None,
        rare_count_range: tuple[int, int] = (1, 2),
        rare_width_range: tuple[int, int] = (1, 4),
        rare_post_prob: float = 0.5,
        cat_num_classes_range: tuple[int, int] = _DEFAULT_CAT_NUM_CLASSES_RANGE,
        cat_unseen_prob: float = _DEFAULT_CAT_UNSEEN_PROB,
        cat_stay_prob_range: tuple[float, float] = _DEFAULT_CAT_STAY_PROB_RANGE,
        origin_frac_range: tuple[float, float] = (0.35, 0.75),
        sample_origin: bool = True,
        pack_families: bool = False,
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
        host_probs = _normalize_host_probs(self.family_probs, name="CovariateDriversNode")
        self._probs_cache = _HostProbsCache(host_probs, self.family_probs)
        if not isinstance(pack_families, bool):
            raise TypeError(
                f"pack_families must be a bool, got {type(pack_families).__name__}."
            )
        self.pack_families = pack_families
        self._pack_salt = _stable_name_salt(f"cov_drivers_pack:{node_name}")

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
        (
            self.cat_num_classes_range,
            self.cat_unseen_prob,
            self.cat_stay_prob_range,
        ) = _validate_cat_params(
            cat_num_classes_range=cat_num_classes_range,
            cat_unseen_prob=cat_unseen_prob,
            cat_stay_prob_range=cat_stay_prob_range,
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
        # Non-persistent static caches preserve strict legacy state_dict compatibility.
        self.register_buffer(
            "setpoint_levels_buf",
            torch.tensor([-1.5, -0.75, 0.0, 0.75, 1.5], dtype=torch.float32),
            persistent=False,
        )
        if self.calendar_periods is not None:
            self.register_buffer(
                "calendar_periods_buf",
                torch.tensor(self.calendar_periods, dtype=torch.int64),
                persistent=False,
            )
        else:
            self.calendar_periods_buf: torch.Tensor | None = None
        if self.channel_families is not None:
            self._fixed_family_ids_host: tuple[int, ...] | None = tuple(
                self.families.index(name) for name in self.channel_families
            )
            self.register_buffer(
                "fixed_family_ids_buf",
                torch.tensor(self._fixed_family_ids_host, dtype=torch.int64),
                persistent=False,
            )
        else:
            self._fixed_family_ids_host = None
            self.fixed_family_ids_buf: torch.Tensor | None = None
        if self.fixed_known_future is not None:
            self.register_buffer(
                "fixed_known_future_buf",
                torch.tensor(self.fixed_known_future, dtype=torch.bool),
                persistent=False,
            )
        else:
            self.fixed_known_future_buf: torch.Tensor | None = None

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if hasattr(self, "_probs_cache") and isinstance(self.family_probs, torch.Tensor):
            self._probs_cache.flush_for_pickle(self.family_probs, name="CovariateDriversNode")
        res = super()._apply(fn, recurse=recurse)
        if hasattr(self, "_probs_cache") and isinstance(self.family_probs, torch.Tensor):
            self._probs_cache.rebind_after_apply(self.family_probs)
        return res

    def _get_host_family_probs(self) -> tuple[float, ...]:
        return self._probs_cache.get(self.family_probs, name="CovariateDriversNode")

    def __getstate__(self) -> dict[str, Any]:
        if hasattr(self, "_probs_cache") and isinstance(self.family_probs, torch.Tensor):
            self._probs_cache.flush_for_pickle(self.family_probs, name="CovariateDriversNode")
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if not hasattr(self, "_probs_cache") and isinstance(
            getattr(self, "family_probs", None), torch.Tensor
        ):
            legacy_probs = state.get("_host_family_probs")
            host_probs = (
                tuple(float(v) for v in legacy_probs)
                if isinstance(legacy_probs, (tuple, list))
                else _normalize_host_probs(self.family_probs, name="CovariateDriversNode")
            )
            self._probs_cache = _HostProbsCache(host_probs, self.family_probs)
        elif hasattr(self, "_probs_cache") and isinstance(
            getattr(self, "family_probs", None), torch.Tensor
        ):
            self._probs_cache.rebind_after_apply(self.family_probs)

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
        raw_probs = state_dict.get(prefix + "family_probs")
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._probs_cache.on_load_state_dict(
            raw_probs, self.family_probs, name="CovariateDriversNode"
        )

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit covariate drivers ``[B, C_cov, H + L]`` and matching ``ChannelContract``."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        # Derive host seed BEFORE _resolve_shared_origin can advance rng (avoids GPU sync).
        host_seed: int | None = None
        if self.fixed_family_ids_buf is None and self.pack_families:
            host_seed = _derive_host_seed_from_rng(
                rng, state, salt=self._pack_salt, device=device
            )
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

        host_ids_cpu: torch.Tensor | None = None
        if self.fixed_family_ids_buf is not None:
            ids = (
                self.fixed_family_ids_buf.to(device=device, dtype=torch.int64)[None, :]
                .expand(batch_size, self.num_covariates)
                .clone()
            )  # [B, C_cov]
            if self.pack_families and self._fixed_family_ids_host is not None:
                host_ids_cpu = torch.tensor(
                    self._fixed_family_ids_host, dtype=torch.int64
                )[None, :].expand(batch_size, self.num_covariates)
        elif self.pack_families:
            assert host_seed is not None
            cpu_gen = torch.Generator(device="cpu").manual_seed(host_seed)
            host_probs = torch.tensor(self._get_host_family_probs(), dtype=torch.float64)
            host_ids_cpu = torch.multinomial(
                host_probs,
                num_samples=batch_size * self.num_covariates,
                replacement=True,
                generator=cpu_gen,
            ).view(batch_size, self.num_covariates)  # cpu int64[B, C_cov]
            ids = host_ids_cpu if device.type == "cpu" else host_ids_cpu.to(device=device)
        else:
            probs = self.family_probs.to(device=device, dtype=torch.float32)  # [F]
            sampled = torch.multinomial(
                probs,
                num_samples=batch_size * self.num_covariates,
                replacement=True,
                generator=rng,
            )  # [B * C_cov]
            ids = sampled.view(batch_size, self.num_covariates).to(dtype=torch.int64)  # [B, C_cov]

        drivers, is_binary, is_categorical, exact_mask, cal_periods, driver_scales = (
            _generate_drivers_by_family_ids(
                ids,
                families=self.families,
                total_len=self.total_len,
                history_len=self.history_len,
                origin=origin,
                calendar_periods=self.calendar_periods,
                period_table_buf=self.calendar_periods_buf,
                setpoint_levels_buf=self.setpoint_levels_buf,
                rare_count_range=self.rare_count_range,
                rare_width_range=self.rare_width_range,
                rare_post_prob=self.rare_post_prob,
                cat_num_classes_range=self.cat_num_classes_range,
                cat_unseen_prob=self.cat_unseen_prob,
                cat_stay_prob_range=self.cat_stay_prob_range,
                pack_families=self.pack_families,
                host_family_ids_cpu=host_ids_cpu,
                rng=rng,
                device=device,
            )
        )

        if self.fixed_known_future_buf is not None:
            known_future = (
                self.fixed_known_future_buf.to(device=device, dtype=torch.bool)[None, :]
                .expand(batch_size, self.num_covariates)
                .clone()
            )  # [B, C_cov]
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
            is_categorical=is_categorical,
        )

        state.data[self.out_key] = drivers
        state.data[self.contract_out_key] = cov_contract
        next_src_id = int(state.meta.get("_next_signal_source_id", 0)) + 1
        state.meta["_next_signal_source_id"] = next_src_id
        src_map = dict(state.meta.get("_signal_source_id", {}))
        prev_key_src_id = src_map.get(self.out_key)
        src_map[self.out_key] = next_src_id
        state.meta["_signal_source_id"] = src_map
        tok_map = dict(state.meta.get("_signal_source_tokens", {}))
        tok_map[self.out_key] = [("id", next_src_id)]
        state.meta["_signal_source_tokens"] = tok_map
        from .graph import invalidate_fq_if_owner, retire_fq_kf_authority

        invalidate_fq_if_owner(state.meta, self.out_key, data=state.data, contract_out_key=self.contract_out_key)
        retire_fq_kf_authority(state.meta, self.contract_out_key)
        drv_meta_dict: dict[str, Any] = {
            "out_key": self.out_key,
            "source_id": next_src_id,
            "exact_mask": exact_mask,
            "driver_family_ids": ids,
            "driver_family_names": list(self.families),
            "calendar_periods": cal_periods,
            "driver_scales": driver_scales,
            "cat_max_classes": self.cat_num_classes_range[1],
        }
        state.data["_covariate_driver_meta"] = drv_meta_dict
        dm_by_key = dict(state.meta.get("_covariate_driver_meta_by_key", {}))
        dm_by_key[self.out_key] = drv_meta_dict
        state.meta["_covariate_driver_meta_by_key"] = dm_by_key
        ls_by_key = dict(state.meta.get("_covariate_link_state_by_key", {}))
        ls_by_key[self.out_key] = None
        state.meta["_covariate_link_state_by_key"] = ls_by_key
        rm_by_key = dict(state.meta.get("_covariate_roles_by_key", {}))
        rm_by_key[self.out_key] = {}
        state.meta["_covariate_roles_by_key"] = rm_by_key
        cal_ex_by_key = dict(state.meta.get("_calendar_exempt_cov_mask_by_key", {}))
        cal_ex_by_key[self.out_key] = None
        state.meta["_calendar_exempt_cov_mask_by_key"] = cal_ex_by_key
        if isinstance(state.meta.get("_effects_forecast_meta_by_key"), dict):
            fx_ev = dict(state.meta["_effects_forecast_meta_by_key"])
            fx_ev.pop(self.out_key, None)
            state.meta["_effects_forecast_meta_by_key"] = fx_ev
        if isinstance(state.meta.get("_forecast_noised_mask_by_key"), dict):
            fn_ev = dict(state.meta["_forecast_noised_mask_by_key"])
            fn_ev.pop(self.out_key, None)
            state.meta["_forecast_noised_mask_by_key"] = fn_ev
        if state.meta.get("_forecast_exact_evicted_keys"):
            state.meta["_forecast_exact_evicted_keys"] = sorted(
                set(state.meta["_forecast_exact_evicted_keys"]) - {self.out_key}
            )
        if isinstance(state.meta.get("_forecast_exact_evicted_rows_by_key"), dict):
            ev_rc = dict(state.meta["_forecast_exact_evicted_rows_by_key"])
            ev_rc.pop(self.out_key, None)
            state.meta["_forecast_exact_evicted_rows_by_key"] = ev_rc
        if state.meta.get("_covariate_exact_mask_out_key") == self.out_key:
            state.meta["_covariate_exact_mask_out_key"] = "__stale__"
        if state.meta.get("_covariate_exempt_always_mask_out_key") == self.out_key:
            state.meta["_covariate_exempt_always_mask_out_key"] = "__stale__"
        if state.meta.get("_calendar_exempt_cov_mask_out_key") in (None, self.out_key):
            state.data.pop("_calendar_exempt_cov_mask", None)
            state.meta.pop("_calendar_exempt_cov_mask_out_key", None)
        state.meta.setdefault("covariate_drivers", {})[self.node_name] = {
            "driver_family_names": list(self.families),
            "driver_family_ids": ids,
            "calendar_periods": cal_periods,
            "rare_count_range": list(self.rare_count_range),
            "rare_width_range": list(self.rare_width_range),
            "rare_post_prob": self.rare_post_prob,
            "cat_num_classes_range": list(self.cat_num_classes_range),
            "cat_unseen_prob": self.cat_unseen_prob,
        }
        gen_map = dict(state.meta.get("_covariate_key_gen", {}))
        gen_map[self.out_key] = int(gen_map.get(self.out_key, 0)) + 1
        state.meta["_covariate_key_gen"] = gen_map
        # Drop stale LinkedDriversNode link_state and roles when replacing the same covariate key (M32).
        cur_ls = state.data.get("_covariate_link_state")
        if isinstance(cur_ls, dict) and (
            cur_ls.get("out_key") == self.out_key
            or ("out_key" not in cur_ls and self.out_key == "covariates")
        ):
            state.data.pop("_covariate_link_state", None)
        if self.out_key == "covariates":
            state.meta.pop("covariate_roles", None)
            y_src_old = state.meta.get("_covariate_roles_y_source_id")
            if y_src_old is None or (
                prev_key_src_id is not None and int(y_src_old) == int(prev_key_src_id)
            ):
                state.y.pop("covariate_roles", None)
                state.meta.pop("_covariate_roles_y_source_id", None)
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
          channel with lag ``>= 1`` (variance-preserving mix under a common
          conditional-variance assumption, propagating
          availability constraints so past-only indirect causes never leak
          future values through known-future intermediates).
        - ``independent_decoy``: independent draw from the **exact same marginal
          family, sparsity, availability, and (when paired with an intermediate)
          variance-preserving mixing structure** as its paired ``genuine_driver``,
          with zero causal or predictive link.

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
        families: Sequence[str] = DEFAULT_DRIVER_FAMILIES,
        weights: Sequence[float] | None = None,
        channel_families: Sequence[str] | None = None,
        known_future_prob: float = 0.5,
        known_future_override: Sequence[bool] | None = None,
        calendar_periods: Sequence[int] | None = None,
        rare_count_range: tuple[int, int] = (1, 2),
        rare_width_range: tuple[int, int] = (1, 4),
        rare_post_prob: float = 0.5,
        cat_num_classes_range: tuple[int, int] = _DEFAULT_CAT_NUM_CLASSES_RANGE,
        cat_unseen_prob: float = _DEFAULT_CAT_UNSEEN_PROB,
        cat_stay_prob_range: tuple[float, float] = _DEFAULT_CAT_STAY_PROB_RANGE,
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
        pack_families: bool = False,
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
        if (self.proxy_indices or self.consequence_indices or self.indirect_indices) and not self.continuous_families:
            raise ValueError(
                "LinkedDriversNode requires at least one continuous driver family when "
                "'confounded_proxy', 'consequence', or 'indirect_cause' roles are present."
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
                if cf[idx] not in CONTINUOUS_DRIVER_FAMILIES:
                    raise ValueError(
                        f"Role '{resolved_roles[idx]}' at channel {idx} must use a continuous "
                        f"driver family, got '{cf[idx]}'."
                    )
            for idx in self.indirect_indices:
                if cf[idx] in CATEGORICAL_DRIVER_FAMILIES:
                    raise ValueError(
                        f"Role '{resolved_roles[idx]}' at channel {idx} cannot use categorical "
                        f"driver family '{cf[idx]}'."
                    )
            self.channel_families: tuple[str, ...] | None = cf
        else:
            self.channel_families = None

        probs = sample_normalized_probs(weights, len(fam_tuple), name="LinkedDriversNode")
        self.register_buffer("family_probs", probs)
        host_probs = _normalize_host_probs(self.family_probs, name="LinkedDriversNode")
        self._probs_cache = _HostProbsCache(host_probs, self.family_probs)
        if not isinstance(pack_families, bool):
            raise TypeError(
                f"pack_families must be a bool, got {type(pack_families).__name__}."
            )
        self.pack_families = pack_families
        self._pack_salt = _stable_name_salt(f"linked_drivers_pack:{node_name}")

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
        (
            self.cat_num_classes_range,
            self.cat_unseen_prob,
            self.cat_stay_prob_range,
        ) = _validate_cat_params(
            cat_num_classes_range=cat_num_classes_range,
            cat_unseen_prob=cat_unseen_prob,
            cat_stay_prob_range=cat_stay_prob_range,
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
        cw_lo, cw_hi = self.consequence_weight_range
        if not (1e-30 <= cw_lo <= cw_hi <= 1e30):
            raise ValueError(
                "consequence_weight_range must lie within [1e-30, 1e30] to prevent float32 "
                f"underflow/overflow after normalization, got {consequence_weight_range!r}."
            )
        self.emit_role_label = bool(emit_role_label)
        self.target_key = target_key
        self.target_contract_key = target_contract_key
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.link_state_key = link_state_key
        self.node_name = node_name
        # Non-persistent static caches preserve strict legacy state_dict compatibility.
        self.register_buffer(
            "setpoint_levels_buf",
            torch.tensor([-1.5, -0.75, 0.0, 0.75, 1.5], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "role_ids_template_buf",
            torch.tensor([COVARIATE_ROLE_TO_ID[role] for role in self.roles], dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "genuine_indices_buf",
            torch.tensor(self.genuine_indices, dtype=torch.int64),
            persistent=False,
        )
        if self.calendar_periods is not None:
            self.register_buffer(
                "calendar_periods_buf",
                torch.tensor(self.calendar_periods, dtype=torch.int64),
                persistent=False,
            )
        else:
            self.calendar_periods_buf: torch.Tensor | None = None
        if self.channel_families is not None:
            self._fixed_family_ids_host: tuple[int, ...] | None = tuple(
                self.families.index(name) for name in self.channel_families
            )
            self.register_buffer(
                "fixed_family_ids_buf",
                torch.tensor(self._fixed_family_ids_host, dtype=torch.int64),
                persistent=False,
            )
        else:
            self._fixed_family_ids_host = None
            self.fixed_family_ids_buf: torch.Tensor | None = None
        if self.known_future_override is not None:
            self.register_buffer(
                "fixed_known_future_buf",
                torch.tensor(self.known_future_override, dtype=torch.bool),
                persistent=False,
            )
        else:
            self.fixed_known_future_buf: torch.Tensor | None = None
        cont_indices = [self.families.index(f) for f in self.continuous_families]
        self._cont_indices_tuple: tuple[int, ...] = tuple(cont_indices)
        self.register_buffer(
            "cont_table_buf",
            torch.tensor(cont_indices, dtype=torch.int64),
            persistent=False,
        )
        non_cat_indices = [
            idx for idx, f in enumerate(self.families) if f not in CATEGORICAL_DRIVER_FAMILIES
        ]
        self._non_cat_indices_tuple: tuple[int, ...] = tuple(non_cat_indices)
        self._has_categorical_family: bool = "categorical" in self.families
        self.register_buffer(
            "non_cat_table_buf",
            torch.tensor(non_cat_indices, dtype=torch.int64),
            persistent=False,
        )
        indirect_dst_set = {
            self.genuine_indices[k % len(self.genuine_indices)]
            for k in range(len(self.indirect_indices))
        }
        self.register_buffer(
            "raw_cal_allowed_buf",
            torch.tensor(
                [
                    (role == "genuine_driver" and c_idx not in indirect_dst_set)
                    or role == "independent_decoy"
                    for c_idx, role in enumerate(self.roles)
                ],
                dtype=torch.bool,
            ),
            persistent=False,
        )
        dec_mask_init = torch.zeros((self.num_covariates,), dtype=torch.bool)
        if self.decoy_indices:
            dec_mask_init[list(self.decoy_indices)] = True
        self.register_buffer("decoy_mask_buf", dec_mask_init, persistent=False)

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if hasattr(self, "_probs_cache") and isinstance(self.family_probs, torch.Tensor):
            self._probs_cache.flush_for_pickle(self.family_probs, name="LinkedDriversNode")
        res = super()._apply(fn, recurse=recurse)
        if hasattr(self, "_probs_cache") and isinstance(self.family_probs, torch.Tensor):
            self._probs_cache.rebind_after_apply(self.family_probs)
        return res

    def _get_host_family_probs(self) -> tuple[float, ...]:
        return self._probs_cache.get(self.family_probs, name="LinkedDriversNode")

    def __getstate__(self) -> dict[str, Any]:
        if hasattr(self, "_probs_cache") and isinstance(self.family_probs, torch.Tensor):
            self._probs_cache.flush_for_pickle(self.family_probs, name="LinkedDriversNode")
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if not hasattr(self, "_probs_cache") and isinstance(
            getattr(self, "family_probs", None), torch.Tensor
        ):
            legacy_probs = state.get("_host_family_probs")
            host_probs = (
                tuple(float(v) for v in legacy_probs)
                if isinstance(legacy_probs, (tuple, list))
                else _normalize_host_probs(self.family_probs, name="LinkedDriversNode")
            )
            self._probs_cache = _HostProbsCache(host_probs, self.family_probs)
        elif hasattr(self, "_probs_cache") and isinstance(
            getattr(self, "family_probs", None), torch.Tensor
        ):
            self._probs_cache.rebind_after_apply(self.family_probs)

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
        raw_probs = state_dict.get(prefix + "family_probs")
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._probs_cache.on_load_state_dict(
            raw_probs, self.family_probs, name="LinkedDriversNode"
        )

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Sample matched drivers across all configured causal roles."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        # Derive host seed BEFORE _resolve_shared_origin can advance rng (avoids GPU sync).
        host_seed: int | None = None
        if self.channel_families is None and self.pack_families:
            host_seed = _derive_host_seed_from_rng(
                rng, state, salt=self._pack_salt, device=device
            )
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

        # Prefer pairing independent_decoy with non-intermediate genuine drivers first.
        non_intermediate_genuine = [i for i in self.genuine_indices if i not in intermediate_set]
        pair_candidates = non_intermediate_genuine if non_intermediate_genuine else list(self.genuine_indices)
        matched_decoy_pairs: dict[int, int] = {}
        unmatched_decoy_channels: list[int] = []
        if pair_candidates:
            for k, dec_idx in enumerate(self.decoy_indices):
                gen_idx = pair_candidates[k % len(pair_candidates)]
                if (
                    self.channel_families is not None
                    and self.channel_families[dec_idx] != self.channel_families[gen_idx]
                ) or (
                    self.known_future_override is not None
                    and self.known_future_override[dec_idx] != self.known_future_override[gen_idx]
                ):
                    unmatched_decoy_channels.append(dec_idx)
                else:
                    matched_decoy_pairs[dec_idx] = gen_idx

        fam_probs = self.family_probs.to(device=device, dtype=torch.float32)  # [F]
        host_ids_cpu: torch.Tensor | None = None
        if self.channel_families is not None:
            for c_idx, fam_name in enumerate(self.channel_families):
                if c_idx in intermediate_set and fam_name not in CONTINUOUS_DRIVER_FAMILIES:
                    raise ValueError(
                        f"Intermediate genuine_driver channel {c_idx} driven by 'indirect_cause' "
                        f"must use a continuous family, got '{fam_name}'."
                    )
            assert self.fixed_family_ids_buf is not None
            ids = (
                self.fixed_family_ids_buf.to(device=device, dtype=torch.int64)[None, :]
                .expand(batch_size, self.num_covariates)
                .clone()
            )  # [B, C_cov]
            if self.pack_families and self._fixed_family_ids_host is not None:
                host_ids_cpu = torch.tensor(
                    self._fixed_family_ids_host, dtype=torch.int64
                )[None, :].expand(batch_size, self.num_covariates)
        elif self.pack_families:
            assert host_seed is not None
            cpu_gen = torch.Generator(device="cpu").manual_seed(host_seed)
            host_probs_t = torch.tensor(self._get_host_family_probs(), dtype=torch.float64)
            cont_table_cpu = torch.tensor(self._cont_indices_tuple, dtype=torch.int64)
            cont_probs_cpu = host_probs_t[cont_table_cpu]
            cont_probs_cpu = cont_probs_cpu / cont_probs_cpu.sum().clamp(min=1e-12)
            host_ids_cpu = torch.empty((batch_size, self.num_covariates), dtype=torch.int64)
            non_cat_table_cpu = torch.tensor(self._non_cat_indices_tuple, dtype=torch.int64)
            non_cat_probs_cpu = host_probs_t[non_cat_table_cpu]
            non_cat_probs_cpu = non_cat_probs_cpu / non_cat_probs_cpu.sum().clamp(min=1e-12)
            for c_idx, role in enumerate(self.roles):
                if role == "independent_decoy" and c_idx in matched_decoy_pairs:
                    continue
                if role in ("confounded_proxy", "consequence") or c_idx in intermediate_set:
                    drawn = torch.multinomial(
                        cont_probs_cpu, num_samples=batch_size, replacement=True, generator=cpu_gen
                    )
                    host_ids_cpu[:, c_idx] = cont_table_cpu[drawn]
                elif role == "indirect_cause" and self._has_categorical_family:
                    drawn = torch.multinomial(
                        non_cat_probs_cpu, num_samples=batch_size, replacement=True, generator=cpu_gen
                    )
                    host_ids_cpu[:, c_idx] = non_cat_table_cpu[drawn]
                else:
                    host_ids_cpu[:, c_idx] = torch.multinomial(
                        host_probs_t, num_samples=batch_size, replacement=True, generator=cpu_gen
                    )
            for dec_idx, gen_idx in matched_decoy_pairs.items():
                host_ids_cpu[:, dec_idx] = host_ids_cpu[:, gen_idx]
            ids = host_ids_cpu if device.type == "cpu" else host_ids_cpu.to(device=device)
        else:
            cont_table = self.cont_table_buf.to(device=device, dtype=torch.int64)
            cont_probs = fam_probs[cont_table]
            cont_probs = cont_probs / cont_probs.sum().clamp(min=1e-12)
            non_cat_table = self.non_cat_table_buf.to(device=device, dtype=torch.int64)
            non_cat_probs = fam_probs[non_cat_table]
            non_cat_probs = non_cat_probs / non_cat_probs.sum().clamp(min=1e-12)
            ids = torch.empty((batch_size, self.num_covariates), device=device, dtype=torch.int64)  # [B, C_cov]
            for c_idx, role in enumerate(self.roles):
                if role == "independent_decoy" and c_idx in matched_decoy_pairs:
                    continue
                if role in ("confounded_proxy", "consequence") or c_idx in intermediate_set:
                    drawn = torch.multinomial(
                        cont_probs, num_samples=batch_size, replacement=True, generator=rng
                    )
                    ids[:, c_idx] = cont_table[drawn]
                elif role == "indirect_cause" and self._has_categorical_family:
                    drawn = torch.multinomial(
                        non_cat_probs, num_samples=batch_size, replacement=True, generator=rng
                    )
                    ids[:, c_idx] = non_cat_table[drawn]
                else:
                    ids[:, c_idx] = torch.multinomial(
                        fam_probs, num_samples=batch_size, replacement=True, generator=rng
                    )
            for dec_idx, gen_idx in matched_decoy_pairs.items():
                ids[:, dec_idx] = ids[:, gen_idx]

        # Generate independent raw driver trajectories from matched family IDs.
        raw_drivers, is_binary, is_categorical, exact_mask, cal_periods, driver_scales = (
            _generate_drivers_by_family_ids(
                ids,
                families=self.families,
                total_len=self.total_len,
                history_len=self.history_len,
                origin=origin,
                calendar_periods=self.calendar_periods,
                period_table_buf=self.calendar_periods_buf,
                setpoint_levels_buf=self.setpoint_levels_buf,
                rare_count_range=self.rare_count_range,
                rare_width_range=self.rare_width_range,
                rare_post_prob=self.rare_post_prob,
                cat_num_classes_range=self.cat_num_classes_range,
                cat_unseen_prob=self.cat_unseen_prob,
                cat_stay_prob_range=self.cat_stay_prob_range,
                pack_families=self.pack_families,
                host_family_ids_cpu=host_ids_cpu,
                rng=rng,
                device=device,
            )
        )

        # Confounded proxies and consequences are never exact future forecasts.
        for role_idx in (*self.proxy_indices, *self.consequence_indices):
            exact_mask[:, role_idx] = False

        # Availability mask: matched between genuine_driver & paired decoy; HARD BAN on consequence.
        if self.fixed_known_future_buf is not None:
            known_future = (
                self.fixed_known_future_buf.to(device=device, dtype=torch.bool)[None, :]
                .expand(batch_size, self.num_covariates)
                .clone()
            )  # [B, C_cov]
        else:
            known_future = (
                torch.rand((batch_size, self.num_covariates), generator=rng, device=device)
                < self.known_future_prob
            )  # [B, C_cov]
            if "calendar" in self.families:
                cal_idx = self.families.index("calendar")
                # Force known_future=True ONLY for raw unmodified calendar roles (never proxy/consequence/intermediate).
                raw_cal_allowed = self.raw_cal_allowed_buf.to(device=device, dtype=torch.bool)  # [C_cov]
                known_future = known_future | ((ids == cal_idx) & raw_cal_allowed[None, :])
        for conseq_idx in self.consequence_indices:
            known_future[:, conseq_idx] = False

        # Compute base future_cutoff BEFORE propagating indirect availability constraints.
        future_cutoff = torch.where(
            known_future,
            torch.full((batch_size, self.num_covariates), self.total_len, dtype=torch.int64, device=device),
            origin[:, None].expand(batch_size, self.num_covariates),
        )  # [B, C_cov]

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
            if self.target_key in state.data:
                num_tgt = int(state.data[self.target_key].shape[1])
                proxy_target_weights = (
                    torch.randn((batch_size, num_tgt), generator=rng, device=device) * 0.6
                )  # [B, C_tgt]
                sign_pt = torch.where(proxy_target_weights >= 0.0, 1.0, -1.0)
                proxy_target_weights = sign_pt * proxy_target_weights.abs().clamp(min=0.35, max=1.0)

        # 2. Sample indirect_cause -> intermediate genuine_driver links (variance-preserving + C1 availability propagation!).
        indirect_specs: list[dict[str, Any]] = []
        intermediate_base: dict[int, torch.Tensor] = {}
        intermediate_self_weights: dict[int, torch.Tensor] = {}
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

            for dst_idx in sorted(intermediate_set):
                matching = [k for k, (_, d) in enumerate(indirect_edges) if d == dst_idx]
                w_sq_sum = torch.zeros((batch_size,), device=device, dtype=torch.float32)
                for k in matching:
                    w_sq_sum = w_sq_sum + ind_w[:, k].square()
                norm_factor = torch.sqrt(1.0 + w_sq_sum)  # [B]
                self_w_dst = (1.0 / norm_factor)[:, None]  # [B, 1]
                base_scaled = self_w_dst * raw_drivers[:, dst_idx, :]
                intermediate_base[dst_idx] = base_scaled
                intermediate_self_weights[dst_idx] = self_w_dst

                accum = base_scaled.clone()
                for k in matching:
                    src_idx = indirect_edges[k][0]
                    src_lag = ind_lags[:, k : k + 1]  # [B, 1]
                    eff_w = (ind_w[:, k] / norm_factor)  # [B]
                    shifted_src = _causal_shift_1d_batch(
                        drivers[:, src_idx : src_idx + 1, :], src_lag, self.indirect_lag_range[1]
                    ).squeeze(1)  # [B, H + L]
                    accum = accum + eff_w[:, None] * shifted_src
                    indirect_specs.append(
                        {
                            "src": src_idx,
                            "dst": dst_idx,
                            "lags": ind_lags[:, k],
                            "weights": eff_w,
                        }
                    )
                    # Propagate availability constraints so past-only src NEVER leaks via dst lead!
                    parent_kf = known_future[:, src_idx]  # [B]
                    known_future[:, dst_idx] = known_future[:, dst_idx] & parent_kf
                    parent_bound = torch.where(
                        parent_kf,
                        (future_cutoff[:, src_idx] + ind_lags[:, k]).clamp(max=self.total_len),
                        origin,
                    )
                    future_cutoff[:, dst_idx] = torch.minimum(future_cutoff[:, dst_idx], parent_bound)
                    future_cutoff[:, dst_idx] = torch.where(
                        known_future[:, dst_idx], future_cutoff[:, dst_idx], origin
                    )

                drivers[:, dst_idx, :] = accum
                is_binary[:, dst_idx] = False
                is_categorical[:, dst_idx] = False
                # Modified intermediate channels are no longer exact schedule/price/setpoint forecasts.
                exact_mask[:, dst_idx] = False

            # Match paired decoys that were forced onto an intermediate genuine_driver (e.g. default 5-role layout).
            for dec_idx, gen_idx in matched_decoy_pairs.items():
                if gen_idx in intermediate_set:
                    matching = [s for s in indirect_specs if int(s["dst"]) == gen_idx]
                    self_w_dst = intermediate_self_weights[gen_idx]
                    dec_accum = self_w_dst * raw_drivers[:, dec_idx, :]
                    for spec_item in matching:
                        src_idx = int(spec_item["src"])
                        pseudo_src, _, _, _, _, _ = _generate_drivers_by_family_ids(
                            ids[:, src_idx : src_idx + 1],
                            families=self.families,
                            total_len=self.total_len,
                            history_len=self.history_len,
                            origin=origin,
                            calendar_periods=self.calendar_periods,
                            period_table_buf=self.calendar_periods_buf,
                            setpoint_levels_buf=self.setpoint_levels_buf,
                            rare_count_range=self.rare_count_range,
                            rare_width_range=self.rare_width_range,
                            rare_post_prob=self.rare_post_prob,
                            cat_num_classes_range=self.cat_num_classes_range,
                            cat_unseen_prob=self.cat_unseen_prob,
                            cat_stay_prob_range=self.cat_stay_prob_range,
                            pack_families=False,
                            rng=rng,
                            device=device,
                        )
                        shifted_pseudo = _causal_shift_1d_batch(
                            pseudo_src, spec_item["lags"][:, None], self.indirect_lag_range[1]
                        ).squeeze(1)
                        dec_accum = dec_accum + spec_item["weights"][:, None] * shifted_pseudo
                    drivers[:, dec_idx, :] = dec_accum
                    is_binary[:, dec_idx] = False
                    is_categorical[:, dec_idx] = False
                    exact_mask[:, dec_idx] = False

        # Re-sync paired decoy availability masks AFTER indirect constraints (when override not given).
        if self.known_future_override is None:
            for dec_idx, gen_idx in matched_decoy_pairs.items():
                known_future[:, dec_idx] = known_future[:, gen_idx]
                future_cutoff[:, dec_idx] = future_cutoff[:, gen_idx]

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
                cw_lo_e, cw_hi_e = self.consequence_weight_range
                if cw_lo_e == cw_hi_e:
                    conseq_mag = torch.full(
                        (batch_size, n_conseq, num_tgt), cw_lo_e, dtype=torch.float32, device=device
                    )
                elif cw_lo_e == 0.5 and cw_hi_e == 1.0:
                    conseq_mag = sample_uniform_range(
                        (0.5, 1.0), (batch_size, n_conseq, num_tgt), rng=rng, device=device
                    )
                else:
                    u_cm = torch.rand(
                        (batch_size, n_conseq, num_tgt),
                        generator=rng,
                        device=device,
                        dtype=torch.float64,
                    )
                    conseq_mag = (cw_lo_e + u_cm * (cw_hi_e - cw_lo_e)).to(dtype=torch.float32)
                conseq_sign = torch.where(
                    torch.rand((batch_size, n_conseq, num_tgt), generator=rng, device=device) < 0.5,
                    -torch.ones((1,), device=device),
                    torch.ones((1,), device=device),
                )
                if self.target_contract_key is not None and self.target_contract_key in state.data:
                    tgt_ch_mask = state.data[self.target_contract_key].channel_mask  # [B, C_tgt]
                    active_tgt_count = tgt_ch_mask.sum(dim=1).clamp(min=1).to(dtype=torch.float32)  # [B]
                    tgt_valid_w = tgt_ch_mask[:, None, :].to(dtype=conseq_mag.dtype)
                else:
                    active_tgt_count = torch.full(
                        (batch_size,), float(num_tgt), device=device, dtype=torch.float32
                    )
                    tgt_valid_w = 1.0
                conseq_weights = (
                    (conseq_sign * conseq_mag) / active_tgt_count[:, None, None].sqrt()
                ) * tgt_valid_w  # [B, n_c, C_tgt]
                shifted_tgt = _shift_causal_per_pair(
                    tgt_tensor, conseq_lags, self.consequence_lag_range[1]
                )  # [B, n_c, C_tgt, T]
                conseq_resp = (conseq_weights[:, :, :, None] * shifted_tgt).sum(dim=2)  # [B, n_c, T]
                drivers[:, list(self.consequence_indices), :] = conseq_base + conseq_resp

        # Per-row uncoupled calendar mask (batched single sync for summary list).
        uncoupled_cal_mask = torch.zeros((batch_size, self.num_covariates), dtype=torch.bool, device=device)
        if "calendar" in self.families and self.decoy_indices:
            cal_idx = self.families.index("calendar")
            dec_mask = self.decoy_mask_buf.to(device=device, dtype=torch.bool)
            uncoupled_cal_mask = (ids == cal_idx) & dec_mask[None, :]
        uncoupled_calendar = [
            c_idx
            for c_idx, flag in enumerate(uncoupled_cal_mask.any(dim=0).tolist())
            if flag
        ]

        role_ids = (
            self.role_ids_template_buf.to(device=device, dtype=torch.int64)[None, :]
            .expand(batch_size, self.num_covariates)
            .clone()
        )  # [B, C_cov]

        channel_mask = torch.ones((batch_size, self.num_covariates), dtype=torch.bool, device=device)
        target_mask = torch.zeros((batch_size, self.num_covariates), dtype=torch.bool, device=device)
        obs_mask = torch.ones(
            (batch_size, self.num_covariates, self.total_len), dtype=torch.bool, device=device
        )
        cov_contract = ChannelContract._construct_unchecked(
            channel_mask=channel_mask,
            target_mask=target_mask,
            known_future_mask=known_future,
            is_binary=is_binary,
            obs_mask=obs_mask,
            origin=origin,
            future_cutoff=future_cutoff,
            is_categorical=is_categorical,
        )

        state.data[self.out_key] = drivers
        state.data[self.contract_out_key] = cov_contract
        next_src_id = int(state.meta.get("_next_signal_source_id", 0)) + 1
        state.meta["_next_signal_source_id"] = next_src_id
        src_map = dict(state.meta.get("_signal_source_id", {}))
        src_map[self.out_key] = next_src_id
        state.meta["_signal_source_id"] = src_map
        tok_map = dict(state.meta.get("_signal_source_tokens", {}))
        tok_map[self.out_key] = [("id", next_src_id)]
        state.meta["_signal_source_tokens"] = tok_map
        from .graph import invalidate_fq_if_owner, retire_fq_kf_authority

        invalidate_fq_if_owner(state.meta, self.out_key, data=state.data, contract_out_key=self.contract_out_key)
        retire_fq_kf_authority(state.meta, self.contract_out_key)
        cal_ex_by_key = dict(state.meta.get("_calendar_exempt_cov_mask_by_key", {}))
        cal_ex_by_key[self.out_key] = None
        state.meta["_calendar_exempt_cov_mask_by_key"] = cal_ex_by_key
        if isinstance(state.meta.get("_effects_forecast_meta_by_key"), dict):
            fx_ev = dict(state.meta["_effects_forecast_meta_by_key"])
            fx_ev.pop(self.out_key, None)
            state.meta["_effects_forecast_meta_by_key"] = fx_ev
        if isinstance(state.meta.get("_forecast_noised_mask_by_key"), dict):
            fn_ev = dict(state.meta["_forecast_noised_mask_by_key"])
            fn_ev.pop(self.out_key, None)
            state.meta["_forecast_noised_mask_by_key"] = fn_ev
        if state.meta.get("_forecast_exact_evicted_keys"):
            state.meta["_forecast_exact_evicted_keys"] = sorted(
                set(state.meta["_forecast_exact_evicted_keys"]) - {self.out_key}
            )
        if isinstance(state.meta.get("_forecast_exact_evicted_rows_by_key"), dict):
            ev_rc = dict(state.meta["_forecast_exact_evicted_rows_by_key"])
            ev_rc.pop(self.out_key, None)
            state.meta["_forecast_exact_evicted_rows_by_key"] = ev_rc
        if state.meta.get("_covariate_exact_mask_out_key") == self.out_key:
            state.meta["_covariate_exact_mask_out_key"] = "__stale__"
        if state.meta.get("_covariate_exempt_always_mask_out_key") == self.out_key:
            state.meta["_covariate_exempt_always_mask_out_key"] = "__stale__"
        if state.meta.get("_calendar_exempt_cov_mask_out_key") in (None, self.out_key):
            state.data.pop("_calendar_exempt_cov_mask", None)
            state.meta.pop("_calendar_exempt_cov_mask_out_key", None)
        link_dict: dict[str, Any] = {
            "out_key": self.out_key,
            "source_id": next_src_id,
            "roles": list(self.roles),
            "role_ids": role_ids,
            "driver_family_ids": ids,
            "driver_family_names": list(self.families),
            "exact_mask": exact_mask,
            "driver_scales": driver_scales,
            "calendar_periods": cal_periods,
            "cat_max_classes": self.cat_num_classes_range[1],
            "genuine_indices": list(self.genuine_indices),
            "proxy_indices": list(self.proxy_indices),
            "consequence_indices": list(self.consequence_indices),
            "indirect_indices": list(self.indirect_indices),
            "decoy_indices": list(self.decoy_indices),
            "matched_decoy_pairs": dict(matched_decoy_pairs),
            "unmatched_decoy_channels": unmatched_decoy_channels,
            "confounder_u": confounder_u,
            "proxy_target_weights": proxy_target_weights,
            "indirect_specs": indirect_specs,
            "indirect_max_lag": self.indirect_lag_range[1],
            "intermediate_base": intermediate_base,
            "consequence_base": conseq_base,
            "consequence_lags": conseq_lags,
            "consequence_weights": conseq_weights,
            "consequence_max_lag": self.consequence_lag_range[1],
            "consequence_lag_bounds": (
                torch.tensor(
                    [self.consequence_lag_range[0], self.consequence_lag_range[1]],
                    dtype=torch.int64,
                    device=device,
                )[None, :].expand(batch_size, 2).clone()
                if self.consequence_indices
                else None
            ),
            "consequence_weight_bounds": (
                torch.tensor(
                    [self.consequence_weight_range[0], self.consequence_weight_range[1]],
                    dtype=torch.float64,
                    device=device,
                )[None, :].expand(batch_size, 2).clone()
                if self.consequence_indices
                else None
            ),
            "emit_role_label": self.emit_role_label,
        }
        state.data[self.link_state_key] = link_dict
        ls_by_key = dict(state.meta.get("_covariate_link_state_by_key", {}))
        ls_by_key[self.out_key] = link_dict
        state.meta["_covariate_link_state_by_key"] = ls_by_key
        dm_by_key = dict(state.meta.get("_covariate_driver_meta_by_key", {}))
        dm_by_key[self.out_key] = {
            "out_key": self.out_key,
            "source_id": next_src_id,
            "exact_mask": exact_mask,
            "driver_family_ids": ids,
            "driver_family_names": list(self.families),
            "calendar_periods": cal_periods,
            "driver_scales": driver_scales,
            "cat_max_classes": self.cat_num_classes_range[1],
        }
        state.meta["_covariate_driver_meta_by_key"] = dm_by_key
        roles_dict: dict[str, Any] = {
            "out_key": self.out_key,
            "source_id": next_src_id,
            "role_names": list(self.roles),
            "role_vocab": list(SUPPORTED_COVARIATE_ROLES),
            "role_ids": role_ids,
            "driver_family_names": list(self.families),
            "driver_family_ids": ids,
            "matched_decoy_pairs": dict(matched_decoy_pairs),
            "unmatched_decoy_channels": unmatched_decoy_channels,
            "indirect_edges": [
                {"src": s["src"], "dst": s["dst"], "lags": s["lags"]}
                for s in indirect_specs
            ],
            "consequence_lags": conseq_lags,
            "calendar_periods": cal_periods,
            "uncoupled_calendar_mask": uncoupled_cal_mask,
            "uncoupled_calendar_channels": uncoupled_calendar,
            "rare_count_range": list(self.rare_count_range),
            "rare_width_range": list(self.rare_width_range),
            "rare_post_prob": self.rare_post_prob,
            "cat_num_classes_range": list(self.cat_num_classes_range),
            "cat_unseen_prob": self.cat_unseen_prob,
            "emit_role_label": self.emit_role_label,
        }
        state.meta["covariate_roles"] = roles_dict
        rm_by_key = dict(state.meta.get("_covariate_roles_by_key", {}))
        rm_by_key[self.out_key] = dict(roles_dict)
        state.meta["_covariate_roles_by_key"] = rm_by_key
        if self.emit_role_label:
            state.y["covariate_roles"] = role_ids
            state.meta["_covariate_roles_y_source_id"] = next_src_id
        gen_map = dict(state.meta.get("_covariate_key_gen", {}))
        gen_map[self.out_key] = int(gen_map.get(self.out_key, 0)) + 1
        state.meta["_covariate_key_gen"] = gen_map
        return state


def _partition_interventions_for_effects(
    interventions: InterventionSet | None,
    *,
    num_targets: int,
    num_covariates: int,
    node_name: str,
    preserve_replace_tensor_without_revalidation: bool = False,
) -> tuple[list[InterventionSpec], list[InterventionSpec], list[str]]:
    """Split specs matching this node into target-local, covariate-local, and matched node names.

    When ``preserve_replace_tensor_without_revalidation=True``, remapping a
    ``mode='replace_tensor'`` spec's ``target_channel`` bypasses
    ``InterventionSpec.__post_init__`` so full-``L`` finiteness scans are not
    re-allocated for already-validated specs.
    """
    if not interventions:
        return [], [], []
    total_channels = num_targets + num_covariates
    tgt_specs: list[InterventionSpec] = []
    cov_specs: list[InterventionSpec] = []
    matched_names: list[str] = []
    for spec in interventions:
        if spec.node_name == "targets":
            if spec.target_channel >= num_targets:
                raise ValueError(
                    f"InterventionSpec(node_name='targets') target_channel {spec.target_channel} "
                    f"out of range for num_targets={num_targets}."
                )
            tgt_specs.append(spec)
            if "targets" not in matched_names:
                matched_names.append("targets")
        elif spec.node_name == "covariates":
            if spec.target_channel >= num_covariates:
                raise ValueError(
                    f"InterventionSpec(node_name='covariates') target_channel {spec.target_channel} "
                    f"out of range for num_covariates={num_covariates}."
                )
            cov_specs.append(spec)
            if "covariates" not in matched_names:
                matched_names.append("covariates")
        elif spec.node_name is None or spec.node_name == node_name:
            if spec.target_channel >= total_channels:
                raise ValueError(
                    f"InterventionSpec target_channel {spec.target_channel} out of range "
                    f"for combined [targets, covariates] with C={total_channels}."
                )
            if spec.node_name is not None and spec.node_name not in matched_names:
                matched_names.append(spec.node_name)
            if spec.target_channel < num_targets:
                tgt_specs.append(spec)
            elif preserve_replace_tensor_without_revalidation and spec.mode == "replace_tensor":
                remapped = object.__new__(InterventionSpec)
                object.__setattr__(remapped, "target_channel", spec.target_channel - num_targets)
                object.__setattr__(remapped, "mode", spec.mode)
                object.__setattr__(remapped, "value", spec.value)
                object.__setattr__(remapped, "replacement", spec.replacement)
                object.__setattr__(remapped, "t_start", spec.t_start)
                object.__setattr__(remapped, "t_end", spec.t_end)
                object.__setattr__(remapped, "node_name", spec.node_name)
                cov_specs.append(remapped)
            else:
                cov_specs.append(
                    InterventionSpec(
                        target_channel=spec.target_channel - num_targets,
                        mode=spec.mode,
                        value=spec.value,
                        replacement=spec.replacement,
                        t_start=spec.t_start,
                        t_end=spec.t_end,
                        node_name=spec.node_name,
                    )
                )
    return tgt_specs, cov_specs, matched_names


def _compute_prefix_driver_stats(
    drivers: torch.Tensor,
    *,
    is_binary: torch.Tensor,
    is_categorical: torch.Tensor | None = None,
    history_len: int,
    analytical_scales: torch.Tensor | None = None,
    avail_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute prefix-``H`` median and safe scale (analytical when family scales are known).

    Never divides by near-zero constant-prefix standard deviations.
    """
    prefix = drivers[:, :, :history_len]  # [B, C_cov, H]
    if avail_mask is not None:
        p_valid = avail_mask[:, :, :history_len] & torch.isfinite(prefix)
        all_valid = p_valid.all(dim=-1)
        p_clean = torch.where(p_valid, prefix, torch.full_like(prefix, float("nan")))
        raw_med = torch.nanmedian(p_clean, dim=-1).values
        masked_thresh = torch.where(torch.isfinite(raw_med), raw_med, torch.zeros_like(raw_med))
        legacy_thresh = torch.median(prefix, dim=-1).values
        cont_thresh = torch.where(all_valid, legacy_thresh, masked_thresh)
        if analytical_scales is not None:
            cont_scale = analytical_scales.clamp(min=0.1)
        else:
            p_cnt = p_valid.sum(dim=-1)
            safe_cnt = p_cnt.clamp(min=1).to(dtype=torch.float64)
            p_f64 = prefix.to(dtype=torch.float64)
            abs_sc = torch.where(p_valid, p_f64.abs(), torch.zeros_like(p_f64)).amax(dim=-1, keepdim=True).clamp(min=1.0)
            p_anchor = masked_thresh.to(dtype=torch.float64)[:, :, None]
            p_cent = torch.where(p_valid, p_f64 - p_anchor, torch.zeros_like(p_f64))
            use_cent = torch.isfinite(p_cent).all(dim=-1, keepdim=True) & (abs_sc < 1e300)
            p_scaled = p_f64 / abs_sc
            p_mean_sc = torch.where(p_valid, p_scaled, torch.zeros_like(p_scaled)).sum(dim=-1) / safe_cnt
            p_diff_sc = torch.where(p_valid, p_scaled - p_mean_sc[:, :, None], torch.zeros_like(p_scaled))
            raw_std_sc = (p_diff_sc.square().sum(dim=-1) / safe_cnt).sqrt() * abs_sc.squeeze(-1)
            c_mean = p_cent.sum(dim=-1, keepdim=True) / safe_cnt[:, :, None]
            c_diff = torch.where(p_valid, p_cent - c_mean, torch.zeros_like(p_cent))
            c_sc = c_diff.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
            raw_std_cent = ((c_diff / c_sc).square().sum(dim=-1) / safe_cnt).sqrt() * c_sc.squeeze(-1)
            raw_std = torch.where(use_cent.squeeze(-1), raw_std_cent, raw_std_sc).to(dtype=prefix.dtype)
            legacy_safe = all_valid & (abs_sc.squeeze(-1) < 1e3)
            legacy_std = prefix.std(dim=-1, unbiased=False)
            boundary_mismatch = (raw_std > 0.1) != (legacy_std > 0.1)
            eff_std = torch.where(legacy_safe & ~boundary_mismatch, legacy_std, raw_std)
            cont_scale = torch.where((p_cnt >= 2) & (raw_std > 0.1), eff_std, torch.ones_like(eff_std))
    else:
        cont_thresh = torch.median(prefix, dim=-1).values  # [B, C_cov]
        if analytical_scales is not None:
            cont_scale = analytical_scales.clamp(min=0.1)  # [B, C_cov]
        else:
            p_f64 = prefix.to(dtype=torch.float64)
            abs_sc = p_f64.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
            p_anchor = cont_thresh.to(dtype=torch.float64)[:, :, None]
            p_cent = p_f64 - p_anchor
            use_cent = torch.isfinite(p_cent).all(dim=-1, keepdim=True) & (abs_sc < 1e300)
            p_scaled = p_f64 / abs_sc
            p_mean_sc = p_scaled.mean(dim=-1, keepdim=True)
            raw_std_sc = (p_scaled - p_mean_sc).square().mean(dim=-1).sqrt() * abs_sc.squeeze(-1)
            c_mean = p_cent.mean(dim=-1, keepdim=True)
            c_diff = p_cent - c_mean
            c_sc = c_diff.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
            raw_std_cent = (c_diff / c_sc).square().mean(dim=-1).sqrt() * c_sc.squeeze(-1)
            raw_std_stable = torch.where(use_cent.squeeze(-1), raw_std_cent, raw_std_sc).to(dtype=prefix.dtype)
            raw_std_fast = prefix.std(dim=-1, unbiased=False)  # [B, C_cov]
            boundary_mismatch = (raw_std_stable > 0.1) != (raw_std_fast > 0.1)
            raw_std = torch.where((abs_sc.squeeze(-1) < 1e3) & ~boundary_mismatch, raw_std_fast, raw_std_stable)
            cont_scale = torch.where(raw_std_stable > 0.1, raw_std, torch.ones_like(raw_std))  # [B, C_cov]
    thresh = torch.where(is_binary, torch.full_like(cont_thresh, 0.5), cont_thresh)
    std = torch.where(is_binary, torch.ones_like(cont_scale), cont_scale)
    if is_categorical is not None:
        thresh = torch.where(is_categorical, torch.zeros_like(thresh), thresh)
        std = torch.where(is_categorical, torch.ones_like(std), std)
    return thresh, std


_UPSTREAM_TARGET_COUPLING_KEYS: tuple[str, ...] = UPSTREAM_TARGET_COUPLING_KEYS


def _upstream_target_coupling_keys(meta: dict[str, Any]) -> list[str]:
    found: list[str] = []

    def _visit(node_meta: dict[str, Any]) -> None:
        for key in _UPSTREAM_TARGET_COUPLING_KEYS:
            if key in node_meta and key not in found:
                found.append(key)
        for key in node_meta.get("_upstream_coupling_keys", []):
            if key not in found:
                found.append(key)
        packed = node_meta.get("packed_mixtures")
        if isinstance(packed, dict):
            for entry in packed.values():
                if not isinstance(entry, dict):
                    continue
                fam_meta = entry.get("family_meta")
                if isinstance(fam_meta, dict):
                    for payload in fam_meta.values():
                        if isinstance(payload, dict):
                            _visit(payload)

    _visit(meta)
    return found


def _has_upstream_scm_dag(meta: dict[str, Any]) -> bool:
    return bool(_upstream_target_coupling_keys(meta))


def _evaluate_covariate_targets_vectorized(
    *,
    base_targets: torch.Tensor,
    confound_term: torch.Tensor,
    drivers: torch.Tensor,
    tgt_valid: torch.Tensor,
    cov_valid: torch.Tensor,
    is_binary: torch.Tensor,
    is_categorical: torch.Tensor | None = None,
    cat_embed: torch.Tensor | None = None,
    cat_max_classes: int = _DEFAULT_CAT_NUM_CLASSES_RANGE[1],
    known_future: torch.Tensor,
    future_cutoff: torch.Tensor,
    drv_thresh: torch.Tensor,
    drv_std: torch.Tensor,
    tgt_cap_base: torch.Tensor,
    tgt_safe_std: torch.Tensor,
    genuine_indices: list[int],
    genuine_indices_tensor: torch.Tensor | None = None,
    edge_mask: torch.Tensor,
    mode_ids: torch.Tensor,
    modes: tuple[str, ...],
    edge_weights: torch.Tensor,
    edge_lags: torch.Tensor,
    max_lag: int,
    edge_leads: torch.Tensor,
    use_lead: torch.Tensor,
    max_lead: int,
    closure_alpha: torch.Tensor,
    rebound_rho: torch.Tensor,
    rebound_frac: torch.Tensor,
    partner_positions: torch.Tensor,
    edge_chunk_size: int | None = None,
    multi_effect_mask: torch.Tensor | None = None,
    mode2_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized (optionally ``G``-chunked) structural target evaluation with zero host syncs.

    Returns:
        ``(targets_out [B, C_tgt, T], affected_tgt [B, C_tgt], effective_edge_mask [B, C_tgt, G])``.
    """
    batch_size, num_targets, total_len = base_targets.shape
    num_genuine = len(genuine_indices)
    device = base_targets.device

    if num_genuine == 0:
        out = torch.where(tgt_valid[:, :, None], base_targets + confound_term, torch.zeros_like(base_targets))
        affected = torch.zeros((batch_size, num_targets), dtype=torch.bool, device=device)
        eff_mask = torch.zeros((batch_size, num_targets, 0), dtype=torch.bool, device=device)
        return out, affected, eff_mask

    if (
        genuine_indices_tensor is not None
        and genuine_indices_tensor.device == device
        and genuine_indices_tensor.dtype == torch.int64
        and genuine_indices_tensor.shape == (num_genuine,)
    ):
        g_idx_t = genuine_indices_tensor
    else:
        g_idx_t = torch.tensor(genuine_indices, device=device, dtype=torch.int64)  # [G]
    # Keep full-G driver/stat views for cross-chunk pairwise_gate partner lookup.
    g_drivers = drivers[:, g_idx_t, :]  # [B, G, T]
    g_valid = cov_valid[:, g_idx_t]  # [B, G]
    g_bin = is_binary[:, g_idx_t]  # [B, G]
    g_cat = (
        is_categorical[:, g_idx_t]
        if is_categorical is not None
        else torch.zeros_like(g_bin)
    )  # [B, G]
    use_cat_lookup = cat_embed is not None
    g_kf = known_future[:, g_idx_t]  # [B, G]
    g_fc = future_cutoff[:, g_idx_t]  # [B, G]
    g_thresh = drv_thresh[:, g_idx_t]  # [B, G]
    g_std = drv_std[:, g_idx_t]  # [B, G]

    # Mask structural edges by valid target & covariate channels.
    active_all = edge_mask & tgt_valid[:, :, None] & g_valid[:, None, :]  # [B, C_tgt, G]
    t = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, None, :]  # [1, 1, 1, T]
    t_std = tgt_safe_std[:, :, None, None]  # [B, C_tgt, 1, 1]
    t_base = tgt_cap_base[:, :, None, None]  # [B, C_tgt, 1, 1]

    has_add = "additive_shift" in modes
    idx_add = modes.index("additive_shift") if has_add else -1
    has_closure = "multiplicative_closure" in modes
    idx_closure = modes.index("multiplicative_closure") if has_closure else -1
    has_rebound = "rebound" in modes
    idx_rebound = modes.index("rebound") if has_rebound else -1
    has_pairwise = "pairwise_gate" in modes
    idx_pairwise = modes.index("pairwise_gate") if has_pairwise else -1
    has_cap = "capacity_clip" in modes
    idx_cap = modes.index("capacity_clip") if has_cap else -1

    chunk_size = num_genuine if edge_chunk_size is None else min(edge_chunk_size, num_genuine)

    delta_additive = torch.zeros_like(base_targets)  # [B, C_tgt, T]
    delta_rebound = torch.zeros_like(base_targets)  # [B, C_tgt, T]
    delta_pairwise = torch.zeros_like(base_targets)  # [B, C_tgt, T]
    closure_mult = torch.ones_like(base_targets)  # [B, C_tgt, T]
    pos_ceil = torch.full_like(base_targets, float("inf")) if has_cap else None  # [B, C_tgt, T]
    neg_floor = torch.full_like(base_targets, float("-inf")) if has_cap else None  # [B, C_tgt, T]
    base_eff_mask = torch.zeros((batch_size, num_targets, num_genuine), dtype=torch.bool, device=device)
    partner_eff_counts = (
        torch.zeros((batch_size, num_targets, num_genuine), dtype=torch.int32, device=device)
        if has_pairwise
        else None
    )
    use_multi = multi_effect_mask is not None and mode2_ids is not None
    inv_sqrt2 = 0.7071067811865476
    additive_id_set = torch.tensor(
        [i for i, m in enumerate(modes) if m in _ADDITIVE_EFFECT_MODES],
        device=device,
        dtype=torch.int64,
    ) if use_multi else None

    for g_start in range(0, num_genuine, chunk_size):
        g_end = min(g_start + chunk_size, num_genuine)
        g_c = g_end - g_start
        g_sl = slice(g_start, g_end)

        active_c = active_all[:, :, g_sl]  # [B, C_tgt, g_c]
        active_4d = active_c[:, :, :, None]  # [B, C_tgt, g_c, 1]
        mode_ids_c = mode_ids[:, :, g_sl]  # [B, C_tgt, g_c]
        if use_multi:
            assert multi_effect_mask is not None and mode2_ids is not None and additive_id_set is not None
            multi_c = multi_effect_mask[:, :, g_sl] & active_c  # [B, C_tgt, g_c]
            mode2_c = mode2_ids[:, :, g_sl]  # [B, C_tgt, g_c]
            m1_add = (mode_ids_c[:, :, :, None] == additive_id_set[None, None, None, :]).any(dim=-1)
            m2_add = (mode2_c[:, :, :, None] == additive_id_set[None, None, None, :]).any(dim=-1)
            # Restrict 1/sqrt(2) scaling strictly to pairs of additive modes.
            add_scale_4d = torch.where(
                multi_c & m1_add & m2_add,
                torch.full_like(mode_ids_c, inv_sqrt2, dtype=torch.float32),
                torch.ones_like(mode_ids_c, dtype=torch.float32),
            )[:, :, :, None]  # [B, C_tgt, g_c, 1]
            multi_4d = multi_c[:, :, :, None]
        else:
            multi_c = None
            mode2_c = None
            add_scale_4d = None
            multi_4d = None
        w_4d = edge_weights[:, :, g_sl, None]  # [B, C_tgt, g_c, 1]
        lags_c = edge_lags[:, :, g_sl]  # [B, C_tgt, g_c]
        drv_c = g_drivers[:, g_sl, :]  # [B, g_c, T]
        bin_c = g_bin[:, g_sl]  # [B, g_c]
        cat_c = g_cat[:, g_sl]  # [B, g_c]
        kf_c = g_kf[:, g_sl]  # [B, g_c]
        fc_c = g_fc[:, g_sl]  # [B, g_c]
        thresh_c = g_thresh[:, g_sl]  # [B, g_c]
        std_c = g_std[:, g_sl]  # [B, g_c]

        # Vectorized causal lag gather scoped to chunk width g_c: [B, C_tgt, g_c, T].
        padded_c = F.pad(drv_c, (max_lag, 0))  # [B, g_c, T + max_lag]
        lag_idx = max_lag + t - lags_c[:, :, :, None]  # [B, C_tgt, g_c, T]
        padded_exp = padded_c[:, None, :, :].expand(batch_size, num_targets, g_c, total_len + max_lag)
        lagged = torch.gather(padded_exp, dim=-1, index=lag_idx)  # [B, C_tgt, g_c, T]
        lag_valid = (t - lags_c[:, :, :, None]) >= 0  # [B, C_tgt, g_c, T]

        if max_lead > 0:
            leads_c = edge_leads[:, :, g_sl]  # [B, C_tgt, g_c]
            use_lead_c = use_lead[:, :, g_sl]  # [B, C_tgt, g_c]
            future_idx = t + leads_c[:, :, :, None]  # [B, C_tgt, g_c, T]
            lead_valid = (
                use_lead_c[:, :, :, None]
                & kf_c[:, None, :, None]
                & (future_idx < fc_c[:, None, :, None])
                & (future_idx < total_len)
            )  # [B, C_tgt, g_c, T]
            safe_fidx = future_idx.clamp(min=0, max=total_len - 1)
            drv_exp = drv_c[:, None, :, :].expand(batch_size, num_targets, g_c, total_len)
            lead_val = torch.gather(drv_exp, dim=-1, index=safe_fidx)  # [B, C_tgt, g_c, T]
            eff_d = torch.where(use_lead_c[:, :, :, None], lead_val, lagged)  # [B, C_tgt, g_c, T]
            eff_valid = torch.where(use_lead_c[:, :, :, None], lead_valid, lag_valid)  # [B, C_tgt, g_c, T]
        else:
            eff_d = lagged
            eff_valid = lag_valid

        is_cat_4d = cat_c[:, None, :, None]
        eff_d_finite = torch.isfinite(eff_d)
        eff_valid = eff_valid & torch.where(is_cat_4d, torch.ones_like(eff_d_finite), eff_d_finite)
        eff_d_safe = torch.where(eff_valid | is_cat_4d, eff_d, torch.zeros_like(eff_d))
        std_4d = std_c[:, None, :, None]
        thresh_4d = thresh_c[:, None, :, None]
        raw_diff_d = eff_d_safe - thresh_4d
        cont_norm_d = torch.where(
            torch.isfinite(raw_diff_d),
            raw_diff_d / std_4d,
            (eff_d_safe / std_4d) - (thresh_4d / std_4d),
        )
        raw_norm = torch.where(bin_c[:, None, :, None], eff_d_safe, cont_norm_d)  # [B, C_tgt, g_c, T]
        if use_cat_lookup:
            assert cat_embed is not None
            safe_codes_c, _ = sanitize_category_codes(
                eff_d_safe, max_valid_code=cat_max_classes
            )  # [B, C_tgt, g_c, T]
            emb_c = cat_embed[:, :, g_sl, :]  # [B, C_tgt, g_c, K_max + 2]
            cat_norm_d = torch.gather(emb_c, dim=3, index=safe_codes_c)  # [B, C_tgt, g_c, T]
            raw_norm = torch.where(is_cat_4d, cat_norm_d, raw_norm)
        # Mechanism-neutral zero at invalid lead/lag positions avoids artificial endpoint spikes.
        norm_d = torch.where(eff_valid, raw_norm, torch.zeros_like(raw_norm))  # [B, C_tgt, g_c, T]

        if has_add:
            sel = active_4d & (
                (mode_ids_c[:, :, :, None] == idx_add)
                | (
                    (multi_4d & (mode2_c[:, :, :, None] == idx_add))
                    if (multi_4d is not None and mode2_c is not None)
                    else False
                )
            )  # [B, C_tgt, g_c, 1]
            eff_w = w_4d * add_scale_4d if add_scale_4d is not None else w_4d
            contrib = torch.where(sel & eff_valid, eff_w * t_std * norm_d, torch.zeros_like(norm_d))
            delta_additive = delta_additive + contrib.sum(dim=2)

        if has_closure:
            sel = active_4d & (
                (mode_ids_c[:, :, :, None] == idx_closure)
                | (
                    (multi_4d & (mode2_c[:, :, :, None] == idx_closure))
                    if (multi_4d is not None and mode2_c is not None)
                    else False
                )
            )
            gate_raw = torch.where(
                bin_c[:, None, :, None],
                eff_d.clamp(0.0, 1.0),
                torch.sigmoid(2.0 * norm_d),
            )
            gate = torch.where(eff_valid, gate_raw, torch.zeros_like(gate_raw))
            factor = torch.where(
                sel,
                1.0 - closure_alpha[:, :, g_sl, None] * gate,
                torch.ones_like(gate),
            )
            closure_mult = closure_mult * factor.prod(dim=2)

        if has_rebound:
            sel = active_4d & (
                (mode_ids_c[:, :, :, None] == idx_rebound)
                | (
                    (multi_4d & (mode2_c[:, :, :, None] == idx_rebound))
                    if (multi_4d is not None and mode2_c is not None)
                    else False
                )
            )
            pulse_raw = torch.where(bin_c[:, None, :, None], eff_d.clamp(min=0.0), F.relu(norm_d))
            pulse = torch.where(sel & eff_valid, pulse_raw, torch.zeros_like(pulse_raw))
            rho_4d = rebound_rho[:, :, g_sl, None]  # [B, C_tgt, g_c, 1]
            rf_4d = rebound_frac[:, :, g_sl, None]  # [B, C_tgt, g_c, 1]
            rec = blelloch_affine_scan(
                rho_4d.expand(batch_size, num_targets, g_c, total_len),
                pulse,
            )  # [B, C_tgt, g_c, T]
            rec_prev = _causal_shift_const(rec, 1)  # [B, C_tgt, g_c, T]
            eff_w = w_4d * add_scale_4d if add_scale_4d is not None else w_4d
            contrib = torch.where(
                sel,
                eff_w * t_std * (pulse - rf_4d * (1.0 - rho_4d) * rec_prev),
                torch.zeros_like(pulse),
            )
            delta_rebound = delta_rebound + contrib.sum(dim=2)

        if has_pairwise:
            assert partner_eff_counts is not None
            is_pair_primary = mode_ids_c == idx_pairwise  # [B, C_tgt, g_c]
            is_pair_secondary = (
                (multi_c & (mode2_c == idx_pairwise))
                if (multi_c is not None and mode2_c is not None)
                else torch.zeros_like(is_pair_primary)
            )
            is_pair_mode = is_pair_primary | is_pair_secondary  # [B, C_tgt, g_c]
            p_pos_c = partner_positions[:, g_sl]  # [B, g_c] global indices in [0, G)
            p_valid = torch.gather(g_valid, dim=1, index=p_pos_c)  # [B, g_c]
            g_ids = torch.arange(g_start, g_end, device=device, dtype=torch.int64)[None, :]  # [1, g_c]
            not_self = p_pos_c != g_ids  # [B, g_c]
            pair_active_3d = active_c & is_pair_mode & p_valid[:, None, :] & not_self[:, None, :]  # [B, C_tgt, g_c]
            sel = pair_active_3d[:, :, :, None]

            base_eff_mask[:, :, g_sl] = torch.where(
                is_pair_primary if multi_c is None else (is_pair_primary & ~multi_c),
                pair_active_3d,
                active_c,
            )
            partner_exp = p_pos_c[:, None, :].expand(batch_size, num_targets, g_c)
            partner_eff_counts.scatter_add_(
                dim=2, index=partner_exp, src=pair_active_3d.to(dtype=torch.int32)
            )

            gate_a_raw = torch.where(
                bin_c[:, None, :, None],
                eff_d.clamp(0.0, 1.0),
                torch.sigmoid(2.0 * norm_d),
            )
            gate_a = torch.where(eff_valid, gate_a_raw, torch.zeros_like(gate_a_raw))

            # Gather partner rows BEFORE padding/expanding so memory stays O(B * C_tgt * g_c * T).
            p_idx_3d = p_pos_c[:, :, None].expand(batch_size, g_c, total_len)  # [B, g_c, T]
            p_drivers = torch.gather(g_drivers, dim=1, index=p_idx_3d)  # [B, g_c, T]
            p_bin = torch.gather(g_bin, dim=1, index=p_pos_c)  # [B, g_c]
            p_cat = torch.gather(g_cat, dim=1, index=p_pos_c)  # [B, g_c]
            p_thresh = torch.gather(g_thresh, dim=1, index=p_pos_c)  # [B, g_c]
            p_std = torch.gather(g_std, dim=1, index=p_pos_c)  # [B, g_c]
            p_padded = F.pad(p_drivers, (max_lag, 0))  # [B, g_c, T + max_lag]
            p_exp = p_padded[:, None, :, :].expand(batch_size, num_targets, g_c, total_len + max_lag)
            eff_p = torch.gather(p_exp, dim=-1, index=lag_idx)  # [B, C_tgt, g_c, T]
            p_cat_4d = p_cat[:, None, :, None]
            eff_p_fin = torch.isfinite(eff_p)
            p_valid = lag_valid & torch.where(p_cat_4d, torch.ones_like(eff_p_fin), eff_p_fin)
            eff_p_safe = torch.where(p_valid | p_cat_4d, eff_p, torch.zeros_like(eff_p))
            p_std_4d = p_std[:, None, :, None]
            p_thresh_4d = p_thresh[:, None, :, None]
            raw_diff_p = eff_p_safe - p_thresh_4d
            cont_norm_p = torch.where(
                torch.isfinite(raw_diff_p),
                raw_diff_p / p_std_4d,
                (eff_p_safe / p_std_4d) - (p_thresh_4d / p_std_4d),
            )
            norm_p = torch.where(p_bin[:, None, :, None], eff_p_safe, cont_norm_p)
            if use_cat_lookup:
                assert cat_embed is not None
                safe_p_codes, _ = sanitize_category_codes(
                    eff_p_safe, max_valid_code=cat_max_classes
                )  # [B, C_tgt, g_c, T]
                p_pos_exp = p_pos_c[:, None, :, None].expand(
                    batch_size, num_targets, g_c, cat_embed.shape[3]
                )
                p_emb = torch.gather(cat_embed, dim=2, index=p_pos_exp)  # [B, C_tgt, g_c, K_max + 2]
                cat_norm_p = torch.gather(p_emb, dim=3, index=safe_p_codes)  # [B, C_tgt, g_c, T]
                norm_p = torch.where(p_cat_4d, cat_norm_p, norm_p)
            gate_b_raw = torch.where(
                p_bin[:, None, :, None],
                eff_p_safe.clamp(0.0, 1.0),
                torch.sigmoid(2.0 * norm_p),
            )
            gate_b = torch.where(p_valid, gate_b_raw, torch.zeros_like(gate_b_raw))
            eff_w = w_4d * add_scale_4d if add_scale_4d is not None else w_4d
            contrib = torch.where(sel, eff_w * t_std * (gate_a * gate_b), torch.zeros_like(gate_a))
            delta_pairwise = delta_pairwise + contrib.sum(dim=2)
        else:
            base_eff_mask[:, :, g_sl] = active_c

        if has_cap:
            assert pos_ceil is not None and neg_floor is not None
            sel = active_4d & (
                (mode_ids_c[:, :, :, None] == idx_cap)
                | (
                    (multi_4d & (mode2_c[:, :, :, None] == idx_cap))
                    if (multi_4d is not None and mode2_c is not None)
                    else False
                )
            ) & eff_valid
            pos_sel = sel & (w_4d >= 0.0)
            neg_sel = sel & (w_4d < 0.0)
            cap_hi = t_base + t_std * (0.25 + 1.25 * torch.sigmoid(norm_d))
            cap_lo = t_base - t_std * (0.25 + 1.25 * torch.sigmoid(-norm_d))
            pos_ceil_c = torch.where(
                pos_sel, cap_hi, torch.full_like(cap_hi, float("inf"))
            ).amin(dim=2)
            neg_floor_c = torch.where(
                neg_sel, cap_lo, torch.full_like(cap_lo, float("-inf"))
            ).amax(dim=2)
            pos_ceil = torch.minimum(pos_ceil, pos_ceil_c)
            neg_floor = torch.maximum(neg_floor, neg_floor_c)

    delta_add = delta_additive + delta_rebound + delta_pairwise
    out = (base_targets + confound_term + delta_add) * closure_mult  # [B, C_tgt, T]
    if has_cap:
        assert pos_ceil is not None and neg_floor is not None
        out = torch.minimum(out, pos_ceil)
        out = torch.maximum(out, neg_floor)

    out = torch.where(tgt_valid[:, :, None], out, torch.zeros_like(out))
    effective_edge_mask = (
        base_eff_mask | (partner_eff_counts > 0)
        if partner_eff_counts is not None
        else base_eff_mask
    )  # [B, C_tgt, G]
    affected_tgt = active_all.any(dim=2)  # [B, C_tgt]
    return out, affected_tgt, effective_edge_mask


class CovariateEffectsNode(ProcessNode):
    """Unified causal covariate-to-target operator with exact ``do(channel)`` semantics.

    Combines ``targets [B, C_tgt, H + L]`` and ``covariates [B, C_cov, H + L]``
    into ``[B, C_tgt + C_cov, H + L]`` with unified ``ChannelContract``:
    - supports ``additive_shift``, ``multiplicative_closure``, ``capacity_clip``,
      ``rebound`` (area-normalized causal decay via ``blelloch_affine_scan``),
      and ``pairwise_gate``;
    - restricts anticipation ``lead`` effects strictly to
      ``known_future_mask=True`` covariates within ``future_cutoff`` (with
      mechanism-neutral values outside valid bounds);
    - uses analytical per-family scales (or safe prefix-``H`` scales without
      near-zero ``1e-4`` blowup), frozen under interventions;
    - propagates structural interventions in topological order
      ``indirect_cause -> intermediate -> target -> consequence`` while
      preserving non-descendants bit-identically (``0.0`` diff under
      ``do(independent_decoy)``). Note: ``t_start``/``t_end`` use pre-crop
      ``[0, H + L)`` coordinates; ``do(target)`` fails fast if an upstream
      ``CausalLaggedSCMNode`` already coupled targets. When multiple
      ``pairwise_gate`` edges reference the same partner driver,
      ``effective_edge_mask`` accumulates partner activity via OR (rather than
      overwriting with the last edge).
    """

    def __init__(
        self,
        *,
        history_len: int,
        modes: Sequence[str] = SUPPORTED_EFFECT_MODES,
        edge_prob: float = 0.6,
        ensure_genuine_connected: bool = True,
        min_lag: int = 0,
        max_lag: int = 8,
        enable_lead: bool = True,
        lead_prob: float = 0.35,
        max_lead: int = 6,
        weight_range: tuple[float, float] = (0.35, 1.0),
        closure_alpha_range: tuple[float, float] = (0.25, 0.8),
        rebound_rho_range: tuple[float, float] = (0.55, 0.92),
        rebound_frac_range: tuple[float, float] = (0.35, 0.85),
        multi_effect_prob: float = 0.0,
        target_forecast_proxy_prob: float = 0.0,
        edge_chunk_size: int | None = None,
        validate_history_budget: bool = True,
        target_key: str = "latent",
        target_contract_key: str | None = "channel_contract",
        covariate_key: str = "covariates",
        covariate_contract_key: str = "covariate_contract",
        link_state_key: str = "_covariate_link_state",
        out_key: str = "latent",
        contract_out_key: str = "channel_contract",
        node_name: str = "CovariateEffectsNode",
    ) -> None:
        super().__init__()
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 1:
            raise ValueError(f"history_len must be a positive int, got {history_len!r}.")
        mode_tuple = tuple(modes)
        validate_unique_names(
            mode_tuple, allowed=SUPPORTED_EFFECT_MODES, context="CovariateEffectsNode"
        )
        if not (0.0 < float(edge_prob) <= 1.0):
            raise ValueError(f"edge_prob must lie in (0, 1], got {edge_prob}.")
        if min_lag < 0 or max_lag < min_lag:
            raise ValueError(f"Require 0 <= min_lag <= max_lag, got ({min_lag}, {max_lag}).")
        if not (0.0 <= float(lead_prob) <= 1.0):
            raise ValueError(f"lead_prob must lie in [0, 1], got {lead_prob}.")
        if max_lead < 0:
            raise ValueError(f"max_lead must be non-negative, got {max_lead}.")
        c_lo, c_hi = validate_range(closure_alpha_range, name="closure_alpha_range", positive=True)
        if c_hi >= 1.0:
            raise ValueError(f"closure_alpha_range high must be < 1.0, got {c_hi}.")
        r_lo, r_hi = validate_range(rebound_rho_range, name="rebound_rho_range", positive=True)
        if r_hi >= 1.0:
            raise ValueError(f"rebound_rho_range high must be < 1.0, got {r_hi}.")
        rf_lo, rf_hi = validate_range(rebound_frac_range, name="rebound_frac_range", positive=True)
        if edge_chunk_size is not None:
            if isinstance(edge_chunk_size, bool) or not isinstance(edge_chunk_size, int):
                raise TypeError(
                    f"edge_chunk_size must be a positive int or None, got {type(edge_chunk_size).__name__}."
                )
            if edge_chunk_size < 1:
                raise ValueError(f"edge_chunk_size must be >= 1, got {edge_chunk_size}.")

        self.history_len = history_len
        self.modes = mode_tuple
        self.edge_prob = float(edge_prob)
        self.ensure_genuine_connected = bool(ensure_genuine_connected)
        self.min_lag = int(min_lag)
        self.max_lag = int(max_lag)
        self.enable_lead = bool(enable_lead)
        self.lead_prob = float(lead_prob)
        self.max_lead = int(max_lead)
        self.weight_range = validate_range(weight_range, name="weight_range", positive=True)
        self.closure_alpha_range = (c_lo, c_hi)
        self.rebound_rho_range = (r_lo, r_hi)
        if not (0.0 <= float(multi_effect_prob) <= 1.0):
            raise ValueError(
                f"multi_effect_prob must lie in [0, 1], got {multi_effect_prob}."
            )
        if float(multi_effect_prob) > 0.0 and len(mode_tuple) < 2:
            raise ValueError(
                "multi_effect_prob > 0 requires at least 2 distinct modes in CovariateEffectsNode."
            )
        if not (0.0 <= float(target_forecast_proxy_prob) <= 1.0):
            raise ValueError(
                f"target_forecast_proxy_prob must lie in [0, 1], got {target_forecast_proxy_prob}."
            )
        self.rebound_frac_range = (rf_lo, rf_hi)
        self.multi_effect_prob = float(multi_effect_prob)
        self.target_forecast_proxy_prob = float(target_forecast_proxy_prob)
        self.edge_chunk_size = edge_chunk_size
        self.validate_history_budget = bool(validate_history_budget)
        self.target_key = target_key
        self.target_contract_key = target_contract_key
        self.covariate_key = covariate_key
        self.covariate_contract_key = covariate_contract_key
        self.link_state_key = link_state_key
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name
        # Internal device-local cache keeps static [G] indices outside batch-sliced state.
        self._genuine_idx_cache: dict[tuple[tuple[int, ...], str, int | None], torch.Tensor] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_genuine_idx_cache"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if not hasattr(self, "_genuine_idx_cache") or not isinstance(
            self._genuine_idx_cache, dict
        ):
            self._genuine_idx_cache = {}

    def _get_genuine_indices_tensor(
        self, genuine_indices: list[int], device: torch.device
    ) -> torch.Tensor:
        if not hasattr(self, "_genuine_idx_cache"):
            self._genuine_idx_cache = {}
        key = (tuple(genuine_indices), device.type, device.index)
        cached = self._genuine_idx_cache.get(key)
        if cached is None:
            cached = torch.tensor(genuine_indices, device=device, dtype=torch.int64)
            self._genuine_idx_cache[key] = cached
        return cached

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply unified causal covariate effects and handle structural interventions."""
        self._record_seed(state, rng)
        if self.target_key not in state.data:
            raise ValueError(f"{self.node_name} requires '{self.target_key}' in state.data.")
        if self.covariate_key not in state.data:
            raise ValueError(f"{self.node_name} requires '{self.covariate_key}' in state.data.")
        if self.covariate_contract_key not in state.data:
            raise ValueError(
                f"{self.node_name} requires '{self.covariate_contract_key}' in state.data."
            )

        base_targets = state.data[self.target_key]  # [B, C_tgt, H + L]
        cov_fact = state.data[self.covariate_key]  # [B, C_cov, H + L]
        cov_contract = state.data[self.covariate_contract_key]
        if not isinstance(cov_contract, ChannelContract):
            raise TypeError(
                f"{self.node_name} expects '{self.covariate_contract_key}' to be a ChannelContract."
            )
        cov_contract.validate_for_signal(cov_fact, name=self.node_name)
        from .graph import resolve_contract_with_fq_authority

        cov_contract = resolve_contract_with_fq_authority(
            cov_contract,
            contract_key=self.covariate_contract_key,
            meta=state.meta,
            data=state.data,
            expected_signal=cov_fact,
        )

        batch_size, num_targets, total_len = base_targets.shape
        num_cov = int(cov_fact.shape[1])
        device = base_targets.device
        if cov_fact.shape[0] != batch_size or cov_fact.shape[2] != total_len:
            raise ValueError(
                f"{self.node_name} target shape {tuple(base_targets.shape)} incompatible "
                f"with covariate shape {tuple(cov_fact.shape)}."
            )
        if total_len <= self.history_len:
            raise ValueError(
                f"{self.node_name} signal length {total_len} must exceed history_len={self.history_len}."
            )

        if self.target_contract_key is not None and self.target_contract_key in state.data:
            tgt_contract = state.data[self.target_contract_key]
            if not isinstance(tgt_contract, ChannelContract):
                raise TypeError(
                    f"{self.node_name} expects '{self.target_contract_key}' to be a ChannelContract."
                )
            tgt_contract.validate_for_signal(base_targets, name=self.node_name)
            tgt_contract = resolve_contract_with_fq_authority(
                tgt_contract,
                contract_key=self.target_contract_key,
                meta=state.meta,
                data=state.data,
                expected_signal=base_targets,
            )
        else:
            tgt_contract = ChannelContract._construct_unchecked(
                channel_mask=torch.ones((batch_size, num_targets), dtype=torch.bool, device=device),
                target_mask=torch.ones((batch_size, num_targets), dtype=torch.bool, device=device),
                known_future_mask=torch.zeros((batch_size, num_targets), dtype=torch.bool, device=device),
                is_binary=torch.zeros((batch_size, num_targets), dtype=torch.bool, device=device),
                obs_mask=torch.ones((batch_size, num_targets, total_len), dtype=torch.bool, device=device),
                origin=cov_contract.origin,
                future_cutoff=cov_contract.origin[:, None].expand(batch_size, num_targets),
                is_categorical=torch.zeros((batch_size, num_targets), dtype=torch.bool, device=device),
            )

        # Enforce consistent shared origin when both contracts exist.
        if not torch.equal(tgt_contract.origin, cov_contract.origin):
            raise ValueError(
                f"{self.node_name} target origin does not match covariate origin."
            )

        ls_by_key = state.meta.get("_covariate_link_state_by_key")
        src_map_eff = state.meta.get("_signal_source_id", {})
        cur_ls_src = src_map_eff.get(self.covariate_key) if isinstance(src_map_eff, dict) else None
        cand_ls = state.data.get(self.link_state_key)
        meta_ls_has_key = isinstance(ls_by_key, dict) and self.covariate_key in ls_by_key
        meta_ls_val = ls_by_key[self.covariate_key] if meta_ls_has_key else None
        if (
            meta_ls_has_key
            and isinstance(meta_ls_val, dict)
            and meta_ls_val.get("__incompatible_roles__")
        ):
            raise ValueError(
                f"{self.node_name} cannot consume '{self.covariate_key}': active upstream branches "
                "have incompatible covariate structural role layouts."
            )
        if (
            meta_ls_has_key
            and isinstance(meta_ls_val, dict)
            and bool(meta_ls_val.get("_prefer_keyed_over_legacy"))
        ) or (
            self.link_state_key == "_covariate_link_state"
            and meta_ls_has_key
            and meta_ls_val is None
        ):
            link_state: dict[str, Any] | None = meta_ls_val
        elif (
            isinstance(cand_ls, dict)
            and cand_ls.get("out_key") in (None, self.covariate_key)
            and (
                not isinstance(meta_ls_val, dict)
                or "source_id" not in meta_ls_val
                or "source_id" not in cand_ls
                or int(meta_ls_val["source_id"]) == int(cand_ls["source_id"])
            )
            and (
                not isinstance(cand_ls.get("exact_mask"), torch.Tensor)
                or cand_ls["exact_mask"].shape[0] == batch_size
            )
        ):
            link_state = cand_ls
        elif meta_ls_has_key:
            link_state = meta_ls_val
        elif (
            self.link_state_key == "_covariate_link_state"
            and isinstance(cand_ls, dict)
            and cand_ls.get("out_key") is not None
            and cand_ls.get("out_key") != self.covariate_key
        ):
            link_state = None
        else:
            link_state = cand_ls
        resolved_drv_meta: dict[str, Any] = {}
        if link_state is not None:
            genuine_indices = list(link_state["genuine_indices"])
            conseq_indices = list(link_state["consequence_indices"])
            indirect_specs = list(link_state["indirect_specs"])
            indirect_max_lag = int(link_state["indirect_max_lag"])
            intermediate_base = dict(link_state["intermediate_base"])
            confounder_u = link_state["confounder_u"]
            proxy_target_weights = link_state["proxy_target_weights"]
            conseq_base = link_state["consequence_base"]
            conseq_lags = link_state["consequence_lags"]
            conseq_weights = link_state["consequence_weights"]
            conseq_max_lag = int(link_state["consequence_max_lag"])
            drv_fam_names = list(link_state["driver_family_names"])
            drv_fam_ids = link_state["driver_family_ids"]
            exact_mask = link_state["exact_mask"]
            if (
                (
                    "source_id" in link_state
                    and cur_ls_src is not None
                    and int(link_state["source_id"]) != int(cur_ls_src)
                )
                or not isinstance(exact_mask, torch.Tensor)
                or exact_mask.shape != (batch_size, num_cov)
                or (isinstance(drv_fam_ids, torch.Tensor) and drv_fam_ids.shape != (batch_size, num_cov))
                or (isinstance(conseq_weights, torch.Tensor) and conseq_weights.shape[2] != num_targets)
                or (
                    isinstance(proxy_target_weights, torch.Tensor)
                    and proxy_target_weights.shape != (batch_size, num_targets)
                )
            ):
                raise ValueError(
                    f"{self.node_name} stale or incompatible '{self.link_state_key}' metadata "
                    f"for targets={num_targets}, covariates={num_cov}."
                )
            analytical_scales: torch.Tensor | None = link_state.get("driver_scales")
            has_explicit_cat_max = "cat_max_classes" in link_state
            cat_max_classes = int(
                link_state.get("cat_max_classes", _DEFAULT_CAT_NUM_CLASSES_RANGE[1])
            )
            proxy_indices = list(link_state.get("proxy_indices", []))
            indirect_indices = list(link_state.get("indirect_indices", []))
            calendar_indices = list(link_state.get("calendar_indices", []))
            resolved_drv_meta = {
                "out_key": self.out_key,
                "exact_mask": exact_mask,
                "driver_family_ids": drv_fam_ids,
                "driver_family_names": drv_fam_names,
                "driver_scales": analytical_scales,
                "calendar_periods": link_state.get("calendar_periods"),
                "cat_max_classes": cat_max_classes,
            }
            if "source_id" in link_state:
                resolved_drv_meta["source_id"] = link_state["source_id"]
        else:
            genuine_indices = list(range(num_cov))
            conseq_indices = []
            indirect_specs = []
            indirect_max_lag = 0
            intermediate_base = {}
            confounder_u = None
            proxy_target_weights = None
            conseq_base = None
            conseq_lags = None
            conseq_weights = None
            conseq_max_lag = 0
            dm_by_key = state.meta.get("_covariate_driver_meta_by_key")
            if isinstance(dm_by_key, dict) and self.covariate_key in dm_by_key:
                drv_meta = dm_by_key[self.covariate_key]
            else:
                cand_dm = state.data.get("_covariate_driver_meta", {})
                if (
                    isinstance(cand_dm, dict)
                    and cand_dm.get("out_key") not in (None, self.covariate_key)
                ):
                    drv_meta = {}
                else:
                    drv_meta = cand_dm if isinstance(cand_dm, dict) else {}
            drv_fam_names = list(drv_meta.get("driver_family_names", []))
            drv_fam_ids = drv_meta.get("driver_family_ids")
            exact_mask = drv_meta.get(
                "exact_mask",
                torch.zeros((batch_size, num_cov), dtype=torch.bool, device=device),
            )
            analytical_scales = drv_meta.get("driver_scales")
            if (
                (
                    "source_id" in drv_meta
                    and cur_ls_src is not None
                    and int(drv_meta["source_id"]) != int(cur_ls_src)
                )
                or not isinstance(exact_mask, torch.Tensor)
                or exact_mask.shape != (batch_size, num_cov)
                or (isinstance(drv_fam_ids, torch.Tensor) and drv_fam_ids.shape != (batch_size, num_cov))
                or (
                    isinstance(analytical_scales, torch.Tensor)
                    and analytical_scales.shape != (batch_size, num_cov)
                )
            ):
                raise ValueError(
                    f"{self.node_name} stale or incompatible '_covariate_driver_meta' metadata "
                    f"for covariate_key='{self.covariate_key}', covariates={num_cov}."
                )
            has_explicit_cat_max = "cat_max_classes" in drv_meta
            cat_max_classes = int(
                drv_meta.get("cat_max_classes", _DEFAULT_CAT_NUM_CLASSES_RANGE[1])
            )
            proxy_indices = []
            indirect_indices = []
            calendar_indices = []
            resolved_drv_meta = dict(drv_meta)
            resolved_drv_meta["out_key"] = self.out_key
            resolved_drv_meta["exact_mask"] = exact_mask
            resolved_drv_meta["driver_family_names"] = drv_fam_names
            resolved_drv_meta["driver_family_ids"] = drv_fam_ids
            resolved_drv_meta["driver_scales"] = analytical_scales

        cal_ex_by_key_eff = state.meta.get("_calendar_exempt_cov_mask_by_key")
        fx_cov_map = state.meta.get("_effects_forecast_meta_by_key")
        fx_cov_entry = (
            fx_cov_map.get(self.covariate_key)
            if (isinstance(fx_cov_map, dict) and isinstance(fx_cov_map.get(self.covariate_key), dict))
            else None
        )
        tok_map_eff = state.meta.get("_signal_source_tokens", {})
        cur_cov_toks = (
            sorted(set(tok_map_eff[self.covariate_key]))
            if (isinstance(tok_map_eff, dict) and self.covariate_key in tok_map_eff)
            else None
        )
        if fx_cov_entry is not None and (
            (
                "source_tokens" in fx_cov_entry
                and cur_cov_toks is not None
                and sorted(set(fx_cov_entry["source_tokens"])) != cur_cov_toks
            )
            or (
                "source_id" in fx_cov_entry
                and cur_ls_src is not None
                and int(fx_cov_entry["source_id"]) != int(cur_ls_src)
            )
        ):
            fx_cov_entry = None
        cal_ex_val = (
            cal_ex_by_key_eff.get(self.covariate_key)
            if isinstance(cal_ex_by_key_eff, dict)
            else None
        )
        cal_ex_from_key_map = isinstance(cal_ex_val, torch.Tensor)
        if cal_ex_from_key_map:
            cal_exempt_cov_raw = cal_ex_val
        elif (
            fx_cov_entry is not None
            and isinstance(fx_cov_entry.get("always_exempt"), torch.Tensor)
            and fx_cov_entry["always_exempt"].shape == (batch_size, num_cov)
        ):
            cal_exempt_cov_raw = fx_cov_entry["always_exempt"]
        elif state.meta.get("_calendar_exempt_cov_mask_out_key") == self.covariate_key:
            cal_exempt_cov_raw = state.data.get("_calendar_exempt_cov_mask")
        else:
            cal_exempt_cov_raw = None
        cal_exempt_work = cal_exempt_cov_raw
        # Preserve calendar causal role and intervention protection across renamed/wrapped covariates (H1, M1).
        # Promote only universally-calendar columns into batch-global calendar_indices; mask mixed rows per row.
        cal_exempt_bool: torch.Tensor | None = None
        if isinstance(cal_exempt_work, torch.Tensor) and cal_exempt_work.shape == (batch_size, num_cov):
            cal_exempt_bool = cal_exempt_work.to(device=device, dtype=torch.bool)
            cal_col_all = cal_exempt_bool.all(dim=0)
            inferred_cal = [int(c) for c in cal_col_all.nonzero(as_tuple=False).flatten().tolist()]
            if inferred_cal:
                calendar_indices = sorted(set(calendar_indices) | set(inferred_cal))
                cal_inf_set = set(inferred_cal)
                genuine_indices = [i for i in genuine_indices if i not in cal_inf_set]

        if self.validate_history_budget:
            req_hist = indirect_max_lag + self.max_lag + conseq_max_lag
            if self.history_len < req_hist:
                raise ValueError(
                    f"{self.node_name} history_len={self.history_len} is smaller than "
                    f"maximum summed causal path ({indirect_max_lag} + {self.max_lag} + "
                    f"{conseq_max_lag} = {req_hist}). Increase history_len or disable "
                    f"validate_history_budget explicitly."
                )

        # Hard ban invariant check: consequence channels must never be known_future.
        if conseq_indices and bool(cov_contract.known_future_mask[:, conseq_indices].any().item()):
            raise ValueError(
                "Consequence covariate channels MUST NOT have known_future_mask=True."
            )

        # Unconditional parameter sampling (identical RNG stream with or without interventions).
        num_genuine = len(genuine_indices)
        confound_term = torch.zeros_like(base_targets)
        target_confounded = torch.zeros((batch_size, num_targets), dtype=torch.bool, device=device)
        if confounder_u is not None:
            if proxy_target_weights is None:
                raw_pw = torch.randn((batch_size, num_targets), generator=rng, device=device) * 0.6
                sign_pt = torch.where(raw_pw >= 0.0, 1.0, -1.0)
                proxy_target_weights = sign_pt * raw_pw.abs().clamp(min=0.35, max=1.0)
            masked_pw = torch.where(
                tgt_contract.channel_mask, proxy_target_weights, torch.zeros_like(proxy_target_weights)
            )
            confound_term = masked_pw[:, :, None] * confounder_u  # [B, C_tgt, T]
            target_confounded = masked_pw != 0.0

        if num_genuine > 0:
            edge_mask = (
                torch.rand((batch_size, num_targets, num_genuine), generator=rng, device=device)
                < self.edge_prob
            )  # [B, C_tgt, n_gen]
            if self.ensure_genuine_connected:
                tgt_valid_f = tgt_contract.channel_mask  # [B, C_tgt]
                tgt_has_active = tgt_valid_f.any(dim=1, keepdim=True)  # [B, 1]
                tgt_scores = torch.rand(
                    (batch_size, num_targets, num_genuine), generator=rng, device=device
                )  # [B, C_tgt, G]
                masked_tgt_scores = torch.where(
                    tgt_valid_f[:, :, None],
                    tgt_scores,
                    torch.full_like(tgt_scores, -1.0),
                )  # [B, C_tgt, G]
                forced_tgt = masked_tgt_scores.argmax(dim=1)  # [B, G]
                forced_mask = (
                    F.one_hot(forced_tgt, num_classes=num_targets)
                    .permute(0, 2, 1)
                    .to(dtype=torch.bool)
                    & tgt_has_active[:, :, None]
                )  # [B, C_tgt, G]
                edge_mask = edge_mask | forced_mask
            edge_mask = (
                edge_mask
                & tgt_contract.channel_mask[:, :, None]
                & cov_contract.channel_mask[:, None, genuine_indices]
            )
            if cal_exempt_bool is not None:
                edge_mask = edge_mask & ~cal_exempt_bool[:, None, genuine_indices]

            cov_eff_valid = (
                cov_contract.channel_mask & ~cal_exempt_bool
                if cal_exempt_bool is not None
                else cov_contract.channel_mask
            )
            has_pairwise = "pairwise_gate" in self.modes
            non_pair_indices = [i for i, m in enumerate(self.modes) if m != "pairwise_gate"]
            active_gen_counts = cov_eff_valid[:, genuine_indices].sum(dim=1)  # [B]
            if has_pairwise and not non_pair_indices:
                if num_genuine < 2 or bool((active_gen_counts < 2).any().item()):
                    raise ValueError(
                        "CovariateEffectsNode(modes=('pairwise_gate',)) requires at least "
                        "2 active genuine_driver channels per row."
                    )
            raw_mode_ids = torch.randint(
                0,
                len(self.modes),
                (batch_size, num_targets, num_genuine),
                generator=rng,
                device=device,
                dtype=torch.int64,
            )  # [B, C_tgt, n_gen]
            if has_pairwise and non_pair_indices:
                non_pair_table = torch.tensor(
                    non_pair_indices, device=device, dtype=torch.int64
                )  # [M_alt]
                alt_pick = torch.randint(
                    0,
                    len(non_pair_indices),
                    (batch_size, num_targets, num_genuine),
                    generator=rng,
                    device=device,
                    dtype=torch.int64,
                )  # [B, C_tgt, n_gen]
                alt_mode_ids = non_pair_table[alt_pick]  # [B, C_tgt, n_gen]
                mode_ids = torch.where(
                    (active_gen_counts < 2)[:, None, None],
                    alt_mode_ids,
                    raw_mode_ids,
                )  # [B, C_tgt, n_gen]
            else:
                mode_ids = raw_mode_ids
            w_mag = sample_uniform_range(
                self.weight_range, (batch_size, num_targets, num_genuine), rng=rng, device=device
            )
            w_sign = torch.where(
                torch.rand((batch_size, num_targets, num_genuine), generator=rng, device=device) < 0.5,
                -torch.ones((1,), device=device),
                torch.ones((1,), device=device),
            )
            edge_weights = (w_sign * w_mag) / math.sqrt(float(max(1, num_genuine)))  # [B, C_tgt, n_gen]
            edge_lags = torch.randint(
                self.min_lag,
                self.max_lag + 1,
                (batch_size, num_targets, num_genuine),
                generator=rng,
                device=device,
                dtype=torch.int64,
            )  # [B, C_tgt, n_gen]
            if self.enable_lead and self.max_lead > 0:
                edge_leads = torch.randint(
                    1,
                    self.max_lead + 1,
                    (batch_size, num_targets, num_genuine),
                    generator=rng,
                    device=device,
                    dtype=torch.int64,
                )
                gen_kf = cov_contract.known_future_mask[:, genuine_indices]  # [B, n_gen]
                use_lead = gen_kf[:, None, :] & (
                    torch.rand((batch_size, num_targets, num_genuine), generator=rng, device=device)
                    < self.lead_prob
                )  # [B, C_tgt, n_gen]
            else:
                edge_leads = torch.zeros(
                    (batch_size, num_targets, num_genuine), dtype=torch.int64, device=device
                )
                use_lead = torch.zeros(
                    (batch_size, num_targets, num_genuine), dtype=torch.bool, device=device
                )

            closure_alpha = sample_uniform_range(
                self.closure_alpha_range, (batch_size, num_targets, num_genuine), rng=rng, device=device
            )
            rebound_rho = sample_uniform_range(
                self.rebound_rho_range, (batch_size, num_targets, num_genuine), rng=rng, device=device
            )
            rebound_frac = sample_uniform_range(
                self.rebound_frac_range, (batch_size, num_targets, num_genuine), rng=rng, device=device
            )
            gen_valid = (
                cov_contract.channel_mask[:, genuine_indices] & ~cal_exempt_bool[:, genuine_indices]
                if cal_exempt_bool is not None
                else cov_contract.channel_mask[:, genuine_indices]
            )  # [B, G]
            g_arange = torch.arange(num_genuine, device=device, dtype=torch.int64)[None, :].expand(
                batch_size, num_genuine
            )  # [B, G]
            sort_key = torch.where(gen_valid, g_arange, g_arange + num_genuine)  # [B, G]
            active_order = torch.argsort(sort_key, dim=1)  # [B, G]
            pos_in_active = torch.empty_like(active_order)  # [B, G]
            pos_in_active.scatter_(dim=1, index=active_order, src=g_arange)
            next_pos = (pos_in_active + 1) % active_gen_counts.clamp(min=1)[:, None]  # [B, G]
            cyclic_partner = torch.gather(active_order, dim=1, index=next_pos)  # [B, G]
            partner_positions = torch.where(
                gen_valid & (active_gen_counts >= 2)[:, None],
                cyclic_partner,
                g_arange,
            )  # [B, G]
            partner_row0 = partner_positions[0].tolist()
            partner_indices = {
                genuine_indices[g_pos]: genuine_indices[partner_row0[g_pos]]
                for g_pos in range(num_genuine)
            }
            partner_indices_by_row = torch.tensor(
                genuine_indices, device=device, dtype=torch.int64
            )[partner_positions]  # [B, G]
        else:
            edge_mask = torch.zeros((batch_size, num_targets, 0), dtype=torch.bool, device=device)
            mode_ids = torch.zeros((batch_size, num_targets, 0), dtype=torch.int64, device=device)
            edge_weights = torch.zeros((batch_size, num_targets, 0), dtype=torch.float32, device=device)
            edge_lags = torch.zeros((batch_size, num_targets, 0), dtype=torch.int64, device=device)
            edge_leads = torch.zeros((batch_size, num_targets, 0), dtype=torch.int64, device=device)
            use_lead = torch.zeros((batch_size, num_targets, 0), dtype=torch.bool, device=device)
            closure_alpha = torch.zeros((batch_size, num_targets, 0), dtype=torch.float32, device=device)
            rebound_rho = torch.zeros((batch_size, num_targets, 0), dtype=torch.float32, device=device)
            rebound_frac = torch.zeros((batch_size, num_targets, 0), dtype=torch.float32, device=device)
            partner_positions = torch.zeros((batch_size, 0), dtype=torch.int64, device=device)
            partner_indices = {}
            partner_indices_by_row = torch.zeros((batch_size, 0), dtype=torch.int64, device=device)

        if conseq_indices and conseq_base is not None and (conseq_lags is None or conseq_weights is None):
            n_conseq = len(conseq_indices)
            c_bounds = link_state.get("consequence_lag_bounds") if isinstance(link_state, dict) else None
            if isinstance(c_bounds, torch.Tensor) and c_bounds.shape == (batch_size, 2):
                lo_b = c_bounds[:, 0].to(device=device, dtype=torch.int64)
                hi_b = c_bounds[:, 1].to(device=device, dtype=torch.int64)
                if bool((lo_b == lo_b[0]).all().item() and (hi_b == hi_b[0]).all().item()):
                    lo0 = int(lo_b[0].item())
                    hi0 = int(hi_b[0].item())
                    conseq_lags = torch.randint(
                        lo0,
                        max(lo0 + 1, hi0 + 1),
                        (batch_size, n_conseq, num_targets),
                        generator=rng,
                        device=device,
                        dtype=torch.int64,
                    )
                else:
                    span_b = (hi_b - lo_b + 1).clamp(min=1)
                    u_c = torch.rand(
                        (batch_size, n_conseq, num_targets),
                        generator=rng,
                        device=device,
                        dtype=torch.float64,
                    )
                    raw_c = lo_b[:, None, None] + torch.floor(
                        u_c * span_b[:, None, None].to(torch.float64)
                    ).to(torch.int64)
                    conseq_lags = torch.minimum(torch.maximum(raw_c, lo_b[:, None, None]), hi_b[:, None, None])
            else:
                conseq_lags = torch.randint(
                    1,
                    max(2, conseq_max_lag + 1),
                    (batch_size, n_conseq, num_targets),
                    generator=rng,
                    device=device,
                    dtype=torch.int64,
                )
            c_w_bounds = link_state.get("consequence_weight_bounds") if isinstance(link_state, dict) else None
            if isinstance(c_w_bounds, torch.Tensor) and c_w_bounds.shape == (batch_size, 2):
                w_lo = c_w_bounds[:, 0].to(device=device, dtype=torch.float64)
                w_hi = c_w_bounds[:, 1].to(device=device, dtype=torch.float64)
                # Homogeneous fixed bounds follow sample_uniform_range constant semantics (no RNG draw);
                # default (0.5, 1.0) keeps legacy float32 draw while other non-degenerate ranges sample in float64.
                if bool((w_lo == w_lo[0]).all().item() and (w_hi == w_hi[0]).all().item()):
                    lo0_w = float(w_lo[0].item())
                    hi0_w = float(w_hi[0].item())
                    if lo0_w == hi0_w:
                        c_mag = torch.full(
                            (batch_size, n_conseq, num_targets), lo0_w, dtype=torch.float32, device=device
                        )
                    elif lo0_w == 0.5 and hi0_w == 1.0:
                        c_mag = sample_uniform_range(
                            (0.5, 1.0), (batch_size, n_conseq, num_targets), rng=rng, device=device
                        )
                    else:
                        u_w = torch.rand(
                            (batch_size, n_conseq, num_targets),
                            generator=rng,
                            device=device,
                            dtype=torch.float64,
                        )
                        c_mag = (w_lo[0] + u_w * (w_hi[0] - w_lo[0])).to(dtype=torch.float32)
                else:
                    u_w = torch.rand(
                        (batch_size, n_conseq, num_targets),
                        generator=rng,
                        device=device,
                        dtype=torch.float64,
                    )
                    c_mag = (w_lo[:, None, None] + u_w * (w_hi - w_lo)[:, None, None]).to(dtype=torch.float32)
            else:
                c_mag = sample_uniform_range(
                    (0.5, 1.0), (batch_size, n_conseq, num_targets), rng=rng, device=device
                )
            c_sign = torch.where(
                torch.rand((batch_size, n_conseq, num_targets), generator=rng, device=device) < 0.5,
                -torch.ones((1,), device=device),
                torch.ones((1,), device=device),
            )
            active_tgt_count = tgt_contract.channel_mask.sum(dim=1).clamp(min=1).to(
                dtype=torch.float32
            )  # [B]
            conseq_weights = (c_sign * c_mag) / active_tgt_count[:, None, None].sqrt()

        assert cov_contract.is_categorical is not None
        assert tgt_contract.is_categorical is not None
        has_cat_cols = bool(cov_contract.is_categorical.any().item())
        has_cat_family = "categorical" in drv_fam_names
        if has_cat_cols or has_cat_family:
            if not has_explicit_cat_max:
                raise ValueError(
                    f"{self.node_name} detected categorical covariates without explicit "
                    "cardinality metadata ('cat_max_classes'). Preserve '_covariate_driver_meta' "
                    "or pass 'cat_max_classes' inside link_state."
                )
            if (
                has_cat_cols
                and drv_fam_names
                and not has_cat_family
                and not (set(drv_fam_names) <= {"calendar_timeline"})
            ):
                raise ValueError(
                    f"{self.node_name} detected is_categorical channels in covariate_contract, "
                    f"but driver_family_names={drv_fam_names!r} omits 'categorical'."
                )
            has_categorical_effects = True
        else:
            has_categorical_effects = False
        # Allocate and draw categorical effect lookup tables ONLY when categorical is configured
        # so existing 9-family RNG streams remain 100% bit-identical.
        cat_embed: torch.Tensor | None = None
        if has_categorical_effects and num_genuine > 0:
            cat_embed = torch.randn(
                (batch_size, num_targets, num_genuine, cat_max_classes + 2),
                generator=rng,
                device=device,
                dtype=torch.float32,
            )  # [B, C_tgt, G, K_max + 2]
            # Reserved invalid/unknown bucket (K_max + 1) stays mechanism-neutral (0.0).
            cat_embed[:, :, :, -1] = 0.0

        # Optional opt-in target-forecast proxy built strictly on the existing confounded_proxy slot.
        tfp_on: torch.Tensor | None = None
        tfp_channel: int | None = None
        cov_kf_work = cov_contract.known_future_mask
        cov_fc_work = cov_contract.future_cutoff
        cov_is_bin_base = cov_contract.is_binary
        cov_is_cat_base = cov_contract.is_categorical
        exact_mask_work = exact_mask
        if self.target_forecast_proxy_prob > 0.0:
            if not proxy_indices:
                raise ValueError(
                    f"{self.node_name} target_forecast_proxy_prob > 0 requires at least one "
                    "confounded_proxy slot (use LinkedDriversNode with proxy_count >= 1)."
                )
            p_slot = int(proxy_indices[0])
            tfp_channel = p_slot
            tfp_on = (
                torch.rand((batch_size,), generator=rng, device=device)
                < self.target_forecast_proxy_prob
            ) & cov_contract.channel_mask[:, p_slot]  # [B]
            z_phi = sample_uniform_range((0.65, 0.94), (batch_size, 1, 1), rng=rng, device=device)
            z_std = torch.sqrt((1.0 - z_phi * z_phi).clamp(min=1e-4))
            z_eps = torch.randn((batch_size, 1, total_len), generator=rng, device=device)
            z_shared = blelloch_affine_scan(
                z_phi.expand(batch_size, 1, total_len),
                z_std * z_eps,
            )  # [B, 1, T]
            w_z = sample_uniform_range((0.45, 0.95), (batch_size, num_targets, 1), rng=rng, device=device)
            gain_z = sample_uniform_range((0.6, 1.2), (batch_size, 1), rng=rng, device=device)  # > 0 -> w_z * gain_z > 0
            offset_z = sample_uniform_range((-0.1, 0.1), (batch_size, 1), rng=rng, device=device)
            add_z = torch.where(
                tfp_on[:, None, None] & tgt_contract.channel_mask[:, :, None],
                w_z * z_shared,
                torch.zeros_like(base_targets),
            )
            base_targets = base_targets + add_z
            target_confounded = target_confounded | (tfp_on[:, None] & tgt_contract.channel_mask)
            cov_fact = cov_fact.clone()
            cov_fact[:, p_slot, :] = torch.where(
                tfp_on[:, None],
                gain_z * z_shared.squeeze(1) + offset_z,
                cov_fact[:, p_slot, :],
            )
            cov_kf_work = cov_kf_work.clone()
            cov_kf_work[:, p_slot] = cov_kf_work[:, p_slot] | tfp_on
            cov_fc_work = cov_fc_work.clone()
            cov_fc_work[:, p_slot] = torch.where(
                tfp_on,
                torch.full_like(cov_fc_work[:, p_slot], total_len),
                cov_fc_work[:, p_slot],
            )
            exact_mask_work = exact_mask.clone()
            exact_mask_work[:, p_slot] = exact_mask_work[:, p_slot] & ~tfp_on
            if isinstance(cal_exempt_cov_raw, torch.Tensor) and cal_exempt_cov_raw.shape == (batch_size, num_cov):
                cal_exempt_work = cal_exempt_cov_raw.clone()
                cal_exempt_work[:, p_slot] = cal_exempt_work[:, p_slot] & ~tfp_on
            cov_is_bin_base = cov_is_bin_base.clone()
            cov_is_bin_base[:, p_slot] = cov_is_bin_base[:, p_slot] & ~tfp_on
            cov_is_cat_base = cov_is_cat_base.clone()
            cov_is_cat_base[:, p_slot] = cov_is_cat_base[:, p_slot] & ~tfp_on

        # Step 0: Freeze factual prefix-H / analytical statistics respecting obs_mask, finiteness, and cutoffs.
        t_idx_h = torch.arange(self.history_len, device=device, dtype=torch.int64)[None, None, :]
        cov_eff_end = torch.where(
            cov_contract.known_future_mask,
            cov_contract.future_cutoff,
            torch.minimum(cov_contract.future_cutoff, cov_contract.origin[:, None]),
        )
        cov_avail_h = (
            cov_contract.channel_mask[:, :, None]
            & cov_contract.obs_mask[:, :, : self.history_len]
            & (t_idx_h < cov_eff_end[:, :, None])
        )
        drv_thresh, drv_std = _compute_prefix_driver_stats(
            cov_fact,
            is_binary=cov_contract.is_binary,
            is_categorical=cov_contract.is_categorical,
            history_len=self.history_len,
            analytical_scales=analytical_scales,
            avail_mask=cov_avail_h,
        )
        prefix_tgt = base_targets[:, :, : self.history_len]  # [B, C_tgt, H]
        if tgt_contract is not None:
            tgt_eff_end = torch.where(
                tgt_contract.known_future_mask,
                tgt_contract.future_cutoff,
                torch.minimum(tgt_contract.future_cutoff, tgt_contract.origin[:, None]),
            )
            tgt_valid_p = (
                tgt_contract.channel_mask[:, :, None]
                & tgt_contract.obs_mask[:, :, : self.history_len]
                & (t_idx_h < tgt_eff_end[:, :, None])
                & torch.isfinite(prefix_tgt)
            )
        else:
            tgt_valid_p = torch.isfinite(prefix_tgt)
        tgt_all_valid = tgt_valid_p.all(dim=-1)
        tgt_clean_p = torch.where(tgt_valid_p, prefix_tgt, torch.full_like(prefix_tgt, float("nan")))
        raw_tgt_med = torch.nanmedian(tgt_clean_p, dim=-1).values
        masked_tgt_med = torch.where(torch.isfinite(raw_tgt_med), raw_tgt_med, torch.zeros_like(raw_tgt_med))
        tgt_cap_base = torch.where(tgt_all_valid, torch.median(prefix_tgt, dim=-1).values, masked_tgt_med)
        tgt_cnt_p = tgt_valid_p.sum(dim=-1)
        safe_tgt_cnt = tgt_cnt_p.clamp(min=1).to(dtype=torch.float64)
        tgt_p_f64 = prefix_tgt.to(dtype=torch.float64)
        tgt_abs_sc = torch.where(tgt_valid_p, tgt_p_f64.abs(), torch.zeros_like(tgt_p_f64)).amax(dim=-1, keepdim=True).clamp(min=1.0)
        tgt_p_sc = tgt_p_f64 / tgt_abs_sc
        tgt_mean_sc = torch.where(tgt_valid_p, tgt_p_sc, torch.zeros_like(tgt_p_sc)).sum(dim=-1) / safe_tgt_cnt
        tgt_diff_sc = torch.where(tgt_valid_p, tgt_p_sc - tgt_mean_sc[:, :, None], torch.zeros_like(tgt_p_sc))
        masked_tgt_std = (
            (tgt_diff_sc.square().sum(dim=-1) / safe_tgt_cnt).sqrt() * tgt_abs_sc.squeeze(-1)
        ).to(dtype=prefix_tgt.dtype)  # [B, C_tgt]
        tgt_std = torch.where(
            tgt_all_valid & (tgt_abs_sc.squeeze(-1) < 1e15),
            prefix_tgt.std(dim=-1, unbiased=False),
            masked_tgt_std,
        )
        tgt_safe_std = torch.where(
            (tgt_cnt_p >= 2) & (tgt_std > 0.05),
            tgt_std.clamp(max=10.0),
            torch.ones_like(tgt_std),
        )  # [B, C_tgt]

        # Partition interventions matching this node and record matched names.
        tgt_specs, cov_specs, matched_names = _partition_interventions_for_effects(
            state.interventions,
            num_targets=num_targets,
            num_covariates=num_cov,
            node_name=self.node_name,
        )
        if matched_names:
            tracked = state.meta.setdefault("_matched_intervention_nodes", [])
            for name in matched_names:
                if name not in tracked:
                    tracked.append(name)

        if state.meta.get("_in_packed_subbatch") is True and any(
            spec.mode == "permute_batch" for spec in (*tgt_specs, *cov_specs)
        ):
            raise ValueError(
                "InterventionSpec(mode='permute_batch') cannot execute inside a "
                "PackedMixtureNode sub-batch."
            )
        upstream_couplings = _upstream_target_coupling_keys(state.meta) if tgt_specs else []
        if tgt_specs and upstream_couplings:
            raise ValueError(
                "Target-channel do(target) intervention is not supported downstream of "
                f"upstream target-target coupling ({upstream_couplings}, e.g. "
                "CausalLaggedSCMNode, FunctionalCouplingNode, LinearFactorCouplingNode, "
                "or RegimeCouplingNode) because target-target edges already executed upstream. "
                "Use with_coupling=False (or an uncoupled target root) for do(target), "
                "or intervene on covariate channels."
            )

        needs_perm = any(spec.mode == "permute_batch" for spec in (*tgt_specs, *cov_specs))
        batch_perm: torch.Tensor | None = None
        if needs_perm:
            perm_rng = torch.Generator(device=device).manual_seed(
                rng_derive_seed(int(rng.initial_seed()), 777123)
            )
            batch_perm = torch.randperm(batch_size, generator=perm_rng, device=device)  # [B]

        intermediate_set = {int(spec["dst"]) for spec in indirect_specs}
        conseq_set = set(conseq_indices)
        calendar_set = set(calendar_indices)
        for spec in cov_specs:
            if spec.target_channel in calendar_set or (
                cal_exempt_bool is not None
                and 0 <= spec.target_channel < num_cov
                and bool(cal_exempt_bool[:, spec.target_channel].any().item())
            ):
                raise ValueError(
                    f"do(calendar_channel={spec.target_channel}) is not supported because "
                    "CalendarProfileNode targets were already causally generated from the "
                    "calendar timeline."
                )
        intervened_cov_channels = {spec.target_channel for spec in cov_specs}

        cov_is_binary_out = cov_is_bin_base.clone()  # [B, C_cov]
        cov_is_categorical_out = cov_is_cat_base.clone()  # [B, C_cov]
        tgt_is_binary_out = tgt_contract.is_binary & ~target_confounded  # [B, C_tgt]

        # Step 1: Apply interventions to exogenous covariate channels.
        cov_work = cov_fact.clone()
        for spec in cov_specs:
            if spec.target_channel not in intermediate_set and spec.target_channel not in conseq_set:
                cov_work = apply_channel_intervention(
                    cov_work,
                    spec,
                    channel_mask=cov_contract.channel_mask,
                    batch_perm=batch_perm,
                )
                cov_is_binary_out = _update_is_binary_after_intervention(
                    cov_is_binary_out,
                    spec,
                    channel_mask=cov_contract.channel_mask,
                    batch_perm=batch_perm,
                )
                cov_is_categorical_out = _update_is_categorical_after_intervention(
                    cov_is_categorical_out,
                    spec,
                    channel_mask=cov_contract.channel_mask,
                    batch_perm=batch_perm,
                    max_valid_code=cat_max_classes,
                )

        # Step 2: Recompute intermediate genuine_driver ONLY if a parent indirect_cause or dst itself was intervened.
        if indirect_specs and intervened_cov_channels:
            for dst_idx in sorted(intermediate_set):
                parent_srcs = {int(s["src"]) for s in indirect_specs if int(s["dst"]) == dst_idx}
                if not (parent_srcs & intervened_cov_channels) and dst_idx not in intervened_cov_channels:
                    continue
                if parent_srcs & intervened_cov_channels:
                    recomputed = intermediate_base[dst_idx].clone()
                    for ind_spec in indirect_specs:
                        if int(ind_spec["dst"]) == dst_idx:
                            src_idx = int(ind_spec["src"])
                            shifted = _causal_shift_1d_batch(
                                cov_work[:, src_idx : src_idx + 1, :],
                                ind_spec["lags"][:, None],
                                indirect_max_lag,
                            ).squeeze(1)
                            recomputed = recomputed + ind_spec["weights"][:, None] * shifted
                    cov_work[:, dst_idx, :] = recomputed
                for spec in cov_specs:
                    if spec.target_channel == dst_idx:
                        cov_work = apply_channel_intervention(
                            cov_work,
                            spec,
                            channel_mask=cov_contract.channel_mask,
                            batch_perm=batch_perm,
                        )
                        cov_is_binary_out = _update_is_binary_after_intervention(
                            cov_is_binary_out,
                            spec,
                            channel_mask=cov_contract.channel_mask,
                            batch_perm=batch_perm,
                        )
                        cov_is_categorical_out = _update_is_categorical_after_intervention(
                            cov_is_categorical_out,
                            spec,
                            channel_mask=cov_contract.channel_mask,
                            batch_perm=batch_perm,
                            max_valid_code=cat_max_classes,
                        )

        genuine_indices_tensor = (
            self._get_genuine_indices_tensor(genuine_indices, device)
            if genuine_indices
            else None
        )
        multi_effect_mask: torch.Tensor | None = None
        mode2_ids: torch.Tensor | None = None
        if self.multi_effect_prob > 0.0 and num_genuine > 0:
            active_g = (
                (cov_contract.channel_mask[:, genuine_indices] & ~cal_exempt_bool[:, genuine_indices]).sum(dim=1)
                if cal_exempt_bool is not None
                else cov_contract.channel_mask[:, genuine_indices].sum(dim=1)
            )  # [B]
            raw_m_on = (
                torch.rand((batch_size, num_targets, num_genuine), generator=rng, device=device)
                < self.multi_effect_prob
            ) & edge_mask  # [B, C_tgt, G]
            offset = torch.randint(
                1,
                len(self.modes),
                (batch_size, num_targets, num_genuine),
                generator=rng,
                device=device,
                dtype=torch.int64,
            )  # [B, C_tgt, G] guaranteed distinct!
            mode2_ids = (mode_ids + offset) % len(self.modes)
            if has_pairwise:
                pg_id = self.modes.index("pairwise_gate")
                if len(non_pair_indices) >= 2:
                    # Resample secondary mode uniformly from distinct eligible non-pairwise modes.
                    np_table = torch.tensor(non_pair_indices, device=device, dtype=torch.int64)  # [M_np]
                    np_pos = (mode_ids[:, :, :, None] == np_table[None, None, None, :]).to(torch.int64).argmax(dim=-1)
                    np_off = torch.randint(
                        1,
                        len(non_pair_indices),
                        (batch_size, num_targets, num_genuine),
                        generator=rng,
                        device=device,
                        dtype=torch.int64,
                    )
                    np_alt = np_table[(np_pos + np_off) % len(non_pair_indices)]
                    need_alt = (active_g < 2)[:, None, None] & (mode2_ids == pg_id)
                    mode2_ids = torch.where(need_alt, np_alt, mode2_ids)
                    multi_effect_mask = raw_m_on
                else:
                    multi_effect_mask = raw_m_on & ~(
                        (active_g < 2)[:, None, None] & (mode2_ids == pg_id)
                    )
            else:
                multi_effect_mask = raw_m_on

        # Step 3: Vectorized target evaluation using FROZEN factual stats, then do(target).
        # Preserve true finite unobserved driver values; non-finite continuous drivers are masked inside eff_valid.
        targets_out, affected_tgt, effective_edge_mask = _evaluate_covariate_targets_vectorized(
            base_targets=base_targets,
            confound_term=confound_term,
            drivers=cov_work,
            tgt_valid=tgt_contract.channel_mask,
            cov_valid=(
                cov_contract.channel_mask & ~cal_exempt_bool
                if cal_exempt_bool is not None
                else cov_contract.channel_mask
            ),
            is_binary=cov_contract.is_binary,
            is_categorical=cov_contract.is_categorical,
            cat_embed=cat_embed,
            cat_max_classes=cat_max_classes,
            known_future=cov_kf_work,
            future_cutoff=cov_fc_work,
            drv_thresh=drv_thresh,
            drv_std=drv_std,
            tgt_cap_base=tgt_cap_base,
            tgt_safe_std=tgt_safe_std,
            genuine_indices=genuine_indices,
            genuine_indices_tensor=genuine_indices_tensor,
            edge_mask=edge_mask,
            mode_ids=mode_ids,
            modes=self.modes,
            edge_weights=edge_weights,
            edge_lags=edge_lags,
            max_lag=self.max_lag,
            edge_leads=edge_leads,
            use_lead=use_lead,
            max_lead=self.max_lead if self.enable_lead else 0,
            closure_alpha=closure_alpha,
            rebound_rho=rebound_rho,
            rebound_frac=rebound_frac,
            partner_positions=partner_positions,
            edge_chunk_size=self.edge_chunk_size,
            multi_effect_mask=multi_effect_mask,
            mode2_ids=mode2_ids,
        )
        tgt_is_binary_out = tgt_is_binary_out & ~affected_tgt
        for spec in tgt_specs:
            targets_out = apply_channel_intervention(
                targets_out,
                spec,
                channel_mask=tgt_contract.channel_mask,
                batch_perm=batch_perm,
            )
            tgt_is_binary_out = _update_is_binary_after_intervention(
                tgt_is_binary_out,
                spec,
                channel_mask=tgt_contract.channel_mask,
                batch_perm=batch_perm,
            )

        # Step 4: Recompute consequence channels strictly causally from updated targets_out, then do(consequence).
        if conseq_indices and conseq_base is not None and conseq_lags is not None and conseq_weights is not None:
            valid_c_weights = (
                conseq_weights
                * tgt_contract.channel_mask[:, None, :].to(dtype=conseq_weights.dtype)
                * cov_contract.channel_mask[:, conseq_indices, None].to(dtype=conseq_weights.dtype)
            )
            targets_for_conseq = torch.where(
                torch.isfinite(targets_out), targets_out, torch.zeros_like(targets_out)
            )
            shifted_tgt = _shift_causal_per_pair(targets_for_conseq, conseq_lags, conseq_max_lag)  # [B, n_c, C_tgt, T]
            conseq_resp = (valid_c_weights[:, :, :, None] * shifted_tgt).sum(dim=2)  # [B, n_c, T]
            cov_work[:, conseq_indices, :] = torch.where(
                cov_contract.channel_mask[:, conseq_indices, None],
                conseq_base + conseq_resp,
                torch.zeros_like(conseq_base),
            )
            for spec in cov_specs:
                if spec.target_channel in conseq_set:
                    cov_work = apply_channel_intervention(
                        cov_work,
                        spec,
                        channel_mask=cov_contract.channel_mask,
                        batch_perm=batch_perm,
                    )
                    cov_is_binary_out = _update_is_binary_after_intervention(
                        cov_is_binary_out,
                        spec,
                        channel_mask=cov_contract.channel_mask,
                        batch_perm=batch_perm,
                    )
                    cov_is_categorical_out = _update_is_categorical_after_intervention(
                        cov_is_categorical_out,
                        spec,
                        channel_mask=cov_contract.channel_mask,
                        batch_perm=batch_perm,
                        max_valid_code=cat_max_classes,
                    )

        # Combine [targets, covariates] tensor and ChannelContract.
        out_x = torch.cat([targets_out, cov_work], dim=1)  # [B, C_tgt + C_cov, H + L]
        out_channel_mask = torch.cat([tgt_contract.channel_mask, cov_contract.channel_mask], dim=1)
        out_target_mask = torch.cat(
            [
                tgt_contract.target_mask,
                torch.zeros((batch_size, num_cov), dtype=torch.bool, device=device),
            ],
            dim=1,
        )
        out_known_future = torch.cat(
            [
                torch.zeros((batch_size, num_targets), dtype=torch.bool, device=device),
                cov_kf_work,
            ],
            dim=1,
        )
        out_is_binary = torch.cat([tgt_is_binary_out, cov_is_binary_out], dim=1)
        out_is_categorical = torch.cat(
            [
                torch.zeros((batch_size, num_targets), dtype=torch.bool, device=device),
                cov_is_categorical_out,
            ],
            dim=1,
        )
        tgt_obs_out = tgt_contract.obs_mask & torch.isfinite(targets_out)
        cov_obs_out = cov_contract.obs_mask & torch.isfinite(cov_work)
        out_obs_mask = torch.cat([tgt_obs_out, cov_obs_out], dim=1)
        shared_origin = cov_contract.origin
        tgt_cutoff = torch.minimum(tgt_contract.future_cutoff, shared_origin[:, None])
        out_cutoff = torch.cat([tgt_cutoff, cov_fc_work], dim=1)

        out_contract = ChannelContract._construct_unchecked(
            channel_mask=out_channel_mask,
            target_mask=out_target_mask,
            known_future_mask=out_known_future,
            is_binary=out_is_binary,
            obs_mask=out_obs_mask,
            origin=shared_origin,
            future_cutoff=out_cutoff,
            is_categorical=out_is_categorical,
        )

        # Accurate per-row uncoupled calendar logging (single batched sync).
        coupled_cov_mask = torch.zeros((batch_size, num_cov), dtype=torch.bool, device=device)
        if num_genuine > 0:
            coupled_cov_mask[:, genuine_indices] = effective_edge_mask.any(dim=1)
        for role_idx in (*proxy_indices, *indirect_indices, *conseq_indices, *calendar_indices):
            coupled_cov_mask[:, role_idx] = True

        uncoupled_cal_mask = torch.zeros((batch_size, num_cov), dtype=torch.bool, device=device)
        if "calendar" in drv_fam_names and isinstance(drv_fam_ids, torch.Tensor):
            cal_idx = drv_fam_names.index("calendar")
            uncoupled_cal_mask = (drv_fam_ids == cal_idx) & ~coupled_cov_mask
        uncoupled_calendar = [
            c_idx
            for c_idx, flag in enumerate(uncoupled_cal_mask.any(dim=0).tolist())
            if flag
        ]

        rm_by_key = state.meta.get("_covariate_roles_by_key")
        if isinstance(rm_by_key, dict) and self.covariate_key in rm_by_key:
            roles_meta = dict(rm_by_key[self.covariate_key])
        else:
            cand_rm = state.meta.get("covariate_roles", {})
            if isinstance(cand_rm, dict) and cand_rm.get("out_key") not in (None, self.covariate_key):
                roles_meta = {}
            else:
                roles_meta = dict(cand_rm) if isinstance(cand_rm, dict) else {}
        if not roles_meta:
            role_names = [
                "calendar_known_future"
                if c in calendar_set
                else ("independent_decoy" if c in uncoupled_calendar else "genuine_driver")
                for c in range(num_cov)
            ]
            roles_meta = {
                "out_key": self.covariate_key,
                "role_names": role_names,
                "role_vocab": (
                    [*SUPPORTED_COVARIATE_ROLES, "calendar_known_future"]
                    if calendar_indices
                    else list(SUPPORTED_COVARIATE_ROLES)
                ),
                "driver_family_names": drv_fam_names,
                "driver_family_ids": drv_fam_ids,
            }
        roles_meta["out_key"] = self.covariate_key
        if cur_ls_src is not None:
            roles_meta["source_id"] = int(cur_ls_src)
        roles_meta["uncoupled_calendar_mask"] = uncoupled_cal_mask
        roles_meta["uncoupled_calendar_channels"] = uncoupled_calendar
        roles_meta["num_targets"] = num_targets
        roles_meta["num_covariates"] = num_cov
        roles_meta["history_len"] = self.history_len
        state.meta["covariate_roles"] = roles_meta
        rm_by_key_out = dict(state.meta.get("_covariate_roles_by_key", {}))
        rm_by_key_out[self.covariate_key] = dict(roles_meta)
        state.meta["_covariate_roles_by_key"] = rm_by_key_out
        parent_owned_y = state.meta.get("_parent_owned_y_keys", ())
        if "covariate_roles" in state.y:
            y_src = state.meta.get("_covariate_roles_y_source_id")
            cur_y = state.y["covariate_roles"]
            y_matches_active = (
                isinstance(cur_y, torch.Tensor)
                and cur_y.shape == (batch_size, num_cov)
                and (y_src is None or cur_ls_src is None or int(y_src) == int(cur_ls_src))
            )
            if (
                isinstance(roles_meta.get("role_ids"), torch.Tensor)
                and roles_meta.get("emit_role_label", True)
            ):
                if not y_matches_active:
                    if "covariate_roles" in parent_owned_y:
                        raise ValueError(
                            f"{self.node_name} cannot overwrite parent-owned y['covariate_roles'] "
                            f"for covariate_key='{self.covariate_key}' inside a graph wrapper."
                        )
                    state.y["covariate_roles"] = roles_meta["role_ids"]
                    if cur_ls_src is not None:
                        state.meta["_covariate_roles_y_source_id"] = int(cur_ls_src)
            elif not roles_meta.get("emit_role_label", False):
                if "covariate_roles" in parent_owned_y:
                    if not y_matches_active:
                        raise ValueError(
                            f"{self.node_name} cannot clear parent-owned y['covariate_roles'] "
                            f"for covariate_key='{self.covariate_key}' inside a graph wrapper."
                        )
                else:
                    state.y.pop("covariate_roles", None)
                    state.meta.pop("_covariate_roles_y_source_id", None)

        effects_meta: dict[str, Any] = {
            "modes": list(self.modes),
            "mode_ids": mode_ids,
            "edge_mask": edge_mask,
            "effective_edge_mask": effective_edge_mask,
            "edge_lags": edge_lags,
            "edge_leads": edge_leads,
            "use_lead": use_lead,
            "genuine_indices": genuine_indices,
            "partner_indices": partner_indices,
            "partner_indices_by_row": partner_indices_by_row,
        }
        if multi_effect_mask is not None and mode2_ids is not None:
            effects_meta["multi_effect_mask"] = multi_effect_mask
            effects_meta["secondary_mode_ids"] = mode2_ids
        if tfp_on is not None and tfp_channel is not None:
            effects_meta["target_forecast_proxy_active"] = tfp_on
            effects_meta["target_forecast_proxy_channel"] = tfp_channel
        # Build cumulative anticipatory target exclusion mask (genuine + primary/secondary pairwise
        # partners + indirect_cause ancestors + pre-effects causal_dag ancestors + earlier effects masks).
        total_out_ch = num_targets + num_cov
        ant_mask = torch.zeros((batch_size, total_out_ch), dtype=torch.bool, device=device)
        has_ant_source = False
        if self.enable_lead and self.max_lead > 0 and num_genuine > 0:
            has_ant_source = True
            lead_gen_edges = use_lead & effective_edge_mask  # [B, C_tgt, G]
            lead_gen_any = lead_gen_edges.any(dim=1)  # [B, G]
            gen_idx_t = torch.tensor(genuine_indices, device=device, dtype=torch.int64)
            ant_mask[:, num_targets + gen_idx_t] = lead_gen_any
            if "pairwise_gate" in self.modes:
                pg_id = self.modes.index("pairwise_gate")
                is_pg = mode_ids == pg_id
                if multi_effect_mask is not None and mode2_ids is not None:
                    is_pg = is_pg | (multi_effect_mask & (mode2_ids == pg_id))
                pg_lead = (lead_gen_edges & is_pg).any(dim=1)  # [B, G]
                p_forb = (
                    F.one_hot(partner_positions, num_classes=num_genuine).to(dtype=torch.bool)
                    & pg_lead[:, :, None]
                ).any(dim=1)  # [B, G]
                ant_mask[:, num_targets + gen_idx_t] = ant_mask[:, num_targets + gen_idx_t] | p_forb
            # Propagate backward through multi-hop indirect_cause chains (indirect -> genuine -> target).
            for _ in range(len(indirect_specs)):
                for sp in indirect_specs:
                    src_i, dst_i = int(sp["src"]), int(sp["dst"])
                    ant_mask[:, num_targets + src_i] = (
                        ant_mask[:, num_targets + src_i] | ant_mask[:, num_targets + dst_i]
                    )

        # Merge any earlier anticipatory_target_mask FIRST so cross-key / alias / DAG guards fire
        # even when this node has lead_prob=0 (H18); fail closed if owner mismatches target_key (X1).
        for prev_src in (state.meta.get("covariate_effects"), state.meta.get("causal_dag")):
            if isinstance(prev_src, dict) and isinstance(prev_src.get("anticipatory_target_mask"), torch.Tensor):
                pm = prev_src["anticipatory_target_mask"]
                pm_owner = prev_src.get("out_key") or prev_src.get("target_key")
                if pm_owner is not None and pm_owner != self.target_key:
                    if bool(pm.any().item()):
                        state.meta["_has_anticipatory_effects"] = True
                        has_ant_source = True
                    continue
                if pm.ndim != 2 or pm.shape[0] != batch_size or pm.shape[1] != num_targets:
                    raise ValueError(
                        f"{self.node_name} incompatible prior anticipatory_target_mask shape "
                        f"{tuple(pm.shape)} for incoming target shape {(batch_size, num_targets)}."
                    )
                ant_mask[:, :num_targets] = ant_mask[:, :num_targets] | pm.to(
                    device=device, dtype=torch.bool
                )
                has_ant_source = True

        # Propagate backward across any pre-effects causal_dag (aligning covariate vs target coordinates,
        # including shared unobserved latent roots and failing closed on wrapped/stacked/mixed/ambiguous/
        # cross-key/aliased/self-target graphs: H14, H16, H17, H18, H19, Claude D).
        prior_dag_eff = state.meta.get("causal_dag")
        if has_ant_source and bool(ant_mask.any().item()):
            if (
                self.target_key == self.covariate_key
                or state.meta.get("_has_disqualifying_role_meta") is True
                or state.meta.get("_has_cross_key_coupling") is True
                or bool(state.meta.get("_cross_key_edges"))
                or (
                    not isinstance(prior_dag_eff, dict)
                    and "causal_dag" in state.meta.get("_upstream_coupling_keys", [])
                )
            ):
                state.meta["_has_anticipatory_effects"] = True
            elif isinstance(prior_dag_eff, dict):
                p_adj = prior_dag_eff.get("adjacency")
                dag_out_key = prior_dag_eff.get("out_key")
                all_out_keys = prior_dag_eff.get("all_out_keys")
                if not isinstance(all_out_keys, list):
                    all_out_keys = [dag_out_key] if dag_out_key is not None else []
                dag_in_key = prior_dag_eff.get("in_key")
                all_in_keys = prior_dag_eff.get("all_in_keys")
                if not isinstance(all_in_keys, list):
                    all_in_keys = [dag_in_key] if dag_in_key is not None else []
                p_ch = (
                    int(p_adj.shape[1])
                    if (isinstance(p_adj, torch.Tensor) and p_adj.ndim == 3 and p_adj.shape[0] == batch_size and p_adj.shape[2] == p_adj.shape[1])
                    else -1
                )
                start_col, map_w = -1, -1
                # Reject ANY cross-key SCM dependency (forward, reverse, or multi-hop: H16, H18)
                # and non-target stacked DAGs (H14).
                if (
                    len(all_in_keys) != len(all_out_keys)
                    or any(ik != ok for ik, ok in zip(all_in_keys, all_out_keys))
                    or (dag_in_key is not None and dag_out_key is not None and dag_in_key != dag_out_key)
                    or (
                        self.covariate_key in all_in_keys
                        and any(k != self.covariate_key for k in all_out_keys)
                    )
                ):
                    state.meta["_has_anticipatory_effects"] = True
                elif prior_dag_eff.get("composed_over_prior_dag") is True and any(
                    k != self.target_key for k in all_out_keys
                ):
                    state.meta["_has_anticipatory_effects"] = True
                elif dag_out_key == self.covariate_key and p_ch == num_cov:
                    start_col, map_w = num_targets, num_cov
                elif dag_out_key == self.target_key and p_ch == num_targets:
                    start_col, map_w = 0, num_targets
                elif dag_out_key in (None, self.out_key) and p_ch == total_out_ch:
                    start_col, map_w = 0, total_out_ch
                else:
                    state.meta["_has_anticipatory_effects"] = True

                if start_col >= 0 and isinstance(p_adj, torch.Tensor):
                    adj_b = p_adj.to(device=device) != 0.0
                    p_lags = prior_dag_eff.get("lags")
                    if isinstance(p_lags, torch.Tensor) and p_lags.shape == adj_b.shape:
                        adj_b = adj_b | (p_lags.to(device=device) > 0)
                    p_gate = prior_dag_eff.get("gate_edge_mask")
                    p_mnames = prior_dag_eff.get("mechanism_names", [])
                    p_mids = prior_dag_eff.get("mechanism_ids")
                    if (
                        isinstance(p_gate, torch.Tensor)
                        and p_gate.shape == adj_b.shape
                        and isinstance(p_mids, torch.Tensor)
                        and "gate" in p_mnames
                    ):
                        g_ch = p_mids.to(device=device) == p_mnames.index("gate")
                        adj_b = adj_b | (p_gate.to(device=device, dtype=torch.bool) & g_ch[:, :, None])
                    anc_r = torch.eye(map_w, device=device, dtype=torch.bool)[None].expand(
                        batch_size, -1, -1
                    ).clone()
                    for _ in range(max(map_w - 1, 0)):
                        nxt = anc_r | (torch.bmm(anc_r.float(), adj_b.float()) > 0.0)
                        if torch.equal(nxt, anc_r):
                            break
                        anc_r = nxt
                    sub_a = ant_mask[:, start_col : start_col + map_w]
                    updated_sub = sub_a | (anc_r.transpose(1, 2) & sub_a[:, None, :]).any(dim=2)
                    # Exclude channels sharing an unobserved latent root with any marked channel.
                    p_lat = prior_dag_eff.get("latent_adjacency")
                    if isinstance(p_lat, torch.Tensor) and p_lat.ndim == 3 and p_lat.shape[:2] == (batch_size, map_w):
                        lat_bool = p_lat.to(device=device) != 0.0
                        p_lat_lags = prior_dag_eff.get("latent_lags")
                        if isinstance(p_lat_lags, torch.Tensor) and p_lat_lags.shape == lat_bool.shape:
                            lat_bool = lat_bool | (p_lat_lags.to(device=device) > 0)
                        lat_reach = torch.bmm(anc_r.float(), lat_bool.float()) > 0.0  # [B, C, U]
                        hit_u = (lat_reach & updated_sub[:, :, None]).any(dim=1, keepdim=True)  # [B, 1, U]
                        updated_sub = updated_sub | (lat_reach & hit_u).any(dim=2)
                    ant_mask[:, start_col : start_col + map_w] = updated_sub
                    if start_col == num_targets and indirect_specs:
                        for _ in range(len(indirect_specs)):
                            for sp in indirect_specs:
                                src_i, dst_i = int(sp["src"]), int(sp["dst"])
                                ant_mask[:, num_targets + src_i] = (
                                    ant_mask[:, num_targets + src_i] | ant_mask[:, num_targets + dst_i]
                                )

        # Allocate fresh source IDs for unregistered target or covariate keys (H22 / Seat 1 H1 / Claude High 1).
        gen_map = state.meta.get("_covariate_key_gen", {})
        raw_toks = state.meta.get("_signal_source_tokens")
        tok_map: dict[str, list[tuple[Any, ...]]] = (
            {k: list(v) for k, v in raw_toks.items()} if isinstance(raw_toks, dict) else {}
        )
        src_map_use = dict(state.meta.get("_signal_source_id", {})) if isinstance(state.meta.get("_signal_source_id"), dict) else {}
        raw_next_id = state.meta.get("_next_signal_source_id")
        next_uid = int(raw_next_id) if isinstance(raw_next_id, int) and not isinstance(raw_next_id, bool) else 0

        def _ensure_tokens(key_name: str) -> set[tuple[Any, ...]]:
            nonlocal next_uid
            if key_name in tok_map and tok_map[key_name]:
                return set(tok_map[key_name])
            if key_name in src_map_use:
                toks = [("id", int(src_map_use[key_name]))]
                tok_map[key_name] = toks
                return set(toks)
            next_uid += 1
            toks = [("id", next_uid)]
            tok_map[key_name] = toks
            src_map_use[key_name] = next_uid
            return set(toks)

        cov_tokens = _ensure_tokens(self.covariate_key)
        tgt_tokens = _ensure_tokens(self.target_key)
        if next_uid > (int(raw_next_id) if isinstance(raw_next_id, int) and not isinstance(raw_next_id, bool) else 0):
            state.meta["_next_signal_source_id"] = next_uid
        state.meta["_signal_source_id"] = src_map_use

        used_src_tokens = list(state.meta.get("_used_effects_source_ids", []))
        used_src_set = set(used_src_tokens)
        if has_ant_source and bool(ant_mask.any().item()):
            if (cov_tokens & used_src_set) or (cov_tokens & tgt_tokens):
                state.meta["_has_anticipatory_effects"] = True
        for tok in sorted(cov_tokens):
            if tok not in used_src_set:
                used_src_tokens.append(tok)
                used_src_set.add(tok)
        state.meta["_used_effects_source_ids"] = used_src_tokens
        out_toks = sorted(tgt_tokens | cov_tokens)
        tok_map[self.out_key] = out_toks
        state.meta["_signal_source_tokens"] = tok_map
        if has_ant_source:
            effects_meta["anticipatory_target_mask"] = ant_mask
            effects_meta["target_key"] = self.target_key
            effects_meta["out_key"] = self.out_key
            # Retire superseded narrower mask from any prior causal_dag so covariate_effects owns the latest width.
            if isinstance(prior_dag_eff, dict) and "anticipatory_target_mask" in prior_dag_eff:
                state.meta["causal_dag"] = {
                    k: v for k, v in prior_dag_eff.items() if k != "anticipatory_target_mask"
                }
        state.meta["covariate_effects"] = effects_meta
        _record_required_history_len(state.meta, self.history_len)
        state.data[self.out_key] = out_x
        state.data[self.contract_out_key] = out_contract
        from .graph import invalidate_fq_if_owner, retire_fq_kf_authority

        invalidate_fq_if_owner(state.meta, self.out_key, data=state.data, contract_out_key=self.contract_out_key)
        retire_fq_kf_authority(state.meta, self.contract_out_key)
        # Respect upstream exactness eviction (e.g. SCM on covariate_key) and prior noised masks
        # without altering CovariateEffectsNode's own structural output (Codex M2 / Claude M1 & L2).
        cov_exact_evicted = self.covariate_key in state.meta.get("_forecast_exact_evicted_keys", ())
        ev_rows_map_in = state.meta.get("_forecast_exact_evicted_rows_by_key")
        ev_rows_in = (
            ev_rows_map_in.get(self.covariate_key)
            if (cov_exact_evicted and isinstance(ev_rows_map_in, dict))
            else None
        )
        cov_ev_rows: torch.Tensor | None = (
            ev_rows_in.to(device=device, dtype=torch.bool)
            if (isinstance(ev_rows_in, torch.Tensor) and ev_rows_in.ndim == 1 and ev_rows_in.shape == (batch_size,))
            else None
        )
        if cov_exact_evicted and cov_ev_rows is not None:
            exact_mask_fx = exact_mask_work & ~cov_ev_rows[:, None]
        elif cov_exact_evicted:
            exact_mask_fx = torch.zeros_like(exact_mask_work)
        else:
            exact_mask_fx = exact_mask_work
        full_exact_mask = torch.cat(
            [
                torch.zeros((batch_size, num_targets), dtype=torch.bool, device=device),
                exact_mask_fx,
            ],
            dim=1,
        )
        inherited_noised: torch.Tensor | None = None
        fn_in_map = state.meta.get("_forecast_noised_mask_by_key")
        if isinstance(fn_in_map, dict) and self.covariate_key in fn_in_map:
            fn_in_e = fn_in_map[self.covariate_key]
            if (
                isinstance(fn_in_e, dict)
                and isinstance(fn_in_e.get("mask"), torch.Tensor)
                and fn_in_e["mask"].shape == (batch_size, num_cov)
                and (
                    "source_tokens" not in fn_in_e
                    or cur_cov_toks is None
                    or sorted(set(fn_in_e["source_tokens"])) == cur_cov_toks
                )
            ):
                inherited_noised = torch.cat(
                    [
                        torch.zeros((batch_size, num_targets), dtype=torch.bool, device=device),
                        fn_in_e["mask"].to(device=device, dtype=torch.bool),
                    ],
                    dim=1,
                )
        if cov_exact_evicted:
            cov_ev_cols = (
                cov_ev_rows[:, None].expand(batch_size, num_cov)
                if cov_ev_rows is not None
                else torch.ones((batch_size, num_cov), dtype=torch.bool, device=device)
            )
            cov_ev_mask = torch.cat(
                [
                    torch.zeros((batch_size, num_targets), dtype=torch.bool, device=device),
                    cov_ev_cols,
                ],
                dim=1,
            )
            inherited_noised = cov_ev_mask if inherited_noised is None else (inherited_noised | cov_ev_mask)
        full_always_exempt: torch.Tensor | None = None
        if isinstance(cal_exempt_work, torch.Tensor):
            if cal_exempt_work.shape != (batch_size, num_cov):
                if cal_ex_from_key_map:
                    raise ValueError(
                        f"{self.node_name} calendar exemption mask shape {tuple(cal_exempt_work.shape)} "
                        f"does not match {(batch_size, num_cov)} for '{self.covariate_key}'."
                    )
            else:
                full_always_exempt = torch.cat(
                    [
                        torch.zeros((batch_size, num_targets), dtype=torch.bool, device=device),
                        cal_exempt_work.to(device=device, dtype=torch.bool),
                    ],
                    dim=1,
                )
        # Publish per-output forecast metadata strictly in state.meta so wrappers, PackedMixtureNode,
        # Switch, and effects-to-effects chains never overwrite parent state.data (M34–M42).
        non_raw_role_mask: torch.Tensor | None = None
        if isinstance(link_state, dict):
            excluded_cols: set[int] = {int(i) for i in link_state.get("proxy_indices", [])}
            excluded_cols.update(int(i) for i in link_state.get("consequence_indices", []))
            intermediate_dsts = {int(s["dst"]) for s in link_state.get("indirect_specs", [])}
            excluded_cols.update(intermediate_dsts)
            for dec_idx, gen_idx in link_state.get("matched_decoy_pairs", {}).items():
                if int(gen_idx) in intermediate_dsts:
                    excluded_cols.add(int(dec_idx))
            non_raw_role_mask = torch.zeros((batch_size, num_cov), dtype=torch.bool, device=device)
            for col_idx in excluded_cols:
                if 0 <= col_idx < num_cov:
                    non_raw_role_mask[:, col_idx] = True
        fx_meta_map = dict(state.meta.get("_effects_forecast_meta_by_key", {}))
        fx_entry: dict[str, Any] = {
            "out_key": self.out_key,
            "covariate_key": self.covariate_key,
            "num_targets": num_targets,
            "num_cov": num_cov,
            "driver_family_names": list(drv_fam_names),
            "driver_family_ids": drv_fam_ids,
            "exact_mask": exact_mask_fx,
            "full_exact_mask": full_exact_mask,
            "always_exempt": full_always_exempt,
            "forecast_noised_mask": inherited_noised,
            "non_raw_role_mask": non_raw_role_mask,
            "link_state": link_state,
            "source_tokens": list(out_toks),
        }
        if len(out_toks) == 1 and out_toks[0][0] == "id":
            fx_entry["source_id"] = int(out_toks[0][1])
        fx_meta_map[self.out_key] = fx_entry
        state.meta["_effects_forecast_meta_by_key"] = fx_meta_map
        if isinstance(state.meta.get("_forecast_noised_mask_by_key"), dict):
            fn_ev_e = dict(state.meta["_forecast_noised_mask_by_key"])
            fn_ev_e.pop(self.out_key, None)
            state.meta["_forecast_noised_mask_by_key"] = fn_ev_e
        if state.meta.get("_forecast_exact_evicted_keys"):
            state.meta["_forecast_exact_evicted_keys"] = sorted(
                set(state.meta["_forecast_exact_evicted_keys"]) - {self.out_key}
            )
        if isinstance(state.meta.get("_forecast_exact_evicted_rows_by_key"), dict):
            ev_rc = dict(state.meta["_forecast_exact_evicted_rows_by_key"])
            ev_rc.pop(self.out_key, None)
            state.meta["_forecast_exact_evicted_rows_by_key"] = ev_rc
        for stale_map_key, tombstone in (
            ("_calendar_exempt_cov_mask_by_key", None),
            ("_covariate_driver_meta_by_key", {}),
            ("_covariate_link_state_by_key", None),
            ("_covariate_roles_by_key", {}),
        ):
            raw_sm = state.meta.get(stale_map_key)
            if isinstance(raw_sm, dict) and self.out_key in raw_sm:
                sm_copy = dict(raw_sm)
                sm_copy[self.out_key] = tombstone
                state.meta[stale_map_key] = sm_copy
        if state.meta.get("_calendar_exempt_cov_mask_out_key") == self.out_key:
            state.meta["_calendar_exempt_cov_mask_out_key"] = "__stale__"
        in_graph_wrapper = int(state.meta.get("_in_graph_wrapper_depth", 0)) > 0
        if not in_graph_wrapper or "_covariate_exact_mask" not in state.data:
            state.data["_covariate_exact_mask"] = full_exact_mask
            state.meta["_covariate_exact_mask_out_key"] = self.out_key
        if full_always_exempt is not None and (
            not in_graph_wrapper or "_covariate_exempt_always_mask" not in state.data
        ):
            state.data["_covariate_exempt_always_mask"] = full_always_exempt
            state.meta["_covariate_exempt_always_mask_out_key"] = self.out_key
        utils_invalidate_oracle_meta(state.meta, reason=self.node_name)
        return state


class PostCouplingRolePlanner(ProcessNode):
    """Assign target / past-only / structurally eligible known-future roles post-coupling.

    Must be placed **before** ``HistoryCropNode`` (validates
    ``total_len == history_len + seq_len`` and reuses ``_resolve_shared_origin``)
    and at the **top level** (not inside ``Scope``/``Parallel``/``PackedMixtureNode``
    when parent ``y["covariate_roles"]`` already exists, because it retires the
    superseded covariate-only label in favor of full-width ``y["channel_roles"]``).

    Structural eligibility firewall (zero future target leakage):
    - Defaults every endogenous coupled covariate to ``past_only``.
    - Permits ``known_future_mask=True`` ONLY for channels provably NOT
      descended from any selected target:
      1. ``causal_dag`` (with no simultaneous/other coupling keys): excludes
         all transitive descendants (including gating parents) and any channel
         sharing an unobserved latent root with a selected target.
      2. ``fluid_queue_coupled`` (with no other coupling keys): permits
         ``known_future`` ONLY on exogenous ``speed`` channels when neither
         ``served`` nor ``utilization`` is active in the row.
      3. All other/simultaneous/unknown couplings: forces ``known_future=False``.
    - Emits full-width ``y["channel_roles"]: int64[B, C]`` (``-1`` for
      targets/inactive, ``COUPLED_COVARIATE_ROLE_ID = 6`` for coupled
      covariates) plus ``_covariate_exact_mask`` / ``_covariate_driver_meta``
      so both ``VariatePermutationView`` and ``CovariateForecastNode`` compose
      cleanly.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        target_prob: float = 0.35,
        known_future_prob: float = 0.4,
        origin_frac_range: tuple[float, float] = (0.4, 0.7),
        sample_origin: bool = True,
        in_key: str = "latent",
        contract_key: str = "channel_contract",
        out_key: str = "latent",
        contract_out_key: str = "channel_contract",
        node_name: str = "PostCouplingRolePlanner",
    ) -> None:
        super().__init__()
        if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
            raise ValueError(f"seq_len must be a positive int, got {seq_len!r}.")
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 0:
            raise ValueError(f"history_len must be a non-negative int, got {history_len!r}.")
        if not (0.0 < float(target_prob) < 1.0):
            raise ValueError(f"target_prob must lie in (0, 1), got {target_prob}.")
        if not (0.0 <= float(known_future_prob) <= 1.0):
            raise ValueError(f"known_future_prob must lie in [0, 1], got {known_future_prob}.")
        o_lo, o_hi = validate_range(origin_frac_range, name="origin_frac_range", positive=True)
        if o_hi >= 1.0:
            raise ValueError(f"origin_frac_range must lie inside (0, 1), got {origin_frac_range!r}.")
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = history_len + seq_len
        self.target_prob = float(target_prob)
        self.known_future_prob = float(known_future_prob)
        self.origin_frac_range = (o_lo, o_hi)
        self.sample_origin = bool(sample_origin)
        self.in_key = in_key
        self.contract_key = contract_key
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Assign leak-free target, past-only, and known-future roles post-coupling."""
        self._record_seed(state, rng)
        if self.in_key not in state.data or self.contract_key not in state.data:
            raise ValueError(
                f"{self.node_name} requires '{self.in_key}' and '{self.contract_key}' in state.data."
            )
        signal = state.data[self.in_key]
        contract = state.data[self.contract_key]
        if not isinstance(contract, ChannelContract):
            raise TypeError(
                f"{self.node_name} expects '{self.contract_key}' to be a ChannelContract."
            )
        contract.validate_for_signal(signal, name=self.node_name)
        batch_size, channels, total_len = signal.shape
        device = signal.device
        if state.meta.get("_history_cropped") is True:
            raise ValueError(
                f"{self.node_name} cannot run after HistoryCropNode; place it before HistoryCropNode."
            )
        from .graph import _has_iq_representation_meta

        if _has_iq_representation_meta(state.meta):
            raise ValueError(
                f"{self.node_name} does not support raw stacked I/Q signals "
                "(pair-level role planning is not yet implemented)."
            )
        if total_len != self.total_len:
            raise ValueError(
                f"{self.node_name} expects uncropped length {self.total_len} "
                f"(history_len={self.history_len} + seq_len={self.seq_len}), got {total_len}. "
                "Place PostCouplingRolePlanner before HistoryCropNode."
            )

        origin_is_placeholder = (
            state.meta.get("origin_sampled") is not True
            and "_shared_origin" not in state.data
            and bool((contract.origin == self.total_len).all().item())
        )
        origin = _resolve_shared_origin(
            state,
            batch_size=batch_size,
            seq_len=self.seq_len,
            history_len=self.history_len,
            origin_frac_range=self.origin_frac_range,
            sample_origin=self.sample_origin,
            target_contract_key=None if origin_is_placeholder else self.contract_key,
            rng=rng,
            device=device,
        )  # [B]

        # Enforce upstream fitting-history budget so origins never fall inside prefix-fitted stats.
        req_hist = _collect_required_history_len(state.meta)
        if req_hist > 0 and bool((origin < req_hist).any().item()):
            raise ValueError(
                f"{self.node_name} resolved forecast origin below upstream fitting "
                f"history_len={req_hist} (min_origin={int(origin.min().item())}). "
                "Set planner history_len >= upstream history_len or pass origins >= required history_len."
            )

        assert contract.is_categorical is not None
        from .graph import _has_disabled_dag_digest_meta, resolve_contract_with_fq_authority

        if _has_disabled_dag_digest_meta(state.meta):
            raise ValueError(
                f"{self.node_name} requires CausalLaggedSCMNode(compute_provenance_digest=True) "
                "so DAG provenance digests (_dag_row_sha256) can be verified."
            )

        contract = resolve_contract_with_fq_authority(
            contract,
            contract_key=self.contract_key,
            meta=state.meta,
            data=state.data,
            expected_signal=signal,
        )
        active_ch = contract.channel_mask  # [B, C]
        eligible_target = active_ch & ~contract.is_categorical  # [B, C]
        if state.meta.get("_has_anticipatory_effects") is True:
            raise ValueError(
                f"{self.node_name} cannot guarantee leak-free target selection after wrapped "
                "anticipatory covariate effects."
            )
        ant_mask: torch.Tensor | None = None
        dag_for_ant = state.meta.get("causal_dag")
        if isinstance(dag_for_ant, dict) and isinstance(
            dag_for_ant.get("anticipatory_target_mask"), torch.Tensor
        ):
            ant_mask = dag_for_ant["anticipatory_target_mask"]
        else:
            ce_for_ant = state.meta.get("covariate_effects")
            if isinstance(ce_for_ant, dict) and isinstance(
                ce_for_ant.get("anticipatory_target_mask"), torch.Tensor
            ):
                ant_mask = ce_for_ant["anticipatory_target_mask"]
        if isinstance(ant_mask, torch.Tensor):
            if ant_mask.shape != (batch_size, channels):
                raise ValueError(
                    f"{self.node_name} anticipatory_target_mask shape {tuple(ant_mask.shape)} "
                    f"does not match {(batch_size, channels)}."
                )
            other_post_eff = set(_upstream_target_coupling_keys(state.meta)) - {
                "causal_dag",
                "causal_dag_stacked",
            }
            if other_post_eff and bool(ant_mask.any().item()):
                raise ValueError(
                    f"{self.node_name} cannot guarantee leak-free target selection after "
                    f"anticipatory covariate effects followed by {sorted(other_post_eff)}."
                )
            eligible_target = eligible_target & ~ant_mask.to(device=device, dtype=torch.bool)
        if bool((active_ch.any(dim=1) & ~eligible_target.any(dim=1)).any().item()):
            raise ValueError(
                f"{self.node_name} encountered an active row with no eligible non-categorical, "
                "non-anticipatory target channel."
            )
        target_draw = (
            torch.rand((batch_size, channels), generator=rng, device=device) < self.target_prob
        ) & eligible_target
        # Ensure at least one active target per row whenever eligible_target is non-empty.
        has_elig = eligible_target.any(dim=1)  # [B]
        missing_tgt = has_elig & ~target_draw.any(dim=1)
        t_scores = torch.where(
            eligible_target,
            torch.rand((batch_size, channels), generator=rng, device=device),
            torch.full((batch_size, channels), -1.0, device=device),
        )
        forced_tgt = F.one_hot(t_scores.argmax(dim=1), num_classes=channels).to(dtype=torch.bool)
        target_mask = torch.where(missing_tgt[:, None], forced_tgt & eligible_target, target_draw)
        cov_active = active_ch & ~target_mask  # [B, C]

        # Strict structural eligibility for known_future_mask (zero future target leakage).
        wrote_fq_auth_pc = False
        coupling_keys = set(_upstream_target_coupling_keys(state.meta))
        has_disqualifying_meta = (
            state.meta.get("_has_disqualifying_role_meta") is True
            or "covariate_effects" in state.meta
            or "covariate_roles" in state.meta
            or "shard_provenance" in state.meta
            or "causal_dag_stacked" in state.meta.get("_upstream_coupling_keys", [])
            or (
                isinstance(state.meta.get("packed_mixtures"), dict)
                and _has_disqualifying_role_meta({"packed_mixtures": state.meta["packed_mixtures"]})
            )
        )
        kf_eligible = torch.zeros((batch_size, channels), dtype=torch.bool, device=device)
        if (
            not has_disqualifying_meta
            and coupling_keys == {"causal_dag"}
            and isinstance(state.meta.get("causal_dag"), dict)
            and state.meta["causal_dag"].get("composed_over_prior_dag") is not True
        ):
            dag = state.meta["causal_dag"]
            if dag.get("compute_provenance_digest") is False:
                raise ValueError(
                    f"{self.node_name} requires CausalLaggedSCMNode(compute_provenance_digest=True) "
                    "so DAG provenance digests (_dag_row_sha256) can be verified."
                )
            adj = dag.get("adjacency")
            dag_dig = dag.get("_dag_row_sha256")
            from .graph import compute_fq_row_sha256

            if (
                dag.get("out_key") in (None, self.in_key)
                and isinstance(dag_dig, torch.Tensor)
                and dag_dig.shape == (batch_size, 32)
                and torch.equal(dag_dig.to(device=device), compute_fq_row_sha256(signal))
                and isinstance(adj, torch.Tensor)
                and adj.shape == (batch_size, channels, channels)
            ):
                adj_bool = adj.to(device=device) != 0.0
                dag_lags = dag.get("lags")
                if isinstance(dag_lags, torch.Tensor) and dag_lags.shape == adj_bool.shape:
                    adj_bool = adj_bool | (dag_lags.to(device=device) > 0)
                gate_e = dag.get("gate_edge_mask")
                mech_names = dag.get("mechanism_names", [])
                mech_ids = dag.get("mechanism_ids")
                if (
                    isinstance(gate_e, torch.Tensor)
                    and gate_e.shape == (batch_size, channels, channels)
                    and isinstance(mech_ids, torch.Tensor)
                    and "gate" in mech_names
                ):
                    g_child = mech_ids.to(device=device) == mech_names.index("gate")
                    adj_bool = adj_bool | (gate_e.to(device=device, dtype=torch.bool) & g_child[:, :, None])
                reach = torch.eye(channels, device=device, dtype=torch.bool)[None, :, :].expand(
                    batch_size, -1, -1
                ).clone()
                for _ in range(max(channels - 1, 0)):
                    nxt = reach | (torch.bmm(reach.float(), adj_bool.float()) > 0.0)
                    if torch.equal(nxt, reach):
                        break
                    reach = nxt
                descendant = (reach & target_mask[:, None, :]).any(dim=2)  # [B, C]
                shared_latent = torch.zeros_like(descendant)
                lat_adj = dag.get("latent_adjacency")
                if isinstance(lat_adj, torch.Tensor) and lat_adj.ndim == 3 and lat_adj.shape[:2] == (batch_size, channels):
                    lat_bool = lat_adj.to(device=device) != 0.0  # [B, C, U]
                    lat_lags = dag.get("latent_lags")
                    if isinstance(lat_lags, torch.Tensor) and lat_lags.shape == lat_bool.shape:
                        lat_bool = lat_bool | (lat_lags.to(device=device) > 0)
                    # Transitive latent reachability catches indirect U -> A -> cov or U -> A -> target.
                    lat_reach = torch.bmm(reach.float(), lat_bool.float()) > 0.0  # [B, C, U]
                    tgt_lat = (lat_reach & target_mask[:, :, None]).any(dim=1, keepdim=True)  # [B, 1, U]
                    shared_latent = (lat_reach & tgt_lat).any(dim=2)
                kf_eligible = cov_active & ~descendant & ~shared_latent
        elif (
            not has_disqualifying_meta
            and coupling_keys == {"fluid_queue_coupled"}
            and isinstance(state.meta.get("fluid_queue_coupled"), dict)
        ):
            from .graph import compute_fq_row_sha256

            fq = state.meta["fluid_queue_coupled"]
            fq_src_map = state.meta.get("_signal_source_id")
            cur_fq_src = fq_src_map.get(self.in_key) if isinstance(fq_src_map, dict) else None
            obs_names = fq.get("observable_names", [])
            obs_ids = fq.get("observable_ids")
            fq_dig = fq.get("_fq_row_sha256")
            if (
                not fq.get("__stale__")
                and fq.get("out_key") in (None, self.in_key)
                and (
                    "source_id" in fq
                    and cur_fq_src is not None
                    and int(fq["source_id"]) == int(cur_fq_src)
                )
                and isinstance(obs_names, (list, tuple))
                and isinstance(obs_ids, torch.Tensor)
                and obs_ids.shape == (batch_size, channels)
                and isinstance(fq_dig, torch.Tensor)
                and fq_dig.shape == (batch_size, 32)
                and torch.equal(
                    fq_dig.to(device=device),
                    compute_fq_row_sha256(signal, observable_ids=obs_ids, observable_names=obs_names),
                )
                and "speed" in obs_names
                and "served" in obs_names
                and "utilization" in obs_names
            ):
                oids = obs_ids.to(device=device)
                is_speed = oids == obs_names.index("speed")
                has_served_or_util = (
                    ((oids == obs_names.index("served")) | (oids == obs_names.index("utilization")))
                    & active_ch
                ).any(dim=1, keepdim=True)
                has_speed_target = (is_speed & target_mask).any(dim=1, keepdim=True)
                kf_eligible = cov_active & is_speed & ~has_served_or_util & ~has_speed_target

        known_future_mask = kf_eligible & (
            torch.rand((batch_size, channels), generator=rng, device=device) < self.known_future_prob
        )
        # Protect all planner-granted known-future masks (queue, causal_dag, etc.) with signal digests (R27).
        if bool(known_future_mask.any().item()):
            from .graph import record_fq_kf_authority

            record_fq_kf_authority(
                state.meta,
                contract_key=self.contract_out_key,
                signal_key=self.out_key,
                signal=signal,
            )
            wrote_fq_auth_pc = True
        origin_exp = origin[:, None].expand(batch_size, channels)
        # Preserve authoritative upstream future_cutoff restrictions (< origin or explicit KF cutoffs).
        kf_cutoff = torch.where(
            contract.future_cutoff < origin_exp,
            contract.future_cutoff,
            torch.where(
                contract.known_future_mask,
                contract.future_cutoff,
                torch.full((batch_size, channels), total_len, dtype=torch.int64, device=device),
            ),
        )
        future_cutoff = torch.where(
            active_ch,
            torch.where(
                known_future_mask,
                kf_cutoff,
                torch.minimum(contract.future_cutoff, origin_exp),
            ),
            torch.zeros((batch_size, channels), dtype=torch.int64, device=device),
        )  # [B, C]

        out_contract = contract.replace(
            target_mask=target_mask,
            known_future_mask=known_future_mask,
            origin=origin,
            future_cutoff=future_cutoff,
        )
        state.data[self.out_key] = signal
        state.data[self.contract_out_key] = out_contract
        if not wrote_fq_auth_pc:
            from .graph import retire_fq_kf_authority

            retire_fq_kf_authority(state.meta, self.contract_out_key)
        _propagate_signal_lineage(
            state.meta,
            in_key=self.in_key,
            out_key=self.out_key,
            carry_forecast_meta=True,
            data=(state.data if self.out_key != self.in_key else None),
            contract_out_key=self.contract_out_key,
            incoming_signal=(signal if self.out_key != self.in_key else None),
        )

        channel_roles = torch.where(
            cov_active,
            torch.full((batch_size, channels), COUPLED_COVARIATE_ROLE_ID, dtype=torch.int64, device=device),
            torch.full((batch_size, channels), -1, dtype=torch.int64, device=device),
        )  # [B, C]
        # Retire superseded covariate-only role labels so VariatePermutationView uses channel_roles cleanly.
        state.y.pop("covariate_roles", None)
        label_names_meta = state.meta.setdefault("label_names", {})
        if isinstance(label_names_meta, dict):
            label_names_meta.pop("covariate_roles", None)
            label_names_meta["channel_roles"] = list(EXTENDED_COVARIATE_ROLES)
        state.y["channel_roles"] = channel_roles

        zero_exact = torch.zeros((batch_size, channels), dtype=torch.bool, device=device)
        pc_drv_meta: dict[str, Any] = {
            "out_key": self.out_key,
            "driver_family_names": ["gauss"],
            "driver_family_ids": torch.zeros((batch_size, channels), dtype=torch.int64, device=device),
            "exact_mask": zero_exact,
        }
        pc_src_map = state.meta.get("_signal_source_id", {})
        if isinstance(pc_src_map, dict) and self.out_key in pc_src_map:
            pc_drv_meta["source_id"] = int(pc_src_map[self.out_key])
        state.data["_covariate_exact_mask"] = zero_exact
        state.meta["_covariate_exact_mask_out_key"] = self.out_key
        state.data["_covariate_driver_meta"] = pc_drv_meta
        pc_dm_by_k = dict(state.meta.get("_covariate_driver_meta_by_key", {}))
        pc_dm_by_k[self.out_key] = pc_drv_meta
        state.meta["_covariate_driver_meta_by_key"] = pc_dm_by_k
        pc_ls_by_k = dict(state.meta.get("_covariate_link_state_by_key", {}))
        pc_ls_by_k[self.out_key] = None
        state.meta["_covariate_link_state_by_key"] = pc_ls_by_k
        if isinstance(state.meta.get("_forecast_noised_mask_by_key"), dict):
            fn_ev_p = dict(state.meta["_forecast_noised_mask_by_key"])
            fn_ev_p.pop(self.out_key, None)
            state.meta["_forecast_noised_mask_by_key"] = fn_ev_p
        if state.meta.get("_forecast_exact_evicted_keys"):
            state.meta["_forecast_exact_evicted_keys"] = sorted(
                set(state.meta["_forecast_exact_evicted_keys"]) - {self.out_key}
            )
        if isinstance(state.meta.get("_forecast_exact_evicted_rows_by_key"), dict):
            ev_rc = dict(state.meta["_forecast_exact_evicted_rows_by_key"])
            ev_rc.pop(self.out_key, None)
            state.meta["_forecast_exact_evicted_rows_by_key"] = ev_rc
        state.meta["covariate_roles"] = {
            "role_names": [COUPLED_COVARIATE_ROLE] * channels,
            "role_vocab": list(EXTENDED_COVARIATE_ROLES),
            "num_targets": 0,
            "num_covariates": channels,
            "history_len": self.history_len,
        }
        state.meta["post_coupling_roles"] = {
            "contract_key": self.contract_out_key,
            "target_mask": target_mask,
            "known_future_mask": known_future_mask,
            "kf_eligible_mask": kf_eligible,
            "coupling_keys": sorted(coupling_keys),
            "coupled_covariate_role_id": COUPLED_COVARIATE_ROLE_ID,
        }
        return state


class CovariateForecastNode(ProcessNode):
    """Add issued-vs-true forecast error to continuous ``known_future`` covariates post-origin.

    Note: ``ForecastSpec`` in Phase 2 documentation refers to the configuration
    contract implemented by this node (``ar_phi_range``, ``sigma_base_range``,
    ``growth_exp_range``, ``gain_range``, ``offset_range``,
    ``keep_exact_families``).

    Targets already reacted to the true latent covariates; this node replaces
    only ``t >= contract.origin`` values of eligible continuous
    ``known_future_mask=True`` covariates with::

        issued[t] = gain * true[t] + offset + e[t]

    where ``e[t]`` is a lead-growing AR(1) error generated via
    ``blelloch_affine_scan`` starting at ``e[origin - 1] = 0``. Pre-origin
    history (``t < origin``), target channels, declared ``is_binary=True``
    channels, and optional exact families (``schedule``, ``price``, ``setpoint``, ``calendar``)
    remain bit-identically untouched (excluding ``confounded_proxy``, ``consequence``,
    indirectly modified intermediates, and decoys paired with modified intermediates).

    Lean: ``lean/Aiono/Stochastic/Variance.lean`` (``forecastErrVar_mono``,
    ``forecastErrVar_strictMono_iff``, ``forecastErrVar_clamp_plateau_counterexample``,
    ``covariateForecast_bit_identity``).
    """

    def __init__(
        self,
        *,
        ar_phi_range: tuple[float, float] = (0.5, 0.9),
        sigma_base_range: tuple[float, float] = (0.05, 0.35),
        growth_exp_range: tuple[float, float] = (0.3, 0.7),
        gain_range: tuple[float, float] = (0.9, 1.1),
        offset_range: tuple[float, float] = (-0.15, 0.15),
        keep_exact_families: Sequence[str] = EXACT_FORECAST_FAMILIES,
        in_key: str = "latent",
        contract_key: str = "channel_contract",
        out_key: str = "latent",
        node_name: str = "CovariateForecastNode",
    ) -> None:
        super().__init__()
        phi_lo, phi_hi = validate_range(ar_phi_range, name="ar_phi_range", positive=False)
        if not (-1.0 < phi_lo <= phi_hi < 1.0):
            raise ValueError(f"ar_phi_range must lie strictly inside (-1, 1), got {ar_phi_range!r}.")
        self.ar_phi_range = (phi_lo, phi_hi)
        self.sigma_base_range = validate_range(
            sigma_base_range, name="sigma_base_range", positive=False
        )
        if self.sigma_base_range[0] < 0.0:
            raise ValueError("sigma_base_range must be non-negative.")
        self.growth_exp_range = validate_range(
            growth_exp_range, name="growth_exp_range", positive=False
        )
        if self.growth_exp_range[0] < 0.0:
            raise ValueError("growth_exp_range must be non-negative.")
        self.gain_range = validate_range(gain_range, name="gain_range", positive=True)
        self.offset_range = validate_range(offset_range, name="offset_range", positive=False)
        self.keep_exact_families = tuple(keep_exact_families)
        for name in self.keep_exact_families:
            if name not in SUPPORTED_DRIVER_FAMILIES:
                raise ValueError(
                    f"Unsupported keep_exact_families entry '{name}'; "
                    f"allowed={SUPPORTED_DRIVER_FAMILIES}."
                )
        self.in_key = in_key
        self.contract_key = contract_key
        self.out_key = out_key
        self.node_name = node_name

    def _resolve_exact_exempt_mask(
        self,
        state: ProcessState,
        *,
        batch_size: int,
        channels: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Resolve exact-family exemption mask across combined, standalone, and packed paths."""
        exempt = torch.zeros((batch_size, channels), dtype=torch.bool, device=device)
        if not self.keep_exact_families:
            return exempt

        # 1. Prefer per-output forecast metadata published by CovariateEffectsNode / PackedMixtureNode
        #    / Switch, validating output source_tokens so stale overwritten keys are rejected (M34–M40).
        src_map_fc = state.meta.get("_signal_source_id", {})
        cur_fc_src = src_map_fc.get(self.in_key) if isinstance(src_map_fc, dict) else None
        tok_map_fc = state.meta.get("_signal_source_tokens", {})
        cur_fc_toks = (
            sorted(set(tok_map_fc[self.in_key]))
            if (isinstance(tok_map_fc, dict) and self.in_key in tok_map_fc)
            else None
        )
        fx_map_fc = state.meta.get("_effects_forecast_meta_by_key")
        fx_meta: dict[str, Any] | None = (
            fx_map_fc.get(self.in_key)
            if (isinstance(fx_map_fc, dict) and isinstance(fx_map_fc.get(self.in_key), dict))
            else None
        )
        if fx_meta is not None:
            if (
                "source_tokens" in fx_meta
                and cur_fc_toks is not None
                and sorted(set(fx_meta["source_tokens"])) != cur_fc_toks
            ):
                fx_meta = None
            elif (
                "source_id" in fx_meta
                and cur_fc_src is not None
                and int(fx_meta["source_id"]) != int(cur_fc_src)
            ):
                fx_meta = None
            elif (
                isinstance(fx_meta.get("full_exact_mask"), torch.Tensor)
                and fx_meta["full_exact_mask"].shape != (batch_size, channels)
            ):
                fx_meta = None

        fx_non_raw_mask: torch.Tensor | None = None
        partial_ev_rows_fc: torch.Tensor | None = None
        if fx_meta is not None:
            link_state: dict[str, Any] | None = fx_meta.get("link_state")
            raw_nr = fx_meta.get("non_raw_role_mask")
            if isinstance(raw_nr, torch.Tensor) and raw_nr.ndim == 2 and raw_nr.shape[0] == batch_size and raw_nr.shape[1] <= channels:
                fx_non_raw_mask = raw_nr
            fam_names = list(fx_meta.get("driver_family_names", []))
            cand_fx_ids = fx_meta.get("driver_family_ids")
            fam_ids: torch.Tensor | None = (
                cand_fx_ids
                if (
                    isinstance(cand_fx_ids, torch.Tensor)
                    and cand_fx_ids.shape[0] == batch_size
                    and cand_fx_ids.shape[1] <= channels
                )
                else None
            )
            raw_exact: torch.Tensor | None = fx_meta.get("full_exact_mask")
            drv_meta: dict[str, Any] | None = None
        else:
            # 2. Standalone / legacy path: validate owning key, eviction status, and source_id (M34, H3, M3, R20 M3).
            is_evicted_fc = self.in_key in state.meta.get("_forecast_exact_evicted_keys", ())
            ev_rows_fc_map = state.meta.get("_forecast_exact_evicted_rows_by_key")
            raw_ev_rows_fc = (
                ev_rows_fc_map.get(self.in_key)
                if (is_evicted_fc and isinstance(ev_rows_fc_map, dict))
                else None
            )
            partial_ev_rows_fc = (
                raw_ev_rows_fc.to(device=device, dtype=torch.bool)
                if (
                    is_evicted_fc
                    and isinstance(raw_ev_rows_fc, torch.Tensor)
                    and raw_ev_rows_fc.ndim == 1
                    and raw_ev_rows_fc.shape == (batch_size,)
                    and not bool(raw_ev_rows_fc.all().item())
                )
                else None
            )
            if is_evicted_fc and partial_ev_rows_fc is None:
                link_state = None
                drv_meta = None
                raw_exact = None
                fam_names = []
                fam_ids = None
            else:
                dm_by_k = state.meta.get("_covariate_driver_meta_by_key")
                ls_by_k = state.meta.get("_covariate_link_state_by_key")
                link_state = (
                    ls_by_k[self.in_key]
                    if (isinstance(ls_by_k, dict) and self.in_key in ls_by_k)
                    else None
                )
                if isinstance(link_state, dict) and link_state.get("__incompatible_roles__"):
                    raise ValueError(
                        f"{self.node_name} cannot consume '{self.in_key}': active upstream branches "
                        "have incompatible covariate structural role layouts."
                    )
                if isinstance(link_state, dict) and "source_id" in link_state and cur_fc_src is not None:
                    if int(link_state["source_id"]) != int(cur_fc_src):
                        link_state = None
                drv_meta = (
                    dm_by_k[self.in_key]
                    if (isinstance(dm_by_k, dict) and self.in_key in dm_by_k)
                    else None
                )
                if isinstance(drv_meta, dict) and "source_id" in drv_meta and cur_fc_src is not None:
                    if int(drv_meta["source_id"]) != int(cur_fc_src):
                        drv_meta = None
                if link_state is None and not (isinstance(ls_by_k, dict) and self.in_key in ls_by_k):
                    cand_ls = state.data.get("_covariate_link_state")
                    if isinstance(cand_ls, dict) and cand_ls.get("out_key") in (None, self.in_key):
                        if "source_id" not in cand_ls or cur_fc_src is None or int(cand_ls["source_id"]) == int(cur_fc_src):
                            link_state = cand_ls
                if drv_meta is None and not (isinstance(dm_by_k, dict) and self.in_key in dm_by_k):
                    cand_dm = state.data.get("_covariate_driver_meta")
                    if isinstance(cand_dm, dict) and cand_dm.get("out_key") in (None, self.in_key):
                        if "source_id" not in cand_dm or cur_fc_src is None or int(cand_dm["source_id"]) == int(cur_fc_src):
                            drv_meta = cand_dm
                raw_exact_owner = state.meta.get("_covariate_exact_mask_out_key")
                raw_exact = (
                    state.data.get("_covariate_exact_mask")
                    if raw_exact_owner == self.in_key
                    else None
                )
                fam_names = []
                fam_ids = None
                if isinstance(link_state, dict):
                    cand_ids = link_state.get("driver_family_ids")
                    if isinstance(cand_ids, torch.Tensor) and cand_ids.shape[0] == batch_size:
                        fam_names = list(link_state.get("driver_family_names", []))
                        fam_ids = cand_ids
                if fam_ids is None and isinstance(drv_meta, dict):
                    cand_ids = drv_meta.get("driver_family_ids")
                    if isinstance(cand_ids, torch.Tensor) and cand_ids.shape[0] == batch_size:
                        fam_names = list(drv_meta.get("driver_family_names", []))
                        fam_ids = cand_ids

        def _clear_non_raw_roles(mask: torch.Tensor, num_cov: int) -> None:
            cov_start = channels - num_cov
            if fx_non_raw_mask is not None and fx_non_raw_mask.shape == (batch_size, num_cov):
                mask[:, cov_start:] = mask[:, cov_start:] & ~fx_non_raw_mask.to(
                    device=device, dtype=torch.bool
                )
            if not isinstance(link_state, dict):
                return
            excluded_cols: set[int] = {
                int(i) for i in link_state.get("proxy_indices", [])
            }
            excluded_cols.update(int(i) for i in link_state.get("consequence_indices", []))
            intermediate_dsts = {
                int(s["dst"]) for s in link_state.get("indirect_specs", [])
            }
            excluded_cols.update(intermediate_dsts)
            for dec_idx, gen_idx in link_state.get("matched_decoy_pairs", {}).items():
                if int(gen_idx) in intermediate_dsts:
                    excluded_cols.add(int(dec_idx))
            for col_idx in excluded_cols:
                mask[:, cov_start + col_idx] = False

        if isinstance(fam_ids, torch.Tensor) and fam_ids.shape[1] > channels:
            fam_ids = None
        fn_map_fc = state.meta.get("_forecast_noised_mask_by_key")
        standalone_noised: torch.Tensor | None = None
        if isinstance(fn_map_fc, dict) and self.in_key in fn_map_fc:
            cand_fn = fn_map_fc[self.in_key]
            if (
                isinstance(cand_fn, dict)
                and isinstance(cand_fn.get("mask"), torch.Tensor)
                and cand_fn["mask"].shape == (batch_size, channels)
                and (
                    "source_tokens" not in cand_fn
                    or cur_fc_toks is None
                    or sorted(set(cand_fn["source_tokens"])) == cur_fc_toks
                )
            ):
                standalone_noised = cand_fn["mask"].to(device=device, dtype=torch.bool)
        if isinstance(raw_exact, torch.Tensor) and raw_exact.shape == (batch_size, channels):
            noised_prev = (
                fx_meta.get("forecast_noised_mask")
                if (fx_meta is not None and isinstance(fx_meta.get("forecast_noised_mask"), torch.Tensor))
                else standalone_noised
            )
            # When using default EXACT_FORECAST_FAMILIES, raw_exact already excludes non-raw roles.
            if self.keep_exact_families == EXACT_FORECAST_FAMILIES:
                out_mask = raw_exact.clone()
                if fam_ids is not None:
                    _clear_non_raw_roles(out_mask, int(fam_ids.shape[1]))
                if noised_prev is not None and noised_prev.shape == (batch_size, channels):
                    out_mask = out_mask & ~noised_prev.to(device=device, dtype=torch.bool)
                if partial_ev_rows_fc is not None:
                    out_mask = out_mask & ~partial_ev_rows_fc[:, None]
                return out_mask
            if fam_ids is None:
                raise ValueError(
                    f"{self.node_name} configured custom keep_exact_families={self.keep_exact_families} "
                    f"for '{self.in_key}' but no matching driver-family IDs were available."
                )
            num_cov = int(fam_ids.shape[1])
            custom = torch.zeros((batch_size, num_cov), dtype=torch.bool, device=device)
            for name in self.keep_exact_families:
                if name in fam_names:
                    custom = custom | (fam_ids == fam_names.index(name))
            exempt[:, channels - num_cov :] = custom
            _clear_non_raw_roles(exempt, num_cov)
            if noised_prev is not None and noised_prev.shape == (batch_size, channels):
                exempt = exempt & ~noised_prev.to(device=device, dtype=torch.bool)
            if partial_ev_rows_fc is not None:
                exempt = exempt & ~partial_ev_rows_fc[:, None]
            return exempt

        if fam_ids is not None and fam_ids.shape[1] <= channels:
            num_cov = int(fam_ids.shape[1])
            cov_exempt = torch.zeros((batch_size, num_cov), dtype=torch.bool, device=device)
            for name in self.keep_exact_families:
                if name in fam_names:
                    cov_exempt = cov_exempt | (fam_ids == fam_names.index(name))
            src_dict = link_state if isinstance(link_state, dict) else drv_meta
            if (
                self.keep_exact_families == EXACT_FORECAST_FAMILIES
                and isinstance(src_dict, dict)
                and isinstance(src_dict.get("exact_mask"), torch.Tensor)
                and src_dict["exact_mask"].shape == (batch_size, num_cov)
            ):
                cov_exempt = src_dict["exact_mask"]
            exempt[:, channels - num_cov :] = cov_exempt
            _clear_non_raw_roles(exempt, num_cov)
            if standalone_noised is not None:
                exempt = exempt & ~standalone_noised
            if partial_ev_rows_fc is not None:
                exempt = exempt & ~partial_ev_rows_fc[:, None]
            return exempt

        raise ValueError(
            f"{self.node_name} configured keep_exact_families={self.keep_exact_families} "
            "but no matching driver-family metadata was found in state.data. "
            "Pass keep_exact_families=() explicitly when running on external tensors."
        )

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply post-origin forecast error strictly to eligible continuous future-known covariates."""
        self._record_seed(state, rng)
        if self.in_key not in state.data or self.contract_key not in state.data:
            raise ValueError(
                f"{self.node_name} requires '{self.in_key}' and '{self.contract_key}' in state.data."
            )
        signal = state.data[self.in_key]  # [B, C, T]
        contract = state.data[self.contract_key]
        if not isinstance(contract, ChannelContract):
            raise TypeError(
                f"{self.node_name} expects '{self.contract_key}' to be a ChannelContract."
            )
        contract.validate_for_signal(signal, name=self.node_name)

        batch_size, channels, seq_len = signal.shape
        device = signal.device
        exempt = self._resolve_exact_exempt_mask(
            state, batch_size=batch_size, channels=channels, device=device
        )
        fx_map_al = state.meta.get("_effects_forecast_meta_by_key")
        fx_al = (
            fx_map_al.get(self.in_key)
            if (isinstance(fx_map_al, dict) and isinstance(fx_map_al.get(self.in_key), dict))
            else None
        )
        tok_map_al = state.meta.get("_signal_source_tokens", {})
        cur_al_toks = (
            sorted(set(tok_map_al[self.in_key]))
            if (isinstance(tok_map_al, dict) and self.in_key in tok_map_al)
            else None
        )
        src_map_al = state.meta.get("_signal_source_id", {})
        cur_al_src = src_map_al.get(self.in_key) if isinstance(src_map_al, dict) else None
        if fx_al is not None and (
            (
                "source_tokens" in fx_al
                and cur_al_toks is not None
                and sorted(set(fx_al["source_tokens"])) != cur_al_toks
            )
            or (
                "source_id" in fx_al
                and cur_al_src is not None
                and int(fx_al["source_id"]) != int(cur_al_src)
            )
        ):
            fx_al = None
        if fx_al is not None:
            ae_fx = fx_al.get("always_exempt")
            if isinstance(ae_fx, torch.Tensor) and ae_fx.shape == (batch_size, channels):
                exempt = exempt | ae_fx.to(device=device, dtype=torch.bool)
        else:
            always_exempt = state.data.get("_covariate_exempt_always_mask")
            always_key = state.meta.get("_covariate_exempt_always_mask_out_key")
            if (
                always_key == self.in_key
                and isinstance(always_exempt, torch.Tensor)
                and always_exempt.shape == (batch_size, channels)
            ):
                exempt = exempt | always_exempt.to(device=device, dtype=torch.bool)
            else:
                cal_ex_by_k = state.meta.get("_calendar_exempt_cov_mask_by_key")
                if isinstance(cal_ex_by_k, dict) and self.in_key in cal_ex_by_k:
                    cal_only_exempt = cal_ex_by_k[self.in_key]
                    if (
                        isinstance(cal_only_exempt, torch.Tensor)
                        and cal_only_exempt.shape == (batch_size, channels)
                    ):
                        exempt = exempt | cal_only_exempt.to(device=device, dtype=torch.bool)
                else:
                    cal_only_key = state.meta.get("_calendar_exempt_cov_mask_out_key")
                    cal_only_exempt = state.data.get("_calendar_exempt_cov_mask")
                    if (
                        cal_only_key == self.in_key
                        and isinstance(cal_only_exempt, torch.Tensor)
                        and cal_only_exempt.shape == (batch_size, channels)
                    ):
                        exempt = exempt | cal_only_exempt.to(device=device, dtype=torch.bool)

        assert contract.is_categorical is not None
        eligible = (
            contract.channel_mask
            & contract.known_future_mask
            & ~contract.target_mask
            & ~contract.is_binary
            & ~contract.is_categorical
            & ~exempt
        )  # [B, C]

        origin = contract.origin  # [B]
        time_idx = torch.arange(seq_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, T]
        is_future = time_idx >= origin[:, None, None]  # [B, 1, T]

        ar_phi = sample_uniform_range(self.ar_phi_range, (batch_size, channels, 1), rng=rng, device=device)
        sigma_base = sample_uniform_range(
            self.sigma_base_range, (batch_size, channels, 1), rng=rng, device=device
        )
        growth_exp = sample_uniform_range(
            self.growth_exp_range, (batch_size, channels, 1), rng=rng, device=device
        )
        gain = sample_uniform_range(self.gain_range, (batch_size, channels, 1), rng=rng, device=device)
        offset = sample_uniform_range(self.offset_range, (batch_size, channels, 1), rng=rng, device=device)

        lead_step = (time_idx - origin[:, None, None] + 1).clamp(min=0).to(dtype=torch.float32)  # [B, 1, T]
        horizon = (seq_len - origin[:, None, None]).clamp(min=1).to(dtype=torch.float32)  # [B, 1, 1]
        sigma_t = sigma_base * (lead_step / horizon).clamp(min=1e-6).pow(growth_exp)  # [B, C, T]
        eps = torch.randn((batch_size, channels, seq_len), generator=rng, device=device)  # [B, C, T]

        a_coeff = torch.where(is_future, ar_phi.expand(batch_size, channels, seq_len), torch.zeros_like(eps))
        b_force = torch.where(is_future, sigma_t * eps, torch.zeros_like(eps))
        ar_err = blelloch_affine_scan(a_coeff, b_force)  # [B, C, T]

        issued = gain * signal + offset + ar_err  # [B, C, T]
        update_mask = eligible[:, :, None] & is_future  # [B, C, T]
        out_x = torch.where(update_mask, issued, signal)  # [B, C, T]

        state.data[self.out_key] = out_x
        state.data[self.contract_key] = contract
        from .graph import refresh_fq_kf_authority

        refresh_fq_kf_authority(
            state.meta,
            in_key=self.in_key,
            out_key=self.out_key,
            old_signal=signal,
            new_signal=out_x,
            contract_key=self.contract_key,
        )
        _propagate_signal_lineage(
            state.meta,
            in_key=self.in_key,
            out_key=self.out_key,
            carry_forecast_meta=True,
            data=(state.data if self.out_key != self.in_key else None),
            contract_out_key=None,
            incoming_signal=(out_x if self.out_key != self.in_key else None),
        )
        tok_after = state.meta.get("_signal_source_tokens", {})
        out_toks_fc = (
            list(tok_after[self.out_key])
            if (isinstance(tok_after, dict) and self.out_key in tok_after)
            else None
        )
        fn_after_map = (
            dict(state.meta["_forecast_noised_mask_by_key"])
            if isinstance(state.meta.get("_forecast_noised_mask_by_key"), dict)
            else {}
        )
        prev_fn_entry = fn_after_map.get(self.out_key)
        prev_fn_valid = (
            isinstance(prev_fn_entry, dict)
            and isinstance(prev_fn_entry.get("mask"), torch.Tensor)
            and prev_fn_entry["mask"].shape == (batch_size, channels)
            and (
                "source_tokens" not in prev_fn_entry
                or out_toks_fc is None
                or sorted(set(prev_fn_entry["source_tokens"])) == sorted(set(out_toks_fc))
            )
        )
        prev_fn_mask = prev_fn_entry["mask"] if prev_fn_valid else None
        new_fn_entry: dict[str, Any] = {
            "mask": (prev_fn_mask.to(device=device, dtype=torch.bool) | eligible)
            if prev_fn_mask is not None
            else eligible.clone(),
        }
        if out_toks_fc is not None:
            new_fn_entry["source_tokens"] = out_toks_fc
        fn_after_map[self.out_key] = new_fn_entry
        state.meta["_forecast_noised_mask_by_key"] = fn_after_map
        fx_after_map = state.meta.get("_effects_forecast_meta_by_key")
        if isinstance(fx_after_map, dict) and isinstance(fx_after_map.get(self.out_key), dict):
            fx_after_map = dict(fx_after_map)
            fx_after = dict(fx_after_map[self.out_key])
            if (
                isinstance(fx_after.get("full_exact_mask"), torch.Tensor)
                and fx_after["full_exact_mask"].shape == (batch_size, channels)
            ):
                fx_after["full_exact_mask"] = fx_after["full_exact_mask"].to(
                    device=device, dtype=torch.bool
                ) & ~eligible
            prev_noised = fx_after.get("forecast_noised_mask")
            if isinstance(prev_noised, torch.Tensor) and prev_noised.shape == (batch_size, channels):
                fx_after["forecast_noised_mask"] = prev_noised.to(device=device, dtype=torch.bool) | eligible
            else:
                fx_after["forecast_noised_mask"] = eligible.clone()
            fx_after_map[self.out_key] = fx_after
            state.meta["_effects_forecast_meta_by_key"] = fx_after_map
        state.meta["covariate_forecast"] = {
            "eligible_mask": eligible,
            "ar_phi": ar_phi.squeeze(-1),
            "sigma_base": sigma_base.squeeze(-1),
            "growth_exp": growth_exp.squeeze(-1),
            "gain": gain.squeeze(-1),
            "offset": offset.squeeze(-1),
            "keep_exact_families": list(self.keep_exact_families),
        }
        utils_invalidate_oracle_meta(state.meta, reason=self.node_name)
        return state


def build_tier1_covariate_pipeline(
    *,
    seq_len: int = 256,
    history_len: int = 128,
    num_targets: int = 2,
    roles: Sequence[str] | None = None,
    num_covariates: int = 5,
    driver_families: Sequence[str] = DEFAULT_DRIVER_FAMILIES,
    effect_modes: Sequence[str] = SUPPORTED_EFFECT_MODES,
    origin_frac_range: tuple[float, float] = (0.35, 0.75),
    enable_lead: bool = True,
    with_coupling: bool = True,
    active_channels_range: tuple[int, int] | None = None,
    p_future_cut: float = 0.0,
) -> Any:
    """Build a complete Phase 2 Tier-1 covariate + causal intervention ``SynthPipeline``.

    Wires: ``build_tier1_root_mixture`` -> optional Tier-1 target coupling ->
    ``LinkedDriversNode`` (shared ``origin``) -> ``CovariateEffectsNode`` ->
    ``HistoryCropNode`` -> ``CovariateForecastNode`` -> ``DenseLatentView``
    (and optional ``FutureCutoffView``).

    Coordinate note:
        ``InterventionSpec.t_start`` / ``t_end`` operate in pre-crop
        ``[0, history_len + seq_len)`` coordinates. When ``with_coupling=True``,
        upstream ``CausalLaggedSCMNode`` edges execute before
        ``CovariateEffectsNode``, so target-channel ``do(target)`` interventions
        fail fast on SCM-coupled rows; pass ``with_coupling=False`` for direct
        ``do(target)`` experiments.
    """
    from ..core.pipeline import SynthPipeline
    from ..views.artifacts import FutureCutoffView
    from ..views.base import ViewChain
    from ..views.dense import DenseLatentView
    from .coupling import (
        CausalLaggedSCMNode,
        CointegrationCouplingNode,
        FunctionalCouplingNode,
        HistoryCropNode,
        IdentityCouplingNode,
        LinearFactorCouplingNode,
        RegimeCouplingNode,
        VariableChannelCountNode,
    )
    from .graph import PackedMixtureNode, ProcessGraph
    from .stochastic import build_tier1_root_mixture

    if p_future_cut < 0.0 or p_future_cut > 1.0:
        raise ValueError(f"p_future_cut must lie in [0, 1], got {p_future_cut}.")

    ops: list[Any] = [
        build_tier1_root_mixture(
            seq_len=seq_len,
            history_len=history_len,
            channels=num_targets,
        )
    ]
    if active_channels_range is not None:
        min_v, max_v = active_channels_range
        ops.append(
            VariableChannelCountNode(min_channels=min_v, max_channels=max_v)
        )
    if with_coupling and num_targets > 1:
        ops.append(
            PackedMixtureNode(
                families={
                    "identity": IdentityCouplingNode(),
                    "linear": LinearFactorCouplingNode(mode="power_law"),
                    "functional": FunctionalCouplingNode(),
                    "scm": CausalLaggedSCMNode(
                        history_len=history_len, num_hops=2, min_lag=1, max_lag=8
                    ),
                    "coint": CointegrationCouplingNode(),
                    "regime": RegimeCouplingNode(lag=2),
                },
                output_keys={"latent", "channel_contract"},
                family_key="coupling_family_id",
                history_len=history_len,
            )
        )
    ops.extend(
        [
            LinkedDriversNode(
                seq_len=seq_len,
                history_len=history_len,
                roles=roles,
                num_covariates=num_covariates,
                families=driver_families,
                origin_frac_range=origin_frac_range,
            ),
            CovariateEffectsNode(
                history_len=history_len,
                modes=effect_modes,
                enable_lead=enable_lead,
            ),
            HistoryCropNode(history_len=history_len),
            CovariateForecastNode(),
        ]
    )
    process = ProcessGraph(
        name="Tier1CovariateProcess",
        outputs={"latent", "channel_contract"},
        base_meta={
            "seq_len": seq_len,
            "history_len": history_len,
            "num_targets": num_targets,
            "num_covariates": len(roles) if roles is not None else num_covariates,
        },
        graph=ops,
    )
    views: dict[str, Any] = {"clean": DenseLatentView()}
    if p_future_cut > 0.0:
        views["cutoff"] = ViewChain(
            DenseLatentView(),
            FutureCutoffView(p_future_cut=p_future_cut),
        )
    return SynthPipeline(process=process, views=views)


def _build_v2_pipeline_impl(
    *,
    process_name: str,
    seq_len: int,
    history_len: int,
    num_targets: int,
    roles: Sequence[str],
    driver_families: Sequence[str],
    effect_modes: Sequence[str],
    multi_effect_prob: float,
    target_forecast_proxy_prob: float,
    origin_frac_range: tuple[float, float],
    enable_lead: bool,
    with_coupling: bool,
    active_channels_range: tuple[int, int] | None,
    permute_channels: bool,
    p_future_cut: float,
    schedule_mode: Literal["multinomial", "deterministic_quota"],
    validate_branch_isolation: bool,
    validate_intermediate_contracts: bool,
    compute_provenance_digest: bool,
    pack_kernels: bool,
    pack_distributions: bool,
    pack_families: bool,
    edge_chunk_size: int | None,
    record_opt_meta: bool,
) -> SynthPipeline:
    from ..core.pipeline import SynthPipeline
    from ..views.artifacts import FutureCutoffView, VariatePermutationView
    from ..views.base import ViewChain
    from ..views.dense import DenseLatentView
    from .coupling import (
        CausalLaggedSCMNode,
        CointegrationCouplingNode,
        FunctionalCouplingNode,
        HistoryCropNode,
        IdentityCouplingNode,
        LinearFactorCouplingNode,
        RegimeCouplingNode,
        VariableChannelCountNode,
    )
    from .graph import PackedMixtureNode, ProcessGraph
    from .stochastic import build_tier1_root_mixture

    if p_future_cut < 0.0 or p_future_cut > 1.0:
        raise ValueError(f"p_future_cut must lie in [0, 1], got {p_future_cut}.")

    eff_active_range = (
        active_channels_range if active_channels_range is not None else (1, num_targets)
    )
    ops: list[Any] = [
        build_tier1_root_mixture(
            seq_len=seq_len,
            history_len=history_len,
            channels=num_targets,
            schedule_mode=schedule_mode,
            validate_branch_isolation=validate_branch_isolation,
            validate_intermediate_contracts=validate_intermediate_contracts,
            pack_kernels=pack_kernels,
            pack_distributions=pack_distributions,
        ),
        VariableChannelCountNode(
            min_channels=eff_active_range[0],
            max_channels=eff_active_range[1],
        ),
    ]
    if with_coupling and num_targets > 1:
        ops.append(
            PackedMixtureNode(
                families={
                    "identity": IdentityCouplingNode(),
                    "linear": LinearFactorCouplingNode(mode="power_law"),
                    "functional": FunctionalCouplingNode(max_lag=4, history_len=history_len),
                    "scm": CausalLaggedSCMNode(
                        history_len=history_len,
                        num_hops=2,
                        min_lag=1,
                        max_lag=8,
                        compute_provenance_digest=compute_provenance_digest,
                    ),
                    "coint": CointegrationCouplingNode(
                        preserve_residuals=True, history_len=history_len
                    ),
                    "regime": RegimeCouplingNode(lag=2),
                },
                output_keys={"latent", "channel_contract"},
                family_key="coupling_family_id",
                history_len=history_len,
                schedule_mode=schedule_mode,
                validate_branch_isolation=validate_branch_isolation,
                validate_intermediate_contracts=validate_intermediate_contracts,
            )
        )
    ops.extend(
        [
            LinkedDriversNode(
                seq_len=seq_len,
                history_len=history_len,
                roles=roles,
                families=driver_families,
                origin_frac_range=origin_frac_range,
                pack_families=pack_families,
            ),
            CovariateEffectsNode(
                history_len=history_len,
                modes=effect_modes,
                enable_lead=enable_lead,
                multi_effect_prob=multi_effect_prob,
                target_forecast_proxy_prob=target_forecast_proxy_prob,
                edge_chunk_size=edge_chunk_size,
            ),
            HistoryCropNode(history_len=history_len),
            CovariateForecastNode(),
        ]
    )
    base_meta: dict[str, Any] = {
        "seq_len": seq_len,
        "history_len": history_len,
        "num_targets": num_targets,
        "num_covariates": len(roles),
        "active_channels_range": list(eff_active_range),
        "permute_channels": bool(permute_channels),
    }
    if record_opt_meta:
        base_meta.update(
            {
                "schedule_mode": schedule_mode,
                "validate_branch_isolation": validate_branch_isolation,
                "validate_intermediate_contracts": validate_intermediate_contracts,
                "compute_provenance_digest": compute_provenance_digest,
                "pack_kernels": pack_kernels,
                "pack_distributions": pack_distributions,
                "pack_families": pack_families,
                "edge_chunk_size": edge_chunk_size,
            }
        )
    process = ProcessGraph(
        name=process_name,
        outputs={"latent", "channel_contract"},
        base_meta=base_meta,
        graph=ops,
        validate_intermediate_contracts=validate_intermediate_contracts,
    )
    if permute_channels:
        clean_view: Any = ViewChain(
            DenseLatentView(),
            VariatePermutationView(share_across_views=True),
            validate_intermediate_contracts=validate_intermediate_contracts,
        )
    else:
        clean_view = DenseLatentView()
    views: dict[str, Any] = {"clean": clean_view}
    if p_future_cut > 0.0:
        cutoff_steps: list[Any] = [
            DenseLatentView(),
            FutureCutoffView(p_future_cut=p_future_cut),
        ]
        if permute_channels:
            cutoff_steps.append(VariatePermutationView(share_across_views=True))
        views["cutoff"] = ViewChain(
            *cutoff_steps,
            validate_intermediate_contracts=validate_intermediate_contracts,
        )
    return SynthPipeline(
        process=process,
        views=views,
        validate_intermediate_contracts=validate_intermediate_contracts,
    )


def build_v2_covariate_pipeline(
    *,
    seq_len: int = 256,
    history_len: int = 128,
    num_targets: int = 4,
    roles: Sequence[str] = (
        "genuine_driver",
        "genuine_driver",
        "confounded_proxy",
        "consequence",
        "indirect_cause",
        "independent_decoy",
    ),
    driver_families: Sequence[str] = DEFAULT_DRIVER_FAMILIES,
    effect_modes: Sequence[str] = SUPPORTED_EFFECT_MODES,
    multi_effect_prob: float = 0.0,
    target_forecast_proxy_prob: float = 0.0,
    origin_frac_range: tuple[float, float] = (0.35, 0.75),
    enable_lead: bool = True,
    with_coupling: bool = True,
    active_channels_range: tuple[int, int] | None = None,
    permute_channels: bool = True,
    p_future_cut: float = 0.0,
) -> SynthPipeline:
    """Build the Aionoscope v2 covariate ``SynthPipeline`` preset.

    Uses 6 covariates by default (2 ``genuine_driver`` channels so direct binary
    drivers work alongside ``indirect_cause``), variable active target width,
    updated Phase 5 couplings (shared-source ``FunctionalCouplingNode`` and
    root-preserving ``CointegrationCouplingNode``), and optional shared
    ``VariatePermutationView`` across ``clean`` and ``cutoff`` views.
    """
    return _build_v2_pipeline_impl(
        process_name="V2CovariateProcess",
        seq_len=seq_len,
        history_len=history_len,
        num_targets=num_targets,
        roles=roles,
        driver_families=driver_families,
        effect_modes=effect_modes,
        multi_effect_prob=multi_effect_prob,
        target_forecast_proxy_prob=target_forecast_proxy_prob,
        origin_frac_range=origin_frac_range,
        enable_lead=enable_lead,
        with_coupling=with_coupling,
        active_channels_range=active_channels_range,
        permute_channels=permute_channels,
        p_future_cut=p_future_cut,
        schedule_mode="multinomial",
        validate_branch_isolation=True,
        validate_intermediate_contracts=True,
        compute_provenance_digest=True,
        pack_kernels=False,
        pack_distributions=False,
        pack_families=False,
        edge_chunk_size=None,
        record_opt_meta=False,
    )


def build_v2_fast_pipeline(
    *,
    seq_len: int = 256,
    history_len: int = 128,
    num_targets: int = 4,
    roles: Sequence[str] = (
        "genuine_driver",
        "genuine_driver",
        "confounded_proxy",
        "consequence",
        "indirect_cause",
        "independent_decoy",
    ),
    driver_families: Sequence[str] = DEFAULT_DRIVER_FAMILIES,
    effect_modes: Sequence[str] = SUPPORTED_EFFECT_MODES,
    multi_effect_prob: float = 0.0,
    target_forecast_proxy_prob: float = 0.0,
    origin_frac_range: tuple[float, float] = (0.35, 0.75),
    enable_lead: bool = True,
    with_coupling: bool = True,
    active_channels_range: tuple[int, int] | None = None,
    permute_channels: bool = True,
    p_future_cut: float = 0.0,
    schedule_mode: Literal["multinomial", "deterministic_quota"] = "deterministic_quota",
    validate_branch_isolation: bool = False,
    validate_intermediate_contracts: bool = False,
    compute_provenance_digest: bool = False,
    pack_kernels: bool = False,
    pack_distributions: bool = False,
    pack_families: bool = False,
    edge_chunk_size: int | None = None,
) -> SynthPipeline:
    """Build the Phase 6A GPU-optimized Aionoscope v2 ``SynthPipeline``.

    Returns a plain ``SynthPipeline``; configure super-batch pooling separately
    via ``SuperBatchPool`` (or ``SynthBatchIterableDataset(..., pool_steps=...)``).
    Default optimization flags are grounded in Nebius H200 Spot and H100 Spot
    ablation benchmarks (`scripts/bench_phase6a_speedup.py`).

    Note:
        Combining ``validate_branch_isolation=False`` with
        ``schedule_mode="deterministic_quota"`` lowers unpooled latency on
        large batches (e.g. ``B=256``). On its own (``step1a -> step1b``),
        ``deterministic_quota`` is roughly neutral for ``B >= 64`` (``-3.2%``
        to ``+2.0%``) and slower on small unpooled batches (e.g. ``+22%`` at
        ``B=16``) because systematic apportionment spreads rows across more
        distinct active families.
    """
    return _build_v2_pipeline_impl(
        process_name="V2FastCovariateProcess",
        seq_len=seq_len,
        history_len=history_len,
        num_targets=num_targets,
        roles=roles,
        driver_families=driver_families,
        effect_modes=effect_modes,
        multi_effect_prob=multi_effect_prob,
        target_forecast_proxy_prob=target_forecast_proxy_prob,
        origin_frac_range=origin_frac_range,
        enable_lead=enable_lead,
        with_coupling=with_coupling,
        active_channels_range=active_channels_range,
        permute_channels=permute_channels,
        p_future_cut=p_future_cut,
        schedule_mode=schedule_mode,
        validate_branch_isolation=validate_branch_isolation,
        validate_intermediate_contracts=validate_intermediate_contracts,
        compute_provenance_digest=compute_provenance_digest,
        pack_kernels=pack_kernels,
        pack_distributions=pack_distributions,
        pack_families=pack_families,
        edge_chunk_size=edge_chunk_size,
        record_opt_meta=True,
    )
