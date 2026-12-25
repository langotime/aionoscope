"""Dedicated O(L) 3D sparse long-range precedent generator for L = 64k..1M.

Clean-room PyTorch implementation (zero third-party donors, zero 4D allocations,
zero CUDA ``scatter_add_`` calls). Streams stationary AR(1) + smooth seasonal +
normalized drift backgrounds in bounded 3D chunks ``[B, C_tgt, chunk_size]``
using a stateless SplitMix64 Box-Muller innovation stream in ``float64`` so
outputs, events, and contracts are invariant across arbitrary ``chunk_size >= 1``.

Visible-coordinate contract:
    Unlike Tier-1 ``H + L`` roots paired with ``HistoryCropNode``,
    ``LongRangePrecedentNode`` initializes its stationary AR(1) background
    directly at exact stationary ``y0 ~ N(0, 1)`` (zero burn-in) and emits
    visible ``[B, C_total, seq_len]`` directly. Consequently,
    ``InterventionSpec.t_start`` / ``t_end`` operate in visible ``[0, seq_len)``
    coordinates.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import torch

from ..core.pipeline import SynthPipeline
from ..core.rng import rng_derive_seed, rng_split
from ..core.types import (
    ChannelContract,
    InterventionSpec,
    apply_channel_intervention,
)
from ..views.artifacts import FutureCutoffView, VariatePermutationView
from ..views.base import ViewChain
from ..views.dense import DenseLatentView
from ._scan import _fp32_no_autocast, blelloch_affine_scan
from ._tier1_common import sample_uniform_range, validate_range, validate_unique_names
from .covariates import (
    COVARIATE_ROLE_TO_ID,
    SUPPORTED_COVARIATE_ROLES,
    _partition_interventions_for_effects,
    _update_is_binary_after_intervention,
)
from .graph import (
    ProcessGraph,
    ProcessNode,
    ProcessState,
    _resolve_device,
    invalidate_fq_if_owner,
    retire_fq_kf_authority,
)

SUPPORTED_LONG_RANGE_EFFECT_MODES: tuple[str, ...] = (
    "step_shift",
    "exp_decay",
    "rebound_pulse",
    "multiplicative_dip",
)
LONG_RANGE_ROLE_GENUINE: str = "genuine_driver"
LONG_RANGE_ROLE_DISTRACTOR: str = "independent_decoy"

_MODE_TO_ID: dict[str, int] = {
    mode: idx for idx, mode in enumerate(SUPPORTED_LONG_RANGE_EFFECT_MODES)
}
_DIP_CLAMP_LOW: float = -0.7
_DIP_CLAMP_HIGH: float = 1.5
_MAX_DIP_ALPHA: float = 0.7  # Matches abs(_DIP_CLAMP_LOW) so negative dips never silently saturate.
_MIN_SEQ_LEN: int = 16


def _to_signed_i64(value: int) -> int:
    """Convert an unsigned 64-bit constant into signed two's-complement ``int64``."""
    masked = value & ((1 << 64) - 1)
    return masked - (1 << 64) if masked >= (1 << 63) else masked


_SM_GAMMA: int = _to_signed_i64(0x9E3779B97F4A7C15)
_SM_GAMMA_2: int = _to_signed_i64(0x3C6EF372FE94F82A)
_SM_MUL1: int = _to_signed_i64(0xBF58476D1CE4E5B9)
_SM_MUL2: int = _to_signed_i64(0x94D049BB133111EB)
_SM_MASK_34: int = (1 << 34) - 1
_SM_MASK_37: int = (1 << 37) - 1
_SM_MASK_33: int = (1 << 33) - 1
_SM_MASK_53: int = (1 << 53) - 1
_INV_2_53: float = 1.0 / float(1 << 53)
_HALF_INV_2_53: float = 0.5 / float(1 << 53)
_TWO_PI: float = 2.0 * math.pi


def _validate_int(value: Any, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _validate_int_range(
    pair: tuple[int, int],
    *,
    name: str,
    minimum: int = 0,
) -> tuple[int, int]:
    if len(pair) != 2:
        raise ValueError(f"{name} must be a 2-tuple (low, high), got {pair!r}.")
    low = _validate_int(pair[0], name=f"{name}[0]", minimum=minimum)
    high = _validate_int(pair[1], name=f"{name}[1]", minimum=minimum)
    if high < low:
        raise ValueError(f"{name} must satisfy high >= low, got ({low}, {high}).")
    return low, high


def _splitmix64(x: torch.Tensor) -> torch.Tensor:
    """Vectorized modulo-2^64 SplitMix64 mixing step on signed ``int64`` tensors."""
    # Emulate logical right shifts via bitmasks since torch >> on int64 is arithmetic.
    z = (x ^ ((x >> 30) & _SM_MASK_34)) * _SM_MUL1
    z = (z ^ ((z >> 27) & _SM_MASK_37)) * _SM_MUL2
    return z ^ ((z >> 31) & _SM_MASK_33)


def _counter_normal_chunk_f64(
    *,
    seed: int,
    batch_size: int,
    channels: int,
    t_start: int,
    t_end: int,
    device: torch.device,
) -> torch.Tensor:
    """Draw chunk-size-invariant standard normal innovations ``float64[B, C, t_end - t_start]``."""
    base_seed = _to_signed_i64(seed)
    b_idx = torch.arange(batch_size, device=device, dtype=torch.int64)[:, None, None]  # [B, 1, 1]
    c_idx = torch.arange(channels, device=device, dtype=torch.int64)[None, :, None]  # [1, C, 1]
    t_idx = torch.arange(t_start, t_end, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, chunk]

    bc_key = _splitmix64(b_idx * _SM_GAMMA + base_seed)
    bc_key = _splitmix64(bc_key + c_idx * _SM_MUL1)
    coord = bc_key + t_idx  # [B, C, chunk]

    h1 = _splitmix64(coord + _SM_GAMMA)
    h2 = _splitmix64(coord + _SM_GAMMA_2)

    # Strictly positive u1 in (0, 1] prevents log(0) while preserving exact uniform spacing.
    u1 = ((h1 >> 11) & _SM_MASK_53).to(dtype=torch.float64) * _INV_2_53 + _HALF_INV_2_53
    u2 = ((h2 >> 11) & _SM_MASK_53).to(dtype=torch.float64) * _INV_2_53
    return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(_TWO_PI * u2)  # [B, C, chunk]


def _sample_log_uniform_int_bounds(
    d_lo: torch.Tensor,
    d_hi: torch.Tensor,
    *,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Sample integers log-uniformly per element over exact feasible ``[d_lo, d_hi]``."""
    log_lo = torch.log(d_lo.to(dtype=torch.float64))
    log_hi = torch.log((d_hi + 1).to(dtype=torch.float64))
    uniform = torch.rand(d_lo.shape, generator=rng, device=device, dtype=torch.float64)
    sampled = torch.floor(torch.exp(log_lo + (log_hi - log_lo) * uniform)).to(dtype=torch.int64)
    return torch.minimum(torch.maximum(sampled, d_lo), d_hi)


def _sample_uniform_int_bounds(
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Sample integers uniformly per element over exact non-empty ``[lo, hi]``."""
    span = (hi - lo + 1).to(dtype=torch.float64)
    uniform = torch.rand(lo.shape, generator=rng, device=device, dtype=torch.float64)
    sampled = lo + torch.floor(uniform * span).to(dtype=torch.int64)
    return torch.minimum(sampled, hi)


def _causal_envelope_scan_f64(
    u: torch.Tensor,
    rho: torch.Tensor,
    env_prev: torch.Tensor,
    zero_run_prev: torch.Tensor,
    *,
    eff_tail: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance causal envelope ``env_t = u_t + (1 - clamp(|u_t|, 0, 1)) * rho * env_{t-1}``.

    Computes the causal consecutive exact-zero run length in ``float64`` FIRST
    (exact for integers up to ``2^53``) and resets the affine recurrence
    coefficient wherever ``prev_zero_run > eff_tail`` or ``zero_run > eff_tail``
    so an expired tail can never reactivate on a subsequent fractional input
    within the same chunk.
    """
    is_zero = (u == 0.0).to(dtype=torch.float64)  # [B, chunk]
    zero_run = blelloch_affine_scan(is_zero, is_zero, y0=zero_run_prev, use_float64=True)  # [B, chunk]
    prev_zero_run = torch.cat([zero_run_prev[:, None], zero_run[:, :-1]], dim=-1)  # [B, chunk]
    expired_prev = prev_zero_run > float(eff_tail)
    expired_here = zero_run > float(eff_tail)
    raw_coeff = (1.0 - u.abs().clamp(min=0.0, max=1.0)) * rho[:, None]  # [B, chunk]
    decay_coeff = torch.where(expired_prev | expired_here, torch.zeros_like(raw_coeff), raw_coeff)
    env = blelloch_affine_scan(decay_coeff, u, y0=env_prev, use_float64=True)  # [B, chunk]
    env = torch.where(expired_here, torch.zeros_like(env), env)
    return env, env[:, -1].clone(), zero_run[:, -1].clone()


def _write_sparse_binary_chunk(
    out_2d: torch.Tensor,
    *,
    starts: torch.Tensor,
    widths: torch.Tensor,
    valid: torch.Tensor,
    t_start: int,
    t_end: int,
    precomputed_max_ov: int | None = None,
) -> None:
    """Write non-overlapping binary pulse segments into ``out_2d [B, chunk_len]`` without syncs."""
    batch_size = int(out_2d.shape[0])
    chunk_len = t_end - t_start
    ev_end = starts + widths  # [B]
    ov_start = torch.clamp(starts, min=t_start, max=t_end)  # [B]
    ov_end = torch.clamp(ev_end, min=t_start, max=t_end)  # [B]
    ov_valid = valid & (ov_end > ov_start)  # [B]
    if precomputed_max_ov is not None:
        max_ov = precomputed_max_ov
    else:
        ov_widths = torch.where(ov_valid, ov_end - ov_start, torch.zeros_like(ov_start))
        max_ov = int(ov_widths.max().item())
    if max_ov <= 0:
        return
    local_start = (ov_start - t_start)[:, None]  # [B, 1]
    local_end = (ov_end - t_start)[:, None]  # [B, 1]
    offsets = torch.arange(max_ov, device=out_2d.device, dtype=torch.int64)[None, :]  # [1, max_ov]
    local_t = local_start + offsets  # [B, max_ov]
    write_mask = ov_valid[:, None] & (local_t < local_end) & (local_t < chunk_len)  # [B, max_ov]
    # Disjoint unique indices: valid -> [0, chunk_len), invalid -> [chunk_len, chunk_len + max_ov).
    scatter_idx = torch.where(write_mask, local_t, chunk_len + offsets)
    ones = torch.ones((batch_size, max_ov), device=out_2d.device, dtype=out_2d.dtype)
    zeros = torch.zeros_like(ones)
    scratch = torch.zeros((batch_size, chunk_len + max_ov), device=out_2d.device, dtype=out_2d.dtype)
    scratch.scatter_(dim=1, index=scatter_idx, src=torch.where(write_mask, ones, zeros))
    torch.maximum(out_2d, scratch[:, :chunk_len], out=out_2d)


def _accumulate_sparse_effect_chunk(
    chunk_add: torch.Tensor,
    chunk_mult: torch.Tensor,
    *,
    starts: torch.Tensor,
    widths: torch.Tensor,
    valid: torch.Tensor,
    tail_cap: torch.Tensor | None,
    eff_tail: int,
    target_assign: torch.Tensor,
    mode_ids: torch.Tensor,
    signs: torch.Tensor,
    amps: torch.Tensor,
    dip_alphas: torch.Tensor,
    taus: torch.Tensor,
    rebound_fracs: torch.Tensor,
    num_targets: int,
    t_start: int,
    t_end: int,
    seq_len: int,
    precomputed_max_ov: int | None = None,
) -> None:
    """Deterministically accumulate one event slot's effect without dynamic indexing or scatter_add_."""
    device = chunk_add.device
    batch_size = int(chunk_add.shape[0])
    chunk_len = t_end - t_start
    ev_end = starts + widths  # [B]

    step_id = _MODE_TO_ID["step_shift"]
    decay_id = _MODE_TO_ID["exp_decay"]
    rebound_id = _MODE_TO_ID["rebound_pulse"]
    dip_id = _MODE_TO_ID["multiplicative_dip"]

    has_tail = (mode_ids == decay_id) | (mode_ids == rebound_id)
    if tail_cap is not None:
        tail_len = torch.where(has_tail, tail_cap.clamp(min=0, max=eff_tail), torch.zeros_like(widths))
    else:
        tail_len = torch.where(has_tail, torch.full_like(widths, eff_tail), torch.zeros_like(widths))
    eff_end = torch.minimum(ev_end + tail_len, torch.full_like(ev_end, seq_len))  # [B]

    ov_start = torch.clamp(starts, min=t_start, max=t_end)
    ov_end = torch.clamp(eff_end, min=t_start, max=t_end)
    ov_valid = valid & (ov_end > ov_start)
    if precomputed_max_ov is not None:
        max_ov = precomputed_max_ov
    else:
        ov_widths = torch.where(ov_valid, ov_end - ov_start, torch.zeros_like(ov_start))
        max_ov = int(ov_widths.max().item())
    if max_ov <= 0:
        return
    offsets = torch.arange(max_ov, device=device, dtype=torch.int64)[None, :]  # [1, max_ov]
    global_t = ov_start[:, None] + offsets  # [B, max_ov]
    local_t = global_t - t_start  # [B, max_ov]
    in_seg = ov_valid[:, None] & (global_t < ov_end[:, None]) & (local_t >= 0) & (local_t < chunk_len)

    in_pulse = in_seg & (global_t >= starts[:, None]) & (global_t < ev_end[:, None])
    in_tail = in_seg & (global_t >= ev_end[:, None])
    tail_dt = (global_t - ev_end[:, None] + 1).clamp(min=1).to(dtype=torch.float64)  # [B, max_ov]
    rho = torch.exp(-1.0 / taus)[:, None]  # [B, 1]
    env_tail = torch.pow(rho, tail_dt)  # [B, max_ov]

    signed_amp = (signs * amps)[:, None]  # [B, 1]
    zero_delta = torch.zeros((batch_size, max_ov), device=device, dtype=torch.float64)
    one_delta = torch.ones_like(zero_delta)
    add_delta = zero_delta
    is_step = (mode_ids == step_id)[:, None]
    is_decay = (mode_ids == decay_id)[:, None]
    is_rebound = (mode_ids == rebound_id)[:, None]
    is_dip = (mode_ids == dip_id)[:, None]

    add_delta = torch.where(is_step & in_pulse, signed_amp, add_delta)
    add_delta = torch.where(is_decay & in_pulse, signed_amp, add_delta)
    add_delta = torch.where(is_decay & in_tail, signed_amp * env_tail, add_delta)
    add_delta = torch.where(is_rebound & in_pulse, signed_amp, add_delta)
    add_delta = torch.where(
        is_rebound & in_tail,
        -signed_amp * rebound_fracs[:, None] * env_tail,
        add_delta,
    )

    dip_factor = 1.0 + torch.clamp((signs * dip_alphas)[:, None], min=_DIP_CLAMP_LOW, max=_DIP_CLAMP_HIGH)
    mult_delta = torch.where(is_dip & in_pulse, dip_factor, one_delta)

    # Disjoint unique indices per row: valid -> [0, chunk_len), invalid -> [chunk_len, chunk_len + max_ov).
    scatter_idx = torch.where(in_seg, local_t, chunk_len + offsets)
    scratch = torch.empty((batch_size, chunk_len + max_ov), device=device, dtype=torch.float64)
    for tgt_idx in range(num_targets):
        tgt_mask = (target_assign == tgt_idx)[:, None]
        add_m = in_seg & tgt_mask & (~is_dip)
        scratch.zero_()
        scratch.scatter_(dim=1, index=scatter_idx, src=torch.where(add_m, add_delta, zero_delta))
        chunk_add[:, tgt_idx, :].add_(scratch[:, :chunk_len])
        mul_m = in_pulse & tgt_mask & is_dip
        scratch.fill_(1.0)
        scratch.scatter_(dim=1, index=scatter_idx, src=torch.where(mul_m, mult_delta, one_delta))
        chunk_mult[:, tgt_idx, :].mul_(scratch[:, :chunk_len])


def _apply_chunk_interventions(
    cov_slice_f64: torch.Tensor,
    *,
    specs: Sequence[InterventionSpec],
    seq_len: int,
    t_start: int,
    t_end: int,
    batch_perm: torch.Tensor | None,
) -> torch.Tensor:
    """Apply covariate-local specs targeting one channel slice ``[B, 1, chunk_len]``."""
    out = cov_slice_f64
    for spec in specs:
        spec_start = 0 if spec.t_start is None else spec.t_start
        spec_end = seq_len if spec.t_end is None else spec.t_end
        ov_start = max(spec_start, t_start)
        ov_end = min(spec_end, t_end)
        if ov_start >= ov_end:
            continue
        rep_chunk: torch.Tensor | None = None
        if spec.mode == "replace_tensor":
            assert spec.replacement is not None
            if spec.replacement.ndim == 1:
                rep_chunk = spec.replacement[t_start:t_end]
            else:
                rep_chunk = spec.replacement[:, t_start:t_end]
        chunk_spec = InterventionSpec(
            target_channel=0,
            mode=spec.mode,
            value=spec.value,
            replacement=rep_chunk,
            t_start=ov_start - t_start,
            t_end=ov_end - t_start,
            node_name=spec.node_name,
        )
        out = apply_channel_intervention(out, chunk_spec, batch_perm=batch_perm)
    return out


class LongRangePrecedentNode(ProcessNode):
    """Memory-bounded ``O(L)`` 3D sparse long-range precedent generator for ``L = 64k..1M``.

    Emits visible ``[B, num_targets + num_genuine_precedents + num_distractor_precedents, seq_len]``
    directly with exact stationary AR(1) initialization (zero burn-in, no
    ``HistoryCropNode``). Genuine and distractor channels share identical
    feasibility, width, distance, post-event probability, and extra-event
    placement distributions; only genuine channels affect their assigned target
    through a unified causal structural equation.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        horizon: int | None = 512,
        origin_frac_range: tuple[float, float] = (0.75, 0.95),
        num_targets: int = 2,
        num_genuine_precedents: int = 2,
        num_distractor_precedents: int = 2,
        chunk_size: int = 32768,
        distance_range: tuple[int, int] = (100, 1_000_000),
        width_range: tuple[int, int] = (1, 64),
        extra_hist_events_range: tuple[int, int] = (0, 2),
        post_event_prob: float = 0.85,
        effect_modes: Sequence[str] = SUPPORTED_LONG_RANGE_EFFECT_MODES,
        effect_amplitude_range: tuple[float, float] = (1.5, 4.0),
        dip_alpha_range: tuple[float, float] = (0.15, 0.55),
        dip_baseline_offset: float = 3.0,
        decay_tau_range: tuple[float, float] = (4.0, 48.0),
        rebound_frac_range: tuple[float, float] = (0.25, 0.65),
        max_effect_tail: int = 256,
        background_ar_phi_range: tuple[float, float] = (0.80, 0.995),
        background_seasonal_prob: float = 0.5,
        background_drift_std: float = 0.0,
        output_dtype: torch.dtype = torch.float32,
        emit_role_label: bool = True,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "LongRangePrecedentNode",
    ) -> None:
        super().__init__()
        self.seq_len = _validate_int(seq_len, name="seq_len", minimum=_MIN_SEQ_LEN)
        if horizon is not None:
            self.horizon: int | None = _validate_int(horizon, name="horizon", minimum=1)
            if self.horizon >= self.seq_len:
                raise ValueError(
                    f"horizon ({self.horizon}) must be < seq_len ({self.seq_len})."
                )
            self._origin_lo = self.seq_len - self.horizon
            self._origin_hi = self.seq_len - self.horizon
            self.origin_frac_range = validate_range(origin_frac_range, name="origin_frac_range")
        else:
            self.horizon = None
            frac_lo, frac_hi = validate_range(origin_frac_range, name="origin_frac_range")
            if frac_lo <= 0.0 or frac_hi >= 1.0:
                raise ValueError(
                    f"origin_frac_range must lie strictly inside (0, 1), got ({frac_lo}, {frac_hi})."
                )
            self.origin_frac_range = (frac_lo, frac_hi)
            self._origin_lo = int(math.floor(frac_lo * self.seq_len))
            self._origin_hi = int(math.floor(frac_hi * self.seq_len))
            if self._origin_lo < 1 or self._origin_hi >= self.seq_len or self._origin_hi < self._origin_lo:
                raise ValueError(
                    f"origin_frac_range ({frac_lo}, {frac_hi}) yields invalid integer origins "
                    f"[{self._origin_lo}, {self._origin_hi}] for seq_len={self.seq_len}."
                )

        self.num_targets = _validate_int(num_targets, name="num_targets", minimum=1)
        self.num_genuine_precedents = _validate_int(
            num_genuine_precedents, name="num_genuine_precedents", minimum=1
        )
        self.num_distractor_precedents = _validate_int(
            num_distractor_precedents, name="num_distractor_precedents", minimum=0
        )
        self.chunk_size = _validate_int(chunk_size, name="chunk_size", minimum=1)
        self.distance_range = _validate_int_range(distance_range, name="distance_range", minimum=1)
        self.width_range = _validate_int_range(width_range, name="width_range", minimum=1)
        self.extra_hist_events_range = _validate_int_range(
            extra_hist_events_range, name="extra_hist_events_range", minimum=0
        )

        post_prob = float(post_event_prob)
        if not math.isfinite(post_prob) or not (0.0 <= post_prob <= 1.0):
            raise ValueError(f"post_event_prob must be in [0, 1], got {post_event_prob!r}.")
        self.post_event_prob = post_prob

        modes_tuple = tuple(effect_modes)
        validate_unique_names(
            modes_tuple,
            allowed=SUPPORTED_LONG_RANGE_EFFECT_MODES,
            context="LongRangePrecedentNode.effect_modes",
        )
        self.effect_modes = modes_tuple

        self.effect_amplitude_range = validate_range(
            effect_amplitude_range, name="effect_amplitude_range", positive=True
        )
        self.dip_alpha_range = validate_range(
            dip_alpha_range, name="dip_alpha_range", positive=True
        )
        if self.dip_alpha_range[1] > _MAX_DIP_ALPHA:
            raise ValueError(
                f"dip_alpha_range high ({self.dip_alpha_range[1]}) must be <= {_MAX_DIP_ALPHA} "
                "(matches negative multiplicative dip clamp -0.7 so dips never silently saturate)."
            )
        dip_offset = float(dip_baseline_offset)
        if not math.isfinite(dip_offset):
            raise ValueError(f"dip_baseline_offset must be finite, got {dip_baseline_offset!r}.")
        self.dip_baseline_offset = dip_offset

        self.decay_tau_range = validate_range(
            decay_tau_range, name="decay_tau_range", positive=True
        )
        self.rebound_frac_range = validate_range(
            rebound_frac_range, name="rebound_frac_range", positive=False
        )
        if self.rebound_frac_range[0] < 0.0:
            raise ValueError(
                f"rebound_frac_range low must be >= 0, got {self.rebound_frac_range[0]}."
            )
        self.max_effect_tail = _validate_int(max_effect_tail, name="max_effect_tail", minimum=1)

        ar_lo, ar_hi = validate_range(background_ar_phi_range, name="background_ar_phi_range")
        if ar_lo < 0.0 or ar_hi >= 1.0:
            raise ValueError(
                f"background_ar_phi_range must lie in [0, 1), got ({ar_lo}, {ar_hi})."
            )
        self.background_ar_phi_range = (ar_lo, ar_hi)

        seas_prob = float(background_seasonal_prob)
        if not math.isfinite(seas_prob) or not (0.0 <= seas_prob <= 1.0):
            raise ValueError(
                f"background_seasonal_prob must be in [0, 1], got {background_seasonal_prob!r}."
            )
        self.background_seasonal_prob = seas_prob

        drift_std = float(background_drift_std)
        if not math.isfinite(drift_std) or drift_std < 0.0:
            raise ValueError(
                f"background_drift_std must be finite and >= 0, got {background_drift_std!r}."
            )
        self.background_drift_std = drift_std

        if output_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(
                f"output_dtype must be torch.float32 or torch.bfloat16, got {output_dtype}."
            )
        self.output_dtype = output_dtype
        self.emit_role_label = bool(emit_role_label)
        if not out_key:
            raise ValueError("out_key must be non-empty.")
        self.out_key = out_key
        if contract_out_key is not None and not contract_out_key:
            raise ValueError("contract_out_key must be non-empty when provided.")
        self.contract_out_key = contract_out_key
        if not node_name:
            raise ValueError("node_name must be non-empty.")
        self.node_name = node_name

        # Fail fast on infeasible (seq_len, origin, width, distance) combinations.
        min_origin = self._origin_lo
        min_horizon = self.seq_len - self._origin_hi
        w_max = self.width_range[1]
        d_min, d_max = self.distance_range
        if w_max > min_origin:
            raise ValueError(
                f"width_range[1]={w_max} exceeds minimum origin={min_origin} "
                f"(seq_len={self.seq_len}, horizon={self.horizon})."
            )
        if w_max > min_horizon:
            raise ValueError(
                f"width_range[1]={w_max} exceeds minimum horizon={min_horizon} "
                f"(seq_len={self.seq_len}, horizon={self.horizon})."
            )
        if d_min > self.seq_len - w_max:
            raise ValueError(
                f"distance_range[0]={d_min} exceeds max feasible distance "
                f"seq_len - width_range[1] = {self.seq_len - w_max}."
            )
        if w_max > d_max:
            raise ValueError(
                f"width_range[1]={w_max} exceeds distance_range[1]={d_max}; "
                "no feasible non-overlapping precedent distance exists."
            )

        # Ensure truncated sparse exp(-18) < 2e-8 matches chunked causal scan.
        # max_effect_tail acts as a minimum floor on the effective decay tail length.
        self._eff_tail = min(
            self.seq_len,
            max(self.max_effect_tail, int(math.ceil(18.0 * self.decay_tau_range[1]))),
        )
        k_min, k_max = self.extra_hist_events_range
        min_gap_lo = self.width_range[0] + self._eff_tail
        d_lo_eff = max(self.distance_range[0], self.width_range[0])
        max_possible_hist_start = min(self._origin_hi, self.seq_len - d_lo_eff) - self.width_range[0]
        if k_max > 0 and max_possible_hist_start < min_gap_lo:
            raise ValueError(
                f"extra_hist_events_range={self.extra_hist_events_range} is infeasible: "
                f"at most {max_possible_hist_start} steps exist before primary_hist_start "
                f"(origin_hi={self._origin_hi}, seq_len={self.seq_len}, d_lo_eff={d_lo_eff}, "
                f"w_min={self.width_range[0]}), which is less than minimum inter-event gap "
                f"w_min + eff_tail = {min_gap_lo}."
            )
        if k_min > 0 and max_possible_hist_start < k_min * min_gap_lo:
            raise ValueError(
                f"extra_hist_events_range[0]={k_min} is infeasible even at maximum feasible "
                f"primary_hist_start={max_possible_hist_start} (requires >= {k_min * min_gap_lo} steps "
                f"for min gap w_min + eff_tail={min_gap_lo}). Note: per-row extra counts are "
                "capped by available space strictly before primary_hist_start to keep d log-uniform."
            )
        self._num_covariates = self.num_genuine_precedents + self.num_distractor_precedents
        self._num_channels = self.num_targets + self._num_covariates

    def _apply_sparse_channel_effects_chunk(
        self,
        chunk_add: torch.Tensor,
        chunk_mult: torch.Tensor,
        *,
        g_idx: int,
        extra_hist_starts: torch.Tensor,
        extra_hist_valid: torch.Tensor,
        primary_hist_starts: torch.Tensor,
        post_starts: torch.Tensor,
        post_fires: torch.Tensor,
        event_widths: torch.Tensor,
        target_assignment: torch.Tensor,
        effect_mode_ids: torch.Tensor,
        effect_signs: torch.Tensor,
        effect_amplitudes: torch.Tensor,
        dip_alphas: torch.Tensor,
        decay_taus: torch.Tensor,
        rebound_fracs: torch.Tensor,
        all_true_b: torch.Tensor,
        k_max: int,
        eff_tail: int,
        t0: int,
        t1: int,
        slot_max_ov: dict[tuple[str, int, int], int] | None = None,
    ) -> None:
        widths_g = event_widths[:, g_idx]
        prim_start_g = primary_hist_starts[:, g_idx]
        post_start_g = post_starts[:, g_idx]
        post_fire_g = post_fires[:, g_idx]
        prim_tail_cap = torch.where(
            post_fire_g,
            (post_start_g - (prim_start_g + widths_g)).clamp(min=0, max=eff_tail),
            torch.full_like(widths_g, eff_tail),
        )
        for slot in range(k_max):
            _accumulate_sparse_effect_chunk(
                chunk_add,
                chunk_mult,
                starts=extra_hist_starts[:, g_idx, slot],
                widths=widths_g,
                valid=extra_hist_valid[:, g_idx, slot],
                tail_cap=None,
                eff_tail=eff_tail,
                target_assign=target_assignment[:, g_idx],
                mode_ids=effect_mode_ids[:, g_idx],
                signs=effect_signs[:, g_idx],
                amps=effect_amplitudes[:, g_idx],
                dip_alphas=dip_alphas[:, g_idx],
                taus=decay_taus[:, g_idx],
                rebound_fracs=rebound_fracs[:, g_idx],
                num_targets=self.num_targets,
                t_start=t0,
                t_end=t1,
                seq_len=self.seq_len,
                precomputed_max_ov=(
                    slot_max_ov.get(("eff_ext", g_idx, slot)) if slot_max_ov is not None else None
                ),
            )
        _accumulate_sparse_effect_chunk(
            chunk_add,
            chunk_mult,
            starts=prim_start_g,
            widths=widths_g,
            valid=all_true_b,
            tail_cap=prim_tail_cap,
            eff_tail=eff_tail,
            target_assign=target_assignment[:, g_idx],
            mode_ids=effect_mode_ids[:, g_idx],
            signs=effect_signs[:, g_idx],
            amps=effect_amplitudes[:, g_idx],
            dip_alphas=dip_alphas[:, g_idx],
            taus=decay_taus[:, g_idx],
            rebound_fracs=rebound_fracs[:, g_idx],
            num_targets=self.num_targets,
            t_start=t0,
            t_end=t1,
            seq_len=self.seq_len,
            precomputed_max_ov=(
                slot_max_ov.get(("eff_prim", g_idx, 0)) if slot_max_ov is not None else None
            ),
        )
        _accumulate_sparse_effect_chunk(
            chunk_add,
            chunk_mult,
            starts=post_start_g,
            widths=widths_g,
            valid=post_fire_g,
            tail_cap=None,
            eff_tail=eff_tail,
            target_assign=target_assignment[:, g_idx],
            mode_ids=effect_mode_ids[:, g_idx],
            signs=effect_signs[:, g_idx],
            amps=effect_amplitudes[:, g_idx],
            dip_alphas=dip_alphas[:, g_idx],
            taus=decay_taus[:, g_idx],
            rebound_fracs=rebound_fracs[:, g_idx],
            num_targets=self.num_targets,
            t_start=t0,
            t_end=t1,
            seq_len=self.seq_len,
            precomputed_max_ov=(
                slot_max_ov.get(("eff_post", g_idx, 0)) if slot_max_ov is not None else None
            ),
        )

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        self._record_seed(state, rng)
        device = _resolve_device(state.device)
        batch_size = state.batch_size
        seq_len = self.seq_len
        num_tgt = self.num_targets
        num_gen = self.num_genuine_precedents
        num_dist = self.num_distractor_precedents
        num_cov = self._num_covariates
        total_ch = self._num_channels
        eff_tail = self._eff_tail

        # Separate independent RNG streams so chunk_size and interventions never shift params/events.
        rng_params, rng_bg_seed, rng_events, rng_sigs, rng_interv = rng_split(rng, 5, device)
        bg_seed = int(rng_bg_seed.initial_seed())

        # Partition and validate interventions without reconstructing full-L replace_tensor specs.
        tgt_specs: list[InterventionSpec] = []
        cov_specs: list[InterventionSpec] = []
        matched_names: list[str] = []
        if state.interventions:
            for spec in state.interventions:
                if spec.node_name == "targets":
                    if spec.target_channel >= num_tgt:
                        raise ValueError(
                            f"InterventionSpec(node_name='targets') target_channel {spec.target_channel} "
                            f"out of range for num_targets={num_tgt}."
                        )
                    tgt_specs.append(spec)
                    if "targets" not in matched_names:
                        matched_names.append("targets")
                elif spec.node_name == "covariates":
                    if spec.target_channel >= num_cov:
                        raise ValueError(
                            f"InterventionSpec(node_name='covariates') target_channel {spec.target_channel} "
                            f"out of range for num_covariates={num_cov}."
                        )
                    cov_specs.append(spec)
                    if "covariates" not in matched_names:
                        matched_names.append("covariates")
                elif spec.node_name is None or spec.node_name == self.node_name:
                    if spec.target_channel >= total_ch:
                        raise ValueError(
                            f"InterventionSpec target_channel {spec.target_channel} out of range "
                            f"for combined [targets, covariates] with C={total_ch}."
                        )
                    if spec.node_name is not None and spec.node_name not in matched_names:
                        matched_names.append(spec.node_name)
                    if spec.target_channel < num_tgt:
                        tgt_specs.append(spec)
                    else:
                        # Avoid re-running InterventionSpec.__post_init__ (which allocates full-L isfinite temps).
                        remapped = object.__new__(InterventionSpec)
                        object.__setattr__(remapped, "target_channel", spec.target_channel - num_tgt)
                        object.__setattr__(remapped, "mode", spec.mode)
                        object.__setattr__(remapped, "value", spec.value)
                        object.__setattr__(remapped, "replacement", spec.replacement)
                        object.__setattr__(remapped, "t_start", spec.t_start)
                        object.__setattr__(remapped, "t_end", spec.t_end)
                        object.__setattr__(remapped, "node_name", spec.node_name)
                        cov_specs.append(remapped)
        if matched_names:
            tracked = state.meta.setdefault("_matched_intervention_nodes", [])
            for name in matched_names:
                if name not in tracked:
                    tracked.append(name)
        if tgt_specs:
            raise ValueError(
                "LongRangePrecedentNode does not support do(target) interventions; "
                "intervene on covariate channels."
            )
        if state.meta.get("_in_packed_subbatch") is True and any(
            spec.mode == "permute_batch" for spec in cov_specs
        ):
            raise ValueError(
                "InterventionSpec(mode='permute_batch') cannot execute inside a "
                "PackedMixtureNode sub-batch."
            )

        # Upfront validation of intervention windows and replacement tensors in visible coordinates.
        # Empty [t, t) windows are validated and matched by node_name, then dropped from execution
        # and binary-flag invalidation so no-op specs leave factual trajectories and metadata intact.
        effective_cov_specs: list[InterventionSpec] = []
        cov_specs_by_ch: dict[int, list[InterventionSpec]] = {}
        first_interv_t_by_gen: dict[int, int] = {}
        for spec in cov_specs:
            sp_start = 0 if spec.t_start is None else spec.t_start
            sp_end = seq_len if spec.t_end is None else spec.t_end
            if sp_start > seq_len or sp_end > seq_len:
                raise ValueError(
                    f"InterventionSpec window [{sp_start}, {sp_end}) exceeds visible seq_len={seq_len}."
                )
            if spec.mode == "replace_tensor":
                assert spec.replacement is not None
                rep = spec.replacement
                if rep.device != device:
                    raise ValueError(
                        f"InterventionSpec.replacement device {rep.device} does not match {device}."
                    )
                if rep.ndim == 1 and int(rep.shape[0]) != seq_len:
                    raise ValueError(
                        f"1-D replacement length {rep.shape[0]} must match visible seq_len={seq_len}."
                    )
                if rep.ndim == 2 and tuple(rep.shape) != (batch_size, seq_len):
                    raise ValueError(
                        f"2-D replacement shape {tuple(rep.shape)} must match {(batch_size, seq_len)}."
                    )
            if sp_start >= sp_end:
                continue
            effective_cov_specs.append(spec)
            cov_specs_by_ch.setdefault(spec.target_channel, []).append(spec)
            if spec.target_channel < num_gen:
                prev_first = first_interv_t_by_gen.get(spec.target_channel, seq_len)
                first_interv_t_by_gen[spec.target_channel] = min(prev_first, sp_start)

        needs_perm = any(spec.mode == "permute_batch" for spec in effective_cov_specs)
        batch_perm: torch.Tensor | None = None
        if needs_perm:
            perm_rng = torch.Generator(device=device).manual_seed(
                rng_derive_seed(int(rng_interv.initial_seed()), 777123)
            )
            batch_perm = torch.randperm(batch_size, generator=perm_rng, device=device)  # [B]

        # 1. Sample origin and background parameters in float64.
        if self.horizon is not None:
            origin = torch.full((batch_size,), self._origin_lo, device=device, dtype=torch.int64)
        else:
            origin = _sample_uniform_int_bounds(
                torch.full((batch_size,), self._origin_lo, device=device, dtype=torch.int64),
                torch.full((batch_size,), self._origin_hi, device=device, dtype=torch.int64),
                rng=rng_params,
                device=device,
            )  # [B]

        ar_phis = sample_uniform_range(
            self.background_ar_phi_range,
            (batch_size, num_tgt),
            rng=rng_params,
            device=device,
            dtype=torch.float64,
        )  # [B, C_tgt]
        innovation_scales = torch.sqrt((1.0 - ar_phis * ar_phis).clamp(min=1e-12))  # [B, C_tgt]
        y_prev = torch.randn(
            (batch_size, num_tgt),
            generator=rng_params,
            device=device,
            dtype=torch.float64,
        )  # [B, C_tgt] exact stationary N(0, 1)

        seasonal_active = (
            torch.rand((batch_size, num_tgt), generator=rng_params, device=device, dtype=torch.float64)
            < self.background_seasonal_prob
        )  # [B, C_tgt]
        s_log_lo = math.log(32.0)
        s_log_hi = math.log(max(64.0, float(seq_len) / 2.0))
        u_period = torch.rand(
            (batch_size, num_tgt, 2), generator=rng_params, device=device, dtype=torch.float64
        )
        seasonal_periods = torch.exp(s_log_lo + (s_log_hi - s_log_lo) * u_period)  # [B, C_tgt, 2]
        seasonal_phases = (
            torch.rand((batch_size, num_tgt, 2), generator=rng_params, device=device, dtype=torch.float64)
            * _TWO_PI
        )  # [B, C_tgt, 2]
        seasonal_amps = torch.rand(
            (batch_size, num_tgt, 2), generator=rng_params, device=device, dtype=torch.float64
        ) * torch.tensor([0.35, 0.15], device=device, dtype=torch.float64)[None, None, :]  # [B, C_tgt, 2]
        seasonal_amps = torch.where(seasonal_active[:, :, None], seasonal_amps, torch.zeros_like(seasonal_amps))

        if self.background_drift_std > 0.0:
            drift_slopes = (
                torch.randn((batch_size, num_tgt), generator=rng_params, device=device, dtype=torch.float64)
                * self.background_drift_std
            )  # [B, C_tgt]
        else:
            drift_slopes = torch.zeros((batch_size, num_tgt), device=device, dtype=torch.float64)

        # 2. Sample identical d-first log-uniform events across genuine + distractor channels.
        w_lo_t = torch.full((batch_size, num_cov), self.width_range[0], device=device, dtype=torch.int64)
        w_hi_t = torch.full((batch_size, num_cov), self.width_range[1], device=device, dtype=torch.int64)
        event_widths = _sample_uniform_int_bounds(w_lo_t, w_hi_t, rng=rng_events, device=device)  # [B, C_cov]
        post_fires = (
            torch.rand((batch_size, num_cov), generator=rng_events, device=device, dtype=torch.float64)
            < self.post_event_prob
        )  # [B, C_cov]

        d_lo = torch.maximum(
            torch.full_like(event_widths, self.distance_range[0]),
            event_widths,
        )  # [B, C_cov]
        d_hi = torch.minimum(
            torch.full_like(event_widths, self.distance_range[1]),
            seq_len - event_widths,
        )  # [B, C_cov]
        primary_distances = _sample_log_uniform_int_bounds(
            d_lo, d_hi, rng=rng_events, device=device
        )  # [B, C_cov]

        origin_cov = origin[:, None].expand(batch_size, num_cov)  # [B, C_cov]
        post_lo = torch.maximum(origin_cov, primary_distances)  # [B, C_cov]
        post_hi = torch.minimum(seq_len - event_widths, origin_cov - event_widths + primary_distances)
        post_starts = _sample_uniform_int_bounds(
            post_lo, post_hi, rng=rng_events, device=device
        )  # [B, C_cov]
        primary_hist_starts = post_starts - primary_distances  # [B, C_cov]

        k_min, k_max = self.extra_hist_events_range
        if k_max > 0:
            k_req = _sample_uniform_int_bounds(
                torch.full((batch_size, num_cov), k_min, device=device, dtype=torch.int64),
                torch.full((batch_size, num_cov), k_max, device=device, dtype=torch.int64),
                rng=rng_events,
                device=device,
            )  # [B, C_cov]
            min_gap = event_widths + eff_tail  # [B, C_cov]
            max_fit = torch.clamp(torch.div(primary_hist_starts, min_gap, rounding_mode="floor"), min=0, max=k_max)
            k_actual = torch.minimum(k_req, max_fit)  # [B, C_cov]
            slot_idx = torch.arange(k_max, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, k_max]
            extra_hist_valid = slot_idx < k_actual[:, :, None]  # [B, C_cov, k_max]

            raw_u = torch.rand(
                (batch_size, num_cov, k_max),
                generator=rng_events,
                device=device,
                dtype=torch.float64,
            )  # [B, C_cov, k_max]
            masked_u = torch.where(extra_hist_valid, raw_u, torch.full_like(raw_u, 2.0))
            sorted_u, _ = torch.sort(masked_u, dim=-1)  # [B, C_cov, k_max]
            slack = (primary_hist_starts - k_actual * min_gap).clamp(min=0)[:, :, None]  # [B, C_cov, 1]
            placed = (
                torch.floor(sorted_u * (slack + 1).to(dtype=torch.float64)).to(dtype=torch.int64)
                + slot_idx * min_gap[:, :, None]
            )
            placed = torch.minimum(placed, slack + slot_idx * min_gap[:, :, None])
            extra_hist_starts = torch.where(
                extra_hist_valid, placed, torch.full_like(placed, -1)
            )  # [B, C_cov, k_max]
            num_hist_events = k_actual + 1  # [B, C_cov]
        else:
            extra_hist_starts = torch.empty((batch_size, num_cov, 0), device=device, dtype=torch.int64)
            extra_hist_valid = torch.empty((batch_size, num_cov, 0), device=device, dtype=torch.bool)
            num_hist_events = torch.ones((batch_size, num_cov), device=device, dtype=torch.int64)

        # 3. Sample per-series fixed genuine signatures and target assignments.
        perm_keys = torch.rand((batch_size, num_tgt), generator=rng_sigs, device=device, dtype=torch.float64)
        tgt_order = torch.argsort(perm_keys, dim=-1)  # [B, C_tgt]
        gen_slots = torch.arange(num_gen, device=device, dtype=torch.int64) % num_tgt  # [num_gen]
        target_assignment = tgt_order[:, gen_slots]  # [B, num_gen]

        allowed_mode_ids = torch.tensor(
            [_MODE_TO_ID[m] for m in self.effect_modes], device=device, dtype=torch.int64
        )  # [M]
        mode_pick = torch.randint(
            0, len(self.effect_modes), (batch_size, num_gen), generator=rng_sigs, device=device
        )
        effect_mode_ids = allowed_mode_ids[mode_pick]  # [B, num_gen]
        sign_bits = torch.randint(0, 2, (batch_size, num_gen), generator=rng_sigs, device=device)
        effect_signs = torch.where(sign_bits == 1, 1.0, -1.0).to(dtype=torch.float64)  # [B, num_gen]
        effect_amplitudes = sample_uniform_range(
            self.effect_amplitude_range,
            (batch_size, num_gen),
            rng=rng_sigs,
            device=device,
            dtype=torch.float64,
        )
        dip_alphas = sample_uniform_range(
            self.dip_alpha_range,
            (batch_size, num_gen),
            rng=rng_sigs,
            device=device,
            dtype=torch.float64,
        )
        decay_taus = sample_uniform_range(
            self.decay_tau_range,
            (batch_size, num_gen),
            rng=rng_sigs,
            device=device,
            dtype=torch.float64,
        )
        rebound_fracs = sample_uniform_range(
            self.rebound_frac_range,
            (batch_size, num_gen),
            rng=rng_sigs,
            device=device,
            dtype=torch.float64,
        )

        # Positive reference offset on targets receiving at least one multiplicative_dip driver.
        dip_id = _MODE_TO_ID["multiplicative_dip"]
        target_has_dip = torch.zeros((batch_size, num_tgt), device=device, dtype=torch.bool)
        is_dip_gen = effect_mode_ids == dip_id  # [B, num_gen]
        for tgt_idx in range(num_tgt):
            target_has_dip[:, tgt_idx] = (is_dip_gen & (target_assignment == tgt_idx)).any(dim=-1)
        dip_offset_val = torch.where(
            target_has_dip,
            torch.full_like(ar_phis, self.dip_baseline_offset),
            torch.zeros_like(ar_phis),
        )  # [B, C_tgt]

        # 4. Stream bounded 3D chunks [B, C, chunk_len] into preallocated output storage.
        latent_out = torch.zeros((batch_size, total_ch, seq_len), device=device, dtype=self.output_dtype)
        env_prev_by_gen: dict[int, torch.Tensor] = {
            g: torch.zeros((batch_size,), device=device, dtype=torch.float64)
            for g in range(num_gen)
            if g in cov_specs_by_ch
        }
        zero_run_prev_by_gen: dict[int, torch.Tensor] = {
            g: torch.zeros((batch_size,), device=device, dtype=torch.float64)
            for g in range(num_gen)
            if g in cov_specs_by_ch
        }
        drift_denom = float(max(1, seq_len - 1))
        all_true_b = torch.ones((batch_size,), device=device, dtype=torch.bool)
        gen_rhos = torch.exp(-1.0 / decay_taus)  # [B, num_gen]
        has_seasonal = bool(seasonal_active.any().item())
        all_finite = torch.tensor(True, device=device, dtype=torch.bool)
        decay_id = _MODE_TO_ID["exp_decay"]
        rebound_id = _MODE_TO_ID["rebound_pulse"]

        def _slot_max_ov_tensor(
            starts_t: torch.Tensor,
            widths_t: torch.Tensor,
            valid_t: torch.Tensor,
            t0_c: int,
            t1_c: int,
            extra_tail_t: torch.Tensor | None = None,
        ) -> torch.Tensor:
            end_t = starts_t + widths_t
            if extra_tail_t is not None:
                end_t = torch.minimum(end_t + extra_tail_t, torch.full_like(end_t, seq_len))
            ov_s = torch.clamp(starts_t, min=t0_c, max=t1_c)
            ov_e = torch.clamp(end_t, min=t0_c, max=t1_c)
            ov_w = torch.where(valid_t & (ov_e > ov_s), ov_e - ov_s, torch.zeros_like(ov_s))
            return ov_w.max()

        for t0 in range(0, seq_len, self.chunk_size):
            t1 = min(seq_len, t0 + self.chunk_size)
            chunk_len = t1 - t0

            # Precompute all slot overlap spans for this chunk in ONE batched host sync.
            ov_keys: list[tuple[str, int, int]] = []
            ov_vals: list[torch.Tensor] = []
            for ch_idx in range(num_cov):
                w_ch = event_widths[:, ch_idx]
                for slot in range(k_max):
                    ov_keys.append(("bin_ext", ch_idx, slot))
                    ov_vals.append(
                        _slot_max_ov_tensor(
                            extra_hist_starts[:, ch_idx, slot],
                            w_ch,
                            extra_hist_valid[:, ch_idx, slot],
                            t0,
                            t1,
                        )
                    )
                ov_keys.append(("bin_prim", ch_idx, 0))
                ov_vals.append(_slot_max_ov_tensor(primary_hist_starts[:, ch_idx], w_ch, all_true_b, t0, t1))
                ov_keys.append(("bin_post", ch_idx, 0))
                ov_vals.append(_slot_max_ov_tensor(post_starts[:, ch_idx], w_ch, post_fires[:, ch_idx], t0, t1))
                if ch_idx < num_gen and (ch_idx not in cov_specs_by_ch or t0 < first_interv_t_by_gen[ch_idx]):
                    m_ch = effect_mode_ids[:, ch_idx]
                    has_tail_ch = (m_ch == decay_id) | (m_ch == rebound_id)
                    full_tail_ch = torch.where(has_tail_ch, torch.full_like(w_ch, eff_tail), torch.zeros_like(w_ch))
                    prim_cap_ch = torch.where(
                        post_fires[:, ch_idx],
                        (post_starts[:, ch_idx] - (primary_hist_starts[:, ch_idx] + w_ch)).clamp(min=0, max=eff_tail),
                        torch.full_like(w_ch, eff_tail),
                    )
                    prim_tail_ch = torch.where(has_tail_ch, prim_cap_ch, torch.zeros_like(w_ch))
                    for slot in range(k_max):
                        ov_keys.append(("eff_ext", ch_idx, slot))
                        ov_vals.append(
                            _slot_max_ov_tensor(
                                extra_hist_starts[:, ch_idx, slot],
                                w_ch,
                                extra_hist_valid[:, ch_idx, slot],
                                t0,
                                t1,
                                full_tail_ch,
                            )
                        )
                    ov_keys.append(("eff_prim", ch_idx, 0))
                    ov_vals.append(
                        _slot_max_ov_tensor(primary_hist_starts[:, ch_idx], w_ch, all_true_b, t0, t1, prim_tail_ch)
                    )
                    ov_keys.append(("eff_post", ch_idx, 0))
                    ov_vals.append(
                        _slot_max_ov_tensor(post_starts[:, ch_idx], w_ch, post_fires[:, ch_idx], t0, t1, full_tail_ch)
                    )
            slot_max_ov: dict[tuple[str, int, int], int] = (
                dict(zip(ov_keys, torch.stack(ov_vals).tolist())) if ov_vals else {}
            )

            # Background AR(1) in float64 with stateless chunk-invariant innovations.
            eps = _counter_normal_chunk_f64(
                seed=bg_seed,
                batch_size=batch_size,
                channels=num_tgt,
                t_start=t0,
                t_end=t1,
                device=device,
            )  # [B, C_tgt, chunk_len]
            ar_a = ar_phis[:, :, None].expand(batch_size, num_tgt, chunk_len)
            ar_b = eps * innovation_scales[:, :, None]
            ar_chunk = blelloch_affine_scan(ar_a, ar_b, y0=y_prev, use_float64=True)  # [B, C_tgt, chunk_len]
            y_prev = ar_chunk[:, :, -1].clone()

            # Smooth seasonality (float64 modular phase from int64 global time) + normalized drift.
            t_f64 = torch.arange(t0, t1, device=device, dtype=torch.int64).to(dtype=torch.float64)  # [chunk_len]
            y_bg = ar_chunk + dip_offset_val[:, :, None]
            if has_seasonal:
                for harm in range(2):
                    periods_h = seasonal_periods[:, :, harm : harm + 1]  # [B, C_tgt, 1]
                    phase_h = (
                        torch.remainder(t_f64[None, None, :], periods_h) / periods_h * _TWO_PI
                        + seasonal_phases[:, :, harm : harm + 1]
                    )  # [B, C_tgt, chunk_len]
                    y_bg = y_bg + seasonal_amps[:, :, harm : harm + 1] * torch.sin(phase_h)
            if self.background_drift_std > 0.0:
                y_bg = y_bg + drift_slopes[:, :, None] * (t_f64[None, None, :] / drift_denom)

            chunk_add = torch.zeros((batch_size, num_tgt, chunk_len), device=device, dtype=torch.float64)
            chunk_mult = torch.ones((batch_size, num_tgt, chunk_len), device=device, dtype=torch.float64)

            # Genuine channels: sparse factual path OR unified chunked causal intervention path.
            for g_idx in range(num_gen):
                cov_slice = torch.zeros((batch_size, 1, chunk_len), device=device, dtype=torch.float64)
                cov_2d = cov_slice[:, 0, :]
                widths_g = event_widths[:, g_idx]
                prim_start_g = primary_hist_starts[:, g_idx]
                post_start_g = post_starts[:, g_idx]
                post_fire_g = post_fires[:, g_idx]

                # Populate factual binary pulses strictly in chronological order.
                for slot in range(k_max):
                    _write_sparse_binary_chunk(
                        cov_2d,
                        starts=extra_hist_starts[:, g_idx, slot],
                        widths=widths_g,
                        valid=extra_hist_valid[:, g_idx, slot],
                        t_start=t0,
                        t_end=t1,
                        precomputed_max_ov=slot_max_ov.get(("bin_ext", g_idx, slot)),
                    )
                _write_sparse_binary_chunk(
                    cov_2d,
                    starts=prim_start_g,
                    widths=widths_g,
                    valid=all_true_b,
                    t_start=t0,
                    t_end=t1,
                    precomputed_max_ov=slot_max_ov.get(("bin_prim", g_idx, 0)),
                )
                _write_sparse_binary_chunk(
                    cov_2d,
                    starts=post_start_g,
                    widths=widths_g,
                    valid=post_fire_g,
                    t_start=t0,
                    t_end=t1,
                    precomputed_max_ov=slot_max_ov.get(("bin_post", g_idx, 0)),
                )

                if g_idx in cov_specs_by_ch:
                    first_t = first_interv_t_by_gen[g_idx]
                    # Apply interventions on overlapping window; keep scan state advancing causally.
                    cov_slice = _apply_chunk_interventions(
                        cov_slice,
                        specs=cov_specs_by_ch[g_idx],
                        seq_len=seq_len,
                        t_start=t0,
                        t_end=t1,
                        batch_perm=batch_perm,
                    )
                    u_g = cov_slice[:, 0, :]  # [B, chunk_len]
                    env_g, env_prev_by_gen[g_idx], zero_run_prev_by_gen[g_idx] = _causal_envelope_scan_f64(
                        u_g,
                        gen_rhos[:, g_idx],
                        env_prev_by_gen[g_idx],
                        zero_run_prev_by_gen[g_idx],
                        eff_tail=eff_tail,
                    )
                    if t1 <= first_t:
                        # Strictly pre-intervention chunk: preserve exact sparse factual values.
                        self._apply_sparse_channel_effects_chunk(
                            chunk_add,
                            chunk_mult,
                            g_idx=g_idx,
                            extra_hist_starts=extra_hist_starts,
                            extra_hist_valid=extra_hist_valid,
                            primary_hist_starts=primary_hist_starts,
                            post_starts=post_starts,
                            post_fires=post_fires,
                            event_widths=event_widths,
                            target_assignment=target_assignment,
                            effect_mode_ids=effect_mode_ids,
                            effect_signs=effect_signs,
                            effect_amplitudes=effect_amplitudes,
                            dip_alphas=dip_alphas,
                            decay_taus=decay_taus,
                            rebound_fracs=rebound_fracs,
                            all_true_b=all_true_b,
                            k_max=k_max,
                            eff_tail=eff_tail,
                            t0=t0,
                            t1=t1,
                            slot_max_ov=slot_max_ov,
                        )
                    else:
                        mode_g = effect_mode_ids[:, g_idx][:, None]  # [B, 1]
                        signed_amp_g = (effect_signs[:, g_idx] * effect_amplitudes[:, g_idx])[:, None]
                        add_g = torch.zeros_like(u_g)
                        add_g = torch.where(mode_g == _MODE_TO_ID["step_shift"], signed_amp_g * u_g, add_g)
                        add_g = torch.where(mode_g == _MODE_TO_ID["exp_decay"], signed_amp_g * env_g, add_g)
                        add_g = torch.where(
                            mode_g == _MODE_TO_ID["rebound_pulse"],
                            signed_amp_g * (u_g - rebound_fracs[:, g_idx][:, None] * (env_g - u_g)),
                            add_g,
                        )
                        dip_mult_g = 1.0 + torch.clamp(
                            (effect_signs[:, g_idx] * dip_alphas[:, g_idx])[:, None] * u_g,
                            min=_DIP_CLAMP_LOW,
                            max=_DIP_CLAMP_HIGH,
                        )
                        is_dip_g = mode_g == dip_id
                        tgt_assign_g = target_assignment[:, g_idx]
                        if t0 < first_t:
                            # Straddling chunk: blend bit-exact sparse factual prefix [t0, first_t)
                            # with scan evaluation on [first_t, t1).
                            pre_add = torch.zeros_like(chunk_add)
                            pre_mult = torch.ones_like(chunk_mult)
                            self._apply_sparse_channel_effects_chunk(
                                pre_add,
                                pre_mult,
                                g_idx=g_idx,
                                extra_hist_starts=extra_hist_starts,
                                extra_hist_valid=extra_hist_valid,
                                primary_hist_starts=primary_hist_starts,
                                post_starts=post_starts,
                                post_fires=post_fires,
                                event_widths=event_widths,
                                target_assignment=target_assignment,
                                effect_mode_ids=effect_mode_ids,
                                effect_signs=effect_signs,
                                effect_amplitudes=effect_amplitudes,
                                dip_alphas=dip_alphas,
                                decay_taus=decay_taus,
                                rebound_fracs=rebound_fracs,
                                all_true_b=all_true_b,
                                k_max=k_max,
                                eff_tail=eff_tail,
                                t0=t0,
                                t1=t1,
                                slot_max_ov=slot_max_ov,
                            )
                            is_pre = (torch.arange(t0, t1, device=device, dtype=torch.int64) < first_t)[None, :]
                            for tgt_idx in range(num_tgt):
                                row_mask = tgt_assign_g == tgt_idx
                                add_mask = row_mask[:, None] & (~is_dip_g)
                                mul_mask = row_mask[:, None] & is_dip_g
                                eff_add_t = torch.where(is_pre, pre_add[:, tgt_idx, :], add_g)
                                eff_mul_t = torch.where(is_pre, pre_mult[:, tgt_idx, :], dip_mult_g)
                                chunk_add[:, tgt_idx, :] = torch.where(
                                    add_mask, chunk_add[:, tgt_idx, :] + eff_add_t, chunk_add[:, tgt_idx, :]
                                )
                                chunk_mult[:, tgt_idx, :] = torch.where(
                                    mul_mask, chunk_mult[:, tgt_idx, :] * eff_mul_t, chunk_mult[:, tgt_idx, :]
                                )
                        else:
                            for tgt_idx in range(num_tgt):
                                row_mask = tgt_assign_g == tgt_idx
                                add_mask = row_mask[:, None] & (~is_dip_g)
                                mul_mask = row_mask[:, None] & is_dip_g
                                chunk_add[:, tgt_idx, :] = torch.where(
                                    add_mask, chunk_add[:, tgt_idx, :] + add_g, chunk_add[:, tgt_idx, :]
                                )
                                chunk_mult[:, tgt_idx, :] = torch.where(
                                    mul_mask, chunk_mult[:, tgt_idx, :] * dip_mult_g, chunk_mult[:, tgt_idx, :]
                                )
                else:
                    # Fast sparse factual path matching unified causal recurrence (truncates primary tail at post_start).
                    self._apply_sparse_channel_effects_chunk(
                        chunk_add,
                        chunk_mult,
                        g_idx=g_idx,
                        extra_hist_starts=extra_hist_starts,
                        extra_hist_valid=extra_hist_valid,
                        primary_hist_starts=primary_hist_starts,
                        post_starts=post_starts,
                        post_fires=post_fires,
                        event_widths=event_widths,
                        target_assignment=target_assignment,
                        effect_mode_ids=effect_mode_ids,
                        effect_signs=effect_signs,
                        effect_amplitudes=effect_amplitudes,
                        dip_alphas=dip_alphas,
                        decay_taus=decay_taus,
                        rebound_fracs=rebound_fracs,
                        all_true_b=all_true_b,
                        k_max=k_max,
                        eff_tail=eff_tail,
                        t0=t0,
                        t1=t1,
                        slot_max_ov=slot_max_ov,
                    )

                latent_out[:, num_tgt + g_idx, t0:t1] = cov_slice[:, 0, :].to(dtype=self.output_dtype)

            # Combine (base + additive) * multiplicative once in float64 before final storage cast.
            y_chunk = (y_bg + chunk_add) * chunk_mult
            latent_out[:, :num_tgt, t0:t1] = y_chunk.to(dtype=self.output_dtype)

            # Distractor channels: identical distribution, strictly zero target effect.
            for d_idx in range(num_dist):
                cov_ch = num_gen + d_idx
                cov_slice = torch.zeros((batch_size, 1, chunk_len), device=device, dtype=torch.float64)
                cov_2d = cov_slice[:, 0, :]
                widths_d = event_widths[:, cov_ch]
                for slot in range(k_max):
                    _write_sparse_binary_chunk(
                        cov_2d,
                        starts=extra_hist_starts[:, cov_ch, slot],
                        widths=widths_d,
                        valid=extra_hist_valid[:, cov_ch, slot],
                        t_start=t0,
                        t_end=t1,
                        precomputed_max_ov=slot_max_ov.get(("bin_ext", cov_ch, slot)),
                    )
                _write_sparse_binary_chunk(
                    cov_2d,
                    starts=primary_hist_starts[:, cov_ch],
                    widths=widths_d,
                    valid=all_true_b,
                    t_start=t0,
                    t_end=t1,
                    precomputed_max_ov=slot_max_ov.get(("bin_prim", cov_ch, 0)),
                )
                _write_sparse_binary_chunk(
                    cov_2d,
                    starts=post_starts[:, cov_ch],
                    widths=widths_d,
                    valid=post_fires[:, cov_ch],
                    t_start=t0,
                    t_end=t1,
                    precomputed_max_ov=slot_max_ov.get(("bin_post", cov_ch, 0)),
                )
                if cov_ch in cov_specs_by_ch:
                    cov_slice = _apply_chunk_interventions(
                        cov_slice,
                        specs=cov_specs_by_ch[cov_ch],
                        seq_len=seq_len,
                        t_start=t0,
                        t_end=t1,
                        batch_perm=batch_perm,
                    )
                latent_out[:, num_tgt + cov_ch, t0:t1] = cov_slice[:, 0, :].to(dtype=self.output_dtype)

            # Chunk-bounded finiteness check (avoids allocating full [B, C, L] temporaries).
            all_finite = all_finite & torch.isfinite(latent_out[:, :, t0:t1]).all()

        if not bool(all_finite.item()):
            raise ValueError(
                "LongRangePrecedentNode produced non-finite values (check intervention inputs or parameters)."
            )

        # 5. Update binary flags without inspecting replacement float values.
        cov_is_binary = torch.ones((batch_size, num_cov), device=device, dtype=torch.bool)
        cov_valid_mask = torch.ones((batch_size, num_cov), device=device, dtype=torch.bool)
        for spec in effective_cov_specs:
            cov_is_binary = _update_is_binary_after_intervention(
                cov_is_binary,
                spec,
                channel_mask=cov_valid_mask,
                batch_perm=batch_perm,
            )

        # 6. Emit signal, ChannelContract, role metadata, and batch-leading precedent metadata.
        state.data[self.out_key] = latent_out
        invalidate_fq_if_owner(
            state.meta, self.out_key, data=state.data, contract_out_key=self.contract_out_key
        )
        if self.contract_out_key is not None:
            channel_mask = torch.ones((batch_size, total_ch), device=device, dtype=torch.bool)
            target_mask = torch.zeros((batch_size, total_ch), device=device, dtype=torch.bool)
            target_mask[:, :num_tgt] = True
            known_future_mask = torch.zeros((batch_size, total_ch), device=device, dtype=torch.bool)
            known_future_mask[:, num_tgt:] = True
            is_binary = torch.zeros((batch_size, total_ch), device=device, dtype=torch.bool)
            is_binary[:, num_tgt:] = cov_is_binary
            contract = ChannelContract._construct_unchecked(
                channel_mask=channel_mask,
                target_mask=target_mask,
                known_future_mask=known_future_mask,
                is_binary=is_binary,
                obs_mask=torch.ones((batch_size, total_ch, seq_len), device=device, dtype=torch.bool),
                origin=origin,
                future_cutoff=torch.full((batch_size, total_ch), seq_len, device=device, dtype=torch.int64),
                is_categorical=torch.zeros((batch_size, total_ch), device=device, dtype=torch.bool),
            )
            state.data[self.contract_out_key] = contract
            retire_fq_kf_authority(state.meta, self.contract_out_key)
        else:
            state.meta["contract_omitted"] = True

        role_names = [LONG_RANGE_ROLE_GENUINE] * num_gen + [LONG_RANGE_ROLE_DISTRACTOR] * num_dist
        role_ids_row = torch.tensor(
            [COVARIATE_ROLE_TO_ID[r] for r in role_names], device=device, dtype=torch.int64
        )
        role_ids = role_ids_row[None, :].expand(batch_size, num_cov).clone()  # [B, C_cov]
        state.meta["covariate_roles"] = {
            "out_key": self.out_key,
            "num_targets": num_tgt,
            "role_names": role_names,
            "role_vocab": list(SUPPORTED_COVARIATE_ROLES),
            "role_ids": role_ids,
            "emit_role_label": self.emit_role_label,
        }
        if self.emit_role_label:
            state.y["covariate_roles"] = role_ids

        intervened = bool(effective_cov_specs)
        state.meta["long_range_precedent"] = {
            "origin": origin,
            "target_assignment": target_assignment,
            "effect_mode_ids": effect_mode_ids,
            "effect_mode_names": SUPPORTED_LONG_RANGE_EFFECT_MODES,
            "enabled_effect_modes": self.effect_modes,
            "effect_signs": effect_signs,
            "effect_amplitudes": effect_amplitudes,
            "dip_alphas": dip_alphas,
            "decay_taus": decay_taus,
            "rebound_fracs": rebound_fracs,
            "event_widths": event_widths,
            "post_fires": post_fires,
            "post_starts": post_starts,
            "primary_hist_starts": primary_hist_starts,
            "primary_distances": primary_distances,
            "nearest_precedent_distances": primary_distances.clone(),
            "num_hist_events": num_hist_events,
            "extra_hist_starts": extra_hist_starts,
            "extra_hist_valid": extra_hist_valid,
            "ar_phis": ar_phis,
            "seasonal_active": seasonal_active,
            "seasonal_periods": seasonal_periods,
            "drift_slopes": drift_slopes,
            "role_ids": role_ids,
            "dip_baseline_offset": self.dip_baseline_offset,
            "eff_tail": eff_tail,
            "chunk_size": self.chunk_size,
            "intervened": intervened,
            "intervened_cov_channels": tuple(sorted(cov_specs_by_ch.keys())),
            "factual_events_note": "factual_pre_intervention" if intervened else "factual",
        }
        return state


def build_v21_long_range_precedent_pipeline(
    *,
    seq_len: int = 65536,
    horizon: int | None = 512,
    origin_frac_range: tuple[float, float] = (0.75, 0.95),
    num_targets: int = 2,
    num_genuine_precedents: int = 2,
    num_distractor_precedents: int = 2,
    chunk_size: int = 32768,
    distance_range: tuple[int, int] = (100, 1_000_000),
    width_range: tuple[int, int] = (1, 64),
    extra_hist_events_range: tuple[int, int] = (0, 2),
    post_event_prob: float = 0.85,
    effect_modes: Sequence[str] = SUPPORTED_LONG_RANGE_EFFECT_MODES,
    effect_amplitude_range: tuple[float, float] = (1.5, 4.0),
    dip_alpha_range: tuple[float, float] = (0.15, 0.55),
    dip_baseline_offset: float = 3.0,
    decay_tau_range: tuple[float, float] = (4.0, 48.0),
    rebound_frac_range: tuple[float, float] = (0.25, 0.65),
    max_effect_tail: int = 256,
    background_ar_phi_range: tuple[float, float] = (0.80, 0.995),
    background_seasonal_prob: float = 0.5,
    background_drift_std: float = 0.0,
    output_dtype: torch.dtype = torch.float32,
    permute_channels: bool = True,
    p_future_cut: float = 0.0,
    emit_role_label: bool = True,
) -> SynthPipeline:
    """Build the Aionoscope v2.1 ``O(L)`` long-range precedent retrieval ``SynthPipeline``.

    Chains ``DenseLatentView -> [FutureCutoffView] -> [VariatePermutationView]``
    with shared variate permutation across views, zero ``NormalizeView``, and
    zero ``HistoryCropNode`` (visible-coordinate root contract).
    """
    if isinstance(p_future_cut, bool) or not isinstance(p_future_cut, (int, float)):
        raise TypeError(f"p_future_cut must be a float in [0, 1], got {type(p_future_cut).__name__}.")
    cutoff_prob = float(p_future_cut)
    if not math.isfinite(cutoff_prob) or not (0.0 <= cutoff_prob <= 1.0):
        raise ValueError(f"p_future_cut must be in [0, 1], got {p_future_cut!r}.")

    node = LongRangePrecedentNode(
        seq_len=seq_len,
        horizon=horizon,
        origin_frac_range=origin_frac_range,
        num_targets=num_targets,
        num_genuine_precedents=num_genuine_precedents,
        num_distractor_precedents=num_distractor_precedents,
        chunk_size=chunk_size,
        distance_range=distance_range,
        width_range=width_range,
        extra_hist_events_range=extra_hist_events_range,
        post_event_prob=post_event_prob,
        effect_modes=effect_modes,
        effect_amplitude_range=effect_amplitude_range,
        dip_alpha_range=dip_alpha_range,
        dip_baseline_offset=dip_baseline_offset,
        decay_tau_range=decay_tau_range,
        rebound_frac_range=rebound_frac_range,
        max_effect_tail=max_effect_tail,
        background_ar_phi_range=background_ar_phi_range,
        background_seasonal_prob=background_seasonal_prob,
        background_drift_std=background_drift_std,
        output_dtype=output_dtype,
        emit_role_label=emit_role_label,
    )
    process = ProcessGraph(
        name="V21LongRangePrecedentProcess",
        outputs={"latent", "channel_contract"},
        base_meta={
            "seq_len": seq_len,
            "horizon": horizon,
            "num_targets": num_targets,
            "num_genuine_precedents": num_genuine_precedents,
            "num_distractor_precedents": num_distractor_precedents,
            "chunk_size": chunk_size,
            "permute_channels": bool(permute_channels),
        },
        graph=node,
    )

    clean_steps: list[Any] = [DenseLatentView()]
    if permute_channels:
        clean_steps.append(VariatePermutationView(share_across_views=True))
    views: dict[str, Any] = {
        "clean": clean_steps[0] if len(clean_steps) == 1 else ViewChain(*clean_steps)
    }

    if cutoff_prob > 0.0:
        cutoff_steps: list[Any] = [
            DenseLatentView(),
            FutureCutoffView(p_future_cut=cutoff_prob),
        ]
        if permute_channels:
            cutoff_steps.append(VariatePermutationView(share_across_views=True))
        views["cutoff"] = ViewChain(*cutoff_steps)

    return SynthPipeline(process=process, views=views)
