"""Tier-1 online GPU multivariate coupling nodes and ``HistoryCropNode``.

All coupling nodes operate strictly causally on ``[B, C, H + L]`` tensors,
preserve strict i.i.d. independence across batch rows (no round-robin driver
reuse), pass ``C = 1`` inputs straight through unchanged, avoid circular FFT
delays, and avoid whole-window standardization.

Design notes:
    - ``CausalLaggedSCMNode`` replaces whole-series extremum thresholds (such as
      ``S2Generator`` ``e3fc1397``, MIT) with prefix-``H`` quantiles and
      strictly causal integer ``gather`` lags.
    - ``HistoryCropNode`` performs the single post-coupling ``H + L -> L`` crop
      and shifts ``ChannelContract`` masks/cutoffs consistently.

Lean: ``lean/Aiono/Causal/{ContractPropagation,Interventions,Planner}.lean``, ``lean/Aiono/Stochastic/Variance.lean``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F

from ..core.events import EventBatch
from ..core.types import ChannelContract
from ..core.utils import utils_invalidate_oracle_meta
from ._scan import _autocast_device_type, _fp32_no_autocast, blelloch_affine_scan, parallel_markov_chain
from ._tier1_common import (
    emit_root_outputs,
    record_tier1_meta,
    sample_uniform_range,
    validate_range,
    validate_tier1_dims,
    validate_unique_names,
)
from .graph import (
    ProcessNode,
    ProcessState,
    _propagate_signal_lineage,
    _record_required_history_len,
)

SUPPORTED_SPECTRUM_MODES: tuple[str, ...] = ("dominant", "uniform", "power_law", "dipole")
SUPPORTED_FUNCTIONAL_MODES: tuple[str, ...] = (
    "tanh",
    "softplus",
    "abs",
    "clip",
    "piecewise_linear",
    "quantize",
)
SUPPORTED_SCM_MECHANISMS: tuple[str, ...] = ("linear", "tanh", "relu", "sin", "gate")
EXTENDED_SCM_ACTIVATIONS: tuple[str, ...] = (
    "linear",
    "tanh",
    "relu",
    "sin",
    "softplus",
    "quadratic",
)


def _extract_coupling_input(
    state: ProcessState,
    *,
    in_key: str,
    contract_key: str | None,
    name: str,
) -> tuple[torch.Tensor, ChannelContract | None]:
    if in_key not in state.data:
        raise ValueError(f"{name} requires '{in_key}' in state.data.")
    signal = state.data[in_key]
    if not isinstance(signal, torch.Tensor) or signal.ndim != 3:
        raise ValueError(
            f"{name} expects '{in_key}' to be a 3-D Tensor [B, C, H+L], "
            f"got {type(signal).__name__} with shape {getattr(signal, 'shape', None)}."
        )
    contract: ChannelContract | None = None
    if contract_key is not None and contract_key in state.data:
        raw_contract = state.data[contract_key]
        if not isinstance(raw_contract, ChannelContract):
            raise TypeError(
                f"{name} expects '{contract_key}' to be a ChannelContract, "
                f"got {type(raw_contract).__name__}."
            )
        raw_contract.validate_for_signal(signal, name=name)
        contract = raw_contract
    return signal, contract


def _propagate_contract_linear_mix(
    contract: ChannelContract,
    active_weights: torch.Tensor,
    *,
    obs_mask_source: torch.Tensor | None = None,
) -> ChannelContract:
    """Propagate ChannelContract metadata across an instantaneous linear mix ``[B, C, K]``."""
    active = active_weights.to(dtype=torch.bool)  # [B, C, K]
    batch_size, out_channels, _ = active.shape
    device = active.device
    src_obs = contract.obs_mask if obs_mask_source is None else obs_mask_source  # [B, K, T]

    out_channel_mask = active.any(dim=2) & contract.channel_mask  # [B, C]
    out_target_mask = (active & contract.target_mask[:, None, :]).any(dim=2) & out_channel_mask  # [B, C]
    all_known = (~active | contract.known_future_mask[:, None, :]).all(dim=2)  # [B, C]
    out_known_future_mask = out_channel_mask & ~out_target_mask & all_known  # [B, C]
    out_is_binary = torch.zeros((batch_size, out_channels), dtype=torch.bool, device=device)  # [B, C]
    out_is_categorical = torch.zeros(
        (batch_size, out_channels), dtype=torch.bool, device=device
    )  # [B, C]

    source_missing = (~src_obs | ~contract.channel_mask[:, :, None]).to(dtype=torch.float32)  # [B, K, T]
    has_missing = (
        torch.einsum("bck,bkt->bct", active.to(dtype=torch.float32), source_missing) > 0.0
    )  # [B, C, T]
    out_obs_mask = out_channel_mask[:, :, None] & ~has_missing  # [B, C, T]

    seq_len = src_obs.shape[2]
    per_source_cutoff = torch.where(
        active,
        contract.future_cutoff[:, None, :],
        torch.full((batch_size, out_channels, active.shape[2]), seq_len, device=device, dtype=torch.int64),
    )  # [B, C, K]
    out_cutoff = torch.where(
        out_channel_mask,
        per_source_cutoff.amin(dim=2),
        torch.zeros((batch_size, out_channels), device=device, dtype=torch.int64),
    )  # [B, C]

    return contract.replace(
        channel_mask=out_channel_mask,
        target_mask=out_target_mask,
        known_future_mask=out_known_future_mask,
        is_binary=out_is_binary,
        obs_mask=out_obs_mask,
        future_cutoff=out_cutoff,
        is_categorical=out_is_categorical,
    )


def _contract_available_mask(
    contract: ChannelContract | None,
    *,
    batch_size: int,
    channels: int,
    total_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Return ``bool[B, C, T]`` marking contract-available entries (obs, channel, cutoff)."""
    if contract is None:
        return torch.ones((batch_size, channels, total_len), dtype=torch.bool, device=device)
    t_idx = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, T]
    origin_cutoff = torch.minimum(contract.origin[:, None], contract.future_cutoff)  # [B, C]
    eff_cutoff = torch.where(
        contract.known_future_mask, contract.future_cutoff, origin_cutoff
    )  # [B, C]
    return (
        contract.channel_mask[:, :, None]
        & contract.obs_mask
        & (t_idx < eff_cutoff[:, :, None])
    )  # [B, C, T]


def _causal_shift(signal: torch.Tensor, lag: int) -> torch.Tensor:
    """Shift ``[B, C, T]`` strictly into the past by integer ``lag >= 0`` with zero-pad."""
    if lag == 0:
        return signal
    seq_len = int(signal.shape[-1])
    if lag >= seq_len:
        return torch.zeros_like(signal)
    return F.pad(signal[:, :, :-lag], (lag, 0))


def _causal_shift_bool(mask: torch.Tensor, lag: int, fill: bool = True) -> torch.Tensor:
    """Shift bool ``[B, C, T]`` into the past by integer ``lag >= 0``."""
    if lag == 0:
        return mask
    seq_len = int(mask.shape[-1])
    if lag >= seq_len:
        return torch.full_like(mask, fill)
    pad = torch.full(
        (mask.shape[0], mask.shape[1], lag),
        fill,
        dtype=torch.bool,
        device=mask.device,
    )  # [B, C, lag]
    return torch.cat([pad, mask[:, :, :-lag]], dim=-1)


def _random_orthogonal_batch(
    batch_size: int,
    rows: int,
    cols: int,
    *,
    rng: torch.Generator,
    device: torch.device,
    row_mask: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Draw Haar/Stiefel orthonormal matrices ``[B, rows, cols]`` via FP64 right-looking MGS.

    Uses ``float64`` working precision (no cuSOLVER ``torch.linalg.qr`` sync
    overhead and no single-pass ``float32`` orthogonality loss on ill-conditioned
    Gaussian draws). Positive Euclidean normalization enforces ``diag(R) > 0``,
    preserving exact Haar measure on ``O(n)`` / uniform Stiefel measure on ``V_k(R^n)``
    without sign correction. When ``row_mask`` (``bool[B, rows]``) is supplied,
    padded rows are zeroed before orthogonalization so valid channels stay
    orthonormal on their active subspace.
    """
    with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
        raw = torch.randn(
            (batch_size, rows, cols), generator=rng, device=device, dtype=torch.float32
        ).to(dtype=torch.float64)  # [B, R, K]
        if row_mask is not None:
            raw = torch.where(row_mask[:, :, None], raw, torch.zeros_like(raw))
        work = raw.clone()  # [B, R, K]
        basis: list[torch.Tensor] = []
        for col_idx in range(cols):
            vec = work[:, :, col_idx]  # [B, R]
            norm = vec.norm(dim=-1, keepdim=True)  # [B, 1]
            # Keep zero-norm (rank-deficient padded) columns at exact zero.
            q_col = torch.where(norm > 1e-12, vec / norm.clamp(min=1e-12), torch.zeros_like(vec))
            basis.append(q_col)
            if col_idx + 1 < cols:
                rem = work[:, :, col_idx + 1 :]  # [B, R, K - col_idx - 1]
                proj = torch.einsum("br,brk->bk", q_col, rem)  # [B, K - col_idx - 1]
                work[:, :, col_idx + 1 :] = rem - q_col[:, :, None] * proj[:, None, :]
        return torch.stack(basis, dim=-1).to(dtype=dtype)  # [B, R, K]


def _random_active_orthogonal_square(
    batch_size: int,
    channels: int,
    valid_src: torch.Tensor,
    *,
    rng: torch.Generator,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Draw Haar-orthogonal matrices ``[B, C, C]`` restricted to active indices per row.

    Scatters the ``V_b`` orthonormal FP64 MGS columns directly onto the ``V_b``
    active column indices so non-contiguous masks (e.g. ``[True, False, True]``)
    preserve exact Haar measure on ``O(V_b)`` with zero rank collapse.
    """
    with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
        active_count = valid_src.sum(dim=1)  # [B]
        ch_idx = torch.arange(channels, device=device, dtype=torch.int64)[None, :].expand(
            batch_size, channels
        )  # [B, C]
        sort_key = torch.where(valid_src, ch_idx, ch_idx + channels)  # [B, C]
        active_order = torch.argsort(sort_key, dim=1)  # [B, C]
        slot_valid = ch_idx < active_count[:, None]  # [B, C]

        raw_compact = torch.randn(
            (batch_size, channels, channels),
            generator=rng,
            device=device,
            dtype=torch.float32,
        ).to(dtype=torch.float64)  # [B, C, C]
        compact_mask = slot_valid[:, :, None] & slot_valid[:, None, :]  # [B, C, C]
        work = torch.where(compact_mask, raw_compact, torch.zeros_like(raw_compact))
        basis: list[torch.Tensor] = []
        for col_idx in range(channels):
            vec = work[:, :, col_idx]  # [B, C]
            norm = vec.norm(dim=-1, keepdim=True)  # [B, 1]
            q_col = torch.where(norm > 1e-12, vec / norm.clamp(min=1e-12), torch.zeros_like(vec))
            basis.append(q_col)
            if col_idx + 1 < channels:
                rem = work[:, :, col_idx + 1 :]
                proj = torch.einsum("br,brk->bk", q_col, rem)
                work[:, :, col_idx + 1 :] = rem - q_col[:, :, None] * proj[:, None, :]
        q_compact = torch.stack(basis, dim=-1).to(dtype=dtype)  # [B, C, C]

        row_scatter_idx = active_order[:, :, None].expand(batch_size, channels, channels)
        q_rows = torch.zeros_like(q_compact)
        q_rows.scatter_(dim=1, index=row_scatter_idx, src=q_compact)
        col_scatter_idx = active_order[:, None, :].expand(batch_size, channels, channels)
        out = torch.zeros_like(q_compact)
        out.scatter_(dim=2, index=col_scatter_idx, src=q_rows)
        return out


class VariableChannelCountNode(ProcessNode):
    """Randomly mask each batch row to ``V_b ~ U{min_channels..max_channels}`` active channels.

    Placed once after online/offline root routing and before coupling so active
    width never fingerprints root sources. Updates ``ChannelContract`` masks,
    preserves at least one active target whenever ``target_mask`` is non-empty,
    and invalidates offline oracle metadata whenever any channel is dropped.
    """

    def __init__(
        self,
        *,
        min_channels: int = 1,
        max_channels: int | None = None,
        contiguous: bool = True,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "VariableChannelCountNode",
    ) -> None:
        super().__init__()
        if isinstance(min_channels, bool) or not isinstance(min_channels, int) or min_channels < 1:
            raise ValueError(f"min_channels must be an int >= 1, got {min_channels!r}.")
        if max_channels is not None:
            if (
                isinstance(max_channels, bool)
                or not isinstance(max_channels, int)
                or max_channels < min_channels
            ):
                raise ValueError(
                    f"max_channels must be an int >= min_channels ({min_channels}), "
                    f"got {max_channels!r}."
                )
        self.min_channels = min_channels
        self.max_channels = max_channels
        self.contiguous = bool(contiguous)
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Sample per-row active channel masks and update signal and contract."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name=self.node_name,
        )
        batch_size, channels, total_len = signal.shape
        device = signal.device
        max_ch = channels if self.max_channels is None else self.max_channels
        if max_ch > channels:
            raise ValueError(
                f"{self.node_name} max_channels ({max_ch}) exceeds tensor C={channels}."
            )
        if self.min_channels > channels:
            raise ValueError(
                f"{self.node_name} min_channels ({self.min_channels}) exceeds tensor C={channels}."
            )

        if contract is None:
            contract = ChannelContract.default_univariate(
                batch_size=batch_size, channels=channels, seq_len=total_len, device=device
            )

        in_valid = contract.channel_mask  # [B, C]
        in_target = contract.target_mask  # [B, C]
        avail_count = in_valid.sum(dim=1)  # [B]
        drawn = torch.randint(
            self.min_channels,
            max_ch + 1,
            (batch_size,),
            generator=rng,
            device=device,
            dtype=torch.int64,
        )  # [B]
        active_counts = torch.minimum(drawn, avail_count)  # [B]

        ch_arange = torch.arange(channels, device=device, dtype=torch.int64)[None, :].expand(
            batch_size, channels
        )  # [B, C]
        if self.contiguous:
            order_key = torch.where(in_valid, ch_arange, ch_arange + channels)  # [B, C]
            order = torch.argsort(order_key, dim=1)  # [B, C]
        else:
            scores = torch.rand((batch_size, channels), generator=rng, device=device)  # [B, C]
            masked_scores = torch.where(in_valid, scores, torch.full_like(scores, -1.0))  # [B, C]
            order = torch.argsort(masked_scores, dim=1, descending=True)  # [B, C]

        pos_in_order = torch.empty_like(order)  # [B, C]
        pos_in_order.scatter_(dim=1, index=order, src=ch_arange)
        keep_mask = in_valid & (pos_in_order < active_counts[:, None])  # [B, C]

        # Guarantee >= 1 active target whenever input target_mask is non-empty (vectorized, zero host sync).
        has_tgt = in_target.any(dim=1)  # [B]
        missing_tgt = has_tgt & ~(in_target & keep_mask).any(dim=1)  # [B]
        tgt_key = torch.where(in_target, pos_in_order, torch.full_like(pos_in_order, channels))  # [B, C]
        first_tgt = tgt_key.argmin(dim=1)  # [B]
        add_mask = F.one_hot(first_tgt, num_classes=channels).to(dtype=torch.bool)  # [B, C]
        nontgt_kept = keep_mask & ~in_target
        drop_key = torch.where(
            nontgt_kept, pos_in_order, torch.full_like(pos_in_order, -1)
        )  # [B, C]
        last_nontgt = drop_key.argmax(dim=1)  # [B]
        drop_mask = (
            F.one_hot(last_nontgt, num_classes=channels).to(dtype=torch.bool)
            & nontgt_kept.any(dim=1, keepdim=True)
        )  # [B, C]
        repaired_mask = (keep_mask & ~drop_mask) | add_mask  # [B, C]
        keep_mask = torch.where(missing_tgt[:, None], repaired_mask, keep_mask)  # [B, C]
        active_counts = keep_mask.sum(dim=1)  # [B]

        out = torch.where(keep_mask[:, :, None], signal, torch.zeros_like(signal))  # [B, C, H + L]
        assert contract.is_categorical is not None
        out_contract = ChannelContract._construct_unchecked(
            channel_mask=keep_mask,
            target_mask=contract.target_mask & keep_mask,
            known_future_mask=contract.known_future_mask & keep_mask,
            is_binary=contract.is_binary & keep_mask,
            obs_mask=contract.obs_mask & keep_mask[:, :, None],
            origin=contract.origin,
            future_cutoff=torch.where(
                keep_mask, contract.future_cutoff, torch.zeros_like(contract.future_cutoff)
            ),
            is_categorical=contract.is_categorical & keep_mask,
        )
        state.data[self.out_key] = out
        if self.contract_key is not None:
            state.data[self.contract_key] = out_contract
        state.meta["variable_channel_count"] = {
            "active_counts": active_counts,
            "min_channels": self.min_channels,
            "max_channels": max_ch,
            "contiguous": self.contiguous,
        }
        if (state.meta.get("has_oracle") is True or "oracle_valid" in state.meta) and bool(
            (active_counts < avail_count).any().item()
        ):
            utils_invalidate_oracle_meta(state.meta, reason=self.node_name)
        prev_fq_vc = state.meta.get("fluid_queue_coupled")
        if isinstance(prev_fq_vc, dict) and (prev_fq_vc.get("out_key") or "latent") == self.in_key:
            from .graph import compute_fq_row_sha256

            vc_src_map = state.meta.get("_signal_source_id")
            vc_cur_src = vc_src_map.get(self.in_key) if isinstance(vc_src_map, dict) else None
            vc_oids = prev_fq_vc.get("observable_ids")
            vc_names = prev_fq_vc.get("observable_names")
            vc_dig = prev_fq_vc.get("_fq_row_sha256")
            if (
                not prev_fq_vc.get("__stale__")
                and "source_id" in prev_fq_vc
                and vc_cur_src is not None
                and int(prev_fq_vc["source_id"]) == int(vc_cur_src)
                and isinstance(vc_names, (list, tuple))
                and isinstance(vc_oids, torch.Tensor)
                and vc_oids.shape == (batch_size, channels)
                and isinstance(vc_dig, torch.Tensor)
                and vc_dig.shape == (batch_size, 32)
                and torch.equal(
                    vc_dig.to(device=signal.device),
                    compute_fq_row_sha256(signal, observable_ids=vc_oids, observable_names=vc_names),
                )
            ):
                fq_vc_cp = dict(prev_fq_vc)
                fq_vc_cp["observable_ids"] = vc_oids.clone()
                fq_vc_cp["_fq_row_sha256"] = compute_fq_row_sha256(
                    out, observable_ids=vc_oids, observable_names=vc_names
                )
                state.meta["fluid_queue_coupled"] = fq_vc_cp
            else:
                state.meta["fluid_queue_coupled"] = {"__stale__": True, "out_key": self.in_key}
        prev_dag_vc = state.meta.get("causal_dag")
        if self.out_key == self.in_key and isinstance(prev_dag_vc, dict) and prev_dag_vc.get("out_key") in (None, self.in_key):
            from .graph import compute_fq_row_sha256

            dag_dig_vc = prev_dag_vc.get("_dag_row_sha256")
            if (
                isinstance(dag_dig_vc, torch.Tensor)
                and dag_dig_vc.shape == (batch_size, 32)
                and torch.equal(dag_dig_vc.to(device=signal.device), compute_fq_row_sha256(signal))
            ):
                dag_vc_cp = dict(prev_dag_vc)
                dag_vc_cp["_dag_row_sha256"] = compute_fq_row_sha256(out)
                state.meta["causal_dag"] = dag_vc_cp
            elif "_dag_row_sha256" in prev_dag_vc:
                dag_vc_cp = dict(prev_dag_vc)
                dag_vc_cp.pop("_dag_row_sha256", None)
                state.meta["causal_dag"] = dag_vc_cp
        if self.contract_key is not None:
            from .graph import refresh_fq_kf_authority

            if isinstance(state.meta.get("post_coupling_roles"), dict):
                pcr_vc = state.meta["post_coupling_roles"]
                pcr_kf_vc = pcr_vc.get("known_future_mask")
                if (
                    isinstance(pcr_kf_vc, torch.Tensor)
                    and pcr_kf_vc.shape == out_contract.known_future_mask.shape
                    and pcr_vc.get("contract_key", self.contract_key) == self.contract_key
                ):
                    pcr_vc_cp = dict(pcr_vc)
                    pcr_vc_cp["known_future_mask"] = out_contract.known_future_mask.clone()
                    state.meta["post_coupling_roles"] = pcr_vc_cp
            refresh_fq_kf_authority(
                state.meta,
                in_key=self.in_key,
                out_key=self.out_key,
                old_signal=signal,
                new_signal=out,
                contract_key=self.contract_key,
            )
        _propagate_signal_lineage(
            state.meta,
            in_key=self.in_key,
            out_key=self.out_key,
            carry_forecast_meta=True,
            data=(state.data if self.out_key != self.in_key else None),
            contract_out_key=None,
            incoming_signal=(out if self.out_key != self.in_key else None),
        )
        return state


class IdentityCouplingNode(ProcessNode):
    """Pass-through coupling node for ``C = 1`` and uncoupled multi-channel controls."""

    def __init__(
        self,
        *,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
    ) -> None:
        super().__init__()
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name="IdentityCouplingNode",
        )
        state.data[self.out_key] = signal
        if contract is not None and self.contract_key is not None:
            state.data[self.contract_key] = contract
        _propagate_signal_lineage(
            state.meta,
            in_key=self.in_key,
            out_key=self.out_key,
            carry_forecast_meta=True,
            data=state.data,
            contract_out_key=None,
            incoming_signal=signal,
        )
        return state


class LinearFactorCouplingNode(ProcessNode):
    """Instantaneous linear factor mixing with explicit singular spectrum or moving dipole."""

    def __init__(
        self,
        *,
        mode: str = "power_law",
        power_law_alpha_range: tuple[float, float] = (0.5, 2.0),
        dominant_decay: float = 0.25,
        dipole_rank: int = 3,
        dipole_step_std: float = 0.03,
        dipole_phi: float = 0.985,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "LinearFactorCouplingNode",
    ) -> None:
        super().__init__()
        if mode not in SUPPORTED_SPECTRUM_MODES:
            raise ValueError(
                f"Unsupported LinearFactorCouplingNode mode '{mode}'; "
                f"allowed={SUPPORTED_SPECTRUM_MODES}."
            )
        if dipole_rank < 1:
            raise ValueError(f"dipole_rank must be >= 1, got {dipole_rank}.")
        if not (0.0 < dominant_decay < 1.0):
            raise ValueError(f"dominant_decay must lie in (0, 1), got {dominant_decay}.")
        if not (-1.0 < dipole_phi < 1.0):
            raise ValueError(f"dipole_phi must lie strictly inside (-1, 1), got {dipole_phi}.")
        self.mode = mode
        self.power_law_alpha_range = validate_range(
            power_law_alpha_range, name="power_law_alpha_range", positive=True
        )
        self.dominant_decay = float(dominant_decay)
        self.dipole_rank = dipole_rank
        self.dipole_step_std = float(dipole_step_std)
        self.dipole_phi = float(dipole_phi)
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply linear factor or moving-dipole coupling to ``[B, C, H + L]``."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name=self.node_name,
        )
        batch_size, channels, total_len = signal.shape
        device = signal.device
        if signal.is_complex():
            raise ValueError(
                f"{self.node_name} expects a real-valued signal tensor, got dtype {signal.dtype}."
            )
        if channels == 1:
            state.data[self.out_key] = (
                signal if signal.is_floating_point() else signal.to(dtype=torch.float32)
            )
            if contract is not None and self.contract_key is not None:
                state.data[self.contract_key] = contract
            _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
            return state

        out_dtype = signal.dtype if signal.is_floating_point() else torch.float32
        # bfloat16 shares float32's exponent range, so use float64 intermediates to avoid inf - inf -> NaN.
        work_dtype = (
            torch.float64
            if out_dtype == torch.bfloat16
            else torch.promote_types(torch.float32, out_dtype)
        )
        sig_out = signal if signal.is_floating_point() else signal.to(dtype=out_dtype)
        sig_work = signal.to(dtype=work_dtype)  # [B, C, H + L]

        valid_src = (
            contract.channel_mask
            if contract is not None
            else torch.ones((batch_size, channels), dtype=torch.bool, device=device)
        )  # [B, C]
        active_count = valid_src.sum(dim=1)  # [B]
        coupled_row = active_count >= 2  # [B]
        safe_signal = (
            torch.where(
                contract.obs_mask & valid_src[:, :, None],
                sig_work,
                torch.zeros_like(sig_work),
            )
            if contract is not None
            else sig_work
        )  # [B, C, H + L]

        dipole_col_norms: torch.Tensor | None = None
        scaled_sv: torch.Tensor | None = None
        if self.mode == "dipole":
            rank = min(self.dipole_rank, channels)
            eff_rank = torch.minimum(
                torch.full_like(active_count, rank), active_count
            )  # [B]
            slot_active = torch.arange(rank, device=device, dtype=torch.int64)[None, :] < eff_rank[:, None]  # [B, r]
            # Orthonormal basis over valid channels only so padded rows never resurrect.
            basis = _random_orthogonal_batch(
                batch_size,
                channels,
                rank,
                rng=rng,
                device=device,
                row_mask=valid_src,
                dtype=work_dtype,
            )  # [B, C, r]
            basis = torch.where(slot_active[:, None, :], basis, torch.zeros_like(basis))
            dipole_src = torch.einsum("bcr,bct->brt", basis, safe_signal)  # [B, r, H + L]
            # Sensor lead vectors on unit sphere, masked to active rank and valid rows BEFORE normalization.
            leads_raw = torch.randn(
                (batch_size, channels, rank), generator=rng, device=device, dtype=torch.float32
            ).to(dtype=work_dtype)  # [B, C, r]
            leads_raw = torch.where(
                valid_src[:, :, None] & slot_active[:, None, :],
                leads_raw,
                torch.zeros_like(leads_raw),
            )  # [B, C, r]
            leads = leads_raw / leads_raw.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, C, r]
            leads = torch.where(
                valid_src[:, :, None] & slot_active[:, None, :],
                leads,
                torch.zeros_like(leads),
            )  # [B, C, r]
            # Smooth causal dipole orientation modulation (strictly RNG-driven).
            num_angles = max(1, rank - 1)
            angle_noise = (
                torch.randn(
                    (batch_size, num_angles, total_len),
                    generator=rng,
                    device=device,
                    dtype=torch.float32,
                ).to(dtype=work_dtype)
                * self.dipole_step_std
            )  # [B, r - 1, H + L]
            angle = blelloch_affine_scan(
                torch.full(
                    (batch_size, num_angles, total_len),
                    self.dipole_phi,
                    device=device,
                    dtype=work_dtype,
                ),
                angle_noise,
            )  # [B, r - 1, H + L]
            if rank >= 2:
                has_r2 = (eff_rank >= 2)[:, None]  # [B, 1]
                c0 = torch.where(has_r2, torch.cos(angle[:, 0, :]), torch.ones_like(angle[:, 0, :]))
                s0 = torch.where(has_r2, torch.sin(angle[:, 0, :]), torch.zeros_like(angle[:, 0, :]))
                rot0 = c0 * dipole_src[:, 0, :] - s0 * dipole_src[:, 1, :]
                rot1 = s0 * dipole_src[:, 0, :] + c0 * dipole_src[:, 1, :]
                if rank == 2:
                    rotated = torch.stack([rot0, rot1], dim=1)  # [B, 2, H + L]
                else:
                    has_r3 = (eff_rank >= 3)[:, None]  # [B, 1]
                    c1 = torch.where(has_r3, torch.cos(angle[:, 1, :]), torch.ones_like(angle[:, 1, :]))
                    s1 = torch.where(has_r3, torch.sin(angle[:, 1, :]), torch.zeros_like(angle[:, 1, :]))
                    rot1_b = c1 * rot1 - s1 * dipole_src[:, 2, :]
                    rot2_b = s1 * rot1 + c1 * dipole_src[:, 2, :]
                    if rank == 3:
                        rotated = torch.stack([rot0, rot1_b, rot2_b], dim=1)  # [B, 3, H + L]
                    else:
                        rotated = torch.cat(
                            [rot0[:, None, :], rot1_b[:, None, :], rot2_b[:, None, :], dipole_src[:, 3:, :]],
                            dim=1,
                        )  # [B, r, H + L]
            else:
                rotated = dipole_src
            out_mixed = torch.einsum("bcr,brt->bct", leads, rotated)  # [B, C, H + L]
            out_mixed = torch.where(valid_src[:, :, None], out_mixed, torch.zeros_like(out_mixed))
            active_weights = (
                (leads.abs() > 0.0).any(dim=-1, keepdim=True)
                & valid_src[:, :, None]
                & valid_src[:, None, :]
            )  # [B, C, C]
            dipole_col_norms = leads.norm(dim=1)  # [B, r] (column norms, NOT singular values)
        else:
            active_rank = (torch.cumsum(valid_src.to(dtype=torch.int64), dim=1) - 1).clamp(min=0)
            safe_rank = active_rank.to(dtype=work_dtype)  # [B, C]
            if self.mode == "uniform":
                mixing = _random_active_orthogonal_square(
                    batch_size, channels, valid_src, rng=rng, device=device, dtype=work_dtype
                )  # [B, C, C]
                scaled_sv = valid_src.to(dtype=work_dtype)  # [B, C]
            else:
                uv = _random_active_orthogonal_square(
                    2 * batch_size,
                    channels,
                    valid_src.repeat(2, 1),
                    rng=rng,
                    device=device,
                    dtype=work_dtype,
                )  # [2B, C, C]
                u_mat, v_mat = uv[:batch_size], uv[batch_size:]  # [B, C, C]
                if self.mode == "dominant":
                    raw_sv = torch.where(
                        valid_src,
                        self.dominant_decay ** safe_rank,
                        torch.zeros_like(safe_rank),
                    )  # [B, C]
                else:
                    alpha = sample_uniform_range(
                        self.power_law_alpha_range,
                        (batch_size, 1),
                        rng=rng,
                        device=device,
                        dtype=torch.float32,
                    ).to(dtype=work_dtype)  # [B, 1]
                    raw_sv = torch.where(
                        valid_src,
                        (safe_rank + 1.0).pow(-alpha),
                        torch.zeros_like(safe_rank),
                    )  # [B, C]
                # Normalize Frobenius norm analytically to sqrt(V_b) per row.
                frob_norm = raw_sv.square().sum(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)  # [B, 1]
                target_norm = active_count.clamp(min=1).to(dtype=work_dtype).sqrt()[:, None]  # [B, 1]
                scaled_sv = torch.where(
                    valid_src,
                    raw_sv * (target_norm / frob_norm),
                    torch.zeros_like(raw_sv),
                )  # [B, C]
                mixing = torch.einsum("bck,bk,bjk->bcj", u_mat, scaled_sv, v_mat)  # [B, C, C]
            # Mask BOTH source columns and destination rows to preserve padded channels.
            both_valid = valid_src[:, :, None] & valid_src[:, None, :]  # [B, C, C]
            mixing = torch.where(both_valid, mixing, torch.zeros_like(mixing))  # [B, C, C]
            out_mixed = torch.einsum("bck,bkt->bct", mixing, safe_signal)  # [B, C, H + L]
            active_weights = mixing != 0.0  # [B, C, C]

        # Pass V_b <= 1 rows through bit-unchanged (signal and contract).
        if out_dtype in (torch.float16, torch.bfloat16):
            fmax = float(torch.finfo(out_dtype).max)
            out_cast = out_mixed.clamp(min=-fmax, max=fmax).to(dtype=out_dtype)
        else:
            out_cast = out_mixed.to(dtype=out_dtype)
        out = torch.where(coupled_row[:, None, None], out_cast, sig_out)  # [B, C, H + L]
        state.data[self.out_key] = out
        if contract is not None and self.contract_key is not None:
            mixed_contract = _propagate_contract_linear_mix(contract, active_weights)
            assert contract.is_categorical is not None and mixed_contract.is_categorical is not None
            state.data[self.contract_key] = ChannelContract._construct_unchecked(
                channel_mask=torch.where(coupled_row[:, None], mixed_contract.channel_mask, contract.channel_mask),
                target_mask=torch.where(coupled_row[:, None], mixed_contract.target_mask, contract.target_mask),
                known_future_mask=torch.where(
                    coupled_row[:, None], mixed_contract.known_future_mask, contract.known_future_mask
                ),
                is_binary=torch.where(coupled_row[:, None], mixed_contract.is_binary, contract.is_binary),
                obs_mask=torch.where(coupled_row[:, None, None], mixed_contract.obs_mask, contract.obs_mask),
                origin=contract.origin,
                future_cutoff=torch.where(
                    coupled_row[:, None], mixed_contract.future_cutoff, contract.future_cutoff
                ),
                is_categorical=torch.where(
                    coupled_row[:, None], mixed_contract.is_categorical, contract.is_categorical
                ),
            )
        meta_payload: dict[str, object] = {
            "mode": self.mode,
            "effectively_coupled": coupled_row,
        }
        if dipole_col_norms is not None:
            meta_payload["column_norms"] = dipole_col_norms
        else:
            meta_payload["singular_values"] = scaled_sv
        record_tier1_meta(state, node_key=self.node_name, payload=meta_payload)
        state.meta["linear_coupling"] = dict(meta_payload)
        utils_invalidate_oracle_meta(state.meta, reason=self.node_name)
        _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
        return state


class FunctionalCouplingNode(ProcessNode):
    """Cross-variate shared-source nonlinear coupling with optional Student-t tail shocks.

    For every batch row with active channel count ``V_b >= 2``, draws
    ``n_src = min(2, V_b - 1)`` distinct active source channels, assigns each
    remaining active follower channel ``c`` a source channel ``src_c``, an
    independent nonlinear map ``phi_c``, an optional causal integer lag
    ``lag_c in [0, max_lag]``, and a nonzero mixing weight ``rho_c``. Rows with
    ``V_b <= 1`` pass through bit-unchanged (including their ``ChannelContract``).
    """

    def __init__(
        self,
        *,
        modes: Sequence[str] = SUPPORTED_FUNCTIONAL_MODES,
        clip_abs: float = 2.5,
        quant_levels: int = 8,
        max_lag: int = 0,
        history_len: int = 0,
        rho_range: tuple[float, float] = (0.35, 0.9),
        tail_shock_prob: float = 0.35,
        tail_df_range: tuple[float, float] = (3.5, 8.0),
        tail_scale_clip: float = 4.0,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "FunctionalCouplingNode",
    ) -> None:
        super().__init__()
        mode_tuple = tuple(modes)
        validate_unique_names(
            mode_tuple, allowed=SUPPORTED_FUNCTIONAL_MODES, context="FunctionalCouplingNode"
        )
        if clip_abs <= 0.0:
            raise ValueError("clip_abs must be positive.")
        if isinstance(quant_levels, bool) or not isinstance(quant_levels, int) or quant_levels < 2:
            raise ValueError(f"quant_levels must be an int >= 2, got {quant_levels!r}.")
        if isinstance(max_lag, bool) or not isinstance(max_lag, int) or max_lag < 0:
            raise ValueError(f"max_lag must be a non-negative int, got {max_lag!r}.")
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 0:
            raise ValueError(f"history_len must be a non-negative int, got {history_len!r}.")
        if 0 < history_len < 4:
            raise ValueError(f"history_len must be 0 or >= 4, got {history_len}.")
        rho_low, rho_high = validate_range(rho_range, name="rho_range", positive=True)
        if rho_high > 1.0:
            raise ValueError(f"rho_range high must be <= 1.0, got {rho_high}.")
        if not (0.0 <= float(tail_shock_prob) <= 1.0):
            raise ValueError("tail_shock_prob must lie in [0, 1].")
        df_low, df_high = validate_range(tail_df_range, name="tail_df_range", positive=True)
        if df_low <= 2.0:
            raise ValueError(f"tail_df_range low must be > 2.0, got {df_low}.")
        self.modes = mode_tuple
        self.clip_abs = float(clip_abs)
        self.quant_levels = quant_levels
        self.max_lag = max_lag
        self.history_len = history_len
        self.rho_range = (rho_low, rho_high)
        self.tail_shock_prob = float(tail_shock_prob)
        self.tail_df_range = (df_low, df_high)
        self.tail_scale_clip = float(tail_scale_clip)
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply shared-source lagged nonlinear coupling and optional Student-t shocks."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name=self.node_name,
        )
        batch_size, channels, total_len = signal.shape
        device = signal.device
        if channels == 1:
            state.data[self.out_key] = (
                signal if signal.is_floating_point() else signal.to(dtype=torch.float32)
            )
            if contract is not None and self.contract_key is not None:
                state.data[self.contract_key] = contract
            _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
            return state

        valid_src = (
            contract.channel_mask
            if contract is not None
            else torch.ones((batch_size, channels), dtype=torch.bool, device=device)
        )  # [B, C]
        obs_in = (
            contract.obs_mask
            if contract is not None
            else torch.ones((batch_size, channels, total_len), dtype=torch.bool, device=device)
        )  # [B, C, H + L]

        active_count = valid_src.sum(dim=1)  # [B]
        coupled_row = active_count >= 2  # [B]
        n_src = torch.where(
            coupled_row,
            torch.clamp(active_count - 1, min=0, max=2),
            torch.zeros_like(active_count),
        )  # [B]

        # Random permutation of active channels at the front of order[b].
        scores = torch.rand((batch_size, channels), generator=rng, device=device)  # [B, C]
        masked_scores = torch.where(valid_src, scores, torch.full_like(scores, -1.0))  # [B, C]
        order = torch.argsort(masked_scores, dim=1, descending=True)  # [B, C]
        ch_arange = torch.arange(channels, device=device, dtype=torch.int64)[None, :].expand(
            batch_size, channels
        )  # [B, C]
        pos_in_order = torch.empty_like(order)  # [B, C]
        pos_in_order.scatter_(dim=1, index=order, src=ch_arange)
        is_source = valid_src & coupled_row[:, None] & (pos_in_order < n_src[:, None])  # [B, C]
        is_follower = valid_src & coupled_row[:, None] & ~is_source  # [B, C]

        src_slot = (
            torch.rand((batch_size, channels), generator=rng, device=device)
            * n_src.clamp(min=1)[:, None].to(dtype=torch.float32)
        ).to(dtype=torch.int64).clamp(max=1)  # [B, C]
        chosen_src = torch.gather(order, dim=1, index=src_slot)  # [B, C]
        follower_sources = torch.where(is_follower, chosen_src, ch_arange)  # [B, C]

        mode_ids = torch.randint(
            0, len(self.modes), (batch_size, channels), generator=rng, device=device, dtype=torch.int64
        )  # [B, C]
        gain = sample_uniform_range((0.7, 1.8), (batch_size, channels, 1), rng=rng, device=device)  # [B, C, 1]
        rho_raw = sample_uniform_range(
            self.rho_range, (batch_size, channels), rng=rng, device=device
        )  # [B, C]
        rho = torch.where(is_follower, rho_raw, torch.zeros_like(rho_raw))  # [B, C]
        if self.max_lag > 0:
            lags_raw = torch.randint(
                0,
                self.max_lag + 1,
                (batch_size, channels),
                generator=rng,
                device=device,
                dtype=torch.int64,
            )  # [B, C]
            lags = torch.where(is_follower, lags_raw, torch.zeros_like(lags_raw))  # [B, C]
        else:
            lags = torch.zeros((batch_size, channels), device=device, dtype=torch.int64)  # [B, C]

        safe_signal = torch.where(
            obs_in & valid_src[:, :, None], signal, torch.zeros_like(signal)
        )  # [B, C, H + L]
        src_idx_3d = follower_sources[:, :, None].expand(batch_size, channels, total_len)  # [B, C, H + L]
        src_sig_raw = torch.gather(safe_signal, dim=1, index=src_idx_3d)  # [B, C, H + L]
        src_obs_raw = torch.gather(obs_in, dim=1, index=src_idx_3d)  # [B, C, H + L]

        if self.max_lag > 0:
            t_idx = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, H + L]
            lag_gather_idx = self.max_lag + t_idx - lags[:, :, None]  # [B, C, H + L]
            padded_sig = F.pad(src_sig_raw, (self.max_lag, 0))  # [B, C, H + L + max_lag]
            u_src = torch.gather(padded_sig, dim=-1, index=lag_gather_idx)  # [B, C, H + L]
            padded_obs = F.pad(src_obs_raw, (self.max_lag, 0), value=True)  # [B, C, H + L + max_lag]
            u_obs = torch.gather(padded_obs, dim=-1, index=lag_gather_idx)  # [B, C, H + L]
        else:
            u_src = src_sig_raw
            u_obs = src_obs_raw

        use_prefix_scale = self.history_len >= 4
        if use_prefix_scale:
            if total_len < self.history_len:
                raise ValueError(
                    f"{self.node_name} signal length {total_len} must be >= history_len={self.history_len}."
                )
            mature_start = min(self.max_lag, max(0, self.history_len - 1))
            if self.history_len - mature_start < 4:
                mature_start = 0

            avail_mask = _contract_available_mask(
                contract,
                batch_size=batch_size,
                channels=channels,
                total_len=total_len,
                device=device,
            )  # [B, C, H + L]
            src_avail_raw = torch.gather(avail_mask, dim=1, index=src_idx_3d)  # [B, C, H + L]
            if self.max_lag > 0:
                padded_avail = F.pad(src_avail_raw, (self.max_lag, 0), value=True)
                u_avail = torch.gather(padded_avail, dim=-1, index=lag_gather_idx)
            else:
                u_avail = src_avail_raw

            def _masked_prefix_stats(
                vals: torch.Tensor, mask: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                p_vals = vals[:, :, mature_start : self.history_len]  # [B, C, Hm]
                p_mask = mask[:, :, mature_start : self.history_len] & torch.isfinite(p_vals)  # [B, C, Hm]
                count = p_mask.sum(dim=-1, keepdim=True)  # [B, C, 1]
                safe_count = count.clamp(min=1).to(dtype=vals.dtype)
                p_zero = torch.where(p_mask, p_vals, torch.zeros_like(p_vals))
                mean = p_zero.sum(dim=-1, keepdim=True) / safe_count
                diff = torch.where(p_mask, p_vals - mean, torch.zeros_like(p_vals))
                std = (diff.square().sum(dim=-1, keepdim=True) / safe_count).sqrt()
                return mean, std, count

            src_p_mean, src_p_std, src_p_cnt = _masked_prefix_stats(u_src, u_avail)
            std_floor = 0.05
            u_centered = torch.where(src_p_cnt >= 4, u_src - src_p_mean, u_src)
            u_in = torch.where(
                (src_p_cnt >= 4) & (src_p_std > std_floor),
                u_centered / src_p_std.clamp(min=std_floor),
                u_centered,
            )  # [B, C, H + L]
            _, fol_p_std, fol_p_cnt = _masked_prefix_stats(safe_signal, avail_mask)
        else:
            u_in = u_src
            u_avail = u_obs
            fol_p_std = torch.ones((batch_size, channels, 1), device=device, dtype=signal.dtype)
            fol_p_cnt = torch.zeros((batch_size, channels, 1), device=device, dtype=torch.int64)

        phi_val = u_in  # [B, C, H + L]
        if "tanh" in self.modes:
            idx = self.modes.index("tanh")
            mapped = torch.tanh(gain * u_in)
            phi_val = torch.where((mode_ids == idx)[:, :, None], mapped, phi_val)
        if "softplus" in self.modes:
            idx = self.modes.index("softplus")
            mapped = F.softplus(gain * u_in) - math.log(2.0)
            phi_val = torch.where((mode_ids == idx)[:, :, None], mapped, phi_val)
        if "abs" in self.modes:
            idx = self.modes.index("abs")
            mapped = torch.abs(u_in)
            phi_val = torch.where((mode_ids == idx)[:, :, None], mapped, phi_val)
        if "clip" in self.modes:
            idx = self.modes.index("clip")
            mapped = u_in.clamp(-self.clip_abs, self.clip_abs)
            phi_val = torch.where((mode_ids == idx)[:, :, None], mapped, phi_val)
        if "piecewise_linear" in self.modes:
            idx = self.modes.index("piecewise_linear")
            knee = 0.8
            mapped = torch.where(
                u_in.abs() <= knee,
                u_in,
                torch.sign(u_in) * (knee + 0.35 * (u_in.abs() - knee)),
            )
            phi_val = torch.where((mode_ids == idx)[:, :, None], mapped, phi_val)
        if "quantize" in self.modes:
            idx = self.modes.index("quantize")
            step = (2.0 * self.clip_abs) / float(self.quant_levels - 1)
            clamped = u_in.clamp(-self.clip_abs, self.clip_abs)
            mapped = torch.round((clamped + self.clip_abs) / step) * step - self.clip_abs
            phi_val = torch.where((mode_ids == idx)[:, :, None], mapped, phi_val)

        if use_prefix_scale:
            _, phi_p_std, phi_p_cnt = _masked_prefix_stats(phi_val, u_avail)
            std_floor = 0.05
            # Bound rescaling strictly (matching CausalLaggedSCMNode) so flat/saturated prefixes never blow up.
            gain_ratio = torch.where(
                (fol_p_cnt >= 4)
                & (phi_p_cnt >= 4)
                & (fol_p_std > std_floor)
                & (phi_p_std > std_floor),
                (fol_p_std / phi_p_std.clamp(min=std_floor)).clamp(min=0.25, max=4.0),
                torch.ones_like(phi_p_std),
            )  # [B, C, 1]
            phi_norm = phi_val * gain_ratio  # [B, C, H + L]
        else:
            phi_norm = phi_val

        sqrt_rho = torch.sqrt(rho)[:, :, None]  # [B, C, 1]
        sqrt_rem = torch.sqrt((1.0 - rho).clamp(min=0.0))[:, :, None]  # [B, C, 1]
        blended = sqrt_rho * phi_norm + sqrt_rem * safe_signal  # [B, C, H + L]

        out = torch.where(is_follower[:, :, None], blended, signal)  # [B, C, H + L]
        out = torch.where(
            coupled_row[:, None, None] & ~valid_src[:, :, None],
            torch.zeros_like(out),
            out,
        )  # [B, C, H + L]

        # Shared-scale multivariate Student-t common tail shock (only on coupled rows).
        tail_on = torch.zeros((batch_size,), dtype=torch.bool, device=device)  # [B]
        if self.tail_shock_prob > 0.0:
            tail_on = coupled_row & (
                torch.rand((batch_size,), generator=rng, device=device) < self.tail_shock_prob
            )  # [B]
            df = sample_uniform_range(self.tail_df_range, (batch_size, 1, 1), rng=rng, device=device)
            gamma_draw = torch._standard_gamma(
                (0.5 * df).expand(batch_size, 1, total_len).contiguous(),
                generator=rng,
            ).clamp(min=1e-6)  # [B, 1, H + L]
            common_scale = torch.sqrt(df / (2.0 * gamma_draw)) * torch.sqrt((df - 2.0) / df)  # [B, 1, H + L]
            common_scale = common_scale.clamp(max=self.tail_scale_clip)
            shocked = out * common_scale
            shocked = torch.where(valid_src[:, :, None], shocked, torch.zeros_like(shocked))
            out = torch.where(tail_on[:, None, None], shocked, out)

        state.data[self.out_key] = out
        if contract is not None and self.contract_key is not None:
            src_target = torch.gather(contract.target_mask, dim=1, index=follower_sources)  # [B, C]
            out_target = torch.where(
                is_follower,
                contract.target_mask | src_target,
                contract.target_mask,
            )  # [B, C]
            src_kf = torch.gather(contract.known_future_mask, dim=1, index=follower_sources)  # [B, C]
            out_known = torch.where(
                is_follower,
                contract.known_future_mask & src_kf & ~out_target,
                contract.known_future_mask,
            )  # [B, C]
            src_cutoff = torch.gather(contract.future_cutoff, dim=1, index=follower_sources)  # [B, C]
            out_cutoff = torch.where(
                is_follower,
                torch.minimum(contract.future_cutoff, src_cutoff),
                contract.future_cutoff,
            )  # [B, C]
            out_obs = torch.where(
                is_follower[:, :, None],
                contract.obs_mask & u_obs,
                contract.obs_mask,
            )  # [B, C, H + L]
            out_obs = torch.where(
                coupled_row[:, None, None],
                out_obs & valid_src[:, :, None],
                contract.obs_mask,
            )  # [B, C, H + L]
            assert contract.is_categorical is not None
            out_is_binary = torch.where(
                is_follower,
                torch.zeros_like(contract.is_binary),
                contract.is_binary,
            )  # [B, C]
            out_is_categorical = torch.where(
                is_follower,
                torch.zeros_like(contract.is_categorical),
                contract.is_categorical,
            )  # [B, C]
            if self.tail_shock_prob > 0.0:
                out_is_binary = torch.where(
                    tail_on[:, None],
                    torch.zeros_like(out_is_binary),
                    out_is_binary,
                )
                out_is_categorical = torch.where(
                    tail_on[:, None],
                    torch.zeros_like(out_is_categorical),
                    out_is_categorical,
                )
            state.data[self.contract_key] = contract.replace(
                target_mask=out_target,
                known_future_mask=out_known,
                is_binary=out_is_binary,
                obs_mask=out_obs,
                future_cutoff=out_cutoff,
                is_categorical=out_is_categorical,
            )

        out_mode_ids = torch.where(is_follower, mode_ids, torch.full_like(mode_ids, -1))  # [B, C]
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"modes": list(self.modes), "mode_ids": out_mode_ids},
        )
        state.meta["functional_coupling"] = {
            "modes": list(self.modes),
            "mode_ids": out_mode_ids,
            "source_channels": is_source,
            "follower_sources": follower_sources,
            "is_follower": is_follower,
            "lags": lags,
            "rho": rho,
            "effectively_coupled": coupled_row,
            "tail_shock_on": tail_on,
        }
        if use_prefix_scale:
            _record_required_history_len(state.meta, self.history_len)
        utils_invalidate_oracle_meta(state.meta, reason=self.node_name)
        _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
        return state


class CausalKernelCouplingNode(ProcessNode):
    """Bit-exact causal long-lag, adstock, and shared-event-impulse coupling node.

    Avoids full-window FFT convolution on upstream signals so
    ``assert_causal_operator`` holds bit-identically in both ``float32`` and
    ``float64``:
    - ``"arbitrary_lag"``: 1-3 sparse causal integer taps via indexed ``gather``.
    - ``"adstock"``: exact delayed exponential carryover via
      ``blelloch_affine_scan`` (infinite support without truncation; a missing
      or non-finite delayed parent observation masks all subsequent timesteps
      of the child recurrence).
    - ``"shared_event_impulse"``: exogenous internally generated causal latent
      impulse train convolved with per-channel bounded causal FIR kernels via
      ``unfold`` + ``einsum`` (avoids cuDNN grouped-``conv1d`` 65,535 limit).
    """

    def __init__(
        self,
        *,
        history_len: int,
        modes: Sequence[str] = ("arbitrary_lag", "adstock", "shared_event_impulse"),
        max_lag: int = 256,
        scale_margin: int = 8,
        edge_prob: float = 0.55,
        self_weight: float = 0.65,
        adstock_lambda_range: tuple[float, float] = (0.3, 0.95),
        impulse_prob: float = 0.02,
        impulse_kernel_len: int = 33,
        validate_history_budget: bool = True,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "CausalKernelCouplingNode",
    ) -> None:
        super().__init__()
        allowed_modes = ("arbitrary_lag", "adstock", "shared_event_impulse")
        mode_tuple = tuple(modes)
        validate_unique_names(
            mode_tuple, allowed=allowed_modes, context="CausalKernelCouplingNode"
        )
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 0:
            raise ValueError(f"history_len must be a non-negative int, got {history_len!r}.")
        if isinstance(max_lag, bool) or not isinstance(max_lag, int) or max_lag < 1:
            raise ValueError(f"max_lag must be a positive int, got {max_lag!r}.")
        if isinstance(scale_margin, bool) or not isinstance(scale_margin, int) or scale_margin < 0:
            raise ValueError(f"scale_margin must be a non-negative int, got {scale_margin!r}.")
        if not (0.0 < float(edge_prob) <= 1.0):
            raise ValueError(f"edge_prob must lie in (0, 1], got {edge_prob}.")
        if not (0.0 <= float(self_weight) < 1.0):
            raise ValueError(f"self_weight must lie in [0, 1), got {self_weight}.")
        lam_lo, lam_hi = validate_range(
            adstock_lambda_range, name="adstock_lambda_range", positive=True
        )
        if lam_hi >= 1.0:
            raise ValueError(f"adstock_lambda_range high must be < 1.0, got {lam_hi}.")
        if not (0.0 < float(impulse_prob) <= 1.0):
            raise ValueError(f"impulse_prob must lie in (0, 1], got {impulse_prob}.")
        if isinstance(impulse_kernel_len, bool) or not isinstance(impulse_kernel_len, int) or impulse_kernel_len < 1:
            raise ValueError(
                f"impulse_kernel_len must be a positive int, got {impulse_kernel_len!r}."
            )
        needs_lag_budget = ("arbitrary_lag" in mode_tuple) or ("adstock" in mode_tuple)
        if validate_history_budget and needs_lag_budget and history_len < max_lag + scale_margin:
            raise ValueError(
                f"CausalKernelCouplingNode requires history_len ({history_len}) >= "
                f"max_lag + scale_margin ({max_lag + scale_margin}) for lag modes {mode_tuple}."
            )
        self.history_len = history_len
        self.modes = mode_tuple
        self.max_lag = max_lag
        self.scale_margin = scale_margin
        self.edge_prob = float(edge_prob)
        self.self_weight = float(self_weight)
        self.adstock_lambda_range = (lam_lo, lam_hi)
        self.impulse_prob = float(impulse_prob)
        self.impulse_kernel_len = impulse_kernel_len
        self.validate_history_budget = bool(validate_history_budget)
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply bit-exact causal long-lag, adstock, or shared-impulse coupling."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name=self.node_name,
        )
        batch_size, channels, total_len = signal.shape
        device = signal.device
        if channels == 1:
            state.data[self.out_key] = (
                signal if signal.is_floating_point() else signal.to(dtype=torch.float32)
            )
            if contract is not None and self.contract_key is not None:
                state.data[self.contract_key] = contract
            _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
            return state
        if total_len == 0:
            state.data[self.out_key] = signal
            if contract is not None and self.contract_key is not None:
                state.data[self.contract_key] = contract
            state.meta["kernel_coupling"] = {
                "modes": list(self.modes),
                "mode_ids": torch.zeros((batch_size,), dtype=torch.int64, device=device),
                "edge_mask": torch.zeros(
                    (batch_size, channels, channels), dtype=torch.bool, device=device
                ),
                "effectively_coupled": torch.zeros((batch_size,), dtype=torch.bool, device=device),
                "max_lag": self.max_lag,
            }
            _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
            return state

        valid_ch = (
            contract.channel_mask
            if contract is not None
            else torch.ones((batch_size, channels), dtype=torch.bool, device=device)
        )  # [B, C]
        obs_in = (
            contract.obs_mask
            if contract is not None
            else torch.ones((batch_size, channels, total_len), dtype=torch.bool, device=device)
        )  # [B, C, T]
        active_count = valid_ch.sum(dim=1)  # [B]
        coupled_row = active_count >= 2  # [B]
        finite_obs = obs_in & valid_ch[:, :, None] & torch.isfinite(signal)  # [B, C, T]
        orig_dtype = signal.dtype
        out_dtype = orig_dtype if orig_dtype.is_floating_point else torch.float32
        work_dtype = torch.float64 if out_dtype in (torch.float32, torch.float64) else torch.float32
        work_sig = signal.to(dtype=work_dtype)
        safe_signal = torch.where(
            finite_obs,
            work_sig,
            torch.zeros_like(work_sig),
        )  # [B, C, T]

        mode_ids = torch.randint(
            0, len(self.modes), (batch_size,), generator=rng, device=device, dtype=torch.int64
        )  # [B]

        # Random topological ordering so arbitrary_lag and adstock form strict DAGs.
        topo_scores = torch.rand((batch_size, channels), generator=rng, device=device)
        topo_perm = torch.argsort(
            torch.where(valid_ch, topo_scores, torch.full_like(topo_scores, -1.0)),
            dim=-1,
            descending=True,
        )  # [B, C]
        ch_arange = torch.arange(channels, device=device, dtype=torch.int64)[None, :].expand(
            batch_size, channels
        )
        rank = torch.empty((batch_size, channels), dtype=torch.int64, device=device)
        rank.scatter_(dim=1, index=topo_perm, src=ch_arange)
        has_parent_cand = valid_ch & (rank >= 1)  # [B, C]
        # Candidate parent mask strictly earlier in topological order.
        earlier = (rank[:, None, :] < rank[:, :, None]) & valid_ch[:, :, None] & valid_ch[:, None, :]  # [B, C, C]

        parent_beta = math.sqrt(1.0 - self.self_weight * self.self_weight)
        out = safe_signal.clone()
        out_obs = finite_obs.clone()
        modified_ch = torch.zeros((batch_size, channels), dtype=torch.bool, device=device)
        edge_mask = torch.zeros((batch_size, channels, channels), dtype=torch.bool, device=device)
        t_idx = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, T]
        pad_sig = F.pad(safe_signal, (self.max_lag, 0))  # [B, C, T + max_lag]
        pad_obs = F.pad(finite_obs, (self.max_lag, 0))  # [B, C, T + max_lag]

        def _pick_parent() -> torch.Tensor:
            scores = torch.where(
                earlier,
                torch.rand((batch_size, channels, channels), generator=rng, device=device),
                torch.full((batch_size, channels, channels), -1.0, device=device),
            )
            return scores.argmax(dim=2)  # [B, C]

        if "arbitrary_lag" in self.modes:
            idx_m = self.modes.index("arbitrary_lag")
            in_mode = coupled_row & (mode_ids == idx_m)  # [B]
            tap_sum = torch.zeros_like(safe_signal)
            tap_miss = torch.zeros((batch_size, channels, total_len), dtype=torch.bool, device=device)
            mode_edges = torch.zeros_like(edge_mask)
            max_taps = 3
            tap_active_cnt = torch.zeros((batch_size, channels), dtype=torch.float32, device=device)
            for tap_idx in range(max_taps):
                p_idx = _pick_parent()  # [B, C]
                t_on = (
                    in_mode[:, None]
                    & has_parent_cand
                    & (
                        torch.full((batch_size, channels), True, dtype=torch.bool, device=device)
                        if tap_idx == 0
                        else (torch.rand((batch_size, channels), generator=rng, device=device) < self.edge_prob)
                    )
                )  # [B, C]
                lags_t = torch.randint(
                    1, self.max_lag + 1, (batch_size, channels), generator=rng, device=device, dtype=torch.int64
                )  # [B, C]
                w_sign = torch.where(
                    torch.rand((batch_size, channels), generator=rng, device=device) < 0.5,
                    -torch.ones((1,), device=device),
                    torch.ones((1,), device=device),
                )
                w_mag = sample_uniform_range((0.4, 1.0), (batch_size, channels), rng=rng, device=device)
                w_t = torch.where(t_on, w_sign * w_mag, torch.zeros_like(w_mag))  # [B, C]

                # Gather source signal & obs at exact causal offset t - lag (bit-exact!).
                p_exp = p_idx[:, :, None].expand(batch_size, channels, total_len + self.max_lag)
                src_pad = torch.gather(pad_sig, dim=1, index=p_exp)  # [B, C, T + max_lag]
                src_obs_pad = torch.gather(pad_obs, dim=1, index=p_exp)  # [B, C, T + max_lag]
                g_idx = self.max_lag + t_idx - lags_t[:, :, None]  # [B, C, T]
                lagged_x = torch.gather(src_pad, dim=-1, index=g_idx)  # [B, C, T]
                lagged_obs = torch.gather(src_obs_pad, dim=-1, index=g_idx)  # [B, C, T]
                tap_sum = tap_sum + w_t[:, :, None].to(dtype=work_dtype) * lagged_x
                tap_active_cnt = tap_active_cnt + t_on.to(dtype=torch.float32)
                in_range = t_idx >= lags_t[:, :, None]
                tap_miss = tap_miss | (t_on[:, :, None] & in_range & ~lagged_obs)
                e_oh = F.one_hot(p_idx, num_classes=channels).to(dtype=torch.bool)
                mode_edges = mode_edges | (e_oh & t_on[:, :, None])

            norm_taps = tap_sum / tap_active_cnt.sqrt().clamp(min=1.0)[:, :, None]
            cand_out = self.self_weight * safe_signal + parent_beta * norm_taps
            upd_ch = in_mode[:, None] & (tap_active_cnt > 0)
            upd_row = upd_ch[:, :, None]
            out = torch.where(upd_row, cand_out, out)
            out_obs = torch.where(upd_row, out_obs & ~tap_miss, out_obs)
            modified_ch = modified_ch | upd_ch
            edge_mask = torch.where(in_mode[:, None, None], mode_edges, edge_mask)

        if "adstock" in self.modes:
            idx_m = self.modes.index("adstock")
            in_mode = coupled_row & (mode_ids == idx_m)  # [B]
            p_idx = _pick_parent()  # [B, C]
            d_lag = torch.randint(
                1, self.max_lag + 1, (batch_size, channels), generator=rng, device=device, dtype=torch.int64
            )  # [B, C]
            lam = sample_uniform_range(
                self.adstock_lambda_range, (batch_size, channels), rng=rng, device=device
            )  # [B, C]
            p_exp = p_idx[:, :, None].expand(batch_size, channels, total_len + self.max_lag)
            src_pad = torch.gather(pad_sig, dim=1, index=p_exp)
            src_obs_pad = torch.gather(pad_obs, dim=1, index=p_exp)
            g_idx = self.max_lag + t_idx - d_lag[:, :, None]
            delayed_x = torch.gather(src_pad, dim=-1, index=g_idx)  # [B, C, T]
            delayed_obs = torch.gather(src_obs_pad, dim=-1, index=g_idx)  # [B, C, T]
            a_coeff = lam[:, :, None].expand(batch_size, channels, total_len)
            b_force = (1.0 - lam[:, :, None]).to(dtype=work_dtype) * delayed_x
            # Bit-exact causal delayed exponential carryover via parallel affine scan.
            adstock_resp = blelloch_affine_scan(a_coeff.to(dtype=work_dtype), b_force)  # [B, C, T]
            # Scale analytically for stationary unit-var white input: std = sqrt((1 - lam) / (1 + lam))
            # (capped at 4.0, which limits exact normalization at very large lam; positively
            # autocorrelated inputs yield larger variance while negatively autocorrelated ones can be smaller).
            ad_gain = torch.sqrt((1.0 + lam) / (1.0 - lam).clamp(min=1e-4))[:, :, None].clamp(max=4.0).to(dtype=work_dtype)
            cand_out = self.self_weight * safe_signal + parent_beta * (adstock_resp * ad_gain)
            upd_ch = in_mode[:, None] & has_parent_cand
            upd = upd_ch[:, :, None]
            out = torch.where(upd, cand_out, out)
            # Propagate missingness across the full infinite-support adstock recurrence.
            in_range = t_idx >= d_lag[:, :, None]
            miss_any_past = torch.cummax((in_range & ~delayed_obs).to(dtype=torch.int8), dim=-1).values > 0
            out_obs = torch.where(upd, out_obs & ~miss_any_past, out_obs)
            modified_ch = modified_ch | upd_ch
            e_oh = F.one_hot(p_idx, num_classes=channels).to(dtype=torch.bool)
            edge_mask = torch.where(
                in_mode[:, None, None], e_oh & has_parent_cand[:, :, None], edge_mask
            )

        if "shared_event_impulse" in self.modes:
            idx_m = self.modes.index("shared_event_impulse")
            in_mode = coupled_row & (mode_ids == idx_m)  # [B]
            imp_on = (
                torch.rand((batch_size, total_len), generator=rng, device=device) < self.impulse_prob
            )
            imp_sign = torch.where(
                torch.rand((batch_size, total_len), generator=rng, device=device) < 0.5,
                -torch.ones((1,), device=device),
                torch.ones((1,), device=device),
            )
            imp_amp = sample_uniform_range((0.8, 2.5), (batch_size, total_len), rng=rng, device=device)
            z_imp = torch.where(imp_on, imp_sign * imp_amp, torch.zeros_like(imp_amp))  # [B, T]
            k_len = self.impulse_kernel_len
            raw_fir = torch.randn((batch_size, channels, k_len), generator=rng, device=device)
            fir = raw_fir / raw_fir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            # Flip kernel for true causal FIR convolution: y[t] = sum_{j=0..K-1} fir[j] * z[t - j].
            fir_rev = fir.flip(dims=(-1,))  # [B, C, K]
            z_win = F.pad(z_imp, (k_len - 1, 0)).unfold(-1, k_len, 1)  # [B, T, K]
            imp_resp = torch.einsum("btk,bck->bct", z_win, fir_rev).to(dtype=work_dtype)  # [B, C, T]
            cand_out = self.self_weight * safe_signal + parent_beta * imp_resp
            upd_ch = in_mode[:, None] & valid_ch
            upd = upd_ch[:, :, None]
            out = torch.where(upd, cand_out, out)
            modified_ch = modified_ch | upd_ch

        out_finite = torch.isfinite(out)
        fmax = float(torch.finfo(out_dtype).max)
        in_range_fin = out_finite & (out.abs() <= fmax)
        out_obs = out_obs & in_range_fin
        out_safe = torch.where(in_range_fin, out, torch.zeros_like(out)).to(dtype=out_dtype)
        sig_out = signal if orig_dtype == out_dtype else signal.to(dtype=out_dtype)
        out = torch.where(coupled_row[:, None, None], out_safe, sig_out)
        state.data[self.out_key] = out
        if contract is not None and self.contract_key is not None:
            # arbitrary_lag and adstock read input safe_signal directly (strictly 1-hop).
            reach = (
                torch.eye(channels, device=device, dtype=torch.bool)[None, :, :].expand(
                    batch_size, -1, -1
                )
                | edge_mask
            )
            out_target = (reach & contract.target_mask[:, None, :]).any(dim=2)
            all_known = (~reach | contract.known_future_mask[:, None, :]).all(dim=2)
            out_known = valid_ch & ~out_target & all_known
            per_src_cutoff = torch.where(
                reach,
                contract.future_cutoff[:, None, :],
                torch.full((batch_size, channels, channels), total_len, device=device, dtype=torch.int64),
            )
            out_cutoff = torch.where(
                valid_ch,
                per_src_cutoff.amin(dim=2),
                torch.zeros((batch_size, channels), device=device, dtype=torch.int64),
            )
            assert contract.is_categorical is not None
            state.data[self.contract_key] = contract.replace(
                target_mask=torch.where(coupled_row[:, None], out_target, contract.target_mask),
                known_future_mask=torch.where(
                    coupled_row[:, None], out_known, contract.known_future_mask
                ),
                is_binary=contract.is_binary & ~modified_ch,
                obs_mask=torch.where(
                    coupled_row[:, None, None],
                    out_obs & valid_ch[:, :, None],
                    contract.obs_mask,
                ),
                future_cutoff=torch.where(
                    coupled_row[:, None], out_cutoff, contract.future_cutoff
                ),
                is_categorical=contract.is_categorical & ~modified_ch,
            )

        state.meta["kernel_coupling"] = {
            "modes": list(self.modes),
            "mode_ids": mode_ids,
            "edge_mask": edge_mask,
            "effectively_coupled": coupled_row,
            "max_lag": self.max_lag,
        }
        utils_invalidate_oracle_meta(state.meta, reason=self.node_name)
        _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
        return state


class CausalLaggedSCMNode(ProcessNode):
    """2-3 hop strictly causal lagged structural causal model on ``[B, C, H + L]``.

    Uses integer ``gather``/shift lags (zero circular FFT delays), linear +
    nonlinear (``tanh``, ``relu``, ``sin``) + multiplicative gating whose
    threshold is computed strictly on the pre-window prefix ``[:history_len]``,
    and prefix-``H`` variance stabilization so variance does not monotonically
    reveal DAG depth.

    Causality guarantee:
        For all ``origin >= history_len`` (every visible post-crop timestamp),
        perturbing ``x[..., origin:]`` leaves ``out[..., :origin]`` bit-exact.
    """

    def __init__(
        self,
        *,
        history_len: int,
        num_hops: int = 2,
        min_lag: int = 1,
        max_lag: int = 16,
        edge_prob: float = 0.55,
        self_weight: float = 0.65,
        mechanisms: Sequence[str] = SUPPORTED_SCM_MECHANISMS,
        gate_gain: float = 2.0,
        num_latent_roots: int = 0,
        per_edge_activations: bool = False,
        distinct_gating_parent: bool = False,
        compute_provenance_digest: bool = True,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "CausalLaggedSCMNode",
    ) -> None:
        super().__init__()
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 1:
            raise ValueError(f"history_len must be a positive int, got {history_len!r}.")
        if num_hops < 1 or num_hops > 4:
            raise ValueError(f"num_hops must lie in [1, 4], got {num_hops}.")
        if min_lag < 1 or max_lag < min_lag:
            raise ValueError(f"Require 1 <= min_lag <= max_lag, got ({min_lag}, {max_lag}).")
        if not (0.0 < edge_prob <= 1.0):
            raise ValueError(f"edge_prob must lie in (0, 1], got {edge_prob}.")
        if not (0.0 <= self_weight < 1.0):
            raise ValueError(f"self_weight must lie in [0, 1), got {self_weight}.")
        if isinstance(num_latent_roots, bool) or not isinstance(num_latent_roots, int) or num_latent_roots < 0:
            raise ValueError(
                f"num_latent_roots must be a non-negative int, got {num_latent_roots!r}."
            )
        if not isinstance(per_edge_activations, bool):
            raise TypeError(
                f"per_edge_activations must be a bool, got {type(per_edge_activations).__name__}."
            )
        if not isinstance(distinct_gating_parent, bool):
            raise TypeError(
                f"distinct_gating_parent must be a bool, got {type(distinct_gating_parent).__name__}."
            )
        if not isinstance(compute_provenance_digest, bool):
            raise TypeError(
                "compute_provenance_digest must be a bool, "
                f"got {type(compute_provenance_digest).__name__}."
            )
        mech_tuple = tuple(mechanisms)
        validate_unique_names(
            mech_tuple, allowed=SUPPORTED_SCM_MECHANISMS, context="CausalLaggedSCMNode"
        )
        if history_len < num_hops * max_lag:
            raise ValueError(
                f"CausalLaggedSCMNode requires history_len ({history_len}) >= "
                f"num_hops * max_lag ({num_hops * max_lag}) so visible timestamps have mature history."
            )
        if num_latent_roots > 0 and history_len < (num_hops + 1) * max_lag:
            raise ValueError(
                f"CausalLaggedSCMNode with num_latent_roots={num_latent_roots} requires "
                f"history_len ({history_len}) >= (num_hops + 1) * max_lag "
                f"({(num_hops + 1) * max_lag}) so latent roots have mature history."
            )
        self.history_len = history_len
        self.num_hops = num_hops
        self.min_lag = min_lag
        self.max_lag = max_lag
        self.edge_prob = float(edge_prob)
        self.self_weight = float(self_weight)
        self.mechanisms = mech_tuple
        self.gate_gain = float(gate_gain)
        self.num_latent_roots = num_latent_roots
        self.per_edge_activations = per_edge_activations
        self.distinct_gating_parent = distinct_gating_parent
        self.compute_provenance_digest = compute_provenance_digest
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Propagate 2-3 hop lagged DAG equations in topological depth order."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name=self.node_name,
        )
        batch_size, channels, total_len = signal.shape
        device = signal.device
        if channels == 1:
            state.data[self.out_key] = (
                signal if signal.is_floating_point() else signal.to(dtype=torch.float32)
            )
            if contract is not None and self.contract_key is not None:
                state.data[self.contract_key] = contract
            _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
            return state
        if total_len <= self.history_len:
            raise ValueError(
                f"{self.node_name} signal length {total_len} must exceed history_len={self.history_len}."
            )

        valid_ch = (
            contract.channel_mask
            if contract is not None
            else torch.ones((batch_size, channels), dtype=torch.bool, device=device)
        )  # [B, C]
        obs_in = (
            contract.obs_mask
            if contract is not None
            else torch.ones((batch_size, channels, total_len), dtype=torch.bool, device=device)
        )  # [B, C, H + L]
        finite_obs = obs_in & valid_ch[:, :, None] & torch.isfinite(signal)  # [B, C, H + L]

        # Random per-sample topological order strictly over active channels (0..V_b-1).
        active_count = valid_ch.sum(dim=1)  # [B]
        coupled_row = active_count >= 2  # [B]
        topo_scores = torch.rand((batch_size, channels), generator=rng, device=device)  # [B, C]
        masked_topo = torch.where(valid_ch, topo_scores, torch.full_like(topo_scores, -1.0))  # [B, C]
        topo_perm = torch.argsort(masked_topo, dim=-1, descending=True)  # [B, C]
        ch_arange = torch.arange(channels, device=device, dtype=torch.int64)[None, :].expand(
            batch_size, channels
        )  # [B, C]
        active_rank = torch.empty((batch_size, channels), dtype=torch.int64, device=device)  # [B, C]
        active_rank.scatter_(dim=1, index=topo_perm, src=ch_arange)
        num_layers = min(self.num_hops + 1, channels)
        row_num_layers = torch.clamp(active_count, min=1, max=self.num_hops + 1)  # [B]
        depths = (active_rank * row_num_layers[:, None]) // active_count.clamp(min=1)[:, None]  # [B, C]
        depths = torch.where(valid_ch, depths, torch.full_like(depths, -1))

        # Allowed edges strictly go from smaller depth to larger depth and between valid channels.
        allowed = (
            (depths[:, None, :] < depths[:, :, None])
            & valid_ch[:, :, None]
            & valid_ch[:, None, :]
        )  # [B, C_child, C_parent]
        edge_mask = allowed & (
            torch.rand((batch_size, channels, channels), generator=rng, device=device)
            < self.edge_prob
        )  # [B, C, C]
        # Guarantee at least 1 directed active edge whenever V_b >= 2 (fixes empty DAG at small V).
        needs_edge = coupled_row & ~edge_mask.any(dim=(1, 2))  # [B]
        flat_allowed = allowed.reshape(batch_size, channels * channels)
        flat_scores = torch.where(
            flat_allowed,
            torch.rand((batch_size, channels * channels), generator=rng, device=device),
            torch.full((batch_size, channels * channels), -1.0, device=device),
        )
        forced_flat = flat_scores.argmax(dim=1)  # [B]
        forced_mask = torch.zeros_like(flat_allowed).scatter_(
            dim=1,
            index=forced_flat[:, None],
            src=needs_edge[:, None],
        ).reshape(batch_size, channels, channels)
        edge_mask = edge_mask | (forced_mask & allowed)
        raw_weight_draw = torch.randn(
            (batch_size, channels, channels), generator=rng, device=device
        )
        raw_weight_draw = torch.where(
            raw_weight_draw == 0.0,
            torch.full_like(raw_weight_draw, 1e-6),
            raw_weight_draw,
        )
        raw_weights = raw_weight_draw * edge_mask.to(dtype=torch.float32)  # [B, C, C]
        w_norm = raw_weights.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, C, 1]
        has_parent = edge_mask.any(dim=-1, keepdim=True)  # [B, C, 1]
        weights = torch.where(has_parent, raw_weights / w_norm, torch.zeros_like(raw_weights))  # [B, C, C]

        lags = torch.randint(
            self.min_lag,
            self.max_lag + 1,
            (batch_size, channels, channels),
            generator=rng,
            device=device,
            dtype=torch.int64,
        ) * edge_mask.to(dtype=torch.int64)  # [B, C, C]

        mech_ids = torch.randint(
            0, len(self.mechanisms), (batch_size, channels), generator=rng, device=device, dtype=torch.int64
        )  # [B, C]

        edge_act_ids: torch.Tensor | None = None
        if self.per_edge_activations:
            edge_act_ids = torch.randint(
                0,
                len(EXTENDED_SCM_ACTIVATIONS),
                (batch_size, channels, channels),
                generator=rng,
                device=device,
                dtype=torch.int64,
            )  # [B, C, C]

        gate_edge_mask: torch.Tensor | None = None
        gate_lags: torch.Tensor | None = None
        if self.distinct_gating_parent and "gate" in self.mechanisms:
            # Prefer a distinct valid lower-depth parent not already in edge_mask.
            alt_allowed = allowed & ~edge_mask
            alt_scores = torch.where(
                alt_allowed,
                torch.rand((batch_size, channels, channels), generator=rng, device=device),
                torch.full((batch_size, channels, channels), -1.0, device=device),
            )
            fallback_scores = torch.where(
                allowed,
                torch.rand((batch_size, channels, channels), generator=rng, device=device),
                torch.full((batch_size, channels, channels), -1.0, device=device),
            )
            has_alt = alt_allowed.any(dim=2)  # [B, C]
            gate_parent = torch.where(
                has_alt, alt_scores.argmax(dim=2), fallback_scores.argmax(dim=2)
            )  # [B, C]
            gate_oh = F.one_hot(gate_parent, num_classes=channels).to(dtype=torch.bool)
            gate_edge_mask = gate_oh & allowed  # [B, C, C]
            gate_lags = (
                torch.randint(
                    self.min_lag,
                    self.max_lag + 1,
                    (batch_size, channels, channels),
                    generator=rng,
                    device=device,
                    dtype=torch.int64,
                )
                * gate_edge_mask.to(dtype=torch.int64)
            )  # [B, C, C]

        latent_signals: torch.Tensor | None = None
        latent_weights: torch.Tensor | None = None
        latent_lags: torch.Tensor | None = None
        latent_edge_mask: torch.Tensor | None = None
        if self.num_latent_roots > 0:
            u_cnt = self.num_latent_roots
            phi_u = sample_uniform_range((0.5, 0.92), (batch_size, u_cnt), rng=rng, device=device)
            std_u = torch.sqrt((1.0 - phi_u * phi_u).clamp(min=1e-4))
            eps_u = torch.randn((batch_size, u_cnt, total_len), generator=rng, device=device)
            latent_signals = blelloch_affine_scan(
                phi_u[:, :, None].expand(batch_size, u_cnt, total_len),
                std_u[:, :, None] * eps_u,
            )  # [B, U, T]
            # Guarantee >= 2 distinct observed children per latent root whenever V_b >= 2.
            has_two_deep = ((depths >= 1) & valid_ch).sum(dim=1) >= 2  # [B]
            child_elig = torch.where(
                has_two_deep[:, None], (depths >= 1) & valid_ch, valid_ch
            )  # [B, C]
            child_scores = torch.where(
                child_elig[:, :, None].expand(batch_size, channels, u_cnt),
                torch.rand((batch_size, channels, u_cnt), generator=rng, device=device),
                torch.full((batch_size, channels, u_cnt), -2.0, device=device),
            )  # [B, C, U]
            topk_children = child_scores.topk(k=min(2, channels), dim=1).indices  # [B, k, U]
            forced_u = torch.zeros((batch_size, channels, u_cnt), dtype=torch.bool, device=device)
            forced_u.scatter_(dim=1, index=topk_children, src=torch.ones_like(topk_children, dtype=torch.bool))
            latent_edge_mask = (
                forced_u
                & child_elig[:, :, None]
                & coupled_row[:, None, None]
            )  # [B, C, U]
            raw_uw_draw = torch.randn((batch_size, channels, u_cnt), generator=rng, device=device)
            raw_uw_draw = torch.where(
                raw_uw_draw == 0.0,
                torch.full_like(raw_uw_draw, 1e-6),
                raw_uw_draw,
            )
            raw_uw = raw_uw_draw * latent_edge_mask.to(torch.float32)
            uw_norm = raw_uw.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            latent_weights = torch.where(
                latent_edge_mask.any(dim=-1, keepdim=True),
                0.5 * raw_uw / uw_norm,
                torch.zeros_like(raw_uw),
            )  # [B, C, U]
            latent_lags = (
                torch.randint(
                    self.min_lag,
                    self.max_lag + 1,
                    (batch_size, channels, u_cnt),
                    generator=rng,
                    device=device,
                    dtype=torch.int64,
                )
                * latent_edge_mask.to(dtype=torch.int64)
            )  # [B, C, U]

        # Prefix-H std target keeps channel scale balanced across DAG depths using only available prefix values.
        avail_in = _contract_available_mask(
            contract,
            batch_size=batch_size,
            channels=channels,
            total_len=total_len,
            device=device,
        )  # [B, C, H + L]
        orig_dtype = signal.dtype
        out_dtype = orig_dtype if orig_dtype.is_floating_point else torch.float32
        work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        work_sig = signal.to(dtype=work_dtype)
        safe_signal = torch.where(finite_obs, work_sig, torch.zeros_like(work_sig))
        p_in = safe_signal[:, :, : self.history_len]  # [B, C, H]
        p_in_mask = avail_in[:, :, : self.history_len] & finite_obs[:, :, : self.history_len]  # [B, C, H]
        p_in_cnt = p_in_mask.sum(dim=-1, keepdim=True)  # [B, C, 1]
        safe_in_cnt = p_in_cnt.clamp(min=1).to(dtype=work_dtype)
        p_in_mean = torch.where(p_in_mask, p_in, torch.zeros_like(p_in)).sum(dim=-1, keepdim=True) / safe_in_cnt
        p_in_diff = torch.where(p_in_mask, p_in - p_in_mean, torch.zeros_like(p_in))
        in_std_fast = (p_in_diff.square().sum(dim=-1, keepdim=True) / safe_in_cnt).sqrt()  # [B, C, 1]
        p_in_f64 = p_in.to(dtype=torch.float64)
        safe_in_cnt_f64 = p_in_cnt.clamp(min=1).to(dtype=torch.float64)
        p_in_abs_sc = torch.where(p_in_mask, p_in_f64.abs(), torch.zeros_like(p_in_f64)).amax(dim=-1, keepdim=True).clamp(min=1.0)
        p_in_sc_vals = p_in_f64 / p_in_abs_sc
        p_in_mean_sc = torch.where(p_in_mask, p_in_sc_vals, torch.zeros_like(p_in_sc_vals)).sum(dim=-1, keepdim=True) / safe_in_cnt_f64
        p_in_diff_sc = torch.where(p_in_mask, p_in_sc_vals - p_in_mean_sc, torch.zeros_like(p_in_sc_vals))
        in_std_stable = (
            (p_in_diff_sc.square().sum(dim=-1, keepdim=True) / safe_in_cnt_f64).sqrt() * p_in_abs_sc
        ).to(dtype=work_dtype)
        in_std = torch.where(p_in_diff.abs().amax(dim=-1, keepdim=True) < 1e15, in_std_fast, in_std_stable)  # [B, C, 1]

        # Compute latent root contributions separately so depth>=1 child updates preserve them.
        latent_drive = torch.zeros_like(safe_signal)  # [B, C, H + L]
        if latent_signals is not None and latent_weights is not None and latent_lags is not None:
            pad_u = F.pad(latent_signals.to(dtype=work_dtype), (self.max_lag, 0))  # [B, U, T + max_lag]
            lw_typed = latent_weights.to(dtype=work_dtype)
            for lag in range(self.min_lag, self.max_lag + 1):
                ul_mask = (latent_lags == lag) & (latent_weights != 0.0)  # [B, C, U]
                uw_lag = torch.where(ul_mask, lw_typed, torch.zeros_like(lw_typed))
                u_slice = pad_u[:, :, self.max_lag - lag : self.max_lag - lag + total_len]  # [B, U, T]
                latent_drive = latent_drive + torch.bmm(uw_lag, u_slice)
        out = safe_signal + latent_drive  # [B, C, H + L]
        out_obs = finite_obs.clone()  # [B, C, H + L]
        out_fit_valid = (avail_in & finite_obs).clone()  # [B, C, H + L]
        parent_beta = math.sqrt(1.0 - self.self_weight * self.self_weight)
        has_gate = "gate" in self.mechanisms
        track_obs = contract is not None
        mature_start = min(self.num_hops * self.max_lag, max(0, self.history_len - 1))
        if self.history_len - mature_start < 4:
            mature_start = 0

        for depth in range(1, num_layers):
            in_depth = (depths == depth) & valid_ch  # [B, C]
            # Isolate non-finite intermediates before lag bmm so zero-weight edges never propagate NaN/Inf.
            out_finite = torch.isfinite(out)
            out_obs = out_obs & out_finite
            out_for_pad = torch.where(out_finite, out, torch.zeros_like(out))
            padded_out = F.pad(out_for_pad, (self.max_lag, 0))  # [B, C, H + L + max_lag]
            padded_miss = (
                F.pad((~out_obs).to(dtype=work_dtype), (self.max_lag, 0))
                if track_obs
                else None
            )  # [B, C, H + L + max_lag]
            padded_unavail_p = (
                F.pad((~out_fit_valid[:, :, : self.history_len]).to(dtype=work_dtype), (self.max_lag, 0))
                if track_obs
                else None
            )  # [B, C, H + max_lag]
            edge_unavail_p = (
                torch.zeros((batch_size, channels, self.history_len), device=device, dtype=torch.bool)
                if track_obs
                else None
            )
            weighted_sum = torch.zeros((batch_size, channels, total_len), device=device, dtype=work_dtype)  # [B, C, H + L]
            gate_drive = (
                torch.zeros((batch_size, channels, total_len), device=device, dtype=work_dtype)
                if has_gate
                else weighted_sum
            )  # [B, C, H + L]
            edge_missing = (
                torch.zeros((batch_size, channels, total_len), device=device, dtype=torch.bool)
                if track_obs
                else None
            )  # [B, C, H + L]
            gate_idx = self.mechanisms.index("gate") if has_gate else -1
            is_gate_child = (mech_ids == gate_idx) if has_gate else None

            # Lag-bucketed batched GEMM over zero-copy slices eliminates per-parent gather traffic.
            w_typed = weights.to(dtype=out.dtype)
            src_valid_pad = (
                F.pad(out_fit_valid[:, :, : self.history_len], (self.max_lag, 0), value=False)
                if (self.per_edge_activations and edge_act_ids is not None)
                else None
            )
            for lag in range(self.min_lag, self.max_lag + 1):
                lag_mask = edge_mask & (lags == lag)  # [B, C, C]
                w_lag = torch.where(lag_mask, w_typed, torch.zeros_like(w_typed))  # [B, C, C]
                out_slice = padded_out[:, :, self.max_lag - lag : self.max_lag - lag + total_len]  # [B, C, H + L]
                if self.per_edge_activations and edge_act_ids is not None:
                    # Evaluate 6 activations on [B, C, T] slices and reduce via 6 masked bmm calls (O(BCT) memory).
                    # Fit quadratic mean/std strictly on lag-aligned valid/finite parent prefix (excluding padding).
                    assert src_valid_pad is not None
                    p_sl = out_slice[:, :, : self.history_len]
                    q_mask = (
                        src_valid_pad[:, :, self.max_lag - lag : self.max_lag - lag + self.history_len]
                        & torch.isfinite(p_sl)
                    )
                    q_cnt = q_mask.sum(dim=-1, keepdim=True)
                    q_safe_cnt = q_cnt.clamp(min=1).to(dtype=work_dtype)
                    p_mu = torch.where(q_mask, p_sl, torch.zeros_like(p_sl)).sum(dim=-1, keepdim=True) / q_safe_cnt
                    p_diff = torch.where(q_mask, p_sl - p_mu, torch.zeros_like(p_sl))
                    p_sd_fast = (p_diff.square().sum(dim=-1, keepdim=True) / q_safe_cnt).sqrt().clamp(min=1e-3)
                    p_sl_f64 = p_sl.to(dtype=torch.float64)
                    q_cnt_f64 = q_cnt.clamp(min=1).to(dtype=torch.float64)
                    q_abs_sc = torch.where(q_mask, p_sl_f64.abs(), torch.zeros_like(p_sl_f64)).amax(dim=-1, keepdim=True).clamp(min=1.0)
                    p_sl_sc = p_sl_f64 / q_abs_sc
                    q_mu_sc = torch.where(q_mask, p_sl_sc, torch.zeros_like(p_sl_sc)).sum(dim=-1, keepdim=True) / q_cnt_f64
                    q_diff_sc = torch.where(q_mask, p_sl_sc - q_mu_sc, torch.zeros_like(p_sl_sc))
                    q_sd_f64 = (
                        (q_diff_sc.square().sum(dim=-1, keepdim=True) / q_cnt_f64).sqrt() * q_abs_sc
                    ).clamp(min=1e-3)
                    use_fast_q = torch.where(q_mask, p_sl.abs(), torch.zeros_like(p_sl)).amax(dim=-1, keepdim=True) < 1e15
                    quad_src_fast = ((out_slice - p_mu) / p_sd_fast).clamp(-3.0, 3.0)
                    q_sd_sc = (q_sd_f64 / q_abs_sc).clamp(min=1e-3 / 1e308)
                    quad_src_stable = (
                        ((out_slice.to(dtype=torch.float64) / q_abs_sc) - q_mu_sc) / q_sd_sc
                    ).clamp(-3.0, 3.0).to(dtype=work_dtype)
                    quad_src = torch.where(use_fast_q, quad_src_fast, quad_src_stable)
                    act_slices = (
                        out_slice,
                        torch.tanh(out_slice),
                        F.relu(out_slice),
                        torch.sin(out_slice),
                        F.softplus(out_slice.clamp(-20.0, 20.0)),
                        quad_src * quad_src,
                    )
                    for act_id, act_sl in enumerate(act_slices):
                        w_act = torch.where(
                            lag_mask & (edge_act_ids == act_id),
                            w_typed,
                            torch.zeros_like(w_typed),
                        )
                        weighted_sum = weighted_sum + torch.bmm(w_act, act_sl)
                elif has_gate and gate_edge_mask is None:
                    g_lag = lag_mask.to(dtype=out.dtype)  # [B, C, C]
                    fused = torch.bmm(torch.cat([w_lag, g_lag], dim=1), out_slice)  # [B, 2C, H + L]
                    weighted_sum = weighted_sum + fused[:, :channels, :]
                    gate_drive = gate_drive + fused[:, channels:, :]
                else:
                    weighted_sum = weighted_sum + torch.bmm(w_lag, out_slice)

                if has_gate and gate_edge_mask is not None and gate_lags is not None:
                    g_lag_bool = gate_edge_mask & (gate_lags == lag)  # [B, C, C]
                    gate_drive = gate_drive + torch.bmm(g_lag_bool.to(dtype=out.dtype), out_slice)
                elif has_gate and self.per_edge_activations:
                    gate_drive = gate_drive + torch.bmm(lag_mask.to(dtype=out.dtype), out_slice)

                if track_obs and padded_miss is not None and edge_missing is not None:
                    obs_edges = lag_mask
                    if (
                        has_gate
                        and gate_edge_mask is not None
                        and gate_lags is not None
                        and is_gate_child is not None
                    ):
                        obs_edges = obs_edges | (
                            gate_edge_mask & (gate_lags == lag) & is_gate_child[:, :, None]
                        )
                    g_lag_obs = obs_edges.to(dtype=out.dtype)
                    miss_slice = padded_miss[:, :, self.max_lag - lag : self.max_lag - lag + total_len]
                    edge_missing = edge_missing | (torch.bmm(g_lag_obs, miss_slice) > 0.0)
                    if padded_unavail_p is not None and edge_unavail_p is not None:
                        ua_slice = padded_unavail_p[:, :, self.max_lag - lag : self.max_lag - lag + self.history_len]
                        edge_unavail_p = edge_unavail_p | (torch.bmm(g_lag_obs, ua_slice) > 0.0)

            contrib_obs = ~edge_missing if edge_missing is not None else out_obs  # [B, C, H + L]
            contrib_fit_p = (
                ~edge_unavail_p if edge_unavail_p is not None else out_fit_valid[:, :, : self.history_len]
            )

            transformed = weighted_sum  # [B, C, H + L]
            if "tanh" in self.mechanisms:
                idx = self.mechanisms.index("tanh")
                transformed = torch.where(
                    (mech_ids == idx)[:, :, None], torch.tanh(weighted_sum), transformed
                )
            if "relu" in self.mechanisms:
                idx = self.mechanisms.index("relu")
                transformed = torch.where(
                    (mech_ids == idx)[:, :, None], F.relu(weighted_sum), transformed
                )
            if "sin" in self.mechanisms:
                idx = self.mechanisms.index("sin")
                transformed = torch.where(
                    (mech_ids == idx)[:, :, None], torch.sin(weighted_sum), transformed
                )
            if has_gate:
                idx = self.mechanisms.index("gate")
                # Threshold strictly computed from available mature prefix H (zero future leakage!).
                g_prefix = gate_drive[:, :, mature_start : self.history_len]  # [B, C, Hm]
                g_pmask = (
                    out_fit_valid[:, :, mature_start : self.history_len]
                    & contrib_obs[:, :, mature_start : self.history_len]
                    & contrib_fit_p[:, :, mature_start : self.history_len]
                    & torch.isfinite(g_prefix)
                )
                g_clean = torch.where(g_pmask, g_prefix, torch.full_like(g_prefix, float("nan")))
                g_med = torch.nanmedian(g_clean, dim=-1, keepdim=True).values  # [B, C, 1]
                gate_thresh = torch.where(torch.isfinite(g_med), g_med, torch.zeros_like(g_med))
                gate_prob = torch.sigmoid(self.gate_gain * (gate_drive - gate_thresh))  # [B, C, H + L]
                gated = weighted_sum * gate_prob  # [B, C, H + L]
                transformed = torch.where((mech_ids == idx)[:, :, None], gated, transformed)

            raw_child = self.self_weight * safe_signal + parent_beta * transformed + latent_drive  # [B, C, H + L]
            # Stabilize variance strictly using available mature prefix H stats, clamped to prevent
            # amplification of constant-prefix channels (e.g. step/plateau roots).
            c_prefix = raw_child[:, :, mature_start : self.history_len]  # [B, C, Hm]
            c_pmask = (
                out_fit_valid[:, :, mature_start : self.history_len]
                & contrib_obs[:, :, mature_start : self.history_len]
                & contrib_fit_p[:, :, mature_start : self.history_len]
                & torch.isfinite(c_prefix)
            )
            c_cnt = c_pmask.sum(dim=-1, keepdim=True)  # [B, C, 1]
            safe_c_cnt = c_cnt.clamp(min=1).to(dtype=work_dtype)
            c_mean = torch.where(c_pmask, c_prefix, torch.zeros_like(c_prefix)).sum(dim=-1, keepdim=True) / safe_c_cnt
            c_diff = torch.where(c_pmask, c_prefix - c_mean, torch.zeros_like(c_prefix))
            c_std_fast = (c_diff.square().sum(dim=-1, keepdim=True) / safe_c_cnt).sqrt()  # [B, C, 1]
            c_f64 = c_prefix.to(dtype=torch.float64)
            safe_c_cnt_f64 = c_cnt.clamp(min=1).to(dtype=torch.float64)
            c_abs_sc = torch.where(c_pmask, c_f64.abs(), torch.zeros_like(c_f64)).amax(dim=-1, keepdim=True).clamp(min=1.0)
            c_sc_vals = c_f64 / c_abs_sc
            c_mean_sc = torch.where(c_pmask, c_sc_vals, torch.zeros_like(c_sc_vals)).sum(dim=-1, keepdim=True) / safe_c_cnt_f64
            c_diff_sc = torch.where(c_pmask, c_sc_vals - c_mean_sc, torch.zeros_like(c_sc_vals))
            c_std_stable = (
                (c_diff_sc.square().sum(dim=-1, keepdim=True) / safe_c_cnt_f64).sqrt() * c_abs_sc
            ).to(dtype=work_dtype)
            child_p_std = torch.where(c_diff.abs().amax(dim=-1, keepdim=True) < 1e15, c_std_fast, c_std_stable)  # [B, C, 1]
            safe_target_std = torch.where(in_std > 1e-4, in_std, torch.ones_like(in_std))
            raw_scale = torch.where(
                (p_in_cnt >= 2) & (c_cnt >= 2) & (in_std > 1e-4) & (child_p_std > 1e-4),
                safe_target_std / child_p_std.clamp(min=1e-4),
                torch.ones_like(child_p_std),
            )  # [B, C, 1]
            scale = raw_scale.clamp(min=0.25, max=4.0)  # [B, C, 1]
            stabilized = raw_child * scale  # [B, C, H + L]
            stab_finite = torch.isfinite(stabilized)

            update_mask = (in_depth & has_parent.squeeze(-1))[:, :, None]  # [B, C, 1]
            out = torch.where(
                update_mask,
                torch.where(stab_finite, stabilized, torch.zeros_like(stabilized)),
                out,
            )
            out_obs = torch.where(update_mask, out_obs & contrib_obs & stab_finite, out_obs)
            new_fit_p = out_fit_valid[:, :, : self.history_len] & contrib_fit_p & stab_finite[:, :, : self.history_len]
            out_fit_valid = out_fit_valid.clone()
            out_fit_valid[:, :, : self.history_len] = torch.where(
                update_mask, new_fit_p, out_fit_valid[:, :, : self.history_len]
            )

        if out_dtype in (torch.float16, torch.bfloat16):
            fmax = float(torch.finfo(out_dtype).max)
            out_cast = out.clamp(min=-fmax, max=fmax).to(dtype=out_dtype)
        else:
            out_cast = out.to(dtype=out_dtype)
        sig_out = signal if orig_dtype == out_dtype else signal.to(dtype=out_dtype)
        out = torch.where(coupled_row[:, None, None], out_cast, sig_out)
        state.data[self.out_key] = out
        if contract is not None and self.contract_key is not None:
            # Propagate masks along transitive closure of DAG value + gating edges (num_hops <= 4).
            reach = torch.eye(channels, device=device, dtype=torch.bool)[None, :, :].expand(
                batch_size, -1, -1
            ).clone()  # [B, C, C]
            adj_bool = edge_mask  # [B, C, C]
            if gate_edge_mask is not None and "gate" in self.mechanisms:
                gate_child = mech_ids == self.mechanisms.index("gate")  # [B, C]
                adj_bool = adj_bool | (gate_edge_mask & gate_child[:, :, None])
            for _ in range(num_layers - 1):
                reach = reach | (torch.bmm(reach.float(), adj_bool.float()) > 0.0)
            out_target = (reach & contract.target_mask[:, None, :]).any(dim=2)  # [B, C]
            all_known = (~reach | contract.known_future_mask[:, None, :]).all(dim=2)  # [B, C]
            out_known = valid_ch & ~out_target & all_known  # [B, C]
            per_src_cutoff = torch.where(
                reach,
                contract.future_cutoff[:, None, :],
                torch.full((batch_size, channels, channels), total_len, device=device, dtype=torch.int64),
            )  # [B, C, C]
            out_cutoff = torch.where(
                valid_ch,
                per_src_cutoff.amin(dim=2),
                torch.zeros((batch_size, channels), device=device, dtype=torch.int64),
            )  # [B, C]
            assert contract.is_categorical is not None
            state.data[self.contract_key] = contract.replace(
                target_mask=torch.where(coupled_row[:, None], out_target, contract.target_mask),
                known_future_mask=torch.where(
                    coupled_row[:, None], out_known, contract.known_future_mask
                ),
                is_binary=torch.where(
                    coupled_row[:, None],
                    torch.zeros_like(contract.is_binary),
                    contract.is_binary,
                ),
                obs_mask=torch.where(
                    coupled_row[:, None, None],
                    out_obs & valid_ch[:, :, None],
                    contract.obs_mask,
                ),
                future_cutoff=torch.where(
                    coupled_row[:, None], out_cutoff, contract.future_cutoff
                ),
                is_categorical=torch.where(
                    coupled_row[:, None],
                    torch.zeros_like(contract.is_categorical),
                    contract.is_categorical,
                ),
            )

        # Strictly process-side DAG provenance (never enters ModelInput).
        had_prior_dag = (
            "causal_dag" in state.meta
            or "causal_dag" in state.meta.get("_upstream_coupling_keys", [])
        )
        prior_dag_dict = state.meta.get("causal_dag") if isinstance(state.meta.get("causal_dag"), dict) else None
        prev_out_keys: list[str] = []
        prev_in_keys: list[str] = []
        if prior_dag_dict is not None:
            raw_hist_keys = prior_dag_dict.get("all_out_keys")
            if isinstance(raw_hist_keys, list):
                prev_out_keys = [str(k) for k in raw_hist_keys]
            elif prior_dag_dict.get("out_key") is not None:
                prev_out_keys = [str(prior_dag_dict["out_key"])]
            raw_hist_in = prior_dag_dict.get("all_in_keys")
            if isinstance(raw_hist_in, list):
                prev_in_keys = [str(k) for k in raw_hist_in]
            elif prior_dag_dict.get("in_key") is not None:
                prev_in_keys = [str(prior_dag_dict["in_key"])]
        dag_meta: dict[str, Any] = {
            "adjacency": weights,
            "lags": lags,
            "depths": depths,
            "mechanism_names": list(self.mechanisms),
            "mechanism_ids": mech_ids,
            "history_len": self.history_len,
            "num_hops": self.num_hops,
            "in_key": self.in_key,
            "out_key": self.out_key,
            "all_in_keys": [*prev_in_keys, self.in_key],
            "all_out_keys": [*prev_out_keys, self.out_key],
        }
        if had_prior_dag:
            dag_meta["composed_over_prior_dag"] = True
            uck = state.meta.setdefault("_upstream_coupling_keys", [])
            if "causal_dag_stacked" not in uck:
                uck.append("causal_dag_stacked")
        if latent_weights is not None and latent_lags is not None:
            dag_meta["latent_adjacency"] = latent_weights
            dag_meta["latent_lags"] = latent_lags
        if edge_act_ids is not None:
            dag_meta["edge_activation_names"] = list(EXTENDED_SCM_ACTIVATIONS)
            dag_meta["edge_activation_ids"] = edge_act_ids
        if gate_edge_mask is not None and gate_lags is not None:
            dag_meta["gate_edge_mask"] = gate_edge_mask
            dag_meta["gate_lags"] = gate_lags
        # Carry anticipatory target exclusions forward unchanged (post-effects SCM edges do not
        # feed back into pre-SCM covariate values that triggered anticipation).
        prior_ant: torch.Tensor | None = None
        prior_dag_m = state.meta.get("causal_dag")
        if isinstance(prior_dag_m, dict) and isinstance(prior_dag_m.get("anticipatory_target_mask"), torch.Tensor):
            prior_ant = prior_dag_m["anticipatory_target_mask"]
        else:
            ce_m = state.meta.get("covariate_effects")
            if isinstance(ce_m, dict) and isinstance(ce_m.get("anticipatory_target_mask"), torch.Tensor):
                prior_ant = ce_m["anticipatory_target_mask"]
        if isinstance(prior_ant, torch.Tensor):
            if prior_ant.shape != (batch_size, channels):
                raise ValueError(
                    f"{self.node_name} anticipatory_target_mask shape {tuple(prior_ant.shape)} "
                    f"does not match {(batch_size, channels)}."
                )
            dag_meta["anticipatory_target_mask"] = prior_ant.to(device=device, dtype=torch.bool)
        if self.compute_provenance_digest:
            from .graph import compute_fq_row_sha256

            dag_meta["_dag_row_sha256"] = compute_fq_row_sha256(state.data[self.out_key])
        else:
            dag_meta["compute_provenance_digest"] = False
            state.meta["_has_disabled_dag_digest"] = True
        state.meta["causal_dag"] = dag_meta
        _record_required_history_len(state.meta, self.history_len)
        utils_invalidate_oracle_meta(state.meta, reason=self.node_name)
        _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
        return state


class CointegrationRootNode(ProcessNode):
    """Joint multivariate root generating rank-``r`` common I(1) trends + OU spreads.

    Opt-in root family (leaves the legacy 14-family ``build_tier1_root_mixture``
    weights and seeds untouched). Requires ``channels >= 2``.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 2,
        rank: int | None = None,
        spread_ratio_range: tuple[float, float] = (0.15, 0.6),
        spread_phi_range: tuple[float, float] = (0.65, 0.94),
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "CointegrationRootNode",
    ) -> None:
        super().__init__()
        self.total_len = validate_tier1_dims(
            seq_len=seq_len, history_len=history_len, channels=channels
        )
        if channels < 2:
            raise ValueError(
                f"CointegrationRootNode requires channels >= 2, got {channels}."
            )
        resolved_rank = rank if rank is not None else max(1, min(2, channels - 1))
        if isinstance(resolved_rank, bool) or not isinstance(resolved_rank, int):
            raise TypeError(f"rank must be an int or None, got {type(resolved_rank).__name__}.")
        if resolved_rank < 1 or resolved_rank >= channels:
            raise ValueError(
                f"CointegrationRootNode requires 1 <= rank < channels ({channels}), "
                f"got rank={resolved_rank}."
            )
        gamma_low, gamma_high = validate_range(
            spread_ratio_range, name="spread_ratio_range", positive=True
        )
        phi_low, phi_high = validate_range(
            spread_phi_range, name="spread_phi_range", positive=True
        )
        if phi_high >= 0.99:
            raise ValueError(f"spread_phi_range high must be < 0.99, got {phi_high}.")
        self.seq_len = seq_len
        self.history_len = history_len
        self.channels = channels
        self.rank = resolved_rank
        self.spread_ratio_range = (gamma_low, gamma_high)
        self.spread_phi_range = (phi_low, phi_high)
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit joint cointegrated ``[B, C, H + L]`` paths and ``cointegration_root`` meta."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        loadings = _random_orthogonal_batch(
            batch_size, self.channels, self.rank, rng=rng, device=device
        )  # [B, C, r]
        factor_innov = torch.randn(
            (batch_size, self.rank, self.total_len),
            generator=rng,
            device=device,
            dtype=torch.float32,
        )  # [B, r, H + L]
        common_trends = torch.cumsum(factor_innov, dim=-1) / math.sqrt(float(self.total_len))
        trend_part = torch.einsum("bcr,brt->bct", loadings, common_trends)  # [B, C, H + L]

        raw_spread_innov = torch.randn(
            (batch_size, self.channels, self.total_len),
            generator=rng,
            device=device,
            dtype=torch.float32,
        )  # [B, C, H + L]
        proj_back = torch.einsum(
            "bcr,brt->bct",
            loadings,
            torch.einsum("bcr,bct->brt", loadings, raw_spread_innov),
        )  # [B, C, H + L]
        orth_innov = raw_spread_innov - proj_back  # [B, C, H + L]
        phi = sample_uniform_range(
            self.spread_phi_range, (batch_size, 1, 1), rng=rng, device=device
        )  # [B, 1, 1]
        innov_gain = torch.sqrt((1.0 - phi * phi).clamp(min=1e-4))  # [B, 1, 1]
        # Initialize spread from exact projected stationary N(0, I - L L^T) to avoid t=0 transient.
        raw_init = torch.randn(
            (batch_size, self.channels),
            generator=rng,
            device=device,
            dtype=torch.float32,
        )  # [B, C]
        orth_y0 = raw_init - torch.einsum(
            "bcr,br->bc", loadings, torch.einsum("bcr,bc->br", loadings, raw_init)
        )  # [B, C]
        spread = blelloch_affine_scan(
            phi.expand(batch_size, self.channels, self.total_len),
            innov_gain * orth_innov,
            y0=orth_y0,
        )  # [B, C, H + L]
        spread_ratio = sample_uniform_range(
            self.spread_ratio_range, (batch_size, 1, 1), rng=rng, device=device
        )  # [B, 1, 1]
        out = trend_part + spread_ratio * spread  # [B, C, H + L]

        emit_root_outputs(
            state,
            latent=out,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"rank": self.rank, "history_len": self.history_len, "seq_len": self.seq_len},
        )
        state.meta["cointegration_root"] = {
            "loadings": loadings,
            "rank": self.rank,
            "spread_ratio": spread_ratio.squeeze(-1).squeeze(-1),
            "spread_phi": phi.squeeze(-1).squeeze(-1),
        }
        return state


class CointegrationCouplingNode(ProcessNode):
    """Low-rank common I(1) trends + stationary Blelloch-OU error-correction spreads."""

    def __init__(
        self,
        *,
        rank: int | None = None,
        spread_ratio_range: tuple[float, float] = (0.15, 0.6),
        spread_phi_range: tuple[float, float] = (0.65, 0.94),
        preserve_residuals: bool = False,
        history_len: int = 0,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "CointegrationCouplingNode",
    ) -> None:
        super().__init__()
        if rank is not None and rank < 1:
            raise ValueError(f"rank must be >= 1 when provided, got {rank}.")
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 0:
            raise ValueError(f"history_len must be a non-negative int, got {history_len!r}.")
        if preserve_residuals and history_len < 2:
            raise ValueError(
                "CointegrationCouplingNode(preserve_residuals=True) requires history_len >= 2, "
                f"got {history_len}."
            )
        gamma_low, gamma_high = validate_range(
            spread_ratio_range, name="spread_ratio_range", positive=True
        )
        phi_low, phi_high = validate_range(
            spread_phi_range, name="spread_phi_range", positive=True
        )
        if phi_high >= 0.99:
            raise ValueError(f"spread_phi_range high must be < 0.99, got {phi_high}.")
        self.rank = rank
        self.spread_ratio_range = (gamma_low, gamma_high)
        self.spread_phi_range = (phi_low, phi_high)
        self.preserve_residuals = bool(preserve_residuals)
        self.history_len = history_len
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply cointegration coupling with per-row ``effective_rank = min(rank, V_b - 1)``.

        When ``preserve_residuals=False`` (default), synthesizes fresh i.i.d.
        common I(1) trends and orthogonal stationary Blelloch-OU spreads while
        still mixing contract flags (``target_mask``, ``known_future_mask``,
        ``future_cutoff``, ``is_binary``, ``is_categorical``) across active
        channels via ``_propagate_contract_linear_mix``.
        When ``preserve_residuals=True``, projects the upstream root onto the
        trend subspace, takes strictly causal first differences ``dx_t = x_t - x_{t-1}``
        scaled by prefix-``H`` std, projects them orthogonal to ``loadings``,
        and drives the stationary OU scan while propagating missingness
        cumulatively across all later steps via ``cummax``.
        """
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name=self.node_name,
        )
        batch_size, channels, total_len = signal.shape
        device = signal.device
        if signal.is_complex():
            raise ValueError(
                f"{self.node_name} expects a real-valued signal tensor, got dtype {signal.dtype}."
            )
        if channels == 1:
            state.data[self.out_key] = (
                signal if signal.is_floating_point() else signal.to(dtype=torch.float32)
            )
            if contract is not None and self.contract_key is not None:
                state.data[self.contract_key] = contract
            _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
            return state

        out_dtype = signal.dtype if signal.is_floating_point() else torch.float32
        # Keep fp32 bit-exact; run fp64 inputs in fp64 and fp16/bf16 in fp32 before casting back.
        work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        sig_out = signal if signal.is_floating_point() else signal.to(dtype=out_dtype)
        sig_work = signal.to(dtype=work_dtype)  # [B, C, H + L]

        rank = self.rank if self.rank is not None else max(1, min(2, channels - 1))
        if rank >= channels:
            raise ValueError(
                f"CointegrationCouplingNode requires rank < channels, got rank={rank}, channels={channels}."
            )
        valid_src = (
            contract.channel_mask
            if contract is not None
            else torch.ones((batch_size, channels), dtype=torch.bool, device=device)
        )  # [B, C]
        obs_in = (
            contract.obs_mask
            if contract is not None
            else torch.ones((batch_size, channels, total_len), dtype=torch.bool, device=device)
        )  # [B, C, H + L]

        active_count = valid_src.sum(dim=1)  # [B]
        coupled_row = active_count >= 2  # [B]
        effective_rank = torch.minimum(
            torch.full_like(active_count, rank),
            (active_count - 1).clamp(min=0),
        )  # [B]
        rank_slot_active = (
            torch.arange(rank, device=device, dtype=torch.int64)[None, :]
            < effective_rank[:, None]
        )  # [B, r]

        # Orthonormal common-trend loading matrix [B, C, rank] supported only on valid channels & active rank slots.
        loadings = _random_orthogonal_batch(
            batch_size, channels, rank, rng=rng, device=device, row_mask=valid_src
        )  # [B, C, r]
        loadings = torch.where(
            rank_slot_active[:, None, :] & valid_src[:, :, None],
            loadings,
            torch.zeros_like(loadings),
        )  # [B, C, r]
        loadings_work = loadings.to(dtype=work_dtype)  # [B, C, r]

        phi = sample_uniform_range(self.spread_phi_range, (batch_size, 1, 1), rng=rng, device=device)  # [B, 1, 1]
        innov_gain = torch.sqrt((1.0 - phi * phi).clamp(min=1e-4))  # [B, 1, 1]
        spread_ratio = sample_uniform_range(
            self.spread_ratio_range, (batch_size, 1, 1), rng=rng, device=device
        )  # [B, 1, 1]
        phi_work = phi.to(dtype=work_dtype)
        innov_gain_work = innov_gain.to(dtype=work_dtype)
        spread_ratio_work = spread_ratio.to(dtype=work_dtype)

        dx_obs: torch.Tensor | None = None
        if self.preserve_residuals:
            if total_len < self.history_len:
                raise ValueError(
                    f"{self.node_name} signal length {total_len} must be >= history_len={self.history_len}."
                )
            safe_signal = torch.where(
                obs_in & valid_src[:, :, None], sig_work, torch.zeros_like(sig_work)
            )  # [B, C, H + L]
            trend_part = torch.einsum(
                "bcr,brt->bct",
                loadings_work,
                torch.einsum("bcr,bct->brt", loadings_work, safe_signal),
            )  # [B, C, H + L]

            dx = torch.zeros_like(safe_signal)  # [B, C, H + L]
            dx[:, :, 1:] = safe_signal[:, :, 1:] - safe_signal[:, :, :-1]
            prev_obs = _causal_shift_bool(obs_in, 1, fill=True)  # [B, C, H + L]
            dx_obs = obs_in & prev_obs & valid_src[:, :, None]  # [B, C, H + L]
            dx = torch.where(dx_obs, dx, torch.zeros_like(dx))

            p_start = 1 if self.history_len >= 4 else 0
            avail_in = _contract_available_mask(
                contract,
                batch_size=batch_size,
                channels=channels,
                total_len=total_len,
                device=device,
            )  # [B, C, H + L]
            dx_avail = avail_in & _causal_shift_bool(avail_in, 1, fill=True)  # [B, C, H + L]
            p_dx = dx[:, :, p_start : self.history_len]  # [B, C, Hp]
            p_mask = dx_avail[:, :, p_start : self.history_len] & torch.isfinite(p_dx)  # [B, C, Hp]
            p_cnt = p_mask.sum(dim=-1, keepdim=True)  # [B, C, 1]
            safe_cnt = p_cnt.clamp(min=1).to(dtype=work_dtype)
            p_zero = torch.where(p_mask, p_dx, torch.zeros_like(p_dx))
            p_mean = p_zero.sum(dim=-1, keepdim=True) / safe_cnt
            p_diff = torch.where(p_mask, p_dx - p_mean, torch.zeros_like(p_dx))
            p_std = (p_diff.square().sum(dim=-1, keepdim=True) / safe_cnt).sqrt()  # [B, C, 1]
            std_floor = 0.05
            dx_scaled = torch.where(
                (p_cnt >= 2) & (p_std > std_floor),
                dx / p_std.clamp(min=std_floor),
                dx,
            )  # [B, C, H + L]
            proj_dx = torch.einsum(
                "bcr,brt->bct",
                loadings_work,
                torch.einsum("bcr,bct->brt", loadings_work, dx_scaled),
            )  # [B, C, H + L]
            orth_innov = torch.where(
                valid_src[:, :, None],
                dx_scaled - proj_dx,
                torch.zeros_like(dx_scaled),
            )  # [B, C, H + L]
            spread = blelloch_affine_scan(
                phi_work.expand(batch_size, channels, total_len),
                innov_gain_work * orth_innov,
            )  # [B, C, H + L]
        else:
            factor_innov = torch.randn(
                (batch_size, rank, total_len), generator=rng, device=device, dtype=torch.float32
            )  # [B, r, H + L]
            factor_innov = torch.where(
                rank_slot_active[:, :, None], factor_innov, torch.zeros_like(factor_innov)
            ).to(dtype=work_dtype)
            # Analytical random-walk scale 1 / sqrt(H + L) (zero whole-window standardization!).
            common_trends = torch.cumsum(factor_innov, dim=-1) / math.sqrt(float(total_len))  # [B, r, H + L]
            trend_part = torch.einsum("bcr,brt->bct", loadings_work, common_trends)  # [B, C, H + L]

            raw_spread_innov = torch.randn(
                (batch_size, channels, total_len), generator=rng, device=device, dtype=torch.float32
            )  # [B, C, H + L]
            raw_spread_innov = torch.where(
                valid_src[:, :, None], raw_spread_innov, torch.zeros_like(raw_spread_innov)
            ).to(dtype=work_dtype)
            proj_back = torch.einsum(
                "bcr,brt->bct",
                loadings_work,
                torch.einsum("bcr,bct->brt", loadings_work, raw_spread_innov),
            )  # [B, C, H + L]
            orth_innov = raw_spread_innov - proj_back  # [B, C, H + L]
            raw_init = torch.randn(
                (batch_size, channels), generator=rng, device=device, dtype=torch.float32
            )  # [B, C]
            raw_init = torch.where(valid_src, raw_init, torch.zeros_like(raw_init)).to(
                dtype=work_dtype
            )
            orth_y0 = raw_init - torch.einsum(
                "bcr,br->bc",
                loadings_work,
                torch.einsum("bcr,bc->br", loadings_work, raw_init),
            )  # [B, C]
            spread = blelloch_affine_scan(
                phi_work.expand(batch_size, channels, total_len),
                innov_gain_work * orth_innov,
                y0=orth_y0,
            )  # [B, C, H + L]

        out_mixed = trend_part + spread_ratio_work * spread  # [B, C, H + L]
        out_mixed = torch.where(valid_src[:, :, None], out_mixed, torch.zeros_like(out_mixed))
        if out_dtype in (torch.float16, torch.bfloat16):
            fmax = float(torch.finfo(out_dtype).max)
            out_cast = out_mixed.clamp(min=-fmax, max=fmax).to(dtype=out_dtype)
        else:
            out_cast = out_mixed.to(dtype=out_dtype)
        out = torch.where(coupled_row[:, None, None], out_cast, sig_out)  # [B, C, H + L]

        state.data[self.out_key] = out
        if contract is not None and self.contract_key is not None:
            active_weights = valid_src[:, :, None] & valid_src[:, None, :]  # [B, C, C]
            if self.preserve_residuals and dx_obs is not None:
                mixed_contract = _propagate_contract_linear_mix(
                    contract, active_weights, obs_mask_source=dx_obs
                )
                # Propagate missingness through the infinite-support OU spread scan
                # (matching CausalKernelCouplingNode adstock semantics).
                src_miss = (~mixed_contract.obs_mask & valid_src[:, :, None]).to(dtype=torch.int8)
                miss_any_past = torch.cummax(src_miss, dim=-1).values > 0
                out_obs_mixed = mixed_contract.obs_mask & ~miss_any_past
            else:
                mixed_contract = _propagate_contract_linear_mix(
                    contract,
                    active_weights,
                    obs_mask_source=torch.ones_like(contract.obs_mask),
                )
                out_obs_mixed = mixed_contract.obs_mask
            assert contract.is_categorical is not None and mixed_contract.is_categorical is not None
            state.data[self.contract_key] = ChannelContract._construct_unchecked(
                channel_mask=torch.where(coupled_row[:, None], mixed_contract.channel_mask, contract.channel_mask),
                target_mask=torch.where(coupled_row[:, None], mixed_contract.target_mask, contract.target_mask),
                known_future_mask=torch.where(
                    coupled_row[:, None], mixed_contract.known_future_mask, contract.known_future_mask
                ),
                is_binary=torch.where(coupled_row[:, None], mixed_contract.is_binary, contract.is_binary),
                obs_mask=torch.where(coupled_row[:, None, None], out_obs_mixed, contract.obs_mask),
                origin=contract.origin,
                future_cutoff=torch.where(
                    coupled_row[:, None], mixed_contract.future_cutoff, contract.future_cutoff
                ),
                is_categorical=torch.where(
                    coupled_row[:, None], mixed_contract.is_categorical, contract.is_categorical
                ),
            )
        state.meta["cointegration"] = {
            "loadings": loadings,
            "rank": rank,
            "effective_rank": effective_rank,
            "preserve_residuals": self.preserve_residuals,
            "spread_ratio": spread_ratio.squeeze(-1).squeeze(-1),
            "spread_phi": phi.squeeze(-1).squeeze(-1),
        }
        if self.preserve_residuals and self.history_len > 0:
            _record_required_history_len(state.meta, self.history_len)
        utils_invalidate_oracle_meta(state.meta, reason=self.node_name)
        _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
        return state


class RegimeCouplingNode(ProcessNode):
    """2-state Markov regime switching between weak and strong causal coupling matrices."""

    def __init__(
        self,
        *,
        stay_prob_range: tuple[float, float] = (0.95, 0.995),
        weak_coupling_scale: float = 0.15,
        lag: int = 1,
        self_weight: float = 0.3,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "RegimeCouplingNode",
    ) -> None:
        super().__init__()
        stay_low, stay_high = validate_range(stay_prob_range, name="stay_prob_range", positive=True)
        if stay_high >= 1.0:
            raise ValueError(f"stay_prob_range high must be < 1.0, got {stay_high}.")
        if lag < 0:
            raise ValueError(f"lag must be non-negative, got {lag}.")
        if not (0.0 <= self_weight < 1.0):
            raise ValueError(f"self_weight must lie in [0, 1), got {self_weight}.")
        self.stay_prob_range = (stay_low, stay_high)
        self.weak_coupling_scale = float(weak_coupling_scale)
        self.lag = lag
        self.self_weight = float(self_weight)
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply Markov-switched coupling ``A(s_t)`` strictly causally."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name=self.node_name,
        )
        batch_size, channels, total_len = signal.shape
        device = signal.device
        if channels == 1:
            state.data[self.out_key] = (
                signal if signal.is_floating_point() else signal.to(dtype=torch.float32)
            )
            if contract is not None and self.contract_key is not None:
                state.data[self.contract_key] = contract
            _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
            return state

        valid_src = (
            contract.channel_mask
            if contract is not None
            else torch.ones((batch_size, channels), dtype=torch.bool, device=device)
        )  # [B, C]
        active_count = valid_src.sum(dim=1)  # [B]
        coupled_row = active_count >= 2  # [B]
        safe_signal = (
            torch.where(contract.obs_mask & valid_src[:, :, None], signal, torch.zeros_like(signal))
            if contract is not None
            else signal
        )  # [B, C, H + L]

        stay0 = sample_uniform_range(self.stay_prob_range, (batch_size,), rng=rng, device=device)  # [B]
        stay1 = sample_uniform_range(self.stay_prob_range, (batch_size,), rng=rng, device=device)  # [B]
        trans = torch.stack(
            [
                torch.stack([stay0, 1.0 - stay0], dim=-1),
                torch.stack([1.0 - stay1, stay1], dim=-1),
            ],
            dim=-2,
        )  # [B, 2, 2]
        init_state = torch.randint(
            0, 2, (batch_size,), generator=rng, device=device, dtype=torch.int64
        )  # [B]
        regimes = parallel_markov_chain(trans, init_state, total_len, rng=rng)  # [B, H + L]

        eye = torch.eye(channels, device=device, dtype=torch.float32)[None, :, :]  # [1, C, C]
        off_noise = torch.randn((batch_size, channels, channels), generator=rng, device=device)
        both_valid = valid_src[:, :, None] & valid_src[:, None, :]  # [B, C, C]
        mat0 = eye + self.weak_coupling_scale * off_noise  # [B, C, C]
        # Mask inactive columns/rows BEFORE row-norm normalization so padded widths do not shrink mat0.
        mat0 = torch.where(both_valid, mat0, torch.zeros_like(mat0))
        mat0 = mat0 / mat0.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, C, C]
        mat0 = torch.where(both_valid, mat0, torch.zeros_like(mat0))
        mat1 = _random_active_orthogonal_square(
            batch_size, channels, valid_src, rng=rng, device=device
        )  # [B, C, C]
        mat1 = torch.where(both_valid, mat1, torch.zeros_like(mat1))

        shifted = _causal_shift(safe_signal, self.lag)  # [B, C, H + L]
        out0 = torch.einsum("bck,bkt->bct", mat0, shifted)  # [B, C, H + L]
        out1 = torch.einsum("bck,bkt->bct", mat1, shifted)  # [B, C, H + L]
        mixed = torch.where((regimes == 1)[:, None, :], out1, out0)  # [B, C, H + L]
        mix_beta = math.sqrt(1.0 - self.self_weight * self.self_weight)
        out_mixed = self.self_weight * safe_signal + mix_beta * mixed  # [B, C, H + L]
        out = torch.where(coupled_row[:, None, None], out_mixed, signal)  # [B, C, H + L]

        state.data[self.out_key] = out
        if contract is not None and self.contract_key is not None:
            shifted_obs = _causal_shift_bool(contract.obs_mask, self.lag, fill=True)  # [B, C, H + L]
            mix_weights = (mat0 != 0.0) | (mat1 != 0.0)  # [B, C, C]
            mixed_contract = _propagate_contract_linear_mix(
                contract, mix_weights, obs_mask_source=shifted_obs
            )
            if self.self_weight > 0.0:
                # Only the destination's own contemporaneous observation contributes via self_weight.
                out_obs_mixed = mixed_contract.obs_mask & contract.obs_mask  # [B, C, H + L]
                out_target_mixed = mixed_contract.target_mask | (contract.target_mask & valid_src)
                out_known_mixed = (
                    mixed_contract.known_future_mask
                    & contract.known_future_mask
                    & ~out_target_mixed
                )
                out_cutoff_mixed = torch.where(
                    mixed_contract.channel_mask,
                    torch.minimum(mixed_contract.future_cutoff, contract.future_cutoff),
                    mixed_contract.future_cutoff,
                )
            else:
                out_obs_mixed = mixed_contract.obs_mask
                out_target_mixed = mixed_contract.target_mask
                out_known_mixed = mixed_contract.known_future_mask
                out_cutoff_mixed = mixed_contract.future_cutoff
            assert contract.is_categorical is not None and mixed_contract.is_categorical is not None
            state.data[self.contract_key] = ChannelContract._construct_unchecked(
                channel_mask=torch.where(coupled_row[:, None], mixed_contract.channel_mask, contract.channel_mask),
                target_mask=torch.where(coupled_row[:, None], out_target_mixed, contract.target_mask),
                known_future_mask=torch.where(
                    coupled_row[:, None], out_known_mixed, contract.known_future_mask
                ),
                is_binary=torch.where(coupled_row[:, None], mixed_contract.is_binary, contract.is_binary),
                obs_mask=torch.where(coupled_row[:, None, None], out_obs_mixed, contract.obs_mask),
                origin=contract.origin,
                future_cutoff=torch.where(
                    coupled_row[:, None], out_cutoff_mixed, contract.future_cutoff
                ),
                is_categorical=torch.where(
                    coupled_row[:, None], mixed_contract.is_categorical, contract.is_categorical
                ),
            )
        state.meta["regime_coupling"] = {
            "matrix_0": mat0,
            "matrix_1": mat1,
            "stay_prob_0": stay0,
            "stay_prob_1": stay1,
            "lag": self.lag,
            "effectively_coupled": coupled_row,
        }
        utils_invalidate_oracle_meta(state.meta, reason=self.node_name)
        _propagate_signal_lineage(state.meta, in_key=self.in_key, out_key=self.out_key)
        return state


class HistoryCropNode(ProcessNode):
    """Crop ``[B, C, H + L] -> [B, C, L]`` once after coupling, shift contract, and crop events."""

    def __init__(
        self,
        *,
        history_len: int,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        events_key: str | None = "events",
    ) -> None:
        super().__init__()
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 0:
            raise ValueError(f"history_len must be a non-negative int, got {history_len!r}.")
        if events_key is not None and (not isinstance(events_key, str) or not events_key):
            raise ValueError(
                f"events_key must be a non-empty string or None, got {events_key!r}."
            )
        self.history_len = history_len
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.events_key = events_key

    def _crop_events(self, events: EventBatch, *, total_len: int) -> EventBatch:
        if events.schema.time_unit != "samples":
            raise ValueError(
                f"HistoryCropNode requires events.schema.time_unit == 'samples', "
                f"got {events.schema.time_unit!r}."
            )
        hist = float(self.history_len)
        end_win = float(total_len)
        times = events.times  # [B, E]
        mask = events.mask  # [B, E]
        if "duration" in events.schema.param_names:
            dur_idx = events.schema.param_id("duration")
            duration = events.params[:, :, dur_idx]  # [B, E]
            if bool(torch.any(mask & (duration < 0.0)).item()):
                raise ValueError("HistoryCropNode requires non-negative event durations.")
            end_times = times + duration  # [B, E]
            keep = mask & (times < end_win) & torch.where(
                duration > 0.0, end_times > hist, times >= hist
            )  # [B, E]
            clipped_start = torch.clamp(times, min=hist, max=end_win)  # [B, E]
            clipped_end = torch.maximum(
                torch.clamp(end_times, min=hist, max=end_win), clipped_start
            )  # [B, E]
            new_times = torch.where(keep, clipped_start - hist, torch.zeros_like(times))  # [B, E]
            new_duration = torch.where(
                keep, clipped_end - clipped_start, torch.zeros_like(duration)
            )  # [B, E]
            new_params = events.params.clone()  # [B, E, P]
            new_params[:, :, dur_idx] = new_duration
        else:
            keep = mask & (times >= hist) & (times < end_win)  # [B, E]
            new_times = torch.where(keep, times - hist, torch.zeros_like(times))  # [B, E]
            new_params = events.params  # [B, E, P]
        return EventBatch(
            times=new_times,
            type_ids=events.type_ids,
            params=new_params,
            mask=keep,
            schema=events.schema,
            meta=dict(events.meta),
        )

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Remove leading ``history_len`` samples, shift contract cutoffs, and crop events."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name="HistoryCropNode",
        )
        total_len = int(signal.shape[2])
        if total_len <= self.history_len:
            raise ValueError(
                f"HistoryCropNode signal length {total_len} must exceed history_len={self.history_len}."
            )
        from .graph import _collect_spectral_required_history_len

        spectral_req = _collect_spectral_required_history_len(state.meta)
        if self.history_len < spectral_req:
            raise ValueError(
                f"HistoryCropNode history_len={self.history_len} is insufficient for "
                f"cascaded spectral causal memory requirement H_req={spectral_req}."
            )
        cropped_len = total_len - self.history_len
        state.data[self.out_key] = signal[:, :, self.history_len :]  # [B, C, L]
        if self.events_key is not None and self.events_key in state.data:
            raw_events = state.data[self.events_key]
            if not isinstance(raw_events, EventBatch):
                raise TypeError(
                    f"HistoryCropNode expects state.data['{self.events_key}'] to be an "
                    f"EventBatch, got {type(raw_events).__name__}."
                )
            state.data[self.events_key] = self._crop_events(raw_events, total_len=total_len)

        def _crop_calendar_tl(tl: dict[str, object]) -> dict[str, object]:
            cropped_tl: dict[str, object] = {}
            for tl_key, tl_val in tl.items():
                if (
                    tl_key in ("days_since_epoch", "seconds_of_day", "timestamps_ns")
                    and isinstance(tl_val, torch.Tensor)
                    and tl_val.ndim == 2
                    and tl_val.shape[1] == total_len
                ):
                    cropped_tl[tl_key] = tl_val[:, self.history_len :]  # [B', L]
                else:
                    cropped_tl[tl_key] = tl_val
            return cropped_tl

        def _crop_meta_timelines(node_meta: dict[str, object]) -> dict[str, object]:
            updated = node_meta
            cal_tl = node_meta.get("calendar_timeline")
            if isinstance(cal_tl, dict):
                updated = {**updated, "calendar_timeline": _crop_calendar_tl(cal_tl)}
            packed = node_meta.get("packed_mixtures")
            if isinstance(packed, dict):
                new_packed: dict[str, object] = {}
                changed = False
                for mix_key, mix_entry in packed.items():
                    if isinstance(mix_entry, dict) and isinstance(mix_entry.get("family_meta"), dict):
                        new_fm: dict[str, object] = {}
                        fm_changed = False
                        for fam_name, fam_payload in mix_entry["family_meta"].items():
                            if isinstance(fam_payload, dict):
                                cropped_payload = _crop_meta_timelines(fam_payload)
                                if cropped_payload is not fam_payload:
                                    fm_changed = True
                                new_fm[fam_name] = cropped_payload
                            else:
                                new_fm[fam_name] = fam_payload
                        if fm_changed:
                            new_packed[mix_key] = {**mix_entry, "family_meta": new_fm}
                            changed = True
                        else:
                            new_packed[mix_key] = mix_entry
                    else:
                        new_packed[mix_key] = mix_entry
                if changed:
                    updated = {**updated, "packed_mixtures": new_packed}
            return updated

        new_meta = _crop_meta_timelines(state.meta)
        if new_meta is not state.meta:
            state.meta.update(new_meta)
        state.meta["_history_cropped"] = True
        if contract is not None and self.contract_key is not None:
            new_obs = contract.obs_mask[:, :, self.history_len :]  # [B, C, L]
            new_origin = (contract.origin - self.history_len).clamp(min=0, max=cropped_len)  # [B]
            new_cutoff = (contract.future_cutoff - self.history_len).clamp(
                min=0, max=cropped_len
            )  # [B, C]
            assert contract.is_categorical is not None
            state.data[self.contract_key] = ChannelContract._construct_unchecked(
                channel_mask=contract.channel_mask,
                target_mask=contract.target_mask,
                known_future_mask=contract.known_future_mask,
                is_binary=contract.is_binary,
                obs_mask=new_obs,
                origin=new_origin,
                future_cutoff=new_cutoff,
                is_categorical=contract.is_categorical,
            )
        if self.contract_key is not None:
            from .graph import refresh_fq_kf_authority

            refresh_fq_kf_authority(
                state.meta,
                in_key=self.in_key,
                out_key=self.out_key,
                old_signal=signal,
                new_signal=state.data[self.out_key],
                contract_key=self.contract_key,
            )
        _propagate_signal_lineage(
            state.meta,
            in_key=self.in_key,
            out_key=self.out_key,
            carry_forecast_meta=True,
            data=(state.data if self.out_key != self.in_key else None),
            contract_out_key=None,
            incoming_signal=(state.data[self.out_key] if self.out_key != self.in_key else None),
        )
        return state


def _build_v2_coupling_mixture(
    *,
    history_len: int,
    include_identity: bool = True,
    weights: Sequence[float] | None = None,
    family_key: str = "coupling_family_id",
    in_key: str = "latent",
    out_key: str = "latent",
    contract_key: str = "channel_contract",
    schedule_mode: Literal["multinomial", "deterministic_quota"] = "multinomial",
    validate_branch_isolation: bool = True,
    validate_intermediate_contracts: bool = True,
    compute_provenance_digest: bool = True,
    scm_num_hops: int = 2,
    scm_min_lag: int = 1,
    scm_max_lag: int = 8,
    scm_num_latent_roots: int = 0,
    scm_per_edge_activations: bool = False,
    scm_distinct_gating_parent: bool = False,
    kernel_max_lag: int | None = None,
    kernel_scale_margin: int = 8,
) -> Any:
    """Build the shared v2 causal coupling mixture (all 6 non-identity couplings + optional identity)."""
    from .graph import PackedMixtureNode

    if history_len < scm_num_hops * scm_max_lag:
        raise ValueError(
            f"_build_v2_coupling_mixture requires history_len ({history_len}) >= "
            f"scm_num_hops * scm_max_lag ({scm_num_hops * scm_max_lag}); "
            "pass a smaller scm_max_lag / scm_num_hops or larger history_len."
        )

    if kernel_max_lag is not None:
        if isinstance(kernel_max_lag, bool) or not isinstance(kernel_max_lag, int):
            raise TypeError(
                f"kernel_max_lag must be an int or None, got {type(kernel_max_lag).__name__}."
            )
        eff_kernel_max_lag = kernel_max_lag
        eff_kernel_modes: tuple[str, ...] = ("arbitrary_lag", "adstock", "shared_event_impulse")
        validate_kernel_budget = True
    elif history_len >= kernel_scale_margin + 1:
        eff_kernel_max_lag = min(64, history_len - kernel_scale_margin)
        eff_kernel_modes = ("arbitrary_lag", "adstock", "shared_event_impulse")
        validate_kernel_budget = True
    else:
        eff_kernel_max_lag = 1
        eff_kernel_modes = ("shared_event_impulse",)
        validate_kernel_budget = False

    families: dict[str, ProcessNode] = {}
    if include_identity:
        families["identity"] = IdentityCouplingNode(
            in_key=in_key,
            out_key=out_key,
            contract_key=contract_key,
        )
    families.update(
        {
            "linear": LinearFactorCouplingNode(
                mode="power_law",
                in_key=in_key,
                out_key=out_key,
                contract_key=contract_key,
            ),
            "functional": FunctionalCouplingNode(
                max_lag=4,
                history_len=history_len,
                in_key=in_key,
                out_key=out_key,
                contract_key=contract_key,
            ),
            "scm": CausalLaggedSCMNode(
                history_len=history_len,
                num_hops=scm_num_hops,
                min_lag=scm_min_lag,
                max_lag=scm_max_lag,
                num_latent_roots=scm_num_latent_roots,
                per_edge_activations=scm_per_edge_activations,
                distinct_gating_parent=scm_distinct_gating_parent,
                compute_provenance_digest=compute_provenance_digest,
                in_key=in_key,
                out_key=out_key,
                contract_key=contract_key,
            ),
            "coint": CointegrationCouplingNode(
                preserve_residuals=True,
                history_len=history_len,
                in_key=in_key,
                out_key=out_key,
                contract_key=contract_key,
            ),
            "regime": RegimeCouplingNode(
                lag=2,
                in_key=in_key,
                out_key=out_key,
                contract_key=contract_key,
            ),
            "kernel": CausalKernelCouplingNode(
                history_len=history_len,
                modes=eff_kernel_modes,
                max_lag=eff_kernel_max_lag,
                scale_margin=kernel_scale_margin,
                validate_history_budget=validate_kernel_budget,
                in_key=in_key,
                out_key=out_key,
                contract_key=contract_key,
            ),
        }
    )
    return PackedMixtureNode(
        families=families,
        weights=weights,
        output_keys={out_key, contract_key},
        family_key=family_key,
        history_len=history_len,
        schedule_mode=schedule_mode,
        validate_branch_isolation=validate_branch_isolation,
        validate_intermediate_contracts=validate_intermediate_contracts,
    )
