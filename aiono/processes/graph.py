"""Composable process graph runtime, structural operators, and packed mixtures.

Lean: ``lean/Aiono/Sampling/Controls.lean``.
"""

from __future__ import annotations

from contextlib import nullcontext
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
from typing import TYPE_CHECKING, Any, Literal, NamedTuple
import weakref

import torch
from torch import nn

from ..core.events import EventBatch, events_select
from ..core.rng import rng_derive_seed, rng_is_initial_state, rng_make_generator, rng_split
from ..core.types import (
    ChannelContract,
    InterventionSet,
    InterventionSpec,
    LatentState,
    UPSTREAM_TARGET_COUPLING_KEYS,
    intermediate_contract_validation,
    validate_interventions,
)
from ..core.utils import SAMPLES_PREFIX
from .base import Process

if TYPE_CHECKING:
    from ..datasets.hybrid import PrefetchedShardBatch, PrefetchedShardTensor


@dataclass
class ProcessState:
    """Mutable container passed between process ops."""

    batch_size: int
    device: torch.device
    data: dict[str, Any]
    y: dict[str, torch.Tensor]
    meta: dict[str, Any]
    interventions: InterventionSet | None = None
    preloaded_shards: dict[str, PrefetchedShardTensor] | None = None


class ProcessOp(nn.Module):
    """Base class for process graph operations."""

    def _record_seed(self, state: ProcessState, rng: torch.Generator) -> None:
        """Append the current op seed to the trace."""
        trace = state.meta.setdefault("trace_seeds", [])
        trace.append(
            {
                "op": self.__class__.__name__,
                "seed": int(rng.initial_seed()),
            }
        )

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply this op to the process state."""
        raise NotImplementedError


GraphSpec = ProcessOp | list[ProcessOp]


def _has_disqualifying_role_meta(meta: dict[str, Any]) -> bool:
    """Return True if ``meta`` contains provenance that disqualifies structural ``known_future`` roles."""
    disq_keys = (
        *UPSTREAM_TARGET_COUPLING_KEYS,
        "covariate_effects",
        "covariate_roles",
        "shard_provenance",
    )
    if meta.get("_has_disqualifying_role_meta") is True:
        return True
    for key in disq_keys:
        if key in meta:
            return True
    uck = meta.get("_upstream_coupling_keys")
    if isinstance(uck, (list, tuple, set)) and len(uck) > 0:
        return True
    cd = meta.get("causal_dag")
    if isinstance(cd, dict) and cd.get("composed_over_prior_dag") is True:
        return True
    packed = meta.get("packed_mixtures")
    if isinstance(packed, dict):
        for entry in packed.values():
            if not isinstance(entry, dict):
                continue
            fm = entry.get("family_meta")
            if isinstance(fm, dict):
                for payload in fm.values():
                    if isinstance(payload, dict) and _has_disqualifying_role_meta(payload):
                        return True
    return False


def _has_anticipatory_effects_meta(meta: dict[str, Any]) -> bool:
    """Return True if ``meta`` records any active upstream anticipatory covariate edge."""
    if meta.get("_has_anticipatory_effects") is True:
        return True
    ce = meta.get("covariate_effects")
    if isinstance(ce, dict) and isinstance(ce.get("anticipatory_target_mask"), torch.Tensor):
        if bool(ce["anticipatory_target_mask"].any().item()):
            return True
    cd = meta.get("causal_dag")
    if isinstance(cd, dict) and isinstance(cd.get("anticipatory_target_mask"), torch.Tensor):
        if bool(cd["anticipatory_target_mask"].any().item()):
            return True
    packed = meta.get("packed_mixtures")
    if isinstance(packed, dict):
        for entry in packed.values():
            if not isinstance(entry, dict):
                continue
            fm = entry.get("family_meta")
            if isinstance(fm, dict):
                for payload in fm.values():
                    if isinstance(payload, dict) and _has_anticipatory_effects_meta(payload):
                        return True
    return False


def _has_disabled_dag_digest_meta(meta: dict[str, Any]) -> bool:
    """Return True if any upstream ``CausalLaggedSCMNode`` disabled provenance digests."""
    if meta.get("_has_disabled_dag_digest") is True:
        return True
    cd = meta.get("causal_dag")
    if isinstance(cd, dict) and cd.get("compute_provenance_digest") is False:
        return True
    packed = meta.get("packed_mixtures")
    if isinstance(packed, dict):
        for entry in packed.values():
            if not isinstance(entry, dict):
                continue
            fm = entry.get("family_meta")
            if isinstance(fm, dict):
                for payload in fm.values():
                    if isinstance(payload, dict) and _has_disabled_dag_digest_meta(payload):
                        return True
    return False


_INTERNAL_MASK_OWNER_KEYS: dict[str, str] = {
    "_covariate_exact_mask": "_covariate_exact_mask_out_key",
    "_covariate_exempt_always_mask": "_covariate_exempt_always_mask_out_key",
    "_calendar_exempt_cov_mask": "_calendar_exempt_cov_mask_out_key",
}
_INTERNAL_MASK_DATA_KEYS: tuple[str, ...] = tuple(_INTERNAL_MASK_OWNER_KEYS.keys())


def _evict_forecast_meta(
    meta: dict[str, Any],
    out_key: str,
    *,
    tombstone_covariate_meta: bool = False,
) -> None:
    """Evict per-key forecast/calendar exactness metadata without erasing structural causal roles."""
    raw_fx = meta.get("_effects_forecast_meta_by_key")
    if isinstance(raw_fx, dict) and out_key in raw_fx:
        fx_map = dict(raw_fx)
        fx_map.pop(out_key, None)
        meta["_effects_forecast_meta_by_key"] = fx_map
    raw_fn = meta.get("_forecast_noised_mask_by_key")
    if isinstance(raw_fn, dict) and out_key in raw_fn:
        fn_map = dict(raw_fn)
        fn_map.pop(out_key, None)
        meta["_forecast_noised_mask_by_key"] = fn_map
    raw_cal = meta.get("_calendar_exempt_cov_mask_by_key")
    if isinstance(raw_cal, dict) and out_key in raw_cal:
        cal_map = dict(raw_cal)
        if tombstone_covariate_meta:
            cal_map[out_key] = None
        else:
            cal_map.pop(out_key, None)
        meta["_calendar_exempt_cov_mask_by_key"] = cal_map
    elif tombstone_covariate_meta:
        cal_map = dict(raw_cal) if isinstance(raw_cal, dict) else {}
        cal_map[out_key] = None
        meta["_calendar_exempt_cov_mask_by_key"] = cal_map
    # Mark exactness evicted so standalone CovariateForecastNode cannot reuse pre-coupling exactness,
    # while structural roles (proxy/decoy/consequence/indirect) remain intact for CovariateEffectsNode (H3, M3).
    ev_keys = set(meta.get("_forecast_exact_evicted_keys", ()))
    ev_keys.add(out_key)
    meta["_forecast_exact_evicted_keys"] = sorted(ev_keys)
    raw_ev_r = meta.get("_forecast_exact_evicted_rows_by_key")
    if isinstance(raw_ev_r, dict) and out_key in raw_ev_r:
        ev_r_map = dict(raw_ev_r)
        ev_r_map.pop(out_key, None)
        meta["_forecast_exact_evicted_rows_by_key"] = ev_r_map
    for owner_key in _INTERNAL_MASK_OWNER_KEYS.values():
        if meta.get(owner_key) == out_key:
            meta[owner_key] = "__stale__"


def _preserve_parent_fx_map_refs(merged_meta: dict[str, Any], parent_meta: dict[str, Any]) -> None:
    """Keep object identity of untouched per-key forecast/calendar/role entries across nested wrappers (L1)."""
    for map_key in (
        "_effects_forecast_meta_by_key",
        "_calendar_exempt_cov_mask_by_key",
        "_forecast_noised_mask_by_key",
        "_covariate_link_state_by_key",
        "_covariate_driver_meta_by_key",
        "_covariate_roles_by_key",
        "_forecast_exact_evicted_rows_by_key",
        "_fq_kf_authority_by_contract",
    ):
        raw_p = parent_meta.get(map_key)
        if isinstance(raw_p, dict):
            merged_meta[map_key] = dict(raw_p)


_STRUCTURAL_ROLE_KEYS: tuple[str, ...] = (
    "genuine_indices",
    "proxy_indices",
    "consequence_indices",
    "indirect_indices",
    "decoy_indices",
    "calendar_indices",
    "matched_decoy_pairs",
    "unmatched_decoy_channels",
    "indirect_specs",
    "indirect_edges",
    "roles",
    "role_names",
)


def _has_tensor(val: Any) -> bool:
    if isinstance(val, torch.Tensor):
        return True
    if isinstance(val, dict):
        return any(_has_tensor(v) for v in val.values())
    if isinstance(val, (list, tuple)):
        return any(_has_tensor(v) for v in val)
    return False


def _has_non_calendar_special_roles(entry: dict[str, Any]) -> bool:
    return bool(
        entry.get("proxy_indices")
        or entry.get("consequence_indices")
        or entry.get("indirect_indices")
        or entry.get("decoy_indices")
    )


def _cov_meta_structural_sig(entry: dict[str, Any]) -> tuple[Any, ...]:
    items: list[Any] = []
    for k in _STRUCTURAL_ROLE_KEYS:
        if k in entry:
            v = entry[k]
            if k in ("indirect_specs", "indirect_edges") and isinstance(v, list):
                items.append(
                    (
                        k,
                        tuple(
                            (int(sp.get("src", -1)), int(sp.get("dst", -1)))
                            for sp in v
                            if isinstance(sp, dict)
                        ),
                    )
                )
            elif _has_tensor(v):
                continue
            elif isinstance(v, list):
                items.append(
                    (
                        k,
                        tuple(
                            tuple(sorted(x.items())) if isinstance(x, dict) else x
                            for x in v
                        ),
                    )
                )
            elif isinstance(v, dict):
                items.append((k, tuple(sorted(v.items()))))
            else:
                items.append((k, v))
    return tuple(items)


def _assemble_indirect_specs_packed(
    out_key: str,
    field: str,
    entries: list[tuple[torch.Tensor, dict[str, Any]]],
    *,
    batch_size: int,
    device: torch.device,
    inv_perm: torch.Tensor | None,
) -> list[dict[str, Any]] | None:
    lists = [d.get(field) for _, d in entries]
    if not all(isinstance(lst, list) for lst in lists):
        return None
    n = len(lists[0])
    if any(len(lst) != n for lst in lists):
        return None
    out: list[dict[str, Any]] = []
    for i in range(n):
        sps = [lst[i] for lst in lists]
        if not all(isinstance(sp, dict) for sp in sps):
            return None
        sp_out: dict[str, Any] = {}
        for sk in sps[0].keys():
            svals = [sp.get(sk) for sp in sps]
            if all(isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == int(r_idx.shape[0]) for (r_idx, _), v in zip(entries, svals, strict=True)):
                if len({tuple(v.shape[1:]) for v in svals}) == 1:
                    sp_out[sk] = _assemble_packed_values(
                        f"_cm_{out_key}:{field}_{i}_{sk}",
                        [(r_idx, v) for (r_idx, _), v in zip(entries, svals, strict=True)],
                        batch_size=batch_size,
                        device=device,
                        tensor_only=True,
                        inv_perm=inv_perm,
                    )
            elif not any(_has_tensor(v) for v in svals) and all(v == svals[0] for v in svals):
                sp_out[sk] = svals[0]
        out.append(sp_out)
    return out


def _has_incompatible_optional_struct_tensors(dicts: list[dict[str, Any]]) -> str | None:
    for ck in ("consequence_lags", "consequence_weights", "proxy_target_weights"):
        is_t = [isinstance(d.get(ck), torch.Tensor) for d in dicts]
        if any(is_t) and not all(is_t):
            return f"mixed initialized and deferred '{ck}' metadata"
        if all(is_t) and len({tuple(d[ck].shape[1:]) for d in dicts}) != 1:
            return f"incompatible '{ck}' shapes {[tuple(d[ck].shape) for d in dicts]}"
    for ck in ("consequence_base", "confounder_u", "consequence_lag_bounds", "consequence_weight_bounds"):
        ts = [d[ck] for d in dicts if isinstance(d.get(ck), torch.Tensor)]
        if len(ts) == len(dicts) and ts and len({tuple(t.shape[1:]) for t in ts}) != 1:
            return f"incompatible '{ck}' shapes {[tuple(t.shape) for t in ts]}"
    return None


def _assemble_cov_meta_dict(
    out_key: str,
    entries: list[tuple[torch.Tensor, dict[str, Any]]],
    *,
    batch_size: int,
    device: torch.device,
    inv_perm: torch.Tensor | None,
    check_optional_struct: bool = True,
    allow_defer_incompatible: bool = False,
) -> dict[str, Any] | None:
    """Assemble per-key covariate metadata dicts row-wise across packed families (H2 / M2 / H1)."""
    if not entries:
        return None
    dicts = [d for _, d in entries]
    if len(dicts) == 1 and int(entries[0][0].shape[0]) == batch_size and inv_perm is None:
        out = dict(dicts[0])
        out["out_key"] = out_key
        return out
    sigs = {_cov_meta_structural_sig(d) for d in dicts}
    if len(sigs) != 1:
        return None
    if check_optional_struct:
        incomp_reason = _has_incompatible_optional_struct_tensors(dicts)
        if incomp_reason is not None:
            if allow_defer_incompatible:
                return {"__incompatible_roles__": True, "out_key": out_key}
            raise ValueError(f"Cannot merge {incomp_reason} for '{out_key}'.")
    first = dicts[0]
    merged: dict[str, Any] = {"out_key": out_key}
    has_fam_ids = all(isinstance(d.get("driver_family_ids"), torch.Tensor) and d["driver_family_ids"].ndim == 2 for d in dicts)
    fam_ws = {int(d["driver_family_ids"].shape[1]) for d in dicts} if has_fam_ids else set()
    union_names, fid_remap = _build_family_vocab_union(dicts) if (has_fam_ids and len(fam_ws) == 1) else ([], {})
    for field in first.keys():
        if field in ("out_key", "source_id"):
            continue
        vals = [d.get(field) for d in dicts]
        if field == "driver_family_names" and has_fam_ids and len(fam_ws) == 1:
            merged[field] = union_names
        elif field == "driver_family_ids" and has_fam_ids and len(fam_ws) == 1:
            merged[field] = _assemble_packed_values(
                f"_cm_{out_key}:{field}",
                [
                    (
                        r_idx,
                        _remap_family_ids(
                            d["driver_family_ids"],
                            tuple(d.get("driver_family_names", ())),
                            fid_remap,
                        ),
                    )
                    for r_idx, d in entries
                ],
                batch_size=batch_size,
                device=device,
                tensor_only=True,
                inv_perm=inv_perm,
            )
        elif field in ("indirect_specs", "indirect_edges"):
            asm_ind = _assemble_indirect_specs_packed(
                out_key, field, entries, batch_size=batch_size, device=device, inv_perm=inv_perm
            )
            if asm_ind is not None:
                merged[field] = asm_ind
        elif all(isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == int(r_idx.shape[0]) for (r_idx, _), v in zip(entries, vals, strict=True)):
            trail_shapes = {tuple(v.shape[1:]) for v in vals}
            if len(trail_shapes) == 1:
                merged[field] = _assemble_packed_values(
                    f"_cm_{out_key}:{field}",
                    [(r_idx, v) for (r_idx, _), v in zip(entries, vals, strict=True)],
                    batch_size=batch_size,
                    device=device,
                    tensor_only=True,
                    inv_perm=inv_perm,
                )
        elif field == "intermediate_base" and all(isinstance(v, dict) for v in vals):
            key_sets = {frozenset(v.keys()) for v in vals}
            if len(key_sets) == 1:
                ib_out: dict[Any, Any] = {}
                for ib_k in first["intermediate_base"]:
                    ib_vals = [v[ib_k] for v in vals]
                    if all(isinstance(t, torch.Tensor) and t.ndim >= 1 and int(t.shape[0]) == int(r_idx.shape[0]) for (r_idx, _), t in zip(entries, ib_vals, strict=True)):
                        if len({tuple(t.shape[1:]) for t in ib_vals}) == 1:
                            ib_out[ib_k] = _assemble_packed_values(
                                f"_cm_{out_key}:ib_{ib_k}",
                                [(r_idx, t) for (r_idx, _), t in zip(entries, ib_vals, strict=True)],
                                batch_size=batch_size,
                                device=device,
                                tensor_only=True,
                                inv_perm=inv_perm,
                            )
                merged[field] = ib_out
        elif field in ("indirect_max_lag", "consequence_max_lag", "cat_max_classes") and all(
            isinstance(v, int) and not isinstance(v, bool) for v in vals
        ):
            merged[field] = max(int(v) for v in vals)
        elif not any(_has_tensor(v) for v in vals) and all(v == vals[0] for v in vals):
            merged[field] = vals[0]
    return merged


def _build_family_vocab_union(entries: list[dict[str, Any]]) -> tuple[list[str], dict[tuple[str, ...], list[int]]]:
    """Build a unified driver family name vocabulary and per-vocab ID remapping tables."""
    union_names: list[str] = []
    for e in entries:
        for name in e.get("driver_family_names", ()):
            if name not in union_names:
                union_names.append(name)
    remap: dict[tuple[str, ...], list[int]] = {}
    for e in entries:
        names = tuple(e.get("driver_family_names", ()))
        if names not in remap:
            remap[names] = [union_names.index(n) for n in names]
    return union_names, remap


def _remap_family_ids(
    ids: torch.Tensor,
    names: tuple[str, ...],
    remap: dict[tuple[str, ...], list[int]],
) -> torch.Tensor:
    table = remap.get(names)
    if not table or table == list(range(len(table))):
        return ids
    lut = torch.tensor(table, dtype=ids.dtype, device=ids.device)
    valid = (ids >= 0) & (ids < len(table))
    safe = ids.clamp(0, len(table) - 1)
    return torch.where(valid, lut[safe], torch.full_like(ids, -1))


def _propagate_signal_lineage(
    meta: dict[str, Any],
    *,
    in_key: str,
    out_key: str,
    carry_forecast_meta: bool = False,
    data: dict[str, Any] | None = None,
    contract_out_key: str | None = None,
    incoming_signal: torch.Tensor | None = None,
) -> None:
    """Propagate source-identity token sets and record cross-key edges across ``in_key -> out_key``."""
    if out_key == in_key:
        if not carry_forecast_meta:
            _evict_forecast_meta(meta, out_key, tombstone_covariate_meta=True)
        return
    if not carry_forecast_meta or data is not None:
        invalidate_fq_if_owner(
            meta,
            out_key,
            data=data,
            contract_out_key=contract_out_key,
            incoming_signal=incoming_signal,
        )
    raw_src = meta.get("_signal_source_id")
    src_map: dict[str, int] = dict(raw_src) if isinstance(raw_src, dict) else {}
    raw_toks = meta.get("_signal_source_tokens")
    tok_map: dict[str, list[tuple[Any, ...]]] = (
        {k: list(v) for k, v in raw_toks.items()} if isinstance(raw_toks, dict) else {}
    )
    in_tokens = list(tok_map.get(in_key, []))
    if not in_tokens:
        if in_key in src_map:
            in_tokens = [("id", int(src_map[in_key]))]
        else:
            raw_next = meta.get("_next_signal_source_id")
            next_id = (
                int(raw_next) if isinstance(raw_next, int) and not isinstance(raw_next, bool) else 0
            ) + 1
            meta["_next_signal_source_id"] = next_id
            in_tokens = [("id", next_id)]
            src_map[in_key] = next_id
        tok_map[in_key] = in_tokens
    merged_out = sorted(set(in_tokens))
    tok_map[out_key] = merged_out
    meta["_signal_source_tokens"] = tok_map
    if len(merged_out) == 1 and merged_out[0][0] == "id":
        src_map[out_key] = int(merged_out[0][1])
    elif in_key in src_map:
        src_map[out_key] = int(src_map[in_key])
    meta["_signal_source_id"] = src_map
    raw_edges = meta.get("_cross_key_edges")
    edges: list[tuple[str, str]] = list(raw_edges) if isinstance(raw_edges, list) else []
    edge = (in_key, out_key)
    if edge not in edges:
        edges.append(edge)
    meta["_cross_key_edges"] = edges
    meta["_has_cross_key_coupling"] = True
    # Carry forward forecast/calendar/covariate-role metadata strictly on value-preserving renames,
    # and evict/tombstone stale metadata at out_key whenever the transform modifies values (M38, M47, H1, M3).
    raw_fx = meta.get("_effects_forecast_meta_by_key")
    if isinstance(raw_fx, dict):
        fx_map = dict(raw_fx)
        if carry_forecast_meta and in_key in fx_map and isinstance(fx_map[in_key], dict):
            fx_copy = dict(fx_map[in_key])
            fx_copy["out_key"] = out_key
            fx_copy["source_tokens"] = list(merged_out)
            if len(merged_out) == 1 and merged_out[0][0] == "id":
                fx_copy["source_id"] = int(merged_out[0][1])
            else:
                fx_copy.pop("source_id", None)
            fx_map[out_key] = fx_copy
            meta["_effects_forecast_meta_by_key"] = fx_map
        else:
            _evict_forecast_meta(meta, out_key, tombstone_covariate_meta=not carry_forecast_meta)
    elif not carry_forecast_meta:
        _evict_forecast_meta(meta, out_key, tombstone_covariate_meta=True)
    raw_fn = meta.get("_forecast_noised_mask_by_key")
    if isinstance(raw_fn, dict):
        fn_map = dict(raw_fn)
        if carry_forecast_meta and in_key in fn_map and isinstance(fn_map[in_key], dict):
            fn_copy = dict(fn_map[in_key])
            fn_copy["source_tokens"] = list(merged_out)
            fn_map[out_key] = fn_copy
        else:
            fn_map.pop(out_key, None)
        meta["_forecast_noised_mask_by_key"] = fn_map
    raw_cal = meta.get("_calendar_exempt_cov_mask_by_key")
    if isinstance(raw_cal, dict):
        cal_map = dict(raw_cal)
        if carry_forecast_meta and in_key in cal_map and cal_map[in_key] is not None:
            cal_map[out_key] = cal_map[in_key]
            meta["_calendar_exempt_cov_mask_by_key"] = cal_map
        elif carry_forecast_meta:
            cal_map.pop(out_key, None)
            meta["_calendar_exempt_cov_mask_by_key"] = cal_map
            if meta.get("_calendar_exempt_cov_mask_out_key") == out_key:
                meta["_calendar_exempt_cov_mask_out_key"] = "__stale__"
    # Propagate structural covariate roles independently of forecast exactness so cross-key
    # couplings (e.g. SCM(covariates -> c2)) preserve decoy/proxy/consequence roles while
    # clearing exactness (Codex H3 / Claude M2).
    for cov_map_key, tombstone in (
        ("_covariate_link_state_by_key", None),
        ("_covariate_driver_meta_by_key", {}),
        ("_covariate_roles_by_key", {}),
    ):
        raw_cm = meta.get(cov_map_key)
        if not isinstance(raw_cm, dict):
            continue
        if in_key in raw_cm:
            cm_copy = dict(raw_cm)
            entry_cm = raw_cm[in_key]
            if isinstance(entry_cm, dict) and entry_cm:
                e_copy = dict(entry_cm)
                e_copy["out_key"] = out_key
                if len(merged_out) == 1 and merged_out[0][0] == "id":
                    e_copy["source_id"] = int(merged_out[0][1])
                else:
                    e_copy.pop("source_id", None)
                if not carry_forecast_meta and isinstance(e_copy.get("exact_mask"), torch.Tensor):
                    e_copy["exact_mask"] = torch.zeros_like(e_copy["exact_mask"])
                cm_copy[out_key] = e_copy
            else:
                cm_copy[out_key] = entry_cm
            meta[cov_map_key] = cm_copy
        elif out_key in raw_cm:
            cm_copy = dict(raw_cm)
            cm_copy[out_key] = tombstone
            meta[cov_map_key] = cm_copy
    src_fq = meta.get("fluid_queue_coupled")
    if isinstance(src_fq, dict):
        fq_owner = src_fq.get("out_key") or "latent"
        in_src_ok = (
            not src_fq.get("__stale__")
            and "source_id" in src_fq
            and in_key in src_map
            and int(src_fq["source_id"]) == int(src_map[in_key])
            and isinstance(src_fq.get("_fq_row_sha256"), torch.Tensor)
        )
        if src_fq.get("out_key") in (None, in_key):
            if carry_forecast_meta and in_src_ok:
                fq_cp = dict(src_fq)
                fq_cp["out_key"] = out_key
                if out_key in src_map:
                    fq_cp["source_id"] = int(src_map[out_key])
                else:
                    fq_cp.pop("source_id", None)
                meta["fluid_queue_coupled"] = fq_cp
            else:
                meta["fluid_queue_coupled"] = {"__stale__": True, "out_key": out_key}
        elif fq_owner == out_key:
            meta["fluid_queue_coupled"] = {"__stale__": True, "out_key": out_key}
    if carry_forecast_meta:
        ev_in = set(meta.get("_forecast_exact_evicted_keys", ()))
        if in_key in ev_in:
            ev_in.add(out_key)
        elif out_key in ev_in:
            ev_in.discard(out_key)
        if ev_in or "_forecast_exact_evicted_keys" in meta:
            meta["_forecast_exact_evicted_keys"] = sorted(ev_in)
        raw_ev_r = meta.get("_forecast_exact_evicted_rows_by_key")
        if isinstance(raw_ev_r, dict) and (in_key in raw_ev_r or out_key in raw_ev_r):
            ev_r_cp = dict(raw_ev_r)
            if in_key in raw_ev_r:
                ev_r_cp[out_key] = raw_ev_r[in_key]
            else:
                ev_r_cp.pop(out_key, None)
            meta["_forecast_exact_evicted_rows_by_key"] = ev_r_cp


def _propagate_role_firewall_meta(
    dst_meta: dict[str, Any],
    src_meta: dict[str, Any],
    *,
    parent_meta: dict[str, Any] | None = None,
    key_prefix: str = "",
    parent_data_keys: set[str] | None = None,
    propagate_fx_meta: bool = True,
    fx_before: dict[str, Any] | None = None,
    cal_before: dict[str, Any] | None = None,
    fn_before: dict[str, Any] | None = None,
    ls_before: dict[str, Any] | None = None,
    dm_before: dict[str, Any] | None = None,
    rm_before: dict[str, Any] | None = None,
    auth_before: dict[str, Any] | None = None,
) -> None:
    """Propagate scalar crop, history, lineage, disqualifying role, and anticipation flags."""
    if src_meta.get("_history_cropped") is True and (
        parent_meta is None or parent_meta.get("_history_cropped") is not True
    ):
        dst_meta["_history_cropped"] = True
    src_req = _collect_required_history_len(src_meta)
    parent_req = _collect_required_history_len(parent_meta) if parent_meta is not None else 0
    if src_req > parent_req:
        _record_required_history_len(dst_meta, src_req)

    # Propagate cumulative spectral FIR history budget across PackedMixtureNode/Parallel/Scope/Switch (R3).
    src_spec_req = _collect_spectral_required_history_len(src_meta)
    parent_spec_req = (
        _collect_spectral_required_history_len(parent_meta) if parent_meta is not None else 0
    )
    if src_spec_req > parent_spec_req:
        dst_spec_raw = dst_meta.get("_spectral_required_history_len", 0)
        dst_spec_int = (
            dst_spec_raw if (isinstance(dst_spec_raw, int) and not isinstance(dst_spec_raw, bool)) else 0
        )
        if src_spec_req > dst_spec_int:
            dst_meta["_spectral_required_history_len"] = src_spec_req

    # Propagate raw I/Q representation marker so PostCouplingRolePlanner never splits I/Q pairs.
    if _has_iq_representation_meta(src_meta) and (
        parent_meta is None or not _has_iq_representation_meta(parent_meta)
    ):
        dst_meta["_rf_representation"] = "iq"

    # Propagate conservative scalar max occupied baseband frequency across Switch/Parallel/Scope/PackedMixtureNode.
    src_max_f = src_meta.get("_rf_max_occupied_freq")
    if isinstance(src_max_f, (int, float)) and not isinstance(src_max_f, bool):
        dst_max_f = dst_meta.get("_rf_max_occupied_freq")
        prev_f = (
            float(dst_max_f)
            if isinstance(dst_max_f, (int, float)) and not isinstance(dst_max_f, bool)
            else 0.0
        )
        if float(src_max_f) > prev_f:
            dst_meta["_rf_max_occupied_freq"] = float(src_max_f)

    # Propagate source-identity counter, per-key token sets, and single-source IDs (M33, L31, Seat 1 M1).
    src_next = src_meta.get("_next_signal_source_id")
    if isinstance(src_next, int) and not isinstance(src_next, bool):
        dst_next = dst_meta.get("_next_signal_source_id")
        if not isinstance(dst_next, int) or isinstance(dst_next, bool) or src_next > dst_next:
            dst_meta["_next_signal_source_id"] = src_next
    par_toks = parent_meta.get("_signal_source_tokens") if (parent_meta is not None and isinstance(parent_meta.get("_signal_source_tokens"), dict)) else {}
    par_ids = parent_meta.get("_signal_source_id") if (parent_meta is not None and isinstance(parent_meta.get("_signal_source_id"), dict)) else {}

    def _map_key(k: str) -> str:
        if not key_prefix:
            return k
        if parent_data_keys is not None:
            return f"{key_prefix}.{k}" if k not in parent_data_keys else k
        return f"{key_prefix}.{k}" if (k not in par_toks and k not in par_ids) else k

    src_toks = src_meta.get("_signal_source_tokens")
    if isinstance(src_toks, dict) and src_toks:
        dst_toks = dict(dst_meta.get("_signal_source_tokens", {})) if isinstance(dst_meta.get("_signal_source_tokens"), dict) else {}
        for k, v in src_toks.items():
            if not isinstance(v, (list, tuple, set)):
                continue
            v_sorted = sorted(set(v))
            if par_toks.get(k) != v_sorted:
                out_k = _map_key(k)
                existing = set(dst_toks.get(out_k, ()))
                dst_toks[out_k] = sorted(existing | set(v_sorted))
        dst_meta["_signal_source_tokens"] = dst_toks
    src_ids = src_meta.get("_signal_source_id")
    if isinstance(src_ids, dict) and src_ids:
        dst_ids = dict(dst_meta.get("_signal_source_id", {})) if isinstance(dst_meta.get("_signal_source_id"), dict) else {}
        for k, v in src_ids.items():
            if par_ids.get(k) != v:
                out_k = _map_key(k)
                dst_ids[out_k] = v
        dst_meta["_signal_source_id"] = dst_ids
    if propagate_fx_meta:
        src_fx = src_meta.get("_effects_forecast_meta_by_key")
        par_fx = (
            fx_before
            if fx_before is not None
            else (
                parent_meta.get("_effects_forecast_meta_by_key")
                if (parent_meta is not None and isinstance(parent_meta.get("_effects_forecast_meta_by_key"), dict))
                else {}
            )
        )
        if isinstance(src_fx, dict) and src_fx:
            dst_fx = dict(dst_meta.get("_effects_forecast_meta_by_key", {})) if isinstance(dst_meta.get("_effects_forecast_meta_by_key"), dict) else {}
            for k, v in src_fx.items():
                if par_fx.get(k) is not v and isinstance(v, dict):
                    out_k = _map_key(k)
                    v_copy = dict(v)
                    v_copy["out_key"] = out_k
                    dst_fx[out_k] = v_copy
            dst_meta["_effects_forecast_meta_by_key"] = dst_fx
        src_cal = src_meta.get("_calendar_exempt_cov_mask_by_key")
        par_cal = (
            cal_before
            if cal_before is not None
            else (
                parent_meta.get("_calendar_exempt_cov_mask_by_key")
                if (parent_meta is not None and isinstance(parent_meta.get("_calendar_exempt_cov_mask_by_key"), dict))
                else {}
            )
        )
        if isinstance(src_cal, dict) and src_cal:
            dst_cal = dict(dst_meta.get("_calendar_exempt_cov_mask_by_key", {})) if isinstance(dst_meta.get("_calendar_exempt_cov_mask_by_key"), dict) else {}
            for k, v in src_cal.items():
                if par_cal.get(k) is not v:
                    dst_cal[_map_key(k)] = v
            dst_meta["_calendar_exempt_cov_mask_by_key"] = dst_cal
        src_fn = src_meta.get("_forecast_noised_mask_by_key")
        par_fn = (
            fn_before
            if fn_before is not None
            else (
                parent_meta.get("_forecast_noised_mask_by_key")
                if (parent_meta is not None and isinstance(parent_meta.get("_forecast_noised_mask_by_key"), dict))
                else {}
            )
        )
        if isinstance(src_fn, dict) and src_fn:
            dst_fn = dict(dst_meta.get("_forecast_noised_mask_by_key", {})) if isinstance(dst_meta.get("_forecast_noised_mask_by_key"), dict) else {}
            for k, v in src_fn.items():
                if par_fn.get(k) is not v:
                    dst_fn[_map_key(k)] = v
            dst_meta["_forecast_noised_mask_by_key"] = dst_fn
        for cov_mk, bef_m in (
            ("_covariate_link_state_by_key", ls_before),
            ("_covariate_driver_meta_by_key", dm_before),
            ("_covariate_roles_by_key", rm_before),
        ):
            src_cm = src_meta.get(cov_mk)
            par_cm = (
                bef_m
                if bef_m is not None
                else (
                    parent_meta.get(cov_mk)
                    if (parent_meta is not None and isinstance(parent_meta.get(cov_mk), dict))
                    else {}
                )
            )
            if isinstance(src_cm, dict) and src_cm:
                dst_cm = dict(dst_meta.get(cov_mk, {})) if isinstance(dst_meta.get(cov_mk), dict) else {}
                for k, v in src_cm.items():
                    if par_cm.get(k) is not v:
                        out_k = _map_key(k)
                        if isinstance(v, dict) and v:
                            v_copy = dict(v)
                            v_copy["out_key"] = out_k
                            dst_cm[out_k] = v_copy
                        else:
                            dst_cm[out_k] = v
                dst_meta[cov_mk] = dst_cm
        src_auth = src_meta.get("_fq_kf_authority_by_contract")
        par_auth = (
            auth_before
            if auth_before is not None
            else (
                parent_meta.get("_fq_kf_authority_by_contract")
                if (parent_meta is not None and isinstance(parent_meta.get("_fq_kf_authority_by_contract"), dict))
                else {}
            )
        )
        if isinstance(src_auth, dict) and src_auth:
            dst_auth = (
                dict(dst_meta["_fq_kf_authority_by_contract"])
                if isinstance(dst_meta.get("_fq_kf_authority_by_contract"), dict)
                else {}
            )
            for ck, e in src_auth.items():
                if par_auth.get(ck) is not e and isinstance(e, dict) and isinstance(e.get("signal_key"), str):
                    e_cp = dict(e)
                    e_cp["signal_key"] = _map_key(e["signal_key"])
                    dst_auth[_map_key(ck)] = e_cp
            if dst_auth:
                dst_meta["_fq_kf_authority_by_contract"] = dst_auth
    src_ev = set(src_meta.get("_forecast_exact_evicted_keys", ()))
    par_ev = set(parent_meta.get("_forecast_exact_evicted_keys", ())) if parent_meta is not None else set()
    added_ev = src_ev - par_ev
    if added_ev:
        dst_ev = set(dst_meta.get("_forecast_exact_evicted_keys", ()))
        src_ev_rows = src_meta.get("_forecast_exact_evicted_rows_by_key")
        dst_ev_rows = (
            dict(dst_meta["_forecast_exact_evicted_rows_by_key"])
            if isinstance(dst_meta.get("_forecast_exact_evicted_rows_by_key"), dict)
            else {}
        )
        ev_rows_touched = False
        for ek in added_ev:
            mapped_ek = _map_key(ek)
            dst_ev.add(mapped_ek)
            if isinstance(src_ev_rows, dict) and ek in src_ev_rows:
                dst_ev_rows[mapped_ek] = src_ev_rows[ek]
                ev_rows_touched = True
            elif mapped_ek in dst_ev_rows:
                dst_ev_rows.pop(mapped_ek, None)
                ev_rows_touched = True
        dst_meta["_forecast_exact_evicted_keys"] = sorted(dst_ev)
        if ev_rows_touched:
            dst_meta["_forecast_exact_evicted_rows_by_key"] = dst_ev_rows
    if src_meta.get("_has_cross_key_coupling") is True:
        dst_meta["_has_cross_key_coupling"] = True
    src_edges = src_meta.get("_cross_key_edges")
    if isinstance(src_edges, list) and src_edges:
        par_edges = parent_meta.get("_cross_key_edges") if parent_meta is not None else None
        par_edge_set = set(par_edges) if isinstance(par_edges, list) else set()
        merged_edges = list(dst_meta.get("_cross_key_edges", [])) if isinstance(dst_meta.get("_cross_key_edges"), list) else []
        for edge in src_edges:
            if isinstance(edge, tuple) and len(edge) == 2:
                e_in, e_out = edge
                mapped_edge = (_map_key(e_in), _map_key(e_out))
            else:
                mapped_edge = edge
            if mapped_edge not in merged_edges:
                merged_edges.append(mapped_edge)
        dst_meta["_cross_key_edges"] = merged_edges
        has_new_edge = any(e not in par_edge_set for e in src_edges)
    else:
        has_new_edge = False

    if parent_meta is None:
        if _has_disqualifying_role_meta(src_meta):
            dst_meta["_has_disqualifying_role_meta"] = True
        if _has_anticipatory_effects_meta(src_meta):
            dst_meta["_has_anticipatory_effects"] = True
        if _has_disabled_dag_digest_meta(src_meta):
            dst_meta["_has_disabled_dag_digest"] = True
        return

    disq_keys = (
        *UPSTREAM_TARGET_COUPLING_KEYS,
        "covariate_effects",
        "covariate_roles",
        "shard_provenance",
    )
    added_disq = (
        (
            src_meta.get("_has_disqualifying_role_meta") is True
            and parent_meta.get("_has_disqualifying_role_meta") is not True
        )
        or (
            src_meta.get("_has_cross_key_coupling") is True
            and parent_meta.get("_has_cross_key_coupling") is not True
        )
        or has_new_edge
        or any(k in src_meta and k not in parent_meta for k in disq_keys)
        or any(
            k not in set(parent_meta.get("_upstream_coupling_keys", []))
            for k in src_meta.get("_upstream_coupling_keys", [])
        )
    )
    if not added_disq:
        src_cd = src_meta.get("causal_dag")
        par_cd = parent_meta.get("causal_dag")
        if isinstance(src_cd, dict) and src_cd is not par_cd:
            src_keys = src_cd.get("all_out_keys")
            if not isinstance(src_keys, list):
                src_keys = [src_cd["out_key"]] if src_cd.get("out_key") is not None else []
            par_keys = par_cd.get("all_out_keys") if isinstance(par_cd, dict) else None
            if not isinstance(par_keys, list):
                par_keys = (
                    [par_cd["out_key"]]
                    if (isinstance(par_cd, dict) and par_cd.get("out_key") is not None)
                    else []
                )
            if (
                (
                    src_cd.get("composed_over_prior_dag") is True
                    and not (
                        isinstance(par_cd, dict) and par_cd.get("composed_over_prior_dag") is True
                    )
                )
                or len(src_keys) > len(par_keys)
                or src_keys != par_keys
            ):
                added_disq = True
    if not added_disq:
        src_pm = src_meta.get("packed_mixtures")
        par_pm = parent_meta.get("packed_mixtures")
        par_pm_keys = set(par_pm.keys()) if isinstance(par_pm, dict) else set()
        if isinstance(src_pm, dict):
            new_pm = {k: v for k, v in src_pm.items() if k not in par_pm_keys}
            if new_pm and _has_disqualifying_role_meta({"packed_mixtures": new_pm}):
                added_disq = True
    if added_disq:
        dst_meta["_has_disqualifying_role_meta"] = True
    if _has_disabled_dag_digest_meta(src_meta):
        dst_meta["_has_disabled_dag_digest"] = True

    added_ant = (
        src_meta.get("_has_anticipatory_effects") is True
        and parent_meta.get("_has_anticipatory_effects") is not True
    )
    if not added_ant:
        src_ce = src_meta.get("covariate_effects")
        par_ce = parent_meta.get("covariate_effects")
        if isinstance(src_ce, dict) and src_ce is not par_ce:
            sm = src_ce.get("anticipatory_target_mask")
            pm = par_ce.get("anticipatory_target_mask") if isinstance(par_ce, dict) else None
            if (
                isinstance(sm, torch.Tensor)
                and bool(sm.any().item())
                and not (isinstance(pm, torch.Tensor) and torch.equal(sm, pm))
            ):
                added_ant = True
    if not added_ant:
        src_cd = src_meta.get("causal_dag")
        par_cd = parent_meta.get("causal_dag")
        if isinstance(src_cd, dict) and src_cd is not par_cd:
            sm = src_cd.get("anticipatory_target_mask")
            pm = par_cd.get("anticipatory_target_mask") if isinstance(par_cd, dict) else None
            if (
                isinstance(sm, torch.Tensor)
                and bool(sm.any().item())
                and not (isinstance(pm, torch.Tensor) and torch.equal(sm, pm))
            ):
                added_ant = True
    if not added_ant:
        src_pm = src_meta.get("packed_mixtures")
        par_pm = parent_meta.get("packed_mixtures")
        par_pm_keys = set(par_pm.keys()) if isinstance(par_pm, dict) else set()
        if isinstance(src_pm, dict):
            new_pm = {k: v for k, v in src_pm.items() if k not in par_pm_keys}
            if new_pm and _has_anticipatory_effects_meta({"packed_mixtures": new_pm}):
                added_ant = True
    if added_ant:
        dst_meta["_has_anticipatory_effects"] = True


def _resolve_device(device: torch.device | str) -> torch.device:
    """Normalize un-indexed devices (e.g. 'cuda', 'mps', 'cpu:0') to canonical form."""
    return torch.empty(0, device=device).device


def _record_required_history_len(meta: dict[str, Any], history_len: int) -> None:
    """Record the maximum upstream prefix-fitting history length required for leak-free origins."""
    if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len <= 0:
        return
    prev = meta.get("_required_history_len")
    prev_int = prev if (isinstance(prev, int) and not isinstance(prev, bool)) else 0
    if history_len > prev_int:
        meta["_required_history_len"] = history_len


def _collect_spectral_required_history_len(meta: dict[str, Any]) -> int:
    """Recursively collect the maximum upstream cascaded spectral FIR history requirement."""
    req = 0
    raw_req = meta.get("_spectral_required_history_len")
    if isinstance(raw_req, int) and not isinstance(raw_req, bool):
        req = max(req, raw_req)
    packed = meta.get("packed_mixtures")
    if isinstance(packed, dict):
        for entry in packed.values():
            if not isinstance(entry, dict):
                continue
            fm = entry.get("family_meta")
            if isinstance(fm, dict):
                for payload in fm.values():
                    if isinstance(payload, dict):
                        req = max(req, _collect_spectral_required_history_len(payload))
    return req


def _has_iq_representation_meta(meta: dict[str, Any]) -> bool:
    """Recursively detect raw stacked I/Q representation metadata."""
    if meta.get("_rf_representation") == "iq":
        return True
    t1 = meta.get("tier1_params")
    if isinstance(t1, dict):
        for payload in t1.values():
            if isinstance(payload, dict) and payload.get("representation") == "iq":
                return True
    packed = meta.get("packed_mixtures")
    if isinstance(packed, dict):
        for entry in packed.values():
            if not isinstance(entry, dict):
                continue
            fm = entry.get("family_meta")
            if isinstance(fm, dict):
                for payload in fm.values():
                    if isinstance(payload, dict) and _has_iq_representation_meta(payload):
                        return True
    return False


def _collect_required_history_len(meta: dict[str, Any]) -> int:
    """Recursively collect the maximum upstream fitting-history requirement in ``meta``."""
    req = 0
    raw_req = meta.get("_required_history_len")
    if isinstance(raw_req, int) and not isinstance(raw_req, bool):
        req = max(req, raw_req)
    dag_entry = meta.get("causal_dag")
    if isinstance(dag_entry, dict):
        dag_h = dag_entry.get("history_len")
        if isinstance(dag_h, int) and not isinstance(dag_h, bool):
            req = max(req, dag_h)
    packed = meta.get("packed_mixtures")
    if isinstance(packed, dict):
        for entry in packed.values():
            if not isinstance(entry, dict):
                continue
            fm = entry.get("family_meta")
            if isinstance(fm, dict):
                for payload in fm.values():
                    if isinstance(payload, dict):
                        req = max(req, _collect_required_history_len(payload))
    return req


def _normalize_graphspec(graph: GraphSpec) -> ProcessOp:
    """Normalize a graph spec into a concrete ProcessOp."""
    if isinstance(graph, ProcessOp):
        return graph
    if isinstance(graph, list):
        return Seq(graph)
    raise TypeError(f"GraphSpec must be ProcessOp or list[ProcessOp], got {type(graph).__name__}.")


class _ParsedFQ(NamedTuple):
    out_key: str
    obs_names: list[str]
    obs_ids: torch.Tensor
    row_sha256: torch.Tensor
    diag_node_name: str | None
    source_id: int


def _dense_row_bytes(t: torch.Tensor, b: int) -> tuple[memoryview, int]:
    """Return canonical row-major byte view for ``t`` with leading batch dim ``b > 0``."""
    tc = t.detach().contiguous().cpu()
    if tc.ndim >= 1 and tc.stride(-1) != 1:
        tc = torch.empty_like(tc, memory_format=torch.contiguous_format).copy_(tc)
    raw = tc.view(torch.uint8).reshape(b, -1).numpy().tobytes()
    return memoryview(raw), len(raw) // b


def compute_fq_row_sha256(
    signal: torch.Tensor,
    *,
    observable_ids: torch.Tensor | None = None,
    observable_names: Any = None,
) -> torch.Tensor:
    """Compute collision-resistant per-row SHA-256 digests ``[B, 32] uint8`` for queue provenance."""
    if (observable_ids is None) != (observable_names is None):
        raise ValueError("observable_ids and observable_names must be provided together.")
    sig_cpu = signal.detach().contiguous().cpu()
    b = int(sig_cpu.shape[0])
    if observable_ids is not None and int(observable_ids.shape[0]) != b:
        raise ValueError(
            f"observable_ids batch size {int(observable_ids.shape[0])} must match signal batch size {b}."
        )
    if b == 0:
        return torch.empty((0, 32), dtype=torch.uint8, device=signal.device)
    parts_hdr = [f"{sig_cpu.dtype}:{tuple(sig_cpu.shape[1:])}:"]
    obs_mv: memoryview | None = None
    obs_row_n = 0
    if observable_ids is not None and observable_names is not None:
        obs_cpu = observable_ids.detach().contiguous().cpu()
        names_tup = tuple(str(n) for n in observable_names)
        parts_hdr.append(f"names={names_tup!r}:obs={obs_cpu.dtype}:{tuple(obs_cpu.shape[1:])}:")
        obs_mv, obs_row_n = _dense_row_bytes(obs_cpu, b)
    header = "".join(parts_hdr).encode("utf-8")
    mv, row_n = _dense_row_bytes(sig_cpu, b)
    buf = bytearray(b * 32)
    for i in range(b):
        h = hashlib.sha256(header)
        h.update(mv[i * row_n : (i + 1) * row_n])
        if obs_mv is not None:
            h.update(obs_mv[i * obs_row_n : (i + 1) * obs_row_n])
        buf[i * 32 : (i + 1) * 32] = h.digest()
    return torch.frombuffer(buf, dtype=torch.uint8).clone().reshape(b, 32).to(device=signal.device)


def _revoke_fq_contract_rows(
    data: dict[str, Any],
    contract_key: str | None,
    rev_mask: torch.Tensor,
    *,
    meta: dict[str, Any] | None = None,
) -> None:
    """Revoke known-future eligibility and clamp future cutoffs to origin on ``rev_mask`` rows."""
    if not contract_key or contract_key not in data or not bool(rev_mask.any().item()):
        return
    cc = data[contract_key]
    if not isinstance(cc, ChannelContract):
        return
    rm = rev_mask.to(device=cc.known_future_mask.device, dtype=torch.bool)
    if rm.shape != (int(cc.known_future_mask.shape[0]),):
        return
    rm2 = rm[:, None]
    new_kf = torch.where(rm2, torch.zeros_like(cc.known_future_mask), cc.known_future_mask)
    origin_exp = cc.origin[:, None].expand_as(cc.future_cutoff)
    clamped_fc = torch.where(
        cc.channel_mask,
        torch.minimum(cc.future_cutoff, origin_exp),
        torch.zeros_like(cc.future_cutoff),
    )
    new_fc = torch.where(rm2, clamped_fc, cc.future_cutoff)
    data[contract_key] = cc.replace(known_future_mask=new_kf, future_cutoff=new_fc)
    if isinstance(meta, dict) and isinstance(meta.get("post_coupling_roles"), dict):
        pcr = meta["post_coupling_roles"]
        pcr_kf = pcr.get("known_future_mask")
        pcr_ck = pcr.get("contract_key")
        if (
            isinstance(pcr_kf, torch.Tensor)
            and pcr_kf.shape == new_kf.shape
            and (pcr_ck == contract_key or (pcr_ck is None and torch.equal(pcr_kf.to(device=cc.known_future_mask.device), cc.known_future_mask)))
        ):
            pcr_cp = dict(pcr)
            pcr_cp["known_future_mask"] = new_kf.clone()
            meta["post_coupling_roles"] = pcr_cp
    if (
        isinstance(meta, dict)
        and int(meta.get("_in_graph_wrapper_depth", 0)) == 0
        and isinstance(meta.get("packed_mixtures"), dict)
    ):
        pm_raw = meta["packed_mixtures"]
        pm_cp: dict[str, Any] | None = None
        for mix_k, mix_e in pm_raw.items():
            if not isinstance(mix_e, dict) or not isinstance(mix_e.get("family_meta"), dict):
                continue
            fm_raw = mix_e["family_meta"]
            mix_pfx = mix_k.rsplit(".", 1)[0] if isinstance(mix_k, str) and "." in mix_k else ""
            fm_cp: dict[str, Any] | None = None
            for fam_n, fam_p in fm_raw.items():
                if not isinstance(fam_p, dict) or not isinstance(fam_p.get("post_coupling_roles"), dict):
                    continue
                fpcr = fam_p["post_coupling_roles"]
                fpcr_kf = fpcr.get("known_future_mask")
                r_idx = fam_p.get("row_indices")
                raw_fpcr_ck = fpcr.get("contract_key", contract_key)
                ck_matches = raw_fpcr_ck == contract_key or (
                    bool(mix_pfx)
                    and isinstance(raw_fpcr_ck, str)
                    and not raw_fpcr_ck.startswith(f"{mix_pfx}.")
                    and f"{mix_pfx}.{raw_fpcr_ck}" == contract_key
                )
                if (
                    isinstance(fpcr_kf, torch.Tensor)
                    and isinstance(r_idx, torch.Tensor)
                    and fpcr_kf.ndim == 2
                    and fpcr_kf.shape[1] == new_kf.shape[1]
                    and int(fpcr_kf.shape[0]) == int(r_idx.shape[0])
                    and ck_matches
                ):
                    idx_d = r_idx.to(device=new_kf.device)
                    if idx_d.numel() == 0 or int(idx_d.min().item()) < 0 or int(idx_d.max().item()) >= int(new_kf.shape[0]):
                        continue
                    if bool(rm[idx_d].any().item()) and torch.equal(
                        fpcr_kf.to(device=new_kf.device), cc.known_future_mask[idx_d]
                    ):
                        if fm_cp is None:
                            fm_cp = dict(fm_raw)
                        fpcr_cp = dict(fpcr)
                        fpcr_cp["known_future_mask"] = new_kf[idx_d].clone()
                        fam_p_cp = dict(fam_p)
                        fam_p_cp["post_coupling_roles"] = fpcr_cp
                        fm_cp[fam_n] = fam_p_cp
            if fm_cp is not None:
                if pm_cp is None:
                    pm_cp = dict(pm_raw)
                mix_e_cp = dict(mix_e)
                mix_e_cp["family_meta"] = fm_cp
                pm_cp[mix_k] = mix_e_cp
        if pm_cp is not None:
            meta["packed_mixtures"] = pm_cp


def _auth_managed_rows(entry: dict[str, Any], active: torch.Tensor) -> torch.Tensor:
    """Return ``managed_rows`` mask (defaults to all True for legacy entries lacking it)."""
    raw_m = entry.get("managed_rows")
    if isinstance(raw_m, torch.Tensor) and raw_m.shape == active.shape:
        return raw_m.to(device=active.device, dtype=torch.bool)
    return torch.ones_like(active, dtype=torch.bool)


def record_fq_kf_authority(
    meta: dict[str, Any],
    *,
    contract_key: str,
    signal_key: str,
    signal: torch.Tensor,
) -> None:
    """Register per-contract signal digest authority for planner-granted known-future masks."""
    raw_auth = meta.get("_fq_kf_authority_by_contract")
    auth_map = dict(raw_auth) if isinstance(raw_auth, dict) else {}
    ones = torch.ones((int(signal.shape[0]),), dtype=torch.bool, device=signal.device)
    auth_map[contract_key] = {
        "signal_key": signal_key,
        "row_digests": compute_fq_row_sha256(signal),
        "active_rows": ones,
        "managed_rows": ones.clone(),
    }
    meta["_fq_kf_authority_by_contract"] = auth_map


def retire_fq_kf_authority(meta: dict[str, Any], contract_key: str) -> None:
    """Retire planner-owned KF authority when a non-planner node replaces ``contract_key``."""
    raw_auth = meta.get("_fq_kf_authority_by_contract")
    if not isinstance(raw_auth, dict) or contract_key not in raw_auth:
        return
    auth_map = dict(raw_auth)
    entry = auth_map[contract_key]
    if (
        int(meta.get("_in_graph_wrapper_depth", 0)) > 0
        and isinstance(entry, dict)
        and isinstance(entry.get("active_rows"), torch.Tensor)
        and isinstance(entry.get("row_digests"), torch.Tensor)
    ):
        # Record explicit unmanaged zeros inside wrappers so merge drops parent's superseded grant.
        auth_map[contract_key] = {
            "signal_key": entry.get("signal_key", "latent"),
            "row_digests": torch.zeros_like(entry["row_digests"]),
            "active_rows": torch.zeros_like(entry["active_rows"], dtype=torch.bool),
            "managed_rows": torch.zeros_like(entry["active_rows"], dtype=torch.bool),
        }
    else:
        auth_map.pop(contract_key, None)
    if auth_map:
        meta["_fq_kf_authority_by_contract"] = auth_map
    else:
        meta.pop("_fq_kf_authority_by_contract", None)


def refresh_fq_kf_authority(
    meta: dict[str, Any],
    *,
    in_key: str,
    out_key: str,
    old_signal: torch.Tensor,
    new_signal: torch.Tensor,
    contract_key: str | None = None,
) -> None:
    """Refresh per-contract signal digests in-place on ``in_key`` across trusted transforms.

    When ``out_key != in_key`` the original ``in_key`` and contract remain live, so we must
    keep ``signal_key`` anchored on ``in_key`` (R25 Codex H1).
    """
    if out_key != in_key:
        return
    raw_auth = meta.get("_fq_kf_authority_by_contract")
    if not isinstance(raw_auth, dict) or not raw_auth:
        return
    auth_map: dict[str, Any] | None = None
    old_dig: torch.Tensor | None = None
    new_dig: torch.Tensor | None = None
    for ck, entry in list(raw_auth.items()):
        if not isinstance(entry, dict) or entry.get("signal_key") != in_key:
            continue
        if contract_key is not None and ck != contract_key:
            continue
        r_dig = entry.get("row_digests")
        act = entry.get("active_rows")
        if not isinstance(r_dig, torch.Tensor) or not isinstance(act, torch.Tensor):
            continue
        if int(old_signal.shape[0]) != int(act.shape[0]) or r_dig.shape != (int(act.shape[0]), 32):
            continue
        if old_dig is None:
            old_dig = compute_fq_row_sha256(old_signal)
            new_dig = compute_fq_row_sha256(new_signal)
        assert new_dig is not None
        act_d = act.to(device=old_dig.device, dtype=torch.bool)
        managed_d = _auth_managed_rows(entry, act_d)
        still_ok = act_d & torch.all(r_dig.to(device=old_dig.device) == old_dig, dim=1)
        if auth_map is None:
            auth_map = dict(raw_auth)
        auth_map[ck] = {
            "signal_key": in_key,
            "row_digests": torch.where(
                still_ok[:, None],
                new_dig.to(device=old_dig.device),
                torch.zeros_like(new_dig, device=old_dig.device),
            ),
            "active_rows": still_ok,
            "managed_rows": managed_d,
        }
    if auth_map is not None:
        meta["_fq_kf_authority_by_contract"] = auth_map


def invalidate_fq_if_owner(
    meta: dict[str, Any],
    out_key: str,
    *,
    data: dict[str, Any] | None = None,
    contract_out_key: str | None = None,
    incoming_signal: torch.Tensor | None = None,
) -> None:
    """Mark queue ownership and any per-contract KF authority on ``out_key`` stale/revoked."""
    prev_fq = meta.get("fluid_queue_coupled")
    if isinstance(prev_fq, dict) and (prev_fq.get("out_key") or "latent") == out_key:
        if incoming_signal is None:
            meta["fluid_queue_coupled"] = {"__stale__": True, "out_key": out_key}
        else:
            p_dig = prev_fq.get("_fq_row_sha256")
            p_ids = prev_fq.get("observable_ids")
            p_names = prev_fq.get("observable_names")
            if (
                prev_fq.get("__stale__")
                or not isinstance(p_dig, torch.Tensor)
                or not isinstance(p_ids, torch.Tensor)
                or not isinstance(p_names, (list, tuple))
                or int(incoming_signal.shape[0]) != int(p_dig.shape[0])
                or not torch.equal(
                    p_dig.to(device=incoming_signal.device),
                    compute_fq_row_sha256(incoming_signal, observable_ids=p_ids, observable_names=p_names),
                )
            ):
                meta["fluid_queue_coupled"] = {"__stale__": True, "out_key": out_key}
    raw_auth = meta.get("_fq_kf_authority_by_contract")
    if isinstance(raw_auth, dict) and raw_auth:
        auth_map: dict[str, Any] | None = None
        in_dig: torch.Tensor | None = None
        for ck, entry in list(raw_auth.items()):
            if not isinstance(entry, dict) or entry.get("signal_key") != out_key or ck == contract_out_key:
                continue
            r_dig = entry.get("row_digests")
            act = entry.get("active_rows")
            if isinstance(r_dig, torch.Tensor) and isinstance(act, torch.Tensor):
                managed = _auth_managed_rows(entry, act)
                if incoming_signal is not None and int(incoming_signal.shape[0]) == int(act.shape[0]) and r_dig.shape == (int(act.shape[0]), 32):
                    if in_dig is None:
                        in_dig = compute_fq_row_sha256(incoming_signal)
                    in_d = in_dig.to(device=act.device)
                    kept = act.to(dtype=torch.bool) & torch.all(r_dig.to(device=act.device) == in_d, dim=1)
                    rev = managed & ~kept
                    if bool(kept.any().item()) and not bool(rev.any().item()):
                        continue
                    if auth_map is None:
                        auth_map = dict(raw_auth)
                    auth_map[ck] = {
                        "signal_key": out_key,
                        "row_digests": torch.where(kept[:, None], r_dig.to(device=act.device), torch.zeros_like(r_dig)),
                        "active_rows": kept,
                        "managed_rows": managed,
                    }
                    if data is not None and int(meta.get("_in_graph_wrapper_depth", 0)) == 0 and isinstance(data.get(ck), ChannelContract):
                        _revoke_fq_contract_rows(data, ck, rev, meta=meta)
                    continue
                if auth_map is None:
                    auth_map = dict(raw_auth)
                auth_map[ck] = {
                    "signal_key": out_key,
                    "row_digests": torch.zeros_like(r_dig),
                    "active_rows": torch.zeros_like(act, dtype=torch.bool),
                    "managed_rows": managed,
                }
                if (
                    data is not None
                    and int(meta.get("_in_graph_wrapper_depth", 0)) == 0
                    and isinstance(data.get(ck), ChannelContract)
                ):
                    _revoke_fq_contract_rows(data, ck, managed, meta=meta)
            else:
                if auth_map is None:
                    auth_map = dict(raw_auth)
                auth_map.pop(ck, None)
        if auth_map is not None:
            meta["_fq_kf_authority_by_contract"] = auth_map


def resolve_contract_with_fq_authority(
    contract: ChannelContract,
    *,
    contract_key: str,
    meta: dict[str, Any],
    data: dict[str, Any],
    expected_signal: torch.Tensor | None = None,
) -> ChannelContract:
    """Return ``contract`` with pending/stale planner-managed KF rows revoked without mutating ``data``."""
    raw_auth = meta.get("_fq_kf_authority_by_contract")
    if not isinstance(raw_auth, dict):
        return contract
    entry = raw_auth.get(contract_key)
    if not isinstance(entry, dict):
        return contract
    r_dig = entry.get("row_digests")
    act = entry.get("active_rows")
    sig_key = entry.get("signal_key")
    if not isinstance(r_dig, torch.Tensor) or not isinstance(act, torch.Tensor) or not isinstance(sig_key, str):
        return contract
    act_b = act.to(device=contract.known_future_mask.device, dtype=torch.bool)
    if act_b.shape != (int(contract.known_future_mask.shape[0]),):
        return contract
    managed = _auth_managed_rows(entry, act_b)
    if not bool(managed.any().item()):
        return contract
    if sig_key in data and isinstance(data[sig_key], torch.Tensor) and int(data[sig_key].shape[0]) == int(act_b.shape[0]):
        if bool((managed & act_b).any().item()):
            cur_dig = compute_fq_row_sha256(data[sig_key]).to(device=act_b.device)
            still_ok = act_b & torch.all(cur_dig == r_dig.to(device=act_b.device), dim=1)
        else:
            still_ok = torch.zeros_like(act_b)
    else:
        still_ok = torch.zeros_like(act_b)
    if expected_signal is not None and bool((managed & still_ok).any().item()):
        if int(expected_signal.shape[0]) != int(act_b.shape[0]):
            still_ok = torch.zeros_like(act_b)
        else:
            exp_dig = compute_fq_row_sha256(expected_signal).to(device=act_b.device)
            still_ok = still_ok & torch.all(exp_dig == r_dig.to(device=act_b.device), dim=1)
    rev = managed & ~still_ok
    if not bool(rev.any().item()):
        return contract
    rm2 = rev[:, None]
    new_kf = torch.where(rm2, torch.zeros_like(contract.known_future_mask), contract.known_future_mask)
    origin_exp = contract.origin[:, None].expand_as(contract.future_cutoff)
    clamped_fc = torch.where(
        contract.channel_mask,
        torch.minimum(contract.future_cutoff, origin_exp),
        torch.zeros_like(contract.future_cutoff),
    )
    new_fc = torch.where(rm2, clamped_fc, contract.future_cutoff)
    return contract.replace(known_future_mask=new_kf, future_cutoff=new_fc)


def _enforce_fq_kf_authority_keys(
    meta: dict[str, Any],
    data: dict[str, Any],
    contract_keys: set[str],
    *,
    expected_signal_key: dict[str, str] | None = None,
) -> None:
    """Validate exported contract keys against ``_fq_kf_authority_by_contract`` and revoke invalid rows."""
    raw_auth = meta.get("_fq_kf_authority_by_contract")
    if not isinstance(raw_auth, dict) or not raw_auth:
        return
    auth_map: dict[str, Any] | None = None
    for ck in sorted(contract_keys):
        entry = raw_auth.get(ck)
        if not isinstance(entry, dict) or ck not in data or not isinstance(data[ck], ChannelContract):
            continue
        r_dig = entry.get("row_digests")
        act = entry.get("active_rows")
        sig_key = entry.get("signal_key")
        if not isinstance(r_dig, torch.Tensor) or not isinstance(act, torch.Tensor) or not isinstance(sig_key, str):
            continue
        act_b = act.to(dtype=torch.bool)
        managed = _auth_managed_rows(entry, act_b)
        if not bool(managed.any().item()):
            continue
        if expected_signal_key is not None and ck in expected_signal_key and sig_key != expected_signal_key[ck]:
            still_ok = torch.zeros_like(act_b)
        elif sig_key in data and isinstance(data[sig_key], torch.Tensor):
            if bool((managed & act_b).any().item()):
                cur_dig = compute_fq_row_sha256(data[sig_key]).to(device=act_b.device)
                still_ok = act_b & torch.all(cur_dig == r_dig.to(device=act_b.device), dim=1)
            else:
                still_ok = torch.zeros_like(act_b)
        else:
            still_ok = torch.zeros_like(act_b)
        rev = managed & ~still_ok
        if bool(rev.any().item()):
            _revoke_fq_contract_rows(data, ck, rev, meta=meta)
            if auth_map is None:
                auth_map = dict(raw_auth)
            auth_map[ck] = {
                "signal_key": sig_key,
                "row_digests": torch.where(still_ok[:, None], r_dig.to(device=act_b.device), torch.zeros_like(r_dig)),
                "active_rows": still_ok,
                "managed_rows": managed,
            }
    if auth_map is not None:
        meta["_fq_kf_authority_by_contract"] = auth_map


def _validate_fq_provenance(
    fq: Any,
    meta: dict[str, Any],
    data: dict[str, Any],
    *,
    expected_batch_size: int,
) -> _ParsedFQ | None:
    """Return parsed queue provenance iff ``fq`` matches current signal lineage, bytes, and observables."""
    if not isinstance(fq, dict) or fq.get("__stale__"):
        return None
    fq_ok = fq.get("out_key") or "latent"
    oids = fq.get("observable_ids")
    obs_names_raw = fq.get("observable_names")
    dig = fq.get("_fq_row_sha256")
    sig = data.get(fq_ok)
    src_map = meta.get("_signal_source_id")
    cur_src = src_map.get(fq_ok) if isinstance(src_map, dict) else None
    if (
        "source_id" not in fq
        or cur_src is None
        or int(fq["source_id"]) != int(cur_src)
        or not isinstance(obs_names_raw, (list, tuple))
        or not isinstance(oids, torch.Tensor)
        or oids.ndim != 2
        or int(oids.shape[0]) != expected_batch_size
        or not isinstance(dig, torch.Tensor)
        or dig.shape != (expected_batch_size, 32)
        or not isinstance(sig, torch.Tensor)
        or sig.ndim < 2
        or int(sig.shape[0]) != expected_batch_size
        or int(oids.shape[1]) != int(sig.shape[1])
    ):
        return None
    obs_names = [str(n) for n in obs_names_raw]
    expected_dig = compute_fq_row_sha256(sig, observable_ids=oids, observable_names=obs_names)
    if not torch.equal(dig.to(device=sig.device), expected_dig):
        return None
    raw_diag_name = fq.get("_fq_diag_node_name")
    diag_name = raw_diag_name if isinstance(raw_diag_name, str) and raw_diag_name else None
    return _ParsedFQ(
        out_key=fq_ok,
        obs_names=obs_names,
        obs_ids=oids,
        row_sha256=dig,
        diag_node_name=diag_name,
        source_id=int(fq["source_id"]),
    )


def _is_fq_passthrough(
    par_fq: Any,
    par_src_map: Any,
    *,
    fq_ok_merged: str,
    obs_names_merged: tuple[str, ...],
    asm_ids: torch.Tensor,
    asm_dig: torch.Tensor,
) -> int | None:
    """Return parent ``source_id`` when reconciled queue state is bit-identical to parent."""
    if not isinstance(par_fq, dict) or par_fq.get("__stale__"):
        return None
    if (par_fq.get("out_key") or "latent") != fq_ok_merged:
        return None
    par_src = par_fq.get("source_id")
    cur_par_src = par_src_map.get(fq_ok_merged) if isinstance(par_src_map, dict) else None
    if par_src is None or cur_par_src is None or int(par_src) != int(cur_par_src):
        return None
    if tuple(par_fq.get("observable_names", ())) != obs_names_merged:
        return None
    par_ids = par_fq.get("observable_ids")
    par_dig = par_fq.get("_fq_row_sha256")
    if (
        not isinstance(par_ids, torch.Tensor)
        or par_ids.shape != asm_ids.shape
        or par_ids.dtype != asm_ids.dtype
        or not torch.equal(par_ids.to(device=asm_ids.device), asm_ids)
        or not isinstance(par_dig, torch.Tensor)
        or par_dig.shape != asm_dig.shape
        or not torch.equal(par_dig.to(device=asm_dig.device), asm_dig)
    ):
        return None
    return int(par_src)


def _update_fq_diagnostics(
    merged_meta: dict[str, Any],
    *,
    fq_ok: str,
    obs_names: list[str],
    obs_ids: torch.Tensor,
    row_sha256: torch.Tensor,
    diag_node_name: str | None = None,
    active_diag_names: set[str] | None = None,
    preserve_source_id: int | None = None,
    prior_branch_src_ids: set[int] | None = None,
) -> None:
    """Keep source ID/tokens, per-key covariate metadata, and scoped queue diagnostics aligned."""
    if preserve_source_id is not None:
        next_id = int(preserve_source_id)
    else:
        raw_next = merged_meta.get("_next_signal_source_id")
        next_id = (int(raw_next) if isinstance(raw_next, int) and not isinstance(raw_next, bool) else 0) + 1
        merged_meta["_next_signal_source_id"] = next_id
        src_map = dict(merged_meta["_signal_source_id"]) if isinstance(merged_meta.get("_signal_source_id"), dict) else {}
        tok_map = dict(merged_meta["_signal_source_tokens"]) if isinstance(merged_meta.get("_signal_source_tokens"), dict) else {}
        src_map[fq_ok] = next_id
        prev_toks = tok_map.get(fq_ok, [])
        tok_map[fq_ok] = sorted(set(prev_toks) | {("id", next_id)})
        merged_meta["_signal_source_id"] = src_map
        merged_meta["_signal_source_tokens"] = tok_map
        if prior_branch_src_ids:
            for cov_mk in (
                "_covariate_driver_meta_by_key",
                "_covariate_link_state_by_key",
                "_covariate_roles_by_key",
            ):
                raw_cm = merged_meta.get(cov_mk)
                if isinstance(raw_cm, dict) and isinstance(raw_cm.get(fq_ok), dict):
                    entry_cm = raw_cm[fq_ok]
                    if "source_id" in entry_cm and int(entry_cm["source_id"]) in prior_branch_src_ids:
                        cm_cp = dict(raw_cm)
                        e_cp = dict(entry_cm)
                        e_cp["source_id"] = next_id
                        cm_cp[fq_ok] = e_cp
                        merged_meta[cov_mk] = cm_cp
    fq_rec: dict[str, Any] = {
        "out_key": fq_ok,
        "source_id": next_id,
        "observable_names": list(obs_names),
        "observable_ids": obs_ids.clone(),
        "_fq_row_sha256": row_sha256.clone(),
    }
    if diag_node_name:
        fq_rec["_fq_diag_node_name"] = diag_node_name
    merged_meta["fluid_queue_coupled"] = fq_rec
    if isinstance(merged_meta.get("fluid_queue"), dict) and merged_meta["fluid_queue"].get("out_key") == fq_ok:
        fq_diag = dict(merged_meta["fluid_queue"])
        fq_diag["observable_ids"] = obs_ids.clone()
        fq_diag["observable_names"] = list(obs_names)
        fq_diag["coupled_observables"] = True
        merged_meta["fluid_queue"] = fq_diag
    if isinstance(merged_meta.get("tier1_params"), dict):
        t1_raw = merged_meta["tier1_params"]
        t1_copy: dict[str, Any] | None = None
        for other_name, other_d in list(t1_raw.items()):
            if not isinstance(other_d, dict) or other_d.get("out_key") != fq_ok:
                continue
            if diag_node_name and other_name == diag_node_name:
                if t1_copy is None:
                    t1_copy = dict(t1_raw)
                fq_t1 = dict(other_d)
                fq_t1["observable_ids"] = obs_ids.clone()
                fq_t1["observable_names"] = list(obs_names)
                fq_t1["coupled_observables"] = True
                fq_t1.pop("__stale__", None)
                t1_copy[other_name] = fq_t1
            elif (diag_node_name or active_diag_names) and not other_d.get("__stale__"):
                if active_diag_names and other_name in active_diag_names:
                    continue
                if t1_copy is None:
                    t1_copy = dict(t1_raw)
                t1_copy[other_name] = {"out_key": fq_ok, "__stale__": True}
        if diag_node_name and diag_node_name not in t1_raw:
            if t1_copy is None:
                t1_copy = dict(t1_raw)
            t1_copy[diag_node_name] = {
                "out_key": fq_ok,
                "observable_names": list(obs_names),
                "observable_ids": obs_ids.clone(),
                "coupled_observables": True,
            }
        if t1_copy is not None:
            merged_meta["tier1_params"] = t1_copy


def _clone_meta_value(value: Any) -> Any:
    """Recursively copy dict/list/tuple metadata containers and clone tensor leaves."""
    if isinstance(value, torch.Tensor):
        return value.detach().clone() if value.requires_grad else value.clone()
    if isinstance(value, dict):
        return {key: _clone_meta_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_meta_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_meta_value(item) for item in value)
    return value


def _clone_labels(labels: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key: (value.detach().clone() if value.requires_grad else value.clone())
        if isinstance(value, torch.Tensor)
        else value
        for key, value in labels.items()
    }


def _tensors_equal_nan(first: torch.Tensor, second: torch.Tensor) -> bool:
    if first.shape != second.shape or first.dtype != second.dtype or first.device != second.device:
        return False
    if first.is_floating_point() or first.is_complex():
        nan_a = torch.isnan(first)
        nan_b = torch.isnan(second)
        if not torch.equal(nan_a, nan_b):
            return False
        return bool(torch.equal(first[~nan_a], second[~nan_b]))
    return bool(torch.equal(first, second))


def _check_parent_labels_preserved(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
    *,
    context: str,
) -> None:
    for key, orig_val in before.items():
        if key not in after:
            raise ValueError(
                f"{context} deleted existing label '{key}'. "
                "Write new label keys instead of modifying parent labels."
            )
        new_val = after[key]
        if new_val is not orig_val:
            raise ValueError(
                f"{context} overwrote existing label '{key}'. "
                "Write new label keys or move the node outside."
            )


def _check_label_snapshots_unmutated(
    snapshot: dict[str, torch.Tensor],
    current: dict[str, torch.Tensor],
    *,
    context: str,
) -> None:
    for key, orig_val in snapshot.items():
        if key not in current:
            raise ValueError(f"{context} deleted existing label '{key}'.")
        cur_val = current[key]
        if isinstance(orig_val, torch.Tensor) and isinstance(cur_val, torch.Tensor):
            if not _tensors_equal_nan(orig_val, cur_val):
                raise ValueError(
                    f"{context} mutated existing label '{key}' in place. "
                    "Write new label keys instead of mutating parent labels."
                )
        elif cur_val is not orig_val:
            raise ValueError(f"{context} overwrote existing label '{key}'.")


def _clone_data_value(value: Any) -> Any:
    """Clone mutable data leaves (Tensor, ChannelContract, EventBatch, nested dicts) for branch isolation."""
    if isinstance(value, torch.Tensor):
        return value.detach().clone() if value.requires_grad else value.clone()
    if isinstance(value, ChannelContract):
        assert value.is_categorical is not None
        return ChannelContract._construct_unchecked(
            channel_mask=value.channel_mask.clone(),
            target_mask=value.target_mask.clone(),
            known_future_mask=value.known_future_mask.clone(),
            is_binary=value.is_binary.clone(),
            obs_mask=value.obs_mask.clone(),
            origin=value.origin.clone(),
            future_cutoff=value.future_cutoff.clone(),
            is_categorical=value.is_categorical.clone(),
        )
    if isinstance(value, EventBatch):
        return EventBatch(
            times=value.times.clone(),
            type_ids=value.type_ids.clone(),
            params=value.params.clone(),
            mask=value.mask.clone(),
            schema=value.schema,
            meta=_clone_meta_value(value.meta),
        )
    if isinstance(value, dict):
        return {k: _clone_data_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_data_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_data_value(v) for v in value)
    return value


def _data_values_equal(first: Any, second: Any) -> bool:
    if isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor):
        return _tensors_equal_nan(first, second)
    if isinstance(first, ChannelContract) and isinstance(second, ChannelContract):
        assert first.is_categorical is not None and second.is_categorical is not None
        return (
            _tensors_equal_nan(first.channel_mask, second.channel_mask)
            and _tensors_equal_nan(first.target_mask, second.target_mask)
            and _tensors_equal_nan(first.known_future_mask, second.known_future_mask)
            and _tensors_equal_nan(first.is_binary, second.is_binary)
            and _tensors_equal_nan(first.is_categorical, second.is_categorical)
            and _tensors_equal_nan(first.obs_mask, second.obs_mask)
            and _tensors_equal_nan(first.origin, second.origin)
            and _tensors_equal_nan(first.future_cutoff, second.future_cutoff)
        )
    if isinstance(first, EventBatch) and isinstance(second, EventBatch):
        return (
            first.schema == second.schema
            and _tensors_equal_nan(first.times, second.times)
            and _tensors_equal_nan(first.type_ids, second.type_ids)
            and _tensors_equal_nan(first.params, second.params)
            and _tensors_equal_nan(first.mask, second.mask)
        )
    if isinstance(first, dict) and isinstance(second, dict):
        return set(first.keys()) == set(second.keys()) and all(
            _data_values_equal(first[k], second[k]) for k in first
        )
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(
            _data_values_equal(a, b) for a, b in zip(first, second, strict=True)
        )
    if isinstance(first, tuple) and isinstance(second, tuple):
        return len(first) == len(second) and all(
            _data_values_equal(a, b) for a, b in zip(first, second, strict=True)
        )
    return first is second


def _check_parent_data_preserved(
    parent_data: dict[str, Any],
    branch_data_before: dict[str, Any],
    candidate_data: dict[str, Any],
    *,
    context: str,
    ignore_keys: set[str] | None = None,
) -> None:
    ignored = ignore_keys or set()
    for key, parent_val in parent_data.items():
        if key in ignored:
            continue
        if key not in candidate_data:
            raise ValueError(
                f"{context} deleted existing key '{key}'. "
                "Write new keys instead of modifying parent state."
            )
        cand_val = candidate_data[key]
        if cand_val is not branch_data_before[key]:
            raise ValueError(
                f"{context} overwrote existing key '{key}'. "
                "Write new keys or move the node outside."
            )
        if not _data_values_equal(parent_val, cand_val):
            raise ValueError(
                f"{context} mutated existing key '{key}' in place. "
                "Write new keys instead of mutating parent state."
            )


def _clone_state(
    state: ProcessState,
) -> tuple[ProcessState, dict[str, Any], dict[str, torch.Tensor]]:
    """Copy ProcessState with isolated data, y tensors, and metadata containers."""
    cloned_data = {key: _clone_data_value(val) for key, val in state.data.items()}
    branch_data_before = dict(cloned_data)
    cloned_y = _clone_labels(state.y)
    branch_y_snapshot = dict(cloned_y)
    branch_state = ProcessState(
        batch_size=state.batch_size,
        device=state.device,
        data=cloned_data,
        y=cloned_y,
        meta=_clone_meta_value(state.meta),
        interventions=state.interventions,
        preloaded_shards=state.preloaded_shards,
    )
    return branch_state, branch_data_before, branch_y_snapshot


def _new_trace_entries(parent_meta: dict[str, Any], branch_meta: dict[str, Any]) -> list[Any]:
    """Return trace_seeds entries appended by a branch relative to parent_meta."""
    parent_trace = parent_meta.get("trace_seeds", [])
    branch_trace = branch_meta.get("trace_seeds", [])
    if len(branch_trace) <= len(parent_trace):
        return []
    return list(branch_trace[len(parent_trace) :])


def _merge_namespaced_meta_dict(
    *,
    merged_meta: dict[str, Any],
    parent_meta: dict[str, Any],
    branch_meta: dict[str, Any],
    meta_key: str,
    prefix: str,
    context: str,
) -> None:
    branch_sub = branch_meta.get(meta_key)
    if not isinstance(branch_sub, dict):
        return
    parent_sub = parent_meta.get(meta_key)
    parent_keys = set(parent_sub.keys()) if isinstance(parent_sub, dict) else set()
    new_keys = set(branch_sub.keys()) - parent_keys
    if not new_keys:
        return
    target = merged_meta.setdefault(meta_key, {})
    if not isinstance(target, dict):
        raise TypeError(f"{context} meta['{meta_key}'] must be a dict.")
    for key in sorted(new_keys):
        qualified = f"{prefix}.{key}"
        if qualified in target:
            raise ValueError(
                f"{context} metadata key '{meta_key}.{qualified}' collides with existing entry."
            )
        target[qualified] = _clone_meta_value(branch_sub[key])


def _normalize_preloaded_shards(
    preloaded_shards: Mapping[str, PrefetchedShardTensor] | PrefetchedShardBatch | None,
) -> dict[str, PrefetchedShardTensor] | None:
    """Validate optional preloaded shard batch/dict and verify CPU plan digests upfront."""
    if preloaded_shards is None:
        return None
    from ..datasets.hybrid import PrefetchedShardBatch, PrefetchedShardTensor

    if isinstance(preloaded_shards, PrefetchedShardBatch):
        raw_map: Mapping[str, PrefetchedShardTensor] = preloaded_shards.shards
    elif isinstance(preloaded_shards, Mapping):
        raw_map = preloaded_shards
    else:
        raise TypeError(
            "preloaded_shards must be a PrefetchedShardBatch, mapping of "
            f"node_path -> PrefetchedShardTensor, or None; got {type(preloaded_shards).__name__}."
        )
    normalized: dict[str, PrefetchedShardTensor] = {}
    for key, shard in raw_map.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"preloaded_shards keys must be non-empty strings, got {key!r}.")
        if not isinstance(shard, PrefetchedShardTensor):
            raise TypeError(
                f"preloaded_shards[{key!r}] must be PrefetchedShardTensor, "
                f"got {type(shard).__name__}."
            )
        if shard.node_path != key:
            raise ValueError(
                f"preloaded_shards key {key!r} does not match shard.node_path {shard.node_path!r}."
            )
        shard.verify_plan_digest()
        normalized[key] = shard
    return normalized


def _merge_oracle_and_shard_meta(
    *,
    merged_meta: dict[str, Any],
    parent_meta: dict[str, Any],
    branch_metas: Sequence[dict[str, Any]],
    merge_provenance: bool = False,
) -> None:
    """Propagate ``has_oracle``, ``oracle_valid``, and invalidation reasons conservatively."""
    has_oracle = bool(parent_meta.get("has_oracle", False))
    oracle_present = has_oracle or ("oracle_valid" in parent_meta)
    oracle_valid = bool(parent_meta.get("oracle_valid", True))
    reasons: list[str] = list(parent_meta.get("oracle_invalidated_by", []))

    for b_meta in branch_metas:
        if b_meta.get("has_oracle") is True:
            has_oracle = True
            oracle_present = True
        if "oracle_valid" in b_meta:
            oracle_present = True
            if b_meta["oracle_valid"] is False:
                oracle_valid = False
        for reason in b_meta.get("oracle_invalidated_by", []):
            if reason not in reasons:
                reasons.append(reason)
        if merge_provenance:
            branch_prov = b_meta.get("shard_provenance")
            if isinstance(branch_prov, dict):
                parent_prov = parent_meta.get("shard_provenance")
                parent_keys = set(parent_prov.keys()) if isinstance(parent_prov, dict) else set()
                for p_key, p_val in branch_prov.items():
                    if p_key in parent_keys:
                        continue
                    target_prov = merged_meta.setdefault("shard_provenance", {})
                    target_prov[p_key] = _clone_meta_value(p_val)

    if has_oracle:
        merged_meta["has_oracle"] = True
    if oracle_present:
        merged_meta["oracle_valid"] = oracle_valid
    if reasons:
        merged_meta["oracle_invalidated_by"] = reasons


def _validate_module_key(key: str, *, context: str) -> None:
    if not isinstance(key, str) or not key:
        raise ValueError(f"{context} keys must be non-empty strings, got {key!r}.")
    if "." in key:
        raise ValueError(f"{context} keys must not contain '.', got {key!r}.")


def _slice_event_batch(events: EventBatch, indices: torch.Tensor) -> EventBatch:
    return EventBatch(
        times=events.times[indices],  # [b_k, E]
        type_ids=events.type_ids[indices],  # [b_k, E]
        params=events.params[indices],  # [b_k, E, P]
        mask=events.mask[indices],  # [b_k, E]
        schema=events.schema,
        meta=_clone_meta_value(events.meta),
    )


def _slice_interventions(
    interventions: InterventionSet | None,
    row_indices: torch.Tensor,
    batch_size: int,
) -> InterventionSet | None:
    """Slice batch-leading ``replace_tensor`` interventions for a packed sub-batch.

    ``permute_batch`` specs are forwarded untouched so upstream packed roots
    that do not consume interventions do not crash; nodes executing inside a
    packed sub-batch inspect ``meta['_in_packed_subbatch']`` and fail fast if
    they attempt to apply ``permute_batch``.
    """
    if interventions is None:
        return None
    sliced: list[InterventionSpec] = []
    for spec in interventions:
        if spec.mode == "replace_tensor" and spec.replacement is not None and spec.replacement.ndim == 2:
            if spec.replacement.shape[0] != batch_size:
                raise ValueError(
                    f"InterventionSpec.replacement batch dim {spec.replacement.shape[0]} "
                    f"does not match state batch_size={batch_size}."
                )
            if _resolve_device(spec.replacement.device) != _resolve_device(row_indices.device):
                raise ValueError(
                    f"InterventionSpec.replacement device {spec.replacement.device} "
                    f"does not match state device {row_indices.device}."
                )
            sliced.append(
                InterventionSpec(
                    target_channel=spec.target_channel,
                    mode=spec.mode,
                    value=spec.value,
                    replacement=spec.replacement[row_indices],
                    t_start=spec.t_start,
                    t_end=spec.t_end,
                    node_name=spec.node_name,
                )
            )
        else:
            sliced.append(spec)
    return tuple(sliced)


def _slice_value(value: Any, indices: torch.Tensor, batch_size: int) -> Any:
    """Slice batch-leading tensors, ChannelContract, EventBatch, or nested covariate dicts along dim 0."""
    if isinstance(value, ChannelContract):
        return value.slice_batch(indices)
    if isinstance(value, EventBatch):
        return _slice_event_batch(value, indices)
    if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == batch_size:
        idx = indices if value.device == indices.device else indices.to(device=value.device)
        return value[idx]
    if isinstance(value, dict):
        return {k: _slice_value(v, indices, batch_size) for k, v in value.items()}
    if isinstance(value, list):
        return [_slice_value(v, indices, batch_size) for v in value]
    if isinstance(value, tuple):
        return tuple(_slice_value(v, indices, batch_size) for v in value)
    return value


def _stable_name_salt(name: str) -> int:
    """Return a deterministic positive 63-bit integer salt for a node/key name."""
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def _safe_tensor_version(tensor: torch.Tensor) -> int | None:
    """Return tensor version counter, or None for inference tensors (which lack one)."""
    if tensor.is_inference():
        return None
    return int(tensor._version)


class _HostProbsCache:
    """Pickle-safe, ``_apply``-aware float64 host probability cache.

    Initialized from the authoritative fp32 buffer stored in ``state_dict`` so
    construction and strict fp32 reload produce identical quota counts. Flushes
    pending mutations/reassignments before ``_apply`` transforms so live
    ``.to()`` / ``.bfloat16()`` / ``.double()`` preserve exact precision while
    subsequent edits of any dtype (including bf16 and inference tensors) refresh
    cleanly. Note: saving a checkpoint *after* casting to ``.bfloat16()`` writes
    rounded bf16 weights because no hidden state-dict key is added.
    """

    def __init__(self, host_probs: tuple[float, ...], buf: torch.Tensor) -> None:
        self.host_probs: tuple[float, ...] = host_probs
        self.ref: weakref.ReferenceType[torch.Tensor] | None = weakref.ref(buf)
        self.version: int | None = _safe_tensor_version(buf)
        self._inf_vals: tuple[float, ...] | None = (
            tuple(buf.detach().cpu().to(dtype=torch.float64).tolist())
            if buf.is_inference()
            else None
        )

    def rebind_after_apply(self, buf: torch.Tensor) -> None:
        self.ref = weakref.ref(buf)
        self.version = _safe_tensor_version(buf)
        self._inf_vals = (
            tuple(buf.detach().cpu().to(dtype=torch.float64).tolist())
            if buf.is_inference()
            else None
        )

    def get(self, buf: torch.Tensor, *, name: str) -> tuple[float, ...]:
        ref_obj = self.ref() if self.ref is not None else None
        if ref_obj is not buf:
            # Direct buffer reassignment of any dtype (e.g. module.probs = new_tensor).
            self.host_probs = _normalize_host_probs(buf, name=name)
            self.rebind_after_apply(buf)
        else:
            cur_ver = _safe_tensor_version(buf)
            if cur_ver is None or self.version is None:
                cur_vals = tuple(buf.detach().cpu().to(dtype=torch.float64).tolist())
                if cur_vals != self._inf_vals:
                    self.host_probs = _normalize_host_probs(buf, name=name)
                    self._inf_vals = cur_vals
                self.version = cur_ver
            elif cur_ver != self.version:
                self.host_probs = _normalize_host_probs(buf, name=name)
                self.version = cur_ver
        return self.host_probs

    def flush_for_pickle(self, buf: torch.Tensor, *, name: str) -> None:
        self.get(buf, name=name)

    def on_load_state_dict(
        self, raw_probs: Any, buf: torch.Tensor, *, name: str
    ) -> None:
        if isinstance(raw_probs, torch.Tensor) and raw_probs.shape == buf.shape:
            self.host_probs = _normalize_host_probs(raw_probs, name=name)
        self.rebind_after_apply(buf)

    def __getstate__(self) -> dict[str, Any]:
        return {"host_probs": self.host_probs, "ref": None, "version": None, "_inf_vals": None}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.host_probs = tuple(state["host_probs"])
        self.ref = None
        self.version = None
        self._inf_vals = None


def _derive_host_seed_from_rng(
    rng: torch.Generator,
    state: ProcessState,
    *,
    salt: int,
    device: torch.device,
) -> int:
    """Derive a host seed without GPU sync when ``rng`` is a graph-owned fresh generator.

    Consumes the one-shot ``_rng_owned_by_graph`` token so a composite op reusing
    the same ``rng`` twice cannot draw duplicate host seeds.
    """
    if state.meta.get("_rng_owned_by_graph") is True and rng_is_initial_state(rng):
        state.meta.pop("_rng_owned_by_graph", None)
        return rng_derive_seed(int(rng.initial_seed()), salt, int(state.batch_size))
    return int(
        torch.randint(
            low=0,
            high=2**63 - 1,
            size=(1,),
            generator=rng,
            device=device,
            dtype=torch.int64,
        ).item()
    )


def _normalize_host_probs(raw: Sequence[float] | torch.Tensor, *, name: str) -> tuple[float, ...]:
    """Normalize finite non-negative weights in float64 on host."""
    if isinstance(raw, torch.Tensor):
        if raw.ndim != 1 or raw.numel() == 0:
            raise ValueError(f"{name} weights must be a non-empty 1-D vector.")
        values = raw.detach().cpu().to(dtype=torch.float64).tolist()
    else:
        if len(raw) == 0:
            raise ValueError(f"{name} weights must be non-empty.")
        values = [float(item) for item in raw]
    if any((not math.isfinite(val)) or val < 0.0 for val in values):
        raise ValueError(f"{name} weights must be finite and non-negative.")
    total = sum(values)
    if total <= 0.0:
        raise ValueError(f"{name} weights must have positive sum.")
    return tuple(val / total for val in values)


def _snapshot_structure(value: Any) -> Any:
    """Capture lightweight zero-sync structure holding live object refs to avoid id() reuse."""
    if isinstance(value, torch.Tensor):
        return ("tensor", value, tuple(value.shape), value.dtype, value.device)
    if isinstance(value, ChannelContract):
        return (
            "contract",
            value,
            _snapshot_structure(value.channel_mask),
            _snapshot_structure(value.target_mask),
            _snapshot_structure(value.known_future_mask),
            _snapshot_structure(value.is_binary),
            _snapshot_structure(value.obs_mask),
            _snapshot_structure(value.origin),
            _snapshot_structure(value.future_cutoff),
            _snapshot_structure(value.is_categorical),
        )
    if isinstance(value, EventBatch):
        return (
            "events",
            value,
            value.schema,
            _snapshot_structure(value.times),
            _snapshot_structure(value.type_ids),
            _snapshot_structure(value.params),
            _snapshot_structure(value.mask),
        )
    if isinstance(value, dict):
        return ("dict", value, {k: _snapshot_structure(v) for k, v in value.items()})
    if isinstance(value, list):
        return ("list", value, [_snapshot_structure(v) for v in value])
    if isinstance(value, tuple):
        return ("tuple", value, tuple(_snapshot_structure(v) for v in value))
    return ("obj", value)


def _check_structure_preserved(
    snap: Any,
    cur: Any,
    *,
    context: str,
    kind: str,
    key: str,
) -> None:
    """Zero-sync recursive guard catching deletion, overwrite, or shape/dtype resize."""
    tag = snap[0]
    if tag == "tensor":
        if not isinstance(cur, torch.Tensor) or cur is not snap[1]:
            raise ValueError(
                f"{context} overwrote existing {kind} '{key}'. "
                "Write new keys or move the node outside."
            )
        if tuple(cur.shape) != snap[2] or cur.dtype != snap[3] or cur.device != snap[4]:
            raise ValueError(
                f"{context} mutated existing {kind} '{key}' metadata (shape/dtype/device)."
            )
    elif tag == "contract":
        if not isinstance(cur, ChannelContract) or cur is not snap[1]:
            raise ValueError(f"{context} overwrote existing {kind} '{key}'.")
        for field_snap, field_cur in zip(
            snap[2:],
            (
                cur.channel_mask,
                cur.target_mask,
                cur.known_future_mask,
                cur.is_binary,
                cur.obs_mask,
                cur.origin,
                cur.future_cutoff,
                cur.is_categorical,
            ),
            strict=True,
        ):
            _check_structure_preserved(field_snap, field_cur, context=context, kind=kind, key=key)
    elif tag == "events":
        if not isinstance(cur, EventBatch) or cur is not snap[1] or cur.schema != snap[2]:
            raise ValueError(f"{context} overwrote existing {kind} '{key}'.")
        for field_snap, field_cur in zip(
            snap[3:], (cur.times, cur.type_ids, cur.params, cur.mask), strict=True
        ):
            _check_structure_preserved(field_snap, field_cur, context=context, kind=kind, key=key)
    elif tag == "dict":
        if not isinstance(cur, dict) or cur is not snap[1]:
            raise ValueError(f"{context} overwrote existing {kind} '{key}'.")
        for sub_k, sub_snap in snap[2].items():
            if sub_k not in cur:
                raise ValueError(
                    f"{context} deleted existing nested {kind} '{key}.{sub_k}'."
                )
            _check_structure_preserved(
                sub_snap, cur[sub_k], context=context, kind=kind, key=f"{key}.{sub_k}"
            )
    elif tag in ("list", "tuple"):
        expected_type = list if tag == "list" else tuple
        if not isinstance(cur, expected_type) or cur is not snap[1] or len(cur) != len(snap[2]):
            raise ValueError(f"{context} overwrote or resized existing {kind} '{key}'.")
        for idx, (item_snap, item_cur) in enumerate(zip(snap[2], cur, strict=True)):
            _check_structure_preserved(
                item_snap, item_cur, context=context, kind=kind, key=f"{key}[{idx}]"
            )
    else:
        if cur is not snap[1]:
            raise ValueError(f"{context} overwrote existing {kind} '{key}'.")


def _check_parent_keys_and_identity(
    before_struct: dict[str, Any],
    after: dict[str, Any],
    *,
    context: str,
    kind: str,
    ignore_keys: set[str] | None = None,
) -> None:
    """Zero-sync guard catching deleted, overwritten, or resized parent entries."""
    ignored = ignore_keys or set()
    for key, snap in before_struct.items():
        if key in ignored:
            continue
        if key not in after:
            raise ValueError(
                f"{context} deleted existing {kind} '{key}'. "
                "Write new keys instead of modifying parent state."
            )
        _check_structure_preserved(snap, after[key], context=context, kind=kind, key=key)


def _isolate_sliced_value(value: Any, indices: torch.Tensor, batch_size: int) -> Any:
    """Return an isolated sub-batch copy without double-cloning advanced-indexed tensors.

    Batch-leading tensors indexed by a 1-D ``int64`` tensor are freshly allocated
    by PyTorch; non-batch-leading tensors are explicitly cloned so in-place
    branch mutations cannot corrupt parent or sibling tensors.
    """
    if isinstance(value, ChannelContract):
        return value.slice_batch(indices)
    if isinstance(value, EventBatch):
        return _slice_event_batch(value, indices)
    if isinstance(value, torch.Tensor):
        if value.ndim >= 1 and value.shape[0] == batch_size:
            idx = indices if value.device == indices.device else indices.to(device=value.device)
            return value[idx]
        return value.detach().clone() if value.requires_grad else value.clone()
    if isinstance(value, dict):
        return {k: _isolate_sliced_value(v, indices, batch_size) for k, v in value.items()}
    if isinstance(value, list):
        return [_isolate_sliced_value(v, indices, batch_size) for v in value]
    if isinstance(value, tuple):
        return tuple(_isolate_sliced_value(v, indices, batch_size) for v in value)
    return value


def _slice_meta_enabled(
    meta: dict[str, Any],
    indices: torch.Tensor,
    batch_size: int,
) -> dict[str, Any]:
    """Slice batch-leading tensors inside meta['enabled'] and per-key covariate maps for packed sub-batches."""
    updated = dict(meta)
    enabled = meta.get("enabled")
    if isinstance(enabled, dict):
        sliced_enabled: dict[str, Any] = {}
        for key, mask in enabled.items():
            if isinstance(mask, torch.Tensor):
                if mask.ndim < 1 or mask.shape[0] != batch_size:
                    raise ValueError(
                        f"meta['enabled']['{key}'] must have leading batch dim {batch_size}, "
                        f"got {tuple(mask.shape)}."
                    )
                sliced_enabled[key] = mask[indices]
            else:
                sliced_enabled[key] = mask
        updated["enabled"] = sliced_enabled
    for map_key in (
        "_covariate_link_state_by_key",
        "_covariate_driver_meta_by_key",
        "_covariate_roles_by_key",
        "_calendar_exempt_cov_mask_by_key",
        "_effects_forecast_meta_by_key",
        "_forecast_noised_mask_by_key",
        "_forecast_exact_evicted_rows_by_key",
        "_fq_kf_authority_by_contract",
    ):
        raw_map = meta.get(map_key)
        if isinstance(raw_map, dict):
            updated[map_key] = _isolate_sliced_value(raw_map, indices, batch_size)
    # Slice all batch-leading tensors inside covariate_effects, causal_dag, fluid_queue, and
    # fluid_queue_coupled so deterministic-quota Packed sub-batches never read parent-order rows (R19 H1 / R22 M2).
    for ant_key in ("covariate_effects", "causal_dag", "fluid_queue", "fluid_queue_coupled"):
        raw_ant_d = meta.get(ant_key)
        if isinstance(raw_ant_d, dict):
            copied_ant: dict[str, Any] | None = None
            for field_k, am in raw_ant_d.items():
                if isinstance(am, torch.Tensor) and am.ndim >= 1 and am.shape[0] == batch_size:
                    idx = indices if am.device == indices.device else indices.to(device=am.device)
                    if copied_ant is None:
                        copied_ant = dict(raw_ant_d)
                    copied_ant[field_k] = am[idx]
            if copied_ant is not None:
                updated[ant_key] = copied_ant
    raw_t1 = meta.get("tier1_params")
    if isinstance(raw_t1, dict):
        t1_copied: dict[str, Any] | None = None
        for node_k, node_d in raw_t1.items():
            if not isinstance(node_d, dict):
                continue
            nd_copied: dict[str, Any] | None = None
            for field_k, am in node_d.items():
                if isinstance(am, torch.Tensor) and am.ndim >= 1 and am.shape[0] == batch_size:
                    idx = indices if am.device == indices.device else indices.to(device=am.device)
                    if nd_copied is None:
                        nd_copied = dict(node_d)
                    nd_copied[field_k] = am[idx]
            if nd_copied is not None:
                if t1_copied is None:
                    t1_copied = dict(raw_t1)
                t1_copied[node_k] = nd_copied
        if t1_copied is not None:
            updated["tier1_params"] = t1_copied
    return updated


def _contract_select(
    base: ChannelContract,
    other: ChannelContract,
    mask: torch.Tensor,
) -> ChannelContract:
    """Select per-sample ChannelContract rows from base or other according to bool[B] mask."""
    expected_batch = int(mask.shape[0])
    if base.channel_mask.shape[0] != expected_batch:
        raise ValueError(
            "Switch base ChannelContract batch size mismatch. "
            f"Expected {expected_batch}, got {base.channel_mask.shape[0]}."
        )
    if other.channel_mask.shape[0] != expected_batch:
        raise ValueError(
            "Switch candidate ChannelContract batch size mismatch. "
            f"Expected {expected_batch}, got {other.channel_mask.shape[0]}."
        )
    if base.obs_mask.shape != other.obs_mask.shape:
        raise ValueError(
            "Switch ChannelContract shape mismatch. "
            f"{tuple(other.obs_mask.shape)} vs {tuple(base.obs_mask.shape)}."
        )
    if base.channel_mask.device != other.channel_mask.device:
        raise ValueError(
            "Switch ChannelContract device mismatch. "
            f"{other.channel_mask.device} vs {base.channel_mask.device}."
        )
    mask_2d = mask[:, None]  # [B, 1]
    mask_3d = mask[:, None, None]  # [B, 1, 1]
    assert base.is_categorical is not None and other.is_categorical is not None
    return ChannelContract(
        channel_mask=torch.where(mask_2d, other.channel_mask, base.channel_mask),
        target_mask=torch.where(mask_2d, other.target_mask, base.target_mask),
        known_future_mask=torch.where(
            mask_2d, other.known_future_mask, base.known_future_mask
        ),
        is_binary=torch.where(mask_2d, other.is_binary, base.is_binary),
        obs_mask=torch.where(mask_3d, other.obs_mask, base.obs_mask),
        origin=torch.where(mask, other.origin, base.origin),
        future_cutoff=torch.where(mask_2d, other.future_cutoff, base.future_cutoff),
        is_categorical=torch.where(mask_2d, other.is_categorical, base.is_categorical),
    )


def _systematic_quota_counts(
    host_probs: tuple[float, ...],
    batch_size: int,
    *,
    cpu_gen: torch.Generator,
) -> list[int]:
    """Compute unbiased seeded systematic apportionment counts summing to ``batch_size``.

    Shuffles active (``prob > 0.0``) families, draws ``u ~ U[0, 1)`` on CPU, and
    sets ``count_k = floor(c_k + u) - floor(c_{k-1} + u)`` with ``c_K = B`` so
    ``E[count_k] == B * prob_k`` for all ``B >= 1`` and zero-weight families
    always receive ``0``.
    """
    num_families = len(host_probs)
    counts = [0] * num_families
    active_ids = [idx for idx, prob in enumerate(host_probs) if prob > 0.0]
    if not active_ids:
        raise ValueError("PackedMixtureNode requires at least one family with positive weight.")
    order_active = torch.randperm(len(active_ids), generator=cpu_gen).tolist()
    shuffled_active = [active_ids[pos] for pos in order_active]
    offset_u = float(torch.rand((), generator=cpu_gen, dtype=torch.float64).item())
    cum = 0.0
    prev_floor = 0
    last_pos = len(shuffled_active) - 1
    for pos, fam_idx in enumerate(shuffled_active):
        cum += host_probs[fam_idx] * float(batch_size)
        if pos == last_pos:
            # Force exact endpoint so offset_u near 1 - 2^-53 never rounds B + u up to B + 1.
            cur_floor = batch_size
        else:
            c_k = min(float(batch_size), cum)
            whole = math.floor(c_k)
            frac = c_k - whole
            # Split whole + frac and compare frac >= 1.0 - offset_u so e.g. 1/3 + 2/3
            # cannot round up prematurely to 1.0 when the exact sum is < 1.
            cur_floor = min(
                batch_size,
                max(prev_floor, whole + (1 if frac >= 1.0 - offset_u else 0)),
            )
        counts[fam_idx] = cur_floor - prev_floor
        prev_floor = cur_floor
    return counts


def _assemble_packed_values(
    key: str,
    entries: list[tuple[torch.Tensor, Any]],
    *,
    batch_size: int,
    device: torch.device,
    tensor_only: bool = False,
    inv_perm: torch.Tensor | None = None,
) -> Any:
    """Assemble per-family output slices into a full batch container.

    When ``inv_perm`` is supplied (from ``deterministic_quota`` pre-dispatch
    permutation), concatenates active ``Tensor`` and ``ChannelContract`` slices
    and applies a single ``index_select(0, inv_perm)`` instead of per-family
    indexed scatter writes.
    """
    resolved_device = _resolve_device(device)
    first_val = entries[0][1]
    if tensor_only and not isinstance(first_val, torch.Tensor):
        raise TypeError(
            f"PackedMixtureNode label '{key}' must be a torch.Tensor, "
            f"got {type(first_val).__name__}."
        )

    if isinstance(first_val, torch.Tensor):
        if first_val.ndim < 1:
            raise ValueError(
                f"PackedMixtureNode output '{key}' must have batch dimension (ndim >= 1), "
                f"got scalar tensor."
            )
        tail_shape = first_val.shape[1:]
        dtype = first_val.dtype
        vals: list[torch.Tensor] = []
        for row_indices, val in entries:
            expected_rows = int(row_indices.shape[0])
            if not isinstance(val, torch.Tensor):
                raise TypeError(
                    f"PackedMixtureNode output '{key}' type mismatch: "
                    f"expected Tensor, got {type(val).__name__}."
                )
            if val.ndim < 1 or val.shape[0] != expected_rows:
                raise ValueError(
                    f"PackedMixtureNode output '{key}' batch size mismatch: "
                    f"expected leading dim {expected_rows}, got {tuple(val.shape)}."
                )
            if val.shape[1:] != tail_shape:
                raise ValueError(
                    f"PackedMixtureNode output '{key}' trailing shape mismatch: "
                    f"{tuple(val.shape[1:])} vs {tuple(tail_shape)}."
                )
            if val.dtype != dtype:
                raise ValueError(
                    f"PackedMixtureNode output '{key}' dtype mismatch: "
                    f"{val.dtype} vs {dtype}."
                )
            if _resolve_device(val.device) != resolved_device:
                raise ValueError(
                    f"PackedMixtureNode output '{key}' device mismatch: "
                    f"{val.device} vs {resolved_device}."
                )
            vals.append(val)
        if inv_perm is not None:
            if len(vals) == 1:
                return vals[0].index_select(0, inv_perm)
            return torch.cat(vals, dim=0).index_select(0, inv_perm)  # [B, ...]
        out = torch.empty((batch_size, *tail_shape), dtype=dtype, device=resolved_device)  # [B, ...]
        for (row_indices, _), val in zip(entries, vals, strict=True):
            out[row_indices] = val
        return out

    if isinstance(first_val, ChannelContract):
        channels = first_val.channel_mask.shape[1]
        seq_len = first_val.obs_mask.shape[2]
        contracts: list[ChannelContract] = []
        for row_indices, val in entries:
            expected_rows = int(row_indices.shape[0])
            if not isinstance(val, ChannelContract):
                raise TypeError(
                    f"PackedMixtureNode output '{key}' type mismatch: "
                    f"expected ChannelContract, got {type(val).__name__}."
                )
            if val.channel_mask.shape[0] != expected_rows:
                raise ValueError(
                    f"PackedMixtureNode ChannelContract '{key}' batch size mismatch: "
                    f"expected {expected_rows}, got {val.channel_mask.shape[0]}."
                )
            if val.obs_mask.shape[1:] != (channels, seq_len):
                raise ValueError(
                    f"PackedMixtureNode ChannelContract '{key}' (C, L) mismatch: "
                    f"{tuple(val.obs_mask.shape[1:])} vs {(channels, seq_len)}."
                )
            if _resolve_device(val.channel_mask.device) != resolved_device:
                raise ValueError(
                    f"PackedMixtureNode ChannelContract '{key}' device mismatch: "
                    f"{val.channel_mask.device} vs {resolved_device}."
                )
            contracts.append(val)
        if inv_perm is not None:
            return ChannelContract._construct_unchecked(
                channel_mask=torch.cat([c.channel_mask for c in contracts], dim=0).index_select(0, inv_perm),
                target_mask=torch.cat([c.target_mask for c in contracts], dim=0).index_select(0, inv_perm),
                known_future_mask=torch.cat([c.known_future_mask for c in contracts], dim=0).index_select(0, inv_perm),
                is_binary=torch.cat([c.is_binary for c in contracts], dim=0).index_select(0, inv_perm),
                obs_mask=torch.cat([c.obs_mask for c in contracts], dim=0).index_select(0, inv_perm),
                origin=torch.cat([c.origin for c in contracts], dim=0).index_select(0, inv_perm),
                future_cutoff=torch.cat([c.future_cutoff for c in contracts], dim=0).index_select(0, inv_perm),
                is_categorical=torch.cat(
                    [c.is_categorical for c in contracts if c.is_categorical is not None], dim=0
                ).index_select(0, inv_perm),
            )
        channel_mask = torch.empty((batch_size, channels), dtype=torch.bool, device=resolved_device)  # [B, C]
        target_mask = torch.empty((batch_size, channels), dtype=torch.bool, device=resolved_device)  # [B, C]
        known_future_mask = torch.empty((batch_size, channels), dtype=torch.bool, device=resolved_device)  # [B, C]
        is_binary = torch.empty((batch_size, channels), dtype=torch.bool, device=resolved_device)  # [B, C]
        obs_mask = torch.empty((batch_size, channels, seq_len), dtype=torch.bool, device=resolved_device)  # [B, C, L]
        origin = torch.empty((batch_size,), dtype=torch.int64, device=resolved_device)  # [B]
        future_cutoff = torch.empty((batch_size, channels), dtype=torch.int64, device=resolved_device)  # [B, C]
        is_categorical = torch.empty((batch_size, channels), dtype=torch.bool, device=resolved_device)  # [B, C]
        for (row_indices, _), val in zip(entries, contracts, strict=True):
            assert val.is_categorical is not None
            channel_mask[row_indices] = val.channel_mask
            target_mask[row_indices] = val.target_mask
            known_future_mask[row_indices] = val.known_future_mask
            is_binary[row_indices] = val.is_binary
            obs_mask[row_indices] = val.obs_mask
            origin[row_indices] = val.origin
            future_cutoff[row_indices] = val.future_cutoff
            is_categorical[row_indices] = val.is_categorical
        return ChannelContract._construct_unchecked(
            channel_mask=channel_mask,
            target_mask=target_mask,
            known_future_mask=known_future_mask,
            is_binary=is_binary,
            obs_mask=obs_mask,
            origin=origin,
            future_cutoff=future_cutoff,
            is_categorical=is_categorical,
        )

    return _scatter_values(
        key,
        entries,
        batch_size=batch_size,
        device=resolved_device,
        tensor_only=tensor_only,
    )


def _scatter_values(
    key: str,
    entries: list[tuple[torch.Tensor, Any]],
    *,
    batch_size: int,
    device: torch.device,
    tensor_only: bool = False,
) -> Any:
    """Scatter per-family output slices back into a full batch-size container."""
    resolved_device = _resolve_device(device)
    first_val = entries[0][1]
    if tensor_only and not isinstance(first_val, torch.Tensor):
        raise TypeError(
            f"PackedMixtureNode label '{key}' must be a torch.Tensor, "
            f"got {type(first_val).__name__}."
        )

    if isinstance(first_val, torch.Tensor):
        if first_val.ndim < 1:
            raise ValueError(
                f"PackedMixtureNode output '{key}' must have batch dimension (ndim >= 1), "
                f"got scalar tensor."
            )
        tail_shape = first_val.shape[1:]
        dtype = first_val.dtype
        out = torch.empty((batch_size, *tail_shape), dtype=dtype, device=resolved_device)  # [B, ...]
        for row_indices, val in entries:
            expected_rows = int(row_indices.shape[0])
            if not isinstance(val, torch.Tensor):
                raise TypeError(
                    f"PackedMixtureNode output '{key}' type mismatch: "
                    f"expected Tensor, got {type(val).__name__}."
                )
            if val.ndim < 1 or val.shape[0] != expected_rows:
                raise ValueError(
                    f"PackedMixtureNode output '{key}' batch size mismatch: "
                    f"expected leading dim {expected_rows}, got {tuple(val.shape)}."
                )
            if val.shape[1:] != tail_shape:
                raise ValueError(
                    f"PackedMixtureNode output '{key}' trailing shape mismatch: "
                    f"{tuple(val.shape[1:])} vs {tuple(tail_shape)}."
                )
            if val.dtype != dtype:
                raise ValueError(
                    f"PackedMixtureNode output '{key}' dtype mismatch: "
                    f"{val.dtype} vs {dtype}."
                )
            if _resolve_device(val.device) != resolved_device:
                raise ValueError(
                    f"PackedMixtureNode output '{key}' device mismatch: "
                    f"{val.device} vs {resolved_device}."
                )
            out[row_indices] = val
        return out

    if isinstance(first_val, ChannelContract):
        channels = first_val.channel_mask.shape[1]
        seq_len = first_val.obs_mask.shape[2]
        channel_mask = torch.empty((batch_size, channels), dtype=torch.bool, device=resolved_device)  # [B, C]
        target_mask = torch.empty((batch_size, channels), dtype=torch.bool, device=resolved_device)  # [B, C]
        known_future_mask = torch.empty((batch_size, channels), dtype=torch.bool, device=resolved_device)  # [B, C]
        is_binary = torch.empty((batch_size, channels), dtype=torch.bool, device=resolved_device)  # [B, C]
        obs_mask = torch.empty((batch_size, channels, seq_len), dtype=torch.bool, device=resolved_device)  # [B, C, L]
        origin = torch.empty((batch_size,), dtype=torch.int64, device=resolved_device)  # [B]
        future_cutoff = torch.empty((batch_size, channels), dtype=torch.int64, device=resolved_device)  # [B, C]
        is_categorical = torch.empty((batch_size, channels), dtype=torch.bool, device=resolved_device)  # [B, C]
        for row_indices, val in entries:
            expected_rows = int(row_indices.shape[0])
            if not isinstance(val, ChannelContract):
                raise TypeError(
                    f"PackedMixtureNode output '{key}' type mismatch: "
                    f"expected ChannelContract, got {type(val).__name__}."
                )
            if val.channel_mask.shape[0] != expected_rows:
                raise ValueError(
                    f"PackedMixtureNode ChannelContract '{key}' batch size mismatch: "
                    f"expected {expected_rows}, got {val.channel_mask.shape[0]}."
                )
            if val.obs_mask.shape[1:] != (channels, seq_len):
                raise ValueError(
                    f"PackedMixtureNode ChannelContract '{key}' (C, L) mismatch: "
                    f"{tuple(val.obs_mask.shape[1:])} vs {(channels, seq_len)}."
                )
            if _resolve_device(val.channel_mask.device) != resolved_device:
                raise ValueError(
                    f"PackedMixtureNode ChannelContract '{key}' device mismatch: "
                    f"{val.channel_mask.device} vs {resolved_device}."
                )
            assert val.is_categorical is not None
            channel_mask[row_indices] = val.channel_mask
            target_mask[row_indices] = val.target_mask
            known_future_mask[row_indices] = val.known_future_mask
            is_binary[row_indices] = val.is_binary
            obs_mask[row_indices] = val.obs_mask
            origin[row_indices] = val.origin
            future_cutoff[row_indices] = val.future_cutoff
            is_categorical[row_indices] = val.is_categorical
        return ChannelContract._construct_unchecked(
            channel_mask=channel_mask,
            target_mask=target_mask,
            known_future_mask=known_future_mask,
            is_binary=is_binary,
            obs_mask=obs_mask,
            origin=origin,
            future_cutoff=future_cutoff,
            is_categorical=is_categorical,
        )

    if isinstance(first_val, EventBatch):
        schema = first_val.schema
        param_dim = first_val.params.shape[2]
        times_dtype = first_val.times.dtype
        params_dtype = first_val.params.dtype
        max_events = 0
        for row_indices, val in entries:
            expected_rows = int(row_indices.shape[0])
            if not isinstance(val, EventBatch):
                raise TypeError(
                    f"PackedMixtureNode output '{key}' type mismatch: "
                    f"expected EventBatch, got {type(val).__name__}."
                )
            if val.times.shape[0] != expected_rows:
                raise ValueError(
                    f"PackedMixtureNode EventBatch '{key}' batch size mismatch: "
                    f"expected {expected_rows}, got {val.times.shape[0]}."
                )
            if _resolve_device(val.times.device) != resolved_device:
                raise ValueError(
                    f"PackedMixtureNode EventBatch '{key}' device mismatch: "
                    f"{val.times.device} vs {resolved_device}."
                )
            if val.schema != schema:
                raise ValueError(f"PackedMixtureNode EventBatch '{key}' schema mismatch.")
            if val.params.shape[2] != param_dim:
                raise ValueError(
                    f"PackedMixtureNode EventBatch '{key}' param dim mismatch: "
                    f"{val.params.shape[2]} vs {param_dim}."
                )
            if val.times.dtype != times_dtype or val.params.dtype != params_dtype:
                raise ValueError(f"PackedMixtureNode EventBatch '{key}' dtype mismatch.")
            max_events = max(max_events, int(val.times.shape[1]))
        times = torch.zeros((batch_size, max_events), dtype=times_dtype, device=resolved_device)  # [B, E]
        type_ids = torch.zeros((batch_size, max_events), dtype=torch.int64, device=resolved_device)  # [B, E]
        params = torch.zeros(
            (batch_size, max_events, param_dim),
            dtype=params_dtype,
            device=resolved_device,
        )  # [B, E, P]
        mask = torch.zeros((batch_size, max_events), dtype=torch.bool, device=resolved_device)  # [B, E]
        for row_indices, val in entries:
            num_events = int(val.times.shape[1])
            if num_events == 0:
                continue
            times[row_indices, :num_events] = val.times
            type_ids[row_indices, :num_events] = val.type_ids
            params[row_indices, :num_events, :] = val.params
            mask[row_indices, :num_events] = val.mask
        return EventBatch(
            times=times,
            type_ids=type_ids,
            params=params,
            mask=mask,
            schema=schema,
            meta={},
        )

    raise TypeError(
        f"PackedMixtureNode does not support scattering output '{key}' of type "
        f"{type(first_val).__name__}."
    )


class ProcessNode(ProcessOp):
    """Leaf op that reads/writes ProcessState fields."""

    pass


class Seq(ProcessOp):
    """Sequential composition of ops."""

    def __init__(self, ops: list[ProcessOp]) -> None:
        """Create a sequential op from a list of ops."""
        super().__init__()
        if not ops:
            raise ValueError("Seq requires at least one op.")
        self.ops = nn.ModuleList([_normalize_graphspec(op) for op in ops])

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Run ops in order with split RNGs."""
        self._record_seed(state, rng)
        child_generators = rng_split(
            rng=rng,
            num_children=len(self.ops),
            device=state.device,
        )
        out = state
        orig_meta = state.meta
        had_owned = "_rng_owned_by_graph" in orig_meta
        prev_owned = orig_meta.get("_rng_owned_by_graph")
        try:
            for op, child_rng in zip(self.ops, child_generators, strict=True):
                out.meta["_rng_owned_by_graph"] = True
                out = op(out, rng=child_rng)
        finally:
            for target_meta in (orig_meta, out.meta):
                if had_owned:
                    target_meta["_rng_owned_by_graph"] = prev_owned
                else:
                    target_meta.pop("_rng_owned_by_graph", None)
        return out


class Switch(ProcessOp):
    """Branch per-sample based on a label key."""

    def __init__(
        self,
        *,
        label_key: str,
        cases: dict[int, GraphSpec],
        default: GraphSpec | None = None,
    ) -> None:
        """Create a switch op based on a label key."""
        super().__init__()
        if not cases:
            raise ValueError("Switch requires at least one case.")
        self.label_key = label_key
        case_modules: dict[str, nn.Module] = {}
        self.cases: dict[int, ProcessOp] = {}
        for key, op in cases.items():
            if isinstance(key, bool) or not isinstance(key, int):
                raise TypeError(f"Switch case keys must be ints, got {type(key).__name__}.")
            mod_key = f"case_{key}"
            if mod_key in case_modules:
                raise ValueError(f"Duplicate Switch case key '{key}'.")
            normalized = _normalize_graphspec(op)
            case_modules[mod_key] = normalized
            self.cases[key] = normalized
        self._case_modules = nn.ModuleDict(case_modules)
        self.default = _normalize_graphspec(default) if default is not None else None

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Execute branches and merge outputs by label mask."""
        self._record_seed(state, rng)

        if self.label_key in state.y:
            label = state.y[self.label_key]
        elif self.label_key in state.data:
            label = state.data[self.label_key]
        else:
            raise ValueError(
                f"Switch label_key '{self.label_key}' is missing from state.y and state.data."
            )
        if label.ndim != 1 or label.shape[0] != state.batch_size:
            raise ValueError(
                "Switch label must have shape [B]. "
                f"Got {label.shape}, batch_size={state.batch_size}."
            )

        label = label.to(torch.int64)  # [B]
        case_ids = list(self.cases.keys())
        masks = {case_id: label == case_id for case_id in case_ids}  # [B]
        covered = torch.zeros_like(label, dtype=torch.bool)  # [B]
        for mask in masks.values():
            covered = covered | mask

        if self.default is None and not torch.all(covered):
            missing = torch.nonzero(~covered, as_tuple=False).flatten()  # [M]
            raise ValueError(f"Switch has no default for labels at indices {missing.tolist()}.")

        child_generators = rng_split(
            rng=rng,
            num_children=len(self.cases) + (1 if self.default is not None else 0),
            device=state.device,
        )

        merged_meta = _clone_meta_value(state.meta)
        _preserve_parent_fx_map_refs(merged_meta, state.meta)
        trace_entries = merged_meta.setdefault("trace_seeds", [])
        parent_label_names = (
            dict(state.meta["label_names"])
            if isinstance(state.meta.get("label_names"), dict)
            else {}
        )

        candidates: dict[int, ProcessState] = {}
        br_snaps: dict[int, tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
        br_extra_snaps: dict[int, tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
        parent_y_owned = frozenset(state.y.keys())
        for (case_id, op), child_rng in zip(
            self.cases.items(),
            child_generators[: len(self.cases)],
            strict=True,
        ):
            branch_state, branch_data_before, branch_y_snapshot = _clone_state(state)
            branch_state.meta["_rng_owned_by_graph"] = True
            branch_state.meta["_in_graph_wrapper_depth"] = int(branch_state.meta.get("_in_graph_wrapper_depth", 0)) + 1
            branch_state.meta["_parent_owned_y_keys"] = parent_y_owned
            if "_next_signal_source_id" in merged_meta:
                branch_state.meta["_next_signal_source_id"] = merged_meta["_next_signal_source_id"]
            fx_bef = (
                dict(branch_state.meta["_effects_forecast_meta_by_key"])
                if isinstance(branch_state.meta.get("_effects_forecast_meta_by_key"), dict)
                else {}
            )
            cal_bef = (
                dict(branch_state.meta["_calendar_exempt_cov_mask_by_key"])
                if isinstance(branch_state.meta.get("_calendar_exempt_cov_mask_by_key"), dict)
                else {}
            )
            fn_bef = (
                dict(branch_state.meta["_forecast_noised_mask_by_key"])
                if isinstance(branch_state.meta.get("_forecast_noised_mask_by_key"), dict)
                else {}
            )
            ls_bef = (
                dict(branch_state.meta["_covariate_link_state_by_key"])
                if isinstance(branch_state.meta.get("_covariate_link_state_by_key"), dict)
                else {}
            )
            dm_bef = (
                dict(branch_state.meta["_covariate_driver_meta_by_key"])
                if isinstance(branch_state.meta.get("_covariate_driver_meta_by_key"), dict)
                else {}
            )
            rm_bef = (
                dict(branch_state.meta["_covariate_roles_by_key"])
                if isinstance(branch_state.meta.get("_covariate_roles_by_key"), dict)
                else {}
            )
            mk_bef = {mk: branch_state.data.get(mk) for mk in _INTERNAL_MASK_DATA_KEYS}
            ow_bef = {ok: branch_state.meta.get(ok) for ok in _INTERNAL_MASK_OWNER_KEYS.values()}
            candidate = op(branch_state, rng=child_rng)
            _check_parent_data_preserved(
                state.data, branch_data_before, candidate.data, context="Switch branch"
            )
            _check_parent_labels_preserved(
                branch_y_snapshot, candidate.y, context="Switch branch"
            )
            _check_label_snapshots_unmutated(
                state.y, candidate.y, context="Switch branch"
            )
            trace_entries.extend(_new_trace_entries(state.meta, candidate.meta))
            candidates[case_id] = candidate
            br_snaps[id(candidate)] = (fx_bef, cal_bef, mk_bef, ow_bef)
            br_extra_snaps[id(candidate)] = (fn_bef, ls_bef, dm_bef, rm_bef)

        if self.default is not None:
            branch_state, branch_data_before, branch_y_snapshot = _clone_state(state)
            branch_state.meta["_rng_owned_by_graph"] = True
            branch_state.meta["_in_graph_wrapper_depth"] = int(branch_state.meta.get("_in_graph_wrapper_depth", 0)) + 1
            branch_state.meta["_parent_owned_y_keys"] = parent_y_owned
            fx_bef = (
                dict(branch_state.meta["_effects_forecast_meta_by_key"])
                if isinstance(branch_state.meta.get("_effects_forecast_meta_by_key"), dict)
                else {}
            )
            cal_bef = (
                dict(branch_state.meta["_calendar_exempt_cov_mask_by_key"])
                if isinstance(branch_state.meta.get("_calendar_exempt_cov_mask_by_key"), dict)
                else {}
            )
            fn_bef = (
                dict(branch_state.meta["_forecast_noised_mask_by_key"])
                if isinstance(branch_state.meta.get("_forecast_noised_mask_by_key"), dict)
                else {}
            )
            ls_bef = (
                dict(branch_state.meta["_covariate_link_state_by_key"])
                if isinstance(branch_state.meta.get("_covariate_link_state_by_key"), dict)
                else {}
            )
            dm_bef = (
                dict(branch_state.meta["_covariate_driver_meta_by_key"])
                if isinstance(branch_state.meta.get("_covariate_driver_meta_by_key"), dict)
                else {}
            )
            rm_bef = (
                dict(branch_state.meta["_covariate_roles_by_key"])
                if isinstance(branch_state.meta.get("_covariate_roles_by_key"), dict)
                else {}
            )
            mk_bef = {mk: branch_state.data.get(mk) for mk in _INTERNAL_MASK_DATA_KEYS}
            ow_bef = {ok: branch_state.meta.get(ok) for ok in _INTERNAL_MASK_OWNER_KEYS.values()}
            base_state = self.default(
                branch_state,
                rng=child_generators[-1],
            )
            _check_parent_data_preserved(
                state.data, branch_data_before, base_state.data, context="Switch default branch"
            )
            _check_parent_labels_preserved(
                branch_y_snapshot, base_state.y, context="Switch default branch"
            )
            _check_label_snapshots_unmutated(
                state.y, base_state.y, context="Switch default branch"
            )
            trace_entries.extend(_new_trace_entries(state.meta, base_state.meta))
            br_snaps[id(base_state)] = (fx_bef, cal_bef, mk_bef, ow_bef)
            br_extra_snaps[id(base_state)] = (fn_bef, ls_bef, dm_bef, rm_bef)
        else:
            first_case_id = case_ids[0]
            base_state = candidates[first_case_id]

        internal_mask_set = set(_INTERNAL_MASK_DATA_KEYS)
        base_keys = set(state.data.keys())
        new_keys = (set(base_state.data.keys()) - base_keys) - internal_mask_set
        for candidate in candidates.values():
            candidate_new_keys = (set(candidate.data.keys()) - base_keys) - internal_mask_set
            if candidate_new_keys != new_keys:
                raise ValueError(
                    "Switch branches must write the same new keys. "
                    f"Got {sorted(candidate_new_keys)} vs {sorted(new_keys)}."
                )

        base_y_keys = set(state.y.keys())
        new_y_keys = set(base_state.y.keys()) - base_y_keys
        for candidate in candidates.values():
            candidate_new_y_keys = set(candidate.y.keys()) - base_y_keys
            if candidate_new_y_keys != new_y_keys:
                raise ValueError(
                    "Switch branches must write the same new label keys. "
                    f"Got {sorted(candidate_new_y_keys)} vs {sorted(new_y_keys)}."
                )

        # Merge newly added label_names across branches, requiring identical class mappings.
        # Exclude zero-row unselected branches when reconciling per-key metadata and source IDs (H1).
        any_case_mask = torch.zeros((state.batch_size,), dtype=torch.bool, device=state.device)
        for m_c in masks.values():
            any_case_mask = any_case_mask | m_c
        active_branches = [
            cand for case_id, cand in candidates.items() if bool(masks[case_id].any().item())
        ]
        if self.default is not None and bool((~any_case_mask).any().item()):
            active_branches.append(base_state)
        active_branch_ids = {id(br) for br in active_branches}
        all_branches = list(candidates.values()) + (
            [base_state] if self.default is not None else []
        )
        new_label_names: dict[str, Any] = {}
        for branch in all_branches:
            branch_ln = branch.meta.get("label_names")
            if not isinstance(branch_ln, dict):
                continue
            for key, names in branch_ln.items():
                if key in parent_label_names:
                    if names != parent_label_names[key]:
                        raise ValueError(
                            f"Switch branch mutated label_names['{key}']: "
                            f"{names!r} vs {parent_label_names[key]!r}."
                        )
                    continue
                if key in new_label_names and new_label_names[key] != names:
                    raise ValueError(
                        f"Switch branches define conflicting label_names for '{key}': "
                        f"{names!r} vs {new_label_names[key]!r}."
                    )
                new_label_names[key] = _clone_meta_value(names)
        if new_label_names:
            merged_meta.setdefault("label_names", {}).update(new_label_names)

        # Merge newly added enabled masks per sample across branches.
        parent_enabled = (
            state.meta["enabled"] if isinstance(state.meta.get("enabled"), dict) else {}
        )
        base_enabled = (
            base_state.meta["enabled"] if isinstance(base_state.meta.get("enabled"), dict) else {}
        )
        new_enabled_keys = set(base_enabled.keys()) - set(parent_enabled.keys())
        for candidate in candidates.values():
            cand_enabled = (
                candidate.meta["enabled"]
                if isinstance(candidate.meta.get("enabled"), dict)
                else {}
            )
            cand_new_enabled = set(cand_enabled.keys()) - set(parent_enabled.keys())
            if cand_new_enabled != new_enabled_keys:
                raise ValueError(
                    "Switch branches must write the same new enabled keys. "
                    f"Got {sorted(cand_new_enabled)} vs {sorted(new_enabled_keys)}."
                )
        if new_enabled_keys:
            merged_enabled = merged_meta.setdefault("enabled", {})
            for key in sorted(new_enabled_keys):
                merged_mask = base_enabled[key]
                if not isinstance(merged_mask, torch.Tensor) or merged_mask.shape != (
                    state.batch_size,
                ):
                    raise ValueError(
                        f"Switch enabled['{key}'] must be a Tensor of shape {(state.batch_size,)}."
                    )
                for case_id, candidate in candidates.items():
                    cand_mask = candidate.meta["enabled"][key]
                    if not isinstance(cand_mask, torch.Tensor) or cand_mask.shape != (
                        state.batch_size,
                    ):
                        raise ValueError(
                            f"Switch enabled['{key}'] must be a Tensor of shape {(state.batch_size,)}."
                        )
                    updated_mask = merged_mask.clone()
                    updated_mask[masks[case_id]] = cand_mask[masks[case_id]]
                    merged_mask = updated_mask
                merged_enabled[key] = merged_mask

        # Propagate packed_mixture_keys only from active branches so downstream PackedMixtureNodes and
        # recursive coupling discovery ignore zero-row unselected branches (R18 M2).
        parent_pm_keys = set(state.meta.get("packed_mixture_keys", []))
        propagated_pm_keys: set[str] = set()
        for branch in active_branches:
            for pm_key in branch.meta.get("packed_mixture_keys", []):
                if pm_key not in parent_pm_keys:
                    propagated_pm_keys.add(pm_key)
        if propagated_pm_keys:
            target_pm = merged_meta.setdefault("packed_mixture_keys", [])
            for pm_key in sorted(propagated_pm_keys):
                if pm_key not in target_pm:
                    target_pm.append(pm_key)
        tagged_branches: list[tuple[str, ProcessState]] = [
            (f"case_{case_id}", cand) for case_id, cand in candidates.items()
        ]
        if self.default is not None:
            tagged_branches.append(("base", base_state))
        for branch_tag, branch in tagged_branches:
            if id(branch) in active_branch_ids:
                _merge_namespaced_meta_dict(
                    merged_meta=merged_meta,
                    parent_meta=state.meta,
                    branch_meta=branch.meta,
                    meta_key="packed_mixtures",
                    prefix=f"switch.{branch_tag}",
                    context=f"Switch ({branch_tag})",
                )
                for ck_key in branch.meta.get("_upstream_coupling_keys", []):
                    target_uck = merged_meta.setdefault("_upstream_coupling_keys", [])
                    if ck_key not in target_uck:
                        target_uck.append(ck_key)
                for ck_key in UPSTREAM_TARGET_COUPLING_KEYS:
                    if ck_key in branch.meta and ck_key not in state.meta:
                        target_uck = merged_meta.setdefault("_upstream_coupling_keys", [])
                        if ck_key not in target_uck:
                            target_uck.append(ck_key)
                _propagate_role_firewall_meta(
                    merged_meta, branch.meta, parent_meta=state.meta, propagate_fx_meta=False
                )
            for mn in branch.meta.get("_matched_intervention_nodes", []):
                target_mn = merged_meta.setdefault("_matched_intervention_nodes", [])
                if mn not in target_mn:
                    target_mn.append(mn)
            for ck in branch.meta.get("_consumed_preloaded_shards", []):
                target_ck = merged_meta.setdefault("_consumed_preloaded_shards", [])
                if ck not in target_ck:
                    target_ck.append(ck)
        _merge_oracle_and_shard_meta(
            merged_meta=merged_meta,
            parent_meta=state.meta,
            branch_metas=[branch.meta for branch in all_branches],
            merge_provenance=True,
        )

        merged_data = dict(state.data)
        sample_marker = f"{SAMPLES_PREFIX}/"
        for key in new_keys:
            merged_val = base_state.data[key]
            if sample_marker in key and not isinstance(merged_val, (torch.Tensor, EventBatch, ChannelContract)):
                # Non-tensor shard provenance strings/dicts are merged via shard_provenance.
                continue
            for case_id, candidate in candidates.items():
                mask = masks[case_id]
                candidate_val = candidate.data[key]
                if isinstance(merged_val, torch.Tensor):
                    if not isinstance(candidate_val, torch.Tensor):
                        raise TypeError(
                            f"Switch candidate '{key}' type mismatch: "
                            f"expected Tensor, got {type(candidate_val).__name__}."
                        )
                    if candidate_val.shape != merged_val.shape:
                        raise ValueError(
                            f"Switch candidate '{key}' shape mismatch. "
                            f"{candidate_val.shape} vs {merged_val.shape}."
                        )
                    updated = merged_val.clone()
                    updated[mask] = candidate_val[mask]
                    merged_val = updated
                elif isinstance(merged_val, EventBatch):
                    if not isinstance(candidate_val, EventBatch):
                        raise TypeError(
                            f"Switch candidate '{key}' type mismatch: "
                            f"expected EventBatch, got {type(candidate_val).__name__}."
                        )
                    merged_val = events_select(merged_val, candidate_val, mask)
                elif isinstance(merged_val, ChannelContract):
                    if not isinstance(candidate_val, ChannelContract):
                        raise TypeError(
                            f"Switch candidate '{key}' type mismatch: "
                            f"expected ChannelContract, got {type(candidate_val).__name__}."
                        )
                    merged_val = _contract_select(merged_val, candidate_val, mask)
                else:
                    raise TypeError(
                        f"Switch does not support merging type {type(merged_val).__name__}."
                    )
            merged_data[key] = merged_val

        # Merge internal legacy mask tensors strictly with owner validation (M45 / Seat 1 M1 / Claude M3).
        for mk, owner_k in _INTERNAL_MASK_OWNER_KEYS.items():
            changed_branches = []
            for br in active_branches:
                _, _, mk_bef, ow_bef = br_snaps[id(br)]
                if br.data.get(mk) is not mk_bef.get(mk) or br.meta.get(owner_k) != ow_bef.get(owner_k):
                    changed_branches.append(br)
            if not changed_branches:
                continue
            owners = {br.meta.get(owner_k) for br in changed_branches}
            present_tensors = [
                br.data[mk]
                for br in changed_branches
                if isinstance(br.data.get(mk), torch.Tensor) and br.data[mk].dtype == torch.bool
            ]
            widths = {int(t.shape[1]) for t in present_tensors if t.ndim == 2}
            single_owner = next(iter(owners)) if len(owners) == 1 else None
            if (
                isinstance(single_owner, str)
                and single_owner != "__stale__"
                and present_tensors
                and len(widths) == 1
                and all(t.ndim == 2 and t.shape[0] == state.batch_size for t in present_tensors)
            ):
                mk_w = next(iter(widths))
                base_mk = base_state.data.get(mk)
                if (
                    isinstance(base_mk, torch.Tensor)
                    and base_mk.dtype == torch.bool
                    and base_mk.shape == (state.batch_size, mk_w)
                ):
                    merged_mk = base_mk.clone()
                else:
                    merged_mk = torch.zeros((state.batch_size, mk_w), dtype=torch.bool, device=state.device)
                for case_id, candidate in candidates.items():
                    m_sw = masks[case_id]
                    cand_mk = candidate.data.get(mk)
                    if (
                        isinstance(cand_mk, torch.Tensor)
                        and cand_mk.dtype == torch.bool
                        and cand_mk.shape == (state.batch_size, mk_w)
                    ):
                        merged_mk[m_sw] = cand_mk[m_sw]
                    else:
                        merged_mk[m_sw] = False
                merged_data[mk] = merged_mk
                merged_meta[owner_k] = single_owner
            else:
                merged_meta[owner_k] = "__stale__"

        # Merge _effects_forecast_meta_by_key row-wise only for keys changed/evicted relative to each
        # active branch's cloned pre-call snapshot (M39 / L37 / R17 M1).
        par_fx_sw = state.meta.get("_effects_forecast_meta_by_key")
        par_fx_sw_d = par_fx_sw if isinstance(par_fx_sw, dict) else {}
        sw_fx_keys: set[str] = set()
        for br in active_branches:
            fx_bef, _, _, _ = br_snaps[id(br)]
            bfx = br.meta.get("_effects_forecast_meta_by_key")
            bfx_d = bfx if isinstance(bfx, dict) else {}
            for fk in set(fx_bef.keys()) | set(bfx_d.keys()):
                if bfx_d.get(fk) is not fx_bef.get(fk):
                    sw_fx_keys.add(fk)
        if sw_fx_keys:
            dst_fx_sw = dict(par_fx_sw_d)
            for fk in sorted(sw_fx_keys):
                present_br_fx = [
                    br.meta["_effects_forecast_meta_by_key"][fk]
                    for br in active_branches
                    if isinstance(br.meta.get("_effects_forecast_meta_by_key"), dict)
                    and isinstance(br.meta["_effects_forecast_meta_by_key"].get(fk), dict)
                ]
                if not present_br_fx:
                    dst_fx_sw.pop(fk, None)
                    continue
                ref_sig = merged_data.get(fk)
                ref_w = int(ref_sig.shape[1]) if (isinstance(ref_sig, torch.Tensor) and ref_sig.ndim == 3) else None
                base_fx_m = base_state.meta.get("_effects_forecast_meta_by_key", {})
                base_fx_e = base_fx_m.get(fk) if isinstance(base_fx_m, dict) else None
                if ref_w is None:
                    continue
                def _br_tensor(fx_e: Any, field: str, width: int) -> torch.Tensor:
                    if isinstance(fx_e, dict) and isinstance(fx_e.get(field), torch.Tensor):
                        t = fx_e[field]
                        if t.ndim == 2 and t.shape == (state.batch_size, width):
                            return t
                    return torch.zeros((state.batch_size, width), dtype=torch.bool, device=state.device)
                asm_ex = _br_tensor(base_fx_e, "full_exact_mask", ref_w).clone()
                any_al = any(isinstance(e.get("always_exempt"), torch.Tensor) for e in present_br_fx)
                asm_al = _br_tensor(base_fx_e, "always_exempt", ref_w).clone() if any_al else None
                any_fn = any(isinstance(e.get("forecast_noised_mask"), torch.Tensor) for e in present_br_fx)
                asm_fn = _br_tensor(base_fx_e, "forecast_noised_mask", ref_w).clone() if any_fn else None
                cov_ws = {
                    int(e["non_raw_role_mask"].shape[1])
                    for e in present_br_fx
                    if isinstance(e.get("non_raw_role_mask"), torch.Tensor) and e["non_raw_role_mask"].ndim == 2
                }
                any_nr = len(cov_ws) == 1
                nr_w = next(iter(cov_ws)) if any_nr else 0
                asm_nr = _br_tensor(base_fx_e, "non_raw_role_mask", nr_w).clone() if any_nr else None
                fam_id_ws = {
                    int(e["driver_family_ids"].shape[1])
                    for e in present_br_fx
                    if isinstance(e.get("driver_family_ids"), torch.Tensor) and e["driver_family_ids"].ndim == 2
                }
                can_merge_fids = (
                    len(fam_id_ws) == 1
                    and len(present_br_fx) == len(active_branches)
                    and all(isinstance(e.get("driver_family_ids"), torch.Tensor) for e in present_br_fx)
                )
                fid_w = next(iter(fam_id_ws)) if can_merge_fids else 0
                union_names, fid_remap = _build_family_vocab_union(present_br_fx) if can_merge_fids else ([], {})
                asm_fids: torch.Tensor | None = None
                if can_merge_fids:
                    init_fx_e = (
                        base_fx_e
                        if (
                            isinstance(base_fx_e, dict)
                            and isinstance(base_fx_e.get("driver_family_ids"), torch.Tensor)
                            and base_fx_e["driver_family_ids"].shape == (state.batch_size, fid_w)
                        )
                        else present_br_fx[0]
                    )
                    if isinstance(init_fx_e, dict) and isinstance(init_fx_e.get("driver_family_ids"), torch.Tensor):
                        if init_fx_e["driver_family_ids"].shape == (state.batch_size, fid_w):
                            asm_fids = _remap_family_ids(
                                init_fx_e["driver_family_ids"],
                                tuple(init_fx_e.get("driver_family_names", ())),
                                fid_remap,
                            ).clone()
                for case_id, candidate in candidates.items():
                    m_sw = masks[case_id]
                    cfx_m = candidate.meta.get("_effects_forecast_meta_by_key", {})
                    cfx_e = cfx_m.get(fk) if isinstance(cfx_m, dict) else None
                    asm_ex[m_sw] = _br_tensor(cfx_e, "full_exact_mask", ref_w)[m_sw]
                    if asm_al is not None:
                        asm_al[m_sw] = _br_tensor(cfx_e, "always_exempt", ref_w)[m_sw]
                    if asm_fn is not None:
                        asm_fn[m_sw] = _br_tensor(cfx_e, "forecast_noised_mask", ref_w)[m_sw]
                    if asm_nr is not None:
                        asm_nr[m_sw] = _br_tensor(cfx_e, "non_raw_role_mask", nr_w)[m_sw]
                    if asm_fids is not None and isinstance(cfx_e, dict) and isinstance(cfx_e.get("driver_family_ids"), torch.Tensor):
                        if cfx_e["driver_family_ids"].shape == (state.batch_size, fid_w):
                            asm_fids[m_sw] = _remap_family_ids(
                                cfx_e["driver_family_ids"],
                                tuple(cfx_e.get("driver_family_names", ())),
                                fid_remap,
                            )[m_sw]
                sw_entry: dict[str, Any] = {
                    "out_key": fk,
                    "full_exact_mask": asm_ex,
                    "always_exempt": asm_al,
                    "forecast_noised_mask": asm_fn,
                    "non_raw_role_mask": asm_nr,
                    "link_state": (
                        present_br_fx[0].get("link_state")
                        if (len(present_br_fx) == 1 and len(active_branches) == 1)
                        else None
                    ),
                }
                if asm_fids is not None:
                    sw_entry["driver_family_names"] = union_names
                    sw_entry["driver_family_ids"] = asm_fids
                dst_fx_sw[fk] = sw_entry
            merged_meta["_effects_forecast_meta_by_key"] = dst_fx_sw

        # Merge _calendar_exempt_cov_mask_by_key row-wise for renamed/branch covariates (Claude M2 / R17 M1).
        par_cal_sw = state.meta.get("_calendar_exempt_cov_mask_by_key")
        par_cal_sw_d = par_cal_sw if isinstance(par_cal_sw, dict) else {}
        sw_cal_keys: set[str] = set()
        for br in active_branches:
            _, cal_bef, _, _ = br_snaps[id(br)]
            bcal = br.meta.get("_calendar_exempt_cov_mask_by_key")
            bcal_d = bcal if isinstance(bcal, dict) else {}
            for ck in set(cal_bef.keys()) | set(bcal_d.keys()):
                if bcal_d.get(ck) is not cal_bef.get(ck):
                    sw_cal_keys.add(ck)
        if sw_cal_keys:
            dst_cal_sw = dict(par_cal_sw_d)
            for ck in sorted(sw_cal_keys):
                present_cal = [
                    br.meta["_calendar_exempt_cov_mask_by_key"][ck]
                    for br in active_branches
                    if isinstance(br.meta.get("_calendar_exempt_cov_mask_by_key"), dict)
                    and isinstance(br.meta["_calendar_exempt_cov_mask_by_key"].get(ck), torch.Tensor)
                ]
                if not present_cal:
                    dst_cal_sw.pop(ck, None)
                    continue
                cal_ws = {int(t.shape[1]) for t in present_cal if t.ndim == 2}
                if len(cal_ws) != 1 or any(t.ndim != 2 or t.shape[0] != state.batch_size for t in present_cal):
                    raise ValueError(
                        f"Switch '_calendar_exempt_cov_mask_by_key[{ck!r}]' width mismatch across branches: "
                        f"{[tuple(t.shape) for t in present_cal]}."
                    )
                cw = next(iter(cal_ws))
                base_cal_m = base_state.meta.get("_calendar_exempt_cov_mask_by_key", {})
                base_ct = base_cal_m.get(ck) if isinstance(base_cal_m, dict) else None
                asm_cal = (
                    base_ct.clone()
                    if (isinstance(base_ct, torch.Tensor) and base_ct.shape == (state.batch_size, cw))
                    else torch.zeros((state.batch_size, cw), dtype=torch.bool, device=state.device)
                )
                for case_id, candidate in candidates.items():
                    m_sw = masks[case_id]
                    ccal_m = candidate.meta.get("_calendar_exempt_cov_mask_by_key", {})
                    ct = ccal_m.get(ck) if isinstance(ccal_m, dict) else None
                    if isinstance(ct, torch.Tensor) and ct.shape == (state.batch_size, cw):
                        asm_cal[m_sw] = ct[m_sw]
                    else:
                        asm_cal[m_sw] = False
                dst_cal_sw[ck] = asm_cal
            merged_meta["_calendar_exempt_cov_mask_by_key"] = dst_cal_sw

        # Merge _forecast_noised_mask_by_key row-wise for standalone forecasts inside Switch (M3 / R17 M1).
        par_fn_sw = state.meta.get("_forecast_noised_mask_by_key")
        par_fn_sw_d = par_fn_sw if isinstance(par_fn_sw, dict) else {}
        sw_fn_keys: set[str] = set()
        for br in active_branches:
            fn_bef, _, _, _ = br_extra_snaps[id(br)]
            bfn = br.meta.get("_forecast_noised_mask_by_key")
            bfn_d = bfn if isinstance(bfn, dict) else {}
            for fk in set(fn_bef.keys()) | set(bfn_d.keys()):
                if bfn_d.get(fk) is not fn_bef.get(fk):
                    sw_fn_keys.add(fk)
        if sw_fn_keys:
            dst_fn_sw = dict(par_fn_sw_d)
            for fk in sorted(sw_fn_keys):
                present_fn_sw = [
                    br.meta["_forecast_noised_mask_by_key"][fk]["mask"]
                    for br in active_branches
                    if isinstance(br.meta.get("_forecast_noised_mask_by_key"), dict)
                    and isinstance(br.meta["_forecast_noised_mask_by_key"].get(fk), dict)
                    and isinstance(br.meta["_forecast_noised_mask_by_key"][fk].get("mask"), torch.Tensor)
                ]
                if not present_fn_sw:
                    dst_fn_sw.pop(fk, None)
                    continue
                fn_ws = {int(t.shape[1]) for t in present_fn_sw if t.ndim == 2}
                if len(fn_ws) == 1 and all(t.ndim == 2 and t.shape[0] == state.batch_size for t in present_fn_sw):
                    fw_sw = next(iter(fn_ws))
                    base_fn_e = base_state.meta.get("_forecast_noised_mask_by_key", {}).get(fk) if isinstance(base_state.meta.get("_forecast_noised_mask_by_key"), dict) else None
                    base_ft = base_fn_e.get("mask") if isinstance(base_fn_e, dict) else None
                    asm_fn_sw = (
                        base_ft.clone()
                        if (isinstance(base_ft, torch.Tensor) and base_ft.shape == (state.batch_size, fw_sw))
                        else torch.zeros((state.batch_size, fw_sw), dtype=torch.bool, device=state.device)
                    )
                    for case_id, candidate in candidates.items():
                        m_sw = masks[case_id]
                        cfn_e = candidate.meta.get("_forecast_noised_mask_by_key", {}).get(fk) if isinstance(candidate.meta.get("_forecast_noised_mask_by_key"), dict) else None
                        ft = cfn_e.get("mask") if isinstance(cfn_e, dict) else None
                        if isinstance(ft, torch.Tensor) and ft.shape == (state.batch_size, fw_sw):
                            asm_fn_sw[m_sw] = ft[m_sw]
                        else:
                            asm_fn_sw[m_sw] = False
                    dst_fn_sw[fk] = {"mask": asm_fn_sw}
            merged_meta["_forecast_noised_mask_by_key"] = dst_fn_sw

        # Merge _covariate_{link_state,driver_meta,roles}_by_key across active Switch branches (H1 / H2 / M1).
        for snap_idx, (cov_mk, tombstone) in enumerate(
            (
                ("_covariate_link_state_by_key", None),
                ("_covariate_driver_meta_by_key", {}),
                ("_covariate_roles_by_key", {}),
            ),
            start=1,
        ):
            par_cm_sw = state.meta.get(cov_mk)
            par_cm_sw_d = par_cm_sw if isinstance(par_cm_sw, dict) else {}
            sw_cm_keys: set[str] = set()
            for br in active_branches:
                bef_cm = br_extra_snaps[id(br)][snap_idx]
                bcm = br.meta.get(cov_mk)
                bcm_d = bcm if isinstance(bcm, dict) else {}
                for ck in set(bef_cm.keys()) | set(bcm_d.keys()):
                    if bcm_d.get(ck) is not bef_cm.get(ck):
                        sw_cm_keys.add(ck)
            if sw_cm_keys:
                dst_cm_sw = dict(par_cm_sw_d)
                for ck in sorted(sw_cm_keys):
                    present_cm = [
                        br.meta[cov_mk][ck]
                        for br in active_branches
                        if isinstance(br.meta.get(cov_mk), dict)
                        and isinstance(br.meta[cov_mk].get(ck), dict)
                        and br.meta[cov_mk][ck]
                    ]
                    if not present_cm:
                        dst_cm_sw[ck] = tombstone
                        continue
                    if cov_mk == "_covariate_link_state_by_key" and any(
                        bool(d.get("__incompatible_roles__")) for d in present_cm
                    ):
                        dst_cm_sw[ck] = {"__incompatible_roles__": True, "out_key": ck}
                        continue
                    if len(present_cm) == 1 and len(active_branches) == 1:
                        out_cm = dict(present_cm[0])
                        out_cm["out_key"] = ck
                        if cov_mk == "_covariate_link_state_by_key":
                            out_cm["_prefer_keyed_over_legacy"] = True
                        dst_cm_sw[ck] = out_cm
                    elif (
                        len(present_cm) == len(active_branches)
                        and len({_cov_meta_structural_sig(d) for d in present_cm}) == 1
                    ):
                        if cov_mk == "_covariate_link_state_by_key":
                            incomp_reason = _has_incompatible_optional_struct_tensors(present_cm)
                            if incomp_reason is not None:
                                raise ValueError(
                                    f"Switch active branches have {incomp_reason} for '{ck}'."
                                )
                        first_cm = dict(present_cm[0])
                        first_cm["out_key"] = ck
                        has_f = all(isinstance(d.get("driver_family_ids"), torch.Tensor) and d["driver_family_ids"].ndim == 2 for d in present_cm)
                        f_ws = {int(d["driver_family_ids"].shape[1]) for d in present_cm} if has_f else set()
                        u_names, f_remap = _build_family_vocab_union(present_cm) if (has_f and len(f_ws) == 1) else ([], {})
                        if has_f and len(f_ws) == 1:
                            first_cm["driver_family_names"] = u_names
                        for field in list(first_cm.keys()):
                            if field in ("out_key", "source_id", "driver_family_names"):
                                continue
                            val0 = first_cm[field]
                            if field in ("indirect_max_lag", "consequence_max_lag", "cat_max_classes"):
                                if all(
                                    isinstance(d.get(field), int) and not isinstance(d.get(field), bool)
                                    for d in present_cm
                                ):
                                    first_cm[field] = max(int(d[field]) for d in present_cm)
                                continue
                            if field in ("indirect_specs", "indirect_edges") and isinstance(val0, list):
                                merged_ind: list[dict[str, Any]] = []
                                ok_ind = all(isinstance(d.get(field), list) and len(d[field]) == len(val0) for d in present_cm)
                                if ok_ind:
                                    for i_sp, sp0 in enumerate(val0):
                                        if not isinstance(sp0, dict):
                                            continue
                                        sp_m = dict(sp0)
                                        for sk, sv0 in list(sp_m.items()):
                                            if isinstance(sv0, torch.Tensor) and sv0.ndim >= 1 and sv0.shape[0] == state.batch_size:
                                                base_cm_d = base_state.meta.get(cov_mk, {}).get(ck) if isinstance(base_state.meta.get(cov_mk), dict) else None
                                                base_ind = base_cm_d.get(field) if isinstance(base_cm_d, dict) else None
                                                bt = base_ind[i_sp].get(sk) if (isinstance(base_ind, list) and i_sp < len(base_ind) and isinstance(base_ind[i_sp], dict)) else None
                                                asm_st = (bt if isinstance(bt, torch.Tensor) and bt.shape == sv0.shape else sv0).clone()
                                                for case_id, candidate in candidates.items():
                                                    m_sw = masks[case_id]
                                                    cc_d = candidate.meta.get(cov_mk, {}).get(ck) if isinstance(candidate.meta.get(cov_mk), dict) else None
                                                    c_ind = cc_d.get(field) if isinstance(cc_d, dict) else None
                                                    ct = c_ind[i_sp].get(sk) if (isinstance(c_ind, list) and i_sp < len(c_ind) and isinstance(c_ind[i_sp], dict)) else None
                                                    if isinstance(ct, torch.Tensor) and ct.shape == sv0.shape:
                                                        asm_st[m_sw] = ct[m_sw]
                                                sp_m[sk] = asm_st
                                        merged_ind.append(sp_m)
                                    first_cm[field] = merged_ind
                            elif field == "intermediate_base" and isinstance(val0, dict):
                                if all(isinstance(d.get(field), dict) and set(d[field].keys()) == set(val0.keys()) for d in present_cm):
                                    ib_m: dict[Any, Any] = {}
                                    for ib_k, ib_v0 in val0.items():
                                        if isinstance(ib_v0, torch.Tensor) and ib_v0.ndim >= 1 and ib_v0.shape[0] == state.batch_size:
                                            base_cm_d = base_state.meta.get(cov_mk, {}).get(ck) if isinstance(base_state.meta.get(cov_mk), dict) else None
                                            bt = base_cm_d.get(field, {}).get(ib_k) if (isinstance(base_cm_d, dict) and isinstance(base_cm_d.get(field), dict)) else None
                                            asm_ib = (bt if isinstance(bt, torch.Tensor) and bt.shape == ib_v0.shape else ib_v0).clone()
                                            for case_id, candidate in candidates.items():
                                                m_sw = masks[case_id]
                                                cc_d = candidate.meta.get(cov_mk, {}).get(ck) if isinstance(candidate.meta.get(cov_mk), dict) else None
                                                ct = cc_d.get(field, {}).get(ib_k) if (isinstance(cc_d, dict) and isinstance(cc_d.get(field), dict)) else None
                                                if isinstance(ct, torch.Tensor) and ct.shape == ib_v0.shape:
                                                    asm_ib[m_sw] = ct[m_sw]
                                            ib_m[ib_k] = asm_ib
                                        else:
                                            ib_m[ib_k] = ib_v0
                                    first_cm[field] = ib_m
                            elif isinstance(val0, torch.Tensor) and val0.ndim >= 1 and val0.shape[0] == state.batch_size:
                                if all(isinstance(d.get(field), torch.Tensor) and d[field].shape == val0.shape for d in present_cm):
                                    base_cm_d = base_state.meta.get(cov_mk, {}).get(ck) if isinstance(base_state.meta.get(cov_mk), dict) else None
                                    base_t = base_cm_d.get(field) if isinstance(base_cm_d, dict) else None
                                    if field == "driver_family_ids" and has_f and len(f_ws) == 1 and isinstance(base_t, torch.Tensor):
                                        asm_t = _remap_family_ids(base_t, tuple(base_cm_d.get("driver_family_names", ())), f_remap).clone()
                                    else:
                                        asm_t = (base_t if isinstance(base_t, torch.Tensor) and base_t.shape == val0.shape else val0).clone()
                                    for case_id, candidate in candidates.items():
                                        m_sw = masks[case_id]
                                        cc_d = candidate.meta.get(cov_mk, {}).get(ck) if isinstance(candidate.meta.get(cov_mk), dict) else None
                                        ct = cc_d.get(field) if isinstance(cc_d, dict) else None
                                        if isinstance(ct, torch.Tensor) and ct.shape == val0.shape:
                                            if field == "driver_family_ids" and has_f and len(f_ws) == 1:
                                                ct = _remap_family_ids(ct, tuple(cc_d.get("driver_family_names", ())), f_remap)
                                            asm_t[m_sw] = ct[m_sw]
                                    first_cm[field] = asm_t
                        first_cm.pop("source_id", None)
                        if cov_mk == "_covariate_link_state_by_key":
                            first_cm["_prefer_keyed_over_legacy"] = True
                        dst_cm_sw[ck] = first_cm
                    elif cov_mk == "_covariate_link_state_by_key" and any(_has_non_calendar_special_roles(d) for d in present_cm):
                        raise ValueError(
                            f"Switch active branches have incompatible covariate structural role layouts for '{ck}'."
                        )
                    else:
                        dst_cm_sw[ck] = tombstone
                merged_meta[cov_mk] = dst_cm_sw

        par_ev_sw = set(state.meta.get("_forecast_exact_evicted_keys", ()))
        par_ev_rows_sw = (
            dict(state.meta["_forecast_exact_evicted_rows_by_key"])
            if isinstance(state.meta.get("_forecast_exact_evicted_rows_by_key"), dict)
            else {}
        )
        sw_ev_add: set[str] = set()
        for br in active_branches:
            sw_ev_add |= set(br.meta.get("_forecast_exact_evicted_keys", ())) - par_ev_sw
        sw_ev_check = sw_ev_add | (par_ev_sw & set(par_ev_rows_sw.keys()))
        if sw_ev_check:
            merged_meta["_forecast_exact_evicted_keys"] = sorted(par_ev_sw | sw_ev_add)
            dst_ev_rows_sw = dict(par_ev_rows_sw)
            for ek in sorted(sw_ev_check):
                ev_r_sw = torch.zeros((state.batch_size,), dtype=torch.bool, device=state.device)
                for case_id, candidate in candidates.items():
                    m_sw = masks[case_id]
                    if not bool(m_sw.any().item()):
                        continue
                    if ek in candidate.meta.get("_forecast_exact_evicted_keys", ()):
                        cand_er_m = candidate.meta.get("_forecast_exact_evicted_rows_by_key")
                        cand_er = cand_er_m.get(ek) if isinstance(cand_er_m, dict) else None
                        if isinstance(cand_er, torch.Tensor) and cand_er.shape == (state.batch_size,):
                            ev_r_sw[m_sw] = cand_er.to(device=state.device, dtype=torch.bool)[m_sw]
                        else:
                            ev_r_sw[m_sw] = True
                if self.default is not None:
                    def_m = ~any_case_mask
                    if bool(def_m.any().item()) and ek in base_state.meta.get("_forecast_exact_evicted_keys", ()):
                        base_er_m = base_state.meta.get("_forecast_exact_evicted_rows_by_key")
                        base_er = base_er_m.get(ek) if isinstance(base_er_m, dict) else None
                        if isinstance(base_er, torch.Tensor) and base_er.shape == (state.batch_size,):
                            ev_r_sw[def_m] = base_er.to(device=state.device, dtype=torch.bool)[def_m]
                        else:
                            ev_r_sw[def_m] = True
                if bool(ev_r_sw.all().item()):
                    dst_ev_rows_sw.pop(ek, None)
                else:
                    dst_ev_rows_sw[ek] = ev_r_sw
            if dst_ev_rows_sw or "_forecast_exact_evicted_rows_by_key" in merged_meta:
                merged_meta["_forecast_exact_evicted_rows_by_key"] = dst_ev_rows_sw

        # Reconcile fluid_queue_coupled only when an active branch changed it or overwrote its owned key (R20-R25).
        par_fq_sw = state.meta.get("fluid_queue_coupled")
        par_fq_ok_sw = (par_fq_sw.get("out_key") or "latent") if isinstance(par_fq_sw, dict) else None

        def _fq_unchanged_sw(fq_obj: Any) -> bool:
            if fq_obj is par_fq_sw:
                return True
            if not isinstance(par_fq_sw, dict) or not isinstance(fq_obj, dict):
                return not isinstance(par_fq_sw, dict) and not isinstance(fq_obj, dict)
            if (
                bool(fq_obj.get("__stale__")) != bool(par_fq_sw.get("__stale__"))
                or (fq_obj.get("out_key") or "latent") != (par_fq_sw.get("out_key") or "latent")
                or fq_obj.get("source_id") != par_fq_sw.get("source_id")
                or fq_obj.get("_fq_diag_node_name") != par_fq_sw.get("_fq_diag_node_name")
                or tuple(fq_obj.get("observable_names", ())) != tuple(par_fq_sw.get("observable_names", ()))
            ):
                return False
            for tk in ("observable_ids", "_fq_row_sha256"):
                pt = par_fq_sw.get(tk)
                bt = fq_obj.get(tk)
                if pt is bt:
                    continue
                if not isinstance(pt, torch.Tensor) or not isinstance(bt, torch.Tensor):
                    return False
                if pt.shape != bt.shape or pt.dtype != bt.dtype or not torch.equal(pt.to(device=bt.device), bt):
                    return False
            return True

        br_fqs_sw = [br.meta.get("fluid_queue_coupled") for br in active_branches]
        sw_touches_fq = (
            (par_fq_ok_sw is not None and par_fq_ok_sw in new_keys)
            or any(not _fq_unchanged_sw(fq) for fq in br_fqs_sw)
        )
        if sw_touches_fq:
            parsed_sw = [
                _validate_fq_provenance(br.meta.get("fluid_queue_coupled"), br.meta, br.data, expected_batch_size=state.batch_size)
                for br in active_branches
            ]
            parsed_by_br_sw = {id(br): p for br, p in zip(active_branches, parsed_sw, strict=True)}
            if all(p is not None for p in parsed_sw):
                valid_sw = [p for p in parsed_sw if p is not None]
                fq_keys_sw = {p.out_key for p in valid_sw}
                fq_names_sw = {tuple(p.obs_names) for p in valid_sw}
                fq_ws_sw = {int(p.obs_ids.shape[1]) for p in valid_sw}
                if len(fq_keys_sw) == 1 and len(fq_names_sw) == 1 and len(fq_ws_sw) == 1:
                    first_p = valid_sw[0]
                    asm_oids_sw = first_p.obs_ids.clone()
                    asm_dig_sw = first_p.row_sha256.clone()
                    for case_id, candidate in candidates.items():
                        m_sw = masks[case_id]
                        if bool(m_sw.any().item()):
                            p_br = parsed_by_br_sw[id(candidate)]
                            assert p_br is not None
                            asm_oids_sw[m_sw] = p_br.obs_ids[m_sw]
                            asm_dig_sw[m_sw] = p_br.row_sha256[m_sw]
                    if self.default is not None and bool((~any_case_mask).any().item()):
                        p_def = parsed_by_br_sw[id(base_state)]
                        assert p_def is not None
                        asm_oids_sw[~any_case_mask] = p_def.obs_ids[~any_case_mask]
                        asm_dig_sw[~any_case_mask] = p_def.row_sha256[~any_case_mask]
                    fq_ok_sw = next(iter(fq_keys_sw))
                    obs_names_sw = next(iter(fq_names_sw))
                    diag_names_sw = {p.diag_node_name for p in valid_sw if p.diag_node_name}
                    diag_sw = next(iter(diag_names_sw)) if len(diag_names_sw) == 1 else None
                    preserve_sw = _is_fq_passthrough(
                        par_fq_sw,
                        state.meta.get("_signal_source_id"),
                        fq_ok_merged=fq_ok_sw,
                        obs_names_merged=obs_names_sw,
                        asm_ids=asm_oids_sw,
                        asm_dig=asm_dig_sw,
                    )
                    _update_fq_diagnostics(
                        merged_meta,
                        fq_ok=fq_ok_sw,
                        obs_names=list(obs_names_sw),
                        obs_ids=asm_oids_sw,
                        row_sha256=asm_dig_sw,
                        diag_node_name=diag_sw,
                        active_diag_names=diag_names_sw,
                        preserve_source_id=preserve_sw,
                        prior_branch_src_ids=({valid_sw[0].source_id} if len(valid_sw) == 1 else None),
                    )
                else:
                    merged_meta["fluid_queue_coupled"] = {"__stale__": True}
            else:
                merged_meta["fluid_queue_coupled"] = {"__stale__": True}
        # Reconcile per-contract KF authority across active Switch branches (R25-R26).
        auth_cks_sw: set[str] = set()
        for br in active_branches:
            b_auth = br.meta.get("_fq_kf_authority_by_contract")
            if isinstance(b_auth, dict):
                auth_cks_sw.update(b_auth.keys())
        par_auth_sw = state.meta.get("_fq_kf_authority_by_contract")
        if isinstance(par_auth_sw, dict):
            auth_cks_sw.update(par_auth_sw.keys())
        if auth_cks_sw:
            dst_auth_sw: dict[str, Any] = {}
            for ck in sorted(auth_cks_sw):
                if ck not in new_keys and not (isinstance(par_auth_sw, dict) and ck in par_auth_sw):
                    continue
                br_entries = [
                    br.meta["_fq_kf_authority_by_contract"].get(ck)
                    if isinstance(br.meta.get("_fq_kf_authority_by_contract"), dict)
                    else None
                    for br in active_branches
                ]
                sig_keys_sw = {
                    e["signal_key"]
                    for e in br_entries
                    if isinstance(e, dict) and isinstance(e.get("signal_key"), str)
                }
                asm_managed_sw = torch.zeros((state.batch_size,), dtype=torch.bool, device=state.device)
                for case_id, candidate in candidates.items():
                    m_sw = masks[case_id]
                    if not bool(m_sw.any().item()):
                        continue
                    ce_m = (
                        candidate.meta["_fq_kf_authority_by_contract"].get(ck)
                        if isinstance(candidate.meta.get("_fq_kf_authority_by_contract"), dict)
                        else None
                    )
                    if isinstance(ce_m, dict) and isinstance(ce_m.get("active_rows"), torch.Tensor):
                        asm_managed_sw[m_sw] = _auth_managed_rows(ce_m, ce_m["active_rows"]).to(device=state.device)[m_sw]
                if self.default is not None and bool((~any_case_mask).any().item()):
                    dm_sw = ~any_case_mask
                    de_m = (
                        base_state.meta["_fq_kf_authority_by_contract"].get(ck)
                        if isinstance(base_state.meta.get("_fq_kf_authority_by_contract"), dict)
                        else None
                    )
                    if isinstance(de_m, dict) and isinstance(de_m.get("active_rows"), torch.Tensor):
                        asm_managed_sw[dm_sw] = _auth_managed_rows(de_m, de_m["active_rows"]).to(device=state.device)[dm_sw]
                if len(sig_keys_sw) == 1:
                    s_key_sw = next(iter(sig_keys_sw))
                    asm_act_sw = torch.zeros((state.batch_size,), dtype=torch.bool, device=state.device)
                    asm_dig_a_sw = torch.zeros((state.batch_size, 32), dtype=torch.uint8, device=state.device)
                    for case_id, candidate in candidates.items():
                        m_sw = masks[case_id]
                        if not bool(m_sw.any().item()):
                            continue
                        ce = (
                            candidate.meta["_fq_kf_authority_by_contract"].get(ck)
                            if isinstance(candidate.meta.get("_fq_kf_authority_by_contract"), dict)
                            else None
                        )
                        if (
                            isinstance(ce, dict)
                            and ce.get("signal_key") == s_key_sw
                            and isinstance(ce.get("active_rows"), torch.Tensor)
                            and isinstance(ce.get("row_digests"), torch.Tensor)
                            and ce["row_digests"].shape == (state.batch_size, 32)
                        ):
                            asm_act_sw[m_sw] = ce["active_rows"].to(device=state.device, dtype=torch.bool)[m_sw]
                            asm_dig_a_sw[m_sw] = ce["row_digests"].to(device=state.device, dtype=torch.uint8)[m_sw]
                    if self.default is not None and bool((~any_case_mask).any().item()):
                        dm_sw = ~any_case_mask
                        de = (
                            base_state.meta["_fq_kf_authority_by_contract"].get(ck)
                            if isinstance(base_state.meta.get("_fq_kf_authority_by_contract"), dict)
                            else None
                        )
                        if (
                            isinstance(de, dict)
                            and de.get("signal_key") == s_key_sw
                            and isinstance(de.get("active_rows"), torch.Tensor)
                            and isinstance(de.get("row_digests"), torch.Tensor)
                            and de["row_digests"].shape == (state.batch_size, 32)
                        ):
                            asm_act_sw[dm_sw] = de["active_rows"].to(device=state.device, dtype=torch.bool)[dm_sw]
                            asm_dig_a_sw[dm_sw] = de["row_digests"].to(device=state.device, dtype=torch.uint8)[dm_sw]
                    if ck in new_keys and isinstance(merged_data.get(ck), ChannelContract):
                        if s_key_sw in merged_data and isinstance(merged_data[s_key_sw], torch.Tensor):
                            if bool((asm_managed_sw & asm_act_sw).any().item()):
                                cur_dig_sw = compute_fq_row_sha256(merged_data[s_key_sw]).to(device=state.device)
                                asm_act_sw = asm_act_sw & torch.all(cur_dig_sw == asm_dig_a_sw, dim=1)
                        else:
                            asm_act_sw = torch.zeros_like(asm_act_sw)
                        _revoke_fq_contract_rows(merged_data, ck, asm_managed_sw & ~asm_act_sw, meta=merged_meta)
                    elif (
                        isinstance(par_auth_sw, dict)
                        and isinstance(par_auth_sw.get(ck), dict)
                        and par_auth_sw[ck].get("signal_key") == s_key_sw
                        and s_key_sw in new_keys
                    ):
                        if int(state.meta.get("_in_graph_wrapper_depth", 0)) == 0:
                            _revoke_fq_contract_rows(merged_data, ck, asm_managed_sw & ~asm_act_sw, meta=merged_meta)
                    elif (
                        isinstance(par_auth_sw, dict)
                        and isinstance(par_auth_sw.get(ck), dict)
                        and par_auth_sw[ck].get("signal_key") == s_key_sw
                    ):
                        dst_auth_sw[ck] = par_auth_sw[ck]
                        continue
                    if bool(asm_managed_sw.any().item()):
                        dst_auth_sw[ck] = {
                            "signal_key": s_key_sw,
                            "row_digests": torch.where(asm_act_sw[:, None], asm_dig_a_sw, torch.zeros_like(asm_dig_a_sw)),
                            "active_rows": asm_act_sw & asm_managed_sw,
                            "managed_rows": asm_managed_sw,
                        }
                elif isinstance(par_auth_sw, dict) and ck in par_auth_sw and ck not in new_keys:
                    dst_auth_sw[ck] = par_auth_sw[ck]
                elif ck in new_keys and isinstance(merged_data.get(ck), ChannelContract):
                    _revoke_fq_contract_rows(merged_data, ck, asm_managed_sw, meta=merged_meta)
            if dst_auth_sw:
                merged_meta["_fq_kf_authority_by_contract"] = dst_auth_sw
            else:
                merged_meta.pop("_fq_kf_authority_by_contract", None)

        merged_y = dict(state.y)
        for key in new_y_keys:
            merged_val = base_state.y[key]
            for case_id, candidate in candidates.items():
                mask = masks[case_id]
                candidate_val = candidate.y[key]
                if not isinstance(merged_val, torch.Tensor) or not isinstance(
                    candidate_val, torch.Tensor
                ):
                    raise TypeError(
                        f"Switch label '{key}' must be a torch.Tensor across all branches."
                    )
                if candidate_val.shape != merged_val.shape:
                    raise ValueError(
                        f"Switch label '{key}' shape mismatch. "
                        f"{candidate_val.shape} vs {merged_val.shape}."
                    )
                updated = merged_val.clone()
                updated[mask] = candidate_val[mask]
                merged_val = updated
            merged_y[key] = merged_val

        return ProcessState(
            batch_size=state.batch_size,
            device=state.device,
            data=merged_data,
            y=merged_y,
            meta=merged_meta,
            interventions=state.interventions,
            preloaded_shards=state.preloaded_shards,
        )


class Parallel(ProcessOp):
    """Execute multiple branches and namespace their outputs."""

    def __init__(self, *, branches: dict[str, GraphSpec]) -> None:
        """Create a parallel op with named branches."""
        super().__init__()
        if not branches:
            raise ValueError("Parallel requires at least one branch.")
        branch_modules: dict[str, nn.Module] = {}
        self.branches: dict[str, ProcessOp] = {}
        for name, op in branches.items():
            _validate_module_key(name, context="Parallel branch")
            normalized = _normalize_graphspec(op)
            branch_modules[f"branch_{name}"] = normalized
            self.branches[name] = normalized
        self._branch_modules = nn.ModuleDict(branch_modules)

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Run branches in parallel and prefix their new keys and labels."""
        self._record_seed(state, rng)

        child_generators = rng_split(
            rng=rng,
            num_children=len(self.branches),
            device=state.device,
        )

        base_keys = set(state.data.keys())
        base_y_keys = set(state.y.keys())
        merged_data = dict(state.data)
        merged_y = dict(state.y)
        merged_meta = _clone_meta_value(state.meta)
        _preserve_parent_fx_map_refs(merged_meta, state.meta)
        trace_entries = merged_meta.setdefault("trace_seeds", [])
        branch_metas: list[dict[str, Any]] = []

        for (name, op), child_rng in zip(
            self.branches.items(),
            child_generators,
            strict=True,
        ):
            branch_state, branch_data_before, branch_y_snapshot = _clone_state(state)
            branch_state.meta["_rng_owned_by_graph"] = True
            branch_state.meta["_in_graph_wrapper_depth"] = int(branch_state.meta.get("_in_graph_wrapper_depth", 0)) + 1
            branch_state.meta["_parent_owned_y_keys"] = frozenset(state.y.keys())
            if "_next_signal_source_id" in merged_meta:
                branch_state.meta["_next_signal_source_id"] = merged_meta["_next_signal_source_id"]
            p_fx_bef = (
                dict(branch_state.meta["_effects_forecast_meta_by_key"])
                if isinstance(branch_state.meta.get("_effects_forecast_meta_by_key"), dict)
                else {}
            )
            p_cal_bef = (
                dict(branch_state.meta["_calendar_exempt_cov_mask_by_key"])
                if isinstance(branch_state.meta.get("_calendar_exempt_cov_mask_by_key"), dict)
                else {}
            )
            p_fn_bef = (
                dict(branch_state.meta["_forecast_noised_mask_by_key"])
                if isinstance(branch_state.meta.get("_forecast_noised_mask_by_key"), dict)
                else {}
            )
            p_ls_bef = (
                dict(branch_state.meta["_covariate_link_state_by_key"])
                if isinstance(branch_state.meta.get("_covariate_link_state_by_key"), dict)
                else {}
            )
            p_dm_bef = (
                dict(branch_state.meta["_covariate_driver_meta_by_key"])
                if isinstance(branch_state.meta.get("_covariate_driver_meta_by_key"), dict)
                else {}
            )
            p_rm_bef = (
                dict(branch_state.meta["_covariate_roles_by_key"])
                if isinstance(branch_state.meta.get("_covariate_roles_by_key"), dict)
                else {}
            )
            p_auth_bef = (
                dict(branch_state.meta["_fq_kf_authority_by_contract"])
                if isinstance(branch_state.meta.get("_fq_kf_authority_by_contract"), dict)
                else {}
            )
            candidate = op(branch_state, rng=child_rng)
            _check_parent_data_preserved(
                state.data, branch_data_before, candidate.data, context=f"Parallel branch '{name}'"
            )
            _check_parent_labels_preserved(
                branch_y_snapshot, candidate.y, context=f"Parallel branch '{name}'"
            )
            _check_label_snapshots_unmutated(
                state.y, candidate.y, context=f"Parallel branch '{name}'"
            )
            for key in set(candidate.data.keys()) - base_keys:
                if key in _INTERNAL_MASK_DATA_KEYS:
                    continue
                qualified = f"{name}.{key}"
                if qualified in merged_data:
                    raise ValueError(
                        f"Parallel branch '{name}' output '{qualified}' collides with existing data key."
                    )
                merged_data[qualified] = candidate.data[key]
            for key in set(candidate.y.keys()) - base_y_keys:
                qualified = f"{name}.{key}"
                if qualified in merged_y:
                    raise ValueError(
                        f"Parallel branch '{name}' label '{qualified}' collides with existing label key."
                    )
                merged_y[qualified] = candidate.y[key]
            _merge_namespaced_meta_dict(
                merged_meta=merged_meta,
                parent_meta=state.meta,
                branch_meta=candidate.meta,
                meta_key="enabled",
                prefix=name,
                context=f"Parallel branch '{name}'",
            )
            _merge_namespaced_meta_dict(
                merged_meta=merged_meta,
                parent_meta=state.meta,
                branch_meta=candidate.meta,
                meta_key="label_names",
                prefix=name,
                context=f"Parallel branch '{name}'",
            )
            parent_pm = set(state.meta.get("packed_mixture_keys", []))
            for pm_key in candidate.meta.get("packed_mixture_keys", []):
                if pm_key not in parent_pm:
                    qualified_pm = f"{name}.{pm_key}"
                    target_pm = merged_meta.setdefault("packed_mixture_keys", [])
                    if qualified_pm not in target_pm:
                        target_pm.append(qualified_pm)
            for mn in candidate.meta.get("_matched_intervention_nodes", []):
                target_mn = merged_meta.setdefault("_matched_intervention_nodes", [])
                if mn not in target_mn:
                    target_mn.append(mn)
            for ck in candidate.meta.get("_consumed_preloaded_shards", []):
                target_ck = merged_meta.setdefault("_consumed_preloaded_shards", [])
                if ck not in target_ck:
                    target_ck.append(ck)
            _merge_namespaced_meta_dict(
                merged_meta=merged_meta,
                parent_meta=state.meta,
                branch_meta=candidate.meta,
                meta_key="packed_mixtures",
                prefix=name,
                context=f"Parallel branch '{name}'",
            )
            for ck_key in candidate.meta.get("_upstream_coupling_keys", []):
                target_uck = merged_meta.setdefault("_upstream_coupling_keys", [])
                if ck_key not in target_uck:
                    target_uck.append(ck_key)
            for ck_key in UPSTREAM_TARGET_COUPLING_KEYS:
                if ck_key in candidate.meta and ck_key not in state.meta:
                    target_uck = merged_meta.setdefault("_upstream_coupling_keys", [])
                    if ck_key not in target_uck:
                        target_uck.append(ck_key)
            _merge_namespaced_meta_dict(
                merged_meta=merged_meta,
                parent_meta=state.meta,
                branch_meta=candidate.meta,
                meta_key="shard_provenance",
                prefix=name,
                context=f"Parallel branch '{name}'",
            )
            _propagate_role_firewall_meta(
                merged_meta,
                candidate.meta,
                parent_meta=state.meta,
                key_prefix=name,
                parent_data_keys=base_keys,
                fx_before=p_fx_bef,
                cal_before=p_cal_bef,
                fn_before=p_fn_bef,
                ls_before=p_ls_bef,
                dm_before=p_dm_bef,
                rm_before=p_rm_bef,
                auth_before=p_auth_bef,
            )
            _enforce_fq_kf_authority_keys(
                merged_meta,
                merged_data,
                {f"{name}.{k}" for k in (set(candidate.data.keys()) - base_keys) if k not in _INTERNAL_MASK_DATA_KEYS},
            )
            branch_metas.append(candidate.meta)
            trace_entries.extend(_new_trace_entries(state.meta, candidate.meta))

        _merge_oracle_and_shard_meta(
            merged_meta=merged_meta,
            parent_meta=state.meta,
            branch_metas=branch_metas,
            merge_provenance=False,
        )
        return ProcessState(
            batch_size=state.batch_size,
            device=state.device,
            data=merged_data,
            y=merged_y,
            meta=merged_meta,
            interventions=state.interventions,
            preloaded_shards=state.preloaded_shards,
        )


class Scope(ProcessOp):
    """Prefix writes from a subgraph to avoid key collisions."""

    def __init__(self, *, prefix: str, op: GraphSpec) -> None:
        """Create a scope that prefixes new keys from a subgraph."""
        super().__init__()
        if not prefix:
            raise ValueError("Scope prefix must be non-empty.")
        self.prefix = prefix
        self.op = _normalize_graphspec(op)

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Run a subgraph and add a prefix to its new outputs and labels."""
        self._record_seed(state, rng)
        branch_state, branch_data_before, branch_y_snapshot = _clone_state(state)
        branch_state.meta["_in_graph_wrapper_depth"] = int(branch_state.meta.get("_in_graph_wrapper_depth", 0)) + 1
        branch_state.meta["_parent_owned_y_keys"] = frozenset(state.y.keys())
        s_fx_bef = (
            dict(branch_state.meta["_effects_forecast_meta_by_key"])
            if isinstance(branch_state.meta.get("_effects_forecast_meta_by_key"), dict)
            else {}
        )
        s_cal_bef = (
            dict(branch_state.meta["_calendar_exempt_cov_mask_by_key"])
            if isinstance(branch_state.meta.get("_calendar_exempt_cov_mask_by_key"), dict)
            else {}
        )
        s_fn_bef = (
            dict(branch_state.meta["_forecast_noised_mask_by_key"])
            if isinstance(branch_state.meta.get("_forecast_noised_mask_by_key"), dict)
            else {}
        )
        s_ls_bef = (
            dict(branch_state.meta["_covariate_link_state_by_key"])
            if isinstance(branch_state.meta.get("_covariate_link_state_by_key"), dict)
            else {}
        )
        s_dm_bef = (
            dict(branch_state.meta["_covariate_driver_meta_by_key"])
            if isinstance(branch_state.meta.get("_covariate_driver_meta_by_key"), dict)
            else {}
        )
        s_rm_bef = (
            dict(branch_state.meta["_covariate_roles_by_key"])
            if isinstance(branch_state.meta.get("_covariate_roles_by_key"), dict)
            else {}
        )
        s_auth_bef = (
            dict(branch_state.meta["_fq_kf_authority_by_contract"])
            if isinstance(branch_state.meta.get("_fq_kf_authority_by_contract"), dict)
            else {}
        )
        candidate = self.op(branch_state, rng=rng)
        _check_parent_data_preserved(
            state.data, branch_data_before, candidate.data, context=f"Scope '{self.prefix}'"
        )
        _check_parent_labels_preserved(
            branch_y_snapshot, candidate.y, context=f"Scope '{self.prefix}'"
        )
        _check_label_snapshots_unmutated(
            state.y, candidate.y, context=f"Scope '{self.prefix}'"
        )
        base_keys = set(state.data.keys())
        base_y_keys = set(state.y.keys())
        merged_data = dict(state.data)
        merged_y = dict(state.y)
        merged_meta = _clone_meta_value(state.meta)
        _preserve_parent_fx_map_refs(merged_meta, state.meta)
        merged_meta.setdefault("trace_seeds", []).extend(
            _new_trace_entries(state.meta, candidate.meta)
        )
        for key in set(candidate.data.keys()) - base_keys:
            if key in _INTERNAL_MASK_DATA_KEYS:
                continue
            qualified = f"{self.prefix}.{key}"
            if qualified in merged_data:
                raise ValueError(
                    f"Scope '{self.prefix}' output '{qualified}' collides with existing data key."
                )
            merged_data[qualified] = candidate.data[key]
        for key in set(candidate.y.keys()) - base_y_keys:
            qualified = f"{self.prefix}.{key}"
            if qualified in merged_y:
                raise ValueError(
                    f"Scope '{self.prefix}' label '{qualified}' collides with existing label key."
                )
            merged_y[qualified] = candidate.y[key]
        _merge_namespaced_meta_dict(
            merged_meta=merged_meta,
            parent_meta=state.meta,
            branch_meta=candidate.meta,
            meta_key="enabled",
            prefix=self.prefix,
            context=f"Scope '{self.prefix}'",
        )
        _merge_namespaced_meta_dict(
            merged_meta=merged_meta,
            parent_meta=state.meta,
            branch_meta=candidate.meta,
            meta_key="label_names",
            prefix=self.prefix,
            context=f"Scope '{self.prefix}'",
        )
        parent_pm = set(state.meta.get("packed_mixture_keys", []))
        for pm_key in candidate.meta.get("packed_mixture_keys", []):
            if pm_key not in parent_pm:
                qualified_pm = f"{self.prefix}.{pm_key}"
                target_pm = merged_meta.setdefault("packed_mixture_keys", [])
                if qualified_pm not in target_pm:
                    target_pm.append(qualified_pm)
        for mn in candidate.meta.get("_matched_intervention_nodes", []):
            target_mn = merged_meta.setdefault("_matched_intervention_nodes", [])
            if mn not in target_mn:
                target_mn.append(mn)
        for ck in candidate.meta.get("_consumed_preloaded_shards", []):
            target_ck = merged_meta.setdefault("_consumed_preloaded_shards", [])
            if ck not in target_ck:
                target_ck.append(ck)
        _merge_namespaced_meta_dict(
            merged_meta=merged_meta,
            parent_meta=state.meta,
            branch_meta=candidate.meta,
            meta_key="packed_mixtures",
            prefix=self.prefix,
            context=f"Scope '{self.prefix}'",
        )
        for ck_key in candidate.meta.get("_upstream_coupling_keys", []):
            target_uck = merged_meta.setdefault("_upstream_coupling_keys", [])
            if ck_key not in target_uck:
                target_uck.append(ck_key)
        for ck_key in UPSTREAM_TARGET_COUPLING_KEYS:
            if ck_key in candidate.meta and ck_key not in state.meta:
                target_uck = merged_meta.setdefault("_upstream_coupling_keys", [])
                if ck_key not in target_uck:
                    target_uck.append(ck_key)
        _merge_namespaced_meta_dict(
            merged_meta=merged_meta,
            parent_meta=state.meta,
            branch_meta=candidate.meta,
            meta_key="shard_provenance",
            prefix=self.prefix,
            context=f"Scope '{self.prefix}'",
        )
        _propagate_role_firewall_meta(
            merged_meta,
            candidate.meta,
            parent_meta=state.meta,
            key_prefix=self.prefix,
            parent_data_keys=set(state.data.keys()),
            fx_before=s_fx_bef,
            cal_before=s_cal_bef,
            fn_before=s_fn_bef,
            ls_before=s_ls_bef,
            dm_before=s_dm_bef,
            rm_before=s_rm_bef,
            auth_before=s_auth_bef,
        )
        _enforce_fq_kf_authority_keys(
            merged_meta,
            merged_data,
            {f"{self.prefix}.{k}" for k in (set(candidate.data.keys()) - base_keys) if k not in _INTERNAL_MASK_DATA_KEYS},
        )
        _merge_oracle_and_shard_meta(
            merged_meta=merged_meta,
            parent_meta=state.meta,
            branch_metas=[candidate.meta],
            merge_provenance=False,
        )
        return ProcessState(
            batch_size=state.batch_size,
            device=state.device,
            data=merged_data,
            y=merged_y,
            meta=merged_meta,
            interventions=state.interventions,
            preloaded_shards=state.preloaded_shards,
        )


class PackedMixtureNode(ProcessOp):
    """Execute mixture families strictly on their active rows and scatter results.

    Family IDs are either sampled via multinomial draw from ``weights`` or read
    directly from ``state.data[family_key]`` (supporting pre-planned batches).
    Each family with ``b_k > 0`` active rows executes once with a batch size of
    ``b_k`` and an independent counter-derived child RNG.

    Note: While per-family child seeds use ``rng_derive_seed``, execution still
    performs device-to-host syncs for ``base_seed`` (``.item()``), active counts
    (``.tolist()``), and any ``ChannelContract`` validation checks on CUDA.
    """

    def __init__(
        self,
        *,
        families: dict[str, GraphSpec],
        weights: Sequence[float] | None = None,
        output_keys: set[str],
        family_key: str = "family_id",
        history_len: int = 0,
        schedule_mode: Literal["multinomial", "deterministic_quota"] = "multinomial",
        validate_branch_isolation: bool = True,
        validate_intermediate_contracts: bool = True,
    ) -> None:
        """Initialize the packed mixture node."""
        super().__init__()
        if not families:
            raise ValueError("PackedMixtureNode requires at least one family.")
        if not output_keys:
            raise ValueError("PackedMixtureNode output_keys must be non-empty.")
        if not family_key:
            raise ValueError("PackedMixtureNode family_key must be non-empty.")
        if family_key in output_keys:
            raise ValueError(
                f"PackedMixtureNode family_key '{family_key}' must not appear in output_keys."
            )
        if isinstance(history_len, bool) or not isinstance(history_len, int):
            raise TypeError(
                f"PackedMixtureNode history_len must be an int, got {type(history_len).__name__}."
            )
        if history_len < 0:
            raise ValueError(f"PackedMixtureNode history_len must be >= 0, got {history_len}.")
        if schedule_mode not in ("multinomial", "deterministic_quota"):
            raise ValueError(
                f"PackedMixtureNode schedule_mode must be 'multinomial' or "
                f"'deterministic_quota', got {schedule_mode!r}."
            )
        if not isinstance(validate_branch_isolation, bool):
            raise TypeError(
                f"PackedMixtureNode validate_branch_isolation must be a bool, "
                f"got {type(validate_branch_isolation).__name__}."
            )
        if not isinstance(validate_intermediate_contracts, bool):
            raise TypeError(
                f"PackedMixtureNode validate_intermediate_contracts must be a bool, "
                f"got {type(validate_intermediate_contracts).__name__}."
            )

        family_modules: dict[str, nn.Module] = {}
        self.families: dict[str, ProcessOp] = {}
        self.family_names: list[str] = []
        for name, spec in families.items():
            _validate_module_key(name, context="PackedMixtureNode family")
            normalized = _normalize_graphspec(spec)
            family_modules[f"family_{name}"] = normalized
            self.families[name] = normalized
            self.family_names.append(name)
        self._family_modules = nn.ModuleDict(family_modules)

        num_families = len(self.family_names)
        if weights is None:
            probs = torch.full((num_families,), 1.0 / num_families, dtype=torch.float32)  # [K]
        else:
            if len(weights) != num_families:
                raise ValueError(
                    "PackedMixtureNode weights length must match number of families. "
                    f"Got {len(weights)} vs {num_families}."
                )
            # Preserve exact v1 float32 normalization for legacy multinomial parity.
            weight_tensor = torch.tensor(list(weights), dtype=torch.float32)  # [K]
            total_f32 = float(weight_tensor.sum().item())
            probs = weight_tensor / total_f32  # [K]
        self.register_buffer("probs", probs)
        # Derive host probabilities from the exact fp32 buffer stored in state_dict.
        host_probs = _normalize_host_probs(self.probs, name="PackedMixtureNode")
        self._probs_cache = _HostProbsCache(host_probs, self.probs)

        self.output_keys = set(output_keys)
        self.family_key = family_key
        self.history_len = history_len
        self.schedule_mode: Literal["multinomial", "deterministic_quota"] = schedule_mode
        self.validate_branch_isolation = validate_branch_isolation
        self.validate_intermediate_contracts = validate_intermediate_contracts
        self._family_key_salt = _stable_name_salt(f"packed_mixture:{family_key}")

    def _get_host_probs(self) -> tuple[float, ...]:
        """Return cached float64 probabilities, refreshing on mutation/replacement."""
        return self._probs_cache.get(self.probs, name="PackedMixtureNode")

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if hasattr(self, "_probs_cache") and isinstance(self.probs, torch.Tensor):
            self._probs_cache.flush_for_pickle(self.probs, name="PackedMixtureNode")
        result = super()._apply(fn, recurse=recurse)
        if hasattr(self, "_probs_cache") and isinstance(self.probs, torch.Tensor):
            self._probs_cache.rebind_after_apply(self.probs)
        return result

    def __getstate__(self) -> dict[str, Any]:
        if hasattr(self, "_probs_cache") and isinstance(self.probs, torch.Tensor):
            self._probs_cache.flush_for_pickle(self.probs, name="PackedMixtureNode")
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if hasattr(self, "probs") and isinstance(self.probs, torch.Tensor):
            if hasattr(self, "_probs_cache"):
                self._probs_cache.rebind_after_apply(self.probs)
            else:
                self._probs_cache = _HostProbsCache(
                    _normalize_host_probs(self.probs, name="PackedMixtureNode"),
                    self.probs,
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
        raw_probs = state_dict.get(prefix + "probs")
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if hasattr(self, "_probs_cache") and isinstance(self.probs, torch.Tensor):
            self._probs_cache.on_load_state_dict(raw_probs, self.probs, name="PackedMixtureNode")

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Partition rows by family ID, run only active families, and scatter outputs."""
        ctx = (
            intermediate_contract_validation(False)
            if not self.validate_intermediate_contracts
            else nullcontext()
        )
        with ctx:
            return self._forward_impl(state, rng=rng)

    def _forward_impl(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = _resolve_device(state.device)
        num_families = len(self.family_names)

        written_keys = state.meta.get("packed_mixture_keys", [])
        if self.family_key in written_keys:
            raise ValueError(
                f"PackedMixtureNode family_key '{self.family_key}' was already written by an "
                "earlier PackedMixtureNode. Use a distinct family_key per node."
            )

        use_quota_order = False
        perm_cpu: torch.Tensor | None = None
        perm_dev: torch.Tensor | None = None
        inv_perm_dev: torch.Tensor | None = None

        if self.family_key in state.data:
            raw_ids = state.data[self.family_key]
            if not isinstance(raw_ids, torch.Tensor):
                raise TypeError(
                    f"Pre-planned '{self.family_key}' must be a torch.Tensor, "
                    f"got {type(raw_ids).__name__}."
                )
            if raw_ids.shape != (batch_size,):
                raise ValueError(
                    f"Pre-planned '{self.family_key}' must have shape {(batch_size,)}, "
                    f"got {tuple(raw_ids.shape)}."
                )
            if raw_ids.dtype not in (torch.int64, torch.int32):
                raise ValueError(
                    f"Pre-planned '{self.family_key}' must have int32/int64 dtype, "
                    f"got {raw_ids.dtype}."
                )
            if _resolve_device(raw_ids.device) != device:
                raise ValueError(
                    f"Pre-planned '{self.family_key}' device {raw_ids.device} "
                    f"does not match state device {device}."
                )
            family_ids = raw_ids.to(torch.int64)  # [B]
            if torch.any((family_ids < 0) | (family_ids >= num_families)):
                raise ValueError(
                    f"Pre-planned '{self.family_key}' values must lie in [0, {num_families - 1}]."
                )
            base_seed = (
                _derive_host_seed_from_rng(
                    rng, state, salt=self._family_key_salt, device=device
                )
                if self.schedule_mode == "deterministic_quota"
                else int(
                    torch.randint(
                        low=0,
                        high=2**63 - 1,
                        size=(1,),
                        generator=rng,
                        device=device,
                        dtype=torch.int64,
                    ).item()
                )
            )
            counts = torch.bincount(family_ids, minlength=num_families)  # [K]
            order = torch.argsort(family_ids, stable=True)  # [B]
            counts_list = counts.tolist()
        elif self.schedule_mode == "deterministic_quota":
            use_quota_order = True
            base_seed = _derive_host_seed_from_rng(
                rng, state, salt=self._family_key_salt, device=device
            )
            quota_seed = rng_derive_seed(base_seed, 1315423911)
            cpu_gen = torch.Generator(device="cpu").manual_seed(quota_seed)
            host_probs = self._get_host_probs()
            counts_list = _systematic_quota_counts(host_probs, batch_size, cpu_gen=cpu_gen)
            perm_cpu = torch.randperm(batch_size, generator=cpu_gen, dtype=torch.int64)  # [B]
            family_ids_cpu = torch.empty((batch_size,), dtype=torch.int64)  # [B]
            fill_offset = 0
            for fam_idx, active_count in enumerate(counts_list):
                if active_count > 0:
                    family_ids_cpu[perm_cpu[fill_offset : fill_offset + active_count]] = fam_idx
                    fill_offset += active_count
            inv_perm_cpu = torch.empty((batch_size,), dtype=torch.int64)  # [B]
            inv_perm_cpu[perm_cpu] = torch.arange(batch_size, dtype=torch.int64)
            if device.type == "cpu":
                perm_dev = perm_cpu
                inv_perm_dev = inv_perm_cpu
                family_ids = family_ids_cpu
            else:
                perm_dev = perm_cpu.to(device=device)
                inv_perm_dev = inv_perm_cpu.to(device=device)
                family_ids = family_ids_cpu.to(device=device)
            order = perm_dev
        else:
            family_ids = torch.multinomial(
                self.probs.to(device=device),
                num_samples=batch_size,
                replacement=True,
                generator=rng,
            ).to(torch.int64)  # [B]
            base_seed = int(
                torch.randint(
                    low=0,
                    high=2**63 - 1,
                    size=(1,),
                    generator=rng,
                    device=device,
                    dtype=torch.int64,
                ).item()
            )
            counts = torch.bincount(family_ids, minlength=num_families)  # [K]
            order = torch.argsort(family_ids, stable=True)  # [B]
            counts_list = counts.tolist()

        base_y_keys = set(state.y.keys())
        collected_outputs: dict[str, list[tuple[torch.Tensor, Any]]] = {
            key: [] for key in self.output_keys
        }
        collected_exempt_masks: dict[str, list[tuple[torch.Tensor, torch.Tensor | None]]] = {
            "_covariate_exempt_always_mask": [],
            "_calendar_exempt_cov_mask": [],
        }
        collected_exempt_owners: dict[str, set[Any]] = {
            "_covariate_exempt_always_mask": set(),
            "_calendar_exempt_cov_mask": set(),
        }
        collected_fx: dict[str, list[tuple[torch.Tensor, dict[str, Any] | None]]] = {
            key: [] for key in self.output_keys
        }
        collected_cal: dict[str, list[tuple[torch.Tensor, torch.Tensor | None]]] = {
            key: [] for key in self.output_keys
        }
        collected_cal_tombstoned: set[str] = set()
        collected_fn: dict[str, list[tuple[torch.Tensor, torch.Tensor | None]]] = {
            key: [] for key in self.output_keys
        }
        collected_cov_tombstoned: dict[str, set[str]] = {
            "_covariate_driver_meta_by_key": set(),
            "_covariate_link_state_by_key": set(),
            "_covariate_roles_by_key": set(),
        }
        collected_cov_dicts: dict[str, dict[str, list[tuple[torch.Tensor, dict[str, Any]]]]] = {
            "_covariate_driver_meta_by_key": {key: [] for key in self.output_keys},
            "_covariate_link_state_by_key": {key: [] for key in self.output_keys},
            "_covariate_roles_by_key": {key: [] for key in self.output_keys},
        }
        collected_evicted_keys: set[str] = set()
        active_ev_records: list[tuple[torch.Tensor, set[str], dict[str, Any]]] = []
        active_fq_records: list[tuple[torch.Tensor, Any, _ParsedFQ | None]] = []
        active_fq_auth_records: list[tuple[torch.Tensor, dict[str, Any] | None]] = []
        par_ev_pk = set(state.meta.get("_forecast_exact_evicted_keys", ()))
        num_active_families = sum(1 for c in counts_list if int(c) > 0)
        collected_cov_tombstone_counts: dict[str, dict[str, int]] = {
            mk: {} for mk in collected_cov_tombstoned
        }
        all_families_ran_effects = True
        collected_y: dict[str, list[tuple[torch.Tensor, Any]]] = {}
        expected_new_y_keys: set[str] | None = None

        merged_meta = _clone_meta_value(state.meta)
        _preserve_parent_fx_map_refs(merged_meta, state.meta)
        trace_entries = merged_meta.setdefault("trace_seeds", [])
        family_counts: dict[str, int] = {}
        family_seeds: dict[str, int] = {}
        family_meta: dict[str, dict[str, Any]] = {}
        active_family_metas: list[dict[str, Any]] = []
        parent_label_names = (
            dict(state.meta["label_names"])
            if isinstance(state.meta.get("label_names"), dict)
            else {}
        )
        new_family_label_names: dict[str, Any] = {}

        consumed_preloaded = set(state.meta.get("_consumed_preloaded_shards", []))
        newly_consumed: list[str] = []
        if state.preloaded_shards is not None:
            for s_key, shard in state.preloaded_shards.items():
                if s_key in consumed_preloaded:
                    continue
                if shard.batch_size != batch_size:
                    if s_key not in self.families:
                        raise ValueError(
                            f"PackedMixtureNode received pre-sliced shard '{s_key}' "
                            f"(rows={shard.batch_size} != batch_size={batch_size}) that does not "
                            f"match any family name {self.family_names}."
                        )
                    fam_idx_check = self.family_names.index(s_key)
                    if int(counts_list[fam_idx_check]) != shard.batch_size:
                        raise ValueError(
                            f"PackedMixtureNode family '{s_key}' expected "
                            f"{int(counts_list[fam_idx_check])} pre-sliced shard rows, "
                            f"got {shard.batch_size}."
                        )

        offset = 0
        for family_idx, family_name in enumerate(self.family_names):
            active_count = int(counts_list[family_idx])
            family_counts[family_name] = active_count
            if active_count == 0:
                continue
            row_indices = order[offset : offset + active_count]  # [b_k]
            row_indices_cpu = (
                perm_cpu[offset : offset + active_count] if perm_cpu is not None else None
            )
            offset += active_count

            family_seed = rng_derive_seed(base_seed, family_idx)
            family_seeds[family_name] = family_seed
            family_rng = torch.Generator(device=device)
            family_rng.manual_seed(family_seed)

            sub_preloaded: dict[str, PrefetchedShardTensor] | None = None
            if state.preloaded_shards is not None:
                sub_preloaded = {}
                shard_idx = row_indices_cpu if row_indices_cpu is not None else row_indices
                for s_key, shard in state.preloaded_shards.items():
                    if s_key in consumed_preloaded:
                        continue
                    if shard.batch_size == batch_size:
                        sub_preloaded[s_key] = shard.slice_batch(shard_idx)
                    elif s_key == family_name:
                        if shard.batch_size != active_count:
                            raise ValueError(
                                f"PackedMixtureNode family '{family_name}' expected "
                                f"{active_count} pre-sliced shard rows, got {shard.batch_size}."
                            )
                        sub_preloaded[s_key] = shard
                        newly_consumed.append(s_key)

            if self.validate_branch_isolation:
                sub_data_snapshot: dict[str, Any] | None = {
                    key: _slice_value(val, row_indices, batch_size)
                    for key, val in state.data.items()
                    if key != self.family_key
                }
                sub_data_cloned = {
                    key: _clone_data_value(val) for key, val in sub_data_snapshot.items()
                }
                sub_data_before = dict(sub_data_cloned)
                sub_y_snapshot: dict[str, Any] | None = {
                    key: _slice_value(val, row_indices, batch_size)
                    for key, val in state.y.items()
                }
                sub_y_cloned = _clone_labels(sub_y_snapshot)
                sub_y_before = dict(sub_y_cloned)
            else:
                sub_data_snapshot = None
                sub_data_cloned = {
                    key: _isolate_sliced_value(val, row_indices, batch_size)
                    for key, val in state.data.items()
                    if key != self.family_key
                }
                sub_data_before = {k: _snapshot_structure(v) for k, v in sub_data_cloned.items()}
                sub_y_snapshot = None
                sub_y_cloned = {
                    key: _isolate_sliced_value(val, row_indices, batch_size)
                    for key, val in state.y.items()
                }
                sub_y_before = {k: _snapshot_structure(v) for k, v in sub_y_cloned.items()}
            sub_meta = _slice_meta_enabled(
                _clone_meta_value(state.meta),
                row_indices,
                batch_size,
            )
            sub_meta.setdefault("packed_mixture_keys", []).append(self.family_key)
            sub_meta["_in_packed_subbatch"] = True
            sub_meta["_rng_owned_by_graph"] = True
            sub_meta["_in_graph_wrapper_depth"] = int(sub_meta.get("_in_graph_wrapper_depth", 0)) + 1
            sub_meta["_parent_owned_y_keys"] = frozenset(state.y.keys())
            sub_state = ProcessState(
                batch_size=active_count,
                device=device,
                data=sub_data_cloned,
                y=sub_y_cloned,
                meta=sub_meta,
                interventions=_slice_interventions(state.interventions, row_indices, batch_size),
                preloaded_shards=sub_preloaded,
            )

            sub_effects_before = sub_meta.get("covariate_effects")
            candidate = self.families[family_name](sub_state, rng=family_rng)

            if self.validate_branch_isolation:
                assert sub_data_snapshot is not None and sub_y_snapshot is not None
                _check_parent_data_preserved(
                    sub_data_snapshot,
                    sub_data_before,
                    candidate.data,
                    context=f"PackedMixtureNode family '{family_name}'",
                    ignore_keys=self.output_keys | {self.family_key},
                )
            else:
                _check_parent_keys_and_identity(
                    sub_data_before,
                    candidate.data,
                    context=f"PackedMixtureNode family '{family_name}'",
                    kind="key",
                    ignore_keys=self.output_keys | {self.family_key},
                )

            missing_outputs = self.output_keys - set(candidate.data.keys())
            if missing_outputs:
                raise ValueError(
                    f"PackedMixtureNode family '{family_name}' is missing required output keys "
                    f"{sorted(missing_outputs)}."
                )

            latent_out = candidate.data.get("latent") if "latent" in self.output_keys else None
            contract_out = (
                candidate.data.get("channel_contract")
                if "channel_contract" in self.output_keys
                else None
            )
            if (
                self.validate_intermediate_contracts
                and isinstance(contract_out, ChannelContract)
                and isinstance(latent_out, torch.Tensor)
            ):
                contract_out.validate_for_signal(
                    latent_out,
                    name=f"PackedMixtureNode({family_name})",
                )

            if self.history_len > 0:
                if "latent" in self.output_keys:
                    if not isinstance(latent_out, torch.Tensor) or latent_out.ndim != 3:
                        raise ValueError(
                            f"PackedMixtureNode family '{family_name}' output 'latent' must be "
                            f"3-D [b_k, C, H+L] when history_len={self.history_len}."
                        )
                    if latent_out.shape[2] <= self.history_len:
                        raise ValueError(
                            f"PackedMixtureNode family '{family_name}' output 'latent' "
                            f"length {latent_out.shape[2]} must exceed history_len={self.history_len}."
                        )
                if "channel_contract" in self.output_keys:
                    if not isinstance(contract_out, ChannelContract):
                        raise TypeError(
                            f"PackedMixtureNode family '{family_name}' output 'channel_contract' "
                            f"must be a ChannelContract, got {type(contract_out).__name__}."
                        )
                    if contract_out.obs_mask.shape[2] <= self.history_len:
                        raise ValueError(
                            f"PackedMixtureNode family '{family_name}' channel_contract length "
                            f"{contract_out.obs_mask.shape[2]} must exceed history_len={self.history_len}."
                        )

            family_ran_effects = ("covariate_effects" in candidate.meta) and (
                candidate.meta["covariate_effects"] is not sub_effects_before
            )
            if not family_ran_effects:
                all_families_ran_effects = False
            cand_ev_pk = set(candidate.meta.get("_forecast_exact_evicted_keys", ()))
            cand_ev_rows_pk = (
                candidate.meta["_forecast_exact_evicted_rows_by_key"]
                if isinstance(candidate.meta.get("_forecast_exact_evicted_rows_by_key"), dict)
                else {}
            )
            active_ev_records.append((row_indices, cand_ev_pk, cand_ev_rows_pk))
            cand_fq_rec = candidate.meta.get("fluid_queue_coupled")
            par_fq_loop = state.meta.get("fluid_queue_coupled")
            par_fq_ok_loop = (par_fq_loop.get("out_key") or "latent") if isinstance(par_fq_loop, dict) else None
            cand_fq_ok_loop = (cand_fq_rec.get("out_key") or "latent") if isinstance(cand_fq_rec, dict) else None
            # Skip synchronous SHA-256 CPU transfers when output_keys cannot touch the queue (R23 L1).
            parsed_fq_fam: _ParsedFQ | None = None
            if (par_fq_ok_loop is not None and par_fq_ok_loop in self.output_keys) or (
                cand_fq_ok_loop is not None and cand_fq_ok_loop in self.output_keys
            ):
                parsed_fq_fam = _validate_fq_provenance(
                    cand_fq_rec, candidate.meta, candidate.data, expected_batch_size=active_count
                )
            active_fq_records.append((row_indices, cand_fq_rec, parsed_fq_fam))
            cand_auth_pk = candidate.meta.get("_fq_kf_authority_by_contract")
            active_fq_auth_records.append(
                (row_indices, cand_auth_pk if isinstance(cand_auth_pk, dict) else None)
            )
            collected_evicted_keys |= cand_ev_pk - par_ev_pk
            for out_key in self.output_keys:
                collected_outputs[out_key].append((row_indices, candidate.data[out_key]))
                cand_fx_map = candidate.meta.get("_effects_forecast_meta_by_key")
                cand_fx = cand_fx_map.get(out_key) if isinstance(cand_fx_map, dict) else None
                collected_fx[out_key].append(
                    (row_indices, cand_fx if isinstance(cand_fx, dict) else None)
                )
                cand_cal_map = candidate.meta.get("_calendar_exempt_cov_mask_by_key")
                cand_cal = cand_cal_map.get(out_key) if isinstance(cand_cal_map, dict) else None
                if isinstance(cand_cal_map, dict) and out_key in cand_cal_map and cand_cal is None:
                    collected_cal_tombstoned.add(out_key)
                collected_cal[out_key].append(
                    (row_indices, cand_cal if isinstance(cand_cal, torch.Tensor) else None)
                )
                cand_fn_map = candidate.meta.get("_forecast_noised_mask_by_key")
                cand_fn = cand_fn_map.get(out_key) if isinstance(cand_fn_map, dict) else None
                cand_fn_mask = cand_fn.get("mask") if isinstance(cand_fn, dict) else None
                collected_fn[out_key].append(
                    (row_indices, cand_fn_mask if isinstance(cand_fn_mask, torch.Tensor) else None)
                )
                for cov_mk in ("_covariate_driver_meta_by_key", "_covariate_link_state_by_key", "_covariate_roles_by_key"):
                    cand_cm = candidate.meta.get(cov_mk)
                    if isinstance(cand_cm, dict) and out_key in cand_cm:
                        cm_val = cand_cm[out_key]
                        if not cm_val:
                            collected_cov_tombstoned[cov_mk].add(out_key)
                            collected_cov_tombstone_counts[cov_mk][out_key] = (
                                collected_cov_tombstone_counts[cov_mk].get(out_key, 0) + 1
                            )
                        elif isinstance(cm_val, dict):
                            collected_cov_dicts[cov_mk][out_key].append((row_indices, cm_val))
            for ex_key in ("_covariate_exempt_always_mask", "_calendar_exempt_cov_mask"):
                owner_meta_key = _INTERNAL_MASK_OWNER_KEYS[ex_key]
                cand_owner = candidate.meta.get(owner_meta_key)
                raw_ex = candidate.data.get(ex_key)
                if isinstance(raw_ex, torch.Tensor) and raw_ex.dtype == torch.bool:
                    if (
                        ex_key == "_calendar_exempt_cov_mask"
                        and not family_ran_effects
                        and any(
                            isinstance(v, dict)
                            and "calendar_indices" in v
                            and v.get("_calendar_covariate_key") in self.output_keys
                            for v in candidate.data.values()
                        )
                    ):
                        raise ValueError(
                            f"PackedMixtureNode family '{family_name}' emitted calendar covariates "
                            "before CovariateEffectsNode, which would drop the link state dict "
                            "across packing (even for custom covariate_key/link_state_key). "
                            "Place CovariateEffectsNode inside each packed family."
                        )
                    if cand_owner in self.output_keys:
                        collected_exempt_masks[ex_key].append((row_indices, raw_ex))
                        collected_exempt_owners[ex_key].add(cand_owner)
                    else:
                        collected_exempt_masks[ex_key].append((row_indices, None))
                else:
                    collected_exempt_masks[ex_key].append((row_indices, None))

            if self.validate_branch_isolation:
                assert sub_y_snapshot is not None
                _check_parent_labels_preserved(
                    sub_y_before,
                    candidate.y,
                    context=f"PackedMixtureNode family '{family_name}'",
                )
                _check_label_snapshots_unmutated(
                    sub_y_snapshot,
                    candidate.y,
                    context=f"PackedMixtureNode family '{family_name}'",
                )
            else:
                _check_parent_keys_and_identity(
                    sub_y_before,
                    candidate.y,
                    context=f"PackedMixtureNode family '{family_name}'",
                    kind="label",
                )
            new_y_keys = set(candidate.y.keys()) - base_y_keys
            if expected_new_y_keys is None:
                expected_new_y_keys = new_y_keys
                collected_y = {key: [] for key in new_y_keys}
            elif new_y_keys != expected_new_y_keys:
                raise ValueError(
                    f"PackedMixtureNode family '{family_name}' wrote label keys "
                    f"{sorted(new_y_keys)} vs expected {sorted(expected_new_y_keys)}."
                )
            for key in new_y_keys:
                collected_y[key].append((row_indices, candidate.y[key]))

            cand_ln = candidate.meta.get("label_names")
            if isinstance(cand_ln, dict):
                for key, names in cand_ln.items():
                    if key in parent_label_names:
                        if names != parent_label_names[key]:
                            raise ValueError(
                                f"PackedMixtureNode family '{family_name}' mutated "
                                f"label_names['{key}']: {names!r} vs {parent_label_names[key]!r}."
                            )
                        continue
                    if key in new_family_label_names and new_family_label_names[key] != names:
                        raise ValueError(
                            f"PackedMixtureNode families define conflicting label_names for '{key}': "
                            f"{names!r} vs {new_family_label_names[key]!r}."
                        )
                    new_family_label_names[key] = _clone_meta_value(names)

            trace_entries.extend(_new_trace_entries(state.meta, candidate.meta))
            provenance_payload: dict[str, Any] = {}
            for prov_key in (
                "calendar_timeline",
                *UPSTREAM_TARGET_COUPLING_KEYS,
                "_upstream_coupling_keys",
                "packed_mixtures",
                "tier1_params",
                "covariate_drivers",
                "covariate_roles",
                "covariate_effects",
                "covariate_forecast",
                "shard_provenance",
                "has_oracle",
                "oracle_valid",
                "oracle_invalidated_by",
                "per_channel_root_mixture",
                "root_dirichlet_mixup",
                "fluid_queue",
                "intermittent_demand",
                "forecast_pfn",
                "long_range_precedent",
                "contract_omitted",
                "post_coupling_roles",
            ):
                if prov_key not in candidate.meta:
                    continue
                if prov_key not in state.meta:
                    provenance_payload[prov_key] = _clone_meta_value(candidate.meta[prov_key])
                elif prov_key == "_upstream_coupling_keys":
                    parent_uck = set(state.meta.get("_upstream_coupling_keys", []))
                    added_uck = [
                        k for k in candidate.meta["_upstream_coupling_keys"] if k not in parent_uck
                    ]
                    if added_uck:
                        provenance_payload[prov_key] = added_uck
                elif (
                    prov_key in ("packed_mixtures", "shard_provenance", "tier1_params")
                    and isinstance(candidate.meta[prov_key], dict)
                    and isinstance(state.meta[prov_key], dict)
                ):
                    parent_sub = state.meta[prov_key]
                    added_sub = {
                        sub_k: _clone_meta_value(sub_v)
                        for sub_k, sub_v in candidate.meta[prov_key].items()
                        if sub_k not in parent_sub
                    }
                    if added_sub:
                        provenance_payload[prov_key] = added_sub
            active_family_metas.append(candidate.meta)
            _propagate_role_firewall_meta(
                merged_meta, candidate.meta, parent_meta=state.meta, propagate_fx_meta=False
            )
            # Propagate matched node_name & consumed preloaded shard tracking.
            for matched_name in candidate.meta.get("_matched_intervention_nodes", []):
                target_nodes = merged_meta.setdefault("_matched_intervention_nodes", [])
                if matched_name not in target_nodes:
                    target_nodes.append(matched_name)
            for ck in candidate.meta.get("_consumed_preloaded_shards", []):
                if ck not in newly_consumed:
                    newly_consumed.append(ck)
            if provenance_payload:
                fam_entry: dict[str, Any] = {
                    "row_indices": row_indices,
                    **provenance_payload,
                }
                if row_indices_cpu is not None:
                    fam_entry["_row_indices_cpu"] = row_indices_cpu
                family_meta[family_name] = fam_entry
            if candidate.meta.get("contract_omitted") is True or (
                "channel_contract" not in self.output_keys
                and (
                    "channel_contract" in candidate.data
                    or "long_range_precedent" in candidate.meta
                )
            ):
                merged_meta["contract_omitted"] = True

        if new_family_label_names:
            merged_meta.setdefault("label_names", {}).update(new_family_label_names)

        merged_data = dict(state.data)
        merged_data[self.family_key] = family_ids
        active_inv_perm = inv_perm_dev if use_quota_order else None
        for out_key in self.output_keys:
            merged_data[out_key] = _assemble_packed_values(
                out_key,
                collected_outputs[out_key],
                batch_size=batch_size,
                device=device,
                inv_perm=active_inv_perm,
            )
        # Preserve mandatory calendar forecast exemption masks even when not listed in output_keys.
        # Infer width from the masks themselves (independent of the literal 'latent' key). When all
        # families already ran CovariateEffectsNode, skip the superseded pre-effect covariate mask
        # if sibling target/covariate splits differ or 'covariates' holds a combined [target+cov] tensor.
        for ex_key, ex_entries in collected_exempt_masks.items():
            present_ex = [t for _, t in ex_entries if t is not None]
            if not present_ex:
                continue
            widths = {int(t.shape[1]) for t in present_ex if t.ndim == 2}
            if len(widths) != 1 or any(t.ndim != 2 for t in present_ex):
                if ex_key == "_calendar_exempt_cov_mask" and all_families_ran_effects:
                    continue
                raise ValueError(
                    f"PackedMixtureNode '{ex_key}' masks must be 2-D with matching width across "
                    f"families, got {[tuple(t.shape) for t in present_ex]}."
                )
            target_width = next(iter(widths))
            if ex_key == "_calendar_exempt_cov_mask":
                ref_cov = merged_data.get("covariates")
                if (
                    isinstance(ref_cov, torch.Tensor)
                    and ref_cov.ndim == 3
                    and int(ref_cov.shape[1]) != target_width
                ):
                    if all_families_ran_effects:
                        continue
                    raise ValueError(
                        f"PackedMixtureNode '{ex_key}' width {target_width} does not match "
                        f"merged 'covariates' width {int(ref_cov.shape[1])}."
                    )
            filled_entries = [
                (
                    r_idx,
                    t
                    if t is not None
                    else torch.zeros((int(r_idx.shape[0]), target_width), dtype=torch.bool, device=device),
                )
                for r_idx, t in ex_entries
            ]
            owner_meta_key = _INTERNAL_MASK_OWNER_KEYS[ex_key]
            ex_owners = collected_exempt_owners[ex_key]
            single_ex_owner = next(iter(ex_owners)) if len(ex_owners) == 1 else None
            if not isinstance(single_ex_owner, str) or single_ex_owner not in self.output_keys:
                merged_meta[owner_meta_key] = "__stale__"
                continue
            merged_data[ex_key] = _assemble_packed_values(
                ex_key,
                filled_entries,
                batch_size=batch_size,
                device=device,
                tensor_only=True,
                inv_perm=active_inv_perm,
            )
            merged_meta[owner_meta_key] = single_ex_owner

        # Assemble per-output forecast metadata across packed families (M35, M46, Claude M1 & M2).
        for out_key, fx_entries in collected_fx.items():
            present_fx = [entry for _, entry in fx_entries if entry is not None]
            if not present_fx:
                par_fx_m = merged_meta.get("_effects_forecast_meta_by_key")
                had_fx_or_owner = (
                    (isinstance(par_fx_m, dict) and out_key in par_fx_m)
                    or any(merged_meta.get(ok) == out_key for ok in _INTERNAL_MASK_OWNER_KEYS.values())
                )
                if had_fx_or_owner:
                    _evict_forecast_meta(merged_meta, out_key)
                continue
            ref_sig = merged_data.get(out_key)
            ref_w = int(ref_sig.shape[1]) if (isinstance(ref_sig, torch.Tensor) and ref_sig.ndim == 3) else None
            ex_list: list[tuple[torch.Tensor, torch.Tensor]] = []
            al_list: list[tuple[torch.Tensor, torch.Tensor]] = []
            fn_list: list[tuple[torch.Tensor, torch.Tensor]] = []
            any_always = any(isinstance(e.get("always_exempt"), torch.Tensor) for e in present_fx)
            any_fn_pk = any(isinstance(e.get("forecast_noised_mask"), torch.Tensor) for e in present_fx)
            ok_exact = ref_w is not None
            for r_idx, entry in fx_entries:
                if entry is not None and isinstance(entry.get("full_exact_mask"), torch.Tensor):
                    fe = entry["full_exact_mask"]
                    if ref_w is not None and fe.ndim == 2 and int(fe.shape[1]) == ref_w:
                        ex_list.append((r_idx, fe))
                    else:
                        ok_exact = False
                elif ref_w is not None:
                    ex_list.append(
                        (r_idx, torch.zeros((int(r_idx.shape[0]), ref_w), dtype=torch.bool, device=device))
                    )
                if any_always and ref_w is not None:
                    if entry is not None and isinstance(entry.get("always_exempt"), torch.Tensor):
                        ae = entry["always_exempt"]
                        if ae.ndim == 2 and int(ae.shape[1]) == ref_w:
                            al_list.append((r_idx, ae))
                        else:
                            any_always = False
                    else:
                        al_list.append(
                            (r_idx, torch.zeros((int(r_idx.shape[0]), ref_w), dtype=torch.bool, device=device))
                        )
                if any_fn_pk and ref_w is not None:
                    if entry is not None and isinstance(entry.get("forecast_noised_mask"), torch.Tensor):
                        fnt = entry["forecast_noised_mask"]
                        if fnt.ndim == 2 and int(fnt.shape[1]) == ref_w:
                            fn_list.append((r_idx, fnt))
                        else:
                            any_fn_pk = False
                    else:
                        fn_list.append(
                            (r_idx, torch.zeros((int(r_idx.shape[0]), ref_w), dtype=torch.bool, device=device))
                        )
            if ok_exact and ex_list:
                asm_exact = _assemble_packed_values(
                    f"_fx_exact:{out_key}",
                    ex_list,
                    batch_size=batch_size,
                    device=device,
                    tensor_only=True,
                    inv_perm=active_inv_perm,
                )
                asm_always = (
                    _assemble_packed_values(
                        f"_fx_always:{out_key}",
                        al_list,
                        batch_size=batch_size,
                        device=device,
                        tensor_only=True,
                        inv_perm=active_inv_perm,
                    )
                    if (any_always and al_list)
                    else None
                )
                asm_fn_pk = (
                    _assemble_packed_values(
                        f"_fx_noised:{out_key}",
                        fn_list,
                        batch_size=batch_size,
                        device=device,
                        tensor_only=True,
                        inv_perm=active_inv_perm,
                    )
                    if (any_fn_pk and fn_list)
                    else None
                )
                fx_merged: dict[str, Any] = {
                    "out_key": out_key,
                    "full_exact_mask": asm_exact,
                    "always_exempt": asm_always,
                    "forecast_noised_mask": asm_fn_pk,
                    "num_targets": present_fx[0].get("num_targets")
                    if len({e.get("num_targets") for e in present_fx}) == 1
                    else None,
                    "num_cov": present_fx[0].get("num_cov")
                    if len({e.get("num_cov") for e in present_fx}) == 1
                    else None,
                }
                if len(present_fx) == len(fx_entries):
                    cov_widths = {
                        int(e["driver_family_ids"].shape[1])
                        for e in present_fx
                        if isinstance(e.get("driver_family_ids"), torch.Tensor) and e["driver_family_ids"].ndim == 2
                    }
                    if len(cov_widths) == 1 and all(isinstance(e.get("driver_family_ids"), torch.Tensor) for e in present_fx):
                        union_names_pk, fid_remap_pk = _build_family_vocab_union(present_fx)
                        fx_merged["driver_family_names"] = union_names_pk
                        fx_merged["driver_family_ids"] = _assemble_packed_values(
                            f"_fx_fam_ids:{out_key}",
                            [
                                (
                                    r_idx,
                                    _remap_family_ids(
                                        e["driver_family_ids"],
                                        tuple(e.get("driver_family_names", ())),
                                        fid_remap_pk,
                                    ),
                                )
                                for r_idx, e in fx_entries
                                if e is not None
                            ],
                            batch_size=batch_size,
                            device=device,
                            tensor_only=True,
                            inv_perm=active_inv_perm,
                        )
                cov_nr_ws = {
                    int(e["non_raw_role_mask"].shape[1])
                    for e in present_fx
                    if isinstance(e.get("non_raw_role_mask"), torch.Tensor) and e["non_raw_role_mask"].ndim == 2
                }
                if len(cov_nr_ws) == 1:
                    nr_w_pk = next(iter(cov_nr_ws))
                    nr_entries = [
                        (
                            r_idx,
                            e["non_raw_role_mask"]
                            if (
                                e is not None
                                and isinstance(e.get("non_raw_role_mask"), torch.Tensor)
                                and e["non_raw_role_mask"].ndim == 2
                                and int(e["non_raw_role_mask"].shape[1]) == nr_w_pk
                            )
                            else torch.zeros((int(r_idx.shape[0]), nr_w_pk), dtype=torch.bool, device=device),
                        )
                        for r_idx, e in fx_entries
                    ]
                    fx_merged["non_raw_role_mask"] = _assemble_packed_values(
                        f"_fx_nonraw:{out_key}",
                        nr_entries,
                        batch_size=batch_size,
                        device=device,
                        tensor_only=True,
                        inv_perm=active_inv_perm,
                    )
                if len(present_fx) == 1:
                    fx_merged["link_state"] = present_fx[0].get("link_state")
                else:
                    fx_merged["link_state"] = None
                dst_fx_map = dict(merged_meta.get("_effects_forecast_meta_by_key", {})) if isinstance(merged_meta.get("_effects_forecast_meta_by_key"), dict) else {}
                dst_fx_map[out_key] = fx_merged
                merged_meta["_effects_forecast_meta_by_key"] = dst_fx_map
                if asm_always is not None:
                    if (
                        "_covariate_exempt_always_mask" not in merged_data
                        or merged_meta.get("_covariate_exempt_always_mask_out_key") == "__stale__"
                    ):
                        merged_data["_covariate_exempt_always_mask"] = asm_always
                        merged_meta["_covariate_exempt_always_mask_out_key"] = out_key

        # Assemble per-output calendar exemption masks and propagate overwrite tombstones (Claude M2, Codex M1).
        for out_key, cal_entries in collected_cal.items():
            present_cal = [t for _, t in cal_entries if t is not None]
            if not present_cal:
                if out_key in collected_cal_tombstoned or any(e is not None for _, e in collected_fx[out_key]):
                    dst_cal_t = (
                        dict(merged_meta["_calendar_exempt_cov_mask_by_key"])
                        if isinstance(merged_meta.get("_calendar_exempt_cov_mask_by_key"), dict)
                        else {}
                    )
                    dst_cal_t[out_key] = None
                    merged_meta["_calendar_exempt_cov_mask_by_key"] = dst_cal_t
                    if merged_meta.get("_calendar_exempt_cov_mask_out_key") == out_key:
                        merged_meta["_calendar_exempt_cov_mask_out_key"] = "__stale__"
                continue
            cal_ws = {int(t.shape[1]) for t in present_cal if t.ndim == 2}
            if len(cal_ws) != 1 or any(t.ndim != 2 for t in present_cal):
                raise ValueError(
                    f"PackedMixtureNode '_calendar_exempt_cov_mask_by_key[{out_key!r}]' masks "
                    f"must be 2-D with matching width, got {[tuple(t.shape) for t in present_cal]}."
                )
            cw_pk = next(iter(cal_ws))
            filled_cal = [
                (
                    r_idx,
                    t
                    if t is not None
                    else torch.zeros((int(r_idx.shape[0]), cw_pk), dtype=torch.bool, device=device),
                )
                for r_idx, t in cal_entries
            ]
            dst_cal_pk = (
                dict(merged_meta["_calendar_exempt_cov_mask_by_key"])
                if isinstance(merged_meta.get("_calendar_exempt_cov_mask_by_key"), dict)
                else {}
            )
            dst_cal_pk[out_key] = _assemble_packed_values(
                f"_cal_exempt:{out_key}",
                filled_cal,
                batch_size=batch_size,
                device=device,
                tensor_only=True,
                inv_perm=active_inv_perm,
            )
            merged_meta["_calendar_exempt_cov_mask_by_key"] = dst_cal_pk
        for cov_mk, tombstone in (
            ("_covariate_driver_meta_by_key", {}),
            ("_covariate_link_state_by_key", None),
            ("_covariate_roles_by_key", {}),
        ):
            dst_cm_pk = dict(merged_meta[cov_mk]) if isinstance(merged_meta.get(cov_mk), dict) else {}
            changed_cm = False
            for out_key in self.output_keys:
                d_entries = collected_cov_dicts[cov_mk][out_key]
                t_cnt = collected_cov_tombstone_counts[cov_mk].get(out_key, 0)
                if t_cnt > 0 and not d_entries:
                    dst_cm_pk[out_key] = tombstone
                    changed_cm = True
                elif (
                    cov_mk == "_covariate_link_state_by_key"
                    and any(bool(d.get("__incompatible_roles__")) for _, d in d_entries)
                ):
                    dst_cm_pk[out_key] = {"__incompatible_roles__": True, "out_key": out_key}
                    changed_cm = True
                elif len(d_entries) == num_active_families and num_active_families > 0:
                    asm_cm = _assemble_cov_meta_dict(
                        out_key,
                        d_entries,
                        batch_size=batch_size,
                        device=device,
                        inv_perm=active_inv_perm,
                        check_optional_struct=(cov_mk == "_covariate_link_state_by_key"),
                        allow_defer_incompatible=(
                            cov_mk == "_covariate_link_state_by_key" and all_families_ran_effects
                        ),
                    )
                    if asm_cm is not None:
                        if cov_mk == "_covariate_link_state_by_key":
                            asm_cm["_prefer_keyed_over_legacy"] = True
                        dst_cm_pk[out_key] = asm_cm
                        changed_cm = True
                    elif cov_mk == "_covariate_link_state_by_key" and any(
                        _has_non_calendar_special_roles(d) for _, d in d_entries
                    ):
                        if all_families_ran_effects:
                            dst_cm_pk[out_key] = {"__incompatible_roles__": True, "out_key": out_key}
                            changed_cm = True
                        else:
                            raise ValueError(
                                f"PackedMixtureNode active families have incompatible covariate structural role layouts for '{out_key}'."
                            )
                    else:
                        dst_cm_pk[out_key] = tombstone
                        changed_cm = True
                elif d_entries:
                    if cov_mk == "_covariate_link_state_by_key" and any(
                        _has_non_calendar_special_roles(d) for _, d in d_entries
                    ):
                        if all_families_ran_effects:
                            dst_cm_pk[out_key] = {"__incompatible_roles__": True, "out_key": out_key}
                            changed_cm = True
                        else:
                            raise ValueError(
                                f"PackedMixtureNode active families have incompatible covariate structural role layouts for '{out_key}'."
                            )
                    else:
                        dst_cm_pk[out_key] = tombstone
                        changed_cm = True
            if changed_cm:
                merged_meta[cov_mk] = dst_cm_pk
        # Reconcile _forecast_exact_evicted_keys and per-row masks from each active family (R17 H1 / R19 M3).
        par_ev_out = set(merged_meta.get("_forecast_exact_evicted_keys", ())) | collected_evicted_keys
        dst_ev_rows_pk = (
            dict(merged_meta["_forecast_exact_evicted_rows_by_key"])
            if isinstance(merged_meta.get("_forecast_exact_evicted_rows_by_key"), dict)
            else {}
        )
        ev_rows_changed_pk = False
        if active_ev_records:
            for out_key in self.output_keys:
                row_entries_ev: list[tuple[torch.Tensor, torch.Tensor]] = []
                any_ev = False
                for r_idx, ev_set, ev_rm in active_ev_records:
                    if out_key in ev_set:
                        raw_er = ev_rm.get(out_key)
                        if isinstance(raw_er, torch.Tensor) and raw_er.shape == (int(r_idx.shape[0]),):
                            er_t = raw_er.to(device=device, dtype=torch.bool)
                        else:
                            er_t = torch.ones((int(r_idx.shape[0]),), dtype=torch.bool, device=device)
                        if bool(er_t.any().item()):
                            any_ev = True
                        row_entries_ev.append((r_idx, er_t))
                    else:
                        row_entries_ev.append(
                            (r_idx, torch.zeros((int(r_idx.shape[0]),), dtype=torch.bool, device=device))
                        )
                if any_ev:
                    asm_ev_r = _assemble_packed_values(
                        f"_ev_rows:{out_key}",
                        row_entries_ev,
                        batch_size=batch_size,
                        device=device,
                        tensor_only=True,
                        inv_perm=active_inv_perm,
                    )
                    par_ev_out.add(out_key)
                    if bool(asm_ev_r.all().item()):
                        if out_key in dst_ev_rows_pk:
                            dst_ev_rows_pk.pop(out_key, None)
                            ev_rows_changed_pk = True
                    else:
                        dst_ev_rows_pk[out_key] = asm_ev_r
                        ev_rows_changed_pk = True
                else:
                    par_ev_out.discard(out_key)
                    if out_key in dst_ev_rows_pk:
                        dst_ev_rows_pk.pop(out_key, None)
                        ev_rows_changed_pk = True
        if par_ev_out or "_forecast_exact_evicted_keys" in merged_meta:
            merged_meta["_forecast_exact_evicted_keys"] = sorted(par_ev_out)
        if ev_rows_changed_pk:
            merged_meta["_forecast_exact_evicted_rows_by_key"] = dst_ev_rows_pk
        # Reconcile fluid_queue_coupled only when output_keys actually touch its owned key (R20-R25).
        if active_fq_records:
            par_fq_pk = state.meta.get("fluid_queue_coupled")
            par_fq_ok = (par_fq_pk.get("out_key") or "latent") if isinstance(par_fq_pk, dict) else None
            touches_fq_out = (par_fq_ok is not None and par_fq_ok in self.output_keys) or any(
                (fq.get("out_key") or "latent") in self.output_keys
                for _, fq, _ in active_fq_records
                if isinstance(fq, dict)
            )
            if touches_fq_out:
                all_parsed_pk = all(p is not None for _, _, p in active_fq_records)
                valid_pk = [p for _, _, p in active_fq_records if p is not None]
                fq_keys_pk = {p.out_key for p in valid_pk}
                fq_names_pk = {tuple(p.obs_names) for p in valid_pk}
                fq_ws_pk = {int(p.obs_ids.shape[1]) for p in valid_pk}
                if all_parsed_pk and len(fq_keys_pk) == 1 and len(fq_names_pk) == 1 and len(fq_ws_pk) == 1:
                    fq_ok_merged = next(iter(fq_keys_pk))
                    obs_names_merged = next(iter(fq_names_pk))
                    asm_fq_ids = _assemble_packed_values(
                        f"_fq_obs:{fq_ok_merged}",
                        [(r_idx, p.obs_ids) for r_idx, _, p in active_fq_records if p is not None],
                        batch_size=batch_size,
                        device=device,
                        tensor_only=True,
                        inv_perm=active_inv_perm,
                    )
                    asm_fq_dig = _assemble_packed_values(
                        f"_fq_dig:{fq_ok_merged}",
                        [(r_idx, p.row_sha256) for r_idx, _, p in active_fq_records if p is not None],
                        batch_size=batch_size,
                        device=device,
                        tensor_only=True,
                        inv_perm=active_inv_perm,
                    )
                    diag_names_pk = {p.diag_node_name for p in valid_pk if p.diag_node_name}
                    diag_pk = next(iter(diag_names_pk)) if len(diag_names_pk) == 1 else None
                    preserve_pk = _is_fq_passthrough(
                        par_fq_pk,
                        state.meta.get("_signal_source_id"),
                        fq_ok_merged=fq_ok_merged,
                        obs_names_merged=obs_names_merged,
                        asm_ids=asm_fq_ids,
                        asm_dig=asm_fq_dig,
                    )
                    _update_fq_diagnostics(
                        merged_meta,
                        fq_ok=fq_ok_merged,
                        obs_names=list(obs_names_merged),
                        obs_ids=asm_fq_ids,
                        row_sha256=asm_fq_dig,
                        diag_node_name=diag_pk,
                        active_diag_names=diag_names_pk,
                        preserve_source_id=preserve_pk,
                        prior_branch_src_ids=(
                            {valid_pk[0].source_id}
                            if (len(active_fq_records) == 1 and active_inv_perm is None)
                            else None
                        ),
                    )
                else:
                    merged_meta["fluid_queue_coupled"] = {"__stale__": True}
        # Reconcile per-contract KF authority independently of fluid_queue_coupled (R25-R26).
        auth_cks_pk: set[str] = set()
        par_auth_pk = state.meta.get("_fq_kf_authority_by_contract")
        if isinstance(par_auth_pk, dict):
            auth_cks_pk.update(par_auth_pk.keys())
        for _, cand_auth in active_fq_auth_records:
            if isinstance(cand_auth, dict):
                auth_cks_pk.update(cand_auth.keys())
        if auth_cks_pk:
            dst_auth_pk: dict[str, Any] = {}
            for ck in sorted(auth_cks_pk):
                par_entry = par_auth_pk.get(ck) if isinstance(par_auth_pk, dict) else None
                fam_entries = [
                    (r_idx, cand_auth.get(ck) if isinstance(cand_auth, dict) else None)
                    for r_idx, cand_auth in active_fq_auth_records
                ]
                sig_keys_pk = {
                    e["signal_key"]
                    for _, e in fam_entries
                    if isinstance(e, dict) and isinstance(e.get("signal_key"), str)
                }
                par_sig_k: str | None = (
                    par_entry["signal_key"]
                    if isinstance(par_entry, dict) and isinstance(par_entry.get("signal_key"), str)
                    else None
                )
                touches_auth = (
                    (ck in self.output_keys)
                    or any(sk in self.output_keys for sk in sig_keys_pk)
                    or (par_sig_k is not None and par_sig_k in self.output_keys)
                )
                if not touches_auth:
                    if isinstance(par_entry, dict):
                        dst_auth_pk[ck] = par_entry
                    continue
                managed_rows_entries: list[tuple[torch.Tensor, torch.Tensor]] = []
                for r_idx, e in fam_entries:
                    cnt = int(r_idx.shape[0])
                    if isinstance(e, dict) and isinstance(e.get("active_rows"), torch.Tensor):
                        managed_rows_entries.append(
                            (r_idx, _auth_managed_rows(e, e["active_rows"]).to(device=device, dtype=torch.bool))
                        )
                    else:
                        managed_rows_entries.append((r_idx, torch.zeros((cnt,), dtype=torch.bool, device=device)))
                asm_managed_pk = _assemble_packed_values(
                    f"_fq_auth_mng:{ck}",
                    managed_rows_entries,
                    batch_size=batch_size,
                    device=device,
                    tensor_only=True,
                    inv_perm=active_inv_perm,
                )
                if len(sig_keys_pk) == 1:
                    s_key_pk = next(iter(sig_keys_pk))
                    act_rows_entries: list[tuple[torch.Tensor, torch.Tensor]] = []
                    dig_rows_entries: list[tuple[torch.Tensor, torch.Tensor]] = []
                    for r_idx, e in fam_entries:
                        cnt = int(r_idx.shape[0])
                        if (
                            isinstance(e, dict)
                            and e.get("signal_key") == s_key_pk
                            and isinstance(e.get("active_rows"), torch.Tensor)
                            and isinstance(e.get("row_digests"), torch.Tensor)
                            and e["row_digests"].shape == (cnt, 32)
                        ):
                            act_rows_entries.append((r_idx, e["active_rows"].to(device=device, dtype=torch.bool)))
                            dig_rows_entries.append((r_idx, e["row_digests"].to(device=device, dtype=torch.uint8)))
                        else:
                            act_rows_entries.append((r_idx, torch.zeros((cnt,), dtype=torch.bool, device=device)))
                            dig_rows_entries.append((r_idx, torch.zeros((cnt, 32), dtype=torch.uint8, device=device)))
                    asm_act_pk = _assemble_packed_values(
                        f"_fq_auth_act:{ck}",
                        act_rows_entries,
                        batch_size=batch_size,
                        device=device,
                        tensor_only=True,
                        inv_perm=active_inv_perm,
                    )
                    asm_dig_a_pk = _assemble_packed_values(
                        f"_fq_auth_dig:{ck}",
                        dig_rows_entries,
                        batch_size=batch_size,
                        device=device,
                        tensor_only=True,
                        inv_perm=active_inv_perm,
                    )
                    if bool((asm_managed_pk & asm_act_pk).any().item()):
                        if s_key_pk in merged_data and isinstance(merged_data[s_key_pk], torch.Tensor):
                            cur_sig_dig_pk = compute_fq_row_sha256(merged_data[s_key_pk]).to(device=device)
                            asm_act_pk = asm_act_pk & torch.all(cur_sig_dig_pk == asm_dig_a_pk, dim=1)
                        else:
                            asm_act_pk = torch.zeros_like(asm_act_pk)
                    if (
                        ck in merged_data
                        and isinstance(merged_data[ck], ChannelContract)
                        and (ck in self.output_keys or int(state.meta.get("_in_graph_wrapper_depth", 0)) == 0)
                    ):
                        _revoke_fq_contract_rows(merged_data, ck, asm_managed_pk & ~asm_act_pk, meta=merged_meta)
                    if bool(asm_managed_pk.any().item()):
                        dst_auth_pk[ck] = {
                            "signal_key": s_key_pk,
                            "row_digests": torch.where(asm_act_pk[:, None], asm_dig_a_pk, torch.zeros_like(asm_dig_a_pk)),
                            "active_rows": asm_act_pk & asm_managed_pk,
                            "managed_rows": asm_managed_pk,
                        }
                elif ck in merged_data and isinstance(merged_data[ck], ChannelContract):
                    if ck in self.output_keys or int(state.meta.get("_in_graph_wrapper_depth", 0)) == 0:
                        _revoke_fq_contract_rows(merged_data, ck, asm_managed_pk, meta=merged_meta)
                    elif bool(asm_managed_pk.any().item()):
                        dst_auth_pk[ck] = {
                            "signal_key": par_sig_k or next(iter(sig_keys_pk), "latent"),
                            "row_digests": torch.zeros((batch_size, 32), dtype=torch.uint8, device=device),
                            "active_rows": torch.zeros((batch_size,), dtype=torch.bool, device=device),
                            "managed_rows": asm_managed_pk,
                        }
            if dst_auth_pk:
                merged_meta["_fq_kf_authority_by_contract"] = dst_auth_pk
            else:
                merged_meta.pop("_fq_kf_authority_by_contract", None)
        for out_key, fn_entries in collected_fn.items():
            present_fn = [t for _, t in fn_entries if t is not None]
            if not present_fn:
                raw_fn_p = merged_meta.get("_forecast_noised_mask_by_key")
                if isinstance(raw_fn_p, dict) and out_key in raw_fn_p:
                    dst_fn_clear = dict(raw_fn_p)
                    dst_fn_clear.pop(out_key, None)
                    merged_meta["_forecast_noised_mask_by_key"] = dst_fn_clear
                continue
            fn_ws = {int(t.shape[1]) for t in present_fn if t.ndim == 2}
            if len(fn_ws) == 1 and all(t.ndim == 2 for t in present_fn):
                fw_pk = next(iter(fn_ws))
                filled_fn = [
                    (
                        r_idx,
                        t
                        if t is not None
                        else torch.zeros((int(r_idx.shape[0]), fw_pk), dtype=torch.bool, device=device),
                    )
                    for r_idx, t in fn_entries
                ]
                dst_fn_pk = (
                    dict(merged_meta["_forecast_noised_mask_by_key"])
                    if isinstance(merged_meta.get("_forecast_noised_mask_by_key"), dict)
                    else {}
                )
                dst_fn_pk[out_key] = {
                    "mask": _assemble_packed_values(
                        f"_fn_mask:{out_key}",
                        filled_fn,
                        batch_size=batch_size,
                        device=device,
                        tensor_only=True,
                        inv_perm=active_inv_perm,
                    )
                }
                merged_meta["_forecast_noised_mask_by_key"] = dst_fn_pk

        merged_y = dict(state.y)
        for key, entries in collected_y.items():
            merged_y[key] = _assemble_packed_values(
                key,
                entries,
                batch_size=batch_size,
                device=device,
                tensor_only=True,
                inv_perm=active_inv_perm,
            )

        merged_meta["family_names"] = list(self.family_names)
        merged_meta["family_counts"] = family_counts
        merged_meta["family_seeds"] = family_seeds
        merged_meta.pop("_rng_owned_by_graph", None)
        merged_meta.setdefault("packed_mixture_keys", []).append(self.family_key)
        packed_entry: dict[str, Any] = {
            "family_names": list(self.family_names),
            "family_counts": family_counts,
            "family_seeds": family_seeds,
        }
        if family_meta:
            packed_entry["family_meta"] = family_meta
        merged_meta.setdefault("packed_mixtures", {})[self.family_key] = packed_entry

        if newly_consumed:
            target_consumed = merged_meta.setdefault("_consumed_preloaded_shards", [])
            for s_key in newly_consumed:
                if s_key not in target_consumed:
                    target_consumed.append(s_key)
        _merge_oracle_and_shard_meta(
            merged_meta=merged_meta,
            parent_meta=state.meta,
            branch_metas=active_family_metas,
            merge_provenance=True,
        )
        return ProcessState(
            batch_size=batch_size,
            device=device,
            data=merged_data,
            y=merged_y,
            meta=merged_meta,
            interventions=state.interventions,
            preloaded_shards=state.preloaded_shards,
        )


class ProcessGraph(Process):
    """Process backed by a graph of ProcessOps."""

    def __init__(
        self,
        *,
        graph: GraphSpec,
        outputs: set[str],
        name: str,
        base_meta: dict[str, Any] | None = None,
        validate_intermediate_contracts: bool = True,
    ) -> None:
        """Initialize the graph-backed process."""
        super().__init__()
        if not name:
            raise ValueError("ProcessGraph name must be non-empty.")
        if not outputs:
            raise ValueError("ProcessGraph outputs must be non-empty.")
        allowed = {"latent", "events", "centers", "channel_contract"}
        if not outputs.issubset(allowed):
            raise ValueError(f"ProcessGraph outputs must be in {sorted(allowed)}.")
        if not isinstance(validate_intermediate_contracts, bool):
            raise TypeError(
                "ProcessGraph validate_intermediate_contracts must be a bool, "
                f"got {type(validate_intermediate_contracts).__name__}."
            )

        self.graph = _normalize_graphspec(graph)
        self.outputs = set(outputs)
        self.name = name
        self.base_meta = dict(base_meta or {})
        self.validate_intermediate_contracts = validate_intermediate_contracts

    def forward(
        self,
        batch_size: int,
        device: torch.device,
        *,
        rng: torch.Generator | None = None,
        interventions: InterventionSet | None = None,
        preloaded_shards: Mapping[str, PrefetchedShardTensor] | PrefetchedShardBatch | None = None,
    ) -> LatentState:
        """Run the graph and return a LatentState."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        validated_interventions = validate_interventions(interventions)
        validated_shards = _normalize_preloaded_shards(preloaded_shards)

        generator, seed, _ = rng_make_generator(rng=rng, device=device)
        meta: dict[str, Any] = {"process": self.name, "seed": seed, "trace_seeds": []}
        meta.update(self.base_meta)
        if validated_interventions:
            meta["interventions"] = [
                spec.to_dict(include_replacement=False) for spec in validated_interventions
            ]

        state = ProcessState(
            batch_size=batch_size,
            device=device,
            data={},
            y={},
            meta=meta,
            interventions=validated_interventions,
            preloaded_shards=validated_shards,
        )
        orig_meta = state.meta
        orig_meta["_rng_owned_by_graph"] = True
        ctx = (
            intermediate_contract_validation(False)
            if not self.validate_intermediate_contracts
            else nullcontext()
        )
        try:
            with ctx:
                state = self.graph(state, rng=generator)
        finally:
            orig_meta.pop("_rng_owned_by_graph", None)
            state.meta.pop("_rng_owned_by_graph", None)

        matched_nodes = set(state.meta.pop("_matched_intervention_nodes", []))
        state.meta.pop("_in_packed_subbatch", None)
        state.meta.pop("_consumed_preloaded_shards", None)
        state.meta.pop("_upstream_coupling_keys", None)
        if validated_interventions:
            for spec in validated_interventions:
                if spec.node_name is not None and spec.node_name not in matched_nodes:
                    raise ValueError(
                        f"InterventionSpec.node_name {spec.node_name!r} did not match any "
                        f"executed intervention-aware node (matched={sorted(matched_nodes)})."
                    )

        data = state.data
        if "latent" in self.outputs and "latent" not in data:
            raise ValueError("ProcessGraph outputs require 'latent' but it is missing.")
        if "events" in self.outputs and "events" not in data:
            raise ValueError("ProcessGraph outputs require 'events' but it is missing.")
        if "centers" in self.outputs and "centers" not in data:
            raise ValueError("ProcessGraph outputs require 'centers' but it is missing.")
        if "channel_contract" in self.outputs and "channel_contract" not in data:
            raise ValueError("ProcessGraph outputs require 'channel_contract' but it is missing.")

        sample_marker = f"{SAMPLES_PREFIX}/"
        samples: dict[str, dict[str, Any]] = {}
        for key, value in data.items():
            sample_index = key.find(sample_marker)
            if sample_index < 0:
                continue
            if sample_index != 0 and key[sample_index - 1] != ".":
                raise ValueError(
                    "Sample keys must start with '__samples__/' or be namespaced with '.'. "
                    f"Got '{key}'."
                )
            namespace = key[: sample_index - 1] if sample_index > 0 else ""
            sample_key = key[sample_index:]
            parts = sample_key.split("/")
            if len(parts) != 3 or parts[0] != SAMPLES_PREFIX:
                raise ValueError(
                    "Sample keys must follow '__samples__/node/param'. "
                    f"Got '{key}'."
                )
            node_key, param = parts[1], parts[2]
            if not node_key or not param:
                raise ValueError(
                    "Sample keys must include non-empty node and param names. "
                    f"Got '{key}'."
                )
            if namespace:
                node_key = f"{namespace}.{node_key}"
            node_samples = samples.setdefault(node_key, {})
            if param in node_samples:
                raise ValueError(
                    f"Duplicate sample entry for '{node_key}/{param}'."
                )
            node_samples[param] = value

        if samples:
            if "samples" in state.meta:
                raise ValueError(
                    "Process meta already defines 'samples'. "
                    "Do not set it manually when using sample keys."
                )
            state.meta["samples"] = samples

        centers = data.get(
            "centers",
            torch.empty((batch_size, 0), device=device),
        )  # [B, N]
        latent = data.get("latent")
        events = data.get("events")
        contract = data.get("channel_contract")
        if contract is not None:
            if not isinstance(contract, ChannelContract):
                raise TypeError(
                    "ProcessGraph 'channel_contract' must be a ChannelContract, "
                    f"got {type(contract).__name__}."
                )
            if latent is not None:
                contract.validate_for_signal(latent, name="ProcessGraph")
                _enforce_fq_kf_authority_keys(
                    state.meta,
                    data,
                    {"channel_contract"},
                    expected_signal_key={"channel_contract": "latent"},
                )
                contract = data["channel_contract"]
        elif "long_range_precedent" in state.meta:
            state.meta["contract_omitted"] = True

        return LatentState(
            centers=centers,
            latent=latent,
            events=events,
            y=state.y,
            meta=state.meta,
            contract=contract,
        )


class ProcessChain(ProcessGraph):
    """Linear process graph convenience wrapper."""

    def __init__(
        self,
        *,
        nodes: list[ProcessOp],
        outputs: set[str],
        name: str,
        base_meta: dict[str, Any] | None = None,
    ) -> None:
        """Initialize a linear process graph."""
        super().__init__(
            graph=Seq(nodes),
            outputs=outputs,
            name=name,
            base_meta=base_meta,
        )
