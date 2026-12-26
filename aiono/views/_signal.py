from __future__ import annotations

from typing import Any

import torch

from ..core.types import ChannelContract, LatentState, Observation
from ..core.utils import utils_extract_process_meta, utils_sum_latent


def views_extract_signal(
    input_state: LatentState | Observation,
    *,
    name: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
    """Extract a signal `[B, C, L]`, labels, and process meta from an input state.

    - If input is `LatentState`, sums latent components into a single-channel signal.
    - If input is `Observation`, returns the observation signal and process meta.
    """
    if not name:
        raise ValueError("name must be non-empty.")

    if isinstance(input_state, LatentState):
        if input_state.latent is None:
            raise ValueError(f"{name} requires LatentState.latent to be present.")
        signal = utils_sum_latent(input_state.latent)  # [B, 1, L]
        return signal, input_state.y, input_state.meta

    if isinstance(input_state, Observation):
        process_meta = utils_extract_process_meta(input_state.meta)
        return input_state.x, input_state.y, process_meta

    raise TypeError(
        f"{name} expects LatentState or Observation, got {type(input_state).__name__}."
    )


def views_extract_contract(
    input_state: LatentState | Observation,
    signal: torch.Tensor,
    *,
    name: str,
) -> ChannelContract | None:
    """Return and validate the preserved ChannelContract for an extracted signal.

    Fails fast if a multivariate ``LatentState`` carrying a ``ChannelContract``
    was summed down to a single channel; callers must route such states through
    ``DenseLatentView`` or ``ECGLeadsView`` first.
    """
    contract = input_state.contract
    if contract is None:
        return None
    if isinstance(input_state, LatentState) and input_state.latent is not None:
        if input_state.latent.shape[1] != signal.shape[1]:
            raise ValueError(
                f"{name} sums LatentState.latent from K={input_state.latent.shape[1]} "
                f"to C={signal.shape[1]}, which invalidates its ChannelContract. "
                "Use DenseLatentView for multivariate passthrough or ECGLeadsView for K->C mixing."
            )
    contract.validate_for_signal(signal, name=name)
    return contract


def views_invalidate_binary(
    contract: ChannelContract | None,
    applied_mask: torch.Tensor | bool,
) -> ChannelContract | None:
    """Clear ``is_binary`` and ``is_categorical`` on channels altered by a continuous transform."""
    if contract is None:
        return None
    assert contract.is_categorical is not None
    if isinstance(applied_mask, bool):
        if not applied_mask:
            return contract
        return contract.replace(
            is_binary=torch.zeros_like(contract.is_binary),
            is_categorical=torch.zeros_like(contract.is_categorical),
        )
    if applied_mask.ndim == 1:
        channel_applied = applied_mask[:, None].expand_as(contract.is_binary)  # [B, C]
    else:
        channel_applied = applied_mask  # [B, C]
    return contract.replace(
        is_binary=contract.is_binary & ~channel_applied,
        is_categorical=contract.is_categorical & ~channel_applied,
    )


def _iter_view_entries(meta: dict[str, Any]) -> list[dict[str, Any]]:
    views = meta.get("views")
    if isinstance(views, list):
        return [entry for entry in views if isinstance(entry, dict)]
    if meta.get("view") is not None:
        return [meta]
    return []


def views_has_event_stream(meta: dict[str, Any]) -> bool:
    """Return True if ``meta`` originates from ``EventStreamView``."""
    return any(entry.get("view") == "EventStreamView" for entry in _iter_view_entries(meta))


def views_propagate_firewall_meta(
    input_state: LatentState | Observation,
    meta: dict[str, Any],
    *,
    propagate_perm: bool = True,
) -> dict[str, Any]:
    """Preserve dropped-contract, ``VariatePermutationView``, and origin-fitted transform metadata."""
    if not isinstance(input_state, Observation) or not isinstance(input_state.meta, dict):
        return meta
    in_meta = input_state.meta
    entries = _iter_view_entries(in_meta)
    dropped = in_meta.get("contract_dropped") is True or any(
        entry.get("contract_dropped") is True for entry in entries
    )
    if dropped:
        meta["contract_dropped"] = True

    origin_fitted = in_meta.get("firewall_has_origin_fitted_transform") is True or any(
        entry.get("firewall_has_origin_fitted_transform") is True
        or entry.get("view") in ("NormalizeView", "ComplexPowerNormalizeView")
        or (entry.get("view") == "ECGLeadsView" and entry.get("causal_only") is False)
        or (
            entry.get("view") == "TargetEncodeCategoricalView"
            and entry.get("mode") == "history_only"
        )
        for entry in entries
    )
    if origin_fitted:
        meta["firewall_has_origin_fitted_transform"] = True

    if propagate_perm:
        perm_entries = [entry for entry in entries if entry.get("view") == "VariatePermutationView"]
        if perm_entries:
            prior_views = list(meta.get("views", [])) if isinstance(meta.get("views"), list) else []
            if not any(isinstance(e, dict) and e.get("view") == "VariatePermutationView" for e in prior_views):
                meta["views"] = [*perm_entries, *prior_views]
    return meta
