from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ..core.events import EventBatch, events_select
from ..core.rng import rng_derive_seed, rng_make_generator, rng_split
from ..core.types import ChannelContract, LatentState
from ..core.utils import SAMPLES_PREFIX
from .base import Process


@dataclass
class ProcessState:
    """Mutable container passed between process ops."""

    batch_size: int
    device: torch.device
    data: dict[str, Any]
    y: dict[str, torch.Tensor]
    meta: dict[str, Any]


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


def _normalize_graphspec(graph: GraphSpec) -> ProcessOp:
    """Normalize a graph spec into a concrete ProcessOp."""
    if isinstance(graph, ProcessOp):
        return graph
    if isinstance(graph, list):
        return Seq(graph)
    raise TypeError(f"GraphSpec must be ProcessOp or list[ProcessOp], got {type(graph).__name__}.")


def _clone_meta_value(value: Any) -> Any:
    """Recursively copy dict/list metadata containers while leaving tensors/leaves shared."""
    if isinstance(value, dict):
        return {key: _clone_meta_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_meta_value(item) for item in value]
    return value


def _clone_state(state: ProcessState) -> ProcessState:
    """Copy ProcessState with isolated data, y, and metadata containers."""
    return ProcessState(
        batch_size=state.batch_size,
        device=state.device,
        data=dict(state.data),
        y=dict(state.y),
        meta=_clone_meta_value(state.meta),
    )


def _new_trace_entries(parent_meta: dict[str, Any], branch_meta: dict[str, Any]) -> list[Any]:
    """Return trace_seeds entries appended by a branch relative to parent_meta."""
    parent_trace = parent_meta.get("trace_seeds", [])
    branch_trace = branch_meta.get("trace_seeds", [])
    if len(branch_trace) <= len(parent_trace):
        return []
    return list(branch_trace[len(parent_trace) :])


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


def _slice_value(value: Any, indices: torch.Tensor, batch_size: int) -> Any:
    """Slice batch-leading tensors, ChannelContract, or EventBatch along dim 0."""
    if isinstance(value, ChannelContract):
        return value.slice_batch(indices)
    if isinstance(value, EventBatch):
        return _slice_event_batch(value, indices)
    if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == batch_size:
        return value[indices]
    return value


def _scatter_values(
    key: str,
    entries: list[tuple[torch.Tensor, Any]],
    *,
    batch_size: int,
    device: torch.device,
) -> Any:
    """Scatter per-family output slices back into a full batch-size container."""
    first_val = entries[0][1]
    if isinstance(first_val, torch.Tensor):
        tail_shape = first_val.shape[1:]
        dtype = first_val.dtype
        out = torch.empty((batch_size, *tail_shape), dtype=dtype, device=device)  # [B, ...]
        for row_indices, val in entries:
            if not isinstance(val, torch.Tensor):
                raise TypeError(
                    f"PackedMixtureNode output '{key}' type mismatch: "
                    f"expected Tensor, got {type(val).__name__}."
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
            if val.device != device:
                raise ValueError(
                    f"PackedMixtureNode output '{key}' device mismatch: "
                    f"{val.device} vs {device}."
                )
            out[row_indices] = val
        return out

    if isinstance(first_val, ChannelContract):
        channels = first_val.channel_mask.shape[1]
        seq_len = first_val.obs_mask.shape[2]
        channel_mask = torch.empty((batch_size, channels), dtype=torch.bool, device=device)  # [B, C]
        target_mask = torch.empty((batch_size, channels), dtype=torch.bool, device=device)  # [B, C]
        known_future_mask = torch.empty((batch_size, channels), dtype=torch.bool, device=device)  # [B, C]
        is_binary = torch.empty((batch_size, channels), dtype=torch.bool, device=device)  # [B, C]
        obs_mask = torch.empty((batch_size, channels, seq_len), dtype=torch.bool, device=device)  # [B, C, L]
        origin = torch.empty((batch_size,), dtype=torch.int64, device=device)  # [B]
        future_cutoff = torch.empty((batch_size, channels), dtype=torch.int64, device=device)  # [B, C]
        for row_indices, val in entries:
            if not isinstance(val, ChannelContract):
                raise TypeError(
                    f"PackedMixtureNode output '{key}' type mismatch: "
                    f"expected ChannelContract, got {type(val).__name__}."
                )
            if val.obs_mask.shape[1:] != (channels, seq_len):
                raise ValueError(
                    f"PackedMixtureNode ChannelContract '{key}' (C, L) mismatch: "
                    f"{tuple(val.obs_mask.shape[1:])} vs {(channels, seq_len)}."
                )
            channel_mask[row_indices] = val.channel_mask
            target_mask[row_indices] = val.target_mask
            known_future_mask[row_indices] = val.known_future_mask
            is_binary[row_indices] = val.is_binary
            obs_mask[row_indices] = val.obs_mask
            origin[row_indices] = val.origin
            future_cutoff[row_indices] = val.future_cutoff
        return ChannelContract(
            channel_mask=channel_mask,
            target_mask=target_mask,
            known_future_mask=known_future_mask,
            is_binary=is_binary,
            obs_mask=obs_mask,
            origin=origin,
            future_cutoff=future_cutoff,
        )

    if isinstance(first_val, EventBatch):
        schema = first_val.schema
        param_dim = first_val.params.shape[2]
        times_dtype = first_val.times.dtype
        params_dtype = first_val.params.dtype
        max_events = 0
        for _, val in entries:
            if not isinstance(val, EventBatch):
                raise TypeError(
                    f"PackedMixtureNode output '{key}' type mismatch: "
                    f"expected EventBatch, got {type(val).__name__}."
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
        times = torch.zeros((batch_size, max_events), dtype=times_dtype, device=device)  # [B, E]
        type_ids = torch.zeros((batch_size, max_events), dtype=torch.int64, device=device)  # [B, E]
        params = torch.zeros(
            (batch_size, max_events, param_dim),
            dtype=params_dtype,
            device=device,
        )  # [B, E, P]
        mask = torch.zeros((batch_size, max_events), dtype=torch.bool, device=device)  # [B, E]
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
        for op, child_rng in zip(self.ops, child_generators, strict=True):
            out = op(out, rng=child_rng)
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
            str_key = str(key)
            if str_key in case_modules:
                raise ValueError(f"Duplicate Switch case key '{str_key}'.")
            normalized = _normalize_graphspec(op)
            case_modules[str_key] = normalized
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
        trace_entries = merged_meta.setdefault("trace_seeds", [])

        candidates: dict[int, ProcessState] = {}
        for (case_id, op), child_rng in zip(
            self.cases.items(),
            child_generators[: len(self.cases)],
            strict=True,
        ):
            branch_state = _clone_state(state)
            candidate = op(branch_state, rng=child_rng)
            for key in state.data:
                if key in candidate.data and candidate.data[key] is not state.data[key]:
                    raise ValueError(
                        f"Switch branch overwrote existing key '{key}'. "
                        "Write new keys or move the node outside Switch."
                    )
            for key in state.y:
                if key in candidate.y and candidate.y[key] is not state.y[key]:
                    raise ValueError(
                        f"Switch branch overwrote existing label '{key}'. "
                        "Write new label keys or move the node outside Switch."
                    )
            trace_entries.extend(_new_trace_entries(state.meta, candidate.meta))
            candidates[case_id] = candidate

        if self.default is not None:
            branch_state = _clone_state(state)
            base_state = self.default(
                branch_state,
                rng=child_generators[-1],
            )
            for key in state.data:
                if key in base_state.data and base_state.data[key] is not state.data[key]:
                    raise ValueError(
                        f"Switch default branch overwrote existing key '{key}'. "
                        "Write new keys or move the node outside Switch."
                    )
            for key in state.y:
                if key in base_state.y and base_state.y[key] is not state.y[key]:
                    raise ValueError(
                        f"Switch default branch overwrote existing label '{key}'. "
                        "Write new label keys or move the node outside Switch."
                    )
            trace_entries.extend(_new_trace_entries(state.meta, base_state.meta))
        else:
            first_case_id = case_ids[0]
            base_state = candidates[first_case_id]

        base_keys = set(state.data.keys())
        new_keys = set(base_state.data.keys()) - base_keys
        for candidate in candidates.values():
            candidate_new_keys = set(candidate.data.keys()) - base_keys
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

        merged_data = dict(state.data)
        for key in new_keys:
            merged_val = base_state.data[key]
            for case_id, candidate in candidates.items():
                mask = masks[case_id]
                candidate_val = candidate.data[key]
                if isinstance(merged_val, torch.Tensor):
                    if candidate_val.shape != merged_val.shape:
                        raise ValueError(
                            f"Switch candidate '{key}' shape mismatch. "
                            f"{candidate_val.shape} vs {merged_val.shape}."
                        )
                    updated = merged_val.clone()
                    updated[mask] = candidate_val[mask]
                    merged_val = updated
                elif isinstance(merged_val, EventBatch):
                    merged_val = events_select(merged_val, candidate_val, mask)
                else:
                    raise TypeError(
                        f"Switch does not support merging type {type(merged_val).__name__}."
                    )
            merged_data[key] = merged_val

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
            branch_modules[name] = normalized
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
        trace_entries = merged_meta.setdefault("trace_seeds", [])

        for (name, op), child_rng in zip(
            self.branches.items(),
            child_generators,
            strict=True,
        ):
            branch_state = _clone_state(state)
            candidate = op(branch_state, rng=child_rng)
            for key in state.data:
                if key in candidate.data and candidate.data[key] is not state.data[key]:
                    raise ValueError(
                        f"Parallel branch overwrote existing key '{key}'. "
                        "Write new keys or use Scope."
                    )
            for key in state.y:
                if key in candidate.y and candidate.y[key] is not state.y[key]:
                    raise ValueError(
                        f"Parallel branch overwrote existing label '{key}'. "
                        "Write new label keys or use Scope."
                    )
            for key in set(candidate.data.keys()) - base_keys:
                merged_data[f"{name}.{key}"] = candidate.data[key]
            for key in set(candidate.y.keys()) - base_y_keys:
                merged_y[f"{name}.{key}"] = candidate.y[key]
            trace_entries.extend(_new_trace_entries(state.meta, candidate.meta))

        return ProcessState(
            batch_size=state.batch_size,
            device=state.device,
            data=merged_data,
            y=merged_y,
            meta=merged_meta,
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
        branch_state = _clone_state(state)
        candidate = self.op(branch_state, rng=rng)
        for key in state.y:
            if key in candidate.y and candidate.y[key] is not state.y[key]:
                raise ValueError(
                    f"Scope '{self.prefix}' overwrote existing label '{key}'. "
                    "Write new label keys inside Scope."
                )
        base_keys = set(state.data.keys())
        base_y_keys = set(state.y.keys())
        merged_data = dict(state.data)
        merged_y = dict(state.y)
        merged_meta = _clone_meta_value(state.meta)
        merged_meta.setdefault("trace_seeds", []).extend(
            _new_trace_entries(state.meta, candidate.meta)
        )
        for key in set(candidate.data.keys()) - base_keys:
            merged_data[f"{self.prefix}.{key}"] = candidate.data[key]
        for key in set(candidate.y.keys()) - base_y_keys:
            merged_y[f"{self.prefix}.{key}"] = candidate.y[key]
        return ProcessState(
            batch_size=state.batch_size,
            device=state.device,
            data=merged_data,
            y=merged_y,
            meta=merged_meta,
        )


class PackedMixtureNode(ProcessOp):
    """Execute mixture families strictly on their active rows and scatter results.

    Family IDs are either sampled via multinomial draw from ``weights`` or read
    directly from ``state.data[family_key]`` (supporting pre-planned batches).
    Each family with ``b_k > 0`` active rows executes once with a batch size of
    ``b_k`` and an independent deterministically derived child RNG.
    """

    def __init__(
        self,
        *,
        families: dict[str, GraphSpec],
        weights: Sequence[float] | None = None,
        output_keys: set[str],
        family_key: str = "family_id",
        history_len: int = 0,
    ) -> None:
        """Initialize the packed mixture node."""
        super().__init__()
        if not families:
            raise ValueError("PackedMixtureNode requires at least one family.")
        if not output_keys:
            raise ValueError("PackedMixtureNode output_keys must be non-empty.")
        if not family_key:
            raise ValueError("PackedMixtureNode family_key must be non-empty.")
        if isinstance(history_len, bool) or not isinstance(history_len, int):
            raise TypeError(
                f"PackedMixtureNode history_len must be an int, got {type(history_len).__name__}."
            )
        if history_len < 0:
            raise ValueError(f"PackedMixtureNode history_len must be >= 0, got {history_len}.")

        family_modules: dict[str, nn.Module] = {}
        self.families: dict[str, ProcessOp] = {}
        self.family_names: list[str] = []
        for name, spec in families.items():
            _validate_module_key(name, context="PackedMixtureNode family")
            normalized = _normalize_graphspec(spec)
            family_modules[name] = normalized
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
            weight_tensor = torch.tensor(list(weights), dtype=torch.float32)  # [K]
            if not torch.all(torch.isfinite(weight_tensor)) or torch.any(weight_tensor < 0):
                raise ValueError("PackedMixtureNode weights must be finite and non-negative.")
            total = float(weight_tensor.sum().item())
            if total <= 0.0:
                raise ValueError("PackedMixtureNode weights must have positive sum.")
            probs = weight_tensor / total  # [K]
        self.register_buffer("probs", probs)

        self.output_keys = set(output_keys)
        self.family_key = family_key
        self.history_len = history_len

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Partition rows by family ID, run only active families, and scatter outputs."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        num_families = len(self.family_names)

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
            if raw_ids.device != device:
                raise ValueError(
                    f"Pre-planned '{self.family_key}' device {raw_ids.device} "
                    f"does not match state device {device}."
                )
            family_ids = raw_ids.to(torch.int64)  # [B]
            if torch.any((family_ids < 0) | (family_ids >= num_families)):
                raise ValueError(
                    f"Pre-planned '{self.family_key}' values must lie in [0, {num_families - 1}]."
                )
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
        collected_y: dict[str, list[tuple[torch.Tensor, Any]]] = {}
        expected_new_y_keys: set[str] | None = None

        merged_meta = _clone_meta_value(state.meta)
        trace_entries = merged_meta.setdefault("trace_seeds", [])
        family_counts: dict[str, int] = {}
        family_seeds: dict[str, int] = {}

        offset = 0
        for family_idx, family_name in enumerate(self.family_names):
            active_count = int(counts_list[family_idx])
            family_counts[family_name] = active_count
            if active_count == 0:
                continue
            row_indices = order[offset : offset + active_count]  # [b_k]
            offset += active_count

            family_seed = rng_derive_seed(base_seed, family_idx)
            family_seeds[family_name] = family_seed
            family_rng = torch.Generator(device=device)
            family_rng.manual_seed(family_seed)

            sub_data = {
                key: _slice_value(val, row_indices, batch_size)
                for key, val in state.data.items()
            }
            sub_y = {
                key: _slice_value(val, row_indices, batch_size)
                for key, val in state.y.items()
            }
            sub_meta = _clone_meta_value(state.meta)
            sub_state = ProcessState(
                batch_size=active_count,
                device=device,
                data=sub_data,
                y=sub_y,
                meta=sub_meta,
            )

            candidate = self.families[family_name](sub_state, rng=family_rng)

            missing_outputs = self.output_keys - set(candidate.data.keys())
            if missing_outputs:
                raise ValueError(
                    f"PackedMixtureNode family '{family_name}' is missing required output keys "
                    f"{sorted(missing_outputs)}."
                )

            if self.history_len > 0:
                latent_out = candidate.data.get("latent")
                contract_out = candidate.data.get("channel_contract")
                for out_key in self.output_keys:
                    out_val = candidate.data[out_key]
                    if isinstance(out_val, torch.Tensor) and out_val.ndim == 3:
                        if out_val.shape[2] <= self.history_len:
                            raise ValueError(
                                f"PackedMixtureNode family '{family_name}' output '{out_key}' "
                                f"length {out_val.shape[2]} must exceed history_len={self.history_len}."
                            )
                if isinstance(contract_out, ChannelContract):
                    if contract_out.obs_mask.shape[2] <= self.history_len:
                        raise ValueError(
                            f"PackedMixtureNode family '{family_name}' channel_contract length "
                            f"{contract_out.obs_mask.shape[2]} must exceed history_len={self.history_len}."
                        )
                    if isinstance(latent_out, torch.Tensor) and latent_out.ndim == 3:
                        contract_out.validate_for_signal(
                            latent_out,
                            name=f"PackedMixtureNode({family_name})",
                        )

            for out_key in self.output_keys:
                collected_outputs[out_key].append((row_indices, candidate.data[out_key]))

            for key in state.y:
                if key in candidate.y and candidate.y[key] is not sub_y[key]:
                    raise ValueError(
                        f"PackedMixtureNode family '{family_name}' overwrote existing label '{key}'."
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

            trace_entries.extend(_new_trace_entries(state.meta, candidate.meta))

        merged_data = dict(state.data)
        merged_data[self.family_key] = family_ids
        for out_key in self.output_keys:
            merged_data[out_key] = _scatter_values(
                out_key,
                collected_outputs[out_key],
                batch_size=batch_size,
                device=device,
            )

        merged_y = dict(state.y)
        for key, entries in collected_y.items():
            merged_y[key] = _scatter_values(
                key,
                entries,
                batch_size=batch_size,
                device=device,
            )

        merged_meta["family_names"] = list(self.family_names)
        merged_meta["family_counts"] = family_counts
        merged_meta["family_seeds"] = family_seeds

        return ProcessState(
            batch_size=batch_size,
            device=device,
            data=merged_data,
            y=merged_y,
            meta=merged_meta,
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

        self.graph = _normalize_graphspec(graph)
        self.outputs = set(outputs)
        self.name = name
        self.base_meta = dict(base_meta or {})

    def forward(
        self,
        batch_size: int,
        device: torch.device,
        *,
        rng: torch.Generator | None = None,
    ) -> LatentState:
        """Run the graph and return a LatentState."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")

        generator, seed, _ = rng_make_generator(rng=rng, device=device)
        meta = {"process": self.name, "seed": seed, "trace_seeds": []}
        meta.update(self.base_meta)

        state = ProcessState(
            batch_size=batch_size,
            device=device,
            data={},
            y={},
            meta=meta,
        )
        state = self.graph(state, rng=generator)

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
