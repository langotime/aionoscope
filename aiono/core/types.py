"""Core data contracts (``LatentState``, ``Observation``, ``ChannelContract``, ``ModelInput``, ``InterventionSpec``).

Lean: ``lean/Aiono/Causal/{Contract,Interventions}.lean``.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import math
from typing import Any, Iterator, Literal
import uuid

import torch

from .events import EventBatch

_UNSET: Any = object()
_VALIDATE_INTERMEDIATE_CONTRACTS: ContextVar[bool] = ContextVar(
    "aiono_validate_intermediate_contracts", default=True
)


@contextmanager
def intermediate_contract_validation(enabled: bool) -> Iterator[None]:
    """Scope intermediate ``ChannelContract`` GPU invariant syncs for trusted graph hops.

    Never affects boundary validators (``ModelInput.from_observation``,
    ``to_grouped_forecast_batch``, ``extract_grouped_supervision``), which
    always call ``ChannelContract.validate_invariants()`` unconditionally.
    """
    token = _VALIDATE_INTERMEDIATE_CONTRACTS.set(bool(enabled))
    try:
        yield
    finally:
        _VALIDATE_INTERMEDIATE_CONTRACTS.reset(token)

InterventionMode = Literal[
    "zero",
    "constant",
    "scale",
    "shift",
    "replace_tensor",
    "permute_batch",
]
SUPPORTED_INTERVENTION_MODES: tuple[str, ...] = (
    "zero",
    "constant",
    "scale",
    "shift",
    "replace_tensor",
    "permute_batch",
)
_TORCH_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "torch.float32": torch.float32,
    "torch.float64": torch.float64,
    "torch.int32": torch.int32,
    "torch.int64": torch.int64,
    "torch.bool": torch.bool,
}


def _validate_non_bool_int(value: Any, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


@dataclass(frozen=True, eq=False)
class InterventionSpec:
    """Serializable structural ``do(channel)`` intervention specification.

    Forbids arbitrary Python callables so every intervention can be logged in
    process metadata and replayed deterministically. Note: ``t_start`` and
    ``t_end`` are indexed in the time coordinates of the receiving node (for
    ``CovariateEffectsNode``, pre-crop ``[0, H + L)`` coordinates).
    """

    target_channel: int
    mode: InterventionMode
    value: float = 0.0
    replacement: torch.Tensor | None = None
    t_start: int | None = None
    t_end: int | None = None
    node_name: str | None = None

    def __eq__(self, other: object) -> bool:
        if type(other) is not InterventionSpec:
            return NotImplemented
        same_scalars = (
            self.target_channel == other.target_channel
            and self.mode == other.mode
            and self.value == other.value
            and self.t_start == other.t_start
            and self.t_end == other.t_end
            and self.node_name == other.node_name
        )
        if not same_scalars:
            return False
        if self.replacement is None and other.replacement is None:
            return True
        if self.replacement is None or other.replacement is None:
            return False
        return (
            self.replacement.shape == other.replacement.shape
            and self.replacement.dtype == other.replacement.dtype
            and self.replacement.device == other.replacement.device
            and bool(torch.equal(self.replacement, other.replacement))
        )

    def to(self, device: torch.device | str) -> InterventionSpec:
        """Return a copy with ``replacement`` (if any) moved to ``device``."""
        if self.replacement is None:
            return self
        return InterventionSpec(
            target_channel=self.target_channel,
            mode=self.mode,
            value=self.value,
            replacement=self.replacement.to(device=device),
            t_start=self.t_start,
            t_end=self.t_end,
            node_name=self.node_name,
        )

    def __post_init__(self) -> None:
        """Validate target index, intervention mode, numeric bounds, and replacement shape."""
        _validate_non_bool_int(
            self.target_channel, name="InterventionSpec.target_channel", minimum=0
        )
        if self.mode not in SUPPORTED_INTERVENTION_MODES:
            raise ValueError(
                f"Unsupported InterventionSpec.mode {self.mode!r}; "
                f"allowed={SUPPORTED_INTERVENTION_MODES}."
            )
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise TypeError(
                f"InterventionSpec.value must be a finite number, got {type(self.value).__name__}."
            )
        if not math.isfinite(float(self.value)):
            raise ValueError(f"InterventionSpec.value must be finite, got {self.value!r}.")
        object.__setattr__(self, "value", float(self.value))

        if self.mode == "replace_tensor":
            if not isinstance(self.replacement, torch.Tensor):
                raise TypeError(
                    "InterventionSpec(mode='replace_tensor') requires a torch.Tensor replacement."
                )
            if self.replacement.ndim not in (1, 2):
                raise ValueError(
                    "InterventionSpec.replacement must have shape [T] or [B, T], "
                    f"got {tuple(self.replacement.shape)}."
                )
            if not (self.replacement.is_floating_point() or self.replacement.dtype == torch.bool):
                raise ValueError(
                    "InterventionSpec.replacement must be floating-point or bool, "
                    f"got {self.replacement.dtype}."
                )
            if self.replacement.is_floating_point() and not bool(
                torch.isfinite(self.replacement).all().item()
            ):
                raise ValueError("InterventionSpec.replacement values must all be finite.")
        elif self.replacement is not None:
            raise ValueError(
                f"InterventionSpec.replacement is only valid for mode='replace_tensor', "
                f"got mode={self.mode!r}."
            )

        if self.t_start is not None:
            _validate_non_bool_int(self.t_start, name="InterventionSpec.t_start", minimum=0)
        if self.t_end is not None:
            _validate_non_bool_int(self.t_end, name="InterventionSpec.t_end", minimum=0)
        if self.t_start is not None and self.t_end is not None and self.t_end < self.t_start:
            raise ValueError(
                f"InterventionSpec.t_end ({self.t_end}) must be >= t_start ({self.t_start})."
            )
        if self.node_name is not None and (
            not isinstance(self.node_name, str) or not self.node_name
        ):
            raise ValueError(
                f"InterventionSpec.node_name must be a non-empty string or None, got {self.node_name!r}."
            )

    def to_dict(self, *, include_replacement: bool = True) -> dict[str, Any]:
        """Serialize this spec to a JSON-compatible dictionary."""
        rep_payload: dict[str, Any] | None = None
        if self.replacement is not None:
            if include_replacement:
                rep_payload = {
                    "dtype": str(self.replacement.dtype),
                    "shape": list(self.replacement.shape),
                    "data": self.replacement.detach().cpu().tolist(),
                }
            else:
                rep_payload = {
                    "dtype": str(self.replacement.dtype),
                    "shape": list(self.replacement.shape),
                }
        return {
            "target_channel": self.target_channel,
            "mode": self.mode,
            "value": self.value,
            "replacement": rep_payload,
            "t_start": self.t_start,
            "t_end": self.t_end,
            "node_name": self.node_name,
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        device: torch.device | str | None = None,
    ) -> InterventionSpec:
        """Reconstruct a validated ``InterventionSpec`` from ``to_dict()`` output."""
        if not isinstance(payload, dict):
            raise TypeError(
                f"InterventionSpec.from_dict expects a dict, got {type(payload).__name__}."
            )
        required = {"target_channel", "mode"}
        missing = required - set(payload.keys())
        if missing:
            raise ValueError(f"InterventionSpec payload missing required keys: {sorted(missing)}.")
        rep_raw = payload.get("replacement")
        replacement: torch.Tensor | None = None
        if rep_raw is not None:
            if not isinstance(rep_raw, dict) or "data" not in rep_raw or "dtype" not in rep_raw:
                raise ValueError(
                    "InterventionSpec 'replacement' payload must include 'dtype' and 'data' "
                    "for lossless deserialization."
                )
            dtype_name = rep_raw["dtype"]
            if dtype_name not in _TORCH_DTYPE_BY_NAME:
                raise ValueError(f"Unsupported replacement dtype {dtype_name!r}.")
            replacement = torch.tensor(
                rep_raw["data"],
                dtype=_TORCH_DTYPE_BY_NAME[dtype_name],
                device=device,
            )
            if "shape" in rep_raw and list(replacement.shape) != list(rep_raw["shape"]):
                raise ValueError(
                    f"Deserialized replacement shape {list(replacement.shape)} "
                    f"does not match recorded shape {rep_raw['shape']}."
                )
        return cls(
            target_channel=payload["target_channel"],
            mode=payload["mode"],
            value=payload.get("value", 0.0),
            replacement=replacement,
            t_start=payload.get("t_start"),
            t_end=payload.get("t_end"),
            node_name=payload.get("node_name"),
        )


InterventionSet = tuple[InterventionSpec, ...]


def validate_interventions(interventions: InterventionSet | None) -> InterventionSet | None:
    """Validate an optional tuple of ``InterventionSpec`` objects."""
    if interventions is None:
        return None
    if not isinstance(interventions, tuple):
        raise TypeError(
            "interventions must be a tuple[InterventionSpec, ...] or None, "
            f"got {type(interventions).__name__}."
        )
    for idx, item in enumerate(interventions):
        if not isinstance(item, InterventionSpec):
            raise TypeError(
                f"interventions[{idx}] must be an InterventionSpec, got {type(item).__name__}."
            )
    return interventions


def intervention_active_mask(
    batch_size: int,
    seq_len: int,
    spec: InterventionSpec,
    *,
    device: torch.device,
    channel_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``bool[B, T]`` marking rows and timestamps targeted by ``spec``."""
    start = 0 if spec.t_start is None else spec.t_start
    end = seq_len if spec.t_end is None else spec.t_end
    if start > seq_len or end > seq_len:
        raise ValueError(
            f"InterventionSpec window [{start}, {end}) exceeds sequence length {seq_len}."
        )
    time_idx = torch.arange(seq_len, device=device, dtype=torch.int64)[None, :]  # [1, T]
    time_active = (time_idx >= start) & (time_idx < end)  # [1, T]
    if channel_mask is not None:
        if channel_mask.shape[0] != batch_size:
            raise ValueError(
                f"channel_mask batch size {channel_mask.shape[0]} does not match {batch_size}."
            )
        if spec.target_channel >= channel_mask.shape[1]:
            raise ValueError(
                f"InterventionSpec.target_channel {spec.target_channel} out of range "
                f"for C={channel_mask.shape[1]}."
            )
        ch_valid = channel_mask[:, spec.target_channel : spec.target_channel + 1]  # [B, 1]
    else:
        ch_valid = torch.ones((batch_size, 1), dtype=torch.bool, device=device)  # [B, 1]
    return ch_valid & time_active  # [B, T]


def apply_channel_intervention(
    tensor: torch.Tensor,
    spec: InterventionSpec,
    *,
    channel_mask: torch.Tensor | None = None,
    batch_perm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a copy of ``tensor [B, C, T]`` with ``spec`` applied out-of-place."""
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
        raise ValueError(
            "apply_channel_intervention expects a 3-D Tensor [B, C, T], "
            f"got {type(tensor).__name__} with shape {getattr(tensor, 'shape', None)}."
        )
    batch_size, channels, seq_len = tensor.shape
    ch = spec.target_channel
    if ch >= channels:
        raise ValueError(
            f"InterventionSpec.target_channel {ch} out of range for tensor with C={channels}."
        )
    if channel_mask is not None:
        if channel_mask.ndim != 2 or channel_mask.shape != (batch_size, channels):
            raise ValueError(
                f"channel_mask must have shape {(batch_size, channels)}, "
                f"got {tuple(channel_mask.shape)}."
            )
        if channel_mask.dtype != torch.bool:
            raise ValueError(
                f"channel_mask must have dtype torch.bool, got {channel_mask.dtype}."
            )
        if channel_mask.device != tensor.device:
            raise ValueError(
                f"channel_mask device {channel_mask.device} does not match "
                f"tensor device {tensor.device}."
            )

    active = intervention_active_mask(
        batch_size,
        seq_len,
        spec,
        device=tensor.device,
        channel_mask=channel_mask,
    )  # [B, T]
    orig = tensor[:, ch, :]  # [B, T]

    if spec.mode == "zero":
        candidate = torch.zeros_like(orig)
    elif spec.mode == "constant":
        candidate = torch.full_like(orig, spec.value)
    elif spec.mode == "scale":
        candidate = orig * spec.value
    elif spec.mode == "shift":
        candidate = orig + spec.value
    elif spec.mode == "replace_tensor":
        assert spec.replacement is not None
        rep = spec.replacement
        if rep.device != tensor.device:
            raise ValueError(
                f"InterventionSpec.replacement device {rep.device} does not match "
                f"tensor device {tensor.device}."
            )
        if rep.ndim == 1:
            if rep.shape[0] != seq_len:
                raise ValueError(
                    f"1-D replacement length {rep.shape[0]} must match T={seq_len}."
                )
            candidate = rep.to(dtype=orig.dtype)[None, :].expand(batch_size, seq_len)  # [B, T]
        else:
            if rep.shape != (batch_size, seq_len):
                raise ValueError(
                    f"2-D replacement shape {tuple(rep.shape)} must match {(batch_size, seq_len)}."
                )
            candidate = rep.to(dtype=orig.dtype)  # [B, T]
    else:
        # mode == "permute_batch"
        if batch_perm is None:
            raise ValueError(
                "InterventionSpec(mode='permute_batch') requires explicit batch_perm [B]."
            )
        if batch_perm.shape != (batch_size,) or batch_perm.dtype != torch.int64:
            raise ValueError(
                f"batch_perm must be int64 tensor of shape {(batch_size,)}, "
                f"got dtype={batch_perm.dtype}, shape={tuple(batch_perm.shape)}."
            )
        if batch_perm.device != tensor.device:
            raise ValueError(
                f"batch_perm device {batch_perm.device} does not match "
                f"tensor device {tensor.device}."
            )
        candidate = orig.index_select(0, batch_perm)  # [B, T]

    updated = torch.where(active, candidate, orig)  # [B, T]
    out = tensor.clone()  # [B, C, T]
    out[:, ch, :] = updated
    return out


def sanitize_category_codes(
    values: torch.Tensor,
    *,
    max_valid_code: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map raw category tensor values to safe ``int64`` indices in ``[0, max_valid_code + 1]``.

    Valid codes are finite integer-valued entries in ``[0, max_valid_code]``.
    Any NaN, inf, negative, fractional, or out-of-range value maps to the
    reserved invalid/unknown bucket ``max_valid_code + 1`` before any indexing or
    gather (preventing CUDA device-side asserts).

    Returns:
        ``(safe_codes: int64[...], is_valid: bool[...])``.
    """
    if isinstance(max_valid_code, bool) or not isinstance(max_valid_code, int) or max_valid_code < 0:
        raise ValueError(
            f"max_valid_code must be a non-negative int, got {max_valid_code!r}."
        )
    unknown_bucket = max_valid_code + 1
    if values.is_floating_point():
        # Compare in float64 so float32 rounding never lets values > max_valid_code pass.
        work = values.to(dtype=torch.float64) if values.dtype != torch.float64 else values
        is_finite = torch.isfinite(work)
        is_int = work == torch.floor(work)
        in_range = (work >= 0.0) & (work <= float(max_valid_code))
        is_valid = is_finite & is_int & in_range
        safe_val = torch.where(is_valid, work, torch.zeros_like(work))
        codes = torch.where(
            is_valid,
            safe_val.to(dtype=torch.int64),
            torch.full(values.shape, unknown_bucket, dtype=torch.int64, device=values.device),
        )
        return codes, is_valid
    if values.dtype == torch.bool:
        codes_i64 = values.to(dtype=torch.int64)
        is_valid = codes_i64 <= max_valid_code
        codes = torch.where(
            is_valid,
            codes_i64,
            torch.full(values.shape, unknown_bucket, dtype=torch.int64, device=values.device),
        )
        return codes, is_valid
    if values.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        codes_i64 = values.to(dtype=torch.int64)
        is_valid = (codes_i64 >= 0) & (codes_i64 <= max_valid_code)
        codes = torch.where(
            is_valid,
            codes_i64,
            torch.full(values.shape, unknown_bucket, dtype=torch.int64, device=values.device),
        )
        return codes, is_valid
    raise TypeError(f"Unsupported category tensor dtype {values.dtype}.")


@dataclass(frozen=True)
class ChannelContract:
    """Model-visible availability and masking contract for multivariate time series.

    Polarity:
        ``obs_mask == True`` marks observed/finite entries.
        ``~obs_mask`` marks missing or NaN entries, distinct from future target masking.
    """

    channel_mask: torch.Tensor  # bool[B, C]
    target_mask: torch.Tensor  # bool[B, C]
    known_future_mask: torch.Tensor  # bool[B, C]
    is_binary: torch.Tensor  # bool[B, C]
    obs_mask: torch.Tensor  # bool[B, C, L]
    origin: torch.Tensor  # int64[B]
    future_cutoff: torch.Tensor  # int64[B, C]
    is_categorical: torch.Tensor | None = None  # bool[B, C]

    def __post_init__(self) -> None:
        """Validate shapes, dtypes, device alignment, subset rules, and index bounds."""
        if not isinstance(self.channel_mask, torch.Tensor):
            raise TypeError(
                "ChannelContract.channel_mask must be a torch.Tensor, "
                f"got {type(self.channel_mask).__name__}."
            )
        if self.channel_mask.ndim != 2:
            raise ValueError(
                "ChannelContract.channel_mask must have shape [B, C], "
                f"got {tuple(self.channel_mask.shape)}."
            )
        if self.channel_mask.dtype != torch.bool:
            raise ValueError(
                "ChannelContract.channel_mask must have dtype torch.bool, "
                f"got {self.channel_mask.dtype}."
            )
        if self.is_categorical is None:
            object.__setattr__(self, "is_categorical", torch.zeros_like(self.channel_mask))
        is_categorical = self.is_categorical
        assert is_categorical is not None

        tensor_fields = (
            ("channel_mask", self.channel_mask),
            ("target_mask", self.target_mask),
            ("known_future_mask", self.known_future_mask),
            ("is_binary", self.is_binary),
            ("obs_mask", self.obs_mask),
            ("origin", self.origin),
            ("future_cutoff", self.future_cutoff),
            ("is_categorical", is_categorical),
        )
        for field_name, tensor in tensor_fields[1:]:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"ChannelContract.{field_name} must be a torch.Tensor, "
                    f"got {type(tensor).__name__}."
                )

        batch_size, channels = self.channel_mask.shape

        if self.target_mask.shape != (batch_size, channels):
            raise ValueError(
                "ChannelContract.target_mask must match channel_mask shape "
                f"{(batch_size, channels)}, got {tuple(self.target_mask.shape)}."
            )
        if self.known_future_mask.shape != (batch_size, channels):
            raise ValueError(
                "ChannelContract.known_future_mask must match channel_mask shape "
                f"{(batch_size, channels)}, got {tuple(self.known_future_mask.shape)}."
            )
        if self.is_binary.shape != (batch_size, channels):
            raise ValueError(
                "ChannelContract.is_binary must match channel_mask shape "
                f"{(batch_size, channels)}, got {tuple(self.is_binary.shape)}."
            )
        if is_categorical.shape != (batch_size, channels):
            raise ValueError(
                "ChannelContract.is_categorical must match channel_mask shape "
                f"{(batch_size, channels)}, got {tuple(is_categorical.shape)}."
            )
        if self.obs_mask.ndim != 3 or self.obs_mask.shape[:2] != (batch_size, channels):
            raise ValueError(
                "ChannelContract.obs_mask must have shape [B, C, L] matching "
                f"{(batch_size, channels)}, got {tuple(self.obs_mask.shape)}."
            )
        if self.origin.shape != (batch_size,):
            raise ValueError(
                f"ChannelContract.origin must have shape {(batch_size,)}, "
                f"got {tuple(self.origin.shape)}."
            )
        if self.future_cutoff.shape != (batch_size, channels):
            raise ValueError(
                "ChannelContract.future_cutoff must have shape "
                f"{(batch_size, channels)}, got {tuple(self.future_cutoff.shape)}."
            )

        for field_name, tensor in (
            ("target_mask", self.target_mask),
            ("known_future_mask", self.known_future_mask),
            ("is_binary", self.is_binary),
            ("is_categorical", is_categorical),
            ("obs_mask", self.obs_mask),
        ):
            if tensor.dtype != torch.bool:
                raise ValueError(
                    f"ChannelContract.{field_name} must have dtype torch.bool, "
                    f"got {tensor.dtype}."
                )
        for field_name, tensor in (
            ("origin", self.origin),
            ("future_cutoff", self.future_cutoff),
        ):
            if tensor.dtype != torch.int64:
                raise ValueError(
                    f"ChannelContract.{field_name} must have dtype torch.int64, "
                    f"got {tensor.dtype}."
                )

        device = self.channel_mask.device
        for field_name, tensor in tensor_fields[1:]:
            if tensor.device != device:
                raise ValueError(
                    f"ChannelContract.{field_name} device {tensor.device} does not match "
                    f"channel_mask device {device}."
                )

        if _VALIDATE_INTERMEDIATE_CONTRACTS.get():
            self.validate_invariants()

    def validate_invariants(self) -> None:
        """Unconditionally verify subset, disjointness, and [0, L] bounds on all tensors."""
        is_categorical = self.is_categorical
        assert is_categorical is not None
        device = self.channel_mask.device
        # Fuse invariant checks into a single host-device synchronization on CUDA.
        seq_len = self.obs_mask.shape[2]
        bad_target = torch.any(self.target_mask & ~self.channel_mask)
        bad_known = torch.any(self.known_future_mask & ~self.channel_mask)
        bad_disjoint = torch.any(self.target_mask & self.known_future_mask)
        bad_cat_subset = torch.any(is_categorical & ~self.channel_mask)
        bad_cat_binary = torch.any(is_categorical & self.is_binary)
        bad_cat_target = torch.any(is_categorical & self.target_mask)
        if self.origin.numel() > 0:
            bad_origin = torch.any((self.origin < 0) | (self.origin > seq_len))
        else:
            bad_origin = torch.tensor(False, dtype=torch.bool, device=device)
        if self.future_cutoff.numel() > 0:
            bad_cutoff = torch.any((self.future_cutoff < 0) | (self.future_cutoff > seq_len))
        else:
            bad_cutoff = torch.tensor(False, dtype=torch.bool, device=device)

        flags = torch.stack(
            [
                bad_target,
                bad_known,
                bad_disjoint,
                bad_cat_subset,
                bad_cat_binary,
                bad_cat_target,
                bad_origin,
                bad_cutoff,
            ]
        )
        if torch.any(flags):
            flag_list = flags.tolist()
            if flag_list[0]:
                raise ValueError("ChannelContract.target_mask must be a subset of channel_mask.")
            if flag_list[1]:
                raise ValueError(
                    "ChannelContract.known_future_mask must be a subset of channel_mask."
                )
            if flag_list[2]:
                raise ValueError(
                    "ChannelContract.known_future_mask must be disjoint from target_mask."
                )
            if flag_list[3]:
                raise ValueError(
                    "ChannelContract.is_categorical must be a subset of channel_mask."
                )
            if flag_list[4]:
                raise ValueError(
                    "ChannelContract.is_categorical must be disjoint from is_binary."
                )
            if flag_list[5]:
                raise ValueError(
                    "ChannelContract.is_categorical must be disjoint from target_mask."
                )
            if flag_list[6]:
                raise ValueError(
                    f"ChannelContract.origin values must lie in [0, {seq_len}]."
                )
            if flag_list[7]:
                raise ValueError(
                    f"ChannelContract.future_cutoff values must lie in [0, {seq_len}]."
                )

    @classmethod
    def _construct_unchecked(
        cls,
        *,
        channel_mask: torch.Tensor,
        target_mask: torch.Tensor,
        known_future_mask: torch.Tensor,
        is_binary: torch.Tensor,
        obs_mask: torch.Tensor,
        origin: torch.Tensor,
        future_cutoff: torch.Tensor,
        is_categorical: torch.Tensor,
    ) -> ChannelContract:
        """Internal constructor bypassing ``__post_init__`` sync checks for already-valid tensors."""
        instance = object.__new__(cls)
        object.__setattr__(instance, "channel_mask", channel_mask)
        object.__setattr__(instance, "target_mask", target_mask)
        object.__setattr__(instance, "known_future_mask", known_future_mask)
        object.__setattr__(instance, "is_binary", is_binary)
        object.__setattr__(instance, "obs_mask", obs_mask)
        object.__setattr__(instance, "origin", origin)
        object.__setattr__(instance, "future_cutoff", future_cutoff)
        object.__setattr__(instance, "is_categorical", is_categorical)
        return instance

    def replace(
        self,
        *,
        channel_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        known_future_mask: torch.Tensor | None = None,
        is_binary: torch.Tensor | None = None,
        obs_mask: torch.Tensor | None = None,
        origin: torch.Tensor | None = None,
        future_cutoff: torch.Tensor | None = None,
        is_categorical: torch.Tensor | None = None,
    ) -> ChannelContract:
        """Return a validated copy with selected fields replaced."""
        next_channel = self.channel_mask if channel_mask is None else channel_mask
        next_target = self.target_mask if target_mask is None else target_mask
        next_known = (
            self.known_future_mask if known_future_mask is None else known_future_mask
        )
        next_binary = self.is_binary if is_binary is None else is_binary
        next_obs = self.obs_mask if obs_mask is None else obs_mask
        next_origin = self.origin if origin is None else origin
        next_cutoff = self.future_cutoff if future_cutoff is None else future_cutoff
        next_cat = self.is_categorical if is_categorical is None else is_categorical
        assert self.is_categorical is not None and next_cat is not None

        # Fast path restricted strictly to obs_mask-only updates so is_binary/is_categorical
        # changes always revalidate disjointness and subset invariants.
        if (
            channel_mask is None
            and target_mask is None
            and known_future_mask is None
            and is_binary is None
            and is_categorical is None
            and origin is None
            and future_cutoff is None
            and isinstance(next_obs, torch.Tensor)
            and next_obs.dtype == torch.bool
            and next_obs.shape == self.obs_mask.shape
            and next_obs.device == self.channel_mask.device
        ):
            return self._construct_unchecked(
                channel_mask=next_channel,
                target_mask=next_target,
                known_future_mask=next_known,
                is_binary=next_binary,
                obs_mask=next_obs,
                origin=next_origin,
                future_cutoff=next_cutoff,
                is_categorical=next_cat,
            )

        return ChannelContract(
            channel_mask=next_channel,
            target_mask=next_target,
            known_future_mask=next_known,
            is_binary=next_binary,
            obs_mask=next_obs,
            origin=next_origin,
            future_cutoff=next_cutoff,
            is_categorical=next_cat,
        )

    def slice_batch(self, indices: torch.Tensor | slice) -> ChannelContract:
        """Select a subset of batch rows across all contract tensors."""
        assert self.is_categorical is not None
        if isinstance(indices, torch.Tensor):
            if indices.ndim != 1:
                raise ValueError(
                    f"ChannelContract.slice_batch tensor indices must be 1-D, got {tuple(indices.shape)}."
                )
            if indices.dtype not in (torch.int64, torch.bool):
                raise ValueError(
                    "ChannelContract.slice_batch tensor indices must be int64 or bool, "
                    f"got {indices.dtype}."
                )
            if indices.dtype == torch.bool and indices.shape[0] != self.channel_mask.shape[0]:
                raise ValueError(
                    "ChannelContract.slice_batch bool mask length must match batch size "
                    f"{self.channel_mask.shape[0]}, got {indices.shape[0]}."
                )
        elif not isinstance(indices, slice):
            raise TypeError(
                "ChannelContract.slice_batch expects a 1-D torch.Tensor or slice, "
                f"got {type(indices).__name__}."
            )
        return self._construct_unchecked(
            channel_mask=self.channel_mask[indices],  # [B', C]
            target_mask=self.target_mask[indices],  # [B', C]
            known_future_mask=self.known_future_mask[indices],  # [B', C]
            is_binary=self.is_binary[indices],  # [B', C]
            obs_mask=self.obs_mask[indices],  # [B', C, L]
            origin=self.origin[indices],  # [B']
            future_cutoff=self.future_cutoff[indices],  # [B', C]
            is_categorical=self.is_categorical[indices],  # [B', C]
        )

    def permute_channels(
        self, perm: torch.Tensor, *, _trusted_perm: bool = False
    ) -> ChannelContract:
        """Permute channels per batch row using ``out[b, i] = self[b, perm[b, i]]``."""
        assert self.is_categorical is not None
        if not isinstance(perm, torch.Tensor):
            raise TypeError(
                f"ChannelContract.permute_channels expects a torch.Tensor, got {type(perm).__name__}."
            )
        batch_size, channels = self.channel_mask.shape
        device = self.channel_mask.device
        if perm.ndim != 2 or perm.shape != (batch_size, channels):
            raise ValueError(
                "ChannelContract.permute_channels expects perm with shape "
                f"{(batch_size, channels)}, got {tuple(perm.shape)}."
            )
        if perm.dtype != torch.int64:
            raise ValueError(
                "ChannelContract.permute_channels expects perm with dtype torch.int64, "
                f"got {perm.dtype}."
            )
        if perm.device != device:
            raise ValueError(
                f"ChannelContract.permute_channels perm device {perm.device} does not match "
                f"contract device {device}."
            )
        if (
            batch_size > 0
            and channels > 0
            and (not _trusted_perm or _VALIDATE_INTERMEDIATE_CONTRACTS.get())
        ):
            sorted_perm, _ = torch.sort(perm, dim=1)  # [B, C]
            expected = torch.arange(channels, device=device, dtype=torch.int64)[None, :].expand(
                batch_size, channels
            )  # [B, C]
            if bool(torch.any(sorted_perm != expected).item()):
                raise ValueError(
                    "ChannelContract.permute_channels requires each row of perm to be a "
                    f"permutation of 0..{channels - 1}."
                )
        seq_len = self.obs_mask.shape[2]
        perm_3d = perm[:, :, None].expand(batch_size, channels, seq_len)  # [B, C, L]
        return self._construct_unchecked(
            channel_mask=torch.gather(self.channel_mask, dim=1, index=perm),  # [B, C]
            target_mask=torch.gather(self.target_mask, dim=1, index=perm),  # [B, C]
            known_future_mask=torch.gather(self.known_future_mask, dim=1, index=perm),  # [B, C]
            is_binary=torch.gather(self.is_binary, dim=1, index=perm),  # [B, C]
            obs_mask=torch.gather(self.obs_mask, dim=1, index=perm_3d),  # [B, C, L]
            origin=self.origin,  # [B]
            future_cutoff=torch.gather(self.future_cutoff, dim=1, index=perm),  # [B, C]
            is_categorical=torch.gather(self.is_categorical, dim=1, index=perm),  # [B, C]
        )

    def validate_for_signal(self, signal: torch.Tensor, *, name: str) -> None:
        """Ensure contract shape and device match a dense signal tensor [B, C, L]."""
        if signal.ndim != 3:
            raise ValueError(
                f"{name} requires signal with shape [B, C, L] when ChannelContract is present, "
                f"got {tuple(signal.shape)}."
            )
        if tuple(signal.shape) != tuple(self.obs_mask.shape):
            raise ValueError(
                f"{name} ChannelContract obs_mask shape {tuple(self.obs_mask.shape)} "
                f"does not match signal shape {tuple(signal.shape)}."
            )
        if signal.device != self.channel_mask.device:
            raise ValueError(
                f"{name} ChannelContract device {self.channel_mask.device} "
                f"does not match signal device {signal.device}."
            )

    @classmethod
    def default_univariate(
        cls,
        batch_size: int,
        channels: int,
        seq_len: int,
        device: torch.device | str,
    ) -> ChannelContract:
        """Build an all-observed, all-target contract with origin and cutoff at seq_len."""
        for name, value in (
            ("batch_size", batch_size),
            ("channels", channels),
            ("seq_len", seq_len),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        target_device = torch.device(device)
        return cls._construct_unchecked(
            channel_mask=torch.ones((batch_size, channels), dtype=torch.bool, device=target_device),
            target_mask=torch.ones((batch_size, channels), dtype=torch.bool, device=target_device),
            known_future_mask=torch.zeros(
                (batch_size, channels), dtype=torch.bool, device=target_device
            ),
            is_binary=torch.zeros((batch_size, channels), dtype=torch.bool, device=target_device),
            obs_mask=torch.ones(
                (batch_size, channels, seq_len), dtype=torch.bool, device=target_device
            ),
            origin=torch.full((batch_size,), seq_len, dtype=torch.int64, device=target_device),
            future_cutoff=torch.full(
                (batch_size, channels), seq_len, dtype=torch.int64, device=target_device
            ),
            is_categorical=torch.zeros(
                (batch_size, channels), dtype=torch.bool, device=target_device
            ),
        )


@dataclass(frozen=True)
class ModelInput:
    """Strict allowlisted model-facing view of an Observation.

    Only ``x``, ``contract``, ``event_mask``, ``available_mask``,
    ``has_origin_fitted_transform``, and ``alignment_token`` cross this boundary
    so hidden labels (``y``) and process/causal provenance (``meta``) cannot
    leak into model inputs. When ``mask_unavailable=True`` (the default),
    ``observation.contract`` is unconditionally required — any contractless
    observation (including empty-metadata v1 tensors or contractless
    ``EventStreamView`` outputs) raises ``ValueError`` unless the caller opts
    out explicitly via ``mask_unavailable=False``. Unavailable positions (padded
    channels, ``~obs_mask``, non-finite float values, post-``origin``
    targets/past-only covariates, and post-``future_cutoff`` known-future
    covariates) are filled with ``0.0`` or ``NaN`` (``unavailable_fill``) in
    ``x``; when ``mask_unavailable=True``, ``contract.obs_mask`` is sanitized to
    ``available_mask`` while ``Observation.x`` and ``Observation.contract``
    remain untouched for supervision.
    """

    x: torch.Tensor  # [B, C, L] or packed event tensor [B, E, 2+P]
    contract: ChannelContract | None
    event_mask: torch.Tensor | None = None  # bool[B, E] for EventStreamView
    available_mask: torch.Tensor | None = None  # bool[B, C, L] for dense contracts
    has_origin_fitted_transform: bool = False
    alignment_token: str | None = None  # opaque random UUID linking raw Observation for supervision checks

    @classmethod
    def from_observation(
        cls,
        observation: Observation,
        *,
        mask_unavailable: bool = True,
        unavailable_fill: Literal["zero", "nan"] = "zero",
        require_streaming: bool = False,
    ) -> ModelInput:
        """Construct a sanitized ModelInput from an Observation without exposing y or meta."""
        if not isinstance(observation, Observation):
            raise TypeError(
                f"ModelInput.from_observation expects Observation, got {type(observation).__name__}."
            )
        if not isinstance(observation.x, torch.Tensor):
            raise TypeError(
                "ModelInput.from_observation requires observation.x to be a torch.Tensor, "
                f"got {type(observation.x).__name__}."
            )
        if not isinstance(mask_unavailable, bool):
            raise TypeError(
                f"mask_unavailable must be a bool, got {type(mask_unavailable).__name__}."
            )
        if not isinstance(require_streaming, bool):
            raise TypeError(
                f"require_streaming must be a bool, got {type(require_streaming).__name__}."
            )
        if unavailable_fill not in ("zero", "nan"):
            raise ValueError(
                f"unavailable_fill must be 'zero' or 'nan', got {unavailable_fill!r}."
            )
        if unavailable_fill == "nan" and not observation.x.is_floating_point():
            raise ValueError(
                "ModelInput.from_observation(unavailable_fill='nan') requires floating-point "
                f"observation.x, got {observation.x.dtype}."
            )

        raw_contract = observation.contract
        if raw_contract is not None:
            if type(raw_contract) is not ChannelContract:
                raise TypeError(
                    "ModelInput.from_observation requires an exact ChannelContract instance "
                    f"(subclasses are rejected to preserve the allowlist), got {type(raw_contract).__name__}."
                )
            raw_contract.validate_for_signal(
                observation.x,
                name="ModelInput.from_observation",
            )
            raw_contract.validate_invariants()

        event_mask: torch.Tensor | None = None
        meta = observation.meta if isinstance(observation.meta, dict) else {}
        contract_dropped = meta.get("contract_dropped") is True
        contract_omitted = False
        proc_meta = meta.get("process")
        if isinstance(proc_meta, dict):
            if proc_meta.get("contract_omitted") is True or "long_range_precedent" in proc_meta:
                contract_omitted = True
            pm_dict = proc_meta.get("packed_mixtures")
            if not contract_omitted and isinstance(pm_dict, dict):
                for pm_entry in pm_dict.values():
                    fm = pm_entry.get("family_meta") if isinstance(pm_entry, dict) else None
                    if isinstance(fm, dict) and any(
                        isinstance(fp, dict)
                        and (fp.get("contract_omitted") is True or "long_range_precedent" in fp)
                        for fp in fm.values()
                    ):
                        contract_omitted = True
                        break
        has_origin_fitted_transform = meta.get("firewall_has_origin_fitted_transform") is True
        views = meta.get("views")
        view_entries: list[dict[str, Any]] = []
        if isinstance(views, list):
            view_entries = [entry for entry in views if isinstance(entry, dict)]
        elif meta.get("view") is not None:
            view_entries = [meta]

        for entry in view_entries:
            if entry.get("contract_dropped") is True:
                contract_dropped = True
            if (
                entry.get("firewall_has_origin_fitted_transform") is True
                or entry.get("view") in ("NormalizeView", "ComplexPowerNormalizeView")
                or (entry.get("view") == "ECGLeadsView" and entry.get("causal_only") is False)
                or (
                    entry.get("view") == "TargetEncodeCategoricalView"
                    and entry.get("mode") == "history_only"
                )
            ):
                has_origin_fitted_transform = True
            if entry.get("view") == "EventStreamView":
                candidate_mask = entry.get("mask")
                if not isinstance(candidate_mask, torch.Tensor) or candidate_mask.dtype != torch.bool:
                    raise ValueError(
                        "EventStreamView observation metadata must provide bool Tensor 'mask'."
                    )
                if observation.x.ndim != 3:
                    raise ValueError(
                        "EventStreamView observation x must have shape [B, E, 2+P], "
                        f"got {tuple(observation.x.shape)}."
                    )
                if candidate_mask.ndim != 2 or candidate_mask.shape != observation.x.shape[:2]:
                    raise ValueError(
                        "EventStreamView mask shape must match x[:2]. "
                        f"Got {tuple(candidate_mask.shape)} vs {tuple(observation.x.shape[:2])}."
                    )
                if candidate_mask.device != observation.x.device:
                    raise ValueError(
                        f"EventStreamView mask device {candidate_mask.device} does not match "
                        f"x device {observation.x.device}."
                    )
                event_mask = candidate_mask

        if require_streaming:
            if not mask_unavailable:
                raise ValueError(
                    "ModelInput.from_observation(require_streaming=True) requires "
                    "mask_unavailable=True so future targets cannot remain exposed in x."
                )
            if has_origin_fitted_transform:
                raise ValueError(
                    "ModelInput.from_observation(require_streaming=True) rejects observations "
                    "with origin-fitted or non-causal upstream transforms "
                    "(e.g. TargetEncodeCategoricalView(mode='history_only'), NormalizeView, "
                    "LeadingHistoryPadView(require_observed=True), or ECGLeadsView(causal_only=False))."
                )
            if raw_contract is None:
                if contract_dropped:
                    raise ValueError(
                        "ModelInput.from_observation(require_streaming=True) requires a "
                        "ChannelContract; an upstream view dropped ChannelContract."
                    )
                if contract_omitted:
                    raise ValueError(
                        "ModelInput.from_observation(require_streaming=True) requires a "
                        "ChannelContract; an upstream process omitted ChannelContract."
                    )
                raise ValueError(
                    "ModelInput.from_observation(require_streaming=True) requires a ChannelContract."
                )
            if bool((raw_contract.channel_mask & raw_contract.known_future_mask).any().item()):
                raise ValueError(
                    "ModelInput.from_observation(require_streaming=True) rejects active "
                    "known_future_mask channels."
                )

        if mask_unavailable and raw_contract is None:
            if contract_dropped:
                raise ValueError(
                    "Cannot construct masked ModelInput: an upstream view dropped ChannelContract, "
                    "so temporal availability/origin metadata was lost. Pass mask_unavailable=False "
                    "explicitly if unmasked output is intended."
                )
            if contract_omitted:
                raise ValueError(
                    "Cannot construct masked ModelInput: an upstream process omitted "
                    "ChannelContract, so temporal availability/origin metadata is unavailable. "
                    "Pass mask_unavailable=False explicitly if unmasked output is intended."
                )
            raise ValueError(
                "ModelInput.from_observation(..., mask_unavailable=True) requires an explicit "
                "ChannelContract so temporal availability and origin cutoffs can be enforced. "
                "Pass mask_unavailable=False explicitly for contractless v1 observations."
            )

        model_x = observation.x
        model_contract = raw_contract
        available_mask: torch.Tensor | None = None
        fill_value = float("nan") if unavailable_fill == "nan" else 0.0

        if raw_contract is not None:
            seq_len = model_x.shape[2]
            time_idx = torch.arange(seq_len, device=model_x.device)[None, None, :]  # [1, 1, L]
            origin_cutoff = torch.minimum(
                raw_contract.origin[:, None],
                raw_contract.future_cutoff,
            )  # [B, C]
            effective_cutoff = torch.where(
                raw_contract.known_future_mask,
                raw_contract.future_cutoff,
                origin_cutoff,
            )  # [B, C]
            available = (
                raw_contract.channel_mask[:, :, None]
                & raw_contract.obs_mask
                & (time_idx < effective_cutoff[:, :, None])
            )  # [B, C, L]
            if model_x.is_floating_point():
                available = available & torch.isfinite(model_x)
            available_mask = available
            if mask_unavailable:
                fill_tensor = (
                    torch.full_like(model_x, fill_value)
                    if unavailable_fill == "nan"
                    else torch.zeros_like(model_x)
                )
                model_x = torch.where(available, model_x, fill_tensor)  # [B, C, L]
                model_contract = raw_contract.replace(obs_mask=available)

        return cls(
            x=model_x,
            contract=model_contract,
            event_mask=event_mask,
            available_mask=available_mask,
            has_origin_fitted_transform=has_origin_fitted_transform,
            alignment_token=observation.alignment_token,
        )


@dataclass(frozen=True)
class LatentState:
    """Latent process state produced by a Process module."""

    centers: torch.Tensor  # [B, N]
    latent: torch.Tensor | None  # [B, K, L]
    events: EventBatch | None
    y: dict[str, torch.Tensor]  # label tensors, e.g. {"shape": [B]}
    meta: dict[str, Any]
    contract: ChannelContract | None = None


_BATCH_SCALAR_SAMPLE_KEYS: frozenset[str] = frozenset(
    {
        "block_length",
        "outage_length",
        "num_levels",
        "staircase_stride",
        "freeze_length",
        "gap_length",
    }
)
_STATIC_VIEW_TENSOR_KEYS: frozenset[str] = frozenset({"A0"})
UPSTREAM_TARGET_COUPLING_KEYS: tuple[str, ...] = (
    "causal_dag",
    "functional_coupling",
    "linear_coupling",
    "regime_coupling",
    "cointegration",
    "cointegration_root",
    "kernel_coupling",
    "fluid_queue_coupled",
)

_BATCH_LEADING_PROCESS_DICT_KEYS: frozenset[str] = frozenset(
    {
        "calendar_timeline",
        "covariate_roles",
        "covariate_effects",
        "covariate_forecast",
        "covariate_drivers",
        "_covariate_link_state_by_key",
        "_covariate_driver_meta_by_key",
        "_covariate_roles_by_key",
        "_calendar_exempt_cov_mask_by_key",
        "_effects_forecast_meta_by_key",
        "_forecast_noised_mask_by_key",
        "_forecast_exact_evicted_rows_by_key",
        "_fq_kf_authority_by_contract",
        "enabled",
        "tier1_params",
        "variable_channel_count",
        "causal_dag",
        "cointegration",
        "cointegration_root",
        "functional_coupling",
        "linear_coupling",
        "regime_coupling",
        "kernel_coupling",
        "per_channel_root_mixture",
        "root_dirichlet_mixup",
        "fluid_queue",
        "fluid_queue_coupled",
        "intermittent_demand",
        "forecast_pfn",
        "long_range_precedent",
        "post_coupling_roles",
    }
)


def _clone_tensors_only(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {key: _clone_tensors_only(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_tensors_only(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_tensors_only(item) for item in value)
    return value


def _slice_tensor_if_batch_leading(
    tensor: torch.Tensor,
    idx_for_device: Any,
    batch_size: int,
    *,
    clone_tensors: bool,
) -> torch.Tensor:
    if tensor.ndim >= 1 and tensor.shape[0] == batch_size:
        index_obj = idx_for_device(tensor.device)
        sliced = tensor[index_obj]
        return sliced.clone() if clone_tensors else sliced
    return tensor.clone() if clone_tensors else tensor


def _slice_nested_batch_tensors(
    value: Any,
    idx_for_device: Any,
    batch_size: int,
    *,
    skip_keys: frozenset[str] = frozenset(),
    clone_tensors: bool = False,
) -> Any:
    if isinstance(value, torch.Tensor):
        return _slice_tensor_if_batch_leading(
            value, idx_for_device, batch_size, clone_tensors=clone_tensors
        )
    if isinstance(value, dict):
        return {
            key: (
                (_clone_tensors_only(item) if clone_tensors else item)
                if key in skip_keys
                else _slice_nested_batch_tensors(
                    item,
                    idx_for_device,
                    batch_size,
                    skip_keys=skip_keys,
                    clone_tensors=clone_tensors,
                )
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _slice_nested_batch_tensors(
                item,
                idx_for_device,
                batch_size,
                skip_keys=skip_keys,
                clone_tensors=clone_tensors,
            )
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _slice_nested_batch_tensors(
                item,
                idx_for_device,
                batch_size,
                skip_keys=skip_keys,
                clone_tensors=clone_tensors,
            )
            for item in value
        )
    return value


def _collect_empty_shard_maps(
    fam_payload: dict[str, Any],
    shard_row_maps: dict[str, tuple[torch.Tensor, int]],
) -> None:
    """Record empty row selections for every shard nested under an unreferenced family."""
    empty = torch.empty(0, dtype=torch.int64)
    raw_pm = fam_payload.get("packed_mixtures")
    if isinstance(raw_pm, dict):
        for pm_entry in raw_pm.values():
            if not isinstance(pm_entry, dict):
                continue
            raw_fm = pm_entry.get("family_meta")
            if isinstance(raw_fm, dict):
                for sub_payload in raw_fm.values():
                    if isinstance(sub_payload, dict):
                        _collect_empty_shard_maps(sub_payload, shard_row_maps)
    raw_sp = fam_payload.get("shard_provenance")
    if isinstance(raw_sp, dict):
        for sp_node, sp_entry in raw_sp.items():
            if sp_node in shard_row_maps:
                continue
            if isinstance(sp_entry, dict):
                rids = sp_entry.get("row_ids")
                if isinstance(rids, torch.Tensor) and rids.ndim == 1:
                    shard_row_maps[sp_node] = (empty, int(rids.shape[0]))


def _slice_shard_provenance_dict(
    prov_map: dict[str, Any],
    selected_rows_cpu: torch.Tensor,
    parent_batch_size: int,
    *,
    family_row_maps: dict[str, tuple[torch.Tensor, int]] | None = None,
    clone_tensors: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Slice ``shard_provenance`` entries and recompute Blake2b ``plan_digest``."""
    from ..datasets.hybrid import compute_plan_digest

    sliced_map: dict[str, Any] = {}
    pool_scoped: dict[str, Any] = {}
    for node_path, entry in prov_map.items():
        if not isinstance(entry, dict):
            sliced_map[node_path] = _clone_tensors_only(entry) if clone_tensors else entry
            continue
        row_ids = entry.get("row_ids")
        if isinstance(row_ids, torch.Tensor) and row_ids.ndim == 1:
            # Explicit recursive family mapping always takes precedence over length matching.
            if family_row_maps is not None and node_path in family_row_maps:
                fam_local_keep, expected_orig_len = family_row_maps[node_path]
                if row_ids.shape[0] != expected_orig_len:
                    pool_scoped[node_path] = _clone_tensors_only(entry) if clone_tensors else entry
                    continue
                if fam_local_keep.numel() == 0:
                    continue
                local_idx = fam_local_keep
            elif row_ids.shape[0] == parent_batch_size:
                if selected_rows_cpu.numel() == 0:
                    continue
                local_idx = selected_rows_cpu
            else:
                pool_scoped[node_path] = _clone_tensors_only(entry) if clone_tensors else entry
                continue
        else:
            sliced_map[node_path] = _clone_tensors_only(entry) if clone_tensors else dict(entry)
            continue

        orig_len = int(row_ids.shape[0])
        updated: dict[str, Any] = {}
        for key, val in entry.items():
            if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] == orig_len:
                idx = local_idx if val.device.type == "cpu" else local_idx.to(device=val.device)
                sliced = val[idx]
                updated[key] = sliced.clone() if clone_tensors else sliced
            else:
                updated[key] = _clone_tensors_only(val) if clone_tensors else val
        new_rows = updated.get("row_ids")
        new_offs = updated.get("crop_offsets")
        manifest_sha = updated.get("manifest_sha256")
        if (
            isinstance(new_rows, torch.Tensor)
            and isinstance(new_offs, torch.Tensor)
            and isinstance(manifest_sha, str)
        ):
            updated["parent_plan_digest"] = entry.get("parent_plan_digest") or entry.get(
                "plan_digest"
            )
            updated["plan_digest"] = compute_plan_digest(
                manifest_sha256=manifest_sha,
                node_path=node_path,
                row_ids=new_rows.detach().cpu(),
                crop_offsets=new_offs.detach().cpu(),
            )
        sliced_map[node_path] = updated
    return sliced_map, pool_scoped


def _rebase_packed_mixtures(
    packed_map: dict[str, Any],
    selected_rows_cpu: torch.Tensor,
    *,
    clone_tensors: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, tuple[torch.Tensor, int]]]:
    """Filter and rebase ``packed_mixtures`` ``row_indices`` into ``[0, B_slice)``."""
    selected_list = selected_rows_cpu.tolist()
    sliced_packed: dict[str, Any] = {}
    pool_summaries: dict[str, Any] = {}
    shard_row_maps: dict[str, tuple[torch.Tensor, int]] = {}

    for mix_key, entry in packed_map.items():
        if not isinstance(entry, dict):
            sliced_packed[mix_key] = _clone_tensors_only(entry) if clone_tensors else entry
            continue
        raw_fam_meta = entry.get("family_meta")
        orig_counts = entry.get("family_counts")
        orig_seeds = entry.get("family_seeds")
        family_names = list(entry.get("family_names", []))
        if not isinstance(raw_fam_meta, dict):
            pool_summaries[mix_key] = (
                _clone_tensors_only(entry) if clone_tensors else dict(entry)
            )
            continue

        new_fam_meta: dict[str, Any] = {}
        new_counts: dict[str, int] = {name: 0 for name in family_names}
        new_seeds: dict[str, Any] = {}
        for fam_name, fam_payload in raw_fam_meta.items():
            if not isinstance(fam_payload, dict) or not isinstance(
                fam_payload.get("row_indices"), torch.Tensor
            ):
                continue
            orig_ridx: torch.Tensor = fam_payload["row_indices"]
            orig_b_k = int(orig_ridx.shape[0])
            cached_cpu = fam_payload.get("_row_indices_cpu")
            if (
                isinstance(cached_cpu, torch.Tensor)
                and cached_cpu.device.type == "cpu"
                and cached_cpu.shape == (orig_b_k,)
            ):
                orig_ridx_list = cached_cpu.tolist()
            else:
                orig_ridx_list = orig_ridx.detach().cpu().tolist()
            orig_to_local = {int(orig_row): pos for pos, orig_row in enumerate(orig_ridx_list)}
            new_row_positions: list[int] = []
            local_keep_list: list[int] = []
            for out_pos, src_row in enumerate(selected_list):
                local_pos = orig_to_local.get(int(src_row))
                if local_pos is not None:
                    new_row_positions.append(out_pos)
                    local_keep_list.append(local_pos)
            new_counts[fam_name] = len(new_row_positions)
            if not new_row_positions:
                _collect_empty_shard_maps(fam_payload, shard_row_maps)
                continue
            local_keep_cpu = torch.tensor(local_keep_list, dtype=torch.int64)
            rebased_cpu = torch.tensor(new_row_positions, dtype=torch.int64)
            rebased_ridx = (
                rebased_cpu
                if orig_ridx.device.type == "cpu"
                else rebased_cpu.to(device=orig_ridx.device)
            )
            if isinstance(orig_seeds, dict) and fam_name in orig_seeds:
                new_seeds[fam_name] = orig_seeds[fam_name]

            fam_dev_cache: dict[torch.device, torch.Tensor] = {}

            def _fam_idx(
                dev: torch.device,
                _lk: torch.Tensor = local_keep_cpu,
                _cache: dict[torch.device, torch.Tensor] = fam_dev_cache,
            ) -> torch.Tensor:
                cached = _cache.get(dev)
                if cached is None:
                    cached = _lk if dev.type == "cpu" else _lk.to(device=dev)
                    _cache[dev] = cached
                return cached

            rebased_payload: dict[str, Any] = {
                "row_indices": rebased_ridx,
                "_row_indices_cpu": rebased_cpu,
            }
            nested_pool: dict[str, Any] = {}
            sub_srm: dict[str, tuple[torch.Tensor, int]] = {}
            # Process nested packed_mixtures BEFORE shard_provenance so innermost leaf maps win.
            raw_sub_pm = fam_payload.get("packed_mixtures")
            if isinstance(raw_sub_pm, dict):
                sub_pm, sub_pool, sub_srm = _rebase_packed_mixtures(
                    raw_sub_pm, local_keep_cpu, clone_tensors=clone_tensors
                )
                rebased_payload["packed_mixtures"] = sub_pm
                if sub_pool:
                    nested_pool["packed_mixtures"] = sub_pool
                shard_row_maps.update(sub_srm)

            raw_sub_sp = fam_payload.get("shard_provenance")
            if isinstance(raw_sub_sp, dict):
                sub_sp, sub_sp_pool = _slice_shard_provenance_dict(
                    raw_sub_sp,
                    local_keep_cpu,
                    orig_b_k,
                    family_row_maps=sub_srm,
                    clone_tensors=clone_tensors,
                )
                rebased_payload["shard_provenance"] = sub_sp
                if sub_sp_pool:
                    nested_pool["shard_provenance"] = sub_sp_pool
                for sp_node, sp_entry in raw_sub_sp.items():
                    if sp_node in sub_srm:
                        continue
                    if isinstance(sp_entry, dict):
                        sp_rids = sp_entry.get("row_ids")
                        if (
                            isinstance(sp_rids, torch.Tensor)
                            and sp_rids.ndim == 1
                            and int(sp_rids.shape[0]) == orig_b_k
                        ):
                            shard_row_maps[sp_node] = (local_keep_cpu, orig_b_k)

            for p_key, p_val in fam_payload.items():
                if p_key in (
                    "row_indices",
                    "_row_indices_cpu",
                    "packed_mixtures",
                    "shard_provenance",
                ):
                    continue
                sliced_p = _slice_nested_batch_tensors(
                    p_val, _fam_idx, orig_b_k, clone_tensors=clone_tensors
                )
                if p_key == "covariate_roles" and isinstance(sliced_p, dict) and "uncoupled_calendar_channels" in sliced_p:
                    nested_pool.setdefault("covariate_roles", {})["uncoupled_calendar_channels"] = sliced_p.pop(
                        "uncoupled_calendar_channels"
                    )
                rebased_payload[p_key] = sliced_p
            if nested_pool:
                rebased_payload["pool"] = nested_pool
            new_fam_meta[fam_name] = rebased_payload

        active_orig_count = (
            sum(1 for cnt in orig_counts.values() if isinstance(cnt, int) and cnt > 0)
            if isinstance(orig_counts, dict)
            else 0
        )
        new_entry: dict[str, Any] = {"family_names": family_names}
        if isinstance(orig_counts, dict) and len(raw_fam_meta) >= active_orig_count:
            new_entry["family_counts"] = new_counts
            new_entry["family_seeds"] = new_seeds
        else:
            pool_summaries[mix_key] = {
                "family_names": family_names,
                "family_counts": dict(orig_counts) if isinstance(orig_counts, dict) else {},
                "family_seeds": dict(orig_seeds) if isinstance(orig_seeds, dict) else {},
            }
        if new_fam_meta:
            new_entry["family_meta"] = new_fam_meta
        sliced_packed[mix_key] = new_entry

    return sliced_packed, pool_summaries, shard_row_maps


def _slice_process_meta(
    process_meta: dict[str, Any],
    idx_for_device: Any,
    selected_rows_cpu: torch.Tensor,
    batch_size: int,
    *,
    clone_tensors: bool = False,
) -> dict[str, Any]:
    """Build a fresh process metadata dict sliced cleanly to ``selected_rows_cpu``."""
    pool_scoped: dict[str, Any] = {}
    shard_row_maps: dict[str, tuple[torch.Tensor, int]] = {}
    out: dict[str, Any] = {}
    packed_res: dict[str, Any] | None = None
    sliced_sp: dict[str, Any] | None = None

    raw_packed = process_meta.get("packed_mixtures")
    if isinstance(raw_packed, dict):
        packed_res, pool_pm, shard_row_maps = _rebase_packed_mixtures(
            raw_packed, selected_rows_cpu, clone_tensors=clone_tensors
        )
        if pool_pm:
            pool_scoped["packed_mixtures"] = pool_pm

    for key, val in process_meta.items():
        if key == "packed_mixtures" and packed_res is not None:
            out[key] = packed_res
        elif key == "shard_provenance" and isinstance(val, dict):
            sliced_sp, pool_sp = _slice_shard_provenance_dict(
                val,
                selected_rows_cpu,
                batch_size,
                family_row_maps=shard_row_maps,
                clone_tensors=clone_tensors,
            )
            out[key] = sliced_sp
            if pool_sp:
                pool_scoped["shard_provenance"] = pool_sp
        elif key in ("family_counts", "family_seeds") and isinstance(val, dict):
            # Move full-pool top-level summaries under meta['pool'] unless unambiguously refreshed.
            pool_scoped[key] = _clone_tensors_only(val) if clone_tensors else dict(val)
        elif key == "samples" and isinstance(val, dict):
            out[key] = _slice_nested_batch_tensors(
                val,
                idx_for_device,
                batch_size,
                skip_keys=_BATCH_SCALAR_SAMPLE_KEYS,
                clone_tensors=clone_tensors,
            )
        elif key == "covariate_roles" and isinstance(val, dict):
            sliced_roles = _slice_nested_batch_tensors(
                val, idx_for_device, batch_size, clone_tensors=clone_tensors
            )
            if "uncoupled_calendar_channels" in sliced_roles:
                stale_summary = sliced_roles.pop("uncoupled_calendar_channels")
                pool_scoped.setdefault("covariate_roles", {})[
                    "uncoupled_calendar_channels"
                ] = stale_summary
            out[key] = sliced_roles
        elif key in _BATCH_LEADING_PROCESS_DICT_KEYS and isinstance(val, dict):
            if key == "_covariate_roles_by_key":
                sliced_by_key: dict[str, Any] = {}
                for rk, rv in val.items():
                    if isinstance(rv, dict):
                        sliced_rv = _slice_nested_batch_tensors(
                            rv, idx_for_device, batch_size, clone_tensors=clone_tensors
                        )
                        if "uncoupled_calendar_channels" in sliced_rv:
                            stale_summary = sliced_rv.pop("uncoupled_calendar_channels")
                            pool_scoped.setdefault("_covariate_roles_by_key", {}).setdefault(
                                rk, {}
                            )["uncoupled_calendar_channels"] = stale_summary
                        sliced_by_key[rk] = sliced_rv
                    else:
                        sliced_by_key[rk] = _clone_tensors_only(rv) if clone_tensors else rv
                out[key] = sliced_by_key
            else:
                out[key] = _slice_nested_batch_tensors(
                    val, idx_for_device, batch_size, clone_tensors=clone_tensors
                )
        else:
            out[key] = _clone_tensors_only(val) if clone_tensors else val

    # Keep direct offline sample provenance digests aligned with sliced shard_provenance.
    if sliced_sp and isinstance(out.get("samples"), dict):
        for node_path, sp_entry in sliced_sp.items():
            sample_entry = out["samples"].get(node_path)
            if (
                isinstance(sp_entry, dict)
                and isinstance(sample_entry, dict)
                and isinstance(sp_entry.get("plan_digest"), str)
            ):
                sample_entry["plan_digest"] = sp_entry["plan_digest"]
                if sp_entry.get("parent_plan_digest") is not None:
                    sample_entry["parent_plan_digest"] = sp_entry["parent_plan_digest"]

    # Refresh top-level family_counts/family_seeds strictly from the owning (last) mixture.
    if packed_res is not None:
        pm_keys = out.get("packed_mixture_keys")
        owner_key = pm_keys[-1] if isinstance(pm_keys, list) and pm_keys else None
        owner_entry = packed_res.get(owner_key) if owner_key is not None else None
        if (
            isinstance(owner_entry, dict)
            and owner_entry.get("family_names") == out.get("family_names")
        ):
            if "family_counts" in owner_entry:
                out["family_counts"] = owner_entry["family_counts"]
                pool_scoped.pop("family_counts", None)
            if "family_seeds" in owner_entry:
                out["family_seeds"] = owner_entry["family_seeds"]
                pool_scoped.pop("family_seeds", None)
        elif not isinstance(pm_keys, list):
            for entry in packed_res.values():
                if isinstance(entry, dict) and entry.get("family_names") == out.get("family_names"):
                    if "family_counts" in entry:
                        out["family_counts"] = entry["family_counts"]
                        pool_scoped.pop("family_counts", None)
                    if "family_seeds" in entry:
                        out["family_seeds"] = entry["family_seeds"]
                        pool_scoped.pop("family_seeds", None)
                    break

    if pool_scoped:
        existing_pool = out.get("pool")
        out["pool"] = (
            {**existing_pool, **pool_scoped}
            if isinstance(existing_pool, dict)
            else pool_scoped
        )
    return out


def _slice_view_entry(
    entry: dict[str, Any],
    idx_for_device: Any,
    selected_rows_cpu: torch.Tensor,
    batch_size: int,
    *,
    signal_shape: tuple[int, ...] | None = None,
    clone_tensors: bool = False,
) -> dict[str, Any]:
    view_name = entry.get("view")
    out: dict[str, Any] = {}
    for key, val in entry.items():
        if key == "process" and isinstance(val, dict):
            out[key] = _slice_process_meta(
                val, idx_for_device, selected_rows_cpu, batch_size, clone_tensors=clone_tensors
            )
        elif key == "mask" and view_name == "EventStreamView":
            if not isinstance(val, torch.Tensor) or val.ndim < 1 or val.shape[0] != batch_size:
                raise ValueError(
                    f"EventStreamView meta['mask'] must have leading batch dim {batch_size}, "
                    f"got {getattr(val, 'shape', None)}."
                )
            out[key] = _slice_tensor_if_batch_leading(
                val, idx_for_device, batch_size, clone_tensors=clone_tensors
            )
        elif key in ("perm", "inv_perm") and view_name == "VariatePermutationView":
            if not isinstance(val, torch.Tensor) or val.ndim < 1 or val.shape[0] != batch_size:
                raise ValueError(
                    f"VariatePermutationView meta['{key}'] must have leading batch dim {batch_size}, "
                    f"got {getattr(val, 'shape', None)}."
                )
            out[key] = _slice_tensor_if_batch_leading(
                val, idx_for_device, batch_size, clone_tensors=clone_tensors
            )
        elif key == "samples" and isinstance(val, dict):
            out[key] = _slice_nested_batch_tensors(
                val,
                idx_for_device,
                batch_size,
                skip_keys=_BATCH_SCALAR_SAMPLE_KEYS,
                clone_tensors=clone_tensors,
            )
        elif key in ("slice_parent_batch_size", "slice_row_indices", "slice_parent_probs"):
            out[key] = _clone_tensors_only(val) if clone_tensors else val
        elif isinstance(val, torch.Tensor):
            if key in (_BATCH_SCALAR_SAMPLE_KEYS | _STATIC_VIEW_TENSOR_KEYS):
                out[key] = val.clone() if clone_tensors else val
            else:
                out[key] = _slice_tensor_if_batch_leading(
                    val, idx_for_device, batch_size, clone_tensors=clone_tensors
                )
        else:
            out[key] = _clone_tensors_only(val) if clone_tensors else val

    # Preserve parent batch coordinates (never post-view C/L) so MissingnessView replays after downsampling.
    if view_name == "MissingnessView":
        prev_parent_b = entry.get("slice_parent_batch_size")
        prev_rows = entry.get("slice_row_indices")
        prev_probs = entry.get("slice_parent_probs")
        if (
            isinstance(prev_parent_b, int)
            and isinstance(prev_rows, torch.Tensor)
            and prev_rows.ndim == 1
        ):
            out["slice_parent_batch_size"] = prev_parent_b
            out["slice_row_indices"] = prev_rows[selected_rows_cpu].detach().clone()
            if isinstance(prev_probs, dict):
                out["slice_parent_probs"] = _clone_tensors_only(prev_probs)
        else:
            out["slice_parent_batch_size"] = int(batch_size)
            out["slice_row_indices"] = selected_rows_cpu.detach().clone()
            out["slice_parent_probs"] = {
                prob_key: (
                    entry[prob_key].detach().clone()
                    if isinstance(entry[prob_key], torch.Tensor)
                    else entry[prob_key]
                )
                for prob_key in ("dropout_prob", "gap_prob", "hold_prob")
                if prob_key in entry
            }
    # Keep TargetEncodeCategoricalView pooled counts aligned with sliced rows.
    if view_name == "TargetEncodeCategoricalView":
        sliced_samples = out.get("samples")
        if isinstance(sliced_samples, dict) and isinstance(
            sliced_samples.get("encoded_channel_counts"), torch.Tensor
        ):
            out["num_encoded_channels"] = int(
                sliced_samples["encoded_channel_counts"].sum().item()
            )
    return out


def _slice_observation_meta(
    meta: dict[str, Any],
    idx_for_device: Any,
    selected_rows_cpu: torch.Tensor,
    batch_size: int,
    *,
    signal_shape: tuple[int, ...] | None = None,
    clone_tensors: bool = False,
) -> dict[str, Any]:
    # Dispatch wrapper-less process dicts directly so keys like 'samples' are never double-sliced.
    if (
        "process" not in meta
        and "view" not in meta
        and (
            "packed_mixtures" in meta
            or "shard_provenance" in meta
            or any(key in meta for key in _BATCH_LEADING_PROCESS_DICT_KEYS)
        )
    ):
        out = _slice_process_meta(
            meta, idx_for_device, selected_rows_cpu, batch_size, clone_tensors=clone_tensors
        )
    else:
        out = _slice_view_entry(
            meta,
            idx_for_device,
            selected_rows_cpu,
            batch_size,
            signal_shape=signal_shape,
            clone_tensors=clone_tensors,
        )
    if "views" in meta and isinstance(meta["views"], list):
        out["views"] = [
            (
                _slice_view_entry(
                    item,
                    idx_for_device,
                    selected_rows_cpu,
                    batch_size,
                    signal_shape=signal_shape,
                    clone_tensors=clone_tensors,
                )
                if isinstance(item, dict)
                else item
            )
            for item in meta["views"]
        ]
    return out


@dataclass(frozen=True)
class Observation:
    """Observed signal produced by a View module."""

    x: torch.Tensor  # [B, C, L]
    y: dict[str, torch.Tensor]  # label tensors, e.g. {"shape": [B]}
    meta: dict[str, Any]
    contract: ChannelContract | None = None
    alignment_token: str = field(
        default_factory=lambda: uuid.uuid4().hex,
        init=False,
        repr=False,
        compare=False,
    )

    def with_updates(
        self,
        *,
        x: torch.Tensor | None = None,
        y: dict[str, torch.Tensor] | None = None,
        meta: dict[str, Any] | None = None,
        contract: ChannelContract | None = _UNSET,
        preserve_alignment: bool = False,
    ) -> Observation:
        """Return a new Observation preserving unspecified fields (including contract).

        Pass ``preserve_alignment=True`` strictly for order-preserving views that do
        not slice, permute, mix, or resample rows, channels, or timestamps; otherwise
        a fresh random UUID ``alignment_token`` is minted.
        """
        resolved_contract = self.contract if contract is _UNSET else contract
        out = Observation(
            x=self.x if x is None else x,
            y=self.y if y is None else y,
            meta=self.meta if meta is None else meta,
            contract=resolved_contract,
        )
        if preserve_alignment:
            object.__setattr__(out, "alignment_token", self.alignment_token)
        return out

    def slice_batch(
        self,
        indices: slice | torch.Tensor,
        *,
        clone_tensors: bool = False,
    ) -> Observation:
        """Return a batch-sliced Observation keeping contract, labels, and metadata aligned."""
        if not isinstance(self.x, torch.Tensor) or self.x.ndim < 1:
            raise ValueError(
                "Observation.slice_batch requires x to be a torch.Tensor with ndim >= 1."
            )
        batch_size = int(self.x.shape[0])
        if isinstance(indices, slice):
            start, stop, step = indices.indices(batch_size)
            selected_rows_cpu = torch.arange(start, stop, step, dtype=torch.int64)
            idx_obj: slice | torch.Tensor = indices

            def _idx_for_device(_dev: torch.device) -> slice | torch.Tensor:
                return indices

        elif isinstance(indices, torch.Tensor):
            if indices.ndim != 1:
                raise ValueError(
                    f"Observation.slice_batch tensor indices must be 1-D, got {tuple(indices.shape)}."
                )
            if indices.dtype == torch.bool:
                if indices.shape[0] != batch_size:
                    raise ValueError(
                        "Observation.slice_batch bool mask length must match batch size "
                        f"{batch_size}, got {indices.shape[0]}."
                    )
                idx_cpu = indices.detach().to(device="cpu")
                selected_rows_cpu = torch.nonzero(idx_cpu, as_tuple=False).flatten()
            elif indices.dtype == torch.int64:
                idx_cpu = indices.detach().to(device="cpu")
                if idx_cpu.numel() > 0 and bool(
                    ((idx_cpu < 0) | (idx_cpu >= batch_size)).any().item()
                ):
                    raise IndexError(
                        f"Observation.slice_batch indices out of bounds for batch_size={batch_size}."
                    )
                selected_rows_cpu = idx_cpu
            else:
                raise ValueError(
                    "Observation.slice_batch tensor indices must be int64 or bool, "
                    f"got {indices.dtype}."
                )
            dev_cache: dict[torch.device, torch.Tensor] = {}

            def _idx_for_device(dev: torch.device) -> slice | torch.Tensor:
                cached = dev_cache.get(dev)
                if cached is None:
                    cached = idx_cpu if dev.type == "cpu" else idx_cpu.to(device=dev)
                    dev_cache[dev] = cached
                return cached

            idx_obj = _idx_for_device(self.x.device)
        else:
            raise TypeError(
                "Observation.slice_batch expects a slice or 1-D torch.Tensor, "
                f"got {type(indices).__name__}."
            )

        sliced_x = self.x[idx_obj]
        if clone_tensors:
            sliced_x = sliced_x.clone()

        sliced_contract: ChannelContract | None = None
        if self.contract is not None:
            raw_sliced_contract = self.contract.slice_batch(idx_obj)
            if clone_tensors:
                assert raw_sliced_contract.is_categorical is not None
                sliced_contract = ChannelContract._construct_unchecked(
                    channel_mask=raw_sliced_contract.channel_mask.clone(),
                    target_mask=raw_sliced_contract.target_mask.clone(),
                    known_future_mask=raw_sliced_contract.known_future_mask.clone(),
                    is_binary=raw_sliced_contract.is_binary.clone(),
                    obs_mask=raw_sliced_contract.obs_mask.clone(),
                    origin=raw_sliced_contract.origin.clone(),
                    future_cutoff=raw_sliced_contract.future_cutoff.clone(),
                    is_categorical=raw_sliced_contract.is_categorical.clone(),
                )
            else:
                sliced_contract = raw_sliced_contract

        sliced_y: dict[str, torch.Tensor] = {}
        for key, val in self.y.items():
            if not isinstance(val, torch.Tensor):
                raise TypeError(
                    f"Observation.slice_batch label '{key}' must be a torch.Tensor, "
                    f"got {type(val).__name__}."
                )
            if val.ndim < 1 or val.shape[0] != batch_size:
                raise ValueError(
                    f"Observation.slice_batch label '{key}' must be batch-leading with "
                    f"dim 0 == {batch_size}, got {tuple(val.shape)}."
                )
            y_slice = val[_idx_for_device(val.device)]
            sliced_y[key] = y_slice.clone() if clone_tensors else y_slice

        sliced_meta = _slice_observation_meta(
            self.meta,
            _idx_for_device,
            selected_rows_cpu,
            batch_size,
            signal_shape=tuple(int(dim) for dim in self.x.shape),
            clone_tensors=clone_tensors,
        )
        return Observation(
            x=sliced_x,
            y=sliced_y,
            meta=sliced_meta,
            contract=sliced_contract,
        )

    def view_meta(self, view_name: str) -> dict[str, Any]:
        """Return metadata for a specific view by name."""
        if not view_name:
            raise ValueError("view_name must be non-empty.")
        if "views" not in self.meta:
            raise ValueError(
                "Observation meta is missing 'views'. "
                "Ensure the observation comes from a ViewChain."
            )
        views = self.meta["views"]
        if not isinstance(views, list):
            raise ValueError(
                "Observation meta 'views' must be a list. "
                f"Got {type(views).__name__}."
            )
        matches = []
        for entry in views:
            if not isinstance(entry, dict):
                raise ValueError(
                    "Observation meta 'views' entries must be dicts. "
                    f"Got {type(entry).__name__}."
                )
            if "view" not in entry:
                raise ValueError(
                    "Observation meta 'views' entries must include 'view'."
                )
            if entry["view"] == view_name:
                matches.append(entry)
        if not matches:
            raise ValueError(f"No view meta found for view '{view_name}'.")
        if len(matches) > 1:
            raise ValueError(
                f"Found multiple view meta entries for view '{view_name}'. "
                "Use Observation.meta['views'] to disambiguate."
            )
        return matches[0]
