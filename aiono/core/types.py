from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch

from .events import EventBatch

_UNSET: Any = object()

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

    def __post_init__(self) -> None:
        """Validate shapes, dtypes, device alignment, subset rules, and index bounds."""
        tensor_fields = (
            ("channel_mask", self.channel_mask),
            ("target_mask", self.target_mask),
            ("known_future_mask", self.known_future_mask),
            ("is_binary", self.is_binary),
            ("obs_mask", self.obs_mask),
            ("origin", self.origin),
            ("future_cutoff", self.future_cutoff),
        )
        for field_name, tensor in tensor_fields:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"ChannelContract.{field_name} must be a torch.Tensor, "
                    f"got {type(tensor).__name__}."
                )

        if self.channel_mask.ndim != 2:
            raise ValueError(
                "ChannelContract.channel_mask must have shape [B, C], "
                f"got {tuple(self.channel_mask.shape)}."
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
            ("channel_mask", self.channel_mask),
            ("target_mask", self.target_mask),
            ("known_future_mask", self.known_future_mask),
            ("is_binary", self.is_binary),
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

        # Fuse invariant checks into a single host-device synchronization on CUDA.
        seq_len = self.obs_mask.shape[2]
        bad_target = torch.any(self.target_mask & ~self.channel_mask)
        bad_known = torch.any(self.known_future_mask & ~self.channel_mask)
        bad_disjoint = torch.any(self.target_mask & self.known_future_mask)
        if self.origin.numel() > 0:
            bad_origin = torch.any((self.origin < 0) | (self.origin > seq_len))
        else:
            bad_origin = torch.tensor(False, dtype=torch.bool, device=device)
        if self.future_cutoff.numel() > 0:
            bad_cutoff = torch.any((self.future_cutoff < 0) | (self.future_cutoff > seq_len))
        else:
            bad_cutoff = torch.tensor(False, dtype=torch.bool, device=device)

        flags = torch.stack([bad_target, bad_known, bad_disjoint, bad_origin, bad_cutoff])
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
                    f"ChannelContract.origin values must lie in [0, {seq_len}]."
                )
            if flag_list[4]:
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

        # Fast path when only is_binary/obs_mask change with matching shape, dtype, and device.
        if (
            channel_mask is None
            and target_mask is None
            and known_future_mask is None
            and origin is None
            and future_cutoff is None
            and isinstance(next_binary, torch.Tensor)
            and isinstance(next_obs, torch.Tensor)
            and next_binary.dtype == torch.bool
            and next_obs.dtype == torch.bool
            and next_binary.shape == self.is_binary.shape
            and next_obs.shape == self.obs_mask.shape
            and next_binary.device == self.channel_mask.device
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
            )

        return ChannelContract(
            channel_mask=next_channel,
            target_mask=next_target,
            known_future_mask=next_known,
            is_binary=next_binary,
            obs_mask=next_obs,
            origin=next_origin,
            future_cutoff=next_cutoff,
        )

    def slice_batch(self, indices: torch.Tensor | slice) -> ChannelContract:
        """Select a subset of batch rows across all contract tensors."""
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
        )

    def permute_channels(self, perm: torch.Tensor) -> ChannelContract:
        """Permute channels per batch row using ``out[b, i] = self[b, perm[b, i]]``."""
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
        if batch_size > 0 and channels > 0:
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
        )


@dataclass(frozen=True)
class ModelInput:
    """Strict allowlisted model-facing view of an Observation.

    Only ``x``, ``contract``, ``event_mask``, and ``available_mask`` cross this
    boundary so hidden labels (``y``) and process/causal provenance (``meta``)
    cannot leak into model inputs. Unavailable positions (padded channels,
    ``~obs_mask``, non-finite float values, post-``origin`` targets/past-only
    covariates, post-``future_cutoff`` known-future covariates, and masked event
    rows) are filled with ``0.0`` or ``NaN`` (``unavailable_fill``) in ``x``;
    when ``mask_unavailable=True``, ``contract.obs_mask`` is sanitized to
    ``available_mask`` while ``Observation.x`` and ``Observation.contract``
    remain untouched for supervision.
    """

    x: torch.Tensor  # [B, C, L] or packed event tensor [B, E, 2+P]
    contract: ChannelContract | None
    event_mask: torch.Tensor | None = None  # bool[B, E] for EventStreamView
    available_mask: torch.Tensor | None = None  # bool[B, C, L] for dense contracts

    @classmethod
    def from_observation(
        cls,
        observation: Observation,
        *,
        mask_unavailable: bool = True,
        unavailable_fill: Literal["zero", "nan"] = "zero",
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

        event_mask: torch.Tensor | None = None
        contract_dropped = False
        meta = observation.meta if isinstance(observation.meta, dict) else {}
        views = meta.get("views")
        view_entries: list[dict[str, Any]] = []
        if isinstance(views, list):
            view_entries = [entry for entry in views if isinstance(entry, dict)]
        elif meta.get("view") is not None:
            view_entries = [meta]

        for entry in view_entries:
            if entry.get("contract_dropped") is True:
                contract_dropped = True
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

        if mask_unavailable and raw_contract is None and contract_dropped:
            raise ValueError(
                "Cannot construct masked ModelInput: an upstream view dropped ChannelContract, "
                "so temporal availability/origin metadata was lost. Pass mask_unavailable=False "
                "explicitly if unmasked output is intended."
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
        elif mask_unavailable and event_mask is not None:
            fill_tensor = (
                torch.full_like(model_x, fill_value)
                if unavailable_fill == "nan"
                else torch.zeros_like(model_x)
            )
            model_x = torch.where(
                event_mask[:, :, None],
                model_x,
                fill_tensor,
            )  # [B, E, 2+P]

        return cls(
            x=model_x,
            contract=model_contract,
            event_mask=event_mask,
            available_mask=available_mask,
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


@dataclass(frozen=True)
class Observation:
    """Observed signal produced by a View module."""

    x: torch.Tensor  # [B, C, L]
    y: dict[str, torch.Tensor]  # label tensors, e.g. {"shape": [B]}
    meta: dict[str, Any]
    contract: ChannelContract | None = None

    def with_updates(
        self,
        *,
        x: torch.Tensor | None = None,
        y: dict[str, torch.Tensor] | None = None,
        meta: dict[str, Any] | None = None,
        contract: ChannelContract | None = _UNSET,
    ) -> Observation:
        """Return a new Observation preserving unspecified fields (including contract)."""
        resolved_contract = self.contract if contract is _UNSET else contract
        return Observation(
            x=self.x if x is None else x,
            y=self.y if y is None else y,
            meta=self.meta if meta is None else meta,
            contract=resolved_contract,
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
