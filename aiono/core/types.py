from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .events import EventBatch

_UNSET: Any = object()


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

    Only ``x``, ``contract``, and optional ``event_mask`` cross this boundary so
    hidden labels (``y``) and process/causal provenance (``meta``) cannot leak
    into model inputs. Unavailable positions (padded channels, ``~obs_mask``,
    post-``origin`` targets/past-only covariates, post-``future_cutoff``
    known-future covariates, and masked event rows) are zero-filled in ``x``;
    retain ``Observation.x`` separately for supervision targets.
    """

    x: torch.Tensor  # [B, C, L] or packed event tensor [B, E, 2+P]
    contract: ChannelContract | None
    event_mask: torch.Tensor | None = None  # bool[B, E] for EventStreamView

    @classmethod
    def from_observation(
        cls,
        observation: Observation,
        *,
        mask_unavailable: bool = True,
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
        if mask_unavailable:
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
                model_x = torch.where(available, model_x, torch.zeros_like(model_x))  # [B, C, L]
            elif event_mask is not None:
                model_x = torch.where(
                    event_mask[:, :, None],
                    model_x,
                    torch.zeros_like(model_x),
                )  # [B, E, 2+P]

        return cls(x=model_x, contract=raw_contract, event_mask=event_mask)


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
