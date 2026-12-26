"""Temporal downsampling and window aggregation views.

Lean: ``lean/Aiono/Causal/ContractPropagation.lean``.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ..core.types import LatentState, Observation
from ..core.utils import utils_extract_process_meta
from ._signal import views_propagate_firewall_meta
from .base import View


def _rescale_process_sample_rate(process_meta: dict[str, Any], factor: int) -> dict[str, Any]:
    """Copy ``process_meta`` and divide ``sample_rate_hz`` by ``factor`` when present."""
    updated = dict(process_meta)
    if "sample_rate_hz" in updated:
        raw_rate = updated["sample_rate_hz"]
        if isinstance(raw_rate, bool) or not isinstance(raw_rate, (int, float)):
            raise ValueError(
                "SamplingAggregationView requires numeric process_meta['sample_rate_hz'], "
                f"got {raw_rate!r}."
            )
        rate_f = float(raw_rate)
        if not math.isfinite(rate_f) or rate_f <= 0.0:
            raise ValueError(
                f"SamplingAggregationView requires finite positive sample_rate_hz, got {raw_rate}."
            )
        if factor != 1:
            updated["sample_rate_hz"] = rate_f / float(factor)
    return updated


class SamplingAggregationView(View):
    """A view that downsamples or aggregates the signal over time.

    This module changes the temporal resolution of the signal. It supports three modes:
    1.  **"downsample"**: Selects every `stride`-th data point.
    2.  **"mean"**: Computes the mean over non-overlapping windows of size `window`.
    3.  **"max"**: Computes the max over non-overlapping windows of size `window`.

    Args:
        mode: The operation to perform. One of "downsample", "mean", or "max".
        stride: The step size for "downsample" mode. Must be a positive integer.
        window: The window size for "mean" and "max" modes. The sequence length
            must be divisible by the window size.
    """

    def __init__(
        self,
        *,
        mode: str,
        stride: int | None = None,
        window: int | None = None,
    ) -> None:
        """Initialize sampling/aggregation parameters."""
        super().__init__()
        valid_modes = {"downsample", "mean", "max"}
        if mode not in valid_modes:
            raise ValueError(f"mode must be one of {sorted(valid_modes)}, got {mode}.")
        self.mode = mode
        self.stride = stride
        self.window = window

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Apply the sampling or aggregation transformation.

        This method expects an `Observation` as input.

        Args:
            input_state: An `Observation` object.
            rng: This parameter is ignored.

        Returns:
            An `Observation` object with the transformed signal `x`. The shape
            will be `[B, C, L']`, where `L'` is the new sequence length.
        """
        if isinstance(input_state, LatentState):
            raise TypeError("SamplingAggregationView expects an Observation, got LatentState.")

        process_meta = utils_extract_process_meta(input_state.meta)
        batch_size, channels, seq_len = input_state.x.shape
        input_contract = input_state.contract
        if input_contract is not None:
            input_contract.validate_for_signal(input_state.x, name="SamplingAggregationView")

        if self.mode == "downsample":
            if self.stride is None or self.stride <= 0:
                raise ValueError("stride must be a positive integer for downsample mode.")
            observed_signal = input_state.x[:, :, :: self.stride]  # [B, C, L']
            output_contract = None
            if input_contract is not None:
                new_obs_mask = input_contract.obs_mask[:, :, :: self.stride]  # [B, C, L']
                new_len = new_obs_mask.shape[2]
                # Half-open cutoff [0, t) keeps indices i < t, i.e., ceil(t / stride) samples.
                new_origin = ((input_contract.origin + self.stride - 1) // self.stride).clamp(
                    0, new_len
                )  # [B]
                new_future_cutoff = (
                    (input_contract.future_cutoff + self.stride - 1) // self.stride
                ).clamp(0, new_len)  # [B, C]
                output_contract = input_contract.replace(
                    obs_mask=new_obs_mask,
                    origin=new_origin,
                    future_cutoff=new_future_cutoff,
                )
            meta = {
                "view": "SamplingAggregationView",
                "mode": self.mode,
                "stride": self.stride,
                "process": _rescale_process_sample_rate(process_meta, self.stride),
            }
            views_propagate_firewall_meta(input_state, meta)
            return input_state.with_updates(
                x=observed_signal,
                meta=meta,
                contract=output_contract,
            )

        # --- Aggregation Modes ("mean", "max") ---
        if self.window is None or self.window <= 0:
            raise ValueError("window must be a positive integer for aggregation modes.")
        if seq_len % self.window != 0:
            raise ValueError(
                f"seq_len {seq_len} must be divisible by window {self.window} for aggregation."
            )

        # Reshape to create non-overlapping windows
        reshaped_signal = input_state.x.view(
            batch_size,
            channels,
            seq_len // self.window,
            self.window,
        )  # [B, C, L', W]

        if self.mode == "mean":
            observed_signal = reshaped_signal.mean(dim=-1)  # [B, C, L']
        else:  # self.mode == "max"
            observed_signal = reshaped_signal.max(dim=-1).values  # [B, C, L']

        output_contract = None
        if input_contract is not None:
            reshaped_mask = input_contract.obs_mask.view(
                batch_size,
                channels,
                seq_len // self.window,
                self.window,
            )  # [B, C, L', W]
            new_obs_mask = reshaped_mask.all(dim=-1)  # [B, C, L']
            # Floor division guarantees no aggregated bucket mixes samples >= cutoff into < cutoff.
            new_origin = input_contract.origin // self.window  # [B]
            new_future_cutoff = input_contract.future_cutoff // self.window  # [B, C]
            new_is_binary = (
                torch.zeros_like(input_contract.is_binary)
                if self.mode == "mean" and self.window > 1
                else input_contract.is_binary
            )
            assert input_contract.is_categorical is not None
            new_is_categorical = (
                torch.zeros_like(input_contract.is_categorical)
                if self.window > 1
                else input_contract.is_categorical
            )
            output_contract = input_contract.replace(
                is_binary=new_is_binary,
                obs_mask=new_obs_mask,
                origin=new_origin,
                future_cutoff=new_future_cutoff,
                is_categorical=new_is_categorical,
            )

        meta = {
            "view": "SamplingAggregationView",
            "mode": self.mode,
            "window": self.window,
            "process": _rescale_process_sample_rate(process_meta, self.window),
        }
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=observed_signal,
            meta=meta,
            contract=output_contract,
        )
