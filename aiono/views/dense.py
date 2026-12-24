from __future__ import annotations

import torch

from ..core.types import LatentState, Observation
from .base import View


class DenseLatentView(View):
    """Pass multivariate ``LatentState.latent`` straight through as an Observation.

    Unlike ``views_extract_signal`` (which sums ``[B, K, L] -> [B, 1, L]``),
    this view preserves all ``C`` channels and any attached ``ChannelContract``.
    """

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Emit an Observation containing ``LatentState.latent`` without summing channels."""
        if not isinstance(input_state, LatentState):
            raise TypeError(
                f"DenseLatentView expects LatentState, got {type(input_state).__name__}."
            )
        if input_state.latent is None:
            raise ValueError("DenseLatentView requires LatentState.latent to be present.")

        latent = input_state.latent  # [B, C, L]
        if latent.ndim != 3:
            raise ValueError(
                f"DenseLatentView requires LatentState.latent with shape [B, C, L], "
                f"got {tuple(latent.shape)}."
            )
        if input_state.contract is not None:
            input_state.contract.validate_for_signal(latent, name="DenseLatentView")

        meta = {
            "view": "DenseLatentView",
            "process": input_state.meta,
        }
        return Observation(
            x=latent,
            y=input_state.y,
            meta=meta,
            contract=input_state.contract,
        )
