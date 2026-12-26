from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch
from torch import nn

from ..core.rng import rng_make_generator, rng_split
from ..core.types import LatentState, Observation
from ..core.utils import utils_extract_process_meta


class View(nn.Module):
    """Abstract base class for a view transformation.

    A `View` is a callable module that transforms a `LatentState` or an
    `Observation` into a new `Observation`. Views are used to create different
    "versions" of the underlying data, such as by adding noise, dropping
    channels, or changing the sampling rate.
    """

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Apply the view transformation.

        Args:
            input_state: The input `LatentState` or `Observation` to transform.
            rng: An optional `torch.Generator` for reproducibility.

        Returns:
            An `Observation` object representing the transformed view.
        """
        raise NotImplementedError


class ViewChain(View):
    """A sequential container for `View` modules.

    Modules will be added to it in the order they are passed in the constructor.
    The `forward` method of this class will call the `forward` of each contained
    view in order. View metadata is accumulated into `Observation.meta["views"]`.

    Args:
        *views: A sequence of `View` modules to chain together.
    """

    def __init__(
        self,
        *views: View,
        validate_intermediate_contracts: bool = True,
    ) -> None:
        """Initialize the chain with one or more views."""
        super().__init__()
        if not views:
            raise ValueError("ViewChain requires at least one view.")
        if not isinstance(validate_intermediate_contracts, bool):
            raise TypeError(
                "validate_intermediate_contracts must be a bool, "
                f"got {type(validate_intermediate_contracts).__name__}."
            )
        self.views = nn.ModuleList(views)
        self.validate_intermediate_contracts = validate_intermediate_contracts

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Pass the input through the chain of views.

        Args:
            input_state: The initial `LatentState` or `Observation`.
            rng: An optional `torch.Generator` for reproducibility. The same
                generator is passed to each view in the chain.

        Returns:
            The final `Observation` after applying all views in sequence, with
            per-view metadata stored in `meta["views"]`.
        """
        device = input_state.x.device if isinstance(input_state, Observation) else input_state.centers.device
        generator, _, _ = rng_make_generator(rng=rng, device=device)
        child_generators = rng_split(
            rng=generator,
            num_children=len(self.views),
            device=device,
        )

        output: LatentState | Observation = input_state
        views_trace: list[dict[str, Any]] = []
        if isinstance(input_state, Observation):
            existing_views = input_state.meta.get("views")
            if existing_views is not None:
                if not isinstance(existing_views, list):
                    raise ValueError(
                        "Observation meta 'views' must be a list. "
                        f"Got {type(existing_views).__name__}."
                    )
                for entry in existing_views:
                    if not isinstance(entry, dict):
                        raise ValueError(
                            "Observation meta 'views' entries must be dicts. "
                            f"Got {type(entry).__name__}."
                        )
                views_trace = list(existing_views)
        from ..core.types import intermediate_contract_validation
        from ._signal import views_propagate_firewall_meta

        ctx = (
            intermediate_contract_validation(False)
            if not self.validate_intermediate_contracts
            else nullcontext()
        )
        with ctx:
            for view, child_rng in zip(self.views, child_generators, strict=True):
                output = view(output, rng=child_rng)
                if not isinstance(output, Observation):
                    raise TypeError("ViewChain must end with an Observation.")
                if self.validate_intermediate_contracts and output.contract is not None:
                    output.contract.validate_for_signal(
                        output.x,
                        name=f"ViewChain({view.__class__.__name__})",
                    )
                process_meta = utils_extract_process_meta(output.meta)
                if isinstance(view, ViewChain) and isinstance(output.meta.get("views"), list):
                    views_trace.extend(
                        entry for entry in output.meta["views"] if isinstance(entry, dict)
                    )
                else:
                    view_meta = dict(output.meta)
                    view_meta.pop("process", None)
                    view_meta.pop("views", None)
                    views_trace.append(view_meta)
                output = output.with_updates(
                    meta={**output.meta, "views": views_trace},
                    preserve_alignment=True,
                )
        if not isinstance(output, Observation):
            raise TypeError("ViewChain must end with an Observation.")
        process_meta = utils_extract_process_meta(output.meta)
        meta = {
            "process": process_meta,
            "views": views_trace,
        }

        views_propagate_firewall_meta(input_state, meta)
        return output.with_updates(meta=meta, preserve_alignment=True)
