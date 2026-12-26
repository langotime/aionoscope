from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from ..core.rng import (
    rng_is_initial_state,
    rng_make_generator,
    rng_split,
    rng_split_from_seed,
)
from ..core.types import (
    InterventionSet,
    Observation,
    intermediate_contract_validation,
    validate_interventions,
)
from ..processes.base import Process
from ..views.base import View, ViewChain

if TYPE_CHECKING:
    from ..datasets.hybrid import PrefetchedShardBatch, PrefetchedShardTensor


def _wrap_view(view: nn.Module) -> View:
    """Normalize view modules to a View instance."""
    if isinstance(view, ViewChain):
        return view
    if isinstance(view, View):
        return ViewChain(view)
    if isinstance(view, nn.Sequential):
        return ViewChain(*list(view))
    raise TypeError(
        "Each view must be a View or nn.Sequential of View modules. "
        f"Got {type(view).__name__}."
    )


class SynthPipeline(nn.Module):
    """A pipeline that synthesizes observations from a latent process and a set of views.

    This module orchestrates the generation of synthetic data by first invoking a
    `Process` module to create a latent state, and then passing that latent state
    through one or more `View` modules to generate observations. It handles RNG
    splitting and metadata propagation across views.

    Args:
        process: A `Process` module that generates the latent state.
        views: A dictionary of `View` or `nn.Sequential` modules. Each entry
            represents a named "view" of the data (e.g., "clean", "noisy").
    """

    def __init__(
        self,
        process: Process,
        views: dict[str, nn.Module],
        *,
        validate_intermediate_contracts: bool = True,
    ):
        """Initialize the pipeline with a process and view dictionary."""
        super().__init__()

        if not isinstance(views, dict) or not views:
            raise ValueError("views must be a non-empty dict[str, nn.Module].")
        if not isinstance(validate_intermediate_contracts, bool):
            raise TypeError(
                "validate_intermediate_contracts must be a bool, "
                f"got {type(validate_intermediate_contracts).__name__}."
            )

        self.process = process
        wrapped = {name: _wrap_view(view) for name, view in views.items()}
        self.views = nn.ModuleDict(wrapped)
        self.validate_intermediate_contracts = validate_intermediate_contracts

    def forward(
        self,
        batch_size: int,
        device: torch.device,
        rng: torch.Generator | None = None,
        *,
        batch_seed: int | None = None,
        interventions: InterventionSet | None = None,
        preloaded_shards: Mapping[str, PrefetchedShardTensor] | PrefetchedShardBatch | None = None,
    ) -> dict[str, Observation]:
        """Generate a batch of synthetic observations.

        Args:
            batch_size: The number of samples to generate.
            device: The torch device to use for generation.
            rng: An optional `torch.Generator` for reproducibility. A freshly
                seeded generator preserves the exact v1 `rng_split` sequence;
                reusing an already-advanced generator draws a fresh replayable
                `pipeline_seed` via `rng_split_from_seed`.
            batch_seed: Optional explicit non-negative integer seed enabling
                sync-free counter-based `rng_split_from_seed` execution. Cannot
                be combined with `rng`.
            interventions: Optional tuple of serializable ``InterventionSpec``
                objects forwarded to the process for structural ``do(channel)``
                counterfactual generation.

        Returns:
            A dictionary where keys are view names and values are `Observation`
            objects. Each observation contains the synthesized signal `x` of
            shape `[B, C, L]`, along with labels and metadata.
        """
        if rng is not None and batch_seed is not None:
            raise ValueError("Provide either rng or batch_seed to SynthPipeline.forward, not both.")
        validated_interventions = validate_interventions(interventions)

        num_children = 1 + len(self.views)
        if batch_seed is not None:
            if isinstance(batch_seed, bool) or not isinstance(batch_seed, int):
                raise TypeError(f"batch_seed must be an int, got {type(batch_seed).__name__}.")
            if batch_seed < 0:
                raise ValueError(f"batch_seed must be non-negative, got {batch_seed}.")
            seed = batch_seed
            seed_mode = "counter"
            child_generators = rng_split_from_seed(
                seed=seed,
                num_children=num_children,
                device=device,
            )
        else:
            generator, seed, created = rng_make_generator(rng=rng, device=device)
            if not created and not rng_is_initial_state(generator):
                seed = int(
                    torch.randint(
                        low=0,
                        high=2**63 - 1,
                        size=(1,),
                        generator=generator,
                        device=device,
                        dtype=torch.int64,
                    ).item()
                )
                seed_mode = "counter"
                child_generators = rng_split_from_seed(
                    seed=seed,
                    num_children=num_children,
                    device=device,
                )
            else:
                seed_mode = "v1_rng_split"
                child_generators = rng_split(
                    rng=generator,
                    num_children=num_children,
                    device=device,
                )

        process_rng = child_generators[0]
        view_rngs = child_generators[1:]

        process_kwargs: dict[str, Any] = {"rng": process_rng}
        if validated_interventions is not None:
            process_kwargs["interventions"] = validated_interventions
        if preloaded_shards is not None:
            process_kwargs["preloaded_shards"] = preloaded_shards
        with intermediate_contract_validation(self.validate_intermediate_contracts):
            latent = self.process(batch_size, device, **process_kwargs)

            batch: dict[str, Observation] = {}
            for (name, view), view_rng in zip(self.views.items(), view_rngs, strict=True):
                observation = view(latent, rng=view_rng)
                meta = dict(observation.meta)
                process_meta = meta.get("process")
                if isinstance(process_meta, dict):
                    meta["process"] = {**process_meta, "pipeline_seed_mode": seed_mode}
                else:
                    meta["pipeline_seed_mode"] = seed_mode
                meta["pipeline_seed"] = seed
                batch[name] = observation.with_updates(meta=meta)

        return batch
