from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping

import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..core.pipeline import SynthPipeline
from ..core.rng import rng_derive_seed
from ..core.types import Observation
from .hybrid import PrefetchedShardBatch, PrefetchedShardTensor
from .pool import SuperBatchPool


def _require_int(value: int, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


class SynthBatchIterableDataset(IterableDataset[dict[str, Observation]]):
    """Deterministic iterable dataset yielding batches from a SynthPipeline.

    Each yielded batch is seeded strictly from ``(seed, epoch, global_batch_id)``
    where ``global_batch_id = rank + local_batch_idx * world_size``. When
    ``pool_steps == 1`` and ``preloaded_shards_provider is None``, multi-worker
    DataLoaders partition ``local_batch_idx`` across ``worker_id`` so changing
    ``num_workers`` yields the exact same batch set by ``global_batch_id``. When
    ``pool_steps > 1`` or ``preloaded_shards_provider is not None``, iteration
    delegates to ``SuperBatchPool`` (when ``pool_steps > 1``, ``num_workers > 1``
    raises explicitly) to amortize GPU dispatch across ``pool_steps`` slices.
    """

    def __init__(
        self,
        *,
        pipeline: SynthPipeline,
        batch_size: int,
        device: torch.device,
        seed: int,
        max_batches: int | None,
        epoch: int = 0,
        rank: int = 0,
        world_size: int = 1,
        start_batch_idx: int = 0,
        pool_steps: int = 1,
        clone_slices: bool = False,
        preloaded_shards_provider: (
            Callable[
                [int, int, int],
                Mapping[str, PrefetchedShardTensor] | PrefetchedShardBatch | None,
            ]
            | None
        ) = None,
    ) -> None:
        """Initialize the dataset with pipeline, sharding, pooling, and replay settings."""
        _require_int(batch_size, name="batch_size", minimum=1)
        _require_int(seed, name="seed", minimum=0)
        if max_batches is not None:
            _require_int(max_batches, name="max_batches", minimum=1)
        _require_int(epoch, name="epoch", minimum=0)
        _require_int(world_size, name="world_size", minimum=1)
        _require_int(rank, name="rank", minimum=0)
        if rank >= world_size:
            raise ValueError(
                f"rank must satisfy 0 <= rank < world_size, got rank={rank}, world_size={world_size}."
            )
        _require_int(start_batch_idx, name="start_batch_idx", minimum=0)
        _require_int(pool_steps, name="pool_steps", minimum=1)

        self.pipeline = pipeline
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.seed = seed
        self.max_batches = max_batches
        self.epoch = epoch
        self.rank = rank
        self.world_size = world_size
        self.start_batch_idx = start_batch_idx
        self.pool_steps = pool_steps
        self.clone_slices = clone_slices
        self.preloaded_shards_provider = preloaded_shards_provider

    def __iter__(self) -> Iterator[dict[str, Observation]]:
        """Yield deterministically seeded batches partitioned across rank and worker."""
        if self.pool_steps > 1 or self.preloaded_shards_provider is not None:
            yield from SuperBatchPool(
                pipeline=self.pipeline,
                batch_size=self.batch_size,
                pool_steps=self.pool_steps,
                device=self.device,
                seed=self.seed,
                max_batches=self.max_batches,
                epoch=self.epoch,
                rank=self.rank,
                world_size=self.world_size,
                start_batch_idx=self.start_batch_idx,
                clone_slices=self.clone_slices,
                preloaded_shards_provider=self.preloaded_shards_provider,
            )
            return
        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        num_workers = 1 if worker_info is None else worker_info.num_workers

        local_batch_idx = self.start_batch_idx + worker_id
        while self.max_batches is None or local_batch_idx < self.max_batches:
            global_batch_id = self.rank + local_batch_idx * self.world_size
            batch_seed = rng_derive_seed(self.seed, self.epoch, global_batch_id)
            batch = self.pipeline(
                self.batch_size,
                self.device,
                batch_seed=batch_seed,
            )
            batch_shape = {
                view_name: tuple(obs.x.shape) for view_name, obs in batch.items()
            }
            provenance = {
                "master_seed": self.seed,
                "epoch": self.epoch,
                "global_batch_id": global_batch_id,
                "device_type": self.device.type,
                "torch_version": torch.__version__,
                "batch_shape": batch_shape,
            }
            enriched_batch: dict[str, Observation] = {}
            for view_name, obs in batch.items():
                process_meta = obs.meta.get("process")
                updated_meta = dict(obs.meta)
                if isinstance(process_meta, dict):
                    updated_meta["process"] = {**process_meta, "provenance": provenance}
                else:
                    updated_meta["provenance"] = provenance
                enriched_batch[view_name] = obs.with_updates(meta=updated_meta)
            yield enriched_batch
            local_batch_idx += num_workers
