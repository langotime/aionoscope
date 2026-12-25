"""Super-batch pooling iterable dataset with exact rank-local DDP resume."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..core.pipeline import SynthPipeline
from ..core.rng import rng_derive_seed
from ..core.types import InterventionSet, Observation, validate_interventions
from ..processes.curriculum import CurriculumProcess
from .hybrid import PrefetchedShardBatch, PrefetchedShardTensor


def _require_int(value: int, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _attach_provenance(
    obs: Observation,
    provenance: dict[str, Any],
) -> Observation:
    updated_meta = dict(obs.meta)
    process_meta = obs.meta.get("process")
    if isinstance(process_meta, dict):
        updated_meta["process"] = {**process_meta, "provenance": provenance}
    else:
        updated_meta["provenance"] = provenance
    return obs.with_updates(meta=updated_meta)


class _SuperBatchPoolIterator:
    """Stateful iterator that releases yielded slice references immediately on return."""

    def __init__(
        self,
        pool: SuperBatchPool,
        *,
        worker_id: int,
        num_workers: int,
    ) -> None:
        self._pool = pool
        self._num_workers = num_workers
        self._local_batch_idx = pool.start_batch_idx + worker_id
        self._pool_batch_size = pool.batch_size * pool.pool_steps
        self._current_pool_id: int | None = None
        self._current_pool: dict[str, Observation] | None = None

    def __iter__(self) -> _SuperBatchPoolIterator:
        return self

    def __next__(self) -> dict[str, Observation]:
        pool = self._pool
        if pool.max_batches is not None and self._local_batch_idx >= pool.max_batches:
            self.close()
            raise StopIteration

        local_batch_idx = self._local_batch_idx
        local_pool, slice_idx = divmod(local_batch_idx, pool.pool_steps)
        global_pool_id = pool.rank + local_pool * pool.world_size
        global_batch_id = pool.rank + local_batch_idx * pool.world_size
        pool_batch_size = self._pool_batch_size

        if self._current_pool is None or self._current_pool_id != global_pool_id:
            if pool.pool_steps == 1:
                pool_seed = rng_derive_seed(pool.seed, pool.epoch, global_batch_id)
            else:
                pool_seed = rng_derive_seed(
                    pool.seed, pool.epoch, global_pool_id, pool.pool_steps
                )
            forward_kwargs: dict[str, Any] = {"batch_seed": pool_seed}
            if pool.interventions is not None:
                forward_kwargs["interventions"] = pool.interventions
            if pool.preloaded_shards_provider is not None:
                preloaded = pool.preloaded_shards_provider(
                    pool.epoch, global_pool_id, pool_batch_size
                )
                if isinstance(preloaded, PrefetchedShardBatch):
                    if preloaded.epoch != pool.epoch:
                        raise ValueError(
                            f"SuperBatchPool expected preloaded shard epoch="
                            f"{pool.epoch}, got {preloaded.epoch}."
                        )
                    if preloaded.rank != pool.rank:
                        raise ValueError(
                            f"SuperBatchPool expected preloaded shard rank="
                            f"{pool.rank}, got {preloaded.rank}."
                        )
                    if preloaded.world_size != pool.world_size:
                        raise ValueError(
                            f"SuperBatchPool expected preloaded shard world_size="
                            f"{pool.world_size}, got {preloaded.world_size}."
                        )
                    if preloaded.global_batch_id != global_pool_id:
                        raise ValueError(
                            f"SuperBatchPool expected preloaded shard batch "
                            f"global_batch_id={global_pool_id}, got "
                            f"{preloaded.global_batch_id}."
                        )
                    if preloaded.batch_size != pool_batch_size:
                        raise ValueError(
                            f"SuperBatchPool expected preloaded shard batch_size="
                            f"{pool_batch_size}, got {preloaded.batch_size}."
                        )
                if preloaded is not None:
                    forward_kwargs["preloaded_shards"] = preloaded
            self._current_pool = pool.pipeline(pool_batch_size, pool.device, **forward_kwargs)
            self._current_pool_id = global_pool_id

        if pool.pool_steps == 1:
            raw_batch = self._current_pool
            batch_shape = {
                view_name: tuple(obs.x.shape) for view_name, obs in raw_batch.items()
            }
            provenance: dict[str, Any] = {
                "master_seed": pool.seed,
                "epoch": pool.epoch,
                "global_batch_id": global_batch_id,
                "device_type": pool.device.type,
                "torch_version": torch.__version__,
                "batch_shape": batch_shape,
            }
        else:
            start = slice_idx * pool.batch_size
            stop = start + pool.batch_size
            row_slice = slice(start, stop)
            raw_batch = {
                view_name: obs.slice_batch(row_slice, clone_tensors=pool.clone_slices)
                for view_name, obs in self._current_pool.items()
            }
            batch_shape = {
                view_name: tuple(obs.x.shape) for view_name, obs in raw_batch.items()
            }
            provenance = {
                "master_seed": pool.seed,
                "epoch": pool.epoch,
                "pool_id": global_pool_id,
                "pool_batch_size": pool_batch_size,
                "slice_idx": slice_idx,
                "pool_steps": pool.pool_steps,
                "global_batch_id": global_batch_id,
                "device_type": pool.device.type,
                "torch_version": torch.__version__,
                "batch_shape": batch_shape,
            }

        enriched_batch = {
            view_name: _attach_provenance(obs, provenance)
            for view_name, obs in raw_batch.items()
        }
        next_local_idx = local_batch_idx + self._num_workers
        is_last_batch = (
            pool.max_batches is not None and next_local_idx >= pool.max_batches
        )
        if slice_idx == pool.pool_steps - 1 or is_last_batch:
            self._current_pool = None
            self._current_pool_id = None
        self._local_batch_idx = next_local_idx
        return enriched_batch

    def close(self) -> None:
        self._current_pool = None
        self._current_pool_id = None


class SuperBatchPool(IterableDataset[dict[str, Observation]]):
    """Generate ``pool_steps * batch_size`` super-batches and yield ``batch_size`` slices.

    Amortizes Python graph dispatch, CUDA syncs, and per-family kernel-launch
    overhead across ``pool_steps`` consecutive steps while preserving exact
    rank-local DDP partitioning and mid-pool checkpoint resume:

        local_pool, slice_idx = divmod(local_batch_idx, pool_steps)
        global_pool_id = rank + local_pool * world_size
        global_batch_id = rank + local_batch_idx * world_size

    When ``clone_slices=False`` (default), yielded slices are tensor views
    backed by the full super-batch storage; callers retaining batches in memory
    across pool refills should pass ``clone_slices=True``. Batch-level scalar
    view draws (e.g. ``block_length``, ``num_levels``, ``gap_length``) are
    shared across all slices of a pool.

    When ``pool_steps == 1``, uses the exact legacy 3-part seed
    ``rng_derive_seed(seed, epoch, global_batch_id)`` for bit-exact parity with
    ``SynthBatchIterableDataset``. When ``pool_steps > 1``, always generates the
    full super-batch (even if ``max_batches`` truncates the final pool) from
    ``rng_derive_seed(seed, epoch, global_pool_id, pool_steps)`` so replay and
    resume are invariant to ``max_batches``.
    """

    def __init__(
        self,
        *,
        pipeline: SynthPipeline,
        batch_size: int,
        pool_steps: int,
        device: torch.device | str,
        seed: int,
        max_batches: int | None,
        epoch: int = 0,
        rank: int = 0,
        world_size: int = 1,
        start_batch_idx: int = 0,
        clone_slices: bool = False,
        interventions: InterventionSet | None = None,
        preloaded_shards_provider: (
            Callable[
                [int, int, int],
                Mapping[str, PrefetchedShardTensor] | PrefetchedShardBatch | None,
            ]
            | None
        ) = None,
    ) -> None:
        _require_int(batch_size, name="batch_size", minimum=1)
        _require_int(pool_steps, name="pool_steps", minimum=1)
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
        if not isinstance(clone_slices, bool):
            raise TypeError(f"clone_slices must be a bool, got {type(clone_slices).__name__}.")
        if isinstance(pipeline.process, CurriculumProcess):
            raise ValueError(
                "SuperBatchPool does not support stateful CurriculumProcess; use "
                "SynthBatchIterableDataset(pool_steps=1) instead."
            )
        validated_interventions = validate_interventions(interventions)
        if validated_interventions and pool_steps > 1:
            for spec in validated_interventions:
                if spec.mode == "permute_batch":
                    raise ValueError(
                        "SuperBatchPool(pool_steps > 1) rejects pool-wide "
                        "InterventionSpec(mode='permute_batch') because cross-micro-batch "
                        "permutation leaks across yielded slices."
                    )

        self.pipeline = pipeline
        self.batch_size = batch_size
        self.pool_steps = pool_steps
        self.device = torch.device(device)
        self.seed = seed
        self.max_batches = max_batches
        self.epoch = epoch
        self.rank = rank
        self.world_size = world_size
        self.start_batch_idx = start_batch_idx
        self.clone_slices = clone_slices
        self.interventions = validated_interventions
        self.preloaded_shards_provider = preloaded_shards_provider

    def __iter__(self) -> Iterator[dict[str, Observation]]:
        """Yield deterministically seeded ``batch_size`` slices across ranks."""
        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        num_workers = 1 if worker_info is None else worker_info.num_workers
        if self.pool_steps > 1 and num_workers > 1:
            raise ValueError(
                "SuperBatchPool(pool_steps > 1) does not support num_workers > 1 "
                "(multi-worker iteration duplicates full pool generation). "
                "Use num_workers=0 or pool_steps=1."
            )
        return _SuperBatchPoolIterator(self, worker_id=worker_id, num_workers=num_workers)
