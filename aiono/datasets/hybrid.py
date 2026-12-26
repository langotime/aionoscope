"""3-stage decoupled hybrid prefetch pipeline (Stage 1 CPU planner & Stage 2 host I/O).

Execution model (zero CPU-prefetch vs. GPU-RNG deadlock):
    - Stage 1 (``HybridBatchPlanner``, pure CPU): deterministic function of
      ``(master_seed, epoch, global_batch_id, world_size, rank)`` drawing
      ``(shard_id, row_id, crop_offset)`` without replacement within the global
      batch across all DDP ranks via a deterministic global epoch permutation.
    - Stage 2 (``HybridShardPrefetchDataset``, spawned CPU workers): host I/O
      only (ZERO CUDA calls inside workers!). Reads sequential ascending chunks
      from local NVMe-staged banks into CPU buffers; main process pins and
      transfers ``PrefetchedShardBatch.to(device, non_blocking=True)``.
    - Stage 3 (main rank GPU): ``SynthPipeline(..., preloaded_shards=...)`` and
      ``ShardPoolProcessNode`` validate digests/shapes/finiteness and mix
      offline shards online with Tier-1 GPU roots via ``PackedMixtureNode``.

Lean: ``lean/Aiono/Sampling/Controls.lean``.
"""

from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ..core.rng import rng_derive_seed
from ..offline.manifest import (
    ShardBankReader,
    ShardManifest,
    load_and_verify_manifest,
)
from ..offline.staging import stage_shard_bank_to_local


def _require_int(value: Any, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _validate_node_path(node_path: str) -> str:
    if not isinstance(node_path, str) or not node_path:
        raise ValueError(f"node_path must be a non-empty string, got {node_path!r}.")
    if "/" in node_path or "\\" in node_path or node_path in (".", "..") or ".." in Path(node_path).parts:
        raise ValueError(
            f"node_path must be a single safe identifier without path separators or '..', "
            f"got {node_path!r}."
        )
    return node_path


def compute_plan_digest(
    *,
    manifest_sha256: str,
    node_path: str,
    row_ids: torch.Tensor | list[int],
    crop_offsets: torch.Tensor | list[int],
) -> str:
    """Compute a deterministic Blake2b hex digest over shard batch provenance."""
    hasher = hashlib.blake2b(digest_size=32)
    for text in (manifest_sha256, node_path):
        raw = text.encode("utf-8")
        hasher.update(struct.pack("<Q", len(raw)))
        hasher.update(raw)
    r_list = row_ids.tolist() if isinstance(row_ids, torch.Tensor) else list(row_ids)
    o_list = (
        crop_offsets.tolist()
        if isinstance(crop_offsets, torch.Tensor)
        else list(crop_offsets)
    )
    hasher.update(struct.pack("<Q", len(r_list)))
    if r_list:
        hasher.update(struct.pack(f"<{len(r_list)}q", *(int(x) for x in r_list)))
    hasher.update(struct.pack("<Q", len(o_list)))
    if o_list:
        hasher.update(struct.pack(f"<{len(o_list)}q", *(int(x) for x in o_list)))
    return hasher.hexdigest()


@dataclass(frozen=True)
class HybridBatchPlan:
    """Deterministic Stage-1 CPU plan for one rank's offline shard batch."""

    node_path: str
    manifest_sha256: str
    epoch: int
    global_batch_id: int
    rank: int
    world_size: int
    shard_ids: torch.Tensor  # cpu int64[B]
    local_row_ids: torch.Tensor  # cpu int64[B]
    row_ids: torch.Tensor  # cpu int64[B]
    crop_offsets: torch.Tensor  # cpu int64[B]
    plan_digest: str
    unique_trajectories_seen: int
    reuse_count: int
    within_batch_duplicates: int
    cross_rank_collisions: int | None
    effective_cycle_capacity: int

    def reuse_stats(self) -> dict[str, int | None]:
        """Return compact reuse and collision counters for logging/metadata."""
        return {
            "epoch": self.epoch,
            "global_batch_id": self.global_batch_id,
            "rank": self.rank,
            "world_size": self.world_size,
            "effective_cycle_capacity": self.effective_cycle_capacity,
            "unique_trajectories_seen": self.unique_trajectories_seen,
            "reuse_count": self.reuse_count,
            "within_batch_duplicates": self.within_batch_duplicates,
            "cross_rank_collisions": self.cross_rank_collisions,
        }


def _stable_str_seed_id(*parts: str) -> int:
    hasher = hashlib.blake2b(digest_size=8)
    for text in parts:
        raw = text.encode("utf-8")
        hasher.update(struct.pack("<Q", len(raw)))
        hasher.update(raw)
    return int.from_bytes(hasher.digest(), "little") & ((1 << 63) - 1)


class HybridBatchPlanner:
    """Pure-CPU deterministic planner guaranteeing zero within-batch and cross-rank duplicates.

    Partitions a deterministic global epoch permutation across all
    ``world_size`` DDP ranks so every step draws ``batch_size * world_size``
    strictly distinct trajectories without replacement. Jointly generated
    multivariate channels live inside the same trajectory row and always stay
    together.
    """

    def __init__(
        self,
        *,
        manifest: ShardManifest,
        node_path: str,
        batch_size: int,
        total_len: int,
        master_seed: int,
        world_size: int = 1,
        rank: int = 0,
        perm_cache_size: int = 2,
    ) -> None:
        self.node_path = _validate_node_path(node_path)
        self.manifest = manifest
        self.batch_size = _require_int(batch_size, name="batch_size", minimum=1)
        self.total_len = _require_int(total_len, name="total_len", minimum=1)
        self.master_seed = _require_int(master_seed, name="master_seed", minimum=0)
        self.world_size = _require_int(world_size, name="world_size", minimum=1)
        self.rank = _require_int(rank, name="rank", minimum=0)
        if self.rank >= self.world_size:
            raise ValueError(
                f"rank must satisfy 0 <= rank < world_size, got rank={self.rank}, "
                f"world_size={self.world_size}."
            )
        self.perm_cache_size = _require_int(perm_cache_size, name="perm_cache_size", minimum=1)

        if self.total_len > manifest.total_len:
            raise ValueError(
                f"Requested total_len={self.total_len} exceeds manifest total_len="
                f"{manifest.total_len} for node_path={self.node_path!r}."
            )
        self.global_batch_size = self.batch_size * self.world_size
        if self.global_batch_size > manifest.num_trajectories:
            raise ValueError(
                f"Global batch size ({self.batch_size} * {self.world_size} = "
                f"{self.global_batch_size}) exceeds bank num_trajectories="
                f"{manifest.num_trajectories} for node_path={self.node_path!r}; "
                "without-replacement DDP batching is impossible."
            )
        self.global_batches_per_cycle = manifest.num_trajectories // self.global_batch_size
        self.rank_batches_per_cycle = self.global_batches_per_cycle * self.world_size
        self.effective_cycle_capacity = self.global_batches_per_cycle * self.global_batch_size

        prefix = [0]
        for entry in manifest.shards:
            prefix.append(prefix[-1] + entry.num_rows)
        self._shard_offsets = torch.tensor(prefix, dtype=torch.int64)  # [S+1]
        self._perm_cache: OrderedDict[tuple[int, int], torch.Tensor] = OrderedDict()

    def _cycle_permutation(self, epoch: int, cycle: int) -> torch.Tensor:
        key = (epoch, cycle)
        cached = self._perm_cache.get(key)
        if cached is not None:
            self._perm_cache.move_to_end(key)
            return cached
        perm_seed = rng_derive_seed(
            self.master_seed,
            _stable_str_seed_id("hybrid_perm", self.node_path, self.manifest.manifest_sha256),
            epoch,
            cycle,
        )
        gen = torch.Generator(device="cpu").manual_seed(perm_seed)
        perm = torch.randperm(self.manifest.num_trajectories, generator=gen, dtype=torch.int64)  # [N]
        self._perm_cache[key] = perm
        while len(self._perm_cache) > self.perm_cache_size:
            self._perm_cache.popitem(last=False)
        return perm

    def plan_batch(self, *, epoch: int, global_batch_id: int) -> HybridBatchPlan:
        """Compute the deterministic CPU batch plan for ``(epoch, global_batch_id)``."""
        _require_int(epoch, name="epoch", minimum=0)
        _require_int(global_batch_id, name="global_batch_id", minimum=0)

        cycle = global_batch_id // self.rank_batches_per_cycle
        slot_in_cycle = global_batch_id % self.rank_batches_per_cycle
        perm = self._cycle_permutation(epoch, cycle)
        start = slot_in_cycle * self.batch_size
        end = start + self.batch_size
        row_ids = perm[start:end].contiguous()  # cpu int64[B]

        shard_ids = (
            torch.searchsorted(self._shard_offsets, row_ids, right=True) - 1
        ).to(dtype=torch.int64)  # cpu int64[B]
        local_row_ids = (row_ids - self._shard_offsets[shard_ids]).to(dtype=torch.int64)  # cpu int64[B]

        max_offset = self.manifest.total_len - self.total_len
        if max_offset == 0:
            crop_offsets = torch.zeros((self.batch_size,), dtype=torch.int64)  # cpu int64[B]
        else:
            crop_seed = rng_derive_seed(
                self.master_seed,
                _stable_str_seed_id("hybrid_crop", self.node_path, self.manifest.manifest_sha256),
                epoch,
                global_batch_id,
            )
            crop_gen = torch.Generator(device="cpu").manual_seed(crop_seed)
            crop_offsets = torch.randint(
                0,
                max_offset + 1,
                (self.batch_size,),
                generator=crop_gen,
                dtype=torch.int64,
            )  # cpu int64[B]

        plan_digest = compute_plan_digest(
            manifest_sha256=self.manifest.manifest_sha256,
            node_path=self.node_path,
            row_ids=row_ids,
            crop_offsets=crop_offsets,
        )

        # Within-batch duplicate check (always 0 under permutation slicing).
        row_list = row_ids.tolist()
        within_dups = len(row_list) - len(set(row_list))

        step_idx = global_batch_id // self.world_size
        total_drawn_epoch = (step_idx + 1) * self.global_batch_size
        plan_rank = global_batch_id % self.world_size
        if cycle == 0:
            unique_seen = total_drawn_epoch
            reuse_count = 0
        elif self.manifest.num_trajectories % self.global_batch_size == 0:
            unique_seen = min(self.manifest.num_trajectories, total_drawn_epoch)
            reuse_count = max(0, total_drawn_epoch - self.manifest.num_trajectories)
        else:
            # Exact unique/reuse accounting across dropped-tail cycles (call-order independent).
            seen_mask = torch.zeros((self.manifest.num_trajectories,), dtype=torch.bool)
            for c_idx in range(cycle + 1):
                c_perm = self._cycle_permutation(epoch, c_idx)
                if c_idx < cycle:
                    c_end = self.effective_cycle_capacity
                else:
                    c_step = step_idx % self.global_batches_per_cycle
                    c_end = (c_step + 1) * self.global_batch_size
                seen_mask[c_perm[:c_end]] = True
            unique_seen = int(seen_mask.sum().item())
            reuse_count = total_drawn_epoch - unique_seen

        cross_rank_collisions: int | None = 0 if self.world_size == 1 else None

        return HybridBatchPlan(
            node_path=self.node_path,
            manifest_sha256=self.manifest.manifest_sha256,
            epoch=epoch,
            global_batch_id=global_batch_id,
            rank=plan_rank,
            world_size=self.world_size,
            shard_ids=shard_ids,
            local_row_ids=local_row_ids,
            row_ids=row_ids,
            crop_offsets=crop_offsets,
            plan_digest=plan_digest,
            unique_trajectories_seen=unique_seen,
            reuse_count=reuse_count,
            within_batch_duplicates=within_dups,
            cross_rank_collisions=cross_rank_collisions,
            effective_cycle_capacity=self.effective_cycle_capacity,
        )

    def plan_global_step(self, *, epoch: int, local_batch_idx: int) -> list[HybridBatchPlan]:
        """Plan all ``world_size`` rank batches for one global step and verify zero collisions."""
        _require_int(local_batch_idx, name="local_batch_idx", minimum=0)
        plans = [
            self.plan_batch(epoch=epoch, global_batch_id=local_batch_idx * self.world_size + r)
            for r in range(self.world_size)
        ]
        seen: set[int] = set()
        collisions = 0
        for plan in plans:
            for rid in plan.row_ids.tolist():
                if rid in seen:
                    collisions += 1
                seen.add(rid)
        if collisions > 0:
            raise RuntimeError(
                f"HybridBatchPlanner detected {collisions} cross-rank collisions "
                f"at epoch={epoch}, local_batch_idx={local_batch_idx}."
            )
        return [
            HybridBatchPlan(
                **{**plan.__dict__, "cross_rank_collisions": 0}
            )
            for plan in plans
        ]


@dataclass(frozen=True)
class PrefetchedShardTensor:
    """Host-prefetched (optionally pinned/GPU-transferred) shard batch for one node.

    Metadata index tensors (``shard_ids``, ``row_ids``, ``local_row_ids``,
    ``crop_offsets``, ``parent_trajectory_ids``, ``equation_family_ids``) stay on
    CPU so ``plan_digest`` verification and provenance logging incur zero CUDA
    synchronizations or device-to-host copies.
    """

    data: torch.Tensor  # [B, C_off, H + L] float32 (CPU or GPU)
    manifest_sha256: str
    plan_digest: str
    node_path: str
    split: str
    saw_text: bool
    benchmark_tag: str | None
    shard_ids: torch.Tensor  # cpu int64[B]
    row_ids: torch.Tensor  # cpu int64[B]
    local_row_ids: torch.Tensor  # cpu int64[B]
    crop_offsets: torch.Tensor  # cpu int64[B]
    has_oracle: bool
    reuse_stats: dict[str, int | None]
    min_history_len: int = 0
    parent_trajectory_ids: torch.Tensor | None = None  # cpu int64[B]
    equation_family_ids: torch.Tensor | None = None  # cpu int64[B]
    is_sliced: bool = False
    parent_plan_digest: str | None = None

    @property
    def batch_size(self) -> int:
        return int(self.data.shape[0])

    def verify_plan_digest(self) -> None:
        """Verify CPU provenance tensor shapes, bounds, and Blake2b ``plan_digest``."""
        expected_b = self.batch_size
        for name, tensor in (
            ("shard_ids", self.shard_ids),
            ("row_ids", self.row_ids),
            ("local_row_ids", self.local_row_ids),
            ("crop_offsets", self.crop_offsets),
        ):
            if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
                raise ValueError(
                    f"PrefetchedShardTensor.{name} must be a CPU Tensor for node_path={self.node_path!r}."
                )
            if tensor.dtype != torch.int64 or tensor.shape != (expected_b,):
                raise ValueError(
                    f"PrefetchedShardTensor.{name} must be int64[{(expected_b,)}] "
                    f"matching data batch_size={expected_b}, got dtype={tensor.dtype}, "
                    f"shape={tuple(tensor.shape)}."
                )
            if expected_b > 0 and bool((tensor < 0).any().item()):
                raise ValueError(
                    f"PrefetchedShardTensor.{name} contains negative indices."
                )
        for name, opt_tensor in (
            ("parent_trajectory_ids", self.parent_trajectory_ids),
            ("equation_family_ids", self.equation_family_ids),
        ):
            if opt_tensor is not None:
                if (
                    not isinstance(opt_tensor, torch.Tensor)
                    or opt_tensor.device.type != "cpu"
                    or opt_tensor.dtype != torch.int64
                    or opt_tensor.shape != (expected_b,)
                ):
                    raise ValueError(
                        f"PrefetchedShardTensor.{name} must be CPU int64[{(expected_b,)}]."
                    )
        computed = compute_plan_digest(
            manifest_sha256=self.manifest_sha256,
            node_path=self.node_path,
            row_ids=self.row_ids,
            crop_offsets=self.crop_offsets,
        )
        if computed != self.plan_digest:
            raise ValueError(
                f"PrefetchedShardTensor plan_digest mismatch for node_path={self.node_path!r}: "
                f"recorded={self.plan_digest}, computed={computed}."
            )

    def pin_memory(self) -> PrefetchedShardTensor:
        """Pin ``data`` in page-locked host memory when running on a CUDA-capable host."""
        if self.data.device.type == "cpu" and torch.cuda.is_available() and not self.data.is_pinned():
            pinned = self.data.pin_memory()
            return PrefetchedShardTensor(
                data=pinned,
                manifest_sha256=self.manifest_sha256,
                plan_digest=self.plan_digest,
                node_path=self.node_path,
                split=self.split,
                saw_text=self.saw_text,
                benchmark_tag=self.benchmark_tag,
                shard_ids=self.shard_ids,
                row_ids=self.row_ids,
                local_row_ids=self.local_row_ids,
                crop_offsets=self.crop_offsets,
                has_oracle=self.has_oracle,
                reuse_stats=dict(self.reuse_stats),
                min_history_len=self.min_history_len,
                parent_trajectory_ids=self.parent_trajectory_ids,
                equation_family_ids=self.equation_family_ids,
                is_sliced=self.is_sliced,
                parent_plan_digest=self.parent_plan_digest,
            )
        return self

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> PrefetchedShardTensor:
        """Transfer ``data`` to ``device`` while keeping provenance tensors on CPU."""
        target = torch.device(device)
        moved = self.data.to(device=target, non_blocking=non_blocking)
        return PrefetchedShardTensor(
            data=moved,
            manifest_sha256=self.manifest_sha256,
            plan_digest=self.plan_digest,
            node_path=self.node_path,
            split=self.split,
            saw_text=self.saw_text,
            benchmark_tag=self.benchmark_tag,
            shard_ids=self.shard_ids,
            row_ids=self.row_ids,
            local_row_ids=self.local_row_ids,
            crop_offsets=self.crop_offsets,
            has_oracle=self.has_oracle,
            reuse_stats=dict(self.reuse_stats),
            min_history_len=self.min_history_len,
            parent_trajectory_ids=self.parent_trajectory_ids,
            equation_family_ids=self.equation_family_ids,
            is_sliced=self.is_sliced,
            parent_plan_digest=self.parent_plan_digest,
        )

    def slice_batch(self, indices: torch.Tensor | slice) -> PrefetchedShardTensor:
        """Slice batch rows consistently across ``data`` and CPU provenance metadata."""
        if isinstance(indices, torch.Tensor):
            cpu_idx = indices.detach().to(device="cpu")
            data_idx = indices.to(device=self.data.device)
        else:
            cpu_idx = indices
            data_idx = indices
        sub_rows = self.row_ids[cpu_idx]
        sub_offs = self.crop_offsets[cpu_idx]
        parent_digest = self.parent_plan_digest or self.plan_digest
        sub_digest = compute_plan_digest(
            manifest_sha256=self.manifest_sha256,
            node_path=self.node_path,
            row_ids=sub_rows,
            crop_offsets=sub_offs,
        )
        return PrefetchedShardTensor(
            data=self.data[data_idx],
            manifest_sha256=self.manifest_sha256,
            plan_digest=sub_digest,
            node_path=self.node_path,
            split=self.split,
            saw_text=self.saw_text,
            benchmark_tag=self.benchmark_tag,
            shard_ids=self.shard_ids[cpu_idx],
            row_ids=sub_rows,
            local_row_ids=self.local_row_ids[cpu_idx],
            crop_offsets=sub_offs,
            has_oracle=self.has_oracle,
            reuse_stats=dict(self.reuse_stats),
            min_history_len=self.min_history_len,
            parent_trajectory_ids=(
                self.parent_trajectory_ids[cpu_idx]
                if self.parent_trajectory_ids is not None
                else None
            ),
            equation_family_ids=(
                self.equation_family_ids[cpu_idx]
                if self.equation_family_ids is not None
                else None
            ),
            is_sliced=True,
            parent_plan_digest=parent_digest,
        )


@dataclass(frozen=True)
class PrefetchedShardBatch:
    """Container returned by ``HybridShardPrefetchDataset`` for one training batch."""

    shards: dict[str, PrefetchedShardTensor]
    global_batch_id: int
    epoch: int
    rank: int
    world_size: int
    batch_size: int
    reuse_stats: dict[str, dict[str, int | None]]

    def __getitem__(self, key: str) -> PrefetchedShardTensor:
        return self.shards[key]

    def __contains__(self, key: object) -> bool:
        return key in self.shards

    def keys(self) -> Any:
        return self.shards.keys()

    def items(self) -> Any:
        return self.shards.items()

    def pin_memory(self) -> PrefetchedShardBatch:
        """Pin every shard tensor in page-locked host RAM (called in main/pin thread)."""
        return PrefetchedShardBatch(
            shards={key: val.pin_memory() for key, val in self.shards.items()},
            global_batch_id=self.global_batch_id,
            epoch=self.epoch,
            rank=self.rank,
            world_size=self.world_size,
            batch_size=self.batch_size,
            reuse_stats=dict(self.reuse_stats),
        )

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = True,
    ) -> PrefetchedShardBatch:
        """Transfer every shard tensor to ``device`` asynchronously when pinned."""
        return PrefetchedShardBatch(
            shards={
                key: val.to(device, non_blocking=non_blocking)
                for key, val in self.shards.items()
            },
            global_batch_id=self.global_batch_id,
            epoch=self.epoch,
            rank=self.rank,
            world_size=self.world_size,
            batch_size=self.batch_size,
            reuse_stats=dict(self.reuse_stats),
        )


class HybridShardPrefetchDataset(IterableDataset[PrefetchedShardBatch]):
    """Stage-2 host-I/O-only iterable dataset reading local NVMe shards into CPU tensors.

    Workers strictly perform CPU planning and POSIX file reads — zero CUDA calls
    and zero ``fork()``-with-BLAS hazards when paired with
    ``make_hybrid_dataloader(..., num_workers>0)`` (which enforces
    ``multiprocessing_context="spawn"`` and ``pin_memory=True`` in the main
    process's pin-memory thread).
    """

    def __init__(
        self,
        *,
        banks: Mapping[str, str | Path],
        node_total_lens: Mapping[str, int],
        batch_size: int,
        master_seed: int,
        max_batches: int | None,
        staging_dir: str | Path | None = None,
        verify_sha256: bool = True,
        expected_manifest_sha256: Mapping[str, str] | None = None,
        allowed_splits: tuple[str, ...] = ("train",),
        allow_saw_text: bool = False,
        forbid_benchmark: bool = True,
        epoch: int = 0,
        rank: int = 0,
        world_size: int = 1,
        start_batch_idx: int = 0,
        node_batch_sizes: Mapping[str, int] | None = None,
    ) -> None:
        if not banks:
            raise ValueError("HybridShardPrefetchDataset requires at least one bank.")
        self.batch_size = _require_int(batch_size, name="batch_size", minimum=1)
        self.master_seed = _require_int(master_seed, name="master_seed", minimum=0)
        if max_batches is not None:
            _require_int(max_batches, name="max_batches", minimum=1)
        self.max_batches = max_batches
        self.epoch = _require_int(epoch, name="epoch", minimum=0)
        self.world_size = _require_int(world_size, name="world_size", minimum=1)
        self.rank = _require_int(rank, name="rank", minimum=0)
        if self.rank >= self.world_size:
            raise ValueError(
                f"rank must satisfy 0 <= rank < world_size, got rank={self.rank}, "
                f"world_size={self.world_size}."
            )
        self.start_batch_idx = _require_int(start_batch_idx, name="start_batch_idx", minimum=0)
        if self.max_batches is not None and self.start_batch_idx >= self.max_batches:
            raise ValueError(
                f"start_batch_idx ({self.start_batch_idx}) must be < max_batches "
                f"({self.max_batches}) because max_batches is an exclusive per-rank end index."
            )
        self.allowed_splits = tuple(allowed_splits)
        self.allow_saw_text = bool(allow_saw_text)
        self.forbid_benchmark = bool(forbid_benchmark)

        resolved_banks: dict[str, str] = {}
        manifests: dict[str, ShardManifest] = {}
        total_lens: dict[str, int] = {}
        per_node_batch_sizes: dict[str, int] = {}
        expected_map = dict(expected_manifest_sha256 or {})

        for raw_node_path, raw_src in banks.items():
            node_path = _validate_node_path(raw_node_path)
            if node_path not in node_total_lens:
                raise ValueError(f"Missing node_total_lens entry for {node_path!r}.")
            node_len = _require_int(
                node_total_lens[node_path],
                name=f"node_total_lens[{node_path!r}]",
                minimum=1,
            )
            node_bs = (
                _require_int(
                    node_batch_sizes[node_path],
                    name=f"node_batch_sizes[{node_path!r}]",
                    minimum=1,
                )
                if node_batch_sizes is not None and node_path in node_batch_sizes
                else self.batch_size
            )
            src_path = Path(raw_src).resolve()
            if staging_dir is not None:
                dst_path = Path(staging_dir).resolve() / node_path
                local_path = stage_shard_bank_to_local(
                    src_path, dst_path, verify_sha256=verify_sha256, digest_addressed=True
                )
                # Manifest & files verified on stage; enforce allowlists without re-hashing twice.
                manifest = load_and_verify_manifest(
                    local_path,
                    verify_files=False,
                    allowed_splits=self.allowed_splits,
                    allow_saw_text=self.allow_saw_text,
                    forbid_benchmark=self.forbid_benchmark,
                    expected_manifest_sha256=expected_map.get(node_path),
                )
            else:
                local_path = src_path
                manifest = load_and_verify_manifest(
                    local_path,
                    verify_files=verify_sha256,
                    allowed_splits=self.allowed_splits,
                    allow_saw_text=self.allow_saw_text,
                    forbid_benchmark=self.forbid_benchmark,
                    expected_manifest_sha256=expected_map.get(node_path),
                )

            # Fail fast on impossible without-replacement DDP batch size at init time.
            HybridBatchPlanner(
                manifest=manifest,
                node_path=node_path,
                batch_size=node_bs,
                total_len=node_len,
                master_seed=self.master_seed,
                world_size=self.world_size,
                rank=self.rank,
            )
            resolved_banks[node_path] = str(local_path)
            manifests[node_path] = manifest
            total_lens[node_path] = node_len
            per_node_batch_sizes[node_path] = node_bs

        self.local_banks = resolved_banks
        self.manifests = manifests
        self.node_total_lens = total_lens
        self.node_batch_sizes = per_node_batch_sizes

    def __iter__(self) -> Iterator[PrefetchedShardBatch]:
        """Yield CPU ``PrefetchedShardBatch`` objects partitioned across rank & worker."""
        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        num_workers = 1 if worker_info is None else worker_info.num_workers

        # Lazily open readers & CPU planners inside each worker (pickling-safe, zero CUDA).
        readers: dict[str, ShardBankReader] = {}
        planners: dict[str, HybridBatchPlanner] = {}
        parent_tables: dict[str, torch.Tensor | None] = {}
        eq_tables: dict[str, torch.Tensor | None] = {}

        try:
            for node_path, local_dir in self.local_banks.items():
                manifest = self.manifests[node_path]
                reader = ShardBankReader(
                    local_dir,
                    manifest=manifest,
                    verify_files=False,
                    allowed_splits=self.allowed_splits,
                    allow_saw_text=self.allow_saw_text,
                    forbid_benchmark=self.forbid_benchmark,
                )
                readers[node_path] = reader
                parent_tables[node_path] = reader.read_companion_tensor("parent_trajectory_ids")
                eq_tables[node_path] = reader.read_companion_tensor("equation_family_ids")
                planners[node_path] = HybridBatchPlanner(
                    manifest=manifest,
                    node_path=node_path,
                    batch_size=self.node_batch_sizes[node_path],
                    total_len=self.node_total_lens[node_path],
                    master_seed=self.master_seed,
                    world_size=self.world_size,
                    rank=self.rank,
                )

            local_batch_idx = self.start_batch_idx + worker_id
            while self.max_batches is None or local_batch_idx < self.max_batches:
                global_batch_id = self.rank + local_batch_idx * self.world_size
                shards: dict[str, PrefetchedShardTensor] = {}
                reuse_map: dict[str, dict[str, int]] = {}
                for node_path, planner in planners.items():
                    manifest = self.manifests[node_path]
                    plan = planner.plan_batch(epoch=self.epoch, global_batch_id=global_batch_id)
                    data = readers[node_path].read_batch(
                        shard_ids=plan.shard_ids,
                        local_row_ids=plan.local_row_ids,
                        crop_offsets=plan.crop_offsets,
                        crop_len=self.node_total_lens[node_path],
                    )  # cpu float32[B_node, C_off, total_len]
                    parent_tbl = parent_tables[node_path]
                    eq_tbl = eq_tables[node_path]
                    stats = plan.reuse_stats()
                    reuse_map[node_path] = stats
                    shards[node_path] = PrefetchedShardTensor(
                        data=data,
                        manifest_sha256=manifest.manifest_sha256,
                        plan_digest=plan.plan_digest,
                        node_path=node_path,
                        split=manifest.split,
                        saw_text=manifest.saw_text,
                        benchmark_tag=manifest.benchmark_tag,
                        shard_ids=plan.shard_ids,
                        row_ids=plan.row_ids,
                        local_row_ids=plan.local_row_ids,
                        crop_offsets=plan.crop_offsets,
                        has_oracle=manifest.has_oracle,
                        reuse_stats=stats,
                        min_history_len=manifest.min_history_len,
                        parent_trajectory_ids=(
                            parent_tbl[plan.row_ids] if parent_tbl is not None else None
                        ),
                        equation_family_ids=(
                            eq_tbl[plan.row_ids] if eq_tbl is not None else None
                        ),
                    )
                yield PrefetchedShardBatch(
                    shards=shards,
                    global_batch_id=global_batch_id,
                    epoch=self.epoch,
                    rank=self.rank,
                    world_size=self.world_size,
                    batch_size=self.batch_size,
                    reuse_stats=reuse_map,
                )
                local_batch_idx += num_workers
        finally:
            for reader in readers.values():
                reader.close()


def make_hybrid_dataloader(
    dataset: HybridShardPrefetchDataset,
    *,
    num_workers: int = 2,
    prefetch_factor: int | None = 2,
    pin_memory: bool = True,
) -> DataLoader[PrefetchedShardBatch]:
    """Create a spawned host-I/O-only DataLoader yielding ``PrefetchedShardBatch``.

    Enforces ``multiprocessing_context="spawn"`` when ``num_workers > 0`` to
    prevent ``fork()``-with-BLAS/CUDA deadlocks, and keeps pinning strictly in
    the main process's pin-memory thread.
    """
    _require_int(num_workers, name="num_workers", minimum=0)
    use_pin = bool(pin_memory and torch.cuda.is_available())
    if num_workers == 0:
        return DataLoader(
            dataset,
            batch_size=None,
            num_workers=0,
            pin_memory=use_pin,
        )
    return DataLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        multiprocessing_context="spawn",
        prefetch_factor=prefetch_factor,
        pin_memory=use_pin,
        persistent_workers=False,
    )
