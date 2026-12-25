"""Isolated GPU ablation benchmark for Aionoscope v2.1 Phase 6A speedups.

Measures:
  - Step 1: validate_branch_isolation=False, schedule_mode="deterministic_quota"
  - Step 2: individual & combined pack_kernels, pack_distributions, pack_families
            across small and large batch sizes (B in {16, 32, 64, 256}),
            C in {4, 12}, L in {512, 2048}
  - Step 3: SuperBatchPool (pool_steps in {4, 6, 8}) reporting amortized ms/batch,
            refill-step p50/p95 ms, throughput (series/sec), and peak VRAM
  - Step 4: CovariateEffectsNode(edge_chunk_size in {None, 2, 4}) on dense
            C_tgt=4, G=8, L=2048, hybrid balanced pooled arm, and CUDA
            uninterrupted-vs-resumed exact replay check.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from aiono import (
    ChannelContract,
    CovariateEffectsNode,
    HybridShardPrefetchDataset,
    LinkedDriversNode,
    ProcessState,
    SuperBatchPool,
    build_hybrid_multivariate_pipeline,
    build_v21_fast_pipeline,
)
from aiono.datasets.hybrid import PrefetchedShardBatch
from aiono.offline import build_chaotic_ode_bank

DEFAULT_ROLES_6 = (
    "genuine_driver",
    "genuine_driver",
    "confounded_proxy",
    "consequence",
    "indirect_cause",
    "independent_decoy",
)
ROLES_2 = ("genuine_driver", "independent_decoy")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_mem(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _shape_roles(channels: int) -> tuple[int, tuple[str, ...]]:
    if channels == 4:
        return 2, ROLES_2
    if channels == 12:
        return 6, DEFAULT_ROLES_6
    raise ValueError(f"Unsupported benchmark channel count {channels}; expected 4 or 12.")


def _bench_pipeline_step(
    *,
    label: str,
    device: torch.device,
    batch_size: int,
    channels: int,
    seq_len: int,
    history_len: int,
    warmup_steps: int,
    timed_steps: int,
    pipeline_kwargs: dict[str, Any],
) -> dict[str, Any]:
    num_targets, roles = _shape_roles(channels)
    pipe = build_v21_fast_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=num_targets,
        roles=roles,
        p_future_cut=0.5,
        permute_channels=True,
        **pipeline_kwargs,
    ).to(device)
    try:
        _reset_mem(device)
        for idx in range(warmup_steps):
            warm_out = pipe(batch_size=batch_size, device=device, batch_seed=1000 + idx)
            del warm_out
        gc.collect()
        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        latencies_ms: list[float] = []
        for idx in range(timed_steps):
            _sync(device)
            t0 = time.perf_counter()
            out = pipe(batch_size=batch_size, device=device, batch_seed=2000 + idx)
            _sync(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            del out

        mean_ms = statistics.fmean(latencies_ms)
        return {
            "label": label,
            "status": "ok",
            "batch_size": batch_size,
            "channels": channels,
            "seq_len": seq_len,
            "history_len": history_len,
            "pool_steps": 1,
            "mean_ms_per_batch": round(mean_ms, 3),
            "p50_ms": round(_percentile(latencies_ms, 50.0), 3),
            "p95_ms": round(_percentile(latencies_ms, 95.0), 3),
            "throughput_series_per_sec": round((batch_size * channels) / (mean_ms / 1000.0), 1),
            "peak_vram_mb": round(_peak_vram_mb(device), 1),
            "flags": pipeline_kwargs,
        }
    except torch.OutOfMemoryError as exc:
        _reset_mem(device)
        return {
            "label": label,
            "status": "oom",
            "batch_size": batch_size,
            "channels": channels,
            "seq_len": seq_len,
            "history_len": history_len,
            "pool_steps": 1,
            "error": str(exc),
            "flags": pipeline_kwargs,
        }


def _bench_pool(
    *,
    label: str,
    device: torch.device,
    batch_size: int,
    channels: int,
    seq_len: int,
    history_len: int,
    pool_steps: int,
    warmup_pools: int,
    timed_pools: int,
    pipeline_kwargs: dict[str, Any],
) -> dict[str, Any]:
    num_targets, roles = _shape_roles(channels)
    pipe = build_v21_fast_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=num_targets,
        roles=roles,
        p_future_cut=0.5,
        permute_channels=True,
        **pipeline_kwargs,
    ).to(device)
    try:
        _reset_mem(device)
        warm_ds = SuperBatchPool(
            pipeline=pipe,
            batch_size=batch_size,
            pool_steps=pool_steps,
            device=device,
            seed=9001,
            max_batches=warmup_pools * pool_steps,
        )
        for warm_item in warm_ds:
            del warm_item
        del warm_ds
        gc.collect()
        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        total_batches = timed_pools * pool_steps
        ds = SuperBatchPool(
            pipeline=pipe,
            batch_size=batch_size,
            pool_steps=pool_steps,
            device=device,
            seed=9002,
            max_batches=total_batches,
        )
        it = iter(ds)
        refill_ms: list[float] = []
        slice_ms: list[float] = []
        _sync(device)
        wall_start = time.perf_counter()
        for step_idx in range(total_batches):
            _sync(device)
            t0 = time.perf_counter()
            item = next(it)
            _sync(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if step_idx % pool_steps == 0:
                refill_ms.append(dt_ms)
            else:
                slice_ms.append(dt_ms)
            del item
        _sync(device)
        total_ms = (time.perf_counter() - wall_start) * 1000.0
        amort_ms = total_ms / float(total_batches)
        return {
            "label": label,
            "status": "ok",
            "batch_size": batch_size,
            "channels": channels,
            "seq_len": seq_len,
            "history_len": history_len,
            "pool_steps": pool_steps,
            "timed_pools": timed_pools,
            "mean_ms_per_batch": round(amort_ms, 3),
            "refill_p50_ms": round(_percentile(refill_ms, 50.0), 3),
            "refill_p95_ms": round(_percentile(refill_ms, 95.0), 3),
            "slice_mean_ms": round(statistics.fmean(slice_ms), 3) if slice_ms else 0.0,
            "throughput_series_per_sec": round((batch_size * channels) / (amort_ms / 1000.0), 1),
            "peak_vram_mb": round(_peak_vram_mb(device), 1),
            "flags": pipeline_kwargs,
        }
    except torch.OutOfMemoryError as exc:
        _reset_mem(device)
        return {
            "label": label,
            "status": "oom",
            "batch_size": batch_size,
            "channels": channels,
            "seq_len": seq_len,
            "history_len": history_len,
            "pool_steps": pool_steps,
            "error": str(exc),
            "flags": pipeline_kwargs,
        }


def _bench_edge_chunking(
    *,
    device: torch.device,
    batch_size: int,
    seq_len: int,
    history_len: int,
    num_targets: int,
    num_genuine: int,
    chunk_sizes: tuple[int | None, ...],
    warmup: int,
    iters: int,
) -> list[dict[str, Any]]:
    total_len = history_len + seq_len
    roles = tuple(["genuine_driver"] * num_genuine)
    ld = LinkedDriversNode(
        seq_len=seq_len,
        history_len=history_len,
        roles=roles,
        origin_frac_range=(0.5, 0.5),
        pack_families=True,
    ).to(device)
    targets = torch.randn(
        (batch_size, num_targets, total_len),
        device=device,
        generator=torch.Generator(device=device).manual_seed(42),
    )
    tgt_contract = ChannelContract.default_univariate(
        batch_size, num_targets, total_len, device
    ).replace(
        origin=torch.full(
            (batch_size,), history_len + seq_len // 2, dtype=torch.int64, device=device
        )
    )
    base_state = ld(
        ProcessState(
            batch_size=batch_size,
            device=device,
            data={"latent": targets, "channel_contract": tgt_contract},
            y={},
            meta={"origin_sampled": True, "_rng_owned_by_graph": True},
        ),
        rng=torch.Generator(device=device).manual_seed(77),
    )
    ref_out: torch.Tensor | None = None
    results: list[dict[str, Any]] = []

    for chunk_size in chunk_sizes:
        node = CovariateEffectsNode(
            history_len=history_len,
            edge_prob=1.0,
            edge_chunk_size=chunk_size,
        ).to(device)
        try:
            _reset_mem(device)
            for idx in range(warmup):
                st = ProcessState(
                    batch_size=batch_size,
                    device=device,
                    data=dict(base_state.data),
                    y=dict(base_state.y),
                    meta=dict(base_state.meta),
                )
                warm_out = node(st, rng=torch.Generator(device=device).manual_seed(500 + idx))
                del warm_out
            gc.collect()
            _sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            times_ms: list[float] = []
            last_out_cpu: torch.Tensor | None = None
            for idx in range(iters):
                st = ProcessState(
                    batch_size=batch_size,
                    device=device,
                    data=dict(base_state.data),
                    y=dict(base_state.y),
                    meta=dict(base_state.meta),
                )
                _sync(device)
                t0 = time.perf_counter()
                out = node(st, rng=torch.Generator(device=device).manual_seed(600))
                _sync(device)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                if idx == iters - 1:
                    last_out_cpu = out.data["latent"].detach().cpu().clone()
                del out

            peak_mb = _peak_vram_mb(device)
            assert last_out_cpu is not None
            if chunk_size is None:
                ref_out = last_out_cpu
                max_diff = 0.0
            else:
                assert ref_out is not None
                diff_t = (last_out_cpu - ref_out).abs()
                if not bool(torch.isfinite(diff_t).all().item()):
                    raise AssertionError(
                        f"Non-finite edge-chunk diff for chunk_size={chunk_size}."
                    )
                max_diff = float(diff_t.max().item())

            results.append(
                {
                    "status": "ok",
                    "batch_size": batch_size,
                    "num_targets": num_targets,
                    "num_genuine": num_genuine,
                    "seq_len": seq_len,
                    "history_len": history_len,
                    "edge_chunk_size": chunk_size,
                    "mean_ms": round(statistics.fmean(times_ms), 3),
                    "p95_ms": round(_percentile(times_ms, 95.0), 3),
                    "peak_vram_mb": round(peak_mb, 1),
                    "max_abs_diff_vs_unchunked": max_diff,
                }
            )
            del last_out_cpu
        except torch.OutOfMemoryError as exc:
            _reset_mem(device)
            results.append(
                {
                    "status": "oom",
                    "batch_size": batch_size,
                    "num_targets": num_targets,
                    "num_genuine": num_genuine,
                    "seq_len": seq_len,
                    "history_len": history_len,
                    "edge_chunk_size": chunk_size,
                    "error": str(exc),
                }
            )
    return results


def _bench_hybrid_and_resume(
    *,
    device: torch.device,
    batch_size: int,
    pool_steps: int,
    seq_len: int,
    history_len: int,
    channels: int,
    timed_pools: int,
) -> dict[str, Any]:
    total_len = history_len + seq_len
    pool_batch_size = batch_size * pool_steps
    pool_offline = pool_batch_size // 2
    with tempfile.TemporaryDirectory() as tmp:
        ode_dir = Path(tmp) / "ode"
        m_ode = build_chaotic_ode_bank(
            ode_dir,
            split="train",
            num_trajectories=max(256, pool_offline * 2),
            channels=channels,
            total_len=total_len,
            min_history_len=history_len,
            burn_in=40,
            device=device,
            master_seed=303,
        )
        prefetch = HybridShardPrefetchDataset(
            banks={"offline": ode_dir},
            node_total_lens={"offline": total_len},
            batch_size=pool_batch_size,
            node_batch_sizes={"offline": pool_offline},
            master_seed=404,
            max_batches=timed_pools + 2,
        )
        host_batches: dict[int, PrefetchedShardBatch] = {
            item.global_batch_id: item for item in prefetch
        }

        hyb_pipe = build_hybrid_multivariate_pipeline(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            offline_node_path="offline",
            offline_expected_manifest_sha256=m_ode.manifest_sha256,
            online_weight=0.5,
            offline_weight=0.5,
            balanced_offline_fraction=0.5,
            with_coupling=True,
            with_covariates=True,
            p_future_cut=0.5,
            schedule_mode="deterministic_quota",
            validate_branch_isolation=False,
            pack_kernels=False,
            pack_distributions=False,
            pack_families=False,
        ).to(device)

        def _provider(ep: int, gpid: int, _pbs: int) -> PrefetchedShardBatch:
            if ep != 0:
                raise ValueError(f"Unexpected benchmark epoch={ep}; expected 0.")
            return host_batches[gpid].to(device, non_blocking=False)

        # Measure unpooled hybrid baseline (pool_steps=1) for direct comparison.
        unpooled_prefetch = HybridShardPrefetchDataset(
            banks={"offline": ode_dir},
            node_total_lens={"offline": total_len},
            batch_size=batch_size,
            node_batch_sizes={"offline": batch_size // 2},
            master_seed=405,
            max_batches=2 + pool_steps,
        )
        unpooled_host: dict[int, PrefetchedShardBatch] = {
            item.global_batch_id: item for item in unpooled_prefetch
        }

        def _unpooled_provider(ep: int, gpid: int, _pbs: int) -> PrefetchedShardBatch:
            if ep != 0:
                raise ValueError(f"Unexpected unpooled benchmark epoch={ep}; expected 0.")
            return unpooled_host[gpid].to(device, non_blocking=False)

        _reset_mem(device)
        for warm_item in SuperBatchPool(
            pipeline=hyb_pipe,
            batch_size=batch_size,
            pool_steps=1,
            device=device,
            seed=405,
            max_batches=2,
            preloaded_shards_provider=_unpooled_provider,
        ):
            del warm_item
        gc.collect()
        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        unpooled_times_ms: list[float] = []
        unpooled_it = iter(
            SuperBatchPool(
                pipeline=hyb_pipe,
                batch_size=batch_size,
                pool_steps=1,
                device=device,
                seed=405,
                max_batches=pool_steps,
                preloaded_shards_provider=_unpooled_provider,
            )
        )
        for _ in range(pool_steps):
            _sync(device)
            t0 = time.perf_counter()
            item = next(unpooled_it)
            _sync(device)
            unpooled_times_ms.append((time.perf_counter() - t0) * 1000.0)
            del item
        del unpooled_it
        unpooled_mean_ms = statistics.fmean(unpooled_times_ms)
        unpooled_peak_mb = _peak_vram_mb(device)
        gc.collect()

        # Warm up at least 2 full pools before measuring pooled hybrid latency & VRAM.
        _reset_mem(device)
        for warm_item in SuperBatchPool(
            pipeline=hyb_pipe,
            batch_size=batch_size,
            pool_steps=pool_steps,
            device=device,
            seed=404,
            max_batches=2 * pool_steps,
            preloaded_shards_provider=_provider,
        ):
            del warm_item
        gc.collect()
        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        total_batches = timed_pools * pool_steps
        ds = SuperBatchPool(
            pipeline=hyb_pipe,
            batch_size=batch_size,
            pool_steps=pool_steps,
            device=device,
            seed=404,
            max_batches=total_batches,
            preloaded_shards_provider=_provider,
        )
        it = iter(ds)
        refill_ms: list[float] = []
        slice_ms: list[float] = []
        _sync(device)
        t_start = time.perf_counter()
        for step_idx in range(total_batches):
            _sync(device)
            t0 = time.perf_counter()
            item = next(it)
            _sync(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if step_idx % pool_steps == 0:
                refill_ms.append(dt_ms)
            else:
                slice_ms.append(dt_ms)
            del item
        _sync(device)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        amort_ms = total_ms / float(total_batches)
        hyb_peak_mb = _peak_vram_mb(device)

        # Uninterrupted vs mid-pool resumed exact replay verification across all views & provenance.
        full_batches = list(
            SuperBatchPool(
                pipeline=hyb_pipe,
                batch_size=batch_size,
                pool_steps=pool_steps,
                device=device,
                seed=404,
                max_batches=2 * pool_steps,
                preloaded_shards_provider=_provider,
            )
        )
        resumed_diffs: dict[str, float] = {}
        for start_idx in (0, max(1, pool_steps - 1), pool_steps + 1):
            if start_idx >= len(full_batches):
                continue
            resumed = list(
                SuperBatchPool(
                    pipeline=hyb_pipe,
                    batch_size=batch_size,
                    pool_steps=pool_steps,
                    device=device,
                    seed=404,
                    max_batches=2 * pool_steps,
                    start_batch_idx=start_idx,
                    preloaded_shards_provider=_provider,
                )
            )
            max_diff = 0.0
            for offset, r_item in enumerate(resumed):
                u_item = full_batches[start_idx + offset]
                assert set(r_item.keys()) == set(u_item.keys()), "View key mismatch on resume."
                for view_name in sorted(u_item.keys()):
                    r_obs = r_item[view_name]
                    u_obs = u_item[view_name]
                    if not (
                        bool(torch.isfinite(r_obs.x).all().item())
                        and bool(torch.isfinite(u_obs.x).all().item())
                    ):
                        raise AssertionError(f"Non-finite x on resume ({view_name}, start={start_idx}).")
                    diff = float((r_obs.x - u_obs.x).abs().max().item())
                    if not math.isfinite(diff):
                        raise AssertionError(f"Non-finite diff on resume ({view_name}).")
                    max_diff = max(max_diff, diff)
                    assert diff == 0.0, f"Resume x mismatch ({view_name}, start={start_idx}): {diff}"
                    assert set(r_obs.y.keys()) == set(u_obs.y.keys()), "Label key mismatch on resume."
                    for y_key in u_obs.y:
                        assert torch.equal(r_obs.y[y_key], u_obs.y[y_key]), (
                            f"Resume label mismatch ({view_name}.{y_key}, start={start_idx})."
                        )
                    assert (r_obs.contract is None) == (u_obs.contract is None)
                    if r_obs.contract is not None and u_obs.contract is not None:
                        for c_field in (
                            "channel_mask",
                            "target_mask",
                            "known_future_mask",
                            "is_binary",
                            "is_categorical",
                            "obs_mask",
                            "origin",
                            "future_cutoff",
                        ):
                            assert torch.equal(
                                getattr(r_obs.contract, c_field),
                                getattr(u_obs.contract, c_field),
                            ), f"Resume contract.{c_field} mismatch ({view_name}, start={start_idx})."
                    if "views" in u_obs.meta:
                        for r_vm, u_vm in zip(r_obs.meta["views"], u_obs.meta["views"], strict=True):
                            if r_vm.get("view") == "VariatePermutationView":
                                assert torch.equal(r_vm["perm"], u_vm["perm"])
                                assert torch.equal(r_vm["inv_perm"], u_vm["inv_perm"])
                    r_proc = r_obs.meta.get("process", {})
                    u_proc = u_obs.meta.get("process", {})
                    r_sp = r_proc.get("shard_provenance", {})
                    u_sp = u_proc.get("shard_provenance", {})
                    assert set(r_sp.keys()) == set(u_sp.keys()), "Shard provenance keys mismatch."
                    for sp_key in u_sp:
                        assert r_sp[sp_key]["plan_digest"] == u_sp[sp_key]["plan_digest"], (
                            f"Resume plan_digest mismatch ({sp_key}, start={start_idx})."
                        )
            resumed_diffs[str(start_idx)] = max_diff

        return {
            "status": "ok",
            "batch_size": batch_size,
            "pool_steps": pool_steps,
            "channels": channels,
            "seq_len": seq_len,
            "unpooled_mean_ms_per_batch": round(unpooled_mean_ms, 3),
            "unpooled_peak_vram_mb": round(unpooled_peak_mb, 1),
            "mean_ms_per_batch": round(amort_ms, 3),
            "refill_p50_ms": round(_percentile(refill_ms, 50.0), 3),
            "refill_p95_ms": round(_percentile(refill_ms, 95.0), 3),
            "slice_mean_ms": round(statistics.fmean(slice_ms), 3) if slice_ms else 0.0,
            "peak_vram_mb": round(hyb_peak_mb, 1),
            "resume_max_abs_diff": resumed_diffs,
        }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Aionoscope v2.1 Phase 6A GPU speedups.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--quick", action="store_true", help="Run a tiny CPU-safe smoke matrix.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = torch.device(args.device)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    vram_total_gb = (
        round(torch.cuda.get_device_properties(device).total_memory / (1024.0**3), 2)
        if device.type == "cuda"
        else 0.0
    )

    header = {
        "device": str(device),
        "gpu_name": gpu_name,
        "vram_total_gb": vram_total_gb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "quick": bool(args.quick),
    }
    print(json.dumps(header, indent=2))

    if args.quick:
        step_warmup, step_timed = 1, 2
        pool_warmup, pool_timed = 1, 2
        ablation_shapes = [(16, 12, 128)]
        pool_steps_list = [4]
        chunk_bs = 8
        chunk_seq = 128
        hyb_bs = 8
        hyb_seq = 128
        hyb_hist = 32
        hist_len = 32
    else:
        step_warmup, step_timed = 3, 10
        pool_warmup, pool_timed = 2, 4
        ablation_shapes = [
            (256, 12, 512),
            (64, 12, 512),
            (32, 12, 512),
            (16, 12, 512),
            (256, 4, 512),
            (64, 12, 2048),
        ]
        pool_steps_list = [4, 6, 8]
        chunk_bs = 64
        chunk_seq = 2048
        hyb_bs = 64
        hyb_seq = 512
        hyb_hist = 128
        hist_len = 128

    baseline_flags = {
        "schedule_mode": "multinomial",
        "validate_branch_isolation": True,
        "pack_kernels": False,
        "pack_distributions": False,
        "pack_families": False,
    }
    configs: list[tuple[str, dict[str, Any]]] = [
        ("baseline", dict(baseline_flags)),
        ("step1a_narrow_isolation", {**baseline_flags, "validate_branch_isolation": False}),
        (
            "step1b_quota",
            {
                **baseline_flags,
                "validate_branch_isolation": False,
                "schedule_mode": "deterministic_quota",
            },
        ),
        (
            "step2_pack_kernels",
            {
                **baseline_flags,
                "validate_branch_isolation": False,
                "schedule_mode": "deterministic_quota",
                "pack_kernels": True,
            },
        ),
        (
            "step2_pack_distributions",
            {
                **baseline_flags,
                "validate_branch_isolation": False,
                "schedule_mode": "deterministic_quota",
                "pack_distributions": True,
            },
        ),
        (
            "step2_pack_families",
            {
                **baseline_flags,
                "validate_branch_isolation": False,
                "schedule_mode": "deterministic_quota",
                "pack_families": True,
            },
        ),
        (
            "step2_pack_all",
            {
                **baseline_flags,
                "validate_branch_isolation": False,
                "schedule_mode": "deterministic_quota",
                "pack_kernels": True,
                "pack_distributions": True,
                "pack_families": True,
            },
        ),
    ]

    print(
        f"Running representative 6-shape subset of (B in {{16,32,64,256}}, C in {{4,12}}, "
        f"L in {{512,2048}}): {ablation_shapes}"
    )
    ablation_rows: list[dict[str, Any]] = []
    for batch_size, channels, seq_len in ablation_shapes:
        for label, flags in configs:
            row = _bench_pipeline_step(
                label=label,
                device=device,
                batch_size=batch_size,
                channels=channels,
                seq_len=seq_len,
                history_len=hist_len,
                warmup_steps=step_warmup,
                timed_steps=step_timed,
                pipeline_kwargs=flags,
            )
            ablation_rows.append(row)
            print(
                f"[ABL] B={batch_size} C={channels} L={seq_len} {label:25s} "
                f"status={row['status']} mean={row.get('mean_ms_per_batch')}ms "
                f"vram={row.get('peak_vram_mb')}MB"
            )

    pool_flags = {
        "schedule_mode": "deterministic_quota",
        "validate_branch_isolation": False,
        "pack_kernels": False,
        "pack_distributions": False,
        "pack_families": False,
    }
    pool_shapes = [(16, 12, 128)] if args.quick else [(256, 12, 512), (64, 12, 2048)]
    pool_rows: list[dict[str, Any]] = []
    for batch_size, channels, seq_len in pool_shapes:
        for p_steps in pool_steps_list:
            row = _bench_pool(
                label=f"pool_k{p_steps}",
                device=device,
                batch_size=batch_size,
                channels=channels,
                seq_len=seq_len,
                history_len=hist_len,
                pool_steps=p_steps,
                warmup_pools=pool_warmup,
                timed_pools=pool_timed,
                pipeline_kwargs=pool_flags,
            )
            pool_rows.append(row)
            print(
                f"[POOL] B={batch_size} C={channels} L={seq_len} k={p_steps} "
                f"status={row['status']} amort={row.get('mean_ms_per_batch')}ms "
                f"refill_p50={row.get('refill_p50_ms')}ms refill_p95={row.get('refill_p95_ms')}ms "
                f"vram={row.get('peak_vram_mb')}MB"
            )

    chunk_rows = _bench_edge_chunking(
        device=device,
        batch_size=chunk_bs,
        seq_len=chunk_seq,
        history_len=hist_len,
        num_targets=4,
        num_genuine=8,
        chunk_sizes=(None, 2, 4),
        warmup=1 if args.quick else 2,
        iters=2 if args.quick else 6,
    )
    for row in chunk_rows:
        print(
            f"[CHUNK] B={chunk_bs} G=8 L={chunk_seq} chunk={row['edge_chunk_size']} "
            f"status={row['status']} mean={row.get('mean_ms')}ms "
            f"vram={row.get('peak_vram_mb')}MB diff={row.get('max_abs_diff_vs_unchunked')}"
        )

    hybrid_result = _bench_hybrid_and_resume(
        device=device,
        batch_size=hyb_bs,
        pool_steps=4,
        seq_len=hyb_seq,
        history_len=hyb_hist,
        channels=4,
        timed_pools=1 if args.quick else 2,
    )
    print(f"[HYBRID+RESUME] {json.dumps(hybrid_result)}")

    payload = {
        "env": header,
        "ablation": ablation_rows,
        "pooling": pool_rows,
        "edge_chunking": chunk_rows,
        "hybrid_and_resume": hybrid_result,
    }
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
