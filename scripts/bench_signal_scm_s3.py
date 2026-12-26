"""Throughput and VRAM benchmark for Phase S3 Signal-SCM & PFNEpisodeSampler."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import torch

from aiono import SuperBatchPool, build_pfn_episode_sampler, get_preset


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_unpooled(
    pipe: Any,
    *,
    batch_size: int,
    steps: int,
    warmup: int,
    device: torch.device,
) -> dict[str, Any]:
    for idx in range(warmup):
        obs = pipe(batch_size=batch_size, device=device, batch_seed=100 + idx)
        del obs
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for idx in range(steps):
        obs = pipe(batch_size=batch_size, device=device, batch_seed=2000 + idx)
        del obs
    _sync(device)
    elapsed = time.perf_counter() - t0
    peak_mib = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "mode": "unpooled",
        "pool_steps": 1,
        "batch_size": batch_size,
        "steps": steps,
        "elapsed_sec": elapsed,
        "ms_per_batch": 1000.0 * elapsed / steps,
        "samples_per_sec": (batch_size * steps) / elapsed,
        "peak_vram_mib": peak_mib,
    }


def _measure_pooled(
    pipe: Any,
    *,
    batch_size: int,
    steps: int,
    pool_steps: int,
    warmup: int,
    device: torch.device,
) -> dict[str, Any]:
    for obs in SuperBatchPool(
        pipeline=pipe,
        batch_size=batch_size,
        device=device,
        seed=200,
        pool_steps=pool_steps,
        max_batches=warmup,
        clone_slices=False,
    ):
        del obs
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    pool = SuperBatchPool(
        pipeline=pipe,
        batch_size=batch_size,
        device=device,
        seed=2000,
        pool_steps=pool_steps,
        max_batches=steps,
        clone_slices=False,
    )
    t0 = time.perf_counter()
    count = 0
    for obs in pool:
        del obs
        count += 1
    _sync(device)
    elapsed = time.perf_counter() - t0
    peak_mib = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "mode": f"super_batch_pool_k{pool_steps}",
        "pool_steps": pool_steps,
        "batch_size": batch_size,
        "steps": count,
        "elapsed_sec": elapsed,
        "ms_per_batch": 1000.0 * elapsed / max(1, count),
        "samples_per_sec": (batch_size * count) / elapsed,
        "peak_vram_mib": peak_mib,
    }


def _measure_pfn(
    *,
    seq_len: int,
    steps: int,
    warmup: int,
    device: torch.device,
) -> dict[str, Any]:
    sampler = build_pfn_episode_sampler(
        "foundational_pfn_in_context",
        seed=42,
        device=device,
        seq_len=seq_len,
        num_classes=4,
        context_shots_per_class=4,
        query_shots_per_class=4,
    )
    for idx in range(warmup):
        ep = sampler.sample_episode(episode_id=idx)
        del ep
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    total_shots = 0
    for idx in range(steps):
        ep = sampler.sample_episode(episode_id=1000 + idx)
        total_shots += int(ep.context_inputs.x.shape[0] + ep.query_inputs.x.shape[0])
        del ep
    _sync(device)
    elapsed = time.perf_counter() - t0
    peak_mib = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "mode": "pfn_episodes_4way_4ctx_4qry",
        "episodes": steps,
        "total_shots": total_shots,
        "elapsed_sec": elapsed,
        "ms_per_episode": 1000.0 * elapsed / steps,
        "episodes_per_sec": steps / elapsed,
        "shots_per_sec": total_shots / elapsed,
        "peak_vram_mib": peak_mib,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase S3 Signal-SCM & PFN.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--pool-steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--pfn-steps", type=int, default=16)
    args = parser.parse_args()

    device = torch.device(args.device)
    built = get_preset("foundational_signal_scm_streaming", seq_len=args.seq_len)
    unpooled = _measure_unpooled(
        built.pipeline,
        batch_size=args.batch_size,
        steps=args.steps,
        warmup=args.warmup,
        device=device,
    )
    pooled = _measure_pooled(
        built.pipeline,
        batch_size=args.batch_size,
        steps=args.steps,
        pool_steps=args.pool_steps,
        warmup=args.warmup,
        device=device,
    )
    pfn_bench = _measure_pfn(
        seq_len=args.seq_len,
        steps=args.pfn_steps,
        warmup=args.warmup,
        device=device,
    )
    payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "signal_scm_streaming": {
            "unpooled": unpooled,
            "pooled": pooled,
            "speedup": unpooled["ms_per_batch"] / pooled["ms_per_batch"],
        },
        "pfn_in_context": pfn_bench,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
