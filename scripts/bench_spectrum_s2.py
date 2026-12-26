"""Throughput and VRAM benchmark for Phase S2 acoustic & spectrogram pipelines."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import torch

from aiono import (
    SuperBatchPool,
    SynthPipeline,
    build_eval_acoustic_formants_pipeline,
    build_eval_spectrogram_patterns_pipeline,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_unpooled(
    pipe: SynthPipeline,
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
    pipe: SynthPipeline,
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


def _run_one(
    name: str,
    pipe: SynthPipeline,
    *,
    batch_size: int,
    steps: int,
    pool_steps: int,
    warmup: int,
    device: torch.device,
) -> dict[str, Any]:
    unpooled = _measure_unpooled(
        pipe, batch_size=batch_size, steps=steps, warmup=warmup, device=device
    )
    pooled = _measure_pooled(
        pipe,
        batch_size=batch_size,
        steps=steps,
        pool_steps=pool_steps,
        warmup=warmup,
        device=device,
    )
    return {
        "pipeline": name,
        "unpooled": unpooled,
        "pooled": pooled,
        "speedup": unpooled["ms_per_batch"] / pooled["ms_per_batch"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase S2 acoustic/STFT pipelines.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--pool-steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=4)
    args = parser.parse_args()

    device = torch.device(args.device)
    ac_pipe = build_eval_acoustic_formants_pipeline(seq_len=args.seq_len, with_reverb=True)
    sp_pipe = build_eval_spectrogram_patterns_pipeline(seq_len=args.seq_len, with_reverb=True)
    payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "benchmarks": [
            _run_one(
                "harmonic_acoustic_formants",
                ac_pipe,
                batch_size=args.batch_size,
                steps=args.steps,
                pool_steps=args.pool_steps,
                warmup=args.warmup,
                device=device,
            ),
            _run_one(
                "spectrogram_patterns",
                sp_pipe,
                batch_size=args.batch_size,
                steps=args.steps,
                pool_steps=args.pool_steps,
                warmup=args.warmup,
                device=device,
            ),
        ],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
