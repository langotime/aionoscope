"""Throughput and VRAM benchmark for Phase S1 RF pipeline (unpooled vs SuperBatchPool k=8)."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import torch

from aiono import (
    ComplexPowerNormalizeView,
    DenseLatentView,
    HistoryCropNode,
    ProcessGraph,
    RFChannelView,
    RFModulationNode,
    RFMultipathNode,
    SuperBatchPool,
    SynthPipeline,
    VariatePermutationView,
    ViewChain,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _build_pipeline(*, seq_len: int, history_len: int, num_emitters: tuple[int, int]) -> SynthPipeline:
    return SynthPipeline(
        process=ProcessGraph(
            name="rf_s1_bench",
            graph=[
                RFModulationNode(
                    seq_len=seq_len,
                    history_len=history_len,
                    num_emitters_range=num_emitters,
                    samples_per_symbol_range=(4, 8),
                    rrc_span_symbols=6,
                ),
                RFMultipathNode(history_len=history_len, num_taps=9, k_factor_db_range=(0.0, 6.0)),
                HistoryCropNode(history_len=history_len),
            ],
            outputs={"latent", "channel_contract", "events"},
        ),
        views={
            "iq": ViewChain(
                DenseLatentView(),
                RFChannelView(
                    representation="iq",
                    cfo_range=(-0.03, 0.03),
                    phase_noise_std_range=(0.0, 0.01),
                    iq_gain_imbalance_db_range=(-0.5, 0.5),
                    iq_phase_imbalance_rad_range=(-0.05, 0.05),
                    rapp_smoothness=2.0,
                    jammer_prob=0.25,
                ),
                ComplexPowerNormalizeView(),
                VariatePermutationView(block_size=2),
            )
        },
    )


def _measure_unpooled(
    pipe: SynthPipeline,
    *,
    batch_size: int,
    steps: int,
    warmup: int,
    device: torch.device,
) -> dict[str, Any]:
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}.")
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
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}.")
    warmup_pool = SuperBatchPool(
        pipeline=pipe,
        batch_size=batch_size,
        device=device,
        seed=200,
        pool_steps=pool_steps,
        max_batches=warmup,
        clone_slices=False,
    )
    for obs in warmup_pool:
        del obs
    del warmup_pool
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase S1 RF pipeline.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--history-len", type=int, default=64)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--pool-steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=4)
    args = parser.parse_args()

    device = torch.device(args.device)
    pipe = _build_pipeline(
        seq_len=args.seq_len,
        history_len=args.history_len,
        num_emitters=(1, 3),
    )
    unpooled = _measure_unpooled(
        pipe, batch_size=args.batch_size, steps=args.steps, warmup=args.warmup, device=device
    )
    pooled = _measure_pooled(
        pipe,
        batch_size=args.batch_size,
        steps=args.steps,
        pool_steps=args.pool_steps,
        warmup=args.warmup,
        device=device,
    )
    payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "seq_len": args.seq_len,
        "history_len": args.history_len,
        "batch_size": args.batch_size,
        "unpooled": unpooled,
        "pooled": pooled,
        "speedup": unpooled["ms_per_batch"] / pooled["ms_per_batch"],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
