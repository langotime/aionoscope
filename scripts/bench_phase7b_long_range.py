"""Phase 7B CUDA benchmark for LongRangePrecedentNode and downstream stages at L=65k..1M.

Measures synchronized wall-clock latency (ms) and peak allocated VRAM (MiB)
per stage after warm-up (reporting cached Observation+ModelInput baseline VRAM
separately for isolated adapter/supervision stages):
  1. LongRangePrecedentNode standalone (float32 & bfloat16)
  2. Full pipeline (DenseLatentView + FutureCutoffView + VariatePermutationView) + ModelInput
  3. Isolated to_grouped_forecast_batch(context_len=8192, norm_scope="none") + extract_grouped_supervision
  4. Isolated to_grouped_forecast_batch(context_len=L-horizon, norm_scope="none") vs norm_scope="history"
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import gc
import json
import time
from typing import Any

import torch

from aiono import (
    DenseLatentView,
    FutureCutoffView,
    LongRangePrecedentNode,
    ModelInput,
    ProcessGraph,
    SynthPipeline,
    VariatePermutationView,
    ViewChain,
    extract_grouped_supervision,
    to_grouped_forecast_batch,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_stage(
    device: torch.device,
    fn: Callable[[], Any],
    *,
    warmup: int = 1,
    iters: int = 3,
) -> dict[str, float]:
    for _ in range(warmup):
        out = fn()
        _sync(device)
        del out
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    times_ms: list[float] = []
    peak_mib = 0.0
    for _ in range(iters):
        _sync(device)
        t0 = time.perf_counter()
        out = fn()
        _sync(device)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
        if device.type == "cuda":
            peak_mib = max(
                peak_mib,
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0),
            )
        del out
    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    return {"median_ms": round(median_ms, 3), "peak_vram_mib": round(peak_mib, 2)}


def run_benchmark(
    *,
    seq_lens: list[int],
    batch_size: int,
    horizon: int,
    chunk_size: int,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict[str, Any]:
    gpu_name = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    )
    results: list[dict[str, Any]] = []

    for seq_len in seq_lens:
        for dtype_name, dtype in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
            node = LongRangePrecedentNode(
                seq_len=seq_len,
                horizon=horizon,
                num_targets=2,
                num_genuine_precedents=2,
                num_distractor_precedents=2,
                chunk_size=chunk_size,
                distance_range=(100, min(seq_len - 64, 1_000_000)),
                width_range=(1, 64),
                extra_hist_events_range=(0, 2),
                output_dtype=dtype,
            )
            process = ProcessGraph(
                name="BenchLR7B",
                outputs={"latent", "channel_contract"},
                graph=node,
            )
            pipeline = SynthPipeline(
                process=process,
                views={
                    "clean": ViewChain(
                        DenseLatentView(),
                        FutureCutoffView(p_future_cut=0.5),
                        VariatePermutationView(share_across_views=True),
                    )
                },
            )

            # Stage 1: Generator standalone.
            s1 = _measure_stage(
                device,
                lambda: process(
                    batch_size=batch_size,
                    device=device,
                    rng=torch.Generator(device=device).manual_seed(101),
                ),
                warmup=warmup,
                iters=iters,
            )

            # Stage 2: Full pipeline + ModelInput.from_observation.
            def _run_s2() -> ModelInput:
                obs = pipeline(
                    batch_size=batch_size,
                    device=device,
                    rng=torch.Generator(device=device).manual_seed(101),
                )["clean"]
                return ModelInput.from_observation(obs)

            s2 = _measure_stage(device, _run_s2, warmup=warmup, iters=iters)

            # Pre-generate once for isolated adapter & supervision timing.
            obs_cached = pipeline(
                batch_size=batch_size,
                device=device,
                rng=torch.Generator(device=device).manual_seed(101),
            )["clean"]
            mi_cached = ModelInput.from_observation(obs_cached)
            _sync(device)
            cached_base_mib = (
                round(float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0), 2)
                if device.type == "cuda"
                else 0.0
            )

            # Stage 3: Bounded context=8192, norm_scope="none" + extract_grouped_supervision.
            ctx_bounded = min(8192, seq_len - horizon)

            def _run_s3() -> Any:
                gb = to_grouped_forecast_batch(
                    mi_cached,
                    context_len=ctx_bounded,
                    horizon=horizon,
                    norm_scope="none",
                    use_arcsinh=False,
                )
                return extract_grouped_supervision(obs_cached, gb)

            s3 = _measure_stage(device, _run_s3, warmup=warmup, iters=iters)

            # Stage 4a: Full context L - horizon, norm_scope="none".
            full_ctx = seq_len - horizon

            def _run_s4_none() -> Any:
                return to_grouped_forecast_batch(
                    mi_cached,
                    context_len=full_ctx,
                    horizon=horizon,
                    norm_scope="none",
                    use_arcsinh=False,
                )

            s4_none = _measure_stage(device, _run_s4_none, warmup=warmup, iters=iters)

            # Stage 4b: Full context L - horizon, norm_scope="history" (fp64 normalization overhead).
            def _run_s4_hist() -> Any:
                return to_grouped_forecast_batch(
                    mi_cached,
                    context_len=full_ctx,
                    horizon=horizon,
                    norm_scope="history",
                    use_arcsinh=False,
                )

            s4_hist = _measure_stage(device, _run_s4_hist, warmup=warmup, iters=iters)

            del obs_cached, mi_cached
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            row = {
                "seq_len": seq_len,
                "dtype": dtype_name,
                "batch_size": batch_size,
                "horizon": horizon,
                "chunk_size": chunk_size,
                "s1_node": s1,
                "s2_views_model_input": s2,
                "cached_baseline_mib": cached_base_mib,
                "s3_grouped_8k_none_sup": s3,
                "s4a_grouped_full_none": s4_none,
                "s4b_grouped_full_history": s4_hist,
            }
            results.append(row)
            print(
                f"L={seq_len:>7d} {dtype_name:<8s} | "
                f"S1_node={s1['median_ms']:>7.2f}ms ({s1['peak_vram_mib']:>7.1f}MiB) | "
                f"S2_pipe+MI={s2['median_ms']:>7.2f}ms ({s2['peak_vram_mib']:>7.1f}MiB) | "
                f"base={cached_base_mib:>6.1f}MiB | "
                f"S3_grp8k+sup={s3['median_ms']:>6.2f}ms ({s3['peak_vram_mib']:>7.1f}MiB) | "
                f"S4a_full_none={s4_none['median_ms']:>6.2f}ms ({s4_none['peak_vram_mib']:>7.1f}MiB) | "
                f"S4b_full_hist={s4_hist['median_ms']:>7.2f}ms ({s4_hist['peak_vram_mib']:>7.1f}MiB)"
            )

    return {"device": str(device), "gpu_name": gpu_name, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 7B LongRangePrecedentNode.")
    parser.add_argument(
        "--seq-lens",
        type=int,
        nargs="+",
        default=[65_536, 262_144, 1_048_576],
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=512)
    parser.add_argument("--chunk-size", type=int, default=32_768)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = run_benchmark(
        seq_lens=list(args.seq_lens),
        batch_size=args.batch_size,
        horizon=args.horizon,
        chunk_size=args.chunk_size,
        warmup=args.warmup,
        iters=args.iters,
        device=device,
    )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")


if __name__ == "__main__":
    main()
