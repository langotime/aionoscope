"""Throughput and peak-VRAM micro-benchmark for Phase 1 Tier-1 GPU Core.

Measures every individual Tier-1 root, coupling, artifact view, and the full
``PackedMixtureNode`` multivariate pipeline at ``B=256, C in {1, 4, 12},
L in {512, 2048}`` (with ``H=64`` pre-window history).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch

from aiono import (
    AdditiveETSNode,
    AnalyticMorphPulseNode,
    CausalLaggedSCMNode,
    ChannelContract,
    CointegrationCouplingNode,
    CorrelatedDropoutView,
    CounterResetNode,
    DenseLatentView,
    DiscretizationView,
    FFTArmaNode,
    FunctionalCouplingNode,
    GarchNode,
    HeavyTailNode,
    HistoryCropNode,
    IdentityCouplingNode,
    JumpDiffusionNode,
    LinearFactorCouplingNode,
    NonSinusoidalWaveNode,
    Observation,
    PackedMixtureNode,
    PersistentSampleHoldView,
    ProcessGraph,
    ProcessState,
    RegimeCouplingNode,
    RegimeOUNode,
    SpectralGPNode,
    SpikeEventNode,
    StepChangepointNode,
    StochasticVolNode,
    SynthPipeline,
    TSINode,
    ViewChain,
    build_tier1_root_mixture,
)


@dataclass(frozen=True)
class BenchRow:
    category: str
    name: str
    batch_size: int
    channels: int
    seq_len: int
    history_len: int
    ms_per_batch: float
    p50_ms: float
    p95_ms: float
    peak_vram_mib: float
    delta_vram_mib: float
    pct_of_30ms: float
    pct_of_60ms: float
    exceeds_30ms: bool


def _time_fn(
    fn: Callable[[], object],
    *,
    device: torch.device,
    warmup: int,
    iters: int,
) -> tuple[float, float, float, float, float]:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        if device.index is None:
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        torch.cuda.set_device(device)
        torch.cuda.synchronize(device)
        base_mib = float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0)
        torch.cuda.reset_peak_memory_stats(device)
        samples_ms: list[float] = []
        for _ in range(iters):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            fn()
            end_ev.record()
            torch.cuda.synchronize(device)
            samples_ms.append(float(start_ev.elapsed_time(end_ev)))
        peak_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        t_ms = torch.tensor(samples_ms, dtype=torch.float64)
        mean_ms = float(t_ms.mean().item())
        p50_ms = float(torch.quantile(t_ms, 0.50).item())
        p95_ms = float(torch.quantile(t_ms, 0.95).item())
        return mean_ms, p50_ms, p95_ms, peak_mib, max(0.0, peak_mib - base_mib)

    samples_ms = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - start) * 1000.0)
    t_ms = torch.tensor(samples_ms, dtype=torch.float64)
    return float(t_ms.mean().item()), float(torch.quantile(t_ms, 0.50).item()), float(torch.quantile(t_ms, 0.95).item()), 0.0, 0.0


def _build_root_benchmarks(
    *,
    seq_len: int,
    history_len: int,
    channels: int,
    device: torch.device,
) -> list[tuple[str, torch.nn.Module]]:
    roots: list[tuple[str, torch.nn.Module]] = [
        ("SpectralGPNode", SpectralGPNode(seq_len=seq_len, history_len=history_len, channels=channels)),
        ("FFTArmaNode", FFTArmaNode(seq_len=seq_len, history_len=history_len, channels=channels, diff_prob=0.2)),
        ("TSINode", TSINode(seq_len=seq_len, history_len=history_len, channels=channels)),
        ("RegimeOUNode", RegimeOUNode(seq_len=seq_len, history_len=history_len, channels=channels)),
        ("GarchNode", GarchNode(seq_len=seq_len, history_len=history_len, channels=channels)),
        ("StochasticVolNode", StochasticVolNode(seq_len=seq_len, history_len=history_len, channels=channels)),
        ("AdditiveETSNode", AdditiveETSNode(seq_len=seq_len, history_len=history_len, channels=channels)),
        ("JumpDiffusionNode", JumpDiffusionNode(seq_len=seq_len, history_len=history_len, channels=channels)),
        ("HeavyTailNode", HeavyTailNode(seq_len=seq_len, history_len=history_len, channels=channels)),
        ("StepChangepointNode", StepChangepointNode(seq_len=seq_len, history_len=history_len, channels=channels)),
        ("SpikeEventNode", SpikeEventNode(seq_len=seq_len, history_len=history_len, channels=channels)),
        ("NonSinusoidalWaveNode", NonSinusoidalWaveNode(seq_len=seq_len, history_len=history_len, channels=channels)),
        ("CounterResetNode", CounterResetNode(seq_len=seq_len, history_len=history_len, channels=channels)),
        ("AnalyticMorphPulseNode", AnalyticMorphPulseNode(seq_len=seq_len, history_len=history_len, channels=channels)),
    ]
    return [(name, mod.to(device)) for name, mod in roots]


def _build_coupling_benchmarks(
    *,
    history_len: int,
    device: torch.device,
) -> list[tuple[str, torch.nn.Module]]:
    couplings: list[tuple[str, torch.nn.Module]] = [
        ("IdentityCouplingNode", IdentityCouplingNode()),
        ("LinearFactor(dominant)", LinearFactorCouplingNode(mode="dominant")),
        ("LinearFactor(uniform)", LinearFactorCouplingNode(mode="uniform")),
        ("LinearFactor(power_law)", LinearFactorCouplingNode(mode="power_law")),
        ("LinearFactor(dipole)", LinearFactorCouplingNode(mode="dipole")),
        ("FunctionalCouplingNode", FunctionalCouplingNode()),
        ("CausalLaggedSCMNode", CausalLaggedSCMNode(history_len=history_len, num_hops=3, min_lag=1, max_lag=16)),
        ("CointegrationCouplingNode", CointegrationCouplingNode()),
        ("RegimeCouplingNode", RegimeCouplingNode(lag=2)),
        ("HistoryCropNode", HistoryCropNode(history_len=history_len)),
    ]
    return [(name, mod.to(device)) for name, mod in couplings]


def _build_view_benchmarks(device: torch.device) -> list[tuple[str, torch.nn.Module]]:
    views: list[tuple[str, torch.nn.Module]] = [
        (
            "CorrelatedDropoutView",
            CorrelatedDropoutView(
                point_dropout_prob=0.05,
                block_prob=0.3,
                block_length=16,
                outage_prob=0.3,
                outage_length=24,
                outage_channel_frac=0.5,
            ),
        ),
        (
            "PersistentSampleHoldView",
            PersistentSampleHoldView(hold_prob=0.25, min_stride=1, max_stride=4),
        ),
        (
            "DiscretizationView",
            DiscretizationView(
                num_levels=16,
                mode="uniform",
                staircase_stride=2,
                freeze_prob=0.2,
                freeze_length=8,
            ),
        ),
    ]
    return [(name, mod.to(device)) for name, mod in views]


def _make_full_pipeline(
    *,
    seq_len: int,
    history_len: int,
    channels: int,
    device: torch.device,
) -> SynthPipeline:
    root_mix = build_tier1_root_mixture(
        seq_len=seq_len, history_len=history_len, channels=channels
    )
    coupling_mix = PackedMixtureNode(
        families={
            "identity": IdentityCouplingNode(),
            "linear": LinearFactorCouplingNode(mode="power_law"),
            "dipole": LinearFactorCouplingNode(mode="dipole"),
            "functional": FunctionalCouplingNode(),
            "scm": CausalLaggedSCMNode(history_len=history_len, num_hops=3, min_lag=1, max_lag=16),
            "coint": CointegrationCouplingNode(),
            "regime": RegimeCouplingNode(lag=2),
        },
        output_keys={"latent", "channel_contract"},
        family_key="coupling_family_id",
        history_len=history_len,
    )
    process = ProcessGraph(
        name="Tier1FullBench",
        outputs={"latent", "channel_contract"},
        graph=[root_mix, coupling_mix, HistoryCropNode(history_len=history_len)],
    )
    views = {
        "tier1": ViewChain(
            DenseLatentView(),
            CorrelatedDropoutView(
                point_dropout_prob=0.05,
                block_prob=0.3,
                block_length=16,
                outage_prob=0.3,
                outage_length=24,
            ),
            PersistentSampleHoldView(hold_prob=0.2, min_stride=1, max_stride=4),
            DiscretizationView(num_levels=16, mode="uniform", staircase_stride=2),
        )
    }
    return SynthPipeline(process=process, views=views).to(device)


def run_benchmark(
    *,
    device: torch.device,
    batch_size: int,
    channels_list: list[int],
    lengths: list[int],
    history_len: int,
    warmup: int,
    iters: int,
) -> list[BenchRow]:
    rows: list[BenchRow] = []
    for channels in channels_list:
        for seq_len in lengths:
            total_len = history_len + seq_len
            # 1. Roots
            for name, node in _build_root_benchmarks(
                seq_len=seq_len, history_len=history_len, channels=channels, device=device
            ):
                def _run_root(n: torch.nn.Module = node) -> None:
                    rng = torch.Generator(device=device).manual_seed(42)
                    st = ProcessState(batch_size=batch_size, device=device, data={}, y={}, meta={})
                    n(st, rng=rng)

                ms, p50, p95, vram, dvram = _time_fn(_run_root, device=device, warmup=warmup, iters=iters)
                rows.append(
                    BenchRow(
                        category="root",
                        name=name,
                        batch_size=batch_size,
                        channels=channels,
                        seq_len=seq_len,
                        history_len=history_len,
                        ms_per_batch=ms,
                        p50_ms=p50,
                        p95_ms=p95,
                        peak_vram_mib=vram,
                        delta_vram_mib=dvram,
                        pct_of_30ms=100.0 * ms / 30.0,
                        pct_of_60ms=100.0 * ms / 60.0,
                        exceeds_30ms=ms > 30.0,
                    )
                )

            # 2. Couplings
            sample_x = torch.randn((batch_size, channels, total_len), device=device)
            sample_contract = ChannelContract.default_univariate(
                batch_size, channels, total_len, device
            )
            for name, node in _build_coupling_benchmarks(history_len=history_len, device=device):
                def _run_coupling(n: torch.nn.Module = node) -> None:
                    rng = torch.Generator(device=device).manual_seed(42)
                    st = ProcessState(
                        batch_size=batch_size,
                        device=device,
                        data={"latent": sample_x, "channel_contract": sample_contract},
                        y={},
                        meta={},
                    )
                    n(st, rng=rng)

                ms, p50, p95, vram, dvram = _time_fn(_run_coupling, device=device, warmup=warmup, iters=iters)
                rows.append(
                    BenchRow(
                        category="coupling",
                        name=name,
                        batch_size=batch_size,
                        channels=channels,
                        seq_len=seq_len,
                        history_len=history_len,
                        ms_per_batch=ms,
                        p50_ms=p50,
                        p95_ms=p95,
                        peak_vram_mib=vram,
                        delta_vram_mib=dvram,
                        pct_of_30ms=100.0 * ms / 30.0,
                        pct_of_60ms=100.0 * ms / 60.0,
                        exceeds_30ms=ms > 30.0,
                    )
                )

            # 3. Artifact views
            obs_x = torch.randn((batch_size, channels, seq_len), device=device)
            obs_contract = ChannelContract.default_univariate(batch_size, channels, seq_len, device)
            base_obs = Observation(
                x=obs_x, y={}, meta={"process": {"process": "Bench"}}, contract=obs_contract
            )
            for name, view in _build_view_benchmarks(device):
                def _run_view(v: torch.nn.Module = view) -> None:
                    rng = torch.Generator(device=device).manual_seed(42)
                    v(base_obs, rng=rng)

                ms, p50, p95, vram, dvram = _time_fn(_run_view, device=device, warmup=warmup, iters=iters)
                rows.append(
                    BenchRow(
                        category="view",
                        name=name,
                        batch_size=batch_size,
                        channels=channels,
                        seq_len=seq_len,
                        history_len=history_len,
                        ms_per_batch=ms,
                        p50_ms=p50,
                        p95_ms=p95,
                        peak_vram_mib=vram,
                        delta_vram_mib=dvram,
                        pct_of_30ms=100.0 * ms / 30.0,
                        pct_of_60ms=100.0 * ms / 60.0,
                        exceeds_30ms=ms > 30.0,
                    )
                )

            # 4. Full PackedMixtureNode pipeline
            pipeline = _make_full_pipeline(
                seq_len=seq_len, history_len=history_len, channels=channels, device=device
            )
            seed_counter = [0]

            def _run_full() -> None:
                seed_counter[0] += 1
                obs = pipeline(batch_size=batch_size, device=device, batch_seed=1000 + seed_counter[0])["tier1"]
                from aiono import ModelInput
                _ = ModelInput.from_observation(obs)

            ms, p50, p95, vram, dvram = _time_fn(_run_full, device=device, warmup=warmup, iters=iters)
            rows.append(
                BenchRow(
                    category="pipeline",
                    name="FullTier1PackedMixture+ModelInput",
                    batch_size=batch_size,
                    channels=channels,
                    seq_len=seq_len,
                    history_len=history_len,
                    ms_per_batch=ms,
                    p50_ms=p50,
                    p95_ms=p95,
                    peak_vram_mib=vram,
                    delta_vram_mib=dvram,
                    pct_of_30ms=100.0 * ms / 30.0,
                    pct_of_60ms=100.0 * ms / 60.0,
                    exceeds_30ms=ms > 30.0,
                )
            )
    return rows


def render_markdown(rows: list[BenchRow], *, device_name: str, torch_version: str) -> str:
    lines = [
        f"# Phase 1 Tier-1 GPU Core Benchmark ({device_name}, PyTorch {torch_version})",
        "",
        "| Category | Name | B | C | L | H | mean ms | p50 ms | p95 ms | Peak MiB | Delta MiB | % of 30ms | % of 60ms | Flag |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        flag = "OVER_30MS" if row.exceeds_30ms else "ok"
        lines.append(
            f"| {row.category} | `{row.name}` | {row.batch_size} | {row.channels} | "
            f"{row.seq_len} | {row.history_len} | {row.ms_per_batch:.3f} | "
            f"{row.p50_ms:.3f} | {row.p95_ms:.3f} | {row.peak_vram_mib:.1f} | "
            f"{row.delta_vram_mib:.1f} | {row.pct_of_30ms:.1f}% | {row.pct_of_60ms:.1f}% | {flag} |"
        )
    return "\n".join(lines) + "\n"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Phase 1 Tier-1 GPU Core.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--channels", type=int, nargs="+", default=[1, 4, 12])
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--history-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--quick", action="store_true", help="Fast CPU smoke config (B=4, C=2, L=64).")
    parser.add_argument("--json-output", type=Path, help="Optional JSON output path.")
    parser.add_argument("--md-output", type=Path, help="Optional Markdown table output path.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if args.quick:
        batch_size = 4
        channels_list = [2]
        lengths = [64]
        history_len = 64
        warmup = 1
        iters = 2
    else:
        batch_size = args.batch_size
        channels_list = args.channels
        lengths = args.lengths
        history_len = args.history_len
        warmup = args.warmup
        iters = args.iters

    device_name = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else f"cpu"
    )
    rows = run_benchmark(
        device=device,
        batch_size=batch_size,
        channels_list=channels_list,
        lengths=lengths,
        history_len=history_len,
        warmup=warmup,
        iters=iters,
    )
    md = render_markdown(rows, device_name=device_name, torch_version=torch.__version__)
    print(md)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device_name": device_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "rows": [asdict(row) for row in rows],
        }
        args.json_output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.md_output is not None:
        args.md_output.parent.mkdir(parents=True, exist_ok=True)
        args.md_output.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
