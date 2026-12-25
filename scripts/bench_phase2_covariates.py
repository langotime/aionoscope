"""Throughput and peak-VRAM micro-benchmark for Phase 2 Covariates & Interventions.

Measures individual Phase 2 operators (``CovariateDriversNode``,
``LinkedDriversNode``, ``CovariateEffectsNode`` factual & counterfactual,
``CovariateForecastNode``, ``FutureCutoffView``, ``shuffle_covariates_matched``)
and the full end-to-end ``build_tier1_covariate_pipeline`` at
``B=256, C in {4, 12}, L in {512, 2048}`` (with ``H=64`` pre-window history).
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
    ChannelContract,
    CovariateDriversNode,
    CovariateEffectsNode,
    CovariateForecastNode,
    FutureCutoffView,
    InterventionSpec,
    LinkedDriversNode,
    ModelInput,
    Observation,
    ProcessState,
    SUPPORTED_COVARIATE_ROLES,
    SUPPORTED_DRIVER_FAMILIES,
    build_tier1_covariate_pipeline,
    shuffle_covariates_matched,
)


@dataclass(frozen=True)
class BenchRow:
    category: str
    name: str
    batch_size: int
    channels: int
    num_targets: int
    num_covariates: int
    seq_len: int
    history_len: int
    ms_per_batch: float
    p50_ms: float
    p95_ms: float
    peak_vram_mib: float
    delta_vram_mib: float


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
        return (
            float(t_ms.mean().item()),
            float(torch.quantile(t_ms, 0.50).item()),
            float(torch.quantile(t_ms, 0.95).item()),
            peak_mib,
            max(0.0, peak_mib - base_mib),
        )

    samples_ms = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - start) * 1000.0)
    t_ms = torch.tensor(samples_ms, dtype=torch.float64)
    return (
        float(t_ms.mean().item()),
        float(torch.quantile(t_ms, 0.50).item()),
        float(torch.quantile(t_ms, 0.95).item()),
        0.0,
        0.0,
    )


def _split_channels(total_channels: int) -> tuple[int, int, tuple[str, ...]]:
    """Split ``C`` into ``(num_targets, num_covariates, roles)`` preserving all 5 roles for ``C >= 6``."""
    if total_channels <= 4:
        num_targets = 1
        num_cov = max(1, total_channels - num_targets)
        role_pool = ("genuine_driver", "consequence", "independent_decoy")
        roles = tuple(role_pool[i % len(role_pool)] for i in range(num_cov))
        return num_targets, num_cov, roles
    num_targets = max(2, total_channels // 3)
    num_cov = total_channels - num_targets
    roles = tuple(SUPPORTED_COVARIATE_ROLES[i % len(SUPPORTED_COVARIATE_ROLES)] for i in range(num_cov))
    return num_targets, num_cov, roles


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

    for total_c in channels_list:
        num_tgt, num_cov, roles = _split_channels(total_c)
        for seq_len in lengths:
            total_len = history_len + seq_len

            def _record(category: str, name: str, fn: Callable[[], object]) -> None:
                ms, p50, p95, vram, dvram = _time_fn(fn, device=device, warmup=warmup, iters=iters)
                rows.append(
                    BenchRow(
                        category=category,
                        name=name,
                        batch_size=batch_size,
                        channels=total_c,
                        num_targets=num_tgt,
                        num_covariates=num_cov,
                        seq_len=seq_len,
                        history_len=history_len,
                        ms_per_batch=ms,
                        p50_ms=p50,
                        p95_ms=p95,
                        peak_vram_mib=vram,
                        delta_vram_mib=dvram,
                    )
                )

            # 1. CovariateDriversNode
            drv_node = CovariateDriversNode(
                seq_len=seq_len,
                history_len=history_len,
                num_covariates=num_cov,
                families=SUPPORTED_DRIVER_FAMILIES,
            ).to(device)
            _record(
                "driver",
                "CovariateDriversNode",
                lambda n=drv_node: n(
                    ProcessState(batch_size=batch_size, device=device, data={}, y={}, meta={}),
                    rng=torch.Generator(device=device).manual_seed(42),
                ),
            )

            # 2. LinkedDriversNode
            base_tgt = torch.randn((batch_size, num_tgt, total_len), device=device)
            tgt_c = ChannelContract.default_univariate(batch_size, num_tgt, total_len, device)
            link_node = LinkedDriversNode(
                seq_len=seq_len,
                history_len=history_len,
                roles=roles,
                families=SUPPORTED_DRIVER_FAMILIES,
            ).to(device)
            _record(
                "driver",
                "LinkedDriversNode",
                lambda n=link_node: n(
                    ProcessState(
                        batch_size=batch_size,
                        device=device,
                        data={"latent": base_tgt, "channel_contract": tgt_c},
                        y={},
                        meta={},
                    ),
                    rng=torch.Generator(device=device).manual_seed(42),
                ),
            )

            # Prepare linked state once for effects micro-benchmarks.
            linked_state = link_node(
                ProcessState(
                    batch_size=batch_size,
                    device=device,
                    data={"latent": base_tgt, "channel_contract": tgt_c},
                    y={},
                    meta={},
                ),
                rng=torch.Generator(device=device).manual_seed(42),
            )
            eff_node = CovariateEffectsNode(history_len=history_len).to(device)
            gen_ch = num_tgt + roles.index("genuine_driver")
            interv = (InterventionSpec(target_channel=gen_ch, mode="shift", value=2.5),)

            # 3. CovariateEffectsNode (factual & counterfactual)
            _record(
                "effect",
                "CovariateEffectsNode(factual)",
                lambda n=eff_node, s=linked_state: n(
                    ProcessState(
                        batch_size=batch_size,
                        device=device,
                        data=dict(s.data),
                        y=dict(s.y),
                        meta=dict(s.meta),
                    ),
                    rng=torch.Generator(device=device).manual_seed(7),
                ),
            )
            _record(
                "effect",
                "CovariateEffectsNode(do_driver)",
                lambda n=eff_node, s=linked_state, iv=interv: n(
                    ProcessState(
                        batch_size=batch_size,
                        device=device,
                        data=dict(s.data),
                        y=dict(s.y),
                        meta=dict(s.meta),
                        interventions=iv,
                    ),
                    rng=torch.Generator(device=device).manual_seed(7),
                ),
            )

            # 3b. Worst-case dense 32-edge CovariateEffectsNode when C=12 (4 targets x 8 genuine drivers)
            if total_c == 12:
                dense_roles = tuple("genuine_driver" for _ in range(num_cov))
                dense_link = LinkedDriversNode(
                    seq_len=seq_len,
                    history_len=history_len,
                    roles=dense_roles,
                    families=SUPPORTED_DRIVER_FAMILIES,
                ).to(device)
                dense_state = dense_link(
                    ProcessState(
                        batch_size=batch_size,
                        device=device,
                        data={"latent": base_tgt, "channel_contract": tgt_c},
                        y={},
                        meta={},
                    ),
                    rng=torch.Generator(device=device).manual_seed(42),
                )
                dense_eff = CovariateEffectsNode(history_len=history_len, edge_prob=1.0).to(device)
                _record(
                    "effect",
                    "CovariateEffectsNode(32-edge)",
                    lambda n=dense_eff, s=dense_state: n(
                        ProcessState(
                            batch_size=batch_size,
                            device=device,
                            data=dict(s.data),
                            y=dict(s.y),
                            meta=dict(s.meta),
                        ),
                        rng=torch.Generator(device=device).manual_seed(7),
                    ),
                )

            # 4. CovariateForecastNode
            eff_out = eff_node(
                ProcessState(
                    batch_size=batch_size,
                    device=device,
                    data=dict(linked_state.data),
                    y=dict(linked_state.y),
                    meta=dict(linked_state.meta),
                ),
                rng=torch.Generator(device=device).manual_seed(7),
            )
            combined_crop = eff_out.data["latent"][:, :, history_len:].contiguous()
            c_raw = eff_out.data["channel_contract"]
            crop_contract = ChannelContract(
                channel_mask=c_raw.channel_mask,
                target_mask=c_raw.target_mask,
                known_future_mask=c_raw.known_future_mask,
                is_binary=c_raw.is_binary,
                obs_mask=c_raw.obs_mask[:, :, history_len:].contiguous(),
                origin=(c_raw.origin - history_len).clamp(0, seq_len),
                future_cutoff=(c_raw.future_cutoff - history_len).clamp(0, seq_len),
                is_categorical=c_raw.is_categorical,
            )
            fcast_node = CovariateForecastNode().to(device)
            _record(
                "forecast",
                "CovariateForecastNode",
                lambda n=fcast_node, x=combined_crop, cc=crop_contract, m=eff_out.meta, d=eff_out.data: n(
                    ProcessState(
                        batch_size=batch_size,
                        device=device,
                        data={
                            "latent": x,
                            "channel_contract": cc,
                            "_covariate_exact_mask": d["_covariate_exact_mask"],
                        },
                        y={},
                        meta={"covariate_roles": m["covariate_roles"]},
                    ),
                    rng=torch.Generator(device=device).manual_seed(9),
                ),
            )

            # 5. FutureCutoffView
            obs_crop = Observation(
                x=combined_crop,
                y={},
                meta={"process": {"process": "Bench"}},
                contract=crop_contract,
            )
            fcut_view = FutureCutoffView(p_future_cut=0.5).to(device)
            _record(
                "view",
                "FutureCutoffView(p=0.5)",
                lambda v=fcut_view, o=obs_crop: v(
                    o, rng=torch.Generator(device=device).manual_seed(11)
                ),
            )

            # 6. Full Phase 2 pipeline (factual & counterfactual)
            pipe = build_tier1_covariate_pipeline(
                seq_len=seq_len,
                history_len=history_len,
                num_targets=num_tgt,
                roles=roles,
                p_future_cut=0.5,
            ).to(device)
            counter = [0]

            def _run_full_fact(p=pipe) -> None:
                counter[0] += 1
                obs = p(batch_size=batch_size, device=device, batch_seed=1000 + counter[0])["cutoff"]
                _ = ModelInput.from_observation(obs)

            def _run_full_cf(p=pipe, iv=interv) -> None:
                counter[0] += 1
                obs = p(
                    batch_size=batch_size,
                    device=device,
                    batch_seed=2000 + counter[0],
                    interventions=iv,
                )["cutoff"]
                _ = ModelInput.from_observation(obs)

            _record("pipeline", "FullPhase2Pipeline+ModelInput", _run_full_fact)
            _record("pipeline", "FullPhase2Pipeline+do(driver)", _run_full_cf)

            # 7. Matched shuffle null control
            _record(
                "control",
                "shuffle_covariates_matched(indep)",
                lambda o=obs_crop: shuffle_covariates_matched(
                    o,
                    rng=torch.Generator(device=device).manual_seed(13),
                    mode="per_channel_independent",
                ),
            )

    return rows


def render_markdown(rows: list[BenchRow], *, device_name: str, torch_version: str) -> str:
    lines = [
        f"# Phase 2 Covariates & Interventions Benchmark ({device_name}, PyTorch {torch_version})",
        "",
        "| Category | Name | B | C (tgt+cov) | L | H | mean ms | p50 ms | p95 ms | Peak MiB | Delta MiB |",
        "| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.category} | `{row.name}` | {row.batch_size} | "
            f"{row.channels} ({row.num_targets}+{row.num_covariates}) | "
            f"{row.seq_len} | {row.history_len} | {row.ms_per_batch:.3f} | "
            f"{row.p50_ms:.3f} | {row.p95_ms:.3f} | {row.peak_vram_mib:.1f} | "
            f"{row.delta_vram_mib:.1f} |"
        )
    return "\n".join(lines) + "\n"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Phase 2 covariates & interventions.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--channels", type=int, nargs="+", default=[4, 12])
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--history-len", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--quick", action="store_true", help="Fast CPU smoke config.")
    parser.add_argument("--json-output", type=Path, help="Optional JSON output path.")
    parser.add_argument("--md-output", type=Path, help="Optional Markdown output path.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if args.quick:
        batch_size, channels_list, lengths, history_len, warmup, iters = 4, [4], [64], 32, 1, 2
    else:
        batch_size = args.batch_size
        channels_list = args.channels
        lengths = args.lengths
        history_len = args.history_len
        warmup = args.warmup
        iters = args.iters

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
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
