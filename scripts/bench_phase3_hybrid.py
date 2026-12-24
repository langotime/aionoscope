"""End-to-end Phase 3 hybrid benchmark: online_only vs offline_only vs hybrid_50_50.

Builds a combined 50% chaotic ODE + 50% exact GP Tier-2 shard bank (staged once
into digest-addressed local NVMe inside ``HybridShardPrefetchDataset``) and
benchmarks three matched regimes through the public
``build_hybrid_multivariate_pipeline(..., balanced_offline_count=...)`` helper:

  1. ``online_only``: 100% Tier-1 GPU roots.
  2. ``offline_only``: 100% spawned NVMe pinned prefetch -> ``ShardPoolProcessNode``.
  3. ``hybrid_50_50``: 50% Tier-1 GPU + 50% spawned NVMe pinned prefetch mixed
     ONLINE via ``BalancedHybridRouter`` + ``PackedMixtureNode``.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from aiono import (
    HybridShardPrefetchDataset,
    ModelInput,
    SUPPORTED_COVARIATE_ROLES,
    build_hybrid_multivariate_pipeline,
    make_hybrid_dataloader,
)
from aiono.offline import (
    ShardBankReader,
    build_chaotic_ode_bank,
    build_exact_gp_bank,
    write_shard_bank,
)


@dataclass(frozen=True)
class HybridBenchRow:
    regime: str
    batch_size: int
    channels: int
    num_covariates: int
    seq_len: int
    history_len: int
    num_workers: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    loader_stall_ms: float
    loader_stall_p95_ms: float
    h2d_transfer_ms: float
    gpu_event_ms: float
    gpu_wall_ms: float
    peak_vram_mib: float
    delta_vram_mib: float
    within_batch_duplicates: int
    cross_rank_collisions: int | None
    unique_trajectories_seen: int
    reuse_count: int
    bank_size: int
    gp_num_cholesky_fallback: int
    gp_max_jitter: float
    gp_max_pre_fallback_clipped_mass: float
    gp_max_clipped_spectral_mass: float


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _build_regime_pipeline(
    *,
    regime: str,
    batch_size: int,
    channels: int,
    num_covariates: int,
    seq_len: int,
    history_len: int,
    manifest_sha256: str | None,
) -> Any:
    roles = tuple(
        SUPPORTED_COVARIATE_ROLES[i % len(SUPPORTED_COVARIATE_ROLES)]
        for i in range(num_covariates)
    )
    if regime == "online_only":
        return build_hybrid_multivariate_pipeline(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            online_weight=1.0,
            offline_weight=0.0,
            with_coupling=True,
            with_covariates=True,
            covariate_roles=roles,
            origin_frac_range=(0.5, 0.5),
            p_future_cut=0.5,
        )
    if regime == "offline_only":
        assert manifest_sha256 is not None
        return build_hybrid_multivariate_pipeline(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            offline_node_path="offline",
            offline_expected_manifest_sha256=manifest_sha256,
            offline_normalize_prefix_h=True,
            online_weight=0.0,
            offline_weight=1.0,
            with_coupling=True,
            with_covariates=True,
            covariate_roles=roles,
            origin_frac_range=(0.5, 0.5),
            p_future_cut=0.5,
        )
    if regime == "hybrid_50_50":
        assert manifest_sha256 is not None
        return build_hybrid_multivariate_pipeline(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            offline_node_path="offline",
            offline_expected_manifest_sha256=manifest_sha256,
            offline_normalize_prefix_h=True,
            online_weight=0.5,
            offline_weight=0.5,
            balanced_offline_count=batch_size // 2,
            with_coupling=True,
            with_covariates=True,
            covariate_roles=roles,
            origin_frac_range=(0.5, 0.5),
            p_future_cut=0.5,
        )
    raise ValueError(f"Unknown regime {regime!r}.")


def _prepare_combined_ode_gp_bank(
    work_dir: Path,
    *,
    num_trajectories: int,
    channels: int,
    total_len: int,
    history_len: int,
    device: torch.device,
    seed: int,
    quick: bool,
) -> tuple[Path, str, dict[str, Any]]:
    """Generate a combined 50% chaotic ODE + 50% exact GP bank (staged once by dataset)."""
    n_ode = num_trajectories // 2
    n_gp = num_trajectories - n_ode
    ode_dir = work_dir / f"ode_c{channels}_t{total_len}"
    gp_dir = work_dir / f"gp_c{channels}_t{total_len}"
    src_dir = work_dir / f"combined_c{channels}_t{total_len}"

    build_chaotic_ode_bank(
        ode_dir,
        split="train",
        num_trajectories=n_ode,
        channels=channels,
        total_len=total_len,
        min_history_len=history_len,
        burn_in=30 if quick else 120,
        device=device,
        master_seed=seed,
        shard_size=max(64, n_ode // 2),
        overwrite=True,
    )
    gp_manifest = build_exact_gp_bank(
        gp_dir,
        split="train",
        num_trajectories=n_gp,
        channels=channels,
        total_len=total_len,
        min_history_len=history_len,
        kernels=("rbf", "matern15", "matern25", "rq", "periodic"),
        cholesky_fallback=True,
        device="cpu" if total_len > 1024 else device,
        master_seed=seed + 100,
        shard_size=max(64, n_gp // 2),
        overwrite=True,
    )

    with ShardBankReader(ode_dir) as r_ode:
        ode_x = r_ode.read_batch(
            shard_ids=[r_ode.locate_row(i)[0] for i in range(n_ode)],
            local_row_ids=[r_ode.locate_row(i)[1] for i in range(n_ode)],
            crop_offsets=[0] * n_ode,
            crop_len=total_len,
        )
        ode_eq = r_ode.read_companion_tensor("equation_family_ids")
        assert ode_eq is not None
        ode_fams = r_ode.manifest.equation_families
    with ShardBankReader(gp_dir) as r_gp:
        gp_x = r_gp.read_batch(
            shard_ids=[r_gp.locate_row(i)[0] for i in range(n_gp)],
            local_row_ids=[r_gp.locate_row(i)[1] for i in range(n_gp)],
            crop_offsets=[0] * n_gp,
            crop_len=total_len,
        )
        gp_eq = r_gp.read_companion_tensor("equation_family_ids")
        assert gp_eq is not None
        gp_fams = r_gp.manifest.equation_families
        gp_clip = r_gp.read_companion_tensor("clipped_spectral_mass")
        assert gp_clip is not None

    combined_x = torch.cat([ode_x, gp_x], dim=0).contiguous()  # [N, C, total_len]
    combined_eq = torch.cat([ode_eq, gp_eq + len(ode_fams)], dim=0).contiguous()
    combined_clip = torch.cat([torch.zeros((n_ode,), dtype=torch.float64), gp_clip], dim=0)
    combined_fams = (*ode_fams, *(f"gp_{k}" for k in gp_fams))

    gp_extra = gp_manifest.extra_dict()
    gp_stats = {
        "num_cholesky_fallback": int(gp_extra["num_cholesky_fallback"]),
        "max_jitter": float(gp_extra["max_jitter"]),
        "max_pre_fallback_clipped_mass": float(gp_extra["max_pre_fallback_clipped_mass"]),
        "max_clipped_spectral_mass": float(gp_extra["max_clipped_spectral_mass"]),
    }
    manifest = write_shard_bank(
        src_dir,
        data=combined_x,
        generator_name="aiono.bench_phase3.ode_gp",
        commit_sha=_git_sha(),
        master_seed=seed,
        split="train",
        min_history_len=history_len,
        equation_families=combined_fams,
        equation_family_ids=combined_eq,
        clipped_spectral_mass=combined_clip,
        shard_size=max(64, num_trajectories // 4),
        extra=gp_stats,
        overwrite=True,
    )
    return src_dir, manifest.manifest_sha256, gp_stats


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_benchmark(
    *,
    device: torch.device,
    batch_size: int,
    channels_list: list[int],
    lengths: list[int],
    history_len: int,
    warmup: int,
    iters: int,
    num_workers: int,
    bank_size: int,
    staging_root: Path,
    quick: bool,
) -> list[HybridBenchRow]:
    rows: list[HybridBenchRow] = []
    use_cuda = device.type == "cuda"

    for channels in channels_list:
        num_cov = 2 if channels <= 4 else 4
        for seq_len in lengths:
            total_len = history_len + seq_len
            src_bank, manifest_sha, gp_stats = _prepare_combined_ode_gp_bank(
                staging_root,
                num_trajectories=bank_size,
                channels=channels,
                total_len=total_len,
                history_len=history_len,
                device=device,
                seed=2026 + channels * 100 + seq_len,
                quick=quick,
            )

            for regime in ("online_only", "offline_only", "hybrid_50_50"):
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()
                    _sync(device)
                    base_mib = float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0)
                    torch.cuda.reset_peak_memory_stats(device)
                else:
                    base_mib = 0.0

                pipe = _build_regime_pipeline(
                    regime=regime,
                    batch_size=batch_size,
                    channels=channels,
                    num_covariates=num_cov,
                    seq_len=seq_len,
                    history_len=history_len,
                    manifest_sha256=manifest_sha if regime != "online_only" else None,
                ).to(device)

                total_steps = warmup + iters
                loader_iter = None
                if regime != "online_only":
                    node_bs = batch_size if regime == "offline_only" else batch_size // 2
                    ds = HybridShardPrefetchDataset(
                        banks={"offline": src_bank},
                        node_total_lens={"offline": total_len},
                        staging_dir=staging_root / "ds_stage",
                        batch_size=batch_size,
                        node_batch_sizes={"offline": node_bs},
                        master_seed=9001,
                        max_batches=total_steps,
                    )
                    loader = make_hybrid_dataloader(
                        ds,
                        num_workers=num_workers,
                        prefetch_factor=2 if num_workers > 0 else None,
                        pin_memory=use_cuda,
                    )
                    loader_iter = iter(loader)

                wall_ms_list: list[float] = []
                stall_ms_list: list[float] = []
                h2d_ms_list: list[float] = []
                gpu_event_ms_list: list[float] = []
                gpu_wall_ms_list: list[float] = []
                max_within_dup = 0
                last_cross_col: int | None = None
                last_unique = 0
                last_reuse = 0

                for step in range(total_steps):
                    t0 = time.perf_counter()
                    gpu_batch = None
                    stall_ms = 0.0
                    h2d_ms = 0.0

                    if loader_iter is not None:
                        tl0 = time.perf_counter()
                        cpu_batch = next(loader_iter)
                        stall_ms = (time.perf_counter() - tl0) * 1000.0
                        st = cpu_batch.reuse_stats["offline"]
                        max_within_dup = max(max_within_dup, int(st["within_batch_duplicates"] or 0))
                        # Single-rank benchmark does not test multi-rank DDP collisions.
                        last_cross_col = None if st["world_size"] == 1 else st["cross_rank_collisions"]
                        last_unique = int(st["unique_trajectories_seen"] or 0)
                        last_reuse = int(st["reuse_count"] or 0)

                        th0 = time.perf_counter()
                        gpu_batch = cpu_batch.to(device, non_blocking=use_cuda)
                        _sync(device)
                        h2d_ms = (time.perf_counter() - th0) * 1000.0

                    tg0 = time.perf_counter()
                    if use_cuda:
                        ev_start = torch.cuda.Event(enable_timing=True)
                        ev_end = torch.cuda.Event(enable_timing=True)
                        ev_start.record()
                    obs = pipe(
                        batch_size=batch_size,
                        device=device,
                        batch_seed=3000 + step,
                        preloaded_shards=gpu_batch,
                    )["cutoff"]
                    mi = ModelInput.from_observation(obs)
                    if use_cuda:
                        ev_end.record()
                        _sync(device)
                        gpu_event_ms = float(ev_start.elapsed_time(ev_end))
                    else:
                        gpu_event_ms = (time.perf_counter() - tg0) * 1000.0
                    gpu_wall_ms = (time.perf_counter() - tg0) * 1000.0
                    assert mi.x.shape[0] == batch_size
                    wall_ms = (time.perf_counter() - t0) * 1000.0

                    del obs, mi, gpu_batch
                    if step >= warmup:
                        wall_ms_list.append(wall_ms)
                        stall_ms_list.append(stall_ms)
                        h2d_ms_list.append(h2d_ms)
                        gpu_event_ms_list.append(gpu_event_ms)
                        gpu_wall_ms_list.append(gpu_wall_ms)

                peak_mib = (
                    float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                    if use_cuda
                    else 0.0
                )
                if loader_iter is not None:
                    del loader_iter
                del pipe
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()

                tw = torch.tensor(wall_ms_list, dtype=torch.float64)
                ts = torch.tensor(stall_ms_list, dtype=torch.float64)
                th = torch.tensor(h2d_ms_list, dtype=torch.float64)
                te = torch.tensor(gpu_event_ms_list, dtype=torch.float64)
                tg = torch.tensor(gpu_wall_ms_list, dtype=torch.float64)

                rows.append(
                    HybridBenchRow(
                        regime=regime,
                        batch_size=batch_size,
                        channels=channels,
                        num_covariates=num_cov,
                        seq_len=seq_len,
                        history_len=history_len,
                        num_workers=0 if regime == "online_only" else num_workers,
                        mean_ms=float(tw.mean().item()),
                        p50_ms=float(torch.quantile(tw, 0.50).item()),
                        p95_ms=float(torch.quantile(tw, 0.95).item()),
                        loader_stall_ms=float(ts.mean().item()),
                        loader_stall_p95_ms=float(torch.quantile(ts, 0.95).item()),
                        h2d_transfer_ms=float(th.mean().item()),
                        gpu_event_ms=float(te.mean().item()),
                        gpu_wall_ms=float(tg.mean().item()),
                        peak_vram_mib=peak_mib,
                        delta_vram_mib=max(0.0, peak_mib - base_mib),
                        within_batch_duplicates=max_within_dup,
                        cross_rank_collisions=last_cross_col,
                        unique_trajectories_seen=last_unique,
                        reuse_count=last_reuse,
                        bank_size=0 if regime == "online_only" else bank_size,
                        gp_num_cholesky_fallback=0 if regime == "online_only" else gp_stats["num_cholesky_fallback"],
                        gp_max_jitter=0.0 if regime == "online_only" else gp_stats["max_jitter"],
                        gp_max_pre_fallback_clipped_mass=0.0 if regime == "online_only" else gp_stats["max_pre_fallback_clipped_mass"],
                        gp_max_clipped_spectral_mass=0.0 if regime == "online_only" else gp_stats["max_clipped_spectral_mass"],
                    )
                )

    return rows


def render_markdown(rows: list[HybridBenchRow], *, device_name: str, torch_version: str, git_sha: str) -> str:
    lines = [
        f"# Phase 3 Hybrid Online/Offline Benchmark ({device_name}, PyTorch {torch_version}, commit `{git_sha}`)",
        "",
        "| Regime | B | C (+cov) | L | H | workers | mean ms | p50 ms | p95 ms | stall ms | H2D ms | GPU ev ms | Peak MiB | Dups | Cross-rank |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        col_str = "N/A (1r)" if r.cross_rank_collisions is None else str(r.cross_rank_collisions)
        lines.append(
            f"| `{r.regime}` | {r.batch_size} | {r.channels} (+{r.num_covariates}) | "
            f"{r.seq_len} | {r.history_len} | {r.num_workers} | "
            f"{r.mean_ms:.3f} | {r.p50_ms:.3f} | {r.p95_ms:.3f} | "
            f"{r.loader_stall_ms:.3f} | {r.h2d_transfer_ms:.3f} | {r.gpu_event_ms:.3f} | "
            f"{r.peak_vram_mib:.1f} | {r.within_batch_duplicates} | {col_str} |"
        )
    return "\n".join(lines) + "\n"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Phase 3 hybrid online/offline pipeline.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--channels", type=int, nargs="+", default=[4, 12])
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--history-len", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--bank-size", type=int, default=1024)
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--run-fingerprint", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--md-output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")

    if args.quick:
        batch_size, channels_list, lengths, history_len = 8, [4], [64], 32
        warmup, iters, num_workers, bank_size = 1, 2, 0, 32
    else:
        batch_size = args.batch_size
        channels_list = args.channels
        lengths = args.lengths
        history_len = args.history_len
        warmup = args.warmup
        iters = args.iters
        num_workers = args.num_workers
        bank_size = max(args.bank_size, batch_size * 2)

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    git_sha = _git_sha()
    if args.staging_dir is not None:
        args.staging_dir.mkdir(parents=True, exist_ok=True)
        rows = run_benchmark(
            device=device,
            batch_size=batch_size,
            channels_list=channels_list,
            lengths=lengths,
            history_len=history_len,
            warmup=warmup,
            iters=iters,
            num_workers=num_workers,
            bank_size=bank_size,
            staging_root=args.staging_dir,
            quick=args.quick,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="aiono_p3_bench_") as tmp_root:
            rows = run_benchmark(
                device=device,
                batch_size=batch_size,
                channels_list=channels_list,
                lengths=lengths,
                history_len=history_len,
                warmup=warmup,
                iters=iters,
                num_workers=num_workers,
                bank_size=bank_size,
                staging_root=Path(tmp_root),
                quick=args.quick,
            )

    fingerprint: dict[str, Any] | None = None
    if args.run_fingerprint:
        from scripts.probe_online_offline_fingerprint import run_fingerprint_probe

        fingerprint = run_fingerprint_probe(
            device=device,
            num_samples=128 if args.quick else 1024,
            batch_size=32 if args.quick else 128,
            channels=4,
            seq_len=128 if args.quick else 256,
            history_len=32 if args.quick else 64,
            num_workers=0 if args.quick else num_workers,
            num_splits=2 if args.quick else 5,
        )

    md = render_markdown(rows, device_name=device_name, torch_version=torch.__version__, git_sha=git_sha)
    print(md)
    if fingerprint is not None:
        print("## Matched Online-vs-Offline Fingerprint Probe\n")
        print(json.dumps(fingerprint, indent=2))
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device_name": device_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "git_sha": git_sha,
            "rows": [asdict(r) for r in rows],
            "fingerprint": fingerprint,
        }
        args.json_output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.md_output is not None:
        args.md_output.parent.mkdir(parents=True, exist_ok=True)
        out_md = md
        if fingerprint is not None:
            out_md += "\n## Matched Online-vs-Offline Fingerprint Probe\n\n```json\n"
            out_md += json.dumps(fingerprint, indent=2) + "\n```\n"
        args.md_output.write_text(out_md, encoding="utf-8")


if __name__ == "__main__":
    main()
