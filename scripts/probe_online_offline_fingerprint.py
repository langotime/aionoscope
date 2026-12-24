"""Matched online-vs-offline pipeline artifact probe (RegimeOUNode).

Generates the exact same family (``RegimeOUNode``) through:
  1. Online path (direct ``RegimeOUNode`` + optional prefix-H normalization + crop),
  2. Offline shard path (disjoint seed -> ``write_shard_bank`` -> NVMe staging ->
     spawned ``HybridShardPrefetchDataset`` -> ``ShardPoolProcessNode`` + crop),
with identical dtype, ``H + L``, and scaling. Fits pure-PyTorch regularized
linear logistic and 2-layer MLP probes on statistical + spectral features
(strictly trajectory-disjoint train/test split) and verifies held-out AUROC is
near ``0.50`` (zero pipeline fingerprint artifact).
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import nn

from aiono import (
    DenseLatentView,
    HistoryCropNode,
    HybridShardPrefetchDataset,
    ProcessGraph,
    ProcessState,
    RegimeOUNode,
    ShardPoolProcessNode,
    SynthPipeline,
    apply_prefix_h_normalization,
    make_hybrid_dataloader,
)
from aiono.offline import stage_shard_bank_to_local, write_shard_bank


def _roc_auc_exact(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute exact Mann-Whitney ROC-AUROC with average tie ranks."""
    s = scores.detach().to(dtype=torch.float64, device="cpu")
    y = labels.detach().to(dtype=torch.bool, device="cpu")
    n_pos = int(y.sum().item())
    n_neg = int((~y).sum().item())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUROC requires both positive and negative examples.")
    order = torch.argsort(s)
    sorted_s = s[order]
    ranks = torch.empty_like(sorted_s)
    idx = 0
    total = int(sorted_s.shape[0])
    while idx < total:
        end = idx + 1
        while end < total and sorted_s[end] == sorted_s[idx]:
            end += 1
        avg_rank = 0.5 * (idx + 1 + end)
        ranks[idx:end] = avg_rank
        idx = end
    inv_ranks = torch.empty_like(ranks)
    inv_ranks[order] = ranks
    pos_rank_sum = float(inv_ranks[y].sum().item())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _bootstrap_auc_ci(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_boot: int = 200,
    seed: int = 123,
) -> tuple[float, float]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = int(labels.shape[0])
    aucs: list[float] = []
    for _ in range(num_boot):
        idx = torch.randint(0, n, (n,), generator=gen)
        lb = labels[idx]
        if int(lb.sum().item()) in (0, n):
            continue
        aucs.append(_roc_auc_exact(scores[idx], lb))
    t = torch.tensor(aucs, dtype=torch.float64)
    return float(torch.quantile(t, 0.025).item()), float(torch.quantile(t, 0.975).item())


def _extract_features(x: torch.Tensor) -> torch.Tensor:
    """Compute statistical + spectral fingerprint features per trajectory ``[N, F]``."""
    # x: [N, C, L] float32
    work = x.to(dtype=torch.float64)
    flat_c = work.mean(dim=1)  # [N, L] channel mean summary
    # Per-channel stats averaged across channels so channel permutations don't leak.
    mean = work.mean(dim=-1)  # [N, C]
    std = work.std(dim=-1, unbiased=False).clamp(min=1e-8)  # [N, C]
    z = (work - mean[:, :, None]) / std[:, :, None]  # [N, C, L]
    skew = z.pow(3).mean(dim=-1)
    kurt = z.pow(4).mean(dim=-1)
    max_abs = work.abs().amax(dim=-1)
    diff1_std = (work[:, :, 1:] - work[:, :, :-1]).std(dim=-1, unbiased=False)
    diff2_std = (work[:, :, 2:] - 2.0 * work[:, :, 1:-1] + work[:, :, :-2]).std(dim=-1, unbiased=False)
    zcr = ((work[:, :, 1:] * work[:, :, :-1]) < 0.0).to(torch.float64).mean(dim=-1)
    q10 = torch.quantile(work, 0.10, dim=-1)
    q50 = torch.quantile(work, 0.50, dim=-1)
    q90 = torch.quantile(work, 0.90, dim=-1)

    ac_feats: list[torch.Tensor] = []
    for lag in (1, 2, 4, 8):
        if lag < work.shape[-1]:
            ac_feats.append((z[:, :, lag:] * z[:, :, :-lag]).mean(dim=-1).mean(dim=1))

    # Spectral band log-energies + spectral entropy across 6 bands.
    power = torch.fft.rfft(work, dim=-1).abs().square()  # [N, C, F]
    n_freq = int(power.shape[-1])
    edges = torch.linspace(0, n_freq, steps=7).round().to(dtype=torch.int64).tolist()
    band_feats: list[torch.Tensor] = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        if hi <= lo:
            band_feats.append(torch.zeros((work.shape[0],), dtype=torch.float64, device=work.device))
        else:
            band_feats.append(torch.log1p(power[:, :, lo:hi].mean(dim=(-1, -2))))
    p_norm = power / power.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    spec_ent = -(p_norm * torch.log(p_norm.clamp(min=1e-12))).sum(dim=-1).mean(dim=1)
    cross_corr_std = (
        (z[:, 0, :] * z[:, 1, :]).mean(dim=-1)
        if work.shape[1] >= 2
        else torch.zeros((work.shape[0],), dtype=torch.float64, device=work.device)
    )
    chan_var_disp = work.var(dim=-1).std(dim=-1, unbiased=False) if work.shape[1] >= 2 else torch.zeros_like(spec_ent)

    feats = [
        mean.mean(dim=1),
        std.mean(dim=1),
        skew.mean(dim=1),
        kurt.mean(dim=1),
        max_abs.mean(dim=1),
        diff1_std.mean(dim=1),
        diff2_std.mean(dim=1),
        zcr.mean(dim=1),
        (q90 - q10).mean(dim=1),
        q50.mean(dim=1),
        flat_c.std(dim=-1, unbiased=False),
        spec_ent,
        cross_corr_std,
        chan_var_disp,
        *ac_feats,
        *band_feats,
    ]
    return torch.stack(feats, dim=-1).to(dtype=torch.float32, device="cpu")  # [N, F]


def _fit_and_eval_probes(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = int(features.shape[0])
    perm = torch.randperm(n, generator=gen)
    split = n // 2
    tr_idx, te_idx = perm[:split], perm[split:]

    x_tr, y_tr = features[tr_idx], labels[tr_idx].to(dtype=torch.float32)
    x_te, y_te = features[te_idx], labels[te_idx]

    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-6)
    x_tr_n = ((x_tr - mu) / sd).clamp(-10.0, 10.0)
    x_te_n = ((x_te - mu) / sd).clamp(-10.0, 10.0)

    # 1. L2-regularized linear logistic probe.
    torch.manual_seed(seed)
    lin = nn.Linear(x_tr_n.shape[1], 1)
    opt_lin = torch.optim.AdamW(lin.parameters(), lr=5e-2, weight_decay=1e-1)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(250):
        opt_lin.zero_grad()
        loss = loss_fn(lin(x_tr_n).squeeze(-1), y_tr)
        loss.backward()
        opt_lin.step()
    with torch.no_grad():
        lin_scores = lin(x_te_n).squeeze(-1)
    lin_auc = _roc_auc_exact(lin_scores, y_te)
    lin_lo, lin_hi = _bootstrap_auc_ci(lin_scores, y_te, seed=seed)

    # 2. 2-layer MLP probe.
    torch.manual_seed(seed + 1)
    mlp = nn.Sequential(
        nn.Linear(x_tr_n.shape[1], 32),
        nn.GELU(),
        nn.Linear(32, 1),
    )
    opt_mlp = torch.optim.AdamW(mlp.parameters(), lr=1e-2, weight_decay=5e-2)
    for _ in range(300):
        opt_mlp.zero_grad()
        loss = loss_fn(mlp(x_tr_n).squeeze(-1), y_tr)
        loss.backward()
        opt_mlp.step()
    with torch.no_grad():
        mlp_scores = mlp(x_te_n).squeeze(-1)
    mlp_auc = _roc_auc_exact(mlp_scores, y_te)
    mlp_lo, mlp_hi = _bootstrap_auc_ci(mlp_scores, y_te, seed=seed + 1)

    return {
        "n_train": int(tr_idx.shape[0]),
        "n_test": int(te_idx.shape[0]),
        "num_features": int(features.shape[1]),
        "linear_auroc": lin_auc,
        "linear_ci95": [lin_lo, lin_hi],
        "mlp_auroc": mlp_auc,
        "mlp_ci95": [mlp_lo, mlp_hi],
    }


def run_fingerprint_probe(
    *,
    device: torch.device,
    num_samples: int = 1024,
    batch_size: int = 128,
    channels: int = 4,
    seq_len: int = 256,
    history_len: int = 64,
    normalize_prefix_h: bool = True,
    num_workers: int = 2,
    seed: int = 2026,
) -> dict[str, Any]:
    total_len = history_len + seq_len
    if num_samples % batch_size != 0:
        raise ValueError(f"num_samples ({num_samples}) must be divisible by batch_size ({batch_size}).")
    num_batches = num_samples // batch_size

    ou_node = RegimeOUNode(seq_len=seq_len, history_len=history_len, channels=channels).to(device)

    # 1. Online path (seed_A).
    online_chunks: list[torch.Tensor] = []
    for b_idx in range(num_batches):
        st = ProcessState(batch_size=batch_size, device=device, data={}, y={}, meta={})
        raw = ou_node(st, rng=torch.Generator(device=device).manual_seed(seed + b_idx)).data["latent"]
        if normalize_prefix_h:
            raw = apply_prefix_h_normalization(raw, history_len=history_len)
        online_chunks.append(raw[:, :, history_len:].detach().cpu())
    x_online = torch.cat(online_chunks, dim=0)  # [N, C, L]

    # 2. Offline shard bank path (disjoint seed_B -> disk -> stage -> spawned loader -> ShardPoolProcessNode).
    with tempfile.TemporaryDirectory(prefix="aiono_fp_") as tmp_root:
        root = Path(tmp_root)
        off_gen_chunks: list[torch.Tensor] = []
        for b_idx in range(num_batches):
            st = ProcessState(batch_size=batch_size, device=device, data={}, y={}, meta={})
            raw = ou_node(
                st,
                rng=torch.Generator(device=device).manual_seed(seed + 10_000 + b_idx),
            ).data["latent"]
            off_gen_chunks.append(raw.detach().cpu().to(dtype=torch.float32))
        off_tensor = torch.cat(off_gen_chunks, dim=0).contiguous()  # [N, C, H+L]

        src_dir = root / "src_ou"
        stage_dir = root / "nvme_stage"
        manifest = write_shard_bank(
            src_dir,
            data=off_tensor,
            generator_name="RegimeOUNode.offline_probe",
            master_seed=seed + 10_000,
            split="train",
            min_history_len=history_len,
            equation_families=("regime_ou",),
            equation_family_ids=torch.zeros((num_samples,), dtype=torch.int64),
            shard_size=max(batch_size, num_samples // 4),
        )
        _ = stage_shard_bank_to_local(src_dir, stage_dir / "ou_pool", verify_sha256=True)

        ds = HybridShardPrefetchDataset(
            banks={"ou_pool": src_dir},
            node_total_lens={"ou_pool": total_len},
            staging_dir=stage_dir,
            batch_size=batch_size,
            master_seed=seed + 20_000,
            max_batches=num_batches,
            verify_sha256=True,
        )
        loader = make_hybrid_dataloader(
            ds,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )
        pipe = SynthPipeline(
            process=ProcessGraph(
                name="OfflineOUProbe",
                outputs={"latent", "channel_contract"},
                graph=[
                    ShardPoolProcessNode(
                        node_path="ou_pool",
                        channels=channels,
                        seq_len=seq_len,
                        history_len=history_len,
                        expected_manifest_sha256=manifest.manifest_sha256,
                        normalize_prefix_h=normalize_prefix_h,
                    ),
                    HistoryCropNode(history_len=history_len),
                ],
            ),
            views={"clean": DenseLatentView()},
        ).to(device)

        offline_chunks: list[torch.Tensor] = []
        for batch in loader:
            gpu_batch = batch.to(device, non_blocking=(device.type == "cuda"))
            obs = pipe(
                batch_size=batch_size,
                device=device,
                batch_seed=seed + 30_000 + batch.global_batch_id,
                preloaded_shards=gpu_batch,
            )["clean"]
            offline_chunks.append(obs.x.detach().cpu())
        x_offline = torch.cat(offline_chunks, dim=0)  # [N, C, L]

    # Exact distributional check + probe AUROC.
    all_x = torch.cat([x_online, x_offline], dim=0)
    labels = torch.cat(
        [torch.zeros((num_samples,), dtype=torch.int64), torch.ones((num_samples,), dtype=torch.int64)]
    )
    feats = _extract_features(all_x)
    probe_res = _fit_and_eval_probes(feats, labels, seed=seed)

    # Also verify exact bitwise equality on matched identical seed round-trip!
    st_eq = ProcessState(batch_size=8, device=device, data={}, y={}, meta={})
    raw_eq = ou_node(st_eq, rng=torch.Generator(device=device).manual_seed(seed + 999)).data["latent"]
    with tempfile.TemporaryDirectory(prefix="aiono_fp_eq_") as tmp_eq:
        eq_dir = Path(tmp_eq) / "eq"
        write_shard_bank(
            eq_dir,
            data=raw_eq.detach().cpu().to(torch.float32),
            generator_name="RegimeOUNode.eq_check",
            master_seed=seed + 999,
            split="train",
            min_history_len=history_len,
        )
        eq_ds = HybridShardPrefetchDataset(
            banks={"ou_pool": eq_dir},
            node_total_lens={"ou_pool": total_len},
            batch_size=8,
            master_seed=1,
            max_batches=1,
        )
        eq_batch = next(iter(eq_ds)).to(device, non_blocking=False)
        eq_node = ShardPoolProcessNode(
            node_path="ou_pool",
            channels=channels,
            seq_len=seq_len,
            history_len=history_len,
            normalize_prefix_h=normalize_prefix_h,
        ).to(device)
        eq_out = eq_node(
            ProcessState(
                batch_size=8,
                device=device,
                data={},
                y={},
                meta={},
                preloaded_shards=eq_batch.shards,
            ),
            rng=torch.Generator(device=device).manual_seed(1),
        ).data["latent"][:, :, history_len:]
        ref_reordered = raw_eq[eq_batch["ou_pool"].row_ids.to(device=device)]
        ref_out = (
            apply_prefix_h_normalization(ref_reordered, history_len=history_len)[:, :, history_len:]
            if normalize_prefix_h
            else ref_reordered[:, :, history_len:]
        )
        exact_max_abs_diff = float((eq_out - ref_out).abs().max().item())

    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "family": "RegimeOUNode",
        "num_samples_per_class": num_samples,
        "batch_size": batch_size,
        "channels": channels,
        "seq_len": seq_len,
        "history_len": history_len,
        "normalize_prefix_h": normalize_prefix_h,
        "num_workers": num_workers,
        "exact_roundtrip_max_abs_diff": exact_max_abs_diff,
        "online_mean": float(x_online.mean().item()),
        "online_std": float(x_online.std().item()),
        "offline_mean": float(x_offline.mean().item()),
        "offline_std": float(x_offline.std().item()),
        **probe_res,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run matched online-vs-offline fingerprint probe.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-samples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--history-len", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-prefix-h-norm", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--json-output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if args.quick:
        res = run_fingerprint_probe(
            device=device,
            num_samples=128,
            batch_size=32,
            channels=4,
            seq_len=128,
            history_len=32,
            normalize_prefix_h=not args.no_prefix_h_norm,
            num_workers=0,
            seed=args.seed,
        )
    else:
        res = run_fingerprint_probe(
            device=device,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            channels=args.channels,
            seq_len=args.seq_len,
            history_len=args.history_len,
            normalize_prefix_h=not args.no_prefix_h_norm,
            num_workers=args.num_workers,
            seed=args.seed,
        )
    print(json.dumps(res, indent=2))
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
