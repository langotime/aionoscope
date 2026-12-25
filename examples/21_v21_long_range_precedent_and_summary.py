"""Phase 7B (Wave P2-B): O(L) 3D sparse long-range precedent pipeline & v2.1 summary.

Demonstrates:
  - ``build_v21_long_range_precedent_pipeline`` (visible ``[B, C, L]`` contract,
    shared variate permutation, zero ``HistoryCropNode``, zero ``NormalizeView``)
  - Undistorted ``d``-first log-uniform precedent distance retrieval metadata
  - Causal check: ``do(distractor, zero) == 0.0`` vs ``do(genuine, zero) > 0``
  - Origin-matched shortcut control (``shuffle_covariates_matched``)
  - Bounded-memory ``to_grouped_forecast_batch(norm_scope="none")`` and
    ``extract_grouped_supervision`` (``O(N_targets * horizon)`` direct indexing)

Default CPU run uses ``seq_len=8192, horizon=512``; pass ``--seq-len 1048576``
on CUDA to exercise 1M-length sequences directly.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

import torch

from aiono import (
    COVARIATE_ROLE_TO_ID,
    InterventionSpec,
    LONG_RANGE_ROLE_DISTRACTOR,
    LONG_RANGE_ROLE_GENUINE,
    LongRangePrecedentNode,
    ModelInput,
    ProcessGraph,
    build_v21_long_range_precedent_pipeline,
    extract_grouped_supervision,
    shuffle_covariates_matched,
    to_grouped_forecast_batch,
)


def run_demo(
    *,
    seq_len: int = 8192,
    horizon: int = 512,
    batch_size: int = 4,
    chunk_size: int = 32_768,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run the Phase 7B long-range precedent demonstration and return summary metrics."""
    eff_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dist_hi = min(1_000_000, seq_len - 64)

    # 1. Pipeline with shared variate permutation (default retrieval preset).
    pipeline = build_v21_long_range_precedent_pipeline(
        seq_len=seq_len,
        horizon=horizon,
        num_targets=2,
        num_genuine_precedents=2,
        num_distractor_precedents=2,
        chunk_size=chunk_size,
        distance_range=(100, dist_hi),
        width_range=(1, 64),
        extra_hist_events_range=(0, 2),
        post_event_prob=0.85,
        output_dtype=dtype,
        permute_channels=True,
        p_future_cut=0.5,
    )
    out = pipeline(
        batch_size=batch_size,
        device=eff_device,
        rng=torch.Generator(device=eff_device).manual_seed(2026),
    )
    obs = out["clean"]
    assert "cutoff" in out and out["cutoff"].contract is not None
    lr_meta = obs.meta["process"]["long_range_precedent"]
    dists = lr_meta["primary_distances"].double()
    assert obs.contract is not None
    assert "channel_roles" in obs.y
    assert (obs.y["channel_roles"] == COVARIATE_ROLE_TO_ID[LONG_RANGE_ROLE_GENUINE]).sum(dim=-1).eq(2).all()
    assert (obs.y["channel_roles"] == COVARIATE_ROLE_TO_ID[LONG_RANGE_ROLE_DISTRACTOR]).sum(dim=-1).eq(2).all()

    # 2. Causal check: do(distractor, zero) == 0.0 vs do(genuine, zero) > 0.
    node = LongRangePrecedentNode(
        seq_len=seq_len,
        horizon=horizon,
        num_targets=2,
        num_genuine_precedents=2,
        num_distractor_precedents=2,
        chunk_size=chunk_size,
        distance_range=(100, dist_hi),
        width_range=(1, 64),
        extra_hist_events_range=(0, 2),
        post_event_prob=1.0,
        output_dtype=dtype,
        node_name="lr_demo",
    )
    graph = ProcessGraph(
        name="LRDemoCausal", outputs={"latent", "channel_contract"}, graph=node
    )
    fact = graph(
        batch_size=batch_size,
        device=eff_device,
        rng=torch.Generator(device=eff_device).manual_seed(2027),
    )
    cf_dist = graph(
        batch_size=batch_size,
        device=eff_device,
        rng=torch.Generator(device=eff_device).manual_seed(2027),
        interventions=(InterventionSpec(target_channel=4, mode="zero", node_name="lr_demo"),),
    )
    cf_gen = graph(
        batch_size=batch_size,
        device=eff_device,
        rng=torch.Generator(device=eff_device).manual_seed(2027),
        interventions=(InterventionSpec(target_channel=2, mode="zero", node_name="lr_demo"),),
    )
    assert fact.latent is not None and cf_dist.latent is not None and cf_gen.latent is not None
    dist_delta = float((cf_dist.latent[:, :2, :] - fact.latent[:, :2, :]).abs().max().item())
    gen_delta = float((cf_gen.latent[:, :2, :] - fact.latent[:, :2, :]).abs().max().item())
    assert dist_delta == 0.0
    assert gen_delta > 0.0

    # 3. Matched covariate shuffle control (shared horizon avoids singleton strata).
    shuf_obs = shuffle_covariates_matched(
        obs,
        mode="covariates_only_stratified",
        rng=torch.Generator(device=eff_device).manual_seed(2028),
    )
    tgt_mask_3d = obs.contract.target_mask[:, :, None].expand_as(obs.x)
    assert torch.equal(shuf_obs.x[tgt_mask_3d], obs.x[tgt_mask_3d])

    # 4. Trainer-owned scaling adapter + O(N_targets * horizon) supervision extraction.
    mi = ModelInput.from_observation(obs)
    ctx_len = min(8192, seq_len - horizon)
    gb = to_grouped_forecast_batch(
        mi,
        context_len=ctx_len,
        horizon=horizon,
        norm_scope="none",
        use_arcsinh=False,
    )
    sup = extract_grouped_supervision(obs, gb)
    assert sup.target_future.shape == (batch_size * 2, horizon)
    assert bool(sup.loss_mask.all().item())

    summary = {
        "device": str(eff_device),
        "shape": tuple(obs.x.shape),
        "dtype": str(obs.x.dtype),
        "min_dist": int(dists.min().item()),
        "median_dist": int(dists.median().item()),
        "max_dist": int(dists.max().item()),
        "do_distractor_max_delta": dist_delta,
        "do_genuine_max_delta": gen_delta,
        "grouped_rows": int(gb.x.shape[0]),
        "grouped_context_len": ctx_len,
        "supervision_shape": tuple(sup.target_future.shape),
        "labels": sorted(obs.y.keys()),
    }
    print(
        f"device={summary['device']} shape={summary['shape']} dtype={summary['dtype']} "
        f"dist=[{summary['min_dist']}, med={summary['median_dist']}, {summary['max_dist']}] "
        f"do_dist={summary['do_distractor_max_delta']:.1f} "
        f"do_gen={summary['do_genuine_max_delta']:.3f} "
        f"grouped_ctx={summary['grouped_context_len']} sup={summary['supervision_shape']}"
    )
    print("phase7b_v21_example_ok=True")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 7B long-range precedent example.")
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--horizon", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=32_768)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args(argv)
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    run_demo(
        seq_len=args.seq_len,
        horizon=args.horizon,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        dtype=dtype,
    )


if __name__ == "__main__":
    main()
