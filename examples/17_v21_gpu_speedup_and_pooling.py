from __future__ import annotations

import torch

from aiono import (
    ChannelContract,
    CovariateEffectsNode,
    LinkedDriversNode,
    ModelInput,
    ProcessState,
    SuperBatchPool,
    build_v21_fast_pipeline,
)


def main() -> None:
    """Demonstrate Phase 6A GPU speedups, SuperBatchPool, checkpoint resume, and edge chunking."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = 128
    history_len = 32
    batch_size = 16
    pool_steps = 4

    # 1. Optimized v2.1 fast pipeline (defaults tuned from Nebius H200/H100 Spot ablations).
    pipe = build_v21_fast_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=4,
        active_channels_range=(2, 4),
        permute_channels=True,
        p_future_cut=0.5,
        origin_frac_range=(0.5, 0.5),
    ).to(device)

    # 2. SuperBatchPool amortizes dispatch/sync overhead across pool_steps micro-batches.
    full_batches = list(
        SuperBatchPool(
            pipeline=pipe,
            batch_size=batch_size,
            pool_steps=pool_steps,
            device=device,
            seed=2026,
            max_batches=6,
            clone_slices=False,
        )
    )
    sample_obs = full_batches[0]["cutoff"]
    mi = ModelInput.from_observation(sample_obs)
    assert mi.x.shape == (batch_size, 10, seq_len)
    assert torch.isfinite(mi.x).all()
    prov0 = sample_obs.meta["process"]["provenance"]
    print(
        f"pool_slice0 shape={tuple(sample_obs.x.shape)} "
        f"pool_id={prov0['pool_id']} pool_batch_size={prov0['pool_batch_size']} "
        f"slice_idx={prov0['slice_idx']}"
    )

    # 3. Exact mid-pool checkpoint resume (invariant to start_batch_idx & max_batches).
    resumed_batches = list(
        SuperBatchPool(
            pipeline=pipe,
            batch_size=batch_size,
            pool_steps=pool_steps,
            device=device,
            seed=2026,
            max_batches=6,
            start_batch_idx=3,
        )
    )
    assert len(resumed_batches) == 3
    for offset, resumed_item in enumerate(resumed_batches):
        torch.testing.assert_close(
            resumed_item["cutoff"].x,
            full_batches[3 + offset]["cutoff"].x,
            rtol=0.0,
            atol=0.0,
        )
    print("mid_pool_resume_exact=True")

    # 4. Memory-bounded CovariateEffectsNode edge chunking preserves effective masks & outputs.
    total_len = history_len + seq_len
    roles = tuple(["genuine_driver"] * 6)
    ld = LinkedDriversNode(
        seq_len=seq_len,
        history_len=history_len,
        roles=roles,
        origin_frac_range=(0.5, 0.5),
        pack_families=True,
    ).to(device)
    targets = torch.randn(
        (8, 3, total_len),
        device=device,
        generator=torch.Generator(device=device).manual_seed(17),
    )
    tgt_contract = ChannelContract.default_univariate(8, 3, total_len, device).replace(
        origin=torch.full((8,), history_len + seq_len // 2, dtype=torch.int64, device=device)
    )
    base_state = ld(
        ProcessState(
            batch_size=8,
            device=device,
            data={"latent": targets, "channel_contract": tgt_contract},
            y={},
            meta={"origin_sampled": True},
        ),
        rng=torch.Generator(device=device).manual_seed(19),
    )
    ref_out = CovariateEffectsNode(history_len=history_len, edge_prob=1.0, edge_chunk_size=None).to(
        device
    )(
        ProcessState(
            batch_size=8,
            device=device,
            data=dict(base_state.data),
            y=dict(base_state.y),
            meta=dict(base_state.meta),
        ),
        rng=torch.Generator(device=device).manual_seed(23),
    )
    chk_out = CovariateEffectsNode(history_len=history_len, edge_prob=1.0, edge_chunk_size=2).to(
        device
    )(
        ProcessState(
            batch_size=8,
            device=device,
            data=dict(base_state.data),
            y=dict(base_state.y),
            meta=dict(base_state.meta),
        ),
        rng=torch.Generator(device=device).manual_seed(23),
    )
    max_diff = float((chk_out.data["latent"] - ref_out.data["latent"]).abs().max().item())
    assert torch.equal(
        chk_out.meta["covariate_effects"]["effective_edge_mask"],
        ref_out.meta["covariate_effects"]["effective_edge_mask"],
    )
    print(f"edge_chunk_max_abs_diff={max_diff:.3e}")
    print("phase6a_v21_example_ok=True")


if __name__ == "__main__":
    main()
