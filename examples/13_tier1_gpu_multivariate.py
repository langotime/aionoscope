from __future__ import annotations

import torch

from aiono import (
    CausalLaggedSCMNode,
    CointegrationCouplingNode,
    CorrelatedDropoutView,
    DenseLatentView,
    DiscretizationView,
    FunctionalCouplingNode,
    HistoryCropNode,
    IdentityCouplingNode,
    LinearFactorCouplingNode,
    ModelInput,
    PackedMixtureNode,
    PersistentSampleHoldView,
    ProcessGraph,
    RegimeCouplingNode,
    SynthPipeline,
    ViewChain,
    build_tier1_root_mixture,
)


def build_tier1_pipeline(
    *,
    seq_len: int = 256,
    history_len: int = 128,
    channels: int = 4,
) -> SynthPipeline:
    """Build the complete Phase 1 Tier-1 multivariate ``H + L`` pipeline."""
    root_mix = build_tier1_root_mixture(
        seq_len=seq_len,
        history_len=history_len,
        channels=channels,
    )
    coupling_mix = PackedMixtureNode(
        families={
            "identity": IdentityCouplingNode(),
            "linear": LinearFactorCouplingNode(mode="power_law"),
            "dipole": LinearFactorCouplingNode(mode="dipole"),
            "functional": FunctionalCouplingNode(),
            "scm": CausalLaggedSCMNode(history_len=history_len, num_hops=3, min_lag=1, max_lag=12),
            "coint": CointegrationCouplingNode(),
            "regime": RegimeCouplingNode(lag=2),
        },
        output_keys={"latent", "channel_contract"},
        family_key="coupling_family_id",
        history_len=history_len,
    )
    process = ProcessGraph(
        name="Tier1GPUMultivariateDemo",
        outputs={"latent", "channel_contract"},
        base_meta={"seq_len": seq_len, "history_len": history_len, "channels": channels},
        graph=[root_mix, coupling_mix, HistoryCropNode(history_len=history_len)],
    )
    views = {
        "clean": DenseLatentView(),
        "artifacts": ViewChain(
            DenseLatentView(),
            CorrelatedDropoutView(
                point_dropout_prob=0.05,
                block_prob=0.3,
                block_length=12,
                outage_prob=0.3,
                outage_length=16,
                outage_channel_frac=0.5,
                fill_mode="nan",
            ),
            PersistentSampleHoldView(hold_prob=0.25, min_stride=1, max_stride=4),
            DiscretizationView(num_levels=16, mode="uniform", staircase_stride=2),
        ),
    }
    return SynthPipeline(process=process, views=views)


def main() -> None:
    """Generate a deterministic Tier-1 multivariate batch and verify ModelInput firewall."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = build_tier1_pipeline().to(device)
    batch = pipeline(batch_size=16, device=device, batch_seed=2026)

    clean = batch["clean"]
    raw_artifacts = batch["artifacts"]
    # Exercise a mid-window forecasting origin so ModelInput masks future targets.
    assert raw_artifacts.contract is not None
    seq_len = raw_artifacts.x.shape[2]
    forecast_contract = raw_artifacts.contract.replace(
        origin=torch.full((raw_artifacts.x.shape[0],), seq_len // 2, dtype=torch.int64, device=device)
    )
    artifacts = raw_artifacts.with_updates(contract=forecast_contract)
    model_input = ModelInput.from_observation(artifacts)
    assert model_input.contract is not None
    assert torch.isfinite(model_input.x).all()
    assert torch.all(model_input.x[:, :, seq_len // 2 :] == 0.0)
    assert not model_input.contract.is_binary.any()

    replay = pipeline(batch_size=16, device=device, batch_seed=int(raw_artifacts.meta["pipeline_seed"]))[
        "artifacts"
    ]
    torch.testing.assert_close(replay.x, raw_artifacts.x, rtol=0.0, atol=0.0, equal_nan=True)

    print(
        f"device={device} clean_shape={tuple(clean.x.shape)} "
        f"artifacts_shape={tuple(artifacts.x.shape)} "
        f"obs_rate={float(model_input.contract.obs_mask.float().mean().item()):.3f} "
        f"root_counts={artifacts.meta['process']['packed_mixtures']['root_family_id']['family_counts']} "
        f"coupling_counts={artifacts.meta['process']['packed_mixtures']['coupling_family_id']['family_counts']}"
    )


if __name__ == "__main__":
    main()
