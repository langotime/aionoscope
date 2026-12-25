from __future__ import annotations

import torch

from aiono import (
    AdditiveETSNode,
    CausalKernelCouplingNode,
    CausalLaggedSCMNode,
    CausalTimeWarpView,
    CovariateDropoutView,
    DenseLatentView,
    DiscretizationView,
    EXTENDED_GP_KERNELS,
    FFTArmaNode,
    FluidQueueNode,
    ForecastPFNNode,
    HistoryCropNode,
    IntermittentDemandNode,
    LeadingHistoryPadView,
    ModelInput,
    NonSinusoidalWaveNode,
    ObservationLinkView,
    PatchMaskingView,
    PerChannelRootMixtureNode,
    PostCouplingRolePlanner,
    PrefixCensorAmpModView,
    ProcessGraph,
    RandomCausalFilterView,
    RootDirichletMixupNode,
    SpectralGPNode,
    SynthPipeline,
    ViewChain,
)


def main() -> None:
    """Demonstrate Phase 6C: v2.1 online roots, bit-exact causal coupling, safe role planning, and views."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = 96
    history_len = 64
    batch_size = 8

    # 1. Per-channel root mixture combining extended GP, ForecastPFN, and IntermittentDemand.
    mixed_root = PerChannelRootMixtureNode(
        families={
            "gp_rq": SpectralGPNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=1,
                kernels=EXTENDED_GP_KERNELS,
                compositional_prob=0.5,
            ),
            "arma_arfima": FFTArmaNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=1,
                frac_diff_prob=0.5,
                real_pole_prob=0.5,
                seasonal_ma_prob=0.5,
            ),
            "ets_2s": AdditiveETSNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=1,
                seasonal_period_range=(6, 12),
                secondary_seasonal_period_range=(16, 24),
                multiplicative_prob=0.35,
            ),
            "wave_amfm": NonSinusoidalWaveNode(
                seq_len=seq_len,
                history_len=history_len,
                channels=1,
                modes=("polyrhythm", "am_fm"),
            ),
            "intermittent": IntermittentDemandNode(
                seq_len=seq_len, history_len=history_len, channels=1
            ),
            "forecast_pfn": ForecastPFNNode(
                seq_len=seq_len, history_len=history_len, channels=1
            ),
        },
        channels=5,
        emit_family_label=True,
    )

    # 2. Bit-exact causal long-lag coupling + structurally safe post-coupling role planner + crop.
    proc_scm = ProcessGraph(
        name="phase6c_scm_demo",
        outputs={"latent", "channel_contract"},
        graph=[
            mixed_root,
            CausalLaggedSCMNode(
                history_len=history_len,
                num_hops=2,
                max_lag=16,
                num_latent_roots=1,
                per_edge_activations=True,
                distinct_gating_parent=True,
            ),
            PostCouplingRolePlanner(
                seq_len=seq_len,
                history_len=history_len,
                target_prob=0.35,
                known_future_prob=0.5,
            ),
            HistoryCropNode(history_len=history_len),
        ],
    )

    pipe_stream = SynthPipeline(
        process=proc_scm,
        views={
            "stream": ViewChain(
                DenseLatentView(),
                LeadingHistoryPadView(pad_prob=0.5, min_history_len=8),
                PatchMaskingView(mask_prob=0.3, patch_size=16, scope="history"),
                ObservationLinkView(
                    boxcox_prob=0.25,
                    mult_noise_prob=0.25,
                    unit_scale_prob=0.25,
                    count_obs_prob=0.25,
                    negbin_prob=0.5,
                    max_rate=24.0,
                ),
                PrefixCensorAmpModView(
                    censor_prob=0.3, floor_mode="causal_expanding", amp_mod_prob=0.3
                ),
                CausalTimeWarpView(warp_prob=0.3, min_speed=0.6, max_lag=12.0),
                RandomCausalFilterView(filter_prob=0.3, max_taps=8),
                DiscretizationView(duty_period=12, duty_cycle=0.7, duty_mode="markov_renewal"),
                CovariateDropoutView(p_drop_channel=0.15),
            )
        },
    ).to(device)
    obs = pipe_stream(batch_size=batch_size, device=device, batch_seed=2026)["stream"]
    mi = ModelInput.from_observation(obs, mask_unavailable=True, unavailable_fill="nan")
    assert mi.contract is not None

    # 3. Also run coupled FluidQueueNode, RootDirichletMixupNode, and CausalKernelCouplingNode.
    proc_q = ProcessGraph(
        name="phase6c_queue_kernel_demo",
        outputs={"latent", "channel_contract"},
        graph=[
            RootDirichletMixupNode(
                base_root=FluidQueueNode(
                    seq_len=seq_len,
                    history_len=history_len,
                    channels=3,
                    coupled_observables=True,
                ),
                max_components=2,
            ),
            CausalKernelCouplingNode(history_len=history_len, max_lag=48, scale_margin=8),
            HistoryCropNode(history_len=history_len),
        ],
    ).to(device)
    ls_q = proc_q(
        batch_size=batch_size,
        device=device,
        rng=torch.Generator(device=device).manual_seed(2027),
    )
    assert torch.isfinite(ls_q.latent).all()

    print(
        f"device={device} obs_shape={tuple(obs.x.shape)} "
        f"roles_shape={tuple(obs.y['channel_roles'].shape)} "
        f"family_shape={tuple(obs.y['channel_root_family'].shape)} "
        f"queue_shape={tuple(ls_q.latent.shape)} "
        f"origin_fitted={mi.has_origin_fitted_transform}"
    )
    print("phase6c_v21_example_ok=True")


if __name__ == "__main__":
    main()
