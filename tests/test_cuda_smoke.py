from __future__ import annotations

import pytest
import torch

from aiono import (
    CausalLaggedSCMNode,
    ChannelContract,
    CointegrationCouplingNode,
    CorrelatedDropoutView,
    DenseLatentView,
    DiscretizationView,
    ECGLeadsView,
    FunctionalCouplingNode,
    HistoryCropNode,
    LinearFactorCouplingNode,
    MissingnessView,
    ModelInput,
    NormalizeView,
    Observation,
    PackedMixtureNode,
    PersistentSampleHoldView,
    ProcessGraph,
    ProcessOp,
    ProcessState,
    RegimeCouplingNode,
    SynthPipeline,
    ViewChain,
    build_tier1_root_mixture,
)
from aiono.core.rng import rng_is_initial_state
from tests.test_causality_harness import assert_causal_operator


class _CudaWaveFamily(ProcessOp):
    def __init__(self, *, seq_len: int, channels: int, scale: float) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.channels = channels
        self.scale = scale

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        x = (
            torch.randn(
                (state.batch_size, self.channels, self.seq_len),
                generator=rng,
                device=state.device,
                dtype=torch.float32,
            )
            * self.scale
        )  # [b_k, C, L]
        contract = ChannelContract.default_univariate(
            state.batch_size, self.channels, self.seq_len, state.device
        ).replace(
            origin=torch.full(
                (state.batch_size,), self.seq_len // 2, dtype=torch.int64, device=state.device
            )
        )
        state.data["latent"] = x
        state.data["channel_contract"] = contract
        state.y["scale_tag"] = torch.full(
            (state.batch_size,), self.scale, dtype=torch.float32, device=state.device
        )
        return state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_phase0_contracts_packed_mixture_rng_and_causality() -> None:
    unindexed = torch.device("cuda")
    indexed = torch.device("cuda:0")

    # 1. rng_is_initial_state works on CUDA generators
    gen = torch.Generator(device=indexed).manual_seed(42)
    assert rng_is_initial_state(gen)
    _ = torch.randn((4,), generator=gen, device=indexed)
    assert not rng_is_initial_state(gen)

    # 2. PackedMixtureNode + SynthPipeline on un-indexed torch.device("cuda")
    mixture = PackedMixtureNode(
        families={
            "a": _CudaWaveFamily(seq_len=32, channels=3, scale=1.0),
            "b": _CudaWaveFamily(seq_len=32, channels=3, scale=2.0),
        },
        weights=[0.5, 0.5],
        output_keys={"latent", "channel_contract"},
        history_len=8,
    )
    process = ProcessGraph(
        name="CudaPhase0",
        outputs={"latent", "channel_contract"},
        graph=[mixture],
    )
    pipeline = SynthPipeline(
        process=process,
        views={
            "norm": ViewChain(
                DenseLatentView(),
                MissingnessView(dropout_prob=0.1, gap_prob=0.2, gap_length=3, hold_prob=0.1),
                NormalizeView(),
            ),
            "ecg": ECGLeadsView(
                A0=torch.eye(3, device=indexed),
                jitter_std=0.0,
                max_delay=2,
                causal_only=True,
            ),
        },
    ).to(unindexed)

    # Explicit batch_seed replay on un-indexed cuda device
    batch_a = pipeline(batch_size=8, device=unindexed, batch_seed=98765)
    batch_b = pipeline(batch_size=8, device=indexed, batch_seed=98765)
    obs_a = batch_a["norm"]
    obs_b = batch_b["norm"]
    assert obs_a.x.device == indexed
    assert obs_a.contract is not None
    torch.testing.assert_close(obs_a.x, obs_b.x, rtol=0.0, atol=0.0)
    assert obs_a.meta["process"]["pipeline_seed_mode"] == "counter"

    # ModelInput masks unavailable post-origin targets on CUDA
    mi = ModelInput.from_observation(obs_a)
    assert mi.x.device == indexed
    assert torch.all(mi.x[:, :, 16:] == 0.0)

    # Advancing CUDA generator produces distinct replayable pipeline_seeds
    cuda_gen = torch.Generator(device=indexed).manual_seed(77)
    call1 = pipeline(batch_size=4, device=indexed, rng=cuda_gen)["norm"]
    call2 = pipeline(batch_size=4, device=indexed, rng=cuda_gen)["norm"]
    assert call1.meta["pipeline_seed"] != call2.meta["pipeline_seed"]
    assert call1.meta["process"]["pipeline_seed_mode"] == "v1_rng_split"
    assert call2.meta["process"]["pipeline_seed_mode"] == "counter"
    replay2 = pipeline(batch_size=4, device=indexed, batch_seed=call2.meta["pipeline_seed"])["norm"]
    torch.testing.assert_close(replay2.x, call2.x, rtol=0.0, atol=0.0)

    # Causality check directly on CUDA
    sig = torch.randn((4, 3, 32), device=indexed, generator=torch.Generator(device=indexed).manual_seed(5))
    contract = ChannelContract.default_univariate(4, 3, 32, indexed).replace(
        origin=torch.full((4,), 16, dtype=torch.int64, device=indexed)
    )
    assert_causal_operator(
        lambda t, rng: NormalizeView()(
            Observation(x=t, y={}, meta={"process": {"process": "D"}}, contract=contract)
        ).x,
        sig,
        origins=16,
        seed=5,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_phase1_tier1_roots_couplings_and_artifacts() -> None:
    device = torch.device("cuda:0")
    history_len = 32
    seq_len = 128
    channels = 4
    batch_size = 32

    root_mix = build_tier1_root_mixture(
        seq_len=seq_len,
        history_len=history_len,
        channels=channels,
    )
    coupling_mix = PackedMixtureNode(
        families={
            "linear": LinearFactorCouplingNode(mode="power_law"),
            "func": FunctionalCouplingNode(),
            "scm": CausalLaggedSCMNode(history_len=history_len, num_hops=2, min_lag=1, max_lag=8),
            "coint": CointegrationCouplingNode(),
            "regime": RegimeCouplingNode(lag=2),
        },
        output_keys={"latent", "channel_contract"},
        family_key="coupling_family_id",
        history_len=history_len,
    )
    process = ProcessGraph(
        name="CudaPhase1Tier1",
        outputs={"latent", "channel_contract"},
        graph=[root_mix, coupling_mix, HistoryCropNode(history_len=history_len)],
    )
    pipeline = SynthPipeline(
        process=process,
        views={
            "artifacts": ViewChain(
                DenseLatentView(),
                CorrelatedDropoutView(
                    point_dropout_prob=0.05,
                    block_prob=0.3,
                    block_length=6,
                    outage_prob=0.3,
                    outage_length=8,
                    fill_mode="nan",
                ),
                PersistentSampleHoldView(hold_prob=0.25, min_stride=1, max_stride=4),
                DiscretizationView(num_levels=16, mode="uniform", staircase_stride=2),
            )
        },
    ).to(device)

    obs_a = pipeline(batch_size=batch_size, device=device, batch_seed=2026)["artifacts"]
    obs_b = pipeline(batch_size=batch_size, device=device, batch_seed=2026)["artifacts"]
    assert obs_a.x.shape == (batch_size, channels, seq_len)
    assert obs_a.x.device == device
    torch.testing.assert_close(obs_a.x, obs_b.x, rtol=0.0, atol=0.0, equal_nan=True)
    assert obs_a.contract is not None
    assert not obs_a.contract.is_binary.any()
    mi = ModelInput.from_observation(obs_a)
    assert torch.isfinite(mi.x).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_phase1_every_operator_parity_and_determinism() -> None:
    from aiono import (
        AdditiveETSNode,
        AnalyticMorphPulseNode,
        CounterResetNode,
        FFTArmaNode,
        GarchNode,
        HeavyTailNode,
        IdentityCouplingNode,
        JumpDiffusionNode,
        NonSinusoidalWaveNode,
        RegimeOUNode,
        SpectralGPNode,
        SpikeEventNode,
        StepChangepointNode,
        StochasticVolNode,
        TSINode,
    )
    from aiono.processes._scan import blelloch_affine_scan, parallel_markov_chain

    device = torch.device("cuda:0")
    history_len = 32
    seq_len = 128
    total_len = history_len + seq_len
    channels = 4
    batch_size = 16

    # 1. Blelloch scan exactness on CUDA (fp32 & fp64, oscillatory + zero resets)
    gen = torch.Generator(device=device).manual_seed(11)
    a = -0.95 + 1.90 * torch.rand((4, 3, 257), generator=gen, device=device, dtype=torch.float64)
    b = torch.randn((4, 3, 257), generator=gen, device=device, dtype=torch.float64)
    y0 = torch.randn((4, 3), generator=gen, device=device, dtype=torch.float64)
    out64 = blelloch_affine_scan(a, b, y0, use_float64=True)
    ref_acc = y0.clone()
    ref_steps = []
    for idx in range(257):
        ref_acc = a[..., idx] * ref_acc + b[..., idx]
        ref_steps.append(ref_acc)
    ref64 = torch.stack(ref_steps, dim=-1)
    assert float((out64 - ref64).abs().max().item()) < 1e-11
    out32 = blelloch_affine_scan(a.float(), b.float(), y0.float())
    assert float((out32 - ref64.float()).abs().max().item()) < 1e-5

    # 2. Parallel Markov chain determinism on CUDA
    trans = torch.tensor([[0.9, 0.1], [0.05, 0.95]], device=device).expand(batch_size, 2, 2).contiguous()
    init = torch.zeros((batch_size,), dtype=torch.int64, device=device)
    mc1 = parallel_markov_chain(trans, init, total_len, rng=torch.Generator(device=device).manual_seed(9))
    mc2 = parallel_markov_chain(trans, init, total_len, rng=torch.Generator(device=device).manual_seed(9))
    torch.testing.assert_close(mc1, mc2, rtol=0, atol=0)

    # 3. Every individual Tier-1 root on CUDA: finite, exact shape, deterministic
    roots = [
        SpectralGPNode(seq_len=seq_len, history_len=history_len, channels=channels),
        FFTArmaNode(seq_len=seq_len, history_len=history_len, channels=channels, diff_prob=0.2),
        TSINode(seq_len=seq_len, history_len=history_len, channels=channels),
        RegimeOUNode(seq_len=seq_len, history_len=history_len, channels=channels),
        GarchNode(seq_len=seq_len, history_len=history_len, channels=channels),
        StochasticVolNode(seq_len=seq_len, history_len=history_len, channels=channels),
        AdditiveETSNode(seq_len=seq_len, history_len=history_len, channels=channels),
        JumpDiffusionNode(seq_len=seq_len, history_len=history_len, channels=channels),
        HeavyTailNode(seq_len=seq_len, history_len=history_len, channels=channels),
        StepChangepointNode(seq_len=seq_len, history_len=history_len, channels=channels),
        SpikeEventNode(seq_len=seq_len, history_len=history_len, channels=channels),
        NonSinusoidalWaveNode(seq_len=seq_len, history_len=history_len, channels=channels),
        CounterResetNode(seq_len=seq_len, history_len=history_len, channels=channels),
        AnalyticMorphPulseNode(seq_len=seq_len, history_len=history_len, channels=channels),
    ]
    for node in roots:
        st_a = ProcessState(batch_size=batch_size, device=device, data={}, y={}, meta={})
        st_b = ProcessState(batch_size=batch_size, device=device, data={}, y={}, meta={})
        lat_a = node(st_a, rng=torch.Generator(device=device).manual_seed(2026)).data["latent"]
        lat_b = node(st_b, rng=torch.Generator(device=device).manual_seed(2026)).data["latent"]
        assert lat_a.shape == (batch_size, channels, total_len)
        assert torch.isfinite(lat_a).all(), f"CUDA non-finite output in {node.__class__.__name__}"
        torch.testing.assert_close(lat_a, lat_b, rtol=0.0, atol=0.0)

    # 4. Every individual Tier-1 coupling on CUDA: finite + causal
    sig = torch.randn((batch_size, channels, total_len), device=device, generator=torch.Generator(device=device).manual_seed(3))
    contract = ChannelContract.default_univariate(batch_size, channels, total_len, device).replace(
        origin=torch.full((batch_size,), history_len + seq_len // 2, dtype=torch.int64, device=device)
    )
    couplings = [
        IdentityCouplingNode(),
        LinearFactorCouplingNode(mode="dominant"),
        LinearFactorCouplingNode(mode="uniform"),
        LinearFactorCouplingNode(mode="power_law"),
        LinearFactorCouplingNode(mode="dipole"),
        FunctionalCouplingNode(),
        CausalLaggedSCMNode(history_len=history_len, num_hops=3, min_lag=1, max_lag=8),
        CointegrationCouplingNode(),
        RegimeCouplingNode(lag=2),
    ]
    for op in couplings:
        assert_causal_operator(
            lambda t, rng, n=op: n(
                ProcessState(
                    batch_size=t.shape[0],
                    device=t.device,
                    data={"latent": t, "channel_contract": contract},
                    y={},
                    meta={},
                ),
                rng=rng,
            ).data["latent"],
            sig,
            origins=[history_len, history_len + seq_len // 2],
            seed=7,
        )

    # 5. DiscretizationView modes on CUDA never flip is_binary
    obs = Observation(x=sig[:, :, history_len:], y={}, meta={"process": {"process": "D"}}, contract=ChannelContract.default_univariate(batch_size, channels, seq_len, device))
    for mode in ("uniform", "fixed_quantile", "causal_quantile", "power_law"):
        out = DiscretizationView(num_levels=2, mode=mode)(obs, rng=torch.Generator(device=device).manual_seed(5))
        assert out.contract is not None and not out.contract.is_binary.any()
        assert torch.isfinite(out.x).all()

    # 6. Full Tier-1 pipeline under ambient bf16/fp16 autocast on un-indexed cuda device
    root_mix = build_tier1_root_mixture(seq_len=seq_len, history_len=history_len, channels=channels)
    coupling_mix = PackedMixtureNode(
        families={
            "linear": LinearFactorCouplingNode(mode="power_law"),
            "dipole": LinearFactorCouplingNode(mode="dipole"),
            "scm": CausalLaggedSCMNode(history_len=history_len, num_hops=3, min_lag=1, max_lag=8),
            "coint": CointegrationCouplingNode(),
            "regime": RegimeCouplingNode(lag=2),
        },
        output_keys={"latent", "channel_contract"},
        family_key="coupling_family_id",
        history_len=history_len,
    )
    amp_graph = ProcessGraph(
        name="CudaAmpTier1",
        outputs={"latent", "channel_contract"},
        graph=[root_mix, coupling_mix, HistoryCropNode(history_len=history_len)],
    ).to(torch.device("cuda"))
    for amp_dtype in (torch.bfloat16, torch.float16):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            ls = amp_graph(batch_size=24, device=torch.device("cuda"), rng=torch.Generator(device=device).manual_seed(17))
        assert ls.latent is not None and ls.latent.dtype == torch.float32
        assert torch.isfinite(ls.latent).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_phase2_covariates_interventions_and_controls() -> None:
    from aiono import (
        InterventionSpec,
        build_tier1_covariate_pipeline,
        shuffle_covariates_matched,
    )

    device = torch.device("cuda:0")
    pipe = build_tier1_covariate_pipeline(
        seq_len=128,
        history_len=32,
        num_targets=2,
        num_covariates=5,
        origin_frac_range=(0.5, 0.5),
        p_future_cut=0.8,
    ).to(device)

    # 1. Deterministic replay on CUDA
    fact_a = pipe(batch_size=16, device=device, batch_seed=4242)["cutoff"]
    fact_b = pipe(batch_size=16, device=device, batch_seed=4242)["cutoff"]
    torch.testing.assert_close(fact_a.x, fact_b.x, rtol=0.0, atol=0.0)
    assert fact_a.x.device == device
    assert fact_a.contract is not None

    # 2. Exact do(independent_decoy) == 0.0 on targets; do(genuine_driver) > 0.0
    cf_decoy = pipe(
        batch_size=16,
        device=device,
        batch_seed=4242,
        interventions=(InterventionSpec(target_channel=6, mode="constant", value=9.0),),
    )["clean"]
    fact_clean = pipe(batch_size=16, device=device, batch_seed=4242)["clean"]
    assert float((cf_decoy.x[:, :2, :] - fact_clean.x[:, :2, :]).abs().max().item()) == 0.0
    assert float((cf_decoy.x[:, 6, :] - fact_clean.x[:, 6, :]).abs().max().item()) > 0.0

    cf_drv = pipe(
        batch_size=16,
        device=device,
        batch_seed=4242,
        interventions=(InterventionSpec(target_channel=2, mode="shift", value=7.0),),
    )["clean"]
    assert float((cf_drv.x[:, :2, :] - fact_clean.x[:, :2, :]).abs().max().item()) > 0.0

    # 3. ModelInput firewall + FutureCutoffView + matched shuffle on CUDA
    mi = ModelInput.from_observation(fact_a)
    assert torch.isfinite(mi.x).all()
    assert mi.x.device == device

    s_ind = shuffle_covariates_matched(
        fact_a, rng=torch.Generator(device=device).manual_seed(5), mode="per_channel_independent"
    )
    s_cov = shuffle_covariates_matched(
        fact_a, rng=torch.Generator(device=device).manual_seed(6), mode="covariates_only_stratified"
    )
    torch.testing.assert_close(s_cov.x[:, :2, :], fact_a.x[:, :2, :], rtol=0.0, atol=0.0)
    assert s_ind.x.device == device

    # 4. Ambient bf16 autocast keeps Phase 2 outputs finite fp32
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        amp_obs = pipe(batch_size=16, device=torch.device("cuda"), batch_seed=5151)["clean"]
    assert amp_obs.x.dtype == torch.float32
    assert torch.isfinite(amp_obs.x).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_phase3_hybrid_shards_and_oracle_hygiene(tmp_path) -> None:
    from aiono import (
        HybridShardPrefetchDataset,
        build_hybrid_multivariate_pipeline,
        make_hybrid_dataloader,
    )
    from aiono.offline import build_chaotic_ode_bank, build_exact_gp_bank

    device = torch.device("cuda:0")
    ode_dir = tmp_path / "ode_bank"
    gp_dir = tmp_path / "gp_bank"
    stage_dir = tmp_path / "nvme_stage"

    m_ode = build_chaotic_ode_bank(
        ode_dir,
        split="train",
        num_trajectories=64,
        channels=4,
        total_len=160,
        min_history_len=32,
        burn_in=40,
        device=device,
        master_seed=101,
    )
    build_exact_gp_bank(
        gp_dir,
        split="train",
        num_trajectories=16,
        channels=4,
        total_len=160,
        min_history_len=32,
        device=device,
        master_seed=102,
    )

    ds = HybridShardPrefetchDataset(
        banks={"offline": ode_dir},
        node_total_lens={"offline": 160},
        staging_dir=stage_dir,
        batch_size=16,
        master_seed=777,
        max_batches=2,
        world_size=1,
        rank=0,
    )
    loader = make_hybrid_dataloader(ds, num_workers=2, prefetch_factor=2, pin_memory=True)
    pipe = build_hybrid_multivariate_pipeline(
        seq_len=128,
        history_len=32,
        channels=4,
        offline_node_path="offline",
        offline_expected_manifest_sha256=m_ode.manifest_sha256,
        online_weight=0.5,
        offline_weight=0.5,
        with_coupling=True,
        with_covariates=True,
        p_future_cut=0.5,
    ).to(device)

    seen_rows: set[int] = set()
    for cpu_batch in loader:
        assert cpu_batch["offline"].data.is_pinned()
        gpu_batch = cpu_batch.to(device, non_blocking=True)
        assert gpu_batch["offline"].data.device == device
        assert gpu_batch["offline"].row_ids.device.type == "cpu"
        obs = pipe(
            batch_size=16,
            device=torch.device("cuda"),
            batch_seed=5000 + cpu_batch.global_batch_id,
            preloaded_shards=gpu_batch,
        )["cutoff"]
        assert obs.x.device == device
        assert obs.x.dtype == torch.float32
        assert torch.isfinite(obs.x).all()
        mi = ModelInput.from_observation(obs)
        assert torch.isfinite(mi.x).all()
        assert cpu_batch["offline"].reuse_stats["within_batch_duplicates"] == 0
        seen_rows.update(cpu_batch["offline"].row_ids.tolist())
    assert len(seen_rows) == 32

    # Regression: standalone offline_only ShardPoolProcessNode feeding a downstream
    # GPU PackedMixtureNode must slice CPU __samples__ provenance tensors cleanly.
    off_ds = HybridShardPrefetchDataset(
        banks={"offline": ode_dir},
        node_total_lens={"offline": 160},
        staging_dir=stage_dir,
        batch_size=16,
        master_seed=888,
        max_batches=1,
    )
    off_gpu = next(iter(off_ds)).to(device, non_blocking=False)
    off_pipe = build_hybrid_multivariate_pipeline(
        seq_len=128,
        history_len=32,
        channels=4,
        offline_node_path="offline",
        offline_expected_manifest_sha256=m_ode.manifest_sha256,
        online_weight=0.0,
        offline_weight=1.0,
        with_coupling=True,
        with_covariates=True,
        p_future_cut=0.5,
    ).to(device)
    off_obs = off_pipe(
        batch_size=16,
        device=device,
        batch_seed=6000,
        preloaded_shards=off_gpu,
    )["cutoff"]
    assert off_obs.x.device == device
    assert torch.isfinite(off_obs.x).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_phase5_v2_p0_correctness_and_hygiene() -> None:
    from aiono import (
        AdditiveETSNode,
        CointegrationCouplingNode,
        CointegrationRootNode,
        ColoredNoiseView,
        DiscretizationView,
        FunctionalCouplingNode,
        InterventionSpec,
        JumpDiffusionNode,
        LinearFactorCouplingNode,
        ModelInput,
        NonSinusoidalWaveNode,
        NormalizeView,
        RegimeCouplingNode,
        SpectralGPNode,
        TSINode,
        VariableChannelCountNode,
        ViewChain,
        build_v2_covariate_pipeline,
        shuffle_covariates_matched,
    )

    device = torch.device("cuda:0")
    batch_size, seq_len, history_len = 16, 128, 32
    total_len = history_len + seq_len

    # 1. v2 preset + shared VariatePermutationView + sanitized ModelInput + counterfactual + shuffle
    pipe = build_v2_covariate_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=4,
        active_channels_range=(2, 4),
        permute_channels=True,
        p_future_cut=0.8,
        origin_frac_range=(0.5, 0.5),
    ).to(device)
    batch = pipe(batch_size=batch_size, device=device, batch_seed=9090)
    clean_obs = batch["clean"]
    cut_obs = batch["cutoff"]
    torch.testing.assert_close(
        clean_obs.view_meta("VariatePermutationView")["perm"],
        cut_obs.view_meta("VariatePermutationView")["perm"],
        rtol=0,
        atol=0,
    )
    assert "channel_roles" in clean_obs.y and "covariate_roles" not in clean_obs.y
    mi_zero = ModelInput.from_observation(cut_obs, unavailable_fill="zero")
    mi_nan = ModelInput.from_observation(cut_obs, unavailable_fill="nan")
    assert mi_zero.available_mask is not None and mi_zero.contract is not None
    assert torch.equal(mi_zero.contract.obs_mask, mi_zero.available_mask)
    assert torch.isnan(mi_nan.x[~mi_zero.available_mask]).all()
    assert torch.isfinite(mi_zero.x).all()

    cf_obs = pipe(
        batch_size=batch_size,
        device=device,
        batch_seed=9090,
        interventions=(InterventionSpec(target_channel=9, mode="constant", value=11.0),),
    )["clean"]
    inv_perm = clean_obs.view_meta("VariatePermutationView")["inv_perm"]
    inv_3d = inv_perm[:, :, None].expand_as(clean_obs.x)
    assert float(
        (
            torch.gather(cf_obs.x, 1, inv_3d)[:, :4, :]
            - torch.gather(clean_obs.x, 1, inv_3d)[:, :4, :]
        )
        .abs()
        .max()
        .item()
    ) == 0.0

    shuf = shuffle_covariates_matched(
        clean_obs,
        rng=torch.Generator(device=device).manual_seed(7),
        mode="covariates_only_stratified",
    )
    assert shuf.meta["control"]["unpermuted_for_shuffle"] is True

    # 2. Non-contiguous active-subspace couplings + FunctionalCouplingNode + VariableChannelCountNode
    mask_nc = torch.tensor(
        [[True, False, True, False, True]] * batch_size, dtype=torch.bool, device=device
    )
    sig_nc = torch.randn(
        (batch_size, 5, total_len), generator=torch.Generator(device=device).manual_seed(11), device=device
    )
    c_nc = ChannelContract.default_univariate(batch_size, 5, total_len, device).replace(
        channel_mask=mask_nc, target_mask=mask_nc.clone()
    )
    for op in (
        LinearFactorCouplingNode(mode="uniform"),
        LinearFactorCouplingNode(mode="power_law"),
        LinearFactorCouplingNode(mode="dipole"),
        RegimeCouplingNode(lag=2),
        FunctionalCouplingNode(max_lag=4, history_len=history_len),
    ):
        res = op(
            ProcessState(
                batch_size=batch_size,
                device=device,
                data={"latent": sig_nc.clone(), "channel_contract": c_nc},
                y={},
                meta={},
            ),
            rng=torch.Generator(device=device).manual_seed(12),
        )
        assert torch.isfinite(res.data["latent"]).all()
        assert torch.all(res.data["latent"][:, [1, 3], :] == 0.0)

    v_res = VariableChannelCountNode(min_channels=1, max_channels=3, contiguous=False)(
        ProcessState(batch_size=batch_size, device=device, data={"latent": sig_nc}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(13),
    )
    assert bool((v_res.data["channel_contract"].channel_mask.sum(dim=1) <= 3).all().item())

    # 3. CointegrationRootNode & preserve_residuals=True on integrated JumpDiffusionNode
    cr = CointegrationRootNode(seq_len=seq_len, history_len=history_len, channels=4, rank=2)(
        ProcessState(batch_size=batch_size, device=device, data={}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(14),
    )
    assert torch.isfinite(cr.data["latent"]).all()
    jd = JumpDiffusionNode(seq_len=seq_len, history_len=history_len, channels=4, integrate=True)(
        ProcessState(batch_size=batch_size, device=device, data={}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(15),
    )
    cp = CointegrationCouplingNode(rank=2, preserve_residuals=True, history_len=history_len)(
        jd, rng=torch.Generator(device=device).manual_seed(16)
    )
    assert torch.isfinite(cp.data["latent"]).all()

    # 4. Hygiene views & roots under .bfloat16()
    hyg = ViewChain(
        ColoredNoiseView(alpha=1.0, noise_std=0.2),
        NormalizeView(use_arcsinh=True, center_constant_channels=True),
        DiscretizationView(mode="causal_quantile", num_levels=8),
    )(clean_obs, rng=torch.Generator(device=device).manual_seed(17))
    assert torch.isfinite(hyg.x).all()

    for cls, kwargs in (
        (SpectralGPNode, {"seq_len": seq_len, "history_len": history_len, "channels": 2, "lengthscale_frac_range": (0.05, 0.25)}),
        (TSINode, {"seq_len": seq_len, "history_len": history_len, "channels": 2}),
        (NonSinusoidalWaveNode, {"seq_len": seq_len, "history_len": history_len, "channels": 2}),
        (AdditiveETSNode, {"seq_len": seq_len, "history_len": history_len, "channels": 2, "seasonal_period_range": (4, 16)}),
    ):
        node = cls(**kwargs).to(device=device).bfloat16()
        out = node(
            ProcessState(batch_size=8, device=device, data={}, y={}, meta={}),
            rng=torch.Generator(device=device).manual_seed(18),
        ).data["latent"]
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()
        if hasattr(node, "time_idx"):
            assert node.time_idx.dtype == torch.int64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_phase6a_fast_pipeline_pooling_chunking_and_resume() -> None:
    from aiono import (
        CovariateEffectsNode,
        LinkedDriversNode,
        ModelInput,
        SuperBatchPool,
        build_v2_fast_pipeline,
    )

    device = torch.device("cuda:0")
    batch_size, seq_len, history_len = 16, 128, 32
    total_len = history_len + seq_len

    pipe = build_v2_fast_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=4,
        p_future_cut=0.5,
        permute_channels=True,
        edge_chunk_size=2,
    ).to(device)

    full = list(
        SuperBatchPool(
            pipeline=pipe,
            batch_size=batch_size,
            pool_steps=4,
            device=device,
            seed=202606,
            max_batches=8,
        )
    )
    resumed = list(
        SuperBatchPool(
            pipeline=pipe,
            batch_size=batch_size,
            pool_steps=4,
            device=device,
            seed=202606,
            max_batches=8,
            start_batch_idx=3,
        )
    )
    assert len(full) == 8 and len(resumed) == 5
    for offset, r_batch in enumerate(resumed):
        u_batch = full[3 + offset]
        torch.testing.assert_close(r_batch["cutoff"].x, u_batch["cutoff"].x, rtol=0.0, atol=0.0)
        mi = ModelInput.from_observation(r_batch["cutoff"])
        assert mi.x.device == device and torch.isfinite(mi.x).all()

    # Verify chunked vs unchunked CovariateEffectsNode parity on CUDA
    roles = tuple(["genuine_driver"] * 6)
    ld = LinkedDriversNode(
        seq_len=seq_len,
        history_len=history_len,
        roles=roles,
        origin_frac_range=(0.5, 0.5),
        pack_families=True,
    ).to(device)
    targets = torch.randn(
        (batch_size, 3, total_len),
        device=device,
        generator=torch.Generator(device=device).manual_seed(31),
    )
    tgt_c = ChannelContract.default_univariate(batch_size, 3, total_len, device).replace(
        origin=torch.full((batch_size,), history_len + seq_len // 2, dtype=torch.int64, device=device)
    )
    base_st = ld(
        ProcessState(
            batch_size=batch_size,
            device=device,
            data={"latent": targets, "channel_contract": tgt_c},
            y={},
            meta={"origin_sampled": True, "_rng_owned_by_graph": True},
        ),
        rng=torch.Generator(device=device).manual_seed(32),
    )
    ref = CovariateEffectsNode(history_len=history_len, edge_prob=1.0, edge_chunk_size=None).to(device)(
        ProcessState(
            batch_size=batch_size,
            device=device,
            data=dict(base_st.data),
            y=dict(base_st.y),
            meta=dict(base_st.meta),
        ),
        rng=torch.Generator(device=device).manual_seed(33),
    )
    chk = CovariateEffectsNode(history_len=history_len, edge_prob=1.0, edge_chunk_size=2).to(device)(
        ProcessState(
            batch_size=batch_size,
            device=device,
            data=dict(base_st.data),
            y=dict(base_st.y),
            meta=dict(base_st.meta),
        ),
        rng=torch.Generator(device=device).manual_seed(33),
    )
    torch.testing.assert_close(chk.data["latent"], ref.data["latent"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        chk.meta["covariate_effects"]["effective_edge_mask"],
        ref.meta["covariate_effects"]["effective_edge_mask"],
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_phase6b_calendar_categorical_and_grouped_adapter() -> None:
    from aiono import (
        CalendarProfileNode,
        ModelInput,
        SuperBatchPool,
        TargetEncodeCategoricalView,
        build_calendar_features,
        build_v2_ciproto_compatible_pipeline,
        extract_grouped_supervision,
        sample_calendar_timeline,
        to_grouped_forecast_batch,
    )

    device = torch.device("cuda:0")
    cpu = torch.device("cpu")

    # 1. Exact CPU vs CUDA parity of build_calendar_features on identical int64 timestamps.
    for freq in ("h", "D", "W", "ME", "QE"):
        days_cpu, secs_cpu, _, _ = sample_calendar_timeline(
            8,
            seq_len=64,
            history_len=16,
            freq=freq,
            start_year_range=(1965, 2030),
            rng=torch.Generator(device=cpu).manual_seed(77),
            device=cpu,
        )
        feats_cpu, bin_cpu, _ = build_calendar_features(days_cpu, secs_cpu, freq)
        feats_cuda, bin_cuda, _ = build_calendar_features(
            days_cpu.to(device=device), secs_cpu.to(device=device), freq
        )
        assert feats_cuda.dtype == torch.float32
        assert torch.equal(feats_cuda.cpu(), feats_cpu)
        assert torch.equal(bin_cuda.cpu(), bin_cpu)

    # 2. Same-device determinism of CalendarProfileNode + TargetEncodeCategoricalView.
    cal_node = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h").to(device)
    st_a = cal_node(
        ProcessState(batch_size=8, device=device, data={}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(404),
    )
    st_b = cal_node(
        ProcessState(batch_size=8, device=device, data={}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(404),
    )
    torch.testing.assert_close(st_a.data["latent"], st_b.data["latent"], rtol=0.0, atol=0.0)
    assert st_a.data["calendar_covariates"].dtype == torch.float32

    cat_obs_c = ChannelContract(
        channel_mask=torch.ones((4, 2), dtype=torch.bool, device=device),
        target_mask=torch.tensor([[True, False]] * 4, dtype=torch.bool, device=device),
        known_future_mask=torch.tensor([[False, True]] * 4, dtype=torch.bool, device=device),
        is_binary=torch.zeros((4, 2), dtype=torch.bool, device=device),
        obs_mask=torch.ones((4, 2, 24), dtype=torch.bool, device=device),
        origin=torch.full((4,), 16, dtype=torch.int64, device=device),
        future_cutoff=torch.tensor([[16, 24]] * 4, dtype=torch.int64, device=device),
        is_categorical=torch.tensor([[False, True]] * 4, dtype=torch.bool, device=device),
    )
    cat_x = torch.stack(
        [
            torch.randn((4, 24), device=device, generator=torch.Generator(device=device).manual_seed(9)),
            torch.randint(0, 6, (4, 24), device=device, generator=torch.Generator(device=device).manual_seed(10)).float(),
        ],
        dim=1,
    )
    cat_obs = Observation(x=cat_x, y={}, meta={"process": {}}, contract=cat_obs_c)
    for te_mode in ("history_only", "causal_expanding"):
        te = TargetEncodeCategoricalView(mode=te_mode, prior_weight=5.0)
        te_a = te(cat_obs)
        te_b = te(cat_obs)
        torch.testing.assert_close(te_a.x, te_b.x, rtol=0.0, atol=0.0)
        assert te_a.x.device == device and torch.isfinite(te_a.x).all()

    # 3. End-to-end build_v2_ciproto_compatible_pipeline + SuperBatchPool(pool_steps=4)
    #    + to_grouped_forecast_batch + extract_grouped_supervision on CUDA.
    pipe = build_v2_ciproto_compatible_pipeline(
        seq_len=64,
        history_len=32,
        num_targets=3,
        freq="h",
        p_future_cut=0.5,
        permute_channels=True,
        target_encode_mode=None,
    ).to(device)
    pool = SuperBatchPool(
        pipeline=pipe,
        batch_size=8,
        pool_steps=4,
        device=device,
        seed=2026061,
        max_batches=4,
    )
    for batch in pool:
        obs = batch["cutoff"]
        assert obs.x.device == device
        assert obs.x.dtype == torch.float32
        tl = obs.meta["process"]["calendar_timeline"]
        rebuilt_cal, _, _ = build_calendar_features(
            tl["days_since_epoch"], tl["seconds_of_day"], "h"
        )
        inv_perm = obs.view_meta("VariatePermutationView")["inv_perm"]
        unperm = torch.gather(obs.x, dim=1, index=inv_perm[:, :, None].expand_as(obs.x))
        # Calendar covariates sit after 3 targets + 6 regular covariates = cols [9:13].
        torch.testing.assert_close(unperm[:, 9:13, :], rebuilt_cal, rtol=0.0, atol=0.0)

        mi = ModelInput.from_observation(obs, unavailable_fill="nan")
        gb = to_grouped_forecast_batch(
            mi, context_len=32, horizon=16, use_arcsinh=True, unavailable_fill="nan"
        )
        patches = gb.to_patches(patch_size=8)
        assert patches.device == device and torch.isfinite(patches).all()
        sup = extract_grouped_supervision(obs, gb)
        assert sup.target_future.device == device
        assert int(sup.num_valid_targets.item()) >= 0
        # Verify inverse_transform round-trip on CUDA targets.
        raw_t = torch.randn(
            (int(gb.target_mask.sum().item()), 16),
            device=device,
            generator=torch.Generator(device=device).manual_seed(15),
        )
        norm_t = torch.asinh(
            (raw_t.double() - gb.loc[gb.target_mask, None])
            / gb.scale[gb.target_mask, None]
        ).float()
        torch.testing.assert_close(gb.inverse_transform(norm_t), raw_t, rtol=1e-4, atol=1e-4)

    # 4. Ambient bf16 autocast keeps CalendarProfileNode targets and fp32 calendar features exact.
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        amp_st = cal_node(
            ProcessState(batch_size=8, device=device, data={}, y={}, meta={}),
            rng=torch.Generator(device=device).manual_seed(505),
        )
    assert amp_st.data["latent"].dtype == torch.float32
    assert amp_st.data["calendar_covariates"].dtype == torch.float32
    assert torch.isfinite(amp_st.data["latent"]).all()


def test_phase6c_cuda_smoke_and_causality() -> None:
    """CUDA smoke, determinism, bit-exact causality, and SuperBatchPool parity for Phase 6C."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")

    from aiono import (
        AdditiveETSNode,
        CausalKernelCouplingNode,
        CausalLaggedSCMNode,
        CausalTimeWarpView,
        ChannelContract,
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
        NonSinusoidalWaveNode,
        Observation,
        ObservationLinkView,
        PatchMaskingView,
        PerChannelRootMixtureNode,
        PostCouplingRolePlanner,
        PrefixCensorAmpModView,
        ProcessGraph,
        ProcessState,
        RandomCausalFilterView,
        RootDirichletMixupNode,
        SpectralGPNode,
        SuperBatchPool,
        SynthPipeline,
        ViewChain,
    )
    from aiono.processes._scan import blelloch_lindley_scan, blelloch_reflected_affine_scan
    from tests.test_causality_harness import assert_causal_operator

    device = torch.device("cuda:0")

    # 1. Parallel tropical and reflected affine scans match serial fp64 references on CUDA.
    gen = torch.Generator(device=device).manual_seed(601)
    delta = torch.randn((4, 3, 128), generator=gen, device=device, dtype=torch.float64)
    y0 = torch.rand((4, 3), generator=gen, device=device, dtype=torch.float64)
    q_par = blelloch_lindley_scan(delta, y0=y0)
    q_ref = torch.empty_like(q_par)
    cur = y0.clone()
    for t in range(128):
        cur = torch.maximum(cur + delta[..., t], torch.zeros_like(cur))
        q_ref[..., t] = cur
    assert torch.allclose(q_par, q_ref, atol=1e-11, rtol=1e-11)

    a_r = torch.rand((4, 3, 128), generator=gen, device=device, dtype=torch.float64) * 0.95
    b_r = torch.randn((4, 3, 128), generator=gen, device=device, dtype=torch.float64)
    r_par = blelloch_reflected_affine_scan(a_r, b_r, y0=y0)
    r_ref = torch.empty_like(r_par)
    cur_r = y0.clone()
    for t in range(128):
        cur_r = torch.maximum(a_r[..., t] * cur_r + b_r[..., t], torch.zeros_like(cur_r))
        r_ref[..., t] = cur_r
    assert torch.allclose(r_par, r_ref, atol=1e-11, rtol=1e-11)

    # 2. Extended & dedicated Tier-1 roots on CUDA under bf16 autocast.
    def _st(b: int = 8) -> ProcessState:
        return ProcessState(batch_size=b, device=device, data={}, y={}, meta={})

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for idx, node in enumerate(
            (
                SpectralGPNode(
                    seq_len=96,
                    history_len=32,
                    channels=4,
                    kernels=EXTENDED_GP_KERNELS,
                    compositional_prob=0.5,
                    pack_kernels=True,
                ),
                FFTArmaNode(
                    seq_len=96,
                    history_len=32,
                    channels=4,
                    frac_diff_prob=0.5,
                    real_pole_prob=0.5,
                    seasonal_ma_prob=0.5,
                ),
                AdditiveETSNode(
                    seq_len=96,
                    history_len=32,
                    channels=4,
                    seasonal_period_range=(6, 12),
                    secondary_seasonal_period_range=(16, 24),
                    multiplicative_prob=0.5,
                ),
                NonSinusoidalWaveNode(
                    seq_len=96, history_len=32, channels=4, modes=("polyrhythm", "am_fm")
                ),
                FluidQueueNode(seq_len=96, history_len=32, channels=5, coupled_observables=True),
                IntermittentDemandNode(seq_len=96, history_len=32, channels=4),
                ForecastPFNNode(seq_len=96, history_len=32, channels=4),
                RootDirichletMixupNode(
                    base_root=SpectralGPNode(seq_len=96, history_len=32, channels=3, kernels=("rbf",)),
                    max_components=3,
                    crossfade_prob=0.5,
                ),
            )
        ):
            out = node(_st(8), rng=torch.Generator(device=device).manual_seed(610 + idx))
            assert out.data["latent"].device == device
            assert out.data["latent"].dtype == torch.float32
            assert torch.isfinite(out.data["latent"]).all()

    # 3. Bit-exact causality on CUDA for CausalKernelCouplingNode (max_lag=256) and views.
    sig = torch.randn(
        (3, 4, 512), generator=torch.Generator(device=device).manual_seed(650), device=device
    )
    for mode in ("arbitrary_lag", "adstock", "shared_event_impulse"):
        kc = CausalKernelCouplingNode(history_len=264, modes=(mode,), max_lag=256, scale_margin=8)

        def _kc_op(x: torch.Tensor, r: torch.Generator, _kc=kc) -> torch.Tensor:
            c = ChannelContract.default_univariate(
                batch_size=x.shape[0], channels=x.shape[1], seq_len=x.shape[2], device=device
            )
            return _kc(
                ProcessState(
                    batch_size=x.shape[0],
                    device=device,
                    data={"latent": x, "channel_contract": c},
                    y={},
                    meta={},
                ),
                rng=r,
            ).data["latent"]

        assert_causal_operator(_kc_op, sig, origins=(264, 384), seed=651)

    obs_c = ChannelContract._construct_unchecked(
        channel_mask=torch.ones((3, 4), dtype=torch.bool, device=device),
        target_mask=torch.tensor([[True, False, False, False]] * 3, dtype=torch.bool, device=device),
        known_future_mask=torch.zeros((3, 4), dtype=torch.bool, device=device),
        is_binary=torch.zeros((3, 4), dtype=torch.bool, device=device),
        obs_mask=torch.ones((3, 4, 128), dtype=torch.bool, device=device),
        origin=torch.full((3,), 64, dtype=torch.int64, device=device),
        future_cutoff=torch.full((3, 4), 64, dtype=torch.int64, device=device),
        is_categorical=torch.zeros((3, 4), dtype=torch.bool, device=device),
    )
    obs_base = Observation(x=sig[:, :, :128], y={}, meta={"process": {}}, contract=obs_c)
    for view in (
        ObservationLinkView(boxcox_prob=1.0, count_obs_prob=1.0, negbin_prob=0.5, max_rate=32.0),
        CausalTimeWarpView(warp_prob=1.0, min_speed=0.5, max_lag=24.0),
        PrefixCensorAmpModView(censor_prob=1.0, floor_mode="causal_expanding", amp_mod_prob=1.0),
        RandomCausalFilterView(filter_prob=1.0, max_taps=16),
        DiscretizationView(duty_period=12, duty_cycle=0.5, duty_mode="markov_renewal"),
    ):
        assert_causal_operator(
            lambda x, r, _v=view: _v(obs_base.with_updates(x=x), rng=r).x,
            obs_base.x,
            origins=(32, 64, 96),
            seed=660,
        )

    # 4. SuperBatchPool(pool_steps=4) end-to-end on CUDA.
    proc = ProcessGraph(
        name="p6c_cuda_pool",
        outputs={"latent", "channel_contract"},
        graph=[
            PerChannelRootMixtureNode(
                families={
                    "gp": SpectralGPNode(seq_len=64, history_len=48, channels=1, kernels=EXTENDED_GP_KERNELS),
                    "pfn": ForecastPFNNode(seq_len=64, history_len=48, channels=1),
                },
                channels=4,
                emit_family_label=True,
            ),
            CausalLaggedSCMNode(
                history_len=48,
                num_hops=2,
                max_lag=12,
                num_latent_roots=1,
                per_edge_activations=True,
                distinct_gating_parent=True,
            ),
            PostCouplingRolePlanner(seq_len=64, history_len=48, known_future_prob=0.5),
            HistoryCropNode(history_len=48),
        ],
    )
    pipe = SynthPipeline(
        process=proc,
        views={
            "p6c": ViewChain(
                DenseLatentView(),
                LeadingHistoryPadView(pad_prob=0.5, min_history_len=8),
                PatchMaskingView(mask_prob=0.25, patch_size=16, scope="history"),
                ObservationLinkView(boxcox_prob=0.25, count_obs_prob=0.2, max_rate=16.0),
                PrefixCensorAmpModView(censor_prob=0.25, amp_mod_prob=0.25),
                CausalTimeWarpView(warp_prob=0.25, min_speed=0.6, max_lag=8.0),
                RandomCausalFilterView(filter_prob=0.25, max_taps=8),
                CovariateDropoutView(p_drop_channel=0.15),
            )
        },
    ).to(device)
    pool = SuperBatchPool(
        pipeline=pipe, batch_size=8, pool_steps=4, device=device, seed=2026063, max_batches=2
    )
    for batch in pool:
        obs = batch["p6c"]
        assert obs.x.device == device
        assert obs.y["channel_roles"].shape == (8, 4)
        assert obs.y["channel_root_family"].shape == (8, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_phase7a_structured_gp_and_extended_ode(tmp_path) -> None:
    from aiono.offline import (
        SPLIT_EXTENDED_ODE_FAMILIES,
        ShardBankReader,
        build_chaotic_ode_bank,
    )
    from aiono.offline.gp_bank import _eval_cov_matrix, _sample_gp_trajectory

    device = torch.device("cuda:0")
    total_len = 512
    t_idx = torch.arange(total_len, dtype=torch.float64, device=device)

    # 1. Explicit reproducible GP expressions on CUDA: zero Cholesky fallback, zero clipping,
    #    exact covariance match on linear/periodic(p=25.7)/rq/rbf, and same-device replay.
    cases = [
        ([("linear", 1.0, 12.0, 1.0, 1.0)], "sum", "structured_rank"),
        ([("linear", 1.0, 12.0, 1.0, 0.5), ("rbf", 12.0, 12.0, 1.0, 0.5)], "sum", "structured_wood_chan"),
        ([("linear", 1.0, 12.0, 1.0, 1.0), ("rbf", 12.0, 12.0, 1.0, 1.0)], "product", "structured_wood_chan"),
        ([("linear", 1.0, 12.0, 1.0, 1.0), ("periodic", 1.0, 25.7, 1.0, 1.0)], "product", "structured_rank"),
        ([("linear", 1.0, 12.0, 1.0, 1.0), ("rq", 16.0, 12.0, 0.75, 1.0)], "product", "structured_wood_chan"),
    ]
    for terms, mode, exp_solver in cases:
        res_a = _sample_gp_trajectory(
            terms,
            mode,
            total_len,
            16,
            noise_var=0.02,
            clip_tol=1e-10,
            cholesky_fallback=True,
            rng=torch.Generator(device=device).manual_seed(7070),
            device=device,
        )
        res_b = _sample_gp_trajectory(
            terms,
            mode,
            total_len,
            16,
            noise_var=0.02,
            clip_tol=1e-10,
            cholesky_fallback=True,
            rng=torch.Generator(device=device).manual_seed(7070),
            device=device,
        )
        assert res_a.used_cholesky is False
        assert res_a.applied_clipped_mass == 0.0
        assert res_a.solver_mode == exp_solver
        torch.testing.assert_close(res_a.samples, res_b.samples, rtol=0.0, atol=0.0)

    # Covariance sanity check on linear * periodic(p=25.7) on CUDA with 4096 channels.
    per_terms = [("linear", 1.0, 12.0, 1.0, 1.0), ("periodic", 1.0, 25.7, 1.0, 1.0)]
    cov_ref = _eval_cov_matrix(per_terms, "product", t_idx[:64], noise_var=0.02)
    res_cov = _sample_gp_trajectory(
        per_terms,
        "product",
        64,
        4096,
        noise_var=0.02,
        clip_tol=1e-10,
        cholesky_fallback=True,
        rng=torch.Generator(device=device).manual_seed(7071),
        device=device,
    )
    assert res_cov.used_cholesky is False and res_cov.applied_clipped_mass == 0.0
    emp_cov = (res_cov.samples.T @ res_cov.samples) / 4096.0
    assert float((emp_cov - cov_ref).abs().max().item()) < 0.12

    # 2. Extended 30-family ODE bank across train/val/test with skew_prob=0.3 on CUDA:
    #    100% finite, non-constant, bounded, split-disjoint, AND bit-exact manifest_sha256 replay.
    seen_families: set[str] = set()
    for split, fam_pool in SPLIT_EXTENDED_ODE_FAMILIES.items():
        dir_a = tmp_path / f"ode_cuda_{split}_a"
        dir_b = tmp_path / f"ode_cuda_{split}_b"
        m_a = build_chaotic_ode_bank(
            dir_a,
            split=split,
            catalog="extended",
            skew_prob=0.3,
            num_trajectories=len(fam_pool),
            channels=4,
            total_len=64,
            min_history_len=16,
            burn_in=40,
            master_seed=7072,
            device=device,
        )
        m_b = build_chaotic_ode_bank(
            dir_b,
            split=split,
            catalog="extended",
            skew_prob=0.3,
            num_trajectories=len(fam_pool),
            channels=4,
            total_len=64,
            min_history_len=16,
            burn_in=40,
            master_seed=7072,
            device=device,
        )
        assert m_a.manifest_sha256 == m_b.manifest_sha256, f"CUDA ODE nondeterminism in split={split}"
        assert not (seen_families & set(m_a.equation_families))
        seen_families.update(m_a.equation_families)
        with ShardBankReader(dir_a, allowed_splits=(split,)) as reader:
            batch = reader.read_batch(
                shard_ids=[0] * m_a.num_trajectories,
                local_row_ids=list(range(m_a.num_trajectories)),
                crop_offsets=[0] * m_a.num_trajectories,
                crop_len=64,
            )
            assert torch.isfinite(batch).all()
            assert float(batch.abs().max().item()) <= 1e4
            assert float(batch.std(dim=-1).min().item()) > 1e-7

    # 3. Full-length val skew regression (Codex H1: rossler -> genesio at T=576, burn_in=200).
    m_val_full = build_chaotic_ode_bank(
        tmp_path / "ode_cuda_val_full",
        split="val",
        catalog="extended",
        skew_prob=0.3,
        num_trajectories=256,
        channels=4,
        total_len=576,
        min_history_len=64,
        burn_in=200,
        master_seed=42,
        device=device,
    )
    assert m_val_full.num_trajectories == 256
    with ShardBankReader(tmp_path / "ode_cuda_val_full", allowed_splits=("val",)) as reader:
        ch_fams = reader.read_companion_tensor("channel_family_ids")
        assert ch_fams is not None and ch_fams.shape == (256, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Phase 7B smoke tests")
def test_phase7b_long_range_precedent_cuda_smoke() -> None:
    """Verify LongRangePrecedentNode on CUDA at L=65k and L=262k (fp32 & bf16)."""
    from aiono import InterventionSpec, LongRangePrecedentNode, ProcessGraph

    device = torch.device("cuda")

    for seq_len in (65_536, 262_144):
        for dtype in (torch.float32, torch.bfloat16):
            node_a = LongRangePrecedentNode(
                seq_len=seq_len,
                horizon=512,
                num_targets=2,
                num_genuine_precedents=2,
                num_distractor_precedents=2,
                chunk_size=32_768,
                distance_range=(100, min(seq_len - 64, 250_000)),
                width_range=(4, 32),
                extra_hist_events_range=(0, 2),
                output_dtype=dtype,
            )
            node_b = LongRangePrecedentNode(
                seq_len=seq_len,
                horizon=512,
                num_targets=2,
                num_genuine_precedents=2,
                num_distractor_precedents=2,
                chunk_size=19_337,
                distance_range=(100, min(seq_len - 64, 250_000)),
                width_range=(4, 32),
                extra_hist_events_range=(0, 2),
                output_dtype=dtype,
            )
            g_a = ProcessGraph(name="LR7BA", outputs={"latent", "channel_contract"}, graph=node_a)
            g_b = ProcessGraph(name="LR7BB", outputs={"latent", "channel_contract"}, graph=node_b)
            out_a = g_a(batch_size=2, device=device, rng=torch.Generator(device=device).manual_seed(7701))
            out_b = g_b(batch_size=2, device=device, rng=torch.Generator(device=device).manual_seed(7701))
            assert out_a.latent is not None and out_b.latent is not None
            assert out_a.latent.shape == (2, 6, seq_len)
            assert out_a.latent.dtype == dtype
            assert torch.isfinite(out_a.latent).all()
            if dtype == torch.float32:
                assert float((out_a.latent - out_b.latent).abs().max().item()) < 1e-5
            else:
                # Exact <= 1 bf16 ULP tolerance across differing chunk scan trees using
                # signed-magnitude-to-ordered-int mapping so +0.0 and -0.0 both map to 0.
                bits_a = out_a.latent.view(torch.uint16).to(torch.int32)
                bits_b = out_b.latent.view(torch.uint16).to(torch.int32)
                ord_a = torch.where((bits_a & 0x8000) != 0, 0x8000 - bits_a, bits_a)
                ord_b = torch.where((bits_b & 0x8000) != 0, 0x8000 - bits_b, bits_b)
                assert int((ord_a - ord_b).abs().max().item()) <= 1

    # Forced simultaneous overlapping events (horizon == width, fixed distance, post_event_prob=1.0)
    # and multiple multiplicative dips -> verified overlap + bit-exact CUDA replay vs fp64 ref (fp32 & bf16).
    for ov_dtype in (torch.float32, torch.bfloat16):
        ov_node = LongRangePrecedentNode(
            seq_len=65_536,
            horizon=32,
            num_targets=1,
            num_genuine_precedents=4,
            num_distractor_precedents=2,
            chunk_size=16_384,
            distance_range=(1024, 1024),
            width_range=(32, 32),
            extra_hist_events_range=(0, 1),
            post_event_prob=1.0,
            effect_modes=("multiplicative_dip",),
            output_dtype=ov_dtype,
            node_name="ov_cuda",
        )
        ov_graph = ProcessGraph(name="LR7BOv", outputs={"latent", "channel_contract"}, graph=ov_node)
        r1 = ov_graph(batch_size=2, device=device, rng=torch.Generator(device=device).manual_seed(7702))
        r2 = ov_graph(batch_size=2, device=device, rng=torch.Generator(device=device).manual_seed(7702))
        assert r1.latent is not None and r2.latent is not None
        assert torch.equal(r1.latent, r2.latent)
        ov_meta = r1.meta["long_range_precedent"]
        # Every genuine channel fires identically at [seq_len - 32, seq_len), forcing 4-way dip overlap.
        assert bool((ov_meta["post_starts"][:, :4] == 65_536 - 32).all().item())
        assert bool((ov_meta["primary_hist_starts"][:, :4] == 65_536 - 32 - 1024).all().item())
        # Independent fp64 composition check against do(all genuine, zero) baseline.
        zero_all = ov_graph(
            batch_size=2,
            device=device,
            rng=torch.Generator(device=device).manual_seed(7702),
            interventions=tuple(
                InterventionSpec(target_channel=1 + g, mode="zero", node_name="ov_cuda") for g in range(4)
            ),
        )
        assert zero_all.latent is not None
        expected_mult = torch.ones((2,), device=device, dtype=torch.float64)
        for g in range(4):
            expected_mult = expected_mult * (1.0 + ov_meta["effect_signs"][:, g] * ov_meta["dip_alphas"][:, g])
        post_slice = r1.latent[:, 0, -32:].double()
        base_slice = zero_all.latent[:, 0, -32:].double()
        # bf16 machine epsilon is 2^-7 (~0.0078125), unit roundoff u=2^-8 (~0.00391).
        # Even with fp64 accumulation and single cast to bf16 on post/base, worst-case
        # relative error is ~0.00784; rtol=0.025, atol=0.03 covers 4-factor bf16 rounding headroom.
        atol = 1e-4 if ov_dtype == torch.float32 else 0.03
        rtol = 1e-4 if ov_dtype == torch.float32 else 0.025
        assert torch.allclose(post_slice, base_slice * expected_mult[:, None], atol=atol, rtol=rtol)

        # Causal check on CUDA: do(distractor, zero) == 0.0 vs do(genuine, zero) > 0.
        cf_dist = ov_graph(
            batch_size=2,
            device=device,
            rng=torch.Generator(device=device).manual_seed(7702),
            interventions=(InterventionSpec(target_channel=5, mode="zero", node_name="ov_cuda"),),
        )
        cf_gen = ov_graph(
            batch_size=2,
            device=device,
            rng=torch.Generator(device=device).manual_seed(7702),
            interventions=(InterventionSpec(target_channel=1, mode="zero", node_name="ov_cuda"),),
        )
        assert cf_dist.latent is not None and cf_gen.latent is not None
        assert float((cf_dist.latent[:, :1, :] - r1.latent[:, :1, :]).abs().max().item()) == 0.0
        assert float((cf_gen.latent[:, :1, :] - r1.latent[:, :1, :]).abs().max().item()) > 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_clamped_affine_scan_parity_and_autocast() -> None:
    """Verify blelloch_clamped_affine_scan on CUDA (signed/switching a, T={0,1,2,129,4096}, fp32/bf16/fp64)."""
    from aiono import blelloch_clamped_affine_scan

    device = torch.device("cuda", torch.cuda.current_device())
    unindexed = torch.device("cuda")
    # Edge lengths: empty, singleton, pair, and non-power-of-two.
    for edge_len in (0, 1, 2, 129):
        gen_e = torch.Generator(device=device).manual_seed(1600 + edge_len)
        ae = -0.95 + 1.90 * torch.rand((2, 3, edge_len), generator=gen_e, device=device, dtype=torch.float64)
        be = torch.randn((2, 3, edge_len), generator=gen_e, device=device, dtype=torch.float64)
        loe = -0.8 - 0.5 * torch.rand((2, 3, edge_len), generator=gen_e, device=device, dtype=torch.float64)
        hie = 0.8 + 0.5 * torch.rand((2, 3, edge_len), generator=gen_e, device=device, dtype=torch.float64)
        y0_e = torch.randn((2, 3), generator=gen_e, device=device, dtype=torch.float64)
        out_e = blelloch_clamped_affine_scan(ae, be, loe, hie, y0_e)
        assert out_e.shape == (2, 3, edge_len) and out_e.device == device
        if edge_len > 0:
            acc_e = y0_e.clone()
            ref_e = []
            for t in range(edge_len):
                acc_e = torch.clamp(ae[..., t] * acc_e + be[..., t], min=loe[..., t], max=hie[..., t])
                ref_e.append(acc_e)
            assert torch.allclose(out_e, torch.stack(ref_e, dim=-1), atol=1e-11, rtol=1e-11)

    seq_len = 4096
    gen = torch.Generator(device=device).manual_seed(1601)
    a64 = -0.98 + 1.96 * torch.rand((4, 3, seq_len), generator=gen, device=device, dtype=torch.float64)
    # Include exact zeros, negative zero, and a degenerate lo == hi slice.
    a64[:, 0, ::17] = 0.0
    a64[:, 1, ::23] = -0.0
    b64 = torch.randn((4, 3, seq_len), generator=gen, device=device, dtype=torch.float64)
    lo64 = -0.8 - 0.7 * torch.rand((4, 3, seq_len), generator=gen, device=device, dtype=torch.float64)
    hi64 = 0.8 + 0.7 * torch.rand((4, 3, seq_len), generator=gen, device=device, dtype=torch.float64)
    lo64[:, 2, ::31] = 0.25
    hi64[:, 2, ::31] = 0.25
    y0_64 = torch.randn((4, 3), generator=gen, device=device, dtype=torch.float64) * 3.0

    # Sequential float64 reference on CUDA.
    ref_steps = []
    acc = y0_64.clone()
    for t in range(seq_len):
        acc = torch.clamp(a64[..., t] * acc + b64[..., t], min=lo64[..., t], max=hi64[..., t])
        ref_steps.append(acc)
    ref64 = torch.stack(ref_steps, dim=-1)

    out64_a = blelloch_clamped_affine_scan(a64, b64, lo64, hi64, y0_64)
    out64_b = blelloch_clamped_affine_scan(a64, b64, lo64, hi64, y0_64)
    assert out64_a.device == device and out64_a.dtype == torch.float64
    assert torch.equal(out64_a, out64_b)
    assert torch.isfinite(out64_a).all()
    assert torch.allclose(out64_a, ref64, atol=1e-11, rtol=1e-11)

    dtypes_and_tols: list[tuple[torch.dtype, float, float]] = [(torch.float32, 1e-5, 1e-5)]
    if torch.cuda.is_bf16_supported():
        dtypes_and_tols.append((torch.bfloat16, 2e-2, 2e-2))

    for dtype, atol, rtol in dtypes_and_tols:
        a_d = a64.to(dtype)
        b_d = b64.to(dtype)
        lo_d = lo64.to(dtype)
        hi_d = hi64.to(dtype)
        y0_d = y0_64.to(dtype)
        # Sequential float64 reference over the exact quantized inputs.
        q_acc = y0_d.to(torch.float64)
        q_steps = []
        a_q, b_q, lo_q, hi_q = a_d.double(), b_d.double(), lo_d.double(), hi_d.double()
        for t in range(seq_len):
            q_acc = torch.clamp(a_q[..., t] * q_acc + b_q[..., t], min=lo_q[..., t], max=hi_q[..., t])
            q_steps.append(q_acc)
        q_ref = torch.stack(q_steps, dim=-1).to(dtype)

        out_plain = blelloch_clamped_affine_scan(a_d, b_d, lo_d, hi_d, y0_d)
        assert out_plain.dtype == dtype and out_plain.device == device
        assert torch.isfinite(out_plain).all()
        assert torch.allclose(out_plain, q_ref, atol=atol, rtol=rtol)

        if torch.cuda.is_bf16_supported():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_amp = blelloch_clamped_affine_scan(
                    a_d.cpu().to(unindexed),
                    b_d.cpu().to(unindexed),
                    lo_d.cpu().to(unindexed),
                    hi_d.cpu().to(unindexed),
                    y0_d.cpu().to(unindexed),
                )
            assert out_amp.dtype == dtype and out_amp.device == device
            assert torch.equal(out_amp, out_plain)

    bad_lo = lo64.clone()
    bad_lo[0, 0, 123] = hi64[0, 0, 123] + 1e-3
    with pytest.raises(ValueError, match="lo <= hi"):
        blelloch_clamped_affine_scan(a64, b64, bad_lo, hi64, y0_64)

    nan_hi = hi64.clone()
    nan_hi[0, 0, 7] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        blelloch_clamped_affine_scan(a64, b64, lo64, nan_hi, y0_64)

    with pytest.raises(ValueError, match="non-finite"):
        blelloch_clamped_affine_scan(
            torch.full((1, 1024), 2.0, device=device, dtype=torch.float64),
            torch.zeros((1, 1024), device=device, dtype=torch.float64),
            torch.full((1, 1024), -1.0, device=device, dtype=torch.float64),
            torch.full((1, 1024), 1.0, device=device, dtype=torch.float64),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_linear_factor_coupling_dtypes_and_single_active() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    mask = torch.tensor(
        [
            [True, True, False],   # active_count == 2
            [True, False, False],  # active_count == 1 (binary + known_future)
            [True, False, False],  # active_count == 1 (categorical + known_future)
            [False, False, False], # active_count == 0
        ],
        dtype=torch.bool,
        device=device,
    )
    target_mask = torch.tensor(
        [
            [True, True, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
        ],
        dtype=torch.bool,
        device=device,
    )
    obs = torch.ones((4, 3, 24), dtype=torch.bool, device=device)
    obs[1, 1, :] = False
    is_bin = torch.tensor(
        [[False, False, False], [True, False, False], [False, False, False], [False, False, False]],
        device=device,
    )
    is_cat = torch.tensor(
        [[False, False, False], [False, False, False], [True, False, False], [False, False, False]],
        device=device,
    )
    known_fut = torch.tensor(
        [[False, False, False], [True, False, False], [True, False, False], [False, False, False]],
        device=device,
    )
    dtypes = (
        (torch.float64, torch.float32, torch.bfloat16, torch.float16)
        if torch.cuda.is_bf16_supported()
        else (torch.float64, torch.float32, torch.float16)
    )
    for dtype in dtypes:
        sig = torch.randn(
            (4, 3, 24),
            device=device,
            generator=torch.Generator(device=device).manual_seed(17),
            dtype=dtype,
        )
        sig[1, 1, 0] = float("nan")
        contract = ChannelContract.default_univariate(4, 3, 24, device).replace(
            channel_mask=mask.clone(),
            target_mask=target_mask.clone(),
            obs_mask=obs.clone(),
            is_binary=is_bin.clone(),
            is_categorical=is_cat.clone(),
            known_future_mask=known_fut.clone(),
        )
        for mode in ("uniform", "dominant", "power_law", "dipole"):
            out_state = LinearFactorCouplingNode(mode=mode, dipole_rank=3)(
                ProcessState(
                    batch_size=4,
                    device=device,
                    data={"latent": sig.clone(), "channel_contract": contract},
                    y={},
                    meta={},
                ),
                rng=torch.Generator(device=device).manual_seed(29),
            )
            out = out_state.data["latent"]
            assert out.dtype == dtype and out.device == device
            assert torch.isfinite(out[0]).all()
            assert torch.equal(out[0, 2, :], torch.zeros_like(out[0, 2, :]))
            torch.testing.assert_close(out[1:], sig[1:], rtol=0.0, atol=0.0, equal_nan=True)
            out_c = out_state.data["channel_contract"]
            out_c.validate_for_signal(out, name=f"CUDA LinearFactorCouplingNode[{mode},{dtype}]")
            assert torch.equal(out_c.is_binary[1:], contract.is_binary[1:])
            assert torch.equal(out_c.is_categorical[1:], contract.is_categorical[1:])
            assert torch.equal(out_c.known_future_mask[1:], contract.known_future_mask[1:])
            if dtype == torch.float64 and mode == "uniform":
                torch.testing.assert_close(
                    out[0, :2, :].square().sum(),
                    sig[0, :2, :].square().sum(),
                    rtol=1e-12,
                    atol=1e-12,
                )

    # float16 and bfloat16 overflow safety on CUDA (no inf/NaN).
    fp16_max = float(torch.finfo(torch.float16).max)
    big_fp16 = torch.full((2, 3, 8), fp16_max, dtype=torch.float16, device=device)
    big_out = LinearFactorCouplingNode(mode="uniform")(
        ProcessState(batch_size=2, device=device, data={"latent": big_fp16}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(53),
    ).data["latent"]
    assert big_out.dtype == torch.float16 and big_out.device == device and torch.isfinite(big_out).all()
    assert float(big_out.abs().max().item()) == fp16_max

    if torch.cuda.is_bf16_supported():
        big_bf16 = torch.full((1, 3, 8), 2.5e38, dtype=torch.bfloat16, device=device)
        big_bf16_out = LinearFactorCouplingNode(mode="dipole")(
            ProcessState(batch_size=1, device=device, data={"latent": big_bf16}, y={}, meta={}),
            rng=torch.Generator(device=device).manual_seed(0),
        ).data["latent"]
        assert (
            big_bf16_out.dtype == torch.bfloat16
            and big_bf16_out.device == device
            and torch.isfinite(big_bf16_out).all()
        )

    # Integer input promotes to float32, and complex inputs fail fast on C=1 and C=3.
    int_sig = torch.randint(-3, 4, (2, 3, 12), device=device, dtype=torch.int64)
    int_out = LinearFactorCouplingNode(mode="uniform")(
        ProcessState(batch_size=2, device=device, data={"latent": int_sig}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(41),
    ).data["latent"]
    assert int_out.dtype == torch.float32 and int_out.device == device and torch.isfinite(int_out).all()
    for ch in (1, 3):
        for c_dtype in (torch.complex64, torch.complex128):
            c_sig = torch.full((2, ch, 8), 1j, device=device, dtype=c_dtype)
            with pytest.raises(ValueError, match="real-valued"):
                LinearFactorCouplingNode(mode="uniform")(
                    ProcessState(batch_size=2, device=device, data={"latent": c_sig}, y={}, meta={}),
                    rng=torch.Generator(device=device).manual_seed(43),
                )


