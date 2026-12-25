from __future__ import annotations

import pytest
import torch

from aiono import (
    CausalLaggedSCMNode,
    ChannelContract,
    CointegrationCouplingNode,
    DenseLatentView,
    FunctionalCouplingNode,
    HistoryCropNode,
    IdentityCouplingNode,
    LinearFactorCouplingNode,
    ModelInput,
    PackedMixtureNode,
    ProcessGraph,
    ProcessOp,
    ProcessState,
    RegimeCouplingNode,
    SpectralGPNode,
    SynthPipeline,
)
from tests.test_causality_harness import assert_causal_operator


def _all_couplings(history_len: int) -> list[ProcessOp]:
    return [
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


def test_all_couplings_c1_passthrough() -> None:
    device = torch.device("cpu")
    signal = torch.randn((8, 1, 96), generator=torch.Generator().manual_seed(0))
    contract = ChannelContract.default_univariate(8, 1, 96, device)
    for node in _all_couplings(history_len=24):
        st = ProcessState(
            batch_size=8,
            device=device,
            data={"latent": signal.clone(), "channel_contract": contract},
            y={},
            meta={},
        )
        out = node(st, rng=torch.Generator(device=device).manual_seed(5))
        torch.testing.assert_close(out.data["latent"], signal, rtol=0.0, atol=0.0)


def test_all_couplings_strict_causality_and_contract_validity() -> None:
    device = torch.device("cpu")
    history_len = 48
    total_len = 192
    signal = torch.randn((12, 5, total_len), generator=torch.Generator().manual_seed(11))
    contract = ChannelContract.default_univariate(12, 5, total_len, device).replace(
        origin=torch.full((12,), 120, dtype=torch.int64)
    )
    for node in _all_couplings(history_len=history_len):
        def _apply(tensor: torch.Tensor, rng: torch.Generator, op: ProcessOp = node) -> torch.Tensor:
            st = ProcessState(
                batch_size=tensor.shape[0],
                device=tensor.device,
                data={"latent": tensor, "channel_contract": contract},
                y={},
                meta={},
            )
            return op(st, rng=rng).data["latent"]

        assert_causal_operator(_apply, signal, origins=[history_len, 96, 144], seed=7)
        st_out = ProcessState(
            batch_size=12,
            device=device,
            data={"latent": signal, "channel_contract": contract},
            y={},
            meta={},
        )
        res = node(st_out, rng=torch.Generator().manual_seed(7))
        assert torch.isfinite(res.data["latent"]).all()
        res.data["channel_contract"].validate_for_signal(
            res.data["latent"], name=node.__class__.__name__
        )


def test_zero_cross_batch_correlation_no_round_robin() -> None:
    device = torch.device("cpu")
    batch_size = 128
    # Independent unit-variance Gaussian inputs across batch rows must remain uncorrelated.
    # For integrated I(1) cointegrated paths, test first differences to avoid spurious
    # Granger-Newbold correlation between independent Brownian motions.
    signal = torch.randn((batch_size, 4, 128), generator=torch.Generator().manual_seed(21))
    for node in _all_couplings(history_len=32):
        st = ProcessState(batch_size=batch_size, device=device, data={"latent": signal}, y={}, meta={})
        out = node(st, rng=torch.Generator().manual_seed(42)).data["latent"]
        series = out.diff(dim=-1) if isinstance(node, CointegrationCouplingNode) else out
        flat = series.reshape(batch_size, -1)
        flat = flat - flat.mean(dim=-1, keepdim=True)
        norms = flat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        unit = flat / norms
        gram = unit @ unit.T
        off_diag = gram - torch.eye(batch_size)
        max_corr = float(off_diag.abs().max().item())
        assert max_corr < 0.35, f"{node.__class__.__name__} leaked cross-batch correlation {max_corr:.3f}"


def test_causal_lagged_scm_dag_metadata_firewall_and_prefix_gating() -> None:
    device = torch.device("cpu")
    history_len = 48
    seq_len = 128
    root = SpectralGPNode(seq_len=seq_len, history_len=history_len, channels=6)
    scm = CausalLaggedSCMNode(history_len=history_len, num_hops=3, min_lag=1, max_lag=12)
    crop = HistoryCropNode(history_len=history_len)
    process = ProcessGraph(
        name="SCMDemo",
        outputs={"latent", "channel_contract"},
        graph=[root, scm, crop],
    )
    pipeline = SynthPipeline(process=process, views={"clean": DenseLatentView()})
    obs = pipeline(batch_size=8, device=device, batch_seed=101)["clean"]
    assert obs.x.shape == (8, 6, seq_len)
    assert "causal_dag" in obs.meta["process"]
    dag = obs.meta["process"]["causal_dag"]
    assert dag["adjacency"].shape == (8, 6, 6)
    assert dag["lags"].shape == (8, 6, 6)
    assert dag["depths"].shape == (8, 6)
    # Non-zero lag on every active edge and zero self-loops.
    diag = torch.diagonal(dag["adjacency"], dim1=-2, dim2=-1)
    assert torch.all(diag == 0.0)
    assert torch.all(dag["lags"][dag["adjacency"] != 0.0] >= 1)

    mi = ModelInput.from_observation(obs)
    assert not hasattr(mi, "meta")
    assert mi.x.shape == (8, 6, seq_len)


def test_cointegration_spread_stationarity_and_rank() -> None:
    device = torch.device("cpu")
    signal = torch.randn((32, 4, 256), generator=torch.Generator().manual_seed(9))
    node = CointegrationCouplingNode(rank=2, spread_ratio_range=(0.2, 0.4), spread_phi_range=(0.7, 0.85))
    st = ProcessState(batch_size=32, device=device, data={"latent": signal}, y={}, meta={})
    out = node(st, rng=torch.Generator().manual_seed(19))
    x = out.data["latent"]
    loadings = out.meta["cointegration"]["loadings"]  # [B, C, r]
    assert loadings.shape == (32, 4, 2)
    # Project onto orthogonal complement of trend loadings -> stationary spread (no unit-root growth).
    proj = torch.einsum("bcr,bct->brt", loadings, x)
    orth = x - torch.einsum("bcr,brt->bct", loadings, proj)
    early_var = float(orth[:, :, 32:112].var().item())
    late_var = float(orth[:, :, 176:256].var().item())
    assert late_var < 2.0 * early_var
    # Individual trend component variance grows linearly with time.
    trend_early = float(proj[:, :, 16:48].var().item())
    trend_late = float(proj[:, :, 224:256].var().item())
    assert trend_late > 2.5 * trend_early


def test_history_crop_node_contract_consistency() -> None:
    device = torch.device("cpu")
    history_len = 40
    seq_len = 100
    total_len = history_len + seq_len
    signal = torch.randn((4, 3, total_len), generator=torch.Generator().manual_seed(0))
    obs_mask = torch.ones((4, 3, total_len), dtype=torch.bool)
    obs_mask[:, 1, history_len + 5] = False
    contract = ChannelContract.default_univariate(4, 3, total_len, device).replace(
        obs_mask=obs_mask,
        origin=torch.tensor([30, 50, 100, total_len], dtype=torch.int64),
        future_cutoff=torch.full((4, 3), 90, dtype=torch.int64),
    )
    crop = HistoryCropNode(history_len=history_len)
    st = ProcessState(
        batch_size=4,
        device=device,
        data={"latent": signal, "channel_contract": contract},
        y={},
        meta={},
    )
    out = crop(st, rng=torch.Generator().manual_seed(1))
    cropped = out.data["latent"]
    new_contract = out.data["channel_contract"]
    torch.testing.assert_close(cropped, signal[:, :, history_len:], rtol=0.0, atol=0.0)
    assert not new_contract.obs_mask[0, 1, 5]
    assert torch.equal(new_contract.origin, torch.tensor([0, 10, 60, seq_len], dtype=torch.int64))
    assert torch.all(new_contract.future_cutoff == 50)


def test_packed_mixture_inactive_family_skipped() -> None:
    calls = {"active": 0, "inactive": 0}

    class _CountingNode(ProcessOp):
        def __init__(self, key: str) -> None:
            super().__init__()
            self.key = key

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            calls[self.key] += 1
            state.data["latent"] = torch.zeros((state.batch_size, 2, 64), device=state.device)
            state.data["channel_contract"] = ChannelContract.default_univariate(
                state.batch_size, 2, 64, state.device
            )
            return state

    mix = PackedMixtureNode(
        families={"active": _CountingNode("active"), "inactive": _CountingNode("inactive")},
        weights=[1.0, 0.0],
        output_keys={"latent", "channel_contract"},
        history_len=16,
    )
    st = ProcessState(batch_size=8, device=torch.device("cpu"), data={}, y={}, meta={})
    mix(st, rng=torch.Generator().manual_seed(0))
    assert calls["active"] == 1
    assert calls["inactive"] == 0


def test_couplings_preserve_padded_channels_no_resurrection() -> None:
    device = torch.device("cpu")
    history_len = 48
    total_len = 160
    signal = torch.randn((8, 4, total_len), generator=torch.Generator().manual_seed(5))
    ch_mask = torch.tensor([[True, True, False, False]] * 8, dtype=torch.bool)
    tgt_mask = torch.tensor([[True, False, False, False]] * 8, dtype=torch.bool)
    contract = ChannelContract.default_univariate(8, 4, total_len, device).replace(
        channel_mask=ch_mask,
        target_mask=tgt_mask,
        known_future_mask=torch.zeros((8, 4), dtype=torch.bool),
    )
    for node in _all_couplings(history_len=history_len):
        st = ProcessState(
            batch_size=8,
            device=device,
            data={"latent": signal.clone(), "channel_contract": contract},
            y={},
            meta={},
        )
        out = node(st, rng=torch.Generator().manual_seed(17))
        out_contract = out.data["channel_contract"]
        assert torch.equal(out_contract.channel_mask, ch_mask), (
            f"{node.__class__.__name__} resurrected padded channels!"
        )
        if not isinstance(node, IdentityCouplingNode):
            assert torch.all(out.data["latent"][:, 2:, :] == 0.0), (
                f"{node.__class__.__name__} wrote nonzero values to padded channels!"
            )


def test_functional_coupling_shared_source_lag_obs_and_passthrough() -> None:
    device = torch.device("cpu")
    batch_size, channels, total_len = 16, 4, 96
    signal = torch.randn((batch_size, channels, total_len), generator=torch.Generator().manual_seed(13))
    obs_mask = torch.ones((batch_size, channels, total_len), dtype=torch.bool, device=device)
    obs_mask[:, 0, 10] = False
    obs_mask[:, 1, 10] = False
    obs_mask[:, 2, 10] = False
    obs_mask[:, 3, 10] = False
    ch_mask = torch.ones((batch_size, channels), dtype=torch.bool, device=device)
    # Rows 0..1 have V_b == 1 (must pass through bit-unchanged including contract).
    ch_mask[0] = torch.tensor([True, False, False, False])
    ch_mask[1] = torch.tensor([False, False, True, False])
    # Row 2 has V_b == 2 (must always couple with 1 source and 1 follower).
    ch_mask[2] = torch.tensor([True, False, True, False])
    is_bin = torch.ones((batch_size, channels), dtype=torch.bool, device=device)
    contract = ChannelContract(
        channel_mask=ch_mask,
        target_mask=ch_mask.clone(),
        known_future_mask=torch.zeros((batch_size, channels), dtype=torch.bool, device=device),
        is_binary=is_bin,
        obs_mask=obs_mask,
        origin=torch.full((batch_size,), 64, dtype=torch.int64, device=device),
        future_cutoff=torch.full((batch_size, channels), 64, dtype=torch.int64, device=device),
    )

    node = FunctionalCouplingNode(max_lag=4, history_len=24, tail_shock_prob=0.0)
    out_a = node(
        ProcessState(
            batch_size=batch_size,
            device=device,
            data={"latent": signal.clone(), "channel_contract": contract},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(101),
    )
    meta = out_a.meta["functional_coupling"]
    assert meta["effectively_coupled"][:2].tolist() == [False, False]
    assert bool(meta["effectively_coupled"][2:].all().item())
    # V_b <= 1 rows pass through bit-unchanged (signal and contract).
    torch.testing.assert_close(out_a.data["latent"][:2], signal[:2], rtol=0.0, atol=0.0)
    assert torch.equal(out_a.data["channel_contract"].is_binary[:2], is_bin[:2])
    assert torch.equal(out_a.data["channel_contract"].obs_mask[:2], obs_mask[:2])
    # V_b == 2 row has exactly 1 source and 1 follower; source is_binary preserved when tail_shock_prob=0.
    assert int(meta["source_channels"][2].sum().item()) == 1
    assert int(meta["is_follower"][2].sum().item()) == 1
    src_ch = int(meta["source_channels"][2].nonzero()[0].item())
    fol_ch = int(meta["is_follower"][2].nonzero()[0].item())
    assert bool(out_a.data["channel_contract"].is_binary[2, src_ch].item())
    assert not bool(out_a.data["channel_contract"].is_binary[2, fol_ch].item())

    # Intervening on an active source with a fresh random series changes its followers (and NOT non-descendants).
    signal_cf = signal.clone()
    fresh = torch.randn((total_len,), generator=torch.Generator().manual_seed(999)) * 3.0
    intervened_src: dict[int, int] = {}
    for b in range(2, batch_size):
        s_idx = int(meta["follower_sources"][b, meta["is_follower"][b]][0].item())
        intervened_src[b] = s_idx
        signal_cf[b, s_idx, :] = fresh
    out_b = node(
        ProcessState(
            batch_size=batch_size,
            device=device,
            data={"latent": signal_cf, "channel_contract": contract},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(101),
    )
    for b in range(2, batch_size):
        s_intervened = intervened_src[b]
        fol_indices = meta["is_follower"][b].nonzero().squeeze(-1).tolist()
        for f_idx in fol_indices:
            lag = int(meta["lags"][b, f_idx].item())
            if 10 + lag < total_len:
                assert not bool(out_a.data["channel_contract"].obs_mask[b, f_idx, 10 + lag].item())
            diff = float((out_b.data["latent"][b, f_idx] - out_a.data["latent"][b, f_idx]).abs().max().item())
            if int(meta["follower_sources"][b, f_idx].item()) == s_intervened:
                assert diff > 1e-3, f"Follower {f_idx} in row {b} did not react to source intervention."
            else:
                assert diff == 0.0, f"Unrelated follower {f_idx} in row {b} changed unexpectedly."
        # Non-intervened sources stay bit-identical.
        for s_idx in meta["source_channels"][b].nonzero().squeeze(-1).tolist():
            if s_idx != s_intervened:
                torch.testing.assert_close(
                    out_b.data["latent"][b, s_idx], out_a.data["latent"][b, s_idx], rtol=0.0, atol=0.0
                )

    # Large-amplitude root scaling check (history_len >= 4 prevents tanh saturation).
    big = signal * 50.0
    big_out = node(
        ProcessState(
            batch_size=batch_size,
            device=device,
            data={"latent": big, "channel_contract": contract},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(55),
    ).data["latent"]
    assert torch.isfinite(big_out).all()
    assert float(big_out[2:, :].abs().std().item()) > 1.0


def test_cointegration_stationary_spread_even_with_integrated_root() -> None:
    from aiono import JumpDiffusionNode

    device = torch.device("cpu")
    root = JumpDiffusionNode(seq_len=512, history_len=64, channels=4, integrate=True)
    st = root(ProcessState(batch_size=128, device=device, data={}, y={}, meta={}), rng=torch.Generator().manual_seed(3))
    coint = CointegrationCouplingNode(rank=2, spread_ratio_range=(0.2, 0.4), spread_phi_range=(0.7, 0.85))
    out = coint(st, rng=torch.Generator().manual_seed(19))
    x = out.data["latent"]
    loadings = out.meta["cointegration"]["loadings"]
    proj = torch.einsum("bcr,bct->brt", loadings, x)
    orth = x - torch.einsum("bcr,brt->bct", loadings, proj)
    early_var = float(orth[:, :, 32:112].var().item())
    late_var = float(orth[:, :, 432:512].var().item())
    assert late_var < 2.0 * early_var, f"Spread drifted nonstationarily: {early_var:.4f} -> {late_var:.4f}"


def test_scm_constant_prefix_no_amplification_blowup() -> None:
    device = torch.device("cpu")
    history_len = 48
    total_len = 256
    signal = torch.zeros((8, 4, total_len), dtype=torch.float32)
    signal[:, 0, 5:] = 0.05  # tiny step inside prefix
    signal[:, :, 120:] = 1.0
    scm = CausalLaggedSCMNode(history_len=history_len, num_hops=3, min_lag=1, max_lag=8)
    out = scm(
        ProcessState(batch_size=8, device=device, data={"latent": signal}, y={}, meta={}),
        rng=torch.Generator().manual_seed(11),
    ).data["latent"]
    assert torch.isfinite(out).all()
    assert float(out.abs().max().item()) < 20.0


def test_packed_mixture_preserves_family_meta_and_survives_bf16_autocast() -> None:
    from aiono import build_tier1_root_mixture

    device = torch.device("cpu")
    history_len = 48
    root_mix = build_tier1_root_mixture(seq_len=128, history_len=history_len, channels=4)
    coupling_mix = PackedMixtureNode(
        families={
            "identity": IdentityCouplingNode(),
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
    graph = ProcessGraph(
        name="PackedMetaAndAmp",
        outputs={"latent", "channel_contract"},
        graph=[root_mix, coupling_mix, HistoryCropNode(history_len=history_len)],
    )
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        ls = graph(batch_size=32, device=device, rng=torch.Generator().manual_seed(2026))
    assert ls.latent is not None and ls.latent.dtype == torch.float32
    assert torch.isfinite(ls.latent).all()
    pm = ls.meta["packed_mixtures"]["coupling_family_id"]
    assert "family_meta" in pm
    if pm["family_counts"]["scm"] > 0:
        assert "causal_dag" in pm["family_meta"]["scm"]
        assert "row_indices" in pm["family_meta"]["scm"]
    if pm["family_counts"]["coint"] > 0:
        assert "cointegration" in pm["family_meta"]["coint"]


def test_fp64_mgs_orthonormality_tail_and_haar_sign_balance() -> None:
    from aiono.processes.coupling import _random_orthogonal_batch

    device = torch.device("cpu")
    q_mats = _random_orthogonal_batch(
        8192, 12, 12, rng=torch.Generator().manual_seed(2026), device=device
    ).to(dtype=torch.float64)
    eye = torch.eye(12, dtype=torch.float64)[None, :, :]
    gram_err = (torch.bmm(q_mats.transpose(-2, -1), q_mats) - eye).abs().amax(dim=(-2, -1))
    assert float(gram_err.max().item()) < 1e-5
    dets = torch.linalg.det(q_mats)
    pos_frac = float((dets > 0).float().mean().item())
    assert 0.45 <= pos_frac <= 0.55


def test_active_subspace_noncontiguous_masks_scm_v2_and_variable_width() -> None:
    from aiono import VariableChannelCountNode

    device = torch.device("cpu")
    # 1. Non-contiguous mask [True, False, True, False, True] preserves exact rank 3 in LinearFactor & Regime.
    mask_nc = torch.tensor([[True, False, True, False, True]] * 16, dtype=torch.bool, device=device)
    sig_nc = torch.randn((16, 5, 128), generator=torch.Generator().manual_seed(7))
    contract_nc = ChannelContract.default_univariate(16, 5, 128, device).replace(
        channel_mask=mask_nc,
        target_mask=mask_nc.clone(),
    )
    active_idx = [0, 2, 4]
    eye3 = torch.eye(3, dtype=torch.float32)

    for lin_mode in ("uniform", "dominant", "power_law", "dipole"):
        lin_out = LinearFactorCouplingNode(mode=lin_mode, dipole_rank=3)(
            ProcessState(
                batch_size=16,
                device=device,
                data={"latent": sig_nc.clone(), "channel_contract": contract_nc},
                y={},
                meta={},
            ),
            rng=torch.Generator().manual_seed(13),
        )
        assert torch.all(lin_out.data["latent"][:, [1, 3], :] == 0.0)
        lin_meta = lin_out.meta["linear_coupling"]
        if lin_mode == "dipole":
            assert "column_norms" in lin_meta
            assert "singular_values" not in lin_meta
        else:
            sv = lin_meta["singular_values"]
            assert torch.all(sv[:, [1, 3]] == 0.0)
            frob = sv.square().sum(dim=-1).sqrt()
            torch.testing.assert_close(frob, torch.full((16,), 3.0 ** 0.5), rtol=1e-4, atol=1e-4)

    reg_out = RegimeCouplingNode(lag=1)(
        ProcessState(
            batch_size=16,
            device=device,
            data={"latent": sig_nc.clone(), "channel_contract": contract_nc},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(19),
    )
    mat1 = reg_out.meta["regime_coupling"]["matrix_1"]  # [B, 5, 5]
    mat0 = reg_out.meta["regime_coupling"]["matrix_0"]  # [B, 5, 5]
    assert torch.all(mat0[:, [1, 3], :] == 0.0) and torch.all(mat0[:, :, [1, 3]] == 0.0)
    assert torch.all(mat1[:, [1, 3], :] == 0.0) and torch.all(mat1[:, :, [1, 3]] == 0.0)
    for b in range(16):
        sub1 = mat1[b][active_idx][:, active_idx]
        torch.testing.assert_close(sub1.T @ sub1, eye3, rtol=1e-4, atol=1e-4)
        sub0_row_norms = mat0[b][active_idx][:, active_idx].norm(dim=-1)
        torch.testing.assert_close(sub0_row_norms, torch.ones(3), rtol=1e-4, atol=1e-4)

    # 2. CausalLaggedSCMNode at V=2 inside C=12 ALWAYS has >= 1 active edge (no empty DAGs).
    mask_v2 = torch.zeros((64, 12), dtype=torch.bool, device=device)
    mask_v2[:, 3] = True
    mask_v2[:, 9] = True
    sig_v2 = torch.randn((64, 12, 96), generator=torch.Generator().manual_seed(29))
    contract_v2 = ChannelContract.default_univariate(64, 12, 96, device).replace(
        channel_mask=mask_v2,
        target_mask=mask_v2.clone(),
    )
    scm_out = CausalLaggedSCMNode(history_len=32, num_hops=3, min_lag=1, max_lag=4, edge_prob=0.2)(
        ProcessState(
            batch_size=64,
            device=device,
            data={"latent": sig_v2, "channel_contract": contract_v2},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(31),
    )
    adj = scm_out.meta["causal_dag"]["adjacency"]  # [64, 12, 12]
    edge_counts = (adj != 0.0).sum(dim=(1, 2))
    assert bool((edge_counts >= 1).all().item())
    assert torch.all(scm_out.data["latent"][~mask_v2] == 0.0)

    # 3. VariableChannelCountNode preserves >= 1 target and invalidates oracle when dropping channels.
    v_node = VariableChannelCountNode(min_channels=1, max_channels=3, contiguous=False)
    base_c = ChannelContract.default_univariate(32, 5, 32, device).replace(
        target_mask=torch.tensor([[False, False, False, True, False]] * 32, dtype=torch.bool),
        known_future_mask=torch.tensor([[True, False, False, False, False]] * 32, dtype=torch.bool),
    )
    v_out = v_node(
        ProcessState(
            batch_size=32,
            device=device,
            data={"latent": torch.randn(32, 5, 32), "channel_contract": base_c},
            y={},
            meta={"has_oracle": True, "oracle_valid": True},
        ),
        rng=torch.Generator().manual_seed(37),
    )
    vc = v_out.data["channel_contract"]
    assert bool((vc.channel_mask.sum(dim=1) >= 1).all().item())
    assert bool((vc.channel_mask.sum(dim=1) <= 3).all().item())
    assert bool((vc.target_mask.sum(dim=1) >= 1).all().item())
    assert torch.all(v_out.data["latent"][~vc.channel_mask] == 0.0)
    assert v_out.meta["oracle_valid"] is False


def test_cointegration_root_and_preserve_residuals_stationarity() -> None:
    from aiono import CointegrationRootNode, JumpDiffusionNode

    device = torch.device("cpu")
    # 1. CointegrationRootNode rejects channels < 2 and generates guaranteed I(1) trends + I(0) spreads.
    with pytest.raises(ValueError, match="channels >= 2"):
        CointegrationRootNode(seq_len=64, channels=1)

    root = CointegrationRootNode(seq_len=256, history_len=32, channels=4, rank=2)
    st_root = root(
        ProcessState(batch_size=64, device=device, data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(17),
    )
    xr = st_root.data["latent"]
    loadings_r = st_root.meta["cointegration_root"]["loadings"]
    proj_r = torch.einsum("bcr,bct->brt", loadings_r, xr)
    orth_r = xr - torch.einsum("bcr,brt->bct", loadings_r, proj_r)
    assert float(orth_r[:, :, 200:].var().item()) < 2.0 * float(orth_r[:, :, 32:100].var().item())
    assert float(proj_r[:, :, 220:].var().item()) > 2.5 * float(proj_r[:, :, 16:48].var().item())

    # 2. preserve_residuals=True keeps spreads stationary I(0) on integrated JumpDiffusionNode roots,
    #    preserves upstream root dependence, propagates obs_mask, and passes V_b <= 1 unchanged.
    with pytest.raises(ValueError, match="history_len >= 2"):
        CointegrationCouplingNode(preserve_residuals=True, history_len=0)

    jd = JumpDiffusionNode(seq_len=512, history_len=64, channels=4, integrate=True)
    st_jd = jd(
        ProcessState(batch_size=64, device=device, data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(23),
    )
    sig_jd = st_jd.data["latent"].clone()
    obs_mask = torch.ones_like(sig_jd, dtype=torch.bool)
    obs_mask[:, 0, 100] = False
    ch_mask = torch.ones((64, 4), dtype=torch.bool)
    ch_mask[0] = torch.tensor([True, False, False, False])  # V_b == 1 passthrough
    ch_mask[1] = torch.tensor([True, False, True, False])  # V_b == 2 -> effective_rank == 1
    is_bin = torch.zeros((64, 4), dtype=torch.bool)
    is_bin[0, 0] = True
    c_in = ChannelContract.default_univariate(64, 4, 576, device).replace(
        channel_mask=ch_mask,
        target_mask=ch_mask.clone(),
        obs_mask=obs_mask,
        is_binary=is_bin,
    )
    node = CointegrationCouplingNode(
        rank=2,
        preserve_residuals=True,
        history_len=64,
        spread_ratio_range=(0.2, 0.4),
        spread_phi_range=(0.7, 0.85),
    )
    out_a = node(
        ProcessState(
            batch_size=64,
            device=device,
            data={"latent": sig_jd, "channel_contract": c_in},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(29),
    )
    assert out_a.meta["cointegration"]["effective_rank"][0].item() == 0
    assert out_a.meta["cointegration"]["effective_rank"][1].item() == 1
    assert out_a.meta["cointegration"]["effective_rank"][2].item() == 2
    # V_b == 1 row bit-unchanged (signal & contract).
    torch.testing.assert_close(out_a.data["latent"][0], sig_jd[0], rtol=0.0, atol=0.0)
    assert bool(out_a.data["channel_contract"].is_binary[0, 0].item())
    # obs_mask missingness at t=100 (and diff neighbor t=101) propagated on coupled rows (never reset all-True).
    assert not bool(out_a.data["channel_contract"].obs_mask[2, :, 100].any().item())
    assert not bool(out_a.data["channel_contract"].obs_mask[2, :, 101].any().item())
    # Stationary I(0) orthogonal spread even on integrated jump-diffusion roots.
    x_c = out_a.data["latent"][2:]
    l_c = out_a.meta["cointegration"]["loadings"][2:]
    orth_c = x_c - torch.einsum("bcr,brt->bct", l_c, torch.einsum("bcr,bct->brt", l_c, x_c))
    assert float(orth_c[:, :, 440:].var().item()) < 2.0 * float(orth_c[:, :, 64:180].var().item())

    # Upstream root survival: perturbing sig_jd changes output.
    sig_jd_alt = sig_jd + 2.0 * torch.randn_like(sig_jd)
    out_b = node(
        ProcessState(
            batch_size=64,
            device=device,
            data={"latent": sig_jd_alt, "channel_contract": c_in},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(29),
    )
    assert float((out_b.data["latent"][2:] - out_a.data["latent"][2:]).abs().max().item()) > 0.5
    # Strict causality for origin >= history_len.
    assert_causal_operator(
        lambda t, rng: node(
            ProcessState(
                batch_size=t.shape[0],
                device=t.device,
                data={"latent": t, "channel_contract": c_in},
                y={},
                meta={},
            ),
            rng=rng,
        ).data["latent"],
        sig_jd,
        origins=[64, 256],
        seed=29,
    )

    # Codex M5: CointegrationRootNode stationary OU init has no t=0 transient even at history_len=0.
    cr_stat = CointegrationRootNode(seq_len=64, history_len=0, channels=2, rank=1, spread_ratio_range=(0.5, 0.5), spread_phi_range=(0.94, 0.94))(
        ProcessState(batch_size=2048, device=device, data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(7),
    )
    x_s = cr_stat.data["latent"]
    l_s = cr_stat.meta["cointegration_root"]["loadings"]
    orth_s = x_s - torch.einsum("bcr,brt->bct", l_s, torch.einsum("bcr,bct->brt", l_s, x_s))
    var_t0 = float(orth_s[:, :, 0].var().item())
    var_tend = float(orth_s[:, :, -1].var().item())
    assert 0.5 * var_tend <= var_t0 <= 1.8 * var_tend

    # Claude H1 / M1 + Neon M2: flat-prefix steep sigmoid & high-mean saturation stay bounded.
    t_grid = torch.linspace(0.0, 1.0, 384)[None, None, :]
    sig_flat_jump = 0.58 * torch.sigmoid(50.0 * (t_grid - 0.45)).expand(8, 2, 384).contiguous()
    fc_out = FunctionalCouplingNode(
        modes=("abs", "softplus", "piecewise_linear", "tanh"),
        history_len=128,
        tail_shock_prob=0.0,
    )(
        ProcessState(batch_size=8, device=device, data={"latent": sig_flat_jump}, y={}, meta={}),
        rng=torch.Generator().manual_seed(3),
    ).data["latent"]
    assert float(fc_out.abs().max().item()) < 20.0

    cp_out = CointegrationCouplingNode(rank=1, preserve_residuals=True, history_len=128)(
        ProcessState(batch_size=8, device=device, data={"latent": sig_flat_jump}, y={}, meta={}),
        rng=torch.Generator().manual_seed(4),
    ).data["latent"]
    assert float(cp_out.abs().max().item()) < 20.0

    # Codex M4: prefix scaling never consumes contract-unavailable prefix timestamps [4:8].
    x_unavail_a = torch.randn((1, 2, 12), generator=torch.Generator().manual_seed(5))
    x_unavail_b = x_unavail_a.clone()
    x_unavail_b[:, :, 4:8] += 100.0
    c_early = ChannelContract.default_univariate(1, 2, 12, device).replace(
        origin=torch.tensor([10], dtype=torch.int64),
        future_cutoff=torch.full((1, 2), 4, dtype=torch.int64),
    )
    from aiono import Observation

    for op in (
        FunctionalCouplingNode(history_len=8, tail_shock_prob=0.0),
        CointegrationCouplingNode(rank=1, preserve_residuals=True, history_len=8),
        CausalLaggedSCMNode(history_len=8, num_hops=1, min_lag=1, max_lag=2),
    ):
        oa = op(
            ProcessState(batch_size=1, device=device, data={"latent": x_unavail_a, "channel_contract": c_early}, y={}, meta={}),
            rng=torch.Generator().manual_seed(11),
        )
        ob = op(
            ProcessState(batch_size=1, device=device, data={"latent": x_unavail_b, "channel_contract": c_early}, y={}, meta={}),
            rng=torch.Generator().manual_seed(11),
        )
        mia = ModelInput.from_observation(
            Observation(x=oa.data["latent"], y={}, meta={}, contract=oa.data["channel_contract"])
        )
        mib = ModelInput.from_observation(
            Observation(x=ob.data["latent"], y={}, meta={}, contract=ob.data["channel_contract"])
        )
        torch.testing.assert_close(mia.x, mib.x, rtol=0.0, atol=0.0)

    # Codex M6: RegimeCouplingNode with self_weight > 0 propagates lagged missingness separately from self obs.
    r_obs = torch.ones((1, 2, 12), dtype=torch.bool)
    r_obs[0, 1, 5] = False
    r_c = ChannelContract.default_univariate(1, 2, 12, device).replace(obs_mask=r_obs)
    r_out = RegimeCouplingNode(lag=2, self_weight=0.3)(
        ProcessState(
            batch_size=1,
            device=device,
            data={"latent": torch.randn(1, 2, 12), "channel_contract": r_c},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(7),
    )
    assert bool(r_out.data["channel_contract"].obs_mask[0, 0, 5].item())
    assert not bool(r_out.data["channel_contract"].obs_mask[0, 0, 7].item())


def test_linear_factor_coupling_dtypes_and_single_or_zero_active_channels() -> None:
    device = torch.device("cpu")
    mask = torch.tensor(
        [
            [True, True, False],   # active_count == 2 (coupled)
            [True, False, False],  # active_count == 1 (binary + known_future pass-through)
            [True, False, False],  # active_count == 1 (categorical + known_future pass-through)
            [False, False, False], # active_count == 0 (pass-through)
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
    for dtype in (torch.float64, torch.float32, torch.bfloat16, torch.float16):
        sig = torch.randn((4, 3, 24), generator=torch.Generator().manual_seed(17), dtype=dtype)
        sig[1, 1, 0] = float("nan")  # masked inactive channel must not poison row 1 pass-through
        contract = ChannelContract.default_univariate(4, 3, 24, device).replace(
            channel_mask=mask.clone(),
            target_mask=target_mask.clone(),
            obs_mask=obs.clone(),
            is_binary=is_bin.clone(),
            is_categorical=is_cat.clone(),
            known_future_mask=known_fut.clone(),
        )
        for mode in ("uniform", "dominant", "power_law", "dipole"):
            node = LinearFactorCouplingNode(mode=mode, dipole_rank=3)
            out_state = node(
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
            assert out.dtype == dtype
            assert torch.isfinite(out[0]).all()
            assert torch.equal(out[0, 2, :], torch.zeros_like(out[0, 2, :]))
            # active_count <= 1 rows pass through bit-unchanged (including NaN on masked channel).
            torch.testing.assert_close(out[1:], sig[1:], rtol=0.0, atol=0.0, equal_nan=True)
            out_contract = out_state.data["channel_contract"]
            out_contract.validate_for_signal(out, name=f"LinearFactorCouplingNode[{mode},{dtype}]")
            assert torch.equal(out_contract.channel_mask[1:], contract.channel_mask[1:])
            assert torch.equal(out_contract.obs_mask[1:], contract.obs_mask[1:])
            assert torch.equal(out_contract.is_binary[1:], contract.is_binary[1:])
            assert torch.equal(out_contract.is_categorical[1:], contract.is_categorical[1:])
            assert torch.equal(out_contract.known_future_mask[1:], contract.known_future_mask[1:])
            if dtype == torch.float64 and mode == "uniform":
                in_e = sig[0, :2, :].square().sum()
                out_e = out[0, :2, :].square().sum()
                torch.testing.assert_close(out_e, in_e, rtol=1e-12, atol=1e-12)

    # float16 and bfloat16 overflow safety: large representable inputs stay finite without inf/NaN.
    fp16_max = float(torch.finfo(torch.float16).max)
    big_fp16 = torch.full((2, 3, 8), fp16_max, dtype=torch.float16, device=device)
    big_out = LinearFactorCouplingNode(mode="uniform")(
        ProcessState(batch_size=2, device=device, data={"latent": big_fp16}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(53),
    ).data["latent"]
    assert big_out.dtype == torch.float16 and torch.isfinite(big_out).all()
    assert float(big_out.abs().max().item()) == fp16_max

    big_bf16 = torch.full((1, 3, 8), 2.5e38, dtype=torch.bfloat16, device=device)
    big_bf16_out = LinearFactorCouplingNode(mode="dipole")(
        ProcessState(batch_size=1, device=device, data={"latent": big_bf16}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(0),
    ).data["latent"]
    assert big_bf16_out.dtype == torch.bfloat16 and torch.isfinite(big_bf16_out).all()

    # Integer input promotes to float32, and complex tensors fail fast for C=1 and C=3.
    int_sig = torch.randint(-3, 4, (2, 3, 12), dtype=torch.int64, device=device)
    int_out = LinearFactorCouplingNode(mode="uniform")(
        ProcessState(batch_size=2, device=device, data={"latent": int_sig}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(59),
    ).data["latent"]
    assert int_out.dtype == torch.float32 and torch.isfinite(int_out).all()
    for ch in (1, 3):
        for c_dtype in (torch.complex64, torch.complex128):
            c_sig = torch.full((2, ch, 8), 1j, dtype=c_dtype, device=device)
            with pytest.raises(ValueError, match="real-valued"):
                LinearFactorCouplingNode(mode="uniform")(
                    ProcessState(batch_size=2, device=device, data={"latent": c_sig}, y={}, meta={}),
                    rng=torch.Generator(device=device).manual_seed(61),
                )

    # C == 2 with active_count == 1 and dipole_rank > C.
    mask_2 = torch.tensor([[True, False], [True, True]], dtype=torch.bool, device=device)
    sig_2 = torch.randn((2, 2, 16), generator=torch.Generator().manual_seed(31), dtype=torch.float64)
    c_2 = ChannelContract.default_univariate(2, 2, 16, device).replace(
        channel_mask=mask_2.clone(), target_mask=mask_2.clone()
    )
    out_2 = LinearFactorCouplingNode(mode="dipole", dipole_rank=3)(
        ProcessState(batch_size=2, device=device, data={"latent": sig_2.clone(), "channel_contract": c_2}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(37),
    ).data["latent"]
    assert out_2.dtype == torch.float64 and torch.isfinite(out_2).all()
    torch.testing.assert_close(out_2[0], sig_2[0], rtol=0.0, atol=0.0)
