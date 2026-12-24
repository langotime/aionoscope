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
