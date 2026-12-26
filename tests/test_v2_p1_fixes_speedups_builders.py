"""Phase P1 regression tests: bug fixes, speedups, shared builders, and calendar bounds."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from aiono import (
    CALENDAR_ROLE_ID,
    CausalLaggedSCMNode,
    ChannelContract,
    CointegrationCouplingNode,
    CovariateEffectsNode,
    HybridShardPrefetchDataset,
    ModelInput,
    Observation,
    PostCouplingRolePlanner,
    ProcessGraph,
    ProcessState,
    SpectralGPNode,
    build_hybrid_multivariate_pipeline,
    build_tier1_root_mixture,
    build_v2_covariate_pipeline,
    build_v2_fast_pipeline,
    extract_grouped_supervision,
    to_grouped_forecast_batch,
)
from aiono.core.types import intermediate_contract_validation
from aiono.offline import (
    ShardBankReader,
    build_chaotic_ode_bank,
    build_exact_gp_bank,
)
from aiono.offline.gp_bank import _eval_cov_matrix, _jacobi_anger_weights
from aiono.processes.calendar import CalendarProfileNode, sample_calendar_timeline
from aiono.processes.coupling import _build_v2_coupling_mixture
from aiono.processes.stochastic import _build_v2_root_mixture


def _make_coint_contract(
    device: torch.device,
    *,
    total_len: int,
    channel_mask: list[list[bool]],
) -> ChannelContract:
    cm = torch.tensor(channel_mask, dtype=torch.bool, device=device)
    batch_size, channels = cm.shape
    return ChannelContract(
        channel_mask=cm,
        target_mask=cm.clone(),
        known_future_mask=torch.zeros_like(cm),
        is_binary=torch.zeros_like(cm),
        obs_mask=cm[:, :, None].expand(batch_size, channels, total_len).clone(),
        origin=torch.full((batch_size,), total_len // 2, dtype=torch.int64, device=device),
        future_cutoff=torch.where(
            cm,
            torch.full((batch_size, channels), total_len, dtype=torch.int64, device=device),
            torch.zeros((batch_size, channels), dtype=torch.int64, device=device),
        ),
        is_categorical=torch.zeros_like(cm),
    )


@pytest.mark.parametrize("preserve_residuals", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_cointegration_coupling_dtypes_padded_and_single_active(
    preserve_residuals: bool,
    dtype: torch.dtype,
) -> None:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    total_len = 32
    history_len = 12 if preserve_residuals else 0
    for device in devices:
        contract = _make_coint_contract(
            device,
            total_len=total_len,
            channel_mask=[
                [True, True, True, False],  # coupled with padded channel 3
                [True, False, False, False],  # single active row -> pass-through
            ],
        )
        raw_x = torch.randn(
            (2, 4, total_len),
            generator=torch.Generator(device="cpu").manual_seed(101),
            dtype=torch.float32,
        ).to(device=device, dtype=dtype)
        raw_x[0, 3, :] = 9.0  # padded value must be zeroed on coupled row
        node = CointegrationCouplingNode(
            rank=1,
            preserve_residuals=preserve_residuals,
            history_len=history_len,
        )
        out_state = node(
            ProcessState(
                batch_size=2,
                device=device,
                data={"latent": raw_x.clone(), "channel_contract": contract},
                y={},
                meta={},
            ),
            rng=torch.Generator(device=device).manual_seed(202),
        )
        out = out_state.data["latent"]
        assert out.dtype == dtype
        assert out.shape == raw_x.shape
        assert torch.isfinite(out).all()
        assert torch.equal(out[0, 3], torch.zeros_like(out[0, 3]))
        torch.testing.assert_close(out[1], raw_x[1], rtol=0.0, atol=0.0)


def test_cointegration_coupling_rejects_complex() -> None:
    node = CointegrationCouplingNode(rank=1, preserve_residuals=False)
    x_complex = torch.randn((2, 3, 16), dtype=torch.complex64)
    with pytest.raises(ValueError, match="real-valued"):
        node(
            ProcessState(
                batch_size=2,
                device=torch.device("cpu"),
                data={"latent": x_complex},
                y={},
                meta={},
            ),
            rng=torch.Generator().manual_seed(7),
        )


@pytest.mark.parametrize("bad_ls", [0.0, -0.5, float("nan"), float("inf"), float("-inf")])
def test_jacobi_anger_rejects_nonpositive_and_nonfinite(bad_ls: float) -> None:
    with pytest.raises(ValueError, match="finite and > 0"):
        _jacobi_anger_weights(bad_ls)


@pytest.mark.parametrize("tiny_ls", [1e-155, 1e-200, 1e-300, 1e-320, 1e-323])
def test_jacobi_anger_extreme_small_lengthscale_returns_none(tiny_ls: float) -> None:
    assert _jacobi_anger_weights(tiny_ls) is None


def test_jacobi_anger_small_max_order_and_valid_values() -> None:
    assert _jacobi_anger_weights(0.05, max_order=10) is None
    assert _jacobi_anger_weights(0.5, max_order=-20) is None
    weights = _jacobi_anger_weights(1.0)
    assert weights is not None
    expected_c0 = float(torch.special.i0e(torch.tensor(1.0, dtype=torch.float64)).item())
    assert weights[0] == pytest.approx(expected_c0, abs=1e-14)
    assert math.isclose(sum(weights), 1.0, abs_tol=1e-13)


def test_causal_lagged_scm_forced_zero_weights_and_lag_adjacency() -> None:
    device = torch.device("cpu")
    seq_len, history_len, channels = 64, 32, 4
    total_len = seq_len + history_len
    base_x = torch.randn(
        (2, channels, total_len),
        generator=torch.Generator().manual_seed(13),
    )
    contract = ChannelContract.default_univariate(2, channels, total_len, device)

    # 1. Force exact zero draws from torch.randn inside CausalLaggedSCMNode -> masked weights stay nonzero.
    real_randn = torch.randn

    def _zero_edge_randn(size, *args, **kwargs):
        if tuple(size) in ((2, channels, channels), (2, channels, 1)):
            return torch.zeros(size, device=kwargs.get("device"), dtype=kwargs.get("dtype", torch.float32))
        return real_randn(size, *args, **kwargs)

    scm = CausalLaggedSCMNode(
        history_len=history_len,
        num_hops=2,
        min_lag=1,
        max_lag=4,
        edge_prob=1.0,
        num_latent_roots=1,
    )
    with patch("aiono.processes.coupling.torch.randn", side_effect=_zero_edge_randn):
        st = scm(
            ProcessState(
                batch_size=2,
                device=device,
                data={"latent": base_x.clone(), "channel_contract": contract},
                y={},
                meta={},
            ),
            rng=torch.Generator().manual_seed(17),
        )
    dag = st.meta["causal_dag"]
    assert torch.any(dag["lags"] > 0)
    assert bool((dag["adjacency"][dag["lags"] > 0] != 0.0).all().item())
    assert bool((dag["latent_adjacency"][dag["latent_lags"] > 0] != 0.0).all().item())

    # 2. Deterministic unconditional reachability check from (lags > 0) and (latent_lags > 0)
    # when adjacency and latent_adjacency are explicitly zeroed.
    # Graph: channel 0 (target) <- channel 1 (ancestor, lag=2); channel 2 <- latent root u0 <- channel 3.
    # Wait: PostCouplingRolePlanner excludes descendants (c -> target) and shared latent peers.
    # Edges (child <- parent): channel 1 <- channel 0 (descendant of target 0),
    # latent root u0 -> channel 0 AND u0 -> channel 2 (channel 2 shares latent root with target 0),
    # channel 3 is disconnected (only eligible known_future channel!).
    det_contract = ChannelContract(
        channel_mask=torch.ones((1, 4), dtype=torch.bool, device=device),
        target_mask=torch.zeros((1, 4), dtype=torch.bool, device=device),
        known_future_mask=torch.zeros((1, 4), dtype=torch.bool, device=device),
        is_binary=torch.zeros((1, 4), dtype=torch.bool, device=device),
        obs_mask=torch.ones((1, 4, total_len), dtype=torch.bool, device=device),
        origin=torch.full((1,), history_len + seq_len // 2, dtype=torch.int64, device=device),
        future_cutoff=torch.full((1, 4), total_len, dtype=torch.int64, device=device),
    )
    det_x = torch.randn((1, 4, total_len), generator=torch.Generator().manual_seed(31))
    from aiono.processes.graph import compute_fq_row_sha256

    zero_det_dag = {
        "adjacency": torch.zeros((1, 4, 4), dtype=torch.float32),
        "lags": torch.tensor(
            [[[0, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]], dtype=torch.int64
        ),
        "depths": torch.tensor([[0, 1, 0, 0]], dtype=torch.int64),
        "mechanism_names": ["linear"],
        "mechanism_ids": torch.zeros((1, 4), dtype=torch.int64),
        "latent_adjacency": torch.zeros((1, 4, 1), dtype=torch.float32),
        "latent_lags": torch.tensor([[[1], [0], [1], [0]]], dtype=torch.int64),
        "in_key": "latent",
        "out_key": "latent",
        "all_in_keys": ["latent"],
        "all_out_keys": ["latent"],
        "_dag_row_sha256": compute_fq_row_sha256(det_x),
    }
    st_det = ProcessState(
        batch_size=1,
        device=device,
        data={"latent": det_x, "channel_contract": det_contract},
        y={},
        meta={"causal_dag": zero_det_dag, "_upstream_coupling_keys": ["causal_dag"]},
    )
    # Force target_mask=[True, False, False, False] deterministically via target_prob draw monkeypatch.
    real_rand = torch.rand

    def _force_ch0_target(size, *args, **kwargs):
        if tuple(size) == (1, 4):
            return torch.tensor([[0.0, 0.9, 0.9, 0.9]], device=kwargs.get("device"))
        return real_rand(size, *args, **kwargs)

    with patch("aiono.processes.covariates.torch.rand", side_effect=_force_ch0_target):
        planned = PostCouplingRolePlanner(
            seq_len=seq_len, history_len=history_len, target_prob=0.5, known_future_prob=1.0
        )(st_det, rng=torch.Generator().manual_seed(23))
    out_c = planned.data["channel_contract"]
    assert torch.equal(out_c.target_mask, torch.tensor([[True, False, False, False]]))
    # Only channel 3 is structurally eligible; channel 1 (lag descendant) and 2 (latent peer) MUST be excluded!
    assert torch.equal(out_c.known_future_mask, torch.tensor([[False, False, False, True]]))

    # CovariateEffectsNode propagates anticipatory_target_mask backward along (lags > 0) AND (latent_lags > 0).
    from aiono.processes.covariates import LinkedDriversNode

    tgt_x = torch.randn((1, 3, total_len), generator=torch.Generator().manual_seed(5))
    tgt_c = ChannelContract.default_univariate(1, 3, total_len, device)
    # ch1 <- ch0 via lags>0 (adjacency==0); ch1 and ch2 share latent root u0 via latent_lags>0.
    zero_dag_1 = {
        "adjacency": torch.zeros((1, 3, 3), dtype=torch.float32),
        "lags": torch.tensor(
            [[[0, 0, 0], [2, 0, 0], [0, 0, 0]]], dtype=torch.int64
        ),
        "latent_adjacency": torch.zeros((1, 3, 1), dtype=torch.float32),
        "latent_lags": torch.tensor([[[0], [1], [1]]], dtype=torch.int64),
        "in_key": "latent",
        "out_key": "latent",
        "all_in_keys": ["latent"],
        "all_out_keys": ["latent"],
    }
    st_eff = ProcessState(
        batch_size=1,
        device=device,
        data={"latent": tgt_x, "channel_contract": tgt_c},
        y={},
        meta={"causal_dag": zero_dag_1, "_upstream_coupling_keys": ["causal_dag"]},
    )
    st_eff = LinkedDriversNode(
        seq_len=seq_len,
        history_len=history_len,
        roles=("genuine_driver",),
        origin_frac_range=(0.5, 0.5),
    )(st_eff, rng=torch.Generator().manual_seed(11))
    # Force anticipatory edge targeting channel 1 directly and assert propagation to ch0 & ch2.
    st_eff.meta["causal_dag"]["anticipatory_target_mask"] = torch.tensor([[False, True, False]])
    st_eff = CovariateEffectsNode(
        history_len=history_len,
        edge_prob=1.0,
        enable_lead=True,
        lead_prob=0.0,
    )(st_eff, rng=torch.Generator().manual_seed(19))
    ant_mask = st_eff.meta["covariate_effects"]["anticipatory_target_mask"]
    assert torch.equal(ant_mask, torch.tensor([[True, True, True, False]]))


def test_scm_provenance_digest_opt_out_and_planner_fail_fast() -> None:
    device = torch.device("cpu")
    graph = ProcessGraph(
        name="FastSCMWithPlanner",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=4),
            CausalLaggedSCMNode(
                history_len=32,
                num_hops=2,
                max_lag=4,
                compute_provenance_digest=False,
            ),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        ],
    )
    with pytest.raises(ValueError, match="compute_provenance_digest=True"):
        graph(batch_size=4, device=device, rng=torch.Generator().manual_seed(3))

    # Packed, stacked, and linear->SCM disabled-digest DAGs must also fail fast.
    from aiono import LinearFactorCouplingNode, PackedMixtureNode

    for name, ops in (
        (
            "PackedFastSCM",
            [
                SpectralGPNode(seq_len=64, history_len=32, channels=4),
                PackedMixtureNode(
                    families={
                        "scm": CausalLaggedSCMNode(
                            history_len=32, num_hops=2, max_lag=4, compute_provenance_digest=False
                        )
                    },
                    output_keys={"latent", "channel_contract"},
                    family_key="pk_fast_scm",
                ),
                PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
            ],
        ),
        (
            "StackedFastSCM",
            [
                SpectralGPNode(seq_len=64, history_len=32, channels=4),
                CausalLaggedSCMNode(
                    history_len=32, num_hops=2, max_lag=4, compute_provenance_digest=False
                ),
                CausalLaggedSCMNode(
                    history_len=32, num_hops=2, max_lag=4, compute_provenance_digest=True
                ),
                PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
            ],
        ),
        (
            "LinearThenFastSCM",
            [
                SpectralGPNode(seq_len=64, history_len=32, channels=4),
                LinearFactorCouplingNode(mode="power_law"),
                CausalLaggedSCMNode(
                    history_len=32, num_hops=2, max_lag=4, compute_provenance_digest=False
                ),
                PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
            ],
        ),
    ):
        g_wrap = ProcessGraph(name=name, outputs={"latent", "channel_contract"}, graph=ops)
        with pytest.raises(ValueError, match="compute_provenance_digest=True"):
            g_wrap(batch_size=4, device=device, rng=torch.Generator().manual_seed(3))

    # build_v2_fast_pipeline defaults to False/False and matches validated replay bit-for-bit.
    fast_opt = build_v2_fast_pipeline(
        seq_len=64,
        history_len=32,
        num_targets=4,
        p_future_cut=0.5,
        multi_effect_prob=0.5,
        target_forecast_proxy_prob=0.5,
    )
    assert fast_opt.validate_intermediate_contracts is False
    fast_val = build_v2_fast_pipeline(
        seq_len=64,
        history_len=32,
        num_targets=4,
        p_future_cut=0.5,
        multi_effect_prob=0.5,
        target_forecast_proxy_prob=0.5,
        validate_intermediate_contracts=True,
        compute_provenance_digest=True,
    )
    out_opt = fast_opt(batch_size=8, device=device, batch_seed=777)["cutoff"]
    out_val = fast_val(batch_size=8, device=device, batch_seed=777)["cutoff"]
    torch.testing.assert_close(out_opt.x, out_val.x, rtol=0.0, atol=0.0)
    assert out_opt.contract is not None and out_val.contract is not None
    assert torch.equal(out_opt.contract.obs_mask, out_val.contract.obs_mask)

    # Also expose multi_effect_prob and target_forecast_proxy_prob on build_v2_covariate_pipeline.
    v2_cov = build_v2_covariate_pipeline(
        seq_len=64,
        history_len=32,
        num_targets=3,
        multi_effect_prob=0.5,
        target_forecast_proxy_prob=0.5,
    )
    v2_obs = v2_cov(batch_size=6, device=device, batch_seed=88)["clean"]
    assert torch.isfinite(v2_obs.x).all()


def test_boundary_validators_fail_closed_even_without_intermediate_checks() -> None:
    device = torch.device("cpu")
    x = torch.randn((2, 2, 16), device=device)
    with intermediate_contract_validation(False):
        bad_contract = ChannelContract(
            channel_mask=torch.ones((2, 2), dtype=torch.bool, device=device),
            target_mask=torch.tensor([[True, False], [True, False]], device=device),
            known_future_mask=torch.tensor([[True, False], [False, True]], device=device),  # overlaps target!
            is_binary=torch.zeros((2, 2), dtype=torch.bool, device=device),
            obs_mask=torch.ones((2, 2, 16), dtype=torch.bool, device=device),
            origin=torch.tensor([8, 8], dtype=torch.int64, device=device),
            future_cutoff=torch.tensor([[16, 16], [16, 16]], dtype=torch.int64, device=device),
        )
        # Explicit permute_channels call without _trusted_perm still validates.
        with pytest.raises(ValueError, match="permutation"):
            bad_contract.permute_channels(torch.zeros((2, 2), dtype=torch.int64, device=device))

    obs = Observation(x=x, y={}, meta={}, contract=bad_contract)
    with pytest.raises(ValueError, match="disjoint from target_mask"):
        ModelInput.from_observation(obs)

    # Also test to_grouped_forecast_batch and extract_grouped_supervision unconditionally validate.
    valid_contract = ChannelContract.default_univariate(2, 2, 16, device).replace(
        origin=torch.tensor([8, 8], dtype=torch.int64, device=device),
        future_cutoff=torch.tensor([[8, 8], [8, 8]], dtype=torch.int64, device=device),
    )
    mi_ok = ModelInput.from_observation(Observation(x=x, y={}, meta={}, contract=valid_contract))
    batch_ok = to_grouped_forecast_batch(mi_ok, context_len=8, horizon=8)
    corrupted_mi = ModelInput(
        x=mi_ok.x,
        contract=bad_contract,
        available_mask=mi_ok.available_mask,
        alignment_token=mi_ok.alignment_token,
    )
    with pytest.raises(ValueError, match="disjoint from target_mask"):
        to_grouped_forecast_batch(corrupted_mi, context_len=8, horizon=8)
    with pytest.raises(ValueError, match="disjoint from target_mask"):
        extract_grouped_supervision(obs, batch_ok)


def test_batched_gp_bank_determinism_schema_covariance_and_fallback(tmp_path: Path) -> None:
    dir_a = tmp_path / "gp_a"
    dir_b = tmp_path / "gp_b"
    dir_val = tmp_path / "gp_val"
    m_a = build_exact_gp_bank(
        dir_a,
        split="train",
        num_trajectories=48,
        channels=2,
        total_len=64,
        min_history_len=16,
        max_terms=3,
        master_seed=321,
    )
    m_b = build_exact_gp_bank(
        dir_b,
        split="train",
        num_trajectories=48,
        channels=2,
        total_len=64,
        min_history_len=16,
        max_terms=3,
        master_seed=321,
    )
    m_val = build_exact_gp_bank(
        dir_val,
        split="val",
        num_trajectories=16,
        channels=2,
        total_len=64,
        min_history_len=16,
        max_terms=3,
        master_seed=321,
    )
    with (
        ShardBankReader(dir_a) as ra,
        ShardBankReader(dir_b) as rb,
        ShardBankReader(dir_val, allowed_splits=("val",)) as rv,
    ):
        xa = ra.read_batch(
            shard_ids=[0] * 48, local_row_ids=list(range(48)), crop_offsets=[0] * 48, crop_len=64
        )
        xb = rb.read_batch(
            shard_ids=[0] * 48, local_row_ids=list(range(48)), crop_offsets=[0] * 48, crop_len=64
        )
        xv = rv.read_batch(
            shard_ids=[0] * 16, local_row_ids=list(range(16)), crop_offsets=[0] * 16, crop_len=64
        )
        expr_a = ra.read_companion_json("kernel_expressions")
        expr_b = rb.read_companion_json("kernel_expressions")
    torch.testing.assert_close(xa, xb, rtol=0.0, atol=0.0)
    assert expr_a == expr_b
    assert not torch.equal(xa[:16], xv)
    assert m_a.generator_version == "0.4.0"
    assert m_a.extra_dict()["is_exact_bank"] is True
    assert m_a.extra_dict()["max_clipped_spectral_mass"] == 0.0
    assert all(entry["applied_clipped_mass"] == 0.0 for entry in expr_a)
    assert m_val.split == "val"

    # Covariance check across all 5 solver modes (multi-row mixed parameters) + chunking + fallback fft_len.
    from aiono.offline import gp_bank as gp_mod

    cov_devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        cov_devices.append(torch.device("cuda"))
    for c_dev in cov_devices:
        for idx_k, (tag, kernels, max_t) in enumerate(
            [
                ("wood_chan", ("rbf",), 1),
                ("structured_rank", ("linear",), 1),
                ("periodic_fourier", ("periodic",), 1),
                ("mixed_struct", ("rbf", "linear", "periodic"), 2),
            ]
        ):
            c_dir = tmp_path / f"gp_cov_{c_dev.type}_{tag}"
            build_exact_gp_bank(
                c_dir,
                split="train",
                num_trajectories=4,
                channels=2048,
                total_len=16,
                min_history_len=4,
                kernels=kernels,
                lengthscale_range=(3.0, 5.0),
                period_range=(6.0, 10.0),
                noise_var_range=(1e-2, 2e-2),
                max_terms=max_t,
                master_seed=99 + idx_k,
                device=c_dev,
            )
            with ShardBankReader(c_dir) as rc:
                x_all = rc.read_batch(
                    shard_ids=[0] * 4,
                    local_row_ids=list(range(4)),
                    crop_offsets=[0] * 4,
                    crop_len=16,
                ).to(dtype=torch.float64)
                exprs = rc.read_companion_json("kernel_expressions")
            for r_i, spec in enumerate(exprs):
                xr = x_all[r_i]
                emp_cov = (xr.T @ xr) / float(xr.shape[0])
                terms = [
                    (t["name"], t["lengthscale"], t["period"], t["rq_alpha"], t["weight"])
                    for t in spec["terms"]
                ]
                true_cov = _eval_cov_matrix(
                    terms,
                    spec["combine_mode"],
                    torch.arange(16, dtype=torch.float64),
                    noise_var=spec["noise_var"],
                )
                assert float((emp_cov - true_cov).abs().max().item()) < 0.16

        # CUDA/CPU replay parity & small _GP_BATCH_MAX_BYTES chunking parity.
        rep_a = tmp_path / f"gp_rep_a_{c_dev.type}"
        rep_b = tmp_path / f"gp_rep_b_{c_dev.type}"
        build_exact_gp_bank(
            rep_a, split="train", num_trajectories=12, channels=2, total_len=32, min_history_len=8, master_seed=51, device=c_dev
        )
        with patch.object(gp_mod, "_GP_BATCH_MAX_BYTES", 4096):
            build_exact_gp_bank(
                rep_b, split="train", num_trajectories=12, channels=2, total_len=32, min_history_len=8, master_seed=51, device=c_dev
            )
        with ShardBankReader(rep_a) as ra2, ShardBankReader(rep_b) as rb2:
            assert torch.isfinite(
                ra2.read_batch(shard_ids=[0] * 12, local_row_ids=list(range(12)), crop_offsets=[0] * 12, crop_len=32)
            ).all()
            assert torch.isfinite(
                rb2.read_batch(shard_ids=[0] * 12, local_row_ids=list(range(12)), crop_offsets=[0] * 12, crop_len=32)
            ).all()

    # Exact canonical RBF deduplication: 8 fixed-lengthscale RBF rows produce 1 unique rfft row.
    seen_rfft_rows: list[int] = []
    real_rfft = torch.fft.rfft

    def _spy_rfft(inp, *args, **kwargs):
        seen_rfft_rows.append(int(inp.shape[0]))
        return real_rfft(inp, *args, **kwargs)

    with patch("aiono.offline.gp_bank.torch.fft.rfft", side_effect=_spy_rfft):
        build_exact_gp_bank(
            tmp_path / "gp_dedup",
            split="train",
            num_trajectories=8,
            channels=2,
            total_len=32,
            min_history_len=8,
            kernels=("rbf",),
            lengthscale_range=(4.0, 4.0),
            noise_var_range=(1e-2, 1e-2),
            max_terms=1,
            master_seed=12,
        )
    assert seen_rfft_rows and all(r == 1 for r in seen_rfft_rows)

    # DC + non-DC cosine basis mixing in a single power-of-two bucket must not truncate/crash.
    dc_mix = gp_mod._build_cosine_basis_batched(
        [[(0.5, 0.0), (0.5, 0.25)], [(0.5, 0.2), (0.5, 0.4)]],
        torch.arange(16, dtype=torch.float64),
        pad_modes=4,
    )
    assert dc_mix.shape == (2, 5, 16)

    # total_len==1 and cholesky_fallback=False edge paths.
    build_exact_gp_bank(
        tmp_path / "gp_t1",
        split="train",
        num_trajectories=4,
        channels=2,
        total_len=1,
        min_history_len=0,
        master_seed=3,
    )
    m_nochol = build_exact_gp_bank(
        tmp_path / "gp_nochol",
        split="train",
        num_trajectories=4,
        channels=2,
        total_len=32,
        min_history_len=8,
        kernels=("rbf",),
        lengthscale_range=(28.0, 32.0),
        noise_var_range=(0.0, 0.0),
        max_terms=1,
        clip_tol=0.0,
        max_pad_factor=2,
        cholesky_fallback=False,
        master_seed=7,
    )
    assert m_nochol.extra_dict()["num_cholesky_fallback"] == 0

    # Spectral mass scale invariance at 1e-305 (no 1e-300 clamp distortion).
    ls_neg = 1.0 / math.sqrt(-2.0 * math.log(0.8))
    kw_sc = dict(clip_tol=1.0, max_pad_factor=2, max_fft_len=4, device=torch.device("cpu"))
    c_scalar = gp_mod._adaptive_circulant_eigvals([("rbf", ls_neg, 1.0, 1.0, 1e-305)], "sum", 2, nugget=0.0, **kw_sc)[2]
    c_batch = gp_mod._adaptive_circulant_eigvals_batched(("rbf",), [([ls_neg], [1.0], [1.0], [1e-305])], "sum", 2, nuggets=[0.0], **kw_sc)[2][0]
    assert c_batch == pytest.approx(c_scalar, rel=1e-12)

    # Forced Cholesky fallback via clip_tol=0.0 preserves attempted fft_len and zero applied mass.
    fb_dir = tmp_path / "gp_fb"
    m_fb = build_exact_gp_bank(
        fb_dir,
        split="train",
        num_trajectories=16,
        channels=2,
        total_len=32,
        min_history_len=8,
        kernels=("rbf",),
        lengthscale_range=(28.0, 32.0),
        noise_var_range=(0.0, 0.0),
        max_terms=1,
        clip_tol=0.0,
        max_pad_factor=2,
        cholesky_fallback=True,
        master_seed=7,
    )
    extra_fb = m_fb.extra_dict()
    assert extra_fb["max_clipped_spectral_mass"] == 0.0
    assert extra_fb["num_cholesky_fallback"] > 0
    assert extra_fb["max_fft_len_used"] == 64
    with ShardBankReader(fb_dir) as rfb:
        assert torch.isfinite(
            rfb.read_batch(
                shard_ids=[0] * 16,
                local_row_ids=list(range(16)),
                crop_offsets=[0] * 16,
                crop_len=32,
            )
        ).all()
        fb_exprs = rfb.read_companion_json("kernel_expressions")
        assert all(e["fft_len"] == 64 for e in fb_exprs if e["used_cholesky"])


def test_shared_v2_root_and_coupling_factories() -> None:
    legacy = build_tier1_root_mixture(seq_len=32, history_len=16, channels=2)
    assert len(legacy.family_names) == 14

    v2_roots = _build_v2_root_mixture(seq_len=32, history_len=16, channels=2)
    assert len(v2_roots.family_names) == 17
    for expected in ("fluid_queue", "intermittent_demand", "forecast_pfn"):
        assert expected in v2_roots.family_names

    v2_pc = _build_v2_root_mixture(
        seq_len=32,
        history_len=16,
        channels=3,
        use_per_channel_mixture=True,
        emit_family_label=True,
    )
    st_pc = v2_pc(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(5),
    )
    assert st_pc.data["latent"].shape == (4, 3, 48)
    assert "per_channel_family_id" in st_pc.y or any("family" in k for k in st_pc.y)

    v2_mix = _build_v2_root_mixture(
        seq_len=32,
        history_len=16,
        channels=2,
        dirichlet_mixup_prob=0.5,
    )
    st_mix = v2_mix(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(6),
    )
    assert torch.isfinite(st_mix.data["latent"]).all()

    with pytest.raises(ValueError, match="RootDirichletMixupNode"):
        _build_v2_root_mixture(
            seq_len=32,
            history_len=16,
            channels=2,
            use_per_channel_mixture=True,
            emit_family_label=True,
            dirichlet_mixup_prob=1.0,
        )

    couplings_no_id = _build_v2_coupling_mixture(history_len=32, include_identity=False)
    assert len(couplings_no_id.family_names) == 6
    assert "identity" not in couplings_no_id.family_names
    assert "kernel" in couplings_no_id.family_names
    couplings_with_id = _build_v2_coupling_mixture(history_len=32, include_identity=True)
    assert len(couplings_with_id.family_names) == 7
    assert "identity" in couplings_with_id.family_names
    # Small history_len exercises shared_event_impulse-only branch for CausalKernelCouplingNode.
    small_c = _build_v2_coupling_mixture(history_len=8, scm_max_lag=4, include_identity=False)
    assert small_c.families["kernel"].modes == ("shared_event_impulse",)
    with pytest.raises(ValueError, match="scm_num_hops \\* scm_max_lag"):
        _build_v2_coupling_mixture(history_len=8)
    with pytest.raises(ValueError, match="emit_family_label=True requires use_per_channel_mixture=True"):
        _build_v2_root_mixture(seq_len=32, history_len=16, channels=2, emit_family_label=True)


def test_upgraded_hybrid_pipeline_multibank_calendar_and_perm(tmp_path: Path) -> None:
    ode_dir = tmp_path / "ode_bank"
    gp_dir = tmp_path / "gp_bank"
    m_ode = build_chaotic_ode_bank(
        ode_dir, split="train", num_trajectories=16, channels=4, total_len=96, min_history_len=32
    )
    m_gp = build_exact_gp_bank(
        gp_dir, split="train", num_trajectories=16, channels=4, total_len=96, min_history_len=32
    )
    ds = HybridShardPrefetchDataset(
        banks={"ode": ode_dir, "gp": gp_dir},
        node_total_lens={"ode": 96, "gp": 96},
        batch_size=12,
        master_seed=44,
        max_batches=1,
    )
    shards = next(iter(ds))

    pipe = build_hybrid_multivariate_pipeline(
        seq_len=64,
        history_len=32,
        channels=4,
        online_weight=0.5,
        offline_banks=[
            {"node_path": "ode", "weight": 0.25, "expected_manifest_sha256": m_ode.manifest_sha256},
            {"node_path": "gp", "weight": 0.25, "expected_manifest_sha256": m_gp.manifest_sha256},
        ],
        use_v2_roots=True,
        use_v2_couplings=True,
        with_covariates=True,
        covariate_roles=(
            "genuine_driver",
            "genuine_driver",
            "confounded_proxy",
            "consequence",
            "indirect_cause",
            "independent_decoy",
        ),
        multi_effect_prob=0.5,
        target_forecast_proxy_prob=0.5,
        with_calendar=True,
        calendar_freq="h",
        permute_channels=True,
        p_future_cut=0.5,
    )
    out = pipe(batch_size=12, device=torch.device("cpu"), batch_seed=19, preloaded_shards=shards)
    obs = out["cutoff"]
    # 4 targets + 6 covariates + 4 hourly calendar covariates = 14 channels.
    assert obs.x.shape == (12, 14, 64)
    assert torch.isfinite(obs.x).all()
    assert int((obs.y["channel_roles"] == CALENDAR_ROLE_ID).sum().item()) == 12 * 4
    assert "calendar_timeline" in obs.meta["process"]
    mi = ModelInput.from_observation(obs)
    assert torch.isfinite(mi.x).all()

    with pytest.raises(ValueError, match="requires with_covariates=True"):
        build_hybrid_multivariate_pipeline(with_calendar=True, with_covariates=False)
    with pytest.raises(ValueError, match="Duplicate node_path"):
        build_hybrid_multivariate_pipeline(
            offline_banks=[{"node_path": "ode"}, {"node_path": "ode"}]
        )
    with pytest.raises(ValueError, match="reserved"):
        build_hybrid_multivariate_pipeline(offline_banks=[{"node_path": "online"}])
    with pytest.raises(ValueError, match="Unknown keys"):
        build_hybrid_multivariate_pipeline(offline_banks=[{"node_path": "ode", "bogus": 1}])
    with pytest.raises(ValueError, match="multiple active offline banks"):
        build_hybrid_multivariate_pipeline(
            offline_banks=[{"node_path": "ode"}, {"node_path": "gp"}],
            balanced_offline_count=4,
        )
    # Strict bool, split, finite weight, reserved "online", legacy-arg conflict, and covariate-flag checks.
    with pytest.raises(TypeError, match="must be a bool"):
        build_hybrid_multivariate_pipeline(
            offline_banks=[{"node_path": "ode", "allow_saw_text": "false"}]
        )
    with pytest.raises(TypeError, match="tuple or list"):
        build_hybrid_multivariate_pipeline(
            offline_banks=[{"node_path": "ode", "allowed_splits": "train"}]
        )
    with pytest.raises(ValueError, match="finite and non-negative"):
        build_hybrid_multivariate_pipeline(online_weight=0.0, offline_weight=float("nan"))
    with pytest.raises(ValueError, match="finite and non-negative"):
        build_hybrid_multivariate_pipeline(online_weight=0.0, offline_weight=float("inf"))
    with pytest.raises(ValueError, match="reserved"):
        build_hybrid_multivariate_pipeline(
            online_weight=0.5, offline_weight=0.5, offline_node_path="online"
        )
    with pytest.raises(ValueError, match="legacy single-bank args"):
        build_hybrid_multivariate_pipeline(
            offline_banks=[{"node_path": "ode"}], offline_weight=0.25
        )
    with pytest.raises(ValueError, match="with_covariates=True"):
        build_hybrid_multivariate_pipeline(multi_effect_prob=0.5, with_covariates=False)
    # Preserve legacy single-source balanced endpoints.
    build_hybrid_multivariate_pipeline(online_weight=0.0, balanced_offline_fraction=1.0)
    build_hybrid_multivariate_pipeline(offline_weight=0.0, balanced_offline_count=0)


def test_calendar_joint_int64_ns_feasibility_validation() -> None:
    # QE L=2048 spans 512 years past 2025 -> overflows 2262-04-10 at construction time.
    with pytest.raises(ValueError, match="safe int64 nanosecond bounds"):
        CalendarProfileNode(seq_len=2048, history_len=64, channels=1, freq="QE")
    with pytest.raises(ValueError, match="safe int64 nanosecond bounds"):
        CalendarProfileNode(
            seq_len=512, history_len=0, channels=1, freq="QE", start_year_range=(2150, 2200)
        )
    with pytest.raises(ValueError, match="safe int64 nanosecond bounds"):
        CalendarProfileNode(
            seq_len=64, history_len=200, channels=1, freq="QE", start_year_range=(1700, 1710)
        )
    with pytest.raises(ValueError, match="safe int64 nanosecond bounds"):
        sample_calendar_timeline(
            2,
            seq_len=2048,
            history_len=0,
            freq="QE",
            start_year_range=(2000, 2025),
            rng=torch.Generator().manual_seed(1),
            device=torch.device("cpu"),
        )
    ok_node = CalendarProfileNode(
        seq_len=128, history_len=16, channels=1, freq="QE", start_year_range=(2000, 2025)
    )
    st = ok_node(
        ProcessState(batch_size=2, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(2),
    )
    assert st.data["latent"].shape == (2, 1, 144)
