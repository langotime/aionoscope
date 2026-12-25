from __future__ import annotations

import pytest
import torch

from aiono import (
    BINARY_DRIVER_FAMILIES,
    CONTINUOUS_DRIVER_FAMILIES,
    ChannelContract,
    CovariateDriversNode,
    CovariateEffectsNode,
    CovariateForecastNode,
    FutureCutoffView,
    HistoryCropNode,
    LinkedDriversNode,
    ModelInput,
    Observation,
    ProcessGraph,
    ProcessOp,
    ProcessState,
    SUPPORTED_COVARIATE_ROLES,
    SUPPORTED_DRIVER_FAMILIES,
    SUPPORTED_EFFECT_MODES,
    build_tier1_covariate_pipeline,
    shuffle_covariates_matched,
)
from tests.test_causality_harness import assert_causal_operator


def test_all_nine_driver_families_and_explicit_is_binary() -> None:
    from aiono import DEFAULT_DRIVER_FAMILIES

    seq_len = 96
    history_len = 32
    node = CovariateDriversNode(
        seq_len=seq_len,
        history_len=history_len,
        num_covariates=len(DEFAULT_DRIVER_FAMILIES),
        channel_families=DEFAULT_DRIVER_FAMILIES,
        origin_frac_range=(0.5, 0.5),
    )
    state = ProcessState(batch_size=16, device=torch.device("cpu"), data={}, y={}, meta={})
    out = node(state, rng=torch.Generator().manual_seed(11))
    drivers = out.data["covariates"]
    contract = out.data["covariate_contract"]
    assert drivers.shape == (16, len(DEFAULT_DRIVER_FAMILIES), history_len + seq_len)
    assert torch.isfinite(drivers).all()
    assert contract.origin.shape == (16,)
    assert torch.all(contract.origin == history_len + seq_len // 2)

    for idx, fam in enumerate(DEFAULT_DRIVER_FAMILIES):
        if fam in BINARY_DRIVER_FAMILIES:
            assert bool(contract.is_binary[:, idx].all().item()), f"{fam} must be declared binary."
            vals = drivers[:, idx, :]
            assert torch.all((vals == 0.0) | (vals == 1.0)), f"{fam} values must stay in {{0, 1}}."
        else:
            assert fam in CONTINUOUS_DRIVER_FAMILIES
            assert not bool(contract.is_binary[:, idx].any().item()), f"{fam} must be continuous."


def test_calendar_recoverability_and_uncoupled_logging() -> None:
    # Reject period > L // 2 and period < 2.
    with pytest.raises(ValueError, match="recoverability"):
        CovariateDriversNode(
            seq_len=64,
            history_len=16,
            num_covariates=1,
            families=("calendar",),
            calendar_periods=(33,),
        )
    with pytest.raises(ValueError, match="recoverability"):
        CovariateDriversNode(
            seq_len=64,
            history_len=16,
            num_covariates=1,
            families=("calendar",),
            calendar_periods=(1,),
        )
    with pytest.raises(ValueError, match="seq_len >= 4"):
        CovariateDriversNode(
            seq_len=2,
            history_len=1,
            num_covariates=1,
            families=("calendar",),
        )

    # Auto periods strictly satisfy 2 <= P <= L // 2.
    node = CovariateDriversNode(
        seq_len=64,
        history_len=16,
        num_covariates=2,
        channel_families=("calendar", "calendar"),
        families=("calendar",),
    )
    assert node.calendar_periods is not None
    assert all(2 <= p <= 32 for p in node.calendar_periods)

    # Uncoupled calendar channel inside LinkedDriversNode is explicitly logged as independent_decoy.
    st = ProcessState(
        batch_size=8,
        device=torch.device("cpu"),
        data={"latent": torch.randn(8, 1, 80)},
        y={},
        meta={},
    )
    LinkedDriversNode(
        seq_len=64,
        history_len=16,
        roles=("genuine_driver", "independent_decoy"),
        families=("calendar", "step"),
        channel_families=("step", "calendar"),
    )(st, rng=torch.Generator().manual_seed(5))
    assert 1 in st.meta["covariate_roles"]["uncoupled_calendar_channels"]


def test_linked_drivers_roles_consequence_hard_ban_and_matched_rare_frequency() -> None:
    # Hard ban: overriding known_future=True on consequence raises ValueError.
    with pytest.raises(ValueError, match="Consequence"):
        LinkedDriversNode(
            seq_len=64,
            history_len=32,
            roles=("genuine_driver", "consequence"),
            known_future_override=(True, True),
        )

    # Requiring genuine_driver when indirect_cause is requested.
    with pytest.raises(ValueError, match="genuine_driver"):
        LinkedDriversNode(seq_len=64, history_len=32, roles=("indirect_cause",))

    # All 5 roles generated cleanly; consequence ALWAYS has known_future_mask=False.
    st = ProcessState(
        batch_size=64,
        device=torch.device("cpu"),
        data={"latent": torch.randn(64, 2, 96)},
        y={},
        meta={},
    )
    LinkedDriversNode(
        seq_len=64,
        history_len=32,
        roles=SUPPORTED_COVARIATE_ROLES,
        known_future_prob=1.0,
    )(st, rng=torch.Generator().manual_seed(21))
    cov_contract = st.data["covariate_contract"]
    conseq_idx = SUPPORTED_COVARIATE_ROLES.index("consequence")
    assert not bool(cov_contract.known_future_mask[:, conseq_idx].any().item())
    assert list(st.meta["covariate_roles"]["role_names"]) == list(SUPPORTED_COVARIATE_ROLES)

    # Matched rare_precedent frequency across genuine_driver vs independent_decoy.
    batch_size = 512
    st_rare = ProcessState(
        batch_size=batch_size,
        device=torch.device("cpu"),
        data={"latent": torch.randn(batch_size, 1, 96)},
        y={},
        meta={},
    )
    LinkedDriversNode(
        seq_len=64,
        history_len=32,
        roles=("genuine_driver", "independent_decoy"),
        families=("rare_precedent",),
        channel_families=("rare_precedent", "rare_precedent"),
        rare_count_range=(1, 2),
        rare_width_range=(2, 3),
        rare_post_prob=0.45,
        origin_frac_range=(0.5, 0.5),
    )(st_rare, rng=torch.Generator().manual_seed(1234))
    drv = st_rare.data["covariates"]
    origin = 32 + 32
    gen_pre = float(drv[:, 0, :origin].mean().item())
    dec_pre = float(drv[:, 1, :origin].mean().item())
    gen_post = float((drv[:, 0, origin:].sum(dim=-1) > 0).float().mean().item())
    dec_post = float((drv[:, 1, origin:].sum(dim=-1) > 0).float().mean().item())
    assert abs(gen_pre - dec_pre) < 0.015
    assert abs(gen_post - dec_post) < 0.08
    # Matched availability flags too.
    cov_c = st_rare.data["covariate_contract"]
    torch.testing.assert_close(cov_c.is_binary[:, 0], cov_c.is_binary[:, 1])
    torch.testing.assert_close(cov_c.known_future_mask[:, 0], cov_c.known_future_mask[:, 1])


@pytest.mark.parametrize("mode", SUPPORTED_EFFECT_MODES)
def test_all_covariate_effect_modes_and_lead_restriction(mode: str) -> None:
    batch_size, num_tgt, total_len, history_len = 8, 2, 96, 32
    base_tgt = torch.randn((batch_size, num_tgt, total_len), generator=torch.Generator().manual_seed(1))
    cov_x = torch.randn((batch_size, 2, total_len), generator=torch.Generator().manual_seed(2))
    origin = torch.full((batch_size,), 64, dtype=torch.int64)
    tgt_c = ChannelContract.default_univariate(batch_size, num_tgt, total_len, "cpu").replace(
        origin=origin, future_cutoff=origin[:, None].expand(batch_size, num_tgt)
    )
    cov_c = ChannelContract(
        channel_mask=torch.ones((batch_size, 2), dtype=torch.bool),
        target_mask=torch.zeros((batch_size, 2), dtype=torch.bool),
        known_future_mask=torch.tensor([[False, True]]).expand(batch_size, 2).contiguous(),
        is_binary=torch.zeros((batch_size, 2), dtype=torch.bool),
        obs_mask=torch.ones((batch_size, 2, total_len), dtype=torch.bool),
        origin=origin,
        future_cutoff=torch.tensor([[64, total_len]]).expand(batch_size, 2).contiguous(),
    )
    st = ProcessState(
        batch_size=batch_size,
        device=torch.device("cpu"),
        data={
            "latent": base_tgt,
            "channel_contract": tgt_c,
            "covariates": cov_x,
            "covariate_contract": cov_c,
        },
        y={},
        meta={},
    )
    node = CovariateEffectsNode(
        history_len=history_len,
        modes=(mode,),
        enable_lead=True,
        lead_prob=1.0,
        max_lead=5,
        edge_prob=1.0,
    )
    out = node(st, rng=torch.Generator().manual_seed(33))
    combined = out.data["latent"]
    assert combined.shape == (batch_size, 4, total_len)
    assert torch.isfinite(combined).all()
    use_lead = out.meta["covariate_effects"]["use_lead"]  # [B, C_tgt, C_cov]
    # Channel 0 is past_only -> MUST NEVER have use_lead=True.
    assert not bool(use_lead[:, :, 0].any().item())
    # Channel 1 is known_future -> use_lead=True with lead_prob=1.0.
    assert bool(use_lead[:, :, 1].all().item())


def test_covariate_forecast_node_preserves_targets_history_binary_and_exact() -> None:
    batch_size, seq_len, history_len = 8, 64, 32
    roles = ("genuine_driver", "genuine_driver", "genuine_driver", "genuine_driver")
    fams = ("gauss", "promo", "schedule", "price")
    pipe_zero = ProcessGraph(
        name="ForecastZero",
        outputs={"latent", "channel_contract"},
        graph=[
            _StaticTargets(num_targets=1, total_len=history_len + seq_len),
            LinkedDriversNode(
                seq_len=seq_len,
                history_len=history_len,
                roles=roles,
                families=fams,
                channel_families=fams,
                known_future_override=(True, True, True, True),
                origin_frac_range=(0.5, 0.5),
            ),
            CovariateEffectsNode(history_len=history_len, enable_lead=False),
            HistoryCropNode(history_len=history_len),
            CovariateForecastNode(
                sigma_base_range=(0.0, 0.0),
                gain_range=(1.0, 1.0),
                offset_range=(0.0, 0.0),
            ),
        ],
    )
    pipe_noisy = ProcessGraph(
        name="ForecastNoisy",
        outputs={"latent", "channel_contract"},
        graph=[
            _StaticTargets(num_targets=1, total_len=history_len + seq_len),
            LinkedDriversNode(
                seq_len=seq_len,
                history_len=history_len,
                roles=roles,
                families=fams,
                channel_families=fams,
                known_future_override=(True, True, True, True),
                origin_frac_range=(0.5, 0.5),
            ),
            CovariateEffectsNode(history_len=history_len, enable_lead=False),
            HistoryCropNode(history_len=history_len),
            CovariateForecastNode(
                sigma_base_range=(0.4, 0.4),
                gain_range=(1.2, 1.2),
                offset_range=(0.3, 0.3),
            ),
        ],
    )
    ls0 = pipe_zero(batch_size, torch.device("cpu"), rng=torch.Generator().manual_seed(77))
    ls1 = pipe_noisy(batch_size, torch.device("cpu"), rng=torch.Generator().manual_seed(77))
    assert ls0.latent is not None and ls1.latent is not None
    # Target (ch 0) reacted to TRUE latent covariate -> bit-identical under forecast error.
    torch.testing.assert_close(ls1.latent[:, 0, :], ls0.latent[:, 0, :], rtol=0.0, atol=0.0)
    # Pre-origin history (t < 32) untouched across ALL channels.
    torch.testing.assert_close(ls1.latent[:, :, :32], ls0.latent[:, :, :32], rtol=0.0, atol=0.0)
    # Binary promo (ch 2), schedule (ch 3), and exact price (ch 4) remain bit-identical.
    torch.testing.assert_close(ls1.latent[:, [2, 3, 4], :], ls0.latent[:, [2, 3, 4], :], rtol=0.0, atol=0.0)
    # Continuous known_future gauss (ch 1) diverges post-origin.
    assert float((ls1.latent[:, 1, 32:] - ls0.latent[:, 1, 32:]).abs().max().item()) > 0.2
    assert "covariate_forecast" in ls1.meta


class _StaticTargets(ProcessOp):
    def __init__(self, *, num_targets: int, total_len: int) -> None:
        super().__init__()
        self.num_targets = num_targets
        self.total_len = total_len

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        x = torch.randn((state.batch_size, self.num_targets, self.total_len), generator=rng, device=state.device)
        state.data["latent"] = x
        state.data["channel_contract"] = ChannelContract.default_univariate(
            state.batch_size, self.num_targets, self.total_len, state.device
        )
        return state


def test_future_cutoff_view_and_model_input_masking() -> None:
    batch_size, seq_len = 8, 64
    origin = torch.full((batch_size,), 32, dtype=torch.int64)
    contract = ChannelContract(
        channel_mask=torch.ones((batch_size, 3), dtype=torch.bool),
        target_mask=torch.tensor([[True, False, False]]).expand(batch_size, 3).contiguous(),
        known_future_mask=torch.tensor([[False, False, True]]).expand(batch_size, 3).contiguous(),
        is_binary=torch.zeros((batch_size, 3), dtype=torch.bool),
        obs_mask=torch.ones((batch_size, 3, seq_len), dtype=torch.bool),
        origin=origin,
        future_cutoff=torch.tensor([[32, 32, seq_len]]).expand(batch_size, 3).contiguous(),
    )
    x = torch.randn((batch_size, 3, seq_len), generator=torch.Generator().manual_seed(9)) + 5.0
    obs = Observation(x=x, y={}, meta={"process": {"process": "D"}}, contract=contract)

    # p_future_cut=0.0 is a no-op on cutoffs and obs_mask.
    out0 = FutureCutoffView(p_future_cut=0.0)(obs, rng=torch.Generator().manual_seed(1))
    assert out0.contract is not None
    torch.testing.assert_close(out0.contract.future_cutoff, contract.future_cutoff)
    torch.testing.assert_close(out0.contract.obs_mask, contract.obs_mask)

    # p_future_cut=1.0 strictly truncates known_future channel 2 into [32, 64).
    out1 = FutureCutoffView(p_future_cut=1.0)(obs, rng=torch.Generator().manual_seed(2))
    assert out1.contract is not None
    c2 = out1.contract.future_cutoff[:, 2]
    assert torch.all((c2 >= 32) & (c2 < seq_len))
    # Targets/past-only unaffected.
    torch.testing.assert_close(out1.contract.future_cutoff[:, :2], contract.future_cutoff[:, :2])
    # Ground-truth Observation.x preserved verbatim.
    torch.testing.assert_close(out1.x, x, rtol=0.0, atol=0.0)
    # obs_mask cleared and ModelInput zero-filled strictly for t >= cutoff.
    mi = ModelInput.from_observation(out1)
    for b in range(batch_size):
        cut = int(c2[b].item())
        assert not bool(out1.contract.obs_mask[b, 2, cut:].any().item())
        assert bool(out1.contract.obs_mask[b, 2, :cut].all().item())
        assert torch.all(mi.x[b, 2, cut:] == 0.0)
        assert not torch.all(mi.x[b, 2, :cut] == 0.0)

    # Missing contract fails fast.
    with pytest.raises(ValueError, match="ChannelContract"):
        FutureCutoffView(p_future_cut=0.5)(Observation(x=x, y={}, meta={"process": {}}))


def test_shuffle_covariates_matched_both_modes_and_fail_fast() -> None:
    pipe = build_tier1_covariate_pipeline(
        seq_len=32,
        history_len=32,
        num_targets=2,
        num_covariates=5,
        origin_frac_range=(0.5, 0.5),
    )
    obs = pipe(batch_size=16, device=torch.device("cpu"), batch_seed=55)["clean"]
    assert obs.contract is not None

    # 1. per_channel_independent destroys alignment while preserving marginals.
    s_ind = shuffle_covariates_matched(
        obs, rng=torch.Generator().manual_seed(11), mode="per_channel_independent"
    )
    assert s_ind.contract is not None
    for ch in range(obs.x.shape[1]):
        orig_sorted, _ = torch.sort(obs.x[:, ch, :], dim=0)
        shuf_sorted, _ = torch.sort(s_ind.x[:, ch, :], dim=0)
        torch.testing.assert_close(orig_sorted, shuf_sorted, rtol=0.0, atol=0.0)
    assert s_ind.meta["control"]["mode"] == "per_channel_independent"

    # 2. covariates_only_stratified keeps targets & origin bit-identical, shuffles covariates.
    s_cov = shuffle_covariates_matched(
        obs, rng=torch.Generator().manual_seed(12), mode="covariates_only_stratified"
    )
    assert s_cov.contract is not None
    torch.testing.assert_close(s_cov.x[:, :2, :], obs.x[:, :2, :], rtol=0.0, atol=0.0)
    torch.testing.assert_close(s_cov.contract.origin, obs.contract.origin)
    assert float((s_cov.x[:, 2:, :] - obs.x[:, 2:, :]).abs().max().item()) > 0.0

    # Fail fast: no covariates.
    target_only = Observation(
        x=torch.randn(8, 2, 16),
        y={},
        meta={"process": {}},
        contract=ChannelContract.default_univariate(8, 2, 16, "cpu"),
    )
    with pytest.raises(ValueError, match="covariate"):
        shuffle_covariates_matched(
            target_only, rng=torch.Generator().manual_seed(1), mode="covariates_only_stratified"
        )

    # Fail fast: all singleton strata (unique origins).
    unique_origins = obs.contract.replace(origin=torch.arange(16, dtype=torch.int64))
    obs_single = obs.with_updates(contract=unique_origins)
    with pytest.raises(ValueError, match="strata"):
        shuffle_covariates_matched(
            obs_single, rng=torch.Generator().manual_seed(1), mode="covariates_only_stratified"
        )


def test_causality_suffix_perturbations_phase2_operators() -> None:
    batch_size, num_tgt, num_cov, total_len, history_len = 4, 2, 2, 96, 32
    origin = torch.full((batch_size,), 64, dtype=torch.int64)
    tgt_c = ChannelContract.default_univariate(batch_size, num_tgt, total_len, "cpu").replace(
        origin=origin, future_cutoff=origin[:, None].expand(batch_size, num_tgt)
    )
    # One past_only covariate and one known_future covariate capped at future_cutoff=origin.
    cov_c = ChannelContract(
        channel_mask=torch.ones((batch_size, num_cov), dtype=torch.bool),
        target_mask=torch.zeros((batch_size, num_cov), dtype=torch.bool),
        known_future_mask=torch.tensor([[False, True]]).expand(batch_size, num_cov).contiguous(),
        is_binary=torch.zeros((batch_size, num_cov), dtype=torch.bool),
        obs_mask=torch.ones((batch_size, num_cov, total_len), dtype=torch.bool),
        origin=origin,
        future_cutoff=origin[:, None].expand(batch_size, num_cov).contiguous(),
    )
    combined_sig = torch.randn((batch_size, num_tgt + num_cov, total_len), generator=torch.Generator().manual_seed(0))

    # 1. CovariateEffectsNode causality at origin=64 (even with enable_lead=True!).
    eff = CovariateEffectsNode(history_len=history_len, enable_lead=True, lead_prob=1.0, max_lead=6)
    assert_causal_operator(
        lambda sig, rng: eff(
            ProcessState(
                batch_size=batch_size,
                device=torch.device("cpu"),
                data={
                    "latent": sig[:, :num_tgt, :],
                    "channel_contract": tgt_c,
                    "covariates": sig[:, num_tgt:, :],
                    "covariate_contract": cov_c,
                },
                y={},
                meta={},
            ),
            rng=rng,
        ).data["latent"],
        combined_sig,
        origins=64,
        seed=17,
    )

    # 2. CovariateForecastNode causality across multiple origins.
    combined_c = ChannelContract.default_univariate(batch_size, num_tgt + num_cov, total_len, "cpu").replace(
        target_mask=torch.tensor([[True, True, False, False]]).expand(batch_size, 4).contiguous(),
        known_future_mask=torch.tensor([[False, False, True, True]]).expand(batch_size, 4).contiguous(),
        origin=origin,
    )
    fcast = CovariateForecastNode(keep_exact_families=())
    assert_causal_operator(
        lambda sig, rng: fcast(
            ProcessState(
                batch_size=batch_size,
                device=torch.device("cpu"),
                data={"latent": sig, "channel_contract": combined_c},
                y={},
                meta={},
            ),
            rng=rng,
        ).data["latent"],
        combined_sig,
        origins=[32, 64, 80],
        seed=19,
    )

    # 3. FutureCutoffView causality (never modifies x or pre-origin mask).
    fcut = FutureCutoffView(p_future_cut=1.0)
    assert_causal_operator(
        lambda sig, rng: fcut(
            Observation(x=sig, y={}, meta={"process": {}}, contract=combined_c),
            rng=rng,
        ).x,
        combined_sig,
        origins=[32, 64, 80],
        seed=23,
    )


def test_tier1_covariate_pipeline_replay_and_cutoff() -> None:
    pipe = build_tier1_covariate_pipeline(
        seq_len=64, history_len=32, num_targets=2, num_covariates=5, p_future_cut=0.8
    )
    b1 = pipe(batch_size=12, device=torch.device("cpu"), batch_seed=777)
    b2 = pipe(batch_size=12, device=torch.device("cpu"), batch_seed=777)
    assert "clean" in b1 and "cutoff" in b1
    torch.testing.assert_close(b1["clean"].x, b2["clean"].x, rtol=0.0, atol=0.0)
    assert b1["cutoff"].contract is not None and b2["cutoff"].contract is not None
    torch.testing.assert_close(
        b1["cutoff"].contract.future_cutoff,
        b2["cutoff"].contract.future_cutoff,
    )
    mi = ModelInput.from_observation(b1["cutoff"])
    assert torch.isfinite(mi.x).all()


def test_review_regressions_flat_prefix_indirect_causality_decoy_matching_and_derangement() -> None:
    # 1. Flat-prefix continuous drivers (step/setpoint/price/gauss) stay bounded (no 1e-4 blowup).
    for fam in ("step", "setpoint", "price", "gauss"):
        pipe = ProcessGraph(
            name=f"FlatPrefix_{fam}",
            outputs={"latent", "channel_contract"},
            graph=[
                _StaticTargets(num_targets=1, total_len=64 + 512),
                CovariateDriversNode(
                    seq_len=512,
                    history_len=64,
                    num_covariates=1,
                    families=(fam,),
                    channel_families=(fam,),
                ),
                CovariateEffectsNode(history_len=64, modes=("additive_shift", "rebound")),
                HistoryCropNode(history_len=64),
            ],
        )
        ls = pipe(64, torch.device("cpu"), rng=torch.Generator().manual_seed(11))
        assert ls.latent is not None
        max_abs = float(ls.latent[:, 0, :].abs().max().item())
        assert max_abs < 50.0, f"Expected bounded magnitude for {fam}, got max_abs={max_abs:.2f}."

    # 2. Past-only indirect_cause NEVER leaks future values through intermediate lead!
    def _run_linked(sig: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        # Perturb ONLY indirect_cause (ch 3) at t >= origin=64
        batch_size = sig.shape[0]
        origin = torch.full((batch_size,), 64, dtype=torch.int64)
        tgt = torch.zeros((batch_size, 1, 96))
        tgt_c = ChannelContract.default_univariate(batch_size, 1, 96, "cpu").replace(
            origin=origin, future_cutoff=origin[:, None]
        )
        st = ProcessState(
            batch_size=batch_size,
            device=torch.device("cpu"),
            data={"latent": tgt, "channel_contract": tgt_c},
            y={},
            meta={},
        )
        LinkedDriversNode(
            seq_len=64,
            history_len=32,
            roles=("genuine_driver", "indirect_cause"),
            families=("gauss",),
            channel_families=("gauss", "gauss"),
            known_future_override=(True, False),  # intermediate requests True, parent is False!
            indirect_lag_range=(1, 1),
            origin_frac_range=(0.5, 0.5),
        )(st, rng=rng)
        # Inject suffix-perturbed indirect_cause while verifying availability constraint propagated.
        assert not bool(st.data["covariate_contract"].known_future_mask[:, 0].any().item())
        cov = st.data["covariates"].clone()
        cov[:, 1, :] = sig[:, 0, :]
        st.data["covariates"] = cov
        CovariateEffectsNode(
            history_len=32, modes=("additive_shift",), enable_lead=True, lead_prob=1.0, max_lead=6
        )(st, rng=rng)
        return st.data["latent"][:, 0, :]

    probe = torch.randn((4, 1, 96), generator=torch.Generator().manual_seed(5))
    assert_causal_operator(_run_linked, probe, origins=64, seed=42)

    # 3. Default 5-role genuine_driver and independent_decoy have matched std (no indirect variance leak).
    st_match = ProcessState(
        batch_size=256,
        device=torch.device("cpu"),
        data={"latent": torch.randn(256, 2, 96)},
        y={},
        meta={},
    )
    LinkedDriversNode(
        seq_len=64,
        history_len=32,
        roles=SUPPORTED_COVARIATE_ROLES,
        families=("price", "step", "gauss"),
        channel_families=("price", "step", "step", "gauss", "price"),
    )(st_match, rng=torch.Generator().manual_seed(3))
    drv = st_match.data["covariates"]
    gen_std = float(drv[:, 0, :].std().item())
    dec_std = float(drv[:, 4, :].std().item())
    assert abs(gen_std - dec_std) / max(gen_std, 1e-6) < 0.15

    # 4. rare_precedent places historical events inside visible [H, origin) window (post-crop).
    st_rare_vis = ProcessState(
        batch_size=64,
        device=torch.device("cpu"),
        data={"latent": torch.randn(64, 1, 192)},
        y={},
        meta={},
    )
    LinkedDriversNode(
        seq_len=128,
        history_len=64,
        roles=("genuine_driver", "independent_decoy"),
        families=("rare_precedent",),
        channel_families=("rare_precedent", "rare_precedent"),
        rare_count_range=(1, 1),
        rare_width_range=(2, 2),
        rare_post_prob=0.0,
        origin_frac_range=(0.5, 0.5),
    )(st_rare_vis, rng=torch.Generator().manual_seed(9))
    vis_hist = st_rare_vis.data["covariates"][:, 0, 64:128]
    assert bool((vis_hist.sum(dim=-1) > 0).all().item())

    # 5. Standalone CovariateDriversNode -> CovariateForecastNode preserves exact price/schedule/setpoint!
    st_alone = ProcessGraph(
        name="AloneForecast",
        outputs={"latent"},
        graph=[
            CovariateDriversNode(
                seq_len=64,
                history_len=32,
                num_covariates=3,
                families=("gauss", "price", "setpoint"),
                channel_families=("gauss", "price", "setpoint"),
                known_future_mask=(True, True, True),
                origin_frac_range=(0.5, 0.5),
            ),
            CovariateForecastNode(
                in_key="covariates",
                contract_key="covariate_contract",
                out_key="latent",
                sigma_base_range=(0.5, 0.5),
            ),
        ],
    )
    st_alone_ref = ProcessGraph(
        name="AloneRef",
        outputs={"latent"},
        graph=[
            CovariateDriversNode(
                seq_len=64,
                history_len=32,
                num_covariates=3,
                families=("gauss", "price", "setpoint"),
                channel_families=("gauss", "price", "setpoint"),
                known_future_mask=(True, True, True),
                origin_frac_range=(0.5, 0.5),
            ),
            CovariateForecastNode(
                in_key="covariates",
                contract_key="covariate_contract",
                out_key="latent",
                sigma_base_range=(0.0, 0.0),
                gain_range=(1.0, 1.0),
                offset_range=(0.0, 0.0),
            ),
        ],
    )
    a_noisy = st_alone(8, torch.device("cpu"), rng=torch.Generator().manual_seed(22))
    a_ref = st_alone_ref(8, torch.device("cpu"), rng=torch.Generator().manual_seed(22))
    assert a_noisy.latent is not None and a_ref.latent is not None
    torch.testing.assert_close(a_noisy.latent[:, [1, 2], :], a_ref.latent[:, [1, 2], :], rtol=0.0, atol=0.0)
    assert float((a_noisy.latent[:, 0, 64:] - a_ref.latent[:, 0, 64:]).abs().max().item()) > 0.1

    # 6. covariates_only_stratified uses derangements (100% of eligible rows truly displaced).
    pipe_der = build_tier1_covariate_pipeline(
        seq_len=32, history_len=32, num_targets=1, roles=("genuine_driver", "independent_decoy"),
        driver_families=("gauss",), origin_frac_range=(0.5, 0.5),
    )
    obs_der = pipe_der(batch_size=4, device=torch.device("cpu"), batch_seed=0)["clean"]
    # Force identical contract masks across all 4 rows for one stratum of size 4.
    assert obs_der.contract is not None
    c_same = obs_der.contract.replace(
        known_future_mask=torch.zeros_like(obs_der.contract.known_future_mask),
        is_binary=torch.zeros_like(obs_der.contract.is_binary),
        future_cutoff=obs_der.contract.origin[:, None].expand_as(obs_der.contract.future_cutoff),
    )
    obs_same = obs_der.with_updates(contract=c_same)
    shuf_der = shuffle_covariates_matched(
        obs_same, rng=torch.Generator().manual_seed(0), mode="covariates_only_stratified"
    )
    assert shuf_der.meta["control"]["num_shuffled_rows"] == 4
    assert shuf_der.meta["control"]["shuffled_fraction"] == 1.0
    for b in range(4):
        assert float((shuf_der.x[b, 1:, :] - obs_same.x[b, 1:, :]).abs().max().item()) > 0.0

    # 7. per_channel_independent preserves origin alignment on variable-origin batches.
    obs_var = obs_der.with_updates(
        contract=c_same.replace(
            origin=torch.tensor([10, 10, 22, 22], dtype=torch.int64),
            future_cutoff=torch.tensor([10, 10, 22, 22], dtype=torch.int64)[:, None].expand(4, 3),
        )
    )
    shuf_ind_var = shuffle_covariates_matched(
        obs_var, rng=torch.Generator().manual_seed(3), mode="per_channel_independent"
    )
    assert shuf_ind_var.contract is not None
    assert bool((shuf_ind_var.contract.future_cutoff == shuf_ind_var.contract.origin[:, None]).all().item())

    # 8. Invalid lead positions produce zero jump (neutral value) on constant price=1.0.
    batch_size, total_len = 2, 64
    origin = torch.full((batch_size,), 32, dtype=torch.int64)
    st_lead = ProcessState(
        batch_size=batch_size,
        device=torch.device("cpu"),
        data={
            "latent": torch.zeros((batch_size, 1, total_len)),
            "channel_contract": ChannelContract.default_univariate(batch_size, 1, total_len, "cpu").replace(
                origin=origin, future_cutoff=origin[:, None]
            ),
            "covariates": torch.ones((batch_size, 1, total_len)),
            "covariate_contract": ChannelContract(
                channel_mask=torch.ones((batch_size, 1), dtype=torch.bool),
                target_mask=torch.zeros((batch_size, 1), dtype=torch.bool),
                known_future_mask=torch.ones((batch_size, 1), dtype=torch.bool),
                is_binary=torch.zeros((batch_size, 1), dtype=torch.bool),
                obs_mask=torch.ones((batch_size, 1, total_len), dtype=torch.bool),
                origin=origin,
                future_cutoff=torch.full((batch_size, 1), total_len, dtype=torch.int64),
            ),
        },
        y={},
        meta={},
    )
    CovariateEffectsNode(
        history_len=32, modes=("additive_shift",), enable_lead=True, lead_prob=1.0, max_lead=1
    )(st_lead, rng=torch.Generator().manual_seed(1))
    assert float(st_lead.data["latent"][0, 0, -1].item()) == 0.0


def test_variable_width_forced_target_connectivity_and_hybrid_placement() -> None:
    from aiono import VariableChannelCountNode, build_hybrid_multivariate_pipeline

    device = torch.device("cpu")
    # 1. With only targets [2, 4] active out of 5, ensure_genuine_connected ALWAYS hits active targets.
    batch_size, num_tgt, total_len, history_len = 64, 5, 96, 32
    tgt_mask = torch.zeros((batch_size, num_tgt), dtype=torch.bool)
    tgt_mask[:, [2, 4]] = True
    tgt_c = ChannelContract.default_univariate(batch_size, num_tgt, total_len, device).replace(
        channel_mask=tgt_mask,
        target_mask=tgt_mask.clone(),
        origin=torch.full((batch_size,), 64, dtype=torch.int64),
        future_cutoff=torch.full((batch_size, num_tgt), 64, dtype=torch.int64),
    )
    st = ProcessState(
        batch_size=batch_size,
        device=device,
        data={"latent": torch.randn(batch_size, num_tgt, total_len), "channel_contract": tgt_c},
        y={},
        meta={},
    )
    LinkedDriversNode(
        seq_len=64,
        history_len=history_len,
        roles=("genuine_driver", "consequence"),
        families=("gauss",),
        channel_families=("gauss", "gauss"),
        origin_frac_range=(0.5, 0.5),
    )(st, rng=torch.Generator().manual_seed(11))
    conseq_w = st.data["_covariate_link_state"]["consequence_weights"]  # [B, 1, 5]
    # Active target count is 2 -> inactive targets zeroed and active scale uses sqrt(2), not sqrt(5).
    assert torch.all(conseq_w[:, :, [0, 1, 3]] == 0.0)
    assert float(conseq_w[:, :, [2, 4]].abs().max().item()) <= (1.0 / (2.0 ** 0.5)) + 1e-5
    assert float(conseq_w[:, :, [2, 4]].abs().min().item()) >= (0.5 / (2.0 ** 0.5)) - 1e-5

    CovariateEffectsNode(
        history_len=history_len,
        edge_prob=1e-6,
        ensure_genuine_connected=True,
    )(st, rng=torch.Generator().manual_seed(12))
    edge_mask = st.meta["covariate_effects"]["edge_mask"]  # [B, 5, 1]
    assert bool(edge_mask[:, [2, 4], 0].any(dim=1).all().item())
    assert not bool(edge_mask[:, [0, 1, 3], 0].any().item())

    # 2. Hybrid pipeline places VariableChannelCountNode ONCE after online/offline routing and before coupling.
    hybrid_pipe = build_hybrid_multivariate_pipeline(
        seq_len=64,
        history_len=32,
        channels=4,
        online_weight=1.0,
        offline_weight=0.0,
        active_channels_range=(2, 3),
        with_coupling=True,
    )
    node_types = [type(op) for op in hybrid_pipe.process.graph.ops]
    assert node_types.count(VariableChannelCountNode) == 1
    assert node_types.index(VariableChannelCountNode) == 1
    obs = hybrid_pipe(batch_size=16, device=device, batch_seed=123)["clean"]
    assert obs.contract is not None
    active = obs.contract.channel_mask.sum(dim=1)
    assert bool(((active >= 2) & (active <= 3)).all().item())


def test_variate_permutation_view_roles_shuffle_and_v21_preset() -> None:
    from aiono import (
        COVARIATE_ROLE_TO_ID,
        InterventionSpec,
        VariatePermutationView,
        build_v21_covariate_pipeline,
    )

    device = torch.device("cpu")
    pipe = build_v21_covariate_pipeline(
        seq_len=64,
        history_len=32,
        num_targets=4,
        active_channels_range=(2, 4),
        permute_channels=True,
        p_future_cut=0.8,
        origin_frac_range=(0.5, 0.5),
    )
    fact_batch = pipe(batch_size=64, device=device, batch_seed=2026)
    clean_obs = fact_batch["clean"]
    cut_obs = fact_batch["cutoff"]
    clean_vm = clean_obs.view_meta("VariatePermutationView")
    cut_vm = cut_obs.view_meta("VariatePermutationView")

    # 1. clean and cutoff share the exact same permutation per batch, while different seeds differ.
    torch.testing.assert_close(clean_vm["perm"], cut_vm["perm"], rtol=0, atol=0)
    other_batch = pipe(batch_size=64, device=device, batch_seed=2027)
    assert not torch.equal(
        clean_vm["perm"], other_batch["clean"].view_meta("VariatePermutationView")["perm"]
    )

    # 2. y emits permuted channel_roles with -1 sentinel for targets/inactive, drops covariate_roles.
    assert "channel_roles" in clean_obs.y
    assert "covariate_roles" not in clean_obs.y
    assert clean_obs.y["channel_roles"].shape == clean_obs.x.shape[:2]
    assert clean_obs.meta["process"]["channel_coordinates"] == "canonical"
    assert clean_vm["channel_coordinates"] == "permuted"

    # 3. Role-from-index stays near empirical prevalence (no fixed slot leakage).
    roles = clean_obs.y["channel_roles"]
    c_total = roles.shape[1]
    gen_id = COVARIATE_ROLE_TO_ID["genuine_driver"]
    base_rate = float((roles == gen_id).float().mean().item())
    per_idx_rates = [(roles[:, idx] == gen_id).float().mean().item() for idx in range(c_total)]
    assert max(abs(r - base_rate) for r in per_idx_rates) < 0.16

    # 4. Counterfactual replay under shared permutation changes only permuted descendants.
    cf_obs = pipe(
        batch_size=64,
        device=device,
        batch_seed=2026,
        interventions=(InterventionSpec(target_channel=9, mode="constant", value=12.0),),  # canonical decoy=4+5
    )["clean"]
    torch.testing.assert_close(
        cf_obs.view_meta("VariatePermutationView")["perm"], clean_vm["perm"], rtol=0, atol=0
    )
    inv_perm = clean_vm["inv_perm"]  # [B, C]
    inv_3d = inv_perm[:, :, None].expand_as(clean_obs.x)
    fact_canon = torch.gather(clean_obs.x, dim=1, index=inv_3d)
    cf_canon = torch.gather(cf_obs.x, dim=1, index=inv_3d)
    torch.testing.assert_close(cf_canon[:, :4, :], fact_canon[:, :4, :], rtol=0.0, atol=0.0)
    assert float((cf_canon[:, 9, :] - fact_canon[:, 9, :]).abs().max().item()) > 0.0

    # 5. shuffle_covariates_matched un-permutes -> shuffles in canonical order -> re-permutes.
    shuf = shuffle_covariates_matched(
        clean_obs, rng=torch.Generator().manual_seed(7), mode="covariates_only_stratified"
    )
    assert shuf.meta["control"]["unpermuted_for_shuffle"] is True
    assert shuf.contract is not None and clean_obs.contract is not None
    tgt_positions = clean_obs.contract.target_mask
    assert torch.equal(shuf.x[tgt_positions], clean_obs.x[tgt_positions])
    # Stacked VariatePermutationView fails fast in shuffle_covariates_matched.
    double_perm = VariatePermutationView()(clean_obs, rng=torch.Generator().manual_seed(1))
    with pytest.raises(ValueError, match="multiple stacked"):
        shuffle_covariates_matched(
            double_perm, rng=torch.Generator().manual_seed(2), mode="per_channel_independent"
        )


def test_calendar_proxy_nonexact_and_pairwise_gate_single_driver() -> None:
    # 1. Raw calendar genuine_driver & independent_decoy get known_future=True & exact_mask=True;
    #    calendar confounded_proxy & consequence get known_future NOT forced True & exact_mask=False!
    st = ProcessState(
        batch_size=32,
        device=torch.device("cpu"),
        data={"latent": torch.randn(32, 1, 96)},
        y={},
        meta={},
    )
    LinkedDriversNode(
        seq_len=64,
        history_len=32,
        roles=("genuine_driver", "confounded_proxy", "consequence", "independent_decoy"),
        families=("calendar",),
        channel_families=("calendar", "calendar", "calendar", "calendar"),
        known_future_prob=0.0,
        origin_frac_range=(0.5, 0.5),
    )(st, rng=torch.Generator().manual_seed(17))
    cov_c = st.data["covariate_contract"]
    exact_m = st.data["_covariate_link_state"]["exact_mask"]
    assert bool(cov_c.known_future_mask[:, 0].all().item())
    assert bool(cov_c.known_future_mask[:, 3].all().item())
    assert not bool(cov_c.known_future_mask[:, 1].any().item())
    assert not bool(cov_c.known_future_mask[:, 2].any().item())
    assert bool(exact_m[:, 0].all().item())
    assert bool(exact_m[:, 3].all().item())
    assert not bool(exact_m[:, 1].any().item())
    assert not bool(exact_m[:, 2].any().item())

    # Even with known_future_override=(True, True, False, True) AND custom keep_exact_families=("calendar",),
    # confounded_proxy STILL receives forecast error (never exempt!).
    st_override = ProcessState(
        batch_size=16,
        device=torch.device("cpu"),
        data={"latent": torch.randn(16, 1, 96)},
        y={},
        meta={},
    )
    LinkedDriversNode(
        seq_len=64,
        history_len=32,
        roles=("genuine_driver", "confounded_proxy", "consequence", "independent_decoy"),
        families=("calendar",),
        channel_families=("calendar", "calendar", "calendar", "calendar"),
        known_future_override=(True, True, False, True),
        origin_frac_range=(0.5, 0.5),
    )(st_override, rng=torch.Generator().manual_seed(21))
    CovariateEffectsNode(history_len=32)(st_override, rng=torch.Generator().manual_seed(22))
    HistoryCropNode(history_len=32)(st_override, rng=torch.Generator().manual_seed(23))
    before = st_override.data["latent"].clone()
    CovariateForecastNode(
        keep_exact_families=("calendar",),
        sigma_base_range=(0.5, 0.5),
        gain_range=(1.0, 1.0),
        offset_range=(0.0, 0.0),
    )(st_override, rng=torch.Generator().manual_seed(24))
    after = st_override.data["latent"]
    # Raw calendar genuine_driver (idx 1) and decoy (idx 4) stay bit-exact; proxy (idx 2) gets noise!
    torch.testing.assert_close(after[:, [1, 4], 32:], before[:, [1, 4], 32:], rtol=0.0, atol=0.0)
    assert float((after[:, 2, 32:] - before[:, 2, 32:]).abs().max().item()) > 0.1

    # 2. pairwise_gate with num_genuine == 1 samples from original non-pairwise_gate indices.
    st_pg = ProcessState(
        batch_size=16,
        device=torch.device("cpu"),
        data={"latent": torch.randn(16, 2, 96)},
        y={},
        meta={},
    )
    LinkedDriversNode(
        seq_len=64,
        history_len=32,
        roles=("genuine_driver", "independent_decoy"),
        families=("gauss",),
        channel_families=("gauss", "gauss"),
    )(st_pg, rng=torch.Generator().manual_seed(31))
    CovariateEffectsNode(
        history_len=32,
        modes=("additive_shift", "pairwise_gate", "rebound"),
    )(st_pg, rng=torch.Generator().manual_seed(32))
    m_ids = st_pg.meta["covariate_effects"]["mode_ids"]
    assert not bool((m_ids == 1).any().item())
    assert bool(((m_ids == 0) | (m_ids == 2)).all().item())

    # Only pairwise_gate with num_genuine == 1 fails fast.
    with pytest.raises(ValueError, match="2 active genuine_driver"):
        CovariateEffectsNode(history_len=32, modes=("pairwise_gate",))(
            st_pg, rng=torch.Generator().manual_seed(33)
        )

    # Codex M1 + Claude L4 + Neon M3: decoy paired with modified intermediate stays non-exact under custom keep_exact_families.
    st_dec = ProcessState(
        batch_size=16,
        device=torch.device("cpu"),
        data={"latent": torch.randn(16, 1, 96)},
        y={},
        meta={},
    )
    LinkedDriversNode(
        seq_len=64,
        history_len=32,
        roles=("genuine_driver", "indirect_cause", "independent_decoy"),
        families=("calendar",),
        channel_families=("calendar", "calendar", "calendar"),
        known_future_override=(True, True, True),
        origin_frac_range=(0.5, 0.5),
    )(st_dec, rng=torch.Generator().manual_seed(41))
    CovariateEffectsNode(history_len=32)(st_dec, rng=torch.Generator().manual_seed(42))
    HistoryCropNode(history_len=32)(st_dec, rng=torch.Generator().manual_seed(43))
    before_dec = st_dec.data["latent"].clone()
    CovariateForecastNode(
        keep_exact_families=("calendar",),
        sigma_base_range=(0.5, 0.5),
        gain_range=(1.0, 1.0),
        offset_range=(0.0, 0.0),
    )(st_dec, rng=torch.Generator().manual_seed(44))
    after_dec = st_dec.data["latent"]
    # Both intermediate genuine_driver (1) and paired modified decoy (3) get noise; raw indirect_cause (2) stays exact!
    assert float((after_dec[:, 1, 32:] - before_dec[:, 1, 32:]).abs().max().item()) > 0.1
    assert float((after_dec[:, 3, 32:] - before_dec[:, 3, 32:]).abs().max().item()) > 0.1
    torch.testing.assert_close(after_dec[:, 2, 32:], before_dec[:, 2, 32:], rtol=0.0, atol=0.0)

    # Codex M3: alternating active genuine drivers [True, False, True, False] still execute pairwise_gate cleanly.
    batch_size = 8
    origin = torch.full((batch_size,), 64, dtype=torch.int64)
    tgt_base = torch.zeros((batch_size, 1, 96))
    cov_sig = torch.ones((batch_size, 4, 96))
    cov_c = ChannelContract(
        channel_mask=torch.tensor([[True, False, True, False]] * batch_size, dtype=torch.bool),
        target_mask=torch.zeros((batch_size, 4), dtype=torch.bool),
        known_future_mask=torch.zeros((batch_size, 4), dtype=torch.bool),
        is_binary=torch.zeros((batch_size, 4), dtype=torch.bool),
        obs_mask=torch.ones((batch_size, 4, 96), dtype=torch.bool),
        origin=origin,
        future_cutoff=origin[:, None].expand(batch_size, 4),
    )
    st_alt = ProcessState(
        batch_size=batch_size,
        device=torch.device("cpu"),
        data={
            "latent": tgt_base.clone(),
            "channel_contract": ChannelContract.default_univariate(batch_size, 1, 96, "cpu").replace(
                origin=origin, future_cutoff=origin[:, None]
            ),
            "covariates": cov_sig,
            "covariate_contract": cov_c,
        },
        y={},
        meta={},
    )
    CovariateEffectsNode(
        history_len=32, modes=("pairwise_gate",), edge_prob=1.0, enable_lead=False
    )(st_alt, rng=torch.Generator().manual_seed(51))
    assert float((st_alt.data["latent"][:, 0, :] - tgt_base[:, 0, :]).abs().max().item()) > 0.0
    assert bool(st_alt.meta["covariate_effects"]["effective_edge_mask"][:, 0, [0, 2]].all().item())
    assert not bool(st_alt.meta["covariate_effects"]["effective_edge_mask"][:, 0, [1, 3]].any().item())

    # Codex M2 + Claude M3 + Codex L3: standalone NormalizeView preserves perm metadata; lost perm or invalid inv_perm fails fast.
    from aiono import NormalizeView, build_v21_covariate_pipeline

    v21 = build_v21_covariate_pipeline(
        seq_len=64, history_len=32, num_targets=4, active_channels_range=(2, 4),
        permute_channels=True, origin_frac_range=(0.5, 0.5),
    )
    clean_p = v21(batch_size=32, device=torch.device("cpu"), batch_seed=99)["clean"]
    norm_p = NormalizeView()(clean_p)
    shuf_p = shuffle_covariates_matched(
        norm_p, rng=torch.Generator().manual_seed(3), mode="covariates_only_stratified"
    )
    assert shuf_p.meta["control"]["unpermuted_for_shuffle"] is True

    corrupted_meta = {**clean_p.meta, "views": []}
    with pytest.raises(ValueError, match="permutation metadata"):
        shuffle_covariates_matched(
            clean_p.with_updates(meta=corrupted_meta),
            rng=torch.Generator().manual_seed(3),
            mode="per_channel_independent",
        )
    bad_inv = clean_p.view_meta("VariatePermutationView")["inv_perm"].clone()
    bad_inv[0, 0] = -1
    bad_meta = {
        **clean_p.meta,
        "views": [{**clean_p.view_meta("VariatePermutationView"), "inv_perm": bad_inv}],
    }
    with pytest.raises(ValueError, match="valid permutations"):
        shuffle_covariates_matched(
            clean_p.with_updates(meta=bad_meta),
            rng=torch.Generator().manual_seed(3),
            mode="per_channel_independent",
        )
