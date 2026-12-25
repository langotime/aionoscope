"""Tests for Phase 6B (Wave P1-B): categorical covariates, calendar timeline, and grouped adapter."""

from __future__ import annotations

import math

import pytest
import torch

from aiono import (
    ChannelContract,
    ClippingView,
    CovariateDriversNode,
    CovariateEffectsNode,
    CovariateForecastNode,
    DEFAULT_DRIVER_FAMILIES,
    DiscretizationView,
    InterventionSpec,
    LinkedDriversNode,
    ModelInput,
    NormalizeView,
    Observation,
    PackedMixtureNode,
    ProcessState,
    SUPPORTED_DRIVER_FAMILIES,
    SamplingAggregationView,
    TargetEncodeCategoricalView,
    VariatePermutationView,
    ViewChain,
    build_v2_covariate_pipeline,
    sanitize_category_codes,
    shuffle_covariates_matched,
)
from aiono.views.noise import GaussianNoiseView
from aiono.views.periodic import SineWaveView
from aiono.views.trend import LinearTrendView
from tests.test_causality_harness import assert_causal_operator


def _make_contract(
    batch_size: int,
    channels: int,
    seq_len: int,
    *,
    target_cols: tuple[int, ...] = (0,),
    known_future_cols: tuple[int, ...] = (),
    binary_cols: tuple[int, ...] = (),
    cat_cols: tuple[int, ...] = (),
    origin: int | list[int] | None = None,
    device: torch.device | str = "cpu",
) -> ChannelContract:
    dev = torch.device(device)
    ch = torch.ones((batch_size, channels), dtype=torch.bool, device=dev)
    tgt = torch.zeros((batch_size, channels), dtype=torch.bool, device=dev)
    kf = torch.zeros((batch_size, channels), dtype=torch.bool, device=dev)
    bn = torch.zeros((batch_size, channels), dtype=torch.bool, device=dev)
    cat = torch.zeros((batch_size, channels), dtype=torch.bool, device=dev)
    for c in target_cols:
        tgt[:, c] = True
    for c in known_future_cols:
        kf[:, c] = True
    for c in binary_cols:
        bn[:, c] = True
    for c in cat_cols:
        cat[:, c] = True
    if origin is None:
        ori = torch.full((batch_size,), seq_len // 2, dtype=torch.int64, device=dev)
    elif isinstance(origin, int):
        ori = torch.full((batch_size,), origin, dtype=torch.int64, device=dev)
    else:
        ori = torch.tensor(origin, dtype=torch.int64, device=dev)
    fc = torch.where(
        kf,
        torch.full((batch_size, channels), seq_len, dtype=torch.int64, device=dev),
        ori[:, None].expand(batch_size, channels),
    )
    return ChannelContract(
        channel_mask=ch,
        target_mask=tgt,
        known_future_mask=kf,
        is_binary=bn,
        obs_mask=torch.ones((batch_size, channels, seq_len), dtype=torch.bool, device=dev),
        origin=ori,
        future_cutoff=fc,
        is_categorical=cat,
    )


def test_channel_contract_is_categorical_invariants_and_propagation() -> None:
    c = _make_contract(4, 3, 16, target_cols=(0,), binary_cols=(1,), cat_cols=(2,))
    assert c.is_categorical is not None
    assert tuple(c.is_categorical.shape) == (4, 3)
    assert bool(c.is_categorical[:, 2].all().item())
    assert not bool(c.is_categorical[:, :2].any().item())

    # Default materialization when omitted.
    c_default = ChannelContract(
        channel_mask=c.channel_mask,
        target_mask=c.target_mask,
        known_future_mask=c.known_future_mask,
        is_binary=c.is_binary,
        obs_mask=c.obs_mask,
        origin=c.origin,
        future_cutoff=c.future_cutoff,
    )
    assert c_default.is_categorical is not None
    assert not bool(c_default.is_categorical.any().item())

    # Disjointness and subset checks (including via replace(), ensuring fast path doesn't bypass).
    with pytest.raises(ValueError, match="subset of channel_mask"):
        ch_drop = c.channel_mask.clone()
        ch_drop[0, 2] = False
        c.replace(channel_mask=ch_drop)
    with pytest.raises(ValueError, match="disjoint from is_binary"):
        bad_bin = c.is_binary.clone()
        bad_bin[0, 2] = True
        c.replace(is_binary=bad_bin)
    with pytest.raises(ValueError, match="disjoint from target_mask"):
        bad_cat = c.is_categorical.clone()
        bad_cat[0, 0] = True
        c.replace(is_categorical=bad_cat)
    with pytest.raises(ValueError, match="disjoint from is_binary"):
        bad_cat = c.is_categorical.clone()
        bad_cat[0, 1] = True
        c.replace(is_categorical=bad_cat)

    # _construct_unchecked must require is_categorical explicitly.
    with pytest.raises(TypeError):
        ChannelContract._construct_unchecked(  # type: ignore[call-arg]
            channel_mask=c.channel_mask,
            target_mask=c.target_mask,
            known_future_mask=c.known_future_mask,
            is_binary=c.is_binary,
            obs_mask=c.obs_mask,
            origin=c.origin,
            future_cutoff=c.future_cutoff,
        )

    # Slice, clone, permute, Observation.slice_batch, and shuffle_covariates_matched.
    perm = torch.tensor([[2, 0, 1], [1, 2, 0], [2, 1, 0], [0, 2, 1]], dtype=torch.int64)
    c_perm = c.permute_channels(perm)
    assert torch.equal(c_perm.is_categorical, torch.gather(c.is_categorical, 1, perm))

    x = torch.randn((4, 3, 16))
    x[:, 1, :] = (torch.rand((4, 16)) > 0.5).float()
    x[:, 2, :] = torch.randint(0, 5, (4, 16)).float()
    obs = Observation(x=x, y={}, meta={"process": {"sample_rate_hz": 1.0}}, contract=c)
    cloned = obs.slice_batch(torch.tensor([3, 1], dtype=torch.int64), clone_tensors=True)
    assert cloned.contract is not None and cloned.contract.is_categorical is not None
    assert cloned.contract.is_categorical.data_ptr() != c.is_categorical.data_ptr()
    assert torch.equal(cloned.contract.is_categorical, c.is_categorical[[3, 1]])

    # Heterogeneous categorical signature prevents cross-type shuffling in covariates_only_stratified.
    cat_mixed = c.is_categorical.clone()
    cat_mixed[0:2, 2] = True
    cat_mixed[2:4, 2] = False
    c_mixed = c.replace(is_categorical=cat_mixed)
    obs_mixed = Observation(x=x, y={}, meta={}, contract=c_mixed)
    shuf = shuffle_covariates_matched(
        obs_mixed, rng=torch.Generator().manual_seed(7), mode="covariates_only_stratified"
    )
    assert shuf.contract is not None
    assert torch.equal(shuf.contract.is_categorical, c_mixed.is_categorical)
    # Row 0 must swap with row 1 (same is_categorical signature), never rows 2 or 3.
    assert torch.equal(shuf.x[0, 2, :], x[1, 2, :])
    assert torch.equal(shuf.x[2, 2, :], x[3, 2, :])

    shuf_ind = shuffle_covariates_matched(
        obs_mixed, rng=torch.Generator().manual_seed(8), mode="per_channel_independent"
    )
    assert shuf_ind.contract is not None and shuf_ind.contract.is_categorical is not None
    assert int(shuf_ind.contract.is_categorical.sum().item()) == int(c_mixed.is_categorical.sum().item())


def test_view_exemptions_and_invalidations_for_categorical_channels() -> None:
    batch_size, channels, seq_len = 4, 3, 24
    c = _make_contract(batch_size, channels, seq_len, target_cols=(0,), binary_cols=(1,), cat_cols=(2,))
    x = torch.randn((batch_size, channels, seq_len)) * 5.0
    x[:, 1, :] = torch.randint(0, 2, (batch_size, seq_len)).float()
    x[:, 2, :] = torch.randint(0, 10, (batch_size, seq_len)).float()
    obs = Observation(x=x, y={}, meta={"process": {"sample_rate_hz": 1.0}}, contract=c)

    # NormalizeView skips categorical (and binary) channels.
    norm_obs = NormalizeView(use_arcsinh=True)(obs)
    assert torch.equal(norm_obs.x[:, 2, :], x[:, 2, :])
    assert torch.equal(norm_obs.x[:, 1, :], x[:, 1, :])
    assert norm_obs.contract is not None and torch.equal(norm_obs.contract.is_categorical, c.is_categorical)

    # ClippingView skips categorical channels even when clipping ceiling is below category codes.
    clip_obs = ClippingView(min_value=0.0, max_value=3.0)(obs)
    assert torch.equal(clip_obs.x[:, 2, :], x[:, 2, :])
    assert clip_obs.contract is not None and bool(clip_obs.contract.is_categorical[:, 2].all().item())
    assert float(clip_obs.x[:, 0, :].max().item()) <= 3.0

    # DiscretizationView exempts categorical from quantize, staircase, freeze, and duty cycle.
    disc_obs = DiscretizationView(
        num_levels=4,
        mode="uniform",
        value_range=(-2.0, 2.0),
        staircase_stride=3,
        freeze_prob=1.0,
        freeze_length=4,
        duty_period=4,
        duty_cycle=0.5,
    )(obs, rng=torch.Generator().manual_seed(1))
    assert torch.equal(disc_obs.x[:, 2, :], x[:, 2, :])
    assert disc_obs.contract is not None and bool(disc_obs.contract.is_categorical[:, 2].all().item())

    # SamplingAggregationView clears is_categorical for mean & max when window > 1, preserves on downsample.
    agg_mean = SamplingAggregationView(mode="mean", window=2)(obs)
    agg_max = SamplingAggregationView(mode="max", window=2)(obs)
    agg_down = SamplingAggregationView(mode="downsample", stride=2)(obs)
    assert agg_mean.contract is not None and not bool(agg_mean.contract.is_categorical.any().item())
    assert agg_max.contract is not None and not bool(agg_max.contract.is_categorical.any().item())
    assert agg_down.contract is not None and bool(agg_down.contract.is_categorical[:, 2].all().item())

    # Continuous signal views clear is_categorical centrally via views_invalidate_binary.
    for view_op in (
        GaussianNoiseView(noise_std=0.1),
        LinearTrendView(seq_len=seq_len, slope=0.1, intercept=0.0),
        SineWaveView(seq_len=seq_len, amplitude=1.0, frequency_hz=0.1, phase=0.0, offset=0.0),
    ):
        out_v = view_op(obs, rng=torch.Generator().manual_seed(3))
        assert out_v.contract is not None
        assert not bool(out_v.contract.is_categorical.any().item()), view_op.__class__.__name__


def test_default_nine_families_unchanged_and_opt_in_categorical_driver() -> None:
    assert len(DEFAULT_DRIVER_FAMILIES) == 9
    assert "categorical" not in DEFAULT_DRIVER_FAMILIES
    assert "categorical" in SUPPORTED_DRIVER_FAMILIES
    assert set(SUPPORTED_DRIVER_FAMILIES) == {*DEFAULT_DRIVER_FAMILIES, "categorical"}

    # Legacy v2 preset does not emit categorical covariates by default.
    legacy = build_v2_covariate_pipeline(seq_len=64, history_len=32, permute_channels=False)
    leg_obs = legacy(batch_size=8, device=torch.device("cpu"), batch_seed=19)["clean"]
    assert leg_obs.contract is not None and not bool(leg_obs.contract.is_categorical.any().item())

    # Opt-in categorical banned from proxy, consequence, indirect_cause, and intermediate genuine_driver.
    for bad_role in ("confounded_proxy", "consequence", "indirect_cause"):
        roles = ("genuine_driver", bad_role) if bad_role == "indirect_cause" else (bad_role,)
        cf = ("step", "categorical") if bad_role == "indirect_cause" else ("categorical",)
        expected_msg = "cannot use categorical" if bad_role == "indirect_cause" else "continuous"
        with pytest.raises(ValueError, match=expected_msg):
            LinkedDriversNode(
                seq_len=64,
                history_len=32,
                roles=roles,
                families=("step", "categorical"),
                channel_families=cf,
            )
    with pytest.raises(ValueError, match="continuous"):
        node_int = LinkedDriversNode(
            seq_len=64,
            history_len=32,
            roles=("genuine_driver", "indirect_cause"),
            families=("step", "categorical"),
            channel_families=("categorical", "step"),
        )
        node_int(
            ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={}),
            rng=torch.Generator().manual_seed(1),
        )

    # Categorical unseen category K strictly at t >= origin, plus origin == total_len edge case.
    for origin_frac in (0.5, 1.0):
        drv_node = CovariateDriversNode(
            seq_len=64,
            history_len=32,
            num_covariates=4,
            families=("categorical",),
            channel_families=("categorical",) * 4,
            cat_num_classes_range=(3, 5),
            cat_unseen_prob=1.0,
            origin_frac_range=(origin_frac, origin_frac),
            sample_origin=False,
        )
        st = drv_node(
            ProcessState(batch_size=32, device=torch.device("cpu"), data={}, y={}, meta={}),
            rng=torch.Generator().manual_seed(23),
        )
        vals = st.data["covariates"]
        cc = st.data["covariate_contract"]
        assert bool(cc.is_categorical.all().item())
        assert not bool(cc.is_binary.any().item())
        assert bool(torch.all(vals == torch.floor(vals)).item())
        assert float(vals.min().item()) >= 0.0
        assert float(vals.max().item()) <= 5.0
        if origin_frac == 0.5:
            # At least some rows emit unseen code >= 3 exclusively at t >= origin.
            pre_max = vals[:, :, :64].amax(dim=-1)
            post_max = vals[:, :, 64:].amax(dim=-1)
            assert bool((post_max > pre_max).any().item())
            # Unseen code never appears before origin.
            for b in range(32):
                for ch in range(4):
                    pre_set = set(vals[b, ch, :64].to(torch.int64).tolist())
                    post_only = set(vals[b, ch, 64:].to(torch.int64).tolist()) - pre_set
                    if post_only:
                        assert max(post_only) > max(pre_set)

    # Packed family generation gathers per-slot origin for categorical cleanly (unseen code == 3 strictly >= origin).
    packed_drv = CovariateDriversNode(
        seq_len=64,
        history_len=32,
        num_covariates=4,
        families=("step", "categorical"),
        pack_families=True,
        cat_num_classes_range=(3, 3),
        cat_unseen_prob=1.0,
        origin_frac_range=(0.25, 0.85),
    )
    st_pack = packed_drv(
        ProcessState(batch_size=16, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(5),
    )
    pvals = st_pack.data["covariates"]
    pcc = st_pack.data["covariate_contract"]
    saw_unseen = False
    for b in range(16):
        ori = int(pcc.origin[b].item())
        for ch in range(4):
            if bool(pcc.is_categorical[b, ch].item()):
                assert bool((pvals[b, ch, :ori] < 3.0).all().item())
                if bool((pvals[b, ch, ori:] == 3.0).any().item()):
                    saw_unseen = True
    assert saw_unseen


def test_categorical_effects_non_monotonic_sanitizer_interventions_and_forecast_exempt() -> None:
    # Shared sanitizer checks.
    raw = torch.tensor([0.0, 2.0, -1.0, 1.5, float("nan"), float("inf"), 13.0, 12.0])
    codes, valid = sanitize_category_codes(raw, max_valid_code=12)
    assert codes.tolist() == [0, 2, 13, 13, 13, 13, 13, 12]
    assert valid.tolist() == [True, True, False, False, False, False, False, True]

    # Non-monotonicity across many rows: mean correlation between code value and effect magnitude ~ 0.
    batch_size, seq_len, history_len = 128, 64, 32
    total_len = history_len + seq_len
    base_tgt = torch.zeros((batch_size, 1, total_len))
    tgt_c = _make_contract(batch_size, 1, total_len, target_cols=(0,), origin=history_len + 32)
    cat_vals = (torch.arange(total_len)[None, None, :] % 8).expand(batch_size, 2, total_len).float()
    cov_c = _make_contract(
        batch_size, 2, total_len, target_cols=(), known_future_cols=(0, 1), cat_cols=(0, 1), origin=history_len + 32
    )
    eff_node = CovariateEffectsNode(
        history_len=history_len,
        modes=("additive_shift", "multiplicative_closure", "capacity_clip", "rebound", "pairwise_gate"),
        edge_prob=1.0,
        min_lag=0,
        max_lag=0,
        enable_lead=False,
    )
    st = ProcessState(
        batch_size=batch_size,
        device=torch.device("cpu"),
        data={
            "latent": base_tgt,
            "channel_contract": tgt_c,
            "covariates": cat_vals,
            "covariate_contract": cov_c,
            "_covariate_driver_meta": {
                "driver_family_names": ["categorical"],
                "driver_family_ids": torch.zeros((batch_size, 2), dtype=torch.int64),
                "exact_mask": torch.zeros((batch_size, 2), dtype=torch.bool),
                "cat_max_classes": 12,
            },
        },
        y={},
        meta={},
    )
    out = eff_node(st, rng=torch.Generator().manual_seed(42))
    out_x = out.data["latent"]
    out_c = out.data["channel_contract"]
    assert torch.isfinite(out_x).all()
    assert bool(out_c.is_categorical[:, 1:].all().item())

    # Check mean Pearson correlation between numeric code 0..7 and target effect is near zero.
    eff_series = out_x[:, 0, history_len : history_len + 8].double()  # [B, 8]
    code_vec = torch.arange(8, dtype=torch.float64)
    code_centered = code_vec - code_vec.mean()
    eff_centered = eff_series - eff_series.mean(dim=1, keepdim=True)
    denom = (eff_centered.square().sum(dim=1).sqrt() * code_centered.square().sum().sqrt())
    valid_rows = denom > 1e-8
    corrs = (eff_centered[valid_rows] * code_centered[None, :]).sum(dim=1) / denom[valid_rows]
    assert abs(float(corrs.mean().item())) < 0.25

    # Invalid/fractional/negative/OOB replace_tensor does not crash and clears is_categorical (no value inspection leak).
    rep_bad = torch.full((batch_size, total_len), -3.5)
    rep_bad[:, -4:] = float(999.0)
    rep_good = torch.zeros((batch_size, total_len))
    base_data = {
        "latent": base_tgt,
        "channel_contract": tgt_c,
        "covariates": cat_vals,
        "covariate_contract": cov_c,
        "_covariate_driver_meta": {
            "driver_family_names": ["categorical"],
            "driver_family_ids": torch.zeros((batch_size, 2), dtype=torch.int64),
            "exact_mask": torch.zeros((batch_size, 2), dtype=torch.bool),
            "cat_max_classes": 12,
        },
    }
    st_bad = ProcessState(
        batch_size=batch_size,
        device=torch.device("cpu"),
        data=dict(base_data),
        y={},
        meta={},
        interventions=(InterventionSpec(target_channel=1, mode="replace_tensor", replacement=rep_bad, t_start=history_len + 32),),
    )
    st_good = ProcessState(
        batch_size=batch_size,
        device=torch.device("cpu"),
        data=dict(base_data),
        y={},
        meta={},
        interventions=(InterventionSpec(target_channel=1, mode="replace_tensor", replacement=rep_good, t_start=history_len + 32),),
    )
    out_bad = eff_node(st_bad, rng=torch.Generator().manual_seed(42))
    out_good = eff_node(st_good, rng=torch.Generator().manual_seed(42))
    assert torch.isfinite(out_bad.data["latent"]).all()
    assert not bool(out_bad.data["channel_contract"].is_categorical[:, 1].any().item())
    assert torch.equal(
        out_bad.data["channel_contract"].is_categorical,
        out_good.data["channel_contract"].is_categorical,
    )
    # Pre-origin target effects are bit-identical under future-only replace_tensor.
    torch.testing.assert_close(
        out_bad.data["latent"][:, 0, : history_len + 32],
        out_good.data["latent"][:, 0, : history_len + 32],
        rtol=0.0,
        atol=0.0,
    )

    # shift / fractional constant clear is_categorical; zero / valid integer constant preserve it.
    for spec, expect_keep in (
        (InterventionSpec(target_channel=1, mode="zero"), True),
        (InterventionSpec(target_channel=1, mode="constant", value=3.0), True),
        (InterventionSpec(target_channel=1, mode="constant", value=1.5), False),
        (InterventionSpec(target_channel=1, mode="constant", value=99.0), False),
        (InterventionSpec(target_channel=1, mode="shift", value=1.0), False),
        (InterventionSpec(target_channel=1, mode="scale", value=2.0), False),
    ):
        st_sp = ProcessState(
            batch_size=batch_size,
            device=torch.device("cpu"),
            data=dict(base_data),
            y={},
            meta={},
            interventions=(spec,),
        )
        res_sp = eff_node(st_sp, rng=torch.Generator().manual_seed(42))
        assert bool(res_sp.data["channel_contract"].is_categorical[:, 1].all().item()) is expect_keep

    # CovariateForecastNode with keep_exact_families=() must NEVER corrupt categorical channels.
    fcast = CovariateForecastNode(keep_exact_families=())
    f_out = fcast(
        ProcessState(
            batch_size=batch_size,
            device=torch.device("cpu"),
            data={"latent": out_x.clone(), "channel_contract": out_c},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(99),
    )
    torch.testing.assert_close(f_out.data["latent"][:, 1:, :], out_x[:, 1:, :], rtol=0.0, atol=0.0)

    # Explicit pairwise_gate with categorical partner uses embedding lookup (never raw code clamp).
    pair_node = CovariateEffectsNode(
        history_len=history_len,
        modes=("pairwise_gate",),
        edge_prob=1.0,
        min_lag=0,
        max_lag=0,
        enable_lead=False,
    )
    p_cats = torch.full((4, 2, total_len), 7.0)
    p_cats[0, 1, :] = 10.0  # different code, both > 1.0 (would collapse identically under clamp(0,1))
    p_out_a = pair_node(
        ProcessState(
            batch_size=4,
            device=torch.device("cpu"),
            data={
                "latent": torch.zeros((4, 1, total_len)),
                "channel_contract": _make_contract(4, 1, total_len, target_cols=(0,), origin=history_len + 32),
                "covariates": torch.full((4, 2, total_len), 7.0),
                "covariate_contract": _make_contract(
                    4, 2, total_len, target_cols=(), known_future_cols=(0, 1), cat_cols=(0, 1), origin=history_len + 32
                ),
                "_covariate_driver_meta": {
                    "driver_family_names": ["categorical"],
                    "driver_family_ids": torch.zeros((4, 2), dtype=torch.int64),
                    "exact_mask": torch.zeros((4, 2), dtype=torch.bool),
                    "cat_max_classes": 12,
                },
            },
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(77),
    )
    p_out_b = pair_node(
        ProcessState(
            batch_size=4,
            device=torch.device("cpu"),
            data={
                "latent": torch.zeros((4, 1, total_len)),
                "channel_contract": _make_contract(4, 1, total_len, target_cols=(0,), origin=history_len + 32),
                "covariates": p_cats,
                "covariate_contract": _make_contract(
                    4, 2, total_len, target_cols=(), known_future_cols=(0, 1), cat_cols=(0, 1), origin=history_len + 32
                ),
                "_covariate_driver_meta": {
                    "driver_family_names": ["categorical"],
                    "driver_family_ids": torch.zeros((4, 2), dtype=torch.int64),
                    "exact_mask": torch.zeros((4, 2), dtype=torch.bool),
                    "cat_max_classes": 12,
                },
            },
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(77),
    )
    assert float((p_out_a.data["latent"][0, 0] - p_out_b.data["latent"][0, 0]).abs().max().item()) > 0.0


def test_target_encode_categorical_view_exact_causality_and_streaming() -> None:
    # 1. Exact smoothed arithmetic with prior_weight != 1, empty history, and unseen category fallback.
    prior_w = 4.0
    # [B=2, C=2, L=6]: ch0=target, ch1=known_future categorical
    x = torch.tensor(
        [
            [
                [10.0, 20.0, 30.0, 999.0, 999.0, 999.0],  # origin=3; history=[10,20,30], global_mean=20
                [0.0, 0.0, 1.0, 0.0, 2.0, -1.0],  # cat 0 seen twice (10,20 -> sum=30), cat 2 unseen, -1 invalid
            ],
            [
                [5.0, 15.0, 25.0, 35.0, 45.0, 55.0],  # origin=0 -> empty history -> all 0.0
                [0.0, 1.0, 0.0, 1.0, 2.0, 3.0],
            ],
        ],
        dtype=torch.float32,
    )
    c = _make_contract(2, 2, 6, target_cols=(0,), known_future_cols=(1,), cat_cols=(1,), origin=[3, 0])
    obs = Observation(x=x, y={}, meta={"process": {"sample_rate_hz": 1.0}}, contract=c)

    te_hist = TargetEncodeCategoricalView(prior_weight=prior_w, mode="history_only", max_valid_code=12)
    out_hist = te_hist(obs)
    expected_cat0 = (prior_w * 20.0 + 30.0) / (prior_w + 2.0)  # 110/6
    expected_cat1 = (prior_w * 20.0 + 30.0) / (prior_w + 1.0)  # 110/5 = 22.0
    expected_unseen = 20.0
    assert math.isclose(float(out_hist.x[0, 1, 0].item()), expected_cat0, rel_tol=1e-6)
    assert math.isclose(float(out_hist.x[0, 1, 3].item()), expected_cat0, rel_tol=1e-6)
    assert math.isclose(float(out_hist.x[0, 1, 2].item()), expected_cat1, rel_tol=1e-6)
    assert math.isclose(float(out_hist.x[0, 1, 4].item()), expected_unseen, rel_tol=1e-6)
    assert math.isclose(float(out_hist.x[0, 1, 5].item()), expected_unseen, rel_tol=1e-6)
    assert torch.all(out_hist.x[1, 1, :] == 0.0)
    assert out_hist.contract is not None and not bool(out_hist.contract.is_categorical.any().item())
    assert torch.equal(out_hist.contract.obs_mask, c.obs_mask)

    # Streaming guard on ModelInput catches history_only even through standalone downstream views.
    mi_hist = ModelInput.from_observation(out_hist)
    assert mi_hist.has_origin_fitted_transform is True
    with pytest.raises(ValueError, match="origin-fitted"):
        ModelInput.from_observation(out_hist, require_streaming=True)
    chained_standalone = ClippingView(min_value=-100.0, max_value=100.0)(out_hist)
    assert ModelInput.from_observation(chained_standalone).has_origin_fitted_transform is True

    # 2. causal_expanding strictly excludes y[t] (same-timestamp test) and freezes at origin.
    te_exp = TargetEncodeCategoricalView(prior_weight=prior_w, mode="causal_expanding", max_valid_code=12)
    out_exp = te_exp(obs)
    # t=0: no prior target -> 0.0
    assert float(out_exp.x[0, 1, 0].item()) == 0.0
    # t=1: only s=0 (y=10, cat=0) -> global=10, sum_0=10, cnt_0=1 -> (4*10+10)/(4+1)=10.0
    assert math.isclose(float(out_exp.x[0, 1, 1].item()), 10.0, rel_tol=1e-6)
    # t=2: s in {0,1} (y=10,20, cat=0,0); cat[2]=1 unseen -> global=15.0
    assert math.isclose(float(out_exp.x[0, 1, 2].item()), 15.0, rel_tol=1e-6)
    # t=3 == origin=3: s in {0,1,2} -> cat=0 matches history_only!
    assert math.isclose(float(out_exp.x[0, 1, 3].item()), expected_cat0, rel_tol=1e-6)
    # t=4,5 > origin: frozen at s < 3 -> unseen code 2 and invalid -1 get global=20.0
    assert math.isclose(float(out_exp.x[0, 1, 4].item()), 20.0, rel_tol=1e-6)
    assert math.isclose(float(out_exp.x[0, 1, 5].item()), 20.0, rel_tol=1e-6)
    assert torch.all(out_exp.x[1, 1, :] == 0.0)
    assert ModelInput.from_observation(out_exp).has_origin_fitted_transform is False

    # Same-timestamp y[t] exclusion test: perturb y[t] only -> encoded[:, :, t] unchanged.
    x_same = x.clone()
    x_same[0, 0, 1] = -5000.0
    out_exp_same = te_exp(Observation(x=x_same, y={}, meta={"process": {}}, contract=c))
    assert float(out_exp_same.x[0, 1, 1].item()) == float(out_exp.x[0, 1, 1].item())

    # Future target value AND missingness perturbation BEFORE encoding -> ModelInput bit-exact (both modes).
    x_pert = x.clone()
    x_pert[0, 0, 3:] = -777.0
    obs_mask_pert = c.obs_mask.clone()
    obs_mask_pert[0, 0, 4] = False
    obs_pert = Observation(
        x=x_pert, y={}, meta={"process": {}}, contract=c.replace(obs_mask=obs_mask_pert)
    )
    for te_view in (te_hist, te_exp):
        mi_a = ModelInput.from_observation(te_view(obs))
        mi_b = ModelInput.from_observation(te_view(obs_pert))
        torch.testing.assert_close(mi_a.x, mi_b.x, rtol=0.0, atol=0.0)

    # assert_causal_operator with contract.origin = L sweeping interior harness origins.
    seq_full = 24
    c_full = _make_contract(4, 2, seq_full, target_cols=(0,), known_future_cols=(), cat_cols=(1,), origin=seq_full)
    base_sig = torch.stack(
        [
            torch.randn((4, seq_full), generator=torch.Generator().manual_seed(11)),
            torch.randint(0, 5, (4, seq_full), generator=torch.Generator().manual_seed(12)).float(),
        ],
        dim=1,
    )

    def _op(sig: torch.Tensor, _rng: torch.Generator) -> torch.Tensor:
        valid_sig = sig.clone()
        valid_sig[:, 1, :] = torch.remainder(torch.round(valid_sig[:, 1, :]), 5.0).abs()
        return te_exp(Observation(x=valid_sig, y={}, meta={"process": {}}, contract=c_full)).x[:, 1:2, :]

    assert_causal_operator(_op, base_sig, origins=(1, 6, 12, 23))

    # Multi-target standardization prevents large-scale target from dominating.
    x_mt = torch.zeros((2, 3, 12))
    x_mt[:, 0, :] = torch.linspace(-1.0, 1.0, 12)[None, :]
    x_mt[:, 1, :] = torch.linspace(-1000.0, 1000.0, 12)[None, :]
    x_mt[:, 2, :] = (torch.arange(12) % 3)[None, :].float()
    c_mt = _make_contract(2, 3, 12, target_cols=(0, 1), known_future_cols=(2,), cat_cols=(2,), origin=8)
    obs_mt = Observation(x=x_mt, y={}, meta={"process": {}}, contract=c_mt)
    for mode in ("history_only", "causal_expanding"):
        enc_mt = TargetEncodeCategoricalView(prior_weight=2.0, mode=mode)(obs_mt)
        assert float(enc_mt.x[:, 2, :].abs().max().item()) < 5.0

    # Permutation equivalence: ViewChain(perm, te) vs ViewChain(te, perm).
    perm_view = VariatePermutationView(fixed_perm=torch.tensor([2, 0, 1], dtype=torch.int64))
    enc_then_perm = ViewChain(TargetEncodeCategoricalView(prior_weight=2.0, mode="history_only"), perm_view)(obs_mt)
    perm_then_enc = ViewChain(perm_view, TargetEncodeCategoricalView(prior_weight=2.0, mode="history_only"))(obs_mt)
    torch.testing.assert_close(enc_then_perm.x, perm_then_enc.x, rtol=1e-6, atol=1e-6)


def test_gregorian_calendar_math_known_dates_and_overflow_guard() -> None:
    import datetime as dt

    from aiono import (
        build_calendar_features,
        civil_from_days,
        days_from_civil,
        days_seconds_to_timestamps_ns,
        easter_sunday_days,
        sample_calendar_timeline,
        us_thanksgiving_days,
    )

    epoch = dt.date(1970, 1, 1)
    test_dates = [
        dt.date(1969, 12, 31),
        dt.date(1970, 1, 1),
        dt.date(1900, 2, 28),
        dt.date(2000, 2, 29),
        dt.date(2020, 12, 31),  # ISO week 53 -> 52
        dt.date(2021, 1, 1),  # ISO week 53 -> 52
        dt.date(2024, 2, 29),
        dt.date(2024, 12, 30),  # ISO week 1 -> 0
        dt.date(2100, 2, 28),  # non-leap century year
    ]
    days_t = torch.tensor([(d - epoch).days for d in test_dates], dtype=torch.int64)
    y, m, d = civil_from_days(days_t)
    assert y.tolist() == [dt_obj.year for dt_obj in test_dates]
    assert m.tolist() == [dt_obj.month for dt_obj in test_dates]
    assert d.tolist() == [dt_obj.day for dt_obj in test_dates]
    assert torch.equal(days_from_civil(y, m, d), days_t)

    # Known Easter Sundays & US Thanksgivings (2020..2026).
    expected_easter = {
        2020: dt.date(2020, 4, 12),
        2021: dt.date(2021, 4, 4),
        2022: dt.date(2022, 4, 17),
        2023: dt.date(2023, 4, 9),
        2024: dt.date(2024, 3, 31),
        2025: dt.date(2025, 4, 20),
        2026: dt.date(2026, 4, 5),
    }
    expected_tg = {
        2020: dt.date(2020, 11, 26),
        2021: dt.date(2021, 11, 25),
        2022: dt.date(2022, 11, 24),
        2023: dt.date(2023, 11, 23),
        2024: dt.date(2024, 11, 28),
        2025: dt.date(2025, 11, 27),
        2026: dt.date(2026, 11, 26),
    }
    years_t = torch.tensor(list(expected_easter.keys()), dtype=torch.int64)
    assert easter_sunday_days(years_t).tolist() == [
        (d_obj - epoch).days for d_obj in expected_easter.values()
    ]
    assert us_thanksgiving_days(years_t).tolist() == [
        (d_obj - epoch).days for d_obj in expected_tg.values()
    ]

    # ISO week 53 and day_of_year float32 exactness (> 256).
    d_2d = days_t[None, :]
    s_2d = torch.zeros_like(d_2d)
    w_feats, w_bin, w_names = build_calendar_features(d_2d, s_2d, "W")
    assert w_names == ("week_of_year", "holiday_within_3d")
    assert w_feats.dtype == torch.float32
    assert w_bin.tolist() == [[False, True]]
    assert int(w_feats[0, 0, 4].item()) == 52  # 2020-12-31 -> ISO week 53 (0-indexed 52)
    assert int(w_feats[0, 0, 5].item()) == 52  # 2021-01-01 -> ISO week 53
    assert int(w_feats[0, 0, 7].item()) == 0  # 2024-12-30 -> ISO week 1
    assert int(w_feats[0, 1, 5].item()) == 1  # New Year holiday within 3d

    d_feats, d_bin, _ = build_calendar_features(d_2d, s_2d, "D")
    assert d_feats.dtype == torch.float32
    assert d_bin.tolist() == [[False, False, True]]
    assert int(d_feats[0, 1, 4].item()) == 365  # 2020 leap year Dec 31 -> 0-indexed 365

    # Exact ME and QE month-end dates and business_days vs brute-force Python datetime.
    def _py_holidays(yr: int) -> set[dt.date]:
        e_d = epoch + dt.timedelta(days=int(easter_sunday_days(torch.tensor(yr)).item()))
        t_d = epoch + dt.timedelta(days=int(us_thanksgiving_days(torch.tensor(yr)).item()))
        return {dt.date(yr, 1, 1), e_d - dt.timedelta(days=2), e_d, dt.date(yr, 7, 4), t_d, dt.date(yr, 12, 25)}

    for freq in ("ME", "QE"):
        days_s, secs_s, ts_ns, _ = sample_calendar_timeline(
            4,
            seq_len=16,
            history_len=4,
            freq=freq,
            start_year_range=(2020, 2024),
            rng=torch.Generator().manual_seed(3),
            device=torch.device("cpu"),
        )
        assert days_s.dtype == torch.int64 and ts_ns.dtype == torch.int64
        feats, _, _ = build_calendar_features(days_s, secs_s, freq)
        for col in range(days_s.shape[1]):
            cur_d = epoch + dt.timedelta(days=int(days_s[0, col].item()))
            next_d = cur_d + dt.timedelta(days=1)
            assert next_d.day == 1, f"{freq} must land on month-end, got {cur_d}"
            if freq == "QE":
                assert cur_d.month in (3, 6, 9, 12)
            hols = _py_holidays(cur_d.year)
            if freq == "ME":
                s_d = dt.date(cur_d.year, cur_d.month, 1)
            else:
                qm = ((cur_d.month - 1) // 3) * 3 + 1
                s_d = dt.date(cur_d.year, qm, 1)
            expected_bd = sum(
                1
                for off in range((cur_d - s_d).days + 1)
                if (s_d + dt.timedelta(days=off)).weekday() < 5
                and (s_d + dt.timedelta(days=off)) not in hols
            )
            assert int(feats[0, 1, col].item()) == expected_bd

    # int64 nanosecond overflow guard rejects dates past 2262-04-10 or before 1677-09-23.
    with pytest.raises(ValueError, match="safe int64 nanosecond"):
        days_seconds_to_timestamps_ns(
            torch.tensor([[120_000]], dtype=torch.int64),
            torch.tensor([[0]], dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="safe int64 nanosecond"):
        days_seconds_to_timestamps_ns(
            torch.tensor([[-120_000]], dtype=torch.int64),
            torch.tensor([[0]], dtype=torch.int64),
        )

    # Arbitrary-precision year-range validation prevents silent int64 wrap on extreme years.
    from aiono import CalendarProfileNode
    from aiono.processes.calendar import _days_from_civil_int

    for yr, mo, dy, expected in (
        (1677, 9, 23, -106_750),
        (1970, 1, 1, 0),
        (2262, 4, 10, 106_750),
    ):
        assert _days_from_civil_int(yr, mo, dy) == expected
        assert int(
            days_from_civil(
                torch.tensor(yr, dtype=torch.int64),
                torch.tensor(mo, dtype=torch.int64),
                torch.tensor(dy, dtype=torch.int64),
            ).item()
        ) == expected
    ok_days, _, ok_ns, _ = sample_calendar_timeline(
        4,
        seq_len=4,
        history_len=0,
        freq="D",
        start_year_range=(1678, 2261),
        rng=torch.Generator().manual_seed(0),
        device=torch.device("cpu"),
    )
    assert ok_days.shape == (4, 4) and ok_ns.dtype == torch.int64

    for bad_range in (
        (50505469855535079, 50505469855535079),
        (-50505469855535079, -50505469855535079),
        (-(10**30), 10**30),
        (2000, 50505469855535079),
        (1676, 1676),
        (2263, 2263),
    ):
        with pytest.raises(ValueError, match="safe int64 nanosecond year bounds"):
            CalendarProfileNode(seq_len=4, history_len=0, channels=1, start_year_range=bad_range)
        for bad_freq in ("D", "W", "h", "ME", "QE"):
            with pytest.raises(ValueError, match="safe int64 nanosecond year bounds"):
                sample_calendar_timeline(
                    2,
                    seq_len=4,
                    history_len=0,
                    freq=bad_freq,
                    start_year_range=bad_range,
                    rng=torch.Generator().manual_seed(0),
                    device=torch.device("cpu"),
                )


def test_calendar_profile_node_coupling_merge_crop_pool_and_guards() -> None:
    from aiono import (
        CALENDAR_ROLE_ID,
        CalendarCovariateMergeNode,
        CalendarProfileNode,
        DenseLatentView,
        HistoryCropNode,
        ProcessGraph,
        SuperBatchPool,
        SynthPipeline,
        build_calendar_features,
    )

    # 1. Verify statistically significant target coupling across ALL 5 frequency regimes.
    coupling_checks = {
        "h": (256, 48, 0),  # hour_of_day vs target variance explained across workday hours
        "D": (128, 32, 0),  # day_of_week vs target
        "W": (104, 24, 1),  # holiday_within_3d vs target
        "ME": (48, 12, 1),  # business_days vs target
        "QE": (24, 8, 1),  # business_days vs target
    }
    for freq, (seq_len, hist_len, feat_idx) in coupling_checks.items():
        node = CalendarProfileNode(
            seq_len=seq_len,
            history_len=hist_len,
            channels=2,
            freq=freq,
            start_year_range=(2010, 2020),
            emit_calendar_covariates=True,
        )
        st = node(
            ProcessState(batch_size=32, device=torch.device("cpu"), data={}, y={}, meta={}),
            rng=torch.Generator().manual_seed(101),
        )
        tgt = st.data["latent"][:, 0, hist_len:].double()  # [B, L]
        cal = st.data["calendar_covariates"][:, feat_idx, hist_len:].double()  # [B, L]
        assert st.data["calendar_covariates"].dtype == torch.float32
        assert torch.isfinite(tgt).all() and torch.isfinite(cal).all()
        # Check strong non-trivial correlation/ANOVA between calendar feature and target.
        if freq in ("h", "D"):
            # Compare group means (e.g. peak vs trough buckets) within each row!
            n_buckets = 24 if freq == "h" else 7
            f_scores: list[float] = []
            for b in range(32):
                overall = tgt[b].mean()
                ss_between = 0.0
                ss_total = float((tgt[b] - overall).square().sum().item())
                for g in range(n_buckets):
                    mask_g = cal[b].round().to(torch.int64) == g
                    if bool(mask_g.any().item()):
                        cnt = float(mask_g.sum().item())
                        ss_between += cnt * float((tgt[b, mask_g].mean() - overall).square().item())
                f_scores.append(ss_between / max(ss_total, 1e-8))
            assert sum(f_scores) / len(f_scores) > 0.25, f"{freq} R^2 too weak: {f_scores[:5]}"
        else:
            # Weekly holiday spike or monthly/quarterly business_days slope.
            corrs = []
            for b in range(32):
                x_c = cal[b] - cal[b].mean()
                y_c = tgt[b] - tgt[b].mean()
                denom = float((x_c.square().sum().sqrt() * y_c.square().sum().sqrt()).item())
                if denom > 1e-8:
                    corrs.append(abs(float((x_c * y_c).sum().item()) / denom))
            assert len(corrs) >= 8
            assert sum(corrs) / len(corrs) > 0.20, f"{freq} |corr| too weak: {corrs[:5]}"

    # 2. Full graph wiring: CalendarProfileNode + LinkedDriversNode + CalendarCovariateMergeNode
    #    + CovariateEffectsNode + HistoryCropNode + CovariateForecastNode(keep_exact_families=())
    #    + VariatePermutationView + SuperBatchPool timeline slicing parity.
    seq_len, hist_len, num_tgt = 64, 32, 2
    roles = ("genuine_driver", "independent_decoy")
    proc = ProcessGraph(
        name="CalMergeTest",
        outputs={"latent", "channel_contract"},
        graph=[
            CalendarProfileNode(
                seq_len=seq_len, history_len=hist_len, channels=num_tgt, freq="h"
            ),
            LinkedDriversNode(
                seq_len=seq_len,
                history_len=hist_len,
                roles=roles,
                families=("step", "categorical"),
                origin_frac_range=(0.5, 0.5),
            ),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=hist_len),
            HistoryCropNode(history_len=hist_len),
            CovariateForecastNode(keep_exact_families=()),
        ],
    )
    pipe = SynthPipeline(
        process=proc,
        views={"clean": ViewChain(DenseLatentView(), VariatePermutationView(share_across_views=True))},
    )
    obs = pipe(batch_size=8, device=torch.device("cpu"), batch_seed=17)["clean"]
    # Total channels = 2 targets + 2 regular covariates + 4 hourly calendar covariates = 8
    assert obs.x.shape == (8, 8, seq_len)
    assert obs.y["channel_roles"].shape == (8, 8)
    assert int((obs.y["channel_roles"] == CALENDAR_ROLE_ID).sum().item()) == 8 * 4
    tl = obs.meta["process"]["calendar_timeline"]
    assert tl["days_since_epoch"].shape == (8, seq_len)
    assert tl["timestamps_ns"].shape == (8, seq_len)
    assert tl["freq_id"].shape == (8,)

    # Zero double-application through CovariateEffectsNode (calendar indices excluded from genuine_indices).
    gen_idx = obs.meta["process"]["covariate_effects"]["genuine_indices"]
    assert gen_idx == [0]

    # do(calendar_channel) fails fast.
    with pytest.raises(ValueError, match="do\\(calendar_channel="):
        pipe(
            batch_size=8,
            device=torch.device("cpu"),
            batch_seed=17,
            interventions=(InterventionSpec(target_channel=4, mode="constant", value=12.0),),
        )

    # Periodic boundary leak check on CalendarProfileNode hourly output (causal AR(1) + real calendar -> no wrap).
    from tests.test_causality_harness import assert_no_periodic_boundary_leak

    h_node = CalendarProfileNode(
        seq_len=128, history_len=48, channels=2, freq="h", start_year_range=(2005, 2020)
    )
    h_st = h_node(
        ProcessState(batch_size=128, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(303),
    )
    assert_no_periodic_boundary_leak(h_st.data["latent"][:, :, 48:], max_expected_corr=0.35)

    # SuperBatchPool slice parity: rebuilding features from sliced calendar_timeline matches unpermuted channels bit-for-bit!
    pool = SuperBatchPool(
        pipeline=pipe, batch_size=4, pool_steps=2, device=torch.device("cpu"), seed=55, max_batches=2
    )
    for batch in pool:
        s_obs = batch["clean"]
        s_tl = s_obs.meta["process"]["calendar_timeline"]
        assert s_tl["days_since_epoch"].shape == (4, seq_len)
        rebuilt, _, _ = build_calendar_features(
            s_tl["days_since_epoch"], s_tl["seconds_of_day"], "h"
        )
        inv_perm = s_obs.view_meta("VariatePermutationView")["inv_perm"]
        unpermuted = torch.gather(
            s_obs.x, dim=1, index=inv_perm[:, :, None].expand_as(s_obs.x)
        )
        torch.testing.assert_close(unpermuted[:, 4:8, :], rebuilt, rtol=0.0, atol=0.0)

    # Confirm CovariateForecastNode(keep_exact_families=()) left all 4 calendar channels untouched!
    rebuilt_full, _, _ = build_calendar_features(
        tl["days_since_epoch"], tl["seconds_of_day"], "h"
    )
    inv_full = obs.view_meta("VariatePermutationView")["inv_perm"]
    unperm_full = torch.gather(obs.x, dim=1, index=inv_full[:, :, None].expand_as(obs.x))
    torch.testing.assert_close(unperm_full[:, 4:8, :], rebuilt_full, rtol=0.0, atol=0.0)


def test_grouped_adapter_alignment_masking_inverse_patches_and_streaming() -> None:
    from aiono import (
        build_v2_ciproto_compatible_pipeline,
        extract_grouped_supervision,
        to_grouped_forecast_batch,
    )

    # 1. Heterogeneous V_b, 3-way disjoint masks, origins 0, L-1, L, origin+horizon > L, ragged leading NaN.
    seq_len = 20
    ch_mask = torch.tensor(
        [
            [True, True, True, False],  # V_0 = 3: tgt, kf, past
            [True, False, True, True],  # V_1 = 3: tgt, past, cat_kf
            [True, True, False, False],  # V_2 = 2: tgt, kf
            [True, False, False, False],  # V_3 = 1: tgt only
        ],
        dtype=torch.bool,
    )
    tgt_mask = torch.zeros_like(ch_mask)
    tgt_mask[:, 0] = True
    kf_mask = torch.zeros_like(ch_mask)
    kf_mask[0, 1] = True
    kf_mask[1, 3] = True
    kf_mask[2, 1] = True
    bin_mask = torch.zeros_like(ch_mask)
    bin_mask[0, 1] = True
    cat_mask = torch.zeros_like(ch_mask)
    cat_mask[1, 3] = True
    origins = torch.tensor([0, 3, seq_len - 1, seq_len], dtype=torch.int64)
    fc = torch.where(kf_mask, torch.full_like(ch_mask, seq_len, dtype=torch.int64), origins[:, None].expand(4, 4))
    obs_mask = torch.ones((4, 4, seq_len), dtype=torch.bool)
    obs_mask[0, 0, 2] = False  # missing target future step
    c = ChannelContract(
        channel_mask=ch_mask,
        target_mask=tgt_mask,
        known_future_mask=kf_mask,
        is_binary=bin_mask,
        obs_mask=obs_mask,
        origin=origins,
        future_cutoff=fc,
        is_categorical=cat_mask,
    )
    x = torch.arange(4 * 4 * seq_len, dtype=torch.float32).reshape(4, 4, seq_len) * 0.1 + 1.0
    x[0, 1, :] = (torch.arange(seq_len) % 2).float()
    x[1, 3, :] = (torch.arange(seq_len) % 5).float()
    obs = Observation(x=x, y={}, meta={"process": {}}, contract=c)
    mi = ModelInput.from_observation(obs, unavailable_fill="nan")

    batch = to_grouped_forecast_batch(
        mi,
        context_len=8,
        horizon=6,
        binary_mode="declared",
        norm_scope="history",
        use_arcsinh=True,
        unavailable_fill="nan",
    )
    assert batch.x.shape == (9, 14)
    assert batch.present_mask.shape == (9, 14)
    # 3-way disjoint covering every active row.
    assert bool((batch.target_mask | batch.future_covariate_mask | batch.past_covariate_mask).all().item())
    assert not bool((batch.target_mask & batch.future_covariate_mask).any().item())
    assert not bool((batch.target_mask & batch.past_covariate_mask).any().item())
    assert not bool((batch.future_covariate_mask & batch.past_covariate_mask).any().item())
    # Row 0 (origin=0): empty context -> all context NaN, loc=0, scale=1.
    assert not bool(batch.present_mask[0, :8].any().item())
    assert torch.isnan(batch.x[0, :8]).all()
    assert float(batch.loc[0].item()) == 0.0
    assert float(batch.scale[0].item()) == 1.0
    # Group 1 (origin=3 < context_len=8): 5 leading NaN entries.
    g1_rows = batch.group_vector == 1
    assert not bool(batch.present_mask[g1_rows, :5].any().item())
    assert bool(batch.present_mask[g1_rows, 5:8].all().item())
    # Group 2 (origin=19, horizon=6): only k=0 in bounds; tail [1..5] absent.
    g2_tgt = (batch.group_vector == 2) & batch.target_mask
    assert not bool(batch.present_mask[g2_tgt, 8:].any().item())

    # Binary and categorical rows remain untouched by normalization/asinh.
    assert bool(batch.is_binary[1].item()) and not bool(batch.transformed_mask[1].item())
    assert bool(batch.is_categorical[5].item()) and not bool(batch.transformed_mask[5].item())
    assert bool(torch.all((batch.x[5, batch.present_mask[5]] >= 0.0) & (batch.x[5, batch.present_mask[5]] <= 4.0)).item())

    # reject_raw_categorical=True fails fast on unencoded categorical rows.
    with pytest.raises(ValueError, match="unencoded categorical"):
        to_grouped_forecast_batch(mi, context_len=8, horizon=6, reject_raw_categorical=True)

    # Security: ModelInput(mask_unavailable=False) MUST still be re-masked by adapter!
    mi_unmasked = ModelInput.from_observation(obs, mask_unavailable=False)
    batch_remasked = to_grouped_forecast_batch(mi_unmasked, context_len=8, horizon=6, use_arcsinh=True)
    torch.testing.assert_close(batch_remasked.x, batch.x, equal_nan=True, rtol=0.0, atol=0.0)

    # Future target value AND missingness perturbation leaves ModelInput + GroupedForecastBatch bit-exact.
    x_pert = x.clone()
    x_pert[0, 0, 0:] = -9999.0  # origin=0 -> all future
    x_pert[1, 0, 3:] = 8888.0  # origin=3
    om_pert = obs_mask.clone()
    om_pert[1, 0, 5] = False
    mi_pert = ModelInput.from_observation(
        Observation(x=x_pert, y={}, meta={"process": {}}, contract=c.replace(obs_mask=om_pert)),
        unavailable_fill="nan",
    )
    batch_pert = to_grouped_forecast_batch(mi_pert, context_len=8, horizon=6, use_arcsinh=True)
    torch.testing.assert_close(batch_pert.x, batch.x, equal_nan=True, rtol=0.0, atol=0.0)
    assert torch.equal(batch_pert.present_mask, batch.present_mask)

    # binary_mode="value_based" excludes all-missing rows and declared categoricals (even with {0,1} codes).
    x_01_cat = x.clone()
    x_01_cat[1, 3, :] = (torch.arange(seq_len) % 2).float()
    c_vb = c.replace(is_binary=torch.zeros_like(bin_mask))
    mi_vb = ModelInput.from_observation(Observation(x=x_01_cat, y={}, meta={"process": {}}, contract=c_vb), unavailable_fill="nan")
    batch_vb = to_grouped_forecast_batch(mi_vb, context_len=8, horizon=6, binary_mode="value_based")
    assert not bool(batch_vb.is_binary[0].item())  # origin=0 all-missing row NOT binary!
    assert bool(batch_vb.is_binary[1].item())  # {0, 1} non-categorical detected binary!
    assert not bool(batch_vb.is_binary[5].item())  # declared categorical NOT binary!

    # inverse_transform round-trip ([N_tgt, H] and [N_tgt, Q, H]) + extreme-value finiteness.
    raw_targets = torch.randn((4, 6), dtype=torch.float32) * 5.0
    norm_targets = torch.asinh(
        (raw_targets.double() - batch.loc[batch.target_mask, None])
        / batch.scale[batch.target_mask, None]
    ).float()
    restored = batch.inverse_transform(norm_targets, targets_only=True)
    torch.testing.assert_close(restored, raw_targets, rtol=1e-4, atol=1e-4)
    restored_q = batch.inverse_transform(norm_targets[:, None, :].expand(4, 3, 6), targets_only=True)
    assert restored_q.shape == (4, 3, 6)
    torch.testing.assert_close(restored_q[:, 1, :], raw_targets, rtol=1e-4, atol=1e-4)
    # Binary/categorical rows untouched when targets_only=False.
    pred_all = torch.full((9, 6), 1.0, dtype=torch.float32)
    inv_all = batch.inverse_transform(pred_all, targets_only=False)
    assert torch.all(inv_all[1] == 1.0)
    assert torch.all(inv_all[5] == 1.0)
    # Extreme values clamp cleanly to finite outputs (including fp16!).
    extreme = torch.full((4, 6), 1000.0, dtype=torch.float32)
    assert torch.isfinite(batch.inverse_transform(extreme, targets_only=True)).all()
    assert torch.isfinite(batch.inverse_transform(extreme.half(), targets_only=True)).all()

    # to_patches produces 100% finite [N_rows, N_patches, 2 * patch_size].
    patches = batch.to_patches(patch_size=8)
    assert patches.shape == (9, 2, 16)
    assert torch.isfinite(patches).all()

    # Supervision extraction: exact coordinates, raw obs_mask, num_valid_targets, mismatch rejection.
    sup = extract_grouped_supervision(obs, batch)
    assert sup.target_future.shape == (4, 6)
    assert sup.loss_mask.shape == (4, 6)
    assert bool(sup.loss_mask[0, 2].item()) is False  # masked missing target in group 0
    assert float(sup.target_future[0, 2].item()) == 0.0
    assert bool(sup.loss_mask[2, 0].item()) is True and not bool(sup.loss_mask[2, 1:].any().item())
    assert not bool(sup.loss_mask[3].any().item())  # origin == L -> zero valid supervision
    assert int(sup.num_valid_targets.item()) == 5 + 6 + 1 + 0
    torch.testing.assert_close(sup.target_future[1, :], x[1, 0, 3:9], rtol=0.0, atol=0.0)
    # Reject mismatched/permuted observation.
    perm_obs = VariatePermutationView(fixed_perm=torch.tensor([1, 2, 3, 0], dtype=torch.int64))(obs)
    with pytest.raises(ValueError, match="does not match"):
        extract_grouped_supervision(perm_obs, batch)

    # streaming=True fails fast on every disallowed condition and passes on strict causal chain.
    with pytest.raises(ValueError, match="norm_scope='none'"):
        to_grouped_forecast_batch(mi, context_len=8, horizon=6, streaming=True, norm_scope="history")
    with pytest.raises(ValueError, match="binary_mode='declared'"):
        to_grouped_forecast_batch(mi, context_len=8, horizon=6, streaming=True, norm_scope="none", binary_mode="value_based")
    with pytest.raises(ValueError, match="known_future_mask"):
        to_grouped_forecast_batch(mi, context_len=8, horizon=6, streaming=True, norm_scope="none")
    c_stream = c.replace(known_future_mask=torch.zeros_like(kf_mask), future_cutoff=origins[:, None].expand(4, 4))
    obs_stream = Observation(x=x, y={}, meta={"process": {}}, contract=c_stream)
    mi_hist_enc = ModelInput.from_observation(TargetEncodeCategoricalView(mode="history_only")(obs_stream))
    with pytest.raises(ValueError, match="origin-fitted"):
        to_grouped_forecast_batch(mi_hist_enc, context_len=8, horizon=6, streaming=True, norm_scope="none")
    mi_norm = ModelInput.from_observation(NormalizeView()(obs_stream))
    with pytest.raises(ValueError, match="origin-fitted"):
        to_grouped_forecast_batch(mi_norm, context_len=8, horizon=6, streaming=True, norm_scope="none")
    mi_causal_enc = ModelInput.from_observation(
        TargetEncodeCategoricalView(mode="causal_expanding")(obs_stream),
        require_streaming=True,
    )
    b_stream = to_grouped_forecast_batch(mi_causal_enc, context_len=8, horizon=6, streaming=True, norm_scope="none")
    assert b_stream.streaming is True
    assert torch.isfinite(b_stream.to_patches(patch_size=8)).all()

    # Empty active rows edge case (no crash).
    empty_c = ChannelContract(
        channel_mask=torch.zeros((2, 3), dtype=torch.bool),
        target_mask=torch.zeros((2, 3), dtype=torch.bool),
        known_future_mask=torch.zeros((2, 3), dtype=torch.bool),
        is_binary=torch.zeros((2, 3), dtype=torch.bool),
        obs_mask=torch.zeros((2, 3, 10), dtype=torch.bool),
        origin=torch.tensor([5, 5], dtype=torch.int64),
        future_cutoff=torch.zeros((2, 3), dtype=torch.int64),
    )
    empty_obs = Observation(x=torch.zeros((2, 3, 10)), y={}, meta={"process": {}}, contract=empty_c)
    empty_batch = to_grouped_forecast_batch(ModelInput.from_observation(empty_obs), context_len=4, horizon=3)
    assert empty_batch.x.shape == (0, 7)
    assert empty_batch.to_patches(4).shape == (0, 2, 8)
    empty_sup = extract_grouped_supervision(empty_obs, empty_batch)
    assert empty_sup.target_future.shape == (0, 3)
    assert int(empty_sup.num_valid_targets.item()) == 0

    # End-to-end build_v2_ciproto_compatible_pipeline (omits NormalizeView) + adapter + supervision.
    pipe = build_v2_ciproto_compatible_pipeline(
        seq_len=64,
        history_len=32,
        num_targets=3,
        freq="h",
        p_future_cut=0.5,
        target_encode_mode="causal_expanding",
    )
    out = pipe(batch_size=8, device=torch.device("cpu"), batch_seed=123)["cutoff"]
    assert not any(v.get("view") == "NormalizeView" for v in out.meta.get("views", []))
    mi_p = ModelInput.from_observation(out, unavailable_fill="nan")
    gb_p = to_grouped_forecast_batch(mi_p, context_len=32, horizon=16, use_arcsinh=True)
    sup_p = extract_grouped_supervision(out, gb_p)
    assert torch.isfinite(gb_p.to_patches(patch_size=8)).all()
    assert int(sup_p.num_valid_targets.item()) > 0


def test_round1_review_regressions_firewall_supervision_precision_packed_and_math() -> None:
    from aiono import (
        ALL_COVARIATE_ROLES,
        CALENDAR_ROLE_ID,
        CalendarCovariateMergeNode,
        CalendarProfileNode,
        DenseLatentView,
        ECGLeadsView,
        HistoryCropNode,
        ProcessGraph,
        Seq,
        SynthPipeline,
        build_v2_ciproto_compatible_pipeline,
        civil_from_days,
        days_from_civil,
        extract_grouped_supervision,
        to_grouped_forecast_batch,
    )

    # 1. C1/H1/Neon H1: sticky firewall propagation across standalone views, disabled early-returns, ECGLeadsView, ViewChain.
    c_fw = _make_contract(2, 2, 12, target_cols=(0,), known_future_cols=(), cat_cols=(1,), origin=8)
    x_fw = torch.stack(
        [
            torch.linspace(1.0, 12.0, 12)[None, :].expand(2, 12),
            (torch.arange(12) % 3)[None, :].expand(2, 12).float(),
        ],
        dim=1,
    )
    obs_fw = Observation(
        x=x_fw,
        y={},
        meta={"process": {"sample_rate_hz": 1.0, "enabled": {"off": torch.zeros(2, dtype=torch.bool)}}},
        contract=c_fw,
    )
    for upstream in (TargetEncodeCategoricalView(mode="history_only"), NormalizeView()):
        up_obs = upstream(obs_fw)
        for downstream in (
            LinearTrendView(seq_len=12, slope=0.0, intercept=0.0),
            SineWaveView(seq_len=12, amplitude=0.0, frequency_hz=0.1, phase=0.0, offset=0.0),
            GaussianNoiseView(noise_std=0.1, enabled_key="off"),
            ECGLeadsView(A0=torch.eye(2), jitter_std=0.0, max_delay=0, causal_only=True),
            ViewChain(LinearTrendView(seq_len=12, slope=0.0, intercept=0.0)),
        ):
            out_d = downstream(up_obs)
            mi_d = ModelInput.from_observation(out_d)
            assert mi_d.has_origin_fitted_transform is True, f"{upstream.__class__.__name__}->{downstream.__class__.__name__}"
            with pytest.raises(ValueError, match="origin-fitted"):
                ModelInput.from_observation(out_d, require_streaming=True)

    # Codex M1: require_streaming=True with mask_unavailable=False fails fast.
    c_str = _make_contract(2, 2, 12, target_cols=(0,), known_future_cols=(), origin=6)
    obs_str = Observation(x=x_fw.clone(), y={}, meta={"process": {}}, contract=c_str)
    with pytest.raises(ValueError, match="mask_unavailable=True"):
        ModelInput.from_observation(obs_str, require_streaming=True, mask_unavailable=False)

    # 2. Codex H1/Claude M1: supervision rejects target-to-target and batch-row swaps even with identical histories/masks.
    x_sw = torch.zeros((2, 2, 8), dtype=torch.float32)
    x_sw[0, 0, 4:] = 55.0
    x_sw[0, 1, 4:] = 88.0
    x_sw[1, 0, 4:] = 11.0
    x_sw[1, 1, 4:] = 22.0
    c_sw = _make_contract(2, 2, 8, target_cols=(0, 1), origin=4)
    obs_sw = Observation(x=x_sw, y={}, meta={"process": {}}, contract=c_sw)
    gb_sw = to_grouped_forecast_batch(
        ModelInput.from_observation(obs_sw, unavailable_fill="nan"),
        context_len=4,
        horizon=4,
    )
    obs_tgt_swapped = VariatePermutationView(fixed_perm=torch.tensor([1, 0], dtype=torch.int64))(obs_sw)
    with pytest.raises(ValueError, match="alignment_token"):
        extract_grouped_supervision(obs_tgt_swapped, gb_sw)
    obs_row_swapped = obs_sw.slice_batch(torch.tensor([1, 0], dtype=torch.int64))
    with pytest.raises(ValueError, match="alignment_token"):
        extract_grouped_supervision(obs_row_swapped, gb_sw)

    # 3. Codex H2/Claude H3/Neon M3 + Codex M2 + Neon L7: forward & inverse precision/saturation + guards.
    c_pr = _make_contract(3, 1, 10, target_cols=(0,), origin=4)
    x_pr = torch.tensor(
        [
            [[0.0, 10.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            [[0.0, 1.0e6, 0.0, 1.0e6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            [[5000.0, 5100.0, 4950.0, 5050.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    gb_pr = to_grouped_forecast_batch(
        ModelInput.from_observation(Observation(x=x_pr, y={}, meta={"process": {}}, contract=c_pr)),
        context_len=4,
        horizon=4,
        use_arcsinh=True,
    )
    with pytest.raises(ValueError, match="norm_scope='none'"):
        to_grouped_forecast_batch(
            ModelInput.from_observation(Observation(x=x_pr, y={}, meta={"process": {}}, contract=c_pr)),
            context_len=4,
            horizon=4,
            norm_scope="none",
            use_arcsinh=True,
        )
    ext_pred = torch.full((3, 4), 1000.0, dtype=torch.float32)
    assert torch.isfinite(gb_pr.inverse_transform(ext_pred)).all()
    assert torch.isfinite(gb_pr.inverse_transform(ext_pred.half())).all()
    # NaN preserved in inverse_transform.
    nan_pred = torch.zeros((3, 4), dtype=torch.float32)
    nan_pred[2, 1] = float("nan")
    inv_nan = gb_pr.inverse_transform(nan_pred.bfloat16())
    assert inv_nan.dtype == torch.float32
    assert torch.isnan(inv_nan[2, 1])
    assert abs(float(inv_nan[2, 0].item()) - float(gb_pr.loc[2].item())) < 1e-3

    # Forward fp16 outlier promotes to fp32 (no fabricated 0.0 with present_mask=True in to_patches).
    c_ov = _make_contract(1, 1, 6, target_cols=(), known_future_cols=(0,), origin=2)
    x_ov = torch.tensor([[[0.0, 0.001, 100.0, 0.0, 0.0, 0.0]]], dtype=torch.float16)
    gb_ov = to_grouped_forecast_batch(
        ModelInput.from_observation(Observation(x=x_ov, y={}, meta={"process": {}}, contract=c_ov)),
        context_len=2,
        horizon=4,
    )
    assert gb_ov.x.dtype == torch.float32
    assert torch.isfinite(gb_ov.x[gb_ov.present_mask]).all()
    assert float(gb_ov.x[0, 2].item()) > 1000.0

    # 4. Codex H3 + Codex M3/Claude M3/Neon H2: PackedMixtureNode preserves calendar exemption AND HistoryCropNode crops nested timelines.
    seq_len_p, hist_len_p = 16, 32
    fam_d = Seq(
        [
            CalendarProfileNode(
                seq_len=seq_len_p, history_len=hist_len_p, channels=2, freq="D", pad_to_max_channels=True
            ),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=hist_len_p),
        ]
    )
    fam_h = Seq(
        [
            CalendarProfileNode(
                seq_len=seq_len_p, history_len=hist_len_p, channels=2, freq="h", pad_to_max_channels=True
            ),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=hist_len_p),
        ]
    )
    pm_proc = ProcessGraph(
        name="PackedCalTest",
        outputs={"latent", "channel_contract"},
        graph=[
            PackedMixtureNode(
                families={"daily": fam_d, "hourly": fam_h},
                output_keys={"latent", "channel_contract"},
                history_len=hist_len_p,
            ),
            HistoryCropNode(history_len=hist_len_p),
        ],
    )
    st_pre_fc = pm_proc.graph(
        ProcessState(batch_size=8, device=torch.device("cpu"), data={}, y={}, meta={"_rng_owned_by_graph": True}),
        rng=torch.Generator().manual_seed(77),
    )
    assert "_covariate_exempt_always_mask" in st_pre_fc.data
    pm_entry = st_pre_fc.meta["packed_mixtures"]["family_id"]["family_meta"]
    for f_name, f_payload in pm_entry.items():
        tl_f = f_payload["calendar_timeline"]
        assert tl_f["days_since_epoch"].shape[1] == seq_len_p, f"{f_name} timeline not cropped!"
        assert tl_f["timestamps_ns"].shape[1] == seq_len_p
    fc_node = CovariateForecastNode(keep_exact_families=())
    st_post_fc = fc_node(
        ProcessState(
            batch_size=8,
            device=torch.device("cpu"),
            data=dict(st_pre_fc.data),
            y=dict(st_pre_fc.y),
            meta=dict(st_pre_fc.meta),
        ),
        rng=torch.Generator().manual_seed(88),
    )
    # Calendar columns [2:6] must be 0.0 diff even with keep_exact_families=().
    torch.testing.assert_close(
        st_post_fc.data["latent"][:, 2:6, :], st_pre_fc.data["latent"][:, 2:6, :], rtol=0.0, atol=0.0
    )

    # 5. Claude H2 + Codex M5/M4 + Claude M4: CovariateDriversNode -> CalendarCovariateMergeNode preserves cat_max_classes=20 & 6-entry role_vocab.
    cd_proc = ProcessGraph(
        name="CovDrvCalTest",
        outputs={"latent", "channel_contract"},
        graph=[
            CalendarProfileNode(seq_len=32, history_len=16, channels=1, freq="D"),
            CovariateDriversNode(
                seq_len=32,
                history_len=16,
                num_covariates=1,
                families=("categorical",),
                channel_families=("categorical",),
                cat_num_classes_range=(18, 20),
                cat_unseen_prob=1.0,
            ),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=16, edge_prob=1.0, min_lag=0, max_lag=0, enable_lead=False),
            HistoryCropNode(history_len=16),
        ],
    )
    cd_pipe = SynthPipeline(process=cd_proc, views={"clean": DenseLatentView()})
    cd_obs = cd_pipe(batch_size=16, device=torch.device("cpu"), batch_seed=9)["clean"]
    assert cd_obs.meta["process"]["covariate_roles"]["role_vocab"] == list(ALL_COVARIATE_ROLES)
    assert len(ALL_COVARIATE_ROLES) == 6 and ALL_COVARIATE_ROLES[CALENDAR_ROLE_ID] == "calendar_known_future"
    assert "covariate_roles" in cd_obs.y
    assert int((cd_obs.y["covariate_roles"][:, 1:] == CALENDAR_ROLE_ID).sum().item()) == 16 * 3
    # Confirm CovariateEffectsNode retained cat_max_classes=20 (codes > 12 produce distinct non-zero effects).
    assert bool((cd_obs.x[:, 1, :] > 12.0).any().item())
    # Missing cat_max_classes without driver metadata fails fast instead of ordinal leakage.
    with pytest.raises(ValueError, match="cat_max_classes"):
        eff_strict = CovariateEffectsNode(history_len=16, edge_prob=1.0)
        eff_strict(
            ProcessState(
                batch_size=4,
                device=torch.device("cpu"),
                data={
                    "latent": torch.zeros((4, 1, 32)),
                    "channel_contract": _make_contract(4, 1, 32, target_cols=(0,), origin=24),
                    "covariates": torch.full((4, 1, 32), 3.0),
                    "covariate_contract": _make_contract(4, 1, 32, target_cols=(), cat_cols=(0,), origin=24),
                },
                y={},
                meta={},
            ),
            rng=torch.Generator().manual_seed(1),
        )

    # 6. Codex M6: multi-target history_only and causal_expanding match at t == origin under staggered missingness.
    x_mt2 = torch.tensor(
        [
            [
                [1.0, 3.0, 5.0, 99.0, 99.0],
                [10.0, 20.0, 30.0, 99.0, 99.0],
                [0.0, 1.0, 0.0, 0.0, 2.0],
            ]
        ],
        dtype=torch.float32,
    )
    om_mt2 = torch.ones((1, 3, 5), dtype=torch.bool)
    om_mt2[0, 1, 1] = False  # staggered missingness on target 1
    c_mt2 = _make_contract(1, 3, 5, target_cols=(0, 1), known_future_cols=(2,), cat_cols=(2,), origin=3).replace(
        obs_mask=om_mt2
    )
    obs_mt2 = Observation(x=x_mt2, y={}, meta={"process": {}}, contract=c_mt2)
    h_mt2 = TargetEncodeCategoricalView(prior_weight=2.0, mode="history_only")(obs_mt2)
    e_mt2 = TargetEncodeCategoricalView(prior_weight=2.0, mode="causal_expanding")(obs_mt2)
    torch.testing.assert_close(h_mt2.x[0, 2, 3:], e_mt2.x[0, 2, 3:], rtol=1e-6, atol=1e-6)
    assert float(h_mt2.x[0, 2, 4].item()) == 0.0  # unseen category == standardized global mean 0.0

    # 7. Neon M6: unmasked NaN preserved + seq_len==0 safe + Codex L3 pooled encoded_channel_counts.
    x_nan = x_mt2.clone()
    x_nan[0, 2, 1] = float("nan")  # obs_mask=True on cat channel!
    obs_nan = Observation(x=x_nan, y={}, meta={"process": {}}, contract=c_mt2)
    out_nan = TargetEncodeCategoricalView(mode="causal_expanding")(obs_nan)
    assert torch.isnan(out_nan.x[0, 2, 1])

    empty_t = Observation(
        x=torch.empty((2, 2, 0)),
        y={},
        meta={"process": {}},
        contract=_make_contract(2, 2, 0, target_cols=(0,), cat_cols=(1,), origin=0),
    )
    assert TargetEncodeCategoricalView(mode="causal_expanding")(empty_t).x.shape == (2, 2, 0)

    c_pool = _make_contract(8, 2, 8, target_cols=(0,), cat_cols=(1,), origin=4)
    obs_pool = TargetEncodeCategoricalView(mode="causal_expanding")(
        Observation(x=torch.randn((8, 2, 8)), y={}, meta={"process": {}}, contract=c_pool)
    )
    assert obs_pool.meta["num_encoded_channels"] == 8
    assert obs_pool.slice_batch(slice(0, 2)).meta["num_encoded_channels"] == 2

    # 8. Codex L1 (fp32 sanitizer boundary), Codex L2/Claude L5 (negative years), Claude M2 (binary indirect_cause).
    bad_f32_codes, bad_f32_valid = sanitize_category_codes(
        torch.tensor([33_554_440.0], dtype=torch.float32), max_valid_code=33_554_438
    )
    assert bad_f32_codes.tolist() == [33_554_439]
    assert bad_f32_valid.tolist() == [False]

    neg_d = days_from_civil(torch.tensor(-400), torch.tensor(3), torch.tensor(1))
    ny, nm, nd = civil_from_days(neg_d)
    assert (int(ny.item()), int(nm.item()), int(nd.item())) == (-400, 3, 1)

    # Binary indirect_cause remains allowed (matching main & random sampling).
    ld_bin_ind = LinkedDriversNode(
        seq_len=32,
        history_len=16,
        roles=("genuine_driver", "indirect_cause"),
        families=("gauss", "promo"),
        channel_families=("gauss", "promo"),
    )
    assert ld_bin_ind.channel_families == ("gauss", "promo")

    # 9. Neon L11: daily padded calendar pipeline end-to-end + multi-target causal_expanding sweep.
    pipe_d_pad = build_v2_ciproto_compatible_pipeline(
        seq_len=48,
        history_len=24,
        num_targets=2,
        freq="D",
        pad_calendar_channels=True,
        p_future_cut=0.5,
        target_encode_mode="causal_expanding",
    )
    obs_dp = pipe_d_pad(batch_size=4, device=torch.device("cpu"), batch_seed=12)["cutoff"]
    gb_dp = to_grouped_forecast_batch(
        ModelInput.from_observation(obs_dp, unavailable_fill="nan"),
        context_len=24,
        horizon=12,
    )
    assert torch.isfinite(gb_dp.to_patches(patch_size=8)).all()
    assert int(extract_grouped_supervision(obs_dp, gb_dp).num_valid_targets.item()) > 0
    assert_causal_operator(
        lambda sig, _rng: TargetEncodeCategoricalView(mode="causal_expanding")(
            Observation(
                x=torch.cat(
                    [
                        sig[:, :2, :],
                        torch.remainder(torch.round(sig[:, 2:3, :]), 4.0).abs(),
                    ],
                    dim=1,
                ),
                y={},
                meta={"process": {}},
                contract=_make_contract(2, 3, 16, target_cols=(0, 1), cat_cols=(2,), origin=16),
            )
        ).x[:, 2:3, :],
        torch.randn((2, 3, 16), generator=torch.Generator().manual_seed(91)),
        origins=(1, 5, 11, 15),
    )


def test_round2_review_regressions_tokens_packed_keys_roles_and_stability() -> None:
    from aiono import (
        ALL_COVARIATE_ROLES,
        CalendarCovariateMergeNode,
        CalendarProfileNode,
        DenseLatentView,
        HistoryCropNode,
        ProcessGraph,
        Seq,
        SynthPipeline,
        build_v2_ciproto_compatible_pipeline,
        extract_grouped_supervision,
        to_grouped_forecast_batch,
    )

    # 1. Codex R2 H1 + Claude R2 M2/L1: alignment_token required in supervision, preserved across order-preserving views.
    c_tok = _make_contract(2, 3, 10, target_cols=(0,), known_future_cols=(1,), cat_cols=(2,), origin=6)
    x_tok = torch.stack(
        [
            torch.tensor(
                [
                    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.0, 10.0, 11.0, 12.0],
                    [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 13.0, 14.0, 15.0, 16.0],
                ]
            ),
            torch.linspace(0.0, 1.0, 10)[None, :].expand(2, 10),
            (torch.arange(10) % 3)[None, :].expand(2, 10).float(),
        ],
        dim=1,
    )
    raw_obs = Observation(x=x_tok, y={}, meta={"process": {}}, contract=c_tok)
    enc_obs = TargetEncodeCategoricalView(mode="causal_expanding")(raw_obs)
    norm_obs = NormalizeView()(enc_obs)
    assert enc_obs.alignment_token == raw_obs.alignment_token
    assert norm_obs.alignment_token == raw_obs.alignment_token
    mi_norm = ModelInput.from_observation(norm_obs, unavailable_fill="nan")
    gb_norm = to_grouped_forecast_batch(mi_norm, context_len=6, horizon=4, norm_scope="none")
    sup_raw = extract_grouped_supervision(raw_obs, gb_norm)
    assert abs(float(sup_raw.target_future[0, 0].item()) - 9.0) < 1e-6

    # Direct ModelInput(...) without alignment_token works for inference, rejected for supervision.
    mi_notok = ModelInput(
        x=mi_norm.x,
        contract=mi_norm.contract,
        available_mask=mi_norm.available_mask,
    )
    gb_notok = to_grouped_forecast_batch(mi_notok, context_len=6, horizon=4, norm_scope="none")
    with pytest.raises(ValueError, match="source_alignment_token"):
        extract_grouped_supervision(raw_obs, gb_notok)

    # Permuting channels mints a fresh token and rejects raw_obs.
    perm_obs = VariatePermutationView(fixed_perm=torch.tensor([2, 0, 1], dtype=torch.int64))(enc_obs)
    assert perm_obs.alignment_token != raw_obs.alignment_token
    gb_perm = to_grouped_forecast_batch(
        ModelInput.from_observation(perm_obs, unavailable_fill="nan"), context_len=6, horizon=4
    )
    with pytest.raises(ValueError, match="alignment_token"):
        extract_grouped_supervision(raw_obs, gb_perm)
    assert int(extract_grouped_supervision(perm_obs, gb_perm).num_valid_targets.item()) > 0

    # 2. Codex R2 H2 + Claude R2 M1 + Neon R2 L1 + Claude R2 L2:
    #    PackedMixtureNode with custom output_key="combined" and real origin < L forecast suffix!
    seq_len_p, hist_len_p = 32, 32
    fam_d = Seq(
        [
            CalendarProfileNode(
                seq_len=seq_len_p, history_len=hist_len_p, channels=2, freq="D", pad_to_max_channels=True
            ),
            LinkedDriversNode(seq_len=seq_len_p, history_len=hist_len_p, roles=("genuine_driver",)),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=hist_len_p, out_key="combined"),
        ]
    )
    fam_h = Seq(
        [
            CalendarProfileNode(
                seq_len=seq_len_p, history_len=hist_len_p, channels=2, freq="h", pad_to_max_channels=True
            ),
            LinkedDriversNode(seq_len=seq_len_p, history_len=hist_len_p, roles=("genuine_driver",)),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=hist_len_p, out_key="combined"),
        ]
    )
    pm_comb = Seq(
        [
            PackedMixtureNode(
                families={"daily": fam_d, "hourly": fam_h},
                output_keys={"combined", "channel_contract"},
                history_len=hist_len_p,
            ),
            HistoryCropNode(history_len=hist_len_p, in_key="combined", out_key="combined"),
        ]
    )
    st_comb = pm_comb(
        ProcessState(batch_size=8, device=torch.device("cpu"), data={}, y={}, meta={"_rng_owned_by_graph": True}),
        rng=torch.Generator().manual_seed(101),
    )
    # Confirm non-trivial future suffix exists (origin < L) so forecast perturbation actually tests exemption!
    assert bool((st_comb.data["channel_contract"].origin < seq_len_p).any().item())
    st_comb_fc = CovariateForecastNode(in_key="combined", out_key="combined", keep_exact_families=())(
        ProcessState(
            batch_size=8,
            device=torch.device("cpu"),
            data=dict(st_comb.data),
            y=dict(st_comb.y),
            meta=dict(st_comb.meta),
        ),
        rng=torch.Generator().manual_seed(102),
    )
    # Calendar channels are [3:7] (2 targets + 1 driver + 4 padded calendar channels).
    torch.testing.assert_close(
        st_comb_fc.data["combined"][:, 3:7, :],
        st_comb.data["combined"][:, 3:7, :],
        rtol=0.0,
        atol=0.0,
    )

    # Packing calendar covariates before CovariateEffectsNode fails fast instead of dropping _covariate_link_state.
    fam_pre = Seq(
        [
            CalendarProfileNode(seq_len=16, history_len=16, channels=2, freq="D"),
            LinkedDriversNode(seq_len=16, history_len=16, roles=("genuine_driver",)),
            CalendarCovariateMergeNode(),
        ]
    )
    with pytest.raises(ValueError, match="link state"):
        PackedMixtureNode(
            families={"a": fam_pre},
            output_keys={"latent", "channel_contract", "covariates", "covariate_contract"},
            history_len=16,
        )(
            ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={"_rng_owned_by_graph": True}),
            rng=torch.Generator().manual_seed(103),
        )

    # 3. Codex R2 M1 + Claude R2 L3: categorical contract is authoritative in CovariateEffectsNode.
    base_state = lambda fam_names, has_max: ProcessState(  # noqa: E731
        batch_size=4,
        device=torch.device("cpu"),
        data={
            "latent": torch.zeros((4, 1, 32)),
            "channel_contract": _make_contract(4, 1, 32, target_cols=(0,), origin=24),
            "covariates": torch.full((4, 1, 32), 15.0),
            "covariate_contract": _make_contract(4, 1, 32, target_cols=(), cat_cols=(0,), origin=24),
            "_covariate_link_state": {
                "roles": ["genuine_driver"],
                "role_ids": torch.zeros((4, 1), dtype=torch.int64),
                "driver_family_names": fam_names,
                "driver_family_ids": torch.zeros((4, 1), dtype=torch.int64),
                "exact_mask": torch.zeros((4, 1), dtype=torch.bool),
                "genuine_indices": [0],
                "proxy_indices": [],
                "consequence_indices": [],
                "indirect_indices": [],
                "decoy_indices": [],
                "calendar_indices": [],
                "confounder_u": None,
                "proxy_target_weights": None,
                "indirect_specs": [],
                "indirect_max_lag": 0,
                "intermediate_base": {},
                "consequence_base": None,
                "consequence_lags": None,
                "consequence_weights": None,
                "consequence_max_lag": 0,
                **({"cat_max_classes": 20} if has_max else {}),
            },
        },
        y={},
        meta={},
    )
    with pytest.raises(ValueError, match="cat_max_classes"):
        CovariateEffectsNode(history_len=16, edge_prob=1.0)(
            base_state(["categorical"], False), rng=torch.Generator().manual_seed(1)
        )
    with pytest.raises(ValueError, match="omits 'categorical'"):
        CovariateEffectsNode(history_len=16, edge_prob=1.0)(
            base_state(["step"], True), rng=torch.Generator().manual_seed(1)
        )
    # Distinct non-zero effects for code 15 vs code 16, and 0.0 for unknown bucket 21 (cat_max_classes=20).
    def _run_code(val: float) -> torch.Tensor:
        st_c = base_state(["categorical"], True)
        st_c.data["covariates"] = torch.full((4, 1, 32), val)
        out_c = CovariateEffectsNode(
            history_len=16, modes=("additive_shift",), edge_prob=1.0, min_lag=0, max_lag=0, enable_lead=False
        )(st_c, rng=torch.Generator().manual_seed(5))
        return out_c.data["latent"][:, 0, :]

    eff_15 = _run_code(15.0)
    eff_16 = _run_code(16.0)
    eff_unk = _run_code(21.0)
    assert bool((eff_15.abs() > 0.0).any().item())
    assert not torch.equal(eff_15, eff_16)
    torch.testing.assert_close(eff_unk, torch.zeros_like(eff_unk), rtol=0.0, atol=0.0)

    # 4. Codex R2 M2: emit_role_label=False respected across packed calendar + ordinary families.
    fam_no_lbl_cal = Seq(
        [
            CalendarProfileNode(seq_len=16, history_len=24, channels=1, freq="D"),
            LinkedDriversNode(seq_len=16, history_len=24, roles=("genuine_driver",), emit_role_label=False),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=24),
        ]
    )
    fam_no_lbl_reg = Seq(
        [
            CalendarProfileNode(seq_len=16, history_len=24, channels=1, freq="D"),
            LinkedDriversNode(
                seq_len=16,
                history_len=24,
                roles=("genuine_driver", "genuine_driver", "genuine_driver", "genuine_driver"),
                emit_role_label=False,
            ),
            CovariateEffectsNode(history_len=24),
        ]
    )
    st_nl = PackedMixtureNode(
        families={"cal": fam_no_lbl_cal, "reg": fam_no_lbl_reg},
        output_keys={"latent", "channel_contract"},
        history_len=24,
    )(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={"_rng_owned_by_graph": True}),
        rng=torch.Generator().manual_seed(111),
    )
    assert "covariate_roles" not in st_nl.y

    # Standalone CovariateDriversNode + CalendarCovariateMergeNode retains driver_family_names/ids.
    sd_proc = ProcessGraph(
        name="StandaloneRoles",
        outputs={"latent", "channel_contract"},
        graph=[
            CalendarProfileNode(seq_len=16, history_len=24, channels=1, freq="D"),
            CovariateDriversNode(seq_len=16, history_len=24, num_covariates=1, families=("step",)),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=24),
            HistoryCropNode(history_len=24),
        ],
    )
    sd_obs = SynthPipeline(process=sd_proc, views={"clean": DenseLatentView()})(
        batch_size=4, device=torch.device("cpu"), batch_seed=14
    )["clean"]
    sd_roles = sd_obs.meta["process"]["covariate_roles"]
    assert sd_roles["role_vocab"] == list(ALL_COVARIATE_ROLES)
    assert "driver_family_names" in sd_roles and "driver_family_ids" in sd_roles

    # 5. Codex R2 M3: high-offset float64 multi-target origin equivalence & effective_global_mean.
    base_hi = 1.0e16
    x_hi = torch.tensor(
        [
            [
                [base_hi, base_hi + 2.0, base_hi + 8.0, base_hi + 50.0],
                [base_hi, base_hi + 2.0, base_hi + 8.0, base_hi + 90.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        ],
        dtype=torch.float64,
    )
    c_hi = _make_contract(1, 3, 4, target_cols=(0, 1), known_future_cols=(2,), cat_cols=(2,), origin=3)
    obs_hi = Observation(x=x_hi, y={}, meta={"process": {}}, contract=c_hi)
    h_hi = TargetEncodeCategoricalView(mode="history_only")(obs_hi)
    e_hi = TargetEncodeCategoricalView(mode="causal_expanding")(obs_hi)
    torch.testing.assert_close(h_hi.x[0, 2, 3], e_hi.x[0, 2, 3], rtol=0.0, atol=1e-12)
    assert float(h_hi.meta["samples"]["effective_global_mean"][0].item()) == 0.0

    # 6. Codex R2 L1 + Claude R2 L4: extreme finite float64 stats & empty normalized dtype promotion.
    x_ext64 = torch.tensor([[[1.0e308, 9.0e307, 0.0, 0.0]]], dtype=torch.float64)
    c_ext64 = _make_contract(1, 1, 4, target_cols=(0,), origin=2)
    gb_ext64 = to_grouped_forecast_batch(
        ModelInput.from_observation(Observation(x=x_ext64, y={}, meta={"process": {}}, contract=c_ext64)),
        context_len=2,
        horizon=2,
    )
    assert torch.isfinite(gb_ext64.loc).all() and torch.isfinite(gb_ext64.scale).all()
    assert torch.isfinite(gb_ext64.x[gb_ext64.present_mask]).all()
    assert torch.isfinite(gb_ext64.inverse_transform(torch.zeros((1, 2), dtype=torch.float64))).all()

    c_empty = _make_contract(1, 1, 4, target_cols=(0,), origin=2).replace(
        channel_mask=torch.zeros((1, 1), dtype=torch.bool),
        target_mask=torch.zeros((1, 1), dtype=torch.bool),
    )
    obs_empty16 = Observation(x=torch.zeros((1, 1, 4), dtype=torch.float16), y={}, meta={"process": {}}, contract=c_empty)
    mi_empty16 = ModelInput.from_observation(obs_empty16)
    assert to_grouped_forecast_batch(mi_empty16, context_len=2, horizon=2, norm_scope="history").x.dtype == torch.float32
    assert to_grouped_forecast_batch(mi_empty16, context_len=2, horizon=2, norm_scope="none").x.dtype == torch.float16

    # Smoke-check v2 preset remains green under new alignment & role checks.
    obs_v2 = build_v2_ciproto_compatible_pipeline(
        seq_len=32, history_len=24, num_targets=2, freq="D", target_encode_mode="causal_expanding"
    )(batch_size=4, device=torch.device("cpu"), batch_seed=15)["clean"]
    gb_v2 = to_grouped_forecast_batch(
        ModelInput.from_observation(obs_v2, unavailable_fill="nan"), context_len=16, horizon=8
    )
    assert int(extract_grouped_supervision(obs_v2, gb_v2).num_valid_targets.item()) > 0


def test_round3_review_regressions_custom_keys_mixed_splits_and_missing_roles_meta() -> None:
    from aiono import CalendarCovariateMergeNode, CalendarProfileNode, Seq

    # 1. Codex R3 M1 / Claude R3 L1: CovariateEffectsNode(out_key="covariates") AND heterogeneous
    #    target/covariate splits summing to equal combined width (1+6 == 2+5 == 7).
    fam_ow = Seq(
        [
            CalendarProfileNode(seq_len=16, history_len=24, channels=1, freq="D", pad_to_max_channels=True),
            LinkedDriversNode(seq_len=16, history_len=24, roles=("genuine_driver",)),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=24, out_key="covariates"),
        ]
    )
    st_ow = PackedMixtureNode(
        families={"ow": fam_ow},
        output_keys={"covariates", "channel_contract"},
        history_len=24,
    )(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={"_rng_owned_by_graph": True}),
        rng=torch.Generator().manual_seed(201),
    )
    assert st_ow.data["covariates"].shape[1] == 6
    assert st_ow.data["_covariate_exempt_always_mask"].shape[1] == 6

    fam_1_5 = Seq(
        [
            CalendarProfileNode(seq_len=16, history_len=24, channels=1, freq="D", pad_to_max_channels=True),
            LinkedDriversNode(
                seq_len=16, history_len=24, roles=("genuine_driver", "genuine_driver"), emit_role_label=False
            ),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=24, out_key="combined"),
        ]
    )
    fam_2_4 = Seq(
        [
            CalendarProfileNode(seq_len=16, history_len=24, channels=2, freq="D", pad_to_max_channels=True),
            LinkedDriversNode(seq_len=16, history_len=24, roles=("genuine_driver",), emit_role_label=False),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=24, out_key="combined"),
        ]
    )
    st_het = PackedMixtureNode(
        families={"a": fam_1_5, "b": fam_2_4},
        output_keys={"combined", "channel_contract"},
        history_len=24,
    )(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={"_rng_owned_by_graph": True}),
        rng=torch.Generator().manual_seed(202),
    )
    assert st_het.data["combined"].shape[1] == 7
    assert st_het.data["_covariate_exempt_always_mask"].shape[1] == 7

    # 2. Codex R3 (Claude M1) / Claude R3 L2: custom covariate_key / link_state_key before effects still rejected.
    fam_custom = Seq(
        [
            CalendarProfileNode(seq_len=16, history_len=24, channels=2, freq="D"),
            LinkedDriversNode(
                seq_len=16, history_len=24, roles=("genuine_driver",), out_key="drivers", link_state_key="links"
            ),
            CalendarCovariateMergeNode(covariate_key="drivers", link_state_key="links"),
        ]
    )
    with pytest.raises(ValueError, match="custom covariate_key"):
        PackedMixtureNode(
            families={"c": fam_custom},
            output_keys={"latent", "channel_contract", "drivers", "covariate_contract"},
            history_len=24,
        )(
            ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={"_rng_owned_by_graph": True}),
            rng=torch.Generator().manual_seed(203),
        )

    # 3. Codex R3 M2 / Claude R3 L3 / Codex R4: raw_link present with absent covariate_roles meta preserves
    #    non-zero roles (e.g. independent_decoy=4) and emit_role_label=False.
    st_mid = Seq(
        [
            CalendarProfileNode(seq_len=16, history_len=24, channels=1, freq="D"),
            LinkedDriversNode(
                seq_len=16,
                history_len=24,
                roles=("genuine_driver", "independent_decoy"),
                emit_role_label=False,
            ),
        ]
    )(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={"_rng_owned_by_graph": True}),
        rng=torch.Generator().manual_seed(204),
    )
    st_mid.meta.pop("covariate_roles", None)
    st_merged = CalendarCovariateMergeNode()(st_mid, rng=torch.Generator().manual_seed(205))
    assert "driver_family_names" in st_merged.meta["covariate_roles"]
    assert "driver_family_ids" in st_merged.meta["covariate_roles"]
    assert st_merged.meta["covariate_roles"]["role_ids"][0].tolist() == [0, 4, 5, 5, 5]
    assert "covariate_roles" not in st_merged.y

    # 4. Codex R4: target-only custom output allowed; pre-effect covariates exported under 'latent' rejected.
    fam_tgt_only = Seq(
        [
            CalendarProfileNode(seq_len=16, history_len=24, channels=1, freq="D", out_key="targets", contract_key="channel_contract"),
            LinkedDriversNode(
                seq_len=16,
                history_len=24,
                roles=("genuine_driver",),
                target_key="targets",
                target_contract_key="channel_contract",
                out_key="drivers",
                contract_out_key="covariate_contract",
                link_state_key="links",
            ),
            CalendarCovariateMergeNode(covariate_key="drivers", covariate_contract_key="covariate_contract", link_state_key="links"),
        ]
    )
    st_tgt_only = PackedMixtureNode(
        families={"t": fam_tgt_only}, output_keys={"targets", "channel_contract"}, history_len=24
    )(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={"_rng_owned_by_graph": True}),
        rng=torch.Generator().manual_seed(206),
    )
    assert st_tgt_only.data["targets"].shape == (4, 1, 40)

    fam_cov_as_latent = Seq(
        [
            CalendarProfileNode(seq_len=16, history_len=24, channels=1, freq="D", out_key="targets", contract_key="target_contract"),
            LinkedDriversNode(
                seq_len=16,
                history_len=24,
                roles=("genuine_driver",),
                target_key="targets",
                target_contract_key="target_contract",
                out_key="latent",
                contract_out_key="channel_contract",
                link_state_key="links",
            ),
            CalendarCovariateMergeNode(covariate_key="latent", covariate_contract_key="channel_contract", link_state_key="links"),
        ]
    )
    with pytest.raises(ValueError, match="custom covariate_key"):
        PackedMixtureNode(
            families={"l": fam_cov_as_latent}, output_keys={"latent", "channel_contract"}, history_len=24
        )(
            ProcessState(
                batch_size=4,
                device=torch.device("cpu"),
                data={},
                y={},
                meta={"_rng_owned_by_graph": True, "covariate_effects": {"inherited": True}},
            ),
            rng=torch.Generator().manual_seed(207),
        )



