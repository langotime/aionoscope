from __future__ import annotations

import math
import types
from unittest.mock import patch

import pytest
import torch

from aiono import (
    ChannelContract,
    CointegrationCouplingNode,
    KernelConvView,
    LeadingHistoryPadView,
    ModelInput,
    NormalizeView,
    Observation,
    ProcessState,
    SamplingAggregationView,
    SineWaveView,
    StochasticVolNode,
    make_pqrst_kernel_bank,
    make_ptbxl_kernel_bank,
    pqrst_kernel_size,
    ptbxl_kernel_size,
    to_grouped_forecast_batch,
)
from aiono.core.curriculum import curriculum_sample_stage_id
from aiono.offline import SymbolicASTBuilder, canonicalize_expression
from aiono.processes._scan import blelloch_clamped_affine_scan
from aiono.processes.calendar import CalendarProfileNode
from aiono.processes.graph import _systematic_quota_counts
from aiono.ptbxl.phenotypes import PTBXL_EVENT_TYPE_NAMES


def test_h1_leading_history_pad_require_observed_streaming_firewall() -> None:
    # Exact audit counterexample: [1, 2, 3, 4] vs [1, 2, NaN, NaN], origin=4, min_history_len=2.
    # Later NaNs alter suffix observation counts and therefore earlier visibility at t=0,1.
    x_full = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])  # [1, 1, 4]
    x_miss = torch.tensor([[[1.0, 2.0, float("nan"), float("nan")]]])  # [1, 1, 4]
    contract = ChannelContract.default_univariate(1, 1, 4, x_full.device).replace(
        origin=torch.tensor([4], dtype=torch.int64),
        future_cutoff=torch.tensor([[4]], dtype=torch.int64),
    )

    pad_req = LeadingHistoryPadView(
        pad_prob=1.0, max_pad_frac=1.0, min_history_len=2, fill_mode="nan", require_observed=True
    )
    out_full = pad_req(
        Observation(x=x_full, y={}, meta={"process": {}}, contract=contract),
        rng=torch.Generator().manual_seed(0),
    )
    out_miss = pad_req(
        Observation(x=x_miss, y={}, meta={"process": {}}, contract=contract),
        rng=torch.Generator().manual_seed(0),
    )
    assert out_full.meta.get("firewall_has_origin_fitted_transform") is True
    assert out_miss.meta.get("firewall_has_origin_fitted_transform") is True

    # Confirm the future-dependent padding difference when RNG picks a positive pad_len.
    pad_lens = [
        int(
            pad_req(
                Observation(x=x_full, y={}, meta={"process": {}}, contract=contract),
                rng=torch.Generator().manual_seed(s),
            ).meta["samples"]["pad_len"].item()
        )
        for s in range(32)
    ]
    pos_seed = next(s for s, p in enumerate(pad_lens) if p > 0)
    obs_a = pad_req(
        Observation(x=x_full, y={}, meta={"process": {}}, contract=contract),
        rng=torch.Generator().manual_seed(pos_seed),
    )
    obs_b = pad_req(
        Observation(x=x_miss, y={}, meta={"process": {}}, contract=contract),
        rng=torch.Generator().manual_seed(pos_seed),
    )
    assert not torch.equal(obs_a.contract.obs_mask[:, :, :2], obs_b.contract.obs_mask[:, :, :2])

    # Strict streaming rejects require_observed=True in both entrypoints.
    with pytest.raises(ValueError, match="origin-fitted"):
        ModelInput.from_observation(obs_a, mask_unavailable=True, require_streaming=True)
    mi_non_stream = ModelInput.from_observation(obs_a, mask_unavailable=True, require_streaming=False)
    assert mi_non_stream.has_origin_fitted_transform is True
    with pytest.raises(ValueError, match="origin-fitted"):
        to_grouped_forecast_batch(
            mi_non_stream, context_len=2, horizon=2, norm_scope="none", streaming=True
        )

    # require_observed=False depends only on RNG and remains streaming-compatible.
    pad_free = LeadingHistoryPadView(
        pad_prob=1.0, max_pad_frac=1.0, min_history_len=2, fill_mode="nan", require_observed=False
    )
    obs_free_a = pad_free(
        Observation(x=x_full, y={}, meta={"process": {}}, contract=contract),
        rng=torch.Generator().manual_seed(pos_seed),
    )
    obs_free_b = pad_free(
        Observation(x=x_miss, y={}, meta={"process": {}}, contract=contract),
        rng=torch.Generator().manual_seed(pos_seed),
    )
    assert obs_free_a.meta.get("firewall_has_origin_fitted_transform") is not True
    assert torch.equal(obs_free_a.contract.obs_mask[:, :, :2], obs_free_b.contract.obs_mask[:, :, :2])
    mi_stream = ModelInput.from_observation(obs_free_a, mask_unavailable=True, require_streaming=True)
    assert mi_stream.has_origin_fitted_transform is False
    gbatch = to_grouped_forecast_batch(
        mi_stream, context_len=2, horizon=2, norm_scope="none", streaming=True
    )
    assert gbatch.x.shape[0] == 1


def test_h2_kernel_conv_view_forward_time_pqrst_and_ptbxl() -> None:
    # 1. PQRST kernel bank: impulse at t0=200 with spacing=100 renders P at -20, R at 0, T at +25.
    spacing = 100.0
    k_size = pqrst_kernel_size(spacing=spacing, support_sigma=4.0)
    pqrst_kernels = make_pqrst_kernel_bank(
        shape_names=["gaussian"],
        spacing=spacing,
        kernel_size=k_size,
        device=torch.device("cpu"),
    )  # [3, 1, W]
    seq_len = 400
    t0 = 200
    impulse = torch.zeros((1, 1, seq_len), dtype=torch.float32)  # [1, 1, L]
    impulse[0, 0, t0] = 1.0
    out_pqrst = KernelConvView(kernels=pqrst_kernels, padding=k_size // 2)(
        Observation(x=impulse, y={}, meta={"process": {}})
    ).x[0]  # [3, L]
    p_peak = int(out_pqrst[0].argmax().item())
    r_peak = int(out_pqrst[1].argmax().item())
    t_peak = int(out_pqrst[2].argmax().item())
    assert p_peak - t0 == -20
    assert r_peak - t0 == 0
    assert t_peak - t0 == 25

    # 2. PTB-XL kernel bank: Q wave peaks at -30 ms and ST shift plateau lies at +60..+180 ms.
    sample_rate_hz = 100.0
    ptbxl_ksize = ptbxl_kernel_size(sample_rate_hz=sample_rate_hz, support_ms=600.0)
    ptbxl_kernels = make_ptbxl_kernel_bank(
        sample_rate_hz=sample_rate_hz,
        kernel_size=ptbxl_ksize,
        device=torch.device("cpu"),
    )  # [12, T, W]
    num_types = len(PTBXL_EVENT_TYPE_NAMES)
    q_idx = next(i for i, name in enumerate(PTBXL_EVENT_TYPE_NAMES) if name.startswith("qrs_qwave_"))
    st_idx = next(i for i, name in enumerate(PTBXL_EVENT_TYPE_NAMES) if name.startswith("st_shift_"))
    conv_view = KernelConvView(kernels=ptbxl_kernels, padding=ptbxl_ksize // 2)

    imp_q = torch.zeros((1, num_types, 200), dtype=torch.float32)
    imp_q[0, q_idx, 100] = 1.0
    out_q = conv_view(Observation(x=imp_q, y={}, meta={"process": {}})).x[0]  # [12, 200]
    lead_q = int(out_q.abs().amax(dim=-1).argmax().item())
    q_peak = int(out_q[lead_q].argmax().item())
    assert q_peak - 100 == -3  # -30 ms at 100 Hz

    imp_st = torch.zeros((1, num_types, 200), dtype=torch.float32)
    imp_st[0, st_idx, 100] = 1.0
    out_st = conv_view(Observation(x=imp_st, y={}, meta={"process": {}})).x[0]  # [12, 200]
    lead_st = int(out_st.abs().amax(dim=-1).argmax().item())
    # +60..+180 ms -> indices 106..118 must dominate pre-R mirror indices 82..94.
    assert float(out_st[lead_st, 109:116].mean().item()) > 0.9
    assert float(out_st[lead_st, 85:92].abs().mean().item()) < 0.05


def test_h3_canonicalize_expression_assoc_comm_power_and_dedup(tmp_path) -> None:
    expected = canonicalize_expression("x**2 * y")
    for variant in ("(x*x)*y", "x*(x*y)", "(x*y)*x", "y*(x*x)", "x**1 * y * x"):
        assert canonicalize_expression(variant) == expected

    cube = canonicalize_expression("x**3")
    for variant in ("x*x*x", "(x*x)*x", "x*(x*x)", "x**2 * x", "x * x**2"):
        assert canonicalize_expression(variant) == cube

    sixth = canonicalize_expression("x**6")
    for variant in ("(x**2)**3", "(x**3)**2", "x**2 * x**4", "x*x*x*x*x*x"):
        assert canonicalize_expression(variant) == sixth

    assert canonicalize_expression("(a * b)**2") == canonicalize_expression("b * a * a * b")
    assert canonicalize_expression("((a + b) + c) + d") == canonicalize_expression("d + (c + (b + a))")
    assert canonicalize_expression("a - (c * d)") == canonicalize_expression("a + d * (-1.0) * c")
    # Unary negation & parity reduction.
    assert canonicalize_expression("x - y") == canonicalize_expression("-y + x")
    assert canonicalize_expression("-(x * y)") == canonicalize_expression("(-x) * y")
    assert canonicalize_expression("-(x * y)") == canonicalize_expression("-1 * x * y")
    assert canonicalize_expression("-(-x)") == canonicalize_expression("x")
    assert canonicalize_expression("(-x)**2") == canonicalize_expression("x**2")
    assert canonicalize_expression("(-x)**3") == canonicalize_expression("-(x**3)")
    # Unified exponent cap preserves associativity above 1,000,000.
    assert canonicalize_expression("((x**600000) * (x**600000)) * x") == canonicalize_expression(
        "(x**600000) * ((x**600000) * x)"
    )
    assert canonicalize_expression("(x**1000000 * x) * x") == canonicalize_expression(
        "x**1000000 * (x * x)"
    )
    # Distinct powers must remain distinct.
    assert canonicalize_expression("x**2 * y") != canonicalize_expression("x * y**2")

    # Cross-duplicate filtering inside SymbolicASTBuilder.
    def _fake_sym(num_samples: int, channels: int, total_len: int, seed: int):
        exprs = [
            "(x*x)*y",
            "x*(x*y)",
            "(x*y)*x",
            "x**2 * y",
            "sin(x) + 1",
            "cos(x) + 2",
            "exp(-x) + 3",
        ]
        return [(torch.ones((channels, total_len)) * float(i), expr) for i, expr in enumerate(exprs)]

    mock_sym = types.SimpleNamespace(generate_symbolic_series=_fake_sym)
    manifest = SymbolicASTBuilder(module=mock_sym).build_bank(
        tmp_path / "sym_h3",
        split="val",
        num_trajectories=4,
        channels=1,
        total_len=16,
        min_history_len=4,
    )
    assert manifest.extra_dict()["duplicates_dropped"] == 3


def test_m2_m3_cointegration_contract_propagation_both_modes() -> None:
    device = torch.device("cpu")
    seq_len = 24
    # Channel 0 is a target with cutoff 24; channel 1 is known_future with cutoff 24;
    # channel 2 is a past-only covariate with cutoff 14.
    base_contract = ChannelContract(
        channel_mask=torch.ones((1, 3), dtype=torch.bool, device=device),
        target_mask=torch.tensor([[True, False, False]], device=device),
        known_future_mask=torch.tensor([[False, True, False]], device=device),
        is_binary=torch.zeros((1, 3), dtype=torch.bool, device=device),
        obs_mask=torch.ones((1, 3, seq_len), dtype=torch.bool, device=device),
        origin=torch.tensor([12], dtype=torch.int64, device=device),
        future_cutoff=torch.tensor([[24, 24, 14]], dtype=torch.int64, device=device),
        is_categorical=torch.tensor([[False, False, True]], device=device),
    )
    obs_missing = torch.ones((1, 3, seq_len), dtype=torch.bool, device=device)
    obs_missing[0, 1, 7] = False
    miss_contract = base_contract.replace(obs_mask=obs_missing)

    for preserve_residuals in (False, True):
        node = CointegrationCouplingNode(
            rank=1,
            preserve_residuals=preserve_residuals,
            history_len=8 if preserve_residuals else 0,
        )
        state = ProcessState(
            batch_size=1,
            device=device,
            data={
                "latent": torch.randn((1, 3, seq_len), generator=torch.Generator().manual_seed(17)),
                "channel_contract": miss_contract,
            },
            y={},
            meta={},
        )
        out_state = node(state, rng=torch.Generator().manual_seed(29))
        out_contract = out_state.data["channel_contract"]
        # Mixing with target & past-only channels clears known_future_mask and is_categorical,
        # and contracts future_cutoff to min(24, 24, 14) == 14 across all active channels.
        assert not bool(out_contract.known_future_mask.any().item())
        assert not bool(out_contract.is_categorical.any().item())
        assert bool((out_contract.future_cutoff == 14).all().item())
        assert bool(out_contract.target_mask.all().item())
        if preserve_residuals:
            # Missingness at t=7 must stay valid strictly before t=7 and propagate for all t >= 7
            # through the orthogonalized OU spread scan.
            assert bool(out_contract.obs_mask[0, :, :7].all().item())
            assert not bool(out_contract.obs_mask[0, :, 7:].any().item())
        else:
            # preserve_residuals=False replaces latent values with fresh synthetic draws.
            assert bool(out_contract.obs_mask.all().item())

    # Single active channel passes through unchanged with its original contract.
    single_contract = ChannelContract(
        channel_mask=torch.tensor([[True, False, False]], device=device),
        target_mask=torch.tensor([[False, False, False]], device=device),
        known_future_mask=torch.tensor([[True, False, False]], device=device),
        is_binary=torch.zeros((1, 3), dtype=torch.bool, device=device),
        obs_mask=torch.ones((1, 3, seq_len), dtype=torch.bool, device=device),
        origin=torch.tensor([12], dtype=torch.int64, device=device),
        future_cutoff=torch.tensor([[20, 0, 0]], dtype=torch.int64, device=device),
        is_categorical=torch.zeros((1, 3), dtype=torch.bool, device=device),
    )
    single_x = torch.randn((1, 3, seq_len), generator=torch.Generator().manual_seed(31))
    single_out = CointegrationCouplingNode(rank=1, preserve_residuals=False)(
        ProcessState(
            batch_size=1,
            device=device,
            data={"latent": single_x.clone(), "channel_contract": single_contract},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(37),
    )
    torch.testing.assert_close(single_out.data["latent"], single_x, atol=0.0, rtol=0.0)
    assert bool(single_out.data["channel_contract"].known_future_mask[0, 0].item())
    assert int(single_out.data["channel_contract"].future_cutoff[0, 0].item()) == 20


def test_m1_stochastic_vol_egarch_initial_variance_history_zero() -> None:
    node = StochasticVolNode(
        seq_len=4,
        history_len=0,
        channels=1,
        phi_range=(0.9, 0.9),
        sigma_eta_range=(0.2, 0.2),
        egarch_prob=1.0,
        leverage_range=(-0.3, -0.3),
    )
    state = ProcessState(batch_size=8192, device=torch.device("cpu"), data={}, y={}, meta={})
    out = node(state, rng=torch.Generator().manual_seed(2026)).data["latent"][:, 0, 0]  # [B]
    emp_second_moment = float(out.to(torch.float64).square().mean().item())
    # Previous zero-init z_prev0 gave ~0.785; stationary random z_prev0 gives ~1.0.
    assert 0.92 <= emp_second_moment <= 1.08


def test_codex_m3_sampling_aggregation_updates_sample_rate_hz() -> None:
    seq_len = 16
    raw_rate = 8.0
    x = torch.zeros((1, 1, seq_len), dtype=torch.float32)
    base_meta = {"process": {"sample_rate_hz": raw_rate}}
    obs = Observation(x=x, y={}, meta=base_meta)

    down = SamplingAggregationView(mode="downsample", stride=2)(obs)
    assert down.meta["process"]["sample_rate_hz"] == pytest.approx(4.0)
    # Original input process metadata must not be mutated.
    assert base_meta["process"]["sample_rate_hz"] == raw_rate

    mean_agg = SamplingAggregationView(mode="mean", window=2)(obs)
    assert mean_agg.meta["process"]["sample_rate_hz"] == pytest.approx(4.0)

    # Downsampled 8 Hz -> 4 Hz followed by a 1 Hz sine must have a 4-sample period (not 8).
    wave = SineWaveView(
        seq_len=down.x.shape[-1],
        amplitude=1.0,
        frequency_hz=1.0,
        phase=0.0,
        offset=0.0,
    )(down).x[0, 0]  # [8]
    expected = torch.sin(2.0 * math.pi * 1.0 * torch.arange(8, dtype=torch.float32) / 4.0)
    torch.testing.assert_close(wave, expected, atol=1e-5, rtol=1e-5)


def test_codex_m4_normalize_view_overflow_safe_float16_and_float64() -> None:
    # 1. float16 [20000]*4 would overflow float16 sum (> 65504) to inf/NaN without float64 stats.
    x_fp16 = torch.full((1, 1, 4), 20000.0, dtype=torch.float16)
    c_fp16 = ChannelContract.default_univariate(1, 1, 4, x_fp16.device)
    out_fp16 = NormalizeView()(Observation(x=x_fp16, y={}, meta={"process": {}}, contract=c_fp16))
    assert bool(torch.isfinite(out_fp16.x).all().item())
    torch.testing.assert_close(out_fp16.x, torch.zeros_like(x_fp16), atol=0.0, rtol=0.0)

    # 2. Constant float16 length 65536 overflows float16 count (65536 -> inf).
    x_long = torch.ones((1, 1, 65536), dtype=torch.float16)
    c_long = ChannelContract.default_univariate(1, 1, 65536, x_long.device)
    out_long = NormalizeView()(Observation(x=x_long, y={}, meta={"process": {}}, contract=c_long))
    assert bool(torch.isfinite(out_long.x).all().item())
    torch.testing.assert_close(out_long.x, torch.zeros_like(x_long), atol=0.0, rtol=0.0)

    # 3. float64 [1e308]*4 overflows naive squared deviations in float64 without max-abs scaling.
    x_f64 = torch.full((1, 1, 4), 1e308, dtype=torch.float64)
    c_f64 = ChannelContract.default_univariate(1, 1, 4, x_f64.device)
    out_f64 = NormalizeView()(Observation(x=x_f64, y={}, meta={"process": {}}, contract=c_f64))
    assert bool(torch.isfinite(out_f64.x).all().item())
    torch.testing.assert_close(out_f64.x, torch.zeros_like(x_f64), atol=0.0, rtol=0.0)

    # 4. Contractless non-constant extreme float64 [1e308, -1e308, 1e308, -1e308].
    x_f64_alt = torch.tensor([[[1e308, -1e308, 1e308, -1e308]]], dtype=torch.float64)
    out_alt = NormalizeView()(Observation(x=x_f64_alt, y={}, meta={"process": {}}))
    torch.testing.assert_close(
        out_alt.x,
        torch.tensor([[[1.0, -1.0, 1.0, -1.0]]], dtype=torch.float64),
        atol=1e-12,
        rtol=1e-12,
    )

    # 5. Asymmetric extreme float64 inputs stay finite on both contractless and contracted paths.
    x_asym = torch.tensor([[[1.2e308, -1.2e308, -1.2e308, -1.2e308]]], dtype=torch.float64)
    expected_asym = torch.tensor(
        [[[math.sqrt(3.0), -1.0 / math.sqrt(3.0), -1.0 / math.sqrt(3.0), -1.0 / math.sqrt(3.0)]]],
        dtype=torch.float64,
    )
    out_asym_plain = NormalizeView()(Observation(x=x_asym, y={}, meta={"process": {}}))
    torch.testing.assert_close(out_asym_plain.x, expected_asym, atol=1e-12, rtol=1e-12)
    c_asym = ChannelContract.default_univariate(1, 1, 4, x_asym.device)
    out_asym_contract = NormalizeView(use_arcsinh=True)(
        Observation(x=x_asym, y={}, meta={"process": {}}, contract=c_asym)
    )
    assert bool(torch.isfinite(out_asym_contract.x).all().item())
    torch.testing.assert_close(out_asym_contract.x, torch.asinh(expected_asym), atol=1e-12, rtol=1e-12)

    # 6. Returned meta['samples'] preserves exact float64 working stats matching applied transform.
    x_meta = torch.tensor([[[900.0, 940.5]]], dtype=torch.float16)
    c_meta = ChannelContract.default_univariate(1, 1, 2, x_meta.device)
    out_meta = NormalizeView()(Observation(x=x_meta, y={}, meta={"process": {}}, contract=c_meta))
    loc_m = out_meta.meta["samples"]["loc"]
    scale_m = out_meta.meta["samples"]["scale"]
    assert loc_m.dtype == torch.float64 and scale_m.dtype == torch.float64
    rebuilt = ((x_meta.to(torch.float64) - loc_m[:, :, None]) / scale_m[:, :, None]).to(torch.float16)
    torch.testing.assert_close(rebuilt, out_meta.x, atol=0.0, rtol=0.0)

    # 7. Contractless integer and complex inputs fail fast.
    with pytest.raises(ValueError, match="floating-point"):
        NormalizeView()(Observation(x=torch.tensor([[[1, 2, 3]]]), y={}, meta={"process": {}}))
    with pytest.raises(ValueError, match="complex"):
        NormalizeView()(
            Observation(x=torch.tensor([[[1.0 + 1.0j, 2.0 - 1.0j]]]), y={}, meta={"process": {}})
        )


def test_boundary_arithmetic_fixes() -> None:
    # 1. curriculum_sample_stage_id: u == 0.0 never picks leading zero stage; huge finite sums don't overflow.
    probs_lead_zero = torch.tensor([0.0, 1.0], dtype=torch.float32)
    with patch("aiono.core.curriculum.torch.rand", return_value=torch.tensor(0.0, dtype=torch.float32)):
        assert curriculum_sample_stage_id(probs=probs_lead_zero, rng=torch.Generator()) == 1
    assert curriculum_sample_stage_id(
        probs=torch.tensor([3e38, 3e38], dtype=torch.float32),
        rng=torch.Generator().manual_seed(0),
    ) in (0, 1)

    # 2. _systematic_quota_counts: u = 1 - 2^-53 sums strictly to B; frac = 1/3 vs offset_u = 2/3 doesn't round up.
    u_edge = torch.tensor(1.0 - 2.0**-53, dtype=torch.float64)
    with patch("aiono.processes.graph.torch.rand", return_value=u_edge):
        assert _systematic_quota_counts((1.0,), 1, cpu_gen=torch.Generator().manual_seed(0)) == [1]
        counts_2 = _systematic_quota_counts((0.5, 0.5), 2, cpu_gen=torch.Generator().manual_seed(0))
        assert sum(counts_2) == 2
        assert counts_2 == [1, 1]
    with patch("aiono.processes.graph.torch.rand", return_value=torch.tensor(2.0 / 3.0, dtype=torch.float64)):
        counts_third = _systematic_quota_counts((1.0 / 3.0, 2.0 / 3.0), 1, cpu_gen=torch.Generator().manual_seed(0))
        assert sum(counts_third) == 1

    # 3. blelloch_clamped_affine_scan: empty seq_len == 0 still rejects non-finite y0.
    empty = torch.empty((2, 0), dtype=torch.float32)
    with pytest.raises(ValueError, match="finite"):
        blelloch_clamped_affine_scan(empty, empty, empty, empty, y0=torch.tensor([0.0, float("nan")]))
    with pytest.raises(ValueError, match="finite"):
        blelloch_clamped_affine_scan(empty, empty, empty, empty, y0=torch.tensor([0.0, float("inf")]))

    # 4. CalendarProfileNode: phi = 0.99999 must not inflate stationary variance via 1e-4 clamp.
    with pytest.raises(ValueError, match="strictly inside"):
        CalendarProfileNode(
            seq_len=1,
            history_len=0,
            channels=1,
            freq="D",
            ar_phi_range=(0.99999999, 0.99999999),
        )
    # Near-unit range (0.99999986, 0.99999996) must never overshoot to phi == 1.0 in float32.
    cal_near_one = CalendarProfileNode(
        seq_len=2,
        history_len=0,
        channels=1,
        freq="D",
        ar_phi_range=(0.99999986, 0.99999996),
        ar_sigma_range=(1.0, 1.0),
        emit_calendar_covariates=False,
    )
    cal_near_zero = CalendarProfileNode(
        seq_len=2,
        history_len=0,
        channels=1,
        freq="D",
        ar_phi_range=(0.99999986, 0.99999996),
        ar_sigma_range=(0.0, 0.0),
        emit_calendar_covariates=False,
    )
    r_one = cal_near_one(
        ProcessState(batch_size=1024, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(0),
    ).data["latent"][:, 0, :].to(torch.float64) - cal_near_zero(
        ProcessState(batch_size=1024, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(0),
    ).data["latent"][:, 0, :].to(torch.float64)
    # Zero innovation gain would produce exact equality r_1 == r_0.
    assert bool((r_one[:, 1] != r_one[:, 0]).all().item())

    # Verify step variance Var(r_1 - phi * r_0) == 1 - phi^2 ≈ 2.0e-5 (not clamped 1.0e-4).
    cal_2 = CalendarProfileNode(
        seq_len=2,
        history_len=0,
        channels=1,
        freq="D",
        ar_phi_range=(0.99999, 0.99999),
        ar_sigma_range=(1.0, 1.0),
        emit_calendar_covariates=False,
    )
    # Use identical RNG seed with sigma=0 vs sigma=1 to cancel deterministic calendar component.
    cal_zero = CalendarProfileNode(
        seq_len=2,
        history_len=0,
        channels=1,
        freq="D",
        ar_phi_range=(0.99999, 0.99999),
        ar_sigma_range=(0.0, 0.0),
        emit_calendar_covariates=False,
    )
    st_1 = cal_2(
        ProcessState(batch_size=2048, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(77),
    ).data["latent"][:, 0, :].to(torch.float64)
    st_0 = cal_zero(
        ProcessState(batch_size=2048, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(77),
    ).data["latent"][:, 0, :].to(torch.float64)
    residual = st_1 - st_0
    innov = residual[:, 1] - 0.99999 * residual[:, 0]
    expected_innov_var = 1.0 - 0.99999**2
    emp_innov_var = float(innov.var(unbiased=False).item())
    assert 0.7 * expected_innov_var <= emp_innov_var <= 1.3 * expected_innov_var

