from __future__ import annotations

import types

import pytest
import torch

from aiono import (
    ChannelContract,
    KernelConvView,
    LeadingHistoryPadView,
    ModelInput,
    Observation,
    make_pqrst_kernel_bank,
    make_ptbxl_kernel_bank,
    pqrst_kernel_size,
    ptbxl_kernel_size,
    to_grouped_forecast_batch,
)
from aiono.offline import SymbolicASTBuilder, canonicalize_expression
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
