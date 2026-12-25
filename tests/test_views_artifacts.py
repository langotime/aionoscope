from __future__ import annotations

import pytest
import torch

from aiono import (
    ChannelContract,
    CorrelatedDropoutView,
    DiscretizationView,
    ModelInput,
    Observation,
    PersistentSampleHoldView,
)
from tests.test_causality_harness import assert_causal_operator


def _naive_forward_fill(signal: torch.Tensor, sample_mask: torch.Tensor) -> torch.Tensor:
    batch_size, channels, seq_len = signal.shape
    out = torch.zeros_like(signal)
    for b_idx in range(batch_size):
        for c_idx in range(channels):
            has_val = False
            last_val = 0.0
            for t_idx in range(seq_len):
                if bool(sample_mask[b_idx, c_idx, t_idx]):
                    last_val = float(signal[b_idx, c_idx, t_idx].item())
                    has_val = True
                if has_val:
                    out[b_idx, c_idx, t_idx] = last_val
    return out


def test_correlated_dropout_updates_obs_mask_and_model_input_masks_nan() -> None:
    device = torch.device("cpu")
    sig = torch.randn((8, 6, 64), generator=torch.Generator().manual_seed(0))
    contract = ChannelContract.default_univariate(8, 6, 64, device)
    obs = Observation(x=sig, y={"label": torch.zeros(8)}, meta={"process": {"process": "D"}}, contract=contract)

    view = CorrelatedDropoutView(
        point_dropout_prob=0.1,
        block_prob=1.0,
        block_length=5,
        outage_prob=1.0,
        outage_length=8,
        outage_channel_frac=0.8,
        fill_mode="nan",
    )
    out = view(obs, rng=torch.Generator().manual_seed(42))
    assert out.contract is not None
    missing = ~out.contract.obs_mask
    assert int(missing.sum().item()) > 0
    assert torch.isnan(out.x[missing]).all()
    assert torch.isfinite(out.x[out.contract.obs_mask]).all()

    mi = ModelInput.from_observation(out)
    assert torch.isfinite(mi.x).all()
    assert torch.all(mi.x[missing] == 0.0)

    # Causality check with zero-fill mode.
    z_view = CorrelatedDropoutView(point_dropout_prob=0.2, outage_prob=0.5, outage_length=6, fill_mode="zero")
    assert_causal_operator(
        lambda t, rng: z_view(Observation(x=t, y={}, meta={"process": {"process": "D"}}, contract=contract), rng=rng).x,
        sig,
        origins=[16, 32, 48],
        seed=9,
    )


def test_persistent_sample_hold_matches_naive_forward_fill_loop() -> None:
    device = torch.device("cpu")
    sig = torch.arange(0, 4 * 3 * 32, dtype=torch.float32).view(4, 3, 32)
    # Create multi-step missing runs including leading missing at t=0..2.
    obs_mask = torch.ones((4, 3, 32), dtype=torch.bool)
    obs_mask[:, 0, 0:3] = False
    obs_mask[:, 0, 5:12] = False
    obs_mask[:, 1, 1:9] = False
    obs_mask[:, 2, 10:25] = False
    contract = ChannelContract.default_univariate(4, 3, 32, device).replace(obs_mask=obs_mask)
    obs = Observation(x=sig.clone(), y={}, meta={"process": {"process": "D"}}, contract=contract)

    view = PersistentSampleHoldView(hold_prob=0.0, mark_held_observed=True, fill_leading_nan=False)
    out = view(obs, rng=torch.Generator().manual_seed(0))
    expected = _naive_forward_fill(sig, obs_mask)
    torch.testing.assert_close(out.x, expected, rtol=0.0, atol=0.0)
    assert out.contract is not None
    # Leading missing stays unobserved; subsequent held samples become observed.
    assert not out.contract.obs_mask[0, 0, 0]
    assert not out.contract.obs_mask[0, 0, 2]
    assert out.contract.obs_mask[0, 0, 6]
    assert out.x[0, 0, 10].item() == out.x[0, 0, 4].item()


def test_persistent_sample_hold_mixed_rate_and_causality() -> None:
    device = torch.device("cpu")
    sig = torch.randn((4, 4, 64), generator=torch.Generator().manual_seed(3))
    contract = ChannelContract.default_univariate(4, 4, 64, device)
    view = PersistentSampleHoldView(hold_prob=0.3, channel_strides=[1, 2, 4, 8])
    assert_causal_operator(
        lambda t, rng: view(Observation(x=t, y={}, meta={"process": {"process": "D"}}, contract=contract), rng=rng).x,
        sig,
        origins=[16, 32, 48],
        seed=15,
    )


def test_discretization_never_flips_is_binary_and_stays_causal() -> None:
    device = torch.device("cpu")
    sig = torch.randn((6, 3, 64), generator=torch.Generator().manual_seed(4))
    is_bin = torch.tensor([[False, True, False]] * 6, dtype=torch.bool)
    contract = ChannelContract.default_univariate(6, 3, 64, device).replace(
        is_binary=is_bin,
        origin=torch.full((6,), 32, dtype=torch.int64),
    )
    obs = Observation(x=sig, y={}, meta={"process": {"process": "D"}}, contract=contract)

    for mode in ("uniform", "fixed_quantile", "causal_quantile", "power_law"):
        # Even num_levels=2 must NEVER flip False -> True in contract.is_binary!
        view = DiscretizationView(
            num_levels=2,
            mode=mode,
            staircase_stride=2,
            freeze_prob=0.5,
            freeze_length=4,
            duty_period=8,
            duty_cycle=0.5,
        )
        out = view(obs, rng=torch.Generator().manual_seed(21))
        assert out.contract is not None
        assert torch.equal(out.contract.is_binary, is_bin)
        assert_causal_operator(
            lambda t, rng, v=view: v(
                Observation(x=t, y={}, meta={"process": {"process": "D"}}, contract=contract), rng=rng
            ).x,
            sig,
            origins=[32, 48],
            seed=21,
        )


def test_discretization_causal_quantile_requires_contract() -> None:
    sig = torch.randn((2, 2, 32))
    obs = Observation(x=sig, y={}, meta={"process": {"process": "D"}}, contract=None)
    view = DiscretizationView(mode="causal_quantile", num_levels=8)
    with pytest.raises(ValueError, match="requires a ChannelContract"):
        view(obs, rng=torch.Generator().manual_seed(0))


def test_discretization_causal_quantile_strict_causality_with_origin_eq_len() -> None:
    # Default contract has origin == seq_len; verify both causal_minmax and dyadic causal_quantile.
    device = torch.device("cpu")
    sig_short = torch.tensor([[[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]], dtype=torch.float32)
    contract_short = ChannelContract.default_univariate(1, 1, 6, device)
    for mode in ("causal_minmax", "causal_quantile"):
        view = DiscretizationView(mode=mode, num_levels=3)
        assert_causal_operator(
            lambda t, rng, v=view: v(
                Observation(x=t, y={}, meta={"process": {"process": "D"}}, contract=contract_short),
                rng=rng,
            ).x,
            sig_short,
            origins=[1, 2, 3, 4, 5],
            seed=0,
        )

    # Longer sequence covering multiple dyadic checkpoints (8, 16, 32) with origin == seq_len.
    sig_long = torch.randn((4, 2, 48), generator=torch.Generator().manual_seed(17))
    contract_long = ChannelContract.default_univariate(4, 2, 48, device)
    q_view = DiscretizationView(mode="causal_quantile", num_levels=4)
    mm_view = DiscretizationView(mode="causal_minmax", num_levels=4)
    assert_causal_operator(
        lambda t, rng: q_view(
            Observation(x=t, y={}, meta={"process": {"process": "D"}}, contract=contract_long),
            rng=rng,
        ).x,
        sig_long,
        origins=[4, 8, 15, 16, 31, 32, 47],
        seed=5,
    )
    out_q = q_view(
        Observation(x=sig_long, y={}, meta={"process": {"process": "D"}}, contract=contract_long),
        rng=torch.Generator().manual_seed(5),
    ).x
    out_mm = mm_view(
        Observation(x=sig_long, y={}, meta={"process": {"process": "D"}}, contract=contract_long),
        rng=torch.Generator().manual_seed(5),
    ).x
    # For t < 8, causal_quantile falls back identically to causal_minmax.
    torch.testing.assert_close(out_q[:, :, :8], out_mm[:, :, :8], rtol=0.0, atol=0.0)
    # Past checkpoint 8, empirical quantiles genuinely differ from uniform minmax grid.
    assert float((out_q[:, :, 8:] - out_mm[:, :, 8:]).abs().max().item()) > 1e-3


def test_colored_noise_view_oversampled_parseval_no_boundary_wrap() -> None:
    from aiono import ColoredNoiseView
    from tests.test_causality_harness import assert_no_periodic_boundary_leak

    device = torch.device("cpu")
    batch_size, channels, seq_len = 256, 2, 128
    zeros = torch.zeros((batch_size, channels, seq_len), device=device)
    contract = ChannelContract.default_univariate(batch_size, channels, seq_len, device)
    # Weakly decaying alpha=0.5 passes strict boundary correlation check with zero circular wrap.
    out_half = ColoredNoiseView(alpha=0.5, noise_std=0.8)(
        Observation(x=zeros, y={}, meta={"process": {"process": "D"}}, contract=contract),
        rng=torch.Generator().manual_seed(42),
    )
    assert out_half.meta["oversampled"] is True
    assert out_half.meta["fft_len"] >= 2 * seq_len
    assert_no_periodic_boundary_leak(out_half.x, max_expected_corr=0.22)

    # Steep alpha=1.5 eliminates v1 positive circular wrap (~+0.88) and restores stochastic per-row std.
    view = ColoredNoiseView(alpha=1.5, noise_std=0.8)
    out_legacy = view(
        Observation(x=zeros, y={}, meta={"process": {"process": "D"}}, contract=None),
        rng=torch.Generator().manual_seed(42),
    )
    out = view(
        Observation(x=zeros, y={}, meta={"process": {"process": "D"}}, contract=contract),
        rng=torch.Generator().manual_seed(42),
    )
    legacy_corr = float(torch.corrcoef(torch.stack([out_legacy.x[:, 0, 0], out_legacy.x[:, 0, -1]]))[0, 1].item())
    new_corr = float(torch.corrcoef(torch.stack([out.x[:, 0, 0], out.x[:, 0, -1]]))[0, 1].item())
    assert legacy_corr > 0.6
    assert new_corr < 0.0 or abs(new_corr) < 0.45
    assert float(out_legacy.x.std(dim=-1).std().item()) < 1e-5
    assert float(out.x.std(dim=-1).std().item()) > 0.05
    emp_std = float(out.x.std().item())
    assert 0.65 <= emp_std <= 0.95, f"Expected Parseval std ~0.8, got {emp_std:.3f}"

    # seq_len == 1 guard works without FFT crash.
    out_len1 = view(
        Observation(
            x=torch.zeros((4, 1, 1), device=device),
            y={},
            meta={"process": {"process": "D"}},
            contract=ChannelContract.default_univariate(4, 1, 1, device),
        ),
        rng=torch.Generator().manual_seed(1),
    )
    assert out_len1.x.shape == (4, 1, 1)
    assert torch.isfinite(out_len1.x).all()


def test_discretization_nonfinite_and_bf16_causal_quantile() -> None:
    device = torch.device("cpu")
    # Codex L2: observed +inf stays non-finite (unavailable in ModelInput) across all modes.
    sig = torch.tensor([[[0.1, float("inf"), -0.2, 0.5]]], dtype=torch.float32)
    contract = ChannelContract.default_univariate(1, 1, 4, device)
    for mode in ("uniform", "power_law", "fixed_quantile", "causal_minmax", "causal_quantile"):
        out = DiscretizationView(mode=mode, num_levels=4)(
            Observation(x=sig, y={}, meta={"process": {"process": "D"}}, contract=contract),
            rng=torch.Generator().manual_seed(0),
        )
        assert not torch.isfinite(out.x[0, 0, 1])
        mi = ModelInput.from_observation(out)
        assert mi.available_mask is not None and not bool(mi.available_mask[0, 0, 1].item())

    # Claude L3: bfloat16 input works cleanly with causal_quantile (no searchsorted dtype mismatch).
    sig_bf16 = torch.randn((2, 2, 24), generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    out_bf16 = DiscretizationView(mode="causal_quantile", num_levels=4)(
        Observation(
            x=sig_bf16,
            y={},
            meta={"process": {"process": "D"}},
            contract=ChannelContract.default_univariate(2, 2, 24, device),
        ),
        rng=torch.Generator().manual_seed(0),
    )
    assert torch.isfinite(out_bf16.x).all()


def test_discretization_preserves_binary_values_and_fixed_quantile_nan() -> None:
    device = torch.device("cpu")
    sig = torch.tensor([[[0.2, 1.5, -0.7, 2.0], [0.0, 1.0, 0.0, 1.0]]], dtype=torch.float32)
    is_bin = torch.tensor([[False, True]], dtype=torch.bool)
    contract = ChannelContract.default_univariate(1, 2, 4, device).replace(is_binary=is_bin)
    out = DiscretizationView(mode="uniform", num_levels=2, value_range=(-4.0, 4.0))(
        Observation(x=sig, y={}, meta={"process": {"process": "D"}}, contract=contract),
        rng=torch.Generator().manual_seed(0),
    )
    assert torch.equal(out.contract.is_binary, is_bin)
    torch.testing.assert_close(out.x[:, 1, :], sig[:, 1, :], rtol=0.0, atol=0.0)

    nan_sig = torch.tensor([[[0.1, float("nan"), -0.5, 0.9]]], dtype=torch.float32)
    q_out = DiscretizationView(mode="fixed_quantile", num_levels=4)(
        Observation(x=nan_sig, y={}, meta={"process": {"process": "D"}}, contract=None),
        rng=torch.Generator().manual_seed(0),
    )
    assert torch.isnan(q_out.x[0, 0, 1])


def test_artifact_views_preserve_event_impulse_contract_dropped_firewall() -> None:
    from aiono import EventImpulseView, EventSchema, SingleEventNode, ProcessGraph, SynthPipeline

    schema = EventSchema(type_names=["spike"], param_names=["amplitude"], time_unit="samples")
    proc = ProcessGraph(
        name="FirewallCheck",
        outputs={"events"},
        graph=[
            SingleEventNode(
                seq_len=8,
                schema=schema,
                type_name="spike",
                time_min=4,
                time_max=4,
                amplitude=10.0,
                amplitude_param="amplitude",
                out_key="events",
            )
        ],
    )
    imp_obs = SynthPipeline(
        process=proc,
        views={"imp": EventImpulseView(seq_len=8, amplitude_param="amplitude", rounding="nearest")},
    )(batch_size=1, device=torch.device("cpu"), batch_seed=1)["imp"]
    dropped = imp_obs.with_updates(meta={**imp_obs.meta, "contract_dropped": True})
    for view in (
        CorrelatedDropoutView(),
        PersistentSampleHoldView(),
        DiscretizationView(mode="uniform", num_levels=4),
    ):
        direct = view(dropped, rng=torch.Generator().manual_seed(0))
        with pytest.raises(ValueError, match="contract_dropped|dropped ChannelContract"):
            ModelInput.from_observation(direct)
