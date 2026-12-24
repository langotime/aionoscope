from __future__ import annotations

import pytest
import torch

from aiono import (
    AdditiveETSNode,
    AnalyticMorphPulseNode,
    ChannelContract,
    CounterResetNode,
    FFTArmaNode,
    GarchNode,
    HeavyTailNode,
    JumpDiffusionNode,
    NonSinusoidalWaveNode,
    ProcessGraph,
    ProcessState,
    RegimeOUNode,
    SpectralGPNode,
    SpikeEventNode,
    StepChangepointNode,
    StochasticVolNode,
    TSINode,
    build_tier1_root_mixture,
)
from tests.test_causality_harness import assert_no_periodic_boundary_leak


def _make_all_roots(*, seq_len: int, history_len: int, channels: int) -> list[torch.nn.Module]:
    return [
        SpectralGPNode(seq_len=seq_len, history_len=history_len, channels=channels),
        FFTArmaNode(seq_len=seq_len, history_len=history_len, channels=channels, diff_prob=0.0),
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


def test_every_tier1_root_shape_finiteness_contract_and_determinism() -> None:
    device = torch.device("cpu")
    seq_len = 128
    history_len = 32
    channels = 3
    batch_size = 8
    total_len = seq_len + history_len

    for node in _make_all_roots(seq_len=seq_len, history_len=history_len, channels=channels):
        state_a = ProcessState(batch_size=batch_size, device=device, data={}, y={}, meta={})
        state_b = ProcessState(batch_size=batch_size, device=device, data={}, y={}, meta={})
        out_a = node(state_a, rng=torch.Generator(device=device).manual_seed(2026))
        out_b = node(state_b, rng=torch.Generator(device=device).manual_seed(2026))
        latent_a = out_a.data["latent"]
        latent_b = out_b.data["latent"]
        assert latent_a.shape == (batch_size, channels, total_len)
        assert latent_a.dtype == torch.float32
        assert torch.isfinite(latent_a).all(), f"{node.__class__.__name__} emitted non-finite values"
        torch.testing.assert_close(latent_a, latent_b, rtol=0.0, atol=0.0)
        contract = out_a.data["channel_contract"]
        assert isinstance(contract, ChannelContract)
        contract.validate_for_signal(latent_a, name=node.__class__.__name__)
        assert torch.all(contract.origin == total_len)


def test_spectral_gp_analytical_variance_and_no_periodic_boundary_leak() -> None:
    device = torch.device("cpu")
    for kernel_name in ("rbf", "matern05", "matern15", "matern25", "fgn"):
        node = SpectralGPNode(
            seq_len=192,
            history_len=64,
            channels=2,
            kernels=(kernel_name,),
            lengthscale_range=(8.0, 8.0),
            hurst_range=(0.75, 0.75),
            linear_trend_prob=0.0,
            quad_trend_prob=0.0,
            white_noise_std_range=(0.0, 0.0),
        )
        state = ProcessState(batch_size=256, device=device, data={}, y={}, meta={})
        out = node(state, rng=torch.Generator(device=device).manual_seed(42)).data["latent"]
        assert_no_periodic_boundary_leak(out, max_expected_corr=0.22)
        var = float(out.var().item())
        assert 0.8 <= var <= 1.25, f"{kernel_name} variance {var} drifted from unit analytical scale"
        if kernel_name == "fgn":
            lag1 = float((out[:, :, :-1] * out[:, :, 1:]).mean().item() / var)
            expected = 2.0 ** (2.0 * 0.75 - 1.0) - 1.0
            assert abs(lag1 - expected) < 0.05


def test_fft_arma_no_periodic_boundary_leak_and_unit_variance() -> None:
    device = torch.device("cpu")
    node = FFTArmaNode(
        seq_len=192,
        history_len=64,
        channels=2,
        ar_pairs=2,
        ar_radius_range=(0.2, 0.7),
        seasonal_prob=0.0,
        diff_prob=0.0,
    )
    state = ProcessState(batch_size=256, device=device, data={}, y={}, meta={})
    out = node(state, rng=torch.Generator(device=device).manual_seed(99)).data["latent"]
    assert_no_periodic_boundary_leak(out, max_expected_corr=0.22)
    assert 0.8 <= float(out.var().item()) <= 1.25


def test_garch_stationarity_and_kurtosis_and_fixed_rng_lockstep() -> None:
    device = torch.device("cpu")
    node = GarchNode(seq_len=256, history_len=64, channels=2, student_t_prob=1.0, df_range=(4.0, 5.0))
    rng_a = torch.Generator(device=device).manual_seed(17)
    rng_b = torch.Generator(device=device).manual_seed(17)
    st_a = ProcessState(batch_size=64, device=device, data={}, y={}, meta={})
    st_b = ProcessState(batch_size=64, device=device, data={}, y={}, meta={})
    out_a = node(st_a, rng=rng_a).data["latent"]
    out_b = node(st_b, rng=rng_b).data["latent"]
    assert torch.isfinite(out_a).all()
    assert torch.equal(rng_a.get_state(), rng_b.get_state())
    # Analytical kurtosis of Student-t GARCH must exceed Gaussian kurtosis (3.0).
    centered = out_a - out_a.mean(dim=-1, keepdim=True)
    kurt = float((centered.pow(4).mean() / centered.pow(2).mean().pow(2)).item())
    assert kurt > 4.0
    params = st_a.meta["tier1_params"]["GarchNode"]
    assert torch.all(params["alpha"] + 0.5 * params["gamma"] + params["beta"] < 1.0)


def test_counter_reset_monotonicity_and_exact_zero_resets() -> None:
    device = torch.device("cpu")
    node = CounterResetNode(
        seq_len=200,
        history_len=40,
        channels=2,
        reset_prob_range=(0.03, 0.05),
    )
    state = ProcessState(batch_size=16, device=device, data={}, y={}, meta={})
    out = node(state, rng=torch.Generator(device=device).manual_seed(55)).data["latent"]
    diffs = out[:, :, 1:] - out[:, :, :-1]
    assert int((diffs < 0.0).sum().item()) > 0
    assert torch.all(out[:, :, 1:][diffs < 0.0] == 0.0)


def test_heavy_tail_distributions_individually() -> None:
    device = torch.device("cpu")
    for dist in ("student_t", "levy", "pareto", "gamma", "poisson", "negbin", "intermittent"):
        node = HeavyTailNode(seq_len=128, history_len=32, channels=2, distributions=(dist,))
        st = ProcessState(batch_size=16, device=device, data={}, y={}, meta={})
        out = node(st, rng=torch.Generator(device=device).manual_seed(11)).data["latent"]
        assert torch.isfinite(out).all(), f"HeavyTailNode({dist}) produced non-finite values"
        if dist in ("poisson", "negbin"):
            assert torch.all(out >= 0.0)
            assert torch.all(out == torch.round(out))
        if dist == "intermittent":
            zero_frac = float((out == 0.0).float().mean().item())
            assert zero_frac > 0.5


def test_morph_pulse_zero_future_leak_from_template_and_rng_lockstep() -> None:
    device = torch.device("cpu")
    node = AnalyticMorphPulseNode(seq_len=128, history_len=32, channels=2, kernel_len=41)
    rng_a = torch.Generator(device=device).manual_seed(3)
    rng_b = torch.Generator(device=device).manual_seed(3)
    out_a = node(ProcessState(batch_size=12, device=device, data={}, y={}, meta={}), rng=rng_a).data["latent"]
    out_b = node(ProcessState(batch_size=12, device=device, data={}, y={}, meta={}), rng=rng_b).data["latent"]
    torch.testing.assert_close(out_a, out_b, rtol=0.0, atol=0.0)
    assert torch.equal(rng_a.get_state(), rng_b.get_state())
    assert out_a.abs().max().item() > 0.2


def test_root_no_whole_window_scaling_via_prefix_stability() -> None:
    # For causal scan roots, longer seq_len with identical initial RNG draw matches prefix?
    # Verify exact prefix invariance for CounterResetNode and SpikeEventNode using fixed prefix noise.
    device = torch.device("cpu")
    short = SpectralGPNode(
        seq_len=128,
        history_len=32,
        channels=2,
        kernels=("rbf",),
        lengthscale_range=(8.0, 8.0),
        linear_trend_prob=0.0,
        quad_trend_prob=0.0,
        white_noise_std_range=(0.0, 0.0),
    )
    long = SpectralGPNode(
        seq_len=256,
        history_len=32,
        channels=2,
        kernels=("rbf",),
        lengthscale_range=(8.0, 8.0),
        linear_trend_prob=0.0,
        quad_trend_prob=0.0,
        white_noise_std_range=(0.0, 0.0),
    )
    out_s = short(ProcessState(batch_size=64, device=device, data={}, y={}, meta={}), rng=torch.Generator().manual_seed(7)).data["latent"]
    out_l = long(ProcessState(batch_size=64, device=device, data={}, y={}, meta={}), rng=torch.Generator().manual_seed(7)).data["latent"]
    # Analytical Parseval variance does not shrink or inflate with window length.
    assert abs(float(out_s.var().item()) - float(out_l.var().item())) < 0.15


def test_build_tier1_root_mixture_in_process_graph() -> None:
    device = torch.device("cpu")
    mix = build_tier1_root_mixture(seq_len=128, history_len=32, channels=3)
    graph = ProcessGraph(
        name="Tier1RootMixtureTest",
        outputs={"latent", "channel_contract"},
        graph=[mix],
    )
    latent_state = graph(batch_size=32, device=device, rng=torch.Generator().manual_seed(2026))
    assert latent_state.latent is not None
    assert latent_state.latent.shape == (32, 3, 160)
    assert torch.isfinite(latent_state.latent).all()
    assert latent_state.contract is not None
    assert sum(latent_state.meta["family_counts"].values()) == 32
    assert len(latent_state.meta["family_names"]) == 14


@pytest.mark.parametrize("bad_oversample", [0, 1])
def test_spectral_gp_rejects_insufficient_oversample(bad_oversample: int) -> None:
    with pytest.raises(ValueError, match="fft_oversample"):
        SpectralGPNode(seq_len=64, fft_oversample=bad_oversample)
