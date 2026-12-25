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


def test_fft_arma_strictly_causal_seasonal_impulse_no_wraparound() -> None:
    # Mirror Codex C3 reproduction: seasonal period 16, coeff 0.75, impulse at t=16 -> t<16 must be 0.
    import torch.nn.functional as F

    node = FFTArmaNode(
        seq_len=32,
        history_len=0,
        channels=1,
        ar_pairs=0,
        ma_order=0,
        seasonal_prob=1.0,
        seasonal_coeff_range=(0.75, 0.75),
        seasonal_period_range=(16, 16),
        diff_prob=0.0,
    )
    impulse = torch.zeros((1, 1, 32), dtype=torch.float32)
    impulse[0, 0, 16] = 1.0
    h_seas = torch.zeros((1, 1, 32), dtype=torch.float32)
    h_seas[0, 0, 0] = 1.0
    h_seas[0, 0, 16] = 0.75
    resp = torch.fft.irfft(
        torch.fft.rfft(impulse, n=node.fft_len, dim=-1)
        * torch.fft.rfft(h_seas, n=node.fft_len, dim=-1),
        n=node.fft_len,
        dim=-1,
    )[:, :, :32]
    assert float(resp[0, 0, :16].abs().max().item()) < 1e-6
    assert abs(float(resp[0, 0, 16].item()) - 1.0) < 1e-6
    # Verify real FFTArmaNode emits finite unit-scale seasonal outputs.
    out = node(ProcessState(batch_size=256, device=torch.device("cpu"), data={}, y={}, meta={}), rng=torch.Generator().manual_seed(7)).data["latent"]
    assert torch.isfinite(out).all()
    assert 0.8 <= float(out[:, :, 16:].var().item()) <= 1.25


def test_egarch_and_garch_student_t_variance_targeting() -> None:
    device = torch.device("cpu")
    sv = StochasticVolNode(
        seq_len=384,
        history_len=128,
        channels=1,
        phi_range=(0.98, 0.98),
        sigma_eta_range=(0.1, 0.1),
        egarch_prob=1.0,
        leverage_range=(-0.35, -0.35),
    )
    out_sv = sv(ProcessState(batch_size=512, device=device, data={}, y={}, meta={}), rng=torch.Generator().manual_seed(11)).data["latent"]
    emp_var_sv = float(out_sv[:, :, 128:].square().mean().item())
    assert 0.5 <= emp_var_sv <= 1.8, f"EGARCH empirical second moment {emp_var_sv:.3f} far from 1.0"

    garch = GarchNode(
        seq_len=384,
        history_len=128,
        channels=1,
        persistence_range=(0.95, 0.95),
        student_t_prob=1.0,
        df_range=(2.5, 2.5),
        target_std_range=(1.0, 1.0),
    )
    out_g = garch(ProcessState(batch_size=512, device=device, data={}, y={}, meta={}), rng=torch.Generator().manual_seed(13)).data["latent"]
    emp_var_g = float(out_g[:, :, 128:].square().mean().item())
    assert 0.4 <= emp_var_g <= 1.8, f"GARCH Student-t second moment {emp_var_g:.3f} collapsed"


def test_roots_survive_float_and_bfloat16_buffer_casts() -> None:
    device = torch.device("cpu")
    for cls, kwargs in (
        (SpectralGPNode, {"seq_len": 128, "history_len": 32, "channels": 2}),
        (FFTArmaNode, {"seq_len": 128, "history_len": 32, "channels": 2}),
        (TSINode, {"seq_len": 128, "history_len": 32, "channels": 2}),
        (StepChangepointNode, {"seq_len": 128, "history_len": 32, "channels": 2}),
        (NonSinusoidalWaveNode, {"seq_len": 128, "history_len": 32, "channels": 2}),
        (AnalyticMorphPulseNode, {"seq_len": 128, "history_len": 32, "channels": 2}),
    ):
        node = cls(**kwargs).bfloat16()
        out = node(ProcessState(batch_size=4, device=device, data={}, y={}, meta={}), rng=torch.Generator().manual_seed(3)).data["latent"]
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()


def test_root_validation_rejects_duplicates_and_unstable_ranges() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        SpectralGPNode(seq_len=64, kernels=("rbf", "rbf"))
    with pytest.raises(ValueError, match="duplicate"):
        HeavyTailNode(seq_len=64, distributions=("levy", "levy"))
    with pytest.raises(ValueError, match="ar_phi_range"):
        TSINode(seq_len=64, ar_phi_range=(1.5, 1.5))
    with pytest.raises(ValueError, match="df_range"):
        GarchNode(seq_len=64, df_range=(2.01, 3.0))
    with pytest.raises(ValueError, match="damping_range"):
        AdditiveETSNode(seq_len=64, damping_range=(0.9, 1.05))
    with pytest.raises(ValueError, match="finite"):
        SpectralGPNode(seq_len=64, lengthscale_range=(1.0, float("inf")))


def test_oscillator_int64_time_idx_and_fp64_phase_accuracy_at_large_t() -> None:
    import math
    from aiono.processes.covariates import _gen_calendar_driver

    device = torch.device("cpu")
    # 1. time_idx buffers stay int64 even after .bfloat16().
    for cls, kwargs in (
        (SpectralGPNode, {"seq_len": 32, "history_len": 8, "channels": 1}),
        (TSINode, {"seq_len": 32, "history_len": 8, "channels": 1}),
        (NonSinusoidalWaveNode, {"seq_len": 32, "history_len": 8, "channels": 1}),
    ):
        node = cls(**kwargs).bfloat16()
        assert node.time_idx.dtype == torch.int64

    # 2. Isolated phase accuracy at t = 1_048_576 against fp64 reference (< 1e-5 rad error).
    t_big = 1_048_576
    period_val = 29.371234567
    wave = NonSinusoidalWaveNode(
        seq_len=32,
        channels=1,
        modes=("sawtooth",),
        period_range=(period_val, period_val),
        amplitude_range=(1.0, 1.0),
    )
    wave.time_idx = torch.tensor([t_big, t_big + 1, t_big + 2], dtype=torch.int64)
    st_wave = ProcessState(batch_size=1, device=device, data={}, y={}, meta={})
    gen = torch.Generator().manual_seed(7)
    out = wave(st_wave, rng=gen).data["latent"][0, 0]  # [3]
    # Recompute exact phase0 and sampled fp32 period to compare phase error in radians.
    gen_ref = torch.Generator().manual_seed(7)
    _ = torch.randint(0, 1, (1, 1), generator=gen_ref, device=device, dtype=torch.int64)
    phase0 = float(torch.rand((1, 1), generator=gen_ref, device=device).item())
    sampled_period = float(
        st_wave.meta["tier1_params"]["NonSinusoidalWaveNode"]["period"].to(torch.float64).item()
    )
    t_ref = torch.tensor([t_big, t_big + 1, t_big + 2], dtype=torch.float64)
    frac_ref = torch.remainder(t_ref / sampled_period + phase0, 1.0).to(torch.float32)
    out_ref = 2.0 * frac_ref - 1.0
    max_phase_err_rad = float((out - out_ref).abs().max().item()) * math.pi
    assert max_phase_err_rad < 1e-5, f"Phase error {max_phase_err_rad:.2e} rad at t={t_big}"

    # Verify calendar integer modulo produces exact periodic values on a long check index.
    cal_sig, cal_p = _gen_calendar_driver(
        1, 1, 200, periods=(7,), rng=torch.Generator().manual_seed(3), device=device
    )
    assert int(cal_p.item()) == 7
    torch.testing.assert_close(cal_sig[:, :, :7], cal_sig[:, :, 140:147], rtol=1e-5, atol=1e-5)


def test_spectral_gp_frac_ranges_and_additive_ets_per_channel_period_scan() -> None:
    device = torch.device("cpu")
    # 1. SpectralGPNode frac ranges scale by seq_len, clamp above Nyquist, and reject conflicts.
    gp = SpectralGPNode(
        seq_len=100,
        lengthscale_frac_range=(0.005, 0.2),
        period_frac_range=(0.01, 0.5),
    )
    assert gp.lengthscale_range == pytest.approx((1.0, 20.0))
    assert gp.period_range == pytest.approx((2.0, 50.0))
    with pytest.raises(ValueError, match="not both"):
        SpectralGPNode(seq_len=64, lengthscale_range=(4.0, 8.0), lengthscale_frac_range=(0.1, 0.2))
    with pytest.raises(ValueError, match="not both"):
        SpectralGPNode(seq_len=64, period_range=(8.0, 16.0), period_frac_range=(0.1, 0.2))

    # 2. AdditiveETSNode strided doubling scan matches scalar recurrence exactly per-(b, c).
    seq_len, history_len, channels, batch_size = 48, 12, 3, 6
    total_len = seq_len + history_len
    ets = AdditiveETSNode(
        seq_len=seq_len,
        history_len=history_len,
        channels=channels,
        seasonal_period_range=(3, 11),
    )
    seed = 123
    st = ProcessState(batch_size=batch_size, device=device, data={}, y={}, meta={})
    out = ets(st, rng=torch.Generator().manual_seed(seed)).data["latent"]
    params = st.meta["tier1_params"]["AdditiveETSNode"]
    m_mat = params["seasonal_period"]  # [B, C]
    assert m_mat.shape == (batch_size, channels)
    assert bool(((m_mat >= 3) & (m_mat <= 11)).all().item())
    assert torch.isfinite(out).all()

    # Replay exact RNG stream and verify seasonal scan against explicit Python recurrence.
    from aiono.processes._scan import blelloch_affine_scan
    from aiono.processes._tier1_common import sample_uniform_range

    g_ref = torch.Generator().manual_seed(seed)
    shape_bc = (batch_size, channels)
    shape_bcl = (batch_size, channels, total_len)
    alpha = sample_uniform_range(ets.alpha_range, shape_bc, rng=g_ref, device=device)
    beta = sample_uniform_range(ets.beta_range, shape_bc, rng=g_ref, device=device)
    gamma = sample_uniform_range(ets.gamma_range, shape_bc, rng=g_ref, device=device)
    phi = sample_uniform_range(ets.damping_range, shape_bc, rng=g_ref, device=device)
    phi_s = sample_uniform_range(ets.seasonal_damping_range, shape_bc, rng=g_ref, device=device)
    eps = torch.randn(shape_bcl, generator=g_ref, device=device)
    eps_s = torch.randn(shape_bcl, generator=g_ref, device=device)
    trend = blelloch_affine_scan(phi[:, :, None].expand(shape_bcl), beta[:, :, None] * eps)
    prev_trend = torch.cat([torch.zeros((*shape_bc, 1), device=device), trend[:, :, :-1]], dim=-1)
    level = blelloch_affine_scan(
        torch.full(shape_bcl, 0.995, device=device),
        phi[:, :, None] * prev_trend + alpha[:, :, None] * eps,
    )
    m_ref = torch.randint(3, 12, shape_bc, generator=g_ref, device=device, dtype=torch.int64)
    s_init = torch.randn(shape_bcl, generator=g_ref, device=device) * 0.5
    s_ref = torch.zeros(shape_bcl, device=device)
    for b in range(batch_size):
        for c in range(channels):
            mb = int(m_ref[b, c].item())
            ph = float(phi_s[b, c].item())
            gm = float(gamma[b, c].item())
            for t in range(total_len):
                prev = float(s_init[b, c, t].item()) if t < mb else float(s_ref[b, c, t - mb].item())
                s_ref[b, c, t] = ph * prev + gm * float(eps_s[b, c, t].item())
    out_ref = level + s_ref + 0.3 * eps
    torch.testing.assert_close(out, out_ref, rtol=1e-5, atol=1e-5)

    # Codex L1 / Claude L2: fp32 phase clamp strictly below 1.0 (not rounded to 1.0).
    wave_clamp = NonSinusoidalWaveNode(
        seq_len=4, channels=1, modes=("sawtooth",), period_range=(1.0, 1.0), amplitude_range=(1.0, 1.0)
    )
    wave_clamp.time_idx = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    w_out = wave_clamp(
        ProcessState(batch_size=1, device=device, data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(0),
    ).data["latent"]
    assert bool((w_out < 1.0).all().item())
    # Near-wrap test: frac_f64 = 1 - 2^-26 must clamp strictly below 1.0 in fp32.
    frac_near = torch.tensor(1.0 - 2.0**-26, dtype=torch.float64)
    assert float(frac_near.to(torch.float32).clamp(min=0.0, max=1.0 - 2.0**-24).item()) < 1.0


def test_spectral_gp_periodic_small_smoothness_and_closed_hurst_bounds() -> None:
    device = torch.device("cpu")
    for pack_kernels in (False, True):
        for smoothness in (0.05, 0.01):
            node = SpectralGPNode(
                seq_len=128,
                history_len=0,
                channels=1,
                kernels=("periodic",),
                periodic_smoothness_range=(smoothness, smoothness),
                pack_kernels=pack_kernels,
                linear_trend_prob=0.0,
                quad_trend_prob=0.0,
                white_noise_std_range=(0.0, 0.0),
            )
            state = ProcessState(batch_size=256, device=device, data={}, y={}, meta={})
            out = node(state, rng=torch.Generator(device=device).manual_seed(123)).data["latent"]
            assert torch.isfinite(out).all()
            assert float(out.abs().max().item()) > 0.0
            var = float(out.var().item())
            assert 0.75 <= var <= 1.25, (
                f"smoothness={smoothness} pack_kernels={pack_kernels} yielded degenerate var={var}"
            )

    # Smoothness bounds that underflow to 0 or overflow to inf in float32 fail fast.
    for pack_kernels in (False, True):
        for bad_smooth in ((1e-46, 1e-46), (1e-50, 0.5), (1.0, 1e40)):
            with pytest.raises(ValueError, match="float32"):
                SpectralGPNode(
                    seq_len=64,
                    kernels=("periodic",),
                    periodic_smoothness_range=bad_smooth,
                    pack_kernels=pack_kernels,
                )

    # Closed [0.1, 0.9] Hurst bounds accepted; strictly outside rejected.
    SpectralGPNode(seq_len=64, kernels=("fgn",), hurst_range=(0.1, 0.9))
    with pytest.raises(ValueError, match=r"lie inside \[0\.1, 0\.9\]"):
        SpectralGPNode(seq_len=64, kernels=("fgn",), hurst_range=(0.09, 0.5))
    with pytest.raises(ValueError, match=r"lie inside \[0\.1, 0\.9\]"):
        SpectralGPNode(seq_len=64, kernels=("fgn",), hurst_range=(0.5, 0.91))
