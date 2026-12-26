"""Tests for Phase 6C (Wave P1-C) roots, coupling, planner, and observation/augmentation views."""

from __future__ import annotations

import hashlib
import math

import pytest
import torch

from aiono.processes.gp import EXTENDED_GP_KERNELS, SUPPORTED_GP_KERNELS, SpectralGPNode
from aiono.processes.graph import ProcessState
from aiono.processes.stochastic import (
    AdditiveETSNode,
    DEFAULT_WAVE_MODES,
    FFTArmaNode,
    NonSinusoidalWaveNode,
    SUPPORTED_WAVE_MODES,
)


def _tensor_digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def _empty_state(batch_size: int, device: torch.device | None = None) -> ProcessState:
    return ProcessState(
        batch_size=batch_size,
        device=device or torch.device("cpu"),
        data={},
        y={},
        meta={},
    )


# ---------------------------------------------------------------------------
# Commit 1: Extended Tier-1 Online Roots
# ---------------------------------------------------------------------------


def test_commit1_legacy_default_golden_parity() -> None:
    import platform
    import sys

    assert len(SUPPORTED_GP_KERNELS) == 7
    assert EXTENDED_GP_KERNELS == SUPPORTED_GP_KERNELS + ("rq",)
    assert DEFAULT_WAVE_MODES == ("sawtooth", "square", "triangle", "rhythm_mix")
    assert SUPPORTED_WAVE_MODES == DEFAULT_WAVE_MODES + ("polyrhythm", "am_fm")

    gp_u = SpectralGPNode(seq_len=128, history_len=32, channels=4, pack_kernels=False)
    assert sorted(gp_u.state_dict().keys()) == [
        "dh_lags",
        "kernel_probs",
        "omega",
        "time_idx",
        "time_rel",
    ]
    st_gpu = gp_u(_empty_state(6), rng=torch.Generator().manual_seed(101))
    is_mac_arm = sys.platform == "darwin" and platform.machine() == "arm64"
    if is_mac_arm:
        # Updated for float64 log-space softmax periodic weights (max diff 2.38e-7 vs prior float32 exp).
        assert _tensor_digest(st_gpu.data["latent"]) == "d9ec09a9acd8a579"
    st_gpu_r = gp_u(_empty_state(6), rng=torch.Generator().manual_seed(101))
    assert st_gpu.data["latent"].shape == (6, 4, 160)
    assert st_gpu.data["latent"].dtype == torch.float32
    assert torch.isfinite(st_gpu.data["latent"]).all()
    assert torch.equal(st_gpu.data["latent"], st_gpu_r.data["latent"])
    d_gpu = st_gpu.data["latent"].to(torch.float64)
    assert abs(d_gpu.mean().item() - 0.0556856444) < 1e-4
    assert abs(d_gpu.std().item() - 0.9921789035) < 1e-4
    assert abs(d_gpu.norm().item() - 61.5718431772) < 1e-3
    assert (
        _tensor_digest(st_gpu.meta["tier1_params"]["SpectralGPNode"]["kernel_ids"])
        == "f446ea3277198d2e"
    )
    assert "rq_alpha" not in st_gpu.meta["tier1_params"]["SpectralGPNode"]
    assert "secondary_kernel_ids" not in st_gpu.meta["tier1_params"]["SpectralGPNode"]

    gp_p = SpectralGPNode(seq_len=128, history_len=32, channels=4, pack_kernels=True)
    st_gpp = gp_p(_empty_state(6), rng=torch.Generator().manual_seed(101))
    if is_mac_arm:
        # Updated for float64 log-space softmax periodic weights (max diff 1.19e-7 vs prior float32 exp).
        assert _tensor_digest(st_gpp.data["latent"]) == "2077ec5bd599cfad"
    st_gpp_r = gp_p(_empty_state(6), rng=torch.Generator().manual_seed(101))
    assert st_gpp.data["latent"].shape == (6, 4, 160)
    assert torch.isfinite(st_gpp.data["latent"]).all()
    assert torch.equal(st_gpp.data["latent"], st_gpp_r.data["latent"])
    d_gpp = st_gpp.data["latent"].to(torch.float64)
    assert abs(d_gpp.mean().item() - (-0.0765878806)) < 1e-4
    assert abs(d_gpp.std().item() - 0.8587215409) < 1e-4
    assert abs(d_gpp.norm().item() - 53.4173493218) < 1e-3
    assert (
        _tensor_digest(st_gpp.meta["tier1_params"]["SpectralGPNode"]["kernel_ids"])
        == "44d0957b41c65795"
    )

    # Strict legacy state_dict round-trip
    gp_reload = SpectralGPNode(seq_len=128, history_len=32, channels=4)
    gp_reload.load_state_dict(gp_u.state_dict(), strict=True)

    arma = FFTArmaNode(seq_len=128, history_len=32, channels=4, diff_prob=0.3)
    st_arma = arma(_empty_state(6), rng=torch.Generator().manual_seed(102))
    if is_mac_arm:
        assert _tensor_digest(st_arma.data["latent"]) == "8e4f583c77840b8f"
    st_arma_r = arma(_empty_state(6), rng=torch.Generator().manual_seed(102))
    assert st_arma.data["latent"].shape == (6, 4, 160)
    assert torch.isfinite(st_arma.data["latent"]).all()
    assert torch.equal(st_arma.data["latent"], st_arma_r.data["latent"])
    d_arma = st_arma.data["latent"].to(torch.float64)
    assert abs(d_arma.mean().item() - (-0.0008949324)) < 1e-4
    assert abs(d_arma.std().item() - 0.8634618888) < 1e-4
    assert abs(d_arma.norm().item() - 53.4998375068) < 1e-3

    ets = AdditiveETSNode(seq_len=128, history_len=32, channels=4)
    st_ets = ets(_empty_state(6), rng=torch.Generator().manual_seed(103))
    if is_mac_arm:
        assert _tensor_digest(st_ets.data["latent"]) == "9377aa5012f2ded6"
    st_ets_r2 = ets(_empty_state(6), rng=torch.Generator().manual_seed(103))
    assert st_ets.data["latent"].shape == (6, 4, 160)
    assert torch.isfinite(st_ets.data["latent"]).all()
    assert torch.equal(st_ets.data["latent"], st_ets_r2.data["latent"])
    d_ets = st_ets.data["latent"].to(torch.float64)
    assert abs(d_ets.mean().item() - (-1.2081416754)) < 1e-4
    assert abs(d_ets.std().item() - 3.9167416132) < 1e-4
    assert abs(d_ets.norm().item() - 253.9654867057) < 1e-3

    ets_r = AdditiveETSNode(
        seq_len=128, history_len=32, channels=4, seasonal_period_range=(8, 24)
    )
    st_ets_r = ets_r(_empty_state(6), rng=torch.Generator().manual_seed(103))
    if is_mac_arm:
        assert _tensor_digest(st_ets_r.data["latent"]) == "5bf637ddb975bcef"
    st_ets_rr = ets_r(_empty_state(6), rng=torch.Generator().manual_seed(103))
    assert st_ets_r.data["latent"].shape == (6, 4, 160)
    assert torch.isfinite(st_ets_r.data["latent"]).all()
    assert torch.equal(st_ets_r.data["latent"], st_ets_rr.data["latent"])
    d_etsr = st_ets_r.data["latent"].to(torch.float64)
    assert abs(d_etsr.mean().item() - (-1.1979913383)) < 1e-4
    assert abs(d_etsr.std().item() - 3.9382201815) < 1e-4
    assert abs(d_etsr.norm().item() - 255.0536695837) < 1e-3

    wave = NonSinusoidalWaveNode(seq_len=128, history_len=32, channels=4)
    st_wave = wave(_empty_state(6), rng=torch.Generator().manual_seed(104))
    if is_mac_arm:
        assert _tensor_digest(st_wave.data["latent"]) == "20f4155a66a472de"
    st_wave_r = wave(_empty_state(6), rng=torch.Generator().manual_seed(104))
    assert st_wave.data["latent"].shape == (6, 4, 160)
    assert torch.isfinite(st_wave.data["latent"]).all()
    assert torch.equal(st_wave.data["latent"], st_wave_r.data["latent"])
    d_wave = st_wave.data["latent"].to(torch.float64)
    assert abs(d_wave.mean().item() - (-0.0785226247)) < 1e-4
    assert abs(d_wave.std().item() - 0.6516592813) < 1e-4
    assert abs(d_wave.norm().item() - 40.6687315587) < 1e-3
    assert (
        _tensor_digest(st_wave.meta["tier1_params"]["NonSinusoidalWaveNode"]["mode_ids"])
        == "e59a151a0a96f6c4"
    )


@pytest.mark.parametrize("alpha", [0.3, 0.5, 1.5, 4.0])
@pytest.mark.parametrize("pack_kernels", [False, True])
def test_spectral_gp_rq_circulant_exact_covariance(
    alpha: float, pack_kernels: bool
) -> None:
    ell = 8.0
    node = SpectralGPNode(
        seq_len=128,
        history_len=0,
        channels=8,
        kernels=("rq",),
        lengthscale_range=(ell, ell),
        alpha_range=(alpha, alpha),
        linear_trend_prob=0.0,
        quad_trend_prob=0.0,
        white_noise_std_range=(0.0, 0.0),
        pack_kernels=pack_kernels,
    )
    st = node(_empty_state(256), rng=torch.Generator().manual_seed(123))
    x = st.data["latent"].reshape(-1, 128).to(dtype=torch.float64)  # [2048, 128]
    assert torch.isfinite(x).all()
    for lag in (0, 2, 5, 12, 24):
        emp_cov = (x[:, : 128 - lag] * x[:, lag:]).mean().item()
        exact_cov = (1.0 + (lag * lag) / (2.0 * alpha * ell * ell)) ** (-alpha)
        assert abs(emp_cov - exact_cov) < 0.06, (
            f"alpha={alpha} packed={pack_kernels} lag={lag}: emp={emp_cov:.4f} vs exact={exact_cov:.4f}"
        )


@pytest.mark.parametrize("pack_kernels", [False, True])
def test_spectral_gp_compositional_excludes_fbm_and_preserves_unit_var(
    pack_kernels: bool,
) -> None:
    node = SpectralGPNode(
        seq_len=128,
        history_len=0,
        channels=6,
        kernels=EXTENDED_GP_KERNELS,
        compositional_prob=1.0,
        compositional_ops=("add", "mul"),
        linear_trend_prob=0.0,
        quad_trend_prob=0.0,
        white_noise_std_range=(0.0, 0.0),
        pack_kernels=pack_kernels,
    )
    st = node(_empty_state(64), rng=torch.Generator().manual_seed(7))
    x = st.data["latent"]
    assert torch.isfinite(x).all()
    meta = st.meta["tier1_params"]["SpectralGPNode"]
    fbm_idx = node.kernels.index("fbm")
    assert not bool((meta["secondary_kernel_ids"] == fbm_idx).any().item())
    assert not bool(
        (meta["composition_active"] & (meta["kernel_ids"] == fbm_idx)).any().item()
    )
    active_stat = meta["composition_active"]
    assert active_stat.any()
    var_stat = x[active_stat].var(unbiased=False).item()
    assert 0.75 < var_stat < 1.25, f"Expected ~unit variance, got {var_stat:.3f}"


def test_spectral_gp_compositional_only_fbm_raises() -> None:
    with pytest.raises(ValueError, match="stationary"):
        SpectralGPNode(seq_len=64, kernels=("fbm",), compositional_prob=0.5)


def test_fft_arma_arfima_real_pole_seasonal_ma_smooth_across_half() -> None:
    # Unified finite-horizon IR norm must stay smooth across d = 0.5 and mutually exclusive with diff_prob.
    vars_by_d: dict[float, float] = {}
    for d_val in (0.45, 0.49, 0.50, 0.51, 0.55):
        node = FFTArmaNode(
            seq_len=256,
            history_len=0,
            channels=4,
            ar_pairs=0,
            ma_order=0,
            seasonal_prob=0.0,
            frac_diff_prob=1.0,
            frac_diff_d_range=(d_val, d_val),
            diff_prob=1.0,
        )
        st = node(_empty_state(32), rng=torch.Generator().manual_seed(17))
        x = st.data["latent"]
        assert torch.isfinite(x).all()
        # End-of-window variance stays O(1) without jumping at d=0.5.
        vars_by_d[d_val] = x[:, :, -1].var(unbiased=False).item()
        assert 0.5 < vars_by_d[d_val] < 1.6

    assert abs(vars_by_d[0.49] - vars_by_d[0.51]) < 0.25

    # Real pole (including negative phi) + seasonal MA coupled with seasonal AR
    node_mix = FFTArmaNode(
        seq_len=128,
        history_len=32,
        channels=4,
        ar_pairs=1,
        ma_order=1,
        seasonal_prob=1.0,
        seasonal_coeff_range=(0.75, 0.75),
        seasonal_period_range=(8, 8),
        real_pole_prob=1.0,
        real_pole_range=(-0.85, 0.85),
        seasonal_ma_prob=1.0,
        seasonal_ma_coeff_range=(-0.6, 0.6),
        frac_diff_prob=0.5,
    )
    st_mix = node_mix(_empty_state(32), rng=torch.Generator().manual_seed(19))
    assert torch.isfinite(st_mix.data["latent"]).all()
    meta_mix = st_mix.meta["tier1_params"]["FFTArmaNode"]
    assert "real_pole_phi" in meta_mix
    assert "seasonal_ma_coeff" in meta_mix
    assert "frac_diff_d" in meta_mix

    # Verify seasonal AR + MA energy matches joint impulse response (not separable product).
    for theta in (-0.6, 0.6):
        n_s = FFTArmaNode(
            seq_len=256,
            history_len=0,
            channels=4,
            ar_pairs=0,
            ma_order=0,
            seasonal_prob=1.0,
            seasonal_coeff_range=(0.75, 0.75),
            seasonal_period_range=(8, 8),
            seasonal_ma_prob=1.0,
            seasonal_ma_coeff_range=(theta, theta),
        )
        st_s = n_s(_empty_state(64), rng=torch.Generator().manual_seed(23))
        end_var = st_s.data["latent"][:, :, -1].var(unbiased=False).item()
        assert 0.7 < end_var < 1.35, f"theta={theta} end_var={end_var:.3f}"


def test_additive_ets_double_seasonal_and_log_multiplicative() -> None:
    node = AdditiveETSNode(
        seq_len=128,
        history_len=32,
        channels=4,
        seasonal_period_range=(7, 12),
        secondary_seasonal_period_range=(20, 32),
        multiplicative_prob=1.0,
        log_clamp_abs=3.5,
    )
    st = node(_empty_state(8), rng=torch.Generator().manual_seed(29))
    x = st.data["latent"]
    assert torch.isfinite(x).all()
    assert (x > 0.0).all()
    assert x.max().item() <= math.exp(3.5) + 1e-4
    assert x.min().item() >= math.exp(-3.5) - 1e-4
    meta = st.meta["tier1_params"]["AdditiveETSNode"]
    assert "secondary_seasonal_period" in meta
    assert bool(meta["multiplicative_active"].all().item())


def test_non_sinusoidal_wave_polyrhythm_and_am_fm() -> None:
    node = NonSinusoidalWaveNode(
        seq_len=256,
        history_len=32,
        channels=6,
        modes=("polyrhythm", "am_fm"),
    )
    st = node(_empty_state(8), rng=torch.Generator().manual_seed(31))
    x = st.data["latent"]
    assert torch.isfinite(x).all()
    assert x.abs().max().item() < 3.0
    # Verify non-trivial energy across all channels
    assert (x.std(dim=-1) > 0.2).all()


# ---------------------------------------------------------------------------
# Commit 2: Tropical/Reflected Scans, Registry & Dedicated Tier-1 Roots
# ---------------------------------------------------------------------------


def test_lindley_and_reflected_affine_scans_parity_and_causality() -> None:
    from aiono.processes._scan import (
        blelloch_lindley_scan,
        blelloch_reflected_affine_scan,
    )

    # Empty and singleton edge cases
    empty = torch.empty((2, 3, 0), dtype=torch.float64)
    assert blelloch_lindley_scan(empty).shape == (2, 3, 0)
    assert blelloch_reflected_affine_scan(empty, empty).shape == (2, 3, 0)

    gen = torch.Generator().manual_seed(41)
    delta = torch.randn((4, 3, 128), generator=gen, dtype=torch.float64)
    y0 = torch.rand((4, 3), generator=gen, dtype=torch.float64) * 2.0
    out_l = blelloch_lindley_scan(delta, y0=y0)
    ref_l = torch.empty_like(out_l)
    cur = y0.clone()
    for t in range(delta.shape[-1]):
        cur = torch.maximum(cur + delta[..., t], torch.zeros_like(cur))
        ref_l[..., t] = cur
    assert torch.allclose(out_l, ref_l, atol=1e-11, rtol=1e-11)

    # Singleton
    one_d = delta[..., :1]
    assert torch.allclose(blelloch_lindley_scan(one_d, y0=y0), ref_l[..., :1], atol=1e-12)

    # Bit-exact future-perturbation invariance
    delta_pert = delta.clone()
    delta_pert[..., 64:] += 100.0
    out_l_pert = blelloch_lindley_scan(delta_pert, y0=y0)
    assert torch.equal(out_l[..., :64], out_l_pert[..., :64])

    # Reflected affine scan: Q_t = max(0, a_t Q_{t-1} + b_t), a_t >= 0
    a = torch.rand((4, 3, 128), generator=gen, dtype=torch.float64) * 0.98
    b = torch.randn((4, 3, 128), generator=gen, dtype=torch.float64)
    out_r = blelloch_reflected_affine_scan(a, b, y0=y0)
    ref_r = torch.empty_like(out_r)
    cur_r = y0.clone()
    for t in range(a.shape[-1]):
        cur_r = torch.maximum(a[..., t] * cur_r + b[..., t], torch.zeros_like(cur_r))
        ref_r[..., t] = cur_r
    assert torch.allclose(out_r, ref_r, atol=1e-11, rtol=1e-11)
    b_pert = b.clone()
    b_pert[..., 64:] -= 500.0
    assert torch.equal(
        out_r[..., :64], blelloch_reflected_affine_scan(a, b_pert, y0=y0)[..., :64]
    )


def test_fluid_queue_conservation_latency_and_guard() -> None:
    from aiono.core.types import ChannelContract, InterventionSpec
    from aiono.processes.covariates import CovariateDriversNode, CovariateEffectsNode
    from aiono.processes.graph import PackedMixtureNode, Parallel, ProcessGraph, Scope, Switch
    from aiono.processes.roots_v2 import FluidQueueNode, QUEUE_OBSERVABLES

    # Check exact physical conservation + no double-counted latency on simulated queue
    fq = FluidQueueNode(seq_len=128, history_len=32, channels=5, coupled_observables=True)
    obs_dict = fq._simulate_queues(4, 1, rng=torch.Generator().manual_seed(55), device=torch.device("cpu"))
    b_t = obs_dict["backlog"].to(torch.float64)
    srv = obs_dict["served"].to(torch.float64)
    util = obs_dict["utilization"].to(torch.float64)
    lat = obs_dict["latency"].to(torch.float64)
    spd = obs_dict["speed"].to(torch.float64)
    assert (b_t >= 0.0).all()
    assert (util >= 0.0).all() and (util <= 1.0).all()
    assert (spd >= fq.service_floor - 1e-6).all()
    assert (srv <= spd + 1e-5).all()
    assert torch.allclose(util, (srv / (spd + 1e-8)).clamp(0.0, 1.0), atol=1e-5)
    # Workload implied by latency is Q_{t-1} + A_t; must equal Q_t + served_t
    workload_from_lat = lat * (spd + 1e-8)
    assert torch.allclose(workload_from_lat, b_t + srv, atol=1e-4, rtol=1e-4)

    # C < 5 and C > 5
    for c in (3, 7):
        st_c = FluidQueueNode(seq_len=64, channels=c, coupled_observables=True)(
            _empty_state(4), rng=torch.Generator().manual_seed(56)
        )
        ids = st_c.meta["fluid_queue_coupled"]["observable_ids"]
        assert ids.shape == (4, c)
        if c <= 5:
            assert all(len(set(row.tolist())) == c for row in ids)
        else:
            assert all(set(row.tolist()) == set(range(len(QUEUE_OBSERVABLES))) for row in ids)

    # Independent mode does NOT mark upstream coupled -> do(target) allowed
    g_indep = ProcessGraph(
        name="fq_indep",
        outputs={"latent", "channel_contract"},
        graph=[
            FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=False),
            CovariateDriversNode(seq_len=64, history_len=32, num_covariates=3),
            CovariateEffectsNode(history_len=32, max_lag=8),
        ],
    )
    iv = (InterventionSpec(target_channel=0, mode="zero"),)
    ls_ok = g_indep(batch_size=2, device=torch.device("cpu"), rng=torch.Generator().manual_seed(57), interventions=iv)
    assert torch.isfinite(ls_ok.latent).all()

    # Coupled mode blocks do(target) directly and through Switch, Parallel, Scope, PackedMixtureNode
    def _coupled_effects_graph(wrapped_root):
        return ProcessGraph(
            name="fq_coupled",
            outputs={"latent", "channel_contract"},
            graph=[
                wrapped_root,
                CovariateDriversNode(seq_len=64, history_len=32, num_covariates=3),
                CovariateEffectsNode(history_len=32, max_lag=8),
            ],
        )

    fq_direct = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)
    with pytest.raises(ValueError, match="fluid_queue_coupled"):
        _coupled_effects_graph(fq_direct)(
            batch_size=2, device=torch.device("cpu"), rng=torch.Generator().manual_seed(58), interventions=iv
        )

    from aiono.processes.graph import Seq

    # Switch / Scope / Parallel / PackedMixtureNode
    st_sw = Switch(
        label_key="sel",
        cases={1: FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)},
        default=SpectralGPNode(seq_len=64, history_len=32, channels=2),
    )
    sw_seq = Seq(
        [
            st_sw,
            CovariateDriversNode(seq_len=64, history_len=32, num_covariates=3),
            CovariateEffectsNode(history_len=32, max_lag=8),
        ]
    )
    with pytest.raises(ValueError, match="fluid_queue_coupled"):
        sw_seq(
            ProcessState(
                batch_size=2,
                device=torch.device("cpu"),
                data={},
                y={"sel": torch.tensor([0, 1], dtype=torch.int64)},
                meta={},
                interventions=iv,
            ),
            rng=torch.Generator().manual_seed(58),
        )

    sc_op = Scope(
        prefix="inner",
        op=FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
    )
    sc_st = sc_op(_empty_state(2), rng=torch.Generator().manual_seed(58))
    assert "fluid_queue_coupled" in sc_st.meta["_upstream_coupling_keys"]

    par_op = Parallel(
        branches={"a": FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)}
    )
    par_st = par_op(_empty_state(2), rng=torch.Generator().manual_seed(58))
    assert "fluid_queue_coupled" in par_st.meta["_upstream_coupling_keys"]

    pm_root = PackedMixtureNode(
        families={
            "q": FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
            "gp": SpectralGPNode(seq_len=64, history_len=32, channels=2),
        },
        output_keys={"latent", "channel_contract"},
        history_len=32,
    )
    with pytest.raises(ValueError, match="fluid_queue_coupled"):
        _coupled_effects_graph(pm_root)(
            batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(59), interventions=iv
        )


def test_intermittent_demand_and_forecast_pfn_roots() -> None:
    from aiono.processes.roots_v2 import ForecastPFNNode, IntermittentDemandNode

    imd = IntermittentDemandNode(seq_len=128, history_len=32, channels=6)
    st_i = imd(_empty_state(8), rng=torch.Generator().manual_seed(61))
    x_i = st_i.data["latent"]
    assert torch.isfinite(x_i).all()
    assert (x_i >= 0.0).all()
    assert (x_i == 0.0).any()

    fpfn = ForecastPFNNode(seq_len=128, history_len=32, channels=4, weibull_prob=0.5)
    st_f = fpfn(_empty_state(8), rng=torch.Generator().manual_seed(62))
    x_f = st_f.data["latent"]
    assert torch.isfinite(x_f).all()
    assert (x_f > 0.0).all()


def test_per_channel_root_mixture_and_permutation_and_mixup() -> None:
    from aiono.core.types import LatentState
    from aiono.processes.calendar import CalendarProfileNode
    from aiono.processes.covariates import CovariateDriversNode, CovariateEffectsNode
    from aiono.processes.graph import PackedMixtureNode, ProcessGraph
    from aiono.processes.roots_v2 import (
        FluidQueueNode,
        ForecastPFNNode,
        PerChannelRootMixtureNode,
        RootDirichletMixupNode,
    )
    from aiono.views.artifacts import VariatePermutationView
    from aiono.views.dense import DenseLatentView

    # Rejects calendar_timeline child
    with pytest.raises(ValueError, match="calendar_timeline"):
        bad = PerChannelRootMixtureNode(
            families={"cal": CalendarProfileNode(seq_len=64, history_len=16, channels=1)},
            channels=2,
        )
        bad(_empty_state(2), rng=torch.Generator().manual_seed(63))

    # Rejects channels != 1
    with pytest.raises(ValueError, match="channels=1"):
        PerChannelRootMixtureNode(
            families={"gp": SpectralGPNode(seq_len=64, channels=2)},
            channels=2,
        )

    # Default emit_family_label=False works seamlessly inside PackedMixtureNode
    mix = PerChannelRootMixtureNode(
        families={
            "gp": lambda: SpectralGPNode(seq_len=64, history_len=16, channels=1),
            "pfn": lambda: ForecastPFNNode(seq_len=64, history_len=16, channels=1),
        },
        channels=4,
        schedule_mode="deterministic_quota",
        emit_family_label=False,
    )
    outer_pm = PackedMixtureNode(
        families={
            "mixed": mix,
            "gp": SpectralGPNode(seq_len=64, history_len=16, channels=4),
        },
        output_keys={"latent", "channel_contract"},
        history_len=16,
    )
    st_pm = outer_pm(_empty_state(6), rng=torch.Generator().manual_seed(64))
    assert st_pm.data["latent"].shape == (6, 4, 80)
    assert "channel_root_family" not in st_pm.y

    # emit_family_label=True permutes cleanly with VariatePermutationView (including partial root width)
    mix_lbl = PerChannelRootMixtureNode(
        families={
            "gp": SpectralGPNode(seq_len=64, history_len=16, channels=1),
            "pfn": ForecastPFNNode(seq_len=64, history_len=16, channels=1),
        },
        channels=3,
        emit_family_label=True,
    )
    st_lbl = mix_lbl(_empty_state(4), rng=torch.Generator().manual_seed(65))
    orig_rf = st_lbl.y["channel_root_family"].clone()
    ls = LatentState(
        centers=torch.zeros(4, 1),
        latent=st_lbl.data["latent"],
        events=None,
        y=st_lbl.y,
        meta=st_lbl.meta,
        contract=st_lbl.data["channel_contract"],
    )
    obs = DenseLatentView()(ls)
    perm_view = VariatePermutationView()
    obs_p = perm_view(obs, rng=torch.Generator().manual_seed(66))
    perm = obs_p.meta["perm"]
    assert torch.equal(obs_p.y["channel_root_family"], torch.gather(orig_rf, dim=1, index=perm))

    # Observation.slice_batch handles per_channel_root_mixture cleanly
    obs_sl = obs.slice_batch(torch.tensor([3, 1], dtype=torch.int64))
    assert obs_sl.meta["process"]["per_channel_root_mixture"]["channel_root_family"].shape == (2, 3)

    # RootDirichletMixupNode preserves unit-ish variance and upstream coupling guard
    mixup_gp = RootDirichletMixupNode(
        base_root=SpectralGPNode(
            seq_len=128,
            history_len=0,
            channels=2,
            kernels=("rbf",),
            linear_trend_prob=0.0,
            quad_trend_prob=0.0,
            white_noise_std_range=(0.0, 0.0),
        ),
        max_components=4,
        alpha=1.0,
        crossfade_prob=0.5,
    )
    st_mu = mixup_gp(_empty_state(32), rng=torch.Generator().manual_seed(67))
    var_mu = st_mu.data["latent"].var(unbiased=False).item()
    assert 0.75 < var_mu < 1.25, f"Expected variance preserved ~1.0, got {var_mu:.3f}"
    assert st_mu.meta["root_dirichlet_mixup"]["weights_start"].shape == (32, 4)

    # Nested coupled root guard preserved through RootDirichletMixupNode
    from aiono.core.types import ChannelContract, InterventionSpec

    g_mu_q = ProcessGraph(
        name="mu_q",
        outputs={"latent", "channel_contract"},
        graph=[
            RootDirichletMixupNode(
                base_root=FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
                max_components=2,
            ),
            CovariateDriversNode(seq_len=64, history_len=32, num_covariates=3),
            CovariateEffectsNode(history_len=32, max_lag=8),
        ],
    )
    with pytest.raises(ValueError, match="fluid_queue_coupled"):
        g_mu_q(
            batch_size=2,
            device=torch.device("cpu"),
            rng=torch.Generator().manual_seed(68),
            interventions=(InterventionSpec(target_channel=0, mode="zero"),),
        )


# ---------------------------------------------------------------------------
# Commit 3: CausalKernelCouplingNode, SCM upgrades, PostCouplingRolePlanner,
#           and CovariateEffectsNode upgrades
# ---------------------------------------------------------------------------


def test_commit3_legacy_default_golden_parity() -> None:
    from aiono.processes.coupling import CausalLaggedSCMNode
    from aiono.processes.covariates import CovariateDriversNode, CovariateEffectsNode
    from aiono.processes.graph import ProcessGraph

    import platform
    import sys

    is_mac_arm = sys.platform == "darwin" and platform.machine() == "arm64"
    g = ProcessGraph(
        name="g",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=128, history_len=64, channels=4),
            CausalLaggedSCMNode(history_len=64, num_hops=2, max_lag=16),
        ],
    )
    ls_scm = g(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(105))
    if is_mac_arm:
        # Updated for float64 log-space softmax periodic weights (max diff 7.15e-7 vs prior float32 exp).
        assert _tensor_digest(ls_scm.latent) == "626eec5f8c158b77"
        assert _tensor_digest(ls_scm.meta["causal_dag"]["adjacency"]) == "f667b3dabde4f22c"
    ls_scm_r = g(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(105))
    assert ls_scm.latent.shape == (4, 4, 192)
    assert torch.isfinite(ls_scm.latent).all()
    assert torch.equal(ls_scm.latent, ls_scm_r.latent)
    assert torch.equal(ls_scm.meta["causal_dag"]["adjacency"], ls_scm_r.meta["causal_dag"]["adjacency"])
    d_scm = ls_scm.latent.to(torch.float64)
    assert abs(d_scm.mean().item() - 0.0374836331) < 1e-4
    assert abs(d_scm.std().item() - 1.1155959209) < 1e-4
    assert abs(d_scm.norm().item() - 61.8574357556) < 1e-3
    d_adj = ls_scm.meta["causal_dag"]["adjacency"].to(torch.float64)
    assert abs(d_adj.mean().item() - 0.0016646616) < 1e-4
    assert abs(d_adj.std().item() - 0.3563443758) < 1e-4
    assert abs(d_adj.norm().item() - 2.8284271503) < 1e-3

    g2 = ProcessGraph(
        name="g2",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=128, history_len=64, channels=2),
            CovariateDriversNode(seq_len=128, history_len=64, num_covariates=5),
            CovariateEffectsNode(history_len=64, max_lag=16),
        ],
    )
    ls_cov = g2(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(106))
    if is_mac_arm:
        # Updated for float64 log-space softmax periodic weights (max diff 1.19e-7 vs prior float32 exp).
        assert _tensor_digest(ls_cov.latent) == "07e71b61aa52a1d4"
    ls_cov_r = g2(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(106))
    assert ls_cov.latent.shape == (4, 7, 192)
    assert torch.isfinite(ls_cov.latent).all()
    assert torch.equal(ls_cov.latent, ls_cov_r.latent)
    d_cov = ls_cov.latent.to(torch.float64)
    assert abs(d_cov.mean().item() - 0.0792096595) < 1e-4
    assert abs(d_cov.std().item() - 0.7467392393) < 1e-4
    assert abs(d_cov.norm().item() - 55.0539254322) < 1e-3
    assert _tensor_digest(ls_cov.meta["covariate_effects"]["mode_ids"]) == "9d48db79533f3e56"


@pytest.mark.parametrize("mode", ["arbitrary_lag", "adstock", "shared_event_impulse"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_causal_kernel_coupling_bit_exact_causality_and_contract(
    mode: str, dtype: torch.dtype
) -> None:
    from aiono.core.types import ChannelContract, InterventionSpec
    from aiono.processes.coupling import CausalKernelCouplingNode
    from aiono.processes.covariates import CovariateDriversNode, CovariateEffectsNode
    from aiono.processes.graph import ProcessGraph
    from tests.test_causality_harness import assert_causal_operator

    total_len = 512
    history_len = 264
    node = CausalKernelCouplingNode(
        history_len=history_len,
        modes=(mode,),
        max_lag=256,
        scale_margin=8,
    )
    gen = torch.Generator().manual_seed(71)
    sig = torch.randn((3, 4, total_len), generator=gen, dtype=dtype)

    def _op(x: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        c = ChannelContract.default_univariate(
            batch_size=x.shape[0], channels=x.shape[1], seq_len=x.shape[2], device=x.device
        )
        c = c.replace(
            is_binary=torch.ones((x.shape[0], x.shape[1]), dtype=torch.bool),
            is_categorical=torch.zeros((x.shape[0], x.shape[1]), dtype=torch.bool),
        )
        st = ProcessState(
            batch_size=x.shape[0],
            device=x.device,
            data={"latent": x, "channel_contract": c},
            y={},
            meta={},
        )
        out_st = node(st, rng=rng)
        kc_meta = out_st.meta["kernel_coupling"]
        assert bool(kc_meta["effectively_coupled"].all().item())
        if mode == "shared_event_impulse":
            assert not bool(out_st.data["channel_contract"].is_binary.any().item())
        else:
            # Untouched root sources (no incoming edges) preserve is_binary; modified channels clear it.
            has_in_edge = kc_meta["edge_mask"].any(dim=2)
            assert not bool((out_st.data["channel_contract"].is_binary & has_in_edge).any().item())
            assert bool((out_st.data["channel_contract"].is_binary | has_in_edge).all().item())
        return out_st.data["latent"]

    assert_causal_operator(_op, sig, origins=(264, 384), seed=72)

    # Guard against do(target) downstream of CausalKernelCouplingNode
    g_guard = ProcessGraph(
        name="kc_guard",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=2),
            CausalKernelCouplingNode(
                history_len=32, modes=(mode,), max_lag=16, scale_margin=4
            ),
            CovariateDriversNode(seq_len=64, history_len=32, num_covariates=3),
            CovariateEffectsNode(history_len=32, max_lag=8),
        ],
    )
    with pytest.raises(ValueError, match="kernel_coupling"):
        g_guard(
            batch_size=2,
            device=torch.device("cpu"),
            rng=torch.Generator().manual_seed(73),
            interventions=(InterventionSpec(target_channel=0, mode="zero"),),
        )

    # Validate history budget fails fast for lag modes
    if mode in ("arbitrary_lag", "adstock"):
        with pytest.raises(ValueError, match="history_len"):
            CausalKernelCouplingNode(history_len=100, modes=(mode,), max_lag=256)


def test_causal_lagged_scm_latent_roots_per_edge_and_distinct_gate() -> None:
    from aiono.core.types import ChannelContract
    from aiono.processes.coupling import CausalLaggedSCMNode

    scm = CausalLaggedSCMNode(
        history_len=64,
        num_hops=2,
        max_lag=16,
        num_latent_roots=2,
        per_edge_activations=True,
        distinct_gating_parent=True,
    )
    gp = SpectralGPNode(seq_len=128, history_len=64, channels=5)
    st = gp(_empty_state(4), rng=torch.Generator().manual_seed(81))
    # Inject a missing entry to test gating-parent missingness propagation.
    c_in = st.data["channel_contract"]
    obs = c_in.obs_mask.clone()
    obs[:, 0, 40] = False
    st.data["channel_contract"] = c_in.replace(obs_mask=obs)

    out_st = scm(st, rng=torch.Generator().manual_seed(82))
    assert out_st.data["latent"].shape == (4, 5, 192)
    assert torch.isfinite(out_st.data["latent"]).all()
    dag = out_st.meta["causal_dag"]
    assert dag["adjacency"].shape == (4, 5, 5)
    assert dag["latent_adjacency"].shape == (4, 5, 2)
    assert dag["latent_lags"].shape == (4, 5, 2)
    # Every latent root has >= 2 observed children when V_b >= 2.
    assert bool(((dag["latent_adjacency"] != 0.0).sum(dim=1) >= 2).all().item())
    assert "edge_activation_ids" in dag
    assert "gate_edge_mask" in dag and "gate_lags" in dag
    assert isinstance(out_st.data["channel_contract"], ChannelContract)


def test_post_coupling_role_planner_blocks_future_target_leakage() -> None:
    from aiono.core.types import LatentState, ModelInput
    from aiono.processes.coupling import CausalLaggedSCMNode, HistoryCropNode, LinearFactorCouplingNode
    from aiono.processes.covariates import (
        COUPLED_COVARIATE_ROLE_ID,
        CovariateForecastNode,
        PostCouplingRolePlanner,
    )
    from aiono.processes.graph import ProcessGraph
    from aiono.processes.roots_v2 import FluidQueueNode
    from aiono.views.artifacts import VariatePermutationView
    from aiono.views.dense import DenseLatentView

    seq_len = 96
    hist_len = 48

    # 1. Perturbing a selected target BEFORE CausalLaggedSCMNode must NOT change ModelInput.x
    #    on any known_future channel (descendants and latent-root peers are banned).
    gp_node = SpectralGPNode(seq_len=seq_len, history_len=hist_len, channels=5)
    scm_node = CausalLaggedSCMNode(history_len=hist_len, num_hops=2, max_lag=8, num_latent_roots=1, distinct_gating_parent=True)
    planner = PostCouplingRolePlanner(
        seq_len=seq_len,
        history_len=hist_len,
        target_prob=0.35,
        known_future_prob=1.0,
        origin_frac_range=(0.5, 0.5),
        sample_origin=False,
    )
    crop = HistoryCropNode(history_len=hist_len)
    fc = CovariateForecastNode()

    base_st = gp_node(_empty_state(4), rng=torch.Generator().manual_seed(91))
    base_sig = base_st.data["latent"].clone()
    base_contract = base_st.data["channel_contract"]

    def _run_pipeline(sig_in: torch.Tensor):
        st = ProcessState(
            batch_size=4,
            device=torch.device("cpu"),
            data={"latent": sig_in.clone(), "channel_contract": base_contract},
            y={},
            meta={},
        )
        st = scm_node(st, rng=torch.Generator().manual_seed(92))
        st = planner(st, rng=torch.Generator().manual_seed(93))
        st = fc(st, rng=torch.Generator().manual_seed(94))
        st = crop(st, rng=torch.Generator().manual_seed(95))
        ls = LatentState(
            centers=torch.zeros(4, 1),
            latent=st.data["latent"],
            events=None,
            y=st.y,
            meta=st.meta,
            contract=st.data["channel_contract"],
        )
        obs = DenseLatentView()(ls)
        perm_obs = VariatePermutationView()(obs, rng=torch.Generator().manual_seed(96))
        mi = ModelInput.from_observation(perm_obs, mask_unavailable=True, unavailable_fill="zero")
        return st, obs, perm_obs, mi

    st0, obs0, perm0, mi0 = _run_pipeline(base_sig)
    assert obs0.y["channel_roles"].shape == (4, 5)
    assert "covariate_roles" not in obs0.y
    assert bool(((obs0.y["channel_roles"] == COUPLED_COVARIATE_ROLE_ID) | (obs0.y["channel_roles"] == -1)).all().item())
    assert perm0.y["channel_roles"].shape == (4, 5)

    # Perturb post-origin values on selected targets BEFORE coupling and verify ModelInput.x is unchanged.
    origin_uncropped = hist_len + seq_len // 2
    pert_sig = base_sig.clone()
    tgt_mask = st0.data["channel_contract"].target_mask
    pert_sig[:, :, origin_uncropped:] = torch.where(
        tgt_mask[:, :, None],
        pert_sig[:, :, origin_uncropped:] + 500.0,
        pert_sig[:, :, origin_uncropped:],
    )
    _, _, _, mi_pert = _run_pipeline(pert_sig)
    assert torch.equal(mi0.x, mi_pert.x)

    # 2. Simultaneous coupling (LinearFactorCouplingNode) forces ALL known_future_mask = False
    g_lin = ProcessGraph(
        name="lin_plan",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=seq_len, history_len=hist_len, channels=4),
            LinearFactorCouplingNode(),
            PostCouplingRolePlanner(seq_len=seq_len, history_len=hist_len, known_future_prob=1.0),
        ],
    )
    ls_lin = g_lin(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(97))
    assert not bool(ls_lin.contract.known_future_mask.any().item())

    # 3. FluidQueueNode(coupled_observables=True): known_future allowed ONLY on speed and never with served/utilization
    g_fq = ProcessGraph(
        name="fq_plan",
        outputs={"latent", "channel_contract"},
        graph=[
            FluidQueueNode(seq_len=seq_len, history_len=hist_len, channels=3, coupled_observables=True),
            PostCouplingRolePlanner(seq_len=seq_len, history_len=hist_len, known_future_prob=1.0),
        ],
    )
    ls_fq = g_fq(batch_size=32, device=torch.device("cpu"), rng=torch.Generator().manual_seed(98))
    fq_names = ls_fq.meta["fluid_queue_coupled"]["observable_names"]
    fq_ids = ls_fq.meta["fluid_queue_coupled"]["observable_ids"]
    kf = ls_fq.contract.known_future_mask
    spd_i, srv_i, util_i = fq_names.index("speed"), fq_names.index("served"), fq_names.index("utilization")
    assert not bool((kf & (fq_ids != spd_i)).any().item())
    has_su = ((fq_ids == srv_i) | (fq_ids == util_i)).any(dim=1, keepdim=True)
    assert not bool((kf & has_su).any().item())


def test_covariate_effects_multi_effect_and_target_forecast_proxy() -> None:
    from aiono.core.types import ChannelContract, InterventionSpec
    from aiono.processes.covariates import (
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
    )
    from aiono.processes.graph import ProcessGraph

    g = ProcessGraph(
        name="ce_v2",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=96, history_len=48, channels=2),
            LinkedDriversNode(
                seq_len=96,
                history_len=48,
                roles=(
                    "genuine_driver",
                    "genuine_driver",
                    "confounded_proxy",
                    "consequence",
                    "independent_decoy",
                ),
            ),
            CovariateEffectsNode(
                history_len=48,
                max_lag=8,
                multi_effect_prob=1.0,
                target_forecast_proxy_prob=1.0,
            ),
            CovariateForecastNode(),
        ],
    )
    ls = g(batch_size=8, device=torch.device("cpu"), rng=torch.Generator().manual_seed(111))
    eff_meta = ls.meta["covariate_effects"]
    assert "multi_effect_mask" in eff_meta
    assert "secondary_mode_ids" in eff_meta
    active_m = eff_meta["multi_effect_mask"]
    assert active_m.any()
    assert not bool((eff_meta["mode_ids"][active_m] == eff_meta["secondary_mode_ids"][active_m]).any().item())
    p_ch = eff_meta["target_forecast_proxy_channel"]
    assert bool(eff_meta["target_forecast_proxy_active"].all().item())
    # Proxy channel is known_future up to total_len and NOT exempt from CovariateForecastNode
    assert bool(ls.contract.known_future_mask[:, 2 + p_ch].all().item())
    assert bool((ls.contract.future_cutoff[:, 2 + p_ch] == 144).all().item())
    assert bool(ls.meta["covariate_forecast"]["eligible_mask"][:, 2 + p_ch].all().item())

    # do(proxy) modifies observed proxy without touching targets
    g_no_fc = ProcessGraph(
        name="ce_v2_do",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=96, history_len=48, channels=2),
            LinkedDriversNode(
                seq_len=96,
                history_len=48,
                roles=(
                    "genuine_driver",
                    "genuine_driver",
                    "confounded_proxy",
                    "consequence",
                    "independent_decoy",
                ),
            ),
            CovariateEffectsNode(
                history_len=48,
                max_lag=8,
                target_forecast_proxy_prob=1.0,
            ),
        ],
    )
    ls_base = g_no_fc(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(112))
    ls_do_p = g_no_fc(
        batch_size=4,
        device=torch.device("cpu"),
        rng=torch.Generator().manual_seed(112),
        interventions=(InterventionSpec(target_channel=2 + p_ch, mode="zero"),),
    )
    assert torch.equal(ls_base.latent[:, :2, :], ls_do_p.latent[:, :2, :])
    assert torch.equal(ls_do_p.latent[:, 2 + p_ch, :], torch.zeros_like(ls_do_p.latent[:, 2 + p_ch, :]))

    # target_forecast_proxy_prob > 0 without proxy slot fails fast
    with pytest.raises(ValueError, match="confounded_proxy"):
        ProcessGraph(
            name="no_proxy",
            outputs={"latent", "channel_contract"},
            graph=[
                SpectralGPNode(seq_len=64, history_len=32, channels=2),
                LinkedDriversNode(
                    seq_len=64,
                    history_len=32,
                    roles=("genuine_driver", "genuine_driver"),
                ),
                CovariateEffectsNode(history_len=32, max_lag=8, target_forecast_proxy_prob=1.0),
            ],
        )(batch_size=2, device=torch.device("cpu"), rng=torch.Generator().manual_seed(113))


# ---------------------------------------------------------------------------
# Commit 4: Observation, Missingness, Link & Causal Augmentation Views
# ---------------------------------------------------------------------------


def _make_dense_obs(batch_size: int = 4, channels: int = 3, seq_len: int = 128, *, origin: int = 64, seed: int = 201):
    from aiono.core.types import ChannelContract, Observation

    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((batch_size, channels, seq_len), generator=gen)
    tgt_m = torch.zeros((batch_size, channels), dtype=torch.bool)
    tgt_m[:, 0] = True
    contract = ChannelContract._construct_unchecked(
        channel_mask=torch.ones((batch_size, channels), dtype=torch.bool),
        target_mask=tgt_m,
        known_future_mask=torch.zeros((batch_size, channels), dtype=torch.bool),
        is_binary=torch.zeros((batch_size, channels), dtype=torch.bool),
        obs_mask=torch.ones((batch_size, channels, seq_len), dtype=torch.bool),
        origin=torch.full((batch_size,), origin, dtype=torch.int64),
        future_cutoff=torch.full((batch_size, channels), origin, dtype=torch.int64),
        is_categorical=torch.zeros((batch_size, channels), dtype=torch.bool),
    )
    return Observation(
        x=x,
        y={"channel_roles": torch.tensor([[-1, 0, 4]] * batch_size, dtype=torch.int64)},
        meta={"process": {"calendar_timeline": {"days_since_epoch": torch.zeros((batch_size, seq_len), dtype=torch.int64)}}},
        contract=contract,
    )


def test_commit4_discretization_legacy_golden_and_new_duty_modes() -> None:
    from aiono.core.types import LatentState
    from aiono.views import DenseLatentView, DiscretizationView
    from tests.test_causality_harness import assert_causal_operator

    st_gp = SpectralGPNode(seq_len=128, history_len=0, channels=3)(
        _empty_state(4), rng=torch.Generator().manual_seed(107)
    )
    ls = LatentState(
        centers=torch.zeros(4, 1),
        latent=st_gp.data["latent"],
        events=None,
        y={},
        meta={},
        contract=st_gp.data["channel_contract"],
    )
    obs = DenseLatentView()(ls)
    obs_d = DiscretizationView(
        duty_period=16, duty_cycle=0.5, freeze_prob=0.5, freeze_length=4, staircase_stride=2
    )(obs, rng=torch.Generator().manual_seed(108))
    assert _tensor_digest(obs_d.x) == "70ec2c2f48fffe67"

    # Categorical exemption & causality across new duty modes
    cat_mask = torch.zeros((4, 3), dtype=torch.bool)
    cat_mask[:, 2] = True
    tgt_mask = obs.contract.target_mask.clone()
    tgt_mask[:, 2] = False
    obs_cat = obs.with_updates(
        contract=obs.contract.replace(is_categorical=cat_mask, target_mask=tgt_mask)
    )
    for dmode in ("jittered_periodic", "markov_renewal"):
        dv = DiscretizationView(duty_period=12, duty_cycle=0.5, duty_mode=dmode)
        out = dv(obs_cat, rng=torch.Generator().manual_seed(202))
        assert torch.equal(out.x[:, 2, :], obs_cat.x[:, 2, :])
        assert bool(out.contract.obs_mask[:, :2, :].all().item())  # off-periods are observed zeros
        assert (out.x[:, :2, :] == 0.0).any()
        assert_causal_operator(
            lambda x, r, _dv=dv: _dv(
                obs_cat.with_updates(x=x), rng=r
            ).x,
            obs_cat.x,
            origins=(48, 80),
            seed=203,
        )

    # duty_cycle == 1.0 leaves values untouched by duty gating
    dv_full = DiscretizationView(duty_period=12, duty_cycle=1.0, duty_mode="markov_renewal")
    dv_none = DiscretizationView(duty_period=0, duty_cycle=1.0, duty_mode="periodic")
    assert torch.equal(
        dv_full(obs, rng=torch.Generator().manual_seed(204)).x,
        dv_none(obs, rng=torch.Generator().manual_seed(204)).x,
    )


def test_commit4_views_bit_exact_causality() -> None:
    from aiono.views import (
        CausalTimeWarpView,
        ObservationLinkView,
        PrefixCensorAmpModView,
        RandomCausalFilterView,
    )
    from tests.test_causality_harness import assert_causal_operator

    obs = _make_dense_obs(batch_size=3, channels=4, seq_len=128, origin=64)

    # 1. ObservationLinkView multi-row/multi-channel Poisson + NegBin (ZERO RNG-mediated future leak!)
    olv = ObservationLinkView(
        boxcox_prob=1.0,
        boxcox_lambda_range=(0.0, 0.5),
        mult_noise_prob=0.0,
        unit_scale_prob=0.0,
        count_obs_prob=1.0,
        negbin_prob=0.5,
        max_rate=32.0,
    )
    out_olv = olv(obs, rng=torch.Generator().manual_seed(210))
    assert out_olv.alignment_token != obs.alignment_token
    assert torch.equal(out_olv.x, torch.round(out_olv.x))  # exact integer counts
    assert (out_olv.x >= 0.0).all()
    assert_causal_operator(
        lambda x, r: olv(obs.with_updates(x=x), rng=r).x,
        obs.x,
        origins=(32, 64, 96),
        seed=211,
    )

    # Also test boxcox near lambda=0
    olv_bc = ObservationLinkView(boxcox_prob=1.0, boxcox_lambda_range=(0.0, 0.0))
    out_bc = olv_bc(obs.with_updates(x=torch.full_like(obs.x, 2.0)), rng=torch.Generator().manual_seed(212))
    assert torch.allclose(out_bc.x, torch.full_like(out_bc.x, math.exp(2.0)), atol=1e-4)

    # 2. CausalTimeWarpView: exact identity at min_speed=1.0, zero leak at t=0, recursive calendar strip
    ctw_id = CausalTimeWarpView(warp_prob=1.0, min_speed=1.0, max_lag=16.0)
    out_id = ctw_id(obs, rng=torch.Generator().manual_seed(213))
    assert torch.equal(out_id.x, obs.x)

    ctw = CausalTimeWarpView(warp_prob=1.0, min_speed=0.5, max_lag=24.0)
    out_ctw = ctw(obs, rng=torch.Generator().manual_seed(214))
    assert out_ctw.alignment_token != obs.alignment_token
    assert "calendar_timeline" not in out_ctw.meta["process"]
    assert "calendar_timeline" in obs.meta["process"]  # input never mutated in place
    assert torch.equal(out_ctw.x[:, :, 0], obs.x[:, :, 0])  # tau[0] == 0.0 exact!
    assert_causal_operator(
        lambda x, r: ctw(obs.with_updates(x=x), rng=r).x,
        obs.x,
        origins=(32, 64, 96),
        seed=215,
    )

    # 3. PrefixCensorAmpModView causal_expanding vs origin_prefix firewall flag
    pc_causal = PrefixCensorAmpModView(
        censor_prob=1.0, floor_mode="causal_expanding", amp_mod_prob=1.0
    )
    out_pc = pc_causal(obs, rng=torch.Generator().manual_seed(216))
    assert out_pc.meta.get("firewall_has_origin_fitted_transform") is not True
    assert_causal_operator(
        lambda x, r: pc_causal(obs.with_updates(x=x), rng=r).x,
        obs.x,
        origins=(32, 64, 96),
        seed=217,
    )
    pc_ori = PrefixCensorAmpModView(censor_prob=1.0, floor_mode="origin_prefix")
    out_ori = pc_ori(obs, rng=torch.Generator().manual_seed(218))
    assert out_ori.meta.get("firewall_has_origin_fitted_transform") is True

    # 4. RandomCausalFilterView
    rcf = RandomCausalFilterView(filter_prob=1.0, max_taps=16)
    out_rcf = rcf(obs, rng=torch.Generator().manual_seed(219))
    assert out_rcf.alignment_token != obs.alignment_token
    assert_causal_operator(
        lambda x, r: rcf(obs.with_updates(x=x), rng=r).x,
        obs.x,
        origins=(32, 64, 96),
        seed=220,
    )
    # Single NaN inside damped_cumsum does not poison future obs_mask or values
    obs_nan = obs.with_updates(
        x=obs.x.clone(),
        contract=obs.contract.replace(obs_mask=obs.contract.obs_mask.clone()),
    )
    obs_nan.x[:, :, 20] = float("nan")
    obs_nan.contract.obs_mask[:, :, 20] = False
    out_dcs = RandomCausalFilterView(filter_prob=1.0, modes=("damped_cumsum",))(
        obs_nan, rng=torch.Generator().manual_seed(221)
    )
    assert torch.isfinite(out_dcs.x[:, :, 21:]).all()
    assert bool(out_dcs.contract.obs_mask[:, :, 21:].all().item())


def test_commit4_pad_dropout_patch_and_firewall_propagation() -> None:
    from aiono.core.grouped_adapter import extract_grouped_supervision, to_grouped_forecast_batch
    from aiono.core.types import ModelInput
    from aiono.views import (
        CovariateDropoutView,
        LeadingHistoryPadView,
        PatchMaskingView,
        PrefixCensorAmpModView,
    )

    obs = _make_dense_obs(batch_size=4, channels=3, seq_len=128, origin=64)

    # LeadingHistoryPadView guarantees min_history_len observed steps remain before origin
    pad_v = LeadingHistoryPadView(pad_prob=1.0, max_pad_frac=0.8, min_history_len=16, fill_mode="nan")
    out_pad = pad_v(obs, rng=torch.Generator().manual_seed(230))
    assert out_pad.alignment_token == obs.alignment_token
    for b in range(4):
        pl = int(out_pad.meta["samples"]["pad_len"][b].item())
        assert pl <= 48
        assert int(out_pad.contract.obs_mask[b, 0, :64].sum().item()) >= 16

    # PatchMaskingView anchored at origin[b], scope='history' leaves future supervision untouched
    pm_v = PatchMaskingView(mask_prob=1.0, patch_size=32, scope="history", fill_mode="nan")
    out_pm = pm_v(obs, rng=torch.Generator().manual_seed(231))
    assert out_pm.alignment_token == obs.alignment_token
    assert bool(out_pm.contract.obs_mask[:, :, 64:].all().item())
    assert not bool(out_pm.contract.obs_mask[:, :, :64].any().item())

    # CovariateDropoutView never drops active targets, zeroes cutoff/roles, propagates sticky firewall
    obs_nf = PrefixCensorAmpModView(censor_prob=1.0, floor_mode="origin_prefix")(
        obs, rng=torch.Generator().manual_seed(232)
    )
    cd_v = CovariateDropoutView(p_drop_all=1.0)
    out_cd = cd_v(obs_nf, rng=torch.Generator().manual_seed(233))
    assert out_cd.alignment_token != obs_nf.alignment_token
    assert bool(out_cd.contract.channel_mask[:, 0].all().item())
    assert not bool(out_cd.contract.channel_mask[:, 1:].any().item())
    assert bool((out_cd.contract.future_cutoff[:, 1:] == 0).all().item())
    assert bool((out_cd.y["channel_roles"][:, 1:] == -1).all().item())
    assert out_cd.meta.get("firewall_has_origin_fitted_transform") is True
    with pytest.raises(ValueError, match="require_streaming=True"):
        ModelInput.from_observation(out_cd, mask_unavailable=True, require_streaming=True)

    # Grouped forecast batch + supervision round-trip with streaming=True on causal views
    # (LeadingHistoryPadView requires require_observed=False to remain streaming-compatible).
    obs_clean = _make_dense_obs(batch_size=4, channels=3, seq_len=128, origin=64)
    out_stream = PatchMaskingView(mask_prob=0.5, patch_size=32, scope="history")(
        LeadingHistoryPadView(pad_prob=0.5, min_history_len=8, require_observed=False)(
            obs_clean, rng=torch.Generator().manual_seed(234)
        ),
        rng=torch.Generator().manual_seed(235),
    )
    mi_stream = ModelInput.from_observation(
        out_stream, mask_unavailable=True, require_streaming=True
    )
    gfb = to_grouped_forecast_batch(
        mi_stream, context_len=64, horizon=32, norm_scope="none", streaming=True
    )
    sup = extract_grouped_supervision(out_stream, gfb)
    assert sup.target_future.shape[0] == int(gfb.target_mask.sum().item())
    assert sup.target_future.shape[1] == 32

    # EventStreamView input rejected consistently across all Commit 4 views
    from aiono.views import ObservationLinkView, RandomCausalFilterView, CausalTimeWarpView

    ev_obs = obs.with_updates(meta={"view": "EventStreamView", "mask": torch.ones((4, 3), dtype=torch.bool)})
    for v in (
        LeadingHistoryPadView(),
        CovariateDropoutView(),
        PatchMaskingView(),
        ObservationLinkView(),
        PrefixCensorAmpModView(),
        CausalTimeWarpView(),
        RandomCausalFilterView(),
    ):
        with pytest.raises(TypeError, match="EventStreamView"):
            v(ev_obs, rng=torch.Generator().manual_seed(236))


# ---------------------------------------------------------------------------
# Commit 5: SuperBatchPool(pool_steps=4) & slice_batch parity
# ---------------------------------------------------------------------------


def test_super_batch_pool_slice_parity_phase6c() -> None:
    from aiono.core.pipeline import SynthPipeline
    from aiono.datasets.pool import SuperBatchPool
    from aiono.processes.coupling import CausalKernelCouplingNode, HistoryCropNode
    from aiono.processes.covariates import PostCouplingRolePlanner
    from aiono.processes.graph import ProcessGraph
    from aiono.processes.roots_v2 import (
        FluidQueueNode,
        ForecastPFNNode,
        IntermittentDemandNode,
        PerChannelRootMixtureNode,
    )
    from aiono.views import (
        CausalTimeWarpView,
        CovariateDropoutView,
        DenseLatentView,
        DiscretizationView,
        LeadingHistoryPadView,
        ObservationLinkView,
        PatchMaskingView,
        PrefixCensorAmpModView,
        RandomCausalFilterView,
        ViewChain,
    )

    root = PerChannelRootMixtureNode(
        families={
            "gp": lambda: SpectralGPNode(seq_len=64, history_len=40, channels=1, kernels=EXTENDED_GP_KERNELS, compositional_prob=0.5),
            "pfn": lambda: ForecastPFNNode(seq_len=64, history_len=40, channels=1),
            "imd": lambda: IntermittentDemandNode(seq_len=64, history_len=40, channels=1),
        },
        channels=4,
        emit_family_label=True,
    )
    proc = ProcessGraph(
        name="p6c_pool",
        outputs={"latent", "channel_contract"},
        graph=[
            root,
            CausalKernelCouplingNode(history_len=40, max_lag=32, scale_margin=8),
            PostCouplingRolePlanner(seq_len=64, history_len=40, target_prob=0.4, known_future_prob=0.5),
            HistoryCropNode(history_len=40),
        ],
    )
    chain = ViewChain(
        DenseLatentView(),
        LeadingHistoryPadView(pad_prob=0.5, min_history_len=8),
        PatchMaskingView(mask_prob=0.3, patch_size=16, scope="history"),
        ObservationLinkView(boxcox_prob=0.3, mult_noise_prob=0.3, unit_scale_prob=0.3, count_obs_prob=0.2, max_rate=16.0),
        PrefixCensorAmpModView(censor_prob=0.3, amp_mod_prob=0.3, floor_mode="causal_expanding"),
        CausalTimeWarpView(warp_prob=0.4, min_speed=0.6, max_lag=8.0),
        RandomCausalFilterView(filter_prob=0.3, max_taps=8),
        DiscretizationView(duty_period=10, duty_cycle=0.7, duty_mode="markov_renewal"),
        CovariateDropoutView(p_drop_channel=0.2),
    )
    pipe = SynthPipeline(process=proc, views={"p6c": chain})
    pool = SuperBatchPool(
        pipeline=pipe,
        batch_size=4,
        pool_steps=4,
        device=torch.device("cpu"),
        seed=2026063,
        max_batches=4,
    )
    batches = list(pool)
    assert len(batches) == 4
    for batch in batches:
        obs = batch["p6c"]
        assert obs.x.shape == (4, 4, 64)
        assert obs.y["channel_roles"].shape == (4, 4)
        assert obs.y["channel_root_family"].shape == (4, 4)
        pm = obs.meta["process"]
        assert pm["kernel_coupling"]["effectively_coupled"].shape == (4,)
        assert pm["per_channel_root_mixture"]["channel_root_family"].shape == (4, 4)
        assert pm["post_coupling_roles"]["target_mask"].shape == (4, 4)
    # Non-contiguous slice_batch value parity on pool outputs (L7)
    b0 = batches[0]["p6c"]
    sl_idx = torch.tensor([3, 1, 0], dtype=torch.int64)
    b0_sl = b0.slice_batch(sl_idx, clone_tensors=True)
    torch.testing.assert_close(b0_sl.x, b0.x[sl_idx], rtol=0.0, atol=0.0, equal_nan=True)
    assert torch.equal(b0_sl.y["channel_roles"], b0.y["channel_roles"][sl_idx])
    assert torch.equal(b0_sl.y["channel_root_family"], b0.y["channel_root_family"][sl_idx])
    assert torch.equal(
        b0_sl.meta["process"]["kernel_coupling"]["effectively_coupled"],
        b0.meta["process"]["kernel_coupling"]["effectively_coupled"][sl_idx],
    )
    assert torch.equal(
        b0_sl.meta["process"]["per_channel_root_mixture"]["channel_root_family"],
        b0.meta["process"]["per_channel_root_mixture"]["channel_root_family"][sl_idx],
    )
    assert torch.equal(
        b0_sl.meta["process"]["post_coupling_roles"]["target_mask"],
        b0.meta["process"]["post_coupling_roles"]["target_mask"][sl_idx],
    )
    assert torch.equal(
        b0_sl.meta["process"]["post_coupling_roles"]["known_future_mask"],
        b0.meta["process"]["post_coupling_roles"]["known_future_mask"][sl_idx],
    )
    b0_sl.x.fill_(-123.0)
    assert not bool((b0.x[sl_idx] == -123.0).all().item())

    # Also test FluidQueueNode metadata slicing with non-contiguous row indices
    fq_st = FluidQueueNode(seq_len=64, history_len=0, channels=3, coupled_observables=True)(
        _empty_state(6), rng=torch.Generator().manual_seed(301)
    )
    from aiono.core.types import LatentState
    from aiono.views.dense import DenseLatentView as DLV

    fq_obs = DLV()(
        LatentState(
            centers=torch.zeros(6, 1),
            latent=fq_st.data["latent"],
            events=None,
            y={},
            meta=fq_st.meta,
            contract=fq_st.data["channel_contract"],
        )
    )
    idx = torch.tensor([5, 2, 0], dtype=torch.int64)
    fq_sl = fq_obs.slice_batch(idx, clone_tensors=True)
    assert torch.equal(
        fq_sl.meta["process"]["fluid_queue_coupled"]["observable_ids"],
        fq_obs.meta["process"]["fluid_queue_coupled"]["observable_ids"][idx],
    )
    # Clone isolation check
    fq_sl.meta["process"]["fluid_queue_coupled"]["observable_ids"].fill_(0)
    assert not bool((fq_obs.meta["process"]["fluid_queue_coupled"]["observable_ids"] == 0).all().item())


# ---------------------------------------------------------------------------
# Round-1 Review Regression Tests (Seats 1, 2, 3)
# ---------------------------------------------------------------------------


def test_r1_scm_latent_roots_survive_and_nonfinite_isolation_and_dtypes() -> None:
    from aiono.core.types import ChannelContract, LatentState, ModelInput
    from aiono.processes.coupling import CausalKernelCouplingNode, CausalLaggedSCMNode
    from aiono.processes.covariates import PostCouplingRolePlanner
    from aiono.views.dense import DenseLatentView

    # S1-H1 / S2-H3 / S3-H1: latent roots MUST survive inside depth>=1 children even when edge_prob=1.0
    gp = SpectralGPNode(seq_len=96, history_len=48, channels=5)
    base_st = gp(_empty_state(8), rng=torch.Generator().manual_seed(401))
    scm_lat = CausalLaggedSCMNode(history_len=48, num_hops=2, max_lag=12, edge_prob=1.0, num_latent_roots=2)
    scm_no = CausalLaggedSCMNode(history_len=48, num_hops=2, max_lag=12, edge_prob=1.0, num_latent_roots=0)

    def _clone_st(s: ProcessState) -> ProcessState:
        return ProcessState(
            batch_size=s.batch_size,
            device=s.device,
            data={"latent": s.data["latent"].clone(), "channel_contract": s.data["channel_contract"]},
            y={},
            meta={},
        )

    out_lat = scm_lat(_clone_st(base_st), rng=torch.Generator().manual_seed(402))
    out_no = scm_no(_clone_st(base_st), rng=torch.Generator().manual_seed(402))
    assert not torch.equal(out_lat.data["latent"], out_no.data["latent"])
    lat_adj = out_lat.meta["causal_dag"]["latent_adjacency"]
    assert bool(((lat_adj != 0.0).sum(dim=1) >= 2).all().item())
    # Verify history_len < (num_hops + 1) * max_lag fails fast for latent roots
    with pytest.raises(ValueError, match="num_latent_roots"):
        CausalLaggedSCMNode(history_len=32, num_hops=2, max_lag=16, num_latent_roots=1)

    # S2-H4: NaN in future targets must NOT contaminate unrelated known_future channels
    seq_len, hist_len = 64, 32
    base_nan = SpectralGPNode(seq_len=seq_len, history_len=hist_len, channels=5)(
        _empty_state(4), rng=torch.Generator().manual_seed(403)
    )
    scm_s = CausalLaggedSCMNode(history_len=hist_len, num_hops=2, max_lag=8, num_latent_roots=1)
    planner = PostCouplingRolePlanner(
        seq_len=seq_len, history_len=hist_len, known_future_prob=1.0, sample_origin=False
    )

    def _run_nan(sig: torch.Tensor):
        st = ProcessState(
            batch_size=4,
            device=torch.device("cpu"),
            data={"latent": sig.clone(), "channel_contract": base_nan.data["channel_contract"]},
            y={},
            meta={},
        )
        st = scm_s(st, rng=torch.Generator().manual_seed(404))
        st = planner(st, rng=torch.Generator().manual_seed(405))
        ls = LatentState(
            centers=torch.zeros(4, 1),
            latent=st.data["latent"],
            events=None,
            y=st.y,
            meta=st.meta,
            contract=st.data["channel_contract"],
        )
        return st, ModelInput.from_observation(DenseLatentView()(ls), mask_unavailable=True, unavailable_fill="zero")

    st0, mi0 = _run_nan(base_nan.data["latent"])
    nan_sig = base_nan.data["latent"].clone()
    tmask = st0.data["channel_contract"].target_mask
    nan_sig[:, :, hist_len + seq_len // 2 :] = torch.where(
        tmask[:, :, None],
        torch.full_like(nan_sig[:, :, hist_len + seq_len // 2 :], float("nan")),
        nan_sig[:, :, hist_len + seq_len // 2 :],
    )
    _, mi_nan = _run_nan(nan_sig)
    kf_mask = st0.data["channel_contract"].known_future_mask
    assert torch.equal(mi0.available_mask[kf_mask], mi_nan.available_mask[kf_mask])
    assert torch.equal(mi0.x[kf_mask], mi_nan.x[kf_mask])

    # S2-M8: per_edge_activations works on explicit fp64 and bf16 inputs
    for dt in (torch.float64, torch.bfloat16):
        scm_e = CausalLaggedSCMNode(history_len=32, num_hops=2, max_lag=8, per_edge_activations=True)
        x_dt = torch.randn((2, 4, 64), dtype=dt)
        c_dt = ChannelContract.default_univariate(batch_size=2, channels=4, seq_len=64, device=torch.device("cpu"))
        st_dt = scm_e(
            ProcessState(batch_size=2, device=torch.device("cpu"), data={"latent": x_dt, "channel_contract": c_dt}, y={}, meta={}),
            rng=torch.Generator().manual_seed(406),
        )
        assert st_dt.data["latent"].dtype == dt
        assert torch.isfinite(st_dt.data["latent"]).all()

    # S3-M2: CausalKernelCouplingNode(C=1) does NOT block do(target)
    from aiono.core.types import ChannelContract, InterventionSpec
    from aiono.processes.covariates import CovariateDriversNode, CovariateEffectsNode
    from aiono.processes.graph import ProcessGraph

    g_c1 = ProcessGraph(
        name="kc_c1",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=1),
            CausalKernelCouplingNode(history_len=32, max_lag=16, scale_margin=4),
            CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2),
            CovariateEffectsNode(history_len=32, max_lag=8),
        ],
    )
    ls_c1 = g_c1(
        batch_size=2,
        device=torch.device("cpu"),
        rng=torch.Generator().manual_seed(407),
        interventions=(InterventionSpec(target_channel=0, mode="zero"),),
    )
    assert torch.isfinite(ls_c1.latent).all()

    # S2-M3: untouched source channels keep is_binary=True in CausalKernelCouplingNode
    c_bin = ChannelContract.default_univariate(batch_size=4, channels=4, seq_len=96, device=torch.device("cpu")).replace(
        is_binary=torch.ones((4, 4), dtype=torch.bool),
        is_categorical=torch.zeros((4, 4), dtype=torch.bool),
    )
    st_kc = CausalKernelCouplingNode(history_len=32, modes=("adstock",), max_lag=16, scale_margin=4)(
        ProcessState(
            batch_size=4,
            device=torch.device("cpu"),
            data={"latent": torch.randint(0, 2, (4, 4, 96)).float(), "channel_contract": c_bin},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(408),
    )
    assert bool(st_kc.data["channel_contract"].is_binary.any().item())


def test_r1_planner_stacked_scm_indirect_latent_duplicate_speed_and_guards() -> None:
    from aiono.core.types import LatentState, ModelInput
    from aiono.processes.coupling import CausalLaggedSCMNode, HistoryCropNode, VariableChannelCountNode
    from aiono.processes.covariates import CovariateDriversNode, CovariateEffectsNode, PostCouplingRolePlanner
    from aiono.processes.graph import ProcessGraph
    from aiono.processes.roots_v2 import FluidQueueNode
    from aiono.views.dense import DenseLatentView

    seq_len, hist_len = 64, 32

    # S1-H4 / S2-H1 / S3-H2: stacked SCM -> SCM forces known_future=False
    g_stack = ProcessGraph(
        name="stack_scm",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=seq_len, history_len=hist_len, channels=5),
            CausalLaggedSCMNode(history_len=hist_len, num_hops=1, max_lag=8, edge_prob=0.9),
            CausalLaggedSCMNode(history_len=hist_len, num_hops=1, max_lag=8, edge_prob=0.2),
            PostCouplingRolePlanner(seq_len=seq_len, history_len=hist_len, known_future_prob=1.0),
        ],
    )
    ls_stack = g_stack(batch_size=8, device=torch.device("cpu"), rng=torch.Generator().manual_seed(410))
    assert ls_stack.meta["causal_dag"].get("composed_over_prior_dag") is True
    assert not bool(ls_stack.contract.known_future_mask.any().item())

    # S3-H2: CovariateEffects -> SCM -> planner forces known_future=False
    g_eff = ProcessGraph(
        name="eff_scm",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=seq_len, history_len=hist_len, channels=2),
            CovariateDriversNode(seq_len=seq_len, history_len=hist_len, num_covariates=3),
            CovariateEffectsNode(history_len=hist_len, max_lag=8),
            CausalLaggedSCMNode(history_len=hist_len, num_hops=1, max_lag=8),
            PostCouplingRolePlanner(seq_len=seq_len, history_len=hist_len, known_future_prob=1.0),
        ],
    )
    ls_eff = g_eff(batch_size=8, device=torch.device("cpu"), rng=torch.Generator().manual_seed(411))
    assert not bool(ls_eff.contract.known_future_mask.any().item())

    # S1-H3: indirect latent-root peer U -> A -> cov with U -> target MUST NOT be known_future
    adj = torch.zeros((1, 3, 3))
    adj[0, 2, 1] = 1.0  # A(1) -> cov(2)
    lat_adj = torch.zeros((1, 3, 1))
    lat_adj[0, 0, 0] = 1.0  # U -> target(0)
    lat_adj[0, 1, 0] = 1.0  # U -> A(1)
    from aiono.core.types import ChannelContract

    c3 = ChannelContract.default_univariate(batch_size=1, channels=3, seq_len=96, device=torch.device("cpu"))
    st_ind = PostCouplingRolePlanner(seq_len=64, history_len=32, target_prob=0.1, known_future_prob=1.0)(
        ProcessState(
            batch_size=1,
            device=torch.device("cpu"),
            data={"latent": torch.randn((1, 3, 96)), "channel_contract": c3},
            y={},
            meta={
                "causal_dag": {
                    "adjacency": adj,
                    "latent_adjacency": lat_adj,
                    "mechanism_names": ["linear"],
                    "mechanism_ids": torch.zeros((1, 3), dtype=torch.int64),
                }
            },
        ),
        rng=torch.Generator().manual_seed(412),
    )
    assert not bool(st_ind.data["channel_contract"].known_future_mask.any().item())

    # S1-M1 / S2-H2 / S3-M1: duplicate speed channels after VariableChannelCountNode
    g_dup = ProcessGraph(
        name="dup_speed",
        outputs={"latent", "channel_contract"},
        graph=[
            FluidQueueNode(seq_len=seq_len, history_len=hist_len, channels=10, coupled_observables=True),
            VariableChannelCountNode(min_channels=2, max_channels=4, contiguous=False),
            PostCouplingRolePlanner(seq_len=seq_len, history_len=hist_len, known_future_prob=1.0),
        ],
    )
    ls_dup = g_dup(batch_size=256, device=torch.device("cpu"), rng=torch.Generator().manual_seed(413))
    fq_names = ls_dup.meta["fluid_queue_coupled"]["observable_names"]
    oids = ls_dup.meta["fluid_queue_coupled"]["observable_ids"]
    is_spd = oids == fq_names.index("speed")
    act_dup = ls_dup.contract.channel_mask
    has_su_dup = (
        ((oids == fq_names.index("served")) | (oids == fq_names.index("utilization"))) & act_dup
    ).any(dim=1, keepdim=True)
    spd_tgt = (is_spd & ls_dup.contract.target_mask).any(dim=1, keepdim=True)
    expected_kf_dup = act_dup & ~ls_dup.contract.target_mask & is_spd & ~has_su_dup & ~spd_tgt
    assert torch.equal(ls_dup.contract.known_future_mask, expected_kf_dup)
    assert int(ls_dup.contract.known_future_mask.sum().item()) > 0
    assert not bool((ls_dup.contract.known_future_mask & spd_tgt).any().item())

    # S2-M4: post-crop placement rejected even when history_len=0; all-categorical row fails fast
    g_crop = ProcessGraph(
        name="post_crop",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=seq_len, history_len=hist_len, channels=3),
            HistoryCropNode(history_len=hist_len),
            PostCouplingRolePlanner(seq_len=seq_len, history_len=0),
        ],
    )
    with pytest.raises(ValueError, match="HistoryCropNode"):
        g_crop(batch_size=2, device=torch.device("cpu"), rng=torch.Generator().manual_seed(414))

    all_cat_c = ChannelContract._construct_unchecked(
        channel_mask=torch.ones((2, 2), dtype=torch.bool),
        target_mask=torch.zeros((2, 2), dtype=torch.bool),
        known_future_mask=torch.zeros((2, 2), dtype=torch.bool),
        is_binary=torch.zeros((2, 2), dtype=torch.bool),
        obs_mask=torch.ones((2, 2, 96), dtype=torch.bool),
        origin=torch.full((2,), 96, dtype=torch.int64),
        future_cutoff=torch.full((2, 2), 96, dtype=torch.int64),
        is_categorical=torch.ones((2, 2), dtype=torch.bool),
    )
    with pytest.raises(ValueError, match="no eligible non-categorical"):
        PostCouplingRolePlanner(seq_len=64, history_len=32)(
            ProcessState(
                batch_size=2,
                device=torch.device("cpu"),
                data={"latent": torch.zeros((2, 2, 96)), "channel_contract": all_cat_c},
                y={},
                meta={},
            ),
            rng=torch.Generator().manual_seed(415),
        )


def test_r1_rq_mixup_multi_effect_views_and_empty_seq() -> None:
    from aiono.core.types import ChannelContract
    from aiono.processes.coupling import VariableChannelCountNode
    from aiono.processes.covariates import CovariateDriversNode, CovariateEffectsNode
    from aiono.processes.graph import ProcessGraph, Seq
    from aiono.processes.roots_v2 import FluidQueueNode, RootDirichletMixupNode
    from aiono.views import (
        CausalTimeWarpView,
        CovariateDropoutView,
        DiscretizationView,
        LeadingHistoryPadView,
        ObservationLinkView,
        PatchMaskingView,
        PrefixCensorAmpModView,
        RandomCausalFilterView,
    )

    # S2-M1 / S3-L4: long-lengthscale RQ embedding stays PSD with exact unit variance
    rq_node = SpectralGPNode(
        seq_len=32,
        history_len=0,
        channels=4,
        kernels=("rq",),
        lengthscale_range=(32.0, 32.0),
        alpha_range=(4.0, 4.0),
        linear_trend_prob=0.0,
        quad_trend_prob=0.0,
        white_noise_std_range=(0.0, 0.0),
    )
    lags = rq_node.rq_lags.to(dtype=torch.float64)
    gamma = (1.0 + (lags * lags) / (2.0 * 4.0 * 32.0 * 32.0)).pow(-4.0)
    first_row = torch.cat([gamma, gamma[1:-1].flip(dims=(0,))])
    eigs = torch.fft.rfft(first_row).real
    assert eigs.min().item() > -1e-3
    eigs_pos = eigs.clamp(min=0.0)
    full_var = (eigs_pos[0] + 2.0 * eigs_pos[1:-1].sum() + eigs_pos[-1]).item() / len(first_row)
    assert abs(full_var - 1.0) < 1e-4

    # S1-H2 / S2-M2: RootDirichletMixupNode over VariableChannelCountNode emits valid ChannelContract
    from aiono.processes.graph import ProcessNode

    class _MaskedRoot(ProcessNode):
        def __init__(self) -> None:
            super().__init__()
            self.seq = Seq(
                [
                    SpectralGPNode(seq_len=32, history_len=0, channels=4),
                    VariableChannelCountNode(min_channels=2, max_channels=4),
                ]
            )

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            orig_cc = state.data.get("channel_contract")
            out = self.seq(state, rng=rng)
            if orig_cc is not None:
                out.data["channel_contract"] = orig_cc
            return out

    mu_vc = RootDirichletMixupNode(base_root=_MaskedRoot(), max_components=3)
    st_mu = mu_vc(_empty_state(16), rng=torch.Generator().manual_seed(420))
    c_mu = st_mu.data["channel_contract"]
    # Validate strictly by reconstructing ChannelContract
    ChannelContract(
        channel_mask=c_mu.channel_mask,
        target_mask=c_mu.target_mask,
        known_future_mask=c_mu.known_future_mask,
        is_binary=c_mu.is_binary,
        obs_mask=c_mu.obs_mask,
        origin=c_mu.origin,
        future_cutoff=c_mu.future_cutoff,
        is_categorical=c_mu.is_categorical,
    )

    # S1-L2: negative init_backlog_range rejected
    with pytest.raises(ValueError, match="init_backlog_range"):
        FluidQueueNode(seq_len=32, init_backlog_range=(-1.0, 1.0))

    # S2-M7: single genuine driver with 3 modes & multi_effect_prob=1.0 fires on 100% of active edges
    g_me = ProcessGraph(
        name="me_1g",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=2),
            CovariateDriversNode(seq_len=64, history_len=32, num_covariates=1),
            CovariateEffectsNode(
                history_len=32,
                max_lag=8,
                modes=("additive_shift", "rebound", "pairwise_gate"),
                edge_prob=1.0,
                multi_effect_prob=1.0,
            ),
        ],
    )
    ls_me = g_me(batch_size=32, device=torch.device("cpu"), rng=torch.Generator().manual_seed(421))
    em = ls_me.meta["covariate_effects"]
    assert torch.equal(em["multi_effect_mask"], em["edge_mask"])

    # S1-M2 / S2-M5 / S3-M4: max_rate > 700 rejected; float16 unit scale stays finite
    with pytest.raises(ValueError, match="max_rate"):
        ObservationLinkView(max_rate=1000.0)
    obs_f16 = _make_dense_obs(batch_size=2, channels=2, seq_len=32, origin=16)
    obs_f16 = obs_f16.with_updates(x=torch.full_like(obs_f16.x, 8.0, dtype=torch.float16))
    out_f16 = ObservationLinkView(boxcox_prob=1.0, mult_noise_prob=1.0, unit_scale_prob=1.0)(
        obs_f16, rng=torch.Generator().manual_seed(422)
    )
    assert torch.isfinite(out_f16.x).all()

    # S3-M3: disabled PrefixCensorAmpModView preserves float64 bit-identically
    obs_f64 = _make_dense_obs(batch_size=2, channels=2, seq_len=32, origin=16)
    obs_f64 = obs_f64.with_updates(x=obs_f64.x.to(torch.float64))
    out_f64 = PrefixCensorAmpModView()(obs_f64, rng=torch.Generator().manual_seed(423))
    assert torch.equal(out_f64.x, obs_f64.x)

    # S3-M5: LeadingHistoryPadView preserves inactive channels and pre-existing ~obs_mask
    obs_inact = _make_dense_obs(batch_size=2, channels=2, seq_len=32, origin=16)
    cm = obs_inact.contract.channel_mask.clone()
    cm[:, 1] = False
    x_inact = obs_inact.x.clone()
    x_inact[:, 1, :] = 0.0
    obs_inact = obs_inact.with_updates(x=x_inact, contract=obs_inact.contract.replace(channel_mask=cm, obs_mask=obs_inact.contract.obs_mask & cm[:, :, None]))
    out_pad = LeadingHistoryPadView(pad_prob=1.0, min_history_len=4, fill_mode="nan")(
        obs_inact, rng=torch.Generator().manual_seed(424)
    )
    assert torch.equal(out_pad.x[:, 1, :], torch.zeros_like(out_pad.x[:, 1, :]))

    # S2-M6: identity CausalTimeWarpView does not turn observed NaN into observed 0; Diff marks NaN invalid
    obs_nan = _make_dense_obs(batch_size=2, channels=2, seq_len=32, origin=16)
    xn = obs_nan.x.clone()
    xn[:, :, 5] = float("nan")
    obs_nan = obs_nan.with_updates(x=xn)
    out_id_nan = CausalTimeWarpView(warp_prob=1.0, min_speed=1.0)(
        obs_nan, rng=torch.Generator().manual_seed(425)
    )
    assert not bool(out_id_nan.contract.obs_mask[:, :, 5].any().item())
    assert bool(torch.isnan(out_id_nan.x[:, :, 5]).all().item())
    out_diff_nan = RandomCausalFilterView(filter_prob=1.0, modes=("diff",))(
        obs_nan, rng=torch.Generator().manual_seed(426)
    )
    assert not bool(out_diff_nan.contract.obs_mask[:, :, 5:7].any().item())

    # S2-L2: CausalTimeWarpView does not strip calendar_timeline when all rows are skipped
    obs_kf = _make_dense_obs(batch_size=2, channels=2, seq_len=32, origin=16)
    obs_kf = obs_kf.with_updates(
        contract=obs_kf.contract.replace(
            target_mask=torch.zeros((2, 2), dtype=torch.bool),
            known_future_mask=torch.ones((2, 2), dtype=torch.bool),
            future_cutoff=torch.full((2, 2), 32, dtype=torch.int64),
        )
    )
    out_skip = CausalTimeWarpView(warp_prob=1.0, skip_rows_with_known_future=True)(
        obs_kf, rng=torch.Generator().manual_seed(427)
    )
    assert "calendar_timeline" in out_skip.meta["process"]

    # S1-L1: CovariateDropoutView masks y['channel_root_family'] to -1 on dropped channels
    obs_rf = _make_dense_obs(batch_size=2, channels=3, seq_len=32, origin=16)
    obs_rf = obs_rf.with_updates(y={**obs_rf.y, "channel_root_family": torch.tensor([[0, 1, 2], [2, 1, 0]])})
    out_drf = CovariateDropoutView(p_drop_all=1.0)(obs_rf, rng=torch.Generator().manual_seed(428))
    assert bool((out_drf.y["channel_root_family"][:, 1:] == -1).all().item())
    assert torch.equal(out_drf.y["channel_root_family"][:, 0], obs_rf.y["channel_root_family"][:, 0])

    # S3-L2: unbiased markov_renewal duty_cycle
    dv_mr = DiscretizationView(duty_period=4, duty_cycle=0.9, duty_mode="markov_renewal")
    obs_big = _make_dense_obs(batch_size=64, channels=2, seq_len=512, origin=256)
    out_mr = dv_mr(obs_big, rng=torch.Generator().manual_seed(429))
    emp_on = (out_mr.x != 0.0).float().mean().item()
    assert 0.86 < emp_on < 0.94, f"Expected unbiased duty ~0.9, got {emp_on:.3f}"

    # S1-M3 / S2-M9: empty seq_len == 0 across Commit 4 views
    obs_e = _make_dense_obs(batch_size=2, channels=2, seq_len=0, origin=0)
    for v in (
        LeadingHistoryPadView(pad_prob=1.0),
        CovariateDropoutView(p_drop_channel=0.5),
        PatchMaskingView(mask_prob=0.5),
        ObservationLinkView(boxcox_prob=0.5, count_obs_prob=0.5),
        PrefixCensorAmpModView(censor_prob=1.0, floor_mode="origin_prefix"),
        CausalTimeWarpView(warp_prob=1.0),
        RandomCausalFilterView(filter_prob=1.0, modes=("fir", "diff", "damped_cumsum")),
    ):
        out_e = v(obs_e, rng=torch.Generator().manual_seed(430))
        assert out_e.x.shape == (2, 2, 0)


# ---------------------------------------------------------------------------
# Round-2 / Round-3 Review Regression Tests (Seats 1, 2, 3)
# ---------------------------------------------------------------------------


def test_r2_planner_history_budget_nested_crop_and_packed_roots() -> None:
    from aiono.core.types import ChannelContract
    from aiono.processes.coupling import CausalLaggedSCMNode, HistoryCropNode
    from aiono.processes.covariates import PostCouplingRolePlanner
    from aiono.processes.graph import Parallel, ProcessGraph, Scope, Seq
    from aiono.processes.stochastic import build_tier1_root_mixture

    # Codex H5: planner cannot place origin inside upstream SCM fitting window (history_len=64)
    g_h5 = ProcessGraph(
        name="h5_scm",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=32, history_len=64, channels=3),
            CausalLaggedSCMNode(history_len=64, num_hops=1, max_lag=8),
            PostCouplingRolePlanner(seq_len=96, history_len=0, sample_origin=False),
        ],
    )
    with pytest.raises(ValueError, match="history_len=64"):
        g_h5(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(501))

    # Reused _shared_origin=63 rejected; 64 accepted; stacked SCM(64)->SCM(32) preserves 64
    base_st = SpectralGPNode(seq_len=32, history_len=64, channels=3)(
        _empty_state(2), rng=torch.Generator().manual_seed(502)
    )
    scm64 = CausalLaggedSCMNode(history_len=64, num_hops=1, max_lag=8)
    scm32 = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=8)
    st_stack = scm32(
        scm64(base_st, rng=torch.Generator().manual_seed(503)),
        rng=torch.Generator().manual_seed(504),
    )
    assert st_stack.meta["_required_history_len"] == 64

    def _with_origin(src: ProcessState, origin_val: int) -> ProcessState:
        return ProcessState(
            batch_size=src.batch_size,
            device=src.device,
            data={**src.data, "_shared_origin": torch.full((src.batch_size,), origin_val, dtype=torch.int64)},
            y=dict(src.y),
            meta=dict(src.meta),
        )

    planner_ok = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=0.0)
    with pytest.raises(ValueError, match="history_len=64"):
        planner_ok(_with_origin(st_stack, 63), rng=torch.Generator().manual_seed(505))
    out_64 = planner_ok(_with_origin(st_stack, 64), rng=torch.Generator().manual_seed(506))
    assert bool((out_64.data["channel_contract"].origin == 64).all().item())

    # Codex M4: Scope wrapping HistoryCropNode propagates _history_cropped and blocks planner
    scoped_crop = Scope(
        prefix="inner",
        op=Seq([SpectralGPNode(seq_len=64, history_len=32, channels=3), HistoryCropNode(history_len=32)]),
    )
    st_sc = scoped_crop(_empty_state(2), rng=torch.Generator().manual_seed(507))
    assert st_sc.meta.get("_history_cropped") is True
    with pytest.raises(ValueError, match="HistoryCropNode"):
        PostCouplingRolePlanner(seq_len=64, history_len=0, in_key="inner.latent", contract_key="inner.channel_contract", out_key="inner.latent", contract_out_key="inner.channel_contract")(
            st_sc, rng=torch.Generator().manual_seed(508)
        )

    # Parallel wrapping SCM propagates _required_history_len
    par_scm = Parallel(
        branches={
            "b1": Seq([SpectralGPNode(seq_len=32, history_len=48, channels=2), CausalLaggedSCMNode(history_len=48, num_hops=1, max_lag=8)]),
        }
    )
    st_par = par_scm(_empty_state(2), rng=torch.Generator().manual_seed(509))
    assert st_par.meta.get("_required_history_len") == 48

    # Claude R3: uncoupled build_tier1_root_mixture -> SCM -> planner retains eligible known_future
    g_mix = ProcessGraph(
        name="r3_mix_scm",
        outputs={"latent", "channel_contract"},
        graph=[
            build_tier1_root_mixture(seq_len=64, history_len=32, channels=5),
            CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=8, edge_prob=0.3),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0, sample_origin=False),
        ],
    )
    ls_mix = g_mix(batch_size=32, device=torch.device("cpu"), rng=torch.Generator().manual_seed(510))
    assert bool(ls_mix.contract.known_future_mask.any().item())
    # Verify zero known_future on descendants of selected targets in the same run
    adj = ls_mix.meta["causal_dag"]["adjacency"] != 0.0
    reach = torch.eye(5, dtype=torch.bool)[None].expand(32, -1, -1) | adj
    desc = (reach & ls_mix.contract.target_mask[:, None, :]).any(dim=2)
    assert not bool((ls_mix.contract.known_future_mask & desc).any().item())


def test_r2_rq_long_seq_mixup_nan_adstock_nan_and_views_dtypes() -> None:
    from aiono.core.types import ChannelContract
    from aiono.processes.coupling import CausalKernelCouplingNode
    from aiono.processes.graph import ProcessNode
    from aiono.processes.roots_v2 import RootDirichletMixupNode
    from aiono.views import CausalTimeWarpView, ObservationLinkView, PrefixCensorAmpModView, RandomCausalFilterView

    # Codex M1 / Claude R2: RQ grid never shrinks below total_len (> 16,384 cap)
    rq_long = SpectralGPNode(
        seq_len=33000,
        history_len=0,
        channels=1,
        kernels=("rq",),
        lengthscale_range=(512.0, 512.0),
        alpha_range=(2.0, 2.0),
        linear_trend_prob=0.0,
        quad_trend_prob=0.0,
        white_noise_std_range=(0.0, 0.0),
    )
    assert rq_long.rq_pad_len >= rq_long.dh_pad_len >= 33000
    st_long = rq_long(_empty_state(1), rng=torch.Generator().manual_seed(520))
    assert st_long.data["latent"].shape == (1, 1, 33000)
    assert torch.isfinite(st_long.data["latent"]).all()
    wrap_gap = 2 * rq_long.rq_pad_len - 32999
    wrap_corr = (1.0 + (wrap_gap * wrap_gap) / (2.0 * 2.0 * 512.0 * 512.0)) ** (-2.0)
    assert wrap_corr < 1e-4

    # Codex M2: RootDirichletMixupNode masks inactive NaNs even when contract_key=None,
    # and marks active NaNs unobserved when a ChannelContract is present.
    class _FixedNaNRoot(ProcessNode):
        def __init__(self, *, with_contract: bool, active_nan: bool) -> None:
            super().__init__()
            self.with_contract = with_contract
            self.active_nan = active_nan

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            # Batch arrives as B * K = 8 * 3 = 24 rows, reshape view [8, 3]
            x = torch.randn((state.batch_size, 2, 16), generator=rng)
            if self.active_nan:
                x[:, 0, 4] = float("nan")
            else:
                x.reshape(32, 3, 2, 16)[:, 1:, :, :] = float("nan")
            state.data["latent"] = x
            if self.with_contract:
                state.data["channel_contract"] = ChannelContract.default_univariate(
                    batch_size=state.batch_size, channels=2, seq_len=16, device=state.device
                )
            return state

    mu_nocontract = RootDirichletMixupNode(
        base_root=_FixedNaNRoot(with_contract=False, active_nan=False),
        max_components=3,
        contract_key=None,
    )
    st_nc = mu_nocontract(_empty_state(32), rng=torch.Generator().manual_seed(521))
    k_b_nc = st_nc.meta["root_dirichlet_mixup"]["num_components"]
    assert bool((k_b_nc == 1).any().item())
    assert torch.isfinite(st_nc.data["latent"][k_b_nc == 1]).all()

    mu_act_nan = RootDirichletMixupNode(
        base_root=_FixedNaNRoot(with_contract=True, active_nan=True),
        max_components=3,
    )
    st_an = mu_act_nan(_empty_state(32), rng=torch.Generator().manual_seed(522))
    assert not bool(st_an.data["channel_contract"].obs_mask[:, 0, 4].any().item())

    # Codex M3: CausalKernelCouplingNode adstock propagates NaN identically to obs_mask=False
    x_base = torch.randn((4, 3, 96), generator=torch.Generator().manual_seed(523))
    c_mask = ChannelContract.default_univariate(batch_size=4, channels=3, seq_len=96, device=torch.device("cpu"))
    obs_m = c_mask.obs_mask.clone()
    obs_m[:, :, 10] = False
    x_nan = x_base.clone()
    x_nan[:, :, 10] = float("nan")
    kc = CausalKernelCouplingNode(history_len=32, modes=("adstock",), max_lag=16, scale_margin=4)
    st_km = kc(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={"latent": x_base.clone(), "channel_contract": c_mask.replace(obs_mask=obs_m)}, y={}, meta={}),
        rng=torch.Generator().manual_seed(524),
    )
    st_kn = kc(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={"latent": x_nan, "channel_contract": c_mask}, y={}, meta={}),
        rng=torch.Generator().manual_seed(524),
    )
    assert torch.equal(st_km.data["channel_contract"].obs_mask, st_kn.data["channel_contract"].obs_mask)

    # Codex M8 / Claude R1: ObservationLinkView works on float64 (disabled + active);
    # PrefixCensorAmpModView clamps float16 amp_mod safely.
    obs_f64 = _make_dense_obs(batch_size=2, channels=2, seq_len=32, origin=16)
    obs_f64 = obs_f64.with_updates(x=obs_f64.x.to(torch.float64))
    out_ol_noop = ObservationLinkView()(obs_f64, rng=torch.Generator().manual_seed(525))
    assert out_ol_noop.x.dtype == torch.float64
    assert torch.equal(out_ol_noop.x, obs_f64.x)
    out_ol_act = ObservationLinkView(
        boxcox_prob=1.0, mult_noise_prob=1.0, unit_scale_prob=1.0, count_obs_prob=0.5, max_rate=8.0
    )(obs_f64, rng=torch.Generator().manual_seed(526))
    assert out_ol_act.x.dtype == torch.float64
    assert torch.isfinite(out_ol_act.x).all()

    obs_f16 = _make_dense_obs(batch_size=4, channels=3, seq_len=32, origin=16)
    obs_f16 = obs_f16.with_updates(x=torch.full_like(obs_f16.x, 60000.0, dtype=torch.float16))
    out_amp16 = PrefixCensorAmpModView(amp_mod_prob=1.0)(obs_f16, rng=torch.Generator().manual_seed(527))
    assert out_amp16.x.dtype == torch.float16
    assert torch.isfinite(out_amp16.x).all()

    # Codex M6 / Seat 1 Low #2: damped_cumsum marks injected NaN invalid while keeping future finite observed
    obs_dc = _make_dense_obs(batch_size=2, channels=2, seq_len=32, origin=16)
    x_dc = obs_dc.x.clone()
    x_dc[:, :, 5] = float("nan")
    obs_dc = obs_dc.with_updates(x=x_dc)
    out_dc = RandomCausalFilterView(filter_prob=1.0, modes=("damped_cumsum",))(
        obs_dc, rng=torch.Generator().manual_seed(528)
    )
    assert not bool(out_dc.contract.obs_mask[:, :, 5].any().item())
    assert bool(torch.isnan(out_dc.x[:, :, 5]).all().item())
    assert bool(out_dc.contract.obs_mask[:, :, 6:].all().item())
    assert torch.isfinite(out_dc.x[:, :, 6:]).all()

    # Seat 1 Low #1 / Claude L6 + Codex Low (warp metadata):
    # warped view preserves masked sentinel values; min_speed=1.0 preserves calendar_timeline.
    obs_wm = _make_dense_obs(batch_size=2, channels=2, seq_len=32, origin=16)
    x_wm = obs_wm.x.clone()
    om_wm = obs_wm.contract.obs_mask.clone()
    om_wm[:, :, 8:12] = False
    x_wm[:, :, 8:12] = -999.0
    obs_wm = obs_wm.with_updates(x=x_wm, contract=obs_wm.contract.replace(obs_mask=om_wm))
    out_wm = CausalTimeWarpView(warp_prob=1.0, min_speed=0.6, max_lag=8.0)(
        obs_wm, rng=torch.Generator().manual_seed(529)
    )
    assert torch.equal(out_wm.x[:, :, 8:12], torch.full_like(out_wm.x[:, :, 8:12], -999.0))
    out_id_cal = CausalTimeWarpView(warp_prob=1.0, min_speed=1.0)(
        obs_wm, rng=torch.Generator().manual_seed(530)
    )
    assert "calendar_timeline" in out_id_cal.meta["process"]


# ---------------------------------------------------------------------------
# Round-3 / Round-4 Review Regression Tests (Seats 1, 2, 3)
# ---------------------------------------------------------------------------


def test_r3_round4_history_guards_mixup_fp16_nan_filters_roles_rq_and_warp() -> None:
    from aiono.core.types import ChannelContract, LatentState, ModelInput
    from aiono.datasets.hybrid import PrefetchedShardTensor, compute_plan_digest
    from aiono.processes.coupling import (
        CausalLaggedSCMNode,
        CointegrationCouplingNode,
        FunctionalCouplingNode,
        HistoryCropNode,
    )
    from aiono.processes.covariates import (
        CovariateEffectsNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
    )
    from aiono.processes.graph import ProcessGraph, ProcessNode, Seq
    from aiono.processes.roots_v2 import PerChannelRootMixtureNode, RootDirichletMixupNode
    from aiono.processes.shard_pool import ShardPoolProcessNode
    from aiono.views import (
        CausalTimeWarpView,
        DenseLatentView,
        RandomCausalFilterView,
        VariatePermutationView,
    )

    # Codex H6 & Claude High 1: FunctionalCoupling, CointegrationCoupling, and
    # ShardPoolProcessNode(normalize_prefix_h=True) publish _required_history_len.
    for name, node in (
        ("func", FunctionalCouplingNode(history_len=64, max_lag=8)),
        ("coint", CointegrationCouplingNode(history_len=64, preserve_residuals=True)),
    ):
        g_up = ProcessGraph(
            name=f"h6_{name}",
            outputs={"latent", "channel_contract"},
            graph=[
                SpectralGPNode(seq_len=32, history_len=64, channels=3),
                node,
                PostCouplingRolePlanner(seq_len=96, history_len=0, sample_origin=False),
            ],
        )
        with pytest.raises(ValueError, match="history_len=64"):
            g_up(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(601))

    row_ids = torch.arange(2, dtype=torch.int64)
    crop_offsets = torch.zeros((2,), dtype=torch.int64)
    manifest_sha = "a" * 64
    shard = PrefetchedShardTensor(
        data=torch.randn((2, 3, 96), generator=torch.Generator().manual_seed(602)),
        manifest_sha256=manifest_sha,
        plan_digest=compute_plan_digest(
            manifest_sha256=manifest_sha,
            node_path="off",
            row_ids=row_ids,
            crop_offsets=crop_offsets,
        ),
        node_path="off",
        split="train",
        saw_text=False,
        benchmark_tag=None,
        shard_ids=torch.zeros((2,), dtype=torch.int64),
        row_ids=row_ids,
        local_row_ids=row_ids,
        crop_offsets=crop_offsets,
        has_oracle=False,
        reuse_stats={"max_reuse": 1},
    )
    st_sh = ProcessState(
        batch_size=2,
        device=torch.device("cpu"),
        data={},
        y={},
        meta={},
        preloaded_shards={"off": shard},
    )
    st_sh = ShardPoolProcessNode(
        node_path="off", seq_len=32, history_len=64, channels=3, normalize_prefix_h=True
    )(st_sh, rng=torch.Generator().manual_seed(603))
    assert st_sh.meta["_required_history_len"] == 64
    with pytest.raises(ValueError, match="history_len=64"):
        PostCouplingRolePlanner(seq_len=96, history_len=0, sample_origin=False)(
            st_sh, rng=torch.Generator().manual_seed(604)
        )

    # Codex H7 & Claude L-a: RootDirichletMixupNode & PerChannelRootMixtureNode preserve
    # _required_history_len and _history_cropped independently of discarded root metadata.
    class _WrappedSCM(ProcessNode):
        def __init__(self) -> None:
            super().__init__()
            self.seq = Seq(
                [
                    SpectralGPNode(seq_len=32, history_len=64, channels=3),
                    CausalLaggedSCMNode(history_len=64, num_hops=1, max_lag=8),
                ]
            )

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            orig_cc = state.data.get("channel_contract")
            out = self.seq(state, rng=rng)
            if orig_cc is not None:
                out.data["channel_contract"] = orig_cc
            return out

    class _WrappedCrop(ProcessNode):
        def __init__(self) -> None:
            super().__init__()
            self.seq = Seq(
                [
                    SpectralGPNode(seq_len=64, history_len=32, channels=1),
                    HistoryCropNode(history_len=32),
                ]
            )

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            orig_cc = state.data.get("channel_contract")
            out = self.seq(state, rng=rng)
            if orig_cc is not None:
                out.data["channel_contract"] = orig_cc
            return out

    st_mix_scm = RootDirichletMixupNode(base_root=_WrappedSCM(), max_components=2)(
        _empty_state(4), rng=torch.Generator().manual_seed(605)
    )
    assert st_mix_scm.meta["_required_history_len"] == 64
    with pytest.raises(ValueError, match="history_len=64"):
        PostCouplingRolePlanner(seq_len=96, history_len=0, sample_origin=False)(
            st_mix_scm, rng=torch.Generator().manual_seed(606)
        )
    st_mix_crop = RootDirichletMixupNode(base_root=_WrappedCrop(), max_components=2)(
        _empty_state(2), rng=torch.Generator().manual_seed(607)
    )
    assert st_mix_crop.meta.get("_history_cropped") is True
    st_pc_crop = PerChannelRootMixtureNode(
        families={"c": _WrappedCrop}, channels=2
    )(_empty_state(2), rng=torch.Generator().manual_seed(608))
    assert st_pc_crop.meta.get("_history_cropped") is True

    # Codex H8: finite extreme fp16 future targets must NOT poison unrelated known_future channels
    seq_len, hist_len = 64, 32
    base16 = SpectralGPNode(seq_len=seq_len, history_len=hist_len, channels=12)(
        _empty_state(16), rng=torch.Generator().manual_seed(609)
    )
    x16 = base16.data["latent"].to(torch.float16)
    scm16 = CausalLaggedSCMNode(
        history_len=hist_len, num_hops=4, max_lag=4, mechanisms=("linear",), edge_prob=0.3
    )
    pl16 = PostCouplingRolePlanner(
        seq_len=seq_len, history_len=hist_len, known_future_prob=1.0, sample_origin=False
    )

    def _run16(sig16: torch.Tensor):
        st = ProcessState(
            batch_size=16,
            device=torch.device("cpu"),
            data={"latent": sig16.clone(), "channel_contract": base16.data["channel_contract"]},
            y={},
            meta={},
        )
        st = scm16(st, rng=torch.Generator().manual_seed(610))
        st = pl16(st, rng=torch.Generator().manual_seed(611))
        ls = LatentState(
            centers=torch.zeros(16, 1),
            latent=st.data["latent"],
            events=None,
            y=st.y,
            meta=st.meta,
            contract=st.data["channel_contract"],
        )
        return st, ModelInput.from_observation(
            DenseLatentView()(ls), mask_unavailable=True, unavailable_fill="zero"
        )

    st16_0, mi16_0 = _run16(x16)
    x16_pert = x16.clone()
    t16 = st16_0.data["channel_contract"].target_mask
    x16_pert[:, :, 64:] = torch.where(
        t16[:, :, None],
        torch.full_like(x16_pert[:, :, 64:], 65504.0),
        x16_pert[:, :, 64:],
    )
    _, mi16_p = _run16(x16_pert)
    kf16 = st16_0.data["channel_contract"].known_future_mask
    assert bool(kf16.any().item())
    assert torch.equal(mi16_0.x[kf16], mi16_p.x[kf16])

    # Codex M10: SCM prefix stats treat NaN identically to explicit obs_mask=False
    xb = torch.randn((4, 4, 96), generator=torch.Generator().manual_seed(612))
    cb = ChannelContract.default_univariate(
        batch_size=4, channels=4, seq_len=96, device=torch.device("cpu")
    )
    om = cb.obs_mask.clone()
    om[:, :, 10] = False
    xn = xb.clone()
    xn[:, :, 10] = float("nan")
    scm_m = CausalLaggedSCMNode(history_len=32, num_hops=2, max_lag=8, edge_prob=0.8)
    sm_mask = scm_m(
        ProcessState(
            batch_size=4,
            device=torch.device("cpu"),
            data={"latent": xb.clone(), "channel_contract": cb.replace(obs_mask=om)},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(613),
    )
    sm_nan = scm_m(
        ProcessState(
            batch_size=4,
            device=torch.device("cpu"),
            data={"latent": xn, "channel_contract": cb},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(613),
    )
    assert torch.equal(
        sm_mask.data["channel_contract"].obs_mask, sm_nan.data["channel_contract"].obs_mask
    )
    assert torch.equal(sm_mask.data["latent"], sm_nan.data["latent"])

    # Codex M11 / Claude Medium 1: RandomCausalFilterView clamps finite fp16 overflows across all 3 modes
    for mode in ("fir", "diff", "damped_cumsum"):
        obs_hf = _make_dense_obs(batch_size=4, channels=3, seq_len=32, origin=16)
        x_hf = torch.full_like(obs_hf.x, 60000.0, dtype=torch.float16)
        if mode == "diff":
            signs = torch.where(torch.arange(32) % 2 == 0, 1.0, -1.0).to(torch.float16)
            x_hf = x_hf * signs[None, None, :]
        obs_hf = obs_hf.with_updates(x=x_hf)
        out_hf = RandomCausalFilterView(filter_prob=1.0, modes=(mode,))(
            obs_hf, rng=torch.Generator().manual_seed(614)
        )
        assert out_hf.x.dtype == torch.float16
        assert torch.isfinite(out_hf.x).all()

    # Codex M12: PostCouplingRolePlanner retires y['covariate_roles'] so VariatePermutationView works
    g_perm = ProcessGraph(
        name="m12_perm",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=2),
            LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver", "confounded_proxy", "independent_decoy")),
            CovariateEffectsNode(history_len=32, max_lag=8),
            CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=8),
            PostCouplingRolePlanner(seq_len=64, history_len=32),
        ],
    )
    ls_perm = g_perm(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(615))
    assert "covariate_roles" not in ls_perm.y
    permed = VariatePermutationView()(
        DenseLatentView()(ls_perm), rng=torch.Generator().manual_seed(616)
    )
    assert permed.y["channel_roles"].shape == (4, 5)

    # Codex M13 / Claude L-c / L11: intercept production RQ eigenvalues passed to torch.sqrt
    from unittest.mock import patch

    real_sqrt = torch.sqrt
    for t_val, ell_val in ((32769, 32769.0), (33000, 16500.0)):
        rq_m = SpectralGPNode(
            seq_len=t_val,
            history_len=0,
            channels=1,
            kernels=("rq",),
            lengthscale_range=(ell_val, ell_val),
            alpha_range=(4.0, 4.0),
            linear_trend_prob=0.0,
            quad_trend_prob=0.0,
            white_noise_std_range=(0.0, 0.0),
        )
        captured: list[torch.Tensor] = []

        def _capture_sqrt(inp: torch.Tensor, *args, **kwargs):
            if inp.shape[-1] == rq_m.rq_pad_len + 1:
                captured.append(inp.detach().clone())
            return real_sqrt(inp, *args, **kwargs)

        with patch.object(torch, "sqrt", side_effect=_capture_sqrt):
            out_rq = rq_m._sample_rq_circulant(
                torch.tensor([[ell_val]], dtype=torch.float32),
                torch.tensor([[4.0]], dtype=torch.float32),
                rng=torch.Generator().manual_seed(618),
                device=torch.device("cpu"),
            )
        assert out_rq.shape == (1, 1, t_val) and torch.isfinite(out_rq).all()
        assert len(captured) == 1
        e_prod = captured[0][0, 0].to(dtype=torch.float64)
        dh_len = 2 * rq_m.rq_pad_len
        out_var = (e_prod[0] + 2.0 * e_prod[1:-1].sum() + e_prod[-1]).item() / float(dh_len)
        assert abs(out_var - 1.0) < 1e-5

    # Codex L8: CausalTimeWarpView(max_lag=0.0) preserves calendar_timeline
    obs_ml0 = _make_dense_obs(batch_size=2, channels=2, seq_len=32, origin=16)
    out_ml0 = CausalTimeWarpView(warp_prob=1.0, min_speed=0.6, max_lag=0.0)(
        obs_ml0, rng=torch.Generator().manual_seed(617)
    )
    assert torch.equal(out_ml0.x, obs_ml0.x)
    assert "calendar_timeline" in out_ml0.meta["process"]


# ---------------------------------------------------------------------------
# Round-4 / Round-5 Review Regression Tests (Seats 1, 2, 3)
# ---------------------------------------------------------------------------


def test_r4_round5_anticipation_effects_history_wrappers_extremes_quad_and_cutoffs() -> None:
    from aiono.core.types import ChannelContract, LatentState, ModelInput
    from aiono.processes.coupling import CausalKernelCouplingNode, CausalLaggedSCMNode
    from aiono.processes.covariates import (
        CovariateEffectsNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
    )
    from aiono.processes.graph import Parallel, ProcessGraph, ProcessNode, Scope, Seq, Switch
    from aiono.processes.roots_v2 import RootDirichletMixupNode
    from aiono.views import (
        DenseLatentView,
        LeadingHistoryPadView,
        PrefixCensorAmpModView,
        RandomCausalFilterView,
    )

    # Codex H9: anticipatory genuine drivers (and SCM ancestors) cannot become targets
    base_h9_t = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(701)
    )
    base_h9_d = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy")
    )(base_h9_t, rng=torch.Generator().manual_seed(702))
    eff_h9 = CovariateEffectsNode(history_len=32, max_lag=8, enable_lead=True, lead_prob=1.0)
    scm_h9 = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=8, edge_prob=0.2)
    pl_h9 = PostCouplingRolePlanner(
        seq_len=64, history_len=32, known_future_prob=0.0, sample_origin=False
    )

    def _clone_ps(s: ProcessState) -> ProcessState:
        return ProcessState(
            batch_size=s.batch_size,
            device=s.device,
            data={
                k: (v.clone() if isinstance(v, torch.Tensor) else v)
                for k, v in s.data.items()
            },
            y={k: v.clone() for k, v in s.y.items()},
            meta=dict(s.meta),
        )

    def _run_h9(st_in: ProcessState):
        st = eff_h9(_clone_ps(st_in), rng=torch.Generator().manual_seed(703))
        st = scm_h9(st, rng=torch.Generator().manual_seed(704))
        st = pl_h9(st, rng=torch.Generator().manual_seed(705))
        ls = LatentState(
            centers=torch.zeros(16, 1),
            latent=st.data["latent"],
            events=None,
            y=st.y,
            meta=st.meta,
            contract=st.data["channel_contract"],
        )
        return st, ModelInput.from_observation(
            DenseLatentView()(ls), mask_unavailable=True, unavailable_fill="zero"
        )

    st9_0, mi9_0 = _run_h9(base_h9_d)
    ant_m = st9_0.meta["causal_dag"]["anticipatory_target_mask"]
    assert not bool((st9_0.data["channel_contract"].target_mask & ant_m).any().item())
    pert_h9 = _clone_ps(base_h9_d)
    ori9 = int(st9_0.data["channel_contract"].origin[0].item())
    t9 = st9_0.data["channel_contract"].target_mask
    # Targets sit in cols 0..1 and covariates in cols 2..3
    pert_h9.data["covariates"][:, :, ori9:] = torch.where(
        t9[:, 2:, None],
        pert_h9.data["covariates"][:, :, ori9:] + 50.0,
        pert_h9.data["covariates"][:, :, ori9:],
    )
    _, mi9_p = _run_h9(pert_h9)
    assert torch.equal(mi9_0.x[:, :, :ori9], mi9_p.x[:, :, :ori9])

    # Codex H10 / Claude High 1: CovariateEffectsNode(history_len=64) blocks origin < 64
    g_h10 = ProcessGraph(
        name="h10_eff",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=2),
            LinkedDriversNode(
                seq_len=64,
                history_len=32,
                origin_frac_range=(0.2, 0.4),
                roles=("genuine_driver", "independent_decoy"),
            ),
            CovariateEffectsNode(history_len=64, max_lag=8, enable_lead=False),
            CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=8),
            PostCouplingRolePlanner(seq_len=64, history_len=32, sample_origin=False),
        ],
    )
    with pytest.raises(ValueError, match="history_len=64"):
        g_h10(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(706))

    # Codex H11: wrapped CovariateEffectsNode retains sticky disqualifying flag across all wrappers
    class _EffectsRoot(ProcessNode):
        def __init__(self) -> None:
            super().__init__()
            self.seq = Seq(
                [
                    SpectralGPNode(seq_len=64, history_len=32, channels=2),
                    LinkedDriversNode(
                        seq_len=64,
                        history_len=32,
                        roles=("genuine_driver", "consequence"),
                        emit_role_label=False,
                    ),
                    CovariateEffectsNode(history_len=32, max_lag=8, enable_lead=False),
                ]
            )

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            orig_cc = state.data.get("channel_contract")
            out = self.seq(state, rng=rng)
            if orig_cc is not None:
                out.data["channel_contract"] = orig_cc
            return out

    class _StripY(ProcessNode):
        def __init__(self, inner: ProcessNode) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            out = self.inner(state, rng=rng)
            out.y.clear()
            out.data = {
                k: v for k, v in out.data.items() if k in ("sel", "latent", "channel_contract")
            }
            return out

    wrapped_specs = [
        ("mixup", RootDirichletMixupNode(base_root=_StripY(_EffectsRoot()), max_components=2), "latent", "channel_contract"),
        ("scope", Scope(prefix="s", op=_StripY(_EffectsRoot())), "s.latent", "s.channel_contract"),
        ("parallel", Parallel(branches={"p": _StripY(_EffectsRoot())}), "p.latent", "p.channel_contract"),
    ]
    for label, wrapper, lk, ck in wrapped_specs:
        st_w = wrapper(_empty_state(4), rng=torch.Generator().manual_seed(707))
        assert st_w.meta.get("_has_disqualifying_role_meta") is True, label
        st_w = CausalLaggedSCMNode(
            history_len=32, num_hops=1, max_lag=8, in_key=lk, out_key=lk, contract_key=ck
        )(st_w, rng=torch.Generator().manual_seed(708))
        st_w = PostCouplingRolePlanner(
            seq_len=64,
            history_len=32,
            known_future_prob=1.0,
            in_key=lk,
            out_key=lk,
            contract_key=ck,
            contract_out_key=ck,
        )(st_w, rng=torch.Generator().manual_seed(709))
        assert not bool(st_w.data[ck].known_future_mask.any().item()), label

    # Switch wrapper check
    class _Selector(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            state.data["sel"] = torch.zeros((state.batch_size,), dtype=torch.int64, device=state.device)
            return state

    st_sw = Seq(
        [
            _Selector(),
            Switch(label_key="sel", cases={0: _StripY(_EffectsRoot())}),
            CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=8),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        ]
    )(_empty_state(4), rng=torch.Generator().manual_seed(710))
    assert not bool(st_sw.data["channel_contract"].known_future_mask.any().item())

    # Codex M14 / Claude Low 2: extreme finite bf16/fp32 sign-changing damped_cumsum & fp64 > fp32 range
    for dt in (torch.bfloat16, torch.float32):
        obs_ex = _make_dense_obs(batch_size=4, channels=3, seq_len=32, origin=16)
        x_ex = torch.full((4, 3, 32), 1e38, dtype=dt)
        x_ex[:, :, 16:] = -1e38
        out_ex = RandomCausalFilterView(filter_prob=1.0, modes=("damped_cumsum",))(
            obs_ex.with_updates(x=x_ex), rng=torch.Generator().manual_seed(711)
        )
        assert torch.isfinite(out_ex.x[out_ex.contract.obs_mask]).all()
    obs_64b = _make_dense_obs(batch_size=2, channels=2, seq_len=32, origin=16)
    out_64b = RandomCausalFilterView(filter_prob=1.0, modes=("fir", "diff", "damped_cumsum"))(
        obs_64b.with_updates(x=torch.full((2, 2, 32), 1e100, dtype=torch.float64)),
        rng=torch.Generator().manual_seed(712),
    )
    assert bool(out_64b.contract.obs_mask.all().item())
    assert torch.isfinite(out_64b.x).all()
    for kc_mode in ("adstock", "arbitrary_lag"):
        c_ex = ChannelContract.default_univariate(
            batch_size=4, channels=4, seq_len=96, device=torch.device("cpu")
        )
        st_kex = CausalKernelCouplingNode(
            history_len=32, modes=(kc_mode,), max_lag=8, scale_margin=4
        )(
            ProcessState(
                batch_size=4,
                device=torch.device("cpu"),
                data={"latent": torch.full((4, 4, 96), 2e38, dtype=torch.float32), "channel_contract": c_ex},
                y={},
                meta={},
            ),
            rng=torch.Generator().manual_seed(713),
        )
        assert torch.isfinite(st_kex.data["latent"][st_kex.data["channel_contract"].obs_mask]).all()

    # Codex M15: quadratic per-edge activation excludes missing parent entries from normalization
    x_q = torch.ones((64, 2, 64), dtype=torch.float32)
    c_q = ChannelContract.default_univariate(
        batch_size=64, channels=2, seq_len=64, device=torch.device("cpu")
    )
    om_q = c_q.obs_mask.clone()
    om_q[:, :, 12] = False
    scm_q = CausalLaggedSCMNode(
        history_len=32,
        num_hops=1,
        max_lag=1,
        self_weight=0.0,
        per_edge_activations=True,
        edge_prob=1.0,
        mechanisms=("linear",),
    )
    sq_full = scm_q(
        ProcessState(batch_size=64, device=torch.device("cpu"), data={"latent": x_q.clone(), "channel_contract": c_q}, y={}, meta={}),
        rng=torch.Generator().manual_seed(714),
    )
    sq_miss = scm_q(
        ProcessState(batch_size=64, device=torch.device("cpu"), data={"latent": x_q.clone(), "channel_contract": c_q.replace(obs_mask=om_q)}, y={}, meta={}),
        rng=torch.Generator().manual_seed(714),
    )
    torch.testing.assert_close(
        sq_full.data["latent"][:, :, 40], sq_miss.data["latent"][:, :, 40], rtol=1e-5, atol=1e-5
    )

    # Codex M16: explicit future_cutoff < origin respected by planner, origin_prefix censor, and pad
    c_cut = ChannelContract._construct_unchecked(
        channel_mask=torch.ones((4, 2), dtype=torch.bool),
        target_mask=torch.tensor([[True, False]]).expand(4, 2).clone(),
        known_future_mask=torch.zeros((4, 2), dtype=torch.bool),
        is_binary=torch.zeros((4, 2), dtype=torch.bool),
        obs_mask=torch.ones((4, 2, 32), dtype=torch.bool),
        origin=torch.full((4,), 16, dtype=torch.int64),
        future_cutoff=torch.tensor([[8, 16]], dtype=torch.int64).expand(4, 2).clone(),
        is_categorical=torch.zeros((4, 2), dtype=torch.bool),
    )
    st_cut = PostCouplingRolePlanner(seq_len=32, history_len=0, known_future_prob=0.0)(
        ProcessState(
            batch_size=4,
            device=torch.device("cpu"),
            data={"latent": torch.randn((4, 2, 32)), "channel_contract": c_cut},
            y={},
            meta={"origin_sampled": True},
        ),
        rng=torch.Generator().manual_seed(715),
    )
    assert bool((st_cut.data["channel_contract"].future_cutoff[:, 0] == 8).all().item())

    obs_cut_a = _make_dense_obs(batch_size=4, channels=2, seq_len=32, origin=16)
    x_ca = torch.arange(32, dtype=torch.float32)[None, None, :].expand(4, 2, 32).clone()
    x_cb = x_ca.clone()
    x_ca[:, 0, 8:16] = 100.0
    x_cb[:, 0, 8:16] = -100.0
    obs_ca = obs_cut_a.with_updates(x=x_ca, contract=c_cut)
    obs_cb = obs_cut_a.with_updates(x=x_cb, contract=c_cut)
    pc_v = PrefixCensorAmpModView(censor_prob=1.0, floor_mode="origin_prefix", censor_quantile=0.5)
    out_ca = pc_v(obs_ca, rng=torch.Generator().manual_seed(716))
    out_cb = pc_v(obs_cb, rng=torch.Generator().manual_seed(716))
    assert torch.equal(out_ca.x[:, 0, :8], out_cb.x[:, 0, :8])

    out_lp = LeadingHistoryPadView(
        pad_prob=1.0, min_history_len=8, require_observed=True
    )(obs_ca, rng=torch.Generator().manual_seed(717))
    assert bool(out_lp.contract.obs_mask[:, 0, :8].all().item())


# ---------------------------------------------------------------------------
# Round-5 / Round-6 Review Regression Tests (Seats 1, 2, 3)
# ---------------------------------------------------------------------------


def test_r5_round6_indirect_repeated_noop_cutoffs_mixup_int_fp64() -> None:
    from aiono.core.types import ChannelContract, InterventionSpec, LatentState, ModelInput
    from aiono.processes.coupling import CausalKernelCouplingNode, CausalLaggedSCMNode
    from aiono.processes.covariates import (
        CovariateEffectsNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
    )
    from aiono.processes.graph import ProcessGraph, ProcessNode, Scope, Seq
    from aiono.processes.roots_v2 import RootDirichletMixupNode
    from aiono.views import (
        DenseLatentView,
        LeadingHistoryPadView,
        ObservationLinkView,
        PrefixCensorAmpModView,
    )

    # Codex H12 / Seat 1 H1 / Claude High 1: indirect_cause ancestors excluded from target selection
    g_ind = ProcessGraph(
        name="h12_ind",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=1),
            LinkedDriversNode(
                seq_len=64,
                history_len=32,
                roles=("indirect_cause", "genuine_driver", "independent_decoy"),
                known_future_override=(True, True, False),
                indirect_lag_range=(1, 1),
                origin_frac_range=(0.5, 0.5),
            ),
            CovariateEffectsNode(
                history_len=32, max_lag=8, edge_prob=1.0, enable_lead=True, lead_prob=1.0, max_lead=4
            ),
            PostCouplingRolePlanner(
                seq_len=64, history_len=32, target_prob=0.5, known_future_prob=0.0, sample_origin=False
            ),
        ],
    )
    ls_ind0 = g_ind(batch_size=32, device=torch.device("cpu"), rng=torch.Generator().manual_seed(801))
    ant_ind = ls_ind0.meta["covariate_effects"]["anticipatory_target_mask"]
    assert bool(ant_ind[:, 1].all().item())
    assert not bool(ls_ind0.contract.target_mask[:, 1].any().item())
    # Perturb post-origin values ONLY on covariate channels actually selected as targets (cols 1..3).
    t_ind = ls_ind0.contract.target_mask
    repl_ind = torch.zeros((32, 96), dtype=torch.float32)
    repl_ind[:, 64:] = 50.0
    specs_ind = tuple(
        InterventionSpec(
            target_channel=col,
            mode="replace_tensor",
            replacement=torch.where(
                t_ind[:, col : col + 1] & (torch.arange(96)[None, :] >= 64),
                repl_ind,
                torch.zeros_like(repl_ind),
            ),
            t_start=64,
        )
        for col in (1, 2, 3)
        if bool(t_ind[:, col].any().item())
    )
    if specs_ind:
        ls_ind_p = g_ind(
            batch_size=32,
            device=torch.device("cpu"),
            rng=torch.Generator().manual_seed(801),
            interventions=specs_ind,
        )
        assert torch.equal(ls_ind0.latent[:, :, :64], ls_ind_p.latent[:, :, :64])

    # Codex H13: repeated CovariateEffectsNode merges first-stage anticipatory mask
    g_rep = ProcessGraph(
        name="h13_rep",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=2),
            LinkedDriversNode(
                seq_len=64,
                history_len=32,
                roles=("genuine_driver", "independent_decoy"),
                known_future_override=(True, False),
            ),
            CovariateEffectsNode(history_len=32, max_lag=8, enable_lead=True, lead_prob=1.0),
            CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=8),
            LinkedDriversNode(
                seq_len=64,
                history_len=32,
                roles=("genuine_driver", "independent_decoy"),
            ),
            CovariateEffectsNode(history_len=32, max_lag=8, enable_lead=False),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=0.0, sample_origin=False),
        ],
    )
    ls_rep = g_rep(batch_size=16, device=torch.device("cpu"), rng=torch.Generator().manual_seed(802))
    rep_ant = ls_rep.meta["covariate_effects"]["anticipatory_target_mask"]
    assert rep_ant.shape == (16, 6)
    assert bool(rep_ant[:, 2].any().item())
    assert not bool((ls_rep.contract.target_mask & rep_ant).any().item())

    # Codex M17 / Seat 1 M1: SCM -> KernelCoupling AND KernelCoupling -> SCM both rejected
    for order in ("scm_first", "kc_first"):
        ops = [
            SpectralGPNode(seq_len=64, history_len=32, channels=2),
            LinkedDriversNode(
                seq_len=64,
                history_len=32,
                roles=("genuine_driver", "independent_decoy"),
                known_future_override=(True, False),
            ),
            CovariateEffectsNode(history_len=32, max_lag=8, enable_lead=True, lead_prob=1.0),
        ]
        if order == "scm_first":
            ops += [
                CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=8),
                CausalKernelCouplingNode(history_len=32, max_lag=8, scale_margin=4),
            ]
        else:
            ops += [
                CausalKernelCouplingNode(history_len=32, max_lag=8, scale_margin=4),
                CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=8),
            ]
        ops.append(PostCouplingRolePlanner(seq_len=64, history_len=32))
        with pytest.raises(ValueError, match="kernel_coupling"):
            ProcessGraph(name=f"m17_{order}", outputs={"latent", "channel_contract"}, graph=ops)(
                batch_size=8, device=torch.device("cpu"), rng=torch.Generator().manual_seed(803)
            )

    # Claude Medium 2 & Codex L15: no-op Scope after SCM retains known_future; lead_prob=0 passes
    class _Noop(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            return state

    st_noop = Seq(
        [
            SpectralGPNode(seq_len=64, history_len=32, channels=5),
            CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=8, edge_prob=0.2),
            Scope(prefix="noop", op=_Noop()),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0, sample_origin=False),
        ]
    )(_empty_state(32), rng=torch.Generator().manual_seed(804))
    assert bool(st_noop.data["channel_contract"].known_future_mask.any().item())

    st_lp0 = Seq(
        [
            SpectralGPNode(seq_len=64, history_len=32, channels=2),
            LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy")),
            CovariateEffectsNode(history_len=32, max_lag=8, enable_lead=True, lead_prob=0.0),
            Scope(prefix="s", op=_Noop()),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=0.0),
        ]
    )(_empty_state(8), rng=torch.Generator().manual_seed(805))
    assert st_lp0.data["latent"].shape == (8, 4, 96)

    # Codex M18 & Claude Low 1: SCM quadratic & variance fits ignore parent future_cutoff < history_len
    x_p1 = torch.ones((64, 2, 64), dtype=torch.float32)
    x_p2 = x_p1.clone()
    x_p2[:, :, 16:32] = 100.0
    c_p = ChannelContract._construct_unchecked(
        channel_mask=torch.ones((64, 2), dtype=torch.bool),
        target_mask=torch.tensor([[True, False]]).expand(64, 2).clone(),
        known_future_mask=torch.zeros((64, 2), dtype=torch.bool),
        is_binary=torch.zeros((64, 2), dtype=torch.bool),
        obs_mask=torch.ones((64, 2, 64), dtype=torch.bool),
        origin=torch.full((64,), 48, dtype=torch.int64),
        future_cutoff=torch.full((64, 2), 16, dtype=torch.int64),
        is_categorical=torch.zeros((64, 2), dtype=torch.bool),
    )
    scm_c = CausalLaggedSCMNode(
        history_len=32, num_hops=1, max_lag=1, self_weight=0.0, per_edge_activations=True, edge_prob=1.0
    )
    s_p1 = scm_c(
        ProcessState(batch_size=64, device=torch.device("cpu"), data={"latent": x_p1, "channel_contract": c_p}, y={}, meta={}),
        rng=torch.Generator().manual_seed(806),
    )
    s_p2 = scm_c(
        ProcessState(batch_size=64, device=torch.device("cpu"), data={"latent": x_p2, "channel_contract": c_p}, y={}, meta={}),
        rng=torch.Generator().manual_seed(806),
    )
    assert torch.equal(s_p1.data["latent"][:, :, :16], s_p2.data["latent"][:, :, :16])

    # Codex M19: CovariateEffectsNode factual stats ignore unavailable target cutoff < history_len
    t_a = torch.randn((16, 2, 96), generator=torch.Generator().manual_seed(807))
    t_b = t_a.clone()
    t_b[:, :, 16:32] = t_b[:, :, 16:32] + 50.0
    tc_m19 = ChannelContract._construct_unchecked(
        channel_mask=torch.ones((16, 2), dtype=torch.bool),
        target_mask=torch.ones((16, 2), dtype=torch.bool),
        known_future_mask=torch.zeros((16, 2), dtype=torch.bool),
        is_binary=torch.zeros((16, 2), dtype=torch.bool),
        obs_mask=torch.ones((16, 2, 96), dtype=torch.bool),
        origin=torch.full((16,), 64, dtype=torch.int64),
        future_cutoff=torch.full((16, 2), 16, dtype=torch.int64),
        is_categorical=torch.zeros((16, 2), dtype=torch.bool),
    )
    cov_x = torch.randn((16, 2, 96), generator=torch.Generator().manual_seed(808))
    cov_c = ChannelContract.default_univariate(batch_size=16, channels=2, seq_len=96, device=torch.device("cpu")).replace(
        origin=torch.full((16,), 64, dtype=torch.int64),
        future_cutoff=torch.full((16, 2), 64, dtype=torch.int64),
    )
    eff_m19 = CovariateEffectsNode(history_len=32, max_lag=8, enable_lead=False)
    e_a = eff_m19(
        ProcessState(batch_size=16, device=torch.device("cpu"), data={"latent": t_a, "channel_contract": tc_m19, "covariates": cov_x.clone(), "covariate_contract": cov_c}, y={}, meta={}),
        rng=torch.Generator().manual_seed(809),
    )
    e_b = eff_m19(
        ProcessState(batch_size=16, device=torch.device("cpu"), data={"latent": t_b, "channel_contract": tc_m19, "covariates": cov_x.clone(), "covariate_contract": cov_c}, y={}, meta={}),
        rng=torch.Generator().manual_seed(809),
    )
    assert torch.equal(e_a.data["latent"][:, :2, :16], e_b.data["latent"][:, :2, :16])

    # Codex M20: RootDirichletMixupNode masks overflowed weighted sums (3e38 fp32)
    class _HugeRoot(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            state.data["latent"] = torch.full((state.batch_size, 2, 16), 3e38, dtype=torch.float32)
            state.data["channel_contract"] = ChannelContract.default_univariate(
                batch_size=state.batch_size, channels=2, seq_len=16, device=state.device
            )
            return state

    st_hm = RootDirichletMixupNode(base_root=_HugeRoot(), max_components=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(810)
    )
    assert torch.isfinite(st_hm.data["latent"][st_hm.data["channel_contract"].obs_mask]).all()

    # Codex M21: CausalKernelCouplingNode preserves float32 outputs for int64 inputs
    for kc_m in ("arbitrary_lag", "adstock", "shared_event_impulse"):
        c_i = ChannelContract.default_univariate(batch_size=4, channels=3, seq_len=64, device=torch.device("cpu"))
        st_i = CausalKernelCouplingNode(history_len=32, modes=(kc_m,), max_lag=8, scale_margin=4)(
            ProcessState(batch_size=4, device=torch.device("cpu"), data={"latent": torch.ones((4, 3, 64), dtype=torch.int64), "channel_contract": c_i}, y={}, meta={}),
            rng=torch.Generator().manual_seed(811),
        )
        assert st_i.data["latent"].dtype == torch.float32

    # Codex M22: fp64 -1e100 & unit_scale_log10_range=(40, 40) on 0.0
    obs_n100 = _make_dense_obs(batch_size=2, channels=2, seq_len=32, origin=16)
    obs_n100 = obs_n100.with_updates(x=torch.full((2, 2, 32), -1e100, dtype=torch.float64))
    out_cnt = ObservationLinkView(count_obs_prob=1.0, max_rate=8.0)(
        obs_n100, rng=torch.Generator().manual_seed(812)
    )
    assert bool((out_cnt.x == 0.0).all().item())
    out_cen = PrefixCensorAmpModView(censor_prob=1.0, floor_mode="fixed", fixed_floor=1.0)(
        obs_n100, rng=torch.Generator().manual_seed(813)
    )
    assert bool((out_cen.x == 1.0).all().item())
    obs_z = _make_dense_obs(batch_size=2, channels=2, seq_len=32, origin=16)
    out_z = ObservationLinkView(unit_scale_prob=1.0, unit_scale_log10_range=(40.0, 40.0))(
        obs_z.with_updates(x=torch.zeros((2, 2, 32), dtype=torch.float32)),
        rng=torch.Generator().manual_seed(814),
    )
    assert torch.isfinite(out_z.x[out_z.contract.obs_mask]).all()

    # Codex L13: LeadingHistoryPadView(require_observed=True) ignores NaNs when counting min_history_len
    obs_l13 = _make_dense_obs(batch_size=4, channels=2, seq_len=32, origin=16)
    x_l13 = torch.ones((4, 2, 32), dtype=torch.float32)
    x_l13[:, :, 8:16] = float("nan")
    out_l13 = LeadingHistoryPadView(pad_prob=1.0, min_history_len=8, require_observed=True)(
        obs_l13.with_updates(x=x_l13), rng=torch.Generator().manual_seed(815)
    )
    assert bool((out_l13.contract.obs_mask[:, :, :8]).all().item())

    # Codex L14: secondary pairwise_gate partner marked in anticipatory_target_mask
    g_l14 = ProcessGraph(
        name="l14_pg2",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=1),
            LinkedDriversNode(
                seq_len=64,
                history_len=32,
                roles=("genuine_driver", "genuine_driver"),
                known_future_override=(True, False),
            ),
            CovariateEffectsNode(
                history_len=32,
                max_lag=8,
                modes=("additive_shift", "pairwise_gate"),
                edge_prob=1.0,
                multi_effect_prob=1.0,
                enable_lead=True,
                lead_prob=1.0,
            ),
        ],
    )
    ls_l14 = g_l14(batch_size=32, device=torch.device("cpu"), rng=torch.Generator().manual_seed(816))
    em14 = ls_l14.meta["covariate_effects"]
    assert bool(em14["anticipatory_target_mask"][:, 2].all().item())


# ---------------------------------------------------------------------------
# Round-6 / Round-7 Review Regression Tests (Seats 1, 2, 3)
# ---------------------------------------------------------------------------


def test_r6_round7_cov_scm_alignment_latent_stack_int_dtype_masked_std_and_views() -> None:
    from aiono.core.types import ChannelContract, LatentState, ModelInput
    from aiono.processes.coupling import CausalLaggedSCMNode
    from aiono.processes.covariates import (
        CovariateEffectsNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
        _compute_prefix_driver_stats,
    )
    from aiono.processes.graph import ProcessGraph, ProcessNode, Scope, Seq
    from aiono.processes.roots_v2 import PerChannelRootMixtureNode
    from aiono.views import (
        CovariateDropoutView,
        DenseLatentView,
        ObservationLinkView,
        PrefixCensorAmpModView,
    )

    # Codex H14 / Seat 1 H1 / Claude High 1: pre-effects SCM on covariates maps ancestors correctly
    # for 1, 2, and 4 base targets, AND shared latent roots (Claude Medium 1).
    for n_tgt, num_lat in ((1, 0), (2, 0), (4, 0), (2, 1)):
        base_t = SpectralGPNode(seq_len=64, history_len=32, channels=n_tgt)(
            _empty_state(32), rng=torch.Generator().manual_seed(900 + n_tgt + num_lat)
        )
        base_d = LinkedDriversNode(
            seq_len=64,
            history_len=32,
            roles=("independent_decoy", "independent_decoy", "genuine_driver"),
            known_future_override=(True, True, True),
            origin_frac_range=(0.5, 0.5),
        )(base_t, rng=torch.Generator().manual_seed(910 + n_tgt + num_lat))
        cov_scm = CausalLaggedSCMNode(
            history_len=32,
            num_hops=1,
            max_lag=2,
            edge_prob=1.0,
            num_latent_roots=num_lat,
            in_key="covariates",
            out_key="covariates",
            contract_key="covariate_contract",
        )
        eff = CovariateEffectsNode(
            history_len=32, max_lag=8, edge_prob=1.0, enable_lead=True, lead_prob=1.0, max_lead=4
        )
        pl = PostCouplingRolePlanner(
            seq_len=64, history_len=32, target_prob=0.5, known_future_prob=0.0, sample_origin=False
        )

        def _clone(s: ProcessState) -> ProcessState:
            return ProcessState(
                batch_size=s.batch_size,
                device=s.device,
                data={k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in s.data.items()},
                y={k: v.clone() for k, v in s.y.items()},
                meta=dict(s.meta),
            )

        def _run_cov_scm(s_in: ProcessState):
            st = cov_scm(_clone(s_in), rng=torch.Generator().manual_seed(920))
            st = eff(st, rng=torch.Generator().manual_seed(921))
            st = pl(st, rng=torch.Generator().manual_seed(922))
            ls = LatentState(
                centers=torch.zeros(32, 1),
                latent=st.data["latent"],
                events=None,
                y=st.y,
                meta=st.meta,
                contract=st.data["channel_contract"],
            )
            return st, ModelInput.from_observation(
                DenseLatentView()(ls), mask_unavailable=True, unavailable_fill="zero"
            )

        st0, mi0 = _run_cov_scm(base_d)
        assert st0.meta["causal_dag"]["out_key"] == "covariates"
        ant = st0.meta["covariate_effects"]["anticipatory_target_mask"]
        assert bool(ant[:, n_tgt + 2].all().item())
        assert not bool((st0.data["channel_contract"].target_mask & ant).any().item())
        # Perturb post-origin values ONLY on selected covariate targets
        pert = _clone(base_d)
        cov_tmask = st0.data["channel_contract"].target_mask[:, n_tgt:]
        pert.data["covariates"][:, :, 64:] = torch.where(
            cov_tmask[:, :, None],
            pert.data["covariates"][:, :, 64:] + 20.0,
            pert.data["covariates"][:, :, 64:],
        )
        _, mip = _run_cov_scm(pert)
        assert torch.equal(mi0.x[:, :, :64], mip.x[:, :, :64])

    # Codex H14 wrapped case: Scope around covariate SCM fails closed under active anticipation
    class _CovScmWrap(ProcessNode):
        def __init__(self) -> None:
            super().__init__()
            self.seq = Seq(
                [
                    LinkedDriversNode(
                        seq_len=64,
                        history_len=32,
                        roles=("independent_decoy", "genuine_driver"),
                        known_future_override=(True, True),
                    ),
                    CausalLaggedSCMNode(
                        history_len=32,
                        num_hops=1,
                        max_lag=2,
                        edge_prob=1.0,
                        in_key="covariates",
                        out_key="covariates",
                        contract_key="covariate_contract",
                    ),
                ]
            )

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            orig_cc = state.data.get("channel_contract")
            out = self.seq(state, rng=rng)
            if orig_cc is not None:
                out.data["channel_contract"] = orig_cc
            return out

    with pytest.raises(ValueError, match="anticipatory"):
        st_wc = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
            _empty_state(8), rng=torch.Generator().manual_seed(930)
        )
        st_wc = Scope(prefix="sc", op=_CovScmWrap())(st_wc, rng=torch.Generator().manual_seed(931))
        sc_ori = st_wc.data["sc.covariate_contract"].origin
        st_wc.data["channel_contract"] = st_wc.data["channel_contract"].replace(
            origin=sc_ori,
            future_cutoff=torch.minimum(st_wc.data["channel_contract"].future_cutoff, sc_ori[:, None]),
        )
        st_wc = CovariateEffectsNode(
            history_len=32,
            max_lag=8,
            enable_lead=True,
            lead_prob=1.0,
            covariate_key="sc.covariates",
            covariate_contract_key="sc.covariate_contract",
            link_state_key="sc._covariate_link_state",
        )(st_wc, rng=torch.Generator().manual_seed(932))
        PostCouplingRolePlanner(seq_len=64, history_len=32)(
            st_wc, rng=torch.Generator().manual_seed(933)
        )

    # Claude Medium 2: safe stacked SCMs after effects or on targets before effects succeed
    g_stk_ok = ProcessGraph(
        name="safe_scm_stack",
        outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=2),
            CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=4),
            LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy")),
            CovariateEffectsNode(history_len=32, max_lag=8, enable_lead=True, lead_prob=0.5),
            CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=4),
            PostCouplingRolePlanner(seq_len=64, history_len=32),
        ],
    )
    ls_stk_ok = g_stk_ok(batch_size=16, device=torch.device("cpu"), rng=torch.Generator().manual_seed(934))
    assert ls_stk_ok.latent.shape == (16, 4, 96)

    # Codex M23: CausalLaggedSCMNode preserves fp32 for int64 inputs
    c_i64 = ChannelContract.default_univariate(batch_size=4, channels=3, seq_len=64, device=torch.device("cpu"))
    st_scm_i = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=4)(
        ProcessState(
            batch_size=4,
            device=torch.device("cpu"),
            data={"latent": torch.ones((4, 3, 64), dtype=torch.int64), "channel_contract": c_i64},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(935),
    )
    assert st_scm_i.data["latent"].dtype == torch.float32

    # Codex M24 & L18: PerChannelRootMixtureNode promotes fp32->fp64 and rejects wrong batch size
    class _Fam32(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            state.data["latent"] = torch.ones((state.batch_size, 1, 16), dtype=torch.float32)
            state.data["channel_contract"] = ChannelContract.default_univariate(
                batch_size=state.batch_size, channels=1, seq_len=16, device=state.device
            )
            return state

    class _Fam64Huge(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            state.data["latent"] = torch.full((state.batch_size, 1, 16), 1e100, dtype=torch.float64)
            state.data["channel_contract"] = ChannelContract.default_univariate(
                batch_size=state.batch_size, channels=1, seq_len=16, device=state.device
            )
            return state

    class _FamBadB(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            state.data["latent"] = torch.ones((1, 1, 16), dtype=torch.float32)
            return state

    st_pcr = PerChannelRootMixtureNode(
        families={"f32": _Fam32, "f64": _Fam64Huge}, channels=4, schedule_mode="deterministic_quota"
    )(_empty_state(8), rng=torch.Generator().manual_seed(936))
    assert st_pcr.data["latent"].dtype == torch.float64
    assert torch.isfinite(st_pcr.data["latent"]).all()
    with pytest.raises(ValueError, match="expected"):
        PerChannelRootMixtureNode(families={"bad": _FamBadB}, channels=4)(
            _empty_state(8), rng=torch.Generator().manual_seed(937)
        )

    # Codex M25: masked std does not overflow for fp16 ±100 or fp32 ±1e20
    for dt, amp in ((torch.float16, 100.0), (torch.float32, 1e20)):
        signs = torch.where(torch.arange(32) % 2 == 0, 1.0, -1.0).to(dt)
        drv = (signs * amp)[None, None, :].expand(2, 1, 32).clone()
        av = torch.ones((2, 1, 32), dtype=torch.bool)
        av[:, :, :2] = False
        _, s_out = _compute_prefix_driver_stats(
            drv,
            is_binary=torch.zeros((2, 1), dtype=torch.bool),
            history_len=32,
            avail_mask=av,
        )
        assert torch.isfinite(s_out).all()
        assert abs(float(s_out[0, 0].item()) - amp) / amp < 0.05

    # Codex M26: unobserved NaN driver does not poison observed target outputs
    t_m26 = torch.ones((4, 1, 64), dtype=torch.float32)
    tc_m26 = ChannelContract.default_univariate(batch_size=4, channels=1, seq_len=64, device=torch.device("cpu")).replace(
        origin=torch.full((4,), 48, dtype=torch.int64), future_cutoff=torch.full((4, 1), 48, dtype=torch.int64)
    )
    d_m26 = torch.ones((4, 1, 64), dtype=torch.float32)
    d_m26[:, :, 40] = float("nan")
    dc_om = torch.ones((4, 1, 64), dtype=torch.bool)
    dc_om[:, :, 40] = False
    dc_m26 = tc_m26.replace(obs_mask=dc_om)
    st_m26 = CovariateEffectsNode(history_len=32, min_lag=1, max_lag=1, modes=("additive_shift",), edge_prob=1.0, enable_lead=False)(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={"latent": t_m26, "channel_contract": tc_m26, "covariates": d_m26, "covariate_contract": dc_m26}, y={}, meta={}),
        rng=torch.Generator().manual_seed(938),
    )
    assert torch.isfinite(st_m26.data["latent"][st_m26.data["channel_contract"].obs_mask]).all()

    # Codex M27: pre-existing observed NaN/Inf on active transformed channels become unobserved
    obs_nf = _make_dense_obs(batch_size=2, channels=2, seq_len=16, origin=8)
    x_nf = obs_nf.x.clone()
    x_nf[:, :, 2] = float("nan")
    x_nf[:, :, 3] = float("inf")
    obs_nf = obs_nf.with_updates(x=x_nf)
    for v_nf in (
        ObservationLinkView(count_obs_prob=1.0, max_rate=8.0),
        PrefixCensorAmpModView(censor_prob=1.0, floor_mode="fixed", fixed_floor=0.0),
    ):
        o_nf = v_nf(obs_nf, rng=torch.Generator().manual_seed(939))
        assert torch.isfinite(o_nf.x[o_nf.contract.obs_mask]).all()

    # Codex L17 / Claude Low 1: repeated CovariateEffectsNode rejects wrong prior mask width (!= num_targets)
    t_l17 = torch.randn((4, 3, 64))
    tc_l17 = ChannelContract.default_univariate(batch_size=4, channels=3, seq_len=64, device=torch.device("cpu")).replace(
        origin=torch.full((4,), 48, dtype=torch.int64), future_cutoff=torch.full((4, 3), 48, dtype=torch.int64)
    )
    cv_l17 = torch.randn((4, 2, 64))
    cc_l17 = ChannelContract.default_univariate(batch_size=4, channels=2, seq_len=64, device=torch.device("cpu")).replace(
        origin=torch.full((4,), 48, dtype=torch.int64), future_cutoff=torch.full((4, 2), 48, dtype=torch.int64)
    )
    with pytest.raises(ValueError, match="incoming target shape"):
        CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
            ProcessState(
                batch_size=4,
                device=torch.device("cpu"),
                data={"latent": t_l17, "channel_contract": tc_l17, "covariates": cv_l17, "covariate_contract": cc_l17},
                y={},
                meta={"covariate_effects": {"anticipatory_target_mask": torch.zeros((4, 4), dtype=torch.bool)}},
            ),
            rng=torch.Generator().manual_seed(940),
        )

    # Codex L19: CovariateDropoutView masks narrow channel_root_family labels
    obs_l19 = _make_dense_obs(batch_size=4, channels=6, seq_len=32, origin=16)
    obs_l19 = obs_l19.with_updates(y={**obs_l19.y, "channel_root_family": torch.arange(4)[None].expand(4, 4).clone()})
    out_l19 = CovariateDropoutView(p_drop_all=1.0)(obs_l19, rng=torch.Generator().manual_seed(941))
    dropped_lead = ~out_l19.contract.channel_mask[:, :4]
    assert bool(dropped_lead.any().item())
    assert bool((out_l19.y["channel_root_family"][dropped_lead] == -1).all().item())


# ---------------------------------------------------------------------------
# Round-7 / Round-8 Review Regression Tests (Seats 1, 2, 3)
# ---------------------------------------------------------------------------


def test_r7_round8_mixed_dag_reused_cov_driver_fill_overflow_scm_std_and_conseq() -> None:
    from aiono.core.types import ChannelContract
    from aiono.processes.coupling import CausalKernelCouplingNode, CausalLaggedSCMNode
    from aiono.processes.covariates import (
        CovariateEffectsNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
        _compute_prefix_driver_stats,
    )
    from aiono.processes.graph import PackedMixtureNode, ProcessGraph, ProcessNode, Scope, Seq
    from aiono.processes.roots_v2 import PerChannelRootMixtureNode
    from aiono.views import ObservationLinkView, PrefixCensorAmpModView

    # Codex H14 / Claude High 1 / Seat 1 Low: mixed covariate+target SCM stacks & wrapped combos reject
    for order in ("cov_then_tgt", "tgt_then_scope_cov", "scope_cov_then_tgt", "tgt_then_pm_cov"):
        class _WrapCovScm(ProcessNode):
            def __init__(self) -> None:
                super().__init__()
                self.seq = Seq(
                    [
                        LinkedDriversNode(
                            seq_len=64,
                            history_len=32,
                            roles=("independent_decoy", "genuine_driver"),
                            known_future_override=(True, True),
                        ),
                        CausalLaggedSCMNode(
                            history_len=32,
                            num_hops=1,
                            max_lag=2,
                            edge_prob=1.0,
                            in_key="covariates",
                            out_key="covariates",
                            contract_key="covariate_contract",
                        ),
                    ]
                )

            def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
                orig_cc = state.data.get("channel_contract")
                out = self.seq(state, rng=rng)
                if orig_cc is not None:
                    out.data["channel_contract"] = orig_cc
                return out

        def _sync_ori(st_in: ProcessState, ck: str) -> ProcessState:
            sc_o = st_in.data[ck].origin
            st_in.data["channel_contract"] = st_in.data["channel_contract"].replace(
                origin=sc_o,
                future_cutoff=torch.minimum(st_in.data["channel_contract"].future_cutoff, sc_o[:, None]),
            )
            return st_in

        with pytest.raises(ValueError, match="anticipatory"):
            st = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
                _empty_state(8), rng=torch.Generator().manual_seed(1001)
            )
            if order == "cov_then_tgt":
                st = LinkedDriversNode(
                    seq_len=64,
                    history_len=32,
                    roles=("independent_decoy", "genuine_driver"),
                    known_future_override=(True, True),
                )(st, rng=torch.Generator().manual_seed(1002))
                st = CausalLaggedSCMNode(
                    history_len=32, num_hops=1, max_lag=2, edge_prob=1.0,
                    in_key="covariates", out_key="covariates", contract_key="covariate_contract",
                )(st, rng=torch.Generator().manual_seed(1003))
                st = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0)(
                    st, rng=torch.Generator().manual_seed(1004)
                )
                ck, lk = "covariates", "_covariate_link_state"
                cck = "covariate_contract"
            elif order == "tgt_then_scope_cov":
                st = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0)(
                    st, rng=torch.Generator().manual_seed(1002)
                )
                st = Scope(prefix="sc", op=_WrapCovScm())(st, rng=torch.Generator().manual_seed(1003))
                st = _sync_ori(st, "sc.covariate_contract")
                ck, cck, lk = "sc.covariates", "sc.covariate_contract", "sc._covariate_link_state"
            elif order == "scope_cov_then_tgt":
                st = Scope(prefix="sc", op=_WrapCovScm())(st, rng=torch.Generator().manual_seed(1002))
                st = _sync_ori(st, "sc.covariate_contract")
                st = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0)(
                    st, rng=torch.Generator().manual_seed(1003)
                )
                ck, cck, lk = "sc.covariates", "sc.covariate_contract", "sc._covariate_link_state"
            else:
                st = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0)(
                    st, rng=torch.Generator().manual_seed(1002)
                )
                st = PackedMixtureNode(
                    families={"c": _WrapCovScm()},
                    output_keys={"covariates", "covariate_contract"},
                    family_key="cfam",
                )(st, rng=torch.Generator().manual_seed(1003))
                st = _sync_ori(st, "covariate_contract")
                ck, cck, lk = "covariates", "covariate_contract", None

            st = CovariateEffectsNode(
                history_len=32, max_lag=8, enable_lead=True, lead_prob=1.0,
                covariate_key=ck, covariate_contract_key=cck, link_state_key=lk,
            )(st, rng=torch.Generator().manual_seed(1005))
            PostCouplingRolePlanner(seq_len=64, history_len=32)(
                st, rng=torch.Generator().manual_seed(1006)
            )

    # Codex H15 / Claude Medium 2: repeated CovariateEffectsNode reusing same covariates fails closed
    for lp1, lp2, with_scm in ((0.35, 0.35, False), (0.0, 1.0, False), (0.35, 0.35, True)):
        ops = [
            SpectralGPNode(seq_len=64, history_len=32, channels=2),
            LinkedDriversNode(
                seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy"),
                known_future_override=(True, False),
            ),
            CovariateEffectsNode(history_len=32, max_lag=8, enable_lead=lp1 > 0.0, lead_prob=lp1),
        ]
        if with_scm:
            ops.append(CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=4))
        ops.append(
            CovariateEffectsNode(history_len=32, max_lag=8, enable_lead=lp2 > 0.0, lead_prob=lp2)
        )
        ops.append(PostCouplingRolePlanner(seq_len=64, history_len=32))
        with pytest.raises(ValueError, match="anticipatory"):
            ProcessGraph(name="h15_reuse", outputs={"latent", "channel_contract"}, graph=ops)(
                batch_size=16, device=torch.device("cpu"), rng=torch.Generator().manual_seed(1007)
            )

    # Claude Medium 1: finite unobserved driver (mean 100) preserves exact target output (no zero-fill shift)
    t_cm = torch.zeros((4, 1, 64), dtype=torch.float32)
    tc_cm = ChannelContract.default_univariate(batch_size=4, channels=1, seq_len=64, device=torch.device("cpu")).replace(
        origin=torch.full((4,), 48, dtype=torch.int64), future_cutoff=torch.full((4, 1), 48, dtype=torch.int64)
    )
    d_cm = torch.full((4, 1, 64), 100.0, dtype=torch.float32)
    dc_obs = torch.ones((4, 1, 64), dtype=torch.bool)
    dc_obs[:, :, 40] = False
    eff_cm = CovariateEffectsNode(history_len=32, min_lag=1, max_lag=1, modes=("additive_shift",), edge_prob=1.0, enable_lead=False)
    o_full = eff_cm(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={"latent": t_cm.clone(), "channel_contract": tc_cm, "covariates": d_cm.clone(), "covariate_contract": tc_cm}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1008),
    )
    o_miss = eff_cm(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={"latent": t_cm.clone(), "channel_contract": tc_cm, "covariates": d_cm.clone(), "covariate_contract": tc_cm.replace(obs_mask=dc_obs)}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1008),
    )
    assert torch.equal(o_full.data["latent"][:, :1, :], o_miss.data["latent"][:, :1, :])

    # Codex M27: generated overflows in ObservationLinkView & PrefixCensorAmpModView become unobserved
    obs_ov = _make_dense_obs(batch_size=4, channels=2, seq_len=32, origin=16)
    obs_ov = obs_ov.with_updates(x=torch.full((4, 2, 32), 3.4e38, dtype=torch.float32))
    o_us = ObservationLinkView(unit_scale_prob=1.0, unit_scale_log10_range=(1.0, 1.0))(
        obs_ov, rng=torch.Generator().manual_seed(1009)
    )
    assert not bool(o_us.contract.obs_mask.any().item())
    o_am = PrefixCensorAmpModView(amp_mod_prob=1.0, amp_mod_depth_range=(0.5, 0.5))(
        obs_ov, rng=torch.Generator().manual_seed(1010)
    )
    assert bool((~o_am.contract.obs_mask).any().item())

    # Codex M28: SCM prefix std handles alternating fp32 ±1e20 with 0 newly unobserved entries
    signs_m28 = torch.where(torch.arange(96) % 2 == 0, 1.0, -1.0).to(torch.float32)
    x_m28 = (signs_m28 * 1e20)[None, None, :].expand(8, 6, 96).clone()
    c_m28 = ChannelContract.default_univariate(batch_size=8, channels=6, seq_len=96, device=torch.device("cpu"))
    st_m28 = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=4, mechanisms=("linear",))(
        ProcessState(batch_size=8, device=torch.device("cpu"), data={"latent": x_m28, "channel_contract": c_m28}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1011),
    )
    assert bool(st_m28.data["channel_contract"].obs_mask.all().item())

    # Codex M29 / Claude Low 1: unobserved NaN target does not produce observed NaN consequence
    st_m29 = SpectralGPNode(seq_len=64, history_len=32, channels=1)(
        _empty_state(8), rng=torch.Generator().manual_seed(1012)
    )
    st_m29 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "consequence"), consequence_lag_range=(1, 1)
    )(st_m29, rng=torch.Generator().manual_seed(1013))
    st_m29.data["latent"][:, 0, 40] = float("nan")
    om29 = st_m29.data["channel_contract"].obs_mask.clone()
    om29[:, 0, 40] = False
    st_m29.data["channel_contract"] = st_m29.data["channel_contract"].replace(obs_mask=om29)
    st_m29 = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
        st_m29, rng=torch.Generator().manual_seed(1014)
    )
    assert torch.isfinite(st_m29.data["latent"][st_m29.data["channel_contract"].obs_mask]).all()

    # Codex L21: PerChannelRootMixtureNode promotes int64+fp64 without losing precision regardless of order
    class _FamI64(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            state.data["latent"] = torch.full((state.batch_size, 1, 8), 16_777_217, dtype=torch.int64)
            return state

    class _FamF64(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            state.data["latent"] = torch.ones((state.batch_size, 1, 8), dtype=torch.float64)
            return state

    for fams in ({"i": _FamI64, "f": _FamF64}, {"f": _FamF64, "i": _FamI64}):
        st_o = PerChannelRootMixtureNode(families=fams, channels=2, schedule_mode="deterministic_quota")(
            _empty_state(4), rng=torch.Generator().manual_seed(1015)
        )
        assert st_o.data["latent"].dtype == torch.float64
        i_id = list(fams.keys()).index("i")
        i_mask = st_o.meta["per_channel_root_mixture"]["channel_root_family"] == i_id
        assert bool((st_o.data["latent"][i_mask] == 16_777_217.0).all().item())

    # Codex L22 / Claude Low 2: single-channel int64 promotes to fp32
    c_1ch = ChannelContract.default_univariate(batch_size=2, channels=1, seq_len=32, device=torch.device("cpu"))
    for node_1 in (
        CausalKernelCouplingNode(history_len=16, max_lag=4, scale_margin=2),
        CausalLaggedSCMNode(history_len=16, num_hops=1, max_lag=4),
    ):
        o_1 = node_1(
            ProcessState(batch_size=2, device=torch.device("cpu"), data={"latent": torch.ones((2, 1, 32), dtype=torch.int64), "channel_contract": c_1ch}, y={}, meta={}),
            rng=torch.Generator().manual_seed(1016),
        )
        assert o_1.data["latent"].dtype == torch.float32

    # Codex L23: alternating fp64 ±1e200 masked std stays finite and accurate
    s64 = torch.where(torch.arange(32) % 2 == 0, 1.0, -1.0).to(torch.float64)
    d64 = (s64 * 1e200)[None, None, :].expand(2, 1, 32).clone()
    av64 = torch.ones((2, 1, 32), dtype=torch.bool)
    av64[:, :, :2] = False
    _, std64 = _compute_prefix_driver_stats(
        d64, is_binary=torch.zeros((2, 1), dtype=torch.bool), history_len=32, avail_mask=av64
    )
    assert torch.isfinite(std64).all()
    assert abs(float(std64[0, 0].item()) - 1e200) / 1e200 < 1e-6


# ---------------------------------------------------------------------------
# Round-8 / Round-9 Review Regression Tests (Seats 1, 2, 3)
# ---------------------------------------------------------------------------


def test_r8_round9_two_tgt_wrapped_cov_per_key_gen_cross_key_pairwise_and_promotion() -> None:
    from aiono.core.types import ChannelContract
    from aiono.processes.coupling import CausalLaggedSCMNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
        _compute_prefix_driver_stats,
    )
    from aiono.processes.graph import PackedMixtureNode, ProcessGraph, ProcessNode, Scope, Seq
    from aiono.processes.roots_v2 import PerChannelRootMixtureNode

    # Codex H14 / Claude High 1 / Claude Low 2: two target SCMs followed by wrapped covariate SCM
    # (drivers kept OUTSIDE wrapper so detection cannot rely on covariate_roles!)
    class _CovOnlyScm(ProcessNode):
        def __init__(self) -> None:
            super().__init__()
            self.scm = CausalLaggedSCMNode(
                history_len=32,
                num_hops=1,
                max_lag=2,
                edge_prob=1.0,
                in_key="covariates",
                out_key="covariates",
                contract_key="covariate_contract",
            )

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            orig_cov = state.data["covariates"]
            orig_cc = state.data["covariate_contract"]
            st = ProcessState(
                batch_size=state.batch_size,
                device=state.device,
                data={"covariates": orig_cov, "covariate_contract": orig_cc},
                y=dict(state.y),
                meta=dict(state.meta),
            )
            out = self.scm(st, rng=rng)
            out.data["cov_out"] = out.data.pop("covariates")
            out.data["cov_c_out"] = out.data.pop("covariate_contract")
            for k, v in state.data.items():
                if k not in out.data:
                    out.data[k] = v
            return out

    class _CovOnlyScmPM(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            scm = CausalLaggedSCMNode(
                history_len=32,
                num_hops=1,
                max_lag=2,
                edge_prob=1.0,
                in_key="covariates",
                out_key="covariates",
                contract_key="covariate_contract",
            )
            return scm(state, rng=rng)

    for wrap_kind in ("scope", "packed"):
        with pytest.raises(ValueError, match="anticipatory"):
            st = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
                _empty_state(8), rng=torch.Generator().manual_seed(1101)
            )
            st = LinkedDriversNode(
                seq_len=64,
                history_len=32,
                roles=("independent_decoy", "genuine_driver"),
                known_future_override=(True, True),
            )(st, rng=torch.Generator().manual_seed(1102))
            st = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0)(
                st, rng=torch.Generator().manual_seed(1103)
            )
            st = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0)(
                st, rng=torch.Generator().manual_seed(1104)
            )
            if wrap_kind == "scope":
                st = Scope(prefix="wc", op=_CovOnlyScm())(st, rng=torch.Generator().manual_seed(1105))
                ck, cck = "wc.cov_out", "wc.cov_c_out"
            else:
                st = PackedMixtureNode(
                    families={"c": _CovOnlyScmPM()},
                    output_keys={"covariates", "covariate_contract"},
                    family_key="cfam2",
                )(st, rng=torch.Generator().manual_seed(1105))
                ck, cck = "covariates", "covariate_contract"
            st = CovariateEffectsNode(
                history_len=32, max_lag=8, enable_lead=True, lead_prob=1.0,
                covariate_key=ck, covariate_contract_key=cck,
            )(st, rng=torch.Generator().manual_seed(1106))
            PostCouplingRolePlanner(seq_len=64, history_len=32)(
                st, rng=torch.Generator().manual_seed(1107)
            )

    # Codex H15 / Claude Medium 1: per-key generation tracking rejects interleaved reuse of A
    # while allowing safe disjoint A -> B -> effects(A) -> effects(B).
    for lp1, lp2 in ((0.35, 0.35), (0.0, 1.0), (1.0, 0.0)):
        with pytest.raises(ValueError, match="anticipatory"):
            g_h15b = ProcessGraph(
                name="h15_interleaved",
                outputs={"latent", "channel_contract"},
                graph=[
                    SpectralGPNode(seq_len=64, history_len=32, channels=2),
                    CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2, out_key="covariates", contract_out_key="covariate_contract"),
                    CovariateEffectsNode(history_len=32, max_lag=8, enable_lead=lp1 > 0.0, lead_prob=lp1),
                    CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2, out_key="other", contract_out_key="other_contract"),
                    CovariateEffectsNode(history_len=32, max_lag=8, enable_lead=lp2 > 0.0, lead_prob=lp2),
                    PostCouplingRolePlanner(seq_len=64, history_len=32),
                ],
            )
            g_h15b(batch_size=32, device=torch.device("cpu"), rng=torch.Generator().manual_seed(1110))

    st_disj = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1111)
    )
    st_disj = CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2, out_key="drv_a", contract_out_key="drv_a_c")(
        st_disj, rng=torch.Generator().manual_seed(1112)
    )
    st_disj = CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2, out_key="drv_b", contract_out_key="drv_b_c")(
        st_disj, rng=torch.Generator().manual_seed(1113)
    )
    st_disj = CovariateEffectsNode(history_len=32, max_lag=8, covariate_key="drv_a", covariate_contract_key="drv_a_c", enable_lead=True, lead_prob=0.5)(
        st_disj, rng=torch.Generator().manual_seed(1114)
    )
    st_disj = CovariateEffectsNode(history_len=32, max_lag=8, covariate_key="drv_b", covariate_contract_key="drv_b_c", enable_lead=True, lead_prob=0.5)(
        st_disj, rng=torch.Generator().manual_seed(1115)
    )
    st_disj = PostCouplingRolePlanner(seq_len=64, history_len=32)(
        st_disj, rng=torch.Generator().manual_seed(1116)
    )
    assert st_disj.data["latent"].shape == (16, 6, 96)

    # Codex H16: cross-key SCM(covariates -> response) rejected under active anticipation
    with pytest.raises(ValueError, match="anticipatory"):
        st16 = CovariateDriversNode(seq_len=64, history_len=32, num_covariates=3, out_key="covariates", contract_out_key="covariate_contract")(
            _empty_state(16), rng=torch.Generator().manual_seed(1120)
        )
        st16 = CausalLaggedSCMNode(
            history_len=32, num_hops=1, max_lag=4,
            in_key="covariates", out_key="response", contract_key="covariate_contract",
        )(st16, rng=torch.Generator().manual_seed(1121))
        st16 = CovariateEffectsNode(
            history_len=32, max_lag=8, target_key="response", target_contract_key=None,
            covariate_key="covariates", covariate_contract_key="covariate_contract",
            enable_lead=True, lead_prob=1.0,
        )(st16, rng=torch.Generator().manual_seed(1122))
        PostCouplingRolePlanner(seq_len=64, history_len=32)(
            st16, rng=torch.Generator().manual_seed(1123)
        )

    # Codex M30 / Claude Medium 2: pairwise_gate partner NaN/+Inf yield 0 non-finite targets
    # and mask out the invalid partner contribution (gate_b=0 -> target remains 0.0 at t=41).
    pg_outs: list[torch.Tensor] = []
    for bad_val in (float("nan"), float("inf")):
        t_pg = torch.zeros((8, 1, 64), dtype=torch.float32)
        tc_pg = ChannelContract.default_univariate(batch_size=8, channels=1, seq_len=64, device=torch.device("cpu")).replace(
            origin=torch.full((8,), 48, dtype=torch.int64), future_cutoff=torch.full((8, 1), 48, dtype=torch.int64)
        )
        d_pg = torch.full((8, 2, 64), 100.0, dtype=torch.float32)
        d_pg[:, 1, 40] = bad_val
        dc_om = torch.ones((8, 2, 64), dtype=torch.bool)
        dc_om[:, 1, 40] = False
        dc_pg = ChannelContract.default_univariate(batch_size=8, channels=2, seq_len=64, device=torch.device("cpu")).replace(
            origin=torch.full((8,), 48, dtype=torch.int64), future_cutoff=torch.full((8, 2), 48, dtype=torch.int64), obs_mask=dc_om
        )
        st_pg = CovariateEffectsNode(
            history_len=32, min_lag=1, max_lag=1, modes=("pairwise_gate",), edge_prob=1.0, enable_lead=False
        )(
            ProcessState(batch_size=8, device=torch.device("cpu"), data={"latent": t_pg, "channel_contract": tc_pg, "covariates": d_pg, "covariate_contract": dc_pg}, y={}, meta={}),
            rng=torch.Generator().manual_seed(1130),
        )
        assert torch.isfinite(st_pg.data["latent"][:, :1, :]).all()
        assert st_pg.data["channel_contract"].obs_mask[:, :1, :].all()
        assert bool((st_pg.data["latent"][:, 0, 41] == 0.0).all().item())
        pg_outs.append(st_pg.data["latent"][:, :1, :])
    assert torch.equal(pg_outs[0], pg_outs[1])

    # Codex M31 / Claude Low 1: int64 + fp16/bf16 promote to fp32 (no Inf or rounding loss)
    class _FamI100k(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            state.data["latent"] = torch.full((state.batch_size, 1, 8), 100_000, dtype=torch.int64)
            return state

    for low_dt in (torch.float16, torch.bfloat16):
        class _FamLow(ProcessNode):
            def __init__(self, dt: torch.dtype = low_dt) -> None:
                super().__init__()
                self.dt = dt

            def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
                state.data["latent"] = torch.ones((state.batch_size, 1, 8), dtype=self.dt)
                return state

        for fams in ({"i": _FamI100k, "f": _FamLow}, {"f": _FamLow, "i": _FamI100k}):
            st_m31 = PerChannelRootMixtureNode(
                families=fams, channels=2, schedule_mode="deterministic_quota"
            )(_empty_state(4), rng=torch.Generator().manual_seed(1131))
            assert st_m31.data["latent"].dtype == torch.float32
            assert torch.isfinite(st_m31.data["latent"]).all()
            i_id = list(fams.keys()).index("i")
            im = st_m31.meta["per_channel_root_mixture"]["channel_root_family"] == i_id
            assert bool((st_m31.data["latent"][im] == 100_000.0).all().item())

    # Codex M32: CovariateDriversNode clears stale _covariate_link_state; repeated LinkedDrivers raises ValueError
    st_m32 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(4), rng=torch.Generator().manual_seed(1132)
    )
    st_m32 = LinkedDriversNode(seq_len=64, history_len=32)(
        st_m32, rng=torch.Generator().manual_seed(1133)
    )
    st_m32 = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
        st_m32, rng=torch.Generator().manual_seed(1134)
    )
    st_m32 = CovariateDriversNode(seq_len=64, history_len=32, num_covariates=1)(
        st_m32, rng=torch.Generator().manual_seed(1135)
    )
    st_m32 = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
        st_m32, rng=torch.Generator().manual_seed(1136)
    )
    assert st_m32.data["_covariate_exact_mask"].shape == (4, st_m32.data["latent"].shape[1])
    with pytest.raises(ValueError, match="incompatible"):
        ProcessGraph(
            name="m32_err",
            outputs={"latent", "channel_contract"},
            graph=[
                SpectralGPNode(seq_len=64, history_len=32, channels=2),
                LinkedDriversNode(seq_len=64, history_len=32),
                CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False),
                CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False),
            ],
        )(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(1133))

    # Codex L24: fully observed fp64 ±1e200 and masked [5e307, 1e308]
    s64 = torch.where(torch.arange(32) % 2 == 0, 1.0, -1.0).to(torch.float64)
    _, std_full = _compute_prefix_driver_stats(
        (s64 * 1e200)[None, None, :].expand(2, 1, 32).clone(),
        is_binary=torch.zeros((2, 1), dtype=torch.bool),
        history_len=32,
        avail_mask=torch.ones((2, 1, 32), dtype=torch.bool),
    )
    assert torch.isfinite(std_full).all()
    assert abs(float(std_full[0, 0].item()) - 1e200) / 1e200 < 1e-6
    d_ext = torch.tensor([[[5e307, 1e308, 5e307, 1e308]]], dtype=torch.float64)
    _, std_ext = _compute_prefix_driver_stats(
        d_ext,
        is_binary=torch.zeros((1, 1), dtype=torch.bool),
        history_len=4,
        avail_mask=torch.tensor([[[True, True, True, False]]]),
    )
    assert torch.isfinite(std_ext).all()
    assert float(std_ext[0, 0].item()) > 1e307

    # Codex L25: quadratic SCM activation matches fp64 at alternating 1e37 / 2e37
    alt_p = torch.where(torch.arange(64) % 2 == 0, 1.0, 2.0) * 1e37
    x_q32 = alt_p[None, None, :].expand(8, 2, 64).clone().to(torch.float32)
    c_q = ChannelContract.default_univariate(batch_size=8, channels=2, seq_len=64, device=torch.device("cpu"))
    scm_q = CausalLaggedSCMNode(
        history_len=32, num_hops=1, max_lag=1, self_weight=0.0, per_edge_activations=True, edge_prob=1.0, mechanisms=("linear",)
    )
    o_q32 = scm_q(
        ProcessState(batch_size=8, device=torch.device("cpu"), data={"latent": x_q32, "channel_contract": c_q}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1134),
    ).data["latent"]
    o_q64 = scm_q(
        ProcessState(batch_size=8, device=torch.device("cpu"), data={"latent": x_q32.to(torch.float64), "channel_contract": c_q}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1134),
    ).data["latent"].to(torch.float32)
    torch.testing.assert_close(o_q32, o_q64, rtol=1e-3, atol=1e-3)


def test_r9_round10_cross_key_alias_single_ch_per_key_meta_and_extreme_num() -> None:
    from aiono.core.types import ChannelContract
    from aiono.processes.calendar import CalendarCovariateMergeNode, CalendarProfileNode
    from aiono.processes.coupling import (
        CausalKernelCouplingNode,
        CausalLaggedSCMNode,
        CointegrationCouplingNode,
        FunctionalCouplingNode,
        HistoryCropNode,
        IdentityCouplingNode,
        LinearFactorCouplingNode,
        RegimeCouplingNode,
    )
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
        _compute_prefix_driver_stats,
    )
    from aiono.processes.graph import PackedMixtureNode, ProcessNode, Scope

    # H17 / Claude A: 1-channel cross-key couplers fail closed under active anticipation
    # (direct, Scope, PackedMixtureNode) and pass safely at lead_prob=0.
    class _Wrap1ChScm(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            return CausalLaggedSCMNode(
                history_len=32, num_hops=1, max_lag=2,
                in_key="covariates", out_key="response", contract_key="covariate_contract",
            )(state, rng=rng)

    one_ch_couplers = (
        ("scm", lambda: CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, in_key="covariates", out_key="response", contract_key="covariate_contract")),
        ("linear", lambda: LinearFactorCouplingNode(in_key="covariates", out_key="response", contract_key="covariate_contract")),
        ("func", lambda: FunctionalCouplingNode(in_key="covariates", out_key="response", contract_key="covariate_contract")),
        ("kernel", lambda: CausalKernelCouplingNode(history_len=32, max_lag=4, in_key="covariates", out_key="response", contract_key="covariate_contract")),
        ("coint", lambda: CointegrationCouplingNode(history_len=32, in_key="covariates", out_key="response", contract_key="covariate_contract")),
        ("regime", lambda: RegimeCouplingNode(in_key="covariates", out_key="response", contract_key="covariate_contract")),
    )
    for cname, make_node in one_ch_couplers:
        with pytest.raises(ValueError, match="anticipatory"):
            st = CovariateDriversNode(
                seq_len=64, history_len=32, num_covariates=1, known_future_prob=1.0,
                out_key="covariates", contract_out_key="covariate_contract",
            )(_empty_state(8), rng=torch.Generator().manual_seed(1201))
            st = make_node()(st, rng=torch.Generator().manual_seed(1202))
            st = CovariateEffectsNode(
                history_len=32, max_lag=4, target_key="response", target_contract_key=None,
                covariate_key="covariates", covariate_contract_key="covariate_contract",
                enable_lead=True, lead_prob=1.0,
            )(st, rng=torch.Generator().manual_seed(1203))
            PostCouplingRolePlanner(seq_len=64, history_len=32)(st, rng=torch.Generator().manual_seed(1204))
        assert cname
    # Lead disabled passes cleanly.
    st_ok = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=1, known_future_prob=1.0,
    )(_empty_state(8), rng=torch.Generator().manual_seed(1201))
    st_ok = CausalLaggedSCMNode(
        history_len=32, num_hops=1, max_lag=2,
        in_key="covariates", out_key="response", contract_key="covariate_contract",
    )(st_ok, rng=torch.Generator().manual_seed(1202))
    st_ok = CovariateEffectsNode(
        history_len=32, max_lag=4, target_key="response", target_contract_key=None,
        covariate_key="covariates", covariate_contract_key="covariate_contract",
        enable_lead=False,
    )(st_ok, rng=torch.Generator().manual_seed(1203))
    PostCouplingRolePlanner(seq_len=64, history_len=32)(st_ok, rng=torch.Generator().manual_seed(1204))
    # Scope and PackedMixtureNode 1-channel cross-key SCM also fail closed.
    for wkind in ("scope", "packed"):
        with pytest.raises(ValueError, match="anticipatory"):
            st = CovariateDriversNode(
                seq_len=64, history_len=32, num_covariates=1, known_future_prob=1.0,
            )(_empty_state(8), rng=torch.Generator().manual_seed(1205))
            if wkind == "scope":
                st = Scope(prefix="s1", op=_Wrap1ChScm())(st, rng=torch.Generator().manual_seed(1206))
                tkey = "s1.response"
            else:
                st = PackedMixtureNode(
                    families={"c": _Wrap1ChScm()},
                    output_keys={"response", "covariate_contract"},
                    family_key="f1ch",
                )(st, rng=torch.Generator().manual_seed(1206))
                tkey = "response"
            st = CovariateEffectsNode(
                history_len=32, max_lag=4, target_key=tkey, target_contract_key=None,
                covariate_key="covariates", covariate_contract_key="covariate_contract",
                enable_lead=True, lead_prob=1.0,
            )(st, rng=torch.Generator().manual_seed(1207))
            PostCouplingRolePlanner(seq_len=64, history_len=32)(st, rng=torch.Generator().manual_seed(1208))

    # Seat 1 H1 / Codex H18 / Claude B, B', D: reverse cross-key SCM, effects(B,1)->effects(A,0), self-target
    for lp in (0.35, 1.0):
        with pytest.raises(ValueError, match="anticipatory"):
            st = SpectralGPNode(seq_len=64, history_len=32, channels=3)(
                _empty_state(8), rng=torch.Generator().manual_seed(1210)
            )
            st = CausalLaggedSCMNode(
                history_len=32, num_hops=1, max_lag=4,
                in_key="latent", out_key="covariates", contract_key=None,
            )(st, rng=torch.Generator().manual_seed(1211))
            st.data["cov_c"] = st.data["channel_contract"].replace(
                target_mask=torch.zeros((8, 3), dtype=torch.bool),
                known_future_mask=torch.ones((8, 3), dtype=torch.bool),
            )
            st = CovariateEffectsNode(
                history_len=32, max_lag=8, target_key="latent", covariate_key="covariates",
                covariate_contract_key="cov_c",
                enable_lead=True, lead_prob=lp,
            )(st, rng=torch.Generator().manual_seed(1212))
            PostCouplingRolePlanner(seq_len=64, history_len=32)(st, rng=torch.Generator().manual_seed(1213))
    with pytest.raises(ValueError, match="anticipatory"):
        st = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
            _empty_state(8), rng=torch.Generator().manual_seed(1214)
        )
        st = CovariateDriversNode(
            seq_len=64, history_len=32, num_covariates=2, out_key="drv_a", contract_out_key="drv_a_c"
        )(st, rng=torch.Generator().manual_seed(1215))
        st = CausalLaggedSCMNode(
            history_len=32, num_hops=1, max_lag=4,
            in_key="drv_a", out_key="drv_b", contract_key="drv_a_c",
        )(st, rng=torch.Generator().manual_seed(1216))
        st = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="drv_b", covariate_contract_key="drv_a_c",
            enable_lead=True, lead_prob=1.0,
        )(st, rng=torch.Generator().manual_seed(1217))
        st = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="drv_a", covariate_contract_key="drv_a_c",
            enable_lead=False,
        )(st, rng=torch.Generator().manual_seed(1218))
        PostCouplingRolePlanner(seq_len=64, history_len=32)(st, rng=torch.Generator().manual_seed(1219))
    with pytest.raises(ValueError, match="anticipatory"):
        st_d = CovariateDriversNode(
            seq_len=64, history_len=32, num_covariates=2, out_key="covariates", contract_out_key="covariate_contract"
        )(_empty_state(8), rng=torch.Generator().manual_seed(1220))
        st_d = CovariateEffectsNode(
            history_len=32, max_lag=4, target_key="covariates", target_contract_key="covariate_contract",
            covariate_key="covariates", covariate_contract_key="covariate_contract",
            enable_lead=True, lead_prob=1.0,
        )(st_d, rng=torch.Generator().manual_seed(1221))
        PostCouplingRolePlanner(seq_len=64, history_len=32)(st_d, rng=torch.Generator().manual_seed(1222))

    # H19 / Claude C: aliased driver reuse via IdentityCouplingNode (direct, Scope, Packed) & SCM
    class _WrapIdCopy(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            return IdentityCouplingNode(
                in_key="drv_a", out_key="drv_copy", contract_key="drv_a_c"
            )(state, rng=rng)

    for wkind in ("direct", "scope", "packed", "scm"):
        with pytest.raises(ValueError, match="anticipatory"):
            st = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
                _empty_state(8), rng=torch.Generator().manual_seed(1225)
            )
            st = CovariateDriversNode(
                seq_len=64, history_len=32, num_covariates=2, out_key="drv_a", contract_out_key="drv_a_c"
            )(st, rng=torch.Generator().manual_seed(1226))
            st = CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="drv_a", covariate_contract_key="drv_a_c",
                enable_lead=False,
            )(st, rng=torch.Generator().manual_seed(1227))
            if wkind == "direct":
                st = _WrapIdCopy()(st, rng=torch.Generator().manual_seed(1228))
                ck = "drv_copy"
            elif wkind == "scope":
                st = Scope(prefix="ic", op=_WrapIdCopy())(st, rng=torch.Generator().manual_seed(1228))
                ck = "ic.drv_copy"
            elif wkind == "packed":
                st = PackedMixtureNode(
                    families={"c": _WrapIdCopy()},
                    output_keys={"drv_copy", "drv_a_c"},
                    family_key="fic",
                )(st, rng=torch.Generator().manual_seed(1228))
                ck = "drv_copy"
            else:
                st = CausalLaggedSCMNode(
                    history_len=32, num_hops=1, max_lag=2,
                    in_key="drv_a", out_key="drv_copy", contract_key="drv_a_c",
                )(st, rng=torch.Generator().manual_seed(1228))
                ck = "drv_copy"
            st = CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key=ck, covariate_contract_key="drv_a_c",
                enable_lead=True, lead_prob=1.0,
            )(st, rng=torch.Generator().manual_seed(1229))
            PostCouplingRolePlanner(seq_len=64, history_len=32)(st, rng=torch.Generator().manual_seed(1230))

    # M32 / Claude Medium 1a & 1b: per-key link/driver/role metadata isolation + proxy shape check
    # 1) Same-width plain replacement on custom out_key clears stale genuine indices.
    st_sw = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(4), rng=torch.Generator().manual_seed(1231)
    )
    st_sw = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy"),
        out_key="custom_drv", contract_out_key="custom_drv_c",
    )(st_sw, rng=torch.Generator().manual_seed(1232))
    st_sw = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2,
        out_key="custom_drv", contract_out_key="custom_drv_c",
    )(st_sw, rng=torch.Generator().manual_seed(1233))
    st_sw = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="custom_drv", covariate_contract_key="custom_drv_c",
        enable_lead=False,
    )(st_sw, rng=torch.Generator().manual_seed(1234))
    assert st_sw.meta["covariate_effects"]["genuine_indices"] == [0, 1]
    # 2) Default linked -> plain 1ch replacement leaves 1-wide roles_meta.
    st_1r = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(4), rng=torch.Generator().manual_seed(1235)
    )
    st_1r = LinkedDriversNode(seq_len=64, history_len=32)(st_1r, rng=torch.Generator().manual_seed(1236))
    st_1r = CovariateDriversNode(seq_len=64, history_len=32, num_covariates=1)(st_1r, rng=torch.Generator().manual_seed(1237))
    st_1r = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(st_1r, rng=torch.Generator().manual_seed(1238))
    assert len(st_1r.meta["covariate_roles"]["role_names"]) == 1
    assert st_1r.meta["covariate_roles"]["num_covariates"] == 1
    # 3) Confounded proxy repeated effects raises ValueError (not RuntimeError).
    with pytest.raises(ValueError, match="incompatible"):
        st_px = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
            _empty_state(4), rng=torch.Generator().manual_seed(1239)
        )
        st_px = LinkedDriversNode(
            seq_len=64, history_len=32, roles=("genuine_driver", "confounded_proxy"),
        )(st_px, rng=torch.Generator().manual_seed(1240))
        st_px = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(st_px, rng=torch.Generator().manual_seed(1241))
        CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(st_px, rng=torch.Generator().manual_seed(1242))
    # 4) Plain gauss A -> unrelated calendar B -> effects(A) preserves A exact_mask and forecast noise.
    st_iso_ref = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1243)
    )
    st_iso_ref = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="drv_a", contract_out_key="drv_a_c",
    )(st_iso_ref, rng=torch.Generator().manual_seed(1244))
    st_iso_ref = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="drv_a", covariate_contract_key="drv_a_c",
        enable_lead=False,
    )(st_iso_ref, rng=torch.Generator().manual_seed(1245))
    st_iso = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1243)
    )
    st_iso = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="drv_a", contract_out_key="drv_a_c",
    )(st_iso, rng=torch.Generator().manual_seed(1244))
    st_iso = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=3, families=("calendar",), known_future_prob=1.0,
        out_key="drv_b", contract_out_key="drv_b_c",
    )(st_iso, rng=torch.Generator().manual_seed(1246))
    st_iso = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="drv_a", covariate_contract_key="drv_a_c",
        enable_lead=False,
    )(st_iso, rng=torch.Generator().manual_seed(1245))
    assert torch.equal(st_iso.data["latent"], st_iso_ref.data["latent"])
    assert torch.equal(st_iso.data["_covariate_exact_mask"], st_iso_ref.data["_covariate_exact_mask"])
    st_iso_pre_fc = st_iso.data["latent"].clone()
    st_fc = CovariateForecastNode()(st_iso, rng=torch.Generator().manual_seed(1247))
    assert not bool(st_fc.data["_covariate_exact_mask"][:, 2:].any().item())
    orig_fc = st_fc.data["channel_contract"].origin
    fut_mask = torch.arange(st_fc.data["latent"].shape[2])[None, None, :] >= orig_fc[:, None, None]
    assert bool(((st_fc.data["latent"][:, 2:, :] != st_iso_pre_fc[:, 2:, :]) | ~fut_mask).all().item())
    # 5) CalendarCovariateMergeNode remains compatible with per-key maps.
    st_cal = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(4), rng=torch.Generator().manual_seed(1248)
    )
    st_cal = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(st_cal, rng=torch.Generator().manual_seed(1250))
    st_cal = CalendarCovariateMergeNode()(st_cal, rng=torch.Generator().manual_seed(1251))
    st_cal = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(st_cal, rng=torch.Generator().manual_seed(1252))
    assert st_cal.data["_covariate_exact_mask"].shape[1] == st_cal.data["latent"].shape[1]
    # 6) Disjoint A -> B -> effects(A) -> effects(B) has zero post-origin leakage under perturbation.
    def _run_disjoint(perturb: float) -> tuple[torch.Tensor, torch.Tensor]:
        st_j = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
            _empty_state(16), rng=torch.Generator().manual_seed(1253)
        )
        st_j = CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2, out_key="da", contract_out_key="da_c")(
            st_j, rng=torch.Generator().manual_seed(1254)
        )
        st_j = CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2, out_key="db", contract_out_key="db_c")(
            st_j, rng=torch.Generator().manual_seed(1255)
        )
        st_j = CovariateEffectsNode(history_len=32, max_lag=8, covariate_key="da", covariate_contract_key="da_c", enable_lead=True, lead_prob=0.5)(
            st_j, rng=torch.Generator().manual_seed(1256)
        )
        st_j = CovariateEffectsNode(history_len=32, max_lag=8, covariate_key="db", covariate_contract_key="db_c", enable_lead=True, lead_prob=0.5)(
            st_j, rng=torch.Generator().manual_seed(1257)
        )
        if perturb != 0.0:
            c0 = st_j.data["channel_contract"]
            x_p = st_j.data["latent"].clone()
            post_m = torch.arange(x_p.shape[2])[None, None, :] >= c0.origin[:, None, None]
            x_p = x_p + perturb * (post_m & c0.target_mask[:, :, None]).to(x_p.dtype)
            st_j.data["latent"] = x_p
        st_j = PostCouplingRolePlanner(seq_len=64, history_len=32)(st_j, rng=torch.Generator().manual_seed(1258))
        st_j = HistoryCropNode(history_len=32)(st_j, rng=torch.Generator().manual_seed(1259))
        c_out = st_j.data["channel_contract"]
        vis_m = torch.arange(64)[None, None, :] < c_out.future_cutoff[:, :, None]
        return st_j.data["latent"] * (c_out.obs_mask & vis_m), c_out.target_mask

    v0, tm0 = _run_disjoint(0.0)
    v1, tm1 = _run_disjoint(20.0)
    assert torch.equal(tm0, tm1)
    assert torch.equal(v0, v1)

    # L26: alternating finite fp64 ±1e308 additive effects & avail_mask=None stats
    alt64 = torch.where(torch.arange(64) % 2 == 0, 1.0, -1.0).to(torch.float64)
    _, s_none_200 = _compute_prefix_driver_stats(
        (alt64[:32] * 1e200)[None, None, :].clone(),
        is_binary=torch.zeros((1, 1), dtype=torch.bool),
        history_len=32,
        avail_mask=None,
    )
    _, s_none_308 = _compute_prefix_driver_stats(
        (alt64[:32] * 1e308)[None, None, :].clone(),
        is_binary=torch.zeros((1, 1), dtype=torch.bool),
        history_len=32,
        avail_mask=None,
    )
    assert torch.isfinite(s_none_200).all() and abs(float(s_none_200[0, 0].item()) - 1e200) / 1e200 < 1e-6
    assert torch.isfinite(s_none_308).all() and abs(float(s_none_308[0, 0].item()) - 1e308) / 1e308 < 1e-6
    t_e308 = torch.zeros((4, 1, 64), dtype=torch.float64)
    tc_e308 = ChannelContract.default_univariate(batch_size=4, channels=1, seq_len=64, device=torch.device("cpu"))
    d_e308 = (alt64 * 1e308)[None, None, :].expand(4, 1, 64).clone()
    dc_e308 = ChannelContract.default_univariate(batch_size=4, channels=1, seq_len=64, device=torch.device("cpu"))
    st_e308 = CovariateEffectsNode(
        history_len=32, min_lag=1, max_lag=1, modes=("additive_shift",), edge_prob=1.0, enable_lead=False
    )(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={"latent": t_e308, "channel_contract": tc_e308, "covariates": d_e308, "covariate_contract": dc_e308}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1260),
    )
    assert torch.isfinite(st_e308.data["latent"][:, :1, :]).all()
    assert st_e308.data["channel_contract"].obs_mask[:, :1, :].all()

    # L27: quadratic SCM subtraction in fp64 matches fp64 at [-3e38, 3e38, 3e38]
    rep_p = torch.tensor([-3e38, 3e38, 3e38], dtype=torch.float32).repeat(22)[:64]
    x_l27 = rep_p[None, None, :].expand(8, 2, 64).clone()
    c_l27 = ChannelContract.default_univariate(batch_size=8, channels=2, seq_len=64, device=torch.device("cpu"))
    scm_l27 = CausalLaggedSCMNode(
        history_len=32, num_hops=1, max_lag=1, self_weight=0.0, per_edge_activations=True, edge_prob=1.0, mechanisms=("linear",)
    )
    o_32 = scm_l27(
        ProcessState(batch_size=8, device=torch.device("cpu"), data={"latent": x_l27, "channel_contract": c_l27}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1134),
    )
    o_64 = scm_l27(
        ProcessState(batch_size=8, device=torch.device("cpu"), data={"latent": x_l27.to(torch.float64), "channel_contract": c_l27}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1134),
    )
    obs_32 = o_32.data["channel_contract"].obs_mask
    assert torch.isfinite(o_32.data["latent"][obs_32]).all()
    small_m = obs_32 & (o_64.data["latent"].abs() < 1e35)
    assert int(small_m.sum().item()) > 0
    torch.testing.assert_close(
        o_32.data["latent"][small_m],
        o_64.data["latent"][small_m].to(torch.float32),
        rtol=1e-4,
        atol=1e-5,
    )

    # Seat 1 Low: masked extreme fp64 [5e307, 1e308] SCM in_std / child_p_std remain finite
    ext_row = torch.tensor([5e307, 1e308], dtype=torch.float64).repeat(32)
    x_s1 = ext_row[None, None, :].expand(4, 2, 64).clone()
    om_s1 = torch.ones((4, 2, 64), dtype=torch.bool)
    om_s1[:, :, 0] = False
    c_s1 = ChannelContract.default_univariate(batch_size=4, channels=2, seq_len=64, device=torch.device("cpu")).replace(obs_mask=om_s1)
    o_s1 = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0)(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={"latent": x_s1, "channel_contract": c_s1}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1261),
    )
    assert torch.isfinite(o_s1.data["latent"][o_s1.data["channel_contract"].obs_mask]).all()


def test_r10_round11_source_sets_forecast_calendar_and_wrapper_lineage() -> None:
    from aiono.core.types import ChannelContract
    from aiono.core.grouped_adapter import build_v2_ciproto_compatible_pipeline
    from aiono.processes.calendar import CalendarCovariateMergeNode, CalendarProfileNode
    from aiono.processes.coupling import IdentityCouplingNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
        _compute_prefix_driver_stats,
    )
    from aiono.processes.graph import PackedMixtureNode, Parallel, ProcessNode, Scope, Switch

    # Codex H20 / Claude X1 & X3 / Seat 1 H1: combined target/driver source-ID sets & mask owner key
    # H20: Drivers A, B -> effects(target=A, cov=B, lead=0, out=latent) -> effects(latent, A, lead=1)
    with pytest.raises(ValueError, match="anticipatory"):
        st = CovariateDriversNode(
            seq_len=64, history_len=32, num_covariates=2, known_future_prob=1.0,
            out_key="da", contract_out_key="da_c",
        )(_empty_state(16), rng=torch.Generator().manual_seed(1301))
        st = CovariateDriversNode(
            seq_len=64, history_len=32, num_covariates=2, known_future_prob=1.0,
            out_key="db", contract_out_key="db_c",
        )(st, rng=torch.Generator().manual_seed(1302))
        st = CovariateEffectsNode(
            history_len=32, min_lag=0, max_lag=0, target_key="da", target_contract_key="da_c",
            covariate_key="db", covariate_contract_key="db_c", out_key="latent", enable_lead=False,
        )(st, rng=torch.Generator().manual_seed(1303))
        st = CovariateEffectsNode(
            history_len=32, min_lag=0, max_lag=0, target_key="latent",
            covariate_key="da", covariate_contract_key="da_c", enable_lead=True, lead_prob=1.0,
        )(st, rng=torch.Generator().manual_seed(1304))
        PostCouplingRolePlanner(seq_len=64, history_len=32)(st, rng=torch.Generator().manual_seed(1305))

    # Claude X1: owner-tagged anticipatory_target_mask mismatches T2 (same width 4)
    with pytest.raises(ValueError, match="anticipatory"):
        st = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
            _empty_state(16), rng=torch.Generator().manual_seed(1306)
        )
        st = CovariateDriversNode(
            seq_len=64, history_len=32, num_covariates=2, known_future_prob=1.0,
            out_key="da", contract_out_key="da_c",
        )(st, rng=torch.Generator().manual_seed(1307))
        st_t2 = SpectralGPNode(seq_len=64, history_len=32, channels=4, out_key="t2")(
            _empty_state(16), rng=torch.Generator().manual_seed(1308)
        )
        st.data["t2"] = st_t2.data["t2"]
        st.data["t2_c"] = st_t2.data["channel_contract"]
        st = CovariateEffectsNode(
            history_len=32, max_lag=4, target_key="latent", covariate_key="da",
            covariate_contract_key="da_c", out_key="latent", enable_lead=True, lead_prob=1.0,
        )(st, rng=torch.Generator().manual_seed(1309))
        st = CovariateEffectsNode(
            history_len=32, max_lag=4, target_key="t2", target_contract_key=None,
            covariate_key="latent", covariate_contract_key="channel_contract",
            out_key="t2", enable_lead=False,
        )(st, rng=torch.Generator().manual_seed(1310))
        PostCouplingRolePlanner(seq_len=64, history_len=32, in_key="t2", out_key="t2")(st, rng=torch.Generator().manual_seed(1311))

    # Codex H21 / Claude X2 / Seat 1 H1.1: CovariateForecastNode rename propagates source identity
    for lp in (0.35, 1.0):
        with pytest.raises(ValueError, match="anticipatory"):
            st = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
                _empty_state(16), rng=torch.Generator().manual_seed(1312)
            )
            st = CovariateDriversNode(
                seq_len=64, history_len=32, num_covariates=2, known_future_prob=1.0,
                out_key="da", contract_out_key="da_c",
            )(st, rng=torch.Generator().manual_seed(1313))
            st = CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="da", covariate_contract_key="da_c",
                enable_lead=False,
            )(st, rng=torch.Generator().manual_seed(1314))
            st = CovariateForecastNode(
                in_key="da", contract_key="da_c", out_key="da_fc", keep_exact_families=(),
            )(st, rng=torch.Generator().manual_seed(1315))
            st = CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="da_fc", covariate_contract_key="da_c",
                enable_lead=True, lead_prob=lp,
            )(st, rng=torch.Generator().manual_seed(1316))
            PostCouplingRolePlanner(seq_len=64, history_len=32)(st, rng=torch.Generator().manual_seed(1317))

    # Claude X3 / Seat 1 H1.2: effects(T, A)->comb then effects(A, comb, lead=1)
    with pytest.raises(ValueError, match="anticipatory"):
        st = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
            _empty_state(16), rng=torch.Generator().manual_seed(1318)
        )
        st = CovariateDriversNode(
            seq_len=64, history_len=32, num_covariates=2, known_future_prob=1.0,
            out_key="da", contract_out_key="da_c",
        )(st, rng=torch.Generator().manual_seed(1319))
        st = CovariateEffectsNode(
            history_len=32, max_lag=4, target_key="latent", covariate_key="da",
            covariate_contract_key="da_c", out_key="comb", enable_lead=False,
        )(st, rng=torch.Generator().manual_seed(1320))
        st = CovariateEffectsNode(
            history_len=32, max_lag=4, target_key="da", target_contract_key="da_c",
            covariate_key="comb", covariate_contract_key="channel_contract",
            out_key="da_out", enable_lead=True, lead_prob=1.0,
        )(st, rng=torch.Generator().manual_seed(1321))
        PostCouplingRolePlanner(seq_len=64, history_len=32, in_key="da_out", out_key="da_out")(st, rng=torch.Generator().manual_seed(1322))

    # Claude Medium 1: calendar merge + effects keeps full role_names & role_ids widths
    st_cm = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(1323)
    )
    st_cm = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_cm, rng=torch.Generator().manual_seed(1324)
    )
    st_cm = CalendarCovariateMergeNode()(st_cm, rng=torch.Generator().manual_seed(1325))
    st_cm = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
        st_cm, rng=torch.Generator().manual_seed(1326)
    )
    assert len(st_cm.meta["covariate_roles"]["role_names"]) == st_cm.meta["covariate_roles"]["num_covariates"]
    assert st_cm.meta["covariate_roles"]["role_ids"].shape[1] == st_cm.meta["covariate_roles"]["num_covariates"]
    pipe_cal = build_v2_ciproto_compatible_pipeline(
        num_targets=2, history_len=32, seq_len=64
    )
    ls_cal = pipe_cal(
        batch_size=4, device=torch.device("cpu"), batch_seed=1327
    )["clean"]
    rm_cal = ls_cal.meta["process"]["covariate_roles"]
    assert len(rm_cal["role_names"]) == rm_cal["num_covariates"]
    assert rm_cal["role_ids"].shape[1] == rm_cal["num_covariates"]
    assert rm_cal.get("calendar_indices")

    # Seat 1 M1/M2/M3 & Claude Medium 2 & Codex M32:
    # (a) gauss A -> calendar B (3ch) -> effects(A) -> Forecast(keep_exact_families=("calendar",)) adds noise to A
    st_m1a = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1330)
    )
    st_m1a = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="da", contract_out_key="da_c",
    )(st_m1a, rng=torch.Generator().manual_seed(1331))
    st_m1a = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=3, families=("calendar",), known_future_prob=1.0,
        out_key="db", contract_out_key="db_c",
    )(st_m1a, rng=torch.Generator().manual_seed(1332))
    st_m1a = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="da", covariate_contract_key="da_c", enable_lead=False,
    )(st_m1a, rng=torch.Generator().manual_seed(1333))
    pre_m1a = st_m1a.data["latent"].clone()
    st_m1a_fc = CovariateForecastNode(keep_exact_families=("calendar",))(
        st_m1a, rng=torch.Generator().manual_seed(1334)
    )
    fut_m1a = torch.arange(st_m1a_fc.data["latent"].shape[2])[None, None, :] >= st_m1a_fc.data["channel_contract"].origin[:, None, None]
    assert bool(((st_m1a_fc.data["latent"][:, 2:, :] != pre_m1a[:, 2:, :]) | ~fut_m1a).all().item())
    # (b) Calendar A -> Linked B (5ch) -> effects(A) -> Forecast() preserves exact calendar channel in A
    st_m1c = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1335)
    )
    st_m1c = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
        out_key="da", contract_out_key="da_c",
    )(st_m1c, rng=torch.Generator().manual_seed(1336))
    st_m1c = LinkedDriversNode(
        seq_len=64, history_len=32, out_key="db", contract_out_key="db_c",
    )(st_m1c, rng=torch.Generator().manual_seed(1337))
    st_m1c = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="da", covariate_contract_key="da_c", enable_lead=False,
    )(st_m1c, rng=torch.Generator().manual_seed(1338))
    pre_m1c = st_m1c.data["latent"].clone()
    st_m1c_fc = CovariateForecastNode()(st_m1c, rng=torch.Generator().manual_seed(1339))
    assert torch.equal(st_m1c_fc.data["latent"][:, 2:, :], pre_m1c[:, 2:, :])
    # (c) Calendar merge on db -> equal-width gauss da -> effects(da) -> Forecast(keep_exact_families=()) noises ALL 5
    st_m2 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(1340)
    )
    st_m2 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=1, out_key="db", contract_out_key="db_c",
    )(st_m2, rng=torch.Generator().manual_seed(1341))
    st_m2 = CalendarCovariateMergeNode(covariate_key="db", covariate_contract_key="db_c")(
        st_m2, rng=torch.Generator().manual_seed(1342)
    )
    n_db = st_m2.data["db"].shape[1]
    st_m2 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=n_db, families=("gauss",), known_future_prob=1.0,
        out_key="da", contract_out_key="da_c",
    )(st_m2, rng=torch.Generator().manual_seed(1343))
    st_m2 = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="da", covariate_contract_key="da_c", enable_lead=False,
    )(st_m2, rng=torch.Generator().manual_seed(1344))
    pre_m2 = st_m2.data["latent"].clone()
    st_m2_fc = CovariateForecastNode(keep_exact_families=())(st_m2, rng=torch.Generator().manual_seed(1345))
    fut_m2 = torch.arange(st_m2_fc.data["latent"].shape[2])[None, None, :] >= st_m2_fc.data["channel_contract"].origin[:, None, None]
    assert bool(((st_m2_fc.data["latent"][:, 2:, :] != pre_m2[:, 2:, :]) | ~fut_m2).all().item())
    # (d) Linked(5) -> Drivers(1) clears stale y["covariate_roles"]; Linked(X)->Linked(Y)->effects(X) uses X label
    st_y1 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(4), rng=torch.Generator().manual_seed(1346)
    )
    st_y1 = LinkedDriversNode(seq_len=64, history_len=32, emit_role_label=True)(
        st_y1, rng=torch.Generator().manual_seed(1347)
    )
    st_y1 = CovariateDriversNode(seq_len=64, history_len=32, num_covariates=1)(
        st_y1, rng=torch.Generator().manual_seed(1348)
    )
    assert "covariate_roles" not in st_y1.y
    st_y2 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(4), rng=torch.Generator().manual_seed(1349)
    )
    st_y2 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy"),
        out_key="lx", contract_out_key="lx_c", emit_role_label=True,
    )(st_y2, rng=torch.Generator().manual_seed(1350))
    st_y2 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("confounded_proxy", "genuine_driver"),
        out_key="ly", contract_out_key="ly_c", emit_role_label=True,
    )(st_y2, rng=torch.Generator().manual_seed(1351))
    st_y2 = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="lx", covariate_contract_key="lx_c", enable_lead=False,
    )(st_y2, rng=torch.Generator().manual_seed(1352))
    assert torch.equal(st_y2.y["covariate_roles"], st_y2.meta["covariate_roles"]["role_ids"])
    assert st_y2.y["covariate_roles"][0].tolist() == [0, 4]
    # (e) Codex M32 row 5 + H1: Identity(db->da) carries db's gauss metadata cleanly;
    #     a mismatched stored drv_meta source_id still raises ValueError.
    st_sid = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(4), rng=torch.Generator().manual_seed(1353)
    )
    st_sid = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
        out_key="da", contract_out_key="da_c",
    )(st_sid, rng=torch.Generator().manual_seed(1354))
    st_sid = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="db", contract_out_key="db_c",
    )(st_sid, rng=torch.Generator().manual_seed(1355))
    st_sid = IdentityCouplingNode(in_key="db", out_key="da", contract_key="db_c")(
        st_sid, rng=torch.Generator().manual_seed(1356)
    )
    st_sid_eff = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="da", covariate_contract_key="db_c", enable_lead=False,
    )(st_sid, rng=torch.Generator().manual_seed(1357))
    pre_sid = st_sid_eff.data["latent"].clone()
    st_sid_fc = CovariateForecastNode(keep_exact_families=("calendar",))(
        st_sid_eff, rng=torch.Generator().manual_seed(1357)
    )
    assert bool((st_sid_fc.data["latent"][:, 2:, 32:] != pre_sid[:, 2:, 32:]).any(dim=2).all().item())
    st_sid_bad = dict(st_sid.meta["_covariate_driver_meta_by_key"])
    st_sid_bad["da"] = {**st_sid_bad["da"], "source_id": 999999}
    st_sid.meta["_covariate_driver_meta_by_key"] = st_sid_bad
    with pytest.raises(ValueError, match="incompatible"):
        CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="da", covariate_contract_key="db_c", enable_lead=False,
        )(st_sid, rng=torch.Generator().manual_seed(1357))

    # Claude Low 1: Drivers(A) -> Scope(Linked) no longer collides on state.data dicts
    st_sc = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, out_key="da", contract_out_key="da_c",
    )(_empty_state(4), rng=torch.Generator().manual_seed(1358))
    st_sc = Scope(
        prefix="sl",
        op=LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",)),
    )(st_sc, rng=torch.Generator().manual_seed(1359))
    assert "sl.covariates" in st_sc.data

    # Codex M33: Scope / Parallel / PackedMixtureNode / Switch preserve source identity in parent meta
    class _CopyAZ(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            return IdentityCouplingNode(in_key="da", out_key="dz", contract_key="da_c")(state, rng=rng)

    st_w0 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, out_key="da", contract_out_key="da_c",
    )(_empty_state(4), rng=torch.Generator().manual_seed(1360))
    id_a = st_w0.meta["_signal_source_id"]["da"]
    st_ws = Scope(prefix="ws", op=_CopyAZ())(st_w0, rng=torch.Generator().manual_seed(1361))
    assert st_ws.meta["_signal_source_id"]["ws.dz"] == id_a
    assert st_ws.meta["_signal_source_tokens"]["ws.dz"] == [("id", id_a)]
    st_wp = PackedMixtureNode(
        families={"c": _CopyAZ()}, output_keys={"dz", "da_c"}, family_key="fw",
    )(st_w0, rng=torch.Generator().manual_seed(1362))
    assert st_wp.meta["_signal_source_id"]["dz"] == id_a
    st_wpar = Parallel(branches={"b": _CopyAZ()})(st_w0, rng=torch.Generator().manual_seed(1363))
    assert st_wpar.meta["_signal_source_id"]["b.dz"] == id_a
    st_wsw_in = ProcessState(
        batch_size=st_w0.batch_size,
        device=st_w0.device,
        data=dict(st_w0.data),
        y={"sel": torch.zeros((4,), dtype=torch.int64)},
        meta=dict(st_w0.meta),
    )
    st_wsw = Switch(label_key="sel", cases={0: _CopyAZ()})(
        st_wsw_in, rng=torch.Generator().manual_seed(1364)
    )
    assert st_wsw.meta["_signal_source_id"]["dz"] == id_a

    # Codex L29: large-offset fp64 [1e36, nextafter(1e36)] preserves real variation
    v_lo = torch.tensor(1e36, dtype=torch.float64)
    v_hi = torch.nextafter(v_lo, torch.tensor(float("inf"), dtype=torch.float64))
    row_off = torch.where(torch.arange(64) % 2 == 0, v_lo, v_hi)
    _, s_off = _compute_prefix_driver_stats(
        row_off[None, None, :32].clone(),
        is_binary=torch.zeros((1, 1), dtype=torch.bool),
        history_len=32,
        avail_mask=torch.ones((1, 1, 32), dtype=torch.bool),
    )
    assert torch.isfinite(s_off).all() and float(s_off[0, 0].item()) > 0.0
    t_off = torch.zeros((2, 1, 64), dtype=torch.float64)
    tc_off = ChannelContract.default_univariate(batch_size=2, channels=1, seq_len=64, device=torch.device("cpu"))
    d_off = row_off[None, None, :].expand(2, 1, 64).clone()
    dc_off = ChannelContract.default_univariate(batch_size=2, channels=1, seq_len=64, device=torch.device("cpu"))
    st_off = CovariateEffectsNode(
        history_len=32, min_lag=0, max_lag=0, modes=("additive_shift",), edge_prob=1.0, enable_lead=False,
    )(
        ProcessState(batch_size=2, device=torch.device("cpu"), data={"latent": t_off, "channel_contract": tc_off, "covariates": d_off, "covariate_contract": dc_off}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1365),
    )
    assert float((st_off.data["latent"][0, 0, 1] - st_off.data["latent"][0, 0, 0]).abs().item()) > 1e-3


def test_r11_round12_unregistered_target_parallel_packed_and_forecast_isolation() -> None:
    from aiono.processes.calendar import CalendarCovariateMergeNode, CalendarProfileNode
    from aiono.processes.coupling import IdentityCouplingNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
    )
    from aiono.processes.graph import PackedMixtureNode, Parallel, ProcessNode, Scope, Switch

    # H22 / Seat 1 H1 / Claude High 1: unregistered GP root target reused as anticipated driver
    for lp in (0.35, 1.0):
        with pytest.raises(ValueError, match="anticipatory"):
            st = SpectralGPNode(seq_len=64, history_len=32, channels=2, out_key="tgt_s")(
                _empty_state(16), rng=torch.Generator().manual_seed(1401)
            )
            st = CovariateDriversNode(
                seq_len=64, history_len=32, num_covariates=2, known_future_prob=1.0,
                out_key="db", contract_out_key="db_c",
            )(st, rng=torch.Generator().manual_seed(1402))
            st.data["tgt_s_c"] = st.data["channel_contract"].replace(
                target_mask=torch.zeros((16, 2), dtype=torch.bool),
                known_future_mask=torch.ones((16, 2), dtype=torch.bool),
                origin=st.data["db_c"].origin,
                future_cutoff=torch.full((16, 2), 96, dtype=torch.int64),
            )
            st = CovariateEffectsNode(
                history_len=32, min_lag=0, max_lag=0, target_key="tgt_s", target_contract_key=None,
                covariate_key="db", covariate_contract_key="db_c", out_key="mix", enable_lead=False,
            )(st, rng=torch.Generator().manual_seed(1403))
            st = CovariateEffectsNode(
                history_len=32, min_lag=0, max_lag=0, target_key="mix", target_contract_key=None,
                covariate_key="tgt_s", covariate_contract_key="tgt_s_c",
                out_key="latent", enable_lead=True, lead_prob=lp,
            )(st, rng=torch.Generator().manual_seed(1404))
            PostCouplingRolePlanner(seq_len=64, history_len=32)(st, rng=torch.Generator().manual_seed(1405))
    # Lead-disabled control passes cleanly.
    st_h22_ok = SpectralGPNode(seq_len=64, history_len=32, channels=2, out_key="tgt_s")(
        _empty_state(8), rng=torch.Generator().manual_seed(1401)
    )
    st_h22_ok = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, known_future_prob=1.0,
        out_key="db", contract_out_key="db_c",
    )(st_h22_ok, rng=torch.Generator().manual_seed(1402))
    st_h22_ok.data["tgt_s_c"] = st_h22_ok.data["channel_contract"].replace(
        target_mask=torch.zeros((8, 2), dtype=torch.bool),
        known_future_mask=torch.ones((8, 2), dtype=torch.bool),
        origin=st_h22_ok.data["db_c"].origin,
        future_cutoff=torch.full((8, 2), 96, dtype=torch.int64),
    )
    st_h22_ok = CovariateEffectsNode(
        history_len=32, min_lag=0, max_lag=0, target_key="tgt_s", target_contract_key=None,
        covariate_key="db", covariate_contract_key="db_c", out_key="mix", enable_lead=False,
    )(st_h22_ok, rng=torch.Generator().manual_seed(1403))
    st_h22_ok = CovariateEffectsNode(
        history_len=32, min_lag=0, max_lag=0, target_key="mix", target_contract_key=None,
        covariate_key="tgt_s", covariate_contract_key="tgt_s_c",
        out_key="latent", enable_lead=False,
    )(st_h22_ok, rng=torch.Generator().manual_seed(1404))
    PostCouplingRolePlanner(seq_len=64, history_len=32)(st_h22_ok, rng=torch.Generator().manual_seed(1405))

    # Seat 1 M1 / Codex L31: Scope preserves unregistered parent key; Parallel assigns distinct branch IDs
    st_sp = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(4), rng=torch.Generator().manual_seed(1406)
    )
    st_sp = Scope(
        prefix="s",
        op=IdentityCouplingNode(in_key="latent", out_key="copy", contract_key="channel_contract"),
    )(st_sp, rng=torch.Generator().manual_seed(1407))
    assert "latent" in st_sp.meta["_signal_source_id"]
    assert "s.latent" not in st_sp.meta["_signal_source_id"]
    assert "s.copy" in st_sp.meta["_signal_source_id"]
    st_par_d = Parallel(
        branches={
            "b1": CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2, out_key="d", contract_out_key="dc"),
            "b2": CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2, out_key="d", contract_out_key="dc"),
        }
    )(_empty_state(4), rng=torch.Generator().manual_seed(1408))
    assert st_par_d.meta["_signal_source_id"]["b1.d"] != st_par_d.meta["_signal_source_id"]["b2.d"]

    # Codex M34 / Claude Medium 2 & 3: per-output forecast isolation, rename preservation, custom exact families
    st_m3 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1410)
    )
    st_m3 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="da", contract_out_key="da_c",
    )(st_m3, rng=torch.Generator().manual_seed(1411))
    st_m3 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
        out_key="db", contract_out_key="db_c",
    )(st_m3, rng=torch.Generator().manual_seed(1412))
    st_m3 = CovariateEffectsNode(
        history_len=32, max_lag=4, target_key="latent", covariate_key="da",
        covariate_contract_key="da_c", out_key="m1", contract_out_key="m1_c", enable_lead=False,
    )(st_m3, rng=torch.Generator().manual_seed(1413))
    st_m3 = CovariateEffectsNode(
        history_len=32, max_lag=4, target_key="latent", covariate_key="db",
        covariate_contract_key="db_c", out_key="m2", contract_out_key="m2_c", enable_lead=False,
    )(st_m3, rng=torch.Generator().manual_seed(1414))
    pre_m1 = st_m3.data["m1"].clone()
    st_m1_fc = CovariateForecastNode(in_key="m1", contract_key="m1_c", out_key="m1_fc")(
        st_m3, rng=torch.Generator().manual_seed(1415)
    )
    fut_m1 = torch.arange(st_m1_fc.data["m1_fc"].shape[2])[None, None, :] >= st_m1_fc.data["m1_c"].origin[:, None, None]
    assert bool(((st_m1_fc.data["m1_fc"][:, 2:, :] != pre_m1[:, 2:, :]) | ~fut_m1).all().item())
    # Rename preserves calendar protection and custom keep_exact_families resolution.
    st_ren = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(1416)
    )
    st_ren = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",), families=("schedule",), known_future_override=(True,))(
        st_ren, rng=torch.Generator().manual_seed(1417)
    )
    st_ren = CalendarCovariateMergeNode()(st_ren, rng=torch.Generator().manual_seed(1418))
    st_ren = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
        st_ren, rng=torch.Generator().manual_seed(1419)
    )
    st_ren = IdentityCouplingNode(in_key="latent", out_key="x_ren", contract_key="channel_contract")(
        st_ren, rng=torch.Generator().manual_seed(1420)
    )
    pre_ren = st_ren.data["x_ren"].clone()
    st_ren_fc = CovariateForecastNode(in_key="x_ren", out_key="x_ren_fc", keep_exact_families=())(
        st_ren, rng=torch.Generator().manual_seed(1421)
    )
    # Calendar cols (3..6) remain bit-exact after rename!
    assert torch.equal(st_ren_fc.data["x_ren_fc"][:, 3:, :], pre_ren[:, 3:, :])
    # M34 standalone: Calendar A -> effects(A) -> Gaussian B (combined width) -> Forecast(B) noises ALL of B
    st_sa = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1422)
    )
    st_sa = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
        out_key="ca", contract_out_key="ca_c",
    )(st_sa, rng=torch.Generator().manual_seed(1423))
    st_sa = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="ca", covariate_contract_key="ca_c", enable_lead=False,
    )(st_sa, rng=torch.Generator().manual_seed(1424))
    st_sa = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=4, families=("gauss",), known_future_prob=1.0,
        out_key="gb", contract_out_key="gb_c",
    )(st_sa, rng=torch.Generator().manual_seed(1425))
    pre_gb = st_sa.data["gb"].clone()
    st_gb_fc = CovariateForecastNode(in_key="gb", contract_key="gb_c", out_key="gb_fc")(
        st_sa, rng=torch.Generator().manual_seed(1426)
    )
    fut_gb = torch.arange(st_gb_fc.data["gb_fc"].shape[2])[None, None, :] >= st_gb_fc.data["gb_c"].origin[:, None, None]
    assert bool(((st_gb_fc.data["gb_fc"] != pre_gb) | ~fut_gb).all().item())

    # Codex M35 / Claude Medium 1 & 2: wrapped & packed plain drivers, 2 active families, Linked+calendar packed forecast
    st_p0 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1427)
    )
    st_p0 = CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2)(
        st_p0, rng=torch.Generator().manual_seed(1428)
    )
    eff_op = CovariateEffectsNode(
        history_len=32, max_lag=4, out_key="eff_out", contract_out_key="eff_c", enable_lead=False
    )
    assert Scope(prefix="sc", op=eff_op)(st_p0, rng=torch.Generator().manual_seed(1429)).data["sc.eff_out"].shape[0] == 16
    assert Parallel(branches={"br": eff_op})(st_p0, rng=torch.Generator().manual_seed(1430)).data["br.eff_out"].shape[0] == 16
    st_sw_p = ProcessState(batch_size=16, device=torch.device("cpu"), data=dict(st_p0.data), y={"s": torch.zeros((16,), dtype=torch.int64)}, meta=dict(st_p0.meta))
    assert Switch(label_key="s", cases={0: eff_op})(st_sw_p, rng=torch.Generator().manual_seed(1431)).data["eff_out"].shape[0] == 16
    st_pk2 = PackedMixtureNode(
        families={"e1": CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False), "e2": CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)},
        weights=[0.5, 0.5],
        output_keys={"latent", "channel_contract"},
        family_key="fe2",
    )(st_p0, rng=torch.Generator().manual_seed(1432))
    assert st_pk2.data["latent"].shape == (16, 4, 96)
    # Linked + calendar -> Packed(effects x2) -> Forecast(keep_exact_families=()) preserves ALL calendar cols!
    st_pc = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1433)
    )
    st_pc = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_pc, rng=torch.Generator().manual_seed(1434)
    )
    st_pc = CalendarCovariateMergeNode()(st_pc, rng=torch.Generator().manual_seed(1435))
    st_pc = PackedMixtureNode(
        families={"e1": CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False), "e2": CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)},
        weights=[0.5, 0.5],
        output_keys={"latent", "channel_contract"},
        family_key="fec",
    )(st_pc, rng=torch.Generator().manual_seed(1436))
    pre_pc = st_pc.data["latent"].clone()
    st_pc_fc = CovariateForecastNode(keep_exact_families=())(
        st_pc, rng=torch.Generator().manual_seed(1437)
    )
    assert torch.equal(st_pc_fc.data["latent"][:, 3:, :], pre_pc[:, 3:, :])

    # Codex M36 / Seat 1 L1: CalendarCovariateMergeNode & CovariateDriversNode role-label ownership
    st_l1 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(1438)
    )
    st_l1 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("confounded_proxy",),
        out_key="db", contract_out_key="db_c", emit_role_label=True,
    )(st_l1, rng=torch.Generator().manual_seed(1439))
    st_l1 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=1, out_key="da", contract_out_key="da_c",
    )(st_l1, rng=torch.Generator().manual_seed(1440))
    st_l1 = CalendarCovariateMergeNode(covariate_key="da", covariate_contract_key="da_c")(
        st_l1, rng=torch.Generator().manual_seed(1441)
    )
    assert st_l1.y["covariate_roles"][0].tolist() == st_l1.meta["covariate_roles"]["role_ids"][0].tolist()
    assert st_l1.y["covariate_roles"][0, 0].item() == 0
    # Linked A -> plain default drivers -> effects(A) keeps A's requested role label
    st_m36 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(4), rng=torch.Generator().manual_seed(1442)
    )
    st_m36 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy"),
        out_key="la", contract_out_key="la_c", emit_role_label=True,
    )(st_m36, rng=torch.Generator().manual_seed(1443))
    st_m36 = CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2)(
        st_m36, rng=torch.Generator().manual_seed(1444)
    )
    st_m36 = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="la", covariate_contract_key="la_c", enable_lead=False,
    )(st_m36, rng=torch.Generator().manual_seed(1445))
    assert "covariate_roles" in st_m36.y and st_m36.y["covariate_roles"][0].tolist() == [0, 4]


def test_r12_round13_switch_fx_eviction_nonraw_pool_and_offset_std() -> None:
    from aiono.datasets.pool import SuperBatchPool
    from aiono.processes.calendar import CalendarCovariateMergeNode, CalendarProfileNode
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
        _compute_prefix_driver_stats,
    )
    from aiono.processes.graph import PackedMixtureNode, ProcessGraph, ProcessNode, Scope, Switch

    # M38 / Seat 1 M1 / Claude Medium 3: output-key eviction & source_tokens validation
    st_ev = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1501)
    )
    st_ev = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
        out_key="ca", contract_out_key="ca_c",
    )(st_ev, rng=torch.Generator().manual_seed(1502))
    st_ev = CovariateEffectsNode(
        history_len=32, max_lag=4, target_key="latent", covariate_key="ca",
        covariate_contract_key="ca_c", out_key="m", contract_out_key="m_c", enable_lead=False,
    )(st_ev, rng=torch.Generator().manual_seed(1503))
    st_ev = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=4, families=("gauss",), known_future_prob=1.0,
        out_key="m", contract_out_key="m_c",
    )(st_ev, rng=torch.Generator().manual_seed(1504))
    pre_ev = st_ev.data["m"].clone()
    st_ev_fc = CovariateForecastNode(in_key="m", contract_key="m_c", out_key="m_fc")(
        st_ev, rng=torch.Generator().manual_seed(1505)
    )
    fut_ev = torch.arange(st_ev_fc.data["m_fc"].shape[2])[None, None, :] >= st_ev_fc.data["m_c"].origin[:, None, None]
    assert bool(((st_ev_fc.data["m_fc"] != pre_ev) | ~fut_ev).all().item())
    # Same overwrite through IdentityCouplingNode from pure gauss drivers
    st_ev2 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1506)
    )
    st_ev2 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
        out_key="ca", contract_out_key="ca_c",
    )(st_ev2, rng=torch.Generator().manual_seed(1507))
    st_ev2 = CovariateEffectsNode(
        history_len=32, max_lag=4, target_key="latent", covariate_key="ca",
        covariate_contract_key="ca_c", out_key="m", contract_out_key="m_c", enable_lead=False,
    )(st_ev2, rng=torch.Generator().manual_seed(1508))
    st_ev2 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=4, families=("gauss",), known_future_prob=1.0,
        out_key="g4", contract_out_key="g4_c",
    )(st_ev2, rng=torch.Generator().manual_seed(1509))
    st_ev2 = IdentityCouplingNode(in_key="g4", out_key="m", contract_key="g4_c")(
        st_ev2, rng=torch.Generator().manual_seed(1510)
    )
    st_ev2.data["m_c"] = st_ev2.data["g4_c"]
    pre_ev2 = st_ev2.data["m"].clone()
    st_ev2_fc_def = CovariateForecastNode(in_key="m", contract_key="m_c", out_key="m_fc")(
        st_ev2, rng=torch.Generator().manual_seed(1511)
    )
    fut_ev2 = torch.arange(st_ev2_fc_def.data["m_fc"].shape[2])[None, None, :] >= st_ev2_fc_def.data["m_c"].origin[:, None, None]
    assert bool(((st_ev2_fc_def.data["m_fc"] != pre_ev2) | ~fut_ev2).all().item())
    st_ev2_fc = CovariateForecastNode(
        in_key="m", contract_key="m_c", out_key="m_fc", keep_exact_families=()
    )(st_ev2, rng=torch.Generator().manual_seed(1511))
    assert bool(((st_ev2_fc.data["m_fc"] != pre_ev2) | ~fut_ev2).all().item())
    st_ev2.data["unreg_m"] = st_ev2.data["m"].clone()
    st_ev2.data["unreg_m_c"] = st_ev2.data["m_c"]
    with pytest.raises(ValueError, match="no matching driver-family metadata"):
        CovariateForecastNode(in_key="unreg_m", contract_key="unreg_m_c", out_key="unreg_fc")(
            st_ev2, rng=torch.Generator().manual_seed(1511)
        )

    # M39 / Seat 1 M2 / Claude Medium 1: Switch row-wise forecast metadata merge in BOTH orders
    for order in (("gauss", "cal"), ("cal", "gauss")):
        sel = torch.arange(16) % 2
        st_sw = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
            _empty_state(16), rng=torch.Generator().manual_seed(1512)
        )
        st_sw.y["sel"] = sel
        st_sw = CovariateDriversNode(
            seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
            out_key="dg", contract_out_key="dg_c",
        )(st_sw, rng=torch.Generator().manual_seed(1513))
        st_sw = CovariateDriversNode(
            seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
            out_key="dc", contract_out_key="dc_c",
        )(st_sw, rng=torch.Generator().manual_seed(1514))
        eff_g = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="dg", covariate_contract_key="dg_c",
            out_key="msw", contract_out_key="msw_c", enable_lead=False,
        )
        eff_c = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="dc", covariate_contract_key="dc_c",
            out_key="msw", contract_out_key="msw_c", enable_lead=False,
        )
        cases = (
            {0: eff_g, 1: eff_c} if order == ("gauss", "cal") else {1: eff_c, 0: eff_g}
        )
        st_sw = Switch(label_key="sel", cases=cases)(st_sw, rng=torch.Generator().manual_seed(1515))
        pre_sw = st_sw.data["msw"].clone()
        st_sw_fc = CovariateForecastNode(in_key="msw", contract_key="msw_c", out_key="msw_fc")(
            st_sw, rng=torch.Generator().manual_seed(1516)
        )
        fut_sw = torch.arange(st_sw_fc.data["msw_fc"].shape[2])[None, None, :] >= st_sw_fc.data["msw_c"].origin[:, None, None]
        g_rows = sel == 0
        c_rows = sel == 1
        assert bool(((st_sw_fc.data["msw_fc"][g_rows, 2:, :] != pre_sw[g_rows, 2:, :]) | ~fut_sw[g_rows]).all().item())
        assert torch.equal(st_sw_fc.data["msw_fc"][c_rows, 2:, :], pre_sw[c_rows, 2:, :])

    # M40 / Seat 1 M3 / Claude Medium 2: 2-family PackedMixtureNode preserves non_raw_role_mask for custom families
    st_nr = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1517)
    )
    st_nr = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "confounded_proxy"),
        families=("calendar",), known_future_override=(True, True),
    )(st_nr, rng=torch.Generator().manual_seed(1518))
    st_nr = PackedMixtureNode(
        families={
            "e1": CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False),
            "e2": CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False),
        },
        weights=[0.5, 0.5],
        output_keys={"latent", "channel_contract"},
        family_key="fnr",
    )(st_nr, rng=torch.Generator().manual_seed(1519))
    pre_nr = st_nr.data["latent"].clone()
    st_nr_fc = CovariateForecastNode(keep_exact_families=("calendar",))(
        st_nr, rng=torch.Generator().manual_seed(1520)
    )
    fut_nr = torch.arange(st_nr_fc.data["latent"].shape[2])[None, None, :] >= st_nr_fc.data["channel_contract"].origin[:, None, None]
    assert torch.equal(st_nr_fc.data["latent"][:, 2, :], pre_nr[:, 2, :])  # genuine calendar stays exact
    assert bool(((st_nr_fc.data["latent"][:, 3, :] != pre_nr[:, 3, :]) | ~fut_nr[:, 0, :]).all().item())  # proxy gets noise!

    # M41: Packed calendar exemptions do not contaminate unrelated Gaussian forecast B
    st_m41 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1521)
    )
    st_m41 = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_m41, rng=torch.Generator().manual_seed(1522)
    )
    st_m41 = CalendarCovariateMergeNode()(st_m41, rng=torch.Generator().manual_seed(1523))
    st_m41 = PackedMixtureNode(
        families={
            "e1": CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False),
            "e2": CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False),
        },
        weights=[0.5, 0.5],
        output_keys={"latent", "channel_contract"},
        family_key="fm41",
    )(st_m41, rng=torch.Generator().manual_seed(1524))
    n_tot = st_m41.data["latent"].shape[1]
    st_m41 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=n_tot, families=("gauss",), known_future_prob=1.0,
        out_key="gb41", contract_out_key="gb41_c",
    )(st_m41, rng=torch.Generator().manual_seed(1525))
    pre_gb41 = st_m41.data["gb41"].clone()
    st_m41_fc = CovariateForecastNode(in_key="gb41", contract_key="gb41_c", out_key="gb41_fc", keep_exact_families=())(
        st_m41, rng=torch.Generator().manual_seed(1526)
    )
    fut_gb41 = torch.arange(st_m41_fc.data["gb41_fc"].shape[2])[None, None, :] >= st_m41_fc.data["gb41_c"].origin[:, None, None]
    assert bool(((st_m41_fc.data["gb41_fc"] != pre_gb41) | ~fut_gb41).all().item())

    # M42 / Seat 1 L1 / Claude Medium 4: wrapped effects after effects, anticipatory->Packed, Linked A->B->Packed(eff A),
    # and Packed(Scope(effects)) calendar protection
    st_m42a = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1527)
    )
    st_m42a = CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2, out_key="d1", contract_out_key="d1_c")(
        st_m42a, rng=torch.Generator().manual_seed(1528)
    )
    st_m42a = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="d1", covariate_contract_key="d1_c",
        out_key="m1", contract_out_key="m1_c", enable_lead=True, lead_prob=0.5,
    )(st_m42a, rng=torch.Generator().manual_seed(1529))
    st_m42a = CovariateDriversNode(seq_len=64, history_len=32, num_covariates=2, out_key="d2", contract_out_key="d2_c")(
        st_m42a, rng=torch.Generator().manual_seed(1530)
    )
    st_sc2 = Scope(
        prefix="sc2",
        op=CovariateEffectsNode(
            history_len=32, max_lag=4, target_key="m1", target_contract_key="m1_c",
            covariate_key="d2", covariate_contract_key="d2_c", out_key="m2", contract_out_key="m2_c",
            enable_lead=False,
        ),
    )(st_m42a, rng=torch.Generator().manual_seed(1531))
    assert st_sc2.data["sc2.m2"].shape == (16, 6, 96)
    st_pk_ant = PackedMixtureNode(
        families={
            "e1": CovariateEffectsNode(
                history_len=32, max_lag=4, target_key="m1", target_contract_key="m1_c",
                covariate_key="d2", covariate_contract_key="d2_c", out_key="m2", contract_out_key="m2_c",
                enable_lead=False,
            ),
            "e2": CovariateEffectsNode(
                history_len=32, max_lag=4, target_key="m1", target_contract_key="m1_c",
                covariate_key="d2", covariate_contract_key="d2_c", out_key="m2", contract_out_key="m2_c",
                enable_lead=False,
            ),
        },
        weights=[0.5, 0.5],
        output_keys={"m2", "m2_c"},
        family_key="fpka",
    )(st_m42a, rng=torch.Generator().manual_seed(1532))
    assert st_pk_ant.data["m2"].shape == (16, 6, 96)
    # Linked A -> Linked B -> Packed(effects A)
    st_m42c = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1533)
    )
    st_m42c = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",), out_key="la", contract_out_key="la_c", emit_role_label=True)(
        st_m42c, rng=torch.Generator().manual_seed(1534)
    )
    st_m42c = LinkedDriversNode(seq_len=64, history_len=32, roles=("confounded_proxy",), out_key="lb", contract_out_key="lb_c", emit_role_label=True)(
        st_m42c, rng=torch.Generator().manual_seed(1535)
    )
    with pytest.raises(ValueError, match="parent-owned y\\['covariate_roles'\\]"):
        PackedMixtureNode(
            families={"e1": CovariateEffectsNode(history_len=32, max_lag=4, covariate_key="la", covariate_contract_key="la_c", enable_lead=False)},
            output_keys={"latent", "channel_contract"},
            family_key="flab",
        )(st_m42c, rng=torch.Generator().manual_seed(1536))
    # Claude Medium 4: Packed(Scope(effects)) preserves calendar protection
    class _ScEff(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            sc = Scope(
                prefix="se",
                op=CovariateEffectsNode(
                    history_len=32, max_lag=4, out_key="out", contract_out_key="out_c", enable_lead=False
                ),
            )(state, rng=rng)
            sc.data["eff_o"] = sc.data["se.out"]
            sc.data["eff_c"] = sc.data["se.out_c"]
            fx_m = dict(sc.meta.get("_effects_forecast_meta_by_key", {}))
            if "se.out" in fx_m:
                fx_m["eff_o"] = {**fx_m["se.out"], "out_key": "eff_o"}
                sc.meta["_effects_forecast_meta_by_key"] = fx_m
            return sc

    st_cm4 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1537)
    )
    st_cm4 = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_cm4, rng=torch.Generator().manual_seed(1538)
    )
    st_cm4 = CalendarCovariateMergeNode()(st_cm4, rng=torch.Generator().manual_seed(1539))
    st_cm4 = PackedMixtureNode(
        families={"s": _ScEff()}, output_keys={"eff_o", "eff_c"}, family_key="fcm4",
    )(st_cm4, rng=torch.Generator().manual_seed(1540))
    pre_cm4 = st_cm4.data["eff_o"].clone()
    st_cm4_fc = CovariateForecastNode(in_key="eff_o", contract_key="eff_c", out_key="eff_fc", keep_exact_families=())(
        st_cm4, rng=torch.Generator().manual_seed(1541)
    )
    assert torch.equal(st_cm4_fc.data["eff_fc"][:, 3:, :], pre_cm4[:, 3:, :])

    # M43: SuperBatchPool slices all 5 per-key covariate maps to batch_size=4
    from aiono.core.pipeline import SynthPipeline
    from aiono.views import DenseLatentView

    pg_pool = ProcessGraph(
        name="pool_m43",
        outputs={"latent", "channel_contract"},
        graph=[
            CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h"),
            LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",)),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False),
        ],
    )
    pipe_pool = SynthPipeline(process=pg_pool, views={"v": DenseLatentView()})
    pool = SuperBatchPool(
        pipeline=pipe_pool,
        batch_size=4,
        pool_steps=4,
        device=torch.device("cpu"),
        seed=1542,
        max_batches=2,
    )
    obs_p = next(iter(pool))["v"]
    pm = obs_p.meta["process"]
    assert obs_p.x.shape[0] == 4
    assert pm["_effects_forecast_meta_by_key"]["latent"]["full_exact_mask"].shape[0] == 4
    assert pm["_calendar_exempt_cov_mask_by_key"]["covariates"].shape[0] == 4
    assert pm["_covariate_driver_meta_by_key"]["covariates"]["driver_family_ids"].shape[0] == 4
    assert pm["_covariate_roles_by_key"]["covariates"]["role_ids"].shape[0] == 4
    assert pm["_covariate_link_state_by_key"]["covariates"]["exact_mask"].shape[0] == 4

    # M44: offset-sensitive 0.1 fallback threshold at fp32 1e6 and fp64 9e14
    for base, dt in ((1e6, torch.float32), (9e14, torch.float64)):
        vals = torch.full((1, 1, 32), base, dtype=dt)
        vals[:, :, :6] = base + 0.25
        _, sc_m = _compute_prefix_driver_stats(
            vals, is_binary=torch.zeros((1, 1), dtype=torch.bool),
            history_len=32, avail_mask=torch.ones((1, 1, 32), dtype=torch.bool),
        )
        _, sc_u = _compute_prefix_driver_stats(
            vals, is_binary=torch.zeros((1, 1), dtype=torch.bool),
            history_len=32, avail_mask=None,
        )
        assert float(sc_m[0, 0].item()) == 1.0
        assert float(sc_u[0, 0].item()) == 1.0

    # L34: CalendarCovariateMergeNode ignores stale link_state after Identity rename
    st_l34 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(4), rng=torch.Generator().manual_seed(1543)
    )
    st_l34 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("confounded_proxy",),
        out_key="la", contract_out_key="la_c", emit_role_label=True,
    )(st_l34, rng=torch.Generator().manual_seed(1544))
    st_l34 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=1, families=("gauss",),
        out_key="gb", contract_out_key="gb_c",
    )(st_l34, rng=torch.Generator().manual_seed(1545))
    st_l34 = IdentityCouplingNode(in_key="gb", out_key="dd", contract_key="gb_c")(
        st_l34, rng=torch.Generator().manual_seed(1546)
    )
    st_l34.data["dd_c"] = st_l34.data["gb_c"]
    st_l34 = CalendarCovariateMergeNode(covariate_key="dd", covariate_contract_key="dd_c")(
        st_l34, rng=torch.Generator().manual_seed(1547)
    )
    assert st_l34.y["covariate_roles"][0, 0].item() == 0

    # L36: explicit X1/X3 lead=0 controls pass cleanly
    st_x1_0 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1306)
    )
    st_x1_0 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, known_future_prob=1.0,
        out_key="da", contract_out_key="da_c",
    )(st_x1_0, rng=torch.Generator().manual_seed(1307))
    st_x1_t2 = SpectralGPNode(seq_len=64, history_len=32, channels=4, out_key="t2")(
        _empty_state(8), rng=torch.Generator().manual_seed(1308)
    )
    st_x1_0.data["t2"] = st_x1_t2.data["t2"]
    st_x1_0 = CovariateEffectsNode(
        history_len=32, max_lag=4, target_key="latent", covariate_key="da",
        covariate_contract_key="da_c", out_key="latent", enable_lead=False,
    )(st_x1_0, rng=torch.Generator().manual_seed(1309))
    st_x1_0 = CovariateEffectsNode(
        history_len=32, max_lag=4, target_key="t2", target_contract_key=None,
        covariate_key="latent", covariate_contract_key="channel_contract",
        out_key="t2", enable_lead=False,
    )(st_x1_0, rng=torch.Generator().manual_seed(1310))
    PostCouplingRolePlanner(seq_len=64, history_len=32, in_key="t2", out_key="t2")(
        st_x1_0, rng=torch.Generator().manual_seed(1311)
    )
    # Claude Low 1: SCM(latent -> x) does not carry calendar exemptions onto coupled output
    st_l1c = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(1548)
    )
    st_l1c = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_l1c, rng=torch.Generator().manual_seed(1549)
    )
    st_l1c = CalendarCovariateMergeNode()(st_l1c, rng=torch.Generator().manual_seed(1550))
    st_l1c = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
        st_l1c, rng=torch.Generator().manual_seed(1551)
    )
    st_l1c = CausalLaggedSCMNode(
        history_len=32, num_hops=1, max_lag=2, in_key="latent", out_key="coupled_x", contract_key="channel_contract"
    )(st_l1c, rng=torch.Generator().manual_seed(1552))
    assert "coupled_x" not in st_l1c.meta.get("_effects_forecast_meta_by_key", {})


def test_r13_round14_switch_packed_inplace_cal_label_and_std() -> None:
    from aiono.core.pipeline import SynthPipeline
    from aiono.datasets.pool import SuperBatchPool
    from aiono.processes.calendar import CalendarCovariateMergeNode, CalendarProfileNode
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
        _compute_prefix_driver_stats,
    )
    from aiono.processes.graph import PackedMixtureNode, Parallel, ProcessGraph, ProcessNode, Scope, Seq, Switch
    from aiono.views import DenseLatentView

    # Seat 1 M1 / M45 / Claude M3: Switch stamps legacy mask owners (calendar and non-calendar)
    st_sw1 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1601)
    )
    st_sw1.y["sel"] = torch.zeros((16,), dtype=torch.int64)
    st_sw1 = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_sw1, rng=torch.Generator().manual_seed(1602)
    )
    st_sw1 = CalendarCovariateMergeNode()(st_sw1, rng=torch.Generator().manual_seed(1603))
    st_sw1 = Switch(
        label_key="sel",
        cases={
            0: CovariateEffectsNode(
                history_len=32, max_lag=4, out_key="msw", contract_out_key="msw_c", enable_lead=False
            ),
        },
    )(st_sw1, rng=torch.Generator().manual_seed(1604))
    assert st_sw1.meta.get("_covariate_exempt_always_mask_out_key") == "msw"
    assert st_sw1.meta.get("_covariate_exact_mask_out_key") == "msw"
    st_sw1 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=7, families=("gauss",), known_future_prob=1.0,
        out_key="gb7", contract_out_key="gb7_c",
    )(st_sw1, rng=torch.Generator().manual_seed(1605))
    pre_gb7 = st_sw1.data["gb7"].clone()
    st_sw1_fc = CovariateForecastNode(in_key="gb7", contract_key="gb7_c", out_key="gb7_fc", keep_exact_families=())(
        st_sw1, rng=torch.Generator().manual_seed(1606)
    )
    assert bool((st_sw1_fc.data["gb7_fc"][:, :, 32:] != pre_gb7[:, :, 32:]).any(dim=2).all().item())

    # Without calendar merge: Switch -> unrelated 4ch gauss driver with default keep_exact_families raises
    st_sw2 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1607)
    )
    st_sw2.y["sel"] = torch.zeros((8,), dtype=torch.int64)
    st_sw2 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
    )(st_sw2, rng=torch.Generator().manual_seed(1608))
    st_sw2 = Switch(
        label_key="sel",
        cases={
            0: CovariateEffectsNode(
                history_len=32, max_lag=4, out_key="msw2", contract_out_key="msw2_c", enable_lead=False
            ),
        },
    )(st_sw2, rng=torch.Generator().manual_seed(1609))
    st_sw2 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=4, families=("gauss",), known_future_prob=1.0,
        out_key="gb4", contract_out_key="gb4_c",
    )(st_sw2, rng=torch.Generator().manual_seed(1610))
    pre_gb4 = st_sw2.data["gb4"].clone()
    st_sw2_fc = CovariateForecastNode(in_key="gb4", contract_key="gb4_c", out_key="gb4_fc")(
        st_sw2, rng=torch.Generator().manual_seed(1611)
    )
    assert bool((st_sw2_fc.data["gb4_fc"][:, :, 32:] != pre_gb4[:, :, 32:]).any(dim=2).all().item())
    st_sw2.data["ext4"] = st_sw2.data["gb4"].clone()
    st_sw2.data["ext4_c"] = st_sw2.data["gb4_c"]
    with pytest.raises(ValueError, match="no matching driver-family metadata"):
        CovariateForecastNode(in_key="ext4", contract_key="ext4_c", out_key="ext4_fc")(
            st_sw2, rng=torch.Generator().manual_seed(1611)
        )

    # Claude Low 2 / M45: mixed calendar and non-calendar Switch branches merge cleanly
    st_mix = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1612)
    )
    st_mix.y["sel"] = torch.arange(16) % 2
    st_mix = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",), emit_role_label=False)(
        st_mix, rng=torch.Generator().manual_seed(1613)
    )
    st_mix = CalendarCovariateMergeNode()(st_mix, rng=torch.Generator().manual_seed(1614))
    st_mix = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=5, families=("gauss",), known_future_prob=1.0,
        out_key="g5", contract_out_key="g5_c",
    )(st_mix, rng=torch.Generator().manual_seed(1615))
    st_mix = Switch(
        label_key="sel",
        cases={
            0: CovariateEffectsNode(
                history_len=32, max_lag=4, out_key="mm", contract_out_key="mm_c", enable_lead=False
            ),
            1: CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="g5", covariate_contract_key="g5_c",
                out_key="mm", contract_out_key="mm_c", enable_lead=False,
            ),
        },
    )(st_mix, rng=torch.Generator().manual_seed(1616))
    pre_mix = st_mix.data["mm"].clone()
    st_mix_fc = CovariateForecastNode(in_key="mm", contract_key="mm_c", out_key="mm_fc", keep_exact_families=())(
        st_mix, rng=torch.Generator().manual_seed(1617)
    )
    sel_mix = st_mix.y["sel"]
    # Case 0 rows keep continuous calendar channels [3, 4, 5] exact; case 1 rows noise all 5 gauss channels [2..6]
    assert torch.equal(st_mix_fc.data["mm_fc"][sel_mix == 0, 3:6, :], pre_mix[sel_mix == 0, 3:6, :])
    assert bool((st_mix_fc.data["mm_fc"][sel_mix == 1, 2:, 32:] != pre_mix[sel_mix == 1, 2:, 32:]).any(dim=2).all().item())

    # M46: Packed identity overwrite of calendar effects by gauss drivers evicts stale exemptions;
    # discarded packed effects output never leaks unowned always_exempt into unrelated 7ch forecast.
    st_pk46 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1618)
    )
    st_pk46 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
        out_key="cal2", contract_out_key="cal2_c",
    )(st_pk46, rng=torch.Generator().manual_seed(1619))
    st_pk46 = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="cal2", covariate_contract_key="cal2_c",
        out_key="m46", contract_out_key="m46_c", enable_lead=False,
    )(st_pk46, rng=torch.Generator().manual_seed(1620))
    st_pk46 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=4, families=("gauss",), known_future_prob=1.0,
        out_key="g4p", contract_out_key="g4p_c",
    )(st_pk46, rng=torch.Generator().manual_seed(1621))

    class _IdRename(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="g4p", out_key="m46", contract_key="g4p_c")(state, rng=rng)
            s.data["m46_c"] = s.data["g4p_c"]
            return s

    st_pk46 = PackedMixtureNode(
        families={"r": _IdRename()}, output_keys={"m46", "m46_c"}, family_key="fpk46",
    )(st_pk46, rng=torch.Generator().manual_seed(1622))
    assert "m46" not in st_pk46.meta.get("_effects_forecast_meta_by_key", {})
    pre_m46 = st_pk46.data["m46"].clone()
    st_pk46_fc = CovariateForecastNode(in_key="m46", contract_key="m46_c", out_key="m46_fc", keep_exact_families=())(
        st_pk46, rng=torch.Generator().manual_seed(1623)
    )
    assert bool((st_pk46_fc.data["m46_fc"][:, :, 32:] != pre_m46[:, :, 32:]).any(dim=2).all().item())

    st_disc = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1624)
    )
    st_disc = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_disc, rng=torch.Generator().manual_seed(1625)
    )
    st_disc = CalendarCovariateMergeNode()(st_disc, rng=torch.Generator().manual_seed(1626))
    st_disc = PackedMixtureNode(
        families={
            "d": Seq([
                CovariateEffectsNode(
                    history_len=32, max_lag=4, out_key="discarded", contract_out_key="discarded_c", enable_lead=False
                ),
                CovariateDriversNode(
                    seq_len=64, history_len=32, num_covariates=7, families=("gauss",), known_future_prob=1.0,
                    out_key="kept7", contract_out_key="kept7_c",
                ),
            ])
        },
        output_keys={"kept7", "kept7_c"},
        family_key="fdisc",
    )(st_disc, rng=torch.Generator().manual_seed(1627))
    pre_d7 = st_disc.data["kept7"].clone()
    st_disc_fc = CovariateForecastNode(in_key="kept7", contract_key="kept7_c", out_key="kept7_fc", keep_exact_families=())(
        st_disc, rng=torch.Generator().manual_seed(1628)
    )
    assert bool((st_disc_fc.data["kept7_fc"][:, :, 32:] != pre_d7[:, :, 32:]).any(dim=2).all().item())

    # M47 / Claude Low 1: in-place SCM evicts exactness & two-pass Forecast never restores noised cols
    st_ip = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1629)
    )
    st_ip = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_ip, rng=torch.Generator().manual_seed(1630)
    )
    st_ip = CalendarCovariateMergeNode()(st_ip, rng=torch.Generator().manual_seed(1631))
    st_ip = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
        st_ip, rng=torch.Generator().manual_seed(1632)
    )
    st_ip = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0)(
        st_ip, rng=torch.Generator().manual_seed(1633)
    )
    assert "latent" not in st_ip.meta.get("_effects_forecast_meta_by_key", {})
    assert st_ip.meta.get("_covariate_exempt_always_mask_out_key") == "__stale__"

    st_2p = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1634)
    )
    st_2p = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="gd2", contract_out_key="gd2_c",
    )(st_2p, rng=torch.Generator().manual_seed(1635))
    st_2p = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="gd2", covariate_contract_key="gd2_c",
        out_key="m2p", contract_out_key="m2p_c", enable_lead=False,
    )(st_2p, rng=torch.Generator().manual_seed(1636))
    st_2p = CovariateForecastNode(in_key="m2p", contract_key="m2p_c", out_key="m2p_f1", keep_exact_families=())(
        st_2p, rng=torch.Generator().manual_seed(1637)
    )
    pre_f1 = st_2p.data["m2p_f1"].clone()
    st_2p_f2 = CovariateForecastNode(
        in_key="m2p_f1", contract_key="m2p_c", out_key="m2p_f2", keep_exact_families=("gauss",)
    )(st_2p, rng=torch.Generator().manual_seed(1638))
    assert bool((st_2p_f2.data["m2p_f2"][:, 2:, 32:] != pre_f1[:, 2:, 32:]).any(dim=2).all().item())

    # M48: CalendarCovariateMergeNode ignores stale keyed metadata after identity overwrite of linked proxy key
    st_m48 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(1639)
    )
    st_m48 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("confounded_proxy",),
        out_key="covk", contract_out_key="covk_c", emit_role_label=True,
    )(st_m48, rng=torch.Generator().manual_seed(1640))
    st_m48 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=1, families=("gauss",),
        out_key="raw1", contract_out_key="raw1_c",
    )(st_m48, rng=torch.Generator().manual_seed(1641))
    st_m48 = IdentityCouplingNode(in_key="raw1", out_key="covk", contract_key="raw1_c")(
        st_m48, rng=torch.Generator().manual_seed(1642)
    )
    st_m48.data["covk_c"] = st_m48.data["raw1_c"]
    st_m48 = CalendarCovariateMergeNode(covariate_key="covk", covariate_contract_key="covk_c")(
        st_m48, rng=torch.Generator().manual_seed(1643)
    )
    assert st_m48.y["covariate_roles"].shape == (8, st_m48.data["covk"].shape[1])
    assert int(st_m48.y["covariate_roles"][0, 0].item()) == 0

    # M49: chained effects preserves always_exempt even when covariate key previously had None calendar entry
    st_m49 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1644)
    )
    st_m49 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",),
        out_key="reuse", contract_out_key="reuse_c",
    )(st_m49, rng=torch.Generator().manual_seed(1645))
    st_m49 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver",), out_key="l49", contract_out_key="l49_c"
    )(st_m49, rng=torch.Generator().manual_seed(1646))
    st_m49 = CalendarCovariateMergeNode(covariate_key="l49", covariate_contract_key="l49_c")(
        st_m49, rng=torch.Generator().manual_seed(1647)
    )
    st_m49 = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="l49", covariate_contract_key="l49_c",
        out_key="reuse", contract_out_key="reuse_c", enable_lead=False,
    )(st_m49, rng=torch.Generator().manual_seed(1648))
    st_m49 = SpectralGPNode(seq_len=64, history_len=32, channels=2, out_key="t49")(
        st_m49, rng=torch.Generator().manual_seed(1649)
    )
    st_m49 = CovariateEffectsNode(
        history_len=32, max_lag=4, target_key="t49", target_contract_key=None,
        covariate_key="reuse", covariate_contract_key="reuse_c",
        out_key="out49", contract_out_key="out49_c", enable_lead=False,
    )(st_m49, rng=torch.Generator().manual_seed(1650))
    pre_49 = st_m49.data["out49"].clone()
    st_49_fc = CovariateForecastNode(in_key="out49", contract_key="out49_c", out_key="out49_fc", keep_exact_families=())(
        st_m49, rng=torch.Generator().manual_seed(1651)
    )
    # 2 tgt + 2 inner tgt + 1 gen + 3 continuous cal [5,6,7] + 1 hol [8]
    assert torch.equal(st_49_fc.data["out49_fc"][:, 5:8, :], pre_49[:, 5:8, :])

    # M50: batch-size-invariant prefix scale near 0.1 threshold
    scales_u, scales_m = [], []
    for bsz in (1, 2, 16):
        p = torch.tensor([100.2] * 4 + [100.0] * 4, dtype=torch.float64).expand(bsz, 1, 8).clone()
        is_b = torch.zeros((bsz, 1), dtype=torch.bool)
        _, su = _compute_prefix_driver_stats(p, is_binary=is_b, history_len=8, avail_mask=None)
        _, sm = _compute_prefix_driver_stats(
            p, is_binary=is_b, history_len=8, avail_mask=torch.ones((bsz, 1, 8), dtype=torch.bool)
        )
        scales_u.append(float(su[0, 0].item()))
        scales_m.append(float(sm[0, 0].item()))
    import math

    assert math.isclose(scales_u[0], scales_u[1], rel_tol=1e-12, abs_tol=0.0)
    assert math.isclose(scales_u[1], scales_u[2], rel_tol=1e-12, abs_tol=0.0)
    assert math.isclose(scales_m[0], scales_m[1], rel_tol=1e-12, abs_tol=0.0)
    assert math.isclose(scales_m[1], scales_m[2], rel_tol=1e-12, abs_tol=0.0)

    # Claude M1: branch-created Linked A -> Linked B -> effects(A) yields label 0 inside Scope, Parallel, Packed
    branch_seq = Seq([
        SpectralGPNode(seq_len=64, history_len=32, channels=2),
        LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",), out_key="la", contract_out_key="la_c", emit_role_label=True),
        LinkedDriversNode(seq_len=64, history_len=32, roles=("confounded_proxy",), out_key="lb", contract_out_key="lb_c", emit_role_label=True),
        CovariateEffectsNode(history_len=32, max_lag=4, covariate_key="la", covariate_contract_key="la_c", enable_lead=False),
    ])
    out_sc = Scope(prefix="cm1", op=branch_seq)(_empty_state(8), rng=torch.Generator().manual_seed(1652))
    assert int(out_sc.y["cm1.covariate_roles"][0, 0].item()) == 0
    out_pa = Parallel(branches={"p": branch_seq})(_empty_state(8), rng=torch.Generator().manual_seed(1653))
    assert int(out_pa.y["p.covariate_roles"][0, 0].item()) == 0
    out_pk = PackedMixtureNode(
        families={"f": branch_seq}, output_keys={"latent", "channel_contract"}, family_key="fcm1"
    )(_empty_state(8), rng=torch.Generator().manual_seed(1654))
    assert int(out_pk.y["covariate_roles"][0, 0].item()) == 0

    # Claude M2: calendar merge -> Switch / Packed rename(covariates -> cov2) -> effects(cov2) -> Forecast(())
    st_cm2 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1655)
    )
    st_cm2.y["sel"] = torch.zeros((16,), dtype=torch.int64)
    st_cm2 = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_cm2, rng=torch.Generator().manual_seed(1656)
    )
    st_cm2 = CalendarCovariateMergeNode()(st_cm2, rng=torch.Generator().manual_seed(1657))

    class _RenCov(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="covariates", out_key="cov2", contract_key="covariate_contract")(state, rng=rng)
            s.data["cov2_c"] = s.data["covariate_contract"]
            return s

    for wrap_mode in ("switch", "packed"):
        if wrap_mode == "switch":
            st_r = Switch(label_key="sel", cases={0: _RenCov()})(st_cm2, rng=torch.Generator().manual_seed(1658))
        else:
            st_r = PackedMixtureNode(
                families={"r": _RenCov()}, output_keys={"cov2", "cov2_c"}, family_key="fcm2"
            )(st_cm2, rng=torch.Generator().manual_seed(1658))
        st_r = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="cov2", covariate_contract_key="cov2_c",
            out_key="eff2", contract_out_key="eff2_c", enable_lead=False,
        )(st_r, rng=torch.Generator().manual_seed(1659))
        pre_r = st_r.data["eff2"].clone()
        st_r_fc = CovariateForecastNode(in_key="eff2", contract_key="eff2_c", out_key="eff2_fc", keep_exact_families=())(
            st_r, rng=torch.Generator().manual_seed(1660)
        )
        assert torch.equal(st_r_fc.data["eff2_fc"][:, 3:6, :], pre_r[:, 3:6, :])

    # L37: Switch preserves inherited fx_meta metadata (source_tokens & link_state) and unifies vocabularies
    st_l37 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(1661)
    )
    st_l37.y["sel"] = torch.zeros((8,), dtype=torch.int64)
    st_l37 = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_l37, rng=torch.Generator().manual_seed(1662)
    )
    st_l37 = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
        st_l37, rng=torch.Generator().manual_seed(1663)
    )
    orig_fx = st_l37.meta["_effects_forecast_meta_by_key"]["latent"]
    st_l37 = Switch(
        label_key="sel",
        cases={0: SpectralGPNode(seq_len=64, history_len=32, channels=1, out_key="unrel", contract_out_key="unrel_c")},
    )(st_l37, rng=torch.Generator().manual_seed(1664))
    after_fx = st_l37.meta["_effects_forecast_meta_by_key"]["latent"]
    assert after_fx.get("source_tokens") == orig_fx.get("source_tokens")
    assert after_fx.get("link_state") is not None

    # L38: SuperBatchPool retires per-key uncoupled_calendar_channels
    pg_l38 = ProcessGraph(
        name="pool_l38",
        outputs={"latent", "channel_contract"},
        graph=[
            CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h"),
            LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",)),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False),
        ],
    )
    pool_l38 = SuperBatchPool(
        pipeline=SynthPipeline(process=pg_l38, views={"v": DenseLatentView()}),
        batch_size=4,
        pool_steps=4,
        device=torch.device("cpu"),
        seed=1665,
        max_batches=2,
    )
    obs_l38 = next(iter(pool_l38))["v"]
    assert "uncoupled_calendar_channels" not in obs_l38.meta["process"]["_covariate_roles_by_key"]["covariates"]

    # L39: explicit true X3 zero-lead controls (effects(latent, da) -> comb; effects(da, comb) -> da_out)
    for use_el, lp in ((False, 0.0), (True, 0.0)):
        st_x3 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
            _empty_state(8), rng=torch.Generator().manual_seed(1666)
        )
        st_x3 = CovariateDriversNode(
            seq_len=64, history_len=32, num_covariates=2, known_future_prob=1.0,
            out_key="da", contract_out_key="da_c",
        )(st_x3, rng=torch.Generator().manual_seed(1667))
        st_x3 = CovariateEffectsNode(
            history_len=32, max_lag=4, target_key="latent",
            covariate_key="da", covariate_contract_key="da_c",
            out_key="comb", contract_out_key="comb_c", enable_lead=False,
        )(st_x3, rng=torch.Generator().manual_seed(1669))
        st_x3 = CovariateEffectsNode(
            history_len=32, max_lag=4, target_key="da", target_contract_key="da_c",
            covariate_key="comb", covariate_contract_key="comb_c",
            out_key="da_out", contract_out_key="da_out_c", enable_lead=use_el, lead_prob=lp,
        )(st_x3, rng=torch.Generator().manual_seed(1670))
        PostCouplingRolePlanner(seq_len=64, history_len=32, in_key="da_out", contract_key="da_out_c", out_key="da_out")(
            st_x3, rng=torch.Generator().manual_seed(1671)
        )


def test_r14_round15_calendar_interventions_packed_tombstones_and_noised() -> None:
    from aiono.core.pipeline import SynthPipeline
    from aiono.core.types import ChannelContract, InterventionSpec
    from aiono.datasets.pool import SuperBatchPool
    from aiono.processes.calendar import CalendarCovariateMergeNode, CalendarProfileNode
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode, VariableChannelCountNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
    )
    from aiono.processes.graph import PackedMixtureNode, Parallel, ProcessGraph, ProcessNode, Scope, Seq, Switch
    from aiono.views import DenseLatentView

    # H1: calendar rename through Switch and Packed preserves genuine_indices and do(calendar) prohibition
    st_h1 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1701)
    )
    st_h1.y["sel"] = torch.zeros((16,), dtype=torch.int64)
    st_h1 = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_h1, rng=torch.Generator().manual_seed(1702)
    )
    st_h1 = CalendarCovariateMergeNode()(st_h1, rng=torch.Generator().manual_seed(1703))

    class _RenH1(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="covariates", out_key="cov2", contract_key="covariate_contract")(state, rng=rng)
            s.data["cov2_c"] = s.data["covariate_contract"]
            return s

    iv_cal = (InterventionSpec(target_channel=3, mode="zero"),)
    for mode in ("switch", "packed"):
        if mode == "switch":
            st_r = Switch(label_key="sel", cases={0: _RenH1()})(st_h1, rng=torch.Generator().manual_seed(1704))
        else:
            st_r = PackedMixtureNode(families={"r": _RenH1()}, output_keys={"cov2", "cov2_c"}, family_key="fh1")(
                st_h1, rng=torch.Generator().manual_seed(1704)
            )
        st_eff = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="cov2", covariate_contract_key="cov2_c",
            out_key="eff_h1", contract_out_key="eff_h1_c", enable_lead=False,
        )(st_r, rng=torch.Generator().manual_seed(1705))
        assert st_eff.meta["covariate_effects"]["genuine_indices"] == [0]
        st_iv = ProcessState(
            batch_size=st_r.batch_size, device=st_r.device, data=dict(st_r.data),
            y=dict(st_r.y), meta=dict(st_r.meta), interventions=iv_cal,
        )
        with pytest.raises(ValueError, match="do\\(calendar_channel=1\\)"):
            CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="cov2", covariate_contract_key="cov2_c",
                out_key="eff_h1", contract_out_key="eff_h1_c", enable_lead=False,
            )(st_iv, rng=torch.Generator().manual_seed(1705))

    # Codex M1 / Claude M2: Packed(effects -> k) tombstones stale link_state, driver_meta, roles & cal mask
    st_pm1 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1706)
    )
    st_pm1 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "confounded_proxy", "genuine_driver"),
        out_key="pk", contract_out_key="pk_c", emit_role_label=False,
    )(st_pm1, rng=torch.Generator().manual_seed(1707))
    st_pm1 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=1, families=("gauss",),
        out_key="gd1", contract_out_key="gd1_c",
    )(st_pm1, rng=torch.Generator().manual_seed(1708))
    st_pm1 = PackedMixtureNode(
        families={
            "e": CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="gd1", covariate_contract_key="gd1_c",
                out_key="pk", contract_out_key="pk_c", enable_lead=False,
            )
        },
        output_keys={"pk", "pk_c"},
        family_key="fpm1",
    )(st_pm1, rng=torch.Generator().manual_seed(1709))
    st_pm1_t = SpectralGPNode(seq_len=64, history_len=32, channels=2, out_key="t_pm1")(
        st_pm1, rng=torch.Generator().manual_seed(1710)
    )
    st_pm1_out = CovariateEffectsNode(
        history_len=32, max_lag=4, target_key="t_pm1", target_contract_key=None,
        covariate_key="pk", covariate_contract_key="pk_c",
        out_key="pm1_o", contract_out_key="pm1_c", enable_lead=False,
    )(st_pm1_t, rng=torch.Generator().manual_seed(1711))
    assert st_pm1_out.meta["covariate_effects"]["genuine_indices"] == [0, 1, 2]

    # Codex M1 cal overwrite -> Forecast(()) noises both gauss channels
    st_pmc = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1712)
    )
    st_pmc = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver",), out_key="kc", contract_out_key="kc_c", emit_role_label=False
    )(
        st_pmc, rng=torch.Generator().manual_seed(1713)
    )
    st_pmc = CalendarCovariateMergeNode(covariate_key="kc", covariate_contract_key="kc_c")(
        st_pmc, rng=torch.Generator().manual_seed(1714)
    )
    st_pmc = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=3, families=("gauss",), known_future_prob=1.0,
        out_key="g3", contract_out_key="g3_c",
    )(st_pmc, rng=torch.Generator().manual_seed(1715))
    st_pmc = PackedMixtureNode(
        families={
            "e": CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="g3", covariate_contract_key="g3_c",
                out_key="kc", contract_out_key="kc_c", enable_lead=False,
            )
        },
        output_keys={"kc", "kc_c"},
        family_key="fpmc",
    )(st_pmc, rng=torch.Generator().manual_seed(1716))
    pre_pmc = st_pmc.data["kc"].clone()
    st_pmc_fc = CovariateForecastNode(in_key="kc", contract_key="kc_c", out_key="kc_fc", keep_exact_families=())(
        st_pmc, rng=torch.Generator().manual_seed(1717)
    )
    assert bool((st_pmc_fc.data["kc_fc"][:, 2:, 32:] != pre_pmc[:, 2:, 32:]).any(dim=2).all().item())

    # Codex M2 / Seat 1 L1 / Claude L1: forecast_noised_mask preserved across Switch, Packed & standalone
    st_fn = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1718)
    )
    st_fn.y["sel"] = torch.zeros((16,), dtype=torch.int64)
    st_fn = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="df", contract_out_key="df_c",
    )(st_fn, rng=torch.Generator().manual_seed(1719))
    # Standalone two-pass
    st_fn_s1 = CovariateForecastNode(in_key="df", contract_key="df_c", out_key="df1", keep_exact_families=())(
        st_fn, rng=torch.Generator().manual_seed(1720)
    )
    pre_df1 = st_fn_s1.data["df1"].clone()
    st_fn_s2 = CovariateForecastNode(in_key="df1", contract_key="df_c", out_key="df2", keep_exact_families=("gauss",))(
        st_fn_s1, rng=torch.Generator().manual_seed(1721)
    )
    assert bool((st_fn_s2.data["df2"][:, :, 32:] != pre_df1[:, :, 32:]).any(dim=2).all().item())
    # Wrapped Switch and Packed two-pass
    eff_fn = Seq([
        CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="df", covariate_contract_key="df_c",
            out_key="efn", contract_out_key="efn_c", enable_lead=False,
        ),
        CovariateForecastNode(in_key="efn", contract_key="efn_c", out_key="efn1", keep_exact_families=()),
    ])
    for mode in ("switch", "packed"):
        if mode == "switch":
            st_w = Switch(label_key="sel", cases={0: eff_fn})(st_fn, rng=torch.Generator().manual_seed(1722))
        else:
            st_w = PackedMixtureNode(families={"f": eff_fn}, output_keys={"efn1", "efn_c"}, family_key="ffn")(
                st_fn, rng=torch.Generator().manual_seed(1722)
            )
        pre_w = st_w.data["efn1"].clone()
        st_w2 = CovariateForecastNode(in_key="efn1", contract_key="efn_c", out_key="efn2", keep_exact_families=("gauss",))(
            st_w, rng=torch.Generator().manual_seed(1723)
        )
        assert bool((st_w2.data["efn2"][:, 2:, 32:] != pre_w[:, 2:, 32:]).any(dim=2).all().item())

    # Codex M3: standalone SCM evicts driver exactness
    st_m3 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
        out_key="sc", contract_out_key="sc_c",
    )(_empty_state(8), rng=torch.Generator().manual_seed(1724))
    st_m3 = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0, in_key="sc", out_key="sc", contract_key="sc_c")(
        st_m3, rng=torch.Generator().manual_seed(1725)
    )
    with pytest.raises(ValueError, match="no matching driver-family metadata"):
        CovariateForecastNode(in_key="sc", contract_key="sc_c", out_key="sc_fc")(
            st_m3, rng=torch.Generator().manual_seed(1726)
        )

    # Codex M4 & Claude L3: calendar merge mints source_id and labels unknown non-calendar channels
    st_m4 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(1727)
    )
    st_m4.data["un"] = torch.randn((8, 1, 96), generator=torch.Generator().manual_seed(1728))
    st_m4.data["un_c"] = ChannelContract.default_univariate(batch_size=8, channels=1, seq_len=96, device=torch.device("cpu"))
    st_m4 = CalendarCovariateMergeNode(covariate_key="un", covariate_contract_key="un_c")(
        st_m4, rng=torch.Generator().manual_seed(1729)
    )
    assert "source_id" in st_m4.meta["_covariate_link_state_by_key"]["un"]
    assert st_m4.meta["_covariate_driver_meta_by_key"]["un"]["driver_family_names"][0] == "unknown"

    # Codex M5 / Claude M1: VariableChannelCountNode keeps calendar exemptions
    st_vcc = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1730)
    )
    st_vcc = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_vcc, rng=torch.Generator().manual_seed(1731)
    )
    st_vcc = CalendarCovariateMergeNode()(st_vcc, rng=torch.Generator().manual_seed(1732))
    st_vcc = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
        st_vcc, rng=torch.Generator().manual_seed(1733)
    )
    st_vcc = VariableChannelCountNode(min_channels=7, max_channels=7)(
        st_vcc, rng=torch.Generator().manual_seed(1734)
    )
    pre_vcc = st_vcc.data["latent"].clone()
    st_vcc_fc = CovariateForecastNode(keep_exact_families=())(st_vcc, rng=torch.Generator().manual_seed(1735))
    assert torch.equal(st_vcc_fc.data["latent"][:, 3:6, :], pre_vcc[:, 3:6, :])
    st_vcc_fc_def = CovariateForecastNode()(st_vcc, rng=torch.Generator().manual_seed(1735))
    assert torch.equal(st_vcc_fc_def.data["latent"][:, 3:6, :], pre_vcc[:, 3:6, :])

    # Claude M3: Packed effects whose covariates have no role label raises on parent-owned y["covariate_roles"]
    st_cm3 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1736)
    )
    st_cm3 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=1, families=("gauss",), out_key="ua", contract_out_key="ua_c"
    )(st_cm3, rng=torch.Generator().manual_seed(1737))
    st_cm3 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("confounded_proxy",), out_key="ub", contract_out_key="ub_c", emit_role_label=True
    )(st_cm3, rng=torch.Generator().manual_seed(1738))
    with pytest.raises(ValueError, match="parent-owned y\\['covariate_roles'\\]"):
        PackedMixtureNode(
            families={"e": CovariateEffectsNode(history_len=32, max_lag=4, covariate_key="ua", covariate_contract_key="ua_c", enable_lead=False)},
            output_keys={"latent", "channel_contract"},
            family_key="fcm3",
        )(st_cm3, rng=torch.Generator().manual_seed(1739))

    # Codex L1: nested Scope inside Switch preserves inherited fx_meta and allows mixed cal/non-cal
    st_l1 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(1740)
    )
    st_l1.y["sel"] = torch.zeros((8,), dtype=torch.int64)
    st_l1 = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_l1, rng=torch.Generator().manual_seed(1741)
    )
    st_l1 = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
        st_l1, rng=torch.Generator().manual_seed(1742)
    )
    orig_l1 = st_l1.meta["_effects_forecast_meta_by_key"]["latent"]
    st_l1 = Switch(
        label_key="sel",
        cases={0: Scope(prefix="ns", op=SpectralGPNode(seq_len=64, history_len=32, channels=1, out_key="u", contract_out_key="u_c"))},
    )(st_l1, rng=torch.Generator().manual_seed(1743))
    assert st_l1.meta["_effects_forecast_meta_by_key"]["latent"].get("source_tokens") == orig_l1.get("source_tokens")
    assert st_l1.meta["_effects_forecast_meta_by_key"]["latent"].get("link_state") is not None

    # Codex L2 / Claude L2: packed family_meta[*].covariate_roles retires uncoupled_calendar_channels on slice
    pg_l2 = ProcessGraph(
        name="pool_l2",
        outputs={"latent", "channel_contract"},
        graph=[
            PackedMixtureNode(
                families={
                    "cal": Seq([
                        CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h"),
                        LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",)),
                        CalendarCovariateMergeNode(),
                        CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False),
                    ]),
                },
                output_keys={"latent", "channel_contract"},
                family_key="fl2",
            )
        ],
    )
    pool_l2 = SuperBatchPool(
        pipeline=SynthPipeline(process=pg_l2, views={"v": DenseLatentView()}),
        batch_size=4, pool_steps=4, device=torch.device("cpu"), seed=1744, max_batches=2,
    )
    obs_l2 = next(iter(pool_l2))["v"]
    for pm_entry in obs_l2.meta["process"].get("packed_mixtures", {}).values():
        for fam_p in pm_entry.get("family_meta", {}).values():
            if isinstance(fam_p.get("covariate_roles"), dict):
                assert "uncoupled_calendar_channels" not in fam_p["covariate_roles"]

    # Claude L5: heterogeneous family vocab remap in Switch & Packed
    st_vr = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1745)
    )
    st_vr.y["sel"] = torch.arange(16) % 2
    st_vr = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="dg", contract_out_key="dg_c",
    )(st_vr, rng=torch.Generator().manual_seed(1746))
    st_vr = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
        out_key="dc", contract_out_key="dc_c",
    )(st_vr, rng=torch.Generator().manual_seed(1747))
    eg_vr = CovariateEffectsNode(history_len=32, max_lag=4, covariate_key="dg", covariate_contract_key="dg_c", out_key="ev", contract_out_key="ev_c", enable_lead=False)
    ec_vr = CovariateEffectsNode(history_len=32, max_lag=4, covariate_key="dc", covariate_contract_key="dc_c", out_key="ev", contract_out_key="ev_c", enable_lead=False)
    for mode in ("switch", "packed"):
        if mode == "switch":
            st_vrm = Switch(label_key="sel", cases={0: eg_vr, 1: ec_vr})(st_vr, rng=torch.Generator().manual_seed(1748))
            mask_c = st_vrm.y["sel"] == 1
        else:
            st_vrm = PackedMixtureNode(families={"g": eg_vr, "c": ec_vr}, weights=[0.5, 0.5], output_keys={"ev", "ev_c"}, family_key="fvr")(
                st_vr, rng=torch.Generator().manual_seed(1748)
            )
            mask_c = st_vrm.data["fvr"] == 1
        pre_vr = st_vrm.data["ev"].clone()
        st_vrf = CovariateForecastNode(in_key="ev", contract_key="ev_c", out_key="ev_fc", keep_exact_families=("calendar",))(
            st_vrm, rng=torch.Generator().manual_seed(1749)
        )
        assert torch.equal(st_vrf.data["ev_fc"][mask_c, 2:, :], pre_vr[mask_c, 2:, :])
        assert bool((st_vrf.data["ev_fc"][~mask_c, 2:, 32:] != pre_vr[~mask_c, 2:, 32:]).any(dim=2).all().item())


def test_r15_round16_x3_cal_lineage_decoy_roles_mixed_rows_and_packed_slice() -> None:
    from aiono.core.types import InterventionSpec
    from aiono.processes.calendar import CalendarCovariateMergeNode, CalendarProfileNode
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode, VariableChannelCountNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
    )
    from aiono.processes.graph import PackedMixtureNode, Parallel, ProcessNode, Scope, Seq, Switch

    # Codex H1 / Claude H2: CalendarMerge on X3 combined output preserves composite ancestry tokens
    st_x3c = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1801)
    )
    st_x3c = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, known_future_prob=1.0,
        out_key="da", contract_out_key="da_c",
    )(st_x3c, rng=torch.Generator().manual_seed(1802))
    st_x3c = CovariateEffectsNode(
        history_len=32, max_lag=4, target_key="latent",
        covariate_key="da", covariate_contract_key="da_c",
        out_key="comb", contract_out_key="comb_c", enable_lead=False,
    )(st_x3c, rng=torch.Generator().manual_seed(1803))
    toks_before = sorted(set(st_x3c.meta["_signal_source_tokens"]["comb"]))
    assert len(toks_before) >= 2
    st_x3c = CalendarCovariateMergeNode(covariate_key="comb", covariate_contract_key="comb_c")(
        st_x3c, rng=torch.Generator().manual_seed(1804)
    )
    assert sorted(set(st_x3c.meta["_signal_source_tokens"]["comb"])) == toks_before
    st_x3c = CovariateEffectsNode(
        history_len=32, max_lag=4, target_key="da", target_contract_key="da_c",
        covariate_key="comb", covariate_contract_key="comb_c",
        out_key="da_out", contract_out_key="da_out_c", enable_lead=True, lead_prob=1.0,
    )(st_x3c, rng=torch.Generator().manual_seed(1805))
    with pytest.raises(ValueError, match="leak-free"):
        PostCouplingRolePlanner(
            seq_len=64, history_len=32, in_key="da_out", contract_key="da_out_c", out_key="da_out"
        )(st_x3c, rng=torch.Generator().manual_seed(1806))

    # Claude H1 / Codex M2 / Seat 1 L1: 2-family Packed after Forecast (no crash & keeps noised mask)
    st_ph1 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1807)
    )
    st_ph1 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="dp", contract_out_key="dp_c",
    )(st_ph1, rng=torch.Generator().manual_seed(1808))
    st_ph1 = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="dp", covariate_contract_key="dp_c", enable_lead=False
    )(st_ph1, rng=torch.Generator().manual_seed(1809))
    st_ph1 = CovariateForecastNode(keep_exact_families=())(st_ph1, rng=torch.Generator().manual_seed(1810))
    st_ph1_v = PackedMixtureNode(
        families={
            "v": VariableChannelCountNode(min_channels=4, max_channels=4),
            "i": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract"),
        },
        weights=[0.5, 0.5],
        output_keys={"latent", "channel_contract"},
        family_key="fph1",
    )(st_ph1, rng=torch.Generator().manual_seed(1811))
    assert st_ph1_v.data["latent"].shape == (16, 4, 96)
    st_ph1_s = CovariateForecastNode(in_key="dp", contract_key="dp_c", out_key="dp1", keep_exact_families=())(
        st_ph1, rng=torch.Generator().manual_seed(1812)
    )
    pre_dp1 = st_ph1_s.data["dp1"].clone()
    st_ph1_s2 = PackedMixtureNode(
        families={
            "a": CovariateForecastNode(in_key="dp1", contract_key="dp_c", out_key="dp2", keep_exact_families=("gauss",)),
            "b": CovariateForecastNode(in_key="dp1", contract_key="dp_c", out_key="dp2", keep_exact_families=("gauss",)),
        },
        weights=[0.45, 0.55],
        output_keys={"dp2", "dp_c"},
        family_key="fph1b",
    )(st_ph1_s, rng=torch.Generator().manual_seed(1813))
    assert bool((st_ph1_s2.data["dp2"][:, :, 32:] != pre_dp1[:, :, 32:]).any(dim=2).all().item())

    # Claude H3: in-place SCM on covariates preserves structural roles and decoy/proxy non-descendance
    st_h3 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1814)
    )
    st_h3 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "confounded_proxy", "independent_decoy"),
        emit_role_label=True,
    )(st_h3, rng=torch.Generator().manual_seed(1815))
    st_h3 = CausalLaggedSCMNode(
        history_len=32, num_hops=1, max_lag=2, edge_prob=1.0, in_key="covariates", out_key="covariates", contract_key="covariate_contract"
    )(st_h3, rng=torch.Generator().manual_seed(1816))
    h3_data, h3_y, h3_meta = dict(st_h3.data), dict(st_h3.y), dict(st_h3.meta)
    st_h3_base = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
        st_h3, rng=torch.Generator().manual_seed(1817)
    )
    assert st_h3_base.meta["covariate_effects"]["genuine_indices"] == [0]
    assert "covariate_roles" in st_h3_base.y
    for iv_ch in (3, 4):  # proxy=2+1, decoy=2+2
        st_iv_h3 = ProcessState(
            batch_size=st_h3.batch_size, device=st_h3.device, data=dict(h3_data),
            y=dict(h3_y), meta=dict(h3_meta),
            interventions=(InterventionSpec(target_channel=iv_ch, mode="zero"),),
        )
        out_iv_h3 = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
            st_iv_h3, rng=torch.Generator().manual_seed(1817)
        )
        assert torch.equal(out_iv_h3.data["latent"][:, :2, :], st_h3_base.data["latent"][:, :2, :])

    # Codex H2 / Claude M2: wrapped calendar+decoy rename preserves genuine=[0] & do(decoy)=0 across all 4 wrappers
    st_h2 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1818)
    )
    st_h2.y["sel"] = torch.zeros((16,), dtype=torch.int64)
    st_h2 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy"), emit_role_label=False
    )(st_h2, rng=torch.Generator().manual_seed(1819))
    st_h2 = CalendarCovariateMergeNode()(st_h2, rng=torch.Generator().manual_seed(1820))

    class _RenH2(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="covariates", out_key="cov_h2", contract_key="covariate_contract")(state, rng=rng)
            s.data["cov_h2_c"] = s.data["covariate_contract"]
            return s

    for mode in ("switch", "packed", "scope", "parallel"):
        if mode == "switch":
            st_w = Switch(label_key="sel", cases={0: _RenH2()})(st_h2, rng=torch.Generator().manual_seed(1821))
            ck, ckc = "cov_h2", "cov_h2_c"
        elif mode == "packed":
            st_w = PackedMixtureNode(families={"r": _RenH2()}, output_keys={"cov_h2", "cov_h2_c"}, family_key="fh2")(
                st_h2, rng=torch.Generator().manual_seed(1821)
            )
            ck, ckc = "cov_h2", "cov_h2_c"
        elif mode == "scope":
            st_w = Scope(prefix="sh2", op=_RenH2())(st_h2, rng=torch.Generator().manual_seed(1821))
            ck, ckc = "sh2.cov_h2", "sh2.cov_h2_c"
        else:
            st_w = Parallel(branches={"ph2": _RenH2()})(st_h2, rng=torch.Generator().manual_seed(1821))
            ck, ckc = "ph2.cov_h2", "ph2.cov_h2_c"
        out_b = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key=ck, covariate_contract_key=ckc,
            out_key="eh2", contract_out_key="eh2_c", enable_lead=False,
        )(st_w, rng=torch.Generator().manual_seed(1822))
        assert out_b.meta["covariate_effects"]["genuine_indices"] == [0], mode
        st_iv_d = ProcessState(
            batch_size=st_w.batch_size, device=st_w.device, data=dict(st_w.data),
            y=dict(st_w.y), meta=dict(st_w.meta),
            interventions=(InterventionSpec(target_channel=3, mode="zero"),),  # decoy=2+1
        )
        out_d = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key=ck, covariate_contract_key=ckc,
            out_key="eh2", contract_out_key="eh2_c", enable_lead=False,
        )(st_iv_d, rng=torch.Generator().manual_seed(1822))
        assert torch.equal(out_d.data["eh2"][:, :2, :], out_b.data["eh2"][:, :2, :]), mode

    # Codex M1 / Claude M1: mixed calendar & 5ch gauss rows keep all 5 gauss indices in genuine_indices
    st_mx = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1823)
    )
    st_mx.y["sel"] = torch.arange(16) % 2
    st_mx = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",), emit_role_label=False)(
        st_mx, rng=torch.Generator().manual_seed(1824)
    )
    st_mx = CalendarCovariateMergeNode()(st_mx, rng=torch.Generator().manual_seed(1825))
    st_mx = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=5, families=("gauss",), known_future_prob=1.0,
        out_key="gm5", contract_out_key="gm5_c",
    )(st_mx, rng=torch.Generator().manual_seed(1826))

    class _PickCal(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="covariates", out_key="mx_cov", contract_key="covariate_contract")(state, rng=rng)
            s.data["mx_c"] = s.data["covariate_contract"]
            return s

    class _PickG5(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="gm5", out_key="mx_cov", contract_key="gm5_c")(state, rng=rng)
            s.data["mx_c"] = s.data["gm5_c"]
            return s

    for mode in ("switch", "packed"):
        if mode == "switch":
            st_m = Switch(label_key="sel", cases={0: _PickCal(), 1: _PickG5()})(st_mx, rng=torch.Generator().manual_seed(1827))
        else:
            st_m = PackedMixtureNode(families={"c": _PickCal(), "g": _PickG5()}, weights=[0.5, 0.5], output_keys={"mx_cov", "mx_c"}, family_key="fmx")(
                st_mx, rng=torch.Generator().manual_seed(1827)
            )
        out_m = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="mx_cov", covariate_contract_key="mx_c",
            out_key="emx", contract_out_key="emx_c", enable_lead=False,
        )(st_m, rng=torch.Generator().manual_seed(1828))
        assert out_m.meta["covariate_effects"]["genuine_indices"] == [0, 1, 2, 3, 4], mode

    # Codex M3: standalone Forecast inside Switch, Packed, and Scope followed by custom-family Forecast
    st_m3w = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1829)
    )
    st_m3w.y["sel"] = torch.zeros((16,), dtype=torch.int64)
    st_m3w = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="dw", contract_out_key="dw_c",
    )(st_m3w, rng=torch.Generator().manual_seed(1830))
    fc_op = CovariateForecastNode(in_key="dw", contract_key="dw_c", out_key="dw1", keep_exact_families=())
    for mode in ("switch", "packed", "scope"):
        if mode == "switch":
            st_w = Switch(label_key="sel", cases={0: fc_op})(st_m3w, rng=torch.Generator().manual_seed(1831))
            ik, ck_w = "dw1", "dw_c"
        elif mode == "packed":
            st_w = PackedMixtureNode(families={"f": fc_op}, output_keys={"dw1", "dw_c"}, family_key="fm3w")(
                st_m3w, rng=torch.Generator().manual_seed(1831)
            )
            ik, ck_w = "dw1", "dw_c"
        else:
            st_w = Scope(prefix="sm3", op=fc_op)(st_m3w, rng=torch.Generator().manual_seed(1831))
            ik, ck_w = "sm3.dw1", "dw_c"
        pre_w = st_w.data[ik].clone()
        st_w2 = CovariateForecastNode(in_key=ik, contract_key=ck_w, out_key="dw2", keep_exact_families=("gauss",))(
            st_w, rng=torch.Generator().manual_seed(1832)
        )
        assert bool((st_w2.data["dw2"][:, :, 32:] != pre_w[:, :, 32:]).any(dim=2).all().item()), mode

    # Codex M4 / Claude L3: regenerated drivers/effects do not resurrect stale forecast_noised_mask
    st_m4 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="regen", contract_out_key="regen_c",
    )(_empty_state(8), rng=torch.Generator().manual_seed(1833))
    st_m4 = CovariateForecastNode(in_key="regen", contract_key="regen_c", out_key="regen", keep_exact_families=())(
        st_m4, rng=torch.Generator().manual_seed(1834)
    )
    st_m4 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
        out_key="regen", contract_out_key="regen_c",
    )(st_m4, rng=torch.Generator().manual_seed(1835))
    st_m4 = IdentityCouplingNode(in_key="regen", out_key="regen2", contract_key="regen_c")(
        st_m4, rng=torch.Generator().manual_seed(1836)
    )
    pre_m4 = st_m4.data["regen2"].clone()
    st_m4_fc = CovariateForecastNode(in_key="regen2", contract_key="regen_c", out_key="regen2_fc")(
        st_m4, rng=torch.Generator().manual_seed(1837)
    )
    assert torch.equal(st_m4_fc.data["regen2_fc"], pre_m4)

    # Codex L1: Switch with two unrelated Packed branches keeps untouched fx_meta intact
    st_l1p = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(1838)
    )
    st_l1p.y["sel"] = torch.arange(8) % 2
    st_l1p = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_l1p, rng=torch.Generator().manual_seed(1839)
    )
    st_l1p = CovariateEffectsNode(history_len=32, max_lag=4, enable_lead=False)(
        st_l1p, rng=torch.Generator().manual_seed(1840)
    )
    orig_l1p = st_l1p.meta["_effects_forecast_meta_by_key"]["latent"]
    pk_u = PackedMixtureNode(
        families={"u": SpectralGPNode(seq_len=64, history_len=32, channels=1, out_key="up", contract_out_key="up_c")},
        output_keys={"up", "up_c"}, family_key="fup",
    )
    st_l1p = Switch(label_key="sel", cases={0: pk_u, 1: pk_u})(st_l1p, rng=torch.Generator().manual_seed(1841))
    assert st_l1p.meta["_effects_forecast_meta_by_key"]["latent"].get("source_tokens") == orig_l1p.get("source_tokens")
    assert st_l1p.meta["_effects_forecast_meta_by_key"]["latent"].get("link_state") is not None

    # Codex L2: repeated CalendarCovariateMergeNode preserves earlier calendar exemptions
    st_l2c = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(1842)
    )
    st_l2c = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",))(
        st_l2c, rng=torch.Generator().manual_seed(1843)
    )
    st_l2c = CalendarCovariateMergeNode()(st_l2c, rng=torch.Generator().manual_seed(1844))
    st_l2c = CalendarCovariateMergeNode()(st_l2c, rng=torch.Generator().manual_seed(1845))
    pre_l2c = st_l2c.data["covariates"].clone()
    st_l2c_fc = CovariateForecastNode(
        in_key="covariates", contract_key="covariate_contract", out_key="cov_l2_fc", keep_exact_families=()
    )(st_l2c, rng=torch.Generator().manual_seed(1846))
    # 1 genuine + 3 continuous cal [1,2,3] + 1 hol + 3 continuous cal [5,6,7] + 1 hol
    assert torch.equal(st_l2c_fc.data["cov_l2_fc"][:, 1:4, :], pre_l2c[:, 1:4, :])
    assert torch.equal(st_l2c_fc.data["cov_l2_fc"][:, 5:8, :], pre_l2c[:, 5:8, :])


def test_r16_round17_quota_indirect_mixed_pairwise_crosskey_and_eviction() -> None:
    from aiono.core.types import InterventionSpec
    from aiono.processes.calendar import CalendarCovariateMergeNode, CalendarProfileNode
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
    )
    from aiono.processes.graph import PackedMixtureNode, ProcessNode, Switch

    # Claude H1: single-family quota-mode PackedMixtureNode keeps row alignment via inv_perm
    st_q = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=6, families=("gauss", "price"), known_future_prob=1.0,
        out_key="dq", contract_out_key="dq_c",
    )(_empty_state(16), rng=torch.Generator().manual_seed(1901))
    st_q = PackedMixtureNode(
        families={"only": IdentityCouplingNode(in_key="dq", out_key="dq2", contract_key="dq_c")},
        weights=[1.0],
        output_keys={"dq2", "dq_c"},
        family_key="fq",
        schedule_mode="deterministic_quota",
    )(st_q, rng=torch.Generator().manual_seed(1902))
    pre_q = st_q.data["dq2"].clone()
    st_q_fc = CovariateForecastNode(in_key="dq2", contract_key="dq_c", out_key="dq2_fc")(
        st_q, rng=torch.Generator().manual_seed(1903)
    )
    dm_q = st_q.meta["_covariate_driver_meta_by_key"]["dq2"]
    price_mask = dm_q["driver_family_ids"] == dm_q["driver_family_names"].index("price")
    changed_q = (st_q_fc.data["dq2_fc"][:, :, 32:] != pre_q[:, :, 32:]).any(dim=2)
    assert not bool((changed_q & price_mask).any().item())
    assert bool((changed_q | price_mask).all().item())

    # Seat 1 H1 / Codex M1 / Claude H2: default 5-role LinkedDrivers (with indirect_cause) across 2-branch Switch & 2-family Packed
    for with_cal in (False, True):
        st_ind = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
            _empty_state(16), rng=torch.Generator().manual_seed(1904)
        )
        st_ind.y["sel"] = torch.arange(16) % 2
        st_ind = LinkedDriversNode(seq_len=64, history_len=32, emit_role_label=False)(
            st_ind, rng=torch.Generator().manual_seed(1905)
        )
        if with_cal:
            st_ind = CalendarCovariateMergeNode()(st_ind, rng=torch.Generator().manual_seed(1906))

        class _RenInd(ProcessNode):
            def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
                s = IdentityCouplingNode(in_key="covariates", out_key="cov5", contract_key="covariate_contract")(state, rng=rng)
                s.data["cov5_c"] = s.data["covariate_contract"]
                return s

        for mode, wts in (("switch", None), ("packed", [0.375, 0.625])):
            if mode == "switch":
                st_w = Switch(label_key="sel", cases={0: _RenInd(), 1: _RenInd()})(
                    st_ind, rng=torch.Generator().manual_seed(1907)
                )
            else:
                st_w = PackedMixtureNode(
                    families={"a": _RenInd(), "b": _RenInd()}, weights=wts,
                    output_keys={"cov5", "cov5_c"}, family_key="find",
                )(st_ind, rng=torch.Generator().manual_seed(1907))
            out_b = CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="cov5", covariate_contract_key="cov5_c",
                out_key="e5", contract_out_key="e5_c", enable_lead=False,
            )(st_w, rng=torch.Generator().manual_seed(1908))
            assert out_b.meta["covariate_effects"]["genuine_indices"] == [0], (with_cal, mode)
            decoy_col = st_ind.meta["_covariate_link_state_by_key"]["covariates"]["decoy_indices"][0]
            st_iv = ProcessState(
                batch_size=st_w.batch_size, device=st_w.device, data=dict(st_w.data),
                y=dict(st_w.y), meta=dict(st_w.meta),
                interventions=(InterventionSpec(target_channel=2 + decoy_col, mode="zero"),),
            )
            out_d = CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="cov5", covariate_contract_key="cov5_c",
                out_key="e5", contract_out_key="e5_c", enable_lead=False,
            )(st_iv, rng=torch.Generator().manual_seed(1908))
            assert torch.equal(out_d.data["e5"][:, :2, :], out_b.data["e5"][:, :2, :]), (with_cal, mode)

    # Codex H1 / Claude M4: incompatible decoy layouts raise loudly; unselected zero-row branch is skipped
    st_inc = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1909)
    )
    st_inc.y["sel"] = torch.arange(16) % 2
    st_inc = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy"),
        out_key="la_i", contract_out_key="la_ic", emit_role_label=False,
    )(st_inc, rng=torch.Generator().manual_seed(1910))
    st_inc = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("independent_decoy", "genuine_driver"),
        out_key="lb_i", contract_out_key="lb_ic", emit_role_label=False,
    )(st_inc, rng=torch.Generator().manual_seed(1911))

    class _PickA(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="la_i", out_key="li", contract_key="la_ic")(state, rng=rng)
            s.data["li_c"] = s.data["la_ic"]
            return s

    class _PickB(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="lb_i", out_key="li", contract_key="lb_ic")(state, rng=rng)
            s.data["li_c"] = s.data["lb_ic"]
            return s

    with pytest.raises(ValueError, match="incompatible covariate structural role layouts"):
        Switch(label_key="sel", cases={0: _PickA(), 1: _PickB()})(st_inc, rng=torch.Generator().manual_seed(1912))
    with pytest.raises(ValueError, match="incompatible covariate structural role layouts"):
        PackedMixtureNode(
            families={"a": _PickA(), "b": _PickB()}, weights=[0.5, 0.5],
            output_keys={"li", "li_c"}, family_key="finc",
        )(st_inc, rng=torch.Generator().manual_seed(1912))
    st_inc.y["sel"] = torch.zeros((16,), dtype=torch.int64)
    st_unsel = Switch(label_key="sel", cases={0: _PickA(), 1: _PickB()})(st_inc, rng=torch.Generator().manual_seed(1912))
    out_unsel = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="li", covariate_contract_key="li_c",
        out_key="eu", contract_out_key="eu_c", enable_lead=False,
    )(st_unsel, rng=torch.Generator().manual_seed(1913))
    assert out_unsel.meta["covariate_effects"]["genuine_indices"] == [0]

    # Codex H2 / Claude M3: mixed calendar rows never act as pairwise_gate partners
    st_pw = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(1914)
    )
    st_pw.y["sel"] = torch.arange(16) % 2
    st_pw = LinkedDriversNode(seq_len=64, history_len=32, roles=("genuine_driver",), emit_role_label=False)(
        st_pw, rng=torch.Generator().manual_seed(1915)
    )
    st_pw = CalendarCovariateMergeNode()(st_pw, rng=torch.Generator().manual_seed(1916))
    st_pw = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=5, families=("gauss",), known_future_prob=1.0,
        out_key="gp5", contract_out_key="gp5_c",
    )(st_pw, rng=torch.Generator().manual_seed(1917))

    class _PwCal(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="covariates", out_key="pw_cov", contract_key="covariate_contract")(state, rng=rng)
            s.data["pw_c"] = s.data["covariate_contract"]
            return s

    class _PwG5(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="gp5", out_key="pw_cov", contract_key="gp5_c")(state, rng=rng)
            s.data["pw_c"] = s.data["gp5_c"]
            return s

    for mode in ("switch", "packed"):
        if mode == "switch":
            st_p = Switch(label_key="sel", cases={0: _PwCal(), 1: _PwG5()})(st_pw, rng=torch.Generator().manual_seed(1918))
            cal_rows = st_p.y["sel"] == 0
        else:
            st_p = PackedMixtureNode(
                families={"c": _PwCal(), "g": _PwG5()}, weights=[0.5, 0.5],
                output_keys={"pw_cov", "pw_c"}, family_key="fpw",
            )(st_pw, rng=torch.Generator().manual_seed(1918))
            cal_rows = st_p.data["fpw"] == 0
        with pytest.raises(ValueError, match="at least 2 active genuine_driver"):
            CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="pw_cov", covariate_contract_key="pw_c",
                modes=("pairwise_gate",), out_key="ep1", contract_out_key="ep1_c", enable_lead=False,
            )(st_p, rng=torch.Generator().manual_seed(1919))
        out_p1 = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="pw_cov", covariate_contract_key="pw_c",
            modes=("pairwise_gate", "additive_shift"), out_key="ep1", contract_out_key="ep1_c", enable_lead=False,
        )(st_p, rng=torch.Generator().manual_seed(1919))
        st_p_pert = ProcessState(
            batch_size=st_p.batch_size, device=st_p.device, data=dict(st_p.data),
            y=dict(st_p.y), meta=dict(st_p.meta),
        )
        cov_pert = st_p.data["pw_cov"].clone()
        cov_pert[cal_rows, 1:, :] = cov_pert[cal_rows, 1:, :] + 100.0
        st_p_pert.data["pw_cov"] = cov_pert
        out_p2 = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="pw_cov", covariate_contract_key="pw_c",
            modes=("pairwise_gate", "additive_shift"), out_key="ep1", contract_out_key="ep1_c", enable_lead=False,
        )(st_p_pert, rng=torch.Generator().manual_seed(1919))
        assert torch.equal(out_p1.data["ep1"][cal_rows, :2, :], out_p2.data["ep1"][cal_rows, :2, :]), mode

    # Codex H3 / Claude M2: cross-key SCM preserves structural roles & clears stale destination metadata
    st_ck = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1920)
    )
    st_ck = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy"), emit_role_label=False
    )(st_ck, rng=torch.Generator().manual_seed(1921))
    st_ck = CausalLaggedSCMNode(
        history_len=32, num_hops=1, max_lag=2, edge_prob=1.0,
        in_key="covariates", out_key="c2", contract_key="covariate_contract",
    )(st_ck, rng=torch.Generator().manual_seed(1922))
    out_ck = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="c2", covariate_contract_key="covariate_contract",
        out_key="eck", contract_out_key="eck_c", enable_lead=False,
    )(st_ck, rng=torch.Generator().manual_seed(1923))
    assert out_ck.meta["covariate_effects"]["genuine_indices"] == [0]
    st_ck_plain = SpectralGPNode(seq_len=64, history_len=32, channels=2, out_key="pl", contract_out_key="pl_c")(
        st_ck, rng=torch.Generator().manual_seed(1924)
    )
    st_ck_plain = CausalLaggedSCMNode(
        history_len=32, num_hops=1, max_lag=2, edge_prob=1.0,
        in_key="pl", out_key="covariates", contract_key="pl_c",
    )(st_ck_plain, rng=torch.Generator().manual_seed(1925))
    assert st_ck_plain.meta["_covariate_link_state_by_key"]["covariates"] is None

    # Codex M2 / Claude M1 & L2: CalendarMerge & Effects preserve prior noised mask and respect SCM eviction
    st_m2a = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(1926)
    )
    st_m2a = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("price",), known_future_prob=1.0,
        out_key="pm", contract_out_key="pm_c",
    )(st_m2a, rng=torch.Generator().manual_seed(1927))
    st_m2a = CovariateForecastNode(in_key="pm", contract_key="pm_c", out_key="pm", keep_exact_families=())(
        st_m2a, rng=torch.Generator().manual_seed(1928)
    )
    st_m2a = CalendarCovariateMergeNode(covariate_key="pm", covariate_contract_key="pm_c")(
        st_m2a, rng=torch.Generator().manual_seed(1929)
    )
    pre_m2a = st_m2a.data["pm"].clone()
    st_m2a_fc = CovariateForecastNode(
        in_key="pm", contract_key="pm_c", out_key="pm_fc2", keep_exact_families=("price",)
    )(st_m2a, rng=torch.Generator().manual_seed(1930))
    assert bool((st_m2a_fc.data["pm_fc2"][:, :2, 32:] != pre_m2a[:, :2, 32:]).any(dim=2).all().item())

    st_m2b = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1931)
    )
    st_m2b = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("calendar",), known_future_prob=1.0,
        out_key="cm", contract_out_key="cm_c",
    )(st_m2b, rng=torch.Generator().manual_seed(1932))
    st_m2b = CausalLaggedSCMNode(
        history_len=32, num_hops=1, max_lag=2, edge_prob=1.0,
        in_key="cm", out_key="cm", contract_key="cm_c",
    )(st_m2b, rng=torch.Generator().manual_seed(1933))
    st_m2b = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="cm", covariate_contract_key="cm_c",
        out_key="em2b", contract_out_key="em2b_c", enable_lead=False,
    )(st_m2b, rng=torch.Generator().manual_seed(1934))
    pre_m2b = st_m2b.data["em2b"].clone()
    st_m2b_fc = CovariateForecastNode(in_key="em2b", contract_key="em2b_c", out_key="em2b_fc")(
        st_m2b, rng=torch.Generator().manual_seed(1935)
    )
    assert bool((st_m2b_fc.data["em2b_fc"][:, 2:, 32:] != pre_m2b[:, 2:, 32:]).any(dim=2).all().item())

    # Codex M3: Packed replacement with fresh calendar drivers clears obsolete eviction key
    st_m3 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(1936)
    )
    st_m3 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="dg3", contract_out_key="dg3_c",
    )(st_m3, rng=torch.Generator().manual_seed(1937))
    st_m3 = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="dg3", covariate_contract_key="dg3_c",
        out_key="z3", contract_out_key="z3_c", enable_lead=False,
    )(st_m3, rng=torch.Generator().manual_seed(1938))
    st_m3 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=4, families=("calendar",), known_future_prob=1.0,
        out_key="fc3", contract_out_key="fc3_c",
    )(st_m3, rng=torch.Generator().manual_seed(1939))

    class _IdZ(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="fc3", out_key="z3", contract_key="fc3_c")(state, rng=rng)
            s.data["z3_c"] = s.data["fc3_c"]
            return s

    st_m3 = PackedMixtureNode(families={"r": _IdZ()}, output_keys={"z3", "z3_c"}, family_key="fm3")(
        st_m3, rng=torch.Generator().manual_seed(1940)
    )
    assert "z3" not in st_m3.meta.get("_forecast_exact_evicted_keys", ())
    pre_z3 = st_m3.data["z3"].clone()
    st_m3_fc = CovariateForecastNode(in_key="z3", contract_key="z3_c", out_key="z3_fc")(
        st_m3, rng=torch.Generator().manual_seed(1941)
    )
    assert torch.equal(st_m3_fc.data["z3_fc"], pre_z3)

    # Claude L1: Packed mixing Effects overwrite and Identity on a linked proxy key raises instead of inheriting stale roles
    st_cl1 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(1942)
    )
    st_cl1 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "confounded_proxy", "genuine_driver"),
        out_key="pkl", contract_out_key="pkl_c", emit_role_label=False,
    )(st_cl1, rng=torch.Generator().manual_seed(1943))
    st_cl1 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=1, families=("gauss",),
        out_key="g1l", contract_out_key="g1l_c",
    )(st_cl1, rng=torch.Generator().manual_seed(1944))
    with pytest.raises(ValueError, match="incompatible covariate structural role layouts"):
        PackedMixtureNode(
            families={
                "e": CovariateEffectsNode(
                    history_len=32, max_lag=4, target_key="latent", covariate_key="g1l",
                    covariate_contract_key="g1l_c", out_key="pkl", contract_out_key="pkl_c", enable_lead=False,
                ),
                "i": IdentityCouplingNode(in_key="pkl", out_key="pkl", contract_key="pkl_c"),
            },
            weights=[0.5, 0.5],
            output_keys={"pkl", "pkl_c"},
            family_key="fcl1",
        )(st_cl1, rng=torch.Generator().manual_seed(1945))


def test_r17_round18_packed_eviction_custom_exact_switch_lags_noised_and_roles() -> None:
    """Round-18 regression tests for R17 Codex H1/H2/M1-M4/L1, Claude H1/M1-M3/L1-L3, Seat 1 L1."""
    from aiono.core.types import InterventionSpec
    from aiono.processes.calendar import CalendarCovariateMergeNode, CalendarProfileNode
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
    )
    from aiono.processes.gp import SpectralGPNode
    from aiono.processes.graph import _STRUCTURAL_ROLE_KEYS, PackedMixtureNode, ProcessNode, Switch

    assert "indirect_edges" in _STRUCTURAL_ROLE_KEYS

    # H1 (Codex H1 / Claude H1): Packed Identity / in-place SCM preserves SCM-evicted exactness
    st_h1 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(2001)
    )
    st_h1 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=4, families=("price",), known_future_prob=1.0,
        out_key="pr", contract_out_key="pr_c",
    )(st_h1, rng=torch.Generator().manual_seed(2002))
    st_h1 = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0, in_key="pr", out_key="pr", contract_key="pr_c")(
        st_h1, rng=torch.Generator().manual_seed(2003)
    )
    assert "pr" in st_h1.meta.get("_forecast_exact_evicted_keys", ())

    class _PassPr(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="pr", out_key="pr", contract_key="pr_c")(state, rng=rng)
            s.data["pr_c"] = s.data["pr_c"]
            return s

    st_h1_pk = PackedMixtureNode(
        families={"id": _PassPr()}, output_keys={"pr", "pr_c"}, family_key="fh1",
    )(st_h1, rng=torch.Generator().manual_seed(2004))
    assert "pr" in st_h1_pk.meta.get("_forecast_exact_evicted_keys", ())
    with pytest.raises(ValueError):
        CovariateForecastNode(in_key="pr", contract_key="pr_c", out_key="pr_fc_bad")(
            st_h1_pk, rng=torch.Generator().manual_seed(2005)
        )
    st_h1_eff = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="pr", covariate_contract_key="pr_c",
        out_key="eh1", contract_out_key="eh1_c", enable_lead=False,
    )(st_h1_pk, rng=torch.Generator().manual_seed(2006))
    pre_h1 = st_h1_eff.data["eh1"].clone()
    st_h1_fc = CovariateForecastNode(in_key="eh1", contract_key="eh1_c", out_key="eh1_fc")(
        st_h1_eff, rng=torch.Generator().manual_seed(2007)
    )
    assert bool((st_h1_fc.data["eh1_fc"][:, 2:, 32:] != pre_h1[:, 2:, 32:]).any(dim=2).all().item())

    # Mixed Packed(fresh_driver, Identity_of_evicted) stays evicted; all-fresh clears eviction
    st_h1 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=4, families=("price",), known_future_prob=1.0,
        out_key="pr_fr", contract_out_key="pr_frc",
    )(st_h1, rng=torch.Generator().manual_seed(20071))

    class _FreshPr(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="pr_fr", out_key="pr", contract_key="pr_frc")(state, rng=rng)
            s.data["pr_c"] = s.data["pr_frc"]
            return s

    st_h1_mix = PackedMixtureNode(
        families={"id": _PassPr(), "fr": _FreshPr()}, weights=[0.5, 0.5],
        output_keys={"pr", "pr_c"}, family_key="fh1m",
    )(st_h1, rng=torch.Generator().manual_seed(2008))
    assert "pr" in st_h1_mix.meta.get("_forecast_exact_evicted_keys", ())
    st_h1_allfr = PackedMixtureNode(
        families={"a": _FreshPr(), "b": _FreshPr()}, weights=[0.5, 0.5],
        output_keys={"pr", "pr_c"}, family_key="fh1f",
    )(st_h1, rng=torch.Generator().manual_seed(2009))
    assert "pr" not in st_h1_allfr.meta.get("_forecast_exact_evicted_keys", ())

    # H1b: in-place SCM inside Packed keeps key evicted
    st_h1_scmpk = PackedMixtureNode(
        families={
            "id": _PassPr(),
            "scm": CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0, in_key="pr", out_key="pr", contract_key="pr_c"),
        },
        weights=[0.5, 0.5], output_keys={"pr", "pr_c"}, family_key="fh1s",
    )(st_h1, rng=torch.Generator().manual_seed(2010))
    assert "pr" in st_h1_scmpk.meta.get("_forecast_exact_evicted_keys", ())

    # H2 (Codex H2 / Claude M2 / Seat 1 L1): custom keep_exact_families respects SCM eviction
    st_h2_fc_custom = CovariateForecastNode(
        in_key="eh1", contract_key="eh1_c", out_key="eh1_fcc", keep_exact_families=("price",),
    )(st_h1_eff, rng=torch.Generator().manual_seed(2011))
    assert bool((st_h2_fc_custom.data["eh1_fcc"][:, 2:, 32:] != pre_h1[:, 2:, 32:]).any(dim=2).all().item())

    # H2b: CalendarCovariateMergeNode -> in-place SCM -> Effects -> Forecast(default & custom) clears always_exempt
    st_h2c = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(2012)
    )
    st_h2c = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",), known_future_prob=1.0,
        out_key="cg", contract_out_key="cg_c",
    )(st_h2c, rng=torch.Generator().manual_seed(2013))
    st_h2c = CalendarCovariateMergeNode(
        covariate_key="cg", covariate_contract_key="cg_c",
    )(st_h2c, rng=torch.Generator().manual_seed(2014))
    st_h2c = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0, in_key="cg", out_key="cg", contract_key="cg_c")(
        st_h2c, rng=torch.Generator().manual_seed(2015)
    )
    st_h2c = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="cg", covariate_contract_key="cg_c",
        out_key="ec", contract_out_key="ec_c", enable_lead=False,
    )(st_h2c, rng=torch.Generator().manual_seed(2016))
    pre_h2c = st_h2c.data["ec"].clone()
    st_h2c_fc = CovariateForecastNode(
        in_key="ec", contract_key="ec_c", out_key="ec_fc", keep_exact_families=("calendar",),
    )(st_h2c, rng=torch.Generator().manual_seed(2017))
    assert bool((st_h2c_fc.data["ec_fc"][:, 2:, 32:] != pre_h2c[:, 2:, 32:]).any(dim=2).all().item())

    # M1 (Codex M1 / Claude L1): Switch ignores zero-row unselected SCM branch for eviction & coupling keys
    st_m1 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(2018)
    )
    st_m1.y["sel"] = torch.zeros((8,), dtype=torch.int64)
    st_m1 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=4, families=("price",), known_future_prob=1.0,
        out_key="zsw", contract_out_key="zsw_c",
    )(st_m1, rng=torch.Generator().manual_seed(2019))
    class _IdZsw(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="zsw", out_key="zsw_out", contract_key="zsw_c")(state, rng=rng)
            s.data["zsw_out_c"] = s.data["zsw_c"]
            return s

    class _ScmZsw(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s_in = ProcessState(
                batch_size=state.batch_size, device=state.device,
                data={**state.data, "zsw_tmp_c": state.data["zsw_c"]},
                y=dict(state.y), meta=dict(state.meta),
            )
            s = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0, in_key="zsw", out_key="zsw_out", contract_key="zsw_tmp_c")(s_in, rng=rng)
            s.data["zsw_out_c"] = s.data.pop("zsw_tmp_c")
            return s

    st_m1_sw = Switch(
        label_key="sel",
        cases={
            0: _IdZsw(),
            1: _ScmZsw(),
        },
    )(st_m1, rng=torch.Generator().manual_seed(2020))
    assert "zsw_out" not in st_m1_sw.meta.get("_forecast_exact_evicted_keys", ())
    assert "causal_dag" not in st_m1_sw.meta.get("_upstream_coupling_keys", ())
    st_m1_eff = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="zsw_out", covariate_contract_key="zsw_out_c",
        out_key="esw", contract_out_key="esw_c", enable_lead=False,
    )(st_m1_sw, rng=torch.Generator().manual_seed(2021))
    pre_m1 = st_m1_eff.data["esw"].clone()
    st_m1_fc = CovariateForecastNode(in_key="esw", contract_key="esw_c", out_key="esw_fc")(
        st_m1_eff, rng=torch.Generator().manual_seed(2022)
    )
    assert torch.equal(st_m1_fc.data["esw_fc"], pre_m1)

    # M2 (Codex M2 / Claude M1): heterogeneous indirect/consequence lag bounds take max in Switch & Packed
    st_m2 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(2023)
    )
    st_m2.y["sel"] = torch.arange(16) % 2
    st_m2 = LinkedDriversNode(
        seq_len=64, history_len=32,
        roles=("genuine_driver", "indirect_cause", "consequence", "independent_decoy"),
        indirect_lag_range=(1, 1), consequence_lag_range=(1, 1),
        out_key="la", contract_out_key="la_c", emit_role_label=False,
    )(st_m2, rng=torch.Generator().manual_seed(2024))
    st_m2 = LinkedDriversNode(
        seq_len=64, history_len=32,
        roles=("genuine_driver", "indirect_cause", "consequence", "independent_decoy"),
        indirect_lag_range=(5, 5), consequence_lag_range=(5, 5),
        out_key="lb", contract_out_key="lb_c", emit_role_label=False,
    )(st_m2, rng=torch.Generator().manual_seed(2025))

    class _PickLA(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="la", out_key="lm", contract_key="la_c")(state, rng=rng)
            s.data["lm_c"] = s.data["la_c"]
            return s

    class _PickLB(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="lb", out_key="lm", contract_key="lb_c")(state, rng=rng)
            s.data["lm_c"] = s.data["lb_c"]
            return s

    st_m2_sw = Switch(label_key="sel", cases={0: _PickLA(), 1: _PickLB()})(
        st_m2, rng=torch.Generator().manual_seed(2026)
    )
    ls_sw = st_m2_sw.meta["_covariate_link_state_by_key"]["lm"]
    assert ls_sw["indirect_max_lag"] == 5 and ls_sw["consequence_max_lag"] == 5
    st_m2_pk = PackedMixtureNode(
        families={"a": _PickLA(), "b": _PickLB()}, weights=[0.5, 0.5],
        output_keys={"lm", "lm_c"}, family_key="fm2",
    )(st_m2, rng=torch.Generator().manual_seed(2027))
    ls_pk = st_m2_pk.meta["_covariate_link_state_by_key"]["lm"]
    assert ls_pk["indirect_max_lag"] == 5 and ls_pk["consequence_max_lag"] == 5
    assert "indirect_edges" in st_m2_pk.meta["_covariate_roles_by_key"]["lm"]
    for st_merged, tag in ((st_m2_sw, "sw"), (st_m2_pk, "pk")):
        st_m2_eff = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="lm", covariate_contract_key="lm_c",
            out_key=f"em_{tag}", contract_out_key=f"em_{tag}_c", enable_lead=False,
        )(st_merged, rng=torch.Generator().manual_seed(2028))
        st_do = ProcessState(
            batch_size=st_merged.batch_size,
            device=st_merged.device,
            data=dict(st_merged.data),
            y=dict(st_merged.y),
            meta=dict(st_merged.meta),
            interventions=(InterventionSpec(target_channel=2 + 1, mode="shift", value=2.0),),
        )
        _ = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="lm", covariate_contract_key="lm_c",
            out_key=f"em_{tag}", contract_out_key=f"em_{tag}_c", enable_lead=False,
        )(st_do, rng=torch.Generator().manual_seed(2028))
        assert st_m2_eff.data[f"em_{tag}"].shape[1] == 2 + 4

    # M3 (Codex M3 / Claude L2): Packed replacement clears obsolete noised masks (with & without source_tokens)
    st_m3 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(2029)
    )
    st_m3 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=4, families=("price",), known_future_prob=1.0,
        out_key="pn", contract_out_key="pn_c",
    )(st_m3, rng=torch.Generator().manual_seed(2030))
    st_m3_n = CovariateForecastNode(
        in_key="pn", contract_key="pn_c", out_key="pn", keep_exact_families=(),
    )(st_m3, rng=torch.Generator().manual_seed(2031))
    assert "pn" in st_m3_n.meta.get("_forecast_noised_mask_by_key", {})
    for strip_toks in (False, True):
        st_in = st_m3_n
        if strip_toks:
            meta_cp = dict(st_m3_n.meta)
            fn_cp = dict(meta_cp["_forecast_noised_mask_by_key"])
            fn_cp["pn"] = {"mask": fn_cp["pn"]["mask"]}
            meta_cp["_forecast_noised_mask_by_key"] = fn_cp
            st_in = ProcessState(
                batch_size=st_m3_n.batch_size, device=st_m3_n.device,
                data=dict(st_m3_n.data), y=dict(st_m3_n.y), meta=meta_cp,
            )

        st_in = CovariateDriversNode(
            seq_len=64, history_len=32, num_covariates=4, families=("price",), known_future_prob=1.0,
            out_key="pn_fr", contract_out_key="pn_frc",
        )(st_in, rng=torch.Generator().manual_seed(20319))

        class _FreshPrice(ProcessNode):
            def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
                s = IdentityCouplingNode(in_key="pn_fr", out_key="pn", contract_key="pn_frc")(state, rng=rng)
                s.data["pn_c"] = s.data["pn_frc"]
                return s

        st_rep = PackedMixtureNode(
            families={"f": _FreshPrice()}, output_keys={"pn", "pn_c"}, family_key="fm3r",
        )(st_in, rng=torch.Generator().manual_seed(2032))
        assert "pn" not in st_rep.meta.get("_forecast_noised_mask_by_key", {})
        st_rep_eff = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="pn", covariate_contract_key="pn_c",
            out_key="er3", contract_out_key="er3_c", enable_lead=False,
        )(st_rep, rng=torch.Generator().manual_seed(2033))
        pre_r3 = st_rep_eff.data["er3"].clone()
        st_rep_fc = CovariateForecastNode(in_key="er3", contract_key="er3_c", out_key="er3_fc")(
            st_rep_eff, rng=torch.Generator().manual_seed(2034)
        )
        assert torch.equal(st_rep_fc.data["er3_fc"], pre_r3)

    # M4 (Codex M4 / Claude L2): Packed overwrite prioritizes assembled keyed link state over stale legacy state.data
    st_m4 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(2035)
    )
    st_m4 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "confounded_proxy"),
        out_key="ov", contract_out_key="ov_c", emit_role_label=False,
    )(st_m4, rng=torch.Generator().manual_seed(2036))

    class _FreshLinkedOv(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = LinkedDriversNode(
                seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy"),
                out_key="ov", contract_out_key="ov_c", link_state_key="_ls_tmp_ov", emit_role_label=False,
            )(state, rng=rng)
            s.data.pop("_ls_tmp_ov", None)
            return s

    st_m4_pk = PackedMixtureNode(
        families={"a": _FreshLinkedOv(), "b": _FreshLinkedOv()}, weights=[0.5, 0.5],
        output_keys={"ov", "ov_c"}, family_key="fm4",
    )(st_m4, rng=torch.Generator().manual_seed(2037))
    st_m4_eff = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="ov", covariate_contract_key="ov_c",
        out_key="em4", contract_out_key="em4_c", enable_lead=False,
    )(st_m4_pk, rng=torch.Generator().manual_seed(2038))
    assert st_m4_eff.meta["covariate_effects"]["genuine_indices"] == [0]

    # Claude L2 bullet 1: partial plain link state tombstones stale parent entry
    st_m4 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",),
        out_key="ov_pl", contract_out_key="ov_plc",
    )(st_m4, rng=torch.Generator().manual_seed(20389))

    class _PlainCov(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="ov_pl", out_key="ov", contract_key="ov_plc")(state, rng=rng)
            s.data["ov_c"] = s.data["ov_plc"]
            return s

    class _RawGaussNoMeta(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="ov_pl", out_key="ov", contract_key="ov_plc")(state, rng=rng)
            s.data["ov_c"] = s.data["ov_plc"]
            ls_m = dict(s.meta["_covariate_link_state_by_key"])
            ls_m.pop("ov", None)
            s.meta["_covariate_link_state_by_key"] = ls_m
            return s

    st_m4_part = PackedMixtureNode(
        families={"a": _PlainCov(), "b": _RawGaussNoMeta()}, weights=[0.5, 0.5],
        output_keys={"ov", "ov_c"}, family_key="fm4p",
    )(st_m4, rng=torch.Generator().manual_seed(2039))
    assert st_m4_part.meta["_covariate_link_state_by_key"]["ov"] is None

    # Claude M3: two families running Effects internally with incompatible covariate role layouts succeed when exporting covariates; downstream consumer raises
    st_cm3 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(2040)
    )

    class _EffDecoy(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = LinkedDriversNode(
                seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy"),
                out_key="covm3", contract_out_key="covm3_c", emit_role_label=False, sample_origin=False,
            )(state, rng=rng)
            return CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="covm3", covariate_contract_key="covm3_c",
                out_key="effm3", contract_out_key="effm3_c", enable_lead=False,
            )(s, rng=rng)

    class _EffProxy(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = LinkedDriversNode(
                seq_len=64, history_len=32, roles=("genuine_driver", "confounded_proxy"),
                out_key="covm3", contract_out_key="covm3_c", emit_role_label=False, sample_origin=False,
            )(state, rng=rng)
            return CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="covm3", covariate_contract_key="covm3_c",
                out_key="effm3", contract_out_key="effm3_c", enable_lead=False,
            )(s, rng=rng)

    st_cm3_pk = PackedMixtureNode(
        families={"d": _EffDecoy(), "p": _EffProxy()}, weights=[0.5, 0.5],
        output_keys={"covm3", "covm3_c", "effm3", "effm3_c"}, family_key="fcm3",
    )(st_cm3, rng=torch.Generator().manual_seed(2041))
    assert st_cm3_pk.meta["_covariate_link_state_by_key"]["covm3"].get("__incompatible_roles__") is True
    with pytest.raises(ValueError, match="incompatible covariate structural role layouts"):
        CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="covm3", covariate_contract_key="covm3_c",
            out_key="effm3_bad", contract_out_key="effm3_bad_c", enable_lead=False,
        )(st_cm3_pk, rng=torch.Generator().manual_seed(2042))
    with pytest.raises(ValueError, match="incompatible covariate structural role layouts"):
        CovariateForecastNode(in_key="covm3", contract_key="covm3_c", out_key="covm3_fc_bad")(
            st_cm3_pk, rng=torch.Generator().manual_seed(2043)
        )

    # Codex L1: pairwise_gate publishes per-row partner_indices_by_row across mixed calendar rows
    st_l1 = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(2044)
    )
    st_l1.y["sel"] = torch.arange(16) % 2
    st_l1 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver",), emit_role_label=False,
    )(st_l1, rng=torch.Generator().manual_seed(2045))
    st_l1 = CalendarCovariateMergeNode()(st_l1, rng=torch.Generator().manual_seed(20451))
    st_l1 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=5, families=("gauss",), known_future_prob=1.0,
        out_key="gl5", contract_out_key="gl5_c",
    )(st_l1, rng=torch.Generator().manual_seed(20452))

    class _L1Cal(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="covariates", out_key="pl1", contract_key="covariate_contract")(state, rng=rng)
            s.data["pl1_c"] = s.data["covariate_contract"]
            return s

    class _L1G5(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="gl5", out_key="pl1", contract_key="gl5_c")(state, rng=rng)
            s.data["pl1_c"] = s.data["gl5_c"]
            return s

    st_l1_sw = Switch(label_key="sel", cases={0: _L1Cal(), 1: _L1G5()})(
        st_l1, rng=torch.Generator().manual_seed(2046)
    )
    st_l1_eff = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="pl1", covariate_contract_key="pl1_c",
        out_key="el1", contract_out_key="el1_c", enable_lead=False,
        modes=("pairwise_gate", "additive_shift"), multi_effect_prob=1.0,
    )(st_l1_sw, rng=torch.Generator().manual_seed(2047))
    p_by_row = st_l1_eff.meta["covariate_effects"]["partner_indices_by_row"]
    assert p_by_row.shape == (16, 5)
    # Even rows have calendar cols 1..4 excluded -> self-partner 0; odd rows have 5 active gauss -> cyclic partner
    assert int(p_by_row[0, 0].item()) == 0
    assert int(p_by_row[1, 0].item()) == 1 and int(p_by_row[1, 4].item()) == 0


def test_r18_round19_custom_link_cal_after_scm_deferred_conseq_cat_nested_and_slice() -> None:
    """Round-19 regression tests for R18 Codex H1-H3/M1-M4/L1-L2, Claude H1/M1-M2/L1, Seat 1 L1."""
    from aiono.core.types import InterventionSpec
    from aiono.processes.calendar import CalendarCovariateMergeNode, CalendarProfileNode
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
        _upstream_target_coupling_keys,
    )
    from aiono.processes.gp import SpectralGPNode
    from aiono.processes.graph import PackedMixtureNode, ProcessNode, Switch

    # H1 (Codex H1 / Claude L1): custom link_state_key respects _prefer_keyed_over_legacy and __incompatible_roles__
    st_ck = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(2101)
    )
    st_ck = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy"),
        out_key="ck_src", contract_out_key="ck_src_c", link_state_key="links", emit_role_label=False,
    )(st_ck, rng=torch.Generator().manual_seed(2102))

    class _PickCk(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="ck_src", out_key="ck_m", contract_key="ck_src_c")(state, rng=rng)
            s.data["ck_mc"] = s.data["ck_src_c"]
            return s

    st_ck_pk = PackedMixtureNode(
        families={"a": _PickCk(), "b": _PickCk()}, weights=[0.5, 0.5],
        output_keys={"ck_m", "ck_mc"}, family_key="fck",
    )(st_ck, rng=torch.Generator().manual_seed(2103))
    st_ck_eff = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="ck_m", covariate_contract_key="ck_mc",
        link_state_key="links", out_key="eck", contract_out_key="eck_c", enable_lead=False,
    )(st_ck_pk, rng=torch.Generator().manual_seed(2104))
    assert st_ck_eff.meta["covariate_effects"]["genuine_indices"] == [0]

    # H2 (Codex H2 / Claude H1): Drivers -> SCM -> CalendarMerge preserves calendar exemption and noises SCM cols
    st_cm = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(2105)
    )
    st_cm = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("price",), known_future_prob=1.0,
        out_key="cm2", contract_out_key="cm2_c",
    )(st_cm, rng=torch.Generator().manual_seed(2106))
    st_cm = CausalLaggedSCMNode(
        history_len=32, num_hops=1, max_lag=2, edge_prob=1.0,
        in_key="cm2", out_key="cm2", contract_key="cm2_c",
    )(st_cm, rng=torch.Generator().manual_seed(2107))
    st_cm = CalendarCovariateMergeNode(covariate_key="cm2", covariate_contract_key="cm2_c")(
        st_cm, rng=torch.Generator().manual_seed(2108)
    )
    st_cm_eff = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="cm2", covariate_contract_key="cm2_c",
        out_key="ecm", contract_out_key="ecm_c", enable_lead=False,
    )(st_cm, rng=torch.Generator().manual_seed(2109))
    pre_ecm = st_cm_eff.data["ecm"].clone()
    for keep_fam in (("price", "calendar"), ()):
        st_cm_fc = CovariateForecastNode(
            in_key="ecm", contract_key="ecm_c", out_key="ecm_fc", keep_exact_families=keep_fam,
        )(st_cm_eff, rng=torch.Generator().manual_seed(2110))
        # Pre-existing SCM cols (2, 3) are noised; newly appended calendar cols (4..7) stay exact!
        assert bool((st_cm_fc.data["ecm_fc"][:, 2:4, 32:] != pre_ecm[:, 2:4, 32:]).any(dim=2).all().item())
        assert torch.equal(st_cm_fc.data["ecm_fc"][:, 4:, 32:], pre_ecm[:, 4:, 32:])

    # H2b: Switch/Packed(Identity, SCM) on CalendarMerge covariates keeps Identity calendar cols exact and noises SCM rows
    st_mx = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(8), rng=torch.Generator().manual_seed(2111)
    )
    st_mx.y["sel"] = torch.arange(8) % 2
    st_mx = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("price",), known_future_prob=1.0,
        out_key="cmx", contract_out_key="cmx_c",
    )(st_mx, rng=torch.Generator().manual_seed(2112))
    st_mx = CalendarCovariateMergeNode(covariate_key="cmx", covariate_contract_key="cmx_c")(
        st_mx, rng=torch.Generator().manual_seed(2113)
    )

    class _IdCmx(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="cmx", out_key="cmxo", contract_key="cmx_c")(state, rng=rng)
            s.data["cmxo_c"] = s.data["cmx_c"]
            return s

    class _ScmCmx(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s_in = ProcessState(
                batch_size=state.batch_size, device=state.device,
                data={**state.data, "cmx_tc": state.data["cmx_c"]},
                y=dict(state.y), meta=dict(state.meta),
            )
            s = CausalLaggedSCMNode(
                history_len=32, num_hops=1, max_lag=2, edge_prob=1.0,
                in_key="cmx", out_key="cmxo", contract_key="cmx_tc",
            )(s_in, rng=rng)
            s.data["cmxo_c"] = s.data.pop("cmx_tc")
            return s

    for mode in ("switch", "packed"):
        if mode == "switch":
            st_m = Switch(label_key="sel", cases={0: _IdCmx(), 1: _ScmCmx()})(
                st_mx, rng=torch.Generator().manual_seed(2114)
            )
            id_rows = st_m.y["sel"] == 0
        else:
            st_m = PackedMixtureNode(
                families={"id": _IdCmx(), "scm": _ScmCmx()}, weights=[0.5, 0.5],
                output_keys={"cmxo", "cmxo_c"}, family_key="fmx",
            )(st_mx, rng=torch.Generator().manual_seed(2114))
            id_rows = st_m.data["fmx"] == 0
        st_me = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="cmxo", covariate_contract_key="cmxo_c",
            out_key="emx", contract_out_key="emx_c", enable_lead=False,
        )(st_m, rng=torch.Generator().manual_seed(2115))
        pre_emx = st_me.data["emx"].clone()
        st_mf = CovariateForecastNode(in_key="emx", contract_key="emx_c", out_key="emx_fc")(
            st_me, rng=torch.Generator().manual_seed(2116)
        )
        assert torch.equal(st_mf.data["emx_fc"][id_rows, 2:, 32:], pre_emx[id_rows, 2:, 32:])
        assert bool((st_mf.data["emx_fc"][~id_rows, 2:4, 32:] != pre_emx[~id_rows, 2:4, 32:]).any(dim=2).all().item())

    # H3 (Codex H3): deferred consequence sampling obeys per-row consequence_lag_bounds (1,1) vs (5,5)
    st_def = _empty_state(16)
    st_def.y["sel"] = torch.arange(16) % 2
    st_def = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("consequence",), consequence_lag_range=(1, 1),
        out_key="da", contract_out_key="da_c", emit_role_label=False, sample_origin=False,
    )(st_def, rng=torch.Generator().manual_seed(2117))
    st_def = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("consequence",), consequence_lag_range=(5, 5),
        out_key="db", contract_out_key="db_c", emit_role_label=False, sample_origin=False,
    )(st_def, rng=torch.Generator().manual_seed(2118))
    st_def = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        st_def, rng=torch.Generator().manual_seed(2119)
    )
    st_def.data["channel_contract"] = st_def.data["channel_contract"].replace(origin=st_def.data["da_c"].origin)

    class _PickDa(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="da", out_key="dm", contract_key="da_c")(state, rng=rng)
            s.data["dm_c"] = s.data["da_c"]
            return s

    class _PickDb(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="db", out_key="dm", contract_key="db_c")(state, rng=rng)
            s.data["dm_c"] = s.data["db_c"]
            return s

    for mode in ("switch", "packed"):
        if mode == "switch":
            st_dm = Switch(label_key="sel", cases={0: _PickDa(), 1: _PickDb()})(
                st_def, rng=torch.Generator().manual_seed(2120)
            )
            fam0 = st_dm.y["sel"] == 0
        else:
            st_dm = PackedMixtureNode(
                families={"a": _PickDa(), "b": _PickDb()}, weights=[0.5, 0.5],
                output_keys={"dm", "dm_c"}, family_key="fdm",
            )(st_def, rng=torch.Generator().manual_seed(2120))
            fam0 = st_dm.data["fdm"] == 0
        base_out = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="dm", covariate_contract_key="dm_c",
            out_key="ed", contract_out_key="ed_c", enable_lead=False,
        )(st_dm, rng=torch.Generator().manual_seed(2121))
        st_do = ProcessState(
            batch_size=st_dm.batch_size, device=st_dm.device,
            data=dict(st_dm.data), y=dict(st_dm.y), meta=dict(st_dm.meta),
            interventions=(InterventionSpec(target_channel=0, mode="shift", value=5.0, t_start=40, t_end=41),),
        )
        do_out = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="dm", covariate_contract_key="dm_c",
            out_key="ed", contract_out_key="ed_c", enable_lead=False,
        )(st_do, rng=torch.Generator().manual_seed(2121))
        diff = (do_out.data["ed"][:, 2, :] - base_out.data["ed"][:, 2, :]).abs()
        assert torch.allclose(diff[:, 42:45], torch.zeros_like(diff[:, 42:45]))
        assert torch.allclose(diff[fam0, 45], torch.zeros_like(diff[fam0, 45]))
        assert torch.allclose(diff[~fam0, 41], torch.zeros_like(diff[~fam0, 41]))
        assert bool((diff[fam0, 41] > 0).all().item())
        assert bool((diff[~fam0, 45] > 0).all().item())

    # M1 (Codex M1 / Seat 1 L1): Switch with default=None and inactive case 0 without fx_meta preserves driver_family_ids
    st_sw1 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(2122)
    )
    st_sw1.y["sel"] = torch.ones((8,), dtype=torch.int64)
    st_sw1 = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("price",), known_future_prob=1.0,
        out_key="sp1", contract_out_key="sp1_c",
    )(st_sw1, rng=torch.Generator().manual_seed(2123))

    class _PlainLat(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = ProcessState(
                batch_size=state.batch_size, device=state.device,
                data={**state.data, "o1": torch.cat([state.data["latent"], state.data["sp1"]], dim=1)},
                y=dict(state.y), meta=dict(state.meta),
            )
            c0, c1 = state.data["channel_contract"], state.data["sp1_c"]
            from aiono.core.types import ChannelContract
            s.data["o1_c"] = ChannelContract._construct_unchecked(
                channel_mask=torch.cat([c0.channel_mask, c1.channel_mask], dim=1),
                target_mask=torch.cat([c0.target_mask, c1.target_mask], dim=1),
                known_future_mask=torch.cat([c0.known_future_mask, c1.known_future_mask], dim=1),
                is_binary=torch.cat([c0.is_binary, c1.is_binary], dim=1),
                obs_mask=torch.cat([c0.obs_mask, c1.obs_mask], dim=1),
                origin=c0.origin,
                future_cutoff=torch.cat([c0.future_cutoff, c1.future_cutoff], dim=1),
                is_categorical=torch.cat([c0.is_categorical, c1.is_categorical], dim=1),
            )
            return s

    st_sw1_out = Switch(
        label_key="sel",
        cases={
            0: _PlainLat(),
            1: CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="sp1", covariate_contract_key="sp1_c",
                out_key="o1", contract_out_key="o1_c", enable_lead=False,
            ),
        },
    )(st_sw1, rng=torch.Generator().manual_seed(2124))
    st_sw1_fc = CovariateForecastNode(
        in_key="o1", contract_key="o1_c", out_key="o1_fc", keep_exact_families=("price",),
    )(st_sw1_out, rng=torch.Generator().manual_seed(2125))
    assert torch.equal(st_sw1_fc.data["o1_fc"], st_sw1_out.data["o1"])

    # M2 (Codex M2): inactive nested Packed SCM branch inside Switch does not poison recursive coupling discovery
    st_m2n = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(2126)
    )
    st_m2n.y["sel"] = torch.zeros((8,), dtype=torch.int64)
    st_m2n = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver",), out_key="gn", contract_out_key="gn_c",
        emit_role_label=False,
    )(st_m2n, rng=torch.Generator().manual_seed(2127))

    class _IdLat(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="latent", out_key="lo", contract_key="channel_contract")(state, rng=rng)
            s.data["lo_c"] = s.data["channel_contract"]
            return s

    class _ScmLat(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s_in = ProcessState(
                batch_size=state.batch_size, device=state.device,
                data={**state.data, "ltc": state.data["channel_contract"]},
                y=dict(state.y), meta=dict(state.meta),
            )
            s = CausalLaggedSCMNode(
                history_len=32, num_hops=1, max_lag=2, edge_prob=1.0,
                in_key="latent", out_key="lo", contract_key="ltc",
            )(s_in, rng=rng)
            s.data["lo_c"] = s.data.pop("ltc")
            return s

    st_m2n_sw = Switch(
        label_key="sel",
        cases={
            0: PackedMixtureNode(families={"id": _IdLat()}, output_keys={"lo", "lo_c"}, family_key="fp_in"),
            1: PackedMixtureNode(families={"scm": _ScmLat()}, output_keys={"lo", "lo_c"}, family_key="fp_in"),
        },
    )(st_m2n, rng=torch.Generator().manual_seed(2128))
    assert _upstream_target_coupling_keys(st_m2n_sw.meta) == []
    st_m2n_do = ProcessState(
        batch_size=st_m2n_sw.batch_size, device=st_m2n_sw.device,
        data=dict(st_m2n_sw.data), y=dict(st_m2n_sw.y), meta=dict(st_m2n_sw.meta),
        interventions=(InterventionSpec(target_channel=0, mode="zero"),),
    )
    _ = CovariateEffectsNode(
        history_len=32, max_lag=4, target_key="lo", target_contract_key="lo_c",
        covariate_key="gn", covariate_contract_key="gn_c", out_key="em2n", contract_out_key="em2n_c",
        enable_lead=False,
    )(st_m2n_do, rng=torch.Generator().manual_seed(2129))

    # M3 (Codex M3 / Claude M1): cat_max_classes merges with max() in Switch & Packed
    st_cat = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(2130)
    )
    st_cat.y["sel"] = torch.arange(16) % 2
    st_cat = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver",), families=("categorical",),
        cat_num_classes_range=(3, 3), out_key="ca", contract_out_key="ca_c", emit_role_label=False,
    )(st_cat, rng=torch.Generator().manual_seed(2131))
    st_cat = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver",), families=("categorical",),
        cat_num_classes_range=(12, 12), out_key="cb", contract_out_key="cb_c", emit_role_label=False,
    )(st_cat, rng=torch.Generator().manual_seed(2132))

    class _PickCa(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="ca", out_key="cm", contract_key="ca_c")(state, rng=rng)
            s.data["cm_c"] = s.data["ca_c"]
            return s

    class _PickCb(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="cb", out_key="cm", contract_key="cb_c")(state, rng=rng)
            s.data["cm_c"] = s.data["cb_c"]
            return s

    st_cat_sw = Switch(label_key="sel", cases={0: _PickCa(), 1: _PickCb()})(
        st_cat, rng=torch.Generator().manual_seed(2133)
    )
    st_cat_pk = PackedMixtureNode(
        families={"a": _PickCa(), "b": _PickCb()}, weights=[0.5, 0.5],
        output_keys={"cm", "cm_c"}, family_key="fcat",
    )(st_cat, rng=torch.Generator().manual_seed(2133))
    assert st_cat_sw.meta["_covariate_link_state_by_key"]["cm"]["cat_max_classes"] == 12
    assert st_cat_pk.meta["_covariate_link_state_by_key"]["cm"]["cat_max_classes"] == 12
    for st_c in (st_cat_sw, st_cat_pk):
        _ = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="cm", covariate_contract_key="cm_c",
            out_key="ecat", contract_out_key="ecat_c", enable_lead=False,
        )(st_c, rng=torch.Generator().manual_seed(2134))

    # M4 (Codex M4): mixed initialized and deferred consequence metadata raises explicitly
    st_mc = _empty_state(16)
    st_mc.y["sel"] = torch.arange(16) % 2
    st_mc = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("consequence",), out_key="cd", contract_out_key="cd_c",
        emit_role_label=False, sample_origin=False,
    )(st_mc, rng=torch.Generator().manual_seed(2135))
    st_mc = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        st_mc, rng=torch.Generator().manual_seed(2136)
    )
    st_mc = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("consequence",), out_key="ci", contract_out_key="ci_c",
        emit_role_label=False, sample_origin=False,
    )(st_mc, rng=torch.Generator().manual_seed(2137))

    class _PickCd(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="cd", out_key="cmq", contract_key="cd_c")(state, rng=rng)
            s.data["cmq_c"] = s.data["cd_c"]
            return s

    class _PickCi(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="ci", out_key="cmq", contract_key="ci_c")(state, rng=rng)
            s.data["cmq_c"] = s.data["ci_c"]
            return s

    with pytest.raises(ValueError, match="mixed initialized and deferred 'consequence_lags' metadata"):
        Switch(label_key="sel", cases={0: _PickCd(), 1: _PickCi()})(
            st_mc, rng=torch.Generator().manual_seed(2138)
        )
    with pytest.raises(ValueError, match="mixed initialized and deferred 'consequence_lags' metadata"):
        PackedMixtureNode(
            families={"d": _PickCd(), "i": _PickCi()}, weights=[0.5, 0.5],
            output_keys={"cmq", "cmq_c"}, family_key="fmc",
        )(st_mc, rng=torch.Generator().manual_seed(2138))

    # Claude M2 + Codex H1 + Codex L2: nested Packed/Switch pass through __incompatible_roles__, custom link_state_key & CalendarMerge reject cleanly without mutation
    st_n = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(2139)
    )
    st_n.y["sel"] = torch.arange(16) % 2

    class _EDec(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = LinkedDriversNode(
                seq_len=64, history_len=32, roles=("genuine_driver", "independent_decoy"),
                out_key="covn", contract_out_key="covn_c", emit_role_label=False, sample_origin=False,
            )(state, rng=rng)
            return CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="covn", covariate_contract_key="covn_c",
                out_key="effn", contract_out_key="effn_c", enable_lead=False,
            )(s, rng=rng)

    class _EPrx(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = LinkedDriversNode(
                seq_len=64, history_len=32, roles=("genuine_driver", "confounded_proxy"),
                out_key="covn", contract_out_key="covn_c", emit_role_label=False, sample_origin=False,
            )(state, rng=rng)
            return CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="covn", covariate_contract_key="covn_c",
                out_key="effn", contract_out_key="effn_c", enable_lead=False,
            )(s, rng=rng)

    inner_pk = PackedMixtureNode(
        families={"d": _EDec(), "p": _EPrx()}, weights=[0.5, 0.5],
        output_keys={"covn", "covn_c", "effn", "effn_c"}, family_key="fin",
    )
    st_outer_pk = PackedMixtureNode(
        families={"w": inner_pk}, output_keys={"covn", "covn_c", "effn", "effn_c"}, family_key="fout",
    )(st_n, rng=torch.Generator().manual_seed(2141))
    assert st_outer_pk.meta["_covariate_link_state_by_key"]["covn"].get("__incompatible_roles__") is True
    st_outer_sw = Switch(label_key="sel", cases={0: inner_pk, 1: inner_pk})(
        st_n, rng=torch.Generator().manual_seed(2142)
    )
    assert st_outer_sw.meta["_covariate_link_state_by_key"]["covn"].get("__incompatible_roles__") is True
    with pytest.raises(ValueError, match="incompatible covariate structural role layouts"):
        CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="covn", covariate_contract_key="covn_c",
            link_state_key="custom_ls", out_key="badn", contract_out_key="badn_c", enable_lead=False,
        )(st_outer_pk, rng=torch.Generator().manual_seed(2143))
    st_cal_in = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
        _empty_state(16), rng=torch.Generator().manual_seed(2144)
    )
    st_cal_in.data["covn"] = st_outer_pk.data["covn"].clone()
    st_cal_in.data["covn_c"] = st_outer_pk.data["covn_c"]
    st_cal_in.meta["_covariate_link_state_by_key"] = dict(st_outer_pk.meta["_covariate_link_state_by_key"])
    with pytest.raises(ValueError, match="incompatible covariate structural role layouts"):
        CalendarCovariateMergeNode(covariate_key="covn", covariate_contract_key="covn_c")(
            st_cal_in, rng=torch.Generator().manual_seed(2145)
        )
    assert st_cal_in.data["covn"].shape == (16, 2, 96)

    # Codex L1: Packed sub-batches slice meta["covariate_effects"]["partner_indices_by_row"]
    st_sl = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(2146)
    )
    st_sl = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "genuine_driver"),
        out_key="slc", contract_out_key="slc_c", emit_role_label=False,
    )(st_sl, rng=torch.Generator().manual_seed(2147))
    st_sl = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="slc", covariate_contract_key="slc_c",
        out_key="esl", contract_out_key="esl_c", enable_lead=False,
    )(st_sl, rng=torch.Generator().manual_seed(2148))
    seen_shapes: list[tuple[int, ...]] = []

    class _CheckSlice(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            seen_shapes.append(tuple(state.meta["covariate_effects"]["partner_indices_by_row"].shape))
            s = IdentityCouplingNode(in_key="esl", out_key="eslo", contract_key="esl_c")(state, rng=rng)
            s.data["eslo_c"] = s.data["esl_c"]
            return s

    _ = PackedMixtureNode(
        families={"a": _CheckSlice(), "b": _CheckSlice()}, weights=[0.5, 0.5],
        output_keys={"eslo", "eslo_c"}, family_key="fsl",
    )(st_sl, rng=torch.Generator().manual_seed(2149))
    assert seen_shapes and all(sh[0] < 8 and sh[1] == 2 for sh in seen_shapes)


def test_r19_round20_quota_dag_slice_cal_rename_weights_proxy_and_tags() -> None:
    """Round-20 regression tests for R19 Codex H1-H2/M1-M4/L1-L2 and Claude H1/M1-M3/L1-L4."""
    from aiono.core.types import InterventionSpec
    from aiono.processes.calendar import CalendarCovariateMergeNode, CalendarProfileNode
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode
    from aiono.processes.covariates import (
        CovariateEffectsNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
    )
    from aiono.processes.gp import SpectralGPNode
    from aiono.processes.graph import PackedMixtureNode, ProcessNode, Switch

    # H1 (Codex H1 / R20 L2 / Claude L1): PostCouplingRolePlanner INSIDE deterministic-quota Packed
    st_q = SpectralGPNode(seq_len=64, history_len=32, channels=5)(
        _empty_state(32), rng=torch.Generator().manual_seed(1)
    )
    st_q = CausalLaggedSCMNode(history_len=32, num_hops=1, max_lag=2, edge_prob=1.0)(
        st_q, rng=torch.Generator().manual_seed(2)
    )
    st_q_rp = PackedMixtureNode(
        families={"rp": PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)},
        output_keys={"latent", "channel_contract"},
        schedule_mode="deterministic_quota",
        family_key="fqdag",
    )(st_q, rng=torch.Generator().manual_seed(3))
    adj = st_q.meta["causal_dag"]["adjacency"] != 0.0  # [B, C, C]
    gate = st_q.meta["causal_dag"].get("gate_edge_mask")
    if isinstance(gate, torch.Tensor):
        m_names = st_q.meta["causal_dag"]["mechanism_names"]
        m_ids = st_q.meta["causal_dag"]["mechanism_ids"]
        if "gate" in m_names:
            adj = adj | (gate.bool() & (m_ids == m_names.index("gate"))[:, :, None])
    cc_rp = st_q_rp.data["channel_contract"]
    reach = torch.eye(5, dtype=torch.bool)[None].expand(32, -1, -1).clone()
    for _ in range(4):
        reach = reach | (torch.bmm(reach.float(), adj.float()) > 0.0)
    desc = (reach & cc_rp.target_mask[:, None, :]).any(dim=2)
    assert int(cc_rp.known_future_mask.sum().item()) > 0
    assert not bool((cc_rp.known_future_mask & desc).any().item())

    # H2 (Codex H2 / Claude H1): direct Identity rename + CalendarMerge with custom link_state_key preserves non-genuine roles
    for role in ("independent_decoy", "consequence", "confounded_proxy"):
        st_cr = CalendarProfileNode(seq_len=64, history_len=32, channels=2, freq="h")(
            _empty_state(8), rng=torch.Generator().manual_seed(2201)
        )
        st_cr = LinkedDriversNode(
            seq_len=64, history_len=32, roles=("genuine_driver", role),
            out_key="cr_a", contract_out_key="cr_ac", link_state_key="links", emit_role_label=False,
        )(st_cr, rng=torch.Generator().manual_seed(2202))
        st_cr = IdentityCouplingNode(in_key="cr_a", out_key="cr_b", contract_key="cr_ac")(
            st_cr, rng=torch.Generator().manual_seed(2203)
        )
        st_cr = CalendarCovariateMergeNode(
            covariate_key="cr_b", covariate_contract_key="cr_ac", link_state_key="links",
        )(st_cr, rng=torch.Generator().manual_seed(2204))
        eff_base = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="cr_b", covariate_contract_key="cr_ac",
            link_state_key="links", out_key="ecr", contract_out_key="ecr_c", enable_lead=False,
        )(st_cr, rng=torch.Generator().manual_seed(2205))
        assert eff_base.meta["covariate_effects"]["genuine_indices"] == [0]
        st_do_cr = ProcessState(
            batch_size=st_cr.batch_size, device=st_cr.device,
            data=dict(st_cr.data), y=dict(st_cr.y), meta=dict(st_cr.meta),
            interventions=(InterventionSpec(target_channel=2 + 1, mode="zero"),),
        )
        eff_do = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="cr_b", covariate_contract_key="cr_ac",
            link_state_key="links", out_key="ecr", contract_out_key="ecr_c", enable_lead=False,
        )(st_do_cr, rng=torch.Generator().manual_seed(2205))
        assert float((eff_do.data["ecr"][:, :2, :] - eff_base.data["ecr"][:, :2, :]).abs().max().item()) == 0.0

    # Claude M1: Packed with all_families_ran_effects succeeds on mixed deferred/initialized consequence families
    st_cm1 = _empty_state(16)

    class _DefThenEff(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = LinkedDriversNode(
                seq_len=64, history_len=32, roles=("consequence",),
                out_key="cm1_c", contract_out_key="cm1_cc", emit_role_label=False, sample_origin=False,
            )(state, rng=rng)
            s = SpectralGPNode(seq_len=64, history_len=32, channels=2)(s, rng=rng)
            s.data["channel_contract"] = s.data["channel_contract"].replace(origin=s.data["cm1_cc"].origin)
            return CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="cm1_c", covariate_contract_key="cm1_cc",
                out_key="cm1_e", contract_out_key="cm1_ec", enable_lead=False,
            )(s, rng=rng)

    class _InitThenEff(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = SpectralGPNode(seq_len=64, history_len=32, channels=2)(state, rng=rng)
            s = LinkedDriversNode(
                seq_len=64, history_len=32, roles=("consequence",),
                out_key="cm1_c", contract_out_key="cm1_cc", emit_role_label=False, sample_origin=False,
            )(s, rng=rng)
            s.data["channel_contract"] = s.data["channel_contract"].replace(origin=s.data["cm1_cc"].origin)
            return CovariateEffectsNode(
                history_len=32, max_lag=4, covariate_key="cm1_c", covariate_contract_key="cm1_cc",
                out_key="cm1_e", contract_out_key="cm1_ec", enable_lead=False,
            )(s, rng=rng)

    st_cm1_pk = PackedMixtureNode(
        families={"def": _DefThenEff(), "init": _InitThenEff()}, weights=[0.5, 0.5],
        output_keys={"cm1_c", "cm1_cc", "cm1_e", "cm1_ec"}, family_key="fcm1",
    )(st_cm1, rng=torch.Generator().manual_seed(2206))
    assert st_cm1_pk.meta["_covariate_link_state_by_key"]["cm1_c"].get("__incompatible_roles__") is True

    # Codex M1 / Claude M2: deferred consequences honor per-row consequence_weight_range
    st_wr = _empty_state(16)
    st_wr.y["sel"] = torch.arange(16) % 2
    st_wr = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("consequence",), consequence_lag_range=(2, 2),
        consequence_weight_range=(0.1, 0.1), out_key="wa", contract_out_key="wa_c",
        emit_role_label=False, sample_origin=False,
    )(st_wr, rng=torch.Generator().manual_seed(2207))
    st_wr = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("consequence",), consequence_lag_range=(2, 2),
        consequence_weight_range=(5.0, 5.0), out_key="wb", contract_out_key="wb_c",
        emit_role_label=False, sample_origin=False,
    )(st_wr, rng=torch.Generator().manual_seed(2208))
    st_wr = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        st_wr, rng=torch.Generator().manual_seed(2209)
    )
    st_wr.data["channel_contract"] = st_wr.data["channel_contract"].replace(origin=st_wr.data["wa_c"].origin)

    class _PickWa(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="wa", out_key="wm", contract_key="wa_c")(state, rng=rng)
            s.data["wm_c"] = s.data["wa_c"]
            return s

    class _PickWb(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="wb", out_key="wm", contract_key="wb_c")(state, rng=rng)
            s.data["wm_c"] = s.data["wb_c"]
            return s

    for mode in ("switch", "packed"):
        if mode == "switch":
            st_wm = Switch(label_key="sel", cases={0: _PickWa(), 1: _PickWb()})(
                st_wr, rng=torch.Generator().manual_seed(2210)
            )
            fam0 = st_wm.y["sel"] == 0
        else:
            st_wm = PackedMixtureNode(
                families={"a": _PickWa(), "b": _PickWb()}, weights=[0.5, 0.5],
                output_keys={"wm", "wm_c"}, family_key="fwm",
            )(st_wr, rng=torch.Generator().manual_seed(2210))
            fam0 = st_wm.data["fwm"] == 0
        eb = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="wm", covariate_contract_key="wm_c",
            out_key="ew", contract_out_key="ew_c", enable_lead=False,
        )(st_wm, rng=torch.Generator().manual_seed(2211))
        st_dow = ProcessState(
            batch_size=st_wm.batch_size, device=st_wm.device,
            data=dict(st_wm.data), y=dict(st_wm.y), meta=dict(st_wm.meta),
            interventions=(InterventionSpec(target_channel=0, mode="shift", value=1.0, t_start=40, t_end=41),),
        )
        ed = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="wm", covariate_contract_key="wm_c",
            out_key="ew", contract_out_key="ew_c", enable_lead=False,
        )(st_dow, rng=torch.Generator().manual_seed(2211))
        resp = (ed.data["ew"][:, 2, 42] - eb.data["ew"][:, 2, 42]).abs() * (2.0 ** 0.5)
        assert torch.allclose(resp[fam0], torch.full_like(resp[fam0], 0.1), atol=1e-4)
        assert torch.allclose(resp[~fam0], torch.full_like(resp[~fam0], 5.0), atol=1e-4)

    # Codex M2 / Claude M3: mixed proxy initialization & mismatched consequence target widths raise explicitly
    st_px = _empty_state(16)
    st_px.y["sel"] = torch.arange(16) % 2
    st_px = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("confounded_proxy",), out_key="pa", contract_out_key="pa_c",
        emit_role_label=False, sample_origin=False,
    )(st_px, rng=torch.Generator().manual_seed(2212))
    st_px = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        st_px, rng=torch.Generator().manual_seed(2213)
    )
    st_px = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("confounded_proxy",), out_key="pb", contract_out_key="pb_c",
        emit_role_label=False, sample_origin=False,
    )(st_px, rng=torch.Generator().manual_seed(2214))

    class _PickPa(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="pa", out_key="pmx", contract_key="pa_c")(state, rng=rng)
            s.data["pmx_c"] = s.data["pa_c"]
            return s

    class _PickPb(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="pb", out_key="pmx", contract_key="pb_c")(state, rng=rng)
            s.data["pmx_c"] = s.data["pb_c"]
            return s

    with pytest.raises(ValueError, match="mixed initialized and deferred 'proxy_target_weights'"):
        Switch(label_key="sel", cases={0: _PickPa(), 1: _PickPb()})(
            st_px, rng=torch.Generator().manual_seed(2215)
        )
    with pytest.raises(ValueError, match="mixed initialized and deferred 'proxy_target_weights'"):
        PackedMixtureNode(
            families={"a": _PickPa(), "b": _PickPb()}, weights=[0.5, 0.5],
            output_keys={"pmx", "pmx_c"}, family_key="fpmx",
        )(st_px, rng=torch.Generator().manual_seed(2215))

    # Mismatched consequence target widths (2 vs 3 targets)
    st_cw = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(16), rng=torch.Generator().manual_seed(2216)
    )
    st_cw.y["sel"] = torch.arange(16) % 2
    st_cw = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("consequence",), out_key="cwa", contract_out_key="cwa_c",
        emit_role_label=False, sample_origin=False,
    )(st_cw, rng=torch.Generator().manual_seed(2217))
    st_cw = SpectralGPNode(seq_len=64, history_len=32, channels=3, out_key="lat3", contract_out_key="lat3_c")(
        st_cw, rng=torch.Generator().manual_seed(2218)
    )
    st_cw = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("consequence",), target_key="lat3", target_contract_key="lat3_c",
        out_key="cwb", contract_out_key="cwb_c", emit_role_label=False, sample_origin=False,
    )(st_cw, rng=torch.Generator().manual_seed(2219))

    class _PickCwa(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="cwa", out_key="cwm", contract_key="cwa_c")(state, rng=rng)
            s.data["cwm_c"] = s.data["cwa_c"]
            return s

    class _PickCwb(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="cwb", out_key="cwm", contract_key="cwb_c")(state, rng=rng)
            s.data["cwm_c"] = s.data["cwb_c"]
            return s

    with pytest.raises(ValueError, match="incompatible 'consequence_lags' shapes"):
        Switch(label_key="sel", cases={0: _PickCwa(), 1: _PickCwb()})(
            st_cw, rng=torch.Generator().manual_seed(2220)
        )
    with pytest.raises(ValueError, match="incompatible 'consequence_lags' shapes"):
        PackedMixtureNode(
            families={"a": _PickCwa(), "b": _PickCwb()}, weights=[0.5, 0.5],
            output_keys={"cwm", "cwm_c"}, family_key="fcwm",
        )(st_cw, rng=torch.Generator().manual_seed(2220))

    # Codex M4 / Claude L2: all batch-leading covariate_effects tensors are sliced in Packed sub-batches
    st_s2 = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(2221)
    )
    st_s2 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("genuine_driver", "genuine_driver"),
        out_key="s2", contract_out_key="s2_c", emit_role_label=False,
    )(st_s2, rng=torch.Generator().manual_seed(2222))
    st_s2 = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="s2", covariate_contract_key="s2_c",
        out_key="es2", contract_out_key="es2_c", enable_lead=False,
    )(st_s2, rng=torch.Generator().manual_seed(2223))

    class _CheckAllSlices(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            eff_m = state.meta["covariate_effects"]
            for k in ("edge_mask", "effective_edge_mask", "mode_ids", "edge_lags", "edge_leads", "use_lead", "partner_indices_by_row"):
                assert eff_m[k].shape[0] == state.batch_size
            s = IdentityCouplingNode(in_key="es2", out_key="es2o", contract_key="es2_c")(state, rng=rng)
            s.data["es2o_c"] = s.data["es2_c"]
            return s

    _ = PackedMixtureNode(
        families={"a": _CheckAllSlices(), "b": _CheckAllSlices()}, weights=[0.5, 0.5],
        output_keys={"es2o", "es2o_c"}, family_key="fs2",
    )(st_s2, rng=torch.Generator().manual_seed(2224))

    # Codex L1 / Claude L3: Switch provenance tags match actual case_id
    st_tg = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(2225)
    )
    st_tg.y["sel"] = torch.ones((8,), dtype=torch.int64)
    st_tg_sw = Switch(
        label_key="sel",
        cases={
            0: PackedMixtureNode(families={"a": IdentityCouplingNode(in_key="latent", out_key="to", contract_key="channel_contract")}, output_keys={"to"}, family_key="fpt"),
            1: PackedMixtureNode(families={"b": IdentityCouplingNode(in_key="latent", out_key="to", contract_key="channel_contract")}, output_keys={"to"}, family_key="fpt"),
        },
    )(st_tg, rng=torch.Generator().manual_seed(2226))
    assert any(k.startswith("switch.case_1.") for k in st_tg_sw.meta.get("packed_mixtures", {}))
    assert not any(k.startswith("switch.case_0.") for k in st_tg_sw.meta.get("packed_mixtures", {}))


def test_r20_round21_fluid_queue_owner_reevict_scope_standalone_slice_and_bounds() -> None:
    """Round-21 regression tests for R20 Codex H1/M1-M4/L1-L2, Claude H1/M1/L1, Seat 1 H1/M1-M3."""
    from aiono.core.types import Observation
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
    )
    from aiono.processes.gp import SpectralGPNode
    from aiono.processes.graph import PackedMixtureNode, Parallel, ProcessNode, Scope, Switch
    from aiono.processes.roots_v2 import FluidQueueNode

    # H1 (Codex H1 / L3 / Claude L2): Packed replacement reassembles observable_ids matching independent oracle
    st_fq0 = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(256), rng=torch.Generator().manual_seed(1)
    )
    st_fq0.data["row_id"] = torch.arange(256, dtype=torch.int64)
    oracle_oids = torch.empty((256, 2), dtype=torch.int64)

    class _CapFq(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(state, rng=rng)
            oracle_oids[state.data["row_id"]] = s.meta["fluid_queue_coupled"]["observable_ids"]
            return s

    st_fq = PackedMixtureNode(
        families={"q": _CapFq()},
        output_keys={"latent", "channel_contract"},
        schedule_mode="deterministic_quota",
        family_key="fq_rep",
    )(st_fq0, rng=torch.Generator().manual_seed(3))
    st_fq_rp = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
        st_fq, rng=torch.Generator().manual_seed(5)
    )
    speed_idx = st_fq.meta["fluid_queue_coupled"]["observable_names"].index("speed")
    kf_fq = st_fq_rp.data["channel_contract"].known_future_mask
    assert int(kf_fq.sum().item()) > 0
    assert not bool((kf_fq & (oracle_oids != speed_idx)).any().item())

    # Ambiguous replacement (one family coupled queue, one non-queue GP) marks __stale__ -> 0 KF leaks
    st_fq_mix = PackedMixtureNode(
        families={
            "q": FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
            "g": SpectralGPNode(seq_len=64, history_len=32, channels=2),
        },
        weights=[0.5, 0.5],
        output_keys={"latent", "channel_contract"},
        family_key="fq_mix",
    )(st_fq, rng=torch.Generator().manual_seed(6))
    assert st_fq_mix.meta["fluid_queue_coupled"].get("__stale__") is True
    st_fq_mix_rp = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
        st_fq_mix, rng=torch.Generator().manual_seed(7)
    )
    assert not bool(st_fq_mix_rp.data["channel_contract"].known_future_mask.any().item())

    # M1 / Claude H1 / Seat 1 H1: full re-eviction (2nd SCM or 2nd Packed) clears stale partial row mask
    st_ev = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(2301)
    )
    st_ev.y["sel"] = torch.arange(8) % 2
    st_ev = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("price",), known_future_prob=1.0,
        out_key="pv", contract_out_key="pv_c",
    )(st_ev, rng=torch.Generator().manual_seed(2302))

    class _IdPv(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="pv", out_key="pvo", contract_key="pv_c")(state, rng=rng)
            s.data["pvo_c"] = s.data["pv_c"]
            return s

    class _ScmPv(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s_in = ProcessState(
                batch_size=state.batch_size, device=state.device,
                data={**state.data, "pv_tc": state.data["pv_c"]},
                y=dict(state.y), meta=dict(state.meta),
            )
            s = CausalLaggedSCMNode(
                history_len=32, num_hops=1, max_lag=2, edge_prob=1.0,
                in_key="pv", out_key="pvo", contract_key="pv_tc",
            )(s_in, rng=rng)
            s.data["pvo_c"] = s.data.pop("pv_tc")
            return s

    for mode in ("switch", "packed"):
        if mode == "switch":
            st_mix = Switch(label_key="sel", cases={0: _IdPv(), 1: _ScmPv()})(
                st_ev, rng=torch.Generator().manual_seed(2303)
            )
            id_rows = st_mix.y["sel"] == 0
        else:
            st_mix = PackedMixtureNode(
                families={"id": _IdPv(), "scm": _ScmPv()}, weights=[0.5, 0.5],
                output_keys={"pvo", "pvo_c"}, family_key="fev",
            )(st_ev, rng=torch.Generator().manual_seed(2303))
            id_rows = st_mix.data["fev"] == 0

        # M3 / Seat 1 M3: standalone Forecast handles partial eviction without crashing
        pre_st = st_mix.data["pvo"].clone()
        st_sfc = CovariateForecastNode(in_key="pvo", contract_key="pvo_c", out_key="pvo_fc")(
            st_mix, rng=torch.Generator().manual_seed(2304)
        )
        assert torch.equal(st_sfc.data["pvo_fc"][id_rows, :, 32:], pre_st[id_rows, :, 32:])
        assert bool((st_sfc.data["pvo_fc"][~id_rows, :, 32:] != pre_st[~id_rows, :, 32:]).any(dim=2).all().item())

        # M4 / Seat 1 M1: Observation.slice_batch slices _forecast_exact_evicted_rows_by_key
        obs = Observation(
            x=st_mix.data["pvo"],
            contract=st_mix.data["pvo_c"],
            y={},
            meta={"process": st_mix.meta},
        )
        sub_obs = obs.slice_batch(torch.tensor([3, 0, 3]))
        assert tuple(sub_obs.meta["process"]["_forecast_exact_evicted_rows_by_key"]["pvo"].shape) == (3,)

        # Full re-eviction via second in-place SCM clears partial row mask so ALL rows get noised
        st_re = CausalLaggedSCMNode(
            history_len=32, num_hops=1, max_lag=2, edge_prob=1.0,
            in_key="pvo", out_key="pvo", contract_key="pvo_c",
        )(st_mix, rng=torch.Generator().manual_seed(2305))
        assert "pvo" not in st_re.meta.get("_forecast_exact_evicted_rows_by_key", {})
        st_re_eff = CovariateEffectsNode(
            history_len=32, max_lag=4, covariate_key="pvo", covariate_contract_key="pvo_c",
            out_key="ere", contract_out_key="ere_c", enable_lead=False,
        )(st_re, rng=torch.Generator().manual_seed(2306))
        pre_re = st_re_eff.data["ere"].clone()
        st_re_fc = CovariateForecastNode(in_key="ere", contract_key="ere_c", out_key="ere_fc")(
            st_re_eff, rng=torch.Generator().manual_seed(2307)
        )
        assert bool((st_re_fc.data["ere_fc"][:, 2:, 32:] != pre_re[:, 2:, 32:]).any(dim=2).all().item())

    # M2 / Claude M1 / Seat 1 M2: Scope & Parallel preserve per-row eviction masks under namespaced keys
    st_sc = Scope(
        prefix="sc",
        op=Switch(label_key="sel", cases={0: _IdPv(), 1: _ScmPv()}),
    )(st_ev, rng=torch.Generator().manual_seed(2308))
    assert "sc.pvo" in st_sc.meta.get("_forecast_exact_evicted_rows_by_key", {})
    st_sc_eff = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="sc.pvo", covariate_contract_key="sc.pvo_c",
        out_key="esc", contract_out_key="esc_c", enable_lead=False,
    )(st_sc, rng=torch.Generator().manual_seed(2309))
    pre_sc = st_sc_eff.data["esc"].clone()
    st_sc_fc = CovariateForecastNode(in_key="esc", contract_key="esc_c", out_key="esc_fc")(
        st_sc_eff, rng=torch.Generator().manual_seed(2310)
    )
    sc_id = st_ev.y["sel"] == 0
    assert torch.equal(st_sc_fc.data["esc_fc"][sc_id, 2:, 32:], pre_sc[sc_id, 2:, 32:])
    assert bool((st_sc_fc.data["esc_fc"][~sc_id, 2:, 32:] != pre_sc[~sc_id, 2:, 32:]).any(dim=2).all().item())

    st_pa = Parallel(
        branches={"pa": Switch(label_key="sel", cases={0: _IdPv(), 1: _ScmPv()})},
    )(st_ev, rng=torch.Generator().manual_seed(2311))
    assert "pa.pvo" in st_pa.meta.get("_forecast_exact_evicted_rows_by_key", {})

    # Codex L1: float32 overflow/underflow consequence_weight_range rejected cleanly; tiny span preserved in float64
    with pytest.raises(ValueError, match=r"\[1e-30, 1e30\]"):
        LinkedDriversNode(seq_len=64, history_len=32, roles=("consequence",), consequence_weight_range=(1e40, 1e40))
    with pytest.raises(ValueError, match=r"\[1e-30, 1e30\]"):
        LinkedDriversNode(seq_len=64, history_len=32, roles=("consequence",), consequence_weight_range=(1e-50, 1e-50))
    st_f64 = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("consequence",), consequence_weight_range=(1.0, 1.00000001),
        emit_role_label=False,
    )(_empty_state(4), rng=torch.Generator().manual_seed(2312))
    assert st_f64.data["_covariate_link_state"]["consequence_weight_bounds"].dtype == torch.float64


def test_r21_round22_crosskey_queue_inplace_nested_switch_valmode_and_f64_weights() -> None:
    """Round-22 regression tests for R21 Codex H1-H2/M1-M2/L1-L3 and Claude H1/L1-L3."""
    from aiono.core.types import InterventionSpec
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode, VariableChannelCountNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
    )
    from aiono.processes.gp import SpectralGPNode
    from aiono.processes.graph import PackedMixtureNode, Parallel, ProcessNode, Scope, Switch
    from aiono.processes.roots_v2 import FluidQueueNode

    # H1 (Codex H1 / Claude H1): cross-key rename onto queue's key marks fluid_queue_coupled __stale__ (0 leaks)
    for route in ("top", "scope", "parallel", "var_ch", "post_packed"):
        if route == "scope":
            st_x = Scope(
                prefix="scq",
                op=FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, out_key="aux", contract_out_key="aux_c"),
            )(_empty_state(64), rng=torch.Generator().manual_seed(2401))
            aux_k, aux_ck = "scq.aux", "scq.aux_c"
        elif route == "parallel":
            st_x = Parallel(
                branches={"paq": FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, out_key="aux", contract_out_key="aux_c")},
            )(_empty_state(64), rng=torch.Generator().manual_seed(2401))
            aux_k, aux_ck = "paq.aux", "paq.aux_c"
        else:
            st_x = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, out_key="aux", contract_out_key="aux_c")(
                _empty_state(64), rng=torch.Generator().manual_seed(2401)
            )
            aux_k, aux_ck = "aux", "aux_c"
        st_x = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
            st_x, rng=torch.Generator().manual_seed(2402)
        )
        if route == "post_packed":
            st_x = PackedMixtureNode(
                families={"q": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract")},
                output_keys={"latent", "channel_contract"}, family_key="fxp",
            )(st_x, rng=torch.Generator().manual_seed(2403))
        if route == "var_ch":
            st_x = VariableChannelCountNode(in_key=aux_k, out_key="latent", contract_key=aux_ck, min_channels=2)(
                st_x, rng=torch.Generator().manual_seed(2404)
            )
            st_x.data["channel_contract"] = st_x.data[aux_ck]
        else:
            st_x = IdentityCouplingNode(in_key=aux_k, out_key="latent", contract_key=aux_ck)(
                st_x, rng=torch.Generator().manual_seed(2404)
            )
        assert st_x.meta["fluid_queue_coupled"].get("__stale__") is True
        if route != "var_ch":
            st_x_rp = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
                st_x, rng=torch.Generator().manual_seed(2405)
            )
            assert not bool(st_x_rp.data["channel_contract"].known_future_mask.any().item())

    # H2 (Codex H2): Packed in-place output mutation invalidates fluid_queue_coupled (0 KF leaks)
    st_ip = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(64), rng=torch.Generator().manual_seed(2406)
    )

    class _MutateInPlace(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            x = state.data["latent"]
            x[:, 1, :] = x[:, 0, :]
            return state

    st_ip_pk = PackedMixtureNode(
        families={"m": _MutateInPlace()}, output_keys={"latent", "channel_contract"}, family_key="fip",
    )(st_ip, rng=torch.Generator().manual_seed(2407))
    assert st_ip_pk.meta["fluid_queue_coupled"].get("__stale__") is True
    st_ip_rp = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
        st_ip_pk, rng=torch.Generator().manual_seed(2408)
    )
    assert not bool(st_ip_rp.data["channel_contract"].known_future_mask.any().item())

    # M2 (Codex M2): validate_branch_isolation=False matches True for unchanged Identity on coupled queue
    kf_counts = []
    for val_iso in (True, False):
        st_vm = PackedMixtureNode(
            families={"id": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract")},
            output_keys={"latent", "channel_contract"}, family_key="fvm",
            validate_branch_isolation=val_iso,
        )(st_ip, rng=torch.Generator().manual_seed(2409))
        assert not st_vm.meta["fluid_queue_coupled"].get("__stale__", False)
        st_vm_rp = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
            st_vm, rng=torch.Generator().manual_seed(2410)
        )
        kf_counts.append(int(st_vm_rp.data["channel_contract"].known_future_mask.sum().item()))
    assert kf_counts[0] > 0 and kf_counts[0] == kf_counts[1]

    # Claude L1: direct Switch queue reconciliation matches per-row independent oracle and stays conservatively disqualified
    st_swq = _empty_state(128)
    st_swq.y["sel"] = torch.arange(128) % 2
    sw_oracle = torch.empty((128, 2), dtype=torch.int64)

    class _CapSwQ(ProcessNode):
        def __init__(self, case_mask: torch.Tensor) -> None:
            super().__init__()
            self._m = case_mask

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(state, rng=rng)
            sw_oracle[self._m] = s.meta["fluid_queue_coupled"]["observable_ids"][self._m]
            return s

    st_swq_out = Switch(
        label_key="sel",
        cases={
            0: _CapSwQ(st_swq.y["sel"] == 0),
            1: _CapSwQ(st_swq.y["sel"] == 1),
        },
    )(st_swq, rng=torch.Generator().manual_seed(2411))
    swq_fq = st_swq_out.meta["fluid_queue_coupled"]
    assert torch.equal(swq_fq["observable_ids"], sw_oracle)
    assert swq_fq["source_id"] == st_swq_out.meta["_signal_source_id"]["latent"]
    st_swq_rp = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
        st_swq_out, rng=torch.Generator().manual_seed(2412)
    )
    assert not bool(st_swq_rp.data["channel_contract"].known_future_mask.any().item())

    # M1 (Codex M1): nested Switch routing every selected row through SCM clears partial mask -> 0 exact rows
    st_ns = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        _empty_state(8), rng=torch.Generator().manual_seed(2413)
    )
    st_ns.y["outer"] = torch.arange(8) % 2
    st_ns.y["inner"] = torch.arange(8) % 2
    st_ns = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("price",), known_future_prob=1.0,
        out_key="ns_p", contract_out_key="ns_pc",
    )(st_ns, rng=torch.Generator().manual_seed(2414))

    class _IdNs(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="ns_p", out_key="ns_o", contract_key="ns_pc")(state, rng=rng)
            s.data["ns_oc"] = s.data["ns_pc"]
            return s

    class _ScmNs(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s_in = ProcessState(
                batch_size=state.batch_size, device=state.device,
                data={**state.data, "ns_tc": state.data["ns_pc"]},
                y=dict(state.y), meta=dict(state.meta),
            )
            s = CausalLaggedSCMNode(
                history_len=32, num_hops=1, max_lag=2, edge_prob=1.0,
                in_key="ns_p", out_key="ns_o", contract_key="ns_tc",
            )(s_in, rng=rng)
            s.data["ns_oc"] = s.data.pop("ns_tc")
            return s

    st_ns_out = Switch(
        label_key="outer",
        cases={
            0: Switch(label_key="inner", cases={0: _ScmNs(), 1: _IdNs()}),
            1: Switch(label_key="inner", cases={0: _IdNs(), 1: _ScmNs()}),
        },
    )(st_ns, rng=torch.Generator().manual_seed(2415))
    assert "ns_o" not in st_ns_out.meta.get("_forecast_exact_evicted_rows_by_key", {})
    st_ns_eff = CovariateEffectsNode(
        history_len=32, max_lag=4, covariate_key="ns_o", covariate_contract_key="ns_oc",
        out_key="ns_e", contract_out_key="ns_ec", enable_lead=False,
    )(st_ns_out, rng=torch.Generator().manual_seed(2416))
    pre_ns = st_ns_eff.data["ns_e"].clone()
    st_ns_fc = CovariateForecastNode(
        in_key="ns_e", contract_key="ns_ec", out_key="ns_fc", keep_exact_families=("price",),
    )(st_ns_eff, rng=torch.Generator().manual_seed(2417))
    assert bool((st_ns_fc.data["ns_fc"][:, 2:, 32:] != pre_ns[:, 2:, 32:]).any(dim=2).all().item())

    # Codex L1 & L2: extreme weights rejected; homogeneous tiny span samples in float64 without collapsing
    for bad in ((1e-45, 1e-45), (3e38, 3e38)):
        with pytest.raises(ValueError, match=r"\[1e-30, 1e30\]"):
            LinkedDriversNode(seq_len=64, history_len=32, roles=("consequence",), consequence_weight_range=bad)
    st_tw = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("consequence",), consequence_lag_range=(1, 1),
        consequence_weight_range=(1.00000005, 1.00000007), emit_role_label=False, sample_origin=False,
    )(_empty_state(128), rng=torch.Generator().manual_seed(2418))
    st_tw = SpectralGPNode(seq_len=64, history_len=32, channels=1)(
        st_tw, rng=torch.Generator().manual_seed(2419)
    )
    st_tw.data["channel_contract"] = st_tw.data["channel_contract"].replace(origin=st_tw.data["covariate_contract"].origin)
    tw_b = CovariateEffectsNode(history_len=32, max_lag=4, out_key="tw_e", contract_out_key="tw_ec", enable_lead=False)(
        st_tw, rng=torch.Generator().manual_seed(2420)
    )
    st_tw_do = ProcessState(
        batch_size=128, device=st_tw.device, data=dict(st_tw.data), y=dict(st_tw.y), meta=dict(st_tw.meta),
        interventions=(InterventionSpec(target_channel=0, mode="shift", value=1.0, t_start=40, t_end=41),),
    )
    tw_d = CovariateEffectsNode(history_len=32, max_lag=4, out_key="tw_e", contract_out_key="tw_ec", enable_lead=False)(
        st_tw_do, rng=torch.Generator().manual_seed(2420)
    )
    mags = (tw_d.data["tw_e"][:, 1, 41] - tw_b.data["tw_e"][:, 1, 41]).abs()
    assert int((mags > 1.0).sum().item()) > 30


def test_r22_round23_fq_sha256_lineage_diagnostics_unrelated_wrappers_and_eager_f64() -> None:
    """Round-23 regression tests for R22 Codex H1-H2/M1-M2/L1-L2 and Claude M1/L1-L3."""
    from aiono.processes.coupling import IdentityCouplingNode
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateForecastNode,
        LinkedDriversNode,
        PostCouplingRolePlanner,
    )
    from aiono.processes.gp import SpectralGPNode
    from aiono.processes.graph import PackedMixtureNode, ProcessNode, Switch
    from aiono.processes.roots_v2 import FluidQueueNode

    # H1 (Codex H1 / Claude L3): CovariateDriversNode / SpectralGPNode overwriting latent invalidate queue provenance
    st_ov = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(128), rng=torch.Generator().manual_seed(2501)
    )
    st_ov.y["sel"] = torch.arange(128) % 2
    st_cd = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("price",), known_future_prob=0.0,
        out_key="latent", contract_out_key="channel_contract",
    )(st_ov, rng=torch.Generator().manual_seed(2502))
    for route_st in (
        PackedMixtureNode(
            families={"id": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract")},
            output_keys={"latent", "channel_contract"}, family_key="fcdp",
        )(st_cd, rng=torch.Generator().manual_seed(2503)),
        Switch(
            label_key="sel",
            cases={
                0: IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract"),
                1: IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract"),
            },
        )(st_cd, rng=torch.Generator().manual_seed(2503)),
        IdentityCouplingNode(in_key="latent", out_key="lat_ren", contract_key="channel_contract")(
            st_cd, rng=torch.Generator().manual_seed(2503)
        ),
    ):
        assert route_st.meta["fluid_queue_coupled"].get("__stale__") is True
        in_k = "lat_ren" if "lat_ren" in route_st.data else "latent"
        rp = PostCouplingRolePlanner(
            seq_len=64, history_len=32, known_future_prob=1.0, in_key=in_k, out_key=in_k,
        )(route_st, rng=torch.Generator().manual_seed(2504))
        assert not bool(rp.data["channel_contract"].known_future_mask.any().item())

    st_gp = SpectralGPNode(seq_len=64, history_len=32, channels=2)(
        st_ov, rng=torch.Generator().manual_seed(2505)
    )
    assert st_gp.meta["fluid_queue_coupled"].get("__stale__") is True

    # H2 (Codex H2): SHA-256 provenance catches shallow-copy + mutate, fresh queue + mutate, and nested Packed + mutate
    st_fq = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(128), rng=torch.Generator().manual_seed(2506)
    )

    class _ShallowMut(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            state.meta["fluid_queue_coupled"] = dict(state.meta["fluid_queue_coupled"])
            x = state.data["latent"]
            x[:, 1, :] = x[:, 0, :]
            return state

    class _FreshMut(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(state, rng=rng)
            x = s.data["latent"]
            x[:, 1, :] = x[:, 0, :]
            return s

    inner_id = PackedMixtureNode(
        families={"id": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract")},
        output_keys={"latent", "channel_contract"}, family_key="fin_fq",
    )

    class _NestedMut(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = inner_id(state, rng=rng)
            x = s.data["latent"]
            x[:, 1, :] = x[:, 0, :]
            return s

    for val_iso in (True, False):
        for fam_cls in (_ShallowMut, _FreshMut, _NestedMut):
            st_m = PackedMixtureNode(
                families={"m": fam_cls()}, output_keys={"latent", "channel_contract"},
                family_key="fm_fq", validate_branch_isolation=val_iso,
            )(st_fq, rng=torch.Generator().manual_seed(2507))
            assert st_m.meta["fluid_queue_coupled"].get("__stale__") is True
            rp_m = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
                st_m, rng=torch.Generator().manual_seed(2508)
            )
            assert not bool(rp_m.data["channel_contract"].known_future_mask.any().item())

    # Claude M1: unrelated Switch / Packed writing aux2 does NOT re-mint fluid_queue_coupled source_id
    st_un = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(32), rng=torch.Generator().manual_seed(2509)
    )
    st_un = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=0.5)(
        st_un, rng=torch.Generator().manual_seed(2510)
    )
    st_un = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=2, families=("gauss",),
        out_key="cov_u", contract_out_key="cov_uc",
    )(st_un, rng=torch.Generator().manual_seed(2511))
    src_lat0 = st_un.meta["_signal_source_id"]["latent"]
    st_un.y["sel"] = torch.arange(32) % 2
    st_un_sw = Switch(
        label_key="sel",
        cases={
            0: SpectralGPNode(seq_len=64, history_len=32, channels=1, out_key="aux2", contract_out_key="aux2_c"),
            1: SpectralGPNode(seq_len=64, history_len=32, channels=1, out_key="aux2", contract_out_key="aux2_c"),
        },
    )(st_un, rng=torch.Generator().manual_seed(2512))
    assert st_un_sw.meta["_signal_source_id"]["latent"] == src_lat0

    class _Aux2Pk(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = IdentityCouplingNode(in_key="cov_u", out_key="aux2", contract_key="cov_uc")(state, rng=rng)
            s.data["aux2_c"] = s.data["cov_uc"]
            return s

    st_un_pk = PackedMixtureNode(
        families={"a": _Aux2Pk()}, output_keys={"aux2", "aux2_c"}, family_key="faux",
    )(st_un, rng=torch.Generator().manual_seed(2513))
    assert st_un_pk.meta["_signal_source_id"]["latent"] == src_lat0
    # Confirm custom keep_exact_families works on cov_u after unrelated Packed wrapper
    _ = CovariateForecastNode(
        in_key="cov_u", contract_key="cov_uc", out_key="cov_ufc", keep_exact_families=("gauss",),
    )(st_un_pk, rng=torch.Generator().manual_seed(2514))

    # Codex M1 / Claude L1: synchronized source_id & _signal_source_tokens survive Packed -> Identity rename -> Planner
    st_sy = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(256), rng=torch.Generator().manual_seed(2515)
    )
    st_sy_pk = PackedMixtureNode(
        families={"q": FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)},
        output_keys={"latent", "channel_contract"}, schedule_mode="deterministic_quota", family_key="fsy",
    )(st_sy, rng=torch.Generator().manual_seed(2516))
    sid_sy = st_sy_pk.meta["_signal_source_id"]["latent"]
    assert ("id", sid_sy) in st_sy_pk.meta["_signal_source_tokens"]["latent"]
    st_sy_ren = IdentityCouplingNode(in_key="latent", out_key="x_ren", contract_key="channel_contract")(
        st_sy_pk, rng=torch.Generator().manual_seed(2517)
    )
    st_sy_rp = PostCouplingRolePlanner(
        seq_len=64, history_len=32, known_future_prob=1.0, in_key="x_ren", out_key="x_ren",
    )(st_sy_ren, rng=torch.Generator().manual_seed(2518))
    assert int(st_sy_rp.data["channel_contract"].known_future_mask.sum().item()) > 0
    sy_oids = st_sy_pk.meta["fluid_queue_coupled"]["observable_ids"]
    sy_spd = st_sy_pk.meta["fluid_queue_coupled"]["observable_names"].index("speed")
    assert not bool((st_sy_rp.data["channel_contract"].known_future_mask & (sy_oids != sy_spd)).any().item())

    # Codex M2: fluid_queue.observable_ids is sliced inside Packed AND matches reassembled coupled & tier1_params
    seen_fq_shapes: list[tuple[int, ...]] = []

    class _CheckFqDiag(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            seen_fq_shapes.append(tuple(state.meta["fluid_queue"]["observable_ids"].shape))
            return FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(state, rng=rng)

    st_d2 = PackedMixtureNode(
        families={"a": _CheckFqDiag(), "b": _CheckFqDiag()}, weights=[0.5, 0.5],
        output_keys={"latent", "channel_contract"}, schedule_mode="deterministic_quota", family_key="fd2",
    )(st_sy, rng=torch.Generator().manual_seed(2519))
    assert seen_fq_shapes == [(128, 2), (128, 2)]
    assert torch.equal(st_d2.meta["fluid_queue"]["observable_ids"], st_d2.meta["fluid_queue_coupled"]["observable_ids"])
    assert torch.equal(
        st_d2.meta["tier1_params"]["FluidQueueNode"]["observable_ids"],
        st_d2.meta["fluid_queue_coupled"]["observable_ids"],
    )

    # Codex L1: eager LinkedDriversNode narrow-range consequence_weight_range samples in float64
    st_eg = SpectralGPNode(seq_len=64, history_len=32, channels=1)(
        _empty_state(256), rng=torch.Generator().manual_seed(2520)
    )
    st_eg = LinkedDriversNode(
        seq_len=64, history_len=32, roles=("consequence",), consequence_lag_range=(1, 1),
        consequence_weight_range=(1.00000005, 1.00000007), emit_role_label=False, sample_origin=False,
    )(st_eg, rng=torch.Generator().manual_seed(2521))
    cw_eg = st_eg.data["_covariate_link_state"]["consequence_weights"].abs().reshape(-1)
    assert int((cw_eg > 1.0).sum().item()) > 80


def test_r23_round24_tokens_obs_digest_contract_revoke_vcc_passthrough_and_t1() -> None:
    """Round-24 regression tests for R23 Seat 1 H, Codex H1-H2/M1-M3/L1, and Claude M1/L1-L2."""
    from aiono.core.types import ModelInput
    from aiono.processes import graph as graph_mod
    from aiono.processes.coupling import IdentityCouplingNode, VariableChannelCountNode
    from aiono.processes.covariates import (
        CovariateEffectsNode,
        CovariateForecastNode,
        PostCouplingRolePlanner,
    )
    from aiono.processes.graph import PackedMixtureNode, ProcessGraph, ProcessNode, Switch
    from aiono.processes.roots_v2 import FluidQueueNode
    from aiono.views.dense import DenseLatentView

    # Seat 1 High: Packed/Switch wrapping a FluidQueue driver preserves ancestor tokens for Effects lead/reuse checks
    def _mk_eff_base() -> ProcessState:
        s = FluidQueueNode(seq_len=64, history_len=32, channels=1, out_key="tgt")(
            _empty_state(16), rng=torch.Generator().manual_seed(2601)
        )
        s = FluidQueueNode(seq_len=64, history_len=32, channels=2, out_key="q", contract_out_key="q_c", coupled_observables=True)(
            s, rng=torch.Generator().manual_seed(2602)
        )
        s = CovariateEffectsNode(
            history_len=32,
            target_key="tgt", covariate_key="q", out_key="e1",
            target_contract_key="channel_contract", covariate_contract_key="q_c", contract_out_key="e1_c",
            lead_prob=0.0,
        )(s, rng=torch.Generator().manual_seed(2603))
        s.y["sel"] = torch.arange(16) % 2
        return s

    st_e_pk = PackedMixtureNode(
        families={"id": IdentityCouplingNode(in_key="q", out_key="q", contract_key="q_c")},
        output_keys={"q", "q_c"}, family_key="fe_pk",
    )(_mk_eff_base(), rng=torch.Generator().manual_seed(2604))
    q_toks_pk = set(st_e_pk.meta["_signal_source_tokens"]["q"])
    assert q_toks_pk & set(st_e_pk.meta["_used_effects_source_ids"])
    assert q_toks_pk & set(st_e_pk.meta["_signal_source_tokens"]["e1"])
    st_e_sw = Switch(
        label_key="sel",
        cases={
            0: IdentityCouplingNode(in_key="q", out_key="q2", contract_key="q_c"),
            1: IdentityCouplingNode(in_key="q", out_key="q2", contract_key="q_c"),
        },
    )(_mk_eff_base(), rng=torch.Generator().manual_seed(2606))
    q2_toks_sw = set(st_e_sw.meta["_signal_source_tokens"]["q2"])
    assert q2_toks_sw & set(st_e_sw.meta["_used_effects_source_ids"])
    assert q2_toks_sw & set(st_e_sw.meta["_signal_source_tokens"]["e1"])
    # Verify CovariateEffectsNode(enable_lead=True, lead_prob=1.0) detects reused/self-target tokens on both Packed and Switch
    qc_kf = st_e_pk.data["q_c"]
    st_e_pk.data["q_c"] = qc_kf.replace(
        target_mask=torch.zeros_like(qc_kf.target_mask),
        known_future_mask=torch.ones_like(qc_kf.known_future_mask),
        future_cutoff=torch.full_like(qc_kf.future_cutoff, qc_kf.obs_mask.shape[2]),
    )
    st_e2_pk = CovariateEffectsNode(
        history_len=32,
        target_key="e1", covariate_key="q", out_key="e2",
        target_contract_key="e1_c", covariate_contract_key="q_c", contract_out_key="e2_c",
        enable_lead=True, lead_prob=1.0,
    )(st_e_pk, rng=torch.Generator().manual_seed(2605))
    assert st_e2_pk.meta.get("_has_anticipatory_effects") is True
    qc_kf_sw = st_e_sw.data["q_c"]
    st_e_sw.data["q_c"] = qc_kf_sw.replace(
        target_mask=torch.zeros_like(qc_kf_sw.target_mask),
        known_future_mask=torch.ones_like(qc_kf_sw.known_future_mask),
        future_cutoff=torch.full_like(qc_kf_sw.future_cutoff, qc_kf_sw.obs_mask.shape[2]),
    )
    st_e2_sw = CovariateEffectsNode(
        history_len=32,
        target_key="e1", covariate_key="q2", out_key="e2",
        target_contract_key="e1_c", covariate_contract_key="q_c", contract_out_key="e2_c",
        enable_lead=True, lead_prob=1.0,
    )(st_e_sw, rng=torch.Generator().manual_seed(2607))
    assert st_e2_sw.meta.get("_has_anticipatory_effects") is True

    # Codex H1: isolated diagnostic observable_ids AND digest-bound authoritative observable_ids/names
    st_h1 = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(64), rng=torch.Generator().manual_seed(2608)
    )
    auth_ids_before = st_h1.meta["fluid_queue_coupled"]["observable_ids"].clone()
    st_h1.meta["fluid_queue"]["observable_ids"].copy_(torch.roll(auth_ids_before, shifts=1, dims=0))
    assert torch.equal(st_h1.meta["fluid_queue_coupled"]["observable_ids"], auth_ids_before)
    st_h1_bad_ids = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(64), rng=torch.Generator().manual_seed(2608)
    )
    st_h1_bad_ids.meta["fluid_queue_coupled"]["observable_ids"].copy_(
        torch.roll(st_h1_bad_ids.meta["fluid_queue_coupled"]["observable_ids"], shifts=1, dims=0)
    )
    rp_h1_bad = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
        st_h1_bad_ids, rng=torch.Generator().manual_seed(2609)
    )
    assert not bool(rp_h1_bad.data["channel_contract"].known_future_mask.any().item())
    st_h1_bad_names = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(64), rng=torch.Generator().manual_seed(2608)
    )
    st_h1_bad_names.meta["fluid_queue_coupled"]["observable_names"][0] = "tampered"
    rp_h1_names = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
        st_h1_bad_names, rng=torch.Generator().manual_seed(2609)
    )
    assert not bool(rp_h1_names.data["channel_contract"].known_future_mask.any().item())

    # Codex H2: post-planning Packed mutation & fresh queue (contract_out_key=None) revoke KF & clamp cutoffs
    class _CopyCh0ToCh1(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            x = state.data["latent"]
            x[:, 1, :] = x[:, 0, :]
            return state

    for fam_name, fam_node in (
        ("mut", _CopyCh0ToCh1()),
        ("fresh", FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, contract_out_key=None)),
    ):
        g_h2 = ProcessGraph(
            name=f"h2_{fam_name}",
            outputs={"latent", "channel_contract"},
            graph=[
                FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
                PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
                PackedMixtureNode(families={fam_name: fam_node}, output_keys={"latent"}, family_key=f"fh2_{fam_name}"),
            ],
        )
        obs_h2 = DenseLatentView()(
            g_h2(batch_size=128, device=torch.device("cpu"), rng=torch.Generator().manual_seed(2610))
        )
        mi_h2 = ModelInput.from_observation(obs_h2)
        assert not bool(mi_h2.contract.known_future_mask.any().item())
        assert bool((mi_h2.contract.future_cutoff <= mi_h2.contract.origin[:, None]).all().item())

    # Also verify Switch replacement with fresh queue on a new key does not leak, and VariableChannelCountNode keeps KF
    g_vcc = ProcessGraph(
        name="vcc_kf",
        outputs={"latent", "channel_contract"},
        graph=[
            FluidQueueNode(seq_len=64, history_len=32, channels=10, coupled_observables=True),
            VariableChannelCountNode(min_channels=2, max_channels=4, contiguous=False),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        ],
    )
    ls_vcc = g_vcc(batch_size=256, device=torch.device("cpu"), rng=torch.Generator().manual_seed(413))
    assert int(ls_vcc.contract.known_future_mask.sum().item()) == 20

    # Codex M2 & Claude M1: Packed passthrough preserves source_id; Packed(Queue+Planner) syncs driver meta
    st_pt = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(32), rng=torch.Generator().manual_seed(2611)
    )
    st_pt = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=0.5)(
        st_pt, rng=torch.Generator().manual_seed(2612)
    )
    sid_pt0 = st_pt.meta["_signal_source_id"]["latent"]
    st_pt_pk = PackedMixtureNode(
        families={"id": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract")},
        output_keys={"latent", "channel_contract"}, family_key="fpt",
    )(st_pt, rng=torch.Generator().manual_seed(2613))
    assert st_pt_pk.meta["_signal_source_id"]["latent"] == sid_pt0
    _ = CovariateForecastNode(in_key="latent", contract_key="channel_contract", out_key="fc_def")(
        st_pt_pk, rng=torch.Generator().manual_seed(2614)
    )
    _ = CovariateForecastNode(
        in_key="latent", contract_key="channel_contract", out_key="fc_cust", keep_exact_families=("gauss",),
    )(st_pt_pk, rng=torch.Generator().manual_seed(2615))

    class _QueuePlan(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(state, rng=rng)
            return PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=0.5)(s, rng=rng)

    for seed in range(60):
        st_m1 = PackedMixtureNode(
            families={"a": _QueuePlan(), "b": _QueuePlan()}, weights=[0.8, 0.2],
            output_keys={"latent", "channel_contract"}, family_key="fm1",
        )(_empty_state(4), rng=torch.Generator().manual_seed(2700 + seed))
        _ = CovariateForecastNode(in_key="latent", contract_key="channel_contract", out_key="fc_m1")(
            st_m1, rng=torch.Generator().manual_seed(2800 + seed)
        )

    # Codex M3 / Claude L1-L2: tier1_params slicing, custom node_name, and out_key-scoped diagnostics
    seen_t1_shapes: list[tuple[int, ...]] = []

    class _CheckCustomT1(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            seen_t1_shapes.append(tuple(state.meta["tier1_params"]["Custom"]["observable_ids"].shape))
            return FluidQueueNode(
                seq_len=64, history_len=32, channels=2, coupled_observables=True, node_name="Custom"
            )(state, rng=rng)

    st_c_base = FluidQueueNode(
        seq_len=64, history_len=32, channels=2, coupled_observables=True, node_name="Custom"
    )(_empty_state(256), rng=torch.Generator().manual_seed(2620))
    st_c_pk = PackedMixtureNode(
        families={"a": _CheckCustomT1(), "b": _CheckCustomT1()}, weights=[0.5, 0.5],
        output_keys={"latent", "channel_contract"}, schedule_mode="deterministic_quota", family_key="fcust",
    )(st_c_base, rng=torch.Generator().manual_seed(2621))
    assert seen_t1_shapes == [(128, 2), (128, 2)]
    assert torch.equal(
        st_c_pk.meta["tier1_params"]["Custom"]["observable_ids"],
        st_c_pk.meta["fluid_queue_coupled"]["observable_ids"],
    )

    st_l1 = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(64), rng=torch.Generator().manual_seed(2622)
    )
    st_l1 = FluidQueueNode(
        seq_len=64, history_len=32, channels=4, coupled_observables=False,
        out_key="aux", contract_out_key="aux_c",
    )(st_l1, rng=torch.Generator().manual_seed(2623))
    st_l1_pk = PackedMixtureNode(
        families={"id": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract")},
        output_keys={"latent", "channel_contract"}, family_key="fl1",
    )(st_l1, rng=torch.Generator().manual_seed(2624))
    assert tuple(st_l1_pk.meta["fluid_queue"]["observable_ids"].shape) == (64, 4)
    assert st_l1_pk.meta["fluid_queue"]["coupled_observables"] is False
    assert tuple(st_l1_pk.meta["tier1_params"]["FluidQueueNode"]["observable_ids"].shape) == (64, 4)

    # Codex L1: unrelated Packed wrapper skips compute_fq_row_sha256 completely
    orig_sha = graph_mod.compute_fq_row_sha256
    sha_calls = 0

    def _counting_sha(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal sha_calls
        sha_calls += 1
        return orig_sha(*args, **kwargs)

    class _WriteAux2(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            state.data["aux2"] = torch.zeros((state.batch_size, 1, 64), device=state.device)
            return state

    graph_mod.compute_fq_row_sha256 = _counting_sha  # type: ignore[assignment]
    try:
        _ = PackedMixtureNode(families={"a": _WriteAux2()}, output_keys={"aux2"}, family_key="fl1_skip")(
            st_pt, rng=torch.Generator().manual_seed(2625)
        )
    finally:
        graph_mod.compute_fq_row_sha256 = orig_sha  # type: ignore[assignment]
    assert sha_calls == 0


def test_r24_round25_kf_authority_ledger_and_diagnostics() -> None:
    """Round-25 regression tests for R24 Seat 1 H/L1, Codex H1-H3/M1-M2/L1-L2, and Claude H1/M1/L1-L3."""
    from aiono.core.types import ModelInput
    from aiono.processes.coupling import HistoryCropNode, IdentityCouplingNode, VariableChannelCountNode
    from aiono.processes.covariates import CovariateForecastNode, PostCouplingRolePlanner
    from aiono.processes.graph import PackedMixtureNode, ProcessGraph, ProcessNode, Switch, compute_fq_row_sha256
    from aiono.processes.roots_v2 import FluidQueueNode
    from aiono.views.dense import DenseLatentView

    class _CopyCh0ToCh1(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            x = state.data["latent"]
            x[:, 1, :] = x[:, 0, :]
            return state

    def _assert_no_kf(graph_ops: list[ProcessNode], *, batch_size: int = 128, seed: int = 10) -> ProcessState:
        st = ProcessGraph(name="r25_leak", outputs={"latent", "channel_contract"}, graph=graph_ops)(
            batch_size=batch_size, device=torch.device("cpu"), rng=torch.Generator().manual_seed(seed)
        )
        mi = ModelInput.from_observation(DenseLatentView()(st))
        assert not bool(mi.contract.known_future_mask.any().item())
        assert bool((mi.contract.future_cutoff <= mi.contract.origin[:, None]).all().item())
        if isinstance(st.meta.get("post_coupling_roles"), dict):
            assert not bool(st.meta["post_coupling_roles"]["known_future_mask"].any().item())
        return st

    # Seat 1 H / Codex H2 / Claude H1 row 4: two-stage mixed Packed (fresh+id -> mut, mut1+id -> mut2)
    for stage1_name, stage1_node in (
        ("fresh", FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, contract_out_key=None)),
        ("mut1", _CopyCh0ToCh1()),
    ):
        _assert_no_kf([
            FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
            PackedMixtureNode(
                families={
                    stage1_name: stage1_node,
                    "id": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract"),
                },
                weights=[0.5, 0.5], output_keys={"latent"},
                schedule_mode="deterministic_quota", family_key=f"fr25_s1_{stage1_name}",
            ),
            PackedMixtureNode(families={"mut2": _CopyCh0ToCh1()}, output_keys={"latent"}, family_key=f"fr25_s2_{stage1_name}"),
        ])

    # Codex H1: nested planning inside Packed + fresh queue / copy mutation + contract-only Packed output
    class _PlanThenFresh(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(state, rng=rng)
            s = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(s, rng=rng)
            return FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, contract_out_key=None)(s, rng=rng)

    class _PlanThenMut(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(state, rng=rng)
            s = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(s, rng=rng)
            x = s.data["latent"]
            x[:, 1, :] = x[:, 0, :]
            return s

    for nm, nd in (("pf", _PlanThenFresh()), ("pm", _PlanThenMut())):
        _assert_no_kf([PackedMixtureNode(families={nm: nd}, output_keys={"latent", "channel_contract"}, family_key=f"fr25_{nm}")])

    _assert_no_kf([
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
        PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        PackedMixtureNode(
            families={"id": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract")},
            output_keys={"channel_contract"}, family_key="fr25_co",
        ),
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, contract_out_key=None),
    ])

    # Codex H3 / Claude H1 row 2: second coupled queue on aux does not displace latent KF revocation
    _assert_no_kf([
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
        PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, out_key="aux", contract_out_key="aux_c"),
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, contract_out_key=None),
    ])

    # Claude H1 row 3: cross-key Identity(aux -> latent, contract_key=None) revokes latent KF
    _assert_no_kf([
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, out_key="aux", contract_out_key="aux_c"),
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
        PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        IdentityCouplingNode(in_key="aux", out_key="latent", contract_key=None),
    ])

    # Claude H1 row 5: Packed([Queue(3), Planner, VCC]) -> Packed(fresh) revokes all KF
    class _QPlanVcc(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = FluidQueueNode(seq_len=64, history_len=32, channels=3, coupled_observables=True)(state, rng=rng)
            s = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(s, rng=rng)
            return VariableChannelCountNode(min_channels=2, max_channels=3)(s, rng=rng)

    _assert_no_kf([
        PackedMixtureNode(families={"q": _QPlanVcc()}, output_keys={"latent", "channel_contract"}, family_key="fr25_qpv"),
        PackedMixtureNode(
            families={"f": FluidQueueNode(seq_len=64, history_len=32, channels=3, coupled_observables=True, contract_out_key=None)},
            output_keys={"latent"}, family_key="fr25_qpvf",
        ),
    ])

    # Codex M1: deterministic-quota mixed Packed(id, uncoupled_fresh) retains eligible unchanged id rows
    st_m1_base = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(256), rng=torch.Generator().manual_seed(10)
    )
    st_m1_base = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
        st_m1_base, rng=torch.Generator().manual_seed(11)
    )
    par_kf_m1 = st_m1_base.data["channel_contract"].known_future_mask.clone()
    st_m1_pk = PackedMixtureNode(
        families={
            "id": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract"),
            "unc": FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=False, contract_out_key=None),
        },
        weights=[0.5, 0.5], output_keys={"latent"},
        schedule_mode="deterministic_quota", family_key="fr25_m1",
    )(st_m1_base, rng=torch.Generator().manual_seed(12))
    is_id_row = st_m1_pk.data["fr25_m1"] == 0
    assert int((par_kf_m1 & is_id_row[:, None]).sum().item()) > 0
    assert torch.equal(
        st_m1_pk.data["channel_contract"].known_future_mask[is_id_row],
        par_kf_m1[is_id_row],
    )
    assert not bool(st_m1_pk.data["channel_contract"].known_future_mask[~is_id_row].any().item())

    # Codex M2 & Claude M1: valid KF preserved across crop, forecast, post-plan VCC, alias, and unrelated Switch
    def _kf_count(graph_ops: list[ProcessNode], *, channels: int = 2, seed: int = 10) -> int:
        st = ProcessGraph(name="r25_kf", outputs={"latent", "channel_contract"}, graph=graph_ops)(
            batch_size=256, device=torch.device("cpu"), rng=torch.Generator().manual_seed(seed)
        )
        return int(st.contract.known_future_mask.sum().item())

    q_base = _kf_count([
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
        PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
    ])
    assert q_base > 0
    assert _kf_count([
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
        PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        HistoryCropNode(history_len=32),
        PackedMixtureNode(
            families={"id": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract")},
            output_keys={"latent", "channel_contract"}, family_key="fr25_hc",
        ),
    ]) == q_base
    assert _kf_count([
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
        PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        CovariateForecastNode(in_key="latent", contract_key="channel_contract", out_key="latent"),
        PackedMixtureNode(
            families={"id": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract")},
            output_keys={"latent", "channel_contract"}, family_key="fr25_fc",
        ),
    ]) == q_base
    assert _kf_count([
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
        PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        PackedMixtureNode(
            families={"fc": CovariateForecastNode(in_key="latent", contract_key="channel_contract", out_key="latent")},
            output_keys={"latent", "channel_contract"}, family_key="fr25_pfc",
        ),
    ]) == q_base
    assert _kf_count([
        FluidQueueNode(seq_len=64, history_len=32, channels=3, coupled_observables=True),
        PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        PackedMixtureNode(
            families={"vcc": VariableChannelCountNode(min_channels=2, max_channels=3)},
            output_keys={"latent", "channel_contract"}, family_key="fr25_pvcc",
        ),
    ], channels=3) > 0
    assert _kf_count([
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
        PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        PackedMixtureNode(
            families={"ren": IdentityCouplingNode(in_key="latent", out_key="x_ren", contract_key="channel_contract")},
            output_keys={"x_ren"}, family_key="fr25_ren",
        ),
    ]) == q_base

    st_sw_m2 = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(256), rng=torch.Generator().manual_seed(10)
    )
    st_sw_m2 = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
        st_sw_m2, rng=torch.Generator().manual_seed(11)
    )
    sw_m2_kf0 = int(st_sw_m2.data["channel_contract"].known_future_mask.sum().item())
    st_sw_m2.y["sel"] = torch.arange(256) % 2
    for sw_cases in (
        {
            0: IdentityCouplingNode(in_key="latent", out_key="x_ren", contract_key="channel_contract"),
            1: IdentityCouplingNode(in_key="latent", out_key="x_ren", contract_key="channel_contract"),
        },
        {
            0: FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, out_key="aux", contract_out_key="aux_c"),
            1: FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, out_key="aux", contract_out_key="aux_c"),
        },
    ):
        sw_out = Switch(label_key="sel", cases=sw_cases)(st_sw_m2, rng=torch.Generator().manual_seed(12))
        assert int(sw_out.data["channel_contract"].known_future_mask.sum().item()) == sw_m2_kf0

    # Codex L1 & Claude L1: coupled_observables flag synced and superseded custom tier1_params marked stale
    st_unc_l1 = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=False, node_name="Q1")(
        _empty_state(64), rng=torch.Generator().manual_seed(2630)
    )
    st_cpl_l1 = PackedMixtureNode(
        families={"q": FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)},
        output_keys={"latent", "channel_contract"}, family_key="fr25_l1",
    )(st_unc_l1, rng=torch.Generator().manual_seed(2631))
    assert st_cpl_l1.meta["fluid_queue"]["coupled_observables"] is True
    assert st_cpl_l1.meta["tier1_params"]["FluidQueueNode"]["coupled_observables"] is True
    assert st_cpl_l1.meta["tier1_params"]["Q1"].get("__stale__") is True

    # Codex L2: weird size-1 stride and empty-batch paired argument check
    weird_sig = torch.randn(4, 2).as_strided((4, 2, 1), (2, 1, 2))
    assert compute_fq_row_sha256(weird_sig).shape == (4, 32)
    with pytest.raises(ValueError, match="together"):
        compute_fq_row_sha256(torch.empty((0, 2, 4)), observable_names=("a", "b"))


def test_r25_round26_managed_rows_scope_parallel_cross_key_and_slice() -> None:
    """Round-26 regression tests for R25 Seat 1 H1-H2/M1 and Codex H1-H4/M1-M3/L1-L3."""
    from aiono.core.types import ModelInput
    from aiono.processes.coupling import (
        CausalLaggedSCMNode,
        HistoryCropNode,
        IdentityCouplingNode,
        VariableChannelCountNode,
    )
    from aiono.processes.covariates import (
        CovariateDriversNode,
        CovariateEffectsNode,
        CovariateForecastNode,
        PostCouplingRolePlanner,
    )
    from aiono.processes.gp import SpectralGPNode
    from aiono.processes.graph import (
        PackedMixtureNode,
        Parallel,
        ProcessGraph,
        ProcessNode,
        Scope,
        Seq,
        compute_fq_row_sha256,
    )
    from aiono.processes.roots_v2 import FluidQueueNode
    from aiono.views.dense import DenseLatentView

    class _CopyCh0ToCh1(ProcessNode):
        def __init__(self, key: str = "latent") -> None:
            super().__init__()
            self.key = key

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            x = state.data[self.key]
            x[:, 1, :] = x[:, 0, :]
            return state

    def _assert_no_kf(graph_ops: list[ProcessNode], *, batch_size: int = 128, seed: int = 10) -> ProcessState:
        st = ProcessGraph(name="r26_no_kf", outputs={"latent", "channel_contract"}, graph=graph_ops)(
            batch_size=batch_size, device=torch.device("cpu"), rng=torch.Generator().manual_seed(seed)
        )
        mi = ModelInput.from_observation(DenseLatentView()(st))
        assert not bool(mi.contract.known_future_mask.any().item())
        assert bool((mi.contract.future_cutoff <= mi.contract.origin[:, None]).all().item())
        return st

    # Seat 1 H1: mixing coupled FluidQueue+Planner with non-queue SCM+Planner keeps SCM KF intact
    class _QueueFam4(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = FluidQueueNode(seq_len=64, history_len=32, channels=4, coupled_observables=True)(state, rng=rng)
            return PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(s, rng=rng)

    class _ScmFam4(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = SpectralGPNode(seq_len=64, history_len=32, channels=4)(state, rng=rng)
            s = CausalLaggedSCMNode(history_len=32, edge_prob=0.5, min_lag=1, max_lag=4)(s, rng=rng)
            return PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(s, rng=rng)

    st_mix_qs = PackedMixtureNode(
        families={"q": _QueueFam4(), "s": _ScmFam4()}, weights=[0.5, 0.5],
        output_keys={"latent", "channel_contract"}, schedule_mode="deterministic_quota", family_key="fr26_qs",
    )(_empty_state(64), rng=torch.Generator().manual_seed(2710))
    is_scm_row = st_mix_qs.data["fr26_qs"] == 1
    assert int(st_mix_qs.data["channel_contract"].known_future_mask[is_scm_row].sum().item()) > 0

    # Seat 1 H2 & Codex H4: Scope & Parallel preserve authority and revoke stale KF
    st_sc_mut = Seq([
        Scope(
            prefix="sc",
            op=Seq([
                FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
                PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
            ]),
        ),
        PackedMixtureNode(families={"m": _CopyCh0ToCh1("sc.latent")}, output_keys={"sc.latent"}, family_key="fr26_scm"),
    ])(_empty_state(128), rng=torch.Generator().manual_seed(10))
    assert not bool(st_sc_mut.data["sc.channel_contract"].known_future_mask.any().item())

    for wrap_op, pfx in (
        (
            Scope(
                prefix="sc",
                op=Seq([
                    FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
                    PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
                    FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, contract_out_key=None),
                ]),
            ),
            "sc",
        ),
        (
            Parallel(
                branches={
                    "br": Seq([
                        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
                        PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
                        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, contract_out_key=None),
                    ])
                }
            ),
            "br",
        ),
    ):
        st_wp = wrap_op(_empty_state(128), rng=torch.Generator().manual_seed(10))
        assert not bool(st_wp.data[f"{pfx}.channel_contract"].known_future_mask.any().item())

    # Codex H1: cross-key Forecast/VCC aliases leave latent protected
    for alias_op in (
        CovariateForecastNode(in_key="latent", contract_key="channel_contract", out_key="extra"),
        VariableChannelCountNode(in_key="latent", out_key="extra", min_channels=1, max_channels=2),
    ):
        _assert_no_kf([
            FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
            alias_op,
            FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, contract_out_key=None),
        ])

    # Codex H2: cross-key VCC/HistoryCrop/Forecast overwriting latent from aux revokes latent KF
    for xkey_op in (
        VariableChannelCountNode(in_key="aux", out_key="latent", min_channels=1, max_channels=2, contract_key="aux_c"),
        CovariateForecastNode(in_key="aux", contract_key="aux_c", out_key="latent", keep_exact_families=()),
    ):
        _assert_no_kf([
            FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, out_key="aux", contract_out_key="aux_c"),
            FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
            xkey_op,
        ])
    st_hc_x = Seq([
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, out_key="aux", contract_out_key="aux_c"),
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
        PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        HistoryCropNode(history_len=32, in_key="aux", out_key="latent", contract_key="aux_c"),
    ])(_empty_state(128), rng=torch.Generator().manual_seed(10))
    assert not bool(st_hc_x.data["channel_contract"].known_future_mask.any().item())
    assert bool((st_hc_x.data["channel_contract"].future_cutoff <= st_hc_x.data["channel_contract"].origin[:, None]).all().item())

    # Codex H3: contract-only Packed built from aux paired with latent by ProcessGraph revokes KF
    for sched in ("deterministic_quota", "multinomial"):
        _assert_no_kf([
            FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
            FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, out_key="aux", contract_out_key="aux_c"),
            PackedMixtureNode(
                families={
                    "p": PostCouplingRolePlanner(
                        seq_len=64, history_len=32, known_future_prob=1.0,
                        in_key="aux", out_key="aux", contract_key="aux_c", contract_out_key="channel_contract",
                    )
                },
                output_keys={"channel_contract"}, schedule_mode=sched, family_key=f"fr26_h3_{sched}",
            ),
        ])

    # Codex M1: Identity alias round trip preserves valid KF
    st_rt0 = ProcessGraph(
        name="r26_rt0", outputs={"latent", "channel_contract"},
        graph=[
            FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        ],
    )(batch_size=256, device=torch.device("cpu"), rng=torch.Generator().manual_seed(10))
    st_rt1 = ProcessGraph(
        name="r26_rt1", outputs={"latent", "channel_contract"},
        graph=[
            FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
            IdentityCouplingNode(in_key="latent", out_key="alias", contract_key="channel_contract"),
            IdentityCouplingNode(in_key="alias", out_key="latent", contract_key="channel_contract"),
        ],
    )(batch_size=256, device=torch.device("cpu"), rng=torch.Generator().manual_seed(10))
    assert int(st_rt1.contract.known_future_mask.sum().item()) == int(st_rt0.contract.known_future_mask.sum().item()) > 0

    # Codex M2: CovariateDrivers / CovariateEffects replacing channel_contract retire queue authority
    st_drv = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(64), rng=torch.Generator().manual_seed(2720)
    )
    st_drv = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
        st_drv, rng=torch.Generator().manual_seed(2721)
    )
    st_drv = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=4, families=("price",), known_future_prob=1.0,
        out_key="cov", contract_out_key="channel_contract",
    )(st_drv, rng=torch.Generator().manual_seed(2722))
    drv_kf0 = int(st_drv.data["channel_contract"].known_future_mask.sum().item())
    st_drv_pk = PackedMixtureNode(
        families={"id": IdentityCouplingNode(in_key="cov", out_key="cov", contract_key="channel_contract")},
        output_keys={"cov", "channel_contract"}, family_key="fr26_drv",
    )(st_drv, rng=torch.Generator().manual_seed(2723))
    assert int(st_drv_pk.data["channel_contract"].known_future_mask.sum().item()) == drv_kf0 > 0
    st_eff = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(
        _empty_state(64), rng=torch.Generator().manual_seed(2724)
    )
    st_eff = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(
        st_eff, rng=torch.Generator().manual_seed(2725)
    )
    st_eff = CovariateDriversNode(
        seq_len=64, history_len=32, num_covariates=4, families=("price",), known_future_prob=1.0,
        out_key="cov_e", contract_out_key="cov_ec",
    )(st_eff, rng=torch.Generator().manual_seed(2726))
    st_eff = CovariateEffectsNode(
        history_len=32, target_key="latent", covariate_key="cov_e",
        target_contract_key="channel_contract", covariate_contract_key="cov_ec",
        out_key="eff_out", contract_out_key="channel_contract",
    )(st_eff, rng=torch.Generator().manual_seed(2727))
    eff_kf0 = int(st_eff.data["channel_contract"].known_future_mask.sum().item())
    st_eff_pk = PackedMixtureNode(
        families={"id": IdentityCouplingNode(in_key="eff_out", out_key="eff_out", contract_key="channel_contract")},
        output_keys={"eff_out", "channel_contract"}, family_key="fr26_eff",
    )(st_eff, rng=torch.Generator().manual_seed(2728))
    assert int(st_eff_pk.data["channel_contract"].known_future_mask.sum().item()) == eff_kf0 > 0

    # Seat 1 M1 & Codex M3: Observation.slice_batch slices _fq_kf_authority_by_contract
    obs_sl = DenseLatentView()(st_rt0)
    for clone_t in (True, False):
        sl = obs_sl.slice_batch(torch.tensor([5, 1, 5]), clone_tensors=clone_t)
        auth_sl = sl.meta["process"]["_fq_kf_authority_by_contract"]["channel_contract"]
        assert auth_sl["row_digests"].shape == (3, 32)
        assert auth_sl["active_rows"].shape == (3,)
        assert auth_sl["managed_rows"].shape == (3,)

    # Codex L1: mixed producer names Q1/Q2 replacing uncoupled Q0 mark Q0 stale
    st_q0 = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=False, node_name="Q0")(
        _empty_state(64), rng=torch.Generator().manual_seed(2730)
    )
    st_q12 = PackedMixtureNode(
        families={
            "q1": FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, node_name="Q1"),
            "q2": FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, node_name="Q2"),
        },
        weights=[0.5, 0.5], output_keys={"latent", "channel_contract"},
        schedule_mode="deterministic_quota", family_key="fr26_q12",
    )(st_q0, rng=torch.Generator().manual_seed(2731))
    assert st_q12.meta["tier1_params"]["Q0"].get("__stale__") is True

    # Codex L2: VCC syncs post_coupling_roles; nested Packed revocation syncs family_meta post_coupling_roles
    st_l2 = ProcessGraph(
        name="r26_l2_vcc", outputs={"latent", "channel_contract"},
        graph=[
            FluidQueueNode(seq_len=64, history_len=32, channels=3, coupled_observables=True),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
            VariableChannelCountNode(min_channels=2, max_channels=2),
        ],
    )(batch_size=128, device=torch.device("cpu"), rng=torch.Generator().manual_seed(10))
    assert torch.equal(st_l2.meta["post_coupling_roles"]["known_future_mask"], st_l2.contract.known_future_mask)

    class _QPlanFam(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(state, rng=rng)
            return PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(s, rng=rng)

    st_l2_n = ProcessGraph(
        name="r26_l2_nest", outputs={"latent", "channel_contract"},
        graph=[
            PackedMixtureNode(families={"qp": _QPlanFam()}, output_keys={"latent", "channel_contract"}, family_key="fr26_n1"),
            PackedMixtureNode(families={"m": _CopyCh0ToCh1()}, output_keys={"latent"}, family_key="fr26_n2"),
        ],
    )(batch_size=128, device=torch.device("cpu"), rng=torch.Generator().manual_seed(10))
    assert not bool(st_l2_n.contract.known_future_mask.any().item())
    assert not bool(
        st_l2_n.meta["packed_mixtures"]["fr26_n1"]["family_meta"]["qp"]["post_coupling_roles"]["known_future_mask"].any().item()
    )

    # Codex L3: zero-element tensor with unusual stride works in compute_fq_row_sha256
    weird_zero = torch.empty((4, 2, 0)).as_strided((4, 2, 0), (2, 1, 2))
    assert compute_fq_row_sha256(weird_zero).shape == (4, 32)


def test_r26_round27_scm_authority_nested_packed_and_scoped_diag() -> None:
    """Round-27 regression tests for R26 Codex probe + Claude H1-H2/L1 and Seat 1 L1."""
    from aiono.core.types import ModelInput
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode
    from aiono.processes.covariates import PostCouplingRolePlanner
    from aiono.processes.gp import SpectralGPNode
    from aiono.processes.graph import PackedMixtureNode, ProcessGraph, ProcessNode, Scope, Seq
    from aiono.processes.roots_v2 import FluidQueueNode
    from aiono.views.dense import DenseLatentView

    class _CopyCh0ToCh1(ProcessNode):
        def __init__(self, key: str = "latent") -> None:
            super().__init__()
            self.key = key

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            x = state.data[self.key]
            x[:, 1, :] = x[:, 0, :]
            return state

    class _QPlan(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(state, rng=rng)
            return PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(s, rng=rng)

    class _ScmPlan(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = SpectralGPNode(seq_len=64, history_len=32, channels=2)(state, rng=rng)
            s = CausalLaggedSCMNode(history_len=32, edge_prob=0.5, min_lag=1, max_lag=4)(s, rng=rng)
            return PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(s, rng=rng)

    def _assert_no_kf(ops: list[ProcessNode], *, seed: int = 10, batch_size: int = 256) -> None:
        st = ProcessGraph(name="r27_no_kf", outputs={"latent", "channel_contract"}, graph=ops)(
            batch_size=batch_size, device=torch.device("cpu"), rng=torch.Generator().manual_seed(seed)
        )
        mi = ModelInput.from_observation(DenseLatentView()(st))
        assert not bool(mi.contract.known_future_mask.any().item())
        assert bool((mi.contract.future_cutoff <= mi.contract.origin[:, None]).all().item())

    # Claude H1 / Codex mid-run probe: mixed Queue+SCM and pure SCM revoke KF on subsequent fresh queue or copy
    for sched in ("deterministic_quota", "multinomial"):
        st_mix = PackedMixtureNode(
            families={"q": _QPlan(), "s": _ScmPlan()}, weights=[0.5, 0.5],
            output_keys={"latent", "channel_contract"}, schedule_mode=sched, family_key=f"fr27_m_{sched}",
        )(_empty_state(256), rng=torch.Generator().manual_seed(10))
        is_scm = st_mix.data[f"fr27_m_{sched}"] == 1
        assert int(st_mix.data["channel_contract"].known_future_mask[is_scm].sum().item()) > 0
        _assert_no_kf([
            PackedMixtureNode(
                families={"q": _QPlan(), "s": _ScmPlan()}, weights=[0.5, 0.5],
                output_keys={"latent", "channel_contract"}, schedule_mode=sched, family_key=f"fr27_mf_{sched}",
            ),
            FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, contract_out_key=None),
        ])
        _assert_no_kf([
            PackedMixtureNode(
                families={"q": _QPlan(), "s": _ScmPlan()}, weights=[0.5, 0.5],
                output_keys={"latent", "channel_contract"}, schedule_mode=sched, family_key=f"fr27_mc_{sched}",
            ),
            PackedMixtureNode(families={"c": _CopyCh0ToCh1()}, output_keys={"latent"}, family_key=f"fr27_mc2_{sched}"),
        ])
    _assert_no_kf([
        _ScmPlan(),
        FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, contract_out_key=None),
    ])
    _assert_no_kf([
        _ScmPlan(),
        PackedMixtureNode(families={"c": _CopyCh0ToCh1()}, output_keys={"latent"}, family_key="fr27_scmc"),
    ])

    # Claude H2: nested Packed revocation does not crash with IndexError on parent row_indices
    for sched in ("deterministic_quota", "multinomial"):
        for rep_node in (
            FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True, contract_out_key=None),
            _CopyCh0ToCh1(),
        ):
            st_nest = Seq([
                PackedMixtureNode(families={"qp": _QPlan()}, output_keys={"latent", "channel_contract"}, family_key="fr27_n1"),
                PackedMixtureNode(
                    families={
                        "a": PackedMixtureNode(families={"r": rep_node}, output_keys={"latent"}, family_key="fr27_n_in"),
                        "b": IdentityCouplingNode(in_key="latent", out_key="latent", contract_key="channel_contract"),
                    },
                    weights=[0.5, 0.5], output_keys={"latent"}, schedule_mode=sched, family_key="fr27_n2",
                ),
            ])(_empty_state(256), rng=torch.Generator().manual_seed(10))
            is_a = st_nest.data["fr27_n2"] == 0
            assert not bool(st_nest.data["channel_contract"].known_future_mask[is_a].any().item())

    # Claude L1: scoped family diagnostics sync on revocation
    st_scl1 = Seq([
        Scope(
            prefix="sc",
            op=PackedMixtureNode(families={"qp": _QPlan()}, output_keys={"latent", "channel_contract"}, family_key="fr27_sc"),
        ),
        PackedMixtureNode(families={"m": _CopyCh0ToCh1("sc.latent")}, output_keys={"sc.latent"}, family_key="fr27_scm"),
    ])(_empty_state(128), rng=torch.Generator().manual_seed(10))
    assert not bool(st_scl1.data["sc.channel_contract"].known_future_mask.any().item())
    assert not bool(
        st_scl1.meta["packed_mixtures"]["sc.fr27_sc"]["family_meta"]["qp"]["post_coupling_roles"]["known_future_mask"].any().item()
    )


def test_r27_round28_deferred_effects_and_scm_digest() -> None:
    """Round-28 regression tests for R27 Codex H1 (deferred revocation -> Effects) and H2 (SCM digest)."""
    from aiono.core.types import ModelInput
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode, VariableChannelCountNode
    from aiono.processes.covariates import CovariateEffectsNode, PostCouplingRolePlanner
    from aiono.processes.gp import SpectralGPNode
    from aiono.processes.graph import PackedMixtureNode, ProcessGraph, ProcessNode, Seq
    from aiono.processes.roots_v2 import FluidQueueNode
    from aiono.views.dense import DenseLatentView

    class _CopyCh0ToCh1(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            x = state.data["latent"]
            x[:, 1, :] = x[:, 0, :]
            return state

    # Codex H1: deferred contract revocation inside nested Packed must NOT propagate into CovariateEffectsNode
    for label, src_node in (
        ("q", FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)),
        (
            "scm",
            Seq([
                SpectralGPNode(seq_len=64, history_len=32, channels=2),
                CausalLaggedSCMNode(history_len=32, edge_prob=0.5, min_lag=1, max_lag=4),
            ]),
        ),
    ):
        class _OuterFam(ProcessNode):
            def __init__(self, sn: ProcessNode = src_node) -> None:
                super().__init__()
                self.sn = sn

            def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
                s = self.sn(state, rng=rng)
                s = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(s, rng=rng)
                s = SpectralGPNode(
                    seq_len=64, history_len=32, channels=2, out_key="orig", contract_out_key="orig_c"
                )(s, rng=rng)
                # Force matching origin=32 on orig_c before CovariateEffectsNode
                oc = s.data["orig_c"]
                s.data["orig_c"] = oc.replace(
                    origin=s.data["channel_contract"].origin.clone(),
                    future_cutoff=s.data["channel_contract"].origin[:, None].expand_as(oc.future_cutoff).clone(),
                )
                s = PackedMixtureNode(
                    families={"rep": IdentityCouplingNode(in_key="orig", out_key="latent", contract_key="orig_c")},
                    output_keys={"latent"}, family_key=f"fr28_in_{label}",
                )(s, rng=rng)
                return CovariateEffectsNode(
                    history_len=32, target_key="orig", covariate_key="latent",
                    target_contract_key="orig_c", covariate_contract_key="channel_contract",
                    out_key="latent", contract_out_key="channel_contract",
                    edge_prob=0.1, ensure_genuine_connected=False, enable_lead=False,
                )(s, rng=rng)

        st_h1 = ProcessGraph(
            name=f"r28_h1_{label}", outputs={"latent", "channel_contract"},
            graph=[PackedMixtureNode(families={"o": _OuterFam()}, output_keys={"latent", "channel_contract"}, family_key=f"fr28_out_{label}")],
        )(batch_size=256, device=torch.device("cpu"), rng=torch.Generator().manual_seed(10))
        mi_h1 = ModelInput.from_observation(DenseLatentView()(st_h1))
        assert not bool(mi_h1.contract.known_future_mask.any().item())
        assert bool((mi_h1.contract.future_cutoff <= mi_h1.contract.origin[:, None]).all().item())

    # Codex H2: pre-planner signal mutation invalidates causal_dag eligibility; VCC refresh preserves valid SCM KF
    for seed in (10, 11, 12):
        st_h2 = ProcessGraph(
            name="r28_h2", outputs={"latent", "channel_contract"},
            graph=[
                SpectralGPNode(seq_len=64, history_len=32, channels=2),
                CausalLaggedSCMNode(history_len=32, edge_prob=0.5, min_lag=1, max_lag=4),
                PackedMixtureNode(families={"m": _CopyCh0ToCh1()}, output_keys={"latent"}, family_key="fr28_h2"),
                PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
            ],
        )(batch_size=256, device=torch.device("cpu"), rng=torch.Generator().manual_seed(seed))
        mi_h2 = ModelInput.from_observation(DenseLatentView()(st_h2))
        assert not bool(mi_h2.contract.known_future_mask.any().item())

    st_vcc_scm = ProcessGraph(
        name="r28_scm_vcc", outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=4),
            CausalLaggedSCMNode(history_len=32, edge_prob=0.5, min_lag=1, max_lag=4),
            VariableChannelCountNode(min_channels=2, max_channels=4),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        ],
    )(batch_size=128, device=torch.device("cpu"), rng=torch.Generator().manual_seed(10))
    assert int(st_vcc_scm.contract.known_future_mask.sum().item()) > 0


def test_r28_round29_expected_signal_binding_and_cross_key_vcc_anchor() -> None:
    """Round-29 regression tests for R28 Codex H1/M1 and Claude M1/L1-L2."""
    from aiono.core.types import ModelInput
    from aiono.processes.coupling import CausalLaggedSCMNode, IdentityCouplingNode, VariableChannelCountNode
    from aiono.processes.covariates import CovariateEffectsNode, PostCouplingRolePlanner
    from aiono.processes.gp import SpectralGPNode
    from aiono.processes.graph import PackedMixtureNode, ProcessGraph, ProcessNode, Seq
    from aiono.processes.roots_v2 import FluidQueueNode
    from aiono.views.dense import DenseLatentView

    class _CopyCh0ToCh1(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            x = state.data["latent"]
            x[:, 1, :] = x[:, 0, :]
            return state

    # Codex H1 (both alias directions, queue & SCM) and Claude M1: consumed tensor digest must match authority
    for label, src_node in (
        ("q", FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)),
        (
            "scm",
            Seq([
                SpectralGPNode(seq_len=64, history_len=32, channels=2),
                CausalLaggedSCMNode(history_len=32, edge_prob=0.5, min_lag=1, max_lag=4),
            ]),
        ),
    ):
        for reverse in (False, True):
            class _OuterXkey(ProcessNode):
                def __init__(self, sn: ProcessNode = src_node, rev: bool = reverse) -> None:
                    super().__init__()
                    self.sn = sn
                    self.rev = rev

                def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
                    s = self.sn(state, rng=rng)
                    s = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(s, rng=rng)
                    s = IdentityCouplingNode(in_key="latent", out_key="extra", contract_key="channel_contract")(s, rng=rng)
                    s = SpectralGPNode(
                        seq_len=64, history_len=32, channels=2, out_key="orig", contract_out_key="orig_c"
                    )(s, rng=rng)
                    oc = s.data["orig_c"]
                    s.data["orig_c"] = oc.replace(
                        origin=s.data["channel_contract"].origin.clone(),
                        future_cutoff=s.data["channel_contract"].origin[:, None].expand_as(oc.future_cutoff).clone(),
                    )
                    rep_dst = "latent" if self.rev else "extra"
                    s = PackedMixtureNode(
                        families={"rep": IdentityCouplingNode(in_key="orig", out_key=rep_dst, contract_key="orig_c")},
                        output_keys={rep_dst}, family_key=f"fr29_in_{label}_{int(self.rev)}",
                    )(s, rng=rng)
                    return CovariateEffectsNode(
                        history_len=32, target_key="orig", covariate_key=rep_dst,
                        target_contract_key="orig_c", covariate_contract_key="channel_contract",
                        out_key="latent", contract_out_key="channel_contract",
                        edge_prob=0.1, ensure_genuine_connected=False, enable_lead=False,
                    )(s, rng=rng)

            for seed in (10, 11, 12):
                st_x = ProcessGraph(
                    name=f"r29_h1_{label}_{int(reverse)}", outputs={"latent", "channel_contract"},
                    graph=[PackedMixtureNode(families={"o": _OuterXkey()}, output_keys={"latent", "channel_contract"}, family_key=f"fr29_o_{label}_{int(reverse)}")],
                )(batch_size=256, device=torch.device("cpu"), rng=torch.Generator().manual_seed(seed))
                mi_x = ModelInput.from_observation(DenseLatentView()(st_x))
                assert not bool(mi_x.contract.known_future_mask.any().item())
                assert bool((mi_x.contract.future_cutoff <= mi_x.contract.origin[:, None]).all().item())

    # Claude M1 direct mispairing without wrapper
    st_cm1 = Seq([
        SpectralGPNode(seq_len=64, history_len=32, channels=2),
        CausalLaggedSCMNode(history_len=32, edge_prob=0.5, min_lag=1, max_lag=4),
        PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        SpectralGPNode(seq_len=64, history_len=32, channels=2, out_key="orig", contract_out_key="orig_c"),
    ])(_empty_state(128), rng=torch.Generator().manual_seed(10))
    oc_m = st_cm1.data["orig_c"]
    st_cm1.data["orig_c"] = oc_m.replace(
        origin=st_cm1.data["channel_contract"].origin.clone(),
        future_cutoff=st_cm1.data["channel_contract"].origin[:, None].expand_as(oc_m.future_cutoff).clone(),
    )
    st_cm1 = IdentityCouplingNode(in_key="orig", out_key="extra", contract_key="orig_c")(
        st_cm1, rng=torch.Generator().manual_seed(11)
    )
    st_cm1 = CovariateEffectsNode(
        history_len=32, target_key="orig", covariate_key="extra",
        target_contract_key="orig_c", covariate_contract_key="channel_contract",
        out_key="latent", contract_out_key="channel_contract",
        edge_prob=0.1, ensure_genuine_connected=False, enable_lead=False,
    )(st_cm1, rng=torch.Generator().manual_seed(12))
    assert not bool(st_cm1.data["channel_contract"].known_future_mask.any().item())

    # Codex M1 / Claude L1: cross-key VCC keeps causal_dag anchored on latent (no digest/out_key mismatch)
    st_vcc_base = ProcessGraph(
        name="r29_vcc_b", outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=4),
            CausalLaggedSCMNode(history_len=32, edge_prob=0.5, min_lag=1, max_lag=4),
            VariableChannelCountNode(min_channels=2, max_channels=3),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        ],
    )(batch_size=128, device=torch.device("cpu"), rng=torch.Generator().manual_seed(10))
    st_vcc_x = ProcessGraph(
        name="r29_vcc_x", outputs={"latent", "channel_contract"},
        graph=[
            SpectralGPNode(seq_len=64, history_len=32, channels=4),
            CausalLaggedSCMNode(history_len=32, edge_prob=0.5, min_lag=1, max_lag=4),
            VariableChannelCountNode(in_key="latent", out_key="extra", min_channels=2, max_channels=3),
            PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0),
        ],
    )(batch_size=128, device=torch.device("cpu"), rng=torch.Generator().manual_seed(10))
    assert int(st_vcc_x.contract.known_future_mask.sum().item()) > 0
    assert int(st_vcc_base.contract.known_future_mask.sum().item()) > 0

    # Claude L2: VCC clears stale _dag_row_sha256 after pre-mask mutation; Planner resolves deferred contract
    st_clr = Seq([
        SpectralGPNode(seq_len=64, history_len=32, channels=4),
        CausalLaggedSCMNode(history_len=32, edge_prob=0.5, min_lag=1, max_lag=4),
        PackedMixtureNode(families={"m": _CopyCh0ToCh1()}, output_keys={"latent"}, family_key="fr29_clr"),
        VariableChannelCountNode(min_channels=2, max_channels=3),
    ])(_empty_state(64), rng=torch.Generator().manual_seed(10))
    assert "_dag_row_sha256" not in st_clr.meta["causal_dag"]

    class _DeferThenPlan(ProcessNode):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            s = FluidQueueNode(seq_len=64, history_len=32, channels=2, coupled_observables=True)(state, rng=rng)
            s = PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(s, rng=rng)
            s = PackedMixtureNode(families={"m": _CopyCh0ToCh1()}, output_keys={"latent"}, family_key="fr29_dp_in")(s, rng=rng)
            return PostCouplingRolePlanner(seq_len=64, history_len=32, known_future_prob=1.0)(s, rng=rng)

    st_dp = PackedMixtureNode(
        families={"o": _DeferThenPlan()}, output_keys={"latent", "channel_contract"}, family_key="fr29_dp_out"
    )(_empty_state(64), rng=torch.Generator().manual_seed(10))
    assert not bool(st_dp.data["channel_contract"].known_future_mask.any().item())
