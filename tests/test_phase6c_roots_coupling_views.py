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
    assert _tensor_digest(st_gpu.data["latent"]) == "2a8909f388ff7b02"
    assert (
        _tensor_digest(st_gpu.meta["tier1_params"]["SpectralGPNode"]["kernel_ids"])
        == "f446ea3277198d2e"
    )
    assert "rq_alpha" not in st_gpu.meta["tier1_params"]["SpectralGPNode"]
    assert "secondary_kernel_ids" not in st_gpu.meta["tier1_params"]["SpectralGPNode"]

    gp_p = SpectralGPNode(seq_len=128, history_len=32, channels=4, pack_kernels=True)
    st_gpp = gp_p(_empty_state(6), rng=torch.Generator().manual_seed(101))
    assert _tensor_digest(st_gpp.data["latent"]) == "7bc31e1c8960ed4f"
    assert (
        _tensor_digest(st_gpp.meta["tier1_params"]["SpectralGPNode"]["kernel_ids"])
        == "44d0957b41c65795"
    )

    # Strict legacy state_dict round-trip
    gp_reload = SpectralGPNode(seq_len=128, history_len=32, channels=4)
    gp_reload.load_state_dict(gp_u.state_dict(), strict=True)

    arma = FFTArmaNode(seq_len=128, history_len=32, channels=4, diff_prob=0.3)
    st_arma = arma(_empty_state(6), rng=torch.Generator().manual_seed(102))
    assert _tensor_digest(st_arma.data["latent"]) == "8e4f583c77840b8f"

    ets = AdditiveETSNode(seq_len=128, history_len=32, channels=4)
    st_ets = ets(_empty_state(6), rng=torch.Generator().manual_seed(103))
    assert _tensor_digest(st_ets.data["latent"]) == "9377aa5012f2ded6"

    ets_r = AdditiveETSNode(
        seq_len=128, history_len=32, channels=4, seasonal_period_range=(8, 24)
    )
    st_ets_r = ets_r(_empty_state(6), rng=torch.Generator().manual_seed(103))
    assert _tensor_digest(st_ets_r.data["latent"]) == "5bf637ddb975bcef"

    wave = NonSinusoidalWaveNode(seq_len=128, history_len=32, channels=4)
    st_wave = wave(_empty_state(6), rng=torch.Generator().manual_seed(104))
    assert _tensor_digest(st_wave.data["latent"]) == "20f4155a66a472de"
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
    from aiono.core.types import InterventionSpec
    from aiono.processes.covariates import CovariateDriversNode, CovariateEffectsNode
    from aiono.processes.graph import PackedMixtureNode, Parallel, ProcessGraph, Scope, Switch
    from aiono.processes.roots_v21 import FluidQueueNode, QUEUE_OBSERVABLES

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
    from aiono.processes.roots_v21 import ForecastPFNNode, IntermittentDemandNode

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
    from aiono.processes.roots_v21 import (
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
    from aiono.core.types import InterventionSpec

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
