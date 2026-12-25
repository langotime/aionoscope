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
