"""Built-in pure-PyTorch exact compositional GP offline shard bank builder.

Uses clean-room ``float64`` structured algebra for ``linear^m``,
``linear + stationary``, and ``linear^m * stationary`` terms, nonnegative
Jacobi-Anger modified-Bessel Fourier expansion for arbitrary continuous-period
``periodic`` kernels (and products with linear/stationary kernels), an exact
homoscedastic diagonal-nugget split eliminating roundoff negative eigenvalues,
and adaptive power-of-two circulant embedding (Wood & Chan 1994; Dietrich &
Newsam 1997). Falls back to exact dense ``float64`` Cholesky factorization on
the complete original covariance matrix whenever negative circulant spectral
mass exceeds ``clip_tol``, a periodic expansion overflows the harmonic/drop
budget (falling back to dense Cholesky when ``cholesky_fallback=True``), or a
Fourier basis exceeds ``_MAX_FOURIER_MODES`` (256 when multiplied with smooth
stationary terms in product mode) or ``_MAX_PURE_FOURIER_MODES`` (1024 for
periodic terms in sum mode and pure periodic / ``linear^m * periodic`` products
without smooth stationary terms).

Per-trajectory kernel specifications and solver diagnostics are sealed inside
``meta/kernel_expressions.json`` and ``meta/clipped_spectral_mass.bin``.
``is_exact_bank`` checks zero circulant spectral clipping, zero jitter, and
zero applied clipping mass (it does not imply zero periodic Jacobi-Anger
harmonic truncation error). Linear kernels use marginal variance
``t_norm^2 + 0.25`` for ``t_norm`` in ``[-1, 1]``.
Zero extra dependencies beyond PyTorch.

Lean: ``lean/Aiono/GP/{Kernels,JacobiAnger,Circulant,Sampling}.lean``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .manifest import SUPPORTED_SPLITS, ShardManifest, _stable_str_seed_id, write_shard_bank

SUPPORTED_EXACT_GP_KERNELS: tuple[str, ...] = (
    "rbf",
    "matern15",
    "matern25",
    "rq",
    "periodic",
    "linear",
)
_SMOOTH_STATIONARY_KERNELS = frozenset({"rbf", "matern15", "matern25", "rq"})
_STATIONARY_KERNELS = _SMOOTH_STATIONARY_KERNELS | {"periodic"}
_MAX_FOURIER_MODES = 256
_MAX_PURE_FOURIER_MODES = 1024
_PERIODIC_TAIL_TOL = 1e-14
_PERIODIC_DROP_BUDGET = 1e-12
_WOOD_CHAN_CHUNK = 32
_INV_SQRT2 = 0.7071067811865476


@dataclass(frozen=True)
class _GPSampleResult:
    samples: torch.Tensor  # [C, T] float64
    applied_clipped_mass: float
    pre_fallback_neg_mass: float
    used_cholesky: bool
    used_jitter: float
    solver_mode: str
    fft_len: int


def _eval_kernel_from_dist(
    name: str,
    dist: torch.Tensor,
    *,
    lengthscale: float,
    period: float,
    rq_alpha: float,
) -> torch.Tensor:
    abs_d = dist.abs()
    if name == "rbf":
        return torch.exp(-0.5 * (abs_d / lengthscale).square())
    if name == "matern15":
        scaled = math.sqrt(3.0) * abs_d / lengthscale
        return (1.0 + scaled) * torch.exp(-scaled)
    if name == "matern25":
        scaled = math.sqrt(5.0) * abs_d / lengthscale
        return (1.0 + scaled + (scaled * scaled) / 3.0) * torch.exp(-scaled)
    if name == "rq":
        return (1.0 + (abs_d * abs_d) / (2.0 * rq_alpha * lengthscale * lengthscale)).pow(-rq_alpha)
    if name == "periodic":
        sin_term = torch.sin(math.pi * abs_d / period)
        return torch.exp(-2.0 * (sin_term / lengthscale).square())
    raise ValueError(f"Kernel {name!r} is not stationary.")


def _eval_cov_matrix(
    terms: list[tuple[str, float, float, float, float]],
    combine_mode: str,
    t_idx: torch.Tensor,
    *,
    noise_var: float,
) -> torch.Tensor:
    """Build exact dense ``float64`` covariance matrix ``[T, T]``."""
    seq_len = int(t_idx.shape[0])
    dist = t_idx[:, None] - t_idx[None, :]  # [T, T]
    t_norm = (t_idx - 0.5 * float(seq_len - 1)) / max(1.0, 0.5 * float(seq_len - 1))
    lin_base = t_norm[:, None] * t_norm[None, :] + 0.25  # [T, T]

    acc: torch.Tensor | None = None
    for name, ls, period, rq_alpha, weight in terms:
        if name == "linear":
            k_mat = lin_base * weight
        else:
            k_mat = _eval_kernel_from_dist(
                name, dist, lengthscale=ls, period=period, rq_alpha=rq_alpha
            ) * weight
        if acc is None:
            acc = k_mat
        elif combine_mode == "sum":
            acc = acc + k_mat
        else:
            acc = acc * k_mat
    assert acc is not None
    eye = torch.eye(seq_len, dtype=torch.float64, device=t_idx.device)
    return acc + noise_var * eye


def _cholesky_sample(
    cov: torch.Tensor,
    channels: int,
    *,
    rng: torch.Generator,
) -> tuple[torch.Tensor, float]:
    """Sample ``[C, T]`` from exact dense ``float64`` covariance with jitter ladder."""
    seq_len = int(cov.shape[0])
    eye = torch.eye(seq_len, dtype=torch.float64, device=cov.device)
    chol: torch.Tensor | None = None
    used_jitter = 0.0
    for jitter in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
        cand = cov if jitter == 0.0 else cov + jitter * eye
        chol_cand, info = torch.linalg.cholesky_ex(cand)
        if int(info.item()) == 0:
            chol = chol_cand
            used_jitter = jitter
            break
    if chol is None:
        raise RuntimeError("Exact GP Cholesky factorization failed even with 1e-4 jitter.")
    z = torch.randn((seq_len, channels), generator=rng, device=cov.device, dtype=torch.float64)
    samples = (chol @ z).transpose(0, 1).contiguous()  # [C, T]
    return samples, used_jitter


def _jacobi_anger_weights(
    lengthscale: float,
    *,
    tail_tol: float = _PERIODIC_TAIL_TOL,
    max_order: int = 128,
) -> list[float] | None:
    """Compute nonnegative Fourier weights ``[c_0, c_1, ..., c_K]`` for a periodic kernel.

    Uses the exact identity ``exp(-2 sin^2(pi*tau/p) / l^2) = exp(-z) * exp(z cos(2*pi*tau/p))``
    with ``z = 1 / l^2`` and Miller's backward recurrence for scaled modified Bessel
    functions ``exp(-z) * I_k(z)``, normalized by ``I_0(z) + 2 sum_{k>=1} I_k(z) = exp(z)``.
    Returns ``None`` if the required backward-recurrence horizon ``top`` exceeds
    ``max_order * 4 + 96``, normalization is non-finite/non-positive, or more
    than ``max_order`` harmonics are required to reach ``tail_tol``.
    """
    if lengthscale <= 0.0:
        raise ValueError(f"periodic lengthscale must be > 0, got {lengthscale}.")
    z = 1.0 / (lengthscale * lengthscale)
    if z == 0.0:
        return [1.0]
    top = max(48, int(math.ceil(z + 16.0 * math.sqrt(z) + 48.0)))
    if top > max_order * 4 + 96:
        return None
    f_next = 0.0
    f_curr = 1.0
    vals = [0.0] * (top + 1)
    vals[top] = f_curr
    for order in range(top, 0, -1):
        f_prev = (2.0 * order / z) * f_curr + f_next
        if f_prev > 1e100:
            scale = 1e-100
            f_prev *= scale
            f_curr *= scale
            f_next *= scale
            for idx in range(order, top + 1):
                vals[idx] *= scale
        vals[order - 1] = f_prev
        f_next = f_curr
        f_curr = f_prev

    norm = vals[0] + 2.0 * sum(vals[1:])
    if not math.isfinite(norm) or norm <= 0.0:
        return None
    weights: list[float] = [vals[0] / norm]
    cum_mass = weights[0]
    if 1.0 - cum_mass <= tail_tol:
        return weights
    limit = min(top, max_order)
    for order in range(1, limit + 1):
        c_k = 2.0 * vals[order] / norm
        weights.append(c_k)
        cum_mass += c_k
        if 1.0 - cum_mass <= tail_tol:
            return weights
    return None


def _periodic_product_cosine_terms(
    periodic_terms: list[tuple[str, float, float, float, float]],
    *,
    max_modes: int = _MAX_FOURIER_MODES,
) -> list[tuple[float, float]] | None:
    """Multiply nonnegative Jacobi-Anger cosine expansions via product-to-sum.

    Returns ``[(alpha_r, omega_r), ...]`` with ``alpha_r > 0`` and ``omega_r >= 0``
    so ``prod k_per(tau) ~= sum_r alpha_r cos(omega_r tau)``. Returns ``None`` if
    any factor exceeds the harmonic cap, cumulative dropped mass (modes with
    ``alpha < 1e-16``) exceeds ``_PERIODIC_DROP_BUDGET`` (``1e-12``), or the
    expanded real basis exceeds ``max_modes``.
    """
    modes: dict[float, float] = {0.0: 1.0}  # exact float64 omega -> alpha
    dropped_mass = 0.0

    def _add_mode(target: dict[float, float], omega: float, alpha: float) -> None:
        nonlocal dropped_mass
        if alpha <= 0.0:
            return
        if alpha < 1e-16:
            dropped_mass += alpha
            return
        # Preserve exact float64 angular frequency keys (zero DC/phase folding).
        target[omega] = target.get(omega, 0.0) + alpha

    for _, ls, period, _, _ in periodic_terms:
        if period <= 0.0:
            raise ValueError(f"periodic period must be > 0, got {period}.")
        c_weights = _jacobi_anger_weights(ls)
        if c_weights is None:
            return None
        base_omega = 2.0 * math.pi / period
        next_modes: dict[float, float] = {}
        c0 = c_weights[0]
        for omega_prev, alpha_prev in modes.items():
            _add_mode(next_modes, omega_prev, alpha_prev * c0)
            for order in range(1, len(c_weights)):
                wk = order * base_omega
                half_prod = 0.5 * alpha_prev * c_weights[order]
                _add_mode(next_modes, omega_prev + wk, half_prod)
                _add_mode(next_modes, abs(omega_prev - wk), half_prod)
        if dropped_mass > _PERIODIC_DROP_BUDGET:
            return None
        num_real_basis = sum(1 if omega == 0.0 else 2 for omega in next_modes)
        if num_real_basis > max_modes:
            return None
        modes = next_modes
    return [(alpha, omega) for omega, alpha in sorted(modes.items())]


def _build_linear_basis(t_norm: torch.Tensor, degree: int) -> torch.Tensor:
    """Build exact binomial factor basis ``[degree + 1, T]`` for ``(t_norm t_norm^T + 0.25)^degree``."""
    basis_rows: list[torch.Tensor] = []
    for power in range(degree + 1):
        coeff = math.sqrt(math.comb(degree, power) * (0.25 ** (degree - power)))
        t_pow = torch.ones_like(t_norm) if power == 0 else t_norm.pow(power)
        basis_rows.append(coeff * t_pow)
    return torch.stack(basis_rows, dim=0)  # [degree + 1, T]


def _build_cosine_basis(
    cosine_terms: list[tuple[float, float]],
    t_idx: torch.Tensor,
) -> torch.Tensor:
    """Build exact real Fourier feature basis ``[R, T]`` for nonnegative cosine terms."""
    rows: list[torch.Tensor] = []
    for alpha, omega in cosine_terms:
        amp = math.sqrt(alpha)
        if omega == 0.0:
            rows.append(torch.full_like(t_idx, amp))
        else:
            phase = omega * t_idx
            rows.append(amp * torch.cos(phase))
            rows.append(amp * torch.sin(phase))
    return torch.stack(rows, dim=0)  # [R, T]


def _adaptive_circulant_eigvals(
    terms: list[tuple[str, float, float, float, float]],
    combine_mode: str,
    total_len: int,
    *,
    nugget: float,
    clip_tol: float,
    max_pad_factor: int,
    max_fft_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, int, float]:
    """Compute clean-room adaptive power-of-two circulant eigenvalues (Wood & Chan 1994).

    Always enforces ``m_len >= 2 * max(total_len, 2)`` (never truncating below
    the symmetric Toeplitz embedding floor ``2 * (T - 1)``) and evaluates the
    exact weighted real-FFT negative spectral mass on every candidate, stopping
    as soon as ``clipped_frac <= clip_tol``.
    """
    min_embed_len = 2 * max(total_len, 2)
    start_m = 1 << (min_embed_len - 1).bit_length()
    cap_m = min(max_pad_factor * max(total_len, 2), max_fft_len)
    if cap_m < start_m:
        raise ValueError(
            f"FFT budget min(max_pad_factor*T={max_pad_factor * max(total_len, 2)}, "
            f"max_fft_len={max_fft_len})={cap_m} is below the required power-of-two "
            f"Toeplitz circulant embedding length {start_m} for total_len={total_len}."
        )

    best_eigvals: torch.Tensor | None = None
    best_m = start_m
    best_clip = float("inf")

    m_len = start_m
    while True:
        pad_len = m_len // 2
        lags = torch.arange(pad_len + 1, dtype=torch.float64, device=device)
        r_acc: torch.Tensor | None = None
        for name, ls, period, rq_alpha, weight in terms:
            r_term = _eval_kernel_from_dist(
                name, lags, lengthscale=ls, period=period, rq_alpha=rq_alpha
            ) * weight
            if r_acc is None:
                r_acc = r_term
            elif combine_mode == "sum":
                r_acc = r_acc + r_term
            else:
                r_acc = r_acc * r_term
        assert r_acc is not None
        r_acc = r_acc.clone()
        r_acc[0] = r_acc[0] + nugget

        first_row = torch.cat([r_acc, r_acc[1:-1].flip(dims=(0,))], dim=0)  # [m_len]
        eigvals = torch.fft.rfft(first_row).real  # [pad_len + 1]

        # Exact symmetric circulant eigenvalue mass accounting (interior bins count twice).
        weights = torch.full_like(eigvals, 2.0)
        weights[0] = 1.0
        if m_len % 2 == 0:
            weights[-1] = 1.0
        neg_mass = float(((-eigvals.clamp(max=0.0)) * weights).sum().item())
        tot_mass = float((eigvals.abs() * weights).sum().item())
        clipped_frac = 0.0 if tot_mass == 0.0 else neg_mass / tot_mass

        if clipped_frac < best_clip:
            best_eigvals = eigvals
            best_m = m_len
            best_clip = clipped_frac
        if clipped_frac <= clip_tol or m_len * 2 > cap_m:
            break
        m_len *= 2

    assert best_eigvals is not None
    return best_eigvals, best_m, best_clip


def _draw_from_circulant_eigvals(
    eigvals: torch.Tensor,
    m_len: int,
    total_len: int,
    num_draws: int,
    *,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Sample ``[num_draws, total_len]`` float64 paths using orthonormal ``irfft``."""
    eig_pos = eigvals.clamp(min=0.0)
    num_freq = int(eig_pos.shape[0])
    re = torch.randn((num_draws, num_freq), generator=rng, device=device, dtype=torch.float64)
    im = torch.randn((num_draws, num_freq), generator=rng, device=device, dtype=torch.float64)
    re_s = re * _INV_SQRT2
    im_s = im * _INV_SQRT2
    re_s[:, 0] = re[:, 0]
    im_s[:, 0] = 0.0
    if m_len % 2 == 0:
        re_s[:, -1] = re[:, -1]
        im_s[:, -1] = 0.0
    z_freq = torch.complex(re_s, im_s)
    scale = torch.sqrt(eig_pos)[None, :]  # [1, num_freq]
    full = torch.fft.irfft(z_freq * scale, n=m_len, norm="ortho")  # [num_draws, m_len]
    return full[:, :total_len].contiguous()


def _sample_stationary_group(
    terms: list[tuple[str, float, float, float, float]],
    combine_mode: str,
    total_len: int,
    num_draws: int,
    *,
    nugget: float,
    clip_tol: float,
    max_pad_factor: int,
    max_fft_len: int,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, int, float]:
    """Sample ``[num_draws, total_len]`` from stationary non-periodic terms + ``nugget * I``."""
    if total_len == 1:
        var0 = float(
            _eval_cov_matrix(
                terms,
                combine_mode,
                torch.zeros((1,), dtype=torch.float64, device=device),
                noise_var=nugget,
            )[0, 0].item()
        )
        std0 = math.sqrt(max(0.0, var0))
        draws = (
            torch.randn((num_draws, 1), generator=rng, device=device, dtype=torch.float64) * std0
        )
        return draws, 0, 0.0

    eigvals, m_len, clipped_frac = _adaptive_circulant_eigvals(
        terms,
        combine_mode,
        total_len,
        nugget=nugget,
        clip_tol=clip_tol,
        max_pad_factor=max_pad_factor,
        max_fft_len=max_fft_len,
        device=device,
    )
    chunks: list[torch.Tensor] = []
    remaining = num_draws
    while remaining > 0:
        batch = min(remaining, max(1, _WOOD_CHAN_CHUNK))
        chunks.append(
            _draw_from_circulant_eigvals(
                eigvals, m_len, total_len, batch, rng=rng, device=device
            )
        )
        remaining -= batch
    return torch.cat(chunks, dim=0), m_len, clipped_frac


def _sample_basis_modulated(
    basis: torch.Tensor,  # [R, T]
    stat_terms: list[tuple[str, float, float, float, float]],
    total_len: int,
    channels: int,
    *,
    noise_var: float,
    clip_tol: float,
    cholesky_fallback: bool,
    full_terms: list[tuple[str, float, float, float, float]],
    combine_mode: str,
    solver_mode: str,
    max_pad_factor: int,
    max_fft_len: int,
    rng: torch.Generator,
    device: torch.device,
) -> _GPSampleResult:
    """Sample ``sum_r f_r(t) u_r(t) + noise`` with exact homoscedastic diagonal-nugget split."""
    t_idx = torch.arange(total_len, dtype=torch.float64, device=device)
    num_modes = int(basis.shape[0])
    if not stat_terms:
        z = torch.randn((channels, num_modes), generator=rng, device=device, dtype=torch.float64)
        sample = z @ basis  # [C, T]
        if noise_var > 0.0:
            eps = torch.randn((channels, total_len), generator=rng, device=device, dtype=torch.float64)
            sample = sample + math.sqrt(noise_var) * eps
        return _GPSampleResult(
            samples=sample.contiguous(),
            applied_clipped_mass=0.0,
            pre_fallback_neg_mass=0.0,
            used_cholesky=False,
            used_jitter=0.0,
            solver_mode=solver_mode,
            fft_len=0,
        )

    # Exact homoscedastic diagonal-nugget split:
    # u_r ~ N(0, K_stat + delta * I) and residual diag noise variance d(t) = noise_var - delta * q(t) >= 0.5 * noise_var.
    q_diag = basis.square().sum(dim=0)  # [T]
    q_max = float(q_diag.max().item())
    delta = (0.5 * noise_var / q_max) if (noise_var > 0.0 and q_max > 0.0) else 0.0

    # First check embedding quality without consuming extra draws if Cholesky fallback is needed.
    if total_len == 1:
        var0 = float(
            _eval_cov_matrix(
                stat_terms,
                "product",
                torch.zeros((1,), dtype=torch.float64, device=device),
                noise_var=delta,
            )[0, 0].item()
        )
        eigvals = None
        m_len = 0
        clipped_frac = 0.0
    else:
        var0 = 0.0
        eigvals, m_len, clipped_frac = _adaptive_circulant_eigvals(
            stat_terms,
            "product",
            total_len,
            nugget=delta,
            clip_tol=clip_tol,
            max_pad_factor=max_pad_factor,
            max_fft_len=max_fft_len,
            device=device,
        )

    if clipped_frac > clip_tol and cholesky_fallback:
        cov = _eval_cov_matrix(full_terms, combine_mode, t_idx, noise_var=noise_var)
        samples, used_jitter = _cholesky_sample(cov, channels, rng=rng)
        return _GPSampleResult(
            samples=samples,
            applied_clipped_mass=0.0,
            pre_fallback_neg_mass=clipped_frac,
            used_cholesky=True,
            used_jitter=used_jitter,
            solver_mode="cholesky_fallback",
            fft_len=m_len,
        )

    acc = torch.zeros((channels, total_len), dtype=torch.float64, device=device)  # [C, T]
    chunk_modes = max(1, _WOOD_CHAN_CHUNK // max(1, channels))
    for start in range(0, num_modes, chunk_modes):
        end = min(num_modes, start + chunk_modes)
        cur = end - start
        if total_len == 1:
            u_chunk = torch.randn(
                (cur, channels, 1), generator=rng, device=device, dtype=torch.float64
            ) * math.sqrt(max(0.0, var0))
        else:
            assert eigvals is not None
            raw_u = _draw_from_circulant_eigvals(
                eigvals, m_len, total_len, cur * channels, rng=rng, device=device
            )  # [cur * C, T]
            u_chunk = raw_u.reshape(cur, channels, total_len)  # [cur, C, T]
        acc = acc + (u_chunk * basis[start:end, None, :]).sum(dim=0)

    if noise_var > 0.0:
        resid_var = (noise_var - delta * q_diag).clamp(min=0.0)  # [T]
        eps = torch.randn((channels, total_len), generator=rng, device=device, dtype=torch.float64)
        acc = acc + eps * torch.sqrt(resid_var)[None, :]

    return _GPSampleResult(
        samples=acc.contiguous(),
        applied_clipped_mass=clipped_frac,
        pre_fallback_neg_mass=clipped_frac,
        used_cholesky=False,
        used_jitter=0.0,
        solver_mode=solver_mode,
        fft_len=m_len,
    )


def _sample_gp_trajectory(
    terms: list[tuple[str, float, float, float, float]],
    combine_mode: str,
    total_len: int,
    channels: int,
    *,
    noise_var: float,
    clip_tol: float,
    cholesky_fallback: bool,
    max_pad_factor: int = 16,
    max_fft_len: int = 65536,
    rng: torch.Generator,
    device: torch.device,
) -> _GPSampleResult:
    """Sample one compositional GP trajectory via exact structured fast paths or dense Cholesky."""
    if any(weight < 0.0 for *_, weight in terms):
        raise ValueError("GP kernel term weights must be non-negative.")
    t_idx = torch.arange(total_len, dtype=torch.float64, device=device)
    t_norm = (t_idx - 0.5 * float(total_len - 1)) / max(1.0, 0.5 * float(total_len - 1))

    if combine_mode == "sum":
        smooth_terms = [t for t in terms if t[0] in _SMOOTH_STATIONARY_KERNELS]
        periodic_terms = [t for t in terms if t[0] == "periodic"]
        linear_terms = [t for t in terms if t[0] == "linear"]

        # Pre-check smooth stationary circulant embedding before sampling other terms.
        smooth_eigvals: torch.Tensor | None = None
        smooth_m = 0
        smooth_clip = 0.0
        if smooth_terms and total_len > 1:
            smooth_eigvals, smooth_m, smooth_clip = _adaptive_circulant_eigvals(
                smooth_terms,
                "sum",
                total_len,
                nugget=noise_var,
                clip_tol=clip_tol,
                max_pad_factor=max_pad_factor,
                max_fft_len=max_fft_len,
                device=device,
            )
            if smooth_clip > clip_tol and cholesky_fallback:
                cov = _eval_cov_matrix(terms, combine_mode, t_idx, noise_var=noise_var)
                samples, used_jitter = _cholesky_sample(cov, channels, rng=rng)
                return _GPSampleResult(
                    samples=samples,
                    applied_clipped_mass=0.0,
                    pre_fallback_neg_mass=smooth_clip,
                    used_cholesky=True,
                    used_jitter=used_jitter,
                    solver_mode="cholesky_fallback",
                    fft_len=smooth_m,
                )

        # Pre-check Jacobi-Anger periodic expansions; honor cholesky_fallback=False cleanly.
        periodic_bases: list[tuple[float, torch.Tensor]] = []
        overflow_periodic_terms: list[tuple[str, float, float, float, float]] = []
        for term in periodic_terms:
            _, ls, period, _, weight = term
            cos_terms = _periodic_product_cosine_terms(
                [("periodic", ls, period, 1.0, 1.0)], max_modes=_MAX_PURE_FOURIER_MODES
            )
            if cos_terms is None:
                if cholesky_fallback:
                    cov = _eval_cov_matrix(terms, combine_mode, t_idx, noise_var=noise_var)
                    samples, used_jitter = _cholesky_sample(cov, channels, rng=rng)
                    return _GPSampleResult(
                        samples=samples,
                        applied_clipped_mass=0.0,
                        pre_fallback_neg_mass=0.0,
                        used_cholesky=True,
                        used_jitter=used_jitter,
                        solver_mode="cholesky_fallback",
                        fft_len=0,
                    )
                overflow_periodic_terms.append(term)
            else:
                periodic_bases.append((weight, _build_cosine_basis(cos_terms, t_idx)))

        if overflow_periodic_terms:
            # Best-effort Wood-Chan on smooth + overflowing periodic terms without dense Cholesky.
            stat_all = [*smooth_terms, *overflow_periodic_terms]
            draws, stat_m, stat_clip = _sample_stationary_group(
                stat_all,
                "sum",
                total_len,
                channels,
                nugget=noise_var,
                clip_tol=clip_tol,
                max_pad_factor=max_pad_factor,
                max_fft_len=max_fft_len,
                rng=rng,
                device=device,
            )
            acc = draws
            if linear_terms:
                lin_weight = sum(weight for *_, weight in linear_terms)
                if lin_weight > 0.0:
                    lin_basis = _build_linear_basis(t_norm, degree=1)
                    z_lin = torch.randn((channels, 2), generator=rng, device=device, dtype=torch.float64)
                    acc = acc + math.sqrt(lin_weight) * (z_lin @ lin_basis)
            for weight, p_basis in periodic_bases:
                if weight > 0.0:
                    z_per = torch.randn(
                        (channels, int(p_basis.shape[0])),
                        generator=rng,
                        device=device,
                        dtype=torch.float64,
                    )
                    acc = acc + math.sqrt(weight) * (z_per @ p_basis)
            return _GPSampleResult(
                samples=acc.contiguous(),
                applied_clipped_mass=stat_clip,
                pre_fallback_neg_mass=stat_clip,
                used_cholesky=False,
                used_jitter=0.0,
                solver_mode="structured_wood_chan" if (linear_terms or periodic_bases) else "wood_chan",
                fft_len=stat_m,
            )

        acc = torch.zeros((channels, total_len), dtype=torch.float64, device=device)  # [C, T]
        if smooth_terms:
            if total_len == 1:
                var0 = float(
                    _eval_cov_matrix(
                        smooth_terms,
                        "sum",
                        torch.zeros((1,), dtype=torch.float64, device=device),
                        noise_var=noise_var,
                    )[0, 0].item()
                )
                acc = acc + torch.randn(
                    (channels, 1), generator=rng, device=device, dtype=torch.float64
                ) * math.sqrt(max(0.0, var0))
            else:
                assert smooth_eigvals is not None
                acc = acc + _draw_from_circulant_eigvals(
                    smooth_eigvals, smooth_m, total_len, channels, rng=rng, device=device
                )

        if linear_terms:
            lin_weight = sum(weight for *_, weight in linear_terms)
            if lin_weight > 0.0:
                lin_basis = _build_linear_basis(t_norm, degree=1)  # [2, T]
                z_lin = torch.randn((channels, 2), generator=rng, device=device, dtype=torch.float64)
                acc = acc + math.sqrt(lin_weight) * (z_lin @ lin_basis)

        for weight, p_basis in periodic_bases:
            if weight > 0.0:
                z_per = torch.randn(
                    (channels, int(p_basis.shape[0])),
                    generator=rng,
                    device=device,
                    dtype=torch.float64,
                )
                acc = acc + math.sqrt(weight) * (z_per @ p_basis)

        if not smooth_terms and noise_var > 0.0:
            eps = torch.randn((channels, total_len), generator=rng, device=device, dtype=torch.float64)
            acc = acc + math.sqrt(noise_var) * eps

        if smooth_terms and not linear_terms and not periodic_bases:
            mode = "wood_chan"
        elif smooth_terms:
            mode = "structured_wood_chan"
        elif periodic_bases and not linear_terms:
            mode = "periodic_fourier"
        else:
            mode = "structured_rank"

        return _GPSampleResult(
            samples=acc.contiguous(),
            applied_clipped_mass=smooth_clip,
            pre_fallback_neg_mass=smooth_clip,
            used_cholesky=False,
            used_jitter=0.0,
            solver_mode=mode,
            fft_len=smooth_m,
        )

    # Product mode.
    prod_weight = math.prod(weight for *_, weight in terms)
    if prod_weight == 0.0:
        eps = torch.randn((channels, total_len), generator=rng, device=device, dtype=torch.float64)
        return _GPSampleResult(
            samples=(math.sqrt(noise_var) * eps).contiguous(),
            applied_clipped_mass=0.0,
            pre_fallback_neg_mass=0.0,
            used_cholesky=False,
            used_jitter=0.0,
            solver_mode="structured_rank",
            fft_len=0,
        )

    linear_degree = sum(1 for name, *_ in terms if name == "linear")
    periodic_terms = [t for t in terms if t[0] == "periodic"]
    smooth_terms = [t for t in terms if t[0] in _SMOOTH_STATIONARY_KERNELS]

    if linear_degree == 0 and not periodic_terms:
        # Pure smooth stationary product: pre-check circulant embedding before FFT draws.
        if total_len == 1:
            var0 = float(
                _eval_cov_matrix(
                    smooth_terms,
                    "product",
                    torch.zeros((1,), dtype=torch.float64, device=device),
                    noise_var=noise_var,
                )[0, 0].item()
            )
            draws = torch.randn(
                (channels, 1), generator=rng, device=device, dtype=torch.float64
            ) * math.sqrt(max(0.0, var0))
            return _GPSampleResult(
                samples=draws,
                applied_clipped_mass=0.0,
                pre_fallback_neg_mass=0.0,
                used_cholesky=False,
                used_jitter=0.0,
                solver_mode="wood_chan",
                fft_len=0,
            )
        eigvals, m_len, clipped_frac = _adaptive_circulant_eigvals(
            smooth_terms,
            "product",
            total_len,
            nugget=noise_var,
            clip_tol=clip_tol,
            max_pad_factor=max_pad_factor,
            max_fft_len=max_fft_len,
            device=device,
        )
        if clipped_frac > clip_tol and cholesky_fallback:
            cov = _eval_cov_matrix(terms, combine_mode, t_idx, noise_var=noise_var)
            samples, used_jitter = _cholesky_sample(cov, channels, rng=rng)
            return _GPSampleResult(
                samples=samples,
                applied_clipped_mass=0.0,
                pre_fallback_neg_mass=clipped_frac,
                used_cholesky=True,
                used_jitter=used_jitter,
                solver_mode="cholesky_fallback",
                fft_len=m_len,
            )
        draws = _draw_from_circulant_eigvals(
            eigvals, m_len, total_len, channels, rng=rng, device=device
        )
        return _GPSampleResult(
            samples=draws,
            applied_clipped_mass=clipped_frac,
            pre_fallback_neg_mass=clipped_frac,
            used_cholesky=False,
            used_jitter=0.0,
            solver_mode="wood_chan",
            fft_len=m_len,
        )

    # Construct combined nonnegative basis for linear^m * prod(periodic).
    basis = _build_linear_basis(t_norm, degree=linear_degree) * math.sqrt(prod_weight)
    mode_cap = _MAX_FOURIER_MODES if smooth_terms else _MAX_PURE_FOURIER_MODES
    if periodic_terms:
        cos_terms = _periodic_product_cosine_terms(periodic_terms, max_modes=mode_cap)
        if cos_terms is not None:
            per_basis = _build_cosine_basis(cos_terms, t_idx)  # [R_p, T]
            if int(basis.shape[0]) * int(per_basis.shape[0]) <= mode_cap:
                basis = (basis[:, None, :] * per_basis[None, :, :]).reshape(-1, total_len)
            else:
                cos_terms = None
        if cos_terms is None:
            if not cholesky_fallback:
                # Honor cholesky_fallback=False strictly for BOTH linear_degree==0 and >0.
                stat_all = [
                    (name, ls, period, rq_alpha, 1.0)
                    for name, ls, period, rq_alpha, _ in (*periodic_terms, *smooth_terms)
                ]
                lin_only_basis = _build_linear_basis(t_norm, degree=linear_degree) * math.sqrt(
                    prod_weight
                )
                return _sample_basis_modulated(
                    lin_only_basis,
                    stat_all,
                    total_len,
                    channels,
                    noise_var=noise_var,
                    clip_tol=clip_tol,
                    cholesky_fallback=False,
                    full_terms=terms,
                    combine_mode=combine_mode,
                    solver_mode="wood_chan" if linear_degree == 0 else "structured_wood_chan",
                    max_pad_factor=max_pad_factor,
                    max_fft_len=max_fft_len,
                    rng=rng,
                    device=device,
                )
            cov = _eval_cov_matrix(terms, combine_mode, t_idx, noise_var=noise_var)
            samples, used_jitter = _cholesky_sample(cov, channels, rng=rng)
            return _GPSampleResult(
                samples=samples,
                applied_clipped_mass=0.0,
                pre_fallback_neg_mass=0.0,
                used_cholesky=True,
                used_jitter=used_jitter,
                solver_mode="cholesky_fallback",
                fft_len=0,
            )

    if smooth_terms:
        mode = "structured_wood_chan"
    elif periodic_terms and linear_degree == 0:
        mode = "periodic_fourier"
    else:
        mode = "structured_rank"

    # prod_weight is already folded into `basis`; strip weights on stationary factors so
    # each factor weight is applied exactly once.
    unit_smooth_terms = [
        (name, ls, period, rq_alpha, 1.0)
        for name, ls, period, rq_alpha, _ in smooth_terms
    ]
    return _sample_basis_modulated(
        basis,
        unit_smooth_terms,
        total_len,
        channels,
        noise_var=noise_var,
        clip_tol=clip_tol,
        cholesky_fallback=cholesky_fallback,
        full_terms=terms,
        combine_mode=combine_mode,
        solver_mode=mode,
        max_pad_factor=max_pad_factor,
        max_fft_len=max_fft_len,
        rng=rng,
        device=device,
    )


def _wood_chan_sample(
    terms: list[tuple[str, float, float, float, float]],
    combine_mode: str,
    total_len: int,
    channels: int,
    *,
    noise_var: float,
    clip_tol: float,
    cholesky_fallback: bool,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, float, float, bool, float]:
    """Backward-compatible 5-tuple GP sampler wrapper over ``_sample_gp_trajectory``.

    Returns:
        ``(samples [C, T], applied_clipped_mass, pre_fallback_neg_mass, used_cholesky, used_jitter)``.
    """
    result = _sample_gp_trajectory(
        terms,
        combine_mode,
        total_len,
        channels,
        noise_var=noise_var,
        clip_tol=clip_tol,
        cholesky_fallback=cholesky_fallback,
        rng=rng,
        device=device,
    )
    return (
        result.samples,
        result.applied_clipped_mass,
        result.pre_fallback_neg_mass,
        result.used_cholesky,
        result.used_jitter,
    )


def build_exact_gp_bank(
    output_dir: str | Path,
    *,
    split: str = "train",
    num_trajectories: int = 256,
    channels: int = 4,
    total_len: int = 576,
    min_history_len: int = 64,
    kernels: Sequence[str] = SUPPORTED_EXACT_GP_KERNELS,
    lengthscale_range: tuple[float, float] = (4.0, 48.0),
    period_range: tuple[float, float] = (12.0, 96.0),
    noise_var_range: tuple[float, float] = (1e-4, 2e-2),
    max_terms: int = 2,
    clip_tol: float = 1e-10,
    cholesky_fallback: bool = True,
    max_pad_factor: int = 16,
    max_fft_len: int = 65536,
    master_seed: int = 42,
    shard_size: int = 256,
    device: str | torch.device = "cpu",
    commit_sha: str = "unknown",
    overwrite: bool = False,
) -> ShardManifest:
    """Build a verified exact compositional GP shard bank with sealed provenance.

    Every trajectory records ``clipped_spectral_mass`` in
    ``meta/clipped_spectral_mass.bin`` and its exact kernel expression plus
    solver mode in ``meta/kernel_expressions.json`` (both manifest-sealed).
    The up-front FFT budget preflight applies when any smooth stationary kernel
    is requested (and ``total_len > 1``); periodic-only runs stay on the
    pure-Fourier path (up to ``_MAX_PURE_FOURIER_MODES``) unless an expansion
    overflows, in which case ``cholesky_fallback=True`` uses dense Cholesky
    while ``cholesky_fallback=False`` falls back to
    ``_adaptive_circulant_eigvals`` (enforcing the same ``2 * T`` power-of-two
    floor at sampling time).
    """
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
    if num_trajectories <= 0 or channels <= 0 or total_len <= 0:
        raise ValueError("num_trajectories, channels, and total_len must be positive.")
    if max_terms < 1:
        raise ValueError("max_terms must be >= 1.")
    if max_pad_factor < 2:
        raise ValueError("max_pad_factor must be >= 2.")
    if max_fft_len < 4:
        raise ValueError("max_fft_len must be >= 4.")
    fam_tuple = tuple(kernels)
    if not fam_tuple:
        raise ValueError("kernels must be non-empty.")
    unknown = [k for k in fam_tuple if k not in SUPPORTED_EXACT_GP_KERNELS]
    if unknown:
        raise ValueError(
            f"Unsupported GP kernels {unknown}; allowed={SUPPORTED_EXACT_GP_KERNELS}."
        )
    if lengthscale_range[0] <= 0.0 or lengthscale_range[0] > lengthscale_range[1]:
        raise ValueError(f"Invalid lengthscale_range {lengthscale_range}; require 0 < low <= high.")
    if period_range[0] <= 0.0 or period_range[0] > period_range[1]:
        raise ValueError(f"Invalid period_range {period_range}; require 0 < low <= high.")
    if noise_var_range[0] < 0.0 or noise_var_range[0] > noise_var_range[1]:
        raise ValueError(f"Invalid noise_var_range {noise_var_range}; require 0 <= low <= high.")
    if noise_var_range[0] == 0.0 and noise_var_range[1] > 0.0:
        raise ValueError(
            "noise_var_range uses log-uniform sampling; pass (0.0, 0.0) for a fixed zero nugget "
            "or a strictly positive lower bound."
        )
    needs_fft = any(k in _SMOOTH_STATIONARY_KERNELS for k in fam_tuple)
    if needs_fft and total_len > 1:
        min_required_fft = 1 << (2 * max(total_len, 2) - 1).bit_length()
        cap_m = min(max_pad_factor * max(total_len, 2), max_fft_len)
        if cap_m < min_required_fft:
            raise ValueError(
                f"FFT budget min(max_pad_factor*T={max_pad_factor * max(total_len, 2)}, "
                f"max_fft_len={max_fft_len})={cap_m} must be >= {min_required_fft} "
                f"for total_len={total_len} (Toeplitz circulant floor 2*T)."
            )

    target_device = torch.device(device)
    from ..core.rng import rng_derive_seed

    split_seed = rng_derive_seed(
        master_seed,
        _stable_str_seed_id("aiono.offline.gp_bank", split),
    )
    meta_seed = rng_derive_seed(
        master_seed,
        _stable_str_seed_id("aiono.offline.gp_bank.params", split),
    )
    gen = torch.Generator(device=target_device).manual_seed(split_seed)
    cpu_gen = torch.Generator(device="cpu").manual_seed(meta_seed)

    out_data = torch.empty((num_trajectories, channels, total_len), dtype=torch.float32)  # [N, C, T]
    clipped_masses = torch.zeros((num_trajectories,), dtype=torch.float64)  # [N]
    pre_fallback_masses = torch.zeros((num_trajectories,), dtype=torch.float64)  # [N]
    eq_ids = torch.zeros((num_trajectories,), dtype=torch.int64)  # [N]
    parent_ids = torch.arange(num_trajectories, dtype=torch.int64)  # [N]
    kernel_expressions: list[dict[str, Any]] = []

    solver_counts = {
        "wood_chan": 0,
        "structured_wood_chan": 0,
        "structured_rank": 0,
        "periodic_fourier": 0,
        "cholesky_fallback": 0,
    }
    num_clipped = 0
    max_jitter = 0.0
    max_fft_len_used = 0

    ls_lo, ls_hi = math.log(lengthscale_range[0]), math.log(lengthscale_range[1])
    per_lo, per_hi = math.log(period_range[0]), math.log(period_range[1])
    fixed_zero_noise = noise_var_range[0] == 0.0 and noise_var_range[1] == 0.0
    nv_lo = 0.0 if fixed_zero_noise else math.log(noise_var_range[0])
    nv_hi = 0.0 if fixed_zero_noise else math.log(noise_var_range[1])

    for idx in range(num_trajectories):
        n_terms = int(torch.randint(1, max_terms + 1, (1,), generator=cpu_gen).item())
        combine_mode = (
            "sum"
            if int(torch.randint(0, 2, (1,), generator=cpu_gen).item()) == 0
            else "product"
        )
        terms: list[tuple[str, float, float, float, float]] = []
        primary_fam_idx = 0
        for t_i in range(n_terms):
            k_idx = int(torch.randint(0, len(fam_tuple), (1,), generator=cpu_gen).item())
            if t_i == 0:
                primary_fam_idx = k_idx
            k_name = fam_tuple[k_idx]
            ls = math.exp(ls_lo + (ls_hi - ls_lo) * float(torch.rand((), generator=cpu_gen).item()))
            if k_name == "periodic":
                ls = 0.5 + 1.5 * float(torch.rand((), generator=cpu_gen).item())
            period = math.exp(
                per_lo + (per_hi - per_lo) * float(torch.rand((), generator=cpu_gen).item())
            )
            rq_alpha = math.exp(
                math.log(0.5)
                + (math.log(4.0) - math.log(0.5)) * float(torch.rand((), generator=cpu_gen).item())
            )
            weight = 1.0 / float(n_terms) if combine_mode == "sum" else 1.0
            terms.append((k_name, ls, period, rq_alpha, weight))

        noise_var = (
            0.0
            if fixed_zero_noise
            else math.exp(nv_lo + (nv_hi - nv_lo) * float(torch.rand((), generator=cpu_gen).item()))
        )
        result = _sample_gp_trajectory(
            terms,
            combine_mode,
            total_len,
            channels,
            noise_var=noise_var,
            clip_tol=clip_tol,
            cholesky_fallback=cholesky_fallback,
            max_pad_factor=max_pad_factor,
            max_fft_len=max_fft_len,
            rng=gen,
            device=target_device,
        )
        out_data[idx] = result.samples.to(device="cpu", dtype=torch.float32)
        clipped_masses[idx] = result.applied_clipped_mass
        pre_fallback_masses[idx] = result.pre_fallback_neg_mass
        eq_ids[idx] = primary_fam_idx
        solver_counts[result.solver_mode] += 1
        max_fft_len_used = max(max_fft_len_used, result.fft_len)
        if result.used_cholesky:
            max_jitter = max(max_jitter, result.used_jitter)
        if not result.used_cholesky and result.applied_clipped_mass > 0.0:
            num_clipped += 1
        kernel_expressions.append(
            {
                "row_id": idx,
                "combine_mode": combine_mode,
                "noise_var": noise_var,
                "solver_mode": result.solver_mode,
                "fft_len": result.fft_len,
                "used_cholesky": result.used_cholesky,
                "applied_clipped_mass": result.applied_clipped_mass,
                "terms": [
                    {
                        "name": name,
                        "lengthscale": ls,
                        "period": period,
                        "rq_alpha": rq_alpha,
                        "weight": weight,
                    }
                    for name, ls, period, rq_alpha, weight in terms
                ],
            }
        )

    max_applied = float(clipped_masses.max().item())
    extra: dict[str, Any] = {
        "builder": "exact_gp",
        "split_seed": split_seed,
        "clip_tol": clip_tol,
        "cholesky_fallback": cholesky_fallback,
        "max_pad_factor": max_pad_factor,
        "max_fft_len": max_fft_len,
        "max_fft_len_used": max_fft_len_used,
        "num_wood_chan": solver_counts["wood_chan"],
        "num_structured_wood_chan": solver_counts["structured_wood_chan"],
        "num_structured_rank": solver_counts["structured_rank"],
        "num_periodic_fourier": solver_counts["periodic_fourier"],
        "num_cholesky_fallback": solver_counts["cholesky_fallback"],
        "num_clipped": num_clipped,
        "max_jitter": max_jitter,
        "max_pre_fallback_clipped_mass": float(pre_fallback_masses.max().item()),
        "max_clipped_spectral_mass": max_applied,
        "mean_clipped_spectral_mass": float(clipped_masses.mean().item()),
        "is_exact_bank": (num_clipped == 0 and max_jitter == 0.0 and max_applied == 0.0),
    }
    return write_shard_bank(
        output_dir,
        data=out_data,
        generator_name="aiono.offline.gp_bank",
        generator_version="0.3.0",
        commit_sha=commit_sha,
        master_seed=master_seed,
        split=split,
        min_history_len=min_history_len,
        equation_families=fam_tuple,
        equation_family_ids=eq_ids,
        parent_trajectory_ids=parent_ids,
        clipped_spectral_mass=clipped_masses,
        extra_companion_json={"kernel_expressions": kernel_expressions},
        benchmark_tag=None,
        saw_text=False,
        has_oracle=False,
        shard_size=shard_size,
        extra=extra,
        overwrite=overwrite,
    )
