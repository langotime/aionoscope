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
_GP_BATCH_MAX_BYTES = 256 * 1024 * 1024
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
    if not math.isfinite(lengthscale) or lengthscale <= 0.0:
        raise ValueError(f"periodic lengthscale must be finite and > 0, got {lengthscale}.")
    top_limit = max_order * 4 + 96
    if top_limit < 48:
        return None
    # Early budget guard before squaring lengthscale so extreme tiny values never
    # underflow lengthscale * lengthscale to 0.0 or overflow z.
    min_lengthscale = 1.0 / math.sqrt(float(top_limit))
    if lengthscale < min_lengthscale:
        return None
    ls_sq = lengthscale * lengthscale
    if ls_sq == 0.0:
        return None
    z = 1.0 / ls_sq
    if not math.isfinite(z):
        return None
    if z == 0.0:
        return [1.0]
    top = max(48, int(math.ceil(z + 16.0 * math.sqrt(z) + 48.0)))
    if top > top_limit:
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


def _next_pow2(value: int) -> int:
    return 1 << max(0, value - 1).bit_length()


def _canonical_term_key(term: tuple[str, float, float, float, float]) -> tuple[Any, ...]:
    """Return canonical deduplication key containing only parameters used by each kernel."""
    name, ls, period, rq_alpha, weight = term
    if name in ("rbf", "matern15", "matern25"):
        return (name, ls, weight)
    if name == "rq":
        return (name, ls, rq_alpha, weight)
    if name == "periodic":
        return (name, ls, period, weight)
    if name == "linear":
        return (name, weight)
    return term


def _eval_kernel_from_dist_batched(
    name: str,
    dist: torch.Tensor,  # [1, L] or [1, T, T]
    *,
    lengthscale: torch.Tensor,  # [G, 1] or [G, 1, 1]
    period: torch.Tensor,
    rq_alpha: torch.Tensor,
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


def _adaptive_circulant_eigvals_batched(
    term_names: tuple[str, ...],
    params_by_term: list[tuple[list[float], list[float], list[float], list[float]]],
    combine_mode: str,
    total_len: int,
    *,
    nuggets: list[float],
    clip_tol: float,
    max_pad_factor: int,
    max_fft_len: int,
    device: torch.device,
) -> tuple[list[torch.Tensor], list[int], list[float]]:
    """Compute adaptive power-of-two circulant eigenvalues for a homogeneous kernel-name bucket.

    Returns per-trajectory ``(eigvals_list, m_len_list, clipped_frac_list)`` while
    performing only one host-device sync per FFT escalation level across the bucket.
    """
    num_rows = len(nuggets)
    min_embed_len = 2 * max(total_len, 2)
    start_m = 1 << (min_embed_len - 1).bit_length()
    cap_m = min(max_pad_factor * max(total_len, 2), max_fft_len)
    if cap_m < start_m:
        raise ValueError(
            f"FFT budget min(max_pad_factor*T={max_pad_factor * max(total_len, 2)}, "
            f"max_fft_len={max_fft_len})={cap_m} is below the required power-of-two "
            f"Toeplitz circulant embedding length {start_m} for total_len={total_len}."
        )

    ls_t = [torch.tensor(ls, dtype=torch.float64, device=device)[:, None] for ls, _, _, _ in params_by_term]
    per_t = [torch.tensor(per, dtype=torch.float64, device=device)[:, None] for _, per, _, _ in params_by_term]
    rq_t = [torch.tensor(rq, dtype=torch.float64, device=device)[:, None] for _, _, rq, _ in params_by_term]
    wt_t = [torch.tensor(wt, dtype=torch.float64, device=device)[:, None] for _, _, _, wt in params_by_term]
    nug_t = torch.tensor(nuggets, dtype=torch.float64, device=device)  # [G]

    best_eigvals: list[torch.Tensor | None] = [None] * num_rows
    best_m = [start_m] * num_rows
    best_clip = [float("inf")] * num_rows
    active_pos = list(range(num_rows))

    m_len = start_m
    while active_pos:
        pad_len = m_len // 2
        lags = torch.arange(pad_len + 1, dtype=torch.float64, device=device)[None, :]  # [1, pad + 1]
        weights = torch.full((pad_len + 1,), 2.0, dtype=torch.float64, device=device)
        weights[0] = 1.0
        if m_len % 2 == 0:
            weights[-1] = 1.0
        # Bound per-launch rfft memory and clone retained rows so complex FFT buffers free immediately.
        chunk_rows = max(1, _GP_BATCH_MAX_BYTES // max(1, m_len * 32))
        next_active: list[int] = []
        for c_start in range(0, len(active_pos), chunk_rows):
            sub_pos = active_pos[c_start : c_start + chunk_rows]
            idx_t = torch.tensor(sub_pos, dtype=torch.int64, device=device)
            use_idx = len(sub_pos) != num_rows
            r_acc: torch.Tensor | None = None
            for t_i, k_name in enumerate(term_names):
                ls_sub = ls_t[t_i][idx_t] if use_idx else ls_t[t_i]
                per_sub = per_t[t_i][idx_t] if use_idx else per_t[t_i]
                rq_sub = rq_t[t_i][idx_t] if use_idx else rq_t[t_i]
                wt_sub = wt_t[t_i][idx_t] if use_idx else wt_t[t_i]
                r_term = _eval_kernel_from_dist_batched(
                    k_name, lags, lengthscale=ls_sub, period=per_sub, rq_alpha=rq_sub
                ) * wt_sub
                if r_acc is None:
                    r_acc = r_term
                elif combine_mode == "sum":
                    r_acc = r_acc + r_term
                else:
                    r_acc = r_acc * r_term
            assert r_acc is not None
            r_acc = r_acc.clone()
            r_acc[:, 0] = r_acc[:, 0] + (nug_t[idx_t] if use_idx else nug_t)

            first_row = torch.cat([r_acc, r_acc[:, 1:-1].flip(dims=(1,))], dim=1)  # [A, m_len]
            eigvals = torch.fft.rfft(first_row, dim=-1).real  # [A, pad + 1]

            neg_mass = ((-eigvals.clamp(max=0.0)) * weights[None, :]).sum(dim=-1)  # [A]
            tot_mass = (eigvals.abs() * weights[None, :]).sum(dim=-1)  # [A]
            safe_tot = torch.where(tot_mass == 0.0, torch.ones_like(tot_mass), tot_mass)
            clipped_vec = torch.where(
                tot_mass == 0.0, torch.zeros_like(neg_mass), neg_mass / safe_tot
            )
            clipped_list = clipped_vec.tolist()

            for local_i, orig_i in enumerate(sub_pos):
                c_frac = float(clipped_list[local_i])
                if c_frac < best_clip[orig_i]:
                    best_eigvals[orig_i] = eigvals[local_i].clone()
                    best_m[orig_i] = m_len
                    best_clip[orig_i] = c_frac
                if c_frac > clip_tol and m_len * 2 <= cap_m:
                    next_active.append(orig_i)
            del eigvals, first_row, r_acc
        if not next_active or m_len * 2 > cap_m:
            break
        active_pos = next_active
        m_len *= 2

    final_eigs = [e for e in best_eigvals if e is not None]
    assert len(final_eigs) == num_rows
    return final_eigs, best_m, best_clip


def _draw_from_circulant_eigvals_batched(
    eigvals: torch.Tensor,  # [G, num_freq] float64
    m_len: int,
    total_len: int,
    draws_per_row: int,
    *,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Sample ``[G, draws_per_row, total_len]`` float64 paths using batched orthonormal ``irfft``."""
    num_groups, num_freq = int(eigvals.shape[0]), int(eigvals.shape[1])
    eig_pos = eigvals.clamp(min=0.0)
    scale = torch.sqrt(eig_pos)  # [G, num_freq]
    bytes_per_group = max(1, draws_per_row * m_len * 32)
    chunk_g = max(1, _GP_BATCH_MAX_BYTES // bytes_per_group)
    out = torch.empty((num_groups, draws_per_row, total_len), dtype=torch.float64, device=device)
    for start in range(0, num_groups, chunk_g):
        end = min(num_groups, start + chunk_g)
        cur_g = end - start
        if cur_g * draws_per_row * m_len * 32 > _GP_BATCH_MAX_BYTES and cur_g == 1:
            # Split draws_per_row when a single trajectory exceeds the scratch budget.
            sub_d = max(1, _GP_BATCH_MAX_BYTES // max(1, m_len * 32))
            for d_start in range(0, draws_per_row, sub_d):
                d_end = min(draws_per_row, d_start + sub_d)
                cur_d = d_end - d_start
                out[start, d_start:d_end] = _draw_from_circulant_eigvals(
                    eigvals[start], m_len, total_len, cur_d, rng=rng, device=device
                )
            continue
        re = torch.randn((cur_g, draws_per_row, num_freq), generator=rng, device=device, dtype=torch.float64)
        im = torch.randn((cur_g, draws_per_row, num_freq), generator=rng, device=device, dtype=torch.float64)
        re_s = re * _INV_SQRT2
        im_s = im * _INV_SQRT2
        re_s[:, :, 0] = re[:, :, 0]
        im_s[:, :, 0] = 0.0
        if m_len % 2 == 0:
            re_s[:, :, -1] = re[:, :, -1]
            im_s[:, :, -1] = 0.0
        z_freq = torch.complex(re_s, im_s)
        full = torch.fft.irfft(
            z_freq * scale[start:end, None, :], n=m_len, norm="ortho", dim=-1
        )  # [cur_g, draws_per_row, m_len]
        # Copy into preallocated output so the full m_len buffer is freed immediately.
        out[start:end].copy_(full[:, :, :total_len])
        del full, z_freq, re_s, im_s, re, im
    return out  # [G, draws_per_row, total_len]


def _build_cosine_basis_batched(
    cos_terms_list: list[list[tuple[float, float]]],
    t_idx: torch.Tensor,  # [T]
    *,
    pad_modes: int,
) -> torch.Tensor:
    """Build padded real Fourier basis ``[G, pad_modes, T]`` in one vectorized GPU pass."""
    num_rows = len(cos_terms_list)
    total_len = int(t_idx.shape[0])
    device = t_idx.device
    has_dc = any(any(omega == 0.0 for _, omega in ct) for ct in cos_terms_list)
    max_osc = max(
        (sum(1 for _, omega in ct if omega != 0.0) for ct in cos_terms_list),
        default=0,
    )
    amp_dc_cpu = [0.0] * num_rows
    amp_osc_rows: list[list[float]] = []
    omega_osc_rows: list[list[float]] = []
    for row_i, ct in enumerate(cos_terms_list):
        a_row = [0.0] * max_osc
        w_row = [0.0] * max_osc
        osc_i = 0
        for alpha, omega in ct:
            amp = math.sqrt(alpha)
            if omega == 0.0:
                amp_dc_cpu[row_i] = amp
            else:
                a_row[osc_i] = amp
                w_row[osc_i] = omega
                osc_i += 1
        amp_osc_rows.append(a_row)
        omega_osc_rows.append(w_row)

    col = 1 if has_dc else 0
    out_modes = max(pad_modes, col + 2 * max_osc)
    basis = torch.zeros((num_rows, out_modes, total_len), dtype=torch.float64, device=device)
    if has_dc:
        amp_dc = torch.tensor(amp_dc_cpu, dtype=torch.float64, device=device)[:, None]  # [G, 1]
        basis[:, 0, :] = amp_dc.expand(num_rows, total_len)
    if max_osc > 0:
        amp_osc = torch.tensor(amp_osc_rows, dtype=torch.float64, device=device)[:, :, None]  # [G, O, 1]
        omega_osc = torch.tensor(omega_osc_rows, dtype=torch.float64, device=device)[:, :, None]  # [G, O, 1]
        phase = omega_osc * t_idx[None, None, :]  # [G, O, T]
        basis[:, col : col + max_osc, :] = amp_osc * torch.cos(phase)
        basis[:, col + max_osc : col + 2 * max_osc, :] = amp_osc * torch.sin(phase)
    return basis


def _cholesky_sample_batched(
    terms_list: list[list[tuple[str, float, float, float, float]]],
    combine_mode: str,
    t_idx: torch.Tensor,
    channels: int,
    *,
    noise_vars: list[float],
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, list[float]]:
    """Sample ``[G, C, T]`` via batched ``float64`` ``cholesky_ex`` across a homogeneous signature bucket."""
    num_rows = len(terms_list)
    t_idx = t_idx.to(device=device)
    seq_len = int(t_idx.shape[0])
    dist = (t_idx[:, None] - t_idx[None, :])[None, :, :]  # [1, T, T]
    t_norm = (t_idx - 0.5 * float(seq_len - 1)) / max(1.0, 0.5 * float(seq_len - 1))
    lin_base = (t_norm[:, None] * t_norm[None, :] + 0.25)[None, :, :]  # [1, T, T]
    eye = torch.eye(seq_len, dtype=torch.float64, device=device)[None, :, :]  # [1, T, T]

    term_names = [t[0] for t in terms_list[0]]
    mat_bytes = max(1, seq_len * seq_len * 8 * 3)
    chunk_g = max(1, _GP_BATCH_MAX_BYTES // mat_bytes)

    out_chunks: list[torch.Tensor] = []
    used_jitters: list[float] = []
    for start in range(0, num_rows, chunk_g):
        end = min(num_rows, start + chunk_g)
        cur_g = end - start
        cov_acc: torch.Tensor | None = None
        for t_i, k_name in enumerate(term_names):
            wt_t = torch.tensor(
                [terms_list[r][t_i][4] for r in range(start, end)],
                dtype=torch.float64,
                device=device,
            )[:, None, None]
            if k_name == "linear":
                k_mat = lin_base * wt_t
            else:
                ls_t = torch.tensor(
                    [terms_list[r][t_i][1] for r in range(start, end)],
                    dtype=torch.float64,
                    device=device,
                )[:, None, None]
                per_t = torch.tensor(
                    [terms_list[r][t_i][2] for r in range(start, end)],
                    dtype=torch.float64,
                    device=device,
                )[:, None, None]
                rq_t = torch.tensor(
                    [terms_list[r][t_i][3] for r in range(start, end)],
                    dtype=torch.float64,
                    device=device,
                )[:, None, None]
                k_mat = _eval_kernel_from_dist_batched(
                    k_name, dist, lengthscale=ls_t, period=per_t, rq_alpha=rq_t
                ) * wt_t
            if cov_acc is None:
                cov_acc = k_mat
            elif combine_mode == "sum":
                cov_acc = cov_acc + k_mat
            else:
                cov_acc = cov_acc * k_mat
        assert cov_acc is not None
        nv_t = torch.tensor(noise_vars[start:end], dtype=torch.float64, device=device)[:, None, None]
        cov_acc = cov_acc + nv_t * eye

        chol = torch.empty_like(cov_acc)
        resolved = torch.zeros((cur_g,), dtype=torch.bool, device=device)
        chunk_jit = [0.0] * cur_g
        for jitter in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
            unresolved_idx = torch.nonzero(~resolved, as_tuple=False).flatten()
            if unresolved_idx.numel() == 0:
                break
            cand = cov_acc[unresolved_idx] if jitter == 0.0 else cov_acc[unresolved_idx] + jitter * eye
            chol_cand, info = torch.linalg.cholesky_ex(cand)
            ok = info == 0
            if bool(ok.any().item()):
                ok_idx = unresolved_idx[ok]
                chol[ok_idx] = chol_cand[ok]
                resolved[ok_idx] = True
                for pos in ok_idx.tolist():
                    chunk_jit[pos] = jitter
        if not bool(resolved.all().item()):
            raise RuntimeError("Exact GP Cholesky factorization failed even with 1e-4 jitter.")
        z = torch.randn((cur_g, seq_len, channels), generator=rng, device=device, dtype=torch.float64)
        samples = torch.bmm(chol, z).transpose(1, 2).contiguous()  # [cur_g, C, T]
        out_chunks.append(samples)
        used_jitters.extend(chunk_jit)
    return torch.cat(out_chunks, dim=0), used_jitters


def _sample_basis_modulated_batched(
    entries: list[
        tuple[int, int, list[tuple[float, float]] | None, list[tuple[str, float, float, float, float]], float, int]
    ],
    noise_vars_by_row: list[float],
    build_basis_fn: Any,
    store_batch_fn: Any,
    total_len: int,
    channels: int,
    *,
    clip_tol: float,
    cholesky_fallback: bool,
    max_pad_factor: int,
    max_fft_len: int,
    rng: torch.Generator,
    device: torch.device,
) -> list[tuple[int, float, int]]:
    """Sample basis-modulated ``linear^m * prod(periodic) * prod(smooth)`` rows in bounded chunks."""
    fallback: list[tuple[int, float, int]] = []
    if not entries:
        return fallback

    # Group by (smooth_kernel_names, pad_modes) so rfft/irfft and basis matmuls are homogeneous.
    sig_groups: dict[tuple[tuple[str, ...], int], list[int]] = {}
    for pos, (_, _, _, stat_terms, _, pad_r) in enumerate(entries):
        k_names = tuple(t[0] for t in stat_terms)
        sig_groups.setdefault((k_names, pad_r), []).append(pos)

    for (k_names, pad_r), pos_list in sorted(sig_groups.items()):
        # Bound per-chunk basis + draw scratch memory to _GP_BATCH_MAX_BYTES.
        row_bytes = max(1, (pad_r + channels) * total_len * 16)
        chunk_rows = max(1, _GP_BATCH_MAX_BYTES // row_bytes)
        for c_start in range(0, len(pos_list), chunk_rows):
            sub_pos = pos_list[c_start : c_start + chunk_rows]
            basis_list: list[torch.Tensor] = []
            for p in sub_pos:
                _, deg, ct, _, pw, _ = entries[p]
                raw_b = build_basis_fn(deg, ct, pw)
                if int(raw_b.shape[0]) == pad_r:
                    basis_list.append(raw_b)
                else:
                    padded = torch.zeros((pad_r, total_len), dtype=torch.float64, device=device)
                    padded[: int(raw_b.shape[0]), :] = raw_b
                    basis_list.append(padded)
            basis_stack = torch.stack(basis_list, dim=0)  # [G, R, T]
            del basis_list
            q_diag = basis_stack.square().sum(dim=1)  # [G, T]
            q_max_list = q_diag.amax(dim=-1).tolist()
            deltas = [
                (0.5 * noise_vars_by_row[entries[p][0]] / float(q_max_list[i]))
                if (noise_vars_by_row[entries[p][0]] > 0.0 and float(q_max_list[i]) > 0.0)
                else 0.0
                for i, p in enumerate(sub_pos)
            ]

            # Deduplicate exact canonical stationary signatures + nuggets before rfft escalation.
            uniq_map: dict[tuple[Any, ...], int] = {}
            uniq_params: list[tuple[list[float], list[float], list[float], list[float]]] = [
                ([], [], [], []) for _ in k_names
            ]
            uniq_nuggets: list[float] = []
            inv_map: list[int] = []
            for i, p in enumerate(sub_pos):
                stat_terms = entries[p][3]
                sig_key = (tuple(_canonical_term_key(t) for t in stat_terms), deltas[i])
                u_idx = uniq_map.get(sig_key)
                if u_idx is None:
                    u_idx = len(uniq_nuggets)
                    uniq_map[sig_key] = u_idx
                    uniq_nuggets.append(deltas[i])
                    for t_i, (_, ls, per, rq, wt) in enumerate(stat_terms):
                        uniq_params[t_i][0].append(ls)
                        uniq_params[t_i][1].append(per)
                        uniq_params[t_i][2].append(rq)
                        uniq_params[t_i][3].append(wt)
                inv_map.append(u_idx)

            u_eigs, u_m, u_clip = _adaptive_circulant_eigvals_batched(
                k_names,
                uniq_params,
                "product",
                total_len,
                nuggets=uniq_nuggets,
                clip_tol=clip_tol,
                max_pad_factor=max_pad_factor,
                max_fft_len=max_fft_len,
                device=device,
            )

            by_m: dict[int, list[int]] = {}
            for i, p in enumerate(sub_pos):
                u_idx = inv_map[i]
                c_frac = u_clip[u_idx]
                m_val = u_m[u_idx]
                if c_frac > clip_tol and cholesky_fallback:
                    fallback.append((entries[p][0], c_frac, m_val))
                    continue
                by_m.setdefault(m_val, []).append(i)

            for m_len, local_indices in sorted(by_m.items()):
                eig_stack = torch.stack([u_eigs[inv_map[i]] for i in local_indices], dim=0)  # [M, freq]
                b_sub = basis_stack[local_indices]  # [M, R, T]
                q_sub = q_diag[local_indices]  # [M, T]
                sub_rows = [entries[sub_pos[i]][0] for i in local_indices]
                nv_sub = torch.tensor(
                    [noise_vars_by_row[r] for r in sub_rows], dtype=torch.float64, device=device
                )[:, None]
                dl_sub = torch.tensor(
                    [deltas[i] for i in local_indices], dtype=torch.float64, device=device
                )[:, None]
                num_m = len(local_indices)
                acc = torch.zeros((num_m, channels, total_len), dtype=torch.float64, device=device)
                chunk_modes = max(1, _GP_BATCH_MAX_BYTES // max(1, num_m * channels * m_len * 32))
                chunk_modes = min(pad_r, chunk_modes)
                for r_start in range(0, pad_r, chunk_modes):
                    r_end = min(pad_r, r_start + chunk_modes)
                    cur_r = r_end - r_start
                    raw_u = _draw_from_circulant_eigvals_batched(
                        eig_stack, m_len, total_len, cur_r * channels, rng=rng, device=device
                    )  # [M, cur_r * C, T]
                    u_chunk = raw_u.reshape(num_m, cur_r, channels, total_len)
                    acc = acc + (u_chunk * b_sub[:, r_start:r_end, None, :]).sum(dim=1)
                    del raw_u, u_chunk
                resid_var = (nv_sub - dl_sub * q_sub).clamp(min=0.0)  # [M, T]
                if any(noise_vars_by_row[r] > 0.0 for r in sub_rows):
                    eps = torch.randn(
                        (num_m, channels, total_len), generator=rng, device=device, dtype=torch.float64
                    )
                    acc = acc + eps * torch.sqrt(resid_var)[:, None, :]
                clips = [u_clip[inv_map[i]] for i in local_indices]
                store_batch_fn(
                    sub_rows,
                    acc,
                    applied_list=clips,
                    pre_fallback_list=clips,
                    used_cholesky=False,
                    jitter_list=[0.0] * num_m,
                    solver_modes=["structured_wood_chan"] * num_m,
                    fft_lens=[m_len] * num_m,
                )
                del acc, b_sub, q_sub, eig_stack
            del basis_stack, q_diag, u_eigs
    return fallback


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

    out_data = torch.empty(
        (num_trajectories, channels, total_len), dtype=torch.float32, device="cpu"
    )  # [N, C, T]
    clipped_masses = torch.zeros((num_trajectories,), dtype=torch.float64, device="cpu")  # [N]
    pre_fallback_masses = torch.zeros((num_trajectories,), dtype=torch.float64, device="cpu")  # [N]
    eq_ids = torch.zeros((num_trajectories,), dtype=torch.int64, device="cpu")  # [N]
    parent_ids = torch.arange(num_trajectories, dtype=torch.int64, device="cpu")  # [N]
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

    # Plan all trajectory specs on CPU first using the exact split-derived meta_seed stream.
    specs: list[tuple[list[tuple[str, float, float, float, float]], str, float, int]] = []
    ls_lo, ls_hi = math.log(lengthscale_range[0]), math.log(lengthscale_range[1])
    per_lo, per_hi = math.log(period_range[0]), math.log(period_range[1])
    fixed_zero_noise = noise_var_range[0] == 0.0 and noise_var_range[1] == 0.0
    nv_lo = 0.0 if fixed_zero_noise else math.log(noise_var_range[0])
    nv_hi = 0.0 if fixed_zero_noise else math.log(noise_var_range[1])

    for _ in range(num_trajectories):
        n_terms = int(
            torch.randint(1, max_terms + 1, (1,), generator=cpu_gen, device="cpu").item()
        )
        combine_mode = (
            "sum"
            if int(torch.randint(0, 2, (1,), generator=cpu_gen, device="cpu").item()) == 0
            else "product"
        )
        terms: list[tuple[str, float, float, float, float]] = []
        primary_fam_idx = 0
        for t_i in range(n_terms):
            k_idx = int(
                torch.randint(0, len(fam_tuple), (1,), generator=cpu_gen, device="cpu").item()
            )
            if t_i == 0:
                primary_fam_idx = k_idx
            k_name = fam_tuple[k_idx]
            ls = math.exp(
                ls_lo + (ls_hi - ls_lo) * float(torch.rand((), generator=cpu_gen, device="cpu").item())
            )
            if k_name == "periodic":
                ls = 0.5 + 1.5 * float(torch.rand((), generator=cpu_gen, device="cpu").item())
            period = math.exp(
                per_lo
                + (per_hi - per_lo) * float(torch.rand((), generator=cpu_gen, device="cpu").item())
            )
            rq_alpha = math.exp(
                math.log(0.5)
                + (math.log(4.0) - math.log(0.5))
                * float(torch.rand((), generator=cpu_gen, device="cpu").item())
            )
            weight = 1.0 / float(n_terms) if combine_mode == "sum" else 1.0
            terms.append((k_name, ls, period, rq_alpha, weight))
        noise_var = (
            0.0
            if fixed_zero_noise
            else math.exp(
                nv_lo
                + (nv_hi - nv_lo) * float(torch.rand((), generator=cpu_gen, device="cpu").item())
            )
        )
        specs.append((terms, combine_mode, noise_var, primary_fam_idx))

    # Stage float32 outputs on device when bounded so each shard/bank uses one consolidated D2H copy.
    total_fp32_bytes = num_trajectories * channels * total_len * 4
    stage_on_device = target_device.type != "cpu" and total_fp32_bytes <= 512 * 1024 * 1024
    gpu_out = (
        torch.empty((num_trajectories, channels, total_len), dtype=torch.float32, device=target_device)
        if stage_on_device
        else None
    )
    meta_rows: list[tuple[float, float, bool, float, str, int]] = [
        (0.0, 0.0, False, 0.0, "wood_chan", 0)
    ] * num_trajectories

    def _store_result(
        row_idx: int,
        sample_f64: torch.Tensor,  # [C, T]
        *,
        applied_clipped_mass: float,
        pre_fallback_neg_mass: float,
        used_cholesky: bool,
        used_jitter: float,
        solver_mode: str,
        fft_len: int,
    ) -> None:
        if gpu_out is not None:
            gpu_out[row_idx] = sample_f64.to(dtype=torch.float32)
        else:
            out_data[row_idx] = sample_f64.to(device="cpu", dtype=torch.float32)
        meta_rows[row_idx] = (
            applied_clipped_mass,
            pre_fallback_neg_mass,
            used_cholesky,
            used_jitter,
            solver_mode,
            fft_len,
        )

    def _store_batch(
        row_indices: list[int],
        samples_f64: torch.Tensor,  # [G, C, T]
        *,
        applied_list: list[float],
        pre_fallback_list: list[float],
        used_cholesky: bool,
        jitter_list: list[float],
        solver_modes: list[str],
        fft_lens: list[int],
    ) -> None:
        if gpu_out is not None:
            idx_t = torch.tensor(row_indices, dtype=torch.int64, device=target_device)
            gpu_out[idx_t] = samples_f64.to(dtype=torch.float32)
        else:
            out_data[torch.tensor(row_indices, dtype=torch.int64, device="cpu")] = samples_f64.to(
                device="cpu", dtype=torch.float32
            )
        for i, row_idx in enumerate(row_indices):
            meta_rows[row_idx] = (
                applied_list[i],
                pre_fallback_list[i],
                used_cholesky,
                jitter_list[i],
                solver_modes[i],
                fft_lens[i],
            )

    t_idx = torch.arange(total_len, dtype=torch.float64, device=target_device)
    t_norm = (t_idx - 0.5 * float(total_len - 1)) / max(1.0, 0.5 * float(total_len - 1))

    # Partition trajectories into homogeneous solver buckets (exact fallback for total_len == 1).
    serial_rows: list[int] = []
    sum_smooth_buckets: dict[tuple[str, ...], list[int]] = {}
    sum_no_smooth_rows: list[int] = []
    prod_smooth_buckets: dict[tuple[str, ...], list[int]] = {}
    prod_mod_entries: list[
        tuple[int, int, list[tuple[float, float]] | None, list[tuple[str, float, float, float, float]], float, int]
    ] = []
    prod_no_smooth_entries: list[tuple[int, int, list[tuple[float, float]] | None, float, int]] = []
    cholesky_rows: list[tuple[int, float, int]] = []

    sum_periodic_cache: dict[int, list[tuple[float, list[tuple[float, float]]]]] = {}

    for idx, (terms, combine_mode, noise_var, _) in enumerate(specs):
        if any(weight < 0.0 for *_, weight in terms):
            raise ValueError("GP kernel term weights must be non-negative.")
        if total_len == 1:
            serial_rows.append(idx)
            continue
        if combine_mode == "sum":
            smooth_terms = [t for t in terms if t[0] in _SMOOTH_STATIONARY_KERNELS]
            periodic_terms = [t for t in terms if t[0] == "periodic"]
            cos_list: list[tuple[float, list[tuple[float, float]]]] = []
            overflow = False
            for _, ls, period, _, weight in periodic_terms:
                ct = _periodic_product_cosine_terms(
                    [("periodic", ls, period, 1.0, 1.0)], max_modes=_MAX_PURE_FOURIER_MODES
                )
                if ct is None:
                    overflow = True
                    break
                cos_list.append((weight, ct))
            if overflow:
                if cholesky_fallback:
                    cholesky_rows.append((idx, 0.0, 0))
                else:
                    serial_rows.append(idx)
                continue
            if cos_list:
                sum_periodic_cache[idx] = cos_list
            if smooth_terms:
                s_names = tuple(t[0] for t in smooth_terms)
                sum_smooth_buckets.setdefault(s_names, []).append(idx)
            else:
                sum_no_smooth_rows.append(idx)
        else:
            prod_weight = math.prod(weight for *_, weight in terms)
            if prod_weight == 0.0:
                serial_rows.append(idx)
                continue
            linear_degree = sum(1 for name, *_ in terms if name == "linear")
            periodic_terms = [t for t in terms if t[0] == "periodic"]
            smooth_terms = [t for t in terms if t[0] in _SMOOTH_STATIONARY_KERNELS]
            if linear_degree == 0 and not periodic_terms:
                s_names = tuple(t[0] for t in smooth_terms)
                prod_smooth_buckets.setdefault(s_names, []).append(idx)
                continue
            mode_cap = _MAX_FOURIER_MODES if smooth_terms else _MAX_PURE_FOURIER_MODES
            cos_terms: list[tuple[float, float]] | None = None
            n_per = 1
            if periodic_terms:
                cos_terms = _periodic_product_cosine_terms(periodic_terms, max_modes=mode_cap)
                if cos_terms is not None:
                    n_per = sum(1 if omega == 0.0 else 2 for _, omega in cos_terms)
                    if (linear_degree + 1) * n_per > mode_cap:
                        cos_terms = None
                if cos_terms is None:
                    if cholesky_fallback:
                        cholesky_rows.append((idx, 0.0, 0))
                    else:
                        serial_rows.append(idx)
                    continue
            raw_modes = (linear_degree + 1) * n_per
            pad_r = _next_pow2(raw_modes)
            if smooth_terms:
                unit_smooth = [
                    (name, ls, period, rq_alpha, 1.0)
                    for name, ls, period, rq_alpha, _ in smooth_terms
                ]
                prod_mod_entries.append(
                    (idx, linear_degree, cos_terms, unit_smooth, prod_weight, pad_r)
                )
            else:
                prod_no_smooth_entries.append((idx, linear_degree, cos_terms, prod_weight, pad_r))

    # 1. Exact fallback for rare serial edge cases (total_len==1, zero weight, cholesky_fallback=False overflow).
    for idx in serial_rows:
        terms, combine_mode, noise_var, _ = specs[idx]
        res = _sample_gp_trajectory(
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
        _store_result(
            idx,
            res.samples,
            applied_clipped_mass=res.applied_clipped_mass,
            pre_fallback_neg_mass=res.pre_fallback_neg_mass,
            used_cholesky=res.used_cholesky,
            used_jitter=res.used_jitter,
            solver_mode=res.solver_mode,
            fft_len=res.fft_len,
        )

    # Helper for adding batched linear + periodic Fourier sum components on GPU.
    lin_basis_deg1: torch.Tensor | None = None

    def _add_sum_non_smooth(row_indices: list[int], acc: torch.Tensor) -> None:
        nonlocal lin_basis_deg1
        lin_pos = [
            (i, sum(w for name, *_, w in specs[r][0] if name == "linear"))
            for i, r in enumerate(row_indices)
            if any(name == "linear" for name, *_ in specs[r][0])
        ]
        lin_pos = [(i, lw) for i, lw in lin_pos if lw > 0.0]
        if lin_pos:
            if lin_basis_deg1 is None:
                lin_basis_deg1 = _build_linear_basis(t_norm, degree=1)  # [2, T]
            l_idx = torch.tensor([i for i, _ in lin_pos], dtype=torch.int64, device=target_device)
            l_sc = torch.tensor(
                [math.sqrt(lw) for _, lw in lin_pos], dtype=torch.float64, device=target_device
            )[:, None, None]
            z_lin = torch.randn(
                (len(lin_pos), channels, 2), generator=gen, device=target_device, dtype=torch.float64
            )
            acc[l_idx] = acc[l_idx] + l_sc * (z_lin @ lin_basis_deg1)

        # Group periodic terms by slot so each row appears at most once per write (deterministic).
        max_per_slots = max((len(sum_periodic_cache.get(r, ())) for r in row_indices), default=0)
        for slot in range(max_per_slots):
            slot_buckets: dict[int, list[tuple[int, float, list[tuple[float, float]]]]] = {}
            for i, r in enumerate(row_indices):
                plist = sum_periodic_cache.get(r)
                if plist and slot < len(plist):
                    wt, ct = plist[slot]
                    if wt > 0.0:
                        n_r = sum(1 if omega == 0.0 else 2 for _, omega in ct)
                        slot_buckets.setdefault(_next_pow2(n_r), []).append((i, wt, ct))
            for pad_r, items in sorted(slot_buckets.items()):
                chunk_p = max(1, _GP_BATCH_MAX_BYTES // max(1, (pad_r + channels) * total_len * 16))
                for p_start in range(0, len(items), chunk_p):
                    sub_items = items[p_start : p_start + chunk_p]
                    p_basis = _build_cosine_basis_batched(
                        [ct for _, _, ct in sub_items], t_idx, pad_modes=pad_r
                    )
                    actual_modes = int(p_basis.shape[1])
                    z_per = torch.randn(
                        (len(sub_items), channels, actual_modes),
                        generator=gen,
                        device=target_device,
                        dtype=torch.float64,
                    )
                    contrib = torch.bmm(z_per, p_basis)
                    w_sc = torch.tensor(
                        [math.sqrt(wt) for _, wt, _ in sub_items],
                        dtype=torch.float64,
                        device=target_device,
                    )[:, None, None]
                    dest_idx = torch.tensor(
                        [i for i, _, _ in sub_items], dtype=torch.int64, device=target_device
                    )
                    acc[dest_idx] = acc[dest_idx] + w_sc * contrib
                    del p_basis, z_per, contrib

    # 2. Pure smooth sum and smooth + linear/periodic sum buckets (batched rfft/irfft).
    for mode_kind, bucket_map in (("sum", sum_smooth_buckets), ("product", prod_smooth_buckets)):
        for s_names, row_list in sorted(bucket_map.items()):
            uniq_map: dict[tuple[Any, ...], int] = {}
            uniq_params: list[tuple[list[float], list[float], list[float], list[float]]] = [
                ([], [], [], []) for _ in s_names
            ]
            uniq_nuggets: list[float] = []
            inv_map: list[int] = []
            for r in row_list:
                terms, _, noise_var, _ = specs[r]
                smooth_terms = (
                    tuple(t for t in terms if t[0] in _SMOOTH_STATIONARY_KERNELS)
                    if mode_kind == "sum"
                    else tuple(terms)
                )
                sig_key = (tuple(_canonical_term_key(t) for t in smooth_terms), noise_var)
                u_idx = uniq_map.get(sig_key)
                if u_idx is None:
                    u_idx = len(uniq_nuggets)
                    uniq_map[sig_key] = u_idx
                    uniq_nuggets.append(noise_var)
                    for t_i, (_, ls, per, rq, wt) in enumerate(smooth_terms):
                        uniq_params[t_i][0].append(ls)
                        uniq_params[t_i][1].append(per)
                        uniq_params[t_i][2].append(rq)
                        uniq_params[t_i][3].append(wt)
                inv_map.append(u_idx)

            u_eigs, u_m, u_clip = _adaptive_circulant_eigvals_batched(
                s_names,
                uniq_params,
                mode_kind,
                total_len,
                nuggets=uniq_nuggets,
                clip_tol=clip_tol,
                max_pad_factor=max_pad_factor,
                max_fft_len=max_fft_len,
                device=target_device,
            )
            by_m: dict[int, list[int]] = {}
            for i, r in enumerate(row_list):
                u_idx = inv_map[i]
                c_frac = u_clip[u_idx]
                m_val = u_m[u_idx]
                if c_frac > clip_tol and cholesky_fallback:
                    cholesky_rows.append((r, c_frac, m_val))
                    continue
                by_m.setdefault(m_val, []).append(i)

            for m_len, local_indices in sorted(by_m.items()):
                chunk_g = max(1, _GP_BATCH_MAX_BYTES // max(1, channels * m_len * 32))
                for c_start in range(0, len(local_indices), chunk_g):
                    sub_local = local_indices[c_start : c_start + chunk_g]
                    sub_rows = [row_list[i] for i in sub_local]
                    eig_stack = torch.stack([u_eigs[inv_map[i]] for i in sub_local], dim=0)
                    draws = _draw_from_circulant_eigvals_batched(
                        eig_stack, m_len, total_len, channels, rng=gen, device=target_device
                    )
                    if mode_kind == "sum":
                        _add_sum_non_smooth(sub_rows, draws)
                    solver_modes = [
                        "wood_chan"
                        if (
                            mode_kind == "product"
                            or (
                                not any(n == "linear" for n, *_ in specs[r][0])
                                and r not in sum_periodic_cache
                            )
                        )
                        else "structured_wood_chan"
                        for r in sub_rows
                    ]
                    clips = [u_clip[inv_map[i]] for i in sub_local]
                    _store_batch(
                        sub_rows,
                        draws,
                        applied_list=clips,
                        pre_fallback_list=clips,
                        used_cholesky=False,
                        jitter_list=[0.0] * len(sub_rows),
                        solver_modes=solver_modes,
                        fft_lens=[m_len] * len(sub_rows),
                    )
                    del draws, eig_stack
            del u_eigs

    # 3. Sum mode without smooth terms (linear / periodic_fourier).
    if sum_no_smooth_rows:
        chunk_ns = max(1, _GP_BATCH_MAX_BYTES // max(1, channels * total_len * 16))
        for c_start in range(0, len(sum_no_smooth_rows), chunk_ns):
            sub_ns = sum_no_smooth_rows[c_start : c_start + chunk_ns]
            acc_ns = torch.zeros(
                (len(sub_ns), channels, total_len), dtype=torch.float64, device=target_device
            )
            _add_sum_non_smooth(sub_ns, acc_ns)
            nv_ns = torch.tensor(
                [specs[r][2] for r in sub_ns], dtype=torch.float64, device=target_device
            )[:, None, None]
            if any(specs[r][2] > 0.0 for r in sub_ns):
                eps_ns = torch.randn(
                    (len(sub_ns), channels, total_len),
                    generator=gen,
                    device=target_device,
                    dtype=torch.float64,
                )
                acc_ns = acc_ns + torch.sqrt(nv_ns) * eps_ns
            modes_ns = [
                "periodic_fourier"
                if (
                    r in sum_periodic_cache
                    and not any(name == "linear" for name, *_ in specs[r][0])
                )
                else "structured_rank"
                for r in sub_ns
            ]
            zeros_ns = [0.0] * len(sub_ns)
            _store_batch(
                sub_ns,
                acc_ns,
                applied_list=zeros_ns,
                pre_fallback_list=zeros_ns,
                used_cholesky=False,
                jitter_list=zeros_ns,
                solver_modes=modes_ns,
                fft_lens=[0] * len(sub_ns),
            )
            del acc_ns

    # Helper building combined linear^m * prod(periodic) basis tensor.
    lin_basis_cache: dict[int, torch.Tensor] = {}

    def _build_prod_basis(
        linear_degree: int,
        cos_terms: list[tuple[float, float]] | None,
        prod_weight: float,
    ) -> torch.Tensor:
        if linear_degree not in lin_basis_cache:
            lin_basis_cache[linear_degree] = _build_linear_basis(t_norm, degree=linear_degree)
        basis = lin_basis_cache[linear_degree] * math.sqrt(prod_weight)
        if cos_terms is not None:
            p_basis = _build_cosine_basis(cos_terms, t_idx)
            basis = (basis[:, None, :] * p_basis[None, :, :]).reshape(-1, total_len)
        return basis

    # 4. Product mode pure rank / periodic_fourier (no smooth terms), bounded chunks.
    if prod_no_smooth_entries:
        pns_buckets: dict[int, list[tuple[int, int, list[tuple[float, float]] | None, float]]] = {}
        for r, deg, ct, pw, pad_r in prod_no_smooth_entries:
            pns_buckets.setdefault(pad_r, []).append((r, deg, ct, pw))
        for pad_r, items in sorted(pns_buckets.items()):
            chunk_b = max(1, _GP_BATCH_MAX_BYTES // max(1, (pad_r + channels) * total_len * 16))
            for c_start in range(0, len(items), chunk_b):
                sub_items = items[c_start : c_start + chunk_b]
                b_stack = torch.zeros(
                    (len(sub_items), pad_r, total_len), dtype=torch.float64, device=target_device
                )
                for i, (_, deg, ct, pw) in enumerate(sub_items):
                    b = _build_prod_basis(deg, ct, pw)
                    b_stack[i, : int(b.shape[0]), :] = b
                z_b = torch.randn(
                    (len(sub_items), channels, pad_r),
                    generator=gen,
                    device=target_device,
                    dtype=torch.float64,
                )
                samples = torch.bmm(z_b, b_stack)
                sub_rows = [it[0] for it in sub_items]
                nv_b = torch.tensor(
                    [specs[r][2] for r in sub_rows], dtype=torch.float64, device=target_device
                )[:, None, None]
                if any(specs[r][2] > 0.0 for r in sub_rows):
                    eps_b = torch.randn(
                        (len(sub_items), channels, total_len),
                        generator=gen,
                        device=target_device,
                        dtype=torch.float64,
                    )
                    samples = samples + torch.sqrt(nv_b) * eps_b
                modes_b = [
                    "periodic_fourier" if (deg == 0 and ct is not None) else "structured_rank"
                    for _, deg, ct, _ in sub_items
                ]
                zeros_b = [0.0] * len(sub_items)
                _store_batch(
                    sub_rows,
                    samples,
                    applied_list=zeros_b,
                    pre_fallback_list=zeros_b,
                    used_cholesky=False,
                    jitter_list=zeros_b,
                    solver_modes=modes_b,
                    fft_lens=[0] * len(sub_items),
                )
                del b_stack, z_b, samples

    # 5. Product mode basis-modulated smooth terms (structured_wood_chan), streamed in bounded chunks.
    if prod_mod_entries:
        noise_vars_by_row = [spec[2] for spec in specs]
        pm_fb = _sample_basis_modulated_batched(
            prod_mod_entries,
            noise_vars_by_row,
            _build_prod_basis,
            _store_batch,
            total_len,
            channels,
            clip_tol=clip_tol,
            cholesky_fallback=cholesky_fallback,
            max_pad_factor=max_pad_factor,
            max_fft_len=max_fft_len,
            rng=gen,
            device=target_device,
        )
        cholesky_rows.extend(pm_fb)

    # 6. Batched float64 Cholesky fallback grouped by homogeneous expression signature.
    if cholesky_rows:
        chol_buckets: dict[tuple[str, tuple[str, ...]], list[tuple[int, float, int]]] = {}
        for r, pre_clip, attempted_m in sorted(cholesky_rows):
            terms, combine_mode, _, _ = specs[r]
            chol_buckets.setdefault((combine_mode, tuple(t[0] for t in terms)), []).append(
                (r, pre_clip, attempted_m)
            )
        for (combine_mode, _), items in sorted(chol_buckets.items()):
            sub_rows = [r for r, _, _ in items]
            pre_clips = [pc for _, pc, _ in items]
            fft_lens_fb = [am for _, _, am in items]
            samples_c, jitters_c = _cholesky_sample_batched(
                [specs[r][0] for r in sub_rows],
                combine_mode,
                t_idx,
                channels,
                noise_vars=[specs[r][2] for r in sub_rows],
                rng=gen,
                device=target_device,
            )
            _store_batch(
                sub_rows,
                samples_c,
                applied_list=[0.0] * len(sub_rows),
                pre_fallback_list=pre_clips,
                used_cholesky=True,
                jitter_list=jitters_c,
                solver_modes=["cholesky_fallback"] * len(sub_rows),
                fft_lens=fft_lens_fb,
            )
            del samples_c

    if gpu_out is not None:
        out_data.copy_(gpu_out)

    for idx, (terms, combine_mode, noise_var, primary_fam_idx) in enumerate(specs):
        applied_clipped, pre_clip, used_chol, used_jit, s_mode, f_len = meta_rows[idx]
        clipped_masses[idx] = applied_clipped
        pre_fallback_masses[idx] = pre_clip
        eq_ids[idx] = primary_fam_idx
        solver_counts[s_mode] += 1
        max_fft_len_used = max(max_fft_len_used, f_len)
        if used_chol:
            max_jitter = max(max_jitter, used_jit)
        if not used_chol and applied_clipped > 0.0:
            num_clipped += 1
        kernel_expressions.append(
            {
                "row_id": idx,
                "combine_mode": combine_mode,
                "noise_var": noise_var,
                "solver_mode": s_mode,
                "fft_len": f_len,
                "used_cholesky": used_chol,
                "applied_clipped_mass": applied_clipped,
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
        generator_version="0.4.0",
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
