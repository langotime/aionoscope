"""Built-in pure-PyTorch exact compositional GP offline shard bank builder.

Uses ``float64`` stationary Wood-Chan circulant embedding for speed, logging
exact ``clipped_spectral_mass`` per trajectory, and automatically falls back to
exact dense ``float64`` Cholesky factorization whenever negative circulant
spectral mass exceeds ``clip_tol`` or a non-stationary term (``linear``) is
present. Zero extra dependencies beyond PyTorch.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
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
_STATIONARY_KERNELS = frozenset({"rbf", "matern15", "matern25", "rq", "periodic"})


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
        L, info = torch.linalg.cholesky_ex(cand)
        if int(info.item()) == 0:
            chol = L
            used_jitter = jitter
            break
    if chol is None:
        raise RuntimeError("Exact GP Cholesky factorization failed even with 1e-4 jitter.")
    z = torch.randn((seq_len, channels), generator=rng, device=cov.device, dtype=torch.float64)
    samples = (chol @ z).transpose(0, 1).contiguous()  # [C, T]
    return samples, used_jitter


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
    """Sample stationary GP via float64 Wood-Chan embedding or exact Cholesky fallback.

    Returns:
        ``(samples [C, T], applied_clipped_mass, pre_fallback_neg_mass, used_cholesky, used_jitter)``.
    """
    is_stationary = all(name in _STATIONARY_KERNELS for name, *_ in terms)
    t_idx = torch.arange(total_len, dtype=torch.float64, device=device)
    if not is_stationary:
        cov = _eval_cov_matrix(terms, combine_mode, t_idx, noise_var=noise_var)
        samples, used_jitter = _cholesky_sample(cov, channels, rng=rng)
        return samples, 0.0, 0.0, True, used_jitter

    # Pad to power-of-2 circulant >= 2 * total_len for high PSD probability.
    pad_len = 1 << (total_len - 1).bit_length()
    if pad_len < 2:
        pad_len = 2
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
    r_acc[0] = r_acc[0] + noise_var

    first_row = torch.cat([r_acc, r_acc[1:-1].flip(dims=(0,))], dim=0)  # [2 * pad_len]
    m_len = int(first_row.shape[0])
    eigvals = torch.fft.rfft(first_row).real  # [pad_len + 1]

    # Exact symmetric circulant eigenvalue mass accounting (interior bins count twice).
    weights = torch.full_like(eigvals, 2.0)
    weights[0] = 1.0
    if m_len % 2 == 0:
        weights[-1] = 1.0
    neg_mass = float(((-eigvals.clamp(max=0.0)) * weights).sum().item())
    tot_mass = float((eigvals.abs() * weights).sum().clamp(min=1e-15).item())
    clipped_frac = neg_mass / tot_mass

    if clipped_frac > clip_tol and cholesky_fallback:
        cov = _eval_cov_matrix(terms, combine_mode, t_idx, noise_var=noise_var)
        samples, used_jitter = _cholesky_sample(cov, channels, rng=rng)
        return samples, 0.0, clipped_frac, True, used_jitter

    # Wood-Chan draw in float64: rfft(first_row) is unnormalized (sum eig = M * r(0)),
    # and irfft(..., norm="ortho") already contributes 1/sqrt(M), so scale = sqrt(eig_pos).
    eig_pos = eigvals.clamp(min=0.0)
    num_freq = int(eig_pos.shape[0])
    re = torch.randn((channels, num_freq), generator=rng, device=device, dtype=torch.float64)
    im = torch.randn((channels, num_freq), generator=rng, device=device, dtype=torch.float64)
    inv_sqrt2 = 0.7071067811865476
    re_s = re * inv_sqrt2
    im_s = im * inv_sqrt2
    re_s[:, 0] = re[:, 0]
    im_s[:, 0] = 0.0
    if m_len % 2 == 0:
        re_s[:, -1] = re[:, -1]
        im_s[:, -1] = 0.0
    z_freq = torch.complex(re_s, im_s)
    scale = torch.sqrt(eig_pos)[None, :]  # [1, pad_len + 1]
    full = torch.fft.irfft(z_freq * scale, n=m_len, norm="ortho")  # [C, m_len]
    return full[:, :total_len].contiguous(), clipped_frac, clipped_frac, False, 0.0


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
    master_seed: int = 42,
    shard_size: int = 256,
    device: str | torch.device = "cpu",
    commit_sha: str = "unknown",
    overwrite: bool = False,
) -> ShardManifest:
    """Build a verified exact compositional GP shard bank with spectral-clip logging.

    Every trajectory records its exact ``clipped_spectral_mass`` in
    ``meta/clipped_spectral_mass.bin`` so any clipped circulant embedding is
    explicitly flagged and never mislabeled exact.
    """
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
    if num_trajectories <= 0 or channels <= 0 or total_len <= 0:
        raise ValueError("num_trajectories, channels, and total_len must be positive.")
    if max_terms < 1:
        raise ValueError("max_terms must be >= 1.")
    fam_tuple = tuple(kernels)
    if not fam_tuple:
        raise ValueError("kernels must be non-empty.")
    unknown = [k for k in fam_tuple if k not in SUPPORTED_EXACT_GP_KERNELS]
    if unknown:
        raise ValueError(
            f"Unsupported GP kernels {unknown}; allowed={SUPPORTED_EXACT_GP_KERNELS}."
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
    num_cholesky = 0
    num_clipped = 0
    max_jitter = 0.0

    ls_lo, ls_hi = math.log(lengthscale_range[0]), math.log(lengthscale_range[1])
    per_lo, per_hi = math.log(period_range[0]), math.log(period_range[1])
    nv_lo, nv_hi = math.log(noise_var_range[0]), math.log(noise_var_range[1])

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
            period = math.exp(per_lo + (per_hi - per_lo) * float(torch.rand((), generator=cpu_gen).item()))
            rq_alpha = math.exp(math.log(0.5) + (math.log(4.0) - math.log(0.5)) * float(torch.rand((), generator=cpu_gen).item()))
            weight = 1.0 / float(n_terms) if combine_mode == "sum" else 1.0
            terms.append((k_name, ls, period, rq_alpha, weight))

        noise_var = math.exp(nv_lo + (nv_hi - nv_lo) * float(torch.rand((), generator=cpu_gen).item()))
        sample, clip_frac, pre_clip_frac, used_chol, used_jitter = _wood_chan_sample(
            terms,
            combine_mode,
            total_len,
            channels,
            noise_var=noise_var,
            clip_tol=clip_tol,
            cholesky_fallback=cholesky_fallback,
            rng=gen,
            device=target_device,
        )
        out_data[idx] = sample.to(device="cpu", dtype=torch.float32)
        clipped_masses[idx] = clip_frac
        pre_fallback_masses[idx] = pre_clip_frac
        eq_ids[idx] = primary_fam_idx
        if used_chol:
            num_cholesky += 1
            max_jitter = max(max_jitter, used_jitter)
        if not used_chol and clip_frac > 0.0:
            num_clipped += 1

    max_applied = float(clipped_masses.max().item())
    extra: dict[str, Any] = {
        "builder": "exact_gp",
        "split_seed": split_seed,
        "clip_tol": clip_tol,
        "cholesky_fallback": cholesky_fallback,
        "num_cholesky_fallback": num_cholesky,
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
        generator_version="0.2.0",
        commit_sha=commit_sha,
        master_seed=master_seed,
        split=split,
        min_history_len=min_history_len,
        equation_families=fam_tuple,
        equation_family_ids=eq_ids,
        parent_trajectory_ids=parent_ids,
        clipped_spectral_mass=clipped_masses,
        benchmark_tag=None,
        saw_text=False,
        has_oracle=False,
        shard_size=shard_size,
        extra=extra,
        overwrite=overwrite,
    )
