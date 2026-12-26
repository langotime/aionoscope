"""Shared internal helpers for Tier-1 GPU process nodes.

Lean: ``lean/Aiono/GP/Sampling.lean``.
"""

from __future__ import annotations

from typing import Any

import torch

from ..core.types import ChannelContract
from .graph import ProcessState


def next_7_smooth(min_len: int) -> int:
    """Return the smallest 7-smooth integer (prime factors in {2, 3, 5, 7}) >= min_len."""
    if isinstance(min_len, bool) or not isinstance(min_len, int):
        raise TypeError(f"min_len must be an int, got {type(min_len).__name__}.")
    if min_len <= 1:
        return 1
    candidate = min_len
    while True:
        reduced = candidate
        for prime in (2, 3, 5, 7):
            while reduced % prime == 0:
                reduced //= prime
        if reduced == 1:
            return candidate
        candidate += 1


def validate_tier1_dims(*, seq_len: int, history_len: int, channels: int) -> int:
    """Validate Tier-1 root dimensions and return ``total_len = history_len + seq_len``."""
    for name, value in (("seq_len", seq_len), ("channels", channels)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}.")
    if isinstance(history_len, bool) or not isinstance(history_len, int):
        raise TypeError(f"history_len must be an int, got {type(history_len).__name__}.")
    if history_len < 0:
        raise ValueError(f"history_len must be non-negative, got {history_len}.")
    return history_len + seq_len


def validate_range(pair: tuple[float, float], *, name: str, positive: bool = False) -> tuple[float, float]:
    """Validate a finite ``(low, high)`` float range with ``low <= high``."""
    import math

    if len(pair) != 2:
        raise ValueError(f"{name} must be a 2-tuple (low, high), got {pair!r}.")
    low, high = float(pair[0]), float(pair[1])
    if not math.isfinite(low) or not math.isfinite(high):
        raise ValueError(f"{name} bounds must be finite, got ({low}, {high}).")
    if positive and low <= 0.0:
        raise ValueError(f"{name} low must be > 0, got {low}.")
    if high < low:
        raise ValueError(f"{name} must satisfy high >= low, got ({low}, {high}).")
    return low, high


def validate_unique_names(
    names: tuple[str, ...],
    *,
    allowed: tuple[str, ...],
    context: str,
) -> None:
    """Validate non-empty, unique, allowlisted mode/kernel/distribution names."""
    if not names:
        raise ValueError(f"{context} requires at least one entry.")
    if len(set(names)) != len(names):
        raise ValueError(f"{context} contains duplicate entries: {list(names)}.")
    unknown = [entry for entry in names if entry not in allowed]
    if unknown:
        raise ValueError(f"Unsupported {context} entries {unknown}; allowed={allowed}.")


def sample_uniform_range(
    pair: tuple[float, float],
    shape: tuple[int, ...],
    *,
    rng: torch.Generator,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample uniformly from ``[low, high]`` without host syncs."""
    low, high = pair
    if low == high:
        return torch.full(shape, low, device=device, dtype=dtype)
    base = torch.rand(shape, generator=rng, device=device, dtype=dtype)  # [*shape]
    return low + (high - low) * base


def sample_log_uniform_range(
    pair: tuple[float, float],
    shape: tuple[int, ...],
    *,
    rng: torch.Generator,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample log-uniformly from ``[low, high]`` (``low > 0``) without host syncs."""
    import math

    low, high = pair
    if low == high:
        return torch.full(shape, low, device=device, dtype=dtype)
    log_low = math.log(low)
    log_high = math.log(high)
    base = torch.rand(shape, generator=rng, device=device, dtype=dtype)  # [*shape]
    return torch.exp(log_low + (log_high - log_low) * base)


def sample_normalized_probs(
    weights: tuple[float, ...] | list[float] | None,
    count: int,
    *,
    name: str,
) -> torch.Tensor:
    """Validate and normalize a non-negative mixture probability vector."""
    if count <= 0:
        raise ValueError(f"{name} requires at least one entry.")
    if weights is None:
        return torch.full((count,), 1.0 / count, dtype=torch.float32)
    if len(weights) != count:
        raise ValueError(f"{name} weights length {len(weights)} must match count {count}.")
    tensor = torch.tensor(list(weights), dtype=torch.float32)  # [K]
    if not torch.all(torch.isfinite(tensor)) or torch.any(tensor < 0.0):
        raise ValueError(f"{name} weights must be finite and non-negative.")
    total = float(tensor.sum().item())
    if total <= 0.0:
        raise ValueError(f"{name} weights must sum to a positive value.")
    return tensor / total


def emit_root_outputs(
    state: ProcessState,
    *,
    latent: torch.Tensor,
    out_key: str,
    contract_out_key: str | None,
    is_binary: torch.Tensor | None = None,
) -> None:
    """Write ``[B, C, H + L]`` latent signal and optional default ChannelContract."""
    if not out_key:
        raise ValueError("out_key must be non-empty.")
    batch_size, channels, total_len = latent.shape
    state.data[out_key] = latent
    from .graph import invalidate_fq_if_owner

    invalidate_fq_if_owner(state.meta, out_key, data=state.data, contract_out_key=contract_out_key)
    if contract_out_key is not None:
        if not contract_out_key:
            raise ValueError("contract_out_key must be non-empty when provided.")
        contract = ChannelContract.default_univariate(
            batch_size=batch_size,
            channels=channels,
            seq_len=total_len,
            device=latent.device,
        )
        if is_binary is not None:
            contract = contract.replace(is_binary=is_binary)
        state.data[contract_out_key] = contract
        from .graph import retire_fq_kf_authority

        retire_fq_kf_authority(state.meta, contract_out_key)


def record_tier1_meta(
    state: ProcessState,
    *,
    node_key: str,
    payload: dict[str, Any],
) -> None:
    """Attach compact diagnostic/reproducibility metadata without touching ``samples``."""
    bucket = state.meta.setdefault("tier1_params", {})
    if isinstance(bucket, dict):
        bucket[node_key] = payload


def sample_hermitian_unit_noise(
    leading_shape: tuple[int, ...],
    fft_len: int,
    *,
    rng: torch.Generator,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Draw complex Gaussian bins ``Z`` with unit Parseval contribution per bin.

    DC (bin 0) and Nyquist (bin ``fft_len // 2`` when even) are real ``N(0, 1)``;
    interior bins have ``re, im ~ N(0, 1 / sqrt(2))`` so ``E[|Z_k|^2] = 1``.
    """
    num_freqs = fft_len // 2 + 1
    real = torch.randn(
        (*leading_shape, num_freqs),
        generator=rng,
        device=device,
        dtype=dtype,
    )  # [..., F]
    imag = torch.randn(
        (*leading_shape, num_freqs),
        generator=rng,
        device=device,
        dtype=dtype,
    )  # [..., F]
    inv_sqrt2 = 0.7071067811865476
    real_scaled = real * inv_sqrt2  # [..., F]
    imag_scaled = imag * inv_sqrt2  # [..., F]
    real_scaled[..., 0] = real[..., 0]
    imag_scaled[..., 0] = 0.0
    if fft_len % 2 == 0:
        real_scaled[..., -1] = real[..., -1]
        imag_scaled[..., -1] = 0.0
    return torch.complex(real_scaled, imag_scaled)  # [..., F]


def parseval_unit_variance_irfft(
    psd: torch.Tensor,
    fft_len: int,
    *,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Sample a real stationary process with analytical unit variance via ``irfft``.

    For spectral energy ``D > 0``, idealized variance is ``D / max(D, 1e-12)``
    (unit variance on ``D >= 1e-12``, ``0`` when ``D = 0``; computed in ``float32``).
    """
    leading_shape = psd.shape[:-1]
    safe_psd = psd.to(dtype=torch.float32).clamp(min=0.0)  # [..., F]
    if fft_len % 2 == 0:
        denom = (
            safe_psd[..., 0]
            + 2.0 * safe_psd[..., 1:-1].sum(dim=-1)
            + safe_psd[..., -1]
        )  # [...]
    else:
        denom = safe_psd[..., 0] + 2.0 * safe_psd[..., 1:].sum(dim=-1)  # [...]
    amp = torch.sqrt(float(fft_len) * safe_psd / denom.clamp(min=1e-12)[..., None])  # [..., F]
    noise = sample_hermitian_unit_noise(
        leading_shape,
        fft_len,
        rng=rng,
        device=device,
        dtype=torch.float32,
    )  # [..., F]
    return torch.fft.irfft(noise * amp, n=fft_len, norm="ortho")  # [..., fft_len]
