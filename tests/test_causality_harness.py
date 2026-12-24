from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest
import torch

from aiono import (
    ChannelContract,
    ECGLeadsView,
    MissingnessView,
    NormalizeView,
    Observation,
)


def _assert_equal_nan_bit_exact(first: torch.Tensor, second: torch.Tensor, *, origin: int) -> None:
    nan_first = torch.isnan(first)
    nan_second = torch.isnan(second)
    if not torch.equal(nan_first, nan_second):
        raise AssertionError(
            f"Causality violation: NaN mask mismatch in out[..., :{origin}]."
        )
    if not torch.equal(first[~nan_first], second[~nan_second]):
        max_diff = float((first[~nan_first] - second[~nan_second]).abs().max().item())
        raise AssertionError(
            f"Causality violation: perturbing x[..., {origin}:] changed out[..., :{origin}] "
            f"by max_abs_diff={max_diff:.6g}."
        )


def assert_causal_operator(
    op: Callable[[torch.Tensor, torch.Generator], torch.Tensor],
    signal: torch.Tensor,
    origins: int | Sequence[int],
    *,
    seed: int = 123,
    perturbation_scale: float = 100.0,
) -> None:
    """Assert non-constant future perturbations leave ``out[..., :origin]`` bit-identical."""
    if signal.ndim < 1:
        raise ValueError(f"signal must have at least 1 dimension, got {tuple(signal.shape)}.")
    seq_len = signal.shape[-1]
    origin_list = [origins] if isinstance(origins, int) else list(origins)
    if not origin_list:
        raise ValueError("origins must be non-empty.")

    for origin in origin_list:
        if not (0 < origin < seq_len):
            raise ValueError(f"origin must satisfy 0 < origin < {seq_len}, got {origin}.")
        pert_rng = torch.Generator(device=signal.device).manual_seed(seed + origin * 997)
        noise = torch.randn(
            (*signal.shape[:-1], seq_len - origin),
            generator=pert_rng,
            device=signal.device,
            dtype=signal.dtype,
        )
        perturbed = signal.clone()
        perturbed[..., origin:] = perturbed[..., origin:] + perturbation_scale * noise

        base_out = op(signal, torch.Generator(device=signal.device).manual_seed(seed))
        pert_out = op(perturbed, torch.Generator(device=signal.device).manual_seed(seed))
        _assert_equal_nan_bit_exact(base_out[..., :origin], pert_out[..., :origin], origin=origin)


def assert_no_periodic_boundary_leak(
    samples: torch.Tensor,
    max_expected_corr: float,
) -> None:
    """Check per-channel start-to-end Pearson correlation for FFT wrap-around leakage."""
    if samples.ndim != 3:
        raise ValueError(f"samples must have shape [B, C, L], got {tuple(samples.shape)}.")
    if samples.shape[2] < 2:
        raise ValueError(f"samples seq_len must be >= 2, got {samples.shape[2]}.")
    if max_expected_corr < 0.0:
        raise ValueError(f"max_expected_corr must be non-negative, got {max_expected_corr}.")

    start = samples[:, :, 0].to(torch.float64)  # [B, C]
    end = samples[:, :, -1].to(torch.float64)  # [B, C]
    if not torch.isfinite(start).all() or not torch.isfinite(end).all():
        raise AssertionError("Periodic boundary check failed: non-finite values at boundaries.")

    start_centered = start - start.mean(dim=0, keepdim=True)  # [B, C]
    end_centered = end - end.mean(dim=0, keepdim=True)  # [B, C]
    denom = torch.sqrt(
        start_centered.pow(2).sum(dim=0) * end_centered.pow(2).sum(dim=0)
    )  # [C]
    if torch.any(denom == 0.0):
        raise ValueError("Cannot compute boundary correlation for zero-variance channels.")

    corrs = ((start_centered * end_centered).sum(dim=0) / denom).abs()  # [C]
    max_corr = float(corrs.max().item())
    if not torch.isfinite(corrs).all() or max_corr > max_expected_corr:
        raise AssertionError(
            f"Periodic boundary leak detected: max_c |corr(x[0], x[-1])|={max_corr:.4f} "
            f"> max_expected_corr={max_expected_corr:.4f}."
        )


def test_causality_harness_catches_shift_invariant_and_local_leaks() -> None:
    device = torch.device("cpu")
    signal = torch.randn((4, 2, 48), device=device, generator=torch.Generator().manual_seed(0))

    # Future difference is invariant to constant shifts but caught by random perturbations
    def future_diff(tensor: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        out = tensor.clone()
        out[..., :-1] = tensor[..., 1:] - tensor[..., :-1]
        return out

    with pytest.raises(AssertionError, match="Causality violation"):
        assert_causal_operator(future_diff, signal, origins=[16, 24], seed=3)

    # Localized lookahead for t < 16 reading t + 8 slips past origin=32 but fails origin sweep
    def local_lookahead(tensor: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        out = tensor.clone()
        out[..., :16] = tensor[..., 8:24]
        return out

    with pytest.raises(AssertionError, match="Causality violation"):
        assert_causal_operator(local_lookahead, signal, origins=[16, 24, 32], seed=3)


def test_causality_harness_on_views() -> None:
    device = torch.device("cpu")
    signal = torch.randn((4, 3, 64), device=device, generator=torch.Generator().manual_seed(0))
    A0 = torch.eye(3, device=device)

    causal_ecg = ECGLeadsView(A0=A0, jitter_std=0.0, max_delay=5, causal_only=True)
    bidirectional_ecg = ECGLeadsView(A0=A0, jitter_std=0.0, max_delay=5, causal_only=False)

    def run_ecg(view: ECGLeadsView) -> Callable[[torch.Tensor, torch.Generator], torch.Tensor]:
        def _apply(tensor: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
            obs = Observation(x=tensor, y={}, meta={"process": {"process": "Dummy"}})
            return view(obs, rng=rng).x

        return _apply

    assert_causal_operator(run_ecg(causal_ecg), signal, origins=[16, 32, 48], seed=7)
    with pytest.raises(AssertionError, match="Causality violation"):
        assert_causal_operator(run_ecg(bidirectional_ecg), signal, origins=32, seed=7)

    miss_view = MissingnessView(dropout_prob=0.2, gap_prob=0.3, gap_length=4, hold_prob=0.5)
    assert_causal_operator(
        lambda t, rng: miss_view(Observation(x=t, y={}, meta={"process": {"process": "D"}}), rng=rng).x,
        signal,
        origins=[16, 32, 48],
        seed=42,
    )

    # NormalizeView with contract origin=32 is causal on [0, 32)
    contract = ChannelContract.default_univariate(4, 3, 64, device).replace(
        origin=torch.full((4,), 32, dtype=torch.int64)
    )
    assert_causal_operator(
        lambda t, rng: NormalizeView()(
            Observation(x=t, y={}, meta={"process": {"process": "D"}}, contract=contract)
        ).x,
        signal,
        origins=32,
        seed=5,
    )


def test_periodic_boundary_leak_check_per_channel_and_nan_safe() -> None:
    rng = torch.Generator(device=torch.device("cpu")).manual_seed(123)
    iid = torch.randn((512, 2, 32), generator=rng)
    # Different per-channel offsets must NOT trigger false alarm
    iid[:, 0, :] += 10.0
    iid[:, 1, :] -= 10.0
    assert_no_periodic_boundary_leak(iid, max_expected_corr=0.15)

    # Opposite-sign wrap-around across channels must NOT cancel
    opposite = torch.randn((512, 2, 32), generator=torch.Generator().manual_seed(9))
    opposite[:, 0, -1] = opposite[:, 0, 0]
    opposite[:, 1, -1] = -opposite[:, 1, 0]
    with pytest.raises(AssertionError, match="Periodic boundary leak detected"):
        assert_no_periodic_boundary_leak(opposite, max_expected_corr=0.15)

    with_nan = iid.clone()
    with_nan[0, 0, -1] = float("nan")
    with pytest.raises(AssertionError, match="non-finite"):
        assert_no_periodic_boundary_leak(with_nan, max_expected_corr=0.15)
