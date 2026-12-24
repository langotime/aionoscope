from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from aiono import ECGLeadsView, MissingnessView, Observation


def assert_causal_operator(
    op: Callable[[torch.Tensor, torch.Generator], torch.Tensor],
    signal: torch.Tensor,
    origin: int,
    *,
    seed: int = 123,
    perturbation_scale: float = 100.0,
) -> None:
    """Assert perturbing ``signal[..., origin:]`` leaves ``out[..., :origin]`` bit-identical."""
    if signal.ndim < 1:
        raise ValueError(f"signal must have at least 1 dimension, got {tuple(signal.shape)}.")
    seq_len = signal.shape[-1]
    if not (0 < origin < seq_len):
        raise ValueError(f"origin must satisfy 0 < origin < {seq_len}, got {origin}.")

    perturbed = signal.clone()
    perturbed[..., origin:] = perturbed[..., origin:] + perturbation_scale

    base_out = op(signal, torch.Generator(device=signal.device).manual_seed(seed))
    pert_out = op(perturbed, torch.Generator(device=signal.device).manual_seed(seed))

    if not torch.equal(base_out[..., :origin], pert_out[..., :origin]):
        max_diff = float((base_out[..., :origin] - pert_out[..., :origin]).abs().max().item())
        raise AssertionError(
            f"Causality violation: perturbing x[..., {origin}:] changed out[..., :{origin}] "
            f"by max_abs_diff={max_diff:.6g}."
        )


def assert_no_periodic_boundary_leak(
    samples: torch.Tensor,
    max_expected_corr: float,
) -> None:
    """Check start-to-end Pearson correlation across samples [B, C, L] for FFT wrap-around."""
    if samples.ndim != 3:
        raise ValueError(
            f"samples must have shape [B, C, L], got {tuple(samples.shape)}."
        )
    if samples.shape[2] < 2:
        raise ValueError(f"samples seq_len must be >= 2, got {samples.shape[2]}.")
    if max_expected_corr < 0.0:
        raise ValueError(
            f"max_expected_corr must be non-negative, got {max_expected_corr}."
        )

    start = samples[:, :, 0].reshape(-1).to(torch.float64)  # [B*C]
    end = samples[:, :, -1].reshape(-1).to(torch.float64)  # [B*C]
    start_centered = start - start.mean()
    end_centered = end - end.mean()
    denom = torch.sqrt(start_centered.pow(2).sum() * end_centered.pow(2).sum())
    if float(denom.item()) == 0.0:
        raise ValueError("Cannot compute boundary correlation for zero-variance samples.")
    corr = float((start_centered * end_centered).sum().abs().item() / denom.item())
    if corr > max_expected_corr:
        raise AssertionError(
            f"Periodic boundary leak detected: |corr(x[0], x[-1])|={corr:.4f} "
            f"> max_expected_corr={max_expected_corr:.4f}."
        )


def test_causality_harness_on_ecg_leads_causal_vs_bidirectional() -> None:
    device = torch.device("cpu")
    signal = torch.randn((4, 3, 64), device=device, generator=torch.Generator().manual_seed(0))
    A0 = torch.eye(3, device=device)

    causal_view = ECGLeadsView(A0=A0, jitter_std=0.0, max_delay=5, causal_only=True)
    bidirectional_view = ECGLeadsView(A0=A0, jitter_std=0.0, max_delay=5, causal_only=False)

    def run_view(view: ECGLeadsView) -> Callable[[torch.Tensor, torch.Generator], torch.Tensor]:
        def _apply(tensor: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
            obs = Observation(x=tensor, y={}, meta={"process": {"process": "Dummy"}})
            return view(obs, rng=rng).x

        return _apply

    assert_causal_operator(run_view(causal_view), signal, origin=32, seed=7)

    with pytest.raises(AssertionError, match="Causality violation"):
        assert_causal_operator(run_view(bidirectional_view), signal, origin=32, seed=7)


def test_causality_harness_on_missingness_one_step_hold() -> None:
    device = torch.device("cpu")
    signal = torch.randn((4, 2, 48), device=device, generator=torch.Generator().manual_seed(1))
    view = MissingnessView(dropout_prob=0.2, gap_prob=0.3, gap_length=4, hold_prob=0.5)

    def _apply(tensor: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        obs = Observation(x=tensor, y={}, meta={"process": {"process": "Dummy"}})
        return view(obs, rng=rng).x

    assert_causal_operator(_apply, signal, origin=24, seed=42)


def test_periodic_boundary_leak_check_detects_wrap_around() -> None:
    rng = torch.Generator(device=torch.device("cpu")).manual_seed(123)
    iid = torch.randn((512, 2, 32), generator=rng)  # [B, C, L]
    assert_no_periodic_boundary_leak(iid, max_expected_corr=0.15)

    wrapped = iid.clone()
    wrapped[:, :, -1] = wrapped[:, :, 0]
    with pytest.raises(AssertionError, match="Periodic boundary leak detected"):
        assert_no_periodic_boundary_leak(wrapped, max_expected_corr=0.15)
