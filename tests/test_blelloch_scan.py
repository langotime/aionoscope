from __future__ import annotations

import pytest
import torch

from aiono.processes._scan import blelloch_affine_scan, parallel_markov_chain


def _sequential_affine_ref(
    a: torch.Tensor,
    b: torch.Tensor,
    y0: torch.Tensor | None = None,
) -> torch.Tensor:
    out_dtype = torch.result_type(a, b)
    if y0 is not None:
        out_dtype = torch.promote_types(out_dtype, y0.dtype)
    seq_len = int(a.shape[-1])
    if seq_len == 0:
        return torch.empty(a.shape, dtype=out_dtype, device=a.device)
    acc = (
        torch.zeros(a.shape[:-1], dtype=torch.float64, device=a.device)
        if y0 is None
        else y0.to(dtype=torch.float64)
    )
    a64 = a.to(dtype=torch.float64)
    b64 = b.to(dtype=torch.float64)
    steps: list[torch.Tensor] = []
    for idx in range(seq_len):
        acc = a64[..., idx] * acc + b64[..., idx]
        steps.append(acc)
    return torch.stack(steps, dim=-1).to(dtype=out_dtype)


@pytest.mark.parametrize("seq_len", [0, 1, 2, 3, 17, 64, 127, 256, 513])
@pytest.mark.parametrize("mode", ["positive", "negative", "zero_resets", "regime_switching"])
def test_blelloch_affine_scan_fp32_and_fp64_parity(seq_len: int, mode: str) -> None:
    rng = torch.Generator(device="cpu").manual_seed(123 + seq_len)
    shape = (4, 3, seq_len)
    b = torch.randn(shape, generator=rng, dtype=torch.float64)
    y0 = torch.randn((4, 3), generator=rng, dtype=torch.float64)

    if mode == "positive":
        a = 0.05 + 0.90 * torch.rand(shape, generator=rng, dtype=torch.float64)
    elif mode == "negative":
        a = -0.05 - 0.90 * torch.rand(shape, generator=rng, dtype=torch.float64)
    elif mode == "zero_resets":
        a = 0.85 * torch.ones(shape, dtype=torch.float64)
        resets = torch.rand(shape, generator=rng, dtype=torch.float64) < 0.15
        a = torch.where(resets, torch.zeros_like(a), a)
    else:
        raw = torch.rand(shape, generator=rng, dtype=torch.float64)
        a = -0.95 + 1.90 * raw

    ref64 = _sequential_affine_ref(a, b, y0)
    out64 = blelloch_affine_scan(a, b, y0, use_float64=True)
    assert out64.dtype == torch.float64
    assert torch.isfinite(out64).all()
    if seq_len > 0:
        max_err64 = float((out64 - ref64).abs().max().item())
        assert max_err64 < 1e-11, f"fp64 max error {max_err64} >= 1e-11 for mode={mode}, T={seq_len}"

    a32 = a.to(torch.float32)
    b32 = b.to(torch.float32)
    y0_32 = y0.to(torch.float32)
    ref32 = _sequential_affine_ref(a32, b32, y0_32)
    out32 = blelloch_affine_scan(a32, b32, y0_32)
    assert out32.dtype == torch.float32
    assert torch.isfinite(out32).all()
    if seq_len > 0:
        max_err32 = float((out32 - ref32).abs().max().item())
        assert max_err32 < 1e-5, f"fp32 max error {max_err32} >= 1e-5 for mode={mode}, T={seq_len}"


def test_blelloch_affine_scan_default_y0_and_leading_dims() -> None:
    rng = torch.Generator().manual_seed(7)
    for shape in ((19,), (5, 13), (2, 3, 4, 31)):
        a = -0.9 + 1.8 * torch.rand(shape, generator=rng, dtype=torch.float32)
        b = torch.randn(shape, generator=rng, dtype=torch.float32)
        out = blelloch_affine_scan(a, b)
        ref = _sequential_affine_ref(a, b, None)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_blelloch_affine_scan_fp64_override_on_fp32_inputs() -> None:
    rng = torch.Generator().manual_seed(99)
    a = 0.999 * torch.ones((2, 2, 2048), dtype=torch.float32)
    b = torch.randn((2, 2, 2048), generator=rng, dtype=torch.float32)
    out = blelloch_affine_scan(a, b, use_float64=True)
    ref = _sequential_affine_ref(a, b, None)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_blelloch_affine_scan_validation() -> None:
    a = torch.ones((2, 5))
    b = torch.ones((2, 6))
    with pytest.raises(ValueError, match="identical shapes"):
        blelloch_affine_scan(a, b)
    with pytest.raises(ValueError, match="y0 must have shape"):
        blelloch_affine_scan(a, a, y0=torch.ones((3,)))
    with pytest.raises(TypeError, match="floating-point"):
        blelloch_affine_scan(a.long(), a.long())


def test_parallel_markov_chain_distribution_and_determinism() -> None:
    # Asymmetric 2-state chain: P(0->1)=0.2, P(1->0)=0.1 => stationary P(1) = 2/3.
    trans = torch.tensor([[0.8, 0.2], [0.1, 0.9]], dtype=torch.float32).expand(256, 2, 2).contiguous()
    init = torch.zeros((256,), dtype=torch.int64)
    rng_a = torch.Generator().manual_seed(2026)
    rng_b = torch.Generator().manual_seed(2026)
    states_a = parallel_markov_chain(trans, init, 256, rng=rng_a)
    states_b = parallel_markov_chain(trans, init, 256, rng=rng_b)
    torch.testing.assert_close(states_a, states_b, rtol=0, atol=0)
    assert states_a.dtype == torch.int64
    assert states_a.shape == (256, 256)
    assert int(states_a.min().item()) >= 0
    assert int(states_a.max().item()) <= 1
    # Check post-burn-in empirical stationary frequency is close to 2/3.
    emp_p1 = float((states_a[:, 64:] == 1).float().mean().item())
    assert abs(emp_p1 - (2.0 / 3.0)) < 0.03

    # Also verify 3-state transition matrix.
    trans3 = torch.tensor(
        [
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.05, 0.05, 0.9],
        ],
        dtype=torch.float32,
    ).expand(12, 3, 3).contiguous()
    init3 = torch.zeros((12,), dtype=torch.int64)
    states3 = parallel_markov_chain(trans3, init3, 100, rng=torch.Generator().manual_seed(5))
    assert states3.shape == (12, 100)
    assert int(states3.min().item()) >= 0 and int(states3.max().item()) <= 2


def test_parallel_markov_chain_absorbing_and_deterministic_toggle() -> None:
    # Deterministic toggle: 0 -> 1 -> 0 -> 1 ...
    toggle = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32).expand(4, 2, 2).contiguous()
    init = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    states = parallel_markov_chain(toggle, init, 17, rng=torch.Generator().manual_seed(0))
    time_idx = torch.arange(17, dtype=torch.int64)[None, :]
    expected = (init[:, None] + 1 + time_idx) % 2
    torch.testing.assert_close(states, expected, rtol=0, atol=0)


@pytest.mark.parametrize("num_states", [255, 256, 257])
def test_parallel_markov_chain_large_state_space_no_uint8_overflow(num_states: int) -> None:
    eye = torch.eye(num_states, dtype=torch.float32)[None, :, :]
    init = torch.tensor([num_states - 1], dtype=torch.int64)
    states = parallel_markov_chain(eye, init, 4, rng=torch.Generator().manual_seed(0))
    assert torch.all(states == num_states - 1)


def test_parallel_markov_chain_empty_and_singleton() -> None:
    trans = torch.tensor([[[0.5, 0.5], [0.5, 0.5]]], dtype=torch.float32)
    init = torch.tensor([1], dtype=torch.int64)
    assert parallel_markov_chain(trans, init, 0, rng=torch.Generator().manual_seed(0)).shape == (1, 0)
    assert parallel_markov_chain(trans, init, 1, rng=torch.Generator().manual_seed(0)).shape == (1, 1)
