from __future__ import annotations

import pytest
import torch

import aiono
import aiono.processes
from aiono.processes._scan import blelloch_clamped_affine_scan
from aiono.processes.long_range import _causal_envelope_scan_f64


def _sequential_clamped_affine_ref(
    a: torch.Tensor,
    b: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    y0: torch.Tensor | None = None,
) -> torch.Tensor:
    out_dtype = torch.result_type(a, b)
    out_dtype = torch.promote_types(out_dtype, lo.dtype)
    out_dtype = torch.promote_types(out_dtype, hi.dtype)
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
    lo64 = lo.to(dtype=torch.float64)
    hi64 = hi.to(dtype=torch.float64)
    steps: list[torch.Tensor] = []
    for idx in range(seq_len):
        acc = torch.clamp(a64[..., idx] * acc + b64[..., idx], min=lo64[..., idx], max=hi64[..., idx])
        steps.append(acc)
    return torch.stack(steps, dim=-1).to(dtype=out_dtype)


def test_blelloch_clamped_affine_scan_exports() -> None:
    assert aiono.blelloch_clamped_affine_scan is blelloch_clamped_affine_scan
    assert aiono.processes.blelloch_clamped_affine_scan is blelloch_clamped_affine_scan
    assert "blelloch_clamped_affine_scan" in aiono.__all__
    assert "blelloch_clamped_affine_scan" in aiono.processes.__all__


@pytest.mark.parametrize("seq_len", [0, 1, 2, 3, 7, 16, 129])
@pytest.mark.parametrize("mode", ["positive", "negative", "zero_resets", "sign_switching"])
@pytest.mark.parametrize("bounds_mode", ["tight", "degenerate_eq", "wide"])
def test_blelloch_clamped_affine_scan_parity(
    seq_len: int, mode: str, bounds_mode: str
) -> None:
    rng = torch.Generator(device="cpu").manual_seed(300 + seq_len)
    shape = (4, 3, seq_len)
    b = torch.randn(shape, generator=rng, dtype=torch.float64)
    y0 = torch.randn((4, 3), generator=rng, dtype=torch.float64) * 3.0

    if mode == "positive":
        a = 0.05 + 0.90 * torch.rand(shape, generator=rng, dtype=torch.float64)
    elif mode == "negative":
        a = -0.05 - 0.90 * torch.rand(shape, generator=rng, dtype=torch.float64)
    elif mode == "zero_resets":
        a = 0.85 * torch.ones(shape, dtype=torch.float64)
        resets = torch.rand(shape, generator=rng, dtype=torch.float64) < 0.2
        a = torch.where(resets, torch.zeros_like(a), a)
    else:
        a = -0.98 + 1.96 * torch.rand(shape, generator=rng, dtype=torch.float64)

    center = torch.randn(shape, generator=rng, dtype=torch.float64) * 0.5
    if bounds_mode == "tight":
        span = 0.1 + 0.8 * torch.rand(shape, generator=rng, dtype=torch.float64)
    elif bounds_mode == "degenerate_eq":
        span = torch.zeros(shape, dtype=torch.float64)
    else:
        span = torch.full(shape, 1e3, dtype=torch.float64)
    lo = center - span
    hi = center + span

    ref64 = _sequential_clamped_affine_ref(a, b, lo, hi, y0)
    out64 = blelloch_clamped_affine_scan(a, b, lo, hi, y0)
    assert out64.dtype == torch.float64
    assert torch.isfinite(out64).all()
    if seq_len == 0:
        assert out64.shape == shape
    else:
        assert torch.allclose(out64, ref64, atol=1e-11, rtol=1e-11)
        assert bool((out64 >= lo - 1e-12).all().item())
        assert bool((out64 <= hi + 1e-12).all().item())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_blelloch_clamped_affine_scan_dtypes_and_autocast(dtype: torch.dtype) -> None:
    rng = torch.Generator(device="cpu").manual_seed(404)
    shape = (3, 2, 65)
    a = (-0.95 + 1.90 * torch.rand(shape, generator=rng, dtype=torch.float64)).to(dtype)
    b = torch.randn(shape, generator=rng, dtype=torch.float64).to(dtype)
    lo = (-0.75 - torch.rand(shape, generator=rng, dtype=torch.float64) * 0.5).to(dtype)
    hi = (0.75 + torch.rand(shape, generator=rng, dtype=torch.float64) * 0.5).to(dtype)
    y0 = (torch.randn((3, 2), generator=rng, dtype=torch.float64) * 4.0).to(dtype)

    ref = _sequential_clamped_affine_ref(a, b, lo, hi, y0)
    out = blelloch_clamped_affine_scan(a, b, lo, hi, y0)
    assert out.dtype == dtype
    atol, rtol = (2e-2, 2e-2) if dtype in (torch.float16, torch.bfloat16) else (1e-5 if dtype == torch.float32 else 1e-11, 1e-5 if dtype == torch.float32 else 1e-11)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)

    if dtype != torch.float16:
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_amp = blelloch_clamped_affine_scan(a, b, lo, hi, y0)
        assert out_amp.dtype == dtype
        torch.testing.assert_close(out_amp, out, rtol=0.0, atol=0.0)


def test_blelloch_clamped_affine_scan_default_y0_leading_dims_and_causality() -> None:
    rng = torch.Generator(device="cpu").manual_seed(505)
    for shape in ((17,), (4, 15), (2, 3, 2, 33)):
        a = -0.95 + 1.90 * torch.rand(shape, generator=rng, dtype=torch.float64)
        b = torch.randn(shape, generator=rng, dtype=torch.float64)
        lo = -torch.rand(shape, generator=rng, dtype=torch.float64) - 0.1
        hi = torch.rand(shape, generator=rng, dtype=torch.float64) + 0.1
        out = blelloch_clamped_affine_scan(a, b, lo, hi)
        ref = _sequential_clamped_affine_ref(a, b, lo, hi, None)
        assert torch.allclose(out, ref, atol=1e-12, rtol=1e-12)

    # Bit-exact causality: perturbing indices >= 16 cannot affect indices < 16.
    a = -0.95 + 1.90 * torch.rand((2, 3, 64), generator=rng, dtype=torch.float64)
    b = torch.randn((2, 3, 64), generator=rng, dtype=torch.float64)
    lo = torch.full((2, 3, 64), -0.8, dtype=torch.float64)
    hi = torch.full((2, 3, 64), 0.9, dtype=torch.float64)
    base = blelloch_clamped_affine_scan(a, b, lo, hi)
    a_pert, b_pert, lo_pert, hi_pert = a.clone(), b.clone(), lo.clone(), hi.clone()
    a_pert[..., 16:] = -a_pert[..., 16:]
    b_pert[..., 16:] += 10.0
    lo_pert[..., 16:] = -5.0
    hi_pert[..., 16:] = 5.0
    pert = blelloch_clamped_affine_scan(a_pert, b_pert, lo_pert, hi_pert)
    assert torch.equal(base[..., :16], pert[..., :16])

    # Leading zero batch dim works cleanly.
    empty_b = torch.empty((0, 8), dtype=torch.float32)
    assert blelloch_clamped_affine_scan(empty_b, empty_b, empty_b, empty_b).shape == (0, 8)

    # Mixed floating dtype promotion (including y0 promotion).
    out_mix = blelloch_clamped_affine_scan(
        a.to(torch.bfloat16), b.to(torch.float32), lo.to(torch.float32), hi.to(torch.float32)
    )
    assert out_mix.dtype == torch.float32
    out_mix_y0 = blelloch_clamped_affine_scan(
        a.to(torch.float32),
        b.to(torch.float32),
        lo.to(torch.float32),
        hi.to(torch.float32),
        y0=torch.zeros((2, 3), dtype=torch.float64),
    )
    assert out_mix_y0.dtype == torch.float64

    # Non-contiguous transposed inputs, negative zero, and caller-input immutability (float64, T >= 2).
    a_nc = a.transpose(0, 1).contiguous().transpose(0, 1)
    a_nc[:, :, ::5] = -0.0
    a_snap = a_nc.clone()
    b_snap, lo_snap, hi_snap = b.clone(), lo.clone(), hi.clone()
    y0_in = torch.full((2, 3), 0.3, dtype=torch.float64)
    y0_snap = y0_in.clone()
    out_nc = blelloch_clamped_affine_scan(a_nc, b, lo, hi, y0=y0_in)
    ref_nc = _sequential_clamped_affine_ref(a_nc, b, lo, hi, y0=y0_in)
    assert torch.allclose(out_nc, ref_nc, atol=1e-12, rtol=1e-12)
    assert torch.equal(a_nc, a_snap) and torch.equal(b, b_snap)
    assert torch.equal(lo, lo_snap) and torch.equal(hi, hi_snap) and torch.equal(y0_in, y0_snap)

    # Well-conditioned expanding slopes (|a| = 1.5, T = 32) stay well inside float64 precision.
    a_exp = torch.full((2, 32), 1.5, dtype=torch.float64)
    b_exp = torch.randn((2, 32), generator=rng, dtype=torch.float64) * 0.2
    lo_exp = torch.full((2, 32), -2.0, dtype=torch.float64)
    hi_exp = torch.full((2, 32), 2.0, dtype=torch.float64)
    y0_exp = torch.zeros((2,), dtype=torch.float64)
    assert torch.allclose(
        blelloch_clamped_affine_scan(a_exp, b_exp, lo_exp, hi_exp, y0_exp),
        _sequential_clamped_affine_ref(a_exp, b_exp, lo_exp, hi_exp, y0_exp),
        atol=1e-10,
        rtol=1e-10,
    )


def test_blelloch_clamped_affine_scan_negative_composition_matches_lean() -> None:
    # Matches Tropical.lean's counterexample: x -> clamp(0, inf, 1 - clamp(0, inf, x - 1)).
    # Represented as step 0: (a=1, b=-1, lo=0, hi=10), step 1: (a=-1, b=1, lo=0, hi=10).
    a = torch.tensor([1.0, -1.0], dtype=torch.float64)
    b = torch.tensor([-1.0, 1.0], dtype=torch.float64)
    lo = torch.tensor([0.0, 0.0], dtype=torch.float64)
    hi = torch.tensor([10.0, 10.0], dtype=torch.float64)
    for x0, expected in ((0.0, 1.0), (1.0, 1.0), (2.0, 0.0)):
        out = blelloch_clamped_affine_scan(a, b, lo, hi, y0=torch.tensor(x0, dtype=torch.float64))
        assert float(out[1].item()) == pytest.approx(expected, abs=1e-12)


def test_blelloch_clamped_affine_scan_validation() -> None:
    a = torch.zeros((2, 5), dtype=torch.float32)
    b = torch.zeros((2, 5), dtype=torch.float32)
    lo = torch.full((2, 5), -1.0, dtype=torch.float32)
    hi = torch.full((2, 5), 1.0, dtype=torch.float32)

    with pytest.raises(TypeError, match="torch.Tensor"):
        blelloch_clamped_affine_scan(a, b, lo, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 1 dimension"):
        s = torch.tensor(0.0)
        blelloch_clamped_affine_scan(s, s, s, s)
    with pytest.raises(ValueError, match="identical shapes"):
        blelloch_clamped_affine_scan(a, b[:, :4], lo, hi)
    with pytest.raises(TypeError, match="floating-point"):
        blelloch_clamped_affine_scan(a.long(), b.long(), lo.long(), hi.long())
    with pytest.raises(ValueError, match="y0 must have shape"):
        blelloch_clamped_affine_scan(a, b, lo, hi, y0=torch.zeros((3,)))
    with pytest.raises(TypeError, match="floating-point"):
        blelloch_clamped_affine_scan(a, b, lo, hi, y0=torch.zeros((2,), dtype=torch.int64))
    with pytest.raises(TypeError, match="torch.Tensor or None"):
        blelloch_clamped_affine_scan(a, b, lo, hi, y0=0.0)  # type: ignore[arg-type]

    # lo > hi fails fast on both T == 1 and T > 1.
    bad_lo = lo.clone()
    bad_lo[1, 3] = 2.0
    with pytest.raises(ValueError, match="lo <= hi"):
        blelloch_clamped_affine_scan(a, b, bad_lo, hi)
    with pytest.raises(ValueError, match="lo <= hi"):
        blelloch_clamped_affine_scan(
            torch.zeros((1, 1)),
            torch.zeros((1, 1)),
            torch.tensor([[0.5]]),
            torch.tensor([[0.4]]),
        )

    # Device mismatch fails fast (uses meta tensor so CPU-only runs cover it).
    with pytest.raises(ValueError, match="device"):
        blelloch_clamped_affine_scan(a, b, lo, hi.to("meta"))

    # NaN and +/-inf inputs (incl. one-sided hi=+inf with a=0) fail fast.
    for name, bad_val in (("nan", float("nan")), ("pos_inf", float("inf")), ("neg_inf", float("-inf"))):
        for target_idx in range(4):
            args = [a.clone(), b.clone(), lo.clone(), hi.clone()]
            args[target_idx][0, 1] = bad_val
            with pytest.raises(ValueError, match="finite"):
                blelloch_clamped_affine_scan(*args)
        bad_y0 = torch.tensor([0.0, bad_val], dtype=torch.float32)
        with pytest.raises(ValueError, match="finite"):
            blelloch_clamped_affine_scan(a, b, lo, hi, y0=bad_y0)

    # One-sided infinite bound with zero slope specifically rejected instead of returning NaN.
    with pytest.raises(ValueError, match="finite"):
        blelloch_clamped_affine_scan(
            torch.tensor([1.0, -0.0], dtype=torch.float64),
            torch.tensor([1.0, 2.0], dtype=torch.float64),
            torch.tensor([float("-inf"), 0.0], dtype=torch.float64),
            torch.tensor([float("inf"), 3.0], dtype=torch.float64),
        )

    # Sustained expanding slope overflow (inf * 0 -> NaN at t=1023) fails fast instead of returning NaN.
    with pytest.raises(ValueError, match="non-finite"):
        blelloch_clamped_affine_scan(
            torch.full((1, 1024), 2.0, dtype=torch.float64),
            torch.zeros((1, 1024), dtype=torch.float64),
            torch.full((1, 1024), -1.0, dtype=torch.float64),
            torch.full((1, 1024), 1.0, dtype=torch.float64),
        )

    # Autograd is consistently rejected for both T == 1 and T >= 2 when grad is enabled,
    # and permitted under torch.no_grad().
    for seq_len in (1, 2):
        a_g = torch.zeros((1, seq_len), dtype=torch.float64, requires_grad=True)
        z = torch.zeros((1, seq_len), dtype=torch.float64)
        with pytest.raises(ValueError, match="inference-only"):
            blelloch_clamped_affine_scan(a_g, z, z - 1.0, z + 1.0)
        with torch.no_grad():
            assert blelloch_clamped_affine_scan(a_g, z, z - 1.0, z + 1.0).shape == (1, seq_len)


def test_r2_causal_envelope_scan_matches_lean_theorem() -> None:
    # Matches lean/Aiono/Scan/Affine.lean::r2_postMaskOnly_counterexample_and_fix.
    u = torch.tensor([[1.0, 0.0, 0.0, 0.5]], dtype=torch.float64)
    rho = torch.tensor([0.5], dtype=torch.float64)
    z0 = torch.tensor([0.0], dtype=torch.float64)
    env_unsplit, _, _ = _causal_envelope_scan_f64(u, rho, z0, z0, eff_tail=1)
    _, env_c, z_c = _causal_envelope_scan_f64(u[:, :3], rho, z0, z0, eff_tail=1)
    env_tail, _, _ = _causal_envelope_scan_f64(u[:, 3:], rho, env_c, z_c, eff_tail=1)
    assert float(env_unsplit[0, 3].item()) == pytest.approx(0.5, abs=1e-12)
    assert float(env_tail[0, 0].item()) == pytest.approx(0.5, abs=1e-12)
    assert float(env_c[0].item()) == 0.0
    assert float(z_c[0].item()) == 2.0

    # Inconsistent external carry (env_prev=1.0 despite zero_run_prev=2 > eff_tail=1):
    # expired_prev must neutralize env_prev on a subsequent fractional input u=[0.5].
    env_inc, _, z_inc = _causal_envelope_scan_f64(
        torch.tensor([[0.5]], dtype=torch.float64),
        rho,
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([2.0], dtype=torch.float64),
        eff_tail=1,
    )
    assert float(env_inc[0, 0].item()) == pytest.approx(0.5, abs=1e-12)
    assert float(z_inc[0].item()) == 0.0
