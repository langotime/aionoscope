"""Parallel associative scan primitives for Tier-1 GPU time-series generators.

Design note:
    Replaces chunked ``exp/log`` Ornstein-Uhlenbeck scans (e.g. Simons
    ``6e90b7ed``, Apache-2.0) that overflow or produce ``NaN`` when the
    recurrence multiplier ``a_t`` is zero or negative. This clean-room
    implementation executes a Hillis-Steele inclusive parallel prefix scan in
    ``ceil(log2(T))`` vectorized steps (11 steps for ``T = 2048``) with
    ``torch.amp.autocast`` disabled and optional ``float64`` internal precision.

Lean: ``lean/Aiono/Scan/{HillisSteele,Affine,Tropical,Markov}.lean``.
"""

from __future__ import annotations

import functools
import math
from typing import Any, Callable, Literal, TypeVar

import torch

_FnT = TypeVar("_FnT", bound=Callable[..., Any])


def _autocast_device_type(device: torch.device) -> str:
    if device.type in ("cuda", "cpu", "xpu"):
        return device.type
    return "cpu"


def _fp32_no_autocast(fn: _FnT) -> _FnT:
    """Disable ambient ``torch.amp.autocast`` around a Tier-1 ProcessNode ``forward``."""

    @functools.wraps(fn)
    def _wrapped(self: Any, state: Any, *, rng: torch.Generator) -> Any:
        with torch.amp.autocast(device_type=_autocast_device_type(state.device), enabled=False):
            return fn(self, state, rng=rng)

    return _wrapped  # type: ignore[return-value]


def blelloch_affine_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    y0: torch.Tensor | None = None,
    *,
    use_float64: bool = False,
) -> torch.Tensor:
    """Solve the time-varying first-order affine recurrence in parallel.

    Computes ``y[..., t] = a[..., t] * y[..., t - 1] + b[..., t]`` for
    ``t = 0, ..., T - 1`` with initial condition ``y[..., -1] = y0`` (default
    zero). Works for arbitrary positive, negative, zero, and regime-switching
    multipliers ``a`` without ``exp/log`` transformations.

    Args:
        a: Multiplicative recurrence coefficients ``[..., T]``.
        b: Additive forcing terms ``[..., T]`` matching ``a``'s shape/device.
        y0: Optional initial state ``[...]`` matching ``a.shape[:-1]``.
        use_float64: When True, perform the associative scan internally in
            ``float64`` before casting back to the promoted output dtype.

    Returns:
        Tensor ``y`` of shape ``[..., T]`` on ``a.device``.
    """
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError(
            "blelloch_affine_scan expects torch.Tensor inputs for a and b, "
            f"got {type(a).__name__} and {type(b).__name__}."
        )
    if a.ndim < 1:
        raise ValueError(f"a must have at least 1 dimension [..., T], got {tuple(a.shape)}.")
    if a.shape != b.shape:
        raise ValueError(
            f"a and b must have identical shapes, got {tuple(a.shape)} and {tuple(b.shape)}."
        )
    if a.device != b.device:
        raise ValueError(f"a device {a.device} does not match b device {b.device}.")
    if not a.is_floating_point() or not b.is_floating_point():
        raise TypeError(
            f"a and b must be floating-point tensors, got {a.dtype} and {b.dtype}."
        )
    if y0 is not None:
        if not isinstance(y0, torch.Tensor):
            raise TypeError(f"y0 must be a torch.Tensor or None, got {type(y0).__name__}.")
        if y0.shape != a.shape[:-1]:
            raise ValueError(
                f"y0 must have shape {tuple(a.shape[:-1])} matching a.shape[:-1], "
                f"got {tuple(y0.shape)}."
            )
        if y0.device != a.device:
            raise ValueError(f"y0 device {y0.device} does not match a device {a.device}.")
        if not y0.is_floating_point():
            raise TypeError(f"y0 must be a floating-point tensor, got {y0.dtype}.")

    out_dtype = torch.result_type(a, b)
    if y0 is not None:
        out_dtype = torch.promote_types(out_dtype, y0.dtype)
    work_dtype = torch.float64 if use_float64 else torch.promote_types(torch.float32, out_dtype)

    seq_len = int(a.shape[-1])
    if seq_len == 0:
        return torch.empty(a.shape, dtype=out_dtype, device=a.device)

    with torch.amp.autocast(device_type=_autocast_device_type(a.device), enabled=False):
        coeff_cur = a.to(dtype=work_dtype).contiguous().clone()  # [..., T]
        bias_cur = b.to(dtype=work_dtype).contiguous().clone()  # [..., T]
        if y0 is not None:
            bias_cur[..., 0] = bias_cur[..., 0] + coeff_cur[..., 0] * y0.to(dtype=work_dtype)

        if seq_len == 1:
            return bias_cur.to(dtype=out_dtype)

        num_steps = math.ceil(math.log2(seq_len))
        coeff_next = torch.empty_like(coeff_cur)  # [..., T]
        bias_next = torch.empty_like(bias_cur)  # [..., T]

        for step in range(num_steps):
            stride = 1 << step
            coeff_next[..., :stride].copy_(coeff_cur[..., :stride])
            bias_next[..., :stride].copy_(bias_cur[..., :stride])

            prev_coeff = coeff_cur[..., :-stride]  # [..., T - stride]
            prev_bias = bias_cur[..., :-stride]  # [..., T - stride]
            curr_coeff = coeff_cur[..., stride:]  # [..., T - stride]
            curr_bias = bias_cur[..., stride:]  # [..., T - stride]

            torch.mul(curr_coeff, prev_coeff, out=coeff_next[..., stride:])
            torch.addcmul(curr_bias, curr_coeff, prev_bias, out=bias_next[..., stride:])

            coeff_cur, coeff_next = coeff_next, coeff_cur
            bias_cur, bias_next = bias_next, bias_cur

        return bias_cur.to(dtype=out_dtype)


def parallel_markov_chain(
    transition_probs: torch.Tensor,
    init_state: torch.Tensor,
    seq_len: int,
    *,
    rng: torch.Generator,
) -> torch.Tensor:
    """Sample a finite-state Markov chain in ``ceil(log2(T))`` parallel steps.

    Uses associative composition of random transition maps
    ``g_t: {0, ..., R-1} -> {0, ..., R-1}`` stored in ``uint8`` for ``R <= 256``
    and ``int64`` for ``R > 256`` so arbitrary state counts run with zero
    Python loops over time and fixed RNG consumption.

    Args:
        transition_probs: Per-batch transition matrix ``[..., R, R]`` where
            ``transition_probs[..., i, j] = P(s_t = j | s_{t-1} = i)``.
        init_state: Initial regime state indices ``[...]`` in ``[0, R - 1]``.
        seq_len: Number of time steps ``T`` to emit.
        rng: Explicit ``torch.Generator`` on ``transition_probs.device``.

    Returns:
        Integer state tensor ``[..., T]`` with dtype ``torch.int64``.
    """
    if transition_probs.ndim < 2 or transition_probs.shape[-1] != transition_probs.shape[-2]:
        raise ValueError(
            "transition_probs must have shape [..., R, R], "
            f"got {tuple(transition_probs.shape)}."
        )
    if seq_len < 0:
        raise ValueError(f"seq_len must be non-negative, got {seq_len}.")
    leading_shape = transition_probs.shape[:-2]
    num_states = int(transition_probs.shape[-1])
    if num_states < 1:
        raise ValueError("transition_probs must have at least 1 state.")
    if init_state.shape != leading_shape:
        raise ValueError(
            f"init_state must have shape {tuple(leading_shape)}, got {tuple(init_state.shape)}."
        )
    device = transition_probs.device
    if init_state.device != device:
        raise ValueError(
            f"init_state device {init_state.device} does not match transition_probs device {device}."
        )
    if seq_len == 0:
        return torch.empty((*leading_shape, 0), dtype=torch.int64, device=device)

    with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
        cdf = torch.cumsum(transition_probs.to(dtype=torch.float32), dim=-1)  # [..., R, R]
        # Force final CDF bin to 1.0 to absorb float32 rounding error.
        cdf[..., -1] = 1.0
        uniform = torch.rand(
            (*leading_shape, seq_len, num_states),
            generator=rng,
            device=device,
            dtype=torch.float32,
        )  # [..., T, R]
        # Step map: g_t(i) = count of CDF thresholds less than or equal to u_t.
        cdf_expanded = cdf[..., None, :, :]  # [..., 1, R, R]
        map_cur = (uniform[..., None] >= cdf_expanded).sum(dim=-1).clamp(max=num_states - 1)  # [..., T, R]
        map_dtype = torch.uint8 if num_states <= 256 else torch.int64
        map_cur = map_cur.to(dtype=map_dtype)

        if seq_len > 1:
            num_steps = math.ceil(math.log2(seq_len))
            map_next = torch.empty_like(map_cur)  # [..., T, R]
            for step in range(num_steps):
                stride = 1 << step
                map_next[..., :stride, :].copy_(map_cur[..., :stride, :])
                prev_map = map_cur[..., :-stride, :].to(dtype=torch.int64)  # [..., T - stride, R]
                curr_map = map_cur[..., stride:, :]  # [..., T - stride, R]
                composed = torch.gather(curr_map, dim=-1, index=prev_map)  # [..., T - stride, R]
                map_next[..., stride:, :].copy_(composed)
                map_cur, map_next = map_next, map_cur

        init_idx = init_state.to(dtype=torch.int64)[..., None, None].expand(
            *leading_shape, seq_len, 1
        )  # [..., T, 1]
        states = torch.gather(map_cur, dim=-1, index=init_idx).squeeze(-1).to(dtype=torch.int64)  # [..., T]
        return states


def blelloch_lindley_scan(
    delta: torch.Tensor,
    y0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve the Lindley queue recurrence ``Q_t = max(0, Q_{t-1} + delta_t)`` in parallel.

    Executes a Hillis-Steele inclusive prefix scan in ``ceil(log2(T))`` parallel
    depth and ``O(T log T)`` work using the exact associative tropical ``(max, +)``
    composition ``(a1, b1) o (a2, b2) = (a1 + a2, max(b1 + a2, b2))`` in
    ``float64`` with ``torch.amp.autocast`` disabled.

    Args:
        delta: Net queue increments ``[..., T]`` (e.g. ``arrivals - service``).
        y0: Optional initial backlog ``[...]`` matching ``delta.shape[:-1]``
            (typically ``y0 >= 0``; defaults to zero).

    Returns:
        Tensor ``Q`` of shape ``[..., T]`` cast back to the promoted input dtype.
    """
    if not isinstance(delta, torch.Tensor):
        raise TypeError(
            f"blelloch_lindley_scan expects a torch.Tensor delta, got {type(delta).__name__}."
        )
    if delta.ndim < 1:
        raise ValueError(f"delta must have at least 1 dimension [..., T], got {tuple(delta.shape)}.")
    if not delta.is_floating_point():
        raise TypeError(f"delta must be a floating-point tensor, got {delta.dtype}.")
    out_dtype = delta.dtype
    if y0 is not None:
        if not isinstance(y0, torch.Tensor):
            raise TypeError(f"y0 must be a torch.Tensor or None, got {type(y0).__name__}.")
        if y0.shape != delta.shape[:-1]:
            raise ValueError(
                f"y0 must have shape {tuple(delta.shape[:-1])} matching delta.shape[:-1], "
                f"got {tuple(y0.shape)}."
            )
        if y0.device != delta.device:
            raise ValueError(f"y0 device {y0.device} does not match delta device {delta.device}.")
        if not y0.is_floating_point():
            raise TypeError(f"y0 must be a floating-point tensor, got {y0.dtype}.")
        out_dtype = torch.promote_types(out_dtype, y0.dtype)

    seq_len = int(delta.shape[-1])
    if seq_len == 0:
        return torch.empty(delta.shape, dtype=out_dtype, device=delta.device)

    with torch.amp.autocast(device_type=_autocast_device_type(delta.device), enabled=False):
        a_cur = delta.to(dtype=torch.float64).contiguous().clone()  # [..., T]
        b_cur = torch.zeros_like(a_cur)  # [..., T]

        if seq_len > 1:
            num_steps = math.ceil(math.log2(seq_len))
            a_next = torch.empty_like(a_cur)
            b_next = torch.empty_like(b_cur)
            for step in range(num_steps):
                stride = 1 << step
                a_next[..., :stride].copy_(a_cur[..., :stride])
                b_next[..., :stride].copy_(b_cur[..., :stride])

                prev_a = a_cur[..., :-stride]
                prev_b = b_cur[..., :-stride]
                curr_a = a_cur[..., stride:]
                curr_b = b_cur[..., stride:]

                torch.add(prev_a, curr_a, out=a_next[..., stride:])
                torch.maximum(prev_b + curr_a, curr_b, out=b_next[..., stride:])
                a_cur, a_next = a_next, a_cur
                b_cur, b_next = b_next, b_cur

        q0 = (
            torch.zeros((*delta.shape[:-1], 1), dtype=torch.float64, device=delta.device)
            if y0 is None
            else y0.to(dtype=torch.float64)[..., None]
        )
        return torch.maximum(q0 + a_cur, b_cur).to(dtype=out_dtype)


def blelloch_reflected_affine_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    y0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve ``Q_t = max(0, a_t * Q_{t-1} + b_t)`` (``a_t >= 0``) in parallel.

    Uses Hillis-Steele ``O(log T)`` parallel depth / ``O(T log T)`` work in
    ``float64`` (autocast disabled) with the exact associative 3-tuple map
    composition ``(a1, b1, c1) o (a2, b2, c2) = (a2*a1, a2*b1 + b2, max(a2*c1 + b2, c2))``.
    Requires ``a_t >= 0`` (see ``lean/Aiono/Scan/Tropical.lean::reflectedAffine_neg_counterexample``);
    for arbitrary signed ``a_t`` use ``blelloch_clamped_affine_scan``.

    Args:
        a: Non-negative multiplicative retention factors ``[..., T]``.
        b: Additive forcing increments ``[..., T]`` matching ``a``'s shape/device.
        y0: Optional initial state ``[...]`` matching ``a.shape[:-1]`` (default zero).

    Returns:
        Tensor ``Q`` of shape ``[..., T]`` cast back to the promoted input dtype.
    """
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError(
            "blelloch_reflected_affine_scan expects torch.Tensor inputs for a and b, "
            f"got {type(a).__name__} and {type(b).__name__}."
        )
    if a.ndim < 1:
        raise ValueError(f"a must have at least 1 dimension [..., T], got {tuple(a.shape)}.")
    if a.shape != b.shape:
        raise ValueError(
            f"a and b must have identical shapes, got {tuple(a.shape)} and {tuple(b.shape)}."
        )
    if a.device != b.device:
        raise ValueError(f"a device {a.device} does not match b device {b.device}.")
    if not a.is_floating_point() or not b.is_floating_point():
        raise TypeError(
            f"a and b must be floating-point tensors, got {a.dtype} and {b.dtype}."
        )
    out_dtype = torch.result_type(a, b)
    if y0 is not None:
        if not isinstance(y0, torch.Tensor):
            raise TypeError(f"y0 must be a torch.Tensor or None, got {type(y0).__name__}.")
        if y0.shape != a.shape[:-1]:
            raise ValueError(
                f"y0 must have shape {tuple(a.shape[:-1])} matching a.shape[:-1], "
                f"got {tuple(y0.shape)}."
            )
        if y0.device != a.device:
            raise ValueError(f"y0 device {y0.device} does not match a device {a.device}.")
        if not y0.is_floating_point():
            raise TypeError(f"y0 must be a floating-point tensor, got {y0.dtype}.")
        out_dtype = torch.promote_types(out_dtype, y0.dtype)

    seq_len = int(a.shape[-1])
    if seq_len == 0:
        return torch.empty(a.shape, dtype=out_dtype, device=a.device)

    with torch.amp.autocast(device_type=_autocast_device_type(a.device), enabled=False):
        a_cur = a.to(dtype=torch.float64).contiguous().clone()  # [..., T]
        b_cur = b.to(dtype=torch.float64).contiguous().clone()  # [..., T]
        c_cur = torch.zeros_like(a_cur)  # [..., T]

        if seq_len > 1:
            num_steps = math.ceil(math.log2(seq_len))
            a_next = torch.empty_like(a_cur)
            b_next = torch.empty_like(b_cur)
            c_next = torch.empty_like(c_cur)
            for step in range(num_steps):
                stride = 1 << step
                a_next[..., :stride].copy_(a_cur[..., :stride])
                b_next[..., :stride].copy_(b_cur[..., :stride])
                c_next[..., :stride].copy_(c_cur[..., :stride])

                prev_a = a_cur[..., :-stride]
                prev_b = b_cur[..., :-stride]
                prev_c = c_cur[..., :-stride]
                curr_a = a_cur[..., stride:]
                curr_b = b_cur[..., stride:]
                curr_c = c_cur[..., stride:]

                torch.mul(curr_a, prev_a, out=a_next[..., stride:])
                torch.addcmul(curr_b, curr_a, prev_b, out=b_next[..., stride:])
                torch.maximum(curr_a * prev_c + curr_b, curr_c, out=c_next[..., stride:])
                a_cur, a_next = a_next, a_cur
                b_cur, b_next = b_next, b_cur
                c_cur, c_next = c_next, c_cur

        q0 = (
            torch.zeros((*a.shape[:-1], 1), dtype=torch.float64, device=a.device)
            if y0 is None
            else y0.to(dtype=torch.float64)[..., None]
        )
        return torch.maximum(a_cur * q0 + b_cur, c_cur).to(dtype=out_dtype)


def blelloch_clamped_affine_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    y0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve ``y_t = clamp(a_t * y_{t-1} + b_t, min=lo_t, max=hi_t)`` for arbitrary signed ``a_t``.

    Executes a Hillis-Steele inclusive prefix scan in ``ceil(log2(T))`` parallel depth
    and ``O(T log T)`` work in ``float64`` (with ``torch.amp.autocast`` disabled) using
    the associative 4-tuple semigroup verified in
    ``lean/Aiono/Scan/Tropical.lean::ClampedAffineOp``:
    swapping ``(prev_lo, prev_hi)`` whenever ``curr_a < 0``.

    Note:
        Inference-only (uses ``out=`` buffers; raises ``ValueError`` if autograd
        is enabled and any input tracks gradients). Exact mathematical
        equivalence holds over ``ℝ`` for finite inputs with ``lo_t <= hi_t``.
        Over IEEE-754 ``float64``, well-conditioned / contractive slopes
        (``∏ |a_s| << 2^53``) match the sequential recurrence closely, whereas
        sustained expanding slopes (``|a_t| > 1``) can suffer catastrophic
        cancellation before overflow (e.g., ``a=2, b=-1, lo=0, hi=2, y0=1`` loses
        its unit offset at ``t=53`` while remaining finite) as well as overflow
        to ``inf``/``NaN`` (e.g., ``a=2, b=0, lo=-1, hi=1`` hits ``inf * 0`` at
        ``t=1023``). Non-finite inputs and non-finite final ``float64`` outputs
        fail fast with ``ValueError``.

    Args:
        a: Signed multiplicative coefficients ``[..., T]`` (positive, zero, or negative).
        b: Additive forcing terms ``[..., T]`` matching ``a``'s shape/device.
        lo: Lower clamp bounds ``[..., T]`` matching ``a``'s shape/device (``lo <= hi``).
        hi: Upper clamp bounds ``[..., T]`` matching ``a``'s shape/device (``lo <= hi``).
        y0: Optional initial state ``[...]`` matching ``a.shape[:-1]`` (default zero).

    Returns:
        Tensor ``y`` of shape ``[..., T]`` cast back to the promoted input dtype.
    """
    tensors = (("a", a), ("b", b), ("lo", lo), ("hi", hi))
    for name, value in tensors:
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                "blelloch_clamped_affine_scan expects torch.Tensor inputs for a, b, lo, hi; "
                f"{name} got {type(value).__name__}."
            )
    if a.ndim < 1:
        raise ValueError(f"a must have at least 1 dimension [..., T], got {tuple(a.shape)}.")
    for name, value in tensors[1:]:
        if value.shape != a.shape:
            raise ValueError(
                f"a, b, lo, hi must have identical shapes; a has {tuple(a.shape)} "
                f"but {name} has {tuple(value.shape)}."
            )
        if value.device != a.device:
            raise ValueError(
                f"{name} device {value.device} does not match a device {a.device}."
            )
    for name, value in tensors:
        if not value.is_floating_point():
            raise TypeError(
                f"a, b, lo, hi must be floating-point tensors; {name} has dtype {value.dtype}."
            )

    out_dtype = torch.result_type(a, b)
    out_dtype = torch.promote_types(out_dtype, lo.dtype)
    out_dtype = torch.promote_types(out_dtype, hi.dtype)
    if y0 is not None:
        if not isinstance(y0, torch.Tensor):
            raise TypeError(f"y0 must be a torch.Tensor or None, got {type(y0).__name__}.")
        if y0.shape != a.shape[:-1]:
            raise ValueError(
                f"y0 must have shape {tuple(a.shape[:-1])} matching a.shape[:-1], "
                f"got {tuple(y0.shape)}."
            )
        if y0.device != a.device:
            raise ValueError(f"y0 device {y0.device} does not match a device {a.device}.")
        if not y0.is_floating_point():
            raise TypeError(f"y0 must be a floating-point tensor, got {y0.dtype}.")
        out_dtype = torch.promote_types(out_dtype, y0.dtype)

    if torch.is_grad_enabled() and (
        a.requires_grad
        or b.requires_grad
        or lo.requires_grad
        or hi.requires_grad
        or (y0 is not None and y0.requires_grad)
    ):
        raise ValueError(
            "blelloch_clamped_affine_scan is inference-only and does not support autograd; "
            "run under torch.no_grad() or pass detached tensors."
        )

    seq_len = int(a.shape[-1])
    if seq_len == 0:
        if y0 is not None and not bool(torch.isfinite(y0).all().item()):
            raise ValueError(
                "blelloch_clamped_affine_scan requires finite inputs for a, b, lo, hi, and y0."
            )
        return torch.empty(a.shape, dtype=out_dtype, device=a.device)

    with torch.amp.autocast(device_type=_autocast_device_type(a.device), enabled=False):
        a_cur = a.to(dtype=torch.float64, memory_format=torch.contiguous_format, copy=True)  # [..., T]
        b_cur = b.to(dtype=torch.float64, memory_format=torch.contiguous_format, copy=True)  # [..., T]
        lo_cur = lo.to(dtype=torch.float64, memory_format=torch.contiguous_format, copy=True)  # [..., T]
        hi_cur = hi.to(dtype=torch.float64, memory_format=torch.contiguous_format, copy=True)  # [..., T]
        y0_cur = None if y0 is None else y0.to(dtype=torch.float64)  # [...]

        # Validate finiteness and bound ordering in a single host sync on the happy path
        # (catches NaN/inf inputs, 0 * inf corruption, and lo > hi).
        all_finite = (
            torch.isfinite(a_cur).all()
            & torch.isfinite(b_cur).all()
            & torch.isfinite(lo_cur).all()
            & torch.isfinite(hi_cur).all()
        )
        if y0_cur is not None:
            all_finite = all_finite & torch.isfinite(y0_cur).all()
        bounds_valid = (lo_cur <= hi_cur).all()
        if not bool((all_finite & bounds_valid).item()):
            if not bool(all_finite.item()):
                raise ValueError(
                    "blelloch_clamped_affine_scan requires finite inputs for a, b, lo, hi, and y0."
                )
            raise ValueError("blelloch_clamped_affine_scan requires lo <= hi everywhere.")

        if seq_len > 1:
            num_steps = math.ceil(math.log2(seq_len))
            a_next = torch.empty_like(a_cur)  # [..., T]
            b_next = torch.empty_like(b_cur)  # [..., T]
            lo_next = torch.empty_like(lo_cur)  # [..., T]
            hi_next = torch.empty_like(hi_cur)  # [..., T]
            for step in range(num_steps):
                stride = 1 << step
                a_next[..., :stride].copy_(a_cur[..., :stride])
                b_next[..., :stride].copy_(b_cur[..., :stride])
                lo_next[..., :stride].copy_(lo_cur[..., :stride])
                hi_next[..., :stride].copy_(hi_cur[..., :stride])

                prev_a = a_cur[..., :-stride]  # [..., T - stride]
                prev_b = b_cur[..., :-stride]  # [..., T - stride]
                prev_lo = lo_cur[..., :-stride]  # [..., T - stride]
                prev_hi = hi_cur[..., :-stride]  # [..., T - stride]
                curr_a = a_cur[..., stride:]  # [..., T - stride]
                curr_b = b_cur[..., stride:]  # [..., T - stride]
                curr_lo = lo_cur[..., stride:]  # [..., T - stride]
                curr_hi = hi_cur[..., stride:]  # [..., T - stride]

                torch.mul(curr_a, prev_a, out=a_next[..., stride:])
                torch.addcmul(curr_b, curr_a, prev_b, out=b_next[..., stride:])
                curr_nonneg = curr_a >= 0.0  # [..., T - stride]
                lo_cand = torch.where(curr_nonneg, prev_lo, prev_hi)  # [..., T - stride]
                hi_cand = torch.where(curr_nonneg, prev_hi, prev_lo)  # [..., T - stride]
                lo_raw = torch.addcmul(curr_b, curr_a, lo_cand)  # [..., T - stride]
                hi_raw = torch.addcmul(curr_b, curr_a, hi_cand)  # [..., T - stride]
                torch.clamp(lo_raw, min=curr_lo, max=curr_hi, out=lo_next[..., stride:])
                torch.clamp(hi_raw, min=curr_lo, max=curr_hi, out=hi_next[..., stride:])

                a_cur, a_next = a_next, a_cur
                b_cur, b_next = b_next, b_cur
                lo_cur, lo_next = lo_next, lo_cur
                hi_cur, hi_next = hi_next, hi_cur

        q0 = (
            torch.zeros((*a.shape[:-1], 1), dtype=torch.float64, device=a.device)
            if y0_cur is None
            else y0_cur[..., None]
        )  # [..., 1]
        out_f64 = torch.clamp(a_cur * q0 + b_cur, min=lo_cur, max=hi_cur)  # [..., T]
        if not bool(torch.isfinite(out_f64).all().item()):
            raise ValueError(
                "blelloch_clamped_affine_scan encountered non-finite output values "
                "(likely float64 overflow from sustained |a_t| > 1)."
            )
        return out_f64.to(dtype=out_dtype)


def blelloch_complex_affine_scan(
    a_re: torch.Tensor,
    a_im: torch.Tensor,
    b_re: torch.Tensor,
    b_im: torch.Tensor,
    y0_re: torch.Tensor | None = None,
    y0_im: torch.Tensor | None = None,
    *,
    use_float64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve ``z_t = a_t * z_{t-1} + b_t`` over ``C`` via explicit real/imag Hillis-Steele scan.

    Avoids PyTorch complex CUDA/``torch.compile`` edge cases by storing real and
    imaginary components explicitly in ``[..., T]`` tensors. Performs
    ``ceil(log2(T))`` vectorized doubling steps with ``torch.amp.autocast``
    disabled. Matches ``ComplexAffineOp`` in ``lean/Aiono/Scan/Affine.lean``.

    Args:
        a_re: Real part of recurrence multiplier ``[..., T]``.
        a_im: Imaginary part of recurrence multiplier ``[..., T]``.
        b_re: Real part of additive forcing term ``[..., T]``.
        b_im: Imaginary part of additive forcing term ``[..., T]``.
        y0_re: Optional real part of initial state ``[...]`` (defaults to zero).
        y0_im: Optional imaginary part of initial state ``[...]`` (defaults to zero).
        use_float64: When True, execute the doubling scan internally in ``float64``.

    Returns:
        Tuple ``(z_re, z_im)`` of tensors with shape ``[..., T]`` and promoted dtype.
    """
    required = (("a_re", a_re), ("a_im", a_im), ("b_re", b_re), ("b_im", b_im))
    for name, value in required:
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"blelloch_complex_affine_scan expects torch.Tensor for {name}, "
                f"got {type(value).__name__}."
            )
    if a_re.ndim < 1:
        raise ValueError(
            f"a_re must have at least 1 dimension [..., T], got {tuple(a_re.shape)}."
        )
    for name, value in required:
        if value.is_complex() or not value.is_floating_point():
            raise TypeError(
                f"blelloch_complex_affine_scan expects real floating-point tensors; "
                f"{name} has dtype {value.dtype}."
            )
    for name, value in required[1:]:
        if value.shape != a_re.shape:
            raise ValueError(
                f"a_re, a_im, b_re, b_im must have identical shapes; a_re has {tuple(a_re.shape)} "
                f"but {name} has {tuple(value.shape)}."
            )
        if value.device != a_re.device:
            raise ValueError(
                f"{name} device {value.device} does not match a_re device {a_re.device}."
            )

    out_dtype = torch.result_type(a_re, a_im)
    out_dtype = torch.promote_types(out_dtype, b_re.dtype)
    out_dtype = torch.promote_types(out_dtype, b_im.dtype)
    leading_shape = a_re.shape[:-1]
    for name, init in (("y0_re", y0_re), ("y0_im", y0_im)):
        if init is None:
            continue
        if not isinstance(init, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor or None, got {type(init).__name__}.")
        if init.is_complex() or not init.is_floating_point():
            raise TypeError(
                f"{name} must be a real floating-point tensor, got {init.dtype}."
            )
        if init.shape != leading_shape:
            raise ValueError(
                f"{name} must have shape {tuple(leading_shape)} matching a_re.shape[:-1], "
                f"got {tuple(init.shape)}."
            )
        if init.device != a_re.device:
            raise ValueError(
                f"{name} device {init.device} does not match a_re device {a_re.device}."
            )
        out_dtype = torch.promote_types(out_dtype, init.dtype)

    work_dtype = torch.float64 if use_float64 else torch.promote_types(torch.float32, out_dtype)
    seq_len = int(a_re.shape[-1])
    if seq_len == 0:
        empty = torch.empty(a_re.shape, dtype=out_dtype, device=a_re.device)  # [..., 0]
        return empty, empty.clone()

    with torch.amp.autocast(device_type=_autocast_device_type(a_re.device), enabled=False):
        ar_cur = a_re.to(dtype=work_dtype).contiguous().clone()  # [..., T]
        ai_cur = a_im.to(dtype=work_dtype).contiguous().clone()  # [..., T]
        br_cur = b_re.to(dtype=work_dtype).contiguous().clone()  # [..., T]
        bi_cur = b_im.to(dtype=work_dtype).contiguous().clone()  # [..., T]

        if y0_re is not None or y0_im is not None:
            init_re = (
                torch.zeros(leading_shape, dtype=work_dtype, device=a_re.device)
                if y0_re is None
                else y0_re.to(dtype=work_dtype)
            )  # [...]
            init_im = (
                torch.zeros(leading_shape, dtype=work_dtype, device=a_re.device)
                if y0_im is None
                else y0_im.to(dtype=work_dtype)
            )  # [...]
            ar0 = ar_cur[..., 0]  # [...]
            ai0 = ai_cur[..., 0]  # [...]
            br_cur[..., 0] = br_cur[..., 0] + (ar0 * init_re - ai0 * init_im)
            bi_cur[..., 0] = bi_cur[..., 0] + (ar0 * init_im + ai0 * init_re)

        if seq_len == 1:
            return br_cur.to(dtype=out_dtype), bi_cur.to(dtype=out_dtype)

        num_steps = math.ceil(math.log2(seq_len))
        ar_next = torch.empty_like(ar_cur)  # [..., T]
        ai_next = torch.empty_like(ai_cur)  # [..., T]
        br_next = torch.empty_like(br_cur)  # [..., T]
        bi_next = torch.empty_like(bi_cur)  # [..., T]

        for step in range(num_steps):
            stride = 1 << step
            ar_next[..., :stride].copy_(ar_cur[..., :stride])
            ai_next[..., :stride].copy_(ai_cur[..., :stride])
            br_next[..., :stride].copy_(br_cur[..., :stride])
            bi_next[..., :stride].copy_(bi_cur[..., :stride])

            prev_ar = ar_cur[..., :-stride]  # [..., T - stride]
            prev_ai = ai_cur[..., :-stride]  # [..., T - stride]
            prev_br = br_cur[..., :-stride]  # [..., T - stride]
            prev_bi = bi_cur[..., :-stride]  # [..., T - stride]
            curr_ar = ar_cur[..., stride:]  # [..., T - stride]
            curr_ai = ai_cur[..., stride:]  # [..., T - stride]
            curr_br = br_cur[..., stride:]  # [..., T - stride]
            curr_bi = bi_cur[..., stride:]  # [..., T - stride]

            torch.sub(
                curr_ar * prev_ar,
                curr_ai * prev_ai,
                out=ar_next[..., stride:],
            )
            torch.add(
                curr_ar * prev_ai,
                curr_ai * prev_ar,
                out=ai_next[..., stride:],
            )
            torch.add(
                curr_br,
                curr_ar * prev_br - curr_ai * prev_bi,
                out=br_next[..., stride:],
            )
            torch.add(
                curr_bi,
                curr_ar * prev_bi + curr_ai * prev_br,
                out=bi_next[..., stride:],
            )

            ar_cur, ar_next = ar_next, ar_cur
            ai_cur, ai_next = ai_next, ai_cur
            br_cur, br_next = br_next, br_cur
            bi_cur, bi_next = bi_next, bi_cur

        return br_cur.to(dtype=out_dtype), bi_cur.to(dtype=out_dtype)


def resonator_pole_scan(
    radius: torch.Tensor,
    omega: torch.Tensor,
    x: torch.Tensor,
    *,
    output_mode: Literal["imag_allpole", "real", "complex"] = "imag_allpole",
    use_float64: bool = True,
    min_denom: float = 1e-12,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run a time-varying 1-pole complex resonator ``z_t = r_t e^{j ω_t} z_{t-1} + (1 - r_t) x_t``.

    Uses ``blelloch_complex_affine_scan`` (default ``use_float64=True``) rather than
    a real 2-pole companion matrix so the complex *state* ``z_t`` remains BIBO
    stable (``||z_t|| <= U`` for ``||x_t|| <= U`` and ``0 <= r_t < 1``; see
    ``lean/Aiono/Scan/Affine.lean``).

    Output modes:
        - ``"imag_allpole"`` (default): returns ``Im(z_t) / (r_t sin ω_t)``, matching
          the pure 2-pole Klatt all-pole resonator (delayed by 1 sample) for constant
          ``(r, ω)`` with ``r sin ω != 0``. Satisfies ``|y_t| <= U / δ`` whenever
          ``|r_t sin ω_t| >= δ > 0`` (enforced by ``min_denom``; small ``δ`` can
          overflow low-precision outputs such as ``float16``, which fails fast).
        - ``"real"``: returns ``Re(z_t)`` (pole-zero response for constant ``(r, ω)``).
        - ``"complex"``: returns ``(Re(z_t), Im(z_t))``.

    Args:
        radius: Pole radius tensor broadcastable to ``x.shape`` with ``0 <= r < 1``.
        omega: Pole angular frequency in radians/sample broadcastable to ``x.shape``.
        x: Real-valued forcing signal ``[..., T]``.
        output_mode: One of ``"imag_allpole"``, ``"real"``, ``"complex"``.
        use_float64: Execute scan internally in ``float64`` (default True).
        min_denom: Strictly positive lower bound on ``|r * sin(omega)|`` for
            ``output_mode="imag_allpole"`` (default ``1e-12``).

    Returns:
        Real tensor ``[..., T]`` for ``"imag_allpole"`` / ``"real"``, or
        ``(z_re, z_im)`` tuple of ``[..., T]`` tensors for ``"complex"``.
    """
    if output_mode not in ("imag_allpole", "real", "complex"):
        raise ValueError(
            "resonator_pole_scan output_mode must be 'imag_allpole', 'real', or 'complex', "
            f"got {output_mode!r}."
        )
    if (
        isinstance(min_denom, bool)
        or not isinstance(min_denom, (int, float))
        or not math.isfinite(float(min_denom))
        or float(min_denom) <= 0.0
    ):
        raise ValueError(f"min_denom must be finite and > 0, got {min_denom!r}.")
    min_denom_f = float(min_denom)
    for name, value in (("radius", radius), ("omega", omega), ("x", x)):
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"resonator_pole_scan expects torch.Tensor for {name}, got {type(value).__name__}."
            )
        if value.is_complex() or not value.is_floating_point():
            raise TypeError(
                f"resonator_pole_scan expects real floating-point tensors; "
                f"{name} has dtype {value.dtype}."
            )
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension [..., T], got {tuple(x.shape)}.")
    if radius.device != x.device or omega.device != x.device:
        raise ValueError(
            f"radius ({radius.device}), omega ({omega.device}), and x ({x.device}) "
            "must share the same device."
        )
    try:
        radius_b = torch.broadcast_to(radius, x.shape)  # [..., T]
    except RuntimeError as exc:
        raise ValueError(
            f"radius shape {tuple(radius.shape)} is not broadcastable to x shape {tuple(x.shape)}."
        ) from exc
    try:
        omega_b = torch.broadcast_to(omega, x.shape)  # [..., T]
    except RuntimeError as exc:
        raise ValueError(
            f"omega shape {tuple(omega.shape)} is not broadcastable to x shape {tuple(x.shape)}."
        ) from exc

    out_dtype = torch.result_type(radius, omega)
    out_dtype = torch.promote_types(out_dtype, x.dtype)
    work_dtype = torch.float64 if use_float64 else torch.promote_types(torch.float32, out_dtype)

    if int(x.shape[-1]) == 0:
        empty = torch.empty(x.shape, dtype=out_dtype, device=x.device)  # [..., 0]
        return (empty, empty.clone()) if output_mode == "complex" else empty

    with torch.amp.autocast(device_type=_autocast_device_type(x.device), enabled=False):
        rad_w = radius_b.to(dtype=work_dtype)  # [..., T]
        om_w = omega_b.to(dtype=work_dtype)  # [..., T]
        x_w = x.to(dtype=work_dtype)  # [..., T]

        finite_ok = (
            torch.isfinite(rad_w).all()
            & torch.isfinite(om_w).all()
            & torch.isfinite(x_w).all()
        )
        radius_ok = ((rad_w >= 0.0) & (rad_w < 1.0)).all()
        denom_w = rad_w * torch.sin(om_w)  # [..., T]
        if output_mode == "imag_allpole":
            denom_ok = (denom_w.abs() > min_denom_f).all()
            checks = torch.stack([finite_ok, radius_ok, denom_ok])
            if not bool(checks.all().item()):
                flags = checks.tolist()
                if not flags[0]:
                    raise ValueError(
                        "resonator_pole_scan requires finite radius, omega, and x inputs."
                    )
                if not flags[1]:
                    raise ValueError(
                        "resonator_pole_scan requires pole radius strictly in [0, 1)."
                    )
                raise ValueError(
                    f"resonator_pole_scan(output_mode='imag_allpole') requires "
                    f"|r * sin(omega)| > {min_denom_f:g} everywhere to avoid dividing by zero."
                )
        else:
            checks = torch.stack([finite_ok, radius_ok])
            if not bool(checks.all().item()):
                flags = checks.tolist()
                if not flags[0]:
                    raise ValueError(
                        "resonator_pole_scan requires finite radius, omega, and x inputs."
                    )
                raise ValueError(
                    "resonator_pole_scan requires pole radius strictly in [0, 1)."
                )

        a_re = rad_w * torch.cos(om_w)  # [..., T]
        a_im = denom_w  # [..., T]
        b_re = (1.0 - rad_w) * x_w  # [..., T]
        b_im = torch.zeros_like(b_re)  # [..., T]

        z_re, z_im = blelloch_complex_affine_scan(
            a_re, a_im, b_re, b_im, use_float64=use_float64
        )  # [..., T], [..., T]
        if output_mode == "complex":
            return z_re.to(dtype=out_dtype), z_im.to(dtype=out_dtype)
        if output_mode == "real":
            return z_re.to(dtype=out_dtype)
        out = (z_im / denom_w).to(dtype=out_dtype)
        if not bool(torch.isfinite(out).all().item()):
            raise ValueError(
                f"resonator_pole_scan(output_mode='imag_allpole') overflowed {out_dtype} "
                "after dividing by r * sin(omega); pass a larger min_denom or wider dtype."
            )
        return out
