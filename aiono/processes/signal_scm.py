"""Layer-2 domain-agnostic general PFN prior: ``SignalSCMNode``.

Single universal random-DAG generator over the complete Layer-1 operator basis:
  - Roots (depth 0): ``smooth_gp``, ``arma_sde``, ``jumps``, ``piecewise_step``,
    ``markov_discrete``, ``impulse_events`` (all with analytic unit variance;
    zero whole-window empirical ``std()`` / ``max()`` normalization).
  - Internal DAG operators (depth ``1..D``, strictly causal lagged edges
    ``lag >= 1``): ``identity_mix``, ``multiplicative_mix``, ``phase_mod``
    (``PhaseModulatorOp``, single carrier or harmonic stack with ``float64``
    phase integration), ``resonator`` (``resonator_pole_scan`` with validated
    burn-in against ``r_max``), ``causal_fir`` (``CausalLinearMemoryOp`` with
    ``method="direct"`` and summed ``H >= sum(L_i - 1 + lag_i)`` tracking), and
    ``pointwise_nl`` (``tanh``, ``softplus``, ``sin``, ``bounded_poly``,
    ``rectify``).

Strictly ``saw_text=False``, domain-label-free (``emit_labels=False`` default),
noise-floor-first analytic nominal scaling, ``SuperBatchPool``-sliceable, and
``streaming_ssl`` / ``forecast`` contract-compatible. Supports immutable
JSON-safe ``SignalSCMRecipe`` sampling (``sample_recipe``) and batched GPU
realization drawing (``forward_from_recipe``) for ``PFNEpisodeSampler``.

Lean: ``lean/Aiono/Spectral/RF.lean``, ``lean/Aiono/Causal/Planner.lean``,
and ``lean/Aiono/Scan/Affine.lean``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn.functional as F

from ..core.rng import rng_derive_seed, rng_make_generator
from ..core.types import ChannelContract, LatentState
from ._scan import (
    _autocast_device_type,
    _fp32_no_autocast,
    blelloch_affine_scan,
    parallel_markov_chain,
    resonator_pole_scan,
)
from ._tier1_common import (
    emit_root_outputs,
    next_7_smooth,
    parseval_unit_variance_irfft,
    record_tier1_meta,
    sample_uniform_range,
    validate_range,
    validate_tier1_dims,
    validate_unique_names,
)
from .graph import ProcessGraph, ProcessNode, ProcessState, _derive_host_seed_from_rng
from .spectral import (
    CausalLinearMemoryOp,
    PhaseModulatorOp,
    record_causal_memory_history,
    resonator_burnin_history,
)

if TYPE_CHECKING:
    from ..core.pipeline import SynthPipeline

SignalRootKind = Literal[
    "smooth_gp",
    "arma_sde",
    "jumps",
    "piecewise_step",
    "markov_discrete",
    "impulse_events",
]
SignalOpKind = Literal[
    "identity_mix",
    "multiplicative_mix",
    "phase_mod",
    "resonator",
    "causal_fir",
    "pointwise_nl",
]
SignalNonlinearity = Literal["tanh", "softplus", "sin", "bounded_poly", "rectify"]
SignalContractMode = Literal["streaming_ssl", "forecast"]

SUPPORTED_SIGNAL_ROOTS: tuple[SignalRootKind, ...] = (
    "smooth_gp",
    "arma_sde",
    "jumps",
    "piecewise_step",
    "markov_discrete",
    "impulse_events",
)
SUPPORTED_SIGNAL_OPS: tuple[SignalOpKind, ...] = (
    "identity_mix",
    "multiplicative_mix",
    "phase_mod",
    "resonator",
    "causal_fir",
    "pointwise_nl",
)
SUPPORTED_SIGNAL_NONLINEARITIES: tuple[SignalNonlinearity, ...] = (
    "tanh",
    "softplus",
    "sin",
    "bounded_poly",
    "rectify",
)
SUPPORTED_SIGNAL_PHASE_MODES: tuple[str, ...] = ("single", "harmonic_stack")
SUPPORTED_SIGNAL_CONTRACT_MODES: tuple[SignalContractMode, ...] = ("streaming_ssl", "forecast")

_RECIPE_SCHEMA_VERSION = 1
_TWO_PI: float = 2.0 * math.pi
_DEFAULT_RESONATOR_FREQ_RANGE: tuple[float, float] = (0.04, 0.44)
_DEFAULT_RESONATOR_R_MIN: float = 0.25
_SIGNAL_SCM_NOISE_FLOOR_KEY: str = "signal_scm_noise_floor_std"
_GP_KERNELS: tuple[str, ...] = ("rbf", "matern12", "matern32", "matern52", "periodic")


def _require_int(value: Any, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _require_finite_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__}.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return out


def _single_resonator_inv_rms(
    r_val: float,
    freq_val: float,
    output_mode: Literal["real", "imag_allpole"],
) -> float:
    """Exact closed-form unit-white-noise RMS inverse gain for a static 1-stage resonator.

    Evaluates the infinite-horizon Parseval impulse-response energy in ``O(1)``
    with zero trigonometric division and zero signal dependence:
      - ``"imag_allpole"``: ``(1 - r)(1 + r^2) / ((1 + r)(1 - 2 r^2 cos(2w) + r^4))``
      - ``"real"``: ``(1 - r) / (2(1 + r)) + (1 - r)^2 (1 - r^2 cos(2w)) / (2(1 - 2 r^2 cos(2w) + r^4))``
    """
    r2 = r_val * r_val
    sin_w = math.sin(_TWO_PI * freq_val)
    sin2_w = sin_w * sin_w
    one_minus_r2 = 1.0 - r2
    denom = max(one_minus_r2 * one_minus_r2 + 4.0 * r2 * sin2_w, 1e-30)
    if output_mode == "imag_allpole":
        mean_sq = (1.0 - r_val) * (1.0 + r2) / ((1.0 + r_val) * denom)
    else:
        mean_sq = (
            (1.0 - r_val) / (2.0 * (1.0 + r_val))
            + ((1.0 - r_val) * (1.0 - r_val) * (one_minus_r2 + 2.0 * r2 * sin2_w))
            / (2.0 * denom)
        )
    return 1.0 / math.sqrt(max(mean_sq, 1e-30))


def signal_scm_required_history(
    *,
    depth: int,
    max_fir_taps: int = 9,
    max_lag: int = 4,
    resonator_r_max: float = 0.85,
    resonator_decay_tol: float = 1e-3,
    resonator_output_modes: Sequence[str] = ("imag_allpole", "real"),
    resonator_freq_range: tuple[float, float] = _DEFAULT_RESONATOR_FREQ_RANGE,
    include_resonator: bool = True,
) -> int:
    """Compute worst-case pre-crop history ``H`` required by a ``SignalSCMNode`` DAG.

    Combines the worst-case summed FIR + causal lag memory
    ``depth * ((max_fir_taps - 1) + max_lag)`` with the cascaded resonator decay
    burn-in against ``resonator_r_max`` via :func:`resonator_burnin_history`.
    """
    _require_int(depth, name="depth", minimum=1)
    _require_int(max_fir_taps, name="max_fir_taps", minimum=1)
    _require_int(max_lag, name="max_lag", minimum=1)
    memory_tail = depth * ((max_fir_taps - 1) + max_lag)
    burnin = 0
    if include_resonator:
        f_lo, f_hi = validate_range(
            resonator_freq_range, name="resonator_freq_range", positive=True
        )
        if f_hi >= 0.5:
            raise ValueError(
                f"resonator_freq_range must lie strictly inside (0, 0.5), got {resonator_freq_range}."
            )
        if "imag_allpole" in resonator_output_modes:
            burnin = max(
                burnin,
                resonator_burnin_history(
                    resonator_r_max,
                    resonator_decay_tol,
                    num_stages=depth,
                    topology="cascade",
                    output_mode="imag_allpole",
                    freq_range=(f_lo, f_hi),
                ),
            )
        if "real" in resonator_output_modes:
            burnin = max(
                burnin,
                resonator_burnin_history(
                    resonator_r_max,
                    resonator_decay_tol,
                    num_stages=depth,
                    topology="cascade",
                    output_mode="real",
                    freq_range=(f_lo, f_hi),
                ),
            )
    return memory_tail + burnin


def _freeze_value(value: Any, *, field_name: str) -> Any:
    """Recursively validate JSON-safety and finiteness, returning immutable values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Recipe param {field_name!r} must be finite, got {value!r}.")
        return 0.0 if value == 0.0 else value
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_value(item, field_name=f"{field_name}[{idx}]")
            for idx, item in enumerate(value)
        )
    raise TypeError(
        f"Recipe param {field_name!r} must be JSON-safe primitive/sequence, got {type(value).__name__}."
    )


def _freeze_params(params: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    if not isinstance(params, Mapping):
        raise TypeError(f"Recipe params must be a Mapping, got {type(params).__name__}.")
    items: list[tuple[str, Any]] = []
    for key in sorted(params.keys()):
        if not isinstance(key, str):
            raise TypeError(f"Recipe param keys must be strings, got {type(key).__name__}.")
        items.append((key, _freeze_value(params[key], field_name=key)))
    return tuple(items)


def _thaw_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_thaw_value(item) for item in value]
    return value


def _params_dict(params: tuple[tuple[str, Any], ...]) -> dict[str, Any]:
    return {key: _thaw_value(val) for key, val in params}


def _get_param(params: tuple[tuple[str, Any], ...], key: str) -> Any:
    for k, v in params:
        if k == key:
            return v
    raise KeyError(f"Missing recipe param {key!r}.")


def _canonicalize_params(params: Any, *, context: str) -> tuple[tuple[str, Any], ...]:
    """Validate immutable sorted unique-key ``tuple[(str, val), ...]`` params."""
    if not isinstance(params, tuple):
        raise TypeError(
            f"{context} params must be an immutable tuple of (key, value) pairs, "
            f"got {type(params).__name__}."
        )
    seen: set[str] = set()
    items: list[tuple[str, Any]] = []
    for idx, entry in enumerate(params):
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError(f"{context} params[{idx}] must be a 2-tuple (key, value).")
        key, val = entry
        if not isinstance(key, str):
            raise TypeError(f"{context} param key must be str, got {type(key).__name__}.")
        if key in seen:
            raise ValueError(f"{context} contains duplicate parameter key {key!r}.")
        seen.add(key)
        items.append((key, _freeze_value(val, field_name=f"{context}.{key}")))
    items.sort(key=lambda pair: pair[0])
    return tuple(items)


def _check_exact_param_keys(
    params: tuple[tuple[str, Any], ...],
    expected: frozenset[str],
    *,
    context: str,
) -> None:
    keys = {k for k, _ in params}
    if keys != expected:
        missing = sorted(expected - keys)
        unknown = sorted(keys - expected)
        raise ValueError(
            f"{context} parameter key mismatch: missing={missing}, unknown={unknown}."
        )


def _check_exact_dict_keys(
    data: Any,
    expected: frozenset[str],
    *,
    context: str,
) -> None:
    if not isinstance(data, Mapping):
        raise TypeError(f"{context} expects a Mapping, got {type(data).__name__}.")
    got = set(data.keys())
    if got != expected:
        raise ValueError(
            f"{context} key mismatch: "
            f"missing={sorted(expected - got)}, unknown={sorted(got - expected)}."
        )


def _canonicalize_typed_params(
    params: tuple[tuple[str, Any], ...],
    *,
    float_keys: frozenset[str] = frozenset(),
    float_seq_keys: frozenset[str] = frozenset(),
    context: str,
) -> tuple[tuple[str, Any], ...]:
    """Canonicalize float and float-sequence parameter entries to exact ``float`` (``-0.0 -> 0.0``)."""
    out: list[tuple[str, Any]] = []
    for key, val in params:
        if key in float_keys:
            fv = _require_finite_float(val, name=f"{context}.{key}")
            out.append((key, 0.0 if fv == 0.0 else fv))
        elif key in float_seq_keys:
            if not isinstance(val, tuple):
                raise ValueError(f"{context}.{key} must be a sequence.")
            canon_seq = tuple(
                0.0 if fv == 0.0 else fv
                for fv in (
                    _require_finite_float(item, name=f"{context}.{key}[{idx}]")
                    for idx, item in enumerate(val)
                )
            )
            out.append((key, canon_seq))
        else:
            out.append((key, val))
    return tuple(out)


def _validate_root_spec(kind: SignalRootKind, params: tuple[tuple[str, Any], ...]) -> tuple[tuple[str, Any], ...]:
    if kind == "smooth_gp":
        _check_exact_param_keys(
            params,
            frozenset({"kernel", "lengthscale_frac", "period_frac", "num_harmonics"}),
            context="smooth_gp",
        )
        kernel = _get_param(params, "kernel")
        if kernel not in _GP_KERNELS:
            raise ValueError(f"Unsupported smooth_gp kernel {kernel!r}; allowed={_GP_KERNELS}.")
        ls = _require_finite_float(_get_param(params, "lengthscale_frac"), name="lengthscale_frac")
        pf = _require_finite_float(_get_param(params, "period_frac"), name="period_frac")
        _require_int(_get_param(params, "num_harmonics"), name="num_harmonics", minimum=1)
        if ls <= 0.0 or pf <= 0.0:
            raise ValueError(f"smooth_gp lengthscale_frac and period_frac must be > 0, got {ls}, {pf}.")
        return _canonicalize_typed_params(
            params, float_keys=frozenset({"lengthscale_frac", "period_frac"}), context="smooth_gp"
        )
    elif kind == "arma_sde":
        _check_exact_param_keys(
            params,
            frozenset({"ar_phi", "ar_phi_alt", "ma_theta", "regime_switch_prob"}),
            context="arma_sde",
        )
        ar_phi = _require_finite_float(_get_param(params, "ar_phi"), name="ar_phi")
        ar_alt = _require_finite_float(_get_param(params, "ar_phi_alt"), name="ar_phi_alt")
        _require_finite_float(_get_param(params, "ma_theta"), name="ma_theta")
        sw = _require_finite_float(_get_param(params, "regime_switch_prob"), name="regime_switch_prob")
        if abs(ar_phi) >= 1.0 or abs(ar_alt) >= 1.0:
            raise ValueError(f"arma_sde AR coefficients must lie strictly in (-1, 1), got {ar_phi}, {ar_alt}.")
        if not (0.0 <= sw <= 1.0):
            raise ValueError(f"arma_sde regime_switch_prob must lie in [0, 1], got {sw}.")
        return _canonicalize_typed_params(
            params,
            float_keys=frozenset({"ar_phi", "ar_phi_alt", "ma_theta", "regime_switch_prob"}),
            context="arma_sde",
        )
    elif kind == "jumps":
        _check_exact_param_keys(
            params, frozenset({"ar_phi", "jump_prob", "jump_std"}), context="jumps"
        )
        ar_phi = _require_finite_float(_get_param(params, "ar_phi"), name="ar_phi")
        jp = _require_finite_float(_get_param(params, "jump_prob"), name="jump_prob")
        js = _require_finite_float(_get_param(params, "jump_std"), name="jump_std")
        if abs(ar_phi) >= 1.0 or not (0.0 <= jp <= 1.0) or js < 0.0:
            raise ValueError(f"Invalid jumps params: ar_phi={ar_phi}, jump_prob={jp}, jump_std={js}.")
        return _canonicalize_typed_params(
            params, float_keys=frozenset({"ar_phi", "jump_prob", "jump_std"}), context="jumps"
        )
    elif kind == "piecewise_step":
        _check_exact_param_keys(params, frozenset({"change_prob"}), context="piecewise_step")
        cp = _require_finite_float(_get_param(params, "change_prob"), name="change_prob")
        if not (0.0 <= cp <= 1.0):
            raise ValueError(f"piecewise_step change_prob must lie in [0, 1], got {cp}.")
        return _canonicalize_typed_params(
            params, float_keys=frozenset({"change_prob"}), context="piecewise_step"
        )
    elif kind == "markov_discrete":
        _check_exact_param_keys(
            params, frozenset({"num_states", "transition_probs"}), context="markov_discrete"
        )
        ns = _require_int(_get_param(params, "num_states"), name="num_states", minimum=2)
        flat = _get_param(params, "transition_probs")
        if not isinstance(flat, tuple) or len(flat) != ns * ns:
            raise ValueError(f"markov_discrete transition_probs must have length {ns * ns}.")
        for row in range(ns):
            vals = [
                _require_finite_float(x, name=f"transition_probs[{row}]")
                for x in flat[row * ns : (row + 1) * ns]
            ]
            if any(v < 0.0 for v in vals) or abs(sum(vals) - 1.0) > 1e-4:
                raise ValueError(f"markov_discrete transition_probs row {row} must be a valid distribution.")
        return _canonicalize_typed_params(
            params, float_seq_keys=frozenset({"transition_probs"}), context="markov_discrete"
        )
    elif kind == "impulse_events":
        _check_exact_param_keys(
            params, frozenset({"event_prob", "decay_phi", "bipolar"}), context="impulse_events"
        )
        ep = _require_finite_float(_get_param(params, "event_prob"), name="event_prob")
        dp = _require_finite_float(_get_param(params, "decay_phi"), name="decay_phi")
        bp = _get_param(params, "bipolar")
        if not (0.0 <= ep <= 1.0) or abs(dp) >= 1.0 or not isinstance(bp, bool):
            raise ValueError(f"Invalid impulse_events params: event_prob={ep}, decay_phi={dp}, bipolar={bp!r}.")
        return _canonicalize_typed_params(
            params, float_keys=frozenset({"event_prob", "decay_phi"}), context="impulse_events"
        )
    raise ValueError(f"Unsupported SignalRootSpec kind {kind!r}.")


def _validate_node_spec(op: SignalOpKind, params: tuple[tuple[str, Any], ...]) -> tuple[tuple[str, Any], ...]:
    if op == "identity_mix":
        _check_exact_param_keys(params, frozenset(), context="identity_mix")
        return params
    if op == "multiplicative_mix":
        _check_exact_param_keys(params, frozenset({"mod_depth"}), context="multiplicative_mix")
        md = _require_finite_float(_get_param(params, "mod_depth"), name="mod_depth")
        if md < 0.0:
            raise ValueError(f"multiplicative_mix mod_depth must be >= 0, got {md}.")
        return _canonicalize_typed_params(
            params, float_keys=frozenset({"mod_depth"}), context="multiplicative_mix"
        )
    elif op == "phase_mod":
        _check_exact_param_keys(
            params,
            frozenset(
                {
                    "mod_mode",
                    "num_harmonics",
                    "carrier_freq",
                    "fm_dev",
                    "pm_depth",
                    "am_depth",
                    "harmonic_weights",
                    "use_imag",
                }
            ),
            context="phase_mod",
        )
        pmode = _get_param(params, "mod_mode")
        if pmode not in SUPPORTED_SIGNAL_PHASE_MODES:
            raise ValueError(f"Unsupported phase_mod mod_mode {pmode!r}; allowed={SUPPORTED_SIGNAL_PHASE_MODES}.")
        nh = _require_int(_get_param(params, "num_harmonics"), name="num_harmonics", minimum=1)
        if pmode == "single" and nh != 1:
            raise ValueError(f"phase_mod(mod_mode='single') requires num_harmonics=1, got {nh}.")
        fc = _require_finite_float(_get_param(params, "carrier_freq"), name="carrier_freq")
        fm = _require_finite_float(_get_param(params, "fm_dev"), name="fm_dev")
        _require_finite_float(_get_param(params, "pm_depth"), name="pm_depth")
        _require_finite_float(_get_param(params, "am_depth"), name="am_depth")
        hw = _get_param(params, "harmonic_weights")
        if not isinstance(hw, tuple) or len(hw) != nh:
            raise ValueError(f"phase_mod harmonic_weights must have length num_harmonics={nh}.")
        for idx, w in enumerate(hw):
            _require_finite_float(w, name=f"phase_mod.harmonic_weights[{idx}]")
        if not isinstance(_get_param(params, "use_imag"), bool):
            raise TypeError("phase_mod use_imag must be a bool.")
        if float(nh) * (abs(fc) + abs(fm)) >= 0.5:
            raise ValueError(
                f"phase_mod aliasing violation: num_harmonics * (|carrier_freq| + |fm_dev|) = "
                f"{float(nh) * (abs(fc) + abs(fm)):.4f} >= 0.5."
            )
        return _canonicalize_typed_params(
            params,
            float_keys=frozenset({"carrier_freq", "fm_dev", "pm_depth", "am_depth"}),
            float_seq_keys=frozenset({"harmonic_weights"}),
            context="phase_mod",
        )
    elif op == "resonator":
        _check_exact_param_keys(
            params,
            frozenset({"output_mode", "r_base", "r_mod", "freq_base", "freq_mod", "inv_rms_scale"}),
            context="resonator",
        )
        om = _get_param(params, "output_mode")
        if om not in ("real", "imag_allpole"):
            raise ValueError(f"Unsupported resonator output_mode {om!r}; allowed=('real', 'imag_allpole').")
        rb = _require_finite_float(_get_param(params, "r_base"), name="r_base")
        rm = _require_finite_float(_get_param(params, "r_mod"), name="r_mod")
        fb = _require_finite_float(_get_param(params, "freq_base"), name="freq_base")
        fm = _require_finite_float(_get_param(params, "freq_mod"), name="freq_mod")
        inv = _require_finite_float(_get_param(params, "inv_rms_scale"), name="inv_rms_scale")
        if rm < 0.0 or fm < 0.0 or inv <= 0.0:
            raise ValueError(f"Invalid resonator params: r_mod={rm}, freq_mod={fm}, inv_rms_scale={inv}.")
        if rb - rm < 0.0 or rb + rm >= 1.0:
            raise ValueError(f"Resonator radius range [{rb - rm}, {rb + rm}] must lie in [0, 1).")
        if om == "imag_allpole" and rb - rm <= 0.0:
            raise ValueError(f"imag_allpole resonator requires r_base - r_mod > 0, got {rb - rm}.")
        if fb - fm <= 0.0 or fb + fm >= 0.5:
            raise ValueError(f"Resonator freq range [{fb - fm}, {fb + fm}] must lie in (0, 0.5).")
        return _canonicalize_typed_params(
            params,
            float_keys=frozenset({"r_base", "r_mod", "freq_base", "freq_mod", "inv_rms_scale"}),
            context="resonator",
        )
    elif op == "causal_fir":
        _check_exact_param_keys(params, frozenset({"taps"}), context="causal_fir")
        taps = _get_param(params, "taps")
        if not isinstance(taps, tuple) or len(taps) < 1:
            raise ValueError("causal_fir taps must be a non-empty sequence.")
        for t in taps:
            _require_finite_float(t, name="causal_fir.tap")
        return _canonicalize_typed_params(
            params, float_seq_keys=frozenset({"taps"}), context="causal_fir"
        )
    elif op == "pointwise_nl":
        _check_exact_param_keys(params, frozenset({"nl", "gain"}), context="pointwise_nl")
        nl = _get_param(params, "nl")
        if nl not in SUPPORTED_SIGNAL_NONLINEARITIES:
            raise ValueError(f"Unsupported pointwise_nl {nl!r}; allowed={SUPPORTED_SIGNAL_NONLINEARITIES}.")
        _require_finite_float(_get_param(params, "gain"), name="pointwise_nl.gain")
        return _canonicalize_typed_params(
            params, float_keys=frozenset({"gain"}), context="pointwise_nl"
        )
    raise ValueError(f"Unsupported SignalDAGNodeSpec op {op!r}.")


def _recompute_recipe_budgets(
    *,
    num_roots: int,
    nodes: tuple[SignalDAGNodeSpec, ...],
    readout_nodes: tuple[int, ...],
    exogenous_nodes: tuple[int, ...],
) -> tuple[int, int]:
    """Recompute exact longest-path causal memory and resonator stage depth from topology."""
    path_mem: list[int] = [0 for _ in range(num_roots)]
    path_res: list[int] = [0 for _ in range(num_roots)]
    for node_spec in nodes:
        own_fir_tail = (
            (len(_get_param(node_spec.params, "taps")) - 1) if node_spec.op == "causal_fir" else 0
        )
        own_res = 1 if node_spec.op == "resonator" else 0
        path_mem.append(max(path_mem[e.src] + e.lag for e in node_spec.parents) + own_fir_tail)
        path_res.append(max(path_res[e.src] for e in node_spec.parents) + own_res)
    checked = (*readout_nodes, *exogenous_nodes)
    return max(path_mem[idx] for idx in checked), max(path_res[idx] for idx in checked)


def _recipe_resonator_burnin(recipe: SignalSCMRecipe, *, decay_tol: float) -> int:
    """Compute conservative resonator burn-in requirement directly from a recipe's nodes."""
    if recipe.max_resonator_stages == 0:
        return 0
    r_max = 0.0
    f_lo = 0.5
    f_hi = 0.0
    modes: set[str] = set()
    for node_spec in recipe.nodes:
        if node_spec.op != "resonator":
            continue
        rb = float(_get_param(node_spec.params, "r_base"))
        rm = float(_get_param(node_spec.params, "r_mod"))
        fb = float(_get_param(node_spec.params, "freq_base"))
        fm = float(_get_param(node_spec.params, "freq_mod"))
        modes.add(str(_get_param(node_spec.params, "output_mode")))
        r_max = max(r_max, rb + rm)
        f_lo = min(f_lo, fb - fm)
        f_hi = max(f_hi, fb + fm)
    burnin = 0
    if "imag_allpole" in modes:
        burnin = max(
            burnin,
            resonator_burnin_history(
                r_max,
                decay_tol,
                num_stages=recipe.max_resonator_stages,
                topology="cascade",
                output_mode="imag_allpole",
                freq_range=(f_lo, f_hi),
            ),
        )
    if "real" in modes:
        burnin = max(
            burnin,
            resonator_burnin_history(
                r_max,
                decay_tol,
                num_stages=recipe.max_resonator_stages,
                topology="cascade",
                output_mode="real",
                freq_range=(f_lo, f_hi),
            ),
        )
    return burnin


@dataclass(frozen=True)
class SignalRootSpec:
    """Immutable specification for one layer-0 domain-agnostic root node."""

    kind: SignalRootKind
    params: tuple[tuple[str, Any], ...]

    def __post_init__(self) -> None:
        if self.kind not in SUPPORTED_SIGNAL_ROOTS:
            raise ValueError(f"Unsupported SignalRootSpec kind {self.kind!r}.")
        canon = _canonicalize_params(self.params, context=f"SignalRootSpec[{self.kind}]")
        canon = _validate_root_spec(self.kind, canon)
        object.__setattr__(self, "params", canon)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "params": _params_dict(self.params)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SignalRootSpec:
        _check_exact_dict_keys(
            data, frozenset({"kind", "params"}), context="SignalRootSpec.from_dict"
        )
        kind = data["kind"]
        if kind not in SUPPORTED_SIGNAL_ROOTS:
            raise ValueError(f"Unsupported SignalRootSpec kind {kind!r}.")
        return cls(kind=kind, params=_freeze_params(data["params"]))


@dataclass(frozen=True)
class SignalEdgeSpec:
    """Immutable strictly causal lagged edge ``src -> dst`` with ``lag >= 1``."""

    src: int
    lag: int
    weight: float

    def __post_init__(self) -> None:
        _require_int(self.src, name="SignalEdgeSpec.src", minimum=0)
        _require_int(self.lag, name="SignalEdgeSpec.lag", minimum=1)
        w = _require_finite_float(self.weight, name="SignalEdgeSpec.weight")
        object.__setattr__(self, "weight", 0.0 if w == 0.0 else w)

    def to_dict(self) -> dict[str, Any]:
        return {"src": self.src, "lag": self.lag, "weight": self.weight}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SignalEdgeSpec:
        _check_exact_dict_keys(
            data, frozenset({"src", "lag", "weight"}), context="SignalEdgeSpec.from_dict"
        )
        return cls(src=data["src"], lag=data["lag"], weight=data["weight"])


@dataclass(frozen=True)
class SignalDAGNodeSpec:
    """Immutable specification for one internal DAG node at depth ``1..D``."""

    layer: int
    op: SignalOpKind
    parents: tuple[SignalEdgeSpec, ...]
    params: tuple[tuple[str, Any], ...]

    def __post_init__(self) -> None:
        _require_int(self.layer, name="SignalDAGNodeSpec.layer", minimum=1)
        if self.op not in SUPPORTED_SIGNAL_OPS:
            raise ValueError(f"Unsupported SignalDAGNodeSpec op {self.op!r}.")
        if not isinstance(self.parents, tuple) or not self.parents:
            raise ValueError(
                "SignalDAGNodeSpec.parents must be a non-empty immutable tuple of SignalEdgeSpec."
            )
        if not all(isinstance(edge, SignalEdgeSpec) for edge in self.parents):
            raise TypeError(
                "SignalDAGNodeSpec.parents entries must all be SignalEdgeSpec instances."
            )
        canon = _canonicalize_params(self.params, context=f"SignalDAGNodeSpec[{self.op}]")
        canon = _validate_node_spec(self.op, canon)
        object.__setattr__(self, "params", canon)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "op": self.op,
            "parents": [edge.to_dict() for edge in self.parents],
            "params": _params_dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SignalDAGNodeSpec:
        _check_exact_dict_keys(
            data,
            frozenset({"layer", "op", "parents", "params"}),
            context="SignalDAGNodeSpec.from_dict",
        )
        op = data["op"]
        if op not in SUPPORTED_SIGNAL_OPS:
            raise ValueError(f"Unsupported SignalDAGNodeSpec op {op!r}.")
        layer = _require_int(data["layer"], name="SignalDAGNodeSpec.layer", minimum=1)
        parents_raw = data["parents"]
        if not isinstance(parents_raw, (list, tuple)):
            raise TypeError("SignalDAGNodeSpec.from_dict 'parents' must be a list or tuple.")
        parents = tuple(SignalEdgeSpec.from_dict(item) for item in parents_raw)
        if not parents:
            raise ValueError("SignalDAGNodeSpec requires at least one causal parent edge.")
        return cls(layer=layer, op=op, parents=parents, params=_freeze_params(data["params"]))


@dataclass(frozen=True)
class SignalSCMRecipe:
    """Frozen, JSON-safe, device-independent random DAG recipe for ``SignalSCMNode``."""

    recipe_seed: int
    depth: int
    channels: int
    num_exogenous_covariates: int
    roots: tuple[SignalRootSpec, ...]
    nodes: tuple[SignalDAGNodeSpec, ...]
    readout_nodes: tuple[int, ...]
    readout_snr_db: tuple[float, ...]
    readout_signs: tuple[float, ...]
    exogenous_nodes: tuple[int, ...]
    max_causal_memory_history: int
    max_resonator_stages: int
    schema_version: int = _RECIPE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_int(self.schema_version, name="schema_version", minimum=1)
        if self.schema_version != _RECIPE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported SignalSCMRecipe schema_version={self.schema_version}.")
        _require_int(self.recipe_seed, name="recipe_seed", minimum=0)
        _require_int(self.depth, name="depth", minimum=1)
        _require_int(self.channels, name="channels", minimum=1)
        _require_int(self.num_exogenous_covariates, name="num_exogenous_covariates", minimum=0)
        for seq_name, seq_val in (
            ("roots", self.roots),
            ("nodes", self.nodes),
            ("readout_nodes", self.readout_nodes),
            ("readout_snr_db", self.readout_snr_db),
            ("readout_signs", self.readout_signs),
            ("exogenous_nodes", self.exogenous_nodes),
        ):
            if not isinstance(seq_val, tuple):
                raise TypeError(
                    f"SignalSCMRecipe.{seq_name} must be an immutable tuple, "
                    f"got {type(seq_val).__name__}."
                )
        if not self.roots:
            raise ValueError("SignalSCMRecipe requires at least one root.")
        if not all(isinstance(root, SignalRootSpec) for root in self.roots):
            raise TypeError("SignalSCMRecipe.roots entries must all be SignalRootSpec instances.")
        if not all(isinstance(node, SignalDAGNodeSpec) for node in self.nodes):
            raise TypeError("SignalSCMRecipe.nodes entries must all be SignalDAGNodeSpec instances.")
        if len(self.readout_nodes) != self.channels:
            raise ValueError("readout_nodes length must match channels.")
        if len(self.readout_snr_db) != self.channels:
            raise ValueError("readout_snr_db length must match channels.")
        if len(self.readout_signs) != self.channels:
            raise ValueError("readout_signs length must match channels.")
        if len(self.exogenous_nodes) != self.num_exogenous_covariates:
            raise ValueError("exogenous_nodes length must match num_exogenous_covariates.")
        for idx, val in enumerate(self.readout_nodes):
            _require_int(val, name=f"readout_nodes[{idx}]", minimum=0)
        for idx, val in enumerate(self.exogenous_nodes):
            _require_int(val, name=f"exogenous_nodes[{idx}]", minimum=0)
        canon_snr: list[float] = []
        for idx, val in enumerate(self.readout_snr_db):
            fv = _require_finite_float(val, name=f"readout_snr_db[{idx}]")
            canon_snr.append(0.0 if fv == 0.0 else fv)
        canon_signs: list[float] = []
        for idx, val in enumerate(self.readout_signs):
            fv = _require_finite_float(val, name=f"readout_signs[{idx}]")
            if fv not in (-1.0, 1.0):
                raise ValueError(
                    f"readout_signs[{idx}] must be strictly -1.0 or +1.0, got {val!r}."
                )
            canon_signs.append(fv)
        object.__setattr__(self, "readout_snr_db", tuple(canon_snr))
        object.__setattr__(self, "readout_signs", tuple(canon_signs))
        _require_int(self.max_causal_memory_history, name="max_causal_memory_history", minimum=0)
        _require_int(self.max_resonator_stages, name="max_resonator_stages", minimum=0)
        num_roots = len(self.roots)
        node_layers: list[int] = [0 for _ in range(num_roots)]
        for exo_idx in self.exogenous_nodes:
            if not (0 <= exo_idx < num_roots):
                raise ValueError(
                    f"exogenous_nodes entry {exo_idx} must be a layer-0 root in [0, {num_roots})."
                )
        for offset, node in enumerate(self.nodes):
            node_idx = num_roots + offset
            if not (1 <= node.layer <= self.depth):
                raise ValueError(
                    f"Node {node_idx} layer={node.layer} must lie in [1, depth={self.depth}]."
                )
            for edge in node.parents:
                if edge.src >= node_idx:
                    raise ValueError(
                        f"DAG topological violation: edge {edge.src} -> {node_idx} is not strictly causal."
                    )
                if node_layers[edge.src] >= node.layer:
                    raise ValueError(
                        f"DAG layer violation: edge {edge.src} (layer {node_layers[edge.src]}) -> "
                        f"{node_idx} (layer {node.layer}) must advance strictly forward in layer."
                    )
                if edge.lag < 1:
                    raise ValueError(
                        f"SignalSCMRecipe requires lag >= 1 on every DAG edge, got {edge.lag}."
                    )
            node_layers.append(node.layer)
        total_nodes = num_roots + len(self.nodes)
        exo_set = set(self.exogenous_nodes)
        for r_idx in self.readout_nodes:
            if not (0 <= r_idx < total_nodes):
                raise ValueError(
                    f"readout_nodes entry {r_idx} out of bounds [0, {total_nodes})."
                )
            if r_idx in exo_set:
                raise ValueError(
                    f"Forecast leakage violation: readout_nodes entry {r_idx} duplicates an "
                    "exogenous known_future root."
                )
        true_mem, true_res = _recompute_recipe_budgets(
            num_roots=num_roots,
            nodes=self.nodes,
            readout_nodes=self.readout_nodes,
            exogenous_nodes=self.exogenous_nodes,
        )
        if self.max_causal_memory_history != true_mem:
            raise ValueError(
                f"SignalSCMRecipe max_causal_memory_history={self.max_causal_memory_history} "
                f"does not match topology-derived requirement {true_mem}."
            )
        if self.max_resonator_stages != true_res:
            raise ValueError(
                f"SignalSCMRecipe max_resonator_stages={self.max_resonator_stages} "
                f"does not match topology-derived requirement {true_res}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "recipe_seed": self.recipe_seed,
            "depth": self.depth,
            "channels": self.channels,
            "num_exogenous_covariates": self.num_exogenous_covariates,
            "roots": [r.to_dict() for r in self.roots],
            "nodes": [n.to_dict() for n in self.nodes],
            "readout_nodes": list(self.readout_nodes),
            "readout_snr_db": list(self.readout_snr_db),
            "readout_signs": list(self.readout_signs),
            "exogenous_nodes": list(self.exogenous_nodes),
            "max_causal_memory_history": self.max_causal_memory_history,
            "max_resonator_stages": self.max_resonator_stages,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SignalSCMRecipe:
        expected_keys = frozenset(
            {
                "schema_version",
                "recipe_seed",
                "depth",
                "channels",
                "num_exogenous_covariates",
                "roots",
                "nodes",
                "readout_nodes",
                "readout_snr_db",
                "readout_signs",
                "exogenous_nodes",
                "max_causal_memory_history",
                "max_resonator_stages",
            }
        )
        _check_exact_dict_keys(data, expected_keys, context="SignalSCMRecipe.from_dict")
        readout_raw = data["readout_nodes"]
        exo_raw = data["exogenous_nodes"]
        snr_raw = data["readout_snr_db"]
        signs_raw = data["readout_signs"]
        if not all(isinstance(s, (list, tuple)) for s in (readout_raw, exo_raw, snr_raw, signs_raw)):
            raise TypeError("SignalSCMRecipe sequence fields must be lists or tuples.")
        return cls(
            schema_version=data["schema_version"],
            recipe_seed=data["recipe_seed"],
            depth=data["depth"],
            channels=data["channels"],
            num_exogenous_covariates=data["num_exogenous_covariates"],
            roots=tuple(SignalRootSpec.from_dict(r) for r in data["roots"]),
            nodes=tuple(SignalDAGNodeSpec.from_dict(n) for n in data["nodes"]),
            readout_nodes=tuple(
                _require_int(x, name=f"readout_nodes[{i}]", minimum=0)
                for i, x in enumerate(readout_raw)
            ),
            readout_snr_db=tuple(
                _require_finite_float(x, name=f"readout_snr_db[{i}]")
                for i, x in enumerate(snr_raw)
            ),
            readout_signs=tuple(
                _require_finite_float(x, name=f"readout_signs[{i}]")
                for i, x in enumerate(signs_raw)
            ),
            exogenous_nodes=tuple(
                _require_int(x, name=f"exogenous_nodes[{i}]", minimum=0)
                for i, x in enumerate(exo_raw)
            ),
            max_causal_memory_history=_require_int(
                data["max_causal_memory_history"], name="max_causal_memory_history", minimum=0
            ),
            max_resonator_stages=_require_int(
                data["max_resonator_stages"], name="max_resonator_stages", minimum=0
            ),
        )

    def fingerprint(self) -> str:
        """Compute canonical SHA-256 hex digest over the serialized recipe."""
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _py_uniform(rng_state: list[int], low: float, high: float) -> float:
    """Deterministic counter-based host scalar draw in ``[low, high]`` (zero GPU sync)."""
    if low == high:
        return low
    seed, step = rng_state[0], rng_state[1]
    rng_state[1] = step + 1
    derived = rng_derive_seed(seed, 0, step)
    unit = float(derived >> 10) / float(1 << 53)
    return low + (high - low) * unit


def _py_randint(rng_state: list[int], low: int, high_inclusive: int) -> int:
    if low == high_inclusive:
        return low
    seed, step = rng_state[0], rng_state[1]
    rng_state[1] = step + 1
    derived = rng_derive_seed(seed, 1, step)
    return low + (derived % (high_inclusive - low + 1))


def _py_choice(rng_state: list[int], seq: Sequence[Any]) -> Any:
    return seq[_py_randint(rng_state, 0, len(seq) - 1)]


def _apply_pointwise_nl(x: torch.Tensor, nl: str, gain: float) -> torch.Tensor:
    """Apply smooth/bounded strictly causal pointwise nonlinearity (zero overflow)."""
    gx = x * gain
    if nl == "tanh":
        return torch.tanh(gx)
    if nl == "softplus":
        # C^inf bounded softplus centered at 0 (never overflows even under deep composition).
        soft_x = 3.0 * torch.tanh(gx / 3.0)
        return 0.8 * (F.softplus(soft_x) - math.log(2.0))
    if nl == "sin":
        return torch.sin(gx)
    if nl == "bounded_poly":
        u = torch.tanh(gx)
        return 1.25 * (u - 0.5 * u.square() + 0.25 * u.pow(3))
    if nl == "rectify":
        soft_x = 3.0 * torch.tanh(gx / 3.0)
        return F.relu(soft_x) - 0.4
    raise ValueError(f"Unsupported SignalSCM nonlinearity {nl!r}.")


def _causal_lag_shift(signal: torch.Tensor, lag: int) -> torch.Tensor:
    """Shift ``[B, T]`` strictly right by ``lag >= 1`` samples with leading zeros."""
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
        raise ValueError(f"_causal_lag_shift requires integer lag >= 1, got {lag!r}.")
    seq_len = int(signal.shape[-1])
    if lag >= seq_len:
        return torch.zeros_like(signal)
    return F.pad(signal[:, :-lag], (lag, 0))


def _sample_root_gp(
    params: tuple[tuple[str, Any], ...],
    *,
    batch_size: int,
    total_len: int,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Generate unit-variance oversampled spectral GP root ``[B, H + L]``."""
    kernel = str(_get_param(params, "kernel"))
    ls_frac = float(_get_param(params, "lengthscale_frac"))
    lengthscale = max(1.5, ls_frac * float(total_len))
    if kernel == "periodic":
        period_frac = float(_get_param(params, "period_frac"))
        num_harmonics = int(_get_param(params, "num_harmonics"))
        eff_period = max(4.0, period_frac * float(total_len))
        freq0 = 1.0 / eff_period
        if float(num_harmonics) * freq0 >= 0.5:
            raise ValueError(
                f"Periodic GP aliasing violation at total_len={total_len}: "
                f"num_harmonics ({num_harmonics}) / period ({eff_period:.2f}) >= 0.5."
            )
        # Random-phase harmonic sum in float64 with analytic unit variance 1/sqrt(num_harmonics/2).
        with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
            t_idx = torch.arange(total_len, device=device, dtype=torch.float64)[None, None, :]  # [1, 1, T]
            harm_idx = torch.arange(1, num_harmonics + 1, device=device, dtype=torch.float64)[None, :, None]  # [1, K, 1]
            phase0 = sample_uniform_range(
                (0.0, _TWO_PI),
                (batch_size, num_harmonics, 1),
                rng=rng,
                device=device,
                dtype=torch.float64,
            )
            weights = torch.exp(-0.35 * (harm_idx - 1.0))  # [1, K, 1]
            # Normalize analytic harmonic variance: E[sum (w_k cos)^2] = 0.5 * sum(w_k^2).
            norm = torch.sqrt((0.5 * weights.square().sum(dim=1, keepdim=True)).clamp(min=1e-24))
            phase = torch.remainder(_TWO_PI * (harm_idx * freq0) * t_idx + phase0, _TWO_PI)
            out = (weights / norm * torch.cos(phase)).sum(dim=1)  # [B, T]
            return out.to(dtype=torch.float32)

    fft_len = next_7_smooth(max(2 * total_len, 64))
    num_freqs = fft_len // 2 + 1
    freqs = torch.arange(num_freqs, device=device, dtype=torch.float64) / float(fft_len)  # [F]
    two_pi_f = _TWO_PI * freqs
    # Shift log-PSD in float64 so peak nonzero bin = 1.0 before float32 Parseval normalization;
    # prevents large lengthscale_frac from underflowing the entire non-DC spectrum to zero.
    if kernel == "rbf":
        log_psd = -0.5 * (two_pi_f * lengthscale).square()
    elif kernel == "matern12":
        log_psd = -torch.log1p((two_pi_f * lengthscale).square())
    elif kernel == "matern32":
        scale = math.sqrt(3.0)
        log_psd = -2.0 * torch.log1p((two_pi_f * lengthscale / scale).square())
    elif kernel == "matern52":
        scale = math.sqrt(5.0)
        log_psd = -3.0 * torch.log1p((two_pi_f * lengthscale / scale).square())
    else:
        raise ValueError(f"Unsupported smooth_gp kernel {kernel!r}; allowed={_GP_KERNELS}.")
    log_rest = log_psd[1:]
    max_log = float(log_rest.max().item())
    if math.isfinite(max_log):
        psd = torch.zeros(num_freqs, device=device, dtype=torch.float64)
        psd[1:] = torch.exp(log_rest - max_log)
    else:
        psd = torch.zeros(num_freqs, device=device, dtype=torch.float64)
        if num_freqs > 1:
            psd[1] = 1.0
    full = parseval_unit_variance_irfft(
        psd[None, :].expand(batch_size, num_freqs),
        fft_len,
        rng=rng,
        device=device,
    )  # [B, fft_len]
    return full[:, :total_len].to(dtype=torch.float32)


def _sample_root_signal(
    spec: SignalRootSpec,
    *,
    batch_size: int,
    total_len: int,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Draw one layer-0 root ``float32[B, H + L]`` (analytic unit variance under uniform occupancy for ``markov_discrete`` and ``event_prob > 0`` for ``impulse_events``)."""
    kind = spec.kind
    params = spec.params

    if kind == "smooth_gp":
        return _sample_root_gp(
            params, batch_size=batch_size, total_len=total_len, rng=rng, device=device
        )

    if kind == "arma_sde":
        ar_phi = float(_get_param(params, "ar_phi"))
        ma_theta = float(_get_param(params, "ma_theta"))
        switch_prob = float(_get_param(params, "regime_switch_prob"))
        ar_phi_alt = float(_get_param(params, "ar_phi_alt"))
        if switch_prob > 0.0:
            p_stay = 1.0 - switch_prob
            trans = torch.tensor(
                [[p_stay, switch_prob], [switch_prob, p_stay]],
                device=device,
                dtype=torch.float32,
            )[None, :, :].expand(batch_size, 2, 2)
            init_s = torch.randint(0, 2, (batch_size,), generator=rng, device=device, dtype=torch.int64)
            regimes = parallel_markov_chain(trans, init_s, total_len, rng=rng)  # [B, T]
            phi_t = torch.where(
                regimes == 0,
                torch.full((batch_size, total_len), ar_phi, device=device, dtype=torch.float64),
                torch.full((batch_size, total_len), ar_phi_alt, device=device, dtype=torch.float64),
            )
        else:
            phi_t = torch.full((batch_size, total_len), ar_phi, device=device, dtype=torch.float64)
        eps = torch.randn((batch_size, total_len), generator=rng, device=device, dtype=torch.float64)
        y_m1 = torch.randn((batch_size,), generator=rng, device=device, dtype=torch.float64)
        # Cancellation-free (1 - phi^2) = (1 - phi)(1 + phi) in float64 with no distorting variance clamp.
        one_minus_phi2 = ((1.0 - phi_t) * (1.0 + phi_t)).clamp(min=0.0)
        b_t = torch.sqrt(one_minus_phi2) * eps
        # Exact unit-variance AR(1) state for all t >= 0 (including under switching phi_t).
        y_ar = blelloch_affine_scan(phi_t, b_t, y0=y_m1, use_float64=True)
        if ma_theta == 0.0:
            return y_ar.to(dtype=torch.float32)
        # Exact Var(y_t + theta * y_{t-1}) = (1 + theta*phi_t)^2 + theta^2*(1 - phi_t^2).
        # Factor out max(1, |ma_theta|) and use hypot in float64 for exact unit variance across all finite theta and |phi| < 1.
        y_prev = torch.cat([y_m1[:, None], y_ar[:, :-1]], dim=-1)
        scale_ma = max(1.0, abs(ma_theta))
        inv_s = 1.0 / scale_ma
        t_s = ma_theta * inv_s
        ma_norm_s = torch.hypot(inv_s + t_s * phi_t, t_s * torch.sqrt(one_minus_phi2))
        return ((inv_s * y_ar + t_s * y_prev) / ma_norm_s).to(dtype=torch.float32)

    if kind == "jumps":
        ar_phi = float(_get_param(params, "ar_phi"))
        jump_prob = float(_get_param(params, "jump_prob"))
        jump_std = float(_get_param(params, "jump_std"))
        eps = torch.randn((batch_size, total_len), generator=rng, device=device, dtype=torch.float32)
        has_jump = (
            torch.rand((batch_size, total_len), generator=rng, device=device, dtype=torch.float32)
            < jump_prob
        ).to(dtype=torch.float32)
        jump_mag = (
            torch.randn((batch_size, total_len), generator=rng, device=device, dtype=torch.float32)
            * jump_std
        )
        innov_std = math.sqrt(1.0 + jump_prob * jump_std * jump_std)
        scale = math.sqrt(max(1e-6, 1.0 - ar_phi * ar_phi)) / innov_std
        a_t = torch.full((batch_size, total_len), ar_phi, device=device, dtype=torch.float32)
        b_t = (eps + has_jump * jump_mag) * scale
        y0 = torch.randn((batch_size,), generator=rng, device=device, dtype=torch.float32)
        return blelloch_affine_scan(a_t, b_t, y0=y0, use_float64=False)

    if kind == "piecewise_step":
        change_prob = float(_get_param(params, "change_prob"))
        is_cp = (
            torch.rand((batch_size, total_len), generator=rng, device=device, dtype=torch.float32)
            < change_prob
        )
        # First sample uses y0 directly so t=0 always starts at an independent N(0, 1) level.
        is_cp[:, 0] = False
        levels = torch.randn((batch_size, total_len), generator=rng, device=device, dtype=torch.float32)
        a_t = torch.where(is_cp, torch.zeros_like(levels), torch.ones_like(levels))
        b_t = torch.where(is_cp, levels, torch.zeros_like(levels))
        y0 = torch.randn((batch_size,), generator=rng, device=device, dtype=torch.float32)
        return blelloch_affine_scan(a_t, b_t, y0=y0, use_float64=True)

    if kind == "markov_discrete":
        num_states = int(_get_param(params, "num_states"))
        flat_trans = _get_param(params, "transition_probs")
        trans = torch.tensor(flat_trans, device=device, dtype=torch.float32).reshape(
            1, num_states, num_states
        ).expand(batch_size, num_states, num_states)
        init_s = torch.randint(
            0, num_states, (batch_size,), generator=rng, device=device, dtype=torch.int64
        )
        states = parallel_markov_chain(trans, init_s, total_len, rng=rng)  # [B, T]
        raw_levels = torch.linspace(-1.0, 1.0, num_states, device=device, dtype=torch.float32)
        centered = raw_levels - raw_levels.mean()
        rms = torch.sqrt(centered.square().mean().clamp(min=1e-12))
        norm_levels = centered / rms
        return norm_levels[states]

    if kind == "impulse_events":
        event_prob = float(_get_param(params, "event_prob"))
        decay_phi = float(_get_param(params, "decay_phi"))
        bipolar = bool(_get_param(params, "bipolar"))
        fired = (
            torch.rand((batch_size, total_len), generator=rng, device=device, dtype=torch.float32)
            < event_prob
        ).to(dtype=torch.float32)
        if bipolar:
            signs = (
                torch.randint(0, 2, (batch_size, total_len), generator=rng, device=device)
                .to(dtype=torch.float32)
                * 2.0
                - 1.0
            )
            imp = fired * signs
            var_imp = max(event_prob, 1e-6)
        else:
            imp = fired - event_prob
            var_imp = max(event_prob * (1.0 - event_prob), 1e-6)
        scale = math.sqrt(max(1e-6, 1.0 - decay_phi * decay_phi) / var_imp)
        a_t = torch.full((batch_size, total_len), decay_phi, device=device, dtype=torch.float32)
        return blelloch_affine_scan(a_t, imp * scale, use_float64=False)

    raise ValueError(f"Unsupported SignalSCM root kind {kind!r}.")


class SignalSCMNode(ProcessNode):
    """Universal Layer-2 domain-agnostic random-DAG generator over Layer-1 primitives.

    Emits real-valued ``latent: float32[B, C_total, H + L]`` (where
    ``C_total = channels + num_exogenous_covariates``), a valid
    ``ChannelContract`` for either ``"streaming_ssl"`` (zero ``known_future_mask``)
    or ``"forecast"`` (sampled ``origin`` in visible ``[0, L)`` with optional
    in-degree-0 exogenous root covariates marked ``known_future_mask=True``), and
    ``SuperBatchPool``-sliceable ``tier1_params[node_name]``.

    All scaling is strictly noise-floor-first and analytic (zero whole-window
    empirical ``std()`` / ``max()`` normalization, zero future-to-past leakage).
    Strictly ``saw_text=False`` and domain-label-free (``emit_labels=False``).

    Lean: ``lean/Aiono/Spectral/RF.lean`` (``signalDAG_multiParent_strict_prefix_invariance``,
    ``signalDAG_depth_strict_prefix_invariance``, ``arma11_unit_var_exact``),
    ``lean/Aiono/Causal/Planner.lean``, and ``lean/Aiono/Scan/Affine.lean``.
    Note: ``impulse_events`` roots start at zero and reach stationary unit variance
    after initial transient; ``exogenous_nodes`` are in-degree-0 layer-0 roots
    (they may act as exogenous decoys when unsampled by internal DAG edges).
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int,
        channels: int = 4,
        depth: int = 3,
        roots_range: tuple[int, int] = (2, 4),
        nodes_per_layer_range: tuple[int, int] = (2, 4),
        max_parents: int = 3,
        max_lag: int = 4,
        max_fir_taps: int = 9,
        root_kinds: Sequence[str] = SUPPORTED_SIGNAL_ROOTS,
        op_kinds: Sequence[str] = SUPPORTED_SIGNAL_OPS,
        nonlinearities: Sequence[str] = SUPPORTED_SIGNAL_NONLINEARITIES,
        phase_modes: Sequence[str] = SUPPORTED_SIGNAL_PHASE_MODES,
        resonator_r_range: tuple[float, float] = (0.35, 0.85),
        resonator_freq_range: tuple[float, float] = _DEFAULT_RESONATOR_FREQ_RANGE,
        resonator_output_modes: Sequence[str] = ("imag_allpole", "real"),
        resonator_decay_tol: float = 1e-3,
        snr_db_range: tuple[float, float] = (0.0, 20.0),
        noise_floor_std_range: tuple[float, float] = (0.05, 0.25),
        contract_mode: SignalContractMode = "streaming_ssl",
        num_exogenous_covariates: int = 0,
        origin_frac_range: tuple[float, float] = (0.35, 0.75),
        rows_per_recipe: int = 8,
        emit_labels: bool = False,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "SignalSCMNode",
    ) -> None:
        super().__init__()
        if not isinstance(node_name, str) or not node_name:
            raise ValueError(f"node_name must be a non-empty string, got {node_name!r}.")
        _require_int(channels, name="channels", minimum=1)
        _require_int(num_exogenous_covariates, name="num_exogenous_covariates", minimum=0)
        if contract_mode not in SUPPORTED_SIGNAL_CONTRACT_MODES:
            raise ValueError(
                f"contract_mode must be one of {SUPPORTED_SIGNAL_CONTRACT_MODES}, "
                f"got {contract_mode!r}."
            )
        if contract_mode == "streaming_ssl" and num_exogenous_covariates > 0:
            raise ValueError(
                "SignalSCMNode(contract_mode='streaming_ssl') forbids num_exogenous_covariates > 0 "
                "(zero known_future_mask required in streaming mode)."
            )
        if contract_mode == "forecast" and seq_len < 2:
            raise ValueError(
                f"SignalSCMNode(contract_mode='forecast') requires seq_len >= 2 so horizon >= 1, got {seq_len}."
            )
        total_channels = channels + num_exogenous_covariates
        self.total_len = validate_tier1_dims(
            seq_len=seq_len, history_len=history_len, channels=total_channels
        )
        self.seq_len = seq_len
        self.history_len = history_len
        self.channels = channels
        self.num_exogenous_covariates = num_exogenous_covariates
        self.total_channels = total_channels
        self.depth = _require_int(depth, name="depth", minimum=1)
        self.max_parents = _require_int(max_parents, name="max_parents", minimum=1)
        self.max_lag = _require_int(max_lag, name="max_lag", minimum=1)
        self.max_fir_taps = _require_int(max_fir_taps, name="max_fir_taps", minimum=2)
        self.rows_per_recipe = _require_int(rows_per_recipe, name="rows_per_recipe", minimum=1)

        r_lo, r_hi = roots_range
        _require_int(r_lo, name="roots_range[0]", minimum=1)
        _require_int(r_hi, name="roots_range[1]", minimum=r_lo)
        if r_lo < num_exogenous_covariates:
            raise ValueError(
                f"roots_range[0]={r_lo} must be >= num_exogenous_covariates={num_exogenous_covariates}."
            )
        self.roots_range = (r_lo, r_hi)

        n_lo, n_hi = nodes_per_layer_range
        _require_int(n_lo, name="nodes_per_layer_range[0]", minimum=1)
        _require_int(n_hi, name="nodes_per_layer_range[1]", minimum=n_lo)
        self.nodes_per_layer_range = (n_lo, n_hi)

        self.root_kinds = tuple(root_kinds)
        self.op_kinds = tuple(op_kinds)
        self.nonlinearities = tuple(nonlinearities)
        self.phase_modes = tuple(phase_modes)
        self.resonator_output_modes = tuple(resonator_output_modes)
        validate_unique_names(
            self.root_kinds, allowed=SUPPORTED_SIGNAL_ROOTS, context="SignalSCMNode.root_kinds"
        )
        validate_unique_names(
            self.op_kinds, allowed=SUPPORTED_SIGNAL_OPS, context="SignalSCMNode.op_kinds"
        )
        validate_unique_names(
            self.nonlinearities,
            allowed=SUPPORTED_SIGNAL_NONLINEARITIES,
            context="SignalSCMNode.nonlinearities",
        )
        validate_unique_names(
            self.phase_modes,
            allowed=SUPPORTED_SIGNAL_PHASE_MODES,
            context="SignalSCMNode.phase_modes",
        )
        validate_unique_names(
            self.resonator_output_modes,
            allowed=("imag_allpole", "real"),
            context="SignalSCMNode.resonator_output_modes",
        )

        rr_lo, rr_hi = validate_range(
            resonator_r_range, name="resonator_r_range", positive=True
        )
        if rr_hi >= 1.0:
            raise ValueError(f"resonator_r_range high must be < 1.0, got {resonator_r_range}.")
        if "imag_allpole" in self.resonator_output_modes and rr_lo < _DEFAULT_RESONATOR_R_MIN:
            raise ValueError(
                f"resonator_r_range low must be >= {_DEFAULT_RESONATOR_R_MIN} when "
                f"output_mode='imag_allpole' is enabled, got {resonator_r_range}."
            )
        self.resonator_r_range = (rr_lo, rr_hi)

        rf_lo, rf_hi = validate_range(
            resonator_freq_range, name="resonator_freq_range", positive=True
        )
        if rf_lo < 0.03 or rf_hi > 0.45:
            raise ValueError(
                f"resonator_freq_range must lie in [0.03, 0.45], got {resonator_freq_range}."
            )
        self.resonator_freq_range = (rf_lo, rf_hi)

        self.resonator_decay_tol = _require_finite_float(
            resonator_decay_tol, name="resonator_decay_tol"
        )
        if not (0.0 < self.resonator_decay_tol < 1.0):
            raise ValueError(
                f"resonator_decay_tol must lie strictly in (0, 1), got {resonator_decay_tol}."
            )

        self.snr_db_range = validate_range(snr_db_range, name="snr_db_range")
        max_gain_f64 = math.pow(10.0, self.snr_db_range[1] / 20.0) if self.snr_db_range[1] < 308.0 else float("inf")
        min_gain_f64 = math.pow(10.0, self.snr_db_range[0] / 20.0) if self.snr_db_range[0] > -308.0 else 0.0
        f32_max = torch.finfo(torch.float32).max
        if not math.isfinite(max_gain_f64) or max_gain_f64 > f32_max * 1e-4 or min_gain_f64 <= 0.0:
            raise ValueError(
                f"snr_db_range={self.snr_db_range} produces unrepresentable float32 amplitude gains "
                f"(keep roughly within [-120, 120] dB)."
            )
        self.noise_floor_std_range = validate_range(
            noise_floor_std_range, name="noise_floor_std_range", positive=True
        )
        f32_tiny = float(torch.finfo(torch.float32).tiny)
        if self.noise_floor_std_range[0] < f32_tiny or self.noise_floor_std_range[1] > f32_max * 1e-3:
            raise ValueError(
                f"noise_floor_std_range={self.noise_floor_std_range} is unrepresentable in normal float32."
            )
        if (
            self.noise_floor_std_range[0] * min_gain_f64 < f32_tiny
            or self.noise_floor_std_range[1] * max(1.0, max_gain_f64) > f32_max * 1e-3
        ):
            raise ValueError(
                f"noise_floor_std_range={self.noise_floor_std_range} combined with "
                f"snr_db_range={self.snr_db_range} risks float32 overflow/underflow."
            )
        of_lo, of_hi = validate_range(
            origin_frac_range, name="origin_frac_range", positive=True
        )
        if of_hi >= 1.0:
            raise ValueError(
                f"origin_frac_range must lie strictly inside (0, 1), got {origin_frac_range}."
            )
        self.origin_frac_range = (of_lo, of_hi)
        self.contract_mode = contract_mode
        if not isinstance(emit_labels, bool):
            raise TypeError(f"emit_labels must be a bool, got {type(emit_labels).__name__}.")
        self.emit_labels = emit_labels
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

        # Fail fast if history_len cannot cover worst-case summed FIR + lag + resonator burn-in.
        self.required_history_len = signal_scm_required_history(
            depth=self.depth,
            max_fir_taps=self.max_fir_taps if "causal_fir" in self.op_kinds else 1,
            max_lag=self.max_lag,
            resonator_r_max=self.resonator_r_range[1],
            resonator_decay_tol=self.resonator_decay_tol,
            resonator_output_modes=self.resonator_output_modes,
            resonator_freq_range=self.resonator_freq_range,
            include_resonator=("resonator" in self.op_kinds),
        )
        if self.history_len < self.required_history_len:
            raise ValueError(
                f"SignalSCMNode history_len={self.history_len} is insufficient for worst-case "
                f"summed DAG causal memory + resonator burn-in H_req={self.required_history_len}."
            )

        self._fir_op = CausalLinearMemoryOp(method="direct")
        self._phase_single = PhaseModulatorOp(mode="single")
        self._phase_harm_cache: dict[int, PhaseModulatorOp] = {}

    def _get_harm_op(self, num_harmonics: int) -> PhaseModulatorOp:
        op = self._phase_harm_cache.get(num_harmonics)
        if op is None:
            op = PhaseModulatorOp(mode="harmonic_stack", num_harmonics=num_harmonics)
            self._phase_harm_cache[num_harmonics] = op
        return op

    def sample_recipe(
        self,
        *,
        recipe_seed: int,
    ) -> SignalSCMRecipe:
        """Deterministically sample a fixed DAG topology + operator recipe from ``recipe_seed``."""
        _require_int(recipe_seed, name="recipe_seed", minimum=0)
        rs = [recipe_seed, 0]

        num_roots = _py_randint(rs, self.roots_range[0], self.roots_range[1])
        roots: list[SignalRootSpec] = []
        for _ in range(num_roots):
            kind: SignalRootKind = _py_choice(rs, self.root_kinds)
            if kind == "smooth_gp":
                kernel = str(_py_choice(rs, _GP_KERNELS))
                period_frac = _py_uniform(rs, 0.04, 0.25)
                max_gp_harm = max(
                    1, min(6, int(math.floor(0.46 * max(4.0, period_frac * float(self.total_len)))))
                )
                r_params: dict[str, Any] = {
                    "kernel": kernel,
                    "lengthscale_frac": _py_uniform(rs, 0.015, 0.14),
                    "period_frac": period_frac,
                    "num_harmonics": _py_randint(rs, 1, max_gp_harm),
                }
            elif kind == "arma_sde":
                ar_phi = _py_uniform(rs, 0.25, 0.92)
                use_switch = _py_uniform(rs, 0.0, 1.0) < 0.35
                r_params = {
                    "ar_phi": ar_phi,
                    "ma_theta": _py_uniform(rs, -0.6, 0.6),
                    "regime_switch_prob": _py_uniform(rs, 0.005, 0.04) if use_switch else 0.0,
                    "ar_phi_alt": _py_uniform(rs, -0.6, 0.85),
                }
            elif kind == "jumps":
                r_params = {
                    "ar_phi": _py_uniform(rs, 0.3, 0.92),
                    "jump_prob": _py_uniform(rs, 0.005, 0.05),
                    "jump_std": _py_uniform(rs, 1.5, 4.5),
                }
            elif kind == "piecewise_step":
                r_params = {"change_prob": _py_uniform(rs, 0.005, 0.04)}
            elif kind == "markov_discrete":
                num_states = _py_randint(rs, 2, 6)
                stay = _py_uniform(rs, 0.70, 0.96)
                off = (1.0 - stay) / float(num_states - 1)
                mat: list[float] = []
                for row in range(num_states):
                    for col in range(num_states):
                        mat.append(stay if row == col else off)
                r_params = {"num_states": num_states, "transition_probs": mat}
            else:
                r_params = {
                    "event_prob": _py_uniform(rs, 0.01, 0.08),
                    "decay_phi": _py_uniform(rs, 0.0, 0.85),
                    "bipolar": _py_uniform(rs, 0.0, 1.0) < 0.5,
                }
            roots.append(SignalRootSpec(kind=kind, params=_freeze_params(r_params)))

        nodes: list[SignalDAGNodeSpec] = []
        layer_indices: list[list[int]] = [list(range(num_roots))]
        path_mem: list[int] = [0 for _ in range(num_roots)]
        path_res: list[int] = [0 for _ in range(num_roots)]

        for layer in range(1, self.depth + 1):
            n_layer = _py_randint(rs, self.nodes_per_layer_range[0], self.nodes_per_layer_range[1])
            cur_layer_ids: list[int] = []
            # All strictly earlier nodes are eligible parents (strictly acyclic by construction).
            eligible = [idx for grp in layer_indices for idx in grp]
            for _ in range(n_layer):
                op: SignalOpKind = _py_choice(rs, self.op_kinds)
                k_p = min(len(eligible), _py_randint(rs, 1, self.max_parents))
                # Fisher-Yates partial pick without replacement.
                pool = list(eligible)
                chosen: list[int] = []
                for _ in range(k_p):
                    pick_pos = _py_randint(rs, 0, len(pool) - 1)
                    chosen.append(pool.pop(pick_pos))
                chosen.sort()
                raw_w = [_py_uniform(rs, -1.0, 1.0) for _ in chosen]
                norm_w = math.sqrt(sum(w * w for w in raw_w))
                if norm_w < 1e-6:
                    raw_w = [1.0 for _ in chosen]
                    norm_w = math.sqrt(float(len(chosen)))
                edges = tuple(
                    SignalEdgeSpec(
                        src=src_idx,
                        lag=_py_randint(rs, 1, self.max_lag),
                        weight=w / norm_w,
                    )
                    for src_idx, w in zip(chosen, raw_w, strict=True)
                )

                own_fir_tail = 0
                own_res = 0
                if op == "identity_mix":
                    n_params: dict[str, Any] = {}
                elif op == "multiplicative_mix":
                    n_params = {"mod_depth": _py_uniform(rs, 0.4, 1.0)}
                elif op == "phase_mod":
                    pmode = str(_py_choice(rs, self.phase_modes))
                    if pmode == "harmonic_stack":
                        # Sample fc + fm_dev strictly below 0.23 so at least 2 harmonics fit below Nyquist.
                        fc = _py_uniform(rs, 0.03, 0.16)
                        fm_dev = _py_uniform(rs, 0.0, min(0.06, 0.22 - fc))
                        nyq_harm_cap = int(math.floor(0.46 / max(fc + fm_dev, 1e-6)))
                        n_harm = _py_randint(rs, 2, min(7, nyq_harm_cap))
                    else:
                        fc = _py_uniform(rs, 0.03, 0.22)
                        fm_dev = _py_uniform(rs, 0.0, min(0.08, 0.42 - fc))
                        n_harm = 1
                    raw_hw = [1.0 / float(h + 1) * _py_uniform(rs, 0.5, 1.5) for h in range(n_harm)]
                    hw_norm = math.sqrt(sum(w * w for w in raw_hw))
                    n_params = {
                        "mod_mode": pmode,
                        "num_harmonics": n_harm,
                        "carrier_freq": fc,
                        "fm_dev": fm_dev,
                        "pm_depth": _py_uniform(rs, 0.0, 1.5),
                        "am_depth": _py_uniform(rs, 0.0, 0.6),
                        "harmonic_weights": [w / hw_norm for w in raw_hw],
                        "use_imag": _py_uniform(rs, 0.0, 1.0) < 0.5,
                    }
                elif op == "resonator":
                    out_mode = str(_py_choice(rs, self.resonator_output_modes))
                    r_lo, r_hi = self.resonator_r_range
                    f_lo, f_hi = self.resonator_freq_range
                    r_base = _py_uniform(rs, r_lo, r_hi)
                    f_base = _py_uniform(rs, f_lo, f_hi)
                    r_max_mod = min(r_base - r_lo, r_hi - r_base)
                    f_max_mod = min(f_base - f_lo, f_hi - f_base)
                    inv_rms = _single_resonator_inv_rms(
                        r_base,
                        f_base,
                        "imag_allpole" if out_mode == "imag_allpole" else "real",
                    )
                    n_params = {
                        "r_base": r_base,
                        "r_mod": _py_uniform(rs, 0.0, r_max_mod),
                        "freq_base": f_base,
                        "freq_mod": _py_uniform(rs, 0.0, f_max_mod),
                        "output_mode": out_mode,
                        "inv_rms_scale": inv_rms,
                    }
                    own_res = 1
                elif op == "causal_fir":
                    n_taps = _py_randint(rs, 2, self.max_fir_taps)
                    # Decaying random FIR taps normalized analytically to unit L2 norm.
                    decay = _py_uniform(rs, 0.55, 0.95)
                    raw_t = [
                        _py_uniform(rs, -1.0, 1.0) * (decay ** idx)
                        for idx in range(n_taps)
                    ]
                    t_norm = math.sqrt(sum(t * t for t in raw_t))
                    if t_norm < 1e-6:
                        raw_t[0] = 1.0
                        t_norm = 1.0
                    n_params = {"taps": [t / t_norm for t in raw_t]}
                    own_fir_tail = n_taps - 1
                else:
                    n_params = {
                        "nl": str(_py_choice(rs, self.nonlinearities)),
                        "gain": _py_uniform(rs, 0.6, 2.4),
                    }

                node_id = num_roots + len(nodes)
                nodes.append(
                    SignalDAGNodeSpec(
                        layer=layer,
                        op=op,
                        parents=edges,
                        params=_freeze_params(n_params),
                    )
                )
                cur_layer_ids.append(node_id)
                node_mem = max(path_mem[e.src] + e.lag for e in edges) + own_fir_tail
                node_res = max(path_res[e.src] for e in edges) + own_res
                path_mem.append(node_mem)
                path_res.append(node_res)
            layer_indices.append(cur_layer_ids)

        # Prefer deepest layer nodes as outputs; NEVER fall back to layer-0 roots (prevents exogenous leakage).
        deep_pool = list(layer_indices[-1])
        all_nonroot = [idx for grp in layer_indices[1:] for idx in grp]
        readout_candidates = deep_pool if len(deep_pool) >= self.channels else all_nonroot
        readouts: list[int] = []
        pool_copy = list(readout_candidates)
        for _ in range(self.channels):
            if not pool_copy:
                pool_copy = list(readout_candidates)
            pick = _py_randint(rs, 0, len(pool_copy) - 1)
            readouts.append(pool_copy.pop(pick))

        snr_db = tuple(
            _py_uniform(rs, self.snr_db_range[0], self.snr_db_range[1])
            for _ in range(self.channels)
        )
        signs = tuple(-1.0 if _py_uniform(rs, 0.0, 1.0) < 0.5 else 1.0 for _ in range(self.channels))

        # Exogenous covariates are strictly layer-0 roots (in-degree 0, zero feedback).
        exo_nodes: tuple[int, ...] = tuple(range(self.num_exogenous_covariates))
        max_mem = max(path_mem[idx] for idx in (*readouts, *exo_nodes))
        max_res = max(path_res[idx] for idx in (*readouts, *exo_nodes))

        return SignalSCMRecipe(
            recipe_seed=recipe_seed,
            depth=self.depth,
            channels=self.channels,
            num_exogenous_covariates=self.num_exogenous_covariates,
            roots=tuple(roots),
            nodes=tuple(nodes),
            readout_nodes=tuple(readouts),
            readout_snr_db=snr_db,
            readout_signs=signs,
            exogenous_nodes=exo_nodes,
            max_causal_memory_history=max_mem,
            max_resonator_stages=max_res,
        )

    def _eval_dag(
        self,
        recipe: SignalSCMRecipe,
        root_signals: list[torch.Tensor],
        *,
        rng: torch.Generator,
        device: torch.device,
        random_phase: bool,
    ) -> list[torch.Tensor]:
        """Evaluate all internal DAG nodes strictly causally from ``root_signals``."""
        if len(root_signals) != len(recipe.roots):
            raise ValueError(
                f"Expected {len(recipe.roots)} root tensors, got {len(root_signals)}."
            )
        node_vals: list[torch.Tensor] = list(root_signals)
        batch_size, total_len = root_signals[0].shape

        for node_spec in recipe.nodes:
            lagged = [_causal_lag_shift(node_vals[e.src], e.lag) for e in node_spec.parents]
            mixed = torch.zeros((batch_size, total_len), device=device, dtype=torch.float32)
            for edge, sig in zip(node_spec.parents, lagged, strict=True):
                mixed = mixed + float(edge.weight) * sig

            op = node_spec.op
            params = node_spec.params
            if op == "identity_mix":
                out = mixed
            elif op == "multiplicative_mix":
                mod_depth = float(_get_param(params, "mod_depth"))
                if len(lagged) >= 2:
                    out = lagged[0] * (1.0 + mod_depth * torch.tanh(lagged[1]))
                    if len(lagged) > 2:
                        rest_w = 1.0 / math.sqrt(float(len(lagged) - 1))
                        out = out * rest_w + sum(
                            float(e.weight) * s
                            for e, s in zip(node_spec.parents[2:], lagged[2:], strict=True)
                        )
                else:
                    out = lagged[0] * (0.5 + 0.5 * mod_depth * torch.tanh(lagged[0]))
            elif op == "phase_mod":
                pmode = str(_get_param(params, "mod_mode"))
                fc = float(_get_param(params, "carrier_freq"))
                fm_dev = float(_get_param(params, "fm_dev"))
                pm_depth = float(_get_param(params, "pm_depth"))
                am_depth = float(_get_param(params, "am_depth"))
                use_imag = bool(_get_param(params, "use_imag"))
                n_harm = int(_get_param(params, "num_harmonics"))
                inst_freq = fc + fm_dev * torch.tanh(mixed)  # [B, T]
                phase_src = lagged[1] if len(lagged) >= 2 else mixed
                amp_src = lagged[2] if len(lagged) >= 3 else mixed
                phase_offset = pm_depth * torch.tanh(phase_src)
                amp = 1.0 + am_depth * torch.tanh(amp_src)
                phase0 = (
                    sample_uniform_range(
                        (0.0, _TWO_PI),
                        (batch_size,),
                        rng=rng,
                        device=device,
                        dtype=torch.float64,
                    )
                    if random_phase
                    else torch.zeros((batch_size,), device=device, dtype=torch.float64)
                )
                if pmode == "harmonic_stack":
                    hw = torch.tensor(
                        list(_get_param(params, "harmonic_weights")),
                        device=device,
                        dtype=torch.float64,
                    )
                    re_out, im_out = self._get_harm_op(n_harm)(
                        inst_freq,
                        phase0=phase0,
                        phase_offset=phase_offset[:, None, :],
                        amp=amp,
                        harmonic_weights=hw,
                        out_dtype=torch.float32,
                    )
                elif pmode == "single":
                    re_out, im_out = self._phase_single(
                        inst_freq,
                        phase0=phase0,
                        phase_offset=phase_offset,
                        amp=amp,
                        out_dtype=torch.float32,
                    )
                else:
                    raise ValueError(f"Unsupported phase_mod mod_mode {pmode!r}.")
                # Analytic factor sqrt(2) scales unit-amplitude sinusoid (power 1/2) to unit variance.
                out = (im_out if use_imag else re_out) * math.sqrt(2.0)
            elif op == "resonator":
                r_base = float(_get_param(params, "r_base"))
                r_mod = float(_get_param(params, "r_mod"))
                f_base = float(_get_param(params, "freq_base"))
                f_mod = float(_get_param(params, "freq_mod"))
                out_mode = str(_get_param(params, "output_mode"))
                if out_mode not in ("real", "imag_allpole"):
                    raise ValueError(f"Unsupported resonator output_mode {out_mode!r}.")
                inv_rms = float(_get_param(params, "inv_rms_scale"))
                ctrl = lagged[1] if len(lagged) >= 2 else mixed
                r_lo, r_hi = self.resonator_r_range
                f_lo, f_hi = self.resonator_freq_range
                if r_base - r_mod < r_lo - 1e-6 or r_base + r_mod > r_hi + 1e-6:
                    raise ValueError(
                        f"Recipe resonator radius [{r_base - r_mod:.4f}, {r_base + r_mod:.4f}] "
                        f"exceeds node resonator_r_range={self.resonator_r_range}."
                    )
                if f_base - f_mod < f_lo - 1e-6 or f_base + f_mod > f_hi + 1e-6:
                    raise ValueError(
                        f"Recipe resonator freq [{f_base - f_mod:.4f}, {f_base + f_mod:.4f}] "
                        f"exceeds node resonator_freq_range={self.resonator_freq_range}."
                    )
                radius = (r_base + r_mod * torch.tanh(ctrl)).clamp(min=r_lo, max=r_hi)
                freq = (f_base + f_mod * torch.tanh(ctrl)).clamp(min=f_lo, max=f_hi)
                omega = _TWO_PI * freq
                res_out = resonator_pole_scan(
                    radius,
                    omega,
                    mixed,
                    output_mode=out_mode,  # type: ignore[arg-type]
                    use_float64=True,
                )
                assert isinstance(res_out, torch.Tensor)
                out = res_out * inv_rms
            elif op == "causal_fir":
                taps = torch.tensor(
                    list(_get_param(params, "taps")),
                    device=device,
                    dtype=torch.float32,
                )
                out = self._fir_op(mixed[:, None, :], taps, use_float64=False).squeeze(1)
            elif op == "pointwise_nl":
                nl = str(_get_param(params, "nl"))
                gain = float(_get_param(params, "gain"))
                out = _apply_pointwise_nl(mixed, nl, gain)
            else:
                raise ValueError(f"Unsupported SignalSCM op {op!r}.")

            node_vals.append(out)

        return node_vals

    def _build_contract(
        self,
        *,
        batch_size: int,
        device: torch.device,
        rng: torch.Generator,
    ) -> ChannelContract:
        total_len = self.total_len
        num_total = self.total_channels
        if self.contract_mode == "streaming_ssl":
            return ChannelContract.default_univariate(
                batch_size=batch_size,
                channels=num_total,
                seq_len=total_len,
                device=device,
            )

        origin_min = max(1, int(math.floor(self.origin_frac_range[0] * self.seq_len)))
        origin_max = min(
            self.seq_len - 1, int(math.ceil(self.origin_frac_range[1] * self.seq_len))
        )
        if origin_max < origin_min:
            origin_min = max(1, min(self.seq_len - 1, self.seq_len // 2))
            origin_max = origin_min
        vis_origin = torch.randint(
            origin_min,
            origin_max + 1,
            (batch_size,),
            generator=rng,
            device=device,
            dtype=torch.int64,
        )  # [B]
        origin = vis_origin + self.history_len  # [B]

        channel_mask = torch.ones((batch_size, num_total), dtype=torch.bool, device=device)
        target_mask = torch.zeros((batch_size, num_total), dtype=torch.bool, device=device)
        target_mask[:, : self.channels] = True
        known_future_mask = torch.zeros((batch_size, num_total), dtype=torch.bool, device=device)
        if self.num_exogenous_covariates > 0:
            known_future_mask[:, self.channels :] = True
        future_cutoff = torch.where(
            known_future_mask,
            torch.full((batch_size, num_total), total_len, dtype=torch.int64, device=device),
            origin[:, None].expand(batch_size, num_total),
        )
        return ChannelContract(
            channel_mask=channel_mask,
            target_mask=target_mask,
            known_future_mask=known_future_mask,
            is_binary=torch.zeros((batch_size, num_total), dtype=torch.bool, device=device),
            obs_mask=torch.ones((batch_size, num_total, total_len), dtype=torch.bool, device=device),
            origin=origin,
            future_cutoff=future_cutoff,
            is_categorical=torch.zeros((batch_size, num_total), dtype=torch.bool, device=device),
        )

    def forward_from_recipe(
        self,
        recipe: SignalSCMRecipe,
        *,
        batch_size: int,
        device: torch.device | str,
        rng: torch.Generator,
        noise_floor_std: torch.Tensor | float | None = None,
        random_phase: bool = True,
        recipe_id: int = 0,
    ) -> LatentState:
        """Draw ``batch_size`` independent GPU realizations from a fixed ``SignalSCMRecipe``."""
        _require_int(batch_size, name="batch_size", minimum=1)
        eff_device = device if isinstance(device, torch.device) else torch.device(device)
        if recipe.channels != self.channels:
            raise ValueError(
                f"Recipe channels={recipe.channels} does not match node channels={self.channels}."
            )
        if recipe.num_exogenous_covariates != self.num_exogenous_covariates:
            raise ValueError(
                f"Recipe num_exogenous_covariates={recipe.num_exogenous_covariates} does not match "
                f"node num_exogenous_covariates={self.num_exogenous_covariates}."
            )
        recipe_burnin = _recipe_resonator_burnin(recipe, decay_tol=self.resonator_decay_tol)
        recipe_req_h = recipe.max_causal_memory_history + recipe_burnin
        if self.history_len < recipe_req_h:
            raise ValueError(
                f"history_len={self.history_len} is insufficient for recipe causal memory + "
                f"resonator burn-in requirement {recipe_req_h} "
                f"(memory={recipe.max_causal_memory_history}, burnin={recipe_burnin})."
            )

        f32_tiny = float(torch.finfo(torch.float32).tiny)
        f32_max = float(torch.finfo(torch.float32).max)
        with torch.amp.autocast(device_type=_autocast_device_type(eff_device), enabled=False):
            if noise_floor_std is None:
                nf_std = sample_uniform_range(
                    self.noise_floor_std_range,
                    (batch_size,),
                    rng=rng,
                    device=eff_device,
                    dtype=torch.float32,
                )
            elif isinstance(noise_floor_std, torch.Tensor):
                if noise_floor_std.is_complex() or not noise_floor_std.is_floating_point():
                    raise TypeError(
                        f"noise_floor_std tensor must be real floating-point, got {noise_floor_std.dtype}."
                    )
                nf_std = noise_floor_std.to(device=eff_device, dtype=torch.float32)
                if nf_std.shape != (batch_size,):
                    raise ValueError(
                        f"noise_floor_std tensor must have shape ({batch_size},), got {tuple(nf_std.shape)}."
                    )
                if not bool(
                    (torch.isfinite(nf_std) & (nf_std >= f32_tiny) & (nf_std <= f32_max * 1e-3))
                    .all()
                    .item()
                ):
                    raise ValueError(
                        "noise_floor_std tensor entries must all be finite and strictly > 0 "
                        "(normal overflow-safe float32)."
                    )
            else:
                nf_val = _require_finite_float(noise_floor_std, name="noise_floor_std")
                if nf_val <= 0.0:
                    raise ValueError(f"noise_floor_std must be > 0, got {nf_val}.")
                if nf_val < f32_tiny or nf_val > f32_max * 1e-3:
                    raise ValueError(
                        f"noise_floor_std={nf_val!r} underflows or overflows normal float32."
                    )
                nf_std = torch.full(
                    (batch_size,), nf_val, device=eff_device, dtype=torch.float32
                )

            root_signals = [
                _sample_root_signal(
                    root_spec,
                    batch_size=batch_size,
                    total_len=self.total_len,
                    rng=rng,
                    device=eff_device,
                )
                for root_spec in recipe.roots
            ]
            node_vals = self._eval_dag(
                recipe,
                root_signals,
                rng=rng,
                device=eff_device,
                random_phase=random_phase,
            )

            # Noise-floor-first analytic nominal scaling: A_c = sigma * 10^(SNR_c / 20).
            snr_vec = torch.tensor(
                list(recipe.readout_snr_db), device=eff_device, dtype=torch.float32
            )  # [C]
            sign_vec = torch.tensor(
                list(recipe.readout_signs), device=eff_device, dtype=torch.float32
            )  # [C]
            amp_gains = nf_std[:, None] * torch.pow(10.0, snr_vec[None, :] / 20.0) * sign_vec[None, :]  # [B, C]
            if not bool(
                (
                    torch.isfinite(amp_gains)
                    & (amp_gains.abs() >= f32_tiny)
                    & (amp_gains.abs() <= f32_max * 1e-3)
                )
                .all()
                .item()
            ):
                raise ValueError(
                    "SignalSCMNode amplitude gain underflows or overflows normal float32; "
                    "check snr_db and noise_floor_std."
                )
            targets = torch.stack(
                [node_vals[idx] for idx in recipe.readout_nodes], dim=1
            )  # [B, C, H + L]
            targets = targets * amp_gains[:, :, None]

            if self.num_exogenous_covariates > 0:
                exo_snr = torch.full(
                    (batch_size, self.num_exogenous_covariates),
                    0.5 * (self.snr_db_range[0] + self.snr_db_range[1]),
                    device=eff_device,
                    dtype=torch.float32,
                )
                exo_gains = nf_std[:, None] * torch.pow(10.0, exo_snr / 20.0)
                if not bool(
                    (
                        torch.isfinite(exo_gains)
                        & (exo_gains.abs() >= f32_tiny)
                        & (exo_gains.abs() <= f32_max * 1e-3)
                    )
                    .all()
                    .item()
                ):
                    raise ValueError(
                        "SignalSCMNode exogenous amplitude gain underflows or overflows normal float32."
                    )
                exos = torch.stack(
                    [node_vals[idx] for idx in recipe.exogenous_nodes], dim=1
                )  # [B, C_exo, H + L]
                latent = torch.cat([targets, exos * exo_gains[:, :, None]], dim=1)
                all_snr = torch.cat([snr_vec[None, :].expand(batch_size, self.channels), exo_snr], dim=1)
            else:
                latent = targets
                all_snr = snr_vec[None, :].expand(batch_size, self.channels)
            if not bool(torch.isfinite(latent).all().item()):
                raise ValueError(
                    "SignalSCMNode produced non-finite latent output; check snr_db/noise_floor_std ranges."
                )

            contract = self._build_contract(
                batch_size=batch_size, device=eff_device, rng=rng
            )

        meta: dict[str, Any] = {
            "process": self.node_name,
            "representation": "signal",
            "_has_disqualifying_role_meta": True,
            "saw_text": False,
            "seq_len": self.seq_len,
            "history_len": self.history_len,
            "contract_mode": self.contract_mode,
        }
        record_causal_memory_history(meta, recipe_req_h + 1)
        meta["tier1_params"] = {
            self.node_name: {
                "representation": "signal",
                _SIGNAL_SCM_NOISE_FLOOR_KEY: nf_std,
                "signal_scm_nominal_snr_db": all_snr.contiguous(),
                "dag_depth": torch.full(
                    (batch_size,), recipe.depth, dtype=torch.int64, device=eff_device
                ),
                "num_dag_nodes": torch.full(
                    (batch_size,),
                    len(recipe.roots) + len(recipe.nodes),
                    dtype=torch.int64,
                    device=eff_device,
                ),
                "recipe_id": torch.full(
                    (batch_size,), recipe_id, dtype=torch.int64, device=eff_device
                ),
                "required_history_len": self.required_history_len,
                "saw_text": False,
            }
        }
        return LatentState(
            centers=torch.empty((batch_size, 0), device=eff_device, dtype=torch.float32),
            latent=latent,
            events=None,
            y={},
            meta=meta,
            contract=contract,
        )

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Sample chunked random DAG recipes across ``[B, C_total, H + L]``."""
        if state.meta.get("_history_cropped") is True:
            raise ValueError(
                "SignalSCMNode must run pre-crop before HistoryCropNode "
                "(detected _history_cropped=True in ProcessState.meta)."
            )
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        base_seed = _derive_host_seed_from_rng(rng, state, salt=7331, device=device)

        chunk_size = min(batch_size, self.rows_per_recipe)
        latents: list[torch.Tensor] = []
        contracts: list[ChannelContract] = []
        nf_chunks: list[torch.Tensor] = []
        snr_chunks: list[torch.Tensor] = []
        depth_chunks: list[torch.Tensor] = []
        num_nodes_chunks: list[torch.Tensor] = []
        recipe_id_chunks: list[torch.Tensor] = []
        max_recipe_req_h = 0

        for chunk_idx, start in enumerate(range(0, batch_size, chunk_size)):
            cur_b = min(chunk_size, batch_size - start)
            r_seed = rng_derive_seed(base_seed, 10, chunk_idx)
            s_seed = rng_derive_seed(base_seed, 20, chunk_idx)
            recipe = self.sample_recipe(recipe_seed=r_seed)
            rec_req_h = recipe.max_causal_memory_history + _recipe_resonator_burnin(
                recipe, decay_tol=self.resonator_decay_tol
            )
            max_recipe_req_h = max(max_recipe_req_h, rec_req_h)
            sub_rng = torch.Generator(device=device).manual_seed(s_seed)
            sub_state = self.forward_from_recipe(
                recipe,
                batch_size=cur_b,
                device=device,
                rng=sub_rng,
                random_phase=True,
                recipe_id=chunk_idx,
            )
            assert sub_state.latent is not None and sub_state.contract is not None
            latents.append(sub_state.latent)
            contracts.append(sub_state.contract)
            t1 = sub_state.meta["tier1_params"][self.node_name]
            nf_chunks.append(t1[_SIGNAL_SCM_NOISE_FLOOR_KEY])
            snr_chunks.append(t1["signal_scm_nominal_snr_db"])
            depth_chunks.append(t1["dag_depth"])
            num_nodes_chunks.append(t1["num_dag_nodes"])
            recipe_id_chunks.append(t1["recipe_id"])

        latent = latents[0] if len(latents) == 1 else torch.cat(latents, dim=0)
        if len(contracts) == 1:
            contract = contracts[0]
        else:
            contract = ChannelContract(
                channel_mask=torch.cat([c.channel_mask for c in contracts], dim=0),
                target_mask=torch.cat([c.target_mask for c in contracts], dim=0),
                known_future_mask=torch.cat([c.known_future_mask for c in contracts], dim=0),
                is_binary=torch.cat([c.is_binary for c in contracts], dim=0),
                obs_mask=torch.cat([c.obs_mask for c in contracts], dim=0),
                origin=torch.cat([c.origin for c in contracts], dim=0),
                future_cutoff=torch.cat([c.future_cutoff for c in contracts], dim=0),
                is_categorical=torch.cat(
                    [c.is_categorical for c in contracts if c.is_categorical is not None], dim=0
                ),
            )

        emit_root_outputs(
            state,
            latent=latent,
            out_key=self.out_key,
            contract_out_key=None,
        )
        if self.contract_out_key is not None:
            state.data[self.contract_out_key] = contract
            from .graph import retire_fq_kf_authority

            retire_fq_kf_authority(state.meta, self.contract_out_key)

        state.meta["representation"] = "signal"
        state.meta["_has_disqualifying_role_meta"] = True
        state.meta["saw_text"] = False
        record_causal_memory_history(state.meta, max_recipe_req_h + 1)
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={
                "representation": "signal",
                _SIGNAL_SCM_NOISE_FLOOR_KEY: torch.cat(nf_chunks, dim=0),
                "signal_scm_nominal_snr_db": torch.cat(snr_chunks, dim=0),
                "dag_depth": torch.cat(depth_chunks, dim=0),
                "num_dag_nodes": torch.cat(num_nodes_chunks, dim=0),
                "recipe_id": torch.cat(recipe_id_chunks, dim=0),
                "required_history_len": self.required_history_len,
                "saw_text": False,
            },
        )
        if self.emit_labels:
            state.y["signal_scm_recipe_id"] = torch.cat(recipe_id_chunks, dim=0)
        return state


def build_foundational_signal_scm_pipeline(
    *,
    seq_len: int = 256,
    history_len: int = 128,
    channels: int = 4,
    depth: int = 3,
    contract_mode: SignalContractMode = "streaming_ssl",
    num_exogenous_covariates: int = 0,
    origin_frac_range: tuple[float, float] = (0.35, 0.75),
    snr_db_range: tuple[float, float] = (0.0, 20.0),
    noise_floor_std_range: tuple[float, float] = (0.05, 0.25),
    colored_noise_prob: float = 0.5,
    artifact_profile: Literal["none", "light", "full"] = "light",
    permute_channels: bool = True,
    rows_per_recipe: int = 8,
    max_fir_taps: int = 9,
    max_lag: int = 4,
    resonator_r_range: tuple[float, float] = (0.35, 0.85),
    resonator_decay_tol: float = 1e-3,
    validate_intermediate_contracts: bool = True,
) -> SynthPipeline:
    """Build foundational ``SignalSCMNode`` pipeline with unified causal channel/artifact views."""
    from ..core.pipeline import SynthPipeline
    from ..views.artifacts import (
        CorrelatedDropoutView,
        PersistentSampleHoldView,
        VariatePermutationView,
    )
    from ..views.base import ViewChain
    from ..views.channel import AcousticChannelView
    from ..views.dense import DenseLatentView
    from ..views.v2_views import CausalTimeWarpView, PatchMaskingView
    from .coupling import HistoryCropNode

    if artifact_profile not in ("none", "light", "full"):
        raise ValueError(
            f"artifact_profile must be 'none', 'light', or 'full', got {artifact_profile!r}."
        )
    node = SignalSCMNode(
        seq_len=seq_len,
        history_len=history_len,
        channels=channels,
        depth=depth,
        roots_range=(max(2, num_exogenous_covariates), max(4, num_exogenous_covariates + 2)),
        max_fir_taps=max_fir_taps,
        max_lag=max_lag,
        resonator_r_range=resonator_r_range,
        resonator_decay_tol=resonator_decay_tol,
        snr_db_range=snr_db_range,
        noise_floor_std_range=noise_floor_std_range,
        contract_mode=contract_mode,
        num_exogenous_covariates=num_exogenous_covariates,
        origin_frac_range=origin_frac_range,
        rows_per_recipe=rows_per_recipe,
        emit_labels=False,
    )
    process = ProcessGraph(
        name=f"FoundationalSignalSCM_{contract_mode}",
        outputs={"latent", "channel_contract"},
        base_meta={
            "seq_len": seq_len,
            "history_len": history_len,
            "channels": channels,
            "num_exogenous_covariates": num_exogenous_covariates,
            "contract_mode": contract_mode,
            "category": "foundational",
            "saw_text": False,
        },
        graph=[node, HistoryCropNode(history_len=history_len)],
        validate_intermediate_contracts=validate_intermediate_contracts,
    )
    steps: list[Any] = [
        DenseLatentView(),
        AcousticChannelView(
            add_awgn=True,
            colored_noise_prob=colored_noise_prob,
            noise_floor_meta_key=_SIGNAL_SCM_NOISE_FLOOR_KEY,
        ),
    ]
    if artifact_profile == "light":
        steps.extend(
            [
                CorrelatedDropoutView(
                    point_dropout_prob=0.05, block_prob=0.15, block_length=min(8, seq_len)
                ),
                PersistentSampleHoldView(hold_prob=0.05),
            ]
        )
    elif artifact_profile == "full":
        steps.extend(
            [
                CausalTimeWarpView(warp_prob=0.20),
                CorrelatedDropoutView(
                    point_dropout_prob=0.08,
                    block_prob=0.25,
                    block_length=min(12, seq_len),
                    outage_prob=0.10,
                    outage_length=min(8, seq_len),
                ),
                PersistentSampleHoldView(hold_prob=0.10),
            ]
        )
        if seq_len >= 16:
            steps.append(
                PatchMaskingView(mask_prob=0.15, patch_size=min(16, seq_len), scope="history")
            )
    if permute_channels and (channels + num_exogenous_covariates) > 1:
        steps.append(VariatePermutationView(share_across_views=True))
    view_chain = ViewChain(
        *steps, validate_intermediate_contracts=validate_intermediate_contracts
    )
    return SynthPipeline(
        process=process,
        views={"clean": view_chain},
        validate_intermediate_contracts=validate_intermediate_contracts,
    )


__all__ = [
    "SUPPORTED_SIGNAL_CONTRACT_MODES",
    "SUPPORTED_SIGNAL_NONLINEARITIES",
    "SUPPORTED_SIGNAL_OPS",
    "SUPPORTED_SIGNAL_PHASE_MODES",
    "SUPPORTED_SIGNAL_ROOTS",
    "SignalContractMode",
    "SignalDAGNodeSpec",
    "SignalEdgeSpec",
    "SignalNonlinearity",
    "SignalOpKind",
    "SignalRootKind",
    "SignalRootSpec",
    "SignalSCMNode",
    "SignalSCMRecipe",
    "build_foundational_signal_scm_pipeline",
    "signal_scm_required_history",
]
