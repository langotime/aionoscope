"""Optional native and protocol-based adapters for external Tier-2 offline builders.

None of these optional packages are core dependencies of ``aiono``. Every
adapter lazy-imports its backend only when invoked and raises an actionable
``ImportError`` when absent.

Adapter contract summary:
    - ``SynForecastRustBuilder`` supports explicit ``backend_mode="auto"|"native"|"shim"``:
      in native mode it dispatches to the real pinned ``Nixtla/synforecast@8e13c9b7``
      APIs (``_lib.batch.generate_multi_batch`` for Hawkes/INAR/ETS, joint
      ``CopulaGenerator.generate(n_series=C)`` for copula, and
      ``GroupPrior(VARXSpec)`` + ``VARXTruth.from_recipe`` for VARX); in shim
      mode it invokes ``generate_family(family, num_trajectories, channels, total_len, seed)``
      and marks opaque legacy VARX payloads honestly with
      ``oracle_capability="opaque_shim"`` and ``oracle_verified=False``.
    - ``SymbolicASTBuilder``, ``DystsBuilder``, and ``FSMBankBuilder`` wrap
      caller-supplied protocol shims (``generate_symbolic_series``,
      ``make_trajectory_batch``, ``generate_metric_bank``) and record
      ``backend_mode="protocol_shim"``.

Reference projects (strictly excluding NX-AI/tirex, continuousintelligence/ci,
CauKerV2, and un-licensed repositories):
    - ``Nixtla/synforecast`` (``8e13c9b7``, Apache-2.0)
    - ``wwhenxuan/S2Generator`` (``e3fc1397``, MIT)
    - ``GilpinLab/dysts`` (Apache-2.0; unpinned)
    - ``langotime/aionoscope-fsm`` (Langotime internal)

Note: ``select_varx_oracle_entry`` and ``evaluate_varx_oracle_forecast``
validate recipe schema integrity (``version=6``, dimensions, finiteness, and
layout completeness), but cannot verify that a caller-supplied shim generated
the shard tensor from that DGP.

Lean: ``lean/Aiono/Causal/VARXOracle.lean``, ``lean/Aiono/Sampling/Controls.lean``.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import torch

from ..core.rng import rng_derive_seed
from .manifest import SUPPORTED_SPLITS, ShardManifest, _stable_str_seed_id, write_shard_bank

ORACLE_CAPABILITY_VERIFIED_VARX = "verified_varx_v1"
ORACLE_CAPABILITY_OPAQUE_SHIM = "opaque_shim"
_EXPECTED_VARX_RECIPE_VERSION = 6


def _require_optional(package_name: str, install_hint: str) -> Any:
    try:
        return importlib.import_module(package_name)
    except ImportError as exc:
        raise ImportError(
            f"Optional offline builder backend {package_name!r} is not installed. "
            f"Install with: {install_hint}"
        ) from exc


def _flatten_assoc(node: ast.AST, op_type: type[ast.operator]) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, op_type):
        return _flatten_assoc(node.left, op_type) + _flatten_assoc(node.right, op_type)
    return [node]


def _rebuild_assoc(terms: list[ast.AST], op_type: type[ast.operator]) -> ast.AST:
    sorted_terms = sorted(terms, key=lambda n: ast.dump(n, include_attributes=False))
    acc = sorted_terms[0]
    for item in sorted_terms[1:]:
        acc = ast.BinOp(left=acc, op=op_type(), right=item)
    return acc


_MAX_FOLDED_EXPONENT = 1 << 53


def _as_positive_int_exponent(node: ast.AST) -> int | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        val = float(node.value)
        if math.isfinite(val) and 1.0 <= val <= float(_MAX_FOLDED_EXPONENT) and val.is_integer():
            return int(val)
    return None


def _is_neg_one_constant(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and float(node.value) == -1.0
    )


def _build_power(base: ast.AST, exponent: int) -> ast.AST:
    if exponent == 1:
        return base
    return ast.BinOp(
        left=base,
        op=ast.Pow(),
        right=ast.Constant(value=float(exponent)),
    )


def _is_one_constant(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and float(node.value) == 1.0
    )


def _fold_mult_factors(factors: list[ast.AST]) -> list[ast.AST]:
    """Collapse repeated multiplicative bases, drop ``1.0``, and reduce ``-1.0`` sign parity."""
    grouped: dict[str, tuple[ast.AST, int]] = {}
    passthrough: list[ast.AST] = []
    neg_one_count = 0
    for factor in factors:
        if _is_one_constant(factor):
            continue
        if _is_neg_one_constant(factor):
            neg_one_count += 1
            continue
        exp_val: int | None = None
        base = factor
        if isinstance(factor, ast.BinOp) and isinstance(factor.op, ast.Pow):
            parsed_exp = _as_positive_int_exponent(factor.right)
            if parsed_exp is not None:
                base = factor.left
                exp_val = parsed_exp
        key = ast.dump(base, include_attributes=False)
        add_exp = 1 if exp_val is None else exp_val
        if key in grouped:
            prev_base, prev_exp = grouped[key]
            if prev_exp + add_exp <= _MAX_FOLDED_EXPONENT:
                grouped[key] = (prev_base, prev_exp + add_exp)
            else:
                passthrough.append(factor)
        else:
            grouped[key] = (base, add_exp)
    folded = [_build_power(base, exp_total) for base, exp_total in grouped.values()]
    folded.extend(passthrough)
    if not folded:
        folded.append(ast.Constant(value=-1.0 if neg_one_count % 2 == 1 else 1.0))
    elif neg_one_count % 2 == 1:
        folded.append(ast.Constant(value=-1.0))
    return folded


def _normalize_ast_node(node: ast.AST) -> ast.AST:
    """Canonicalize algebraic ASTs (assoc+comm ``+``/``*``, ``a-b``, unary ``-``, power folding)."""
    if isinstance(node, ast.Expression):
        return ast.Expression(body=_normalize_ast_node(node.body))
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return ast.Constant(value=float(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _normalize_ast_node(node.operand)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _normalize_ast_node(node.operand)
        if (
            isinstance(inner, ast.Constant)
            and isinstance(inner.value, (int, float))
            and not isinstance(inner.value, bool)
        ):
            return ast.Constant(value=-float(inner.value))
        return _normalize_ast_node(
            ast.BinOp(left=ast.Constant(value=-1.0), op=ast.Mult(), right=inner)
        )
    if isinstance(node, ast.BinOp):
        left = _normalize_ast_node(node.left)
        right = _normalize_ast_node(node.right)
        if isinstance(node.op, ast.Sub):
            neg_right = ast.BinOp(left=ast.Constant(value=-1.0), op=ast.Mult(), right=right)
            return _normalize_ast_node(ast.BinOp(left=left, op=ast.Add(), right=neg_right))
        if isinstance(node.op, ast.Add):
            flat = _flatten_assoc(left, ast.Add) + _flatten_assoc(right, ast.Add)
            return _rebuild_assoc(flat, ast.Add)
        if isinstance(node.op, ast.Mult):
            flat_m = _flatten_assoc(left, ast.Mult) + _flatten_assoc(right, ast.Mult)
            folded_m = _fold_mult_factors(flat_m)
            return _rebuild_assoc(folded_m, ast.Mult)
        if isinstance(node.op, ast.Pow):
            outer_exp = _as_positive_int_exponent(right)
            if outer_exp is not None:
                if outer_exp == 1:
                    return left
                if _is_neg_one_constant(left):
                    return ast.Constant(value=1.0 if outer_exp % 2 == 0 else -1.0)
                if isinstance(left, ast.BinOp) and isinstance(left.op, ast.Pow):
                    inner_exp = _as_positive_int_exponent(left.right)
                    if inner_exp is not None and inner_exp * outer_exp <= _MAX_FOLDED_EXPONENT:
                        return _build_power(left.left, inner_exp * outer_exp)
                if isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mult):
                    distributed = [
                        _normalize_ast_node(
                            ast.BinOp(
                                left=factor,
                                op=ast.Pow(),
                                right=ast.Constant(value=float(outer_exp)),
                            )
                        )
                        for factor in _flatten_assoc(left, ast.Mult)
                    ]
                    return _rebuild_assoc(_fold_mult_factors(distributed), ast.Mult)
            return ast.BinOp(left=left, op=ast.Pow(), right=right)
        return ast.BinOp(left=left, op=node.op, right=right)
    if isinstance(node, ast.UnaryOp):
        return ast.UnaryOp(op=node.op, operand=_normalize_ast_node(node.operand))
    if isinstance(node, ast.Call):
        return ast.Call(
            func=_normalize_ast_node(node.func),
            args=[_normalize_ast_node(a) for a in node.args],
            keywords=[
                ast.keyword(arg=kw.arg, value=_normalize_ast_node(kw.value))
                for kw in sorted(node.keywords, key=lambda k: k.arg or "")
            ],
        )
    return node


def canonicalize_expression(expr: str) -> str:
    """Return a canonical string key for symbolic AST deduplication."""
    cleaned = re.sub(r"\s+", " ", expr.strip())
    if not cleaned:
        raise ValueError("Expression must be a non-empty string.")
    try:
        parsed = ast.parse(cleaned, mode="eval")
        return ast.dump(_normalize_ast_node(parsed), include_attributes=False)
    except SyntaxError:
        return re.sub(r"\s+", "", cleaned)


def _expression_hash(canonical_key: str) -> str:
    return hashlib.sha256(canonical_key.encode("utf-8")).hexdigest()


def _validate_tensor_shape_and_finite(
    data: torch.Tensor, *, num_trajectories: int, channels: int, total_len: int, context: str
) -> torch.Tensor:
    expected = (num_trajectories, channels, total_len)
    if tuple(data.shape) != expected:
        raise ValueError(f"{context} returned shape {tuple(data.shape)}, expected {expected}.")
    if not bool(torch.isfinite(data).all().item()):
        raise ValueError(f"{context} returned non-finite (NaN/Inf) values.")
    return data


def _resolve_mod_attr(mod: Any, attr_name: str, submodule_suffix: str | None = None) -> Any | None:
    """Look up ``attr_name`` on ``mod`` or, for real packages, on ``<mod.__name__>.<suffix>``."""
    direct = getattr(mod, attr_name, None)
    if direct is not None:
        return direct
    if submodule_suffix is not None and hasattr(mod, "__path__") and hasattr(mod, "__name__"):
        try:
            sub = importlib.import_module(f"{mod.__name__}.{submodule_suffix}")
            return getattr(sub, attr_name, None)
        except ImportError:
            return None
    return None


def _default_varx_channel_split(channels: int) -> tuple[int, int, int, int]:
    """Return ``(n_targets, n_shared, n_future, n_past)`` summing to ``channels``."""
    n_targets = max(1, channels // 2)
    n_future = 1 if 2 * n_targets <= channels else 0
    n_shared = channels - n_targets * (1 + n_future)
    n_past = 0
    assert n_targets + n_shared + n_targets * (n_future + n_past) == channels
    return n_targets, n_shared, n_future, n_past


def _dataframe_to_channel_tensor(df: Any, *, channels: int, total_len: int) -> torch.Tensor:
    """Convert a long-format ``unique_id/ds/y`` DataFrame (pandas, polars, or dict) to ``[C, T]``."""
    if hasattr(df, "to_dict"):
        try:
            cols = df.to_dict(as_series=False)  # polars
        except TypeError:
            cols = df.to_dict(orient="list")  # pandas
    elif isinstance(df, Mapping):
        cols = df
    else:
        raise TypeError(f"Unsupported CopulaGenerator output type: {type(df).__name__}.")

    ids = cols["unique_id"]
    vals = cols["y"]
    grouped: dict[Any, list[float]] = {}
    for uid, val in zip(ids, vals, strict=True):
        grouped.setdefault(uid, []).append(float(val))

    def _uid_sort_key(key: Any) -> tuple[int, Any]:
        if isinstance(key, int) and not isinstance(key, bool):
            return (0, key)
        text = str(key)
        if text.isdigit():
            return (0, int(text))
        return (1, text)

    sorted_keys = sorted(grouped.keys(), key=_uid_sort_key)
    if len(sorted_keys) != channels:
        raise ValueError(
            f"CopulaGenerator returned {len(sorted_keys)} series, expected channels={channels}."
        )
    rows: list[list[float]] = []
    for key in sorted_keys:
        seq = grouped[key]
        if len(seq) != total_len:
            raise ValueError(
                f"CopulaGenerator series {key!r} has length {len(seq)}, expected total_len={total_len}."
            )
        rows.append(seq)
    return torch.tensor(rows, dtype=torch.float32)  # [C, T]


def _parse_varx_process_tensors(
    process: Mapping[str, Any], *, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Validate and convert a serialized VARX ``process`` mapping to ``float64`` tensors."""
    if not isinstance(process, Mapping):
        raise ValueError("VARX recipe 'process' must be a mapping.")

    def _to_f64(raw: Any, ndim: int, name: str) -> torch.Tensor:
        try:
            t = torch.as_tensor(raw, dtype=torch.float64, device=device)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"VARX process[{name!r}] cannot be converted to float64: {exc}") from exc
        if t.ndim != ndim or not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"VARX process[{name!r}] must be a finite {ndim}-D array.")
        return t

    required_keys = (
        "lag_matrices",
        "intercept",
        "shared_effects",
        "future_effects",
        "past_effects",
        "exog_persistence",
    )
    missing_keys = [k for k in required_keys if k not in process]
    if missing_keys:
        raise ValueError(f"VARX process missing required keys: {missing_keys}.")

    lag_matrices = _to_f64(process["lag_matrices"], 3, "lag_matrices")  # [p, N, N]
    p, n_targets, n_targets_col = (
        int(lag_matrices.shape[0]),
        int(lag_matrices.shape[1]),
        int(lag_matrices.shape[2]),
    )
    if p < 1 or n_targets < 1 or n_targets != n_targets_col:
        raise ValueError(
            f"VARX lag_matrices must have shape [p>=1, N>=1, N], got {tuple(lag_matrices.shape)}."
        )

    intercept = _to_f64(process["intercept"], 1, "intercept")  # [N]
    if tuple(intercept.shape) != (n_targets,):
        raise ValueError(
            f"VARX intercept shape {tuple(intercept.shape)} != ({n_targets},)."
        )

    raw_shared = process["shared_effects"]
    if raw_shared is None or (isinstance(raw_shared, (list, tuple)) and len(raw_shared) == 0):
        shared_effects = torch.zeros((n_targets, 0), dtype=torch.float64, device=device)
    else:
        shared_effects = _to_f64(raw_shared, 2, "shared_effects")  # [N, S]
        if int(shared_effects.shape[0]) != n_targets:
            raise ValueError(
                f"VARX shared_effects shape {tuple(shared_effects.shape)} inconsistent with N={n_targets}."
            )

    def _effect3(name: str) -> torch.Tensor:
        raw = process[name]
        if raw is None or (isinstance(raw, (list, tuple)) and len(raw) == 0):
            return torch.zeros((0, n_targets, n_targets), dtype=torch.float64, device=device)
        arr = _to_f64(raw, 3, name)
        if tuple(arr.shape[1:]) != (n_targets, n_targets):
            raise ValueError(
                f"VARX {name} shape {tuple(arr.shape)} inconsistent with (*, {n_targets}, {n_targets})."
            )
        return arr

    future_effects = _effect3("future_effects")  # [F, N, N]
    past_effects = _effect3("past_effects")  # [H, N, N]

    raw_persistence = process["exog_persistence"]
    if isinstance(raw_persistence, bool):
        raise ValueError("VARX exog_persistence must be a float in [0.0, 1.0).")
    try:
        persistence = float(raw_persistence)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"VARX exog_persistence must be a float, got {raw_persistence!r}.") from exc
    if not (0.0 <= persistence < 1.0):
        raise ValueError(
            f"VARX exog_persistence must lie in [0.0, 1.0), got {persistence}."
        )
    return lag_matrices, intercept, shared_effects, future_effects, past_effects, persistence


def _validate_varx_layout(
    layout: Any,
    *,
    n_targets: int,
    n_shared: int,
    n_future: int,
    n_past: int,
    expected_channels: int | None = None,
) -> int:
    """Validate VARX channel layout completeness, uniqueness, and strict role consistency."""
    if not isinstance(layout, list) or not layout:
        raise ValueError("VARX recipe 'channels' must be a non-empty list.")
    expected_total = n_targets + n_shared + n_targets * (n_future + n_past)
    if len(layout) != expected_total:
        raise ValueError(
            f"VARX recipe channel layout has {len(layout)} entries, expected {expected_total} "
            f"for N={n_targets}, S={n_shared}, F={n_future}, H={n_past}."
        )
    if expected_channels is not None and expected_total != expected_channels:
        raise ValueError(
            f"VARX process dimensions N={n_targets}, S={n_shared}, F={n_future}, H={n_past} "
            f"imply {expected_total} channels, got C={expected_channels}."
        )

    seen_channels: set[int] = set()
    seen_targets: set[int] = set()
    seen_shared: set[int] = set()
    seen_future: set[tuple[int, int]] = set()
    seen_past: set[tuple[int, int]] = set()
    expected_roles = {"target": "target", "shared": "future", "future": "future", "past": "past"}

    for item in layout:
        if not isinstance(item, Mapping):
            raise ValueError("VARX channel layout entry must be a mapping.")
        ch = item.get("channel")
        if isinstance(ch, bool) or not isinstance(ch, int) or ch < 0 or ch >= expected_total:
            raise ValueError(f"Invalid VARX channel index {ch!r} for C={expected_total}.")
        if ch in seen_channels:
            raise ValueError(f"Duplicate VARX channel index {ch} in recipe layout.")
        seen_channels.add(ch)
        kind = item.get("kind")
        if kind not in expected_roles:
            raise ValueError(f"Unknown VARX channel kind {kind!r}.")
        role = item.get("role")
        if role is not None and role != expected_roles[kind]:
            raise ValueError(
                f"VARX channel {ch} has kind={kind!r} but contradictory role={role!r} "
                f"(expected {expected_roles[kind]!r})."
            )
        if kind == "target":
            s_idx = item.get("series")
            if isinstance(s_idx, bool) or not isinstance(s_idx, int) or not (0 <= s_idx < n_targets):
                raise ValueError(f"Invalid target series index {s_idx!r}.")
            if s_idx in seen_targets:
                raise ValueError(f"Duplicate target series index {s_idx}.")
            seen_targets.add(s_idx)
        elif kind == "shared":
            k_idx = item.get("index")
            if isinstance(k_idx, bool) or not isinstance(k_idx, int) or not (0 <= k_idx < n_shared):
                raise ValueError(f"Invalid shared regressor index {k_idx!r}.")
            if k_idx in seen_shared:
                raise ValueError(f"Duplicate shared regressor index {k_idx}.")
            seen_shared.add(k_idx)
        elif kind == "future":
            s_idx, k_idx = item.get("series"), item.get("index")
            if (
                isinstance(s_idx, bool)
                or not isinstance(s_idx, int)
                or not (0 <= s_idx < n_targets)
                or isinstance(k_idx, bool)
                or not isinstance(k_idx, int)
                or not (0 <= k_idx < n_future)
            ):
                raise ValueError(f"Invalid future regressor coordinates ({s_idx!r}, {k_idx!r}).")
            if (s_idx, k_idx) in seen_future:
                raise ValueError(f"Duplicate future regressor coordinates ({s_idx}, {k_idx}).")
            seen_future.add((s_idx, k_idx))
        else:  # past
            s_idx, k_idx = item.get("series"), item.get("index")
            if (
                isinstance(s_idx, bool)
                or not isinstance(s_idx, int)
                or not (0 <= s_idx < n_targets)
                or isinstance(k_idx, bool)
                or not isinstance(k_idx, int)
                or not (0 <= k_idx < n_past)
            ):
                raise ValueError(f"Invalid past regressor coordinates ({s_idx!r}, {k_idx!r}).")
            if (s_idx, k_idx) in seen_past:
                raise ValueError(f"Duplicate past regressor coordinates ({s_idx}, {k_idx}).")
            seen_past.add((s_idx, k_idx))

    if (
        len(seen_channels) != expected_total
        or len(seen_targets) != n_targets
        or len(seen_shared) != n_shared
        or len(seen_future) != n_targets * n_future
        or len(seen_past) != n_targets * n_past
    ):
        raise ValueError("VARX channel layout does not completely cover all targets and regressors.")
    return expected_total


def _validate_varx_recipe(
    recipe: Any,
    *,
    expected_channels: int | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Strictly validate a VARX recipe matching upstream ``VARXTruth.from_recipe`` invariants."""
    if not isinstance(recipe, Mapping):
        raise ValueError("VARX recipe must be a mapping.")
    if "control" in recipe:
        raise ValueError("Control groups have no single VARX process.")
    if recipe.get("mechanism") != "varx":
        raise ValueError(f"Recipe mechanism must be 'varx', got {recipe.get('mechanism')!r}.")
    if recipe.get("overlays") is not None or "observation" in recipe:
        raise ValueError("Overlaid or observed groups no longer follow the VARX process.")
    if recipe.get("version") != _EXPECTED_VARX_RECIPE_VERSION:
        raise ValueError(
            f"Unsupported VARX recipe version {recipe.get('version')!r}; "
            f"expected {_EXPECTED_VARX_RECIPE_VERSION}."
        )
    if "process" not in recipe or not isinstance(recipe["process"], Mapping):
        raise ValueError("VARX recipe must contain a 'process' mapping.")
    parsed = _parse_varx_process_tensors(
        recipe["process"], device=device if device is not None else torch.device("cpu")
    )
    lag_matrices, _, shared_effects, future_effects, past_effects, _ = parsed
    _validate_varx_layout(
        recipe.get("channels"),
        n_targets=int(lag_matrices.shape[1]),
        n_shared=int(shared_effects.shape[1]),
        n_future=int(future_effects.shape[0]),
        n_past=int(past_effects.shape[0]),
        expected_channels=expected_channels,
    )
    return parsed


def _is_verified_varx_recipe(recipe: Any, *, expected_channels: int | None = None) -> bool:
    try:
        _validate_varx_recipe(recipe, expected_channels=expected_channels)
        return True
    except (ValueError, TypeError):
        return False


def select_varx_oracle_entry(oracle_meta: Mapping[str, Any], row_id: int) -> dict[str, Any]:
    """Select one verified per-row ``VARXTruth`` oracle entry by global ``row_id``."""
    if not isinstance(oracle_meta, Mapping):
        raise ValueError("oracle_meta must be a mapping.")
    if oracle_meta.get("oracle_type") != "VARXTruth":
        raise ValueError(
            f"Expected oracle_type='VARXTruth', got {oracle_meta.get('oracle_type')!r}."
        )
    capability = oracle_meta.get("oracle_capability")
    if oracle_meta.get("oracle_verified") is not True or capability != ORACLE_CAPABILITY_VERIFIED_VARX:
        raise ValueError(
            "Oracle metadata is not a verified VARXTruth oracle "
            f"(oracle_capability={capability!r}, oracle_verified={oracle_meta.get('oracle_verified')!r}). "
            "Opaque shim metadata cannot be used for conditional-mean oracle forecasts."
        )
    payload = oracle_meta.get("payload")
    if not isinstance(payload, Mapping) or not isinstance(payload.get("entries"), list):
        raise ValueError("Verified VARXTruth oracle_meta must contain payload['entries'] list.")
    entries = payload["entries"]
    if isinstance(row_id, bool) or not isinstance(row_id, int) or row_id < 0 or row_id >= len(entries):
        raise IndexError(f"row_id {row_id} out of range [0, {len(entries)}).")
    entry = entries[row_id]
    if not isinstance(entry, Mapping):
        raise ValueError(f"VARX oracle entry {row_id} must be a mapping.")
    if "row_id" not in entry or isinstance(entry["row_id"], bool) or not isinstance(entry["row_id"], int):
        raise ValueError(
            f"VARX oracle entry at index {row_id} must carry an integer row_id, got {entry.get('row_id')!r}."
        )
    if entry["row_id"] != row_id:
        raise ValueError(
            f"VARX oracle entry at index {row_id} has mismatched row_id={entry['row_id']}."
        )
    if entry.get("oracle_verified") is False or (
        entry.get("oracle_capability") == ORACLE_CAPABILITY_OPAQUE_SHIM
    ):
        raise ValueError(f"VARX oracle entry {row_id} is marked unverified.")
    if "recipe" not in entry or not isinstance(entry["recipe"], Mapping):
        raise ValueError(f"VARX oracle entry {row_id} is missing a 'recipe' mapping.")
    _validate_varx_recipe(entry["recipe"])
    return {
        "oracle_capability": ORACLE_CAPABILITY_VERIFIED_VARX,
        "oracle_verified": True,
        "row_id": row_id,
        "recipe": entry["recipe"],
    }


def evaluate_varx_oracle_forecast(
    oracle_entry: Mapping[str, Any],
    series: torch.Tensor,
    *,
    origin: int,
    horizon: int,
) -> torch.Tensor:
    """Compute exact pure-PyTorch ``float64`` VARX conditional-mean oracle forecast ``[h, N]``.

    Matches ``Nixtla/synforecast@8e13c9b7`` ``VARXTruth.forecast_group``:
      - ``state = list(y[origin - p : origin])``
      - ``past_hat = past[origin - 1].clone()``
      - For each step ``s`` in ``0..horizon-1``:
        ``val = intercept + B_shared @ shared[origin + s] + sum_l A_l @ state[-1 - l]``
        ``+ sum_k B_future[k] @ future[origin + s, :, k] + sum_k B_past[k] @ past_hat[:, k]``;
        append ``val`` to ``state`` and decay ``past_hat = past_hat * exog_persistence``.

    Coordinate note:
        ``origin`` is relative to the passed ``series`` tensor ``[C, T]``.
        For a raw un-normalized cropped window starting at ``crop_offset``,
        evaluating at crop-relative ``origin`` matches evaluating the full
        trajectory at ``origin + crop_offset`` whenever ``origin >= lag_order``.
    """
    if not isinstance(oracle_entry, Mapping):
        raise ValueError("oracle_entry must be a mapping.")
    if oracle_entry.get("oracle_verified") is False or (
        oracle_entry.get("oracle_capability") == ORACLE_CAPABILITY_OPAQUE_SHIM
    ):
        raise ValueError(
            "Cannot evaluate VARX oracle forecast on unverified opaque shim metadata."
        )
    recipe = oracle_entry["recipe"] if "recipe" in oracle_entry else oracle_entry
    if not isinstance(series, torch.Tensor) or series.ndim != 2:
        raise ValueError(
            f"series must be a 2-D Tensor [C, T], got {type(series).__name__} "
            f"with shape {getattr(series, 'shape', None)}."
        )
    if series.is_complex() or series.dtype == torch.bool:
        raise ValueError(
            f"series must be a real numeric (floating or integer) tensor, got dtype {series.dtype}."
        )
    if not bool(torch.isfinite(series).all().item()):
        raise ValueError("series contains non-finite (NaN/Inf) values.")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError(f"horizon must be an int >= 1, got {horizon!r}.")

    channels, total_len = int(series.shape[0]), int(series.shape[1])
    lag_matrices, intercept, shared_effects, future_effects, past_effects, persistence = (
        _validate_varx_recipe(recipe, expected_channels=channels, device=series.device)
    )
    lag_order = int(lag_matrices.shape[0])
    n_targets = int(lag_matrices.shape[1])
    n_shared = int(shared_effects.shape[1])
    n_future = int(future_effects.shape[0])
    n_past = int(past_effects.shape[0])

    min_origin = max(1, lag_order)
    if isinstance(origin, bool) or not isinstance(origin, int) or not (min_origin <= origin <= total_len - horizon):
        raise ValueError(
            f"origin ({origin}) must satisfy {min_origin} <= origin <= {total_len - horizon} "
            f"for lag_order={lag_order}, total_len={total_len}, horizon={horizon}."
        )

    layout = recipe["channels"]
    series_f64 = series.to(dtype=torch.float64)  # [C, T]
    y_mat = torch.empty((total_len, n_targets), dtype=torch.float64, device=series.device)
    shared_mat = torch.empty((total_len, n_shared), dtype=torch.float64, device=series.device)
    future_mat = torch.empty(
        (total_len, n_targets, n_future), dtype=torch.float64, device=series.device
    )
    past_mat = torch.empty(
        (total_len, n_targets, n_past), dtype=torch.float64, device=series.device
    )

    for item in layout:
        ch = int(item["channel"])
        kind = item["kind"]
        if kind == "target":
            y_mat[:, int(item["series"])] = series_f64[ch]
        elif kind == "shared":
            shared_mat[:, int(item["index"])] = series_f64[ch]
        elif kind == "future":
            future_mat[:, int(item["series"]), int(item["index"])] = series_f64[ch]
        else:
            past_mat[:, int(item["series"]), int(item["index"])] = series_f64[ch]

    history_state = [y_mat[t] for t in range(origin - lag_order, origin)]
    past_hat = past_mat[origin - 1].clone()  # [N, H]
    out = torch.empty((horizon, n_targets), dtype=torch.float64, device=series.device)
    for step in range(horizon):
        val = intercept.clone()
        if n_shared > 0:
            val = val + shared_effects @ shared_mat[origin + step]
        for lag in range(lag_order):
            val = val + lag_matrices[lag] @ history_state[-1 - lag]
        for k in range(n_future):
            val = val + future_effects[k] @ future_mat[origin + step, :, k]
        for k in range(n_past):
            val = val + past_effects[k] @ past_hat[:, k]
        out[step] = val
        history_state.append(val)
        if n_past > 0:
            past_hat = past_hat * persistence
    return out


class SynForecastRustBuilder:
    """Native + protocol-shim adapter for ``Nixtla/synforecast`` (``8e13c9b7``, Apache-2.0).

    ``backend_mode`` selects dispatch explicitly:
      - ``"auto"`` (default): uses verified per-family native upstream APIs
        when available, otherwise falls back cleanly to the ``generate_family``
        protocol shim.
      - ``"native"``: requires real upstream native symbols for the requested
        family.
      - ``"shim"``: requires ``generate_family(family, num_trajectories, channels, total_len, seed)``.
    """

    SUPPORTED_FAMILIES: tuple[str, ...] = (
        "hawkes_exp",
        "hawkes_power_law",
        "inar",
        "multiplicative_ets",
        "copula",
        "varx",
    )

    def __init__(self, *, module: Any | None = None) -> None:
        self._module = module

    def _get_module(self) -> Any:
        if self._module is not None:
            return self._module
        return _require_optional(
            "synforecast",
            "install Nixtla/synforecast@8e13c9b7 (for native mode) or wrap it with a "
            "shim exposing 'generate_family(family, num_trajectories, channels, total_len, seed)'",
        )

    def _has_native_for_family(self, mod: Any, family: str) -> bool:
        if family == "varx":
            gp = _resolve_mod_attr(mod, "GroupPrior", "groups")
            vs = _resolve_mod_attr(mod, "VARXSpec", "groups")
            vt = _resolve_mod_attr(mod, "VARXTruth", "groups")
            return (
                callable(gp)
                and callable(getattr(gp, "sample", None))
                and callable(vs)
                and vt is not None
                and callable(getattr(vt, "from_recipe", None))
            )
        if family == "copula":
            cop = _resolve_mod_attr(mod, "CopulaGenerator", "generators.copula")
            return callable(cop) and callable(getattr(cop, "generate", None))
        sub_map = {
            "hawkes_exp": ("HawkesProcessGenerator", "generators.hawkes_process"),
            "hawkes_power_law": ("HawkesProcessGenerator", "generators.hawkes_process"),
            "inar": ("INARGenerator", "generators.inar"),
            "multiplicative_ets": ("ETSGenerator", "generators.ets"),
        }
        if family not in sub_map:
            return False
        cls_name, suffix = sub_map[family]
        cls = _resolve_mod_attr(mod, cls_name, suffix)
        if not callable(cls):
            return False
        lib_mod = getattr(mod, "_lib", None)
        batch_mod = getattr(lib_mod, "batch", None) if lib_mod is not None else None
        has_multi_batch = (
            batch_mod is not None
            and callable(getattr(batch_mod, "generate_multi_batch", None))
            and callable(getattr(cls, "_get_batch_params", None))
        )
        has_gen_values = callable(getattr(cls, "generate_values", None))
        return has_multi_batch or has_gen_values

    def _build_native_batch_series(
        self,
        mod: Any,
        *,
        family: str,
        num_trajectories: int,
        channels: int,
        total_len: int,
        split_seed: int,
        n_workers: int,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        import numpy as np

        lib_mod = getattr(mod, "_lib", None)
        batch_mod = getattr(lib_mod, "batch", None) if lib_mod is not None else None
        has_multi_batch = batch_mod is not None and callable(
            getattr(batch_mod, "generate_multi_batch", None)
        )

        # Build one generator instance & spec per trajectory for real parameter diversity.
        gens: list[Any] = []
        specs: list[dict[str, Any]] = []
        row_params: list[dict[str, Any]] = []

        for row_i in range(num_trajectories):
            row_seed = rng_derive_seed(split_seed, row_i)
            np_rng = np.random.default_rng(row_seed)
            if family == "hawkes_exp":
                cls = _resolve_mod_attr(mod, "HawkesProcessGenerator", "generators.hawkes_process")
                mu = float(np_rng.uniform(0.2, 1.2))
                decay = float(np_rng.uniform(0.6, 2.5))
                branching = float(np_rng.uniform(0.1, 0.8))
                alpha = branching * decay
                params = {
                    "row_id": row_i,
                    "kernel": "exponential",
                    "baseline_intensity": mu,
                    "excitation_amplitude": alpha,
                    "decay_rate": decay,
                }
                gen = cls(
                    min_length=total_len,
                    max_length=total_len,
                    freq=1,
                    kernel="exponential",
                    baseline_intensity=mu,
                    excitation_amplitude=alpha,
                    decay_rate=decay,
                    seed=row_seed,
                )
            elif family == "hawkes_power_law":
                cls = _resolve_mod_attr(mod, "HawkesProcessGenerator", "generators.hawkes_process")
                mu = float(np_rng.uniform(0.2, 1.0))
                decay = float(np_rng.uniform(0.6, 2.0))
                exponent = float(np_rng.uniform(1.3, 2.6))
                # Guarantee strictly subcritical branching ratio alpha / (beta * (p - 1)) < 0.8.
                branching = float(np_rng.uniform(0.1, 0.8))
                alpha = branching * decay * (exponent - 1.0)
                params = {
                    "row_id": row_i,
                    "kernel": "power_law",
                    "baseline_intensity": mu,
                    "excitation_amplitude": alpha,
                    "decay_rate": decay,
                    "power_law_exponent": exponent,
                }
                gen = cls(
                    min_length=total_len,
                    max_length=total_len,
                    freq=1,
                    kernel="power_law",
                    baseline_intensity=mu,
                    excitation_amplitude=alpha,
                    decay_rate=decay,
                    power_law_exponent=exponent,
                    seed=row_seed,
                )
            elif family == "inar":
                cls = _resolve_mod_attr(mod, "INARGenerator", "generators.inar")
                alpha_val = float(np_rng.uniform(0.15, 0.8))
                innov_mean = float(np_rng.uniform(1.5, 10.0))
                params = {
                    "row_id": row_i,
                    "p": 1,
                    "alpha": [alpha_val],
                    "innovation_mean": innov_mean,
                }
                gen = cls(
                    min_length=total_len,
                    max_length=total_len,
                    freq=1,
                    p=1,
                    alpha=[alpha_val],
                    innovation_type="poisson",
                    innovation_mean=innov_mean,
                    seed=row_seed,
                )
            elif family == "multiplicative_ets":
                cls = _resolve_mod_attr(mod, "ETSGenerator", "generators.ets")
                period = int(np_rng.choice([4, 6, 7, 12, 24]))
                level = float(np_rng.uniform(20.0, 200.0))
                alpha_s = float(np_rng.uniform(0.1, 0.5))
                gamma_s = float(np_rng.uniform(0.05, 0.25))
                noise_std = float(np_rng.uniform(0.01, 0.08))
                params = {
                    "row_id": row_i,
                    "seasonal_period": period,
                    "level": level,
                    "alpha": alpha_s,
                    "gamma": gamma_s,
                    "noise_std": noise_std,
                }
                gen = cls(
                    min_length=total_len,
                    max_length=total_len,
                    freq=1,
                    error_type="mul",
                    trend_type=None,
                    seasonal_type="mul",
                    seasonal_period=period,
                    level=level,
                    alpha=alpha_s,
                    gamma=gamma_s,
                    noise_std=noise_std,
                    seed=row_seed,
                )
            else:
                raise ValueError(f"Family {family!r} is not a Rust multi-batch generator.")
            gens.append(gen)
            row_params.append(params)

            gen_type = getattr(gen, "_batch_gen_type", None)
            batch_params = gen._get_batch_params() if callable(getattr(gen, "_get_batch_params", None)) else None
            if has_multi_batch and gen_type is not None and batch_params is not None:
                scalar_params, array_params = batch_params
                lengths = np.full(channels, total_len, dtype=np.int32)
                gen_seeds = np_rng.integers(0, 2**63, size=channels, dtype=np.uint64)
                pi_seeds = np_rng.integers(0, 2**63, size=3 * channels, dtype=np.uint64)
                plan = gen._overlay_plan(total_len) if callable(getattr(gen, "_overlay_plan", None)) else None
                if plan is None:
                    overlays_mod = getattr(lib_mod, "overlays", None)
                    if overlays_mod is not None and hasattr(overlays_mod, "OverlayPlan"):
                        plan = overlays_mod.OverlayPlan({"base_weight": 1.0})
                    else:
                        base_mod = _resolve_mod_attr(mod, "base", "base")
                        plan = getattr(base_mod, "_NO_OVERLAYS", None) if base_mod is not None else None
                specs.append(
                    {
                        "gen_type": int(gen_type),
                        "scalar_params": np.asarray(scalar_params, dtype=np.float64),
                        "array_params": [np.asarray(a, dtype=np.float64) for a in array_params],
                        "lengths": lengths,
                        "gen_seeds": gen_seeds,
                        "pi_seeds": pi_seeds,
                        "plan": plan,
                    }
                )

        if specs and len(specs) == num_trajectories:
            grouped = batch_mod.generate_multi_batch(specs, n_workers=max(1, n_workers))
            if len(grouped) != num_trajectories:
                raise ValueError(
                    f"synforecast.generate_multi_batch returned {len(grouped)} groups, "
                    f"expected {num_trajectories} for {family!r}."
                )
            rows = []
            for row_i, gen_results in enumerate(grouped):
                if len(gen_results) != channels:
                    raise ValueError(
                        f"synforecast.generate_multi_batch row {row_i} returned "
                        f"{len(gen_results)} series, expected channels={channels}."
                    )
                rows.append(
                    np.stack([np.asarray(item["values"], dtype=np.float32) for item in gen_results], axis=0)
                )
            return torch.as_tensor(np.stack(rows, axis=0), dtype=torch.float32), row_params

        rows = []
        for row_i, gen in enumerate(gens):
            vals = gen.generate_values(n_series=channels, n_jobs=max(1, n_workers))
            if len(vals) != channels:
                raise ValueError(
                    f"synforecast.generate_values row {row_i} returned {len(vals)} series, "
                    f"expected channels={channels}."
                )
            rows.append(np.stack([np.asarray(v, dtype=np.float32) for v in vals], axis=0))
        return torch.as_tensor(np.stack(rows, axis=0), dtype=torch.float32), row_params

    def _build_native_copula(
        self,
        mod: Any,
        *,
        num_trajectories: int,
        channels: int,
        total_len: int,
        split_seed: int,
    ) -> torch.Tensor:
        cls = _resolve_mod_attr(mod, "CopulaGenerator", "generators.copula")
        rows: list[torch.Tensor] = []
        for row_i in range(num_trajectories):
            row_seed = rng_derive_seed(split_seed, row_i)
            gen = cls(
                min_length=total_len,
                max_length=total_len,
                freq=1,
                copula_type="gaussian",
                seed=row_seed,
            )
            # Single joint call per trajectory preserves cross-channel copula dependence.
            df = gen.generate(n_series=channels)
            rows.append(_dataframe_to_channel_tensor(df, channels=channels, total_len=total_len))
        return torch.stack(rows, dim=0).contiguous()  # [N, C, T]

    def _build_native_varx(
        self,
        mod: Any,
        *,
        num_trajectories: int,
        channels: int,
        total_len: int,
        min_history_len: int,
        split_seed: int,
        n_workers: int,
        varx_kwargs: Mapping[str, Any] | None,
    ) -> tuple[torch.Tensor, dict[str, Any], int | None]:
        import numpy as np

        if total_len < 2:
            raise ValueError(f"VARX requires total_len >= 2, got {total_len}.")
        group_prior_cls = _resolve_mod_attr(mod, "GroupPrior", "groups")
        varx_spec_cls = _resolve_mod_attr(mod, "VARXSpec", "groups")
        varx_truth_cls = _resolve_mod_attr(mod, "VARXTruth", "groups")
        recipe_version = _resolve_mod_attr(mod, "RECIPE_VERSION", "groups.base")

        n_t, n_s, n_f, n_h = _default_varx_channel_split(channels)
        spec_kw: dict[str, Any] = {
            "n_targets": (n_t, n_t),
            "lag_order": 1,
            "n_shared": n_s,
            "n_future": n_f,
            "n_past": n_h,
        }
        if varx_kwargs is not None:
            if not isinstance(varx_kwargs, Mapping):
                raise TypeError("varx_kwargs must be a mapping.")
            spec_kw.update(dict(varx_kwargs))

        nt_range = spec_kw["n_targets"]
        if not isinstance(nt_range, (tuple, list)) or len(nt_range) != 2 or nt_range[0] != nt_range[1]:
            raise ValueError(
                f"varx_kwargs['n_targets'] must be a fixed range (N, N), got {nt_range!r}."
            )
        n_fixed = int(nt_range[0])
        lag_order = int(spec_kw["lag_order"])
        n_sh = int(spec_kw["n_shared"])
        n_fu = int(spec_kw["n_future"])
        n_pa = int(spec_kw["n_past"])
        if n_fixed < 1 or lag_order < 1 or n_sh < 0 or n_fu < 0 or n_pa < 0:
            raise ValueError(
                f"Invalid VARX dimensions: n_targets={n_fixed}, lag_order={lag_order}, "
                f"n_shared={n_sh}, n_future={n_fu}, n_past={n_pa}."
            )
        total_ch = n_fixed + n_sh + n_fixed * (n_fu + n_pa)
        if total_ch != channels:
            raise ValueError(
                f"VARX channel configuration implies {total_ch} channels, expected channels={channels}."
            )
        if min_history_len < lag_order:
            raise ValueError(
                f"VARX requires min_history_len ({min_history_len}) >= lag_order ({lag_order})."
            )
        burn_in = max(32, lag_order + 16)
        spec = varx_spec_cls(**spec_kw)
        prior = group_prior_cls(
            mechanism=spec,
            length=(total_len, total_len),
            freq=1,
            burn_in=burn_in,
            overlays=None,
        )
        batch = prior.sample(
            n_groups=num_trajectories,
            seed=split_seed,
            n_jobs=max(1, n_workers),
            recipes=True,
        )
        groups = list(batch.groups) if hasattr(batch, "groups") else list(batch)
        if len(groups) != num_trajectories:
            raise ValueError(
                f"GroupPrior.sample returned {len(groups)} groups, expected {num_trajectories}."
            )
        rows: list[torch.Tensor] = []
        entries: list[dict[str, Any]] = []
        for row_i, grp in enumerate(groups):
            # Validate every recipe via BOTH upstream VARXTruth.from_recipe and shared validator.
            varx_truth_cls.from_recipe(grp.recipe)
            _validate_varx_recipe(grp.recipe, expected_channels=channels)
            arr = np.asarray(grp.values, dtype=np.float32)
            rows.append(torch.as_tensor(arr, dtype=torch.float32))
            entries.append({"row_id": row_i, "recipe": grp.recipe})

        data = torch.stack(rows, dim=0).contiguous()  # [N, C, T]
        oracle_payload: dict[str, Any] = {
            "oracle_type": "VARXTruth",
            "oracle_capability": ORACLE_CAPABILITY_VERIFIED_VARX,
            "oracle_verified": True,
            "recipe_version": recipe_version,
            "payload": {"entries": entries},
        }
        return data, oracle_payload, recipe_version

    def build_bank(
        self,
        output_dir: str | Path,
        *,
        family: str,
        split: str = "train",
        num_trajectories: int = 256,
        channels: int = 4,
        total_len: int = 576,
        min_history_len: int = 64,
        master_seed: int = 42,
        shard_size: int = 256,
        backend_mode: Literal["auto", "native", "shim"] = "auto",
        n_workers: int = 1,
        varx_kwargs: Mapping[str, Any] | None = None,
        commit_sha: str = "8e13c9b7",
        overwrite: bool = False,
    ) -> ShardManifest:
        """Invoke native ``synforecast`` or protocol shim and persist a verified shard bank."""
        if family not in self.SUPPORTED_FAMILIES:
            raise ValueError(
                f"Unsupported synforecast family {family!r}; allowed={self.SUPPORTED_FAMILIES}."
            )
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
        if backend_mode not in ("auto", "native", "shim"):
            raise ValueError(
                f"Unsupported backend_mode {backend_mode!r}; allowed=('auto', 'native', 'shim')."
            )
        if n_workers < 1:
            raise ValueError(f"n_workers must be >= 1, got {n_workers}.")

        mod = self._get_module()
        split_seed = rng_derive_seed(master_seed, _stable_str_seed_id("synforecast", family, split))

        has_shim = hasattr(mod, "generate_family")
        if backend_mode == "shim":
            if not has_shim:
                raise AttributeError(
                    "Supplied 'synforecast' backend does not expose shim method 'generate_family'."
                )
            resolved_mode = "protocol_shim"
        else:
            has_native = self._has_native_for_family(mod, family)
            if backend_mode == "native":
                if not has_native:
                    raise AttributeError(
                        f"Supplied 'synforecast' backend does not expose complete native APIs for family={family!r}."
                    )
                resolved_mode = "native"
            elif has_native:
                resolved_mode = "native"
            elif has_shim:
                resolved_mode = "protocol_shim"
            else:
                raise AttributeError(
                    f"Supplied 'synforecast' backend exposes neither complete native APIs for {family!r} "
                    "nor shim method 'generate_family'."
                )

        if varx_kwargs is not None and (family != "varx" or resolved_mode != "native"):
            raise ValueError(
                "varx_kwargs is only supported when family='varx' and resolved backend_mode='native'."
            )

        recipe_version: int | None = None
        oracle_payload: dict[str, Any] | None = None
        extra_companion_json: dict[str, Any] | None = None
        if resolved_mode == "native":
            if family == "varx":
                raw_data, oracle_payload, recipe_version = self._build_native_varx(
                    mod,
                    num_trajectories=num_trajectories,
                    channels=channels,
                    total_len=total_len,
                    min_history_len=min_history_len,
                    split_seed=split_seed,
                    n_workers=n_workers,
                    varx_kwargs=varx_kwargs,
                )
                has_oracle = True
            elif family == "copula":
                raw_data = self._build_native_copula(
                    mod,
                    num_trajectories=num_trajectories,
                    channels=channels,
                    total_len=total_len,
                    split_seed=split_seed,
                )
                has_oracle = False
            else:
                raw_data, row_params = self._build_native_batch_series(
                    mod,
                    family=family,
                    num_trajectories=num_trajectories,
                    channels=channels,
                    total_len=total_len,
                    split_seed=split_seed,
                    n_workers=n_workers,
                )
                extra_companion_json = {"synforecast_params": row_params}
                has_oracle = False
            gen_version = str(getattr(mod, "__version__", "8e13c9b7"))
        else:
            result = mod.generate_family(
                family=family,
                num_trajectories=num_trajectories,
                channels=channels,
                total_len=total_len,
                seed=split_seed,
            )
            if isinstance(result, tuple) and len(result) == 2:
                raw_data, oracle_meta = result
            else:
                raw_data, oracle_meta = result, None
            if family == "varx":
                if not isinstance(oracle_meta, Mapping) or not oracle_meta:
                    raise ValueError(
                        "SynForecastRustBuilder(family='varx') requires a non-empty oracle_meta "
                        "mapping carrying VARXTruth parameters."
                    )
            has_oracle = isinstance(oracle_meta, Mapping) and bool(oracle_meta)
            if has_oracle:
                assert isinstance(oracle_meta, Mapping)
                entries = oracle_meta.get("entries")
                is_verified = (
                    family == "varx"
                    and oracle_meta.get("oracle_verified") is not False
                    and oracle_meta.get("oracle_capability") != ORACLE_CAPABILITY_OPAQUE_SHIM
                    and isinstance(entries, list)
                    and len(entries) == num_trajectories
                    and all(
                        isinstance(e, Mapping)
                        and e.get("oracle_verified") is not False
                        and e.get("oracle_capability") != ORACLE_CAPABILITY_OPAQUE_SHIM
                        and "row_id" in e
                        and not isinstance(e["row_id"], bool)
                        and isinstance(e["row_id"], int)
                        and e["row_id"] == idx
                        and _is_verified_varx_recipe(e.get("recipe"), expected_channels=channels)
                        for idx, e in enumerate(entries)
                    )
                )
                if is_verified:
                    oracle_payload = {
                        "oracle_type": "VARXTruth",
                        "oracle_capability": ORACLE_CAPABILITY_VERIFIED_VARX,
                        "oracle_verified": True,
                        "payload": dict(oracle_meta),
                    }
                else:
                    oracle_payload = {
                        "oracle_type": "VARXTruth" if family == "varx" else f"{family}_truth",
                        "oracle_capability": ORACLE_CAPABILITY_OPAQUE_SHIM,
                        "oracle_verified": False,
                        "payload": dict(oracle_meta),
                    }
            gen_version = "8e13c9b7"

        data = _validate_tensor_shape_and_finite(
            torch.as_tensor(raw_data, dtype=torch.float32),
            num_trajectories=num_trajectories,
            channels=channels,
            total_len=total_len,
            context="SynForecastRustBuilder",
        )
        extra: dict[str, Any] = {
            "builder": "synforecast",
            "backend_mode": resolved_mode,
            "family": family,
            "split_seed": split_seed,
        }
        if oracle_payload is not None:
            extra["oracle_capability"] = oracle_payload["oracle_capability"]
            extra["oracle_verified"] = oracle_payload["oracle_verified"]
        if recipe_version is not None:
            extra["recipe_version"] = recipe_version

        return write_shard_bank(
            output_dir,
            data=data,
            generator_name=f"synforecast.{family}",
            generator_version=gen_version,
            commit_sha=commit_sha,
            master_seed=master_seed,
            split=split,
            min_history_len=min_history_len,
            equation_families=(family,),
            equation_family_ids=torch.zeros((num_trajectories,), dtype=torch.int64),
            oracle_payload=oracle_payload,
            extra_companion_json=extra_companion_json,
            benchmark_tag=None,
            saw_text=False,
            has_oracle=has_oracle,
            shard_size=shard_size,
            extra=extra,
            overwrite=overwrite,
        )


class SymbolicASTBuilder:
    """Optional protocol-shim adapter for ``wwhenxuan/S2Generator/symbol/`` (``e3fc1397``, MIT).

    Expects an injected/installed shim exposing
    ``generate_symbolic_series(num_samples, channels, total_len, seed)``
    returning ``list[(Tensor[C, T], expr_str)]``. Enforces canonical AST
    deduplication (with optional ``forbidden_canonical_hashes`` for cross-split
    exclusion) and strictly writes TS pretraining shard banks with
    ``saw_text=False``. ``eval_manifest_path`` is refused for ``split="train"``
    and must live outside the bank directory.
    """

    def __init__(self, *, module: Any | None = None) -> None:
        self._module = module

    def _get_module(self) -> Any:
        if self._module is not None:
            return self._module
        return _require_optional(
            "s2generator",
            "install wwhenxuan/S2Generator@e3fc1397 and wrap it with a shim exposing "
            "'generate_symbolic_series(num_samples, channels, total_len, seed)'",
        )

    def build_bank(
        self,
        output_dir: str | Path,
        *,
        split: str = "train",
        num_trajectories: int = 256,
        channels: int = 1,
        total_len: int = 576,
        min_history_len: int = 64,
        master_seed: int = 42,
        shard_size: int = 256,
        forbidden_canonical_hashes: set[str] | frozenset[str] = frozenset(),
        eval_manifest_path: str | Path | None = None,
        commit_sha: str = "e3fc1397",
        overwrite: bool = False,
    ) -> ShardManifest:
        """Generate deduplicated symbolic AST trajectories with ``saw_text=False``."""
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
        if eval_manifest_path is not None and split == "train":
            raise ValueError(
                "eval_manifest_path is forbidden for split='train' so paired expressions "
                "cannot leak from the pretraining bank."
            )
        mod = self._get_module()
        if not hasattr(mod, "generate_symbolic_series"):
            raise AttributeError(
                "Supplied 's2generator' backend does not expose shim method "
                "'generate_symbolic_series'."
            )

        out_root = Path(output_dir).resolve()
        if eval_manifest_path is not None:
            eval_path = Path(eval_manifest_path).resolve()
            try:
                eval_path.relative_to(out_root)
                raise ValueError(
                    "eval_manifest_path must live OUTSIDE the TS pretraining shard bank "
                    f"directory ({out_root}) to prevent saw_text leakage."
                )
            except ValueError as exc:
                if "must live OUTSIDE" in str(exc):
                    raise

        split_seed = rng_derive_seed(
            master_seed, _stable_str_seed_id("s2generator.symbolic_ast", split)
        )
        seen_hashes: set[str] = set(forbidden_canonical_hashes)
        bank_hashes: list[str] = []
        kept_series: list[torch.Tensor] = []
        kept_expressions: list[str] = []
        dup_dropped = 0
        attempts = 0

        while len(kept_series) < num_trajectories and attempts < 8:
            attempts += 1
            batch = mod.generate_symbolic_series(
                num_samples=max(16, (num_trajectories - len(kept_series)) * 2),
                channels=channels,
                total_len=total_len,
                seed=rng_derive_seed(split_seed, attempts),
            )
            for series, expr in batch:
                canon_hash = _expression_hash(canonicalize_expression(str(expr)))
                if canon_hash in seen_hashes:
                    dup_dropped += 1
                    continue
                t_ser = torch.as_tensor(series, dtype=torch.float32)
                if t_ser.shape != (channels, total_len):
                    raise ValueError(
                        f"Symbolic series must have shape {(channels, total_len)}, "
                        f"got {tuple(t_ser.shape)}."
                    )
                if not bool(torch.isfinite(t_ser).all().item()):
                    continue
                seen_hashes.add(canon_hash)
                bank_hashes.append(canon_hash)
                kept_series.append(t_ser)
                kept_expressions.append(str(expr))
                if len(kept_series) >= num_trajectories:
                    break

        if len(kept_series) < num_trajectories:
            raise RuntimeError(
                f"SymbolicASTBuilder yielded only {len(kept_series)}/{num_trajectories} "
                f"unique canonical trajectories (duplicates_dropped={dup_dropped})."
            )

        data = torch.stack(kept_series, dim=0).contiguous()  # [N, C, T]
        manifest = write_shard_bank(
            out_root,
            data=data,
            generator_name="s2generator.symbolic_ast",
            generator_version="e3fc1397",
            commit_sha=commit_sha,
            master_seed=master_seed,
            split=split,
            min_history_len=min_history_len,
            equation_families=("symbolic_ast",),
            equation_family_ids=torch.zeros((num_trajectories,), dtype=torch.int64),
            benchmark_tag=None,
            saw_text=False,
            has_oracle=False,
            shard_size=shard_size,
            extra={
                "builder": "symbolic_ast",
                "backend_mode": "protocol_shim",
                "split_seed": split_seed,
                "unique_canonical_expressions": len(bank_hashes),
                "duplicates_dropped": dup_dropped,
                "canonical_hashes_sha256": hashlib.sha256(
                    ",".join(sorted(bank_hashes)).encode("utf-8")
                ).hexdigest(),
                "cross_split_checked": bool(forbidden_canonical_hashes),
            },
            overwrite=overwrite,
        )
        if eval_manifest_path is not None:
            eval_path = Path(eval_manifest_path).resolve()
            eval_path.parent.mkdir(parents=True, exist_ok=True)
            eval_payload = {
                "bank_manifest_sha256": manifest.manifest_sha256,
                "split": split,
                "saw_text": True,
                "cross_split_checked": bool(forbidden_canonical_hashes),
                "expressions": kept_expressions,
            }
            eval_path.write_text(json.dumps(eval_payload, indent=2) + "\n", encoding="utf-8")
        return manifest


def _validate_raw_family_ids(
    fam_ids_raw: Any,
    *,
    num_trajectories: int,
    num_families: int,
    context: str,
) -> torch.Tensor:
    """Validate raw family IDs for shape, integrality, finiteness, and bounds BEFORE int64 cast."""
    if isinstance(fam_ids_raw, torch.Tensor):
        raw_t = fam_ids_raw.detach().to(device="cpu")
    else:
        raw_t = torch.as_tensor(fam_ids_raw)
    if raw_t.ndim != 1 or int(raw_t.shape[0]) != num_trajectories:
        raise ValueError(
            f"{context} family_ids must have shape ({num_trajectories},), got {tuple(raw_t.shape)}."
        )
    if raw_t.dtype == torch.bool:
        raise TypeError(f"{context} family_ids must be integer IDs, got bool tensor.")
    if raw_t.is_floating_point():
        raise TypeError(
            f"{context} family_ids must be integral (not floating-point {raw_t.dtype})."
        )
    if raw_t.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError(f"{context} family_ids has unsupported dtype {raw_t.dtype}.")
    eq_ids = raw_t.to(dtype=torch.int64).contiguous()
    min_id = int(eq_ids.min().item())
    max_id = int(eq_ids.max().item())
    if min_id < 0 or max_id >= num_families:
        raise ValueError(
            f"{context} family_ids must lie in [0, {num_families}), got range [{min_id}, {max_id}]."
        )
    return eq_ids


class DystsBuilder:
    """Optional protocol-shim adapter for ``GilpinLab/dysts`` (Apache-2.0; unpinned).

    Expects an injected/installed shim exposing ``flows`` and
    ``make_trajectory_batch(families, num_trajectories, channels, total_len, seed)``.
    """

    def __init__(self, *, module: Any | None = None) -> None:
        self._module = module

    def _get_module(self) -> Any:
        if self._module is not None:
            return self._module
        return _require_optional(
            "dysts",
            "install GilpinLab/dysts (Apache-2.0) and wrap it with a shim exposing "
            "'make_trajectory_batch(families, num_trajectories, channels, total_len, seed)'",
        )

    def build_bank(
        self,
        output_dir: str | Path,
        *,
        families: Sequence[str],
        forbidden_families: Sequence[str] = (),
        split: str = "train",
        num_trajectories: int = 256,
        channels: int = 3,
        total_len: int = 576,
        min_history_len: int = 64,
        master_seed: int = 42,
        shard_size: int = 256,
        commit_sha: str = "unpinned",
        overwrite: bool = False,
    ) -> ShardManifest:
        """Export ``dysts`` families via shim into a verified shard bank."""
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
        fam_tuple = tuple(families)
        if not fam_tuple:
            raise ValueError("DystsBuilder requires non-empty families.")
        forbidden_list = list(forbidden_families)
        overlap = sorted(set(fam_tuple) & set(forbidden_list))
        if overlap:
            raise ValueError(
                f"Dysts split isolation violation: {overlap} overlap forbidden_families."
            )
        mod = self._get_module()
        if not hasattr(mod, "flows"):
            raise AttributeError("Supplied 'dysts' backend does not expose 'flows'.")
        sampler: Callable[..., Any] | None = getattr(mod, "make_trajectory_batch", None)
        if sampler is None:
            raise AttributeError(
                "Supplied 'dysts' backend does not expose shim method 'make_trajectory_batch'."
            )
        split_seed = rng_derive_seed(master_seed, _stable_str_seed_id("dysts", split))
        data_raw, fam_ids_raw = sampler(
            families=list(fam_tuple),
            num_trajectories=num_trajectories,
            channels=channels,
            total_len=total_len,
            seed=split_seed,
        )
        data = _validate_tensor_shape_and_finite(
            torch.as_tensor(data_raw, dtype=torch.float32),
            num_trajectories=num_trajectories,
            channels=channels,
            total_len=total_len,
            context="DystsBuilder",
        )
        eq_ids = _validate_raw_family_ids(
            fam_ids_raw,
            num_trajectories=num_trajectories,
            num_families=len(fam_tuple),
            context="DystsBuilder",
        )
        return write_shard_bank(
            output_dir,
            data=data,
            generator_name="dysts",
            generator_version=str(getattr(mod, "__version__", "unknown")),
            commit_sha=commit_sha,
            master_seed=master_seed,
            split=split,
            min_history_len=min_history_len,
            equation_families=fam_tuple,
            equation_family_ids=eq_ids,
            benchmark_tag=None,
            saw_text=False,
            has_oracle=False,
            shard_size=shard_size,
            extra={
                "builder": "dysts",
                "backend_mode": "protocol_shim",
                "split_seed": split_seed,
                "checked_forbidden_families": forbidden_list,
                "disjoint_equation_families": bool(forbidden_list),
            },
            overwrite=overwrite,
        )


class FSMBankBuilder:
    """Optional protocol-shim adapter bridging ``langotime/aionoscope-fsm`` event/metric banks."""

    def __init__(self, *, module: Any | None = None) -> None:
        self._module = module

    def _get_module(self) -> Any:
        if self._module is not None:
            return self._module
        return _require_optional(
            "aionoscope_fsm",
            "install langotime/aionoscope-fsm exposing "
            "'generate_metric_bank(num_trajectories, channels, total_len, seed)'",
        )

    def build_bank(
        self,
        output_dir: str | Path,
        *,
        split: str = "train",
        num_trajectories: int = 256,
        channels: int = 4,
        total_len: int = 576,
        min_history_len: int = 64,
        master_seed: int = 42,
        shard_size: int = 256,
        commit_sha: str = "unpinned",
        overwrite: bool = False,
    ) -> ShardManifest:
        """Export an ``aionoscope_fsm`` metric/event bank via shim."""
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
        mod = self._get_module()
        if not hasattr(mod, "generate_metric_bank"):
            raise AttributeError(
                "Supplied 'aionoscope_fsm' backend does not expose shim method "
                "'generate_metric_bank'."
            )
        split_seed = rng_derive_seed(
            master_seed, _stable_str_seed_id("aionoscope_fsm", split)
        )
        raw_data = mod.generate_metric_bank(
            num_trajectories=num_trajectories,
            channels=channels,
            total_len=total_len,
            seed=split_seed,
        )
        data = _validate_tensor_shape_and_finite(
            torch.as_tensor(raw_data, dtype=torch.float32),
            num_trajectories=num_trajectories,
            channels=channels,
            total_len=total_len,
            context="FSMBankBuilder",
        )
        return write_shard_bank(
            output_dir,
            data=data,
            generator_name="aionoscope_fsm",
            generator_version=str(getattr(mod, "__version__", "unknown")),
            commit_sha=commit_sha,
            master_seed=master_seed,
            split=split,
            min_history_len=min_history_len,
            equation_families=("fsm_metrics",),
            equation_family_ids=torch.zeros((num_trajectories,), dtype=torch.int64),
            benchmark_tag=None,
            saw_text=False,
            has_oracle=False,
            shard_size=shard_size,
            extra={
                "builder": "aionoscope_fsm",
                "backend_mode": "protocol_shim",
                "split_seed": split_seed,
            },
            overwrite=overwrite,
        )
