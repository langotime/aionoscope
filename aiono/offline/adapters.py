"""Optional protocol-based adapters for external Tier-2 offline builders.

None of these optional packages are core dependencies of ``aiono``. Every
adapter lazy-imports its backend only when invoked and raises an actionable
``ImportError`` when absent.

Important contract note:
    Each adapter expects a caller-supplied/shim module exposing the documented
    batch helper protocol (``generate_family``, ``generate_symbolic_series``,
    ``make_trajectory_batch``, or ``generate_metric_bank``) rather than
    assuming undocumented upstream package entrypoints. Pass ``module=...`` to
    inject a shim wrapping your pinned checkout.

Reference projects (strictly excluding NX-AI/tirex and continuousintelligence/ci):
    - ``Nixtla/synforecast`` (``8e13c9b7``, Apache-2.0)
    - ``wwhenxuan/S2Generator`` (``e3fc1397``, MIT)
    - ``GilpinLab/dysts`` (Apache-2.0; unpinned)
    - ``langotime/aionoscope-fsm`` (Langotime internal)
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from ..core.rng import rng_derive_seed
from .manifest import SUPPORTED_SPLITS, ShardManifest, _stable_str_seed_id, write_shard_bank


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


def _normalize_ast_node(node: ast.AST) -> ast.AST:
    """Canonicalize algebraic ASTs (assoc+comm ``+``/``*``, ``a-b``, ``x*x``, numeric literals)."""
    if isinstance(node, ast.Expression):
        return ast.Expression(body=_normalize_ast_node(node.body))
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return ast.Constant(value=float(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _normalize_ast_node(node.operand)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _normalize_ast_node(node.operand)
        if isinstance(inner, ast.Constant) and isinstance(inner.value, (int, float)) and not isinstance(inner.value, bool):
            return ast.Constant(value=-float(inner.value))
        return ast.UnaryOp(op=ast.USub(), operand=inner)
    if isinstance(node, ast.BinOp):
        left = _normalize_ast_node(node.left)
        right = _normalize_ast_node(node.right)
        if isinstance(node.op, ast.Sub):
            neg_right = ast.BinOp(
                left=ast.Constant(value=-1.0), op=ast.Mult(), right=right
            )
            return _normalize_ast_node(ast.BinOp(left=left, op=ast.Add(), right=neg_right))
        if isinstance(node.op, ast.Add):
            flat: list[ast.AST] = []
            for part in _flatten_assoc(left, ast.Add) + _flatten_assoc(right, ast.Add):
                flat.append(_normalize_ast_node(part))
            return _rebuild_assoc(flat, ast.Add)
        if isinstance(node.op, ast.Mult):
            flat_m: list[ast.AST] = []
            for part in _flatten_assoc(left, ast.Mult) + _flatten_assoc(right, ast.Mult):
                flat_m.append(_normalize_ast_node(part))
            if len(flat_m) == 2 and ast.dump(flat_m[0]) == ast.dump(flat_m[1]):
                return ast.BinOp(
                    left=flat_m[0],
                    op=ast.Pow(),
                    right=ast.Constant(value=2.0),
                )
            return _rebuild_assoc(flat_m, ast.Mult)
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


def _validate_tensor_shape(
    data: torch.Tensor, *, num_trajectories: int, channels: int, total_len: int, context: str
) -> torch.Tensor:
    expected = (num_trajectories, channels, total_len)
    if tuple(data.shape) != expected:
        raise ValueError(f"{context} returned shape {tuple(data.shape)}, expected {expected}.")
    return data


class SynForecastRustBuilder:
    """Optional shim adapter for ``Nixtla/synforecast`` (``8e13c9b7``, Apache-2.0).

    Expects an injected/installed shim exposing
    ``generate_family(family, num_trajectories, channels, total_len, seed)``.
    For ``family="varx"``, requires non-empty ``VARXTruth`` metadata from the
    backend before setting ``has_oracle=True``.
    """

    SUPPORTED_FAMILIES: tuple[str, ...] = (
        "hawkes_exp",
        "hawkes_power_law",
        "inar",
        "multiplicative_ets",
        "varx",
    )

    def __init__(self, *, module: Any | None = None) -> None:
        self._module = module

    def _get_module(self) -> Any:
        if self._module is not None:
            return self._module
        return _require_optional(
            "synforecast",
            "install Nixtla/synforecast@8e13c9b7 and wrap it with a shim exposing "
            "'generate_family(family, num_trajectories, channels, total_len, seed)'",
        )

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
        commit_sha: str = "8e13c9b7",
        overwrite: bool = False,
    ) -> ShardManifest:
        """Invoke the ``synforecast`` shim and persist a verified shard bank."""
        if family not in self.SUPPORTED_FAMILIES:
            raise ValueError(
                f"Unsupported synforecast family {family!r}; allowed={self.SUPPORTED_FAMILIES}."
            )
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
        mod = self._get_module()
        if not hasattr(mod, "generate_family"):
            raise AttributeError(
                "Supplied 'synforecast' backend does not expose shim method 'generate_family'."
            )
        split_seed = rng_derive_seed(
            master_seed, _stable_str_seed_id("synforecast", family, split)
        )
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
        data = _validate_tensor_shape(
            torch.as_tensor(raw_data, dtype=torch.float32),
            num_trajectories=num_trajectories,
            channels=channels,
            total_len=total_len,
            context="SynForecastRustBuilder",
        )
        if family == "varx":
            if not isinstance(oracle_meta, Mapping) or not oracle_meta:
                raise ValueError(
                    "SynForecastRustBuilder(family='varx') requires a non-empty oracle_meta "
                    "mapping carrying VARXTruth parameters."
                )
        has_oracle = isinstance(oracle_meta, Mapping) and bool(oracle_meta)
        oracle_payload: dict[str, Any] | None = None
        if has_oracle:
            assert isinstance(oracle_meta, Mapping)
            oracle_payload = {
                "oracle_type": "VARXTruth" if family == "varx" else f"{family}_truth",
                "payload": dict(oracle_meta),
            }
        return write_shard_bank(
            output_dir,
            data=data,
            generator_name=f"synforecast.{family}",
            generator_version="8e13c9b7",
            commit_sha=commit_sha,
            master_seed=master_seed,
            split=split,
            min_history_len=min_history_len,
            equation_families=(family,),
            equation_family_ids=torch.zeros((num_trajectories,), dtype=torch.int64),
            oracle_payload=oracle_payload,
            benchmark_tag=None,
            saw_text=False,
            has_oracle=has_oracle,
            shard_size=shard_size,
            extra={"builder": "synforecast", "family": family, "split_seed": split_seed},
            overwrite=overwrite,
        )


class SymbolicASTBuilder:
    """Optional shim adapter for ``wwhenxuan/S2Generator/symbol/`` (``e3fc1397``, MIT).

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


class DystsBuilder:
    """Optional shim adapter for ``GilpinLab/dysts`` (Apache-2.0; unpinned).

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
        overlap = sorted(set(fam_tuple) & set(forbidden_families))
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
        split_seed = rng_derive_seed(
            master_seed, _stable_str_seed_id("dysts", split)
        )
        data_raw, fam_ids_raw = sampler(
            families=list(fam_tuple),
            num_trajectories=num_trajectories,
            channels=channels,
            total_len=total_len,
            seed=split_seed,
        )
        data = _validate_tensor_shape(
            torch.as_tensor(data_raw, dtype=torch.float32),
            num_trajectories=num_trajectories,
            channels=channels,
            total_len=total_len,
            context="DystsBuilder",
        )
        eq_ids = torch.as_tensor(fam_ids_raw, dtype=torch.int64)  # [N]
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
                "split_seed": split_seed,
                "disjoint_equation_families": bool(forbidden_families),
            },
            overwrite=overwrite,
        )


class FSMBankBuilder:
    """Optional shim adapter bridging ``langotime/aionoscope-fsm`` event/metric banks."""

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
        data = _validate_tensor_shape(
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
            extra={"builder": "aionoscope_fsm", "split_seed": split_seed},
            overwrite=overwrite,
        )
