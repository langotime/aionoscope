"""Optional lazy-imported adapters for third-party Tier-2 offline builders.

None of these optional packages are core dependencies of ``aiono``. Every
adapter lazy-imports its backend only when invoked and raises an actionable
``ImportError`` with exact install instructions if absent.

Pinned donor attributions (strictly excluding NX-AI/tirex and continuousintelligence/ci):
    - ``Nixtla/synforecast`` (``8e13c9b7``, Apache-2.0)
    - ``wwhenxuan/S2Generator`` (``e3fc1397``, MIT)
    - ``williamgilpin/dysts`` (MIT)
    - ``langotime/aionoscope-fsm`` (Langotime internal)
"""

from __future__ import annotations

import ast
import importlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .manifest import SUPPORTED_SPLITS, ShardManifest, write_shard_bank


def _require_optional(package_name: str, install_hint: str) -> Any:
    try:
        return importlib.import_module(package_name)
    except ImportError as exc:
        raise ImportError(
            f"Optional offline builder backend {package_name!r} is not installed. "
            f"Install with: {install_hint}"
        ) from exc


def _normalize_ast_node(node: ast.AST) -> ast.AST:
    """Canonicalize simple algebraic ASTs for duplicate expression detection."""
    if isinstance(node, ast.Expression):
        return ast.Expression(body=_normalize_ast_node(node.body))
    if isinstance(node, ast.BinOp):
        left = _normalize_ast_node(node.left)
        right = _normalize_ast_node(node.right)
        if isinstance(node.op, (ast.Add, ast.Mult)):
            pair = sorted(
                [(ast.dump(left), left), (ast.dump(right), right)],
                key=lambda item: item[0],
            )
            left, right = pair[0][1], pair[1][1]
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


class SynForecastRustBuilder:
    """Optional adapter for ``Nixtla/synforecast`` (``8e13c9b7``, Apache-2.0).

    Supports Hawkes (exponential & power-law), INAR, Multiplicative ETS, and
    dense multi-lag ``VARX`` (setting ``has_oracle=True`` with ``VARXTruth``
    metadata stored in companion ``meta/oracle_meta.json``).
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
            "uv pip install 'git+https://github.com/Nixtla/synforecast.git@8e13c9b7'",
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
        """Invoke ``synforecast`` lazily and persist a verified shard bank."""
        if family not in self.SUPPORTED_FAMILIES:
            raise ValueError(
                f"Unsupported synforecast family {family!r}; allowed={self.SUPPORTED_FAMILIES}."
            )
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
        mod = self._get_module()
        if not hasattr(mod, "generate_family"):
            raise AttributeError(
                "Installed 'synforecast' module does not expose 'generate_family'."
            )
        result = mod.generate_family(
            family=family,
            num_trajectories=num_trajectories,
            channels=channels,
            total_len=total_len,
            seed=master_seed,
        )
        if isinstance(result, tuple) and len(result) == 2:
            raw_data, oracle_meta = result
        else:
            raw_data, oracle_meta = result, None
        data = torch.as_tensor(raw_data, dtype=torch.float32)  # [N, C, T]
        has_oracle = family == "varx" or oracle_meta is not None
        oracle_payload: dict[str, Any] | None = None
        if has_oracle:
            oracle_payload = {
                "oracle_type": "VARXTruth" if family == "varx" else f"{family}_truth",
                "payload": dict(oracle_meta) if isinstance(oracle_meta, Mapping) else {},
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
            equation_family_ids=torch.zeros((int(data.shape[0]),), dtype=torch.int64),
            oracle_payload=oracle_payload,
            benchmark_tag=None,
            saw_text=False,
            has_oracle=has_oracle,
            shard_size=shard_size,
            extra={"builder": "synforecast", "family": family},
            overwrite=overwrite,
        )


class SymbolicASTBuilder:
    """Optional adapter for ``wwhenxuan/S2Generator/symbol/`` (``e3fc1397``, MIT).

    Enforces canonical-expression deduplication and strictly writes TS
    pretraining shard banks with ``saw_text=False`` (zero expression strings
    embedded in pretraining shards). Paired expression manifests are emitted
    only when ``eval_manifest_path`` is explicitly specified for disjoint PRH
    evaluation.
    """

    def __init__(self, *, module: Any | None = None) -> None:
        self._module = module

    def _get_module(self) -> Any:
        if self._module is not None:
            return self._module
        return _require_optional(
            "s2generator",
            "uv pip install 'git+https://github.com/wwhenxuan/S2Generator.git@e3fc1397'",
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
        eval_manifest_path: str | Path | None = None,
        commit_sha: str = "e3fc1397",
        overwrite: bool = False,
    ) -> ShardManifest:
        """Generate deduplicated symbolic AST trajectories with ``saw_text=False``."""
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
        mod = self._get_module()
        if not hasattr(mod, "generate_symbolic_series"):
            raise AttributeError(
                "Installed 's2generator' module does not expose 'generate_symbolic_series'."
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

        seen_canonical: set[str] = set()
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
                seed=master_seed + attempts - 1,
            )
            for series, expr in batch:
                canon = canonicalize_expression(str(expr))
                if canon in seen_canonical:
                    dup_dropped += 1
                    continue
                t_ser = torch.as_tensor(series, dtype=torch.float32)
                if t_ser.ndim == 2:
                    if not bool(torch.isfinite(t_ser).all().item()):
                        continue
                else:
                    raise ValueError(
                        f"Symbolic series must have shape [C, T], got {tuple(t_ser.shape)}."
                    )
                seen_canonical.add(canon)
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
            saw_text=False,  # Strict TS pretraining isolation: zero text strings stored in shards.
            has_oracle=False,
            shard_size=shard_size,
            extra={
                "builder": "symbolic_ast",
                "unique_canonical_expressions": len(seen_canonical),
                "duplicates_dropped": dup_dropped,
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
                "expressions": kept_expressions,
            }
            eval_path.write_text(json.dumps(eval_payload, indent=2) + "\n", encoding="utf-8")
        return manifest


class DystsBuilder:
    """Optional adapter for ``williamgilpin/dysts`` (MIT) with equation-family disjoint splits."""

    def __init__(self, *, module: Any | None = None) -> None:
        self._module = module

    def _get_module(self) -> Any:
        if self._module is not None:
            return self._module
        return _require_optional(
            "dysts",
            "uv pip install 'dysts>=0.9'",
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
        commit_sha: str = "external",
        overwrite: bool = False,
    ) -> ShardManifest:
        """Export disjoint ``dysts`` equation families into a verified shard bank."""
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
            raise AttributeError("Installed 'dysts' module does not expose 'flows'.")
        sampler: Callable[..., Any] | None = getattr(mod, "make_trajectory_batch", None)
        if sampler is None:
            raise AttributeError(
                "Installed 'dysts' module requires a 'make_trajectory_batch' adapter helper."
            )
        data_raw, fam_ids_raw = sampler(
            families=list(fam_tuple),
            num_trajectories=num_trajectories,
            channels=channels,
            total_len=total_len,
            seed=master_seed,
        )
        data = torch.as_tensor(data_raw, dtype=torch.float32)  # [N, C, T]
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
            extra={"builder": "dysts", "disjoint_equation_families": True},
            overwrite=overwrite,
        )


class FSMBankBuilder:
    """Optional adapter bridging ``langotime/aionoscope-fsm`` event/metric banks."""

    def __init__(self, *, module: Any | None = None) -> None:
        self._module = module

    def _get_module(self) -> Any:
        if self._module is not None:
            return self._module
        return _require_optional(
            "aionoscope_fsm",
            "uv pip install 'git+https://github.com/langotime/aionoscope-fsm.git'",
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
        commit_sha: str = "external",
        overwrite: bool = False,
    ) -> ShardManifest:
        """Export an ``aionoscope_fsm`` metric/event bank into a verified shard bank."""
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
        mod = self._get_module()
        if not hasattr(mod, "generate_metric_bank"):
            raise AttributeError(
                "Installed 'aionoscope_fsm' module does not expose 'generate_metric_bank'."
            )
        raw_data = mod.generate_metric_bank(
            num_trajectories=num_trajectories,
            channels=channels,
            total_len=total_len,
            seed=master_seed,
        )
        data = torch.as_tensor(raw_data, dtype=torch.float32)  # [N, C, T]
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
            equation_family_ids=torch.zeros((int(data.shape[0]),), dtype=torch.int64),
            benchmark_tag=None,
            saw_text=False,
            has_oracle=False,
            shard_size=shard_size,
            extra={"builder": "aionoscope_fsm"},
            overwrite=overwrite,
        )
