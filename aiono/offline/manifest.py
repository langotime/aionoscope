"""Immutable shard bank manifest contract, atomic writer, and allowlist reader.

Shard banks store contiguous little-endian ``float32`` trajectories of shape
``[num_rows, channels, total_len]`` in raw ``.bin`` files (zero extra core
dependencies) with optional ``.npy`` read/write support when ``numpy`` is
installed. Every bank carries an immutable ``manifest.json`` sealed by
``manifest_sha256`` and enforces strict split/benchmark/``saw_text`` allowlists
on load.
"""

from __future__ import annotations

import bisect
import fcntl
import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

MANIFEST_FILENAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = 1
SUPPORTED_SPLITS: tuple[str, ...] = ("train", "val", "test")
_SUPPORTED_DTYPES: dict[str, tuple[torch.dtype, int]] = {
    "float32": (torch.float32, 4),
}
_COMPANION_DTYPES: dict[str, tuple[torch.dtype, int]] = {
    "int64": (torch.int64, 8),
    "float32": (torch.float32, 4),
    "float64": (torch.float64, 8),
    "bool": (torch.bool, 1),
}
_RESERVED_COMPANION_NAMES = frozenset(
    {
        "parent_trajectory_ids",
        "equation_family_ids",
        "clipped_spectral_mass",
        "oracle_meta",
    }
)
_COMPANION_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_READ_CHUNK_BYTES = 8 * 1024 * 1024


def _validate_companion_name(name: str, *, field_name: str) -> str:
    if not isinstance(name, str) or not _COMPANION_NAME_RE.fullmatch(name) or ".." in name:
        raise ValueError(
            f"{field_name} must be a safe non-empty stem without path separators, got {name!r}."
        )
    if name.lower() in _RESERVED_COMPANION_NAMES:
        raise ValueError(
            f"{field_name} {name!r} collides with a reserved manifest companion name."
        )
    return name


def _validate_rel_path(rel_path: str, *, field_name: str) -> str:
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError(f"{field_name} must be a non-empty relative path, got {rel_path!r}.")
    pure = Path(rel_path)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"{field_name} must not escape bank directory, got {rel_path!r}.")
    return pure.as_posix()


def _resolve_contained_path(bank_dir: Path, rel_path: str, *, field_name: str) -> Path:
    clean_rel = _validate_rel_path(rel_path, field_name=field_name)
    root = bank_dir.resolve()
    target = (root / clean_rel).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"{field_name} {rel_path!r} resolves outside bank directory {root}."
        ) from exc
    return target


def _validate_sha256_hex(digest: str, *, field_name: str) -> str:
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError(f"{field_name} must be a 64-character hex SHA-256 string, got {digest!r}.")
    lowered = digest.lower()
    if any(ch not in "0123456789abcdef" for ch in lowered):
        raise ValueError(f"{field_name} contains non-hex characters: {digest!r}.")
    return lowered


def _validate_non_bool_int(value: Any, *, field_name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value}.")
    return value


def _stable_str_seed_id(*parts: str) -> int:
    """Hash one or more strings into a deterministic positive 63-bit integer."""
    hasher = hashlib.blake2b(digest_size=8)
    for text in parts:
        raw = text.encode("utf-8")
        hasher.update(struct.pack("<Q", len(raw)))
        hasher.update(raw)
    return int.from_bytes(hasher.digest(), "little") & ((1 << 63) - 1)


def compute_file_sha256(path: str | Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file using bounded chunks."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_manifest_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over a manifest dictionary excluding ``manifest_sha256``."""
    stripped = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    canonical = json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ShardFileEntry:
    """Immutable descriptor for one shard data file inside a shard bank."""

    path: str
    num_rows: int
    sha256: str
    bytes: int

    def __post_init__(self) -> None:
        clean_path = _validate_rel_path(self.path, field_name="ShardFileEntry.path")
        object.__setattr__(self, "path", clean_path)
        _validate_non_bool_int(self.num_rows, field_name="ShardFileEntry.num_rows", minimum=1)
        clean_sha = _validate_sha256_hex(self.sha256, field_name="ShardFileEntry.sha256")
        object.__setattr__(self, "sha256", clean_sha)
        _validate_non_bool_int(self.bytes, field_name="ShardFileEntry.bytes", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this shard entry to a JSON-compatible dict."""
        return {
            "path": self.path,
            "num_rows": self.num_rows,
            "sha256": self.sha256,
            "bytes": self.bytes,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ShardFileEntry:
        """Deserialize a validated ``ShardFileEntry`` from JSON data."""
        required = {"path", "num_rows", "sha256", "bytes"}
        missing = required - set(payload.keys())
        if missing:
            raise ValueError(f"ShardFileEntry missing keys: {sorted(missing)}.")
        return cls(
            path=payload["path"],
            num_rows=payload["num_rows"],
            sha256=payload["sha256"],
            bytes=payload["bytes"],
        )


@dataclass(frozen=True)
class ShardManifest:
    """Immutable manifest describing a Tier-2 offline shard bank."""

    schema_version: int
    generator_name: str
    generator_version: str
    commit_sha: str
    master_seed: int
    split: str
    benchmark_tag: str | None
    saw_text: bool
    dtype: str
    channels: int
    total_len: int
    min_history_len: int
    num_trajectories: int
    equation_families: tuple[str, ...]
    has_oracle: bool
    shards: tuple[ShardFileEntry, ...]
    manifest_sha256: str
    file_format: str = "bin"
    companion_files: tuple[ShardFileEntry, ...] = ()
    companion_dtypes: tuple[tuple[str, str], ...] = ()
    companion_shapes: tuple[tuple[str, tuple[int, ...]], ...] = ()
    extra: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported manifest schema_version {self.schema_version}; "
                f"expected {MANIFEST_SCHEMA_VERSION}."
            )
        if not isinstance(self.generator_name, str) or not self.generator_name:
            raise ValueError("generator_name must be a non-empty string.")
        if not isinstance(self.generator_version, str) or not self.generator_version:
            raise ValueError("generator_version must be a non-empty string.")
        if not isinstance(self.commit_sha, str) or not self.commit_sha:
            raise ValueError("commit_sha must be a non-empty string.")
        _validate_non_bool_int(self.master_seed, field_name="master_seed", minimum=0)
        if self.split not in SUPPORTED_SPLITS:
            raise ValueError(
                f"Unsupported split {self.split!r}; allowed={SUPPORTED_SPLITS}."
            )
        if self.benchmark_tag is not None and (
            not isinstance(self.benchmark_tag, str) or not self.benchmark_tag
        ):
            raise ValueError("benchmark_tag must be a non-empty string or None.")
        if not isinstance(self.saw_text, bool):
            raise TypeError(f"saw_text must be a bool, got {type(self.saw_text).__name__}.")
        if self.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"Unsupported shard dtype {self.dtype!r}; allowed={tuple(_SUPPORTED_DTYPES)}."
            )
        if self.file_format not in ("bin", "npy"):
            raise ValueError(
                f"Unsupported shard file_format {self.file_format!r}; allowed=('bin', 'npy')."
            )
        _validate_non_bool_int(self.channels, field_name="channels", minimum=1)
        _validate_non_bool_int(self.total_len, field_name="total_len", minimum=1)
        _validate_non_bool_int(self.min_history_len, field_name="min_history_len", minimum=0)
        if self.min_history_len > self.total_len:
            raise ValueError(
                f"min_history_len ({self.min_history_len}) must be <= total_len ({self.total_len})."
            )
        _validate_non_bool_int(self.num_trajectories, field_name="num_trajectories", minimum=1)
        if not isinstance(self.has_oracle, bool):
            raise TypeError(f"has_oracle must be a bool, got {type(self.has_oracle).__name__}.")
        if not self.shards:
            raise ValueError("ShardManifest requires at least one shard entry.")
        total_rows = sum(entry.num_rows for entry in self.shards)
        if total_rows != self.num_trajectories:
            raise ValueError(
                f"Sum of shard num_rows ({total_rows}) does not match "
                f"num_trajectories ({self.num_trajectories})."
            )
        clean_sha = _validate_sha256_hex(self.manifest_sha256, field_name="manifest_sha256")
        object.__setattr__(self, "manifest_sha256", clean_sha)

    def to_payload(self, *, include_digest: bool = True) -> dict[str, Any]:
        """Serialize manifest fields to a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "generator_name": self.generator_name,
            "generator_version": self.generator_version,
            "commit_sha": self.commit_sha,
            "master_seed": self.master_seed,
            "split": self.split,
            "benchmark_tag": self.benchmark_tag,
            "saw_text": self.saw_text,
            "dtype": self.dtype,
            "file_format": self.file_format,
            "channels": self.channels,
            "total_len": self.total_len,
            "min_history_len": self.min_history_len,
            "num_trajectories": self.num_trajectories,
            "equation_families": list(self.equation_families),
            "has_oracle": self.has_oracle,
            "shards": [entry.to_dict() for entry in self.shards],
            "companion_files": [entry.to_dict() for entry in self.companion_files],
            "companion_dtypes": {name: dtype_name for name, dtype_name in self.companion_dtypes},
            "extra": dict(self.extra),
        }
        if self.companion_shapes:
            payload["companion_shapes"] = {
                name: list(shape) for name, shape in self.companion_shapes
            }
        if include_digest:
            payload["manifest_sha256"] = self.manifest_sha256
        return payload

    def extra_dict(self) -> dict[str, Any]:
        """Return ``extra`` metadata as a fresh dictionary."""
        return dict(self.extra)

    def companion_entry(self, name: str) -> ShardFileEntry | None:
        """Look up a companion file entry by logical stem (e.g. ``parent_trajectory_ids``)."""
        for entry in self.companion_files:
            stem = Path(entry.path).stem
            if stem == name or entry.path == name:
                return entry
        return None

    def companion_dtype(self, name: str) -> str | None:
        """Look up the declared dtype string for a companion tensor file."""
        for entry_name, dtype_name in self.companion_dtypes:
            if entry_name == name:
                return dtype_name
        return None

    def companion_shape(self, name: str) -> tuple[int, ...] | None:
        """Look up the declared shape tuple for a multi-dimensional companion tensor."""
        for entry_name, shape in self.companion_shapes:
            if entry_name == name:
                return shape
        return None

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ShardManifest:
        """Parse and validate a manifest dictionary."""
        required = {
            "schema_version",
            "generator_name",
            "generator_version",
            "commit_sha",
            "master_seed",
            "split",
            "benchmark_tag",
            "saw_text",
            "dtype",
            "channels",
            "total_len",
            "min_history_len",
            "num_trajectories",
            "equation_families",
            "has_oracle",
            "shards",
            "manifest_sha256",
        }
        missing = required - set(payload.keys())
        if missing:
            raise ValueError(f"ShardManifest missing required keys: {sorted(missing)}.")
        expected_sha = compute_manifest_sha256(payload)
        recorded_sha = _validate_sha256_hex(
            str(payload["manifest_sha256"]), field_name="manifest_sha256"
        )
        if recorded_sha != expected_sha:
            raise ValueError(
                "ShardManifest integrity check failed: manifest_sha256 mismatch "
                f"(recorded={recorded_sha}, computed={expected_sha})."
            )
        shards = tuple(ShardFileEntry.from_dict(item) for item in payload["shards"])
        companions = tuple(
            ShardFileEntry.from_dict(item) for item in payload.get("companion_files", [])
        )
        raw_comp_dtypes = payload.get("companion_dtypes", {})
        if not isinstance(raw_comp_dtypes, Mapping):
            raise ValueError("companion_dtypes must be a mapping.")
        comp_dtypes = tuple((str(k), str(v)) for k, v in sorted(raw_comp_dtypes.items()))
        raw_comp_shapes = payload.get("companion_shapes", {})
        if not isinstance(raw_comp_shapes, Mapping):
            raise ValueError("companion_shapes must be a mapping.")
        validated_shapes: list[tuple[str, tuple[int, ...]]] = []
        n_traj = int(payload["num_trajectories"])
        for shape_name, raw_dims in sorted(raw_comp_shapes.items()):
            if not isinstance(raw_dims, (list, tuple)) or not raw_dims:
                raise ValueError(f"companion_shapes[{shape_name!r}] must be a non-empty list of ints.")
            dims_tuple = tuple(
                _validate_non_bool_int(d, field_name=f"companion_shapes[{shape_name!r}]", minimum=1)
                for d in raw_dims
            )
            if dims_tuple[0] != n_traj:
                raise ValueError(
                    f"companion_shapes[{shape_name!r}] first dimension {dims_tuple[0]} "
                    f"must equal num_trajectories={n_traj}."
                )
            validated_shapes.append((str(shape_name), dims_tuple))
        comp_shapes = tuple(validated_shapes)
        raw_extra = payload.get("extra", {})
        if not isinstance(raw_extra, Mapping):
            raise ValueError("extra must be a mapping.")
        extra = tuple((str(k), v) for k, v in sorted(raw_extra.items()))
        return cls(
            schema_version=payload["schema_version"],
            generator_name=payload["generator_name"],
            generator_version=payload["generator_version"],
            commit_sha=payload["commit_sha"],
            master_seed=payload["master_seed"],
            split=payload["split"],
            benchmark_tag=payload["benchmark_tag"],
            saw_text=payload["saw_text"],
            dtype=payload["dtype"],
            file_format=str(payload.get("file_format", "bin")),
            channels=payload["channels"],
            total_len=payload["total_len"],
            min_history_len=payload["min_history_len"],
            num_trajectories=payload["num_trajectories"],
            equation_families=tuple(str(f) for f in payload["equation_families"]),
            has_oracle=payload["has_oracle"],
            shards=shards,
            manifest_sha256=recorded_sha,
            companion_files=companions,
            companion_dtypes=comp_dtypes,
            companion_shapes=comp_shapes,
            extra=extra,
        )


def _write_raw_bin(path: Path, tensor: torch.Tensor) -> None:
    """Write contiguous CPU tensor bytes directly with zero numpy dependency."""
    import ctypes

    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_contig = tensor.detach().to(device="cpu").contiguous()
    nbytes = cpu_contig.numel() * cpu_contig.element_size()
    if nbytes == 0:
        path.write_bytes(b"")
        return
    ptr = cpu_contig.data_ptr()
    buf = (ctypes.c_char * nbytes).from_address(ptr)
    with path.open("wb") as handle:
        handle.write(buf)


def write_shard_bank(
    bank_dir: str | Path,
    *,
    data: torch.Tensor,
    generator_name: str,
    generator_version: str = "0.2.0",
    commit_sha: str = "unknown",
    master_seed: int,
    split: str,
    min_history_len: int = 0,
    equation_families: Sequence[str] = (),
    equation_family_ids: torch.Tensor | None = None,
    parent_trajectory_ids: torch.Tensor | None = None,
    clipped_spectral_mass: torch.Tensor | None = None,
    oracle_payload: Mapping[str, Any] | None = None,
    extra_companion_tensors: Mapping[str, torch.Tensor] | None = None,
    extra_companion_json: Mapping[str, Any] | None = None,
    benchmark_tag: str | None = None,
    saw_text: bool = False,
    has_oracle: bool = False,
    shard_size: int = 1024,
    file_format: str = "bin",
    extra: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> ShardManifest:
    """Atomically write a verified Tier-2 shard bank and return its ``ShardManifest``.

    Args:
        bank_dir: Target directory for the shard bank. Created atomically via a
            sibling temporary directory + rename.
        data: Finite ``float32`` tensor of shape ``[N, C, T]``.
        shard_size: Maximum trajectories stored per shard file.
        file_format: ``"bin"`` (default, raw contiguous little-endian float32,
            zero extra dependencies) or ``"npy"`` (requires ``aiono[offline]``).
    """
    if not isinstance(data, torch.Tensor) or data.ndim != 3:
        raise ValueError(
            "write_shard_bank expects a 3-D float32 Tensor [N, C, T], "
            f"got {type(data).__name__} with shape {getattr(data, 'shape', None)}."
        )
    if data.dtype != torch.float32:
        raise ValueError(f"write_shard_bank expects torch.float32 data, got {data.dtype}.")
    num_traj, channels, total_len = (int(data.shape[0]), int(data.shape[1]), int(data.shape[2]))
    if num_traj <= 0 or channels <= 0 or total_len <= 0:
        raise ValueError(f"Invalid shard bank shape {(num_traj, channels, total_len)}.")
    if not bool(torch.isfinite(data).all().item()):
        raise ValueError("write_shard_bank refuses to persist non-finite (NaN/Inf) trajectories.")
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
    _validate_non_bool_int(shard_size, field_name="shard_size", minimum=1)
    _validate_non_bool_int(master_seed, field_name="master_seed", minimum=0)
    _validate_non_bool_int(min_history_len, field_name="min_history_len", minimum=0)
    if min_history_len > total_len:
        raise ValueError(
            f"min_history_len ({min_history_len}) must be <= total_len ({total_len})."
        )
    if file_format not in ("bin", "npy"):
        raise ValueError(f"Unsupported file_format {file_format!r}; allowed=('bin', 'npy').")
    if file_format == "npy":
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "file_format='npy' requires numpy. Install with: uv pip install 'aiono[offline]'."
            ) from exc
    else:
        np = None

    if parent_trajectory_ids is None:
        parent_ids = torch.arange(num_traj, dtype=torch.int64)  # [N]
    else:
        if parent_trajectory_ids.shape != (num_traj,) or parent_trajectory_ids.dtype != torch.int64:
            raise ValueError(
                "parent_trajectory_ids must be int64[N] matching num_trajectories="
                f"{num_traj}, got dtype={parent_trajectory_ids.dtype}, "
                f"shape={tuple(parent_trajectory_ids.shape)}."
            )
        parent_ids = parent_trajectory_ids.detach().to(device="cpu").contiguous()

    eq_ids: torch.Tensor | None = None
    if equation_family_ids is not None:
        if equation_family_ids.shape != (num_traj,) or equation_family_ids.dtype != torch.int64:
            raise ValueError(
                "equation_family_ids must be int64[N] matching num_trajectories="
                f"{num_traj}, got dtype={equation_family_ids.dtype}, "
                f"shape={tuple(equation_family_ids.shape)}."
            )
        eq_ids = equation_family_ids.detach().to(device="cpu").contiguous()
        if equation_families:
            min_id = int(eq_ids.min().item())
            max_id = int(eq_ids.max().item())
            if min_id < 0 or max_id >= len(equation_families):
                raise ValueError(
                    f"equation_family_ids must lie in [0, {len(equation_families)}), "
                    f"got range [{min_id}, {max_id}]."
                )

    clip_mass: torch.Tensor | None = None
    if clipped_spectral_mass is not None:
        if clipped_spectral_mass.shape != (num_traj,):
            raise ValueError(
                "clipped_spectral_mass must have shape [N], got "
                f"{tuple(clipped_spectral_mass.shape)}."
            )
        if not clipped_spectral_mass.is_floating_point():
            raise ValueError(
                "clipped_spectral_mass must be floating-point, got "
                f"{clipped_spectral_mass.dtype}."
            )
        if not bool(torch.isfinite(clipped_spectral_mass).all().item()):
            raise ValueError("clipped_spectral_mass values must all be finite.")
        clip_mass = clipped_spectral_mass.detach().to(device="cpu", dtype=torch.float64).contiguous()

    validated_extra_tensors: dict[str, tuple[str, torch.Tensor]] = {}
    validated_extra_shapes: dict[str, list[int]] = {}
    validated_extra_json: dict[str, str] = {}
    seen_companion_names_lower: set[str] = set()
    if extra_companion_tensors is not None:
        dtype_to_name = {dtype: name for name, (dtype, _) in _COMPANION_DTYPES.items()}
        for raw_name, tensor in extra_companion_tensors.items():
            clean_name = _validate_companion_name(raw_name, field_name="extra_companion_tensors key")
            folded = clean_name.lower()
            if folded in seen_companion_names_lower:
                raise ValueError(
                    f"Case-insensitive duplicate companion name {clean_name!r}."
                )
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"extra_companion_tensors[{clean_name!r}] must be a torch.Tensor, "
                    f"got {type(tensor).__name__}."
                )
            if tensor.ndim < 1 or int(tensor.shape[0]) != num_traj:
                raise ValueError(
                    f"extra_companion_tensors[{clean_name!r}] must have first dimension "
                    f"num_trajectories={num_traj}, got shape={tuple(tensor.shape)}."
                )
            if any(int(dim) <= 0 for dim in tensor.shape):
                raise ValueError(
                    f"extra_companion_tensors[{clean_name!r}] must not contain zero-width "
                    f"dimensions, got shape={tuple(tensor.shape)}."
                )
            dtype_name = dtype_to_name.get(tensor.dtype)
            if dtype_name is None:
                raise ValueError(
                    f"extra_companion_tensors[{clean_name!r}] has unsupported dtype "
                    f"{tensor.dtype}; allowed={tuple(_COMPANION_DTYPES)}."
                )
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(
                    f"extra_companion_tensors[{clean_name!r}] contains non-finite values."
                )
            seen_companion_names_lower.add(folded)
            validated_extra_tensors[clean_name] = (
                dtype_name,
                tensor.detach().to(device="cpu").contiguous(),
            )
            if tensor.ndim > 1:
                validated_extra_shapes[clean_name] = [int(d) for d in tensor.shape]
    if extra_companion_json is not None:
        for raw_name, obj in extra_companion_json.items():
            clean_name = _validate_companion_name(raw_name, field_name="extra_companion_json key")
            folded = clean_name.lower()
            if folded in seen_companion_names_lower:
                raise ValueError(
                    f"Case-insensitive duplicate companion name {clean_name!r}."
                )
            if isinstance(obj, list) and len(obj) != num_traj:
                raise ValueError(
                    f"extra_companion_json[{clean_name!r}] list length {len(obj)} "
                    f"does not match num_trajectories={num_traj}."
                )
            seen_companion_names_lower.add(folded)
            validated_extra_json[clean_name] = json.dumps(
                obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
            )

    target_dir = Path(bank_dir).resolve()
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target_dir.parent / f".{target_dir.name}.lock"

    cpu_data = data.detach().to(device="cpu").contiguous()
    tmp_dir: Path | None = None
    backup_dir: Path | None = None
    try:
        with lock_path.open("a+b") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            if target_dir.exists() and not overwrite:
                raise FileExistsError(
                    f"Shard bank directory already exists: {target_dir}. "
                    "Pass overwrite=True to replace."
                )
            if target_dir.exists() and any(target_dir.iterdir()) and not (target_dir / MANIFEST_FILENAME).is_file():
                raise ValueError(
                    f"Refusing to overwrite non-empty unmanaged directory without "
                    f"{MANIFEST_FILENAME}: {target_dir}."
                )
            tmp_dir = Path(
                tempfile.mkdtemp(prefix=f".{target_dir.name}.tmp-", dir=str(target_dir.parent))
            )
            shards_dir = tmp_dir / "shards"
            shards_dir.mkdir(parents=True, exist_ok=True)
            shard_entries: list[ShardFileEntry] = []
            for shard_idx, start in enumerate(range(0, num_traj, shard_size)):
                end = min(num_traj, start + shard_size)
                chunk = cpu_data[start:end].contiguous()  # [rows, C, T]
                rel_path = f"shards/shard_{shard_idx:05d}.{file_format}"
                full_path = tmp_dir / rel_path
                if file_format == "bin":
                    _write_raw_bin(full_path, chunk)
                else:
                    assert np is not None
                    np.save(full_path, chunk.numpy(), allow_pickle=False)
                size_bytes = full_path.stat().st_size
                digest = compute_file_sha256(full_path)
                shard_entries.append(
                    ShardFileEntry(
                        path=rel_path,
                        num_rows=end - start,
                        sha256=digest,
                        bytes=size_bytes,
                    )
                )

            companion_entries: list[ShardFileEntry] = []
            companion_dtypes: dict[str, str] = {}
            meta_dir = tmp_dir / "meta"
            meta_dir.mkdir(parents=True, exist_ok=True)

            parent_rel = "meta/parent_trajectory_ids.bin"
            _write_raw_bin(tmp_dir / parent_rel, parent_ids)
            companion_entries.append(
                ShardFileEntry(
                    path=parent_rel,
                    num_rows=num_traj,
                    sha256=compute_file_sha256(tmp_dir / parent_rel),
                    bytes=(tmp_dir / parent_rel).stat().st_size,
                )
            )
            companion_dtypes["parent_trajectory_ids"] = "int64"

            if eq_ids is not None:
                eq_rel = "meta/equation_family_ids.bin"
                _write_raw_bin(tmp_dir / eq_rel, eq_ids)
                companion_entries.append(
                    ShardFileEntry(
                        path=eq_rel,
                        num_rows=num_traj,
                        sha256=compute_file_sha256(tmp_dir / eq_rel),
                        bytes=(tmp_dir / eq_rel).stat().st_size,
                    )
                )
                companion_dtypes["equation_family_ids"] = "int64"

            if clip_mass is not None:
                clip_rel = "meta/clipped_spectral_mass.bin"
                _write_raw_bin(tmp_dir / clip_rel, clip_mass)
                companion_entries.append(
                    ShardFileEntry(
                        path=clip_rel,
                        num_rows=num_traj,
                        sha256=compute_file_sha256(tmp_dir / clip_rel),
                        bytes=(tmp_dir / clip_rel).stat().st_size,
                    )
                )
                companion_dtypes["clipped_spectral_mass"] = "float64"

            if oracle_payload is not None:
                oracle_rel = "meta/oracle_meta.json"
                oracle_path = tmp_dir / oracle_rel
                oracle_path.write_text(
                    json.dumps(dict(oracle_payload), sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                companion_entries.append(
                    ShardFileEntry(
                        path=oracle_rel,
                        num_rows=num_traj,
                        sha256=compute_file_sha256(oracle_path),
                        bytes=oracle_path.stat().st_size,
                    )
                )
                companion_dtypes["oracle_meta"] = "json"

            for comp_name in sorted(validated_extra_tensors):
                dtype_name, comp_tensor = validated_extra_tensors[comp_name]
                comp_rel = f"meta/{comp_name}.bin"
                comp_path = tmp_dir / comp_rel
                _write_raw_bin(comp_path, comp_tensor)
                companion_entries.append(
                    ShardFileEntry(
                        path=comp_rel,
                        num_rows=num_traj,
                        sha256=compute_file_sha256(comp_path),
                        bytes=comp_path.stat().st_size,
                    )
                )
                companion_dtypes[comp_name] = dtype_name

            for comp_name in sorted(validated_extra_json):
                comp_rel = f"meta/{comp_name}.json"
                comp_path = tmp_dir / comp_rel
                comp_path.write_text(validated_extra_json[comp_name] + "\n", encoding="utf-8")
                companion_entries.append(
                    ShardFileEntry(
                        path=comp_rel,
                        num_rows=num_traj,
                        sha256=compute_file_sha256(comp_path),
                        bytes=comp_path.stat().st_size,
                    )
                )
                companion_dtypes[comp_name] = "json"

            unsigned_payload: dict[str, Any] = {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "generator_name": generator_name,
                "generator_version": generator_version,
                "commit_sha": commit_sha,
                "master_seed": master_seed,
                "split": split,
                "benchmark_tag": benchmark_tag,
                "saw_text": bool(saw_text),
                "dtype": "float32",
                "file_format": file_format,
                "channels": channels,
                "total_len": total_len,
                "min_history_len": min_history_len,
                "num_trajectories": num_traj,
                "equation_families": [str(f) for f in equation_families],
                "has_oracle": bool(has_oracle),
                "shards": [entry.to_dict() for entry in shard_entries],
                "companion_files": [entry.to_dict() for entry in companion_entries],
                "companion_dtypes": companion_dtypes,
                "extra": dict(extra or {}),
            }
            if validated_extra_shapes:
                unsigned_payload["companion_shapes"] = validated_extra_shapes
            manifest_sha = compute_manifest_sha256(unsigned_payload)
            signed_payload = {**unsigned_payload, "manifest_sha256": manifest_sha}
            manifest = ShardManifest.from_payload(signed_payload)

            (tmp_dir / MANIFEST_FILENAME).write_text(
                json.dumps(signed_payload, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )

            if target_dir.exists():
                backup_dir = target_dir.parent / f".{target_dir.name}.bak-{uuid.uuid4().hex}"
                os.rename(target_dir, backup_dir)
            os.rename(tmp_dir, target_dir)
            tmp_dir = None
            if backup_dir is not None and backup_dir.exists():
                shutil.rmtree(backup_dir)
                backup_dir = None
            return manifest
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            os.rename(backup_dir, target_dir)
        raise
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def load_and_verify_manifest(
    bank_dir: str | Path,
    *,
    verify_files: bool = True,
    allowed_splits: tuple[str, ...] = ("train",),
    allow_saw_text: bool = False,
    forbid_benchmark: bool = True,
    expected_manifest_sha256: str | None = None,
) -> ShardManifest:
    """Load, verify integrity, and enforce split/leakage allowlists for a shard bank."""
    root = Path(bank_dir).resolve()
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Shard bank manifest not found: {manifest_path}.")
    raw_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_payload, Mapping):
        raise ValueError(f"Manifest JSON must be an object: {manifest_path}.")
    manifest = ShardManifest.from_payload(raw_payload)

    if expected_manifest_sha256 is not None:
        expected = _validate_sha256_hex(
            expected_manifest_sha256, field_name="expected_manifest_sha256"
        )
        if manifest.manifest_sha256 != expected:
            raise ValueError(
                f"Shard bank manifest_sha256 mismatch for {root}: "
                f"expected={expected}, got={manifest.manifest_sha256}."
            )

    if manifest.split not in allowed_splits:
        raise ValueError(
            f"Shard bank {root} has split={manifest.split!r}, which is refused by "
            f"allowed_splits={allowed_splits}."
        )
    if forbid_benchmark and manifest.benchmark_tag is not None:
        raise ValueError(
            f"Shard bank {root} is benchmark-tagged ({manifest.benchmark_tag!r}) and "
            "refused by pretraining allowlist (forbid_benchmark=True)."
        )
    if not allow_saw_text and manifest.saw_text:
        raise ValueError(
            f"Shard bank {root} has saw_text=True and is refused by pretraining allowlist "
            "(allow_saw_text=False)."
        )

    if verify_files:
        _, itemsize = _SUPPORTED_DTYPES[manifest.dtype]
        for entry in manifest.shards:
            file_path = _resolve_contained_path(root, entry.path, field_name="shard.path")
            if not file_path.is_file():
                raise FileNotFoundError(f"Missing shard file: {file_path}.")
            actual_size = file_path.stat().st_size
            if actual_size != entry.bytes:
                raise ValueError(
                    f"Shard file byte size mismatch for {file_path}: "
                    f"expected={entry.bytes}, actual={actual_size}."
                )
            if manifest.file_format == "bin":
                expected_bin_bytes = (
                    entry.num_rows * manifest.channels * manifest.total_len * itemsize
                )
                if actual_size != expected_bin_bytes:
                    raise ValueError(
                        f"Raw .bin shard {file_path} byte count {actual_size} does not match "
                        f"num_rows*channels*total_len*{itemsize}={expected_bin_bytes}."
                    )
            actual_sha = compute_file_sha256(file_path)
            if actual_sha != entry.sha256:
                raise ValueError(
                    f"Shard file SHA-256 mismatch for {file_path}: "
                    f"expected={entry.sha256}, actual={actual_sha}."
                )
        for comp in manifest.companion_files:
            comp_path = _resolve_contained_path(root, comp.path, field_name="companion.path")
            if not comp_path.is_file():
                raise FileNotFoundError(f"Missing companion file: {comp_path}.")
            actual_size = comp_path.stat().st_size
            if actual_size != comp.bytes:
                raise ValueError(
                    f"Companion file byte size mismatch for {comp_path}: "
                    f"expected={comp.bytes}, actual={actual_size}."
                )
            actual_sha = compute_file_sha256(comp_path)
            if actual_sha != comp.sha256:
                raise ValueError(
                    f"Companion file SHA-256 mismatch for {comp_path}: "
                    f"expected={comp.sha256}, actual={actual_sha}."
                )
    return manifest


def _read_raw_bin_tensor(path: Path, dtype: torch.dtype, numel: int) -> torch.Tensor:
    raw = path.read_bytes()
    out = torch.empty((numel,), dtype=dtype)
    if numel > 0:
        out.copy_(torch.frombuffer(bytearray(raw), dtype=dtype, count=numel))
    return out


class ShardBankReader:
    """Allowlist-checked reader over an immutable Tier-2 shard bank.

    Uses ``os.pread`` on sorted row indices within each shard to maximize
    sequential NVMe locality while avoiding ``numpy`` or CUDA dependencies.
    """

    def __init__(
        self,
        bank_dir: str | Path,
        *,
        manifest: ShardManifest | None = None,
        verify_files: bool = True,
        allowed_splits: tuple[str, ...] = ("train",),
        allow_saw_text: bool = False,
        forbid_benchmark: bool = True,
        expected_manifest_sha256: str | None = None,
    ) -> None:
        self.bank_dir = Path(bank_dir).resolve()
        if manifest is None:
            self.manifest = load_and_verify_manifest(
                self.bank_dir,
                verify_files=verify_files,
                allowed_splits=allowed_splits,
                allow_saw_text=allow_saw_text,
                forbid_benchmark=forbid_benchmark,
                expected_manifest_sha256=expected_manifest_sha256,
            )
        else:
            pin_sha = manifest.manifest_sha256
            if expected_manifest_sha256 is not None:
                expected = _validate_sha256_hex(
                    expected_manifest_sha256, field_name="expected_manifest_sha256"
                )
                if pin_sha != expected:
                    raise ValueError(
                        f"manifest_sha256 mismatch: expected={expected}, got={pin_sha}."
                    )
            # Always verify on-disk manifest matches supplied manifest (and honor verify_files).
            self.manifest = load_and_verify_manifest(
                self.bank_dir,
                verify_files=verify_files,
                allowed_splits=allowed_splits,
                allow_saw_text=allow_saw_text,
                forbid_benchmark=forbid_benchmark,
                expected_manifest_sha256=pin_sha,
            )

        self._shard_paths = [
            _resolve_contained_path(self.bank_dir, entry.path, field_name="shard.path")
            for entry in self.manifest.shards
        ]
        offsets = [0]
        for entry in self.manifest.shards:
            offsets.append(offsets[-1] + entry.num_rows)
        self._shard_offsets = offsets
        self._fds: dict[int, int] = {}
        self._npy_cache: dict[int, Any] = {}
        self._torch_dtype, self._itemsize = _SUPPORTED_DTYPES[self.manifest.dtype]
        self._row_bytes = self.manifest.channels * self.manifest.total_len * self._itemsize

    def close(self) -> None:
        """Close any open shard file descriptors."""
        for fd in list(self._fds.values()):
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
        self._npy_cache.clear()

    def __enter__(self) -> ShardBankReader:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def locate_row(self, global_row_id: int) -> tuple[int, int]:
        """Map a global trajectory ID in ``[0, N)`` to ``(shard_id, local_row_id)``."""
        if global_row_id < 0 or global_row_id >= self.manifest.num_trajectories:
            raise IndexError(
                f"global_row_id {global_row_id} out of range "
                f"[0, {self.manifest.num_trajectories})."
            )
        shard_id = bisect.bisect_right(self._shard_offsets, global_row_id) - 1
        return shard_id, global_row_id - self._shard_offsets[shard_id]

    def _get_fd(self, shard_id: int) -> int:
        fd = self._fds.get(shard_id)
        if fd is None:
            fd = os.open(str(self._shard_paths[shard_id]), os.O_RDONLY)
            self._fds[shard_id] = fd
        return fd

    def _get_npy(self, shard_id: int) -> Any:
        arr = self._npy_cache.get(shard_id)
        if arr is None:
            try:
                import numpy as np  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Reading file_format='npy' shards requires numpy. "
                    "Install with: uv pip install 'aiono[offline]'."
                ) from exc
            arr = np.load(self._shard_paths[shard_id], mmap_mode="r", allow_pickle=False)
            self._npy_cache[shard_id] = arr
        return arr

    def read_batch(
        self,
        *,
        shard_ids: Sequence[int] | torch.Tensor,
        local_row_ids: Sequence[int] | torch.Tensor,
        crop_offsets: Sequence[int] | torch.Tensor,
        crop_len: int,
    ) -> torch.Tensor:
        """Read ``[B, C, crop_len]`` float32 rows using sorted sequential chunk reads."""
        s_list = shard_ids.tolist() if isinstance(shard_ids, torch.Tensor) else list(shard_ids)
        r_list = (
            local_row_ids.tolist()
            if isinstance(local_row_ids, torch.Tensor)
            else list(local_row_ids)
        )
        o_list = (
            crop_offsets.tolist()
            if isinstance(crop_offsets, torch.Tensor)
            else list(crop_offsets)
        )
        batch_size = len(s_list)
        if len(r_list) != batch_size or len(o_list) != batch_size:
            raise ValueError("shard_ids, local_row_ids, and crop_offsets must match in length.")
        if crop_len <= 0 or crop_len > self.manifest.total_len:
            raise ValueError(
                f"crop_len {crop_len} must lie in [1, {self.manifest.total_len}]."
            )

        channels = self.manifest.channels
        total_len = self.manifest.total_len
        out = torch.empty((batch_size, channels, crop_len), dtype=self._torch_dtype)  # [B, C, L_crop]

        # Group requests by shard and sort by local_row_id for ascending sequential I/O.
        by_shard: dict[int, list[tuple[int, int, int]]] = {}
        for out_pos, (sid, rid, off) in enumerate(zip(s_list, r_list, o_list, strict=True)):
            if sid < 0 or sid >= len(self.manifest.shards):
                raise IndexError(f"shard_id {sid} out of range [0, {len(self.manifest.shards)}).")
            shard_rows = self.manifest.shards[sid].num_rows
            if rid < 0 or rid >= shard_rows:
                raise IndexError(
                    f"local_row_id {rid} out of range [0, {shard_rows}) for shard {sid}."
                )
            if off < 0 or off + crop_len > total_len:
                raise ValueError(
                    f"crop window [{off}, {off + crop_len}) exceeds manifest total_len={total_len}."
                )
            by_shard.setdefault(int(sid), []).append((int(rid), int(off), out_pos))

        if self.manifest.file_format == "bin":
            for sid, items in by_shard.items():
                items.sort(key=lambda item: item[0])
                fd = self._get_fd(sid)
                idx = 0
                while idx < len(items):
                    # Coalesce contiguous runs into a single pread syscall.
                    run_start = idx
                    prev_row = items[idx][0]
                    idx += 1
                    while idx < len(items) and items[idx][0] == prev_row + 1:
                        prev_row = items[idx][0]
                        idx += 1
                    run = items[run_start:idx]
                    first_row = run[0][0]
                    run_bytes = len(run) * self._row_bytes
                    raw = os.pread(fd, run_bytes, first_row * self._row_bytes)
                    if len(raw) != run_bytes:
                        raise OSError(
                            f"Short read on shard {self._shard_paths[sid]}: "
                            f"expected={run_bytes}, got={len(raw)}."
                        )
                    chunk = torch.frombuffer(
                        bytearray(raw),
                        dtype=self._torch_dtype,
                        count=len(run) * channels * total_len,
                    ).reshape(len(run), channels, total_len)  # [run, C, T]
                    for local_pos, (_, off, out_pos) in enumerate(run):
                        out[out_pos] = chunk[local_pos, :, off : off + crop_len]
        else:
            for sid, items in by_shard.items():
                items.sort(key=lambda item: item[0])
                arr = self._get_npy(sid)
                for rid, off, out_pos in items:
                    row_t = torch.tensor(arr[rid, :, off : off + crop_len], dtype=self._torch_dtype)
                    out[out_pos] = row_t

        return out

    def read_companion_tensor(self, name: str) -> torch.Tensor | None:
        """Load a companion binary tensor (e.g. ``parent_trajectory_ids``) if present."""
        entry = self.manifest.companion_entry(name)
        if entry is None:
            return None
        dtype_name = self.manifest.companion_dtype(name)
        if dtype_name not in _COMPANION_DTYPES:
            raise ValueError(f"Companion '{name}' has unsupported tensor dtype {dtype_name!r}.")
        torch_dtype, itemsize = _COMPANION_DTYPES[dtype_name]
        full_path = _resolve_contained_path(self.bank_dir, entry.path, field_name="companion.path")
        numel = entry.bytes // itemsize
        flat = _read_raw_bin_tensor(full_path, torch_dtype, numel)
        shape = self.manifest.companion_shape(name)
        if shape is not None:
            if not shape or shape[0] != self.manifest.num_trajectories or any(d <= 0 for d in shape):
                raise ValueError(
                    f"Companion '{name}' has invalid declared shape {shape} "
                    f"for num_trajectories={self.manifest.num_trajectories}."
                )
            expected_numel = 1
            for dim in shape:
                expected_numel *= dim
            if expected_numel != numel:
                raise ValueError(
                    f"Companion '{name}' declared shape {shape} ({expected_numel} elements) "
                    f"does not match file element count {numel}."
                )
            return flat.reshape(shape)
        return flat

    def read_companion_json(self, name: str) -> Any | None:
        """Load a sealed companion JSON file (e.g. ``kernel_expressions``) if present."""
        entry = self.manifest.companion_entry(name)
        if entry is None:
            return None
        dtype_name = self.manifest.companion_dtype(name)
        if dtype_name != "json":
            raise ValueError(f"Companion '{name}' is declared as {dtype_name!r}, expected 'json'.")
        full_path = _resolve_contained_path(self.bank_dir, entry.path, field_name="companion.path")
        return json.loads(full_path.read_text(encoding="utf-8"))

    def read_oracle_meta(self) -> dict[str, Any] | None:
        """Load companion ``oracle_meta.json`` if present."""
        data = self.read_companion_json("oracle_meta")
        if data is None:
            return None
        if not isinstance(data, dict):
            raise ValueError("oracle_meta.json must contain a JSON object.")
        return data
