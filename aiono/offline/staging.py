"""Idempotent, flock-serialized atomic staging of immutable shard banks to local NVMe."""

from __future__ import annotations

import fcntl
import os
import shutil
import tempfile
import uuid
from pathlib import Path

from .manifest import (
    MANIFEST_FILENAME,
    _resolve_contained_path,
    load_and_verify_manifest,
)


def _assert_no_symlinks_under(root: Path) -> None:
    if root.is_symlink():
        raise ValueError(f"Refusing to stage symlinked bank directory: {root}.")
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        for entry_name in (*dirnames, *filenames):
            candidate = base / entry_name
            if candidate.is_symlink():
                raise ValueError(
                    f"Refusing to stage bank containing symlink: {candidate}."
                )


def _copy_verified_bank_no_symlinks(
    src_root: Path, tmp_dir: Path, manifest_files: tuple[str, ...]
) -> None:
    """Copy manifest and registered files into ``tmp_dir`` while rejecting symlinks."""
    _assert_no_symlinks_under(src_root)
    shutil.copy2(src_root / MANIFEST_FILENAME, tmp_dir / MANIFEST_FILENAME, follow_symlinks=False)
    for rel_path in manifest_files:
        src_file = _resolve_contained_path(src_root, rel_path, field_name="stage.source")
        if not src_file.is_file() or src_file.is_symlink():
            raise ValueError(f"Missing or symlinked registered bank file: {src_file}.")
        dst_file = _resolve_contained_path(tmp_dir, rel_path, field_name="stage.dest")
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file, follow_symlinks=False)


def _paths_overlap(first: Path, second: Path) -> bool:
    try:
        first.relative_to(second)
        return True
    except ValueError:
        pass
    try:
        second.relative_to(first)
        return True
    except ValueError:
        return False


def stage_shard_bank_to_local(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    verify_sha256: bool = True,
    digest_addressed: bool = False,
) -> Path:
    """Stage an immutable shard bank from shared/network storage to local NVMe.

    Safety guarantees:
      - Rejects overlapping ``src_dir`` / ``dst_dir`` trees.
      - Refuses to overwrite or delete any non-empty directory lacking ``manifest.json``.
      - Serializes concurrent local DDP ranks via an advisory sibling ``flock`` lock
        and re-checks destination validity after acquiring the lock so live readers
        never observe a missing directory.
      - Always deletes temporary staging directories on every exit path.
      - When ``digest_addressed=True``, publishes under ``dst_dir/<manifest_sha256>``
        so distinct banks sharing a parent directory never collide.
    """
    raw_src = Path(src_dir)
    if raw_src.is_symlink():
        raise ValueError(f"Refusing to stage symlinked bank directory: {raw_src}.")
    src_root = raw_src.resolve()
    _assert_no_symlinks_under(src_root)
    raw_dst_root = Path(dst_dir).resolve()

    src_manifest = load_and_verify_manifest(
        src_root,
        verify_files=False,
        allowed_splits=("train", "val", "test"),
        allow_saw_text=True,
        forbid_benchmark=False,
    )
    dst_root = raw_dst_root / src_manifest.manifest_sha256 if digest_addressed else raw_dst_root

    if src_root == dst_root:
        load_and_verify_manifest(
            src_root,
            verify_files=verify_sha256,
            allowed_splits=("train", "val", "test"),
            allow_saw_text=True,
            forbid_benchmark=False,
        )
        return dst_root

    if _paths_overlap(src_root, dst_root):
        raise ValueError(
            f"Refusing to stage overlapping directories: src={src_root}, dst={dst_root}."
        )

    dst_root.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dst_root.parent / f".{dst_root.name}.lock"
    tmp_dir: Path | None = None
    backup_dir: Path | None = None
    try:
        with lock_path.open("a+b") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)

            if dst_root.exists():
                if (dst_root / MANIFEST_FILENAME).is_file():
                    try:
                        dst_manifest = load_and_verify_manifest(
                            dst_root,
                            verify_files=verify_sha256,
                            allowed_splits=("train", "val", "test"),
                            allow_saw_text=True,
                            forbid_benchmark=False,
                            expected_manifest_sha256=src_manifest.manifest_sha256,
                        )
                        if dst_manifest.manifest_sha256 == src_manifest.manifest_sha256:
                            return dst_root
                    except (ValueError, TypeError, FileNotFoundError, OSError):
                        # Corrupted or stale managed bank; re-stage cleanly under lock.
                        pass
                elif any(dst_root.iterdir()):
                    raise ValueError(
                        f"Refusing to replace non-empty unmanaged directory without "
                        f"{MANIFEST_FILENAME}: {dst_root}."
                    )

            tmp_dir = Path(
                tempfile.mkdtemp(prefix=f".{dst_root.name}.stage-", dir=str(dst_root.parent))
            )
            registered_files = tuple(
                entry.path for entry in (*src_manifest.shards, *src_manifest.companion_files)
            )
            _copy_verified_bank_no_symlinks(src_root, tmp_dir, registered_files)
            load_and_verify_manifest(
                tmp_dir,
                verify_files=verify_sha256,
                allowed_splits=("train", "val", "test"),
                allow_saw_text=True,
                forbid_benchmark=False,
                expected_manifest_sha256=src_manifest.manifest_sha256,
            )

            if dst_root.exists():
                backup_dir = dst_root.parent / f".{dst_root.name}.old-{uuid.uuid4().hex}"
                os.rename(dst_root, backup_dir)
            os.rename(tmp_dir, dst_root)
            tmp_dir = None
            if backup_dir is not None and backup_dir.exists():
                shutil.rmtree(backup_dir)
                backup_dir = None
            return dst_root
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not dst_root.exists():
            os.rename(backup_dir, dst_root)
        raise
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
