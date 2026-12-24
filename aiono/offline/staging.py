"""Idempotent atomic staging of immutable shard banks to local NVMe."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from .manifest import MANIFEST_FILENAME, load_and_verify_manifest


def stage_shard_bank_to_local(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    verify_sha256: bool = True,
) -> Path:
    """Stage an immutable shard bank from shared/network storage to local NVMe.

    Idempotent: if ``dst_dir`` already contains a complete bank whose
    ``manifest_sha256`` matches ``src_dir`` (and passes SHA-256 verification
    when ``verify_sha256=True``), no files are re-copied. Otherwise copies into
    a sibling temporary directory, verifies SHA-256 once on the staged copy,
    never mutates ``src_dir``, and atomically renames into ``dst_dir``.
    """
    src_root = Path(src_dir).resolve()
    dst_root = Path(dst_dir).resolve()

    if src_root == dst_root:
        load_and_verify_manifest(
            src_root,
            verify_files=verify_sha256,
            allowed_splits=("train", "val", "test"),
            allow_saw_text=True,
            forbid_benchmark=False,
        )
        return dst_root

    src_manifest = load_and_verify_manifest(
        src_root,
        verify_files=False,
        allowed_splits=("train", "val", "test"),
        allow_saw_text=True,
        forbid_benchmark=False,
    )

    if dst_root.exists() and (dst_root / MANIFEST_FILENAME).is_file():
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
        except (ValueError, FileNotFoundError, OSError):
            # Incomplete or stale local copy; re-stage cleanly below.
            pass

    dst_root.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(
        tempfile.mkdtemp(prefix=f".{dst_root.name}.stage-", dir=str(dst_root.parent))
    )
    backup_dir: Path | None = None
    try:
        shutil.copytree(src_root, tmp_dir, dirs_exist_ok=True)
        load_and_verify_manifest(
            tmp_dir,
            verify_files=verify_sha256,
            allowed_splits=("train", "val", "test"),
            allow_saw_text=True,
            forbid_benchmark=False,
            expected_manifest_sha256=src_manifest.manifest_sha256,
        )
        try:
            if dst_root.exists():
                backup_dir = dst_root.parent / f".{dst_root.name}.old-{os.getpid()}"
                if backup_dir.exists():
                    shutil.rmtree(backup_dir)
                os.rename(dst_root, backup_dir)
            os.rename(tmp_dir, dst_root)
            if backup_dir is not None and backup_dir.exists():
                shutil.rmtree(backup_dir)
        except OSError:
            # Handle concurrent stager finishing first by validating dst_root.
            if dst_root.exists() and (dst_root / MANIFEST_FILENAME).is_file():
                load_and_verify_manifest(
                    dst_root,
                    verify_files=verify_sha256,
                    allowed_splits=("train", "val", "test"),
                    allow_saw_text=True,
                    forbid_benchmark=False,
                    expected_manifest_sha256=src_manifest.manifest_sha256,
                )
                return dst_root
            raise
        return dst_root
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not dst_root.exists():
            os.rename(backup_dir, dst_root)
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
