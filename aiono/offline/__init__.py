"""Tier-2 offline shard bank contracts, staging, builders, and optional adapters."""

from .manifest import (
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA_VERSION,
    SUPPORTED_SPLITS,
    ShardBankReader,
    ShardFileEntry,
    ShardManifest,
    compute_file_sha256,
    compute_manifest_sha256,
    load_and_verify_manifest,
    write_shard_bank,
)
from .staging import stage_shard_bank_to_local

__all__ = [
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA_VERSION",
    "SUPPORTED_SPLITS",
    "ShardBankReader",
    "ShardFileEntry",
    "ShardManifest",
    "compute_file_sha256",
    "compute_manifest_sha256",
    "load_and_verify_manifest",
    "stage_shard_bank_to_local",
    "write_shard_bank",
]
