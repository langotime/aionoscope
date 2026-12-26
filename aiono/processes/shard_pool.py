"""Stage-3 GPU consumer node for prefetched Tier-2 offline shard banks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch

from ..core.types import ChannelContract
from ..core.utils import SAMPLES_PREFIX, utils_invalidate_oracle_meta
from ..offline.manifest import ShardBankReader
from ._scan import _autocast_device_type, _fp32_no_autocast
from ._tier1_common import emit_root_outputs, validate_tier1_dims
from .graph import (
    ProcessNode,
    ProcessOp,
    ProcessState,
    _record_required_history_len,
    _resolve_device,
)

if TYPE_CHECKING:
    from ..core.pipeline import SynthPipeline
    from ..datasets.hybrid import PrefetchedShardTensor


def apply_prefix_h_normalization(
    signal: torch.Tensor,
    *,
    history_len: int,
    std_floor: float = 1e-4,
) -> torch.Tensor:
    """Apply strictly causal prefix-``H`` mean/std normalization (zero future leakage).

    Uses a relative floor ``max(1e-6, std_floor * prefix.abs().amax())`` so
    genuinely flat constant lines stay unscaled (avoiding division blowup) while
    small-amplitude bounded physical dynamics (e.g. ``sir_epidemic``,
    ``thermal_rc``) are properly normalized.
    """
    if history_len < 2:
        raise ValueError(
            f"apply_prefix_h_normalization requires history_len >= 2, got {history_len}."
        )
    if signal.ndim != 3:
        raise ValueError(
            f"apply_prefix_h_normalization expects [B, C, T], got {tuple(signal.shape)}."
        )
    if signal.shape[2] <= history_len:
        raise ValueError(
            f"Signal length {signal.shape[2]} must exceed history_len={history_len}."
        )
    with torch.amp.autocast(device_type=_autocast_device_type(signal.device), enabled=False):
        work = signal.to(dtype=torch.float32)
        prefix = work[:, :, :history_len]  # [B, C, H]
        mean = prefix.mean(dim=-1, keepdim=True)  # [B, C, 1]
        std = prefix.std(dim=-1, unbiased=False, keepdim=True)  # [B, C, 1]
        prefix_scale = prefix.abs().amax(dim=-1, keepdim=True)  # [B, C, 1]
        floor = (std_floor * prefix_scale).clamp(min=1e-6)  # [B, C, 1]
        safe_std = torch.where(
            std > floor,
            std,
            torch.ones_like(std),
        )  # [B, C, 1]
        return (work - mean) / safe_std  # [B, C, T]


class BalancedHybridRouter(ProcessOp):
    """Deterministically route exact offline row counts or fractions to family 1.

    Enables zero-waste pre-sliced hybrid batches where Stage-2 NVMe prefetch
    reads strictly ``offline_count`` (or ``round(offline_fraction * batch_size)``
    for ``SuperBatchPool`` super-batches) rows without multinomial mismatches.
    """

    def __init__(
        self,
        *,
        offline_count: int | None = None,
        offline_fraction: float | None = None,
        family_key: str = "hybrid_source_id",
    ) -> None:
        super().__init__()
        if (offline_count is None) == (offline_fraction is None):
            raise ValueError(
                "BalancedHybridRouter requires exactly one of offline_count or offline_fraction."
            )
        if offline_count is not None:
            if isinstance(offline_count, bool) or not isinstance(offline_count, int) or offline_count < 0:
                raise ValueError(
                    f"offline_count must be a non-negative int, got {offline_count!r}."
                )
        if offline_fraction is not None:
            if (
                isinstance(offline_fraction, bool)
                or not isinstance(offline_fraction, (int, float))
                or not (0.0 <= float(offline_fraction) <= 1.0)
            ):
                raise ValueError(
                    f"offline_fraction must lie in [0, 1], got {offline_fraction!r}."
                )
        if not isinstance(family_key, str) or not family_key:
            raise ValueError(f"family_key must be a non-empty string, got {family_key!r}.")
        self.offline_count = offline_count
        self.offline_fraction = float(offline_fraction) if offline_fraction is not None else None
        self.family_key = family_key

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Assign a deterministic shuffled permutation with exact offline row count."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        if self.offline_fraction is not None:
            resolved_count = max(0, min(batch_size, int(round(self.offline_fraction * batch_size))))
        else:
            assert self.offline_count is not None
            resolved_count = self.offline_count
        if resolved_count > batch_size:
            raise ValueError(
                f"BalancedHybridRouter offline_count ({resolved_count}) exceeds "
                f"batch_size ({batch_size})."
            )
        base = torch.cat(
            [
                torch.zeros(batch_size - resolved_count, dtype=torch.int64, device=state.device),
                torch.ones(resolved_count, dtype=torch.int64, device=state.device),
            ]
        )  # [B]
        perm = torch.randperm(batch_size, generator=rng, device=state.device)
        state.data[self.family_key] = base[perm]
        return state


class ShardPoolProcessNode(ProcessNode):
    """Consume preloaded Tier-2 shard tensors inside a ``ProcessGraph`` on GPU.

    Verifies ``manifest_sha256`` (when pinned), ``plan_digest`` (when unsliced;
    full-batch digests are verified upfront in ``ProcessGraph.forward`` before
    ``PackedMixtureNode`` slices rows), pretraining split/``saw_text``/benchmark
    allowlists, exact ``[B, C_off, H + L]`` shape, device alignment, and
    finiteness. Applies optional causal prefix-``H`` scale normalization
    (opt-out via ``normalize_prefix_h=False`` for scale-carrying families).
    """

    def __init__(
        self,
        *,
        node_path: str,
        channels: int,
        seq_len: int,
        history_len: int = 0,
        expected_manifest_sha256: str | None = None,
        normalize_prefix_h: bool = True,
        std_floor: float = 1e-4,
        allowed_splits: tuple[str, ...] = ("train",),
        allow_saw_text: bool = False,
        forbid_benchmark: bool = True,
        fallback_bank_dir: str | Path | None = None,
        fallback_seed: int = 0,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
    ) -> None:
        super().__init__()
        if not isinstance(node_path, str) or not node_path or "/" in node_path:
            raise ValueError(
                f"node_path must be a non-empty string without '/', got {node_path!r}."
            )
        self.total_len = validate_tier1_dims(
            seq_len=seq_len, history_len=history_len, channels=channels
        )
        if normalize_prefix_h and history_len < 2:
            raise ValueError(
                "ShardPoolProcessNode(normalize_prefix_h=True) requires history_len >= 2; "
                f"got history_len={history_len}. Pass normalize_prefix_h=False to opt out."
            )
        if std_floor <= 0.0:
            raise ValueError(f"std_floor must be positive, got {std_floor}.")
        self.node_path = node_path
        self.channels = channels
        self.seq_len = seq_len
        self.history_len = history_len
        self.expected_manifest_sha256 = (
            expected_manifest_sha256.lower() if expected_manifest_sha256 is not None else None
        )
        self.normalize_prefix_h = bool(normalize_prefix_h)
        self.std_floor = float(std_floor)
        self.allowed_splits = tuple(allowed_splits)
        self.allow_saw_text = bool(allow_saw_text)
        self.forbid_benchmark = bool(forbid_benchmark)
        self.fallback_bank_dir = str(Path(fallback_bank_dir).resolve()) if fallback_bank_dir is not None else None
        self.fallback_seed = int(fallback_seed)
        self.out_key = out_key
        self.contract_out_key = contract_out_key

    def _load_fallback_shard(self, batch_size: int, device: torch.device) -> PrefetchedShardTensor:
        """Deterministic local CPU fallback strictly for explicitly configured unit tests."""
        assert self.fallback_bank_dir is not None
        from ..datasets.hybrid import HybridBatchPlanner, PrefetchedShardTensor

        with ShardBankReader(
            self.fallback_bank_dir,
            verify_files=True,
            allowed_splits=self.allowed_splits,
            allow_saw_text=self.allow_saw_text,
            forbid_benchmark=self.forbid_benchmark,
            expected_manifest_sha256=self.expected_manifest_sha256,
        ) as reader:
            planner = HybridBatchPlanner(
                manifest=reader.manifest,
                node_path=self.node_path,
                batch_size=batch_size,
                total_len=self.total_len,
                master_seed=self.fallback_seed,
            )
            plan = planner.plan_batch(epoch=0, global_batch_id=0)
            data = reader.read_batch(
                shard_ids=plan.shard_ids,
                local_row_ids=plan.local_row_ids,
                crop_offsets=plan.crop_offsets,
                crop_len=self.total_len,
            ).to(device=device)
            parent_tbl = reader.read_companion_tensor("parent_trajectory_ids")
            eq_tbl = reader.read_companion_tensor("equation_family_ids")
            return PrefetchedShardTensor(
                data=data,
                manifest_sha256=reader.manifest.manifest_sha256,
                plan_digest=plan.plan_digest,
                node_path=self.node_path,
                split=reader.manifest.split,
                saw_text=reader.manifest.saw_text,
                benchmark_tag=reader.manifest.benchmark_tag,
                shard_ids=plan.shard_ids,
                row_ids=plan.row_ids,
                local_row_ids=plan.local_row_ids,
                crop_offsets=plan.crop_offsets,
                has_oracle=reader.manifest.has_oracle,
                reuse_stats=plan.reuse_stats(),
                min_history_len=reader.manifest.min_history_len,
                parent_trajectory_ids=(
                    parent_tbl[plan.row_ids] if parent_tbl is not None else None
                ),
                equation_family_ids=(
                    eq_tbl[plan.row_ids] if eq_tbl is not None else None
                ),
            )

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Validate and emit a preloaded offline shard batch as ``latent`` + ``ChannelContract``."""
        from ..datasets.hybrid import PrefetchedShardTensor

        self._record_seed(state, rng)
        preloaded = state.preloaded_shards
        shard: PrefetchedShardTensor | None = None
        if preloaded is not None and self.node_path in preloaded:
            shard = preloaded[self.node_path]
        elif self.fallback_bank_dir is not None:
            shard = self._load_fallback_shard(state.batch_size, state.device)
        else:
            available = sorted(preloaded.keys()) if preloaded is not None else []
            raise ValueError(
                f"ShardPoolProcessNode({self.node_path!r}) missing preloaded shard tensor "
                f"(available={available}). Pass preloaded_shards=... to SynthPipeline.forward."
            )

        if not isinstance(shard, PrefetchedShardTensor):
            raise TypeError(
                f"preloaded_shards[{self.node_path!r}] must be PrefetchedShardTensor, "
                f"got {type(shard).__name__}."
            )
        if shard.node_path != self.node_path:
            raise ValueError(
                f"ShardPoolProcessNode({self.node_path!r}) received shard tagged "
                f"with node_path={shard.node_path!r}."
            )
        if self.expected_manifest_sha256 is not None and (
            shard.manifest_sha256.lower() != self.expected_manifest_sha256
        ):
            raise ValueError(
                f"ShardPoolProcessNode({self.node_path!r}) manifest_sha256 mismatch: "
                f"expected={self.expected_manifest_sha256}, got={shard.manifest_sha256}."
            )
        if shard.split not in self.allowed_splits:
            raise ValueError(
                f"ShardPoolProcessNode({self.node_path!r}) refused split={shard.split!r} "
                f"(allowed_splits={self.allowed_splits})."
            )
        if self.forbid_benchmark and shard.benchmark_tag is not None:
            raise ValueError(
                f"ShardPoolProcessNode({self.node_path!r}) refused benchmark-tagged bank "
                f"{shard.benchmark_tag!r}."
            )
        if not self.allow_saw_text and shard.saw_text:
            raise ValueError(
                f"ShardPoolProcessNode({self.node_path!r}) refused saw_text=True bank."
            )
        if self.history_len < shard.min_history_len:
            raise ValueError(
                f"ShardPoolProcessNode({self.node_path!r}) history_len={self.history_len} "
                f"is smaller than manifest min_history_len={shard.min_history_len}."
            )
        shard.verify_plan_digest()

        raw_x = shard.data
        expected_shape = (state.batch_size, self.channels, self.total_len)
        if tuple(raw_x.shape) != expected_shape:
            raise ValueError(
                f"ShardPoolProcessNode({self.node_path!r}) expected shape {expected_shape}, "
                f"got {tuple(raw_x.shape)}."
            )
        if not raw_x.is_floating_point():
            raise ValueError(
                f"ShardPoolProcessNode({self.node_path!r}) requires floating-point shard data, "
                f"got {raw_x.dtype}."
            )
        if _resolve_device(raw_x.device) != _resolve_device(state.device):
            raise ValueError(
                f"ShardPoolProcessNode({self.node_path!r}) shard device {raw_x.device} "
                f"does not match state device {state.device}."
            )
        if not bool(torch.isfinite(raw_x).all().item()):
            raise ValueError(
                f"ShardPoolProcessNode({self.node_path!r}) detected non-finite values in shard data."
            )

        if self.normalize_prefix_h:
            latent = apply_prefix_h_normalization(
                raw_x, history_len=self.history_len, std_floor=self.std_floor
            )  # [B, C_off, H + L]
            _record_required_history_len(state.meta, self.history_len)
        else:
            latent = raw_x.to(dtype=torch.float32)  # [B, C_off, H + L]

        emit_root_outputs(
            state,
            latent=latent,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )

        # Namespaced SAMPLES_PREFIX provenance (collected by ProcessGraph.forward).
        sample_base = f"{SAMPLES_PREFIX}/{self.node_path}"
        state.data[f"{sample_base}/manifest_sha256"] = shard.manifest_sha256
        state.data[f"{sample_base}/plan_digest"] = shard.plan_digest
        state.data[f"{sample_base}/shard_ids"] = shard.shard_ids
        state.data[f"{sample_base}/row_ids"] = shard.row_ids
        state.data[f"{sample_base}/crop_offsets"] = shard.crop_offsets
        state.data[f"{sample_base}/reuse_stats"] = dict(shard.reuse_stats)

        # Compact metadata mirror so provenance survives PackedMixtureNode scatter too.
        prov_entry: dict[str, Any] = {
            "manifest_sha256": shard.manifest_sha256,
            "plan_digest": shard.plan_digest,
            "parent_plan_digest": shard.parent_plan_digest,
            "split": shard.split,
            "saw_text": shard.saw_text,
            "has_oracle": shard.has_oracle,
            "shard_ids": shard.shard_ids,
            "row_ids": shard.row_ids,
            "crop_offsets": shard.crop_offsets,
            "reuse_stats": dict(shard.reuse_stats),
            "normalize_prefix_h": self.normalize_prefix_h,
        }
        if shard.parent_trajectory_ids is not None:
            prov_entry["parent_trajectory_ids"] = shard.parent_trajectory_ids
        if shard.equation_family_ids is not None:
            prov_entry["equation_family_ids"] = shard.equation_family_ids
        state.meta.setdefault("shard_provenance", {})[self.node_path] = prov_entry

        if shard.has_oracle:
            state.meta["has_oracle"] = True
            if "oracle_valid" not in state.meta:
                state.meta["oracle_valid"] = True
            if self.normalize_prefix_h:
                utils_invalidate_oracle_meta(
                    state.meta, reason=f"ShardPoolProcessNode({self.node_path}):normalize_prefix_h"
                )
        consumed = state.meta.setdefault("_consumed_preloaded_shards", [])
        if self.node_path not in consumed:
            consumed.append(self.node_path)
        return state


def build_hybrid_multivariate_pipeline(
    *,
    seq_len: int = 256,
    history_len: int = 64,
    channels: int = 4,
    offline_node_path: str = "offline",
    offline_expected_manifest_sha256: str | None = None,
    offline_normalize_prefix_h: bool = True,
    offline_banks: Sequence[Mapping[str, Any]] | None = None,
    online_weight: float = 0.5,
    offline_weight: float = 0.5,
    balanced_offline_count: int | None = None,
    balanced_offline_fraction: float | None = None,
    with_coupling: bool = True,
    use_v2_roots: bool = False,
    use_v2_couplings: bool = False,
    active_channels_range: tuple[int, int] | None = None,
    with_covariates: bool = False,
    covariate_roles: Sequence[str] | None = None,
    num_covariates: int = 4,
    multi_effect_prob: float = 0.0,
    target_forecast_proxy_prob: float = 0.0,
    with_calendar: bool = False,
    calendar_freq: str = "h",
    calendar_start_year_range: tuple[int, int] = (2000, 2025),
    calendar_pad_to_max_channels: bool = True,
    permute_channels: bool = False,
    origin_frac_range: tuple[float, float] = (0.35, 0.75),
    p_future_cut: float = 0.0,
    family_key: str = "hybrid_source_id",
    allowed_splits: tuple[str, ...] = ("train",),
    allow_saw_text: bool = False,
    forbid_benchmark: bool = True,
    schedule_mode: Literal["multinomial", "deterministic_quota"] = "multinomial",
    validate_branch_isolation: bool = True,
    validate_intermediate_contracts: bool = True,
    compute_provenance_digest: bool = True,
    pack_kernels: bool = False,
    pack_distributions: bool = False,
    pack_families: bool = False,
    edge_chunk_size: int | None = None,
) -> SynthPipeline:
    """Build a Stage-3 hybrid ``SynthPipeline`` mixing Tier-1 GPU + offline shards online.

    Composes:
      - ``online_weight > 0, offline_weight == 0`` (and no ``offline_banks``):
        Tier-1 GPU root mixture only.
      - ``online_weight == 0`` with one offline bank: ``ShardPoolProcessNode`` only.
      - Otherwise: ``PackedMixtureNode`` mixing optional ``"online"`` Tier-1 GPU
        roots with one or more ``ShardPoolProcessNode`` offline banks (single-bank
        legacy kwargs or multi-bank ``offline_banks`` specs).
      - Optional v2 17-root mixture (``use_v2_roots=True``), optional v2
        root-preserving 7-family coupling mixture (``use_v2_couplings=True``),
        optional Phase 2 covariates + optional calendar merge
        (``with_calendar=True``), single-shot ``HistoryCropNode``, and
        ``DenseLatentView`` (+ optional ``FutureCutoffView`` and
        ``VariatePermutationView``).
    """
    from ..offline.manifest import SUPPORTED_SPLITS
    from ..core.pipeline import SynthPipeline
    from ..views.artifacts import FutureCutoffView, VariatePermutationView
    from ..views.base import ViewChain
    from ..views.dense import DenseLatentView
    from .calendar import CalendarCovariateMergeNode, _CalendarCovariatesNode
    from .coupling import (
        CausalLaggedSCMNode,
        CointegrationCouplingNode,
        FunctionalCouplingNode,
        HistoryCropNode,
        IdentityCouplingNode,
        LinearFactorCouplingNode,
        RegimeCouplingNode,
        VariableChannelCountNode,
        _build_v2_coupling_mixture,
    )
    from .covariates import CovariateEffectsNode, CovariateForecastNode, LinkedDriversNode
    from .graph import PackedMixtureNode, ProcessGraph
    from .stochastic import _build_v2_root_mixture, build_tier1_root_mixture

    def _validate_finite_nonneg_weight(value: Any, *, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real finite number, got {type(value).__name__}.")
        out = float(value)
        if not math.isfinite(out) or out < 0.0:
            raise ValueError(f"{name} must be finite and non-negative, got {value!r}.")
        return out

    def _validate_bool_flag(value: Any, *, name: str) -> bool:
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a bool, got {type(value).__name__}.")
        return value

    def _validate_splits(value: Any, *, name: str) -> tuple[str, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
            raise TypeError(
                f"{name} must be a tuple or list of split names, got {type(value).__name__}."
            )
        splits = tuple(value)
        if not splits or any(not isinstance(s, str) or s not in SUPPORTED_SPLITS for s in splits):
            raise ValueError(
                f"{name} must be a non-empty subset of {SUPPORTED_SPLITS}, got {value!r}."
            )
        return splits

    online_w = _validate_finite_nonneg_weight(online_weight, name="online_weight")
    if isinstance(p_future_cut, bool) or not isinstance(p_future_cut, (int, float)):
        raise TypeError(f"p_future_cut must be a float in [0, 1], got {type(p_future_cut).__name__}.")
    if not math.isfinite(float(p_future_cut)) or p_future_cut < 0.0 or p_future_cut > 1.0:
        raise ValueError(f"p_future_cut must lie in [0, 1], got {p_future_cut}.")
    if with_calendar and not with_covariates:
        raise ValueError(
            "with_calendar=True requires with_covariates=True in build_hybrid_multivariate_pipeline."
        )
    if (multi_effect_prob != 0.0 or target_forecast_proxy_prob != 0.0) and not with_covariates:
        raise ValueError(
            "multi_effect_prob / target_forecast_proxy_prob require with_covariates=True "
            "in build_hybrid_multivariate_pipeline."
        )
    _validate_splits(allowed_splits, name="allowed_splits")
    _validate_bool_flag(allow_saw_text, name="allow_saw_text")
    _validate_bool_flag(forbid_benchmark, name="forbid_benchmark")
    _validate_bool_flag(offline_normalize_prefix_h, name="offline_normalize_prefix_h")

    allowed_bank_keys = frozenset(
        {
            "node_path",
            "weight",
            "expected_manifest_sha256",
            "normalize_prefix_h",
            "allowed_splits",
            "allow_saw_text",
            "forbid_benchmark",
        }
    )
    bank_specs: list[dict[str, Any]] = []
    if offline_banks is not None:
        if (
            offline_node_path != "offline"
            or offline_weight != 0.5
            or offline_expected_manifest_sha256 is not None
            or offline_normalize_prefix_h is not True
        ):
            raise ValueError(
                "Do not pass legacy single-bank args (offline_node_path, offline_weight, "
                "offline_expected_manifest_sha256, offline_normalize_prefix_h) together "
                "with offline_banks."
            )
        seen_paths: set[str] = set()
        for raw_spec in offline_banks:
            if not isinstance(raw_spec, Mapping):
                raise TypeError(
                    f"offline_banks entries must be mappings, got {type(raw_spec).__name__}."
                )
            unknown_keys = set(raw_spec.keys()) - allowed_bank_keys
            if unknown_keys:
                raise ValueError(
                    f"Unknown keys in offline_banks entry: {sorted(unknown_keys)}; "
                    f"allowed={sorted(allowed_bank_keys)}."
                )
            node_path = raw_spec.get("node_path")
            if not isinstance(node_path, str) or not node_path:
                raise ValueError(
                    f"offline_banks entry 'node_path' must be a non-empty str, got {node_path!r}."
                )
            if node_path == "online":
                raise ValueError("offline_banks node_path 'online' is reserved.")
            if node_path in seen_paths:
                raise ValueError(f"Duplicate node_path {node_path!r} in offline_banks.")
            seen_paths.add(node_path)
            b_weight = _validate_finite_nonneg_weight(
                raw_spec.get("weight", 1.0), name=f"offline_banks[{node_path!r}].weight"
            )
            exp_sha = raw_spec.get("expected_manifest_sha256")
            if exp_sha is not None and not isinstance(exp_sha, str):
                raise TypeError(
                    f"offline_banks[{node_path!r}].expected_manifest_sha256 must be str or None, "
                    f"got {type(exp_sha).__name__}."
                )
            norm_ph = _validate_bool_flag(
                raw_spec.get("normalize_prefix_h", True),
                name=f"offline_banks[{node_path!r}].normalize_prefix_h",
            )
            b_splits = _validate_splits(
                raw_spec.get("allowed_splits", allowed_splits),
                name=f"offline_banks[{node_path!r}].allowed_splits",
            )
            b_saw_text = _validate_bool_flag(
                raw_spec.get("allow_saw_text", allow_saw_text),
                name=f"offline_banks[{node_path!r}].allow_saw_text",
            )
            b_forbid_bench = _validate_bool_flag(
                raw_spec.get("forbid_benchmark", forbid_benchmark),
                name=f"offline_banks[{node_path!r}].forbid_benchmark",
            )
            if b_weight == 0.0:
                continue
            bank_specs.append(
                {
                    "node_path": node_path,
                    "weight": b_weight,
                    "expected_manifest_sha256": exp_sha,
                    "normalize_prefix_h": norm_ph,
                    "allowed_splits": b_splits,
                    "allow_saw_text": b_saw_text,
                    "forbid_benchmark": b_forbid_bench,
                }
            )
    else:
        offline_w = _validate_finite_nonneg_weight(offline_weight, name="offline_weight")
        if offline_w > 0.0 and online_w > 0.0 and offline_node_path == "online":
            raise ValueError(
                "offline_node_path 'online' is reserved when online_weight > 0 and offline_weight > 0."
            )
        if offline_w > 0.0:
            bank_specs.append(
                {
                    "node_path": offline_node_path,
                    "weight": offline_w,
                    "expected_manifest_sha256": offline_expected_manifest_sha256,
                    "normalize_prefix_h": offline_normalize_prefix_h,
                    "allowed_splits": allowed_splits,
                    "allow_saw_text": allow_saw_text,
                    "forbid_benchmark": forbid_benchmark,
                }
            )

    total_offline_weight = sum(spec["weight"] for spec in bank_specs)
    if not math.isfinite(online_w + total_offline_weight) or (online_w + total_offline_weight) <= 0.0:
        raise ValueError(
            f"online_weight ({online_w}) and offline bank weights ({total_offline_weight}) "
            "must be finite, non-negative, and have positive sum."
        )
    has_balanced = balanced_offline_count is not None or balanced_offline_fraction is not None
    if has_balanced:
        if len(bank_specs) > 1:
            raise ValueError(
                "balanced_offline_count / balanced_offline_fraction cannot be combined with "
                "multiple active offline banks."
            )
        if online_w == 0.0 and len(bank_specs) == 1:
            if (
                balanced_offline_fraction is not None
                and float(balanced_offline_fraction) != 1.0
            ) or (balanced_offline_count is not None and balanced_offline_count == 0):
                raise ValueError(
                    "online_weight=0 requires balanced_offline_fraction=1.0 when balancing."
                )
        elif not bank_specs:
            if (
                balanced_offline_fraction is not None
                and float(balanced_offline_fraction) != 0.0
            ) or (balanced_offline_count is not None and balanced_offline_count != 0):
                raise ValueError(
                    "Zero active offline banks require balanced_offline_count=0 or "
                    "balanced_offline_fraction=0.0 when balancing."
                )

    def _make_online_root(root_family_key: str) -> ProcessOp:
        if use_v2_roots:
            return _build_v2_root_mixture(
                seq_len=seq_len,
                history_len=history_len,
                channels=channels,
                family_key=root_family_key,
                schedule_mode=schedule_mode,
                validate_branch_isolation=validate_branch_isolation,
                validate_intermediate_contracts=validate_intermediate_contracts,
                pack_kernels=pack_kernels,
                pack_distributions=pack_distributions,
            )
        return build_tier1_root_mixture(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            family_key=root_family_key,
            schedule_mode=schedule_mode,
            validate_branch_isolation=validate_branch_isolation,
            validate_intermediate_contracts=validate_intermediate_contracts,
            pack_kernels=pack_kernels,
            pack_distributions=pack_distributions,
        )

    def _make_shard_node(spec: dict[str, Any]) -> ShardPoolProcessNode:
        return ShardPoolProcessNode(
            node_path=spec["node_path"],
            channels=channels,
            seq_len=seq_len,
            history_len=history_len,
            expected_manifest_sha256=spec["expected_manifest_sha256"],
            normalize_prefix_h=spec["normalize_prefix_h"],
            allowed_splits=spec["allowed_splits"],
            allow_saw_text=spec["allow_saw_text"],
            forbid_benchmark=spec["forbid_benchmark"],
        )

    ops: list[Any] = []
    if not bank_specs:
        ops.append(_make_online_root("online_root_family_id"))
    elif online_w == 0.0 and len(bank_specs) == 1:
        ops.append(_make_shard_node(bank_specs[0]))
    else:
        if balanced_offline_count is not None or balanced_offline_fraction is not None:
            ops.append(
                BalancedHybridRouter(
                    offline_count=balanced_offline_count,
                    offline_fraction=balanced_offline_fraction,
                    family_key=family_key,
                )
            )
        mix_families: dict[str, Any] = {}
        mix_weights: list[float] = []
        if online_w > 0.0:
            mix_families["online"] = _make_online_root("online_root_family_id")
            mix_weights.append(online_w)
        for spec in bank_specs:
            mix_families[spec["node_path"]] = _make_shard_node(spec)
            mix_weights.append(spec["weight"])
        ops.append(
            PackedMixtureNode(
                families=mix_families,
                weights=mix_weights,
                output_keys={"latent", "channel_contract"},
                family_key=family_key,
                history_len=history_len,
                schedule_mode=schedule_mode,
                validate_branch_isolation=validate_branch_isolation,
                validate_intermediate_contracts=validate_intermediate_contracts,
            )
        )

    if active_channels_range is not None:
        min_v, max_v = active_channels_range
        ops.append(
            VariableChannelCountNode(min_channels=min_v, max_channels=max_v)
        )

    if with_coupling and channels > 1:
        if use_v2_couplings:
            ops.append(
                _build_v2_coupling_mixture(
                    history_len=history_len,
                    include_identity=True,
                    family_key="coupling_family_id",
                    schedule_mode=schedule_mode,
                    validate_branch_isolation=validate_branch_isolation,
                    validate_intermediate_contracts=validate_intermediate_contracts,
                    compute_provenance_digest=compute_provenance_digest,
                )
            )
        else:
            ops.append(
                PackedMixtureNode(
                    families={
                        "identity": IdentityCouplingNode(),
                        "linear": LinearFactorCouplingNode(mode="power_law"),
                        "functional": FunctionalCouplingNode(),
                        "scm": CausalLaggedSCMNode(
                            history_len=history_len,
                            num_hops=2,
                            min_lag=1,
                            max_lag=8,
                            compute_provenance_digest=compute_provenance_digest,
                        ),
                        "coint": CointegrationCouplingNode(),
                        "regime": RegimeCouplingNode(lag=2),
                    },
                    output_keys={"latent", "channel_contract"},
                    family_key="coupling_family_id",
                    history_len=history_len,
                    schedule_mode=schedule_mode,
                    validate_branch_isolation=validate_branch_isolation,
                    validate_intermediate_contracts=validate_intermediate_contracts,
                )
            )

    if with_covariates:
        ops.append(
            LinkedDriversNode(
                seq_len=seq_len,
                history_len=history_len,
                roles=covariate_roles,
                num_covariates=num_covariates,
                origin_frac_range=origin_frac_range,
                pack_families=pack_families,
            )
        )
        if with_calendar:
            ops.extend(
                [
                    _CalendarCovariatesNode(
                        seq_len=seq_len,
                        history_len=history_len,
                        freq=calendar_freq,
                        start_year_range=calendar_start_year_range,
                        pad_to_max_channels=calendar_pad_to_max_channels,
                    ),
                    CalendarCovariateMergeNode(),
                ]
            )
        ops.extend(
            [
                CovariateEffectsNode(
                    history_len=history_len,
                    multi_effect_prob=multi_effect_prob,
                    target_forecast_proxy_prob=target_forecast_proxy_prob,
                    edge_chunk_size=edge_chunk_size,
                ),
                HistoryCropNode(history_len=history_len),
                CovariateForecastNode(),
            ]
        )
    elif history_len > 0:
        ops.append(HistoryCropNode(history_len=history_len))

    process = ProcessGraph(
        name="HybridMultivariateProcess",
        outputs={"latent", "channel_contract"},
        base_meta={
            "seq_len": seq_len,
            "history_len": history_len,
            "channels": channels,
            "online_weight": online_w,
            "offline_weight": total_offline_weight,
            "offline_banks": [spec["node_path"] for spec in bank_specs],
        },
        graph=ops,
        validate_intermediate_contracts=validate_intermediate_contracts,
    )
    if permute_channels:
        clean_view: Any = ViewChain(
            DenseLatentView(),
            VariatePermutationView(share_across_views=True),
            validate_intermediate_contracts=validate_intermediate_contracts,
        )
    else:
        clean_view = DenseLatentView()
    views: dict[str, Any] = {"clean": clean_view}
    if p_future_cut > 0.0:
        cutoff_steps: list[Any] = [
            DenseLatentView(),
            FutureCutoffView(p_future_cut=p_future_cut),
        ]
        if permute_channels:
            cutoff_steps.append(VariatePermutationView(share_across_views=True))
        views["cutoff"] = ViewChain(
            *cutoff_steps,
            validate_intermediate_contracts=validate_intermediate_contracts,
        )
    return SynthPipeline(
        process=process,
        views=views,
        validate_intermediate_contracts=validate_intermediate_contracts,
    )
