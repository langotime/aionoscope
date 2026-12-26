"""Declarative frozen preset registry and external multi-stream batch scheduler.

Provides the unified Aionoscope v2.0 preset ladder across four strictly separated
categories (zero YAML/Hydra dependencies, pure deeply-immutable JSON-safe configs):

- ``narrow``: ablation and benchmark presets (``univariate_basic_v1``,
  ``univariate_rich``, ``multivariate_independent``, ``multivariate_coupled``,
  ``endogenous_past_only``, ``covariates_causal``, ``calendar_tabular_grouped``,
  ``long_range_precedent``).
- ``foundational``: pretraining presets (``foundational_ssl_streaming``,
  ``foundational_forecast_grouped``, ``foundational_hybrid_full``).
- ``domain``: domain-specific generators kept separate from foundational
  training (``domain_ecg_ptbxl``).
- ``eval``: evaluation presets — holdout-only ``eval_clean_ood_splits`` (zero
  oracle-invalidating views) and seed-generated spectrum benchmarks
  (``eval_rf_protocols``, ``eval_acoustic_formants``,
  ``eval_spectrogram_patterns``; these carry no oracle).

Downstream tracks (e.g. Track B signal/SCM/PFN presets) can register additional
presets cleanly via :func:`register_preset`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
import struct
from types import MappingProxyType
from typing import Any, Literal

import torch

from .benchmarks.aiono_basic_components import (
    AIONO_BASIC_COMPONENTS_BASELINE_SAMPLING_FREQUENCY_HZ,
    AionoBasicComponentsPeriodicConfig,
    resolve_aiono_basic_components_periodic_contract,
)
from .core.events import EventSchema
from .core.grouped_adapter import build_v2_ciproto_compatible_pipeline
from .core.pipeline import SynthPipeline
from .core.samplers import UniformSampler
from .offline.manifest import SUPPORTED_SPLITS
from .processes.calendar import (
    CalendarCovariateMergeNode,
    _CalendarCovariatesNode,
    validate_calendar_timeline_bounds,
)
from .processes.constant import ConstantLatentNode
from .processes.coupling import (
    HistoryCropNode,
    IdentityCouplingNode,
    VariableChannelCountNode,
    _build_v2_coupling_mixture,
)
from .processes.covariates import (
    CovariateEffectsNode,
    CovariateForecastNode,
    DEFAULT_DRIVER_FAMILIES,
    EXACT_FORECAST_FAMILIES,
    LinkedDriversNode,
    PostCouplingRolePlanner,
    SUPPORTED_DRIVER_FAMILIES,
    SUPPORTED_EFFECT_MODES,
)
from .processes.ecg import ECGProcess, ECGRhythmParams, ECGMorphologyParams
from .processes.graph import ProcessGraph
from .processes.long_range import (
    SUPPORTED_LONG_RANGE_EFFECT_MODES,
    build_v2_long_range_precedent_pipeline,
)
from .processes.nodes import (
    EnableComponentsNode,
    GateEventsByEnabledNode,
    SingleEventNode,
    UnionEventsNode,
)
from .processes.shard_pool import build_hybrid_multivariate_pipeline
from .processes.signal_scm import (
    build_foundational_signal_scm_pipeline,
    signal_scm_required_history,
)
from .processes.spectral import (
    SUPPORTED_ACOUSTIC_MODES,
    SUPPORTED_RF_MODULATIONS,
    SUPPORTED_SPECTROGRAM_PATTERNS,
    _worst_case_rf_half_edge,
    build_eval_acoustic_formants_pipeline,
    build_eval_rf_protocols_pipeline,
    build_eval_spectrogram_patterns_pipeline,
    resonator_burnin_history,
)
from .processes._tier1_common import validate_unique_names
from .processes.stochastic import _build_v2_root_mixture
from .kernels.ptbxl import make_ptbxl_kernel_bank, ptbxl_kernel_size
from .ptbxl import PTBXLLabelSetSampler, ptbxl_all_codes
from .views.artifacts import (
    CorrelatedDropoutView,
    FutureCutoffView,
    PersistentSampleHoldView,
    TargetEncodeCategoricalView,
    VariatePermutationView,
)
from .views.base import ViewChain
from .views.dense import DenseLatentView
from .views.ecg_leads import ECGLeadsView
from .views.events import EventImpulseView, KernelConvView
from .views.events_basic import EventRenderView
from .views.noise import GaussianNoiseView, RandomWalkNoiseView, UniformNoiseView
from .views.periodic import SawtoothWaveView, SineWaveView, SquareWaveView
from .views.trend import LinearTrendView, LogTrendView, QuadraticTrendView, SigmoidTrendView
from .views.units import NormalizeView
from .views.v2_views import (
    CausalTimeWarpView,
    CovariateDropoutView,
    LeadingHistoryPadView,
    ObservationLinkView,
    PatchMaskingView,
    PrefixCensorAmpModView,
    RandomCausalFilterView,
)

PresetCategory = Literal["narrow", "foundational", "domain", "eval"]
ContractMode = Literal["streaming_ssl", "forecast_grouped", "v1_benchmark", "raw_eval"]
ArtifactProfile = Literal["none", "light", "full"]

SUPPORTED_PRESET_CATEGORIES: tuple[PresetCategory, ...] = (
    "narrow",
    "foundational",
    "domain",
    "eval",
)
SUPPORTED_CONTRACT_MODES: tuple[ContractMode, ...] = (
    "streaming_ssl",
    "forecast_grouped",
    "v1_benchmark",
    "raw_eval",
)
SUPPORTED_ARTIFACT_PROFILES: tuple[ArtifactProfile, ...] = ("none", "light", "full")
PRESET_SCHEMA_VERSION = 1
_UINT64_MAX = (1 << 64) - 1

_DEFAULT_V2_ROLES: tuple[str, ...] = (
    "genuine_driver",
    "genuine_driver",
    "confounded_proxy",
    "consequence",
    "indirect_cause",
    "independent_decoy",
)
_CONFIG_KEYS = frozenset(
    {
        "name",
        "category",
        "version",
        "contract_mode",
        "kwargs",
        "recommended_pool_kwargs",
        "adapter_kwargs",
        "schema_version",
    }
)
HYBRID_FORECAST_STAGES: tuple[dict[str, Any], ...] = (
    {"seq_len": 256, "history_len": 128, "calendar_freq": "h"},
    {"seq_len": 512, "history_len": 128, "calendar_freq": "D"},
    {"seq_len": 1024, "history_len": 256, "calendar_freq": "15min"},
)
HYBRID_STREAMING_STAGES: tuple[dict[str, Any], ...] = (
    {"seq_len": 256, "history_len": 128},
    {"seq_len": 512, "history_len": 128},
    {"seq_len": 1024, "history_len": 256},
)
_DEFAULT_FOUNDATIONAL_OFFLINE_BANKS: tuple[dict[str, Any], ...] = (
    {"node_path": "ode", "weight": 0.12, "normalize_prefix_h": True},
    {"node_path": "gp", "weight": 0.08, "normalize_prefix_h": True},
)
_DEFAULT_EVAL_OOD_BANKS: tuple[dict[str, Any], ...] = (
    {"node_path": "ode", "weight": 0.4, "normalize_prefix_h": False},
    {"node_path": "gp", "weight": 0.3, "normalize_prefix_h": False},
    {"node_path": "varx", "weight": 0.3, "normalize_prefix_h": False},
)
_V1_COMPONENT_KEYS: tuple[str, ...] = (
    "constant",
    "gaussian_noise",
    "uniform_noise",
    "random_walk_noise",
    "linear_trend",
    "quadratic_trend",
    "log_trend",
    "sigmoid_trend",
    "sine",
    "sawtooth",
    "square",
    "spike",
    "level_change",
    "gaussian",
)


def _freeze_json(value: Any, *, field_name: str) -> Any:
    """Validate JSON-safety and return a deeply immutable representation."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must not contain non-finite float {value!r}.")
        return 0.0 if value == 0.0 else value
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json(item, field_name=f"{field_name}[{idx}]")
            for idx, item in enumerate(value)
        )
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{field_name} dict keys must be strings, got {type(key).__name__}."
                )
            out[key] = _freeze_json(item, field_name=f"{field_name}.{key}")
        return MappingProxyType(out)
    raise TypeError(
        f"{field_name} must be JSON-safe (None/bool/int/float/str/list/tuple/dict), "
        f"got {type(value).__name__}."
    )


def _thaw_json(value: Any) -> Any:
    """Convert a frozen JSON structure into fresh mutable ``dict`` / ``list`` containers."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_thaw_json(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    raise TypeError(f"Unexpected non-JSON value type {type(value).__name__}.")


def _normalize_override_numeric_type(value: Any, template: Any) -> Any:
    """Coerce int -> float when the preset default template is a float (so 0 and 0.0 hash identically)."""
    if (
        isinstance(template, float)
        and isinstance(value, int)
        and not isinstance(value, bool)
    ):
        return float(value)
    if isinstance(template, (list, tuple)) and isinstance(value, (list, tuple)) and len(template) == len(value):
        return [
            _normalize_override_numeric_type(v, t)
            for v, t in zip(value, template, strict=True)
        ]
    return value


def _require_nonempty_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}.")
    return value


def _require_bool(value: Any, *, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a bool, got {type(value).__name__}.")
    return value


def _require_int(
    value: Any,
    *,
    field_name: str,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{field_name} must be <= {maximum}, got {value}.")
    return value


def _require_prob(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a float in [0, 1], got {type(value).__name__}.")
    out = float(value)
    if not math.isfinite(out) or not (0.0 <= out <= 1.0):
        raise ValueError(f"{field_name} must lie in [0, 1], got {value!r}.")
    return out


def _require_nonneg_float(value: Any, *, field_name: str, strict: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a finite float, got {type(value).__name__}.")
    out = float(value)
    if not math.isfinite(out) or ((out <= 0.0) if strict else (out < 0.0)):
        op = ">" if strict else ">="
        raise ValueError(f"{field_name} must be finite and {op} 0, got {value!r}.")
    return out


def _require_pair_int(value: Any, *, field_name: str, minimum: int = 1) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field_name} must be a 2-element [low, high] sequence, got {value!r}.")
    lo = _require_int(value[0], field_name=f"{field_name}[0]", minimum=minimum)
    hi = _require_int(value[1], field_name=f"{field_name}[1]", minimum=minimum)
    if hi < lo:
        raise ValueError(f"{field_name} must satisfy high >= low, got ({lo}, {hi}).")
    return lo, hi


def _require_pair_float(
    value: Any,
    *,
    field_name: str,
    low_min: float | None = None,
    high_max: float | None = None,
    strict_low: bool = False,
    strict_high: bool = False,
) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field_name} must be a 2-element [low, high] sequence, got {value!r}.")
    raw_lo, raw_hi = value
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (raw_lo, raw_hi)):
        raise TypeError(f"{field_name} entries must be finite floats, got {value!r}.")
    lo, hi = float(raw_lo), float(raw_hi)
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
        raise ValueError(f"{field_name} must satisfy finite low <= high, got {value!r}.")
    if low_min is not None and ((lo <= low_min) if strict_low else (lo < low_min)):
        op = ">" if strict_low else ">="
        raise ValueError(f"{field_name}[0] must be {op} {low_min}, got {lo}.")
    if high_max is not None and ((hi >= high_max) if strict_high else (hi > high_max)):
        op = "<" if strict_high else "<="
        raise ValueError(f"{field_name}[1] must be {op} {high_max}, got {hi}.")
    return lo, hi


def _require_splits(
    value: Any,
    *,
    field_name: str,
    allowed: tuple[str, ...] = SUPPORTED_SPLITS,
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise TypeError(f"{field_name} must be a list/tuple of split names, got {type(value).__name__}.")
    splits = tuple(value)
    if not splits:
        raise ValueError(f"{field_name} must be non-empty.")
    bad = [s for s in splits if not isinstance(s, str) or s not in allowed]
    if bad:
        raise ValueError(f"{field_name} contains disallowed splits {bad}; allowed={allowed}.")
    return splits


@dataclass(frozen=True)
class PresetConfig:
    """Deeply immutable, JSON-safe configuration record describing one named preset."""

    name: str
    category: PresetCategory
    version: str
    contract_mode: ContractMode
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    recommended_pool_kwargs: Mapping[str, Any] = field(default_factory=dict)
    adapter_kwargs: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = PRESET_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_nonempty_str(self.name, field_name="PresetConfig.name")
        _require_nonempty_str(self.version, field_name="PresetConfig.version")
        if self.category not in SUPPORTED_PRESET_CATEGORIES:
            raise ValueError(
                f"PresetConfig.category must be one of {SUPPORTED_PRESET_CATEGORIES}, "
                f"got {self.category!r}."
            )
        if self.contract_mode not in SUPPORTED_CONTRACT_MODES:
            raise ValueError(
                f"PresetConfig.contract_mode must be one of {SUPPORTED_CONTRACT_MODES}, "
                f"got {self.contract_mode!r}."
            )
        _require_int(self.schema_version, field_name="PresetConfig.schema_version", minimum=1)
        if self.schema_version != PRESET_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported PresetConfig schema_version={self.schema_version}; "
                f"expected {PRESET_SCHEMA_VERSION}."
            )
        for mapping_name, mapping_val in (
            ("kwargs", self.kwargs),
            ("recommended_pool_kwargs", self.recommended_pool_kwargs),
            ("adapter_kwargs", self.adapter_kwargs),
        ):
            if not isinstance(mapping_val, Mapping):
                raise TypeError(
                    f"PresetConfig.{mapping_name} must be a Mapping, got {type(mapping_val).__name__}."
                )
            object.__setattr__(
                self,
                mapping_name,
                _freeze_json(mapping_val, field_name=f"PresetConfig.{mapping_name}"),
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a deep-copied mutable JSON-safe dictionary representation."""
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "category": self.category,
            "version": self.version,
            "contract_mode": self.contract_mode,
            "kwargs": _thaw_json(self.kwargs),
            "recommended_pool_kwargs": _thaw_json(self.recommended_pool_kwargs),
            "adapter_kwargs": _thaw_json(self.adapter_kwargs),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PresetConfig:
        """Structurally deserialize a ``PresetConfig`` from a mapping.

        Use :func:`build_preset` (or :func:`get_preset_config`) to run full
        registry, version, and contract validation before building a pipeline.
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"PresetConfig.from_dict expects a Mapping, got {type(data).__name__}.")
        keys = set(data.keys())
        missing = sorted(_CONFIG_KEYS - keys)
        unknown = sorted(keys - _CONFIG_KEYS)
        if missing or unknown:
            raise ValueError(
                f"PresetConfig.from_dict key mismatch: missing={missing}, unknown={unknown}."
            )
        for mapping_key in ("kwargs", "recommended_pool_kwargs", "adapter_kwargs"):
            if not isinstance(data[mapping_key], Mapping):
                raise TypeError(
                    f"PresetConfig.from_dict '{mapping_key}' must be a Mapping, "
                    f"got {type(data[mapping_key]).__name__}."
                )
        return cls(
            name=data["name"],
            category=data["category"],
            version=data["version"],
            contract_mode=data["contract_mode"],
            kwargs=data["kwargs"],
            recommended_pool_kwargs=data["recommended_pool_kwargs"],
            adapter_kwargs=data["adapter_kwargs"],
            schema_version=data["schema_version"],
        )

    def fingerprint(self) -> str:
        """Compute canonical SHA-256 hex digest over the serialized config."""
        canonical = json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BuiltPreset:
    """Materialized ``SynthPipeline`` paired with its frozen config and companion kwargs."""

    pipeline: SynthPipeline
    config: PresetConfig
    recommended_pool_kwargs: dict[str, Any]
    adapter_kwargs: dict[str, Any]


@dataclass(frozen=True)
class MultiStreamBatchSchedule:
    """Stateless external schedule selecting one homogeneous stage per ``global_batch_id``.

    Designed to live **outside** ``SuperBatchPool`` so every pooled batch stays
    strictly homogeneous in ``(seq_len, history_len, calendar_freq)`` for losses
    such as ``SIGReg`` and ``mmse_lw``.
    """

    stages: tuple[Mapping[str, Any], ...]
    weights: tuple[float, ...]
    seed: int = 0
    epoch: int = 0

    def __init__(
        self,
        stages: Sequence[Mapping[str, Any]],
        *,
        weights: Sequence[float] | None = None,
        seed: int = 0,
        epoch: int = 0,
    ) -> None:
        if isinstance(stages, (str, bytes)) or not isinstance(stages, Sequence) or not stages:
            raise ValueError("MultiStreamBatchSchedule requires a non-empty sequence of stage dicts.")
        frozen_stages: list[Mapping[str, Any]] = []
        for idx, stage in enumerate(stages):
            if not isinstance(stage, Mapping):
                raise TypeError(
                    f"MultiStreamBatchSchedule.stages[{idx}] must be a Mapping, "
                    f"got {type(stage).__name__}."
                )
            frozen_stages.append(
                _freeze_json(stage, field_name=f"MultiStreamBatchSchedule.stages[{idx}]")
            )
        if weights is None:
            norm_weights = tuple(1.0 / float(len(frozen_stages)) for _ in frozen_stages)
        else:
            if len(weights) != len(frozen_stages):
                raise ValueError(
                    f"weights length {len(weights)} must match stages length {len(frozen_stages)}."
                )
            raw_w: list[float] = []
            for idx, item in enumerate(weights):
                raw_w.append(
                    _require_nonneg_float(item, field_name=f"weights[{idx}]", strict=False)
                )
            total = sum(raw_w)
            if not math.isfinite(total) or total <= 0.0:
                raise ValueError("MultiStreamBatchSchedule weights must have positive finite sum.")
            norm_weights = tuple(val / total for val in raw_w)
        clean_seed = _require_int(
            seed, field_name="MultiStreamBatchSchedule.seed", minimum=0, maximum=_UINT64_MAX
        )
        clean_epoch = _require_int(
            epoch, field_name="MultiStreamBatchSchedule.epoch", minimum=0, maximum=_UINT64_MAX
        )
        object.__setattr__(self, "stages", tuple(frozen_stages))
        object.__setattr__(self, "weights", norm_weights)
        object.__setattr__(self, "seed", clean_seed)
        object.__setattr__(self, "epoch", clean_epoch)

    def select_index(self, global_batch_id: int) -> int:
        """Deterministically map ``(seed, epoch, global_batch_id)`` to a stage index."""
        batch_id = _require_int(
            global_batch_id,
            field_name="global_batch_id",
            minimum=0,
            maximum=_UINT64_MAX,
        )
        if len(self.stages) == 1:
            return 0
        payload = struct.pack("<QQQ", self.seed, self.epoch, batch_id)
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        unit = float(int.from_bytes(digest, "little") >> 11) / float(1 << 53)
        acc = 0.0
        for idx, prob in enumerate(self.weights):
            acc += prob
            if unit < acc:
                return idx
        return len(self.stages) - 1

    def select(self, global_batch_id: int) -> dict[str, Any]:
        """Return a deep-copied mutable stage override dict for ``global_batch_id``."""
        return _thaw_json(self.stages[self.select_index(global_batch_id)])


def _assert_contract_views(pipeline: SynthPipeline, *, preset_name: str, contract_mode: str) -> None:
    """Enforce structural view firewall invariants for all built-in and registered presets."""
    if contract_mode not in ("streaming_ssl", "forecast_grouped"):
        return
    for mod_name, module in pipeline.named_modules():
        if isinstance(module, NormalizeView):
            raise ValueError(
                f"Preset {preset_name!r} (contract_mode={contract_mode!r}) must not contain "
                f"NormalizeView (found at {mod_name!r})."
            )
        if contract_mode == "streaming_ssl":
            if isinstance(module, PrefixCensorAmpModView) and module.floor_mode == "origin_prefix":
                raise ValueError(
                    f"Preset {preset_name!r} (contract_mode='streaming_ssl') forbids "
                    f"PrefixCensorAmpModView(floor_mode='origin_prefix') at {mod_name!r}."
                )
            if isinstance(module, TargetEncodeCategoricalView) and module.mode == "history_only":
                raise ValueError(
                    f"Preset {preset_name!r} (contract_mode='streaming_ssl') forbids "
                    f"TargetEncodeCategoricalView(mode='history_only') at {mod_name!r}."
                )
            if (
                isinstance(module, LeadingHistoryPadView)
                and module.require_observed
                and module.min_history_len > 0
            ):
                raise ValueError(
                    f"Preset {preset_name!r} (contract_mode='streaming_ssl') forbids "
                    f"LeadingHistoryPadView(require_observed=True, min_history_len>0) at {mod_name!r}."
                )
            if isinstance(module, FutureCutoffView):
                raise ValueError(
                    f"Preset {preset_name!r} (contract_mode='streaming_ssl') forbids "
                    f"FutureCutoffView at {mod_name!r}."
                )
            if isinstance(module, ECGLeadsView) and not module.causal_only:
                raise ValueError(
                    f"Preset {preset_name!r} (contract_mode='streaming_ssl') forbids "
                    f"ECGLeadsView(causal_only=False) at {mod_name!r}."
                )


def _build_artifact_views(
    *,
    profile: ArtifactProfile,
    include_patch_mask: bool = True,
    patch_size: int = 16,
    require_observed_pad: bool = False,
    floor_mode: Literal["causal_expanding", "fixed", "origin_prefix"] = "causal_expanding",
    permute_channels: bool = False,
) -> list[Any]:
    if profile not in SUPPORTED_ARTIFACT_PROFILES:
        raise ValueError(
            f"Unsupported artifact_profile {profile!r}; allowed={SUPPORTED_ARTIFACT_PROFILES}."
        )
    steps: list[Any] = [DenseLatentView()]
    if profile == "light":
        steps.extend(
            [
                CorrelatedDropoutView(point_dropout_prob=0.05, block_prob=0.15, block_length=8),
                PersistentSampleHoldView(hold_prob=0.05),
            ]
        )
    elif profile == "full":
        steps.extend(
            [
                ObservationLinkView(
                    boxcox_prob=0.25,
                    mult_noise_prob=0.25,
                    unit_scale_prob=0.25,
                    count_obs_prob=0.10,
                ),
                PrefixCensorAmpModView(
                    censor_prob=0.20,
                    floor_mode=floor_mode,
                    amp_mod_prob=0.25,
                ),
                RandomCausalFilterView(filter_prob=0.20),
                CausalTimeWarpView(warp_prob=0.20),
                CorrelatedDropoutView(
                    point_dropout_prob=0.08,
                    block_prob=0.25,
                    block_length=12,
                    outage_prob=0.10,
                    outage_length=8,
                ),
                PersistentSampleHoldView(hold_prob=0.10),
            ]
        )
        if include_patch_mask:
            steps.append(
                PatchMaskingView(mask_prob=0.15, patch_size=patch_size, scope="history")
            )
        steps.append(
            LeadingHistoryPadView(
                pad_prob=0.15,
                min_history_len=8,
                require_observed=require_observed_pad,
            )
        )
    if permute_channels:
        steps.append(VariatePermutationView(share_across_views=True))
    return steps


def _wrap_view_steps(steps: list[Any], *, validate_intermediate_contracts: bool = True) -> Any:
    if len(steps) == 1:
        return steps[0]
    return ViewChain(*steps, validate_intermediate_contracts=validate_intermediate_contracts)


def _validate_streaming_overrides(name: str, kw: Mapping[str, Any], adapter_kw: Mapping[str, Any]) -> None:
    if kw.get("normalize", False):
        raise ValueError(
            f"Preset {name!r} (contract_mode='streaming_ssl') forbids normalize=True "
            "(NormalizeView sets firewall_has_origin_fitted_transform=True)."
        )
    if float(kw.get("p_future_cut", 0.0) or 0.0) > 0.0:
        raise ValueError(
            f"Preset {name!r} (contract_mode='streaming_ssl') forbids p_future_cut > 0."
        )
    if float(kw.get("known_future_prob", 0.0) or 0.0) > 0.0:
        raise ValueError(
            f"Preset {name!r} (contract_mode='streaming_ssl') forbids known_future_prob > 0."
        )
    kf_mask = kw.get("known_future_mask")
    if kf_mask is not None and any(bool(v) for v in kf_mask):
        raise ValueError(
            f"Preset {name!r} (contract_mode='streaming_ssl') forbids True in known_future_mask."
        )
    if kw.get("floor_mode") == "origin_prefix":
        raise ValueError(
            f"Preset {name!r} (contract_mode='streaming_ssl') forbids floor_mode='origin_prefix'."
        )
    if kw.get("target_encode_mode") == "history_only":
        raise ValueError(
            f"Preset {name!r} (contract_mode='streaming_ssl') forbids "
            "target_encode_mode='history_only'; use 'causal_expanding'."
        )
    if kw.get("require_observed_pad") is True:
        raise ValueError(
            f"Preset {name!r} (contract_mode='streaming_ssl') forbids require_observed_pad=True."
        )
    if "norm_scope" in kw and kw["norm_scope"] != "none":
        raise ValueError(
            f"Preset {name!r} (contract_mode='streaming_ssl') requires norm_scope='none', "
            f"got {kw['norm_scope']!r}."
        )
    if adapter_kw.get("norm_scope", "none") != "none":
        raise ValueError(
            f"Preset {name!r} (contract_mode='streaming_ssl') requires adapter norm_scope='none', "
            f"got {adapter_kw.get('norm_scope')!r}."
        )
    if adapter_kw.get("streaming") is False:
        raise ValueError(
            f"Preset {name!r} (contract_mode='streaming_ssl') forbids adapter streaming=False."
        )


def _validate_forecast_no_normalize(name: str, kw: Mapping[str, Any]) -> None:
    if kw.get("normalize", False):
        raise ValueError(
            f"Preset {name!r} (contract_mode='forecast_grouped') forbids normalize=True; "
            "to_grouped_forecast_batch owns reversible normalization."
        )


def _validate_role_dependencies(name: str, kw: Mapping[str, Any]) -> None:
    roles = kw.get("roles", ())
    if "indirect_cause" in roles and "genuine_driver" not in roles:
        raise ValueError(
            f"Preset {name!r} role 'indirect_cause' requires at least one 'genuine_driver' in roles."
        )
    if float(kw.get("target_forecast_proxy_prob", 0.0)) > 0.0 and "confounded_proxy" not in roles:
        raise ValueError(
            f"Preset {name!r} target_forecast_proxy_prob > 0 requires at least one "
            "'confounded_proxy' in roles."
        )


def _validate_univariate_basic_v1(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    seq_len = _require_int(kw["seq_len"], field_name="seq_len", minimum=2)
    sample_rate = _require_int(
        kw["sampling_frequency_hz"], field_name="sampling_frequency_hz", minimum=1
    )
    _require_int(
        kw["num_enabled"],
        field_name="num_enabled",
        minimum=1,
        maximum=len(_V1_COMPONENT_KEYS),
    )
    _require_bool(kw["normalize"], field_name="normalize")
    resolve_aiono_basic_components_periodic_contract(
        seq_len=seq_len,
        sampling_frequency_hz=sample_rate,
        config=AionoBasicComponentsPeriodicConfig.v1(),
    )


def _build_univariate_basic_v1(cfg: PresetConfig) -> SynthPipeline:
    """Build the canonical 14-component ``aiono_basic_components/v1`` benchmark pipeline."""
    kw = cfg.kwargs
    seq_len = int(kw["seq_len"])
    sample_rate_hz = int(kw["sampling_frequency_hz"])
    num_enabled = int(kw["num_enabled"])
    normalize = bool(kw["normalize"])

    periodic_contract = resolve_aiono_basic_components_periodic_contract(
        seq_len=seq_len,
        sampling_frequency_hz=sample_rate_hz,
        config=AionoBasicComponentsPeriodicConfig.v1(),
    )
    component_keys = list(_V1_COMPONENT_KEYS)
    schema = EventSchema(
        type_names=["spike", "level_change", "gaussian"],
        param_names=["amplitude", "sigma_sec"],
        time_unit="samples",
    )
    event_time_min = int(seq_len * 0.15)
    event_time_max = int(seq_len * 0.85)
    process = ProcessGraph(
        name="BasicComponentsProcess",
        outputs={"latent", "events"},
        base_meta={
            "seq_len": seq_len,
            "sample_rate_hz": float(sample_rate_hz),
            "component_keys": component_keys,
            "num_enabled": num_enabled,
            **periodic_contract.manifest_fields(),
        },
        graph=[
            EnableComponentsNode(component_keys=component_keys, num_enabled=num_enabled),
            ConstantLatentNode(
                seq_len=seq_len,
                channels=1,
                value=UniformSampler(-1.0, 1.0),
                enabled_key="constant",
                out_key="latent",
            ),
            SingleEventNode(
                seq_len=seq_len,
                schema=schema,
                type_name="spike",
                time_min=event_time_min,
                time_max=event_time_max,
                amplitude=UniformSampler(0.8, 1.2),
                amplitude_param="amplitude",
                out_key="spike",
            ),
            GateEventsByEnabledNode(in_key="spike", enabled_key="spike", out_key="spike.gated"),
            SingleEventNode(
                seq_len=seq_len,
                schema=schema,
                type_name="level_change",
                time_min=event_time_min,
                time_max=event_time_max,
                amplitude=UniformSampler(-1.0, 1.0),
                amplitude_param="amplitude",
                out_key="level_change",
            ),
            GateEventsByEnabledNode(
                in_key="level_change", enabled_key="level_change", out_key="level_change.gated"
            ),
            SingleEventNode(
                seq_len=seq_len,
                schema=schema,
                type_name="gaussian",
                time_min=event_time_min,
                time_max=event_time_max,
                amplitude=UniformSampler(-1.0, 1.0),
                amplitude_param="amplitude",
                extra_params={"sigma_sec": UniformSampler(0.01, 0.06)},
                out_key="gaussian",
            ),
            GateEventsByEnabledNode(
                in_key="gaussian", enabled_key="gaussian", out_key="gaussian.gated"
            ),
            UnionEventsNode(
                in_keys=["spike.gated", "level_change.gated", "gaussian.gated"],
                out_key="events",
            ),
        ],
    )
    view_steps: list[Any] = [
        EventRenderView(
            seq_len=seq_len,
            amplitude_param="amplitude",
            rounding="nearest",
            sigma_sec_param="sigma_sec",
        ),
        GaussianNoiseView(noise_std=UniformSampler(0.02, 0.15), enabled_key="gaussian_noise"),
        UniformNoiseView(amplitude=UniformSampler(0.05, 0.25), enabled_key="uniform_noise"),
        RandomWalkNoiseView(step_std=UniformSampler(0.01, 0.08), enabled_key="random_walk_noise"),
        LinearTrendView(
            seq_len=seq_len,
            slope=UniformSampler(-2.0, 2.0),
            intercept=UniformSampler(-0.5, 0.5),
            enabled_key="linear_trend",
        ),
        QuadraticTrendView(
            seq_len=seq_len,
            a=UniformSampler(-4.0, 4.0),
            b=UniformSampler(-2.0, 2.0),
            c=UniformSampler(-0.5, 0.5),
            enabled_key="quadratic_trend",
        ),
        LogTrendView(
            seq_len=seq_len,
            amplitude=UniformSampler(-2.0, 2.0),
            offset=UniformSampler(-0.5, 0.5),
            epsilon=1e-3,
            enabled_key="log_trend",
        ),
        SigmoidTrendView(
            seq_len=seq_len,
            amplitude=UniformSampler(-2.0, 2.0),
            center=UniformSampler(0.2, 0.8),
            sharpness=UniformSampler(5.0, 20.0),
            offset=UniformSampler(-0.5, 0.5),
            enabled_key="sigmoid_trend",
        ),
        SineWaveView(
            seq_len=seq_len,
            **periodic_contract.signal("sine").view_kwargs(),
            enabled_key="sine",
        ),
        SawtoothWaveView(
            seq_len=seq_len,
            **periodic_contract.signal("sawtooth").view_kwargs(),
            enabled_key="sawtooth",
        ),
        SquareWaveView(
            seq_len=seq_len,
            **periodic_contract.signal("square").view_kwargs(),
            enabled_key="square",
        ),
    ]
    if normalize:
        view_steps.append(NormalizeView())
    return SynthPipeline(process=process, views={"mix": ViewChain(*view_steps)})


def _validate_univariate_rich(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    _require_int(kw["seq_len"], field_name="seq_len", minimum=16)
    _require_int(kw["history_len"], field_name="history_len", minimum=0)
    if kw["artifact_profile"] not in SUPPORTED_ARTIFACT_PROFILES:
        raise ValueError(
            f"artifact_profile must be one of {SUPPORTED_ARTIFACT_PROFILES}, "
            f"got {kw['artifact_profile']!r}."
        )
    _require_bool(kw["mixup"], field_name="mixup")
    _require_bool(kw["normalize"], field_name="normalize")


def _build_univariate_rich(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    seq_len = int(kw["seq_len"])
    history_len = int(kw["history_len"])
    ops: list[Any] = [
        _build_v2_root_mixture(
            seq_len=seq_len,
            history_len=history_len,
            channels=1,
            dirichlet_mixup_prob=(0.35 if kw["mixup"] else 0.0),
        )
    ]
    if history_len > 0:
        ops.append(HistoryCropNode(history_len=history_len))
    process = ProcessGraph(
        name="UnivariateRichV2Process",
        outputs={"latent", "channel_contract"},
        base_meta={
            "seq_len": seq_len,
            "history_len": history_len,
            "artifact_profile": kw["artifact_profile"],
            "mixup": bool(kw["mixup"]),
        },
        graph=ops,
    )
    steps = _build_artifact_views(
        profile=kw["artifact_profile"],
        include_patch_mask=(seq_len >= 16),
        patch_size=min(16, seq_len),
        require_observed_pad=False,
        floor_mode="causal_expanding",
        permute_channels=False,
    )
    return SynthPipeline(process=process, views={"clean": _wrap_view_steps(steps)})


def _validate_mv_common(cfg: PresetConfig, *, require_min_history: bool) -> None:
    kw = cfg.kwargs
    _require_int(kw["seq_len"], field_name="seq_len", minimum=16)
    min_hist = 16 if require_min_history else 0
    _require_int(kw["history_len"], field_name="history_len", minimum=min_hist)
    channels = _require_int(kw["channels"], field_name="channels", minimum=1)
    if kw["active_channels_range"] is not None:
        _, hi = _require_pair_int(
            kw["active_channels_range"], field_name="active_channels_range", minimum=1
        )
        if hi > channels:
            raise ValueError(
                f"active_channels_range high ({hi}) exceeds channels ({channels})."
            )
    _require_bool(kw["permute_channels"], field_name="permute_channels")
    _require_bool(kw["normalize"], field_name="normalize")


def _build_mv_independent(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    seq_len = int(kw["seq_len"])
    history_len = int(kw["history_len"])
    channels = int(kw["channels"])
    ops: list[Any] = [
        _build_v2_root_mixture(seq_len=seq_len, history_len=history_len, channels=channels)
    ]
    if kw["active_channels_range"] is not None:
        lo, hi = kw["active_channels_range"]
        ops.append(VariableChannelCountNode(min_channels=int(lo), max_channels=int(hi)))
    ops.append(IdentityCouplingNode())
    if history_len > 0:
        ops.append(HistoryCropNode(history_len=history_len))
    process = ProcessGraph(
        name="MultivariateIndependentV2Process",
        outputs={"latent", "channel_contract"},
        base_meta={"seq_len": seq_len, "history_len": history_len, "channels": channels},
        graph=ops,
    )
    steps: list[Any] = [DenseLatentView()]
    if kw["permute_channels"]:
        steps.append(VariatePermutationView(share_across_views=True))
    return SynthPipeline(process=process, views={"clean": _wrap_view_steps(steps)})


def _validate_mv_coupled(cfg: PresetConfig) -> None:
    _validate_mv_common(cfg, require_min_history=True)
    _require_int(cfg.kwargs["channels"], field_name="channels", minimum=2)
    _require_bool(cfg.kwargs["include_identity"], field_name="include_identity")


def _build_mv_coupled(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    seq_len = int(kw["seq_len"])
    history_len = int(kw["history_len"])
    channels = int(kw["channels"])
    ops: list[Any] = [
        _build_v2_root_mixture(seq_len=seq_len, history_len=history_len, channels=channels)
    ]
    if kw["active_channels_range"] is not None:
        lo, hi = kw["active_channels_range"]
        ops.append(VariableChannelCountNode(min_channels=int(lo), max_channels=int(hi)))
    ops.append(
        _build_v2_coupling_mixture(
            history_len=history_len,
            include_identity=bool(kw["include_identity"]),
        )
    )
    ops.append(HistoryCropNode(history_len=history_len))
    process = ProcessGraph(
        name="MultivariateCoupledV2Process",
        outputs={"latent", "channel_contract"},
        base_meta={
            "seq_len": seq_len,
            "history_len": history_len,
            "channels": channels,
            "include_identity": bool(kw["include_identity"]),
        },
        graph=ops,
    )
    steps: list[Any] = [DenseLatentView()]
    if kw["permute_channels"]:
        steps.append(VariatePermutationView(share_across_views=True))
    return SynthPipeline(process=process, views={"clean": _wrap_view_steps(steps)})


def _validate_endogenous_past_only(cfg: PresetConfig) -> None:
    _validate_mv_common(cfg, require_min_history=True)
    _require_int(cfg.kwargs["channels"], field_name="channels", minimum=2)
    _require_pair_float(
        cfg.kwargs["origin_frac_range"],
        field_name="origin_frac_range",
        low_min=0.0,
        high_max=1.0,
        strict_low=True,
        strict_high=True,
    )
    t_prob = float(cfg.kwargs["target_prob"])
    if isinstance(cfg.kwargs["target_prob"], bool) or not (0.0 < t_prob < 1.0):
        raise ValueError(f"target_prob must lie in (0, 1), got {cfg.kwargs['target_prob']!r}.")
    _require_prob(cfg.kwargs["known_future_prob"], field_name="known_future_prob")


def _build_endogenous_past_only(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    seq_len = int(kw["seq_len"])
    history_len = int(kw["history_len"])
    channels = int(kw["channels"])
    active_range = (
        tuple(int(v) for v in kw["active_channels_range"])
        if kw["active_channels_range"] is not None
        else (1, channels)
    )
    ops: list[Any] = [
        _build_v2_root_mixture(seq_len=seq_len, history_len=history_len, channels=channels),
        VariableChannelCountNode(min_channels=active_range[0], max_channels=active_range[1]),
        _build_v2_coupling_mixture(
            history_len=history_len,
            include_identity=True,
            compute_provenance_digest=True,
        ),
        PostCouplingRolePlanner(
            seq_len=seq_len,
            history_len=history_len,
            target_prob=float(kw["target_prob"]),
            known_future_prob=float(kw["known_future_prob"]),
            origin_frac_range=tuple(float(v) for v in kw["origin_frac_range"]),
        ),
        HistoryCropNode(history_len=history_len),
    ]
    process = ProcessGraph(
        name="EndogenousPastOnlyV2Process",
        outputs={"latent", "channel_contract"},
        base_meta={
            "seq_len": seq_len,
            "history_len": history_len,
            "channels": channels,
            "active_channels_range": list(active_range),
        },
        graph=ops,
    )
    steps: list[Any] = [DenseLatentView()]
    if kw["permute_channels"]:
        steps.append(VariatePermutationView(share_across_views=True))
    return SynthPipeline(process=process, views={"clean": _wrap_view_steps(steps)})


def _validate_covariates_causal(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    _require_int(kw["seq_len"], field_name="seq_len", minimum=16)
    _require_int(kw["history_len"], field_name="history_len", minimum=16)
    num_targets = _require_int(kw["num_targets"], field_name="num_targets", minimum=1)
    if kw["active_channels_range"] is not None:
        _, hi = _require_pair_int(
            kw["active_channels_range"], field_name="active_channels_range", minimum=1
        )
        if hi > num_targets:
            raise ValueError(
                f"active_channels_range high ({hi}) exceeds num_targets ({num_targets})."
            )
    _require_prob(kw["multi_effect_prob"], field_name="multi_effect_prob")
    _require_prob(kw["target_forecast_proxy_prob"], field_name="target_forecast_proxy_prob")
    _require_prob(kw["p_future_cut"], field_name="p_future_cut")
    _require_pair_float(
        kw["origin_frac_range"], field_name="origin_frac_range", low_min=0.0, high_max=1.0
    )
    _require_bool(kw["permute_channels"], field_name="permute_channels")
    _require_bool(kw["with_coupling"], field_name="with_coupling")
    _require_bool(kw["enable_lead"], field_name="enable_lead")
    _require_bool(kw["normalize"], field_name="normalize")
    _validate_role_dependencies(cfg.name, kw)


def _build_covariates_causal(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    seq_len = int(kw["seq_len"])
    history_len = int(kw["history_len"])
    num_targets = int(kw["num_targets"])
    active_range = (
        tuple(int(v) for v in kw["active_channels_range"])
        if kw["active_channels_range"] is not None
        else (1, num_targets)
    )
    roles = tuple(kw["roles"])
    ops: list[Any] = [
        _build_v2_root_mixture(seq_len=seq_len, history_len=history_len, channels=num_targets),
        VariableChannelCountNode(min_channels=active_range[0], max_channels=active_range[1]),
    ]
    if kw["with_coupling"] and num_targets > 1:
        ops.append(_build_v2_coupling_mixture(history_len=history_len, include_identity=True))
    ops.extend(
        [
            LinkedDriversNode(
                seq_len=seq_len,
                history_len=history_len,
                roles=roles,
                families=tuple(kw["driver_families"]),
                origin_frac_range=tuple(float(v) for v in kw["origin_frac_range"]),
            ),
            CovariateEffectsNode(
                history_len=history_len,
                modes=tuple(kw["effect_modes"]),
                enable_lead=bool(kw["enable_lead"]),
                multi_effect_prob=float(kw["multi_effect_prob"]),
                target_forecast_proxy_prob=float(kw["target_forecast_proxy_prob"]),
            ),
            HistoryCropNode(history_len=history_len),
            CovariateForecastNode(
                ar_phi_range=tuple(float(v) for v in kw["forecast_ar_phi_range"]),
                sigma_base_range=tuple(float(v) for v in kw["forecast_sigma_base_range"]),
                growth_exp_range=tuple(float(v) for v in kw["forecast_growth_exp_range"]),
                gain_range=tuple(float(v) for v in kw["forecast_gain_range"]),
                offset_range=tuple(float(v) for v in kw["forecast_offset_range"]),
                keep_exact_families=tuple(kw["keep_exact_families"]),
            ),
        ]
    )
    process = ProcessGraph(
        name="CovariatesCausalV2Process",
        outputs={"latent", "channel_contract"},
        base_meta={
            "seq_len": seq_len,
            "history_len": history_len,
            "num_targets": num_targets,
            "num_covariates": len(roles),
            "active_channels_range": list(active_range),
        },
        graph=ops,
    )
    clean_steps: list[Any] = [DenseLatentView()]
    if kw["permute_channels"]:
        clean_steps.append(VariatePermutationView(share_across_views=True))
    views: dict[str, Any] = {"clean": _wrap_view_steps(clean_steps)}
    p_cut = float(kw["p_future_cut"])
    if p_cut > 0.0:
        cut_steps: list[Any] = [DenseLatentView(), FutureCutoffView(p_future_cut=p_cut)]
        if kw["permute_channels"]:
            cut_steps.append(VariatePermutationView(share_across_views=True))
        views["cutoff"] = _wrap_view_steps(cut_steps)
    return SynthPipeline(process=process, views=views)


def _validate_calendar_tabular_grouped(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    seq_len = _require_int(kw["seq_len"], field_name="seq_len", minimum=16)
    history_len = _require_int(kw["history_len"], field_name="history_len", minimum=16)
    _require_int(kw["num_targets"], field_name="num_targets", minimum=1)
    y_lo, y_hi = _require_pair_int(kw["start_year_range"], field_name="start_year_range", minimum=1)
    validate_calendar_timeline_bounds(
        freq=kw["freq"],
        history_len=history_len,
        seq_len=seq_len,
        start_year_range=(y_lo, y_hi),
    )
    _require_prob(kw["p_future_cut"], field_name="p_future_cut")
    _require_bool(kw["normalize"], field_name="normalize")
    if kw["target_encode_mode"] not in (None, "history_only", "causal_expanding"):
        raise ValueError(
            "target_encode_mode must be None, 'history_only', or 'causal_expanding', "
            f"got {kw['target_encode_mode']!r}."
        )
    _validate_role_dependencies(cfg.name, kw)


def _build_calendar_tabular_grouped(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    return build_v2_ciproto_compatible_pipeline(
        seq_len=int(kw["seq_len"]),
        history_len=int(kw["history_len"]),
        num_targets=int(kw["num_targets"]),
        freq=str(kw["freq"]),
        start_year_range=(int(kw["start_year_range"][0]), int(kw["start_year_range"][1])),
        roles=tuple(kw["roles"]),
        driver_families=tuple(kw["driver_families"]),
        effect_modes=tuple(kw["effect_modes"]),
        origin_frac_range=tuple(float(v) for v in kw["origin_frac_range"]),
        enable_lead=bool(kw["enable_lead"]),
        with_coupling=bool(kw["with_coupling"]),
        active_channels_range=(
            tuple(int(v) for v in kw["active_channels_range"])
            if kw["active_channels_range"] is not None
            else None
        ),
        permute_channels=bool(kw["permute_channels"]),
        p_future_cut=float(kw["p_future_cut"]),
        target_encode_mode=kw["target_encode_mode"],
        prior_weight=float(kw["prior_weight"]),
        cat_num_classes_range=(
            int(kw["cat_num_classes_range"][0]),
            int(kw["cat_num_classes_range"][1]),
        ),
        pad_calendar_channels=bool(kw["pad_calendar_channels"]),
    )


def _validate_long_range_precedent(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    seq_len = _require_int(kw["seq_len"], field_name="seq_len", minimum=128)
    horizon = kw["horizon"]
    if horizon is not None:
        h_int = _require_int(horizon, field_name="horizon", minimum=1)
        if h_int >= seq_len:
            raise ValueError(f"horizon ({h_int}) must be < seq_len ({seq_len}).")
        if kw["origin_frac_range"] is not None:
            raise ValueError(
                "long_range_precedent accepts origin_frac_range only when horizon=None "
                "(when horizon is set, origin is pinned to seq_len - horizon)."
            )
    else:
        if kw["origin_frac_range"] is None:
            raise ValueError("long_range_precedent requires origin_frac_range when horizon=None.")
        _require_pair_float(
            kw["origin_frac_range"],
            field_name="origin_frac_range",
            low_min=0.0,
            high_max=1.0,
            strict_low=True,
            strict_high=True,
        )
    _require_int(kw["num_targets"], field_name="num_targets", minimum=1)
    _require_int(kw["num_genuine_precedents"], field_name="num_genuine_precedents", minimum=1)
    _require_int(kw["num_distractor_precedents"], field_name="num_distractor_precedents", minimum=0)
    _require_int(kw["chunk_size"], field_name="chunk_size", minimum=64)
    w_lo, w_hi = _require_pair_int(kw["width_range"], field_name="width_range", minimum=1)
    if kw["distance_range"] is not None:
        _require_pair_int(kw["distance_range"], field_name="distance_range", minimum=1)
    else:
        del w_lo
        if seq_len - w_hi < 100:
            raise ValueError(
                f"long_range_precedent seq_len={seq_len} is too small for default width_range={kw['width_range']}."
            )
    _require_prob(kw["post_event_prob"], field_name="post_event_prob")
    _require_prob(kw["p_future_cut"], field_name="p_future_cut")
    _require_bool(kw["normalize"], field_name="normalize")


def _build_long_range_precedent(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    seq_len = int(kw["seq_len"])
    horizon = kw["horizon"]
    w_hi = int(kw["width_range"][1])
    dist_range = (
        (int(kw["distance_range"][0]), int(kw["distance_range"][1]))
        if kw["distance_range"] is not None
        else (min(100, seq_len - w_hi), min(1_000_000, seq_len - w_hi))
    )
    origin_frac = (
        tuple(float(v) for v in kw["origin_frac_range"])
        if kw["origin_frac_range"] is not None
        else (0.75, 0.95)
    )
    return build_v2_long_range_precedent_pipeline(
        seq_len=seq_len,
        horizon=(int(horizon) if horizon is not None else None),
        origin_frac_range=origin_frac,
        num_targets=int(kw["num_targets"]),
        num_genuine_precedents=int(kw["num_genuine_precedents"]),
        num_distractor_precedents=int(kw["num_distractor_precedents"]),
        chunk_size=int(kw["chunk_size"]),
        distance_range=dist_range,
        width_range=(int(kw["width_range"][0]), int(kw["width_range"][1])),
        post_event_prob=float(kw["post_event_prob"]),
        effect_modes=tuple(kw["effect_modes"]),
        permute_channels=bool(kw["permute_channels"]),
        p_future_cut=float(kw["p_future_cut"]),
    )


def _validate_foundational_ssl_streaming(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    _require_int(kw["seq_len"], field_name="seq_len", minimum=16)
    _require_int(kw["history_len"], field_name="history_len", minimum=16)
    num_targets = _require_int(kw["num_targets"], field_name="num_targets", minimum=2)
    if kw["active_channels_range"] is not None:
        _, hi = _require_pair_int(
            kw["active_channels_range"], field_name="active_channels_range", minimum=1
        )
        if hi > num_targets:
            raise ValueError(
                f"active_channels_range high ({hi}) exceeds num_targets ({num_targets})."
            )
    if kw["artifact_profile"] not in SUPPORTED_ARTIFACT_PROFILES:
        raise ValueError(
            f"artifact_profile must be one of {SUPPORTED_ARTIFACT_PROFILES}, "
            f"got {kw['artifact_profile']!r}."
        )
    if kw["target_encode_mode"] != "causal_expanding":
        raise ValueError(
            f"foundational_ssl_streaming requires target_encode_mode='causal_expanding', "
            f"got {kw['target_encode_mode']!r}."
        )
    if kw["floor_mode"] not in ("causal_expanding", "fixed"):
        raise ValueError(
            f"foundational_ssl_streaming forbids floor_mode={kw['floor_mode']!r}."
        )
    _require_bool(kw["with_covariates"], field_name="with_covariates")
    _require_bool(kw["permute_channels"], field_name="permute_channels")
    _require_bool(kw["normalize"], field_name="normalize")
    if kw["with_covariates"]:
        _validate_role_dependencies(cfg.name, kw)


def _build_foundational_ssl_streaming(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    seq_len = int(kw["seq_len"])
    history_len = int(kw["history_len"])
    num_targets = int(kw["num_targets"])
    active_range = (
        tuple(int(v) for v in kw["active_channels_range"])
        if kw["active_channels_range"] is not None
        else (1, num_targets)
    )
    roles = tuple(kw["roles"])
    ops: list[Any] = [
        _build_v2_root_mixture(seq_len=seq_len, history_len=history_len, channels=num_targets),
        VariableChannelCountNode(min_channels=active_range[0], max_channels=active_range[1]),
        _build_v2_coupling_mixture(
            history_len=history_len,
            include_identity=True,
            compute_provenance_digest=True,
        ),
    ]
    if kw["with_covariates"]:
        ops.extend(
            [
                LinkedDriversNode(
                    seq_len=seq_len,
                    history_len=history_len,
                    roles=roles,
                    families=tuple(kw["driver_families"]),
                    known_future_override=tuple(False for _ in roles),
                    origin_frac_range=tuple(float(v) for v in kw["origin_frac_range"]),
                    cat_num_classes_range=(
                        int(kw["cat_num_classes_range"][0]),
                        int(kw["cat_num_classes_range"][1]),
                    ),
                ),
                CovariateEffectsNode(
                    history_len=history_len,
                    modes=tuple(kw["effect_modes"]),
                    enable_lead=False,
                    multi_effect_prob=float(kw["multi_effect_prob"]),
                    target_forecast_proxy_prob=0.0,
                ),
                HistoryCropNode(history_len=history_len),
            ]
        )
    else:
        ops.extend(
            [
                PostCouplingRolePlanner(
                    seq_len=seq_len,
                    history_len=history_len,
                    target_prob=0.35,
                    known_future_prob=0.0,
                    origin_frac_range=tuple(float(v) for v in kw["origin_frac_range"]),
                ),
                HistoryCropNode(history_len=history_len),
            ]
        )
    process = ProcessGraph(
        name="FoundationalSSLStreamingV2Process",
        outputs={"latent", "channel_contract"},
        base_meta={
            "seq_len": seq_len,
            "history_len": history_len,
            "num_targets": num_targets,
            "with_covariates": bool(kw["with_covariates"]),
            "active_channels_range": list(active_range),
            "target_encode_mode": kw["target_encode_mode"],
            "floor_mode": kw["floor_mode"],
        },
        graph=ops,
    )
    steps: list[Any] = _build_artifact_views(
        profile=kw["artifact_profile"],
        include_patch_mask=(seq_len >= 16),
        patch_size=min(16, seq_len),
        require_observed_pad=False,
        floor_mode=kw["floor_mode"],
        permute_channels=False,
    )
    if kw["with_covariates"]:
        steps.append(
            TargetEncodeCategoricalView(
                prior_weight=10.0,
                mode="causal_expanding",
                max_valid_code=int(kw["cat_num_classes_range"][1]),
            )
        )
    if kw["permute_channels"]:
        steps.append(VariatePermutationView(share_across_views=True))
    return SynthPipeline(process=process, views={"clean": _wrap_view_steps(steps)})


def _validate_foundational_forecast_grouped(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    seq_len = _require_int(kw["seq_len"], field_name="seq_len", minimum=16)
    history_len = _require_int(kw["history_len"], field_name="history_len", minimum=16)
    num_targets = _require_int(kw["num_targets"], field_name="num_targets", minimum=2)
    if kw["active_channels_range"] is not None:
        _, hi = _require_pair_int(
            kw["active_channels_range"], field_name="active_channels_range", minimum=1
        )
        if hi > num_targets:
            raise ValueError(
                f"active_channels_range high ({hi}) exceeds num_targets ({num_targets})."
            )
    y_lo, y_hi = _require_pair_int(
        kw["calendar_start_year_range"], field_name="calendar_start_year_range", minimum=1
    )
    validate_calendar_timeline_bounds(
        freq=kw["calendar_freq"],
        history_len=history_len,
        seq_len=seq_len,
        start_year_range=(y_lo, y_hi),
    )
    _require_prob(kw["p_future_cut"], field_name="p_future_cut")
    _require_prob(kw["multi_effect_prob"], field_name="multi_effect_prob")
    _require_prob(kw["target_forecast_proxy_prob"], field_name="target_forecast_proxy_prob")
    if kw["target_encode_mode"] not in (None, "history_only", "causal_expanding"):
        raise ValueError(
            "target_encode_mode must be None, 'history_only', or 'causal_expanding', "
            f"got {kw['target_encode_mode']!r}."
        )
    if kw["artifact_profile"] not in SUPPORTED_ARTIFACT_PROFILES:
        raise ValueError(
            f"artifact_profile must be one of {SUPPORTED_ARTIFACT_PROFILES}, "
            f"got {kw['artifact_profile']!r}."
        )
    _require_bool(kw["normalize"], field_name="normalize")
    _validate_role_dependencies(cfg.name, kw)


def _build_foundational_forecast_grouped(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    seq_len = int(kw["seq_len"])
    history_len = int(kw["history_len"])
    num_targets = int(kw["num_targets"])
    active_range = (
        tuple(int(v) for v in kw["active_channels_range"])
        if kw["active_channels_range"] is not None
        else (1, num_targets)
    )
    roles = tuple(kw["roles"])
    cat_range = (int(kw["cat_num_classes_range"][0]), int(kw["cat_num_classes_range"][1]))
    ops: list[Any] = [
        _build_v2_root_mixture(seq_len=seq_len, history_len=history_len, channels=num_targets),
        VariableChannelCountNode(min_channels=active_range[0], max_channels=active_range[1]),
        _build_v2_coupling_mixture(history_len=history_len, include_identity=True),
        LinkedDriversNode(
            seq_len=seq_len,
            history_len=history_len,
            roles=roles,
            families=tuple(kw["driver_families"]),
            origin_frac_range=tuple(float(v) for v in kw["origin_frac_range"]),
            cat_num_classes_range=cat_range,
        ),
        _CalendarCovariatesNode(
            seq_len=seq_len,
            history_len=history_len,
            freq=str(kw["calendar_freq"]),
            start_year_range=(
                int(kw["calendar_start_year_range"][0]),
                int(kw["calendar_start_year_range"][1]),
            ),
            pad_to_max_channels=bool(kw["pad_calendar_channels"]),
        ),
        CalendarCovariateMergeNode(),
        CovariateEffectsNode(
            history_len=history_len,
            modes=tuple(kw["effect_modes"]),
            multi_effect_prob=float(kw["multi_effect_prob"]),
            target_forecast_proxy_prob=float(kw["target_forecast_proxy_prob"]),
        ),
        HistoryCropNode(history_len=history_len),
        CovariateForecastNode(),
    ]
    process = ProcessGraph(
        name="FoundationalForecastGroupedV2Process",
        outputs={"latent", "channel_contract"},
        base_meta={
            "seq_len": seq_len,
            "history_len": history_len,
            "num_targets": num_targets,
            "num_covariates": len(roles),
            "calendar_freq": str(kw["calendar_freq"]),
            "active_channels_range": list(active_range),
            "target_encode_mode": kw["target_encode_mode"],
        },
        graph=ops,
    )

    def _make_view_steps(p_cut: float) -> list[Any]:
        steps: list[Any] = [DenseLatentView()]
        if kw["artifact_profile"] == "light":
            steps.extend(
                [
                    CorrelatedDropoutView(point_dropout_prob=0.05, block_prob=0.15, block_length=8),
                    PersistentSampleHoldView(hold_prob=0.05),
                ]
            )
        elif kw["artifact_profile"] == "full":
            steps.extend(
                [
                    ObservationLinkView(
                        boxcox_prob=0.20,
                        mult_noise_prob=0.20,
                        unit_scale_prob=0.20,
                        count_obs_prob=0.10,
                    ),
                    PrefixCensorAmpModView(
                        censor_prob=0.15,
                        floor_mode="causal_expanding",
                        amp_mod_prob=0.20,
                    ),
                    CovariateDropoutView(p_drop_all=0.05, p_drop_channel=0.10),
                    CorrelatedDropoutView(point_dropout_prob=0.05, block_prob=0.20, block_length=8),
                    PersistentSampleHoldView(hold_prob=0.08),
                    PatchMaskingView(
                        mask_prob=0.15, patch_size=min(16, seq_len), scope="history"
                    ),
                ]
            )
        if p_cut > 0.0:
            steps.append(FutureCutoffView(p_future_cut=p_cut))
        if kw["target_encode_mode"] is not None:
            steps.append(
                TargetEncodeCategoricalView(
                    prior_weight=float(kw["prior_weight"]),
                    mode=kw["target_encode_mode"],
                    max_valid_code=cat_range[1],
                )
            )
        if kw["permute_channels"]:
            steps.append(VariatePermutationView(share_across_views=True))
        return steps

    views: dict[str, Any] = {"clean": _wrap_view_steps(_make_view_steps(0.0))}
    p_future_cut = float(kw["p_future_cut"])
    if p_future_cut > 0.0:
        views["cutoff"] = _wrap_view_steps(_make_view_steps(p_future_cut))
    return SynthPipeline(process=process, views=views)


def _resolve_hybrid_defaults(kw: Mapping[str, Any]) -> tuple[bool, bool, float]:
    is_forecast = kw.get("mode") == "forecast"
    with_cov = (is_forecast if kw.get("with_covariates") is None else bool(kw["with_covariates"]))
    with_cal = (is_forecast if kw.get("with_calendar") is None else bool(kw["with_calendar"]))
    p_cut = ((0.5 if is_forecast else 0.0) if kw.get("p_future_cut") is None else float(kw["p_future_cut"]))
    return with_cov, with_cal, p_cut


def _validate_foundational_hybrid_full(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    mode = kw["mode"]
    if mode not in ("forecast", "streaming_ssl"):
        raise ValueError(
            f"foundational_hybrid_full mode must be 'forecast' or 'streaming_ssl', got {mode!r}."
        )
    seq_len = _require_int(kw["seq_len"], field_name="seq_len", minimum=16)
    history_len = _require_int(kw["history_len"], field_name="history_len", minimum=16)
    _require_int(kw["channels"], field_name="channels", minimum=2)
    online_w = _require_nonneg_float(kw["online_weight"], field_name="online_weight", strict=False)
    _require_bool(kw["normalize"], field_name="normalize")
    _require_bool(kw["allow_saw_text"], field_name="allow_saw_text")
    _require_bool(kw["forbid_benchmark"], field_name="forbid_benchmark")
    _require_splits(kw["allowed_splits"], field_name="allowed_splits", allowed=("train",))
    if kw["allow_saw_text"]:
        raise ValueError("foundational_hybrid_full forbids allow_saw_text=True.")
    if not kw["forbid_benchmark"]:
        raise ValueError("foundational_hybrid_full enforces forbid_benchmark=True.")

    with_cov, with_cal, p_cut = _resolve_hybrid_defaults(kw)
    _require_prob(p_cut, field_name="p_future_cut")
    if mode == "streaming_ssl":
        if with_cov or with_cal:
            raise ValueError(
                "foundational_hybrid_full(mode='streaming_ssl') forbids "
                "with_covariates=True or with_calendar=True (zero known_future)."
            )
        if p_cut > 0.0:
            raise ValueError(
                "foundational_hybrid_full(mode='streaming_ssl') forbids p_future_cut > 0."
            )
    else:
        y_lo, y_hi = _require_pair_int(
            kw["calendar_start_year_range"], field_name="calendar_start_year_range", minimum=1
        )
        if with_cal:
            if not with_cov:
                raise ValueError("foundational_hybrid_full with_calendar=True requires with_covariates=True.")
            validate_calendar_timeline_bounds(
                freq=kw["calendar_freq"],
                history_len=history_len,
                seq_len=seq_len,
                start_year_range=(y_lo, y_hi),
            )
    banks = kw["offline_banks"]
    if not isinstance(banks, (list, tuple)) or not banks:
        raise ValueError("foundational_hybrid_full requires a non-empty offline_banks list.")
    total_off = 0.0
    for idx, entry in enumerate(banks):
        if not isinstance(entry, Mapping):
            raise TypeError(f"offline_banks[{idx}] must be a Mapping.")
        total_off += _require_nonneg_float(
            entry.get("weight", 1.0), field_name=f"offline_banks[{idx}].weight", strict=False
        )
        if entry.get("allow_saw_text", False):
            raise ValueError(f"offline_banks[{idx}] forbids allow_saw_text=True.")
        if not entry.get("forbid_benchmark", True):
            raise ValueError(f"offline_banks[{idx}] enforces forbid_benchmark=True.")
        if "allowed_splits" in entry:
            _require_splits(
                entry["allowed_splits"],
                field_name=f"offline_banks[{idx}].allowed_splits",
                allowed=("train",),
            )
    if online_w + total_off <= 0.0:
        raise ValueError("foundational_hybrid_full requires positive sum of online and offline weights.")


def _build_foundational_hybrid_full(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    is_forecast = kw["mode"] == "forecast"
    with_cov, with_cal, p_cut = _resolve_hybrid_defaults(kw)
    pipeline = build_hybrid_multivariate_pipeline(
        seq_len=int(kw["seq_len"]),
        history_len=int(kw["history_len"]),
        channels=int(kw["channels"]),
        offline_banks=_thaw_json(kw["offline_banks"]),
        online_weight=float(kw["online_weight"]),
        with_coupling=True,
        use_v2_roots=True,
        use_v2_couplings=True,
        active_channels_range=(
            tuple(int(v) for v in kw["active_channels_range"])
            if kw["active_channels_range"] is not None
            else (1, int(kw["channels"]))
        ),
        with_covariates=with_cov,
        covariate_roles=tuple(kw["covariate_roles"]),
        num_covariates=len(kw["covariate_roles"]),
        multi_effect_prob=float(kw["multi_effect_prob"]) if is_forecast else 0.0,
        target_forecast_proxy_prob=float(kw["target_forecast_proxy_prob"]) if is_forecast else 0.0,
        with_calendar=with_cal,
        calendar_freq=str(kw["calendar_freq"]),
        calendar_start_year_range=(
            int(kw["calendar_start_year_range"][0]),
            int(kw["calendar_start_year_range"][1]),
        ),
        permute_channels=bool(kw["permute_channels"]),
        origin_frac_range=tuple(float(v) for v in kw["origin_frac_range"]),
        p_future_cut=p_cut,
        allowed_splits=tuple(kw["allowed_splits"]),
        allow_saw_text=False,
        forbid_benchmark=True,
    )
    stages = HYBRID_FORECAST_STAGES if is_forecast else HYBRID_STREAMING_STAGES
    pipeline.process.base_meta["recommended_schedule"] = [dict(s) for s in stages]
    return pipeline


def _validate_domain_ecg_ptbxl(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    _require_int(kw["seq_len"], field_name="seq_len", minimum=16)
    _require_nonneg_float(kw["sample_rate_hz"], field_name="sample_rate_hz", strict=True)
    _require_nonneg_float(kw["support_ms"], field_name="support_ms", strict=True)
    _require_nonneg_float(kw["noise_std"], field_name="noise_std", strict=False)
    _require_prob(kw["normal_prob"], field_name="normal_prob")
    _require_bool(kw["include_noisy_view"], field_name="include_noisy_view")
    _require_bool(kw["normalize"], field_name="normalize")


def _build_domain_ecg_ptbxl(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    seq_len = int(kw["seq_len"])
    sample_rate_hz = float(kw["sample_rate_hz"])
    scp_codes = ptbxl_all_codes()
    sampler = PTBXLLabelSetSampler(scp_codes=scp_codes, normal_prob=float(kw["normal_prob"]))
    process = ECGProcess(
        seq_len=seq_len,
        sample_rate_hz=sample_rate_hz,
        scp_codes=scp_codes,
        scp_sampler=sampler,
        rhythm_params=ECGRhythmParams.ptbxl_defaults(),
        morphology_params=ECGMorphologyParams.ptbxl_defaults(),
    )
    kernel_size = ptbxl_kernel_size(sample_rate_hz=sample_rate_hz, support_ms=float(kw["support_ms"]))
    kernels = make_ptbxl_kernel_bank(
        sample_rate_hz=sample_rate_hz,
        kernel_size=kernel_size,
        device=torch.device("cpu"),
    )
    padding = kernel_size // 2
    clean_steps: list[Any] = [
        EventImpulseView(seq_len=seq_len, amplitude_param="amplitude", rounding="nearest"),
        KernelConvView(kernels=kernels, padding=padding),
    ]
    views: dict[str, Any] = {"clean": ViewChain(*clean_steps)}
    if kw["include_noisy_view"]:
        noisy_steps: list[Any] = [
            EventImpulseView(seq_len=seq_len, amplitude_param="amplitude", rounding="nearest"),
            KernelConvView(kernels=kernels, padding=padding),
            GaussianNoiseView(noise_std=float(kw["noise_std"])),
        ]
        if kw["normalize"]:
            noisy_steps.append(NormalizeView())
        views["noisy"] = ViewChain(*noisy_steps)
    return SynthPipeline(process=process, views=views)


def _validate_eval_clean_ood_splits(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    _require_int(kw["seq_len"], field_name="seq_len", minimum=16)
    _require_int(kw["history_len"], field_name="history_len", minimum=0)
    _require_int(kw["channels"], field_name="channels", minimum=1)
    top_splits = _require_splits(
        kw["allowed_splits"], field_name="allowed_splits", allowed=("val", "test")
    )
    if not _require_bool(kw["forbid_benchmark"], field_name="forbid_benchmark"):
        raise ValueError("eval_clean_ood_splits enforces forbid_benchmark=True.")
    if _require_bool(kw["allow_saw_text"], field_name="allow_saw_text"):
        raise ValueError("eval_clean_ood_splits forbids allow_saw_text=True.")
    if _require_bool(kw["normalize"], field_name="normalize"):
        raise ValueError("eval_clean_ood_splits forbids normalize=True (preserves raw oracle).")
    banks = kw["offline_banks"]
    if not isinstance(banks, (list, tuple)) or not banks:
        raise ValueError("eval_clean_ood_splits requires a non-empty offline_banks list.")
    for idx, entry in enumerate(banks):
        if not isinstance(entry, Mapping):
            raise TypeError(f"offline_banks[{idx}] must be a Mapping.")
        # Match build_hybrid_multivariate_pipeline's default=True so omission cannot silently normalize.
        if entry.get("normalize_prefix_h", True) is not False:
            raise ValueError(
                f"eval_clean_ood_splits requires explicit normalize_prefix_h=False on "
                f"offline_banks[{idx}] (must preserve raw trajectories for oracle validity)."
            )
        if entry.get("allow_saw_text", False):
            raise ValueError(f"offline_banks[{idx}] forbids allow_saw_text=True.")
        if not entry.get("forbid_benchmark", True):
            raise ValueError(f"offline_banks[{idx}] enforces forbid_benchmark=True.")
        if "allowed_splits" in entry:
            b_splits = _require_splits(
                entry["allowed_splits"],
                field_name=f"offline_banks[{idx}].allowed_splits",
                allowed=("val", "test"),
            )
            extra = sorted(set(b_splits) - set(top_splits))
            if extra:
                raise ValueError(
                    f"offline_banks[{idx}].allowed_splits {list(b_splits)} exceeds "
                    f"top-level allowed_splits {list(top_splits)} (extra={extra})."
                )


def _build_eval_clean_ood_splits(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    top_splits = tuple(kw["allowed_splits"])
    resolved_banks = [
        {
            **_thaw_json(entry),
            "normalize_prefix_h": False,
            "allowed_splits": tuple(entry.get("allowed_splits", top_splits)),
            "allow_saw_text": False,
            "forbid_benchmark": True,
        }
        for entry in kw["offline_banks"]
    ]
    pipeline = build_hybrid_multivariate_pipeline(
        seq_len=int(kw["seq_len"]),
        history_len=int(kw["history_len"]),
        channels=int(kw["channels"]),
        offline_banks=resolved_banks,
        online_weight=0.0,
        with_coupling=False,
        with_covariates=False,
        permute_channels=False,
        p_future_cut=0.0,
        allowed_splits=top_splits,
        allow_saw_text=False,
        forbid_benchmark=True,
    )
    pipeline.process.base_meta["ode_split_counts"] = {"train": 21, "val": 5, "test": 4}
    pipeline.process.base_meta["oracle_preserving"] = True
    return pipeline


def _validate_eval_rf_protocols(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    _require_int(kw["seq_len"], field_name="seq_len", minimum=1)
    hist = _require_int(kw["history_len"], field_name="history_len", minimum=0)
    _require_pair_int(kw["num_emitters_range"], field_name="num_emitters_range", minimum=1)
    mods = kw["modulations"]
    if not isinstance(mods, (list, tuple)) or not mods or not all(isinstance(m, str) for m in mods):
        raise ValueError(f"modulations must be a non-empty string sequence, got {mods!r}.")
    validate_unique_names(tuple(mods), allowed=SUPPORTED_RF_MODULATIONS, context="eval_rf_protocols.modulations")
    sps_lo, sps_hi = _require_pair_int(kw["samples_per_symbol_range"], field_name="samples_per_symbol_range", minimum=2)
    _require_pair_float(kw["snr_db_range"], field_name="snr_db_range")
    _require_pair_float(kw["noise_floor_std_range"], field_name="noise_floor_std_range", low_min=0.0, strict_low=True)
    fc_lo, fc_hi = _require_pair_float(kw["carrier_freq_range"], field_name="carrier_freq_range", low_min=-0.35, high_max=0.35)
    _require_prob(kw["burst_prob"], field_name="burst_prob")
    with_mp = _require_bool(kw["with_multipath"], field_name="with_multipath")
    uses_fir = any(m in ("ook", "ask4", "bpsk", "qpsk", "qam16", "gfsk") for m in mods)
    min_rf_h = (6 * sps_hi if uses_fir else 0) + (8 if with_mp else 0)
    if hist < min_rf_h:
        raise ValueError(
            f"eval_rf_protocols history_len={hist} is insufficient for summed causal FIR requirement {min_rf_h}."
        )
    _require_prob(kw["jammer_prob"], field_name="jammer_prob")
    _require_bool(kw["normalize"], field_name="normalize")
    _require_bool(kw["permute_pairs"], field_name="permute_pairs")
    with_pb = _require_bool(kw["with_passband_view"], field_name="with_passband_view")
    pb_fc = _require_nonneg_float(kw["passband_carrier_freq"], field_name="passband_carrier_freq", strict=True)
    pb_bw = _require_nonneg_float(kw["passband_bandwidth"], field_name="passband_bandwidth", strict=True)
    if with_pb:
        worst_edge = _worst_case_rf_half_edge(
            tuple(mods),
            carrier_freq_range=(fc_lo, fc_hi),
            cfo_range=(-0.03, 0.03),
            samples_per_symbol_range=(sps_lo, sps_hi),
            rrc_beta_range=(0.2, 0.5),
            ofdm_n_fft=64,
            ofdm_guard_subcarriers=8,
        )
        max_allow = min(pb_fc, 0.5 - pb_fc)
        if not (0.5 * pb_bw < pb_fc < 0.5 - 0.5 * pb_bw) or worst_edge >= max_allow:
            raise ValueError(
                f"eval_rf_protocols(with_passband_view=True) anti-aliasing violation: "
                f"worst_edge={worst_edge:.4f}, passband_fc={pb_fc:.4f}, bw={pb_bw:.4f}."
            )
    _require_bool(kw["emit_labels"], field_name="emit_labels")


def _build_eval_rf_protocols(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    return build_eval_rf_protocols_pipeline(
        seq_len=int(kw["seq_len"]),
        history_len=int(kw["history_len"]),
        num_emitters_range=(int(kw["num_emitters_range"][0]), int(kw["num_emitters_range"][1])),
        modulations=tuple(str(m) for m in kw["modulations"]),
        samples_per_symbol_range=(
            int(kw["samples_per_symbol_range"][0]),
            int(kw["samples_per_symbol_range"][1]),
        ),
        snr_db_range=(float(kw["snr_db_range"][0]), float(kw["snr_db_range"][1])),
        noise_floor_std_range=(
            float(kw["noise_floor_std_range"][0]),
            float(kw["noise_floor_std_range"][1]),
        ),
        carrier_freq_range=(float(kw["carrier_freq_range"][0]), float(kw["carrier_freq_range"][1])),
        burst_prob=float(kw["burst_prob"]),
        with_multipath=bool(kw["with_multipath"]),
        jammer_prob=float(kw["jammer_prob"]),
        normalize=bool(kw["normalize"]),
        permute_pairs=bool(kw["permute_pairs"]),
        with_passband_view=bool(kw["with_passband_view"]),
        passband_carrier_freq=float(kw["passband_carrier_freq"]),
        passband_bandwidth=float(kw["passband_bandwidth"]),
        emit_labels=bool(kw["emit_labels"]),
    )


def _validate_eval_acoustic_formants(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    seq_len = _require_int(kw["seq_len"], field_name="seq_len", minimum=1)
    hist_raw = kw["history_len"]
    hist = None if hist_raw is None else _require_int(hist_raw, field_name="history_len", minimum=0)
    modes = kw["modes"]
    if not isinstance(modes, (list, tuple)) or not modes or not all(isinstance(m, str) for m in modes):
        raise ValueError(f"modes must be a non-empty string sequence, got {modes!r}.")
    validate_unique_names(tuple(modes), allowed=SUPPORTED_ACOUSTIC_MODES, context="eval_acoustic_formants.modes")
    _require_pair_int(kw["num_harmonics_range"], field_name="num_harmonics_range", minimum=1)
    _, nf_hi = _require_pair_int(kw["num_formants_range"], field_name="num_formants_range", minimum=1)
    if nf_hi > 3:
        raise ValueError(f"num_formants_range[1] must be <= 3, got {nf_hi}.")
    topo = kw["formant_topology"]
    if topo not in ("parallel", "cascade"):
        raise ValueError(f"formant_topology must be 'parallel' or 'cascade', got {topo!r}.")
    rmode = kw["resonator_output_mode"]
    if rmode not in ("imag_allpole", "real"):
        raise ValueError(f"resonator_output_mode must be 'imag_allpole' or 'real', got {rmode!r}.")
    ff_lo, ff_hi = _require_pair_float(kw["formant_freq_range"], field_name="formant_freq_range", low_min=0.03, high_max=0.45)
    max_r = 0.95 if topo == "cascade" else 0.98
    fr_lo, fr_hi = _require_pair_float(kw["formant_radius_range"], field_name="formant_radius_range", low_min=0.0, high_max=max_r, strict_low=True)
    if rmode == "imag_allpole":
        sin_min = min(math.sin(2.0 * math.pi * ff_lo), math.sin(2.0 * math.pi * ff_hi))
        if fr_lo * sin_min <= 1e-12:
            raise ValueError(
                f"imag_allpole requires r_min * sin_min > 1e-12, got {fr_lo * sin_min:.3e}."
            )
    tol = _require_nonneg_float(kw["decay_tol"], field_name="decay_tol", strict=True)
    if tol >= 1.0:
        raise ValueError(f"decay_tol must be strictly in (0, 1), got {tol}.")
    _require_pair_float(kw["snr_db_range"], field_name="snr_db_range")
    _require_pair_float(kw["noise_floor_std_range"], field_name="noise_floor_std_range", low_min=0.0, strict_low=True)
    with_rev = _require_bool(kw["with_reverb"], field_name="with_reverb")
    rir_len = _require_int(kw["rir_len"], field_name="rir_len", minimum=1)
    mic_len = _require_int(kw["mic_fir_len"], field_name="mic_fir_len", minimum=0)
    if mic_len != 0 and mic_len < 3:
        raise ValueError(f"mic_fir_len must be 0 or >= 3, got {mic_len}.")
    stage_delay = ((nf_hi if topo == "cascade" else 1) if rmode == "imag_allpole" else 0)
    mic_delay = 1 if (with_rev and mic_len > 0) else 0
    min_slot_len = (
        max(5, int(math.ceil(12.0 / max(1e-3, 1.0 - fr_hi))))
        if topo == "cascade"
        else 5
    )
    if (seq_len - stage_delay - mic_delay) < min_slot_len * 3:
        raise ValueError(
            f"eval_acoustic_formants seq_len={seq_len} is too short for 3 ADSR event slots "
            f"(min_slot_len={min_slot_len}, stage_delay={stage_delay}, mic_delay={mic_delay})."
        )
    if hist is not None:
        burnin = resonator_burnin_history(
            fr_hi,
            tol,
            num_stages=nf_hi,
            topology=topo,
            output_mode=rmode,
            freq_range=(ff_lo, ff_hi),
        )
        rev_tail = ((rir_len - 1) + ((mic_len - 1) if mic_len > 0 else 0)) if with_rev else 0
        if hist < burnin + rev_tail:
            raise ValueError(
                f"eval_acoustic_formants history_len={hist} is insufficient for "
                f"burn-in + reverb requirement {burnin + rev_tail}."
            )
    _require_bool(kw["use_fft_conv"], field_name="use_fft_conv")
    _require_prob(kw["colored_noise_prob"], field_name="colored_noise_prob")
    _require_bool(kw["emit_labels"], field_name="emit_labels")


def _build_eval_acoustic_formants(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    h_raw = kw["history_len"]
    return build_eval_acoustic_formants_pipeline(
        seq_len=int(kw["seq_len"]),
        history_len=None if h_raw is None else int(h_raw),
        modes=tuple(str(m) for m in kw["modes"]),
        num_harmonics_range=(
            int(kw["num_harmonics_range"][0]),
            int(kw["num_harmonics_range"][1]),
        ),
        num_formants_range=(
            int(kw["num_formants_range"][0]),
            int(kw["num_formants_range"][1]),
        ),
        formant_freq_range=(
            float(kw["formant_freq_range"][0]),
            float(kw["formant_freq_range"][1]),
        ),
        formant_radius_range=(
            float(kw["formant_radius_range"][0]),
            float(kw["formant_radius_range"][1]),
        ),
        formant_topology=str(kw["formant_topology"]),  # type: ignore[arg-type]
        resonator_output_mode=str(kw["resonator_output_mode"]),  # type: ignore[arg-type]
        decay_tol=float(kw["decay_tol"]),
        snr_db_range=(float(kw["snr_db_range"][0]), float(kw["snr_db_range"][1])),
        noise_floor_std_range=(
            float(kw["noise_floor_std_range"][0]),
            float(kw["noise_floor_std_range"][1]),
        ),
        with_reverb=bool(kw["with_reverb"]),
        rir_len=int(kw["rir_len"]),
        mic_fir_len=int(kw["mic_fir_len"]),
        use_fft_conv=bool(kw["use_fft_conv"]),
        colored_noise_prob=float(kw["colored_noise_prob"]),
        emit_labels=bool(kw["emit_labels"]),
    )


def _validate_eval_spectrogram_patterns(cfg: PresetConfig) -> None:
    kw = cfg.kwargs
    _require_int(kw["seq_len"], field_name="seq_len", minimum=1)
    n_fft = _require_int(kw["n_fft"], field_name="n_fft", minimum=4)
    hop = _require_int(kw["hop_length"], field_name="hop_length", minimum=1)
    hist = _require_int(kw["history_len"], field_name="history_len", minimum=n_fft)
    if n_fft % hop != 0 or (n_fft // hop) < 2:
        raise ValueError(
            f"Periodic Hann COLA requires n_fft % hop_length == 0 and n_fft // hop_length >= 2; "
            f"got n_fft={n_fft}, hop_length={hop}."
        )
    pats = kw["patterns"]
    if not isinstance(pats, (list, tuple)) or not pats or not all(isinstance(p, str) for p in pats):
        raise ValueError(f"patterns must be a non-empty string sequence, got {pats!r}.")
    validate_unique_names(tuple(pats), allowed=SUPPORTED_SPECTROGRAM_PATTERNS, context="eval_spectrogram_patterns.patterns")
    _require_pair_float(kw["snr_db_range"], field_name="snr_db_range")
    _require_pair_float(kw["noise_floor_std_range"], field_name="noise_floor_std_range", low_min=0.0, strict_low=True)
    with_reverb = _require_bool(kw["with_reverb"], field_name="with_reverb")
    rir_len = _require_int(kw["rir_len"], field_name="rir_len", minimum=1)
    mic_len = _require_int(kw["mic_fir_len"], field_name="mic_fir_len", minimum=0)
    if mic_len != 0 and mic_len < 3:
        raise ValueError(f"mic_fir_len must be 0 or >= 3, got {mic_len}.")
    if with_reverb:
        min_h = n_fft + (rir_len - 1) + ((mic_len - 1) if mic_len > 0 else 0)
        if hist < min_h:
            raise ValueError(
                f"history_len={hist} is insufficient for n_fft + reverb tail ({min_h})."
            )
    _require_bool(kw["use_fft_conv"], field_name="use_fft_conv")
    _require_prob(kw["colored_noise_prob"], field_name="colored_noise_prob")
    _require_bool(kw["emit_labels"], field_name="emit_labels")


def _build_eval_spectrogram_patterns(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    return build_eval_spectrogram_patterns_pipeline(
        seq_len=int(kw["seq_len"]),
        history_len=int(kw["history_len"]),
        n_fft=int(kw["n_fft"]),
        hop_length=int(kw["hop_length"]),
        patterns=tuple(str(p) for p in kw["patterns"]),
        snr_db_range=(float(kw["snr_db_range"][0]), float(kw["snr_db_range"][1])),
        noise_floor_std_range=(
            float(kw["noise_floor_std_range"][0]),
            float(kw["noise_floor_std_range"][1]),
        ),
        with_reverb=bool(kw["with_reverb"]),
        rir_len=int(kw["rir_len"]),
        mic_fir_len=int(kw["mic_fir_len"]),
        use_fft_conv=bool(kw["use_fft_conv"]),
        colored_noise_prob=float(kw["colored_noise_prob"]),
        emit_labels=bool(kw["emit_labels"]),
    )


def _validate_signal_scm_common(cfg: PresetConfig, *, allow_exo: bool) -> None:
    kw = cfg.kwargs
    _require_int(kw["seq_len"], field_name="seq_len", minimum=16)
    depth = _require_int(kw["depth"], field_name="depth", minimum=1)
    _require_int(kw["channels"], field_name="channels", minimum=1)
    max_fir_taps = _require_int(kw["max_fir_taps"], field_name="max_fir_taps", minimum=2)
    max_lag = _require_int(kw["max_lag"], field_name="max_lag", minimum=1)
    rr_lo, rr_hi = _require_pair_float(
        kw["resonator_r_range"],
        field_name="resonator_r_range",
        low_min=0.25,
        high_max=1.0,
        strict_high=True,
    )
    tol = _require_nonneg_float(kw["resonator_decay_tol"], field_name="resonator_decay_tol", strict=True)
    if tol >= 1.0:
        raise ValueError(f"resonator_decay_tol must lie strictly in (0, 1), got {tol}.")
    req_h = signal_scm_required_history(
        depth=depth,
        max_fir_taps=max_fir_taps,
        max_lag=max_lag,
        resonator_r_max=rr_hi,
        resonator_decay_tol=tol,
    )
    _require_int(kw["history_len"], field_name="history_len", minimum=req_h)
    snr_lo, snr_hi = _require_pair_float(kw["snr_db_range"], field_name="snr_db_range")
    nf_lo, nf_hi = _require_pair_float(
        kw["noise_floor_std_range"],
        field_name="noise_floor_std_range",
        low_min=0.0,
        strict_low=True,
    )
    max_gain_f64 = math.pow(10.0, snr_hi / 20.0) if snr_hi < 308.0 else float("inf")
    min_gain_f64 = math.pow(10.0, snr_lo / 20.0) if snr_lo > -308.0 else 0.0
    f32_max = float(torch.finfo(torch.float32).max)
    f32_tiny = float(torch.finfo(torch.float32).tiny)
    if (
        not math.isfinite(max_gain_f64)
        or max_gain_f64 > f32_max * 1e-4
        or min_gain_f64 <= 0.0
        or nf_lo < f32_tiny
        or nf_hi > f32_max * 1e-3
        or nf_lo * min_gain_f64 < f32_tiny
        or nf_hi * max(1.0, max_gain_f64) > f32_max * 1e-3
    ):
        raise ValueError(
            f"snr_db_range={kw['snr_db_range']} and noise_floor_std_range="
            f"{kw['noise_floor_std_range']} risk float32 overflow/underflow."
        )
    _ = rr_lo
    _require_prob(kw["colored_noise_prob"], field_name="colored_noise_prob")
    if kw["artifact_profile"] not in SUPPORTED_ARTIFACT_PROFILES:
        raise ValueError(
            f"artifact_profile must be one of {SUPPORTED_ARTIFACT_PROFILES}, "
            f"got {kw['artifact_profile']!r}."
        )
    _require_bool(kw["permute_channels"], field_name="permute_channels")
    _require_bool(kw["normalize"], field_name="normalize")
    if allow_exo:
        _require_int(kw["num_exogenous_covariates"], field_name="num_exogenous_covariates", minimum=0)
        _require_pair_float(
            kw["origin_frac_range"],
            field_name="origin_frac_range",
            low_min=0.0,
            high_max=1.0,
            strict_low=True,
            strict_high=True,
        )


def _validate_foundational_signal_scm_streaming(cfg: PresetConfig) -> None:
    _validate_signal_scm_common(cfg, allow_exo=False)
    _require_int(cfg.kwargs["rows_per_recipe"], field_name="rows_per_recipe", minimum=1)


def _build_foundational_signal_scm_streaming(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    return build_foundational_signal_scm_pipeline(
        seq_len=int(kw["seq_len"]),
        history_len=int(kw["history_len"]),
        channels=int(kw["channels"]),
        depth=int(kw["depth"]),
        contract_mode="streaming_ssl",
        num_exogenous_covariates=0,
        snr_db_range=(float(kw["snr_db_range"][0]), float(kw["snr_db_range"][1])),
        noise_floor_std_range=(
            float(kw["noise_floor_std_range"][0]),
            float(kw["noise_floor_std_range"][1]),
        ),
        colored_noise_prob=float(kw["colored_noise_prob"]),
        artifact_profile=str(kw["artifact_profile"]),  # type: ignore[arg-type]
        permute_channels=bool(kw["permute_channels"]),
        rows_per_recipe=int(kw["rows_per_recipe"]),
        max_fir_taps=int(kw["max_fir_taps"]),
        max_lag=int(kw["max_lag"]),
        resonator_r_range=(float(kw["resonator_r_range"][0]), float(kw["resonator_r_range"][1])),
        resonator_decay_tol=float(kw["resonator_decay_tol"]),
    )


def _validate_foundational_signal_scm_forecast(cfg: PresetConfig) -> None:
    _validate_signal_scm_common(cfg, allow_exo=True)
    _require_int(cfg.kwargs["rows_per_recipe"], field_name="rows_per_recipe", minimum=1)


def _build_foundational_signal_scm_forecast(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    return build_foundational_signal_scm_pipeline(
        seq_len=int(kw["seq_len"]),
        history_len=int(kw["history_len"]),
        channels=int(kw["channels"]),
        depth=int(kw["depth"]),
        contract_mode="forecast",
        num_exogenous_covariates=int(kw["num_exogenous_covariates"]),
        origin_frac_range=(
            float(kw["origin_frac_range"][0]),
            float(kw["origin_frac_range"][1]),
        ),
        snr_db_range=(float(kw["snr_db_range"][0]), float(kw["snr_db_range"][1])),
        noise_floor_std_range=(
            float(kw["noise_floor_std_range"][0]),
            float(kw["noise_floor_std_range"][1]),
        ),
        colored_noise_prob=float(kw["colored_noise_prob"]),
        artifact_profile=str(kw["artifact_profile"]),  # type: ignore[arg-type]
        permute_channels=bool(kw["permute_channels"]),
        rows_per_recipe=int(kw["rows_per_recipe"]),
        max_fir_taps=int(kw["max_fir_taps"]),
        max_lag=int(kw["max_lag"]),
        resonator_r_range=(float(kw["resonator_r_range"][0]), float(kw["resonator_r_range"][1])),
        resonator_decay_tol=float(kw["resonator_decay_tol"]),
    )


def _validate_foundational_pfn_in_context(cfg: PresetConfig) -> None:
    _validate_signal_scm_common(cfg, allow_exo=False)
    kw = cfg.kwargs
    _require_int(kw["num_classes"], field_name="num_classes", minimum=2)
    _require_int(kw["context_shots_per_class"], field_name="context_shots_per_class", minimum=1)
    _require_int(kw["query_shots_per_class"], field_name="query_shots_per_class", minimum=1)
    _require_int(kw["episodes_per_batch"], field_name="episodes_per_batch", minimum=1)


def _build_foundational_pfn_in_context(cfg: PresetConfig) -> SynthPipeline:
    kw = cfg.kwargs
    pipe = build_foundational_signal_scm_pipeline(
        seq_len=int(kw["seq_len"]),
        history_len=int(kw["history_len"]),
        channels=int(kw["channels"]),
        depth=int(kw["depth"]),
        contract_mode="streaming_ssl",
        num_exogenous_covariates=0,
        snr_db_range=(float(kw["snr_db_range"][0]), float(kw["snr_db_range"][1])),
        noise_floor_std_range=(
            float(kw["noise_floor_std_range"][0]),
            float(kw["noise_floor_std_range"][1]),
        ),
        colored_noise_prob=float(kw["colored_noise_prob"]),
        artifact_profile=str(kw["artifact_profile"]),  # type: ignore[arg-type]
        permute_channels=bool(kw["permute_channels"]),
        rows_per_recipe=1,
        max_fir_taps=int(kw["max_fir_taps"]),
        max_lag=int(kw["max_lag"]),
        resonator_r_range=(float(kw["resonator_r_range"][0]), float(kw["resonator_r_range"][1])),
        resonator_decay_tol=float(kw["resonator_decay_tol"]),
    )
    pipe.process.base_meta["pfn_episodic_note"] = (
        "Single-stream generator; call build_pfn_episode_sampler(cfg) for episodic PFNEpisode batches."
    )
    return pipe


@dataclass(frozen=True)
class _PresetSpec:
    category: PresetCategory
    version: str
    contract_mode: ContractMode
    default_kwargs: dict[str, Any]
    default_pool_kwargs: dict[str, Any]
    default_adapter_kwargs: dict[str, Any]
    builder: Callable[[PresetConfig], SynthPipeline]
    validator: Callable[[PresetConfig], None] | None = None
    contract_mode_resolver: Callable[[Mapping[str, Any]], ContractMode] | None = None
    adapter_kwargs_resolver: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None


_PRESET_SPECS: dict[str, _PresetSpec] = {}


def register_preset(
    name: str,
    *,
    category: PresetCategory,
    contract_mode: ContractMode,
    default_kwargs: Mapping[str, Any],
    builder: Callable[[PresetConfig], SynthPipeline],
    version: str = "2.0.0",
    default_pool_kwargs: Mapping[str, Any] | None = None,
    default_adapter_kwargs: Mapping[str, Any] | None = None,
    validator: Callable[[PresetConfig], None] | None = None,
    contract_mode_resolver: Callable[[Mapping[str, Any]], ContractMode] | None = None,
    adapter_kwargs_resolver: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
) -> None:
    """Register a declarative preset in the global registry (fails fast on duplicates)."""
    clean_name = _require_nonempty_str(name, field_name="preset name")
    if clean_name in _PRESET_SPECS:
        raise ValueError(f"Preset {clean_name!r} is already registered.")
    if category not in SUPPORTED_PRESET_CATEGORIES:
        raise ValueError(
            f"Unsupported preset category {category!r}; allowed={SUPPORTED_PRESET_CATEGORIES}."
        )
    if contract_mode not in SUPPORTED_CONTRACT_MODES:
        raise ValueError(
            f"Unsupported contract_mode {contract_mode!r}; allowed={SUPPORTED_CONTRACT_MODES}."
        )
    if not callable(builder):
        raise TypeError(f"Preset builder for {clean_name!r} must be callable.")
    if validator is not None and not callable(validator):
        raise TypeError(f"Preset validator for {clean_name!r} must be callable or None.")
    _PRESET_SPECS[clean_name] = _PresetSpec(
        category=category,
        version=_require_nonempty_str(version, field_name="version"),
        contract_mode=contract_mode,
        default_kwargs=_thaw_json(
            _freeze_json(dict(default_kwargs), field_name=f"{clean_name}.default_kwargs")
        ),
        default_pool_kwargs=_thaw_json(
            _freeze_json(dict(default_pool_kwargs or {}), field_name=f"{clean_name}.default_pool_kwargs")
        ),
        default_adapter_kwargs=_thaw_json(
            _freeze_json(
                dict(default_adapter_kwargs or {}), field_name=f"{clean_name}.default_adapter_kwargs"
            )
        ),
        builder=builder,
        validator=validator,
        contract_mode_resolver=contract_mode_resolver,
        adapter_kwargs_resolver=adapter_kwargs_resolver,
    )


def _hybrid_contract_mode(kw: Mapping[str, Any]) -> ContractMode:
    mode = kw.get("mode")
    if mode == "streaming_ssl":
        return "streaming_ssl"
    if mode == "forecast":
        return "forecast_grouped"
    raise ValueError(
        f"foundational_hybrid_full mode must be 'forecast' or 'streaming_ssl', got {mode!r}."
    )


def _hybrid_adapter_kwargs(kw: Mapping[str, Any]) -> dict[str, Any]:
    if kw.get("mode") == "streaming_ssl":
        return {"streaming": True, "norm_scope": "none", "binary_mode": "declared"}
    return {
        "streaming": False,
        "norm_scope": "history",
        "binary_mode": "declared",
        "use_arcsinh": True,
        "reject_raw_categorical": True,
    }


def _calendar_adapter_kwargs(kw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "streaming": False,
        "norm_scope": "history",
        "binary_mode": "declared",
        "use_arcsinh": True,
        "reject_raw_categorical": kw.get("target_encode_mode") is not None,
    }


def _register_builtin_presets() -> None:
    register_preset(
        "univariate_basic_v1",
        category="narrow",
        version="1.0.0",
        contract_mode="v1_benchmark",
        default_kwargs={
            "seq_len": 5000,
            "sampling_frequency_hz": AIONO_BASIC_COMPONENTS_BASELINE_SAMPLING_FREQUENCY_HZ,
            "num_enabled": 2,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 1},
        default_adapter_kwargs={"norm_scope": "none", "binary_mode": "declared"},
        builder=_build_univariate_basic_v1,
        validator=_validate_univariate_basic_v1,
    )
    register_preset(
        "univariate_rich",
        category="narrow",
        contract_mode="streaming_ssl",
        default_kwargs={
            "seq_len": 256,
            "history_len": 128,
            "artifact_profile": "light",
            "mixup": False,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 8},
        default_adapter_kwargs={"streaming": True, "norm_scope": "none", "binary_mode": "declared"},
        builder=_build_univariate_rich,
        validator=_validate_univariate_rich,
    )
    register_preset(
        "multivariate_independent",
        category="narrow",
        contract_mode="streaming_ssl",
        default_kwargs={
            "seq_len": 256,
            "history_len": 128,
            "channels": 4,
            "active_channels_range": None,
            "permute_channels": True,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 8},
        default_adapter_kwargs={"streaming": True, "norm_scope": "none", "binary_mode": "declared"},
        builder=_build_mv_independent,
        validator=lambda cfg: _validate_mv_common(cfg, require_min_history=False),
    )
    register_preset(
        "multivariate_coupled",
        category="narrow",
        contract_mode="streaming_ssl",
        default_kwargs={
            "seq_len": 256,
            "history_len": 128,
            "channels": 4,
            "active_channels_range": None,
            "include_identity": False,
            "permute_channels": True,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 8},
        default_adapter_kwargs={"streaming": True, "norm_scope": "none", "binary_mode": "declared"},
        builder=_build_mv_coupled,
        validator=_validate_mv_coupled,
    )
    register_preset(
        "endogenous_past_only",
        category="narrow",
        contract_mode="streaming_ssl",
        default_kwargs={
            "seq_len": 256,
            "history_len": 128,
            "channels": 4,
            "active_channels_range": None,
            "target_prob": 0.35,
            "known_future_prob": 0.0,
            "origin_frac_range": [0.4, 0.7],
            "permute_channels": True,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 8},
        default_adapter_kwargs={"streaming": True, "norm_scope": "none", "binary_mode": "declared"},
        builder=_build_endogenous_past_only,
        validator=_validate_endogenous_past_only,
    )
    register_preset(
        "covariates_causal",
        category="narrow",
        contract_mode="forecast_grouped",
        default_kwargs={
            "seq_len": 256,
            "history_len": 128,
            "num_targets": 4,
            "active_channels_range": None,
            "roles": list(_DEFAULT_V2_ROLES),
            "driver_families": list(DEFAULT_DRIVER_FAMILIES),
            "effect_modes": list(SUPPORTED_EFFECT_MODES),
            "multi_effect_prob": 0.25,
            "target_forecast_proxy_prob": 0.15,
            "origin_frac_range": [0.35, 0.75],
            "enable_lead": True,
            "with_coupling": True,
            "permute_channels": True,
            "p_future_cut": 0.5,
            "forecast_ar_phi_range": [0.5, 0.9],
            "forecast_sigma_base_range": [0.05, 0.35],
            "forecast_growth_exp_range": [0.3, 0.7],
            "forecast_gain_range": [0.9, 1.1],
            "forecast_offset_range": [-0.15, 0.15],
            "keep_exact_families": list(EXACT_FORECAST_FAMILIES),
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 8},
        default_adapter_kwargs={
            "streaming": False,
            "norm_scope": "history",
            "binary_mode": "declared",
            "use_arcsinh": True,
        },
        builder=_build_covariates_causal,
        validator=_validate_covariates_causal,
    )
    register_preset(
        "calendar_tabular_grouped",
        category="narrow",
        contract_mode="forecast_grouped",
        default_kwargs={
            "seq_len": 256,
            "history_len": 128,
            "num_targets": 4,
            "freq": "h",
            "start_year_range": [2000, 2025],
            "roles": list(_DEFAULT_V2_ROLES),
            "driver_families": list(SUPPORTED_DRIVER_FAMILIES),
            "effect_modes": list(SUPPORTED_EFFECT_MODES),
            "origin_frac_range": [0.35, 0.75],
            "enable_lead": True,
            "with_coupling": True,
            "active_channels_range": None,
            "permute_channels": True,
            "p_future_cut": 0.5,
            "target_encode_mode": "causal_expanding",
            "prior_weight": 10.0,
            "cat_num_classes_range": [3, 12],
            "pad_calendar_channels": False,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 8},
        default_adapter_kwargs=_calendar_adapter_kwargs({"target_encode_mode": "causal_expanding"}),
        builder=_build_calendar_tabular_grouped,
        validator=_validate_calendar_tabular_grouped,
        adapter_kwargs_resolver=_calendar_adapter_kwargs,
    )
    register_preset(
        "long_range_precedent",
        category="narrow",
        contract_mode="forecast_grouped",
        default_kwargs={
            "seq_len": 65536,
            "horizon": 512,
            "origin_frac_range": None,
            "num_targets": 2,
            "num_genuine_precedents": 2,
            "num_distractor_precedents": 2,
            "chunk_size": 32768,
            "distance_range": None,
            "width_range": [1, 64],
            "post_event_prob": 0.85,
            "effect_modes": list(SUPPORTED_LONG_RANGE_EFFECT_MODES),
            "permute_channels": True,
            "p_future_cut": 0.0,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 1},
        default_adapter_kwargs={"norm_scope": "none", "binary_mode": "declared"},
        builder=_build_long_range_precedent,
        validator=_validate_long_range_precedent,
    )
    register_preset(
        "foundational_ssl_streaming",
        category="foundational",
        contract_mode="streaming_ssl",
        default_kwargs={
            "seq_len": 256,
            "history_len": 128,
            "num_targets": 6,
            "active_channels_range": None,
            "with_covariates": True,
            "roles": list(_DEFAULT_V2_ROLES),
            "driver_families": list(SUPPORTED_DRIVER_FAMILIES),
            "effect_modes": list(SUPPORTED_EFFECT_MODES),
            "multi_effect_prob": 0.25,
            "origin_frac_range": [0.35, 0.75],
            "cat_num_classes_range": [3, 12],
            "artifact_profile": "full",
            "floor_mode": "causal_expanding",
            "target_encode_mode": "causal_expanding",
            "permute_channels": True,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 8},
        default_adapter_kwargs={"streaming": True, "norm_scope": "none", "binary_mode": "declared"},
        builder=_build_foundational_ssl_streaming,
        validator=_validate_foundational_ssl_streaming,
    )
    register_preset(
        "foundational_forecast_grouped",
        category="foundational",
        contract_mode="forecast_grouped",
        default_kwargs={
            "seq_len": 256,
            "history_len": 128,
            "num_targets": 6,
            "active_channels_range": None,
            "roles": list(_DEFAULT_V2_ROLES),
            "driver_families": list(SUPPORTED_DRIVER_FAMILIES),
            "effect_modes": list(SUPPORTED_EFFECT_MODES),
            "multi_effect_prob": 0.30,
            "target_forecast_proxy_prob": 0.20,
            "origin_frac_range": [0.35, 0.75],
            "calendar_freq": "h",
            "calendar_start_year_range": [2000, 2025],
            "pad_calendar_channels": True,
            "cat_num_classes_range": [3, 12],
            "target_encode_mode": "causal_expanding",
            "prior_weight": 10.0,
            "artifact_profile": "full",
            "p_future_cut": 0.5,
            "permute_channels": True,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 8},
        default_adapter_kwargs=_calendar_adapter_kwargs({"target_encode_mode": "causal_expanding"}),
        builder=_build_foundational_forecast_grouped,
        validator=_validate_foundational_forecast_grouped,
        adapter_kwargs_resolver=_calendar_adapter_kwargs,
    )
    register_preset(
        "foundational_hybrid_full",
        category="foundational",
        contract_mode="forecast_grouped",
        default_kwargs={
            "mode": "forecast",
            "seq_len": 256,
            "history_len": 128,
            "channels": 6,
            "active_channels_range": None,
            "online_weight": 0.8,
            "offline_banks": [dict(b) for b in _DEFAULT_FOUNDATIONAL_OFFLINE_BANKS],
            "with_covariates": None,
            "covariate_roles": list(_DEFAULT_V2_ROLES),
            "multi_effect_prob": 0.25,
            "target_forecast_proxy_prob": 0.15,
            "with_calendar": None,
            "calendar_freq": "h",
            "calendar_start_year_range": [2000, 2025],
            "origin_frac_range": [0.35, 0.75],
            "p_future_cut": None,
            "permute_channels": True,
            "allowed_splits": ["train"],
            "allow_saw_text": False,
            "forbid_benchmark": True,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 8},
        default_adapter_kwargs=_hybrid_adapter_kwargs({"mode": "forecast"}),
        builder=_build_foundational_hybrid_full,
        validator=_validate_foundational_hybrid_full,
        contract_mode_resolver=_hybrid_contract_mode,
        adapter_kwargs_resolver=_hybrid_adapter_kwargs,
    )
    register_preset(
        "foundational_signal_scm_streaming",
        category="foundational",
        contract_mode="streaming_ssl",
        default_kwargs={
            "seq_len": 256,
            "history_len": 128,
            "channels": 4,
            "depth": 3,
            "max_fir_taps": 9,
            "max_lag": 4,
            "resonator_r_range": [0.35, 0.85],
            "resonator_decay_tol": 1e-3,
            "snr_db_range": [0.0, 20.0],
            "noise_floor_std_range": [0.05, 0.25],
            "colored_noise_prob": 0.5,
            "artifact_profile": "light",
            "permute_channels": True,
            "rows_per_recipe": 8,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 8},
        default_adapter_kwargs={"streaming": True, "norm_scope": "none", "binary_mode": "declared"},
        builder=_build_foundational_signal_scm_streaming,
        validator=_validate_foundational_signal_scm_streaming,
    )
    register_preset(
        "foundational_signal_scm_forecast",
        category="foundational",
        contract_mode="forecast_grouped",
        default_kwargs={
            "seq_len": 256,
            "history_len": 128,
            "channels": 4,
            "depth": 3,
            "num_exogenous_covariates": 2,
            "origin_frac_range": [0.35, 0.75],
            "max_fir_taps": 9,
            "max_lag": 4,
            "resonator_r_range": [0.35, 0.85],
            "resonator_decay_tol": 1e-3,
            "snr_db_range": [0.0, 20.0],
            "noise_floor_std_range": [0.05, 0.25],
            "colored_noise_prob": 0.5,
            "artifact_profile": "light",
            "permute_channels": True,
            "rows_per_recipe": 8,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 8},
        default_adapter_kwargs={
            "streaming": False,
            "norm_scope": "history",
            "binary_mode": "declared",
        },
        builder=_build_foundational_signal_scm_forecast,
        validator=_validate_foundational_signal_scm_forecast,
    )
    register_preset(
        "foundational_pfn_in_context",
        category="foundational",
        contract_mode="streaming_ssl",
        default_kwargs={
            "seq_len": 256,
            "history_len": 128,
            "channels": 2,
            "depth": 3,
            "num_classes": 4,
            "context_shots_per_class": 4,
            "query_shots_per_class": 4,
            "episodes_per_batch": 1,
            "max_fir_taps": 9,
            "max_lag": 4,
            "resonator_r_range": [0.35, 0.85],
            "resonator_decay_tol": 1e-3,
            "snr_db_range": [0.0, 20.0],
            "noise_floor_std_range": [0.05, 0.25],
            "colored_noise_prob": 0.5,
            "artifact_profile": "light",
            "permute_channels": False,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 1},
        default_adapter_kwargs={"streaming": True, "norm_scope": "none", "binary_mode": "declared"},
        builder=_build_foundational_pfn_in_context,
        validator=_validate_foundational_pfn_in_context,
    )
    register_preset(
        "domain_ecg_ptbxl",
        category="domain",
        contract_mode="raw_eval",
        default_kwargs={
            "seq_len": 2048,
            "sample_rate_hz": 500.0,
            "normal_prob": 0.0,
            "support_ms": 400.0,
            "noise_std": 0.15,
            "include_noisy_view": True,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 1},
        default_adapter_kwargs={"norm_scope": "none", "binary_mode": "declared"},
        builder=_build_domain_ecg_ptbxl,
        validator=_validate_domain_ecg_ptbxl,
    )
    register_preset(
        "eval_clean_ood_splits",
        category="eval",
        contract_mode="raw_eval",
        default_kwargs={
            "seq_len": 256,
            "history_len": 64,
            "channels": 4,
            "offline_banks": [dict(b) for b in _DEFAULT_EVAL_OOD_BANKS],
            "allowed_splits": ["test"],
            "allow_saw_text": False,
            "forbid_benchmark": True,
            "normalize": False,
        },
        default_pool_kwargs={"pool_steps": 1},
        default_adapter_kwargs={"norm_scope": "none", "binary_mode": "declared"},
        builder=_build_eval_clean_ood_splits,
        validator=_validate_eval_clean_ood_splits,
    )
    register_preset(
        "eval_rf_protocols",
        category="eval",
        contract_mode="raw_eval",
        default_kwargs={
            "seq_len": 1024,
            "history_len": 64,
            "num_emitters_range": [1, 3],
            "modulations": list(SUPPORTED_RF_MODULATIONS),
            "samples_per_symbol_range": [4, 8],
            "snr_db_range": [0.0, 20.0],
            "noise_floor_std_range": [0.05, 0.25],
            "carrier_freq_range": [-0.2, 0.2],
            "burst_prob": 0.5,
            "with_multipath": True,
            "jammer_prob": 0.2,
            "normalize": False,
            "permute_pairs": False,
            "with_passband_view": False,
            "passband_carrier_freq": 0.25,
            "passband_bandwidth": 0.2,
            "emit_labels": True,
        },
        default_pool_kwargs={"pool_steps": 1},
        default_adapter_kwargs={"norm_scope": "none", "binary_mode": "declared"},
        builder=_build_eval_rf_protocols,
        validator=_validate_eval_rf_protocols,
    )
    register_preset(
        "eval_acoustic_formants",
        category="eval",
        contract_mode="raw_eval",
        default_kwargs={
            "seq_len": 1024,
            "history_len": None,
            "modes": list(SUPPORTED_ACOUSTIC_MODES),
            "num_harmonics_range": [5, 16],
            "num_formants_range": [2, 3],
            "formant_freq_range": [0.03, 0.42],
            "formant_radius_range": [0.80, 0.92],
            "formant_topology": "parallel",
            "resonator_output_mode": "imag_allpole",
            "decay_tol": 1e-3,
            "snr_db_range": [0.0, 20.0],
            "noise_floor_std_range": [0.05, 0.25],
            "with_reverb": True,
            "rir_len": 33,
            "mic_fir_len": 15,
            "use_fft_conv": False,
            "colored_noise_prob": 0.5,
            "emit_labels": True,
        },
        default_pool_kwargs={"pool_steps": 1},
        default_adapter_kwargs={"norm_scope": "none", "binary_mode": "declared"},
        builder=_build_eval_acoustic_formants,
        validator=_validate_eval_acoustic_formants,
    )
    register_preset(
        "eval_spectrogram_patterns",
        category="eval",
        contract_mode="raw_eval",
        default_kwargs={
            "seq_len": 1024,
            "history_len": 112,
            "n_fft": 64,
            "hop_length": 16,
            "patterns": list(SUPPORTED_SPECTROGRAM_PATTERNS),
            "snr_db_range": [0.0, 20.0],
            "noise_floor_std_range": [0.05, 0.25],
            "with_reverb": False,
            "rir_len": 33,
            "mic_fir_len": 0,
            "use_fft_conv": False,
            "colored_noise_prob": 0.5,
            "emit_labels": True,
        },
        default_pool_kwargs={"pool_steps": 1},
        default_adapter_kwargs={"norm_scope": "none", "binary_mode": "declared"},
        builder=_build_eval_spectrogram_patterns,
        validator=_validate_eval_spectrogram_patterns,
    )


_register_builtin_presets()


def list_presets(category: PresetCategory | None = None) -> tuple[str, ...]:
    """Return sorted registered preset names, optionally filtered by category."""
    if category is not None and category not in SUPPORTED_PRESET_CATEGORIES:
        raise ValueError(
            f"Unknown preset category {category!r}; allowed={SUPPORTED_PRESET_CATEGORIES}."
        )
    if category is None:
        return tuple(sorted(_PRESET_SPECS.keys()))
    return tuple(
        sorted(name for name, spec in _PRESET_SPECS.items() if spec.category == category)
    )


def _validate_resolved_config(cfg: PresetConfig, spec: _PresetSpec) -> None:
    if cfg.category != spec.category:
        raise ValueError(
            f"PresetConfig category mismatch for {cfg.name!r}: expected {spec.category!r}, got {cfg.category!r}."
        )
    if cfg.version != spec.version:
        raise ValueError(
            f"PresetConfig version mismatch for {cfg.name!r}: expected {spec.version!r}, got {cfg.version!r}."
        )
    expected_mode = (
        spec.contract_mode_resolver(cfg.kwargs)
        if spec.contract_mode_resolver is not None
        else spec.contract_mode
    )
    if cfg.contract_mode != expected_mode:
        raise ValueError(
            f"PresetConfig contract_mode mismatch for {cfg.name!r}: "
            f"expected {expected_mode!r}, got {cfg.contract_mode!r}."
        )
    if cfg.contract_mode == "streaming_ssl":
        _validate_streaming_overrides(cfg.name, cfg.kwargs, cfg.adapter_kwargs)
    elif cfg.contract_mode == "forecast_grouped":
        _validate_forecast_no_normalize(cfg.name, cfg.kwargs)
    if spec.validator is not None:
        spec.validator(cfg)


def get_preset_config(name: str, **overrides: Any) -> PresetConfig:
    """Resolve and validate a deeply immutable ``PresetConfig`` with explicit overrides."""
    if name not in _PRESET_SPECS:
        raise KeyError(f"Unknown preset {name!r}; available={list_presets()}.")
    spec = _PRESET_SPECS[name]
    unknown = sorted(set(overrides.keys()) - set(spec.default_kwargs.keys()))
    if unknown:
        raise ValueError(
            f"Unknown override(s) for preset {name!r}: {unknown}; "
            f"allowed={sorted(spec.default_kwargs.keys())}."
        )
    merged_kwargs = copy.deepcopy(spec.default_kwargs)
    for key, value in overrides.items():
        merged_kwargs[key] = _normalize_override_numeric_type(value, spec.default_kwargs[key])
    contract_mode = (
        spec.contract_mode_resolver(merged_kwargs)
        if spec.contract_mode_resolver is not None
        else spec.contract_mode
    )
    adapter_kwargs = (
        spec.adapter_kwargs_resolver(merged_kwargs)
        if spec.adapter_kwargs_resolver is not None
        else copy.deepcopy(spec.default_adapter_kwargs)
    )
    cfg = PresetConfig(
        name=name,
        category=spec.category,
        version=spec.version,
        contract_mode=contract_mode,
        kwargs=merged_kwargs,
        recommended_pool_kwargs=copy.deepcopy(spec.default_pool_kwargs),
        adapter_kwargs=adapter_kwargs,
    )
    _validate_resolved_config(cfg, spec)
    return cfg


def build_preset(config: PresetConfig) -> BuiltPreset:
    """Validate a ``PresetConfig`` (including deserialized ones), build, and firewall-check."""
    if not isinstance(config, PresetConfig):
        raise TypeError(f"build_preset expects PresetConfig, got {type(config).__name__}.")
    if config.name not in _PRESET_SPECS:
        raise KeyError(f"Unknown preset {config.name!r}; available={list_presets()}.")
    spec = _PRESET_SPECS[config.name]
    unknown = sorted(set(config.kwargs.keys()) - set(spec.default_kwargs.keys()))
    missing = sorted(set(spec.default_kwargs.keys()) - set(config.kwargs.keys()))
    if unknown or missing:
        raise ValueError(
            f"PresetConfig kwargs mismatch for {config.name!r}: missing={missing}, unknown={unknown}."
        )
    _validate_resolved_config(config, spec)
    pipeline = spec.builder(config)
    _assert_contract_views(
        pipeline, preset_name=config.name, contract_mode=config.contract_mode
    )
    return BuiltPreset(
        pipeline=pipeline,
        config=config,
        recommended_pool_kwargs=_thaw_json(config.recommended_pool_kwargs),
        adapter_kwargs=_thaw_json(config.adapter_kwargs),
    )


def get_preset(name: str, **overrides: Any) -> BuiltPreset:
    """Validate config, build ``SynthPipeline``, verify contract invariants, and return ``BuiltPreset``."""
    return build_preset(get_preset_config(name, **overrides))


__all__ = [
    "BuiltPreset",
    "ContractMode",
    "HYBRID_FORECAST_STAGES",
    "HYBRID_STREAMING_STAGES",
    "MultiStreamBatchSchedule",
    "PRESET_SCHEMA_VERSION",
    "PresetCategory",
    "PresetConfig",
    "SUPPORTED_ARTIFACT_PROFILES",
    "SUPPORTED_CONTRACT_MODES",
    "SUPPORTED_PRESET_CATEGORIES",
    "build_preset",
    "get_preset",
    "get_preset_config",
    "list_presets",
    "register_preset",
]
