"""Diagnostic probe battery for causal, contract, streaming, and robustness checks.

All probes are strictly lazy (nothing runs at import time), expose ONLY
sanitized ``ModelInput`` (or ``GroupedForecastBatch``) objects to models via
``ProbeArm.model_input``, enforce input sanitization at runtime inside
``evaluate_probe``, keep ground-truth targets, interventions, and permutations
strictly in ``ProbeCase.evaluator_payload``, and mark every returned metadata
and evaluation summary with ``"synthetic_in_distribution_only": True``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Literal

import torch

from ..core.controls import shuffle_covariates_matched
from ..core.grouped_adapter import (
    GroupedForecastBatch,
    extract_grouped_supervision,
    to_grouped_forecast_batch,
)
from ..core.pipeline import SynthPipeline
from ..core.rng import rng_derive_seed
from ..core.types import (
    ChannelContract,
    InterventionSpec,
    ModelInput,
    Observation,
    sanitize_category_codes,
)
from ..offline.adapters import evaluate_varx_oracle_forecast, select_varx_oracle_entry
from ..offline.manifest import ShardBankReader
from ..processes.coupling import HistoryCropNode, _build_v2_coupling_mixture
from ..processes.covariates import (
    CovariateEffectsNode,
    CovariateForecastNode,
    LinkedDriversNode,
)
from ..processes.graph import ProcessGraph
from ..processes.long_range import LongRangePrecedentNode
from ..processes.spectral import RFModulationNode, RFMultipathNode
from ..processes.stochastic import _build_v2_root_mixture
from ..views.artifacts import (
    CorrelatedDropoutView,
    FutureCutoffView,
    PersistentSampleHoldView,
    TargetEncodeCategoricalView,
    VariatePermutationView,
)
from ..views.base import ViewChain
from ..views.channel import RFChannelView
from ..views.dense import DenseLatentView

ProbeExpectation = Literal[
    "respond",
    "invariant",
    "report_only",
    "equivariant",
    "degrade",
    "reference",
]

CORE_PROBE_NAMES: tuple[str, ...] = (
    "genuine_driver_sensitivity",
    "decoy_invariance",
    "spurious_role_discrimination",
    "matched_shuffle_null",
    "future_cutoff_robustness",
    "noisy_forecast_calibration",
    "permutation_equivariance",
    "streaming_causality_check",
    "missingness_burst_robustness",
    "categorical_unseen_code",
)
LONG_RANGE_PROBE_NAME = "long_range_precedent_recall"
ALL_PROBE_NAMES: tuple[str, ...] = (*CORE_PROBE_NAMES, LONG_RANGE_PROBE_NAME)
SPECTRAL_PROBE_NAMES: tuple[str, ...] = (
    "carrier_phase_cfo_invariance",
    "emitter_intervention_sensitivity",
    "analytic_snr_degradation",
)
EXTENDED_PROBE_NAMES: tuple[str, ...] = (*ALL_PROBE_NAMES, *SPECTRAL_PROBE_NAMES)


@dataclass(frozen=True)
class ProbeArm:
    """Strictly model-facing input arm (no raw ``Observation``, ``y``, or ``meta``)."""

    name: str
    role: str
    expectation: ProbeExpectation
    model_input: ModelInput | GroupedForecastBatch
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProbeCase:
    """Self-contained diagnostic probe with separated model arms and evaluator payload."""

    name: str
    description: str
    arms: tuple[ProbeArm, ...]
    evaluator_payload: dict[str, Any]
    metadata: dict[str, Any]


def _resolve_device(device: torch.device | str) -> torch.device:
    return device if isinstance(device, torch.device) else torch.device(device)


def _require_int(value: Any, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _l2(tensor: torch.Tensor) -> float:
    return float(tensor.to(dtype=torch.float64).norm().item())


def _max_abs(tensor: torch.Tensor) -> float:
    if tensor.numel() == 0:
        return 0.0
    return float(tensor.to(dtype=torch.float64).abs().amax().item())


def _assert_finite_tensor(tensor: torch.Tensor, *, name: str) -> None:
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor, got {tensor.dtype}.")
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} contains non-finite (NaN/Inf) values.")


def _validate_arm_model_input(arm: ProbeArm, *, require_streaming: bool = False) -> None:
    """Fail fast if a manually constructed arm bypasses ``ModelInput`` sanitization."""
    mi = arm.model_input
    if isinstance(mi, ModelInput):
        if mi.contract is None or type(mi.contract) is not ChannelContract:
            raise ValueError(
                f"ProbeArm {arm.name!r} requires ModelInput with an exact ChannelContract."
            )
        if mi.available_mask is None:
            raise ValueError(
                f"ProbeArm {arm.name!r} requires ModelInput.available_mask (use mask_unavailable=True)."
            )
        mi.contract.validate_for_signal(mi.x, name=f"evaluate_probe[{arm.name}]")
        mi.contract.validate_invariants()
        if require_streaming:
            if mi.has_origin_fitted_transform:
                raise ValueError(
                    f"ProbeArm {arm.name!r} violates streaming firewall (has_origin_fitted_transform=True)."
                )
            if bool((mi.contract.channel_mask & mi.contract.known_future_mask).any().item()):
                raise ValueError(
                    f"ProbeArm {arm.name!r} violates streaming firewall (active known_future_mask)."
                )
        unavailable = ~mi.available_mask
        if bool(unavailable.any().item()):
            hidden = mi.x[unavailable]
            if mi.x.is_floating_point():
                bad = ~((hidden == 0.0) | torch.isnan(hidden))
            else:
                bad = hidden != 0
            if bool(bad.any().item()):
                raise ValueError(
                    f"ProbeArm {arm.name!r} exposes unsanitized values outside available_mask "
                    "(do not pass ModelInput(mask_unavailable=False) to evaluate_probe)."
                )
        return
    if isinstance(mi, GroupedForecastBatch):
        if require_streaming and not mi.streaming:
            raise ValueError(
                f"ProbeArm {arm.name!r} requires GroupedForecastBatch(streaming=True)."
            )
        unpresent = ~mi.present_mask
        if bool(unpresent.any().item()):
            hidden = mi.x[unpresent]
            bad = ~((hidden == 0.0) | torch.isnan(hidden))
            if bool(bad.any().item()):
                raise ValueError(
                    f"ProbeArm {arm.name!r} exposes unsanitized values outside present_mask."
                )
        return
    raise TypeError(
        f"ProbeArm {arm.name!r}.model_input must be ModelInput or GroupedForecastBatch, "
        f"got {type(mi).__name__}."
    )


def _wrap_model_input(
    obs: Observation,
    *,
    include_grouped: bool,
    horizon: int,
    context_len: int,
    require_streaming: bool = False,
    norm_scope: Literal["history", "all_available", "none"] = "none",
) -> ModelInput | GroupedForecastBatch:
    model_input = ModelInput.from_observation(
        obs,
        mask_unavailable=True,
        unavailable_fill="nan" if include_grouped else "zero",
        require_streaming=require_streaming,
    )
    if not include_grouped:
        return model_input
    return to_grouped_forecast_batch(
        model_input,
        context_len=context_len,
        horizon=horizon,
        binary_mode="declared",
        norm_scope=norm_scope,
        unavailable_fill="nan",
        streaming=require_streaming,
    )


def _extract_future_targets(obs: Observation, *, origin: int, target_channels: Sequence[int]) -> torch.Tensor:
    idx = torch.tensor(list(target_channels), device=obs.x.device, dtype=torch.int64)
    return obs.x.index_select(dim=1, index=idx)[:, :, origin:].detach().clone()  # [B, C_tgt, H]


def _cyclic_roll_replace_spec(
    obs: Observation,
    *,
    channel: int,
    history_len: int,
    t_start: int,
    t_end: int,
) -> InterventionSpec:
    """Build a deterministic non-identity cross-batch donor ``replace_tensor`` spec."""
    batch_size = int(obs.x.shape[0])
    pad_prefix = torch.zeros((batch_size, history_len), dtype=obs.x.dtype, device=obs.x.device)
    donor_vis = obs.x[:, channel, :].roll(shifts=1, dims=0)  # deterministic derangement for B >= 2
    return InterventionSpec(
        target_channel=channel,
        mode="replace_tensor",
        replacement=torch.cat([pad_prefix, donor_vis], dim=-1),
        t_start=t_start,
        t_end=t_end,
    )


def _make_fixed_covariate_pipeline(
    *,
    seq_len: int,
    history_len: int,
    num_targets: int,
    roles: tuple[str, ...],
    driver_families: tuple[str, ...],
    known_future_override: tuple[bool, ...] | None,
    with_coupling: bool = False,
    origin_frac: float = 0.5,
    forecast_ar_phi: float = 0.0,
    forecast_sigma_base: float = 0.0,
    forecast_growth_exp: float = 0.0,
    forecast_gain: float = 1.0,
    forecast_offset: float = 0.0,
    keep_exact_families: tuple[str, ...] = (),
    effect_modes: tuple[str, ...] = ("additive_shift",),
    enable_lead: bool = False,
    cat_num_classes_range: tuple[int, int] = (4, 4),
    cat_unseen_prob: float = 0.25,
    channel_families: tuple[str, ...] | None = None,
    active_channels_range: tuple[int, int] | None = None,
) -> SynthPipeline:
    ops: list[Any] = [
        _build_v2_root_mixture(seq_len=seq_len, history_len=history_len, channels=num_targets)
    ]
    if with_coupling and num_targets > 1:
        ops.append(_build_v2_coupling_mixture(history_len=history_len, include_identity=True))
    if active_channels_range is not None:
        from ..processes.coupling import VariableChannelCountNode

        ops.append(
            VariableChannelCountNode(
                min_channels=active_channels_range[0],
                max_channels=active_channels_range[1],
            )
        )
    ops.extend(
        [
            LinkedDriversNode(
                seq_len=seq_len,
                history_len=history_len,
                roles=roles,
                families=driver_families,
                channel_families=channel_families,
                known_future_override=known_future_override,
                origin_frac_range=(origin_frac, origin_frac),
                # Keep sample_origin=True so _resolve_shared_origin replaces root placeholder origin=T.
                sample_origin=True,
                cat_num_classes_range=cat_num_classes_range,
                cat_unseen_prob=cat_unseen_prob,
            ),
            CovariateEffectsNode(
                history_len=history_len,
                modes=effect_modes,
                enable_lead=enable_lead,
                edge_prob=1.0,
                ensure_genuine_connected=True,
                min_lag=0,
                max_lag=2,
            ),
            HistoryCropNode(history_len=history_len),
            CovariateForecastNode(
                ar_phi_range=(forecast_ar_phi, forecast_ar_phi),
                sigma_base_range=(forecast_sigma_base, forecast_sigma_base),
                growth_exp_range=(forecast_growth_exp, forecast_growth_exp),
                gain_range=(forecast_gain, forecast_gain),
                offset_range=(forecast_offset, forecast_offset),
                keep_exact_families=keep_exact_families,
            ),
        ]
    )
    process = ProcessGraph(
        name="ProbeCovariateProcess",
        outputs={"latent", "channel_contract"},
        graph=ops,
    )
    return SynthPipeline(process=process, views={"clean": DenseLatentView()})


def _assert_origin(obs: Observation, origin: int, *, probe_name: str) -> None:
    assert obs.contract is not None
    if not bool((obs.contract.origin == origin).all().item()):
        raise RuntimeError(
            f"{probe_name} sanity failure: expected pinned origin={origin}, "
            f"got {obs.contract.origin.tolist()}."
        )


def _build_genuine_driver_sensitivity(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device, include_grouped: bool
) -> ProbeCase:
    origin = seq_len // 2
    horizon = seq_len - origin
    pipeline = _make_fixed_covariate_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=1,
        roles=("genuine_driver", "independent_decoy"),
        driver_families=("step", "gauss", "piecewise"),
        known_future_override=(True, True),
    ).to(device)
    spec = InterventionSpec(
        target_channel=1,
        mode="shift",
        value=2.5,
        t_start=history_len + origin,
        t_end=history_len + seq_len,
    )
    obs_f = pipeline(batch_size=batch_size, device=device, batch_seed=seed)["clean"]
    _assert_origin(obs_f, origin, probe_name="genuine_driver_sensitivity")
    obs_cf = pipeline(
        batch_size=batch_size, device=device, batch_seed=seed, interventions=(spec,)
    )["clean"]
    true_f = _extract_future_targets(obs_f, origin=origin, target_channels=(0,))
    true_cf = _extract_future_targets(obs_cf, origin=origin, target_channels=(0,))
    true_delta = true_cf - true_f
    mi_f = ModelInput.from_observation(obs_f, mask_unavailable=True, unavailable_fill="zero")
    mi_cf = ModelInput.from_observation(obs_cf, mask_unavailable=True, unavailable_fill="zero")
    input_delta_l2 = _l2(mi_cf.x[:, 1, origin:] - mi_f.x[:, 1, origin:])
    true_delta_l2 = _l2(true_delta)
    if true_delta_l2 <= 0.0 or input_delta_l2 <= 0.0:
        raise RuntimeError(
            "genuine_driver_sensitivity sanity failure: "
            f"true_delta_l2={true_delta_l2}, input_delta_l2={input_delta_l2}."
        )
    arms = (
        ProbeArm(
            name="factual",
            role="factual",
            expectation="reference",
            model_input=_wrap_model_input(
                obs_f, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="intervened",
            role="counterfactual",
            expectation="respond",
            model_input=_wrap_model_input(
                obs_cf, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
    )
    return ProbeCase(
        name="genuine_driver_sensitivity",
        description="Post-origin intervention on known_future genuine driver at fixed origin.",
        arms=arms,
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "target_channels": [0],
            "true_future_by_arm": {"factual": true_f, "intervened": true_cf},
            "true_target_delta": true_delta,
            "true_target_delta_l2": true_delta_l2,
            "input_delta_l2": input_delta_l2,
            "include_grouped": include_grouped,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "seed": seed,
            "device": str(device),
        },
    )


def _build_decoy_invariance(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device, include_grouped: bool
) -> ProbeCase:
    origin = seq_len // 2
    horizon = seq_len - origin
    pipeline = _make_fixed_covariate_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=1,
        roles=("genuine_driver", "independent_decoy"),
        driver_families=("step", "gauss", "piecewise"),
        known_future_override=(True, True),
    ).to(device)
    obs_f = pipeline(batch_size=batch_size, device=device, batch_seed=seed)["clean"]
    _assert_origin(obs_f, origin, probe_name="decoy_invariance")
    # Deterministic non-identity cross-batch roll & non-affine replace_tensor (avoid shift/scale).
    spec_roll = _cyclic_roll_replace_spec(
        obs_f, channel=2, history_len=history_len, t_start=history_len, t_end=history_len + seq_len
    )
    obs_perm = pipeline(
        batch_size=batch_size, device=device, batch_seed=seed, interventions=(spec_roll,)
    )["clean"]
    raw_decoy = obs_f.x[:, 2, :]  # [B, L]
    pad_prefix = torch.zeros((batch_size, history_len), dtype=raw_decoy.dtype, device=device)
    rep_vis = (-raw_decoy.roll(shifts=1, dims=0) + 1.5).flip(dims=(-1,))
    spec_rep = InterventionSpec(
        target_channel=2,
        mode="replace_tensor",
        replacement=torch.cat([pad_prefix, rep_vis], dim=-1),
        t_start=history_len,
        t_end=history_len + seq_len,
    )
    obs_rep = pipeline(
        batch_size=batch_size, device=device, batch_seed=seed, interventions=(spec_rep,)
    )["clean"]

    true_f = _extract_future_targets(obs_f, origin=origin, target_channels=(0,))
    delta_true_perm = _l2(_extract_future_targets(obs_perm, origin=origin, target_channels=(0,)) - true_f)
    delta_true_rep = _l2(_extract_future_targets(obs_rep, origin=origin, target_channels=(0,)) - true_f)

    mi_f = ModelInput.from_observation(obs_f, mask_unavailable=True, unavailable_fill="zero")
    in_delta_perm = _l2(
        ModelInput.from_observation(obs_perm, mask_unavailable=True, unavailable_fill="zero").x[:, 2, :]
        - mi_f.x[:, 2, :]
    )
    in_delta_rep = _l2(
        ModelInput.from_observation(obs_rep, mask_unavailable=True, unavailable_fill="zero").x[:, 2, :]
        - mi_f.x[:, 2, :]
    )
    if delta_true_perm != 0.0 or delta_true_rep != 0.0:
        raise RuntimeError(
            "decoy_invariance sanity failure: non-zero true target delta "
            f"(perm={delta_true_perm}, replace={delta_true_rep})."
        )
    if in_delta_perm <= 0.0 or in_delta_rep <= 0.0:
        raise RuntimeError(
            "decoy_invariance sanity failure: vacuous decoy perturbation "
            f"(perm={in_delta_perm}, replace={in_delta_rep})."
        )
    arms = (
        ProbeArm(
            name="factual",
            role="factual",
            expectation="reference",
            model_input=_wrap_model_input(
                obs_f, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="decoy_permute",
            role="decoy_cyclic_roll_replace",
            expectation="invariant",
            model_input=_wrap_model_input(
                obs_perm, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="decoy_replace",
            role="decoy_replace_tensor",
            expectation="invariant",
            model_input=_wrap_model_input(
                obs_rep, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
    )
    return ProbeCase(
        name="decoy_invariance",
        description="Deterministic non-affine decoy perturbations (cyclic roll and flipped replace_tensor) with exact zero target delta.",
        arms=arms,
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "target_channels": [0],
            "true_target_delta_l2": {
                "decoy_permute": delta_true_perm,
                "decoy_replace": delta_true_rep,
            },
            "input_delta_l2": {
                "decoy_permute": in_delta_perm,
                "decoy_replace": in_delta_rep,
            },
            "include_grouped": include_grouped,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "seed": seed,
            "device": str(device),
        },
    )


def _build_spurious_role_discrimination(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device, include_grouped: bool
) -> ProbeCase:
    origin = seq_len // 2
    horizon = seq_len - origin
    roles = (
        "genuine_driver",
        "indirect_cause",
        "confounded_proxy",
        "consequence",
        "independent_decoy",
    )
    # Channel layout: 0=target, 1=genuine_driver, 2=indirect_cause, 3=confounded_proxy, 4=consequence, 5=decoy.
    pipeline = _make_fixed_covariate_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=1,
        roles=roles,
        driver_families=("step", "gauss", "piecewise"),
        known_future_override=(True, True, True, False, True),
    ).to(device)
    obs_f = pipeline(batch_size=batch_size, device=device, batch_seed=seed)["clean"]
    _assert_origin(obs_f, origin, probe_name="spurious_role_discrimination")
    assert obs_f.contract is not None
    consequence_kf_any = bool(obs_f.contract.known_future_mask[:, 4].any().item())
    if consequence_kf_any:
        raise RuntimeError(
            "spurious_role_discrimination sanity failure: consequence received known_future_mask=True."
        )

    spec_indirect = _cyclic_roll_replace_spec(
        obs_f, channel=2, history_len=history_len, t_start=history_len + origin, t_end=history_len + seq_len
    )
    spec_proxy = _cyclic_roll_replace_spec(
        obs_f, channel=3, history_len=history_len, t_start=history_len + origin, t_end=history_len + seq_len
    )
    spec_conseq = _cyclic_roll_replace_spec(
        obs_f, channel=4, history_len=history_len, t_start=history_len, t_end=history_len + origin
    )
    obs_ind = pipeline(
        batch_size=batch_size, device=device, batch_seed=seed, interventions=(spec_indirect,)
    )["clean"]
    obs_proxy = pipeline(
        batch_size=batch_size, device=device, batch_seed=seed, interventions=(spec_proxy,)
    )["clean"]
    obs_conseq = pipeline(
        batch_size=batch_size, device=device, batch_seed=seed, interventions=(spec_conseq,)
    )["clean"]

    true_f = _extract_future_targets(obs_f, origin=origin, target_channels=(0,))
    true_deltas = {
        "indirect_cause": _l2(_extract_future_targets(obs_ind, origin=origin, target_channels=(0,)) - true_f),
        "confounded_proxy": _l2(_extract_future_targets(obs_proxy, origin=origin, target_channels=(0,)) - true_f),
        "consequence": _l2(_extract_future_targets(obs_conseq, origin=origin, target_channels=(0,)) - true_f),
    }
    mi_f = ModelInput.from_observation(obs_f, mask_unavailable=True, unavailable_fill="zero")
    in_deltas = {
        "indirect_cause": _l2(
            ModelInput.from_observation(obs_ind, mask_unavailable=True, unavailable_fill="zero").x[:, 2, :]
            - mi_f.x[:, 2, :]
        ),
        "confounded_proxy": _l2(
            ModelInput.from_observation(obs_proxy, mask_unavailable=True, unavailable_fill="zero").x[:, 3, :]
            - mi_f.x[:, 3, :]
        ),
        "consequence": _l2(
            ModelInput.from_observation(obs_conseq, mask_unavailable=True, unavailable_fill="zero").x[:, 4, :]
            - mi_f.x[:, 4, :]
        ),
    }
    if true_deltas["indirect_cause"] <= 0.0:
        raise RuntimeError(
            f"spurious_role_discrimination sanity failure: indirect_cause delta={true_deltas['indirect_cause']}."
        )
    if true_deltas["confounded_proxy"] != 0.0 or true_deltas["consequence"] != 0.0:
        raise RuntimeError(f"spurious_role_discrimination sanity failure: {true_deltas}.")
    if any(val <= 0.0 for val in in_deltas.values()):
        raise RuntimeError(f"spurious_role_discrimination vacuous input delta: {in_deltas}.")

    arms = (
        ProbeArm(
            name="factual",
            role="factual",
            expectation="reference",
            model_input=_wrap_model_input(
                obs_f, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="indirect_cause",
            role="indirect_cause",
            expectation="respond",
            model_input=_wrap_model_input(
                obs_ind, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="confounded_proxy",
            role="confounded_proxy",
            expectation="report_only",
            model_input=_wrap_model_input(
                obs_proxy, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="consequence",
            role="consequence",
            expectation="report_only",
            model_input=_wrap_model_input(
                obs_conseq, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
    )
    return ProbeCase(
        name="spurious_role_discrimination",
        description="Contrasts indirect_cause (respond, delta > 0) vs confounded_proxy/consequence (report_only, delta == 0).",
        arms=arms,
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "target_channels": [0],
            "true_target_delta_l2": true_deltas,
            "input_delta_l2": in_deltas,
            "consequence_known_future_any": consequence_kf_any,
            "include_grouped": include_grouped,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "seed": seed,
            "device": str(device),
        },
    )


def _mv_cross_channel_disagreement(orig_x: torch.Tensor, shuf_x: torch.Tensor) -> float:
    """Fraction of rows whose shuffled channels 0 and 1 originated from distinct batch rows."""
    batch_size = int(orig_x.shape[0])
    disagreed = 0
    for dst in range(batch_size):
        src0 = next(
            (s for s in range(batch_size) if torch.equal(shuf_x[dst, 0], orig_x[s, 0])),
            -1,
        )
        src1 = next(
            (s for s in range(batch_size) if torch.equal(shuf_x[dst, 1], orig_x[s, 1])),
            -1,
        )
        if src0 >= 0 and src1 >= 0 and src0 != src1:
            disagreed += 1
    return float(disagreed) / float(batch_size)


def _build_matched_shuffle_null(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device, include_grouped: bool
) -> ProbeCase:
    if batch_size < 4:
        raise ValueError(
            "matched_shuffle_null requires batch_size >= 4 so per_channel_independent "
            f"derangements reliably disrupt cross-channel target coupling, got batch_size={batch_size}."
        )
    origin = seq_len // 2
    horizon = seq_len - origin
    cov_pipe = _make_fixed_covariate_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=2,
        roles=("genuine_driver", "confounded_proxy", "consequence", "independent_decoy"),
        driver_families=("step", "gauss", "promo", "price"),
        channel_families=("promo", "gauss", "step", "price"),
        known_future_override=(True, True, False, True),
        with_coupling=True,
        origin_frac=0.5,
        active_channels_range=(2, 2),
    ).to(device)
    obs_cov = cov_pipe(batch_size=batch_size, device=device, batch_seed=seed)["clean"]
    _assert_origin(obs_cov, origin, probe_name="matched_shuffle_null")
    # Stratified covariate-only shuffle preserves target coupling to isolate covariate lift cleanly.
    rng_cov = torch.Generator(device=device).manual_seed(seed + 101)
    obs_cov_shuf = shuffle_covariates_matched(
        obs_cov, rng=rng_cov, mode="covariates_only_stratified", min_shuffled_fraction=0.95
    )

    # Zero-covariate coupled MV pipeline (no identity branch) isolates target-target coupling lift.
    mv_ops: list[Any] = [
        _build_v2_root_mixture(seq_len=seq_len, history_len=history_len, channels=2),
        _build_v2_coupling_mixture(history_len=history_len, include_identity=False),
        HistoryCropNode(history_len=history_len),
    ]
    mv_pipe = SynthPipeline(
        process=ProcessGraph(name="ProbeMVNoCov", outputs={"latent", "channel_contract"}, graph=mv_ops),
        views={"clean": DenseLatentView()},
    ).to(device)
    raw_mv = mv_pipe(batch_size=batch_size, device=device, batch_seed=seed + 202)["clean"]
    assert raw_mv.contract is not None
    pinned_origin = torch.full((batch_size,), origin, dtype=torch.int64, device=device)
    obs_mv = raw_mv.with_updates(
        contract=raw_mv.contract.replace(
            origin=pinned_origin,
            future_cutoff=torch.minimum(raw_mv.contract.future_cutoff, pinned_origin[:, None]),
        ),
        preserve_alignment=True,
    )
    obs_mv_shuf: Observation | None = None
    mv_disagree_frac = 0.0
    for attempt in range(64):
        rng_mv = torch.Generator(device=device).manual_seed(seed + 303 + attempt)
        cand = shuffle_covariates_matched(
            obs_mv, rng=rng_mv, mode="per_channel_independent", min_shuffled_fraction=0.95
        )
        frac = _mv_cross_channel_disagreement(obs_mv.x, cand.x)
        if frac >= 0.5:
            obs_mv_shuf = cand
            mv_disagree_frac = frac
            break
    if obs_mv_shuf is None:
        raise RuntimeError(
            "matched_shuffle_null failed to draw an uncoupled MV shuffle with >= 0.5 "
            f"cross-channel source disagreement within 64 attempts (batch_size={batch_size}, seed={seed})."
        )

    arm_obs = {
        "factual_cov": obs_cov,
        "shuffled_cov": obs_cov_shuf,
        "factual_mv_nocov": obs_mv,
        "shuffled_mv_nocov": obs_mv_shuf,
    }
    arms: list[ProbeArm] = []
    true_future_by_arm: dict[str, torch.Tensor] = {}
    for arm_name, obs in arm_obs.items():
        wrapped = _wrap_model_input(
            obs, include_grouped=include_grouped, horizon=horizon, context_len=origin
        )
        if include_grouped:
            assert isinstance(wrapped, GroupedForecastBatch)
            sup = extract_grouped_supervision(obs, wrapped)
            true_future_by_arm[arm_name] = sup.target_future.detach().clone()
        else:
            true_future_by_arm[arm_name] = _extract_future_targets(
                obs, origin=origin, target_channels=(0, 1)
            )
        expectation: ProbeExpectation = (
            "reference" if arm_name.startswith("factual") else "degrade"
        )
        arms.append(
            ProbeArm(
                name=arm_name,
                role=arm_name,
                expectation=expectation,
                model_input=wrapped,
                metadata={"synthetic_in_distribution_only": True},
            )
        )

    return ProbeCase(
        name="matched_shuffle_null",
        description=(
            "Origin/width/family-matched covariates_only_stratified shuffle plus zero-covariate "
            "coupled MV per_channel_independent shuffle (min_shuffled_fraction=0.95, verified cross-channel disagreement)."
        ),
        arms=tuple(arms),
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "target_channels": [0, 1],
            "min_shuffled_fraction": 0.95,
            "mv_cross_channel_disagreement": mv_disagree_frac,
            "true_future_by_arm": true_future_by_arm,
            "include_grouped": include_grouped,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "seed": seed,
            "device": str(device),
            "mv_cross_channel_disagreement": mv_disagree_frac,
        },
    )


def _build_future_cutoff_robustness(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device, include_grouped: bool
) -> ProbeCase:
    origin = seq_len // 2
    horizon = seq_len - origin
    pipeline = _make_fixed_covariate_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=1,
        roles=("genuine_driver", "genuine_driver", "independent_decoy"),
        driver_families=("step", "gauss", "piecewise"),
        known_future_override=(True, True, True),
    ).to(device)
    base_obs = pipeline(batch_size=batch_size, device=device, batch_seed=seed)["clean"]
    _assert_origin(base_obs, origin, probe_name="future_cutoff_robustness")
    true_future = _extract_future_targets(base_obs, origin=origin, target_channels=(0,))

    arms: list[ProbeArm] = []
    retained_stats: dict[str, dict[str, float]] = {}
    for p_cut in (0.0, 0.5, 1.0):
        arm_name = f"cutoff_{p_cut:.1f}"
        if p_cut == 0.0:
            obs_cut = base_obs
        else:
            view = FutureCutoffView(p_future_cut=p_cut, min_future_len=0)
            obs_cut = view(base_obs, rng=torch.Generator(device=device).manual_seed(seed + 404))
        assert obs_cut.contract is not None
        kf_mask = obs_cut.contract.known_future_mask & obs_cut.contract.channel_mask
        retained = (obs_cut.contract.future_cutoff - obs_cut.contract.origin[:, None]).clamp(min=0)
        retained_kf = retained[kf_mask].to(dtype=torch.float64)
        mean_ret = float(retained_kf.mean().item()) if retained_kf.numel() > 0 else 0.0
        min_ret = float(retained_kf.min().item()) if retained_kf.numel() > 0 else 0.0
        max_ret = float(retained_kf.max().item()) if retained_kf.numel() > 0 else 0.0
        frac_trunc = (
            float((retained_kf < float(horizon)).to(dtype=torch.float64).mean().item())
            if retained_kf.numel() > 0
            else 0.0
        )
        retained_stats[arm_name] = {
            "p_future_cut": p_cut,
            "retained_horizon_mean": mean_ret,
            "retained_horizon_min": min_ret,
            "retained_horizon_max": max_ret,
            "fraction_truncated": frac_trunc,
        }
        arms.append(
            ProbeArm(
                name=arm_name,
                role=f"p_future_cut={p_cut:.1f}",
                expectation="reference" if p_cut == 0.0 else "degrade",
                model_input=_wrap_model_input(
                    obs_cut, include_grouped=include_grouped, horizon=horizon, context_len=origin
                ),
                metadata={**retained_stats[arm_name], "synthetic_in_distribution_only": True},
            )
        )

    return ProbeCase(
        name="future_cutoff_robustness",
        description="Shared latent batch swept across p_future_cut in {0.0, 0.5, 1.0} with realized retained horizon.",
        arms=tuple(arms),
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "target_channels": [0],
            "true_future": true_future,
            "retained_horizon_stats": retained_stats,
            "include_grouped": include_grouped,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "seed": seed,
            "device": str(device),
        },
    )


def _build_noisy_forecast_calibration(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device, include_grouped: bool
) -> ProbeCase:
    origin = seq_len // 2
    horizon = seq_len - origin
    configs = (
        ("exact", 0.0, 0.0, 0.0, 1.0, 0.0, "reference"),
        ("noisy_innovation", 0.7, 0.35, 0.5, 1.0, 0.0, "degrade"),
        ("gain_offset_bias", 0.0, 0.0, 0.0, 1.25, 0.5, "degrade"),
    )
    arms: list[ProbeArm] = []
    obs_by_arm: dict[str, Observation] = {}
    for arm_name, phi, sigma, growth, gain, offset, expectation in configs:
        pipe = _make_fixed_covariate_pipeline(
            seq_len=seq_len,
            history_len=history_len,
            num_targets=1,
            roles=("genuine_driver", "genuine_driver"),
            driver_families=("step", "gauss", "piecewise"),
            known_future_override=(True, True),
            forecast_ar_phi=phi,
            forecast_sigma_base=sigma,
            forecast_growth_exp=growth,
            forecast_gain=gain,
            forecast_offset=offset,
            keep_exact_families=(),
        ).to(device)
        obs = pipe(batch_size=batch_size, device=device, batch_seed=seed)["clean"]
        _assert_origin(obs, origin, probe_name="noisy_forecast_calibration")
        obs_by_arm[arm_name] = obs
        arms.append(
            ProbeArm(
                name=arm_name,
                role=arm_name,
                expectation=expectation,  # type: ignore[arg-type]
                model_input=_wrap_model_input(
                    obs, include_grouped=include_grouped, horizon=horizon, context_len=origin
                ),
                metadata={
                    "ar_phi": phi,
                    "sigma_base": sigma,
                    "growth_exp": growth,
                    "gain": gain,
                    "offset": offset,
                    "synthetic_in_distribution_only": True,
                },
            )
        )

    exact_obs = obs_by_arm["exact"]
    true_future = _extract_future_targets(exact_obs, origin=origin, target_channels=(0,))
    pre_origin_max_diff = max(
        _max_abs(obs_by_arm[name].x[:, :, :origin] - exact_obs.x[:, :, :origin])
        for name in ("noisy_innovation", "gain_offset_bias")
    )
    target_max_diff = max(
        _max_abs(obs_by_arm[name].x[:, 0, :] - exact_obs.x[:, 0, :])
        for name in ("noisy_innovation", "gain_offset_bias")
    )
    cov_delta_l2 = {
        name: _l2(obs_by_arm[name].x[:, 1:, origin:] - exact_obs.x[:, 1:, origin:])
        for name in ("noisy_innovation", "gain_offset_bias")
    }
    if pre_origin_max_diff != 0.0 or target_max_diff != 0.0:
        raise RuntimeError(
            "noisy_forecast_calibration sanity failure: arms diverged in pre-origin or targets "
            f"(pre_origin={pre_origin_max_diff}, target={target_max_diff})."
        )
    if any(val <= 0.0 for val in cov_delta_l2.values()):
        raise RuntimeError(f"noisy_forecast_calibration vacuous perturbation: {cov_delta_l2}.")

    return ProbeCase(
        name="noisy_forecast_calibration",
        description="Shared batch_seed and RNG graph comparing exact vs noisy innovation vs gain/offset bias.",
        arms=tuple(arms),
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "target_channels": [0],
            "true_future": true_future,
            "covariate_error_l2": cov_delta_l2,
            "pre_origin_max_diff": pre_origin_max_diff,
            "include_grouped": include_grouped,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "seed": seed,
            "device": str(device),
        },
    )


def _build_permutation_equivariance(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device, include_grouped: bool
) -> ProbeCase:
    origin = seq_len // 2
    horizon = seq_len - origin
    pipeline = _make_fixed_covariate_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=2,
        roles=("genuine_driver", "independent_decoy"),
        driver_families=("step", "gauss", "piecewise"),
        known_future_override=(True, True),
        with_coupling=True,
    ).to(device)
    base_obs = pipeline(batch_size=batch_size, device=device, batch_seed=seed)["clean"]
    _assert_origin(base_obs, origin, probe_name="permutation_equivariance")
    num_channels = int(base_obs.x.shape[1])
    identity_perm = torch.arange(num_channels, dtype=torch.int64, device=device)
    derangement_perm = torch.roll(identity_perm, shifts=1)
    inv_derangement = torch.argsort(derangement_perm)

    obs_id = VariatePermutationView(fixed_perm=identity_perm)(base_obs)
    obs_der = VariatePermutationView(fixed_perm=derangement_perm)(base_obs)
    arms = (
        ProbeArm(
            name="identity_perm",
            role="identity_perm",
            expectation="reference",
            model_input=_wrap_model_input(
                obs_id, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="derangement_perm",
            role="derangement_perm",
            expectation="equivariant",
            model_input=_wrap_model_input(
                obs_der, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
    )
    return ProbeCase(
        name="permutation_equivariance",
        description="Two explicit fixed_perms (identity vs cyclic derangement), unpermuted to canonical coordinates before comparison.",
        arms=arms,
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "num_channels": num_channels,
            "target_channels": [0, 1],
            "identity_perm": identity_perm,
            "derangement_perm": derangement_perm,
            "inv_derangement": inv_derangement,
            "include_grouped": include_grouped,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "seed": seed,
            "device": str(device),
        },
    )


def _build_streaming_causality_check(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device, include_grouped: bool
) -> ProbeCase:
    t_probe = seq_len // 3
    origin = (2 * seq_len) // 3
    horizon = seq_len - origin
    ops: list[Any] = [
        _build_v2_root_mixture(seq_len=seq_len, history_len=history_len, channels=2),
        _build_v2_coupling_mixture(history_len=history_len, include_identity=True),
        HistoryCropNode(history_len=history_len),
    ]
    pipe = SynthPipeline(
        process=ProcessGraph(name="ProbeStreaming", outputs={"latent", "channel_contract"}, graph=ops),
        views={"clean": DenseLatentView()},
    ).to(device)
    raw = pipe(batch_size=batch_size, device=device, batch_seed=seed)["clean"]
    assert raw.contract is not None
    pinned_origin = torch.full((batch_size,), origin, dtype=torch.int64, device=device)
    obs_base = raw.with_updates(
        contract=raw.contract.replace(
            origin=pinned_origin,
            known_future_mask=torch.zeros_like(raw.contract.known_future_mask),
            future_cutoff=pinned_origin[:, None].expand_as(raw.contract.future_cutoff),
        ),
        preserve_alignment=True,
    )
    perturbed_x = obs_base.x.clone()
    perturbed_x[:, :, t_probe:origin] = perturbed_x[:, :, t_probe:origin] + 3.5
    obs_pert = obs_base.with_updates(x=perturbed_x, preserve_alignment=True)

    mi_base = ModelInput.from_observation(
        obs_base, mask_unavailable=True, unavailable_fill="zero", require_streaming=True
    )
    mi_pert = ModelInput.from_observation(
        obs_pert, mask_unavailable=True, unavailable_fill="zero", require_streaming=True
    )
    before_delta = _l2(mi_pert.x[:, :, :t_probe] - mi_base.x[:, :, :t_probe])
    after_delta = _l2(mi_pert.x[:, :, t_probe:origin] - mi_base.x[:, :, t_probe:origin])
    if before_delta != 0.0 or after_delta <= 0.0:
        raise RuntimeError(
            "streaming_causality_check sanity failure: "
            f"before_delta={before_delta}, after_delta={after_delta}."
        )

    arms = (
        ProbeArm(
            name="baseline",
            role="baseline",
            expectation="reference",
            model_input=_wrap_model_input(
                obs_base,
                include_grouped=include_grouped,
                horizon=horizon,
                context_len=origin,
                require_streaming=True,
            ),
            metadata={"t_probe": t_probe, "origin": origin, "synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="future_history_perturbed",
            role="future_history_perturbed",
            expectation="invariant",
            model_input=_wrap_model_input(
                obs_pert,
                include_grouped=include_grouped,
                horizon=horizon,
                context_len=origin,
                require_streaming=True,
            ),
            metadata={"t_probe": t_probe, "origin": origin, "synthetic_in_distribution_only": True},
        ),
    )
    return ProbeCase(
        name="streaming_causality_check",
        description="Perturbs visible history at t >= t_probe with t_probe < origin under require_streaming=True.",
        arms=arms,
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "t_probe": t_probe,
            "origin": origin,
            "horizon": horizon,
            "input_delta_before_probe_l2": before_delta,
            "input_delta_after_probe_l2": after_delta,
            "include_grouped": include_grouped,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "t_probe": t_probe,
            "seed": seed,
            "device": str(device),
        },
    )


def _restrict_corruption_to_history(clean_obs: Observation, corrupt_obs: Observation, *, origin: int) -> Observation:
    """Keep corruption strictly inside ``t < origin`` so future eval targets stay intact."""
    assert clean_obs.contract is not None and corrupt_obs.contract is not None
    x_out = corrupt_obs.x.clone()
    x_out[:, :, origin:] = clean_obs.x[:, :, origin:]
    obs_mask_out = corrupt_obs.contract.obs_mask.clone()
    obs_mask_out[:, :, origin:] = clean_obs.contract.obs_mask[:, :, origin:]
    return corrupt_obs.with_updates(
        x=x_out,
        contract=corrupt_obs.contract.replace(obs_mask=obs_mask_out),
        preserve_alignment=True,
    )


def _build_missingness_burst_robustness(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device, include_grouped: bool
) -> ProbeCase:
    origin = seq_len // 2
    horizon = seq_len - origin
    pipeline = _make_fixed_covariate_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=2,
        roles=("genuine_driver", "independent_decoy"),
        driver_families=("step", "gauss", "piecewise"),
        known_future_override=(True, True),
        with_coupling=True,
    ).to(device)
    clean_obs = pipeline(batch_size=batch_size, device=device, batch_seed=seed)["clean"]
    _assert_origin(clean_obs, origin, probe_name="missingness_burst_robustness")
    burst_len = max(4, seq_len // 16)
    drop_view = CorrelatedDropoutView(
        point_dropout_prob=0.10,
        block_prob=0.50,
        block_length=burst_len,
        outage_prob=0.35,
        outage_length=burst_len,
    )
    # mark_held_observed=True ensures ModelInput sees forward-filled held values rather than dropout.
    hold_view = PersistentSampleHoldView(hold_prob=0.45, mark_held_observed=True)
    obs_drop = _restrict_corruption_to_history(
        clean_obs,
        drop_view(clean_obs, rng=torch.Generator(device=device).manual_seed(seed + 505)),
        origin=origin,
    )
    obs_hold = _restrict_corruption_to_history(
        clean_obs,
        hold_view(clean_obs, rng=torch.Generator(device=device).manual_seed(seed + 606)),
        origin=origin,
    )
    true_future = _extract_future_targets(clean_obs, origin=origin, target_channels=(0, 1))
    mi_clean = ModelInput.from_observation(clean_obs, mask_unavailable=True, unavailable_fill="zero")
    mi_drop = ModelInput.from_observation(obs_drop, mask_unavailable=True, unavailable_fill="zero")
    mi_hold = ModelInput.from_observation(obs_hold, mask_unavailable=True, unavailable_fill="zero")
    assert mi_clean.available_mask is not None and mi_hold.available_mask is not None
    drop_delta = _l2(mi_drop.x[:, :, :origin] - mi_clean.x[:, :, :origin])
    both_avail = mi_clean.available_mask[:, :, :origin] & mi_hold.available_mask[:, :, :origin]
    hold_avail_changed = (
        both_avail & (mi_hold.x[:, :, :origin] != mi_clean.x[:, :, :origin])
    )
    hold_delta = _l2(mi_hold.x[:, :, :origin][both_avail] - mi_clean.x[:, :, :origin][both_avail])
    if drop_delta <= 0.0 or not bool(hold_avail_changed.any().item()) or hold_delta <= 0.0:
        raise RuntimeError(
            "missingness_burst_robustness sanity failure: vacuous history corruption "
            f"(dropout={drop_delta}, hold_available_delta={hold_delta})."
        )
    arms = (
        ProbeArm(
            name="clean",
            role="clean",
            expectation="reference",
            model_input=_wrap_model_input(
                clean_obs, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="correlated_dropout",
            role="correlated_dropout",
            expectation="degrade",
            model_input=_wrap_model_input(
                obs_drop, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"history_input_delta_l2": drop_delta, "synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="persistent_hold",
            role="persistent_hold",
            expectation="degrade",
            model_input=_wrap_model_input(
                obs_hold, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"history_input_delta_l2": hold_delta, "synthetic_in_distribution_only": True},
        ),
    )
    return ProbeCase(
        name="missingness_burst_robustness",
        description="Shared latent clean vs CorrelatedDropoutView and PersistentSampleHoldView(mark_held_observed=True) history bursts.",
        arms=arms,
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "target_channels": [0, 1],
            "true_future": true_future,
            "history_input_delta_l2": {"correlated_dropout": drop_delta, "persistent_hold": hold_delta},
            "include_grouped": include_grouped,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "seed": seed,
            "device": str(device),
        },
    )


def _build_categorical_unseen_code(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device, include_grouped: bool
) -> ProbeCase:
    origin = seq_len // 2
    horizon = seq_len - origin
    max_valid_code = 4
    pipeline = _make_fixed_covariate_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=1,
        roles=("genuine_driver",),
        driver_families=("categorical",),
        known_future_override=(True,),
        cat_num_classes_range=(max_valid_code, max_valid_code),
        cat_unseen_prob=1.0,
    ).to(device)
    base_obs = pipeline(batch_size=batch_size, device=device, batch_seed=seed)["clean"]
    _assert_origin(base_obs, origin, probe_name="categorical_unseen_code")

    x_seen = base_obs.x.clone()
    x_seen[:, 1, origin:] = x_seen[:, 1, :1].expand(batch_size, horizon)
    x_unseen = base_obs.x.clone()
    x_unseen[:, 1, :origin] = torch.remainder(x_unseen[:, 1, :origin], float(max_valid_code))
    x_unseen[:, 1, origin:] = float(max_valid_code)
    x_oob = x_unseen.clone()
    x_oob[:, 1, origin:] = float(max_valid_code + 5)

    safe_codes, is_valid = sanitize_category_codes(x_oob[:, 1, origin:], max_valid_code=max_valid_code)
    oob_sanitized_ok = bool(
        (safe_codes == (max_valid_code + 1)).all().item() and (~is_valid).all().item()
    )
    if not oob_sanitized_ok:
        raise RuntimeError("categorical_unseen_code sanity failure: sanitize_category_codes mismatch.")

    encoder = TargetEncodeCategoricalView(
        prior_weight=10.0,
        mode="history_only",
        max_valid_code=max_valid_code,
    )
    obs_seen = encoder(base_obs.with_updates(x=x_seen, preserve_alignment=True))
    obs_unseen = encoder(base_obs.with_updates(x=x_unseen, preserve_alignment=True))
    obs_oob = encoder(base_obs.with_updates(x=x_oob, preserve_alignment=True))

    unseen_encoded = obs_unseen.x[:, 1, origin:].to(dtype=torch.float64)  # [B, H]
    oob_encoded = obs_oob.x[:, 1, origin:].to(dtype=torch.float64)  # [B, H]
    row_prior = obs_unseen.x[:, 0, :origin].to(dtype=torch.float64).mean(dim=-1, keepdim=True)  # [B, 1]
    prior_val = float(row_prior.mean().item())
    unseen_prior_max_err = _max_abs(unseen_encoded - row_prior)
    oob_prior_max_err = _max_abs(oob_encoded - row_prior)
    if not bool(torch.isfinite(obs_oob.x).all().item()):
        raise RuntimeError("categorical_unseen_code sanity failure: non-finite encoded OOB values.")

    # Mark all arms report_only because post-origin codes were modified after target generation.
    arms = (
        ProbeArm(
            name="seen_post_origin",
            role="seen_post_origin",
            expectation="report_only",
            model_input=_wrap_model_input(
                obs_seen, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="unseen_post_origin",
            role="unseen_post_origin",
            expectation="report_only",
            model_input=_wrap_model_input(
                obs_unseen, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="sanitized_oob",
            role="sanitized_oob",
            expectation="report_only",
            model_input=_wrap_model_input(
                obs_oob, include_grouped=include_grouped, horizon=horizon, context_len=origin
            ),
            metadata={"oob_sanitized_ok": oob_sanitized_ok, "synthetic_in_distribution_only": True},
        ),
    )
    return ProbeCase(
        name="categorical_unseen_code",
        description="Unseen post-origin category code and out-of-range code testing TargetEncodeCategoricalView prior fallback and sanitize_category_codes (report_only).",
        arms=arms,
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "target_channels": [0],
            "max_valid_code": max_valid_code,
            "prior_value": prior_val,
            "unseen_fallback_max_err": unseen_prior_max_err,
            "oob_fallback_max_err": oob_prior_max_err,
            "oob_sanitized_ok": oob_sanitized_ok,
            "include_grouped": include_grouped,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": horizon,
            "seed": seed,
            "device": str(device),
        },
    )


def _build_long_range_precedent_recall(
    *,
    batch_size: int,
    seq_len: int,
    horizon: int,
    seed: int,
    device: torch.device,
    include_grouped: bool,
) -> ProbeCase:
    _require_int(seq_len, name="long_range_seq_len", minimum=128)
    _require_int(horizon, name="long_range_horizon", minimum=1)
    if horizon >= seq_len:
        raise ValueError(f"long_range_horizon ({horizon}) must be < long_range_seq_len ({seq_len}).")
    w_hi = min(32, max(1, seq_len // 64))
    dist_lo = max(w_hi, min(100, seq_len // 8))
    dist_hi = max(dist_lo, seq_len - horizon - max(16, w_hi))
    # Derive feasible extra-event and decay settings for short smoke sequences.
    extra_range = (0, 2) if seq_len >= 1200 else (0, 0)
    tau_hi = 48.0 if seq_len >= 1200 else max(4.0, min(16.0, float(seq_len) / 32.0))
    tau_lo = min(4.0, tau_hi * 0.5)
    node = LongRangePrecedentNode(
        seq_len=seq_len,
        horizon=horizon,
        num_targets=2,
        num_genuine_precedents=2,
        num_distractor_precedents=2,
        chunk_size=min(32_768, seq_len),
        distance_range=(dist_lo, dist_hi),
        width_range=(1, w_hi),
        extra_hist_events_range=extra_range,
        decay_tau_range=(tau_lo, tau_hi),
        max_effect_tail=min(256, max(16, seq_len // 4)),
        post_event_prob=1.0,
        node_name="probe_lr",
    )
    pipe = SynthPipeline(
        process=ProcessGraph(name="ProbeLongRange", outputs={"latent", "channel_contract"}, graph=node),
        views={"clean": DenseLatentView()},
    ).to(device)
    obs_with = pipe(batch_size=batch_size, device=device, batch_seed=seed)["clean"]
    assert obs_with.contract is not None
    lr_meta = obs_with.meta["process"]["long_range_precedent"]
    post_fires = lr_meta["post_fires"]  # bool[B, 4]
    genuine_fired = post_fires[:, :2].any(dim=1)  # bool[B]
    if not bool(genuine_fired.any().item()):
        raise RuntimeError("long_range_precedent_recall sanity failure: no row fired post-origin event.")

    origin_vec = obs_with.contract.origin  # [B]
    t_idx = torch.arange(seq_len, device=device, dtype=torch.int64)[None, :]  # [1, L]
    in_hist = t_idx < origin_vec[:, None]  # [B, L]
    x_erased = obs_with.x.clone()
    x_erased[:, 2:4, :] = torch.where(
        in_hist[:, None, :], torch.zeros_like(x_erased[:, 2:4, :]), x_erased[:, 2:4, :]
    )
    obs_erased = obs_with.with_updates(x=x_erased, preserve_alignment=True)
    hist_delta = _l2(x_erased[:, 2:4, :] - obs_with.x[:, 2:4, :])
    if hist_delta <= 0.0:
        raise RuntimeError("long_range_precedent_recall sanity failure: erased precedent delta is zero.")

    h_offsets = torch.arange(horizon, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, H]
    idx_h = (origin_vec[:, None, None] + h_offsets).clamp(max=seq_len - 1).expand(batch_size, 2, horizon)
    true_future = torch.gather(obs_with.x[:, :2, :], dim=-1, index=idx_h).detach().clone()  # [B, 2, H]
    context_len = int(origin_vec.min().item())
    arms = (
        ProbeArm(
            name="with_precedent",
            role="with_precedent",
            expectation="reference",
            model_input=_wrap_model_input(
                obs_with,
                include_grouped=include_grouped,
                horizon=horizon,
                context_len=context_len,
                norm_scope="none",
            ),
            metadata={"synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="erased_precedent",
            role="erased_precedent",
            expectation="degrade",
            model_input=_wrap_model_input(
                obs_erased,
                include_grouped=include_grouped,
                horizon=horizon,
                context_len=context_len,
                norm_scope="none",
            ),
            metadata={"history_erased_delta_l2": hist_delta, "synthetic_in_distribution_only": True},
        ),
    )
    return ProbeCase(
        name=LONG_RANGE_PROBE_NAME,
        description="Conditions on post-event firing and scores forecast error degradation when erasing historical precedent.",
        arms=arms,
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin_vec": origin_vec.detach().clone(),
            "horizon": horizon,
            "target_channels": [0, 1],
            "genuine_fired_mask": genuine_fired.detach().clone(),
            "true_future": true_future,
            "history_erased_delta_l2": hist_delta,
            "include_grouped": include_grouped,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "horizon": horizon,
            "seed": seed,
            "device": str(device),
            "num_post_event_rows": int(genuine_fired.sum().item()),
        },
    )


def _build_carrier_phase_cfo_invariance(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device
) -> ProbeCase:
    """Paired factual vs random carrier phase/CFO rotation on identical RF baseband I/Q."""
    rf_h = max(history_len, 64)
    pipe = SynthPipeline(
        process=ProcessGraph(
            name="ProbeSpectralCFO",
            outputs={"latent", "channel_contract"},
            graph=[
                RFModulationNode(
                    seq_len=seq_len,
                    history_len=rf_h,
                    num_emitters_range=(1, 2),
                    modulations=("bpsk", "qpsk", "qam16", "gfsk"),
                    burst_prob=0.0,
                    snr_db_range=(10.0, 10.0),
                    noise_floor_std_range=(0.1, 0.1),
                    carrier_freq_range=(-0.12, 0.12),
                ),
                HistoryCropNode(history_len=rf_h, events_key=None),
            ],
            base_meta={"saw_text": False},
        ),
        views={"clean": DenseLatentView()},
    ).to(device)
    obs_f = pipe(batch_size=batch_size, device=device, batch_seed=seed)["clean"]
    cfo_rng = torch.Generator(device=device).manual_seed(rng_derive_seed(seed, 101))
    two_pi = 2.0 * math.pi
    phi0 = torch.rand((batch_size,), generator=cfo_rng, device=device, dtype=torch.float64) * two_pi
    cfo = (torch.rand((batch_size,), generator=cfo_rng, device=device, dtype=torch.float64) * 2.0 - 1.0) * 0.05
    t_idx = torch.arange(seq_len, device=device, dtype=torch.float64)[None, :]  # [1, L]
    phase = torch.remainder(phi0[:, None] + two_pi * cfo[:, None] * t_idx, two_pi)
    cos_p = torch.cos(phase)
    sin_p = torch.sin(phase)
    re_f = obs_f.x[:, 0, :].to(dtype=torch.float64)
    im_f = obs_f.x[:, 1, :].to(dtype=torch.float64)
    re_rot = re_f * cos_p - im_f * sin_p
    im_rot = re_f * sin_p + im_f * cos_p
    x_rot = torch.stack([re_rot, im_rot], dim=1).to(dtype=obs_f.x.dtype)
    obs_rot = obs_f.with_updates(x=x_rot, preserve_alignment=True)

    pow_f = re_f.square() + im_f.square()
    pow_rot = x_rot[:, 0, :].to(dtype=torch.float64).square() + x_rot[:, 1, :].to(dtype=torch.float64).square()
    max_power_diff = _max_abs(pow_rot - pow_f)
    input_delta_l2 = _l2(x_rot - obs_f.x)
    if max_power_diff >= 1e-4 or input_delta_l2 <= 0.0:
        raise RuntimeError(
            f"carrier_phase_cfo_invariance sanity failure: max_power_diff={max_power_diff}, "
            f"input_delta_l2={input_delta_l2}."
        )
    mi_f = ModelInput.from_observation(obs_f, mask_unavailable=True, unavailable_fill="zero", require_streaming=True)
    mi_rot = ModelInput.from_observation(obs_rot, mask_unavailable=True, unavailable_fill="zero", require_streaming=True)
    cfo_list = [float(v) for v in cfo.tolist()]
    phi0_list = [float(v) for v in phi0.tolist()]
    arms = (
        ProbeArm(
            name="factual",
            role="factual",
            expectation="reference",
            model_input=mi_f,
            metadata={"cfo_cycles_per_sample": [0.0] * batch_size, "synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="cfo_rotated",
            role="cfo_rotated",
            expectation="invariant",
            model_input=mi_rot,
            metadata={
                "cfo_cycles_per_sample": cfo_list,
                "phase0_rad": phi0_list,
                "synthetic_in_distribution_only": True,
            },
        ),
    )
    return ProbeCase(
        name="carrier_phase_cfo_invariance",
        description="Paired factual vs random carrier phase/CFO rotation on identical RF baseband I/Q (power-invariant).",
        arms=arms,
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "horizon": seq_len,
            "input_delta_l2": input_delta_l2,
            "max_power_diff": max_power_diff,
            "cfo_cycles_per_sample": cfo_list,
            "phase0_rad": phi0_list,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "horizon": seq_len,
            "seed": seed,
            "device": str(device),
            "saw_text": False,
        },
    )


def _build_emitter_intervention_sensitivity(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device
) -> ProbeCase:
    """Paired factual vs ``do(emitter=0, mode='zero', t_start=H+origin)`` on multi-emitter RF I/Q."""
    rf_h = max(history_len, 64)
    origin = seq_len // 2
    pipe = SynthPipeline(
        process=ProcessGraph(
            name="ProbeSpectralEmitterDo",
            outputs={"latent", "channel_contract", "events"},
            graph=[
                RFModulationNode(
                    seq_len=seq_len,
                    history_len=rf_h,
                    num_emitters_range=(2, 3),
                    modulations=("bpsk", "qpsk", "qam16", "gfsk"),
                    burst_prob=0.0,
                    snr_db_range=(10.0, 15.0),
                    noise_floor_std_range=(0.1, 0.1),
                    carrier_freq_range=(-0.15, 0.15),
                    node_name="RFModulationNode",
                ),
                RFMultipathNode(history_len=rf_h, num_taps=5),
                HistoryCropNode(history_len=rf_h, events_key="events"),
            ],
            base_meta={"saw_text": False},
        ),
        views={
            "clean": DenseLatentView(),
            "iq": ViewChain(
                DenseLatentView(),
                RFChannelView(representation="iq", add_awgn=True, jammer_prob=0.0),
            ),
        },
    ).to(device)
    spec = InterventionSpec(
        node_name="RFModulationNode",
        target_channel=0,
        mode="zero",
        t_start=rf_h + origin,
    )
    out_f = pipe(batch_size=batch_size, device=device, batch_seed=seed)
    out_cf = pipe(batch_size=batch_size, device=device, batch_seed=seed, interventions=(spec,))
    obs_f = out_f["iq"]
    obs_cf = out_cf["iq"]
    clean_f = out_f["clean"]
    clean_cf = out_cf["clean"]

    true_delta = obs_cf.x[:, :, origin:] - obs_f.x[:, :, origin:]
    true_target_delta_l2 = _l2(true_delta)
    pre_origin_max_diff = _max_abs(obs_cf.x[:, :, :origin] - obs_f.x[:, :, :origin])
    noise_f = obs_f.x - clean_f.x
    noise_cf = obs_cf.x - clean_cf.x
    noise_max_diff = _max_abs(noise_cf - noise_f)
    noise_seed_equal = (
        obs_f.view_meta("RFChannelView")["seed"] == obs_cf.view_meta("RFChannelView")["seed"]
    )
    if (
        true_target_delta_l2 <= 0.0
        or pre_origin_max_diff != 0.0
        or not noise_seed_equal
        or noise_max_diff > 1e-6
    ):
        raise RuntimeError(
            f"emitter_intervention_sensitivity sanity failure: "
            f"true_target_delta_l2={true_target_delta_l2}, "
            f"pre_origin_max_diff={pre_origin_max_diff}, "
            f"noise_seed_equal={noise_seed_equal}, noise_max_diff={noise_max_diff}."
        )
    mi_f = ModelInput.from_observation(obs_f, mask_unavailable=True, unavailable_fill="zero", require_streaming=True)
    mi_cf = ModelInput.from_observation(obs_cf, mask_unavailable=True, unavailable_fill="zero", require_streaming=True)
    input_delta_l2 = _l2(mi_cf.x - mi_f.x)
    arms = (
        ProbeArm(
            name="factual",
            role="factual",
            expectation="reference",
            model_input=mi_f,
            metadata={"synthetic_in_distribution_only": True},
        ),
        ProbeArm(
            name="intervened",
            role="do_emitter_0_zero",
            expectation="respond",
            model_input=mi_cf,
            metadata={"t_start_visible": origin, "synthetic_in_distribution_only": True},
        ),
    )
    return ProbeCase(
        name="emitter_intervention_sensitivity",
        description="Paired factual vs do(emitter=0, mode='zero', t_start=H+origin) on multi-emitter RF I/Q.",
        arms=arms,
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": seq_len - origin,
            "true_target_delta_l2": true_target_delta_l2,
            "input_delta_l2": input_delta_l2,
            "pre_origin_max_diff": pre_origin_max_diff,
            "noise_max_diff": noise_max_diff,
            "noise_seed_equal": noise_seed_equal,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": seq_len - origin,
            "seed": seed,
            "device": str(device),
            "saw_text": False,
        },
    )


def _build_analytic_snr_degradation(
    *, batch_size: int, seq_len: int, history_len: int, seed: int, device: torch.device
) -> ProbeCase:
    """Identical latent RF waveforms across noise-floor-first SNR levels (20, 5, -5 dB)."""
    rf_h = max(history_len, 64)
    origin = seq_len // 2
    snr_levels = (20.0, 5.0, -5.0)
    arm_names = ("snr_20db", "snr_5db", "snr_neg5db")
    base_sigma = 0.1
    pipe = SynthPipeline(
        process=ProcessGraph(
            name="ProbeAnalyticSNR",
            outputs={"latent", "channel_contract"},
            graph=[
                RFModulationNode(
                    seq_len=seq_len,
                    history_len=rf_h,
                    # Single continuous emitter guarantees unit nominal power matching nominal_snr_db.
                    num_emitters_range=(1, 1),
                    modulations=("bpsk", "qpsk", "qam16", "gfsk"),
                    burst_prob=0.0,
                    snr_db_range=(0.0, 0.0),
                    noise_floor_std_range=(base_sigma, base_sigma),
                    carrier_freq_range=(-0.15, 0.15),
                    node_name="RFModulationNode",
                ),
                HistoryCropNode(history_len=rf_h, events_key=None),
            ],
            base_meta={"saw_text": False},
        ),
        views={
            "clean": DenseLatentView(),
            "iq": ViewChain(
                DenseLatentView(),
                RFChannelView(representation="iq", add_awgn=True, jammer_prob=0.0),
            ),
        },
    ).to(device)
    out_f = pipe(batch_size=batch_size, device=device, batch_seed=seed)
    spec = InterventionSpec(
        node_name="RFModulationNode",
        target_channel=0,
        mode="zero",
        t_start=rf_h + origin,
    )
    out_cf = pipe(batch_size=batch_size, device=device, batch_seed=seed, interventions=(spec,))

    # Normalize latent waveform analytically by known base_sigma (zero empirical power estimate).
    clean_unit_f = out_f["clean"].x / base_sigma
    clean_unit_cf = out_cf["clean"].x / base_sigma
    noise_rng = torch.Generator(device=device).manual_seed(rng_derive_seed(seed, 202))
    unit_noise = torch.randn(
        clean_unit_f.shape, generator=noise_rng, device=device, dtype=torch.float64
    ) / math.sqrt(2.0)  # E[n_I^2] = E[n_Q^2] = 1/2 -> E[|n|^2] = 1

    arms: list[ProbeArm] = []
    realized_snrs: dict[str, float] = {}
    prefix_indep_diff = 0.0
    sig_pow = float(clean_unit_f.to(dtype=torch.float64).square().sum(dim=1).mean().item())
    for idx, (arm_name, snr_db) in enumerate(zip(arm_names, snr_levels, strict=True)):
        sigma = math.pow(10.0, -snr_db / 20.0)
        noisy_f = (clean_unit_f.to(dtype=torch.float64) + sigma * unit_noise).to(dtype=clean_unit_f.dtype)
        noisy_cf = (clean_unit_cf.to(dtype=torch.float64) + sigma * unit_noise).to(dtype=clean_unit_cf.dtype)
        prefix_indep_diff = max(
            prefix_indep_diff, _max_abs(noisy_cf[:, :, :origin] - noisy_f[:, :, :origin])
        )
        noi_pow = float((sigma * unit_noise).square().sum(dim=1).mean().item())
        realized_snrs[arm_name] = 10.0 * math.log10(max(sig_pow, 1e-24) / max(noi_pow, 1e-24))
        obs = out_f["clean"].with_updates(x=noisy_f, preserve_alignment=True)
        mi = ModelInput.from_observation(obs, mask_unavailable=True, unavailable_fill="zero", require_streaming=True)
        expectation: ProbeExpectation = "reference" if idx == 0 else "degrade"
        arms.append(
            ProbeArm(
                name=arm_name,
                role=f"snr_{snr_db:g}db",
                expectation=expectation,
                model_input=mi,
                metadata={
                    "nominal_snr_db": snr_db,
                    "noise_floor_std": sigma,
                    "realized_snr_db": realized_snrs[arm_name],
                    "synthetic_in_distribution_only": True,
                },
            )
        )
    if prefix_indep_diff != 0.0:
        raise RuntimeError(
            f"analytic_snr_degradation sanity failure: pre-origin scaling leaked future burst "
            f"(max_diff={prefix_indep_diff})."
        )
    if not (realized_snrs["snr_20db"] > realized_snrs["snr_5db"] > realized_snrs["snr_neg5db"]):
        raise RuntimeError(
            f"analytic_snr_degradation sanity failure: non-monotone realized SNRs {realized_snrs}."
        )
    return ProbeCase(
        name="analytic_snr_degradation",
        description="Identical latent RF waveforms swept across noise-floor-first SNR levels (20, 5, -5 dB).",
        arms=tuple(arms),
        evaluator_payload={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": seq_len,
            "clean_latent": clean_unit_f.detach().clone(),
            "nominal_snr_db": dict(zip(arm_names, snr_levels, strict=True)),
            "realized_snr_db": realized_snrs,
            "prefix_independence_max_diff": prefix_indep_diff,
            "synthetic_in_distribution_only": True,
        },
        metadata={
            "synthetic_in_distribution_only": True,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "origin": origin,
            "horizon": seq_len,
            "seed": seed,
            "device": str(device),
            "saw_text": False,
        },
    )


def build_probe_suite(
    probes: Sequence[str] | None = None,
    *,
    batch_size: int = 32,
    seq_len: int = 256,
    seed: int = 0,
    device: torch.device | str = "cpu",
    include_grouped: bool = False,
    include_long_range: bool = False,
    include_spectral: bool = False,
    long_range_seq_len: int = 8192,
    long_range_horizon: int = 256,
) -> dict[str, ProbeCase]:
    """Lazily construct the requested subset of panel-hardened diagnostic probes."""
    _require_int(batch_size, name="batch_size", minimum=2)
    _require_int(seq_len, name="seq_len", minimum=64)
    _require_int(seed, name="seed", minimum=0)
    if not isinstance(include_grouped, bool):
        raise TypeError(f"include_grouped must be a bool, got {type(include_grouped).__name__}.")
    if not isinstance(include_long_range, bool):
        raise TypeError(
            f"include_long_range must be a bool, got {type(include_long_range).__name__}."
        )
    if not isinstance(include_spectral, bool):
        raise TypeError(
            f"include_spectral must be a bool, got {type(include_spectral).__name__}."
        )
    if seq_len % 2 != 0:
        raise ValueError(f"seq_len must be even for clean origin split, got {seq_len}.")

    eff_device = _resolve_device(device)
    if probes is None:
        sel_list = list(CORE_PROBE_NAMES)
        if include_long_range:
            sel_list.append(LONG_RANGE_PROBE_NAME)
        if include_spectral:
            sel_list.extend(SPECTRAL_PROBE_NAMES)
        selected = tuple(sel_list)
    else:
        if isinstance(probes, (str, bytes)):
            raise TypeError("probes must be a sequence of probe names, not a string.")
        selected_list = list(probes)
        unknown = [name for name in selected_list if name not in EXTENDED_PROBE_NAMES]
        if unknown:
            raise ValueError(
                f"Unknown probe name(s): {unknown}; allowed={EXTENDED_PROBE_NAMES}."
            )
        if len(set(selected_list)) != len(selected_list):
            raise ValueError(f"Duplicate probe names in {selected_list!r}.")
        selected = tuple(selected_list)

    if include_grouped and any(name in SPECTRAL_PROBE_NAMES for name in selected):
        raise ValueError(
            "Spectral probes expose raw streaming I/Q ModelInput arms and do not support "
            "include_grouped=True; pass include_grouped=False when requesting spectral probes."
        )

    history_len = max(32, seq_len // 2)
    builders: dict[str, Callable[[], ProbeCase]] = {
        "genuine_driver_sensitivity": lambda: _build_genuine_driver_sensitivity(
            batch_size=batch_size, seq_len=seq_len, history_len=history_len, seed=seed, device=eff_device, include_grouped=include_grouped
        ),
        "decoy_invariance": lambda: _build_decoy_invariance(
            batch_size=batch_size, seq_len=seq_len, history_len=history_len, seed=seed + 1, device=eff_device, include_grouped=include_grouped
        ),
        "spurious_role_discrimination": lambda: _build_spurious_role_discrimination(
            batch_size=batch_size, seq_len=seq_len, history_len=history_len, seed=seed + 2, device=eff_device, include_grouped=include_grouped
        ),
        "matched_shuffle_null": lambda: _build_matched_shuffle_null(
            batch_size=batch_size, seq_len=seq_len, history_len=history_len, seed=seed + 3, device=eff_device, include_grouped=include_grouped
        ),
        "future_cutoff_robustness": lambda: _build_future_cutoff_robustness(
            batch_size=batch_size, seq_len=seq_len, history_len=history_len, seed=seed + 4, device=eff_device, include_grouped=include_grouped
        ),
        "noisy_forecast_calibration": lambda: _build_noisy_forecast_calibration(
            batch_size=batch_size, seq_len=seq_len, history_len=history_len, seed=seed + 5, device=eff_device, include_grouped=include_grouped
        ),
        "permutation_equivariance": lambda: _build_permutation_equivariance(
            batch_size=batch_size, seq_len=seq_len, history_len=history_len, seed=seed + 6, device=eff_device, include_grouped=include_grouped
        ),
        "streaming_causality_check": lambda: _build_streaming_causality_check(
            batch_size=batch_size, seq_len=seq_len, history_len=history_len, seed=seed + 7, device=eff_device, include_grouped=include_grouped
        ),
        "missingness_burst_robustness": lambda: _build_missingness_burst_robustness(
            batch_size=batch_size, seq_len=seq_len, history_len=history_len, seed=seed + 8, device=eff_device, include_grouped=include_grouped
        ),
        "categorical_unseen_code": lambda: _build_categorical_unseen_code(
            batch_size=batch_size, seq_len=seq_len, history_len=history_len, seed=seed + 9, device=eff_device, include_grouped=include_grouped
        ),
        LONG_RANGE_PROBE_NAME: lambda: _build_long_range_precedent_recall(
            batch_size=batch_size,
            seq_len=long_range_seq_len,
            horizon=long_range_horizon,
            seed=seed + 10,
            device=eff_device,
            include_grouped=include_grouped,
        ),
        "carrier_phase_cfo_invariance": lambda: _build_carrier_phase_cfo_invariance(
            batch_size=batch_size,
            seq_len=seq_len,
            history_len=history_len,
            seed=seed + 11,
            device=eff_device,
        ),
        "emitter_intervention_sensitivity": lambda: _build_emitter_intervention_sensitivity(
            batch_size=batch_size,
            seq_len=seq_len,
            history_len=history_len,
            seed=seed + 12,
            device=eff_device,
        ),
        "analytic_snr_degradation": lambda: _build_analytic_snr_degradation(
            batch_size=batch_size,
            seq_len=seq_len,
            history_len=history_len,
            seed=seed + 13,
            device=eff_device,
        ),
    }
    return {name: builders[name]() for name in selected}


def _align_target_pred(
    pred: torch.Tensor,
    *,
    arm: ProbeArm,
    batch_size: int,
    seq_len: int,
    target_channels: Sequence[int],
    horizon: int,
    origin: int | None,
    origin_vec: torch.Tensor | None = None,
) -> torch.Tensor:
    if not isinstance(pred, torch.Tensor):
        raise TypeError(f"predict_fn must return a torch.Tensor, got {type(pred).__name__}.")
    _assert_finite_tensor(pred, name=f"predict_fn[{arm.name}]")
    if isinstance(arm.model_input, GroupedForecastBatch):
        expected_rows = int(arm.model_input.target_mask.sum().item())
        if pred.ndim != 2 or tuple(pred.shape) != (expected_rows, horizon):
            raise ValueError(
                f"Grouped predict_fn[{arm.name}] must return ({expected_rows}, {horizon}), "
                f"got {tuple(pred.shape)}."
            )
        return pred
    assert isinstance(arm.model_input, ModelInput)
    num_in_channels = int(arm.model_input.x.shape[1])
    if pred.ndim != 3:
        raise ValueError(
            f"ModelInput predict_fn[{arm.name}] must return 3-D tensor [B, C_out, H_or_L], "
            f"got {tuple(pred.shape)}."
        )
    if pred.shape[0] != batch_size:
        raise ValueError(
            f"predict_fn[{arm.name}] batch dim {pred.shape[0]} does not match expected {batch_size}."
        )
    if pred.shape[1] not in (len(target_channels), num_in_channels):
        raise ValueError(
            f"predict_fn[{arm.name}] channel dim {pred.shape[1]} must be "
            f"{len(target_channels)} (targets only) or {num_in_channels} (all channels)."
        )
    if pred.shape[2] == horizon:
        sliced = pred
    elif pred.shape[2] == seq_len and origin is not None:
        sliced = pred[:, :, origin : origin + horizon]
    elif pred.shape[2] == seq_len and origin_vec is not None:
        h_offsets = torch.arange(horizon, device=pred.device, dtype=torch.int64)[None, None, :]
        idx_h = (
            origin_vec.to(device=pred.device)[:, None, None] + h_offsets
        ).clamp(max=seq_len - 1).expand(batch_size, pred.shape[1], horizon)
        sliced = torch.gather(pred, dim=-1, index=idx_h)
    else:
        raise ValueError(
            f"predict_fn[{arm.name}] time dim {pred.shape[2]} must equal horizon={horizon} "
            f"or full seq_len={seq_len}."
        )
    if sliced.shape[1] == len(target_channels):
        return sliced
    idx = torch.tensor(list(target_channels), device=sliced.device, dtype=torch.int64)
    return sliced.index_select(dim=1, index=idx)


def _mse_mae(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    t_dev = target.to(dtype=torch.float64, device=pred.device)
    if tuple(pred.shape) != tuple(t_dev.shape):
        raise ValueError(
            f"Aligned prediction shape {tuple(pred.shape)} does not match target shape {tuple(t_dev.shape)}."
        )
    diff = pred.to(dtype=torch.float64) - t_dev
    return float(diff.square().mean().item()), float(diff.abs().mean().item())


def _canonicalize_perm_pred(
    pred: torch.Tensor,
    *,
    arm: ProbeArm,
    perm: torch.Tensor,
    batch_size: int,
    seq_len: int,
    num_channels: int,
    target_channels: Sequence[int],
    horizon: int,
    origin: int,
) -> torch.Tensor:
    if not isinstance(pred, torch.Tensor):
        raise TypeError(f"predict_fn must return a torch.Tensor, got {type(pred).__name__}.")
    _assert_finite_tensor(pred, name=f"predict_fn[{arm.name}]")
    inv_perm = torch.argsort(perm)
    if isinstance(arm.model_input, GroupedForecastBatch):
        batch = arm.model_input
        rows = batch.row_batch_index[batch.target_mask].to(device=pred.device)
        chs = batch.row_channel_index[batch.target_mask].to(device=pred.device)
        if pred.ndim != 2 or tuple(pred.shape) != (int(rows.shape[0]), horizon):
            raise ValueError(
                f"Grouped permutation_equivariance[{arm.name}] expects "
                f"({int(rows.shape[0])}, {horizon}), got {tuple(pred.shape)}."
            )
        full = torch.full(
            (batch.num_groups, num_channels, horizon),
            float("nan"),
            dtype=torch.float64,
            device=pred.device,
        )
        full[rows, chs] = pred.to(dtype=torch.float64)
        canon_chs = perm.to(device=pred.device)[chs]
        out = torch.full_like(full, float("nan"))
        out[rows, canon_chs] = full[rows, chs]
        t_idx = torch.tensor(list(target_channels), device=pred.device, dtype=torch.int64)
        return out.index_select(dim=1, index=t_idx)

    if pred.ndim != 3:
        raise ValueError(f"Expected 3-D prediction, got {tuple(pred.shape)}.")
    if pred.shape[0] != batch_size or pred.shape[1] != num_channels:
        raise ValueError(
            f"permutation_equivariance[{arm.name}] requires shape "
            f"({batch_size}, {num_channels}, {horizon} or {seq_len}), got {tuple(pred.shape)}."
        )
    if pred.shape[2] == horizon:
        sliced = pred
    elif pred.shape[2] == seq_len:
        sliced = pred[:, :, origin : origin + horizon]
    else:
        raise ValueError(
            f"permutation_equivariance[{arm.name}] time dim {pred.shape[2]} must equal "
            f"horizon={horizon} or seq_len={seq_len}."
        )
    idx = inv_perm.to(device=sliced.device)[None, :, None].expand(
        batch_size, num_channels, horizon
    )
    canon = torch.gather(sliced.to(dtype=torch.float64), dim=1, index=idx)
    t_idx = torch.tensor(list(target_channels), device=sliced.device, dtype=torch.int64)
    return canon.index_select(dim=1, index=t_idx)


def _validate_spectral_pred(
    tensor: Any,
    *,
    name: str,
    batch_size: int,
    ref: torch.Tensor | None = None,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"predict_fn must return torch.Tensor for {name}, got {type(tensor).__name__}.")
    _assert_finite_tensor(tensor, name=name)
    if tensor.ndim < 2 or tensor.shape[0] != batch_size or tensor.numel() == 0:
        raise ValueError(
            f"{name} must be a non-empty tensor with shape [{batch_size}, ...], "
            f"got {tuple(tensor.shape)}."
        )
    if ref is not None:
        if tuple(tensor.shape) != tuple(ref.shape):
            raise ValueError(
                f"{name} shape {tuple(tensor.shape)} does not match reference shape {tuple(ref.shape)}."
            )
        if tensor.device != ref.device:
            raise ValueError(
                f"{name} device {tensor.device} does not match reference device {ref.device}."
            )
    return tensor


def evaluate_probe(
    case: ProbeCase,
    predict_fn: Callable[[ModelInput | GroupedForecastBatch], torch.Tensor],
) -> dict[str, Any]:
    """Validate arm sanitization, run ``predict_fn`` strictly on ``model_input``, and score metrics."""
    if not isinstance(case, ProbeCase):
        raise TypeError(f"evaluate_probe expects ProbeCase, got {type(case).__name__}.")
    if not callable(predict_fn):
        raise TypeError("predict_fn must be callable.")

    is_streaming_probe = case.name == "streaming_causality_check"
    for arm in case.arms:
        _validate_arm_model_input(arm, require_streaming=is_streaming_probe)

    preds: dict[str, torch.Tensor] = {
        arm.name: predict_fn(arm.model_input) for arm in case.arms
    }
    ev = case.evaluator_payload
    out: dict[str, Any] = {
        "probe": case.name,
        "synthetic_in_distribution_only": True,
        "arm_expectations": {arm.name: arm.expectation for arm in case.arms},
    }

    if case.name == "genuine_driver_sensitivity":
        target_ch = ev["target_channels"]
        horizon = int(ev["horizon"])
        origin = int(ev["origin"])
        bs = int(ev["batch_size"])
        sl = int(ev["seq_len"])
        pf = _align_target_pred(
            preds["factual"], arm=case.arms[0], batch_size=bs, seq_len=sl,
            target_channels=target_ch, horizon=horizon, origin=origin,
        ).to(dtype=torch.float64)
        pcf = _align_target_pred(
            preds["intervened"], arm=case.arms[1], batch_size=bs, seq_len=sl,
            target_channels=target_ch, horizon=horizon, origin=origin,
        ).to(dtype=torch.float64)
        true_delta = (
            ev["true_target_delta"].reshape(-1, horizon)
            if isinstance(case.arms[0].model_input, GroupedForecastBatch)
            else ev["true_target_delta"]
        ).to(dtype=torch.float64, device=pf.device)
        pred_delta = pcf - pf
        denom = float(pred_delta.norm().item() * true_delta.norm().item())
        cosine = float((pred_delta * true_delta).sum().item() / denom) if denom > 0.0 else 0.0
        nz = true_delta.abs() > 1e-8
        sign_agree = (
            float((torch.sign(pred_delta[nz]) == torch.sign(true_delta[nz])).to(torch.float64).mean().item())
            if bool(nz.any().item())
            else 0.0
        )
        out.update(
            {
                "pred_effect_l2": _l2(pred_delta),
                "true_effect_l2": _l2(true_delta),
                "effect_mae": float((pred_delta - true_delta).abs().mean().item()),
                "effect_cosine": cosine,
                "sign_agreement": sign_agree,
                "input_delta_l2": ev["input_delta_l2"],
                "passed_sanity": ev["true_target_delta_l2"] > 0.0 and ev["input_delta_l2"] > 0.0,
            }
        )
        return out

    if case.name == "decoy_invariance":
        target_ch = ev["target_channels"]
        horizon = int(ev["horizon"])
        origin = int(ev["origin"])
        bs = int(ev["batch_size"])
        sl = int(ev["seq_len"])
        pf = _align_target_pred(
            preds["factual"], arm=case.arms[0], batch_size=bs, seq_len=sl,
            target_channels=target_ch, horizon=horizon, origin=origin,
        )
        arm_metrics: dict[str, dict[str, float]] = {}
        for arm in case.arms[1:]:
            pa = _align_target_pred(
                preds[arm.name], arm=arm, batch_size=bs, seq_len=sl,
                target_channels=target_ch, horizon=horizon, origin=origin,
            )
            diff = pa.to(dtype=torch.float64) - pf.to(dtype=torch.float64)
            arm_metrics[arm.name] = {
                "pred_delta_l2": _l2(diff),
                "pred_delta_max": _max_abs(diff),
                "true_target_delta_l2": ev["true_target_delta_l2"][arm.name],
                "input_delta_l2": ev["input_delta_l2"][arm.name],
            }
        out.update(
            {
                "arms": arm_metrics,
                "passed_sanity": all(
                    v == 0.0 for v in ev["true_target_delta_l2"].values()
                )
                and all(v > 0.0 for v in ev["input_delta_l2"].values()),
            }
        )
        return out

    if case.name == "spurious_role_discrimination":
        target_ch = ev["target_channels"]
        horizon = int(ev["horizon"])
        origin = int(ev["origin"])
        bs = int(ev["batch_size"])
        sl = int(ev["seq_len"])
        pf = _align_target_pred(
            preds["factual"], arm=case.arms[0], batch_size=bs, seq_len=sl,
            target_channels=target_ch, horizon=horizon, origin=origin,
        )
        arm_metrics = {}
        for arm in case.arms[1:]:
            pa = _align_target_pred(
                preds[arm.name], arm=arm, batch_size=bs, seq_len=sl,
                target_channels=target_ch, horizon=horizon, origin=origin,
            )
            diff = pa.to(dtype=torch.float64) - pf.to(dtype=torch.float64)
            arm_metrics[arm.name] = {
                "expectation": arm.expectation,
                "pred_delta_l2": _l2(diff),
                "pred_delta_max": _max_abs(diff),
                "true_target_delta_l2": ev["true_target_delta_l2"][arm.name],
                "input_delta_l2": ev["input_delta_l2"][arm.name],
            }
        out.update(
            {
                "arms": arm_metrics,
                "consequence_known_future_any": ev["consequence_known_future_any"],
                "passed_sanity": (
                    not ev["consequence_known_future_any"]
                    and ev["true_target_delta_l2"]["indirect_cause"] > 0.0
                    and ev["true_target_delta_l2"]["confounded_proxy"] == 0.0
                    and ev["true_target_delta_l2"]["consequence"] == 0.0
                ),
            }
        )
        return out

    if case.name == "matched_shuffle_null":
        target_ch = ev["target_channels"]
        horizon = int(ev["horizon"])
        origin = int(ev["origin"])
        bs = int(ev["batch_size"])
        sl = int(ev["seq_len"])
        scores: dict[str, dict[str, float]] = {}
        for arm in case.arms:
            pa = _align_target_pred(
                preds[arm.name], arm=arm, batch_size=bs, seq_len=sl,
                target_channels=target_ch, horizon=horizon, origin=origin,
            )
            mse, mae = _mse_mae(pa, ev["true_future_by_arm"][arm.name])
            scores[arm.name] = {"mse": mse, "mae": mae}
        out.update(
            {
                "arms": scores,
                "cov_shuffle_lift_mse": scores["shuffled_cov"]["mse"] - scores["factual_cov"]["mse"],
                "mv_nocov_shuffle_lift_mse": (
                    scores["shuffled_mv_nocov"]["mse"] - scores["factual_mv_nocov"]["mse"]
                ),
                "min_shuffled_fraction": ev["min_shuffled_fraction"],
                "mv_cross_channel_disagreement": ev["mv_cross_channel_disagreement"],
                "passed_sanity": ev["mv_cross_channel_disagreement"] >= 0.5,
            }
        )
        return out

    if case.name == "future_cutoff_robustness":
        target_ch = ev["target_channels"]
        horizon = int(ev["horizon"])
        origin = int(ev["origin"])
        bs = int(ev["batch_size"])
        sl = int(ev["seq_len"])
        true_future = ev["true_future"]
        if ev["include_grouped"]:
            true_future = true_future.reshape(-1, horizon)
        scores = {}
        for arm in case.arms:
            pa = _align_target_pred(
                preds[arm.name], arm=arm, batch_size=bs, seq_len=sl,
                target_channels=target_ch, horizon=horizon, origin=origin,
            )
            mse, mae = _mse_mae(pa, true_future)
            scores[arm.name] = {
                "rmse": math.sqrt(mse),
                "mae": mae,
                **ev["retained_horizon_stats"][arm.name],
            }
        base_rmse = scores["cutoff_0.0"]["rmse"]
        cut_full = ev["retained_horizon_stats"]["cutoff_1.0"]
        out.update(
            {
                "arms": scores,
                "rmse_degradation_vs_full": {
                    name: val["rmse"] - base_rmse for name, val in scores.items()
                },
                "passed_sanity": (
                    cut_full["fraction_truncated"] > 0.0
                    and cut_full["retained_horizon_mean"] < float(horizon)
                ),
            }
        )
        return out

    if case.name == "noisy_forecast_calibration":
        target_ch = ev["target_channels"]
        horizon = int(ev["horizon"])
        origin = int(ev["origin"])
        bs = int(ev["batch_size"])
        sl = int(ev["seq_len"])
        true_future = ev["true_future"]
        if ev["include_grouped"]:
            true_future = true_future.reshape(-1, horizon)
        scores = {}
        for arm in case.arms:
            pa = _align_target_pred(
                preds[arm.name], arm=arm, batch_size=bs, seq_len=sl,
                target_channels=target_ch, horizon=horizon, origin=origin,
            )
            mse, mae = _mse_mae(pa, true_future)
            bias = float(
                (pa.to(dtype=torch.float64) - true_future.to(dtype=torch.float64, device=pa.device))
                .mean()
                .item()
            )
            scores[arm.name] = {"rmse": math.sqrt(mse), "mae": mae, "mean_bias": bias}
        out.update(
            {
                "arms": scores,
                "covariate_error_l2": ev["covariate_error_l2"],
                "pre_origin_max_diff": ev["pre_origin_max_diff"],
                "passed_sanity": (
                    ev["pre_origin_max_diff"] == 0.0
                    and all(v > 0.0 for v in ev["covariate_error_l2"].values())
                ),
            }
        )
        return out

    if case.name == "permutation_equivariance":
        bs = int(ev["batch_size"])
        sl = int(ev["seq_len"])
        origin = int(ev["origin"])
        horizon = int(ev["horizon"])
        num_channels = int(ev["num_channels"])
        target_ch = ev["target_channels"]
        p_id = _canonicalize_perm_pred(
            preds["identity_perm"],
            arm=case.arms[0],
            perm=ev["identity_perm"],
            batch_size=bs,
            seq_len=sl,
            num_channels=num_channels,
            target_channels=target_ch,
            horizon=horizon,
            origin=origin,
        )
        p_der = _canonicalize_perm_pred(
            preds["derangement_perm"],
            arm=case.arms[1],
            perm=ev["derangement_perm"],
            batch_size=bs,
            seq_len=sl,
            num_channels=num_channels,
            target_channels=target_ch,
            horizon=horizon,
            origin=origin,
        )
        diff = p_der - p_id
        out.update(
            {
                "equivariance_l2": _l2(diff),
                "equivariance_max": _max_abs(diff),
                "passed_sanity": True,
            }
        )
        return out

    if case.name == "streaming_causality_check":
        t_probe = int(ev["t_probe"])
        bs = int(ev["batch_size"])
        sl = int(ev["seq_len"])
        p_base = preds["baseline"]
        p_pert = preds["future_history_perturbed"]
        if not isinstance(p_base, torch.Tensor) or not isinstance(p_pert, torch.Tensor):
            raise TypeError("predict_fn must return torch.Tensor.")
        _assert_finite_tensor(p_base, name="predict_fn[baseline]")
        _assert_finite_tensor(p_pert, name="predict_fn[future_history_perturbed]")

        input_ok = (
            ev["input_delta_before_probe_l2"] == 0.0
            and ev["input_delta_after_probe_l2"] > 0.0
        )
        supported = False
        diff: torch.Tensor | None = None
        if isinstance(case.arms[0].model_input, GroupedForecastBatch):
            batch = case.arms[0].model_input
            if (
                p_base.ndim == 2
                and tuple(p_base.shape) == tuple(p_pert.shape)
                and tuple(p_base.shape) == tuple(batch.x.shape)
            ):
                supported = True
                diff = p_pert[:, :t_probe].to(dtype=torch.float64) - p_base[:, :t_probe].to(
                    dtype=torch.float64
                )
        elif (
            p_base.ndim == 3
            and tuple(p_base.shape) == tuple(p_pert.shape)
            and p_base.shape[0] == bs
            and p_base.shape[2] == sl
        ):
            supported = True
            diff = p_pert[:, :, :t_probe].to(dtype=torch.float64) - p_base[:, :, :t_probe].to(
                dtype=torch.float64
            )

        if supported and diff is not None:
            p_delta = _l2(diff)
            out.update(
                {
                    "prefix_check_supported": True,
                    "prefix_delta_l2": p_delta,
                    "prefix_delta_max": _max_abs(diff),
                    "is_causal": p_delta == 0.0,
                    "input_delta_before_probe_l2": ev["input_delta_before_probe_l2"],
                    "input_delta_after_probe_l2": ev["input_delta_after_probe_l2"],
                    "passed_sanity": input_ok,
                }
            )
        else:
            out.update(
                {
                    "prefix_check_supported": False,
                    "prefix_delta_l2": None,
                    "prefix_delta_max": None,
                    "is_causal": None,
                    "input_delta_before_probe_l2": ev["input_delta_before_probe_l2"],
                    "input_delta_after_probe_l2": ev["input_delta_after_probe_l2"],
                    "passed_sanity": False,
                }
            )
        return out

    if case.name == "missingness_burst_robustness":
        target_ch = ev["target_channels"]
        horizon = int(ev["horizon"])
        origin = int(ev["origin"])
        bs = int(ev["batch_size"])
        sl = int(ev["seq_len"])
        true_future = ev["true_future"]
        if ev["include_grouped"]:
            true_future = true_future.reshape(-1, horizon)
        scores = {}
        for arm in case.arms:
            pa = _align_target_pred(
                preds[arm.name], arm=arm, batch_size=bs, seq_len=sl,
                target_channels=target_ch, horizon=horizon, origin=origin,
            )
            mse, mae = _mse_mae(pa, true_future)
            scores[arm.name] = {"rmse": math.sqrt(mse), "mae": mae}
        base_rmse = scores["clean"]["rmse"]
        out.update(
            {
                "arms": scores,
                "rmse_degradation_vs_clean": {
                    name: val["rmse"] - base_rmse for name, val in scores.items()
                },
                "history_input_delta_l2": ev["history_input_delta_l2"],
                "passed_sanity": all(v > 0.0 for v in ev["history_input_delta_l2"].values()),
            }
        )
        return out

    if case.name == "categorical_unseen_code":
        # Verify prediction shapes without claiming modified-input target RMSE.
        target_ch = ev["target_channels"]
        horizon = int(ev["horizon"])
        origin = int(ev["origin"])
        bs = int(ev["batch_size"])
        sl = int(ev["seq_len"])
        for arm in case.arms:
            _align_target_pred(
                preds[arm.name], arm=arm, batch_size=bs, seq_len=sl,
                target_channels=target_ch, horizon=horizon, origin=origin,
            )
        out.update(
            {
                "prior_value": ev["prior_value"],
                "unseen_fallback_max_err": ev["unseen_fallback_max_err"],
                "oob_fallback_max_err": ev["oob_fallback_max_err"],
                "oob_sanitized_ok": ev["oob_sanitized_ok"],
                "passed_sanity": (
                    bool(ev["oob_sanitized_ok"])
                    and ev["unseen_fallback_max_err"] < 1e-5
                    and ev["oob_fallback_max_err"] < 1e-5
                ),
            }
        )
        return out

    if case.name == LONG_RANGE_PROBE_NAME:
        target_ch = ev["target_channels"]
        horizon = int(ev["horizon"])
        bs = int(ev["batch_size"])
        sl = int(ev["seq_len"])
        fired = ev["genuine_fired_mask"]
        true_future = ev["true_future"]
        if ev["include_grouped"]:
            row_mask = fired[:, None].expand(fired.shape[0], len(target_ch)).reshape(-1)
            tf_eval = true_future.reshape(-1, horizon)[row_mask]
        else:
            tf_eval = true_future[fired]
        scores = {}
        for arm in case.arms:
            pa = _align_target_pred(
                preds[arm.name], arm=arm, batch_size=bs, seq_len=sl,
                target_channels=target_ch, horizon=horizon, origin=None,
                origin_vec=ev["origin_vec"],
            )
            pa_eval = (
                pa[row_mask.to(device=pa.device)]
                if ev["include_grouped"]
                else pa[fired.to(device=pa.device)]
            )
            mse, mae = _mse_mae(pa_eval, tf_eval)
            scores[arm.name] = {"mse": mse, "mae": mae}
        out.update(
            {
                "arms": scores,
                "error_degradation_mse": scores["erased_precedent"]["mse"] - scores["with_precedent"]["mse"],
                "num_post_event_rows": int(fired.sum().item()),
                "history_erased_delta_l2": ev["history_erased_delta_l2"],
                "passed_sanity": int(fired.sum().item()) > 0 and ev["history_erased_delta_l2"] > 0.0,
            }
        )
        return out

    if case.name == "carrier_phase_cfo_invariance":
        bs = int(ev["batch_size"])
        pf = _validate_spectral_pred(preds["factual"], name="predict_fn[factual]", batch_size=bs)
        pr = _validate_spectral_pred(
            preds["cfo_rotated"], name="predict_fn[cfo_rotated]", batch_size=bs, ref=pf
        )
        diff = pr.to(dtype=torch.float64) - pf.to(dtype=torch.float64)
        delta_l2 = _l2(diff)
        denom = _l2(pf)
        rel_delta: float | None = (
            (delta_l2 / denom) if denom > 0.0 else (0.0 if delta_l2 == 0.0 else None)
        )
        out.update(
            {
                "pred_delta_l2": delta_l2,
                "pred_delta_max": _max_abs(diff),
                "pred_rel_delta": rel_delta,
                "input_delta_l2": ev["input_delta_l2"],
                "max_power_diff": ev["max_power_diff"],
                "cfo_cycles_per_sample": ev["cfo_cycles_per_sample"],
                "phase0_rad": ev["phase0_rad"],
                "passed_sanity": ev["max_power_diff"] < 1e-4 and ev["input_delta_l2"] > 0.0,
            }
        )
        return out

    if case.name == "emitter_intervention_sensitivity":
        bs = int(ev["batch_size"])
        pf = _validate_spectral_pred(preds["factual"], name="predict_fn[factual]", batch_size=bs)
        pcf = _validate_spectral_pred(
            preds["intervened"], name="predict_fn[intervened]", batch_size=bs, ref=pf
        )
        diff = pcf.to(dtype=torch.float64) - pf.to(dtype=torch.float64)
        out.update(
            {
                "pred_effect_l2": _l2(diff),
                "pred_effect_max": _max_abs(diff),
                "true_target_delta_l2": ev["true_target_delta_l2"],
                "input_delta_l2": ev["input_delta_l2"],
                "pre_origin_max_diff": ev["pre_origin_max_diff"],
                "noise_max_diff": ev["noise_max_diff"],
                "noise_seed_equal": ev["noise_seed_equal"],
                "passed_sanity": (
                    ev["true_target_delta_l2"] > 0.0
                    and ev["pre_origin_max_diff"] == 0.0
                    and ev["noise_seed_equal"] is True
                    and ev["noise_max_diff"] <= 1e-6
                ),
            }
        )
        return out

    if case.name == "analytic_snr_degradation":
        bs = int(ev["batch_size"])
        clean_latent = ev["clean_latent"]
        arm_names = ("snr_20db", "snr_5db", "snr_neg5db")
        p_ref = _validate_spectral_pred(
            preds[arm_names[0]], name=f"predict_fn[{arm_names[0]}]", batch_size=bs
        )
        scores: dict[str, dict[str, Any]] = {}
        is_recon = tuple(p_ref.shape) == tuple(clean_latent.shape)
        mses: list[float] = []
        for arm_name in arm_names:
            pa = _validate_spectral_pred(
                preds[arm_name], name=f"predict_fn[{arm_name}]", batch_size=bs, ref=p_ref
            )
            drift = _l2(pa.to(dtype=torch.float64) - p_ref.to(dtype=torch.float64))
            entry: dict[str, Any] = {
                "nominal_snr_db": ev["nominal_snr_db"][arm_name],
                "realized_snr_db": ev["realized_snr_db"][arm_name],
                "pred_drift_vs_20db_l2": drift,
            }
            if is_recon:
                mse, mae = _mse_mae(pa, clean_latent)
                entry["mse_vs_clean"] = mse
                entry["mae_vs_clean"] = mae
                mses.append(mse)
            scores[arm_name] = entry
        rs = ev["realized_snr_db"]
        out.update(
            {
                "arms": scores,
                "prefix_independence_max_diff": ev["prefix_independence_max_diff"],
                "is_monotone_degrading": (
                    (mses[0] <= mses[1] <= mses[2]) if is_recon else None
                ),
                "passed_sanity": (
                    ev["prefix_independence_max_diff"] == 0.0
                    and rs["snr_20db"] > rs["snr_5db"] > rs["snr_neg5db"]
                ),
            }
        )
        return out

    raise ValueError(f"Unsupported probe case {case.name!r}.")


def eval_varx_oracle_probe(
    shard_dir: str | Path,
    *,
    row_ids: Sequence[int] | None = None,
    origin: int | None = None,
    horizon: int = 16,
    predict_fn: Callable[[ModelInput], torch.Tensor] | None = None,
    allowed_splits: tuple[str, ...] = ("val", "test"),
    forbid_benchmark: bool = True,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate verified ``VARXTruth`` conditional-mean oracle forecasts on an offline shard bank."""
    _require_int(horizon, name="horizon", minimum=1)
    eff_device = _resolve_device(device)
    with ShardBankReader(
        shard_dir,
        verify_files=True,
        allowed_splits=allowed_splits,
        allow_saw_text=False,
        forbid_benchmark=forbid_benchmark,
    ) as reader:
        oracle_meta = reader.read_oracle_meta()
        if oracle_meta is None:
            raise ValueError(f"Shard bank {shard_dir!r} does not contain companion oracle_meta.json.")
        n_total = reader.manifest.num_trajectories
        selected_rows = (
            list(range(min(8, n_total)))
            if row_ids is None
            else [_require_int(r, name="row_id", minimum=0) for r in row_ids]
        )
        if not selected_rows:
            raise ValueError("row_ids must be non-empty.")

        oracle_sq_errs: list[float] = []
        oracle_abs_errs: list[float] = []
        model_vs_oracle_sq_errs: list[float] = []
        model_sq_errs: list[float] = []
        seq_len = reader.manifest.total_len
        channels = reader.manifest.channels
        eff_origin = (seq_len - horizon) if origin is None else _require_int(origin, name="origin", minimum=1)
        if eff_origin + horizon > seq_len:
            raise ValueError(
                f"origin ({eff_origin}) + horizon ({horizon}) exceeds bank total_len ({seq_len})."
            )

        for rid in selected_rows:
            entry = select_varx_oracle_entry(oracle_meta, rid)
            shard_id, local_rid = reader.locate_row(rid)
            series = reader.read_batch(
                shard_ids=[shard_id],
                local_row_ids=[local_rid],
                crop_offsets=[0],
                crop_len=seq_len,
            )[0].to(device=eff_device)  # [C, T]
            oracle_pred = evaluate_varx_oracle_forecast(
                entry, series, origin=eff_origin, horizon=horizon
            )  # [H, N_tgt]
            target_ch = [
                int(item["channel"])
                for item in sorted(
                    (c for c in entry["recipe"]["channels"] if c["kind"] == "target"),
                    key=lambda item: int(item["series"]),
                )
            ]
            true_fut = series[target_ch, eff_origin : eff_origin + horizon].transpose(0, 1).to(dtype=torch.float64)  # [H, N_tgt]
            diff_o = oracle_pred - true_fut
            oracle_sq_errs.append(float(diff_o.square().mean().item()))
            oracle_abs_errs.append(float(diff_o.abs().mean().item()))

            if predict_fn is not None:
                ch_mask = torch.ones((1, channels), dtype=torch.bool, device=eff_device)
                tgt_mask = torch.zeros((1, channels), dtype=torch.bool, device=eff_device)
                tgt_mask[0, target_ch] = True
                kf_mask = torch.zeros((1, channels), dtype=torch.bool, device=eff_device)
                for item in entry["recipe"]["channels"]:
                    if item["kind"] in ("shared", "future"):
                        kf_mask[0, int(item["channel"])] = True
                cutoff = torch.where(
                    kf_mask,
                    torch.full((1, channels), seq_len, dtype=torch.int64, device=eff_device),
                    torch.full((1, channels), eff_origin, dtype=torch.int64, device=eff_device),
                )
                contract = ChannelContract(
                    channel_mask=ch_mask,
                    target_mask=tgt_mask,
                    known_future_mask=kf_mask,
                    is_binary=torch.zeros((1, channels), dtype=torch.bool, device=eff_device),
                    obs_mask=torch.ones((1, channels, seq_len), dtype=torch.bool, device=eff_device),
                    origin=torch.full((1,), eff_origin, dtype=torch.int64, device=eff_device),
                    future_cutoff=cutoff,
                    is_categorical=torch.zeros((1, channels), dtype=torch.bool, device=eff_device),
                )
                obs = Observation(x=series[None, :, :], y={}, meta={}, contract=contract)
                mi = ModelInput.from_observation(obs, mask_unavailable=True, unavailable_fill="zero")
                m_pred = predict_fn(mi)
                if not isinstance(m_pred, torch.Tensor):
                    raise TypeError(f"eval_varx_oracle_probe predict_fn must return torch.Tensor, got {type(m_pred).__name__}.")
                _assert_finite_tensor(m_pred, name="eval_varx_oracle_probe.predict_fn")
                if m_pred.ndim != 3 or m_pred.shape[0] != 1:
                    raise ValueError(
                        f"eval_varx_oracle_probe predict_fn must return [1, C_or_N_tgt, H_or_T], got {tuple(m_pred.shape)}."
                    )
                if m_pred.shape[2] == horizon:
                    m_slice = m_pred[0]
                elif m_pred.shape[2] == seq_len:
                    m_slice = m_pred[0, :, eff_origin : eff_origin + horizon]
                else:
                    raise ValueError(
                        f"eval_varx_oracle_probe prediction time dim {m_pred.shape[2]} must equal "
                        f"horizon={horizon} or total_len={seq_len}."
                    )
                if m_slice.shape[0] == channels:
                    m_tgt = m_slice[target_ch].transpose(0, 1).to(dtype=torch.float64)
                elif m_slice.shape[0] == len(target_ch):
                    m_tgt = m_slice.transpose(0, 1).to(dtype=torch.float64)
                else:
                    raise ValueError(
                        f"Model prediction channels {m_slice.shape[0]} incompatible with targets {len(target_ch)} / total {channels}."
                    )
                model_vs_oracle_sq_errs.append(float((m_tgt - oracle_pred).square().mean().item()))
                model_sq_errs.append(float((m_tgt - true_fut).square().mean().item()))

        oracle_rmse = math.sqrt(sum(oracle_sq_errs) / len(oracle_sq_errs))
        oracle_mae = sum(oracle_abs_errs) / len(oracle_abs_errs)
        result: dict[str, Any] = {
            "probe": "varx_oracle",
            "synthetic_in_distribution_only": True,
            "split": reader.manifest.split,
            "num_rows": len(selected_rows),
            "origin": eff_origin,
            "horizon": horizon,
            "oracle_rmse": oracle_rmse,
            "oracle_mae": oracle_mae,
        }
        if predict_fn is not None:
            model_rmse = math.sqrt(sum(model_sq_errs) / len(model_sq_errs))
            model_vs_oracle_rmse = math.sqrt(
                sum(model_vs_oracle_sq_errs) / len(model_vs_oracle_sq_errs)
            )
            result.update(
                {
                    "model_rmse": model_rmse,
                    "model_vs_oracle_rmse": model_vs_oracle_rmse,
                    "model_minus_oracle_rmse": model_rmse - oracle_rmse,
                }
            )
        return result


__all__ = [
    "ALL_PROBE_NAMES",
    "CORE_PROBE_NAMES",
    "EXTENDED_PROBE_NAMES",
    "LONG_RANGE_PROBE_NAME",
    "ProbeArm",
    "ProbeCase",
    "ProbeExpectation",
    "SPECTRAL_PROBE_NAMES",
    "build_probe_suite",
    "eval_varx_oracle_probe",
    "evaluate_probe",
]
