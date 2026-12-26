"""Tests for Phase P2: unified preset ladder (`aiono/presets.py`) and diagnostic probe suite."""

from __future__ import annotations

from dataclasses import replace
import inspect
import json
from pathlib import Path
from typing import Any

import pytest
import torch

import aiono
from aiono import (
    ALL_PROBE_NAMES,
    CORE_PROBE_NAMES,
    LONG_RANGE_PROBE_NAME,
    ModelInput,
    MultiStreamBatchSchedule,
    PresetConfig,
    ProbeArm,
    ProbeCase,
    SynthPipeline,
    build_preset,
    build_probe_suite,
    eval_varx_oracle_probe,
    evaluate_probe,
    get_preset,
    get_preset_config,
    list_presets,
    register_preset,
    to_grouped_forecast_batch,
)
from aiono.core.grouped_adapter import GroupedForecastBatch
from aiono.datasets.hybrid import HybridBatchPlanner, PrefetchedShardTensor
from aiono.offline.manifest import ShardBankReader, write_shard_bank
from aiono.processes.constant import ConstantLatentNode
from aiono.processes.graph import ProcessGraph
from aiono.views.artifacts import FutureCutoffView
from aiono.views.dense import DenseLatentView


def _available_devices() -> list[torch.device]:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


def test_preset_ladder_exports_and_categories() -> None:
    assert set(list_presets("narrow")) == {
        "univariate_basic_v1",
        "univariate_rich",
        "multivariate_independent",
        "multivariate_coupled",
        "endogenous_past_only",
        "covariates_causal",
        "calendar_tabular_grouped",
        "long_range_precedent",
    }
    assert set(list_presets("foundational")) == {
        "foundational_ssl_streaming",
        "foundational_forecast_grouped",
        "foundational_hybrid_full",
        "foundational_signal_scm_streaming",
        "foundational_signal_scm_forecast",
        "foundational_pfn_in_context",
    }
    assert list_presets("domain") == ("domain_ecg_ptbxl",)
    assert set(list_presets("eval")) == {
        "eval_clean_ood_splits",
        "eval_rf_protocols",
        "eval_acoustic_formants",
        "eval_spectrogram_patterns",
    }
    assert set(list_presets()) == {
        *list_presets("narrow"),
        *list_presets("foundational"),
        *list_presets("domain"),
        *list_presets("eval"),
    }
    assert hasattr(aiono, "get_preset")
    assert hasattr(aiono, "build_preset")
    assert hasattr(aiono, "build_probe_suite")
    valid_adapter_params = set(inspect.signature(to_grouped_forecast_batch).parameters)
    for name in list_presets():
        cfg = get_preset_config(name)
        assert set(cfg.adapter_kwargs.keys()) <= valid_adapter_params
    with pytest.raises(ValueError, match="Unknown preset category"):
        list_presets("bogus")  # type: ignore[arg-type]


def test_preset_config_json_immutability_roundtrip_and_fingerprint() -> None:
    for name in list_presets():
        cfg = get_preset_config(name)
        payload = cfg.to_dict()
        encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
        decoded = json.loads(encoded)
        rebuilt = PresetConfig.from_dict(decoded)
        assert rebuilt == cfg
        assert rebuilt.fingerprint() == cfg.fingerprint()
        assert len(rebuilt.fingerprint()) == 64

    # Deep immutability blocks nested mutations.
    eval_cfg = get_preset_config("eval_clean_ood_splits")
    with pytest.raises(TypeError):
        eval_cfg.kwargs["allowed_splits"] = ["train"]  # type: ignore[index]
    with pytest.raises(TypeError):
        eval_cfg.kwargs["offline_banks"][0]["allowed_splits"] = ["train"]

    # Numeric normalization keeps 0 and 0.0 hashes equal; -0.0 and 0.0 equal.
    cfg_zero_int = get_preset_config("covariates_causal", p_future_cut=0)
    cfg_zero_float = get_preset_config("covariates_causal", p_future_cut=0.0)
    cfg_neg_zero = get_preset_config("covariates_causal", p_future_cut=-0.0)
    assert cfg_zero_int.fingerprint() == cfg_zero_float.fingerprint() == cfg_neg_zero.fingerprint()

    # build_preset validates deserialized configs (rejecting tampered split/version).
    tampered = eval_cfg.to_dict()
    tampered["kwargs"]["allowed_splits"] = ["train"]
    with pytest.raises(ValueError, match="disallowed splits"):
        build_preset(PresetConfig.from_dict(tampered))

    cfg_a = get_preset_config("univariate_rich", seq_len=128)
    cfg_b = get_preset_config("univariate_rich", seq_len=256)
    assert cfg_a.fingerprint() != cfg_b.fingerprint()

    with pytest.raises(KeyError, match="Unknown preset"):
        get_preset_config("does_not_exist")
    with pytest.raises(ValueError, match="Unknown override"):
        get_preset_config("univariate_rich", unknown_param=123)
    with pytest.raises(TypeError, match="JSON-safe"):
        PresetConfig(
            name="bad",
            category="narrow",
            version="1.0",
            contract_mode="raw_eval",
            kwargs={"bad": torch.zeros(1)},
        )


def test_preset_contract_guards_fail_fast() -> None:
    with pytest.raises(ValueError, match="forbids normalize=True"):
        get_preset("univariate_rich", normalize=True)
    with pytest.raises(ValueError, match="forbids known_future_prob > 0"):
        get_preset("endogenous_past_only", known_future_prob=0.2)
    with pytest.raises(ValueError, match="forbids target_encode_mode='history_only'"):
        get_preset("foundational_ssl_streaming", target_encode_mode="history_only")
    with pytest.raises(ValueError, match="forbids floor_mode"):
        get_preset("foundational_ssl_streaming", floor_mode="origin_prefix")
    with pytest.raises(ValueError, match="forbids normalize=True"):
        get_preset("foundational_ssl_streaming", normalize=True)
    with pytest.raises(ValueError, match="forbids with_covariates=True"):
        get_preset("foundational_hybrid_full", mode="streaming_ssl", with_covariates=True)
    with pytest.raises(ValueError, match="forbids p_future_cut > 0"):
        get_preset("foundational_hybrid_full", mode="streaming_ssl", p_future_cut=0.5)

    # forecast_grouped rejects NormalizeView and role dependency mismatches.
    with pytest.raises(ValueError, match="forbids normalize=True"):
        get_preset("covariates_causal", normalize=True)
    with pytest.raises(ValueError, match="confounded_proxy"):
        get_preset_config("covariates_causal", roles=["genuine_driver"])
    with pytest.raises(ValueError, match="confounded_proxy"):
        get_preset_config("foundational_forecast_grouped", roles=["genuine_driver"])
    with pytest.raises(ValueError, match="forbids normalize=True"):
        get_preset("calendar_tabular_grouped", normalize=True)
    with pytest.raises(ValueError, match="forbids normalize=True"):
        get_preset("foundational_forecast_grouped", normalize=True)
    with pytest.raises(ValueError, match="forbids normalize=True"):
        get_preset("foundational_hybrid_full", mode="forecast", normalize=True)

    # target_encode_mode=None keeps adapter_kwargs consistent (reject_raw_categorical=False).
    cal_raw = get_preset_config("calendar_tabular_grouped", target_encode_mode=None)
    assert cal_raw.adapter_kwargs["reject_raw_categorical"] is False

    # Calendar int64-ns bounds validated at config/build time.
    with pytest.raises(ValueError, match="int64 nanosecond bounds"):
        get_preset_config("calendar_tabular_grouped", freq="QE", seq_len=2048, history_len=128)
    with pytest.raises(ValueError, match="int64 nanosecond bounds"):
        get_preset_config(
            "foundational_forecast_grouped",
            calendar_freq="QE",
            seq_len=2048,
            history_len=128,
        )

    # eval_clean_ood_splits rejects train split, omitted normalize_prefix_h, and split widening.
    with pytest.raises(ValueError, match="disallowed splits"):
        get_preset("eval_clean_ood_splits", allowed_splits=["train"])
    with pytest.raises(ValueError, match="forbid_benchmark=True"):
        get_preset("eval_clean_ood_splits", forbid_benchmark=False)
    with pytest.raises(ValueError, match="normalize_prefix_h=False"):
        get_preset(
            "eval_clean_ood_splits",
            offline_banks=[{"node_path": "ode", "weight": 1.0}],
        )
    with pytest.raises(ValueError, match="exceeds top-level allowed_splits"):
        get_preset(
            "eval_clean_ood_splits",
            allowed_splits=["val"],
            offline_banks=[
                {"node_path": "varx", "weight": 1.0, "normalize_prefix_h": False, "allowed_splits": ["test"]}
            ],
        )

    # Long-range rejects inert origin_frac_range when horizon is set and does not clamp explicit distances.
    with pytest.raises(ValueError, match="only when horizon=None"):
        get_preset_config("long_range_precedent", origin_frac_range=[0.7, 0.9])
    lr_built = get_preset(
        "long_range_precedent", seq_len=65536, horizon=4096, distance_range=[62000, 63000]
    )
    lr_nodes = [m for m in lr_built.pipeline.modules() if hasattr(m, "distance_range")]
    assert lr_nodes[0].distance_range == (62000, 63000)

    # Early config validation for v1, ECG, and hybrid weights.
    with pytest.raises(ValueError, match="500 Hz"):
        get_preset_config("univariate_basic_v1", sampling_frequency_hz=250)
    with pytest.raises(ValueError, match="<= 14"):
        get_preset_config("univariate_basic_v1", num_enabled=15)
    with pytest.raises(ValueError, match=">= 0"):
        get_preset_config("domain_ecg_ptbxl", noise_std=-0.1)


def test_v1_preset_matches_canonical_14_component_golden() -> None:
    from tests.test_v1_golden_regression import _build_basic_components_case

    golden = _build_basic_components_case()
    built = get_preset("univariate_basic_v1", seq_len=5000)
    rng = torch.Generator(device=torch.device("cpu")).manual_seed(1234)
    obs = built.pipeline(batch_size=16, device=torch.device("cpu"), rng=rng)["mix"]
    assert list(obs.meta["process"]["component_keys"]) == sorted(
        golden["enabled"].keys(), key=lambda k: obs.meta["process"]["component_keys"].index(k)
    )
    assert len(obs.meta["process"]["component_keys"]) == 14
    assert obs.meta["pipeline_seed"] == golden["pipeline_seed"]
    assert obs.meta["process"]["trace_seeds"] == golden["trace_seeds"]
    assert [entry["view"] for entry in obs.meta["views"]] == golden["views"]


def test_multistream_schedule_and_register_preset_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    sched = MultiStreamBatchSchedule(
        stages=[
            {"seq_len": 128, "history_len": 64},
            {"seq_len": 256, "history_len": 128},
        ],
        weights=[0.3, 0.7],
        seed=42,
        epoch=1,
    )
    picks_a = [sched.select_index(i) for i in range(64)]
    picks_b = [sched.select_index(i) for i in range(64)]
    assert picks_a == picks_b
    assert set(picks_a) == {0, 1}
    stage = sched.select(5)
    stage["seq_len"] = -999
    assert sched.select(5)["seq_len"] in (128, 256)
    with pytest.raises(ValueError, match="<= 18446744073709551615"):
        sched.select_index(1 << 64)

    from aiono import presets as presets_mod

    monkeypatch.setattr(presets_mod, "_PRESET_SPECS", dict(presets_mod._PRESET_SPECS))
    register_preset(
        "eval_custom_track_b_smoke",
        category="eval",
        contract_mode="raw_eval",
        default_kwargs={"seq_len": 32},
        builder=lambda cfg: SynthPipeline(
            process=ProcessGraph(
                name="TrackBSmoke",
                outputs={"latent"},
                graph=ConstantLatentNode(
                    seq_len=int(cfg.kwargs["seq_len"]),
                    channels=1,
                    value=0.0,
                    out_key="latent",
                ),
            ),
            views={"clean": DenseLatentView()},
        ),
    )
    assert "eval_custom_track_b_smoke" in list_presets("eval")
    built = get_preset("eval_custom_track_b_smoke", seq_len=48)
    obs = built.pipeline(batch_size=2, device=torch.device("cpu"), batch_seed=0)["clean"]
    assert obs.x.shape == (2, 1, 48)
    with pytest.raises(ValueError, match="already registered"):
        register_preset(
            "eval_custom_track_b_smoke",
            category="eval",
            contract_mode="raw_eval",
            default_kwargs={},
            builder=lambda cfg: built.pipeline,
        )

    # Custom streaming_ssl preset is firewall-checked for forbidden views.
    register_preset(
        "custom_bad_streaming_view",
        category="narrow",
        contract_mode="streaming_ssl",
        default_kwargs={"seq_len": 32},
        builder=lambda cfg: SynthPipeline(
            process=ProcessGraph(
                name="BadStream",
                outputs={"latent"},
                graph=ConstantLatentNode(
                    seq_len=int(cfg.kwargs["seq_len"]), channels=1, value=0.0, out_key="latent"
                ),
            ),
            views={"clean": FutureCutoffView(p_future_cut=0.5)},
        ),
    )
    with pytest.raises(ValueError, match="FutureCutoffView"):
        get_preset("custom_bad_streaming_view")


@pytest.mark.parametrize("device", _available_devices())
def test_all_online_presets_smoke_and_contracts(device: torch.device) -> None:
    streaming_presets = [
        ("univariate_rich", {"seq_len": 64, "history_len": 32, "artifact_profile": "full", "mixup": True}),
        ("multivariate_independent", {"seq_len": 64, "history_len": 32, "channels": 3}),
        ("multivariate_coupled", {"seq_len": 64, "history_len": 32, "channels": 3}),
        ("endogenous_past_only", {"seq_len": 64, "history_len": 32, "channels": 3}),
        (
            "foundational_ssl_streaming",
            {"seq_len": 64, "history_len": 32, "num_targets": 2, "artifact_profile": "full"},
        ),
    ]
    for name, overrides in streaming_presets:
        built = get_preset(name, **overrides)
        out = built.pipeline.to(device)(batch_size=4, device=device, batch_seed=7)
        obs = out["clean"]
        assert torch.isfinite(obs.x[obs.contract.obs_mask]).all() if obs.contract is not None else True
        mi = ModelInput.from_observation(
            obs, mask_unavailable=True, unavailable_fill="zero", require_streaming=True
        )
        assert not mi.has_origin_fitted_transform
        assert mi.contract is not None
        assert not bool((mi.contract.channel_mask & mi.contract.known_future_mask).any().item())
        if name == "foundational_ssl_streaming":
            gb = to_grouped_forecast_batch(
                ModelInput.from_observation(
                    obs, mask_unavailable=True, unavailable_fill="nan", require_streaming=True
                ),
                context_len=16,
                horizon=8,
                **built.adapter_kwargs,
            )
            assert gb.x.ndim == 2

    built_v1 = get_preset("univariate_basic_v1", seq_len=512)
    obs_v1 = built_v1.pipeline.to(device)(batch_size=2, device=device, batch_seed=11)["mix"]
    assert obs_v1.x.shape == (2, 1, 512)
    assert torch.isfinite(obs_v1.x).all()

    forecast_presets = [
        ("covariates_causal", {"seq_len": 64, "history_len": 32, "num_targets": 2, "p_future_cut": 0.5}),
        (
            "calendar_tabular_grouped",
            {"seq_len": 64, "history_len": 32, "num_targets": 2, "p_future_cut": 0.5},
        ),
        (
            "foundational_forecast_grouped",
            {"seq_len": 64, "history_len": 32, "num_targets": 2, "artifact_profile": "full"},
        ),
        (
            "long_range_precedent",
            {"seq_len": 2048, "horizon": 256, "chunk_size": 512, "num_targets": 2},
        ),
    ]
    for name, overrides in forecast_presets:
        built = get_preset(name, **overrides)
        out = built.pipeline.to(device)(batch_size=2, device=device, batch_seed=13)
        obs = out["clean"]
        assert obs.contract is not None
        mi = ModelInput.from_observation(obs, mask_unavailable=True, unavailable_fill="nan")
        assert mi.available_mask is not None
        if name == "long_range_precedent":
            assert built.recommended_pool_kwargs["pool_steps"] == 1

    built_ecg = get_preset("domain_ecg_ptbxl", seq_len=512)
    out_ecg = built_ecg.pipeline.to(device)(batch_size=2, device=device, batch_seed=17)
    assert out_ecg["clean"].x.shape == (2, 12, 512)
    assert "noisy" in out_ecg

    # mode="streaming_ssl" works directly without manual overrides.
    hybrid_fc = get_preset("foundational_hybrid_full", mode="forecast", seq_len=64, history_len=32, channels=3)
    assert hybrid_fc.config.contract_mode == "forecast_grouped"
    assert len(hybrid_fc.pipeline.process.base_meta["recommended_schedule"]) >= 1
    hybrid_ssl = get_preset("foundational_hybrid_full", mode="streaming_ssl", seq_len=64, history_len=32, channels=3)
    assert hybrid_ssl.config.contract_mode == "streaming_ssl"


def test_eval_clean_ood_splits_preserves_oracle_on_real_bank(tmp_path: Path) -> None:
    total_len = 128
    data = torch.randn((4, 2, total_len), dtype=torch.float32)
    bank_dir = tmp_path / "test_ode"
    write_shard_bank(
        bank_dir,
        data=data,
        generator_name="unit_test",
        generator_version="1.0",
        master_seed=0,
        split="test",
        min_history_len=64,
        saw_text=False,
        has_oracle=True,
        oracle_payload={"oracle_type": "opaque_test"},
    )
    built = get_preset(
        "eval_clean_ood_splits",
        seq_len=64,
        history_len=64,
        channels=2,
        offline_banks=[{"node_path": "ode", "weight": 1.0, "normalize_prefix_h": False}],
        allowed_splits=["test"],
    )
    with ShardBankReader(bank_dir, verify_files=True, allowed_splits=("test",)) as reader:
        planner = HybridBatchPlanner(
            manifest=reader.manifest,
            node_path="ode",
            batch_size=2,
            total_len=128,
            master_seed=0,
        )
        plan = planner.plan_batch(epoch=0, global_batch_id=0)
        shard_data = reader.read_batch(
            shard_ids=plan.shard_ids,
            local_row_ids=plan.local_row_ids,
            crop_offsets=plan.crop_offsets,
            crop_len=128,
        )
        prefetched = PrefetchedShardTensor(
            data=shard_data,
            manifest_sha256=reader.manifest.manifest_sha256,
            plan_digest=plan.plan_digest,
            node_path="ode",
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
        )
    obs = built.pipeline(
        batch_size=2, device=torch.device("cpu"), batch_seed=0, preloaded_shards={"ode": prefetched}
    )["clean"]
    assert obs.meta["process"].get("oracle_valid") is True


def _zero_predict(model_input: ModelInput | GroupedForecastBatch, horizon: int) -> torch.Tensor:
    if isinstance(model_input, GroupedForecastBatch):
        n_tgt = int(model_input.target_mask.sum().item())
        return torch.zeros((n_tgt, horizon), dtype=torch.float32, device=model_input.x.device)
    x = model_input.x
    return torch.zeros((x.shape[0], x.shape[1], horizon), dtype=torch.float32, device=x.device)


def _echo_future_cov_predictor(model_input: ModelInput | GroupedForecastBatch, horizon: int) -> torch.Tensor:
    assert isinstance(model_input, ModelInput)
    x = model_input.x
    fut = x[:, :, -horizon:].clone()
    if x.shape[1] > 1:
        fut[:, 0, :] = x[:, 1:, -horizon:].sum(dim=1)
    return fut


@pytest.mark.parametrize("device", _available_devices())
def test_probe_suite_all_11_probes_and_sanitization(device: torch.device) -> None:
    # Verify lazy subsetting builds strictly requested probes.
    only_one = build_probe_suite(probes=("decoy_invariance",), batch_size=2, seq_len=64, seed=1, device=device)
    assert list(only_one.keys()) == ["decoy_invariance"]
    # Verify deterministic non-identity perturbations work at batch_size=2 across seeds.
    for s in range(10):
        tiny = build_probe_suite(
            probes=("decoy_invariance", "spurious_role_discrimination"),
            batch_size=2,
            seq_len=64,
            seed=s,
            device=device,
        )
        assert len(tiny) == 2

    suite = build_probe_suite(
        batch_size=4,
        seq_len=64,
        seed=5,
        device=device,
        include_long_range=True,
        long_range_seq_len=2048,
        long_range_horizon=256,
    )
    assert set(suite.keys()) == set(ALL_PROBE_NAMES)
    assert set(CORE_PROBE_NAMES) < set(ALL_PROBE_NAMES)

    for name, case in suite.items():
        assert isinstance(case, ProbeCase)
        assert case.metadata["synthetic_in_distribution_only"] is True
        horizon = int(case.metadata["horizon"])
        for arm in case.arms:
            assert isinstance(arm, ProbeArm)
            assert isinstance(arm.model_input, ModelInput)
            assert arm.metadata["synthetic_in_distribution_only"] is True

        if name == "streaming_causality_check":
            res_ok = evaluate_probe(case, lambda mi: mi.x)
            assert res_ok["prefix_check_supported"] is True
            assert res_ok["prefix_delta_l2"] == 0.0
            assert res_ok["is_causal"] is True
            assert res_ok["passed_sanity"] is True

            # Horizon-only output [B, C, H] must NOT be treated as prefix-aligned.
            res_hor = evaluate_probe(case, lambda mi, h=horizon: mi.x[:, :, -h:])
            assert res_hor["prefix_check_supported"] is False
            assert res_hor["is_causal"] is None
            assert res_hor["passed_sanity"] is False

            # Deliberately noncausal full-sequence predictor must yield is_causal=False.
            res_nc = evaluate_probe(
                case, lambda mi: mi.x.mean(dim=-1, keepdim=True).expand_as(mi.x)
            )
            assert res_nc["prefix_check_supported"] is True
            assert res_nc["prefix_delta_l2"] > 0.0
            assert res_nc["is_causal"] is False
        elif name == "permutation_equivariance":
            res = evaluate_probe(case, lambda mi, h=horizon: mi.x[:, :, -h:])
            assert res["equivariance_l2"] == 0.0
            assert res["passed_sanity"] is True
        elif name == "genuine_driver_sensitivity":
            res = evaluate_probe(case, lambda mi, h=horizon: _echo_future_cov_predictor(mi, h))
            assert res["pred_effect_l2"] > 0.0
            assert res["true_effect_l2"] > 0.0
            assert res["passed_sanity"] is True
        elif name == LONG_RANGE_PROBE_NAME:
            res = evaluate_probe(case, lambda mi, h=horizon: _zero_predict(mi, h))
            assert res["num_post_event_rows"] > 0
            assert res["history_erased_delta_l2"] > 0.0
            assert res["passed_sanity"] is True
            # Full-sequence [B, C, L] predictions are also supported.
            res_full = evaluate_probe(case, lambda mi: torch.zeros_like(mi.x))
            assert res_full["passed_sanity"] is True
        else:
            res = evaluate_probe(case, lambda mi, h=horizon: _zero_predict(mi, h))
            assert res["synthetic_in_distribution_only"] is True
            assert res["passed_sanity"] is True
            if name == "decoy_invariance":
                assert res["arms"]["decoy_permute"]["true_target_delta_l2"] == 0.0
                assert res["arms"]["decoy_replace"]["true_target_delta_l2"] == 0.0
                assert res["arms"]["decoy_permute"]["input_delta_l2"] > 0.0
                assert res["arms"]["decoy_replace"]["input_delta_l2"] > 0.0
            elif name == "spurious_role_discrimination":
                assert res["consequence_known_future_any"] is False
                assert res["arms"]["indirect_cause"]["true_target_delta_l2"] > 0.0
                assert res["arms"]["confounded_proxy"]["true_target_delta_l2"] == 0.0
                assert res["arms"]["consequence"]["true_target_delta_l2"] == 0.0
            elif name == "matched_shuffle_null":
                assert res["mv_cross_channel_disagreement"] >= 0.5
            elif name == "future_cutoff_robustness":
                assert res["arms"]["cutoff_0.0"]["retained_horizon_mean"] == float(horizon)
                assert res["arms"]["cutoff_1.0"]["retained_horizon_mean"] < float(horizon)
            elif name == "categorical_unseen_code":
                assert res["oob_sanitized_ok"] is True
                assert res["unseen_fallback_max_err"] < 1e-5
                assert res["oob_fallback_max_err"] < 1e-5
                assert all(v == "report_only" for v in res["arm_expectations"].values())


def test_probe_suite_security_and_shape_guards() -> None:
    case = build_probe_suite(probes=("genuine_driver_sensitivity",), batch_size=4, seq_len=64, seed=0)[
        "genuine_driver_sensitivity"
    ]
    horizon = int(case.metadata["horizon"])
    # Reject raw Observation or unsanitized ModelInput exposing values outside available_mask.
    built = get_preset(
        "covariates_causal",
        seq_len=64,
        history_len=32,
        num_targets=1,
        roles=["genuine_driver", "independent_decoy"],
        target_forecast_proxy_prob=0.0,
        permute_channels=False,
    )
    obs = built.pipeline(batch_size=4, device=torch.device("cpu"), batch_seed=0)["clean"]
    with pytest.raises(TypeError, match="ModelInput or GroupedForecastBatch"):
        evaluate_probe(
            replace(case, arms=(replace(case.arms[0], model_input=obs), case.arms[1])),  # type: ignore[arg-type]
            lambda mi: torch.zeros((4, 1, horizon)),
        )
    unmasked = ModelInput.from_observation(obs, mask_unavailable=False)
    with pytest.raises(ValueError, match="unsanitized values"):
        evaluate_probe(
            replace(case, arms=(replace(case.arms[0], model_input=unmasked), case.arms[1])),
            lambda mi: torch.zeros((4, 1, horizon)),
        )
    # Reject wrong batch size (no silent broadcast) and non-finite predictions.
    with pytest.raises(ValueError, match="batch dim"):
        evaluate_probe(case, lambda mi: torch.zeros((1, 1, horizon)))
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_probe(case, lambda mi: torch.full((4, 1, horizon), float("nan")))

    # Short long-range smoke works cleanly at L=128.
    lr_tiny = build_probe_suite(
        probes=(LONG_RANGE_PROBE_NAME,),
        batch_size=2,
        seq_len=64,
        include_long_range=True,
        long_range_seq_len=128,
        long_range_horizon=16,
    )[LONG_RANGE_PROBE_NAME]
    assert lr_tiny.metadata["num_post_event_rows"] > 0

    # matched_shuffle_null rejects batch_size < 4.
    with pytest.raises(ValueError, match="batch_size >= 4"):
        build_probe_suite(probes=("matched_shuffle_null",), batch_size=2, seq_len=64)


def test_probe_suite_grouped_mode_all_probes() -> None:
    suite = build_probe_suite(
        batch_size=4,
        seq_len=64,
        seed=9,
        device="cpu",
        include_grouped=True,
        include_long_range=True,
        long_range_seq_len=2048,
        long_range_horizon=256,
    )
    for name, case in suite.items():
        horizon = int(case.metadata["horizon"])
        for arm in case.arms:
            assert isinstance(arm.model_input, GroupedForecastBatch)
        if name == "streaming_causality_check":
            res = evaluate_probe(case, lambda gb: torch.nan_to_num(gb.x, nan=0.0))
            assert res["prefix_check_supported"] is True
            assert res["prefix_delta_l2"] == 0.0
            assert res["is_causal"] is True
            assert res["passed_sanity"] is True
        else:
            res = evaluate_probe(case, lambda gb, h=horizon: _zero_predict(gb, h))
            assert res["synthetic_in_distribution_only"] is True
            assert res["passed_sanity"] is True
            if name == "permutation_equivariance":
                assert res["equivariance_l2"] == 0.0


def test_eval_varx_oracle_probe(tmp_path: Path) -> None:
    total_len = 32
    y = torch.zeros((total_len,), dtype=torch.float32)
    y[0] = 1.0
    for t in range(1, total_len):
        y[t] = 0.5 * y[t - 1]
    data = torch.stack([y[None, :], y[None, :] * 2.0], dim=0)  # [2, 1, 32]
    recipe = {
        "mechanism": "varx",
        "version": 6,
        "process": {
            "lag_matrices": [[[0.5]]],
            "intercept": [0.0],
            "shared_effects": [],
            "future_effects": [],
            "past_effects": [],
            "exog_persistence": 0.0,
        },
        "channels": [{"channel": 0, "kind": "target", "series": 0}],
    }
    oracle_meta: dict[str, Any] = {
        "oracle_type": "VARXTruth",
        "oracle_capability": "verified_varx_v1",
        "oracle_verified": True,
        "payload": {
            "entries": [
                {"row_id": 0, "oracle_verified": True, "recipe": recipe},
                {"row_id": 1, "oracle_verified": True, "recipe": recipe},
            ]
        },
    }
    bank_dir = tmp_path / "varx_val"
    write_shard_bank(
        bank_dir,
        data=data,
        generator_name="unit_test",
        generator_version="1.0",
        master_seed=0,
        split="val",
        saw_text=False,
        has_oracle=True,
        oracle_payload=oracle_meta,
    )
    res = eval_varx_oracle_probe(
        bank_dir,
        origin=16,
        horizon=8,
        predict_fn=lambda mi: torch.zeros((1, 1, 8), dtype=torch.float32),
        allowed_splits=("val",),
    )
    assert res["synthetic_in_distribution_only"] is True
    assert res["split"] == "val"
    assert res["oracle_rmse"] < 1e-6
    assert res["model_rmse"] > 0.0
    assert res["model_minus_oracle_rmse"] > 0.0
    with pytest.raises(ValueError, match="time dim"):
        eval_varx_oracle_probe(
            bank_dir,
            origin=16,
            horizon=8,
            predict_fn=lambda mi: torch.zeros((1, 1, 1), dtype=torch.float32),
            allowed_splits=("val",),
        )
    with pytest.raises(TypeError, match="row_id"):
        eval_varx_oracle_probe(bank_dir, row_ids=[True], origin=16, horizon=8, allowed_splits=("val",))


def test_s2_eval_presets_build_sample_and_strict_validation() -> None:
    # All three S2 eval presets build, sample cleanly, and reject invalid overrides strictly.
    rf = get_preset("eval_rf_protocols", seq_len=128)
    rf_out = rf.pipeline(batch_size=2, device=torch.device("cpu"), batch_seed=1)
    assert rf_out["iq"].x.shape == (2, 2, 128)

    ac = get_preset("eval_acoustic_formants", seq_len=128, history_len=None)
    ac_out = ac.pipeline(batch_size=2, device=torch.device("cpu"), batch_seed=2)
    assert ac_out["noisy"].x.shape == (2, 1, 128)

    sp = get_preset("eval_spectrogram_patterns", seq_len=128)
    sp_out = sp.pipeline(batch_size=2, device=torch.device("cpu"), batch_seed=3)
    assert sp_out["noisy"].x.shape == (2, 1, 128)

    with pytest.raises(TypeError):
        get_preset("eval_rf_protocols", normalize="false")
    with pytest.raises(TypeError):
        get_preset("eval_rf_protocols", seq_len=256.9)
    with pytest.raises(TypeError):
        get_preset("eval_acoustic_formants", emit_labels="false")
    with pytest.raises(TypeError):
        get_preset("eval_acoustic_formants", with_reverb="false")
    with pytest.raises(ValueError):
        get_preset("eval_acoustic_formants", snr_db_range=[0.0, 10.0, 20.0])
    with pytest.raises(TypeError):
        get_preset("eval_spectrogram_patterns", n_fft=64.5)
    with pytest.raises(ValueError):
        get_preset_config("eval_spectrogram_patterns", history_len=10)
    with pytest.raises(ValueError):
        get_preset_config("eval_acoustic_formants", formant_radius_range=[0.8, 0.96], formant_topology="cascade")
    with pytest.raises(ValueError):
        get_preset_config("eval_rf_protocols", history_len=48)
    with pytest.raises(ValueError):
        get_preset_config("eval_acoustic_formants", history_len=100)
    with pytest.raises(ValueError):
        get_preset_config("eval_rf_protocols", modulations=["foo"])
    with pytest.raises(ValueError):
        get_preset_config("eval_acoustic_formants", modes=["foo"])
    with pytest.raises(ValueError):
        get_preset_config("eval_spectrogram_patterns", patterns=["xxx"])
    with pytest.raises(ValueError):
        get_preset_config("eval_acoustic_formants", formant_radius_range=[1e-12, 1e-12], formant_freq_range=[0.03, 0.03])
    with pytest.raises(ValueError):
        get_preset_config("eval_rf_protocols", samples_per_symbol_range=[1, 1])
    with pytest.raises(ValueError):
        get_preset_config("eval_rf_protocols", carrier_freq_range=[0.4, 0.4])
    with pytest.raises(ValueError):
        get_preset_config("eval_rf_protocols", with_passband_view=True)
    with pytest.raises(ValueError):
        get_preset_config("eval_acoustic_formants", seq_len=16)
    with pytest.raises(ValueError, match="too short for 3 ADSR event slots"):
        get_preset_config(
            "eval_acoustic_formants",
            seq_len=256,
            formant_topology="cascade",
            formant_radius_range=[0.95, 0.95],
        )
