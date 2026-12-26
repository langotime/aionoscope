"""Tests for Phase S3: SignalSCMNode, PFNEpisodeSampler, foundational presets, and spectral probes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader

import aiono
from aiono import (
    ALL_PROBE_NAMES,
    CORE_PROBE_NAMES,
    EXTENDED_PROBE_NAMES,
    ModelInput,
    PFNEpisode,
    PFNEpisodeSampler,
    SPECTRAL_PROBE_NAMES,
    SUPPORTED_SIGNAL_NONLINEARITIES,
    SUPPORTED_SIGNAL_OPS,
    SUPPORTED_SIGNAL_PHASE_MODES,
    SUPPORTED_SIGNAL_ROOTS,
    SignalDAGNodeSpec,
    SignalEdgeSpec,
    SignalRootSpec,
    SignalSCMNode,
    SignalSCMRecipe,
    SuperBatchPool,
    build_foundational_signal_scm_pipeline,
    build_pfn_episode_sampler,
    build_probe_suite,
    evaluate_probe,
    get_preset,
    get_preset_config,
    list_presets,
    signal_scm_required_history,
    to_grouped_forecast_batch,
)
from aiono.processes.signal_scm import _freeze_params, _sample_root_signal
from aiono.views.base import ViewChain
from aiono.views.dense import DenseLatentView
from aiono.views.units import NormalizeView
from tests.test_causality_harness import (
    assert_causal_operator,
    assert_no_periodic_boundary_leak,
)


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


def test_phase_s3_exports_and_preset_separation() -> None:
    for sym in (
        "SignalSCMNode",
        "SignalSCMRecipe",
        "PFNEpisode",
        "PFNEpisodeSampler",
        "build_foundational_signal_scm_pipeline",
        "build_pfn_episode_sampler",
        "signal_scm_required_history",
        "SPECTRAL_PROBE_NAMES",
        "EXTENDED_PROBE_NAMES",
    ):
        assert hasattr(aiono, sym)

    foundational = set(list_presets("foundational"))
    eval_presets = set(list_presets("eval"))
    domain_presets = set(list_presets("domain"))
    assert {
        "foundational_signal_scm_streaming",
        "foundational_signal_scm_forecast",
        "foundational_pfn_in_context",
    } <= foundational
    # Strict OOD purity: eval/domain presets remain separate from foundational presets.
    assert foundational.isdisjoint(eval_presets)
    assert foundational.isdisjoint(domain_presets)
    assert {"eval_rf_protocols", "eval_acoustic_formants", "eval_spectrogram_patterns"} <= eval_presets
    assert "domain_ecg_ptbxl" in domain_presets


def test_signal_scm_validation_and_history_fail_fast() -> None:
    req_h = signal_scm_required_history(
        depth=3,
        max_fir_taps=9,
        max_lag=4,
        resonator_r_max=0.85,
        resonator_decay_tol=1e-3,
    )
    assert req_h > 3 * (8 + 4)
    with pytest.raises(ValueError, match="insufficient for worst-case"):
        SignalSCMNode(seq_len=128, history_len=req_h - 1, depth=3)
    with pytest.raises(ValueError, match="forbids num_exogenous_covariates > 0"):
        SignalSCMNode(
            seq_len=128,
            history_len=128,
            contract_mode="streaming_ssl",
            num_exogenous_covariates=1,
        )
    with pytest.raises(ValueError, match="resonator_r_range low"):
        SignalSCMNode(
            seq_len=128,
            history_len=128,
            resonator_r_range=(0.1, 0.8),
            resonator_output_modes=("imag_allpole",),
        )
    with pytest.raises(ValueError, match="forbids normalize=True"):
        get_preset("foundational_signal_scm_streaming", normalize=True)
    with pytest.raises(ValueError, match="forbids normalize=True"):
        get_preset("foundational_signal_scm_forecast", normalize=True)
    with pytest.raises(ValueError, match="forbids normalize=True"):
        get_preset("foundational_pfn_in_context", normalize=True)
    with pytest.raises(ValueError, match=">= "):
        get_preset("foundational_signal_scm_streaming", history_len=16)


def test_signal_scm_recipe_serialization_and_determinism() -> None:
    node = SignalSCMNode(seq_len=128, history_len=128, channels=3, depth=3)
    recipe_a = node.sample_recipe(recipe_seed=777)
    recipe_b = node.sample_recipe(recipe_seed=777)
    recipe_c = node.sample_recipe(recipe_seed=778)
    assert recipe_a == recipe_b
    assert recipe_a.fingerprint() == recipe_b.fingerprint()
    assert recipe_a.fingerprint() != recipe_c.fingerprint()

    payload = recipe_a.to_dict()
    rebuilt = SignalSCMRecipe.from_dict(json.loads(json.dumps(payload, allow_nan=False)))
    assert rebuilt == recipe_a
    assert rebuilt.fingerprint() == recipe_a.fingerprint()

    # Enforce strict lag >= 1 and topological ordering on every edge.
    num_roots = len(recipe_a.roots)
    for offset, n_spec in enumerate(recipe_a.nodes):
        dst = num_roots + offset
        for edge in n_spec.parents:
            assert 0 <= edge.src < dst
            assert edge.lag >= 1

    # Tampering lag to 0 fails fast.
    bad_dict = json.loads(json.dumps(payload))
    bad_dict["nodes"][0]["parents"][0]["lag"] = 0
    with pytest.raises(ValueError, match=">= 1"):
        SignalSCMRecipe.from_dict(bad_dict)


@pytest.mark.parametrize("device", _devices())
def test_signal_scm_all_roots_and_ops_finite_and_unit_scale(device: torch.device) -> None:
    total_len = 256
    batch_size = 64
    for root_kind in SUPPORTED_SIGNAL_ROOTS:
        if root_kind == "smooth_gp":
            params = {"kernel": "matern32", "lengthscale_frac": 0.05, "period_frac": 0.1, "num_harmonics": 4}
        elif root_kind == "arma_sde":
            params = {"ar_phi": 0.7, "ma_theta": 0.3, "regime_switch_prob": 0.02, "ar_phi_alt": -0.3}
        elif root_kind == "jumps":
            params = {"ar_phi": 0.7, "jump_prob": 0.03, "jump_std": 2.5}
        elif root_kind == "piecewise_step":
            params = {"change_prob": 0.02}
        elif root_kind == "markov_discrete":
            params = {"num_states": 3, "transition_probs": [0.8, 0.1, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1, 0.8]}
        else:
            params = {"event_prob": 0.05, "decay_phi": 0.5, "bipolar": True}
        spec = SignalRootSpec(kind=root_kind, params=_freeze_params(params))
        out = _sample_root_signal(
            spec,
            batch_size=batch_size,
            total_len=total_len,
            rng=torch.Generator(device=device).manual_seed(11),
            device=device,
        )
        assert out.shape == (batch_size, total_len)
        assert torch.isfinite(out).all()
        var = float(out[:, 64:].to(torch.float64).var().item())
        assert 0.35 < var < 2.2, f"Unexpected analytic variance {var} for root {root_kind}."

        if root_kind == "smooth_gp":
            assert_no_periodic_boundary_leak(out[:, None, :], max_expected_corr=0.45)

    # Exercise every single DAG operator, phase mode, nonlinearity, and resonator mode.
    node = SignalSCMNode(
        seq_len=128,
        history_len=128,
        channels=2,
        depth=2,
        op_kinds=SUPPORTED_SIGNAL_OPS,
        nonlinearities=SUPPORTED_SIGNAL_NONLINEARITIES,
        phase_modes=SUPPORTED_SIGNAL_PHASE_MODES,
    )
    roots = (
        SignalRootSpec(
            kind="arma_sde",
            params=_freeze_params({"ar_phi": 0.6, "ma_theta": 0.2, "regime_switch_prob": 0.0, "ar_phi_alt": 0.0}),
        ),
        SignalRootSpec(
            kind="impulse_events",
            params=_freeze_params({"event_prob": 0.05, "decay_phi": 0.4, "bipolar": True}),
        ),
    )
    dag_nodes = (
        SignalDAGNodeSpec(
            layer=1,
            op="identity_mix",
            parents=(SignalEdgeSpec(0, 1, 0.70710678), SignalEdgeSpec(1, 2, 0.70710678)),
            params=(),
        ),
        SignalDAGNodeSpec(
            layer=1,
            op="multiplicative_mix",
            parents=(SignalEdgeSpec(0, 2, 0.70710678), SignalEdgeSpec(1, 1, 0.70710678)),
            params=_freeze_params({"mod_depth": 0.7}),
        ),
        SignalDAGNodeSpec(
            layer=1,
            op="phase_mod",
            parents=(SignalEdgeSpec(0, 1, 0.70710678), SignalEdgeSpec(1, 1, 0.70710678)),
            params=_freeze_params(
                {
                    "mod_mode": "harmonic_stack",
                    "num_harmonics": 4,
                    "carrier_freq": 0.1,
                    "fm_dev": 0.03,
                    "pm_depth": 0.5,
                    "am_depth": 0.3,
                    "harmonic_weights": [0.5, 0.5, 0.5, 0.5],
                    "use_imag": False,
                }
            ),
        ),
        SignalDAGNodeSpec(
            layer=1,
            op="resonator",
            parents=(SignalEdgeSpec(2, 1, 1.0),),
            params=_freeze_params(
                {
                    "r_base": 0.7,
                    "r_mod": 0.1,
                    "freq_base": 0.18,
                    "freq_mod": 0.04,
                    "output_mode": "imag_allpole",
                    "inv_rms_scale": 1.0,
                }
            ),
        ),
        SignalDAGNodeSpec(
            layer=2,
            op="causal_fir",
            parents=(SignalEdgeSpec(4, 2, 0.70710678), SignalEdgeSpec(5, 1, 0.70710678)),
            params=_freeze_params({"taps": [0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]}),
        ),
        SignalDAGNodeSpec(
            layer=2,
            op="pointwise_nl",
            parents=(SignalEdgeSpec(6, 1, 1.0),),
            params=_freeze_params({"nl": "softplus", "gain": 1.5}),
        ),
    )
    recipe = SignalSCMRecipe(
        recipe_seed=123,
        depth=2,
        channels=2,
        num_exogenous_covariates=0,
        roots=roots,
        nodes=dag_nodes,
        readout_nodes=(6, 7),
        readout_snr_db=(10.0, 5.0),
        readout_signs=(1.0, -1.0),
        exogenous_nodes=(),
        max_causal_memory_history=10,
        max_resonator_stages=1,
    )
    state = node.forward_from_recipe(
        recipe,
        batch_size=8,
        device=device,
        rng=torch.Generator(device=device).manual_seed(99),
        random_phase=True,
    )
    assert state.latent is not None and state.latent.shape == (8, 2, 256)
    assert torch.isfinite(state.latent).all()
    assert state.meta["saw_text"] is False
    assert state.y == {}

    # Check bit-exact DAG causal prefix invariance across all Layer-1 operators!
    root_in = torch.randn((4, 2, 256), device=device, generator=torch.Generator(device=device).manual_seed(5))

    def _run_dag(sig: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        vals = node._eval_dag(
            recipe,
            [sig[:, 0, :], sig[:, 1, :]],
            rng=rng,
            device=device,
            random_phase=True,
        )
        return torch.stack([vals[6], vals[7]], dim=1)

    assert_causal_operator(_run_dag, root_in, origins=[16, 64, 128, 192], seed=42)

    # Check all 5 nonlinearities on extreme magnitudes (zero overflow / NaN).
    extreme = torch.tensor([-1e6, -10.0, -1.0, 0.0, 1.0, 10.0, 1e6], device=device)
    from aiono.processes.signal_scm import _apply_pointwise_nl

    for nl in SUPPORTED_SIGNAL_NONLINEARITIES:
        y = _apply_pointwise_nl(extreme, nl, 2.0)
        assert torch.isfinite(y).all()


@pytest.mark.parametrize("device", _devices())
def test_signal_scm_noise_floor_first_scaling(device: torch.device) -> None:
    node = SignalSCMNode(
        seq_len=128,
        history_len=128,
        channels=2,
        depth=2,
        snr_db_range=(10.0, 10.0),
    )
    recipe = node.sample_recipe(recipe_seed=42)
    s_lo = node.forward_from_recipe(
        recipe,
        batch_size=4,
        device=device,
        rng=torch.Generator(device=device).manual_seed(7),
        noise_floor_std=0.1,
    )
    s_hi = node.forward_from_recipe(
        recipe,
        batch_size=4,
        device=device,
        rng=torch.Generator(device=device).manual_seed(7),
        noise_floor_std=0.3,
    )
    assert s_lo.latent is not None and s_hi.latent is not None
    # Exact analytic 3x scaling independent of empirical whole-window std/max!
    torch.testing.assert_close(s_hi.latent, s_lo.latent * 3.0, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_signal_scm_presets_pool_and_resume(device: torch.device) -> None:
    ssl_built = get_preset("foundational_signal_scm_streaming", seq_len=128)
    ssl_pipe = ssl_built.pipeline.to(device)
    ssl_obs = ssl_pipe(batch_size=16, device=device, batch_seed=101)["clean"]
    ssl_mi = ModelInput.from_observation(ssl_obs, mask_unavailable=True, require_streaming=True)
    assert ssl_mi.contract is not None
    assert not bool(ssl_mi.contract.known_future_mask.any().item())
    assert ssl_obs.meta["process"]["saw_text"] is False
    assert ssl_obs.y == {}

    # SuperBatchPool k=8 slicing and exact mid-pool resume parity.
    full = list(
        SuperBatchPool(
            pipeline=ssl_pipe,
            batch_size=4,
            pool_steps=4,
            device=device,
            seed=303,
            max_batches=6,
            start_batch_idx=0,
            clone_slices=True,
        )
    )
    resumed = list(
        SuperBatchPool(
            pipeline=ssl_pipe,
            batch_size=4,
            pool_steps=4,
            device=device,
            seed=303,
            max_batches=6,
            start_batch_idx=2,
            clone_slices=True,
        )
    )
    assert len(full) == 6 and len(resumed) == 4
    for idx in range(4):
        assert torch.equal(full[idx + 2]["clean"].x, resumed[idx]["clean"].x)

    # Forecast mode with exogenous in-degree-0 known_future roots & grouped adapter.
    fc_built = get_preset("foundational_signal_scm_forecast", seq_len=128)
    fc_obs = fc_built.pipeline.to(device)(batch_size=8, device=device, batch_seed=202)["clean"]
    fc_mi = ModelInput.from_observation(fc_obs, mask_unavailable=True)
    assert fc_mi.contract is not None
    assert int(fc_mi.contract.known_future_mask[0].sum().item()) == 2
    assert int(fc_mi.contract.target_mask[0].sum().item()) == 4
    grouped = to_grouped_forecast_batch(
        fc_mi,
        context_len=32,
        horizon=16,
        binary_mode="declared",
        norm_scope="history",
        unavailable_fill="nan",
        streaming=False,
    )
    assert grouped.x.ndim == 2 and torch.isfinite(grouped.present_mask.float()).all()


@pytest.mark.parametrize("device", _devices())
def test_pfn_episode_sampler_determinism_no_leakage_and_workers(device: torch.device) -> None:
    sampler = build_pfn_episode_sampler(
        "foundational_pfn_in_context",
        seed=55,
        device=device,
        seq_len=96,
        num_classes=3,
        context_shots_per_class=2,
        query_shots_per_class=3,
        episodes_per_batch=2,
        max_batches=2,
    )
    ep_a = sampler.sample_episode(episode_id=7, epoch=1)
    ep_b = sampler.sample_episode(episode_id=7, epoch=1)
    ep_c = sampler.sample_episode(episode_id=8, epoch=1)
    assert isinstance(ep_a, PFNEpisode)
    assert ep_a.context_inputs.x.shape == (12, 2, 96)  # 2 episodes * 3 cls * 2 ctx
    assert ep_a.query_inputs.x.shape == (18, 2, 96)  # 2 episodes * 3 cls * 3 qry
    assert ep_a.context_labels.shape == (2, 6)
    assert ep_a.query_labels.shape == (2, 9)
    assert torch.equal(ep_a.context_inputs.x, ep_b.context_inputs.x)
    assert torch.equal(ep_a.context_labels, ep_b.context_labels)
    assert torch.equal(ep_a.query_labels, ep_b.query_labels)
    assert not torch.equal(ep_a.context_inputs.x, ep_c.context_inputs.x)

    # Zero recipe/label leakage into ModelInput.
    for mi in (ep_a.context_inputs, ep_a.query_inputs):
        assert isinstance(mi, ModelInput)
        assert not hasattr(mi, "meta")
        assert not hasattr(mi, "y")
        assert not hasattr(mi, "recipes")
        assert mi.contract is not None
        assert not bool(mi.contract.known_future_mask.any().item())
        assert mi.has_origin_fitted_transform is False
    assert ep_a.episode_meta["saw_text"] is False
    assert ep_a.episode_meta["synthetic_in_distribution_only"] is True
    assert len(ep_a.episode_meta["episodes"]) == 2
    # Each episode context contains exactly 2 shots per class, shuffled order.
    for row in range(2):
        counts = torch.bincount(ep_a.context_labels[row], minlength=3).tolist()
        assert counts == [2, 2, 2]
        q_counts = torch.bincount(ep_a.query_labels[row], minlength=3).tolist()
        assert q_counts == [3, 3, 3]

    # DDP rank partitioning produces disjoint episodes.
    s_r0 = build_pfn_episode_sampler(
        "foundational_pfn_in_context", seed=55, device=device, seq_len=96, rank=0, world_size=2, max_batches=1
    )
    s_r1 = build_pfn_episode_sampler(
        "foundational_pfn_in_context", seed=55, device=device, seq_len=96, rank=1, world_size=2, max_batches=1
    )
    e0 = next(iter(s_r0))
    e1 = next(iter(s_r1))
    assert e0.episode_meta["episode_ids"] != e1.episode_meta["episode_ids"]

    # Optional grouped_context / grouped_query when requested.
    s_grp = build_pfn_episode_sampler(
        "foundational_pfn_in_context",
        seed=55,
        device=device,
        seq_len=96,
        num_classes=2,
        context_shots_per_class=1,
        query_shots_per_class=1,
        include_grouped=True,
        grouped_context_len=32,
        grouped_horizon=16,
    )
    eg = s_grp.sample_episode(episode_id=0)
    assert eg.grouped_context is not None and eg.grouped_query is not None

    # Custom NormalizeView firewall flag preserved even when episodes_per_batch > 1.
    node = SignalSCMNode(seq_len=64, history_len=128, channels=2, depth=2)
    s_norm = PFNEpisodeSampler(
        signal_scm=node,
        num_classes=2,
        context_shots_per_class=1,
        query_shots_per_class=1,
        episodes_per_batch=2,
        view_chain=ViewChain(DenseLatentView(), NormalizeView()),
        device=device,
        require_streaming=False,
    )
    en = s_norm.sample_episode(episode_id=0)
    assert en.context_inputs.has_origin_fitted_transform is True
    assert en.query_inputs.has_origin_fitted_transform is True

    # CPU DataLoader num_workers=0 sanity check.
    if device.type == "cpu":
        batches = list(DataLoader(s_r0, batch_size=None, num_workers=0))
        assert len(batches) == 1


@pytest.mark.parametrize("device", _devices())
def test_spectral_diagnostic_probes(device: torch.device) -> None:
    # Backward compatibility: default suite remains 10 core / 11 with long_range.
    assert len(CORE_PROBE_NAMES) == 10
    assert len(ALL_PROBE_NAMES) == 11
    assert len(SPECTRAL_PROBE_NAMES) == 3
    assert len(EXTENDED_PROBE_NAMES) == 14

    default_suite = build_probe_suite(batch_size=4, seq_len=64, seed=3, device=device)
    assert tuple(default_suite.keys()) == CORE_PROBE_NAMES
    lr_suite = build_probe_suite(
        batch_size=4,
        seq_len=64,
        seed=3,
        device=device,
        include_long_range=True,
        long_range_seq_len=2048,
        long_range_horizon=256,
    )
    assert tuple(lr_suite.keys()) == ALL_PROBE_NAMES
    full_suite = build_probe_suite(
        batch_size=4,
        seq_len=64,
        seed=3,
        device=device,
        include_long_range=True,
        include_spectral=True,
        long_range_seq_len=2048,
        long_range_horizon=256,
    )
    assert tuple(full_suite.keys()) == EXTENDED_PROBE_NAMES

    spec_suite = build_probe_suite(
        probes=SPECTRAL_PROBE_NAMES, batch_size=4, seq_len=128, seed=17, device=device
    )
    # 1. carrier_phase_cfo_invariance: power predictor is strictly CFO-invariant.
    cfo_case = spec_suite["carrier_phase_cfo_invariance"]
    cfo_res = evaluate_probe(cfo_case, lambda mi: mi.x.square().sum(dim=1))
    assert cfo_res["passed_sanity"] is True
    assert cfo_res["max_power_diff"] < 1e-4
    assert cfo_res["pred_delta_max"] < 1e-4
    # Pooled [B, D] output also supported.
    cfo_pooled = evaluate_probe(cfo_case, lambda mi: mi.x.square().sum(dim=1).mean(dim=-1, keepdim=True))
    assert cfo_pooled["pred_delta_max"] < 1e-4

    # 2. emitter_intervention_sensitivity: exact prefix & noise parity + non-zero effect.
    em_case = spec_suite["emitter_intervention_sensitivity"]
    em_res = evaluate_probe(em_case, lambda mi: mi.x)
    assert em_res["passed_sanity"] is True
    assert em_res["true_target_delta_l2"] > 0.0
    assert em_res["pre_origin_max_diff"] == 0.0
    assert em_res["noise_seed_equal"] is True
    assert em_res["noise_max_diff"] <= 1e-6
    assert em_res["pred_effect_l2"] > 0.0

    # 3. analytic_snr_degradation: identity predictor degrades monotonically across 20 -> 5 -> -5 dB.
    snr_case = spec_suite["analytic_snr_degradation"]
    snr_res = evaluate_probe(snr_case, lambda mi: mi.x)
    assert snr_res["passed_sanity"] is True
    assert snr_res["prefix_independence_max_diff"] == 0.0
    assert snr_res["is_monotone_degrading"] is True
    assert (
        snr_res["arms"]["snr_20db"]["realized_snr_db"]
        > snr_res["arms"]["snr_5db"]["realized_snr_db"]
        > snr_res["arms"]["snr_neg5db"]["realized_snr_db"]
    )
    # Pooled embedding shape [B, D] also supported cleanly.
    snr_emb = evaluate_probe(snr_case, lambda mi: mi.x.mean(dim=-1))
    assert snr_emb["passed_sanity"] is True
    assert snr_emb["is_monotone_degrading"] is None


@pytest.mark.parametrize("device", _devices())
def test_example_24_smoke(device: torch.device) -> None:
    script_path = Path(__file__).resolve().parents[1] / "examples" / "24_v2_signal_scm_pfn.py"
    spec = importlib.util.spec_from_file_location("example_24_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    summary: dict[str, Any] = mod.run_demo(seq_len=128, batch_size=4, device=device)
    assert summary["saw_text"] is False
    assert all(summary["probe_sanity"].values())
