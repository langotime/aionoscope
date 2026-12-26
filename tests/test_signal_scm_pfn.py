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
        history_len=192,
        channels=2,
        depth=4,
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
                    "num_harmonics": 3,
                    "carrier_freq": 0.1,
                    "fm_dev": 0.03,
                    "pm_depth": 0.5,
                    "am_depth": 0.3,
                    "harmonic_weights": [0.6, 0.6, 0.52915],
                    "use_imag": False,
                }
            ),
        ),
        SignalDAGNodeSpec(
            layer=2,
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
            layer=3,
            op="causal_fir",
            parents=(SignalEdgeSpec(4, 2, 0.70710678), SignalEdgeSpec(5, 1, 0.70710678)),
            params=_freeze_params({"taps": [0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]}),
        ),
        SignalDAGNodeSpec(
            layer=4,
            op="pointwise_nl",
            parents=(SignalEdgeSpec(6, 1, 1.0),),
            params=_freeze_params({"nl": "softplus", "gain": 1.5}),
        ),
    )
    recipe = SignalSCMRecipe(
        recipe_seed=123,
        depth=4,
        channels=2,
        num_exogenous_covariates=0,
        roots=roots,
        nodes=dag_nodes,
        readout_nodes=(6, 7),
        readout_snr_db=(10.0, 5.0),
        readout_signs=(1.0, -1.0),
        exogenous_nodes=(),
        max_causal_memory_history=11,
        max_resonator_stages=1,
    )
    state = node.forward_from_recipe(
        recipe,
        batch_size=8,
        device=device,
        rng=torch.Generator(device=device).manual_seed(99),
        random_phase=True,
    )
    assert state.latent is not None and state.latent.shape == (8, 2, 320)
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
    odd_summary: dict[str, Any] = mod.run_demo(seq_len=65, batch_size=2, device=device)
    assert all(odd_summary["probe_sanity"].values())


def test_round1_review_regressions() -> None:
    from aiono import CausalLaggedSCMNode, HistoryCropNode, PostCouplingRolePlanner, ProcessGraph, SynthPipeline
    from aiono.processes.signal_scm import _single_resonator_inv_rms
    from aiono.views.base import View

    # C1: Depth-1 forecast never selects exogenous layer-0 roots as target readouts.
    fc_node = SignalSCMNode(
        seq_len=64,
        history_len=128,
        channels=4,
        depth=1,
        roots_range=(2, 3),
        nodes_per_layer_range=(2, 2),
        contract_mode="forecast",
        num_exogenous_covariates=2,
    )
    for seed in range(50):
        rec = fc_node.sample_recipe(recipe_seed=seed)
        assert set(rec.readout_nodes).isdisjoint(rec.exogenous_nodes)
        assert all(idx >= len(rec.roots) for idx in rec.readout_nodes)

    # C1: Direct recipe tampering with overlapping readout/exogenous index fails fast.
    bad_rec = fc_node.sample_recipe(recipe_seed=0).to_dict()
    bad_rec["readout_nodes"][0] = bad_rec["exogenous_nodes"][0]
    with pytest.raises(ValueError, match="Forecast leakage violation"):
        SignalSCMRecipe.from_dict(bad_rec)

    # C2: SignalSCMNode sets _has_disqualifying_role_meta so PostCouplingRolePlanner fails closed.
    role_pipe = SynthPipeline(
        process=ProcessGraph(
            name="TestRoleBlock",
            outputs={"latent", "channel_contract"},
            graph=[
                SignalSCMNode(seq_len=64, history_len=128, channels=4, depth=2),
                CausalLaggedSCMNode(history_len=128, compute_provenance_digest=True),
                PostCouplingRolePlanner(seq_len=64, history_len=128, known_future_prob=0.5),
                HistoryCropNode(history_len=128),
            ],
        ),
        views={"clean": DenseLatentView()},
    )
    role_obs = role_pipe(batch_size=4, device=torch.device("cpu"), batch_seed=0)["clean"]
    assert role_obs.contract is not None
    assert not bool(role_obs.contract.known_future_mask.any().item())

    # H1: Resonator burn-in enforced on downstream HistoryCropNode and forward_from_recipe.
    res_node = SignalSCMNode(
        seq_len=64,
        history_len=128,
        channels=2,
        depth=3,
        op_kinds=("resonator",),
        resonator_r_range=(0.85, 0.85),
    )
    res_pipe = SynthPipeline(
        process=ProcessGraph(
            name="TestBurninCrop",
            outputs={"latent", "channel_contract"},
            graph=[res_node, HistoryCropNode(history_len=20)],
        ),
        views={"clean": DenseLatentView()},
    )
    with pytest.raises(ValueError, match="insufficient for cascaded spectral causal memory"):
        res_pipe(batch_size=2, device=torch.device("cpu"), batch_seed=1)

    rec_res = res_node.sample_recipe(recipe_seed=3)
    bad_mem = rec_res.to_dict()
    bad_mem["max_causal_memory_history"] = max(0, bad_mem["max_causal_memory_history"] - 1)
    with pytest.raises(ValueError, match="does not match topology-derived"):
        SignalSCMRecipe.from_dict(bad_mem)

    # H1: Reject post-crop execution of SignalSCMNode.
    crop_first = SynthPipeline(
        process=ProcessGraph(
            name="TestCropFirst",
            outputs={"latent", "channel_contract"},
            graph=[
                SignalSCMNode(seq_len=64, history_len=128, channels=2, depth=2),
                HistoryCropNode(history_len=128),
                SignalSCMNode(seq_len=64, history_len=128, channels=2, depth=2),
            ],
        ),
        views={"clean": DenseLatentView()},
    )
    with pytest.raises(ValueError, match="pre-crop"):
        crop_first(batch_size=2, device=torch.device("cpu"), batch_seed=2)

    # H2: PFN permute_channels=True succeeds cleanly with aligned episode channel_perm.
    pfn_perm = build_pfn_episode_sampler(
        "foundational_pfn_in_context",
        seed=9,
        seq_len=64,
        channels=3,
        num_classes=2,
        context_shots_per_class=2,
        query_shots_per_class=2,
        permute_channels=True,
    )
    ep_perm = pfn_perm.sample_episode(episode_id=0)
    assert ep_perm.episode_meta["episodes"][0]["channel_perm"] is not None
    assert ep_perm.context_inputs.x.shape == (4, 3, 64)
    assert ep_perm.query_inputs.x.shape == (4, 3, 64)

    # H2/M2: include_grouped=True keeps public ModelInputs strictly NaN-free even under dropout.
    pfn_grp = build_pfn_episode_sampler(
        "foundational_pfn_in_context",
        seed=9,
        seq_len=96,
        artifact_profile="light",
        include_grouped=True,
        grouped_context_len=32,
        grouped_horizon=16,
    )
    ep_grp = pfn_grp.sample_episode(episode_id=0)
    assert torch.isfinite(ep_grp.context_inputs.x).all()
    assert torch.isfinite(ep_grp.query_inputs.x).all()

    # M6/custom view: dropping contract with episodes_per_batch=2 triggers firewall error (not torch.cat([])).
    class _DropContractView(View):
        def forward(self, input_state: Any, *, rng: torch.Generator | None = None) -> Any:
            return input_state.with_updates(
                contract=None,
                meta={"view": "Drop", "contract_dropped": True, "process": input_state.meta.get("process", {})},
            )

    s_drop = PFNEpisodeSampler(
        signal_scm=SignalSCMNode(seq_len=64, history_len=128, channels=2, depth=2),
        num_classes=2,
        context_shots_per_class=1,
        query_shots_per_class=1,
        episodes_per_batch=2,
        view_chain=ViewChain(DenseLatentView(), _DropContractView()),
        require_streaming=False,
    )
    with pytest.raises(ValueError, match="ChannelContract"):
        s_drop.sample_episode(episode_id=0)

    # H3: Invalid noise_floor_std tensors and overflowing snr_db_range fail fast.
    basic = SignalSCMNode(seq_len=64, history_len=128, channels=2, depth=2)
    b_rec = basic.sample_recipe(recipe_seed=0)
    for bad_nf in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and strictly > 0"):
            basic.forward_from_recipe(
                b_rec,
                batch_size=2,
                device=torch.device("cpu"),
                rng=torch.Generator().manual_seed(0),
                noise_floor_std=torch.tensor([0.1, bad_nf]),
            )
    with pytest.raises(ValueError, match="overflow/underflow"):
        get_preset("foundational_signal_scm_streaming", snr_db_range=[800.0, 800.0])
    with pytest.raises(ValueError, match="seq_len >= 2"):
        SignalSCMNode(seq_len=1, history_len=128, contract_mode="forecast")

    # M1: Exact ARMA(1,1) analytic unit variance at extreme phi=0.92, theta=+-0.6.
    for theta in (-0.6, 0.6):
        arma_spec = SignalRootSpec(
            kind="arma_sde",
            params=_freeze_params(
                {"ar_phi": 0.92, "ma_theta": theta, "regime_switch_prob": 0.0, "ar_phi_alt": 0.0}
            ),
        )
        arma_x = _sample_root_signal(
            arma_spec,
            batch_size=512,
            total_len=256,
            rng=torch.Generator().manual_seed(12),
            device=torch.device("cpu"),
        )
        emp_var = float(arma_x.to(torch.float64).var().item())
        assert 0.85 < emp_var < 1.15, f"ARMA(1,1) theta={theta} var={emp_var}"

    # M2: Unknown modes and nested NaN fail fast on recipe deserialization.
    with pytest.raises(ValueError, match="Unsupported smooth_gp kernel"):
        SignalRootSpec(
            kind="smooth_gp",
            params=_freeze_params({"kernel": "typo", "lengthscale_frac": 0.05, "period_frac": 0.1, "num_harmonics": 2}),
        )
    with pytest.raises(ValueError, match="Unsupported resonator output_mode"):
        SignalDAGNodeSpec(
            layer=1,
            op="resonator",
            parents=(SignalEdgeSpec(0, 1, 1.0),),
            params=_freeze_params(
                {"r_base": 0.7, "r_mod": 0.0, "freq_base": 0.2, "freq_mod": 0.0, "output_mode": "typo", "inv_rms_scale": 1.0}
            ),
        )
    with pytest.raises(ValueError, match="must be finite"):
        _freeze_params({"nested": [[1.0, float("nan")]]})

    # M3 & M5: max_parents=1 honored; harmonic stacks & periodic GP stay strictly below Nyquist.
    p1_node = SignalSCMNode(
        seq_len=128,
        history_len=128,
        channels=2,
        depth=2,
        max_parents=1,
        op_kinds=("multiplicative_mix", "phase_mod"),
        root_kinds=("smooth_gp",),
    )
    for seed in range(25):
        r = p1_node.sample_recipe(recipe_seed=seed)
        for n in r.nodes:
            assert len(n.parents) <= 1
            if n.op == "phase_mod":
                d = dict(n.params)
                assert d["num_harmonics"] * (d["carrier_freq"] + d["fm_dev"]) < 0.5

    # Preset num_exogenous_covariates=3 validates and builds cleanly.
    fc3 = get_preset("foundational_signal_scm_forecast", seq_len=64, num_exogenous_covariates=3)
    fc3_obs = fc3.pipeline(batch_size=2, device=torch.device("cpu"), batch_seed=0)["clean"]
    assert fc3_obs.x.shape == (2, 7, 64)

    # Adaptive grid accuracy for narrow pole r=0.995 (< 0.5% error vs high-res reference).
    est = _single_resonator_inv_rms(0.995, 0.2, "imag_allpole")
    import math
    om, r_val, n_ref = 2.0 * math.pi * 0.2, 0.995, 65536
    step = math.pi / float(n_ref - 1)
    acc = sum(
        (0.5 if i in (0, n_ref - 1) else 1.0)
        * ((1.0 - r_val) ** 2)
        / max(
            ((1.0 - r_val * math.cos(i * step - om)) ** 2 + (r_val * math.sin(i * step - om)) ** 2)
            * ((1.0 - r_val * math.cos(i * step + om)) ** 2 + (r_val * math.sin(i * step + om)) ** 2),
            1e-24,
        )
        for i in range(n_ref)
    )
    ref = 1.0 / math.sqrt(acc / float(n_ref - 1))
    assert abs(est - ref) / ref < 0.005

    # Spectral probes reject include_grouped=True, empty [B, 0], and undefined rel delta returns None.
    with pytest.raises(ValueError, match="include_grouped=True"):
        build_probe_suite(probes=("carrier_phase_cfo_invariance",), batch_size=2, seq_len=64, include_grouped=True)
    cfo_case = build_probe_suite(probes=("carrier_phase_cfo_invariance",), batch_size=2, seq_len=64)["carrier_phase_cfo_invariance"]
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_probe(cfo_case, lambda mi: torch.zeros((2, 0)))
    calls = {"n": 0}

    def _zero_then_two(mi: ModelInput) -> torch.Tensor:
        calls["n"] += 1
        return torch.zeros((2, 1)) if calls["n"] == 1 else torch.full((2, 1), 2.0)

    rel_res = evaluate_probe(cfo_case, _zero_then_two)
    assert rel_res["pred_delta_l2"] > 0.0
    assert rel_res["pred_rel_delta"] is None

    # Signal representation preserved through AcousticChannelView.
    ssl_obs = get_preset("foundational_signal_scm_streaming", seq_len=64).pipeline(
        batch_size=2, device=torch.device("cpu"), batch_seed=0
    )["clean"]
    assert ssl_obs.view_meta("AcousticChannelView")["representation"] == "signal"

    # Round-2 regressions: immutable recipe tuples, duplicate keys, exact signs/ints,
    # float32 noise-floor underflow & AWGN overflow, closed-form resonator energy,
    # phase_modes=("harmonic_stack",), periodic GP Nyquist at replay, and IQ guards on "signal".
    from aiono import ComplexPowerNormalizeView, IQToPassbandView
    from aiono.core.types import Observation
    from aiono.views.channel import AcousticChannelView, RFChannelView

    # 1. Mutable lists rejected on SignalSCMRecipe.
    r_valid = fc_node.sample_recipe(recipe_seed=1)
    with pytest.raises(TypeError, match="immutable tuple"):
        SignalSCMRecipe(
            recipe_seed=1,
            depth=r_valid.depth,
            channels=r_valid.channels,
            num_exogenous_covariates=r_valid.num_exogenous_covariates,
            roots=r_valid.roots,
            nodes=r_valid.nodes,
            readout_nodes=list(r_valid.readout_nodes),  # type: ignore[arg-type]
            readout_snr_db=r_valid.readout_snr_db,
            readout_signs=r_valid.readout_signs,
            exogenous_nodes=r_valid.exogenous_nodes,
            max_causal_memory_history=r_valid.max_causal_memory_history,
            max_resonator_stages=r_valid.max_resonator_stages,
        )

    # 2. Duplicate keys, unknown keys, fractional indices, and non-+-1 signs rejected.
    with pytest.raises(ValueError, match="duplicate parameter key"):
        SignalRootSpec(kind="piecewise_step", params=(("change_prob", 0.01), ("change_prob", 0.05)))
    with pytest.raises(ValueError, match="parameter key mismatch"):
        SignalRootSpec(kind="piecewise_step", params=(("change_prob", 0.01), ("extra", 1.0)))
    bad_float_idx = r_valid.to_dict()
    bad_float_idx["readout_nodes"][0] = 1.9
    with pytest.raises(TypeError, match="must be an int"):
        SignalSCMRecipe.from_dict(bad_float_idx)
    bad_sign = r_valid.to_dict()
    bad_sign["readout_signs"][0] = 0.0
    with pytest.raises(ValueError, match="strictly -1.0 or \\+1.0"):
        SignalSCMRecipe.from_dict(bad_sign)

    # 3. Noise floor underflow / AWGN overflow / SNR underflow rejected.
    with pytest.raises(ValueError, match="unrepresentable in normal float32"):
        SignalSCMNode(seq_len=64, history_len=128, noise_floor_std_range=(1e-50, 1e-50))
    with pytest.raises(ValueError, match="unrepresentable in normal float32"):
        SignalSCMNode(seq_len=64, history_len=128, noise_floor_std_range=(3e38, 3e38), snr_db_range=(-60.0, -60.0))
    with pytest.raises(ValueError, match="underflows or overflows normal float32"):
        basic.forward_from_recipe(
            b_rec,
            batch_size=2,
            device=torch.device("cpu"),
            rng=torch.Generator().manual_seed(0),
            noise_floor_std=1e-50,
        )
    bad_snr_rec = b_rec.to_dict()
    bad_snr_rec["readout_snr_db"][0] = -1000.0
    with pytest.raises(ValueError, match="underflows or overflows normal float32"):
        basic.forward_from_recipe(
            SignalSCMRecipe.from_dict(bad_snr_rec),
            batch_size=2,
            device=torch.device("cpu"),
            rng=torch.Generator().manual_seed(0),
        )
    with pytest.raises(ValueError, match="unrepresentable or risks overflow/underflow"):
        AcousticChannelView(noise_floor_std_range=(3e38, 3e38))

    # 4. Closed-form resonator energy exact at r=0.99999, f=0.25 (both modes).
    exact_hi = _single_resonator_inv_rms(0.99999, 0.25, "imag_allpole")
    exact_ref = math.sqrt((1.0 + 0.99999) * (1.0 + 0.99999**2) / (1.0 - 0.99999))
    assert abs(exact_hi - exact_ref) / exact_ref < 1e-6
    exact_real_r0 = _single_resonator_inv_rms(0.0, 0.25, "real")
    assert abs(exact_real_r0 - 1.0) < 1e-12

    # 5. phase_modes=("harmonic_stack",) always emits harmonic_stack (never silently downgrades).
    hm_node = SignalSCMNode(
        seq_len=64,
        history_len=128,
        channels=2,
        depth=1,
        op_kinds=("phase_mod",),
        phase_modes=("harmonic_stack",),
    )
    for seed in range(15):
        r_hm = hm_node.sample_recipe(recipe_seed=seed)
        for n in r_hm.nodes:
            d = dict(n.params)
            assert d["mod_mode"] == "harmonic_stack"
            assert d["num_harmonics"] >= 2
            assert d["num_harmonics"] * (abs(d["carrier_freq"]) + abs(d["fm_dev"])) < 0.5

    # 6. Periodic GP aliasing caught on replay at shorter total_len.
    gp_short = SignalSCMNode(seq_len=8, history_len=128, channels=1, depth=1, root_kinds=("smooth_gp",))
    per_rec = SignalSCMRecipe(
        recipe_seed=0,
        depth=1,
        channels=1,
        num_exogenous_covariates=0,
        roots=(
            SignalRootSpec(
                kind="smooth_gp",
                params=(
                    ("kernel", "periodic"),
                    ("lengthscale_frac", 0.05),
                    ("num_harmonics", 6),
                    ("period_frac", 0.04),
                ),
            ),
        ),
        nodes=(
            SignalDAGNodeSpec(
                layer=1,
                op="identity_mix",
                parents=(SignalEdgeSpec(0, 1, 1.0),),
                params=(),
            ),
        ),
        readout_nodes=(1,),
        readout_snr_db=(10.0,),
        readout_signs=(1.0,),
        exogenous_nodes=(),
        max_causal_memory_history=1,
        max_resonator_stages=0,
    )
    with pytest.raises(ValueError, match="Periodic GP aliasing violation"):
        gp_short.forward_from_recipe(
            per_rec, batch_size=2, device=torch.device("cpu"), rng=torch.Generator().manual_seed(0)
        )

    # 7. IQToPassbandView and ComplexPowerNormalizeView reject real "signal" observations.
    sig_obs = get_preset("foundational_signal_scm_streaming", seq_len=64, channels=2).pipeline(
        batch_size=2, device=torch.device("cpu"), batch_seed=0
    )["clean"]
    with pytest.raises(ValueError, match="representation='signal'"):
        IQToPassbandView(carrier_freq=0.25, bandwidth=0.2)(sig_obs)
    with pytest.raises(ValueError, match="representation='signal'"):
        ComplexPowerNormalizeView()(sig_obs)

    # Round-3 & Round-4 regressions: packed-mixture "signal" detection, AcousticChannelView &
    # RFChannelView underflow / elementwise NaN+Inf overflow guards, forward_from_recipe bounds &
    # subnormal gain guard, ARMA large-theta overflow safety, nested from_dict exact keys,
    # recipe element types, float-param fingerprint parity, and authority retirement.
    from aiono import PackedMixtureNode

    pm_pipe = SynthPipeline(
        process=ProcessGraph(
            name="TestPackedSignalGuard",
            outputs={"latent", "channel_contract"},
            graph=[
                PackedMixtureNode(
                    output_keys={"latent", "channel_contract"},
                    history_len=128,
                    families={
                        "a": SignalSCMNode(seq_len=64, history_len=128, channels=2, depth=2),
                        "b": SignalSCMNode(seq_len=64, history_len=128, channels=2, depth=2),
                    },
                ),
                HistoryCropNode(history_len=128),
            ],
        ),
        views={"clean": DenseLatentView()},
    )
    pm_obs = pm_pipe(batch_size=4, device=torch.device("cpu"), batch_seed=0)["clean"]
    with pytest.raises(ValueError, match="representation='signal'"):
        IQToPassbandView(carrier_freq=0.25, bandwidth=0.2)(pm_obs)
    with pytest.raises(ValueError, match="representation='signal'"):
        ComplexPowerNormalizeView()(pm_obs)

    with pytest.raises(ValueError, match="unrepresentable or risks overflow/underflow"):
        AcousticChannelView(noise_floor_std_range=(1e-50, 1e-50))
    nan_in = torch.full((2, 2, 16), 3.4e38)
    nan_in[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite output"):
        AcousticChannelView(noise_floor_std_range=None)(
            Observation(
                x=nan_in,
                y={},
                meta={
                    "process": {
                        "process": "D",
                        "representation": "signal",
                        "tier1_params": {"D": {"acoustic_noise_floor_std": torch.full((2,), 3.4e35)}},
                    }
                },
            ),
            rng=torch.Generator().manual_seed(0),
        )
    # RFChannelView noise-floor underflow/overflow & elementwise NaN+Inf overflow (both modes).
    with pytest.raises(ValueError, match="unrepresentable or risks overflow/underflow"):
        RFChannelView(representation="iq", noise_floor_std_range=(1e-50, 1e-50))
    with pytest.raises(ValueError, match="unrepresentable or risks overflow/underflow"):
        RFChannelView(representation="passband", noise_floor_std_range=(3e38, 3e38))
    for rf_mode in ("iq", "passband"):
        with pytest.raises(ValueError, match="RFChannelView produced non-finite output"):
            RFChannelView(representation=rf_mode, noise_floor_std_range=None, jammer_prob=0.0)(
                Observation(
                    x=nan_in.clone(),
                    y={},
                    meta={
                        "process": {
                            "process": "RF",
                            "representation": rf_mode,
                            "tier1_params": {"RF": {"rf_noise_floor_std": torch.full((2,), 3.4e35)}},
                        }
                    },
                ),
                rng=torch.Generator().manual_seed(0),
            )
    # Replay rejects subnormal combined amplitude gain (f32_tiny * 10^(-140/20)).
    sub_rec = SignalSCMRecipe(
        recipe_seed=0,
        depth=1,
        channels=1,
        num_exogenous_covariates=0,
        roots=(SignalRootSpec(kind="piecewise_step", params=(("change_prob", 0.1),)),),
        nodes=(),
        readout_nodes=(0,),
        readout_snr_db=(-140.0,),
        readout_signs=(1.0,),
        exogenous_nodes=(),
        max_causal_memory_history=0,
        max_resonator_stages=0,
    )
    with pytest.raises(ValueError, match="underflows or overflows normal float32"):
        SignalSCMNode(
            seq_len=32, history_len=64, channels=1, depth=1, noise_floor_std_range=(1e-2, 1e-2)
        ).forward_from_recipe(
            sub_rec,
            batch_size=2,
            device=torch.device("cpu"),
            rng=torch.Generator().manual_seed(0),
            noise_floor_std=float(torch.finfo(torch.float32).tiny),
        )
    # Large finite ma_theta in arma_sde stays finite and nonzero (no float32 denominator overflow).
    arma_big_rec = SignalSCMRecipe(
        recipe_seed=0,
        depth=1,
        channels=1,
        num_exogenous_covariates=0,
        roots=(
            SignalRootSpec(
                kind="arma_sde",
                params=(
                    ("ar_phi", 0.5),
                    ("ar_phi_alt", 0.5),
                    ("ma_theta", 1e20),
                    ("regime_switch_prob", 0.0),
                ),
            ),
        ),
        nodes=(),
        readout_nodes=(0,),
        readout_snr_db=(0.0,),
        readout_signs=(1.0,),
        exogenous_nodes=(),
        max_causal_memory_history=0,
        max_resonator_stages=0,
    )
    arma_big_out = SignalSCMNode(seq_len=32, history_len=64, channels=1, depth=1).forward_from_recipe(
        arma_big_rec,
        batch_size=4,
        device=torch.device("cpu"),
        rng=torch.Generator().manual_seed(0),
        noise_floor_std=1.0,
    ).latent
    assert bool(torch.isfinite(arma_big_out).all().item())
    assert float(arma_big_out.abs().max().item()) > 0.1
    with pytest.raises(ValueError, match="underflows or overflows normal float32"):
        basic.forward_from_recipe(
            b_rec, batch_size=2, device=torch.device("cpu"), rng=torch.Generator().manual_seed(0), noise_floor_std=3e38
        )
    with pytest.raises(ValueError, match="normal overflow-safe float32"):
        basic.forward_from_recipe(
            b_rec,
            batch_size=2,
            device=torch.device("cpu"),
            rng=torch.Generator().manual_seed(0),
            noise_floor_std=torch.full((2,), 3e38),
        )
    with pytest.raises(TypeError, match="SignalEdgeSpec instances"):
        SignalDAGNodeSpec(layer=1, op="identity_mix", parents=("bad",), params=())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="SignalRootSpec instances"):
        SignalSCMRecipe(
            recipe_seed=0,
            depth=1,
            channels=1,
            num_exogenous_covariates=0,
            roots=("bad",),  # type: ignore[arg-type]
            nodes=(),
            readout_nodes=(0,),
            readout_snr_db=(0.0,),
            readout_signs=(1.0,),
            exogenous_nodes=(),
            max_causal_memory_history=0,
            max_resonator_stages=0,
        )
    bad_extra = r_valid.to_dict()
    bad_extra["unexpected_key"] = 1
    with pytest.raises(ValueError, match="key mismatch"):
        SignalSCMRecipe.from_dict(bad_extra)
    bad_missing = r_valid.to_dict()
    del bad_missing["depth"]
    with pytest.raises(ValueError, match="key mismatch"):
        SignalSCMRecipe.from_dict(bad_missing)
    # Nested from_dict rejects unknown keys and non-Mapping payloads.
    with pytest.raises(TypeError, match="SignalRootSpec.from_dict expects a Mapping"):
        SignalRootSpec.from_dict("not_a_mapping")  # type: ignore[arg-type]
    bad_root_dict = r_valid.to_dict()
    bad_root_dict["roots"][0]["extra"] = 1
    with pytest.raises(ValueError, match="SignalRootSpec.from_dict key mismatch"):
        SignalSCMRecipe.from_dict(bad_root_dict)
    with pytest.raises(ValueError, match="SignalEdgeSpec.from_dict key mismatch"):
        SignalEdgeSpec.from_dict({"src": 0, "lag": 1, "weight": 1.0, "extra": 0})
    with pytest.raises(ValueError, match="SignalDAGNodeSpec.from_dict key mismatch"):
        SignalDAGNodeSpec.from_dict(
            {"layer": 1, "op": "identity_mix", "parents": [], "params": {}, "extra": 0}
        )
    # Float param canonicalization gives int-vs-float fingerprint parity (e.g. change_prob=0 vs 0.0).
    pw_int = SignalRootSpec(kind="piecewise_step", params=(("change_prob", 0),))
    pw_flt = SignalRootSpec(kind="piecewise_step", params=(("change_prob", 0.0),))
    assert type(pw_int.params[0][1]) is float
    rec_pw_int = SignalSCMRecipe(
        recipe_seed=0,
        depth=1,
        channels=1,
        num_exogenous_covariates=0,
        roots=(pw_int,),
        nodes=(),
        readout_nodes=(0,),
        readout_snr_db=(0.0,),
        readout_signs=(1.0,),
        exogenous_nodes=(),
        max_causal_memory_history=0,
        max_resonator_stages=0,
    )
    rec_pw_flt = SignalSCMRecipe(
        recipe_seed=0,
        depth=1,
        channels=1,
        num_exogenous_covariates=0,
        roots=(pw_flt,),
        nodes=(),
        readout_nodes=(0,),
        readout_snr_db=(0.0,),
        readout_signs=(1.0,),
        exogenous_nodes=(),
        max_causal_memory_history=0,
        max_resonator_stages=0,
    )
    assert rec_pw_int.fingerprint() == rec_pw_flt.fingerprint()
    # Boundary ARMA(1,1) (phi=0.9999999, theta=-1.001) and large-lengthscale RBF stay unit-scale.
    arma_edge_rec = SignalSCMRecipe(
        recipe_seed=0,
        depth=1,
        channels=1,
        num_exogenous_covariates=0,
        roots=(
            SignalRootSpec.from_dict(
                {
                    "kind": "arma_sde",
                    "params": {
                        "ar_phi": 0.9999999,
                        "ar_phi_alt": 0.0,
                        "ma_theta": -1.001,
                        "regime_switch_prob": 0.0,
                    },
                }
            ),
        ),
        nodes=(),
        readout_nodes=(0,),
        readout_snr_db=(0.0,),
        readout_signs=(1.0,),
        exogenous_nodes=(),
        max_causal_memory_history=0,
        max_resonator_stages=0,
    )
    arma_edge_x = SignalSCMNode(seq_len=64, history_len=64, channels=1, depth=1).forward_from_recipe(
        arma_edge_rec,
        batch_size=1024,
        device=torch.device("cpu"),
        rng=torch.Generator().manual_seed(42),
        noise_floor_std=1.0,
    ).latent[:, :, 64:]
    assert 0.85 < float(arma_edge_x.to(torch.float64).var().item()) < 1.15
    rbf_large_rec = SignalSCMRecipe(
        recipe_seed=0,
        depth=1,
        channels=1,
        num_exogenous_covariates=0,
        roots=(
            SignalRootSpec.from_dict(
                {
                    "kind": "smooth_gp",
                    "params": {
                        "kernel": "rbf",
                        "lengthscale_frac": 5.0,
                        "period_frac": 0.1,
                        "num_harmonics": 1,
                    },
                }
            ),
        ),
        nodes=(),
        readout_nodes=(0,),
        readout_snr_db=(0.0,),
        readout_signs=(1.0,),
        exogenous_nodes=(),
        max_causal_memory_history=0,
        max_resonator_stages=0,
    )
    rbf_large_x = SignalSCMNode(seq_len=64, history_len=64, channels=1, depth=1).forward_from_recipe(
        rbf_large_rec,
        batch_size=256,
        device=torch.device("cpu"),
        rng=torch.Generator().manual_seed(42),
        noise_floor_std=1.0,
    ).latent[:, :, 64:]
    assert bool(torch.isfinite(rbf_large_x).all().item())
    assert 0.75 < float(rbf_large_x.to(torch.float64).var().item()) < 1.25
    r_int = SignalSCMRecipe(
        recipe_seed=per_rec.recipe_seed,
        depth=per_rec.depth,
        channels=per_rec.channels,
        num_exogenous_covariates=0,
        roots=per_rec.roots,
        nodes=per_rec.nodes,
        readout_nodes=per_rec.readout_nodes,
        readout_snr_db=(10,),  # type: ignore[arg-type]
        readout_signs=(1,),  # type: ignore[arg-type]
        exogenous_nodes=(),
        max_causal_memory_history=per_rec.max_causal_memory_history,
        max_resonator_stages=per_rec.max_resonator_stages,
    )
    assert r_int.fingerprint() == SignalSCMRecipe.from_dict(r_int.to_dict()).fingerprint()
    # Authority retirement sanity check on SignalSCMNode.forward.
    from aiono.processes.graph import ProcessState

    st_auth = ProcessState(
        batch_size=2,
        device=torch.device("cpu"),
        data={},
        y={},
        meta={"_fq_kf_authority_by_contract": {"channel_contract": {"row_ids": torch.tensor([0, 1])}}},
    )
    SignalSCMNode(seq_len=64, history_len=128, channels=2, depth=2).forward(
        st_auth, rng=torch.Generator().manual_seed(0)
    )
    assert "channel_contract" not in st_auth.meta.get("_fq_kf_authority_by_contract", {})
