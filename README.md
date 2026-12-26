# Aionoscope

**PyTorch-native synthetic time series dataset generator with explicit Process → View separation.**

This document is human-facing onboarding. Agents should update it when the public onboarding story changes, but should gather working context from [docs/index.md](docs/index.md), [ARCHITECTURE.md](ARCHITECTURE.md), and [DOCUMENTATION.md](DOCUMENTATION.md) instead.

Aionoscope is designed to benchmark **Self-Supervised Learning (SSL)** and supervised approaches on time series data. It provides a flexible, GPU-friendly framework to generate multi-view datasets where the underlying latent dynamics ("Process") are strictly separated from the observation model ("View").

Aionoscope is intended to support composable process graphs across domains. The goal is to build both very simple series (single event, repeated events of one type) and progressively richer combinations, enabling curriculum-style training where SSL models start from isolated events and scale to complex multi-component dynamics.

Use [docs/index.md](docs/index.md) for the repository map, [ARCHITECTURE.md](ARCHITECTURE.md) for the stable design contracts, and [DOCUMENTATION.md](DOCUMENTATION.md) for usage details, metadata conventions, and the longer example guide.

## Papers

Both papers were accepted at the MILETS workshop at KDD 2026, by Alexander
Chemeris, Ming Jin, and Randall Balestriero:

- [Aionoscope: Debugging Latent-State Accessibility in Time-Series Representations](https://arxiv.org/abs/2607.00956)
  (`arXiv:2607.00956`) — accepted as an **oral**. The instrument in that paper
  builds on this generator; its benchmark harness lives in
  [aionoscope-benchmarks](https://github.com/langotime/aionoscope-benchmarks),
  and its results are published at <https://aionoscope.langotime.ai/>.
- [LeNEPA: No-Augmentation Next-Latent Prediction for Time-Series Representation Learning](https://arxiv.org/abs/2607.00958)
  (`arXiv:2607.00958`) — accepted as a **poster**. Its `LeNEPA-Aiono` encoder is
  trained on data from this generator.

## Design Goals

*   **Composable process graphs**: Reusable blocks with branching/merging to build complex generators from simple parts.
*   **Latent-first processes**: Processes emit latent structures (continuous components and/or event streams); Views handle rendering to regular samples (e.g., impulse + conv1d) or keep event streams as observations.
*   **Curriculum-ready**: Easy progression from single events to multi-component mixtures.
*   **Reproducible**: Deterministic outputs given a fixed seed and graph.

## Core Concepts

The library is built around a unidirectional flow:

1.  **Process (Latent)**: Generates the "true" state of the system (events, hidden regimes, latent components). It defines the *content* and emits latent structures rather than sampled arrays.
    *   *Output:* `LatentState` (centers, latent curves, ground-truth labels).
2.  **View (Observation)**: Transforms the latent state into an observed representation. It defines the *style* and *distortions* (e.g., sensors, noise, sampling rate, missingness) and can render events into samples.
    *   *Output:* `Observation` (tensor `x`, labels `y`).
3.  **Pipeline**: Orchestrates the generation of one or more views from a single process execution, enabling perfect multi-view pairs for SSL.

## Features

*   **GPU-First**: All generation happens in PyTorch tensors. No Python loops over batch dimensions.
*   **SSL-Ready**: Trivial generation of multi-view batches (e.g., `{"clean": ..., "noisy": ...}`) sharing the same latent state.
*   **Anti-Shortcut**: Nuisance factors (noise, amplitude) are handled by Views, while labels are derived from the Process, preventing trivial shortcuts.
*   **Per-sample component mixing**: Processes can write `LatentState.meta["enabled"][key]` masks (`bool[B]`) and component Views can gate themselves with `enabled_key=...`, so a single static `ViewChain` can produce heterogeneous 1/2/3/... component mixtures without branching pipelines (including mixed component counts within one batch via `EnableComponentsNode(num_enabled=...)`).
*   **Multi-event rendering**: `EventRenderView` materializes simple event types by summing over events, so mixtures like “spike + gaussian bump + trend” remain straightforward and reproducible.
*   **Multivariate v2 contracts (Phase 0)**: `ChannelContract`, `ModelInput`, `DenseLatentView`, `PackedMixtureNode`, and multi-worker deterministic `SynthBatchIterableDataset` (a v2 counter-seeded stream-order change relative to v0.1) enable variable-channel, covariate-aware generators while keeping single-call `aiono_basic_components/v1` generation strictly frozen (protected by golden CPU regression tests).
*   **Tier-1 Online GPU Core (Phase 1)**: Pure-PyTorch `H + L` root mixture (`build_tier1_root_mixture` — 14 families spanning spectral GP / Davies-Harte fGn/fBm, FFT ARMA/SARIMA, TSI, regime-switching OU, GARCH/GJR-GARCH with clipped Student-t innovations, SV/EGARCH, ETS, Merton/clipped Kou jumps, heavy tails, changepoints, spikes, non-sinusoidal waves, counter resets, and multiphasic pulses), causal multivariate couplings (`LinearFactorCouplingNode`, `FunctionalCouplingNode`, `CausalLaggedSCMNode`, `CointegrationCouplingNode`, `RegimeCouplingNode`, `HistoryCropNode`), and observation artifact views (`CorrelatedDropoutView`, `PersistentSampleHoldView`, `DiscretizationView`).
*   **Covariates, Causal Roles & Structural Interventions (Phase 2)**: 9 GPU covariate driver families (`CovariateDriversNode`, incl. recoverable `calendar` with `period <= L / 2` and matched `rare_precedent` sparsity), 5 hidden causal roles (`LinkedDriversNode`: `genuine_driver`, `confounded_proxy`, `consequence`, `indirect_cause`, `independent_decoy` kept strictly out of `ModelInput`), unified causal effects (`CovariateEffectsNode`), post-origin `ForecastSpec` error (`CovariateForecastNode`), `FutureCutoffView` (`p_future_cut`), serializable structural `do(channel)` interventions (`InterventionSpec`), and matched permutation null controls (`shuffle_covariates_matched`).
*   **Tier-2 Offline Shard Banks & 3-Stage Hybrid Pipeline (Phase 3)**: Immutable SHA-256-sealed shard banks (`aiono.offline`, strict `train`/`val`/`test`, benchmark, and `saw_text=False` allowlists), idempotent local NVMe staging, built-in pure-PyTorch chaotic ODE (disjoint train/val/test equation families) and structured exact compositional GP builders (`clipped_spectral_mass` + `structured_rank` / dense Cholesky fallback; `is_exact_bank` excludes clipping/jitter, not Jacobi-Anger harmonic truncation), optional lazy adapters under `aiono[offline]` (`synforecast`, `s2generator`, `dysts`, `aionoscope-fsm`), and decoupled `HybridBatchPlanner -> HybridShardPrefetchDataset (spawn, zero CUDA in workers) -> ShardPoolProcessNode` mixed online with Tier-1 GPU roots via `PackedMixtureNode` with automatic `oracle_valid` tracking.
*   **Aionoscope v2 Capability Map (Phases 5–7B)**:
    *   **Phase 5 (Wave P0)**: `build_v2_covariate_pipeline`, `VariableChannelCountNode`, shared `VariatePermutationView`, `ModelInput.available_mask` / `unavailable_fill="nan"`, `NormalizeView(use_arcsinh=True)`, dyadic `causal_quantile`, cointegration roots/residuals, relative-lengthscale `SpectralGPNode`, and variable-period `AdditiveETSNode`.
    *   **Phase 6A (Wave P1-A)**: `build_v2_fast_pipeline`, `CovariateEffectsNode(edge_chunk_size=...)`, and `SuperBatchPool` (measured `3.11×` amortized speedup for hybrid balanced pooling at `pool_steps=4` vs unpooled `pool_steps=1` in the `DOCUMENTATION.md` benchmark shape — not extrapolated to `L=1M`, since pooling retains `pool_steps * B` rows).
    *   **Phase 6B (Wave P1-B)**: Clean-room `GroupedForecastBatch` (`ci-proto`-compatible interface, zero code copied from `continuousintelligence/ci` or `NX-AI/tirex`), `CalendarProfileNode` + `CalendarCovariateMergeNode`, opt-in `"categorical"` drivers, `TargetEncodeCategoricalView`, and `extract_grouped_supervision`.
    *   **Phase 6C (Wave P1-C)**: Extended Tier-1 roots (`FluidQueueNode`, `IntermittentDemandNode`, `ForecastPFNNode`, `PerChannelRootMixtureNode`, `RootDirichletMixupNode`), bit-exact `CausalKernelCouplingNode`, `PostCouplingRolePlanner`, and `aiono/views/v2_views.py`.
    *   **Phase 7A (Wave P2-A)**: Generic sealed manifest companions, structured exact compositional GP bank (Jacobi-Anger periodic expansion + diagonal-nugget split; `is_exact_bank` tracks zero clipping/jitter, not periodic harmonic truncation), locked 30-family equivalence-class-disjoint `fp64` RK4 ODE bank with deterministic skew-product coupling, and native/shim `Nixtla/synforecast@8e13c9b7` dispatch plus standalone schema-validated `VARXTruth` conditional-mean oracle evaluation (cannot verify shim DGP conformance).
    *   **Phase 7B (Wave P2-B)**: Dedicated `O(L)` 3D sparse `LongRangePrecedentNode` (`L = 64k..1M`, zero 4D tensors, chunk-size-invariant stateless SplitMix64 Box-Muller `float64` innovations, undistorted `d`-first log-uniform precedent distance, strictly-earlier sorted-gap extra events, unified 3D chunked causal interventions), `build_v2_long_range_precedent_pipeline`, and `O(N_targets * horizon)` direct indexing in `extract_grouped_supervision`.
    *   **Phase S1 (Spectrum-First Layer-1 GPU Primitives & RF Facades)**: `blelloch_complex_affine_scan` & `resonator_pole_scan` (`aiono/processes/_scan.py`), `PhaseModulatorOp` & `CausalLinearMemoryOp` (`aiono/processes/spectral.py`), noise-floor-first multi-emitter `RFModulationNode` (10 modulations, `EventBatch`, `do(emitter)` `"zero"`/`"scale"`, `emit_labels=False` default) + `RFMultipathNode` (pre-crop Rayleigh/Rician unit-gain FIR), `HistoryCropNode(events_key="events")` straddling-interval event cropping, `RFChannelView` / `IQToPassbandView` / `ComplexPowerNormalizeView` (`aiono/views/channel.py`), `VariatePermutationView(block_size=...)`, and in-PR Lean 4 proofs (`lean/Aiono/Scan/Affine.lean`, `lean/Aiono/Spectral/RF.lean`).
    *   **Phase S2 (Harmonic Acoustic, Causal STFT, Reverb & Spectrum Eval Builders)**: `HarmonicAcousticNode` (3 source-filter/vibro-acoustic modes, ADSR `EventBatch`, 2–3 parallel/cascade `float64` formant resonators with burn-in check), `SpectrogramPatchNode` (6 TF-mask patterns via explicit causal `irfft` + COLA periodic Hann + frame-start overlap-add, `H >= n_fft`), `AcousticReverbNode` (causal exponential RIR + optional Hann-sinc mic bandpass FIR, summed `H`), `AcousticChannelView` (noise-floor-first AWGN + oversampled 7-smooth Parseval colored noise), `build_v2_spectrum_pipeline` + focused `build_eval_*` builders (`examples/23_v2_spectrum_rf_and_acoustic.{py,ipynb}`), and in-PR Lean 4 proofs (`lean/Aiono/Spectral/RF.lean`).
    *   **Phase S3 (General Domain PFN Prior `SignalSCMNode`, `PFNEpisodeSampler`, Foundational Presets & Spectral Probes)**: `SignalSCMNode` random-DAG generator over all Layer-1 roots & causal operators (`saw_text=False`, analytic noise-floor-first scaling, `SuperBatchPool`-sliceable, JSON-safe `SignalSCMRecipe`), worker/DDP-safe `PFNEpisodeSampler` returning allowlisted `PFNEpisode` batches, 3 foundational presets (`foundational_signal_scm_streaming`, `foundational_signal_scm_forecast`, `foundational_pfn_in_context` kept strictly separate from `eval_*` / `domain_*`), 3 opt-in spectral probes (`carrier_phase_cfo_invariance`, `emitter_intervention_sensitivity`, `analytic_snr_degradation`), paired `examples/24_v2_signal_scm_pfn.{py,ipynb}`, and Lean 4 proofs (`lean/Aiono/Spectral/RF.lean`).
*   **Formal verification (Lean 4, Phases L0–L5B + S1–S2 complete)**: Optional `lean/` package pinned to Lean & Mathlib `v4.37.1` (`warningAsError = true`, CI `axiom-audit: true`, zero `sorry`, zero custom axioms, no `native_decide`) covering shared `clip`/simplex helpers (`lean/Aiono/Common.lean`), parallel scan proofs (`lean/Aiono/Scan/{HillisSteele,Affine,Tropical,Markov}.lean`, backing `blelloch_clamped_affine_scan`, `blelloch_complex_affine_scan`, `resonator_pole_scan`, and existing scan/queue primitives), spectral/RF/acoustic/STFT invariants (`lean/Aiono/Spectral/RF.lean`: R1/R7 noise-floor parity & leakage counterexample, R6 CFO/scaling, R3 summed FIR history, R4 frame-start OLA causality, no-left-edge-truncation bound & `center=True` leak counterexample, tight `m >= T + K - 1` short-kernel FFT bound reusing `Aiono.GP.Circulant`, post-crop bi-infinite steady-state exactness, and pole-angle denominator trigonometric identity), causal firewall / contract propagation / placement / DAG planner / intervention / sparse-vs-dense parity / VARX oracle proofs (`lean/Aiono/Causal/{Contract,ContractPropagation,Interventions,Placement,Planner,VARXOracle}.lean`, incl. `LeadingHistoryPadView` H1 counterexample & arbitrary-`t₀` pointwise non-interference for `require_observed=False`, `CointegrationCouplingNode` linear-mix contract propagation in both modes, `SamplingAggregationView` sample-rate metadata consistency, `PersistentSampleHoldView`, `DiscretizationView`, `GroupedForecastBatch.inverse_transform` exact-`ℝ` round-trip, `KernelConvView` H2 odd-kernel forward-time impulse orientation, `LongRangePrecedentNode` `d`-first placement & constructive sorted-gap extra events discharging L2's `NonOverlapping` hypothesis for sparse-vs-dense parity, `PostCouplingRolePlanner` exact transitive closure & `causal_dag` role firewall assuming structural adjacency completeness, abstract arbitrary-depth `CausalLaggedSCMNode` prefix parity with `scmHasParent` guard & filtered lower-median `prefixMedian`, `CovariateEffectsNode` lead gating & isolated additive `rebound` net area `(1 - rf) * ∑ pulse` over `ℕ` [zero strictly at `rf = 1` over infinite horizon], and `evaluate_varx_oracle_forecast` crop-shift invariance / algebraic `L²` MMSE optimality), exact GP kernel / Jacobi–Anger / Wood–Chan circulant / Parseval sampling & modified Bessel proofs (`lean/Aiono/GP/{Kernels,JacobiAnger,Circulant,Sampling}.lean`, bounding unmodulated `wood_chan` clipping error by `f * r₀ / (1 - 2f)` for `r₀ > 0`, basis-modulated error by `√(qᵢ qⱼ) · err`, unit-variance renormalized RQ error by `2f / (1 - f)`, zero-padded FFT linear convolution for `FFTArmaNode`, exact even/odd `irfft` circulant covariance and Parseval unit marginal variance under `0 < parsevalDenom m psd`, and exact infinite-series modified Bessel `I_k(z)` 3-term recurrence / generating identity / Jacobi–Anger `L∞` bridge), exact Gregorian calendar bijection over `ℤ` + candidate-holiday disjointness + `int64` nanosecond bounds + single-year `_business_days_in_range` cardinality / `_iso_week_of_year0` `[0, 52]` week constancy / `ME`/`QE` month-end stepping (`lean/Aiono/Calendar/Gregorian.lean`), stochastic second-moment / stability / EGARCH conditional moments & Gaussian MGF integral / cointegration projection scaling decomposition & leak counterexample (`lean/Aiono/Stochastic/Variance.lean`), ODE affine conjugacy / RK4 equivariance / **all 111/111 nominal equal-dimension cross-split affine non-conjugacy pairs** across `ODE_SYSTEM_SPECS` (all 98 3D pairs incl. smooth & clamped `sir_epidemic` and `thomas`, and all 13 2D pairs incl. bounded clamped `lotka_volterra`, smooth `lotka_volterra` vs `hydro_reservoir`, and 4D harmonic-clock systems matching `U' = ω V, V' = -ω U`; frozen-`t` slices for non-autonomous fields outside 4D certificates) / fixed-run skew-product driver independence (`lean/Aiono/ODE/Equivalence.lean`), and sampling / DDP / derangement / AST soundness proofs (`lean/Aiono/Sampling/Controls.lean`: continuous-offset exact-`ℝ` unbiasedness `B * p_k` for `_systematic_quota_counts`, `HybridBatchPlanner` collision-freeness / `searchsorted` shard recovery / cycle-prefix union equivalence / divisible-capacity `min(N, totalDrawn)` reuse accounting, `_derangement_perm_cpu` shift bounds / bijection / zero fixed points / cycle count `gcd(n, shift)`, and `canonicalize_expression` exact-fragment soundness / A-C invariance / H3 equivalence certificate strictly below Python's `2^53` exponent cap; see `ARCHITECTURE.md` for runtime numerical/edge-case caveats).
*   **Licensing**: Licensed under Apache-2.0 (`LICENSE`) with a root `NOTICE` file recording Phase 1–7B clean-room design references, pinned SHAs, and excluded upstream repositories.
*   **Modular**: Components are composable `nn.Module`s.

## Why These Features Exist

*   **Static pipelines**: `nn.Sequential` / `ViewChain` are fixed graphs, but research often needs per-sample “recipes” (some samples have 1 component, others have 2–3). `enabled_key` makes that possible without branching the pipeline.
*   **Variable mixture complexity**: Some benchmarks need to mix “easy” (single-component) and “hard” (multi-component) samples in the same dataset stream; sampling `EnableComponentsNode(num_enabled=...)` per sample enables this without branching pipelines or dataloaders.
*   **Stable randomness**: When `enabled_key` varies across samples, `ViewChain` splits the RNG per view so turning one component on/off does not change randomness in later components.
*   **Composable event mixtures**: Processes already merge multiple event streams; `EventRenderView` exists so those merged streams can be rendered additively (multiple events per sample) without writing a custom renderer.

See `examples/06_basic_components.py` for balanced per-sample component selection, and
`examples/07_imbalanced_components.py` for imbalanced (rare) component sampling via
`CategoricalSampler` + `EnableComponentsNode(..., component_id=...)`.

`examples/06_basic_components.py` now mirrors the canonical
`aiono_basic_components/v1` benchmark contract: `500 Hz`, `seq_len=5000`,
`num_enabled=2`, and periodic views resolved through the shared `aiono` benchmark helper.

For imbalanced **k-hot mixtures** (`num_enabled > 1`), see `examples/08_imbalanced_mixtures.py` and
`WeightedPermutationSampler` + `EnableComponentsNode(..., component_order=...)`.

## Public Patterns

*   Parameters can be fixed scalars or `SamplerLike` objects, so the same API works for deterministic and sampled generators.
*   Processes can stay event-first and let views render with `EventImpulseView`, `KernelConvView`, or `EventRenderView`.
*   One static `ViewChain` can serve balanced, imbalanced, and variable-complexity mixtures through `EnableComponentsNode` and `enabled_key`.
*   Versioned benchmark contracts live in `aiono.benchmarks`; downstream repos should resolve canonical benchmark semantics there instead of hard-coding periodic ranges in each consumer.
*   PTB-XL exposes one public target, `y["scp"]`; rhythm, diagnostic, and form tasks are slices over `label_groups`, not separate public label heads.

## Example Map

*   `examples/01_simple_pulse.py`: smallest end-to-end process -> view -> batch example.
*   `examples/02_multiview_ssl.py`: generate multiple observation views from one process execution.
*   `examples/03_server_metrics.py`: server-metrics trend/season/anomaly process and unit views.
*   `examples/04_curriculum_learning.py`: curriculum-style progression across staged processes.
*   `examples/05_param_samplers.py`: sampler distributions and metadata provenance.
*   `examples/06_basic_components.py`: benchmark-aligned `aiono_basic_components/v1` mixtures with enabled masks.
*   `examples/07_imbalanced_components.py`: imbalanced single-component datasets via `component_id`.
*   `examples/08_imbalanced_mixtures.py`: imbalanced k-hot mixtures via `component_order`.
*   `examples/09_ptbxl_rhythm_12.py`, `examples/10_ptbxl_form_19.py`, `examples/11_ptbxl_diagnostic_44.py`: PTB-XL rhythm/form/diagnostic slices over the same `y["scp"]` tensor.
*   `examples/12_multivariate_contract.py`: v2 multivariate `PackedMixtureNode` + `DenseLatentView` + `ChannelContract` + `ModelInput` + multi-worker `SynthBatchIterableDataset`.
*   `examples/13_tier1_gpu_multivariate.py`: Phase 1 Tier-1 online GPU root mixture + causal couplings + `HistoryCropNode` + artifact views.
*   `examples/14_covariates_and_interventions.py`: Phase 2 covariates, 5 hidden causal roles, `CovariateForecastNode`, `FutureCutoffView`, structural `do(channel)` interventions, and matched shuffle null controls.
*   `examples/15_hybrid_online_offline.py`: Phase 3 Tier-2 ODE/GP shard banks, allowlist guards, 3-stage hybrid online+offline prefetch pipeline, and automatic `oracle_valid` invalidation.
*   `examples/16_v2_correctness_and_variable_width.py`: Phase 5 (Wave P0) variable channel width, shared variate permutation, `available_mask`, `arcsinh` normalization, cointegration, and dyadic `causal_quantile`.
*   `examples/17_v2_gpu_speedup_and_pooling.py`: Phase 6A (Wave P1-A) `build_v2_fast_pipeline`, `SuperBatchPool` with exact mid-pool resume, and chunked `CovariateEffectsNode`.
*   `examples/18_v2_ciproto_adapter_and_calendar.py`: Phase 6B (Wave P1-B) clean-room `ci-proto`-compatible grouped forecast adapter, calendar timeline, categorical covariates, and `TargetEncodeCategoricalView`.
*   `examples/19_v2_roots_coupling_and_views.py`: Phase 6C (Wave P1-C) extended Tier-1 roots, `CausalKernelCouplingNode`, `PostCouplingRolePlanner`, and Phase 6C views.
*   `examples/20_v2_offline_banks_and_varx_oracle.py`: Phase 7A (Wave P2-A) structured exact GP bank, 30-family skew-coupled ODE bank, and verified `VARXTruth` conditional-mean oracle evaluation.
*   `examples/21_v2_long_range_precedent_and_summary.py`: Phase 7B (Wave P2-B) `O(L)` 3D sparse `LongRangePrecedentNode` (`L = 64k..1M`), `do(distractor)` vs `do(genuine)`, matched shuffle controls, and `norm_scope="none"` grouped adapter + supervision.
*   `examples/22_v2_presets_and_probe_suite.py`: Phase P2 unified preset ladder (`aiono/presets.py`), JSON-safe `PresetConfig` fingerprinting, external `MultiStreamBatchSchedule`, and diagnostic `build_probe_suite()` / `evaluate_probe()` battery (`synthetic_in_distribution_only=True`).
*   `examples/23_v2_spectrum_rf_and_acoustic.py`: Phase S2 RF (`iq` vs separate `passband`), `HarmonicAcousticNode` + `AcousticReverbNode` + `AcousticChannelView`, causal frame-start `SpectrogramPatchNode`, and unified `build_v2_spectrum_pipeline`.
*   `examples/24_v2_signal_scm_pfn.py`: Phase S3 domain-agnostic `SignalSCMNode` (`foundational_signal_scm_streaming` & `foundational_signal_scm_forecast`), `PFNEpisodeSampler` (`build_pfn_episode_sampler("foundational_pfn_in_context")`), and the 3 spectral diagnostic probes (`carrier_phase_cfo_invariance`, `emitter_intervention_sensitivity`, `analytic_snr_degradation`).

## Installation

```bash
uv sync
```

Core dependencies remain lightweight (`torch`, `matplotlib`, `pytest`). For optional `.npy` offline shard tooling install `uv sync --extra offline`. In `aiono/offline/adapters.py`, `SynForecastRustBuilder` supports both native `Nixtla/synforecast@8e13c9b7` (`backend_mode="auto"|"native"`) and caller-supplied shims (`backend_mode="shim"`), emitting schema-validated `VARXTruth` oracle payloads (`oracle_capability="verified_varx_v1"`; validates recipe schema, not whether a shim actually sampled from that DGP) when recipes validate; `SymbolicASTBuilder`, `DystsBuilder`, and `FSMBankBuilder` remain lazy-imported protocol-shim adapters raising actionable `ImportError` hints when absent.

## Clean-Room Grouped Adapter Quickstart (`ci-proto`-Compatible)

```python
import torch

from aiono import (
    ModelInput,
    build_v2_ciproto_compatible_pipeline,
    extract_grouped_supervision,
    to_grouped_forecast_batch,
)

pipeline = build_v2_ciproto_compatible_pipeline(seq_len=256, history_len=128, freq="h")
obs = pipeline(batch_size=8, device=torch.device("cpu"), batch_seed=42)["clean"]
mi = ModelInput.from_observation(obs, unavailable_fill="nan")
batch = to_grouped_forecast_batch(mi, context_len=192, horizon=64, norm_scope="history", use_arcsinh=True)
sup = extract_grouped_supervision(obs, batch)
```

## Validation

Run the standard repository validation path with:

```bash
uv run python -m scripts.harness_validate --skip-profile
```

This writes transient machine-readable validation artifacts under `.artifacts/validation/`.

## Quick Start

### Simple process graph (two generators)

```python
import torch

from aiono.core.events import EventSchema
from aiono.core.pipeline import SynthPipeline
from aiono.processes.graph import ProcessGraph
from aiono import UniformSampler
from aiono.processes.nodes import EventTrainNode, SingleEventNode, UnionEventsNode
from aiono.views.events import EventStreamView

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

schema = EventSchema(
    type_names=["spike", "pulse"],
    param_names=["amplitude"],
    time_unit="samples",
)

process = ProcessGraph(
    name="simple_combo",
    outputs={"events"},
    base_meta={"seq_len": 512},
    graph=[
        SingleEventNode(
            seq_len=512,
            schema=schema,
            type_name="spike",
            time_min=64,
            time_max=448,
            amplitude=UniformSampler(0.8, 1.2),
            amplitude_param="amplitude",
            out_key="single",
        ),
        EventTrainNode(
            seq_len=512,
            num_events=6,
            schema=schema,
            mode="regular",
            type_label_key=None,
            type_id=schema.type_id("pulse"),
            amplitude=0.5,
            amplitude_param="amplitude",
            missed_gap_factor=2.0,
            out_key="train",
            centers_out_key="train_centers",
        ),
        UnionEventsNode(in_keys=["single", "train"], out_key="events"),
    ],
)

views = {"events": EventStreamView()}
pipe = SynthPipeline(process=process, views=views)
batch = pipe(batch_size=4, device=device)

events = batch["events"].x  # [B, E, 2+P]
```

### ECG wrapper example (complex process)

`PulseTrainProcess` is a reusable wrapper around a richer graph. This example renders events into dense samples and mixes them into ECG leads.

```python
import torch
from aiono.core import SynthPipeline
from aiono.core.utils import utils_make_canonical_A0
from aiono.kernels import make_pqrst_kernel_bank, pqrst_kernel_size
from aiono.processes import PulseTrainProcess
from aiono.views import ECGLeadsView, EventImpulseView, KernelConvView, GaussianNoiseView

# 1. Define the Process (Latent Dynamics)
# Generates an event stream with rhythm and shape labels
process = PulseTrainProcess(
    seq_len=2048,
    frequency_hz=1.95,
    sample_rate_hz=500.0,
    rhythm_classes=["regular", "irregular", "missed_beat"],
    shape_classes=["gaussian", "sharp_laplace", "biphasic_dog"],
    latent_mode="pqrst3"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Build kernels and views (Observation Models)
spacing = (process.seq_len - 1) / (process.num_pulses + 1)
kernel_size = pqrst_kernel_size(spacing=spacing, support_sigma=6.0)
kernels = make_pqrst_kernel_bank(
    shape_names=process.shape_classes,
    spacing=spacing,
    kernel_size=kernel_size,
    device=device,
)
padding = kernel_size // 2

A0 = utils_make_canonical_A0(num_leads=12, num_latent=3).to(device)

# Create two views of the same process for SSL training
views = {
    "clean": torch.nn.Sequential(
        EventImpulseView(seq_len=process.seq_len, amplitude_param="amplitude", rounding="nearest"),
        KernelConvView(kernels=kernels, padding=padding),
        ECGLeadsView(A0=A0, jitter_std=0.01, max_delay=0),
    ),
    "noisy": torch.nn.Sequential(
        EventImpulseView(seq_len=process.seq_len, amplitude_param="amplitude", rounding="nearest"),
        KernelConvView(kernels=kernels, padding=padding),
        ECGLeadsView(A0=A0, jitter_std=0.05, max_delay=2),
        GaussianNoiseView(noise_std=0.2)
    )
}

# 3. Build Pipeline
pipe = SynthPipeline(process, views)

# 4. Generate Batch on GPU
batch = pipe(batch_size=64, device=device)

x_clean = batch["clean"].x       # [64, 12, 2048]
x_noisy = batch["noisy"].x       # [64, 12, 2048]
labels = batch["clean"].y        # {"rhythm": [64], "shape": [64]}
```

### PTB-XL SCP multi-label example (ECGProcess)

`ECGProcess` generates ECG-like event streams labeled with the full PTB-XL SCP code set (71 codes). The public target is always `y["scp"]` (bool [B, 71]), and `meta["process"]["label_groups"]` provides rhythm/diagnostic/form slices over that same tensor. PTB-XL examples use the direct 12-lead kernel renderer (`EventImpulseView -> KernelConvView`), so there is no separate rhythm-only public label API.

```python
import torch
from aiono import (
    ECGMorphologyParams,
    ECGProcess,
    ECGRhythmParams,
    EventImpulseView,
    KernelConvView,
    SynthPipeline,
    make_ptbxl_kernel_bank,
    ptbxl_kernel_size,
)
from aiono.ptbxl import PTBXLLabelSetSampler, ptbxl_all_codes

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

scp_codes = ptbxl_all_codes()
sampler = PTBXLLabelSetSampler(scp_codes=scp_codes, normal_prob=0.25)
process = ECGProcess(
    seq_len=2048,
    sample_rate_hz=500.0,
    scp_codes=scp_codes,
    scp_sampler=sampler,
    rhythm_params=ECGRhythmParams.ptbxl_defaults(),
    morphology_params=ECGMorphologyParams.ptbxl_defaults(),
)

kernel_size = ptbxl_kernel_size(sample_rate_hz=process.sample_rate_hz, support_ms=400.0)
kernels = make_ptbxl_kernel_bank(
    sample_rate_hz=process.sample_rate_hz,
    kernel_size=kernel_size,
    device=device,
)
padding = kernel_size // 2

views = {
    "clean": torch.nn.Sequential(
        EventImpulseView(seq_len=process.seq_len, amplitude_param="amplitude", rounding="nearest"),
        KernelConvView(kernels=kernels, padding=padding),
    )
}

pipe = SynthPipeline(process, views)
batch = pipe(batch_size=64, device=device)

scp = batch["clean"].y["scp"]  # [64, 71]
label_groups = batch["clean"].meta["process"]["label_groups"]
rhythm = scp[:, label_groups["rhythm"]]  # [64, 12]
```

## Architecture

See `ARCHITECTURE.md` for the design model and metadata contracts, and `DOCUMENTATION.md` for the longer usage guide. At a high level:

*   `aiono.core`: Base types (`LatentState`, `Observation`) and pipeline logic.
*   `aiono.processes`: Latent generators (e.g., `PulseTrainProcess`, `TrendSeasonAnomalyProcess`, `ECGProcess`).
*   `aiono.views`: Observation transforms (e.g., `ECGLeadsView`, `EventImpulseView`, `MissingnessView`).
*   `aiono.kernels`: Signal morphology kernels and PTB-XL lead renderers.
*   `aiono.ptbxl`: SCP taxonomy helpers, phenotype tables, and label samplers.
*   `aiono.datasets`: Iterable dataset wrappers (online `SynthBatchIterableDataset` and 3-stage hybrid `HybridShardPrefetchDataset` / `HybridBatchPlanner`).
*   `aiono.offline`: Tier-2 shard bank manifests, NVMe staging, built-in PyTorch ODE/GP builders, optional lazy adapters, and `build_shards` CLI.

Phase 6C (Wave P1-C) adds opt-in RQ/compositional GPs, ARFIMA/real-pole/seasonal-MA ARMA, double-seasonal/log-multiplicative ETS, polyrhythm/AM-FM waves, dedicated GPU roots (`FluidQueueNode`, `IntermittentDemandNode`, `ForecastPFNNode`, `PerChannelRootMixtureNode`, `RootDirichletMixupNode`), bit-exact `CausalKernelCouplingNode`, structurally safe `PostCouplingRolePlanner`, and Phase 6C observation/augmentation views (`aiono/views/v2_views.py`). See `examples/19_v2_roots_coupling_and_views.py`.

Phase 7A (Wave P2-A) adds generic sealed manifest companions (`extra_companion_tensors` / `extra_companion_json`), structured exact compositional GP sampling with Jacobi-Anger periodic expansion and diagonal-nugget splitting (`aiono/offline/gp_bank.py`), the locked 30-family equivalence-class-disjoint sparse-monomial `fp64` RK4 ODE bank with deterministic CUDA-reproducible skew-product coupling (`aiono/offline/ode_bank.py`), and native/shim `Nixtla/synforecast@8e13c9b7` dispatch plus standalone verified `VARXTruth` oracle evaluation (`aiono/offline/adapters.py`). See `examples/20_v2_offline_banks_and_varx_oracle.py`.

Phase 7B (Wave P2-B) completes Aionoscope v2 with the dedicated `O(L)` 3D sparse `LongRangePrecedentNode` (`aiono/processes/long_range.py`, verified on both `gpu-h200-sxm` and `gpu-h100-sxm` Spot GPUs at `L = 65,536`, `262,144`, and `1,048,576`; `137.3 MiB fp32` / `89.3 MiB bf16` peak VRAM at `L=1M, B=4, C=6`), `build_v2_long_range_precedent_pipeline`, and `O(N_targets * horizon)` direct indexing in `extract_grouped_supervision`. See `examples/21_v2_long_range_precedent_and_summary.py` and the benchmark table in `DOCUMENTATION.md`.

Phase P2 adds the declarative frozen preset ladder (`aiono/presets.py`, zero YAML/Hydra dependencies, `list_presets` / `get_preset_config` / `get_preset` / `register_preset` / `MultiStreamBatchSchedule`), the lazy 11-probe diagnostic battery + `eval_varx_oracle_probe` (`aiono/benchmarks/probe_suite.py`, `"synthetic_in_distribution_only": True`), three compact Lean 4 tails (inverse Box–Cox in `lean/Aiono/Causal/ContractPropagation.lean`, `CovariateForecastNode` error-variance recursion & bit-identity and fixed-regime `RegimeOUNode` variance/convergence in `lean/Aiono/Stochastic/Variance.lean`), and paired example `examples/22_v2_presets_and_probe_suite.{py,ipynb}`.
