# Aionoscope Documentation

## Introduction

Aionoscope is a PyTorch-native synthetic time series dataset generator designed for researchers and developers working on machine learning for time series data. Its primary goal is to provide a flexible and powerful tool for benchmarking Self-Supervised Learning (SSL) and supervised models.

The core philosophy of Aionoscope is the strict separation of the data-generating **Process** from the **View** or observation model. This design principle is crucial for developing and testing models that are robust to superficial variations in the data and can learn the underlying dynamics of the system.

Aionoscope is intended to support composable processes across domains. The goal is to generate everything from the simplest time series (single event, repeated events of one type) to complex combinations, so SSL models can be trained with a curriculum that starts with isolated events and gradually increases complexity.

Use [docs/index.md](docs/index.md) for the repository map, [README.md](README.md) for the shortest onboarding path, and [ARCHITECTURE.md](ARCHITECTURE.md) for the stable design contracts. This document focuses on usage patterns, metadata layout, and runnable examples.

### Design Goals

*   **Composable process graphs**: Build complex generators from reusable blocks with branching and merging.
*   **Latent-first processes**: Processes emit latent structures (continuous components and/or event streams). Views are responsible for rendering into regular samples (e.g., impulse + conv1d) or keeping event streams as observations.
*   **Event streams as first-class**: Raw events are a valid representation for training and evaluation.
*   **Curriculum-ready**: Gradually scale complexity from single events to multi-component mixtures.
*   **Reproducible**: Deterministic outputs given a fixed seed and graph.

### Why Aionoscope?

*   **Benchmark SSL**: Aionoscope allows you to generate multiple, augmented "views" of the same underlying data, which is a key requirement for many SSL techniques, such as contrastive learning.
*   **Avoid Shortcuts**: By separating the latent process (which determines the labels) from the view (which introduces noise, augmentations, and other distortions), Aionoscope helps in training models that learn meaningful features rather than exploiting superficial cues.
*   **GPU-Native**: The entire data generation pipeline is implemented in PyTorch, making it extremely fast and suitable for generating data on-the-fly during training, directly on the GPU.
*   **Modular and Extensible**: The library is designed to be easily extensible. You can create your own custom `Process` and `View` modules to simulate a wide variety of time series data.

## Avoiding Shortcuts (Anti-Cheating)

A *shortcut* (or *cheat*) happens when a model can predict labels from non-causal, easy-to-exploit artifacts of the generator (e.g., padding patterns, noise level, resampling rate) instead of learning the intended underlying dynamics. Synthetic datasets are especially prone to this because it is easy to accidentally couple labels to nuisance parameters.

Use the following rules when designing new `Process`/`View` components or composing datasets:

1.  **Define labels from the latent process only**: Labels must come from the `Process` latent state and its own RNG/parameters, not from any `View` parameters or from the final observation tensor `x`.
2.  **Keep views label-invariant by default**: Distributions of nuisance/view parameters (noise, quantization, clipping, missingness, sampling jitter, channel mixing, normalization, etc.) should be independent of `y` unless you are explicitly testing robustness to label-dependent shifts (and then document it).
3.  **Avoid structural cues**: Keep tensor shapes and preprocessing identical across classes. Beware of variable-length sequences, padding values, masks, NaN counts, and view-specific metadata that can reveal the class.
4.  **Avoid trivial global statistics**: If `y` becomes predictable from mean/DC offset, variance, energy, extrema, or similar cheap statistics, the task may be too easy or unintentionally leaking. Add nuisance variation so these statistics overlap across labels unless they are the intended signal.
5.  **Treat `meta` as debug-only**: `meta` exists for reproducibility and analysis. Do not feed it into models. Avoid storing labels (or near-label proxies) in `meta` unless strictly necessary for debugging.
6.  **Validate with shortcut checks**: Always run a sanity baseline (e.g., linear model on simple per-sample summary features) and a label-shuffle control. If performance is far above chance, inspect generator/view coupling and metadata for leakage.

## Core Concepts

The library is built around a unidirectional data flow, which can be visualized as follows:

```
+-----------+      +-----------------+      +-----------------+
|           |      |                 |      |      View 1     |
|  Process  +------>   LatentState   +------> (e.g., clean)   |
|           |      | (y, meta)       |      +-----------------+
+-----------+      |                 |
                   |                 |      +-----------------+
                   |                 +------>      View 2     |
                   |                 |      | (e.g., noisy)   |
                   +-----------------+      +-----------------+
```

1.  **Process**: This is a `torch.nn.Module` that generates the "ground truth" or latent state of the system. It is responsible for creating the underlying dynamics, such as events, regimes, or latent components. A process emits latent structures (not sampled arrays) along with labels and metadata.

2.  **LatentState**: A dataclass that holds the output of a `Process`. It contains:
    *   `centers`: The locations of events (empty if none).
    *   `latent`: The latent signal components (optional).
    *   `events`: Event streams or event parameters when needed.
    *   `y`: A dictionary of ground-truth labels.
    *   `meta`: A dictionary of metadata about the generation process.

3.  **View**: This is also a `torch.nn.Module` that transforms a `LatentState` or another `Observation` into a new `Observation`. Views are used to model how the latent state is observed in the real world. This can include rendering events into samples, adding noise, simulating sensors, introducing missing data, or changing the sampling rate.

4.  **Observation**: A dataclass that holds the output of a `View`. It contains:
    *   `x`: The observed representation (dense samples or event tensors).
    *   `y`: The ground-truth labels (passed through from the `LatentState`).
    *   `meta`: A dictionary of metadata. Process metadata is stored under `meta["process"]`. View metadata is stored under `meta["views"]` as an ordered list (one entry per view in the chain). `SynthPipeline` also adds `meta["pipeline_seed"]`. Use `Observation.view_meta("ViewName")` to fetch a specific view’s metadata.

5.  **SynthPipeline**: This module orchestrates the data generation. It takes a `Process` and a dictionary of `Views` and, when called, generates a batch of data containing all the requested views of the same underlying latent state.

## Repository Workflow

The repository keeps a small number of standard operational entry points:

*   Planning: [docs/planning.md](docs/planning.md)
*   Docs map: [docs/index.md](docs/index.md)
*   Human-facing onboarding to update when needed, but not use as primary agent context: [README.md](README.md)
*   Standard validation command:

```bash
uv run python -m scripts.harness_validate --skip-profile
```

The validation harness runs repository structure checks, `pytest`, representative smoke examples, and compile checks. Transient validation outputs are written under `.artifacts/validation/`. Stable generated docs belong under [docs/generated/index.md](docs/generated/index.md).

## Examples Guide

The `examples/` directory contains minimal, runnable scripts (and matching `.ipynb` notebooks) that demonstrate common Aionoscope patterns. Run examples with `uv run python -m` or `uv run python`, e.g. `uv run python examples/06_basic_components.py`.

Recommended reading order:

*   `examples/01_simple_pulse.py`: smallest end-to-end “process → view → batch” example.
*   `examples/02_multiview_ssl.py`: generate multiple observation views from one latent process (SSL-style pairing).
*   `examples/03_server_metrics.py`: server-metrics trend/season/anomaly process and unit views.
*   `examples/04_curriculum_learning.py`: curriculum-style progression by selecting among multiple processes.
*   `examples/05_param_samplers.py`: how sampler objects control distributions and how sampler specs appear in `meta`.
*   `examples/06_basic_components.py`: canonical `aiono_basic_components/v1` benchmark-aligned per-sample component gating (`enabled` masks) with `EnableComponentsNode(num_enabled=2)`.
*   `examples/09_ptbxl_rhythm_12.py`, `examples/10_ptbxl_form_19.py`, `examples/11_ptbxl_diagnostic_44.py`: PTB-XL rhythm/form/diagnostic slices over the same `y["scp"]` tensor.
*   `examples/12_multivariate_contract.py`: v2 multivariate `PackedMixtureNode` + `DenseLatentView` + `ChannelContract` + `ModelInput` + multi-worker `SynthBatchIterableDataset`.
*   `examples/13_tier1_gpu_multivariate.py`: Phase 1 Tier-1 online GPU root mixture + causal couplings + `HistoryCropNode` + artifact views.
*   `examples/14_covariates_and_interventions.py`: Phase 2 covariates, 5 hidden causal roles, `CovariateForecastNode`, `FutureCutoffView`, structural `do(channel)` interventions, and matched shuffle null controls.
*   `examples/15_hybrid_online_offline.py`: Phase 3 Tier-2 ODE/GP shard banks, allowlist guards, 3-stage hybrid online+offline prefetch pipeline, and automatic `oracle_valid` invalidation.
*   `examples/16_v2_correctness_and_variable_width.py`: Phase 5 (Wave P0) `build_v2_covariate_pipeline`, `VariableChannelCountNode`, shared `VariatePermutationView`, `ModelInput.available_mask` / `unavailable_fill="nan"`, `NormalizeView(use_arcsinh=True)`, dyadic `causal_quantile`, oversampled `ColoredNoiseView`, `CointegrationRootNode`, `CointegrationCouplingNode(preserve_residuals=True)`, relative-lengthscale `SpectralGPNode`, and variable-period `AdditiveETSNode`.
*   `examples/17_v2_gpu_speedup_and_pooling.py`: Phase 6A (Wave P1-A) `build_v2_fast_pipeline`, `SuperBatchPool` with exact mid-pool `start_batch_idx` resume, and `CovariateEffectsNode(edge_chunk_size=...)`.
*   `examples/18_v2_ciproto_adapter_and_calendar.py`: Phase 6B (Wave P1-B) clean-room `ci-proto`-compatible grouped adapter, calendar timeline, categorical covariates, and `TargetEncodeCategoricalView`.
*   `examples/19_v2_roots_coupling_and_views.py`: Phase 6C (Wave P1-C) extended Tier-1 roots, `CausalKernelCouplingNode`, `PostCouplingRolePlanner`, and Phase 6C observation/augmentation views.
*   `examples/20_v2_offline_banks_and_varx_oracle.py`: Phase 7A (Wave P2-A) structured exact GP bank, 30-family skew-coupled ODE bank, and verified `VARXTruth` conditional-mean oracle evaluation.
*   `examples/21_v2_long_range_precedent_and_summary.py`: Phase 7B (Wave P2-B) `O(L)` 3D sparse `LongRangePrecedentNode` (`L = 64k..1M`), causal `do(distractor)` vs `do(genuine)` checks, matched shuffle control, and `norm_scope="none"` grouped adapter + supervision.
*   `examples/22_v2_presets_and_probe_suite.py`: Phase P2 unified preset ladder (`aiono/presets.py`), JSON-safe `PresetConfig` fingerprinting, external `MultiStreamBatchSchedule`, and diagnostic `build_probe_suite()` / `evaluate_probe()` battery (`synthetic_in_distribution_only=True`).
*   `examples/23_v2_spectrum_rf_and_acoustic.py`: Phase S2 RF (`iq` vs separate `passband`), `HarmonicAcousticNode` + `AcousticReverbNode` + `AcousticChannelView`, causal frame-start `SpectrogramPatchNode`, and unified `build_v2_spectrum_pipeline`.
*   `examples/24_v2_signal_scm_pfn.py`: Phase S3 domain-agnostic `SignalSCMNode` (`foundational_signal_scm_streaming` & `foundational_signal_scm_forecast`), `PFNEpisodeSampler` (`build_pfn_episode_sampler("foundational_pfn_in_context")`), and the 3 spectral diagnostic probes (`carrier_phase_cfo_invariance`, `emitter_intervention_sensitivity`, `analytic_snr_degradation`).

### Component selection examples (06–08)

Examples 06–08 share the same “basic components” structure (fixed `ViewChain`, per-sample `enabled` masks), but differ in **what is being sampled** and **how labels are represented**:

*   `examples/06_basic_components.py` (benchmark-aligned balanced mixtures): components are selected uniformly under the canonical `aiono_basic_components/v1` contract with `num_enabled=2`.
*   `examples/07_imbalanced_components.py` (imbalanced classification, `k=1`): samples a **single component** per sample using `component_id=CategoricalSampler(...)`.
    *   Emits a standard single-label target `y["component_id"]` (`int64[B]`), suitable for cross-entropy classification.
    *   Histograms are computed over `component_id` (class counts).
*   `examples/08_imbalanced_mixtures.py` (imbalanced k-hot mixtures, `k>1`): samples a **weighted ordering** via `component_order=WeightedPermutationSampler(...)` and enables the first `k`.
    *   There is no single class label when `k>1`; the “what’s present” information is the per-component enable masks (`meta["process"]["enabled"][key]`, `bool[B]`).
    *   Histograms are computed as per-component **enable rates** (marginals), not class counts.

Conceptually, `k=1` is a special case of k-hot selection, but it is useful to keep separate examples because:
*   training targets and losses differ (single-label classification vs multi-label set prediction),
*   the natural summary statistics differ (class histogram vs enable-rate histogram),
*   sampler interfaces differ (`component_id` vs `component_order`).

### Versioned benchmark contracts

When a downstream repo needs benchmark-comparable semantics, do not hard-code periodic bounds in the consumer. Use the versioned contract helpers in `aiono.benchmarks`.

The current canonical balanced basic-components contract is `aiono_basic_components/v1`:

*   baseline `sampling_frequency_hz = 500`;
*   `frequency_hz = "auto"` by default;
*   `sine` upper bound uses Nyquist;
*   `sawtooth` upper bound uses `sawtooth_min_points_per_period`;
*   `square` upper bound uses the shortest plateau implied by the configured `duty_cycle` range plus `square_min_points_in_shorter_plateau`.

Minimal resolver usage:

```python
from aiono import (
    AIONO_BASIC_COMPONENTS_BASELINE_SAMPLING_FREQUENCY_HZ,
    AionoBasicComponentsPeriodicConfig,
    resolve_aiono_basic_components_periodic_contract,
)

contract = resolve_aiono_basic_components_periodic_contract(
    seq_len=5000,
    sampling_frequency_hz=AIONO_BASIC_COMPONENTS_BASELINE_SAMPLING_FREQUENCY_HZ,
    config=AionoBasicComponentsPeriodicConfig.v1(),
)

sine_kwargs = contract.signal("sine").view_kwargs()
square_kwargs = contract.signal("square").view_kwargs()
manifest_fields = contract.manifest_fields()
```

`examples/06_basic_components.py` now uses this resolver and mirrors the canonical `aiono_basic_components/v1` benchmark semantics. The imbalanced variants in examples 07 and 08 are still useful research demos, but they are not the checked-in benchmark contract.

## Sampled Parameters in Meta

Most stochastic arguments use `SamplerLike`, meaning either a sampler object or a fixed scalar/0-d tensor normalized to a `ConstantSampler`.

Process-level sampled parameters that are not already present in outputs are stored under `LatentState.meta["samples"]`. This is a nested dictionary keyed by a process/node identifier (for example, `"TrendSeasonAnomalyProcess"` or `"EventTrainNode:events"`), with tensors for each sampled parameter.

For views, sampled parameters live in `Observation.meta["views"]`. Each view records sampler outputs under `samples` and sampler configuration under `spec` (legacy top-level keys remain). Large masks/noise are not stored; instead views expose helpers to regenerate them from seeds. For example, to re-create MissingnessView masks:

```python
miss_meta = observation.view_meta("MissingnessView")
masks = MissingnessView.sample_masks(
    miss_meta,
    shape=observation.x.shape,
    device=observation.x.device,
)
```

## Runtime Component Gating (Enabled Masks)

Many research datasets need **per-sample mixtures**: some samples contain 1 component, others contain 2–3 (trend + periodic + noise, etc.). A `ViewChain` / `nn.Sequential` is a static pipeline, so you cannot “remove” modules on a per-sample basis without building separate pipelines.

Aionoscope supports runtime per-sample gating via **enabled masks**:

*   **Process side**: write `state.meta["enabled"][key] = bool[B]` for each component key.
*   **View side**: component views accept `enabled_key=key` and gate their contribution using the corresponding `bool[B]` mask from process metadata (`Observation.meta["process"]` after the first view).

Why this exists:

*   **Single pipeline, many recipes**: chain all components once, then select which ones are active per sample.
*   **Reproducibility under gating**: `ViewChain` splits the RNG per view, so turning one component on/off does not change the random stream used by later views.
*   **Variable mixture complexity**: sample `EnableComponentsNode(num_enabled=...)` per sample to mix different k-hot sizes (easy → hard) within the same batch/stream.

For convenient mask sampling, use `EnableComponentsNode(component_keys=[...], num_enabled=...)`:

*   `num_enabled=int` → fixed k-hot size for the whole batch
*   `num_enabled=SamplerLike[int]` (e.g. `RandIntSampler(1, N + 1)`) → per-sample k-hot sizes within the same batch

See `examples/06_basic_components.py` for a minimal dataset using enabled masks.

For **imbalanced** single-component datasets (rare components), sample `component_id` with a non-uniform sampler (requires `num_enabled=1`):

```python
from aiono import CategoricalSampler, EnableComponentsNode

EnableComponentsNode(
    component_keys=["a", "b", "rare"],
    num_enabled=1,
    component_id=CategoricalSampler(probs=[1.0, 1.0, 0.02]),
)
```

See `examples/07_imbalanced_components.py` for a full working example.

For **imbalanced k-hot mixtures** (`num_enabled > 1`), provide a sampler that returns a per-sample
ordering (permutation) of component indices:

```python
from aiono import EnableComponentsNode, WeightedPermutationSampler

EnableComponentsNode(
    component_keys=["a", "b", "rare"],
    num_enabled=2,
    component_order=WeightedPermutationSampler(probs=[1.0, 1.0, 0.02]),
)
```

See `examples/08_imbalanced_mixtures.py` for a full working example.

## Multi-Event Rendering (Summing Over Events)

Event streams are composable on the process side (generate multiple event sources, then merge them into one `EventBatch`). `EventRenderView` exists to make those merged streams easy to materialize into dense samples:

*   **Input**: `LatentState.events` (an `EventBatch`) + a latent baseline signal.
*   **Output**: an additive single-channel signal `[B, 1, L]` where **all valid events** (`mask == True`) contribute and are **summed**.

This is useful for mixtures like “spike + gaussian bump + trend” where you want to keep the process as events (for labels and reproducibility), but still render a dense training signal.

## Process Graphs and Branching Examples

Process graphs allow non-linear composition, which is hard to express as a simple chain. Typical branching/merging use cases:

*   **Conditional regimes**: route different subgraphs based on a sampled class (e.g., steady vs ramping vs spiky).
*   **Parallel components**: build events, trend, and seasonality in separate branches and merge them.
*   **Optional effects**: apply anomalies or perturbations only for specific classes.
*   **Curriculum generators**: switch between single events, event trains, and mixed dynamics with a shared interface.

## Installation

To install the library, clone the repository and sync the local environment:

```bash
git clone <repository-url>
cd aionoscope
uv sync
```

## Simple ProcessGraph Example (Two Generators)

This example builds a small event process from two generator nodes and merges them into one stream.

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
pipeline = SynthPipeline(process=process, views=views)
batch = pipeline(batch_size=4, device=device)

events = batch["events"].x  # [B, E, 2+P]
```

## Quick Start: A Detailed Walk-through

Let's walk through the example from `examples/01_simple_pulse.py` to understand how to use the library.
`PulseTrainProcess` is a reusable wrapper around a richer process graph; this walkthrough uses it to demonstrate ECG-style rendering.

### Step 1: Define the Process

First, we define a `Process` that will generate our latent events. In this case, we use `PulseTrainProcess` to generate an ECG-like event stream.

```python
from aiono.processes.pulse_train import PulseTrainProcess

process = PulseTrainProcess(
    seq_len=1024,
    frequency_hz=1.2,
    sample_rate_hz=250.0,
    rhythm_classes=["regular", "irregular", "missed_beat"],
    shape_classes=["gaussian", "sharp_laplace", "biphasic_dog"],
    latent_mode="pqrst3",
    amplitude=2.0,
)
```

This process will generate events over a 1024-sample window at 250 Hz with a ~1.2 Hz pulse rate (~72 bpm). The pulses can have different rhythms and shapes, and the event types encode the QRS morphology.

### Step 2: Define the Views

Next, we define a set of `Views` to render events into latent components, then transform them into observed signals. We can create multiple views to simulate different observation conditions.

```python
import torch
from aiono.core.utils import utils_make_canonical_A0
from aiono.kernels.pqrst import make_pqrst_kernel_bank, pqrst_kernel_size
from aiono.views.ecg_leads import ECGLeadsView
from aiono.views.events import EventImpulseView, KernelConvView
from aiono.views.noise import GaussianNoiseView, BaselineWanderView
from aiono.views.sampling import SamplingAggregationView
from aiono.views.units import NormalizeView

spacing = (process.seq_len - 1) / (process.num_pulses + 1)
kernel_size = pqrst_kernel_size(spacing=spacing, support_sigma=6.0)
kernels = make_pqrst_kernel_bank(
    shape_names=process.shape_classes,
    spacing=spacing,
    kernel_size=kernel_size,
    device=torch.device("cpu"),
)
padding = kernel_size // 2

A0 = utils_make_canonical_A0(num_leads=8, num_latent=3)
views = {
    "clean": torch.nn.Sequential(
        EventImpulseView(seq_len=process.seq_len, amplitude_param="amplitude", rounding="nearest"),
        KernelConvView(kernels=kernels, padding=padding),
        ECGLeadsView(A0=A0, jitter_std=0.0, max_delay=0),
    ),
    "noisy": torch.nn.Sequential(
        EventImpulseView(seq_len=process.seq_len, amplitude_param="amplitude", rounding="nearest"),
        KernelConvView(kernels=kernels, padding=padding),
        ECGLeadsView(A0=A0, jitter_std=0.05, max_delay=3),
        GaussianNoiseView(noise_std=0.1),
        BaselineWanderView(amplitude_std=0.3, freq_min=0.05, freq_max=0.2),
    ),
    "normalized_and_resampled": torch.nn.Sequential(
        EventImpulseView(seq_len=process.seq_len, amplitude_param="amplitude", rounding="nearest"),
        KernelConvView(kernels=kernels, padding=padding),
        ECGLeadsView(A0=A0, jitter_std=0.05, max_delay=3),
        GaussianNoiseView(noise_std=0.1),
        BaselineWanderView(amplitude_std=0.3, freq_min=0.05, freq_max=0.2),
        NormalizeView(),
        SamplingAggregationView(mode="mean", window=4),
    ),
}
```

Here, we define three views:
*   `clean`: A clean view with 8 leads, no jitter, and no delay.
*   `noisy`: A noisy view with jitter, delay, additive noise, and baseline wander.
*   `normalized_and_resampled`: A view that is noisy, normalized, and resampled.

### Step 3: Create and Run the Pipeline

Now, we create a `SynthPipeline` with our process and views, move it to the desired device, and generate a batch of data.

```python
from aiono.core.pipeline import SynthPipeline

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rng = torch.Generator(device=device).manual_seed(1234)

pipeline = SynthPipeline(process=process, views=views)
pipeline.to(device)
batch = pipeline(batch_size=4, device=device, rng=rng)
```

### Step 4: Inspect the Output

The output `batch` is a dictionary where the keys are the names of the views. Each value is an `Observation` object.

```python
clean_signal = batch["clean"].x  # Shape: [4, 8, 1024]
noisy_signal = batch["noisy"].x  # Shape: [4, 8, 1024]
resampled_signal = batch["normalized_and_resampled"].x # Shape: [4, 8, 256]

# The labels are the same for all views
labels = batch["clean"].y
print(labels)
```

## Multivariate Contracts and Multi-Worker Replay (v2 Phase 0)

Phase 0 introduces multivariate availability contracts, active-row mixture packing, and deterministic multi-worker batch replay. Single-call `SynthPipeline(..., rng=fresh_generator)` preserves exact `aiono_basic_components/v1` bitwise parity (`tests/test_v1_golden_regression.py`), while `SynthBatchIterableDataset` intentionally switches to counter-based `(seed, epoch, global_batch_id)` seeding (a breaking stream-order change relative to v0.1 in exchange for worker-count invariance and DDP disjointness):

*   **`ChannelContract`**: Attach a `ChannelContract` via `state.data["channel_contract"]` (with `"channel_contract"` in `ProcessGraph.outputs`) containing `channel_mask`, `target_mask`, `known_future_mask`, `is_binary`, `obs_mask` (`True` = observed, `~obs_mask` = missing/NaN), `origin`, and `future_cutoff`. Do not mutate contract tensors in place.
*   **`ModelInput`**: Pass observations to models via `ModelInput.from_observation(obs, mask_unavailable=True, unavailable_fill="zero"|"nan")`, exposing only `x`, `contract`, `event_mask` (optional), `available_mask` (`bool[B, C, L]` for dense contracts), `has_origin_fitted_transform`, and `alignment_token` (optional opaque UUID). Rejects non-tensor `x`, contract subclasses, and `unavailable_fill="nan"` for non-float `x`; **unconditionally raises `ValueError` whenever `mask_unavailable=True` and `observation.contract is None`** (including empty-metadata v1 observations and contractless `EventStreamView` outputs; pass `mask_unavailable=False` explicitly to opt out, while keeping explicit diagnostics for `contract_dropped` — including standalone top-level metadata markers — `contract_omitted`, and `require_streaming=True`). Intersects availability with `torch.isfinite(x)` on floating-point tensors, fills unavailable positions (padded channels, `~obs_mask`, post-`origin` targets/past-only covariates, and post-`future_cutoff` known-future covariates) with `0.0` or `NaN`, and sanitizes `ModelInput.contract.obs_mask` to `available_mask`. Keep `Observation.x` and `Observation.contract` separately for supervision targets. Lean 4 causal firewall and fail-closed proofs live in [lean/Aiono/Causal/Contract.lean](lean/Aiono/Causal/Contract.lean) (`fromObservation_mask_none_fails`, `fromObservation_mask_noninterference`, `fromObservation_streaming_ok_firewall`, `grouped_noninterference`, `groupedStreaming_visible_lt_origin`, `targetEncodeCausalExpanding_noninterference`, `targetEncodeCausalExpandingStdOne_noninterference`, `permuteChannels_maskSignal`); intervention, sparse/dense parity, prefix parity, `CausalTimeWarpView`, dip bounds, and chunk-invariance proofs over exact `ℝ` live in [lean/Aiono/Causal/Interventions.lean](lean/Aiono/Causal/Interventions.lean) (see [ARCHITECTURE.md](ARCHITECTURE.md#formal-verification-lean-4) for exact-`ℝ` vs IEEE-754 `float64`/`float32` runtime caveats, simplified single-layer SCM scope, and `is_binary`-flip downstream transform caveats).
*   **`DenseLatentView`**: Use `DenseLatentView` at the head of a `ViewChain` to pass multivariate `[B, C, L]` latents straight through without summing channels. Views update `contract` explicitly (`MissingnessView` propagates `obs_mask` through 1-step hold; noise, additive trend/periodic, `UnitsPercentOfCapacityView`, narrow `ClippingView`, and `mean` `SamplingAggregationView` clear `is_binary` when applied; `NormalizeView` computes causal history-only statistics over `t < min(origin, future_cutoff)` — or forecast-only `scope="all_available"` — centers constant-history continuous channels to `0.0` by default (`center_constant_channels=True`), supports `use_arcsinh=True`, records `{loc, scale, use_arcsinh, scope}` in `meta["samples"]`, and skips padded/binary/missing entries; `ECGLeadsView` excludes padded/missing sources, shifts `future_cutoff`/`origin` for negative delays, and supports `causal_only=True`; `EventStreamView` and `EventImpulseView` emit `contract=None` with `contract_dropped=True` preserved across chains and standalone views (masked `ModelInput.from_observation(..., mask_unavailable=True)` unconditionally fails fast on any `contract=None` observation — including contractless `EventStreamView` — while retaining explicit diagnostics for `contract_dropped`/`contract_omitted`); `KernelConvView` rejects contracted inputs).
*   **`PackedMixtureNode`**: Runs each mixture family only on its `b_k > 0` active rows (supporting sampled or pre-planned `state.data[family_key]`, rejecting reuse of a `family_key` written by an earlier node), slices `meta["enabled"]` masks, validates `channel_contract` against `latent` and `total_len > history_len` on temporal outputs when `history_len > 0`, validates exact batch sizes on scatter, isolates per-family RNGs/labels/metadata, and records `family_counts`/`family_seeds` under `meta` (and `meta["packed_mixtures"][family_key]`).
*   **Multi-worker `SynthBatchIterableDataset`**: Accepts `epoch`, `rank`, `world_size`, and `start_batch_idx`. Seeds each batch strictly from `(seed, epoch, global_batch_id)` via `rng_derive_seed` and `SynthPipeline(..., batch_seed=...)`, partitioning `local_batch_idx` across DataLoader workers so `max_batches` is an absolute per-rank end index and worker counts (`0`, `2`, `4`) produce identical batch sets. Keep `world_size` fixed when resuming with `start_batch_idx` and update `dataset.epoch` explicitly before re-iterating for a new epoch. Batch provenance is recorded at `obs.meta["process"]["provenance"]`, and `SynthPipeline` records `obs.meta["process"]["pipeline_seed_mode"]` (`"v1_rng_split"` vs `"counter"`).

See `examples/12_multivariate_contract.py` (multi-worker `num_workers=2` with replay check) and matching notebook `examples/12_multivariate_contract.ipynb` (`num_workers=0` for Jupyter portability with replay check) for an end-to-end walkthrough.

## Tier-1 Online GPU Core (v2 Phase 1)

Phase 1 adds pure-PyTorch GPU generators emitting `[B, C, H + L]` signals (`H = history_len`), strictly causal multivariate coupling nodes, single-shot post-coupling cropping via `HistoryCropNode`, and observation artifact views that preserve Phase 0 `ChannelContract` rules:

*   **Parallel scans (`aiono.processes._scan`)**: `blelloch_affine_scan(a, b, y0=None, use_float64=False)` solves arbitrary time-varying affine recurrences `y_t = a_t y_{t-1} + b_t` (including negative, zero, and regime-switching `a_t`) in `ceil(log2(T))` vectorized steps with `autocast` disabled; `blelloch_lindley_scan(delta, y0=None)` solves `Q_t = max(0, Q_{t-1} + delta_t)`; `blelloch_reflected_affine_scan(a, b, y0=None)` solves `Q_t = max(0, a_t Q_{t-1} + b_t)` for `a_t >= 0`; `blelloch_clamped_affine_scan(a, b, lo, hi, y0=None)` (exported at `aiono` and `aiono.processes`, inference-only) solves `y_t = clamp(a_t y_{t-1} + b_t, min=lo_t, max=hi_t)` for arbitrary signed `a_t` (positive, zero, or negative) in `float64` with `autocast` disabled, failing fast on non-finite inputs, `lo > hi`, autograd-tracked inputs, or non-finite outputs (Lean-verified over exact `ℝ` in `lean/Aiono/Scan/Tropical.lean::ClampedAffineOp`; over IEEE-754 `float64`, well-conditioned/contractive slopes match closely, while sustained expanding slopes `|a_t| > 1` can lose precision to catastrophic cancellation before overflow — e.g. `a=2, b=-1, lo=0, hi=2, y0=1` at `t=53` — or overflow to `inf`/`NaN` at `t=1023`); `parallel_markov_chain` samples finite-state Markov chains in `ceil(log2(T))` associative steps (`uniform >= cdf`, counting thresholds less than or equal to `u_t`; exact real characterization in `lean/Aiono/Scan/Markov.lean::cdfStep_eq_iff`, noting `float32` CDF rounding can rarely create an interval for a trailing zero-probability state). All four L1 scan modules (`HillisSteele`, `Affine`, `Tropical`, `Markov`) live under `lean/Aiono/Scan/`.
*   **Root generators (`aiono.processes.gp`, `aiono.processes.stochastic`)**: Use `build_tier1_root_mixture(seq_len=L, history_len=H, channels=C)` to pack all 14 root families inside `PackedMixtureNode` so inactive rows do zero work. Scaling is analytical (Parseval / theoretical variance / template-only norm) with zero whole-window standardization.
*   **Couplings & cropping (`aiono.processes.coupling`)**: Compose `IdentityCouplingNode`, `LinearFactorCouplingNode` (`dominant`, `uniform`, `power_law`, `dipole`), `FunctionalCouplingNode`, `CausalLaggedSCMNode` (lag-bucketed `bmm`, prefix-`H` gating threshold and clamped variance stabilization; `causal_dag` stored strictly in `meta["process"]` — or `meta["process"]["packed_mixtures"][family_key]["family_meta"][name]` inside `PackedMixtureNode`), `CointegrationCouplingNode` (dedicated white innovations for exact I(1) trends + stationary Blelloch-OU spreads), or `RegimeCouplingNode` inside a second `PackedMixtureNode`, then crop once with `HistoryCropNode(history_len=H)`.
*   **Artifact views (`aiono.views.artifacts`)**: `CorrelatedDropoutView` (point, block, and correlated multi-channel outages updating `obs_mask`, defaulting to `fill_mode="nan"`), `PersistentSampleHoldView` (`cummax + gather` multi-step/mixed-rate hold, defaulting to `mark_held_observed=False` so upstream dropout masks stay visible; leaving v1 `MissingnessView` untouched), `DiscretizationView` (`uniform`, `fixed_quantile`, `causal_minmax` expanding `cummin`/`cummax`, dyadic step-wise strictly causal `causal_quantile`, `power_law` plus causal staircases/freezes/duty cycles; skips value quantization on declared `is_binary` channels and never flips `is_binary` to `True`), and `VariatePermutationView` (per-row channel permutation preserving canonical metadata and emitting `y["channel_roles"]` with `-1` sentinels).

Benchmark with `uv run python -m scripts.bench_phase1_tier1 --device cuda --batch-size 256 --channels 1 4 12 --lengths 512 2048 --history-len 64`. See `examples/13_tier1_gpu_multivariate.py` and matching notebook `examples/13_tier1_gpu_multivariate.ipynb` for a runnable end-to-end pipeline.

## Covariates, Causal Roles & Structural Interventions (v2 Phase 2)

Phase 2 adds pure-PyTorch GPU covariate drivers, 5 hidden causal roles, unified causal covariate effects, post-origin issued-vs-true forecast error (`ForecastSpec` configuration contract implemented by `CovariateForecastNode`), `FutureCutoffView`, serializable structural `do(channel)` interventions, and matched derangement null controls while preserving strict model-visible availability vs. hidden causal role separation:

*   **Structural interventions (`aiono.core.types`)**: Pass `interventions=(InterventionSpec(...),)` (modes: `zero`, `constant`, `scale`, `shift`, `replace_tensor` requiring finite values, `permute_batch`; JSON-serializable via `to_dict()` / `from_dict(..., device=...)`; `.to(device)` supported; no arbitrary Python callables) to `SynthPipeline`, `ProcessGraph` (failing fast on unmatched `node_name`), or `CurriculumProcess`. `t_start`/`t_end` are in the receiving node's coordinates (`[0, H + L)` inside `CovariateEffectsNode`). `PackedMixtureNode` slices 2-D `replace_tensor` specs and nested `_covariate_link_state` dicts across active rows, forwards `permute_batch` only to downstream non-packed nodes, and rejects `permute_batch` inside packed sub-batches. Specs are logged with `include_replacement=False` under `meta["process"]["interventions"]` and never enter `ModelInput`.
*   **Driver families & causal roles (`aiono.processes.covariates`)**:
    *   `CovariateDriversNode`: 9 vectorized GPU driver families (`step`, `gauss`, `piecewise`, `promo`, `price`, `schedule`, `setpoint`, `rare_precedent` with matched prevalence placed in visible `[H, origin)` when space permits, and recoverable `calendar` Fourier harmonics enforcing `period <= L / 2` with unit-amplitude Nyquist `period == 2`), explicit `is_binary` tags (`promo`, `schedule`, `rare_precedent`), analytical family scales, and authoritative process-owned `origin: int64[B]`.
    *   `LinkedDriversNode`: generates matched-marginal covariates across `genuine_driver`, `confounded_proxy`, `consequence` (**hard ban:** `known_future_mask=False`), `indirect_cause` (variance-preserving mix propagating parent `known_future`/`future_cutoff` bounds and clearing `exact_mask`), and `independent_decoy` (matched family, availability, rare-event frequency, and variance-preserving pseudo-indirect mix when forced onto an intermediate). Per-row `uncoupled_calendar_mask` logs uncoupled `calendar` channels explicitly as `independent_decoy`. Default role ordering is fixed for controlled diagnostics; permute covariate indices explicitly during pretraining if position invariance is required.
*   **Effects & ForecastSpec**: `CovariateEffectsNode` is fully vectorized over `[B, C_tgt, G, T]`, unifying `additive_shift`, `multiplicative_closure`, `capacity_clip`, area-normalized `rebound` (via batched `blelloch_affine_scan`), and `pairwise_gate` (per-row active partner selection), masking padded channels, using mechanism-neutral zeros for invalid anticipation/lag bounds, restricting `lead` anticipation strictly to `known_future_mask=True` within `future_cutoff`, validating `history_len` against the maximum summed causal lag path, and using analytical family scales (or safe prefix-`H` fallback `std > 0.1` else `1.0`). Non-`{0, 1}` interventions and confounders clear `is_binary` without inspecting future replacement values (`permute_batch` propagates donor flags per row); `do(target)` fails fast downstream of any upstream target-target coupling (including `CausalLaggedSCMNode`, `FunctionalCouplingNode`, `LinearFactorCouplingNode`, `RegimeCouplingNode`, `CointegrationCouplingNode`, `CointegrationRootNode`, and nested `PackedMixtureNode`s; pass `with_coupling=False` for direct `do(target)` experiments). Non-descendants remain bit-identical (`0.0` diff under `do(independent_decoy)`). `CovariateForecastNode` adds lead-growing AR(1) error + `gain`/`offset` post-origin strictly on continuous `known_future` covariates (resolving exact `schedule`/`price`/`setpoint`/`calendar` exemptions while excluding proxies, consequences, modified intermediates, and decoys paired with modified intermediates; failing fast if requested without driver-family metadata).
*   **FutureCutoffView & null controls**: `FutureCutoffView(p_future_cut=...)` (`aiono.views.artifacts`) truncates `contract.future_cutoff` and clears `contract.obs_mask` past the cutoff without altering `Observation.x`, ensuring `ModelInput.from_observation` zero-masks post-cutoff positions. `shuffle_covariates_matched(obs, rng=..., mode=..., min_shuffled_fraction=0.0)` (`aiono.core.controls`) uses batched fixed-point-free cyclic-shift derangements (`gcd(shift, size)` cycles, a 2-cycle when a stratum has size 2; zero per-stratum GPU syncs) for both `per_channel_independent` (origin-stratified so cutoffs/errors never cross `origin`) and `covariates_only_stratified` (within matched `(origin, channel_signature)` strata while preserving targets and `origin`; note variable random origins require larger batches or discrete/shared origins to avoid singleton strata).
*   **Convenience builder & example**: Use `build_tier1_covariate_pipeline(...)` or see `examples/14_covariates_and_interventions.py` and matching notebook `examples/14_covariates_and_interventions.ipynb`.

### H100 80GB Benchmark (`B=256`, `H=64`, PyTorch `2.9.1+cu128`, Nebius `aijob-e00de0vgafbwqdjqg0`)

Measured after the 3-seat review vectorization & batched derangement pass via `uv run python -m scripts.bench_phase2_covariates --device cuda --batch-size 256 --channels 4 12 --lengths 512 2048 --history-len 64 --warmup 5 --iters 20` on non-spot `NVIDIA H100 80GB HBM3` (`194/194` CUDA pytest passing):

| Operator | C=4 (1+3), L=512 | C=4 (1+3), L=2048 | C=12 (4+8), L=512 | C=12 (4+8), L=2048 |
| --- | ---: | ---: | ---: | ---: |
| `CovariateDriversNode` | 2.880 ms (24.2 MiB) | 2.942 ms (96.2 MiB) | 2.905 ms (96.5 MiB) | 3.507 ms (298.5 MiB) |
| `LinkedDriversNode` | 3.920 ms (24.9 MiB) | 3.917 ms (98.6 MiB) | 5.432 ms (99.3 MiB) | 6.222 ms (308.9 MiB) |
| `CovariateEffectsNode(factual)` | 3.287 ms (27.9 MiB) | 3.219 ms (111.1 MiB) | 3.277 ms (203.9 MiB) | 3.672 ms (686.1 MiB) |
| `CovariateEffectsNode(do_driver)` | 3.317 ms (28.5 MiB) | 3.351 ms (111.1 MiB) | 3.429 ms (203.4 MiB) | 3.794 ms (686.1 MiB) |
| `CovariateEffectsNode(32-edge)` | — | — | 3.169 ms (632.6 MiB) | 8.107 ms (2257.0 MiB) |
| `CovariateForecastNode` | 0.860 ms (25.8 MiB) | 0.961 ms (102.3 MiB) | 0.892 ms (93.7 MiB) | 1.350 ms (357.9 MiB) |
| `FutureCutoffView(p=0.5)` | 0.387 ms (10.3 MiB) | 0.359 ms (39.3 MiB) | 0.400 ms (40.0 MiB) | 0.413 ms (173.5 MiB) |
| `FullPhase2Pipeline+ModelInput` | 28.208 ms (36.8 MiB) | 29.226 ms (136.3 MiB) | 44.709 ms (236.5 MiB) | 47.949 ms (775.6 MiB) |
| `FullPhase2Pipeline+do(driver)` | 27.895 ms (38.1 MiB) | 29.315 ms (136.3 MiB) | 45.015 ms (236.5 MiB) | 47.383 ms (775.8 MiB) |
| `shuffle_covariates_matched(indep)` | 0.674 ms (11.3 MiB) | 0.526 ms (43.4 MiB) | 1.326 ms (74.7 MiB) | 0.927 ms (185.5 MiB) |

Speedups vs. initial `b42d3b0` H100 run (`aijob-e00edx487r3f7ccrgg`): `CovariateEffectsNode` at `C=12 (4+8)` improved **4.2×** (`13.737 → 3.277 ms` at `L=512`, `14.516 → 3.672 ms` at `L=2048`), `FullPhase2Pipeline+ModelInput` at `C=12` dropped **`54.89 → 44.71 ms`** (`L=512`) and **`57.58 → 47.95 ms`** (`L=2048`), and batched derangements kept `shuffle_covariates_matched(indep)` at **`0.53–1.33 ms`** (vs. `148.65 ms` pre-batching in `aijob-e00bys451f26rsjk7y`).

## Tier-2 Offline Shard Banks & 3-Stage Hybrid Pipeline (v2 Phase 3)

Phase 3 completes the Aionoscope v2 hybrid architecture: fast Tier-1 pure-PyTorch online GPU generation (~85% of dynamical diversity) paired with immutable Tier-2 offline shard banks (`aiono.offline` + optional `aiono[offline]`) mixed online via `PackedMixtureNode`:

*   **Built-in builders (zero extra deps)**:
    *   `build_chaotic_ode_bank(...)` (`aiono.offline.ode_bank`): vectorized `float64` RK4 across 10 ODE/DDE families with strictly disjoint default equation pools (`train`: `lorenz`, `chen`, `thomas`, `van_der_pol`, `lotka_volterra`, `thermal_rc`; `val`: `rossler`, `sir_epidemic`; `test`: `mackey_glass`, `hydro_reservoir`).
    *   `build_exact_gp_bank(...)` (`aiono.offline.gp_bank`, `generator_version="0.4.0"`): bounded-memory signature-batched `float64` structured algebra (grouping compatible trajectories by solver/expression bucket with kernel-relevant deduplication, chunked `rfft`/`irfft`, padded `bmm`, batched `cholesky_ex` preserving attempted `fft_len`, consolidated D2H staging, and early tiny-lengthscale/non-finite guards in `_jacobi_anger_weights`; linear marginal variance `t_norm^2 + 0.25`) plus adaptive Wood-Chan circulant embedding logging exact per-trajectory `clipped_spectral_mass` in `meta/clipped_spectral_mass.bin` (with dense `float64` Cholesky fallback when negative spectral mass exceeds `clip_tol` or a Fourier/harmonic budget is exceeded; `is_exact_bank` checks zero clipping/jitter/applied mass, not zero periodic Jacobi-Anger harmonic truncation error).
    *   CLI: `uv run python -m aiono.offline.build_shards --builder {ode,gp,synforecast,symbolic,dysts,fsm} --output-dir <dir> --split {train,val,test} ...`.
*   **Optional adapters (`aiono[offline]`)**: `SynForecastRustBuilder` supports both native `Nixtla/synforecast@8e13c9b7` (`backend_mode="auto"|"native"`) and caller-supplied shims (`backend_mode="shim"`), emitting verified `VARXTruth` metadata (`oracle_capability="verified_varx_v1"`) when recipes validate. `SymbolicASTBuilder` (`wwhenxuan/S2Generator@e3fc1397`, associative+commutative canonical AST deduplication, strict `saw_text=False`, and `eval_manifest_path` refused on `split="train"`), `DystsBuilder` (`GilpinLab/dysts`, Apache-2.0, unpinned), and `FSMBankBuilder` (`langotime/aionoscope-fsm`) remain lazy-imported protocol-shim adapters raising actionable `ImportError` hints when absent.
*   **Allowlist & staging (`aiono.offline.manifest`, `aiono.offline.staging`)**: Every bank seals shard and companion SHA-256 digests under `manifest_sha256`. Default `load_and_verify_manifest` / `ShardBankReader` refuse `val`, `test`, benchmark-tagged banks, and `saw_text=True` banks, and verify on-disk manifest digests even when given a cached manifest. `stage_shard_bank_to_local(src, dst, digest_addressed=True)` stages banks idempotently under `flock` to digest-addressed local NVMe directories, rejecting overlapping paths and unmanaged non-empty directories.
*   **3-stage decoupled execution (`aiono.datasets.hybrid`, `aiono.processes.shard_pool`)**:
    1. `HybridBatchPlanner` (pure CPU): deterministic global permutation across DDP ranks guaranteeing zero within-batch and zero cross-rank duplicate rows (verified by `plan_global_step`; `cross_rank_collisions=None` on unverified multi-rank `plan_batch` calls), exact unique/reuse accounting even for non-divisible bank sizes, and Blake2b `plan_digest`.
    2. `HybridShardPrefetchDataset` + `make_hybrid_dataloader(..., num_workers>0)`: spawned host-I/O-only workers (`multiprocessing_context="spawn"`, zero CUDA inside workers), coalesced ascending `os.pread` reads from raw float32 `.bin` shards, and main-thread page-locked pinning (`pin_memory=True`).
    3. `ShardPoolProcessNode`, `BalancedHybridRouter`, & `build_hybrid_multivariate_pipeline(..., balanced_offline_count=..., offline_banks=..., use_v2_roots=..., use_v2_couplings=..., with_calendar=..., permute_channels=...)`: verifies digests/allowlists/provenance shapes/`min_history_len`/finiteness on GPU, applies causal prefix-`H` normalization (`apply_prefix_h_normalization`; opt-out via `normalize_prefix_h=False`), propagates `preloaded_shards` cleanly through `Switch`, `Parallel`, `Scope`, `CurriculumProcess`, and `PackedMixtureNode`, mirrors provenance in `meta["process"]["shard_provenance"]` (`SAMPLES_PREFIX` applies to top-level `ProcessGraph` nodes), supports multi-bank routing alongside the 17-root `_build_v2_root_mixture` and 6-coupling (+ optional identity) `_build_v2_coupling_mixture` helpers plus calendar merge (`validate_calendar_timeline_bounds` checks joint `(freq, history_len, seq_len, start_year_range)` `int64`-ns feasibility at construction time), and invalidates `oracle_valid=False` on normalization, linear/nonlinear/cointegration/regime couplings, `CovariateEffectsNode`, `CovariateForecastNode`, and `FutureCutoffView`.
*   **Verification scripts**:
    *   Matched online-vs-offline artifact probe: `uv run python -m scripts.probe_online_offline_fingerprint --device cuda --num-samples 1024 --batch-size 128 --channels 4 --seq-len 256 --history-len 64 --num-workers 2`.
    *   3-regime hybrid benchmark (`online_only` vs `offline_only` vs `hybrid_50_50`): `uv run python -m scripts.bench_phase3_hybrid --device cuda --batch-size 256 --channels 4 12 --lengths 512 2048 --history-len 64 --num-workers 2 --run-fingerprint`.

See `examples/15_hybrid_online_offline.py` and matching notebook `examples/15_hybrid_online_offline.ipynb` for a complete runnable walkthrough.

### H100 80GB Hybrid Benchmark & Fingerprint Probe (`B=256`, `H=64`, PyTorch `2.9.1+cu128`, Nebius `aijob-e00xxk8wzeehphr9p1`)

Measured on non-spot `NVIDIA H100 80GB HBM3` at commit `c8c5d62` (`204/204` CUDA pytest passing) via `uv run python -m scripts.bench_phase3_hybrid --device cuda --batch-size 256 --channels 4 12 --lengths 512 2048 --history-len 64 --warmup 3 --iters 12 --num-workers 2 --bank-size 1024 --run-fingerprint` (post-review GP Wood–Chan fix, digest-addressed staging, `BalancedHybridRouter`, and `_consumed_preloaded_shards` optimization):

| Regime | B | C (+cov) | L | H | workers | mean ms | p50 ms | p95 ms | stall ms | H2D ms | GPU ev ms | Peak MiB | Dups | Cross-rank |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `online_only` | 256 | 4 (+2) | 512 | 64 | 0 | 44.263 | 44.499 | 45.833 | 0.000 | 0.000 | 44.209 | 122.5 | 0 | N/A (1r) |
| `offline_only` | 256 | 4 (+2) | 512 | 64 | 2 | 23.737 | 23.446 | 25.590 | 0.176 | 0.095 | 23.403 | 127.5 | 0 | N/A (1r) |
| `hybrid_50_50` | 256 | 4 (+2) | 512 | 64 | 2 | 42.896 | 43.151 | 44.783 | 0.199 | 0.073 | 42.560 | 124.5 | 0 | N/A (1r) |
| `online_only` | 256 | 4 (+2) | 2048 | 64 | 0 | 45.500 | 45.536 | 47.043 | 0.000 | 0.000 | 45.456 | 366.0 | 0 | N/A (1r) |
| `offline_only` | 256 | 4 (+2) | 2048 | 64 | 2 | 24.044 | 23.900 | 26.894 | 0.169 | 0.193 | 23.624 | 385.1 | 0 | N/A (1r) |
| `hybrid_50_50` | 256 | 4 (+2) | 2048 | 64 | 2 | 43.673 | 43.720 | 45.376 | 0.162 | 0.121 | 43.333 | 369.8 | 0 | N/A (1r) |
| `online_only` | 256 | 12 (+4) | 512 | 64 | 0 | 46.347 | 46.394 | 47.460 | 0.000 | 0.000 | 46.300 | 299.3 | 0 | N/A (1r) |
| `offline_only` | 256 | 12 (+4) | 512 | 64 | 2 | 26.103 | 26.179 | 26.950 | 0.180 | 0.168 | 25.697 | 314.3 | 0 | N/A (1r) |
| `hybrid_50_50` | 256 | 12 (+4) | 512 | 64 | 2 | 45.680 | 45.694 | 46.715 | 0.173 | 0.125 | 45.320 | 301.5 | 0 | N/A (1r) |
| `online_only` | 256 | 12 (+4) | 2048 | 64 | 0 | 49.196 | 49.260 | 50.966 | 0.000 | 0.000 | 49.160 | 1002.9 | 0 | N/A (1r) |
| `offline_only` | 256 | 12 (+4) | 2048 | 64 | 2 | 29.121 | 29.213 | 29.772 | 0.185 | 0.504 | 28.381 | 1058.5 | 0 | N/A (1r) |
| `hybrid_50_50` | 256 | 12 (+4) | 2048 | 64 | 2 | 50.276 | 49.544 | 53.887 | 0.199 | 0.276 | 49.748 | 1014.8 | 0 | N/A (1r) |

Notes: `offline_only` is **1.69–1.89× faster** than `online_only`, while `hybrid_50_50` tracks `online_only` closely because Tier-1's 14-family `PackedMixtureNode` is kernel-launch-bound even at `B/2`. All 98–110/512 non-PSD Wood–Chan GP rows (`pre_clip=0.311–0.353`) automatically fell back to exact dense `float64` Cholesky (`jitter=0.0`, `applied_clipped_spectral_mass=0.0`). Reuse counters over 15 steps on the 1,024-row bank: `offline_only` `unique=1024, reuse=2816`; `hybrid_50_50` `unique=1024, reuse=896`. The 9–104 MB banks were written and verified just before reading (so OS page cache likely assisted NVMe reads), and the H100 benchmark runs single-GPU (`world_size=1`; multi-rank DDP disjointness is verified in `tests/test_hybrid_shards.py`).

**Matched `RegimeOUNode` fingerprint probe (`N=1024/class`, `num_workers=2` spawn, 5 splits):**
*   Full-path exact round-trip max abs diff: **`3.81e-6`** (fp32 CPU-vs-CUDA reduction rounding).
*   Online vs. offline mean/std: **`-0.013 / 1.752`** vs. **`-0.004 / 1.758`**.
*   Linear AUROC: mean **`0.502`** (range `0.481–0.520`, split 0 95% CI `[0.455, 0.518]`).
*   MLP AUROC: mean **`0.495`** (range `0.481–0.504`, split 0 95% CI `[0.446, 0.517]`).
*   Positive control (`+10%` scale shift): linear AUROC **`0.651`**, MLP AUROC **`0.601`**.

## GPU Speedups & Super-Batch Pooling (v2 Phase 6A / Wave P1-A)

Phase 6A cuts GPU dispatch and synchronization overhead on v2 pipelines while keeping `tests/test_v1_golden_regression.py` and frozen `8d72ef0` RNG parity fixtures exact:

*   **Fast preset (`build_v2_fast_pipeline`)**: Defaults to `schedule_mode="deterministic_quota"`, `validate_branch_isolation=False`, `validate_intermediate_contracts=False`, `compute_provenance_digest=False`, `pack_kernels=False`, `pack_distributions=False`, `pack_families=False`, and `edge_chunk_size=None` (shares `_build_v2_pipeline_impl` with `build_v2_covariate_pipeline`; both v2 builders expose `multi_effect_prob` and `target_forecast_proxy_prob`). Trusted graph hops skip intermediate `ChannelContract` GPU invariant syncs when `validate_intermediate_contracts=False`, while `ModelInput.from_observation`, `to_grouped_forecast_batch`, and `extract_grouped_supervision` always validate invariants unconditionally. `PostCouplingRolePlanner` fails fast if attached to `CausalLaggedSCMNode(compute_provenance_digest=False)`. All `pack_*` options remain opt-in, backed by `_HostProbsCache` (initialized from the authoritative fp32 buffer so strict fp32 reload matches exactly; saving after `.bfloat16()` rounds the saved buffer) and non-persistent static buffers for strict legacy `state_dict` compatibility.
*   **Super-batch pooling (`SuperBatchPool` / `SynthBatchIterableDataset(..., pool_steps=...)`)**: Runs `pool_steps * B` once and yields sliced `B`-row `Observation`s via `Observation.slice_batch` (preserving contracts, `VariatePermutationView` permutations, `EventStreamView.mask`, `MissingnessView` mask replay metadata, recursive `packed_mixtures`, leaf-first `shard_provenance` `plan_digest`s, and synced `samples[node]["plan_digest"]`). Supports exact mid-pool resume (`start_batch_idx`), rank-local DDP indexing, and hybrid `BalancedHybridRouter(offline_fraction=...)` pre-sliced shards; rejects `CurriculumProcess`, `permute_batch`, and `num_workers > 1`. Note: with `clone_slices=False`, yielded slices are views of the super-batch, and batch-level view scalar draws (`block_length`, `gap_length`, `num_levels`, `outage_length`, `staircase_stride`, `freeze_length`) are shared across all slices of a pool.
*   **Edge chunking (`CovariateEffectsNode(edge_chunk_size=...)`)**: Chunks the `G` genuine-driver dimension to bound 4D `[B, C_tgt, g_c, T]` peak VRAM with full-`G` cross-chunk `pairwise_gate` partner lookup and single final clipping/masking. Duplicate `pairwise_gate` partners now accumulate `effective_edge_mask` via OR instead of overwriting with the last edge.

Benchmark command: `uv run python -m scripts.bench_phase6a_speedup --device cuda:0 --json-output bench_phase6a.json`. See `examples/17_v2_gpu_speedup_and_pooling.py` and matching notebook `examples/17_v2_gpu_speedup_and_pooling.ipynb`.

### Nebius H200 Spot & H100 Spot Benchmarks (v5 final, PyTorch `2.9.1+cu128`, CUDA `12.8`)

Both pools ran with `--preemptible --follows-spot-price` (`236/236` CUDA pytest passing, `0` failures, `repo_checks` and `examples.17` passing):
*   **H200 Spot (`NVIDIA H200`, 139.8 GiB):** `aijob-e00q46txnnmvyk7th9` (`aiono-p6a-v5-h200-spot-20261225-073212-2f0e16b`, `pytest_wall_s=44`, `bench_wall_s=41`)
*   **H100 Spot (`NVIDIA H100 80GB HBM3`, 79.18 GiB):** `aijob-e00xs5bd574zpmvchs` (`aiono-p6a-v5-h100-spot-20261225-073212-2f0e16b`, `pytest_wall_s=45`, `bench_wall_s=42`)

**Unpooled ablation (representative 6-shape subset of `B in {16, 32, 64, 256} × C in {4, 12} × L in {512, 2048}`; mean ms/batch; `baseline` = this branch with flags off, not a separate `8d72ef0` checkout):**

| Config (`B=256, C=12, L=512`) | H200 mean (p95) ms | H200 VRAM MiB | H100 mean (p95) ms | H100 VRAM MiB |
| --- | ---: | ---: | ---: | ---: |
| `baseline` (flags off) | 52.725 (54.232) | 316.1 | 53.042 (54.761) | 316.1 |
| `step1a_narrow_isolation` | 49.509 (51.714) | 316.1 | 49.612 (49.914) | 316.1 |
| `step1b_quota` *(default)* | **48.804** (50.635) | 316.1 | **48.817** (49.253) | 316.1 |
| `step2_pack_kernels` | 51.125 (52.972) | 316.1 | 50.803 (52.308) | 316.1 |
| `step2_pack_distributions` | 48.811 (49.554) | 316.1 | 49.725 (50.655) | 316.1 |
| `step2_pack_families` | 49.243 (49.789) | 317.1 | 49.955 (51.424) | 317.1 |
| `step2_pack_all` | 49.756 (50.395) | 317.1 | 49.850 (50.290) | 317.1 |

Other measured shapes (`baseline → step1b_quota` combined, mean ms/batch; quota-alone `step1a → step1b` delta in brackets):
*   `B=256, C=12, L=512`: quota alone `step1a → step1b` is `-1.4%` (H200) / `-1.6%` (H100) — most of the `-7.4%` / `-8.0%` combined gain comes from `validate_branch_isolation=False`.
*   `B=256, C=4, L=512`: H200 `45.711 → 42.872` (`-6.2%`, `[quota -0.5%]`), H100 `46.472 → 43.625` (`-6.1%`, `[quota -1.8%]`).
*   `B=64, C=12, L=2048`: H200 `51.205 → 50.035` (`-2.3%`, `[quota +2.0%]`), H100 `53.492 → 49.833` (`-6.8%`, `[quota -3.2%]`).
*   `B=64, C=12, L=512`: H200 `50.631 → 48.623` (`-4.0%`, `[quota -0.8%]`), H100 `50.856 → 48.982` (`-3.7%`, `[quota +0.3%]`).
*   `B=32, C=12, L=512`: H200 `47.191 → 48.144` (`+2.0%`, `[quota +4.4%]`), H100 `47.482 → 49.199` (`+3.6%`, `[quota +4.7%]`).
*   `B=16, C=12, L=512` *(small-`B` regression)*: H200 `40.450 → 47.817` (`+18.2%`, `[quota +21.9%]`), H100 `41.594 → 48.638` (`+16.9%`, `[quota +21.6%]`). Systematic apportionment spreads small batches over more active families than multinomial; use `schedule_mode="multinomial"` for small unpooled batches or pair with `SuperBatchPool`.

**`SuperBatchPool` (default `pack_*=False` flags; amortized ms/batch, refill `p50`/`p95` ms, peak VRAM):**

| Shape | `k` | H200 amort (refill p50/p95) ms | H200 series/s | H200 MiB | H100 amort (refill p50/p95) ms | H100 series/s | H100 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=256, C=12, L=512` | 4 | 16.503 (54.088 / 55.047) | 186,151 | 1167.8 | 17.129 (56.247 / 57.306) | 179,348 | 1167.8 |
| `B=256, C=12, L=512` | 6 | 12.748 (56.077 / 57.308) | 240,980 | 1756.5 | 13.039 (57.708 / 58.302) | 235,598 | 1756.5 |
| `B=256, C=12, L=512` | 8 | **10.997** (57.714 / 60.169) | **279,359** | 2297.1 | **11.409** (60.529 / 61.911) | **269,271** | 2297.1 |
| `B=64, C=12, L=2048` | 4 | 15.634 (53.690 / 54.559) | 49,123 | 1010.2 | 15.940 (54.618 / 55.410) | 48,181 | 1010.2 |
| `B=64, C=12, L=2048` | 6 | 12.057 (56.948 / 58.367) | 63,699 | 1479.2 | 12.092 (56.821 / 57.880) | 63,512 | 1479.2 |
| `B=64, C=12, L=2048` | 8 | **9.935** (57.569 / 58.739) | **77,306** | 1983.2 | **10.194** (59.271 / 60.490) | **75,340** | 1983.2 |

Speedups at `k=8` vs `baseline`: **`4.79×`** (H200) / **`4.65×`** (H100) at `B=256, C=12, L=512`, and **`5.15×`** (H200) / **`5.25×`** (H100) at `B=64, C=12, L=2048`. Refill steps remain `54–61 ms` at p50, and slice steps average `2.8–4.2 ms`.

**Edge chunking (`B=64, C_tgt=4, G=8, L=2048`) & hybrid balanced pool (`B=64, k=4, C=4, L=512`):**
*   `edge_chunk_size=None`: H200 `3.555 ms / 619.2 MiB`, H100 `3.629 ms / 619.2 MiB` (diff `0.0`).
*   `edge_chunk_size=4`: H200 `5.177 ms / 362.2 MiB` (`-41.5%` VRAM), H100 `5.292 ms / 362.2 MiB` (max diff `4.77e-7`).
*   `edge_chunk_size=2`: H200 `8.572 ms / 215.4 MiB` (`-65.2%` VRAM), H100 `8.788 ms / 215.4 MiB` (max diff `4.77e-7`).
*   Hybrid balanced pool (`pool_steps=4` vs unpooled `pool_steps=1`): H200 **`46.359 → 14.916 ms/batch`** (**`3.11×`**, refill `p50=50.252 / p95=50.832 ms`, slice `2.963 ms`, `150.5 MiB` vs `61.7 MiB` unpooled); H100 **`47.178 → 15.187 ms/batch`** (**`3.11×`**, refill `p50=50.953 / p95=51.157 ms`, slice `3.081 ms`, `150.5 MiB` vs `61.7 MiB` unpooled); exact replay `resume_max_abs_diff = 0.0` at starts `0`, `3`, and `5` across all views, labels, contracts, and `shard_provenance` `plan_digest`s (note `build_hybrid_multivariate_pipeline` omits `VariatePermutationView`, whose slicing is verified separately in `tests/test_phase6a_gpu_speedups.py`).

Benchmark limitations: arms ran sequentially with 10 timed steps (ablation) / 4 timed pools (pooling) / 2 timed pools (hybrid) and no confidence intervals, so differences of ~1–2% across `pack_*` flags are weak evidence; hybrid banks were small and freshly written (OS page-cache assisted).

## PTB-XL SCP Labels (ECGProcess)

`ECGProcess` emits ECG-like event streams labeled with the full PTB-XL SCP code set (71 labels). It produces `LatentState.events` and a multi-label `y["scp"]` (bool [B, 71]). The process meta includes `label_groups` to slice rhythm/diagnostic/form codes, so those heads stay slices over one target tensor rather than separate public label APIs.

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
rng = torch.Generator(device=device).manual_seed(1234)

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
    ),
}

pipeline = SynthPipeline(process=process, views=views).to(device)
batch = pipeline(batch_size=8, device=device, rng=rng)

scp = batch["clean"].y["scp"]  # [B, 71]
label_groups = batch["clean"].meta["process"]["label_groups"]
rhythm = scp[:, label_groups["rhythm"]]  # [B, 12]
```

## Creating Custom Components

### Custom Process

To create a custom process, you need to inherit from `aiono.processes.base.Process` and implement the `forward` method. The `forward` method should return a `LatentState` object.

### Custom View

To create a custom view, you need to inherit from `aiono.views.base.View` and implement the `forward` method. The `forward` method takes a `LatentState` or `Observation` as input and should return an `Observation` object.

## Library Architecture

For the stable design rules, rendering paths, and metadata contracts, see `ARCHITECTURE.md`. The package layout is:

*   `aiono.core`: Base types (`LatentState`, `Observation`) and pipeline logic.
*   `aiono.processes`: Latent generators (e.g., `PulseTrainProcess`, `TrendSeasonAnomalyProcess`).
*   `aiono.views`: Observation transforms (e.g., `ECGLeadsView`, `UnitsAbsoluteView`, `SamplingAggregationView`, `MissingnessView`).
*   `aiono.kernels`: Signal morphology kernels used by some processes.
*   `aiono.ptbxl`: SCP taxonomy helpers, phenotype tables, and label samplers.
*   `aiono.datasets`: Iterable datasets for online (`SynthBatchIterableDataset`, `SuperBatchPool`) and 3-stage hybrid (`HybridBatchPlanner`, `HybridShardPrefetchDataset`, `make_hybrid_dataloader`) `torch.utils.data.DataLoader` integration.
*   `aiono.offline`: Tier-2 offline shard bank manifests, NVMe staging, built-in PyTorch ODE/GP builders, optional lazy adapters (`aiono[offline]`), and `build_shards` CLI.
*   `examples/`: Top-level example scripts and notebooks.

## Phase 6B Usage: Clean-Room `ci-proto`-Compatible Pipeline, Calendar & Categorical Covariates

See `examples/18_v2_ciproto_adapter_and_calendar.py` (and matching `.ipynb`):

*   `build_v2_ciproto_compatible_pipeline(...)` combines `CalendarProfileNode` (`freq` in `("15min", "30min", "h", "2h", "6h", "D", "W", "ME", "QE")`), `VariableChannelCountNode`, optional target couplings, `LinkedDriversNode` with opt-in `"categorical"` drivers (`SUPPORTED_DRIVER_FAMILIES`; legacy 9-family `DEFAULT_DRIVER_FAMILIES` stays unchanged), `CalendarCovariateMergeNode`, `CovariateEffectsNode`, `HistoryCropNode`, `CovariateForecastNode`, optional `FutureCutoffView`, optional `TargetEncodeCategoricalView`, and optional `VariatePermutationView`. It deliberately omits `NormalizeView` so `to_grouped_forecast_batch` owns the single reversible `(loc, scale, use_arcsinh)` normalization.
*   Forecasting vs streaming:
    *   Forecasting: call `TargetEncodeCategoricalView(mode="history_only")` (or `"causal_expanding"`, or leave categoricals raw with `reject_raw_categorical=False`), then `ModelInput.from_observation(obs, unavailable_fill="nan")` -> `to_grouped_forecast_batch(..., norm_scope="history", use_arcsinh=True)`.
    *   Strict step-wise streaming: use `TargetEncodeCategoricalView(mode="causal_expanding")` (no `NormalizeView`, no active `known_future_mask`), validate via `ModelInput.from_observation(..., require_streaming=True)` (enforces `mask_unavailable=True`), and call `to_grouped_forecast_batch(..., streaming=True, norm_scope="none", binary_mode="declared")`.
*   Separate supervision: call `extract_grouped_supervision(raw_obs, grouped_batch)` (requires `ModelInput.from_observation(...)` so the opaque random UUID `alignment_token` is present; preserved across order-preserving views such as `TargetEncodeCategoricalView`, `FutureCutoffView`, `NormalizeView`, `ClippingView`, `DiscretizationView`, and `MissingnessView`, and invalidated by `VariatePermutationView`, `slice_batch`, and `SamplingAggregationView`; avoid mutating `ModelInput` coordinates via `dataclasses.replace(mi, x=...)`) to extract raw future targets, `loss_mask`, and scalar `num_valid_targets` (avoiding `0 / 0` NaNs when `origin == L` or all targets are missing).

This documentation provides a starting point for using Aionoscope. For more details on specific modules and their parameters, please refer to the in-code docstrings.


## Phase 6C Usage: Online Tier-1 Roots, Bit-Exact Causal Coupling, Safe Role Planning & Views

See `examples/19_v2_roots_coupling_and_views.py` (and matching `.ipynb`):

*   Opt-in extended roots: pass `kernels=EXTENDED_GP_KERNELS` / `compositional_prob` to `SpectralGPNode`, `frac_diff_prob` / `real_pole_prob` / `seasonal_ma_prob` to `FFTArmaNode`, `secondary_seasonal_period_range` / `multiplicative_prob` to `AdditiveETSNode`, and `modes=("polyrhythm", "am_fm")` to `NonSinusoidalWaveNode`.
*   Dedicated roots: `FluidQueueNode`, `IntermittentDemandNode`, `ForecastPFNNode`, `PerChannelRootMixtureNode` (use `schedule_mode="multinomial"` for unconditional row-wise i.i.d. draws; `"deterministic_quota"` gives balanced sampling with conditionally independent innovations), and `RootDirichletMixupNode`.
*   Bit-exact causal coupling & safe roles: compose `CausalKernelCouplingNode` (or upgraded `CausalLaggedSCMNode`) -> `PostCouplingRolePlanner` -> `HistoryCropNode`. `PostCouplingRolePlanner` must run **before** `HistoryCropNode` and emits full-width `y["channel_roles"]` with `COUPLED_COVARIATE_ROLE_ID = 6` (`-1` for targets/inactive).
*   Phase 6C views: `LeadingHistoryPadView` (`require_observed=True` with `min_history_len > 0` sets `firewall_has_origin_fitted_transform=True` so strict streaming rejects full-history suffix padding; `require_observed=False` remains streaming-safe), `CovariateDropoutView`, `PatchMaskingView` (note `scope="all"` reduces future supervision), `ObservationLinkView` (mints fresh `alignment_token`; extract supervision from post-link observations), `PrefixCensorAmpModView` (`floor_mode="causal_expanding"` is streaming-safe; `"origin_prefix"` sets `firewall_has_origin_fitted_transform=True`), `CausalTimeWarpView` (recursively strips `calendar_timeline`, mints fresh `alignment_token`, and defaults to `skip_rows_with_known_future=True`; setting `skip_rows_with_known_future=False` exposes earlier warped prefix values to upstream whole-channel `is_binary` flips from future-only interventions, and `GroupedForecastBatch(binary_mode="declared", norm_scope="history")` is similarly sensitive to `is_binary` changes), `RandomCausalFilterView`, and `DiscretizationView(duty_mode="jittered_periodic" | "markov_renewal")`.
*   Runtime semantics updated in Phase A1: `KernelConvView` flips kernels for forward-time convolution, `SamplingAggregationView` divides `process_meta["sample_rate_hz"]` by `stride`/`window`, `NormalizeView` uses `float64` max-abs pre-scaled statistics (scaled-coordinate division above `1e150`, rejecting complex/integer inputs, and preserving `float64` `meta["samples"]`), and `CointegrationCouplingNode` mixes contract flags in both modes and propagates missingness cumulatively through the OU spread scan when `preserve_residuals=True`.

## Phase 7A Usage: Sealed Companions, Structured Exact GP, 30-Family ODE & `VARXTruth` Oracle

See `examples/20_v2_offline_banks_and_varx_oracle.py` (and matching `.ipynb`):

*   **Structured exact GP bank (`build_exact_gp_bank`):** Pass `--max-fft-pad-factor` / `--max-fft-len` to `python -m aiono.offline.build_shards --builder gp`. Seals per-trajectory expressions and solver modes in `meta/kernel_expressions.json` (read via `ShardBankReader.read_companion_json("kernel_expressions")`) and records solver counts (`num_wood_chan`, `num_structured_wood_chan`, `num_structured_rank`, `num_periodic_fourier`, `num_cholesky_fallback`) in `manifest.extra`. `is_exact_bank` denotes zero circulant clipping, zero jitter, and zero applied mass (periodic terms still carry Jacobi-Anger harmonic truncation error). Linear kernels use marginal variance `t_norm^2 + 0.25` for `t_norm ∈ [-1, 1]`.
*   **Extended 30-family ODE bank (`build_chaotic_ode_bank`):** Pass `catalog="extended"` and optional `skew_prob` (`--catalog extended --skew-prob 0.3` in CLI) for the locked 21/5/4 equivalence-class-disjoint pool with deterministic CUDA-reproducible `fp64` RK4 and sealed `meta/skew_partner_family_ids.bin`. `catalog="default"` (10 families, `skew_prob=0.0`) remains bit-exact compatible.
*   **Native/shim `SynForecastRustBuilder` & `VARXTruth` oracle:** Pass `backend_mode="auto"|"native"|"shim"`, `n_workers`, and optional `varx_kwargs` (with `--family copula`, `--backend-mode`, `--n-workers` in CLI). On raw un-normalized shards with `oracle_capability="verified_varx_v1"`, select rows by global `row_id` via `select_varx_oracle_entry(reader.read_oracle_meta(), row_id)` and compute exact `float64` conditional-mean forecasts via `evaluate_varx_oracle_forecast(entry, raw_series, origin=..., horizon=...)` (validates recipe schema integrity, not whether a caller-supplied shim actually sampled the shard data from that DGP). Opaque legacy shim payloads carry `oracle_capability="opaque_shim"` / `oracle_verified=False` and are rejected by the evaluator.

## Phase 7B Usage: `O(L)` 3D Sparse Long-Range Precedent Pipeline (`L = 64k..1M`)

See `examples/21_v2_long_range_precedent_and_summary.py` (and Jupyter-safe matching `.ipynb`; `scripts/smoke_examples.py` imports and calls `run_demo()` directly):

*   **Generator & preset:** `build_v2_long_range_precedent_pipeline(seq_len=..., horizon=512, chunk_size=32768, permute_channels=True, p_future_cut=0.0)` returns an uncut `"clean"` view (`DenseLatentView -> [VariatePermutationView(share_across_views=True)]`) plus a separate `"cutoff"` view (`DenseLatentView -> FutureCutoffView -> [VariatePermutationView]`) when `p_future_cut > 0.0`, with zero `HistoryCropNode` and zero `NormalizeView`. Set `horizon=None` with `origin_frac_range` for random origins (keep an explicit shared `horizon` when running `shuffle_covariates_matched`). Note:
    *   `extra_hist_events_range` is a **requested** count capped per row by space available strictly before `primary_hist_start` (`max_fit = primary_hist_start // (width + eff_tail)`) so `d` stays log-uniform; infeasible `(k_min, k_max)` bounds fail fast at construction.
    *   `max_effect_tail` acts as a **floor** on the effective sparse decay tail (`eff_tail = min(seq_len, max(max_effect_tail, ceil(18 * decay_tau_range[1])))`).
    *   `dip_alpha_range[1]` is capped at `0.7` (matching the negative dip clamp `-0.7` so dips never silently saturate for factual or intervened inputs satisfying `0 ≤ u ≤ 1`; out-of-range interventions such as `u = 2.0` with `s = -1, alpha = 0.55` still clamp to multiplicative factor `0.3`).
    *   `meta["process"]["long_range_precedent"]` records pre-permutation canonical channel order (use `inv_perm` for observed-coordinate diagnostics) and canonical `effect_mode_names == SUPPORTED_LONG_RANGE_EFFECT_MODES` aligned with `effect_mode_ids` (plus `enabled_effect_modes`).
*   **Visible-coordinate interventions:** `InterventionSpec.t_start` / `t_end` are specified directly in visible `[0, seq_len)` coordinates. All 6 modes (`zero`, `constant`, `scale`, `shift`, `replace_tensor`, `permute_batch`) execute through the unified 3D chunked causal structural equation with `zero_run <= eff_tail` truncation matching the sparse factual path (and exact factual prefixes before the earliest active intervention timestamp). Empty `[t, t)` windows are validated and matched by `node_name`, then treated as no-ops (leaving `is_binary` and `intervened=False` intact). `do(target)` raises `ValueError`, and `permute_batch` is rejected inside `PackedMixtureNode` sub-batches and `SuperBatchPool(pool_steps > 1)` (pooled 2D `replace_tensor` specs must span the full `pool_steps * batch_size` dimension). Setting `contract_out_key=None` sets `contract_omitted=True` so masked `ModelInput.from_observation(...)` fails fast instead of exposing future targets.
*   **Memory guidance at `L = 1,048,576` (`1M`):**
    *   `LongRangePrecedentNode` keeps working buffers chunk-bounded (`[B, C, chunk_size]`, including per-chunk finiteness validation) while preallocating the `[B, C, L]` output tensor.
    *   Use `to_grouped_forecast_batch(..., norm_scope="none", use_arcsinh=False)` for trainer-owned scaling (keeps `bfloat16` intact and uses direct 3D indexing without full `[N_rows, L]` row copies; note `strict_avail` still allocates a `[B, C, L]` boolean mask).
    *   Full-window `norm_scope="history"` allocates multiple full-length `float64`/`int64` temporaries (and promotes `bfloat16` to `float32`), materially increasing peak VRAM per row.
    *   `extract_grouped_supervision` uses direct 3D indexing (`O(N_targets * horizon)`).
    *   `SuperBatchPool` retains `pool_steps * batch_size` full rows in memory; size `pool_steps` accordingly at `1M`.
*   **Benchmark command:** `uv run python -m scripts.bench_phase7b_long_range --seq-lens 65536 262144 1048576 --batch-size 4 --horizon 512 --chunk-size 32768`.

### Verified Dual Nebius Spot GPU Results (`4ef05ff`, `batch_size=4, C=6, horizon=512, chunk_size=32768`)

| Pool | Run ID | Job ID | CUDA `pytest` | `repo_checks` + `examples/21` (`8k / 65k / 1M bf16`) |
|---|---|---|---|---|
| **H200 Spot** (`gpu-h200-sxm`) | `aionoscope-p7b-r2-h200-4ef05ff` | `aijob-e00rccxfqc0dm9vn5r` | **350 passed / 1 skipped / 0 failed** (`80s`) | **PASS** (`7s`) |
| **H100 Spot** (`gpu-h100-sxm`) | `aionoscope-p7b-r2-h100-4ef05ff` | `aijob-e00tyg4a43p8ze58b6` | **350 passed / 1 skipped / 0 failed** (`81s`) | **PASS** (`7s`) |

*(Peak VRAM MiB below includes cached `Observation + ModelInput` baseline for isolated stages `S3`, `S4a`, and `S4b`.)*

| `L` | Dtype | GPU | `S1_node` | `S2_pipe+MI` | Base | `S3_grp8k+sup` | `S4a_full_none` | `S4b_full_hist` |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 65,536 | `float32` | H200 | `20.16 ms / 39.54 MiB` | `22.10 ms / 39.54 MiB` | `15.52 MiB` | `0.92 ms / 28.02 MiB` | `0.70 ms / 75.02 MiB` | `0.97 ms / 138.53 MiB` |
| 65,536 | `float32` | H100 | `20.30 ms / 39.54 MiB` | `21.92 ms / 39.54 MiB` | `15.52 MiB` | `0.94 ms / 28.02 MiB` | `0.74 ms / 75.02 MiB` | `1.03 ms / 138.53 MiB` |
| 65,536 | `bfloat16` | H200 | `20.03 ms / 37.54 MiB` | `22.13 ms / 37.54 MiB` | `10.52 MiB` | `0.92 ms / 20.52 MiB` | `0.57 ms / 67.52 MiB` | `0.99 ms / 136.53 MiB` |
| 65,536 | `bfloat16` | H100 | `20.57 ms / 37.54 MiB` | `23.29 ms / 37.54 MiB` | `10.52 MiB` | `0.93 ms / 20.52 MiB` | `0.60 ms / 67.52 MiB` | `1.05 ms / 136.53 MiB` |
| 262,144 | `float32` | H200 | `54.00 ms / 57.54 MiB` | `55.71 ms / 86.02 MiB` | `60.02 MiB` | `0.91 ms / 110.02 MiB` | `0.68 ms / 298.02 MiB` | `1.34 ms / 550.03 MiB` |
| 262,144 | `float32` | H100 | `54.93 ms / 57.54 MiB` | `56.23 ms / 86.02 MiB` | `60.02 MiB` | `0.95 ms / 110.02 MiB` | `0.77 ms / 298.02 MiB` | `1.58 ms / 550.03 MiB` |
| 262,144 | `bfloat16` | H200 | `54.13 ms / 45.54 MiB` | `54.95 ms / 56.02 MiB` | `36.02 MiB` | `0.94 ms / 74.02 MiB` | `0.64 ms / 262.02 MiB` | `1.34 ms / 538.03 MiB` |
| 262,144 | `bfloat16` | H100 | `54.75 ms / 45.54 MiB` | `55.79 ms / 56.02 MiB` | `36.02 MiB` | `0.99 ms / 74.02 MiB` | `0.73 ms / 262.02 MiB` | `1.59 ms / 538.03 MiB` |
| 1,048,576 | `float32` | H200 | `179.22 ms / 137.30 MiB` | `183.89 ms / 344.02 MiB` | `240.02 MiB` | `1.18 ms / 440.02 MiB` | `1.91 ms / 1,192.02 MiB` | `4.13 ms / 2,200.03 MiB` |
| 1,048,576 | `float32` | H100 | `181.89 ms / 137.30 MiB` | `184.86 ms / 344.02 MiB` | `240.02 MiB` | `1.27 ms / 440.02 MiB` | `2.27 ms / 1,192.02 MiB` | `5.10 ms / 2,200.03 MiB` |
| 1,048,576 | `bfloat16` | H200 | `180.24 ms / 89.30 MiB` | `179.17 ms / 224.02 MiB` | `144.02 MiB` | `1.10 ms / 296.02 MiB` | `1.77 ms / 1,048.02 MiB` | `4.07 ms / 2,152.03 MiB` |
| 1,048,576 | `bfloat16` | H100 | `182.81 ms / 89.30 MiB` | `185.11 ms / 224.02 MiB` | `144.02 MiB` | `1.20 ms / 296.02 MiB` | `2.07 ms / 1,048.02 MiB` | `4.98 ms / 2,152.03 MiB` |

## Phase S1 Usage: Spectrum-First Layer-1 Primitives & RF Channel Views

*   **Layer-1 scans & operators:**
    *   `blelloch_complex_affine_scan(a_re, a_im, b_re, b_im, y0_re=None, y0_im=None, *, use_float64=False)` and `resonator_pole_scan(radius, omega, x, *, output_mode="imag_allpole"|"real"|"complex", use_float64=True, min_denom=1e-12)` in `aiono/processes/_scan.py` (backed by `lean/Aiono/Scan/Affine.lean`; the `U` bound covers complex state `z_t`, while divided `imag_allpole` obeys `|y_t| <= U / delta` for `|r_t sin omega_t| >= delta > 0`).
    *   `PhaseModulatorOp` (`"single"`, `"harmonic_stack"`, `"carrier_grid"`) and `CausalLinearMemoryOp` (causal direct-feedthrough chunked `unfold + einsum`, cumulative `H_req = sum(L_i - 1)`) in `aiono/processes/spectral.py` (backed by `lean/Aiono/Spectral/RF.lean`).
*   **Pre-crop RF generation & post-crop views:**
    *   Compose `RFModulationNode -> [RFMultipathNode] -> HistoryCropNode(history_len=H, events_key="events") -> DenseLatentView -> RFChannelView(representation="iq") -> [ComplexPowerNormalizeView] -> [VariatePermutationView(block_size=2)]`, or `... -> IQToPassbandView(carrier_freq=..., bandwidth=...) -> RFChannelView(representation="passband")` for real passband (do not append `block_size=2` permutation to single-pair passband `C = 1`).
    *   Keep `H >= sum(L_i - 1)` across cascaded pulse-shaping and multipath FIR stages; `RFModulationNode`, `RFMultipathNode`, and `HistoryCropNode` fail fast if `H` is insufficient (including across `PackedMixtureNode`/`Parallel`/`Scope`/`Switch`). `RFMultipathNode` rejects post-crop execution.
    *   `RFModulationNode` draws `rf_noise_floor_std` first and independently (`tier1_params`, recursively gathered from `packed_mixtures` by `RFChannelView`), keeps `emit_labels=False` by default for `PackedMixtureNode` safety, emits semantic-neutral `EventBatch(type_names=["rf_burst"])`, marks `_has_disqualifying_role_meta = True` and `_rf_representation = "iq"`, and accepts `InterventionSpec(node_name=self.node_name, target_channel=emitter_idx, mode="zero"|"scale", t_start=H + visible_start)` (rejecting `node_name=None`).
    *   `RFChannelView` fails fast when `representation="passband"` receives complex impairment parameters or upstream `iq` inputs, calibrates its optional CW jammer to the noise floor (JNR), and logs desired-signal `realized_snr_db` separately from jammer-inclusive `realized_sinr_db` strictly retrospectively in `meta["samples"]`.
    *   `IQToPassbandView` checks `BW/2 < f_c < 0.5 - BW/2` against both declared `bandwidth` and upstream occupied spectrum (incl. CFO), collapses `ChannelContract` `2M -> M`, and mints a fresh `alignment_token`.
    *   `ComplexPowerNormalizeView` scales I/Q pairs equally with zero centering and a rotation-invariant `float64` magnitude validity criterion (full-window when no forecast origin is supplied), marks `firewall_has_origin_fitted_transform = True`, clears `is_binary`/`is_categorical`, and rejects upstream `VariatePermutationView` and `passband`. Use `norm_scope="none"` when passing raw stacked `iq` tensors into `GroupedForecastBatch`.

## Phase P2 Usage: Unified Preset Ladder & Diagnostic `probe_suite()`

See `examples/22_v2_presets_and_probe_suite.py` (and matching `.ipynb`):

*   **Presets (`aiono.presets`, exported from `aiono`):** Discover with `list_presets(category=None)`, inspect/hash configs with `get_preset_config(name, **overrides)` (`.to_dict()`, `.from_dict()`, `.fingerprint()`), build validated pipelines with `get_preset(name, **overrides)` or `build_preset(config)`, schedule homogeneous multi-length/multi-freq batches outside `SuperBatchPool` with `MultiStreamBatchSchedule` (`HYBRID_FORECAST_STAGES` / `HYBRID_STREAMING_STAGES`), and register Track B / custom presets cleanly via `register_preset(...)`.
*   **Diagnostic probes (`aiono.benchmarks.probe_suite`, exported from `aiono` & `aiono.benchmarks`):** Build lazily with `build_probe_suite(probes=..., include_grouped=..., include_long_range=..., include_spectral=...)`, score strictly on sanitized `ModelInput` / `GroupedForecastBatch` arms via `evaluate_probe(case, predict_fn)`, and evaluate verified `VARXTruth` shard banks via `eval_varx_oracle_probe(shard_dir, ...)`. All returned metadata and summaries set `"synthetic_in_distribution_only": True`.

## Phase S3 Usage: General Domain `SignalSCMNode`, `PFNEpisodeSampler` & Spectral Probes

See `examples/24_v2_signal_scm_pfn.py` (and matching `.ipynb`):

*   **Domain-agnostic general prior (`aiono.processes.signal_scm`, exported from `aiono` & `aiono.processes`):** Construct via `SignalSCMNode(...)` or `build_foundational_signal_scm_pipeline(...)` (presets: `foundational_signal_scm_streaming`, `foundational_signal_scm_forecast`). Sample immutable JSON-safe DAG recipes via `node.sample_recipe(recipe_seed=...)` and draw independent GPU realizations via `node.forward_from_recipe(recipe, ...)`. `AcousticChannelView` supports `noise_floor_meta_key="signal_scm_noise_floor_std"` to pair noise-floor-first AWGN and oversampled Parseval colored noise (preserving `representation="signal"` metadata). Complex CFO rotation requires stacked I/Q (`RFChannelView(representation="iq")`) and is evaluated via `carrier_phase_cfo_invariance`. Note that `signal_scm_nominal_snr_db` logs the analytic nominal scaling parameter applied to readout channels after DAG evaluation (not post-mixing empirical SNR).
*   **TabPFN-style episodic sampler (`aiono.datasets.pfn`, exported from `aiono` & `aiono.datasets`):** Build via `build_pfn_episode_sampler("foundational_pfn_in_context", seed=..., ...)` or `PFNEpisodeSampler(...)`. Each yielded frozen `PFNEpisode` exposes strictly allowlisted, zero-filled `context_inputs`, `query_inputs`, and `context_labels` (plus optional NaN-filled `grouped_context`/`grouped_query` when `include_grouped=True`), keeping `query_labels` and `episode_meta` strictly evaluator-only. Context and query shots are shuffled before applying the causal `ViewChain` once per split to eliminate class-conditional batch-scalar view shortcuts; when `permute_channels=True`, one episode-shared channel permutation aligns context and query while randomizing across episodes. Note: per-recipe `readout_snr_db` stays constant across shots of a class (wide `snr_db_range` can encode partial power information across classes).
*   **Spectral diagnostic probes (`aiono.benchmarks.probe_suite`):** Opt in via `include_spectral=True` or `probes=SPECTRAL_PROBE_NAMES` (default `build_probe_suite()` remains backward-compatible with the 10 core / 11 with long-range probes): `carrier_phase_cfo_invariance`, `emitter_intervention_sensitivity`, and `analytic_snr_degradation`.

## Phase S2 Usage: Harmonic Acoustic, Causal STFT, Reverb & Spectrum Eval Builders

See `examples/23_v2_spectrum_rf_and_acoustic.py` (and matching `.ipynb`; wired into `scripts/smoke_examples.py`):

*   **`PhaseModulatorOp` & `CausalLinearMemoryOp` updates (`aiono/processes/spectral.py`):** `PhaseModulatorOp(mode="harmonic_stack")` accepts shared `[H]` or batched `[..., H]` `harmonic_weights`. `CausalLinearMemoryOp(method="direct"|"fft")` keeps chunked direct FIR as default for strict bit-exact causality and adds optional zero-padded linear FFT using the tight `m = next_7_smooth(T + K - 1)` bound (`lean/Aiono/Spectral/RF.lean`).
*   **`HarmonicAcousticNode`:** Pure-GPU source-filter synthesis (`harmonic_formant`, `fricative_percussive`, `rotating_machinery`) with `f0(t)` note/glide/symmetric-vibrato contours (`f0_range[0] >= 1e-3`, causal `C^2` smootherstep startup/note/formant-drift transitions scaled to `8 / (1 - r_max)` without boundary-clamp kinks, and `C^2` smootherstep ADSR attack/decay/release envelopes; no lower vibrato half-cycle clipping), 5–16 harmonics with causal alias-safe counts derived solely from initial `f0_base` / `vib_depth` (and first-order AM/FM sideband margin `h * inst_f + f_fault <= 0.46` for `rotating_machinery`, capping `m_fm` strictly below `shaft_min - 1e-4` and `f_cap - shaft_max` so frequency clamping never distorts the modulation spectrum), ADSR `EventBatch` placed in shuffled slots inside `[history_len, history_len + seq_len - stage_delay - downstream_delay)` (`seq_len - stage_delay - downstream_delay >= 5 * num_events_range[1]` when `full_sustain=False`, `type_names=["acoustic_event"]`, `time_unit="samples"`), 2–3 parallel/cascade formant resonators (`num_formants_range[1] <= 3`) via `resonator_pole_scan(..., use_float64=True)` where tonal sources are pre-scaled causally per sample by quasi-stationary composite transfer power `_composite_resonator_inv_rms_tv` (using the exact discrete-time `cumsum` FM phase `-pi * k * m_fm / sin(pi * f_fault) * cos(u + phi_fm + pi * f_fault)` inside a statically sized 32–2048 point complex modulation FFT — derived from constructor bounds with zero future peek — for both `rotating_machinery` AM+FM sidebands and `harmonic_formant` vibrato with `[B, T]` `fm_mod_depth = base_contour * vib_depth`, `fault_freq = vib_rate`, and no AM; requires `vibrato_rate_range[1] < 0.5`; white-noise `fricative_percussive` uses initial-parameter Parseval quadrature over `|H_total(e^{j theta})|^2`, which is exact for stationary formants and may drift several dB for narrow cascading poles; requires `formant_freq_range` in `[0.03, 0.45]`, `r_min * sin_min > 1e-12` for `imag_allpole`, `r_max <= 0.95` cascade / `<= 0.98` parallel; for `topology="cascade"` with `full_sustain=False`, enforces slot length `>= ceil(12 / (1 - r_max))`; quasi-stationary pre-scaling is nominal power calibration — exact under stationary, orthogonal spectral-component assumptions — while phase-dependent interference between coinciding sidebands (e.g., commensurate `f0 = vib_rate`) can shift even full-cycle average power by a few dB, and extreme coincident 3-stage `r=0.95` cascades can still exhibit moderate transient overshoot [~8–10 dB] during finite ADSR notes, wide pitch glides, or windows shorter than `1 / vib_rate`, with much smaller error on the default `parallel` topology), topology-/output-mode-/frequency-aware burn-in check `H >= resonator_burnin_history(r_max, decay_tol, num_stages=..., topology=..., output_mode=..., freq_range=...)` (exact log-space `O(log H)` Negative Binomial tail incorporating `G_max(r, sin_min)` for time-varying `imag_allpole` denominator bounds and `sqrt(M)` coherent parallel accumulation, prior to external `inv_rms` scaling; double-pole fallback when `freq_range` is omitted; `full_sustain` tapers across `[0, H//2)` leaving `H/2` settle samples), noise-floor-first scaling (`acoustic_noise_floor_std`), `NaN`/`-1` inapplicable labels for `fricative_percussive`, and `emit_labels=False` default.
*   **`SpectrogramPatchNode`:** Synthesizes `tonal_tracks`, `linear_chirps`, `log_chirps`, `broadband_impulses`, `checkerboard_bands` (parity-anchored at `(f_start, b0)` so masks are never empty), and `spectral_notches` via explicit `irfft(..., norm="ortho")`, COLA periodic Hann windowing, coherent Nyquist sign preservation `(-1)^(f * hop_length)`, residue-wise squared-window normalization for incoherent overlap (pointwise unit variance even at `n_fft // hop_length == 2`), and `n_fft // hop_length` disjoint zero-atomic frame-start overlap-add slices onto `[f * hop, f * hop + n_fft)` (never `torch.istft(..., center=True)`). Enforces `H >= n_fft`, `n_fft % hop_length == 0`, `n_fft // hop_length >= 2`, frame-local Parseval energy scaling (un-notched template energy for `spectral_notches`), visible-window patch placement excluding trailing zero-Hann frames (`f * hop + 1 < total_len`), and actual-support / notch-aligned `EventBatch(type_names=["tf_patch"])`.
*   **`AcousticReverbNode`:** Pre-crop causal exponential RIR (exponent shifted to tap 1 and realized-tail L2-normalized so realized DRR matches `direct_to_reverb_db` even at high decay rates; reports `inf` DRR and preserves `is_binary`/`is_categorical` when `rir_len == 1, mic_fir_len == 0`) + optional Hann windowed-sinc microphone bandpass FIR (`design_bandpass_fir_fp64`), rejecting `representation="iq"` and post-crop execution, and enforcing summed history `H >= H_upstream + (rir_len - 1) + mic_tail`.
*   **`AcousticChannelView` (`aiono/views/channel.py`):** Post-crop noise-floor-first AWGN plus optional oversampled 7-smooth Parseval colored background noise (`next_7_smooth(max(2 * seq_len, 64))` + `parseval_unit_variance_irfft`, zero whole-window empirical `std()`), rejecting `representation="iq"` (including recursive `packed_mixtures` checks) and `EventStreamView`, always logging `realized_snr_db` strictly retrospectively in `meta["samples"]` whenever `seq_len > 0` (`inf`/`nan` for noise-free rows), and preserving `ChannelContract` / `SuperBatchPool` slicing.
*   **Eval pipeline builders (`aiono/processes/spectral.py`) & presets (`aiono/presets.py`):** `build_eval_rf_protocols_pipeline` (default `normalize=False` to preserve bit-exact counterfactual `do(emitter)` prefix parity; `with_passband_view=True` validates `ofdm_n_fft`, `samples_per_symbol_range`, and worst-case baseband occupied frequency upfront with `float32` margin and applies any CW jammer post-upconversion in `representation="passband"` inheriting upstream `rf_noise_floor_std`; note `views["passband"].meta["views"]` contains two `RFChannelView` entries when `jammer_prob > 0`, and the upstream stage's `realized_sinr_db` excludes the post-upconversion jammer), `build_eval_acoustic_formants_pipeline` (validates `formant_radius_range` and `formant_freq_range` before computing auto `history_len`), `build_eval_spectrogram_patterns_pipeline`, and unified `build_v2_spectrum_pipeline(domain=...)` keep I/Q homogeneous vs real passband/acoustic views strictly separate, forbid `EventStreamView`, and set `saw_text=False`. All three eval pipelines are registered in `aiono/presets.py` under `category="eval"` (`eval_rf_protocols`, `eval_acoustic_formants`, `eval_spectrogram_patterns`).
