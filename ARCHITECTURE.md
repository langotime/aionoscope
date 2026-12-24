# Aionoscope Architecture

This document records the stable design choices that define the current library shape. Use [docs/index.md](docs/index.md) for the repository map, [README.md](README.md) for onboarding, and [DOCUMENTATION.md](DOCUMENTATION.md) for runnable usage patterns and examples.

## Goals

*   Benchmark SSL and supervised models on synthetic time series.
*   Support a progression from isolated events/components to richer mixtures and curricula.
*   Keep latent content separate from observation nuisances.
*   Stay reproducible, GPU-friendly, and vectorized.

## Repository Operating Model

Stable repository rules:

*   `AGENTS.md` is the short table of contents for agents, not the full manual.
*   `docs/` is the repository-local system of record for planning workflow, design notes, catalogs, and repo hygiene.
*   `README.md`, `ARCHITECTURE.md`, and `DOCUMENTATION.md` remain the top-level public entry points with distinct roles.
*   `README.md` is human-facing onboarding; agents should update it when needed, but should not rely on it as a primary context source.
*   Plans live as GitHub issues driven by [docs/planning.md](docs/planning.md), not as checked-in execution-plan Markdown.
*   The standard validation command is `uv run python -m scripts.harness_validate --skip-profile`.
*   Stable generated docs belong under `docs/generated/`; transient validation artifacts belong under `.artifacts/validation/`.

## System Model

Aionoscope follows a one-way pipeline:

```text
Process -> LatentState -> ViewChain / named views -> Observation
```

Stable rules:

*   A `Process` owns latent truth, labels, and process metadata.
*   A `View` owns presentation: rendering, sensor mixing, units, sampling, missingness, and noise.
*   Labels are functions of process state, not of view parameters, unless a task explicitly documents label-dependent robustness testing.
*   Event streams and dense latent components are both first-class latent representations.

## Core Contracts

### `LatentState`

*   `centers`: event centers or an empty `[B, 0]` tensor when not used.
*   `latent`: optional dense latent components `[B, K, L]`.
*   `events`: optional `EventBatch`.
*   `y`: label dictionary.
*   `meta`: process metadata, seeds, and reproducibility payloads.
*   `contract`: optional `ChannelContract` carrying model-visible availability masks and cutoffs.

### `ChannelContract`

`ChannelContract` is an immutable dataclass validated in `__post_init__` (shapes, dtypes, shared device, subset/disjointness rules, and `[0, L]` index bounds):

*   `channel_mask`: `bool[B, C]` — valid vs. padded channels.
*   `target_mask`: `bool[B, C]` — prediction targets (subset of `channel_mask`).
*   `known_future_mask`: `bool[B, C]` — future-known covariates (subset of `channel_mask`, disjoint from `target_mask`).
*   `is_binary`: `bool[B, C]` — declared binary channels (never inferred from data values).
*   `obs_mask`: `bool[B, C, L]` — observed/finite mask; `True` denotes observed entries and `~obs_mask` denotes missing/NaN entries (distinct from future target masking).
*   `origin`: `int64[B]` — single forecast/intervention origin in `[0, L]`, sampled in the `Process` and shared across views.
*   `future_cutoff`: `int64[B, C]` — per-channel future availability cutoff in `[0, L]`.

Helpers: `replace(...)`, `slice_batch(indices)`, `validate_for_signal(signal, name=...)`, and `default_univariate(B, C, L, device)`.

### `ModelInput`

`ModelInput` is the strict allowlisted model-facing boundary with only two fields: `x` and `contract`. Construct it via `ModelInput.from_observation(obs)` so `y` and `meta` (hidden causal roles, DAG specs, PRH metadata, and provenance) cannot leak into model inputs.

### `EventBatch`

`EventBatch` is the canonical event representation:

*   `times`: `[B, E]`
*   `type_ids`: `[B, E]`
*   `params`: `[B, E, P]`
*   `mask`: `[B, E]`
*   `schema`: stable type and parameter names

Event types are not observation channels. Views decide how event types map to impulse trains, kernel inputs, or observed channels.

### `Observation`

*   `x`: observed representation `[B, C, L]`, or a packed event tensor for `EventStreamView`.
*   `y`: passthrough labels from the process.
*   `meta`: always preserves `process`; `ViewChain` adds ordered `views`; `SynthPipeline` adds `pipeline_seed`.
*   `contract`: optional `ChannelContract` propagated and updated through `Observation.with_updates(...)`.
*   `Observation.view_meta(view_name)` is the supported way to fetch one view's metadata entry.

## Execution Model

*   `SynthPipeline` runs the process once per batch and fans the same latent state out to named views, preserving `contract` via `Observation.with_updates(...)`.
*   `ProcessGraph` is the main latent execution model; allowed `outputs` are `{"latent", "events", "centers", "channel_contract"}`.
*   `ProcessChain` is linear sugar over `ProcessGraph`.
*   `Seq`, `Switch`, `Parallel`, `Scope`, and `PackedMixtureNode` are structural graph operators.
    *   `Switch` and `Parallel` register branch ops in `nn.ModuleDict` (keeping `self.cases` and `self.branches` mappings), isolate branch-local `meta` containers, reject overwriting existing parent `y` keys, and merge newly added `y` keys cleanly (`Switch` per-sample by mask; `Parallel`/`Scope` namespaced by prefix).
    *   `PackedMixtureNode` partitions rows by sampled or pre-planned `state.data[family_key]` (`int64[B]`) using `torch.bincount` + `torch.argsort`, executes each active family strictly on its `b_k > 0` rows with an independent counter-derived child RNG, validates `H + L` (`total_len > history_len` when `history_len > 0`), scatters dense tensors / `ChannelContract` / `EventBatch` back to `[B, ...]`, and records `family_counts` and `family_seeds` in `meta`.
*   Graph nodes communicate through explicit `state.data` and `state.y` writes. There is no separate dependency DSL.

### Pre-Window History (`H + L`) and Causality

*   Multivariate v2 root generators emit `H + L` samples (`H = history_len` covering burn-in, maximum summed DAG lags, and causal impulse support) and `PackedMixtureNode(..., history_len=H)` enforces `total_len > H` before coupling/cropping.
*   Reusable causality checks live in `tests/test_causality_harness.py` (`assert_causal_operator` and `assert_no_periodic_boundary_leak`).

RNG behavior is structural and deterministic:

*   `rng_derive_seed(*parts)` derives positive 63-bit seeds via length-delimited Blake2b with zero device syncs.
*   `rng_split` preserves the exact v1 `torch.randint` sequence (single batched `.tolist()` sync on CUDA); `rng_split_from_seed` provides the sync-free counter-seeded path for v2 multi-worker and `PackedMixtureNode` execution.
*   `SynthPipeline.forward` accepts either `rng` (fresh generator preserves exact v1 `rng_split` sequence; reusing an already-advanced generator draws a fresh replayable `batch_seed` via `rng_split_from_seed`) or explicit `batch_seed` (sync-free counter-based split, directly replayable via `batch_seed=obs.meta["pipeline_seed"]`).
*   `SynthBatchIterableDataset` derives each batch seed solely from `(seed, epoch, global_batch_id)` where `global_batch_id = rank + local_batch_idx * world_size`, partitions `local_batch_idx` across `get_worker_info()` so `max_batches` is per-rank and worker counts (`0`, `2`, `4`) yield identical batch sets, supports checkpoint resume via `start_batch_idx`, and records `(master_seed, epoch, global_batch_id, device_type, torch_version, batch_shape)` under `meta["process"]["provenance"]`.
*   `ViewChain` splits RNGs per view and validates `output.contract` against `output.x` after every view.
*   Process execution records `trace_seeds` in process metadata for reproducibility/debugging.

## Rendering Architecture

### Generic paths

*   Dense-first: the process emits `latent`, and views transform it into observed signals. Use `DenseLatentView` to pass multivariate `[B, C, L]` latents straight through without summing channels (whereas `views_extract_signal` sums `[B, K, L] -> [B, 1, L]` and fails fast if `K > 1` with a `ChannelContract`).
*   Event-first: the process emits `events`, and views decide whether to expose events or render them.

### Per-view `ChannelContract` transformation rules

*   `DenseLatentView`: preserves `LatentState.latent` `[B, C, L]` and `contract` verbatim.
*   `GaussianNoiseView` (and the other continuous additive noise views in `aiono.views.noise`): preserve `contract` while clearing `is_binary` on channels where continuous noise is applied (`noise_std > 0` / positive scale).
*   `MissingnessView`: leaves v1 `x` and non-cascading 1-step hold unchanged when `contract is None`; when `contract is not None`, sets `obs_mask = obs_mask & ~dropped_mask` (`dropout_mask & gap_mask`).
*   `NormalizeView`: preserves exact v1 behavior (`ValueError` on `std <= 0`) when `contract is None`; when `contract is not None`, computes mean/std strictly over `obs_mask` on `channel_mask & ~is_binary` channels and leaves padded, binary, empty, and zero-std channels untouched (without NaN propagation).
*   `ECGLeadsView`: supports `causal_only: bool = False` (default `False` preserves v1 bidirectional delays; `True` restricts delays to `[0, max_delay]`). When `contract` is present, remaps `K -> C`, clears source-specific `is_binary`, propagates `obs_mask` through nonzero mixing weights and delay gathers, and sets conservative lead-level `future_cutoff`.
*   `SamplingAggregationView`: for `downsample`, slices `obs_mask[:, :, ::stride]` and rescales `origin`/`future_cutoff` via `ceil(t / stride)` clamped to `[0, L']`; for `mean`/`max`, aggregates `obs_mask` via `.all(dim=-1)` and rescales cutoffs via `t // window`.
*   `EventStreamView` and `EventImpulseView`: explicitly emit `contract=None` (dense `[B, C, L]` masks do not apply to packed event tensors or event-type channels).
*   `UnitsAbsoluteView`, `UnitsPercentOfCapacityView`, `ClippingView`, `KernelConvView`, `EventRenderView`, and additive trend/periodic views preserve and validate `contract` via `with_updates(...)` / `views_extract_contract(...)`.

### Event-first building blocks

*   `EventStreamView` exposes packed event tensors for event-native tasks.
*   `EventImpulseView` converts `EventBatch` into per-type impulse trains.
*   `KernelConvView` maps impulse trains to dense components or directly to observed channels.
*   `EventRenderView` directly materializes a small set of additive event families into `[B, 1, L]`.

### ECG-style rendering

`ECGLeadsView` is the generic lead-mixing view for latent component tensors. Its public `A0` forms are:

*   static `[C, K]`
*   batched `[B, C, K]`
*   callable `A0(batch_size, generator, device) -> [B, C, K]`

Mixing jitter and delays are view-side nuisance parameters and therefore stay out of label definition.

### PTB-XL rendering

PTB-XL uses an event-first process plus a direct 12-lead renderer:

```text
ECGProcess -> EventImpulseView -> KernelConvView(make_ptbxl_kernel_bank) -> Observation([B, 12, L])
```

This path does not require `ECGLeadsView`. That is intentional: localization and phenotype effects stay process/kernel-driven rather than becoming label-conditioned sensor noise.

## Physical Units and Sampling

*   When time has physical meaning, public APIs should prefer `frequency_hz` plus `sample_rate_hz` over raw count parameters.
*   `PulseTrainProcess` follows this rule by deriving pulse count from frequency and duration.
*   `EventRenderView` also depends on `sample_rate_hz` in process metadata when event parameters are expressed in seconds.
*   Versioned benchmark semantics that depend on physical units live in `aiono.benchmarks`, not in downstream repos.
*   For the current `aiono_basic_components/v1` benchmark family, `sampling_frequency=500 Hz` is a baseline contract and `frequency_hz: auto` resolves from sequence length plus waveform-specific recoverability rules.
*   `SamplerLike` is the public parameter convention:
    *   scalars and 0-d tensors normalize to `ConstantSampler`
    *   sampler-backed parameters always sample with an explicit `torch.Generator`
*   Shape-affecting sampled parameters must be handled explicitly and fail fast when invalid.

## Metadata and Reproducibility

*   Process metadata stays under `LatentState.meta` and is exposed to observations as `meta["process"]`.
*   View provenance accumulates under `Observation.meta["views"]` as an ordered list.
*   Process-side sampled values that are not already present in outputs live under `meta["samples"]`, keyed by stable node/process identifiers.
*   View-side sampled values live in the corresponding view metadata entry under `samples` and `spec`.
*   Do not store full `[B, C, L]` noise tensors, missingness masks, or other large regenerated artifacts in metadata. Store small sampled values and seeds instead.
*   `meta` is for reproducibility and debugging, not model input.

## Component Mixture Architecture

*   `EnableComponentsNode` writes per-component `enabled` masks (`bool[B]`) into process metadata.
*   Component views consume those masks through `enabled_key`.
*   One static `ViewChain` can therefore generate:
    *   balanced single-component samples
    *   imbalanced single-component datasets via `component_id`
    *   variable-k mixtures via `num_enabled=SamplerLike[int]`
    *   imbalanced k-hot mixtures via `component_order`

This pattern exists to vary mixture complexity without branching the pipeline graph or building separate datasets per recipe.

## PTB-XL Architecture

*   `aiono.ptbxl.scp` packages the SCP taxonomy data and is the source of truth for code ordering and group membership.
*   The public PTB-XL target is one multi-label tensor, `y["scp"]`.
*   `meta["process"]["label_names"]["scp"]` stores the ordered code list.
*   `meta["process"]["label_groups"]` stores rhythm, diagnostic, and form index slices into that same tensor.
*   Rhythm, diagnostic, and form tasks are slices over one target space, not separate public label heads.
*   Phenotype mapping, timing changes, and lead localization belong in the process and PTB-XL kernel design, not in view noise or sensor-specific label hacks.

## Package Map

*   `aiono.core`: base types, RNG helpers, pipeline orchestration, samplers.
*   `aiono.benchmarks`: versioned benchmark contracts and shared resolvers for downstream benchmark consumers.
*   `aiono.processes`: latent generators, graph runtime, and process nodes.
*   `aiono.views`: observation-space renderers and distortions.
*   `aiono.kernels`: kernel banks for event-to-signal rendering.
*   `aiono.ptbxl`: SCP taxonomy helpers, phenotype tables, and label samplers.
*   `aiono.datasets`: iterable dataset wrappers.

## Extension Rules

*   Add a new `Process` when you are changing latent content, event structure, labels, or process-owned randomness.
*   Add a new `View` when you are changing observation space, sensor mixing, units, sampling, missingness, clipping, or noise.
*   Add or change code in `aiono.benchmarks` when a downstream benchmark needs a versioned semantic contract that multiple repos must share.
*   Keep labels as functions of latent process state only unless a benchmark explicitly documents label-dependent augmentation.
*   Prefer vectorized tensor code over Python loops across batch or time.
*   Preserve `meta["process"]`; let `ViewChain` own view provenance accumulation.
*   Document expected invariances and add shortcut checks for new tasks.
