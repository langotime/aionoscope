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

Helpers: `replace(...)`, `slice_batch(indices)`, `permute_channels(perm)`, `validate_for_signal(signal, name=...)`, and `default_univariate(B, C, L, device)`. Note: `ChannelContract` immutability is shallow (the frozen dataclass prevents field reassignment, while underlying tensors remain mutable storage references); do not mutate contract tensors in place.

### `ModelInput`

`ModelInput` is the strict allowlisted model-facing boundary with four fields: `x`, `contract`, `event_mask` (optional, for `EventStreamView`), and `available_mask` (optional `bool[B, C, L]` for dense contracts). Construct it via `ModelInput.from_observation(obs, mask_unavailable=True, unavailable_fill="zero"|"nan")` (which rejects non-tensor `x`, `ChannelContract` subclasses, and `unavailable_fill="nan"` for non-float `x`; excludes `y` and `meta`; intersects availability with `torch.isfinite(x)` on floating-point tensors; fills unavailable positions with `0.0` or `NaN`; and sanitizes `ModelInput.contract.obs_mask` to `available_mask` when `mask_unavailable=True`). Retain `Observation.x` and `Observation.contract` separately for supervision targets and `loss_mask`.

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
    *   `Switch` and `Parallel` register branch ops in `nn.ModuleDict` using prefixed internal keys (keeping `self.cases` and `self.branches` mappings), clone `y`/meta tensor leaves for branch isolation, reject overwriting/mutating existing parent `y` or colliding qualified keys, merge newly added `y` keys cleanly (`Switch` per-sample by mask, including `ChannelContract`; `Parallel`/`Scope` namespaced by prefix), and preserve newly added `label_names` / namespaced `enabled` metadata.
    *   `PackedMixtureNode` partitions rows by sampled or pre-planned `state.data[family_key]` (`int64[B]`) using `torch.bincount` + `torch.argsort`, rejects reusing a `family_key` already written by an earlier `PackedMixtureNode`, supports `schedule_mode="multinomial"` (default, exact v1 RNG draw order) or `"deterministic_quota"` (host-known systematic apportionment with zero-weight exclusion and permutation-backed row alignment via `_HostProbsCache`), slices `meta["enabled"]` masks along active rows, executes each active family strictly on its `b_k > 0` rows with an independent counter-derived child RNG, validates exact batch sizes on scatter, validates `channel_contract` against `latent`, checks `total_len > history_len` strictly on temporal outputs (`"latent"` / `"channel_contract"`), sets `meta["contract_omitted"] = True` whenever any family sets `contract_omitted` or emits `channel_contract` / `long_range_precedent` while `"channel_contract"` is omitted from `output_keys` (causing masked `ModelInput.from_observation(..., mask_unavailable=True)` to fail closed while `mask_unavailable=False` still succeeds), preserves nested `packed_mixtures` and `shard_provenance` relative to parent mappings, supports `validate_branch_isolation=False` (narrow recursive structural guards without full-tensor cloning, while still isolating parent data/labels including tuple-contained tensors), scatters dense tensors / `ChannelContract` / `EventBatch` back to `[B, ...]`, and records `family_counts` and `family_seeds` under `meta` (and `meta["packed_mixtures"][family_key]`).
*   Graph nodes communicate through explicit `state.data` and `state.y` writes. There is no separate dependency DSL.

### Phase 6A GPU Speedups & Super-Batch Pooling (Wave P1-A)

*   **`_HostProbsCache` & sync-free host seed derivation (`aiono.processes.graph`)**: All five probability-cached nodes (`PackedMixtureNode`, `SpectralGPNode`, `HeavyTailNode`, `CovariateDriversNode`, `LinkedDriversNode`) use a centralized pickle-safe, `_apply`-aware float64 host probability cache initialized from the authoritative fp32 buffer stored in `state_dict` so construction and strict fp32 reload produce identical quota counts. Pending mutations/reassignments are flushed before `_apply` transforms (preserving exact precision on live `.to()` / `.bfloat16()` / `.double()`), while subsequent edits of any dtype (including bf16 and inference tensors) refresh cleanly. Saving *after* casting to `.bfloat16()` writes rounded bf16 weights because no hidden state-dict key is added. Packed sub-family paths derive one-shot host seeds (`_rng_owned_by_graph` consumed on use and restored on both original and returned `meta` in `Seq.forward` and `ProcessGraph.forward`) **before** any device RNG draws; unpacked paths preserve exact `8d72ef0` RNG ordering and fp32 probability normalization.
*   **Opt-in packed sub-family routing (`pack_kernels`, `pack_distributions`, `pack_families`)**: Available on `SpectralGPNode`, `HeavyTailNode`, `CovariateDriversNode`, and `LinkedDriversNode` (default `False` based on H200/H100 Spot ablations). Non-persistent static helper buffers preserve strict legacy `state_dict` loading. Singleton `B=1` outputs clone expanded templates so returned metadata never aliases module buffers, and `CovariateEffectsNode` keeps static `[G]` index tensors in an internal device cache outside batch-sliced state.
*   **`CovariateEffectsNode(edge_chunk_size=...)`**: Optional `G`-dimension chunking bounds peak 4D `[B, C_tgt, g_c, T]` memory while keeping full-`G` cross-chunk `pairwise_gate` partner lookups and single final clipping/masking. Duplicate `pairwise_gate` partners accumulate `effective_edge_mask` via OR rather than overwriting with the last edge.
*   **`Observation.slice_batch` & `SuperBatchPool` (`aiono.core.types`, `aiono.datasets.pool`)**: `Observation.slice_batch(indices, clone_tensors=False)` slices `x`, `contract`, `y`, `EventStreamView.mask`, `VariatePermutationView.perm`/`inv_perm`, recursive `packed_mixtures` (rebasing `row_indices` into `[0, B_slice)` and refreshing top-level counts strictly from the owning last mixture key), and leaf-first `shard_provenance` (recomputing Blake2b `plan_digest` and syncing direct-process `samples[node]["plan_digest"]`). Batch-scalar keys (`_BATCH_SCALAR_SAMPLE_KEYS`) and static view tensors (`ECGLeadsView.A0`) are preserved un-sliced; stale aggregate summaries (`uncoupled_calendar_channels`, un-refreshed `family_counts`/`family_seeds`) move under `meta["pool"]`; and `MissingnessView` records `(slice_parent_batch_size, slice_row_indices, slice_parent_probs)` so `sample_masks` replays sliced observations even after downstream shape-changing views (when passed the pre-downsampling `(B_slice, C, L)` shape). `SuperBatchPool` generates `pool_steps * B` super-batches once and slices `B` rows per step via a non-retaining iterator (also wired into `SynthBatchIterableDataset(..., pool_steps=...)`), clearing pool references before the next refill and on truncated final pools, validating `epoch`/`rank`/`world_size`/`global_batch_id`/`batch_size` on `PrefetchedShardBatch`, supporting exact mid-pool `start_batch_idx` resume invariant to `max_batches` truncation, and rejecting `CurriculumProcess`, `permute_batch`, and `num_workers > 1` (when `pool_steps > 1`). Note: with `clone_slices=False`, yielded slices are views of the super-batch, and batch-level view scalar draws (e.g. `block_length`, `gap_length`, `num_levels`) are shared across slices of one pool.
*   **`build_v2_fast_pipeline(...)` (`aiono.processes.covariates`)**: Shares `_build_v2_pipeline_impl` with `build_v2_covariate_pipeline`, defaulting to `schedule_mode="deterministic_quota"`, `validate_branch_isolation=False`, `pack_kernels=False`, `pack_distributions=False`, `pack_families=False`, and `edge_chunk_size=None`. Configure `SuperBatchPool` separately to amortize dispatch/sync overhead.

### Pre-Window History (`H + L`) and Causality

*   Multivariate v2 root generators emit `H + L` samples (`H = history_len` covering burn-in, maximum summed DAG lags, and causal impulse support) and `PackedMixtureNode(..., history_len=H)` enforces `total_len > H` on `"latent"` and `"channel_contract"` before coupling/cropping.
*   `HistoryCropNode` (`aiono.processes.coupling`) performs the single post-coupling `H + L -> L` crop, slicing `ChannelContract.obs_mask` and shifting `origin`/`future_cutoff` consistently.
*   Reusable causality checks live in `tests/test_causality_harness.py` (`assert_causal_operator` with seeded non-constant future perturbations, origin sweeps, and NaN-aware equality; `assert_no_periodic_boundary_leak` with per-channel Pearson correlations and finiteness checks).

### Tier-1 Online GPU Core (Phase 1)

*   `aiono.processes._scan`: Clean-room Hillis-Steele inclusive parallel prefix scan (`blelloch_affine_scan`) solving time-varying `y_t = a_t y_{t-1} + b_t` in `ceil(log2(T))` vectorized steps (11 steps for `T = 2048`) with `torch.amp.autocast` disabled and optional `float64` accumulation (handling negative, zero, and regime-switching `a_t` without `exp/log`), plus `parallel_markov_chain` via associative composition of random transition maps.
*   `aiono.processes.gp` (`SpectralGPNode`): Oversampled 7-smooth cuFFT (`fft_len >= 2 * (H + L)`) covering RBF, Matérn (`nu in {0.5, 1.5, 2.5}`), exact harmonic Periodic (with `int64` `time_idx` and `float64` modular phase reduction), and float64-autocovariance Davies-Harte fGn/fBm (`H in [0.1, 0.9]`), normalized analytically via Parseval energy (zero whole-window standardization), plus optional mutually exclusive `lengthscale_frac_range` / `period_frac_range`.
*   `aiono.processes.stochastic`: Pure-PyTorch GPU root nodes compatible with `PackedMixtureNode`: `FFTArmaNode`, `TSINode` (`int64` `time_idx` + `float64` phase), `RegimeOUNode`, `GarchNode` (GARCH(1,1)/GJR-GARCH with `float64` scan), `StochasticVolNode` (Log-AR SV/EGARCH), `AdditiveETSNode` (fixed-period reshape or optional per-`(b, c)` `seasonal_period_range` via exact strided doubling scan: `O(B * C * T * log(T / m_min))` work, `O(B * C * T)` memory, `O(log(T / m_min))` depth), `JumpDiffusionNode` (Merton/Kou), `HeavyTailNode` (Student-t, Lévy α-stable, Pareto, Gamma, Poisson, NegBin, intermittent), `StepChangepointNode`, `SpikeEventNode` (clean-room, no global `robust_normalize`), `NonSinusoidalWaveNode` (`int64` `time_idx` + `float64` phase across carrier & modulator), `CounterResetNode`, and `AnalyticMorphPulseNode` (causal grouped `conv1d` with randomized 3–5 Gaussian templates), plus `build_tier1_root_mixture(...)`.
*   `aiono.processes.coupling`: Causal multivariate coupling and width nodes (`C = 1` / `V_b <= 1` pass-through, strict per-row i.i.d. independence): `VariableChannelCountNode` (placed once after online/offline routing and before coupling, keeping `>= 1` active target and invalidating oracle when dropping channels), `IdentityCouplingNode`, `LinearFactorCouplingNode` (`dominant`, `uniform`, `power_law`, `dipole` with `_random_active_orthogonal_square` for non-contiguous masks, `sqrt(V_b)` scaling, and `column_norms` on `dipole`), `FunctionalCouplingNode` (true shared-source `n_src = min(2, V_b - 1)` nonlinear maps including `quantize`, causal integer lags, prefix-`H` scaling, lag-shifted `obs_mask`, and optional shared Student-t tail shocks), `CausalLaggedSCMNode` (2–3 hop DAG over active ordinal ranks `0..V_b-1` guaranteeing `>= 1` active edge for `V_b >= 2`), `CointegrationRootNode` (opt-in joint I(1)+OU root family), `CointegrationCouplingNode` (per-row `effective_rank = min(rank, V_b - 1)` and opt-in `preserve_residuals=True` using causally differenced prefix-`H`-scaled residuals + upstream `obs_mask` propagation), `RegimeCouplingNode` (`mat0` masked before row-norm, `mat1` via `_random_active_orthogonal_square`), and `HistoryCropNode`.
*   `aiono.views.artifacts`: `CorrelatedDropoutView` (point, block, and correlated multi-channel outages updating `obs_mask`, defaulting to `fill_mode="nan"`), `PersistentSampleHoldView` (vectorized `cummax + gather` multi-step and mixed-rate forward-fill, leaving v1 `MissingnessView` untouched), `DiscretizationView` (`uniform`, `fixed_quantile`, `causal_minmax`, dyadic step-wise strictly causal `causal_quantile` working at `origin == seq_len`, `power_law` plus causal staircases, freezes, and duty cycles; **never** flips `contract.is_binary` to `True`), `FutureCutoffView` (`p_future_cut` randomly truncating `known_future` `contract.future_cutoff` and `contract.obs_mask` past `origin` without mutating `Observation.x`), and `VariatePermutationView` (per-row `x_out[b, i] = x[b, perm[b, i]]`, optional shared permutation across views via process seed, permuting `contract` and emitting full-width `y["channel_roles"]` with `-1` sentinel while keeping canonical process metadata untouched).

### Covariates, Causal Roles & Structural Interventions (Phase 2)

*   `InterventionSpec` (`aiono.core.types`): frozen (`eq=False`, tensor-safe `__eq__`), JSON-serializable structural `do(channel)` descriptor (`zero`, `constant`, `scale`, `shift`, `replace_tensor` requiring finite values, `permute_batch`; forbids arbitrary Python callables) with `to_dict`, `from_dict(..., device=...)`, `to(device)`, and `apply_channel_intervention`. `t_start`/`t_end` operate in the receiving node's coordinates (`[0, H + L)` for `CovariateEffectsNode`). Optional keyword-only `interventions: InterventionSet | None = None` propagates cleanly through `SynthPipeline`, `ProcessGraph` (failing fast on unmatched `node_name`), `CurriculumProcess`, `ProcessState`, `Seq`, `Switch`, `Parallel`, `Scope`, and `PackedMixtureNode` (which slices 2-D `replace_tensor` specs and nested `_covariate_link_state` dicts across active sub-batches, forwards `permute_batch` only to downstream non-packed nodes, rejects `permute_batch` inside packed sub-batches, and preserves Phase 2 provenance keys). Serialized specs (with `include_replacement=False`) are recorded under `meta["process"]["interventions"]` and never enter `ModelInput`.
*   `aiono.processes.covariates`:
    *   `CovariateDriversNode`: pure-PyTorch GPU drivers on `[B, C_cov, H + L]` covering all 9 families (`step`, `gauss`, `piecewise`, `promo`, `price`, `schedule`, `setpoint`, `rare_precedent` with matched prevalence placed in visible `[H, origin)` when space permits, and recoverable `calendar` Fourier harmonics enforcing `period <= L / 2` with unit-amplitude Nyquist `period == 2`), emitting explicit `is_binary`, analytical family scales, and authoritative process-owned `origin: int64[B]` (preserving explicit upstream non-placeholder origins).
    *   `LinkedDriversNode`: emits matched-marginal covariates across all 5 hidden causal roles (`genuine_driver`, `confounded_proxy`, `consequence`, `indirect_cause`, `independent_decoy`). **Hard ban:** `consequence` channels never receive `known_future_mask=True`. Indirect edges use variance-preserving mixing, clear `exact_mask`, propagate `known_future_mask` and `future_cutoff` constraints from parents to intermediates so past-only indirect causes never leak future values through anticipation leads, and pair decoys preferentially with non-intermediate drivers (or add an independent matched pseudo-indirect term when forced onto an intermediate). Hidden roles, effective edges (including `pairwise_gate` partners), lags/leads, confounders, per-row `uncoupled_calendar_mask`, and matched decoy pairs live strictly in `meta["process"]["covariate_roles"]` / `state.y` / internal `state.data` and never enter `ChannelContract` or `ModelInput`.
    *   `CovariateEffectsNode`: fully vectorized `[B, C_tgt, G, T]` causal covariate-to-target operator (`additive_shift`, `multiplicative_closure`, `capacity_clip`, area-normalized `rebound` via batched `blelloch_affine_scan`, `pairwise_gate` with per-row active partner selection), masking padded channels out of structural equations, using mechanism-neutral zeros for invalid anticipation/lag bounds, restricting `lead` strictly to `known_future_mask=True` within `future_cutoff`, validating `history_len` against the maximum summed causal lag path, using analytical family scales (or safe prefix-`H` fallback `std > 0.1` else `1.0`, never `1e-4`), and freezing factual statistics under interventions. Unconditionally consumes RNG, updates `is_binary` without inspecting future replacement tensors (propagating donor flags per row on `permute_batch`), fails fast on `do(target)` downstream of any upstream target-target coupling (including `CausalLaggedSCMNode`, `FunctionalCouplingNode`, `LinearFactorCouplingNode`, `RegimeCouplingNode`, `CointegrationCouplingNode`, `CointegrationRootNode`, and nested `PackedMixtureNode`s), and preserves non-descendants bit-identically (`0.0` diff under `do(independent_decoy)`).
    *   `CovariateForecastNode` (configuration contract referred to as `ForecastSpec`): leaves targets driven by true latent covariates, pre-origin history (`t < origin`), declared `is_binary=True` channels, and exact families (`schedule`, `price`, `setpoint`, `calendar` — excluding `confounded_proxy`, `consequence`, indirectly modified intermediates, and decoys paired with modified intermediates; resolved across combined, standalone, and packed paths, failing fast if requested without driver-family metadata) bit-identical; adds lead-growing AR(1) error (via `blelloch_affine_scan`) plus calibration bias (`gain`, `offset`) post-origin on continuous `known_future` covariates and logs parameters strictly in `meta["process"]["covariate_forecast"]`.
    *   `build_tier1_covariate_pipeline(...)`: convenience builder composing Tier-1 roots, optional `VariableChannelCountNode`, optional couplings, `LinkedDriversNode`, `CovariateEffectsNode`, `HistoryCropNode`, `CovariateForecastNode`, `DenseLatentView`, and optional `FutureCutoffView`.
    *   `build_v2_covariate_pipeline(...)`: v2 preset defaulting to 6 covariates (2 `genuine_driver`s), variable active width, shared-source `FunctionalCouplingNode`, root-preserving `CointegrationCouplingNode`, and shared `VariatePermutationView` across `clean`/`cutoff` views.
*   `shuffle_covariates_matched` (`aiono.core.controls`): matched fixed-point-free derangement null controls (batched single-upload host-to-device permutation tables with zero per-stratum syncs) automatically inverting a single `VariatePermutationView` to shuffle in canonical coordinates and re-permuting afterward, supporting `per_channel_independent` (origin-stratified) and `covariates_only_stratified` (within matched `(origin, channel_signature)` strata while preserving targets and `origin`; fails fast if stacked permutations, no covariates, no stratum has size `>= 2`, or below optional `min_shuffled_fraction`).

### Tier-2 Offline Shard Banks & 3-Stage Hybrid Pipeline (Phase 3)

Aionoscope v2 executes ~85% of dynamical diversity online on GPU (Tier-1) and isolates heavy sequential / stiff-ODE / dense-GP / symbolic / count families into immutable offline shard banks mixed online inside `SynthPipeline` via a strictly decoupled 3-stage architecture:

1.  **Stage 1 — `HybridBatchPlanner` (`aiono.datasets.hybrid`, pure CPU):** deterministic function of `(master_seed, epoch, global_batch_id, world_size, rank)`. Generates a global epoch/cycle permutation partitioned cleanly across `world_size` DDP ranks (`global_batches_per_cycle = N // (batch_size * world_size)`, `rank_batches_per_cycle = global_batches_per_cycle * world_size`), guaranteeing **zero within-batch and zero cross-rank duplicate rows** for `SIGReg` / `mmse_lw` losses while keeping jointly generated multivariate channels together. Records `unique_trajectories_seen`, `reuse_count`, `within_batch_duplicates`, `cross_rank_collisions`, and a Blake2b `plan_digest` over `(manifest_sha256, node_path, row_ids, crop_offsets)`.
2.  **Stage 2 — `HybridShardPrefetchDataset` + `make_hybrid_dataloader` (`aiono.datasets.hybrid`, spawned host I/O only):** stages immutable banks idempotently from shared storage to digest-addressed local NVMe directories once (`stage_shard_bank_to_local(..., digest_addressed=True)` serialized with sibling `flock`, rejecting overlapping paths and unmanaged non-empty dirs, with single SHA-256 verification), reads ascending coalesced `os.pread` chunks from raw contiguous little-endian `float32` `.bin` shards (zero extra core dependencies; optional `.npy` read/write under `aiono[offline]`), and runs strictly with `multiprocessing_context="spawn"` and ZERO CUDA calls inside workers. Page-locked host pinning (`PrefetchedShardBatch.pin_memory()`) occurs solely in the main process's pin-memory thread. Provenance index tensors stay on CPU so `plan_digest` and shape/bounds verification incur zero GPU syncs. `ShardBankReader` always verifies that the on-disk manifest matches any supplied `manifest` digest.
3.  **Stage 3 — `ShardPoolProcessNode` & `BalancedHybridRouter` (`aiono.processes.shard_pool`, main rank GPU):** receives `preloaded_shards` propagated through `SynthPipeline.forward`, `ProcessGraph.forward` (validating CPU `plan_digest`s and provenance lengths upfront), `CurriculumProcess.forward` (propagating `has_oracle`/`oracle_valid`), `ProcessState`, `Seq`, `Switch` (skipping non-tensor `SAMPLES_PREFIX` leaves from tensor-masked merge), `Parallel` (single conservative post-loop oracle merge), `Scope` (propagating `_consumed_preloaded_shards`), and `PackedMixtureNode` (which slices full-batch shards across active rows, passes pre-sliced shards directly to matching `family_name == node_path` families using `BalancedHybridRouter` for zero-waste `50/50` hybrid runs, fails fast if `active_count` mismatches a pre-sliced shard, and marks consumed keys so downstream `PackedMixtureNode`s skip redundant slicing). Validates `manifest_sha256` (when pinned), `plan_digest`, `min_history_len`, pretraining allowlists, shape `[B, C_off, H + L]`, canonicalized device (`_resolve_device`), and finiteness; applies causal prefix-`H` normalization (`apply_prefix_h_normalization`, relative floor `max(1e-6, 1e-4 * prefix_max_abs)`; opt-out via `normalize_prefix_h=False`); writes `SAMPLES_PREFIX` provenance (top-level `ProcessGraph` only — inside `PackedMixtureNode`, `meta["process"]["shard_provenance"]` and `family_meta` are the durable mirrors); and sets `has_oracle`/`oracle_valid`.

Key offline invariants:

*   **Immutable manifest & allowlists (`aiono.offline.manifest`):** every bank seals `schema_version=1`, generator metadata, `split in {"train", "val", "test"}`, `benchmark_tag`, `saw_text`, `equation_families`, `has_oracle`, shard SHA-256s, and companion file SHA-256s under canonical `manifest_sha256`. Default `ShardBankReader` / `load_and_verify_manifest(..., allowed_splits=("train",), allow_saw_text=False, forbid_benchmark=True)` refuses `val`, `test`, benchmark-tagged banks, and `saw_text=True` banks.
*   **Built-in & optional builders (`aiono.offline`):** `build_chaotic_ode_bank` (pure-PyTorch `float64` RK4 across 10 ODE/DDE families with linearly interpolated Mackey-Glass delays, split-derived RNG seeds, strictly disjoint default `train`/`val`/`test` equation pools, and `forbidden_families` / cross-split default checks) and `build_exact_gp_bank` (pure-PyTorch `float64` Wood-Chan circulant embedding using `scale = sqrt(eig_pos)` with `norm="ortho"`, split-derived RNG seeds, unit-variance `1/n_terms` sum weights, exact `clipped_spectral_mass` + `max_jitter` + `num_cholesky_fallback` logging, and automatic dense `float64` Cholesky fallback) require zero extra dependencies. Optional lazy-imported adapters (`SynForecastRustBuilder`, `SymbolicASTBuilder` with associative+commutative canonical AST deduplication, strict `saw_text=False`, and `eval_manifest_path` refused on `split="train"`, `DystsBuilder`, `FSMBankBuilder`) expect caller-supplied shim protocols and raise actionable `ImportError` hints when absent.
*   **Oracle hygiene (`utils_invalidate_oracle_meta`):** `ShardPoolProcessNode(normalize_prefix_h=True)`, `LinearFactorCouplingNode`, `FunctionalCouplingNode`, `CausalLaggedSCMNode`, `CointegrationCouplingNode`, `RegimeCouplingNode`, `CovariateEffectsNode`, `CovariateForecastNode`, and `FutureCutoffView` automatically flip `oracle_valid = False` and record `oracle_invalidated_by` whenever transforming an oracle-bearing bank (propagated monotonically through `Switch`, `Parallel`, `Scope`, `CurriculumProcess`, and `PackedMixtureNode`).

RNG behavior is structural and deterministic:

*   `rng_derive_seed(*parts)` derives positive 63-bit seeds via length-delimited Blake2b with zero device syncs.
*   `rng_split` preserves the exact v1 `torch.randint` sequence (single batched `.tolist()` sync on CUDA). `rng_split_from_seed` avoids device draws and host syncs at the top-level split only; downstream `Seq`, `ViewChain`, `PackedMixtureNode` (`.item()`, `.tolist()`), and `ChannelContract.__post_init__` validation checks may still perform device syncs on CUDA.
*   `SynthPipeline.forward` accepts either `rng` (fresh generator preserves exact v1 `rng_split` sequence, recorded as `meta["process"]["pipeline_seed_mode"] = "v1_rng_split"`; reusing an already-advanced generator draws a fresh seed via `rng_split_from_seed`, mode `"counter"`) or explicit `batch_seed` (mode `"counter"`, directly replayable via `batch_seed=obs.meta["pipeline_seed"]`).
*   `SynthBatchIterableDataset` is an intentional v2 stream-order change relative to v0.1: it derives each batch seed solely from `(seed, epoch, global_batch_id)` where `global_batch_id = rank + local_batch_idx * world_size`, partitions `local_batch_idx` across `get_worker_info()` so `max_batches` is an absolute per-rank end index and worker counts (`0`, `2`, `4`) yield identical batch sets, supports checkpoint resume via `start_batch_idx` (for a fixed `world_size`), repeats the same epoch until `dataset.epoch` is updated, and records `(master_seed, epoch, global_batch_id, device_type, torch_version, batch_shape)` under `meta["process"]["provenance"]`. Single-call `SynthPipeline(..., rng=fresh_generator)` retains exact v1 bitwise parity (`tests/test_v1_golden_regression.py`).
*   `ViewChain` splits RNGs per view and validates `output.contract` against `output.x` after every view.
*   Process execution records `trace_seeds` in process metadata for reproducibility/debugging.

## Rendering Architecture

### Generic paths

*   Dense-first: the process emits `latent`, and views transform it into observed signals. Use `DenseLatentView` to pass multivariate `[B, C, L]` latents straight through without summing channels (whereas `views_extract_signal` sums `[B, K, L] -> [B, 1, L]` and fails fast if `K > 1` with a `ChannelContract`).
*   Event-first: the process emits `events`, and views decide whether to expose events or render them.

### Per-view `ChannelContract` transformation rules

*   `DenseLatentView`: preserves `LatentState.latent` `[B, C, L]` and `contract` verbatim.
*   `GaussianNoiseView` (and the other continuous additive noise views in `aiono.views.noise`): preserve `contract` while clearing `is_binary` on channels where continuous noise is applied (`noise_std > 0` / positive scale).
*   `MissingnessView`: leaves v1 `x` and non-cascading 1-step hold unchanged when `contract is None`; when `contract is not None`, zero-fills dropped/unobserved entries before holding and propagates `prev_obs` through `hold_mask` so held missing/dropped samples never remain marked observed.
*   `NormalizeView`: preserves exact v1 behavior (`ValueError` on `std <= 0`) when `contract is None`; when `contract is not None`, computes `loc`/`scale` over active finite observed entries (`scope="history"` uses `t < min(origin, future_cutoff)`; forecast-only `scope="all_available"` includes `known_future` up to `future_cutoff` and must follow availability-changing views), centers constant-history continuous channels to `0.0` (`loc=mean, scale=1`) when `center_constant_channels=True`, supports optional `use_arcsinh=True`, records `{loc, scale, use_arcsinh, scope}` in `meta["samples"]` when `return_stats_in_meta=True`, and leaves binary, padded, empty, and missing entries untouched.
*   `ColoredNoiseView`: preserves exact v1 FFT path when `contract is None`; when `contract is not None`, synthesizes via oversampled `fft_len >= 2 * seq_len` with analytical `parseval_unit_variance_irfft` scaling (guarded for `seq_len < 2`), eliminating circular wrap-around and stochastic `std(dim=2)` coupling.
*   `ECGLeadsView`: supports `causal_only: bool = False` (default `False` preserves v1 bidirectional delays; `True` restricts delays to `[0, max_delay]`). When `contract` is present, excludes padded/unobserved sources from numerical `einsum`, remaps `channel_mask`/`target_mask`/`known_future_mask` from active contributing sources, clears `is_binary`, propagates `obs_mask` through delay gathers, and shifts `future_cutoff` and `origin` conservatively for any negative delays.
*   `SamplingAggregationView`: for `downsample`, slices `obs_mask[:, :, ::stride]` and rescales `origin`/`future_cutoff` via `ceil(t / stride)` clamped to `[0, L']`; for `mean`/`max`, aggregates `obs_mask` via `.all(dim=-1)`, rescales cutoffs via `t // window`, and clears `is_binary` on `mean` when `window > 1`.
*   `EventStreamView` and `EventImpulseView`: explicitly emit `contract=None` (recording `contract_dropped=True` in view metadata when the input carried a `ChannelContract`, which causes `ModelInput.from_observation(..., mask_unavailable=True)` to fail fast instead of silently exposing post-origin data). `KernelConvView` raises `ValueError` if given an `Observation` carrying a `ChannelContract`.
*   `UnitsPercentOfCapacityView`, `ClippingView` (when `min_value > 0` or `max_value < 1`), `EventRenderView`, and additive trend/periodic views clear `is_binary` on affected rows via `views_invalidate_binary(...)`; `UnitsAbsoluteView` preserves `contract` verbatim.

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
*   `aiono.datasets`: iterable dataset wrappers (`SynthBatchIterableDataset`, `SuperBatchPool`, 3-stage hybrid `HybridBatchPlanner`, `HybridShardPrefetchDataset`, `PrefetchedShardBatch`, `PrefetchedShardTensor`, `make_hybrid_dataloader`).
*   `aiono.offline`: Tier-2 offline shard bank manifests, NVMe staging, built-in PyTorch ODE/GP builders, optional lazy adapters (`aiono[offline]`), and `build_shards` CLI.

## Formal Verification (Lean 4)

The optional `lean/` package (Lean & Mathlib pinned in `lean/lean-toolchain` and `lean/lakefile.toml`, `warningAsError = true`, CI `axiom-audit: true` in `.github/workflows/lean.yml`) is intended to prove exact mathematical properties over `ℝ`/`ℤ`/`ℕ`/`Fin` with zero `sorry`, zero custom axioms, and no `native_decide`. See [AGENTS.md](AGENTS.md#required-synchronization-of-python-lean-and-human-readable-math) for the three-way Python ↔ Lean ↔ docs synchronization contract.

*   **Root umbrella:** [lean/Aiono.lean](lean/Aiono.lean) (imports all active proof modules: `Aiono.Common`, `Aiono.Scan.{HillisSteele,Affine,Tropical,Markov}`).
*   **Phase L0 (landed):** [lean/Aiono/Common.lean](lean/Aiono/Common.lean) — two-sided `clip` algebraic laws (`clip_comp_clip`, `clip_comp_affine_nonneg`, `clip_comp_affine_nonpos`) and finite-sum / simplex inequalities (`sq_sum_le_card_mul_sum_sq`, `sum_sq_le_sq_sum_of_nonneg`, `sum_sq_pos_of_simplex`).
*   **Phase L1 (landed):**
    *   [lean/Aiono/Scan/HillisSteele.lean](lean/Aiono/Scan/HillisSteele.lean): generic `[Semigroup α]` proof that `Nat.clog 2 T` (`ceil(log₂ T)`) Hillis–Steele inclusive doubling steps match `seqPrefix` without requiring an identity (`hillisSteele_clog_eq_seqPrefix`, `hillisSteele_causal`, `act_hillisSteele_clog_eq_seqRec`).
    *   [lean/Aiono/Scan/Affine.lean](lean/Aiono/Scan/Affine.lean): signed `AffineOp` (`hillisSteele_affine_eq_seq`, `hillisSteele_absorbAffineInit_eq_seq` ↔ `blelloch_affine_scan`), generic `MatrixAffineOp d` + 2×2 upper-triangular damped-trend ETS decoupling (`ets_2x2_decouples`, `hillisSteele_ets_2x2_eq_two_1d_scans` ↔ `AdditiveETSNode`), strided seasonal doubling (`stridedSeasonal_eq_seqSeasonal` ↔ `AdditiveETSNode._sample_strided_seasonal`), and causal zero-run envelope chunk-invariance + R2 post-masking-only counterexample (`causalEnvelopeScan_chunk_invariant`, `r2_postMaskOnly_counterexample_and_fix` ↔ `_causal_envelope_scan_f64`; `expired_here` suffices under consistent carries while `expired_prev` guards arbitrary external carries).
    *   [lean/Aiono/Scan/Tropical.lean](lean/Aiono/Scan/Tropical.lean): `LindleyOp` (`hillisSteele_lindley_eq_seq`, non-negativity, `y0` monotonicity ↔ `blelloch_lindley_scan`), nonnegative `ReflectedAffineOp` + `a < 0` obstruction (`reflectedAffine_neg_counterexample` ↔ `blelloch_reflected_affine_scan`), signed two-sided `ClampedAffineOp` 4-tuple semigroup with `WithOne` lifting and no finite-bound identity (`hillisSteele_clampedAffine_eq_seq`, `clampedAffine_no_identity` ↔ `blelloch_clamped_affine_scan`; inference-only, finite inputs with `lo <= hi` and finite output checked; over IEEE-754 `float64`, sustained expanding slopes `|a_t| > 1` can suffer catastrophic cancellation before overflow — e.g. `a=2, b=-1, lo=0, hi=2, y0=1` at `t=53` — or overflow to `inf`/`NaN` at `t=1023`), and `FluidQueueNode` conservation laws (`fluidQueue_conservation`, `fluidQueue_served_bounds`, `fluidQueue_utilization_bounds`, `fluidQueue_cumulative_balance`).
    *   [lean/Aiono/Scan/Markov.lean](lean/Aiono/Scan/Markov.lean): `TransitionMap R` monoid scan (`hillisSteele_markov_eq_seq` ↔ `parallel_markov_chain`) and exact real CDF-threshold step-map characterization (`cdfStep_eq_iff`, `cdfStep_ne_of_prob_eq_zero`, matching `uniform >= cdf`; note Python accumulates CDF in `float32`, so rare `float32` rounding right before a trailing zero-probability state can violate exact zero-mass exclusion at runtime).
*   **Planned L2–L4 module map** (tracked in `langotime/aionoscope#16`; not yet implemented):
    *   `Causal` (Phase L2 & L4): `Contract`, `Interventions`, `VARXOracle`.
    *   `GP` (Phase L3): `Kernels`, `JacobiAnger`, `Circulant`.
    *   `Calendar` (Phase L3): `Gregorian`.
    *   `Stochastic` (Phase L4): `Variance`.
    *   `ODE` (Phase L4): `Equivalence`.

## Extension Rules

*   Add a new `Process` when you are changing latent content, event structure, labels, or process-owned randomness.
*   Add a new `View` when you are changing observation space, sensor mixing, units, sampling, missingness, clipping, or noise.
*   Add or change code in `aiono.benchmarks` when a downstream benchmark needs a versioned semantic contract that multiple repos must share.
*   Keep labels as functions of latent process state only unless a benchmark explicitly documents label-dependent augmentation.
*   Prefer vectorized tensor code over Python loops across batch or time.
*   Preserve `meta["process"]`; let `ViewChain` own view provenance accumulation.
*   Document expected invariances and add shortcut checks for new tasks.

## Phase 6B (Wave P1-B): Categorical Covariates, Calendar Timeline & Clean-Room Grouped Adapter

*   **`ChannelContract.is_categorical`:** Trailing optional `bool[B, C]` field materialized to all-`False` when omitted. Must be a subset of `channel_mask` and disjoint from both `is_binary` and `target_mask`. Required keyword argument on `ChannelContract._construct_unchecked`; `replace()` fast path is restricted strictly to `obs_mask`-only updates so `is_binary`/`is_categorical` edits always revalidate.
*   **View preservation & invalidation:** `views_invalidate_binary` clears both `is_binary` and `is_categorical` centrally on continuous transforms. `NormalizeView`, `ClippingView`, and `DiscretizationView` (quantization, staircase, freeze, duty-cycle) exempt `is_categorical` channels; `SamplingAggregationView` clears `is_categorical` for `mean` and `max` (`window > 1`) and preserves it on `downsample`.
*   **Opt-in `"categorical"` driver family:** Existing 9-family `DEFAULT_DRIVER_FAMILIES` defaults and `8d72ef0` RNG streams remain untouched. `"categorical"` is opt-in inside `SUPPORTED_DRIVER_FAMILIES`, emits integer codes `0..K-1` plus optional unseen post-origin code `K`, is banned from `confounded_proxy`/`consequence`/`indirect_cause`/intermediate roles, uses shared `sanitize_category_codes` (`unknown_bucket = K_max + 1`) + non-monotonic embedding lookup across all 5 `CovariateEffectsNode` modes (including categorical `pairwise_gate` partner), updates intervention flags without inspecting `replace_tensor` values, and is shielded from `CovariateForecastNode` even when `keep_exact_families=()`.
*   **`TargetEncodeCategoricalView` & streaming firewall:** Computes smoothed target encoding in `float64` (`(prior_weight * global_mean + sum_y_cat) / (prior_weight + count_cat)`, `0.0` empty-history fallback, anchored per-target standardization when `> 1` active target, publishing `effective_global_mean` alongside `global_mean`). `mode="history_only"` fits on `s < min(origin, future_cutoff)` and sets sticky `firewall_has_origin_fitted_transform = True`; `mode="causal_expanding"` strictly restricts `s < min(t, origin, target_future_cutoff)` via exclusive cumulative sums over packed active `(b, c)` pairs so known-future covariates never leak post-origin targets. `ModelInput.has_origin_fitted_transform` (and optional `require_streaming=True`) exposes this allowlisted flag across the firewall.
*   **Calendar timeline & `CalendarProfileNode`:** Clean-room vectorized `int64` Gregorian engine (`aiono/processes/calendar.py`: Howard Hinnant civil/days floor-division, Anonymous Computus Easter/Good Friday, US Thanksgiving, ISO-8601 week numbering, non-shifted holidays, exact `ME`/`QE` month-end arithmetic & `business_days`, safe `int64`-ns overflow bounds `~1678..2261`). `build_calendar_features` always emits `float32`. `CalendarProfileNode` emits targets and synchronized discrete calendar covariates separately; `CalendarCovariateMergeNode` appends calendar covariates after `LinkedDriversNode` (excluded from `genuine_indices`, role `"calendar_known_future"` ID `5` in `ALL_COVARIATE_ROLES`, respects `emit_role_label=False`, preserves `driver_family_names`/`driver_family_ids`, `do(calendar_channel)` fails fast, shielded from `CovariateForecastNode`). `calendar_timeline` is registered in `_BATCH_LEADING_PROCESS_DICT_KEYS`, `PackedMixtureNode` provenance (which also preserves exemption masks independently of the literal `latent` key and rejects packing calendar covariates before `CovariateEffectsNode`), and `HistoryCropNode` (recursively cropping nested `packed_mixtures` timelines).
*   **Clean-room `GroupedForecastBatch` (`aiono/core/grouped_adapter.py`):** Consumes strictly allowlisted `ModelInput` (zero code copied from `continuousintelligence/ci` or `NX-AI/tirex`), re-applies `available_mask` + contract cutoffs even when `mask_unavailable=False`, uses static `context_len`/`horizon` right-aligned future-suffix math with leading-NaN ragged histories, heterogeneous `V_b` packing, 3-way disjoint masks (`target`, `future_covariate`, `past_covariate`), `declared`/`value_based` binary detection (excluding all-missing and declared categorical rows), post-window `float64` `(loc, scale)` (pre-scaled by `max_abs` to avoid `1e308` overflow) bypassing binary/categorical rows, reversible `asinh`/`sinh` (rejecting `norm_scope="none"` with `use_arcsinh=True`; promoting `fp16`/`bf16` to `fp32` in forward scaling including empty normalized batches and `inverse_transform` with post-affine `float64` finite clamping that preserves `NaN`), finite left-padded `[N_rows, N_patches, 2 * patch_size]` patches (boundary patch mixes context/future when `horizon % patch_size != 0`), and airtight `streaming=True` guards (`norm_scope="none"`, `binary_mode="declared"`, zero active `known_future_mask`, `has_origin_fitted_transform=False`, `require_streaming=True` requiring `mask_unavailable=True`). `extract_grouped_supervision` reads raw `Observation.x` and `Observation.contract.obs_mask` via stored `(row_batch_index, row_channel_index)` coordinates and requires a matching opaque UUID `alignment_token` from `ModelInput.from_observation(...)` (preserved across order-preserving views; minted fresh on permutation, slicing, or resampling).


## Phase 6C (Wave P1-C): Online Tier-1 Roots, Bit-Exact Causal Coupling, Safe Role Planning & Views

*   **Backward-compatible extensions (100% bit-exact legacy defaults):** `SpectralGPNode` keeps 7-kernel `SUPPORTED_GP_KERNELS` default and adds opt-in `EXTENDED_GP_KERNELS` (`"rq"` via `float64` circulant embedding with PSD eigenvalue clamping renormalized to exact unit marginal variance whenever negative eigenvalues occur, e.g. large `ell` relative to `T` or the 16,384 padding cap) plus stationary `"add"`/`"mul"` composition (excluding non-stationary `"fbm"`). `FFTArmaNode` adds opt-in ARFIMA `d in (0, 1)` (mutually exclusive with `diff_prob`), real AR(1) pole via `blelloch_affine_scan`, and causal seasonal MA folded under one unified finite-horizon `ir_norm`. `AdditiveETSNode` adds opt-in secondary strided seasonal scan and log-multiplicative observation of the existing additive state equation. `NonSinusoidalWaveNode` introduces `DEFAULT_WAVE_MODES` (original 4 modes) and extends `SUPPORTED_WAVE_MODES` with `"polyrhythm"` and `"am_fm"`. `CausalLaggedSCMNode` adds opt-in `num_latent_roots`, `O(BCT)` `per_edge_activations`, and `distinct_gating_parent` (included in `obs_mask` and transitive reach). `CovariateEffectsNode` adds opt-in `multi_effect_prob` and `target_forecast_proxy_prob` (built on the existing `confounded_proxy` slot). `DiscretizationView` adds opt-in `duty_mode` (`"periodic"`, `"jittered_periodic"`, `"markov_renewal"`).
*   **Parallel tropical/reflected/clamped scans & centralized coupling registry:** `aiono/processes/_scan.py` adds `O(log T)` depth / `O(T log T)` work `float64` `blelloch_lindley_scan`, `blelloch_reflected_affine_scan`, and signed two-sided `blelloch_clamped_affine_scan` (also exported from `aiono` and `aiono.processes`; backed by `lean/Aiono/Scan/Tropical.lean::ClampedAffineOp` and `hillisSteele_clampedAffine_eq_seq`, validating `lo <= hi` once prior to scanning). `UPSTREAM_TARGET_COUPLING_KEYS` is centralized in `aiono/core/types.py` (including `"kernel_coupling"` and `"fluid_queue_coupled"`) and shared across `Switch`, `Parallel`, `Scope`, `PackedMixtureNode`, and `covariates.py`; `_BATCH_LEADING_PROCESS_DICT_KEYS` registers all Phase 6C batch-leading process dicts for `SuperBatchPool` slicing.
*   **Dedicated Tier-1 roots (`aiono/processes/roots_v2.py`):** `FluidQueueNode` (pre-service workload latency `(Q_{t-1} + A_t) / (S_t + eps)`, exact flow conservation, optional `coupled_observables`), `IntermittentDemandNode` (`croston_cluster` via `parallel_markov_chain` + `reservoir_pulse` via reflected scan), `ForecastPFNNode` (analytically bounded trends + unit-mean Weibull / ~unit-mean clipped LogNormal noise), `PerChannelRootMixtureNode` (zero-sync packed per-`(b, c)` root mixing with opt-in `emit_family_label` permuted by `VariatePermutationView`), and `RootDirichletMixupNode` (unit-L2 normalized Dirichlet cross-fade with nested coupling-guard preservation).
*   **Bit-exact causal coupling & safe role planning:** `CausalKernelCouplingNode` avoids full-window FFT on upstream signals (indexed causal `gather`, `blelloch_affine_scan` adstock, exogenous causal FIR via `unfold` + `einsum`). `PostCouplingRolePlanner` runs pre-crop, defaults endogenous covariates to `past_only`, allows `known_future_mask` strictly on structurally non-descendant channels (`causal_dag` transitive closure excluding gating descendants and latent-root peers, or `fluid_queue_coupled` exogenous `speed` only when `served`/`utilization` are absent), and emits full-width `y["channel_roles"]` (`COUPLED_COVARIATE_ROLE_ID = 6`).
*   **Views (`aiono/views/v2_views.py`):** `LeadingHistoryPadView`, `CovariateDropoutView`, `PatchMaskingView` (origin-anchored), `ObservationLinkView` (fixed-coordinate inverse-CDF Poisson/NegBin with signal-independent Gamma overdispersion), `PrefixCensorAmpModView` (`causal_expanding` default; `origin_prefix` sets `firewall_has_origin_fitted_transform=True`), `CausalTimeWarpView` (exclusive sum `tau[0] = 0` in `float64`, recursive `calendar_timeline` stripping, fresh `alignment_token`), and `RandomCausalFilterView` (`unfold` + `einsum` FIR, `diff`, `damped_cumsum`). All views reject `EventStreamView` inputs and propagate sticky firewall metadata on every return path.

## Phase 7A (Wave P2-A): Sealed Manifest Companions, Structured Exact GP, 30-Family ODE & SynForecast Adapter

*   **Generic sealed companions (`aiono/offline/manifest.py`):** `write_shard_bank` supports optional `extra_companion_tensors` (`meta/<name>.bin`) and `extra_companion_json` (`meta/<name>.json`) written and SHA-256-registered inside `tmp_dir` prior to sealing `manifest_sha256`, enforces `0 <= equation_family_ids < len(equation_families)`, and adds `ShardBankReader.read_companion_json`. Verification (`load_and_verify_manifest`) and repair (`stage_shard_bank_to_local`) cover all registered companions automatically.
*   **Structured exact GP bank (`aiono/offline/gp_bank.py`, `generator_version="0.3.0"`):** Clean-room `float64` exact decomposition for `linear^m`, `linear + stationary`, and `linear^m * stationary`, nonnegative Jacobi-Anger modified-Bessel Fourier expansion (Miller backward recurrence) for arbitrary continuous-period `periodic` kernels and products, exact homoscedastic diagonal-nugget split (`delta = 0.5 * noise_var / q_max` inside `K_stat` plus residual heteroscedastic diagonal noise `d(t) >= 0.5 * noise_var`), and adaptive power-of-two circulant escalation (Wood & Chan 1994; Dietrich & Newsam 1997) with dense `float64` Cholesky fallback on the complete original `_eval_cov_matrix`. Seals `meta/kernel_expressions.json` and preserves the backward-compatible 5-tuple `_wood_chan_sample` wrapper.
*   **30-family sparse-monomial `fp64` RK4 ODE bank (`aiono/offline/ode_bank.py`):** Preserves `catalog="default"` (10 families, `skew_prob=0.0`) bit-exact on its legacy path and RNG stream. Adds locked `catalog="extended"` (21 train / 5 val / 4 test, zero shared `equivalence_class` across splits; `sprott_j`/`sprott_n`, `shimizu`/`rucklidge`, and `van_der_pol`/`vanderpol_forced` grouped in `train`; `genesio` in `val` with `sprott_s` excluded), deterministic CUDA-reproducible padded `[B, DIM, K_MAX]` gather+sum `fp64` RK4 (no `scatter_add_`), harmonic clock unit-circle renormalization, autonomous-polynomial-only same-split skew-product coupling, row-independent per-group retries, and sealed `meta/skew_partner_family_ids.bin`.
*   **Native/shim SynForecast adapter & standalone `VARXTruth` oracle (`aiono/offline/adapters.py`):** `SynForecastRustBuilder` adds `"copula"` and explicit `backend_mode="auto"|"native"|"shim"` targeting pinned `Nixtla/synforecast@8e13c9b7` (`_lib.batch.generate_multi_batch`, joint `CopulaGenerator.generate(n_series=C)`, `GroupPrior(VARXSpec)` + `VARXTruth.from_recipe`), explicit `oracle_capability` (`"verified_varx_v1"` vs `"opaque_shim"`) and `oracle_verified`, pure-PyTorch `float64` `select_varx_oracle_entry` / `evaluate_varx_oracle_forecast`, and hardened protocol-shim validation (`DystsBuilder`, `FSMBankBuilder`, `SymbolicASTBuilder`).

## Phase 7B (Wave P2-B): `O(L)` 3D Sparse Long-Range Precedent Pipeline (`L = 64k..1M`)

*   **Visible-coordinate root contract (`aiono/processes/long_range.py`):** Unlike Tier-1 `H + L` roots paired with `HistoryCropNode`, `LongRangePrecedentNode` initializes its stationary AR(1) background directly at exact stationary `y0 ~ N(0, 1)` in `float64` (zero burn-in) and emits visible `[B, num_targets + num_genuine + num_distractor, seq_len]` directly. `InterventionSpec.t_start` / `t_end` operate in visible `[0, seq_len)` coordinates. Constructor checks fail fast on infeasible `(seq_len, horizon/origin_frac_range, width_range, distance_range)` combinations.
*   **Chunk-size-invariant `O(B * C * chunk_size)` streaming & zero 4D allocations:** Uses separate `rng_split` child streams for `(params, bg_seed, events, signatures, interventions)` and a stateless vectorized SplitMix64 Box-Muller generator in `float64` keyed by `(bg_seed, b, c, t_global)` so any `chunk_size >= 1` yields identical trajectories, events, and contracts. Global seasonal phases use `int64` timestamps reduced via `float64` `remainder(t, period) / period`, and linear drift is normalized over `max(1, L - 1)`. Finiteness validation runs per output chunk using a device-side scalar accumulator (single sync at completion; zero full-`[B, C, L]` temporaries). All generator operations stay strictly `<= 3D` with zero CUDA `scatter_add_` calls; slot overlap lengths are batched into one sync per chunk.
*   **Undistorted `d`-first placement & constructive sorted-gap extras:** Genuine and distractor channels share identical feasibility: `width` and `post_fires` are sampled first, `d` is sampled log-uniformly in `float64` over exact `[max(d_min, width), min(d_max, L - width)]`, and `post_start` is sampled uniformly over `[max(origin, d), min(L - width, origin - width + d)]` (identically for `post_fires=True` and `False`). Requested extra historical events (`extra_hist_events_range`, capped per row by space available strictly before `primary_hist_start` to preserve log-uniform `d`, and validated at construction against `min(origin_hi, L - max(d_min, w_min)) - w_min`) are placed strictly before `primary_hist_start` with minimum gap `width + eff_tail` via vectorized sorted-gap allocation (`nearest_precedent_distance == primary_distance`).
*   **Unified causal structural equation & deterministic composition:** Both the sparse factual loop (truncating `exp_decay`/`rebound_pulse` tails at `eff_tail = min(L, max(max_effect_tail, ceil(18 * tau_max)))` and at `post_start` when `d - width < eff_tail`) and the chunked 3D `do(channel)` path (using `blelloch_affine_scan` over `env_t = u_t + (1 - clamp(|u_t|, 0, 1)) * rho * env_{t-1}` with causal exact-zero run-length truncation computed prior to scanning and resetting `decay_coeff` on `prev_zero_run > eff_tail | zero_run > eff_tail`, preserving exact factual prefixes before the earliest active intervention timestamp) accumulate `(y_bg + sum_add) * prod_mult` in `float64` before casting once to `output_dtype` (`float32` or `bfloat16`). Reuses `_partition_interventions_for_effects(..., preserve_replace_tensor_without_revalidation=True)`, `_update_is_binary_after_intervention`, and `_matched_intervention_nodes` so remapped covariate `replace_tensor` specs never re-run full-`L` `InterventionSpec.__post_init__` checks (note: `PackedMixtureNode` still slices 2D `replacement[row_indices]` per sub-batch), ignores empty `[t, t)` windows after validation/matching, caps `dip_alpha_range[1] <= 0.7`, rejects `do(target)`, and rejects `permute_batch` inside `_in_packed_subbatch`.
*   **Metadata, adapter & mixture compatibility:** Emits `ChannelContract` (or sets `state.meta["contract_omitted"] = True` when `contract_out_key=None`, custom-keyed, or omitted from `PackedMixtureNode.output_keys` — including failing closed for any packed family that emitted `channel_contract` when omitted from `output_keys` — blocking masked `ModelInput.from_observation`), `y["covariate_roles"]`, `state.meta["covariate_roles"]`, and batch-leading `state.meta["long_range_precedent"]` (canonical `effect_mode_names == SUPPORTED_LONG_RANGE_EFFECT_MODES` matching `effect_mode_ids`, plus `enabled_effect_modes`; pre-permutation channel order — use `inv_perm` for observed-coordinate diagnostics; registered in `_BATCH_LEADING_PROCESS_DICT_KEYS` and `PackedMixtureNode` provenance allowlist; compatible with `PackedMixtureNode` when sibling families share label keys/shape/dtype). Both `to_grouped_forecast_batch` and `extract_grouped_supervision` (`aiono/core/grouped_adapter.py`) use direct 3D indexing (`O(N_rows * T_win)` / `O(N_targets * horizon)` instead of materializing full `[N_rows, L]` rows). At `L = 1M`, `to_grouped_forecast_batch(norm_scope="none", use_arcsinh=False)` still forms the full `[B, C, L]` boolean `strict_avail` mask, while full-window `norm_scope="history"` additionally allocates multiple full-length `float64`/`int64` buffers (see `scripts/bench_phase7b_long_range.py`).
