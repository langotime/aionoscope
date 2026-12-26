# Processes

- [docs/index.md](../index.md): return to the docs map.

This page is the public process catalog for fast navigation.

## Main Process APIs

- `ProcessGraph` and `ProcessChain`: graph-based latent execution models.
- `PulseTrainProcess`: ECG-like event process with rhythm and morphology structure.
- `TrendSeasonAnomalyProcess`: trend/season/anomaly generator for metric-like signals.
- `ECGProcess`: PTB-XL-inspired ECG event generator with SCP labels.
- `CurriculumProcess`: staged process selection for curriculum-style generation.
- `ConstantProcess` and `ConstantLatentNode`: simple constant latent baselines.

## Main Process Nodes

- Event generators: `SingleEventNode`, `EventTrainNode`.
- Event transforms: `TimeShiftNode`, `TimeJitterNode`, `MapTypeNode`, `DedupeEventsNode`.
- Event composition: `UnionEventsNode`, `GateEventsNode`, `GateEventsByEnabledNode`.
- Label nodes: `SampleLabelNode`, `SampleLabelsNode`, `SampleMultiLabelNode`, `SetLabelsNode`.
- Mixture control: `EnableComponentsNode`, `PackedMixtureNode`.
- Tier-1 online GPU roots (v2 Phase 1): `SpectralGPNode`, `FFTArmaNode`, `TSINode`, `RegimeOUNode`, `GarchNode`, `StochasticVolNode`, `AdditiveETSNode`, `JumpDiffusionNode`, `HeavyTailNode`, `StepChangepointNode`, `SpikeEventNode`, `NonSinusoidalWaveNode`, `CounterResetNode`, `AnalyticMorphPulseNode`, `build_tier1_root_mixture`.
- Parallel scans (`aiono.processes._scan`): `blelloch_affine_scan`, `blelloch_lindley_scan`, `blelloch_reflected_affine_scan`, `blelloch_clamped_affine_scan`, `parallel_markov_chain`.
- Tier-1 causal couplings, width & cropping (v2 Phases 1, 5): `VariableChannelCountNode`, `IdentityCouplingNode`, `LinearFactorCouplingNode`, `FunctionalCouplingNode`, `CausalLaggedSCMNode`, `CointegrationRootNode`, `CointegrationCouplingNode`, `RegimeCouplingNode`, `HistoryCropNode`.
- Covariates, causal roles & interventions (v2 Phase 2): `CovariateDriversNode`, `LinkedDriversNode`, `CovariateEffectsNode`, `CovariateForecastNode`, `build_tier1_covariate_pipeline`, `build_v2_covariate_pipeline`, `build_v2_fast_pipeline` (with `InterventionSpec` and `shuffle_covariates_matched`).
- Tier-2 offline shard consumption (v2 Phase 3): `ShardPoolProcessNode`, `apply_prefix_h_normalization`, `build_hybrid_multivariate_pipeline` (fed by `aiono.offline` and `aiono.datasets.hybrid`).
- Calendar & grouped adapter (v2 Phase 6B): `CalendarProfileNode`, `CalendarCovariateMergeNode`, `build_calendar_features`, `build_v2_ciproto_compatible_pipeline` (paired with `to_grouped_forecast_batch` / `extract_grouped_supervision`; `TargetEncodeCategoricalView` lives in [docs/views/index.md](../views/index.md)).
- Extended online roots, bit-exact coupling & safe roles (v2 Phase 6C): `FluidQueueNode`, `IntermittentDemandNode`, `ForecastPFNNode`, `PerChannelRootMixtureNode`, `RootDirichletMixupNode`, `CausalKernelCouplingNode`, `PostCouplingRolePlanner`.
- Offline banks & verified oracle (v2 Phase 7A): `build_exact_gp_bank` (structured Jacobi-Anger periodic + nugget split), `build_chaotic_ode_bank(catalog="extended")`, `SynForecastRustBuilder` (native/shim), `select_varx_oracle_entry`, `evaluate_varx_oracle_forecast`.
- Ultra-long 3D sparse precedent generator (v2 Phase 7B): `LongRangePrecedentNode`, `build_v2_long_range_precedent_pipeline` (`L = 64k..1M`).

Use [ARCHITECTURE.md](../../ARCHITECTURE.md) for extension rules and [DOCUMENTATION.md](../../DOCUMENTATION.md) for runnable usage patterns.
