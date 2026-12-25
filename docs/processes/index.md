# Processes

- [docs/index.md](../index.md): return to the docs map.

This page is the public process catalog for fast navigation.

## Main Process APIs

- `ProcessGraph` and `ProcessChain`: graph-based latent execution models.
- `PulseTrainProcess`: ECG-like event process with rhythm and morphology structure.
- `TrendSeasonAnomalyProcess`: trend/season/anomaly generator for metric-like signals.
- `ECGProcess`: PTB-XL-inspired ECG event generator with SCP labels.
- `CurriculumProcess`: staged process selection for curriculum-style generation.
- `ConstantProcess`: simple constant latent baseline.

## Main Process Nodes

- Event generators: `SingleEventNode`, `EventTrainNode`.
- Event transforms: `TimeShiftNode`, `TimeJitterNode`, `MapTypeNode`, `DedupeEventsNode`.
- Event composition: `UnionEventsNode`, `GateEventsNode`, `GateEventsByEnabledNode`.
- Label nodes: `SampleLabelNode`, `SampleLabelsNode`, `SampleMultiLabelNode`, `SetLabelsNode`.
- Mixture control: `EnableComponentsNode`, `PackedMixtureNode`.
- Tier-1 online GPU roots (v2 Phase 1): `SpectralGPNode`, `FFTArmaNode`, `TSINode`, `RegimeOUNode`, `GarchNode`, `StochasticVolNode`, `AdditiveETSNode`, `JumpDiffusionNode`, `HeavyTailNode`, `StepChangepointNode`, `SpikeEventNode`, `NonSinusoidalWaveNode`, `CounterResetNode`, `AnalyticMorphPulseNode`, `build_tier1_root_mixture`.
- Tier-1 causal couplings & cropping (v2 Phase 1): `IdentityCouplingNode`, `LinearFactorCouplingNode`, `FunctionalCouplingNode`, `CausalLaggedSCMNode`, `CointegrationCouplingNode`, `RegimeCouplingNode`, `HistoryCropNode`.
- Covariates, causal roles & interventions (v2 Phase 2): `CovariateDriversNode`, `LinkedDriversNode`, `CovariateEffectsNode`, `CovariateForecastNode`, `build_tier1_covariate_pipeline` (with `InterventionSpec` and `shuffle_covariates_matched`).
- Tier-2 offline shard consumption (v2 Phase 3): `ShardPoolProcessNode`, `apply_prefix_h_normalization`, `build_hybrid_multivariate_pipeline` (fed by `aiono.offline` and `aiono.datasets.hybrid`).

Use [ARCHITECTURE.md](../../ARCHITECTURE.md) for extension rules and [DOCUMENTATION.md](../../DOCUMENTATION.md) for runnable usage patterns.
