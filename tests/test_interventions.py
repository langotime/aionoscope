from __future__ import annotations

import json
import pytest
import torch

from aiono import (
    ChannelContract,
    CovariateEffectsNode,
    CovariateForecastNode,
    CurriculumProcess,
    CurriculumSchedule,
    DenseLatentView,
    InterventionSpec,
    LinkedDriversNode,
    ModelInput,
    PackedMixtureNode,
    Parallel,
    ProcessGraph,
    ProcessOp,
    ProcessState,
    SUPPORTED_COVARIATE_ROLES,
    SUPPORTED_INTERVENTION_MODES,
    Scope,
    Switch,
    SynthPipeline,
    apply_channel_intervention,
    build_tier1_covariate_pipeline,
)


def _make_fixed_pipeline(
    *,
    num_targets: int = 2,
    roles: tuple[str, ...] = (
        "genuine_driver",
        "confounded_proxy",
        "consequence",
        "indirect_cause",
        "independent_decoy",
    ),
    seq_len: int = 64,
    history_len: int = 32,
    channel_families: tuple[str, ...] | None = (
        "gauss",
        "step",
        "piecewise",
        "gauss",
        "gauss",
    ),
    with_forecast: bool = False,
    effect_modes: tuple[str, ...] = (
        "additive_shift",
        "multiplicative_closure",
        "capacity_clip",
        "rebound",
        "pairwise_gate",
    ),
    min_lag: int = 2,
    max_lag: int = 4,
    consequence_lag_range: tuple[int, int] = (3, 5),
    indirect_lag_range: tuple[int, int] = (2, 3),
    enable_lead: bool = False,
    ensure_genuine_connected: bool = True,
    edge_prob: float = 1.0,
) -> SynthPipeline:
    class _TargetRoot(ProcessOp):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            total_len = history_len + seq_len
            x = torch.randn(
                (state.batch_size, num_targets, total_len),
                generator=rng,
                device=state.device,
                dtype=torch.float32,
            )  # [B, C_tgt, H + L]
            state.data["latent"] = x
            state.data["channel_contract"] = ChannelContract.default_univariate(
                state.batch_size, num_targets, total_len, state.device
            )
            return state

    ops: list[ProcessOp] = [
        _TargetRoot(),
        LinkedDriversNode(
            seq_len=seq_len,
            history_len=history_len,
            roles=roles,
            channel_families=channel_families,
            origin_frac_range=(0.5, 0.5),
            consequence_lag_range=consequence_lag_range,
            indirect_lag_range=indirect_lag_range,
        ),
        CovariateEffectsNode(
            history_len=history_len,
            modes=effect_modes,
            edge_prob=edge_prob,
            ensure_genuine_connected=ensure_genuine_connected,
            min_lag=min_lag,
            max_lag=max_lag,
            enable_lead=enable_lead,
        ),
    ]
    from aiono import HistoryCropNode

    ops.append(HistoryCropNode(history_len=history_len))
    if with_forecast:
        ops.append(CovariateForecastNode())
    process = ProcessGraph(
        name="InterventionTestProcess",
        outputs={"latent", "channel_contract"},
        graph=ops,
    )
    return SynthPipeline(process=process, views={"clean": DenseLatentView()})


def test_intervention_spec_serialization_and_validation() -> None:
    rep = torch.linspace(-1.0, 1.0, 12).reshape(2, 6)
    specs = [
        InterventionSpec(target_channel=0, mode="zero"),
        InterventionSpec(target_channel=1, mode="constant", value=3.5, t_start=1, t_end=4),
        InterventionSpec(target_channel=2, mode="scale", value=0.25, node_name="covariates"),
        InterventionSpec(target_channel=3, mode="shift", value=-2.0),
        InterventionSpec(target_channel=4, mode="replace_tensor", replacement=rep),
        InterventionSpec(target_channel=5, mode="permute_batch"),
    ]
    for spec in specs:
        payload = spec.to_dict(include_replacement=True)
        # Ensure JSON-serializable without Python callables.
        encoded = json.dumps(payload)
        restored = InterventionSpec.from_dict(json.loads(encoded))
        assert restored.target_channel == spec.target_channel
        assert restored.mode == spec.mode
        assert restored.value == spec.value
        assert restored.t_start == spec.t_start
        assert restored.t_end == spec.t_end
        assert restored.node_name == spec.node_name
        if spec.replacement is not None:
            assert restored.replacement is not None
            torch.testing.assert_close(restored.replacement, spec.replacement, rtol=0.0, atol=0.0)
        else:
            assert restored.replacement is None

    # Metadata summary form intentionally omits raw tensor data and rejects lossless decode.
    summary_payload = specs[4].to_dict(include_replacement=False)
    assert "data" not in summary_payload["replacement"]
    with pytest.raises(ValueError, match="data"):
        InterventionSpec.from_dict(summary_payload)

    # Validation checks
    with pytest.raises(ValueError, match="Unsupported"):
        InterventionSpec(target_channel=0, mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="int"):
        InterventionSpec(target_channel=True, mode="zero")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        InterventionSpec(target_channel=0, mode="constant", value=float("nan"))
    with pytest.raises(TypeError, match="replacement"):
        InterventionSpec(target_channel=0, mode="replace_tensor")
    with pytest.raises(ValueError, match="only valid"):
        InterventionSpec(target_channel=0, mode="zero", replacement=torch.zeros(4))
    with pytest.raises(ValueError, match="t_end"):
        InterventionSpec(target_channel=0, mode="zero", t_start=5, t_end=4)
    with pytest.raises(ValueError, match="non-empty"):
        InterventionSpec(target_channel=0, mode="zero", node_name="")


@pytest.mark.parametrize("mode", SUPPORTED_INTERVENTION_MODES)
def test_do_independent_decoy_is_bit_identical_on_targets_all_modes(mode: str) -> None:
    pipe = _make_fixed_pipeline(seq_len=64, history_len=32, num_targets=2)
    batch_size = 8
    total_len = 96
    decoy_ch = 2 + 4  # targets=2, roles[4] == "independent_decoy"

    fact = pipe(batch_size=batch_size, device=torch.device("cpu"), batch_seed=101)["clean"]
    if mode == "replace_tensor":
        rep = torch.full((batch_size, total_len), 7.5, dtype=torch.float32)
        spec = InterventionSpec(target_channel=decoy_ch, mode=mode, replacement=rep)  # type: ignore[arg-type]
    elif mode == "constant":
        spec = InterventionSpec(target_channel=decoy_ch, mode=mode, value=12.0)  # type: ignore[arg-type]
    elif mode == "scale":
        spec = InterventionSpec(target_channel=decoy_ch, mode=mode, value=5.0)  # type: ignore[arg-type]
    elif mode == "shift":
        spec = InterventionSpec(target_channel=decoy_ch, mode=mode, value=9.0)  # type: ignore[arg-type]
    else:
        spec = InterventionSpec(target_channel=decoy_ch, mode=mode)  # type: ignore[arg-type]

    cf = pipe(
        batch_size=batch_size,
        device=torch.device("cpu"),
        batch_seed=101,
        interventions=(spec,),
    )["clean"]

    # Decoy itself changes, while ALL other channels (targets + other covariates) are 0.0 diff.
    decoy_diff = float((cf.x[:, decoy_ch, :] - fact.x[:, decoy_ch, :]).abs().max().item())
    assert decoy_diff > 0.0, f"Expected decoy channel to change under mode={mode}."
    other_ch = [c for c in range(fact.x.shape[1]) if c != decoy_ch]
    max_other_diff = float((cf.x[:, other_ch, :] - fact.x[:, other_ch, :]).abs().max().item())
    assert max_other_diff == 0.0, f"Expected exact 0.0 diff on non-descendants under mode={mode}."
    assert cf.meta["pipeline_seed"] == fact.meta["pipeline_seed"]
    assert cf.meta["process"]["interventions"][0]["mode"] == mode
    assert "interventions" not in fact.meta["process"]


def test_do_confounded_proxy_and_do_consequence_never_affect_targets() -> None:
    pipe = _make_fixed_pipeline(seq_len=64, history_len=32, num_targets=2)
    fact = pipe(batch_size=32, device=torch.device("cpu"), batch_seed=202)["clean"]
    proxy_ch = 2 + 1
    conseq_ch = 2 + 2

    # Confirm confounded proxy is genuinely correlated with targets factually (per-row |r|,
    # since proxy_signs and target loadings have random signs across batch rows).
    row_corrs: list[float] = []
    for b in range(fact.x.shape[0]):
        t_row = fact.x[b, 0, :].double()
        p_row = fact.x[b, proxy_ch, :].double()
        best_r = 0.0
        for lag in range(0, 4):
            ts = t_row[: t_row.shape[0] - lag] if lag > 0 else t_row
            ps = p_row[lag:] if lag > 0 else p_row
            r = float(torch.corrcoef(torch.stack([ts, ps]))[0, 1].abs().item())
            if r > best_r:
                best_r = r
        row_corrs.append(best_r)
    mean_abs_corr = sum(row_corrs) / len(row_corrs)
    assert mean_abs_corr > 0.25, (
        f"Expected confounded proxy to correlate with target per row, got mean max |r|={mean_abs_corr:.3f}."
    )

    cf_proxy = pipe(
        batch_size=32,
        device=torch.device("cpu"),
        batch_seed=202,
        interventions=(InterventionSpec(target_channel=proxy_ch, mode="constant", value=50.0),),
    )["clean"]
    assert float((cf_proxy.x[:, :2, :] - fact.x[:, :2, :]).abs().max().item()) == 0.0
    assert float((cf_proxy.x[:, conseq_ch, :] - fact.x[:, conseq_ch, :]).abs().max().item()) == 0.0
    assert float((cf_proxy.x[:, proxy_ch, :] - fact.x[:, proxy_ch, :]).abs().max().item()) > 10.0

    cf_conseq = pipe(
        batch_size=32,
        device=torch.device("cpu"),
        batch_seed=202,
        interventions=(InterventionSpec(target_channel=conseq_ch, mode="shift", value=25.0),),
    )["clean"]
    non_conseq = [c for c in range(fact.x.shape[1]) if c != conseq_ch]
    assert float((cf_conseq.x[:, non_conseq, :] - fact.x[:, non_conseq, :]).abs().max().item()) == 0.0
    assert float((cf_conseq.x[:, conseq_ch, :] - fact.x[:, conseq_ch, :]).abs().max().item()) == 25.0


def test_topological_propagation_genuine_indirect_and_target_interventions() -> None:
    pipe = _make_fixed_pipeline(
        seq_len=64,
        history_len=32,
        num_targets=2,
        effect_modes=("additive_shift",),
        min_lag=2,
        max_lag=2,
        consequence_lag_range=(3, 3),
        indirect_lag_range=(2, 2),
    )
    # Channel layout: target0=0, target1=1, genuine=2, proxy=3, consequence=4, indirect=5, decoy=6
    fact = pipe(batch_size=12, device=torch.device("cpu"), batch_seed=303)["clean"]

    # 1. Windowed do(genuine_driver) at t_start=48 (in H+L coords -> cropped t=16)
    cf_gen = pipe(
        batch_size=12,
        device=torch.device("cpu"),
        batch_seed=303,
        interventions=(InterventionSpec(target_channel=2, mode="shift", value=8.0, t_start=48),),
    )["clean"]
    # Before lag (t < 16 + 2 = 18), targets stay bit-identical.
    assert float((cf_gen.x[:, :2, :18] - fact.x[:, :2, :18]).abs().max().item()) == 0.0
    assert float((cf_gen.x[:, :2, 18:] - fact.x[:, :2, 18:]).abs().max().item()) > 0.5
    # Consequence reacts at t >= 18 + 3 = 21 and is bit-identical before t=21.
    assert float((cf_gen.x[:, 4, :21] - fact.x[:, 4, :21]).abs().max().item()) == 0.0
    assert float((cf_gen.x[:, 4, 21:] - fact.x[:, 4, 21:]).abs().max().item()) > 0.1
    # Non-descendants (proxy=3, indirect=5, decoy=6) remain bit-identical.
    assert float((cf_gen.x[:, [3, 5, 6], :] - fact.x[:, [3, 5, 6], :]).abs().max().item()) == 0.0

    # 2. Windowed do(indirect_cause) propagates indirect -> genuine -> target -> consequence.
    cf_ind = pipe(
        batch_size=12,
        device=torch.device("cpu"),
        batch_seed=303,
        interventions=(InterventionSpec(target_channel=5, mode="shift", value=10.0, t_start=44),),
    )["clean"]
    # Cropped start = 44 - 32 = 12; genuine lags 2 -> 14; target lags 2 -> 16; consequence lags 3 -> 19.
    assert float((cf_ind.x[:, 2, :14] - fact.x[:, 2, :14]).abs().max().item()) == 0.0
    assert float((cf_ind.x[:, 2, 14:] - fact.x[:, 2, 14:]).abs().max().item()) > 0.5
    assert float((cf_ind.x[:, :2, :16] - fact.x[:, :2, :16]).abs().max().item()) == 0.0
    assert float((cf_ind.x[:, :2, 16:] - fact.x[:, :2, 16:]).abs().max().item()) > 0.1
    assert float((cf_ind.x[:, 4, :19] - fact.x[:, 4, :19]).abs().max().item()) == 0.0
    assert float((cf_ind.x[:, 4, 19:] - fact.x[:, 4, 19:]).abs().max().item()) > 0.05
    # Proxy=3 and decoy=6 remain bit-identical.
    assert float((cf_ind.x[:, [3, 6], :] - fact.x[:, [3, 6], :]).abs().max().item()) == 0.0

    # 3. Direct do(target0) propagates only to target0 and consequence; all other channels 0.0.
    cf_tgt = pipe(
        batch_size=12,
        device=torch.device("cpu"),
        batch_seed=303,
        interventions=(InterventionSpec(target_channel=0, mode="shift", value=6.0, t_start=48),),
    )["clean"]
    assert float((cf_tgt.x[:, 4, :19] - fact.x[:, 4, :19]).abs().max().item()) == 0.0
    assert float((cf_tgt.x[:, 4, 19:] - fact.x[:, 4, 19:]).abs().max().item()) > 0.1
    assert float((cf_tgt.x[:, [1, 2, 3, 5, 6], :] - fact.x[:, [1, 2, 3, 5, 6], :]).abs().max().item()) == 0.0


def test_factual_scale_and_gate_freezing_plus_model_input_firewall() -> None:
    # Check factual scale/gate freezing across extreme intervention on genuine_driver.
    pipe = _make_fixed_pipeline(
        seq_len=64,
        history_len=32,
        num_targets=2,
        roles=("genuine_driver", "independent_decoy"),
        channel_families=("gauss", "gauss"),
        effect_modes=("multiplicative_closure", "capacity_clip", "rebound", "pairwise_gate"),
        ensure_genuine_connected=False,
        edge_prob=0.5,
    )
    fact = pipe(batch_size=16, device=torch.device("cpu"), batch_seed=404)["clean"]
    cf = pipe(
        batch_size=16,
        device=torch.device("cpu"),
        batch_seed=404,
        interventions=(InterventionSpec(target_channel=2, mode="constant", value=1000.0),),
    )["clean"]
    edge_mask = fact.meta["process"]["covariate_effects"]["edge_mask"]  # [B, 2, 1]
    for b in range(16):
        for t_idx in range(2):
            if not bool(edge_mask[b, t_idx, 0].item()):
                # Unconnected target rows must remain bit-identical even under extreme do(driver).
                assert float((cf.x[b, t_idx, :] - fact.x[b, t_idx, :]).abs().max().item()) == 0.0
    # Decoy always bit-identical.
    assert float((cf.x[:, 3, :] - fact.x[:, 3, :]).abs().max().item()) == 0.0

    # Verify strict ModelInput firewall hides causal roles & intervention specs.
    mi = ModelInput.from_observation(cf)
    assert set(mi.__dataclass_fields__.keys()) == {
        "x",
        "contract",
        "event_mask",
        "available_mask",
        "has_origin_fitted_transform",
        "alignment_token",
    }
    assert set(mi.contract.__dataclass_fields__.keys()) == {
        "channel_mask",
        "target_mask",
        "known_future_mask",
        "is_binary",
        "obs_mask",
        "origin",
        "future_cutoff",
        "is_categorical",
    }
    for hidden_role in SUPPORTED_COVARIATE_ROLES:
        assert not hasattr(mi, hidden_role)
        assert not hasattr(mi.contract, hidden_role)


def test_interventions_propagate_through_graph_operators_and_curriculum() -> None:
    class _Leaf(ProcessOp):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            x = torch.randn((state.batch_size, 2, 16), generator=rng, device=state.device)
            if state.interventions:
                for spec in state.interventions:
                    x = apply_channel_intervention(x, spec)
            state.data["latent"] = x
            return state

    # PackedMixtureNode slices 2-D replace_tensor interventions per active sub-batch.
    rep = torch.arange(16, dtype=torch.float32)[None, :].expand(8, 16) + torch.arange(8)[:, None] * 100.0
    mix = PackedMixtureNode(
        families={"a": _Leaf(), "b": _Leaf()},
        output_keys={"latent"},
    )
    proc_mix = ProcessGraph(name="MixInt", outputs={"latent"}, graph=[mix])
    out_mix = proc_mix(
        8,
        torch.device("cpu"),
        rng=torch.Generator().manual_seed(5),
        interventions=(InterventionSpec(target_channel=1, mode="replace_tensor", replacement=rep),),
    )
    assert out_mix.latent is not None
    torch.testing.assert_close(out_mix.latent[:, 1, :], rep, rtol=0.0, atol=0.0)

    # permute_batch is explicitly rejected when a packed leaf attempts to apply it.
    class _StrictLeaf(ProcessOp):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            x = torch.randn((state.batch_size, 2, 16), generator=rng, device=state.device)
            if state.interventions:
                for spec in state.interventions:
                    if spec.mode == "permute_batch" and state.meta.get("_in_packed_subbatch"):
                        raise ValueError("permute_batch forbidden inside PackedMixtureNode sub-batch.")
                    x = apply_channel_intervention(x, spec)
            state.data["latent"] = x
            return state

    strict_mix = ProcessGraph(
        name="StrictMixInt",
        outputs={"latent"},
        graph=[PackedMixtureNode(families={"a": _StrictLeaf(), "b": _StrictLeaf()}, output_keys={"latent"})],
    )
    with pytest.raises(ValueError, match="permute_batch"):
        strict_mix(
            8,
            torch.device("cpu"),
            rng=torch.Generator().manual_seed(5),
            interventions=(InterventionSpec(target_channel=1, mode="permute_batch"),),
        )

    # permute_batch SUCCEEDS on build_tier1_covariate_pipeline when targeting downstream CovariateEffectsNode!
    cov_pipe = build_tier1_covariate_pipeline(seq_len=64, history_len=32, num_targets=2, num_covariates=5)
    cov_fact = cov_pipe(batch_size=8, device=torch.device("cpu"), batch_seed=19)["clean"]
    cov_perm = cov_pipe(
        batch_size=8,
        device=torch.device("cpu"),
        batch_seed=19,
        interventions=(InterventionSpec(target_channel=6, mode="permute_batch"),),
    )["clean"]
    assert float((cov_perm.x[:, :2, :] - cov_fact.x[:, :2, :]).abs().max().item()) == 0.0
    assert float((cov_perm.x[:, 6, :] - cov_fact.x[:, 6, :]).abs().max().item()) > 0.0

    # Typo in node_name fails fast instead of silently returning factual output.
    with pytest.raises(ValueError, match="did not match"):
        cov_pipe(
            batch_size=8,
            device=torch.device("cpu"),
            batch_seed=19,
            interventions=(InterventionSpec(target_channel=6, mode="zero", node_name="typo_node"),),
        )

    # Switch / Parallel / Scope propagate interventions cleanly.
    sw_proc = ProcessGraph(
        name="SwInt",
        outputs={"latent"},
        graph=[
            _AssignFlag(),
            Switch(label_key="flag", cases={0: _Leaf(), 1: _Leaf()}),
        ],
    )
    sw_out = sw_proc(
        4,
        torch.device("cpu"),
        rng=torch.Generator().manual_seed(6),
        interventions=(InterventionSpec(target_channel=0, mode="constant", value=3.0),),
    )
    assert sw_out.latent is not None and torch.all(sw_out.latent[:, 0, :] == 3.0)

    par_proc = ProcessGraph(
        name="ParInt",
        outputs={"centers"},
        graph=[
            Parallel(branches={"left": _Leaf()}),
            _CopyFromScoped("left.latent"),
        ],
    )
    par_out = par_proc(
        4,
        torch.device("cpu"),
        rng=torch.Generator().manual_seed(7),
        interventions=(InterventionSpec(target_channel=0, mode="constant", value=4.0),),
    )
    assert torch.all(par_out.centers == 4.0)

    scope_proc = ProcessGraph(
        name="ScopeInt",
        outputs={"centers"},
        graph=[
            Scope(prefix="sub", op=_Leaf()),
            _CopyFromScoped("sub.latent"),
        ],
    )
    scope_out = scope_proc(
        4,
        torch.device("cpu"),
        rng=torch.Generator().manual_seed(8),
        interventions=(InterventionSpec(target_channel=0, mode="constant", value=5.0),),
    )
    assert torch.all(scope_out.centers == 5.0)

    # CurriculumProcess forwards interventions and logs them in meta.
    curr = CurriculumProcess(
        stages={"s0": proc_mix},
        schedule=CurriculumSchedule(stage_names=["s0"], breakpoints=[(0, [1.0])]),
        stage_label_key="stage",
        initial_step=0,
    )
    curr_out = curr(
        4,
        torch.device("cpu"),
        rng=torch.Generator().manual_seed(9),
        interventions=(InterventionSpec(target_channel=0, mode="constant", value=2.5),),
    )
    assert curr_out.latent is not None and torch.all(curr_out.latent[:, 0, :] == 2.5)
    assert curr_out.meta["interventions"][0]["value"] == 2.5

    # Reject non-tuple interventions cleanly.
    with pytest.raises(TypeError, match="tuple"):
        SynthPipeline(process=proc_mix, views={"clean": DenseLatentView()})(
            batch_size=4,
            device=torch.device("cpu"),
            interventions=[InterventionSpec(target_channel=0, mode="zero")],  # type: ignore[arg-type]
        )


class _AssignFlag(ProcessOp):
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        state.y["flag"] = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=state.device)
        return state


class _CopyFromScoped(ProcessOp):
    def __init__(self, key: str) -> None:
        super().__init__()
        self.key = key

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        state.data["centers"] = state.data[self.key][:, 0, :]
        return state


def test_tier1_covariate_pipeline_end_to_end_interventions() -> None:
    pipe = build_tier1_covariate_pipeline(seq_len=64, history_len=32, num_targets=2, num_covariates=5)
    fact = pipe(batch_size=8, device=torch.device("cpu"), batch_seed=999)["clean"]
    cf_decoy = pipe(
        batch_size=8,
        device=torch.device("cpu"),
        batch_seed=999,
        interventions=(InterventionSpec(target_channel=6, mode="constant", value=11.0),),
    )["clean"]
    assert float((cf_decoy.x[:, :2, :] - fact.x[:, :2, :]).abs().max().item()) == 0.0
    assert float((cf_decoy.x[:, 6, :] - fact.x[:, 6, :]).abs().max().item()) > 0.0


def test_review_regressions_binary_invalidation_scm_guard_packed_link_and_equality() -> None:
    # 1. InterventionSpec equality safe for replace_tensor, rejects NaN, supports .to(device).
    rep = torch.zeros((2, 4), dtype=torch.float32)
    s_a = InterventionSpec(target_channel=0, mode="replace_tensor", replacement=rep.clone())
    s_b = InterventionSpec(target_channel=0, mode="replace_tensor", replacement=rep.clone())
    assert s_a == s_b
    assert s_a.to("cpu") == s_b
    with pytest.raises(ValueError, match="finite"):
        InterventionSpec(target_channel=0, mode="replace_tensor", replacement=torch.tensor([0.0, float("nan")]))

    # 2. Non-binary intervention clears is_binary on transformed channel.
    pipe_bin = _make_fixed_pipeline(
        seq_len=64,
        history_len=32,
        num_targets=1,
        roles=("genuine_driver", "independent_decoy"),
        channel_families=("promo", "promo"),
    )
    cf_nonbin = pipe_bin(
        batch_size=8,
        device=torch.device("cpu"),
        batch_seed=17,
        interventions=(InterventionSpec(target_channel=1, mode="constant", value=9.0),),
    )["clean"]
    assert cf_nonbin.contract is not None
    assert not bool(cf_nonbin.contract.is_binary[:, 1].any().item())
    assert bool(cf_nonbin.contract.is_binary[:, 2].all().item())

    # 3. do(target) fails fast downstream of CausalLaggedSCMNode / Functional / Linear / Regime / Cointegration / Nested PackedMixtureNode.
    from aiono import (
        CointegrationCouplingNode,
        CointegrationRootNode,
        FunctionalCouplingNode,
        LinearFactorCouplingNode,
        RegimeCouplingNode,
    )

    for coupling_node in (
        FunctionalCouplingNode(tail_shock_prob=0.0),
        LinearFactorCouplingNode(mode="power_law"),
        RegimeCouplingNode(lag=1),
        CointegrationCouplingNode(),
        CointegrationCouplingNode(preserve_residuals=True, history_len=32),
    ):
        class _TargetRoot(ProcessOp):
            def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
                x = torch.randn((state.batch_size, 2, 96), generator=rng, device=state.device)
                state.data["latent"] = x
                state.data["channel_contract"] = ChannelContract.default_univariate(
                    state.batch_size, 2, 96, state.device
                )
                return state

        c_pipe = SynthPipeline(
            process=ProcessGraph(
                name=f"Guard_{coupling_node.__class__.__name__}",
                outputs={"latent", "channel_contract"},
                graph=[
                    _TargetRoot(),
                    coupling_node,
                    LinkedDriversNode(seq_len=64, history_len=32, roles=SUPPORTED_COVARIATE_ROLES),
                    CovariateEffectsNode(history_len=32),
                ],
            ),
            views={"clean": DenseLatentView()},
        )
        with pytest.raises(ValueError, match="target-target coupling"):
            c_pipe(
                batch_size=8,
                device=torch.device("cpu"),
                batch_seed=7,
                interventions=(InterventionSpec(target_channel=0, mode="shift", value=5.0),),
            )

    # CointegrationRootNode and nested PackedMixtureNode also trigger the do(target) guard.
    root_coint_pipe = SynthPipeline(
        process=ProcessGraph(
            name="Guard_CointRoot",
            outputs={"latent", "channel_contract"},
            graph=[
                CointegrationRootNode(seq_len=64, history_len=32, channels=2, rank=1),
                LinkedDriversNode(seq_len=64, history_len=32, roles=SUPPORTED_COVARIATE_ROLES),
                CovariateEffectsNode(history_len=32),
            ],
        ),
        views={"clean": DenseLatentView()},
    )
    with pytest.raises(ValueError, match="target-target coupling"):
        root_coint_pipe(
            batch_size=8,
            device=torch.device("cpu"),
            batch_seed=7,
            interventions=(InterventionSpec(target_channel=0, mode="shift", value=5.0),),
        )

    class _NestedRoot(ProcessOp):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            x = torch.randn((state.batch_size, 2, 96), generator=rng, device=state.device)
            state.data["latent"] = x
            state.data["channel_contract"] = ChannelContract.default_univariate(
                state.batch_size, 2, 96, state.device
            )
            return state

    nested_pipe = SynthPipeline(
        process=ProcessGraph(
            name="Guard_NestedPacked",
            outputs={"latent", "channel_contract"},
            graph=[
                _NestedRoot(),
                PackedMixtureNode(
                    families={
                        "outer": PackedMixtureNode(
                            families={"inner": FunctionalCouplingNode(tail_shock_prob=0.0)},
                            family_key="inner_fam",
                            output_keys={"latent", "channel_contract"},
                        )
                    },
                    family_key="outer_fam",
                    output_keys={"latent", "channel_contract"},
                ),
                LinkedDriversNode(seq_len=64, history_len=32, roles=SUPPORTED_COVARIATE_ROLES),
                CovariateEffectsNode(history_len=32),
            ],
        ),
        views={"clean": DenseLatentView()},
    )
    with pytest.raises(ValueError, match="target-target coupling"):
        nested_pipe(
            batch_size=8,
            device=torch.device("cpu"),
            batch_seed=7,
            interventions=(InterventionSpec(target_channel=0, mode="shift", value=5.0),),
        )

    # Codex H1 regression: future-only replace_tensor values must NOT leak via is_binary into NormalizeView history!
    from aiono import NormalizeView, build_v21_covariate_pipeline

    v21 = build_v21_covariate_pipeline(
        seq_len=64, history_len=32, num_targets=4, active_channels_range=(2, 4),
        permute_channels=False, origin_frac_range=(0.5, 0.5),
    )
    rep_zero = torch.zeros((64, 96), dtype=torch.float32)
    rep_two = rep_zero.clone()
    rep_two[6, -1] = 2.0
    obs_z = v21(
        batch_size=64,
        device=torch.device("cpu"),
        batch_seed=2026,
        interventions=(InterventionSpec(target_channel=9, mode="replace_tensor", replacement=rep_zero, t_start=64),),
    )["clean"]
    obs_t = v21(
        batch_size=64,
        device=torch.device("cpu"),
        batch_seed=2026,
        interventions=(InterventionSpec(target_channel=9, mode="replace_tensor", replacement=rep_two, t_start=64),),
    )["clean"]
    assert torch.equal(obs_z.contract.is_binary, obs_t.contract.is_binary)
    mi_z = ModelInput.from_observation(NormalizeView()(obs_z))
    mi_t = ModelInput.from_observation(NormalizeView()(obs_t))
    torch.testing.assert_close(mi_z.x, mi_t.x, rtol=0.0, atol=0.0)

    # permute_batch propagates donor is_binary per destination row (no binary-declared nonbinary rows).
    obs_pb = v21(
        batch_size=64,
        device=torch.device("cpu"),
        batch_seed=2026,
        interventions=(InterventionSpec(target_channel=9, mode="permute_batch"),),
    )["clean"]
    assert obs_pb.contract is not None
    bin_rows = obs_pb.contract.is_binary[:, 9]
    if bool(bin_rows.any().item()):
        bin_vals = obs_pb.x[bin_rows, 9, :]
        assert bool(torch.all((bin_vals == 0.0) | (bin_vals == 1.0)).item())

    pipe_scm = build_tier1_covariate_pipeline(seq_len=64, history_len=32, num_targets=2, num_covariates=5, with_coupling=True)
    with pytest.raises(ValueError, match="CausalLaggedSCMNode"):
        # Use a batch_seed where at least one row selects scm coupling family.
        for seed in range(1, 30):
            pipe_scm(
                batch_size=16,
                device=torch.device("cpu"),
                batch_seed=seed,
                interventions=(InterventionSpec(target_channel=0, mode="shift", value=5.0),),
            )

    # 4. CovariateEffectsNode inside PackedMixtureNode slices nested _covariate_link_state cleanly.
    class _UnitTarget(ProcessOp):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            x = torch.randn((state.batch_size, 2, 96), generator=rng, device=state.device)
            state.data["latent"] = x
            state.data["channel_contract"] = ChannelContract.default_univariate(
                state.batch_size, 2, 96, state.device
            )
            return state

    packed_cov = ProcessGraph(
        name="PackedCovEffects",
        outputs={"latent", "channel_contract"},
        graph=[
            _UnitTarget(),
            LinkedDriversNode(seq_len=64, history_len=32, roles=SUPPORTED_COVARIATE_ROLES),
            PackedMixtureNode(
                families={
                    "add": CovariateEffectsNode(history_len=32, modes=("additive_shift",)),
                    "reb": CovariateEffectsNode(history_len=32, modes=("rebound",)),
                },
                output_keys={"latent", "channel_contract"},
                family_key="eff_fam",
                history_len=32,
            ),
        ],
    )
    ls = packed_cov(16, torch.device("cpu"), rng=torch.Generator().manual_seed(13))
    assert ls.latent is not None and ls.latent.shape == (16, 7, 96)
    assert torch.isfinite(ls.latent).all()
    assert "covariate_effects" in next(
        iter(ls.meta["packed_mixtures"]["eff_fam"]["family_meta"].values())
    )
