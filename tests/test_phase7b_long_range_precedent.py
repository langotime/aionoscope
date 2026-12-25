"""Comprehensive CPU tests for Phase 7B: O(L) 3D sparse LongRangePrecedentNode."""

from __future__ import annotations

import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import aiono
from aiono import (
    COVARIATE_ROLE_TO_ID,
    DenseLatentView,
    FutureCutoffView,
    InterventionSpec,
    LONG_RANGE_ROLE_DISTRACTOR,
    LONG_RANGE_ROLE_GENUINE,
    LongRangePrecedentNode,
    ModelInput,
    PackedMixtureNode,
    ProcessGraph,
    SUPPORTED_LONG_RANGE_EFFECT_MODES,
    SuperBatchPool,
    SynthPipeline,
    VariatePermutationView,
    ViewChain,
    build_v2_long_range_precedent_pipeline,
    extract_grouped_supervision,
    shuffle_covariates_matched,
    to_grouped_forecast_batch,
)
from aiono.processes.graph import ProcessState


def _make_gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def _run_node(
    node: LongRangePrecedentNode,
    *,
    batch_size: int = 4,
    seed: int = 123,
    interventions: tuple[InterventionSpec, ...] | None = None,
) -> ProcessState:
    graph = ProcessGraph(
        name="LongRangeTest",
        outputs={"latent", "channel_contract"},
        graph=node,
    )
    latent_state = graph(
        batch_size=batch_size,
        device=torch.device("cpu"),
        rng=_make_gen(seed),
        interventions=interventions,
    )
    assert latent_state.latent is not None
    data = {"latent": latent_state.latent}
    if latent_state.contract is not None:
        data["channel_contract"] = latent_state.contract
    return ProcessState(
        batch_size=batch_size,
        device=latent_state.latent.device,
        data=data,
        y=latent_state.y,
        meta=latent_state.meta,
        interventions=interventions,
    )


class _MaxRankDispatchMode(TorchDispatchMode):
    """Track max tensor rank and temporary allocation sizes during forward execution."""

    def __init__(self, *, max_temp_numel: int | None = None) -> None:
        super().__init__()
        self.max_ndim = 0
        self.high_rank_ops: list[tuple[str, tuple[int, ...]]] = []
        self.oversized_temps: list[tuple[str, tuple[int, ...]]] = []
        self._max_temp_numel = max_temp_numel

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        fname = str(func)

        def _visit(obj) -> None:
            if isinstance(obj, torch.Tensor):
                if obj.ndim > self.max_ndim:
                    self.max_ndim = obj.ndim
                if obj.ndim >= 4:
                    self.high_rank_ops.append((fname, tuple(obj.shape)))
                if (
                    self._max_temp_numel is not None
                    and obj.numel() > self._max_temp_numel
                    and "zeros.default" not in fname
                    and "ones.default" not in fname
                    and "full.default" not in fname
                    and "copy" not in fname
                    and "slice" not in fname
                    and "select" not in fname
                ):
                    self.oversized_temps.append((fname, tuple(obj.shape)))
            elif isinstance(obj, (tuple, list)):
                for item in obj:
                    _visit(item)

        _visit(out)
        return out


def test_public_exports() -> None:
    for name in (
        "LongRangePrecedentNode",
        "SUPPORTED_LONG_RANGE_EFFECT_MODES",
        "LONG_RANGE_ROLE_GENUINE",
        "LONG_RANGE_ROLE_DISTRACTOR",
        "build_v2_long_range_precedent_pipeline",
    ):
        assert hasattr(aiono, name)
        assert name in aiono.__all__


def test_construction_validation_fail_fast() -> None:
    with pytest.raises(ValueError, match="seq_len"):
        LongRangePrecedentNode(seq_len=8, horizon=2, distance_range=(4, 6), width_range=(1, 2))
    with pytest.raises(ValueError, match="horizon"):
        LongRangePrecedentNode(seq_len=256, horizon=256, distance_range=(10, 100), width_range=(1, 4))
    with pytest.raises(ValueError, match="minimum origin"):
        LongRangePrecedentNode(seq_len=256, horizon=200, distance_range=(10, 100), width_range=(1, 64))
    with pytest.raises(ValueError, match="minimum horizon"):
        LongRangePrecedentNode(seq_len=256, horizon=32, distance_range=(10, 100), width_range=(1, 64))
    with pytest.raises(ValueError, match="distance_range\\[0\\]"):
        LongRangePrecedentNode(seq_len=128, horizon=32, distance_range=(120, 200), width_range=(1, 16))
    with pytest.raises(ValueError, match="exceeds distance_range\\[1\\]"):
        LongRangePrecedentNode(seq_len=512, horizon=128, distance_range=(10, 32), width_range=(1, 64))
    with pytest.raises(ValueError, match="output_dtype"):
        LongRangePrecedentNode(
            seq_len=512, horizon=128, distance_range=(64, 256), width_range=(1, 16), output_dtype=torch.float16
        )
    with pytest.raises(ValueError, match="dip_alpha_range"):
        LongRangePrecedentNode(
            seq_len=512, horizon=128, distance_range=(64, 256), width_range=(1, 16), dip_alpha_range=(0.1, 0.9)
        )
    with pytest.raises(ValueError, match="extra_hist_events_range"):
        LongRangePrecedentNode(
            seq_len=1024,
            horizon=256,
            distance_range=(64, 512),
            width_range=(4, 16),
            extra_hist_events_range=(2, 2),
        )
    with pytest.raises(ValueError, match="extra_hist_events_range"):
        LongRangePrecedentNode(
            seq_len=2048,
            horizon=256,
            distance_range=(2040, 2040),
            width_range=(8, 8),
            extra_hist_events_range=(2, 2),
        )
    with pytest.raises(ValueError, match="minimum horizon"):
        LongRangePrecedentNode(
            seq_len=1024, horizon=None, origin_frac_range=(0.90, 0.96), distance_range=(64, 256), width_range=(1, 64)
        )
    # Zero distractors must be accepted cleanly.
    node_zero_dist = LongRangePrecedentNode(
        seq_len=512,
        horizon=128,
        num_distractor_precedents=0,
        distance_range=(64, 256),
        width_range=(1, 16),
        extra_hist_events_range=(0, 0),
    )
    st = _run_node(node_zero_dist, batch_size=2, seed=7)
    assert st.data["latent"].shape == (2, 4, 512)
    assert st.y["covariate_roles"].shape == (2, 2)


def test_chunk_size_invariance_signal_events_and_contract() -> None:
    kwargs = dict(
        seq_len=8192,
        horizon=1024,
        num_targets=2,
        num_genuine_precedents=2,
        num_distractor_precedents=2,
        distance_range=(64, 7000),
        width_range=(2, 24),
        extra_hist_events_range=(0, 3),
        decay_tau_range=(4.0, 30.0),
        background_seasonal_prob=0.8,
        background_drift_std=0.25,
        output_dtype=torch.float32,
    )
    ref = _run_node(LongRangePrecedentNode(chunk_size=8192, **kwargs), batch_size=6, seed=99)
    assert bool(ref.meta["long_range_precedent"]["extra_hist_valid"].any().item())
    for cs in (512, 1931):
        cur = _run_node(LongRangePrecedentNode(chunk_size=cs, **kwargs), batch_size=6, seed=99)
        diff = float((cur.data["latent"] - ref.data["latent"]).abs().max().item())
        assert diff < 1e-6, f"chunk_size={cs} diverged: max_diff={diff}"
        c_ref = ref.data["channel_contract"]
        c_cur = cur.data["channel_contract"]
        assert torch.equal(c_ref.origin, c_cur.origin)
        assert torch.equal(c_ref.target_mask, c_cur.target_mask)
        assert torch.equal(c_ref.known_future_mask, c_cur.known_future_mask)
        assert torch.equal(c_ref.is_binary, c_cur.is_binary)
        assert torch.equal(cur.y["covariate_roles"], ref.y["covariate_roles"])
        m_ref = ref.meta["long_range_precedent"]
        m_cur = cur.meta["long_range_precedent"]
        for k in m_ref:
            if k == "chunk_size":
                continue
            vr, vc = m_ref[k], m_cur[k]
            if isinstance(vr, torch.Tensor):
                assert torch.equal(vr, vc), f"meta[{k}] differed for chunk_size={cs}"
            else:
                assert vr == vc, f"meta[{k}] differed for chunk_size={cs}"


def test_zero_4d_allocations_in_forward() -> None:
    node = LongRangePrecedentNode(
        seq_len=4096,
        horizon=256,
        chunk_size=256,
        distance_range=(64, 3600),
        width_range=(1, 32),
        extra_hist_events_range=(0, 1),
    )
    graph = ProcessGraph(
        name="RankAudit",
        outputs={"latent", "channel_contract"},
        graph=node,
    )
    # No temporary op (incl. finiteness checks) may materialize full-L tensors: max_temp=3072 < seq_len=4096.
    max_temp = 2 * 6 * 256
    with _MaxRankDispatchMode(max_temp_numel=max_temp) as mode:
        graph(batch_size=2, device=torch.device("cpu"), rng=_make_gen(11))
    assert mode.max_ndim <= 3, f"Found 4D+ allocations: {mode.high_rank_ops[:10]}"
    assert not mode.oversized_temps, f"Found full-L temporaries: {mode.oversized_temps[:10]}"
    # Construct InterventionSpec outside dispatch auditing so only forward() allocations are measured.
    rep_full = torch.zeros((2, 4096), dtype=torch.float32)
    rep_full[:, 100:700] = 0.5
    rep_spec = InterventionSpec(
        target_channel=2,
        mode="replace_tensor",
        replacement=rep_full,
        t_start=100,
        t_end=700,
    )
    with _MaxRankDispatchMode(max_temp_numel=max_temp) as mode_int:
        graph(
            batch_size=2,
            device=torch.device("cpu"),
            rng=_make_gen(11),
            interventions=(rep_spec,),
        )
    assert mode_int.max_ndim <= 3, f"Found 4D+ intervention allocations: {mode_int.high_rank_ops[:10]}"
    assert not mode_int.oversized_temps, f"Found full-L intervention temps: {mode_int.oversized_temps[:10]}"


def test_counter_normal_statistics() -> None:
    from aiono.processes.long_range import _counter_normal_chunk_f64

    z_full = _counter_normal_chunk_f64(
        seed=314159, batch_size=2, channels=2, t_start=0, t_end=8192, device=torch.device("cpu")
    )
    z_part1 = _counter_normal_chunk_f64(
        seed=314159, batch_size=2, channels=2, t_start=0, t_end=1337, device=torch.device("cpu")
    )
    z_part2 = _counter_normal_chunk_f64(
        seed=314159, batch_size=2, channels=2, t_start=1337, t_end=8192, device=torch.device("cpu")
    )
    assert torch.equal(z_full, torch.cat([z_part1, z_part2], dim=-1))
    assert abs(float(z_full.mean().item())) < 0.03
    assert abs(float(z_full.std().item()) - 1.0) < 0.03
    lag1 = float((z_full[..., :-1] * z_full[..., 1:]).mean().item())
    assert abs(lag1) < 0.03


def test_d_first_log_uniform_and_strictly_earlier_extras() -> None:
    seq_len = 16_384
    horizon = 512
    node = LongRangePrecedentNode(
        seq_len=seq_len,
        horizon=horizon,
        num_targets=2,
        num_genuine_precedents=4,
        num_distractor_precedents=4,
        chunk_size=4096,
        distance_range=(100, 10_000),
        width_range=(4, 16),
        extra_hist_events_range=(1, 2),
        post_event_prob=0.85,
    )
    st = _run_node(node, batch_size=64, seed=2026)
    meta = st.meta["long_range_precedent"]
    dists = meta["primary_distances"].double()  # [B, C_cov]
    nearest = meta["nearest_precedent_distances"]
    assert torch.equal(dists.long(), nearest)

    # Exact log-uniform decade coverage across [10^2, 10^3) and [10^3, 10^4).
    frac_dec1 = float((dists < 1000.0).double().mean().item())
    frac_dec2 = float((dists >= 1000.0).double().mean().item())
    assert 0.42 < frac_dec1 < 0.58, f"decade 10^2..10^3 skewed: {frac_dec1}"
    assert 0.42 < frac_dec2 < 0.58, f"decade 10^3..10^4 skewed: {frac_dec2}"

    # No pile-up at origin - width boundary.
    origin = meta["origin"][:, None]
    widths = meta["event_widths"]
    at_boundary = (meta["primary_hist_starts"] == (origin - widths)).double().mean().item()
    assert at_boundary < 0.05, f"boundary pile-up detected: {at_boundary}"

    # No post_fires leakage into primary_hist_starts distribution.
    pf = meta["post_fires"]
    h_true = meta["primary_hist_starts"][pf].double().mean().item()
    h_false = meta["primary_hist_starts"][~pf].double().mean().item()
    assert abs(h_true - h_false) < 1200.0

    # Extra historical events strictly precede primary_hist_starts by >= width + eff_tail.
    ext_s = meta["extra_hist_starts"]
    ext_v = meta["extra_hist_valid"]
    eff_tail = meta["eff_tail"]
    prim_s = meta["primary_hist_starts"]
    min_gap = widths + eff_tail
    for k in range(ext_s.shape[-1]):
        v_k = ext_v[:, :, k]
        assert torch.all(ext_s[:, :, k][v_k] >= 0)
        assert torch.all(ext_s[:, :, k][v_k] + min_gap[v_k] <= prim_s[v_k])
        if k > 0:
            both = ext_v[:, :, k - 1] & v_k
            assert torch.all(ext_s[:, :, k - 1][both] + min_gap[both] <= ext_s[:, :, k][both])
    assert torch.equal(meta["num_hist_events"], 1 + ext_v.long().sum(dim=-1))

    # Matched genuine vs distractor prevalence & widths.
    gen_d = dists[:, :4]
    dist_d = dists[:, 4:]
    assert abs(float(gen_d.log().mean().item()) - float(dist_d.log().mean().item())) < 0.25
    assert abs(float(widths[:, :4].double().mean().item()) - float(widths[:, 4:].double().mean().item())) < 1.5
    assert abs(float(pf[:, :4].double().mean().item()) - float(pf[:, 4:].double().mean().item())) < 0.1


def test_causal_interventions_all_modes_and_parity() -> None:
    kwargs = dict(
        seq_len=2048,
        horizon=256,
        num_targets=2,
        num_genuine_precedents=2,
        num_distractor_precedents=2,
        chunk_size=512,
        distance_range=(64, 512),
        width_range=(8, 16),
        extra_hist_events_range=(0, 1),
        decay_tau_range=(4.0, 20.0),
        post_event_prob=1.0,
        node_name="lr_node",
    )
    node = LongRangePrecedentNode(**kwargs)
    fact = _run_node(node, batch_size=4, seed=55)
    x_fact = fact.data["latent"]
    meta = fact.meta["long_range_precedent"]

    # 1. Distractor zero intervention leaves targets identically unchanged (0.0).
    cf_dist = _run_node(
        node,
        batch_size=4,
        seed=55,
        interventions=(InterventionSpec(target_channel=4, mode="zero", node_name="lr_node"),),
    )
    assert float((cf_dist.data["latent"][:, :2, :] - x_fact[:, :2, :]).abs().max().item()) == 0.0
    assert cf_dist.meta["long_range_precedent"]["intervened"] is True

    # 2. Genuine zero intervention produces > 0 target shift strictly for t >= earliest event start.
    cf_gen = _run_node(
        node,
        batch_size=4,
        seed=55,
        interventions=(InterventionSpec(target_channel=2, mode="zero", node_name="lr_node"),),
    )
    tgt_diff = (cf_gen.data["latent"][:, :2, :] - x_fact[:, :2, :]).abs()
    assert float(tgt_diff.max().item()) > 0.1
    for b in range(4):
        cand_starts = [int(meta["primary_hist_starts"][b, 0].item())]
        for k in range(meta["extra_hist_valid"].shape[-1]):
            if bool(meta["extra_hist_valid"][b, 0, k].item()):
                cand_starts.append(int(meta["extra_hist_starts"][b, 0, k].item()))
        earliest = min(cand_starts)
        if earliest > 0:
            assert float(tgt_diff[b, :, :earliest].max().item()) == 0.0

    # 3. Sparse factual vs chunked causal equation parity: scale(1.0) and replace_tensor(factual_u).
    cf_scale1 = _run_node(
        node,
        batch_size=4,
        seed=55,
        interventions=(InterventionSpec(target_channel=2, mode="scale", value=1.0, node_name="lr_node"),),
    )
    assert float((cf_scale1.data["latent"] - x_fact).abs().max().item()) < 1e-5
    assert bool(cf_scale1.data["channel_contract"].is_binary[:, 2].all().item())

    factual_u = x_fact[:, 2, :].clone()
    cf_rep_fact = _run_node(
        node,
        batch_size=4,
        seed=55,
        interventions=(
            InterventionSpec(target_channel=2, mode="replace_tensor", replacement=factual_u, node_name="lr_node"),
        ),
    )
    assert float((cf_rep_fact.data["latent"] - x_fact).abs().max().item()) < 1e-5
    # Floating-point replace_tensor MUST clear is_binary without inspecting values.
    assert not bool(cf_rep_fact.data["channel_contract"].is_binary[:, 2].any().item())

    # 4. Remaining intervention modes (constant, shift, permute_batch, partial window, bool replace).
    for spec in (
        InterventionSpec(target_channel=2, mode="constant", value=1.0, t_start=100, t_end=300),
        InterventionSpec(target_channel=2, mode="shift", value=0.5, t_start=200, t_end=400),
        InterventionSpec(target_channel=2, mode="permute_batch"),
        InterventionSpec(
            target_channel=2,
            mode="replace_tensor",
            replacement=torch.zeros(2048, dtype=torch.bool),
            t_start=50,
            t_end=250,
        ),
    ):
        cf = _run_node(node, batch_size=4, seed=55, interventions=(spec,))
        assert torch.isfinite(cf.data["latent"]).all()
        if spec.mode == "shift":
            assert not bool(cf.data["channel_contract"].is_binary[:, 2].any().item())
        if spec.mode == "replace_tensor" and spec.replacement is not None and spec.replacement.dtype == torch.bool:
            assert bool(cf.data["channel_contract"].is_binary[:, 2].all().item())

    # 5. Partial-window zero splits pulse cleanly and leaves pre-window & untouched pulse intact.
    p_start = int(meta["primary_hist_starts"][0, 0].item())
    p_w = int(meta["event_widths"][0, 0].item())
    cf_part = _run_node(
        node,
        batch_size=4,
        seed=55,
        interventions=(
            InterventionSpec(target_channel=2, mode="zero", t_start=p_start + 2, t_end=p_start + 5),
        ),
    )
    assert float((cf_part.data["latent"][0, :, : p_start + 2] - x_fact[0, :, : p_start + 2]).abs().max().item()) == 0.0
    assert torch.all(cf_part.data["latent"][0, 2, p_start + 2 : p_start + 5] == 0.0)
    assert torch.all(cf_part.data["latent"][0, 2, p_start : p_start + 2] == 1.0)
    assert torch.all(cf_part.data["latent"][0, 2, p_start + 5 : p_start + p_w] == 1.0)
    tgt0 = int(meta["target_assignment"][0, 0].item())
    assert float((cf_part.data["latent"][0, tgt0, p_start + 2 : p_start + 5] - x_fact[0, tgt0, p_start + 2 : p_start + 5]).abs().max().item()) > 0.1

    # 5b. Empty [t, t) window is a no-op (preserves is_binary and intervened=False).
    cf_empty = _run_node(
        node,
        batch_size=4,
        seed=55,
        interventions=(
            InterventionSpec(target_channel=2, mode="shift", value=0.5, t_start=11, t_end=11, node_name="lr_node"),
        ),
    )
    assert torch.equal(cf_empty.data["latent"], x_fact)
    assert bool(cf_empty.data["channel_contract"].is_binary[:, 2].all().item())
    assert cf_empty.meta["long_range_precedent"]["intervened"] is False

    # 5c. Exact value verification on constant, shift, and permute_batch modes.
    cf_const = _run_node(
        node,
        batch_size=4,
        seed=55,
        interventions=(InterventionSpec(target_channel=2, mode="constant", value=1.0, t_start=100, t_end=220),),
    )
    assert torch.all(cf_const.data["latent"][:, 2, 100:220] == 1.0)
    assert torch.equal(cf_const.data["latent"][:, :, :100], x_fact[:, :, :100])
    cf_shift = _run_node(
        node,
        batch_size=4,
        seed=55,
        interventions=(InterventionSpec(target_channel=2, mode="shift", value=0.5, t_start=100, t_end=220),),
    )
    assert torch.allclose(cf_shift.data["latent"][:, 2, 100:220], x_fact[:, 2, 100:220] + 0.5, atol=1e-6)
    assert torch.equal(cf_shift.data["latent"][:, :, :100], x_fact[:, :, :100])
    cf_perm = _run_node(
        node,
        batch_size=8,
        seed=55,
        interventions=(InterventionSpec(target_channel=2, mode="permute_batch"),),
    )
    fact_8 = _run_node(node, batch_size=8, seed=55)
    assert not torch.equal(cf_perm.data["latent"][:, 2, :], fact_8.data["latent"][:, 2, :])
    sorted_orig = sorted(tuple(fact_8.data["latent"][b, 2].tolist()) for b in range(8))
    sorted_perm = sorted(tuple(cf_perm.data["latent"][b, 2].tolist()) for b in range(8))
    assert sorted_orig == sorted_perm

    # 5d. Chunk-size invariance under active partial-window interventions straddling chunk boundaries.
    int_spec = (
        InterventionSpec(target_channel=2, mode="shift", value=0.75, t_start=190, t_end=530),
        InterventionSpec(target_channel=3, mode="permute_batch"),
    )
    ci_a = _run_node(LongRangePrecedentNode(**{**kwargs, "chunk_size": 193}), batch_size=4, seed=55, interventions=int_spec)
    ci_b = _run_node(LongRangePrecedentNode(**{**kwargs, "chunk_size": 512}), batch_size=4, seed=55, interventions=int_spec)
    assert torch.allclose(ci_a.data["latent"], ci_b.data["latent"], atol=1e-5, rtol=1e-5)

    # 6. Reject do(target), unknown node_name, and permute_batch inside PackedMixtureNode.
    with pytest.raises(ValueError, match="do\\(target\\)"):
        _run_node(node, batch_size=2, seed=55, interventions=(InterventionSpec(target_channel=0, mode="zero"),))
    with pytest.raises(ValueError, match="did not match"):
        _run_node(
            node,
            batch_size=2,
            seed=55,
            interventions=(InterventionSpec(target_channel=2, mode="zero", node_name="wrong_node"),),
        )
    mix = PackedMixtureNode(
        families={
            "a": LongRangePrecedentNode(**kwargs),
            "b": LongRangePrecedentNode(**kwargs),
        },
        weights=(0.5, 0.5),
        output_keys=("latent", "channel_contract"),
    )
    mix_graph = ProcessGraph(name="MixGuard", outputs={"latent", "channel_contract"}, graph=mix)
    with pytest.raises(ValueError, match="PackedMixtureNode sub-batch"):
        mix_graph(
            batch_size=4,
            device=torch.device("cpu"),
            rng=_make_gen(55),
            interventions=(InterventionSpec(target_channel=2, mode="permute_batch"),),
        )


def test_isolated_additive_and_multiplicative_signatures_and_overlap_determinism() -> None:
    # Isolated per-mode check: factual minus do(genuine, zero) recovers identical hist & post signatures.
    for mode_name in SUPPORTED_LONG_RANGE_EFFECT_MODES:
        node = LongRangePrecedentNode(
            seq_len=2048,
            horizon=256,
            num_targets=1,
            num_genuine_precedents=1,
            num_distractor_precedents=0,
            chunk_size=512,
            distance_range=(512, 1024),
            width_range=(6, 6),
            extra_hist_events_range=(0, 0),
            post_event_prob=1.0,
            effect_modes=(mode_name,),
            dip_baseline_offset=3.5,
        )
        fact = _run_node(node, batch_size=2, seed=77)
        zero = _run_node(
            node,
            batch_size=2,
            seed=77,
            interventions=(InterventionSpec(target_channel=1, mode="zero"),),
        )
        xf = fact.data["latent"][0, 0].double()
        xz = zero.data["latent"][0, 0].double()
        meta = fact.meta["long_range_precedent"]
        hs = int(meta["primary_hist_starts"][0, 0].item())
        ps = int(meta["post_starts"][0, 0].item())
        if mode_name == "multiplicative_dip":
            expected_factor = 1.0 + max(
                -0.7, min(1.5, float(meta["effect_signs"][0, 0] * meta["dip_alphas"][0, 0]))
            )
            hist_ratio = xf[hs : hs + 6] / xz[hs : hs + 6]
            post_ratio = xf[ps : ps + 6] / xz[ps : ps + 6]
            assert torch.allclose(hist_ratio, torch.full_like(hist_ratio, expected_factor), atol=1e-4)
            assert torch.allclose(post_ratio, torch.full_like(post_ratio, expected_factor), atol=1e-4)
        else:
            hist_delta = xf[hs : hs + 24] - xz[hs : hs + 24]
            post_delta = xf[ps : ps + 24] - xz[ps : ps + 24]
            assert torch.allclose(hist_delta, post_delta, atol=1e-4)

    # Multiple overlapping genuine channels targeting 1 target (bfloat16 accumulation in fp64).
    node_ov = LongRangePrecedentNode(
        seq_len=1024,
        horizon=256,
        num_targets=1,
        num_genuine_precedents=4,
        num_distractor_precedents=0,
        chunk_size=128,
        distance_range=(128, 256),
        width_range=(16, 16),
        extra_hist_events_range=(0, 1),
        decay_tau_range=(4.0, 12.0),
        post_event_prob=1.0,
        output_dtype=torch.bfloat16,
    )
    a = _run_node(node_ov, batch_size=3, seed=88)
    b = _run_node(node_ov, batch_size=3, seed=88)
    assert torch.equal(a.data["latent"], b.data["latent"])
    assert a.data["latent"].dtype == torch.bfloat16
    assert torch.isfinite(a.data["latent"]).all()


def test_short_distance_sparse_vs_scan_tail_truncation_parity() -> None:
    # When d - width < eff_tail, primary tail must truncate cleanly at post_start to match causal scan.
    node = LongRangePrecedentNode(
        seq_len=512,
        horizon=128,
        num_targets=1,
        num_genuine_precedents=1,
        num_distractor_precedents=0,
        chunk_size=128,
        distance_range=(40, 40),
        width_range=(20, 20),
        extra_hist_events_range=(0, 0),
        post_event_prob=1.0,
        effect_modes=("exp_decay",),
        decay_tau_range=(48.0, 48.0),
    )
    fact = _run_node(node, batch_size=4, seed=42)
    cf = _run_node(
        node,
        batch_size=4,
        seed=42,
        interventions=(InterventionSpec(target_channel=1, mode="scale", value=1.0),),
    )
    assert float((fact.data["latent"] - cf.data["latent"]).abs().max().item()) < 1e-5


def test_future_only_intervention_preserves_history_exactly_high_amp() -> None:
    # Codex H1 regression: future-only interventions at origin with amp=1000 and tau=48
    # must leave EVERY historical timestamp t < origin bit-exact (0.0 diff).
    node = LongRangePrecedentNode(
        seq_len=2048,
        horizon=256,
        num_targets=1,
        num_genuine_precedents=1,
        num_distractor_precedents=0,
        chunk_size=193,
        distance_range=(1600, 1600),
        width_range=(8, 8),
        extra_hist_events_range=(0, 0),
        post_event_prob=1.0,
        effect_modes=("exp_decay",),
        effect_amplitude_range=(1000.0, 1000.0),
        decay_tau_range=(48.0, 48.0),
    )
    fact = _run_node(node, batch_size=16, seed=55)
    for spec in (
        InterventionSpec(target_channel=1, mode="zero", t_start=1792),
        InterventionSpec(target_channel=1, mode="scale", value=1.0, t_start=1792),
    ):
        cf = _run_node(node, batch_size=16, seed=55, interventions=(spec,))
        hist_diff = float((cf.data["latent"][:, 0, :1792] - fact.data["latent"][:, 0, :1792]).abs().max().item())
        assert hist_diff == 0.0, f"Future-only {spec.mode} changed history by {hist_diff}"

    # Codex R2 H1 regression: expired tail must NOT reactivate on a fractional input within the same chunk.
    react_node_a = LongRangePrecedentNode(
        seq_len=2048,
        horizon=256,
        num_targets=1,
        num_genuine_precedents=1,
        num_distractor_precedents=0,
        chunk_size=866,
        distance_range=(100, 100),
        width_range=(4, 4),
        extra_hist_events_range=(0, 0),
        post_event_prob=1.0,
        effect_modes=("exp_decay",),
        effect_amplitude_range=(4.0, 4.0),
        decay_tau_range=(48.0, 48.0),
    )
    react_node_b = LongRangePrecedentNode(
        seq_len=2048,
        horizon=256,
        num_targets=1,
        num_genuine_precedents=1,
        num_distractor_precedents=0,
        chunk_size=2048,
        distance_range=(100, 100),
        width_range=(4, 4),
        extra_hist_events_range=(0, 0),
        post_event_prob=1.0,
        effect_modes=("exp_decay",),
        effect_amplitude_range=(4.0, 4.0),
        decay_tau_range=(48.0, 48.0),
    )
    u_react = torch.zeros(2048, dtype=torch.float32)
    u_react[0] = 1e6
    u_react[866] = 0.5
    spec_react = (InterventionSpec(target_channel=1, mode="replace_tensor", replacement=u_react),)
    ra = _run_node(react_node_a, batch_size=2, seed=7, interventions=spec_react)
    rb = _run_node(react_node_b, batch_size=2, seed=7, interventions=spec_react)
    assert torch.allclose(ra.data["latent"], rb.data["latent"], atol=1e-6, rtol=1e-6)


def test_contract_omitted_guard_and_mode_vocab_and_edge_shapes() -> None:
    # Codex H2: contract_out_key=None must block masked ModelInput.from_observation().
    no_contract_pipe = SynthPipeline(
        process=ProcessGraph(
            name="NoContract",
            outputs={"latent"},
            graph=LongRangePrecedentNode(
                seq_len=512,
                horizon=128,
                distance_range=(64, 256),
                width_range=(4, 16),
                extra_hist_events_range=(0, 0),
                contract_out_key=None,
            ),
        ),
        views={"clean": DenseLatentView()},
    )
    obs_nc = no_contract_pipe(batch_size=2, device=torch.device("cpu"), rng=_make_gen(12))["clean"]
    with pytest.raises(ValueError, match="ChannelContract"):
        ModelInput.from_observation(obs_nc)

    # Codex R2 H2 bypasses: custom contract_out_key, packed contract_out_key=None, packed output_keys=("latent",).
    custom_key_pipe = SynthPipeline(
        process=ProcessGraph(
            name="CustomContractKey",
            outputs={"latent"},
            graph=LongRangePrecedentNode(
                seq_len=512,
                horizon=128,
                distance_range=(64, 256),
                width_range=(4, 16),
                extra_hist_events_range=(0, 0),
                contract_out_key="custom_contract",
            ),
        ),
        views={"clean": DenseLatentView()},
    )
    with pytest.raises(ValueError, match="ChannelContract"):
        ModelInput.from_observation(
            custom_key_pipe(batch_size=2, device=torch.device("cpu"), rng=_make_gen(12))["clean"]
        )
    for out_keys, c_key in ((("latent",), "channel_contract"), (("latent",), None)):
        packed_nc_pipe = SynthPipeline(
            process=ProcessGraph(
                name="PackedNoContract",
                outputs={"latent"},
                graph=PackedMixtureNode(
                    families={
                        "f1": LongRangePrecedentNode(
                            seq_len=512,
                            horizon=128,
                            distance_range=(64, 256),
                            width_range=(4, 16),
                            extra_hist_events_range=(0, 0),
                            contract_out_key=c_key,
                        ),
                    },
                    weights=(1.0,),
                    output_keys=out_keys,
                ),
            ),
            views={"clean": DenseLatentView()},
        )
        with pytest.raises(ValueError, match="ChannelContract"):
            ModelInput.from_observation(
                packed_nc_pipe(batch_size=2, device=torch.device("cpu"), rng=_make_gen(12))["clean"]
            )

    # Non-long-range family emitting channel_contract wrapped in PackedMixtureNode omitting it
    # must fail closed for mask_unavailable=True while mask_unavailable=False still succeeds.
    from aiono.processes.stochastic import RegimeOUNode

    non_lr_packed_pipe = SynthPipeline(
        process=ProcessGraph(
            name="NonLRPackedNoContract",
            outputs={"latent"},
            graph=PackedMixtureNode(
                families={
                    "ou": RegimeOUNode(seq_len=64, history_len=32, channels=2),
                },
                weights=(1.0,),
                output_keys=("latent",),
                history_len=32,
            ),
        ),
        views={"clean": DenseLatentView()},
    )
    obs_non_lr = non_lr_packed_pipe(batch_size=2, device=torch.device("cpu"), rng=_make_gen(12))["clean"]
    assert obs_non_lr.contract is None
    assert obs_non_lr.meta["process"].get("contract_omitted") is True
    with pytest.raises(ValueError, match="ChannelContract"):
        ModelInput.from_observation(obs_non_lr, mask_unavailable=True)
    unmasked_mi = ModelInput.from_observation(obs_non_lr, mask_unavailable=False)
    assert unmasked_mi.x.shape == obs_non_lr.x.shape

    # Codex M2 / Claude M2 / Seat 1 M1: canonical effect_mode_names matches effect_mode_ids.
    for subset in (("multiplicative_dip",), ("exp_decay", "step_shift")):
        st = _run_node(
            LongRangePrecedentNode(
                seq_len=512,
                horizon=128,
                distance_range=(64, 256),
                width_range=(4, 16),
                extra_hist_events_range=(0, 0),
                effect_modes=subset,
            ),
            batch_size=4,
            seed=13,
        )
        m = st.meta["long_range_precedent"]
        assert m["effect_mode_names"] == SUPPORTED_LONG_RANGE_EFFECT_MODES
        assert m["enabled_effect_modes"] == subset
        for mid in m["effect_mode_ids"].flatten().tolist():
            assert m["effect_mode_names"][mid] in subset

    # Edge shapes: batch_size=1, num_genuine < num_targets, horizon=None, emit_role_label=False.
    edge_st = _run_node(
        LongRangePrecedentNode(
            seq_len=2048,
            horizon=None,
            origin_frac_range=(0.70, 0.90),
            num_targets=3,
            num_genuine_precedents=1,
            num_distractor_precedents=0,
            chunk_size=193,
            distance_range=(64, 1024),
            width_range=(4, 16),
            extra_hist_events_range=(0, 1),
            emit_role_label=False,
        ),
        batch_size=1,
        seed=14,
    )
    assert edge_st.data["latent"].shape == (1, 4, 2048)
    assert "covariate_roles" not in edge_st.y
    em = edge_st.meta["long_range_precedent"]
    assert torch.all(em["primary_hist_starts"] + em["event_widths"] <= em["origin"][:, None])
    assert torch.all(em["origin"][:, None] <= em["post_starts"])


def test_example_21_notebook_runs_under_jupyter_argv() -> None:
    import json
    import sys
    from pathlib import Path

    nb_path = Path(__file__).resolve().parent.parent / "examples" / "21_v2_long_range_precedent_and_summary.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    )
    old_argv = sys.argv
    sys.argv = ["ipykernel_launcher.py", "-f", "/tmp/fake_kernel.json"]
    try:
        ns: dict[str, object] = {"__name__": "__main__"}
        exec(compile(code, str(nb_path), "exec"), ns)
    finally:
        sys.argv = old_argv


def test_end_to_end_pipeline_controls_adapter_mixture_slicing_and_pool() -> None:
    pipeline = build_v2_long_range_precedent_pipeline(
        seq_len=2048,
        horizon=256,
        chunk_size=512,
        distance_range=(100, 1500),
        width_range=(4, 16),
        extra_hist_events_range=(0, 1),
        p_future_cut=0.5,
        permute_channels=True,
    )
    out = pipeline(batch_size=6, device=torch.device("cpu"), rng=_make_gen(303))
    obs = out["clean"]
    assert "cutoff" in out and out["cutoff"].contract is not None
    assert obs.contract is not None
    assert "channel_roles" in obs.y
    assert (obs.y["channel_roles"] == -1).sum(dim=-1).eq(2).all()
    assert (obs.y["channel_roles"] == COVARIATE_ROLE_TO_ID[LONG_RANGE_ROLE_GENUINE]).sum(dim=-1).eq(2).all()
    assert (obs.y["channel_roles"] == COVARIATE_ROLE_TO_ID[LONG_RANGE_ROLE_DISTRACTOR]).sum(dim=-1).eq(2).all()

    # Future target perturbation invariance in ModelInput.from_observation.
    mi_clean = ModelInput.from_observation(obs)
    perturbed_x = obs.x.clone()
    orig0 = int(obs.contract.origin[0].item())
    tgt_idx = torch.nonzero(obs.contract.target_mask[0], as_tuple=False).flatten()
    perturbed_x[0, tgt_idx, orig0:] = 999.0
    obs_pert = obs.with_updates(x=perturbed_x)
    mi_pert = ModelInput.from_observation(obs_pert)
    assert torch.equal(mi_clean.x, mi_pert.x)

    # Grouped forecast batch (norm_scope="none") + O(N_targets * horizon) supervision extraction.
    gb = to_grouped_forecast_batch(
        mi_clean, context_len=512, horizon=256, norm_scope="none", use_arcsinh=False
    )
    sup = extract_grouped_supervision(obs, gb)
    assert sup.target_future.shape == (12, 256)
    assert bool(sup.loss_mask.all().item())
    # Verify exact values match unpermuted target slices.
    for row_i in range(gb.x.shape[0]):
        if bool(gb.target_mask[row_i].item()):
            b = int(gb.row_batch_index[row_i].item())
            c = int(gb.row_channel_index[row_i].item())
            o = int(obs.contract.origin[b].item())
            expected = obs.x[b, c, o : o + 256]
            tgt_pos = int(gb.target_mask[:row_i].sum().item())
            assert torch.equal(sup.target_future[tgt_pos], expected)

    # Both shuffle_covariates_matched modes after VariatePermutationView.
    obs_shuf_ind = shuffle_covariates_matched(
        obs, mode="per_channel_independent", rng=_make_gen(404)
    )
    obs_shuf_cov = shuffle_covariates_matched(
        obs, mode="covariates_only_stratified", rng=_make_gen(405)
    )
    assert obs_shuf_ind.x.shape == obs.x.shape
    # Target series remain identical under covariates_only_stratified.
    tgt_mask_3d = obs.contract.target_mask[:, :, None].expand_as(obs.x)
    assert torch.equal(obs_shuf_cov.x[tgt_mask_3d], obs.x[tgt_mask_3d])

    # Observation.slice_batch with reordered and repeated indices slices long_range_precedent metadata.
    sel = torch.tensor([3, 1, 1, 4], dtype=torch.int64)
    sliced = obs.slice_batch(sel)
    assert sliced.x.shape[0] == 4
    lr_orig = obs.meta["process"]["long_range_precedent"]
    lr_sliced = sliced.meta["process"]["long_range_precedent"]
    assert torch.equal(lr_sliced["primary_distances"], lr_orig["primary_distances"][sel])
    assert torch.equal(lr_sliced["origin"], lr_orig["origin"][sel])

    # Two-family PackedMixtureNode with interleaved rows & SuperBatchPool.
    mix_pipe = SynthPipeline(
        process=ProcessGraph(
            name="LongRangeMix",
            outputs={"latent", "channel_contract"},
            graph=PackedMixtureNode(
                families={
                    "fast": LongRangePrecedentNode(
                        seq_len=512,
                        horizon=128,
                        chunk_size=128,
                        distance_range=(64, 256),
                        width_range=(2, 8),
                        extra_hist_events_range=(0, 0),
                        effect_modes=("step_shift",),
                    ),
                    "slow": LongRangePrecedentNode(
                        seq_len=512,
                        horizon=128,
                        chunk_size=128,
                        distance_range=(64, 256),
                        width_range=(2, 8),
                        extra_hist_events_range=(0, 0),
                        effect_modes=("exp_decay",),
                    ),
                },
                weights=(0.5, 0.5),
                output_keys=("latent", "channel_contract"),
            ),
        ),
        views={"clean": ViewChain(DenseLatentView(), FutureCutoffView(p_future_cut=0.5), VariatePermutationView(share_across_views=True))},
    )
    mix_obs = mix_pipe(batch_size=8, device=torch.device("cpu"), rng=_make_gen(505))["clean"]
    assert mix_obs.x.shape == (8, 6, 512)
    pm = mix_obs.meta["process"]["packed_mixtures"]
    assert len(pm) == 1
    mix_sliced = mix_obs.slice_batch(torch.tensor([5, 0, 7], dtype=torch.int64))
    assert mix_sliced.x.shape == (3, 6, 512)
    pm_sliced = next(iter(mix_sliced.meta["process"]["packed_mixtures"].values()))
    assert sum(pm_sliced["family_counts"].values()) == 3
    for fam_name, fam_meta in pm_sliced["family_meta"].items():
        if "long_range_precedent" in fam_meta:
            assert fam_meta["long_range_precedent"]["origin"].shape[0] == pm_sliced["family_counts"][fam_name]

    pool = SuperBatchPool(
        pipeline=mix_pipe,
        batch_size=4,
        pool_steps=2,
        device=torch.device("cpu"),
        seed=606,
        max_batches=2,
    )
    batches = list(pool)
    assert len(batches) == 2
    b1, b2 = batches[0]["clean"], batches[1]["clean"]
    assert b1.x.shape == (4, 6, 512)
    assert b2.x.shape == (4, 6, 512)
    assert not torch.equal(b1.x, b2.x)

    resumed_pool = SuperBatchPool(
        pipeline=mix_pipe,
        batch_size=4,
        pool_steps=2,
        device=torch.device("cpu"),
        seed=606,
        max_batches=2,
        start_batch_idx=1,
    )
    b2_replay = list(resumed_pool)[0]["clean"]
    assert torch.equal(b2.x, b2_replay.x)

    with pytest.raises(ValueError, match="permute_batch"):
        SuperBatchPool(
            pipeline=mix_pipe,
            batch_size=4,
            pool_steps=2,
            device=torch.device("cpu"),
            seed=606,
            max_batches=2,
            interventions=(InterventionSpec(target_channel=2, mode="permute_batch"),),
        )


def test_phase_l2_scm_prefix_warp_grouped_dip_and_chunk_regressions() -> None:
    from aiono.processes.coupling import CausalLaggedSCMNode
    from aiono.views.v2_views import CausalTimeWarpView

    # 1. CausalLaggedSCMNode prefix parity requires t0 >= history_len (Codex H1 / Claude M2).
    scm = CausalLaggedSCMNode(
        history_len=2,
        num_hops=1,
        min_lag=1,
        max_lag=1,
        edge_prob=1.0,
        self_weight=0.6,
        mechanisms=("linear",),
    )
    x_base = torch.tensor(
        [[[5.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    x_early = x_base.clone()
    x_early[0, 1, 1] = 5.0
    x_late = x_base.clone()
    x_late[0, 1, 2] = 9.0
    out_base = scm(ProcessState(data={"latent": x_base}, y={}, meta={}, device=torch.device("cpu"), batch_size=1), rng=_make_gen(4)).data["latent"]
    out_early = scm(ProcessState(data={"latent": x_early}, y={}, meta={}, device=torch.device("cpu"), batch_size=1), rng=_make_gen(4)).data["latent"]
    out_late = scm(ProcessState(data={"latent": x_late}, y={}, meta={}, device=torch.device("cpu"), batch_size=1), rng=_make_gen(4)).data["latent"]
    assert math.isclose(float(out_base[0, 1, 0].item()), 0.6, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(float(out_early[0, 1, 0].item()), 0.375, rel_tol=1e-5, abs_tol=1e-5)
    assert torch.equal(out_base[0, :, :2], out_late[0, :, :2])

    # 2. Compositional is_binary flip under future-only do(channel) affects CausalTimeWarpView
    #    when skip_rows_with_known_future=False (default True skips known_future rows), and
    #    GroupedForecastBatch(binary_mode="declared", norm_scope="history") (Codex M3 / Claude M5).
    lr_node = LongRangePrecedentNode(
        seq_len=32,
        horizon=8,
        num_targets=1,
        num_genuine_precedents=1,
        num_distractor_precedents=0,
        distance_range=(4, 8),
        width_range=(1, 2),
        extra_hist_events_range=(0, 0),
        post_event_prob=1.0,
        effect_modes=("step_shift",),
        background_seasonal_prob=0.0,
        chunk_size=16,
    )
    st_f = _run_node(lr_node, batch_size=1, seed=21)
    st_cf = _run_node(
        lr_node,
        batch_size=1,
        seed=21,
        interventions=(InterventionSpec(target_channel=1, mode="constant", value=2.0, t_start=24, t_end=28),),
    )
    assert bool(st_f.data["channel_contract"].is_binary[0, 1].item()) is True
    assert bool(st_cf.data["channel_contract"].is_binary[0, 1].item()) is False
    # Origin is seq_len - horizon = 24, so raw history [0, 24) is strictly identical.
    assert torch.equal(st_f.data["latent"][:, :, :24], st_cf.data["latent"][:, :, :24])
    # Place a binary transition inside [0, 12) so floor vs linear warp differs on the untouched prefix.
    x_f = st_f.data["latent"].clone()
    x_cf = st_cf.data["latent"].clone()
    x_f[0, 1, :12] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0])
    x_cf[0, 1, :12] = x_f[0, 1, :12]
    assert torch.equal(x_f[:, :, :24], x_cf[:, :, :24])
    obs_f = DenseLatentView()(
        aiono.core.types.LatentState(
            centers=torch.empty((1, 0)),
            latent=x_f,
            events=None,
            y={},
            meta={},
            contract=st_f.data["channel_contract"],
        )
    )
    obs_cf = DenseLatentView()(
        aiono.core.types.LatentState(
            centers=torch.empty((1, 0)),
            latent=x_cf,
            events=None,
            y={},
            meta={},
            contract=st_cf.data["channel_contract"],
        )
    )
    warp_active = CausalTimeWarpView(warp_prob=1.0, min_speed=0.75, skip_rows_with_known_future=False)
    warp_default = CausalTimeWarpView(warp_prob=1.0, min_speed=0.75)
    assert not torch.allclose(
        warp_active(obs_f, rng=_make_gen(3)).x[0, 1, :12],
        warp_active(obs_cf, rng=_make_gen(3)).x[0, 1, :12],
    )
    assert torch.equal(
        warp_default(obs_f, rng=_make_gen(3)).x[0, 1, :12],
        warp_default(obs_cf, rng=_make_gen(3)).x[0, 1, :12],
    )

    gb_f = to_grouped_forecast_batch(
        ModelInput.from_observation(obs_f),
        context_len=12,
        horizon=8,
        binary_mode="declared",
        norm_scope="history",
    )
    gb_cf = to_grouped_forecast_batch(
        ModelInput.from_observation(obs_cf),
        context_len=12,
        horizon=8,
        binary_mode="declared",
        norm_scope="history",
    )
    assert bool(gb_f.transformed_mask[1].item()) is False
    assert bool(gb_cf.transformed_mask[1].item()) is True
    assert not torch.allclose(gb_f.x[1, :12], gb_cf.x[1, :12])

    # 3. Multiplicative dip saturation when intervention pushes u > 1 (Codex M4).
    dip_node = LongRangePrecedentNode(
        seq_len=32,
        horizon=8,
        num_targets=1,
        num_genuine_precedents=1,
        num_distractor_precedents=0,
        distance_range=(4, 8),
        width_range=(1, 1),
        extra_hist_events_range=(0, 0),
        post_event_prob=0.0,
        effect_modes=("multiplicative_dip",),
        dip_alpha_range=(0.55, 0.55),
        background_seasonal_prob=0.0,
        chunk_size=16,
    )
    st_dip_base = _run_node(
        dip_node,
        batch_size=1,
        seed=1,
        interventions=(InterventionSpec(target_channel=1, mode="zero", t_start=0, t_end=32),),
    )
    st_dip_sat = _run_node(
        dip_node,
        batch_size=1,
        seed=1,
        interventions=(
            InterventionSpec(target_channel=1, mode="constant", value=2.0, t_start=10, t_end=11),
        ),
    )
    sign_val = float(st_dip_base.meta["long_range_precedent"]["effect_signs"][0, 0].item())
    assert sign_val == -1.0
    base_y10 = float(st_dip_base.data["latent"][0, 0, 10].item())
    sat_y10 = float(st_dip_sat.data["latent"][0, 0, 10].item())
    assert math.isclose(sat_y10, base_y10 * 0.3, rel_tol=1e-5, abs_tol=1e-5)

    # 4. IEEE-754 float64 parallel-scan reassociation across chunk sizes on 1e16 cancellation (Codex M1).
    reassoc_node_1 = LongRangePrecedentNode(
        seq_len=16,
        horizon=4,
        num_targets=1,
        num_genuine_precedents=2,
        num_distractor_precedents=0,
        distance_range=(4, 8),
        width_range=(1, 1),
        extra_hist_events_range=(0, 0),
        effect_modes=("exp_decay",),
        effect_amplitude_range=(1.0, 1.0),
        decay_tau_range=(4.0, 4.0),
        chunk_size=1,
    )
    reassoc_node_16 = LongRangePrecedentNode(
        seq_len=16,
        horizon=4,
        num_targets=1,
        num_genuine_precedents=2,
        num_distractor_precedents=0,
        distance_range=(4, 8),
        width_range=(1, 1),
        extra_hist_events_range=(0, 0),
        effect_modes=("exp_decay",),
        effect_amplitude_range=(1.0, 1.0),
        decay_tau_range=(4.0, 4.0),
        chunk_size=16,
    )
    rep1 = torch.zeros(16, dtype=torch.float64)
    rep1[0] = 1e16
    rep2 = torch.zeros(16, dtype=torch.float64)
    rep2[2] = -6065306597126335.0
    specs_reassoc = (
        InterventionSpec(target_channel=1, mode="replace_tensor", replacement=rep1),
        InterventionSpec(target_channel=2, mode="replace_tensor", replacement=rep2),
    )
    out_c1 = _run_node(reassoc_node_1, batch_size=1, seed=55, interventions=specs_reassoc).data["latent"]
    out_c16 = _run_node(reassoc_node_16, batch_size=1, seed=55, interventions=specs_reassoc).data["latent"]
    assert not torch.allclose(out_c1[0, 0, 2], out_c16[0, 0, 2], atol=1e-3, rtol=1e-3)
