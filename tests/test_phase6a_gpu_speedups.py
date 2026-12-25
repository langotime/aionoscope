from __future__ import annotations

import pytest
import torch
from torch import nn

from aiono import (
    ChannelContract,
    InterventionSpec,
    PackedMixtureNode,
    ProcessGraph,
    ProcessOp,
    ProcessState,
)
from aiono.datasets.hybrid import PrefetchedShardTensor, compute_plan_digest


class _RowTagFamilyNode(ProcessOp):
    """Emit outputs echoing parent inputs, enabled mask, 2-D replacement, and shard rows."""

    def __init__(self, *, family_tag: float, seq_len: int = 8) -> None:
        super().__init__()
        self.tag = nn.Parameter(torch.tensor(family_tag, dtype=torch.float32))
        self.seq_len = seq_len
        self.seen_sizes: list[int] = []

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        self.seen_sizes.append(state.batch_size)
        base = state.data["latent"]  # [b_k, 1, L]
        enabled = state.meta["enabled"]["row_flag"].to(dtype=torch.float32)  # [b_k]
        rep_val = torch.zeros((state.batch_size, self.seq_len), device=state.device)
        if state.interventions:
            for spec in state.interventions:
                if spec.mode == "replace_tensor" and spec.replacement is not None:
                    rep_val = spec.replacement.to(device=state.device, dtype=torch.float32)
        shard_val = torch.zeros((state.batch_size, self.seq_len), device=state.device)
        if state.preloaded_shards and "bank" in state.preloaded_shards:
            shard_val = state.preloaded_shards["bank"].data[:, 0, :]
        encoded = (
            base[:, 0, :]
            + 100.0 * enabled[:, None]
            + 1000.0 * rep_val
            + 10000.0 * shard_val
            + self.tag
        )
        state.data["latent"] = encoded[:, None, :]
        state.data["channel_contract"] = ChannelContract.default_univariate(
            state.batch_size, 1, self.seq_len, state.device
        ).replace(
            origin=torch.full(
                (state.batch_size,),
                int(self.tag.item()),
                dtype=torch.int64,
                device=state.device,
            )
        )
        state.y["row_tag"] = torch.full(
            (state.batch_size,), self.tag.item(), dtype=torch.float32, device=state.device
        )
        state.meta["tier1_params"] = {f"fam_{int(self.tag.item())}": {"base_echo": base[:, 0, 0]}}
        return state


class _MisbehavingFamilyNode(ProcessOp):
    """Mutate, overwrite, or delete parent state for isolation guard negative tests."""

    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        if self.mode == "overwrite_data":
            state.data["keep_me"] = torch.zeros_like(state.data["keep_me"])
        elif self.mode == "delete_data":
            del state.data["keep_me"]
        elif self.mode == "overwrite_y":
            state.y["parent_y"] = torch.zeros_like(state.y["parent_y"])
        elif self.mode == "delete_y":
            del state.y["parent_y"]
        elif self.mode == "mutate_data_inplace":
            state.data["keep_me"].zero_()
        elif self.mode == "mutate_non_leading_inplace":
            state.data["shared_const"].zero_()
        elif self.mode == "mutate_y_inplace":
            state.y["parent_y"].zero_()
        state.data["latent"] = torch.ones((state.batch_size, 1, 4), device=state.device)
        return state


class _SimpleConstFamily(ProcessOp):
    def __init__(self, val: float) -> None:
        super().__init__()
        self.val = val

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        state.data["latent"] = torch.full(
            (state.batch_size, 1, 4), self.val, device=state.device, dtype=torch.float32
        )
        return state


def test_deterministic_quota_unbiased_small_b_rare_weight_and_zero_exclusion() -> None:
    device = torch.device("cpu")
    weights = [0.0, 0.001, 0.099, 0.25, 0.30, 0.35]
    families = {f"f{i}": _SimpleConstFamily(float(i)) for i in range(len(weights))}
    mix = PackedMixtureNode(
        families=families,
        weights=weights,
        output_keys={"latent"},
        schedule_mode="deterministic_quota",
        validate_branch_isolation=False,
    )
    # Test B < K (B = 3, K = 6) and confirm zero-weight exclusion + exact expectation.
    num_trials = 4000
    batch_size = 3
    total_counts = torch.zeros(len(weights), dtype=torch.float64)
    for trial in range(num_trials):
        state = ProcessState(batch_size=batch_size, device=device, data={}, y={}, meta={"_rng_owned_by_graph": True})
        out = mix(state, rng=torch.Generator(device=device).manual_seed(10_000 + trial))
        counts = out.meta["family_counts"]
        assert counts["f0"] == 0
        assert sum(counts.values()) == batch_size
        for idx in range(len(weights)):
            total_counts[idx] += counts[f"f{idx}"]

    empirical = total_counts / float(num_trials * batch_size)
    assert empirical[0].item() == 0.0
    # Rare family (p=0.001) must be sampled at least once across 12,000 rows and stay close to p.
    assert total_counts[1].item() >= 1.0
    for idx, expected_p in enumerate(weights):
        assert abs(empirical[idx].item() - expected_p) < 0.02

    # Host cached probs must survive .bfloat16() without losing rare weight precision.
    mix_bf16 = mix.bfloat16()
    assert mix_bf16._get_host_probs()[1] == pytest.approx(0.001, rel=1e-6)
    rare_hits = 0
    for trial in range(2000):
        state = ProcessState(batch_size=4, device=device, data={}, y={}, meta={"_rng_owned_by_graph": True})
        out = mix_bf16(state, rng=torch.Generator(device=device).manual_seed(50_000 + trial))
        assert out.meta["family_counts"]["f0"] == 0
        rare_hits += out.meta["family_counts"]["f1"]
    assert rare_hits >= 1


def test_deterministic_quota_row_alignment_and_preplanned_preservation() -> None:
    device = torch.device("cpu")
    batch_size = 12
    seq_len = 8

    fam0 = _RowTagFamilyNode(family_tag=1.0, seq_len=seq_len)
    fam1 = _RowTagFamilyNode(family_tag=2.0, seq_len=seq_len)
    fam2 = _RowTagFamilyNode(family_tag=3.0, seq_len=seq_len)
    mix = PackedMixtureNode(
        families={"f0": fam0, "f1": fam1, "f2": fam2},
        weights=[0.2, 0.5, 0.3],
        output_keys={"latent", "channel_contract"},
        family_key="mix_id",
        schedule_mode="deterministic_quota",
        validate_branch_isolation=False,
    )

    row_ids = torch.arange(batch_size, dtype=torch.int64)
    crop_offsets = torch.zeros(batch_size, dtype=torch.int64)
    shard_data = row_ids.to(torch.float32)[:, None, None].expand(batch_size, 1, seq_len).clone()
    shard = PrefetchedShardTensor(
        data=shard_data,
        manifest_sha256="abc123",
        plan_digest=compute_plan_digest(
            manifest_sha256="abc123",
            node_path="bank",
            row_ids=row_ids,
            crop_offsets=crop_offsets,
        ),
        node_path="bank",
        split="train",
        saw_text=False,
        benchmark_tag=None,
        shard_ids=torch.zeros(batch_size, dtype=torch.int64),
        row_ids=row_ids,
        local_row_ids=row_ids,
        crop_offsets=crop_offsets,
        has_oracle=False,
        reuse_stats={},
    )

    parent_latent = (torch.arange(batch_size, dtype=torch.float32) * 10.0)[:, None, None].expand(
        batch_size, 1, seq_len
    ).clone()
    enabled_flag = torch.tensor([i % 2 == 0 for i in range(batch_size)], dtype=torch.bool)
    rep_2d = (torch.arange(batch_size, dtype=torch.float32) + 0.5)[:, None].expand(
        batch_size, seq_len
    ).clone()
    interventions = (InterventionSpec(target_channel=0, mode="replace_tensor", replacement=rep_2d),)

    state = ProcessState(
        batch_size=batch_size,
        device=device,
        data={"latent": parent_latent.clone()},
        y={},
        meta={"enabled": {"row_flag": enabled_flag.clone()}, "_rng_owned_by_graph": True},
        interventions=interventions,
        preloaded_shards={"bank": shard},
    )
    out = mix(state, rng=torch.Generator(device=device).manual_seed(123))
    assigned = out.data["mix_id"]
    expected = (
        parent_latent[:, 0, :]
        + 100.0 * enabled_flag.to(torch.float32)[:, None]
        + 1000.0 * rep_2d
        + 10000.0 * shard_data[:, 0, :]
        + (assigned.to(torch.float32) + 1.0)[:, None]
    )
    torch.testing.assert_close(out.data["latent"][:, 0, :], expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out.y["row_tag"], assigned.to(torch.float32) + 1.0, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out.data["channel_contract"].origin, assigned + 1, rtol=0, atol=0)

    # Pre-planned routing must be respected verbatim with zero extra permutation.
    preplanned = torch.tensor([2, 0, 2, 1, 0, 1, 2, 2, 0, 1, 1, 0], dtype=torch.int64)
    state_pp = ProcessState(
        batch_size=batch_size,
        device=device,
        data={"latent": parent_latent.clone(), "mix_id": preplanned.clone()},
        y={},
        meta={"enabled": {"row_flag": enabled_flag.clone()}, "_rng_owned_by_graph": True},
        interventions=interventions,
        preloaded_shards={"bank": shard},
    )
    out_pp = mix(state_pp, rng=torch.Generator(device=device).manual_seed(999))
    torch.testing.assert_close(out_pp.data["mix_id"], preplanned, rtol=0, atol=0)
    torch.testing.assert_close(out_pp.y["row_tag"], preplanned.to(torch.float32) + 1.0, rtol=0.0, atol=0.0)


def test_validate_branch_isolation_false_preserves_guards_and_parent_tensors() -> None:
    device = torch.device("cpu")
    orig_data = torch.tensor([1.0, 2.0, 3.0, 4.0])
    orig_shared = torch.tensor([7.0, 8.0])  # non-batch-leading (len 2 != B=4)
    orig_y = torch.tensor([10, 20, 30, 40], dtype=torch.int64)

    for bad_mode, match in (
        ("overwrite_data", "overwrote existing key"),
        ("delete_data", "deleted existing key"),
        ("overwrite_y", "overwrote existing label"),
        ("delete_y", "deleted existing label"),
    ):
        state = ProcessState(
            batch_size=4,
            device=device,
            data={"keep_me": orig_data.clone(), "shared_const": orig_shared.clone()},
            y={"parent_y": orig_y.clone()},
            meta={"_rng_owned_by_graph": True},
        )
        node = PackedMixtureNode(
            families={"bad": _MisbehavingFamilyNode(bad_mode)},
            output_keys={"latent"},
            schedule_mode="deterministic_quota",
            validate_branch_isolation=False,
        )
        with pytest.raises(ValueError, match=match):
            node(state, rng=torch.Generator(device=device).manual_seed(1))

    # Even with validate_branch_isolation=False, in-place branch mutations MUST NOT corrupt parent tensors.
    for mut_mode in ("mutate_data_inplace", "mutate_non_leading_inplace", "mutate_y_inplace"):
        keep_me = orig_data.clone()
        shared_const = orig_shared.clone()
        parent_y = orig_y.clone()
        state = ProcessState(
            batch_size=4,
            device=device,
            data={"keep_me": keep_me, "shared_const": shared_const},
            y={"parent_y": parent_y},
            meta={"_rng_owned_by_graph": True},
        )
        node = PackedMixtureNode(
            families={"mut": _MisbehavingFamilyNode(mut_mode)},
            output_keys={"latent"},
            schedule_mode="deterministic_quota",
            validate_branch_isolation=False,
        )
        node(state, rng=torch.Generator(device=device).manual_seed(2))
        torch.testing.assert_close(keep_me, orig_data, rtol=0.0, atol=0.0)
        torch.testing.assert_close(shared_const, orig_shared, rtol=0.0, atol=0.0)
        torch.testing.assert_close(parent_y, orig_y, rtol=0, atol=0)


def test_standalone_reused_rng_advances_under_deterministic_quota() -> None:
    device = torch.device("cpu")
    mix = PackedMixtureNode(
        families={f"f{i}": _SimpleConstFamily(float(i)) for i in range(6)},
        output_keys={"latent"},
        schedule_mode="deterministic_quota",
    )
    gen = torch.Generator(device=device).manual_seed(42)
    out1 = mix(ProcessState(batch_size=6, device=device, data={}, y={}, meta={}), rng=gen)
    out2 = mix(ProcessState(batch_size=6, device=device, data={}, y={}, meta={}), rng=gen)
    assert out1.meta["family_seeds"] != out2.meta["family_seeds"]

    # Inside ProcessGraph(graph=[mix]) (wrapped in Seq), host derivation is deterministic and sync-free.
    graph = ProcessGraph(name="QuotaGraph", outputs={"latent"}, graph=[mix])
    g1 = graph(batch_size=6, device=device, rng=torch.Generator(device=device).manual_seed(99))
    g2 = graph(batch_size=6, device=device, rng=torch.Generator(device=device).manual_seed(99))
    torch.testing.assert_close(g1.latent, g2.latent, rtol=0.0, atol=0.0)
    assert g1.meta["family_counts"] == g2.meta["family_counts"]
    assert "_rng_owned_by_graph" not in g1.meta


def test_observation_slice_batch_v2_events_scalars_and_provenance() -> None:
    from aiono import (
        BalancedHybridRouter,
        CorrelatedDropoutView,
        DiscretizationView,
        EventSchema,
        EventStreamView,
        ModelInput,
        Observation,
        SynthPipeline,
        build_v2_covariate_pipeline,
        shuffle_covariates_matched,
    )
    from aiono.core.events import EventBatch

    device = torch.device("cpu")
    # 1. build_v2_covariate_pipeline with VariatePermutationView + cutoff + ModelInput + shuffle
    pipe = build_v2_covariate_pipeline(
        seq_len=64,
        history_len=32,
        num_targets=4,
        active_channels_range=(2, 4),
        permute_channels=True,
        p_future_cut=0.7,
        origin_frac_range=(0.5, 0.5),
    )
    full = pipe(batch_size=32, device=device, batch_seed=31415)["cutoff"]
    sliced = full.slice_batch(slice(4, 24))
    assert sliced.x.shape == (20, 10, 64)
    assert sliced.contract is not None and sliced.contract.obs_mask.shape == (20, 10, 64)
    assert sliced.view_meta("VariatePermutationView")["perm"].shape == (20, 10)
    assert sliced.view_meta("VariatePermutationView")["inv_perm"].shape == (20, 10)
    assert sliced.y["channel_roles"].shape == (20, 10)
    assert sliced.meta["process"]["covariate_roles"]["role_ids"].shape == (20, 6)
    assert sliced.meta["process"]["covariate_effects"]["edge_mask"].shape[0] == 20
    assert sliced.meta["process"]["covariate_forecast"]["eligible_mask"].shape == (20, 10)
    assert sliced.meta["process"]["variable_channel_count"]["active_counts"].shape == (20,)
    for mix_key, mix_entry in sliced.meta["process"]["packed_mixtures"].items():
        if "family_counts" in mix_entry:
            assert sum(mix_entry["family_counts"].values()) == 20
        else:
            assert mix_key in sliced.meta["process"]["pool"]["packed_mixtures"]
            assert sum(
                sliced.meta["process"]["pool"]["packed_mixtures"][mix_key]["family_counts"].values()
            ) == 32
        for fam_payload in mix_entry.get("family_meta", {}).values():
            ridx = fam_payload["row_indices"]
            assert int(ridx.min().item()) >= 0 and int(ridx.max().item()) < 20

    mi = ModelInput.from_observation(sliced)
    assert mi.x.shape == (20, 10, 64)
    assert torch.isfinite(mi.x).all()
    # Use a uniform channel_mask slice to verify matched stratified shuffle (and avoid random singleton strata).
    shuf_full = build_v2_covariate_pipeline(
        seq_len=64,
        history_len=32,
        num_targets=4,
        active_channels_range=(4, 4),
        permute_channels=True,
        p_future_cut=0.0,
        origin_frac_range=(0.5, 0.5),
    )(batch_size=32, device=device, batch_seed=31415)["clean"].slice_batch(slice(4, 24))
    shuf = shuffle_covariates_matched(
        shuf_full, rng=torch.Generator(device=device).manual_seed(9), mode="covariates_only_stratified"
    )
    assert shuf.meta["control"]["unpermuted_for_shuffle"] is True

    # Verify non-contiguous tensor index slicing & batch-scalar preservation at B=1
    from aiono import DenseLatentView, ViewChain

    single_pipe = SynthPipeline(
        process=ProcessGraph(
            name="SingleScalar",
            outputs={"latent"},
            graph=[_SimpleConstFamily(1.0)],
        ),
        views={
            "chain": ViewChain(
                DenseLatentView(),
                CorrelatedDropoutView(block_prob=0.5, block_length=2),
                DiscretizationView(num_levels=8, staircase_stride=2),
            ),
        },
    )
    one_obs = single_pipe(batch_size=1, device=device, batch_seed=1)["chain"]
    dup_sliced = one_obs.slice_batch(torch.tensor([0, 0], dtype=torch.int64))
    assert dup_sliced.x.shape == (2, 1, 4)
    assert dup_sliced.view_meta("DiscretizationView")["samples"]["num_levels"].shape == (1,)
    assert dup_sliced.view_meta("CorrelatedDropoutView")["samples"]["block_length"].shape == (1,)

    # 2. EventStreamView mask slicing
    schema = EventSchema(type_names=["ev"], param_names=["amp"], time_unit="samples")
    ev_batch = EventBatch(
        times=torch.arange(6, dtype=torch.float32)[None, :, None].squeeze(-1).expand(4, 6).clone(),
        type_ids=torch.zeros((4, 6), dtype=torch.int64),
        params=torch.ones((4, 6, 1)),
        mask=torch.tensor(
            [
                [True, False, False, False, False, False],
                [True, True, False, False, False, False],
                [True, True, True, False, False, False],
                [True, True, True, True, False, False],
            ]
        ),
        schema=schema,
        meta={},
    )
    from aiono.core.types import LatentState

    ev_obs = EventStreamView()(LatentState(centers=torch.empty((4, 0)), latent=None, events=ev_batch, y={"ev_y": torch.arange(4)}, meta={}))
    ev_sliced = ev_obs.slice_batch(torch.tensor([1, 3], dtype=torch.int64))
    assert ev_sliced.x.shape == (2, 6, 3)
    assert ev_sliced.meta["mask"].sum(dim=1).tolist() == [2, 4]
    with pytest.raises(ValueError, match="requires an explicit ChannelContract"):
        ModelInput.from_observation(ev_sliced)
    ev_mi = ModelInput.from_observation(ev_sliced, mask_unavailable=False)
    assert ev_mi.event_mask is not None and ev_mi.event_mask.sum(dim=1).tolist() == [2, 4]

    # 3. Reject non-batch-leading y tensors
    bad_obs = Observation(x=torch.zeros((4, 1, 8)), y={"bad": torch.zeros((2,))}, meta={})
    with pytest.raises(ValueError, match="batch-leading"):
        bad_obs.slice_batch(slice(0, 2))

    # 4. shard_provenance digest recomputation & parent_plan_digest preservation
    row_ids = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
    offs = torch.tensor([0, 2, 4, 6], dtype=torch.int64)
    orig_digest = compute_plan_digest(
        manifest_sha256="deadbeef", node_path="offline", row_ids=row_ids, crop_offsets=offs
    )
    prov_obs = Observation(
        x=torch.zeros((4, 1, 8)),
        y={},
        meta={
            "process": {
                "shard_provenance": {
                    "offline": {
                        "manifest_sha256": "deadbeef",
                        "plan_digest": orig_digest,
                        "row_ids": row_ids,
                        "shard_ids": torch.zeros(4, dtype=torch.int64),
                        "crop_offsets": offs,
                    }
                }
            }
        },
    )
    prov_sliced = prov_obs.slice_batch(slice(1, 3))
    sp = prov_sliced.meta["process"]["shard_provenance"]["offline"]
    assert sp["parent_plan_digest"] == orig_digest
    assert sp["row_ids"].tolist() == [20, 30]
    assert sp["plan_digest"] == compute_plan_digest(
        manifest_sha256="deadbeef",
        node_path="offline",
        row_ids=sp["row_ids"],
        crop_offsets=sp["crop_offsets"],
    )

    # 5. BalancedHybridRouter offline_fraction mutual exclusivity & pool scaling
    with pytest.raises(ValueError, match="exactly one"):
        BalancedHybridRouter()
    with pytest.raises(ValueError, match="exactly one"):
        BalancedHybridRouter(offline_count=2, offline_fraction=0.5)
    router = BalancedHybridRouter(offline_fraction=0.5)
    r_state = ProcessState(batch_size=16, device=device, data={}, y={}, meta={})
    r_out = router(r_state, rng=torch.Generator(device=device).manual_seed(7))
    assert int((r_out.data["hybrid_source_id"] == 1).sum().item()) == 8


def test_super_batch_pool_resume_ddp_parity_and_guards(tmp_path) -> None:
    from torch.utils.data import DataLoader

    from aiono import (
        BalancedHybridRouter,
        CurriculumProcess,
        CurriculumSchedule,
        DenseLatentView,
        HybridShardPrefetchDataset,
        SuperBatchPool,
        SynthPipeline,
        build_tier1_root_mixture,
    )
    from aiono.datasets import SynthBatchIterableDataset
    from aiono.datasets.hybrid import PrefetchedShardBatch
    from aiono.offline import build_chaotic_ode_bank
    from aiono.processes.shard_pool import ShardPoolProcessNode

    device = torch.device("cpu")

    class _CountingPipeline(SynthPipeline):
        def __init__(self, inner: SynthPipeline) -> None:
            super().__init__(process=inner.process, views=dict(inner.views))
            self.calls: list[int] = []

        def forward(self, batch_size: int, device: torch.device, *args, **kwargs):
            self.calls.append(batch_size)
            return super().forward(batch_size, device, *args, **kwargs)

    base_pipe = SynthPipeline(
        process=ProcessGraph(
            name="PoolTest",
            outputs={"latent", "channel_contract"},
            graph=[build_tier1_root_mixture(seq_len=32, history_len=8, channels=2)],
        ),
        views={"clean": DenseLatentView()},
    )

    # 1. pool_steps=1 bit-exact parity with SynthBatchIterableDataset
    ref_batches = list(
        SynthBatchIterableDataset(
            pipeline=base_pipe, batch_size=4, device=device, seed=1234, max_batches=5, epoch=2
        )
    )
    pool1_batches = list(
        SuperBatchPool(
            pipeline=base_pipe,
            batch_size=4,
            pool_steps=1,
            device=device,
            seed=1234,
            max_batches=5,
            epoch=2,
        )
    )
    for rb, pb in zip(ref_batches, pool1_batches, strict=True):
        torch.testing.assert_close(rb["clean"].x, pb["clean"].x, rtol=0.0, atol=0.0)
        assert rb["clean"].meta["process"]["provenance"] == pb["clean"].meta["process"]["provenance"]

    # 2. Exact mid-pool resume invariant to start_batch_idx and max_batches truncation
    uninterrupted = list(
        SuperBatchPool(
            pipeline=base_pipe,
            batch_size=3,
            pool_steps=4,
            device=device,
            seed=777,
            max_batches=10,
        )
    )
    for start_idx in (0, 3, 5, 7):
        resumed = list(
            SuperBatchPool(
                pipeline=base_pipe,
                batch_size=3,
                pool_steps=4,
                device=device,
                seed=777,
                max_batches=10,
                start_batch_idx=start_idx,
            )
        )
        assert len(resumed) == 10 - start_idx
        for offset, r_batch in enumerate(resumed):
            u_batch = uninterrupted[start_idx + offset]
            torch.testing.assert_close(r_batch["clean"].x, u_batch["clean"].x, rtol=0.0, atol=0.0)
            assert (
                r_batch["clean"].meta["process"]["provenance"]["global_batch_id"]
                == u_batch["clean"].meta["process"]["provenance"]["global_batch_id"]
            )
            assert (
                r_batch["clean"].meta["process"]["provenance"]["pool_id"]
                == u_batch["clean"].meta["process"]["provenance"]["pool_id"]
            )
    truncated = list(
        SuperBatchPool(
            pipeline=base_pipe,
            batch_size=3,
            pool_steps=4,
            device=device,
            seed=777,
            max_batches=6,
            clone_slices=True,
        )
    )
    for idx in range(6):
        torch.testing.assert_close(
            truncated[idx]["clean"].x, uninterrupted[idx]["clean"].x, rtol=0.0, atol=0.0
        )

    # 3. DDP rank-local indexing (world_size in {2, 3}): exact forward count & zero duplicates
    import math

    for world_size in (2, 3):
        seen_batch_ids: list[int] = []
        seen_pool_ids: list[int] = []
        for rank in range(world_size):
            spy = _CountingPipeline(base_pipe)
            local_batches = 7
            out_batches = list(
                SuperBatchPool(
                    pipeline=spy,
                    batch_size=2,
                    pool_steps=4,
                    device=device,
                    seed=99,
                    max_batches=local_batches,
                    rank=rank,
                    world_size=world_size,
                )
            )
            assert len(spy.calls) == math.ceil(local_batches / 4)
            assert all(bs == 8 for bs in spy.calls)
            rank_pools = set()
            for item in out_batches:
                prov = item["clean"].meta["process"]["provenance"]
                seen_batch_ids.append(prov["global_batch_id"])
                rank_pools.add(prov["pool_id"])
            seen_pool_ids.extend(rank_pools)
        assert len(seen_batch_ids) == len(set(seen_batch_ids))
        assert len(seen_pool_ids) == len(set(seen_pool_ids))

    # 4. Rejections: CurriculumProcess, permute_batch, num_workers > 1
    curr_proc = CurriculumProcess(
        stages={"a": base_pipe.process},
        schedule=CurriculumSchedule(stage_names=["a"], breakpoints=[(0, [1.0])]),
        stage_label_key="stage",
        initial_step=0,
    )
    with pytest.raises(ValueError, match="CurriculumProcess"):
        SuperBatchPool(
            pipeline=SynthPipeline(process=curr_proc, views={"clean": DenseLatentView()}),
            batch_size=2,
            pool_steps=2,
            device=device,
            seed=1,
            max_batches=2,
        )
    with pytest.raises(ValueError, match="permute_batch"):
        SuperBatchPool(
            pipeline=base_pipe,
            batch_size=2,
            pool_steps=2,
            device=device,
            seed=1,
            max_batches=2,
            interventions=(InterventionSpec(target_channel=0, mode="permute_batch"),),
        )
    loader = DataLoader(
        SuperBatchPool(
            pipeline=base_pipe,
            batch_size=2,
            pool_steps=2,
            device=device,
            seed=1,
            max_batches=4,
        ),
        batch_size=None,
        num_workers=2,
        multiprocessing_context="spawn",
    )
    with pytest.raises(ValueError, match="num_workers > 1"):
        _ = list(loader)

    # 5. Balanced hybrid super-batch pooling with pre-sliced pool_steps * K shards
    ode_dir = tmp_path / "ode"
    m_ode = build_chaotic_ode_bank(
        ode_dir,
        split="train",
        num_trajectories=32,
        channels=2,
        total_len=40,
        min_history_len=8,
        burn_in=10,
        device=device,
        master_seed=12,
    )
    hyb_pipe = SynthPipeline(
        process=ProcessGraph(
            name="BalancedHybridPool",
            outputs={"latent", "channel_contract"},
            graph=[
                BalancedHybridRouter(offline_fraction=0.5, family_key="src"),
                PackedMixtureNode(
                    families={
                        "online": build_tier1_root_mixture(seq_len=32, history_len=8, channels=2),
                        "offline": ShardPoolProcessNode(
                            node_path="offline",
                            channels=2,
                            seq_len=32,
                            history_len=8,
                            expected_manifest_sha256=m_ode.manifest_sha256,
                        ),
                    },
                    weights=[0.5, 0.5],
                    output_keys={"latent", "channel_contract"},
                    family_key="src",
                    history_len=8,
                    validate_branch_isolation=False,
                ),
            ],
        ),
        views={"clean": DenseLatentView()},
    )
    prefetch = HybridShardPrefetchDataset(
        banks={"offline": ode_dir},
        node_total_lens={"offline": 40},
        batch_size=8,  # pool_steps=2 * batch_size=4
        node_batch_sizes={"offline": 4},  # 50% of 8
        master_seed=55,
        max_batches=2,
    )
    cached_prefetch: dict[int, PrefetchedShardBatch] = {
        item.global_batch_id: item for item in prefetch
    }
    hyb_batches = list(
        SuperBatchPool(
            pipeline=hyb_pipe,
            batch_size=4,
            pool_steps=2,
            device=device,
            seed=55,
            max_batches=4,
            preloaded_shards_provider=lambda _ep, gpid, _pbs: cached_prefetch[gpid],
        )
    )
    assert len(hyb_batches) == 4
    for batch in hyb_batches:
        assert batch["clean"].x.shape == (4, 2, 40)
        assert torch.isfinite(batch["clean"].x).all()


def test_packed_subfamilies_rare_origin_bf16_and_legacy_state_dict() -> None:
    import pickle

    from aiono import (
        CovariateDriversNode,
        HeavyTailNode,
        LinkedDriversNode,
        SpectralGPNode,
        build_v2_fast_pipeline,
    )
    from aiono.processes.covariates import SUPPORTED_DRIVER_FAMILIES

    device = torch.device("cpu")
    seq_len, history_len = 64, 32
    total_len = seq_len + history_len

    # 1. SpectralGPNode(pack_kernels=True): finite, deterministic, handles partial/empty groups, survives bf16 & pickle
    gp_unpacked = SpectralGPNode(seq_len=seq_len, history_len=history_len, channels=4)
    legacy_sd = dict(gp_unpacked.state_dict())
    gp_packed = SpectralGPNode(
        seq_len=seq_len, history_len=history_len, channels=4, pack_kernels=True
    )
    gp_packed.load_state_dict(legacy_sd, strict=True)
    gp_packed_bf16 = pickle.loads(pickle.dumps(gp_packed)).bfloat16()
    s1 = gp_packed_bf16(
        ProcessState(batch_size=8, device=device, data={}, y={}, meta={"_rng_owned_by_graph": True}),
        rng=torch.Generator(device=device).manual_seed(111),
    )
    s2 = gp_packed_bf16(
        ProcessState(batch_size=8, device=device, data={}, y={}, meta={"_rng_owned_by_graph": True}),
        rng=torch.Generator(device=device).manual_seed(111),
    )
    assert s1.data["latent"].dtype == torch.float32
    assert s1.data["latent"].shape == (8, 4, total_len)
    assert torch.isfinite(s1.data["latent"]).all()
    torch.testing.assert_close(s1.data["latent"], s2.data["latent"], rtol=0.0, atol=0.0)

    # Zero-weight groups must be skipped without crashing (periodic-only & fbm-only)
    for only_k in ("rbf", "periodic", "fbm"):
        node = SpectralGPNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=3,
            kernels=(only_k,),
            pack_kernels=True,
        )
        out = node(
            ProcessState(batch_size=4, device=device, data={}, y={}, meta={"_rng_owned_by_graph": True}),
            rng=torch.Generator(device=device).manual_seed(7),
        ).data["latent"]
        assert out.shape == (4, 3, total_len) and torch.isfinite(out).all()

    # 2. HeavyTailNode(pack_distributions=True): distributional sanity, strict legacy state_dict, bf16 & pickle
    ht_ref = HeavyTailNode(seq_len=seq_len, history_len=history_len, channels=4)
    ht_legacy_sd = dict(ht_ref.state_dict())
    ht_packed = HeavyTailNode(
        seq_len=seq_len, history_len=history_len, channels=4, pack_distributions=True
    )
    ht_packed.load_state_dict(ht_legacy_sd, strict=True)
    ht_packed_bf16 = pickle.loads(pickle.dumps(ht_packed)).bfloat16()
    ht_out = ht_packed_bf16(
        ProcessState(batch_size=12, device=device, data={}, y={}, meta={"_rng_owned_by_graph": True}),
        rng=torch.Generator(device=device).manual_seed(222),
    )
    assert ht_out.data["latent"].dtype == torch.float32
    assert ht_out.data["latent"].shape == (12, 4, total_len)
    assert torch.isfinite(ht_out.data["latent"]).all()

    # Rare distribution with zero weight excluded completely
    ht_sparse = HeavyTailNode(
        seq_len=seq_len,
        history_len=history_len,
        channels=2,
        distributions=("student_t", "poisson"),
        weights=[0.0, 1.0],
        pack_distributions=True,
    )
    ht_s_out = ht_sparse(
        ProcessState(batch_size=6, device=device, data={}, y={}, meta={"_rng_owned_by_graph": True}),
        rng=torch.Generator(device=device).manual_seed(333),
    )
    assert torch.all(ht_s_out.meta["tier1_params"]["HeavyTailNode"]["dist_ids"] == 1)

    # 3. CovariateDriversNode(pack_families=True) rare_precedent per-slot origin accuracy!
    cov_ref = CovariateDriversNode(
        seq_len=seq_len,
        history_len=history_len,
        num_covariates=4,
        families=SUPPORTED_DRIVER_FAMILIES,
    )
    cov_sd = dict(cov_ref.state_dict())
    assert not any(k.endswith("_buf") for k in cov_sd)

    cov_rare = CovariateDriversNode(
        seq_len=seq_len,
        history_len=history_len,
        num_covariates=4,
        families=("step", "rare_precedent"),
        weights=[0.2, 0.8],
        rare_count_range=(1, 1),
        rare_width_range=(2, 2),
        rare_post_prob=0.0,  # STRICTLY NO events at t >= origin[b]!
        pack_families=True,
    )
    cov_rare.load_state_dict(cov_rare.state_dict(), strict=True)
    cov_rare_bf16 = pickle.loads(pickle.dumps(cov_rare)).bfloat16()
    distinct_origins = torch.tensor([36, 42, 50, 58, 66, 74, 82, 90], dtype=torch.int64)
    tgt_contract = ChannelContract.default_univariate(8, 2, total_len, device).replace(
        origin=distinct_origins
    )
    st_rare = ProcessState(
        batch_size=8,
        device=device,
        data={"channel_contract": tgt_contract},
        y={},
        meta={"origin_sampled": True, "_rng_owned_by_graph": True},
    )
    res_rare = cov_rare_bf16(st_rare, rng=torch.Generator(device=device).manual_seed(444))
    drv = res_rare.data["covariates"]
    fids = res_rare.meta["covariate_drivers"]["CovariateDriversNode"]["driver_family_ids"]
    for b_idx in range(8):
        orig_b = int(distinct_origins[b_idx].item())
        for c_idx in range(4):
            if int(fids[b_idx, c_idx].item()) == 1:
                assert float(drv[b_idx, c_idx, orig_b:].abs().max().item()) == 0.0
                assert float(drv[b_idx, c_idx, history_len:orig_b].sum().item()) == pytest.approx(2.0)

    # 4. LinkedDriversNode(pack_families=True): strict legacy state_dict, bf16, pickle, paired decoys & fast pipeline
    ld_ref = LinkedDriversNode(seq_len=seq_len, history_len=history_len, num_covariates=6)
    ld_sd = dict(ld_ref.state_dict())
    assert not any(k.endswith("_buf") for k in ld_sd)
    ld_packed = LinkedDriversNode(
        seq_len=seq_len, history_len=history_len, num_covariates=6, pack_families=True
    )
    ld_packed.load_state_dict(ld_sd, strict=True)
    _ = pickle.loads(pickle.dumps(ld_packed)).bfloat16()

    fast_pipe = build_v2_fast_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=4,
        p_future_cut=0.5,
    )
    fast_obs_a = fast_pipe(batch_size=12, device=device, batch_seed=555)["cutoff"]
    fast_obs_b = fast_pipe(batch_size=12, device=device, batch_seed=555)["cutoff"]
    torch.testing.assert_close(fast_obs_a.x, fast_obs_b.x, rtol=0.0, atol=0.0)
    assert fast_obs_a.x.dtype == torch.float32
    assert torch.isfinite(fast_obs_a.x).all()


def test_covariate_effects_edge_chunking_exact_parity_and_interventions() -> None:
    from aiono import CovariateEffectsNode, LinkedDriversNode

    device = torch.device("cpu")
    batch_size, seq_len, history_len, num_targets = 6, 48, 32, 3
    total_len = seq_len + history_len

    for num_genuine in (5, 8):
        roles = tuple(["genuine_driver"] * num_genuine + ["consequence", "independent_decoy"])
        num_cov = len(roles)
        targets = torch.randn(
            (batch_size, num_targets, total_len),
            generator=torch.Generator(device=device).manual_seed(10 + num_genuine),
        )
        tgt_contract = ChannelContract.default_univariate(batch_size, num_targets, total_len, device).replace(
            origin=torch.full((batch_size,), history_len + seq_len // 2, dtype=torch.int64)
        )
        ld = LinkedDriversNode(
            seq_len=seq_len,
            history_len=history_len,
            roles=roles,
            origin_frac_range=(0.5, 0.5),
            pack_families=True,
        )
        base_state = ld(
            ProcessState(
                batch_size=batch_size,
                device=device,
                data={"latent": targets.clone(), "channel_contract": tgt_contract},
                y={},
                meta={"origin_sampled": True, "_rng_owned_by_graph": True},
            ),
            rng=torch.Generator(device=device).manual_seed(20 + num_genuine),
        )

        interventions = (
            InterventionSpec(target_channel=num_targets + 1, mode="shift", value=3.5),
        )
        for do_specs in (None, interventions):
            def _run_with_chunk(chunk_size: int | None):
                import copy

                node = CovariateEffectsNode(
                    history_len=history_len,
                    edge_chunk_size=chunk_size,
                    edge_prob=1.0,
                )
                st = ProcessState(
                    batch_size=batch_size,
                    device=device,
                    data={
                        k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                        for k, v in base_state.data.items()
                    },
                    y=dict(base_state.y),
                    meta=copy.deepcopy(base_state.meta),
                    interventions=do_specs,
                )
                return node(st, rng=torch.Generator(device=device).manual_seed(999))

            ref = _run_with_chunk(None)
            for chunk_size in (1, 2, 3):
                cand = _run_with_chunk(chunk_size)
                torch.testing.assert_close(
                    cand.data["latent"], ref.data["latent"], atol=1e-6, rtol=1e-5
                )
                torch.testing.assert_close(
                    cand.meta["covariate_effects"]["effective_edge_mask"],
                    ref.meta["covariate_effects"]["effective_edge_mask"],
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    cand.data["channel_contract"].is_binary,
                    ref.data["channel_contract"].is_binary,
                    rtol=0,
                    atol=0,
                )
                assert (
                    cand.meta["covariate_effects"]["partner_indices"]
                    == ref.meta["covariate_effects"]["partner_indices"]
                )


def test_nested_mixtures_preserve_coupling_provenance_for_do_target() -> None:
    """Codex C1: nested target coupling inside an outer mixture must still block do(target)."""
    from aiono import (
        CovariateEffectsNode,
        IdentityCouplingNode,
        LinearFactorCouplingNode,
        LinkedDriversNode,
        build_tier1_root_mixture,
    )

    device = torch.device("cpu")
    seq_len, history_len = 48, 24
    inner_mix = PackedMixtureNode(
        families={"linear": LinearFactorCouplingNode(mode="power_law")},
        output_keys={"latent", "channel_contract"},
        family_key="inner_coupling_id",
        history_len=history_len,
    )
    outer_mix = PackedMixtureNode(
        families={"coupled": inner_mix, "id": IdentityCouplingNode()},
        weights=[1.0, 0.0],
        output_keys={"latent", "channel_contract"},
        family_key="outer_coupling_id",
        history_len=history_len,
    )
    graph = ProcessGraph(
        name="NestedCouplingGuard",
        outputs={"latent", "channel_contract"},
        graph=[
            build_tier1_root_mixture(seq_len=seq_len, history_len=history_len, channels=2),
            outer_mix,
            LinkedDriversNode(seq_len=seq_len, history_len=history_len, num_covariates=4),
            CovariateEffectsNode(history_len=history_len),
        ],
    )
    with pytest.raises(ValueError, match="do\\(target\\)"):
        graph(
            batch_size=4,
            device=device,
            rng=torch.Generator(device=device).manual_seed(7),
            interventions=(InterventionSpec(target_channel=0, mode="shift", value=1.0),),
        )


def test_legacy_8d72ef0_exact_rng_and_output_parity() -> None:
    """Codex H1 / Claude H1, M6, M7: frozen parity fixtures captured from main @ 8d72ef0.

    Checks exact RNG state SHA-256 and fp32 probability bit patterns across platforms,
    plus tight cross-platform numeric fingerprints (handles ARM64 vs x86_64 libm/FFT ULPs).
    """
    import hashlib

    from aiono import HeavyTailNode, SpectralGPNode, build_tier1_root_mixture, build_v2_covariate_pipeline

    def _rng_sha(g: torch.Generator) -> str:
        return hashlib.sha256(g.get_state().cpu().contiguous().numpy().tobytes()).hexdigest()

    def _assert_fingerprint(t: torch.Tensor, expected: dict[str, object]) -> None:
        f = t.detach().cpu().to(torch.float64).reshape(-1)
        assert float(f.sum().item()) == pytest.approx(expected["sum"], rel=1e-4, abs=1e-4)
        assert float(f.abs().sum().item()) == pytest.approx(expected["abs_sum"], rel=1e-4, abs=1e-4)
        assert float(f.norm().item()) == pytest.approx(expected["l2"], rel=1e-4, abs=1e-4)
        torch.testing.assert_close(
            f[:4], torch.tensor(expected["first4"], dtype=torch.float64), rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            f[-4:], torch.tensor(expected["last4"], dtype=torch.float64), rtol=1e-4, atol=1e-4
        )

    dev = torch.device("cpu")

    gp = SpectralGPNode(seq_len=64, history_len=32, channels=4)
    rng_gp = torch.Generator(device=dev).manual_seed(42)
    out_gp = gp(ProcessState(batch_size=4, device=dev, data={}, y={}, meta={}), rng=rng_gp)
    _assert_fingerprint(
        out_gp.data["latent"],
        {
            "sum": -354.971302121412,
            "abs_sum": 1197.4604138089344,
            "l2": 39.15081739493851,
            "first4": [-1.5546867847442627, -1.6180578470230103, -1.593422770500183, -1.6358282566070557],
            "last4": [1.2375197410583496, 1.1038414239883423, 0.7986507415771484, 0.4849957227706909],
        },
    )
    assert _rng_sha(rng_gp) == "60a80919e58034d3200c3fabba39cbe227f1084da279f2b76f5202a667740599"

    ht = HeavyTailNode(seq_len=64, history_len=32, channels=4, distributions=("poisson", "student_t"))
    rng_ht = torch.Generator(device=dev).manual_seed(42)
    out_ht = ht(ProcessState(batch_size=4, device=dev, data={}, y={}, meta={}), rng=rng_ht)
    _assert_fingerprint(
        out_ht.data["latent"],
        {
            "sum": 3122.5679576625116,
            "abs_sum": 3560.109180354979,
            "l2": 155.54140264456868,
            "first4": [1.0, 0.0, 2.0, 3.0],
            "last4": [0.5610426068305969, 0.28125330805778503, 0.3489063084125519, -0.9702489376068115],
        },
    )
    assert _rng_sha(rng_ht) == "c4177c73285fded6cc8d47fc0bfdf655acda83d2ca69b153dd7738ad4dbc66f9"

    mix = PackedMixtureNode(
        families={f"f{i}": _SimpleConstFamily(float(i)) for i in range(4)},
        weights=[0.1, 0.2, 0.3, 0.7],
        output_keys={"latent"},
    )
    assert [int(v) for v in mix.probs.view(torch.int32).tolist()] == [
        1033734617,
        1042123225,
        1047285446,
        1057609886,
    ]

    t1 = build_tier1_root_mixture(seq_len=64, history_len=32, channels=4)
    rng_t1 = torch.Generator(device=dev).manual_seed(42)
    out_t1 = t1(ProcessState(batch_size=8, device=dev, data={}, y={}, meta={}), rng=rng_t1)
    _assert_fingerprint(
        out_t1.data["latent"],
        {
            "sum": 28.393803497742347,
            "abs_sum": 2500.325645681144,
            "l2": 72.73628862572899,
            "first4": [-2.3971753120422363, -2.264329671859741, -1.3740875720977783, -0.4159013628959656],
            "last4": [0.2381373792886734, 0.17224615812301636, 0.10559608042240143, 0.04529614746570587],
        },
    )
    assert _rng_sha(rng_t1) == "2d12caf720955f2efddc6dd18a3c10928680412f28c4bdc04acce918c4bcd7a2"

    vp = build_v2_covariate_pipeline(
        seq_len=64, history_len=32, num_targets=4, p_future_cut=0.5, permute_channels=True
    )
    out_vp = vp(batch_size=8, device=dev, batch_seed=42)["cutoff"]
    _assert_fingerprint(
        out_vp.x,
        {
            "sum": 1171.8470985120457,
            "abs_sum": 3453.2969032339743,
            "l2": 75.63700117674527,
            "first4": [0.46369630098342896, 0.48992791771888733, 0.6933491826057434, 0.629971981048584],
            "last4": [0.47738009691238403, 0.31230467557907104, -0.1699855923652649, 0.09634287655353546],
        },
    )


def test_host_probs_cache_mutation_transforms_pickle_and_inference_mode() -> None:
    """Codex H2 / Claude M2, L1: _HostProbsCache across .double(), replace, pickle, inference_mode."""
    import pickle

    from aiono import CovariateDriversNode, HeavyTailNode, LinkedDriversNode, SpectralGPNode

    def _factories():
        return [
            (
                "probs",
                lambda w: PackedMixtureNode(
                    families={"a": _SimpleConstFamily(0.0), "b": _SimpleConstFamily(1.0)},
                    weights=w,
                    output_keys={"latent"},
                    schedule_mode="deterministic_quota",
                ),
                lambda m: m._get_host_probs(),
            ),
            (
                "kernel_probs",
                lambda w: SpectralGPNode(
                    seq_len=32, history_len=16, channels=2, kernels=("rbf", "periodic"), kernel_weights=w, pack_kernels=True
                ),
                lambda m: m._get_host_kernel_probs(),
            ),
            (
                "dist_probs",
                lambda w: HeavyTailNode(
                    seq_len=32, history_len=16, channels=2, distributions=("student_t", "poisson"), weights=w, pack_distributions=True
                ),
                lambda m: m._get_host_dist_probs(),
            ),
            (
                "family_probs",
                lambda w: CovariateDriversNode(
                    seq_len=32, history_len=16, num_covariates=2, families=("step", "gauss"), weights=w, pack_families=True
                ),
                lambda m: m._get_host_family_probs(),
            ),
            (
                "family_probs",
                lambda w: LinkedDriversNode(
                    seq_len=32, history_len=16, roles=("genuine_driver", "independent_decoy"), families=("step", "gauss"), weights=w, pack_families=True
                ),
                lambda m: m._get_host_family_probs(),
            ),
        ]

    for buf_name, make, getter in _factories():
        # 1. .double() followed by in-place mutation [1, 0] -> [0, 1]
        m_dbl = make([1.0, 0.0]).double()
        getattr(m_dbl, buf_name).copy_(torch.tensor([0.0, 1.0], dtype=torch.float64))
        assert getter(m_dbl) == pytest.approx((0.0, 1.0))

        # 1b. In-place mutation BEFORE .double() must flush pending changes first
        m_rev = make([1.0, 0.0])
        getattr(m_rev, buf_name).copy_(torch.tensor([0.0, 1.0], dtype=torch.float32))
        m_rev = m_rev.double()
        assert getter(m_rev) == pytest.approx((0.0, 1.0))

        # 2. Direct buffer replacement
        m_rep = make([1.0, 0.0])
        setattr(m_rep, buf_name, torch.tensor([0.0, 1.0], dtype=torch.float32))
        assert getter(m_rep) == pytest.approx((0.0, 1.0))

        # 3. In-place mutation immediately before pickle (no intervening lookup)
        m_pkl = make([1.0, 0.0])
        getattr(m_pkl, buf_name).copy_(torch.tensor([0.0, 1.0], dtype=torch.float32))
        restored = pickle.loads(pickle.dumps(m_pkl))
        assert getter(restored) == pytest.approx((0.0, 1.0))

        # 4. Strict fp32 reload restores exact probs
        m_src = make([0.1, 0.9])
        sd_fp32 = dict(m_src.state_dict())
        m_dst = make([0.5, 0.5])
        m_dst.load_state_dict(sd_fp32, strict=True)
        assert getter(m_dst)[0] == pytest.approx(0.1, rel=1e-6)
        assert getter(m_dst)[1] == pytest.approx(0.9, rel=1e-6)

        # 5. Live .bfloat16() preserves fp64 precision in host cache
        m_bf16 = make([0.1, 0.9]).bfloat16()
        assert getter(m_bf16)[0] == pytest.approx(0.1, rel=1e-6)
        assert getter(m_bf16)[1] == pytest.approx(0.9, rel=1e-6)

        # 6. Construction under torch.inference_mode() must not crash on _version
        with torch.inference_mode():
            m_inf = make([0.2, 0.8])
        assert getter(m_inf)[0] == pytest.approx(0.2, rel=1e-6)


def test_rng_owned_by_graph_does_not_leak_after_seq() -> None:
    """Codex H3 / Claude L2: Seq must restore _rng_owned_by_graph on original caller state."""
    from aiono.processes.graph import Seq

    dev = torch.device("cpu")
    mix = PackedMixtureNode(
        families={f"f{i}": _SimpleConstFamily(float(i)) for i in range(4)},
        output_keys={"latent"},
        schedule_mode="deterministic_quota",
    )
    seq = Seq([mix])
    orig_state = ProcessState(batch_size=4, device=dev, data={}, y={}, meta={})
    seq_out = seq(orig_state, rng=torch.Generator(device=dev).manual_seed(10))
    assert "_rng_owned_by_graph" not in orig_state.meta
    assert "_rng_owned_by_graph" not in seq_out.meta

    gen = torch.Generator(device=dev).manual_seed(42)
    out1 = mix(orig_state, rng=gen)
    out2 = mix(orig_state, rng=gen)
    assert out1.meta["family_seeds"] != out2.meta["family_seeds"]


def test_nested_shard_provenance_and_direct_samples_digest_sync(tmp_path) -> None:
    """Codex H4 / Claude M3: recursive shard mapping precedence & samples digest sync."""
    from aiono import DenseLatentView, Observation, SynthPipeline, build_tier1_root_mixture
    from aiono.datasets.hybrid import PrefetchedShardBatch
    from aiono.processes.shard_pool import ShardPoolProcessNode

    dev = torch.device("cpu")
    seq_len, hist_len, batch_size = 16, 8, 8
    total_len = seq_len + hist_len

    def _make_shard(node_path: str, n: int) -> PrefetchedShardTensor:
        rids = torch.arange(n, dtype=torch.int64)
        offs = torch.zeros(n, dtype=torch.int64)
        data = rids.to(torch.float32)[:, None, None].expand(n, 1, total_len).clone()
        return PrefetchedShardTensor(
            data=data,
            manifest_sha256="f" * 64,
            plan_digest=compute_plan_digest(
                manifest_sha256="f" * 64, node_path=node_path, row_ids=rids, crop_offsets=offs
            ),
            node_path=node_path,
            split="train",
            saw_text=False,
            benchmark_tag=None,
            shard_ids=torch.zeros(n, dtype=torch.int64),
            row_ids=rids,
            local_row_ids=rids,
            crop_offsets=offs,
            has_oracle=False,
            reuse_stats={},
        )

    # 1. Single active quota family (row_ids len == parent B, permuted order)
    shard_all = _make_shard("off_all", batch_size)
    mix_single = PackedMixtureNode(
        families={
            "off": ShardPoolProcessNode(
                node_path="off_all",
                channels=1,
                seq_len=seq_len,
                history_len=hist_len,
                normalize_prefix_h=False,
            ),
            "unused": _SimpleConstFamily(0.0),
        },
        weights=[1.0, 0.0],
        output_keys={"latent", "channel_contract"},
        schedule_mode="deterministic_quota",
        history_len=hist_len,
    )
    st_single = ProcessGraph(
        name="SingleQuotaOff", outputs={"latent", "channel_contract"}, graph=[mix_single]
    )(
        batch_size=batch_size,
        device=dev,
        rng=torch.Generator(device=dev).manual_seed(17),
        preloaded_shards={"off_all": shard_all},
    )
    obs_single = DenseLatentView()(st_single).slice_batch(slice(2, 6))
    expected_rows = obs_single.x[:, 0, 0].to(torch.int64).tolist()
    sp_single = obs_single.meta["process"]["shard_provenance"]["off_all"]
    assert sp_single["row_ids"].tolist() == expected_rows
    assert sp_single["plan_digest"] == compute_plan_digest(
        manifest_sha256="f" * 64,
        node_path="off_all",
        row_ids=sp_single["row_ids"],
        crop_offsets=sp_single["crop_offsets"],
    )

    # 2. Nested online/offline mixture + 1-row slice (must never IndexError or mislabel online rows)
    inner_hyb = PackedMixtureNode(
        families={
            "online": build_tier1_root_mixture(seq_len=seq_len, history_len=hist_len, channels=1),
            "offline": ShardPoolProcessNode(
                node_path="off_nested",
                channels=1,
                seq_len=seq_len,
                history_len=hist_len,
                normalize_prefix_h=False,
            ),
        },
        weights=[0.5, 0.5],
        output_keys={"latent", "channel_contract"},
        family_key="inner_src",
        schedule_mode="deterministic_quota",
        history_len=hist_len,
    )
    outer_wrap = PackedMixtureNode(
        families={"sub": inner_hyb},
        weights=[1.0],
        output_keys={"latent", "channel_contract"},
        family_key="outer_src",
        schedule_mode="deterministic_quota",
        history_len=hist_len,
    )
    shard_nested = _make_shard("off_nested", batch_size)
    st_nested = ProcessGraph(
        name="NestedOff", outputs={"latent", "channel_contract"}, graph=[outer_wrap]
    )(
        batch_size=batch_size,
        device=dev,
        rng=torch.Generator(device=dev).manual_seed(29),
        preloaded_shards={"off_nested": shard_nested},
    )
    obs_nested_full = DenseLatentView()(st_nested)
    for row_idx in range(batch_size):
        row_obs = obs_nested_full.slice_batch(slice(row_idx, row_idx + 1))
        sub_meta = row_obs.meta["process"]["packed_mixtures"]["outer_src"]["family_meta"]["sub"]
        inner_meta = sub_meta["packed_mixtures"]["inner_src"]
        if inner_meta["family_counts"]["offline"] == 1:
            assert "off_nested" in row_obs.meta["process"]["shard_provenance"]
            rid = int(row_obs.meta["process"]["shard_provenance"]["off_nested"]["row_ids"].item())
            assert int(row_obs.x[0, 0, 0].item()) == rid
        else:
            assert "off_nested" not in row_obs.meta["process"]["shard_provenance"]

    # 3. Direct offline ProcessGraph syncs samples[node]['plan_digest']
    direct_pipe = SynthPipeline(
        process=ProcessGraph(
            name="DirectOff",
            outputs={"latent", "channel_contract"},
            graph=[
                ShardPoolProcessNode(
                    node_path="direct_off", channels=1, seq_len=seq_len, history_len=hist_len
                )
            ],
        ),
        views={"clean": DenseLatentView()},
    )
    direct_obs = direct_pipe(
        batch_size=batch_size,
        device=dev,
        batch_seed=3,
        preloaded_shards=PrefetchedShardBatch(
            shards={"direct_off": _make_shard("direct_off", batch_size)},
            global_batch_id=0,
            epoch=0,
            rank=0,
            world_size=1,
            batch_size=batch_size,
            reuse_stats={},
        ),
    )["clean"].slice_batch(slice(1, 5))
    sp_dir = direct_obs.meta["process"]["shard_provenance"]["direct_off"]
    smp_dir = direct_obs.meta["process"]["samples"]["direct_off"]
    assert smp_dir["plan_digest"] == sp_dir["plan_digest"]
    assert smp_dir["row_ids"].tolist() == sp_dir["row_ids"].tolist()


def test_genuine_indices_not_permuted_at_b_eq_g_and_singleton_buffer_isolation() -> None:
    """Codex H5 & H6: static [G] channel indices survive B==G quota perm; B==1 buffers never alias."""
    from aiono import CovariateDriversNode, CovariateEffectsNode, LinkedDriversNode

    dev = torch.device("cpu")
    seq_len, hist_len, batch_size = 32, 24, 4
    total_len = seq_len + hist_len
    roles = ("genuine_driver", "genuine_driver", "genuine_driver", "genuine_driver")

    # 1. B == G == 4 inside quota mixture with non-identity permutation
    for validate_iso in (False, True):
        effects = CovariateEffectsNode(history_len=hist_len, edge_prob=1.0)
        mix = PackedMixtureNode(
            families={"eff": effects, "unused": _SimpleConstFamily(0.0)},
            weights=[1.0, 0.0],
            output_keys={"latent", "channel_contract"},
            schedule_mode="deterministic_quota",
            validate_branch_isolation=validate_iso,
            history_len=hist_len,
        )
        ld = LinkedDriversNode(seq_len=seq_len, history_len=hist_len, roles=roles, origin_frac_range=(0.5, 0.5))
        tgt = torch.randn((batch_size, 2, total_len), generator=torch.Generator(device=dev).manual_seed(5))
        base_state = ld(
            ProcessState(
                batch_size=batch_size,
                device=dev,
                data={"latent": tgt, "channel_contract": ChannelContract.default_univariate(batch_size, 2, total_len, dev).replace(origin=torch.full((batch_size,), hist_len + seq_len // 2, dtype=torch.int64))},
                y={},
                meta={"origin_sampled": True},
            ),
            rng=torch.Generator(device=dev).manual_seed(6),
        )
        assert "genuine_indices_tensor" not in base_state.data["_covariate_link_state"]
        out_mix = mix(
            ProcessState(
                batch_size=batch_size,
                device=dev,
                data=dict(base_state.data),
                y=dict(base_state.y),
                meta={**base_state.meta, "_rng_owned_by_graph": True},
            ),
            rng=torch.Generator(device=dev).manual_seed(7),
        )
        # Re-running single-family effects on the exact permuted row order and un-permuting must match.
        fam_seed = out_mix.meta["family_seeds"]["eff"]
        fam_ridx = out_mix.meta["packed_mixtures"][out_mix.meta["packed_mixture_keys"][-1]]["family_meta"]["eff"]["row_indices"]
        inv_ridx = torch.argsort(fam_ridx)
        from aiono.processes.graph import _slice_value

        st_perm = ProcessState(
            batch_size=batch_size,
            device=dev,
            data={k: _slice_value(v, fam_ridx, batch_size) for k, v in base_state.data.items()},
            y=dict(base_state.y),
            meta=dict(base_state.meta),
        )
        out_ref = CovariateEffectsNode(history_len=hist_len, edge_prob=1.0)(
            st_perm, rng=torch.Generator(device=dev).manual_seed(fam_seed)
        )
        torch.testing.assert_close(
            out_mix.data["latent"], out_ref.data["latent"][inv_ridx], rtol=1e-6, atol=1e-6
        )

    # 2. Singleton B=1 mutation of returned role_ids / driver_family_ids must not corrupt buffers
    cov = CovariateDriversNode(
        seq_len=seq_len,
        history_len=hist_len,
        num_covariates=2,
        families=("step", "gauss", "price", "promo", "calendar"),
        channel_families=("step", "calendar"),
    )
    out_c1 = cov(ProcessState(batch_size=1, device=dev, data={}, y={}, meta={}), rng=torch.Generator(device=dev).manual_seed(1))
    out_c1.meta["covariate_drivers"]["CovariateDriversNode"]["driver_family_ids"].zero_()
    out_c2 = cov(ProcessState(batch_size=2, device=dev, data={}, y={}, meta={}), rng=torch.Generator(device=dev).manual_seed(2))
    assert out_c2.meta["covariate_drivers"]["CovariateDriversNode"]["driver_family_ids"][:, 1].tolist() == [4, 4]

    ld1 = LinkedDriversNode(
        seq_len=seq_len,
        history_len=hist_len,
        roles=("genuine_driver", "independent_decoy"),
        families=("step", "gauss", "price", "promo", "calendar"),
        channel_families=("step", "calendar"),
    )
    out_l1 = ld1(ProcessState(batch_size=1, device=dev, data={}, y={}, meta={}), rng=torch.Generator(device=dev).manual_seed(1))
    out_l1.meta["covariate_roles"]["role_ids"].fill_(99)
    out_l1.meta["covariate_roles"]["driver_family_ids"].zero_()
    out_l2 = ld1(ProcessState(batch_size=2, device=dev, data={}, y={}, meta={}), rng=torch.Generator(device=dev).manual_seed(2))
    assert out_l2.meta["covariate_roles"]["role_ids"][:, 1].tolist() == [4, 4]
    assert out_l2.meta["covariate_roles"]["driver_family_ids"][:, 1].tolist() == [4, 4]


def test_packed_gp_and_drivers_zero_randint_sync_in_graph(monkeypatch) -> None:
    """Codex M1 / Claude M1: packed GP and driver nodes must derive host seed before RNG use."""
    import aiono.processes.graph as graph_mod
    from aiono import CovariateDriversNode, LinkedDriversNode, SpectralGPNode

    orig_derive = graph_mod._derive_host_seed_from_rng
    orig_randint = torch.randint

    def _guarded_derive(*args, **kwargs):
        def _fail_randint(*_a, **_kw):
            raise AssertionError("Unexpected fallback torch.randint sync in _derive_host_seed_from_rng!")

        graph_mod.torch.randint = _fail_randint  # type: ignore[assignment]
        try:
            return orig_derive(*args, **kwargs)
        finally:
            graph_mod.torch.randint = orig_randint  # type: ignore[assignment]

    monkeypatch.setattr(graph_mod, "_derive_host_seed_from_rng", _guarded_derive)
    monkeypatch.setattr("aiono.processes.gp._derive_host_seed_from_rng", _guarded_derive)
    monkeypatch.setattr("aiono.processes.covariates._derive_host_seed_from_rng", _guarded_derive)
    dev = torch.device("cpu")
    for op in (
        SpectralGPNode(seq_len=32, history_len=16, channels=2, pack_kernels=True),
        CovariateDriversNode(
            seq_len=32, history_len=16, num_covariates=4, pack_families=True, out_key="latent"
        ),
        LinkedDriversNode(
            seq_len=32, history_len=16, num_covariates=4, pack_families=True, out_key="latent"
        ),
    ):
        g = ProcessGraph(name="SyncFree", outputs={"latent"}, graph=[op])
        _ = g(batch_size=4, device=dev, rng=torch.Generator(device=dev).manual_seed(12))


def test_super_batch_pool_storage_release_and_topology_guards(tmp_path) -> None:
    """Codex M2 & M4 / Claude M4 & M5: weakref release before next refill & epoch/rank/world checks."""
    import gc
    import weakref

    from aiono import DenseLatentView, Observation, SuperBatchPool, SynthPipeline
    from aiono.datasets.hybrid import PrefetchedShardBatch

    dev = torch.device("cpu")
    created_refs: list[weakref.ReferenceType[torch.Tensor]] = []

    class _TrackedFamily(ProcessOp):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            if created_refs:
                gc.collect()
                assert created_refs[-1]() is None, "Previous pool storage still alive at refill!"
            buf = torch.ones((state.batch_size, 2, 16), device=state.device, dtype=torch.float32)
            created_refs.append(weakref.ref(buf))
            state.data["latent"] = buf
            return state

    pipe = SynthPipeline(
        process=ProcessGraph(name="MemTest", outputs={"latent"}, graph=[_TrackedFamily()]),
        views={"clean": DenseLatentView()},
    )
    it = iter(SuperBatchPool(pipeline=pipe, batch_size=2, pool_steps=3, device=dev, seed=1, max_batches=6))
    while True:
        try:
            item = next(it)
        except StopIteration:
            break
        del item
    gc.collect()
    assert created_refs[-1]() is None

    # Truncated final pool must release immediately upon yielding the last requested batch.
    created_refs.clear()
    it_trunc = iter(SuperBatchPool(pipeline=pipe, batch_size=2, pool_steps=4, device=dev, seed=2, max_batches=2))
    first = next(it_trunc)
    del first
    second = next(it_trunc)
    del second
    assert next(it_trunc, None) is None
    gc.collect()
    assert created_refs[-1]() is None

    # clone_slices=True must clone tensors inside unrecognized process metadata dicts.
    raw_custom = torch.arange(4, dtype=torch.float32)
    obs = Observation(x=torch.zeros((4, 1, 8)), y={}, meta={"process": {"custom_extra": {"t": raw_custom}}})
    cloned = obs.slice_batch(slice(0, 2), clone_tensors=True)
    raw_custom.fill_(99.0)
    assert float(cloned.meta["process"]["custom_extra"]["t"].abs().max().item()) == 3.0

    # Reject mismatched epoch, rank, and world_size on PrefetchedShardBatch.
    for bad_ep, bad_rank, bad_ws, msg in (
        (0, 0, 1, "epoch"),
        (1, 1, 2, "rank"),
        (1, 0, 2, "world_size"),
    ):
        with pytest.raises(ValueError, match=msg):
            list(
                SuperBatchPool(
                    pipeline=pipe,
                    batch_size=2,
                    pool_steps=2,
                    device=dev,
                    seed=3,
                    max_batches=2,
                    epoch=1,
                    rank=0,
                    world_size=1,
                    preloaded_shards_provider=lambda _e, gpid, _bs, be=bad_ep, br=bad_rank, bw=bad_ws: PrefetchedShardBatch(
                        shards={}, global_batch_id=gpid, epoch=be, rank=br, world_size=bw, batch_size=4, reuse_stats={}
                    ),
                )
            )


def test_observation_slice_metadata_missingness_ecg_and_wrapperless() -> None:
    """Codex M3 / Claude H2 & L3: Missingness replay, B=1 gap_length, uncoupled_calendar, ECG A0, wrapper-less."""
    from aiono import DenseLatentView, ECGLeadsView, MissingnessView, Observation, SynthPipeline, ViewChain
    from aiono.core.types import LatentState

    dev = torch.device("cpu")
    # 1. MissingnessView exact mask replay after slicing (contiguous + repeated [0,0] + nested)
    miss_pipe = SynthPipeline(
        process=ProcessGraph(name="MissTest", outputs={"latent"}, graph=[_SimpleConstFamily(1.0)]),
        views={
            "miss": ViewChain(
                DenseLatentView(),
                MissingnessView(dropout_prob=0.5, gap_prob=0.5, gap_length=2, hold_prob=0.3),
            )
        },
    )
    full_m = miss_pipe(batch_size=8, device=dev, batch_seed=19)["miss"]
    full_masks = MissingnessView.sample_masks(full_m.view_meta("MissingnessView"), shape=tuple(full_m.x.shape), device=dev)
    for idx in (slice(2, 6), torch.tensor([5, 1, 1, 7], dtype=torch.int64)):
        sl = full_m.slice_batch(idx)
        sl_masks = MissingnessView.sample_masks(sl.view_meta("MissingnessView"), shape=tuple(sl.x.shape), device=dev)
        for k in full_masks:
            torch.testing.assert_close(sl_masks[k], full_masks[k][idx], rtol=0, atol=0)
    # Nested slice of slice
    nested_sl = full_m.slice_batch(slice(1, 7)).slice_batch(torch.tensor([3, 0], dtype=torch.int64))
    nested_masks = MissingnessView.sample_masks(nested_sl.view_meta("MissingnessView"), shape=tuple(nested_sl.x.shape), device=dev)
    for k in full_masks:
        torch.testing.assert_close(nested_masks[k], full_masks[k][torch.tensor([4, 1], dtype=torch.int64)], rtol=0, atol=0)

    # B=1 duplicated [0, 0] keeps gap_length scalar shape (1,)
    one_m = miss_pipe(batch_size=1, device=dev, batch_seed=21)["miss"]
    dup_m = one_m.slice_batch(torch.tensor([0, 0], dtype=torch.int64))
    assert dup_m.view_meta("MissingnessView")["gap_length"].shape == (1,)
    _ = MissingnessView.sample_masks(dup_m.view_meta("MissingnessView"), shape=tuple(dup_m.x.shape), device=dev)

    # 2. uncoupled_calendar_channels moved to meta["pool"]["covariate_roles"]
    cal_obs = Observation(
        x=torch.zeros((4, 1, 8)),
        y={},
        meta={
            "process": {
                "covariate_roles": {
                    "uncoupled_calendar_mask": torch.tensor([[False], [True], [False], [False]]),
                    "uncoupled_calendar_channels": [0],
                }
            }
        },
    )
    cal_sl = cal_obs.slice_batch(slice(0, 1))
    assert "uncoupled_calendar_channels" not in cal_sl.meta["process"]["covariate_roles"]
    assert cal_sl.meta["process"]["pool"]["covariate_roles"]["uncoupled_calendar_channels"] == [0]

    # 3. ECGLeadsView static A0[C, K] preserved when B == C
    ecg_view = ECGLeadsView(A0=torch.eye(4, 2), jitter_std=0.0, max_delay=0)
    c_leads = int(ecg_view.A0.shape[0])
    ls = LatentState(
        centers=torch.empty((c_leads, 0)),
        latent=torch.randn((c_leads, ecg_view.A0.shape[1], 16)),
        events=None,
        y={},
        meta={},
    )
    ecg_obs = ecg_view(ls, rng=torch.Generator(device=dev).manual_seed(5))
    ecg_sl = ecg_obs.slice_batch(slice(0, 2))
    assert ecg_sl.meta["A0"].shape == ecg_obs.meta["A0"].shape

    # 4. Wrapper-less process Observation must NOT double-slice samples
    wrap_obs = Observation(
        x=torch.zeros((4, 1, 8)),
        y={},
        meta={"samples": {"node": {"vals": torch.tensor([10, 20, 30, 40])}}, "covariate_roles": {"role_ids": torch.arange(4)}},
    )
    wrap_sl = wrap_obs.slice_batch(torch.tensor([2, 0, 3, 1], dtype=torch.int64))
    assert wrap_sl.meta["samples"]["node"]["vals"].tolist() == [30, 10, 40, 20]


def test_narrow_isolation_structural_guards_and_tuple_cloning() -> None:
    """Codex M7 / Claude L7: nested key deletion, shape change, tuple isolation, and true-mode deletion."""
    dev = torch.device("cpu")

    class _BadStructNode(ProcessOp):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.mode = mode

        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            if self.mode == "del_nested":
                del state.data["nested"]["inner"]
            elif self.mode == "resize_data":
                state.data["keep_me"].resize_(2)
            elif self.mode == "mutate_tuple":
                state.data["pair"][0].zero_()
            elif self.mode == "del_parent":
                del state.data["keep_me"]
            state.data["latent"] = torch.ones((state.batch_size, 1, 4), device=state.device)
            return state

    for mode, val_iso, match in (
        ("del_nested", False, "nested|deleted|structure"),
        ("resize_data", False, "shape|structure"),
        ("del_parent", True, "deleted"),
    ):
        st = ProcessState(
            batch_size=4,
            device=dev,
            data={"keep_me": torch.ones(4), "nested": {"inner": torch.ones(4)}},
            y={},
            meta={"_rng_owned_by_graph": True},
        )
        node = PackedMixtureNode(
            families={"b": _BadStructNode(mode)},
            output_keys={"latent"},
            schedule_mode="deterministic_quota",
            validate_branch_isolation=val_iso,
        )
        with pytest.raises(ValueError, match=match):
            node(st, rng=torch.Generator(device=dev).manual_seed(1))

    # Tuple-contained tensors must remain isolated even when validate_branch_isolation=False.
    t_tup = torch.tensor([1.0, 2.0, 3.0, 4.0])
    st_tup = ProcessState(
        batch_size=4,
        device=dev,
        data={"pair": (t_tup,)},
        y={},
        meta={"_rng_owned_by_graph": True},
    )
    node_tup = PackedMixtureNode(
        families={"b": _BadStructNode("mutate_tuple")},
        output_keys={"latent"},
        schedule_mode="deterministic_quota",
        validate_branch_isolation=False,
    )
    node_tup(st_tup, rng=torch.Generator(device=dev).manual_seed(2))
    assert t_tup.tolist() == [1.0, 2.0, 3.0, 4.0]


def test_round2_switch_scope_do_target_cache_tuples_and_replay_fixes() -> None:
    """Round 2 review fixes: Switch/Scope C1, cache H1/H2, tuples H3, Missingness+pool, sequential mixtures, single-op."""
    import gc
    import weakref

    from aiono import (
        CovariateDriversNode,
        CovariateEffectsNode,
        DenseLatentView,
        IdentityCouplingNode,
        LinearFactorCouplingNode,
        LinkedDriversNode,
        MissingnessView,
        Observation,
        SamplingAggregationView,
        Scope,
        SuperBatchPool,
        Switch,
        SynthPipeline,
        ViewChain,
        build_tier1_root_mixture,
    )

    dev = torch.device("cpu")
    seq_len, hist_len = 48, 24

    from aiono.processes.graph import Seq

    # 1. Codex C1: Switch and Scope wrapping coupled mixture must block do(target)
    for wrapper_kind in ("switch", "scope"):
        root_and_couple = PackedMixtureNode(
            families={
                "coupled": Seq(
                    [
                        build_tier1_root_mixture(
                            seq_len=seq_len, history_len=hist_len, channels=2, family_key="inner_r"
                        ),
                        LinearFactorCouplingNode(mode="power_law"),
                    ]
                )
            },
            output_keys={"latent", "channel_contract"},
            family_key="wrapped_coupling_id",
            history_len=hist_len,
        )
        if wrapper_kind == "switch":
            wrap: ProcessOp = Switch(
                label_key="route_id",
                default=build_tier1_root_mixture(
                    seq_len=seq_len, history_len=hist_len, channels=2, family_key="wrapped_coupling_id"
                ),
                cases={1: root_and_couple},
            )

            class _SetRoute(ProcessOp):
                def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
                    state.y["route_id"] = torch.ones((state.batch_size,), dtype=torch.int64, device=state.device)
                    return state

            ops: list[ProcessOp] = [
                _SetRoute(),
                wrap,
                LinkedDriversNode(seq_len=seq_len, history_len=hist_len, num_covariates=4),
                CovariateEffectsNode(history_len=hist_len),
            ]
        else:
            ops = [
                Scope(prefix="sc", op=root_and_couple),
                LinkedDriversNode(
                    seq_len=seq_len,
                    history_len=hist_len,
                    num_covariates=4,
                    target_key="sc.latent",
                    target_contract_key="sc.channel_contract",
                ),
                CovariateEffectsNode(
                    history_len=hist_len,
                    target_key="sc.latent",
                    target_contract_key="sc.channel_contract",
                ),
            ]
        g = ProcessGraph(name=f"Wrap_{wrapper_kind}", outputs={"latent", "channel_contract"}, graph=ops)
        with pytest.raises(ValueError, match="do\\(target\\)"):
            g(
                batch_size=4,
                device=dev,
                rng=torch.Generator(device=dev).manual_seed(3),
                interventions=(InterventionSpec(target_channel=0, mode="shift", value=1.0),),
            )

    # 2. Codex H1 / Claude R1: mutate-then-.double(), bf16 replace/mutate, inference-mode mutate
    mix_m = PackedMixtureNode(
        families={"a": _SimpleConstFamily(0.0), "b": _SimpleConstFamily(1.0)},
        weights=[1.0, 0.0],
        output_keys={"latent"},
        schedule_mode="deterministic_quota",
    )
    mix_m.probs.copy_(torch.tensor([0.0, 1.0], dtype=torch.float32))
    mix_m = mix_m.double()
    assert mix_m._get_host_probs() == pytest.approx((0.0, 1.0))

    mix_bf = PackedMixtureNode(
        families={"a": _SimpleConstFamily(0.0), "b": _SimpleConstFamily(1.0)},
        weights=[1.0, 0.0],
        output_keys={"latent"},
        schedule_mode="deterministic_quota",
    ).bfloat16()
    mix_bf.probs = torch.tensor([0.0, 1.0], dtype=torch.bfloat16)
    assert mix_bf._get_host_probs() == pytest.approx((0.0, 1.0))
    mix_bf.probs.copy_(torch.tensor([1.0, 0.0], dtype=torch.bfloat16))
    assert mix_bf._get_host_probs() == pytest.approx((1.0, 0.0))

    with torch.inference_mode():
        mix_inf = PackedMixtureNode(
            families={"a": _SimpleConstFamily(0.0), "b": _SimpleConstFamily(1.0)},
            weights=[1.0, 0.0],
            output_keys={"latent"},
            schedule_mode="deterministic_quota",
        )
        mix_inf.probs.copy_(torch.tensor([0.0, 1.0], dtype=torch.float32))
        assert mix_inf._get_host_probs() == pytest.approx((0.0, 1.0))

    # 3. Codex H2: exact strict fp32 checkpoint replay on quota boundary weights
    boundary_w = [0.4686737992358, 0.5313262007642]
    m_orig = PackedMixtureNode(
        families={"a": _SimpleConstFamily(0.0), "b": _SimpleConstFamily(1.0)},
        weights=boundary_w,
        output_keys={"latent"},
        schedule_mode="deterministic_quota",
    )
    sd_b = dict(m_orig.state_dict())
    m_reload = PackedMixtureNode(
        families={"a": _SimpleConstFamily(0.0), "b": _SimpleConstFamily(1.0)},
        weights=[0.5, 0.5],
        output_keys={"latent"},
        schedule_mode="deterministic_quota",
    )
    m_reload.load_state_dict(sd_b, strict=True)
    st_a = m_orig(ProcessState(batch_size=128, device=dev, data={}, y={}, meta={"_rng_owned_by_graph": True}), rng=torch.Generator(device=dev).manual_seed(0))
    st_b = m_reload(ProcessState(batch_size=128, device=dev, data={}, y={}, meta={"_rng_owned_by_graph": True}), rng=torch.Generator(device=dev).manual_seed(0))
    assert st_a.meta["family_counts"] == st_b.meta["family_counts"]

    # 4. Codex H3: tuple-contained tensors isolated under BOTH validate_branch_isolation=True and False
    class _MutateTupleNode(ProcessOp):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            state.data["pair"][0].zero_()
            state.meta["meta_pair"][0].zero_()
            state.data["latent"] = torch.ones((state.batch_size, 1, 4), device=state.device)
            return state

    for iso_flag in (True, False):
        d_t = torch.tensor([1.0, 2.0, 3.0, 4.0])
        m_t = torch.tensor([5.0, 6.0])
        st_tup = ProcessState(
            batch_size=4,
            device=dev,
            data={"pair": (d_t,)},
            y={},
            meta={"meta_pair": (m_t,), "_rng_owned_by_graph": True},
        )
        m_iso = PackedMixtureNode(
            families={"x": _MutateTupleNode()},
            output_keys={"latent"},
            schedule_mode="deterministic_quota",
            validate_branch_isolation=iso_flag,
        )
        if iso_flag:
            with pytest.raises(ValueError, match="mutated existing key 'pair'"):
                m_iso(st_tup, rng=torch.Generator(device=dev).manual_seed(2))
        else:
            m_iso(st_tup, rng=torch.Generator(device=dev).manual_seed(2))
        assert d_t.tolist() == [1.0, 2.0, 3.0, 4.0]
        assert m_t.tolist() == [5.0, 6.0]

    # 5. Claude R2 / Codex M3: MissingnessView followed by SamplingAggregationView downsampling
    down_pipe = SynthPipeline(
        process=ProcessGraph(name="MissDown", outputs={"latent"}, graph=[_SimpleConstFamily(1.0)]),
        views={
            "v": ViewChain(
                DenseLatentView(),
                MissingnessView(dropout_prob=0.5, gap_prob=0.5, gap_length=2, hold_prob=0.2),
                SamplingAggregationView(mode="mean", window=2),
            )
        },
    )
    full_d = down_pipe(batch_size=8, device=dev, batch_seed=31)["v"]
    pre_shape = (8, 1, 4)
    full_masks_d = MissingnessView.sample_masks(full_d.view_meta("MissingnessView"), shape=pre_shape, device=dev)
    sl_d = full_d.slice_batch(slice(2, 6))
    sl_masks_d = MissingnessView.sample_masks(sl_d.view_meta("MissingnessView"), shape=(4, 1, 4), device=dev)
    for k in full_masks_d:
        torch.testing.assert_close(sl_masks_d[k], full_masks_d[k][2:6], rtol=0, atol=0)

    # 6. Codex M3: sequential mixtures with identical family names refresh from owning (last) mixture
    seq_obs = Observation(
        x=torch.zeros((4, 1, 8)),
        y={},
        meta={
            "process": {
                "packed_mixture_keys": ["m1", "m2"],
                "family_names": ["a", "b"],
                "family_counts": {"a": 2, "b": 2},
                "family_seeds": {"a": 11, "b": 22},
                "packed_mixtures": {
                    "m1": {
                        "family_names": ["a", "b"],
                        "family_counts": {"a": 2, "b": 2},
                        "family_seeds": {"a": 1, "b": 2},
                        "family_meta": {
                            "a": {"row_indices": torch.tensor([0, 1])},
                            "b": {"row_indices": torch.tensor([2, 3])},
                        },
                    },
                    "m2": {
                        "family_names": ["a", "b"],
                        "family_counts": {"a": 2, "b": 2},
                        "family_seeds": {"a": 11, "b": 22},
                        "family_meta": {
                            "a": {"row_indices": torch.tensor([2, 3])},
                            "b": {"row_indices": torch.tensor([0, 1])},
                        },
                    },
                },
            }
        },
    )
    seq_sl = seq_obs.slice_batch(slice(0, 2))
    assert seq_sl.meta["process"]["family_counts"] == {"a": 0, "b": 2}

    # 7. Codex M1: single-op ProcessGraph(graph=op) preserves _rng_owned_by_graph without fallback sync
    import aiono.processes.graph as graph_mod

    orig_derive = graph_mod._derive_host_seed_from_rng
    orig_randint = torch.randint

    def _no_randint(*args, **kwargs):
        def _boom(*_a, **_kw):
            raise AssertionError("Unexpected fallback randint in single-op ProcessGraph!")

        graph_mod.torch.randint = _boom  # type: ignore[assignment]
        try:
            return orig_derive(*args, **kwargs)
        finally:
            graph_mod.torch.randint = orig_randint  # type: ignore[assignment]

    prev_derive = graph_mod._derive_host_seed_from_rng
    graph_mod._derive_host_seed_from_rng = _no_randint
    try:
        single_op = PackedMixtureNode(
            families={"a": _SimpleConstFamily(1.0), "b": _SimpleConstFamily(2.0)},
            output_keys={"latent"},
            schedule_mode="deterministic_quota",
        )
        single_g = ProcessGraph(name="SingleOp", outputs={"latent"}, graph=single_op)
        single_out = single_g(batch_size=4, device=dev, rng=torch.Generator(device=dev).manual_seed(5))
        assert "_rng_owned_by_graph" not in single_out.meta
    finally:
        graph_mod._derive_host_seed_from_rng = prev_derive

    # 8. Codex M2: truncated pool storage released WITHOUT exhausting/closing iterator
    refs: list[weakref.ReferenceType[torch.Tensor]] = []

    class _RefOp(ProcessOp):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            t = torch.ones((state.batch_size, 1, 8), device=state.device)
            refs.append(weakref.ref(t))
            state.data["latent"] = t
            return state

    it_t = iter(
        SuperBatchPool(
            pipeline=SynthPipeline(
                process=ProcessGraph(name="TruncRef", outputs={"latent"}, graph=[_RefOp()]),
                views={"clean": DenseLatentView()},
            ),
            batch_size=2,
            pool_steps=4,
            device=dev,
            seed=9,
            max_batches=2,
        )
    )
    b0 = next(it_t)
    del b0
    b1 = next(it_t)
    del b1
    gc.collect()
    assert refs[-1]() is None

    # 9. Neon L1 / Codex M / Claude R5: driver _apply accepts recurse= (e.g. .to_empty)
    for drv_node in (
        CovariateDriversNode(seq_len=32, history_len=16, num_covariates=2, pack_families=True),
        LinkedDriversNode(seq_len=32, history_len=16, num_covariates=2, pack_families=True),
    ):
        _ = drv_node.to_empty(device="cpu")


