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


def test_observation_slice_batch_v21_events_scalars_and_provenance() -> None:
    from aiono import (
        BalancedHybridRouter,
        CorrelatedDropoutView,
        DiscretizationView,
        EventSchema,
        EventStreamView,
        ModelInput,
        Observation,
        SynthPipeline,
        build_v21_covariate_pipeline,
        shuffle_covariates_matched,
    )
    from aiono.core.events import EventBatch

    device = torch.device("cpu")
    # 1. build_v21_covariate_pipeline with VariatePermutationView + cutoff + ModelInput + shuffle
    pipe = build_v21_covariate_pipeline(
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
    shuf_full = build_v21_covariate_pipeline(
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
    ev_mi = ModelInput.from_observation(ev_sliced)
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
        build_v21_fast_pipeline,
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

    fast_pipe = build_v21_fast_pipeline(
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


