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
