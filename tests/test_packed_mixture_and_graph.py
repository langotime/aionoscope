from __future__ import annotations

import pytest
import torch
from torch import nn

from aiono import (
    ChannelContract,
    EventSchema,
    PackedMixtureNode,
    Parallel,
    ProcessGraph,
    ProcessOp,
    ProcessState,
    Scope,
    Switch,
)
from aiono.core.events import EventBatch


class _SpyFamilyNode(ProcessOp):
    """Family op recording sub-batch sizes, emitting latent, contract, and label."""

    def __init__(self, *, offset: float, seq_len: int = 12, channels: int = 2) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(offset, dtype=torch.float32))
        self.seq_len = seq_len
        self.channels = channels
        self.call_sizes: list[int] = []

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        self.call_sizes.append(state.batch_size)
        noise = torch.randn(
            (state.batch_size, self.channels, self.seq_len),
            generator=rng,
            device=state.device,
            dtype=torch.float32,
        )  # [b_k, C, L]
        state.data["latent"] = noise + self.weight
        state.data["channel_contract"] = ChannelContract.default_univariate(
            state.batch_size, self.channels, self.seq_len, state.device
        ).replace(origin=torch.full((state.batch_size,), int(self.weight.item()), dtype=torch.int64))
        state.data["adj"] = torch.eye(self.channels, device=state.device).unsqueeze(0).expand(
            state.batch_size, -1, -1
        ).contiguous()
        state.y["family_offset"] = torch.full(
            (state.batch_size,), self.weight.item(), device=state.device, dtype=torch.float32
        )
        state.meta["branch_secret"] = float(self.weight.item())
        return state


class _BranchMetaAndLabelNode(ProcessOp):
    def __init__(
        self,
        *,
        tag: float,
        write_parent_y: bool = False,
        mutate_parent_y: bool = False,
        overwrite_parent_data: bool = False,
        emit_contract: bool = False,
    ) -> None:
        super().__init__()
        self.param = nn.Parameter(torch.tensor(tag, dtype=torch.float32))
        self.write_parent_y = write_parent_y
        self.mutate_parent_y = mutate_parent_y
        self.overwrite_parent_data = overwrite_parent_data
        self.emit_contract = emit_contract

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        if self.overwrite_parent_data:
            state.data["existing"] = torch.zeros((state.batch_size,), device=state.device)
        state.data["val"] = torch.full((state.batch_size,), self.param.item(), device=state.device)
        if self.emit_contract:
            state.data["channel_contract"] = ChannelContract.default_univariate(
                state.batch_size, 2, 8, state.device
            ).replace(
                origin=torch.full((state.batch_size,), int(self.param.item()), dtype=torch.int64)
            )
        if self.mutate_parent_y:
            state.y["parent"].zero_()
        elif self.write_parent_y:
            state.y["parent"] = torch.zeros((state.batch_size,), device=state.device)
        else:
            state.y["aux"] = torch.full((state.batch_size,), self.param.item(), device=state.device)
        state.meta["leaked_local"] = self.param.item()
        return state


class _MalformedBatchFamilyNode(ProcessOp):
    """Family returning singleton [1, ...] regardless of active sub-batch size."""

    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        if self.mode == "tensor":
            state.data["latent"] = torch.zeros((1, 2, 8), device=state.device)
        elif self.mode == "contract":
            state.data["channel_contract"] = ChannelContract.default_univariate(1, 2, 8, state.device)
        elif self.mode == "scalar_y":
            state.data["latent"] = torch.zeros((state.batch_size, 2, 8), device=state.device)
            state.y["bad"] = torch.tensor(1.0, device=state.device)
        elif self.mode == "2d_latent":
            state.data["latent"] = torch.zeros((state.batch_size, 2), device=state.device)
        return state


class _VariableEventsFamilyNode(ProcessOp):
    def __init__(self, *, num_events: int, schema: EventSchema) -> None:
        super().__init__()
        self.num_events = num_events
        self.schema = schema

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        bsz = state.batch_size
        state.data["events"] = EventBatch(
            times=torch.arange(self.num_events, device=state.device, dtype=torch.float32)
            .unsqueeze(0)
            .expand(bsz, -1)
            .contiguous(),
            type_ids=torch.zeros((bsz, self.num_events), device=state.device, dtype=torch.int64),
            params=torch.ones((bsz, self.num_events, 1), device=state.device, dtype=torch.float32),
            mask=torch.ones((bsz, self.num_events), device=state.device, dtype=torch.bool),
            schema=self.schema,
            meta={},
        )
        return state


class _EnabledConsumerFamilyNode(ProcessOp):
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        mask = state.meta["enabled"]["comp"]
        assert mask.shape == (state.batch_size,)
        state.data["latent"] = mask.to(torch.float32)[:, None, None].expand(-1, 1, 8).contiguous()
        return state


class _PreplannedFamilyIdNode(ProcessOp):
    def __init__(self, family_ids: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("family_ids", family_ids)

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        state.data["family_id"] = self.family_ids.to(device=state.device)
        return state


def test_switch_and_parallel_register_modules_isolate_and_merge_contracts() -> None:
    device = torch.device("cpu")
    case0 = _BranchMetaAndLabelNode(tag=1.0, emit_contract=True)
    case1 = _BranchMetaAndLabelNode(tag=2.0, emit_contract=True)
    switch = Switch(label_key="parent", cases={0: case0, 1: case1})
    assert len(list(switch.parameters())) == 2
    assert case0 in list(switch.modules())
    assert case1 in list(switch.modules())
    assert set(switch.cases.keys()) == {0, 1}

    parent_y = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    state = ProcessState(
        batch_size=4,
        device=device,
        data={"existing": torch.ones(4)},
        y={"parent": parent_y},
        meta={"trace_seeds": []},
    )
    out = switch(state, rng=torch.Generator(device=device).manual_seed(11))
    assert "leaked_local" not in out.meta
    assert out.data["val"].tolist() == [1.0, 2.0, 1.0, 2.0]
    assert out.data["channel_contract"].origin.tolist() == [1, 2, 1, 2]
    assert out.y["aux"].tolist() == [1.0, 2.0, 1.0, 2.0]
    assert out.y["parent"].tolist() == [0, 1, 0, 1]

    # Reserved ModuleDict attribute names work in Parallel
    parallel = Parallel(
        branches={"type": _BranchMetaAndLabelNode(tag=3.0), "items": _BranchMetaAndLabelNode(tag=4.0)}
    )
    p_out = parallel(state, rng=torch.Generator(device=device).manual_seed(12))
    assert p_out.data["type.val"].tolist() == [3.0] * 4
    assert p_out.data["items.val"].tolist() == [4.0] * 4
    assert p_out.y["type.aux"].tolist() == [3.0] * 4

    # Qualified key collision rejected in Parallel and Scope
    collide_state = ProcessState(
        batch_size=2,
        device=device,
        data={"a.val": torch.zeros(2)},
        y={"parent": torch.tensor([0, 0], dtype=torch.int64)},
        meta={},
    )
    with pytest.raises(ValueError, match="collides with existing data key"):
        Parallel(branches={"a": _BranchMetaAndLabelNode(tag=1.0)})(
            collide_state, rng=torch.Generator(device=device).manual_seed(1)
        )
    with pytest.raises(ValueError, match="collides with existing data key"):
        Scope(prefix="a", op=_BranchMetaAndLabelNode(tag=1.0))(
            collide_state, rng=torch.Generator(device=device).manual_seed(1)
        )

    # Scope rejects overwriting existing parent data
    with pytest.raises(ValueError, match="overwrote existing key"):
        Scope(prefix="sc", op=_BranchMetaAndLabelNode(tag=1.0, overwrite_parent_data=True))(
            state, rng=torch.Generator(device=device).manual_seed(1)
        )

    # Reassignment and in-place mutation of parent y both fail without corrupting parent
    for bad_node in (
        _BranchMetaAndLabelNode(tag=1.0, write_parent_y=True),
        _BranchMetaAndLabelNode(tag=1.0, mutate_parent_y=True),
    ):
        before = state.y["parent"].clone()
        with pytest.raises(ValueError, match="existing label"):
            Switch(label_key="parent", cases={0: bad_node, 1: _BranchMetaAndLabelNode(tag=2.0)})(
                state, rng=torch.Generator(device=device).manual_seed(14)
            )
        assert torch.equal(state.y["parent"], before)


def test_packed_mixture_active_rows_only_standalone_parity_and_non_temporal_3d() -> None:
    device = torch.device("cpu:0")  # verify un-indexed/indexed canonical device handling
    fam_a = _SpyFamilyNode(offset=2.0, seq_len=12, channels=2)
    fam_b = _SpyFamilyNode(offset=5.0, seq_len=12, channels=2)
    fam_c = _SpyFamilyNode(offset=9.0, seq_len=12, channels=2)

    preplanned = torch.tensor([0, 2, 0, 2, 2, 0], dtype=torch.int64)
    # adj is [b_k, C=2, C=2] with history_len=4: non-temporal 3-D output must NOT raise
    mixture = PackedMixtureNode(
        families={"a": fam_a, "b": fam_b, "c": fam_c},
        output_keys={"latent", "channel_contract", "adj"},
        history_len=4,
    )
    assert len(list(mixture.parameters())) == 3
    assert fam_a in list(mixture.modules())

    process = ProcessGraph(
        name="PackedTest",
        outputs={"latent", "channel_contract"},
        graph=[_PreplannedFamilyIdNode(preplanned), mixture],
    )
    latent_state = process(batch_size=6, device=device, rng=torch.Generator().manual_seed(77))

    assert fam_a.call_sizes == [3]
    assert fam_b.call_sizes == []
    assert fam_c.call_sizes == [3]
    assert latent_state.meta["family_counts"] == {"a": 3, "b": 0, "c": 3}
    assert "b" not in latent_state.meta["family_seeds"]
    assert "branch_secret" not in latent_state.meta

    for family_idx, name, node in ((0, "a", fam_a), (2, "c", fam_c)):
        rows = torch.nonzero(preplanned == family_idx, as_tuple=False).flatten()
        standalone_seed = latent_state.meta["family_seeds"][name]
        standalone_out = node(
            ProcessState(batch_size=int(rows.numel()), device=torch.device("cpu"), data={}, y={}, meta={}),
            rng=torch.Generator(device=torch.device("cpu")).manual_seed(standalone_seed),
        )
        assert latent_state.latent is not None
        assert latent_state.contract is not None
        torch.testing.assert_close(latent_state.latent[rows], standalone_out.data["latent"], rtol=0, atol=0)
        torch.testing.assert_close(
            latent_state.contract.origin[rows],
            standalone_out.data["channel_contract"].origin,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            latent_state.y["family_offset"][rows],
            standalone_out.y["family_offset"],
            rtol=0,
            atol=0,
        )


def test_packed_mixture_rejects_broadcast_bad_y_2d_latent_and_key_reuse() -> None:
    device = torch.device("cpu")
    base_state = ProcessState(
        batch_size=3,
        device=device,
        data={"family_id": torch.tensor([0, 0, 0], dtype=torch.int64)},
        y={"parent": torch.tensor([1, 2, 3], dtype=torch.int64)},
        meta={},
    )

    for mode, key_set, match in (
        ("tensor", {"latent"}, "batch size mismatch"),
        ("contract", {"channel_contract"}, "batch size mismatch"),
        ("scalar_y", {"latent"}, "scalar tensor"),
        ("2d_latent", {"latent"}, "must be 3-D"),
    ):
        node = PackedMixtureNode(
            families={"bad": _MalformedBatchFamilyNode(mode)},
            output_keys=key_set,
            history_len=4 if mode == "2d_latent" else 0,
        )
        with pytest.raises(ValueError, match=match):
            node(base_state, rng=torch.Generator(device=device).manual_seed(1))

    # Reassignment of parent y caught inside PackedMixtureNode
    with pytest.raises(ValueError, match="overwrote existing label"):
        PackedMixtureNode(
            families={"bad": _BranchMetaAndLabelNode(tag=1.0, write_parent_y=True)},
            output_keys={"val"},
        )(base_state, rng=torch.Generator(device=device).manual_seed(1))

    # In-place mutation of parent y caught inside PackedMixtureNode
    with pytest.raises(ValueError, match="mutated existing label"):
        PackedMixtureNode(
            families={"bad": _BranchMetaAndLabelNode(tag=1.0, mutate_parent_y=True)},
            output_keys={"val"},
        )(base_state, rng=torch.Generator(device=device).manual_seed(1))

    # Sequential PackedMixtureNodes reusing default family_key fail fast
    mix1 = PackedMixtureNode(
        families={"a": _SpyFamilyNode(offset=1.0)},
        output_keys={"latent"},
    )
    mix2 = PackedMixtureNode(
        families={"b": _SpyFamilyNode(offset=2.0)},
        output_keys={"latent"},
    )
    out1 = mix1(ProcessState(batch_size=3, device=device, data={}, y={}, meta={}), rng=torch.Generator().manual_seed(2))
    with pytest.raises(ValueError, match="already written"):
        mix2(out1, rng=torch.Generator().manual_seed(3))

    # meta["enabled"] is sliced per active family
    enabled_state = ProcessState(
        batch_size=4,
        device=device,
        data={"family_id": torch.tensor([0, 1, 0, 1], dtype=torch.int64)},
        y={},
        meta={"enabled": {"comp": torch.tensor([True, False, False, True])}},
    )
    enabled_out = PackedMixtureNode(
        families={"a": _EnabledConsumerFamilyNode(), "b": _EnabledConsumerFamilyNode()},
        output_keys={"latent"},
    )(enabled_state, rng=torch.Generator().manual_seed(5))
    assert enabled_out.data["latent"][:, 0, 0].tolist() == [1.0, 0.0, 0.0, 1.0]

    # Variable EventBatch scatter pads cleanly
    schema = EventSchema(type_names=["spike"], param_names=["amp"], time_unit="samples")
    event_out = PackedMixtureNode(
        families={
            "few": _VariableEventsFamilyNode(num_events=2, schema=schema),
            "many": _VariableEventsFamilyNode(num_events=5, schema=schema),
        },
        output_keys={"events"},
    )(
        ProcessState(
            batch_size=3,
            device=device,
            data={"family_id": torch.tensor([0, 1, 0], dtype=torch.int64)},
            y={},
            meta={},
        ),
        rng=torch.Generator(device=device).manual_seed(2),
    )
    assert event_out.data["events"].times.shape == (3, 5)
    assert event_out.data["events"].mask[0].tolist() == [True, True, False, False, False]
    assert event_out.data["events"].mask[1].tolist() == [True, True, True, True, True]


class _InPlaceDataMutator(ProcessOp):
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        state.data["existing"].zero_()
        state.data["new_out"] = torch.ones(state.batch_size, device=state.device)
        return state


class _LabelNamesNode(ProcessOp):
    def __init__(self, *, names: list[str], enabled_val: bool = True) -> None:
        super().__init__()
        self.names = names
        self.enabled_val = enabled_val

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        state.data["latent"] = torch.ones((state.batch_size, 1, 8), device=state.device)
        state.y["cls"] = torch.zeros((state.batch_size,), dtype=torch.int64, device=state.device)
        state.meta.setdefault("label_names", {})["cls"] = list(self.names)
        state.meta.setdefault("enabled", {})["flag"] = torch.full(
            (state.batch_size,), self.enabled_val, dtype=torch.bool, device=state.device
        )
        return state


def test_round2_isolation_label_names_enabled_and_nested_mixture_guards() -> None:
    device = torch.device("cpu")
    orig_existing = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    state = ProcessState(
        batch_size=4,
        device=device,
        data={"existing": orig_existing.clone()},
        y={"parent": torch.tensor([0, 1, 0, 1], dtype=torch.int64)},
        meta={},
    )

    # In-place mutation of parent state.data caught in Switch, Parallel, and Scope without corrupting parent
    for op in (
        Switch(label_key="parent", cases={0: _InPlaceDataMutator(), 1: _InPlaceDataMutator()}),
        Parallel(branches={"a": _InPlaceDataMutator(), "b": _BranchMetaAndLabelNode(tag=1.0)}),
        Scope(prefix="sc", op=_InPlaceDataMutator()),
    ):
        with pytest.raises(ValueError, match="mutated existing key"):
            op(state, rng=torch.Generator(device=device).manual_seed(1))
        assert torch.equal(state.data["existing"], orig_existing)

    # Switch merges consistent label_names & enabled masks, and rejects conflicting label_names
    sw_ok = Switch(
        label_key="parent",
        cases={
            0: _LabelNamesNode(names=["a", "b"], enabled_val=True),
            1: _LabelNamesNode(names=["a", "b"], enabled_val=False),
        },
    )
    sw_out = sw_ok(state, rng=torch.Generator(device=device).manual_seed(2))
    assert sw_out.meta["label_names"]["cls"] == ["a", "b"]
    assert sw_out.meta["enabled"]["flag"].tolist() == [True, False, True, False]

    sw_conflict = Switch(
        label_key="parent",
        cases={
            0: _LabelNamesNode(names=["a", "b"]),
            1: _LabelNamesNode(names=["b", "a"]),
        },
    )
    with pytest.raises(ValueError, match="conflicting label_names"):
        sw_conflict(state, rng=torch.Generator(device=device).manual_seed(2))

    # Switch rejects singleton ChannelContract broadcast
    sw_singleton = Switch(
        label_key="parent",
        cases={0: _MalformedBatchFamilyNode("contract")},
    )
    with pytest.raises(ValueError, match="batch size mismatch"):
        sw_singleton(
            ProcessState(
                batch_size=2,
                device=device,
                data={},
                y={"parent": torch.tensor([0, 0], dtype=torch.int64)},
                meta={},
            ),
            rng=torch.Generator(device=device).manual_seed(3),
        )

    # PackedMixtureNode merges consistent label_names and rejects conflicting vocabularies
    pm_ok = PackedMixtureNode(
        families={
            "f0": _LabelNamesNode(names=["x", "y"]),
            "f1": _LabelNamesNode(names=["x", "y"]),
        },
        output_keys={"latent"},
    )
    pm_out = pm_ok(
        ProcessState(
            batch_size=2,
            device=device,
            data={"family_id": torch.tensor([0, 1], dtype=torch.int64)},
            y={},
            meta={},
        ),
        rng=torch.Generator(device=device).manual_seed(4),
    )
    assert pm_out.meta["label_names"]["cls"] == ["x", "y"]

    pm_conflict = PackedMixtureNode(
        families={
            "f0": _LabelNamesNode(names=["x", "y"]),
            "f1": _LabelNamesNode(names=["y", "x"]),
        },
        output_keys={"latent"},
    )
    with pytest.raises(ValueError, match="conflicting label_names"):
        pm_conflict(
            ProcessState(
                batch_size=2,
                device=device,
                data={"family_id": torch.tensor([0, 1], dtype=torch.int64)},
                y={},
                meta={},
            ),
            rng=torch.Generator(device=device).manual_seed(4),
        )

    # Nested PackedMixtureNode with same family_key fails fast instead of inheriting outer plan
    inner_same = PackedMixtureNode(
        families={"i0": _SpyFamilyNode(offset=1.0), "i1": _SpyFamilyNode(offset=2.0)},
        weights=[1.0, 0.0],
        output_keys={"latent"},
    )
    outer_nested = PackedMixtureNode(
        families={"o0": inner_same, "o1": inner_same},
        output_keys={"latent"},
    )
    with pytest.raises(ValueError, match="already written"):
        outer_nested(
            ProcessState(
                batch_size=2,
                device=device,
                data={"family_id": torch.tensor([1, 1], dtype=torch.int64)},
                y={},
                meta={},
            ),
            rng=torch.Generator(device=device).manual_seed(5),
        )

    # Switch wrapping PackedMixtureNode propagates packed_mixture_keys to catch sequential reuse
    sw_pm = Switch(
        label_key="parent",
        cases={
            0: PackedMixtureNode(families={"a": _SpyFamilyNode(offset=1.0)}, output_keys={"latent"}),
            1: PackedMixtureNode(families={"b": _SpyFamilyNode(offset=2.0)}, output_keys={"latent"}),
        },
    )
    sw_pm_out = sw_pm(state, rng=torch.Generator(device=device).manual_seed(6))
    assert "family_id" in sw_pm_out.meta.get("packed_mixture_keys", [])
    with pytest.raises(ValueError, match="already written"):
        PackedMixtureNode(families={"c": _SpyFamilyNode(offset=3.0)}, output_keys={"latent"})(
            sw_pm_out, rng=torch.Generator(device=device).manual_seed(7)
        )
