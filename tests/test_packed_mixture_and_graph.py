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
        state.y["family_offset"] = torch.full(
            (state.batch_size,), self.weight.item(), device=state.device, dtype=torch.float32
        )  # [b_k]
        state.meta["branch_secret"] = float(self.weight.item())
        return state


class _BranchMetaAndLabelNode(ProcessOp):
    def __init__(self, *, tag: float, write_parent_y: bool = False) -> None:
        super().__init__()
        self.param = nn.Parameter(torch.tensor(tag, dtype=torch.float32))
        self.write_parent_y = write_parent_y

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        state.data["val"] = torch.full((state.batch_size,), self.param.item(), device=state.device)
        if self.write_parent_y:
            state.y["parent"] = torch.zeros((state.batch_size,), device=state.device)
        else:
            state.y["aux"] = torch.full((state.batch_size,), self.param.item(), device=state.device)
        state.meta["leaked_local"] = self.param.item()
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


class _PreplannedFamilyIdNode(ProcessOp):
    def __init__(self, family_ids: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("family_ids", family_ids)

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        state.data["family_id"] = self.family_ids.to(device=state.device)
        return state


def test_switch_and_parallel_register_modules_and_isolate_meta_and_y() -> None:
    device = torch.device("cpu")
    case0 = _BranchMetaAndLabelNode(tag=1.0)
    case1 = _BranchMetaAndLabelNode(tag=2.0)
    switch = Switch(label_key="parent", cases={0: case0, 1: case1})
    assert len(list(switch.parameters())) == 2
    assert case0 in list(switch.modules())
    assert case1 in list(switch.modules())
    assert set(switch.cases.keys()) == {0, 1}

    state = ProcessState(
        batch_size=4,
        device=device,
        data={},
        y={"parent": torch.tensor([0, 1, 0, 1], dtype=torch.int64)},
        meta={"trace_seeds": []},
    )
    out = switch(state, rng=torch.Generator(device=device).manual_seed(11))
    assert "leaked_local" not in out.meta
    assert out.data["val"].tolist() == [1.0, 2.0, 1.0, 2.0]
    assert out.y["aux"].tolist() == [1.0, 2.0, 1.0, 2.0]
    assert out.y["parent"].tolist() == [0, 1, 0, 1]

    # Parallel registers modules, namespaces new data & y, isolates meta
    p_a = _BranchMetaAndLabelNode(tag=3.0)
    p_b = _BranchMetaAndLabelNode(tag=4.0)
    parallel = Parallel(branches={"alpha": p_a, "beta": p_b})
    assert len(list(parallel.parameters())) == 2
    assert p_a in list(parallel.modules())
    assert p_b in list(parallel.modules())
    assert set(parallel.branches.keys()) == {"alpha", "beta"}

    p_out = parallel(state, rng=torch.Generator(device=device).manual_seed(12))
    assert "leaked_local" not in p_out.meta
    assert p_out.data["alpha.val"].tolist() == [3.0] * 4
    assert p_out.data["beta.val"].tolist() == [4.0] * 4
    assert p_out.y["alpha.aux"].tolist() == [3.0] * 4
    assert p_out.y["beta.aux"].tolist() == [4.0] * 4

    # Scope prefixes new y and isolates meta
    scope = Scope(prefix="sc", op=_BranchMetaAndLabelNode(tag=5.0))
    s_out = scope(state, rng=torch.Generator(device=device).manual_seed(13))
    assert "leaked_local" not in s_out.meta
    assert s_out.data["sc.val"].tolist() == [5.0] * 4
    assert s_out.y["sc.aux"].tolist() == [5.0] * 4

    # Overwriting parent y fails fast
    bad_switch = Switch(
        label_key="parent",
        cases={0: _BranchMetaAndLabelNode(tag=1.0, write_parent_y=True)},
    )
    with pytest.raises(ValueError, match="overwrote existing label"):
        bad_switch(
            ProcessState(
                batch_size=2,
                device=device,
                data={},
                y={"parent": torch.tensor([0, 0], dtype=torch.int64)},
                meta={},
            ),
            rng=torch.Generator(device=device).manual_seed(14),
        )


def test_packed_mixture_executes_active_rows_only_and_matches_standalone() -> None:
    device = torch.device("cpu")
    fam_a = _SpyFamilyNode(offset=2.0, seq_len=12, channels=2)
    fam_b = _SpyFamilyNode(offset=5.0, seq_len=12, channels=2)
    fam_c = _SpyFamilyNode(offset=9.0, seq_len=12, channels=2)

    preplanned = torch.tensor([0, 2, 0, 2, 2, 0], dtype=torch.int64)  # fam_b has 0 active rows
    mixture = PackedMixtureNode(
        families={"a": fam_a, "b": fam_b, "c": fam_c},
        output_keys={"latent", "channel_contract"},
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

    # Zero full-batch B blowup: only active counts executed, inactive fam_b skipped completely
    assert fam_a.call_sizes == [3]
    assert fam_b.call_sizes == []
    assert fam_c.call_sizes == [3]
    assert latent_state.meta["family_counts"] == {"a": 3, "b": 0, "c": 3}
    assert "b" not in latent_state.meta["family_seeds"]
    assert "branch_secret" not in latent_state.meta

    # Exact bit-for-bit numerical equivalence vs standalone family runs
    for family_idx, name, node in ((0, "a", fam_a), (2, "c", fam_c)):
        rows = torch.nonzero(preplanned == family_idx, as_tuple=False).flatten()
        standalone_seed = latent_state.meta["family_seeds"][name]
        standalone_state = ProcessState(
            batch_size=int(rows.numel()),
            device=device,
            data={},
            y={},
            meta={},
        )
        standalone_out = node(
            standalone_state,
            rng=torch.Generator(device=device).manual_seed(standalone_seed),
        )
        assert latent_state.latent is not None
        assert latent_state.contract is not None
        torch.testing.assert_close(
            latent_state.latent[rows],
            standalone_out.data["latent"],
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            latent_state.contract.origin[rows],
            standalone_out.data["channel_contract"].origin,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            latent_state.y["family_offset"][rows],
            standalone_out.y["family_offset"],
            rtol=0.0,
            atol=0.0,
        )


def test_packed_mixture_history_len_validation_and_variable_event_scatter() -> None:
    device = torch.device("cpu")
    too_short = PackedMixtureNode(
        families={"short": _SpyFamilyNode(offset=1.0, seq_len=8, channels=2)},
        output_keys={"latent", "channel_contract"},
        history_len=8,
    )
    state = ProcessState(batch_size=2, device=device, data={}, y={}, meta={})
    with pytest.raises(ValueError, match="must exceed history_len=8"):
        too_short(state, rng=torch.Generator(device=device).manual_seed(1))

    schema = EventSchema(type_names=["spike"], param_names=["amp"], time_unit="samples")
    event_mix = PackedMixtureNode(
        families={
            "few": _VariableEventsFamilyNode(num_events=2, schema=schema),
            "many": _VariableEventsFamilyNode(num_events=5, schema=schema),
        },
        output_keys={"events"},
    )
    out = event_mix(
        ProcessState(
            batch_size=3,
            device=device,
            data={"family_id": torch.tensor([0, 1, 0], dtype=torch.int64)},
            y={},
            meta={},
        ),
        rng=torch.Generator(device=device).manual_seed(2),
    )
    events = out.data["events"]
    assert events.times.shape == (3, 5)
    assert events.mask[0].tolist() == [True, True, False, False, False]
    assert events.mask[1].tolist() == [True, True, True, True, True]
    assert events.mask[2].tolist() == [True, True, False, False, False]
