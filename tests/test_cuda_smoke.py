from __future__ import annotations

import pytest
import torch

from aiono import (
    ChannelContract,
    DenseLatentView,
    ECGLeadsView,
    MissingnessView,
    ModelInput,
    NormalizeView,
    Observation,
    PackedMixtureNode,
    ProcessGraph,
    ProcessOp,
    ProcessState,
    SynthPipeline,
    ViewChain,
)
from aiono.core.rng import rng_is_initial_state
from tests.test_causality_harness import assert_causal_operator


class _CudaWaveFamily(ProcessOp):
    def __init__(self, *, seq_len: int, channels: int, scale: float) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.channels = channels
        self.scale = scale

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        x = (
            torch.randn(
                (state.batch_size, self.channels, self.seq_len),
                generator=rng,
                device=state.device,
                dtype=torch.float32,
            )
            * self.scale
        )  # [b_k, C, L]
        contract = ChannelContract.default_univariate(
            state.batch_size, self.channels, self.seq_len, state.device
        ).replace(
            origin=torch.full(
                (state.batch_size,), self.seq_len // 2, dtype=torch.int64, device=state.device
            )
        )
        state.data["latent"] = x
        state.data["channel_contract"] = contract
        state.y["scale_tag"] = torch.full(
            (state.batch_size,), self.scale, dtype=torch.float32, device=state.device
        )
        return state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_phase0_contracts_packed_mixture_rng_and_causality() -> None:
    unindexed = torch.device("cuda")
    indexed = torch.device("cuda:0")

    # 1. rng_is_initial_state works on CUDA generators
    gen = torch.Generator(device=indexed).manual_seed(42)
    assert rng_is_initial_state(gen)
    _ = torch.randn((4,), generator=gen, device=indexed)
    assert not rng_is_initial_state(gen)

    # 2. PackedMixtureNode + SynthPipeline on un-indexed torch.device("cuda")
    mixture = PackedMixtureNode(
        families={
            "a": _CudaWaveFamily(seq_len=32, channels=3, scale=1.0),
            "b": _CudaWaveFamily(seq_len=32, channels=3, scale=2.0),
        },
        weights=[0.5, 0.5],
        output_keys={"latent", "channel_contract"},
        history_len=8,
    )
    process = ProcessGraph(
        name="CudaPhase0",
        outputs={"latent", "channel_contract"},
        graph=[mixture],
    )
    pipeline = SynthPipeline(
        process=process,
        views={
            "norm": ViewChain(
                DenseLatentView(),
                MissingnessView(dropout_prob=0.1, gap_prob=0.2, gap_length=3, hold_prob=0.1),
                NormalizeView(),
            ),
            "ecg": ECGLeadsView(
                A0=torch.eye(3, device=indexed),
                jitter_std=0.0,
                max_delay=2,
                causal_only=True,
            ),
        },
    ).to(unindexed)

    # Explicit batch_seed replay on un-indexed cuda device
    batch_a = pipeline(batch_size=8, device=unindexed, batch_seed=98765)
    batch_b = pipeline(batch_size=8, device=indexed, batch_seed=98765)
    obs_a = batch_a["norm"]
    obs_b = batch_b["norm"]
    assert obs_a.x.device == indexed
    assert obs_a.contract is not None
    torch.testing.assert_close(obs_a.x, obs_b.x, rtol=0.0, atol=0.0)
    assert obs_a.meta["process"]["pipeline_seed_mode"] == "counter"

    # ModelInput masks unavailable post-origin targets on CUDA
    mi = ModelInput.from_observation(obs_a)
    assert mi.x.device == indexed
    assert torch.all(mi.x[:, :, 16:] == 0.0)

    # Advancing CUDA generator produces distinct replayable pipeline_seeds
    cuda_gen = torch.Generator(device=indexed).manual_seed(77)
    call1 = pipeline(batch_size=4, device=indexed, rng=cuda_gen)["norm"]
    call2 = pipeline(batch_size=4, device=indexed, rng=cuda_gen)["norm"]
    assert call1.meta["pipeline_seed"] != call2.meta["pipeline_seed"]
    assert call1.meta["process"]["pipeline_seed_mode"] == "v1_rng_split"
    assert call2.meta["process"]["pipeline_seed_mode"] == "counter"
    replay2 = pipeline(batch_size=4, device=indexed, batch_seed=call2.meta["pipeline_seed"])["norm"]
    torch.testing.assert_close(replay2.x, call2.x, rtol=0.0, atol=0.0)

    # Causality check directly on CUDA
    sig = torch.randn((4, 3, 32), device=indexed, generator=torch.Generator(device=indexed).manual_seed(5))
    contract = ChannelContract.default_univariate(4, 3, 32, indexed).replace(
        origin=torch.full((4,), 16, dtype=torch.int64, device=indexed)
    )
    assert_causal_operator(
        lambda t, rng: NormalizeView()(
            Observation(x=t, y={}, meta={"process": {"process": "D"}}, contract=contract)
        ).x,
        sig,
        origins=16,
        seed=5,
    )
