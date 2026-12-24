from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from aiono import (
    ChannelContract,
    DenseLatentView,
    MissingnessView,
    ModelInput,
    NormalizeView,
    PackedMixtureNode,
    ProcessGraph,
    ProcessOp,
    ProcessState,
    SynthPipeline,
    ViewChain,
)
from aiono.datasets import SynthBatchIterableDataset


class _MultivariateFamilyNode(ProcessOp):
    """Emit [B, 3, L] with two continuous channels and one declared binary covariate."""

    def __init__(self, *, seq_len: int, freq_cycles: float, amplitude: float) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.freq_cycles = freq_cycles
        self.amplitude = amplitude
        grid = torch.linspace(0.0, 1.0, steps=seq_len, dtype=torch.float32)  # [L]
        self.register_buffer("time_grid", grid)

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        batch_size = state.batch_size
        device = state.device
        phase = torch.rand((batch_size, 1), generator=rng, device=device) * (2.0 * torch.pi)  # [B, 1]
        t = self.time_grid[None, :]  # [1, L]

        target = self.amplitude * torch.sin(2.0 * torch.pi * self.freq_cycles * t + phase)  # [B, L]
        past_cov = 0.5 * torch.cos(2.0 * torch.pi * self.freq_cycles * t + phase)  # [B, L]
        binary_event = (t >= 0.5).to(dtype=torch.float32).expand(batch_size, -1)  # [B, L]
        latent = torch.stack([target, past_cov, binary_event], dim=1)  # [B, C=3, L]

        origin = torch.full((batch_size,), self.seq_len // 2, dtype=torch.int64, device=device)  # [B]
        future_cutoff = torch.stack(
            [
                origin,
                origin,
                torch.full((batch_size,), self.seq_len, dtype=torch.int64, device=device),
            ],
            dim=1,
        )  # [B, C=3]
        contract = ChannelContract(
            channel_mask=torch.ones((batch_size, 3), dtype=torch.bool, device=device),
            target_mask=torch.tensor([[True, False, False]], device=device).expand(batch_size, -1).contiguous(),
            known_future_mask=torch.tensor([[False, False, True]], device=device).expand(batch_size, -1).contiguous(),
            is_binary=torch.tensor([[False, False, True]], device=device).expand(batch_size, -1).contiguous(),
            obs_mask=torch.ones((batch_size, 3, self.seq_len), dtype=torch.bool, device=device),
            origin=origin,
            future_cutoff=future_cutoff,
        )
        state.data["latent"] = latent
        state.data["channel_contract"] = contract
        return state


def build_pipeline(*, total_len: int = 160, history_len: int = 32) -> SynthPipeline:
    """Build a multivariate PackedMixtureNode + ChannelContract pipeline."""
    mixture = PackedMixtureNode(
        families={
            "slow_wave": _MultivariateFamilyNode(seq_len=total_len, freq_cycles=2.0, amplitude=1.0),
            "fast_wave": _MultivariateFamilyNode(seq_len=total_len, freq_cycles=5.0, amplitude=1.5),
        },
        weights=[0.6, 0.4],
        output_keys={"latent", "channel_contract"},
        history_len=history_len,
    )
    process = ProcessGraph(
        name="MultivariateContractDemo",
        outputs={"latent", "channel_contract"},
        base_meta={"history_len": history_len, "seq_len": total_len},
        graph=[mixture],
    )
    views = {
        "clean": DenseLatentView(),
        "masked_norm": ViewChain(
            DenseLatentView(),
            MissingnessView(dropout_prob=0.1, gap_prob=0.2, gap_length=8, hold_prob=0.05),
            NormalizeView(),
        ),
    }
    return SynthPipeline(process=process, views=views)


def main() -> None:
    """Run the multivariate contract demo with multi-worker deterministic replay."""
    device = torch.device("cpu")
    pipeline = build_pipeline()
    dataset = SynthBatchIterableDataset(
        pipeline=pipeline,
        batch_size=8,
        device=device,
        seed=2026,
        max_batches=4,
        epoch=0,
    )
    loader = DataLoader(dataset, batch_size=None, num_workers=2)

    for batch in loader:
        obs = batch["masked_norm"]
        model_input = ModelInput.from_observation(obs)
        assert model_input.contract is not None
        # Verify unavailable target positions past origin are zero-filled in ModelInput.x
        assert torch.all(model_input.x[:, 0, model_input.contract.origin[0] :] == 0.0)
        # Verify exact single-batch replay via recorded batch_seed
        replayed = pipeline(8, device, batch_seed=int(obs.meta["pipeline_seed"]))["masked_norm"]
        torch.testing.assert_close(replayed.x, obs.x, rtol=0.0, atol=0.0)
        prov = obs.meta["process"]["provenance"]
        counts = obs.meta["process"]["family_counts"]
        obs_rate = float(model_input.contract.obs_mask.float().mean().item())
        print(
            f"global_batch_id={prov['global_batch_id']} "
            f"seed={obs.meta['pipeline_seed']} "
            f"shape={tuple(model_input.x.shape)} "
            f"obs_rate={obs_rate:.3f} "
            f"family_counts={counts}"
        )


if __name__ == "__main__":
    main()
