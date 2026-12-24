from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from aiono import (
    DenseLatentView,
    GaussianNoiseView,
    ProcessGraph,
    ProcessOp,
    ProcessState,
    SynthPipeline,
    ViewChain,
)
from aiono.core.rng import rng_derive_seed, rng_split_from_seed
from aiono.datasets import SynthBatchIterableDataset


class _RandomWaveNode(ProcessOp):
    """Deterministic RNG-sensitive process node emitting [B, 2, 16]."""

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        state.data["latent"] = torch.randn(
            (state.batch_size, 2, 16),
            generator=rng,
            device=state.device,
            dtype=torch.float32,
        )  # [B, 2, 16]
        state.y["label"] = torch.randint(
            0,
            5,
            (state.batch_size,),
            generator=rng,
            device=state.device,
            dtype=torch.int64,
        )  # [B]
        return state


def _make_pipeline() -> SynthPipeline:
    process = ProcessGraph(
        name="DeterminismTest",
        outputs={"latent"},
        graph=[_RandomWaveNode()],
    )
    return SynthPipeline(
        process=process,
        views={
            "noisy": ViewChain(
                DenseLatentView(),
                GaussianNoiseView(noise_std=0.25),
            )
        },
    )


def _collect_by_global_id(loader: DataLoader) -> dict[int, dict[str, object]]:
    collected: dict[int, dict[str, object]] = {}
    for batch in loader:
        obs = batch["noisy"]
        prov = obs.meta["process"]["provenance"]
        gid = int(prov["global_batch_id"])
        assert gid not in collected, f"Duplicate global_batch_id={gid}"
        collected[gid] = {
            "x": obs.x,
            "y": obs.y["label"],
            "pipeline_seed": obs.meta["pipeline_seed"],
            "provenance": prov,
        }
    return collected


def test_rng_derive_seed_is_positive_and_delimiter_safe() -> None:
    s1 = rng_derive_seed(12, 3)
    s2 = rng_derive_seed(1, 23)
    assert s1 > 0 and s2 > 0
    assert s1 != s2
    assert s1 == rng_derive_seed(12, 3)

    children_a = rng_split_from_seed(42, 3, torch.device("cpu"))
    children_b = rng_split_from_seed(42, 3, torch.device("cpu"))
    assert [g.initial_seed() for g in children_a] == [g.initial_seed() for g in children_b]
    assert len({g.initial_seed() for g in children_a}) == 3


def test_dataloader_worker_count_invariance_and_max_batches() -> None:
    pipeline = _make_pipeline()
    device = torch.device("cpu")
    max_batches = 8

    results: dict[int, dict[int, dict[str, object]]] = {}
    for num_workers in (0, 2, 4):
        dataset = SynthBatchIterableDataset(
            pipeline=pipeline,
            batch_size=3,
            device=device,
            seed=2026,
            max_batches=max_batches,
            epoch=1,
        )
        loader_kwargs = {"multiprocessing_context": "spawn"} if num_workers > 0 else {}
        loader = DataLoader(dataset, batch_size=None, num_workers=num_workers, **loader_kwargs)
        batches = _collect_by_global_id(loader)
        assert len(batches) == max_batches
        assert sorted(batches.keys()) == list(range(max_batches))
        results[num_workers] = batches

    ref = results[0]
    seen_seeds = {entry["pipeline_seed"] for entry in ref.values()}
    assert len(seen_seeds) == max_batches

    for num_workers in (2, 4):
        for gid in range(max_batches):
            torch.testing.assert_close(results[num_workers][gid]["x"], ref[gid]["x"], rtol=0, atol=0)
            torch.testing.assert_close(results[num_workers][gid]["y"], ref[gid]["y"], rtol=0, atol=0)
            assert results[num_workers][gid]["pipeline_seed"] == ref[gid]["pipeline_seed"]

    # Check provenance payload and exact single-batch replay via batch_seed
    sample_entry = ref[3]
    prov = sample_entry["provenance"]
    assert set(prov.keys()) == {
        "master_seed",
        "epoch",
        "global_batch_id",
        "device_type",
        "torch_version",
        "batch_shape",
    }
    assert prov["master_seed"] == 2026
    assert prov["epoch"] == 1
    assert prov["global_batch_id"] == 3
    assert prov["device_type"] == "cpu"
    assert prov["torch_version"] == torch.__version__
    assert prov["batch_shape"] == {"noisy": (3, 2, 16)}

    replayed = pipeline(3, device, batch_seed=int(sample_entry["pipeline_seed"]))["noisy"]
    torch.testing.assert_close(replayed.x, sample_entry["x"], rtol=0, atol=0)


def test_ddp_rank_disjointness_and_checkpoint_resume() -> None:
    pipeline = _make_pipeline()
    device = torch.device("cpu")

    rank0 = _collect_by_global_id(
        DataLoader(
            SynthBatchIterableDataset(
                pipeline=pipeline,
                batch_size=2,
                device=device,
                seed=77,
                max_batches=5,
                rank=0,
                world_size=2,
            ),
            batch_size=None,
            num_workers=2,
            multiprocessing_context="spawn",
        )
    )
    rank1 = _collect_by_global_id(
        DataLoader(
            SynthBatchIterableDataset(
                pipeline=pipeline,
                batch_size=2,
                device=device,
                seed=77,
                max_batches=5,
                rank=1,
                world_size=2,
            ),
            batch_size=None,
            num_workers=2,
            multiprocessing_context="spawn",
        )
    )
    assert set(rank0.keys()).isdisjoint(set(rank1.keys()))
    assert sorted(rank0.keys()) == [0, 2, 4, 6, 8]
    assert sorted(rank1.keys()) == [1, 3, 5, 7, 9]

    resumed = _collect_by_global_id(
        DataLoader(
            SynthBatchIterableDataset(
                pipeline=pipeline,
                batch_size=2,
                device=device,
                seed=77,
                max_batches=5,
                rank=0,
                world_size=2,
                start_batch_idx=3,
            ),
            batch_size=None,
            num_workers=2,
            multiprocessing_context="spawn",
        )
    )
    assert sorted(resumed.keys()) == [6, 8]
    for gid in (6, 8):
        torch.testing.assert_close(resumed[gid]["x"], rank0[gid]["x"], rtol=0, atol=0)
        assert resumed[gid]["pipeline_seed"] == rank0[gid]["pipeline_seed"]


def test_advancing_generator_records_distinct_replayable_pipeline_seeds() -> None:
    pipeline = _make_pipeline()
    device = torch.device("cpu")
    gen = torch.Generator(device=device).manual_seed(42)

    batch1 = pipeline(2, device, rng=gen)["noisy"]
    batch2 = pipeline(2, device, rng=gen)["noisy"]
    batch3 = pipeline(2, device, rng=gen)["noisy"]

    seeds = [
        batch1.meta["pipeline_seed"],
        batch2.meta["pipeline_seed"],
        batch3.meta["pipeline_seed"],
    ]
    assert len(set(seeds)) == 3
    assert batch1.meta["process"]["pipeline_seed_mode"] == "v1_rng_split"
    assert batch2.meta["process"]["pipeline_seed_mode"] == "counter"
    assert batch3.meta["process"]["pipeline_seed_mode"] == "counter"

    replayed1 = pipeline(
        2, device, rng=torch.Generator(device=device).manual_seed(seeds[0])
    )["noisy"]
    torch.testing.assert_close(replayed1.x, batch1.x, rtol=0, atol=0)
    replayed2 = pipeline(2, device, batch_seed=seeds[1])["noisy"]
    torch.testing.assert_close(replayed2.x, batch2.x, rtol=0, atol=0)
    replayed3 = pipeline(2, device, batch_seed=seeds[2])["noisy"]
    torch.testing.assert_close(replayed3.x, batch3.x, rtol=0, atol=0)


def test_dataset_coerces_string_device() -> None:
    pipeline = _make_pipeline()
    dataset = SynthBatchIterableDataset(
        pipeline=pipeline,
        batch_size=2,
        device="cpu",  # type: ignore[arg-type]
        seed=1,
        max_batches=1,
    )
    batch = next(iter(dataset))
    assert batch["noisy"].meta["process"]["provenance"]["device_type"] == "cpu"
