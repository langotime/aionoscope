from __future__ import annotations

from pathlib import Path

import pytest
import torch

from aiono import (
    ChannelContract,
    CovariateEffectsNode,
    CovariateForecastNode,
    DenseLatentView,
    FunctionalCouplingNode,
    FutureCutoffView,
    HistoryCropNode,
    HybridBatchPlanner,
    HybridShardPrefetchDataset,
    LinkedDriversNode,
    ModelInput,
    PackedMixtureNode,
    ProcessGraph,
    ShardPoolProcessNode,
    SynthPipeline,
    ViewChain,
    build_hybrid_multivariate_pipeline,
    make_hybrid_dataloader,
)
from aiono.offline import write_shard_bank


def _make_bank(
    root: Path,
    *,
    num_traj: int = 128,
    channels: int = 4,
    total_len: int = 96,
    split: str = "train",
    has_oracle: bool = False,
    saw_text: bool = False,
    benchmark_tag: str | None = None,
    seed: int = 7,
) -> tuple[torch.Tensor, str]:
    gen = torch.Generator().manual_seed(seed)
    data = torch.randn((num_traj, channels, total_len), generator=gen, dtype=torch.float32)
    manifest = write_shard_bank(
        root,
        data=data,
        generator_name="hybrid_test",
        master_seed=seed,
        split=split,
        min_history_len=16,
        equation_families=("f0",),
        equation_family_ids=torch.zeros((num_traj,), dtype=torch.int64),
        has_oracle=has_oracle,
        saw_text=saw_text,
        benchmark_tag=benchmark_tag,
        shard_size=32,
    )
    return data, manifest.manifest_sha256


def test_planner_zero_duplicates_ddp_disjoint_and_reuse_accounting(tmp_path: Path) -> None:
    bank_dir = tmp_path / "bank"
    _, sha = _make_bank(bank_dir, num_traj=128, channels=3, total_len=80)
    from aiono.offline import load_and_verify_manifest

    manifest = load_and_verify_manifest(bank_dir)

    # Impossible global batch size fails fast.
    with pytest.raises(ValueError, match="without-replacement"):
        HybridBatchPlanner(
            manifest=manifest,
            node_path="off",
            batch_size=40,
            total_len=64,
            master_seed=99,
            world_size=4,
            rank=0,
        )

    # Across world_size=4, every global step draws 4*16=64 strictly unique rows!
    world_size = 4
    batch_size = 16
    planner_r0 = HybridBatchPlanner(
        manifest=manifest,
        node_path="off",
        batch_size=batch_size,
        total_len=64,
        master_seed=2026,
        world_size=world_size,
        rank=0,
    )
    cycle_seen: set[int] = set()
    for step in range(2):  # 2 * 64 = 128 == full cycle without replacement!
        plans = planner_r0.plan_global_step(epoch=0, local_batch_idx=step)
        assert len(plans) == world_size
        for plan in plans:
            assert plan.within_batch_duplicates == 0
            assert plan.cross_rank_collisions == 0
            assert plan.reuse_count == 0
            cycle_seen.update(plan.row_ids.tolist())
    assert len(cycle_seen) == 128

    # Next step wraps to cycle 1 and accounts for reuse.
    wrapped = planner_r0.plan_batch(epoch=0, global_batch_id=2 * world_size)
    assert wrapped.reuse_count == 64
    assert wrapped.unique_trajectories_seen == 128

    # Deterministic replay across fresh planner instance.
    planner_replay = HybridBatchPlanner(
        manifest=manifest,
        node_path="off",
        batch_size=batch_size,
        total_len=64,
        master_seed=2026,
        world_size=world_size,
        rank=0,
    )
    p1 = planner_r0.plan_batch(epoch=3, global_batch_id=5)
    p2 = planner_replay.plan_batch(epoch=3, global_batch_id=5)
    assert p1.plan_digest == p2.plan_digest
    torch.testing.assert_close(p1.row_ids, p2.row_ids, rtol=0, atol=0)
    torch.testing.assert_close(p1.crop_offsets, p2.crop_offsets, rtol=0, atol=0)
    assert p1.manifest_sha256 == sha


def test_prefetch_dataset_worker_invariance_spawn(tmp_path: Path) -> None:
    bank_dir = tmp_path / "bank"
    stage_dir = tmp_path / "stage"
    raw_data, _ = _make_bank(bank_dir, num_traj=96, channels=4, total_len=80, seed=13)

    batches_by_workers: dict[int, dict[int, torch.Tensor]] = {}
    digests_by_workers: dict[int, dict[int, str]] = {}

    for num_workers in (0, 2, 4):
        ds = HybridShardPrefetchDataset(
            banks={"offline": bank_dir},
            node_total_lens={"offline": 64},
            staging_dir=stage_dir,
            batch_size=16,
            master_seed=55,
            max_batches=6,
            epoch=0,
            rank=0,
            world_size=1,
        )
        loader = make_hybrid_dataloader(ds, num_workers=num_workers, pin_memory=False)
        got: dict[int, torch.Tensor] = {}
        digs: dict[int, str] = {}
        for batch in loader:
            shard = batch["offline"]
            got[batch.global_batch_id] = shard.data.clone()
            digs[batch.global_batch_id] = shard.plan_digest
            # Verify joint multi-channel row integrity against source tensor.
            for idx in range(shard.batch_size):
                rid = int(shard.row_ids[idx].item())
                off = int(shard.crop_offsets[idx].item())
                torch.testing.assert_close(
                    shard.data[idx],
                    raw_data[rid, :, off : off + 64],
                    rtol=0.0,
                    atol=0.0,
                )
        batches_by_workers[num_workers] = got
        digests_by_workers[num_workers] = digs

    assert set(batches_by_workers[0].keys()) == {0, 1, 2, 3, 4, 5}
    for num_workers in (2, 4):
        assert digests_by_workers[num_workers] == digests_by_workers[0]
        for gid in batches_by_workers[0]:
            torch.testing.assert_close(
                batches_by_workers[num_workers][gid],
                batches_by_workers[0][gid],
                rtol=0.0,
                atol=0.0,
            )


def test_shard_pool_validation_prefix_h_scaling_and_packed_mixture(tmp_path: Path) -> None:
    bank_dir = tmp_path / "bank"
    _, sha = _make_bank(bank_dir, num_traj=64, channels=4, total_len=80, seed=19)
    ds = HybridShardPrefetchDataset(
        banks={"offline": bank_dir},
        node_total_lens={"offline": 80},
        batch_size=16,
        master_seed=10,
        max_batches=1,
    )
    batch = next(iter(ds))
    shard = batch["offline"]

    pipe = build_hybrid_multivariate_pipeline(
        seq_len=64,
        history_len=16,
        channels=4,
        offline_node_path="offline",
        offline_expected_manifest_sha256=sha,
        offline_normalize_prefix_h=True,
        online_weight=0.5,
        offline_weight=0.5,
        with_coupling=True,
        p_future_cut=0.5,
    )
    out = pipe(batch_size=16, device=torch.device("cpu"), batch_seed=123, preloaded_shards=batch)
    obs = out["clean"]
    assert obs.x.shape == (16, 4, 64)
    assert torch.isfinite(obs.x).all()
    mi = ModelInput.from_observation(out["cutoff"])
    assert torch.isfinite(mi.x).all()

    # Check shard provenance propagated through PackedMixtureNode.
    prov = obs.meta["process"]["shard_provenance"]["offline"]
    assert prov["manifest_sha256"] == sha

    # Tampered plan_digest fails fast.
    bad_shard = type(shard)(**{**shard.__dict__, "plan_digest": "0" * 64})
    with pytest.raises(ValueError, match="plan_digest mismatch"):
        pipe(
            batch_size=16,
            device=torch.device("cpu"),
            batch_seed=123,
            preloaded_shards={"offline": bad_shard},
        )

    # Pinned manifest_sha256 mismatch fails fast.
    wrong_pin_pipe = SynthPipeline(
        process=ProcessGraph(
            name="WrongPin",
            outputs={"latent", "channel_contract"},
            graph=[
                ShardPoolProcessNode(
                    node_path="offline",
                    channels=4,
                    seq_len=64,
                    history_len=16,
                    expected_manifest_sha256="f" * 64,
                )
            ],
        ),
        views={"clean": DenseLatentView()},
    )
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        wrong_pin_pipe(batch_size=16, device=torch.device("cpu"), preloaded_shards=batch)

    # Pre-sliced 50/50 hybrid batch (only 8 offline rows loaded for B=16).
    half_ds = HybridShardPrefetchDataset(
        banks={"offline": bank_dir},
        node_total_lens={"offline": 80},
        batch_size=8,
        master_seed=11,
        max_batches=1,
    )
    half_batch = next(iter(half_ds))
    from aiono.processes.graph import ProcessOp, ProcessState

    class _InjectBalanced(ProcessOp):
        def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
            # 8 online (id=0), 8 offline (id=1).
            ids = torch.cat([torch.zeros(8, dtype=torch.int64), torch.ones(8, dtype=torch.int64)])
            state.data["hybrid_source_id"] = ids
            return state

    balanced_pipe = SynthPipeline(
        process=ProcessGraph(
            name="HalfOffline",
            outputs={"latent", "channel_contract"},
            graph=[
                _InjectBalanced(),
                PackedMixtureNode(
                    families={
                        "online": ShardPoolProcessNode(
                            node_path="offline",
                            channels=4,
                            seq_len=64,
                            history_len=16,
                            fallback_bank_dir=bank_dir,
                        ),
                        "offline": ShardPoolProcessNode(
                            node_path="offline",
                            channels=4,
                            seq_len=64,
                            history_len=16,
                        ),
                    },
                    weights=[0.5, 0.5],
                    output_keys={"latent", "channel_contract"},
                    family_key="hybrid_source_id",
                    history_len=16,
                ),
                HistoryCropNode(history_len=16),
            ],
        ),
        views={"clean": DenseLatentView()},
    )
    half_obs = balanced_pipe(
        batch_size=16, device=torch.device("cpu"), batch_seed=77, preloaded_shards=half_batch
    )["clean"]
    assert half_obs.x.shape == (16, 4, 64)
    assert torch.isfinite(half_obs.x).all()


def test_oracle_valid_propagation_and_invalidation(tmp_path: Path) -> None:
    bank_dir = tmp_path / "oracle_bank"
    _make_bank(bank_dir, num_traj=32, channels=2, total_len=96, has_oracle=True, seed=31)
    ds = HybridShardPrefetchDataset(
        banks={"oracle_pool": bank_dir},
        node_total_lens={"oracle_pool": 96},
        batch_size=8,
        master_seed=1,
        max_batches=1,
    )
    batch = next(iter(ds))

    # 1. Raw ShardPoolProcessNode preserves oracle_valid=True.
    raw_pipe = SynthPipeline(
        process=ProcessGraph(
            name="OracleRaw",
            outputs={"latent", "channel_contract"},
            graph=[
                ShardPoolProcessNode(
                    node_path="oracle_pool",
                    channels=2,
                    seq_len=64,
                    history_len=32,
                    normalize_prefix_h=False,
                ),
                HistoryCropNode(history_len=32),
            ],
        ),
        views={"clean": DenseLatentView()},
    )
    raw_obs = raw_pipe(batch_size=8, device=torch.device("cpu"), preloaded_shards=batch)["clean"]
    assert raw_obs.meta["process"]["has_oracle"] is True
    assert raw_obs.meta["process"]["oracle_valid"] is True

    # 2. FunctionalCouplingNode (nonlinear) flips oracle_valid=False.
    nl_pipe = SynthPipeline(
        process=ProcessGraph(
            name="OracleNL",
            outputs={"latent", "channel_contract"},
            graph=[
                ShardPoolProcessNode(
                    node_path="oracle_pool",
                    channels=2,
                    seq_len=64,
                    history_len=32,
                    normalize_prefix_h=False,
                ),
                FunctionalCouplingNode(),
                HistoryCropNode(history_len=32),
            ],
        ),
        views={"clean": DenseLatentView()},
    )
    nl_obs = nl_pipe(batch_size=8, device=torch.device("cpu"), preloaded_shards=batch)["clean"]
    assert nl_obs.meta["process"]["oracle_valid"] is False
    assert "FunctionalCouplingNode" in nl_obs.meta["process"]["oracle_invalidated_by"]

    # 3. FutureCutoffView flips oracle_valid=False without mutating Observation.x.
    cut_pipe = SynthPipeline(
        process=ProcessGraph(
            name="OracleCut",
            outputs={"latent", "channel_contract"},
            graph=[
                ShardPoolProcessNode(
                    node_path="oracle_pool",
                    channels=2,
                    seq_len=64,
                    history_len=32,
                    normalize_prefix_h=False,
                ),
                LinkedDriversNode(seq_len=64, history_len=32, num_covariates=2),
                CovariateEffectsNode(history_len=32),
                HistoryCropNode(history_len=32),
                CovariateForecastNode(),
            ],
        ),
        views={"cutoff": ViewChain(DenseLatentView(), FutureCutoffView(p_future_cut=0.5))},
    )
    cut_obs = cut_pipe(batch_size=8, device=torch.device("cpu"), preloaded_shards=batch)["cutoff"]
    assert cut_obs.meta["process"]["oracle_valid"] is False
    invalidators = set(cut_obs.meta["process"]["oracle_invalidated_by"])
    assert {"CovariateEffectsNode", "CovariateForecastNode", "FutureCutoffView"}.issubset(
        invalidators
    )
