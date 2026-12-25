from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from aiono import (
    DenseLatentView,
    FunctionalCouplingNode,
    HistoryCropNode,
    HybridShardPrefetchDataset,
    ModelInput,
    ProcessGraph,
    ShardPoolProcessNode,
    SynthPipeline,
    build_hybrid_multivariate_pipeline,
    make_hybrid_dataloader,
)
from aiono.offline import (
    DEFAULT_TEST_ODE_FAMILIES,
    DEFAULT_TRAIN_ODE_FAMILIES,
    DEFAULT_VAL_ODE_FAMILIES,
    build_chaotic_ode_bank,
    build_exact_gp_bank,
    load_and_verify_manifest,
    write_shard_bank,
)


def main() -> None:
    """Demonstrate Tier-2 offline shard banks, allowlist guards, hybrid prefetch, and oracle hygiene."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = 128
    history_len = 32
    total_len = history_len + seq_len
    channels = 4
    batch_size = 16

    with tempfile.TemporaryDirectory(prefix="aiono_ex15_") as tmp_root:
        root = Path(tmp_root)
        ode_dir = root / "ode_train"
        ode_val_dir = root / "ode_val"
        gp_dir = root / "gp_train"
        stage_dir = root / "nvme_stage"

        # 1. Built-in pure-PyTorch chaotic ODE bank (strictly disjoint train/val/test equations).
        assert not (set(DEFAULT_TRAIN_ODE_FAMILIES) & set(DEFAULT_VAL_ODE_FAMILIES))
        assert not (set(DEFAULT_TRAIN_ODE_FAMILIES) & set(DEFAULT_TEST_ODE_FAMILIES))
        ode_manifest = build_chaotic_ode_bank(
            ode_dir,
            split="train",
            num_trajectories=64,
            channels=channels,
            total_len=total_len,
            min_history_len=history_len,
            burn_in=40,
            master_seed=101,
            device=device,
        )
        build_chaotic_ode_bank(
            ode_val_dir,
            split="val",
            num_trajectories=16,
            channels=channels,
            total_len=total_len,
            min_history_len=history_len,
            burn_in=40,
            master_seed=102,
            device=device,
        )

        # Pretraining allowlist refuses val/test/benchmark/saw_text banks.
        try:
            load_and_verify_manifest(ode_val_dir, allowed_splits=("train",))
        except ValueError as exc:
            print(f"allowlist_blocked_val={exc}")

        # 2. Exact compositional GP bank logging exact clipped_spectral_mass.
        gp_manifest = build_exact_gp_bank(
            gp_dir,
            split="train",
            num_trajectories=16,
            channels=channels,
            total_len=total_len,
            min_history_len=history_len,
            master_seed=202,
            device="cpu",
        )
        print(f"gp_is_exact_bank={gp_manifest.extra_dict()['is_exact_bank']}")

        # 3. 3-Stage Hybrid Pipeline (num_workers=0 here for script/notebook portability;
        #    use num_workers=2 with spawn + pin_memory=True during GPU training).
        ds = HybridShardPrefetchDataset(
            banks={"offline": ode_dir},
            node_total_lens={"offline": total_len},
            staging_dir=stage_dir,
            batch_size=batch_size,
            node_batch_sizes={"offline": batch_size // 2},
            master_seed=2026,
            max_batches=2,
        )
        loader = make_hybrid_dataloader(ds, num_workers=0, pin_memory=(device.type == "cuda"))

        pipe = build_hybrid_multivariate_pipeline(
            seq_len=seq_len,
            history_len=history_len,
            channels=channels,
            offline_node_path="offline",
            offline_expected_manifest_sha256=ode_manifest.manifest_sha256,
            online_weight=0.5,
            offline_weight=0.5,
            balanced_offline_count=batch_size // 2,
            with_coupling=True,
            with_covariates=True,
            p_future_cut=0.5,
        ).to(device)

        for cpu_batch in loader:
            gpu_batch = cpu_batch.to(device, non_blocking=(device.type == "cuda"))
            obs = pipe(
                batch_size=batch_size,
                device=device,
                batch_seed=7000 + cpu_batch.global_batch_id,
                preloaded_shards=gpu_batch,
            )["cutoff"]
            model_input = ModelInput.from_observation(obs)
            assert torch.isfinite(model_input.x).all()
            stats = cpu_batch.reuse_stats["offline"]
            print(
                f"batch={cpu_batch.global_batch_id} shape={tuple(obs.x.shape)} "
                f"within_dups={stats['within_batch_duplicates']} "
                f"unique_seen={stats['unique_trajectories_seen']}"
            )

        # 4. Oracle hygiene: nonlinear coupling invalidates oracle_valid automatically.
        oracle_dir = root / "oracle_bank"
        oracle_gen = torch.Generator(device="cpu").manual_seed(5)
        write_shard_bank(
            oracle_dir,
            data=torch.randn((16, 2, total_len), generator=oracle_gen, dtype=torch.float32),
            generator_name="demo_varx",
            master_seed=5,
            split="train",
            min_history_len=history_len,
            has_oracle=True,
        )
        o_ds = HybridShardPrefetchDataset(
            banks={"oracle_pool": oracle_dir},
            node_total_lens={"oracle_pool": total_len},
            batch_size=8,
            master_seed=6,
            max_batches=1,
        )
        o_batch = next(iter(o_ds)).to(device, non_blocking=False)
        o_pipe = SynthPipeline(
            process=ProcessGraph(
                name="OracleCheck",
                outputs={"latent", "channel_contract"},
                graph=[
                    ShardPoolProcessNode(
                        node_path="oracle_pool",
                        channels=2,
                        seq_len=seq_len,
                        history_len=history_len,
                        normalize_prefix_h=False,
                    ),
                    FunctionalCouplingNode(),
                    HistoryCropNode(history_len=history_len),
                ],
            ),
            views={"clean": DenseLatentView()},
        ).to(device)
        o_obs = o_pipe(batch_size=8, device=device, preloaded_shards=o_batch)["clean"]
        assert o_obs.meta["process"]["oracle_valid"] is False
        print(f"oracle_valid_after_nonlinear={o_obs.meta['process']['oracle_valid']}")


if __name__ == "__main__":
    main()
