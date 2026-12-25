"""Phase 7A (Wave P2-A) unit tests: sealed companions, structured GP, ODE, and SynForecast."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from aiono.offline import (
    ShardBankReader,
    build_exact_gp_bank,
    load_and_verify_manifest,
    stage_shard_bank_to_local,
    write_shard_bank,
)
from aiono.offline.gp_bank import (
    _eval_cov_matrix,
    _jacobi_anger_weights,
    _sample_gp_trajectory,
    _wood_chan_sample,
)


def test_generic_sealed_companions_and_eq_id_bounds(tmp_path: Path) -> None:
    data = torch.randn((10, 2, 16), dtype=torch.float32)
    extra_tensor = torch.arange(10, dtype=torch.int64) * 3 - 1
    extra_json = [{"row_id": i, "tag": f"k{i}"} for i in range(10)]
    bank_dir = tmp_path / "comp_bank"
    manifest = write_shard_bank(
        bank_dir,
        data=data,
        generator_name="comp_test",
        master_seed=7,
        split="train",
        equation_families=("a", "b"),
        equation_family_ids=torch.arange(10, dtype=torch.int64) % 2,
        extra_companion_tensors={"custom_ids": extra_tensor},
        extra_companion_json={"custom_meta": extra_json},
    )
    assert manifest.companion_entry("custom_ids") is not None
    assert manifest.companion_entry("custom_meta") is not None
    with ShardBankReader(bank_dir) as reader:
        torch.testing.assert_close(reader.read_companion_tensor("custom_ids"), extra_tensor)
        assert reader.read_companion_json("custom_meta") == extra_json
        assert reader.read_companion_json("missing_meta") is None

    # Out-of-bounds equation_family_ids must fail fast.
    with pytest.raises(ValueError, match="equation_family_ids must lie in"):
        write_shard_bank(
            tmp_path / "oob_eq",
            data=data,
            generator_name="comp_test",
            master_seed=7,
            split="train",
            equation_families=("a", "b"),
            equation_family_ids=torch.tensor([0, 1, 2] + [0] * 7, dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="equation_family_ids must lie in"):
        write_shard_bank(
            tmp_path / "neg_eq",
            data=data,
            generator_name="comp_test",
            master_seed=7,
            split="train",
            equation_families=("a", "b"),
            equation_family_ids=torch.tensor([-1] + [0] * 9, dtype=torch.int64),
        )

    # Reserved / unsafe companion names and shape mismatches are rejected.
    with pytest.raises(ValueError, match="reserved"):
        write_shard_bank(
            tmp_path / "bad_reserved",
            data=data,
            generator_name="comp_test",
            master_seed=7,
            split="train",
            extra_companion_tensors={"parent_trajectory_ids": extra_tensor},
        )
    with pytest.raises(ValueError, match="safe non-empty stem"):
        write_shard_bank(
            tmp_path / "bad_path",
            data=data,
            generator_name="comp_test",
            master_seed=7,
            split="train",
            extra_companion_json={"../escape": {"x": 1}},
        )
    with pytest.raises(ValueError, match="first dimension"):
        write_shard_bank(
            tmp_path / "bad_len",
            data=data,
            generator_name="comp_test",
            master_seed=7,
            split="train",
            extra_companion_tensors={"short_ids": torch.zeros((4,), dtype=torch.int64)},
        )

    # Tampering a sealed JSON companion fails verification and is repaired by staging.
    stage_parent = tmp_path / "stage_parent"
    staged = stage_shard_bank_to_local(bank_dir, stage_parent, digest_addressed=True)
    meta_path = staged / "meta" / "custom_meta.json"
    meta_path.write_text('[{"row_id":999}]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch|byte size mismatch"):
        load_and_verify_manifest(staged, verify_files=True)
    repaired = stage_shard_bank_to_local(bank_dir, stage_parent, digest_addressed=True)
    assert repaired == staged
    with ShardBankReader(repaired) as reader:
        assert reader.read_companion_json("custom_meta") == extra_json


def test_jacobi_anger_weights_match_bessel_i0e() -> None:
    for ls in (0.5, 0.8, 1.0, 2.0, 4.0):
        z = 1.0 / (ls * ls)
        weights = _jacobi_anger_weights(ls)
        assert weights is not None
        expected_c0 = float(torch.special.i0e(torch.tensor(z, dtype=torch.float64)).item())
        assert weights[0] == pytest.approx(expected_c0, abs=1e-14)
        assert all(w >= 0.0 for w in weights)
        assert sum(weights) == pytest.approx(1.0, abs=1e-13)


@pytest.mark.parametrize(
    ("terms", "combine_mode", "expected_mode"),
    [
        ([("linear", 1.0, 12.0, 1.0, 1.0)], "sum", "structured_rank"),
        (
            [("linear", 1.0, 12.0, 1.0, 0.5), ("rbf", 6.0, 12.0, 1.0, 0.5)],
            "sum",
            "structured_wood_chan",
        ),
        (
            [("linear", 1.0, 12.0, 1.0, 0.7), ("rbf", 6.0, 12.0, 1.0, 0.3)],
            "product",
            "structured_wood_chan",
        ),
        (
            [("linear", 1.0, 12.0, 1.0, 1.0), ("rbf", 6.0, 12.0, 1.0, 1.0)],
            "product",
            "structured_wood_chan",
        ),
        (
            [("linear", 1.0, 12.0, 1.0, 1.0), ("rq", 8.0, 12.0, 0.75, 1.0)],
            "product",
            "structured_wood_chan",
        ),
        ([("periodic", 0.9, 25.7, 1.0, 1.0)], "sum", "periodic_fourier"),
        (
            [("linear", 1.0, 12.0, 1.0, 1.0), ("periodic", 1.1, 25.7, 1.0, 1.0)],
            "product",
            "structured_rank",
        ),
        (
            [("matern25", 7.0, 12.0, 1.0, 1.0), ("periodic", 1.0, 25.7, 1.0, 1.0)],
            "product",
            "structured_wood_chan",
        ),
        (
            [("periodic", 1.2, 17.3, 1.0, 1.0), ("periodic", 1.5, 29.1, 1.0, 1.0)],
            "product",
            "periodic_fourier",
        ),
        (
            [("linear", 1.0, 12.0, 1.0, 1.0), ("linear", 1.0, 12.0, 1.0, 1.0)],
            "product",
            "structured_rank",
        ),
        (
            [
                ("linear", 1.0, 12.0, 1.0, 1.0),
                ("linear", 1.0, 12.0, 1.0, 1.0),
                ("matern25", 6.0, 12.0, 1.0, 1.0),
            ],
            "product",
            "structured_wood_chan",
        ),
    ],
)
def test_structured_gp_exact_covariance_zero_fallback(
    terms: list[tuple[str, float, float, float, float]],
    combine_mode: str,
    expected_mode: str,
) -> None:
    total_len = 32
    channels = 8192
    noise_var = 0.02
    t_idx = torch.arange(total_len, dtype=torch.float64)
    target_cov = _eval_cov_matrix(terms, combine_mode, t_idx, noise_var=noise_var)

    result = _sample_gp_trajectory(
        terms,
        combine_mode,
        total_len,
        channels,
        noise_var=noise_var,
        clip_tol=1e-10,
        cholesky_fallback=True,
        rng=torch.Generator().manual_seed(1234),
        device=torch.device("cpu"),
    )
    assert result.used_cholesky is False
    assert result.applied_clipped_mass == 0.0
    assert result.used_jitter == 0.0
    assert result.solver_mode == expected_mode
    emp_cov = (result.samples.T @ result.samples) / float(channels)
    max_err = float((emp_cov - target_cov).abs().max().item())
    assert max_err < 0.08, f"mode={expected_mode} max_err={max_err}"


def test_structured_gp_edge_cases_and_sealed_expressions(tmp_path: Path) -> None:
    # 1. total_len == 1 edge case across sum and product modes.
    for combine_mode in ("sum", "product"):
        res1 = _sample_gp_trajectory(
            [("linear", 1.0, 10.0, 1.0, 0.7), ("rbf", 5.0, 10.0, 1.0, 0.3)],
            combine_mode,
            1,
            4096,
            noise_var=0.05,
            clip_tol=1e-10,
            cholesky_fallback=True,
            rng=torch.Generator().manual_seed(55),
            device=torch.device("cpu"),
        )
        expected_var = float(
            _eval_cov_matrix(
                [("linear", 1.0, 10.0, 1.0, 0.7), ("rbf", 5.0, 10.0, 1.0, 0.3)],
                combine_mode,
                torch.zeros((1,), dtype=torch.float64),
                noise_var=0.05,
            )[0, 0].item()
        )
        assert res1.used_cholesky is False and res1.applied_clipped_mass == 0.0
        assert float(res1.samples.var().item()) == pytest.approx(expected_var, rel=0.08)

    # 2. Zero-nugget RQ with small pad budget falls back to dense Cholesky on full _eval_cov_matrix.
    rq_terms = [("linear", 1.0, 10.0, 1.0, 1.0), ("rq", 20.0, 10.0, 0.5, 1.0)]
    res_fb = _sample_gp_trajectory(
        rq_terms,
        "product",
        64,
        4,
        noise_var=0.0,
        clip_tol=1e-12,
        cholesky_fallback=True,
        max_pad_factor=2,
        max_fft_len=128,
        rng=torch.Generator().manual_seed(88),
        device=torch.device("cpu"),
    )
    assert res_fb.used_cholesky is True
    assert res_fb.solver_mode == "cholesky_fallback"
    assert res_fb.applied_clipped_mass == 0.0
    assert res_fb.pre_fallback_neg_mass > 1e-12

    # 3. _wood_chan_sample keeps exact backward-compatible 5-tuple contract.
    five = _wood_chan_sample(
        [("periodic", 1.0, 25.7, 1.0, 1.0)],
        "sum",
        48,
        3,
        noise_var=1e-3,
        clip_tol=1e-10,
        cholesky_fallback=True,
        rng=torch.Generator().manual_seed(9),
        device=torch.device("cpu"),
    )
    assert isinstance(five, tuple) and len(five) == 5
    samples, app_clip, pre_clip, used_chol, used_jit = five
    assert samples.shape == (3, 48)
    assert used_chol is False and app_clip == 0.0 and pre_clip == 0.0 and used_jit == 0.0

    # 4. Full build_exact_gp_bank seals kernel_expressions.json and reports zero fallback!
    gp_dir = tmp_path / "gp_v03"
    manifest = build_exact_gp_bank(
        gp_dir,
        split="train",
        num_trajectories=32,
        channels=2,
        total_len=64,
        min_history_len=16,
        master_seed=101,
    )
    assert manifest.generator_version == "0.3.0"
    extra = manifest.extra_dict()
    assert extra["is_exact_bank"] is True
    assert extra["num_cholesky_fallback"] == 0
    assert extra["max_clipped_spectral_mass"] == 0.0
    with ShardBankReader(gp_dir) as reader:
        exprs = reader.read_companion_json("kernel_expressions")
        assert isinstance(exprs, list) and len(exprs) == 32
        assert exprs[0]["row_id"] == 0 and "terms" in exprs[0] and "solver_mode" in exprs[0]

    # Tampering meta/kernel_expressions.json must be caught by manifest verification.
    (gp_dir / "meta" / "kernel_expressions.json").write_text(json.dumps([]), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch|byte size mismatch"):
        load_and_verify_manifest(gp_dir, verify_files=True)

    # max_fft_len below Toeplitz floor 2*T fails fast.
    with pytest.raises(ValueError, match="Toeplitz circulant floor"):
        build_exact_gp_bank(
            tmp_path / "gp_bad_fft",
            total_len=64,
            max_fft_len=64,
        )
