"""Phase 7A (Wave P2-A) unit tests: sealed companions, structured GP, ODE, and SynForecast."""

from __future__ import annotations

import importlib
import json
import types
from pathlib import Path

import pytest
import torch

from aiono.offline import (
    DEFAULT_TEST_ODE_FAMILIES,
    DEFAULT_TRAIN_ODE_FAMILIES,
    DEFAULT_VAL_ODE_FAMILIES,
    EXTENDED_ODE_FAMILIES,
    EXTENDED_TEST_ODE_FAMILIES,
    EXTENDED_TRAIN_ODE_FAMILIES,
    EXTENDED_VAL_ODE_FAMILIES,
    ODE_SYSTEM_SPECS,
    ORACLE_CAPABILITY_OPAQUE_SHIM,
    ORACLE_CAPABILITY_VERIFIED_VARX,
    SPLIT_EXTENDED_ODE_FAMILIES,
    DystsBuilder,
    FSMBankBuilder,
    ShardBankReader,
    SymbolicASTBuilder,
    SynForecastRustBuilder,
    build_chaotic_ode_bank,
    build_exact_gp_bank,
    evaluate_varx_oracle_forecast,
    load_and_verify_manifest,
    select_varx_oracle_entry,
    stage_shard_bank_to_local,
    write_shard_bank,
)
from aiono.offline.ode_bank import (
    _compile_monomial_template,
    _simulate_group_with_retries,
    _simulate_sparse_monomial_batch,
    _sparse_monomial_rhs,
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
    assert manifest.generator_version == "0.4.0"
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


def test_ode_extended_30_family_catalog_and_legacy_golden(tmp_path: Path) -> None:
    # Exact locked 21 / 5 / 4 = 30 partition and legacy split preservation.
    assert len(EXTENDED_TRAIN_ODE_FAMILIES) == 21
    assert len(EXTENDED_VAL_ODE_FAMILIES) == 5
    assert len(EXTENDED_TEST_ODE_FAMILIES) == 4
    assert len(EXTENDED_ODE_FAMILIES) == 30
    assert len(set(EXTENDED_ODE_FAMILIES)) == 30
    assert set(DEFAULT_TRAIN_ODE_FAMILIES).issubset(EXTENDED_TRAIN_ODE_FAMILIES)
    assert set(DEFAULT_VAL_ODE_FAMILIES).issubset(EXTENDED_VAL_ODE_FAMILIES)
    assert set(DEFAULT_TEST_ODE_FAMILIES).issubset(EXTENDED_TEST_ODE_FAMILIES)
    assert "sprott_s" not in EXTENDED_ODE_FAMILIES

    # Cross-split disjointness on BOTH names and symbolic equivalence classes.
    for split_a, fams_a in SPLIT_EXTENDED_ODE_FAMILIES.items():
        classes_a = {ODE_SYSTEM_SPECS[f].equivalence_class for f in fams_a}
        for split_b, fams_b in SPLIT_EXTENDED_ODE_FAMILIES.items():
            if split_a >= split_b:
                continue
            classes_b = {ODE_SYSTEM_SPECS[f].equivalence_class for f in fams_b}
            assert not (set(fams_a) & set(fams_b))
            assert not (classes_a & classes_b)

    # Known equivalent pairs live in the same split.
    assert ODE_SYSTEM_SPECS["sprott_j"].equivalence_class == ODE_SYSTEM_SPECS["sprott_n"].equivalence_class
    assert ODE_SYSTEM_SPECS["shimizu"].equivalence_class == ODE_SYSTEM_SPECS["rucklidge"].equivalence_class
    assert ODE_SYSTEM_SPECS["van_der_pol"].equivalence_class == ODE_SYSTEM_SPECS["vanderpol_forced"].equivalence_class
    assert "sprott_j" in EXTENDED_TRAIN_ODE_FAMILIES and "sprott_n" in EXTENDED_TRAIN_ODE_FAMILIES
    assert "shimizu" in EXTENDED_TRAIN_ODE_FAMILIES and "rucklidge" in EXTENDED_TRAIN_ODE_FAMILIES
    assert "van_der_pol" in EXTENDED_TRAIN_ODE_FAMILIES and "vanderpol_forced" in EXTENDED_TRAIN_ODE_FAMILIES

    # Equivalence-class isolation blocks sprott_n in val and forbidden_families by class.
    with pytest.raises(ValueError, match="another split's default pool"):
        build_chaotic_ode_bank(
            tmp_path / "eq_leak",
            split="val",
            catalog="extended",
            families=("sprott_n",),
            num_trajectories=2,
            channels=3,
            total_len=32,
        )
    with pytest.raises(ValueError, match="forbidden_families"):
        build_chaotic_ode_bank(
            tmp_path / "eq_forbidden",
            split="train",
            catalog="extended",
            families=("sprott_j",),
            forbidden_families=("sprott_n",),
            num_trajectories=2,
            channels=3,
            total_len=32,
        )
    m_ov = build_chaotic_ode_bank(
        tmp_path / "eq_override",
        split="val",
        catalog="extended",
        families=("sprott_n",),
        allow_split_family_overlap=True,
        num_trajectories=2,
        channels=3,
        total_len=32,
        min_history_len=8,
        burn_in=20,
    )
    assert m_ov.extra_dict()["disjoint_equation_families"] is False

    # Legacy catalog="default" bit-exact golden hashes captured from main @ ddfe94d.
    expected_legacy = {
        "train": "8920d483d0c5e200788ae011577bf22747d1befd54ef94ed865539849e6e89ca",
        "val": "8bc24bc3053abd95fedd4a88e492fba5a5e4f10ede4505fad82200a32db9b7df",
        "test": "1cd8f840926260290aa186068795202c0135d9bede4c3c2ae53be9b53dad5727",
    }
    for split, expected_sha in expected_legacy.items():
        m_leg = build_chaotic_ode_bank(
            tmp_path / f"legacy_{split}",
            split=split,
            num_trajectories=12,
            channels=4,
            total_len=64,
            min_history_len=16,
            burn_in=40,
            master_seed=42,
        )
        assert m_leg.manifest_sha256 == expected_sha


def test_ode_all_30_families_and_rk4_exactness(tmp_path: Path) -> None:
    # Every one of the 30 families produces finite, non-constant, bounded trajectories.
    for split, fam_pool in SPLIT_EXTENDED_ODE_FAMILIES.items():
        m = build_chaotic_ode_bank(
            tmp_path / f"ext_{split}",
            split=split,
            catalog="extended",
            num_trajectories=len(fam_pool) * 2,
            channels=4,
            total_len=64,
            min_history_len=16,
            burn_in=60,
            master_seed=123,
        )
        assert m.generator_version == "0.3.0"
        assert m.equation_families == fam_pool
        with ShardBankReader(tmp_path / f"ext_{split}", allowed_splits=(split,)) as reader:
            data = reader.read_batch(
                shard_ids=[0] * m.num_trajectories,
                local_row_ids=list(range(m.num_trajectories)),
                crop_offsets=[0] * m.num_trajectories,
                crop_len=64,
            )
            assert torch.isfinite(data).all()
            assert float(data.abs().max().item()) <= 1e4
            assert float(data.std(dim=-1).min().item()) > 1e-7
            partners = reader.read_companion_tensor("skew_partner_family_ids")
            assert partners is not None and partners.shape == (m.num_trajectories,)
            assert torch.all(partners == -1)

    # Exact RHS + 1-step + short-window RK4 check vs standalone Lorenz / Rossler / Duffing.
    ones = torch.ones((1, 1), dtype=torch.float64)

    def _check_rhs_and_rk4(name: str, y0: list[float], standalone_rhs) -> None:
        spec = ODE_SYSTEM_SPECS[name]
        f_idx, c_val, _ = _compile_monomial_template(spec)
        state = torch.zeros((1, 6), dtype=torch.float64)
        for i, val in enumerate(y0):
            state[0, i] = val
        if spec.is_forced:
            state[0, 3] = 1.0  # cos(0)
            state[0, 4] = 0.0  # -sin(0)
        got_rhs = _sparse_monomial_rhs(
            state, f_idx.unsqueeze(0), c_val.unsqueeze(0), ones
        )[0, : spec.phys_dims]
        exp_rhs = torch.tensor(standalone_rhs(y0, 0.0), dtype=torch.float64)
        torch.testing.assert_close(got_rhs, exp_rhs, atol=1e-13, rtol=1e-13)

        # Short-window (10 step) RK4 comparison without jitter.
        cur_ref = torch.tensor(y0, dtype=torch.float64)
        cur_sp = state.clone()
        dt = spec.dt / float(spec.substeps)
        t_val = 0.0
        for _ in range(10):
            for _ in range(spec.substeps):
                k1 = torch.tensor(standalone_rhs(cur_ref.tolist(), t_val), dtype=torch.float64)
                k2 = torch.tensor(
                    standalone_rhs((cur_ref + 0.5 * dt * k1).tolist(), t_val + 0.5 * dt),
                    dtype=torch.float64,
                )
                k3 = torch.tensor(
                    standalone_rhs((cur_ref + 0.5 * dt * k2).tolist(), t_val + 0.5 * dt),
                    dtype=torch.float64,
                )
                k4 = torch.tensor(
                    standalone_rhs((cur_ref + dt * k3).tolist(), t_val + dt),
                    dtype=torch.float64,
                )
                cur_ref = cur_ref + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

                s1 = _sparse_monomial_rhs(cur_sp, f_idx.unsqueeze(0), c_val.unsqueeze(0), ones)
                s2 = _sparse_monomial_rhs(
                    cur_sp + 0.5 * dt * s1, f_idx.unsqueeze(0), c_val.unsqueeze(0), ones
                )
                s3 = _sparse_monomial_rhs(
                    cur_sp + 0.5 * dt * s2, f_idx.unsqueeze(0), c_val.unsqueeze(0), ones
                )
                s4 = _sparse_monomial_rhs(
                    cur_sp + dt * s3, f_idx.unsqueeze(0), c_val.unsqueeze(0), ones
                )
                cur_sp = cur_sp + (dt / 6.0) * (s1 + 2.0 * s2 + 2.0 * s3 + s4)
                if spec.is_forced:
                    uv = cur_sp[:, 3:5]
                    cur_sp[:, 3:5] = uv / uv.norm(dim=-1, keepdim=True)
                t_val += dt
        torch.testing.assert_close(cur_sp[0, : spec.phys_dims], cur_ref, atol=1e-6, rtol=1e-6)

    _check_rhs_and_rk4(
        "lorenz",
        [1.2, -2.3, 24.5],
        lambda y, _t: [10.0 * (y[1] - y[0]), y[0] * (28.0 - y[2]) - y[1], y[0] * y[1] - (8.0 / 3.0) * y[2]],
    )
    _check_rhs_and_rk4(
        "rossler",
        [0.5, -3.1, 0.8],
        lambda y, _t: [-y[1] - y[2], y[0] + 0.2 * y[1], 0.2 + y[2] * (y[0] - 5.7)],
    )
    import math

    _check_rhs_and_rk4(
        "duffing_forced",
        [0.9, -0.4],
        lambda y, t: [y[1], -0.3 * y[1] + y[0] - y[0] ** 3 + 0.5 * math.cos(1.2 * t)],
    )


def test_ode_skew_product_channels_and_deterministic_retry(tmp_path: Path) -> None:
    # 1. Empty eligible autonomous polynomial pool fails fast (default test has only DDE + hydro).
    with pytest.raises(ValueError, match="eligible autonomous polynomial"):
        build_chaotic_ode_bank(
            tmp_path / "skew_empty",
            split="test",
            catalog="default",
            skew_prob=0.5,
            num_trajectories=4,
            channels=4,
            total_len=32,
        )

    # 2. Forced systems excluded from skew eligibility; skew works across C=1, C=4, C=8.
    for ch in (1, 4, 8):
        out_dir = tmp_path / f"skew_c{ch}"
        m = build_chaotic_ode_bank(
            out_dir,
            split="train",
            catalog="extended",
            skew_prob=0.8,
            num_trajectories=21,
            channels=ch,
            total_len=48,
            min_history_len=12,
            burn_in=30,
            master_seed=99,
        )
        ex = m.extra_dict()
        assert ex["num_skew_product"] > 0
        for f_name in ex["eligible_skew_families"]:
            assert ODE_SYSTEM_SPECS[f_name].is_polynomial is True
            assert ODE_SYSTEM_SPECS[f_name].is_forced is False
        with ShardBankReader(out_dir) as reader:
            partners = reader.read_companion_tensor("skew_partner_family_ids")
            eq_ids = reader.read_companion_tensor("equation_family_ids")
            assert partners is not None and eq_ids is not None
            for row_i in range(m.num_trajectories):
                pid = int(partners[row_i].item())
                if pid >= 0:
                    assert 0 <= pid < len(m.equation_families)
                    primary = m.equation_families[int(eq_ids[row_i].item())]
                    assert ODE_SYSTEM_SPECS[primary].is_polynomial
                    assert not ODE_SYSTEM_SPECS[primary].is_forced

    # 3. Tampering skew_partner_family_ids.bin is caught by manifest verification.
    skew_dir = tmp_path / "skew_c4"
    p_file = skew_dir / "meta" / "skew_partner_family_ids.bin"
    raw = bytearray(p_file.read_bytes())
    raw[0] ^= 0xFF
    p_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_and_verify_manifest(skew_dir, verify_files=True)

    # 4. Forced-divergence deterministic retry produces identical outputs on replay.
    orig_sim = _simulate_sparse_monomial_batch
    call_counter = [0]

    def _flaky_sim(
        primary_spec, *, partner_spec, slot_seeds, total_len, burn_in, device, couple_scale=1.0
    ):
        out = orig_sim(
            primary_spec,
            partner_spec=partner_spec,
            slot_seeds=slot_seeds,
            total_len=total_len,
            burn_in=burn_in,
            device=device,
            couple_scale=couple_scale,
        )
        call_counter[0] += 1
        if call_counter[0] == 1 and out.shape[0] > 0:
            out = out.clone()
            out[0] = float("nan")
        return out

    import aiono.offline.ode_bank as ode_mod

    old = ode_mod._simulate_sparse_monomial_batch
    try:
        ode_mod._simulate_sparse_monomial_batch = _flaky_sim
        call_counter[0] = 0
        t1, p1, c1, _, d1 = _simulate_group_with_retries(
            "lorenz",
            need=4,
            channels=3,
            total_len=24,
            burn_in=10,
            skew_prob=0.0,
            eligible_skew_pool=("lorenz",),
            fam_to_id={"lorenz": 0},
            split_seed=777,
            device=torch.device("cpu"),
            max_abs_bound=1e4,
        )
        call_counter[0] = 0
        t2, p2, c2, _, d2 = _simulate_group_with_retries(
            "lorenz",
            need=4,
            channels=3,
            total_len=24,
            burn_in=10,
            skew_prob=0.0,
            eligible_skew_pool=("lorenz",),
            fam_to_id={"lorenz": 0},
            split_seed=777,
            device=torch.device("cpu"),
            max_abs_bound=1e4,
        )
        assert d1 == 1 and d2 == 1
        torch.testing.assert_close(t1, t2, rtol=0.0, atol=0.0)
        torch.testing.assert_close(p1, p2)
        torch.testing.assert_close(c1, c2)
    finally:
        ode_mod._simulate_sparse_monomial_batch = old


def _make_varx_fixture(
    *,
    total_len: int = 24,
    n_past: int = 1,
    n_future: int = 1,
    n_shared: int = 1,
    exog_persistence: float = 0.5,
    shuffled_perm: list[int] | None = None,
) -> tuple[torch.Tensor, dict]:
    """Build an exact zero-noise multi-lag (p=2) VARX trajectory and matching recipe."""
    n_targets = 2
    lag_matrices = [
        [[0.4, -0.1], [0.2, 0.3]],
        [[0.15, 0.05], [-0.1, 0.2]],
    ]
    intercept = [0.5, -0.25]
    shared_effects = [[0.6] for _ in range(n_targets)] if n_shared == 1 else []
    future_effects = [[[0.8, 0.1], [-0.2, 0.7]]] if n_future == 1 else []
    past_effects = [[[0.5, -0.1], [0.3, 0.4]]] if n_past == 1 else []

    gen = torch.Generator(device="cpu").manual_seed(2026)
    shared = torch.randn((total_len, n_shared), generator=gen, dtype=torch.float64)
    future = torch.randn((total_len, n_targets, n_future), generator=gen, dtype=torch.float64)
    past = torch.randn((total_len, n_targets, n_past), generator=gen, dtype=torch.float64)
    # Force decaying past path for exact zero-noise multi-step recovery after origin=6.
    if n_past == 1:
        for t in range(7, total_len):
            past[t] = past[t - 1] * exog_persistence

    y = torch.zeros((total_len, n_targets), dtype=torch.float64)
    y[0] = torch.tensor([0.3, -0.4], dtype=torch.float64)
    y[1] = torch.tensor([0.1, 0.2], dtype=torch.float64)
    lm = torch.tensor(lag_matrices, dtype=torch.float64)
    ic = torch.tensor(intercept, dtype=torch.float64)
    se = torch.tensor(shared_effects, dtype=torch.float64) if n_shared else torch.zeros((n_targets, 0), dtype=torch.float64)
    fe = torch.tensor(future_effects, dtype=torch.float64) if n_future else torch.zeros((0, n_targets, n_targets), dtype=torch.float64)
    pe = torch.tensor(past_effects, dtype=torch.float64) if n_past else torch.zeros((0, n_targets, n_targets), dtype=torch.float64)

    for t in range(2, total_len):
        val = ic.clone()
        if n_shared:
            val = val + se @ shared[t]
        val = val + lm[0] @ y[t - 1] + lm[1] @ y[t - 2]
        if n_future:
            val = val + fe[0] @ future[t, :, 0]
        if n_past:
            val = val + pe[0] @ past[t - 1, :, 0]
        y[t] = val

    latent_rows: list[torch.Tensor] = [y[:, 0], y[:, 1]]
    layout: list[dict] = [
        {"kind": "target", "series": 0, "index": 0, "role": "target"},
        {"kind": "target", "series": 1, "index": 0, "role": "target"},
    ]
    for k in range(n_shared):
        latent_rows.append(shared[:, k])
        layout.append({"kind": "shared", "series": None, "index": k, "role": "future"})
    for i in range(n_targets):
        for k in range(n_future):
            latent_rows.append(future[:, i, k])
            layout.append({"kind": "future", "series": i, "index": k, "role": "future"})
    for i in range(n_targets):
        for k in range(n_past):
            latent_rows.append(past[:, i, k])
            layout.append({"kind": "past", "series": i, "index": k, "role": "past"})

    num_ch = len(latent_rows)
    perm = shuffled_perm if shuffled_perm is not None else list(range(num_ch))
    series = torch.stack([latent_rows[idx] for idx in perm], dim=0)  # [C, T] float64
    inv = {orig: new_pos for new_pos, orig in enumerate(perm)}
    for orig_idx, entry in enumerate(layout):
        entry["channel"] = inv[orig_idx]

    recipe = {
        "mechanism": "varx",
        "version": 6,
        "length": total_len,
        "burn_in": 32,
        "channels": layout,
        "process": {
            "lag_matrices": lag_matrices,
            "intercept": intercept,
            "shared_effects": shared_effects if n_shared else [[] for _ in range(n_targets)],
            "future_effects": future_effects,
            "past_effects": past_effects,
            "innovation_covariance": [[1.0, 0.0], [0.0, 1.0]],
            "exog_persistence": exog_persistence,
            "clusters": None,
        },
    }
    return series, recipe


def test_synforecast_missing_dep_simulated_and_native_protocol_mocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    # 1. Missing-dependency error works even if real synforecast is installed.
    real_import = importlib.import_module

    def _block_sf(name: str, *args, **kwargs):
        if name == "synforecast":
            raise ImportError("simulated missing synforecast")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _block_sf)
    with pytest.raises(ImportError, match="Install with:"):
        SynForecastRustBuilder().build_bank(
            tmp_path / "blocked", family="varx", num_trajectories=2, channels=2, total_len=16
        )
    monkeypatch.undo()

    # 2. Native upstream protocol mock matching Nixtla/synforecast@8e13c9b7 signatures.
    calls: dict[str, list] = {"multi_batch": [], "copula_n": [], "varx_validated": []}

    class _FakeOverlayPlan:
        def __init__(self, spec: dict) -> None:
            self.spec = spec

    class _FakeBatch:
        @staticmethod
        def generate_multi_batch(specs: list[dict], n_workers: int = 0):
            calls["multi_batch"].append((specs, n_workers))
            out = []
            for spec in specs:
                assert set(spec.keys()) == {
                    "gen_type",
                    "scalar_params",
                    "array_params",
                    "lengths",
                    "gen_seeds",
                    "pi_seeds",
                    "plan",
                }
                assert spec["lengths"].dtype == np.int32
                assert spec["gen_seeds"].dtype == np.uint64
                assert spec["pi_seeds"].dtype == np.uint64
                assert len(spec["pi_seeds"]) == 3 * len(spec["lengths"])
                out.append(
                    [
                        {"values": np.arange(int(length), dtype=np.float64) * 0.01}
                        for length in spec["lengths"]
                    ]
                )
            return out

    class _FakeGen:
        _batch_gen_type = 11

        def __init__(self, **kw) -> None:
            if kw.get("kernel") == "power_law":
                br = kw["excitation_amplitude"] / (
                    kw["decay_rate"] * (kw["power_law_exponent"] - 1.0)
                )
                assert br < 1.0, "power-law Hawkes must be subcritical!"
            self._kw = kw

        def _get_batch_params(self):
            return np.array([1.0], dtype=np.float64), []

        def _overlay_plan(self, length: int):
            return None

    class _FakeCopula:
        def __init__(self, **kw) -> None:
            self._len = kw["min_length"]

        def generate(self, n_series: int):
            calls["copula_n"].append(n_series)
            ids = []
            ds = []
            ys = []
            for sid in range(n_series):
                ids.extend([sid] * self._len)
                ds.extend(list(range(self._len)))
                ys.extend([float(sid) + 0.1 * t for t in range(self._len)])
            return {"unique_id": ids, "ds": ds, "y": ys}

    class _FakeVARXSpec:
        def __init__(self, **kw) -> None:
            self.kw = kw

    class _FakeVARXTruth:
        @staticmethod
        def from_recipe(recipe: dict):
            calls["varx_validated"].append(recipe["mechanism"])
            assert recipe["mechanism"] == "varx"
            return object()

    class _FakeGroupPrior:
        def __init__(self, *, mechanism, length, freq, burn_in, overlays) -> None:
            assert overlays is None
            assert burn_in > mechanism.kw["lag_order"]
            self.length = length[0]
            self.mechanism = mechanism

        def sample(self, *, n_groups: int, seed: int, n_jobs: int, recipes: bool):
            assert recipes is True
            groups = []
            for gid in range(n_groups):
                ser, rec = _make_varx_fixture(
                    total_len=self.length, n_past=0, n_future=1, n_shared=0
                )
                groups.append(types.SimpleNamespace(values=ser.numpy(), recipe=rec))
            return types.SimpleNamespace(groups=groups)

    fake_sf = types.SimpleNamespace(
        __version__="0.9.9-mock",
        RECIPE_VERSION=6,
        _lib=types.SimpleNamespace(
            batch=_FakeBatch,
            overlays=types.SimpleNamespace(OverlayPlan=_FakeOverlayPlan),
        ),
        HawkesProcessGenerator=_FakeGen,
        INARGenerator=_FakeGen,
        ETSGenerator=_FakeGen,
        CopulaGenerator=_FakeCopula,
        GroupPrior=_FakeGroupPrior,
        VARXSpec=_FakeVARXSpec,
        VARXTruth=_FakeVARXTruth,
    )

    builder = SynForecastRustBuilder(module=fake_sf)
    for fam in ("hawkes_exp", "hawkes_power_law", "inar", "multiplicative_ets"):
        m = builder.build_bank(
            tmp_path / f"nat_{fam}",
            family=fam,
            num_trajectories=3,
            channels=2,
            total_len=16,
            min_history_len=4,
            backend_mode="native",
            n_workers=2,
        )
        assert m.generator_version == "0.9.9-mock"
        assert m.extra_dict()["backend_mode"] == "native"
        with ShardBankReader(tmp_path / f"nat_{fam}") as reader:
            row_params = reader.read_companion_json("synforecast_params")
            assert isinstance(row_params, list) and len(row_params) == 3
    assert len(calls["multi_batch"]) == 4
    assert all(len(specs) == 3 for specs, _ in calls["multi_batch"])

    m_cop = builder.build_bank(
        tmp_path / "nat_copula",
        family="copula",
        num_trajectories=3,
        channels=4,
        total_len=16,
        min_history_len=4,
        backend_mode="native",
    )
    assert calls["copula_n"] == [4, 4, 4]
    assert m_cop.extra_dict()["backend_mode"] == "native"

    m_varx = builder.build_bank(
        tmp_path / "nat_varx",
        family="varx",
        num_trajectories=3,
        channels=4,
        total_len=24,
        min_history_len=4,
        backend_mode="native",
        varx_kwargs={"lag_order": 2},
    )
    assert len(calls["varx_validated"]) == 3
    assert m_varx.has_oracle is True
    assert m_varx.extra_dict()["oracle_capability"] == ORACLE_CAPABILITY_VERIFIED_VARX
    assert m_varx.extra_dict()["oracle_verified"] is True
    assert m_varx.extra_dict()["recipe_version"] == 6

    # Native channel-count mismatch fails fast.
    with pytest.raises(ValueError, match="implies"):
        builder.build_bank(
            tmp_path / "nat_varx_bad",
            family="varx",
            num_trajectories=2,
            channels=5,
            total_len=24,
            min_history_len=4,
            backend_mode="native",
            varx_kwargs={"n_targets": (2, 2), "n_shared": 0, "n_future": 1, "n_past": 0},
        )

    # 3. Opaque legacy shim stays backward-compatible and explicitly marked unverified.
    opaque_sf = types.SimpleNamespace(
        generate_family=lambda **kw: (
            torch.randn((kw["num_trajectories"], kw["channels"], kw["total_len"])),
            {"lags": [1, 2], "coef_shape": [kw["channels"], kw["channels"]]},
        )
    )
    m_op = SynForecastRustBuilder(module=opaque_sf).build_bank(
        tmp_path / "shim_opaque",
        family="varx",
        num_trajectories=3,
        channels=3,
        total_len=16,
        min_history_len=4,
        backend_mode="shim",
    )
    assert m_op.has_oracle is True
    assert m_op.extra_dict()["oracle_capability"] == ORACLE_CAPABILITY_OPAQUE_SHIM
    assert m_op.extra_dict()["oracle_verified"] is False
    assert m_op.extra_dict()["backend_mode"] == "protocol_shim"
    with ShardBankReader(tmp_path / "shim_opaque") as reader:
        ometa = reader.read_oracle_meta()
        assert ometa is not None
        with pytest.raises(ValueError, match="not a verified VARXTruth oracle"):
            select_varx_oracle_entry(ometa, 0)
        with pytest.raises(ValueError, match="opaque shim"):
            evaluate_varx_oracle_forecast(
                ometa, torch.zeros((3, 16)), origin=4, horizon=2
            )


def test_varx_oracle_exact_parity_crops_and_invariance(tmp_path: Path) -> None:
    # 1. Exact float64 recovery on multi-lag p=2 + shared + future + decaying past + shuffled layout.
    perm = [5, 2, 0, 6, 3, 1, 4]
    series64, recipe = _make_varx_fixture(
        total_len=24, n_past=1, n_future=1, n_shared=1, exog_persistence=0.5, shuffled_perm=perm
    )
    origin, horizon = 7, 6
    fc = evaluate_varx_oracle_forecast(recipe, series64, origin=origin, horizon=horizon)
    target_ch = {c["series"]: c["channel"] for c in recipe["channels"] if c["kind"] == "target"}
    actual = torch.stack(
        [series64[target_ch[0], origin : origin + horizon], series64[target_ch[1], origin : origin + horizon]],
        dim=-1,
    )
    torch.testing.assert_close(fc, actual, atol=1e-12, rtol=1e-12)

    # 2. Invariance to future targets and future past-only regressors.
    perturbed = series64.clone()
    perturbed[target_ch[0], origin:] += 100.0
    perturbed[target_ch[1], origin:] -= 50.0
    past_ch = [c["channel"] for c in recipe["channels"] if c["kind"] == "past"]
    for ch in past_ch:
        perturbed[ch, origin:] += 999.0
    fc_pert = evaluate_varx_oracle_forecast(recipe, perturbed, origin=origin, horizon=horizon)
    torch.testing.assert_close(fc_pert, fc, atol=0.0, rtol=0.0)

    # 3. Absent effects [] normalize cleanly to (0, N, N), and boundary origins work.
    s_empty, r_empty = _make_varx_fixture(total_len=12, n_past=0, n_future=0, n_shared=0)
    fc_lo = evaluate_varx_oracle_forecast(r_empty, s_empty, origin=2, horizon=3)
    fc_hi = evaluate_varx_oracle_forecast(r_empty, s_empty, origin=9, horizon=3)
    assert fc_lo.shape == (3, 2) and fc_hi.shape == (3, 2)
    with pytest.raises(ValueError, match="origin"):
        evaluate_varx_oracle_forecast(r_empty, s_empty, origin=1, horizon=3)
    with pytest.raises(ValueError, match="origin"):
        evaluate_varx_oracle_forecast(r_empty, s_empty, origin=10, horizon=3)

    # 3b. Reject complex (even zero-imag) and bool tensors cleanly before float64 conversion; accept int64.
    for bad_series in (
        s_empty.to(dtype=torch.complex64),
        s_empty.to(dtype=torch.complex128) + 1j * torch.ones_like(s_empty),
        torch.ones_like(s_empty, dtype=torch.bool),
    ):
        with pytest.raises(ValueError, match="real numeric"):
            evaluate_varx_oracle_forecast(r_empty, bad_series, origin=2, horizon=3)
    fc_int = evaluate_varx_oracle_forecast(
        r_empty, s_empty.round().to(dtype=torch.int64), origin=2, horizon=3
    )
    assert fc_int.dtype == torch.float64 and fc_int.shape == (3, 2) and torch.isfinite(fc_int).all()

    # 4. float32 shard round-trip + crop_offset > 0 equivalence via ShardBankReader.
    entries = [{"row_id": i, "recipe": recipe} for i in range(4)]
    batch_f32 = torch.stack([series64.float()] * 4, dim=0)
    bank_dir = tmp_path / "varx_bank_f32"
    write_shard_bank(
        bank_dir,
        data=batch_f32,
        generator_name="synforecast.varx",
        master_seed=1,
        split="train",
        min_history_len=4,
        equation_families=("varx",),
        equation_family_ids=torch.zeros((4,), dtype=torch.int64),
        oracle_payload={
            "oracle_type": "VARXTruth",
            "oracle_capability": ORACLE_CAPABILITY_VERIFIED_VARX,
            "oracle_verified": True,
            "payload": {"entries": entries},
        },
        has_oracle=True,
        shard_size=2,
    )
    with ShardBankReader(bank_dir) as reader:
        ometa = reader.read_oracle_meta()
        assert ometa is not None
        entry = select_varx_oracle_entry(ometa, 3)
        s_id, r_id = reader.locate_row(3)
        crop_offset = 4
        cropped = reader.read_batch(
            shard_ids=[s_id], local_row_ids=[r_id], crop_offsets=[crop_offset], crop_len=16
        )[0]  # [C, 16]
        fc_crop = evaluate_varx_oracle_forecast(entry, cropped, origin=origin - crop_offset, horizon=horizon)
        fc_full = evaluate_varx_oracle_forecast(entry, batch_f32[3], origin=origin, horizon=horizon)
        torch.testing.assert_close(fc_crop, fc_full, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(fc_crop, actual, atol=1e-5, rtol=1e-5)


def test_hardened_protocol_shims_validation(tmp_path: Path) -> None:
    # DystsBuilder rejects fractional float IDs BEFORE int64 casting, OOB IDs, and NaN.
    bad_dysts_float = types.SimpleNamespace(
        flows=object(),
        __version__="1.0",
        make_trajectory_batch=lambda **kw: (
            torch.zeros((kw["num_trajectories"], kw["channels"], kw["total_len"])),
            [0.4, 1.0, 0.0],
        ),
    )
    with pytest.raises(TypeError, match="integral"):
        DystsBuilder(module=bad_dysts_float).build_bank(
            tmp_path / "dysts_float", families=("Lorenz", "Rossler"), num_trajectories=3, channels=3, total_len=16
        )

    bad_dysts_oob = types.SimpleNamespace(
        flows=object(),
        __version__="1.0",
        make_trajectory_batch=lambda **kw: (
            torch.zeros((kw["num_trajectories"], kw["channels"], kw["total_len"])),
            [0, 2, 0],
        ),
    )
    with pytest.raises(ValueError, match="must lie in"):
        DystsBuilder(module=bad_dysts_oob).build_bank(
            tmp_path / "dysts_oob", families=("Lorenz", "Rossler"), num_trajectories=3, channels=3, total_len=16
        )

    good_dysts = types.SimpleNamespace(
        flows=object(),
        __version__="1.0",
        make_trajectory_batch=lambda **kw: (
            torch.randn((kw["num_trajectories"], kw["channels"], kw["total_len"])),
            [0, 1, 0],
        ),
    )
    m_d = DystsBuilder(module=good_dysts).build_bank(
        tmp_path / "dysts_ok",
        families=("Lorenz", "Rossler"),
        forbidden_families=("Chen",),
        num_trajectories=3,
        channels=3,
        total_len=16,
        min_history_len=4,
    )
    assert m_d.extra_dict()["backend_mode"] == "protocol_shim"
    assert m_d.extra_dict()["checked_forbidden_families"] == ["Chen"]

    # FSMBankBuilder rejects NaN and records backend_mode='protocol_shim'.
    bad_fsm = types.SimpleNamespace(
        __version__="0.1",
        generate_metric_bank=lambda **kw: torch.full(
            (kw["num_trajectories"], kw["channels"], kw["total_len"]), float("nan")
        ),
    )
    with pytest.raises(ValueError, match="non-finite"):
        FSMBankBuilder(module=bad_fsm).build_bank(
            tmp_path / "fsm_nan", num_trajectories=2, channels=2, total_len=16
        )
    good_fsm = types.SimpleNamespace(
        __version__="0.1",
        generate_metric_bank=lambda **kw: torch.randn(
            (kw["num_trajectories"], kw["channels"], kw["total_len"])
        ),
    )
    m_f = FSMBankBuilder(module=good_fsm).build_bank(
        tmp_path / "fsm_ok", num_trajectories=2, channels=2, total_len=16, min_history_len=4
    )
    assert m_f.extra_dict()["backend_mode"] == "protocol_shim"

    # SymbolicASTBuilder records backend_mode='protocol_shim'.
    mock_sym = types.SimpleNamespace(
        generate_symbolic_series=lambda num_samples, channels, total_len, seed: [
            (torch.randn((channels, total_len)), f"x + {i}") for i in range(num_samples)
        ]
    )
    m_s = SymbolicASTBuilder(module=mock_sym).build_bank(
        tmp_path / "sym_ok", num_trajectories=3, channels=1, total_len=16, min_history_len=4
    )
    assert m_s.extra_dict()["backend_mode"] == "protocol_shim"


def test_review_round1_regressions(tmp_path: Path) -> None:
    """Targeted regressions covering all 3-seat code review findings (H1-H3, M1-M8, L1-L9)."""
    import math
    from aiono.offline.gp_bank import _build_cosine_basis, _eval_cov_matrix, _periodic_product_cosine_terms, _sample_gp_trajectory

    # 1. Codex M7 / Seat 1 M3 / Claude L1-L3: manifest companions (fullmatch, case-fold, shapes, allow_nan=False, JSON list len).
    data = torch.randn((6, 4, 16), dtype=torch.float32)
    ch_shape = torch.arange(24, dtype=torch.int64).reshape(6, 4)
    m_2d = write_shard_bank(
        tmp_path / "comp_2d",
        data=data,
        generator_name="shape_test",
        master_seed=1,
        split="train",
        extra_companion_tensors={"channel_family_ids": ch_shape},
    )
    with ShardBankReader(tmp_path / "comp_2d") as reader:
        loaded_2d = reader.read_companion_tensor("channel_family_ids")
        assert loaded_2d is not None and loaded_2d.shape == (6, 4)
        torch.testing.assert_close(loaded_2d, ch_shape)
    assert m_2d.companion_shape("channel_family_ids") == (6, 4)
    for bad_name in ("foo\n", "Parent_Trajectory_Ids"):
        with pytest.raises(ValueError):
            write_shard_bank(
                tmp_path / "bad_name",
                data=data,
                generator_name="t",
                master_seed=1,
                split="train",
                extra_companion_json={bad_name: {"ok": True}},
            )
    with pytest.raises(ValueError, match="zero-width"):
        write_shard_bank(
            tmp_path / "zero_w",
            data=data,
            generator_name="t",
            master_seed=1,
            split="train",
            extra_companion_tensors={"empty_cols": torch.empty((6, 0), dtype=torch.int64)},
        )
    with pytest.raises(ValueError, match="list length"):
        write_shard_bank(
            tmp_path / "bad_list_len",
            data=data,
            generator_name="t",
            master_seed=1,
            split="train",
            extra_companion_json={"bad_list": [1, 2, 3]},
        )
    with pytest.raises(ValueError):
        write_shard_bank(
            tmp_path / "nan_json",
            data=data,
            generator_name="t",
            master_seed=1,
            split="train",
            extra_companion_json={"nan_obj": {"v": float("nan")}},
        )

    # 2. Codex M8: staging rejects escaping symlinks inside source bank.
    outside_secret = tmp_path / "outside.json"
    outside_secret.write_text('{"secret":1}\n', encoding="utf-8")
    sym_bank = tmp_path / "sym_bank"
    write_shard_bank(sym_bank, data=data, generator_name="t", master_seed=1, split="train")
    (sym_bank / "meta" / "escape.json").symlink_to(outside_secret)
    with pytest.raises(ValueError, match="symlink"):
        stage_shard_bank_to_local(sym_bank, tmp_path / "sym_dst", verify_sha256=True)

    # 3. Codex M2 / Claude L4: full-precision periodic Fourier covariance error at L=2048 < 1e-12.
    cos_terms = _periodic_product_cosine_terms([("periodic", 0.5, 25.7, 1.0, 1.0)])
    assert cos_terms is not None
    t_idx = torch.arange(2048, dtype=torch.float64)
    p_basis = _build_cosine_basis(cos_terms, t_idx)
    row0_recon = p_basis[:, 0] @ p_basis
    row0_exact = torch.exp(-2.0 * (torch.sin(math.pi * t_idx / 25.7) / 0.5).square())
    assert float((row0_recon - row0_exact).abs().max().item()) < 1e-12

    # 4. Codex H3 / Seat 1 M2 / Claude L5: cholesky_fallback=False NEVER runs dense Cholesky.
    m_nochol = build_exact_gp_bank(
        tmp_path / "gp_nochol",
        split="train",
        num_trajectories=64,
        channels=2,
        total_len=64,
        min_history_len=16,
        kernels=("linear", "periodic"),
        max_terms=3,
        cholesky_fallback=False,
        master_seed=42,
    )
    assert m_nochol.extra_dict()["num_cholesky_fallback"] == 0

    # Also test sum-mode periodic harmonic overflow with cholesky_fallback=False.
    res_ov = _sample_gp_trajectory(
        [("linear", 1.0, 10.0, 1.0, 0.5), ("periodic", 0.05, 25.7, 1.0, 0.5)],
        "sum",
        64,
        2,
        noise_var=0.05,
        clip_tol=1e-10,
        cholesky_fallback=False,
        rng=torch.Generator().manual_seed(7),
        device=torch.device("cpu"),
    )
    assert res_ov.used_cholesky is False

    # 5. Codex M4 / Claude L7 / L1: pad_factor enforced strictly; pure linear works at large T; noise_var=(0,0) works.
    with pytest.raises(ValueError, match="FFT budget"):
        build_exact_gp_bank(
            tmp_path / "gp_pad_too_small",
            total_len=17,
            kernels=("rbf",),
            max_pad_factor=2,
            max_fft_len=64,
        )
    m_lin_zero = build_exact_gp_bank(
        tmp_path / "gp_lin_zero",
        num_trajectories=4,
        channels=1,
        total_len=16,
        min_history_len=4,
        kernels=("linear",),
        noise_var_range=(0.0, 0.0),
        max_fft_len=4,  # allowed because no smooth FFT kernel is requested
    )
    assert m_lin_zero.extra_dict()["num_cholesky_fallback"] == 0
    assert m_lin_zero.extra_dict()["is_exact_bank"] is True

    # 6. Codex H1 & M1 & M3 / Claude M2 & M3: ODE duplicate guard, channel_family_ids, per-row skew partner,
    #    and full-length val rossler->genesio skew succeeds cleanly.
    with pytest.raises(ValueError, match="Duplicate ODE family"):
        build_chaotic_ode_bank(
            tmp_path / "ode_dup",
            catalog="extended",
            families=("lorenz", "lorenz"),
            num_trajectories=2,
            channels=3,
            total_len=32,
        )
    m_wide = build_chaotic_ode_bank(
        tmp_path / "ode_wide",
        split="train",
        catalog="extended",
        families=("lorenz", "chen", "lu"),
        skew_prob=1.0,
        num_trajectories=6,
        channels=8,
        total_len=32,
        min_history_len=8,
        burn_in=20,
        master_seed=42,
    )
    with ShardBankReader(tmp_path / "ode_wide") as reader:
        ch_ids = reader.read_companion_tensor("channel_family_ids")
        p_ids = reader.read_companion_tensor("skew_partner_family_ids")
        assert ch_ids is not None and ch_ids.shape == (6, 8)
        assert p_ids is not None and torch.all(p_ids >= 0)
        # First 3 channels of every row are the skew response partner (3-D autonomous polynomial).
        torch.testing.assert_close(ch_ids[:, 0], p_ids)
        torch.testing.assert_close(ch_ids[:, 6], p_ids)

    m_val_h1 = build_chaotic_ode_bank(
        tmp_path / "ode_val_h1",
        split="val",
        catalog="extended",
        skew_prob=0.3,
        num_trajectories=256,
        channels=4,
        total_len=576,
        min_history_len=64,
        burn_in=200,
        master_seed=42,
    )
    assert m_val_h1.num_trajectories == 256

    # 7. Codex H2 & M5 / Seat 1 M1 / Claude M1 & L9: strict VARX recipe validation & partial native detection.
    valid_ser, valid_rec = _make_varx_fixture(total_len=16, n_past=0, n_future=1, n_shared=0)
    bad_empty = {"entries": [{"row_id": 0, "recipe": {"mechanism": "varx", "channels": [{}], "process": {}}}]}
    bad_role_rec = json.loads(json.dumps(valid_rec))
    bad_role_rec["channels"][2]["role"] = "past"  # contradicts kind="future"
    bad_overlay_rec = json.loads(json.dumps(valid_rec))
    bad_overlay_rec["overlays"] = {"kind": "shift"}
    bad_ver_rec = json.loads(json.dumps(valid_rec))
    bad_ver_rec["version"] = 1
    for label, payload in (
        ("empty", bad_empty),
        ("role", {"entries": [{"row_id": 0, "recipe": bad_role_rec}]}),
        ("overlay", {"entries": [{"row_id": 0, "recipe": bad_overlay_rec}]}),
        ("version", {"entries": [{"row_id": 0, "recipe": bad_ver_rec}]}),
    ):
        shim = types.SimpleNamespace(
            generate_family=lambda _p=payload, **kw: (
                valid_ser.float().unsqueeze(0),
                _p,
            )
        )
        m_bad = SynForecastRustBuilder(module=shim).build_bank(
            tmp_path / f"varx_bad_{label}",
            family="varx",
            num_trajectories=1,
            channels=4,
            total_len=16,
            min_history_len=4,
            backend_mode="shim",
        )
        assert m_bad.extra_dict()["oracle_capability"] == ORACLE_CAPABILITY_OPAQUE_SHIM
        assert m_bad.extra_dict()["oracle_verified"] is False
    with pytest.raises(ValueError, match="contradictory role"):
        evaluate_varx_oracle_forecast(bad_role_rec, valid_ser, origin=4, horizon=2)

    partial_mod = types.SimpleNamespace(
        INARGenerator=object,  # incomplete native stub
        generate_family=lambda **kw: torch.zeros(
            (kw["num_trajectories"], kw["channels"], kw["total_len"])
        ),
    )
    m_auto = SynForecastRustBuilder(module=partial_mod).build_bank(
        tmp_path / "auto_fallback",
        family="inar",
        num_trajectories=2,
        channels=2,
        total_len=16,
        min_history_len=4,
        backend_mode="auto",
    )
    assert m_auto.extra_dict()["backend_mode"] == "protocol_shim"
    with pytest.raises(ValueError, match="varx_kwargs is only supported"):
        SynForecastRustBuilder(module=partial_mod).build_bank(
            tmp_path / "bad_vkw",
            family="inar",
            num_trajectories=2,
            channels=2,
            total_len=16,
            min_history_len=4,
            backend_mode="shim",
            varx_kwargs={"lag_order": 2},
        )


def test_review_round2_regressions(tmp_path: Path) -> None:
    """Targeted regressions covering every Codex Round 1 sign-off finding."""
    import math
    from aiono.offline.gp_bank import _build_cosine_basis, _periodic_product_cosine_terms
    from aiono.offline.manifest import MANIFEST_FILENAME, ShardManifest, compute_manifest_sha256
    from aiono.offline.ode_bank import _simulate_nonpoly_extended_batch

    # 1. High 1: Native VARX runs shared recipe validator (rejects version 5 even if from_recipe passes).
    valid_ser, valid_rec = _make_varx_fixture(total_len=16, n_past=0, n_future=1, n_shared=0)
    bad_v5 = json.loads(json.dumps(valid_rec))
    bad_v5["version"] = 5

    class _PermissiveTruth:
        @staticmethod
        def from_recipe(_recipe):
            return object()

    class _BadV5Prior:
        def __init__(self, **_kw):
            pass

        def sample(self, *, n_groups, seed, n_jobs, recipes):
            return types.SimpleNamespace(
                groups=[
                    types.SimpleNamespace(values=valid_ser.numpy(), recipe=bad_v5)
                    for _ in range(n_groups)
                ]
            )

    bad_native_sf = types.SimpleNamespace(
        __version__="0.9.9",
        RECIPE_VERSION=6,
        GroupPrior=_BadV5Prior,
        VARXSpec=lambda **kw: types.SimpleNamespace(**kw),
        VARXTruth=_PermissiveTruth,
    )
    with pytest.raises(ValueError, match="Unsupported VARX recipe version"):
        SynForecastRustBuilder(module=bad_native_sf).build_bank(
            tmp_path / "nat_v5",
            family="varx",
            num_trajectories=1,
            channels=4,
            total_len=16,
            min_history_len=4,
            backend_mode="native",
        )

    # 2. High 2: Missing / fractional / bool row_id rejected by BOTH shim promotion and selector.
    for label, entry in (
        ("missing", {"recipe": valid_rec}),
        ("frac", {"row_id": 0.75, "recipe": valid_rec}),
        ("bool", {"row_id": True, "recipe": valid_rec}),
    ):
        shim = types.SimpleNamespace(
            generate_family=lambda _e=entry, **kw: (valid_ser.float().unsqueeze(0), {"entries": [_e]})
        )
        m_id = SynForecastRustBuilder(module=shim).build_bank(
            tmp_path / f"varx_rid_{label}",
            family="varx",
            num_trajectories=1,
            channels=4,
            total_len=16,
            min_history_len=4,
            backend_mode="shim",
        )
        assert m_id.extra_dict()["oracle_capability"] == ORACLE_CAPABILITY_OPAQUE_SHIM
        assert m_id.extra_dict()["oracle_verified"] is False
        with pytest.raises(ValueError, match="integer row_id"):
            select_varx_oracle_entry(
                {
                    "oracle_type": "VARXTruth",
                    "oracle_capability": ORACLE_CAPABILITY_VERIFIED_VARX,
                    "oracle_verified": True,
                    "payload": {"entries": [entry]},
                },
                0,
            )

    # 3. Medium 1: Non-polynomial extended batching is strictly row-independent across batch sizes.
    solo = _simulate_nonpoly_extended_batch(
        "thomas", [1001], 32, burn_in=20, device=torch.device("cpu")
    )
    paired = _simulate_nonpoly_extended_batch(
        "thomas", [1001, 2002], 32, burn_in=20, device=torch.device("cpu")
    )
    torch.testing.assert_close(solo[0], paired[0], rtol=0.0, atol=0.0)

    # 4. Medium 2: Distinct near-equal periodic frequencies never bucket-merge at L=2048.
    cos_terms = _periodic_product_cosine_terms(
        [("periodic", 0.5, 16.0, 1.0, 1.0), ("periodic", 1.5, 16.0000000000001, 1.0, 1.0)],
        max_modes=1024,
    )
    assert cos_terms is not None
    t_idx = torch.arange(2048, dtype=torch.float64)
    p_basis = _build_cosine_basis(cos_terms, t_idx)
    row0_recon = p_basis[:, 0] @ p_basis
    row0_exact = torch.exp(-2.0 * (torch.sin(math.pi * t_idx / 16.0) / 0.5).square()) * torch.exp(
        -2.0 * (torch.sin(math.pi * t_idx / 16.0000000000001) / 1.5).square()
    )
    assert float((row0_recon - row0_exact).abs().max().item()) < 1e-12

    # 5. Medium 3: Auto mode rejects callable CopulaGenerator / GroupPrior lacking generate / sample.
    partial_cg_gp = types.SimpleNamespace(
        CopulaGenerator=object,
        GroupPrior=object,
        VARXSpec=object,
        VARXTruth=types.SimpleNamespace(from_recipe=lambda r: r),
        generate_family=lambda **kw: (
            valid_ser.float().unsqueeze(0).expand(kw["num_trajectories"], -1, -1).clone(),
            {"entries": [{"row_id": i, "recipe": valid_rec} for i in range(kw["num_trajectories"])]},
        ),
    )
    for fam in ("copula", "varx"):
        m_fb = SynForecastRustBuilder(module=partial_cg_gp).build_bank(
            tmp_path / f"auto_fb_{fam}",
            family=fam,
            num_trajectories=1,
            channels=4,
            total_len=16,
            min_history_len=4,
            backend_mode="auto",
        )
        assert m_fb.extra_dict()["backend_mode"] == "protocol_shim"

    # 6. Medium 4: Staging rejects symlinked source root AND symlinks on cached destination hit.
    data = torch.randn((6, 4, 16), dtype=torch.float32)
    real_src = tmp_path / "real_src"
    write_shard_bank(real_src, data=data, generator_name="t", master_seed=1, split="train")
    link_src = tmp_path / "link_src"
    link_src.symlink_to(real_src)
    with pytest.raises(ValueError, match="symlink"):
        stage_shard_bank_to_local(link_src, tmp_path / "dst_link", verify_sha256=True)

    dst_cached = tmp_path / "dst_cached"
    stage_shard_bank_to_local(real_src, dst_cached, verify_sha256=True)
    rogue = tmp_path / "rogue.txt"
    rogue.write_text("x", encoding="utf-8")
    (dst_cached / "meta" / "rogue_link").symlink_to(rogue)
    (real_src / "meta" / "rogue_link").symlink_to(rogue)
    with pytest.raises(ValueError, match="symlink"):
        stage_shard_bank_to_local(real_src, dst_cached, verify_sha256=True)

    # 7. Low 1: ShardManifest.from_payload rejects companion_shapes[0] != num_trajectories.
    bank_2d = tmp_path / "bad_shape_bank"
    write_shard_bank(
        bank_2d,
        data=data,
        generator_name="t",
        master_seed=1,
        split="train",
        extra_companion_tensors={"ids": torch.arange(24, dtype=torch.int64).reshape(6, 4)},
    )
    payload = json.loads((bank_2d / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    payload["companion_shapes"]["ids"] = [4, 6]
    payload["manifest_sha256"] = compute_manifest_sha256(payload)
    with pytest.raises(ValueError, match="first dimension 4 must equal num_trajectories=6"):
        ShardManifest.from_payload(payload)

    # 8. R2 Codex polish: staging recovers from stale destination with float companion_shapes (TypeError),
    #    and sub-1e-15 frequency differences never collapse into DC.
    stale_dst = tmp_path / "stale_typeerr_dst"
    stage_shard_bank_to_local(bank_2d, stale_dst, verify_sha256=True)
    stale_manifest = json.loads((stale_dst / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    stale_manifest["companion_shapes"] = {"ids": [6, 4.0]}
    stale_manifest["manifest_sha256"] = compute_manifest_sha256(stale_manifest)
    (stale_dst / MANIFEST_FILENAME).write_text(json.dumps(stale_manifest), encoding="utf-8")
    stage_shard_bank_to_local(bank_2d, stale_dst, verify_sha256=True)
    load_and_verify_manifest(stale_dst, verify_files=True)

    tiny_cos = _periodic_product_cosine_terms(
        [("periodic", 0.5, 16.0, 1.0, 1.0), ("periodic", 1.5, 16.00000000000002, 1.0, 1.0)],
        max_modes=1024,
    )
    assert tiny_cos is not None
    p_tiny = _build_cosine_basis(tiny_cos, t_idx)
    r0_tiny = p_tiny[:, 0] @ p_tiny
    r0_ref = torch.exp(-2.0 * (torch.sin(math.pi * t_idx / 16.0) / 0.5).square()) * torch.exp(
        -2.0 * (torch.sin(math.pi * t_idx / 16.00000000000002) / 1.5).square()
    )
    assert float((r0_tiny - r0_ref).abs().max().item()) < 1e-12


def test_real_synforecast_optional_integration(tmp_path: Path) -> None:
    """Opt-in integration test exercising the real pinned Nixtla/synforecast package."""
    sf = pytest.importorskip("synforecast")
    builder = SynForecastRustBuilder()
    for fam in ("hawkes_exp", "hawkes_power_law", "inar", "multiplicative_ets", "copula"):
        m = builder.build_bank(
            tmp_path / f"real_{fam}",
            family=fam,
            num_trajectories=2,
            channels=2,
            total_len=32,
            min_history_len=4,
            backend_mode="native",
        )
        assert m.extra_dict()["backend_mode"] == "native"
    m_varx = builder.build_bank(
        tmp_path / "real_varx",
        family="varx",
        num_trajectories=2,
        channels=4,
        total_len=32,
        min_history_len=4,
        backend_mode="native",
        varx_kwargs={"lag_order": 2},
    )
    assert m_varx.extra_dict()["oracle_verified"] is True
    with ShardBankReader(tmp_path / "real_varx") as reader:
        ometa = reader.read_oracle_meta()
        assert ometa is not None
        entry = select_varx_oracle_entry(ometa, 0)
        row = reader.read_batch(shard_ids=[0], local_row_ids=[0], crop_offsets=[0], crop_len=32)[0]
        truth = sf.VARXTruth.from_recipe(entry["recipe"])
        grp = sf.Group(group_id=0, timestamps=None, values=row.double().numpy(), roles=(), recipe=entry["recipe"])
        ref = torch.as_tensor(truth.forecast_group(grp, origin=8, h=5), dtype=torch.float64)
        got = evaluate_varx_oracle_forecast(entry, row, origin=8, horizon=5)
        torch.testing.assert_close(got, ref, atol=1e-12, rtol=1e-12)



