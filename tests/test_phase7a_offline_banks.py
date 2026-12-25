"""Phase 7A (Wave P2-A) unit tests: sealed companions, structured GP, ODE, and SynForecast."""

from __future__ import annotations

import json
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
    SPLIT_EXTENDED_ODE_FAMILIES,
    ShardBankReader,
    build_chaotic_ode_bank,
    build_exact_gp_bank,
    load_and_verify_manifest,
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

    def _flaky_sim(primary_spec, *, partner_spec, slot_seeds, total_len, burn_in, device):
        out = orig_sim(
            primary_spec,
            partner_spec=partner_spec,
            slot_seeds=slot_seeds,
            total_len=total_len,
            burn_in=burn_in,
            device=device,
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
        t1, p1, _, d1 = _simulate_group_with_retries(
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
        t2, p2, _, d2 = _simulate_group_with_retries(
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
    finally:
        ode_mod._simulate_sparse_monomial_batch = old

