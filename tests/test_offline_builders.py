from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch

from aiono.offline import (
    DEFAULT_TEST_ODE_FAMILIES,
    DEFAULT_TRAIN_ODE_FAMILIES,
    DEFAULT_VAL_ODE_FAMILIES,
    DystsBuilder,
    FSMBankBuilder,
    ShardBankReader,
    SymbolicASTBuilder,
    SynForecastRustBuilder,
    build_chaotic_ode_bank,
    build_exact_gp_bank,
    canonicalize_expression,
    load_and_verify_manifest,
    stage_shard_bank_to_local,
    write_shard_bank,
)


def test_manifest_roundtrip_tamper_and_allowlists(tmp_path: Path) -> None:
    data = torch.randn((24, 3, 64), dtype=torch.float32)
    train_dir = tmp_path / "train_bank"
    manifest = write_shard_bank(
        train_dir,
        data=data,
        generator_name="unit_test",
        master_seed=123,
        split="train",
        min_history_len=16,
        equation_families=("fam_a", "fam_b"),
        equation_family_ids=torch.arange(24, dtype=torch.int64) % 2,
        shard_size=10,
    )
    loaded = load_and_verify_manifest(train_dir, verify_files=True)
    assert loaded.manifest_sha256 == manifest.manifest_sha256
    assert len(loaded.shards) == 3

    # Verify read_batch reproduces exact rows with crop offset.
    with ShardBankReader(train_dir) as reader:
        s_ids, r_ids = zip(*(reader.locate_row(i) for i in (21, 3, 14)), strict=True)
        fetched = reader.read_batch(
            shard_ids=list(s_ids),
            local_row_ids=list(r_ids),
            crop_offsets=[5, 0, 12],
            crop_len=32,
        )
        torch.testing.assert_close(fetched[0], data[21, :, 5:37], rtol=0.0, atol=0.0)
        torch.testing.assert_close(fetched[1], data[3, :, 0:32], rtol=0.0, atol=0.0)
        torch.testing.assert_close(fetched[2], data[14, :, 12:44], rtol=0.0, atol=0.0)

    # Tampered shard byte must fail SHA-256 verification.
    tamper_path = train_dir / manifest.shards[0].path
    raw = bytearray(tamper_path.read_bytes())
    raw[0] ^= 0xFF
    tamper_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_and_verify_manifest(train_dir, verify_files=True)

    # Tampered manifest JSON must fail manifest_sha256 verification.
    val_dir = tmp_path / "val_bank"
    write_shard_bank(
        val_dir, data=data, generator_name="unit_test", master_seed=1, split="val"
    )
    with pytest.raises(ValueError, match="allowed_splits"):
        ShardBankReader(val_dir)
    # Explicitly allowing val works.
    with ShardBankReader(val_dir, allowed_splits=("val",)) as reader:
        assert reader.manifest.split == "val"

    # test split, benchmark_tag, and saw_text=True must be refused by default pretrain loader.
    test_dir = tmp_path / "test_bank"
    write_shard_bank(
        test_dir, data=data, generator_name="unit_test", master_seed=2, split="test"
    )
    with pytest.raises(ValueError, match="allowed_splits"):
        load_and_verify_manifest(test_dir)

    bench_dir = tmp_path / "bench_bank"
    write_shard_bank(
        bench_dir,
        data=data,
        generator_name="unit_test",
        master_seed=3,
        split="train",
        benchmark_tag="aiono_basic_components/v1",
    )
    with pytest.raises(ValueError, match="benchmark-tagged"):
        load_and_verify_manifest(bench_dir)

    text_dir = tmp_path / "text_bank"
    write_shard_bank(
        text_dir,
        data=data,
        generator_name="unit_test",
        master_seed=4,
        split="train",
        saw_text=True,
    )
    with pytest.raises(ValueError, match="saw_text=True"):
        load_and_verify_manifest(text_dir)

    # Non-finite values are refused on write.
    bad_data = data.clone()
    bad_data[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        write_shard_bank(
            tmp_path / "nan_bank",
            data=bad_data,
            generator_name="unit_test",
            master_seed=5,
            split="train",
        )

    # C2: Passing a cached train manifest against a swapped val bank or nonexistent dir fails!
    with pytest.raises(FileNotFoundError):
        ShardBankReader(
            tmp_path / "nonexistent_dir",
            manifest=loaded,
            verify_files=True,
        )
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        ShardBankReader(
            val_dir,
            manifest=loaded,
            verify_files=False,
        )


def test_nvme_staging_idempotency_and_recovery(tmp_path: Path) -> None:
    data = torch.randn((8, 2, 32), dtype=torch.float32)
    src = tmp_path / "src_bank"
    dst = tmp_path / "nvme_bank"
    manifest = write_shard_bank(
        src, data=data, generator_name="stage_test", master_seed=9, split="train"
    )
    first = stage_shard_bank_to_local(src, dst, verify_sha256=True)
    assert first == dst.resolve()
    shard_file = dst / manifest.shards[0].path
    mtime_before = shard_file.stat().st_mtime_ns

    # Second call is idempotent and does not re-copy unchanged files.
    second = stage_shard_bank_to_local(src, dst, verify_sha256=True)
    assert second == dst.resolve()
    assert shard_file.stat().st_mtime_ns == mtime_before

    # Corrupt staged copy and verify staging automatically repairs it.
    raw = bytearray(shard_file.read_bytes())
    raw[0] ^= 0x01
    shard_file.write_bytes(bytes(raw))
    stage_shard_bank_to_local(src, dst, verify_sha256=True)
    load_and_verify_manifest(dst, verify_files=True)

    # H1: Refuse overlapping src/dst and non-empty unmanaged directories.
    with pytest.raises(ValueError, match="overlapping"):
        stage_shard_bank_to_local(src, src / "nested_dst", verify_sha256=False)
    unmanaged = tmp_path / "unmanaged_dir"
    unmanaged.mkdir()
    (unmanaged / "important.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="unmanaged"):
        stage_shard_bank_to_local(src, unmanaged, verify_sha256=False)
    assert (unmanaged / "important.txt").read_text(encoding="utf-8") == "keep"

    # C2: digest_addressed=True isolates distinct banks under the same parent.
    digest_parent = tmp_path / "digest_stage"
    staged_a = stage_shard_bank_to_local(src, digest_parent, digest_addressed=True)
    assert staged_a.name == manifest.manifest_sha256


def test_builtin_ode_bank_disjoint_splits_and_finite(tmp_path: Path) -> None:
    train_set = set(DEFAULT_TRAIN_ODE_FAMILIES)
    val_set = set(DEFAULT_VAL_ODE_FAMILIES)
    test_set = set(DEFAULT_TEST_ODE_FAMILIES)
    assert not (train_set & val_set)
    assert not (train_set & test_set)
    assert not (val_set & test_set)

    m_train = build_chaotic_ode_bank(
        tmp_path / "ode_train",
        split="train",
        num_trajectories=18,
        channels=4,
        total_len=96,
        min_history_len=16,
        burn_in=40,
        master_seed=11,
        shard_size=8,
    )
    m_val = build_chaotic_ode_bank(
        tmp_path / "ode_val",
        split="val",
        num_trajectories=8,
        channels=4,
        total_len=96,
        min_history_len=16,
        burn_in=40,
        master_seed=12,
    )
    m_test = build_chaotic_ode_bank(
        tmp_path / "ode_test",
        split="test",
        num_trajectories=8,
        channels=4,
        total_len=96,
        min_history_len=16,
        burn_in=40,
        master_seed=13,
    )
    assert not (set(m_train.equation_families) & set(m_val.equation_families))
    assert not (set(m_train.equation_families) & set(m_test.equation_families))
    assert not (set(m_val.equation_families) & set(m_test.equation_families))
    assert m_train.saw_text is False and m_train.has_oracle is False

    # Explicit cross-split family override is refused unless explicitly allowed (and flagged honestly).
    with pytest.raises(ValueError, match="split isolation"):
        build_chaotic_ode_bank(
            tmp_path / "ode_bad",
            split="train",
            num_trajectories=4,
            channels=2,
            total_len=32,
            families=("lorenz", "rossler"),
            forbidden_families=("rossler",),
        )
    with pytest.raises(ValueError, match="another split's default pool"):
        build_chaotic_ode_bank(
            tmp_path / "ode_overlap_refused",
            split="test",
            num_trajectories=4,
            channels=2,
            total_len=32,
            families=("lorenz",),
        )
    m_ov = build_chaotic_ode_bank(
        tmp_path / "ode_overlap_allowed",
        split="test",
        num_trajectories=4,
        channels=2,
        total_len=32,
        min_history_len=8,
        families=("lorenz",),
        allow_split_family_overlap=True,
    )
    assert m_ov.extra_dict()["disjoint_equation_families"] is False

    with ShardBankReader(tmp_path / "ode_train") as reader:
        out = reader.read_batch(
            shard_ids=[0, 0, 1],
            local_row_ids=[0, 1, 0],
            crop_offsets=[0, 0, 0],
            crop_len=96,
        )
        assert out.shape == (3, 4, 96)
        assert torch.isfinite(out).all()


def test_builtin_exact_gp_bank_spectral_clip_logging_and_cholesky(tmp_path: Path) -> None:
    # Include non-stationary linear term to exercise exact dense float64 Cholesky path.
    m_exact = build_exact_gp_bank(
        tmp_path / "gp_exact",
        split="train",
        num_trajectories=16,
        channels=2,
        total_len=64,
        min_history_len=16,
        kernels=("rbf", "matern15", "matern25", "rq", "periodic", "linear"),
        cholesky_fallback=True,
        master_seed=21,
    )
    extra = m_exact.extra_dict()
    assert extra["is_exact_bank"] is True
    assert extra["max_clipped_spectral_mass"] <= 1e-10
    with ShardBankReader(tmp_path / "gp_exact") as reader:
        clip_mass = reader.read_companion_tensor("clipped_spectral_mass")
        assert clip_mass is not None and clip_mass.shape == (16,)
        assert float(clip_mass.max().item()) <= 1e-10

    # Verify clipped Wood-Chan (cholesky_fallback=False) flags is_exact_bank=False even with huge clip_tol.
    m_noclip = build_exact_gp_bank(
        tmp_path / "gp_periodic_noclip",
        split="train",
        num_trajectories=8,
        channels=2,
        total_len=64,
        min_history_len=16,
        kernels=("periodic",),
        max_terms=1,
        cholesky_fallback=False,
        clip_tol=1.0,
        master_seed=22,
    )
    with ShardBankReader(tmp_path / "gp_periodic_noclip") as reader:
        clip_mass = reader.read_companion_tensor("clipped_spectral_mass")
        assert clip_mass is not None and clip_mass.shape == (8,)
        assert torch.isfinite(clip_mass).all()
        assert m_noclip.extra_dict()["max_clipped_spectral_mass"] == pytest.approx(
            float(clip_mass.max().item())
        )
        if float(clip_mass.max().item()) > 0.0:
            assert m_noclip.extra_dict()["is_exact_bank"] is False

    # C3: Identical master_seed produces strictly distinct GP trajectories across splits!
    m_gp_tr = build_exact_gp_bank(
        tmp_path / "gp_tr_iso", split="train", num_trajectories=4, channels=2, total_len=32, min_history_len=8, master_seed=42
    )
    m_gp_va = build_exact_gp_bank(
        tmp_path / "gp_va_iso", split="val", num_trajectories=4, channels=2, total_len=32, min_history_len=8, master_seed=42
    )
    with ShardBankReader(tmp_path / "gp_tr_iso") as r_tr, ShardBankReader(tmp_path / "gp_va_iso", allowed_splits=("val",)) as r_va:
        x_tr = r_tr.read_batch(shard_ids=[0]*4, local_row_ids=[0,1,2,3], crop_offsets=[0]*4, crop_len=32)
        x_va = r_va.read_batch(shard_ids=[0]*4, local_row_ids=[0,1,2,3], crop_offsets=[0]*4, crop_len=32)
        assert not torch.equal(x_tr, x_va)
    assert m_gp_tr.manifest_sha256 != m_gp_va.manifest_sha256

    # C1: Direct Wood-Chan empirical covariance check (MUST match _eval_cov_matrix, NOT m_len * cov!).
    from aiono.offline.gp_bank import _cholesky_sample, _eval_cov_matrix, _wood_chan_sample

    for t_len in (16, 64):
        t_idx = torch.arange(t_len, dtype=torch.float64)
        terms = [("rbf", 4.0, 12.0, 1.0, 1.0)]
        cov = _eval_cov_matrix(terms, "sum", t_idx, noise_var=1e-3)
        wc_samples, wc_clip, _, used_chol, _ = _wood_chan_sample(
            terms,
            "sum",
            t_len,
            4096,
            noise_var=1e-3,
            clip_tol=1e-10,
            cholesky_fallback=True,
            rng=torch.Generator().manual_seed(77),
            device=torch.device("cpu"),
        )
        assert used_chol is False and wc_clip == 0.0
        wc_emp = (wc_samples.T @ wc_samples) / 4096.0
        assert float((wc_emp - cov).abs().max().item()) < 0.09

    # Direct Cholesky covariance accuracy check on RBF kernel.
    t_idx = torch.arange(16, dtype=torch.float64)
    cov = _eval_cov_matrix([("rbf", 4.0, 12.0, 1.0, 1.0)], "sum", t_idx, noise_var=1e-3)
    samples, jitter = _cholesky_sample(cov, 4096, rng=torch.Generator().manual_seed(99))
    assert jitter == 0.0
    emp_cov = (samples.T @ samples) / 4096.0
    assert float((emp_cov - cov).abs().max().item()) < 0.08


def test_optional_adapters_import_errors_and_mocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    real_import = importlib.import_module

    def _block_optional(name: str, *args, **kwargs):
        if name in {"synforecast", "s2generator", "dysts", "aionoscope_fsm"}:
            raise ImportError(f"simulated missing {name}")
        return real_import(name, *args, **kwargs)

    # Uninstalled optional backends fail fast with actionable install hints.
    with monkeypatch.context() as mp:
        mp.setattr(importlib, "import_module", _block_optional)
        for builder, kwargs in (
            (SynForecastRustBuilder(), {"family": "varx"}),
            (SymbolicASTBuilder(), {}),
            (DystsBuilder(), {"families": ("Lorenz",)}),
            (FSMBankBuilder(), {}),
        ):
            with pytest.raises(ImportError, match="Install with:"):
                builder.build_bank(
                    tmp_path / "unused", num_trajectories=2, channels=2, total_len=16, **kwargs
                )

    # Mock SynForecast VARX refuses missing/empty oracle_meta and accepts valid VARXTruth.
    mock_sf_empty = types.SimpleNamespace(
        generate_family=lambda **kw: torch.randn(
            (kw["num_trajectories"], kw["channels"], kw["total_len"])
        )
    )
    with pytest.raises(ValueError, match="VARXTruth"):
        SynForecastRustBuilder(module=mock_sf_empty).build_bank(
            tmp_path / "sf_empty", family="varx", num_trajectories=4, channels=2, total_len=16
        )

    mock_sf = types.SimpleNamespace(
        generate_family=lambda **kw: (
            torch.randn((kw["num_trajectories"], kw["channels"], kw["total_len"])),
            {"lags": [1, 2], "coef_shape": [kw["channels"], kw["channels"]]},
        )
    )
    sf_dir = tmp_path / "sf_varx"
    m_sf = SynForecastRustBuilder(module=mock_sf).build_bank(
        sf_dir, family="varx", num_trajectories=6, channels=3, total_len=32, min_history_len=8
    )
    assert m_sf.has_oracle is True and m_sf.saw_text is False
    with ShardBankReader(sf_dir) as reader:
        ometa = reader.read_oracle_meta()
        assert ometa is not None and ometa["oracle_type"] == "VARXTruth"

    # Canonical AST deduplication check (associativity, commutativity, numeric normalization).
    assert canonicalize_expression("x + y") == canonicalize_expression("y + x")
    assert canonicalize_expression("x + y + z") == canonicalize_expression("z + y + x")
    assert canonicalize_expression("sin(a * b)") == canonicalize_expression("sin( b*a )")
    assert canonicalize_expression("x * x + 1") == canonicalize_expression("1.0 + x**2")
    assert canonicalize_expression("a - b") == canonicalize_expression("a + (-1.0) * b")

    # Mock SymbolicASTBuilder verifies deduplication, saw_text=False, train eval ban, and disjoint val eval manifest.
    call_idx = [0]

    def _fake_sym(num_samples: int, channels: int, total_len: int, seed: int):
        exprs = [
            "x + y + z",
            "z + y + x",  # associative+commutative duplicate!
            "sin(x) + 1",
            "cos(x) * 2",
            "x * x + y",
            "exp(-x)",
        ]
        out = []
        for i in range(len(exprs)):
            call_idx[0] += 1
            out.append((torch.randn((channels, total_len)), exprs[i] if i < 2 else f"{exprs[i]} + {call_idx[0]}"))
        return out

    mock_sym = types.SimpleNamespace(generate_symbolic_series=_fake_sym)
    sym_dir = tmp_path / "sym_pretrain"
    # Eval manifest forbidden on split='train' and inside bank directory!
    with pytest.raises(ValueError, match="forbidden for split='train'"):
        SymbolicASTBuilder(module=mock_sym).build_bank(
            sym_dir,
            split="train",
            num_trajectories=4,
            channels=1,
            total_len=32,
            eval_manifest_path=tmp_path / "leak.json",
        )
    sym_val_dir = tmp_path / "sym_val"
    with pytest.raises(ValueError, match="OUTSIDE"):
        SymbolicASTBuilder(module=mock_sym).build_bank(
            sym_val_dir,
            split="val",
            num_trajectories=4,
            channels=1,
            total_len=32,
            eval_manifest_path=sym_val_dir / "leak.json",
        )
    eval_path = tmp_path / "prh_eval_manifest.json"
    m_sym = SymbolicASTBuilder(module=mock_sym).build_bank(
        sym_val_dir,
        split="val",
        num_trajectories=4,
        channels=1,
        total_len=32,
        min_history_len=8,
        eval_manifest_path=eval_path,
    )
    assert m_sym.saw_text is False
    assert m_sym.extra_dict()["duplicates_dropped"] >= 1
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    assert eval_data["saw_text"] is True
    assert len(eval_data["expressions"]) == 4


def test_gp_bank_clipped_frac_exact_on_tiny_and_zero_scale() -> None:
    import math

    from aiono.offline.gp_bank import _adaptive_circulant_eigvals

    # Matches Lean non_psd_circulant_counterexample r(k) = (4/5)^(k^2) scaled by 1e-18 (tot_mass << 1e-15).
    ls = 1.0 / math.sqrt(-2.0 * math.log(0.8))
    scale = 1e-18
    _, m_len, clipped_frac = _adaptive_circulant_eigvals(
        [("rbf", ls, 1.0, 1.0, scale)],
        "sum",
        total_len=2,
        nugget=0.0,
        clip_tol=1.0,
        max_pad_factor=2,
        max_fft_len=4,
        device=torch.device("cpu"),
    )
    assert m_len == 4
    lam0 = (1.0 + 2.0 * 0.8 + 0.8**4) * scale
    lam1 = (1.0 - 0.8**4) * scale
    lam2 = (1.0 - 2.0 * 0.8 + 0.8**4) * scale
    expected_frac = (-lam2) / (lam0 + 2.0 * lam1 + (-lam2))
    assert (lam0 + 2.0 * lam1 + (-lam2)) < 1e-15
    assert clipped_frac == pytest.approx(expected_frac, rel=1e-12, abs=1e-15)

    # All-zero spectrum must yield exact 0.0 without NaN/ZeroDivisionError.
    _, m_zero, zero_frac = _adaptive_circulant_eigvals(
        [("rbf", ls, 1.0, 1.0, 0.0)],
        "sum",
        total_len=2,
        nugget=0.0,
        clip_tol=1.0,
        max_pad_factor=2,
        max_fft_len=4,
        device=torch.device("cpu"),
    )
    assert m_zero == 4
    assert zero_frac == 0.0
