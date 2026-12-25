from __future__ import annotations

import tempfile
import types
from pathlib import Path

import torch

from aiono.offline import (
    EXTENDED_TEST_ODE_FAMILIES,
    EXTENDED_TRAIN_ODE_FAMILIES,
    EXTENDED_VAL_ODE_FAMILIES,
    ODE_SYSTEM_SPECS,
    ORACLE_CAPABILITY_VERIFIED_VARX,
    ShardBankReader,
    SynForecastRustBuilder,
    build_chaotic_ode_bank,
    build_exact_gp_bank,
    evaluate_varx_oracle_forecast,
    select_varx_oracle_entry,
)
from aiono.offline.gp_bank import _sample_gp_trajectory


def _build_demo_varx_row(total_len: int = 24) -> tuple[torch.Tensor, dict]:
    """Construct a deterministic zero-noise VARX(2) trajectory and matching recipe."""
    lag_matrices = [[[0.45, -0.1], [0.2, 0.35]], [[0.1, 0.05], [-0.08, 0.15]]]
    intercept = [0.4, -0.2]
    future_effects = [[[0.7, 0.0], [0.0, 0.6]]]
    gen = torch.Generator(device="cpu").manual_seed(2026)
    future = torch.randn((total_len, 2, 1), generator=gen, dtype=torch.float64)
    y = torch.zeros((total_len, 2), dtype=torch.float64)
    y[0] = torch.tensor([0.2, -0.3], dtype=torch.float64)
    y[1] = torch.tensor([0.1, 0.4], dtype=torch.float64)
    lm = torch.tensor(lag_matrices, dtype=torch.float64)
    ic = torch.tensor(intercept, dtype=torch.float64)
    fe = torch.tensor(future_effects, dtype=torch.float64)
    for t in range(2, total_len):
        y[t] = ic + lm[0] @ y[t - 1] + lm[1] @ y[t - 2] + fe[0] @ future[t, :, 0]
    series = torch.stack([future[:, 0, 0], y[:, 1], future[:, 1, 0], y[:, 0]], dim=0)
    recipe = {
        "mechanism": "varx",
        "version": 6,
        "length": total_len,
        "burn_in": 32,
        "channels": [
            {"kind": "target", "series": 0, "index": 0, "role": "target", "channel": 3},
            {"kind": "target", "series": 1, "index": 0, "role": "target", "channel": 1},
            {"kind": "future", "series": 0, "index": 0, "role": "future", "channel": 0},
            {"kind": "future", "series": 1, "index": 0, "role": "future", "channel": 2},
        ],
        "process": {
            "lag_matrices": lag_matrices,
            "intercept": intercept,
            "shared_effects": [[], []],
            "future_effects": future_effects,
            "past_effects": [],
            "innovation_covariance": [[1.0, 0.0], [0.0, 1.0]],
            "exog_persistence": 0.5,
            "clusters": None,
        },
    }
    return series, recipe


def main() -> None:
    """Demonstrate Phase 7A: structured GP, 30-family ODE bank, and VARXTruth oracle."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # 1. Exact structured GP bank with Jacobi-Anger periodic + diagonal-nugget split.
        gp_dir = root / "gp_bank"
        m_gp = build_exact_gp_bank(
            gp_dir,
            split="train",
            num_trajectories=16,
            channels=2,
            total_len=64,
            min_history_len=16,
            device=device,
            master_seed=71,
        )
        per_res = _sample_gp_trajectory(
            [("linear", 1.0, 12.0, 1.0, 1.0), ("periodic", 1.0, 25.7, 1.0, 1.0)],
            "product",
            64,
            4,
            noise_var=0.02,
            clip_tol=1e-10,
            cholesky_fallback=True,
            rng=torch.Generator(device=device).manual_seed(72),
            device=device,
        )
        assert per_res.used_cholesky is False and per_res.applied_clipped_mass == 0.0
        with ShardBankReader(gp_dir) as reader:
            exprs = reader.read_companion_json("kernel_expressions")
            assert isinstance(exprs, list) and len(exprs) == 16

        # 2. Extended 30-family ODE bank with equivalence-class disjointness and skew coupling.
        ode_train_dir = root / "ode_train"
        m_ode = build_chaotic_ode_bank(
            ode_train_dir,
            split="train",
            catalog="extended",
            skew_prob=0.5,
            num_trajectories=len(EXTENDED_TRAIN_ODE_FAMILIES),
            channels=4,
            total_len=48,
            min_history_len=12,
            burn_in=30,
            device=device,
            master_seed=73,
        )
        train_cls = {ODE_SYSTEM_SPECS[f].equivalence_class for f in EXTENDED_TRAIN_ODE_FAMILIES}
        val_cls = {ODE_SYSTEM_SPECS[f].equivalence_class for f in EXTENDED_VAL_ODE_FAMILIES}
        test_cls = {ODE_SYSTEM_SPECS[f].equivalence_class for f in EXTENDED_TEST_ODE_FAMILIES}
        assert not (train_cls & val_cls) and not (train_cls & test_cls) and not (val_cls & test_cls)
        with ShardBankReader(ode_train_dir) as reader:
            partners = reader.read_companion_tensor("skew_partner_family_ids")
            ch_fams = reader.read_companion_tensor("channel_family_ids")
            assert partners is not None and partners.shape == (m_ode.num_trajectories,)
            assert ch_fams is not None and ch_fams.shape == (m_ode.num_trajectories, 4)

        # 3. Verified VARXTruth oracle routed through SynForecastRustBuilder (validates recipe).
        series64, recipe = _build_demo_varx_row(total_len=24)
        varx_dir = root / "varx_bank"
        demo_shim = types.SimpleNamespace(
            generate_family=lambda **kw: (
                series64.float().unsqueeze(0).expand(kw["num_trajectories"], -1, -1).clone(),
                {"entries": [{"row_id": i, "recipe": recipe} for i in range(kw["num_trajectories"])]},
            )
        )
        m_varx = SynForecastRustBuilder(module=demo_shim).build_bank(
            varx_dir,
            family="varx",
            split="train",
            num_trajectories=1,
            channels=4,
            total_len=24,
            min_history_len=4,
            backend_mode="shim",
            master_seed=74,
        )
        assert m_varx.extra_dict()["oracle_capability"] == ORACLE_CAPABILITY_VERIFIED_VARX
        assert m_varx.extra_dict()["oracle_verified"] is True
        with ShardBankReader(varx_dir) as reader:
            ometa = reader.read_oracle_meta()
            assert ometa is not None
            entry = select_varx_oracle_entry(ometa, 0)
            raw_row = reader.read_batch(
                shard_ids=[0], local_row_ids=[0], crop_offsets=[0], crop_len=24
            )[0]
            fc = evaluate_varx_oracle_forecast(entry, raw_row, origin=8, horizon=5)
            actual = torch.stack([series64[3, 8:13], series64[1, 8:13]], dim=-1)
            max_err = float((fc - actual).abs().max().item())
            assert max_err < 1e-5

        print(
            f"device={device} gp_exact={m_gp.extra_dict()['is_exact_bank']} "
            f"gp_cholesky={m_gp.extra_dict()['num_cholesky_fallback']} "
            f"ode_fams={len(m_ode.equation_families)} "
            f"ode_skew={m_ode.extra_dict()['num_skew_product']} "
            f"varx_f32_err={max_err:.2e}"
        )
        print("phase7a_v21_example_ok=True")


if __name__ == "__main__":
    main()
