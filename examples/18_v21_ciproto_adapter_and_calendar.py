from __future__ import annotations

import torch

from aiono import (
    DEFAULT_DRIVER_FAMILIES,
    ModelInput,
    SUPPORTED_DRIVER_FAMILIES,
    TargetEncodeCategoricalView,
    build_calendar_features,
    build_v21_ciproto_compatible_pipeline,
    extract_grouped_supervision,
    to_grouped_forecast_batch,
)


def main() -> None:
    """Demonstrate Phase 6B: CalendarProfileNode, categorical covariates, TargetEncodeCategoricalView, and GroupedForecastBatch."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = 96
    history_len = 48
    context_len = 48
    horizon = 16
    batch_size = 16

    assert len(DEFAULT_DRIVER_FAMILIES) == 9 and "categorical" not in DEFAULT_DRIVER_FAMILIES
    assert "categorical" in SUPPORTED_DRIVER_FAMILIES

    # 1. Clean-room ci-proto-compatible v2.1 preset (real calendar + opt-in categorical + NO NormalizeView).
    pipe = build_v21_ciproto_compatible_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=3,
        freq="h",
        start_year_range=(2015, 2024),
        active_channels_range=(2, 3),
        permute_channels=True,
        p_future_cut=0.5,
        origin_frac_range=(0.5, 0.75),
        target_encode_mode=None,
    ).to(device)
    obs = pipe(batch_size=batch_size, device=device, batch_seed=2026)["cutoff"]
    assert obs.contract is not None and obs.contract.is_categorical is not None

    # Confirm calendar_timeline matches unpermuted discrete calendar covariate channels bit-for-bit.
    tl = obs.meta["process"]["calendar_timeline"]
    rebuilt_cal, _, cal_names = build_calendar_features(
        tl["days_since_epoch"], tl["seconds_of_day"], "h"
    )
    inv_perm = obs.view_meta("VariatePermutationView")["inv_perm"]
    unperm = torch.gather(obs.x, dim=1, index=inv_perm[:, :, None].expand_as(obs.x))
    torch.testing.assert_close(unperm[:, 9:13, :], rebuilt_cal, rtol=0.0, atol=0.0)

    # 2. Forecast path: raw categoricals pass through unnormalized, adapter owns (loc, scale, use_arcsinh).
    mi_raw = ModelInput.from_observation(obs, unavailable_fill="nan")
    gb_raw = to_grouped_forecast_batch(
        mi_raw,
        context_len=context_len,
        horizon=horizon,
        binary_mode="declared",
        norm_scope="history",
        use_arcsinh=True,
        unavailable_fill="nan",
    )
    patches_raw = gb_raw.to_patches(patch_size=8)
    assert torch.isfinite(patches_raw).all()
    sup = extract_grouped_supervision(obs, gb_raw)
    assert int(sup.num_valid_targets.item()) > 0

    # Round-trip inverse_transform check on target rows.
    n_tgt = int(gb_raw.target_mask.sum().item())
    raw_targets = torch.randn(
        (n_tgt, horizon), device=device, generator=torch.Generator(device=device).manual_seed(7)
    )
    norm_targets = torch.asinh(
        (raw_targets.double() - gb_raw.loc[gb_raw.target_mask, None])
        / gb_raw.scale[gb_raw.target_mask, None]
    ).float()
    restored = gb_raw.inverse_transform(norm_targets, targets_only=True)
    torch.testing.assert_close(restored, raw_targets, rtol=1e-4, atol=1e-4)

    # 3. Target encoding path (causal_expanding freezes at origin; history_only marks origin-fitted).
    te_exp = TargetEncodeCategoricalView(prior_weight=8.0, mode="causal_expanding")
    obs_exp = te_exp(obs)
    mi_exp = ModelInput.from_observation(obs_exp, unavailable_fill="nan")
    assert mi_exp.has_origin_fitted_transform is False
    gb_enc = to_grouped_forecast_batch(
        mi_exp,
        context_len=context_len,
        horizon=horizon,
        reject_raw_categorical=True,
        use_arcsinh=True,
    )
    assert torch.isfinite(gb_enc.to_patches(patch_size=8)).all()

    te_hist = TargetEncodeCategoricalView(prior_weight=8.0, mode="history_only")
    mi_hist = ModelInput.from_observation(te_hist(obs), unavailable_fill="nan")
    assert mi_hist.has_origin_fitted_transform is True

    print(
        f"device={device} obs_shape={tuple(obs.x.shape)} cal_names={cal_names} "
        f"grouped_x={tuple(gb_raw.x.shape)} patches={tuple(patches_raw.shape)} "
        f"valid_targets={int(sup.num_valid_targets.item())} "
        f"hist_te_origin_fitted={mi_hist.has_origin_fitted_transform}"
    )
    print("phase6b_v21_example_ok=True")


if __name__ == "__main__":
    main()
