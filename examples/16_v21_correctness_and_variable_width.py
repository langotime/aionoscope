from __future__ import annotations

import torch

from aiono import (
    AdditiveETSNode,
    ChannelContract,
    CointegrationCouplingNode,
    CointegrationRootNode,
    ColoredNoiseView,
    DiscretizationView,
    InterventionSpec,
    JumpDiffusionNode,
    ModelInput,
    NormalizeView,
    Observation,
    ProcessState,
    SpectralGPNode,
    ViewChain,
    build_v21_covariate_pipeline,
    shuffle_covariates_matched,
)


def main() -> None:
    """Demonstrate Aionoscope v2.1 Phase 5 correctness, variable-width, and hygiene upgrades."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = 128
    history_len = 32
    batch_size = 16

    # 1. v2.1 covariate preset: 6 covariates (2 genuine drivers), variable active targets,
    #    shared VariatePermutationView across clean/cutoff views, and sanitized ModelInput.
    pipe = build_v21_covariate_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=4,
        active_channels_range=(2, 4),
        permute_channels=True,
        p_future_cut=0.8,
        origin_frac_range=(0.5, 0.5),
    ).to(device)
    batch = pipe(batch_size=batch_size, device=device, batch_seed=2026)
    clean_obs = batch["clean"]
    cut_obs = batch["cutoff"]
    perm_clean = clean_obs.view_meta("VariatePermutationView")["perm"]
    perm_cut = cut_obs.view_meta("VariatePermutationView")["perm"]
    assert torch.equal(perm_clean, perm_cut)
    assert "channel_roles" in clean_obs.y and "covariate_roles" not in clean_obs.y

    mi_zero = ModelInput.from_observation(cut_obs, unavailable_fill="zero")
    mi_nan = ModelInput.from_observation(cut_obs, unavailable_fill="nan")
    assert mi_zero.available_mask is not None and mi_zero.contract is not None
    assert torch.equal(mi_zero.contract.obs_mask, mi_zero.available_mask)
    assert torch.isnan(mi_nan.x[~mi_zero.available_mask]).all()
    print(
        f"v21_batch={tuple(clean_obs.x.shape)} "
        f"available_frac={float(mi_zero.available_mask.float().mean().item()):.3f}"
    )

    # 2. Counterfactual replay & matched shuffle operate seamlessly under VariatePermutationView.
    cf_obs = pipe(
        batch_size=batch_size,
        device=device,
        batch_seed=2026,
        interventions=(InterventionSpec(target_channel=9, mode="constant", value=10.0),),
    )["clean"]
    inv_perm = clean_obs.view_meta("VariatePermutationView")["inv_perm"]
    inv_3d = inv_perm[:, :, None].expand_as(clean_obs.x)
    fact_canon = torch.gather(clean_obs.x, dim=1, index=inv_3d)
    cf_canon = torch.gather(cf_obs.x, dim=1, index=inv_3d)
    assert float((cf_canon[:, :4, :] - fact_canon[:, :4, :]).abs().max().item()) == 0.0

    shuf = shuffle_covariates_matched(
        clean_obs,
        rng=torch.Generator(device=device).manual_seed(7),
        mode="covariates_only_stratified",
    )
    assert shuf.meta["control"]["unpermuted_for_shuffle"] is True
    assert shuf.contract is not None and clean_obs.contract is not None
    assert torch.equal(shuf.x[clean_obs.contract.target_mask], clean_obs.x[clean_obs.contract.target_mask])
    print(f"shuffled_fraction={shuf.meta['control']['shuffled_fraction']:.3f}")

    # 3. Hygiene views: NormalizeView(use_arcsinh=True), oversampled ColoredNoiseView,
    #    and dyadic step-wise causal DiscretizationView(mode="causal_quantile").
    hygiene = ViewChain(
        ColoredNoiseView(alpha=1.0, noise_std=0.2),
        NormalizeView(use_arcsinh=True, center_constant_channels=True),
        DiscretizationView(mode="causal_quantile", num_levels=8),
    )
    hyg_obs = hygiene(clean_obs, rng=torch.Generator(device=device).manual_seed(11))
    assert hyg_obs.contract is not None
    assert torch.isfinite(hyg_obs.x).all()
    print(f"hygiene_norm_scope={hyg_obs.view_meta('NormalizeView')['samples']['scope']}")

    # 4. CointegrationRootNode and root-preserving stationary CointegrationCouplingNode.
    coint_root = CointegrationRootNode(seq_len=seq_len, history_len=history_len, channels=4, rank=2)
    cr_state = coint_root(
        ProcessState(batch_size=8, device=device, data={}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(3),
    )
    assert cr_state.data["latent"].shape == (8, 4, history_len + seq_len)

    jd_state = JumpDiffusionNode(seq_len=seq_len, history_len=history_len, channels=4, integrate=True)(
        ProcessState(batch_size=8, device=device, data={}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(4),
    )
    cp_state = CointegrationCouplingNode(rank=2, preserve_residuals=True, history_len=history_len)(
        jd_state,
        rng=torch.Generator(device=device).manual_seed(5),
    )
    print(f"coint_effective_rank={cp_state.meta['cointegration']['effective_rank'].tolist()}")

    # 5. Relative-lengthscale SpectralGPNode and variable-period AdditiveETSNode.
    gp_obs = SpectralGPNode(
        seq_len=seq_len,
        history_len=history_len,
        channels=2,
        lengthscale_frac_range=(0.05, 0.25),
        period_frac_range=(0.1, 0.4),
    )(
        ProcessState(batch_size=4, device=device, data={}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(12),
    )
    ets_state = AdditiveETSNode(
        seq_len=seq_len,
        history_len=history_len,
        channels=2,
        seasonal_period_range=(4, 16),
    )(
        ProcessState(batch_size=4, device=device, data={}, y={}, meta={}),
        rng=torch.Generator(device=device).manual_seed(13),
    )
    assert isinstance(gp_obs.data["channel_contract"], ChannelContract)
    assert ets_state.meta["tier1_params"]["AdditiveETSNode"]["seasonal_period"].shape == (4, 2)
    print("phase5_v21_example_ok=True")


if __name__ == "__main__":
    main()
