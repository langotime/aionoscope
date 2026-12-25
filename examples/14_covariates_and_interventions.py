from __future__ import annotations

import torch

from aiono import (
    InterventionSpec,
    ModelInput,
    SUPPORTED_COVARIATE_ROLES,
    build_tier1_covariate_pipeline,
    shuffle_covariates_matched,
)


def main() -> None:
    """Demonstrate Phase 2 covariates, causal roles, ForecastSpec, FutureCutoffView, do(channel), and null controls."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = 128
    history_len = 64
    num_targets = 2
    roles = SUPPORTED_COVARIATE_ROLES  # 5 hidden roles: driver, proxy, consequence, indirect, decoy

    pipeline = build_tier1_covariate_pipeline(
        seq_len=seq_len,
        history_len=history_len,
        num_targets=num_targets,
        roles=roles,
        origin_frac_range=(0.5, 0.5),
        p_future_cut=0.75,
    ).to(device)

    # 1. Factual batch with clean and FutureCutoffView outputs.
    factual_batch = pipeline(batch_size=32, device=device, batch_seed=2026)
    clean_fact = factual_batch["clean"]
    cutoff_fact = factual_batch["cutoff"]
    assert clean_fact.contract is not None and cutoff_fact.contract is not None

    # ModelInput firewall masks unavailable targets, past-only futures, and post-cutoff known-future values.
    model_input = ModelInput.from_observation(cutoff_fact)
    assert torch.isfinite(model_input.x).all()
    assert set(model_input.__dataclass_fields__.keys()) == {
        "x",
        "contract",
        "event_mask",
        "available_mask",
        "has_origin_fitted_transform",
        "alignment_token",
    }

    # 2. True structural do(independent_decoy): targets stay bit-identically untouched (0.0 diff).
    decoy_ch = num_targets + roles.index("independent_decoy")
    driver_ch = num_targets + roles.index("genuine_driver")
    conseq_ch = num_targets + roles.index("consequence")

    cf_decoy = pipeline(
        batch_size=32,
        device=device,
        batch_seed=2026,
        interventions=(InterventionSpec(target_channel=decoy_ch, mode="constant", value=9.0),),
    )["clean"]
    decoy_target_diff = float((cf_decoy.x[:, :num_targets, :] - clean_fact.x[:, :num_targets, :]).abs().max().item())
    assert decoy_target_diff == 0.0

    # 3. True structural do(genuine_driver): propagates driver -> target -> consequence.
    cf_driver = pipeline(
        batch_size=32,
        device=device,
        batch_seed=2026,
        interventions=(InterventionSpec(target_channel=driver_ch, mode="shift", value=5.0),),
    )["clean"]
    driver_target_diff = float((cf_driver.x[:, :num_targets, :] - clean_fact.x[:, :num_targets, :]).abs().max().item())
    driver_conseq_diff = float((cf_driver.x[:, conseq_ch, :] - clean_fact.x[:, conseq_ch, :]).abs().max().item())
    assert driver_target_diff > 0.0
    assert driver_conseq_diff > 0.0

    # 4. Matched permutation null controls.
    shuf_ind = shuffle_covariates_matched(
        clean_fact,
        rng=torch.Generator(device=device).manual_seed(17),
        mode="per_channel_independent",
    )
    shuf_cov = shuffle_covariates_matched(
        clean_fact,
        rng=torch.Generator(device=device).manual_seed(18),
        mode="covariates_only_stratified",
    )
    torch.testing.assert_close(shuf_cov.x[:, :num_targets, :], clean_fact.x[:, :num_targets, :], rtol=0.0, atol=0.0)

    print(
        f"device={device} shape={tuple(clean_fact.x.shape)} "
        f"decoy_target_diff={decoy_target_diff:.1f} "
        f"driver_target_diff={driver_target_diff:.3f} "
        f"driver_conseq_diff={driver_conseq_diff:.3f} "
        f"cutoff_obs_rate={float(cutoff_fact.contract.obs_mask.float().mean().item()):.3f} "
        f"shuf_ind_meta={shuf_ind.meta['control']} "
        f"shuf_cov_meta={shuf_cov.meta['control']}"
    )


if __name__ == "__main__":
    main()
