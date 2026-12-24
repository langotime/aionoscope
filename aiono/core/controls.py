"""Matched permutation null controls for multivariate and covariate observations."""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

import torch

from .types import ChannelContract, Observation

ShuffleControlMode = Literal["per_channel_independent", "covariates_only_stratified"]
SUPPORTED_SHUFFLE_CONTROL_MODES: tuple[str, ...] = (
    "per_channel_independent",
    "covariates_only_stratified",
)


def _validate_rng_device(rng: torch.Generator, device: torch.device) -> None:
    if not isinstance(rng, torch.Generator):
        raise TypeError(f"rng must be a torch.Generator, got {type(rng).__name__}.")
    if rng.device.type != device.type:
        raise ValueError(
            f"rng device type {rng.device.type} does not match observation device type {device.type}."
        )
    if rng.device.index is not None and device.index is not None and rng.device.index != device.index:
        raise ValueError(
            f"rng device index {rng.device.index} does not match observation device index {device.index}."
        )


def shuffle_covariates_matched(
    obs: Observation,
    *,
    rng: torch.Generator,
    mode: ShuffleControlMode,
) -> Observation:
    """Return a copy of ``obs`` with matched cross-batch permutations destroying coupling.

    Modes:
        - ``"per_channel_independent"``: independently permutes every channel
          across batch rows, destroying all target-target and covariate-target
          coupling while preserving exact per-channel marginals and shapes.
        - ``"covariates_only_stratified"``: permutes non-target covariate
          channels strictly within matched ``(origin, channel_signature)``
          strata, preserving target-target coupling, target trajectories, and
          origin alignment while breaking covariate-target correspondence.
          Fails fast if the batch has no covariates or no stratum with size >= 2.
    """
    if not isinstance(obs, Observation):
        raise TypeError(
            f"shuffle_covariates_matched expects an Observation, got {type(obs).__name__}."
        )
    if mode not in SUPPORTED_SHUFFLE_CONTROL_MODES:
        raise ValueError(
            f"Unsupported shuffle_covariates_matched mode {mode!r}; "
            f"allowed={SUPPORTED_SHUFFLE_CONTROL_MODES}."
        )
    contract = obs.contract
    if contract is None:
        raise ValueError("shuffle_covariates_matched requires Observation.contract to be present.")
    signal = obs.x  # [B, C, L]
    if signal.ndim != 3:
        raise ValueError(
            f"shuffle_covariates_matched expects x with shape [B, C, L], got {tuple(signal.shape)}."
        )
    contract.validate_for_signal(signal, name="shuffle_covariates_matched")
    device = signal.device
    _validate_rng_device(rng, device)

    batch_size, channels, _ = signal.shape
    if batch_size < 2:
        raise ValueError(
            f"shuffle_covariates_matched requires batch_size >= 2, got {batch_size}."
        )

    out_x = signal.clone()  # [B, C, L]
    out_channel_mask = contract.channel_mask.clone()  # [B, C]
    out_target_mask = contract.target_mask.clone()  # [B, C]
    out_known_future = contract.known_future_mask.clone()  # [B, C]
    out_is_binary = contract.is_binary.clone()  # [B, C]
    out_obs_mask = contract.obs_mask.clone()  # [B, C, L]
    out_origin = contract.origin.clone()  # [B]
    out_cutoff = contract.future_cutoff.clone()  # [B, C]

    if mode == "per_channel_independent":
        for ch_idx in range(channels):
            perm = torch.randperm(batch_size, generator=rng, device=device)  # [B]
            out_x[:, ch_idx, :] = signal[:, ch_idx, :].index_select(0, perm)
            out_obs_mask[:, ch_idx, :] = contract.obs_mask[:, ch_idx, :].index_select(0, perm)
            out_channel_mask[:, ch_idx] = contract.channel_mask[:, ch_idx].index_select(0, perm)
            out_target_mask[:, ch_idx] = contract.target_mask[:, ch_idx].index_select(0, perm)
            out_known_future[:, ch_idx] = contract.known_future_mask[:, ch_idx].index_select(0, perm)
            out_is_binary[:, ch_idx] = contract.is_binary[:, ch_idx].index_select(0, perm)
            out_cutoff[:, ch_idx] = contract.future_cutoff[:, ch_idx].index_select(0, perm)
        control_meta = {
            "mode": mode,
            "num_shuffled_rows": batch_size,
            "num_strata": 1,
            "num_singleton_strata": 0,
        }
    else:
        is_cov = contract.channel_mask & ~contract.target_mask  # [B, C]
        if not bool(is_cov.any().item()):
            raise ValueError(
                "shuffle_covariates_matched(mode='covariates_only_stratified') requires "
                "at least one non-target covariate channel."
            )

        # Group batch rows by exact (origin, channel_mask, target_mask, known_future_mask, is_binary).
        origins_cpu = contract.origin.detach().cpu().tolist()
        ch_cpu = contract.channel_mask.detach().cpu().tolist()
        tgt_cpu = contract.target_mask.detach().cpu().tolist()
        kf_cpu = contract.known_future_mask.detach().cpu().tolist()
        bin_cpu = contract.is_binary.detach().cpu().tolist()

        strata: dict[tuple[object, ...], list[int]] = defaultdict(list)
        for row_idx in range(batch_size):
            sig = (
                int(origins_cpu[row_idx]),
                tuple(ch_cpu[row_idx]),
                tuple(tgt_cpu[row_idx]),
                tuple(kf_cpu[row_idx]),
                tuple(bin_cpu[row_idx]),
            )
            strata[sig].append(row_idx)

        num_shuffled_rows = 0
        num_singleton_strata = 0
        for row_list in strata.values():
            if len(row_list) < 2:
                num_singleton_strata += 1
                continue
            ref = row_list[0]
            cov_channels = [
                c_idx
                for c_idx in range(channels)
                if ch_cpu[ref][c_idx] and not tgt_cpu[ref][c_idx]
            ]
            if not cov_channels:
                continue
            idx_t = torch.tensor(row_list, device=device, dtype=torch.int64)  # [S]
            perm_local = torch.randperm(len(row_list), generator=rng, device=device)  # [S]
            src_idx = idx_t.index_select(0, perm_local)  # [S]
            cov_idx_t = torch.tensor(cov_channels, device=device, dtype=torch.int64)  # [C_cov]

            out_x[idx_t[:, None], cov_idx_t[None, :], :] = signal[
                src_idx[:, None], cov_idx_t[None, :], :
            ]
            out_obs_mask[idx_t[:, None], cov_idx_t[None, :], :] = contract.obs_mask[
                src_idx[:, None], cov_idx_t[None, :], :
            ]
            out_cutoff[idx_t[:, None], cov_idx_t[None, :]] = contract.future_cutoff[
                src_idx[:, None], cov_idx_t[None, :]
            ]
            num_shuffled_rows += len(row_list)

        if num_shuffled_rows == 0:
            raise ValueError(
                "shuffle_covariates_matched(mode='covariates_only_stratified') found no "
                "matched (origin, channel_signature) strata containing at least 2 rows with covariates."
            )

        control_meta = {
            "mode": mode,
            "num_shuffled_rows": num_shuffled_rows,
            "num_strata": len(strata),
            "num_singleton_strata": num_singleton_strata,
        }

    out_contract = ChannelContract(
        channel_mask=out_channel_mask,
        target_mask=out_target_mask,
        known_future_mask=out_known_future,
        is_binary=out_is_binary,
        obs_mask=out_obs_mask,
        origin=out_origin,
        future_cutoff=out_cutoff,
    )
    out_meta = {**obs.meta, "control": control_meta}
    return obs.with_updates(x=out_x, meta=out_meta, contract=out_contract)
