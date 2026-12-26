"""Matched permutation null controls for multivariate and covariate observations.

Lean: ``lean/Aiono/Sampling/Controls.lean``.
"""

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


def _derangement_perm_cpu(
    row_list: list[int],
    key_row: list[float],
    shift_u: float,
) -> list[tuple[int, int]]:
    """Build a fixed-point-free cyclic-shift derangement mapping ``(dst, src)`` on host.

    Uses ``1 <= shift <= size - 1`` over a sorted random-key order, decomposing
    into ``gcd(shift, size)`` cycles of equal length ``size / gcd(shift, size)``
    (a single 2-cycle when ``size == 2``).
    """
    size = len(row_list)
    order_local = sorted(range(size), key=key_row.__getitem__)
    shift = 1 + min(size - 2, int(shift_u * float(size - 1)))
    pairs: list[tuple[int, int]] = []
    for pos in range(size):
        dst = row_list[order_local[pos]]
        src = row_list[order_local[(pos + shift) % size]]
        pairs.append((dst, src))
    return pairs


def _extract_variate_permutation(
    obs: Observation,
    *,
    batch_size: int,
    channels: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(perm, inv_perm)`` if ``obs.meta`` came through one ``VariatePermutationView``."""
    meta = obs.meta
    entries: list[dict[str, object]] = []
    views = meta.get("views")
    if isinstance(views, list):
        entries = [
            entry
            for entry in views
            if isinstance(entry, dict) and entry.get("view") == "VariatePermutationView"
        ]
    elif meta.get("view") == "VariatePermutationView":
        entries = [meta]
    if not entries:
        proc_meta = meta.get("process")
        proc_canon = (
            isinstance(proc_meta, dict)
            and proc_meta.get("channel_coordinates") == "canonical"
        )
        if "channel_roles" in obs.y or proc_canon:
            raise ValueError(
                "Observation appears to have been permuted by VariatePermutationView "
                "(y['channel_roles'] or canonical process tag present), but permutation "
                "metadata ('perm'/'inv_perm') was lost by an intermediate view. "
                "Wrap views in ViewChain so permutation metadata is preserved."
            )
        return None
    if len(entries) > 1 or any(entry.get("stacked_permutation") is True for entry in entries):
        raise ValueError(
            "shuffle_covariates_matched cannot invert multiple stacked "
            "VariatePermutationView entries."
        )
    entry = entries[0]
    perm = entry.get("perm")
    inv_perm = entry.get("inv_perm")
    if not isinstance(perm, torch.Tensor) or not isinstance(inv_perm, torch.Tensor):
        raise ValueError(
            "VariatePermutationView metadata must provide int64 'perm' and 'inv_perm' tensors."
        )
    if (
        perm.shape != (batch_size, channels)
        or inv_perm.shape != (batch_size, channels)
        or perm.dtype != torch.int64
        or inv_perm.dtype != torch.int64
        or perm.device != device
        or inv_perm.device != device
    ):
        raise ValueError(
            "VariatePermutationView 'perm'/'inv_perm' tensors do not match observation "
            f"shape {(batch_size, channels)}, dtype int64, or device {device}."
        )
    expected = torch.arange(channels, device=device, dtype=torch.int64)[None, :].expand(
        batch_size, channels
    )
    sorted_p, _ = torch.sort(perm, dim=1)
    sorted_inv, _ = torch.sort(inv_perm, dim=1)
    if bool(torch.any((sorted_p != expected) | (sorted_inv != expected)).item()):
        raise ValueError(
            "VariatePermutationView 'perm' and 'inv_perm' must each be valid permutations "
            f"of 0..{channels - 1}."
        )
    if bool(torch.any(torch.gather(perm, dim=1, index=inv_perm) != expected).item()):
        raise ValueError(
            "VariatePermutationView 'perm' and 'inv_perm' are not mutual inverses."
        )
    return perm, inv_perm


def shuffle_covariates_matched(
    obs: Observation,
    *,
    rng: torch.Generator,
    mode: ShuffleControlMode,
    min_shuffled_fraction: float = 0.0,
) -> Observation:
    """Return a copy of ``obs`` with matched cross-batch permutations destroying coupling.

    Modes:
        - ``"per_channel_independent"``: independently permutes every channel
          across batch rows within matched ``origin`` strata (full batch when
          all rows share one ``origin``), using fixed-point-free derangements
          so cutoffs and post-origin errors never cross ``origin`` boundaries.
        - ``"covariates_only_stratified"``: permutes non-target covariate
          channels via fixed-point-free derangements strictly within matched
          ``(origin, channel_signature)`` strata, preserving target-target
          coupling, target trajectories, and origin alignment while breaking
          covariate-target correspondence. Fails fast if the batch has no
          covariates, no stratum with size >= 2, or displaced fraction falls
          below ``min_shuffled_fraction``.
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
    if not (0.0 <= float(min_shuffled_fraction) <= 1.0):
        raise ValueError(
            f"min_shuffled_fraction must lie in [0, 1], got {min_shuffled_fraction}."
        )
    raw_contract = obs.contract
    if raw_contract is None:
        raise ValueError("shuffle_covariates_matched requires Observation.contract to be present.")
    raw_signal = obs.x  # [B, C, L]
    if raw_signal.ndim != 3:
        raise ValueError(
            f"shuffle_covariates_matched expects x with shape [B, C, L], got {tuple(raw_signal.shape)}."
        )
    raw_contract.validate_for_signal(raw_signal, name="shuffle_covariates_matched")
    device = raw_signal.device
    _validate_rng_device(rng, device)

    batch_size, channels, seq_len = raw_signal.shape
    if batch_size < 2:
        raise ValueError(
            f"shuffle_covariates_matched requires batch_size >= 2, got {batch_size}."
        )

    perm_pair = _extract_variate_permutation(
        obs, batch_size=batch_size, channels=channels, device=device
    )
    if perm_pair is not None:
        view_perm, view_inv_perm = perm_pair
        inv_3d = view_inv_perm[:, :, None].expand(batch_size, channels, seq_len)  # [B, C, L]
        signal = torch.gather(raw_signal, dim=1, index=inv_3d)  # [B, C, L]
        contract = raw_contract.permute_channels(view_inv_perm)
    else:
        view_perm = None
        signal = raw_signal
        contract = raw_contract

    origins_cpu = contract.origin.detach().cpu().tolist()
    out_origin = contract.origin.clone()  # [B]

    if mode == "per_channel_independent":
        origin_strata: dict[int, list[int]] = defaultdict(list)
        for row_idx, orig_val in enumerate(origins_cpu):
            origin_strata[int(orig_val)].append(row_idx)

        multi_strata = [rows for rows in origin_strata.values() if len(rows) >= 2]
        if not multi_strata:
            raise ValueError(
                "shuffle_covariates_matched(mode='per_channel_independent') found no "
                "origin-matched strata with at least 2 rows."
            )
        singleton_strata = len(origin_strata) - len(multi_strata)
        displaced_rows = sum(len(rows) for rows in multi_strata)
        shuffled_fraction = displaced_rows / float(batch_size)
        if shuffled_fraction < float(min_shuffled_fraction):
            raise ValueError(
                f"shuffle_covariates_matched shuffled_fraction={shuffled_fraction:.3f} "
                f"< min_shuffled_fraction={min_shuffled_fraction:.3f}."
            )

        # Single batched GPU RNG draw + single host-to-device permutation upload (no per-stratum syncs).
        keys_cpu = torch.rand((channels, batch_size), generator=rng, device=device).detach().cpu().tolist()
        shifts_cpu = (
            torch.rand((channels, len(multi_strata)), generator=rng, device=device)
            .detach()
            .cpu()
            .tolist()
        )
        src_table: list[list[int]] = [list(range(batch_size)) for _ in range(channels)]
        for ch_idx in range(channels):
            ch_keys = keys_cpu[ch_idx]
            ch_src = src_table[ch_idx]
            for s_idx, row_list in enumerate(multi_strata):
                key_row = [ch_keys[r] for r in row_list]
                for dst, src in _derangement_perm_cpu(row_list, key_row, shifts_cpu[ch_idx][s_idx]):
                    ch_src[dst] = src

        src_idx_t = torch.tensor(src_table, dtype=torch.int64, device=device)  # [C, B]
        gather_bc = src_idx_t.transpose(0, 1)  # [B, C]
        gather_bcl = gather_bc[:, :, None].expand(batch_size, channels, seq_len)  # [B, C, L]
        out_x = torch.gather(signal, dim=0, index=gather_bcl)  # [B, C, L]
        out_obs_mask = torch.gather(contract.obs_mask, dim=0, index=gather_bcl)  # [B, C, L]
        out_channel_mask = torch.gather(contract.channel_mask, dim=0, index=gather_bc)  # [B, C]
        out_target_mask = torch.gather(contract.target_mask, dim=0, index=gather_bc)  # [B, C]
        out_known_future = torch.gather(contract.known_future_mask, dim=0, index=gather_bc)  # [B, C]
        out_is_binary = torch.gather(contract.is_binary, dim=0, index=gather_bc)  # [B, C]
        out_is_categorical = torch.gather(
            contract.is_categorical, dim=0, index=gather_bc
        )  # [B, C]
        out_cutoff = torch.gather(contract.future_cutoff, dim=0, index=gather_bc)  # [B, C]

        control_meta = {
            "mode": mode,
            "num_shuffled_rows": displaced_rows,
            "num_unchanged_rows": batch_size - displaced_rows,
            "shuffled_fraction": shuffled_fraction,
            "num_strata": len(origin_strata),
            "num_singleton_strata": singleton_strata,
            "origin_stratified": True,
            "unpermuted_for_shuffle": view_perm is not None,
        }
    else:
        is_cov = contract.channel_mask & ~contract.target_mask  # [B, C]
        if not bool(is_cov.any().item()):
            raise ValueError(
                "shuffle_covariates_matched(mode='covariates_only_stratified') requires "
                "at least one non-target covariate channel."
            )

        ch_cpu = contract.channel_mask.detach().cpu().tolist()
        tgt_cpu = contract.target_mask.detach().cpu().tolist()
        kf_cpu = contract.known_future_mask.detach().cpu().tolist()
        bin_cpu = contract.is_binary.detach().cpu().tolist()
        assert contract.is_categorical is not None
        cat_cpu = contract.is_categorical.detach().cpu().tolist()

        strata: dict[tuple[object, ...], list[int]] = defaultdict(list)
        for row_idx in range(batch_size):
            sig = (
                int(origins_cpu[row_idx]),
                tuple(ch_cpu[row_idx]),
                tuple(tgt_cpu[row_idx]),
                tuple(kf_cpu[row_idx]),
                tuple(bin_cpu[row_idx]),
                tuple(cat_cpu[row_idx]),
            )
            strata[sig].append(row_idx)

        eligible_strata: list[tuple[list[int], list[int]]] = []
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
            if cov_channels:
                eligible_strata.append((row_list, cov_channels))

        displaced_rows = sum(len(rows) for rows, _ in eligible_strata)
        if displaced_rows == 0:
            raise ValueError(
                "shuffle_covariates_matched(mode='covariates_only_stratified') found no "
                "matched (origin, channel_signature) strata containing at least 2 rows with covariates."
            )
        shuffled_fraction = displaced_rows / float(batch_size)
        if shuffled_fraction < float(min_shuffled_fraction):
            raise ValueError(
                f"shuffle_covariates_matched shuffled_fraction={shuffled_fraction:.3f} "
                f"< min_shuffled_fraction={min_shuffled_fraction:.3f}."
            )

        keys_cpu = torch.rand((batch_size,), generator=rng, device=device).detach().cpu().tolist()
        shifts_cpu = (
            torch.rand((len(eligible_strata),), generator=rng, device=device)
            .detach()
            .cpu()
            .tolist()
        )
        src_table = [list(range(batch_size)) for _ in range(channels)]
        for s_idx, (row_list, cov_channels) in enumerate(eligible_strata):
            key_row = [keys_cpu[r] for r in row_list]
            pairs = _derangement_perm_cpu(row_list, key_row, shifts_cpu[s_idx])
            for c_idx in cov_channels:
                ch_src = src_table[c_idx]
                for dst, src in pairs:
                    ch_src[dst] = src

        src_idx_t = torch.tensor(src_table, dtype=torch.int64, device=device)  # [C, B]
        gather_bc = src_idx_t.transpose(0, 1)  # [B, C]
        gather_bcl = gather_bc[:, :, None].expand(batch_size, channels, seq_len)  # [B, C, L]
        out_x = torch.gather(signal, dim=0, index=gather_bcl)  # [B, C, L]
        out_obs_mask = torch.gather(contract.obs_mask, dim=0, index=gather_bcl)  # [B, C, L]
        out_cutoff = torch.gather(contract.future_cutoff, dim=0, index=gather_bc)  # [B, C]
        out_channel_mask = contract.channel_mask.clone()
        out_target_mask = contract.target_mask.clone()
        out_known_future = contract.known_future_mask.clone()
        out_is_binary = contract.is_binary.clone()
        out_is_categorical = contract.is_categorical.clone()

        control_meta = {
            "mode": mode,
            "num_shuffled_rows": displaced_rows,
            "num_unchanged_rows": batch_size - displaced_rows,
            "shuffled_fraction": shuffled_fraction,
            "num_strata": len(strata),
            "num_singleton_strata": num_singleton_strata,
            "origin_stratified": True,
            "unpermuted_for_shuffle": view_perm is not None,
        }

    out_contract = ChannelContract(
        channel_mask=out_channel_mask,
        target_mask=out_target_mask,
        known_future_mask=out_known_future,
        is_binary=out_is_binary,
        obs_mask=out_obs_mask,
        origin=out_origin,
        future_cutoff=out_cutoff,
        is_categorical=out_is_categorical,
    )
    if view_perm is not None:
        perm_3d = view_perm[:, :, None].expand(batch_size, channels, seq_len)  # [B, C, L]
        out_x = torch.gather(out_x, dim=1, index=perm_3d)  # [B, C, L]
        out_contract = out_contract.permute_channels(view_perm)
    out_meta = {**obs.meta, "control": control_meta}
    return obs.with_updates(x=out_x, meta=out_meta, contract=out_contract)
