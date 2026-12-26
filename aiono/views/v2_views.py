"""Phase 6C (Wave P1-C) observation, missingness, link, and causal augmentation views.

All views follow the Phase 0 ``ChannelContract`` & streaming firewall contracts:
- reject ``EventStreamView`` inputs and ``LatentState`` inputs consistently;
- call ``views_propagate_firewall_meta`` on every return path (including
  disabled/no-op configurations);
- preserve ``~obs_mask`` entries and respect ``is_binary`` / ``is_categorical``
  exemptions;
- set ``preserve_alignment=True`` strictly for order-preserving masking views,
  and mint fresh ``alignment_token`` UUIDs whenever values are transformed,
  channels are dropped, or timestamps are resampled/filtered.

Lean: ``lean/Aiono/Causal/{Interventions,ContractPropagation}.lean``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any, Literal

import torch
import torch.nn.functional as F

from ..core.rng import rng_make_generator
from ..core.types import ChannelContract, LatentState, Observation
from ..core.utils import utils_extract_process_meta, utils_invalidate_oracle_meta
from ..processes._scan import _autocast_device_type, blelloch_affine_scan
from ..processes._tier1_common import sample_uniform_range, validate_range, validate_unique_names
from ._signal import views_propagate_firewall_meta
from .artifacts import _check_input_firewall
from .base import View


def _extract_dense_observation(
    input_state: LatentState | Observation,
    *,
    name: str,
) -> tuple[torch.Tensor, ChannelContract | None, dict[str, Any], bool]:
    if isinstance(input_state, LatentState):
        raise TypeError(f"{name} expects an Observation, got LatentState.")
    if not isinstance(input_state, Observation):
        raise TypeError(f"{name} expects an Observation, got {type(input_state).__name__}.")
    contract_dropped = _check_input_firewall(input_state.meta, name=name)
    process_meta = utils_extract_process_meta(input_state.meta)
    signal = input_state.x
    if signal.ndim != 3:
        raise ValueError(
            f"{name} expects x with shape [B, C, L], got {tuple(signal.shape)}."
        )
    contract = input_state.contract
    if contract is not None:
        contract.validate_for_signal(signal, name=name)
    return signal, contract, process_meta, contract_dropped


def _strip_calendar_timeline_recursive(node_meta: dict[str, Any]) -> dict[str, Any]:
    """Return a deep-copied metadata dict with all ``calendar_timeline`` entries removed."""
    cleaned = copy.deepcopy(node_meta)

    def _visit(obj: dict[str, Any]) -> None:
        obj.pop("calendar_timeline", None)
        packed = obj.get("packed_mixtures")
        if isinstance(packed, dict):
            for entry in packed.values():
                if not isinstance(entry, dict):
                    continue
                fam_meta = entry.get("family_meta")
                if isinstance(fam_meta, dict):
                    for payload in fam_meta.values():
                        if isinstance(payload, dict):
                            _visit(payload)

    _visit(cleaned)
    return cleaned


class LeadingHistoryPadView(View):
    """Mask a random leading history prefix ``[0, pad_len[b])`` per row.

    Bounds ``pad_len[b]`` so at least ``min_history_len`` steps remain before
    ``origin[b]`` (and when ``require_observed=True``, at least
    ``min_history_len`` valid observed steps remain on every active channel
    whenever available). Because ``require_observed=True`` (with
    ``min_history_len > 0``) computes suffix observation counts across the full
    history ``[0, origin)``, it sets ``firewall_has_origin_fitted_transform = True``
    so strict streaming rejects future-dependent padding; ``require_observed=False``
    uses only RNG draws independent of observations and remains streaming-compatible.
    ``preserve_alignment=True``.
    """

    def __init__(
        self,
        *,
        pad_prob: float = 0.0,
        max_pad_frac: float = 0.5,
        min_history_len: int = 8,
        fill_mode: Literal["nan", "zero"] = "nan",
        require_observed: bool = True,
    ) -> None:
        super().__init__()
        if not (0.0 <= float(pad_prob) <= 1.0):
            raise ValueError(f"pad_prob must lie in [0, 1], got {pad_prob}.")
        if not (0.0 <= float(max_pad_frac) <= 1.0):
            raise ValueError(f"max_pad_frac must lie in [0, 1], got {max_pad_frac}.")
        if isinstance(min_history_len, bool) or not isinstance(min_history_len, int) or min_history_len < 0:
            raise ValueError(f"min_history_len must be a non-negative int, got {min_history_len!r}.")
        if fill_mode not in ("nan", "zero"):
            raise ValueError(f"fill_mode must be 'nan' or 'zero', got {fill_mode!r}.")
        if not isinstance(require_observed, bool):
            raise TypeError(
                f"require_observed must be a bool, got {type(require_observed).__name__}."
            )
        self.pad_prob = float(pad_prob)
        self.max_pad_frac = float(max_pad_frac)
        self.min_history_len = min_history_len
        self.fill_mode = fill_mode
        self.require_observed = require_observed

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        signal, contract, process_meta, contract_dropped = _extract_dense_observation(
            input_state, name="LeadingHistoryPadView"
        )
        if contract is None:
            raise ValueError("LeadingHistoryPadView requires a ChannelContract.")
        if self.fill_mode == "nan" and not signal.is_floating_point():
            raise ValueError(
                "LeadingHistoryPadView(fill_mode='nan') requires floating-point x, "
                f"got {signal.dtype}."
            )
        batch_size, _, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        time_idx = torch.arange(seq_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, L]
        origin = contract.origin  # [B]
        frac_bound = torch.floor(origin.to(dtype=torch.float32) * self.max_pad_frac).to(
            dtype=torch.int64
        )
        pos_bound = (origin - self.min_history_len).clamp(min=0)
        max_pad = torch.minimum(frac_bound, pos_bound)  # [B]

        if self.require_observed and self.min_history_len > 0 and seq_len > 0:
            eff_hist_end = torch.minimum(origin[:, None], contract.future_cutoff)  # [B, C]
            in_hist = time_idx < eff_hist_end[:, :, None]  # [B, C, L]
            valid_hist = (
                contract.obs_mask
                & contract.channel_mask[:, :, None]
                & in_hist
                & torch.isfinite(signal)
            )  # [B, C, L]
            suffix_obs = torch.flip(
                torch.cumsum(torch.flip(valid_hist.to(dtype=torch.int64), dims=(-1,)), dim=-1),
                dims=(-1,),
            )  # [B, C, L]
            ch_ok = ~contract.channel_mask[:, :, None] | (suffix_obs >= self.min_history_len)
            row_ok = ch_ok.all(dim=1) & (torch.arange(seq_len, device=device)[None, :] <= max_pad[:, None])
            # Pick largest index t where row_ok[b, t] is True (0 if none).
            t_scores = torch.where(
                row_ok,
                torch.arange(seq_len, device=device, dtype=torch.int64)[None, :],
                torch.full((batch_size, seq_len), -1, device=device, dtype=torch.int64),
            )
            max_pad = t_scores.amax(dim=1).clamp(min=0)

        apply_pad = torch.rand((batch_size,), generator=generator, device=device) < self.pad_prob
        u_pad = torch.rand((batch_size,), generator=generator, device=device)
        raw_pad = torch.floor(u_pad * (max_pad + 1).to(dtype=torch.float32)).to(dtype=torch.int64)
        pad_len = torch.where(apply_pad, torch.minimum(raw_pad, max_pad), torch.zeros_like(max_pad))  # [B]

        pad_mask = time_idx < pad_len[:, None, None]  # [B, 1, L]
        fill_mask = pad_mask & contract.channel_mask[:, :, None] & contract.obs_mask
        fill_val = (
            torch.full_like(signal, float("nan"))
            if self.fill_mode == "nan"
            else torch.zeros_like(signal)
        )
        out_x = torch.where(fill_mask, fill_val, signal)
        out_obs = contract.obs_mask & ~pad_mask
        out_contract = contract.replace(obs_mask=out_obs)

        meta: dict[str, Any] = {
            "view": "LeadingHistoryPadView",
            "seed": seed,
            "fill_mode": self.fill_mode,
            "min_history_len": self.min_history_len,
            "require_observed": self.require_observed,
            "samples": {"pad_len": pad_len},
            "process": process_meta,
        }
        if self.require_observed and self.min_history_len > 0:
            meta["firewall_has_origin_fitted_transform"] = True
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=out_x,
            meta=meta,
            contract=out_contract,
            preserve_alignment=True,
        )


class CovariateDropoutView(View):
    """Drop all or individual non-target covariates while never dropping active targets.

    Zeros dropped ``x`` slots, clears ``channel_mask``, ``obs_mask``,
    ``known_future_mask``, ``is_binary``, ``is_categorical``, and
    ``future_cutoff``, updates a copy of ``y['channel_roles']`` /
    ``y['covariate_roles']`` (setting dropped slots to ``-1``), invalidates
    oracle metadata, and mints a fresh ``alignment_token``.
    """

    def __init__(
        self,
        *,
        p_drop_all: float = 0.0,
        p_drop_channel: float = 0.0,
    ) -> None:
        super().__init__()
        if not (0.0 <= float(p_drop_all) <= 1.0):
            raise ValueError(f"p_drop_all must lie in [0, 1], got {p_drop_all}.")
        if not (0.0 <= float(p_drop_channel) <= 1.0):
            raise ValueError(f"p_drop_channel must lie in [0, 1], got {p_drop_channel}.")
        self.p_drop_all = float(p_drop_all)
        self.p_drop_channel = float(p_drop_channel)

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        signal, contract, process_meta, contract_dropped = _extract_dense_observation(
            input_state, name="CovariateDropoutView"
        )
        if contract is None:
            raise ValueError("CovariateDropoutView requires a ChannelContract.")
        batch_size, channels, _ = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        droppable = contract.channel_mask & ~contract.target_mask  # [B, C]
        drop_all = torch.rand((batch_size,), generator=generator, device=device) < self.p_drop_all
        drop_ind = torch.rand((batch_size, channels), generator=generator, device=device) < self.p_drop_channel
        drop_ch = (drop_all[:, None] | drop_ind) & droppable  # [B, C]
        keep_mask = contract.channel_mask & ~drop_ch  # [B, C]

        out_x = torch.where(drop_ch[:, :, None], torch.zeros_like(signal), signal)
        assert contract.is_categorical is not None
        out_contract = ChannelContract._construct_unchecked(
            channel_mask=keep_mask,
            target_mask=contract.target_mask & keep_mask,
            known_future_mask=contract.known_future_mask & keep_mask,
            is_binary=contract.is_binary & keep_mask,
            obs_mask=contract.obs_mask & keep_mask[:, :, None],
            origin=contract.origin,
            future_cutoff=torch.where(
                keep_mask, contract.future_cutoff, torch.zeros_like(contract.future_cutoff)
            ),
            is_categorical=contract.is_categorical & keep_mask,
        )

        y_out = dict(input_state.y)
        if "channel_roles" in y_out:
            roles = y_out["channel_roles"]
            if isinstance(roles, torch.Tensor) and roles.shape == (batch_size, channels):
                y_out["channel_roles"] = torch.where(
                    drop_ch.to(device=roles.device),
                    torch.full_like(roles, -1),
                    roles,
                )
        if "channel_root_family" in y_out:
            root_fam = y_out["channel_root_family"]
            if (
                isinstance(root_fam, torch.Tensor)
                and root_fam.ndim == 2
                and root_fam.shape[0] == batch_size
                and 0 < root_fam.shape[1] <= channels
            ):
                rf_w = int(root_fam.shape[1])
                y_out["channel_root_family"] = torch.where(
                    drop_ch[:, :rf_w].to(device=root_fam.device),
                    torch.full_like(root_fam, -1),
                    root_fam,
                )
        if "covariate_roles" in y_out:
            cov_roles = y_out["covariate_roles"]
            if isinstance(cov_roles, torch.Tensor) and cov_roles.ndim == 2 and cov_roles.shape[0] == batch_size:
                num_cov = int(cov_roles.shape[1])
                roles_meta = process_meta.get("covariate_roles")
                num_tgt_raw = roles_meta.get("num_targets") if isinstance(roles_meta, dict) else None
                cov_start = (
                    num_tgt_raw
                    if (isinstance(num_tgt_raw, int) and not isinstance(num_tgt_raw, bool))
                    else (channels - num_cov)
                )
                if 0 <= cov_start and cov_start + num_cov <= channels:
                    dropped_cov = drop_ch[:, cov_start : cov_start + num_cov].to(
                        device=cov_roles.device
                    )
                    y_out["covariate_roles"] = torch.where(
                        dropped_cov, torch.full_like(cov_roles, -1), cov_roles
                    )

        updated_process_meta = dict(process_meta)
        invalidated = utils_invalidate_oracle_meta(
            updated_process_meta, reason="CovariateDropoutView"
        )
        meta: dict[str, Any] = {
            "view": "CovariateDropoutView",
            "seed": seed,
            "p_drop_all": self.p_drop_all,
            "p_drop_channel": self.p_drop_channel,
            "samples": {"dropped_mask": drop_ch, "drop_all": drop_all},
            "process": updated_process_meta,
        }
        if invalidated:
            meta["oracle_valid"] = False
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=out_x,
            y=y_out,
            meta=meta,
            contract=out_contract,
            preserve_alignment=False,
        )


class PatchMaskingView(View):
    """Mask complete ``patch_size`` blocks anchored relative to ``origin[b]``.

    Anchors patches at ``origin[b]`` so masked blocks align exactly with
    ``GroupedForecastBatch.to_patches(patch_size)`` whenever
    ``horizon % patch_size == 0``. Only newly masked observed
    positions are filled (pre-existing ``~obs_mask`` values remain untouched).

    Note:
        ``scope="all"`` may mask future steps and therefore reduces future
        supervision when extracting targets from the post-mask observation.
    """

    def __init__(
        self,
        *,
        mask_prob: float = 0.0,
        patch_size: int = 32,
        scope: Literal["history", "all"] = "history",
        fill_mode: Literal["nan", "zero"] = "nan",
    ) -> None:
        super().__init__()
        if not (0.0 <= float(mask_prob) <= 1.0):
            raise ValueError(f"mask_prob must lie in [0, 1], got {mask_prob}.")
        if isinstance(patch_size, bool) or not isinstance(patch_size, int) or patch_size < 1:
            raise ValueError(f"patch_size must be a positive int, got {patch_size!r}.")
        if scope not in ("history", "all"):
            raise ValueError(f"scope must be 'history' or 'all', got {scope!r}.")
        if fill_mode not in ("nan", "zero"):
            raise ValueError(f"fill_mode must be 'nan' or 'zero', got {fill_mode!r}.")
        self.mask_prob = float(mask_prob)
        self.patch_size = patch_size
        self.scope = scope
        self.fill_mode = fill_mode

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        signal, contract, process_meta, contract_dropped = _extract_dense_observation(
            input_state, name="PatchMaskingView"
        )
        if contract is None:
            raise ValueError("PatchMaskingView requires a ChannelContract.")
        if self.fill_mode == "nan" and not signal.is_floating_point():
            raise ValueError(
                f"PatchMaskingView(fill_mode='nan') requires floating-point x, got {signal.dtype}."
            )
        batch_size, channels, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        ps = self.patch_size
        time_idx = torch.arange(seq_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, L]
        origin = contract.origin[:, None, None]  # [B, 1, 1]
        pid = torch.div(time_idx - origin, ps, rounding_mode="floor")  # [B, 1, L]
        patch_start = origin + pid * ps
        patch_end = patch_start + ps

        if self.scope == "history":
            complete = (patch_start >= 0) & (patch_end <= origin)  # [B, 1, L]
        else:
            complete = (patch_start >= 0) & (patch_end <= seq_len)  # [B, 1, L]

        min_pid = -math.ceil(seq_len / ps)
        max_pid = math.ceil(seq_len / ps)
        num_buckets = max_pid - min_pid + 2
        bucket_idx = (pid - min_pid).clamp(0, num_buckets - 1).expand(batch_size, channels, seq_len)
        bucket_draw = torch.rand(
            (batch_size, channels, num_buckets), generator=generator, device=device
        ) < self.mask_prob
        patch_hit = torch.gather(bucket_draw, dim=-1, index=bucket_idx)  # [B, C, L]
        newly_masked = (
            patch_hit & complete & contract.channel_mask[:, :, None] & contract.obs_mask
        )  # [B, C, L]

        fill_val = (
            torch.full_like(signal, float("nan"))
            if self.fill_mode == "nan"
            else torch.zeros_like(signal)
        )
        out_x = torch.where(newly_masked, fill_val, signal)
        out_contract = contract.replace(obs_mask=contract.obs_mask & ~newly_masked)

        meta: dict[str, Any] = {
            "view": "PatchMaskingView",
            "seed": seed,
            "patch_size": self.patch_size,
            "scope": self.scope,
            "fill_mode": self.fill_mode,
            "mask_prob": self.mask_prob,
            "samples": {"masked_count": newly_masked.sum(dim=(1, 2))},
            "process": process_meta,
        }
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=out_x,
            meta=meta,
            contract=out_contract,
            preserve_alignment=True,
        )


class ObservationLinkView(View):
    """Strictly pointwise causal observation link transforms with bit-exact count replay.

    Applies enabled transforms in exact order:
    ``boxcox -> mult_noise -> unit_scale -> count_obs``
    (keeping count outputs exact integers when ``count_obs`` fires).

    Count sampling uses **fixed-coordinate** ``Uniform(0, 1)`` draws (clamped to
    ``[0, 1 - 1e-12]``) plus vectorized truncated Poisson inverse-CDF
    (``eff_rate`` clamped to ``[1e-4, max_rate]``, truncated at
    ``k_max = int(max_rate + 12 * sqrt(max_rate)) + 16``) and signal-independent
    Gamma overdispersion for Negative Binomial, guaranteeing 100% bit-exact
    causality across multiple rows and channels on both CPU and CUDA.
    Skips ``is_binary | is_categorical`` channels and preserves ``~obs_mask``.

    Lean: ``lean/Aiono/Causal/ContractPropagation.lean`` (``boxCoxInv_pos``,
    ``boxCoxInv_strictMonoOn``, ``boxCoxInv_boxCoxFwd``, ``boxCoxFwd_boxCoxInv``,
    ``boxCoxInv_tendsto_exp``, ``boxCoxInvClamped_monotone``).
    """

    def __init__(
        self,
        *,
        boxcox_prob: float = 0.0,
        boxcox_lambda_range: tuple[float, float] = (0.0, 0.7),
        mult_noise_prob: float = 0.0,
        mult_noise_sigma_range: tuple[float, float] = (0.05, 0.35),
        unit_scale_prob: float = 0.0,
        unit_scale_log10_range: tuple[float, float] = (-2.0, 2.0),
        count_obs_prob: float = 0.0,
        count_scale_range: tuple[float, float] = (0.5, 2.5),
        count_bias_range: tuple[float, float] = (-0.5, 1.5),
        negbin_prob: float = 0.5,
        negbin_alpha_range: tuple[float, float] = (0.05, 0.8),
        max_rate: float = 64.0,
    ) -> None:
        super().__init__()
        for name, val in (
            ("boxcox_prob", boxcox_prob),
            ("mult_noise_prob", mult_noise_prob),
            ("unit_scale_prob", unit_scale_prob),
            ("count_obs_prob", count_obs_prob),
            ("negbin_prob", negbin_prob),
        ):
            if not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"{name} must lie in [0, 1], got {val}.")
        bc_lo, bc_hi = validate_range(boxcox_lambda_range, name="boxcox_lambda_range", positive=False)
        if bc_lo < 0.0:
            raise ValueError(f"boxcox_lambda_range low must be >= 0.0, got {bc_lo}.")
        if float(max_rate) <= 0.0 or float(max_rate) > 700.0 or not math.isfinite(float(max_rate)):
            raise ValueError(
                f"max_rate must be finite in (0, 700] to prevent float64 exp(-rate) underflow, got {max_rate}."
            )
        self.boxcox_prob = float(boxcox_prob)
        self.boxcox_lambda_range = (bc_lo, bc_hi)
        self.mult_noise_prob = float(mult_noise_prob)
        self.mult_noise_sigma_range = validate_range(
            mult_noise_sigma_range, name="mult_noise_sigma_range", positive=True
        )
        self.unit_scale_prob = float(unit_scale_prob)
        self.unit_scale_log10_range = validate_range(
            unit_scale_log10_range, name="unit_scale_log10_range", positive=False
        )
        self.count_obs_prob = float(count_obs_prob)
        self.count_scale_range = validate_range(
            count_scale_range, name="count_scale_range", positive=True
        )
        self.count_bias_range = validate_range(
            count_bias_range, name="count_bias_range", positive=False
        )
        self.negbin_prob = float(negbin_prob)
        self.negbin_alpha_range = validate_range(
            negbin_alpha_range, name="negbin_alpha_range", positive=True
        )
        self.max_rate = float(max_rate)

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        signal, contract, process_meta, contract_dropped = _extract_dense_observation(
            input_state, name="ObservationLinkView"
        )
        batch_size, channels, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        out_dtype = signal.dtype if signal.is_floating_point() else torch.float32
        max_log = min(20.0, math.log(torch.finfo(out_dtype).max) - 2.0)

        if contract is not None:
            assert contract.is_categorical is not None
            eligible = (
                contract.channel_mask & ~contract.is_binary & ~contract.is_categorical
            )  # [B, C]
            obs_mask = contract.obs_mask  # [B, C, L]
        else:
            eligible = torch.ones((batch_size, channels), dtype=torch.bool, device=device)
            obs_mask = torch.ones((batch_size, channels, seq_len), dtype=torch.bool, device=device)

        shape_bc = (batch_size, channels)
        shape_bcl = (batch_size, channels, seq_len)

        with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
            work_dtype = torch.float64 if signal.dtype == torch.float64 else torch.float32
            work = signal.to(dtype=work_dtype)
            valid_pt = obs_mask & eligible[:, :, None] & torch.isfinite(work)
            cur = torch.where(valid_pt, work, torch.zeros_like(work))  # [B, C, L]
            any_applied = torch.zeros(shape_bc, dtype=torch.bool, device=device)

            # 1. Inverse Box-Cox
            bc_on = (
                (torch.rand(shape_bc, generator=generator, device=device) < self.boxcox_prob)
                & eligible
                if self.boxcox_prob > 0.0
                else torch.zeros(shape_bc, dtype=torch.bool, device=device)
            )
            if self.boxcox_prob > 0.0:
                lam = sample_uniform_range(
                    self.boxcox_lambda_range, shape_bc, rng=generator, device=device
                ).to(dtype=work_dtype)[:, :, None]  # [B, C, 1]
                is_zero_lam = lam < 1e-4
                safe_lam = torch.where(is_zero_lam, torch.ones_like(lam), lam)
                arg = (safe_lam * cur).clamp(min=-1.0 + 1e-4)
                log_x_pos = (torch.log1p(arg) / safe_lam).clamp(-max_log, max_log)
                log_x_zero = cur.clamp(-max_log, max_log)
                bc_val = torch.exp(torch.where(is_zero_lam, log_x_zero, log_x_pos))
                cur = torch.where(bc_on[:, :, None], bc_val, cur)
                any_applied = any_applied | bc_on

            # 2. Mean-preserving multiplicative log-normal noise
            mn_on = (
                (torch.rand(shape_bc, generator=generator, device=device) < self.mult_noise_prob)
                & eligible
                if self.mult_noise_prob > 0.0
                else torch.zeros(shape_bc, dtype=torch.bool, device=device)
            )
            if self.mult_noise_prob > 0.0:
                sigma = sample_uniform_range(
                    self.mult_noise_sigma_range, shape_bc, rng=generator, device=device
                ).to(dtype=work_dtype)[:, :, None]
                eps = torch.randn(shape_bcl, generator=generator, device=device).to(dtype=work_dtype)
                mult = torch.exp((sigma * eps - 0.5 * sigma * sigma).clamp(-10.0, 10.0))
                cur = torch.where(mn_on[:, :, None], cur * mult, cur)
                any_applied = any_applied | mn_on

            # 3. Log-uniform unit scaling (10^u)
            us_on = (
                (torch.rand(shape_bc, generator=generator, device=device) < self.unit_scale_prob)
                & eligible
                if self.unit_scale_prob > 0.0
                else torch.zeros(shape_bc, dtype=torch.bool, device=device)
            )
            if self.unit_scale_prob > 0.0:
                max_log10 = math.log10(torch.finfo(work_dtype).max) - 2.0
                log10_u = sample_uniform_range(
                    self.unit_scale_log10_range, shape_bc, rng=generator, device=device
                ).to(dtype=work_dtype)[:, :, None].clamp(-max_log10, max_log10)
                scale_u = torch.pow(10.0, log10_u)
                cur = torch.where(us_on[:, :, None], cur * scale_u, cur)
                any_applied = any_applied | us_on

            # 4. Bit-exact causal Poisson / NegBin count observation (fixed-coord inverse-CDF)
            cnt_on = (
                (torch.rand(shape_bc, generator=generator, device=device) < self.count_obs_prob)
                & eligible
                if self.count_obs_prob > 0.0
                else torch.zeros(shape_bc, dtype=torch.bool, device=device)
            )
            if self.count_obs_prob > 0.0:
                c_scale = sample_uniform_range(
                    self.count_scale_range, shape_bc, rng=generator, device=device
                )[:, :, None]
                c_bias = sample_uniform_range(
                    self.count_bias_range, shape_bc, rng=generator, device=device
                )[:, :, None]
                rate = F.softplus(c_scale * cur + c_bias).clamp(min=1e-4, max=self.max_rate)

                use_nb = (
                    (torch.rand(shape_bc, generator=generator, device=device) < self.negbin_prob)
                    & cnt_on
                )  # [B, C]
                alpha = sample_uniform_range(
                    self.negbin_alpha_range, shape_bc, rng=generator, device=device
                )  # [B, C]
                alpha_safe = torch.where(use_nb, alpha, torch.ones_like(alpha)).clamp(min=1e-4)
                # Signal-independent Gamma multiplier preserves strict RNG causality.
                conc = (1.0 / alpha_safe)[:, :, None].expand(shape_bcl).contiguous()
                gamma_mult = torch._standard_gamma(conc, generator=generator) * alpha_safe[:, :, None]
                eff_rate = torch.where(
                    use_nb[:, :, None] & (alpha[:, :, None] > 1e-4),
                    (rate * gamma_mult).clamp(min=1e-4, max=self.max_rate),
                    rate,
                )

                # Fixed-coordinate Uniform(0, 1) + vectorized exact Poisson inverse-CDF in float64.
                u_f64 = torch.rand(
                    shape_bcl, generator=generator, device=device, dtype=torch.float64
                ).clamp(min=0.0, max=1.0 - 1e-12)
                eff_rate_f64 = eff_rate.to(dtype=torch.float64)
                k_max = int(self.max_rate + 12.0 * math.sqrt(self.max_rate)) + 16
                p_k = torch.exp(-eff_rate_f64)
                cdf = p_k.clone()
                counts_f64 = torch.zeros_like(eff_rate_f64)
                for k_val in range(1, k_max + 1):
                    counts_f64 = counts_f64 + (u_f64 > cdf).to(dtype=torch.float64)
                    p_k = p_k * (eff_rate_f64 / float(k_val))
                    cdf = cdf + p_k
                cur = torch.where(cnt_on[:, :, None], counts_f64.to(dtype=work_dtype), cur)
                any_applied = any_applied | cnt_on

            finfo_max = min(float(torch.finfo(out_dtype).max), float(torch.finfo(cur.dtype).max))
            cur_finite = torch.isfinite(cur)
            cur_safe = torch.where(cur_finite, cur, torch.zeros_like(cur)).clamp(
                min=-finfo_max, max=finfo_max
            )
            out_x = torch.where(
                valid_pt & any_applied[:, :, None] & cur_finite,
                cur_safe.to(dtype=out_dtype),
                signal,
            )
            out_obs = torch.where(
                eligible[:, :, None] & any_applied[:, :, None],
                obs_mask & (~valid_pt | cur_finite) & torch.isfinite(out_x),
                obs_mask,
            )

        out_contract = contract.replace(obs_mask=out_obs) if contract is not None else None

        updated_process_meta = dict(process_meta)
        invalidated = utils_invalidate_oracle_meta(
            updated_process_meta, reason="ObservationLinkView"
        )
        meta: dict[str, Any] = {
            "view": "ObservationLinkView",
            "seed": seed,
            "max_rate": self.max_rate,
            "samples": {
                "boxcox_active": bc_on,
                "mult_noise_active": mn_on,
                "unit_scale_active": us_on,
                "count_obs_active": cnt_on,
            },
            "process": updated_process_meta,
        }
        if invalidated:
            meta["oracle_valid"] = False
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=out_x,
            meta=meta,
            contract=out_contract,
            preserve_alignment=False,
        )


class PrefixCensorAmpModView(View):
    """Floor censoring plus smooth bounded causal amplitude modulation.

    ``floor_mode`` semantics:
    - ``"causal_expanding"`` (default): strictly step-wise causal dyadic
      expanding quantile (falling back to ``cummin`` for ``t < 8`` or ``< 8``
      valid observations); streaming-safe.
    - ``"fixed"``: constant ``fixed_floor``; streaming-safe.
    - ``"origin_prefix"``: quantile computed across ``[0, origin[b])``; sets
      ``firewall_has_origin_fitted_transform = True``.
    """

    def __init__(
        self,
        *,
        censor_prob: float = 0.0,
        floor_mode: Literal["causal_expanding", "fixed", "origin_prefix"] = "causal_expanding",
        fixed_floor: float = 0.0,
        censor_quantile: float = 0.15,
        amp_mod_prob: float = 0.0,
        amp_mod_depth_range: tuple[float, float] = (0.05, 0.45),
        amp_mod_phi_range: tuple[float, float] = (0.85, 0.99),
    ) -> None:
        super().__init__()
        if not (0.0 <= float(censor_prob) <= 1.0):
            raise ValueError(f"censor_prob must lie in [0, 1], got {censor_prob}.")
        if floor_mode not in ("causal_expanding", "fixed", "origin_prefix"):
            raise ValueError(
                f"Unsupported floor_mode {floor_mode!r}; "
                "allowed=('causal_expanding', 'fixed', 'origin_prefix')."
            )
        if not (0.0 < float(censor_quantile) < 1.0):
            raise ValueError(f"censor_quantile must lie in (0, 1), got {censor_quantile}.")
        if not (0.0 <= float(amp_mod_prob) <= 1.0):
            raise ValueError(f"amp_mod_prob must lie in [0, 1], got {amp_mod_prob}.")
        d_lo, d_hi = validate_range(amp_mod_depth_range, name="amp_mod_depth_range", positive=False)
        if d_lo < 0.0 or d_hi >= 1.0:
            raise ValueError(
                f"amp_mod_depth_range must lie in [0, 1), got {amp_mod_depth_range!r}."
            )
        p_lo, p_hi = validate_range(amp_mod_phi_range, name="amp_mod_phi_range", positive=True)
        if p_hi >= 1.0:
            raise ValueError(f"amp_mod_phi_range high must be < 1.0, got {p_hi}.")
        self.censor_prob = float(censor_prob)
        self.floor_mode = floor_mode
        self.fixed_floor = float(fixed_floor)
        self.censor_quantile = float(censor_quantile)
        self.amp_mod_prob = float(amp_mod_prob)
        self.amp_mod_depth_range = (d_lo, d_hi)
        self.amp_mod_phi_range = (p_lo, p_hi)

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        signal, contract, process_meta, contract_dropped = _extract_dense_observation(
            input_state, name="PrefixCensorAmpModView"
        )
        if self.floor_mode == "origin_prefix" and contract is None:
            raise ValueError(
                "PrefixCensorAmpModView(floor_mode='origin_prefix') requires a ChannelContract."
            )
        batch_size, channels, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        if contract is not None:
            assert contract.is_categorical is not None
            eligible = contract.channel_mask & ~contract.is_binary & ~contract.is_categorical
            obs_mask = contract.obs_mask
        else:
            eligible = torch.ones((batch_size, channels), dtype=torch.bool, device=device)
            obs_mask = torch.ones((batch_size, channels, seq_len), dtype=torch.bool, device=device)

        with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
            work_dtype = torch.float64 if signal.dtype == torch.float64 else torch.float32
            work = signal.to(dtype=work_dtype)
            valid_pt = obs_mask & eligible[:, :, None] & torch.isfinite(work)
            cur = work.clone()

            censor_on = (
                (torch.rand((batch_size, channels), generator=generator, device=device) < self.censor_prob)
                & eligible
            )
            if self.censor_prob > 0.0 and seq_len > 0:
                if self.floor_mode == "fixed":
                    floor_val = torch.full_like(cur, self.fixed_floor)
                elif self.floor_mode == "origin_prefix":
                    assert contract is not None
                    time_idx = torch.arange(seq_len, device=device, dtype=torch.int64)[None, None, :]
                    eff_end = torch.minimum(contract.origin[:, None], contract.future_cutoff)  # [B, C]
                    p_mask = valid_pt & (time_idx < eff_end[:, :, None])
                    p_clean = torch.where(p_mask, cur, torch.full_like(cur, float("nan")))
                    q_row = torch.nanquantile(p_clean, self.censor_quantile, dim=-1, keepdim=True)
                    floor_val = torch.where(torch.isfinite(q_row), q_row, torch.full_like(q_row, self.fixed_floor)).expand_as(cur)
                else:
                    # Strictly step-wise causal expanding quantile over dyadic checkpoints.
                    pos_inf = torch.full_like(cur, float("inf"))
                    run_min = torch.cummin(torch.where(valid_pt, cur, pos_inf), dim=-1).values
                    floor_val = torch.where(torch.isfinite(run_min), run_min, torch.full_like(cur, self.fixed_floor)).clone()
                    t_k = 8
                    while t_k < seq_len:
                        t_next = min(seq_len, t_k * 2)
                        pref = cur[:, :, :t_k]
                        p_obs = valid_pt[:, :, :t_k]
                        n_valid = p_obs.sum(dim=-1)
                        has_enough = n_valid >= 8
                        sorted_p, _ = torch.sort(
                            torch.where(p_obs, pref, torch.full_like(pref, float("inf"))), dim=-1
                        )
                        max_idx = (n_valid - 1).clamp(min=0)
                        pos = self.censor_quantile * max_idx.to(dtype=torch.float32)
                        lo = torch.floor(pos).to(dtype=torch.int64).clamp(0, t_k - 1)
                        hi = torch.minimum(torch.ceil(pos).to(dtype=torch.int64).clamp(0, t_k - 1), max_idx)
                        frac = (pos - lo.to(dtype=torch.float32)).clamp(0.0, 1.0)
                        v_lo = torch.gather(sorted_p, dim=-1, index=lo[:, :, None]).squeeze(-1)
                        v_hi = torch.gather(sorted_p, dim=-1, index=hi[:, :, None]).squeeze(-1)
                        q_seg = v_lo + frac * (v_hi - v_lo)
                        q_use = torch.where(has_enough & torch.isfinite(q_seg), q_seg, torch.zeros_like(q_seg))
                        floor_val[:, :, t_k:t_next] = torch.where(
                            has_enough[:, :, None] & torch.isfinite(q_seg[:, :, None]),
                            q_use[:, :, None],
                            floor_val[:, :, t_k:t_next],
                        )
                        t_k = t_next
                cur = torch.where(censor_on[:, :, None] & valid_pt, torch.maximum(cur, floor_val), cur)

            amp_on = (
                (torch.rand((batch_size, channels), generator=generator, device=device) < self.amp_mod_prob)
                & eligible
            )
            if self.amp_mod_prob > 0.0:
                depth = sample_uniform_range(
                    self.amp_mod_depth_range, (batch_size, channels), rng=generator, device=device
                )[:, :, None]
                phi = sample_uniform_range(
                    self.amp_mod_phi_range, (batch_size, channels), rng=generator, device=device
                )[:, :, None]
                innov_std = torch.sqrt((1.0 - phi * phi).clamp(min=1e-4))
                eps = torch.randn((batch_size, channels, seq_len), generator=generator, device=device)
                ar1 = blelloch_affine_scan(phi.expand_as(cur), innov_std * eps)
                env = 1.0 + depth * torch.tanh(ar1)
                cur = torch.where(amp_on[:, :, None] & valid_pt, cur * env, cur)

            out_dtype = signal.dtype if signal.is_floating_point() else torch.float32
            finfo_max = min(float(torch.finfo(out_dtype).max), float(torch.finfo(cur.dtype).max))
            cur_finite = torch.isfinite(cur)
            applied_any = (censor_on | amp_on)[:, :, None]
            cur_safe = torch.where(cur_finite, cur, torch.zeros_like(cur)).clamp(
                min=-finfo_max, max=finfo_max
            )
            out_x = torch.where(
                valid_pt & applied_any & cur_finite, cur_safe.to(dtype=out_dtype), signal
            )
            out_obs = torch.where(
                eligible[:, :, None] & applied_any,
                obs_mask & (~valid_pt | cur_finite) & torch.isfinite(out_x),
                obs_mask,
            )

        out_contract = contract.replace(obs_mask=out_obs) if contract is not None else None

        updated_process_meta = dict(process_meta)
        invalidated = utils_invalidate_oracle_meta(
            updated_process_meta, reason="PrefixCensorAmpModView"
        )
        meta: dict[str, Any] = {
            "view": "PrefixCensorAmpModView",
            "seed": seed,
            "floor_mode": self.floor_mode,
            "samples": {"censor_active": censor_on, "amp_mod_active": amp_on},
            "process": updated_process_meta,
        }
        if self.floor_mode == "origin_prefix":
            meta["firewall_has_origin_fitted_transform"] = True
        if invalidated:
            meta["oracle_valid"] = False
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=out_x,
            meta=meta,
            contract=out_contract,
            preserve_alignment=False,
        )


class CausalTimeWarpView(View):
    """Strictly backward-only causal time warp using exclusive sum ``tau[0] = 0``.

    Computes ``tau[0] = 0.0`` and ``tau[t] = clamp(sum_{s=0..t-1} dtau[s],
    min=max(0, t - max_lag), max=t)`` in ``float64`` with ``dtau[s] in
    [min_speed, 1.0]``. Guarantees exact identity at ``dtau == 1.0`` and zero
    future reads at ``t = 0``. Shares one warp trajectory across a row's
    channels, propagates ``obs_mask`` from interpolation endpoints with nonzero
    weight, recursively strips ``calendar_timeline`` without mutating sibling
    views, and mints a fresh ``alignment_token``.
    """

    def __init__(
        self,
        *,
        warp_prob: float = 0.0,
        min_speed: float = 0.5,
        max_lag: float = 32.0,
        speed_phi: float = 0.95,
        skip_rows_with_known_future: bool = True,
    ) -> None:
        super().__init__()
        if not (0.0 <= float(warp_prob) <= 1.0):
            raise ValueError(f"warp_prob must lie in [0, 1], got {warp_prob}.")
        if not (0.0 < float(min_speed) <= 1.0):
            raise ValueError(f"min_speed must lie in (0, 1], got {min_speed}.")
        if float(max_lag) < 0.0 or not math.isfinite(float(max_lag)):
            raise ValueError(f"max_lag must be finite and non-negative, got {max_lag}.")
        if not (0.0 <= float(speed_phi) < 1.0):
            raise ValueError(f"speed_phi must lie in [0, 1), got {speed_phi}.")
        if not isinstance(skip_rows_with_known_future, bool):
            raise TypeError(
                f"skip_rows_with_known_future must be a bool, got {type(skip_rows_with_known_future).__name__}."
            )
        self.warp_prob = float(warp_prob)
        self.min_speed = float(min_speed)
        self.max_lag = float(max_lag)
        self.speed_phi = float(speed_phi)
        self.skip_rows_with_known_future = skip_rows_with_known_future

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        signal, contract, process_meta, contract_dropped = _extract_dense_observation(
            input_state, name="CausalTimeWarpView"
        )
        batch_size, channels, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        has_kf_row = (
            (contract.channel_mask & contract.known_future_mask).any(dim=1)
            if contract is not None
            else torch.zeros((batch_size,), dtype=torch.bool, device=device)
        )
        warp_row = torch.rand((batch_size,), generator=generator, device=device) < self.warp_prob
        if self.skip_rows_with_known_future:
            warp_row = warp_row & ~has_kf_row

        with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
            t_idx = torch.arange(seq_len, device=device, dtype=torch.int64)[None, :]  # [1, L]
            t_f64 = t_idx.to(dtype=torch.float64)
            eps = torch.randn((batch_size, seq_len), generator=generator, device=device)
            ar_std = math.sqrt(max(1.0 - self.speed_phi * self.speed_phi, 1e-4))
            ar_s = blelloch_affine_scan(
                torch.full((batch_size, seq_len), self.speed_phi, device=device, dtype=torch.float32),
                ar_std * eps,
            )  # [B, L]
            speed = self.min_speed + (1.0 - self.min_speed) * torch.sigmoid(ar_s.to(dtype=torch.float64))
            speed = torch.where(warp_row[:, None], speed, torch.ones_like(speed))
            # Strictly backward-only exclusive sum: tau[0] = 0.0, tau[t] = sum_{s=0..t-1} speed[s].
            raw_tau = torch.cumsum(speed, dim=-1) - speed  # [B, L]
            if seq_len > 0:
                raw_tau[:, 0] = 0.0
            low_tau = (t_f64 - self.max_lag).clamp(min=0.0)
            tau = torch.minimum(torch.maximum(raw_tau, low_tau), t_f64)  # [B, L]

            floor_idx = torch.floor(tau).to(dtype=torch.int64).clamp(min=0)
            floor_idx = torch.minimum(floor_idx, t_idx)  # [B, L]
            ceil_idx = torch.ceil(tau).to(dtype=torch.int64).clamp(min=0)
            ceil_idx = torch.minimum(ceil_idx, t_idx)  # [B, L]
            frac = (tau - floor_idx.to(dtype=torch.float64)).clamp(0.0, 1.0)  # [B, L]

            obs_in = (
                contract.obs_mask
                if contract is not None
                else torch.ones_like(signal, dtype=torch.bool)
            )
            valid_in = obs_in & torch.isfinite(signal)
            safe_x = torch.where(
                valid_in,
                signal.to(dtype=torch.float64),
                torch.zeros((batch_size, channels, seq_len), dtype=torch.float64, device=device),
            )

            f_exp = floor_idx[:, None, :].expand(batch_size, channels, seq_len)
            c_exp = ceil_idx[:, None, :].expand(batch_size, channels, seq_len)
            x_floor = torch.gather(safe_x, dim=-1, index=f_exp)
            x_ceil = torch.gather(safe_x, dim=-1, index=c_exp)
            obs_floor = torch.gather(valid_in, dim=-1, index=f_exp)
            obs_ceil = torch.gather(valid_in, dim=-1, index=c_exp)

            frac_3d = frac[:, None, :]
            warped_cont = (1.0 - frac_3d) * x_floor + frac_3d * x_ceil
            # Discrete channels use floor_idx nearest past code to stay synchronized and exact.
            if contract is not None:
                assert contract.is_categorical is not None
                discrete_ch = (contract.is_binary | contract.is_categorical)[:, :, None]
                warped_vals = torch.where(discrete_ch, x_floor, warped_cont)
                out_obs_warped = torch.where(
                    discrete_ch, obs_floor, obs_floor & ((frac_3d == 0.0) | obs_ceil)
                )
            else:
                warped_vals = warped_cont
                out_obs_warped = obs_floor & ((frac_3d == 0.0) | obs_ceil)

            out_dtype = signal.dtype if signal.is_floating_point() else torch.float32
            write_mask = warp_row[:, None, None] & obs_in & out_obs_warped
            out_x = torch.where(write_mask, warped_vals.to(dtype=out_dtype), signal)
            out_obs = torch.where(warp_row[:, None, None], obs_in & out_obs_warped, obs_in)

        out_contract = contract.replace(obs_mask=out_obs) if contract is not None else None
        did_warp = (
            bool(warp_row.any().item())
            if (self.warp_prob > 0.0 and self.min_speed < 1.0 and self.max_lag > 0.0)
            else False
        )
        if did_warp:
            updated_process_meta = _strip_calendar_timeline_recursive(process_meta)
        else:
            updated_process_meta = dict(process_meta)
        invalidated = utils_invalidate_oracle_meta(
            updated_process_meta, reason="CausalTimeWarpView"
        )
        meta: dict[str, Any] = {
            "view": "CausalTimeWarpView",
            "seed": seed,
            "min_speed": self.min_speed,
            "max_lag": self.max_lag,
            "skip_rows_with_known_future": self.skip_rows_with_known_future,
            "samples": {"warp_active": warp_row, "tau": tau.to(dtype=torch.float32)},
            "process": updated_process_meta,
        }
        if invalidated:
            meta["oracle_valid"] = False
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=out_x,
            meta=meta,
            contract=out_contract,
            preserve_alignment=False,
        )


class RandomCausalFilterView(View):
    """Causal FIR, first-difference, and damped cumulative-sum augmentation view.

    Uses ``unfold`` + ``einsum`` for FIR (``max_taps <= 16``) to avoid cuDNN's
    65,535 grouped-``conv1d`` channel limit on ``SuperBatchPool``. Safe-fills
    missing/non-finite inputs to ``0.0`` prior to filtering, skips
    ``is_binary | is_categorical`` channels, invalidates oracle metadata, and
    mints a fresh ``alignment_token``.
    """

    def __init__(
        self,
        *,
        filter_prob: float = 0.0,
        modes: Sequence[str] = ("fir", "diff", "damped_cumsum"),
        max_taps: int = 16,
        damp_range: tuple[float, float] = (0.90, 0.995),
    ) -> None:
        super().__init__()
        if not (0.0 <= float(filter_prob) <= 1.0):
            raise ValueError(f"filter_prob must lie in [0, 1], got {filter_prob}.")
        mode_tuple = tuple(modes)
        validate_unique_names(
            mode_tuple, allowed=("fir", "diff", "damped_cumsum"), context="RandomCausalFilterView"
        )
        if isinstance(max_taps, bool) or not isinstance(max_taps, int) or not (1 <= max_taps <= 16):
            raise ValueError(f"max_taps must be an int in [1, 16], got {max_taps!r}.")
        d_lo, d_hi = validate_range(damp_range, name="damp_range", positive=True)
        if d_hi >= 1.0:
            raise ValueError(f"damp_range high must be < 1.0, got {d_hi}.")
        self.filter_prob = float(filter_prob)
        self.modes = mode_tuple
        self.max_taps = max_taps
        self.damp_range = (d_lo, d_hi)

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        signal, contract, process_meta, contract_dropped = _extract_dense_observation(
            input_state, name="RandomCausalFilterView"
        )
        batch_size, channels, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        if contract is not None:
            assert contract.is_categorical is not None
            eligible = contract.channel_mask & ~contract.is_binary & ~contract.is_categorical
            obs_in = contract.obs_mask
        else:
            eligible = torch.ones((batch_size, channels), dtype=torch.bool, device=device)
            obs_in = torch.ones((batch_size, channels, seq_len), dtype=torch.bool, device=device)

        apply_ch = (
            (torch.rand((batch_size, channels), generator=generator, device=device) < self.filter_prob)
            & eligible
        )  # [B, C]
        mode_ids = torch.randint(
            0, len(self.modes), (batch_size, channels), generator=generator, device=device, dtype=torch.int64
        )  # [B, C]

        with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
            work_dtype = torch.float64 if signal.dtype == torch.float64 else torch.float32
            work = signal.to(dtype=work_dtype)
            valid_in = obs_in & torch.isfinite(work)
            safe_x = torch.where(valid_in, work, torch.zeros_like(work))
            out_f = safe_x.clone()
            out_obs = obs_in.clone()

            if "fir" in self.modes and seq_len > 0:
                idx_m = self.modes.index("fir")
                sel = apply_ch & (mode_ids == idx_m)
                k_len = self.max_taps
                raw_w = torch.randn((batch_size, channels, k_len), generator=generator, device=device)
                fir_w = (raw_w / raw_w.norm(dim=-1, keepdim=True).clamp(min=1e-6)).flip(dims=(-1,)).to(dtype=work_dtype)
                x_win = F.pad(safe_x, (k_len - 1, 0)).unfold(-1, k_len, 1)  # [B, C, L, K]
                fir_out = torch.einsum("bctk,bck->bct", x_win, fir_w)  # [B, C, L]
                out_f = torch.where(sel[:, :, None], fir_out, out_f)
                # Mark valid when current and available history tap entries within [0..t] are observed and finite.
                obs_win = F.pad(valid_in.to(dtype=torch.int8), (k_len - 1, 0), value=1).unfold(
                    -1, k_len, 1
                )
                fir_obs = obs_win.all(dim=-1)
                out_obs = torch.where(sel[:, :, None], fir_obs, out_obs)

            if "diff" in self.modes and seq_len > 0:
                idx_m = self.modes.index("diff")
                sel = apply_ch & (mode_ids == idx_m)
                prev_x = F.pad(safe_x[:, :, :-1], (1, 0)) if seq_len > 1 else torch.zeros_like(safe_x)
                diff_out = safe_x - prev_x
                diff_out[:, :, 0] = 0.0
                diff_obs = valid_in.clone()
                if seq_len > 1:
                    diff_obs[:, :, 1:] = valid_in[:, :, 1:] & valid_in[:, :, :-1]
                out_f = torch.where(sel[:, :, None], diff_out, out_f)
                out_obs = torch.where(sel[:, :, None], diff_obs, out_obs)

            if "damped_cumsum" in self.modes and seq_len > 0:
                idx_m = self.modes.index("damped_cumsum")
                sel = apply_ch & (mode_ids == idx_m)
                damp_a = sample_uniform_range(
                    self.damp_range, (batch_size, channels), rng=generator, device=device
                ).to(dtype=torch.float64)  # [B, C]
                cs_raw = blelloch_affine_scan(
                    damp_a[:, :, None].expand(batch_size, channels, seq_len),
                    safe_x.to(dtype=torch.float64),
                )
                cs_out = (
                    cs_raw * torch.sqrt((1.0 - damp_a * damp_a).clamp(min=1e-4))[:, :, None]
                ).to(dtype=work_dtype)
                # Mark the missing/non-finite timestep itself invalid while keeping subsequent
                # finite timesteps observed under zero-forced recurrence semantics.
                out_f = torch.where(sel[:, :, None], cs_out, out_f)
                out_obs = torch.where(sel[:, :, None], valid_in, out_obs)

            out_dtype = signal.dtype if signal.is_floating_point() else torch.float32
            finfo_max = min(float(torch.finfo(out_dtype).max), float(torch.finfo(out_f.dtype).max))
            out_finite = torch.isfinite(out_f)
            out_obs = torch.where(apply_ch[:, :, None], out_obs & out_finite, out_obs)
            out_f_safe = torch.where(out_finite, out_f, torch.zeros_like(out_f)).clamp(
                min=-finfo_max, max=finfo_max
            )
            out_x = torch.where(apply_ch[:, :, None] & out_obs, out_f_safe.to(dtype=out_dtype), signal)

        out_contract = contract.replace(obs_mask=out_obs) if contract is not None else None
        updated_process_meta = dict(process_meta)
        invalidated = utils_invalidate_oracle_meta(
            updated_process_meta, reason="RandomCausalFilterView"
        )
        meta: dict[str, Any] = {
            "view": "RandomCausalFilterView",
            "seed": seed,
            "modes": list(self.modes),
            "max_taps": self.max_taps,
            "samples": {"filter_active": apply_ch, "mode_ids": mode_ids},
            "process": updated_process_meta,
        }
        if invalidated:
            meta["oracle_valid"] = False
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=out_x,
            meta=meta,
            contract=out_contract,
            preserve_alignment=False,
        )
