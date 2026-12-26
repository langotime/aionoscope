"""Clean-room grouped multivariate forecast adapter and v2 ``ci-proto``-compatible preset.

License firewall:
    100% clean-room PyTorch implementation targeting only public interface
    semantics for grouped multivariate forecast batches (flattened active
    variate rows, group index vector, 3-way disjoint target/future/past masks,
    right-aligned shared future suffix with leading-NaN ragged histories,
    per-row reversible ``(loc, scale, use_arcsinh)`` scaling, and left-padded
    value+mask patches). Zero code copied from ``continuousintelligence/ci`` or
    ``NX-AI/tirex``.

Firewall invariant:
    ``to_grouped_forecast_batch`` consumes **only** allowlisted ``ModelInput``
    (never ``Observation.y`` or ``Observation.meta``) and always re-applies
    ``ModelInput.available_mask`` + strict contract cutoffs so even
    ``ModelInput(mask_unavailable=False)`` cannot expose future targets.
    Supervision extraction (``extract_grouped_supervision``) runs separately on
    the raw ``Observation`` using stored ``(row_batch_index, row_channel_index)``
    coordinates.

Lean: ``lean/Aiono/Causal/{Contract,ContractPropagation}.lean``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
import torch.nn.functional as F

from ..processes.calendar import CalendarCovariateMergeNode, CalendarProfileNode
from ..processes.coupling import (
    CausalLaggedSCMNode,
    CointegrationCouplingNode,
    FunctionalCouplingNode,
    HistoryCropNode,
    IdentityCouplingNode,
    LinearFactorCouplingNode,
    RegimeCouplingNode,
    VariableChannelCountNode,
)
from ..processes.covariates import (
    CovariateEffectsNode,
    CovariateForecastNode,
    LinkedDriversNode,
    SUPPORTED_DRIVER_FAMILIES,
    SUPPORTED_EFFECT_MODES,
)
from ..processes.graph import PackedMixtureNode, ProcessGraph
from ..core.pipeline import SynthPipeline
from .types import ChannelContract, ModelInput, Observation

BinaryDetectionMode = Literal["declared", "value_based"]
GroupedNormScope = Literal["history", "all_available", "none"]


def _require_int(value: Any, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


@dataclass(frozen=True)
class GroupedForecastBatch:
    """Flattened grouped multivariate forecast input tensor container.

    Active variate rows across a heterogeneous batch ``B`` (``N_rows = sum(V_b)``)
    are packed into ``[N_rows, T_win]`` with ``T_win = context_len + horizon``
    right-aligned on the shared future suffix.
    """

    x: torch.Tensor  # float[N_rows, T_win]
    present_mask: torch.Tensor  # bool[N_rows, T_win]
    group_vector: torch.Tensor  # int64[N_rows]
    row_batch_index: torch.Tensor  # int64[N_rows]
    row_channel_index: torch.Tensor  # int64[N_rows]
    target_mask: torch.Tensor  # bool[N_rows]
    future_covariate_mask: torch.Tensor  # bool[N_rows]
    past_covariate_mask: torch.Tensor  # bool[N_rows]
    is_binary: torch.Tensor  # bool[N_rows]
    is_categorical: torch.Tensor  # bool[N_rows]
    loc: torch.Tensor  # float64[N_rows]
    scale: torch.Tensor  # float64[N_rows]
    transformed_mask: torch.Tensor  # bool[N_rows]
    use_arcsinh: bool
    norm_scope: GroupedNormScope
    origin: torch.Tensor  # int64[B]
    context_len: int
    horizon: int
    num_groups: int
    source_num_channels: int
    source_seq_len: int
    streaming: bool
    source_channel_mask: torch.Tensor  # bool[B, C]
    source_target_mask: torch.Tensor  # bool[B, C]
    source_alignment_token: str | None = None

    def inverse_transform(
        self,
        pred: torch.Tensor,
        *,
        targets_only: bool = True,
        sinh_clamp: float = 80.0,
    ) -> torch.Tensor:
        """Invert ``asinh`` + affine scaling cleanly for ``[N, horizon]`` or ``[N, Q, horizon]``.

        Applies ``sinh(clamp(pred, -sinh_clamp, sinh_clamp)) * scale + loc`` in
        ``float64`` strictly to rows with ``transformed_mask == True``, promotes
        ``float16``/``bfloat16`` inputs to ``float32`` to preserve precision, and
        saturates restored values to the output dtype's finite range **after**
        the affine step (preserving any input ``NaN``s) so extreme scales or
        locations never overflow to ``inf``.
        """
        if not isinstance(pred, torch.Tensor) or not pred.is_floating_point():
            raise TypeError(
                f"inverse_transform expects a floating-point Tensor, got {type(pred).__name__}."
            )
        if pred.device != self.loc.device:
            raise ValueError(
                f"inverse_transform pred device {pred.device} does not match "
                f"batch device {self.loc.device}."
            )
        if pred.ndim not in (2, 3):
            raise ValueError(
                f"inverse_transform expects pred shape [N, H] or [N, Q, H], got {tuple(pred.shape)}."
            )
        if isinstance(sinh_clamp, bool) or not isinstance(sinh_clamp, (int, float)):
            raise TypeError(
                f"sinh_clamp must be a positive finite float, got {type(sinh_clamp).__name__}."
            )
        clamp_val = float(sinh_clamp)
        if not math.isfinite(clamp_val) or clamp_val <= 0.0:
            raise ValueError(f"sinh_clamp must be finite and > 0, got {sinh_clamp!r}.")
        if pred.shape[-1] != self.horizon:
            raise ValueError(
                f"inverse_transform pred horizon {pred.shape[-1]} does not match "
                f"batch.horizon={self.horizon}."
            )
        if targets_only:
            row_sel = self.target_mask
            loc_sel = self.loc[row_sel]
            scale_sel = self.scale[row_sel]
            tmask_sel = self.transformed_mask[row_sel]
        else:
            loc_sel = self.loc
            scale_sel = self.scale
            tmask_sel = self.transformed_mask
        expected_rows = int(loc_sel.shape[0])
        if pred.shape[0] != expected_rows:
            raise ValueError(
                f"inverse_transform pred row count {pred.shape[0]} does not match "
                f"expected {expected_rows} (targets_only={targets_only})."
            )
        out_dtype = (
            torch.float32
            if pred.dtype in (torch.float16, torch.bfloat16)
            else pred.dtype
        )
        if expected_rows == 0:
            return pred.to(dtype=out_dtype).clone()

        work = pred.to(dtype=torch.float64)
        nan_mask = torch.isnan(work)
        dtype_max = float(torch.finfo(out_dtype).max)
        if pred.ndim == 2:
            lo_b = loc_sel[:, None]
            sc_b = scale_sel[:, None]
            tm_b = tmask_sel[:, None]
        else:
            lo_b = loc_sel[:, None, None]
            sc_b = scale_sel[:, None, None]
            tm_b = tmask_sel[:, None, None]
        if self.use_arcsinh:
            clamped = work.clamp(min=-clamp_val, max=clamp_val)
            work = torch.where(tm_b, torch.sinh(clamped), work)
        restored = torch.where(tm_b, work * sc_b + lo_b, work)
        # Saturate AFTER affine restoration (preserving NaNs) so scale/loc cannot overflow out_dtype.
        restored = torch.where(
            tm_b & ~nan_mask,
            restored.clamp(min=-dtype_max, max=dtype_max),
            restored,
        )
        return restored.to(dtype=out_dtype)

    def to_patches(self, patch_size: int = 32) -> torch.Tensor:
        """Left-pad ``T_win`` to a multiple of ``patch_size`` and emit finite ``[N_rows, N_patches, 2 * patch_size]``.

        Each patch concatenates ``[nan_to_num(x, 0.0), present_mask.float()]``.
        Note: when ``horizon % patch_size != 0``, the patch spanning the
        context/horizon boundary mixes trailing context steps with leading
        future steps (each step retains its exact ``present_mask`` indicator).
        """
        ps = _require_int(patch_size, name="patch_size", minimum=1)
        num_rows, t_win = self.x.shape
        rem = t_win % ps
        pad_left = 0 if rem == 0 else ps - rem
        n_patches = (t_win + pad_left) // ps
        if num_rows == 0:
            return torch.empty(
                (0, n_patches, 2 * ps), dtype=self.x.dtype, device=self.x.device
            )
        clean_x = torch.nan_to_num(self.x, nan=0.0, posinf=0.0, neginf=0.0)  # [N_rows, T_win]
        mask_f = self.present_mask.to(dtype=clean_x.dtype)  # [N_rows, T_win]
        if pad_left > 0:
            clean_x = F.pad(clean_x, (pad_left, 0), value=0.0)
            mask_f = F.pad(mask_f, (pad_left, 0), value=0.0)
        x_p = clean_x.view(num_rows, n_patches, ps)
        m_p = mask_f.view(num_rows, n_patches, ps)
        return torch.cat([x_p, m_p], dim=-1)  # [N_rows, N_patches, 2 * ps]


@dataclass(frozen=True)
class GroupedForecastSupervision:
    """Strictly separated raw-observation target supervision aligned to a ``GroupedForecastBatch``."""

    target_future: torch.Tensor  # float[N_targets, horizon]
    loss_mask: torch.Tensor  # bool[N_targets, horizon]
    num_valid_targets: torch.Tensor  # scalar int64


def to_grouped_forecast_batch(
    model_input: ModelInput,
    *,
    context_len: int,
    horizon: int,
    binary_mode: BinaryDetectionMode = "declared",
    norm_scope: GroupedNormScope = "history",
    use_arcsinh: bool = False,
    unavailable_fill: Literal["nan", "zero"] = "nan",
    reject_raw_categorical: bool = False,
    streaming: bool = False,
) -> GroupedForecastBatch:
    """Convert an allowlisted ``ModelInput`` into a flattened ``GroupedForecastBatch``.

    Always re-applies ``model_input.available_mask`` and contract cutoffs to
    ``model_input.x`` so ``ModelInput(mask_unavailable=False)`` cannot expose
    hidden future targets or unavailable slots.
    """
    if not isinstance(model_input, ModelInput):
        raise TypeError(
            f"to_grouped_forecast_batch expects a ModelInput, got {type(model_input).__name__}."
        )
    ctx_len = _require_int(context_len, name="context_len", minimum=0)
    hor = _require_int(horizon, name="horizon", minimum=1)
    if binary_mode not in ("declared", "value_based"):
        raise ValueError(
            f"binary_mode must be 'declared' or 'value_based', got {binary_mode!r}."
        )
    if norm_scope not in ("history", "all_available", "none"):
        raise ValueError(
            f"norm_scope must be 'history', 'all_available', or 'none', got {norm_scope!r}."
        )
    if unavailable_fill not in ("nan", "zero"):
        raise ValueError(
            f"unavailable_fill must be 'nan' or 'zero', got {unavailable_fill!r}."
        )
    for flag_name, flag_val in (
        ("use_arcsinh", use_arcsinh),
        ("reject_raw_categorical", reject_raw_categorical),
        ("streaming", streaming),
    ):
        if not isinstance(flag_val, bool):
            raise TypeError(f"{flag_name} must be a bool, got {type(flag_val).__name__}.")

    contract = model_input.contract
    if contract is None or type(contract) is not ChannelContract:
        raise ValueError(
            "to_grouped_forecast_batch requires ModelInput.contract to be an exact ChannelContract."
        )
    if model_input.available_mask is None:
        raise ValueError(
            "to_grouped_forecast_batch requires ModelInput.available_mask to be present."
        )
    raw_x = model_input.x
    if raw_x.ndim != 3 or not raw_x.is_floating_point():
        raise ValueError(
            "to_grouped_forecast_batch expects floating-point ModelInput.x with shape [B, C, L], "
            f"got dtype={raw_x.dtype}, shape={tuple(raw_x.shape)}."
        )
    contract.validate_for_signal(raw_x, name="to_grouped_forecast_batch")
    contract.validate_invariants()
    if (
        model_input.available_mask.dtype != torch.bool
        or tuple(model_input.available_mask.shape) != tuple(raw_x.shape)
        or model_input.available_mask.device != raw_x.device
    ):
        raise ValueError(
            "ModelInput.available_mask must be bool matching x shape and device."
        )
    assert contract.is_categorical is not None

    if norm_scope == "none" and use_arcsinh:
        raise ValueError(
            "to_grouped_forecast_batch(norm_scope='none', use_arcsinh=True) is unsupported "
            "because arcsinh warping requires a normalization transform; pass use_arcsinh=False "
            "or norm_scope='history'/'all_available'."
        )
    if streaming:
        if model_input.has_origin_fitted_transform:
            raise ValueError(
                "streaming=True rejects ModelInput with origin-fitted or non-causal upstream "
                "transforms (e.g. TargetEncodeCategoricalView(mode='history_only'), "
                "NormalizeView, LeadingHistoryPadView(require_observed=True), "
                "or ECGLeadsView(causal_only=False))."
            )
        if norm_scope != "none":
            raise ValueError(
                f"streaming=True requires norm_scope='none' (got {norm_scope!r}) because "
                "window-level statistics depend on later observations."
            )
        if binary_mode != "declared":
            raise ValueError(
                f"streaming=True requires binary_mode='declared' (got {binary_mode!r}) because "
                "value_based binary detection scans future steps."
            )
        if bool((contract.channel_mask & contract.known_future_mask).any().item()):
            raise ValueError(
                "streaming=True rejects active known_future_mask channels."
            )

    batch_size, channels, seq_len = raw_x.shape
    device = raw_x.device
    t_win = ctx_len + hor

    # Re-apply strict availability & contract cutoffs regardless of ModelInput(mask_unavailable).
    time_idx = torch.arange(seq_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, L]
    hist_cutoff = torch.minimum(contract.origin[:, None], contract.future_cutoff)  # [B, C]
    eff_cutoff = torch.where(
        contract.known_future_mask,
        contract.future_cutoff,
        hist_cutoff,
    )  # [B, C]
    strict_avail = (
        model_input.available_mask
        & contract.obs_mask
        & contract.channel_mask[:, :, None]
        & (time_idx < eff_cutoff[:, :, None])
        & torch.isfinite(raw_x)
    )  # [B, C, L]

    active_idx = torch.nonzero(contract.channel_mask, as_tuple=False)  # [N_rows, 2]
    num_rows = int(active_idx.shape[0])
    if num_rows == 0:
        empty_dtype = (
            torch.float32
            if norm_scope != "none" and raw_x.dtype in (torch.float16, torch.bfloat16)
            else raw_x.dtype
        )
        empty_f = torch.empty((0, t_win), dtype=empty_dtype, device=device)
        empty_m = torch.empty((0, t_win), dtype=torch.bool, device=device)
        empty_i = torch.empty((0,), dtype=torch.int64, device=device)
        empty_b = torch.empty((0,), dtype=torch.bool, device=device)
        empty_s = torch.empty((0,), dtype=torch.float64, device=device)
        return GroupedForecastBatch(
            x=empty_f,
            present_mask=empty_m,
            group_vector=empty_i,
            row_batch_index=empty_i,
            row_channel_index=empty_i,
            target_mask=empty_b,
            future_covariate_mask=empty_b,
            past_covariate_mask=empty_b,
            is_binary=empty_b,
            is_categorical=empty_b,
            loc=empty_s,
            scale=empty_s,
            transformed_mask=empty_b,
            use_arcsinh=use_arcsinh,
            norm_scope=norm_scope,
            origin=contract.origin.clone(),
            context_len=ctx_len,
            horizon=hor,
            num_groups=batch_size,
            source_num_channels=channels,
            source_seq_len=seq_len,
            streaming=streaming,
            source_channel_mask=contract.channel_mask.clone(),
            source_target_mask=contract.target_mask.clone(),
            source_alignment_token=model_input.alignment_token,
        )

    row_b = active_idx[:, 0]  # [N_rows]
    row_c = active_idx[:, 1]  # [N_rows]
    row_origin = contract.origin[row_b]  # [N_rows]

    col_j = torch.arange(t_win, device=device, dtype=torch.int64)[None, :]  # [1, T_win]
    src = row_origin[:, None] - ctx_len + col_j  # [N_rows, T_win]
    in_bounds = (src >= 0) & (src < seq_len)  # [N_rows, T_win]
    if seq_len > 0:
        safe_src = src.clamp(min=0, max=seq_len - 1)  # [N_rows, T_win]
        # Direct 3D indexing avoids materializing full [N_rows, L] row copies at L = 1M.
        win_x = raw_x[row_b[:, None], row_c[:, None], safe_src]  # [N_rows, T_win]
        win_avail = strict_avail[row_b[:, None], row_c[:, None], safe_src]  # [N_rows, T_win]
        present_mask = in_bounds & win_avail & torch.isfinite(win_x)  # [N_rows, T_win]
    else:
        win_x = torch.zeros((num_rows, t_win), dtype=raw_x.dtype, device=device)
        present_mask = torch.zeros((num_rows, t_win), dtype=torch.bool, device=device)

    row_target = contract.target_mask[row_b, row_c]  # [N_rows]
    row_future = contract.known_future_mask[row_b, row_c] & ~row_target  # [N_rows]
    row_past = ~row_target & ~row_future  # [N_rows]
    row_cat = contract.is_categorical[row_b, row_c]  # [N_rows]
    if reject_raw_categorical and bool(row_cat.any().item()):
        raise ValueError(
            "to_grouped_forecast_batch(reject_raw_categorical=True) received unencoded "
            "categorical rows. Apply TargetEncodeCategoricalView upstream."
        )

    if binary_mode == "declared":
        row_bin = contract.is_binary[row_b, row_c]  # [N_rows]
    else:
        safe_bin = torch.where(present_mask, win_x, torch.zeros_like(win_x))
        is_01 = (safe_bin == 0.0) | (safe_bin == 1.0)
        row_bin = present_mask.any(dim=-1) & (is_01 | ~present_mask).all(dim=-1) & ~row_cat

    transformed_mask = (
        ~(row_bin | row_cat)
        if norm_scope != "none"
        else torch.zeros((num_rows,), dtype=torch.bool, device=device)
    )
    if norm_scope == "none":
        loc = torch.zeros((num_rows,), dtype=torch.float64, device=device)
        scale = torch.ones((num_rows,), dtype=torch.float64, device=device)
        out_x = win_x
    else:
        work_x = torch.where(
            present_mask, win_x.to(dtype=torch.float64), torch.zeros((num_rows, t_win), dtype=torch.float64, device=device)
        )  # [N_rows, T_win]
        stats_mask = present_mask & (col_j < ctx_len) if norm_scope == "history" else present_mask
        cnt = stats_mask.sum(dim=-1, keepdim=True)  # [N_rows, 1]
        safe_cnt = cnt.clamp(min=1).to(dtype=torch.float64)
        sx = torch.where(stats_mask, work_x, torch.zeros_like(work_x))
        max_abs = sx.abs().amax(dim=-1, keepdim=True)
        # Rescale by max_abs before squaring/summing so extreme finite float64 values (e.g. 1e308)
        # never overflow mean/variance to inf or NaN.
        pre_scale = torch.where(max_abs > 0.0, max_abs, torch.ones_like(max_abs))
        sx_s = sx / pre_scale
        mean_s = sx_s.sum(dim=-1, keepdim=True) / safe_cnt  # [N_rows, 1]
        mean = mean_s * pre_scale  # [N_rows, 1]
        diff_s = torch.where(stats_mask, work_x / pre_scale - mean_s, torch.zeros_like(work_x))
        var_s = diff_s.pow(2).sum(dim=-1, keepdim=True) / safe_cnt
        std = var_s.sqrt() * pre_scale
        min_std = 16.0 * torch.finfo(torch.float64).eps * max_abs
        has_obs = cnt.squeeze(-1) > 0
        nonconst = has_obs & (std.squeeze(-1) > min_std.squeeze(-1))
        loc = torch.where(
            transformed_mask & has_obs,
            mean.squeeze(-1),
            torch.zeros((num_rows,), dtype=torch.float64, device=device),
        )
        scale = torch.where(
            transformed_mask & nonconst,
            std.squeeze(-1),
            torch.ones((num_rows,), dtype=torch.float64, device=device),
        )
        normed = (work_x - loc[:, None]) / scale[:, None]
        if use_arcsinh:
            normed = torch.asinh(normed)
        # Promote fp16/bf16 normalized values to fp32 so extreme outliers never overflow to inf
        # and get silently zeroed with present_mask=True in to_patches().
        out_dtype = (
            torch.float32
            if win_x.dtype in (torch.float16, torch.bfloat16)
            else win_x.dtype
        )
        out_max = float(torch.finfo(out_dtype).max)
        normed_safe = normed.clamp(min=-out_max, max=out_max).to(dtype=out_dtype)
        win_base = win_x.to(dtype=out_dtype)
        out_x = torch.where(
            transformed_mask[:, None],
            normed_safe,
            win_base,
        )

    fill_val = float("nan") if unavailable_fill == "nan" else 0.0
    out_x = torch.where(present_mask, out_x, torch.full_like(out_x, fill_val))

    return GroupedForecastBatch(
        x=out_x,
        present_mask=present_mask,
        group_vector=row_b,
        row_batch_index=row_b,
        row_channel_index=row_c,
        target_mask=row_target,
        future_covariate_mask=row_future,
        past_covariate_mask=row_past,
        is_binary=row_bin,
        is_categorical=row_cat,
        loc=loc,
        scale=scale,
        transformed_mask=transformed_mask,
        use_arcsinh=use_arcsinh,
        norm_scope=norm_scope,
        origin=contract.origin.clone(),
        context_len=ctx_len,
        horizon=hor,
        num_groups=batch_size,
        source_num_channels=channels,
        source_seq_len=seq_len,
        streaming=streaming,
        source_channel_mask=contract.channel_mask.clone(),
        source_target_mask=contract.target_mask.clone(),
        source_alignment_token=model_input.alignment_token,
    )


def extract_grouped_supervision(
    observation: Observation,
    batch: GroupedForecastBatch,
    *,
    missing_target_fill: float = 0.0,
) -> GroupedForecastSupervision:
    """Extract raw future target supervision aligned to ``batch`` target rows.

    Reads strictly from raw ``observation.x`` and ``observation.contract.obs_mask``
    (never gating on ``future_cutoff`` or sanitized ``ModelInput``) and rejects
    mismatched or differently-permuted ``Observation`` objects.
    """
    if not isinstance(observation, Observation):
        raise TypeError(
            f"extract_grouped_supervision expects Observation, got {type(observation).__name__}."
        )
    if not isinstance(batch, GroupedForecastBatch):
        raise TypeError(
            f"extract_grouped_supervision expects GroupedForecastBatch, got {type(batch).__name__}."
        )
    if isinstance(missing_target_fill, bool) or not isinstance(missing_target_fill, (int, float)):
        raise TypeError(
            f"missing_target_fill must be a finite float, got {type(missing_target_fill).__name__}."
        )
    fill_f = float(missing_target_fill)
    if not math.isfinite(fill_f):
        raise ValueError(f"missing_target_fill must be finite, got {missing_target_fill!r}.")

    contract = observation.contract
    if contract is None or type(contract) is not ChannelContract:
        raise ValueError(
            "extract_grouped_supervision requires Observation.contract to be an exact ChannelContract."
        )
    raw_x = observation.x
    if raw_x.ndim != 3:
        raise ValueError(
            f"extract_grouped_supervision expects Observation.x [B, C, L], got {tuple(raw_x.shape)}."
        )
    contract.validate_for_signal(raw_x, name="extract_grouped_supervision")
    contract.validate_invariants()
    expected_shape = (batch.num_groups, batch.source_num_channels, batch.source_seq_len)
    if tuple(raw_x.shape) != expected_shape:
        raise ValueError(
            f"Observation shape {tuple(raw_x.shape)} does not match batch source shape {expected_shape}."
        )
    if raw_x.device != batch.x.device:
        raise ValueError(
            f"Observation device {raw_x.device} does not match batch device {batch.x.device}."
        )
    if batch.source_alignment_token is None:
        raise ValueError(
            "extract_grouped_supervision requires GroupedForecastBatch built from "
            "ModelInput.from_observation(...) (missing source_alignment_token)."
        )
    if observation.alignment_token != batch.source_alignment_token:
        raise ValueError(
            "Observation alignment_token does not match GroupedForecastBatch "
            "(mismatched, sliced, or permuted Observation)."
        )
    if not torch.equal(contract.origin, batch.origin):
        raise ValueError("Observation origin does not match GroupedForecastBatch.origin.")
    if not torch.equal(contract.channel_mask, batch.source_channel_mask):
        raise ValueError(
            "Observation channel_mask does not match GroupedForecastBatch (mismatched or permuted?)."
        )
    if not torch.equal(contract.target_mask, batch.source_target_mask):
        raise ValueError(
            "Observation target_mask does not match GroupedForecastBatch (mismatched or permuted?)."
        )

    tgt_rows_b = batch.row_batch_index[batch.target_mask]  # [N_targets]
    tgt_rows_c = batch.row_channel_index[batch.target_mask]  # [N_targets]
    num_targets = int(tgt_rows_b.shape[0])
    horizon = batch.horizon
    seq_len = batch.source_seq_len
    device = raw_x.device

    if num_targets == 0:
        return GroupedForecastSupervision(
            target_future=torch.empty((0, horizon), dtype=raw_x.dtype, device=device),
            loss_mask=torch.empty((0, horizon), dtype=torch.bool, device=device),
            num_valid_targets=torch.zeros((), dtype=torch.int64, device=device),
        )

    k_idx = torch.arange(horizon, device=device, dtype=torch.int64)[None, :]  # [1, horizon]
    src_t = batch.origin[tgt_rows_b, None] + k_idx  # [N_targets, horizon]
    in_bounds = (src_t >= 0) & (src_t < seq_len)  # [N_targets, horizon]
    if seq_len > 0:
        safe_t = src_t.clamp(min=0, max=seq_len - 1)
        # Direct 3D gather avoids allocating full [N_targets, L] intermediate rows at L = 1M.
        raw_vals = raw_x[tgt_rows_b[:, None], tgt_rows_c[:, None], safe_t]  # [N_targets, horizon]
        raw_obs = contract.obs_mask[tgt_rows_b[:, None], tgt_rows_c[:, None], safe_t]  # [N_targets, horizon]
        is_fin = torch.isfinite(raw_vals) if raw_vals.is_floating_point() else torch.ones_like(raw_obs)
        loss_mask = in_bounds & raw_obs & is_fin  # [N_targets, horizon]
    else:
        raw_vals = torch.zeros((num_targets, horizon), dtype=raw_x.dtype, device=device)
        loss_mask = torch.zeros((num_targets, horizon), dtype=torch.bool, device=device)

    filled = torch.where(loss_mask, raw_vals, torch.full_like(raw_vals, fill_f))
    num_valid = loss_mask.sum().to(dtype=torch.int64)
    return GroupedForecastSupervision(
        target_future=filled,
        loss_mask=loss_mask,
        num_valid_targets=num_valid,
    )


def build_v2_ciproto_compatible_pipeline(
    *,
    seq_len: int = 256,
    history_len: int = 128,
    num_targets: int = 4,
    freq: str = "h",
    start_year_range: tuple[int, int] = (2000, 2025),
    roles: Sequence[str] = (
        "genuine_driver",
        "genuine_driver",
        "confounded_proxy",
        "consequence",
        "indirect_cause",
        "independent_decoy",
    ),
    driver_families: Sequence[str] = SUPPORTED_DRIVER_FAMILIES,
    effect_modes: Sequence[str] = SUPPORTED_EFFECT_MODES,
    origin_frac_range: tuple[float, float] = (0.35, 0.75),
    enable_lead: bool = True,
    with_coupling: bool = True,
    active_channels_range: tuple[int, int] | None = None,
    permute_channels: bool = True,
    p_future_cut: float = 0.0,
    target_encode_mode: Literal["history_only", "causal_expanding"] | None = None,
    prior_weight: float = 10.0,
    cat_num_classes_range: tuple[int, int] = (3, 12),
    pad_calendar_channels: bool = False,
) -> SynthPipeline:
    """Build an Aionoscope v2 ``ci-proto``-compatible ``SynthPipeline``.

    Combines ``CalendarProfileNode`` (+ synchronized discrete calendar covariates),
    variable active target width, opt-in ``"categorical"`` + binary + continuous
    drivers via ``LinkedDriversNode``, ``CalendarCovariateMergeNode``,
    ``CovariateEffectsNode``, ``HistoryCropNode``, ``CovariateForecastNode``,
    optional ``FutureCutoffView`` -> optional ``TargetEncodeCategoricalView`` ->
    optional ``VariatePermutationView``.

    Note:
        Deliberately **omits** ``NormalizeView`` so ``to_grouped_forecast_batch``
        owns the single reversible ``(loc, scale, use_arcsinh)`` normalization.
    """
    from ..views.artifacts import (
        FutureCutoffView,
        TargetEncodeCategoricalView,
        VariatePermutationView,
    )
    from ..views.base import ViewChain
    from ..views.dense import DenseLatentView

    if not (0.0 <= p_future_cut <= 1.0):
        raise ValueError(f"p_future_cut must lie in [0, 1], got {p_future_cut}.")
    if target_encode_mode is not None and target_encode_mode not in (
        "history_only",
        "causal_expanding",
    ):
        raise ValueError(
            "target_encode_mode must be None, 'history_only', or 'causal_expanding', "
            f"got {target_encode_mode!r}."
        )

    eff_active_range = (
        active_channels_range if active_channels_range is not None else (1, num_targets)
    )
    ops: list[Any] = [
        CalendarProfileNode(
            seq_len=seq_len,
            history_len=history_len,
            channels=num_targets,
            freq=freq,
            start_year_range=start_year_range,
            emit_calendar_covariates=True,
            pad_to_max_channels=pad_calendar_channels,
        ),
        VariableChannelCountNode(
            min_channels=eff_active_range[0],
            max_channels=eff_active_range[1],
        ),
    ]
    if with_coupling and num_targets > 1:
        ops.append(
            PackedMixtureNode(
                families={
                    "identity": IdentityCouplingNode(),
                    "linear": LinearFactorCouplingNode(mode="power_law"),
                    "functional": FunctionalCouplingNode(max_lag=4, history_len=history_len),
                    "scm": CausalLaggedSCMNode(
                        history_len=history_len, num_hops=2, min_lag=1, max_lag=8
                    ),
                    "coint": CointegrationCouplingNode(
                        preserve_residuals=True, history_len=history_len
                    ),
                    "regime": RegimeCouplingNode(lag=2),
                },
                output_keys={"latent", "channel_contract"},
                family_key="coupling_family_id",
                history_len=history_len,
            )
        )
    ops.extend(
        [
            LinkedDriversNode(
                seq_len=seq_len,
                history_len=history_len,
                roles=roles,
                families=driver_families,
                origin_frac_range=origin_frac_range,
                cat_num_classes_range=cat_num_classes_range,
            ),
            CalendarCovariateMergeNode(),
            CovariateEffectsNode(
                history_len=history_len,
                modes=effect_modes,
                enable_lead=enable_lead,
            ),
            HistoryCropNode(history_len=history_len),
            CovariateForecastNode(),
        ]
    )
    process = ProcessGraph(
        name="V2CiProtoCompatibleProcess",
        outputs={"latent", "channel_contract"},
        base_meta={
            "seq_len": seq_len,
            "history_len": history_len,
            "num_targets": num_targets,
            "num_regular_covariates": len(roles),
            "freq": freq,
            "active_channels_range": list(eff_active_range),
            "permute_channels": bool(permute_channels),
            "target_encode_mode": target_encode_mode,
        },
        graph=ops,
    )

    clean_steps: list[Any] = [DenseLatentView()]
    if target_encode_mode is not None:
        clean_steps.append(
            TargetEncodeCategoricalView(
                prior_weight=prior_weight,
                mode=target_encode_mode,
                max_valid_code=cat_num_classes_range[1],
            )
        )
    if permute_channels:
        clean_steps.append(VariatePermutationView(share_across_views=True))
    views: dict[str, Any] = {
        "clean": clean_steps[0] if len(clean_steps) == 1 else ViewChain(*clean_steps)
    }

    if p_future_cut > 0.0:
        cutoff_steps: list[Any] = [
            DenseLatentView(),
            FutureCutoffView(p_future_cut=p_future_cut),
        ]
        if target_encode_mode is not None:
            cutoff_steps.append(
                TargetEncodeCategoricalView(
                    prior_weight=prior_weight,
                    mode=target_encode_mode,
                    max_valid_code=cat_num_classes_range[1],
                )
            )
        if permute_channels:
            cutoff_steps.append(VariatePermutationView(share_across_views=True))
        views["cutoff"] = ViewChain(*cutoff_steps)

    return SynthPipeline(process=process, views=views)
