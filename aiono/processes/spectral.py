"""Layer-1 domain-agnostic spectral primitives and pre-crop RF process nodes.

Layer 1 primitives (domain-agnostic):
    - ``PhaseModulatorOp``: ``float64`` phase integrator (``cumsum`` +
      ``remainder(_, 2π)``) with single-carrier, harmonic-stack, and
      orthogonal-carrier-grid modes.
    - ``CausalLinearMemoryOp``: causal direct-feedthrough left-padded FIR filter
      (chunked ``unfold + einsum``) with cumulative summed history tracking
      ``H_req = sum(L_i - 1)``.

Layer 3 pre-crop RF facades (strictly ``saw_text=False``, clean-room DSP):
    - ``RFModulationNode``: noise-floor-first multi-emitter complex baseband
      generator supporting ``ook``, ``ask4``, ``gfsk``, ``msk`` (1REC),
      ``bpsk``, ``qpsk``, ``qam16`` (causal ``float64`` RRC with analytical
      removable singularities and analytic OOK moment correction), ``fhss``,
      ``lora_css`` (orthogonal ``BT = 2^SF`` with integer ``osr = 4``), and
      ``ofdm`` (batched ``ifft`` + CP + guard subcarriers), neutral
      ``EventBatch`` (``type_names=["rf_burst"]``, ``emitter_id`` in params),
      and ``do(emitter)`` via ``InterventionSpec`` (explicit ``node_name``,
      modes ``"zero"`` and ``"scale"`` in Phase S1).
    - ``RFMultipathNode``: pre-crop Rayleigh / Rician (channel-level K-factor
      over total scattered power) unit-gain complex multipath FIR enforcing
      pair-aligned I/Q contracts and summed history ``H >= sum(L_i - 1)``.

Lean: ``lean/Aiono/Spectral/RF.lean``.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from ..core.events import EventBatch, EventSchema
from ..core.rng import rng_derive_seed
from ..core.types import ChannelContract, InterventionSpec
from ..core.utils import utils_invalidate_oracle_meta
from ._scan import _autocast_device_type, _fp32_no_autocast
from ._tier1_common import (
    emit_root_outputs,
    record_tier1_meta,
    sample_normalized_probs,
    sample_uniform_range,
    validate_range,
    validate_tier1_dims,
    validate_unique_names,
)
from .graph import (
    ProcessNode,
    ProcessState,
    _collect_spectral_required_history_len,
    _derive_host_seed_from_rng,
    _record_required_history_len,
)

SUPPORTED_RF_MODULATIONS: tuple[str, ...] = (
    "ook",
    "ask4",
    "gfsk",
    "msk",
    "bpsk",
    "qpsk",
    "qam16",
    "fhss",
    "lora_css",
    "ofdm",
)
_SUPPORTED_S1_INTERVENTION_MODES: tuple[str, ...] = ("zero", "scale")
_TWO_PI: float = 2.0 * math.pi
_SPECTRAL_HISTORY_META_KEY: str = "_spectral_required_history_len"
# Semantic-neutral event schema so EventStreamView never exposes modulation labels (R5).
_RF_EVENT_SCHEMA = EventSchema(
    type_names=["rf_burst"],
    param_names=["emitter_id", "duration", "active"],
    time_unit="samples",
)
_MAX_UNFOLD_ELEMENTS: int = 16_000_000
_LORA_BW: float = 0.25  # exact integer OSR = 4 samples/chip so BT = 2^SF (orthogonal tones)
_LORA_OSR: int = 4


def validate_iq_pair_contract(contract: ChannelContract, *, name: str) -> None:
    """Enforce even ``C = 2M`` and pair-aligned masks/cutoffs across ``(2m, 2m + 1)``."""
    channels = int(contract.channel_mask.shape[1])
    if channels % 2 != 0:
        raise ValueError(
            f"{name} requires even channel count C=2M for stacked I/Q contracts, got C={channels}."
        )
    assert contract.is_categorical is not None
    checks = []
    fields = (
        ("channel_mask", contract.channel_mask),
        ("target_mask", contract.target_mask),
        ("known_future_mask", contract.known_future_mask),
        ("is_binary", contract.is_binary),
        ("is_categorical", contract.is_categorical),
        ("future_cutoff", contract.future_cutoff),
        ("obs_mask", contract.obs_mask),
    )
    for _, tensor in fields:
        checks.append(torch.any(tensor[:, 0::2, ...] != tensor[:, 1::2, ...]))
    flags = torch.stack(checks)
    if bool(torch.any(flags).item()):
        flag_list = flags.tolist()
        for idx, (field_name, _) in enumerate(fields):
            if flag_list[idx]:
                raise ValueError(
                    f"{name} requires pair-aligned {field_name} across I/Q channels (2m, 2m+1)."
                )


def record_causal_memory_history(meta: dict[str, Any], kernel_len: int) -> int:
    """Cumulatively accumulate ``H_req = sum(L_i - 1)`` across cascaded causal FIRs."""
    if isinstance(kernel_len, bool) or not isinstance(kernel_len, int) or kernel_len < 1:
        raise ValueError(f"kernel_len must be an int >= 1, got {kernel_len!r}.")
    prev = _collect_spectral_required_history_len(meta)
    total = prev + (kernel_len - 1)
    meta[_SPECTRAL_HISTORY_META_KEY] = total
    _record_required_history_len(meta, total)
    return total


def collect_causal_memory_history(meta: dict[str, Any]) -> int:
    """Recursively return the cumulative causal FIR history requirement in ``meta``."""
    return _collect_spectral_required_history_len(meta)


def design_rrc_fir_fp64(
    beta: torch.Tensor | float,
    samples_per_symbol: int,
    span_symbols: int,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Construct causal unit-energy ``float64`` root-raised-cosine FIR taps.

    Handles both removable singularities analytically (``u = 0`` and
    ``|4 * beta * u| = 1``) and normalizes each filter strictly by its own
    L2 norm so ``sum(|h|^2) == 1.0`` (independent of any input signal).
    """
    if isinstance(samples_per_symbol, bool) or not isinstance(samples_per_symbol, int) or samples_per_symbol < 2:
        raise ValueError(
            f"samples_per_symbol must be an int >= 2, got {samples_per_symbol!r}."
        )
    if isinstance(span_symbols, bool) or not isinstance(span_symbols, int) or span_symbols < 2:
        raise ValueError(f"span_symbols must be an int >= 2, got {span_symbols!r}.")

    is_scalar = not isinstance(beta, torch.Tensor)
    beta_t = (
        torch.tensor(float(beta), dtype=torch.float64, device=device)
        if is_scalar
        else beta.to(dtype=torch.float64)
    )
    if device is not None and beta_t.device != device:
        beta_t = beta_t.to(device=device)
    if not bool(torch.isfinite(beta_t).all().item()) or bool(
        ((beta_t <= 0.0) | (beta_t > 1.0)).any().item()
    ):
        raise ValueError("RRC roll-off factor beta must be finite and strictly in (0, 1].")

    num_taps = span_symbols * samples_per_symbol + 1
    center = 0.5 * float(num_taps - 1)
    tap_idx = torch.arange(num_taps, dtype=torch.float64, device=beta_t.device)  # [L]
    u = (tap_idx - center) / float(samples_per_symbol)  # [L]

    beta_exp = beta_t[..., None]  # [..., 1]
    u_exp = u.reshape(*([1] * beta_t.ndim), num_taps)  # [1..., L]

    four_beta_u = 4.0 * beta_exp * u_exp  # [..., L]
    is_zero = u_exp.abs() < 1e-12
    is_sing = (four_beta_u.abs() - 1.0).abs() < 1e-9

    safe_u = torch.where(is_zero, torch.ones_like(u_exp), u_exp)
    safe_den_factor = torch.where(
        is_sing, torch.ones_like(four_beta_u), 1.0 - four_beta_u.square()
    )
    numerator = torch.sin(math.pi * safe_u * (1.0 - beta_exp)) + four_beta_u * torch.cos(
        math.pi * safe_u * (1.0 + beta_exp)
    )
    denominator = math.pi * safe_u * safe_den_factor
    general_val = numerator / denominator

    zero_val = 1.0 - beta_exp + (4.0 * beta_exp / math.pi)
    sing_angle = math.pi / (4.0 * beta_exp)
    sing_val = (beta_exp / math.sqrt(2.0)) * (
        (1.0 + 2.0 / math.pi) * torch.sin(sing_angle)
        + (1.0 - 2.0 / math.pi) * torch.cos(sing_angle)
    )

    taps = torch.where(is_zero, zero_val.expand_as(general_val), general_val)
    taps = torch.where(is_sing, sing_val.expand_as(general_val), taps)
    energy = taps.square().sum(dim=-1, keepdim=True).clamp(min=1e-24)
    return taps / torch.sqrt(energy)


def design_causal_gaussian_pulse_fp64(
    bt: torch.Tensor | float,
    samples_per_symbol: int,
    span_symbols: int,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Construct causal unit-area ``float64`` Gaussian 1REC frequency pulse taps.

    Returns ``rect_T * h_Gauss`` normalized so ``sum(g) == 1.0``; drive with a
    symbol-spaced impulse train scaled by ``samples_per_symbol`` (NOT held NRZ).
    """
    if isinstance(samples_per_symbol, bool) or not isinstance(samples_per_symbol, int) or samples_per_symbol < 2:
        raise ValueError(
            f"samples_per_symbol must be an int >= 2, got {samples_per_symbol!r}."
        )
    if isinstance(span_symbols, bool) or not isinstance(span_symbols, int) or span_symbols < 2:
        raise ValueError(f"span_symbols must be an int >= 2, got {span_symbols!r}.")

    is_scalar = not isinstance(bt, torch.Tensor)
    bt_t = (
        torch.tensor(float(bt), dtype=torch.float64, device=device)
        if is_scalar
        else bt.to(dtype=torch.float64)
    )
    if device is not None and bt_t.device != device:
        bt_t = bt_t.to(device=device)
    if not bool(torch.isfinite(bt_t).all().item()) or bool((bt_t <= 0.0).any().item()):
        raise ValueError("Gaussian pulse BT product must be finite and > 0.")

    num_taps = span_symbols * samples_per_symbol + 1
    center = 0.5 * float(num_taps - 1)
    tap_idx = torch.arange(num_taps, dtype=torch.float64, device=bt_t.device)  # [L]
    u = (tap_idx - center) / float(samples_per_symbol)  # [L]
    alpha = math.sqrt(2.0 / math.log(2.0)) * math.pi * bt_t[..., None]  # [..., 1]
    u_exp = u.reshape(*([1] * bt_t.ndim), num_taps)  # [1..., L]
    taps = 0.5 * (torch.erf(alpha * (u_exp + 0.5)) - torch.erf(alpha * (u_exp - 0.5)))  # [..., L]
    area = taps.sum(dim=-1, keepdim=True).clamp(min=1e-24)
    return taps / area


class PhaseModulatorOp(nn.Module):
    """Domain-agnostic ``float64`` phase integrator and AM/FM/PM carrier modulator.

    Integrates instantaneous frequency (in cycles/sample) in ``float64`` via
    ``cumsum`` followed by ``remainder(_, 2π)`` with ``torch.amp.autocast``
    disabled. Returns ``(re, im)`` tensors without complex CUDA kernels.

    Lean: ``lean/Aiono/Spectral/RF.lean`` (mod-``2π`` phase-wrap invariance and
    step continuity bound ``|phi_t - phi_{t-1}| <= 2π f_max``).
    """

    def __init__(
        self,
        *,
        mode: Literal["single", "harmonic_stack", "carrier_grid"] = "single",
        num_harmonics: int | None = None,
        ortho_normalize: bool = True,
    ) -> None:
        super().__init__()
        if mode not in ("single", "harmonic_stack", "carrier_grid"):
            raise ValueError(
                "PhaseModulatorOp mode must be 'single', 'harmonic_stack', or 'carrier_grid', "
                f"got {mode!r}."
            )
        if mode == "harmonic_stack":
            if isinstance(num_harmonics, bool) or not isinstance(num_harmonics, int) or num_harmonics < 1:
                raise ValueError(
                    "PhaseModulatorOp(mode='harmonic_stack') requires integer num_harmonics >= 1, "
                    f"got {num_harmonics!r}."
                )
        if not isinstance(ortho_normalize, bool):
            raise TypeError(
                f"ortho_normalize must be a bool, got {type(ortho_normalize).__name__}."
            )
        self.mode = mode
        self.num_harmonics = num_harmonics
        self.ortho_normalize = ortho_normalize

    def forward(
        self,
        inst_freq: torch.Tensor | None = None,
        *,
        phase0: torch.Tensor | None = None,
        phase_offset: torch.Tensor | None = None,
        amp: torch.Tensor | None = None,
        carrier_freqs: torch.Tensor | None = None,
        seq_len: int | None = None,
        time_offset: int = 0,
        harmonic_weights: torch.Tensor | None = None,
        out_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Modulate in ``float64`` and return ``(re, im)`` of shape ``[..., T]``."""
        if isinstance(time_offset, bool) or not isinstance(time_offset, int) or time_offset < 0:
            raise ValueError(f"time_offset must be a non-negative int, got {time_offset!r}.")
        if time_offset != 0 and self.mode != "carrier_grid":
            raise ValueError(
                f"PhaseModulatorOp time_offset={time_offset} is only supported in "
                "mode='carrier_grid'."
            )

        if self.mode == "carrier_grid":
            if carrier_freqs is None or not isinstance(carrier_freqs, torch.Tensor) or carrier_freqs.ndim != 1:
                raise ValueError(
                    "PhaseModulatorOp(mode='carrier_grid') requires 1-D tensor carrier_freqs [K]."
                )
            if carrier_freqs.is_complex() or not carrier_freqs.is_floating_point():
                raise TypeError(
                    f"carrier_freqs must be real floating-point, got {carrier_freqs.dtype}."
                )
            num_carriers = int(carrier_freqs.shape[0])
            if num_carriers < 1:
                raise ValueError("carrier_freqs must contain at least 1 carrier.")
            device = carrier_freqs.device
            if seq_len is None:
                if amp is not None and amp.ndim >= 2:
                    seq_len = int(amp.shape[-1])
                elif phase_offset is not None and phase_offset.ndim >= 2:
                    seq_len = int(phase_offset.shape[-1])
                else:
                    raise ValueError(
                        "PhaseModulatorOp(mode='carrier_grid') requires seq_len or [..., K, T] amp/phase_offset."
                    )
            if seq_len == 0:
                lead_shapes: list[tuple[int, ...]] = []
                if amp is not None and amp.ndim >= 2:
                    lead_shapes.append(tuple(amp.shape[:-2]))
                if phase_offset is not None and phase_offset.ndim >= 2:
                    lead_shapes.append(tuple(phase_offset.shape[:-2]))
                if phase0 is not None and phase0.ndim >= 1:
                    if phase0.shape[-1] not in (1, num_carriers):
                        raise ValueError(
                            f"PhaseModulatorOp(mode='carrier_grid') phase0 last dim must be 1 or "
                            f"{num_carriers}, got shape {tuple(phase0.shape)}."
                        )
                    lead_shapes.append(tuple(phase0.shape[:-1]))
                lead = torch.broadcast_shapes(*lead_shapes) if lead_shapes else ()
                empty = torch.empty((*lead, 0), dtype=out_dtype, device=device)
                return empty, empty.clone()
            with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
                t_idx = torch.arange(seq_len, device=device, dtype=torch.float64) + float(time_offset)  # [T]
                freqs_f64 = carrier_freqs.to(dtype=torch.float64)  # [K]
                raw_phase = _TWO_PI * (freqs_f64[:, None] * t_idx[None, :])  # [K, T]
                if phase0 is not None:
                    raw_phase = raw_phase + phase0.to(dtype=torch.float64)[..., None]
                if phase_offset is not None:
                    raw_phase = raw_phase + phase_offset.to(dtype=torch.float64)
                wrapped = torch.remainder(raw_phase, _TWO_PI)  # [..., K, T]
                if amp is not None:
                    amp_w = amp.to(dtype=torch.float64)
                    re_k = amp_w * torch.cos(wrapped)
                    im_k = amp_w * torch.sin(wrapped)
                else:
                    re_k = torch.cos(wrapped)
                    im_k = torch.sin(wrapped)
                scale = (1.0 / math.sqrt(float(num_carriers))) if self.ortho_normalize else 1.0
                re_sum = re_k.sum(dim=-2) * scale  # [..., T]
                im_sum = im_k.sum(dim=-2) * scale  # [..., T]
                return re_sum.to(dtype=out_dtype), im_sum.to(dtype=out_dtype)

        if inst_freq is None or not isinstance(inst_freq, torch.Tensor):
            raise TypeError(
                f"PhaseModulatorOp(mode={self.mode!r}) requires Tensor inst_freq [..., T]."
            )
        if inst_freq.is_complex() or not inst_freq.is_floating_point():
            raise TypeError(
                f"inst_freq must be a real floating-point tensor, got {inst_freq.dtype}."
            )
        if inst_freq.ndim < 1:
            raise ValueError(
                f"inst_freq must have at least 1 dimension [..., T], got {tuple(inst_freq.shape)}."
            )
        device = inst_freq.device
        out_seq_len = int(inst_freq.shape[-1])
        if out_seq_len == 0:
            empty = torch.empty(inst_freq.shape, dtype=out_dtype, device=device)
            return empty, empty.clone()

        with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
            freq_f64 = inst_freq.to(dtype=torch.float64)  # [..., T]
            cum_cycles = torch.cumsum(freq_f64, dim=-1)  # [..., T]
            base_phase = _TWO_PI * cum_cycles  # [..., T]

            if self.mode == "single":
                if phase0 is not None:
                    p0_f64 = phase0.to(dtype=torch.float64)
                    if p0_f64.ndim == 0:
                        base_phase = base_phase + p0_f64
                    elif p0_f64.shape == freq_f64.shape[:-1]:
                        base_phase = base_phase + p0_f64[..., None]
                    elif p0_f64.shape == freq_f64.shape:
                        base_phase = base_phase + p0_f64
                    else:
                        raise ValueError(
                            f"phase0 shape {tuple(p0_f64.shape)} is incompatible with "
                            f"inst_freq shape {tuple(freq_f64.shape)}."
                        )
                if phase_offset is not None:
                    base_phase = base_phase + phase_offset.to(dtype=torch.float64)
                wrapped = torch.remainder(base_phase, _TWO_PI)  # [..., T]
                re = torch.cos(wrapped)
                im = torch.sin(wrapped)
                if amp is not None:
                    amp_w = amp.to(dtype=torch.float64)
                    re = re * amp_w
                    im = im * amp_w
                return re.to(dtype=out_dtype), im.to(dtype=out_dtype)

            # mode == "harmonic_stack"
            assert self.num_harmonics is not None
            harm_idx = torch.arange(
                1, self.num_harmonics + 1, dtype=torch.float64, device=device
            )  # [H]
            if phase0 is not None:
                p0_f64 = phase0.to(dtype=torch.float64)
                if p0_f64.ndim == 0:
                    base_phase = base_phase + p0_f64
                    harm_phase = base_phase[..., None, :] * harm_idx[:, None]  # [..., H, T]
                elif p0_f64.shape == freq_f64.shape[:-1]:
                    base_phase = base_phase + p0_f64[..., None]
                    harm_phase = base_phase[..., None, :] * harm_idx[:, None]  # [..., H, T]
                elif p0_f64.shape == (*freq_f64.shape[:-1], self.num_harmonics):
                    harm_phase = (
                        base_phase[..., None, :] * harm_idx[:, None]
                        + p0_f64[..., :, None]
                    )  # [..., H, T]
                else:
                    raise ValueError(
                        f"Harmonic-stack phase0 shape {tuple(p0_f64.shape)} must be scalar, "
                        f"{tuple(freq_f64.shape[:-1])}, or "
                        f"{(*freq_f64.shape[:-1], self.num_harmonics)}."
                    )
            else:
                harm_phase = base_phase[..., None, :] * harm_idx[:, None]  # [..., H, T]

            if phase_offset is not None:
                harm_phase = harm_phase + phase_offset.to(dtype=torch.float64)
            wrapped = torch.remainder(harm_phase, _TWO_PI)  # [..., H, T]
            if harmonic_weights is not None:
                if harmonic_weights.shape != (self.num_harmonics,):
                    raise ValueError(
                        f"harmonic_weights shape {tuple(harmonic_weights.shape)} must match "
                        f"({self.num_harmonics},)."
                    )
                weights = harmonic_weights.to(dtype=torch.float64, device=device)
            else:
                weights = torch.full(
                    (self.num_harmonics,),
                    1.0 / math.sqrt(float(self.num_harmonics)),
                    dtype=torch.float64,
                    device=device,
                )
            w_shape = (*([1] * (wrapped.ndim - 2)), self.num_harmonics, 1)
            re_sum = (torch.cos(wrapped) * weights.reshape(w_shape)).sum(dim=-2)  # [..., T]
            im_sum = (torch.sin(wrapped) * weights.reshape(w_shape)).sum(dim=-2)  # [..., T]
            if amp is not None:
                amp_w = amp.to(dtype=torch.float64)
                re_sum = re_sum * amp_w
                im_sum = im_sum * amp_w
            return re_sum.to(dtype=out_dtype), im_sum.to(dtype=out_dtype)


class CausalLinearMemoryOp(nn.Module):
    """Causal left-padded FIR filter (direct feedthrough ``d = 0..L-1``) via chunked ``unfold + einsum``.

    Computes ``y[..., t] = sum_{d=0}^{L-1} h[..., d] * x[..., t - d]`` with
    left-only zero padding (zero symmetric advance, zero circular wrap-around).
    Supports real or explicit ``(re, im)`` complex filtering and tracks exact
    required pre-crop history ``H_req = L - 1``.

    Lean: ``lean/Aiono/Spectral/RF.lean`` (cascaded FIR history sufficiency
    ``H >= sum(L_i - 1)``).
    """

    def __init__(self, *, max_unfold_elements: int = _MAX_UNFOLD_ELEMENTS) -> None:
        super().__init__()
        if isinstance(max_unfold_elements, bool) or not isinstance(max_unfold_elements, int) or max_unfold_elements < 1:
            raise ValueError(
                f"max_unfold_elements must be a positive int, got {max_unfold_elements!r}."
            )
        self.max_unfold_elements = max_unfold_elements

    @staticmethod
    def required_history_len(kernel_len: int) -> int:
        """Return ``max(0, kernel_len - 1)`` required history samples for one FIR stage."""
        if isinstance(kernel_len, bool) or not isinstance(kernel_len, int) or kernel_len < 1:
            raise ValueError(f"kernel_len must be an int >= 1, got {kernel_len!r}.")
        return kernel_len - 1

    def _apply_real_fir(
        self,
        signal: torch.Tensor,
        kernel: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, channels, seq_len = signal.shape
        kernel_len = int(kernel.shape[-1])
        if kernel.ndim == 1:
            k_rev = kernel.flip(-1).reshape(1, 1, kernel_len).expand(batch_size, channels, kernel_len)
        elif kernel.ndim == 2:
            if kernel.shape[0] != channels:
                raise ValueError(
                    f"2-D kernel shape {tuple(kernel.shape)} must match C={channels}."
                )
            k_rev = kernel.flip(-1)[None, :, :].expand(batch_size, channels, kernel_len)
        elif kernel.ndim == 3:
            if kernel.shape[:2] != (batch_size, channels):
                raise ValueError(
                    f"3-D kernel shape {tuple(kernel.shape)} must match {(batch_size, channels, kernel_len)}."
                )
            k_rev = kernel.flip(-1)
        else:
            raise ValueError(
                f"CausalLinearMemoryOp kernel must have shape [L], [C, L], or [B, C, L], "
                f"got {tuple(kernel.shape)}."
            )

        if seq_len == 0:
            return torch.empty_like(signal)
        if kernel_len == 1:
            return signal * k_rev[:, :, :1]

        left_pad = kernel_len - 1
        padded = F.pad(signal, (left_pad, 0))  # [B, C, T + L - 1]
        elems_per_step = max(1, batch_size * channels * kernel_len)
        chunk_len = max(1, min(seq_len, self.max_unfold_elements // elems_per_step))
        if chunk_len >= seq_len:
            windows = padded.unfold(dimension=-1, size=kernel_len, step=1)  # [B, C, T, L]
            return torch.einsum("bctl,bcl->bct", windows, k_rev)  # [B, C, T]

        chunks: list[torch.Tensor] = []
        for start in range(0, seq_len, chunk_len):
            end = min(seq_len, start + chunk_len)
            slice_pad = padded[:, :, start : end + left_pad]  # [B, C, chunk + L - 1]
            windows = slice_pad.unfold(dimension=-1, size=kernel_len, step=1)  # [B, C, chunk, L]
            chunks.append(torch.einsum("bctl,bcl->bct", windows, k_rev))
        return torch.cat(chunks, dim=-1)  # [B, C, T]

    def forward(
        self,
        x_re: torch.Tensor,
        h_re: torch.Tensor,
        x_im: torch.Tensor | None = None,
        h_im: torch.Tensor | None = None,
        *,
        use_float64: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply causal direct-feedthrough real or complex FIR filtering."""
        if x_re.ndim != 3:
            raise ValueError(
                f"CausalLinearMemoryOp expects x_re [B, C, T], got {tuple(x_re.shape)}."
            )
        for name, tensor in (("x_re", x_re), ("h_re", h_re)):
            if tensor.is_complex() or not tensor.is_floating_point():
                raise TypeError(f"{name} must be real floating-point, got {tensor.dtype}.")
        if h_re.ndim not in (1, 2, 3) or int(h_re.shape[-1]) < 1:
            raise ValueError(
                f"h_re must have shape [L], [C, L], or [B, C, L] with L >= 1, got {tuple(h_re.shape)}."
            )
        is_complex = (x_im is not None) or (h_im is not None)
        if x_im is not None:
            if x_im.is_complex() or not x_im.is_floating_point():
                raise TypeError(f"x_im must be real floating-point, got {x_im.dtype}.")
            if x_im.shape != x_re.shape:
                raise ValueError(
                    f"x_im shape {tuple(x_im.shape)} must match x_re shape {tuple(x_re.shape)}."
                )
            if x_im.device != x_re.device:
                raise ValueError(
                    f"x_im device {x_im.device} does not match x_re device {x_re.device}."
                )
        if h_im is not None:
            if h_im.is_complex() or not h_im.is_floating_point():
                raise TypeError(f"h_im must be real floating-point, got {h_im.dtype}.")
            if h_im.shape != h_re.shape:
                raise ValueError(
                    f"h_im shape {tuple(h_im.shape)} must match h_re shape {tuple(h_re.shape)}."
                )
            if h_im.device != h_re.device:
                raise ValueError(
                    f"h_im device {h_im.device} does not match h_re device {h_re.device}."
                )

        out_dtype = torch.result_type(x_re, h_re)
        if x_im is not None:
            out_dtype = torch.promote_types(out_dtype, x_im.dtype)
        if h_im is not None:
            out_dtype = torch.promote_types(out_dtype, h_im.dtype)
        work_dtype = torch.float64 if use_float64 else torch.promote_types(torch.float32, out_dtype)

        with torch.amp.autocast(device_type=_autocast_device_type(x_re.device), enabled=False):
            xr = x_re.to(dtype=work_dtype)  # [B, C, T]
            hr = h_re.to(dtype=work_dtype, device=x_re.device)  # [..., L]
            if not is_complex:
                return self._apply_real_fir(xr, hr).to(dtype=out_dtype)

            xi = torch.zeros_like(xr) if x_im is None else x_im.to(dtype=work_dtype)
            hi = (
                torch.zeros_like(hr)
                if h_im is None
                else h_im.to(dtype=work_dtype, device=x_re.device)
            )
            y_re = self._apply_real_fir(xr, hr) - self._apply_real_fir(xi, hi)
            y_im = self._apply_real_fir(xr, hi) + self._apply_real_fir(xi, hr)
            return y_re.to(dtype=out_dtype), y_im.to(dtype=out_dtype)


def _sample_int_in_range(
    pair: tuple[int, int],
    *,
    rng: torch.Generator,
    device: torch.device,
) -> int:
    low, high = pair
    if low == high:
        return low
    val = torch.randint(low, high + 1, (1,), generator=rng, device=device, dtype=torch.int64)
    return int(val.item())


def _ook_rrc_power_factor_fp64(rrc_taps: torch.Tensor, sps: int) -> torch.Tensor:
    """Exact steady-state mean power for unit-power OOK shaped by ``sqrt(sps) * rrc_taps``.

    For OOK symbols in ``{0, sqrt(2)}`` (``Var(a) = 1/2``, ``|E[a]|^2 = 1/2``):
    ``P = Var(a) * sum(h_n^2) + |E[a]|^2 * sum_{r=0}^{S-1} (sum_j h_{r + jS})^2``.
    Purely a function of the static filter taps (zero signal leakage).
    """
    batch_size, num_taps = rrc_taps.shape
    num_poly = math.ceil(num_taps / sps)
    pad_len = num_poly * sps - num_taps
    padded = F.pad(rrc_taps, (0, pad_len)) if pad_len > 0 else rrc_taps  # [B, num_poly * sps]
    poly = padded.reshape(batch_size, num_poly, sps)  # [B, P, S]
    poly_energy = poly.sum(dim=1).square().sum(dim=-1)  # [B]
    return 0.5 * rrc_taps.square().sum(dim=-1) + 0.5 * poly_energy  # [B]


def _sample_rrc_waveform(
    mod_name: str,
    batch_size: int,
    total_len: int,
    *,
    sps: int,
    rrc_span_symbols: int,
    rrc_beta_range: tuple[float, float],
    carrier_freq: torch.Tensor,
    burst_start: torch.Tensor,
    burst_dur: torch.Tensor,
    fir_op: CausalLinearMemoryOp,
    mod_op: PhaseModulatorOp,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate unit-nominal-power pulse-shaped linear modulation (causal ``fp64`` RRC)."""
    num_taps = rrc_span_symbols * sps + 1
    num_syms = math.ceil((total_len + sps) / sps)
    sym_offset = torch.randint(
        0, sps, (batch_size,), generator=rng, device=device, dtype=torch.int64
    )  # [B]

    if mod_name == "ook":
        bits = torch.randint(
            0, 2, (batch_size, num_syms), generator=rng, device=device, dtype=torch.int64
        )
        sym_re = bits.to(dtype=torch.float32) * math.sqrt(2.0)  # E[|s|^2] = 1
        sym_im = torch.zeros_like(sym_re)
    elif mod_name == "ask4":
        levels = torch.tensor([-3.0, -1.0, 1.0, 3.0], device=device) / math.sqrt(5.0)
        idx = torch.randint(0, 4, (batch_size, num_syms), generator=rng, device=device)
        sym_re = levels[idx]
        sym_im = torch.zeros_like(sym_re)
    elif mod_name == "bpsk":
        bits = torch.randint(0, 2, (batch_size, num_syms), generator=rng, device=device)
        sym_re = bits.to(dtype=torch.float32) * 2.0 - 1.0
        sym_im = torch.zeros_like(sym_re)
    elif mod_name == "qpsk":
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        bits_i = torch.randint(0, 2, (batch_size, num_syms), generator=rng, device=device)
        bits_q = torch.randint(0, 2, (batch_size, num_syms), generator=rng, device=device)
        sym_re = (bits_i.to(dtype=torch.float32) * 2.0 - 1.0) * inv_sqrt2
        sym_im = (bits_q.to(dtype=torch.float32) * 2.0 - 1.0) * inv_sqrt2
    else:
        levels = torch.tensor([-3.0, -1.0, 1.0, 3.0], device=device) / math.sqrt(10.0)
        idx_i = torch.randint(0, 4, (batch_size, num_syms), generator=rng, device=device)
        idx_q = torch.randint(0, 4, (batch_size, num_syms), generator=rng, device=device)
        sym_re = levels[idx_i]
        sym_im = levels[idx_q]

    ext_len = num_syms * sps
    imp_re = torch.zeros((batch_size, ext_len), dtype=torch.float32, device=device)
    imp_im = torch.zeros((batch_size, ext_len), dtype=torch.float32, device=device)
    scale_sps = math.sqrt(float(sps))
    imp_re[:, ::sps] = sym_re * scale_sps
    imp_im[:, ::sps] = sym_im * scale_sps

    t_grid = torch.arange(total_len, device=device, dtype=torch.int64)[None, :]  # [1, T]
    gather_idx = t_grid + sym_offset[:, None]  # [B, T]
    base_re = torch.gather(imp_re, dim=1, index=gather_idx)
    base_im = torch.gather(imp_im, dim=1, index=gather_idx)

    env = (t_grid >= burst_start[:, None]) & (t_grid < (burst_start + burst_dur)[:, None])
    env_f = env.to(dtype=torch.float32)
    base_re = base_re * env_f
    base_im = base_im * env_f

    beta = sample_uniform_range(
        rrc_beta_range, (batch_size,), rng=rng, device=device, dtype=torch.float64
    )  # [B]
    rrc_taps = design_rrc_fir_fp64(beta, sps, rrc_span_symbols, device=device)  # [B, L_rrc]
    y_re, y_im = fir_op(
        base_re[:, None, :],
        rrc_taps[:, None, :],
        base_im[:, None, :],
        None,
        use_float64=True,
    )
    y_re_2d = y_re.squeeze(1).to(dtype=torch.float64)
    y_im_2d = y_im.squeeze(1).to(dtype=torch.float64)
    if mod_name == "ook":
        p_ook = _ook_rrc_power_factor_fp64(rrc_taps, sps).clamp(min=1e-12)  # [B]
        inv_rms = torch.rsqrt(p_ook)[:, None]
        y_re_2d = y_re_2d * inv_rms
        y_im_2d = y_im_2d * inv_rms
    y_re_f32 = y_re_2d.to(dtype=torch.float32)
    y_im_f32 = y_im_2d.to(dtype=torch.float32)

    phase0 = sample_uniform_range(
        (0.0, _TWO_PI), (batch_size,), rng=rng, device=device, dtype=torch.float64
    )
    inst_freq = carrier_freq[:, None].expand(batch_size, total_len)
    c_re, c_im = mod_op(inst_freq, phase0=phase0, out_dtype=torch.float32)
    out_re = y_re_f32 * c_re - y_im_f32 * c_im
    out_im = y_re_f32 * c_im + y_im_f32 * c_re
    actual_bw = ((1.0 + beta) / float(sps)).to(dtype=torch.float32)  # [B]
    return out_re, out_im, num_taps - 1, carrier_freq, actual_bw, beta.to(dtype=torch.float32)


def _sample_cpm_waveform(
    mod_name: str,
    batch_size: int,
    total_len: int,
    *,
    sps: int,
    g_span_symbols: int,
    gfsk_bt_range: tuple[float, float],
    carrier_freq: torch.Tensor,
    burst_start: torch.Tensor,
    burst_dur: torch.Tensor,
    fir_op: CausalLinearMemoryOp,
    mod_op: PhaseModulatorOp,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate unit-modulus continuous-phase 1REC ``msk`` or Gaussian-filtered ``gfsk``."""
    num_syms = math.ceil((total_len + sps) / sps)
    sym_offset = torch.randint(
        0, sps, (batch_size,), generator=rng, device=device, dtype=torch.int64
    )  # [B]
    bits = torch.randint(0, 2, (batch_size, num_syms), generator=rng, device=device)
    nrz = bits.to(dtype=torch.float32) * 2.0 - 1.0  # [B, num_syms]
    t_grid = torch.arange(total_len, device=device, dtype=torch.int64)[None, :]  # [1, T]
    env_pre = (t_grid >= burst_start[:, None]) & (t_grid < (burst_start + burst_dur)[:, None])

    if mod_name == "msk":
        # True 1REC MSK: rectangular frequency plateau directly (+/- 0.25 / sps cycles/sample).
        held = nrz.repeat_interleave(sps, dim=1)  # [B, num_syms * sps]
        shaped = torch.gather(held, dim=1, index=t_grid + sym_offset[:, None]) * env_pre.to(
            dtype=torch.float32
        )  # [B, T]
        filter_tail = 0
        bt_out = torch.full((batch_size,), float("nan"), dtype=torch.float32, device=device)
        actual_bw = torch.full((batch_size,), 1.5 / float(sps), dtype=torch.float32, device=device)
    else:
        # True GFSK: design_causal_gaussian_pulse_fp64 already integrates rect_T * h_Gauss;
        # drive it with an sps-scaled symbol-spaced impulse train (zero double-rectangle filtering).
        ext_len = num_syms * sps
        imp = torch.zeros((batch_size, ext_len), dtype=torch.float32, device=device)
        imp[:, ::sps] = nrz * float(sps)
        base_imp = torch.gather(imp, dim=1, index=t_grid + sym_offset[:, None]) * env_pre.to(
            dtype=torch.float32
        )
        bt = sample_uniform_range(
            gfsk_bt_range, (batch_size,), rng=rng, device=device, dtype=torch.float64
        )
        taps = design_causal_gaussian_pulse_fp64(bt, sps, g_span_symbols, device=device)[:, None, :]
        filter_tail = int(taps.shape[-1]) - 1
        shaped = fir_op(base_imp[:, None, :], taps, use_float64=True).squeeze(1)
        bt_out = bt.to(dtype=torch.float32)
        actual_bw = torch.full((batch_size,), 1.2 / float(sps), dtype=torch.float32, device=device)

    inst_freq = carrier_freq[:, None].to(dtype=torch.float64) + (
        0.25 / float(sps)
    ) * shaped.to(dtype=torch.float64)  # h = 0.5 -> +/- pi/2 rad per symbol
    phase0 = sample_uniform_range(
        (0.0, _TWO_PI), (batch_size,), rng=rng, device=device, dtype=torch.float64
    )
    out_re, out_im = mod_op(inst_freq, phase0=phase0, out_dtype=torch.float32)
    env_post = (t_grid >= burst_start[:, None]) & (
        t_grid < (burst_start + burst_dur + filter_tail)[:, None]
    )
    env_post_f = env_post.to(dtype=torch.float32)
    return out_re * env_post_f, out_im * env_post_f, filter_tail, carrier_freq, actual_bw, bt_out


def _sample_fhss_waveform(
    batch_size: int,
    total_len: int,
    *,
    sps: int,
    num_hops: int,
    carrier_freq: torch.Tensor,
    burst_start: torch.Tensor,
    burst_dur: torch.Tensor,
    mod_op: PhaseModulatorOp,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate phase-continuous frequency-hopping spread-spectrum waveform."""
    hop_len = max(sps, total_len // max(1, num_hops))
    n_slots = math.ceil((total_len + hop_len) / hop_len)
    hop_grid = torch.linspace(-0.2, 0.2, steps=max(2, num_hops), device=device, dtype=torch.float64)
    hop_idx = torch.randint(
        0, hop_grid.shape[0], (batch_size, n_slots), generator=rng, device=device
    )
    hop_freqs = hop_grid[hop_idx].repeat_interleave(hop_len, dim=1)
    sym_offset = torch.randint(
        0, hop_len, (batch_size,), generator=rng, device=device, dtype=torch.int64
    )
    t_grid = torch.arange(total_len, device=device, dtype=torch.int64)[None, :]
    freq_offset = torch.gather(hop_freqs, dim=1, index=t_grid + sym_offset[:, None])
    eff_fc = carrier_freq * 0.5  # [B], keeps hop band safely inside (-0.5, 0.5)
    inst_freq = eff_fc[:, None].to(dtype=torch.float64) + freq_offset
    phase0 = sample_uniform_range(
        (0.0, _TWO_PI), (batch_size,), rng=rng, device=device, dtype=torch.float64
    )
    out_re, out_im = mod_op(inst_freq, phase0=phase0, out_dtype=torch.float32)
    env = (t_grid >= burst_start[:, None]) & (t_grid < (burst_start + burst_dur)[:, None])
    env_f = env.to(dtype=torch.float32)
    eff_bw = torch.full((batch_size,), 0.4, dtype=torch.float32, device=device)
    return out_re * env_f, out_im * env_f, eff_fc, eff_bw


def _sample_lora_css_waveform(
    batch_size: int,
    total_len: int,
    *,
    sf: int,
    carrier_freq: torch.Tensor,
    burst_start: torch.Tensor,
    burst_dur: torch.Tensor,
    mod_op: PhaseModulatorOp,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate phase-continuous LoRa-style CSS waveform (``BT = 2^SF``, ``osr = 4``).

    Note: oversampled wrapped discrete chirps have small non-zero off-diagonal
    cross-correlation at low SF (distinct from ideal symbol-rate ``1/B`` dechirping).
    """
    num_chips = 1 << sf
    chirp_len = num_chips * _LORA_OSR  # BW * T_sym = 0.25 * 4 * 2^SF == 2^SF
    num_syms = math.ceil((total_len + chirp_len) / chirp_len)
    sym_vals = torch.randint(
        0, num_chips, (batch_size, num_syms), generator=rng, device=device, dtype=torch.int64
    )
    sym_offset = torch.randint(
        0, chirp_len, (batch_size,), generator=rng, device=device, dtype=torch.int64
    )
    t_grid = torch.arange(total_len, device=device, dtype=torch.int64)[None, :]
    shifted = t_grid + sym_offset[:, None]
    sym_pos = torch.div(shifted, chirp_len, rounding_mode="floor")
    sample_in_chirp = torch.remainder(shifted, chirp_len)
    cur_sym = torch.gather(sym_vals, dim=1, index=sym_pos)
    frac = torch.remainder(
        sample_in_chirp + cur_sym * _LORA_OSR, chirp_len
    ).to(dtype=torch.float64) / float(chirp_len)
    eff_fc = carrier_freq * 0.4
    inst_freq = eff_fc[:, None].to(dtype=torch.float64) + _LORA_BW * (frac - 0.5)
    phase0 = sample_uniform_range(
        (0.0, _TWO_PI), (batch_size,), rng=rng, device=device, dtype=torch.float64
    )
    out_re, out_im = mod_op(inst_freq, phase0=phase0, out_dtype=torch.float32)
    env = (t_grid >= burst_start[:, None]) & (t_grid < (burst_start + burst_dur)[:, None])
    env_f = env.to(dtype=torch.float32)
    eff_bw = torch.full((batch_size,), _LORA_BW, dtype=torch.float32, device=device)
    return out_re * env_f, out_im * env_f, eff_fc, eff_bw


def _sample_ofdm_waveform(
    batch_size: int,
    total_len: int,
    *,
    n_fft: int,
    cp_len: int,
    guard_subcarriers: int,
    carrier_freq: torch.Tensor,
    burst_start: torch.Tensor,
    burst_dur: torch.Tensor,
    mod_op: PhaseModulatorOp,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate unit-nominal-power OFDM waveform via batched ``ifft`` with CP and guard bands."""
    sym_len = n_fft + cp_len
    num_syms = math.ceil((total_len + sym_len) / sym_len)
    half = n_fft // 2
    pos_bins = torch.arange(1, half - guard_subcarriers, device=device, dtype=torch.int64)
    neg_bins = torch.arange(
        n_fft - half + 1 + guard_subcarriers, n_fft, device=device, dtype=torch.int64
    )
    active_bins = torch.cat([pos_bins, neg_bins], dim=0)
    num_active = int(active_bins.shape[0])
    if num_active < 2:
        raise ValueError(
            f"OFDM configuration n_fft={n_fft}, guard_subcarriers={guard_subcarriers} "
            f"leaves only {num_active} active subcarriers (need >= 2)."
        )

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    bits_i = torch.randint(0, 2, (batch_size, num_syms, num_active), generator=rng, device=device)
    bits_q = torch.randint(0, 2, (batch_size, num_syms, num_active), generator=rng, device=device)
    qpsk_re = (bits_i.to(dtype=torch.float32) * 2.0 - 1.0) * inv_sqrt2
    qpsk_im = (bits_q.to(dtype=torch.float32) * 2.0 - 1.0) * inv_sqrt2

    spec = torch.zeros((batch_size, num_syms, n_fft), dtype=torch.complex64, device=device)
    spec[:, :, active_bins] = torch.complex(qpsk_re, qpsk_im)
    time_sym = torch.fft.ifft(spec, n=n_fft, dim=-1, norm="ortho") * math.sqrt(
        float(n_fft) / float(num_active)
    )
    with_cp = torch.cat([time_sym[:, :, -cp_len:], time_sym], dim=-1) if cp_len > 0 else time_sym
    stream_re = with_cp.real.reshape(batch_size, num_syms * sym_len)
    stream_im = with_cp.imag.reshape(batch_size, num_syms * sym_len)

    sym_offset = torch.randint(
        0, sym_len, (batch_size,), generator=rng, device=device, dtype=torch.int64
    )
    t_grid = torch.arange(total_len, device=device, dtype=torch.int64)[None, :]
    gather_idx = t_grid + sym_offset[:, None]
    base_re = torch.gather(stream_re, dim=1, index=gather_idx)
    base_im = torch.gather(stream_im, dim=1, index=gather_idx)

    max_fc = max(0.0, float(guard_subcarriers) / float(n_fft) * 0.5)
    fc_scale = (max_fc / 0.25) if max_fc > 0.0 else 0.0
    eff_fc = carrier_freq * fc_scale  # [B]
    phase0 = sample_uniform_range(
        (0.0, _TWO_PI), (batch_size,), rng=rng, device=device, dtype=torch.float64
    )
    c_re, c_im = mod_op(
        eff_fc[:, None].to(dtype=torch.float64).expand(batch_size, total_len),
        phase0=phase0,
        out_dtype=torch.float32,
    )
    out_re = base_re * c_re - base_im * c_im
    out_im = base_re * c_im + base_im * c_re

    env = (t_grid >= burst_start[:, None]) & (t_grid < (burst_start + burst_dur)[:, None])
    env_f = env.to(dtype=torch.float32)
    eff_bw = torch.full(
        (batch_size,), float(n_fft - 2 * guard_subcarriers) / float(n_fft), dtype=torch.float32, device=device
    )
    return out_re * env_f, out_im * env_f, eff_fc, eff_bw


class RFModulationNode(ProcessNode):
    """Pre-crop noise-floor-first multi-emitter complex baseband RF generator.

    Emits ``latent: float32[B, 2, H + L]`` (channel 0 = ``I``, channel 1 = ``Q``),
    paired ``ChannelContract``, semantic-neutral ``EventBatch``
    (``type_names=["rf_burst"]``, ``emitter_id`` in params), and per-sample
    metadata in ``tier1_params[node_name]`` (``SuperBatchPool``-sliceable).
    Strictly ``saw_text = False`` and clean-room PyTorch.

    Note: ``sps`` and ``sf`` are drawn once per emitter slot per forward batch
    (shared across rows of that call, including one ``SuperBatchPool`` super-batch)
    and logged in ``tier1_params``.

    Lean: ``lean/Aiono/Spectral/RF.lean``.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        num_emitters_range: tuple[int, int] = (1, 1),
        modulations: tuple[str, ...] = SUPPORTED_RF_MODULATIONS,
        modulation_probs: tuple[float, ...] | None = None,
        samples_per_symbol_range: tuple[int, int] = (4, 8),
        snr_db_range: tuple[float, float] = (0.0, 20.0),
        noise_floor_std_range: tuple[float, float] = (0.05, 0.25),
        carrier_freq_range: tuple[float, float] = (-0.2, 0.2),
        burst_prob: float = 0.5,
        burst_duty_range: tuple[float, float] = (0.3, 0.85),
        rrc_beta_range: tuple[float, float] = (0.2, 0.5),
        rrc_span_symbols: int = 6,
        gfsk_bt_range: tuple[float, float] = (0.3, 0.5),
        fhss_num_hops: int = 8,
        lora_sf_range: tuple[int, int] = (6, 8),
        ofdm_n_fft: int = 64,
        ofdm_cp_len: int = 16,
        ofdm_guard_subcarriers: int = 8,
        emit_labels: bool = False,
        out_key: str = "latent",
        events_key: str | None = "events",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "RFModulationNode",
    ) -> None:
        super().__init__()
        if not isinstance(node_name, str) or not node_name:
            raise ValueError(f"node_name must be a non-empty string, got {node_name!r}.")
        self.total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=2)
        self.seq_len = seq_len
        self.history_len = history_len

        k_min, k_max = num_emitters_range
        if (
            isinstance(k_min, bool)
            or isinstance(k_max, bool)
            or not isinstance(k_min, int)
            or not isinstance(k_max, int)
            or k_min < 1
            or k_max < k_min
        ):
            raise ValueError(
                f"num_emitters_range must be ints with 1 <= k_min <= k_max, got {num_emitters_range!r}."
            )
        self.k_min = k_min
        self.k_max = k_max

        validate_unique_names(
            tuple(modulations),
            allowed=SUPPORTED_RF_MODULATIONS,
            context="RFModulationNode.modulations",
        )
        self.modulations = tuple(modulations)
        probs = sample_normalized_probs(
            modulation_probs,
            len(self.modulations),
            name="RFModulationNode.modulation_probs",
        )
        self.register_buffer("modulation_probs", probs)

        sps_lo, sps_hi = samples_per_symbol_range
        if (
            isinstance(sps_lo, bool)
            or isinstance(sps_hi, bool)
            or not isinstance(sps_lo, int)
            or not isinstance(sps_hi, int)
            or sps_lo < 2
            or sps_hi < sps_lo
        ):
            raise ValueError(
                f"samples_per_symbol_range must be ints with 2 <= lo <= hi, got {samples_per_symbol_range!r}."
            )
        self.samples_per_symbol_range = (sps_lo, sps_hi)

        self.snr_db_range = validate_range(snr_db_range, name="snr_db_range")
        self.noise_floor_std_range = validate_range(
            noise_floor_std_range, name="noise_floor_std_range", positive=True
        )
        self.carrier_freq_range = validate_range(carrier_freq_range, name="carrier_freq_range")
        if self.carrier_freq_range[0] < -0.35 or self.carrier_freq_range[1] > 0.35:
            raise ValueError(
                f"carrier_freq_range must lie in [-0.35, 0.35] cycles/sample, got {self.carrier_freq_range}."
            )
        if not (0.0 <= float(burst_prob) <= 1.0):
            raise ValueError(f"burst_prob must lie in [0, 1], got {burst_prob!r}.")
        self.burst_prob = float(burst_prob)
        self.burst_duty_range = validate_range(burst_duty_range, name="burst_duty_range", positive=True)
        if self.burst_duty_range[1] > 1.0:
            raise ValueError(f"burst_duty_range high must be <= 1.0, got {self.burst_duty_range}.")

        self.rrc_beta_range = validate_range(rrc_beta_range, name="rrc_beta_range", positive=True)
        if self.rrc_beta_range[1] > 1.0:
            raise ValueError(f"rrc_beta_range high must be <= 1.0, got {self.rrc_beta_range}.")
        if isinstance(rrc_span_symbols, bool) or not isinstance(rrc_span_symbols, int) or rrc_span_symbols < 2:
            raise ValueError(f"rrc_span_symbols must be an int >= 2, got {rrc_span_symbols!r}.")
        self.rrc_span_symbols = rrc_span_symbols

        self.gfsk_bt_range = validate_range(gfsk_bt_range, name="gfsk_bt_range", positive=True)
        if isinstance(fhss_num_hops, bool) or not isinstance(fhss_num_hops, int) or fhss_num_hops < 2:
            raise ValueError(f"fhss_num_hops must be an int >= 2, got {fhss_num_hops!r}.")
        self.fhss_num_hops = fhss_num_hops

        sf_lo, sf_hi = lora_sf_range
        if (
            isinstance(sf_lo, bool)
            or isinstance(sf_hi, bool)
            or not isinstance(sf_lo, int)
            or not isinstance(sf_hi, int)
            or sf_lo < 2
            or sf_hi < sf_lo
            or sf_hi > 12
        ):
            raise ValueError(
                f"lora_sf_range must be ints with 2 <= lo <= hi <= 12, got {lora_sf_range!r}."
            )
        self.lora_sf_range = (sf_lo, sf_hi)

        if isinstance(ofdm_n_fft, bool) or not isinstance(ofdm_n_fft, int) or ofdm_n_fft < 8:
            raise ValueError(f"ofdm_n_fft must be an int >= 8, got {ofdm_n_fft!r}.")
        if (
            isinstance(ofdm_cp_len, bool)
            or not isinstance(ofdm_cp_len, int)
            or ofdm_cp_len < 0
            or ofdm_cp_len > ofdm_n_fft
        ):
            raise ValueError(
                f"ofdm_cp_len must be an int in [0, ofdm_n_fft={ofdm_n_fft}], got {ofdm_cp_len!r}."
            )
        if (
            isinstance(ofdm_guard_subcarriers, bool)
            or not isinstance(ofdm_guard_subcarriers, int)
            or ofdm_guard_subcarriers < 0
        ):
            raise ValueError(
                f"ofdm_guard_subcarriers must be an int >= 0, got {ofdm_guard_subcarriers!r}."
            )
        half = ofdm_n_fft // 2
        num_pos = max(0, (half - ofdm_guard_subcarriers) - 1)
        num_neg = max(0, ofdm_n_fft - (ofdm_n_fft - half + 1 + ofdm_guard_subcarriers))
        if num_pos + num_neg < 2:
            raise ValueError(
                f"ofdm_n_fft={ofdm_n_fft} with guard_subcarriers={ofdm_guard_subcarriers} "
                "must leave at least 2 active subcarriers."
            )
        self.ofdm_n_fft = ofdm_n_fft
        self.ofdm_cp_len = ofdm_cp_len
        self.ofdm_guard_subcarriers = ofdm_guard_subcarriers

        if not isinstance(emit_labels, bool):
            raise TypeError(f"emit_labels must be a bool, got {type(emit_labels).__name__}.")
        self.emit_labels = emit_labels
        self.out_key = out_key
        self.events_key = events_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name
        self._fir_op = CausalLinearMemoryOp()
        self._mod_op = PhaseModulatorOp(mode="single")

        req_h = self._required_filter_len() - 1
        if self.history_len < req_h:
            raise ValueError(
                f"{self.node_name} history_len={self.history_len} is insufficient for "
                f"pulse-shaping FIR requirement {req_h} "
                f"(max filter length {req_h + 1})."
            )

    def _required_filter_len(self) -> int:
        uses_fir = any(m in ("ook", "ask4", "bpsk", "qpsk", "qam16", "gfsk") for m in self.modulations)
        if uses_fir:
            return self.rrc_span_symbols * self.samples_per_symbol_range[1] + 1
        return 1

    def _matched_interventions(
        self,
        state: ProcessState,
    ) -> dict[int, list[InterventionSpec]]:
        by_emitter: dict[int, list[InterventionSpec]] = {}
        if not state.interventions:
            return by_emitter
        matched = False
        for spec in state.interventions:
            if spec.node_name is None:
                raise ValueError(
                    f"{self.node_name} requires explicit InterventionSpec.node_name "
                    f"(got node_name=None for target_channel={spec.target_channel}); "
                    f"set node_name={self.node_name!r} to avoid silent no-op interventions."
                )
            if spec.node_name != self.node_name:
                continue
            matched = True
            if spec.target_channel >= self.k_max:
                raise ValueError(
                    f"InterventionSpec.target_channel={spec.target_channel} out of range "
                    f"for {self.node_name} with K_max={self.k_max}."
                )
            if spec.mode == "permute_batch":
                if state.meta.get("_in_packed_subbatch") is True:
                    raise ValueError(
                        "InterventionSpec(mode='permute_batch') cannot execute inside a "
                        "PackedMixtureNode sub-batch."
                    )
                raise ValueError(
                    f"{self.node_name} supports InterventionSpec modes "
                    f"{_SUPPORTED_S1_INTERVENTION_MODES} in Phase S1; got mode={spec.mode!r}."
                )
            if spec.mode not in _SUPPORTED_S1_INTERVENTION_MODES:
                raise ValueError(
                    f"{self.node_name} supports InterventionSpec modes "
                    f"{_SUPPORTED_S1_INTERVENTION_MODES} in Phase S1; got mode={spec.mode!r}."
                )
            start = 0 if spec.t_start is None else spec.t_start
            end = self.total_len if spec.t_end is None else spec.t_end
            if start > self.total_len or end > self.total_len:
                raise ValueError(
                    f"InterventionSpec window [{start}, {end}) exceeds total_len={self.total_len}."
                )
            by_emitter.setdefault(spec.target_channel, []).append(spec)
        if matched:
            tracked = state.meta.setdefault("_matched_intervention_nodes", [])
            if self.node_name not in tracked:
                tracked.append(self.node_name)
        return by_emitter

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Sample multi-emitter IQ baseband signal with noise-floor-first causal power."""
        self._record_seed(state, rng)
        if state.meta.get("_history_cropped") is True:
            raise ValueError(
                f"{self.node_name} cannot run after HistoryCropNode; place RF roots strictly "
                "pre-crop (R2)."
            )
        batch_size = state.batch_size
        device = state.device
        total_len = self.total_len
        # Advance cleanly when a caller reuses rng outside graph-owned fresh splits.
        base_seed = _derive_host_seed_from_rng(rng, state, salt=71001, device=device)

        # Step 1 (R1): draw noise floor FIRST and independently of all emitters.
        rng_noise = torch.Generator(device=device).manual_seed(rng_derive_seed(base_seed, 1001))
        noise_floor_std = sample_uniform_range(
            self.noise_floor_std_range, (batch_size,), rng=rng_noise, device=device, dtype=torch.float32
        )  # [B]

        # Step 2 (R7): validate and register explicit node_name interventions.
        interventions_by_emitter = self._matched_interventions(state)

        # Step 3: draw emitter counts independently.
        rng_count = torch.Generator(device=device).manual_seed(rng_derive_seed(base_seed, 1002))
        if self.k_min == self.k_max:
            num_emitters = torch.full((batch_size,), self.k_min, dtype=torch.int64, device=device)
        else:
            num_emitters = torch.randint(
                self.k_min, self.k_max + 1, (batch_size,), generator=rng_count, device=device, dtype=torch.int64
            )
        emitter_idx_grid = torch.arange(self.k_max, device=device, dtype=torch.int64)[None, :]
        emitter_mask = emitter_idx_grid < num_emitters[:, None]  # [B, K_max]

        total_re = torch.zeros((batch_size, total_len), dtype=torch.float32, device=device)
        total_im = torch.zeros((batch_size, total_len), dtype=torch.float32, device=device)
        t_grid = torch.arange(total_len, device=device, dtype=torch.int64)[None, :]

        mod_global_ids = torch.tensor(
            [SUPPORTED_RF_MODULATIONS.index(m) for m in self.modulations],
            dtype=torch.int64,
            device=device,
        )
        probs = self.modulation_probs.to(device=device, dtype=torch.float32)

        all_mod_ids = torch.full((batch_size, self.k_max), -1, dtype=torch.int64, device=device)
        all_snr_db = torch.zeros((batch_size, self.k_max), dtype=torch.float32, device=device)
        all_carrier_freq = torch.zeros((batch_size, self.k_max), dtype=torch.float32, device=device)
        all_bandwidth = torch.zeros((batch_size, self.k_max), dtype=torch.float32, device=device)
        all_rrc_beta = torch.full((batch_size, self.k_max), float("nan"), dtype=torch.float32, device=device)
        all_gfsk_bt = torch.full((batch_size, self.k_max), float("nan"), dtype=torch.float32, device=device)
        all_intervened = torch.zeros((batch_size, self.k_max), dtype=torch.bool, device=device)
        all_sps: list[int] = []
        all_sf: list[int] = []

        event_times = torch.zeros((batch_size, self.k_max), dtype=torch.float32, device=device)
        event_type_ids = torch.zeros((batch_size, self.k_max), dtype=torch.int64, device=device)
        event_params = torch.zeros((batch_size, self.k_max, 3), dtype=torch.float32, device=device)
        event_mask = emitter_mask.clone()

        max_filter_tail_seen = 0

        # Step 4 (R7): unconditionally draw all K_max emitters from isolated streams.
        for em_idx in range(self.k_max):
            rng_em = torch.Generator(device=device).manual_seed(
                rng_derive_seed(base_seed, 2000 + em_idx)
            )
            em_active = emitter_mask[:, em_idx]  # [B]
            sps = _sample_int_in_range(self.samples_per_symbol_range, rng=rng_em, device=device)
            sf = _sample_int_in_range(self.lora_sf_range, rng=rng_em, device=device)
            all_sps.append(sps)
            all_sf.append(sf)

            local_mod_choice = torch.multinomial(
                probs.expand(batch_size, -1), num_samples=1, replacement=True, generator=rng_em
            ).squeeze(1)
            global_mod_id = mod_global_ids[local_mod_choice]
            snr_db = sample_uniform_range(
                self.snr_db_range, (batch_size,), rng=rng_em, device=device, dtype=torch.float32
            )
            carrier_freq = sample_uniform_range(
                self.carrier_freq_range, (batch_size,), rng=rng_em, device=device, dtype=torch.float32
            )
            is_bursty = (
                torch.rand((batch_size,), generator=rng_em, device=device, dtype=torch.float32)
                < self.burst_prob
            )
            duty = sample_uniform_range(
                self.burst_duty_range, (batch_size,), rng=rng_em, device=device, dtype=torch.float32
            )
            burst_dur_raw = (duty * float(total_len)).to(dtype=torch.int64).clamp(min=1, max=total_len)
            burst_dur = torch.where(is_bursty, burst_dur_raw, torch.full_like(burst_dur_raw, total_len))
            max_start = (total_len - burst_dur).clamp(min=0)
            u_start = torch.rand((batch_size,), generator=rng_em, device=device, dtype=torch.float32)
            burst_start = torch.floor(u_start * (max_start.to(dtype=torch.float32) + 1.0)).to(
                dtype=torch.int64
            ).clamp(max=total_len - 1)
            burst_start = torch.where(is_bursty, burst_start, torch.zeros_like(burst_start))

            em_re = torch.zeros((batch_size, total_len), dtype=torch.float32, device=device)
            em_im = torch.zeros((batch_size, total_len), dtype=torch.float32, device=device)
            em_eff_fc = carrier_freq.clone()
            em_eff_bw = torch.full((batch_size,), 1.0 / float(sps), dtype=torch.float32, device=device)
            em_tail = torch.zeros((batch_size,), dtype=torch.int64, device=device)

            for local_idx, mod_name in enumerate(self.modulations):
                rng_mod = torch.Generator(device=device).manual_seed(
                    rng_derive_seed(base_seed, 3000 + em_idx * 32 + local_idx)
                )
                row_sel = local_mod_choice == local_idx
                if not bool(row_sel.any().item()):
                    continue
                row_idx = torch.nonzero(row_sel, as_tuple=False).squeeze(1)
                sub_b = int(row_idx.shape[0])
                sub_fc = carrier_freq.index_select(0, row_idx)
                sub_bs = burst_start.index_select(0, row_idx)
                sub_bd = burst_dur.index_select(0, row_idx)
                if mod_name in ("ook", "ask4", "bpsk", "qpsk", "qam16"):
                    sub_re, sub_im, tail, eff_fc, eff_bw, beta_sub = _sample_rrc_waveform(
                        mod_name,
                        sub_b,
                        total_len,
                        sps=sps,
                        rrc_span_symbols=self.rrc_span_symbols,
                        rrc_beta_range=self.rrc_beta_range,
                        carrier_freq=sub_fc,
                        burst_start=sub_bs,
                        burst_dur=sub_bd,
                        fir_op=self._fir_op,
                        mod_op=self._mod_op,
                        rng=rng_mod,
                        device=device,
                    )
                    max_filter_tail_seen = max(max_filter_tail_seen, tail)
                    em_tail[row_idx] = tail
                    all_rrc_beta[row_idx, em_idx] = beta_sub
                elif mod_name in ("gfsk", "msk"):
                    sub_re, sub_im, tail, eff_fc, eff_bw, bt_sub = _sample_cpm_waveform(
                        mod_name,
                        sub_b,
                        total_len,
                        sps=sps,
                        g_span_symbols=self.rrc_span_symbols,
                        gfsk_bt_range=self.gfsk_bt_range,
                        carrier_freq=sub_fc,
                        burst_start=sub_bs,
                        burst_dur=sub_bd,
                        fir_op=self._fir_op,
                        mod_op=self._mod_op,
                        rng=rng_mod,
                        device=device,
                    )
                    max_filter_tail_seen = max(max_filter_tail_seen, tail)
                    em_tail[row_idx] = tail
                    all_gfsk_bt[row_idx, em_idx] = bt_sub
                elif mod_name == "fhss":
                    sub_re, sub_im, eff_fc, eff_bw = _sample_fhss_waveform(
                        sub_b,
                        total_len,
                        sps=sps,
                        num_hops=self.fhss_num_hops,
                        carrier_freq=sub_fc,
                        burst_start=sub_bs,
                        burst_dur=sub_bd,
                        mod_op=self._mod_op,
                        rng=rng_mod,
                        device=device,
                    )
                elif mod_name == "lora_css":
                    sub_re, sub_im, eff_fc, eff_bw = _sample_lora_css_waveform(
                        sub_b,
                        total_len,
                        sf=sf,
                        carrier_freq=sub_fc,
                        burst_start=sub_bs,
                        burst_dur=sub_bd,
                        mod_op=self._mod_op,
                        rng=rng_mod,
                        device=device,
                    )
                else:
                    sub_re, sub_im, eff_fc, eff_bw = _sample_ofdm_waveform(
                        sub_b,
                        total_len,
                        n_fft=self.ofdm_n_fft,
                        cp_len=self.ofdm_cp_len,
                        guard_subcarriers=self.ofdm_guard_subcarriers,
                        carrier_freq=sub_fc,
                        burst_start=sub_bs,
                        burst_dur=sub_bd,
                        mod_op=self._mod_op,
                        rng=rng_mod,
                        device=device,
                    )
                em_re[row_idx] = sub_re
                em_im[row_idx] = sub_im
                em_eff_fc[row_idx] = eff_fc
                em_eff_bw[row_idx] = eff_bw

            # Analytic noise-floor-first amplitude: P_k = sigma^2 * 10^(SNR_k / 10).
            amp_scale = noise_floor_std * torch.pow(10.0, snr_db / 20.0)
            active_scale = torch.where(em_active, amp_scale, torch.zeros_like(amp_scale))
            em_re = em_re * active_scale[:, None]
            em_im = em_im * active_scale[:, None]

            survives = torch.ones((batch_size, total_len), dtype=torch.bool, device=device)
            for spec in interventions_by_emitter.get(em_idx, ()):
                t_start = 0 if spec.t_start is None else spec.t_start
                t_end = total_len if spec.t_end is None else spec.t_end
                if t_start >= t_end:
                    continue
                all_intervened[:, em_idx] = em_active
                t_active = (t_grid >= t_start) & (t_grid < t_end)
                if spec.mode == "zero":
                    em_re = torch.where(t_active, torch.zeros_like(em_re), em_re)
                    em_im = torch.where(t_active, torch.zeros_like(em_im), em_im)
                    survives = survives & ~t_active
                else:
                    em_re = torch.where(t_active, em_re * spec.value, em_re)
                    em_im = torch.where(t_active, em_im * spec.value, em_im)
                    if spec.value == 0.0:
                        survives = survives & ~t_active

            total_re = total_re + em_re
            total_im = total_im + em_im

            eff_dur_int = torch.minimum(
                burst_dur + em_tail,
                (total_len - burst_start).clamp(min=0),
            )
            # Track survival over the full pre-crop timeline so upstream multipath
            # can still expand a surviving history burst into the visible window;
            # HistoryCropNode drops events that end at or before history_len when no
            # multipath tail extends past H.
            in_burst = (
                (t_grid >= burst_start[:, None])
                & (t_grid < (burst_start + eff_dur_int)[:, None])
            )
            support = in_burst & survives
            eff_em_active = em_active & support.any(dim=1)
            first_idx = torch.where(support, t_grid, torch.full_like(t_grid, total_len)).amin(dim=1)
            last_idx = torch.where(support, t_grid, torch.full_like(t_grid, -1)).amax(dim=1)
            trimmed_start = torch.where(eff_em_active, first_idx, burst_start)
            trimmed_dur = torch.where(
                eff_em_active,
                (last_idx - first_idx + 1).clamp(min=0),
                torch.zeros_like(eff_dur_int),
            )
            eff_dur = trimmed_dur.to(dtype=torch.float32)
            all_mod_ids[:, em_idx] = torch.where(
                eff_em_active, global_mod_id, torch.full_like(global_mod_id, -1)
            )
            all_snr_db[:, em_idx] = snr_db
            all_carrier_freq[:, em_idx] = em_eff_fc
            all_bandwidth[:, em_idx] = em_eff_bw
            event_mask[:, em_idx] = eff_em_active
            event_times[:, em_idx] = trimmed_start.to(dtype=torch.float32)
            event_params[:, em_idx, 0] = float(em_idx)
            event_params[:, em_idx, 1] = eff_dur
            event_params[:, em_idx, 2] = eff_em_active.to(dtype=torch.float32)

        latent = torch.stack([total_re, total_im], dim=1)  # [B, 2, H + L]
        is_binary = torch.zeros((batch_size, 2), dtype=torch.bool, device=device)
        emit_root_outputs(
            state,
            latent=latent,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
            is_binary=is_binary,
        )

        # Conservative per-row max occupied baseband frequency |f_k| + BW_k / 2 across surviving emitters.
        em_edge = all_carrier_freq.abs() + 0.5 * all_bandwidth  # [B, K_max]
        em_edge_active = torch.where(event_mask, em_edge, torch.zeros_like(em_edge))
        rf_max_occupied_freq = em_edge_active.amax(dim=1)  # [B]

        state.meta["_has_disqualifying_role_meta"] = True
        state.meta["_rf_representation"] = "iq"
        state.meta["_rf_max_occupied_freq"] = float(rf_max_occupied_freq.max().item())
        req_kernel_len = max(self._required_filter_len(), max_filter_tail_seen + 1)
        req_history = record_causal_memory_history(state.meta, req_kernel_len)

        if self.events_key is not None:
            state.data[self.events_key] = EventBatch(
                times=event_times,
                type_ids=event_type_ids,
                params=event_params,
                mask=event_mask,
                schema=_RF_EVENT_SCHEMA,
                meta={"node_name": self.node_name, "time_unit": "samples"},
            )

        eff_emitter_mask = event_mask.clone()
        eff_num_emitters = eff_emitter_mask.sum(dim=1)

        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={
                "representation": "iq",
                "num_iq_pairs": 1,
                "rf_noise_floor_std": noise_floor_std,
                "rf_max_occupied_freq": rf_max_occupied_freq,
                "num_emitters": eff_num_emitters,
                "emitter_mask": eff_emitter_mask,
                "intervened_mask": all_intervened,
                "modulation_ids": all_mod_ids,
                "snr_db": all_snr_db,
                "carrier_freq": all_carrier_freq,
                "bandwidth": all_bandwidth,
                "rrc_beta": all_rrc_beta,
                "gfsk_bt": all_gfsk_bt,
                "samples_per_symbol": all_sps,
                "lora_sf": all_sf,
                "required_history_len": req_history,
                "saw_text": False,
            },
        )

        if self.emit_labels:
            state.y["rf_modulations"] = all_mod_ids
            state.y["rf_emitter_mask"] = eff_emitter_mask
            state.y["rf_snr_db"] = all_snr_db
            state.y["rf_num_emitters"] = eff_num_emitters
            label_names = dict(state.meta.get("label_names", {}))
            label_names["rf_modulations"] = list(SUPPORTED_RF_MODULATIONS)
            state.meta["label_names"] = label_names

        return state


class RFMultipathNode(ProcessNode):
    """Pre-crop unit-gain Rayleigh / Rician complex multipath FIR channel (R2, R3).

    Validates pre-crop ordering (``_history_cropped`` not set), pair-aligned
    I/Q ``ChannelContract`` (preventing unavailable-channel cross-talk), and
    summed causal history budget ``H >= H_upstream + (num_taps - 1)``.

    For Rician fading, ``k_factor_db`` specifies LOS power on tap 0 relative to
    the **total** scattered PDP energy across all taps before per-realization
    normalization ``||h||_2^2 == 1.0``.

    Lean: ``lean/Aiono/Spectral/RF.lean`` (cascaded FIR history sufficiency).
    """

    def __init__(
        self,
        *,
        history_len: int,
        num_taps: int = 8,
        decay_rate_range: tuple[float, float] = (0.3, 1.0),
        k_factor_db_range: tuple[float, float] | None = None,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        events_key: str | None = "events",
        node_name: str = "RFMultipathNode",
    ) -> None:
        super().__init__()
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 0:
            raise ValueError(f"history_len must be a non-negative int, got {history_len!r}.")
        if isinstance(num_taps, bool) or not isinstance(num_taps, int) or num_taps < 1:
            raise ValueError(f"num_taps must be an int >= 1, got {num_taps!r}.")
        self.history_len = history_len
        self.num_taps = num_taps
        self.decay_rate_range = validate_range(decay_rate_range, name="decay_rate_range", positive=True)
        self.k_factor_db_range = (
            None if k_factor_db_range is None else validate_range(k_factor_db_range, name="k_factor_db_range")
        )
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.events_key = events_key
        self.node_name = node_name
        self._fir_op = CausalLinearMemoryOp()

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply causal complex Rayleigh/Rician multipath FIR strictly pre-crop."""
        self._record_seed(state, rng)
        if state.meta.get("_history_cropped") is True:
            raise ValueError(
                f"{self.node_name} cannot run after HistoryCropNode; place memoryful "
                "multipath channels strictly pre-crop (R2)."
            )
        if self.in_key not in state.data:
            raise ValueError(f"{self.node_name} requires '{self.in_key}' in state.data.")
        signal = state.data[self.in_key]
        if not isinstance(signal, torch.Tensor) or signal.ndim != 3:
            raise ValueError(
                f"{self.node_name} expects [B, 2M, H+L] tensor, got {type(signal).__name__} "
                f"with shape {getattr(signal, 'shape', None)}."
            )
        if signal.is_complex() or not signal.is_floating_point():
            raise TypeError(
                f"{self.node_name} expects real floating-point stacked I/Q tensor, got {signal.dtype}."
            )
        batch_size, channels, total_len = signal.shape
        if channels % 2 != 0:
            raise ValueError(
                f"{self.node_name} expects even stacked I/Q channel count 2M, got C={channels}."
            )
        if total_len <= self.history_len:
            raise ValueError(
                f"{self.node_name} signal length {total_len} must exceed history_len={self.history_len}."
            )

        raw_contract: ChannelContract | None = None
        if (
            self.out_key == "latent"
            and "channel_contract" in state.data
            and self.contract_key != "channel_contract"
        ):
            raise ValueError(
                f"{self.node_name} cannot bypass 'channel_contract' validation when writing "
                f"to out_key='latent' (got contract_key={self.contract_key!r})."
            )
        if self.contract_key is not None and self.contract_key in state.data:
            cand = state.data[self.contract_key]
            if not isinstance(cand, ChannelContract):
                raise TypeError(
                    f"{self.node_name} expects '{self.contract_key}' to be a ChannelContract, "
                    f"got {type(cand).__name__}."
                )
            cand.validate_for_signal(signal, name=self.node_name)
            # C1: reject unaligned pair roles/cutoffs/masks before mixing I and Q.
            validate_iq_pair_contract(cand, name=self.node_name)
            raw_contract = cand

        upstream_req = collect_causal_memory_history(state.meta)
        summed_req = upstream_req + (self.num_taps - 1)
        if self.history_len < summed_req:
            raise ValueError(
                f"{self.node_name} history_len={self.history_len} is insufficient for "
                f"cascaded causal FIR requirement {summed_req} "
                f"(upstream={upstream_req} + multipath_tail={self.num_taps - 1})."
            )

        device = signal.device
        num_pairs = channels // 2
        decay = sample_uniform_range(
            self.decay_rate_range, (batch_size, num_pairs), rng=rng, device=device, dtype=torch.float64
        )
        tap_idx = torch.arange(self.num_taps, dtype=torch.float64, device=device)[None, None, :]
        pdp = torch.exp(-decay[:, :, None] * tap_idx)
        pdp = pdp / pdp.sum(dim=-1, keepdim=True).clamp(min=1e-24)  # total scattered energy = 1
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        raw_re = torch.randn(
            (batch_size, num_pairs, self.num_taps), generator=rng, device=device, dtype=torch.float64
        ) * inv_sqrt2
        raw_im = torch.randn(
            (batch_size, num_pairs, self.num_taps), generator=rng, device=device, dtype=torch.float64
        ) * inv_sqrt2
        sqrt_pdp = torch.sqrt(pdp)
        h_re = raw_re * sqrt_pdp
        h_im = raw_im * sqrt_pdp

        k_factor_db: torch.Tensor | None = None
        if self.k_factor_db_range is not None:
            k_factor_db = sample_uniform_range(
                self.k_factor_db_range, (batch_size, num_pairs), rng=rng, device=device, dtype=torch.float64
            )
            k_lin = torch.pow(10.0, k_factor_db / 10.0)
            los_phase = sample_uniform_range(
                (0.0, _TWO_PI), (batch_size, num_pairs), rng=rng, device=device, dtype=torch.float64
            )
            # Channel-level K-factor: LOS power = K/(K+1), total scattered power = 1/(K+1).
            los_amp = torch.sqrt(k_lin / (k_lin + 1.0))
            scat_scale = torch.sqrt(1.0 / (k_lin + 1.0))
            h_re = h_re * scat_scale[:, :, None]
            h_im = h_im * scat_scale[:, :, None]
            h_re[:, :, 0] = h_re[:, :, 0] + los_amp * torch.cos(los_phase)
            h_im[:, :, 0] = h_im[:, :, 0] + los_amp * torch.sin(los_phase)

        tap_energy = (h_re.square() + h_im.square()).sum(dim=-1, keepdim=True).clamp(min=1e-24)
        inv_norm = torch.rsqrt(tap_energy)
        h_re = h_re * inv_norm
        h_im = h_im * inv_norm

        x_re = signal[:, 0::2, :]
        x_im = signal[:, 1::2, :]
        y_re, y_im = self._fir_op(x_re, h_re, x_im, h_im, use_float64=True)
        out = torch.empty_like(signal)
        out[:, 0::2, :] = y_re.to(dtype=signal.dtype)
        out[:, 1::2, :] = y_im.to(dtype=signal.dtype)
        state.data[self.out_key] = out

        if raw_contract is not None and self.contract_key is not None:
            padded_obs = F.pad(raw_contract.obs_mask, (self.num_taps - 1, 0), value=True)
            win_obs = padded_obs.unfold(dimension=-1, size=self.num_taps, step=1).all(dim=-1)
            pair_obs = win_obs[:, 0::2, :] & win_obs[:, 1::2, :]
            new_obs = torch.empty_like(raw_contract.obs_mask)
            new_obs[:, 0::2, :] = pair_obs
            new_obs[:, 1::2, :] = pair_obs
            state.data[self.contract_key] = raw_contract.replace(
                obs_mask=new_obs,
                is_binary=torch.zeros_like(raw_contract.is_binary),
                is_categorical=torch.zeros_like(raw_contract.is_categorical),  # type: ignore[arg-type]
            )

        # Expand received burst duration by multipath tail when events are present.
        if (
            self.num_taps > 1
            and self.events_key is not None
            and self.events_key in state.data
            and isinstance(state.data[self.events_key], EventBatch)
        ):
            ev = state.data[self.events_key]
            if ev.schema.time_unit == "samples" and "duration" in ev.schema.param_names:
                dur_idx = ev.schema.param_id("duration")
                raw_dur = ev.params[:, :, dur_idx]
                if bool(torch.any(ev.mask & (raw_dur < 0.0)).item()):
                    raise ValueError(f"{self.node_name} requires non-negative event durations.")
                new_params = ev.params.clone()
                max_dur = (float(total_len) - ev.times).clamp(min=0.0)
                new_params[:, :, dur_idx] = torch.minimum(
                    raw_dur + float(self.num_taps - 1),
                    max_dur,
                )
                state.data[self.events_key] = EventBatch(
                    times=ev.times,
                    type_ids=ev.type_ids,
                    params=new_params,
                    mask=ev.mask,
                    schema=ev.schema,
                    meta=dict(ev.meta),
                )

        state.meta["_has_disqualifying_role_meta"] = True
        state.meta["_rf_representation"] = "iq"
        total_req = record_causal_memory_history(state.meta, self.num_taps)
        utils_invalidate_oracle_meta(state.meta, reason=self.node_name)

        payload: dict[str, Any] = {
            "num_taps": self.num_taps,
            "decay_rate": decay.to(dtype=torch.float32),
            "required_history_len": total_req,
        }
        if k_factor_db is not None:
            payload["k_factor_db"] = k_factor_db.to(dtype=torch.float32)
        record_tier1_meta(state, node_key=self.node_name, payload=payload)
        return state
