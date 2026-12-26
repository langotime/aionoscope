"""Layer-1 domain-agnostic spectral primitives and pre-crop RF / acoustic / STFT nodes.

Layer 1 primitives (domain-agnostic):
    - ``PhaseModulatorOp``: ``float64`` phase integrator (``cumsum`` +
      ``remainder(_, 2π)``) with single-carrier, harmonic-stack (shared or
      batched harmonic weights), and orthogonal-carrier-grid modes.
    - ``CausalLinearMemoryOp``: causal direct-feedthrough left-padded FIR filter
      (chunked ``unfold + einsum`` for strict bit-exact causality, or optional
      zero-padded linear FFT using the tight ``m >= T + K - 1`` bound) with
      cumulative summed history tracking ``H_req = sum(L_i - 1)``.

Layer 3 pre-crop RF, acoustic & STFT facades (strictly ``saw_text=False``, clean-room DSP):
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
    - ``HarmonicAcousticNode``: pure GPU source-filter synthesis (note/glide/vibrato
      ``f0(t)`` -> 5-16 harmonics via ``PhaseModulatorOp`` -> ADSR ``EventBatch``
      -> 2-3 parallel/cascade time-varying formant resonators via
      ``resonator_pole_scan``, plus fricative/percussive noise bursts and
      rotating-machinery vibro-acoustics).
    - ``SpectrogramPatchNode``: structured TF-mask synthesis inverted via explicit
      causal ``irfft`` + COLA periodic Hann window + deterministic frame-start
      overlap-add (never ``torch.istft(..., center=True)``) with ``H >= n_fft``
      and onset-aligned ``EventBatch``.
    - ``AcousticReverbNode``: pre-crop causal exponential RIR + optional Hann
      windowed-sinc microphone bandpass FIR enforcing summed history
      ``H >= H_upstream + sum(L_i - 1)``.

Lean: ``lean/Aiono/Spectral/RF.lean`` and ``lean/Aiono/GP/Circulant.lean``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from ..core.events import EventBatch, EventSchema
from ..core.rng import rng_derive_seed

if TYPE_CHECKING:
    from ..core.pipeline import SynthPipeline
from ..core.types import ChannelContract, InterventionSpec
from ..core.utils import utils_invalidate_oracle_meta
from ._scan import _autocast_device_type, _fp32_no_autocast, resonator_pole_scan
from ._tier1_common import (
    emit_root_outputs,
    next_7_smooth,
    record_tier1_meta,
    sample_hermitian_unit_noise,
    sample_normalized_probs,
    sample_uniform_range,
    validate_range,
    validate_tier1_dims,
    validate_unique_names,
)
from .graph import (
    ProcessGraph,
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
SUPPORTED_ACOUSTIC_MODES: tuple[str, ...] = (
    "harmonic_formant",
    "fricative_percussive",
    "rotating_machinery",
)
SUPPORTED_SPECTROGRAM_PATTERNS: tuple[str, ...] = (
    "tonal_tracks",
    "linear_chirps",
    "log_chirps",
    "broadband_impulses",
    "checkerboard_bands",
    "spectral_notches",
)
_COHERENT_SPECTROGRAM_PATTERNS: frozenset[str] = frozenset(
    {"tonal_tracks", "linear_chirps", "log_chirps"}
)
_SUPPORTED_S1_INTERVENTION_MODES: tuple[str, ...] = ("zero", "scale")
_TWO_PI: float = 2.0 * math.pi
_SPECTRAL_HISTORY_META_KEY: str = "_spectral_required_history_len"
# Semantic-neutral event schemas so EventStreamView never exposes class labels (R5).
_RF_EVENT_SCHEMA = EventSchema(
    type_names=["rf_burst"],
    param_names=["emitter_id", "duration", "active"],
    time_unit="samples",
)
_ACOUSTIC_EVENT_SCHEMA = EventSchema(
    type_names=["acoustic_event"],
    param_names=["event_id", "duration", "active", "attack", "decay", "sustain", "release"],
    time_unit="samples",
)
_SPECTROGRAM_EVENT_SCHEMA = EventSchema(
    type_names=["tf_patch"],
    param_names=["patch_id", "duration", "active", "bin_low", "bin_high"],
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
                if harmonic_weights.shape == (self.num_harmonics,):
                    w_shape = (*([1] * (wrapped.ndim - 2)), self.num_harmonics, 1)
                    weights = harmonic_weights.to(dtype=torch.float64, device=device).reshape(w_shape)
                elif harmonic_weights.shape == (*freq_f64.shape[:-1], self.num_harmonics):
                    weights = harmonic_weights.to(dtype=torch.float64, device=device)[..., None]
                else:
                    raise ValueError(
                        f"harmonic_weights shape {tuple(harmonic_weights.shape)} must match "
                        f"({self.num_harmonics},) or {(*freq_f64.shape[:-1], self.num_harmonics)}."
                    )
            else:
                w_shape = (*([1] * (wrapped.ndim - 2)), self.num_harmonics, 1)
                weights = torch.full(
                    w_shape,
                    1.0 / math.sqrt(float(self.num_harmonics)),
                    dtype=torch.float64,
                    device=device,
                )
            re_sum = (torch.cos(wrapped) * weights).sum(dim=-2)  # [..., T]
            im_sum = (torch.sin(wrapped) * weights).sum(dim=-2)  # [..., T]
            if amp is not None:
                amp_w = amp.to(dtype=torch.float64)
                re_sum = re_sum * amp_w
                im_sum = im_sum * amp_w
            return re_sum.to(dtype=out_dtype), im_sum.to(dtype=out_dtype)


class CausalLinearMemoryOp(nn.Module):
    """Causal left-padded FIR filter (direct feedthrough ``d = 0..L-1``).

    Computes ``y[..., t] = sum_{d=0}^{L-1} h[..., d] * x[..., t - d]`` with
    left-only zero padding (zero symmetric advance, zero circular wrap-around).
    Supports ``method="direct"`` (default chunked ``unfold + einsum`` for strict
    bit-exact causality) and ``method="fft"`` (zero-padded linear FFT using the
    tight short-kernel bound ``m = next_7_smooth(T + K - 1)``). Tracks exact
    required pre-crop history ``H_req = L - 1``.

    Lean: ``lean/Aiono/Spectral/RF.lean`` (cascaded FIR history sufficiency
    ``H >= sum(L_i - 1)``, tight short-kernel FFT bound ``m >= T + K - 1``, and
    post-crop steady-state exactness).
    """

    def __init__(
        self,
        *,
        max_unfold_elements: int = _MAX_UNFOLD_ELEMENTS,
        method: Literal["direct", "fft"] = "direct",
    ) -> None:
        super().__init__()
        if isinstance(max_unfold_elements, bool) or not isinstance(max_unfold_elements, int) or max_unfold_elements < 1:
            raise ValueError(
                f"max_unfold_elements must be a positive int, got {max_unfold_elements!r}."
            )
        if method not in ("direct", "fft"):
            raise ValueError(
                f"CausalLinearMemoryOp method must be 'direct' or 'fft', got {method!r}."
            )
        self.max_unfold_elements = max_unfold_elements
        self.method = method

    @staticmethod
    def required_history_len(kernel_len: int) -> int:
        """Return ``max(0, kernel_len - 1)`` required history samples for one FIR stage."""
        if isinstance(kernel_len, bool) or not isinstance(kernel_len, int) or kernel_len < 1:
            raise ValueError(f"kernel_len must be an int >= 1, got {kernel_len!r}.")
        return kernel_len - 1

    def _validate_kernel_shape(
        self,
        signal: torch.Tensor,
        kernel: torch.Tensor,
    ) -> None:
        batch_size, channels, _ = signal.shape
        if kernel.ndim == 1:
            return
        if kernel.ndim == 2:
            if kernel.shape[0] != channels:
                raise ValueError(
                    f"2-D kernel shape {tuple(kernel.shape)} must match C={channels}."
                )
            return
        if kernel.ndim == 3:
            if kernel.shape[:2] != (batch_size, channels):
                raise ValueError(
                    f"3-D kernel shape {tuple(kernel.shape)} must match "
                    f"{(batch_size, channels, int(kernel.shape[-1]))}."
                )
            return
        raise ValueError(
            f"CausalLinearMemoryOp kernel must have shape [L], [C, L], or [B, C, L], "
            f"got {tuple(kernel.shape)}."
        )

    def _apply_real_fft_conv(
        self,
        signal: torch.Tensor,
        kernel: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_kernel_shape(signal, kernel)
        batch_size, channels, seq_len = signal.shape
        kernel_len = int(kernel.shape[-1])
        if signal.numel() == 0:
            return torch.empty_like(signal)
        if kernel_len == 1:
            if kernel.ndim == 1:
                return signal * kernel.reshape(1, 1, 1)
            if kernel.ndim == 2:
                return signal * kernel[None, :, :1]
            return signal * kernel[:, :, :1]
        # Tight short-kernel linear convolution zero-pad bound: m >= T + K - 1.
        fft_len = next_7_smooth(seq_len + kernel_len - 1)
        x_spec = torch.fft.rfft(signal, n=fft_len, dim=-1)  # [B, C, F]
        if kernel.ndim == 1:
            k_in = kernel.reshape(1, 1, kernel_len)
        elif kernel.ndim == 2:
            k_in = kernel[None, :, :]
        else:
            k_in = kernel
        h_spec = torch.fft.rfft(k_in, n=fft_len, dim=-1)  # [1|B, 1|C, F]
        return torch.fft.irfft(x_spec * h_spec, n=fft_len, dim=-1)[..., :seq_len]  # [B, C, T]

    def _apply_real_fir(
        self,
        signal: torch.Tensor,
        kernel: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_kernel_shape(signal, kernel)
        if self.method == "fft":
            return self._apply_real_fft_conv(signal, kernel)
        batch_size, channels, seq_len = signal.shape
        kernel_len = int(kernel.shape[-1])
        if kernel.ndim == 1:
            k_rev = kernel.flip(-1).reshape(1, 1, kernel_len).expand(batch_size, channels, kernel_len)
        elif kernel.ndim == 2:
            k_rev = kernel.flip(-1)[None, :, :].expand(batch_size, channels, kernel_len)
        else:
            k_rev = kernel.flip(-1)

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
        _expand_event_durations(
            state,
            events_key=self.events_key,
            tail_len=self.num_taps - 1,
            total_len=total_len,
            node_name=self.node_name,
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


def _expand_event_durations(
    state: ProcessState,
    *,
    events_key: str | None,
    tail_len: int,
    total_len: int,
    node_name: str,
) -> None:
    """Extend sample-unit ``EventBatch`` durations by a causal filter tail length."""
    if (
        tail_len <= 0
        or events_key is None
        or events_key not in state.data
        or not isinstance(state.data[events_key], EventBatch)
    ):
        return
    ev = state.data[events_key]
    if ev.schema.time_unit != "samples" or "duration" not in ev.schema.param_names:
        return
    dur_idx = ev.schema.param_id("duration")
    raw_dur = ev.params[:, :, dur_idx]
    if bool(torch.any(ev.mask & (raw_dur < 0.0)).item()):
        raise ValueError(f"{node_name} requires non-negative event durations.")
    new_params = ev.params.clone()
    max_dur = (float(total_len) - ev.times).clamp(min=0.0)
    expanded = torch.minimum(raw_dur + float(tail_len), max_dur)
    new_params[:, :, dur_idx] = torch.where(ev.mask, expanded, raw_dur)
    state.data[events_key] = EventBatch(
        times=ev.times,
        type_ids=ev.type_ids,
        params=new_params,
        mask=ev.mask,
        schema=ev.schema,
        meta=dict(ev.meta),
    )


def resonator_burnin_history(
    r_max: float,
    decay_tol: float = 1e-3,
    *,
    num_stages: int = 1,
    topology: Literal["parallel", "cascade"] = "parallel",
    output_mode: Literal["imag_allpole", "real"] = "imag_allpole",
    freq_range: tuple[float, float] | None = None,
) -> int:
    """Minimum burn-in history ``H`` so the unit-normalized pole impulse tail ``<= decay_tol``.

    Bounds the filter's impulse-response tail prior to any external ``inv_rms``
    gain scaling using ``O(log H)`` exponential bracket + binary search in
    ``float64`` log space (for ``topology="parallel"`` with ``M = num_stages > 1``,
    divides ``decay_tol`` by ``sqrt(M)`` to cover coherent identical-pole sums):
      - For ``output_mode="real"`` with ``topology="parallel"`` or
        ``num_stages == 1``, uses the single-pole bound
        ``ceil(log(eff_tol) / log(r_max))`` where
        ``eff_tol = decay_tol / sqrt(num_stages)`` if ``topology="parallel"``.
      - For ``output_mode="imag_allpole"`` with ``freq_range=(f_lo, f_hi)``
        strictly in ``(0, 0.5)``, accounts for time-varying pole angles via the
        exact denominator bound
        ``G_max = sqrt(((1 - r) / sin_min)^2 + 4 r)`` where
        ``sin_min = min(sin(2pi f_lo), sin(2pi f_hi))``, solving
        ``G_max^base_stages * NegBinTail(H; base_stages, r) <= eff_tol`` plus
        ``base_stages`` samples of ``imag_allpole`` delay.
      - For ``output_mode="imag_allpole"`` with ``freq_range=None`` (constant
        pole angle fallback), uses double-pole order ``eff_stages = 2 * base_stages``
        from ``|sin(n omega) / sin(omega)| <= n`` plus ``base_stages`` delay.
    """
    if isinstance(r_max, bool) or not math.isfinite(float(r_max)) or not (0.0 <= float(r_max) < 1.0):
        raise ValueError(f"r_max must lie in [0, 1), got {r_max!r}.")
    if (
        isinstance(decay_tol, bool)
        or not math.isfinite(float(decay_tol))
        or not (0.0 < float(decay_tol) < 1.0)
    ):
        raise ValueError(f"decay_tol must lie strictly in (0, 1), got {decay_tol!r}.")
    if isinstance(num_stages, bool) or not isinstance(num_stages, int) or num_stages < 1:
        raise ValueError(f"num_stages must be an int >= 1, got {num_stages!r}.")
    if topology not in ("parallel", "cascade"):
        raise ValueError(f"topology must be 'parallel' or 'cascade', got {topology!r}.")
    if output_mode not in ("imag_allpole", "real"):
        raise ValueError(f"output_mode must be 'imag_allpole' or 'real', got {output_mode!r}.")
    r_val = float(r_max)
    tol_val = float(decay_tol)
    base_stages = num_stages if topology == "cascade" else 1
    delay_extra = base_stages if output_mode == "imag_allpole" else 0
    if freq_range is not None:
        f_lo, f_hi = validate_range(freq_range, name="freq_range", positive=True)
        if f_hi >= 0.5:
            raise ValueError(
                f"freq_range must lie strictly inside (0, 0.5), got {freq_range!r}."
            )
    if r_val == 0.0:
        return delay_extra

    if output_mode == "imag_allpole" and freq_range is not None:
        f_lo, f_hi = float(freq_range[0]), float(freq_range[1])
        sin_min = min(math.sin(_TWO_PI * f_lo), math.sin(_TWO_PI * f_hi))
        if sin_min < 1e-12:
            raise ValueError(
                f"freq_range={freq_range!r} approaches 0 or 0.5 too closely (sin_min={sin_min:.3e} < 1e-12)."
            )
        g_max = math.sqrt(((1.0 - r_val) / sin_min) ** 2 + 4.0 * r_val)
        eff_stages = base_stages
        log_tol = math.log(tol_val) - float(base_stages) * math.log(g_max)
    else:
        eff_stages = (2 * base_stages) if output_mode == "imag_allpole" else base_stages
        log_tol = math.log(tol_val)

    # Coherent identical parallel poles sum and scale by 1/sqrt(M), yielding sqrt(M) worst-case factor.
    if topology == "parallel" and num_stages > 1:
        log_tol -= 0.5 * math.log(float(num_stages))

    if eff_stages == 1:
        return max(1, int(math.ceil(log_tol / math.log(r_val)))) + delay_extra

    log_r = math.log(r_val)
    log_p = math.log(1.0 - r_val)

    def _log_tail(h_val: int) -> float:
        log_terms = [
            h_val * log_r
            + math.lgamma(h_val + k)
            - math.lgamma(h_val)
            - math.lgamma(k + 1)
            + k * log_p
            for k in range(eff_stages)
        ]
        m_log = max(log_terms)
        return m_log + math.log(sum(math.exp(lt - m_log) for lt in log_terms))

    lo_h, hi_h = 1, 1
    while _log_tail(hi_h) > log_tol:
        lo_h = hi_h
        hi_h *= 2
    while lo_h + 1 < hi_h:
        mid = (lo_h + hi_h) // 2
        if _log_tail(mid) <= log_tol:
            hi_h = mid
        else:
            lo_h = mid
    return (1 if _log_tail(1) <= log_tol else hi_h) + delay_extra


def design_bandpass_fir_fp64(
    low_freq: torch.Tensor | float,
    high_freq: torch.Tensor | float,
    num_taps: int,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Construct causal unit-energy ``float64`` Hann-windowed sinc bandpass FIR taps.

    Frequencies are expressed in cycles/sample strictly inside ``(0, 0.5)`` with
    ``low_freq < high_freq``. Normalized strictly by each filter's own L2 norm
    (``sum(h^2) == 1.0``; zero input-signal dependence).
    """
    if isinstance(num_taps, bool) or not isinstance(num_taps, int) or num_taps < 3:
        raise ValueError(f"num_taps must be an int >= 3, got {num_taps!r}.")
    f_lo = (
        torch.tensor(float(low_freq), dtype=torch.float64, device=device)
        if not isinstance(low_freq, torch.Tensor)
        else low_freq.to(dtype=torch.float64)
    )
    f_hi = (
        torch.tensor(float(high_freq), dtype=torch.float64, device=device)
        if not isinstance(high_freq, torch.Tensor)
        else high_freq.to(dtype=torch.float64)
    )
    if device is not None:
        f_lo = f_lo.to(device=device)
        f_hi = f_hi.to(device=device)
    f_lo, f_hi = torch.broadcast_tensors(f_lo, f_hi)
    if not bool(torch.isfinite(f_lo).all().item()) or not bool(torch.isfinite(f_hi).all().item()):
        raise ValueError("Bandpass cutoff frequencies must be finite.")
    if bool(((f_lo <= 0.0) | (f_hi >= 0.5) | (f_lo >= f_hi)).any().item()):
        raise ValueError("Bandpass cutoffs must satisfy 0 < low_freq < high_freq < 0.5.")

    tap_idx = torch.arange(num_taps, dtype=torch.float64, device=f_lo.device)  # [L]
    center = 0.5 * float(num_taps - 1)
    offset = tap_idx - center  # [L]
    window = torch.hann_window(num_taps, periodic=False, dtype=torch.float64, device=f_lo.device)  # [L]
    lo_exp = f_lo[..., None]  # [..., 1]
    hi_exp = f_hi[..., None]  # [..., 1]
    off_exp = offset.reshape(*([1] * f_lo.ndim), num_taps)  # [1..., L]
    ideal = 2.0 * hi_exp * torch.sinc(2.0 * hi_exp * off_exp) - 2.0 * lo_exp * torch.sinc(
        2.0 * lo_exp * off_exp
    )  # [..., L]
    taps = ideal * window.reshape(*([1] * f_lo.ndim), num_taps)  # [..., L]
    energy = taps.square().sum(dim=-1, keepdim=True).clamp(min=1e-24)
    return taps / torch.sqrt(energy)


def _smootherstep(u: torch.Tensor) -> torch.Tensor:
    """``C^2`` quintic smootherstep ``u^3 (10 - 15u + 6u^2)`` on ``[0, 1]``."""
    u_c = u.clamp(0.0, 1.0)
    return u_c.pow(3) * (10.0 - 15.0 * u_c + 6.0 * u_c.square())


def _build_adsr_envelopes(
    total_len: int,
    max_events: int,
    num_events: torch.Tensor,
    *,
    visible_start: int = 0,
    end_margin: int = 0,
    min_smooth_len: int = 0,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate vectorized non-overlapping ``C^2`` smootherstep ADSR envelopes.

    Places events strictly inside ``[visible_start, total_len - end_margin)`` so
    every active event survives ``HistoryCropNode(history_len=visible_start)``
    even after ``end_margin`` samples of ``imag_allpole`` resonator delay.

    Returns ``(envelope [B, T], times [B, E], durations [B, E], active [B, E], adsr [B, E, 4])``.
    """
    batch_size = int(num_events.shape[0])
    vis_len = total_len - visible_start - end_margin
    if vis_len < 5 * max_events:
        raise ValueError(
            f"Visible length minus resonator delay ({vis_len}) must be >= 5 * max_events={5 * max_events} "
            "so non-overlapping ADSR slots have duration >= 2 and nonzero post-delay output."
        )
    slot_len = vis_len // max_events
    ev_idx = torch.arange(max_events, device=device, dtype=torch.int64)[None, :]  # [1, E]
    # Shuffle slot selection per row so event count does not correlate with temporal position.
    slot_scores = torch.rand((batch_size, max_events), generator=rng, device=device)
    slot_rank = torch.argsort(torch.argsort(slot_scores, dim=1), dim=1)  # [B, E]
    active = slot_rank < num_events[:, None]  # [B, E]
    slot_start = visible_start + ev_idx * slot_len  # [1, E]
    max_slot_dur = torch.where(
        ev_idx == (max_events - 1),
        torch.full_like(ev_idx, vis_len - (max_events - 1) * slot_len),
        torch.full_like(ev_idx, slot_len),
    )  # [1, E]

    dur_frac = sample_uniform_range((0.45, 0.95), (batch_size, max_events), rng=rng, device=device)
    durations = torch.clamp(
        torch.floor(dur_frac * max_slot_dur.to(dtype=torch.float32)).to(dtype=torch.int64),
        min=1,
    )
    durations = torch.minimum(durations, max_slot_dur)
    slack = (max_slot_dur - durations).clamp(min=0)
    u_off = torch.rand((batch_size, max_events), generator=rng, device=device, dtype=torch.float32)
    offset = torch.floor(u_off * (slack.to(dtype=torch.float32) + 1.0)).to(dtype=torch.int64)
    onset = (slot_start + offset).clamp(min=visible_start, max=total_len - end_margin - 1)
    dur_f = durations.to(dtype=torch.float64)
    atk_f = sample_uniform_range((0.04, 0.18), (batch_size, max_events), rng=rng, device=device, dtype=torch.float64) * dur_f
    dec_f = sample_uniform_range((0.06, 0.22), (batch_size, max_events), rng=rng, device=device, dtype=torch.float64) * dur_f
    rel_f = sample_uniform_range((0.08, 0.28), (batch_size, max_events), rng=rng, device=device, dtype=torch.float64) * dur_f
    if min_smooth_len > 0:
        min_edge = torch.minimum(dur_f / 3.0, torch.full_like(dur_f, float(min_smooth_len)))
        atk_f = torch.maximum(atk_f, min_edge)
        dec_f = torch.maximum(dec_f, min_edge)
        rel_f = torch.maximum(rel_f, min_edge)
    sus_lvl = sample_uniform_range((0.35, 0.90), (batch_size, max_events), rng=rng, device=device, dtype=torch.float64)

    # Ensure attack + decay + release never exceed duration.
    adr_sum = atk_f + dec_f + rel_f
    scale_adr = torch.minimum(torch.ones_like(adr_sum), dur_f / adr_sum.clamp(min=1e-12))
    atk_f = atk_f * scale_adr
    dec_f = dec_f * scale_adr
    rel_f = rel_f * scale_adr
    sus_end = (dur_f - rel_f).clamp(min=0.0)

    t_grid = torch.arange(total_len, device=device, dtype=torch.float64)[None, None, :]  # [1, 1, T]
    rel_t = t_grid - onset.to(dtype=torch.float64)[:, :, None]  # [B, E, T]
    in_ev = active[:, :, None] & (rel_t >= 0.0) & (rel_t < dur_f[:, :, None])  # [B, E, T]

    atk_safe = atk_f[:, :, None].clamp(min=1e-6)
    dec_safe = dec_f[:, :, None].clamp(min=1e-6)
    rel_safe = rel_f[:, :, None].clamp(min=1e-6)
    atk_seg = _smootherstep(rel_t / atk_safe)
    dec_seg = 1.0 - (1.0 - sus_lvl[:, :, None]) * _smootherstep((rel_t - atk_f[:, :, None]) / dec_safe)
    rel_seg = sus_lvl[:, :, None] * (1.0 - _smootherstep((rel_t - sus_end[:, :, None]) / rel_safe))

    env_e = torch.where(
        rel_t < atk_f[:, :, None],
        atk_seg,
        torch.where(
            rel_t < (atk_f + dec_f)[:, :, None],
            dec_seg,
            torch.where(rel_t < sus_end[:, :, None], sus_lvl[:, :, None].expand_as(rel_t), rel_seg),
        ),
    )
    env_e = torch.where(in_ev, env_e, torch.zeros_like(env_e))
    envelope = env_e.sum(dim=1).clamp(0.0, 1.0)  # [B, T], non-overlapping slots
    adsr = torch.stack([atk_f, dec_f, sus_lvl, rel_f], dim=-1).to(dtype=torch.float32)  # [B, E, 4]
    return (
        envelope,
        onset.to(dtype=torch.float32),
        durations.to(dtype=torch.float32),
        active,
        adsr,
    )


def _composite_resonator_inv_rms(
    formant_radii: torch.Tensor,
    formant_freqs: torch.Tensor,
    num_formants: torch.Tensor,
    *,
    topology: Literal["parallel", "cascade"],
    output_mode: Literal["imag_allpole", "real"],
    harm_weights: torch.Tensor | None = None,
    f0_base: torch.Tensor | None = None,
    r_max: float = 0.92,
) -> torch.Tensor:
    """Exact parameter-only inverse RMS gain of the composite parallel/cascade formant filter.

    Uses real/imag ``float64`` transfer-function evaluation (zero signal
    dependence, zero whole-window empirical ``std()``/``max()``):
      - For tonal inputs (``harm_weights`` + ``f0_base`` supplied), computes
        ``1 / sqrt(sum_k w_k^2 * |H_total(e^{j 2pi k f0})|^2)``.
      - For unit-variance white noise (``fricative_percussive``), returns the
        reciprocal square root of the Parseval half-spectrum integral of
        ``|H_total(e^{j theta})|^2`` over a dense uniform grid.
    """
    batch_size, max_f = formant_radii.shape
    device = formant_radii.device
    f_idx_grid = torch.arange(max_f, device=device, dtype=torch.int64)[None, :]
    active_f = f_idx_grid < num_formants[:, None]  # [B, max_f]

    is_tonal = harm_weights is not None and f0_base is not None
    if is_tonal:
        assert harm_weights is not None and f0_base is not None
        h_max = int(harm_weights.shape[1])
        h_idx = torch.arange(1, h_max + 1, dtype=torch.float64, device=device)[None, :]
        theta = _TWO_PI * f0_base[:, None] * h_idx  # [B, H_max]
    else:
        n_quad = max(1024, min(4096, next_7_smooth(math.ceil(32.0 / max(1e-3, 1.0 - r_max)))))
        if n_quad % 2 != 0:
            n_quad += 1
        half_n = n_quad // 2
        theta = (math.pi / float(half_n)) * torch.arange(
            half_n + 1, dtype=torch.float64, device=device
        )[None, :].expand(batch_size, half_n + 1)  # [B, half_n + 1]

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    cos_2t = torch.cos(2.0 * theta)
    sin_2t = torch.sin(2.0 * theta)

    if topology == "parallel":
        tot_re = torch.zeros_like(theta)
        tot_im = torch.zeros_like(theta)
    else:
        tot_re = torch.ones_like(theta)
        tot_im = torch.zeros_like(theta)

    for f_i in range(max_f):
        rad = formant_radii[:, f_i : f_i + 1]  # [B, 1]
        om = _TWO_PI * formant_freqs[:, f_i : f_i + 1]  # [B, 1]
        r_cos_om = rad * torch.cos(om)
        r2 = rad.square()
        den_re = 1.0 - 2.0 * r_cos_om * cos_t + r2 * cos_2t
        den_im = 2.0 * r_cos_om * sin_t - r2 * sin_2t
        den_sq = (den_re.square() + den_im.square()).clamp(min=1e-30)
        if output_mode == "imag_allpole":
            peak_norm = torch.sqrt((1.0 - rad).square() + 4.0 * rad * torch.sin(om).square())
            scale = (1.0 - rad) * peak_norm
            num_re = scale * cos_t
            num_im = -scale * sin_t
        else:
            one_m_r = 1.0 - rad
            num_re = one_m_r * (1.0 - r_cos_om * cos_t)
            num_im = one_m_r * r_cos_om * sin_t
        s_re = (num_re * den_re + num_im * den_im) / den_sq
        s_im = (num_im * den_re - num_re * den_im) / den_sq
        act = active_f[:, f_i : f_i + 1]
        if topology == "parallel":
            tot_re = tot_re + torch.where(act, s_re, torch.zeros_like(s_re))
            tot_im = tot_im + torch.where(act, s_im, torch.zeros_like(s_im))
        else:
            nxt_re = tot_re * s_re - tot_im * s_im
            nxt_im = tot_re * s_im + tot_im * s_re
            tot_re = torch.where(act, nxt_re, tot_re)
            tot_im = torch.where(act, nxt_im, tot_im)

    if topology == "parallel":
        inv_sqrt_nf = torch.rsqrt(num_formants.to(dtype=torch.float64).clamp(min=1.0))[:, None]
        tot_re = tot_re * inv_sqrt_nf
        tot_im = tot_im * inv_sqrt_nf

    mag_sq = tot_re.square() + tot_im.square()  # [B, G]
    if is_tonal:
        assert harm_weights is not None
        p_out = (harm_weights.square() * mag_sq).sum(dim=-1)  # [B]
    else:
        p_out = (mag_sq[:, 0] + 2.0 * mag_sq[:, 1:-1].sum(dim=-1) + mag_sq[:, -1]) / float(n_quad)
    return torch.rsqrt(p_out.clamp(min=1e-300))  # [B]


def _eval_composite_mag_sq_tv(
    formant_radii: torch.Tensor,
    freq_chunk: torch.Tensor,
    active_f: torch.Tensor,
    num_formants: torch.Tensor,
    theta: torch.Tensor,
    *,
    topology: Literal["parallel", "cascade"],
    output_mode: Literal["imag_allpole", "real"],
) -> torch.Tensor:
    """Evaluate ``|H_total(e^{j theta})|^2`` on time-varying formants ``[B, max_f, Tc]``."""
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    cos_2t = torch.cos(2.0 * theta)
    sin_2t = torch.sin(2.0 * theta)
    if topology == "parallel":
        tot_re = torch.zeros_like(theta)
        tot_im = torch.zeros_like(theta)
    else:
        tot_re = torch.ones_like(theta)
        tot_im = torch.zeros_like(theta)

    max_f = int(formant_radii.shape[1])
    for f_i in range(max_f):
        rad = formant_radii[:, f_i : f_i + 1, None]  # [B, 1, 1]
        om = (_TWO_PI * freq_chunk[:, f_i, :])[:, :, None]  # [B, Tc, 1]
        r_cos_om = rad * torch.cos(om)
        r2 = rad.square()
        den_re = 1.0 - 2.0 * r_cos_om * cos_t + r2 * cos_2t
        den_im = 2.0 * r_cos_om * sin_t - r2 * sin_2t
        den_sq = (den_re.square() + den_im.square()).clamp(min=1e-30)
        if output_mode == "imag_allpole":
            peak_norm = torch.sqrt((1.0 - rad).square() + 4.0 * rad * torch.sin(om).square())
            scale = (1.0 - rad) * peak_norm
            num_re = scale * cos_t
            num_im = -scale * sin_t
        else:
            one_m_r = 1.0 - rad
            num_re = one_m_r * (1.0 - r_cos_om * cos_t)
            num_im = one_m_r * r_cos_om * sin_t
        s_re = (num_re * den_re + num_im * den_im) / den_sq
        s_im = (num_im * den_re - num_re * den_im) / den_sq
        act = active_f[:, f_i : f_i + 1, None]  # [B, 1, 1]
        if topology == "parallel":
            tot_re = tot_re + torch.where(act, s_re, torch.zeros_like(s_re))
            tot_im = tot_im + torch.where(act, s_im, torch.zeros_like(s_im))
        else:
            nxt_re = tot_re * s_re - tot_im * s_im
            nxt_im = tot_re * s_im + tot_im * s_re
            tot_re = torch.where(act, nxt_re, tot_re)
            tot_im = torch.where(act, nxt_im, tot_im)

    if topology == "parallel":
        inv_sqrt_nf = torch.rsqrt(num_formants.to(dtype=torch.float64).clamp(min=1.0))[:, None, None]
        tot_re = tot_re * inv_sqrt_nf
        tot_im = tot_im * inv_sqrt_nf
    return tot_re.square() + tot_im.square()


def _composite_resonator_inv_rms_tv(
    formant_radii: torch.Tensor,
    freq_all_t: torch.Tensor,
    num_formants: torch.Tensor,
    *,
    topology: Literal["parallel", "cascade"],
    output_mode: Literal["imag_allpole", "real"],
    harm_weights: torch.Tensor,
    f0_t: torch.Tensor,
    am_mod_depth: torch.Tensor | None = None,
    fm_mod_depth: torch.Tensor | None = None,
    fault_freq: torch.Tensor | None = None,
    phi_am: torch.Tensor | None = None,
    phi_fm: torch.Tensor | None = None,
    mod_fft_len: int | None = None,
    max_chunk_elems: int = 4_000_000,
) -> torch.Tensor:
    """Causal per-sample quasi-stationary inverse RMS gain for tonal acoustic modes.

    Evaluates ``|H_t(e^{j 2pi freq})|^2`` chunked along ``T`` using only the
    current sample's carrier/shaft frequency ``f0_t`` and formant frequencies
    ``freq_all_t[:, :, t]`` (zero empirical ``std()``/``max()``, zero future
    lookahead). Used for both ``rotating_machinery`` (constant ``[B]``
    ``am_mod_depth``/``fm_mod_depth``) and ``harmonic_formant`` vibrato
    (``am_mod_depth=None``, time-varying ``[B, T]``
    ``fm_mod_depth = base_contour * vib_depth``, ``fault_freq = vib_rate``,
    ``phi_fm = vib_phase``). Uses the exact discrete-time ``cumsum`` FM
    modulation index and half-sample phase shift
    ``beta_k = k * pi * m_fm / sin(pi * f_mod)``, ``phase_shift = pi * f_mod``
    inside a complex modulation FFT of length ``mod_fft_len`` (sized from
    static config bounds in ``HarmonicAcousticNode`` to avoid any future peek)
    over sidebands ``k * f0_t + n * fault_freq`` (incl. aliased discrete freqs).
    """
    batch_size, _, total_len = freq_all_t.shape
    max_f = int(formant_radii.shape[1])
    h_max = int(harm_weights.shape[1])
    device = formant_radii.device
    f_idx_grid = torch.arange(max_f, device=device, dtype=torch.int64)[None, :]
    active_f = f_idx_grid < num_formants[:, None]  # [B, max_f]
    h_idx = torch.arange(1, h_max + 1, dtype=torch.float64, device=device)  # [H_max]

    has_mod = fault_freq is not None and (am_mod_depth is not None or fm_mod_depth is not None)
    fm_is_tv = False
    if has_mod:
        assert fault_freq is not None
        am_d = torch.zeros_like(fault_freq) if am_mod_depth is None else am_mod_depth
        fm_d = torch.zeros_like(fault_freq) if fm_mod_depth is None else fm_mod_depth
        fm_is_tv = fm_d.ndim == 2
        p_am = torch.zeros_like(fault_freq) if phi_am is None else phi_am
        p_fm = torch.zeros_like(fault_freq) if phi_fm is None else phi_fm
        ff_safe = fault_freq.clamp(min=1e-9, max=0.499999)
        sin_pi_ff = torch.sin(math.pi * ff_safe).clamp(min=1e-9)
        beta_scale = math.pi / sin_pi_ff  # [B]
        if mod_fft_len is None:
            raise ValueError(
                "mod_fft_len must be specified explicitly from static config bounds "
                "when modulation sidebands are enabled."
            )
        eff_n = int(mod_fft_len)
        if eff_n < 16 or eff_n > 2048:
            raise ValueError(f"mod_fft_len must lie in [16, 2048], got {eff_n}.")
        u = (_TWO_PI / float(eff_n)) * torch.arange(
            eff_n, dtype=torch.float64, device=device
        )  # [N]
        am_u = (
            1.0 + am_d[:, None, None] * torch.sin(u[None, None, :] + p_am[:, None, None])
        ) * torch.rsqrt(1.0 + 0.5 * am_d.square()[:, None, None])  # [B, 1, N]
        n_bins = torch.fft.fftfreq(
            eff_n, d=1.0 / float(eff_n), dtype=torch.float64, device=device
        )  # [N]
        k_width = h_max * eff_n
        if not fm_is_tv:
            beta = h_idx[None, :, None] * (fm_d * beta_scale)[:, None, None]  # [B, H, 1]
            fm_u = torch.exp(
                -1j * beta * torch.cos(
                    u[None, None, :] + p_fm[:, None, None] + math.pi * ff_safe[:, None, None]
                )
            )  # [B, H, N]
            c_kn = torch.fft.fft(am_u * fm_u, dim=-1) / float(eff_n)  # [B, H, N]
            sb_pow = c_kn.real.square() + c_kn.imag.square()  # [B, H, N]
            w_flat = (harm_weights.square()[:, :, None] * sb_pow).reshape(batch_size, 1, k_width)
    else:
        w_flat = harm_weights.square()[:, None, :]  # [B, 1, H_max]
        k_width = h_max

    elems_per_t = max(1, batch_size * k_width)
    chunk_t = max(1, min(total_len, max_chunk_elems // elems_per_t))
    inv_rms = torch.empty((batch_size, total_len), dtype=torch.float64, device=device)

    for s in range(0, total_len, chunk_t):
        e = min(total_len, s + chunk_t)
        f_c = freq_all_t[:, :, s:e]  # [B, max_f, Tc]
        if has_mod:
            assert fault_freq is not None
            if fm_is_tv:
                beta_c = (
                    fm_d[:, s:e, None, None]
                    * beta_scale[:, None, None, None]
                    * h_idx[None, None, :, None]
                )  # [B, Tc, H, 1]
                fm_u_c = torch.exp(
                    -1j
                    * beta_c
                    * torch.cos(
                        u[None, None, None, :]
                        + p_fm[:, None, None, None]
                        + math.pi * ff_safe[:, None, None, None]
                    )
                )  # [B, Tc, H, N]
                c_kn_c = torch.fft.fft(am_u[:, None, :, :] * fm_u_c, dim=-1) / float(eff_n)
                sb_pow_c = c_kn_c.real.square() + c_kn_c.imag.square()  # [B, Tc, H, N]
                w_chunk = (harm_weights.square()[:, None, :, None] * sb_pow_c).reshape(
                    batch_size, e - s, k_width
                )
            else:
                w_chunk = w_flat
            th_c = (
                _TWO_PI
                * (
                    f0_t[:, s:e, None, None] * h_idx[None, None, :, None]
                    + fault_freq[:, None, None, None] * n_bins[None, None, None, :]
                )
            ).reshape(batch_size, e - s, k_width)
        else:
            w_chunk = w_flat
            th_c = _TWO_PI * f0_t[:, s:e, None] * h_idx[None, None, :]  # [B, Tc, H_max]
        mag_sq = _eval_composite_mag_sq_tv(
            formant_radii,
            f_c,
            active_f,
            num_formants,
            th_c,
            topology=topology,
            output_mode=output_mode,
        )
        p_chunk = (w_chunk * mag_sq).sum(dim=-1)  # [B, Tc]
        inv_rms[:, s:e] = torch.rsqrt(p_chunk.clamp(min=1e-300))
    return inv_rms


class HarmonicAcousticNode(ProcessNode):
    """Pre-crop pure-GPU source-filter acoustic & vibro-acoustic generator (R1, R2, R3).

    Synthesizes ``latent: float32[B, 1, H + L]`` directly on Phase S1 Layer-1
    primitives with zero whole-window empirical ``std()``/``max()`` normalization:
      - ``"harmonic_formant"``: ``f0(t)`` contour (note steps / glide / ``float64``
        vibrato) -> 5-16 harmonics via ``PhaseModulatorOp(mode="harmonic_stack")``
        (causal Nyquist harmonic bound derived solely from initial ``f0_base`` and
        ``vib_depth``, zero future contour lookahead) -> ADSR ``EventBatch`` ->
        2-3 parallel or cascade time-varying formant resonators via
        ``resonator_pole_scan(output_mode="imag_allpole"|"real", use_float64=True)``
        normalized causally per sample by quasi-stationary composite transfer
        power ``_composite_resonator_inv_rms_tv(...)`` (calibrating vibrato via
        the same discrete ``cumsum`` FM modulation FFT with carrier
        ``base_contour``, ``[B, T]`` depth ``base_contour * vib_depth``,
        modulation rate ``vib_rate``, and zero AM).
      - ``"fricative_percussive"``: white-noise bursts shaped by ADSR envelopes
        and the composite formant filter, normalized analytically via Parseval
        quadrature over ``|H_total(e^{j theta})|^2`` evaluated at initial
        ``formant_freqs`` (requires ``formant_freq_range`` in ``[0.03, 0.45]``,
        ``r_max <= 0.98`` parallel, ``r_max <= 0.95`` cascade).
      - ``"rotating_machinery"``: shaft fundamental (with slow speed drift) +
        5-16 harmonics + AM/FM fault sidebands (alias margin reserves first-order
        sideband headroom ``h * inst_f + f_fault <= 0.46``; higher-order FM
        sidebands may be attenuated below carrier; FM depth capped to avoid
        clipping) normalized causally per sample via the statically sized
        (32-2048 point) complex AM+FM modulation FFT over
        ``k * shaft_eff + n * f_fault`` using exact discrete ``cumsum`` phase.

    For ``topology="cascade"`` with ``full_sustain=False``, enforces slot length
    ``>= ceil(12 / (1 - r_max))``. Note that quasi-stationary pre-scaling is
    nominal power calibration: it is exact under stationary, orthogonal
    spectral-component assumptions (e.g., disabled vibrato or non-commensurate
    modulation rates in steady state), while phase-dependent interference
    between coinciding sidebands (e.g., commensurate ``f0 = vib_rate``) can
    shift even full-cycle average power by a few dB, and extreme coincident
    3-stage ``r=0.95`` cascades can exhibit moderate transient overshoot (order
    ``+8..10 dB``) during finite ADSR envelopes or wide pitch glides (much
    smaller for the default ``parallel`` topology or ``r_max <= 0.92``).

    Validates topology-aware ``resonator_burnin_history(r_max, decay_tol,
    num_stages=..., topology=..., output_mode=...)`` and strictly forbids
    post-crop execution. Default ``emit_labels=False`` keeps ``PackedMixtureNode``
    safe.

    Lean: ``lean/Aiono/Scan/Affine.lean`` and ``lean/Aiono/Spectral/RF.lean``
    (``resonator_peak_norm_sq_eq`` and noise-floor-first prefix parity).
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int,
        modes: tuple[str, ...] = SUPPORTED_ACOUSTIC_MODES,
        mode_probs: tuple[float, ...] | None = None,
        num_harmonics_range: tuple[int, int] = (5, 16),
        rolloff_exp_range: tuple[float, float] = (0.6, 2.0),
        f0_range: tuple[float, float] = (0.008, 0.045),
        vibrato_rate_range: tuple[float, float] = (0.002, 0.01),
        vibrato_depth_range: tuple[float, float] = (0.0, 0.03),
        num_formants_range: tuple[int, int] = (2, 3),
        formant_freq_range: tuple[float, float] = (0.03, 0.42),
        formant_radius_range: tuple[float, float] = (0.80, 0.92),
        formant_topology: Literal["parallel", "cascade"] = "parallel",
        resonator_output_mode: Literal["imag_allpole", "real"] = "imag_allpole",
        decay_tol: float = 1e-3,
        num_events_range: tuple[int, int] = (1, 3),
        full_sustain: bool = False,
        downstream_delay: int = 0,
        snr_db_range: tuple[float, float] = (0.0, 20.0),
        noise_floor_std_range: tuple[float, float] = (0.05, 0.25),
        emit_labels: bool = False,
        out_key: str = "latent",
        events_key: str | None = "events",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "HarmonicAcousticNode",
    ) -> None:
        super().__init__()
        if not isinstance(node_name, str) or not node_name:
            raise ValueError(f"node_name must be a non-empty string, got {node_name!r}.")
        self.total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=1)
        self.seq_len = seq_len
        self.history_len = history_len

        validate_unique_names(
            tuple(modes),
            allowed=SUPPORTED_ACOUSTIC_MODES,
            context="HarmonicAcousticNode.modes",
        )
        self.modes = tuple(modes)
        probs = sample_normalized_probs(
            mode_probs, len(self.modes), name="HarmonicAcousticNode.mode_probs"
        )
        self.register_buffer("mode_probs", probs)

        h_lo, h_hi = num_harmonics_range
        if (
            isinstance(h_lo, bool)
            or isinstance(h_hi, bool)
            or not isinstance(h_lo, int)
            or not isinstance(h_hi, int)
            or h_lo < 1
            or h_hi < h_lo
        ):
            raise ValueError(
                f"num_harmonics_range must be ints with 1 <= lo <= hi, got {num_harmonics_range!r}."
            )
        self.num_harmonics_range = (h_lo, h_hi)
        self.rolloff_exp_range = validate_range(
            rolloff_exp_range, name="rolloff_exp_range", positive=True
        )
        self.f0_range = validate_range(f0_range, name="f0_range", positive=True)
        if self.f0_range[0] < 1e-3 or self.f0_range[1] >= 0.25:
            raise ValueError(
                f"f0_range must lie in [1e-3, 0.25) cycles/sample for unclipped harmonics, "
                f"got {self.f0_range}."
            )
        self.vibrato_rate_range = validate_range(
            vibrato_rate_range, name="vibrato_rate_range", positive=True
        )
        if self.vibrato_rate_range[1] >= 0.5:
            raise ValueError(
                f"vibrato_rate_range high must be < 0.5 cycles/sample, got {self.vibrato_rate_range}."
            )
        self.vibrato_depth_range = validate_range(
            vibrato_depth_range, name="vibrato_depth_range"
        )
        if self.vibrato_depth_range[0] < 0.0 or self.vibrato_depth_range[1] > 0.25:
            raise ValueError(
                f"vibrato_depth_range must lie in [0, 0.25], got {self.vibrato_depth_range}."
            )
        beta_vib_max = (
            (
                0.46
                * self.vibrato_depth_range[1]
                * math.pi
                / max(math.sin(math.pi * self.vibrato_rate_range[0]), 1e-12)
            )
            if ("harmonic_formant" in self.modes and self.vibrato_depth_range[1] > 0.0)
            else 0.0
        )
        beta_rm_max = (
            (float(self.num_harmonics_range[1]) * math.pi * 0.015 / math.sin(math.pi * 0.02))
            if "rotating_machinery" in self.modes
            else 0.0
        )
        beta_cfg_max = max(beta_vib_max, beta_rm_max)
        self.mod_fft_len = max(
            32, 1 << math.ceil(math.log2(max(1, 2 * math.ceil(beta_cfg_max + 8.0))))
        )
        if self.mod_fft_len > 2048:
            raise ValueError(
                f"{node_name} modulation index bound beta_max={beta_cfg_max:.1f} requires "
                f"FFT length {self.mod_fft_len} > 2048; raise vibrato_rate_range[0], "
                "lower vibrato_depth_range[1], or lower num_harmonics_range[1]."
            )

        nf_lo, nf_hi = num_formants_range
        if (
            isinstance(nf_lo, bool)
            or isinstance(nf_hi, bool)
            or not isinstance(nf_lo, int)
            or not isinstance(nf_hi, int)
            or nf_lo < 1
            or nf_hi < nf_lo
            or nf_hi > 3
        ):
            raise ValueError(
                f"num_formants_range must be ints with 1 <= lo <= hi <= 3, got {num_formants_range!r}."
            )
        self.num_formants_range = (nf_lo, nf_hi)
        self.formant_freq_range = validate_range(
            formant_freq_range, name="formant_freq_range", positive=True
        )
        if self.formant_freq_range[0] < 0.03 or self.formant_freq_range[1] > 0.45:
            raise ValueError(
                f"formant_freq_range must lie in [0.03, 0.45] for stable pole conditioning, "
                f"got {self.formant_freq_range}."
            )
        if formant_topology not in ("parallel", "cascade"):
            raise ValueError(
                f"formant_topology must be 'parallel' or 'cascade', got {formant_topology!r}."
            )
        self.formant_radius_range = validate_range(
            formant_radius_range, name="formant_radius_range", positive=True
        )
        max_allowed_r = 0.95 if formant_topology == "cascade" else 0.98
        if self.formant_radius_range[1] > max_allowed_r:
            raise ValueError(
                f"formant_radius_range high must be <= {max_allowed_r} for "
                f"topology={formant_topology!r} (conditioning and quadrature accuracy), "
                f"got {self.formant_radius_range}."
            )
        if resonator_output_mode not in ("imag_allpole", "real"):
            raise ValueError(
                f"resonator_output_mode must be 'imag_allpole' or 'real', got {resonator_output_mode!r}."
            )
        if resonator_output_mode == "imag_allpole":
            sin_min = min(
                math.sin(_TWO_PI * self.formant_freq_range[0]),
                math.sin(_TWO_PI * self.formant_freq_range[1]),
            )
            if self.formant_radius_range[0] * sin_min <= 1e-12:
                raise ValueError(
                    f"imag_allpole requires r_min * sin_min > 1e-12, got "
                    f"{self.formant_radius_range[0] * sin_min:.3e} for "
                    f"radius={self.formant_radius_range}, freq={self.formant_freq_range}."
                )
        if (
            isinstance(downstream_delay, bool)
            or not isinstance(downstream_delay, int)
            or downstream_delay < 0
        ):
            raise ValueError(
                f"downstream_delay must be a non-negative int, got {downstream_delay!r}."
            )
        self.downstream_delay = downstream_delay
        self.formant_topology = formant_topology
        self.resonator_output_mode = resonator_output_mode
        self.decay_tol = float(decay_tol)
        self.stage_delay = (
            (self.num_formants_range[1] if self.formant_topology == "cascade" else 1)
            if self.resonator_output_mode == "imag_allpole"
            else 0
        )
        self.required_burnin = resonator_burnin_history(
            self.formant_radius_range[1],
            self.decay_tol,
            num_stages=self.num_formants_range[1],
            topology=self.formant_topology,
            output_mode=self.resonator_output_mode,
            freq_range=self.formant_freq_range,
        )
        if self.history_len < self.required_burnin:
            raise ValueError(
                f"{node_name} history_len={self.history_len} is insufficient for "
                f"resonator burn-in requirement {self.required_burnin} "
                f"(topology={self.formant_topology!r}, stages={self.num_formants_range[1]}, "
                f"r_max={self.formant_radius_range[1]}, decay_tol={self.decay_tol:g})."
            )

        ev_lo, ev_hi = num_events_range
        if (
            isinstance(ev_lo, bool)
            or isinstance(ev_hi, bool)
            or not isinstance(ev_lo, int)
            or not isinstance(ev_hi, int)
            or ev_lo < 1
            or ev_hi < ev_lo
        ):
            raise ValueError(
                f"num_events_range must be ints with 1 <= lo <= hi, got {num_events_range!r}."
            )
        if not isinstance(full_sustain, bool):
            raise TypeError(f"full_sustain must be a bool, got {type(full_sustain).__name__}.")
        if not full_sustain:
            min_slot_len = (
                max(5, int(math.ceil(12.0 / max(1e-3, 1.0 - self.formant_radius_range[1]))))
                if self.formant_topology == "cascade"
                else 5
            )
            avail_adsr = seq_len - self.stage_delay - self.downstream_delay
            if avail_adsr < min_slot_len * ev_hi:
                raise ValueError(
                    f"seq_len - stage_delay - downstream_delay ({avail_adsr}) must be >= "
                    f"{min_slot_len} * num_events_range high ({min_slot_len * ev_hi}) "
                    f"for well-conditioned ADSR envelopes (topology={self.formant_topology!r}, "
                    f"r_max={self.formant_radius_range[1]})."
                )
        self.num_events_range = (ev_lo, ev_hi)
        self.full_sustain = full_sustain
        self.snr_db_range = validate_range(snr_db_range, name="snr_db_range")
        self.noise_floor_std_range = validate_range(
            noise_floor_std_range, name="noise_floor_std_range", positive=True
        )
        if not isinstance(emit_labels, bool):
            raise TypeError(f"emit_labels must be a bool, got {type(emit_labels).__name__}.")
        self.emit_labels = emit_labels
        self.out_key = out_key
        self.events_key = events_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name
        self._harmonic_mod = PhaseModulatorOp(
            mode="harmonic_stack", num_harmonics=self.num_harmonics_range[1]
        )

    def _apply_formants(
        self,
        source: torch.Tensor,
        formant_freqs: torch.Tensor,
        formant_radii: torch.Tensor,
        num_formants: torch.Tensor,
        *,
        harm_weights: torch.Tensor | None,
        f0_t: torch.Tensor | None,
        am_mod_depth: torch.Tensor | None = None,
        fm_mod_depth: torch.Tensor | None = None,
        fault_freq: torch.Tensor | None = None,
        phi_am: torch.Tensor | None = None,
        phi_fm: torch.Tensor | None = None,
        rng: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        """Apply 2-3 parallel/cascade time-varying formant resonators in ``float64``.

        Applies per-stage pole-angle conditioning (``peak_norm = sqrt((1-r)^2 + 4r sin^2 w)``
        in ``imag_allpole`` mode) and normalizes strictly from filter/source parameters:
        for tonal modes, pre-scales the source causally by per-sample quasi-stationary
        ``_composite_resonator_inv_rms_tv(...)`` using a statically sized
        ``mod_fft_len`` (32-2048 point) complex discrete-``cumsum`` modulation FFT
        for both ``rotating_machinery`` AM/FM sidebands and ``harmonic_formant``
        vibrato sidebands; for white-noise ``fricative_percussive``, applies
        initial-parameter Parseval quadrature ``_composite_resonator_inv_rms(...)``.
        """
        batch_size, total_len = source.shape
        max_f = self.num_formants_range[1]
        t_norm = torch.linspace(0.0, 1.0, steps=total_len, dtype=torch.float64, device=device)[None, :]  # [1, T]
        drift_end = sample_uniform_range(
            (-0.04, 0.04), (batch_size, max_f), rng=rng, device=device, dtype=torch.float64
        )
        f_lo, f_hi = self.formant_freq_range
        # Clamp drift endpoint inside [f_lo, f_hi] and use C^2 smootherstep so
        # drifting formant trajectories never hit a hard boundary corner mid-window.
        drift_eff = torch.minimum(
            torch.maximum(drift_end, f_lo - formant_freqs),
            f_hi - formant_freqs,
        )
        freq_all_t = formant_freqs[:, :, None] + drift_eff[:, :, None] * _smootherstep(t_norm)[None, :, :]  # [B, max_f, T]
        f_idx_grid = torch.arange(max_f, device=device, dtype=torch.int64)[None, :]
        active_f = f_idx_grid < num_formants[:, None]  # [B, max_f]
        src_f64 = source.to(dtype=torch.float64)
        is_tonal = harm_weights is not None and f0_t is not None
        if is_tonal:
            assert harm_weights is not None and f0_t is not None
            inv_rms_t = _composite_resonator_inv_rms_tv(
                formant_radii,
                freq_all_t,
                num_formants,
                topology=self.formant_topology,
                output_mode=self.resonator_output_mode,
                harm_weights=harm_weights,
                f0_t=f0_t,
                am_mod_depth=am_mod_depth,
                fm_mod_depth=fm_mod_depth,
                fault_freq=fault_freq,
                phi_am=phi_am,
                phi_fm=phi_fm,
                mod_fft_len=self.mod_fft_len,
            )
            src_f64 = src_f64 * inv_rms_t

        if self.formant_topology == "parallel":
            acc = torch.zeros_like(src_f64)
            for f_i in range(max_f):
                omega_t = _TWO_PI * freq_all_t[:, f_i, :]  # [B, T]
                rad_t = formant_radii[:, f_i : f_i + 1].expand(batch_size, total_len)  # [B, T]
                y_i = resonator_pole_scan(
                    rad_t,
                    omega_t,
                    src_f64,
                    output_mode=self.resonator_output_mode,
                    use_float64=True,
                )
                if self.resonator_output_mode == "imag_allpole":
                    peak_sq = (1.0 - rad_t).square() + 4.0 * rad_t * torch.sin(omega_t).square()
                    y_i = y_i * torch.sqrt(peak_sq)
                acc = acc + torch.where(active_f[:, f_i : f_i + 1], y_i, torch.zeros_like(y_i))
            filtered = acc / torch.sqrt(num_formants.to(dtype=torch.float64).clamp(min=1.0))[:, None]
        else:
            filtered = src_f64
            for f_i in range(max_f):
                omega_t = _TWO_PI * freq_all_t[:, f_i, :]
                rad_t = formant_radii[:, f_i : f_i + 1].expand(batch_size, total_len)
                y_i = resonator_pole_scan(
                    rad_t,
                    omega_t,
                    filtered,
                    output_mode=self.resonator_output_mode,
                    use_float64=True,
                )
                if self.resonator_output_mode == "imag_allpole":
                    peak_sq = (1.0 - rad_t).square() + 4.0 * rad_t * torch.sin(omega_t).square()
                    y_i = y_i * torch.sqrt(peak_sq)
                filtered = torch.where(active_f[:, f_i : f_i + 1], y_i, filtered)

        if is_tonal:
            return filtered
        inv_rms = _composite_resonator_inv_rms(
            formant_radii,
            formant_freqs,
            num_formants,
            topology=self.formant_topology,
            output_mode=self.resonator_output_mode,
            harm_weights=None,
            f0_base=None,
            r_max=self.formant_radius_range[1],
        )
        return filtered * inv_rms[:, None]

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Synthesize pre-crop acoustic / vibro-acoustic waveforms with analytic power."""
        self._record_seed(state, rng)
        if state.meta.get("_history_cropped") is True:
            raise ValueError(
                f"{self.node_name} cannot run after HistoryCropNode; place acoustic roots "
                "strictly pre-crop (R2)."
            )
        batch_size = state.batch_size
        device = state.device
        total_len = self.total_len
        base_seed = _derive_host_seed_from_rng(rng, state, salt=72001, device=device)

        # R1: draw noise floor FIRST and independently of all acoustic sources.
        rng_noise = torch.Generator(device=device).manual_seed(rng_derive_seed(base_seed, 1001))
        noise_floor_std = sample_uniform_range(
            self.noise_floor_std_range, (batch_size,), rng=rng_noise, device=device, dtype=torch.float32
        )

        rng_meta = torch.Generator(device=device).manual_seed(rng_derive_seed(base_seed, 1002))
        probs = self.mode_probs.to(device=device, dtype=torch.float32)
        local_mode_ids = torch.multinomial(
            probs.expand(batch_size, -1), num_samples=1, replacement=True, generator=rng_meta
        ).squeeze(1)
        mode_global_ids = torch.tensor(
            [SUPPORTED_ACOUSTIC_MODES.index(m) for m in self.modes],
            dtype=torch.int64,
            device=device,
        )
        global_mode_ids = mode_global_ids[local_mode_ids]
        snr_db = sample_uniform_range(
            self.snr_db_range, (batch_size,), rng=rng_meta, device=device, dtype=torch.float32
        )
        f0_base = sample_uniform_range(
            self.f0_range, (batch_size,), rng=rng_meta, device=device, dtype=torch.float64
        )
        h_lo, h_hi = self.num_harmonics_range
        num_harmonics = (
            torch.full((batch_size,), h_lo, dtype=torch.int64, device=device)
            if h_lo == h_hi
            else torch.randint(h_lo, h_hi + 1, (batch_size,), generator=rng_meta, device=device)
        )
        rolloff_exp = sample_uniform_range(
            self.rolloff_exp_range, (batch_size,), rng=rng_meta, device=device, dtype=torch.float64
        )
        nf_lo, nf_hi = self.num_formants_range
        num_formants = (
            torch.full((batch_size,), nf_lo, dtype=torch.int64, device=device)
            if nf_lo == nf_hi
            else torch.randint(nf_lo, nf_hi + 1, (batch_size,), generator=rng_meta, device=device)
        )
        formant_freqs = sample_uniform_range(
            self.formant_freq_range, (batch_size, nf_hi), rng=rng_meta, device=device, dtype=torch.float64
        )
        formant_radii = sample_uniform_range(
            self.formant_radius_range, (batch_size, nf_hi), rng=rng_meta, device=device, dtype=torch.float64
        )

        # ADSR events shared across acoustic modes with neutral EventBatch schema.
        ev_lo, ev_hi = self.num_events_range
        if self.full_sustain:
            if self.history_len >= 2:
                # Apply C^2 startup taper strictly inside discarded [0, H // 2) to prevent
                # step-on excitation of narrow off-resonance cascade poles.
                t_tap = torch.arange(total_len, dtype=torch.float64, device=device)[None, :]
                w_tap = float(max(1, self.history_len // 2))
                envelope = _smootherstep(t_tap / w_tap).expand(batch_size, total_len)
            else:
                envelope = torch.ones((batch_size, total_len), dtype=torch.float64, device=device)
            ev_times = torch.zeros((batch_size, ev_hi), dtype=torch.float32, device=device)
            ev_durs = torch.zeros((batch_size, ev_hi), dtype=torch.float32, device=device)
            ev_durs[:, 0] = float(total_len)
            ev_active = torch.zeros((batch_size, ev_hi), dtype=torch.bool, device=device)
            ev_active[:, 0] = True
            ev_adsr = torch.zeros((batch_size, ev_hi, 4), dtype=torch.float32, device=device)
            ev_adsr[:, 0, 2] = 1.0
        else:
            rng_ev = torch.Generator(device=device).manual_seed(rng_derive_seed(base_seed, 1003))
            num_events = (
                torch.full((batch_size,), ev_lo, dtype=torch.int64, device=device)
                if ev_lo == ev_hi
                else torch.randint(ev_lo, ev_hi + 1, (batch_size,), generator=rng_ev, device=device)
            )
            min_smooth = (
                int(math.ceil(2.5 / max(1e-3, 1.0 - self.formant_radius_range[1])))
                if self.formant_topology == "cascade"
                else 0
            )
            envelope, ev_times, ev_durs, ev_active, ev_adsr = _build_adsr_envelopes(
                total_len,
                ev_hi,
                num_events,
                visible_start=self.history_len,
                end_margin=self.stage_delay + self.downstream_delay,
                min_smooth_len=min_smooth,
                rng=rng_ev,
                device=device,
            )

        out_sig = torch.zeros((batch_size, total_len), dtype=torch.float64, device=device)
        actual_f0_base = torch.full((batch_size,), float("nan"), dtype=torch.float64, device=device)
        actual_num_harmonics = torch.full((batch_size,), -1, dtype=torch.int64, device=device)
        t_idx = torch.arange(total_len, device=device, dtype=torch.float64)[None, :]  # [1, T]
        t_norm = torch.linspace(0.0, 1.0, steps=total_len, dtype=torch.float64, device=device)[None, :]
        harm_idx = torch.arange(1, h_hi + 1, device=device, dtype=torch.float64)[None, :]  # [1, H_max]

        for local_idx, mode_name in enumerate(self.modes):
            row_sel = local_mode_ids == local_idx
            if not bool(row_sel.any().item()):
                continue
            row_idx = torch.nonzero(row_sel, as_tuple=False).squeeze(1)
            sub_b = int(row_idx.shape[0])
            rng_mode = torch.Generator(device=device).manual_seed(
                rng_derive_seed(base_seed, 2000 + local_idx)
            )
            sub_f0 = f0_base.index_select(0, row_idx)
            sub_nh = num_harmonics.index_select(0, row_idx)
            sub_roll = rolloff_exp.index_select(0, row_idx)
            sub_env = envelope.index_select(0, row_idx)
            sub_ff = formant_freqs.index_select(0, row_idx)
            sub_fr = formant_radii.index_select(0, row_idx)
            sub_nf = num_formants.index_select(0, row_idx)

            if mode_name == "harmonic_formant":
                # Determine causal alias-safe harmonic count solely from initial f0_base & vib_depth.
                vib_rate = sample_uniform_range(
                    self.vibrato_rate_range, (sub_b,), rng=rng_mode, device=device, dtype=torch.float64
                )
                vib_depth = sample_uniform_range(
                    self.vibrato_depth_range, (sub_b,), rng=rng_mode, device=device, dtype=torch.float64
                )
                vib_phase = sample_uniform_range(
                    (0.0, _TWO_PI), (sub_b,), rng=rng_mode, device=device, dtype=torch.float64
                )
                max_h_by_f0 = torch.floor(
                    0.46 / (sub_f0 * (1.0 + vib_depth)).clamp(min=1e-9)
                ).to(dtype=torch.int64).clamp(min=1)
                eff_nh = torch.minimum(sub_nh, max_h_by_f0)  # [sub_b]
                f0_hi_safe = torch.minimum(
                    torch.full_like(sub_f0, self.f0_range[1]),
                    0.46 / (eff_nh.to(dtype=torch.float64) * (1.0 + vib_depth)).clamp(min=1e-9),
                )
                f0_lo_t = torch.full_like(sub_f0, self.f0_range[0])
                # Pitch contour: steady, linear glide, or 3-note step capped below alias limit.
                contour_kind = torch.randint(0, 3, (sub_b,), generator=rng_mode, device=device)
                f0_end = f0_lo_t + (f0_hi_safe - f0_lo_t).clamp(min=0.0) * torch.rand(
                    (sub_b,), generator=rng_mode, device=device, dtype=torch.float64
                )
                f0_mid = f0_lo_t + (f0_hi_safe - f0_lo_t).clamp(min=0.0) * torch.rand(
                    (sub_b,), generator=rng_mode, device=device, dtype=torch.float64
                )
                glide_f0 = sub_f0[:, None] + (f0_end - sub_f0)[:, None] * t_norm
                w_trans = min(
                    max(16, int(math.ceil(8.0 / max(1e-3, 1.0 - self.formant_radius_range[1])))),
                    max(1, total_len // 6),
                )
                s1 = _smootherstep((t_idx - (float(total_len) / 3.0)) / float(w_trans))
                s2 = _smootherstep((t_idx - (2.0 * float(total_len) / 3.0)) / float(w_trans))
                step_f0 = (
                    sub_f0[:, None]
                    + (f0_mid - sub_f0)[:, None] * s1
                    + (f0_end - f0_mid)[:, None] * s2
                )
                base_contour = torch.where(
                    (contour_kind == 0)[:, None],
                    sub_f0[:, None].expand(sub_b, total_len),
                    torch.where((contour_kind == 1)[:, None], glide_f0, step_f0),
                )
                vibrato = 1.0 + vib_depth[:, None] * torch.sin(
                    torch.remainder(_TWO_PI * vib_rate[:, None] * t_idx + vib_phase[:, None], _TWO_PI)
                )
                f0_cap = (0.46 / eff_nh.to(dtype=torch.float64)).clamp(max=0.45)
                # Preserve smooth symmetric vibrato without hard-clamping negative half-cycles
                # at f0_range[0] (vib_depth <= 0.25 keeps base_contour * vibrato >= 0.75 * f0_lo).
                f0_t = torch.minimum(
                    (base_contour * vibrato).clamp(min=1e-6),
                    f0_cap[:, None],
                )
                harm_ok = harm_idx <= eff_nh[:, None].to(dtype=torch.float64)
                harm_ok[:, 0] = True
                raw_w = torch.where(
                    harm_ok,
                    harm_idx.pow(-sub_roll[:, None]),
                    torch.zeros_like(harm_idx.expand(sub_b, h_hi)),
                )
                harm_w = raw_w / torch.sqrt(raw_w.square().sum(dim=-1, keepdim=True).clamp(min=1e-24))
                phase0 = sample_uniform_range(
                    (0.0, _TWO_PI), (sub_b, h_hi), rng=rng_mode, device=device, dtype=torch.float64
                )
                re_src, _ = self._harmonic_mod(
                    f0_t, phase0=phase0, harmonic_weights=harm_w, out_dtype=torch.float64
                )
                src = math.sqrt(2.0) * re_src * sub_env
                out_sub = self._apply_formants(
                    src,
                    sub_ff,
                    sub_fr,
                    sub_nf,
                    harm_weights=harm_w,
                    f0_t=base_contour,
                    fm_mod_depth=base_contour * vib_depth[:, None],
                    fault_freq=vib_rate,
                    phi_fm=vib_phase,
                    rng=rng_mode,
                    device=device,
                )
                actual_f0_base.index_copy_(0, row_idx, sub_f0)
                actual_num_harmonics.index_copy_(0, row_idx, eff_nh)
            elif mode_name == "fricative_percussive":
                noise_src = torch.randn(
                    (sub_b, total_len), generator=rng_mode, device=device, dtype=torch.float64
                ) * sub_env
                out_sub = self._apply_formants(
                    noise_src,
                    sub_ff,
                    sub_fr,
                    sub_nf,
                    harm_weights=None,
                    f0_t=None,
                    rng=rng_mode,
                    device=device,
                )
            else:
                # rotating_machinery: drifting shaft fundamental + harmonics + AM/FM sidebands
                # (reserves first-order sideband alias margin h * inst_f + f_fault <= 0.46).
                drift_slope = sample_uniform_range(
                    (-0.08, 0.08), (sub_b,), rng=rng_mode, device=device, dtype=torch.float64
                )
                f_fault = sample_uniform_range(
                    (0.02, 0.14), (sub_b,), rng=rng_mode, device=device, dtype=torch.float64
                )
                m_am = sample_uniform_range(
                    (0.1, 0.7), (sub_b,), rng=rng_mode, device=device, dtype=torch.float64
                )
                m_fm = sample_uniform_range(
                    (0.0, 0.015), (sub_b,), rng=rng_mode, device=device, dtype=torch.float64
                )
                phi_am = sample_uniform_range(
                    (0.0, _TWO_PI), (sub_b,), rng=rng_mode, device=device, dtype=torch.float64
                )
                phi_fm = sample_uniform_range(
                    (0.0, _TWO_PI), (sub_b,), rng=rng_mode, device=device, dtype=torch.float64
                )
                # Causal alias-safe harmonic count and unclipped FM depth bounds.
                shaft_min = sub_f0 * (1.0 + torch.minimum(drift_slope, torch.zeros_like(drift_slope)))
                shaft_max = sub_f0 * (1.0 + torch.maximum(drift_slope, torch.zeros_like(drift_slope)))
                sb_avail = (0.46 - f_fault).clamp(min=0.05)
                m_fm = torch.minimum(m_fm, (shaft_min - 1e-4).clamp(min=0.0))
                max_h_by_sb = torch.floor(
                    sb_avail / (sub_f0 * 1.08 + m_fm).clamp(min=1e-9)
                ).to(dtype=torch.int64).clamp(min=1)
                eff_nh = torch.minimum(sub_nh, max_h_by_sb)
                shaft_f = sub_f0[:, None] * (1.0 + drift_slope[:, None] * t_norm)
                fault_arg = torch.remainder(_TWO_PI * f_fault[:, None] * t_idx + phi_fm[:, None], _TWO_PI)
                am_arg = torch.remainder(_TWO_PI * f_fault[:, None] * t_idx + phi_am[:, None], _TWO_PI)
                f_cap = (sb_avail / eff_nh.to(dtype=torch.float64)).clamp(max=0.45)
                m_fm = torch.minimum(m_fm, (f_cap - shaft_max).clamp(min=0.0))
                inst_f = torch.minimum(
                    (shaft_f + m_fm[:, None] * torch.sin(fault_arg)).clamp(min=1e-4),
                    f_cap[:, None],
                )
                harm_ok = harm_idx <= eff_nh[:, None].to(dtype=torch.float64)
                harm_ok[:, 0] = True
                raw_w = torch.where(
                    harm_ok,
                    harm_idx.pow(-sub_roll[:, None]),
                    torch.zeros_like(harm_idx.expand(sub_b, h_hi)),
                )
                harm_w = raw_w / torch.sqrt(raw_w.square().sum(dim=-1, keepdim=True).clamp(min=1e-24))
                phase0 = sample_uniform_range(
                    (0.0, _TWO_PI), (sub_b, h_hi), rng=rng_mode, device=device, dtype=torch.float64
                )
                re_src, _ = self._harmonic_mod(
                    inst_f, phase0=phase0, harmonic_weights=harm_w, out_dtype=torch.float64
                )
                am_env = (1.0 + m_am[:, None] * torch.sin(am_arg)) / torch.sqrt(
                    1.0 + 0.5 * m_am.square()[:, None]
                )
                src = math.sqrt(2.0) * re_src * am_env * sub_env
                shaft_eff = torch.minimum(shaft_f.clamp(min=1e-4), f_cap[:, None])
                out_sub = self._apply_formants(
                    src,
                    sub_ff,
                    sub_fr,
                    sub_nf,
                    harm_weights=harm_w,
                    f0_t=shaft_eff,
                    am_mod_depth=m_am,
                    fm_mod_depth=m_fm,
                    fault_freq=f_fault,
                    phi_am=phi_am,
                    phi_fm=phi_fm,
                    rng=rng_mode,
                    device=device,
                )
                actual_f0_base.index_copy_(0, row_idx, sub_f0)
                actual_num_harmonics.index_copy_(0, row_idx, eff_nh)

            out_sig.index_copy_(0, row_idx, out_sub)

        # R1 noise-floor-first analytic nominal amplitude scaling (zero empirical std/max).
        amp_scale = noise_floor_std.to(dtype=torch.float64) * torch.pow(
            10.0, snr_db.to(dtype=torch.float64) / 20.0
        )
        latent = (out_sig * amp_scale[:, None]).to(dtype=torch.float32)[:, None, :]  # [B, 1, H + L]
        is_binary = torch.zeros((batch_size, 1), dtype=torch.bool, device=device)
        emit_root_outputs(
            state,
            latent=latent,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
            is_binary=is_binary,
        )

        state.meta["_acoustic_representation"] = "acoustic"
        req_history = record_causal_memory_history(state.meta, self.required_burnin + 1)

        if self.events_key is not None:
            ev_id_grid = torch.arange(ev_hi, device=device, dtype=torch.float32)[None, :].expand(
                batch_size, ev_hi
            )
            ev_params = torch.cat(
                [
                    ev_id_grid[:, :, None],
                    ev_durs[:, :, None],
                    ev_active.to(dtype=torch.float32)[:, :, None],
                    ev_adsr,
                ],
                dim=-1,
            )  # [B, E, 7]
            state.data[self.events_key] = EventBatch(
                times=ev_times,
                type_ids=torch.zeros((batch_size, ev_hi), dtype=torch.int64, device=device),
                params=ev_params,
                mask=ev_active,
                schema=_ACOUSTIC_EVENT_SCHEMA,
                meta={"node_name": self.node_name, "time_unit": "samples"},
            )

        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={
                "representation": "acoustic",
                "acoustic_noise_floor_std": noise_floor_std,
                "acoustic_mode_ids": global_mode_ids,
                "snr_db": snr_db,
                "f0_base": actual_f0_base.to(dtype=torch.float32),
                "num_harmonics": actual_num_harmonics,
                "rolloff_exp": rolloff_exp.to(dtype=torch.float32),
                "num_formants": num_formants,
                "formant_freqs": formant_freqs.to(dtype=torch.float32),
                "formant_radii": formant_radii.to(dtype=torch.float32),
                "formant_topology": self.formant_topology,
                "resonator_output_mode": self.resonator_output_mode,
                "required_history_len": req_history,
                "saw_text": False,
            },
        )
        if self.emit_labels:
            state.y["acoustic_mode"] = global_mode_ids
            state.y["acoustic_f0_base"] = actual_f0_base.to(dtype=torch.float32)
            state.y["acoustic_num_harmonics"] = actual_num_harmonics
            state.y["acoustic_snr_db"] = snr_db
            state.y["acoustic_num_formants"] = num_formants
            label_names = dict(state.meta.get("label_names", {}))
            label_names["acoustic_mode"] = list(SUPPORTED_ACOUSTIC_MODES)
            state.meta["label_names"] = label_names
        return state


class SpectrogramPatchNode(ProcessNode):
    """Pre-crop structured TF-mask synthesizer using causal frame-start overlap-add (R4).

    Never calls ``torch.istft(..., center=True)``. Each frame ``f`` is synthesized
    via ``irfft(..., norm="ortho")``, multiplied by a COLA periodic Hann window,
    and overlap-added strictly onto ``[f * hop_length, f * hop_length + n_fft)``
    using ``n_fft // hop_length`` disjoint zero-atomic residue additions.

    Requires ``history_len >= n_fft``, ``n_fft % hop_length == 0``, and
    ``n_fft // hop_length >= 2``. Uses analytic frame-level Parseval scaling
    (zero whole-window normalization) and noise-floor-first amplitude scaling (R1).

    Lean: ``lean/Aiono/Spectral/RF.lean`` (``frameStartOLA_causal``,
    ``frameStartOLA_full_support_of_ge_nfft``, and
    ``centeredOLA_leaks_future_counterexample``).
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int,
        n_fft: int = 64,
        hop_length: int = 16,
        patterns: tuple[str, ...] = SUPPORTED_SPECTROGRAM_PATTERNS,
        pattern_probs: tuple[float, ...] | None = None,
        snr_db_range: tuple[float, float] = (0.0, 20.0),
        noise_floor_std_range: tuple[float, float] = (0.05, 0.25),
        downstream_delay: int = 0,
        emit_labels: bool = False,
        out_key: str = "latent",
        events_key: str | None = "events",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "SpectrogramPatchNode",
    ) -> None:
        super().__init__()
        if not isinstance(node_name, str) or not node_name:
            raise ValueError(f"node_name must be a non-empty string, got {node_name!r}.")
        self.total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=1)
        self.seq_len = seq_len
        self.history_len = history_len

        if isinstance(n_fft, bool) or not isinstance(n_fft, int) or n_fft < 4:
            raise ValueError(f"n_fft must be an int >= 4, got {n_fft!r}.")
        if isinstance(hop_length, bool) or not isinstance(hop_length, int) or hop_length < 1:
            raise ValueError(f"hop_length must be an int >= 1, got {hop_length!r}.")
        if n_fft % hop_length != 0 or (n_fft // hop_length) < 2:
            raise ValueError(
                f"Periodic Hann COLA requires n_fft % hop_length == 0 and "
                f"n_fft // hop_length >= 2; got n_fft={n_fft}, hop_length={hop_length}."
            )
        if history_len < n_fft:
            raise ValueError(
                f"{node_name} history_len={history_len} must be >= n_fft={n_fft} (R4)."
            )
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.overlap_factor = n_fft // hop_length
        self.n_freqs = n_fft // 2 + 1

        # Verify first-order COLA sum invariance on periodic Hann window.
        hann_chk = torch.hann_window(n_fft, periodic=True, dtype=torch.float64)
        cola_sum = hann_chk.reshape(self.overlap_factor, hop_length).sum(dim=0)
        expected_sum = 0.5 * float(self.overlap_factor)
        if not bool(torch.allclose(cola_sum, torch.full_like(cola_sum, expected_sum), atol=1e-12)):
            raise ValueError(
                f"Periodic Hann window failed COLA sum check for n_fft={n_fft}, hop={hop_length}."
            )
        self.register_buffer("hann_window_f64", hann_chk, persistent=False)

        validate_unique_names(
            tuple(patterns),
            allowed=SUPPORTED_SPECTROGRAM_PATTERNS,
            context="SpectrogramPatchNode.patterns",
        )
        self.patterns = tuple(patterns)
        probs = sample_normalized_probs(
            pattern_probs, len(self.patterns), name="SpectrogramPatchNode.pattern_probs"
        )
        self.register_buffer("pattern_probs", probs)
        self.snr_db_range = validate_range(snr_db_range, name="snr_db_range")
        self.noise_floor_std_range = validate_range(
            noise_floor_std_range, name="noise_floor_std_range", positive=True
        )
        if (
            isinstance(downstream_delay, bool)
            or not isinstance(downstream_delay, int)
            or downstream_delay < 0
        ):
            raise ValueError(
                f"downstream_delay must be a non-negative int, got {downstream_delay!r}."
            )
        if self.total_len - 2 - downstream_delay < 0:
            raise ValueError(
                f"{node_name} total_len={self.total_len} is too short for "
                f"downstream_delay={downstream_delay} plus zero initial Hann sample."
            )
        self.downstream_delay = downstream_delay
        if not isinstance(emit_labels, bool):
            raise TypeError(f"emit_labels must be a bool, got {type(emit_labels).__name__}.")
        self.emit_labels = emit_labels
        self.out_key = out_key
        self.events_key = events_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

    def synthesize_from_frames(
        self,
        mag_mask: torch.Tensor,
        *,
        norm_energy_ref: torch.Tensor | None = None,
        coherent: bool,
        rng: torch.Generator,
        out_len: int | None = None,
    ) -> torch.Tensor:
        """Synthesize time-domain signal from TF magnitude mask ``[B, F, n_freqs]``.

        Applies frame-local analytic Parseval scaling (never whole-window
        normalization), ``irfft(..., norm="ortho")``, COLA periodic Hann
        windowing, and deterministic zero-atomic frame-start overlap-add where
        frame ``f`` is supported strictly on ``[f * hop, f * hop + n_fft)``.
        """
        if mag_mask.ndim != 3 or int(mag_mask.shape[2]) != self.n_freqs:
            raise ValueError(
                f"mag_mask must have shape [B, F, {self.n_freqs}], got {tuple(mag_mask.shape)}."
            )
        batch_size, num_frames, _ = mag_mask.shape
        device = mag_mask.device
        target_len = self.total_len if out_len is None else out_len
        if norm_energy_ref is not None and norm_energy_ref.shape != mag_mask.shape:
            raise ValueError(
                f"norm_energy_ref shape {tuple(norm_energy_ref.shape)} must match "
                f"mag_mask shape {tuple(mag_mask.shape)}."
            )
        if num_frames == 0 or target_len == 0:
            return torch.zeros((batch_size, target_len), dtype=torch.float64, device=device)

        mag = mag_mask.to(dtype=torch.float64).clamp(min=0.0)
        ref = (
            mag
            if norm_energy_ref is None
            else norm_energy_ref.to(device=device, dtype=torch.float64).clamp(min=0.0)
        )
        if self.n_fft % 2 == 0:
            energy_f = (
                ref[:, :, 0].square()
                + 2.0 * ref[:, :, 1:-1].square().sum(dim=-1)
                + ref[:, :, -1].square()
            )
        else:
            energy_f = ref[:, :, 0].square() + 2.0 * ref[:, :, 1:].square().sum(dim=-1)
        active_f = energy_f > 1e-24
        frame_gain = torch.where(
            active_f,
            torch.sqrt(float(self.n_fft) / energy_f.clamp(min=1e-24)),
            torch.zeros_like(energy_f),
        )  # [B, F]

        if coherent:
            phi0 = sample_uniform_range(
                (0.0, _TWO_PI), (batch_size, self.n_freqs), rng=rng, device=device, dtype=torch.float64
            )
            # Zero DC (and even Nyquist) initial phase BEFORE frame advance so Nyquist
            # keeps its exact alternating real sign (-1)^(f * hop_length) across odd hops.
            phi0 = phi0.clone()
            phi0[:, 0] = 0.0
            if self.n_fft % 2 == 0:
                phi0[:, -1] = 0.0
            f_idx = torch.arange(num_frames, device=device, dtype=torch.float64)[None, :, None]
            k_idx = torch.arange(self.n_freqs, device=device, dtype=torch.float64)[None, None, :]
            phase = torch.remainder(
                phi0[:, None, :] + _TWO_PI * k_idx * f_idx * (float(self.hop_length) / float(self.n_fft)),
                _TWO_PI,
            )
            z_re = torch.cos(phase)
            z_im = torch.sin(phase)
            z_im[:, :, 0] = 0.0
            if self.n_fft % 2 == 0:
                z_im[:, :, -1] = 0.0
            spec = torch.complex(z_re * (mag * frame_gain[:, :, None]), z_im * (mag * frame_gain[:, :, None]))
            win_scale = 1.0 / (0.5 * float(self.overlap_factor))
        else:
            z = sample_hermitian_unit_noise(
                (batch_size, num_frames),
                self.n_fft,
                rng=rng,
                device=device,
                dtype=torch.float64,
            )
            spec = z * (mag * frame_gain[:, :, None])
            # Residue-wise window-energy norm gives exact pointwise unit variance even for R == 2.
            win_scale = 1.0

        frames = torch.fft.irfft(spec, n=self.n_fft, dim=-1, norm="ortho")  # [B, F, n_fft]
        win = self.hann_window_f64.to(device=device, dtype=torch.float64) * win_scale
        frames_win = frames * win[None, None, :]  # [B, F, n_fft]

        buf_len = max((num_frames - 1) * self.hop_length + self.n_fft, target_len)
        out_buf = torch.zeros((batch_size, buf_len), dtype=torch.float64, device=device)
        hop = self.hop_length
        # R disjoint zero-atomic residue slices preserve exact frame-start support [f*hop, f*hop + n_fft).
        for r_idx in range(self.overlap_factor):
            chunk = frames_win[:, :, r_idx * hop : (r_idx + 1) * hop].reshape(
                batch_size, num_frames * hop
            )
            out_buf[:, r_idx * hop : (num_frames + r_idx) * hop] += chunk
        out = out_buf[:, :target_len]
        if not coherent:
            win_sq_sum = (
                self.hann_window_f64.to(device=device, dtype=torch.float64)
                .reshape(self.overlap_factor, hop)
                .square()
                .sum(dim=0)
            )  # [hop], constant 3R/8 for R >= 3; exact residue energy for R == 2
            res_idx = torch.arange(target_len, device=device, dtype=torch.int64) % hop
            out = out * torch.rsqrt(win_sq_sum.index_select(0, res_idx).clamp(min=1e-24))[None, :]
        return out

    def _build_pattern_mask(
        self,
        pattern: str,
        batch_size: int,
        num_frames: int,
        *,
        rng: torch.Generator,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(mag, energy_ref, ev_f_start, ev_f_end, ev_bin_lo, ev_bin_hi)``."""
        f_grid = torch.arange(num_frames, device=device, dtype=torch.int64)[None, :, None]  # [1, F, 1]
        k_grid = torch.arange(self.n_freqs, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, K]
        hi_k = max(2, self.n_freqs - 2)
        lo_k = 1
        mag = torch.zeros((batch_size, num_frames, self.n_freqs), dtype=torch.float64, device=device)
        energy_ref: torch.Tensor | None = None

        # Ensure sampled patches always overlap the visible window [history_len, total_len)
        # and exclude trailing frames whose only visible sample hits periodic hann[0] == 0
        # or falls past downstream_delay (e.g. symmetric Hann microphone FIR zero first tap).
        max_vis_frame = max(0, (self.total_len - 2 - self.downstream_delay) // self.hop_length)
        num_eff_frames = min(num_frames, max_vis_frame + 1)
        min_vis_frame = max(0, (self.history_len - self.n_fft // 2 + self.hop_length - 1) // self.hop_length)
        min_vis_frame = min(min_vis_frame, max(0, num_eff_frames - 1))
        avail_vis = max(1, num_eff_frames - min_vis_frame)
        min_span = max(2, avail_vis // 4) if avail_vis >= 2 else 1
        span = torch.randint(
            min_span, max(min_span + 1, avail_vis + 1), (batch_size,), generator=rng, device=device
        )
        max_fs_off = (avail_vis - span).clamp(min=0)
        f_start = min_vis_frame + torch.floor(
            torch.rand((batch_size,), generator=rng, device=device) * (max_fs_off.to(dtype=torch.float32) + 1.0)
        ).to(dtype=torch.int64).clamp(max=max(0, avail_vis - 1))
        f_end = (f_start + span).clamp(max=num_eff_frames)
        in_time = (f_grid >= f_start[:, None, None]) & (f_grid < f_end[:, None, None])

        if pattern == "tonal_tracks":
            b0 = torch.randint(lo_k, hi_k + 1, (batch_size,), generator=rng, device=device)
            b1 = torch.randint(lo_k, hi_k + 1, (batch_size,), generator=rng, device=device)
            track_mask = in_time & ((k_grid == b0[:, None, None]) | (k_grid == b1[:, None, None]))
            mag = track_mask.to(dtype=torch.float64)
            bin_lo = torch.minimum(b0, b1)
            bin_hi = torch.maximum(b0, b1)
        elif pattern in ("linear_chirps", "log_chirps"):
            b0 = torch.randint(lo_k, hi_k + 1, (batch_size,), generator=rng, device=device)
            b1 = torch.randint(lo_k, hi_k + 1, (batch_size,), generator=rng, device=device)
            rel = (
                (f_grid.to(dtype=torch.float64) - f_start[:, None, None].to(dtype=torch.float64))
                / (span[:, None, None].to(dtype=torch.float64) - 1.0).clamp(min=1.0)
            ).clamp(0.0, 1.0)
            if pattern == "linear_chirps":
                center_k = b0[:, None, None].to(dtype=torch.float64) + rel * (
                    b1 - b0
                )[:, None, None].to(dtype=torch.float64)
            else:
                log0 = torch.log(b0.to(dtype=torch.float64).clamp(min=1.0))
                log1 = torch.log(b1.to(dtype=torch.float64).clamp(min=1.0))
                center_k = torch.exp(log0[:, None, None] + rel * (log1 - log0)[:, None, None])
            mag = torch.where(
                in_time & (k_grid >= lo_k) & (k_grid <= hi_k),
                torch.exp(-0.5 * ((k_grid.to(dtype=torch.float64) - center_k) / 0.85).square()),
                torch.zeros_like(mag),
            )
            bin_lo = torch.minimum(b0, b1)
            bin_hi = torch.maximum(b0, b1)
        elif pattern == "broadband_impulses":
            f_imp = torch.randint(min_vis_frame, num_eff_frames, (batch_size,), generator=rng, device=device)
            f_start = f_imp
            f_end = (f_imp + 1).clamp(max=num_eff_frames)
            mid_k = max(lo_k, min(hi_k, (lo_k + hi_k) // 2))
            b0 = torch.randint(lo_k, max(lo_k + 1, mid_k + 1), (batch_size,), generator=rng, device=device)
            b1 = torch.randint(mid_k, hi_k + 1, (batch_size,), generator=rng, device=device)
            imp_mask = (f_grid == f_imp[:, None, None]) & (k_grid >= b0[:, None, None]) & (k_grid <= b1[:, None, None])
            mag = imp_mask.to(dtype=torch.float64)
            bin_lo, bin_hi = b0, b1
        elif pattern == "checkerboard_bands":
            tile_f = max(2, num_frames // 8)
            tile_k = max(2, self.n_freqs // 8)
            mid_k = max(lo_k, min(hi_k, (lo_k + hi_k) // 2))
            b0 = torch.randint(lo_k, max(lo_k + 1, mid_k + 1), (batch_size,), generator=rng, device=device)
            b1 = torch.randint(mid_k, hi_k + 1, (batch_size,), generator=rng, device=device)
            anchor_parity = ((f_start // tile_f) + (b0 // tile_k)) % 2
            parity = (((f_grid // tile_f) + (k_grid // tile_k)) % 2) == anchor_parity[:, None, None]
            cb_mask = in_time & (k_grid >= b0[:, None, None]) & (k_grid <= b1[:, None, None]) & parity
            mag = cb_mask.to(dtype=torch.float64)
            bin_lo, bin_hi = b0, b1
        else:
            # spectral_notches: broadband background normalized by UN-NOTCHED template energy.
            b0 = torch.full((batch_size,), lo_k, dtype=torch.int64, device=device)
            b1 = torch.full((batch_size,), hi_k, dtype=torch.int64, device=device)
            bg_mask = in_time & (k_grid >= b0[:, None, None]) & (k_grid <= b1[:, None, None])
            energy_ref = bg_mask.to(dtype=torch.float64)
            n_lo_hi = max(lo_k + 1, hi_k)
            n_lo = torch.randint(lo_k, n_lo_hi, (batch_size,), generator=rng, device=device)
            n_w = max(1, self.n_freqs // 6)
            n_hi = (n_lo + n_w).clamp(max=hi_k)
            if hi_k > lo_k:
                # Guarantee at least one surviving background bin across all notch spans on small n_fft.
                n_hi = torch.where((n_lo == lo_k) & (n_hi == hi_k), n_hi - 1, n_hi)
            # Ensure notch fits strictly within each row's background span so un-notched frames remain.
            nf_len = torch.clamp(span // 2, min=1)
            nf_slack = (f_end - f_start - nf_len).clamp(min=0)
            nf_start = f_start + torch.floor(
                torch.rand((batch_size,), generator=rng, device=device)
                * (nf_slack.to(dtype=torch.float32) + 1.0)
            ).to(dtype=torch.int64)
            nf_end = torch.minimum(nf_start + nf_len, f_end)
            notch = (
                in_time
                & (f_grid >= nf_start[:, None, None])
                & (f_grid < nf_end[:, None, None])
                & (k_grid >= n_lo[:, None, None])
                & (k_grid <= n_hi[:, None, None])
            )
            mag = (bg_mask & ~notch).to(dtype=torch.float64)
            # Align EventBatch bounds with the actual notch interval and notch frequency bins.
            f_start, f_end = nf_start, nf_end
            bin_lo, bin_hi = n_lo, n_hi

        return mag, energy_ref, f_start, f_end, bin_lo, bin_hi

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Synthesize pre-crop TF-mask signals via causal frame-start overlap-add."""
        self._record_seed(state, rng)
        if state.meta.get("_history_cropped") is True:
            raise ValueError(
                f"{self.node_name} cannot run after HistoryCropNode; place STFT roots "
                "strictly pre-crop (R2, R4)."
            )
        batch_size = state.batch_size
        device = state.device
        total_len = self.total_len
        num_frames = math.ceil(total_len / self.hop_length)
        base_seed = _derive_host_seed_from_rng(rng, state, salt=73001, device=device)

        rng_noise = torch.Generator(device=device).manual_seed(rng_derive_seed(base_seed, 1001))
        noise_floor_std = sample_uniform_range(
            self.noise_floor_std_range, (batch_size,), rng=rng_noise, device=device, dtype=torch.float32
        )
        rng_meta = torch.Generator(device=device).manual_seed(rng_derive_seed(base_seed, 1002))
        probs = self.pattern_probs.to(device=device, dtype=torch.float32)
        local_pat = torch.multinomial(
            probs.expand(batch_size, -1), num_samples=1, replacement=True, generator=rng_meta
        ).squeeze(1)
        pat_global_ids = torch.tensor(
            [SUPPORTED_SPECTROGRAM_PATTERNS.index(p) for p in self.patterns],
            dtype=torch.int64,
            device=device,
        )
        global_pat_ids = pat_global_ids[local_pat]
        snr_db = sample_uniform_range(
            self.snr_db_range, (batch_size,), rng=rng_meta, device=device, dtype=torch.float32
        )

        out_sig = torch.zeros((batch_size, total_len), dtype=torch.float64, device=device)
        ev_start = torch.zeros((batch_size, 1), dtype=torch.float32, device=device)
        ev_dur = torch.zeros((batch_size, 1), dtype=torch.float32, device=device)
        ev_active_all = torch.zeros((batch_size, 1), dtype=torch.bool, device=device)
        ev_bin_lo = torch.zeros((batch_size, 1), dtype=torch.float32, device=device)
        ev_bin_hi = torch.zeros((batch_size, 1), dtype=torch.float32, device=device)
        f_idx_vec = torch.arange(num_frames, device=device, dtype=torch.int64)[None, :]  # [1, F]

        for local_idx, pat_name in enumerate(self.patterns):
            row_sel = local_pat == local_idx
            if not bool(row_sel.any().item()):
                continue
            row_idx = torch.nonzero(row_sel, as_tuple=False).squeeze(1)
            sub_b = int(row_idx.shape[0])
            rng_pat = torch.Generator(device=device).manual_seed(
                rng_derive_seed(base_seed, 2000 + local_idx)
            )
            mag, ref, f_s, f_e, b_lo, b_hi = self._build_pattern_mask(
                pat_name, sub_b, num_frames, rng=rng_pat, device=device
            )
            sub_sig = self.synthesize_from_frames(
                mag,
                norm_energy_ref=ref,
                coherent=(pat_name in _COHERENT_SPECTROGRAM_PATTERNS),
                rng=rng_pat,
                out_len=total_len,
            )
            out_sig.index_copy_(0, row_idx, sub_sig)
            if pat_name == "spectral_notches":
                frame_has_bg = (
                    (ref.abs().amax(dim=-1) > 0.0)
                    if ref is not None
                    else torch.ones((sub_b, num_frames), dtype=torch.bool, device=device)
                )
                in_notch_f = (f_idx_vec >= f_s[:, None]) & (f_idx_vec < f_e[:, None])
                supp_f = in_notch_f & frame_has_bg
                # Also require at least one non-zero synthesized sample in [0, total_len).
                row_has_sig = sub_sig.abs().amax(dim=-1) > 0.0
                row_ok = supp_f.any(dim=1) & row_has_sig & ((f_s * self.hop_length + 1) < total_len)
                eff_fs = torch.where(
                    supp_f, f_idx_vec, torch.full_like(f_idx_vec, num_frames)
                ).amin(dim=1)
                eff_fe = torch.where(
                    supp_f, f_idx_vec + 1, torch.zeros_like(f_idx_vec)
                ).amax(dim=1)
            else:
                # Derive exact active frame bounds from non-zero mask bins supported strictly
                # within (f * hop + 1 < total_len) since periodic hann[0] == 0.
                supp_f = (mag.abs().amax(dim=-1) > 0.0) & ((f_idx_vec * self.hop_length + 1) < total_len)
                row_has_sig = sub_sig.abs().amax(dim=-1) > 0.0
                row_ok = supp_f.any(dim=1) & row_has_sig
                eff_fs = torch.where(
                    supp_f, f_idx_vec, torch.full_like(f_idx_vec, num_frames)
                ).amin(dim=1)
                eff_fe = torch.where(
                    supp_f, f_idx_vec + 1, torch.zeros_like(f_idx_vec)
                ).amax(dim=1)
            s_samp = torch.where(row_ok, eff_fs * self.hop_length, torch.zeros_like(eff_fs)).to(
                dtype=torch.float32
            )
            end_samp = torch.minimum(
                ((eff_fe - 1).clamp(min=0) * self.hop_length + self.n_fft).to(dtype=torch.float32),
                torch.full_like(s_samp, float(total_len)),
            )
            dur_samp = torch.where(row_ok, (end_samp - s_samp).clamp(min=0.0), torch.zeros_like(s_samp))
            ev_start[row_idx, 0] = s_samp
            ev_dur[row_idx, 0] = dur_samp
            ev_active_all[row_idx, 0] = row_ok & (dur_samp > 0.0)
            ev_bin_lo[row_idx, 0] = b_lo.to(dtype=torch.float32)
            ev_bin_hi[row_idx, 0] = b_hi.to(dtype=torch.float32)

        amp_scale = noise_floor_std.to(dtype=torch.float64) * torch.pow(
            10.0, snr_db.to(dtype=torch.float64) / 20.0
        )
        latent = (out_sig * amp_scale[:, None]).to(dtype=torch.float32)[:, None, :]  # [B, 1, H + L]
        is_binary = torch.zeros((batch_size, 1), dtype=torch.bool, device=device)
        emit_root_outputs(
            state,
            latent=latent,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
            is_binary=is_binary,
        )

        state.meta["_acoustic_representation"] = "acoustic"
        # Require H >= n_fft downstream as well when cascaded with AcousticReverbNode.
        req_history = record_causal_memory_history(state.meta, self.n_fft + 1)

        if self.events_key is not None:
            ev_active = ev_active_all
            ev_params = torch.cat(
                [
                    torch.zeros((batch_size, 1, 1), dtype=torch.float32, device=device),
                    ev_dur[:, :, None],
                    ev_active.to(dtype=torch.float32)[:, :, None],
                    ev_bin_lo[:, :, None],
                    ev_bin_hi[:, :, None],
                ],
                dim=-1,
            )  # [B, 1, 5]
            state.data[self.events_key] = EventBatch(
                times=ev_start,
                type_ids=torch.zeros((batch_size, 1), dtype=torch.int64, device=device),
                params=ev_params,
                mask=ev_active,
                schema=_SPECTROGRAM_EVENT_SCHEMA,
                meta={"node_name": self.node_name, "time_unit": "samples"},
            )

        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={
                "representation": "acoustic",
                "acoustic_noise_floor_std": noise_floor_std,
                "pattern_ids": global_pat_ids,
                "snr_db": snr_db,
                "n_fft": self.n_fft,
                "hop_length": self.hop_length,
                "required_history_len": req_history,
                "saw_text": False,
            },
        )
        if self.emit_labels:
            state.y["spectrogram_pattern"] = global_pat_ids
            state.y["spectrogram_snr_db"] = snr_db
            label_names = dict(state.meta.get("label_names", {}))
            label_names["spectrogram_pattern"] = list(SUPPORTED_SPECTROGRAM_PATTERNS)
            state.meta["label_names"] = label_names
        return state


class AcousticReverbNode(ProcessNode):
    """Pre-crop causal exponential RIR + optional Hann-sinc microphone bandpass FIR (R2, R3).

    Validates pre-crop placement (``_history_cropped`` not set) and summed
    causal history budget ``H >= H_upstream + (rir_len - 1) + mic_tail``.
    Uses ``CausalLinearMemoryOp(method="direct")`` by default for strict
    bit-exact causality, or optional ``use_fft_conv=True`` using the tight
    short-kernel FFT zero-pad bound ``m >= T + K - 1``.

    Lean: ``lean/Aiono/Spectral/RF.lean`` (``cascadeCausalFIR_history_sufficient``,
    ``cyclicConv_shortKernel_eq_causalLinearConv``, and
    ``causalFIR_post_crop_eq_biInfinite``).
    """

    def __init__(
        self,
        *,
        history_len: int,
        rir_len: int = 33,
        decay_rate_range: tuple[float, float] = (0.08, 0.35),
        direct_to_reverb_db_range: tuple[float, float] = (0.0, 12.0),
        mic_fir_len: int = 0,
        mic_low_freq_range: tuple[float, float] = (0.02, 0.08),
        mic_high_freq_range: tuple[float, float] = (0.25, 0.45),
        use_fft_conv: bool = False,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        events_key: str | None = "events",
        node_name: str = "AcousticReverbNode",
    ) -> None:
        super().__init__()
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 0:
            raise ValueError(f"history_len must be a non-negative int, got {history_len!r}.")
        if isinstance(rir_len, bool) or not isinstance(rir_len, int) or rir_len < 1:
            raise ValueError(f"rir_len must be an int >= 1, got {rir_len!r}.")
        if isinstance(mic_fir_len, bool) or not isinstance(mic_fir_len, int) or (mic_fir_len != 0 and mic_fir_len < 3):
            raise ValueError(f"mic_fir_len must be 0 or an int >= 3, got {mic_fir_len!r}.")
        if not isinstance(use_fft_conv, bool):
            raise TypeError(f"use_fft_conv must be a bool, got {type(use_fft_conv).__name__}.")
        self.history_len = history_len
        self.rir_len = rir_len
        self.decay_rate_range = validate_range(
            decay_rate_range, name="decay_rate_range", positive=True
        )
        self.direct_to_reverb_db_range = validate_range(
            direct_to_reverb_db_range, name="direct_to_reverb_db_range"
        )
        self.mic_fir_len = mic_fir_len
        self.mic_low_freq_range = validate_range(
            mic_low_freq_range, name="mic_low_freq_range", positive=True
        )
        self.mic_high_freq_range = validate_range(
            mic_high_freq_range, name="mic_high_freq_range", positive=True
        )
        if self.mic_fir_len > 0:
            if self.mic_high_freq_range[1] >= 0.5:
                raise ValueError(
                    f"mic_high_freq_range high must be < 0.5, got {self.mic_high_freq_range}."
                )
            if self.mic_low_freq_range[1] >= self.mic_high_freq_range[0]:
                raise ValueError(
                    f"Require mic_low_freq_range[1] ({self.mic_low_freq_range[1]}) < "
                    f"mic_high_freq_range[0] ({self.mic_high_freq_range[0]})."
                )
        self.use_fft_conv = use_fft_conv
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.events_key = events_key
        self.node_name = node_name
        self._fir_op = CausalLinearMemoryOp(method="fft" if use_fft_conv else "direct")

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply pre-crop causal exponential RIR and optional microphone bandpass FIR."""
        self._record_seed(state, rng)
        if state.meta.get("_history_cropped") is True:
            raise ValueError(
                f"{self.node_name} cannot run after HistoryCropNode; place memoryful "
                "reverberation and mic filters strictly pre-crop (R2)."
            )
        from .graph import _has_iq_representation_meta

        if _has_iq_representation_meta(state.meta):
            raise ValueError(
                f"{self.node_name} operates on real acoustic/passband signals, got "
                "representation='iq'. Use RFMultipathNode for complex I/Q pairs (R6)."
            )
        if self.in_key not in state.data:
            raise ValueError(f"{self.node_name} requires '{self.in_key}' in state.data.")
        signal = state.data[self.in_key]
        if not isinstance(signal, torch.Tensor) or signal.ndim != 3:
            raise ValueError(
                f"{self.node_name} expects [B, C, H+L] tensor, got {type(signal).__name__} "
                f"with shape {getattr(signal, 'shape', None)}."
            )
        if signal.is_complex() or not signal.is_floating_point():
            raise TypeError(
                f"{self.node_name} expects real floating-point tensor, got {signal.dtype}."
            )
        batch_size, channels, total_len = signal.shape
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
            raw_contract = cand

        rir_tail = self.rir_len - 1
        mic_tail = (self.mic_fir_len - 1) if self.mic_fir_len > 0 else 0
        total_tail = rir_tail + mic_tail
        upstream_req = collect_causal_memory_history(state.meta)
        summed_req = upstream_req + total_tail
        if self.history_len < summed_req:
            raise ValueError(
                f"{self.node_name} history_len={self.history_len} is insufficient for "
                f"cascaded causal FIR requirement {summed_req} "
                f"(upstream={upstream_req} + rir_tail={rir_tail} + mic_tail={mic_tail})."
            )

        device = signal.device
        decay = sample_uniform_range(
            self.decay_rate_range, (batch_size, channels), rng=rng, device=device, dtype=torch.float64
        )
        drr_db = sample_uniform_range(
            self.direct_to_reverb_db_range, (batch_size, channels), rng=rng, device=device, dtype=torch.float64
        )
        if self.rir_len == 1:
            h_rir = torch.ones((batch_size, channels, 1), dtype=torch.float64, device=device)
            reported_drr_db = torch.full((batch_size, channels), float("inf"), dtype=torch.float64, device=device)
        else:
            tap_idx = torch.arange(self.rir_len, dtype=torch.float64, device=device)[None, None, :]
            # Shift exponent to tap 1 so fast decay rates never underflow the tail norm clamp.
            env = torch.exp(-decay[:, :, None] * (tap_idx - 1.0).clamp(min=0.0))
            env[:, :, 0] = 0.0
            tail_raw = torch.randn(
                (batch_size, channels, self.rir_len), generator=rng, device=device, dtype=torch.float64
            ) * env
            # Normalize realized tail strictly by its own L2 norm so realized DRR == direct_to_reverb_db.
            tail_norm = tail_raw.square().sum(dim=-1, keepdim=True).clamp(min=1e-300)
            tail_unit = tail_raw * torch.rsqrt(tail_norm)
            drr_lin = torch.pow(10.0, drr_db / 10.0)
            direct_amp = torch.sqrt(drr_lin / (drr_lin + 1.0))
            tail_scale = torch.sqrt(1.0 / (drr_lin + 1.0))
            h_rir = tail_unit * tail_scale[:, :, None]
            h_rir[:, :, 0] = direct_amp
            h_rir = h_rir / torch.sqrt(h_rir.square().sum(dim=-1, keepdim=True).clamp(min=1e-300))
            reported_drr_db = drr_db

        cur = self._fir_op(signal, h_rir, use_float64=True)
        mic_low: torch.Tensor | None = None
        mic_high: torch.Tensor | None = None
        if self.mic_fir_len > 0:
            mic_low = sample_uniform_range(
                self.mic_low_freq_range, (batch_size, channels), rng=rng, device=device, dtype=torch.float64
            )
            mic_high = sample_uniform_range(
                self.mic_high_freq_range, (batch_size, channels), rng=rng, device=device, dtype=torch.float64
            )
            h_mic = design_bandpass_fir_fp64(mic_low, mic_high, self.mic_fir_len, device=device)
            cur = self._fir_op(cur, h_mic, use_float64=True)
        state.data[self.out_key] = cur.to(dtype=signal.dtype)

        if raw_contract is not None and self.contract_key is not None:
            is_identity = (self.rir_len == 1) and (self.mic_fir_len == 0)
            if is_identity:
                state.data[self.contract_key] = raw_contract
            else:
                new_obs = raw_contract.obs_mask
                for stage_len in (self.rir_len, self.mic_fir_len if self.mic_fir_len > 0 else 1):
                    if stage_len > 1:
                        padded_obs = F.pad(new_obs, (stage_len - 1, 0), value=True)
                        new_obs = padded_obs.unfold(dimension=-1, size=stage_len, step=1).all(dim=-1)
                state.data[self.contract_key] = raw_contract.replace(
                    obs_mask=new_obs,
                    is_binary=torch.zeros_like(raw_contract.is_binary),
                    is_categorical=torch.zeros_like(raw_contract.is_categorical),  # type: ignore[arg-type]
                )

        _expand_event_durations(
            state,
            events_key=self.events_key,
            tail_len=total_tail,
            total_len=total_len,
            node_name=self.node_name,
        )

        total_req = record_causal_memory_history(state.meta, self.rir_len)
        if self.mic_fir_len > 0:
            total_req = record_causal_memory_history(state.meta, self.mic_fir_len)
        utils_invalidate_oracle_meta(state.meta, reason=self.node_name)

        payload: dict[str, Any] = {
            "rir_len": self.rir_len,
            "mic_fir_len": self.mic_fir_len,
            "decay_rate": decay.to(dtype=torch.float32),
            "direct_to_reverb_db": reported_drr_db.to(dtype=torch.float32),
            "use_fft_conv": self.use_fft_conv,
            "required_history_len": total_req,
        }
        if mic_low is not None and mic_high is not None:
            payload["mic_low_freq"] = mic_low.to(dtype=torch.float32)
            payload["mic_high_freq"] = mic_high.to(dtype=torch.float32)
        record_tier1_meta(state, node_key=self.node_name, payload=payload)
        return state


def _worst_case_rf_half_edge(
    modulations: tuple[str, ...],
    *,
    carrier_freq_range: tuple[float, float],
    cfo_range: tuple[float, float],
    samples_per_symbol_range: tuple[int, int],
    rrc_beta_range: tuple[float, float],
    ofdm_n_fft: int,
    ofdm_guard_subcarriers: int,
) -> float:
    """Conservative worst-case baseband occupied frequency edge (cycles/sample)."""
    fc_max = max(abs(carrier_freq_range[0]), abs(carrier_freq_range[1]))
    cfo_max = max(abs(cfo_range[0]), abs(cfo_range[1]))
    sps_min = float(samples_per_symbol_range[0])
    if sps_min <= 0.0:
        raise ValueError(
            f"samples_per_symbol_range low must be > 0, got {samples_per_symbol_range!r}."
        )
    beta_max = float(rrc_beta_range[1])
    worst = 0.0
    for mod in modulations:
        if mod in ("ook", "ask4", "bpsk", "qpsk", "qam16"):
            edge = fc_max + 0.5 * (1.0 + beta_max) / sps_min
        elif mod == "msk":
            edge = fc_max + 0.5 * 1.5 / sps_min
        elif mod == "gfsk":
            edge = fc_max + 0.5 * 1.2 / sps_min
        elif mod == "fhss":
            edge = 0.5 * fc_max + 0.2
        elif mod == "lora_css":
            edge = 0.4 * fc_max + 0.5 * _LORA_BW
        else:
            if (
                isinstance(ofdm_n_fft, bool)
                or not isinstance(ofdm_n_fft, int)
                or ofdm_n_fft < 2
            ):
                raise ValueError(f"ofdm_n_fft must be an int >= 2, got {ofdm_n_fft!r}.")
            if (
                isinstance(ofdm_guard_subcarriers, bool)
                or not isinstance(ofdm_guard_subcarriers, int)
                or ofdm_guard_subcarriers < 0
                or (ofdm_n_fft - 2 * ofdm_guard_subcarriers) < 1
            ):
                raise ValueError(
                    f"Invalid ofdm_guard_subcarriers={ofdm_guard_subcarriers!r} for "
                    f"ofdm_n_fft={ofdm_n_fft}."
                )
            max_ofdm_fc = max(0.0, float(ofdm_guard_subcarriers) / float(ofdm_n_fft) * 0.5)
            fc_scale = (max_ofdm_fc / 0.25) if max_ofdm_fc > 0.0 else 0.0
            eff_fc = fc_max * fc_scale
            edge = eff_fc + 0.5 * float(ofdm_n_fft - 2 * ofdm_guard_subcarriers) / float(ofdm_n_fft)
        worst = max(worst, edge)
    return worst + cfo_max + 1e-6


def build_eval_rf_protocols_pipeline(
    *,
    seq_len: int = 1024,
    history_len: int = 64,
    num_emitters_range: tuple[int, int] = (1, 3),
    modulations: tuple[str, ...] = SUPPORTED_RF_MODULATIONS,
    samples_per_symbol_range: tuple[int, int] = (4, 8),
    snr_db_range: tuple[float, float] = (0.0, 20.0),
    noise_floor_std_range: tuple[float, float] = (0.05, 0.25),
    carrier_freq_range: tuple[float, float] = (-0.2, 0.2),
    burst_prob: float = 0.5,
    rrc_beta_range: tuple[float, float] = (0.2, 0.5),
    rrc_span_symbols: int = 6,
    ofdm_n_fft: int = 64,
    ofdm_guard_subcarriers: int = 8,
    with_multipath: bool = True,
    multipath_taps: int = 9,
    k_factor_db_range: tuple[float, float] | None = (0.0, 6.0),
    cfo_range: tuple[float, float] = (-0.03, 0.03),
    phase_noise_std_range: tuple[float, float] = (0.0, 0.01),
    iq_gain_imbalance_db_range: tuple[float, float] = (-0.5, 0.5),
    iq_phase_imbalance_rad_range: tuple[float, float] = (-0.05, 0.05),
    rapp_smoothness: float | None = 2.0,
    jammer_prob: float = 0.2,
    jammer_jsr_db_range: tuple[float, float] = (-10.0, 10.0),
    normalize: bool = False,
    permute_pairs: bool = False,
    with_passband_view: bool = False,
    passband_carrier_freq: float = 0.25,
    passband_bandwidth: float = 0.2,
    emit_labels: bool = True,
) -> SynthPipeline:
    """Build focused ``eval_rf_protocols`` pipeline (homogeneous I/Q, zero ``EventStreamView``).

    Defaults to ``normalize=False`` so counterfactual ``do(emitter)`` prefix parity
    holds bit-identically out of the box (``ComplexPowerNormalizeView`` fits over
    the full window when ``origin == seq_len``). When ``with_passband_view=True``,
    worst-case baseband occupied frequency (incl. CFO) is validated upfront
    against ``min(passband_carrier_freq, 0.5 - passband_carrier_freq)`` and any
    CW jammer is applied *after* upconversion in ``representation="passband"``.
    """
    from ..core.pipeline import SynthPipeline
    from ..views.artifacts import VariatePermutationView
    from ..views.base import ViewChain
    from ..views.channel import ComplexPowerNormalizeView, IQToPassbandView, RFChannelView
    from ..views.dense import DenseLatentView
    from .coupling import HistoryCropNode

    if with_passband_view:
        worst_edge = _worst_case_rf_half_edge(
            tuple(modulations),
            carrier_freq_range=carrier_freq_range,
            cfo_range=cfo_range,
            samples_per_symbol_range=samples_per_symbol_range,
            rrc_beta_range=rrc_beta_range,
            ofdm_n_fft=ofdm_n_fft,
            ofdm_guard_subcarriers=ofdm_guard_subcarriers,
        )
        max_allow = min(float(passband_carrier_freq), 0.5 - float(passband_carrier_freq))
        if worst_edge >= max_allow:
            raise ValueError(
                f"build_eval_rf_protocols_pipeline(with_passband_view=True) worst-case baseband "
                f"occupied frequency {worst_edge:.4f} >= min(f_c, 0.5 - f_c)={max_allow:.4f}. "
                "Narrow modulations/carrier_freq_range/cfo_range or increase samples_per_symbol_range."
            )

    uses_fir = any(m in ("ook", "ask4", "bpsk", "qpsk", "qam16", "gfsk") for m in modulations)
    min_rf_h = (
        (rrc_span_symbols * samples_per_symbol_range[1] if uses_fir else 0)
        + ((multipath_taps - 1) if with_multipath else 0)
    )
    if history_len < min_rf_h:
        raise ValueError(
            f"build_eval_rf_protocols_pipeline history_len={history_len} is insufficient for "
            f"summed pulse-shape/multipath causal FIR requirement {min_rf_h}."
        )

    ops: list[ProcessNode] = [
        RFModulationNode(
            seq_len=seq_len,
            history_len=history_len,
            num_emitters_range=num_emitters_range,
            modulations=modulations,
            samples_per_symbol_range=samples_per_symbol_range,
            snr_db_range=snr_db_range,
            noise_floor_std_range=noise_floor_std_range,
            carrier_freq_range=carrier_freq_range,
            burst_prob=burst_prob,
            rrc_beta_range=rrc_beta_range,
            rrc_span_symbols=rrc_span_symbols,
            ofdm_n_fft=ofdm_n_fft,
            ofdm_guard_subcarriers=ofdm_guard_subcarriers,
            emit_labels=emit_labels,
        )
    ]
    if with_multipath:
        ops.append(
            RFMultipathNode(
                history_len=history_len,
                num_taps=multipath_taps,
                k_factor_db_range=k_factor_db_range,
            )
        )
    ops.append(HistoryCropNode(history_len=history_len, events_key="events"))
    process = ProcessGraph(
        name="eval_rf_protocols",
        graph=ops,
        outputs={"latent", "channel_contract", "events"},
        base_meta={"domain": "eval_rf_protocols", "category": "eval", "saw_text": False},
    )
    rf_channel = RFChannelView(
        representation="iq",
        cfo_range=cfo_range,
        phase_noise_std_range=phase_noise_std_range,
        iq_gain_imbalance_db_range=iq_gain_imbalance_db_range,
        iq_phase_imbalance_rad_range=iq_phase_imbalance_rad_range,
        rapp_smoothness=rapp_smoothness,
        jammer_prob=jammer_prob,
        jammer_jsr_db_range=jammer_jsr_db_range,
    )
    iq_steps: list[nn.Module] = [DenseLatentView(), rf_channel]
    if normalize:
        iq_steps.append(ComplexPowerNormalizeView())
    if permute_pairs:
        iq_steps.append(VariatePermutationView(block_size=2))
    views: dict[str, nn.Module] = {
        "clean": ViewChain(DenseLatentView()),
        "iq": ViewChain(*iq_steps),
    }
    if with_passband_view:
        # Apply wideband jammer post-upconversion so baseband anti-aliasing remains deterministic.
        pb_steps: list[nn.Module] = [
            DenseLatentView(),
            RFChannelView(
                representation="iq",
                cfo_range=cfo_range,
                phase_noise_std_range=phase_noise_std_range,
                iq_gain_imbalance_db_range=iq_gain_imbalance_db_range,
                iq_phase_imbalance_rad_range=iq_phase_imbalance_rad_range,
                rapp_smoothness=rapp_smoothness,
                jammer_prob=0.0,
            ),
            IQToPassbandView(
                carrier_freq=passband_carrier_freq,
                bandwidth=passband_bandwidth,
            ),
        ]
        if jammer_prob > 0.0:
            pb_steps.append(
                RFChannelView(
                    representation="passband",
                    jammer_prob=jammer_prob,
                    jammer_jsr_db_range=jammer_jsr_db_range,
                    noise_floor_std_range=None,
                    add_awgn=False,
                )
            )
        views["passband"] = ViewChain(*pb_steps)
    return SynthPipeline(process=process, views=views)


def build_eval_acoustic_formants_pipeline(
    *,
    seq_len: int = 1024,
    history_len: int | None = None,
    modes: tuple[str, ...] = SUPPORTED_ACOUSTIC_MODES,
    num_harmonics_range: tuple[int, int] = (5, 16),
    num_formants_range: tuple[int, int] = (2, 3),
    formant_freq_range: tuple[float, float] = (0.03, 0.42),
    formant_radius_range: tuple[float, float] = (0.80, 0.92),
    formant_topology: Literal["parallel", "cascade"] = "parallel",
    resonator_output_mode: Literal["imag_allpole", "real"] = "imag_allpole",
    decay_tol: float = 1e-3,
    snr_db_range: tuple[float, float] = (0.0, 20.0),
    noise_floor_std_range: tuple[float, float] = (0.05, 0.25),
    with_reverb: bool = True,
    rir_len: int = 33,
    mic_fir_len: int = 15,
    use_fft_conv: bool = False,
    colored_noise_prob: float = 0.5,
    colored_noise_alpha_range: tuple[float, float] = (0.5, 2.0),
    colored_noise_ratio_range: tuple[float, float] = (0.25, 1.0),
    emit_labels: bool = True,
) -> SynthPipeline:
    """Build focused ``eval_acoustic_formants`` pipeline (zero ``EventStreamView``)."""
    from ..core.pipeline import SynthPipeline
    from ..views.base import ViewChain
    from ..views.channel import AcousticChannelView
    from ..views.dense import DenseLatentView
    from .coupling import HistoryCropNode

    nf_lo, nf_hi = num_formants_range
    if (
        isinstance(nf_lo, bool)
        or isinstance(nf_hi, bool)
        or not isinstance(nf_lo, int)
        or not isinstance(nf_hi, int)
        or nf_lo < 1
        or nf_hi < nf_lo
        or nf_hi > 3
    ):
        raise ValueError(
            f"num_formants_range must be ints with 1 <= lo <= hi <= 3, got {num_formants_range!r}."
        )
    if formant_topology not in ("parallel", "cascade"):
        raise ValueError(
            f"formant_topology must be 'parallel' or 'cascade', got {formant_topology!r}."
        )
    if resonator_output_mode not in ("imag_allpole", "real"):
        raise ValueError(
            f"resonator_output_mode must be 'imag_allpole' or 'real', got {resonator_output_mode!r}."
        )
    ff_lo, ff_hi = validate_range(formant_freq_range, name="formant_freq_range", positive=True)
    if ff_lo < 0.03 or ff_hi > 0.45:
        raise ValueError(
            f"formant_freq_range must lie in [0.03, 0.45] for stable pole conditioning, "
            f"got {formant_freq_range}."
        )
    fr_lo, fr_hi = validate_range(formant_radius_range, name="formant_radius_range", positive=True)
    max_allowed_r = 0.95 if formant_topology == "cascade" else 0.98
    if fr_hi > max_allowed_r:
        raise ValueError(
            f"formant_radius_range high must be <= {max_allowed_r} for "
            f"topology={formant_topology!r} (conditioning and quadrature accuracy), "
            f"got {formant_radius_range}."
        )
    if resonator_output_mode == "imag_allpole":
        sin_min = min(math.sin(_TWO_PI * ff_lo), math.sin(_TWO_PI * ff_hi))
        if fr_lo * sin_min <= 1e-12:
            raise ValueError(
                f"imag_allpole requires r_min * sin_min > 1e-12, got {fr_lo * sin_min:.3e} "
                f"for radius={formant_radius_range}, freq={formant_freq_range}."
            )
    burnin = resonator_burnin_history(
        fr_hi,
        decay_tol,
        num_stages=nf_hi,
        topology=formant_topology,
        output_mode=resonator_output_mode,
        freq_range=(ff_lo, ff_hi),
    )
    reverb_tail = ((rir_len - 1) + ((mic_fir_len - 1) if mic_fir_len > 0 else 0)) if with_reverb else 0
    mic_delay = 1 if (with_reverb and mic_fir_len > 0) else 0
    eff_history_len = (burnin + reverb_tail) if history_len is None else history_len
    if eff_history_len < burnin + reverb_tail:
        raise ValueError(
            f"build_eval_acoustic_formants_pipeline history_len={eff_history_len} is insufficient "
            f"for burn-in + reverb requirement {burnin + reverb_tail}."
        )

    ops: list[ProcessNode] = [
        HarmonicAcousticNode(
            seq_len=seq_len,
            history_len=eff_history_len,
            modes=modes,
            num_harmonics_range=num_harmonics_range,
            num_formants_range=(nf_lo, nf_hi),
            formant_freq_range=(ff_lo, ff_hi),
            formant_radius_range=(fr_lo, fr_hi),
            formant_topology=formant_topology,
            resonator_output_mode=resonator_output_mode,
            decay_tol=decay_tol,
            downstream_delay=mic_delay,
            snr_db_range=snr_db_range,
            noise_floor_std_range=noise_floor_std_range,
            emit_labels=emit_labels,
        )
    ]
    if with_reverb:
        ops.append(
            AcousticReverbNode(
                history_len=eff_history_len,
                rir_len=rir_len,
                mic_fir_len=mic_fir_len,
                use_fft_conv=use_fft_conv,
            )
        )
    ops.append(HistoryCropNode(history_len=eff_history_len, events_key="events"))
    process = ProcessGraph(
        name="eval_acoustic_formants",
        graph=ops,
        outputs={"latent", "channel_contract", "events"},
        base_meta={"domain": "eval_acoustic_formants", "category": "eval", "saw_text": False},
    )
    views: dict[str, nn.Module] = {
        "clean": ViewChain(DenseLatentView()),
        "noisy": ViewChain(
            DenseLatentView(),
            AcousticChannelView(
                add_awgn=True,
                colored_noise_prob=colored_noise_prob,
                colored_noise_alpha_range=colored_noise_alpha_range,
                colored_noise_ratio_range=colored_noise_ratio_range,
            ),
        ),
    }
    return SynthPipeline(process=process, views=views)


def build_eval_spectrogram_patterns_pipeline(
    *,
    seq_len: int = 1024,
    history_len: int = 112,
    n_fft: int = 64,
    hop_length: int = 16,
    patterns: tuple[str, ...] = SUPPORTED_SPECTROGRAM_PATTERNS,
    snr_db_range: tuple[float, float] = (0.0, 20.0),
    noise_floor_std_range: tuple[float, float] = (0.05, 0.25),
    with_reverb: bool = False,
    rir_len: int = 33,
    mic_fir_len: int = 0,
    use_fft_conv: bool = False,
    colored_noise_prob: float = 0.5,
    colored_noise_alpha_range: tuple[float, float] = (0.5, 2.0),
    colored_noise_ratio_range: tuple[float, float] = (0.25, 1.0),
    emit_labels: bool = True,
) -> SynthPipeline:
    """Build focused ``eval_spectrogram_patterns`` pipeline (causal OLA, zero ``EventStreamView``)."""
    from ..core.pipeline import SynthPipeline
    from ..views.base import ViewChain
    from ..views.channel import AcousticChannelView
    from ..views.dense import DenseLatentView
    from .coupling import HistoryCropNode

    mic_delay = 1 if (with_reverb and mic_fir_len > 0) else 0
    reverb_tail = ((rir_len - 1) + ((mic_fir_len - 1) if mic_fir_len > 0 else 0)) if with_reverb else 0
    if history_len < n_fft + reverb_tail:
        raise ValueError(
            f"build_eval_spectrogram_patterns_pipeline history_len={history_len} is insufficient "
            f"for n_fft + reverb requirement {n_fft + reverb_tail}."
        )
    ops: list[ProcessNode] = [
        SpectrogramPatchNode(
            seq_len=seq_len,
            history_len=history_len,
            n_fft=n_fft,
            hop_length=hop_length,
            patterns=patterns,
            snr_db_range=snr_db_range,
            noise_floor_std_range=noise_floor_std_range,
            downstream_delay=mic_delay,
            emit_labels=emit_labels,
        )
    ]
    if with_reverb:
        ops.append(
            AcousticReverbNode(
                history_len=history_len,
                rir_len=rir_len,
                mic_fir_len=mic_fir_len,
                use_fft_conv=use_fft_conv,
            )
        )
    ops.append(HistoryCropNode(history_len=history_len, events_key="events"))
    process = ProcessGraph(
        name="eval_spectrogram_patterns",
        graph=ops,
        outputs={"latent", "channel_contract", "events"},
        base_meta={"domain": "eval_spectrogram_patterns", "category": "eval", "saw_text": False},
    )
    views: dict[str, nn.Module] = {
        "clean": ViewChain(DenseLatentView()),
        "noisy": ViewChain(
            DenseLatentView(),
            AcousticChannelView(
                add_awgn=True,
                colored_noise_prob=colored_noise_prob,
                colored_noise_alpha_range=colored_noise_alpha_range,
                colored_noise_ratio_range=colored_noise_ratio_range,
            ),
        ),
    }
    return SynthPipeline(process=process, views=views)


def build_v2_spectrum_pipeline(
    *,
    domain: Literal["rf_protocols", "acoustic_formants", "spectrogram_patterns"] = "rf_protocols",
    seq_len: int = 1024,
    history_len: int | None = None,
    emit_labels: bool = False,
    **kwargs: Any,
) -> SynthPipeline:
    """Unified v2 spectrum evaluation builder keeping I/Q and real acoustic domains separated.

    Dispatches cleanly to ``build_eval_rf_protocols_pipeline``,
    ``build_eval_acoustic_formants_pipeline``, or
    ``build_eval_spectrogram_patterns_pipeline`` with strictly ``saw_text=False``
    and zero ``EventStreamView`` leakage.
    """
    if domain == "rf_protocols":
        eff_h = 64 if history_len is None else history_len
        return build_eval_rf_protocols_pipeline(
            seq_len=seq_len, history_len=eff_h, emit_labels=emit_labels, **kwargs
        )
    if domain == "acoustic_formants":
        return build_eval_acoustic_formants_pipeline(
            seq_len=seq_len, history_len=history_len, emit_labels=emit_labels, **kwargs
        )
    if domain == "spectrogram_patterns":
        eff_h = 112 if history_len is None else history_len
        return build_eval_spectrogram_patterns_pipeline(
            seq_len=seq_len, history_len=eff_h, emit_labels=emit_labels, **kwargs
        )
    raise ValueError(
        "build_v2_spectrum_pipeline domain must be 'rf_protocols', 'acoustic_formants', "
        f"or 'spectrogram_patterns', got {domain!r}."
    )
