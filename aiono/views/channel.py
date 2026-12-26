"""Post-crop RF and acoustic observation channel views preserving causality invariants.

Provides:
    - ``RFChannelView``: strictly memoryless post-crop RF impairments (CFO in
      ``float64``, Wiener phase noise, receiver I/Q gain/phase imbalance,
      overflow-safe memoryless Rapp envelope PA, noise-floor-calibrated CW jammer,
      noise-floor-first AWGN with separate retrospective ``realized_snr_db`` and
      ``realized_sinr_db`` logging).
    - ``AcousticChannelView``: strictly memoryless/streaming post-crop acoustic
      impairments (noise-floor-first AWGN plus oversampled 7-smooth Parseval
      colored background noise with zero whole-window empirical ``std()`` and
      retrospective ``realized_snr_db`` logging).
    - ``IQToPassbandView``: causal ``[B, 2M, L] -> [B, M, L]`` upconversion
      ``sqrt(2) * Re(z * exp(j 2π f_c t))`` enforcing anti-aliasing against BOTH
      declared ``bandwidth`` and upstream occupied spectrum (incl. CFO), collapsing
      ``ChannelContract`` ``2M -> M``, and minting a fresh ``alignment_token``.
    - ``ComplexPowerNormalizeView``: joint per-pair RMS normalization over
      ``t < min(origin, future_cutoff)`` (rotation-invariant validity criterion,
      no per-channel centering, equal I/Q gain commuting with CFO when
      ``sin(theta) != 0``, ``firewall_has_origin_fitted_transform = True``,
      rejects upstream ``VariatePermutationView`` and ``passband`` inputs).

Lean: ``lean/Aiono/Spectral/RF.lean`` and ``lean/Aiono/GP/Sampling.lean``.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch

from ..core.rng import rng_make_generator
from ..core.types import ChannelContract, LatentState, Observation
from ..core.utils import utils_extract_process_meta
from ..processes._scan import _autocast_device_type
from ..processes._tier1_common import (
    next_7_smooth,
    parseval_unit_variance_irfft,
    sample_uniform_range,
    validate_range,
)
from ..processes.spectral import validate_iq_pair_contract
from ._signal import (
    _iter_view_entries,
    views_has_event_stream,
    views_invalidate_binary,
    views_propagate_firewall_meta,
)
from .artifacts import _check_input_firewall
from .base import View

_TWO_PI: float = 2.0 * math.pi


def _gather_tier1_field(
    process_meta: dict[str, Any],
    field_name: str,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, bool]:
    """Recursively assemble a per-row 1-D field from ``tier1_params`` / ``packed_mixtures``.

    Returns ``(tensor_or_none, complete)``. Fails fast if a single row maps to
    conflicting entries from multiple distinct nodes.
    """
    top_hits: list[torch.Tensor] = []
    t1 = process_meta.get("tier1_params")
    if isinstance(t1, dict):
        for payload in t1.values():
            if isinstance(payload, dict) and isinstance(payload.get(field_name), torch.Tensor):
                val = payload[field_name].to(device=device, dtype=torch.float32)
                if val.shape == (batch_size,):
                    top_hits.append(val)
    if len(top_hits) > 1:
        raise ValueError(
            f"Multiple conflicting top-level tier1_params entries provide '{field_name}'."
        )
    if len(top_hits) == 1:
        return top_hits[0], True

    packed = process_meta.get("packed_mixtures")
    if not isinstance(packed, dict):
        return None, False

    out: torch.Tensor | None = None
    covered = torch.zeros((batch_size,), dtype=torch.bool, device=device)
    for mix_entry in packed.values():
        if not isinstance(mix_entry, dict):
            continue
        fm = mix_entry.get("family_meta")
        if not isinstance(fm, dict):
            continue
        for fam_payload in fm.values():
            if not isinstance(fam_payload, dict):
                continue
            raw_rows = fam_payload.get("row_indices")
            if not isinstance(raw_rows, torch.Tensor) or raw_rows.ndim != 1:
                continue
            rows = raw_rows.to(device=device, dtype=torch.int64)
            sub_b = int(rows.shape[0])
            if sub_b == 0:
                continue
            sub_val, sub_complete = _gather_tier1_field(
                fam_payload, field_name, batch_size=sub_b, device=device
            )
            if sub_val is None or not sub_complete:
                continue
            if bool(torch.any(covered.index_select(0, rows)).item()):
                raise ValueError(
                    f"Overlapping packed_mixtures row coverage for field '{field_name}'."
                )
            if out is None:
                out = torch.zeros((batch_size,), dtype=torch.float32, device=device)
            out.index_copy_(0, rows, sub_val)
            covered.index_fill_(0, rows, True)
    if out is None:
        return None, False
    return out, bool(covered.all().item())


def _collect_meta_representations(meta: dict[str, Any]) -> set[str]:
    """Recursively collect representation tags declared inside process metadata."""
    reps: set[str] = set()
    rf_rep = meta.get("_rf_representation")
    if rf_rep in ("iq", "passband"):
        reps.add(str(rf_rep))
    if meta.get("_acoustic_representation") == "acoustic":
        reps.add("acoustic")
    if meta.get("representation") == "signal":
        reps.add("signal")
    t1 = meta.get("tier1_params")
    if isinstance(t1, dict):
        for payload in t1.values():
            if isinstance(payload, dict) and payload.get("representation") in ("iq", "passband", "acoustic", "signal"):
                reps.add(str(payload["representation"]))
    packed = meta.get("packed_mixtures")
    if isinstance(packed, dict):
        for mix_entry in packed.values():
            if not isinstance(mix_entry, dict) or not isinstance(mix_entry.get("family_meta"), dict):
                continue
            for fam_payload in mix_entry["family_meta"].values():
                if isinstance(fam_payload, dict):
                    reps.update(_collect_meta_representations(fam_payload))
    return reps


def _resolve_upstream_representation(input_state: Observation) -> str | None:
    """Resolve the most recent explicit signal representation (``'iq'``, ``'passband'``, ``'acoustic'``, or ``'signal'``)."""
    # Check top-level representation on the immediate input first so prepended
    # VariatePermutationView entries never mask a later passband conversion (H8).
    direct_rep = input_state.meta.get("representation")
    if direct_rep in ("iq", "passband", "acoustic", "signal"):
        return str(direct_rep)
    entries = _iter_view_entries(input_state.meta)
    for entry in reversed(entries):
        rep = entry.get("representation")
        if rep in ("iq", "passband", "acoustic", "signal"):
            return str(rep)
    process_meta = utils_extract_process_meta(input_state.meta)
    reps = _collect_meta_representations(process_meta)
    if "iq" in reps and ("acoustic" in reps or "passband" in reps or "signal" in reps):
        raise ValueError(
            f"Mixed incompatible upstream representations {sorted(reps)} in process metadata."
        )
    if "iq" in reps:
        return "iq"
    if "passband" in reps:
        return "passband"
    if "acoustic" in reps:
        return "acoustic"
    if "signal" in reps:
        return "signal"
    return None


def _check_upstream_iq_permutation(input_state: Observation, *, name: str, reject_all: bool) -> None:
    """Reject upstream ``VariatePermutationView`` that breaks (or precedes) I/Q pairs."""
    for entry in _iter_view_entries(input_state.meta):
        if entry.get("view") != "VariatePermutationView":
            continue
        if reject_all:
            raise ValueError(
                f"{name} cannot follow VariatePermutationView "
                f"(apply {name} before channel permutation)."
            )
        bs = entry.get("block_size", 1)
        if isinstance(bs, bool) or not isinstance(bs, int) or bs % 2 != 0:
            raise ValueError(
                f"{name} cannot follow VariatePermutationView(block_size={bs!r}), "
                "which breaks I/Q pairs (2m, 2m+1)."
            )


def _extract_upstream_max_freq(
    input_state: Observation,
    process_meta: dict[str, Any],
    *,
    batch_size: int,
    device: torch.device,
) -> float | None:
    """Compute conservative upper bound on baseband occupied frequency incl. upstream CFO/jammer."""
    base_freq, _ = _gather_tier1_field(
        process_meta, "rf_max_occupied_freq", batch_size=batch_size, device=device
    )
    max_edge: float | None = float(base_freq.max().item()) if base_freq is not None else None
    meta_scalar = process_meta.get("_rf_max_occupied_freq")
    if isinstance(meta_scalar, (int, float)) and not isinstance(meta_scalar, bool):
        max_edge = max(max_edge or 0.0, float(meta_scalar))
    direct_edge = input_state.meta.get("rf_max_occupied_freq")
    if isinstance(direct_edge, (int, float)) and not isinstance(direct_edge, bool):
        max_edge = max(max_edge or 0.0, float(direct_edge))
    for entry in _iter_view_entries(input_state.meta):
        entry_edge = entry.get("rf_max_occupied_freq")
        if isinstance(entry_edge, (int, float)) and not isinstance(entry_edge, bool):
            max_edge = max(max_edge or 0.0, float(entry_edge))
        if entry.get("view") != "RFChannelView":
            continue
        if isinstance(entry.get("rf_max_occupied_freq"), (int, float)) and not isinstance(
            entry.get("rf_max_occupied_freq"), bool
        ):
            # Already includes this RFChannelView's CFO and jammer frequencies.
            continue
        samples = entry.get("samples")
        if isinstance(samples, dict) and isinstance(samples.get("cfo_cycles_per_sample"), torch.Tensor):
            cfo_max = float(samples["cfo_cycles_per_sample"].abs().max().item())
            max_edge = (max_edge or 0.0) + cfo_max if max_edge is not None or cfo_max > 0.0 else max_edge
        if (
            isinstance(samples, dict)
            and isinstance(samples.get("jammer_active"), torch.Tensor)
            and bool(samples["jammer_active"].any().item())
            and isinstance(samples.get("jammer_freq"), torch.Tensor)
        ):
            j_freqs = samples["jammer_freq"].abs()[samples["jammer_active"]]
            max_edge = max(max_edge or 0.0, float(j_freqs.max().item()))
    return max_edge


class RFChannelView(View):
    """Apply memoryless post-crop RF impairments with noise-floor-first AWGN.

    Memoryful effects (multipath FIR, RIR, bandpass filters) MUST execute as
    pre-crop ``ProcessOp`` nodes before ``HistoryCropNode(H)`` (R2). Complex
    impairments (CFO, Wiener phase noise, I/Q gain/phase imbalance, Rapp
    envelope PA) require ``representation="iq"`` and fail fast on
    ``representation="passband"`` (R6).

    The optional CW jammer is calibrated strictly to the independent noise floor
    ``sigma`` (JNR; parameter named ``jammer_jsr_db_range`` for API stability).
    Desired-signal ``realized_snr_db`` is measured strictly *before* adding the
    jammer and AWGN; ``realized_sinr_db`` is logged separately. Neither feeds
    back into noise variance.

    Lean: ``lean/Aiono/Spectral/RF.lean``.
    """

    def __init__(
        self,
        *,
        representation: Literal["iq", "passband"] = "iq",
        cfo_range: tuple[float, float] = (0.0, 0.0),
        phase_noise_std_range: tuple[float, float] = (0.0, 0.0),
        iq_gain_imbalance_db_range: tuple[float, float] = (0.0, 0.0),
        iq_phase_imbalance_rad_range: tuple[float, float] = (0.0, 0.0),
        rapp_smoothness: float | None = None,
        rapp_saturation_amp_range: tuple[float, float] = (1.0, 2.0),
        jammer_prob: float = 0.0,
        jammer_jsr_db_range: tuple[float, float] = (-10.0, 10.0),
        noise_floor_std_range: tuple[float, float] | None = None,
        add_awgn: bool = True,
        initial_phase_random: bool = True,
    ) -> None:
        super().__init__()
        if representation not in ("iq", "passband"):
            raise ValueError(
                f"RFChannelView representation must be 'iq' or 'passband', got {representation!r}."
            )
        self.representation = representation
        self.cfo_range = validate_range(cfo_range, name="cfo_range")
        self.phase_noise_std_range = validate_range(
            phase_noise_std_range, name="phase_noise_std_range"
        )
        if self.phase_noise_std_range[0] < 0.0:
            raise ValueError(
                f"phase_noise_std_range low must be >= 0, got {self.phase_noise_std_range}."
            )
        self.iq_gain_imbalance_db_range = validate_range(
            iq_gain_imbalance_db_range, name="iq_gain_imbalance_db_range"
        )
        self.iq_phase_imbalance_rad_range = validate_range(
            iq_phase_imbalance_rad_range, name="iq_phase_imbalance_rad_range"
        )
        if rapp_smoothness is not None:
            if (
                isinstance(rapp_smoothness, bool)
                or not math.isfinite(float(rapp_smoothness))
                or float(rapp_smoothness) <= 0.0
            ):
                raise ValueError(
                    f"rapp_smoothness must be finite and > 0 (or None), got {rapp_smoothness!r}."
                )
            self.rapp_smoothness: float | None = float(rapp_smoothness)
        else:
            self.rapp_smoothness = None
        self.rapp_saturation_amp_range = validate_range(
            rapp_saturation_amp_range, name="rapp_saturation_amp_range", positive=True
        )
        if not (0.0 <= float(jammer_prob) <= 1.0):
            raise ValueError(f"jammer_prob must lie in [0, 1], got {jammer_prob!r}.")
        self.jammer_prob = float(jammer_prob)
        self.jammer_jsr_db_range = validate_range(jammer_jsr_db_range, name="jammer_jsr_db_range")
        self.noise_floor_std_range = (
            None
            if noise_floor_std_range is None
            else validate_range(noise_floor_std_range, name="noise_floor_std_range", positive=True)
        )
        if self.noise_floor_std_range is not None:
            f32_tiny = float(torch.finfo(torch.float32).tiny)
            f32_max = float(torch.finfo(torch.float32).max)
            if self.noise_floor_std_range[0] < f32_tiny or self.noise_floor_std_range[1] > f32_max * 1e-3:
                raise ValueError(
                    f"RFChannelView noise_floor_std_range={self.noise_floor_std_range} "
                    "is unrepresentable or risks overflow/underflow in normal float32."
                )
        if not isinstance(add_awgn, bool):
            raise TypeError(f"add_awgn must be a bool, got {type(add_awgn).__name__}.")
        if not isinstance(initial_phase_random, bool):
            raise TypeError(
                f"initial_phase_random must be a bool, got {type(initial_phase_random).__name__}."
            )
        self.add_awgn = add_awgn
        self.initial_phase_random = initial_phase_random

        has_complex_impairment = (
            self.cfo_range != (0.0, 0.0)
            or self.phase_noise_std_range != (0.0, 0.0)
            or self.iq_gain_imbalance_db_range != (0.0, 0.0)
            or self.iq_phase_imbalance_rad_range != (0.0, 0.0)
            or self.rapp_smoothness is not None
        )
        if self.representation == "passband" and has_complex_impairment:
            raise ValueError(
                "RFChannelView(representation='passband') does not support complex impairments "
                "(cfo_range, phase_noise_std_range, iq_gain_imbalance_db_range, "
                "iq_phase_imbalance_rad_range, rapp_smoothness). Use representation='iq' "
                "before IQToPassbandView."
            )

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Apply memoryless RF impairments and noise-floor-first AWGN to an Observation."""
        if isinstance(input_state, LatentState):
            raise TypeError("RFChannelView expects an Observation, got LatentState.")
        process_meta = utils_extract_process_meta(input_state.meta)
        contract_dropped = _check_input_firewall(input_state.meta, name="RFChannelView")
        upstream_rep = _resolve_upstream_representation(input_state)
        if upstream_rep is not None and upstream_rep != self.representation:
            raise ValueError(
                f"RFChannelView(representation={self.representation!r}) received "
                f"upstream representation={upstream_rep!r}."
            )
        if self.representation == "iq":
            _check_upstream_iq_permutation(input_state, name="RFChannelView", reject_all=False)

        signal = input_state.x  # [B, C, L]
        if signal.ndim != 3:
            raise ValueError(
                f"RFChannelView expects x with shape [B, C, L], got {tuple(signal.shape)}."
            )
        if signal.is_complex() or not signal.is_floating_point():
            raise TypeError(
                f"RFChannelView expects real floating-point stacked tensor, got {signal.dtype}."
            )
        contract = input_state.contract
        if contract is not None:
            contract.validate_for_signal(signal, name="RFChannelView")

        batch_size, channels, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        if self.noise_floor_std_range is not None:
            noise_floor_std = sample_uniform_range(
                self.noise_floor_std_range,
                (batch_size,),
                rng=generator,
                device=device,
                dtype=torch.float32,
            )
        else:
            upstream_std, complete = _gather_tier1_field(
                process_meta, "rf_noise_floor_std", batch_size=batch_size, device=device
            )
            if upstream_std is None or not complete:
                raise ValueError(
                    "RFChannelView requires noise_floor_std_range when upstream "
                    "tier1_params (including packed_mixtures) does not provide complete "
                    "rf_noise_floor_std coverage."
                )
            noise_floor_std = upstream_std
        f32_tiny = float(torch.finfo(torch.float32).tiny)
        f32_max = float(torch.finfo(torch.float32).max)
        if not bool(
            (torch.isfinite(noise_floor_std) & (noise_floor_std >= f32_tiny) & (noise_floor_std <= f32_max * 1e-3))
            .all()
            .item()
        ):
            raise ValueError(
                "RFChannelView resolved noise_floor_std must be finite, normal positive, "
                "and overflow-safe in float32."
            )

        samples_meta: dict[str, Any] = {
            "noise_floor_std": noise_floor_std,
        }

        with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
            if self.representation == "iq":
                if channels % 2 != 0:
                    raise ValueError(
                        f"RFChannelView(representation='iq') requires even C=2M, got C={channels}."
                    )
                if contract is not None:
                    validate_iq_pair_contract(contract, name="RFChannelView")
                num_pairs = channels // 2
                sig_re = signal[:, 0::2, :].to(dtype=torch.float64)
                sig_im = signal[:, 1::2, :].to(dtype=torch.float64)

                # 1. Overflow-safe memoryless Rapp envelope SSPA.
                if self.rapp_smoothness is not None:
                    sat_amp = sample_uniform_range(
                        self.rapp_saturation_amp_range,
                        (batch_size, num_pairs),
                        rng=generator,
                        device=device,
                        dtype=torch.float64,
                    )
                    env_mag = torch.hypot(sig_re, sig_im)
                    ratio = env_mag / sat_amp[:, :, None]
                    p_exp = 2.0 * self.rapp_smoothness
                    inv_p_exp = 1.0 / p_exp
                    above = ratio > 1.0
                    safe_lo = torch.where(above, torch.zeros_like(ratio), ratio)
                    safe_hi = torch.where(above, 1.0 / ratio.clamp(min=1.0), torch.ones_like(ratio))
                    gain_lo = torch.pow(1.0 + torch.pow(safe_lo, p_exp), -inv_p_exp)
                    gain_hi = (1.0 / ratio.clamp(min=1.0)) * torch.pow(
                        1.0 + torch.pow(safe_hi, p_exp), -inv_p_exp
                    )
                    gain = torch.where(above, gain_hi, gain_lo)
                    sig_re = sig_re * gain
                    sig_im = sig_im * gain
                    samples_meta["rapp_saturation_amp"] = sat_amp.to(dtype=torch.float32)

                # 2. CFO + Wiener phase noise (float64 phase accumulator mod 2pi).
                cfo = sample_uniform_range(
                    self.cfo_range, (batch_size, num_pairs), rng=generator, device=device, dtype=torch.float64
                )
                pn_std = sample_uniform_range(
                    self.phase_noise_std_range,
                    (batch_size, num_pairs),
                    rng=generator,
                    device=device,
                    dtype=torch.float64,
                )
                if self.cfo_range != (0.0, 0.0) or self.phase_noise_std_range != (0.0, 0.0):
                    phi0 = (
                        sample_uniform_range(
                            (0.0, _TWO_PI),
                            (batch_size, num_pairs),
                            rng=generator,
                            device=device,
                            dtype=torch.float64,
                        )
                        if self.initial_phase_random
                        else torch.zeros((batch_size, num_pairs), dtype=torch.float64, device=device)
                    )
                    t_idx = torch.arange(seq_len, dtype=torch.float64, device=device)[None, None, :]
                    phase = phi0[:, :, None] + _TWO_PI * cfo[:, :, None] * t_idx
                    if self.phase_noise_std_range != (0.0, 0.0):
                        pn_steps = (
                            torch.randn(
                                (batch_size, num_pairs, seq_len),
                                generator=generator,
                                device=device,
                                dtype=torch.float64,
                            )
                            * pn_std[:, :, None]
                        )
                        phase = phase + torch.cumsum(pn_steps, dim=-1)
                    wrapped = torch.remainder(phase, _TWO_PI)
                    rot_cos = torch.cos(wrapped)
                    rot_sin = torch.sin(wrapped)
                    sig_re, sig_im = (
                        sig_re * rot_cos - sig_im * rot_sin,
                        sig_re * rot_sin + sig_im * rot_cos,
                    )
                samples_meta["cfo_cycles_per_sample"] = cfo.to(dtype=torch.float32)
                samples_meta["phase_noise_std"] = pn_std.to(dtype=torch.float32)

                # 3. Receiver I/Q gain and quadrature phase imbalance.
                gain_db = sample_uniform_range(
                    self.iq_gain_imbalance_db_range,
                    (batch_size, num_pairs),
                    rng=generator,
                    device=device,
                    dtype=torch.float64,
                )
                phase_imb = sample_uniform_range(
                    self.iq_phase_imbalance_rad_range,
                    (batch_size, num_pairs),
                    rng=generator,
                    device=device,
                    dtype=torch.float64,
                )
                if self.iq_gain_imbalance_db_range != (0.0, 0.0) or self.iq_phase_imbalance_rad_range != (0.0, 0.0):
                    g_i = torch.pow(10.0, gain_db / 40.0)[:, :, None]
                    g_q = torch.pow(10.0, -gain_db / 40.0)[:, :, None]
                    cos_p = torch.cos(phase_imb)[:, :, None]
                    sin_p = torch.sin(phase_imb)[:, :, None]
                    sig_re, sig_im = g_i * sig_re, g_q * (sig_im * cos_p + sig_re * sin_p)
                samples_meta["iq_gain_imbalance_db"] = gain_db.to(dtype=torch.float32)
                samples_meta["iq_phase_imbalance_rad"] = phase_imb.to(dtype=torch.float32)

                desired_re, desired_im = sig_re, sig_im
                jam_re = torch.zeros_like(sig_re)
                jam_im = torch.zeros_like(sig_im)

                # 4. Optional co-channel CW jammer calibrated to noise floor sigma^2 (JNR).
                if self.jammer_prob > 0.0:
                    has_jammer = (
                        torch.rand((batch_size, num_pairs), generator=generator, device=device)
                        < self.jammer_prob
                    )
                    jnr_db = sample_uniform_range(
                        self.jammer_jsr_db_range,
                        (batch_size, num_pairs),
                        rng=generator,
                        device=device,
                        dtype=torch.float64,
                    )
                    j_amp = noise_floor_std.to(dtype=torch.float64)[:, None] * torch.pow(
                        10.0, jnr_db / 20.0
                    )
                    j_amp = torch.where(has_jammer, j_amp, torch.zeros_like(j_amp))
                    j_freq = sample_uniform_range(
                        (-0.35, 0.35), (batch_size, num_pairs), rng=generator, device=device, dtype=torch.float64
                    )
                    j_phase0 = sample_uniform_range(
                        (0.0, _TWO_PI), (batch_size, num_pairs), rng=generator, device=device, dtype=torch.float64
                    )
                    t_idx = torch.arange(seq_len, dtype=torch.float64, device=device)[None, None, :]
                    j_phase = torch.remainder(j_phase0[:, :, None] + _TWO_PI * j_freq[:, :, None] * t_idx, _TWO_PI)
                    jam_re = j_amp[:, :, None] * torch.cos(j_phase)
                    jam_im = j_amp[:, :, None] * torch.sin(j_phase)
                    samples_meta["jammer_active"] = has_jammer
                    samples_meta["jammer_jnr_db"] = jnr_db.to(dtype=torch.float32)
                    samples_meta["jammer_freq"] = j_freq.to(dtype=torch.float32)

                # 5. Noise-floor-first complex AWGN: E[n_I^2] = E[n_Q^2] = sigma^2 / 2.
                if self.add_awgn:
                    per_comp_std = noise_floor_std.to(dtype=torch.float64)[:, None, None] / math.sqrt(2.0)
                    noise_re = (
                        torch.randn(
                            (batch_size, num_pairs, seq_len),
                            generator=generator,
                            device=device,
                            dtype=torch.float64,
                        )
                        * per_comp_std
                    )
                    noise_im = (
                        torch.randn(
                            (batch_size, num_pairs, seq_len),
                            generator=generator,
                            device=device,
                            dtype=torch.float64,
                        )
                        * per_comp_std
                    )
                    out_re = desired_re + jam_re + noise_re
                    out_im = desired_im + jam_im + noise_im
                    if seq_len > 0:
                        sig_pow = (desired_re.square() + desired_im.square()).mean(dim=-1)
                        noi_pow = (noise_re.square() + noise_im.square()).mean(dim=-1)
                        int_noi_pow = ((jam_re + noise_re).square() + (jam_im + noise_im).square()).mean(dim=-1)
                        samples_meta["realized_snr_db"] = (
                            10.0 * torch.log10(sig_pow.clamp(min=1e-24) / noi_pow.clamp(min=1e-24))
                        ).to(dtype=torch.float32)
                        samples_meta["realized_sinr_db"] = (
                            10.0 * torch.log10(sig_pow.clamp(min=1e-24) / int_noi_pow.clamp(min=1e-24))
                        ).to(dtype=torch.float32)
                else:
                    out_re = desired_re + jam_re
                    out_im = desired_im + jam_im

                out_x = torch.empty_like(signal)
                out_x[:, 0::2, :] = out_re.to(dtype=signal.dtype)
                out_x[:, 1::2, :] = out_im.to(dtype=signal.dtype)
            else:
                desired_r = signal.to(dtype=torch.float64)
                jam_r = torch.zeros_like(desired_r)
                if self.jammer_prob > 0.0:
                    has_jammer = (
                        torch.rand((batch_size, channels), generator=generator, device=device)
                        < self.jammer_prob
                    )
                    jnr_db = sample_uniform_range(
                        self.jammer_jsr_db_range,
                        (batch_size, channels),
                        rng=generator,
                        device=device,
                        dtype=torch.float64,
                    )
                    j_amp = (
                        noise_floor_std.to(dtype=torch.float64)[:, None]
                        * math.sqrt(2.0)
                        * torch.pow(10.0, jnr_db / 20.0)
                    )
                    j_amp = torch.where(has_jammer, j_amp, torch.zeros_like(j_amp))
                    j_freq = sample_uniform_range(
                        (0.05, 0.45), (batch_size, channels), rng=generator, device=device, dtype=torch.float64
                    )
                    j_phase0 = sample_uniform_range(
                        (0.0, _TWO_PI), (batch_size, channels), rng=generator, device=device, dtype=torch.float64
                    )
                    t_idx = torch.arange(seq_len, dtype=torch.float64, device=device)[None, None, :]
                    j_phase = torch.remainder(j_phase0[:, :, None] + _TWO_PI * j_freq[:, :, None] * t_idx, _TWO_PI)
                    jam_r = j_amp[:, :, None] * torch.cos(j_phase)
                    samples_meta["jammer_active"] = has_jammer
                    samples_meta["jammer_jnr_db"] = jnr_db.to(dtype=torch.float32)
                    samples_meta["jammer_freq"] = j_freq.to(dtype=torch.float32)

                if self.add_awgn:
                    noise_r = (
                        torch.randn(
                            (batch_size, channels, seq_len),
                            generator=generator,
                            device=device,
                            dtype=torch.float64,
                        )
                        * noise_floor_std.to(dtype=torch.float64)[:, None, None]
                    )
                    out_r = desired_r + jam_r + noise_r
                    if seq_len > 0:
                        sig_pow = desired_r.square().mean(dim=-1)
                        noi_pow = noise_r.square().mean(dim=-1)
                        int_noi_pow = (jam_r + noise_r).square().mean(dim=-1)
                        samples_meta["realized_snr_db"] = (
                            10.0 * torch.log10(sig_pow.clamp(min=1e-24) / noi_pow.clamp(min=1e-24))
                        ).to(dtype=torch.float32)
                        samples_meta["realized_sinr_db"] = (
                            10.0 * torch.log10(sig_pow.clamp(min=1e-24) / int_noi_pow.clamp(min=1e-24))
                        ).to(dtype=torch.float32)
                else:
                    out_r = desired_r + jam_r
                out_x = out_r.to(dtype=signal.dtype)

        if bool((torch.isfinite(signal) & ~torch.isfinite(out_x)).any().item()):
            raise ValueError(
                "RFChannelView produced non-finite output from finite input "
                "(or one-sided NaN in an I/Q pair); "
                "check noise_floor_std, jammer_jsr_db_range, and input magnitude."
            )

        out_contract = views_invalidate_binary(contract, True)
        meta: dict[str, Any] = {
            "view": "RFChannelView",
            "representation": self.representation,
            "seed": seed,
            "samples": samples_meta,
            "process": process_meta,
        }
        if self.representation == "iq":
            up_edge = _extract_upstream_max_freq(
                input_state, process_meta, batch_size=batch_size, device=device
            )
            cur_edge = up_edge
            cfo_t = samples_meta.get("cfo_cycles_per_sample")
            if isinstance(cfo_t, torch.Tensor):
                cfo_max = float(cfo_t.abs().max().item())
                if cur_edge is not None or cfo_max > 0.0:
                    cur_edge = (cur_edge or 0.0) + cfo_max
            jam_act = samples_meta.get("jammer_active")
            jam_fr = samples_meta.get("jammer_freq")
            if isinstance(jam_act, torch.Tensor) and isinstance(jam_fr, torch.Tensor) and bool(jam_act.any().item()):
                cur_edge = max(cur_edge or 0.0, float(jam_fr.abs()[jam_act].max().item()))
            if cur_edge is not None:
                meta["rf_max_occupied_freq"] = cur_edge
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=out_x,
            meta=meta,
            contract=out_contract,
            preserve_alignment=True,
        )


class IQToPassbandView(View):
    """Causal I/Q upconversion ``[B, 2M, L] -> [B, M, L]`` with anti-aliasing guard.

    Computes ``y_m[t] = sqrt(2) * (I_m[t] * cos(2π f_c t + phi_0) - Q_m[t] * sin(2π f_c t + phi_0))``
    in ``float64`` (preserving average power), collapses the pair-aligned
    ``ChannelContract`` from ``2M`` to ``M``, and mints a fresh ``alignment_token``
    (``preserve_alignment=False``).

    Enforces ``BW / 2 < f_c < 0.5 - BW / 2`` against BOTH declared ``bandwidth``
    and upstream occupied spectrum (including any upstream CFO).
    """

    def __init__(
        self,
        *,
        carrier_freq: float,
        bandwidth: float,
        initial_phase: float = 0.0,
    ) -> None:
        super().__init__()
        if isinstance(carrier_freq, bool) or not math.isfinite(float(carrier_freq)):
            raise ValueError(f"carrier_freq must be finite, got {carrier_freq!r}.")
        if isinstance(bandwidth, bool) or not math.isfinite(float(bandwidth)) or float(bandwidth) <= 0.0:
            raise ValueError(f"bandwidth must be finite and > 0, got {bandwidth!r}.")
        if isinstance(initial_phase, bool) or not math.isfinite(float(initial_phase)):
            raise ValueError(f"initial_phase must be finite, got {initial_phase!r}.")
        fc = float(carrier_freq)
        bw = float(bandwidth)
        if not (0.5 * bw < fc < 0.5 - 0.5 * bw):
            raise ValueError(
                f"IQToPassbandView anti-aliasing violation: require "
                f"BW/2 ({0.5 * bw:.4f}) < carrier_freq ({fc:.4f}) < 0.5 - BW/2 ({0.5 - 0.5 * bw:.4f})."
            )
        self.carrier_freq = fc
        self.bandwidth = bw
        self.initial_phase = float(initial_phase)

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Upconvert stacked I/Q pairs ``[B, 2M, L]`` to real passband ``[B, M, L]``."""
        if isinstance(input_state, LatentState):
            raise TypeError("IQToPassbandView expects an Observation, got LatentState.")
        process_meta = utils_extract_process_meta(input_state.meta)
        contract_dropped = _check_input_firewall(input_state.meta, name="IQToPassbandView")
        upstream_rep = _resolve_upstream_representation(input_state)
        if upstream_rep in ("passband", "acoustic", "signal"):
            raise ValueError(
                f"IQToPassbandView requires I/Q input, got representation={upstream_rep!r}."
            )
        _check_upstream_iq_permutation(input_state, name="IQToPassbandView", reject_all=False)

        signal = input_state.x
        if signal.ndim != 3:
            raise ValueError(
                f"IQToPassbandView expects x [B, 2M, L], got {tuple(signal.shape)}."
            )
        if signal.is_complex() or not signal.is_floating_point():
            raise TypeError(
                f"IQToPassbandView expects real floating-point stacked I/Q tensor, got {signal.dtype}."
            )
        batch_size, channels, seq_len = signal.shape
        if channels % 2 != 0:
            raise ValueError(
                f"IQToPassbandView requires even channel count C=2M, got C={channels}."
            )
        contract = input_state.contract
        if contract is not None:
            contract.validate_for_signal(signal, name="IQToPassbandView")
            validate_iq_pair_contract(contract, name="IQToPassbandView")

        upstream_max_edge = _extract_upstream_max_freq(
            input_state, process_meta, batch_size=batch_size, device=signal.device
        )
        max_allow = min(self.carrier_freq, 0.5 - self.carrier_freq)
        if upstream_max_edge is not None and upstream_max_edge >= max_allow:
            raise ValueError(
                f"IQToPassbandView anti-aliasing violation against upstream spectrum: "
                f"max_occupied_freq={upstream_max_edge:.4f} >= min(f_c, 0.5 - f_c)={max_allow:.4f}."
            )

        with torch.amp.autocast(device_type=_autocast_device_type(signal.device), enabled=False):
            sig_re = signal[:, 0::2, :].to(dtype=torch.float64)
            sig_im = signal[:, 1::2, :].to(dtype=torch.float64)
            t_idx = torch.arange(seq_len, dtype=torch.float64, device=signal.device)[None, None, :]
            phase = torch.remainder(
                self.initial_phase + _TWO_PI * self.carrier_freq * t_idx, _TWO_PI
            )
            passband = math.sqrt(2.0) * (
                sig_re * torch.cos(phase) - sig_im * torch.sin(phase)
            )
            out_x = passband.to(dtype=signal.dtype)

        out_contract: ChannelContract | None = None
        if contract is not None:
            out_contract = ChannelContract(
                channel_mask=contract.channel_mask[:, 0::2],
                target_mask=contract.target_mask[:, 0::2],
                known_future_mask=contract.known_future_mask[:, 0::2],
                is_binary=torch.zeros((batch_size, channels // 2), dtype=torch.bool, device=signal.device),
                obs_mask=contract.obs_mask[:, 0::2, :],
                origin=contract.origin,
                future_cutoff=contract.future_cutoff[:, 0::2],
                is_categorical=torch.zeros((batch_size, channels // 2), dtype=torch.bool, device=signal.device),
            )
            out_contract.validate_for_signal(out_x, name="IQToPassbandView")

        meta: dict[str, Any] = {
            "view": "IQToPassbandView",
            "representation": "passband",
            "carrier_freq": self.carrier_freq,
            "bandwidth": self.bandwidth,
            "process": process_meta,
        }
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        # Channel collapse 2M -> M breaks row/channel alignment with the input observation.
        return input_state.with_updates(
            x=out_x,
            meta=meta,
            contract=out_contract,
            preserve_alignment=False,
        )


class ComplexPowerNormalizeView(View):
    """Joint per-pair RMS normalization over ``t < min(origin, future_cutoff)`` (R6).

    Applies identical real gain to ``I`` and ``Q`` without per-channel centering
    using a rotation-invariant magnitude validity criterion in ``float64`` so
    complex constellation symmetry and CFO phase-rotation equivariance hold even
    for sparse/high-PAPR ``bfloat16`` and ``float16`` inputs. Marks
    ``firewall_has_origin_fitted_transform = True`` and rejects any upstream
    ``VariatePermutationView`` or ``passband`` representation.

    Lean: ``lean/Aiono/Spectral/RF.lean`` (CFO power invariance and equal-gain
    commutativity iff ``g_I == g_Q`` when ``sin(theta) != 0``).
    """

    def __init__(self, *, return_stats_in_meta: bool = True) -> None:
        super().__init__()
        if not isinstance(return_stats_in_meta, bool):
            raise TypeError(
                f"return_stats_in_meta must be a bool, got {type(return_stats_in_meta).__name__}."
            )
        self.return_stats_in_meta = return_stats_in_meta

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Scale each I/Q pair jointly by its causal prefix RMS."""
        if isinstance(input_state, LatentState):
            raise TypeError("ComplexPowerNormalizeView expects an Observation, got LatentState.")
        process_meta = utils_extract_process_meta(input_state.meta)
        contract_dropped = _check_input_firewall(
            input_state.meta, name="ComplexPowerNormalizeView"
        )
        upstream_rep = _resolve_upstream_representation(input_state)
        if upstream_rep in ("passband", "acoustic", "signal"):
            raise ValueError(
                f"ComplexPowerNormalizeView requires I/Q input, got representation={upstream_rep!r}."
            )
        _check_upstream_iq_permutation(
            input_state, name="ComplexPowerNormalizeView", reject_all=True
        )

        signal = input_state.x
        if signal.ndim != 3:
            raise ValueError(
                f"ComplexPowerNormalizeView expects x [B, 2M, L], got {tuple(signal.shape)}."
            )
        if signal.is_complex() or not signal.is_floating_point():
            raise TypeError(
                f"ComplexPowerNormalizeView expects real floating-point stacked I/Q tensor, "
                f"got {signal.dtype}."
            )
        batch_size, channels, seq_len = signal.shape
        if channels % 2 != 0:
            raise ValueError(
                f"ComplexPowerNormalizeView requires even channel count C=2M, got C={channels}."
            )
        contract = input_state.contract
        if contract is not None:
            contract.validate_for_signal(signal, name="ComplexPowerNormalizeView")
            validate_iq_pair_contract(contract, name="ComplexPowerNormalizeView")

        num_pairs = channels // 2
        if seq_len == 0:
            meta_empty: dict[str, Any] = {
                "view": "ComplexPowerNormalizeView",
                "representation": "iq",
                "firewall_has_origin_fitted_transform": True,
                "process": process_meta,
            }
            if self.return_stats_in_meta:
                meta_empty["samples"] = {
                    "scale": torch.ones((batch_size, num_pairs), dtype=torch.float64, device=signal.device)
                }
            if contract_dropped:
                meta_empty["contract_dropped"] = True
            views_propagate_firewall_meta(input_state, meta_empty)
            return input_state.with_updates(
                x=signal.clone(),
                meta=meta_empty,
                contract=views_invalidate_binary(contract, True),
                preserve_alignment=True,
            )

        with torch.amp.autocast(device_type=_autocast_device_type(signal.device), enabled=False):
            sig_re = signal[:, 0::2, :].to(dtype=torch.float64)
            sig_im = signal[:, 1::2, :].to(dtype=torch.float64)
            if contract is not None:
                t_idx = torch.arange(seq_len, device=signal.device)[None, None, :]
                pair_cutoff = torch.minimum(contract.origin[:, None], contract.future_cutoff[:, 0::2])
                pair_obs = contract.obs_mask[:, 0::2, :] & contract.obs_mask[:, 1::2, :]
                pair_active = contract.channel_mask[:, 0::2]
                stats_mask = (
                    pair_obs
                    & pair_active[:, :, None]
                    & (t_idx < pair_cutoff[:, :, None])
                    & torch.isfinite(sig_re)
                    & torch.isfinite(sig_im)
                )
            else:
                pair_obs = torch.ones((batch_size, num_pairs, seq_len), dtype=torch.bool, device=signal.device)
                stats_mask = torch.isfinite(sig_re) & torch.isfinite(sig_im)
                pair_active = torch.ones((batch_size, num_pairs), dtype=torch.bool, device=signal.device)

            safe_re = torch.where(stats_mask, sig_re, torch.zeros_like(sig_re))
            safe_im = torch.where(stats_mask, sig_im, torch.zeros_like(sig_im))
            # Rotation-invariant overflow-safe hypotenuse pre-scaling and float64 validity threshold.
            mag = torch.hypot(safe_re, safe_im)
            max_mag = mag.amax(dim=-1, keepdim=True)
            safe_pre = torch.where(max_mag > 0.0, max_mag, torch.ones_like(max_mag))
            scaled_re = safe_re / safe_pre
            scaled_im = safe_im / safe_pre
            count = stats_mask.sum(dim=-1, keepdim=True)
            safe_count = count.clamp(min=1).to(dtype=torch.float64)
            mean_sq_scaled = (scaled_re.square() + scaled_im.square()).sum(
                dim=-1, keepdim=True
            ) / safe_count
            rms_scaled = torch.sqrt(mean_sq_scaled)
            rms = rms_scaled * safe_pre
            min_rms = 16.0 * torch.finfo(torch.float64).eps * max_mag
            valid = pair_active[:, :, None] & (count > 0) & (rms > min_rms)
            scale_f64 = torch.where(valid, rms, torch.ones_like(rms))

            norm_re_unscaled = sig_re / scale_f64
            norm_im_unscaled = sig_im / scale_f64
            safe_rms_scaled = torch.where(valid, rms_scaled, torch.ones_like(rms_scaled))
            norm_re_scaled = (sig_re / safe_pre) / safe_rms_scaled
            norm_im_scaled = (sig_im / safe_pre) / safe_rms_scaled
            use_scaled = valid & (safe_pre > 1e150)
            norm_re = torch.where(use_scaled, norm_re_scaled, norm_re_unscaled)
            norm_im = torch.where(use_scaled, norm_im_scaled, norm_im_unscaled)
            apply_mask = valid & pair_obs if contract is not None else valid
            norm_re = torch.where(apply_mask, norm_re, sig_re)
            norm_im = torch.where(apply_mask, norm_im, sig_im)

            out_x = torch.empty_like(signal)
            out_x[:, 0::2, :] = norm_re.to(dtype=signal.dtype)
            out_x[:, 1::2, :] = norm_im.to(dtype=signal.dtype)

        out_contract = views_invalidate_binary(contract, True)
        meta: dict[str, Any] = {
            "view": "ComplexPowerNormalizeView",
            "representation": "iq",
            "firewall_has_origin_fitted_transform": True,
            "process": process_meta,
        }
        up_edge = _extract_upstream_max_freq(
            input_state, process_meta, batch_size=batch_size, device=signal.device
        )
        if up_edge is not None:
            meta["rf_max_occupied_freq"] = up_edge
        if self.return_stats_in_meta:
            meta["samples"] = {"scale": scale_f64.squeeze(-1)}
        if contract_dropped:
            meta["contract_dropped"] = True
        views_propagate_firewall_meta(input_state, meta)
        return input_state.with_updates(
            x=out_x,
            meta=meta,
            contract=out_contract,
            preserve_alignment=True,
        )


class AcousticChannelView(View):
    """Post-crop memoryless/streaming acoustic channel impairments (R1, R2).

    Adds noise-floor-first AWGN and optional oversampled 7-smooth Parseval
    colored background noise (``next_7_smooth(max(2 * seq_len, 64))`` +
    ``parseval_unit_variance_irfft``; zero whole-window empirical ``std()``).
    Logs realized SNR strictly retrospectively in ``meta["samples"]`` and
    preserves ``ChannelContract`` and ``SuperBatchPool`` slicing cleanly.

    Rejects upstream ``representation="iq"`` (use ``RFChannelView``) and
    ``EventStreamView`` outputs.

    Lean: ``lean/Aiono/Spectral/RF.lean`` and ``lean/Aiono/GP/Sampling.lean``.
    """

    def __init__(
        self,
        *,
        noise_floor_std_range: tuple[float, float] | None = None,
        add_awgn: bool = True,
        colored_noise_prob: float = 0.0,
        colored_noise_alpha_range: tuple[float, float] = (0.5, 2.0),
        colored_noise_ratio_range: tuple[float, float] = (0.25, 1.0),
        noise_floor_meta_key: str = "acoustic_noise_floor_std",
    ) -> None:
        super().__init__()
        if not isinstance(noise_floor_meta_key, str) or not noise_floor_meta_key:
            raise ValueError(
                f"noise_floor_meta_key must be a non-empty string, got {noise_floor_meta_key!r}."
            )
        self.noise_floor_meta_key = noise_floor_meta_key
        self.noise_floor_std_range = (
            None
            if noise_floor_std_range is None
            else validate_range(noise_floor_std_range, name="noise_floor_std_range", positive=True)
        )
        if self.noise_floor_std_range is not None:
            f32_tiny = float(torch.finfo(torch.float32).tiny)
            f32_max = float(torch.finfo(torch.float32).max)
            if self.noise_floor_std_range[0] < f32_tiny or self.noise_floor_std_range[1] > f32_max * 1e-3:
                raise ValueError(
                    f"AcousticChannelView noise_floor_std_range={self.noise_floor_std_range} "
                    "is unrepresentable or risks overflow/underflow in normal float32."
                )
        if not isinstance(add_awgn, bool):
            raise TypeError(f"add_awgn must be a bool, got {type(add_awgn).__name__}.")
        if not (0.0 <= float(colored_noise_prob) <= 1.0):
            raise ValueError(
                f"colored_noise_prob must lie in [0, 1], got {colored_noise_prob!r}."
            )
        self.add_awgn = add_awgn
        self.colored_noise_prob = float(colored_noise_prob)
        self.colored_noise_alpha_range = validate_range(
            colored_noise_alpha_range, name="colored_noise_alpha_range"
        )
        if self.colored_noise_alpha_range[0] < 0.0:
            raise ValueError(
                f"colored_noise_alpha_range low must be >= 0, got {self.colored_noise_alpha_range}."
            )
        self.colored_noise_ratio_range = validate_range(
            colored_noise_ratio_range, name="colored_noise_ratio_range"
        )
        if self.colored_noise_ratio_range[0] < 0.0:
            raise ValueError(
                f"colored_noise_ratio_range low must be >= 0, got {self.colored_noise_ratio_range}."
            )

    def forward(
        self,
        input_state: LatentState | Observation,
        *,
        rng: torch.Generator | None = None,
    ) -> Observation:
        """Apply noise-floor-first AWGN and oversampled Parseval colored background noise."""
        if isinstance(input_state, LatentState):
            raise TypeError("AcousticChannelView expects an Observation, got LatentState.")
        if views_has_event_stream(input_state.meta):
            raise TypeError(
                "AcousticChannelView expects a dense signal Observation [B, C, L], "
                "not EventStreamView output."
            )
        process_meta = utils_extract_process_meta(input_state.meta)
        contract_dropped = _check_input_firewall(input_state.meta, name="AcousticChannelView")
        upstream_rep = _resolve_upstream_representation(input_state)
        if upstream_rep == "iq":
            raise ValueError(
                "AcousticChannelView operates on real acoustic/passband signals, got "
                "representation='iq'. Use RFChannelView for I/Q signals."
            )

        signal = input_state.x  # [B, C, L]
        if signal.ndim != 3:
            raise ValueError(
                f"AcousticChannelView expects x with shape [B, C, L], got {tuple(signal.shape)}."
            )
        if signal.is_complex() or not signal.is_floating_point():
            raise TypeError(
                f"AcousticChannelView expects real floating-point tensor, got {signal.dtype}."
            )
        contract = input_state.contract
        if contract is not None:
            contract.validate_for_signal(signal, name="AcousticChannelView")

        batch_size, channels, seq_len = signal.shape
        device = signal.device
        generator, seed, _ = rng_make_generator(rng=rng, device=device)

        if self.noise_floor_std_range is not None:
            noise_floor_std = sample_uniform_range(
                self.noise_floor_std_range,
                (batch_size,),
                rng=generator,
                device=device,
                dtype=torch.float32,
            )
        else:
            upstream_std, complete = _gather_tier1_field(
                process_meta, self.noise_floor_meta_key, batch_size=batch_size, device=device
            )
            if upstream_std is None or not complete:
                raise ValueError(
                    "AcousticChannelView requires noise_floor_std_range when upstream "
                    "tier1_params (including packed_mixtures) does not provide complete "
                    f"{self.noise_floor_meta_key} coverage."
                )
            noise_floor_std = upstream_std
        f32_tiny = float(torch.finfo(torch.float32).tiny)
        f32_max = float(torch.finfo(torch.float32).max)
        if not bool(
            (torch.isfinite(noise_floor_std) & (noise_floor_std >= f32_tiny) & (noise_floor_std <= f32_max * 1e-3))
            .all()
            .item()
        ):
            raise ValueError(
                "AcousticChannelView resolved noise_floor_std must be finite, normal positive, "
                "and overflow-safe in float32."
            )

        samples_meta: dict[str, Any] = {
            "noise_floor_std": noise_floor_std,
        }
        fft_len = 0
        oversampled = False
        total_noise_added = torch.zeros((batch_size,), dtype=torch.bool, device=device)

        with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
            desired = signal.to(dtype=torch.float64)
            total_noise = torch.zeros_like(desired)

            if self.add_awgn:
                awgn = (
                    torch.randn(
                        (batch_size, channels, seq_len),
                        generator=generator,
                        device=device,
                        dtype=torch.float64,
                    )
                    * noise_floor_std.to(dtype=torch.float64)[:, None, None]
                )
                total_noise = total_noise + awgn
                total_noise_added = total_noise_added | (noise_floor_std > 0.0)

            if self.colored_noise_prob > 0.0:
                col_active = (
                    torch.rand((batch_size,), generator=generator, device=device)
                    < self.colored_noise_prob
                )
                col_alpha = sample_uniform_range(
                    self.colored_noise_alpha_range,
                    (batch_size,),
                    rng=generator,
                    device=device,
                    dtype=torch.float32,
                )
                col_ratio = sample_uniform_range(
                    self.colored_noise_ratio_range,
                    (batch_size,),
                    rng=generator,
                    device=device,
                    dtype=torch.float32,
                )
                col_std = torch.where(
                    col_active,
                    noise_floor_std * col_ratio,
                    torch.zeros_like(noise_floor_std),
                )
                if signal.numel() == 0:
                    colored = torch.zeros_like(desired)
                elif seq_len == 1:
                    colored = (
                        torch.randn(
                            (batch_size, channels, 1),
                            generator=generator,
                            device=device,
                            dtype=torch.float64,
                        )
                        * col_std.to(dtype=torch.float64)[:, None, None]
                    )
                else:
                    fft_len = next_7_smooth(max(2 * seq_len, 64))
                    num_freqs = fft_len // 2 + 1
                    freqs = torch.arange(num_freqs, device=device, dtype=torch.float32)  # [F]
                    psd = freqs[None, None, :].clamp(min=1.0).pow(-col_alpha[:, None, None])  # [B, 1, F]
                    psd = psd.clone()
                    psd[:, :, 0] = 0.0
                    full_col = parseval_unit_variance_irfft(
                        psd.expand(batch_size, channels, num_freqs),
                        fft_len,
                        rng=generator,
                        device=device,
                    )  # [B, C, fft_len]
                    colored = full_col[:, :, :seq_len].to(dtype=torch.float64) * col_std.to(
                        dtype=torch.float64
                    )[:, None, None]
                    oversampled = True
                total_noise = total_noise + colored
                total_noise_added = total_noise_added | (col_std > 0.0)
                samples_meta["colored_noise_active"] = col_active
                samples_meta["colored_noise_alpha"] = col_alpha
                samples_meta["colored_noise_std"] = col_std

            out_x = (desired + total_noise).to(dtype=signal.dtype)
            if bool((torch.isfinite(signal) & ~torch.isfinite(out_x)).any().item()):
                raise ValueError(
                    f"AcousticChannelView produced non-finite output in {signal.dtype}; "
                    "reduce noise_floor_std_range or colored_noise_ratio_range."
                )
            if seq_len > 0:
                sig_pow = desired.square().mean(dim=-1)
                noi_pow = total_noise.square().mean(dim=-1)
                snr_ratio = 10.0 * torch.log10(
                    sig_pow.clamp(min=1e-24) / noi_pow.clamp(min=1e-24)
                )
                zero_noise_val = torch.where(
                    sig_pow > 0.0,
                    torch.full_like(snr_ratio, float("inf")),
                    torch.full_like(snr_ratio, float("nan")),
                )
                samples_meta["realized_snr_db"] = torch.where(
                    noi_pow > 0.0, snr_ratio, zero_noise_val
                ).to(dtype=torch.float32)

        out_contract = views_invalidate_binary(contract, total_noise_added)
        meta: dict[str, Any] = {
            "view": "AcousticChannelView",
            "representation": upstream_rep if upstream_rep is not None else "acoustic",
            "seed": seed,
            "fft_len": fft_len,
            "oversampled": oversampled,
            "samples": samples_meta,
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
