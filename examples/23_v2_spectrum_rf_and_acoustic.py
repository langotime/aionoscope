"""Phase S2: Spectrum-first RF, harmonic acoustic, and causal STFT pattern evaluation pipelines.

Demonstrates:
  - ``build_eval_rf_protocols_pipeline`` (homogeneous I/Q + optional separate passband view)
  - ``build_eval_acoustic_formants_pipeline`` (``HarmonicAcousticNode`` + ``AcousticReverbNode``
    + ``AcousticChannelView`` with noise-floor-first AWGN and oversampled Parseval colored noise)
  - ``build_eval_spectrogram_patterns_pipeline`` (``SpectrogramPatchNode`` causal frame-start
    overlap-add without ``torch.istft(..., center=True)``)
  - ``build_v2_spectrum_pipeline`` unified dispatcher (strictly ``saw_text=False``, zero
    ``EventStreamView`` leakage)
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

import torch

from aiono import (
    ModelInput,
    build_eval_acoustic_formants_pipeline,
    build_eval_rf_protocols_pipeline,
    build_eval_spectrogram_patterns_pipeline,
    build_v2_spectrum_pipeline,
)


def run_demo(
    *,
    seq_len: int = 512,
    batch_size: int = 4,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run Phase S2 RF, harmonic acoustic, and spectrogram demos and return summary stats."""
    eff_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rf_pipe = build_eval_rf_protocols_pipeline(
        seq_len=seq_len,
        history_len=96,
        modulations=("bpsk", "qpsk", "gfsk"),
        samples_per_symbol_range=(8, 12),
        carrier_freq_range=(-0.04, 0.04),
        cfo_range=(-0.01, 0.01),
        with_passband_view=True,
        passband_carrier_freq=0.25,
        passband_bandwidth=0.30,
    )
    rf_out = rf_pipe(
        batch_size=batch_size,
        device=eff_device,
        rng=torch.Generator(device=eff_device).manual_seed(2026),
    )
    rf_iq = rf_out["iq"]
    rf_pb = rf_out["passband"]
    rf_snr = float(rf_iq.view_meta("RFChannelView")["samples"]["realized_snr_db"].mean().item())

    ac_pipe = build_eval_acoustic_formants_pipeline(seq_len=seq_len, with_reverb=True)
    ac_out = ac_pipe(
        batch_size=batch_size,
        device=eff_device,
        rng=torch.Generator(device=eff_device).manual_seed(2027),
    )
    ac_obs = ac_out["noisy"]
    ac_mi = ModelInput.from_observation(ac_obs, mask_unavailable=True)
    ac_snr = float(ac_obs.view_meta("AcousticChannelView")["samples"]["realized_snr_db"].mean().item())

    sp_pipe = build_eval_spectrogram_patterns_pipeline(seq_len=seq_len, with_reverb=True)
    sp_out = sp_pipe(
        batch_size=batch_size,
        device=eff_device,
        rng=torch.Generator(device=eff_device).manual_seed(2028),
    )
    sp_obs = sp_out["noisy"]
    sp_mi = ModelInput.from_observation(sp_obs, mask_unavailable=True)
    sp_snr = float(sp_obs.view_meta("AcousticChannelView")["samples"]["realized_snr_db"].mean().item())

    unified_ac = build_v2_spectrum_pipeline(domain="acoustic_formants", seq_len=seq_len)
    unified_out = unified_ac(
        batch_size=batch_size,
        device=eff_device,
        rng=torch.Generator(device=eff_device).manual_seed(2029),
    )["noisy"]

    summary = {
        "device": str(eff_device),
        "rf_iq_shape": tuple(rf_iq.x.shape),
        "rf_passband_shape": tuple(rf_pb.x.shape),
        "rf_realized_snr_db": rf_snr,
        "acoustic_shape": tuple(ac_mi.x.shape),
        "acoustic_realized_snr_db": ac_snr,
        "spectrogram_shape": tuple(sp_mi.x.shape),
        "spectrogram_realized_snr_db": sp_snr,
        "unified_labels": sorted(unified_out.y.keys()),
        "saw_text": False,
    }
    print(
        f"device={summary['device']} rf_iq={summary['rf_iq_shape']} "
        f"rf_pb={summary['rf_passband_shape']} rf_snr={summary['rf_realized_snr_db']:.2f}dB "
        f"acoustic={summary['acoustic_shape']} ac_snr={summary['acoustic_realized_snr_db']:.2f}dB "
        f"spec={summary['spectrogram_shape']} sp_snr={summary['spectrogram_realized_snr_db']:.2f}dB "
        f"unified_y={summary['unified_labels']} saw_text={summary['saw_text']}"
    )
    print("phase_s2_spectrum_example_ok=True")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Phase S2 RF, acoustic, and STFT example.")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args(argv)
    run_demo(seq_len=args.seq_len, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
