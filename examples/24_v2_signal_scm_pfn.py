"""Phase S3: General domain-agnostic ``SignalSCMNode``, ``PFNEpisodeSampler`` & spectral probes.

Demonstrates:
  - ``foundational_signal_scm_streaming`` (streaming SSL, zero ``known_future_mask``,
    noise-floor-first analytic scaling, ``SuperBatchPool``-ready)
  - ``foundational_signal_scm_forecast`` (forecast mode with exogenous in-degree-0 roots)
  - ``build_pfn_episode_sampler("foundational_pfn_in_context")`` (TabPFN-style episodic
    generator with shuffled context/query order and zero recipe leakage into ``ModelInput``)
  - The 3 spectral diagnostic probes (``carrier_phase_cfo_invariance``,
    ``emitter_intervention_sensitivity``, ``analytic_snr_degradation``)
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

import torch

from aiono import (
    ModelInput,
    SPECTRAL_PROBE_NAMES,
    build_pfn_episode_sampler,
    build_probe_suite,
    evaluate_probe,
    get_preset,
)


def run_demo(
    *,
    seq_len: int = 128,
    batch_size: int = 8,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run Phase S3 Signal-SCM, PFN episodic, and spectral probe demos."""
    eff_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ssl_built = get_preset("foundational_signal_scm_streaming", seq_len=seq_len)
    ssl_obs = ssl_built.pipeline(
        batch_size=batch_size, device=eff_device, batch_seed=2026
    )["clean"]
    ssl_mi = ModelInput.from_observation(
        ssl_obs, mask_unavailable=True, require_streaming=True
    )

    fc_built = get_preset("foundational_signal_scm_forecast", seq_len=seq_len)
    fc_obs = fc_built.pipeline(
        batch_size=batch_size, device=eff_device, batch_seed=2027
    )["clean"]
    fc_mi = ModelInput.from_observation(fc_obs, mask_unavailable=True)
    assert fc_mi.contract is not None
    kf_count = int(fc_mi.contract.known_future_mask[0].sum().item())

    pfn_sampler = build_pfn_episode_sampler(
        "foundational_pfn_in_context",
        seed=2028,
        device=eff_device,
        seq_len=seq_len,
        num_classes=3,
        context_shots_per_class=2,
        query_shots_per_class=2,
    )
    episode = pfn_sampler.sample_episode(episode_id=0)

    probe_seq_len = max(64, seq_len + (seq_len % 2))
    suite = build_probe_suite(
        probes=SPECTRAL_PROBE_NAMES,
        batch_size=4,
        seq_len=probe_seq_len,
        seed=2029,
        device=eff_device,
    )
    probe_sanity: dict[str, bool] = {}
    for name, case in suite.items():
        if name == "carrier_phase_cfo_invariance":
            res = evaluate_probe(case, lambda mi: mi.x.square().sum(dim=1))
        else:
            res = evaluate_probe(case, lambda mi: mi.x)
        probe_sanity[name] = bool(res["passed_sanity"])

    summary = {
        "device": str(eff_device),
        "ssl_shape": tuple(ssl_mi.x.shape),
        "forecast_shape": tuple(fc_mi.x.shape),
        "forecast_known_future_channels": kf_count,
        "pfn_context_shape": tuple(episode.context_inputs.x.shape),
        "pfn_query_shape": tuple(episode.query_inputs.x.shape),
        "pfn_context_labels_shape": tuple(episode.context_labels.shape),
        "pfn_query_labels_shape": tuple(episode.query_labels.shape),
        "probe_sanity": probe_sanity,
        "saw_text": False,
    }
    print(
        f"device={summary['device']} ssl={summary['ssl_shape']} "
        f"forecast={summary['forecast_shape']} kf={summary['forecast_known_future_channels']} "
        f"pfn_ctx={summary['pfn_context_shape']} pfn_qry={summary['pfn_query_shape']} "
        f"probes={summary['probe_sanity']} saw_text={summary['saw_text']}"
    )
    print("phase_s3_signal_scm_pfn_example_ok=True")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Phase S3 Signal-SCM & PFN example.")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    run_demo(seq_len=args.seq_len, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
