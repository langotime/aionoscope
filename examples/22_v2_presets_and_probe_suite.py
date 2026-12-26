"""Phase P2: Unified v2.0 preset ladder, multi-stream scheduler, and diagnostic probe suite.

Demonstrates:
  - Discovering all presets across ``narrow``, ``foundational``, ``domain``, and ``eval``
  - JSON-safe ``PresetConfig`` round-trip serialization and canonical SHA-256 ``.fingerprint()``
  - Fail-fast contract enforcement (zero ``NormalizeView`` on streaming/forecast presets,
    calendar ``int64``-ns validation, holdout-only guard on ``eval_clean_ood_splits``)
  - External ``MultiStreamBatchSchedule`` keeping ``SuperBatchPool`` batches homogeneous
  - Lazy ``build_probe_suite()`` + ``evaluate_probe()`` on sanitized ``ModelInput`` arms
    (explicitly marked ``synthetic_in_distribution_only=True``)
"""

from __future__ import annotations

import json
from typing import Any

import torch

from aiono import (
    ModelInput,
    MultiStreamBatchSchedule,
    PresetConfig,
    build_probe_suite,
    evaluate_probe,
    get_preset,
    get_preset_config,
    list_presets,
)


def run_demo(*, device: torch.device | None = None) -> dict[str, Any]:
    """Run the Phase P2 preset ladder and probe suite demonstration."""
    eff_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Inspect preset ladder by category and round-trip JSON configs.
    by_category = {
        cat: list(list_presets(cat))
        for cat in ("narrow", "foundational", "domain", "eval")
    }
    cfg = get_preset_config("foundational_forecast_grouped", seq_len=128, history_len=64, num_targets=2)
    rebuilt = PresetConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert rebuilt == cfg
    assert rebuilt.fingerprint() == cfg.fingerprint()

    # 2. External homogeneous multi-stage schedule outside SuperBatchPool.
    hybrid_built = get_preset("foundational_hybrid_full", mode="forecast")
    schedule = MultiStreamBatchSchedule(
        stages=hybrid_built.pipeline.process.base_meta["recommended_schedule"],
        seed=2026,
    )
    selected_stages = [schedule.select(step) for step in range(4)]

    # 3. Run representative online streaming and grouped-forecast presets.
    ssl_preset = get_preset(
        "foundational_ssl_streaming",
        seq_len=64,
        history_len=32,
        num_targets=2,
        artifact_profile="full",
    )
    ssl_obs = ssl_preset.pipeline.to(eff_device)(batch_size=4, device=eff_device, batch_seed=0)["clean"]
    ssl_mi = ModelInput.from_observation(
        ssl_obs, mask_unavailable=True, unavailable_fill="zero", require_streaming=True
    )

    # 4. Run diagnostic probe battery (strictly synthetic in-distribution checks).
    probes = build_probe_suite(
        probes=(
            "genuine_driver_sensitivity",
            "decoy_invariance",
            "spurious_role_discrimination",
            "future_cutoff_robustness",
            "streaming_causality_check",
            "categorical_unseen_code",
        ),
        batch_size=4,
        seq_len=64,
        seed=123,
        device=eff_device,
    )
    probe_results: dict[str, Any] = {}
    for name, case in probes.items():
        horizon = int(case.metadata["horizon"])
        if name == "streaming_causality_check":
            probe_results[name] = evaluate_probe(case, lambda mi: mi.x)
        else:
            probe_results[name] = evaluate_probe(
                case,
                lambda mi, h=horizon: torch.zeros(
                    (mi.x.shape[0], mi.x.shape[1], h), dtype=torch.float32, device=mi.x.device
                ),
            )

    return {
        "presets_by_category": by_category,
        "forecast_fingerprint": cfg.fingerprint(),
        "selected_stages": selected_stages,
        "ssl_shape": tuple(ssl_mi.x.shape),
        "probe_sanity": {name: res["passed_sanity"] for name, res in probe_results.items()},
        "synthetic_in_distribution_only": True,
    }


def main() -> None:
    summary = run_demo()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
