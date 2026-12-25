"""CLI entrypoint for building immutable Tier-2 offline shard banks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adapters import (
    DystsBuilder,
    FSMBankBuilder,
    SymbolicASTBuilder,
    SynForecastRustBuilder,
)
from .gp_bank import build_exact_gp_bank
from .manifest import SUPPORTED_SPLITS
from .ode_bank import build_chaotic_ode_bank


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a verified Tier-2 offline shard bank for Aionoscope v2."
    )
    parser.add_argument(
        "--builder",
        required=True,
        choices=("ode", "gp", "synforecast", "symbolic", "dysts", "fsm"),
        help="Offline shard builder backend.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=SUPPORTED_SPLITS, default="train")
    parser.add_argument("--num-trajectories", type=int, default=256)
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--total-len", type=int, default=576)
    parser.add_argument("--history-len", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--catalog",
        choices=("default", "extended"),
        default="default",
        help="ODE family catalog for --builder ode (default: 10 families; extended: 30 families).",
    )
    parser.add_argument(
        "--skew-prob",
        type=float,
        default=0.0,
        help="Probability of same-split autonomous polynomial skew-product coupling for --builder ode.",
    )
    parser.add_argument(
        "--max-fft-pad-factor",
        type=int,
        default=16,
        help="Maximum adaptive circulant FFT padding factor for --builder gp.",
    )
    parser.add_argument(
        "--max-fft-len",
        type=int,
        default=65536,
        help="Maximum adaptive circulant FFT length for --builder gp.",
    )
    parser.add_argument(
        "--family",
        type=str,
        default="varx",
        help=(
            "Family for --builder synforecast: hawkes_exp, hawkes_power_law, "
            "inar, multiplicative_ets, copula, or varx."
        ),
    )
    parser.add_argument(
        "--backend-mode",
        choices=("auto", "native", "shim"),
        default="auto",
        help="Backend dispatch mode for --builder synforecast.",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=1,
        help="Worker threads for native --builder synforecast generation.",
    )
    parser.add_argument(
        "--families",
        type=str,
        nargs="+",
        default=None,
        help="Optional explicit family list for ode/gp/dysts.",
    )
    parser.add_argument(
        "--forbidden-families",
        type=str,
        nargs="+",
        default=(),
        help="Excluded equation families for ode/dysts split isolation.",
    )
    parser.add_argument(
        "--eval-manifest-path",
        type=Path,
        default=None,
        help="Disjoint PRH eval manifest path for symbolic builder.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.builder == "ode":
        manifest = build_chaotic_ode_bank(
            args.output_dir,
            split=args.split,
            num_trajectories=args.num_trajectories,
            channels=args.channels,
            total_len=args.total_len,
            min_history_len=args.history_len,
            catalog=args.catalog,
            skew_prob=args.skew_prob,
            families=args.families,
            forbidden_families=args.forbidden_families,
            master_seed=args.seed,
            shard_size=args.shard_size,
            device=args.device,
            overwrite=args.overwrite,
        )
    elif args.builder == "gp":
        manifest = build_exact_gp_bank(
            args.output_dir,
            split=args.split,
            num_trajectories=args.num_trajectories,
            channels=args.channels,
            total_len=args.total_len,
            min_history_len=args.history_len,
            kernels=args.families if args.families is not None else ("rbf", "matern15", "matern25", "rq", "periodic", "linear"),
            max_pad_factor=args.max_fft_pad_factor,
            max_fft_len=args.max_fft_len,
            master_seed=args.seed,
            shard_size=args.shard_size,
            device=args.device,
            overwrite=args.overwrite,
        )
    elif args.builder == "synforecast":
        manifest = SynForecastRustBuilder().build_bank(
            args.output_dir,
            family=args.family,
            split=args.split,
            num_trajectories=args.num_trajectories,
            channels=args.channels,
            total_len=args.total_len,
            min_history_len=args.history_len,
            master_seed=args.seed,
            shard_size=args.shard_size,
            backend_mode=args.backend_mode,
            n_workers=args.n_workers,
            overwrite=args.overwrite,
        )
    elif args.builder == "symbolic":
        manifest = SymbolicASTBuilder().build_bank(
            args.output_dir,
            split=args.split,
            num_trajectories=args.num_trajectories,
            channels=args.channels,
            total_len=args.total_len,
            min_history_len=args.history_len,
            master_seed=args.seed,
            shard_size=args.shard_size,
            eval_manifest_path=args.eval_manifest_path,
            overwrite=args.overwrite,
        )
    elif args.builder == "dysts":
        if not args.families:
            raise ValueError("--families is required for --builder dysts.")
        manifest = DystsBuilder().build_bank(
            args.output_dir,
            families=args.families,
            forbidden_families=args.forbidden_families,
            split=args.split,
            num_trajectories=args.num_trajectories,
            channels=args.channels,
            total_len=args.total_len,
            min_history_len=args.history_len,
            master_seed=args.seed,
            shard_size=args.shard_size,
            overwrite=args.overwrite,
        )
    else:
        manifest = FSMBankBuilder().build_bank(
            args.output_dir,
            split=args.split,
            num_trajectories=args.num_trajectories,
            channels=args.channels,
            total_len=args.total_len,
            min_history_len=args.history_len,
            master_seed=args.seed,
            shard_size=args.shard_size,
            overwrite=args.overwrite,
        )

    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "generator_name": manifest.generator_name,
                "split": manifest.split,
                "num_trajectories": manifest.num_trajectories,
                "channels": manifest.channels,
                "total_len": manifest.total_len,
                "saw_text": manifest.saw_text,
                "has_oracle": manifest.has_oracle,
                "manifest_sha256": manifest.manifest_sha256,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
