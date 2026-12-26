"""Built-in pure-PyTorch chaotic & physical ODE/DDE offline shard bank builder.

Clean-room vectorized ``float64`` RK4 implementations inspired by
``Abel-ai-lab/Simons/src/simons/synth/mech.py`` (``6e90b7ed``, Apache-2.0) and
``GilpinLab/dysts`` (Apache-2.0). Zero extra dependencies beyond PyTorch.

Catalogs & split isolation:
    - ``catalog="default"`` preserves the original 10-family legacy pool
      (6 train / 2 val / 2 test) and its exact code path and RNG stream when
      ``skew_prob == 0.0``.
    - ``catalog="extended"`` unlocks the locked 30-family split-disjoint pool
      (21 train / 5 val / 4 test) with explicit ``equivalence_class``
      cross-split isolation (keeping ``sprott_j``/``sprott_n``,
      ``shimizu``/``rucklidge``, and ``van_der_pol``/``vanderpol_forced`` in
      ``train``; ``genesio`` in ``val`` with ``sprott_s`` excluded) and
      deterministic CUDA-reproducible padded sparse-monomial ``fp64`` RK4
      evaluation (fixed-order gather+sum, zero ``scatter_add_``); retry
      coupling halving freezes at ``0.5**6`` after attempt 6.

Lean: ``lean/Aiono/ODE/Equivalence.lean``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from .manifest import SUPPORTED_SPLITS, ShardManifest, _stable_str_seed_id, write_shard_bank

MonomialTerm = tuple[float, tuple[int, ...]]
MonomialEquations = tuple[tuple[MonomialTerm, ...], ...]

_DIM = 6
_FEATURES = 1 + _DIM + _DIM * _DIM + _DIM * _DIM * _DIM  # 259
_K_MAX = 10
_X, _Y, _Z, _U, _V = 0, 1, 2, 3, 4


@dataclass(frozen=True)
class ODESystemSpec:
    """Metadata and sparse-monomial definition for one ODE/DDE family."""

    name: str
    default_split: str
    equivalence_class: str
    phys_dims: int
    is_polynomial: bool
    is_forced: bool
    dt: float
    substeps: int
    init_center: tuple[float, ...]
    init_scale: float
    param_jitter_std: float
    max_abs: float = 1e4
    forcing_omega: float = 0.0
    monomial_eqs: MonomialEquations = ()


DEFAULT_TRAIN_ODE_FAMILIES: tuple[str, ...] = (
    "lorenz",
    "chen",
    "thomas",
    "van_der_pol",
    "lotka_volterra",
    "thermal_rc",
)
DEFAULT_VAL_ODE_FAMILIES: tuple[str, ...] = (
    "rossler",
    "sir_epidemic",
)
DEFAULT_TEST_ODE_FAMILIES: tuple[str, ...] = (
    "mackey_glass",
    "hydro_reservoir",
)
SUPPORTED_ODE_FAMILIES: tuple[str, ...] = (
    *DEFAULT_TRAIN_ODE_FAMILIES,
    *DEFAULT_VAL_ODE_FAMILIES,
    *DEFAULT_TEST_ODE_FAMILIES,
)
SPLIT_DEFAULT_ODE_FAMILIES: dict[str, tuple[str, ...]] = {
    "train": DEFAULT_TRAIN_ODE_FAMILIES,
    "val": DEFAULT_VAL_ODE_FAMILIES,
    "test": DEFAULT_TEST_ODE_FAMILIES,
}

# Locked 30-family extended catalog (21 train / 5 val / 4 test), zero shared
# equivalence_class across splits. All 10 legacy families stay in their
# exact original splits.
EXTENDED_TRAIN_ODE_FAMILIES: tuple[str, ...] = (
    # Legacy 6
    "lorenz",
    "chen",
    "thomas",
    "van_der_pol",
    "lotka_volterra",
    "thermal_rc",
    # New 15 (Simons mech.py 6e90b7ed, Apache-2.0)
    "lu",
    "sprott_a",
    "sprott_b",
    "sprott_c",
    "sprott_e",
    "sprott_g",
    "sprott_h",
    "sprott_j",
    "sprott_n",
    "sprott_k",
    "shimizu",
    "rucklidge",
    "vanderpol_forced",
    "duffing_forced",
    "brusselator_forced",
)
EXTENDED_VAL_ODE_FAMILIES: tuple[str, ...] = (
    # Legacy 2
    "rossler",
    "sir_epidemic",
    # New 3
    "genesio",
    "halvorsen",
    "fitzhugh_forced",
)
EXTENDED_TEST_ODE_FAMILIES: tuple[str, ...] = (
    # Legacy 2
    "mackey_glass",
    "hydro_reservoir",
    # New 2
    "aizawa",
    "dadras",
)
EXTENDED_ODE_FAMILIES: tuple[str, ...] = (
    *EXTENDED_TRAIN_ODE_FAMILIES,
    *EXTENDED_VAL_ODE_FAMILIES,
    *EXTENDED_TEST_ODE_FAMILIES,
)
SPLIT_EXTENDED_ODE_FAMILIES: dict[str, tuple[str, ...]] = {
    "train": EXTENDED_TRAIN_ODE_FAMILIES,
    "val": EXTENDED_VAL_ODE_FAMILIES,
    "test": EXTENDED_TEST_ODE_FAMILIES,
}

ODE_SYSTEM_SPECS: dict[str, ODESystemSpec] = {
    # --- Train (21) ---
    "lorenz": ODESystemSpec(
        name="lorenz",
        default_split="train",
        equivalence_class="lorenz",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.01,
        substeps=2,
        init_center=(0.0, 1.0, 25.0),
        init_scale=3.0,
        param_jitter_std=0.05,
        max_abs=120.0,
        monomial_eqs=(
            ((-10.0, (_X,)), (10.0, (_Y,))),
            ((28.0, (_X,)), (-1.0, (_X, _Z)), (-1.0, (_Y,))),
            ((1.0, (_X, _Y)), (-8.0 / 3.0, (_Z,))),
        ),
    ),
    "chen": ODESystemSpec(
        name="chen",
        default_split="train",
        equivalence_class="chen",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.0025,
        substeps=4,
        init_center=(1.0, 0.0, 10.0),
        init_scale=1.0,
        param_jitter_std=0.04,
        max_abs=120.0,
        monomial_eqs=(
            ((-35.0, (_X,)), (35.0, (_Y,))),
            ((-7.0, (_X,)), (-1.0, (_X, _Z)), (28.0, (_Y,))),
            ((1.0, (_X, _Y)), (-3.0, (_Z,))),
        ),
    ),
    "thomas": ODESystemSpec(
        name="thomas",
        default_split="train",
        equivalence_class="thomas",
        phys_dims=3,
        is_polynomial=False,
        is_forced=False,
        dt=0.08,
        substeps=2,
        init_center=(0.0, 0.0, 0.0),
        init_scale=1.2,
        param_jitter_std=0.0,
    ),
    "van_der_pol": ODESystemSpec(
        name="van_der_pol",
        default_split="train",
        equivalence_class="van_der_pol",
        phys_dims=2,
        is_polynomial=True,
        is_forced=False,
        dt=0.05,
        substeps=2,
        init_center=(0.0, 0.0),
        init_scale=1.2,
        param_jitter_std=0.05,
        max_abs=30.0,
        monomial_eqs=(
            ((1.0, (_Y,)),),
            ((2.0, (_Y,)), (-2.0, (_X, _X, _Y)), (-1.0, (_X,))),
        ),
    ),
    "lotka_volterra": ODESystemSpec(
        name="lotka_volterra",
        default_split="train",
        equivalence_class="lotka_volterra",
        phys_dims=2,
        is_polynomial=False,
        is_forced=False,
        dt=0.03,
        substeps=2,
        init_center=(0.0, 0.0),
        init_scale=0.4,
        param_jitter_std=0.0,
    ),
    "thermal_rc": ODESystemSpec(
        name="thermal_rc",
        default_split="train",
        equivalence_class="thermal_rc",
        phys_dims=2,
        is_polynomial=False,
        is_forced=False,
        dt=0.1,
        substeps=1,
        init_center=(0.0, 0.0),
        init_scale=0.5,
        param_jitter_std=0.0,
    ),
    "lu": ODESystemSpec(
        name="lu",
        default_split="train",
        equivalence_class="lu",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.0025,
        substeps=4,
        init_center=(1.0, 1.0, 15.0),
        init_scale=2.0,
        param_jitter_std=0.04,
        max_abs=120.0,
        monomial_eqs=(
            ((-36.0, (_X,)), (36.0, (_Y,))),
            ((-1.0, (_X, _Z)), (20.0, (_Y,))),
            ((1.0, (_X, _Y)), (-3.0, (_Z,))),
        ),
    ),
    "sprott_a": ODESystemSpec(
        name="sprott_a",
        default_split="train",
        equivalence_class="sprott_a",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.05,
        substeps=2,
        init_center=(0.0, 5.0, 0.0),
        init_scale=0.4,
        param_jitter_std=0.03,
        max_abs=30.0,
        monomial_eqs=(
            ((1.0, (_Y,)),),
            ((-1.0, (_X,)), (1.0, (_Y, _Z))),
            ((1.0, ()), (-1.0, (_Y, _Y))),
        ),
    ),
    "sprott_b": ODESystemSpec(
        name="sprott_b",
        default_split="train",
        equivalence_class="sprott_b",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.05,
        substeps=2,
        init_center=(0.4, 0.3, 0.1),
        init_scale=0.35,
        param_jitter_std=0.03,
        max_abs=30.0,
        monomial_eqs=(
            ((1.0, (_Y, _Z)),),
            ((1.0, (_X,)), (-1.0, (_Y,))),
            ((1.0, ()), (-1.0, (_X, _Y))),
        ),
    ),
    "sprott_c": ODESystemSpec(
        name="sprott_c",
        default_split="train",
        equivalence_class="sprott_c",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.05,
        substeps=2,
        init_center=(0.4, 0.3, 0.1),
        init_scale=0.35,
        param_jitter_std=0.03,
        max_abs=30.0,
        monomial_eqs=(
            ((1.0, (_Y, _Z)),),
            ((1.0, (_X,)), (-1.0, (_Y,))),
            ((1.0, ()), (-1.0, (_X, _X))),
        ),
    ),
    "sprott_e": ODESystemSpec(
        name="sprott_e",
        default_split="train",
        equivalence_class="sprott_e",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.05,
        substeps=2,
        init_center=(0.5, 0.5, 0.5),
        init_scale=0.25,
        param_jitter_std=0.03,
        max_abs=25.0,
        monomial_eqs=(
            ((1.0, (_Y, _Z)),),
            ((1.0, (_X, _X)), (-1.0, (_Y,))),
            ((1.0, ()), (-4.0, (_X,))),
        ),
    ),
    "sprott_g": ODESystemSpec(
        name="sprott_g",
        default_split="train",
        equivalence_class="sprott_g",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.05,
        substeps=2,
        init_center=(0.5, 0.5, 0.5),
        init_scale=0.2,
        param_jitter_std=0.02,
        max_abs=20.0,
        monomial_eqs=(
            ((0.4, (_X,)), (1.0, (_Z,))),
            ((1.0, (_X, _Z)), (-1.0, (_Y,))),
            ((-1.0, (_X,)), (1.0, (_Y,))),
        ),
    ),
    "sprott_h": ODESystemSpec(
        name="sprott_h",
        default_split="train",
        equivalence_class="sprott_h",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.05,
        substeps=2,
        init_center=(0.5, 0.5, 0.5),
        init_scale=0.2,
        param_jitter_std=0.02,
        max_abs=20.0,
        monomial_eqs=(
            ((-1.0, (_Y,)), (1.0, (_Z, _Z))),
            ((1.0, (_X,)), (0.5, (_Y,))),
            ((1.0, (_X,)), (-1.0, (_Z,))),
        ),
    ),
    "sprott_j": ODESystemSpec(
        name="sprott_j",
        default_split="train",
        equivalence_class="sprott_j_n",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.04,
        substeps=2,
        init_center=(0.5, 0.5, 0.5),
        init_scale=0.25,
        param_jitter_std=0.03,
        max_abs=25.0,
        monomial_eqs=(
            ((2.0, (_Z,)),),
            ((-2.0, (_Y,)), (1.0, (_Z,))),
            ((-1.0, (_X,)), (1.0, (_Y,)), (1.0, (_Y, _Y))),
        ),
    ),
    "sprott_n": ODESystemSpec(
        name="sprott_n",
        default_split="train",
        equivalence_class="sprott_j_n",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.04,
        substeps=2,
        init_center=(0.5, 0.5, 0.5),
        init_scale=0.25,
        param_jitter_std=0.03,
        max_abs=25.0,
        monomial_eqs=(
            ((-2.0, (_Y,)),),
            ((1.0, (_X,)), (1.0, (_Z, _Z))),
            ((1.0, ()), (1.0, (_Y,)), (-2.0, (_Z,))),
        ),
    ),
    "sprott_k": ODESystemSpec(
        name="sprott_k",
        default_split="train",
        equivalence_class="sprott_k",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.05,
        substeps=2,
        init_center=(0.5, 0.5, 0.5),
        init_scale=0.25,
        param_jitter_std=0.03,
        max_abs=25.0,
        monomial_eqs=(
            ((1.0, (_X, _Y)), (-1.0, (_Z,))),
            ((1.0, (_X,)), (-1.0, (_Y,))),
            ((1.0, (_X,)), (0.3, (_Z,))),
        ),
    ),
    "shimizu": ODESystemSpec(
        name="shimizu",
        default_split="train",
        equivalence_class="shimizu_rucklidge",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.05,
        substeps=2,
        init_center=(0.1, 0.0, 0.0),
        init_scale=0.25,
        param_jitter_std=0.03,
        max_abs=25.0,
        monomial_eqs=(
            ((1.0, (_Y,)),),
            ((1.0, (_X,)), (-0.75, (_Y,)), (-1.0, (_X, _Z))),
            ((-0.45, (_Z,)), (1.0, (_X, _X))),
        ),
    ),
    "rucklidge": ODESystemSpec(
        name="rucklidge",
        default_split="train",
        equivalence_class="shimizu_rucklidge",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.03,
        substeps=2,
        init_center=(1.0, 0.0, 4.5),
        init_scale=0.6,
        param_jitter_std=0.03,
        max_abs=60.0,
        monomial_eqs=(
            ((-2.0, (_X,)), (6.7, (_Y,)), (-1.0, (_Y, _Z))),
            ((1.0, (_X,)),),
            ((-1.0, (_Z,)), (1.0, (_Y, _Y))),
        ),
    ),
    "vanderpol_forced": ODESystemSpec(
        name="vanderpol_forced",
        default_split="train",
        equivalence_class="van_der_pol",
        phys_dims=2,
        is_polynomial=True,
        is_forced=True,
        dt=0.04,
        substeps=2,
        init_center=(1.0, 0.0),
        init_scale=0.4,
        param_jitter_std=0.05,
        max_abs=30.0,
        forcing_omega=1.1,
        monomial_eqs=(
            ((1.0, (_Y,)),),
            ((2.0, (_Y,)), (-2.0, (_X, _X, _Y)), (-1.0, (_X,)), (1.0, (_U,))),
        ),
    ),
    "duffing_forced": ODESystemSpec(
        name="duffing_forced",
        default_split="train",
        equivalence_class="duffing",
        phys_dims=2,
        is_polynomial=True,
        is_forced=True,
        dt=0.04,
        substeps=2,
        init_center=(1.0, 0.0),
        init_scale=0.4,
        param_jitter_std=0.05,
        max_abs=30.0,
        forcing_omega=1.2,
        monomial_eqs=(
            ((1.0, (_Y,)),),
            ((-0.3, (_Y,)), (1.0, (_X,)), (-1.0, (_X, _X, _X)), (0.5, (_U,))),
        ),
    ),
    "brusselator_forced": ODESystemSpec(
        name="brusselator_forced",
        default_split="train",
        equivalence_class="brusselator",
        phys_dims=2,
        is_polynomial=True,
        is_forced=True,
        dt=0.04,
        substeps=2,
        init_center=(1.0, 1.0),
        init_scale=0.2,
        param_jitter_std=0.03,
        max_abs=25.0,
        forcing_omega=0.81,
        monomial_eqs=(
            ((0.4, ()), (-2.2, (_X,)), (1.0, (_X, _X, _Y)), (0.05, (_U,))),
            ((1.2, (_X,)), (-1.0, (_X, _X, _Y))),
        ),
    ),
    # --- Val (5) ---
    "rossler": ODESystemSpec(
        name="rossler",
        default_split="val",
        equivalence_class="rossler",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.05,
        substeps=2,
        init_center=(0.0, 0.0, 0.5),
        init_scale=1.2,
        param_jitter_std=0.04,
        max_abs=80.0,
        monomial_eqs=(
            ((-1.0, (_Y,)), (-1.0, (_Z,))),
            ((1.0, (_X,)), (0.2, (_Y,))),
            ((0.2, ()), (1.0, (_X, _Z)), (-5.7, (_Z,))),
        ),
    ),
    "sir_epidemic": ODESystemSpec(
        name="sir_epidemic",
        default_split="val",
        equivalence_class="sir_epidemic",
        phys_dims=3,
        is_polynomial=False,
        is_forced=False,
        dt=0.08,
        substeps=2,
        init_center=(0.33, 0.33, 0.34),
        init_scale=0.1,
        param_jitter_std=0.0,
    ),
    "genesio": ODESystemSpec(
        name="genesio",
        default_split="val",
        equivalence_class="quadratic_jerk",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.05,
        substeps=2,
        init_center=(0.1, 0.1, 0.1),
        init_scale=0.08,
        param_jitter_std=0.02,
        max_abs=15.0,
        monomial_eqs=(
            ((1.0, (_Y,)),),
            ((1.0, (_Z,)),),
            ((-1.0, (_X,)), (-1.1, (_Y,)), (-0.44, (_Z,)), (1.0, (_X, _X))),
        ),
    ),
    "halvorsen": ODESystemSpec(
        name="halvorsen",
        default_split="val",
        equivalence_class="halvorsen",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.01,
        substeps=4,
        init_center=(-1.0, 0.0, 0.0),
        init_scale=0.6,
        param_jitter_std=0.03,
        max_abs=60.0,
        monomial_eqs=(
            ((-1.89, (_X,)), (-4.0, (_Y,)), (-4.0, (_Z,)), (-1.0, (_Y, _Y))),
            ((-1.89, (_Y,)), (-4.0, (_Z,)), (-4.0, (_X,)), (-1.0, (_Z, _Z))),
            ((-1.89, (_Z,)), (-4.0, (_X,)), (-4.0, (_Y,)), (-1.0, (_X, _X))),
        ),
    ),
    "fitzhugh_forced": ODESystemSpec(
        name="fitzhugh_forced",
        default_split="val",
        equivalence_class="fitzhugh_nagumo",
        phys_dims=2,
        is_polynomial=True,
        is_forced=True,
        dt=0.08,
        substeps=2,
        init_center=(0.0, 0.0),
        init_scale=0.35,
        param_jitter_std=0.04,
        max_abs=20.0,
        forcing_omega=0.2,
        monomial_eqs=(
            ((1.0, (_X,)), (-1.0 / 3.0, (_X, _X, _X)), (-1.0, (_Y,)), (0.5, ()), (0.3, (_U,))),
            ((0.056, ()), (0.08, (_X,)), (-0.064, (_Y,))),
        ),
    ),
    # --- Test (4) ---
    "mackey_glass": ODESystemSpec(
        name="mackey_glass",
        default_split="test",
        equivalence_class="mackey_glass",
        phys_dims=1,
        is_polynomial=False,
        is_forced=False,
        dt=1.0,
        substeps=1,
        init_center=(1.2,),
        init_scale=0.2,
        param_jitter_std=0.0,
    ),
    "hydro_reservoir": ODESystemSpec(
        name="hydro_reservoir",
        default_split="test",
        equivalence_class="hydro_reservoir",
        phys_dims=2,
        is_polynomial=False,
        is_forced=False,
        dt=0.1,
        substeps=2,
        init_center=(1.25, 1.25),
        init_scale=0.4,
        param_jitter_std=0.0,
    ),
    "aizawa": ODESystemSpec(
        name="aizawa",
        default_split="test",
        equivalence_class="aizawa",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.01,
        substeps=4,
        init_center=(0.1, 0.0, 0.0),
        init_scale=0.08,
        param_jitter_std=0.02,
        max_abs=15.0,
        monomial_eqs=(
            ((1.0, (_X, _Z)), (-0.7, (_X,)), (-3.5, (_Y,))),
            ((3.5, (_X,)), (1.0, (_Y, _Z)), (-0.7, (_Y,))),
            (
                (0.6, ()),
                (0.95, (_Z,)),
                (-1.0 / 3.0, (_Z, _Z, _Z)),
                (-1.0, (_X, _X)),
                (-1.0, (_Y, _Y)),
                (-0.25, (_X, _X, _Z)),
                (-0.25, (_Y, _Y, _Z)),
            ),
        ),
    ),
    "dadras": ODESystemSpec(
        name="dadras",
        default_split="test",
        equivalence_class="dadras",
        phys_dims=3,
        is_polynomial=True,
        is_forced=False,
        dt=0.01,
        substeps=4,
        init_center=(1.0, 1.0, 0.0),
        init_scale=0.4,
        param_jitter_std=0.03,
        max_abs=60.0,
        monomial_eqs=(
            ((1.0, (_Y,)), (-3.0, (_X,)), (2.7, (_Y, _Z))),
            ((1.7, (_Y,)), (-1.0, (_X, _Z)), (1.0, (_Z,))),
            ((2.0, (_X, _Y)), (-9.0, (_Z,))),
        ),
    ),
}

_ODE_SYSTEM_DIMS: dict[str, int] = {name: spec.phys_dims for name, spec in ODE_SYSTEM_SPECS.items()}


def _monomial_feature_index(mono: tuple[int, ...]) -> int:
    ordered = sorted(mono)
    if not ordered:
        return 0
    if len(ordered) == 1:
        return 1 + ordered[0]
    if len(ordered) == 2:
        return 7 + _DIM * ordered[0] + ordered[1]
    if len(ordered) == 3:
        return 43 + _DIM * _DIM * ordered[0] + _DIM * ordered[1] + ordered[2]
    raise ValueError(f"Unsupported monomial degree {len(ordered)} (max 3).")


def _compile_monomial_template(
    spec: ODESystemSpec,
    *,
    shift: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compile a system's polynomial equations into padded ``[DIM, K_MAX]`` tensors.

    Returns:
        ``(feat_idx [DIM, K_MAX] int64, coef_val [DIM, K_MAX] float64, jitter_mask [DIM, K_MAX] bool)``.
    """
    feat_idx = torch.zeros((_DIM, _K_MAX), dtype=torch.int64)
    coef_val = torch.zeros((_DIM, _K_MAX), dtype=torch.float64)
    jitter_mask = torch.zeros((_DIM, _K_MAX), dtype=torch.bool)
    for eq_i, terms in enumerate(spec.monomial_eqs):
        row = eq_i + shift
        if len(terms) > _K_MAX:
            raise ValueError(
                f"ODE family {spec.name!r} equation {eq_i} has {len(terms)} terms > _K_MAX={_K_MAX}."
            )
        for slot, (coef, mono) in enumerate(terms):
            shifted_mono = tuple(
                idx if (spec.is_forced and idx in (_U, _V)) else idx + shift
                for idx in mono
            )
            feat_idx[row, slot] = _monomial_feature_index(shifted_mono)
            coef_val[row, slot] = float(coef)
            jitter_mask[row, slot] = True
    if spec.is_forced:
        # Harmonic clock (U, V) at dims (3, 4); un-jittered and renormalized per substep.
        feat_idx[_U, 0] = _monomial_feature_index((_V,))
        coef_val[_U, 0] = float(spec.forcing_omega)
        feat_idx[_V, 0] = _monomial_feature_index((_U,))
        coef_val[_V, 0] = -float(spec.forcing_omega)
    return feat_idx, coef_val, jitter_mask


def _sparse_monomial_rhs(
    state: torch.Tensor,  # [B, 6] float64
    feat_idx: torch.Tensor,  # [B, 6, K_MAX] int64
    coef_val: torch.Tensor,  # [B, 6, K_MAX] float64
    ones: torch.Tensor,  # [B, 1] float64
) -> torch.Tensor:
    """Evaluate sparse polynomial RHS with deterministic fixed-order gather+sum (no scatter_add_)."""
    batch_size = int(state.shape[0])
    x2 = (state[:, :, None] * state[:, None, :]).reshape(batch_size, 36)
    x3 = (x2[:, :, None] * state[:, None, :]).reshape(batch_size, 216)
    features = torch.cat([ones, state, x2, x3], dim=1)  # [B, 259]
    gathered = features.gather(1, feat_idx.reshape(batch_size, -1)).reshape(
        batch_size, _DIM, _K_MAX
    )
    return (gathered * coef_val).sum(dim=-1)  # [B, 6]


def _simulate_sparse_monomial_batch(
    primary_spec: ODESystemSpec,
    *,
    partner_spec: ODESystemSpec | None,
    slot_seeds: Sequence[int],
    total_len: int,
    burn_in: int,
    device: torch.device,
    couple_scale: float = 1.0,
) -> torch.Tensor:
    """Simulate a batch of autonomous/forced/skew polynomial systems in ``float64`` RK4.

    Returns:
        ``[B, out_dims, total_len]`` float64 where ``out_dims`` is ``phys_dims`` for
        single systems and ``partner.phys_dims + primary.phys_dims`` (response
        first, then driver) for skew-product pairs. Never exposes padded slots
        or harmonic clock coordinates ``(U, V)``.
    """
    batch_size = len(slot_seeds)
    if batch_size == 0:
        out_d = primary_spec.phys_dims + (partner_spec.phys_dims if partner_spec else 0)
        return torch.empty((0, out_d, total_len), dtype=torch.float64, device=device)

    drv_feat, drv_coef, drv_jmask = _compile_monomial_template(primary_spec, shift=0)
    base_feat = drv_feat.unsqueeze(0).expand(batch_size, -1, -1).clone()  # [B, 6, K_MAX]
    base_coef = drv_coef.unsqueeze(0).expand(batch_size, -1, -1).clone()  # [B, 6, K_MAX]
    base_jmask = drv_jmask.unsqueeze(0).expand(batch_size, -1, -1).clone()  # [B, 6, K_MAX]

    is_skew = partner_spec is not None
    if is_skew:
        assert partner_spec is not None
        if primary_spec.is_forced or partner_spec.is_forced:
            raise ValueError("Skew-product coupling forbids harmonically forced systems.")
        if not primary_spec.is_polynomial or not partner_spec.is_polynomial:
            raise ValueError("Skew-product coupling requires autonomous polynomial systems.")
        if primary_spec.phys_dims > 3 or partner_spec.phys_dims > 3:
            raise ValueError("Skew-product coupling requires phys_dims <= 3 on both sides.")
        rsp_feat, rsp_coef, rsp_jmask = _compile_monomial_template(partner_spec, shift=3)
        base_feat[:, 3:, :] = rsp_feat[3:, :].unsqueeze(0)
        base_coef[:, 3:, :] = rsp_coef[3:, :].unsqueeze(0)
        base_jmask[:, 3:, :] = rsp_jmask[3:, :].unsqueeze(0)
        # Find first empty slot on response coordinate 3 for kappa * X coupling.
        free_slots = (rsp_coef[3] == 0.0).nonzero(as_tuple=False)
        if int(free_slots.numel()) == 0:
            raise ValueError(
                f"Response family {partner_spec.name!r} has no free monomial slot for skew coupling."
            )
        couple_slot = int(free_slots[0].item())
        base_feat[:, 3, couple_slot] = _monomial_feature_index((_X,))
        dt = min(primary_spec.dt, partner_spec.dt)
        substeps = max(primary_spec.substeps, partner_spec.substeps)
    else:
        couple_slot = -1
        dt = primary_spec.dt
        substeps = primary_spec.substeps

    # Row-independent CPU parameter & initial-state sampling so retries never shift other rows.
    init_state_cpu = torch.zeros((batch_size, _DIM), dtype=torch.float64)
    coef_cpu = base_coef.clone()
    for row_i, seed_val in enumerate(slot_seeds):
        gen = torch.Generator(device="cpu").manual_seed(int(seed_val))
        jitter_drv = torch.exp(
            primary_spec.param_jitter_std
            * torch.randn((_DIM, _K_MAX), generator=gen, dtype=torch.float64)
        )
        if is_skew:
            assert partner_spec is not None
            jitter_rsp = torch.exp(
                partner_spec.param_jitter_std
                * torch.randn((_DIM, _K_MAX), generator=gen, dtype=torch.float64)
            )
            jitter = torch.cat([jitter_drv[:3], jitter_rsp[3:]], dim=0)
        else:
            jitter = jitter_drv
        coef_cpu[row_i] = torch.where(base_jmask[row_i], coef_cpu[row_i] * jitter, coef_cpu[row_i])

        # Driver initial state.
        drv_c = torch.tensor(primary_spec.init_center, dtype=torch.float64)
        drv_s = primary_spec.init_scale
        init_state_cpu[row_i, : primary_spec.phys_dims] = drv_c + drv_s * torch.randn(
            (primary_spec.phys_dims,), generator=gen, dtype=torch.float64
        )
        if primary_spec.is_forced:
            phase = float(torch.rand((), generator=gen, dtype=torch.float64).item()) * 2.0 * math.pi
            init_state_cpu[row_i, _U] = math.cos(phase)
            init_state_cpu[row_i, _V] = -math.sin(phase)
        elif is_skew:
            assert partner_spec is not None
            rate = math.exp(
                math.log(0.6)
                + (math.log(1.5) - math.log(0.6))
                * float(torch.rand((), generator=gen, dtype=torch.float64).item())
            )
            # Attenuate coupling deterministically on retry attempts so sensitive pairs
            # (e.g. rossler -> genesio) remain inside the response basin.
            kappa = couple_scale * (
                0.03 + 0.12 * float(torch.rand((), generator=gen, dtype=torch.float64).item())
            )
            coef_cpu[row_i, 3:, :] *= rate
            coef_cpu[row_i, 3, couple_slot] = kappa
            rsp_c = torch.tensor(partner_spec.init_center, dtype=torch.float64)
            rsp_s = partner_spec.init_scale
            init_state_cpu[row_i, 3 : 3 + partner_spec.phys_dims] = rsp_c + rsp_s * torch.randn(
                (partner_spec.phys_dims,), generator=gen, dtype=torch.float64
            )

    state = init_state_cpu.to(device=device)  # [B, 6]
    feat_idx = base_feat.to(device=device)  # [B, 6, K_MAX]
    coef_val = coef_cpu.to(device=device)  # [B, 6, K_MAX]
    ones = torch.ones((batch_size, 1), dtype=torch.float64, device=device)  # [B, 1]

    sub_dt = dt / float(substeps)
    half_dt = 0.5 * sub_dt
    sixth_dt = sub_dt / 6.0
    steps = burn_in + total_len
    records: list[torch.Tensor] = []

    if is_skew:
        assert partner_spec is not None
        obs_cols = [
            *range(3, 3 + partner_spec.phys_dims),
            *range(0, primary_spec.phys_dims),
        ]
    else:
        obs_cols = list(range(0, primary_spec.phys_dims))

    for step_idx in range(steps):
        for _ in range(substeps):
            k1 = _sparse_monomial_rhs(state, feat_idx, coef_val, ones)
            k2 = _sparse_monomial_rhs(state + half_dt * k1, feat_idx, coef_val, ones)
            k3 = _sparse_monomial_rhs(state + half_dt * k2, feat_idx, coef_val, ones)
            k4 = _sparse_monomial_rhs(state + sub_dt * k3, feat_idx, coef_val, ones)
            state = state + sixth_dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if primary_spec.is_forced:
                # Keep harmonic clock (U, V) strictly on unit circle under finite-step RK4.
                uv = state[:, _U : _V + 1]
                uv_norm = uv.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                state = torch.cat([state[:, :_U], uv / uv_norm, state[:, _V + 1 :]], dim=-1)
        if step_idx >= burn_in:
            records.append(state[:, obs_cols])

    return torch.stack(records, dim=-1)  # [B, out_dims, total_len]


def _rand_uniform(
    shape: tuple[int, ...],
    low: float,
    high: float,
    *,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    return low + (high - low) * torch.rand(shape, generator=rng, device=device, dtype=torch.float64)


def _rk4_step(
    state: torch.Tensor,
    rhs: Callable[[torch.Tensor, float], torch.Tensor],
    t_val: float,
    dt: float,
) -> torch.Tensor:
    k1 = rhs(state, t_val)
    k2 = rhs(state + 0.5 * dt * k1, t_val + 0.5 * dt)
    k3 = rhs(state + 0.5 * dt * k2, t_val + 0.5 * dt)
    k4 = rhs(state + dt * k3, t_val + dt)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _simulate_ode_family(
    family: str,
    batch_size: int,
    total_len: int,
    *,
    burn_in: int,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Legacy simulator preserving exact RNG stream and dynamics for the 10 default families."""
    steps = burn_in + total_len
    if family == "lorenz":
        dt = 0.01
        sigma = _rand_uniform((batch_size,), 8.5, 11.5, rng=rng, device=device)
        rho = _rand_uniform((batch_size,), 24.0, 32.0, rng=rng, device=device)
        beta = _rand_uniform((batch_size,), 2.2, 3.1, rng=rng, device=device)
        state = torch.randn((batch_size, 3), generator=rng, device=device, dtype=torch.float64) * 3.0
        state[:, 2] = state[:, 2].abs() + 18.0

        def rhs(y: torch.Tensor, _t: float) -> torch.Tensor:
            x, yy, z = y[:, 0], y[:, 1], y[:, 2]
            return torch.stack(
                [sigma * (yy - x), x * (rho - z) - yy, x * yy - beta * z], dim=-1
            )

        substeps = 2
    elif family == "rossler":
        dt = 0.05
        a = _rand_uniform((batch_size,), 0.16, 0.24, rng=rng, device=device)
        b = _rand_uniform((batch_size,), 0.16, 0.24, rng=rng, device=device)
        c = _rand_uniform((batch_size,), 4.8, 6.2, rng=rng, device=device)
        state = torch.randn((batch_size, 3), generator=rng, device=device, dtype=torch.float64) * 1.5
        state[:, 2] = state[:, 2].abs() + 0.5

        def rhs(y: torch.Tensor, _t: float) -> torch.Tensor:
            x, yy, z = y[:, 0], y[:, 1], y[:, 2]
            return torch.stack([-yy - z, x + a * yy, b + z * (x - c)], dim=-1)

        substeps = 2
    elif family == "chen":
        dt = 0.0025
        a = _rand_uniform((batch_size,), 32.0, 38.0, rng=rng, device=device)
        b = _rand_uniform((batch_size,), 2.5, 3.3, rng=rng, device=device)
        c = _rand_uniform((batch_size,), 26.0, 30.0, rng=rng, device=device)
        state = torch.randn((batch_size, 3), generator=rng, device=device, dtype=torch.float64) * 1.0
        state[:, 0] += 1.0
        state[:, 2] += 10.0

        def rhs(y: torch.Tensor, _t: float) -> torch.Tensor:
            x, yy, z = y[:, 0], y[:, 1], y[:, 2]
            return torch.stack(
                [a * (yy - x), (c - a) * x - x * z + c * yy, x * yy - b * z], dim=-1
            )

        substeps = 4
    elif family == "thomas":
        dt = 0.08
        b = _rand_uniform((batch_size,), 0.17, 0.23, rng=rng, device=device)
        state = torch.randn((batch_size, 3), generator=rng, device=device, dtype=torch.float64) * 1.2

        def rhs(y: torch.Tensor, _t: float) -> torch.Tensor:
            x, yy, z = y[:, 0], y[:, 1], y[:, 2]
            return torch.stack(
                [torch.sin(yy) - b * x, torch.sin(z) - b * yy, torch.sin(x) - b * z], dim=-1
            )

        substeps = 2
    elif family == "van_der_pol":
        dt = 0.05
        mu = _rand_uniform((batch_size,), 0.8, 3.5, rng=rng, device=device)
        state = torch.randn((batch_size, 2), generator=rng, device=device, dtype=torch.float64) * 1.5

        def rhs(y: torch.Tensor, _t: float) -> torch.Tensor:
            x, v = y[:, 0], y[:, 1]
            return torch.stack([v, mu * (1.0 - x * x) * v - x], dim=-1)

        substeps = 2
    elif family == "lotka_volterra":
        dt = 0.03
        alpha = _rand_uniform((batch_size,), 0.8, 1.4, rng=rng, device=device)
        beta = _rand_uniform((batch_size,), 0.4, 0.9, rng=rng, device=device)
        gamma = _rand_uniform((batch_size,), 0.7, 1.3, rng=rng, device=device)
        delta = _rand_uniform((batch_size,), 0.3, 0.8, rng=rng, device=device)
        # Integrate in log-coordinates (u = log x, v = log y) so populations stay strictly > 0.
        state = torch.randn((batch_size, 2), generator=rng, device=device, dtype=torch.float64) * 0.4

        def rhs(y: torch.Tensor, _t: float) -> torch.Tensor:
            x = torch.exp(y[:, 0].clamp(-8.0, 8.0))
            pred = torch.exp(y[:, 1].clamp(-8.0, 8.0))
            return torch.stack([alpha - beta * pred, delta * x - gamma], dim=-1)

        substeps = 2
    elif family == "sir_epidemic":
        dt = 0.08
        beta = _rand_uniform((batch_size,), 0.25, 0.65, rng=rng, device=device)
        gamma = _rand_uniform((batch_size,), 0.08, 0.22, rng=rng, device=device)
        mu = _rand_uniform((batch_size,), 0.01, 0.04, rng=rng, device=device)
        omega = _rand_uniform((batch_size,), 0.03, 0.09, rng=rng, device=device)
        phase = _rand_uniform((batch_size,), 0.0, 2.0 * math.pi, rng=rng, device=device)
        raw = torch.rand((batch_size, 3), generator=rng, device=device, dtype=torch.float64) + 0.1
        state = raw / raw.sum(dim=-1, keepdim=True)

        def rhs(y: torch.Tensor, t_val: float) -> torch.Tensor:
            s_c, i_c, r_c = y[:, 0].clamp(0.0, 1.5), y[:, 1].clamp(0.0, 1.5), y[:, 2].clamp(0.0, 1.5)
            beta_t = beta * (1.0 + 0.35 * torch.sin(omega * t_val + phase))
            inf = beta_t * s_c * i_c
            return torch.stack(
                [
                    mu * (1.0 - s_c) + 0.02 * r_c - inf,
                    inf - (gamma + mu) * i_c,
                    gamma * i_c - (mu + 0.02) * r_c,
                ],
                dim=-1,
            )

        substeps = 2
    elif family == "thermal_rc":
        dt = 0.1
        inv_c1 = _rand_uniform((batch_size,), 0.08, 0.28, rng=rng, device=device)
        inv_c2 = _rand_uniform((batch_size,), 0.03, 0.15, rng=rng, device=device)
        g12 = _rand_uniform((batch_size,), 0.2, 0.8, rng=rng, device=device)
        g1a = _rand_uniform((batch_size,), 0.15, 0.5, rng=rng, device=device)
        w1 = _rand_uniform((batch_size,), 0.05, 0.25, rng=rng, device=device)
        w2 = _rand_uniform((batch_size,), 0.15, 0.45, rng=rng, device=device)
        ph1 = _rand_uniform((batch_size,), 0.0, 2.0 * math.pi, rng=rng, device=device)
        ph2 = _rand_uniform((batch_size,), 0.0, 2.0 * math.pi, rng=rng, device=device)
        amp = _rand_uniform((batch_size,), 0.6, 1.6, rng=rng, device=device)
        state = torch.randn((batch_size, 2), generator=rng, device=device, dtype=torch.float64) * 0.5

        def rhs(y: torch.Tensor, t_val: float) -> torch.Tensor:
            t1, t2 = y[:, 0], y[:, 1]
            t_amb = amp * (torch.sin(w1 * t_val + ph1) + 0.4 * torch.cos(w2 * t_val + ph2))
            q_in = 0.6 * torch.sin(0.5 * w2 * t_val + ph1)
            return torch.stack(
                [
                    inv_c1 * (g1a * (t_amb - t1) + g12 * (t2 - t1) + q_in),
                    inv_c2 * (g12 * (t1 - t2)),
                ],
                dim=-1,
            )

        substeps = 1
    elif family == "hydro_reservoir":
        dt = 0.1
        k1 = _rand_uniform((batch_size,), 0.06, 0.22, rng=rng, device=device)
        k2 = _rand_uniform((batch_size,), 0.04, 0.16, rng=rng, device=device)
        w1 = _rand_uniform((batch_size,), 0.04, 0.2, rng=rng, device=device)
        w2 = _rand_uniform((batch_size,), 0.12, 0.35, rng=rng, device=device)
        ph1 = _rand_uniform((batch_size,), 0.0, 2.0 * math.pi, rng=rng, device=device)
        ph2 = _rand_uniform((batch_size,), 0.0, 2.0 * math.pi, rng=rng, device=device)
        state = torch.rand((batch_size, 2), generator=rng, device=device, dtype=torch.float64) * 1.5 + 0.5

        def rhs(y: torch.Tensor, t_val: float) -> torch.Tensor:
            s1, s2 = y[:, 0].clamp(min=0.05), y[:, 1].clamp(min=0.05)
            inflow = 0.55 + 0.35 * torch.sin(w1 * t_val + ph1) + 0.18 * torch.sin(w2 * t_val + ph2)
            out1 = k1 * s1.pow(1.5)
            out2 = k2 * s2
            return torch.stack([inflow - out1, out1 - out2], dim=-1)

        substeps = 2
    elif family == "mackey_glass":
        dt = 1.0
        tau = 17
        beta = _rand_uniform((batch_size,), 0.18, 0.24, rng=rng, device=device)
        gamma = _rand_uniform((batch_size,), 0.08, 0.12, rng=rng, device=device)
        exp_n = _rand_uniform((batch_size,), 8.5, 11.0, rng=rng, device=device)
        ring = (
            1.2 + 0.2 * torch.randn((batch_size, tau + 1), generator=rng, device=device, dtype=torch.float64)
        ).clamp(min=0.1)
        x = ring[:, -1].clone()
        records: list[torch.Tensor] = []
        head = 0
        for step_idx in range(steps):
            x_tau = ring[:, head]
            x_tau_next = ring[:, (head + 1) % (tau + 1)]
            x_tau_mid = 0.5 * (x_tau + x_tau_next)
            k1 = beta * x_tau / (1.0 + x_tau.clamp(min=0.0).pow(exp_n)) - gamma * x
            x2 = (x + 0.5 * dt * k1).clamp(min=0.0)
            k2 = beta * x_tau_mid / (1.0 + x_tau_mid.clamp(min=0.0).pow(exp_n)) - gamma * x2
            x3 = (x + 0.5 * dt * k2).clamp(min=0.0)
            k3 = beta * x_tau_mid / (1.0 + x_tau_mid.clamp(min=0.0).pow(exp_n)) - gamma * x3
            x4 = (x + dt * k3).clamp(min=0.0)
            k4 = beta * x_tau_next / (1.0 + x_tau_next.clamp(min=0.0).pow(exp_n)) - gamma * x4
            x = (x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).clamp(min=0.0, max=20.0)
            ring[:, head] = x
            head = (head + 1) % (tau + 1)
            if step_idx >= burn_in:
                records.append(x)
        return torch.stack(records, dim=-1)[:, None, :]  # [B, 1, total_len]
    else:
        raise ValueError(
            f"Unsupported ODE family {family!r}; allowed={SUPPORTED_ODE_FAMILIES}."
        )

    sub_dt = dt / float(substeps)
    t_val = 0.0
    out_list: list[torch.Tensor] = []
    for step_idx in range(steps):
        for _ in range(substeps):
            state = _rk4_step(state, rhs, t_val, sub_dt)
            t_val += sub_dt
        if step_idx >= burn_in:
            out_list.append(state)
    return torch.stack(out_list, dim=-1)  # [B, d_sys, total_len]


def _simulate_nonpoly_extended_batch(
    family: str,
    slot_seeds: Sequence[int],
    total_len: int,
    *,
    burn_in: int,
    device: torch.device,
) -> torch.Tensor:
    """Vectorized, row-independently seeded simulator for non-polynomial extended families.

    Draws each slot's parameters and initial state from its own CPU generator
    keyed by ``slot_seeds[i]`` so retries never perturb unrelated rows, while
    integrating the entire batch together on ``device`` in ``float64``.
    """
    steps = burn_in + total_len

    def _draw_row(fn: Callable[[torch.Generator], tuple[list[float], torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        params_rows: list[list[float]] = []
        state_rows: list[torch.Tensor] = []
        for s_val in slot_seeds:
            g = torch.Generator(device="cpu").manual_seed(int(s_val))
            p_row, st_row = fn(g)
            params_rows.append(p_row)
            state_rows.append(st_row)
        return (
            torch.tensor(params_rows, dtype=torch.float64, device=device),
            torch.stack(state_rows, dim=0).to(device=device, dtype=torch.float64),
        )

    def _u(g: torch.Generator, lo: float, hi: float) -> float:
        return lo + (hi - lo) * float(torch.rand((), generator=g, dtype=torch.float64).item())

    if family == "thomas":
        params, state = _draw_row(
            lambda g: ([_u(g, 0.17, 0.23)], torch.randn((3,), generator=g, dtype=torch.float64) * 1.2)
        )
        b = params[:, 0]
        dt, substeps = 0.08, 2

        def rhs(y: torch.Tensor, _t: float) -> torch.Tensor:
            return torch.stack(
                [torch.sin(y[:, 1]) - b * y[:, 0], torch.sin(y[:, 2]) - b * y[:, 1], torch.sin(y[:, 0]) - b * y[:, 2]],
                dim=-1,
            )
    elif family == "lotka_volterra":
        params, state = _draw_row(
            lambda g: (
                [_u(g, 0.8, 1.4), _u(g, 0.4, 0.9), _u(g, 0.7, 1.3), _u(g, 0.3, 0.8)],
                torch.randn((2,), generator=g, dtype=torch.float64) * 0.4,
            )
        )
        alpha, beta, gamma, delta = params[:, 0], params[:, 1], params[:, 2], params[:, 3]
        dt, substeps = 0.03, 2

        def rhs(y: torch.Tensor, _t: float) -> torch.Tensor:
            x = torch.exp(y[:, 0].clamp(-8.0, 8.0))
            pred = torch.exp(y[:, 1].clamp(-8.0, 8.0))
            return torch.stack([alpha - beta * pred, delta * x - gamma], dim=-1)
    elif family == "sir_epidemic":
        def _sir_init(g: torch.Generator) -> tuple[list[float], torch.Tensor]:
            p_row = [
                _u(g, 0.25, 0.65),
                _u(g, 0.08, 0.22),
                _u(g, 0.01, 0.04),
                _u(g, 0.03, 0.09),
                _u(g, 0.0, 2.0 * math.pi),
            ]
            raw = torch.rand((3,), generator=g, dtype=torch.float64) + 0.1
            return p_row, raw / raw.sum()

        params, state = _draw_row(_sir_init)
        beta, gamma, mu, omega, phase = (params[:, i] for i in range(5))
        dt, substeps = 0.08, 2

        def rhs(y: torch.Tensor, t_val: float) -> torch.Tensor:
            s_c, i_c, r_c = y[:, 0].clamp(0.0, 1.5), y[:, 1].clamp(0.0, 1.5), y[:, 2].clamp(0.0, 1.5)
            beta_t = beta * (1.0 + 0.35 * torch.sin(omega * t_val + phase))
            inf = beta_t * s_c * i_c
            return torch.stack(
                [mu * (1.0 - s_c) + 0.02 * r_c - inf, inf - (gamma + mu) * i_c, gamma * i_c - (mu + 0.02) * r_c],
                dim=-1,
            )
    elif family == "thermal_rc":
        params, state = _draw_row(
            lambda g: (
                [
                    _u(g, 0.08, 0.28),
                    _u(g, 0.03, 0.15),
                    _u(g, 0.2, 0.8),
                    _u(g, 0.15, 0.5),
                    _u(g, 0.05, 0.25),
                    _u(g, 0.15, 0.45),
                    _u(g, 0.0, 2.0 * math.pi),
                    _u(g, 0.0, 2.0 * math.pi),
                    _u(g, 0.6, 1.6),
                ],
                torch.randn((2,), generator=g, dtype=torch.float64) * 0.5,
            )
        )
        inv_c1, inv_c2, g12, g1a, w1, w2, ph1, ph2, amp = (params[:, i] for i in range(9))
        dt, substeps = 0.1, 1

        def rhs(y: torch.Tensor, t_val: float) -> torch.Tensor:
            t1, t2 = y[:, 0], y[:, 1]
            t_amb = amp * (torch.sin(w1 * t_val + ph1) + 0.4 * torch.cos(w2 * t_val + ph2))
            q_in = 0.6 * torch.sin(0.5 * w2 * t_val + ph1)
            return torch.stack(
                [inv_c1 * (g1a * (t_amb - t1) + g12 * (t2 - t1) + q_in), inv_c2 * (g12 * (t1 - t2))],
                dim=-1,
            )
    elif family == "hydro_reservoir":
        params, state = _draw_row(
            lambda g: (
                [
                    _u(g, 0.06, 0.22),
                    _u(g, 0.04, 0.16),
                    _u(g, 0.04, 0.2),
                    _u(g, 0.12, 0.35),
                    _u(g, 0.0, 2.0 * math.pi),
                    _u(g, 0.0, 2.0 * math.pi),
                ],
                torch.rand((2,), generator=g, dtype=torch.float64) * 1.5 + 0.5,
            )
        )
        k1, k2, w1, w2, ph1, ph2 = (params[:, i] for i in range(6))
        dt, substeps = 0.1, 2

        def rhs(y: torch.Tensor, t_val: float) -> torch.Tensor:
            s1, s2 = y[:, 0].clamp(min=0.05), y[:, 1].clamp(min=0.05)
            inflow = 0.55 + 0.35 * torch.sin(w1 * t_val + ph1) + 0.18 * torch.sin(w2 * t_val + ph2)
            out1 = k1 * s1.pow(1.5)
            out2 = k2 * s2
            return torch.stack([inflow - out1, out1 - out2], dim=-1)
    elif family == "mackey_glass":
        dt, tau = 1.0, 17
        params, ring = _draw_row(
            lambda g: (
                [_u(g, 0.18, 0.24), _u(g, 0.08, 0.12), _u(g, 8.5, 11.0)],
                (1.2 + 0.2 * torch.randn((tau + 1,), generator=g, dtype=torch.float64)).clamp(min=0.1),
            )
        )
        beta, gamma, exp_n = params[:, 0], params[:, 1], params[:, 2]
        x = ring[:, -1].clone()
        records: list[torch.Tensor] = []
        head = 0
        for step_idx in range(steps):
            x_tau = ring[:, head]
            x_tau_next = ring[:, (head + 1) % (tau + 1)]
            x_tau_mid = 0.5 * (x_tau + x_tau_next)
            k1 = beta * x_tau / (1.0 + x_tau.clamp(min=0.0).pow(exp_n)) - gamma * x
            x2 = (x + 0.5 * dt * k1).clamp(min=0.0)
            k2 = beta * x_tau_mid / (1.0 + x_tau_mid.clamp(min=0.0).pow(exp_n)) - gamma * x2
            x3 = (x + 0.5 * dt * k2).clamp(min=0.0)
            k3 = beta * x_tau_mid / (1.0 + x_tau_mid.clamp(min=0.0).pow(exp_n)) - gamma * x3
            x4 = (x + dt * k3).clamp(min=0.0)
            k4 = beta * x_tau_next / (1.0 + x_tau_next.clamp(min=0.0).pow(exp_n)) - gamma * x4
            x = (x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).clamp(min=0.0, max=20.0)
            ring[:, head] = x
            head = (head + 1) % (tau + 1)
            if step_idx >= burn_in:
                records.append(x)
        return torch.stack(records, dim=-1)[:, None, :]  # [B, 1, total_len]
    else:
        raise ValueError(f"Unsupported non-polynomial ODE family {family!r}.")

    sub_dt = dt / float(substeps)
    t_val = 0.0
    out_list: list[torch.Tensor] = []
    for step_idx in range(steps):
        for _ in range(substeps):
            state = _rk4_step(state, rhs, t_val, sub_dt)
            t_val += sub_dt
        if step_idx >= burn_in:
            out_list.append(state)
    return torch.stack(out_list, dim=-1)  # [B, d_sys, total_len]


def _simulate_group_with_retries(
    fam_name: str,
    *,
    need: int,
    channels: int,
    total_len: int,
    burn_in: int,
    skew_prob: float,
    eligible_skew_pool: tuple[str, ...],
    fam_to_id: dict[str, int],
    split_seed: int,
    device: torch.device,
    max_abs_bound: float,
    max_retries: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Deterministically simulate ``need`` valid rows for one family with per-group retries.

    Selects at most one skew partner per row (reused across independently
    initialized channel groups within that row) so ``skew_prob`` is strictly
    per-row and ``skew_partner_family_ids`` is complete for every channel count.

    Returns:
        ``(trajectories [need, C, T] float32, skew_partner_ids [need] int64,
           channel_family_ids [need, C] int64, num_skew_rows, num_diverged_retried)``.
    """
    from ..core.rng import rng_derive_seed

    spec = ODE_SYSTEM_SPECS[fam_name]
    primary_id = fam_to_id[fam_name]
    can_skew = (
        skew_prob > 0.0
        and spec.is_polynomial
        and not spec.is_forced
        and spec.phys_dims <= 3
        and bool(eligible_skew_pool)
    )

    out_rows = torch.zeros((need, channels, total_len), dtype=torch.float32)  # [need, C, T]
    partner_ids = torch.full((need,), -1, dtype=torch.int64)  # [need]
    channel_fam_ids = torch.full((need, channels), primary_id, dtype=torch.int64)  # [need, C]
    num_diverged = 0

    # One deterministic skew partner decision per row (reused across all groups in that row).
    pending: list[tuple[int, int, int, int, str | None]] = []
    for row_i in range(need):
        partner: str | None = None
        if can_skew:
            p_seed = rng_derive_seed(
                split_seed,
                _stable_str_seed_id("ode_skew_plan", fam_name, str(row_i)),
            )
            p_gen = torch.Generator(device="cpu").manual_seed(p_seed)
            if float(torch.rand((), generator=p_gen).item()) < skew_prob:
                p_idx = int(torch.randint(0, len(eligible_skew_pool), (1,), generator=p_gen).item())
                partner = eligible_skew_pool[p_idx]
                partner_ids[row_i] = fam_to_id[partner]
        partner_spec = ODE_SYSTEM_SPECS[partner] if partner is not None else None
        grp_dims = spec.phys_dims + (partner_spec.phys_dims if partner_spec is not None else 0)
        col = 0
        grp_idx = 0
        while col < channels:
            end = min(channels, col + grp_dims)
            if partner is not None and partner_spec is not None:
                rsp_end = min(end, col + partner_spec.phys_dims)
                channel_fam_ids[row_i, col:rsp_end] = fam_to_id[partner]
            pending.append((row_i, grp_idx, col, end, partner))
            col = end
            grp_idx += 1

    for attempt in range(max_retries + 1):
        if not pending:
            break
        couple_scale = 0.5 ** min(attempt, 6)
        by_partner: dict[str | None, list[tuple[int, int, int, int]]] = {}
        for row_i, grp_idx, col, end, partner in pending:
            by_partner.setdefault(partner, []).append((row_i, grp_idx, col, end))

        next_pending: list[tuple[int, int, int, int, str | None]] = []
        for partner, items in by_partner.items():
            slot_seeds = [
                rng_derive_seed(
                    split_seed,
                    _stable_str_seed_id(
                        "ode_group",
                        fam_name,
                        str(row_i),
                        str(grp_idx),
                        str(attempt),
                    ),
                )
                for row_i, grp_idx, _, _ in items
            ]
            partner_spec = ODE_SYSTEM_SPECS[partner] if partner is not None else None
            if spec.is_polynomial:
                traj_batch = _simulate_sparse_monomial_batch(
                    spec,
                    partner_spec=partner_spec,
                    slot_seeds=slot_seeds,
                    total_len=total_len,
                    burn_in=burn_in,
                    device=device,
                    couple_scale=couple_scale,
                )  # [B, out_dims, T] float64
            else:
                traj_batch = _simulate_nonpoly_extended_batch(
                    fam_name,
                    slot_seeds,
                    total_len,
                    burn_in=burn_in,
                    device=device,
                )  # [B, phys_dims, T] float64

            finite_ok = torch.isfinite(traj_batch).all(dim=(1, 2))
            if partner_spec is not None:
                rsp_lim = min(partner_spec.max_abs, max_abs_bound)
                drv_lim = min(spec.max_abs, max_abs_bound)
                rsp_d = partner_spec.phys_dims
                bound_ok = (
                    (traj_batch[:, :rsp_d, :].abs().amax(dim=(1, 2)) <= rsp_lim)
                    & (traj_batch[:, rsp_d:, :].abs().amax(dim=(1, 2)) <= drv_lim)
                )
            else:
                lim = min(spec.max_abs, max_abs_bound)
                bound_ok = traj_batch.abs().amax(dim=(1, 2)) <= lim
            safe_batch = torch.where(torch.isfinite(traj_batch), traj_batch, 0.0)
            std_ok = (
                (safe_batch.std(dim=-1).amin(dim=-1) > 1e-7)
                if total_len > 1
                else torch.ones((int(traj_batch.shape[0]),), dtype=torch.bool, device=device)
            )
            valid_mask = (finite_ok & bound_ok & std_ok).to(device="cpu").tolist()
            cpu_batch = traj_batch.to(device="cpu", dtype=torch.float32)

            for local_i, (row_i, grp_idx, col, end) in enumerate(items):
                if valid_mask[local_i]:
                    out_rows[row_i, col:end, :] = cpu_batch[local_i, : end - col, :]
                else:
                    num_diverged += 1
                    next_pending.append((row_i, grp_idx, col, end, partner))
        pending = next_pending

    if pending:
        raise RuntimeError(
            f"ODE family {fam_name!r} left {len(pending)} group(s) diverged or collapsed "
            f"after {max_retries + 1} attempts."
        )
    num_skew_rows = int((partner_ids >= 0).sum().item())
    return out_rows, partner_ids, channel_fam_ids, num_skew_rows, num_diverged


def _build_legacy_default_ode_bank(
    output_dir: str | Path,
    *,
    split: str,
    num_trajectories: int,
    channels: int,
    total_len: int,
    min_history_len: int,
    burn_in: int,
    fam_tuple: tuple[str, ...],
    disjoint_from_defaults: bool,
    master_seed: int,
    shard_size: int,
    target_device: torch.device,
    max_abs_bound: float,
    commit_sha: str,
    overwrite: bool,
) -> ShardManifest:
    """Bit-exact preserved legacy path for ``catalog='default', skew_prob=0.0``."""
    from ..core.rng import rng_derive_seed

    split_seed = rng_derive_seed(
        master_seed,
        _stable_str_seed_id("aiono.offline.ode_bank", split),
    )
    gen = torch.Generator(device=target_device).manual_seed(split_seed)
    all_traj: list[torch.Tensor] = []
    all_fam_ids: list[torch.Tensor] = []

    base_count = num_trajectories // len(fam_tuple)
    rem = num_trajectories % len(fam_tuple)

    for fam_idx, fam_name in enumerate(fam_tuple):
        need = base_count + (1 if fam_idx < rem else 0)
        if need == 0:
            continue
        sys_dim = _ODE_SYSTEM_DIMS[fam_name]
        groups = math.ceil(channels / sys_dim)
        collected: list[torch.Tensor] = []
        attempts = 0
        while sum(t.shape[0] for t in collected) < need and attempts < 8:
            attempts += 1
            remaining = need - sum(t.shape[0] for t in collected)
            draw_n = max(remaining, int(math.ceil(remaining * 1.25)))
            group_chunks: list[torch.Tensor] = []
            for _ in range(groups):
                traj = _simulate_ode_family(
                    fam_name,
                    draw_n,
                    total_len,
                    burn_in=burn_in,
                    rng=gen,
                    device=target_device,
                )  # [draw_n, sys_dim, total_len]
                group_chunks.append(traj)
            merged = torch.cat(group_chunks, dim=1)[:, :channels, :]  # [draw_n, C, total_len]
            finite_ok = torch.isfinite(merged).all(dim=(1, 2))
            bound_ok = merged.abs().amax(dim=(1, 2)) <= max_abs_bound
            valid = merged[finite_ok & bound_ok]
            if valid.shape[0] > 0:
                take = min(remaining, int(valid.shape[0]))
                collected.append(valid[:take].to(dtype=torch.float32, device="cpu"))
        fam_tensor = (
            torch.cat(collected, dim=0) if collected else torch.empty((0, channels, total_len))
        )
        if fam_tensor.shape[0] != need:
            raise RuntimeError(
                f"ODE family {fam_name!r} yielded {fam_tensor.shape[0]}/{need} finite bounded "
                f"trajectories after {attempts} attempts."
            )
        all_traj.append(fam_tensor)
        all_fam_ids.append(torch.full((need,), fam_idx, dtype=torch.int64))

    data = torch.cat(all_traj, dim=0).contiguous()  # [N, C, total_len]
    eq_ids = torch.cat(all_fam_ids, dim=0).contiguous()  # [N]
    parent_ids = torch.arange(num_trajectories, dtype=torch.int64)  # [N]

    extra: dict[str, Any] = {
        "builder": "ode",
        "split_seed": split_seed,
        "burn_in": burn_in,
        "max_abs_bound": max_abs_bound,
        "disjoint_equation_families": disjoint_from_defaults,
    }
    return write_shard_bank(
        output_dir,
        data=data,
        generator_name="aiono.offline.ode_bank",
        generator_version="0.2.0",
        commit_sha=commit_sha,
        master_seed=master_seed,
        split=split,
        min_history_len=min_history_len,
        equation_families=fam_tuple,
        equation_family_ids=eq_ids,
        parent_trajectory_ids=parent_ids,
        benchmark_tag=None,
        saw_text=False,
        has_oracle=False,
        shard_size=shard_size,
        extra=extra,
        overwrite=overwrite,
    )


def build_chaotic_ode_bank(
    output_dir: str | Path,
    *,
    split: str = "train",
    num_trajectories: int = 512,
    channels: int = 4,
    total_len: int = 576,
    min_history_len: int = 64,
    burn_in: int = 200,
    catalog: Literal["default", "extended"] = "default",
    skew_prob: float = 0.0,
    families: Sequence[str] | None = None,
    forbidden_families: Sequence[str] = (),
    allow_split_family_overlap: bool = False,
    master_seed: int = 42,
    shard_size: int = 256,
    device: str | torch.device = "cpu",
    max_abs_bound: float = 1e4,
    commit_sha: str = "unknown",
    overwrite: bool = False,
) -> ShardManifest:
    """Build a verified pure-PyTorch chaotic/physical ODE shard bank.

    Enforces strict equation-family AND ``equivalence_class`` disjointness
    across ``train`` / ``val`` / ``test`` plus unconditional
    ``forbidden_families`` rejection. ``catalog="default"`` with
    ``skew_prob=0.0`` preserves the original bit-exact legacy path and RNG
    stream; ``catalog="extended"`` runs the 30-family deterministic batched
    sparse-monomial ``fp64`` RK4 engine and seals
    ``meta/skew_partner_family_ids.bin``.
    """
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
    if catalog not in ("default", "extended"):
        raise ValueError(f"Unsupported catalog {catalog!r}; allowed=('default', 'extended').")
    if num_trajectories <= 0 or channels <= 0 or total_len <= 0 or burn_in < 0:
        raise ValueError("num_trajectories, channels, total_len must be > 0 and burn_in >= 0.")
    if not 0.0 <= skew_prob <= 1.0:
        raise ValueError(f"skew_prob must lie in [0.0, 1.0], got {skew_prob}.")

    split_pools = (
        SPLIT_DEFAULT_ODE_FAMILIES if catalog == "default" else SPLIT_EXTENDED_ODE_FAMILIES
    )
    allowed_pool = SUPPORTED_ODE_FAMILIES if catalog == "default" else EXTENDED_ODE_FAMILIES
    fam_tuple = tuple(split_pools[split]) if families is None else tuple(families)
    if not fam_tuple:
        raise ValueError("families must be non-empty.")
    unknown = [f for f in fam_tuple if f not in allowed_pool]
    if unknown:
        raise ValueError(
            f"Unsupported ODE families {unknown} for catalog={catalog!r}; allowed={allowed_pool}."
        )
    if (catalog == "extended" or skew_prob > 0.0) and len(set(fam_tuple)) != len(fam_tuple):
        raise ValueError(
            f"Duplicate ODE family names are not allowed for catalog={catalog!r}: {fam_tuple}."
        )

    # Unconditional forbidden_families check matching both exact names and equivalence classes.
    forbidden_set = set(forbidden_families)
    forbidden_classes = {
        ODE_SYSTEM_SPECS[f].equivalence_class for f in forbidden_set if f in ODE_SYSTEM_SPECS
    }
    direct_overlap = sorted(set(fam_tuple) & forbidden_set)
    class_overlap = sorted(
        f
        for f in fam_tuple
        if ODE_SYSTEM_SPECS[f].equivalence_class in forbidden_classes
    )
    if direct_overlap or class_overlap:
        bad = sorted(set(direct_overlap) | set(class_overlap))
        raise ValueError(
            f"ODE split isolation violation: families {bad} overlap forbidden_families."
        )

    # Cross-split default isolation check on both family names and equivalence classes.
    other_split_fams: set[str] = set()
    other_split_classes: set[str] = set()
    for other_split, other_fams in split_pools.items():
        if other_split != split:
            other_split_fams.update(other_fams)
            other_split_classes.update(
                ODE_SYSTEM_SPECS[f].equivalence_class for f in other_fams
            )
    default_overlap = sorted(
        f
        for f in fam_tuple
        if f in other_split_fams or ODE_SYSTEM_SPECS[f].equivalence_class in other_split_classes
    )
    if default_overlap and not allow_split_family_overlap:
        raise ValueError(
            f"ODE split isolation violation: families {default_overlap} belong to another "
            f"split's default pool (split={split!r}). Pass allow_split_family_overlap=True "
            "explicitly to override."
        )
    disjoint_from_defaults = not bool(default_overlap)
    target_device = torch.device(device)

    if catalog == "default" and skew_prob == 0.0:
        return _build_legacy_default_ode_bank(
            output_dir,
            split=split,
            num_trajectories=num_trajectories,
            channels=channels,
            total_len=total_len,
            min_history_len=min_history_len,
            burn_in=burn_in,
            fam_tuple=fam_tuple,
            disjoint_from_defaults=disjoint_from_defaults,
            master_seed=master_seed,
            shard_size=shard_size,
            target_device=target_device,
            max_abs_bound=max_abs_bound,
            commit_sha=commit_sha,
            overwrite=overwrite,
        )

    # Eligible skew-product autonomous polynomial pool drawn strictly from resolved fam_tuple.
    eligible_skew_pool = tuple(
        f
        for f in fam_tuple
        if ODE_SYSTEM_SPECS[f].is_polynomial
        and not ODE_SYSTEM_SPECS[f].is_forced
        and ODE_SYSTEM_SPECS[f].phys_dims <= 3
    )
    if skew_prob > 0.0 and not eligible_skew_pool:
        raise ValueError(
            f"skew_prob={skew_prob} requires at least one eligible autonomous polynomial "
            f"ODE family in the resolved pool (catalog={catalog!r}, split={split!r}, "
            f"families={fam_tuple})."
        )

    from ..core.rng import rng_derive_seed

    split_seed = rng_derive_seed(
        master_seed,
        _stable_str_seed_id(f"aiono.offline.ode_bank.{catalog}", split),
    )
    fam_to_id = {name: idx for idx, name in enumerate(fam_tuple)}
    base_count = num_trajectories // len(fam_tuple)
    rem = num_trajectories % len(fam_tuple)

    all_traj: list[torch.Tensor] = []
    all_fam_ids: list[torch.Tensor] = []
    all_partner_ids: list[torch.Tensor] = []
    all_ch_fam_ids: list[torch.Tensor] = []
    total_skew_rows = 0
    total_diverged = 0

    for fam_idx, fam_name in enumerate(fam_tuple):
        need = base_count + (1 if fam_idx < rem else 0)
        if need == 0:
            continue
        fam_tensor, fam_partners, fam_ch_ids, fam_skew, fam_div = _simulate_group_with_retries(
            fam_name,
            need=need,
            channels=channels,
            total_len=total_len,
            burn_in=burn_in,
            skew_prob=skew_prob,
            eligible_skew_pool=eligible_skew_pool,
            fam_to_id=fam_to_id,
            split_seed=split_seed,
            device=target_device,
            max_abs_bound=max_abs_bound,
        )
        all_traj.append(fam_tensor)
        all_fam_ids.append(torch.full((need,), fam_idx, dtype=torch.int64))
        all_partner_ids.append(fam_partners)
        all_ch_fam_ids.append(fam_ch_ids)
        total_skew_rows += fam_skew
        total_diverged += fam_div

    data = torch.cat(all_traj, dim=0).contiguous()  # [N, C, total_len]
    eq_ids = torch.cat(all_fam_ids, dim=0).contiguous()  # [N]
    skew_partner_ids = torch.cat(all_partner_ids, dim=0).contiguous()  # [N]
    channel_fam_ids = torch.cat(all_ch_fam_ids, dim=0).contiguous()  # [N, C]
    parent_ids = torch.arange(num_trajectories, dtype=torch.int64)  # [N]

    extra: dict[str, Any] = {
        "builder": "ode",
        "catalog": catalog,
        "split_seed": split_seed,
        "burn_in": burn_in,
        "max_abs_bound": max_abs_bound,
        "skew_prob": skew_prob,
        "num_skew_product": total_skew_rows,
        "num_diverged_retried": total_diverged,
        "eligible_skew_families": list(eligible_skew_pool),
        "equivalence_classes": sorted(
            {ODE_SYSTEM_SPECS[f].equivalence_class for f in fam_tuple}
        ),
        "disjoint_equation_families": disjoint_from_defaults,
    }
    return write_shard_bank(
        output_dir,
        data=data,
        generator_name="aiono.offline.ode_bank",
        generator_version="0.3.0",
        commit_sha=commit_sha,
        master_seed=master_seed,
        split=split,
        min_history_len=min_history_len,
        equation_families=fam_tuple,
        equation_family_ids=eq_ids,
        parent_trajectory_ids=parent_ids,
        extra_companion_tensors={
            "skew_partner_family_ids": skew_partner_ids,
            "channel_family_ids": channel_fam_ids,
        },
        benchmark_tag=None,
        saw_text=False,
        has_oracle=False,
        shard_size=shard_size,
        extra=extra,
        overwrite=overwrite,
    )
