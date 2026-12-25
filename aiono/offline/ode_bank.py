"""Built-in pure-PyTorch chaotic & physical ODE/DDE offline shard bank builder.

Clean-room vectorized ``float64`` RK4 implementations inspired by
``Abel-ai-lab/Simons/mech.py`` (``6e90b7ed``, Apache-2.0) and
``GilpinLab/dysts`` (Apache-2.0). Zero extra dependencies beyond PyTorch.

Split isolation invariant:
    Default equation-family pools for ``train``, ``val``, and ``test`` are
    strictly disjoint (zero shared equations across splits).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from .manifest import SUPPORTED_SPLITS, ShardManifest, _stable_str_seed_id, write_shard_bank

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
    """Simulate ``[B, d_sys, total_len]`` float64 trajectories after ``burn_in`` steps."""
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
        mu = _rand_uniform((batch_size,), 0.01, 0.04, rng=rng, device=device)  # birth/waning inflow
        omega = _rand_uniform((batch_size,), 0.03, 0.09, rng=rng, device=device)
        phase = _rand_uniform((batch_size,), 0.0, 2.0 * math.pi, rng=rng, device=device)
        raw = torch.rand((batch_size, 3), generator=rng, device=device, dtype=torch.float64) + 0.1
        state = raw / raw.sum(dim=-1, keepdim=True)

        def rhs(y: torch.Tensor, t_val: float) -> torch.Tensor:
            s_c, i_c, r_c = y[:, 0].clamp(0.0, 1.5), y[:, 1].clamp(0.0, 1.5), y[:, 2].clamp(0.0, 1.5)
            beta_t = beta * (1.0 + 0.35 * torch.sin(omega * t_val + phase))
            inf = beta_t * s_c * i_c
            return torch.stack(
                [mu * (1.0 - s_c) + 0.02 * r_c - inf, inf - (gamma + mu) * i_c, gamma * i_c - (mu + 0.02) * r_c],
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
        # Scalar Mackey-Glass DDE with fixed lag tau=17 steps using ring buffer.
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
            # Linearly interpolate delayed state across RK4 stages (t - tau, t - tau + 0.5*dt, t - tau + dt).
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


_ODE_SYSTEM_DIMS: dict[str, int] = {
    "lorenz": 3,
    "rossler": 3,
    "chen": 3,
    "thomas": 3,
    "mackey_glass": 1,
    "van_der_pol": 2,
    "lotka_volterra": 2,
    "sir_epidemic": 3,
    "thermal_rc": 2,
    "hydro_reservoir": 2,
}


def build_chaotic_ode_bank(
    output_dir: str | Path,
    *,
    split: str = "train",
    num_trajectories: int = 512,
    channels: int = 4,
    total_len: int = 576,
    min_history_len: int = 64,
    burn_in: int = 200,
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

    Enforces strict equation-family disjointness via split-specific defaults
    (``train`` / ``val`` / ``test`` share zero equations) and optional
    ``forbidden_families`` rejection.
    """
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; allowed={SUPPORTED_SPLITS}.")
    if num_trajectories <= 0 or channels <= 0 or total_len <= 0 or burn_in < 0:
        raise ValueError("num_trajectories, channels, total_len must be > 0 and burn_in >= 0.")
    fam_tuple = (
        tuple(SPLIT_DEFAULT_ODE_FAMILIES[split])
        if families is None
        else tuple(families)
    )
    if not fam_tuple:
        raise ValueError("families must be non-empty.")
    unknown = [f for f in fam_tuple if f not in SUPPORTED_ODE_FAMILIES]
    if unknown:
        raise ValueError(f"Unsupported ODE families {unknown}; allowed={SUPPORTED_ODE_FAMILIES}.")
    overlap = sorted(set(fam_tuple) & set(forbidden_families))
    if overlap:
        raise ValueError(
            f"ODE split isolation violation: families {overlap} overlap forbidden_families."
        )

    other_split_defaults: set[str] = set()
    for other_split, other_fams in SPLIT_DEFAULT_ODE_FAMILIES.items():
        if other_split != split:
            other_split_defaults.update(other_fams)
    default_overlap = sorted(set(fam_tuple) & other_split_defaults)
    if default_overlap and not allow_split_family_overlap:
        raise ValueError(
            f"ODE split isolation violation: families {default_overlap} belong to another "
            f"split's default pool (split={split!r}). Pass allow_split_family_overlap=True "
            "explicitly to override."
        )
    disjoint_from_defaults = not bool(default_overlap)

    from ..core.rng import rng_derive_seed

    split_seed = rng_derive_seed(
        master_seed,
        _stable_str_seed_id("aiono.offline.ode_bank", split),
    )
    target_device = torch.device(device)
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
        fam_tensor = torch.cat(collected, dim=0) if collected else torch.empty((0, channels, total_len))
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
