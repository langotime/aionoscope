"""Phase 6C (Wave P1-C) dedicated online GPU Tier-1 root generators.

Clean-room PyTorch implementations with zero code copied from
``continuousintelligence/ci`` or ``NX-AI/tirex``:
- ``FluidQueueNode``: design reference ``Abel-ai-lab/Simons`` (``6e90b7ed``,
  Apache-2.0), ``src/simons/synth/mech.py::queue_family``.
- ``IntermittentDemandNode``: Croston (1972) / Syntetos-Boylan (2005)
  intermittent demand literature plus reflected decaying reservoir scan.
- ``ForecastPFNNode``: design reference ``automl/TempoPFN`` (``5969ec6``,
  Apache-2.0), parametric trend x seasonal x unit-mean noise decomposition.
- ``PerChannelRootMixtureNode``: zero-sync packed per-``(b, c)`` root mixture.
- ``RootDirichletMixupNode``: design reference ``automl/TempoPFN`` (``5969ec6``,
  Apache-2.0), ``src/data/augmentations.py::MixUpAugmenter``.

Lean: ``lean/Aiono/Scan/Tropical.lean``, ``lean/Aiono/Stochastic/Variance.lean``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import torch
from torch import nn

from ..core.rng import rng_derive_seed, rng_split
from ..core.types import ChannelContract, UPSTREAM_TARGET_COUPLING_KEYS
from ..core.utils import utils_invalidate_oracle_meta
from ._scan import (
    _autocast_device_type,
    _fp32_no_autocast,
    blelloch_affine_scan,
    blelloch_lindley_scan,
    blelloch_reflected_affine_scan,
    parallel_markov_chain,
)
from ._tier1_common import (
    emit_root_outputs,
    record_tier1_meta,
    sample_log_uniform_range,
    sample_normalized_probs,
    sample_uniform_range,
    validate_range,
    validate_tier1_dims,
    validate_unique_names,
)
from .graph import (
    ProcessNode,
    ProcessOp,
    ProcessState,
    _HostProbsCache,
    _derive_host_seed_from_rng,
    _normalize_host_probs,
    _propagate_role_firewall_meta,
    _stable_name_salt,
    _systematic_quota_counts,
)

QUEUE_OBSERVABLES: tuple[str, ...] = (
    "backlog",
    "served",
    "utilization",
    "latency",
    "speed",
)
SUPPORTED_INTERMITTENT_MODES: tuple[str, ...] = (
    "croston_cluster",
    "reservoir_pulse",
)
SUPPORTED_INTERMITTENT_AMPS: tuple[str, ...] = ("gamma", "lognormal", "poisson")


def _collect_upstream_coupling_keys(meta: dict[str, Any]) -> list[str]:
    """Recursively gather upstream target-coupling keys across nested packed metadata."""
    found: list[str] = []

    def _visit(node_meta: dict[str, Any]) -> None:
        for key in UPSTREAM_TARGET_COUPLING_KEYS:
            if key in node_meta and key not in found:
                found.append(key)
        for key in node_meta.get("_upstream_coupling_keys", []):
            if key not in found:
                found.append(key)
        packed = node_meta.get("packed_mixtures")
        if isinstance(packed, dict):
            for entry in packed.values():
                if not isinstance(entry, dict):
                    continue
                fam_meta = entry.get("family_meta")
                if isinstance(fam_meta, dict):
                    for payload in fam_meta.values():
                        if isinstance(payload, dict):
                            _visit(payload)

    _visit(meta)
    return found


class FluidQueueNode(ProcessNode):
    """GPU Lindley queueing root emitting physically consistent queue observables.

    Design reference: ``Abel-ai-lab/Simons`` (``6e90b7ed``, Apache-2.0),
    ``src/simons/synth/mech.py::queue_family``.

    Uses discrete-time convention:
    ``Q_t = max(0, Q_{t-1} + A_t - S_t)`` solved via ``blelloch_lindley_scan`` in
    ``float64``, ``served_t = min(S_t, Q_{t-1} + A_t)``,
    ``utilization_t = served_t / (S_t + eps)`` in ``[0, 1]``,
    ``latency_t = (Q_{t-1} + A_t) / (S_t + eps)`` (pre-service workload sojourn
    time, without double-counting ``A_t``), and ``speed_t = S_t``.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        coupled_observables: bool = False,
        service_floor: float = 0.25,
        service_range: tuple[float, float] = (0.6, 2.0),
        load_range: tuple[float, float] = (0.45, 0.92),
        burst_prob: float = 0.15,
        burst_mult_range: tuple[float, float] = (1.3, 2.2),
        burst_len_range: tuple[int, int] = (4, 24),
        init_backlog_range: tuple[float, float] = (0.0, 2.0),
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "FluidQueueNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(
            seq_len=seq_len, history_len=history_len, channels=channels
        )
        if not isinstance(coupled_observables, bool):
            raise TypeError(
                f"coupled_observables must be a bool, got {type(coupled_observables).__name__}."
            )
        if float(service_floor) <= 0.0:
            raise ValueError(f"service_floor must be positive, got {service_floor}.")
        s_lo, s_hi = validate_range(service_range, name="service_range", positive=True)
        if s_lo < float(service_floor):
            raise ValueError(
                f"service_range low ({s_lo}) must be >= service_floor ({service_floor})."
            )
        rho_lo, rho_hi = validate_range(load_range, name="load_range", positive=True)
        if rho_hi >= 1.0:
            raise ValueError(f"load_range high must be < 1.0 for sub-critical stability, got {rho_hi}.")
        if not (0.0 <= float(burst_prob) <= 1.0):
            raise ValueError(f"burst_prob must lie in [0, 1], got {burst_prob}.")
        if burst_len_range[0] < 1 or burst_len_range[1] < burst_len_range[0]:
            raise ValueError(f"Invalid burst_len_range {burst_len_range!r}.")
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.coupled_observables = coupled_observables
        self.service_floor = float(service_floor)
        self.service_range = (s_lo, s_hi)
        self.load_range = (rho_lo, rho_hi)
        self.burst_prob = float(burst_prob)
        self.burst_mult_range = validate_range(
            burst_mult_range, name="burst_mult_range", positive=True
        )
        self.burst_len_range = (int(burst_len_range[0]), int(burst_len_range[1]))
        self.init_backlog_range = validate_range(
            init_backlog_range, name="init_backlog_range", positive=False
        )
        if self.init_backlog_range[0] < 0.0:
            raise ValueError(
                f"init_backlog_range low must be >= 0.0, got {self.init_backlog_range[0]}."
            )
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name
        self.register_buffer("time_idx", torch.arange(total_len, dtype=torch.int64))

    def _simulate_queues(
        self,
        batch_size: int,
        num_queues: int,
        *,
        rng: torch.Generator,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        shape_bk = (batch_size, num_queues)
        shape_bkt = (batch_size, num_queues, self.total_len)

        base_service = sample_uniform_range(
            self.service_range, shape_bk, rng=rng, device=device
        )  # [B, K]
        rho = sample_uniform_range(self.load_range, shape_bk, rng=rng, device=device)  # [B, K]
        phi_s = sample_uniform_range((0.7, 0.96), shape_bk, rng=rng, device=device)  # [B, K]
        eps_s = torch.randn(shape_bkt, generator=rng, device=device) * (
            torch.sqrt((1.0 - phi_s * phi_s).clamp(min=1e-4))[:, :, None] * 0.2
        )
        ou_s = blelloch_affine_scan(phi_s[:, :, None].expand(shape_bkt), eps_s)  # [B, K, T]
        service = (base_service[:, :, None] * torch.exp(ou_s.clamp(-0.6, 0.6))).clamp(
            min=self.service_floor
        )  # [B, K, T]

        phi_a = sample_uniform_range((0.5, 0.93), shape_bk, rng=rng, device=device)  # [B, K]
        eps_a = torch.randn(shape_bkt, generator=rng, device=device) * (
            torch.sqrt((1.0 - phi_a * phi_a).clamp(min=1e-4))[:, :, None] * 0.35
        )
        ou_a = blelloch_affine_scan(phi_a[:, :, None].expand(shape_bkt), eps_a)  # [B, K, T]
        jitter = torch.exp((ou_a - 0.5 * (0.35 * 0.35)).clamp(-1.5, 1.5))  # [B, K, T]

        burst_on = torch.rand(shape_bk, generator=rng, device=device) < self.burst_prob  # [B, K]
        burst_len = torch.randint(
            self.burst_len_range[0],
            self.burst_len_range[1] + 1,
            shape_bk,
            generator=rng,
            device=device,
            dtype=torch.int64,
        )  # [B, K]
        max_start = max(1, self.total_len - self.burst_len_range[1])
        burst_start = torch.randint(
            0, max_start, shape_bk, generator=rng, device=device, dtype=torch.int64
        )  # [B, K]
        t_idx = self.time_idx.to(device=device)[None, None, :]  # [1, 1, T]
        in_burst = (
            burst_on[:, :, None]
            & (t_idx >= burst_start[:, :, None])
            & (t_idx < (burst_start + burst_len)[:, :, None])
        )  # [B, K, T]
        burst_mult = sample_uniform_range(
            self.burst_mult_range, shape_bk, rng=rng, device=device
        )[:, :, None]  # [B, K, 1]
        burst_factor = torch.where(in_burst, burst_mult, torch.ones_like(jitter))

        arrivals = (
            (rho * base_service)[:, :, None] * jitter * burst_factor
        ).clamp(min=0.0, max=6.0 * self.service_range[1])  # [B, K, T]

        q_init = sample_uniform_range(
            self.init_backlog_range, shape_bk, rng=rng, device=device
        )  # [B, K]
        # Accumulate backlog and exact conservation observables in float64.
        arr_f64 = arrivals.to(dtype=torch.float64)
        srv_f64 = service.to(dtype=torch.float64)
        q0_f64 = q_init.to(dtype=torch.float64)
        backlog_f64 = blelloch_lindley_scan(arr_f64 - srv_f64, y0=q0_f64)  # [B, K, T]
        q_prev_f64 = torch.cat([q0_f64[:, :, None], backlog_f64[:, :, :-1]], dim=-1)  # [B, K, T]
        workload_f64 = q_prev_f64 + arr_f64  # [B, K, T]
        served_f64 = torch.minimum(srv_f64, workload_f64)  # [B, K, T]
        eps_div = 1e-8
        util_f64 = (served_f64 / (srv_f64 + eps_div)).clamp(0.0, 1.0)  # [B, K, T]
        latency_f64 = workload_f64 / (srv_f64 + eps_div)  # [B, K, T]
        return {
            "backlog": backlog_f64.to(dtype=torch.float32),
            "served": served_f64.to(dtype=torch.float32),
            "utilization": util_f64.to(dtype=torch.float32),
            "latency": latency_f64.to(dtype=torch.float32),
            "speed": srv_f64.to(dtype=torch.float32),
        }

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` fluid queueing observables."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        num_obs = len(QUEUE_OBSERVABLES)

        if self.coupled_observables:
            observables = self._simulate_queues(batch_size, 1, rng=rng, device=device)
            stacked = torch.stack(
                [observables[name].squeeze(1) for name in QUEUE_OBSERVABLES], dim=1
            )  # [B, 5, T]
            # Random permutation per row guarantees distinct observables when C <= 5
            # and full coverage of all 5 observables when C >= 5.
            perm = torch.argsort(
                torch.rand((batch_size, num_obs), generator=rng, device=device), dim=1
            )  # [B, 5]
            if self.channels <= num_obs:
                obs_ids = perm[:, : self.channels]  # [B, C]
            else:
                extra = torch.randint(
                    0,
                    num_obs,
                    (batch_size, self.channels - num_obs),
                    generator=rng,
                    device=device,
                    dtype=torch.int64,
                )  # [B, C - 5]
                obs_ids = torch.cat([perm, extra], dim=1)  # [B, C]
            signal = torch.gather(
                stacked,
                dim=1,
                index=obs_ids[:, :, None].expand(batch_size, self.channels, self.total_len),
            )  # [B, C, T]
        else:
            observables = self._simulate_queues(
                batch_size, self.channels, rng=rng, device=device
            )
            stacked = torch.stack(
                [observables[name] for name in QUEUE_OBSERVABLES], dim=1
            )  # [B, 5, C, T]
            obs_ids = torch.randint(
                0,
                num_obs,
                (batch_size, self.channels),
                generator=rng,
                device=device,
                dtype=torch.int64,
            )  # [B, C]
            gather_idx = obs_ids[:, None, :, None].expand(
                batch_size, 1, self.channels, self.total_len
            )
            signal = torch.gather(stacked, dim=1, index=gather_idx).squeeze(1)  # [B, C, T]

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        queue_payload: dict[str, Any] = {
            "out_key": self.out_key,
            "observable_names": list(QUEUE_OBSERVABLES),
            "observable_ids": obs_ids.clone(),
            "coupled_observables": self.coupled_observables,
        }
        state.meta["fluid_queue"] = queue_payload
        if self.coupled_observables and self.channels >= 2:
            src_map_fq = (
                dict(state.meta["_signal_source_id"])
                if isinstance(state.meta.get("_signal_source_id"), dict)
                else {}
            )
            tok_map_fq = (
                dict(state.meta["_signal_source_tokens"])
                if isinstance(state.meta.get("_signal_source_tokens"), dict)
                else {}
            )
            raw_next_fq = state.meta.get("_next_signal_source_id")
            next_fq_src = (
                int(raw_next_fq)
                if isinstance(raw_next_fq, int) and not isinstance(raw_next_fq, bool)
                else 0
            ) + 1
            state.meta["_next_signal_source_id"] = next_fq_src
            src_map_fq[self.out_key] = next_fq_src
            tok_map_fq[self.out_key] = [("id", next_fq_src)]
            state.meta["_signal_source_id"] = src_map_fq
            state.meta["_signal_source_tokens"] = tok_map_fq
            from .graph import compute_fq_row_sha256

            obs_ids_auth = obs_ids.clone()
            state.meta["fluid_queue_coupled"] = {
                "out_key": self.out_key,
                "source_id": next_fq_src,
                "observable_names": list(QUEUE_OBSERVABLES),
                "observable_ids": obs_ids_auth,
                "_fq_diag_node_name": self.node_name,
                "_fq_row_sha256": compute_fq_row_sha256(
                    signal,
                    observable_ids=obs_ids_auth,
                    observable_names=QUEUE_OBSERVABLES,
                ),
            }
        elif isinstance(state.meta.get("fluid_queue_coupled"), dict):
            prev_fq = state.meta["fluid_queue_coupled"]
            if (prev_fq.get("out_key") or "latent") == self.out_key:
                state.meta["fluid_queue_coupled"] = {"__stale__": True, "out_key": self.out_key}
        tier1_queue_payload: dict[str, Any] = {
            "out_key": self.out_key,
            "observable_names": list(QUEUE_OBSERVABLES),
            "observable_ids": obs_ids.clone(),
            "coupled_observables": self.coupled_observables,
        }
        record_tier1_meta(state, node_key=self.node_name, payload=tier1_queue_payload)
        return state


class IntermittentDemandNode(ProcessNode):
    """GPU intermittent demand (Croston/SBA-inspired) and reflected reservoir root.

    Clean-room implementation based on Croston (1972) and Syntetos-Boylan (2005)
    intermittent demand literature plus an exact ``O(log T)`` parallel
    reflected decaying reservoir recurrence ``Q_t = max(0, rho * Q_{t-1} + R_t - D_t)``.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        modes: Sequence[str] = SUPPORTED_INTERMITTENT_MODES,
        amp_families: Sequence[str] = SUPPORTED_INTERMITTENT_AMPS,
        stay_off_range: tuple[float, float] = (0.80, 0.97),
        stay_on_range: tuple[float, float] = (0.15, 0.65),
        decay_range: tuple[float, float] = (0.85, 0.99),
        clip_abs: float = 50.0,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "IntermittentDemandNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(
            seq_len=seq_len, history_len=history_len, channels=channels
        )
        mode_tuple = tuple(modes)
        amp_tuple = tuple(amp_families)
        validate_unique_names(
            mode_tuple, allowed=SUPPORTED_INTERMITTENT_MODES, context="IntermittentDemandNode"
        )
        validate_unique_names(
            amp_tuple, allowed=SUPPORTED_INTERMITTENT_AMPS, context="IntermittentDemandNode.amp_families"
        )
        for name, pair in (
            ("stay_off_range", stay_off_range),
            ("stay_on_range", stay_on_range),
            ("decay_range", decay_range),
        ):
            lo, hi = validate_range(pair, name=name, positive=True)
            if hi >= 1.0:
                raise ValueError(f"{name} high must be < 1.0, got {hi}.")
        if float(clip_abs) <= 0.0:
            raise ValueError(f"clip_abs must be positive, got {clip_abs}.")
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.modes = mode_tuple
        self.amp_families = amp_tuple
        self.stay_off_range = validate_range(stay_off_range, name="stay_off_range", positive=True)
        self.stay_on_range = validate_range(stay_on_range, name="stay_on_range", positive=True)
        self.decay_range = validate_range(decay_range, name="decay_range", positive=True)
        self.clip_abs = float(clip_abs)
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name

    def _sample_pos_amps(
        self,
        shape_bc: tuple[int, int],
        shape_bct: tuple[int, int, int],
        *,
        rng: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        amp_ids = torch.randint(
            0, len(self.amp_families), shape_bc, generator=rng, device=device, dtype=torch.int64
        )  # [B, C]
        out = torch.zeros(shape_bct, device=device, dtype=torch.float32)
        if "gamma" in self.amp_families:
            idx = self.amp_families.index("gamma")
            conc = sample_log_uniform_range((0.5, 4.0), shape_bc, rng=rng, device=device)[:, :, None]
            scale = sample_log_uniform_range((0.4, 3.0), shape_bc, rng=rng, device=device)[:, :, None]
            draw = (
                torch._standard_gamma(conc.expand(shape_bct).contiguous(), generator=rng)
                * (scale / conc)
            ).clamp(max=self.clip_abs)
            out = torch.where((amp_ids == idx)[:, :, None], draw, out)
        if "lognormal" in self.amp_families:
            idx = self.amp_families.index("lognormal")
            sigma = sample_uniform_range((0.25, 0.85), shape_bc, rng=rng, device=device)[:, :, None]
            mean_ln = sample_log_uniform_range((0.5, 3.0), shape_bc, rng=rng, device=device)[:, :, None]
            z = torch.randn(shape_bct, generator=rng, device=device)
            draw = (mean_ln * torch.exp((sigma * z - 0.5 * sigma * sigma).clamp(-6.0, 6.0))).clamp(
                max=self.clip_abs
            )
            out = torch.where((amp_ids == idx)[:, :, None], draw, out)
        if "poisson" in self.amp_families:
            idx = self.amp_families.index("poisson")
            rate = sample_log_uniform_range((0.8, 12.0), shape_bc, rng=rng, device=device)[:, :, None]
            draw = torch.poisson(rate.expand(shape_bct).clamp(min=1e-4, max=32.0), generator=rng).clamp(
                max=self.clip_abs
            )
            out = torch.where((amp_ids == idx)[:, :, None], draw, out)
        return out

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` intermittent demand bursts or reflected reservoir stock."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        shape_bct = (batch_size, self.channels, self.total_len)

        mode_ids = torch.randint(
            0, len(self.modes), shape_bc, generator=rng, device=device, dtype=torch.int64
        )  # [B, C]
        signal = torch.zeros(shape_bct, device=device, dtype=torch.float32)

        def _sample_binary_markov(off_range: tuple[float, float], on_range: tuple[float, float]) -> torch.Tensor:
            stay_off = sample_uniform_range(off_range, shape_bc, rng=rng, device=device)
            stay_on = sample_uniform_range(on_range, shape_bc, rng=rng, device=device)
            trans = torch.stack(
                [
                    torch.stack([stay_off, 1.0 - stay_off], dim=-1),
                    torch.stack([1.0 - stay_on, stay_on], dim=-1),
                ],
                dim=-2,
            )  # [B, C, 2, 2]
            init_s = torch.randint(0, 2, shape_bc, generator=rng, device=device, dtype=torch.int64)
            return parallel_markov_chain(trans, init_s, self.total_len, rng=rng)  # [B, C, T]

        if "croston_cluster" in self.modes:
            idx = self.modes.index("croston_cluster")
            active = _sample_binary_markov(self.stay_off_range, self.stay_on_range)  # [B, C, T]
            amps = self._sample_pos_amps(shape_bc, shape_bct, rng=rng, device=device)
            draw = active.to(dtype=torch.float32) * amps
            signal = torch.where((mode_ids == idx)[:, :, None], draw, signal)

        if "reservoir_pulse" in self.modes:
            idx = self.modes.index("reservoir_pulse")
            rho = sample_uniform_range(self.decay_range, shape_bc, rng=rng, device=device)  # [B, C]
            refill_on = _sample_binary_markov((0.88, 0.985), (0.05, 0.35)).to(dtype=torch.float32)
            refill_amp = sample_uniform_range((1.0, 6.0), shape_bc, rng=rng, device=device)[:, :, None]
            refills = refill_on * refill_amp
            demand = self._sample_pos_amps(shape_bc, shape_bct, rng=rng, device=device) * 0.35
            q_init = sample_uniform_range((0.0, 3.0), shape_bc, rng=rng, device=device)
            stock = blelloch_reflected_affine_scan(
                rho[:, :, None].expand(shape_bct),
                refills - demand,
                y0=q_init,
            ).clamp(max=self.clip_abs)  # [B, C, T]
            signal = torch.where((mode_ids == idx)[:, :, None], stock, signal)

        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        state.meta["intermittent_demand"] = {
            "modes": list(self.modes),
            "mode_ids": mode_ids,
        }
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"modes": list(self.modes), "mode_ids": mode_ids},
        )
        return state


class ForecastPFNNode(ProcessNode):
    """Parametric trend x multi-frequency Fourier seasonal x noise root.

    Design reference: ``automl/TempoPFN`` (``5969ec6``, Apache-2.0), clean-room
    GPU implementation using analytically bounded exponential trends (no retry
    loops), ``int64`` time indices with ``float64`` modular phase reduction,
    clipped unit-mean Weibull (``shape >= 0.8``, uniform draws clamped to
    ``[1e-6, 1 - 1e-6]``), and LogNormal noise factors (approximately unit-mean
    for default ``sigma <= 0.45``; exponent clamping at ``[-4, 4]`` reduces the
    mean for larger ``sigma > 1``).
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int = 0,
        channels: int = 1,
        num_harmonics: int = 3,
        exp_rate_range: tuple[float, float] = (-0.6, 0.6),
        lin_slope_range: tuple[float, float] = (-0.5, 0.5),
        weibull_prob: float = 0.5,
        weibull_shape_range: tuple[float, float] = (0.8, 4.0),
        lognormal_sigma_range: tuple[float, float] = (0.05, 0.45),
        clip_abs: float = 50.0,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "ForecastPFNNode",
    ) -> None:
        super().__init__()
        total_len = validate_tier1_dims(
            seq_len=seq_len, history_len=history_len, channels=channels
        )
        if num_harmonics < 1:
            raise ValueError(f"num_harmonics must be >= 1, got {num_harmonics}.")
        if not (0.0 <= float(weibull_prob) <= 1.0):
            raise ValueError(f"weibull_prob must lie in [0, 1], got {weibull_prob}.")
        w_lo, w_hi = validate_range(weibull_shape_range, name="weibull_shape_range", positive=True)
        if w_lo < 0.8:
            raise ValueError(f"weibull_shape_range low must be >= 0.8, got {w_lo}.")
        if float(clip_abs) <= 0.0:
            raise ValueError(f"clip_abs must be positive, got {clip_abs}.")
        self.seq_len = seq_len
        self.history_len = history_len
        self.total_len = total_len
        self.channels = channels
        self.num_harmonics = int(num_harmonics)
        self.exp_rate_range = validate_range(exp_rate_range, name="exp_rate_range", positive=False)
        self.lin_slope_range = validate_range(
            lin_slope_range, name="lin_slope_range", positive=False
        )
        self.weibull_prob = float(weibull_prob)
        self.weibull_shape_range = (w_lo, w_hi)
        self.lognormal_sigma_range = validate_range(
            lognormal_sigma_range, name="lognormal_sigma_range", positive=True
        )
        self.clip_abs = float(clip_abs)
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name
        self.register_buffer("time_idx", torch.arange(total_len, dtype=torch.int64))

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Emit ``[B, C, H + L]`` strictly positive multiplicative ForecastPFN-style series."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        shape_bc = (batch_size, self.channels)
        shape_bct = (batch_size, self.channels, self.total_len)

        t_f64 = self.time_idx.to(device=device, dtype=torch.float64)[None, None, :]  # [1, 1, T]
        t_norm = (
            (self.time_idx.to(device=device, dtype=torch.float32) - float(self.history_len))
            / float(max(self.seq_len, 1))
        )[None, None, :].clamp(-2.0, 2.0)  # [1, 1, T]

        base_level = sample_log_uniform_range((0.5, 2.0), shape_bc, rng=rng, device=device)[:, :, None]
        lin_slope = sample_uniform_range(self.lin_slope_range, shape_bc, rng=rng, device=device)[:, :, None]
        exp_rate = sample_uniform_range(self.exp_rate_range, shape_bc, rng=rng, device=device)[:, :, None]
        lin_factor = (1.0 + lin_slope * t_norm).clamp(min=0.2, max=4.0)
        exp_factor = torch.exp((exp_rate * t_norm).clamp(-2.0, 2.0))
        trend = (base_level * lin_factor * exp_factor).clamp(min=0.05, max=20.0)  # [B, C, T]

        raw_season = torch.zeros(shape_bct, device=device, dtype=torch.float32)
        amp_scale = 0.6 / math.sqrt(float(self.num_harmonics))
        for _ in range(self.num_harmonics):
            period = sample_log_uniform_range(
                (6.0, float(max(16, self.seq_len // 2))),
                shape_bc,
                rng=rng,
                device=device,
            )[:, :, None].to(dtype=torch.float64)
            phase = sample_uniform_range((0.0, 1.0), shape_bc, rng=rng, device=device)[:, :, None].to(
                dtype=torch.float64
            )
            amp = sample_uniform_range((0.2, 1.0), shape_bc, rng=rng, device=device)[:, :, None]
            frac = torch.remainder(t_f64 / period + phase, 1.0)
            raw_season = raw_season + (amp * amp_scale) * torch.sin(
                (2.0 * math.pi * frac).to(dtype=torch.float32)
            )
        seasonal = torch.exp(raw_season.clamp(-1.5, 1.5))  # [B, C, T] > 0

        use_weibull = (
            torch.rand(shape_bc, generator=rng, device=device) < self.weibull_prob
        )[:, :, None]  # [B, C, 1]
        k_shape = sample_uniform_range(
            self.weibull_shape_range, shape_bc, rng=rng, device=device
        )[:, :, None]  # [B, C, 1]
        u_w = torch.rand(shape_bct, generator=rng, device=device).clamp(min=1e-6, max=1.0 - 1e-6)
        weibull_raw = (-torch.log(1.0 - u_w)).pow(1.0 / k_shape)  # [B, C, T]
        weibull_mean = torch.exp(torch.lgamma(1.0 + 1.0 / k_shape.to(dtype=torch.float64))).to(
            dtype=torch.float32
        )
        weibull_noise = weibull_raw / weibull_mean.clamp(min=1e-4)  # approx unit mean (clipped tails)

        ln_sigma = sample_uniform_range(
            self.lognormal_sigma_range, shape_bc, rng=rng, device=device
        )[:, :, None]
        z = torch.randn(shape_bct, generator=rng, device=device)
        ln_noise = torch.exp((ln_sigma * z - 0.5 * ln_sigma * ln_sigma).clamp(-4.0, 4.0))  # ~unit mean for small sigma
        noise = torch.where(use_weibull, weibull_noise, ln_noise)  # [B, C, T]

        signal = (trend * seasonal * noise).clamp(max=self.clip_abs)  # [B, C, T]
        emit_root_outputs(
            state,
            latent=signal,
            out_key=self.out_key,
            contract_out_key=self.contract_out_key,
        )
        state.meta["forecast_pfn"] = {
            "exp_rate": exp_rate.squeeze(-1),
            "lin_slope": lin_slope.squeeze(-1),
            "use_weibull": use_weibull.squeeze(-1),
            "weibull_shape": k_shape.squeeze(-1),
        }
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"num_harmonics": self.num_harmonics, "weibull_prob": self.weibull_prob},
        )
        return state


class PerChannelRootMixtureNode(ProcessNode):
    """Mix single-channel root families independently per ``(b, c)`` slot via packing.

    Schedule semantics:
    - ``schedule_mode='multinomial'``: unconditional row-wise i.i.d. family draws.
    - ``schedule_mode='deterministic_quota'``: balanced quota sampling across
      ``(b, c)`` slots with conditionally independent per-family innovations.
    """

    def __init__(
        self,
        *,
        families: Mapping[str, ProcessNode | Callable[[], ProcessNode]],
        channels: int,
        weights: Sequence[float] | None = None,
        schedule_mode: Literal["multinomial", "deterministic_quota"] = "multinomial",
        emit_family_label: bool = False,
        out_key: str = "latent",
        contract_out_key: str | None = "channel_contract",
        node_name: str = "PerChannelRootMixtureNode",
    ) -> None:
        super().__init__()
        if not families:
            raise ValueError("PerChannelRootMixtureNode requires at least one family.")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
            raise ValueError(f"channels must be a positive int, got {channels!r}.")
        if schedule_mode not in ("multinomial", "deterministic_quota"):
            raise ValueError(
                f"Unsupported schedule_mode {schedule_mode!r}; "
                "allowed=('multinomial', 'deterministic_quota')."
            )
        if not isinstance(emit_family_label, bool):
            raise TypeError(
                f"emit_family_label must be a bool, got {type(emit_family_label).__name__}."
            )
        self.family_names = tuple(families.keys())
        modules: dict[str, nn.Module] = {}
        for fam_name, raw_node in families.items():
            node = raw_node if isinstance(raw_node, ProcessNode) else raw_node()
            if not isinstance(node, ProcessNode):
                raise TypeError(
                    f"Family '{fam_name}' must be a ProcessNode or zero-arg factory returning one, "
                    f"got {type(node).__name__}."
                )
            declared_ch = getattr(node, "channels", None)
            if declared_ch is not None and declared_ch != 1:
                raise ValueError(
                    f"PerChannelRootMixtureNode family '{fam_name}' must declare channels=1, "
                    f"got {declared_ch}."
                )
            modules[fam_name] = node
        self.family_modules = nn.ModuleDict(modules)
        self.channels = channels
        self.schedule_mode = schedule_mode
        self.emit_family_label = emit_family_label
        self.out_key = out_key
        self.contract_out_key = contract_out_key
        self.node_name = node_name
        self._pack_salt = _stable_name_salt(f"per_channel_root_mix:{node_name}")

        probs = sample_normalized_probs(
            weights, len(self.family_names), name="PerChannelRootMixtureNode"
        )
        self.register_buffer("family_probs", probs)
        self._probs_cache = _HostProbsCache(
            _normalize_host_probs(self.family_probs, name="PerChannelRootMixtureNode"),
            self.family_probs,
        )

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if hasattr(self, "_probs_cache") and isinstance(self.family_probs, torch.Tensor):
            self._probs_cache.flush_for_pickle(self.family_probs, name="PerChannelRootMixtureNode")
        result = super()._apply(fn, recurse=recurse)
        if hasattr(self, "_probs_cache") and isinstance(self.family_probs, torch.Tensor):
            self._probs_cache.rebind_after_apply(self.family_probs)
        return result

    def __getstate__(self) -> dict[str, Any]:
        if hasattr(self, "_probs_cache") and isinstance(self.family_probs, torch.Tensor):
            self._probs_cache.flush_for_pickle(self.family_probs, name="PerChannelRootMixtureNode")
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if hasattr(self, "family_probs") and isinstance(self.family_probs, torch.Tensor):
            if hasattr(self, "_probs_cache"):
                self._probs_cache.rebind_after_apply(self.family_probs)
            else:
                self._probs_cache = _HostProbsCache(
                    _normalize_host_probs(self.family_probs, name="PerChannelRootMixtureNode"),
                    self.family_probs,
                )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        raw_probs = state_dict.get(prefix + "family_probs")
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if hasattr(self, "_probs_cache") and isinstance(self.family_probs, torch.Tensor):
            self._probs_cache.on_load_state_dict(
                raw_probs, self.family_probs, name="PerChannelRootMixtureNode"
            )

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Pack ``(b, c)`` slots across single-channel root families and scatter back."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        total_slots = batch_size * self.channels
        num_families = len(self.family_names)

        host_seed = _derive_host_seed_from_rng(
            rng, state, salt=self._pack_salt, device=device
        )
        cpu_gen = torch.Generator(device="cpu").manual_seed(rng_derive_seed(host_seed, 198401))
        host_probs_tuple = self._probs_cache.get(
            self.family_probs, name="PerChannelRootMixtureNode"
        )
        if self.schedule_mode == "deterministic_quota":
            counts_list = _systematic_quota_counts(host_probs_tuple, total_slots, cpu_gen=cpu_gen)
            perm_cpu = torch.randperm(total_slots, generator=cpu_gen, dtype=torch.int64)
            fam_ids_cpu = torch.empty((total_slots,), dtype=torch.int64)
            fill_off = 0
            for fam_idx, cnt in enumerate(counts_list):
                if cnt > 0:
                    fam_ids_cpu[perm_cpu[fill_off : fill_off + cnt]] = fam_idx
                    fill_off += cnt
        else:
            host_probs_t = torch.tensor(host_probs_tuple, dtype=torch.float64)
            fam_ids_cpu = torch.multinomial(
                host_probs_t,
                num_samples=total_slots,
                replacement=True,
                generator=cpu_gen,
            )  # cpu int64[B * C]

        slots_by_fam: list[list[int]] = [[] for _ in range(num_families)]
        for flat_pos, fid in enumerate(fam_ids_cpu.tolist()):
            slots_by_fam[fid].append(flat_pos)

        fam_ids_bc = (
            fam_ids_cpu.reshape(batch_size, self.channels)
            if device.type == "cpu"
            else fam_ids_cpu.reshape(batch_size, self.channels).to(device=device)
        )  # [B, C]

        fam_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        has_int_family = False
        max_float_dtype: torch.dtype | None = None
        ch_mask_flat: torch.Tensor | None = None
        tgt_mask_flat: torch.Tensor | None = None
        kf_mask_flat: torch.Tensor | None = None
        bin_mask_flat: torch.Tensor | None = None
        cat_mask_flat: torch.Tensor | None = None
        obs_mask_flat: torch.Tensor | None = None
        cutoff_flat: torch.Tensor | None = None
        origin_flat: torch.Tensor | None = None
        total_len: int | None = None
        saw_contract = False
        collected_upstream: list[str] = []

        for fam_idx, fam_name in enumerate(self.family_names):
            slots = slots_by_fam[fam_idx]
            if not slots:
                continue
            fam_rng = torch.Generator(device=device).manual_seed(rng_derive_seed(host_seed, fam_idx + 17))
            sub_state = ProcessState(
                batch_size=len(slots),
                device=device,
                data={},
                y={},
                meta={"_rng_owned_by_graph": True},
                interventions=None,
                preloaded_shards=None,
            )
            cand = self.family_modules[fam_name](sub_state, rng=fam_rng)
            if "calendar_timeline" in cand.meta:
                raise ValueError(
                    f"PerChannelRootMixtureNode rejects family '{fam_name}' because it emits "
                    "'calendar_timeline'."
                )
            _propagate_role_firewall_meta(state.meta, cand.meta)
            for ck in _collect_upstream_coupling_keys(cand.meta):
                if ck not in collected_upstream:
                    collected_upstream.append(ck)
            if self.out_key not in cand.data:
                raise ValueError(
                    f"PerChannelRootMixtureNode family '{fam_name}' did not emit '{self.out_key}'."
                )
            fam_x = cand.data[self.out_key]
            if not isinstance(fam_x, torch.Tensor) or fam_x.ndim != 3 or fam_x.shape[1] != 1:
                raise ValueError(
                    f"PerChannelRootMixtureNode family '{fam_name}' must emit [N_k, 1, T], "
                    f"got {getattr(fam_x, 'shape', None)}."
                )
            if int(fam_x.shape[0]) != len(slots):
                raise ValueError(
                    f"PerChannelRootMixtureNode family '{fam_name}' emitted batch size "
                    f"{int(fam_x.shape[0])}, expected {len(slots)}."
                )
            if total_len is None:
                total_len = int(fam_x.shape[2])
            elif int(fam_x.shape[2]) != total_len:
                raise ValueError(
                    f"PerChannelRootMixtureNode family '{fam_name}' length {fam_x.shape[2]} "
                    f"does not match {total_len}."
                )
            if fam_x.is_floating_point():
                max_float_dtype = (
                    fam_x.dtype
                    if max_float_dtype is None
                    else torch.promote_types(max_float_dtype, fam_x.dtype)
                )
            else:
                has_int_family = True
            slot_idx = torch.tensor(slots, device=device, dtype=torch.int64)  # [N_k]
            fam_batches.append((slot_idx, fam_x.squeeze(1)))

            fam_contract = (
                cand.data.get(self.contract_out_key) if self.contract_out_key is not None else None
            )
            if isinstance(fam_contract, ChannelContract):
                fam_contract.validate_for_signal(fam_x, name=f"PerChannelRootMixtureNode({fam_name})")
                saw_contract = True
                if ch_mask_flat is None:
                    ch_mask_flat = torch.ones((total_slots,), dtype=torch.bool, device=device)
                    tgt_mask_flat = torch.ones((total_slots,), dtype=torch.bool, device=device)
                    kf_mask_flat = torch.zeros((total_slots,), dtype=torch.bool, device=device)
                    bin_mask_flat = torch.zeros((total_slots,), dtype=torch.bool, device=device)
                    cat_mask_flat = torch.zeros((total_slots,), dtype=torch.bool, device=device)
                    obs_mask_flat = torch.ones(
                        (total_slots, total_len), dtype=torch.bool, device=device
                    )
                    cutoff_flat = torch.full(
                        (total_slots,), total_len, dtype=torch.int64, device=device
                    )
                    origin_flat = torch.full(
                        (total_slots,), total_len, dtype=torch.int64, device=device
                    )
                assert (
                    ch_mask_flat is not None
                    and tgt_mask_flat is not None
                    and kf_mask_flat is not None
                    and bin_mask_flat is not None
                    and cat_mask_flat is not None
                    and obs_mask_flat is not None
                    and cutoff_flat is not None
                    and origin_flat is not None
                )
                assert fam_contract.is_categorical is not None
                ch_mask_flat[slot_idx] = fam_contract.channel_mask.squeeze(1)
                tgt_mask_flat[slot_idx] = fam_contract.target_mask.squeeze(1)
                kf_mask_flat[slot_idx] = fam_contract.known_future_mask.squeeze(1)
                bin_mask_flat[slot_idx] = fam_contract.is_binary.squeeze(1)
                cat_mask_flat[slot_idx] = fam_contract.is_categorical.squeeze(1)
                obs_mask_flat[slot_idx] = fam_contract.obs_mask.squeeze(1)
                cutoff_flat[slot_idx] = fam_contract.future_cutoff.squeeze(1)
                origin_flat[slot_idx] = fam_contract.origin

        assert total_len is not None
        if has_int_family and max_float_dtype is not None:
            out_dtype = torch.promote_types(torch.float32, max_float_dtype)
        elif max_float_dtype is not None:
            out_dtype = max_float_dtype
        else:
            out_dtype = torch.float32
        out_flat = torch.zeros((total_slots, total_len), device=device, dtype=out_dtype)
        for slot_idx, fam_raw in fam_batches:
            out_flat[slot_idx] = fam_raw.to(dtype=out_dtype)
        state.data[self.out_key] = out_flat.reshape(batch_size, self.channels, total_len)

        if self.contract_out_key is not None:
            if saw_contract:
                assert (
                    ch_mask_flat is not None
                    and tgt_mask_flat is not None
                    and kf_mask_flat is not None
                    and bin_mask_flat is not None
                    and cat_mask_flat is not None
                    and obs_mask_flat is not None
                    and cutoff_flat is not None
                    and origin_flat is not None
                )
                row_origin = origin_flat.reshape(batch_size, self.channels).amin(dim=1)  # [B]
                cm_bc = ch_mask_flat.reshape(batch_size, self.channels)
                tm_bc = tgt_mask_flat.reshape(batch_size, self.channels) & cm_bc
                kf_bc = kf_mask_flat.reshape(batch_size, self.channels) & cm_bc & ~tm_bc
                fc_bc = cutoff_flat.reshape(batch_size, self.channels)
                fc_bc = torch.where(
                    cm_bc,
                    torch.where(kf_bc, fc_bc, torch.minimum(fc_bc, row_origin[:, None])),
                    torch.zeros_like(fc_bc),
                )
                state.data[self.contract_out_key] = ChannelContract._construct_unchecked(
                    channel_mask=cm_bc,
                    target_mask=tm_bc,
                    known_future_mask=kf_bc,
                    is_binary=bin_mask_flat.reshape(batch_size, self.channels) & cm_bc,
                    obs_mask=obs_mask_flat.reshape(batch_size, self.channels, total_len) & cm_bc[:, :, None],
                    origin=row_origin,
                    future_cutoff=fc_bc,
                    is_categorical=cat_mask_flat.reshape(batch_size, self.channels) & cm_bc & ~tm_bc,
                )
            else:
                state.data[self.contract_out_key] = ChannelContract.default_univariate(
                    batch_size=batch_size,
                    channels=self.channels,
                    seq_len=total_len,
                    device=device,
                )

        if collected_upstream:
            target_uck = state.meta.setdefault("_upstream_coupling_keys", [])
            for ck in collected_upstream:
                if ck not in target_uck:
                    target_uck.append(ck)

        # Store only dense [B, C] metadata; discard packed [N_k, ...] sub-root tensors.
        state.meta["per_channel_root_mixture"] = {
            "family_names": list(self.family_names),
            "channel_root_family": fam_ids_bc,
            "schedule_mode": self.schedule_mode,
        }
        if self.emit_family_label:
            state.y["channel_root_family"] = fam_ids_bc
            state.meta.setdefault("label_names", {})["channel_root_family"] = list(
                self.family_names
            )
        return state


class RootDirichletMixupNode(ProcessNode):
    """Root-only Dirichlet simplex cross-fade mixup with variance preservation.

    Design reference: ``automl/TempoPFN`` (``5969ec6``, Apache-2.0),
    ``src/data/augmentations.py::MixUpAugmenter``.

    Wraps a root ``ProcessOp`` (including ``PackedMixtureNode``; rejecting roots
    that emit ``y`` labels or consume ``preloaded_shards``), generates ``K_max`` independent internal
    components per row (zero cross-row mixing), draws per-row ``k_b`` and
    Dirichlet(``alpha``) weights, optionally applies a smooth causal cross-fade,
    and normalizes by ``1 / sqrt(sum_j w_{t,j}^2)`` at every step so marginal
    variance is preserved conditionally on fixed weights under a common-variance
    assumption across independent zero-mean components (nonzero common mean or
    random weights add variance ``mu^2 Var(sum_j w_hat_j)``).
    """

    def __init__(
        self,
        *,
        base_root: ProcessOp,
        max_components: int = 3,
        alpha: float = 1.0,
        crossfade_prob: float = 0.5,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "RootDirichletMixupNode",
    ) -> None:
        super().__init__()
        if not isinstance(base_root, ProcessOp):
            raise TypeError(
                f"base_root must be a ProcessOp, got {type(base_root).__name__}."
            )
        if isinstance(max_components, bool) or not isinstance(max_components, int) or max_components < 2:
            raise ValueError(f"max_components must be an int >= 2, got {max_components!r}.")
        if float(alpha) <= 0.0 or not math.isfinite(float(alpha)):
            raise ValueError(f"alpha must be finite and positive, got {alpha}.")
        if not (0.0 <= float(crossfade_prob) <= 1.0):
            raise ValueError(f"crossfade_prob must lie in [0, 1], got {crossfade_prob}.")
        self.base_root = base_root
        self.max_components = max_components
        self.alpha = float(alpha)
        self.crossfade_prob = float(crossfade_prob)
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Mix ``k_b`` independent root realizations per row without cross-row leakage."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        k_max = self.max_components

        root_rng, weight_rng = rng_split(rng=rng, num_children=2, device=device)
        sub_state = ProcessState(
            batch_size=batch_size * k_max,
            device=device,
            data={},
            y={},
            meta={"_rng_owned_by_graph": True},
            interventions=None,
            preloaded_shards=None,
        )
        cand = self.base_root(sub_state, rng=root_rng)
        if cand.y:
            raise ValueError(
                f"{self.node_name} rejects roots that emit y labels (got {sorted(cand.y.keys())})."
            )
        if cand.meta.get("_consumed_preloaded_shards"):
            raise ValueError(
                f"{self.node_name} rejects roots that consume preloaded_shards."
            )
        if self.in_key not in cand.data:
            raise ValueError(
                f"{self.node_name} wrapped root did not emit '{self.in_key}'."
            )
        raw_x = cand.data[self.in_key]
        if not isinstance(raw_x, torch.Tensor) or raw_x.ndim != 3:
            raise ValueError(
                f"{self.node_name} expected [B*K, C, T] tensor, got {getattr(raw_x, 'shape', None)}."
            )
        channels = int(raw_x.shape[1])
        total_len = int(raw_x.shape[2])
        comp_x = raw_x.reshape(batch_size, k_max, channels, total_len)  # [B, K, C, T]

        k_b = torch.randint(
            1, k_max + 1, (batch_size,), generator=weight_rng, device=device, dtype=torch.int64
        )  # [B]
        slot_idx = torch.arange(k_max, device=device, dtype=torch.int64)[None, :]  # [1, K]
        slot_active = slot_idx < k_b[:, None]  # [B, K]

        conc = torch.full((batch_size, k_max), self.alpha, device=device, dtype=torch.float32)
        g_start = torch._standard_gamma(conc, generator=weight_rng).clamp(min=1e-6)
        g_end = torch._standard_gamma(conc, generator=weight_rng).clamp(min=1e-6)
        g_start = torch.where(slot_active, g_start, torch.zeros_like(g_start))
        g_end = torch.where(slot_active, g_end, torch.zeros_like(g_end))
        w_start = g_start / g_start.sum(dim=-1, keepdim=True).clamp(min=1e-8)  # [B, K]
        w_end = g_end / g_end.sum(dim=-1, keepdim=True).clamp(min=1e-8)  # [B, K]

        cf_on = (
            (torch.rand((batch_size,), generator=weight_rng, device=device) < self.crossfade_prob)
            & (k_b >= 2)
        )  # [B]
        t_norm = torch.linspace(0.0, 1.0, steps=total_len, device=device, dtype=torch.float32)[
            None, :
        ]  # [1, T]
        t_start = sample_uniform_range((0.1, 0.45), (batch_size,), rng=weight_rng, device=device)[:, None]
        dur = sample_uniform_range((0.2, 0.5), (batch_size,), rng=weight_rng, device=device)[:, None]
        ramp = ((t_norm - t_start) / dur.clamp(min=1e-4)).clamp(0.0, 1.0)
        s_t = torch.where(
            cf_on[:, None],
            0.5 * (1.0 - torch.cos(math.pi * ramp)),
            torch.zeros_like(ramp),
        )  # [B, T]

        w_t = (1.0 - s_t[:, None, :]) * w_start[:, :, None] + s_t[:, None, :] * w_end[:, :, None]  # [B, K, T]
        # Unit-L2 normalization at every step preserves marginal variance for independent components.
        w_norm = w_t / w_t.square().sum(dim=1, keepdim=True).sqrt().clamp(min=1e-8)  # [B, K, T]

        raw_contract = (
            cand.data.get(self.contract_key) if self.contract_key is not None else None
        )
        out_contract: ChannelContract | None = None
        if isinstance(raw_contract, ChannelContract):
            raw_contract.validate_for_signal(raw_x, name=self.node_name)
            assert raw_contract.is_categorical is not None
            obs_k = raw_contract.obs_mask.reshape(batch_size, k_max, channels, total_len)
            cm_k = raw_contract.channel_mask.reshape(batch_size, k_max, channels)
            tm_k = raw_contract.target_mask.reshape(batch_size, k_max, channels)
            kf_k = raw_contract.known_future_mask.reshape(batch_size, k_max, channels)
            bin_k = raw_contract.is_binary.reshape(batch_size, k_max, channels)
            cat_k = raw_contract.is_categorical.reshape(batch_size, k_max, channels)
            fc_k = raw_contract.future_cutoff.reshape(batch_size, k_max, channels)
            ori_k = raw_contract.origin.reshape(batch_size, k_max)

            finite_k = torch.isfinite(comp_x)
            safe_comp_x = torch.where(
                slot_active[:, :, None, None] & obs_k & finite_k,
                comp_x,
                torch.zeros_like(comp_x),
            )
            acc_dtype = torch.float64 if comp_x.is_floating_point() else torch.float32
            mixed_acc = (w_norm.to(dtype=acc_dtype)[:, :, None, :] * safe_comp_x.to(dtype=acc_dtype)).sum(dim=1)  # [B, C, T]
            out_dtype = comp_x.dtype if comp_x.is_floating_point() else torch.float32
            fmax = float(torch.finfo(out_dtype).max)
            in_range_fin = torch.isfinite(mixed_acc) & (mixed_acc.abs() <= fmax)
            mixed = torch.where(in_range_fin, mixed_acc, torch.zeros_like(mixed_acc)).to(dtype=out_dtype)

            out_cm = torch.where(
                slot_active[:, :, None], cm_k, torch.ones_like(cm_k)
            ).all(dim=1)
            out_obs = (
                torch.where(
                    slot_active[:, :, None, None], obs_k & finite_k, torch.ones_like(obs_k)
                ).all(dim=1)
                & out_cm[:, :, None]
                & in_range_fin
            )
            out_tm = (
                torch.where(slot_active[:, :, None], tm_k, torch.zeros_like(tm_k)).any(dim=1)
                & out_cm
            )
            out_kf = (
                out_cm
                & ~out_tm
                & torch.where(slot_active[:, :, None], kf_k, torch.ones_like(kf_k)).all(dim=1)
            )
            is_single = (k_b == 1)[:, None]
            out_bin = (
                torch.where(is_single, bin_k[:, 0, :], torch.zeros_like(bin_k[:, 0, :])) & out_cm
            )
            out_cat = (
                torch.where(is_single, cat_k[:, 0, :], torch.zeros_like(cat_k[:, 0, :]))
                & out_cm
                & ~out_tm
                & ~out_bin
            )
            out_ori = torch.where(slot_active, ori_k, torch.full_like(ori_k, total_len)).amin(dim=1)
            raw_fc = torch.where(
                slot_active[:, :, None], fc_k, torch.full_like(fc_k, total_len)
            ).amin(dim=1)
            out_fc = torch.where(
                out_cm,
                torch.where(out_kf, raw_fc, torch.minimum(raw_fc, out_ori[:, None])),
                torch.zeros_like(raw_fc),
            )
            out_contract = ChannelContract._construct_unchecked(
                channel_mask=out_cm,
                target_mask=out_tm,
                known_future_mask=out_kf,
                is_binary=out_bin,
                obs_mask=out_obs,
                origin=out_ori,
                future_cutoff=out_fc,
                is_categorical=out_cat,
            )
        else:
            # Always zero inactive slots so NaN in padded components cannot contaminate active rows.
            safe_comp_x = torch.where(
                slot_active[:, :, None, None], comp_x, torch.zeros_like(comp_x)
            )
            acc_dtype = torch.float64 if comp_x.is_floating_point() else torch.float32
            mixed_acc = (w_norm.to(dtype=acc_dtype)[:, :, None, :] * safe_comp_x.to(dtype=acc_dtype)).sum(dim=1)  # [B, C, T]
            out_dtype = comp_x.dtype if comp_x.is_floating_point() else torch.float32
            fmax = float(torch.finfo(out_dtype).max)
            mixed = torch.where(
                torch.isfinite(mixed_acc),
                mixed_acc.clamp(min=-fmax, max=fmax),
                mixed_acc,
            ).to(dtype=out_dtype)

        # Preserve scalar history/crop/role-firewall provenance independently of discarded k*B-leading metadata.
        _propagate_role_firewall_meta(state.meta, cand.meta)

        # Preserve nested upstream coupling keys so downstream do(target) guard stays intact.
        upstream_keys = _collect_upstream_coupling_keys(cand.meta)
        if upstream_keys:
            target_uck = state.meta.setdefault("_upstream_coupling_keys", [])
            for ck in upstream_keys:
                if ck not in target_uck:
                    target_uck.append(ck)

        # Explicitly do NOT forward k*B-leading metadata or calendar_timeline.
        state.meta.pop("calendar_timeline", None)
        state.data[self.out_key] = mixed
        if self.contract_key is not None and out_contract is not None:
            state.data[self.contract_key] = out_contract
        state.meta["root_dirichlet_mixup"] = {
            "num_components": k_b,
            "crossfade_active": cf_on,
            "weights_start": w_start,
            "weights_end": w_end,
            "alpha": self.alpha,
        }
        utils_invalidate_oracle_meta(state.meta, reason=self.node_name)
        return state
