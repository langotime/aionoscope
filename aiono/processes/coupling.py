"""Tier-1 online GPU multivariate coupling nodes and ``HistoryCropNode``.

All coupling nodes operate strictly causally on ``[B, C, H + L]`` tensors,
preserve strict i.i.d. independence across batch rows (no round-robin driver
reuse), pass ``C = 1`` inputs straight through unchanged, avoid circular FFT
delays, and avoid whole-window standardization.

Design notes:
    - ``CausalLaggedSCMNode`` replaces whole-series extremum thresholds (such as
      ``S2Generator`` ``e3fc1397``, MIT) with prefix-``H`` quantiles and
      strictly causal integer ``gather`` lags.
    - ``HistoryCropNode`` performs the single post-coupling ``H + L -> L`` crop
      and shifts ``ChannelContract`` masks/cutoffs consistently.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from ..core.types import ChannelContract
from ._scan import _autocast_device_type, blelloch_affine_scan, parallel_markov_chain
from ._tier1_common import (
    record_tier1_meta,
    sample_uniform_range,
    validate_range,
)
from .graph import ProcessNode, ProcessState

SUPPORTED_SPECTRUM_MODES: tuple[str, ...] = ("dominant", "uniform", "power_law", "dipole")
SUPPORTED_FUNCTIONAL_MODES: tuple[str, ...] = (
    "tanh",
    "softplus",
    "abs",
    "clip",
    "piecewise_linear",
)
SUPPORTED_SCM_MECHANISMS: tuple[str, ...] = ("linear", "tanh", "relu", "sin", "gate")


def _extract_coupling_input(
    state: ProcessState,
    *,
    in_key: str,
    contract_key: str | None,
    name: str,
) -> tuple[torch.Tensor, ChannelContract | None]:
    if in_key not in state.data:
        raise ValueError(f"{name} requires '{in_key}' in state.data.")
    signal = state.data[in_key]
    if not isinstance(signal, torch.Tensor) or signal.ndim != 3:
        raise ValueError(
            f"{name} expects '{in_key}' to be a 3-D Tensor [B, C, H+L], "
            f"got {type(signal).__name__} with shape {getattr(signal, 'shape', None)}."
        )
    contract: ChannelContract | None = None
    if contract_key is not None and contract_key in state.data:
        raw_contract = state.data[contract_key]
        if not isinstance(raw_contract, ChannelContract):
            raise TypeError(
                f"{name} expects '{contract_key}' to be a ChannelContract, "
                f"got {type(raw_contract).__name__}."
            )
        raw_contract.validate_for_signal(signal, name=name)
        contract = raw_contract
    return signal, contract


def _propagate_contract_linear_mix(
    contract: ChannelContract,
    active_weights: torch.Tensor,
    *,
    obs_mask_source: torch.Tensor | None = None,
) -> ChannelContract:
    """Propagate ChannelContract metadata across an instantaneous linear mix ``[B, C, K]``."""
    active = active_weights.to(dtype=torch.bool)  # [B, C, K]
    batch_size, out_channels, _ = active.shape
    device = active.device
    src_obs = contract.obs_mask if obs_mask_source is None else obs_mask_source  # [B, K, T]

    out_channel_mask = active.any(dim=2)  # [B, C]
    out_target_mask = (active & contract.target_mask[:, None, :]).any(dim=2)  # [B, C]
    all_known = (~active | contract.known_future_mask[:, None, :]).all(dim=2)  # [B, C]
    out_known_future_mask = out_channel_mask & ~out_target_mask & all_known  # [B, C]
    out_is_binary = torch.zeros((batch_size, out_channels), dtype=torch.bool, device=device)  # [B, C]

    source_missing = (~src_obs | ~contract.channel_mask[:, :, None]).to(dtype=torch.float32)  # [B, K, T]
    has_missing = (
        torch.einsum("bck,bkt->bct", active.to(dtype=torch.float32), source_missing) > 0.0
    )  # [B, C, T]
    out_obs_mask = out_channel_mask[:, :, None] & ~has_missing  # [B, C, T]

    seq_len = src_obs.shape[2]
    per_source_cutoff = torch.where(
        active,
        contract.future_cutoff[:, None, :],
        torch.full((batch_size, out_channels, active.shape[2]), seq_len, device=device, dtype=torch.int64),
    )  # [B, C, K]
    out_cutoff = torch.where(
        out_channel_mask,
        per_source_cutoff.amin(dim=2),
        torch.zeros((batch_size, out_channels), device=device, dtype=torch.int64),
    )  # [B, C]

    return contract.replace(
        channel_mask=out_channel_mask,
        target_mask=out_target_mask,
        known_future_mask=out_known_future_mask,
        is_binary=out_is_binary,
        obs_mask=out_obs_mask,
        future_cutoff=out_cutoff,
    )


def _causal_shift(signal: torch.Tensor, lag: int) -> torch.Tensor:
    """Shift ``[B, C, T]`` strictly into the past by integer ``lag >= 0`` with zero-pad."""
    if lag == 0:
        return signal
    seq_len = int(signal.shape[-1])
    if lag >= seq_len:
        return torch.zeros_like(signal)
    return F.pad(signal[:, :, :-lag], (lag, 0))


def _causal_shift_bool(mask: torch.Tensor, lag: int, fill: bool = True) -> torch.Tensor:
    """Shift bool ``[B, C, T]`` into the past by integer ``lag >= 0``."""
    if lag == 0:
        return mask
    seq_len = int(mask.shape[-1])
    if lag >= seq_len:
        return torch.full_like(mask, fill)
    pad = torch.full(
        (mask.shape[0], mask.shape[1], lag),
        fill,
        dtype=torch.bool,
        device=mask.device,
    )  # [B, C, lag]
    return torch.cat([pad, mask[:, :, :-lag]], dim=-1)


def _random_orthogonal_batch(
    batch_size: int,
    rows: int,
    cols: int,
    *,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Draw i.i.d. Haar-like orthonormal matrices ``[B, rows, cols]`` via QR."""
    with torch.amp.autocast(device_type=_autocast_device_type(device), enabled=False):
        raw = torch.randn((batch_size, rows, cols), generator=rng, device=device, dtype=torch.float32)  # [B, R, C]
        q_mat, r_mat = torch.linalg.qr(raw, mode="reduced")  # [B, R, K], [B, K, C]
        diag_sign = torch.sign(torch.diagonal(r_mat, dim1=-2, dim2=-1))  # [B, K]
        diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
        return q_mat * diag_sign[:, None, :]


class IdentityCouplingNode(ProcessNode):
    """Pass-through coupling node for ``C = 1`` and uncoupled multi-channel controls."""

    def __init__(
        self,
        *,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
    ) -> None:
        super().__init__()
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name="IdentityCouplingNode",
        )
        state.data[self.out_key] = signal
        if contract is not None and self.contract_key is not None:
            state.data[self.contract_key] = contract
        return state


class LinearFactorCouplingNode(ProcessNode):
    """Instantaneous linear factor mixing with explicit singular spectrum or moving dipole."""

    def __init__(
        self,
        *,
        mode: str = "power_law",
        power_law_alpha_range: tuple[float, float] = (0.5, 2.0),
        dominant_decay: float = 0.25,
        dipole_rank: int = 3,
        dipole_step_std: float = 0.03,
        dipole_phi: float = 0.985,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "LinearFactorCouplingNode",
    ) -> None:
        super().__init__()
        if mode not in SUPPORTED_SPECTRUM_MODES:
            raise ValueError(
                f"Unsupported LinearFactorCouplingNode mode '{mode}'; "
                f"allowed={SUPPORTED_SPECTRUM_MODES}."
            )
        if dipole_rank < 1:
            raise ValueError(f"dipole_rank must be >= 1, got {dipole_rank}.")
        if not (0.0 < dominant_decay < 1.0):
            raise ValueError(f"dominant_decay must lie in (0, 1), got {dominant_decay}.")
        self.mode = mode
        self.power_law_alpha_range = validate_range(
            power_law_alpha_range, name="power_law_alpha_range", positive=True
        )
        self.dominant_decay = float(dominant_decay)
        self.dipole_rank = dipole_rank
        self.dipole_step_std = float(dipole_step_std)
        self.dipole_phi = float(dipole_phi)
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply linear factor or moving-dipole coupling to ``[B, C, H + L]``."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name=self.node_name,
        )
        batch_size, channels, total_len = signal.shape
        device = signal.device
        if channels == 1:
            state.data[self.out_key] = signal
            if contract is not None and self.contract_key is not None:
                state.data[self.contract_key] = contract
            return state

        valid_src = (
            contract.channel_mask
            if contract is not None
            else torch.ones((batch_size, channels), dtype=torch.bool, device=device)
        )  # [B, C]
        safe_signal = (
            torch.where(
                contract.obs_mask & valid_src[:, :, None],
                signal,
                torch.zeros_like(signal),
            )
            if contract is not None
            else signal
        )  # [B, C, H + L]

        if self.mode == "dipole":
            rank = min(self.dipole_rank, channels)
            # Fixed random orthonormal factor basis from source channels to dipole frame.
            basis = _random_orthogonal_batch(batch_size, channels, rank, rng=rng, device=device)  # [B, C, r]
            basis = torch.where(valid_src[:, :, None], basis, torch.zeros_like(basis))
            dipole_src = torch.einsum("bcr,bct->brt", basis, safe_signal)  # [B, r, H + L]
            # Sensor lead vectors on unit sphere.
            leads = torch.randn((batch_size, channels, rank), generator=rng, device=device)  # [B, C, r]
            leads = leads / leads.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, C, r]
            # Smooth causal dipole orientation modulation (strictly RNG-driven).
            angle_noise = (
                torch.randn((batch_size, rank, total_len), generator=rng, device=device)
                * self.dipole_step_std
            )  # [B, r, H + L]
            angle = blelloch_affine_scan(
                torch.full((batch_size, rank, total_len), self.dipole_phi, device=device),
                angle_noise,
            )  # [B, r, H + L]
            if rank >= 2:
                cos_a = torch.cos(angle[:, 0, :])  # [B, H + L]
                sin_a = torch.sin(angle[:, 0, :])  # [B, H + L]
                rot0 = cos_a * dipole_src[:, 0, :] - sin_a * dipole_src[:, 1, :]
                rot1 = sin_a * dipole_src[:, 0, :] + cos_a * dipole_src[:, 1, :]
                if rank == 2:
                    rotated = torch.stack([rot0, rot1], dim=1)  # [B, 2, H + L]
                else:
                    rotated = torch.cat([rot0[:, None, :], rot1[:, None, :], dipole_src[:, 2:, :]], dim=1)  # [B, r, H + L]
            else:
                rotated = dipole_src
            out = torch.einsum("bcr,brt->bct", leads, rotated)  # [B, C, H + L]
            active_weights = (leads.abs() > 0.0).any(dim=-1, keepdim=True) & valid_src[:, None, :]  # [B, C, C]
            singular_vals = torch.ones((batch_size, rank), device=device)
        else:
            u_mat = _random_orthogonal_batch(batch_size, channels, channels, rng=rng, device=device)  # [B, C, C]
            v_mat = _random_orthogonal_batch(batch_size, channels, channels, rng=rng, device=device)  # [B, C, C]
            ranks = torch.arange(channels, device=device, dtype=torch.float32)  # [C]
            if self.mode == "uniform":
                singular_vals = torch.ones((batch_size, channels), device=device, dtype=torch.float32)  # [B, C]
            elif self.mode == "dominant":
                singular_vals = (self.dominant_decay ** ranks)[None, :].expand(batch_size, -1)  # [B, C]
            else:
                alpha = sample_uniform_range(
                    self.power_law_alpha_range, (batch_size, 1), rng=rng, device=device
                )  # [B, 1]
                singular_vals = (ranks[None, :] + 1.0).pow(-alpha)  # [B, C]
            # Normalize Frobenius norm analytically to preserve average channel variance = 1.
            frob_norm = singular_vals.square().sum(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)  # [B, 1]
            scaled_sv = singular_vals * (math.sqrt(float(channels)) / frob_norm)  # [B, C]
            mixing = torch.einsum("bck,bk,bjk->bcj", u_mat, scaled_sv, v_mat)  # [B, C, C]
            mixing = torch.where(valid_src[:, None, :], mixing, torch.zeros_like(mixing))  # [B, C, C]
            out = torch.einsum("bck,bkt->bct", mixing, safe_signal)  # [B, C, H + L]
            active_weights = mixing != 0.0  # [B, C, C]

        state.data[self.out_key] = out
        if contract is not None and self.contract_key is not None:
            state.data[self.contract_key] = _propagate_contract_linear_mix(contract, active_weights)
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"mode": self.mode, "singular_values": singular_vals},
        )
        return state


class FunctionalCouplingNode(ProcessNode):
    """Pointwise nonlinear maps and shared-scale multivariate Student-t tail shocks."""

    def __init__(
        self,
        *,
        modes: Sequence[str] = SUPPORTED_FUNCTIONAL_MODES,
        clip_abs: float = 2.5,
        tail_shock_prob: float = 0.35,
        tail_df_range: tuple[float, float] = (3.5, 8.0),
        tail_scale_clip: float = 4.0,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "FunctionalCouplingNode",
    ) -> None:
        super().__init__()
        mode_tuple = tuple(modes)
        if not mode_tuple or any(m not in SUPPORTED_FUNCTIONAL_MODES for m in mode_tuple):
            raise ValueError(f"Unsupported FunctionalCouplingNode modes {modes!r}.")
        if clip_abs <= 0.0:
            raise ValueError("clip_abs must be positive.")
        if not (0.0 <= float(tail_shock_prob) <= 1.0):
            raise ValueError("tail_shock_prob must lie in [0, 1].")
        df_low, df_high = validate_range(tail_df_range, name="tail_df_range", positive=True)
        if df_low <= 2.0:
            raise ValueError(f"tail_df_range low must be > 2.0, got {df_low}.")
        self.modes = mode_tuple
        self.clip_abs = float(clip_abs)
        self.tail_shock_prob = float(tail_shock_prob)
        self.tail_df_range = (df_low, df_high)
        self.tail_scale_clip = float(tail_scale_clip)
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply instantaneous nonlinearities and optional common Student-t scale shocks."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name=self.node_name,
        )
        batch_size, channels, total_len = signal.shape
        device = signal.device
        if channels == 1:
            state.data[self.out_key] = signal
            if contract is not None and self.contract_key is not None:
                state.data[self.contract_key] = contract
            return state

        mode_ids = torch.randint(
            0, len(self.modes), (batch_size,), generator=rng, device=device, dtype=torch.int64
        )  # [B]
        gain = sample_uniform_range((0.7, 1.8), (batch_size, 1, 1), rng=rng, device=device)  # [B, 1, 1]
        out = signal  # [B, C, H + L]

        if "tanh" in self.modes:
            idx = self.modes.index("tanh")
            mapped = torch.tanh(gain * signal)
            out = torch.where((mode_ids == idx)[:, None, None], mapped, out)
        if "softplus" in self.modes:
            idx = self.modes.index("softplus")
            mapped = F.softplus(gain * signal) - math.log(2.0)
            out = torch.where((mode_ids == idx)[:, None, None], mapped, out)
        if "abs" in self.modes:
            idx = self.modes.index("abs")
            mapped = torch.abs(signal)
            out = torch.where((mode_ids == idx)[:, None, None], mapped, out)
        if "clip" in self.modes:
            idx = self.modes.index("clip")
            mapped = signal.clamp(-self.clip_abs, self.clip_abs)
            out = torch.where((mode_ids == idx)[:, None, None], mapped, out)
        if "piecewise_linear" in self.modes:
            idx = self.modes.index("piecewise_linear")
            knee = 0.8
            mapped = torch.where(
                signal.abs() <= knee,
                signal,
                torch.sign(signal) * (knee + 0.35 * (signal.abs() - knee)),
            )
            out = torch.where((mode_ids == idx)[:, None, None], mapped, out)

        # Shared-scale multivariate Student-t common tail shock (pointwise in t -> strictly causal).
        if self.tail_shock_prob > 0.0:
            tail_on = (
                torch.rand((batch_size,), generator=rng, device=device) < self.tail_shock_prob
            )[:, None, None]  # [B, 1, 1]
            df = sample_uniform_range(self.tail_df_range, (batch_size, 1, 1), rng=rng, device=device)
            gamma_draw = torch._standard_gamma(
                (0.5 * df).expand(batch_size, 1, total_len).contiguous(),
                generator=rng,
            ).clamp(min=1e-6)  # [B, 1, H + L]
            common_scale = torch.sqrt(df / (2.0 * gamma_draw)) * torch.sqrt((df - 2.0) / df)  # [B, 1, H + L]
            common_scale = common_scale.clamp(max=self.tail_scale_clip)
            out = torch.where(tail_on, out * common_scale, out)

        state.data[self.out_key] = out
        if contract is not None and self.contract_key is not None:
            state.data[self.contract_key] = contract.replace(
                is_binary=torch.zeros_like(contract.is_binary)
            )
        record_tier1_meta(
            state,
            node_key=self.node_name,
            payload={"modes": list(self.modes), "mode_ids": mode_ids},
        )
        return state


class CausalLaggedSCMNode(ProcessNode):
    """2-3 hop strictly causal lagged structural causal model on ``[B, C, H + L]``.

    Uses integer ``gather``/shift lags (zero circular FFT delays), linear +
    nonlinear (``tanh``, ``relu``, ``sin``) + multiplicative gating whose
    threshold is computed strictly on the pre-window prefix ``[:history_len]``,
    and prefix-``H`` variance stabilization so variance does not monotonically
    reveal DAG depth.

    Causality guarantee:
        For all ``origin >= history_len`` (every visible post-crop timestamp),
        perturbing ``x[..., origin:]`` leaves ``out[..., :origin]`` bit-exact.
    """

    def __init__(
        self,
        *,
        history_len: int,
        num_hops: int = 2,
        min_lag: int = 1,
        max_lag: int = 16,
        edge_prob: float = 0.55,
        self_weight: float = 0.65,
        mechanisms: Sequence[str] = SUPPORTED_SCM_MECHANISMS,
        gate_gain: float = 2.0,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "CausalLaggedSCMNode",
    ) -> None:
        super().__init__()
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 1:
            raise ValueError(f"history_len must be a positive int, got {history_len!r}.")
        if num_hops < 1 or num_hops > 4:
            raise ValueError(f"num_hops must lie in [1, 4], got {num_hops}.")
        if min_lag < 1 or max_lag < min_lag:
            raise ValueError(f"Require 1 <= min_lag <= max_lag, got ({min_lag}, {max_lag}).")
        if not (0.0 < edge_prob <= 1.0):
            raise ValueError(f"edge_prob must lie in (0, 1], got {edge_prob}.")
        if not (0.0 <= self_weight < 1.0):
            raise ValueError(f"self_weight must lie in [0, 1), got {self_weight}.")
        mech_tuple = tuple(mechanisms)
        if not mech_tuple or any(m not in SUPPORTED_SCM_MECHANISMS for m in mech_tuple):
            raise ValueError(f"Unsupported CausalLaggedSCMNode mechanisms {mechanisms!r}.")
        self.history_len = history_len
        self.num_hops = num_hops
        self.min_lag = min_lag
        self.max_lag = max_lag
        self.edge_prob = float(edge_prob)
        self.self_weight = float(self_weight)
        self.mechanisms = mech_tuple
        self.gate_gain = float(gate_gain)
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Propagate 2-3 hop lagged DAG equations in topological depth order."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name=self.node_name,
        )
        batch_size, channels, total_len = signal.shape
        device = signal.device
        if channels == 1:
            state.data[self.out_key] = signal
            if contract is not None and self.contract_key is not None:
                state.data[self.contract_key] = contract
            return state
        if total_len <= self.history_len:
            raise ValueError(
                f"{self.node_name} signal length {total_len} must exceed history_len={self.history_len}."
            )

        valid_ch = (
            contract.channel_mask
            if contract is not None
            else torch.ones((batch_size, channels), dtype=torch.bool, device=device)
        )  # [B, C]
        obs_in = (
            contract.obs_mask
            if contract is not None
            else torch.ones((batch_size, channels, total_len), dtype=torch.bool, device=device)
        )  # [B, C, H + L]

        # Random per-sample topological order removes fixed channel-index shortcuts.
        topo_perm = torch.argsort(
            torch.rand((batch_size, channels), generator=rng, device=device), dim=-1
        )  # [B, C]
        num_layers = min(self.num_hops + 1, channels)
        base_depths = (torch.arange(channels, device=device) * num_layers) // channels  # [C]
        depths = torch.empty((batch_size, channels), dtype=torch.int64, device=device)  # [B, C]
        depths.scatter_(dim=1, index=topo_perm, src=base_depths[None, :].expand(batch_size, -1))

        # Allowed edges strictly go from smaller depth to larger depth and between valid channels.
        allowed = (
            (depths[:, None, :] < depths[:, :, None])
            & valid_ch[:, :, None]
            & valid_ch[:, None, :]
        )  # [B, C_child, C_parent]
        edge_mask = allowed & (
            torch.rand((batch_size, channels, channels), generator=rng, device=device)
            < self.edge_prob
        )  # [B, C, C]
        raw_weights = (
            torch.randn((batch_size, channels, channels), generator=rng, device=device)
        ) * edge_mask.to(dtype=torch.float32)  # [B, C, C]
        w_norm = raw_weights.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, C, 1]
        has_parent = edge_mask.any(dim=-1, keepdim=True)  # [B, C, 1]
        weights = torch.where(has_parent, raw_weights / w_norm, torch.zeros_like(raw_weights))  # [B, C, C]

        lags = torch.randint(
            self.min_lag,
            self.max_lag + 1,
            (batch_size, channels, channels),
            generator=rng,
            device=device,
            dtype=torch.int64,
        ) * edge_mask.to(dtype=torch.int64)  # [B, C, C]

        mech_ids = torch.randint(
            0, len(self.mechanisms), (batch_size, channels), generator=rng, device=device, dtype=torch.int64
        )  # [B, C]

        # Prefix-H std target keeps channel scale balanced across DAG depths.
        safe_signal = torch.where(obs_in & valid_ch[:, :, None], signal, torch.zeros_like(signal))
        prefix_in = safe_signal[:, :, : self.history_len]  # [B, C, H]
        in_std = prefix_in.std(dim=-1, keepdim=True, unbiased=False)  # [B, C, 1]
        target_std = torch.where(in_std > 1e-4, in_std, torch.ones_like(in_std))  # [B, C, 1]

        out = safe_signal.clone()  # [B, C, H + L]
        out_obs = obs_in.clone()  # [B, C, H + L]
        time_idx = torch.arange(total_len, device=device, dtype=torch.int64)[None, None, :]  # [1, 1, H + L]

        parent_beta = math.sqrt(1.0 - self.self_weight * self.self_weight)

        for depth in range(1, num_layers):
            in_depth = (depths == depth) & valid_ch  # [B, C]
            weighted_sum = torch.zeros((batch_size, channels, total_len), device=device, dtype=out.dtype)  # [B, C, H + L]
            gate_drive = torch.zeros((batch_size, channels, total_len), device=device, dtype=out.dtype)  # [B, C, H + L]
            edge_missing = torch.zeros((batch_size, channels, total_len), device=device, dtype=torch.bool)  # [B, C, H + L]

            # Iterate over parents to avoid allocating [B, C, C, H + L] intermediate tensors.
            for parent_idx in range(channels):
                parent_lags = lags[:, :, parent_idx : parent_idx + 1]  # [B, C, 1]
                raw_t = time_idx - parent_lags  # [B, C, H + L]
                valid_t = raw_t >= 0  # [B, C, H + L]
                clamped_t = raw_t.clamp(min=0)  # [B, C, H + L]

                p_series = out[:, parent_idx, :][:, None, :].expand(-1, channels, -1)  # [B, C, H + L]
                lagged_p = torch.gather(p_series, dim=2, index=clamped_t)  # [B, C, H + L]
                lagged_p = torch.where(valid_t, lagged_p, torch.zeros_like(lagged_p))

                p_obs_src = out_obs[:, parent_idx, :][:, None, :].expand(-1, channels, -1)  # [B, C, H + L]
                lagged_p_obs = torch.gather(p_obs_src, dim=2, index=clamped_t) | ~valid_t  # [B, C, H + L]

                p_weight = weights[:, :, parent_idx : parent_idx + 1]  # [B, C, 1]
                p_edge = edge_mask[:, :, parent_idx : parent_idx + 1]  # [B, C, 1]
                weighted_sum = weighted_sum + p_weight * lagged_p
                gate_drive = gate_drive + torch.where(p_edge, lagged_p, torch.zeros_like(lagged_p))
                edge_missing = edge_missing | (p_edge & ~lagged_p_obs)

            contrib_obs = ~edge_missing  # [B, C, H + L]

            transformed = weighted_sum  # [B, C, H + L]
            if "tanh" in self.mechanisms:
                idx = self.mechanisms.index("tanh")
                transformed = torch.where(
                    (mech_ids == idx)[:, :, None], torch.tanh(weighted_sum), transformed
                )
            if "relu" in self.mechanisms:
                idx = self.mechanisms.index("relu")
                transformed = torch.where(
                    (mech_ids == idx)[:, :, None], F.relu(weighted_sum), transformed
                )
            if "sin" in self.mechanisms:
                idx = self.mechanisms.index("sin")
                transformed = torch.where(
                    (mech_ids == idx)[:, :, None], torch.sin(weighted_sum), transformed
                )
            if "gate" in self.mechanisms:
                idx = self.mechanisms.index("gate")
                # Threshold strictly computed from prefix H (zero future leakage!).
                gate_thresh = torch.median(
                    gate_drive[:, :, : self.history_len], dim=-1, keepdim=True
                ).values  # [B, C, 1]
                gate_prob = torch.sigmoid(self.gate_gain * (gate_drive - gate_thresh))  # [B, C, H + L]
                gated = weighted_sum * gate_prob  # [B, C, H + L]
                transformed = torch.where((mech_ids == idx)[:, :, None], gated, transformed)

            raw_child = self.self_weight * safe_signal + parent_beta * transformed  # [B, C, H + L]
            # Stabilize variance strictly using prefix H stats.
            child_p_std = raw_child[:, :, : self.history_len].std(
                dim=-1, keepdim=True, unbiased=False
            )  # [B, C, 1]
            scale = torch.where(
                child_p_std > 1e-4,
                target_std / child_p_std.clamp(min=1e-4),
                torch.ones_like(child_p_std),
            )  # [B, C, 1]
            stabilized = raw_child * scale  # [B, C, H + L]

            update_mask = (in_depth & has_parent.squeeze(-1))[:, :, None]  # [B, C, 1]
            out = torch.where(update_mask, stabilized, out)
            out_obs = torch.where(update_mask, out_obs & contrib_obs, out_obs)

        state.data[self.out_key] = out
        if contract is not None and self.contract_key is not None:
            # Propagate masks along transitive closure of DAG edges (num_hops <= 4).
            reach = torch.eye(channels, device=device, dtype=torch.bool)[None, :, :].expand(
                batch_size, -1, -1
            ).clone()  # [B, C, C]
            adj_bool = edge_mask  # [B, C, C]
            for _ in range(num_layers - 1):
                reach = reach | (torch.bmm(reach.float(), adj_bool.float()) > 0.0)
            out_target = (reach & contract.target_mask[:, None, :]).any(dim=2)  # [B, C]
            all_known = (~reach | contract.known_future_mask[:, None, :]).all(dim=2)  # [B, C]
            out_known = valid_ch & ~out_target & all_known  # [B, C]
            per_src_cutoff = torch.where(
                reach,
                contract.future_cutoff[:, None, :],
                torch.full((batch_size, channels, channels), total_len, device=device, dtype=torch.int64),
            )  # [B, C, C]
            out_cutoff = torch.where(
                valid_ch,
                per_src_cutoff.amin(dim=2),
                torch.zeros((batch_size, channels), device=device, dtype=torch.int64),
            )  # [B, C]
            state.data[self.contract_key] = contract.replace(
                target_mask=out_target,
                known_future_mask=out_known,
                is_binary=torch.zeros_like(contract.is_binary),
                obs_mask=out_obs & valid_ch[:, :, None],
                future_cutoff=out_cutoff,
            )

        # Strictly process-side DAG provenance (never enters ModelInput).
        state.meta["causal_dag"] = {
            "adjacency": weights,
            "lags": lags,
            "depths": depths,
            "mechanism_names": list(self.mechanisms),
            "mechanism_ids": mech_ids,
            "history_len": self.history_len,
            "num_hops": self.num_hops,
        }
        return state


class CointegrationCouplingNode(ProcessNode):
    """Low-rank common I(1) trends + stationary Blelloch-OU error-correction spreads."""

    def __init__(
        self,
        *,
        rank: int | None = None,
        spread_ratio_range: tuple[float, float] = (0.15, 0.6),
        spread_phi_range: tuple[float, float] = (0.65, 0.94),
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "CointegrationCouplingNode",
    ) -> None:
        super().__init__()
        if rank is not None and rank < 1:
            raise ValueError(f"rank must be >= 1 when provided, got {rank}.")
        gamma_low, gamma_high = validate_range(
            spread_ratio_range, name="spread_ratio_range", positive=True
        )
        phi_low, phi_high = validate_range(
            spread_phi_range, name="spread_phi_range", positive=True
        )
        if phi_high >= 0.99:
            raise ValueError(f"spread_phi_range high must be < 0.99, got {phi_high}.")
        self.rank = rank
        self.spread_ratio_range = (gamma_low, gamma_high)
        self.spread_phi_range = (phi_low, phi_high)
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Couple channels via shared I(1) trends scaled by ``1 / sqrt(H + L)`` + OU spreads."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name=self.node_name,
        )
        batch_size, channels, total_len = signal.shape
        device = signal.device
        if channels == 1:
            state.data[self.out_key] = signal
            if contract is not None and self.contract_key is not None:
                state.data[self.contract_key] = contract
            return state

        rank = self.rank if self.rank is not None else max(1, min(2, channels - 1))
        if rank >= channels:
            raise ValueError(
                f"CointegrationCouplingNode requires rank < channels, got rank={rank}, channels={channels}."
            )
        valid_src = (
            contract.channel_mask
            if contract is not None
            else torch.ones((batch_size, channels), dtype=torch.bool, device=device)
        )  # [B, C]
        safe_signal = (
            torch.where(contract.obs_mask & valid_src[:, :, None], signal, torch.zeros_like(signal))
            if contract is not None
            else signal
        )  # [B, C, H + L]

        # Orthonormal common-trend loading matrix [B, C, rank] (rank < C).
        loadings = _random_orthogonal_batch(batch_size, channels, rank, rng=rng, device=device)  # [B, C, r]
        factor_innov = torch.einsum("bcr,bct->brt", loadings, safe_signal)  # [B, r, H + L]
        # Analytical random-walk scale 1 / sqrt(H + L) (zero whole-window standardization!).
        common_trends = torch.cumsum(factor_innov, dim=-1) / math.sqrt(float(total_len))  # [B, r, H + L]
        trend_part = torch.einsum("bcr,brt->bct", loadings, common_trends)  # [B, C, H + L]

        # Orthogonal complement stationary OU error-correction spread (shared phi keeps nullspace exact).
        proj_back = torch.einsum("bcr,brt->bct", loadings, factor_innov)  # [B, C, H + L]
        orth_innov = safe_signal - proj_back  # [B, C, H + L]
        phi = sample_uniform_range(self.spread_phi_range, (batch_size, 1, 1), rng=rng, device=device)  # [B, 1, 1]
        innov_gain = torch.sqrt((1.0 - phi * phi).clamp(min=1e-4))  # [B, 1, 1]
        spread = blelloch_affine_scan(
            phi.expand(batch_size, channels, total_len),
            innov_gain * orth_innov,
        )  # [B, C, H + L]

        spread_ratio = sample_uniform_range(
            self.spread_ratio_range, (batch_size, 1, 1), rng=rng, device=device
        )  # [B, 1, 1]
        out = trend_part + spread_ratio * spread  # [B, C, H + L]

        state.data[self.out_key] = out
        if contract is not None and self.contract_key is not None:
            active_weights = torch.ones(
                (batch_size, channels, channels), dtype=torch.bool, device=device
            ) & valid_src[:, None, :]
            # Integrate causal cumulative missingness for trend term.
            cum_missing = (
                torch.cumsum((~contract.obs_mask & valid_src[:, :, None]).to(torch.int64), dim=-1) > 0
            )  # [B, C, H + L]
            state.data[self.contract_key] = _propagate_contract_linear_mix(
                contract, active_weights, obs_mask_source=~cum_missing
            )
        state.meta["cointegration"] = {
            "loadings": loadings,
            "rank": rank,
            "spread_ratio": spread_ratio.squeeze(-1).squeeze(-1),
            "spread_phi": phi.squeeze(-1).squeeze(-1),
        }
        return state


class RegimeCouplingNode(ProcessNode):
    """2-state Markov regime switching between weak and strong causal coupling matrices."""

    def __init__(
        self,
        *,
        stay_prob_range: tuple[float, float] = (0.95, 0.995),
        weak_coupling_scale: float = 0.15,
        lag: int = 1,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
        node_name: str = "RegimeCouplingNode",
    ) -> None:
        super().__init__()
        stay_low, stay_high = validate_range(stay_prob_range, name="stay_prob_range", positive=True)
        if stay_high >= 1.0:
            raise ValueError(f"stay_prob_range high must be < 1.0, got {stay_high}.")
        if lag < 0:
            raise ValueError(f"lag must be non-negative, got {lag}.")
        self.stay_prob_range = (stay_low, stay_high)
        self.weak_coupling_scale = float(weak_coupling_scale)
        self.lag = lag
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key
        self.node_name = node_name

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Apply Markov-switched coupling ``A(s_t)`` strictly causally."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name=self.node_name,
        )
        batch_size, channels, total_len = signal.shape
        device = signal.device
        if channels == 1:
            state.data[self.out_key] = signal
            if contract is not None and self.contract_key is not None:
                state.data[self.contract_key] = contract
            return state

        valid_src = (
            contract.channel_mask
            if contract is not None
            else torch.ones((batch_size, channels), dtype=torch.bool, device=device)
        )  # [B, C]
        safe_signal = (
            torch.where(contract.obs_mask & valid_src[:, :, None], signal, torch.zeros_like(signal))
            if contract is not None
            else signal
        )  # [B, C, H + L]

        stay0 = sample_uniform_range(self.stay_prob_range, (batch_size,), rng=rng, device=device)  # [B]
        stay1 = sample_uniform_range(self.stay_prob_range, (batch_size,), rng=rng, device=device)  # [B]
        trans = torch.stack(
            [
                torch.stack([stay0, 1.0 - stay0], dim=-1),
                torch.stack([1.0 - stay1, stay1], dim=-1),
            ],
            dim=-2,
        )  # [B, 2, 2]
        init_state = torch.randint(
            0, 2, (batch_size,), generator=rng, device=device, dtype=torch.int64
        )  # [B]
        regimes = parallel_markov_chain(trans, init_state, total_len, rng=rng)  # [B, H + L]

        eye = torch.eye(channels, device=device, dtype=torch.float32)[None, :, :]  # [1, C, C]
        off_noise = torch.randn((batch_size, channels, channels), generator=rng, device=device)
        mat0 = eye + self.weak_coupling_scale * off_noise  # [B, C, C]
        mat0 = mat0 / mat0.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, C, C]
        mat1 = _random_orthogonal_batch(batch_size, channels, channels, rng=rng, device=device)  # [B, C, C]

        mat0 = torch.where(valid_src[:, None, :], mat0, torch.zeros_like(mat0))
        mat1 = torch.where(valid_src[:, None, :], mat1, torch.zeros_like(mat1))

        shifted = _causal_shift(safe_signal, self.lag)  # [B, C, H + L]
        out0 = torch.einsum("bck,bkt->bct", mat0, shifted)  # [B, C, H + L]
        out1 = torch.einsum("bck,bkt->bct", mat1, shifted)  # [B, C, H + L]
        out = torch.where((regimes == 1)[:, None, :], out1, out0)  # [B, C, H + L]

        state.data[self.out_key] = out
        if contract is not None and self.contract_key is not None:
            shifted_obs = _causal_shift_bool(contract.obs_mask, self.lag, fill=True)  # [B, C, H + L]
            active_weights = (mat0 != 0.0) | (mat1 != 0.0)  # [B, C, C]
            state.data[self.contract_key] = _propagate_contract_linear_mix(
                contract, active_weights, obs_mask_source=shifted_obs
            )
        state.meta["regime_coupling"] = {
            "matrix_0": mat0,
            "matrix_1": mat1,
            "stay_prob_0": stay0,
            "stay_prob_1": stay1,
            "lag": self.lag,
        }
        return state


class HistoryCropNode(ProcessNode):
    """Crop ``[B, C, H + L] -> [B, C, L]`` once after coupling and shift contract."""

    def __init__(
        self,
        *,
        history_len: int,
        in_key: str = "latent",
        out_key: str = "latent",
        contract_key: str | None = "channel_contract",
    ) -> None:
        super().__init__()
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 0:
            raise ValueError(f"history_len must be a non-negative int, got {history_len!r}.")
        self.history_len = history_len
        self.in_key = in_key
        self.out_key = out_key
        self.contract_key = contract_key

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Remove leading ``history_len`` samples and shift contract cutoffs."""
        self._record_seed(state, rng)
        signal, contract = _extract_coupling_input(
            state,
            in_key=self.in_key,
            contract_key=self.contract_key,
            name="HistoryCropNode",
        )
        total_len = int(signal.shape[2])
        if total_len <= self.history_len:
            raise ValueError(
                f"HistoryCropNode signal length {total_len} must exceed history_len={self.history_len}."
            )
        cropped_len = total_len - self.history_len
        state.data[self.out_key] = signal[:, :, self.history_len :]  # [B, C, L]
        if contract is not None and self.contract_key is not None:
            new_obs = contract.obs_mask[:, :, self.history_len :]  # [B, C, L]
            new_origin = (contract.origin - self.history_len).clamp(min=0, max=cropped_len)  # [B]
            new_cutoff = (contract.future_cutoff - self.history_len).clamp(
                min=0, max=cropped_len
            )  # [B, C]
            state.data[self.contract_key] = contract.replace(
                obs_mask=new_obs,
                origin=new_origin,
                future_cutoff=new_cutoff,
            )
        return state
