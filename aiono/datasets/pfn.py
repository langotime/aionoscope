"""TabPFN-style episodic in-context sampler over domain-agnostic ``SignalSCMNode``.

For each episode (deterministically keyed by ``(master_seed, epoch, episode_id)``,
worker- and DDP-safe):
  1. Samples ``num_classes >= 2`` independent :class:`SignalSCMRecipe` DAGs.
  2. Draws ``context_shots_per_class`` and ``query_shots_per_class`` independent
     realizations per recipe with fresh innovation seeds, random phases, and
     independent noise floors.
  3. Crops pre-window history via ``HistoryCropNode``, shuffles context and query
     shot order deterministically per episode (so slot order never leaks labels),
     and applies the causal ``ViewChain`` ONCE across each shuffled split (so
     batch-scalar view parameters such as dropout ``block_length`` can never
     create class-conditional shortcuts).
  4. Strips all process metadata, labels, and recipes behind strict allowlisted
     :class:`ModelInput` objects inside a frozen :class:`PFNEpisode`, keeping
     ``query_labels`` and ``episode_meta`` strictly evaluator-only.

Lean: ``lean/Aiono/Spectral/RF.lean`` (``pfn_episode_sum_perm_invariance``).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..core.grouped_adapter import GroupedForecastBatch, to_grouped_forecast_batch
from ..core.rng import rng_derive_seed
from ..core.types import ChannelContract, LatentState, ModelInput, Observation
from ..processes.coupling import HistoryCropNode
from ..processes.graph import ProcessState
from ..processes.signal_scm import SignalSCMNode, SignalSCMRecipe
from ..views.artifacts import (
    CorrelatedDropoutView,
    PersistentSampleHoldView,
    VariatePermutationView,
)
from ..views.base import View, ViewChain
from ..views.channel import AcousticChannelView
from ..views.dense import DenseLatentView
from ..views.v2_views import CausalTimeWarpView

if TYPE_CHECKING:
    from ..presets import BuiltPreset, PresetConfig

_SIGNAL_SCM_NOISE_FLOOR_KEY = "signal_scm_noise_floor_std"


def _require_int(value: Any, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _concat_contracts(contracts: list[ChannelContract]) -> ChannelContract:
    if len(contracts) == 1:
        return contracts[0]
    has_cat = all(c.is_categorical is not None for c in contracts)
    return ChannelContract(
        channel_mask=torch.cat([c.channel_mask for c in contracts], dim=0),
        target_mask=torch.cat([c.target_mask for c in contracts], dim=0),
        known_future_mask=torch.cat([c.known_future_mask for c in contracts], dim=0),
        is_binary=torch.cat([c.is_binary for c in contracts], dim=0),
        obs_mask=torch.cat([c.obs_mask for c in contracts], dim=0),
        origin=torch.cat([c.origin for c in contracts], dim=0),
        future_cutoff=torch.cat([c.future_cutoff for c in contracts], dim=0),
        is_categorical=(
            torch.cat([c.is_categorical for c in contracts if c.is_categorical is not None], dim=0)
            if has_cat
            else None
        ),
    )


def _crop_and_view(
    latents: list[LatentState],
    labels: list[int],
    *,
    node_name: str,
    history_len: int,
    view_chain: View,
    shuffle_seed: int,
    view_seed: int,
    device: torch.device,
) -> tuple[Observation, torch.Tensor, torch.Tensor]:
    """Concatenate class shots, shuffle deterministically, crop history, and apply causal views."""
    all_x = torch.cat([st.latent for st in latents if st.latent is not None], dim=0)  # [N, C, H+L]
    all_c = _concat_contracts([st.contract for st in latents if st.contract is not None])
    all_nf = torch.cat(
        [st.meta["tier1_params"][node_name][_SIGNAL_SCM_NOISE_FLOOR_KEY] for st in latents],
        dim=0,
    )  # [N]
    y_vec = torch.tensor(labels, device=device, dtype=torch.int64)  # [N]
    num_shots = int(all_x.shape[0])

    # Shuffle BEFORE running view_chain so batch-scalar view parameters cannot leak class identity.
    shuf_rng = torch.Generator(device=device).manual_seed(shuffle_seed)
    perm = torch.randperm(num_shots, generator=shuf_rng, device=device, dtype=torch.int64)
    all_x = all_x.index_select(0, perm)
    all_c = all_c.slice_batch(perm)
    all_nf = all_nf.index_select(0, perm)
    y_vec = y_vec.index_select(0, perm)

    p_state = ProcessState(
        batch_size=num_shots,
        device=device,
        data={"latent": all_x, "channel_contract": all_c},
        y={},
        meta={
            "process": node_name,
            "representation": "signal",
            "saw_text": False,
            "tier1_params": {
                node_name: {
                    "representation": "signal",
                    _SIGNAL_SCM_NOISE_FLOOR_KEY: all_nf,
                    "saw_text": False,
                }
            },
        },
    )
    cropper = HistoryCropNode(history_len=history_len, events_key=None)
    cropped = cropper.forward(p_state, rng=torch.Generator(device=device).manual_seed(view_seed))
    latent_cropped = LatentState(
        centers=torch.empty((num_shots, 0), device=device, dtype=torch.float32),
        latent=cropped.data["latent"],
        events=None,
        y={},
        meta=cropped.meta,
        contract=cropped.data["channel_contract"],
    )
    obs = view_chain(latent_cropped, rng=torch.Generator(device=device).manual_seed(view_seed))
    return obs, y_vec, perm


def _default_pfn_view_chain(
    *,
    seq_len: int,
    colored_noise_prob: float,
    artifact_profile: Literal["none", "light", "full"],
) -> ViewChain:
    steps: list[Any] = [
        DenseLatentView(),
        AcousticChannelView(
            add_awgn=True,
            colored_noise_prob=colored_noise_prob,
            noise_floor_meta_key=_SIGNAL_SCM_NOISE_FLOOR_KEY,
        ),
    ]
    if artifact_profile == "light":
        steps.extend(
            [
                CorrelatedDropoutView(
                    point_dropout_prob=0.05, block_prob=0.15, block_length=min(8, seq_len)
                ),
                PersistentSampleHoldView(hold_prob=0.05),
            ]
        )
    elif artifact_profile == "full":
        steps.extend(
            [
                CausalTimeWarpView(warp_prob=0.20),
                CorrelatedDropoutView(
                    point_dropout_prob=0.08,
                    block_prob=0.25,
                    block_length=min(12, seq_len),
                    outage_prob=0.10,
                    outage_length=min(8, seq_len),
                ),
                PersistentSampleHoldView(hold_prob=0.10),
            ]
        )
    return ViewChain(*steps)


@dataclass(frozen=True)
class PFNEpisode:
    """Frozen episodic batch separating allowlisted model inputs from evaluator ground truth.

    Model-facing fields:
      - ``context_inputs``: ``ModelInput`` with ``x`` shaped ``[B * N_ctx, C, L]``
      - ``query_inputs``: ``ModelInput`` with ``x`` shaped ``[B * N_qry, C, L]``
      - ``context_labels``: ``int64[B, N_ctx]``
      - ``grouped_context`` / ``grouped_query``: optional ``GroupedForecastBatch``

    Evaluator-only fields (MUST NOT be passed to the model):
      - ``query_labels``: ``int64[B, N_qry]``
      - ``episode_meta``: recipe fingerprints, serialized recipes, seeds, shuffle
        permutations, and ``saw_text=False`` / ``synthetic_in_distribution_only=True``.
    """

    context_inputs: ModelInput
    query_inputs: ModelInput
    context_labels: torch.Tensor  # int64[B, N_ctx]
    query_labels: torch.Tensor  # int64[B, N_qry] (evaluator-only!)
    episode_meta: dict[str, Any]
    grouped_context: GroupedForecastBatch | None = None
    grouped_query: GroupedForecastBatch | None = None


class PFNEpisodeSampler(IterableDataset[PFNEpisode]):
    """Deterministic, worker- and DDP-safe TabPFN-style episodic sampler for signals."""

    def __init__(
        self,
        *,
        signal_scm: SignalSCMNode,
        num_classes: int = 4,
        context_shots_per_class: int = 4,
        query_shots_per_class: int = 4,
        episodes_per_batch: int = 1,
        view_chain: View | None = None,
        colored_noise_prob: float = 0.5,
        artifact_profile: Literal["none", "light", "full"] = "light",
        permute_channels: bool = False,
        master_seed: int = 0,
        epoch: int = 0,
        rank: int = 0,
        world_size: int = 1,
        max_batches: int | None = None,
        device: torch.device | str = "cpu",
        require_streaming: bool | None = None,
        include_grouped: bool = False,
        grouped_context_len: int | None = None,
        grouped_horizon: int | None = None,
        random_phase: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(signal_scm, SignalSCMNode):
            raise TypeError(
                f"signal_scm must be a SignalSCMNode, got {type(signal_scm).__name__}."
            )
        self.signal_scm = signal_scm
        self.num_classes = _require_int(num_classes, name="num_classes", minimum=2)
        self.context_shots_per_class = _require_int(
            context_shots_per_class, name="context_shots_per_class", minimum=1
        )
        self.query_shots_per_class = _require_int(
            query_shots_per_class, name="query_shots_per_class", minimum=1
        )
        self.episodes_per_batch = _require_int(
            episodes_per_batch, name="episodes_per_batch", minimum=1
        )
        self.master_seed = _require_int(master_seed, name="master_seed", minimum=0)
        self.epoch = _require_int(epoch, name="epoch", minimum=0)
        self.world_size = _require_int(world_size, name="world_size", minimum=1)
        self.rank = _require_int(rank, name="rank", minimum=0)
        if self.rank >= self.world_size:
            raise ValueError(
                f"rank ({self.rank}) must satisfy 0 <= rank < world_size ({self.world_size})."
            )
        if max_batches is not None:
            _require_int(max_batches, name="max_batches", minimum=1)
        self.max_batches = max_batches
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        if artifact_profile not in ("none", "light", "full"):
            raise ValueError(
                f"artifact_profile must be 'none', 'light', or 'full', got {artifact_profile!r}."
            )
        if not isinstance(include_grouped, bool):
            raise TypeError(
                f"include_grouped must be a bool, got {type(include_grouped).__name__}."
            )
        if not isinstance(random_phase, bool):
            raise TypeError(f"random_phase must be a bool, got {type(random_phase).__name__}.")
        self.random_phase = random_phase
        self.require_streaming = (
            (signal_scm.contract_mode == "streaming_ssl")
            if require_streaming is None
            else bool(require_streaming)
        )
        if self.require_streaming and signal_scm.contract_mode != "streaming_ssl":
            raise ValueError(
                "require_streaming=True requires SignalSCMNode(contract_mode='streaming_ssl')."
            )
        self.include_grouped = include_grouped
        if include_grouped:
            if grouped_context_len is None or grouped_horizon is None:
                raise ValueError(
                    "include_grouped=True requires explicit grouped_context_len and grouped_horizon."
                )
            _require_int(grouped_context_len, name="grouped_context_len", minimum=1)
            _require_int(grouped_horizon, name="grouped_horizon", minimum=1)
            if grouped_context_len + grouped_horizon > signal_scm.seq_len:
                raise ValueError(
                    f"grouped_context_len ({grouped_context_len}) + grouped_horizon "
                    f"({grouped_horizon}) exceeds seq_len ({signal_scm.seq_len})."
                )
        self.grouped_context_len = grouped_context_len
        self.grouped_horizon = grouped_horizon

        self.permute_channels = bool(permute_channels)
        self.view_chain: View = (
            view_chain
            if view_chain is not None
            else _default_pfn_view_chain(
                seq_len=signal_scm.seq_len,
                colored_noise_prob=colored_noise_prob,
                artifact_profile=artifact_profile,
            )
        )

    def _sample_single_episode(
        self,
        *,
        episode_id: int,
        epoch: int,
        device: torch.device,
    ) -> tuple[
        Observation,
        Observation,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        ep_seed = rng_derive_seed(self.master_seed, epoch, episode_id)
        recipes: list[SignalSCMRecipe] = []
        ctx_latents: list[LatentState] = []
        qry_latents: list[LatentState] = []
        ctx_labels_list: list[int] = []
        qry_labels_list: list[int] = []
        recipe_seeds: list[int] = []

        for cls_idx in range(self.num_classes):
            r_seed = rng_derive_seed(ep_seed, 1, cls_idx)
            recipe = self.signal_scm.sample_recipe(recipe_seed=r_seed)
            recipes.append(recipe)
            recipe_seeds.append(r_seed)

            ctx_seed = rng_derive_seed(ep_seed, 2, cls_idx)
            qry_seed = rng_derive_seed(ep_seed, 3, cls_idx)
            ctx_rng = torch.Generator(device=device).manual_seed(ctx_seed)
            qry_rng = torch.Generator(device=device).manual_seed(qry_seed)

            ctx_st = self.signal_scm.forward_from_recipe(
                recipe,
                batch_size=self.context_shots_per_class,
                device=device,
                rng=ctx_rng,
                random_phase=self.random_phase,
                recipe_id=cls_idx,
            )
            qry_st = self.signal_scm.forward_from_recipe(
                recipe,
                batch_size=self.query_shots_per_class,
                device=device,
                rng=qry_rng,
                random_phase=self.random_phase,
                recipe_id=cls_idx,
            )
            ctx_latents.append(ctx_st)
            qry_latents.append(qry_st)
            ctx_labels_list.extend([cls_idx] * self.context_shots_per_class)
            qry_labels_list.extend([cls_idx] * self.query_shots_per_class)

        ctx_shuf_seed = rng_derive_seed(ep_seed, 4, 0)
        qry_shuf_seed = rng_derive_seed(ep_seed, 4, 1)
        ctx_view_seed = rng_derive_seed(ep_seed, 5, 0)
        qry_view_seed = rng_derive_seed(ep_seed, 5, 1)

        ep_view_chain: View = self.view_chain
        ep_channel_perm: torch.Tensor | None = None
        if self.permute_channels and self.signal_scm.total_channels > 1:
            # Share one episode-level permutation across context and query so channel identity stays aligned.
            perm_rng = torch.Generator(device=device).manual_seed(rng_derive_seed(ep_seed, 6, 0))
            ep_channel_perm = torch.randperm(
                self.signal_scm.total_channels, generator=perm_rng, device=device, dtype=torch.int64
            )
            ep_view_chain = ViewChain(
                self.view_chain, VariatePermutationView(fixed_perm=ep_channel_perm)
            )

        ctx_obs, ctx_y, ctx_perm = _crop_and_view(
            ctx_latents,
            ctx_labels_list,
            node_name=self.signal_scm.node_name,
            history_len=self.signal_scm.history_len,
            view_chain=ep_view_chain,
            shuffle_seed=ctx_shuf_seed,
            view_seed=ctx_view_seed,
            device=device,
        )
        qry_obs, qry_y, qry_perm = _crop_and_view(
            qry_latents,
            qry_labels_list,
            node_name=self.signal_scm.node_name,
            history_len=self.signal_scm.history_len,
            view_chain=ep_view_chain,
            shuffle_seed=qry_shuf_seed,
            view_seed=qry_view_seed,
            device=device,
        )
        ep_info: dict[str, Any] = {
            "episode_id": episode_id,
            "episode_seed": ep_seed,
            "recipe_seeds": recipe_seeds,
            "recipe_fingerprints": [r.fingerprint() for r in recipes],
            "recipes": [r.to_dict() for r in recipes],
            "context_shuffle_perm": ctx_perm.detach().clone(),
            "query_shuffle_perm": qry_perm.detach().clone(),
            "channel_perm": (
                ep_channel_perm.detach().clone() if ep_channel_perm is not None else None
            ),
            "context_view_seed": ctx_view_seed,
            "query_view_seed": qry_view_seed,
        }
        return ctx_obs, qry_obs, ctx_y, qry_y, ep_info

    def sample_episode(
        self,
        *,
        episode_id: int,
        epoch: int | None = None,
        batch_size: int | None = None,
        device: torch.device | str | None = None,
    ) -> PFNEpisode:
        """Deterministically sample a batch of ``batch_size`` PFN episodes."""
        _require_int(episode_id, name="episode_id", minimum=0)
        eff_epoch = self.epoch if epoch is None else _require_int(epoch, name="epoch", minimum=0)
        eff_bs = (
            self.episodes_per_batch
            if batch_size is None
            else _require_int(batch_size, name="batch_size", minimum=1)
        )
        eff_device = (
            self.device
            if device is None
            else (device if isinstance(device, torch.device) else torch.device(device))
        )

        ctx_obs_list: list[Observation] = []
        qry_obs_list: list[Observation] = []
        ctx_y_list: list[torch.Tensor] = []
        qry_y_list: list[torch.Tensor] = []
        ep_infos: list[dict[str, Any]] = []

        for offset in range(eff_bs):
            eid = episode_id + offset
            co, qo, cy, qy, info = self._sample_single_episode(
                episode_id=eid, epoch=eff_epoch, device=eff_device
            )
            ctx_obs_list.append(co)
            qry_obs_list.append(qo)
            ctx_y_list.append(cy)
            qry_y_list.append(qy)
            ep_infos.append(info)

        def _merge_obs(obs_list: list[Observation]) -> Observation:
            if len(obs_list) == 1:
                return obs_list[0]
            has_fitted = False
            has_dropped = False
            for obs in obs_list:
                meta = obs.meta if isinstance(obs.meta, dict) else {}
                if meta.get("firewall_has_origin_fitted_transform") is True:
                    has_fitted = True
                if meta.get("contract_dropped") is True:
                    has_dropped = True
                views = meta.get("views")
                view_entries = (
                    [v for v in views if isinstance(v, dict)]
                    if isinstance(views, list)
                    else ([meta] if meta.get("view") is not None else [])
                )
                for entry in view_entries:
                    if (
                        entry.get("firewall_has_origin_fitted_transform") is True
                        or entry.get("view") in ("NormalizeView", "ComplexPowerNormalizeView")
                        or (entry.get("view") == "ECGLeadsView" and entry.get("causal_only") is False)
                        or (
                            entry.get("view") == "TargetEncodeCategoricalView"
                            and entry.get("mode") == "history_only"
                        )
                    ):
                        has_fitted = True
                    if entry.get("contract_dropped") is True:
                        has_dropped = True
            merged_meta: dict[str, Any] = {
                "process": {"process": self.signal_scm.node_name, "saw_text": False}
            }
            if has_fitted:
                merged_meta["firewall_has_origin_fitted_transform"] = True
            if has_dropped:
                merged_meta["contract_dropped"] = True
            contracts = [o.contract for o in obs_list]
            if all(c is None for c in contracts):
                merged_contract: ChannelContract | None = None
            elif any(c is None for c in contracts):
                raise ValueError(
                    "PFNEpisodeSampler received mixed contract / contractless observations across episodes."
                )
            else:
                merged_contract = _concat_contracts(
                    [c for c in contracts if c is not None]
                )
            return Observation(
                x=torch.cat([o.x for o in obs_list], dim=0),
                y={},
                meta=merged_meta,
                contract=merged_contract,
            )

        merged_ctx = _merge_obs(ctx_obs_list)
        merged_qry = _merge_obs(qry_obs_list)
        ctx_labels = torch.stack(ctx_y_list, dim=0)  # [B, N_ctx]
        qry_labels = torch.stack(qry_y_list, dim=0)  # [B, N_qry]

        # Always zero-fill public ModelInputs so dropout masks do not inject NaNs when include_grouped=True.
        ctx_mi = ModelInput.from_observation(
            merged_ctx,
            mask_unavailable=True,
            unavailable_fill="zero",
            require_streaming=self.require_streaming,
        )
        qry_mi = ModelInput.from_observation(
            merged_qry,
            mask_unavailable=True,
            unavailable_fill="zero",
            require_streaming=self.require_streaming,
        )

        grouped_ctx: GroupedForecastBatch | None = None
        grouped_qry: GroupedForecastBatch | None = None
        if self.include_grouped:
            assert self.grouped_context_len is not None and self.grouped_horizon is not None
            ctx_mi_nan = ModelInput.from_observation(
                merged_ctx,
                mask_unavailable=True,
                unavailable_fill="nan",
                require_streaming=self.require_streaming,
            )
            qry_mi_nan = ModelInput.from_observation(
                merged_qry,
                mask_unavailable=True,
                unavailable_fill="nan",
                require_streaming=self.require_streaming,
            )
            grouped_ctx = to_grouped_forecast_batch(
                ctx_mi_nan,
                context_len=self.grouped_context_len,
                horizon=self.grouped_horizon,
                binary_mode="declared",
                norm_scope="none",
                unavailable_fill="nan",
                streaming=self.require_streaming,
            )
            grouped_qry = to_grouped_forecast_batch(
                qry_mi_nan,
                context_len=self.grouped_context_len,
                horizon=self.grouped_horizon,
                binary_mode="declared",
                norm_scope="none",
                unavailable_fill="nan",
                streaming=self.require_streaming,
            )

        episode_meta: dict[str, Any] = {
            "master_seed": self.master_seed,
            "epoch": eff_epoch,
            "episode_ids": [info["episode_id"] for info in ep_infos],
            "num_classes": self.num_classes,
            "context_shots_per_class": self.context_shots_per_class,
            "query_shots_per_class": self.query_shots_per_class,
            "episodes": ep_infos,
            "saw_text": False,
            "synthetic_in_distribution_only": True,
        }
        return PFNEpisode(
            context_inputs=ctx_mi,
            query_inputs=qry_mi,
            context_labels=ctx_labels,
            query_labels=qry_labels,
            episode_meta=episode_meta,
            grouped_context=grouped_ctx,
            grouped_query=grouped_qry,
        )

    def __iter__(self) -> Iterator[PFNEpisode]:
        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        num_workers = 1 if worker_info is None else worker_info.num_workers
        local_batch_idx = worker_id
        while self.max_batches is None or local_batch_idx < self.max_batches:
            global_batch_id = self.rank + local_batch_idx * self.world_size
            base_episode_id = global_batch_id * self.episodes_per_batch
            yield self.sample_episode(episode_id=base_episode_id, epoch=self.epoch)
            local_batch_idx += num_workers


def build_pfn_episode_sampler(
    preset: BuiltPreset | PresetConfig | str = "foundational_pfn_in_context",
    *,
    seed: int = 0,
    epoch: int = 0,
    rank: int = 0,
    world_size: int = 1,
    max_batches: int | None = None,
    device: torch.device | str = "cpu",
    include_grouped: bool = False,
    grouped_context_len: int | None = None,
    grouped_horizon: int | None = None,
    **overrides: Any,
) -> PFNEpisodeSampler:
    """Build a :class:`PFNEpisodeSampler` from a ``foundational_pfn_in_context`` preset."""
    from ..presets import BuiltPreset, PresetConfig, build_preset, get_preset_config

    if isinstance(preset, str):
        cfg = get_preset_config(preset, **overrides)
        built = build_preset(cfg)
    elif isinstance(preset, PresetConfig):
        if overrides:
            raise ValueError("Pass overrides only when specifying preset by name.")
        built = build_preset(preset)
        cfg = built.config
    elif isinstance(preset, BuiltPreset):
        if overrides:
            raise ValueError("Pass overrides only when specifying preset by name.")
        built = preset
        cfg = built.config
    else:
        raise TypeError(
            f"preset must be str, PresetConfig, or BuiltPreset, got {type(preset).__name__}."
        )

    if cfg.name != "foundational_pfn_in_context":
        raise ValueError(
            f"build_pfn_episode_sampler expects preset 'foundational_pfn_in_context', "
            f"got {cfg.name!r}."
        )
    kw = cfg.kwargs
    node = SignalSCMNode(
        seq_len=int(kw["seq_len"]),
        history_len=int(kw["history_len"]),
        channels=int(kw["channels"]),
        depth=int(kw["depth"]),
        max_fir_taps=int(kw["max_fir_taps"]),
        max_lag=int(kw["max_lag"]),
        resonator_r_range=(float(kw["resonator_r_range"][0]), float(kw["resonator_r_range"][1])),
        resonator_decay_tol=float(kw["resonator_decay_tol"]),
        snr_db_range=(float(kw["snr_db_range"][0]), float(kw["snr_db_range"][1])),
        noise_floor_std_range=(
            float(kw["noise_floor_std_range"][0]),
            float(kw["noise_floor_std_range"][1]),
        ),
        contract_mode="streaming_ssl",
        rows_per_recipe=1,
        emit_labels=False,
    )
    return PFNEpisodeSampler(
        signal_scm=node,
        num_classes=int(kw["num_classes"]),
        context_shots_per_class=int(kw["context_shots_per_class"]),
        query_shots_per_class=int(kw["query_shots_per_class"]),
        episodes_per_batch=int(kw["episodes_per_batch"]),
        colored_noise_prob=float(kw["colored_noise_prob"]),
        artifact_profile=str(kw["artifact_profile"]),  # type: ignore[arg-type]
        permute_channels=bool(kw["permute_channels"]),
        master_seed=seed,
        epoch=epoch,
        rank=rank,
        world_size=world_size,
        max_batches=max_batches,
        device=device,
        require_streaming=True,
        include_grouped=include_grouped,
        grouped_context_len=grouped_context_len,
        grouped_horizon=grouped_horizon,
    )


__all__ = [
    "PFNEpisode",
    "PFNEpisodeSampler",
    "build_pfn_episode_sampler",
]
