from __future__ import annotations

import pytest
import torch

from aiono import (
    BaselineWanderView,
    ChannelContract,
    ClippingView,
    CurriculumProcess,
    CurriculumSchedule,
    DenseLatentView,
    ECGLeadsView,
    EventImpulseView,
    EventSchema,
    EventStreamView,
    GaussianNoiseView,
    KernelConvView,
    LatentState,
    LinearTrendView,
    MissingnessView,
    ModelInput,
    NormalizeView,
    Observation,
    ProcessGraph,
    ProcessOp,
    ProcessState,
    SamplingAggregationView,
    SineWaveView,
    SynthPipeline,
    UniformNoiseView,
    UnitsAbsoluteView,
    UnitsPercentOfCapacityView,
    ViewChain,
)
from aiono.core.events import EventBatch


class _DenseMultivariateNode(ProcessOp):
    """Emit a deterministic multivariate tensor [B, C, L] and ChannelContract."""

    def __init__(self, *, channels: int, seq_len: int, contract: ChannelContract | None) -> None:
        super().__init__()
        self.channels = channels
        self.seq_len = seq_len
        self.contract = contract

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        base = torch.arange(
            state.batch_size * self.channels * self.seq_len,
            device=state.device,
            dtype=torch.float32,
        ).reshape(state.batch_size, self.channels, self.seq_len)  # [B, C, L]
        state.data["latent"] = base
        if self.contract is not None:
            state.data["channel_contract"] = self.contract
        return state


class _ContractSubclass(ChannelContract):
    pass


def test_channel_contract_validation_and_helpers() -> None:
    device = torch.device("cpu")
    contract = ChannelContract.default_univariate(
        batch_size=4, channels=3, seq_len=16, device=device
    )
    assert contract.channel_mask.shape == (4, 3)
    assert contract.obs_mask.shape == (4, 3, 16)
    assert contract.origin.shape == (4,)
    assert torch.all(contract.origin == 16)
    assert torch.all(contract.future_cutoff == 16)

    with pytest.raises(TypeError, match="must be an int"):
        ChannelContract.default_univariate(True, 3, 16, device)  # type: ignore[arg-type]

    sliced = contract.slice_batch(torch.tensor([1, 3], dtype=torch.int64))
    assert sliced.channel_mask.shape == (2, 3)
    assert sliced.obs_mask.shape == (2, 3, 16)
    assert sliced.origin.shape == (2,)

    bool_sliced = contract.slice_batch(torch.tensor([True, False, True, False]))
    assert bool_sliced.channel_mask.shape == (2, 3)

    updated = contract.replace(origin=torch.tensor([4, 8, 12, 16], dtype=torch.int64))
    assert updated.origin.tolist() == [4, 8, 12, 16]
    assert contract.origin.tolist() == [16, 16, 16, 16]

    bad_channel_mask = contract.channel_mask.clone()
    bad_channel_mask[0, 0] = False
    with pytest.raises(ValueError, match="target_mask must be a subset"):
        contract.replace(channel_mask=bad_channel_mask)

    target_mask = torch.tensor([[True, False, False]] * 4, dtype=torch.bool)
    known_future = torch.tensor([[True, False, False]] * 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="disjoint from target_mask"):
        contract.replace(target_mask=target_mask, known_future_mask=known_future)

    known_outside = torch.tensor([[False, True, False]] * 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="known_future_mask must be a subset"):
        contract.replace(
            channel_mask=torch.tensor([[True, False, True]] * 4, dtype=torch.bool),
            target_mask=target_mask,
            known_future_mask=known_outside,
        )

    with pytest.raises(ValueError, match="origin values must lie"):
        contract.replace(origin=torch.tensor([0, 1, 17, 2], dtype=torch.int64))
    with pytest.raises(ValueError, match="future_cutoff values must lie"):
        bad_cutoff = contract.future_cutoff.clone()
        bad_cutoff[0, 0] = -1
        contract.replace(future_cutoff=bad_cutoff)

    with pytest.raises(ValueError, match="torch.bool"):
        contract.replace(is_binary=torch.zeros((4, 3), dtype=torch.float32))
    with pytest.raises(ValueError, match="torch.int64"):
        contract.replace(origin=torch.zeros((4,), dtype=torch.int32))


def test_channel_contract_permute_channels_and_validation() -> None:
    device = torch.device("cpu")
    obs_mask = torch.ones((2, 3, 4), dtype=torch.bool, device=device)
    obs_mask[0, 0, 1] = False
    obs_mask[1, 2, 3] = False
    contract = ChannelContract(
        channel_mask=torch.tensor([[True, True, False], [True, False, True]], device=device),
        target_mask=torch.tensor([[True, False, False], [False, False, True]], device=device),
        known_future_mask=torch.tensor([[False, True, False], [True, False, False]], device=device),
        is_binary=torch.tensor([[False, True, False], [True, False, False]], device=device),
        obs_mask=obs_mask,
        origin=torch.tensor([2, 3], dtype=torch.int64, device=device),
        future_cutoff=torch.tensor([[2, 4, 0], [4, 0, 3]], dtype=torch.int64, device=device),
    )
    perm = torch.tensor([[2, 0, 1], [1, 2, 0]], dtype=torch.int64, device=device)
    permuted = contract.permute_channels(perm)
    assert permuted.channel_mask.tolist() == [[False, True, True], [False, True, True]]
    assert permuted.target_mask.tolist() == [[False, True, False], [False, True, False]]
    assert permuted.known_future_mask.tolist() == [[False, False, True], [False, False, True]]
    assert permuted.is_binary.tolist() == [[False, False, True], [False, False, True]]
    assert permuted.future_cutoff.tolist() == [[0, 2, 4], [0, 3, 4]]
    assert torch.equal(permuted.origin, contract.origin)
    assert not bool(permuted.obs_mask[0, 1, 1].item())
    assert not bool(permuted.obs_mask[1, 1, 3].item())

    with pytest.raises(ValueError, match="permutation"):
        contract.permute_channels(torch.tensor([[0, 0, 1], [0, 1, 2]], dtype=torch.int64))
    with pytest.raises(ValueError, match="permutation"):
        contract.permute_channels(torch.tensor([[0, 1, 3], [0, 1, 2]], dtype=torch.int64))
    with pytest.raises(ValueError, match="int64"):
        contract.permute_channels(torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int32))
    with pytest.raises(ValueError, match="shape"):
        contract.permute_channels(torch.tensor([0, 1, 2], dtype=torch.int64))


def test_model_input_allowlist_firewall_and_availability_masking() -> None:
    device = torch.device("cpu")
    x = torch.arange(1, 2 * 3 * 12 + 1, device=device, dtype=torch.float32).reshape(2, 3, 12)
    obs_mask = torch.ones((2, 3, 12), dtype=torch.bool, device=device)
    obs_mask[0, 0, 2] = False
    x[0, 0, 2] = float("nan")

    contract = ChannelContract(
        channel_mask=torch.tensor([[True, True, False], [True, True, True]], device=device),
        target_mask=torch.tensor([[True, False, False], [True, False, False]], device=device),
        known_future_mask=torch.tensor([[False, True, False], [False, True, False]], device=device),
        is_binary=torch.zeros((2, 3), dtype=torch.bool, device=device),
        obs_mask=obs_mask,
        origin=torch.tensor([6, 8], dtype=torch.int64, device=device),
        future_cutoff=torch.tensor([[6, 10, 12], [8, 12, 8]], dtype=torch.int64, device=device),
    )
    obs = Observation(
        x=x,
        y={"secret_causal_role": torch.tensor([1, 0])},
        meta={"process": {"dag_edges": [(0, 1)], "oracle": True}},
        contract=contract,
    )
    model_input = ModelInput.from_observation(obs)
    assert tuple(model_input.__dataclass_fields__.keys()) == (
        "x",
        "contract",
        "event_mask",
        "available_mask",
        "has_origin_fitted_transform",
        "alignment_token",
    )
    assert not hasattr(model_input, "meta")
    assert not hasattr(model_input, "y")
    assert model_input.available_mask is not None
    assert model_input.contract is not None
    assert model_input.contract is not contract
    assert torch.equal(model_input.contract.obs_mask, model_input.available_mask)
    # Masked future target & post-cutoff known-future must NOT appear observed in ModelInput.contract
    assert not bool(model_input.contract.obs_mask[0, 0, 6:].any().item())
    assert not bool(model_input.contract.obs_mask[0, 1, 10:].any().item())
    assert not bool(model_input.contract.obs_mask[0, 2].any().item())
    # Original observation.contract.obs_mask stays intact for supervision
    assert bool(obs.contract.obs_mask[0, 0, 6:].all().item())
    assert bool(obs.contract.obs_mask[0, 1, 10:].all().item())
    assert bool(obs.contract.obs_mask[0, 2].all().item())

    # Post-origin target, missing NaN, padded channel, and post-cutoff known-future are zero-filled
    assert torch.all(model_input.x[0, 0, 6:] == 0.0)
    assert model_input.x[0, 0, 2] == 0.0
    assert torch.all(model_input.x[0, 2] == 0.0)
    assert torch.all(model_input.x[0, 1, :10] == x[0, 1, :10])
    assert torch.all(model_input.x[0, 1, 10:] == 0.0)
    # Original observation remains untouched for supervision
    assert torch.equal(obs.x[0, 0, 6:], x[0, 0, 6:])

    # unavailable_fill="nan" marks unavailable positions as NaN while preserving observed entries
    nan_input = ModelInput.from_observation(obs, unavailable_fill="nan")
    assert nan_input.available_mask is not None
    assert torch.isnan(nan_input.x[~nan_input.available_mask]).all()
    assert torch.equal(nan_input.x[nan_input.available_mask], x[nan_input.available_mask])

    # Non-finite float value marked unavailable even when raw obs_mask is True
    x_inf = x.clone()
    x_inf[1, 0, 1] = float("inf")
    inf_input = ModelInput.from_observation(
        Observation(x=x_inf, y={}, meta={}, contract=contract)
    )
    assert inf_input.available_mask is not None
    assert not bool(inf_input.available_mask[1, 0, 1].item())
    assert inf_input.x[1, 0, 1].item() == 0.0
    assert inf_input.contract is not None and not bool(inf_input.contract.obs_mask[1, 0, 1].item())

    # Explicit mask_unavailable=False keeps raw x and raw contract while exposing available_mask
    unmasked = ModelInput.from_observation(obs, mask_unavailable=False)
    assert unmasked.contract is contract
    assert unmasked.x is x
    assert unmasked.available_mask is not None
    assert torch.equal(unmasked.available_mask, model_input.available_mask)

    # Validation for unavailable_fill
    with pytest.raises(ValueError, match="unavailable_fill"):
        ModelInput.from_observation(obs, unavailable_fill="bad")  # type: ignore[arg-type]
    int_obs = Observation(
        x=torch.tensor([[[1, 0, 1, 0]]], dtype=torch.int64, device=device),
        y={},
        meta={},
        contract=ChannelContract.default_univariate(1, 1, 4, device),
    )
    with pytest.raises(ValueError, match="floating-point"):
        ModelInput.from_observation(int_obs, unavailable_fill="nan")

    # Reject non-tensor x and ChannelContract subclasses
    with pytest.raises(TypeError, match="torch.Tensor"):
        ModelInput.from_observation(Observation(x={"bad": x}, y={}, meta={}))  # type: ignore[arg-type]

    sub_contract = _ContractSubclass(
        channel_mask=contract.channel_mask,
        target_mask=contract.target_mask,
        known_future_mask=contract.known_future_mask,
        is_binary=contract.is_binary,
        obs_mask=contract.obs_mask,
        origin=contract.origin,
        future_cutoff=contract.future_cutoff,
    )
    with pytest.raises(TypeError, match="exact ChannelContract"):
        ModelInput.from_observation(Observation(x=x, y={}, meta={}, contract=sub_contract))


def test_dense_latent_view_preserves_multivariate_channels_and_contract() -> None:
    device = torch.device("cpu")
    contract = ChannelContract.default_univariate(2, 4, 16, device).replace(
        is_binary=torch.tensor([[True, False, True, False], [False, True, False, True]]),
        origin=torch.tensor([8, 10], dtype=torch.int64),
    )
    process = ProcessGraph(
        name="MultivariateProcess",
        outputs={"latent", "channel_contract"},
        base_meta={"sample_rate_hz": 16.0},
        graph=[_DenseMultivariateNode(channels=4, seq_len=16, contract=contract)],
    )
    pipeline = SynthPipeline(
        process=process,
        views={
            "dense": ViewChain(DenseLatentView(), UnitsAbsoluteView()),
            "linear": ViewChain(
                DenseLatentView(),
                LinearTrendView(seq_len=16, slope=1.0, intercept=0.0),
                SineWaveView(
                    seq_len=16,
                    amplitude=0.5,
                    frequency_hz=1.0,
                    phase=0.0,
                    offset=0.0,
                ),
            ),
        },
    )
    batch = pipeline(batch_size=2, device=device, batch_seed=101)
    dense_obs = batch["dense"]
    linear_obs = batch["linear"]
    assert dense_obs.x.shape == (2, 4, 16)
    assert dense_obs.contract is contract
    assert linear_obs.x.shape == (2, 4, 16)
    assert linear_obs.contract is not None
    # Additive continuous views clear is_binary while preserving masks/cutoffs
    assert not torch.any(linear_obs.contract.is_binary)
    assert torch.equal(linear_obs.contract.origin, contract.origin)
    assert torch.equal(linear_obs.contract.obs_mask, contract.obs_mask)

    # CurriculumProcess preserves stage_state.contract
    curriculum = CurriculumProcess(
        stages={"s0": process},
        schedule=CurriculumSchedule(stage_names=["s0"], breakpoints=[(0, [1.0])]),
        stage_label_key="stage",
        initial_step=0,
    )
    cur_state = curriculum(2, device, rng=torch.Generator(device=device).manual_seed(9))
    assert cur_state.contract is contract

    # Attempting to pass multivariate LatentState with contract into summing view fails fast
    latent_state = process(batch_size=2, device=device, rng=torch.Generator().manual_seed(7))
    with pytest.raises(ValueError, match="Use DenseLatentView"):
        UnitsAbsoluteView()(latent_state)


def test_noise_and_unit_views_invalidate_is_binary() -> None:
    device = torch.device("cpu")
    x = torch.zeros((2, 3, 16), device=device)  # [B, C, L]
    contract = ChannelContract.default_univariate(2, 3, 16, device).replace(
        is_binary=torch.tensor([[True, False, True], [True, True, False]])
    )
    obs = Observation(
        x=x,
        y={},
        meta={"process": {"process": "Dummy", "sample_rate_hz": 16.0}},
        contract=contract,
    )

    zero_out = GaussianNoiseView(noise_std=0.0)(obs)
    assert zero_out.contract is not None
    assert torch.equal(zero_out.contract.is_binary, contract.is_binary)

    noisy_out = GaussianNoiseView(noise_std=0.1)(obs, rng=torch.Generator().manual_seed(5))
    assert noisy_out.contract is not None
    assert not torch.any(noisy_out.contract.is_binary)

    uniform_out = UniformNoiseView(amplitude=0.1)(obs, rng=torch.Generator().manual_seed(6))
    assert uniform_out.contract is not None
    assert not torch.any(uniform_out.contract.is_binary)

    wander_out = BaselineWanderView(amplitude_std=0.2, freq_min=0.1, freq_max=0.5)(
        obs, rng=torch.Generator().manual_seed(7)
    )
    assert wander_out.contract is not None
    assert not torch.any(wander_out.contract.is_binary)

    pct_out = UnitsPercentOfCapacityView(capacity_min=10.0, capacity_max=20.0)(
        obs, rng=torch.Generator().manual_seed(8)
    )
    assert pct_out.contract is not None
    assert not torch.any(pct_out.contract.is_binary)

    clip_wide = ClippingView(min_value=0.0, max_value=1.0)(obs, rng=torch.Generator().manual_seed(9))
    assert clip_wide.contract is not None
    assert torch.equal(clip_wide.contract.is_binary, contract.is_binary)

    clip_narrow = ClippingView(min_value=0.2, max_value=0.8)(obs, rng=torch.Generator().manual_seed(9))
    assert clip_narrow.contract is not None
    assert not torch.any(clip_narrow.contract.is_binary)


def test_missingness_propagates_obs_mask_through_one_step_hold() -> None:
    device = torch.device("cpu")
    # NaN at t=0 held into t=1 must keep obs_mask[1]==False and zero-fill without NaN poisoning
    x_nan = torch.tensor([[[float("nan"), 1.0, 2.0, 3.0]]], device=device)
    obs_nan = Observation(
        x=x_nan,
        y={},
        meta={"process": {"process": "Dummy"}},
        contract=ChannelContract.default_univariate(1, 1, 4, device).replace(
            obs_mask=torch.tensor([[[False, True, True, True]]], device=device)
        ),
    )
    held_out = MissingnessView(dropout_prob=0.0, gap_prob=0.0, gap_length=0, hold_prob=1.0)(
        obs_nan, rng=torch.Generator(device=device).manual_seed(1)
    )
    assert held_out.contract is not None
    assert held_out.contract.obs_mask.tolist() == [[[False, False, True, True]]]
    assert torch.isfinite(held_out.x).all()
    assert held_out.x.tolist() == [[[0.0, 0.0, 1.0, 2.0]]]

    # General randomized mask propagation check
    x = torch.arange(0, 64, device=device, dtype=torch.float32).reshape(2, 2, 16)
    initial_obs_mask = torch.ones_like(x, dtype=torch.bool)
    initial_obs_mask[0, 0, 0] = False
    obs = Observation(
        x=x,
        y={},
        meta={"process": {"process": "Dummy"}},
        contract=ChannelContract.default_univariate(2, 2, 16, device).replace(
            obs_mask=initial_obs_mask
        ),
    )
    out = ViewChain(
        MissingnessView(dropout_prob=0.25, gap_prob=0.5, gap_length=3, hold_prob=0.4)
    )(obs, rng=torch.Generator(device=device).manual_seed(123))
    masks = MissingnessView.sample_masks(
        out.view_meta("MissingnessView"), shape=x.shape, device=device
    )
    post_drop_obs = initial_obs_mask & masks["dropout_mask"] & masks["gap_mask"]
    prev_obs = torch.cat([post_drop_obs[:, :, :1], post_drop_obs[:, :, :-1]], dim=2)
    expected_obs_mask = torch.where(masks["hold_mask"], prev_obs, post_drop_obs)
    assert out.contract is not None
    assert torch.equal(out.contract.obs_mask, expected_obs_mask)


def test_normalize_view_is_causal_and_skips_padded_binary_missing_constant() -> None:
    device = torch.device("cpu")
    flat_obs = Observation(
        x=torch.ones((1, 2, 8), device=device),
        y={},
        meta={"process": {"process": "Dummy"}},
        contract=None,
    )
    with pytest.raises(ValueError, match="positive std"):
        NormalizeView()(flat_obs)

    # ch 0: active continuous, origin=4, cutoff=4, NaN missing at t=1 and huge future at t>=4
    # ch 1: padded (~channel_mask)
    # ch 2: binary (is_binary=True)
    # ch 3: float32 constant 0.1 (rounding noise must NOT trigger normalization)
    x_a = torch.tensor(
        [
            [
                [1.0, float("nan"), 3.0, 5.0, 10.0, 20.0, 30.0, 40.0],
                [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                [0.1] * 8,
            ]
        ],
        device=device,
        dtype=torch.float32,
    )
    x_b = x_a.clone()
    x_b[0, 0, 4:] = 1000.0

    obs_mask = torch.ones((1, 4, 8), dtype=torch.bool, device=device)
    obs_mask[0, 0, 1] = False
    contract = ChannelContract(
        channel_mask=torch.tensor([[True, False, True, True]], device=device),
        target_mask=torch.tensor([[True, False, False, True]], device=device),
        known_future_mask=torch.tensor([[False, False, True, False]], device=device),
        is_binary=torch.tensor([[False, False, True, False]], device=device),
        obs_mask=obs_mask,
        origin=torch.tensor([4], dtype=torch.int64, device=device),
        future_cutoff=torch.tensor([[4, 4, 8, 4]], dtype=torch.int64, device=device),
    )
    out_a = NormalizeView()(Observation(x=x_a, y={}, meta={"process": {"process": "D"}}, contract=contract))
    out_b = NormalizeView()(Observation(x=x_b, y={}, meta={"process": {"process": "D"}}, contract=contract))

    # Historical prefix bit-identical despite massive future perturbation
    hist_mask = obs_mask[0, 0, :4]
    torch.testing.assert_close(
        out_a.x[0, 0, :4][hist_mask],
        out_b.x[0, 0, :4][hist_mask],
        rtol=0.0,
        atol=0.0,
    )
    # Stats match strictly observed historical points [1, 3, 5]
    hist_vals = torch.tensor([1.0, 3.0, 5.0], device=device)
    expected = (hist_vals - hist_vals.mean()) / (hist_vals.std(unbiased=False) + 1e-8)
    torch.testing.assert_close(out_a.x[0, 0, [0, 2, 3]], expected)
    assert torch.isnan(out_a.x[0, 0, 1])
    torch.testing.assert_close(out_a.x[0, 1], x_a[0, 1])
    torch.testing.assert_close(out_a.x[0, 2], x_a[0, 2])
    # Default center_constant_channels=True centers constant history (0.1) to 0.0 while preserving future deviations.
    torch.testing.assert_close(out_a.x[0, 3, :4], torch.zeros(4, device=device))
    assert "samples" in out_a.meta
    assert out_a.meta["samples"]["loc"][0, 3].item() == pytest.approx(0.1)
    assert out_a.meta["samples"]["scale"][0, 3].item() == pytest.approx(1.0)
    assert out_a.meta["samples"]["use_arcsinh"] is False
    assert out_a.meta["samples"]["scope"] == "history"

    # center_constant_channels=False preserves 0.1 untouched.
    out_noconst = NormalizeView(center_constant_channels=False)(
        Observation(x=x_a, y={}, meta={"process": {"process": "D"}}, contract=contract)
    )
    torch.testing.assert_close(out_noconst.x[0, 3], x_a[0, 3])

    # Future deviation on constant-history channel preserved when centered.
    x_dev = x_a.clone()
    x_dev[0, 3, 6] = 2.6
    out_dev = NormalizeView(center_constant_channels=True)(
        Observation(x=x_dev, y={}, meta={"process": {"process": "D"}}, contract=contract)
    )
    torch.testing.assert_close(out_dev.x[0, 3, 6], torch.tensor(2.5, device=device))

    # use_arcsinh=True applies asinh after affine scaling on continuous channels only.
    out_asinh = NormalizeView(use_arcsinh=True)(
        Observation(x=x_a, y={}, meta={"process": {"process": "D"}}, contract=contract)
    )
    torch.testing.assert_close(out_asinh.x[0, 0, [0, 2, 3]], torch.asinh(expected))
    torch.testing.assert_close(out_asinh.x[0, 2], x_a[0, 2])
    assert out_asinh.meta["samples"]["use_arcsinh"] is True

    # scope="all_available" includes known_future up to future_cutoff while keeping targets pre-origin.
    x_kf = x_a.clone()
    x_kf[0, 2, :] = torch.tensor([1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0], device=device)
    c_kf = contract.replace(is_binary=torch.zeros((1, 4), dtype=torch.bool, device=device))
    out_all = NormalizeView(scope="all_available")(
        Observation(x=x_kf, y={}, meta={"process": {"process": "D"}}, contract=c_kf)
    )
    kf_vals = x_kf[0, 2, :8]
    assert out_all.meta["samples"]["loc"][0, 2].item() == pytest.approx(float(kf_vals.mean().item()))
    assert out_all.meta["samples"]["loc"][0, 0].item() == pytest.approx(float(hist_vals.mean().item()))
    assert out_all.meta["samples"]["scope"] == "all_available"


def test_ecg_leads_view_nan_isolation_padded_sources_and_delay_cutoffs() -> None:
    device = torch.device("cpu")
    latent = torch.randn((1, 3, 16), device=device, generator=torch.Generator().manual_seed(3))
    latent[0, 1, 5] = float("nan")
    obs_mask = torch.ones((1, 3, 16), dtype=torch.bool, device=device)
    obs_mask[0, 1, 5] = False
    # Source 2 is padded with obs_mask=False and cutoff=0; must NOT corrupt leads 0 or 1
    obs_mask[0, 2, :] = False
    contract = ChannelContract(
        channel_mask=torch.tensor([[True, True, False]], device=device),
        target_mask=torch.tensor([[True, False, False]], device=device),
        known_future_mask=torch.tensor([[False, True, False]], device=device),
        is_binary=torch.ones((1, 3), dtype=torch.bool, device=device),
        obs_mask=obs_mask,
        origin=torch.tensor([10], dtype=torch.int64, device=device),
        future_cutoff=torch.tensor([[10, 14, 0]], dtype=torch.int64, device=device),
    )
    state = LatentState(
        centers=torch.empty((1, 0), device=device),
        latent=latent,
        events=None,
        y={},
        meta={"process": "Dummy"},
        contract=contract,
    )
    # Lead 0 depends only on source 0; lead 1 depends only on source 1; lead 2 depends only on padded source 2
    A0 = torch.eye(3, device=device)
    out = ECGLeadsView(A0=A0, jitter_std=0.0, max_delay=3, causal_only=False)(
        state, rng=torch.Generator(device=device).manual_seed(99)
    )
    assert out.contract is not None
    # Zero-weight NaN in source 1 does NOT contaminate lead 0
    assert torch.isfinite(out.x[0, 0]).all()
    assert out.contract.channel_mask[0].tolist() == [True, True, False]
    assert out.contract.target_mask[0].tolist() == [True, False, False]
    assert out.contract.known_future_mask[0].tolist() == [False, True, False]
    assert not torch.any(out.contract.is_binary)
    assert torch.all(out.contract.obs_mask[0, 0])
    assert not torch.any(out.contract.obs_mask[0, 2])

    # Active leads only affect lead_origin (padded lead 2 must not shorten origin)
    delays = out.meta["delays"]
    assert out.contract.future_cutoff[0, 0].item() == max(0, 10 + min(0, int(delays[0, 0].item())))
    assert out.contract.future_cutoff[0, 1].item() == max(0, 14 + min(0, int(delays[0, 1].item())))
    assert out.contract.future_cutoff[0, 2].item() == 0
    active_min_neg = min(0, int(delays[0, 0].item()), int(delays[0, 1].item()))
    assert out.contract.origin[0].item() == max(0, 10 + active_min_neg)

    # Explicit check: inactive lead with negative delay must not reduce origin
    A0_padded_lead = torch.tensor([[1.0, 0.0], [0.0, 0.0]], device=device)  # lead 1 inactive
    c_two = ChannelContract.default_univariate(1, 2, 12, device).replace(
        origin=torch.tensor([6], dtype=torch.int64, device=device)
    )
    st_two = LatentState(
        centers=torch.empty((1, 0), device=device),
        latent=torch.randn((1, 2, 12), device=device),
        events=None,
        y={},
        meta={"process": "D"},
        contract=c_two,
    )
    for seed in range(10):
        o = ECGLeadsView(A0=A0_padded_lead, jitter_std=0.0, max_delay=4, causal_only=False)(
            st_two, rng=torch.Generator(device=device).manual_seed(seed)
        )
        assert o.contract is not None
        expected_origin = max(0, 6 + min(0, int(o.meta["delays"][0, 0].item())))
        assert o.contract.origin[0].item() == expected_origin


def test_sampling_aggregation_view_rescales_contract_and_clears_binary_on_mean() -> None:
    device = torch.device("cpu")
    x = torch.arange(0, 2 * 1 * 12, device=device, dtype=torch.float32).reshape(2, 1, 12)
    obs_mask = torch.ones((2, 1, 12), dtype=torch.bool, device=device)
    obs_mask[0, 0, 5] = False
    contract = ChannelContract.default_univariate(2, 1, 12, device).replace(
        is_binary=torch.ones((2, 1), dtype=torch.bool, device=device),
        obs_mask=obs_mask,
        origin=torch.tensor([5, 12], dtype=torch.int64, device=device),
        future_cutoff=torch.tensor([[6], [10]], dtype=torch.int64, device=device),
    )
    obs = Observation(x=x, y={}, meta={"process": {"process": "Dummy"}}, contract=contract)

    down = SamplingAggregationView(mode="downsample", stride=2)(obs)
    assert down.contract is not None
    assert down.contract.obs_mask.shape == (2, 1, 6)
    assert down.contract.origin.tolist() == [3, 6]
    assert down.contract.future_cutoff.squeeze(-1).tolist() == [3, 5]
    assert torch.all(down.contract.is_binary)

    agg_mean = SamplingAggregationView(mode="mean", window=3)(obs)
    assert agg_mean.contract is not None
    assert agg_mean.contract.obs_mask[0, 0].tolist() == [True, False, True, True]
    assert agg_mean.contract.origin.tolist() == [1, 4]
    assert agg_mean.contract.future_cutoff.squeeze(-1).tolist() == [2, 3]
    assert not torch.any(agg_mean.contract.is_binary)

    agg_max = SamplingAggregationView(mode="max", window=3)(obs)
    assert agg_max.contract is not None
    assert torch.all(agg_max.contract.is_binary)


def test_event_views_invalidate_dense_contract_and_mask_events_in_model_input() -> None:
    device = torch.device("cpu")
    schema = EventSchema(type_names=["spike"], param_names=["amplitude"], time_unit="samples")
    events = EventBatch(
        times=torch.tensor([[2.0, 5.0]], device=device),
        type_ids=torch.tensor([[0, 0]], dtype=torch.int64, device=device),
        params=torch.tensor([[[1.0], [9.5]]], device=device),
        mask=torch.tensor([[True, False]], dtype=torch.bool, device=device),
        schema=schema,
        meta={},
    )
    # Contract-free EventStreamView: masked ModelInput unconditionally fails closed without a
    # ChannelContract; explicit mask_unavailable=False preserves event_mask and raw packed x.
    plain_state = LatentState(
        centers=torch.empty((1, 0), device=device),
        latent=torch.zeros((1, 1, 12), device=device),
        events=events,
        y={},
        meta={"process": "Dummy"},
        contract=None,
    )
    for obs in (
        EventStreamView()(plain_state),
        ViewChain(EventStreamView())(plain_state),
        ViewChain(EventStreamView(), ClippingView(min_value=-10.0, max_value=10.0))(plain_state),
    ):
        with pytest.raises(ValueError, match="requires an explicit ChannelContract"):
            ModelInput.from_observation(obs)
        mi = ModelInput.from_observation(obs, mask_unavailable=False)
        assert mi.event_mask is not None
        assert mi.available_mask is None
        assert mi.contract is None
        assert mi.event_mask.tolist() == [[True, False]]
        assert mi.x[0, 1, 2].item() == 9.5
        assert mi.x[0, 0, 2].item() == 1.0

    # Contracted LatentState -> EventStreamView marks contract_dropped=True; masked ModelInput fails fast
    contract = ChannelContract.default_univariate(1, 1, 12, device).replace(
        origin=torch.tensor([4], dtype=torch.int64, device=device)
    )
    contracted_state = LatentState(
        centers=torch.empty((1, 0), device=device),
        latent=torch.zeros((1, 1, 12), device=device),
        events=events,
        y={},
        meta={"process": "Dummy"},
        contract=contract,
    )
    dropped_stream = ViewChain(EventStreamView())(contracted_state)
    assert dropped_stream.contract is None
    with pytest.raises(ValueError, match="dropped ChannelContract"):
        ModelInput.from_observation(dropped_stream)
    unmasked = ModelInput.from_observation(dropped_stream, mask_unavailable=False)
    assert unmasked.event_mask is not None

    impulse_obs = EventImpulseView(seq_len=12, amplitude_param="amplitude", rounding="nearest")(
        contracted_state
    )
    assert impulse_obs.contract is None

    # KernelConvView rejects contracted Observation inputs (cannot preserve causal/mask availability)
    with pytest.raises(ValueError, match="does not support Observation inputs carrying a ChannelContract"):
        KernelConvView(kernels=torch.ones((1, 1, 3), device=device), padding=1)(
            impulse_obs.with_updates(
                meta={"process": {"process": "Dummy"}},
                contract=ChannelContract.default_univariate(1, 1, 12, device),
            )
        )

    # NormalizeView handles integer all-binary input without crashing on torch.finfo
    int_binary = torch.tensor([[[1, 0, 1, 0]]], dtype=torch.int64, device=device)
    int_contract = ChannelContract.default_univariate(1, 1, 4, device).replace(
        is_binary=torch.tensor([[True]], device=device)
    )
    int_out = NormalizeView()(
        Observation(x=int_binary, y={}, meta={"process": {"process": "D"}}, contract=int_contract)
    )
    assert torch.equal(int_out.x, int_binary)

    # Codex H2 regression: dropped-contract firewall survives nested ViewChain and standalone views,
    # and NormalizeView/ColoredNoiseView reject EventStreamView inputs cleanly.
    from aiono import ColoredNoiseView

    nested_dropped = ViewChain(ViewChain(EventStreamView()))(contracted_state)
    with pytest.raises(ValueError, match="dropped ChannelContract"):
        ModelInput.from_observation(nested_dropped)
    with pytest.raises(TypeError, match="EventStreamView"):
        ColoredNoiseView(alpha=1.0, noise_std=0.0)(EventStreamView()(contracted_state))
    with pytest.raises(TypeError, match="EventStreamView"):
        NormalizeView()(EventStreamView()(contracted_state))
    clipped_dropped = ClippingView(min_value=-10.0, max_value=10.0)(
        EventStreamView()(contracted_state)
    )
    with pytest.raises(ValueError, match="dropped ChannelContract"):
        ModelInput.from_observation(clipped_dropped)


def test_model_input_fail_closed_without_contract_and_no_markers() -> None:
    dense_x = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6)
    contractless = Observation(x=dense_x, y={}, meta={}, contract=None)
    with pytest.raises(ValueError, match="requires an explicit ChannelContract"):
        ModelInput.from_observation(contractless)
    with pytest.raises(ValueError, match="mask_unavailable=False"):
        ModelInput.from_observation(contractless, mask_unavailable=True)
    with pytest.raises(ValueError, match="require_streaming=True.*ChannelContract"):
        ModelInput.from_observation(contractless, require_streaming=True)
    unmasked = ModelInput.from_observation(contractless, mask_unavailable=False)
    assert unmasked.contract is None
    assert unmasked.available_mask is None
    assert unmasked.event_mask is None
    assert unmasked.x is dense_x

    # Standalone top-level contract_dropped marker and contract_omitted / require_streaming precedence.
    for dropped_meta in ({"contract_dropped": True}, {"contract_dropped": True, "views": []}):
        dropped_obs = Observation(x=dense_x, y={}, meta=dropped_meta, contract=None)
        with pytest.raises(ValueError, match="dropped ChannelContract"):
            ModelInput.from_observation(dropped_obs)
        with pytest.raises(ValueError, match="require_streaming=True.*dropped ChannelContract"):
            ModelInput.from_observation(dropped_obs, require_streaming=True)

    omitted_obs = Observation(
        x=dense_x, y={}, meta={"process": {"contract_omitted": True}}, contract=None
    )
    with pytest.raises(ValueError, match="omitted ChannelContract"):
        ModelInput.from_observation(omitted_obs)
    with pytest.raises(ValueError, match="require_streaming=True.*omitted ChannelContract"):
        ModelInput.from_observation(omitted_obs, require_streaming=True)
