from __future__ import annotations

import pytest
import torch

from aiono import (
    BaselineWanderView,
    ChannelContract,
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

    sliced = contract.slice_batch(torch.tensor([1, 3], dtype=torch.int64))
    assert sliced.channel_mask.shape == (2, 3)
    assert sliced.obs_mask.shape == (2, 3, 16)
    assert sliced.origin.shape == (2,)

    bool_sliced = contract.slice_batch(torch.tensor([True, False, True, False]))
    assert bool_sliced.channel_mask.shape == (2, 3)

    updated = contract.replace(origin=torch.tensor([4, 8, 12, 16], dtype=torch.int64))
    assert updated.origin.tolist() == [4, 8, 12, 16]
    assert contract.origin.tolist() == [16, 16, 16, 16]

    # target_mask must be subset of channel_mask
    bad_channel_mask = contract.channel_mask.clone()
    bad_channel_mask[0, 0] = False
    with pytest.raises(ValueError, match="target_mask must be a subset"):
        contract.replace(channel_mask=bad_channel_mask)

    # known_future_mask must be subset of channel_mask and disjoint from target_mask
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

    # origin and future_cutoff bounds
    with pytest.raises(ValueError, match="origin values must lie"):
        contract.replace(origin=torch.tensor([0, 1, 17, 2], dtype=torch.int64))
    with pytest.raises(ValueError, match="future_cutoff values must lie"):
        bad_cutoff = contract.future_cutoff.clone()
        bad_cutoff[0, 0] = -1
        contract.replace(future_cutoff=bad_cutoff)

    # dtype check
    with pytest.raises(ValueError, match="torch.bool"):
        contract.replace(is_binary=torch.zeros((4, 3), dtype=torch.float32))
    with pytest.raises(ValueError, match="torch.int64"):
        contract.replace(origin=torch.zeros((4,), dtype=torch.int32))


def test_model_input_allowlist_firewall() -> None:
    device = torch.device("cpu")
    x = torch.randn((2, 3, 12), device=device)  # [B, C, L]
    contract = ChannelContract.default_univariate(2, 3, 12, device)
    obs = Observation(
        x=x,
        y={"secret_causal_role": torch.tensor([1, 0])},
        meta={"process": {"dag_edges": [(0, 1)], "oracle": True}},
        contract=contract,
    )
    model_input = ModelInput.from_observation(obs)
    assert tuple(model_input.__dataclass_fields__.keys()) == ("x", "contract")
    assert not hasattr(model_input, "meta")
    assert not hasattr(model_input, "y")
    torch.testing.assert_close(model_input.x, x)
    assert model_input.contract is contract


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
    assert linear_obs.contract is contract

    # Attempting to pass multivariate LatentState with contract into summing view fails fast
    latent_state = process(batch_size=2, device=device, rng=torch.Generator().manual_seed(7))
    with pytest.raises(ValueError, match="Use DenseLatentView"):
        UnitsAbsoluteView()(latent_state)


def test_noise_views_invalidate_is_binary_only_when_noise_applied() -> None:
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

    # Zero noise preserves is_binary
    zero_out = GaussianNoiseView(noise_std=0.0)(obs)
    assert zero_out.contract is not None
    assert torch.equal(zero_out.contract.is_binary, contract.is_binary)

    # Positive Gaussian noise clears is_binary on all channels
    rng = torch.Generator(device=device).manual_seed(5)
    noisy_out = GaussianNoiseView(noise_std=0.1)(obs, rng=rng)
    assert noisy_out.contract is not None
    assert not torch.any(noisy_out.contract.is_binary)

    # Uniform noise and BaselineWander also clear is_binary when applied
    uniform_out = UniformNoiseView(amplitude=0.1)(obs, rng=torch.Generator().manual_seed(6))
    assert uniform_out.contract is not None
    assert not torch.any(uniform_out.contract.is_binary)

    wander_out = BaselineWanderView(amplitude_std=0.2, freq_min=0.1, freq_max=0.5)(
        obs, rng=torch.Generator().manual_seed(7)
    )
    assert wander_out.contract is not None
    assert not torch.any(wander_out.contract.is_binary)


def test_missingness_updates_obs_mask_preserving_one_step_hold() -> None:
    device = torch.device("cpu")
    x = torch.arange(0, 64, device=device, dtype=torch.float32).reshape(2, 2, 16)  # [B, C, L]
    initial_obs_mask = torch.ones_like(x, dtype=torch.bool)
    initial_obs_mask[0, 0, 0] = False
    contract = ChannelContract.default_univariate(2, 2, 16, device).replace(
        obs_mask=initial_obs_mask
    )
    obs = Observation(
        x=x,
        y={},
        meta={"process": {"process": "Dummy"}},
        contract=contract,
    )
    out = ViewChain(
        MissingnessView(dropout_prob=0.25, gap_prob=0.5, gap_length=3, hold_prob=0.4)
    )(obs, rng=torch.Generator(device=device).manual_seed(123))
    miss_meta = out.view_meta("MissingnessView")
    masks = MissingnessView.sample_masks(miss_meta, shape=x.shape, device=device)
    expected_obs_mask = initial_obs_mask & masks["dropout_mask"] & masks["gap_mask"]
    assert out.contract is not None
    assert torch.equal(out.contract.obs_mask, expected_obs_mask)

    # Verify exact 1-step hold formula on x
    dropped = x * masks["dropout_mask"] * masks["gap_mask"]
    previous = torch.cat([dropped[:, :, :1], dropped[:, :, :-1]], dim=2)
    expected_x = torch.where(masks["hold_mask"], previous, dropped)
    torch.testing.assert_close(out.x, expected_x, rtol=0.0, atol=0.0)


def test_normalize_view_skips_padded_binary_missing_and_constant_channels() -> None:
    device = torch.device("cpu")
    # Contract-free v1 path still raises on std <= 0
    flat_obs = Observation(
        x=torch.ones((1, 2, 8), device=device),
        y={},
        meta={"process": {"process": "Dummy"}},
        contract=None,
    )
    with pytest.raises(ValueError, match="positive std"):
        NormalizeView()(flat_obs)

    # With contract:
    # ch 0: active continuous with NaN at missing position t=7
    # ch 1: padded (~channel_mask), constant value 5.0
    # ch 2: binary (is_binary=True), values {0, 1}
    # ch 3: active continuous but constant (std == 0), value 3.0
    x = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, float("nan")],
                [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
            ]
        ],
        device=device,
        dtype=torch.float32,
    )  # [1, 4, 8]
    obs_mask = torch.ones((1, 4, 8), dtype=torch.bool, device=device)
    obs_mask[0, 0, 7] = False
    contract = ChannelContract(
        channel_mask=torch.tensor([[True, False, True, True]], device=device),
        target_mask=torch.tensor([[True, False, False, True]], device=device),
        known_future_mask=torch.tensor([[False, False, True, False]], device=device),
        is_binary=torch.tensor([[False, False, True, False]], device=device),
        obs_mask=obs_mask,
        origin=torch.tensor([6], dtype=torch.int64, device=device),
        future_cutoff=torch.tensor([[6, 6, 8, 6]], dtype=torch.int64, device=device),
    )
    obs = Observation(
        x=x,
        y={},
        meta={"process": {"process": "Dummy"}},
        contract=contract,
    )
    out = NormalizeView()(obs)
    assert out.contract is contract

    # Active continuous observed entries normalized using only observed t=0..6
    observed_vals = x[0, 0, :7]
    expected = (observed_vals - observed_vals.mean()) / (
        observed_vals.std(unbiased=False) + 1e-8
    )
    torch.testing.assert_close(out.x[0, 0, :7], expected)
    # Missing NaN entry untouched
    assert torch.isnan(out.x[0, 0, 7])
    # Padded, binary, and constant channels untouched
    torch.testing.assert_close(out.x[0, 1], x[0, 1])
    torch.testing.assert_close(out.x[0, 2], x[0, 2])
    torch.testing.assert_close(out.x[0, 3], x[0, 3])


def test_ecg_leads_view_contract_remap_and_causal_only() -> None:
    device = torch.device("cpu")
    batch_size, latent_k, num_leads, seq_len = 2, 3, 5, 20
    latent = torch.randn((batch_size, latent_k, seq_len), device=device)  # [B, K, L]
    obs_mask = torch.ones((batch_size, latent_k, seq_len), dtype=torch.bool, device=device)
    obs_mask[0, 1, 5] = False
    contract = ChannelContract.default_univariate(batch_size, latent_k, seq_len, device).replace(
        is_binary=torch.ones((batch_size, latent_k), dtype=torch.bool, device=device),
        origin=torch.tensor([10, 12], dtype=torch.int64, device=device),
        future_cutoff=torch.tensor([[10, 14, 12], [12, 18, 15]], dtype=torch.int64, device=device),
        obs_mask=obs_mask,
    )
    state = LatentState(
        centers=torch.empty((batch_size, 0), device=device),
        latent=latent,
        events=None,
        y={},
        meta={"process": "Dummy"},
        contract=contract,
    )
    A0 = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        device=device,
    )  # [C=5, K=3]
    view = ECGLeadsView(A0=A0, jitter_std=0.0, max_delay=3, causal_only=True)
    out = view(state, rng=torch.Generator(device=device).manual_seed(99))
    assert out.x.shape == (batch_size, num_leads, seq_len)
    assert out.meta["causal_only"] is True
    assert torch.all(out.meta["delays"] >= 0)
    assert torch.all(out.meta["delays"] <= 3)

    assert out.contract is not None
    assert out.contract.channel_mask.shape == (batch_size, num_leads)
    assert out.contract.target_mask.shape == (batch_size, num_leads)
    assert out.contract.obs_mask.shape == (batch_size, num_leads, seq_len)
    assert not torch.any(out.contract.is_binary)
    assert torch.equal(out.contract.origin, contract.origin)
    assert out.contract.future_cutoff[0].tolist() == [10] * num_leads
    assert out.contract.future_cutoff[1].tolist() == [12] * num_leads

    # Lead 1, 2, 4 depend on source k=1 which is missing at t=5 -> missing at t = 5 + delay
    delays = out.meta["delays"]
    for lead in (1, 2, 4):
        shifted_pos = 5 + int(delays[0, lead].item())
        if shifted_pos < seq_len:
            assert not bool(out.contract.obs_mask[0, lead, shifted_pos].item())
    # Lead 0 and 3 do not depend on k=1
    assert torch.all(out.contract.obs_mask[0, 0])
    assert torch.all(out.contract.obs_mask[0, 3])


def test_sampling_aggregation_view_rescales_contract() -> None:
    device = torch.device("cpu")
    x = torch.arange(0, 2 * 1 * 12, device=device, dtype=torch.float32).reshape(2, 1, 12)
    obs_mask = torch.ones((2, 1, 12), dtype=torch.bool, device=device)
    obs_mask[0, 0, 5] = False
    contract = ChannelContract.default_univariate(2, 1, 12, device).replace(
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
    # Index 5 is odd so skipped by stride=2
    assert torch.all(down.contract.obs_mask[0, 0])

    agg_mean = SamplingAggregationView(mode="mean", window=3)(obs)
    assert agg_mean.contract is not None
    assert agg_mean.contract.obs_mask.shape == (2, 1, 4)
    # Sample 5 is in window 1 ([3, 4, 5]), so window 1 becomes unobserved
    assert agg_mean.contract.obs_mask[0, 0].tolist() == [True, False, True, True]
    assert agg_mean.contract.origin.tolist() == [1, 4]
    assert agg_mean.contract.future_cutoff.squeeze(-1).tolist() == [2, 3]

    agg_max = SamplingAggregationView(mode="max", window=3)(obs)
    assert agg_max.contract is not None
    assert agg_max.contract.obs_mask[0, 0].tolist() == [True, False, True, True]


def test_event_views_invalidate_dense_contract() -> None:
    device = torch.device("cpu")
    schema = EventSchema(type_names=["spike"], param_names=["amplitude"], time_unit="samples")
    events = EventBatch(
        times=torch.tensor([[2.0, 5.0]], device=device),
        type_ids=torch.tensor([[0, 0]], dtype=torch.int64, device=device),
        params=torch.tensor([[[1.0], [0.5]]], device=device),
        mask=torch.tensor([[True, True]], dtype=torch.bool, device=device),
        schema=schema,
        meta={},
    )
    contract = ChannelContract.default_univariate(1, 1, 12, device)
    state = LatentState(
        centers=torch.empty((1, 0), device=device),
        latent=torch.zeros((1, 1, 12), device=device),
        events=events,
        y={},
        meta={"process": "Dummy"},
        contract=contract,
    )
    stream_obs = EventStreamView()(state)
    assert stream_obs.contract is None

    impulse_obs = EventImpulseView(seq_len=12, amplitude_param="amplitude", rounding="nearest")(state)
    assert impulse_obs.contract is None

    # KernelConvView with mismatched contract fails fast
    bad_obs = impulse_obs.with_updates(
        meta={"process": {"process": "Dummy"}},
        contract=ChannelContract.default_univariate(1, 2, 12, device),
    )
    kernels = torch.ones((1, 1, 3), device=device)  # [K=1, T=1, W=3]
    with pytest.raises(ValueError, match="obs_mask shape"):
        KernelConvView(kernels=kernels, padding=1)(bad_obs)
