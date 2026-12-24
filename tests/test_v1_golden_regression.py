from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from aiono import (
    AIONO_BASIC_COMPONENTS_BASELINE_SAMPLING_FREQUENCY_HZ,
    AionoBasicComponentsPeriodicConfig,
    BaselineWanderView,
    ECGLeadsView,
    ECGMorphologyParams,
    ECGProcess,
    ECGRhythmParams,
    EnableComponentsNode,
    EventImpulseView,
    EventRenderView,
    EventSchema,
    EventStreamView,
    EventTrainNode,
    GateEventsByEnabledNode,
    GaussianNoiseView,
    KernelConvView,
    LinearTrendView,
    LogTrendView,
    MissingnessView,
    NormalizeView,
    Observation,
    ProcessGraph,
    PulseTrainProcess,
    QuadraticTrendView,
    RandomWalkNoiseView,
    SamplingAggregationView,
    SawtoothWaveView,
    SigmoidTrendView,
    SineWaveView,
    SingleEventNode,
    SquareWaveView,
    SynthPipeline,
    UniformNoiseView,
    UniformSampler,
    UnionEventsNode,
    ViewChain,
    make_pqrst_kernel_bank,
    make_ptbxl_kernel_bank,
    pqrst_kernel_size,
    ptbxl_kernel_size,
    resolve_aiono_basic_components_periodic_contract,
)
from aiono.core.utils import utils_make_canonical_A0
from aiono.processes.constant import ConstantLatentNode
from aiono.ptbxl import PTBXLLabelSetSampler, ptbxl_all_codes

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "v1_golden_cpu.json"


def _tensor_fingerprint(tensor: torch.Tensor) -> dict[str, Any]:
    """Return a deterministic SHA-256 digest and metadata for a CPU tensor."""
    detached = tensor.detach().cpu().contiguous()
    raw_bytes = (
        detached.to(torch.uint8).numpy().tobytes()
        if detached.dtype == torch.bool
        else detached.view(torch.uint8).reshape(-1).numpy().tobytes()
    )
    flat = detached.reshape(-1)
    head_slice = flat[:8].tolist()
    tail_slice = flat[-4:].tolist() if flat.numel() > 0 else []
    return {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "head": head_slice,
        "tail": tail_slice,
    }


def _dict_tensor_fingerprints(mapping: dict[str, torch.Tensor]) -> dict[str, Any]:
    return {key: _tensor_fingerprint(mapping[key]) for key in sorted(mapping)}


def _build_basic_components_case() -> dict[str, Any]:
    """Capture the canonical aiono_basic_components/v1 pipeline (examples/06)."""
    device = torch.device("cpu")
    seq_len = 5000
    sample_rate_hz = float(AIONO_BASIC_COMPONENTS_BASELINE_SAMPLING_FREQUENCY_HZ)
    batch_size = 16
    seed = 1234

    periodic_contract = resolve_aiono_basic_components_periodic_contract(
        seq_len=seq_len,
        sampling_frequency_hz=int(sample_rate_hz),
        config=AionoBasicComponentsPeriodicConfig.v1(),
    )
    component_keys = [
        "constant",
        "gaussian_noise",
        "uniform_noise",
        "random_walk_noise",
        "linear_trend",
        "quadratic_trend",
        "log_trend",
        "sigmoid_trend",
        "sine",
        "sawtooth",
        "square",
        "spike",
        "level_change",
        "gaussian",
    ]
    num_enabled = 2
    schema = EventSchema(
        type_names=["spike", "level_change", "gaussian"],
        param_names=["amplitude", "sigma_sec"],
        time_unit="samples",
    )
    event_time_min = int(seq_len * 0.15)
    event_time_max = int(seq_len * 0.85)
    process = ProcessGraph(
        name="BasicComponentsProcess",
        outputs={"latent", "events"},
        base_meta={
            "seq_len": seq_len,
            "sample_rate_hz": sample_rate_hz,
            "component_keys": list(component_keys),
            "num_enabled": num_enabled,
        },
        graph=[
            EnableComponentsNode(component_keys=component_keys, num_enabled=num_enabled),
            ConstantLatentNode(
                seq_len=seq_len,
                channels=1,
                value=UniformSampler(-1.0, 1.0),
                enabled_key="constant",
                out_key="latent",
            ),
            SingleEventNode(
                seq_len=seq_len,
                schema=schema,
                type_name="spike",
                time_min=event_time_min,
                time_max=event_time_max,
                amplitude=UniformSampler(0.8, 1.2),
                amplitude_param="amplitude",
                out_key="spike",
            ),
            GateEventsByEnabledNode(in_key="spike", enabled_key="spike", out_key="spike.gated"),
            SingleEventNode(
                seq_len=seq_len,
                schema=schema,
                type_name="level_change",
                time_min=event_time_min,
                time_max=event_time_max,
                amplitude=UniformSampler(-1.0, 1.0),
                amplitude_param="amplitude",
                out_key="level_change",
            ),
            GateEventsByEnabledNode(
                in_key="level_change",
                enabled_key="level_change",
                out_key="level_change.gated",
            ),
            SingleEventNode(
                seq_len=seq_len,
                schema=schema,
                type_name="gaussian",
                time_min=event_time_min,
                time_max=event_time_max,
                amplitude=UniformSampler(-1.0, 1.0),
                amplitude_param="amplitude",
                extra_params={"sigma_sec": UniformSampler(0.01, 0.06)},
                out_key="gaussian",
            ),
            GateEventsByEnabledNode(
                in_key="gaussian",
                enabled_key="gaussian",
                out_key="gaussian.gated",
            ),
            UnionEventsNode(
                in_keys=["spike.gated", "level_change.gated", "gaussian.gated"],
                out_key="events",
            ),
        ],
    )
    view = ViewChain(
        EventRenderView(
            seq_len=seq_len,
            amplitude_param="amplitude",
            rounding="nearest",
            sigma_sec_param="sigma_sec",
        ),
        GaussianNoiseView(noise_std=UniformSampler(0.02, 0.15), enabled_key="gaussian_noise"),
        UniformNoiseView(amplitude=UniformSampler(0.05, 0.25), enabled_key="uniform_noise"),
        RandomWalkNoiseView(step_std=UniformSampler(0.01, 0.08), enabled_key="random_walk_noise"),
        LinearTrendView(
            seq_len=seq_len,
            slope=UniformSampler(-2.0, 2.0),
            intercept=UniformSampler(-0.5, 0.5),
            enabled_key="linear_trend",
        ),
        QuadraticTrendView(
            seq_len=seq_len,
            a=UniformSampler(-4.0, 4.0),
            b=UniformSampler(-2.0, 2.0),
            c=UniformSampler(-0.5, 0.5),
            enabled_key="quadratic_trend",
        ),
        LogTrendView(
            seq_len=seq_len,
            amplitude=UniformSampler(-2.0, 2.0),
            offset=UniformSampler(-0.5, 0.5),
            epsilon=1e-3,
            enabled_key="log_trend",
        ),
        SigmoidTrendView(
            seq_len=seq_len,
            amplitude=UniformSampler(-2.0, 2.0),
            center=UniformSampler(0.2, 0.8),
            sharpness=UniformSampler(5.0, 20.0),
            offset=UniformSampler(-0.5, 0.5),
            enabled_key="sigmoid_trend",
        ),
        SineWaveView(
            seq_len=seq_len,
            **periodic_contract.signal("sine").view_kwargs(),
            enabled_key="sine",
        ),
        SawtoothWaveView(
            seq_len=seq_len,
            **periodic_contract.signal("sawtooth").view_kwargs(),
            enabled_key="sawtooth",
        ),
        SquareWaveView(
            seq_len=seq_len,
            **periodic_contract.signal("square").view_kwargs(),
            enabled_key="square",
        ),
    )
    pipeline = SynthPipeline(process=process, views={"mix": view})
    rng = torch.Generator(device=device).manual_seed(seed)
    obs = pipeline(batch_size=batch_size, device=device, rng=rng)["mix"]
    process_meta = obs.meta["process"]
    return {
        "x": _tensor_fingerprint(obs.x),
        "y": _dict_tensor_fingerprints(obs.y),
        "enabled": _dict_tensor_fingerprints(process_meta["enabled"]),
        "pipeline_seed": obs.meta["pipeline_seed"],
        "trace_seeds": process_meta["trace_seeds"],
        "views": [entry["view"] for entry in obs.meta["views"]],
    }


def _build_multiview_ssl_case() -> dict[str, Any]:
    """Capture the multi-view SynthPipeline (examples/02_multiview_ssl.py)."""
    device = torch.device("cpu")
    process = PulseTrainProcess(
        seq_len=1024,
        frequency_hz=1.2,
        sample_rate_hz=250.0,
        rhythm_classes=["regular", "irregular", "missed_beat"],
        shape_classes=["gaussian", "sharp_laplace", "biphasic_dog"],
        latent_mode="pqrst3",
        amplitude=2.0,
    )
    spacing = (process.seq_len - 1) / (process.num_pulses + 1)
    kernel_size = pqrst_kernel_size(spacing=spacing, support_sigma=6.0)
    kernels = make_pqrst_kernel_bank(
        shape_names=process.shape_classes,
        spacing=spacing,
        kernel_size=kernel_size,
        device=device,
    )  # [K, T, W]
    padding = kernel_size // 2
    A0 = utils_make_canonical_A0(num_leads=1, num_latent=3)  # [C, K]

    def event_head() -> list[torch.nn.Module]:
        return [
            EventImpulseView(
                seq_len=process.seq_len,
                amplitude_param="amplitude",
                rounding="nearest",
            ),
            KernelConvView(kernels=kernels, padding=padding),
        ]

    pipeline = SynthPipeline(
        process=process,
        views={
            "view1": torch.nn.Sequential(
                *event_head(),
                ECGLeadsView(A0=A0, jitter_std=0.05, max_delay=2),
                GaussianNoiseView(noise_std=0.1),
                BaselineWanderView(amplitude_std=0.2, freq_min=0.1, freq_max=0.3),
                SamplingAggregationView(mode="downsample", stride=2),
                NormalizeView(),
            ),
            "view2": torch.nn.Sequential(
                *event_head(),
                ECGLeadsView(A0=A0, jitter_std=0.1, max_delay=4),
                GaussianNoiseView(noise_std=0.15),
                BaselineWanderView(amplitude_std=0.4, freq_min=0.05, freq_max=0.2),
                MissingnessView(dropout_prob=0.05, gap_prob=0.1, gap_length=50, hold_prob=0.01),
                NormalizeView(),
            ),
        },
    )
    rng = torch.Generator(device=device).manual_seed(42)
    batch = pipeline(batch_size=4, device=device, rng=rng)
    view1 = batch["view1"]
    view2 = batch["view2"]
    return {
        "view1": {
            "x": _tensor_fingerprint(view1.x),
            "y": _dict_tensor_fingerprints(view1.y),
            "delays": _tensor_fingerprint(view1.view_meta("ECGLeadsView")["delays"]),
            "pipeline_seed": view1.meta["pipeline_seed"],
            "trace_seeds": view1.meta["process"]["trace_seeds"],
            "views": [entry["view"] for entry in view1.meta["views"]],
        },
        "view2": {
            "x": _tensor_fingerprint(view2.x),
            "y": _dict_tensor_fingerprints(view2.y),
            "delays": _tensor_fingerprint(view2.view_meta("ECGLeadsView")["delays"]),
            "pipeline_seed": view2.meta["pipeline_seed"],
            "trace_seeds": view2.meta["process"]["trace_seeds"],
            "views": [entry["view"] for entry in view2.meta["views"]],
        },
    }


def _build_ecg_leads_case() -> dict[str, Any]:
    """Capture ECGLeadsView mixing + bidirectional delay behavior."""
    device = torch.device("cpu")
    process = PulseTrainProcess(
        seq_len=256,
        frequency_hz=1.2,
        sample_rate_hz=250.0,
        rhythm_classes=["regular", "irregular", "missed_beat"],
        shape_classes=["gaussian", "sharp_laplace", "biphasic_dog"],
        latent_mode="pqrst3",
        amplitude=2.0,
    )
    spacing = (process.seq_len - 1) / (process.num_pulses + 1)
    kernel_size = pqrst_kernel_size(spacing=spacing, support_sigma=6.0)
    kernels = make_pqrst_kernel_bank(
        shape_names=process.shape_classes,
        spacing=spacing,
        kernel_size=kernel_size,
        device=device,
    )  # [K, T, W]
    padding = kernel_size // 2
    A0 = utils_make_canonical_A0(num_leads=4, num_latent=3)  # [C, K]
    pipeline = SynthPipeline(
        process=process,
        views={
            "leads": ViewChain(
                EventImpulseView(
                    seq_len=process.seq_len,
                    amplitude_param="amplitude",
                    rounding="nearest",
                ),
                KernelConvView(kernels=kernels, padding=padding),
                ECGLeadsView(A0=A0, jitter_std=0.05, max_delay=3),
            )
        },
    )
    rng = torch.Generator(device=device).manual_seed(77)
    obs = pipeline(batch_size=4, device=device, rng=rng)["leads"]
    ecg_meta = obs.view_meta("ECGLeadsView")
    return {
        "x": _tensor_fingerprint(obs.x),
        "y": _dict_tensor_fingerprints(obs.y),
        "A": _tensor_fingerprint(ecg_meta["A"]),
        "delays": _tensor_fingerprint(ecg_meta["delays"]),
        "pipeline_seed": obs.meta["pipeline_seed"],
        "trace_seeds": obs.meta["process"]["trace_seeds"],
    }


def _build_ptbxl_scp_case() -> dict[str, Any]:
    """Capture the PTB-XL SCP direct 12-lead kernel renderer pipeline."""
    device = torch.device("cpu")
    scp_codes = ptbxl_all_codes()
    sampler = PTBXLLabelSetSampler(scp_codes=scp_codes, normal_prob=0.0)
    process = ECGProcess(
        seq_len=512,
        sample_rate_hz=500.0,
        scp_codes=scp_codes,
        scp_sampler=sampler,
        rhythm_params=ECGRhythmParams.ptbxl_defaults(),
        morphology_params=ECGMorphologyParams.ptbxl_defaults(),
    )
    kernel_size = ptbxl_kernel_size(sample_rate_hz=process.sample_rate_hz, support_ms=400.0)
    kernels = make_ptbxl_kernel_bank(
        sample_rate_hz=process.sample_rate_hz,
        kernel_size=kernel_size,
        device=device,
    )  # [K=12, T, W]
    padding = kernel_size // 2
    pipeline = SynthPipeline(
        process=process,
        views={
            "clean": ViewChain(
                EventImpulseView(
                    seq_len=process.seq_len,
                    amplitude_param="amplitude",
                    rounding="nearest",
                ),
                KernelConvView(kernels=kernels, padding=padding),
                GaussianNoiseView(noise_std=0.05),
                NormalizeView(),
            )
        },
    )
    rng = torch.Generator(device=device).manual_seed(2026)
    obs = pipeline(batch_size=4, device=device, rng=rng)["clean"]
    process_meta = obs.meta["process"]
    return {
        "x": _tensor_fingerprint(obs.x),
        "y": _dict_tensor_fingerprints(obs.y),
        "label_groups": process_meta["label_groups"],
        "pipeline_seed": obs.meta["pipeline_seed"],
        "trace_seeds": process_meta["trace_seeds"],
        "views": [entry["view"] for entry in obs.meta["views"]],
    }


def _build_missingness_case() -> dict[str, Any]:
    """Capture MissingnessView v1 output including exact 1-step hold behavior."""
    device = torch.device("cpu")
    signal = torch.arange(0, 64, device=device, dtype=torch.float32).view(2, 2, 16)  # [B, C, L]
    obs_in = Observation(x=signal, y={}, meta={"process": {"process": "Dummy"}})
    view = MissingnessView(
        dropout_prob=0.25,
        gap_prob=0.5,
        gap_length=3,
        hold_prob=0.4,
    )
    chain = ViewChain(view)
    rng = torch.Generator(device=device).manual_seed(123)
    out = chain(obs_in, rng=rng)
    miss_meta = out.view_meta("MissingnessView")
    masks = MissingnessView.sample_masks(miss_meta, shape=signal.shape, device=device)

    # Verify exact v1 1-step hold formula (non-cascading).
    post_drop = signal * masks["dropout_mask"] * masks["gap_mask"]  # [B, C, L]
    previous = torch.cat([post_drop[:, :, :1], post_drop[:, :, :-1]], dim=2)  # [B, C, L]
    expected = torch.where(masks["hold_mask"], previous, post_drop)  # [B, C, L]
    torch.testing.assert_close(out.x, expected, rtol=0.0, atol=0.0)

    return {
        "x": _tensor_fingerprint(out.x),
        "dropout_mask": _tensor_fingerprint(masks["dropout_mask"]),
        "gap_mask": _tensor_fingerprint(masks["gap_mask"]),
        "hold_mask": _tensor_fingerprint(masks["hold_mask"]),
        "mask_seed": miss_meta["mask_seed"],
    }


def _build_event_stream_case() -> dict[str, Any]:
    """Capture EventStreamView packed event tensor output."""
    device = torch.device("cpu")
    schema = EventSchema(
        type_names=["spike", "pulse"],
        param_names=["amplitude"],
        time_unit="samples",
    )
    process = ProcessGraph(
        name="simple_combo",
        outputs={"events"},
        base_meta={"seq_len": 512},
        graph=[
            SingleEventNode(
                seq_len=512,
                schema=schema,
                type_name="spike",
                time_min=64,
                time_max=448,
                amplitude=UniformSampler(0.8, 1.2),
                amplitude_param="amplitude",
                out_key="single",
            ),
            EventTrainNode(
                seq_len=512,
                num_events=6,
                schema=schema,
                mode="regular",
                type_label_key=None,
                type_id=schema.type_id("pulse"),
                amplitude=0.5,
                amplitude_param="amplitude",
                missed_gap_factor=2.0,
                out_key="train",
                centers_out_key="train_centers",
            ),
            UnionEventsNode(in_keys=["single", "train"], out_key="events"),
        ],
    )
    pipeline = SynthPipeline(process=process, views={"events": EventStreamView()})
    rng = torch.Generator(device=device).manual_seed(314)
    obs = pipeline(batch_size=4, device=device, rng=rng)["events"]
    return {
        "x": _tensor_fingerprint(obs.x),
        "y": _dict_tensor_fingerprints(obs.y),
        "mask": _tensor_fingerprint(obs.view_meta("EventStreamView")["mask"]),
        "pipeline_seed": obs.meta["pipeline_seed"],
        "trace_seeds": obs.meta["process"]["trace_seeds"],
    }


def build_all_golden_cases() -> dict[str, Any]:
    """Build all CPU golden regression payloads."""
    return {
        "torch_version": torch.__version__,
        "basic_components_v1": _build_basic_components_case(),
        "multiview_ssl": _build_multiview_ssl_case(),
        "ecg_leads": _build_ecg_leads_case(),
        "ptbxl_scp": _build_ptbxl_scp_case(),
        "missingness": _build_missingness_case(),
        "event_stream": _build_event_stream_case(),
    }


def _load_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_v1_golden_basic_components() -> None:
    expected = _load_fixture()["basic_components_v1"]
    actual = _build_basic_components_case()
    assert actual == expected


def test_v1_golden_multiview_ssl() -> None:
    expected = _load_fixture()["multiview_ssl"]
    actual = _build_multiview_ssl_case()
    assert actual == expected


def test_v1_golden_ecg_leads() -> None:
    expected = _load_fixture()["ecg_leads"]
    actual = _build_ecg_leads_case()
    assert actual == expected


def test_v1_golden_ptbxl_scp() -> None:
    expected = _load_fixture()["ptbxl_scp"]
    actual = _build_ptbxl_scp_case()
    assert actual == expected


def test_v1_golden_missingness_and_one_step_hold() -> None:
    expected = _load_fixture()["missingness"]
    actual = _build_missingness_case()
    assert actual == expected


def test_v1_golden_event_stream() -> None:
    expected = _load_fixture()["event_stream"]
    actual = _build_event_stream_case()
    assert actual == expected
