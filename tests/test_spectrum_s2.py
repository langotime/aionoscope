from __future__ import annotations

import math

import pytest
import torch

from aiono import (
    AcousticChannelView,
    AcousticReverbNode,
    CausalLinearMemoryOp,
    ChannelContract,
    DenseLatentView,
    EventBatch,
    EventSchema,
    EventStreamView,
    HarmonicAcousticNode,
    HistoryCropNode,
    ModelInput,
    Observation,
    PackedMixtureNode,
    PhaseModulatorOp,
    ProcessGraph,
    ProcessState,
    SUPPORTED_ACOUSTIC_MODES,
    SUPPORTED_SPECTROGRAM_PATTERNS,
    SpectrogramPatchNode,
    SuperBatchPool,
    SynthPipeline,
    ViewChain,
    build_eval_acoustic_formants_pipeline,
    build_eval_rf_protocols_pipeline,
    build_eval_spectrogram_patterns_pipeline,
    build_v2_spectrum_pipeline,
    design_bandpass_fir_fp64,
    resonator_burnin_history,
)
from aiono.processes._tier1_common import next_7_smooth
from tests.test_causality_harness import assert_causal_operator


def test_phase_modulator_batched_harmonic_weights() -> None:
    mod = PhaseModulatorOp(mode="harmonic_stack", num_harmonics=5)
    freq = torch.full((3, 64), 0.02, dtype=torch.float64)
    w_shared = torch.tensor([1.0, 0.5, 0.25, 0.125, 0.0], dtype=torch.float64)
    w_batch = w_shared[None, :].expand(3, 5).contiguous()
    re_s, im_s = mod(freq, harmonic_weights=w_shared, out_dtype=torch.float64)
    re_b, im_b = mod(freq, harmonic_weights=w_batch, out_dtype=torch.float64)
    torch.testing.assert_close(re_s, re_b, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(im_s, im_b, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="harmonic_weights shape"):
        mod(freq, harmonic_weights=torch.ones((2, 5), dtype=torch.float64))


@pytest.mark.parametrize("kernel_len", [1, 7, 16, 40])
def test_causal_linear_memory_fft_matches_direct_tight_bound(kernel_len: int) -> None:
    rng = torch.Generator().manual_seed(17 + kernel_len)
    sig = torch.randn((3, 2, 32), generator=rng, dtype=torch.float64)
    ker_3d = torch.randn((3, 2, kernel_len), generator=rng, dtype=torch.float64)
    ker_1d = ker_3d[0, 0]
    ker_2d = ker_3d[0]

    op_dir = CausalLinearMemoryOp(method="direct")
    op_fft = CausalLinearMemoryOp(method="fft")
    for ker in (ker_1d, ker_2d, ker_3d):
        y_dir = op_dir(sig, ker, use_float64=True)
        y_fft = op_fft(sig, ker, use_float64=True)
        torch.testing.assert_close(y_fft, y_dir, rtol=1e-11, atol=1e-11)

    sig_im = torch.randn((3, 2, 32), generator=rng, dtype=torch.float64)
    ker_im = torch.randn((3, 2, kernel_len), generator=rng, dtype=torch.float64)
    yr_d, yi_d = op_dir(sig, ker_3d, sig_im, ker_im, use_float64=True)
    yr_f, yi_f = op_fft(sig, ker_3d, sig_im, ker_im, use_float64=True)
    torch.testing.assert_close(yr_f, yr_d, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(yi_f, yi_d, rtol=1e-11, atol=1e-11)

    empty = torch.zeros((2, 1, 0), dtype=torch.float32)
    assert op_fft(empty, ker_1d.float()).shape == (2, 1, 0)
    with pytest.raises(ValueError, match="method must be"):
        CausalLinearMemoryOp(method="bad")  # type: ignore[arg-type]


def test_design_bandpass_fir_fp64_properties() -> None:
    taps = design_bandpass_fir_fp64(0.05, 0.25, 31)
    assert taps.dtype == torch.float64 and taps.shape == (31,)
    torch.testing.assert_close(
        taps.square().sum(), torch.tensor(1.0, dtype=torch.float64), rtol=0, atol=1e-12
    )
    with pytest.raises(ValueError, match="0 < low_freq < high_freq < 0.5"):
        design_bandpass_fir_fp64(0.3, 0.2, 15)


@pytest.mark.parametrize("mode", SUPPORTED_ACOUSTIC_MODES)
@pytest.mark.parametrize("topology", ["parallel", "cascade"])
@pytest.mark.parametrize("res_mode", ["imag_allpole", "real"])
def test_harmonic_acoustic_node_modes_and_contracts(
    mode: str, topology: str, res_mode: str
) -> None:
    burnin = resonator_burnin_history(
        0.90,
        decay_tol=1e-3,
        num_stages=3,
        topology=topology,  # type: ignore[arg-type]
        output_mode=res_mode,  # type: ignore[arg-type]
    )
    node = HarmonicAcousticNode(
        seq_len=512 if topology == "cascade" else 192,
        history_len=burnin,
        modes=(mode,),
        formant_radius_range=(0.80, 0.90),
        formant_topology=topology,  # type: ignore[arg-type]
        resonator_output_mode=res_mode,  # type: ignore[arg-type]
        decay_tol=1e-3,
        emit_labels=False,
    )
    graph = ProcessGraph(
        name=f"ac_{mode}_{topology}_{res_mode}",
        graph=[node, HistoryCropNode(history_len=burnin, events_key="events")],
        outputs={"latent", "channel_contract", "events"},
    )
    st = graph(4, torch.device("cpu"), rng=torch.Generator().manual_seed(101))
    exp_len = 512 if topology == "cascade" else 192
    assert st.latent is not None and st.latent.shape == (4, 1, exp_len)
    assert torch.isfinite(st.latent).all()
    assert st.contract is not None
    st.contract.validate_for_signal(st.latent, name=mode)
    assert st.y == {}
    assert isinstance(st.events, EventBatch)
    assert st.events.schema.type_names == ["acoustic_event"]
    assert st.events.schema.time_unit == "samples"
    assert st.meta["tier1_params"]["HarmonicAcousticNode"]["saw_text"] is False


def test_harmonic_acoustic_burnin_r1_scaling_and_labels() -> None:
    req = resonator_burnin_history(0.92, decay_tol=1e-3, num_stages=3, freq_range=(0.03, 0.42))
    with pytest.raises(ValueError, match="resonator burn-in requirement"):
        HarmonicAcousticNode(
            seq_len=128,
            history_len=req - 1,
            formant_radius_range=(0.80, 0.92),
            decay_tol=1e-3,
        )

    # Pre-crop rejection (R2).
    node_ok = HarmonicAcousticNode(
        seq_len=128,
        history_len=req,
        formant_radius_range=(0.80, 0.92),
        decay_tol=1e-3,
        emit_labels=True,
    )
    with pytest.raises(ValueError, match="cannot run after HistoryCropNode"):
        node_ok(
            ProcessState(
                batch_size=2,
                device=torch.device("cpu"),
                data={},
                y={},
                meta={"_history_cropped": True},
            ),
            rng=torch.Generator().manual_seed(1),
        )

    # R1 noise-floor-first linearity: doubling noise_floor_std doubles latent amplitude
    # exactly (zero whole-window empirical std/max normalization).
    def _run_with_floor(floor: float) -> torch.Tensor:
        n = HarmonicAcousticNode(
            seq_len=256,
            history_len=req,
            modes=("harmonic_formant",),
            formant_radius_range=(0.82, 0.88),
            full_sustain=True,
            snr_db_range=(10.0, 10.0),
            noise_floor_std_range=(floor, floor),
        )
        return n(
            ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={}),
            rng=torch.Generator().manual_seed(55),
        ).data["latent"]

    torch.testing.assert_close(_run_with_floor(0.2), 2.0 * _run_with_floor(0.1), rtol=1e-5, atol=1e-5)

    # Check composite nominal SNR calibration across parallel/cascade, imag_allpole/real,
    # and tonal/fricative modes (Codex H3, Claude H1/M1, Gemini M1).
    for topology in ("parallel", "cascade"):
        for res_mode in ("imag_allpole", "real"):
            req_t = resonator_burnin_history(
                0.90, decay_tol=1e-3, num_stages=3, topology=topology, output_mode=res_mode  # type: ignore[arg-type]
            )
            fric = HarmonicAcousticNode(
                seq_len=2048,
                history_len=req_t,
                modes=("fricative_percussive",),
                num_formants_range=(3, 3),
                formant_radius_range=(0.90, 0.90),
                formant_freq_range=(0.25, 0.25),
                formant_topology=topology,  # type: ignore[arg-type]
                resonator_output_mode=res_mode,  # type: ignore[arg-type]
                full_sustain=True,
                snr_db_range=(10.0, 10.0),
                noise_floor_std_range=(0.1, 0.1),
                emit_labels=True,
            )
            pipe = SynthPipeline(
                process=ProcessGraph(
                    name=f"fric_snr_{topology}_{res_mode}",
                    graph=[fric, HistoryCropNode(history_len=req_t, events_key="events")],
                    outputs={"latent", "channel_contract", "events"},
                ),
                views={"noisy": ViewChain(DenseLatentView(), AcousticChannelView(add_awgn=True))},
            )
            obs = pipe(batch_size=16, device=torch.device("cpu"), rng=torch.Generator().manual_seed(88))["noisy"]
            assert "acoustic_mode" in obs.y and "acoustic_f0_base" in obs.y
            assert torch.isnan(obs.y["acoustic_f0_base"]).all()
            assert torch.all(obs.y["acoustic_num_harmonics"] == -1)
            realized = float(obs.view_meta("AcousticChannelView")["samples"]["realized_snr_db"].mean().item())
            assert 8.5 <= realized <= 11.5

    # Off-pole tonal formant composite SNR (Claude H1: previously -18.5 dB off).
    req_tonal = resonator_burnin_history(0.85, decay_tol=1e-3, num_stages=1, topology="parallel")
    tonal = HarmonicAcousticNode(
        seq_len=2048,
        history_len=req_tonal,
        modes=("harmonic_formant",),
        f0_range=(0.02, 0.02),
        num_harmonics_range=(5, 5),
        num_formants_range=(1, 1),
        formant_freq_range=(0.30, 0.30),
        formant_radius_range=(0.85, 0.85),
        full_sustain=True,
        snr_db_range=(10.0, 10.0),
        noise_floor_std_range=(0.1, 0.1),
    )
    tonal_obs = SynthPipeline(
        process=ProcessGraph(
            name="tonal_offpole",
            graph=[tonal, HistoryCropNode(history_len=req_tonal, events_key="events")],
            outputs={"latent", "channel_contract"},
        ),
        views={"noisy": ViewChain(DenseLatentView(), AcousticChannelView(add_awgn=True))},
    )(batch_size=8, device=torch.device("cpu"), rng=torch.Generator().manual_seed(91))["noisy"]
    tonal_snr = float(tonal_obs.view_meta("AcousticChannelView")["samples"]["realized_snr_db"].mean().item())
    assert 8.5 <= tonal_snr <= 11.5

    # Round-2/4/5/6: imag_allpole burn-in bound covers constant low-frequency and drifting trajectories.
    for k_stages in (1, 3):
        h_low = resonator_burnin_history(
            0.92,
            decay_tol=1e-3,
            num_stages=k_stages,
            topology="cascade",
            output_mode="imag_allpole",
            freq_range=(0.03, 0.03),
        )
        ac_low = HarmonicAcousticNode(
            seq_len=1000,
            history_len=h_low,
            num_formants_range=(k_stages, k_stages),
            formant_radius_range=(0.92, 0.92),
            formant_freq_range=(0.03, 0.03),
            formant_topology="cascade",
            resonator_output_mode="imag_allpole",
            decay_tol=1e-3,
        )
        y_low = ac_low._apply_formants(
            torch.ones((1, 1000 + h_low)),
            torch.full((1, k_stages), 0.03, dtype=torch.float64),
            torch.full((1, k_stages), 0.92, dtype=torch.float64),
            torch.tensor([k_stages]),
            harm_weights=None,
            f0_t=None,
            rng=torch.Generator().manual_seed(1),
            device=torch.device("cpu"),
        )
        assert abs(1.0 - float((y_low[0, h_low] / y_low[0, -1]).item())) <= 1.5e-3

    # Round-4 M1: parallel resonator burn-in includes sqrt(num_stages) coherent accumulation.
    h_par1 = resonator_burnin_history(
        0.92, decay_tol=1e-3, num_stages=1, topology="parallel", output_mode="real", freq_range=(0.001, 0.001)
    )
    h_par3 = resonator_burnin_history(
        0.92, decay_tol=1e-3, num_stages=3, topology="parallel", output_mode="real", freq_range=(0.001, 0.001)
    )
    assert h_par3 > h_par1
    assert math.sqrt(3.0) * (0.92 ** h_par3) <= 1e-3

    # Round-3 H4: drifting imag_allpole burn-in incorporates minimum denominator sin(2pi f_lo).
    from aiono.processes._scan import resonator_pole_scan

    h_drift = resonator_burnin_history(
        0.92,
        decay_tol=1e-3,
        num_stages=1,
        topology="parallel",
        output_mode="imag_allpole",
        freq_range=(1e-6, 0.42),
    )
    t_len_d = h_drift + 128
    t_norm_d = torch.linspace(0.0, 1.0, steps=t_len_d, dtype=torch.float64)[None, :]
    freq_d = (0.01 - 0.03 * t_norm_d).clamp(min=1e-6, max=0.42)
    om_d = 2.0 * math.pi * freq_d
    rad_d = torch.full((1, t_len_d), 0.92, dtype=torch.float64)
    # Compare unit-impulse before history against zero input at first visible sample.
    x_imp = torch.zeros((1, t_len_d + 1), dtype=torch.float64)
    x_imp[0, 0] = 1.0
    freq_ext = torch.cat([torch.full((1, 1), 0.01, dtype=torch.float64), freq_d], dim=1)
    om_ext = 2.0 * math.pi * freq_ext
    rad_ext = torch.full((1, t_len_d + 1), 0.92, dtype=torch.float64)
    y_ext = resonator_pole_scan(rad_ext, om_ext, x_imp, output_mode="imag_allpole", use_float64=True)
    y_ext = y_ext * torch.sqrt((1.0 - rad_ext).square() + 4.0 * rad_ext * torch.sin(om_ext).square())
    assert float(y_ext[0, h_drift + 1].abs().item()) <= 1e-3

    # Round-2/3 H1-H3: moving pitch (C^2 smootherstep) + drifting formants and exact discrete AM/FM rotating machinery.
    for topology in ("parallel", "cascade"):
        h_mv = resonator_burnin_history(
            0.92,
            decay_tol=1e-3,
            num_stages=3,
            topology=topology,  # type: ignore[arg-type]
            output_mode="imag_allpole",
            freq_range=(0.18, 0.22),
        )
        mv_node = HarmonicAcousticNode(
            seq_len=2048,
            history_len=h_mv,
            modes=("harmonic_formant",),
            f0_range=(0.01, 0.04),
            num_harmonics_range=(5, 5),
            num_formants_range=(3, 3),
            formant_freq_range=(0.18, 0.22),
            formant_radius_range=(0.92, 0.92),
            formant_topology=topology,  # type: ignore[arg-type]
            full_sustain=True,
            snr_db_range=(0.0, 0.0),
            noise_floor_std_range=(1.0, 1.0),
        )
        mv_y = mv_node(
            ProcessState(batch_size=16, device=torch.device("cpu"), data={}, y={}, meta={}),
            rng=torch.Generator().manual_seed(123),
        ).data["latent"][:, :, h_mv:]
        mv_db_rows = 10.0 * mv_y.square().mean(dim=-1).clamp(min=1e-18).log10()
        assert -2.0 <= float(mv_db_rows.mean().item()) <= 2.0
        assert float(mv_db_rows.max().item()) <= 4.5

    # Round-3/4 H1-H3 (coincident 3-stage cascade r=0.92 & r=0.95 with startup taper & full sustain).
    for r_val in (0.92, 0.95):
        h_c3 = resonator_burnin_history(
            r_val,
            decay_tol=1e-3,
            num_stages=3,
            topology="cascade",
            output_mode="imag_allpole",
            freq_range=(0.20, 0.20),
        )
        c3_node = HarmonicAcousticNode(
            seq_len=2048,
            history_len=h_c3,
            modes=("harmonic_formant",),
            f0_range=(0.01, 0.04),
            vibrato_depth_range=(0.0, 0.0),
            num_harmonics_range=(5, 5),
            num_formants_range=(3, 3),
            formant_freq_range=(0.20, 0.20),
            formant_radius_range=(r_val, r_val),
            formant_topology="cascade",
            full_sustain=True,
            snr_db_range=(0.0, 0.0),
            noise_floor_std_range=(1.0, 1.0),
        )
        c3_y = c3_node(
            ProcessState(batch_size=16, device=torch.device("cpu"), data={}, y={}, meta={}),
            rng=torch.Generator().manual_seed(123),
        ).data["latent"][:, :, h_c3:]
        c3_db = 10.0 * c3_y.square().mean(dim=-1).clamp(min=1e-300).log10()
        assert float(c3_db.max().item()) <= 4.0

    # Round-4/5 H1-H3: constant & drifting off-resonance 3-stage cascade r=0.95 at f=0.45 (no hard drift kink).
    h_st = resonator_burnin_history(
        0.95, decay_tol=1e-3, num_stages=3, topology="cascade", output_mode="imag_allpole", freq_range=(0.45, 0.45)
    )
    for ff_pair, fs_flag, tol_db in (
        ((0.45, 0.45), True, 0.5),
        ((0.44, 0.45), True, 1.0),
        ((0.45, 0.45), False, 1.0),
    ):
        st_node = HarmonicAcousticNode(
            seq_len=2048,
            history_len=h_st,
            modes=("harmonic_formant",),
            f0_range=(0.02, 0.02),
            vibrato_depth_range=(0.0, 0.0),
            num_harmonics_range=(5, 5),
            num_formants_range=(3, 3),
            formant_freq_range=ff_pair,
            formant_radius_range=(0.95, 0.95),
            formant_topology="cascade",
            full_sustain=fs_flag,
            snr_db_range=(0.0, 0.0),
            noise_floor_std_range=(1.0, 1.0),
        )
        st_y = st_node(
            ProcessState(batch_size=16, device=torch.device("cpu"), data={}, y={}, meta={}),
            rng=torch.Generator().manual_seed(123),
        ).data["latent"][:, :, h_st:]
        st_db = 10.0 * st_y.square().mean(dim=-1).clamp(min=1e-300).log10()
        assert float(st_db.max().item()) <= tol_db

    # Round-4 H2: symmetric unclipped vibrato on r=0.95 cascade at f=0.42 (no negative half-cycle clipping).
    h_vib = resonator_burnin_history(
        0.95, decay_tol=1e-3, num_stages=3, topology="cascade", output_mode="imag_allpole", freq_range=(0.42, 0.42)
    )
    vib_node = HarmonicAcousticNode(
        seq_len=4096,
        history_len=h_vib,
        modes=("harmonic_formant",),
        f0_range=(0.02, 0.02),
        vibrato_rate_range=(0.01, 0.01),
        vibrato_depth_range=(0.03, 0.03),
        num_harmonics_range=(5, 5),
        num_formants_range=(3, 3),
        formant_freq_range=(0.42, 0.42),
        formant_radius_range=(0.95, 0.95),
        formant_topology="cascade",
        full_sustain=True,
        snr_db_range=(0.0, 0.0),
        noise_floor_std_range=(1.0, 1.0),
    )
    vib_y = vib_node(
        ProcessState(batch_size=16, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(123),
    ).data["latent"][:, :, h_vib:]
    vib_late_db = 10.0 * vib_y[:, :, -2048:].square().mean(dim=-1).clamp(min=1e-300).log10()
    assert -2.0 <= float(vib_late_db.mean().item()) <= 2.0
    assert float(vib_late_db.max().item()) <= 2.0

    # Round-3 H3 ADSR-only r=0.95 3-stage cascade counterexample (with smoothed attack/decay/release).
    h_adsr95 = resonator_burnin_history(
        0.95, decay_tol=1e-3, num_stages=3, topology="cascade", output_mode="imag_allpole", freq_range=(0.30, 0.30)
    )
    adsr95 = HarmonicAcousticNode(
        seq_len=2048,
        history_len=h_adsr95,
        modes=("harmonic_formant",),
        f0_range=(0.02, 0.02),
        vibrato_depth_range=(0.0, 0.0),
        num_harmonics_range=(5, 5),
        num_formants_range=(3, 3),
        formant_freq_range=(0.30, 0.30),
        formant_radius_range=(0.95, 0.95),
        formant_topology="cascade",
        full_sustain=False,
        snr_db_range=(0.0, 0.0),
        noise_floor_std_range=(1.0, 1.0),
    )
    a95_y = adsr95(
        ProcessState(batch_size=16, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(123),
    ).data["latent"][:, :, h_adsr95:]
    a95_db = 10.0 * a95_y.square().mean(dim=-1).clamp(min=1e-300).log10()
    assert float(a95_db.max().item()) <= 3.0

    # Round-3 H1/H2: exact discrete cumsum FM sideband cancellation + unclipped low-f0 rotating machinery.
    h_rm = resonator_burnin_history(
        0.92, decay_tol=1e-3, num_stages=3, topology="cascade", output_mode="imag_allpole", freq_range=(0.14, 0.14)
    )
    rm_node = HarmonicAcousticNode(
        seq_len=2048,
        history_len=h_rm,
        modes=("rotating_machinery",),
        formant_radius_range=(0.92, 0.92),
        formant_freq_range=(0.14, 0.14),
        num_formants_range=(3, 3),
        formant_topology="cascade",
        f0_range=(0.02, 0.02),
        vibrato_depth_range=(0.0, 0.0),
        num_harmonics_range=(5, 5),
        full_sustain=True,
        snr_db_range=(0.0, 0.0),
        noise_floor_std_range=(1.0, 1.0),
    )
    rm_y = rm_node(
        ProcessState(batch_size=16, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(123),
    ).data["latent"][:, :, h_rm:]
    rm_db_rows = 10.0 * rm_y.square().mean(dim=-1).clamp(min=1e-18).log10()
    assert -2.0 <= float(rm_db_rows.mean().item()) <= 2.0
    assert float(rm_db_rows.max().item()) <= 2.5

    # Round-3 H1 deterministic discrete FM phase sideband cancellation check (Codex H1 setup at r=0.95).
    h_cancel = resonator_burnin_history(
        0.95, decay_tol=1e-3, num_stages=3, topology="cascade", output_mode="imag_allpole", freq_range=(0.098, 0.098)
    )
    L_c = 10000
    T_c = h_cancel + L_c
    t_c = torch.arange(T_c, dtype=torch.float64)[None, :]
    f_shaft_c = torch.full((1, T_c), 0.022, dtype=torch.float64)
    f_fault_c = torch.tensor([0.12], dtype=torch.float64)
    m_fm_c = torch.tensor([0.014], dtype=torch.float64)
    m_am_c = torch.tensor([0.12], dtype=torch.float64)
    inst_f_c = f_shaft_c + m_fm_c[:, None] * torch.sin(2.0 * math.pi * f_fault_c[:, None] * t_c)
    h_idx_c = torch.arange(1, 6, dtype=torch.float64)
    w_c = h_idx_c.pow(-2.0)
    w_c = (w_c / w_c.square().sum().sqrt())[None, :]
    mod_c = PhaseModulatorOp(mode="harmonic_stack", num_harmonics=5)
    re_c, _ = mod_c(inst_f_c, phase0=torch.zeros((1, 5), dtype=torch.float64), harmonic_weights=w_c, out_dtype=torch.float64)
    am_env_c = (1.0 + m_am_c[:, None] * torch.sin(2.0 * math.pi * f_fault_c[:, None] * t_c)) / math.sqrt(
        1.0 + 0.5 * 0.12**2
    )
    src_c = math.sqrt(2.0) * re_c * am_env_c
    cancel_node = HarmonicAcousticNode(
        seq_len=L_c,
        history_len=h_cancel,
        num_harmonics_range=(5, 5),
        num_formants_range=(3, 3),
        formant_freq_range=(0.098, 0.098),
        formant_radius_range=(0.95, 0.95),
        formant_topology="cascade",
        full_sustain=True,
    )
    y_c = cancel_node._apply_formants(
        src_c,
        torch.full((1, 3), 0.098, dtype=torch.float64),
        torch.full((1, 3), 0.95, dtype=torch.float64),
        torch.tensor([3]),
        harm_weights=w_c,
        f0_t=f_shaft_c,
        am_mod_depth=m_am_c,
        fm_mod_depth=m_fm_c,
        fault_freq=f_fault_c,
        phi_am=torch.zeros(1, dtype=torch.float64),
        phi_fm=torch.zeros(1, dtype=torch.float64),
        rng=torch.Generator().manual_seed(1),
        device=torch.device("cpu"),
    )[:, h_cancel:]
    assert abs(10.0 * math.log10(float(y_c.square().mean().item()))) <= 0.5

    # Round-3 H2: low-f0 rotating_machinery (f0=0.008) never clips FM depth into DC distortion.
    h_lo = resonator_burnin_history(
        0.95, decay_tol=1e-3, num_stages=3, topology="cascade", output_mode="imag_allpole", freq_range=(0.39, 0.39)
    )
    rm_lo = HarmonicAcousticNode(
        seq_len=4096,
        history_len=h_lo,
        modes=("rotating_machinery",),
        f0_range=(0.008, 0.008),
        vibrato_depth_range=(0.0, 0.0),
        num_harmonics_range=(5, 5),
        num_formants_range=(3, 3),
        formant_freq_range=(0.39, 0.39),
        formant_radius_range=(0.95, 0.95),
        formant_topology="cascade",
        full_sustain=True,
        snr_db_range=(0.0, 0.0),
        noise_floor_std_range=(1.0, 1.0),
    )
    rm_lo_y = rm_lo(
        ProcessState(batch_size=8, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(123),
    ).data["latent"][:, :, h_lo:]
    rm_lo_db = 10.0 * rm_lo_y.square().mean(dim=-1).clamp(min=1e-300).log10()
    assert -2.0 <= float(rm_lo_db.mean().item()) <= 2.0
    assert float(rm_lo_db.max().item()) <= 3.0

    # Round-7 H1/H2: suffix pitch change leaves earlier samples bit-exact (static mod_fft_len);
    # slow wide vibrato (rate=0.0005, depth=0.25) resolves cleanly without 256-pt cap clipping.
    h_sfx = resonator_burnin_history(
        0.95, decay_tol=1e-3, num_stages=3, topology="cascade", output_mode="imag_allpole", freq_range=(0.45, 0.45)
    )
    sfx_node = HarmonicAcousticNode(
        seq_len=512,
        history_len=h_sfx,
        modes=("harmonic_formant",),
        f0_range=(0.034, 0.036),
        vibrato_rate_range=(0.0013, 0.0013),
        vibrato_depth_range=(0.21, 0.21),
        num_harmonics_range=(10, 10),
        num_formants_range=(3, 3),
        formant_freq_range=(0.45, 0.45),
        formant_radius_range=(0.95, 0.95),
        formant_topology="cascade",
        full_sustain=True,
    )
    from aiono.processes.spectral import _smootherstep

    def _run_sfx(end_f: float) -> torch.Tensor:
        t_s = torch.arange(h_sfx + 512, dtype=torch.float64)[None, :]
        contour = 0.034 + (end_f - 0.034) * _smootherstep((t_s - 2.0 * (h_sfx + 512) / 3.0) / 160.0)
        d_s = contour * 0.21
        freq_s = contour + d_s * torch.sin(2.0 * math.pi * 0.0013 * t_s + 1.23)
        w_s = torch.arange(1, 11, dtype=torch.float64).pow(-0.6)[None, :]
        w_s = w_s / w_s.norm()
        src_s = (
            sfx_node._harmonic_mod(freq_s, phase0=torch.zeros((1, 10), dtype=torch.float64), harmonic_weights=w_s, out_dtype=torch.float64)[0]
            * math.sqrt(2.0)
            * _smootherstep(t_s / float(max(1, h_sfx // 2)))
        )
        return sfx_node._apply_formants(
            src_s,
            torch.full((1, 3), 0.45, dtype=torch.float64),
            torch.full((1, 3), 0.95, dtype=torch.float64),
            torch.tensor([3]),
            harm_weights=w_s,
            f0_t=contour,
            fm_mod_depth=d_s,
            fault_freq=torch.tensor([0.0013], dtype=torch.float64),
            phi_fm=torch.tensor([1.23], dtype=torch.float64),
            rng=torch.Generator().manual_seed(1),
            device=torch.device("cpu"),
        )[:, h_sfx : h_sfx + 171].float()

    assert torch.equal(_run_sfx(0.034), _run_sfx(0.036))

    h_slow = resonator_burnin_history(
        0.95, decay_tol=1e-3, num_stages=3, topology="cascade", output_mode="imag_allpole", freq_range=(0.425, 0.425)
    )
    slow_vib = HarmonicAcousticNode(
        seq_len=10000,
        history_len=h_slow,
        modes=("harmonic_formant",),
        f0_range=(0.034, 0.034),
        vibrato_rate_range=(0.0005, 0.0005),
        vibrato_depth_range=(0.25, 0.25),
        num_harmonics_range=(10, 10),
        num_formants_range=(3, 3),
        formant_freq_range=(0.425, 0.425),
        formant_radius_range=(0.95, 0.95),
        formant_topology="cascade",
        full_sustain=True,
        snr_db_range=(0.0, 0.0),
        noise_floor_std_range=(1.0, 1.0),
    )
    sv_y = slow_vib(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(123),
    ).data["latent"][:, :, h_slow:]
    sv_db = 10.0 * sv_y.square().mean(dim=-1).clamp(min=1e-300).log10()
    assert -1.5 <= float(sv_db.mean().item()) <= 1.5
    assert float(sv_db.max().item()) <= 1.5
    with pytest.raises(ValueError, match="vibrato_rate_range"):
        HarmonicAcousticNode(seq_len=128, history_len=req, vibrato_rate_range=(0.01, 0.5))
    with pytest.raises(ValueError, match="2048"):
        HarmonicAcousticNode(
            seq_len=128, history_len=req, vibrato_rate_range=(0.00005, 0.001), vibrato_depth_range=(0.25, 0.25)
        )

    # Round-2/3 M1/M4 & L6: reject short ADSR windows (reserving imag_allpole delay), allow full_sustain, reject r_max > 0.98.
    with pytest.raises(ValueError, match="num_events_range"):
        HarmonicAcousticNode(seq_len=14, history_len=req, num_events_range=(3, 3))
    with pytest.raises(ValueError, match="num_events_range"):
        HarmonicAcousticNode(
            seq_len=5,
            history_len=resonator_burnin_history(0.92, 1e-3, num_stages=3, topology="cascade"),
            num_formants_range=(3, 3),
            formant_topology="cascade",
            num_events_range=(1, 1),
        )
    # full_sustain=True permits short seq_len; seq_len=8 with 3-stage parallel delay guarantees nonzero visible output.
    fs_short = HarmonicAcousticNode(
        seq_len=4, history_len=req, full_sustain=True, num_events_range=(1, 1)
    )
    assert fs_short(
        ProcessState(batch_size=2, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1),
    ).data["latent"].shape == (2, 1, req + 4)
    h_del = resonator_burnin_history(0.92, 1e-3, num_stages=3, topology="parallel", freq_range=(0.03, 0.42))
    del_node = HarmonicAcousticNode(
        seq_len=8,
        history_len=h_del,
        modes=("harmonic_formant",),
        num_formants_range=(3, 3),
        formant_topology="parallel",
        num_events_range=(1, 1),
    )
    del_y = del_node(
        ProcessState(batch_size=64, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(123),
    ).data["latent"][:, :, h_del:]
    assert bool((del_y.abs().amax(dim=(1, 2)) > 0.0).all().item())
    # Round-7 H3: short cascade ADSR window rejected upfront.
    with pytest.raises(ValueError, match="well-conditioned ADSR"):
        build_eval_acoustic_formants_pipeline(
            seq_len=256, formant_topology="cascade", formant_radius_range=(0.95, 0.95)
        )
    with pytest.raises(ValueError, match="<= 0.98"):
        HarmonicAcousticNode(seq_len=128, history_len=req, formant_radius_range=(0.80, 0.99))
    with pytest.raises(ValueError, match="<= 0.95"):
        HarmonicAcousticNode(
            seq_len=128, history_len=req, formant_radius_range=(0.80, 0.96), formant_topology="cascade"
        )
    # Round-6 H1/H2: lower-bound ADSR (f=0.03) and sustained near-resonance vibrato sidebands (f=0.45, f0=0.044).
    h_lo_adsr = resonator_burnin_history(
        0.95, decay_tol=1e-3, num_stages=3, topology="cascade", output_mode="imag_allpole", freq_range=(0.03, 0.03)
    )
    lo_adsr_node = HarmonicAcousticNode(
        seq_len=2048,
        history_len=h_lo_adsr,
        modes=("harmonic_formant",),
        f0_range=(0.045, 0.045),
        vibrato_depth_range=(0.0, 0.0),
        num_harmonics_range=(5, 5),
        num_formants_range=(3, 3),
        formant_freq_range=(0.03, 0.03),
        formant_radius_range=(0.95, 0.95),
        formant_topology="cascade",
        full_sustain=False,
        snr_db_range=(0.0, 0.0),
        noise_floor_std_range=(1.0, 1.0),
    )
    lo_adsr_y = lo_adsr_node(
        ProcessState(batch_size=16, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(123),
    ).data["latent"][:, :, h_lo_adsr:]
    assert float((10.0 * lo_adsr_y.square().mean(dim=-1).clamp(min=1e-300).log10()).max().item()) <= 1.0

    h_vsb = resonator_burnin_history(
        0.95, decay_tol=1e-3, num_stages=3, topology="cascade", output_mode="imag_allpole", freq_range=(0.45, 0.45)
    )
    vsb_node = HarmonicAcousticNode(
        seq_len=4096,
        history_len=h_vsb,
        modes=("harmonic_formant",),
        f0_range=(0.044, 0.044),
        vibrato_rate_range=(0.01, 0.01),
        vibrato_depth_range=(0.03, 0.03),
        num_harmonics_range=(10, 10),
        num_formants_range=(3, 3),
        formant_freq_range=(0.45, 0.45),
        formant_radius_range=(0.95, 0.95),
        formant_topology="cascade",
        full_sustain=True,
        snr_db_range=(0.0, 0.0),
        noise_floor_std_range=(1.0, 1.0),
    )
    vsb_y = vsb_node(
        ProcessState(batch_size=16, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(123),
    ).data["latent"][:, :, h_vsb:]
    vsb_late_db = 10.0 * vsb_y[:, :, -2048:].square().mean(dim=-1).clamp(min=1e-300).log10()
    assert -2.0 <= float(vsb_late_db.mean().item()) <= 2.0
    assert float(vsb_late_db.max().item()) <= 2.0

    # Round-3/4/5/6 M3/H3/L1/M2: builder fails fast on invalid radius, frequency bounds, stage count, or history.
    with pytest.raises(ValueError, match="<= 0.98"):
        build_eval_acoustic_formants_pipeline(formant_radius_range=(0.9, 0.99999999))
    with pytest.raises(ValueError, match="0.03"):
        build_eval_acoustic_formants_pipeline(formant_freq_range=(1e-10, 0.04))
    with pytest.raises(ValueError, match="0.03"):
        build_eval_acoustic_formants_pipeline(formant_freq_range=(1e-200, 0.04))
    with pytest.raises(ValueError, match="0.03"):
        build_eval_acoustic_formants_pipeline(formant_freq_range=(0.001, 0.04))
    with pytest.raises(ValueError, match="num_formants_range"):
        build_eval_acoustic_formants_pipeline(num_formants_range=(1, 4))
    with pytest.raises(ValueError, match="0.45"):
        build_eval_acoustic_formants_pipeline(formant_freq_range=(0.03, 0.48))
    with pytest.raises(ValueError, match="r_min \\* sin_min"):
        build_eval_acoustic_formants_pipeline(
            formant_radius_range=(1e-12, 1e-12), formant_freq_range=(0.03, 0.03)
        )
    with pytest.raises(ValueError, match="insufficient"):
        build_eval_acoustic_formants_pipeline(history_len=110)
    with pytest.raises(ValueError, match="insufficient"):
        build_eval_spectrogram_patterns_pipeline(history_len=64, with_reverb=True)
    with pytest.raises(ValueError, match="f0_range"):
        HarmonicAcousticNode(seq_len=128, history_len=req, f0_range=(1e-5, 1e-5))
    # Round-4 M2: acoustic builder rejects seq_len that leaves zero room after mic FIR 1-tap delay.
    with pytest.raises(ValueError, match="num_events_range"):
        build_eval_acoustic_formants_pipeline(
            seq_len=16, modes=("harmonic_formant",), with_reverb=True, mic_fir_len=15
        )

    # Cascade burn-in strictly exceeds single-pole burn-in (Codex H4, Claude H2, Gemini H1).
    b_par = resonator_burnin_history(0.92, decay_tol=1e-3, num_stages=3, topology="parallel")
    b_cas = resonator_burnin_history(0.92, decay_tol=1e-3, num_stages=3, topology="cascade")
    assert b_cas > b_par + 40
    with pytest.raises(ValueError, match="resonator burn-in requirement"):
        HarmonicAcousticNode(
            seq_len=128,
            history_len=b_par,
            num_formants_range=(3, 3),
            formant_radius_range=(0.80, 0.92),
            formant_topology="cascade",
            decay_tol=1e-3,
        )

    # All non-full_sustain ADSR events survive HistoryCropNode (Claude H4).
    ev_node = HarmonicAcousticNode(
        seq_len=128,
        history_len=160,
        num_events_range=(1, 3),
        emit_labels=True,
    )
    ev_st = ProcessGraph(
        name="ac_vis_events",
        graph=[ev_node, HistoryCropNode(history_len=160, events_key="events")],
        outputs={"latent", "channel_contract", "events"},
    )(16, torch.device("cpu"), rng=torch.Generator().manual_seed(7))
    assert bool(ev_st.events.mask.any(dim=1).all().item())


@pytest.mark.parametrize("pattern", SUPPORTED_SPECTROGRAM_PATTERNS)
def test_spectrogram_patch_node_all_patterns_and_events(pattern: str) -> None:
    node = SpectrogramPatchNode(
        seq_len=256,
        history_len=64,
        n_fft=64,
        hop_length=16,
        patterns=(pattern,),
        emit_labels=True,
    )
    graph = ProcessGraph(
        name=f"spec_{pattern}",
        graph=[node, HistoryCropNode(history_len=64, events_key="events")],
        outputs={"latent", "channel_contract", "events"},
    )
    st = graph(4, torch.device("cpu"), rng=torch.Generator().manual_seed(202))
    assert st.latent is not None and st.latent.shape == (4, 1, 256)
    assert torch.isfinite(st.latent).all()
    assert st.contract is not None
    st.contract.validate_for_signal(st.latent, name=pattern)
    assert "spectrogram_pattern" in st.y
    assert isinstance(st.events, EventBatch)
    assert st.events.schema.type_names == ["tf_patch"]
    assert st.meta["tier1_params"]["SpectrogramPatchNode"]["saw_text"] is False


def test_spectrogram_frame_start_ola_causality_and_guards() -> None:
    # H < n_fft rejected (R4).
    with pytest.raises(ValueError, match="must be >= n_fft"):
        SpectrogramPatchNode(seq_len=128, history_len=63, n_fft=64, hop_length=16)
    # Non-COLA hop rejected.
    with pytest.raises(ValueError, match="COLA requires"):
        SpectrogramPatchNode(seq_len=128, history_len=64, n_fft=64, hop_length=24)

    node = SpectrogramPatchNode(seq_len=128, history_len=64, n_fft=64, hop_length=16)
    # Minimum valid n_fft=4 boundary runs cleanly across all patterns.
    tiny = SpectrogramPatchNode(seq_len=32, history_len=4, n_fft=4, hop_length=2)
    tiny_st = tiny(
        ProcessState(batch_size=3, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(9),
    )
    assert torch.isfinite(tiny_st.data["latent"]).all()

    # Exact frame-start overlap-add non-interference: mutating frames with f * hop >= origin
    # leaves every sample t < origin bit-exact (coherent and incoherent).
    num_frames = math.ceil(192 / 16)
    origin_frame = 6
    origin_sample = origin_frame * 16
    base_mag = torch.ones((2, num_frames, node.n_freqs), dtype=torch.float64)
    alt_mag = base_mag.clone()
    alt_mag[:, origin_frame:, 1:10] = 5.0
    for coherent in (True, False):
        y1 = node.synthesize_from_frames(
            base_mag, coherent=coherent, rng=torch.Generator().manual_seed(33)
        )
        y2 = node.synthesize_from_frames(
            alt_mag, coherent=coherent, rng=torch.Generator().manual_seed(33)
        )
        assert torch.equal(y1[:, :origin_sample], y2[:, :origin_sample])
        assert not torch.equal(y1[:, origin_sample:], y2[:, origin_sample:])

    # spectral_notches energy dip vs un-notched background reference.
    bg = torch.ones((1, 8, node.n_freqs), dtype=torch.float64)
    bg[:, :, 0] = 0.0
    bg[:, :, -1] = 0.0
    notched = bg.clone()
    notched[:, :, 8:20] = 0.0
    y_full = node.synthesize_from_frames(
        bg, norm_energy_ref=bg, coherent=False, rng=torch.Generator().manual_seed(44)
    )
    y_notch = node.synthesize_from_frames(
        notched, norm_energy_ref=bg, coherent=False, rng=torch.Generator().manual_seed(44)
    )
    assert float(y_notch.square().mean().item()) < float(y_full.square().mean().item())

    # Pre-crop guard (R2).
    with pytest.raises(ValueError, match="cannot run after HistoryCropNode"):
        node(
            ProcessState(
                batch_size=2,
                device=torch.device("cpu"),
                data={},
                y={},
                meta={"_history_cropped": True},
            ),
            rng=torch.Generator().manual_seed(1),
        )

    # Coherent Nyquist reconstruction for odd and even hops (Codex H5, Gemini M2).
    for n_fft, hop in ((4, 1), (6, 3), (4, 2)):
        nyq_node = SpectrogramPatchNode(seq_len=32, history_len=n_fft, n_fft=n_fft, hop_length=hop)
        nf = math.ceil((32 + n_fft) / hop)
        nyq_mag = torch.zeros((1, nf, nyq_node.n_freqs), dtype=torch.float64)
        nyq_mag[:, :, -1] = 1.0
        y_nyq = nyq_node.synthesize_from_frames(
            nyq_mag, coherent=True, rng=torch.Generator().manual_seed(5)
        )
        steady = y_nyq[0, n_fft : n_fft + 16]
        expected = torch.tensor(
            [(-1.0) ** (t) for t in range(n_fft, n_fft + 16)], dtype=torch.float64
        )
        torch.testing.assert_close(steady, expected, rtol=1e-10, atol=1e-10)

    # Incoherent R=2 pointwise unit variance (Codex M2).
    r2_node = SpectrogramPatchNode(seq_len=64, history_len=4, n_fft=4, hop_length=2)
    r2_mag = torch.ones((512, math.ceil(68 / 2), r2_node.n_freqs), dtype=torch.float64)
    y_r2 = r2_node.synthesize_from_frames(
        r2_mag, coherent=False, rng=torch.Generator().manual_seed(19)
    )
    var_even = float(y_r2[:, 4::2].square().mean().item())
    var_odd = float(y_r2[:, 5::2].square().mean().item())
    assert 0.85 <= var_even <= 1.15 and 0.85 <= var_odd <= 1.15

    # out_len > buf_len pads cleanly (Codex L1, Gemini M3).
    one_frame = torch.ones((1, 1, node.n_freqs), dtype=torch.float64)
    assert node.synthesize_from_frames(
        one_frame, coherent=False, rng=torch.Generator().manual_seed(1), out_len=128
    ).shape == (1, 128)

    # Round-2 M2: trailing zero-Hann frames never sampled for impulses or notches.
    edge_imp = SpectrogramPatchNode(
        seq_len=129, history_len=112, n_fft=64, hop_length=16, patterns=("broadband_impulses",)
    )
    edge_st = edge_imp(
        ProcessState(batch_size=512, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1),
    )
    assert bool((edge_st.data["latent"].abs().amax(dim=(1, 2)) > 0.0).all().item())
    assert bool(edge_st.data["events"].mask.all().item())

    edge_notch = SpectrogramPatchNode(
        seq_len=129, history_len=112, n_fft=64, hop_length=16, patterns=("spectral_notches",)
    )
    notch_st = edge_notch(
        ProcessState(batch_size=128, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(2),
    )
    n_ev = notch_st.data["events"]
    assert bool(n_ev.mask.all().item())
    dur_idx = n_ev.schema.param_id("duration")
    blo_idx = n_ev.schema.param_id("bin_low")
    bhi_idx = n_ev.schema.param_id("bin_high")
    assert bool((n_ev.params[:, :, dur_idx] > 0.0).all().item())
    assert bool((n_ev.params[:, :, blo_idx] <= n_ev.params[:, :, bhi_idx]).all().item())

    # Round-3 M2: checkerboard_bands parity anchoring prevents empty masks on small grids.
    cb_edge = SpectrogramPatchNode(
        seq_len=16, history_len=16, n_fft=16, hop_length=8, patterns=("checkerboard_bands",), emit_labels=True
    )
    cb_st = cb_edge(
        ProcessState(batch_size=128, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1),
    )
    assert bool((cb_st.data["latent"].abs().amax(dim=(1, 2)) > 0.0).all().item())
    assert bool(cb_st.data["events"].mask.all().item())

    # Round-4/5 M1/M3: n_fft=4..7 spectral_notches keeps >= 1 background bin across single & multi-frame spans.
    for nf_min, hop_min in ((4, 2), (6, 3)):
        mn = SpectrogramPatchNode(
            seq_len=1, history_len=nf_min, n_fft=nf_min, hop_length=hop_min, patterns=("spectral_notches",)
        )
        mst = mn(
            ProcessState(batch_size=16, device=torch.device("cpu"), data={}, y={}, meta={}),
            rng=torch.Generator().manual_seed(123),
        )
        assert bool((mst.data["latent"].abs().amax(dim=(1, 2)) > 0.0).all().item())
        assert bool(mst.data["events"].mask.all().item())
    for nf_s in (4, 5, 6, 7):
        sn = SpectrogramPatchNode(
            seq_len=64, history_len=nf_s, n_fft=nf_s, hop_length=1, patterns=("spectral_notches",)
        )
        mag_s, ref_s, f_s, f_e, _, _ = sn._build_pattern_mask(
            "spectral_notches", 64, math.ceil((64 + nf_s) / 1), rng=torch.Generator().manual_seed(123), device=torch.device("cpu")
        )
        assert ref_s is not None
        f_idx_s = torch.arange(mag_s.shape[1])[None, :]
        in_notch = (f_idx_s >= f_s[:, None]) & (f_idx_s < f_e[:, None])
        has_bg = (mag_s.sum(dim=-1) > 0.0)
        assert bool(has_bg[in_notch].all().item())

    # Round-4 M2: spectrogram builder reserves symmetric Hann mic FIR 1-tap delay.
    sp_mic = build_eval_spectrogram_patterns_pipeline(
        seq_len=130, patterns=("broadband_impulses",), with_reverb=True, mic_fir_len=15
    )
    sp_mic_st = sp_mic.process(32, torch.device("cpu"), rng=torch.Generator().manual_seed(1))
    assert bool((sp_mic_st.latent.abs().amax(dim=(1, 2)) > 0.0).all().item())
    assert bool(sp_mic_st.events.mask.all().item())


def test_acoustic_reverb_summed_history_causality_and_fft_parity() -> None:
    # HarmonicAcousticNode (r_max=0.90 parallel imag_allpole, num_stages=3, freq_range=(0.03, 0.42)) + RIR (32) + Mic (14).
    burnin = resonator_burnin_history(0.90, decay_tol=1e-3, num_stages=3, freq_range=(0.03, 0.42))
    req_sum = burnin + 32 + 14
    with pytest.raises(ValueError, match="insufficient"):
        ProcessGraph(
            name="reverb_bad_h",
            graph=[
                HarmonicAcousticNode(
                    seq_len=128,
                    history_len=req_sum - 1,
                    formant_radius_range=(0.80, 0.90),
                    decay_tol=1e-3,
                ),
                AcousticReverbNode(history_len=req_sum - 1, rir_len=33, mic_fir_len=15),
                HistoryCropNode(history_len=req_sum - 1, events_key="events"),
            ],
            outputs={"latent", "channel_contract"},
        )(2, torch.device("cpu"), rng=torch.Generator().manual_seed(4))

    g_dir = ProcessGraph(
        name="reverb_dir",
        graph=[
            HarmonicAcousticNode(
                seq_len=128,
                history_len=req_sum,
                formant_radius_range=(0.80, 0.90),
                decay_tol=1e-3,
            ),
            AcousticReverbNode(history_len=req_sum, rir_len=33, mic_fir_len=15, use_fft_conv=False),
            HistoryCropNode(history_len=req_sum, events_key="events"),
        ],
        outputs={"latent", "channel_contract", "events"},
    )
    g_fft = ProcessGraph(
        name="reverb_fft",
        graph=[
            HarmonicAcousticNode(
                seq_len=128,
                history_len=req_sum,
                formant_radius_range=(0.80, 0.90),
                decay_tol=1e-3,
            ),
            AcousticReverbNode(history_len=req_sum, rir_len=33, mic_fir_len=15, use_fft_conv=True),
            HistoryCropNode(history_len=req_sum, events_key="events"),
        ],
        outputs={"latent", "channel_contract", "events"},
    )
    st_dir = g_dir(4, torch.device("cpu"), rng=torch.Generator().manual_seed(12))
    st_fft = g_fft(4, torch.device("cpu"), rng=torch.Generator().manual_seed(12))
    torch.testing.assert_close(st_dir.latent, st_fft.latent, rtol=1e-5, atol=1e-5)

    # Bit-exact causality of AcousticReverbNode direct FIR path.
    raw = torch.randn((2, 1, 160))
    rev = AcousticReverbNode(history_len=46, rir_len=33, mic_fir_len=15, use_fft_conv=False)

    def _run_rev(sig: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        return rev(
            ProcessState(batch_size=2, device=sig.device, data={"latent": sig}, y={}, meta={}),
            rng=rng,
        ).data["latent"]

    assert_causal_operator(_run_rev, raw, origins=[48, 80, 128], seed=5)

    # Post-crop guard (R2).
    with pytest.raises(ValueError, match="cannot run after HistoryCropNode"):
        rev(
            ProcessState(
                batch_size=2,
                device=torch.device("cpu"),
                data={"latent": raw},
                y={},
                meta={"_history_cropped": True},
            ),
            rng=torch.Generator().manual_seed(1),
        )


def test_acoustic_channel_view_parseval_colored_and_guards() -> None:
    seq_len = 128
    zeros = torch.zeros((64, 1, seq_len), dtype=torch.float32)
    contract = ChannelContract.default_univariate(64, 1, seq_len, torch.device("cpu"))
    obs = Observation(x=zeros, y={}, meta={"process": {"seed": 1}}, contract=contract)

    view = AcousticChannelView(
        noise_floor_std_range=(0.2, 0.2),
        add_awgn=False,
        colored_noise_prob=1.0,
        colored_noise_alpha_range=(1.0, 1.0),
        colored_noise_ratio_range=(1.0, 1.0),
    )
    out = view(obs, rng=torch.Generator().manual_seed(77))
    assert out.meta["oversampled"] is True
    assert out.meta["fft_len"] == next_7_smooth(max(2 * seq_len, 64))
    assert out.contract is not None and not bool(out.contract.is_binary.any().item())
    emp_std = float(out.x.std().item())
    assert 0.14 <= emp_std <= 0.26

    # Rejects iq and EventStreamView.
    iq_obs = Observation(
        x=torch.zeros((2, 2, 32)),
        y={},
        meta={"representation": "iq", "process": {}},
    )
    with pytest.raises(ValueError, match="representation='iq'"):
        view(iq_obs)

    ev_obs = Observation(
        x=torch.zeros((2, 4, 2)),
        y={},
        meta={"view": "EventStreamView", "process": {}},
    )
    with pytest.raises(TypeError, match="EventStreamView"):
        view(ev_obs)

    # Edge lengths 0 and 1.
    for ln in (0, 1):
        tiny = Observation(x=torch.zeros((2, 1, ln)), y={}, meta={"process": {}})
        assert view(tiny, rng=torch.Generator().manual_seed(1)).x.shape == (2, 1, ln)

    # Binary flag preserved when no noise is added.
    bin_c = ChannelContract.default_univariate(2, 1, 16, torch.device("cpu")).replace(
        is_binary=torch.ones((2, 1), dtype=torch.bool)
    )
    noop = AcousticChannelView(noise_floor_std_range=(0.1, 0.1), add_awgn=False, colored_noise_prob=0.0)
    noop_out = noop(Observation(x=torch.zeros((2, 1, 16)), y={}, meta={"process": {}}, contract=bin_c))
    assert noop_out.contract is not None and bool(noop_out.contract.is_binary.all().item())

    # Zero-noise rows inside mixed colored batch report inf (not bogus +240 dB) (Claude L7, Gemini L2).
    mixed_col = AcousticChannelView(
        noise_floor_std_range=(0.1, 0.1),
        add_awgn=False,
        colored_noise_prob=0.5,
    )
    ones = torch.ones((16, 1, 64), dtype=torch.float32)
    m_out = mixed_col(Observation(x=ones, y={}, meta={"process": {}}), rng=torch.Generator().manual_seed(3))
    col_act = m_out.meta["samples"]["colored_noise_active"]
    snr_vals = m_out.meta["samples"]["realized_snr_db"].squeeze(-1)
    assert torch.isinf(snr_vals[~col_act]).all() and torch.all(snr_vals[~col_act] > 0)
    assert torch.isfinite(snr_vals[col_act]).all()

    # Empty batch/channel safety on FFT FIR and AcousticChannelView (Gemini L5, Codex L1).
    op_fft = CausalLinearMemoryOp(method="fft")
    assert op_fft(torch.zeros((0, 1, 8)), torch.ones((3,))).shape == (0, 1, 8)
    assert op_fft(torch.zeros((1, 0, 8)), torch.ones((3,))).shape == (1, 0, 8)
    assert view(Observation(x=torch.zeros((0, 1, 32)), y={}, meta={"process": {}})).x.shape == (0, 1, 32)

    # Representation guards on ComplexPowerNormalizeView, IQToPassbandView, AcousticReverbNode (Codex M4, Claude L8).
    from aiono import ComplexPowerNormalizeView, IQToPassbandView
    ac_even = Observation(x=torch.randn((2, 2, 16)), y={}, meta={"representation": "acoustic", "process": {}})
    with pytest.raises(ValueError, match="representation='acoustic'"):
        ComplexPowerNormalizeView()(ac_even)
    with pytest.raises(ValueError, match="representation='acoustic'"):
        IQToPassbandView(carrier_freq=0.25, bandwidth=0.2)(ac_even)
    with pytest.raises(ValueError, match="representation='iq'"):
        AcousticReverbNode(history_len=16, rir_len=5)(
            ProcessState(
                batch_size=1,
                device=torch.device("cpu"),
                data={"latent": torch.randn((1, 2, 32))},
                y={},
                meta={"_rf_representation": "iq"},
            ),
            rng=torch.Generator().manual_seed(1),
        )

    # Identity reverb preserves contract flags and reports +inf DRR; fast decay matches exact DRR.
    id_rev = AcousticReverbNode(history_len=0, rir_len=1, mic_fir_len=0)
    id_c = ChannelContract.default_univariate(2, 1, 16, torch.device("cpu")).replace(
        is_binary=torch.ones((2, 1), dtype=torch.bool)
    )
    id_out = id_rev(
        ProcessState(
            batch_size=2,
            device=torch.device("cpu"),
            data={"latent": torch.ones((2, 1, 16)), "channel_contract": id_c},
            y={},
            meta={},
        ),
        rng=torch.Generator().manual_seed(1),
    )
    assert bool(id_out.data["channel_contract"].is_binary.all().item())
    id_drr = id_out.meta["tier1_params"]["AcousticReverbNode"]["direct_to_reverb_db"]
    assert torch.isinf(id_drr).all() and torch.all(id_drr > 0)

    fast_rev = AcousticReverbNode(
        history_len=1,
        rir_len=2,
        decay_rate_range=(40.0, 40.0),
        direct_to_reverb_db_range=(0.0, 0.0),
        mic_fir_len=0,
    )
    imp = torch.zeros((1, 1, 8))
    imp[0, 0, 1] = 1.0
    imp_out = fast_rev(
        ProcessState(batch_size=1, device=torch.device("cpu"), data={"latent": imp}, y={}, meta={}),
        rng=torch.Generator().manual_seed(1),
    ).data["latent"][0, 0]
    realized_drr = 10.0 * math.log10(float(imp_out[1].square().item()) / float(imp_out[2].square().item()))
    assert abs(realized_drr - 0.0) <= 1e-4

    # _expand_event_durations leaves inactive event slots untouched.
    from aiono.processes.spectral import _expand_event_durations

    ev_schema = EventSchema(
        type_names=["acoustic_event"],
        param_names=["event_id", "duration", "active"],
        time_unit="samples",
    )
    ev_params = torch.tensor([[[0.0, 5.0, 1.0], [1.0, 7.0, 0.0]]])
    ev_state = ProcessState(
        batch_size=1,
        device=torch.device("cpu"),
        data={
            "events": EventBatch(
                times=torch.tensor([[2.0, 10.0]]),
                type_ids=torch.zeros((1, 2), dtype=torch.int64),
                params=ev_params,
                mask=torch.tensor([[True, False]]),
                schema=ev_schema,
                meta={},
            )
        },
        y={},
        meta={},
    )
    _expand_event_durations(ev_state, events_key="events", tail_len=4, total_len=32, node_name="test")
    assert float(ev_state.data["events"].params[0, 0, 1].item()) == 9.0
    assert float(ev_state.data["events"].params[0, 1, 1].item()) == 7.0

    # Round-2 L1: entirely noise-free batch still emits realized_snr_db (+inf or nan).
    nf_one = noop(
        Observation(x=torch.ones((1, 1, 16)), y={}, meta={"process": {}}),
        rng=torch.Generator().manual_seed(1),
    )
    nf_snr = nf_one.meta["samples"]["realized_snr_db"]
    assert torch.isinf(nf_snr).all() and torch.all(nf_snr > 0)
    nf_zero = noop(
        Observation(x=torch.zeros((1, 1, 16)), y={}, meta={"process": {}}),
        rng=torch.Generator().manual_seed(1),
    )
    assert torch.isnan(nf_zero.meta["samples"]["realized_snr_db"]).all()


def test_acoustic_packed_mixture_and_super_batch_pool_resume() -> None:
    burnin = resonator_burnin_history(0.90, decay_tol=1e-3, num_stages=3, freq_range=(0.03, 0.42))
    h_req = max(burnin, 64) + 32 + 14  # 112
    mix = PackedMixtureNode(
        family_key="ac_fam",
        families={
            "harmonic": HarmonicAcousticNode(
                seq_len=128,
                history_len=h_req,
                formant_radius_range=(0.80, 0.90),
                decay_tol=1e-3,
                emit_labels=False,
            ),
            "spec": SpectrogramPatchNode(
                seq_len=128,
                history_len=h_req,
                n_fft=64,
                hop_length=16,
                emit_labels=False,
            ),
        },
        history_len=h_req,
        output_keys=("latent", "channel_contract"),
    )
    views = {
        "clean": ViewChain(DenseLatentView()),
        "noisy": ViewChain(
            DenseLatentView(),
            AcousticChannelView(add_awgn=True, colored_noise_prob=0.5),
        ),
    }
    pipe = SynthPipeline(
        process=ProcessGraph(
            name="ac_mix_pool",
            graph=[
                mix,
                AcousticReverbNode(history_len=h_req, rir_len=33, mic_fir_len=15),
                HistoryCropNode(history_len=h_req, events_key="events"),
            ],
            outputs={"latent", "channel_contract"},
        ),
        views=views,
    )
    full = list(
        SuperBatchPool(
            pipeline=pipe,
            batch_size=4,
            device=torch.device("cpu"),
            seed=2026,
            pool_steps=4,
            max_batches=4,
            clone_slices=True,
        )
    )
    resumed = list(
        SuperBatchPool(
            pipeline=pipe,
            batch_size=4,
            device=torch.device("cpu"),
            seed=2026,
            pool_steps=4,
            start_batch_idx=2,
            max_batches=4,
            clone_slices=True,
        )
    )
    from aiono.views.channel import _resolve_upstream_representation
    assert len(full) == 4 and len(resumed) == 2
    for i in range(4):
        assert _resolve_upstream_representation(full[i]["clean"]) == "acoustic"
    for i in range(2):
        a = full[2 + i]["noisy"]
        b = resumed[i]["noisy"]
        assert torch.equal(a.x, b.x)
        assert a.view_meta("AcousticChannelView")["samples"]["noise_floor_std"].shape == (4,)
        assert a.view_meta("AcousticChannelView")["samples"]["realized_snr_db"].shape == (4, 1)


def test_eval_builders_and_unified_spectrum_builder() -> None:
    from aiono import InterventionSpec

    # Default build_eval_rf_protocols_pipeline preserves bit-exact counterfactual prefix parity (Codex H1).
    rf_cf = build_eval_rf_protocols_pipeline(
        seq_len=128,
        history_len=64,
        num_emitters_range=(1, 1),
        modulations=("qpsk",),
        burst_prob=0.0,
        with_multipath=False,
        jammer_prob=0.0,
    )
    rf_base = rf_cf(batch_size=4, device=torch.device("cpu"), batch_seed=123)["iq"].x
    # Run via full pipeline with batch_seed to verify IQ view prefix parity.
    rf_do_obs = rf_cf(
        batch_size=4,
        device=torch.device("cpu"),
        batch_seed=123,
        interventions=(
            InterventionSpec(target_channel=0, mode="zero", t_start=64 + 40, node_name="RFModulationNode"),
        ),
    )["iq"].x
    assert torch.equal(rf_base[:, :, :40], rf_do_obs[:, :, :40])
    assert not torch.equal(rf_base[:, :, 40:], rf_do_obs[:, :, 40:])

    # Passband builder validates worst-case anti-aliasing upfront (incl. float32 slack & OFDM scaling).
    with pytest.raises(ValueError, match="worst-case baseband occupied frequency"):
        build_eval_rf_protocols_pipeline(seq_len=128, with_passband_view=True)
    with pytest.raises(ValueError, match="worst-case baseband occupied frequency"):
        build_eval_rf_protocols_pipeline(
            seq_len=128,
            history_len=96,
            modulations=("qpsk",),
            samples_per_symbol_range=(4, 4),
            rrc_beta_range=(0.2, 0.2),
            carrier_freq_range=(0.08, 0.08),
            cfo_range=(0.02, 0.02),
            with_passband_view=True,
            passband_carrier_freq=0.25,
        )
    with pytest.raises(ValueError, match="samples_per_symbol_range"):
        build_eval_rf_protocols_pipeline(
            seq_len=128,
            modulations=("qpsk",),
            samples_per_symbol_range=(0, 1),
            with_passband_view=True,
        )
    with pytest.raises(ValueError, match="ofdm_n_fft"):
        build_eval_rf_protocols_pipeline(
            seq_len=128,
            modulations=("ofdm",),
            ofdm_n_fft=0,
            with_passband_view=True,
        )
    ofdm_pb = build_eval_rf_protocols_pipeline(
        seq_len=128,
        history_len=96,
        modulations=("ofdm",),
        ofdm_n_fft=64,
        ofdm_guard_subcarriers=24,
        carrier_freq_range=(0.14, 0.14),
        cfo_range=(0.0, 0.0),
        with_passband_view=True,
        passband_carrier_freq=0.25,
        passband_bandwidth=0.20,
    )
    assert ofdm_pb(batch_size=2, device=torch.device("cpu"), batch_seed=5)["passband"].x.shape == (2, 1, 128)

    rf_pipe = build_eval_rf_protocols_pipeline(
        seq_len=128,
        history_len=96,
        modulations=("bpsk", "qpsk", "gfsk"),
        samples_per_symbol_range=(8, 12),
        carrier_freq_range=(-0.04, 0.04),
        cfo_range=(-0.01, 0.01),
        jammer_prob=1.0,
        with_passband_view=True,
        passband_carrier_freq=0.25,
        passband_bandwidth=0.30,
    )
    rf_out = rf_pipe(batch_size=16, device=torch.device("cpu"), rng=torch.Generator().manual_seed(11))
    assert set(rf_out.keys()) == {"clean", "iq", "passband"}
    assert rf_out["iq"].x.shape == (16, 2, 128)
    assert rf_out["passband"].x.shape == (16, 1, 128)
    assert rf_out["iq"].meta["process"]["saw_text"] is False
    assert all(v["view"] != "EventStreamView" for v in rf_out["iq"].meta["views"])
    # Post-upconversion jammer inherits exact upstream rf_noise_floor_std (Round-2 H3/H2).
    pb_rf_entries = [v for v in rf_out["passband"].meta["views"] if v["view"] == "RFChannelView"]
    assert len(pb_rf_entries) == 2
    assert torch.equal(
        pb_rf_entries[0]["samples"]["noise_floor_std"],
        pb_rf_entries[1]["samples"]["noise_floor_std"],
    )

    ac_pipe = build_eval_acoustic_formants_pipeline(seq_len=512, formant_topology="cascade")
    ac_out = ac_pipe(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(12))
    assert set(ac_out.keys()) == {"clean", "noisy"}
    assert ac_out["noisy"].x.shape == (4, 1, 512)
    mi = ModelInput.from_observation(ac_out["noisy"], mask_unavailable=True)
    assert mi.x.shape == (4, 1, 512)
    assert ac_out["noisy"].meta["process"]["category"] == "eval"

    sp_pipe = build_eval_spectrogram_patterns_pipeline(seq_len=128, with_reverb=True)
    sp_out = sp_pipe(batch_size=4, device=torch.device("cpu"), rng=torch.Generator().manual_seed(13))
    assert sp_out["noisy"].x.shape == (4, 1, 128)
    assert sp_out["noisy"].meta["process"]["saw_text"] is False

    for dom, exp_c in (
        ("rf_protocols", 2),
        ("acoustic_formants", 1),
        ("spectrogram_patterns", 1),
    ):
        p = build_v2_spectrum_pipeline(domain=dom, seq_len=128)  # type: ignore[arg-type]
        out = p(batch_size=2, device=torch.device("cpu"), rng=torch.Generator().manual_seed(14))
        key = "iq" if dom == "rf_protocols" else "noisy"
        assert out[key].x.shape == (2, exp_c, 128)
        assert all(v["view"] != "EventStreamView" for v in out[key].meta["views"])
        assert out[key].y == {}

    with pytest.raises(ValueError, match="domain must be"):
        build_v2_spectrum_pipeline(domain="invalid")  # type: ignore[arg-type]


def test_harmonic_acoustic_coincident_sideband_interference() -> None:
    # Documents Round-9 M1: quasi-stationary sideband power summing is exact for
    # non-commensurate vibrato / steady tones, whereas commensurate f0 = vib_rate
    # retains bounded phase-dependent interference across complete vibrato cycles.
    def _run_db(vib_rate: float, vib_depth: float) -> tuple[torch.Tensor, torch.Tensor]:
        node = HarmonicAcousticNode(
            seq_len=1000,
            history_len=1000,
            modes=("harmonic_formant",),
            f0_range=(0.01, 0.01),
            vibrato_rate_range=(vib_rate, vib_rate),
            vibrato_depth_range=(vib_depth, vib_depth),
            num_harmonics_range=(16, 16),
            rolloff_exp_range=(0.6, 0.6),
            num_formants_range=(3, 3),
            formant_freq_range=(0.15, 0.15),
            formant_radius_range=(0.95, 0.95),
            formant_topology="cascade",
            full_sustain=True,
            snr_db_range=(0.0, 0.0),
            noise_floor_std_range=(1.0, 1.0),
        )
        y = node(
            ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={}),
            rng=torch.Generator().manual_seed(123),
        ).data["latent"][:, 0, 1000:].double()
        return 10.0 * y.square().mean(dim=-1).log10(), y

    db_off, _ = _run_db(0.01, 0.0)
    db_noncomm, _ = _run_db(0.009, 0.03)
    db_comm, y_comm = _run_db(0.01, 0.03)
    assert db_off.abs().max().item() < 1e-4
    assert db_noncomm.abs().max().item() < 1e-4
    assert torch.isfinite(db_comm).all()
    assert db_comm.abs().max().item() < 6.0
    # Five full cycles repeat identically while per-sample interference stays nonzero.
    assert (y_comm[:, 500:] - y_comm[:, :500]).abs().max().item() < 1e-6
    assert db_comm.abs().max().item() > 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_spectrum_s2_cuda_end_to_end() -> None:
    device = torch.device("cuda")
    ac_pipe = build_eval_acoustic_formants_pipeline(seq_len=256, with_reverb=True)
    sp_pipe = build_eval_spectrogram_patterns_pipeline(seq_len=256, with_reverb=True)
    for pipe in (ac_pipe, sp_pipe):
        pool_a = list(
            SuperBatchPool(
                pipeline=pipe,
                batch_size=8,
                device=device,
                seed=777,
                pool_steps=4,
                max_batches=4,
                clone_slices=True,
            )
        )
        pool_b = list(
            SuperBatchPool(
                pipeline=pipe,
                batch_size=8,
                device=device,
                seed=777,
                pool_steps=4,
                start_batch_idx=2,
                max_batches=4,
                clone_slices=True,
            )
        )
        assert torch.equal(pool_a[2]["noisy"].x, pool_b[0]["noisy"].x)
        assert torch.isfinite(pool_a[0]["noisy"].x).all()

    # CUDA FFT vs direct parity on CausalLinearMemoryOp.
    rng_g = torch.Generator(device=device).manual_seed(99)
    sig = torch.randn((4, 1, 128), generator=rng_g, device=device, dtype=torch.float64)
    ker = torch.randn((4, 1, 33), generator=rng_g, device=device, dtype=torch.float64)
    y_d = CausalLinearMemoryOp(method="direct")(sig, ker, use_float64=True)
    y_f = CausalLinearMemoryOp(method="fft")(sig, ker, use_float64=True)
    torch.testing.assert_close(y_f, y_d, rtol=1e-10, atol=1e-10)
