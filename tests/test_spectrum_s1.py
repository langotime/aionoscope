from __future__ import annotations

import math

import pytest
import torch

from aiono import (
    CausalLinearMemoryOp,
    ChannelContract,
    ComplexPowerNormalizeView,
    DenseLatentView,
    EventBatch,
    EventSchema,
    HistoryCropNode,
    IQToPassbandView,
    InterventionSpec,
    ModelInput,
    Observation,
    PackedMixtureNode,
    PhaseModulatorOp,
    ProcessGraph,
    ProcessState,
    RFChannelView,
    RFModulationNode,
    RFMultipathNode,
    SUPPORTED_RF_MODULATIONS,
    SuperBatchPool,
    SynthPipeline,
    VariatePermutationView,
    ViewChain,
    blelloch_complex_affine_scan,
    design_causal_gaussian_pulse_fp64,
    design_rrc_fir_fp64,
    resonator_pole_scan,
)
from tests.test_causality_harness import assert_causal_operator


def _seq_complex_affine(
    a_re: torch.Tensor,
    a_im: torch.Tensor,
    b_re: torch.Tensor,
    b_im: torch.Tensor,
    y0_re: torch.Tensor | None = None,
    y0_im: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    z_re = (
        torch.zeros(a_re.shape[:-1], dtype=torch.float64, device=a_re.device)
        if y0_re is None
        else y0_re.to(dtype=torch.float64)
    )
    z_im = (
        torch.zeros(a_re.shape[:-1], dtype=torch.float64, device=a_re.device)
        if y0_im is None
        else y0_im.to(dtype=torch.float64)
    )
    out_re = torch.empty(a_re.shape, dtype=torch.float64, device=a_re.device)
    out_im = torch.empty(a_re.shape, dtype=torch.float64, device=a_re.device)
    for t in range(a_re.shape[-1]):
        ar = a_re[..., t].to(dtype=torch.float64)
        ai = a_im[..., t].to(dtype=torch.float64)
        br = b_re[..., t].to(dtype=torch.float64)
        bi = b_im[..., t].to(dtype=torch.float64)
        next_re = ar * z_re - ai * z_im + br
        next_im = ar * z_im + ai * z_re + bi
        z_re, z_im = next_re, next_im
        out_re[..., t] = z_re
        out_im[..., t] = z_im
    return out_re, out_im


@pytest.mark.parametrize("seq_len", [0, 1, 2, 17, 128])
def test_blelloch_complex_affine_scan_matches_sequential(seq_len: int) -> None:
    rng = torch.Generator().manual_seed(11 + seq_len)
    shape = (4, 3, seq_len)
    a_re = torch.randn(shape, generator=rng, dtype=torch.float64) * 0.6
    a_im = torch.randn(shape, generator=rng, dtype=torch.float64) * 0.6
    b_re = torch.randn(shape, generator=rng, dtype=torch.float64)
    b_im = torch.randn(shape, generator=rng, dtype=torch.float64)
    y0_re = torch.randn(shape[:-1], generator=rng, dtype=torch.float64)
    y0_im = torch.randn(shape[:-1], generator=rng, dtype=torch.float64)

    got_re, got_im = blelloch_complex_affine_scan(
        a_re, a_im, b_re, b_im, y0_re, y0_im, use_float64=True
    )
    ref_re, ref_im = _seq_complex_affine(a_re, a_im, b_re, b_im, y0_re, y0_im)
    torch.testing.assert_close(got_re, ref_re, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(got_im, ref_im, rtol=1e-11, atol=1e-11)

    with pytest.raises(TypeError, match="real floating-point"):
        blelloch_complex_affine_scan(
            torch.complex(a_re.float(), a_im.float()), a_im, b_re, b_im
        )


def test_resonator_pole_scan_identities_and_bibo_vs_companion() -> None:
    rng = torch.Generator().manual_seed(2025)
    batch_size, seq_len = 3, 96
    x = torch.randn((batch_size, seq_len), generator=rng, dtype=torch.float64)
    r = torch.full((batch_size, seq_len), 0.9, dtype=torch.float64)
    omega = torch.full((batch_size, seq_len), 0.45, dtype=torch.float64)

    z_re, z_im = resonator_pole_scan(r, omega, x, output_mode="complex", use_float64=True)
    y_real = resonator_pole_scan(r, omega, x, output_mode="real", use_float64=True)
    y_allpole = resonator_pole_scan(r, omega, x, output_mode="imag_allpole", use_float64=True)
    torch.testing.assert_close(y_real, z_re, rtol=0, atol=0)

    r_s, w_s = 0.9, 0.45
    cos_w, sin_w = math.cos(w_s), math.sin(w_s)
    # Re(z_t) is pole-zero: z_re[t] - 2r cos(w) z_re[t-1] + r^2 z_re[t-2] = (1-r)(x[t] - r cos(w) x[t-1]).
    lhs_re = y_real[:, 2:] - 2 * r_s * cos_w * y_real[:, 1:-1] + (r_s**2) * y_real[:, :-2]
    rhs_re = (1.0 - r_s) * (x[:, 2:] - r_s * cos_w * x[:, 1:-1])
    torch.testing.assert_close(lhs_re, rhs_re, rtol=1e-11, atol=1e-11)

    # Im(z_t) / (r sin w) is pure 2-pole Klatt all-pole delayed by 1 sample.
    lhs_ap = y_allpole[:, 2:] - 2 * r_s * cos_w * y_allpole[:, 1:-1] + (r_s**2) * y_allpole[:, :-2]
    rhs_ap = (1.0 - r_s) * x[:, 1:-1]
    torch.testing.assert_close(lhs_ap, rhs_ap, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(y_allpole, z_im / (r_s * sin_w), rtol=1e-12, atol=1e-12)

    # BIBO stability under rapid switching vs companion-matrix blow-up (Lean counterexample).
    r_max = 0.9
    r_sw = torch.full((1, 40), r_max, dtype=torch.float64)
    om_sw = torch.tensor(
        [[0.0 if t % 2 == 0 else math.pi for t in range(40)]], dtype=torch.float64
    )
    x_unit = torch.ones((1, 40), dtype=torch.float64)
    zr_sw, zi_sw = resonator_pole_scan(r_sw, om_sw, x_unit, output_mode="complex", use_float64=True)
    mag = torch.sqrt(zr_sw.square() + zi_sw.square())
    assert float(mag.max().item()) <= 1.0 + 1e-12

    a_pos = torch.tensor([[1.8, -0.81], [1.0, 0.0]], dtype=torch.float64)
    a_neg = torch.tensor([[-1.8, -0.81], [1.0, 0.0]], dtype=torch.float64)
    p2 = a_neg @ a_pos
    eig_max = float(torch.linalg.eigvals(p2).abs().max().item())
    assert eig_max > 4.7

    # Verify float16 overflow guard after dividing Im(z_t) by tiny r * sin(omega).
    with pytest.raises(ValueError, match="overflowed"):
        resonator_pole_scan(
            torch.tensor([0.5, 0.5, 0.5], dtype=torch.float16),
            torch.tensor([1.0, math.pi / 2.0, 1e-6], dtype=torch.float16),
            torch.tensor([1.0, 0.0, 0.0], dtype=torch.float16),
            output_mode="imag_allpole",
            use_float64=True,
        )

    # Fail fast checks.
    with pytest.raises(ValueError, match="strictly in"):
        resonator_pole_scan(torch.tensor([1.0]), torch.tensor([0.5]), torch.tensor([1.0]))
    with pytest.raises(ValueError, match="sin\\(omega\\)"):
        resonator_pole_scan(
            torch.tensor([0.9]), torch.tensor([0.0]), torch.tensor([1.0]), output_mode="imag_allpole"
        )


def test_phase_modulator_and_pulse_designs() -> None:
    # Single carrier continuity + unit modulus + streaming time_offset invariance.
    freq = torch.full((2, 64), 0.12, dtype=torch.float32)
    mod_single = PhaseModulatorOp(mode="single")
    re, im = mod_single(freq)
    torch.testing.assert_close(re.square() + im.square(), torch.ones_like(re), rtol=1e-5, atol=1e-5)

    # Harmonic stack.
    mod_harm = PhaseModulatorOp(mode="harmonic_stack", num_harmonics=5)
    h_re, h_im = mod_harm(torch.full((2, 64), 0.03))
    assert h_re.shape == (2, 64) and h_im.shape == (2, 64)
    assert torch.isfinite(h_re).all() and torch.isfinite(h_im).all()

    # Orthogonal carrier grid streaming time_offset parity.
    c_freqs = torch.tensor([0.0625, 0.125, 0.1875], dtype=torch.float64)
    mod_grid = PhaseModulatorOp(mode="carrier_grid")
    full_re, full_im = mod_grid(carrier_freqs=c_freqs, seq_len=64, out_dtype=torch.float64)
    tail_re, tail_im = mod_grid(
        carrier_freqs=c_freqs, seq_len=32, time_offset=32, out_dtype=torch.float64
    )
    torch.testing.assert_close(full_re[32:], tail_re, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(full_im[32:], tail_im, rtol=1e-12, atol=1e-12)

    # RRC removable singularities at beta=0.25, sps=4 hit BOTH u=0 and |4*beta*u|=1.
    rrc = design_rrc_fir_fp64(0.25, samples_per_symbol=4, span_symbols=6)
    assert rrc.dtype == torch.float64
    assert torch.isfinite(rrc).all()
    torch.testing.assert_close(rrc.square().sum(), torch.tensor(1.0, dtype=torch.float64), atol=1e-12, rtol=0)

    gauss = design_causal_gaussian_pulse_fp64(0.3, samples_per_symbol=4, span_symbols=4)
    assert torch.isfinite(gauss).all()
    torch.testing.assert_close(gauss.sum(), torch.tensor(1.0, dtype=torch.float64), atol=1e-12, rtol=0)


def test_causal_linear_memory_op_causality_and_chunk_parity() -> None:
    rng = torch.Generator().manual_seed(7)
    x = torch.randn((3, 2, 64), generator=rng, dtype=torch.float32)
    h = torch.randn((3, 2, 9), generator=rng, dtype=torch.float32)
    op_full = CausalLinearMemoryOp(max_unfold_elements=10_000_000)
    op_chunk = CausalLinearMemoryOp(max_unfold_elements=64)

    y_full = op_full(x, h)
    y_chunk = op_chunk(x, h)
    torch.testing.assert_close(y_full, y_chunk, rtol=1e-5, atol=1e-5)
    assert torch.equal(op_full(x, h, use_float64=True), op_chunk(x, h, use_float64=True))

    assert_causal_operator(
        lambda sig, _rng: op_full(sig, h),
        x,
        origins=[8, 24, 48],
        seed=5,
    )
    assert CausalLinearMemoryOp.required_history_len(9) == 8

    # Single-tap [C, 1] with C == T == 2 must scale channels, not time (M1 / High-2).
    sig_2 = torch.ones((1, 2, 2), dtype=torch.float32)
    k_c1 = torch.tensor([[2.0], [3.0]], dtype=torch.float32)
    out_c1 = op_full(sig_2, k_c1)
    torch.testing.assert_close(
        out_c1,
        torch.tensor([[[2.0, 2.0], [3.0, 3.0]]], dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="2-D kernel shape"):
        op_full(sig_2, torch.ones((5, 1)))
    with pytest.raises(TypeError, match="real floating-point"):
        op_full(sig_2, k_c1, x_im=torch.complex(sig_2, sig_2))

    # PhaseModulatorOp validation (M10 / Low-10): scalar phase0=pi/2 on H=2 gives (0 + (-1))/sqrt(2).
    mod_h = PhaseModulatorOp(mode="harmonic_stack", num_harmonics=2)
    hr, hi = mod_h(torch.zeros((2, 8)), phase0=torch.tensor(math.pi / 2.0))
    torch.testing.assert_close(
        hr, torch.full_like(hr, -1.0 / math.sqrt(2.0)), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        hi, torch.full_like(hi, 1.0 / math.sqrt(2.0)), atol=1e-6, rtol=0
    )
    with pytest.raises(ValueError, match="time_offset"):
        mod_h(torch.zeros((2, 8)), time_offset=3)
    with pytest.raises(ValueError, match="phase0 shape"):
        mod_h(torch.zeros((2, 8)), phase0=torch.zeros((2, 5)))


@pytest.mark.parametrize("mod_name", SUPPORTED_RF_MODULATIONS)
def test_rf_modulation_all_modes_finite_and_contracts(mod_name: str) -> None:
    node = RFModulationNode(
        seq_len=128,
        history_len=48,
        num_emitters_range=(1, 2),
        modulations=(mod_name,),
        samples_per_symbol_range=(4, 4),
        rrc_span_symbols=6,
        burst_prob=0.5,
        emit_labels=False,
    )
    graph = ProcessGraph(
        name=f"rf_mod_{mod_name}",
        graph=[node, HistoryCropNode(history_len=48)],
        outputs={"latent", "channel_contract", "events"},
    )
    st = graph(4, torch.device("cpu"), rng=torch.Generator().manual_seed(42))
    assert st.latent is not None and st.latent.shape == (4, 2, 128)
    assert torch.isfinite(st.latent).all()
    assert st.contract is not None
    st.contract.validate_for_signal(st.latent, name=mod_name)
    assert st.meta.get("_has_disqualifying_role_meta") is True
    assert st.y == {}
    assert isinstance(st.events, EventBatch)
    assert st.events.schema.type_names == ["rf_burst"]
    assert torch.all(st.events.type_ids == 0)
    assert "emitter_id" in st.events.schema.param_names
    assert st.meta["tier1_params"]["RFModulationNode"]["saw_text"] is False


def test_rf_modulation_do_emitter_isolation_and_r1_prefix_parity() -> None:
    history_len = 32
    seq_len = 96
    t_start = history_len + 40
    node = RFModulationNode(
        seq_len=seq_len,
        history_len=history_len,
        num_emitters_range=(2, 2),
        modulations=("qpsk", "gfsk", "ofdm"),
        samples_per_symbol_range=(4, 4),
        rrc_span_symbols=6,
        burst_prob=0.0,
        snr_db_range=(10.0, 10.0),
        noise_floor_std_range=(0.1, 0.2),
    )
    graph = ProcessGraph(
        name="rf_do_emitter",
        graph=[node, HistoryCropNode(history_len=history_len)],
        outputs={"latent", "channel_contract", "events"},
    )
    base = graph(6, torch.device("cpu"), rng=torch.Generator().manual_seed(123))
    cf_zero = graph(
        6,
        torch.device("cpu"),
        rng=torch.Generator().manual_seed(123),
        interventions=(
            InterventionSpec(
                target_channel=0,
                mode="zero",
                t_start=t_start,
                node_name="RFModulationNode",
            ),
        ),
    )
    cf_scale = graph(
        6,
        torch.device("cpu"),
        rng=torch.Generator().manual_seed(123),
        interventions=(
            InterventionSpec(
                target_channel=1,
                mode="scale",
                value=3.0,
                t_start=t_start,
                node_name="RFModulationNode",
            ),
        ),
    )
    assert base.latent is not None and cf_zero.latent is not None and cf_scale.latent is not None
    # Bit-exact prefix parity before visible_start = 40.
    assert torch.equal(base.latent[:, :, :40], cf_zero.latent[:, :, :40])
    assert torch.equal(base.latent[:, :, :40], cf_scale.latent[:, :, :40])
    # Non-zero intervention effect at/after visible_start = 40.
    assert not torch.equal(base.latent[:, :, 40:], cf_zero.latent[:, :, 40:])
    assert not torch.equal(base.latent[:, :, 40:], cf_scale.latent[:, :, 40:])
    # Identical noise floor across factual/counterfactual runs (R1).
    assert torch.equal(
        base.meta["tier1_params"]["RFModulationNode"]["rf_noise_floor_std"],
        cf_zero.meta["tier1_params"]["RFModulationNode"]["rf_noise_floor_std"],
    )

    # Unsupported S1 modes and packed permute_batch fail fast.
    for bad_mode in ("constant", "shift", "permute_batch"):
        with pytest.raises(ValueError, match="Phase S1"):
            graph(
                2,
                torch.device("cpu"),
                rng=torch.Generator().manual_seed(1),
                interventions=(
                    InterventionSpec(
                        target_channel=0,
                        mode=bad_mode,
                        node_name="RFModulationNode",
                    ),
                ),
            )
    packed_state = ProcessState(
        batch_size=2,
        device=torch.device("cpu"),
        data={},
        y={},
        meta={"_in_packed_subbatch": True},
        interventions=(
            InterventionSpec(target_channel=0, mode="permute_batch", node_name="RFModulationNode"),
        ),
    )
    with pytest.raises(ValueError, match="PackedMixtureNode sub-batch"):
        node(packed_state, rng=torch.Generator().manual_seed(1))

    # Wrong node_name and unnamed node_name=None both fail fast (R7).
    with pytest.raises(ValueError, match="did not match"):
        graph(
            2,
            torch.device("cpu"),
            rng=torch.Generator().manual_seed(1),
            interventions=(
                InterventionSpec(target_channel=0, mode="zero", node_name="DoesNotExist"),
            ),
        )
    with pytest.raises(ValueError, match="explicit InterventionSpec.node_name"):
        graph(
            2,
            torch.device("cpu"),
            rng=torch.Generator().manual_seed(1),
            interventions=(InterventionSpec(target_channel=0, mode="zero", node_name=None),),
        )

    # Reusing a single generator advances RNG cleanly (M2 / M9).
    reused_rng = torch.Generator().manual_seed(404)
    st_a = node(
        ProcessState(batch_size=2, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=reused_rng,
    )
    st_b = node(
        ProcessState(batch_size=2, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=reused_rng,
    )
    assert not torch.equal(st_a.data["latent"], st_b.data["latent"])

    # Full-window zero sets EventBatch active=False; root enforces history_len >= L_rrc - 1.
    cf_full_zero = graph(
        4,
        torch.device("cpu"),
        rng=torch.Generator().manual_seed(123),
        interventions=(
            InterventionSpec(target_channel=0, mode="zero", node_name="RFModulationNode"),
        ),
    )
    assert not bool(cf_full_zero.events.mask[:, 0].any().item())
    with pytest.raises(ValueError, match="history_len="):
        RFModulationNode(
            seq_len=64, history_len=0, modulations=("bpsk",), samples_per_symbol_range=(4, 4)
        )
    with pytest.raises(ValueError, match="ofdm_cp_len"):
        RFModulationNode(
            seq_len=64, history_len=0, modulations=("ofdm",), ofdm_n_fft=32, ofdm_cp_len=33
        )


def test_rf_modulation_analytic_snr_and_packed_mixture_safe() -> None:
    node = RFModulationNode(
        seq_len=4096,
        history_len=48,
        num_emitters_range=(1, 1),
        modulations=("qpsk",),
        samples_per_symbol_range=(4, 4),
        rrc_span_symbols=6,
        burst_prob=0.0,
        snr_db_range=(10.0, 10.0),
        noise_floor_std_range=(0.1, 0.1),
    )
    view = RFChannelView(representation="iq", add_awgn=True)
    pipe = SynthPipeline(
        process=ProcessGraph(
            name="rf_snr",
            graph=[node, HistoryCropNode(history_len=48)],
            outputs={"latent", "channel_contract"},
        ),
        views={"clean": ViewChain(DenseLatentView(), view)},
    )
    obs = pipe(batch_size=16, device=torch.device("cpu"), rng=torch.Generator().manual_seed(77))["clean"]
    realized = obs.view_meta("RFChannelView")["samples"]["realized_snr_db"].mean().item()
    assert 8.5 <= realized <= 11.5

    # Default emit_labels=False runs cleanly inside PackedMixtureNode, preserves
    # _spectral_required_history_len (R3), and gathers rf_noise_floor_std into RFChannelView.
    mix_bad = PackedMixtureNode(
        family_key="rf_fam",
        families={
            "rf_a": RFModulationNode(
                seq_len=64, history_len=31, modulations=("bpsk",), samples_per_symbol_range=(4, 4)
            ),
            "rf_b": RFModulationNode(
                seq_len=64, history_len=31, modulations=("ofdm",), samples_per_symbol_range=(4, 4)
            ),
        },
        history_len=31,
        output_keys=("latent", "channel_contract"),
    )
    with pytest.raises(ValueError, match="insufficient"):
        ProcessGraph(
            name="rf_mix_bad_h",
            graph=[mix_bad, RFMultipathNode(history_len=31, num_taps=9), HistoryCropNode(history_len=31)],
            outputs={"latent", "channel_contract"},
        )(6, torch.device("cpu"), rng=torch.Generator().manual_seed(19))

    mix = PackedMixtureNode(
        family_key="rf_fam",
        families={
            "rf_a": RFModulationNode(
                seq_len=64, history_len=32, modulations=("bpsk",), samples_per_symbol_range=(4, 4)
            ),
            "rf_b": RFModulationNode(
                seq_len=64, history_len=32, modulations=("ofdm",), samples_per_symbol_range=(4, 4)
            ),
        },
        history_len=32,
        output_keys=("latent", "channel_contract"),
    )
    pipe_mix = SynthPipeline(
        process=ProcessGraph(
            name="rf_mix",
            graph=[mix, HistoryCropNode(history_len=32)],
            outputs={"latent", "channel_contract"},
        ),
        views={"iq": ViewChain(DenseLatentView(), RFChannelView(representation="iq"))},
    )
    obs_mix = pipe_mix(batch_size=6, device=torch.device("cpu"), rng=torch.Generator().manual_seed(19))["iq"]
    assert obs_mix.x.shape == (6, 2, 64) and torch.isfinite(obs_mix.x).all()
    assert obs_mix.view_meta("RFChannelView")["samples"]["noise_floor_std"].shape == (6,)


def test_rf_multipath_history_budget_and_causality() -> None:
    # RRC (span 6, sps 4 -> L=25, tail=24) + multipath (L=9, tail=8) -> H_req = 32.
    mod = RFModulationNode(
        seq_len=64,
        history_len=31,
        modulations=("bpsk",),
        samples_per_symbol_range=(4, 4),
        rrc_span_symbols=6,
    )
    mp_bad = RFMultipathNode(history_len=31, num_taps=9, k_factor_db_range=(0.0, 6.0))
    with pytest.raises(ValueError, match="insufficient"):
        ProcessGraph(
            name="rf_mp_bad",
            graph=[mod, mp_bad, HistoryCropNode(history_len=31)],
            outputs={"latent"},
        )(2, torch.device("cpu"), rng=torch.Generator().manual_seed(3))

    mod_ok = RFModulationNode(
        seq_len=64,
        history_len=32,
        modulations=("bpsk",),
        samples_per_symbol_range=(4, 4),
        rrc_span_symbols=6,
    )
    mp_ok = RFMultipathNode(history_len=32, num_taps=9, k_factor_db_range=(0.0, 6.0))
    st = ProcessGraph(
        name="rf_mp_ok",
        graph=[mod_ok, mp_ok, HistoryCropNode(history_len=32)],
        outputs={"latent", "channel_contract"},
    )(4, torch.device("cpu"), rng=torch.Generator().manual_seed(3))
    assert st.latent is not None and st.latent.shape == (4, 2, 64)

    # Bit-exact causality of RFMultipathNode itself.
    raw = torch.randn((2, 2, 96))
    mp_test = RFMultipathNode(history_len=16, num_taps=8)

    def _run_mp(sig: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        s = ProcessState(
            batch_size=2,
            device=sig.device,
            data={"latent": sig},
            y={},
            meta={},
        )
        return mp_test(s, rng=rng).data["latent"]

    assert_causal_operator(_run_mp, raw, origins=[16, 40, 72], seed=9)

    # C1: RFMultipathNode rejects unaligned future_cutoff before mixing I and Q.
    bad_contract = ChannelContract.default_univariate(2, 2, 96, torch.device("cpu")).replace(
        origin=torch.full((2,), 6, dtype=torch.int64),
        future_cutoff=torch.tensor([[6, 3], [6, 3]], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="pair-aligned future_cutoff"):
        mp_test(
            ProcessState(
                batch_size=2,
                device=torch.device("cpu"),
                data={"latent": raw, "channel_contract": bad_contract},
                y={},
                meta={},
            ),
            rng=torch.Generator().manual_seed(1),
        )

    # H2: RFMultipathNode rejects post-crop execution.
    with pytest.raises(ValueError, match="cannot run after HistoryCropNode"):
        mp_test(
            ProcessState(
                batch_size=2,
                device=torch.device("cpu"),
                data={"latent": raw},
                y={},
                meta={"_history_cropped": True},
            ),
            rng=torch.Generator().manual_seed(1),
        )


def test_history_crop_event_batch_straddling() -> None:
    schema = EventSchema(
        type_names=["burst"],
        param_names=["emitter_id", "duration"],
        time_unit="samples",
    )
    # H=10, L=20 -> keep window [10, 30)
    times = torch.tensor([[2.0, 5.0, 10.0, 15.0, 25.0, 30.0]], dtype=torch.float32)
    durations = torch.tensor([[5.0, 10.0, 0.0, 4.0, 12.0, 5.0]], dtype=torch.float32)
    emitter_id = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]], dtype=torch.float32)
    params = torch.stack([emitter_id, durations], dim=-1)
    mask = torch.ones((1, 6), dtype=torch.bool)
    events = EventBatch(
        times=times,
        type_ids=torch.zeros((1, 6), dtype=torch.int64),
        params=params,
        mask=mask,
        schema=schema,
        meta={},
    )
    state = ProcessState(
        batch_size=1,
        device=torch.device("cpu"),
        data={"latent": torch.zeros((1, 2, 30)), "events": events},
        y={},
        meta={},
    )
    out = HistoryCropNode(history_len=10, events_key="events")(
        state, rng=torch.Generator().manual_seed(0)
    )
    ev = out.data["events"]
    assert torch.equal(ev.mask, torch.tensor([[False, True, True, True, True, False]]))
    torch.testing.assert_close(ev.times[0, 1:5], torch.tensor([0.0, 0.0, 5.0, 15.0]))
    torch.testing.assert_close(ev.params[0, 1:5, 1], torch.tensor([5.0, 0.0, 4.0, 5.0]))


def test_rf_channel_iq_passband_complex_norm_and_block_perm() -> None:
    # Passband rejects complex impairments.
    with pytest.raises(ValueError, match="does not support complex impairments"):
        RFChannelView(representation="passband", cfo_range=(-0.05, 0.05))
    with pytest.raises(ValueError, match="does not support complex impairments"):
        RFChannelView(representation="passband", rapp_smoothness=2.0)

    # Anti-aliasing guard on IQToPassbandView.
    with pytest.raises(ValueError, match="anti-aliasing"):
        IQToPassbandView(carrier_freq=0.05, bandwidth=0.12)
    with pytest.raises(ValueError, match="anti-aliasing"):
        IQToPassbandView(carrier_freq=0.45, bandwidth=0.12)

    rng = torch.Generator().manual_seed(99)
    sig = torch.randn((4, 4, 128), generator=rng, dtype=torch.float32)
    contract = ChannelContract.default_univariate(4, 4, 128, torch.device("cpu")).replace(
        origin=torch.full((4,), 64, dtype=torch.int64),
        is_binary=torch.zeros((4, 4), dtype=torch.bool),
    )
    obs = Observation(x=sig, y={}, meta={"process": {"seed": 12}}, contract=contract)

    # CFO power invariance (no noise/imbalance/PA).
    cfo_view = RFChannelView(
        representation="iq",
        cfo_range=(0.07, 0.07),
        noise_floor_std_range=(0.1, 0.1),
        add_awgn=False,
    )
    cfo_obs = cfo_view(obs, rng=torch.Generator().manual_seed(3))
    p_in = sig[:, 0::2, :].square() + sig[:, 1::2, :].square()
    p_out = cfo_obs.x[:, 0::2, :].square() + cfo_obs.x[:, 1::2, :].square()
    torch.testing.assert_close(p_in, p_out, rtol=1e-5, atol=1e-5)

    # ComplexPowerNormalizeView commutes with CFO, is causal, flags firewall, rejects upstream perm.
    cpn = ComplexPowerNormalizeView()
    assert torch.allclose(
        cpn(cfo_obs).x, cfo_view(cpn(obs), rng=torch.Generator().manual_seed(3)).x, atol=1e-5
    )
    norm_obs = cpn(obs)
    assert norm_obs.meta["firewall_has_origin_fitted_transform"] is True
    mi = ModelInput.from_observation(norm_obs, mask_unavailable=True)
    assert mi.has_origin_fitted_transform is True
    assert_causal_operator(
        lambda t, _rng: cpn(
            Observation(x=t, y={}, meta={"process": {"seed": 12}}, contract=contract)
        ).x,
        sig,
        origins=64,
        seed=8,
    )
    perm2 = VariatePermutationView(block_size=2)
    permed = perm2(norm_obs, rng=torch.Generator().manual_seed(11))
    p = permed.meta["perm"]
    # Every pair (2m, 2m+1) stays contiguous and even-aligned.
    assert torch.all(p[:, 0::2] % 2 == 0)
    assert torch.equal(p[:, 1::2], p[:, 0::2] + 1)
    with pytest.raises(ValueError, match="cannot follow VariatePermutationView"):
        cpn(permed)
    with pytest.raises(ValueError, match="contiguous blocks"):
        VariatePermutationView(
            block_size=2,
            fixed_perm=torch.tensor([0, 2, 1, 3], dtype=torch.int64),
        )

    # IQToPassbandView collapses 2M -> M, preserves contract, mints fresh alignment_token (H8).
    up = IQToPassbandView(carrier_freq=0.25, bandwidth=0.2)
    pb_obs = up(obs)
    assert pb_obs.x.shape == (4, 2, 128)
    assert pb_obs.contract is not None and pb_obs.contract.channel_mask.shape == (4, 2)
    assert pb_obs.alignment_token != obs.alignment_token
    # Representation guards (M4 / H8).
    with pytest.raises(ValueError, match="representation='passband'"):
        up(pb_obs)
    with pytest.raises(ValueError, match="representation='passband'"):
        RFChannelView(representation="iq", noise_floor_std_range=(0.1, 0.1))(pb_obs)
    with pytest.raises(ValueError, match="representation='passband'"):
        cpn(pb_obs)
    with pytest.raises(ValueError, match="breaks I/Q pairs"):
        up(VariatePermutationView(block_size=1)(obs, rng=torch.Generator().manual_seed(1)))
    assert_causal_operator(
        lambda t, _rng: up(Observation(x=t, y={}, meta={"process": {"seed": 12}})).x,
        sig,
        origins=[16, 64, 96],
        seed=2,
    )

    # H9: rotation-invariant sparse bfloat16 normalization equivariance.
    sparse_bf16 = torch.zeros((1, 2, 100), dtype=torch.bfloat16)
    sparse_bf16[0, 0, 0] = 1.0
    rot_bf16 = torch.zeros((1, 2, 100), dtype=torch.bfloat16)
    rot_bf16[0, 0, 0] = 0.7071
    rot_bf16[0, 1, 0] = 0.7071
    s0 = cpn(Observation(x=sparse_bf16, y={}, meta={"process": {"seed": 1}})).meta["samples"]["scale"]
    s1 = cpn(Observation(x=rot_bf16, y={}, meta={"process": {"seed": 1}})).meta["samples"]["scale"]
    torch.testing.assert_close(s0, s1, rtol=1e-2, atol=1e-3)
    assert float(s0.item()) < 0.2

    # M7 / M8: jammer does not inflate realized_snr_db; Rapp PA stays finite at high smoothness.
    jam_view = RFChannelView(
        representation="iq",
        jammer_prob=1.0,
        jammer_jsr_db_range=(30.0, 30.0),
        rapp_smoothness=200.0,
        rapp_saturation_amp_range=(1.0, 1.0),
        noise_floor_std_range=(0.1, 0.1),
    )
    large_sig = torch.full((2, 2, 128), 10.0, dtype=torch.float32)
    jam_obs = jam_view(
        Observation(x=large_sig, y={}, meta={"process": {"seed": 2}}),
        rng=torch.Generator().manual_seed(5),
    )
    assert torch.isfinite(jam_obs.x).all()
    assert float(jam_obs.x.abs().max().item()) > 0.5
    s_meta = jam_obs.meta["samples"]
    assert float(s_meta["realized_sinr_db"].mean().item()) < float(s_meta["realized_snr_db"].mean().item()) - 10.0

    # seq_len == 0 safety on ComplexPowerNormalizeView.
    empty_obs = Observation(x=torch.zeros((2, 2, 0), dtype=torch.float32), y={}, meta={"process": {"seed": 1}})
    assert cpn(empty_obs).x.shape == (2, 2, 0)


def test_super_batch_pool_slice_and_mid_pool_resume() -> None:
    history_len = 32
    seq_len = 64
    pipe = SynthPipeline(
        process=ProcessGraph(
            name="rf_pool_test",
            graph=[
                RFModulationNode(
                    seq_len=seq_len,
                    history_len=history_len,
                    num_emitters_range=(1, 2),
                    modulations=("bpsk", "qpsk", "gfsk", "ofdm"),
                    samples_per_symbol_range=(4, 4),
                    rrc_span_symbols=6,
                ),
                RFMultipathNode(history_len=history_len, num_taps=9, k_factor_db_range=(0.0, 6.0)),
                HistoryCropNode(history_len=history_len),
            ],
            outputs={"latent", "channel_contract", "events"},
        ),
        views={
            "iq": ViewChain(
                DenseLatentView(),
                RFChannelView(
                    representation="iq",
                    cfo_range=(-0.03, 0.03),
                    phase_noise_std_range=(0.0, 0.01),
                    iq_gain_imbalance_db_range=(-0.5, 0.5),
                    iq_phase_imbalance_rad_range=(-0.05, 0.05),
                    rapp_smoothness=2.0,
                    jammer_prob=0.25,
                ),
                ComplexPowerNormalizeView(),
                VariatePermutationView(block_size=2),
            )
        },
    )
    pool_full = list(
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
    pool_resume = list(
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
    assert len(pool_full) == 4 and len(pool_resume) == 2
    for step_offset in range(2):
        obs_a = pool_full[2 + step_offset]["iq"]
        obs_b = pool_resume[step_offset]["iq"]
        assert torch.equal(obs_a.x, obs_b.x)
        assert obs_a.meta["process"]["tier1_params"]["RFModulationNode"]["rf_noise_floor_std"].shape == (4,)
        assert obs_a.view_meta("RFChannelView")["samples"]["realized_snr_db"].shape == (4, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_spectrum_s1_cuda_end_to_end_and_do_emitter() -> None:
    device = torch.device("cuda")
    history_len = 48
    seq_len = 256
    t_start = history_len + 96

    # Verify complex affine scan and resonator on CUDA.
    rng_c = torch.Generator(device=device).manual_seed(55)
    x = torch.randn((4, 128), generator=rng_c, device=device, dtype=torch.float64)
    y_ap = resonator_pole_scan(
        torch.full((4, 128), 0.9, device=device, dtype=torch.float64),
        torch.full((4, 128), 0.4, device=device, dtype=torch.float64),
        x,
        output_mode="imag_allpole",
        use_float64=True,
    )
    assert y_ap.device.type == "cuda" and torch.isfinite(y_ap).all()

    pipe = SynthPipeline(
        process=ProcessGraph(
            name="rf_cuda_e2e",
            graph=[
                RFModulationNode(
                    seq_len=seq_len,
                    history_len=history_len,
                    num_emitters_range=(2, 3),
                    samples_per_symbol_range=(4, 6),
                    rrc_span_symbols=6,
                ),
                RFMultipathNode(history_len=history_len, num_taps=9, k_factor_db_range=(0.0, 6.0)),
                HistoryCropNode(history_len=history_len),
            ],
            outputs={"latent", "channel_contract", "events"},
        ),
        views={
            "iq": ViewChain(
                DenseLatentView(),
                RFChannelView(
                    representation="iq",
                    cfo_range=(-0.03, 0.03),
                    phase_noise_std_range=(0.0, 0.01),
                    iq_gain_imbalance_db_range=(-0.5, 0.5),
                    iq_phase_imbalance_rad_range=(-0.05, 0.05),
                    rapp_smoothness=2.0,
                    jammer_prob=0.25,
                ),
                ComplexPowerNormalizeView(),
                VariatePermutationView(block_size=2),
            ),
            "iq_raw": ViewChain(
                DenseLatentView(),
                RFChannelView(
                    representation="iq",
                    cfo_range=(-0.03, 0.03),
                    phase_noise_std_range=(0.0, 0.01),
                    iq_gain_imbalance_db_range=(-0.5, 0.5),
                    iq_phase_imbalance_rad_range=(-0.05, 0.05),
                    rapp_smoothness=2.0,
                    jammer_prob=0.25,
                ),
            ),
        },
    )
    pipe_pb = SynthPipeline(
        process=ProcessGraph(
            name="rf_cuda_pb",
            graph=[
                RFModulationNode(
                    seq_len=seq_len,
                    history_len=history_len,
                    modulations=("bpsk",),
                    samples_per_symbol_range=(8, 8),
                    carrier_freq_range=(-0.05, 0.05),
                    rrc_span_symbols=6,
                ),
                HistoryCropNode(history_len=history_len),
            ],
            outputs={"latent", "channel_contract"},
        ),
        views={
            "pb": ViewChain(
                DenseLatentView(),
                IQToPassbandView(carrier_freq=0.25, bandwidth=0.25),
                RFChannelView(representation="passband", jammer_prob=0.25),
            ),
        },
    )
    base = pipe(batch_size=8, device=device, rng=torch.Generator(device=device).manual_seed(777))
    pb_out = pipe_pb(batch_size=8, device=device, rng=torch.Generator(device=device).manual_seed(778))
    cf = pipe(
        batch_size=8,
        device=device,
        rng=torch.Generator(device=device).manual_seed(777),
        interventions=(
            InterventionSpec(
                target_channel=0,
                mode="zero",
                t_start=t_start,
                node_name="RFModulationNode",
            ),
        ),
    )
    assert base["iq"].x.device.type == "cuda" and torch.isfinite(base["iq"].x).all()
    assert pb_out["pb"].x.shape == (8, 1, seq_len) and torch.isfinite(pb_out["pb"].x).all()
    # Bit-exact prefix parity before visible_start = 96 after multipath + crop + RFChannelView
    # (before origin-fitted ComplexPowerNormalizeView, whose default origin covers full L).
    assert torch.equal(base["iq_raw"].x[:, :, :96], cf["iq_raw"].x[:, :, :96])
    assert not torch.equal(base["iq_raw"].x[:, :, 96:], cf["iq_raw"].x[:, :, 96:])
    assert base["iq"].view_meta("ComplexPowerNormalizeView")["firewall_has_origin_fitted_transform"] is True
    assert ModelInput.from_observation(base["iq"], mask_unavailable=True).has_origin_fitted_transform is True

    # SuperBatchPool slice & mid-pool resume parity on CUDA.
    pool_full = list(
        SuperBatchPool(
            pipeline=pipe, batch_size=4, device=device, seed=888, pool_steps=4, max_batches=4, clone_slices=True
        )
    )
    pool_resume = list(
        SuperBatchPool(
            pipeline=pipe,
            batch_size=4,
            device=device,
            seed=888,
            pool_steps=4,
            start_batch_idx=2,
            max_batches=4,
            clone_slices=True,
        )
    )
    assert torch.equal(pool_full[2]["iq"].x, pool_resume[0]["iq"].x)
    assert torch.equal(pool_full[3]["iq"].x, pool_resume[1]["iq"].x)


def test_review_fixes_cpm_ook_metadata_antialias_and_planner() -> None:
    from aiono import PostCouplingRolePlanner

    # H1 / H6: MSK is true 1REC (constant +/- 0.25/sps cycles/sample phase increments).
    sps = 4
    msk_node = RFModulationNode(
        seq_len=128,
        history_len=0,
        modulations=("msk",),
        samples_per_symbol_range=(sps, sps),
        carrier_freq_range=(0.0, 0.0),
        burst_prob=0.0,
    )
    st_msk = msk_node(
        ProcessState(batch_size=4, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(31),
    )
    sig_m = st_msk.data["latent"].double()
    z = torch.complex(sig_m[:, 0, :], sig_m[:, 1, :])
    dphi = torch.angle(z[:, 1:] * torch.conj(z[:, :-1])) / (2.0 * math.pi)
    expected_step = 0.25 / float(sps)  # 0.0625 cycles/sample
    assert torch.allclose(dphi.abs(), torch.full_like(dphi, expected_step), atol=1e-5)

    # M4: OOK nominal power matches analytic unit power even with short RRC span=2.
    ook_node = RFModulationNode(
        seq_len=4096,
        history_len=8,
        modulations=("ook",),
        samples_per_symbol_range=(4, 4),
        rrc_span_symbols=2,
        rrc_beta_range=(0.2, 0.2),
        carrier_freq_range=(0.0, 0.0),
        burst_prob=0.0,
        snr_db_range=(0.0, 0.0),
        noise_floor_std_range=(1.0, 1.0),
    )
    st_ook = ook_node(
        ProcessState(batch_size=32, device=torch.device("cpu"), data={}, y={}, meta={}),
        rng=torch.Generator().manual_seed(32),
    )
    ook_pow = (st_ook.data["latent"][:, 0, 8:].square() + st_ook.data["latent"][:, 1, 8:].square()).mean().item()
    assert 0.92 <= ook_pow <= 1.08

    # H2 / M2: actual carrier frequency matches applied shift for FHSS/LoRa/OFDM.
    for mod_name, scale in (("fhss", 0.5), ("lora_css", 0.4), ("ofdm", 0.25)):
        n = RFModulationNode(
            seq_len=128,
            history_len=0,
            modulations=(mod_name,),
            carrier_freq_range=(0.2, 0.2),
            burst_prob=0.0,
        )
        st_m = n(
            ProcessState(batch_size=2, device=torch.device("cpu"), data={}, y={}, meta={}),
            rng=torch.Generator().manual_seed(11),
        )
        fc_rec = float(st_m.meta["tier1_params"]["RFModulationNode"]["carrier_freq"].mean().item())
        assert math.isclose(fc_rec, 0.2 * scale, rel_tol=1e-5, abs_tol=1e-5)

    # H3 / H7: IQToPassbandView rejects wideband upstream RF spectrum.
    wide_pipe = SynthPipeline(
        process=ProcessGraph(
            name="wide_rf",
            graph=[
                RFModulationNode(
                    seq_len=128,
                    history_len=48,
                    modulations=("bpsk",),
                    samples_per_symbol_range=(4, 4),
                    carrier_freq_range=(0.2, 0.2),
                    burst_prob=0.0,
                ),
                HistoryCropNode(history_len=48),
            ],
            outputs={"latent", "channel_contract"},
        ),
        views={"pb": ViewChain(DenseLatentView(), IQToPassbandView(carrier_freq=0.25, bandwidth=0.2))},
    )
    with pytest.raises(ValueError, match="anti-aliasing violation against upstream spectrum"):
        wide_pipe(batch_size=2, device=torch.device("cpu"), rng=torch.Generator().manual_seed(5))

    # H4 (Codex): PostCouplingRolePlanner rejects raw stacked I/Q.
    planner = PostCouplingRolePlanner(seq_len=64, history_len=24)
    st_iq = RFModulationNode(
        seq_len=64, history_len=24, modulations=("bpsk",), samples_per_symbol_range=(4, 4)
    )(ProcessState(batch_size=2, device=torch.device("cpu"), data={}, y={}, meta={}), rng=torch.Generator().manual_seed(9))
    with pytest.raises(ValueError, match="raw stacked I/Q"):
        planner(st_iq, rng=torch.Generator().manual_seed(10))

    # Medium-8: HistoryCropNode validates time_unit == 'samples'.
    bad_ev = EventBatch(
        times=torch.zeros((1, 1)),
        type_ids=torch.zeros((1, 1), dtype=torch.int64),
        params=torch.zeros((1, 1, 1)),
        mask=torch.ones((1, 1), dtype=torch.bool),
        schema=EventSchema(type_names=["x"], param_names=["duration"], time_unit="seconds"),
        meta={},
    )
    with pytest.raises(ValueError, match="time_unit == 'samples'"):
        HistoryCropNode(history_len=4)(
            ProcessState(
                batch_size=1,
                device=torch.device("cpu"),
                data={"latent": torch.zeros((1, 2, 16)), "events": bad_ev},
                y={},
                meta={},
            ),
            rng=torch.Generator().manual_seed(0),
        )

    # C1 bypass: RFMultipathNode rejects contract_key=None or alternate contract_key when channel_contract exists.
    aligned_cc = ChannelContract.default_univariate(1, 2, 16, torch.device("cpu"))
    misaligned_cc = aligned_cc.replace(
        channel_mask=torch.tensor([[True, False]]),
        target_mask=torch.tensor([[True, False]]),
    )
    for bad_ckey in (None, "alt_contract"):
        with pytest.raises(ValueError, match="cannot bypass 'channel_contract'"):
            RFMultipathNode(history_len=4, num_taps=4, contract_key=bad_ckey)(
                ProcessState(
                    batch_size=1,
                    device=torch.device("cpu"),
                    data={
                        "latent": torch.zeros((1, 2, 16)),
                        "channel_contract": misaligned_cc,
                        "alt_contract": aligned_cc,
                    },
                    y={},
                    meta={},
                ),
                rng=torch.Generator().manual_seed(0),
            )

    # H2: RFModulationNode rejects post-crop execution.
    with pytest.raises(ValueError, match="cannot run after HistoryCropNode"):
        msk_node(
            ProcessState(
                batch_size=1,
                device=torch.device("cpu"),
                data={},
                y={},
                meta={"_history_cropped": True},
            ),
            rng=torch.Generator().manual_seed(0),
        )

    # H7: RFChannelView -> ComplexPowerNormalizeView -> IQToPassbandView retains CFO edge.
    base_iq = Observation(
        x=torch.randn((2, 2, 64), generator=torch.Generator().manual_seed(1)),
        y={},
        meta={"process": {"seed": 1}},
    )
    cfo_only = RFChannelView(
        representation="iq", cfo_range=(0.3, 0.3), noise_floor_std_range=(0.1, 0.1), add_awgn=False
    )(base_iq, rng=torch.Generator().manual_seed(2))
    normed_cfo = ComplexPowerNormalizeView()(cfo_only)
    with pytest.raises(ValueError, match="anti-aliasing violation against upstream spectrum"):
        IQToPassbandView(carrier_freq=0.25, bandwidth=0.2)(normed_cfo)

    # H8: perm -> upconvert -> upconvert must reject second passband conversion (including standalone perm).
    p_iq = Observation(
        x=torch.randn((2, 4, 64), generator=torch.Generator().manual_seed(3)),
        y={},
        meta={"process": {"seed": 3}},
    )
    permed_4 = VariatePermutationView(block_size=2)(p_iq, rng=torch.Generator().manual_seed(4))
    pb_2 = IQToPassbandView(carrier_freq=0.25, bandwidth=0.2)(permed_4)
    with pytest.raises(ValueError, match="representation='passband'"):
        IQToPassbandView(carrier_freq=0.25, bandwidth=0.2)(pb_2)
    pb_1pair = IQToPassbandView(carrier_freq=0.25, bandwidth=0.2)(p_iq)
    permed_pb = VariatePermutationView(block_size=1)(pb_1pair, rng=torch.Generator().manual_seed(44))
    with pytest.raises(ValueError, match="representation='passband'"):
        IQToPassbandView(carrier_freq=0.25, bandwidth=0.2)(permed_pb)

    # H7: standalone RFChannelView(cfo=0.3) -> VariatePermutationView(block_size=2) -> IQToPassbandView retains CFO.
    permed_cfo = VariatePermutationView(block_size=2)(cfo_only, rng=torch.Generator().manual_seed(45))
    with pytest.raises(ValueError, match="anti-aliasing violation against upstream spectrum"):
        IQToPassbandView(carrier_freq=0.25, bandwidth=0.2)(permed_cfo)

    # Jammer actual sampled frequency (no spurious 0.35 floor): rf_max_occupied_freq matches |jammer_freq|.
    jam_obs = RFChannelView(
        representation="iq",
        jammer_prob=1.0,
        noise_floor_std_range=(0.1, 0.1),
        add_awgn=False,
    )(base_iq, rng=torch.Generator().manual_seed(46))
    j_max = float(jam_obs.meta["samples"]["jammer_freq"].abs().max().item())
    assert math.isclose(jam_obs.meta["rf_max_occupied_freq"], j_max, rel_tol=1e-6, abs_tol=1e-6)
    # Deterministic low-freq (0.1) passes f_c=0.25, high-freq (0.3) fails anti-aliasing.
    low_jam_obs = Observation(
        x=base_iq.x,
        y={},
        meta={
            "view": "RFChannelView",
            "representation": "iq",
            "samples": {
                "jammer_active": torch.ones((2, 1), dtype=torch.bool),
                "jammer_freq": torch.full((2, 1), 0.1),
            },
            "process": {"seed": 1},
        },
    )
    assert IQToPassbandView(carrier_freq=0.25, bandwidth=0.2)(low_jam_obs).x.shape == (2, 1, 64)
    high_jam_obs = Observation(
        x=base_iq.x,
        y={},
        meta={
            "view": "RFChannelView",
            "representation": "iq",
            "samples": {
                "jammer_active": torch.ones((2, 1), dtype=torch.bool),
                "jammer_freq": torch.full((2, 1), 0.3),
            },
            "process": {"seed": 1},
        },
    )
    with pytest.raises(ValueError, match="anti-aliasing violation against upstream spectrum"):
        IQToPassbandView(carrier_freq=0.25, bandwidth=0.2)(high_jam_obs)

    # H9 / M11: float64 hypot prevents overflow at 1e200.
    huge = torch.zeros((1, 2, 16), dtype=torch.float64)
    huge[0, 0, :] = 1e200
    huge_obs = Observation(x=huge, y={}, meta={"process": {"seed": 5}})
    huge_norm = ComplexPowerNormalizeView()(huge_obs)
    torch.testing.assert_close(huge_norm.x[0, 0, :], torch.ones(16, dtype=torch.float64), rtol=1e-12, atol=1e-12)
    huge_rapp = RFChannelView(
        representation="iq",
        rapp_smoothness=2.0,
        rapp_saturation_amp_range=(1.0, 1.0),
        noise_floor_std_range=(0.1, 0.1),
        add_awgn=False,
    )(huge_obs, rng=torch.Generator().manual_seed(6))
    torch.testing.assert_close(huge_rapp.x[0, 0, :], torch.ones(16, dtype=torch.float64), rtol=1e-12, atol=1e-12)

    # M5: RFMultipathNode rejects negative durations before adding tail.
    neg_ev = EventBatch(
        times=torch.zeros((1, 1)),
        type_ids=torch.zeros((1, 1), dtype=torch.int64),
        params=torch.tensor([[[-0.0, -1.0, 1.0]]]),
        mask=torch.ones((1, 1), dtype=torch.bool),
        schema=EventSchema(type_names=["rf_burst"], param_names=["emitter_id", "duration", "active"], time_unit="samples"),
        meta={},
    )
    with pytest.raises(ValueError, match="non-negative"):
        RFMultipathNode(history_len=4, num_taps=4)(
            ProcessState(
                batch_size=1,
                device=torch.device("cpu"),
                data={"latent": torch.zeros((1, 2, 16)), "events": neg_ev},
                y={},
                meta={},
            ),
            rng=torch.Generator().manual_seed(0),
        )

    # M10: carrier_grid seq_len == 0 broadcasts phase0 (incl. singleton carrier dim) and amp consistently.
    cg = PhaseModulatorOp(mode="carrier_grid")
    e_re, _ = cg(
        carrier_freqs=torch.tensor([0.1, 0.2, 0.3]),
        phase0=torch.zeros((2, 3)),
        amp=torch.ones((3, 0)),
    )
    assert e_re.shape == (2, 0)
    e_sing_empty, _ = cg(
        carrier_freqs=torch.tensor([0.1, 0.2, 0.3]),
        phase0=torch.zeros((2, 1)),
        amp=torch.ones((2, 3, 0)),
    )
    e_sing_full, _ = cg(
        carrier_freqs=torch.tensor([0.1, 0.2, 0.3]),
        phase0=torch.zeros((2, 1)),
        amp=torch.ones((2, 3, 8)),
    )
    assert e_sing_empty.shape == (2, 0) and e_sing_full.shape == (2, 8)

    # Intervention metadata: full-window scale(0.0) clears event, occupied freq, and labels consistently.
    ofdm_node = RFModulationNode(
        seq_len=64,
        history_len=16,
        modulations=("ofdm",),
        burst_prob=0.0,
        emit_labels=True,
        node_name="RFModulationNode",
    )
    st_full_zero = ofdm_node(
        ProcessState(
            batch_size=2,
            device=torch.device("cpu"),
            data={},
            y={},
            meta={},
            interventions=(
                InterventionSpec(target_channel=0, mode="scale", value=0.0, t_start=0, node_name="RFModulationNode"),
            ),
        ),
        rng=torch.Generator().manual_seed(14),
    )
    assert not bool(st_full_zero.data["events"].mask.any().item())
    assert st_full_zero.meta["_rf_max_occupied_freq"] == 0.0
    assert bool((st_full_zero.y["rf_modulations"] == -1).all().item())
    assert not bool(st_full_zero.y["rf_emitter_mask"].any().item())
    assert bool((st_full_zero.y["rf_num_emitters"] == 0).all().item())

    # t_start=H zero: dropped by HistoryCropNode without multipath, kept with tail and conservative freq with multipath.
    st_h_zero = ofdm_node(
        ProcessState(
            batch_size=2,
            device=torch.device("cpu"),
            data={},
            y={},
            meta={},
            interventions=(
                InterventionSpec(target_channel=0, mode="zero", t_start=16, node_name="RFModulationNode"),
            ),
        ),
        rng=torch.Generator().manual_seed(14),
    )
    assert st_h_zero.meta["_rf_max_occupied_freq"] > 0.0
    cropped_no_mp = HistoryCropNode(history_len=16)(st_h_zero, rng=torch.Generator().manual_seed(15))
    assert not bool(cropped_no_mp.data["events"].mask.any().item())
    mp_pipe = SynthPipeline(
        process=ProcessGraph(
            name="mp_tail_h_zero",
            graph=[
                RFModulationNode(
                    seq_len=64,
                    history_len=16,
                    modulations=("ofdm",),
                    burst_prob=0.0,
                    carrier_freq_range=(0.2, 0.2),
                    node_name="RFModulationNode",
                ),
                RFMultipathNode(history_len=16, num_taps=4),
                HistoryCropNode(history_len=16),
            ],
            outputs={"latent", "channel_contract", "events"},
        ),
        views={"pb": ViewChain(DenseLatentView(), IQToPassbandView(carrier_freq=0.25, bandwidth=0.2))},
    )
    with pytest.raises(ValueError, match="anti-aliasing violation against upstream spectrum"):
        mp_pipe(
            batch_size=2,
            device=torch.device("cpu"),
            rng=torch.Generator().manual_seed(14),
            interventions=(
                InterventionSpec(target_channel=0, mode="zero", t_start=16, node_name="RFModulationNode"),
            ),
        )
    st_h_zero_mp = ofdm_node(
        ProcessState(
            batch_size=2,
            device=torch.device("cpu"),
            data={},
            y={},
            meta={},
            interventions=(
                InterventionSpec(target_channel=0, mode="zero", t_start=16, node_name="RFModulationNode"),
            ),
        ),
        rng=torch.Generator().manual_seed(14),
    )
    st_mp_raw = RFMultipathNode(history_len=16, num_taps=4)(st_h_zero_mp, rng=torch.Generator().manual_seed(16))
    cropped_mp = HistoryCropNode(history_len=16)(st_mp_raw, rng=torch.Generator().manual_seed(17))
    assert bool(cropped_mp.data["events"].mask.all().item())
    assert bool((cropped_mp.data["events"].params[:, 0, 1] > 0.0).all().item())
