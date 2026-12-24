"""Spatial and reverb Alchemist plugins (`ducked_stereo_delay`, `velvet_detune_stage`, `fdn_depth`)."""

from __future__ import annotations

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import (
    p_clamp,
    p_cond_ge,
    p_cond_lt,
    p_db_to_lin,
)
from dsp_graph.core.registry import register_plugin


@register_plugin(
    "ducked_stereo_delay",
    domain="spatial",
    summary="Band-limited stereo feedback delay with self/ext-SC dry-keyed ducker (pdc=0).",
)
def build_ducked_stereo_delay() -> DspGraph:
    """Band-limited stereo feedback delay + self/ext-SC dry-keyed ducker (`pdc=0`)."""
    g = GraphBuilder(
        "ducked_stereo_delay",
        desc="AlchemistGen Ducked Stereo Delay (BPF + Frac Stereo Delay + Dry-Keyed Ducker)",
        comments=("Band-limited stereo feedback delay with dry-keyed ducker (pdc=0).",),
        category="spatial",
        u_eps=0.001,
    )
    dl_ms = g.param("delay_l_ms", "Delay L (ms)", 20.0, 380.0, 120.0, step=0.5)
    dr_ms = g.param("delay_r_ms", "Delay R (ms)", 20.0, 380.0, 180.0, step=0.5)
    fb = g.param("feedback", "Feedback", 0.0, 0.45, 0.22, step=0.01)
    hpf_hz = g.param("hpf_hz", "Bandpass HPF (Hz)", 150.0, 800.0, 300.0, step=5.0)
    lpf_hz = g.param("lpf_hz", "Bandpass LPF (Hz)", 2000.0, 9000.0, 4800.0, step=50.0)
    duck_db = g.param("duck_depth_db", "Duck Depth (dB)", 0.0, 9.0, 4.5, step=0.1)
    duck_thr = g.param("duck_thresh_db", "Duck Thresh (dB)", -40.0, -6.0, -24.0, step=0.5)
    wet_pct = g.param("wet_mix_pct", "Wet Mix (%)", 0.0, 100.0, 0.0, step=0.5)
    out_mode = g.param(
        "out_mode",
        "Output Mode",
        0.0,
        2.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Insert (Self Key)", "Aux (Self Key)", "Aux (Ext SC 3/4)"),
    )
    wet_g = g.derive("wet_g", p_clamp(wet_pct * 0.01, 0.0, 1.0))
    dry_keep = g.derive("dry_keep", p_cond_lt(out_mode, 0.5, 1.0, 0.0))
    g.bypass_when("p_out_mode < 0.5", "d_wet_g < 0.00001")

    x = g.input()
    sc_ext = g.sidechain_input((2, 3), name="sc_in")
    bp = g.svf(g.svf(x, "hp2", hpf_hz, name="bp_hp"), "lp2", lpf_hz, name="bp_lp")
    dly = g.frac_delay(
        bp, dl_ms, delay_r_ms=dr_ms, fb=fb, max_samples=32768, interp="linear", name="sdly"
    )
    key = g.select(p_cond_ge(out_mode, 1.5, 1.0, 0.0), sc_ext, x, name="key_mux")
    env = g.env_follower(
        key,
        mode="power",
        hop=32,
        att_ms=5.0,
        rel_ms=120.0,
        link_expr=1.0,
        smooth_alpha=0.125,
        name="kdet",
    )
    g_duck = g.gain_curve(
        env,
        curve="soft_knee_comp",
        attrs={
            "thr_db": duck_thr,
            "slope": 0.75,
            "max_gr_db": duck_db,
            "knee_db": 4.0,
            "cap_mode": "tanh",
        },
        name="duck_gc",
    )
    ducked = g.mod_gain(dly, g_duck, name="duck_apply")
    return g.build(g.parallel_sum((x, ducked), (dry_keep, wet_g), name="mix"))


@register_plugin(
    "velvet_detune_stage",
    domain="spatial",
    summary="Phase-coherent 6-band LR4+AP2 M/S contour with Velvet/Niemitalo Quadrature and Dual-Grain Detune.",
)
def build_velvet_detune_stage() -> DspGraph:
    """Phase-coherent 6-band LR4+AP2 M/S contour + Velvet/Niemitalo Quadrature + Dual-Grain Detune."""
    b = GraphBuilder(
        "velvet_detune_stage",
        desc="Alchemist Phase-Coherent 6-Band M/S Contour + Velvet Quadrature & Dual-Grain Detune Stage",
        category="bus",
    )
    f1 = b.param("sub_xover_hz", "Sub Mono Crossover (Hz)", 80.0, 300.0, 150.0, step=5.0)
    sub_pct = b.param(
        "sub_mono_pct", "Sub Mono Lock (%)", 0.0, 100.0, 100.0, step=1.0, unit_scale=0.01
    )
    t1 = b.param("side_trim_150_400_db", "150-400Hz Side Trim (dB)", -12.0, 6.0, 0.0, step=0.1)
    t2 = b.param("side_trim_400_1k_db", "400Hz-1kHz Side Trim (dB)", -12.0, 6.0, 0.0, step=0.1)
    t3 = b.param("side_trim_1k_2k5_db", "1k-2.5kHz Side Trim (dB)", -12.0, 6.0, 0.0, step=0.1)
    t4 = b.param("side_trim_2k5_6k_db", "2.5k-6kHz Side Trim (dB)", -12.0, 6.0, 0.0, step=0.1)
    t5 = b.param("side_trim_hi_6k_db", ">6kHz Side Trim (dB)", -12.0, 6.0, 0.0, step=0.1)
    vel_pct = b.param(
        "width_pct", "Velvet Quadrature Width (%)", 0.0, 60.0, 0.0, step=0.5, unit_scale=0.01
    )
    mp_pct = b.param(
        "detune_mix_pct", "Dual-Grain Detune Mix (%)", 0.0, 50.0, 0.0, step=0.5, unit_scale=0.01
    )
    mp_cents = b.param("detune_cents", "Dual-Grain Detune (+-cents)", 2.0, 18.0, 8.5, step=0.5)
    nar_db = b.param("narrow_widen_db", "Narrow Auto-Widen 400-2.5k (dB)", 0.0, 6.0, 0.0, step=0.1)
    wet_pct = b.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 100.0, step=1.0, unit_scale=0.01)
    q_mode = b.param(
        "quad_mode",
        "Quad Mode",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Velvet+Quad", "Mono-Flat Pure Quad"),
    )

    wet = b.derive("wet", wet_pct * 0.01)
    dry = b.derive("dry", 1.0 - wet)
    g0 = b.derive("g0", dry + wet * (1.0 - sub_pct * 0.01))
    g1 = b.derive("g1", dry + wet * p_db_to_lin(t1))
    g2 = b.derive("g2", dry + wet * p_db_to_lin(t2))
    g3 = b.derive("g3", dry + wet * p_db_to_lin(t3))
    g4 = b.derive("g4", dry + wet * p_db_to_lin(t4))
    g5 = b.derive("g5", dry + wet * p_db_to_lin(t5))
    vg = b.derive("vel_g", (vel_pct * 0.01) * wet)
    mg = b.derive("mp_g", (mp_pct * 0.01) * wet)

    x = b.input("stereo")
    m_in, s_in = b.split_ch(b.to_ms(x))

    b0, b1, b2, b3, b4, b5 = b.lr4_split(s_in, (f1, 400.0, 1000.0, 2500.0, 6000.0), name="s_xo")
    em = b.env_follower(m_in, mode="power", hop=64, att_ms=180.0, rel_ms=180.0, init_val=1e-6)
    es = b.env_follower(s_in, mode="power", hop=64, att_ms=180.0, rel_ms=180.0, init_val=1e-6)
    nar_tgt = b.ratio_curve(em, es, curve="ms_db_ramp", attrs={"thr_db": -6.2, "span_db": 3.2})
    nar_sm = b.env_follower(
        nar_tgt, mode="passthrough", hop=64, att_ms=120.0, rel_ms=120.0, init_val=0.0
    )
    ng2 = b.gain_curve(nar_sm, curve="db_to_lin", attrs={"scale": nar_db})
    ng3 = b.gain_curve(nar_sm, curve="db_to_lin", attrs={"scale": nar_db * 0.65})
    b2_w = b.mod_gain(b2, ng2)
    b3_w = b.mod_gain(b3, ng3)
    s_out = b.parallel_sum((b0, b1, b2_w, b3_w, b4, b5), (g0, g1, g2, g3, g4, g5), name="s_sum")

    m_out = b.svf(m_in, "ap2", f1, impl="bq", name="m_ap1")
    for fk, nm in ((400.0, "m_ap2"), (1000.0, "m_ap3"), (2500.0, "m_ap4"), (6000.0, "m_ap5")):
        m_out = b.svf(m_out, "ap2", fk, impl="bq", name=nm)
    c_out = b.from_ms(b.merge_ch(m_out, s_out, channels="ms"))

    vq = b.quad_allpass(
        x, vg, pure_quad=q_mode, lo_hz=350.0, hi_hz=4800.0, hi_hz_pure=4500.0, name="vquad"
    )
    mp = b.dual_grain_detune(
        x,
        mg,
        mp_cents,
        lo_hz=380.0,
        hi_hz=4500.0,
        grain_ms=28.0,
        base_l_ms=11.0,
        base_r_ms=17.0,
        name="mpitch",
    )

    return b.build(b.parallel_sum((c_out, vq, mp), (1.0, 1.0, 1.0)))


@register_plugin(
    "fdn_depth",
    domain="spatial",
    summary="8-line Householder FDN stereo room/plate with band-limited LPF and 6-tap wooden ERs (pdc=0).",
)
def build_fdn_depth() -> DspGraph:
    """8-line Householder FDN stereo room/plate + band-limited HPF/LPF + 6-tap wooden ERs."""
    b = GraphBuilder(
        "fdn_depth",
        desc="Alchemist FDN Depth (8-Line Householder + Band-Limited LPF + 6-Tap Wooden ER Aux)",
        category="spatial",
        comments=("Generated 8-line Householder FDN via generalized HadamardFDN(n_lines=8).",),
    )
    pre_d = b.param("pre_delay_ms", "Pre-Delay (ms)", 0.0, 60.0, 18.0, step=0.1)
    decay = b.param("decay_s", "Decay RT60 (s)", 0.25, 3.0, 0.65, step=0.01)
    damp = b.param("hf_damp_hz", "HF Damp (Hz)", 1500.0, 12000.0, 5500.0, step=10.0)
    hp_hz = b.param("lf_hp_hz", "LF HPF (Hz)", 80.0, 600.0, 320.0, step=1.0)
    width = b.param("stereo_width", "Stereo Width", 0.0, 1.5, 1.0, step=0.01)
    wet_db = b.param("wet_db", "Wet Gain (dB)", -40.0, 0.0, 0.0, step=0.1)
    lpf_hz = b.param("fdn_lpf_hz", "Band-Limit LPF (Hz)", 3000.0, 20000.0, 20000.0, step=10.0)
    er_db = b.param("er_db", "ER Mix (dB)", -60.0, 0.0, -60.0, step=0.5, torch_init=-14.0)

    x = b.input("stereo")
    y = b.hadamard_fdn(
        x,
        room_gain=1.0,
        n_lines=8,
        rt60=decay,
        damp_hz=damp,
        hp_hz=hp_hz,
        width=width,
        pre_delay_ms=pre_d,
        wet_db=wet_db,
        fdn_lpf_hz=lpf_hz,
        er_db=er_db,
        name="fdn8",
    )
    return b.build(y)
