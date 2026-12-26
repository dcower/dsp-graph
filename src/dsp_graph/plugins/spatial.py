"""Spatial, modulation, and reverb Alchemist plugins (`ducked_stereo_delay`, `stomp_delay`, `tape_echo`, `phaser_4stage`, `velvet_detune_stage`, `fdn_depth`)."""

from __future__ import annotations

import math

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import (
    p_clamp,
    p_cond_ge,
    p_cond_lt,
    p_db_to_lin,
    p_pow,
)
from dsp_graph.core.registry import register_plugin
from dsp_graph.plugins._analog_helpers import INV_SQRT2, add_mono_switch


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


@register_plugin(
    "stomp_delay",
    domain="spatial",
    summary="Analog-damped stereo feedback stomp delay with independent R spread and cross-feedback (pdc=0).",
)
def build_stomp_delay() -> DspGraph:
    """Analog-damped stereo feedback stomp delay (`pdc=0`).

    Features a parallel unity dry path, independent L/R delay times (`delay_r = delay_ms +
    spread_ms`), continuous-time bilinear loop HPF + RC high-shelf damper inside the feedback
    loop (also applied to the first echo), and optional stereo cross-feedback.
    """
    g = GraphBuilder(
        "stomp_delay",
        desc="AlchemistGen Stomp Delay (Analog-Damped Stereo Feedback Delay)",
        comments=(
            "Parallel dry + analog-damped stereo feedback delay (pdc=0).",
            "Continuous-time bilinear loop HPF + RC shelf damper in the feedback loop.",
        ),
        category="spatial",
        u_eps=0.001,
    )
    delay_ms = g.param("delay_ms", "Delay Time (ms)", 30.0, 1500.0, 500.0, step=0.5)
    spread_ms = g.param("spread_ms", "Right Spread (ms)", 0.0, 1000.0, 0.0, step=0.5)
    fb_pct = g.param("feedback_pct", "Feedback (%)", 0.0, 100.0, 25.0, step=0.5)
    wet_pct = g.param("wet_level_pct", "Effect Level (%)", 0.0, 100.0, 50.0, step=0.5)
    hpf_hz = g.param("loop_hpf_hz", "Loop HPF (Hz)", 20.0, 500.0, 90.0, step=1.0)
    lpf_hz = g.param("loop_lpf_hz", "Loop LPF (Hz)", 1000.0, 16000.0, 4850.0, step=1.0)
    xfb_pct = g.param("cross_fb_pct", "Cross-Feedback (%)", 0.0, 100.0, 0.0, step=1.0)
    mono_in = g.param(
        "mono_in",
        "Force Mono",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Stereo", "Mono"),
    )

    delay_r_ms = g.derive("delay_r_ms", delay_ms + spread_ms)
    fb = g.derive("fb", p_clamp(fb_pct * 0.01, 0.0, 1.0))
    wet_g = g.derive("wet_g", p_clamp(wet_pct * 0.01, 0.0, 1.0) * p_db_to_lin(3.0))
    xfb = g.derive("xfb", p_clamp(xfb_pct * 0.01, 0.0, 1.0))
    g.bypass_when("p_wet_level_pct < 0.001 && p_mono_in < 0.5")

    x = g.input("stereo")
    x_eff = add_mono_switch(g, x, mono_in, prefix="in")
    wet = g.feedback_delay(
        x_eff,
        delay_ms,
        delay_r_ms=delay_r_ms,
        fb=fb,
        cross_fb=xfb,
        loop_hpf_hz=hpf_hz,
        loop_lpf_hz=lpf_hz,
        loop_shelf_ratio=0.20,
        filter_first_tap=True,
        max_samples=131072,
        interp="linear",
        name="sdly",
    )
    return g.build(g.parallel_sum((x_eff, wet), (1.0, wet_g), name="mix"))


@register_plugin(
    "tape_echo",
    domain="spatial",
    summary=(
        "Analog tape echo with pre/de-emphasis record saturation, tape wow/flutter pitch "
        "modulation, stereo spread, and tape-head loop damping (pdc=0)."
    ),
)
def build_tape_echo() -> DspGraph:
    """Analog tape echo with NAB record saturation, wow/flutter, and stereo feedback delay (`pdc=0`)."""
    g = GraphBuilder(
        "tape_echo",
        desc="AlchemistGen Tape Echo (Pre-Emphasis Tape Sat + Wow/Flutter + Damped Stereo Delay)",
        comments=(
            "Parallel dry + NAB pre/de-emphasis tape saturation + modulated tape wow/flutter",
            "+ damped stereo feedback delay (pdc=0).",
        ),
        category="spatial",
        u_eps=0.001,
    )
    delay_ms = g.param("delay_ms", "Delay Time (ms)", 30.0, 1500.0, 500.0, step=0.5)
    spread_ms = g.param("spread_ms", "Right Spread (ms)", 0.0, 1000.0, 0.0, step=0.5)
    regen_pct = g.param("regen_pct", "Regen (%)", 0.0, 98.0, 25.0, step=0.5)
    dist_pct = g.param("tape_sat_pct", "Tape Saturation (%)", 0.0, 100.0, 35.0, step=0.5)
    tone_hz = g.param("head_lpf_hz", "Head LPF (Hz)", 1000.0, 10000.0, 2900.0, step=10.0)
    mix_pct = g.param("mix_pct", "Wet Mix (%)", 0.0, 100.0, 30.0, step=0.5)
    out_db = g.param("output_db", "Output Level (dB)", -18.0, 12.0, 0.0, step=0.1)
    xfb_pct = g.param("cross_fb_pct", "Cross-Feedback (%)", 0.0, 100.0, 0.0, step=1.0)
    wf_pct = g.param("wow_flutter_pct", "Wow & Flutter (%)", 0.0, 100.0, 0.0, step=0.5)
    mod_amt = g.param("mod_amount_pct", "Tape Modulation (%)", 0.0, 100.0, 0.0, step=0.5)
    mono_in = g.param(
        "mono_in",
        "Force Mono",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Stereo", "Mono"),
    )

    wf_clamped = g.derive("wf_clamped", p_clamp(wf_pct + 0.35 * mod_amt, 0.0, 100.0))
    wf_span_ms = g.derive("wf_span_ms", 0.015 * wf_clamped)
    wf_max_ms = g.derive("wf_max_ms", 0.25 + wf_span_ms)
    wf_mean_ms = g.derive("wf_mean_ms", 0.25 + 0.5 * wf_span_ms)
    delay_l_eff = g.derive("delay_l_eff", delay_ms - wf_mean_ms)
    delay_r_eff = g.derive("delay_r_eff", delay_ms + spread_ms - wf_mean_ms)
    fb = g.derive("fb", p_clamp(regen_pct * 0.01, 0.0, 0.98))
    wet_g = g.derive("wet_g", p_clamp(mix_pct * 0.01, 0.0, 1.0) * p_db_to_lin(3.0))
    out_g = g.derive("out_g", p_db_to_lin(out_db))
    xfb = g.derive("xfb", p_clamp(xfb_pct * 0.01, 0.0, 1.0))
    k_sat = g.derive("k_sat", 0.75 + 3.8 * p_pow(p_clamp(dist_pct * 0.01, 0.0, 1.0), 2.5))
    inv_k = g.derive("inv_k", 1.0 / k_sat)
    shelf_r = g.derive("shelf_r", p_clamp(0.125 * (tone_hz / 2900.0), 0.02, 0.45))

    x = g.input("stereo")
    x_eff = add_mono_switch(g, x, mono_in, prefix="in")
    pre = g.svf(x_eff, "hs", 2500.0, q=INV_SQRT2, gain_db=4.5, impl="bq", name="pre_em")
    sat = g.gain(
        g.waveshaper(g.gain(pre, k_sat, name="tdrv"), "fast_tanh", name="tsat"),
        inv_k,
        name="tnorm",
    )
    de = g.svf(sat, "hs", 2500.0, q=INV_SQRT2, gain_db=-4.5, impl="bq", name="de_em")
    dly = g.feedback_delay(
        de,
        delay_l_eff,
        delay_r_ms=delay_r_eff,
        fb=fb,
        cross_fb=xfb,
        loop_hpf_hz=60.0,
        loop_lpf_hz=tone_hz,
        loop_shelf_ratio=shelf_r,
        filter_first_tap=True,
        max_samples=131072,
        interp="linear",
        name="tdly",
    )
    wet = g.mod_delay(
        dly,
        3.2,
        delay_min_ms=0.25,
        delay_max_ms=wf_max_ms,
        feedback=0.0,
        tone_hz=18000.0,
        stereo_phase_deg=30.0,
        lfo_shape="sin",
        sweep="lin",
        max_samples=512,
        name="twf",
    )
    return g.build(
        g.gain(g.parallel_sum((x_eff, wet), (1.0, wet_g), name="mix"), out_g, name="out")
    )


_PHASER_WET_HP_HZ = 20.0
_PHASER_WET_LP_HZ = 7000.0


@register_plugin(
    "phaser_4stage",
    domain="spatial",
    summary="4-stage resonant-biquad + dual all-pass phaser with optical sweep and stereo LFO offset (pdc=0).",
)
def build_phaser_4stage() -> DspGraph:
    """4-stage analog resonant-biquad + dual-AP1 LFO phaser (`pdc=0`)."""
    g = GraphBuilder(
        "phaser_4stage",
        desc="AlchemistGen 4-Stage Analog Phaser (Resonant Biquad + 2x AP1 + Stereo LFO)",
        comments=(
            "Parallel dry + band-limited 4-stage optical phaser with resonant stages 1-2",
            "and 2x bilinear all-pass stages 3-4 (pdc=0).",
        ),
        category="spatial",
        u_eps=0.001,
    )
    rate_hz = g.param("rate_hz", "LFO Rate (Hz)", 0.05, 10.0, 0.5, step=0.01)
    res_pct = g.param("resonance_pct", "Resonance (%)", 0.0, 95.0, 50.0, step=0.5)
    wet_pct = g.param("wet_level_pct", "Wet Level (%)", 0.0, 100.0, 50.0, step=0.5)
    f_min = g.param("f_min_hz", "Sweep Min (Hz)", 60.0, 1000.0, 230.0, step=5.0)
    f_max = g.param("f_max_hz", "Sweep Max (Hz)", 500.0, 8000.0, 2250.0, step=10.0)
    st_deg = g.param("stereo_phase_deg", "Stereo Phase (deg)", 0.0, 180.0, 120.0, step=1.0)
    mono_lfo = g.param(
        "mono_lfo",
        "LFO Mode",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Stereo", "Mono"),
    )

    # Optical phaser LFO hardware floor keeps sweeps continuous above 0.15 Hz.
    rate_eff = g.derive("rate_eff", p_clamp(rate_hz, 0.15, 10.0))
    res_k = g.derive("res_k", 0.20 + 0.70 * p_clamp(res_pct * 0.01, 0.0, 1.0))
    wet_level = g.derive("wet_level", p_clamp(wet_pct * 0.01, 0.0, 1.0))
    dry_gain = g.derive("dry_gain", 1.0 - 0.15 * wet_level)
    stereo_offset_deg = g.derive("stereo_offset_deg", p_cond_lt(mono_lfo, 0.5, st_deg, 0.0))
    g.bypass_when("p_wet_level_pct < 0.001")

    x = g.input("stereo")
    lfo = g.lfo(
        rate_eff,
        shape="tri",
        stereo_phase_deg=stereo_offset_deg,
        init_phase_deg=90.0,
        name="ph_lfo",
    )
    wet = g.allpass_phaser(
        x,
        rate_eff,
        f_min_hz=f_min,
        f_max_hz=f_max,
        feedback=res_k,
        stereo_phase_deg=stereo_offset_deg,
        lfo_phase_deg=90.0,
        n_stages=4,
        sweep="log",
        sweep_exp=1.6,
        lfo_shape="tri",
        topology="resonant_biquad",
        lfo=lfo,
        name="ap4",
    )
    # Mild optical-stage 2nd-harmonic asymmetry with inverting wet buffer polarity.
    wet_sq = g.mod_gain(wet, wet, name="wet_sq")
    wet = g.parallel_sum((wet, wet_sq), (-1.0, -0.02), name="wet_h2")
    wet_hp_rad = 2.0 * math.pi * _PHASER_WET_HP_HZ
    wet_lp_rad = 2.0 * math.pi * _PHASER_WET_LP_HZ
    wet = g.analog_biquad(
        wet, bs2=0.0, bs1=1.0, bs0=0.0, as2=0.0, as1=1.0, as0=wet_hp_rad, name="wet_hp"
    )
    wet = g.analog_biquad(
        wet, bs2=0.0, bs1=0.0, bs0=wet_lp_rad, as2=0.0, as1=1.0, as0=wet_lp_rad, name="wet_lp"
    )
    return g.build(g.parallel_sum((x, wet), (dry_gain, wet_level), name="mix"))
