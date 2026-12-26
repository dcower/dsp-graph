"""Surgical dynamics Alchemist plugins."""

from __future__ import annotations

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import (
    p_cond_ge,
    p_cond_lt,
    p_db_to_lin,
    p_max,
    p_min,
    p_one_minus_inv,
)
from dsp_graph.core.registry import register_plugin
from dsp_graph.plugins._analog_helpers import butterworth_q


@register_plugin(
    "drum_bleed_expander",
    domain="dynamics",
    summary="Band-limited sidechain blk16 AR soft-knee downward bleed expander (pdc=0).",
)
def build_drum_bleed_expander() -> DspGraph:
    """Band-limited sidechain `blk16` AR soft-knee downward bleed expander (`pdc=0`)."""
    g = GraphBuilder(
        "drum_bleed_expander",
        desc="AlchemistGen Live-Drum Soft-Knee Downward Bleed Expander (blk16 AR, Zero-Latency)",
        comments=("Band-limited sidechain blk16 AR soft-knee downward bleed expander (pdc=0).",),
        category="leaf",
        u_eps=0.0002,
    )
    thr_db = g.param("thresh_db", "Threshold (dBFS)", -42.0, -14.0, -32.0, step=0.5)
    ratio = g.param("ratio", "Expansion Ratio (:1)", 1.00, 4.00, 1.00, step=0.05)
    max_att = g.param("max_atten_db", "Max Bleed Attenuation (dB)", 0.0, 14.0, 0.0, step=0.2)
    att_ms = g.param("att_ms", "Attack (ms)", 0.5, 8.0, 1.5, step=0.1)
    rel_ms = g.param("rel_ms", "Release (ms)", 40.0, 240.0, 110.0, step=2.0)
    sc_hp_hz = g.param("sc_hp_hz", "Sidechain HPF (Hz)", 40.0, 250.0, 80.0, step=5.0)
    sc_lp_hz = g.param("sc_lp_hz", "Sidechain LPF (Hz)", 1500.0, 8000.0, 3500.0, step=50.0)
    slope = g.derive("slope", ratio - 1.0)
    g.bypass_when("d_slope <= 0.001 || p_max_atten_db <= 0.01")

    x = g.input()
    sc = g.svf(
        g.svf(x, "hp2", sc_hp_hz, impl="bq", name="sc_hp"), "lp2", sc_lp_hz, impl="bq", name="sc_lp"
    )
    env = g.env_follower(
        sc, mode="power", hop=16, att_ms=att_ms, rel_ms=rel_ms, link_expr=1.0, name="det"
    )
    gain = g.gain_curve(
        env,
        curve="soft_knee_expand",
        attrs={"thr_db": thr_db, "slope": slope, "max_atten_db": max_att, "knee_db": 6.0},
        name="exp_gc",
    )
    return g.build(g.mod_gain(x, gain, name="apply"))


@register_plugin(
    "vocal_serial_deess",
    domain="dynamics",
    summary="Serial 1176 FET -> LA-2A dual-release Opto -> split-band de-esser (pdc=0).",
)
def build_vocal_serial_deess() -> DspGraph:
    """Serial 1176 FET -> LA-2A dual-release Opto -> split-band de-esser (`pdc=0`)."""
    g = GraphBuilder(
        "vocal_serial_deess",
        desc="AlchemistGen Serial 1176 FET -> LA-2A Opto -> Split-Band De-Esser",
        comments=("Serial 1176 FET, dual-release LA-2A Opto, and split-band de-esser (pdc=0).",),
        category="bus",
        u_eps=0.001,
    )
    fet_thr = g.param(
        "fet_thr_db", "1176 FET Threshold (dB)", -30.0, -8.0, -8.0, step=0.1, torch_init=-20.0
    )
    fet_rat = g.param("fet_ratio", "1176 FET Ratio (:1)", 1.0, 8.0, 2.0, step=0.1, torch_init=1.0)
    fet_rel = g.param("fet_rel_ms", "1176 FET Release (ms)", 25.0, 120.0, 60.0, step=1.0)
    opto_thr = g.param(
        "opto_thr_db", "LA-2A Opto Threshold (dB)", -28.0, -10.0, -10.0, step=0.1, torch_init=-20.0
    )
    opto_cap = g.param("opto_cap_db", "LA-2A Opto GR Cap (dB)", 0.0, 6.0, 0.0, step=0.1)
    makeup = g.param("makeup_db", "Channel Makeup (dB)", -3.0, 6.0, 0.0, step=0.1)
    deess_fc = g.param(
        "deess_fc_hz", "De-Esser Center Freq (Hz)", 4800.0, 9200.0, 6800.0, step=50.0
    )
    deess_thr = g.param(
        "deess_thr_db", "De-Esser Threshold (dB)", -30.0, -10.0, -10.0, step=0.1, torch_init=-24.0
    )
    deess_cut = g.param("deess_max_cut_db", "De-Esser Max Cut (dB)", 0.0, 7.5, 0.0, step=0.1)

    fet_slope = g.derive("fet_slope", p_one_minus_inv(fet_rat))
    makeup_g = g.derive("makeup_g", p_db_to_lin(makeup))
    g.bypass_when(
        "d_fet_slope < 0.0001",
        "p_opto_cap_db < 0.0001",
        "abs(p_makeup_db) < 0.0001",
        "p_deess_max_cut_db < 0.0001",
    )

    x = g.input()
    env_fet = g.env_follower(
        x,
        mode="max_abs",
        hop=16,
        att_ms=1.0,
        rel_ms=fet_rel,
        link_expr=1.0,
        pool="max",
        smooth_alpha=0.25,
        name="fet_det",
    )
    g_fet = g.gain_curve(
        env_fet,
        curve="soft_knee_comp",
        attrs={
            "thr_db": fet_thr,
            "slope": fet_slope,
            "max_gr_db": 12.0,
            "knee_db": 4.0,
            "input_domain": "amp",
        },
        name="fet_gc",
    )
    gr_fet_db = g.gain_curve(
        env_fet,
        curve="soft_knee_comp",
        attrs={
            "thr_db": fet_thr,
            "slope": fet_slope,
            "max_gr_db": 12.0,
            "knee_db": 4.0,
            "input_domain": "amp",
            "output_mode": "gr_db",
        },
        name="fet_gr",
    )
    sheen_k = g.gain_curve(
        gr_fet_db,
        curve="linear_ramp",
        attrs={"offset": 0.0, "scale": 0.04 / 6.0, "lo": 0.0, "hi": 0.04},
        name="sh_k",
    )
    y1_c = g.mod_gain(x, g_fet, name="fet_app")
    sh = g.anti_alias(y1_c, policy="adaa1", shaper="even_quad", attrs={"drive": 1.0}, name="fet_sh")
    y1 = g.parallel_sum((y1_c, g.mod_gain(sh, sheen_k, name="sh_app")), (1.0, 1.0), name="y1")

    opto_rms = g.env_follower(
        y1, mode="power", hop=64, att_ms=30.0, rel_ms=30.0, link_expr=1.0, name="op_rms"
    )
    tgt_op = g.gain_curve(
        opto_rms,
        curve="soft_knee_comp",
        attrs={
            "thr_db": opto_thr,
            "slope": 0.5,
            "max_gr_db": opto_cap,
            "knee_db": 0.0,
            "cap_mode": "tanh",
            "input_domain": "power",
        },
        name="op_gc",
    )
    op_f = g.env_follower(
        tgt_op,
        mode="passthrough",
        hop=64,
        att_ms=10.0,
        rel_ms=60.0,
        pool="min",
        direction=-1,
        init_val=1.0,
        name="op_f",
    )
    op_s = g.env_follower(
        tgt_op,
        mode="passthrough",
        hop=64,
        att_ms=10.0,
        rel_ms=500.0,
        pool="min",
        direction=-1,
        init_val=1.0,
        name="op_s",
    )
    g_op = g.gain(g.parallel_sum((op_f, op_s), (0.65, 0.35), name="op_mix"), makeup_g, name="op_mk")
    y2 = g.mod_gain(y1, g_op, name="y2")

    s_sib = g.svf(y2, "bp", deess_fc, q=1.4, impl="bq", name="sib_bp")
    env_sib = g.env_follower(
        s_sib,
        mode="max_abs",
        hop=16,
        att_ms=0.5,
        rel_ms=28.0,
        link_expr=1.0,
        pool="max",
        smooth_alpha=0.25,
        name="sib_det",
    )
    atten = g.gain_curve(
        env_sib,
        curve="deess_ratio",
        attrs={"thr_db": deess_thr, "max_cut_db": deess_cut, "ratio_k": 0.85},
        name="sib_gc",
    )
    return g.build(
        g.parallel_sum((y2, g.mod_gain(s_sib, atten, name="sib_app")), (1.0, -1.0), name="out")
    )


@register_plugin(
    "dyn_punch_deharsh",
    domain="dynamics",
    summary="Zero-phase-smear dynamic punch expander and 2.4-6kHz sustain de-harsher (pdc=24).",
)
def build_dyn_punch_deharsh() -> DspGraph:
    """Zero-phase-smear dynamic punch expander & 2.4-6kHz sustain de-harsher (pdc=24)."""
    b = GraphBuilder(
        "dyn_punch_deharsh",
        desc="Alchemist Sustain-Gated Zero-Phase-Smear Dynamic Punch Expander & 2.4-6kHz Sustain De-Harsher",
        category="bus",
    )
    lo_exp = b.param("low_punch_db", "Low Punch Expand 65-260Hz (dB)", 0.0, 2.5, 1.0, step=0.05)
    sn_exp = b.param("snap_db", "Snap Expand 1-6kHz (dB)", 0.0, 2.5, 1.2, step=0.05)
    exp_thr = b.param("onset_thresh_db", "Expand Onset Thresh (dB)", 1.5, 6.0, 3.2, step=0.1)
    dh_thr = b.param("deharsh_thresh_db", "De-Harsh Thresh (dB)", -28.0, -8.0, -18.0, step=0.5)
    dh_max = b.param("deharsh_max_cut_db", "De-Harsh Max Cut (dB)", 0.0, 4.5, 2.2, step=0.1)
    dh_sb = b.param(
        "deharsh_side_bias_db", "De-Harsh Side Bias (dB)", 0.0, 5.0, 3.0, step=0.1, learnable=False
    )
    q_byp = b.param(
        "quiet_bypass_db", "Quiet Bypass (dBFS)", -40.0, -12.0, -20.0, step=1.0, learnable=False
    )
    wet_pct = b.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 100.0, step=1.0, unit_scale=0.01)
    sust_db = b.param("sustain_db", "Sustain Tail Shape (dB)", -6.0, 4.0, 0.0, step=0.1)

    dh_sk = b.derive("dh_side_k", p_db_to_lin(dh_sb))
    wet = b.derive("wet", wet_pct * 0.01)
    b.bypass_when("d_wet <= 0.0001")

    x = b.input("stereo")
    dry_la = b.delay_samples(x, 24, name="la_dry")

    q_rms = b.env_follower(
        x, mode="power", hop=32, att_ms=120.0, rel_ms=320.0, init_val=1e-10, name="q_rms"
    )
    q_tgt = b.gain_curve(
        q_rms, curve="smoothstep_db", attrs={"lo_db": q_byp, "hi_db": q_byp + 6.0}, name="q_tgt"
    )
    q_bl = b.env_follower(
        q_tgt, mode="passthrough", hop=32, att_ms=60.0, rel_ms=60.0, init_val=0.0, name="q_bl"
    )

    y = dry_la
    for tag, f_lo, f_hi, f_bell, q_bell, max_p in (
        ("lo", 65.0, 260.0, 135.0, 0.72, lo_exp),
        ("sn", 1000.0, 6000.0, 2500.0, 0.65, sn_exp),
    ):
        sc = b.svf(b.svf(x, "hp2", f_lo, impl="bq"), "lp2", f_hi, impl="bq", name=f"sc_{tag}")
        ef = b.env_follower(
            sc,
            mode="max_abs",
            hop=16,
            att_ms=2.0,
            rel_ms=24.0,
            pool="max",
            init_val=1e-6,
            name=f"ef_{tag}",
        )
        es = b.env_follower(
            sc,
            mode="max_abs",
            hop=16,
            att_ms=40.0,
            rel_ms=160.0,
            pool="max",
            init_val=1e-6,
            name=f"es_{tag}",
        )
        on_db = b.ratio_curve(
            ef,
            es,
            curve="onset_db",
            attrs={"thr_db": exp_thr, "slope": 0.48, "max_db": max_p, "input_domain": "amp"},
        )
        tgt = b.ratio_curve(on_db, q_bl, curve="mul")
        g_db = b.env_follower(
            tgt, mode="passthrough", hop=16, att_ms=0.8, rel_ms=44.0, init_val=0.0, name=f"g_{tag}"
        )
        y = b.dyn_bell(y, g_db, fc_hz=f_bell, q=q_bell, impl="zdf", name=f"bell_{tag}")

    sc_dh = b.svf(b.svf(x, "hp2", 2400.0, impl="bq"), "lp2", 6000.0, impl="bq", name="sc_dh")
    m_dh, s_dh = b.split_ch(b.to_ms(sc_dh))
    d_amp = b.ratio_curve(m_dh, s_dh, curve="ms_weighted_amp", attrs={"side_k": dh_sk})
    d_pk = b.env_follower(
        d_amp, mode="passthrough", hop=16, att_ms=1.0, rel_ms=18.0, pool="max", init_val=1e-6
    )
    d_su = b.env_follower(
        d_amp, mode="passthrough", hop=16, att_ms=22.0, rel_ms=55.0, pool="avg", init_val=1e-6
    )
    sg = b.ratio_curve(d_su, d_pk, curve="sust_gate", name="sust_gate")
    dh_ov = b.gain_curve(
        d_su,
        curve="soft_knee_comp",
        attrs={
            "input_domain": "amp",
            "thr_db": dh_thr,
            "slope": 0.55,
            "max_gr_db": dh_max,
            "knee_db": 0.0,
            "output_mode": "gr_db",
        },
    )
    dh_t1 = b.ratio_curve(dh_ov, sg, curve="mul")
    dh_t2 = b.ratio_curve(dh_t1, q_bl, curve="mul")
    dh_cut = b.env_follower(
        dh_t2,
        mode="passthrough",
        hop=16,
        att_ms=6.0,
        rel_ms=62.0,
        rel_fast_ms=38.0,
        rel_mod_sig=sg,
        init_val=0.0,
        name="dh_cut",
    )

    ym, ys = b.split_ch(b.to_ms(y))
    ym = b.dyn_bell(ym, dh_cut, fc_hz=3850.0, q=1.05, impl="zdf", scale=-0.50, name="dh_m")
    ys = b.dyn_bell(ys, dh_cut, fc_hz=3850.0, q=1.05, impl="zdf", scale=-1.0, name="dh_s")
    y_dh = b.from_ms(b.merge_ch(ym, ys, channels="ms"))

    st_f = b.env_follower(x, mode="power", hop=32, att_ms=2.0, rel_ms=25.0, init_val=1e-10)
    st_t = b.env_follower(x, mode="power", hop=32, att_ms=45.0, rel_ms=220.0, init_val=1e-10)
    st_raw = b.ratio_curve(st_t, st_f, curve="sust_tail_db", attrs={"sust_db": sust_db})
    st_act = b.ratio_curve(st_raw, q_bl, curve="mul")
    st_sm = b.env_follower(
        st_act, mode="passthrough", hop=32, att_ms=12.0, rel_ms=12.0, init_val=0.0
    )
    st_lin = b.gain_curve(st_sm, curve="db_to_lin", name="st_lin")
    y_out = b.mod_gain(y_dh, st_lin)
    return b.build(b.wet_dry(dry_la, y_out, wet))


@register_plugin(
    "sub_lfo_stabilizer",
    domain="dynamics",
    summary="Sub-band LFO stabilizer and phase-coherent elliptical sub-mono processor.",
)
def build_sub_lfo_stabilizer() -> DspGraph:
    """Sub-band LFO stabilizer + phase-coherent elliptical sub-mono processor."""
    b = GraphBuilder(
        "sub_lfo_stabilizer",
        desc="Alchemist Sub-Band LFO Stabilizer & Phase-Coherent Sub Mono",
        category="leaf",
    )
    hpf_hz = b.param("hpf_hz", "Sub HPF 24dB/oct (Hz, 0=Off)", 0.0, 140.0, 0.0, step=1.0)
    lpf_hz = b.param("lpf_hz", "LPF 12dB/oct (Hz, 22000=Off)", 4000.0, 22000.0, 22000.0, step=50.0)
    out_db = b.param("out_gain_db", "Output Gain (dB)", -12.0, 12.0, 0.0, step=0.1)
    xo_fc = b.param("xo_fc_hz", "LR4 Crossover fc (Hz)", 140.0, 260.0, 175.0, step=5.0)
    mono_pct = b.param(
        "sub_mono_pct", "Sub (<fc) Elliptical Mono (%)", 0.0, 100.0, 95.0, step=1.0, unit_scale=0.01
    )
    stab_pct = b.param(
        "stab_amt_pct", "Sub (<fc) LFO Stabilizer (%)", 0.0, 100.0, 92.0, step=1.0, unit_scale=0.01
    )
    max_up = b.param("max_up_db", "Sub Stabilizer Max Up (dB)", 0.0, 12.0, 9.5, step=0.25)
    max_dn = b.param("max_dn_db", "Sub Stabilizer Max Down (dB)", 0.0, 12.0, 9.5, step=0.25)
    dband = b.param("deadband_db", "Sub Stabilizer Deadband (dB)", 0.0, 3.0, 0.2, step=0.1)
    sub_trim_db = b.param("sub_trim_db", "Sub (<fc) Level Trim (dB)", -9.0, 9.0, 0.0, step=0.1)
    hi_byp = b.param(
        "hi_byp_db", "High-RMS Stabilizer Bypass (dBFS, 0=Always)", -30.0, 0.0, -19.0, step=0.5
    )
    dom_thr = b.param(
        "sub_dom_gate_db",
        "Sub-Dominance Gate (lo-hi dB, -20=Always)",
        -20.0,
        12.0,
        1.0,
        step=0.5,
        learnable=False,
    )
    loud_db = b.param("loud_boost_db", "Loud-Pass Output Boost (dB)", -6.0, 6.0, 0.0, step=0.1)

    mono_amt = b.derive("mono_amt", mono_pct * 0.01)
    stab_amt = b.derive("stab_amt", stab_pct * 0.01)
    sub_trim_g = b.derive("sub_trim_g", p_db_to_lin(sub_trim_db))
    out_g = b.derive("out_gain", p_db_to_lin(out_db))
    loud_g = b.derive("loud_boost_g", p_db_to_lin(loud_db))

    x = b.input("stereo")
    q_bw4_a, q_bw4_b = butterworth_q(4)
    hp_byp = p_cond_lt(hpf_hz, 1.0001, 1.0, 0.0)
    x1 = b.svf(x, "hp2", p_max(10.0, hpf_hz), q=q_bw4_a, impl="bq", bypass_when=hp_byp, name="hpA")
    x1 = b.svf(x1, "hp2", p_max(10.0, hpf_hz), q=q_bw4_b, impl="bq", bypass_when=hp_byp, name="hpB")
    x1 = b.svf(
        x1,
        "lp2",
        p_min(19800.0, lpf_hz),
        impl="bq",
        bypass_when=p_cond_ge(lpf_hz, 21950.0, 1.0, 0.0),
        name="lpTop",
    )

    bb_rms = b.env_follower(
        x1, mode="power", hop=64, att_ms=80.0, rel_ms=450.0, init_val=1e-10, name="bb_rms"
    )
    sub, hi = b.lr4_split(x1, (xo_fc,), name="xo")

    p_slow = b.env_follower(
        sub, mode="power", hop=64, att_ms=450.0, rel_ms=800.0, init_val=1e-10, name="p_slow"
    )
    hi_slow = b.env_follower(
        hi, mode="power", hop=64, att_ms=450.0, rel_ms=800.0, init_val=1e-10, name="hi_slow"
    )
    dom_tgt = b.ratio_curve(
        p_slow,
        hi_slow,
        curve="db_diff_smoothstep",
        attrs={"offset_db": dom_thr - 1.5, "width_db": 3.0, "bypass_lt": -19.5},
        name="dom_tgt",
    )
    dom_sm = b.env_follower(
        dom_tgt, mode="passthrough", hop=64, att_ms=350.0, rel_ms=350.0, init_val=0.0, name="dom_sm"
    )

    eff_mono = b.gain(dom_sm, mono_amt, name="eff_mono")
    sub_m = b.mono_blend(sub, eff_mono, name="sub_m")

    p_fast = b.env_follower(
        sub_m, mode="power", hop=32, att_ms=8.0, rel_ms=14.0, init_val=1e-10, name="p_fast"
    )
    p_slow_m = b.env_follower(
        sub_m, mode="power", hop=64, att_ms=450.0, rel_ms=800.0, init_val=1e-10, name="p_slow_m"
    )
    fl_gate = b.gain_curve(
        p_slow, curve="smoothstep_db", attrs={"lo_db": -68.0, "hi_db": -62.0}, name="fl_gate"
    )
    hi_gate = b.gain_curve(
        bb_rms,
        curve="inv_smoothstep_db",
        attrs={"hi_db": hi_byp, "width_db": 3.0, "bypass_ge": -0.5},
        name="hi_gate",
    )

    eg1 = b.ratio_curve(fl_gate, hi_gate, curve="mul")
    eff_gate = b.ratio_curve(eg1, dom_sm, curve="mul", name="eff_gate")
    g_tgt = b.ratio_curve(
        p_slow_m,
        p_fast,
        curve="lfo_stab_gain",
        attrs={"deadband_db": dband, "max_up_db": max_up, "max_dn_db": max_dn},
        name="g_tgt",
    )
    g_raw = b.ratio_curve(eff_gate, g_tgt, curve="lerp_gain", attrs={"amt": stab_amt}, name="g_raw")
    g_stab = b.env_follower(
        g_raw, mode="passthrough", hop=32, att_ms=12.0, rel_ms=12.0, init_val=1.0, name="g_stab"
    )

    sub_tr = b.gain_curve(
        dom_sm, curve="one_plus_scaled", attrs={"scale": sub_trim_g - 1.0}, name="sub_trim"
    )
    sub_out = b.mod_gain(b.mod_gain(sub_m, g_stab), sub_tr)

    loud_tgt = b.ratio_curve(hi_gate, dom_sm, curve="one_minus_mul")
    loud_sm = b.env_follower(
        loud_tgt,
        mode="passthrough",
        hop=64,
        att_ms=1200.0,
        rel_ms=1200.0,
        init_val=0.0,
        name="loud_sm",
    )
    g_out = b.gain(
        b.gain_curve(loud_sm, curve="one_plus_scaled", attrs={"scale": loud_g - 1.0}),
        out_g,
        name="g_out",
    )

    return b.build(b.mod_gain(b.parallel_sum((sub_out, hi), (1.0, 1.0)), g_out))
