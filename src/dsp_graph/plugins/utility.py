"""Utility Alchemist plugins (`stem_trim_align`, `kick_bass_apf_pultec`)."""

from __future__ import annotations

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import (
    p_cond_ge,
    p_cond_gt,
    p_db_to_lin,
    p_select3,
)
from dsp_graph.core.registry import register_plugin


@register_plugin(
    "stem_trim_align",
    domain="utility",
    summary="L/R balance trim, causal fractional micro-delay, and polarity invert (pdc=0).",
)
def build_stem_trim_align() -> DspGraph:
    """L/R balance trim + causal fractional micro-delay + polarity invert (`pdc=0`)."""
    g = GraphBuilder(
        "stem_trim_align",
        desc="AlchemistGen Stem Trim & Align (L/R Balance + Causal Micro-Delay + Polarity)",
        comments=("L/R balance trim, causal fractional micro-delay, and polarity invert (pdc=0).",),
        category="utility",
        u_eps=0.0002,
    )
    bal_db = g.param("bal_db", "L/R Balance Trim (dB, + = Left louder)", -6.0, 6.0, 0.0, step=0.01)
    delay_ms = g.param("delay_ms", "Causal Micro-Delay (ms)", 0.0, 4.0, 0.0, step=0.005)
    polarity = g.param(
        "polarity",
        "Polarity",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Normal", "Invert"),
    )
    pol = g.derive("pol", p_cond_ge(polarity, 0.5, -1.0, 1.0))
    g_l = g.derive("g_l", pol * p_db_to_lin(0.5 * bal_db))
    g_r = g.derive("g_r", pol * p_db_to_lin(-0.5 * bal_db))
    g.bypass_when("abs(p_bal_db) < 0.0001", "p_delay_ms < 0.0001", "p_polarity < 0.5")

    x = g.input()
    yd = g.frac_delay(x, delay_ms, fb=0.0, max_samples=1024, interp="linear", name="dly")
    return g.build(g.gain(yd, g_l, gain_r=g_r, name="trim"))


@register_plugin(
    "kick_bass_apf_pultec",
    domain="utility",
    summary="Kick-Bass AP2 phase lock + passive-LC Pultec + Chebyshev missing-fundamental exciter.",
)
def build_kick_bass_apf_pultec() -> DspGraph:
    """Kick-Bass AP2 phase lock + passive-LC Pultec + Chebyshev missing-fundamental exciter."""
    b = GraphBuilder(
        "kick_bass_apf_pultec",
        desc="Alchemist Kick-Bass APF Phase Lock + Passive-LC Pultec Shelf-Notch + Missing-Fundamental Exciter",
        category="bus",
    )
    ap_fc = b.param("ap_fc", "Kick-Bass AP2 Freq (Hz)", 45.0, 260.0, 160.0, step=1.0)
    ap_q = b.param("ap_q", "AP2 Q", 0.50, 1.20, 0.95, step=0.05)
    ap_mode = b.param(
        "phase_lock_mode",
        "Phase Lock Mode",
        0.0,
        2.0,
        2.0,
        step=1.0,
        learnable=False,
        enum_labels=("Off", "AP2 (+1 Pol)", "AP2 (-1 Pol Invert)"),
    )
    pb_fc = b.param("pb_fc", "Pultec Boost Freq (Hz)", 50.0, 95.0, 68.0, step=1.0)
    pb_db = b.param("pb_db", "Pultec Boost (dB)", 0.0, 6.0, 3.0, step=0.1)
    pc_db = b.param("pc_db", "Pultec Anti-Mud Notch @ 2.35x (dB)", 0.0, 6.0, 2.2, step=0.1)
    mf_db = b.param("mf_db", "Missing-Fund Blend (dB)", -30.0, -4.0, -13.0, step=0.5)
    a2_w = b.param(
        "harm_2f_weight", "2nd/3rd Harmonic Balance (2f Weight)", 0.0, 1.0, 0.70, step=0.05
    )
    out_db = b.param("out_trim_db", "Output Trim (dB)", -6.0, 6.0, 0.0, step=0.1)
    wet_pct = b.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 100.0, step=1.0, unit_scale=0.01)

    ap_pol = b.derive("ap_pol", p_select3(ap_mode, 1.0, 1.0, -1.0))
    mf_g = b.derive("mf_gain", p_cond_gt(mf_db, -29.9, p_db_to_lin(mf_db), 0.0))
    out_g = b.derive("out_trim", p_db_to_lin(out_db))
    wet = b.derive("wet", wet_pct * 0.01)
    b.bypass_when("d_wet <= 0.00001")

    x = b.input("stereo")
    x_ap = b.gain(b.svf(x, "ap2", ap_fc, q=ap_q, impl="bq", name="ap2"), ap_pol)
    x1 = b.select(ap_mode, x_ap, x, name="ap_sel")
    x_pul = b.svf(
        b.svf(x1, "bell", pb_fc, q=0.72, gain_db=pb_db, name="pboost"),
        "bell",
        pb_fc * 2.35,
        q=0.85,
        gain_db=-pc_db,
        name="pcut",
    )

    m_pul, _ = b.split_ch(b.mono_mix(x_pul))
    b_sub = b.svf(
        b.svf(b.svf(m_pul, "hp2", 40.0, impl="bq"), "lp2", 95.0, impl="bq"),
        "lp2",
        95.0,
        impl="bq",
        name="b_sub",
    )
    sub_env = b.env_follower(
        b_sub, mode="power", hop=32, att_ms=8.0, rel_ms=60.0, init_val=1e-10, name="sub_env"
    )
    raw_h = b.waveshaper(b_sub, "cheb_23", env_sig=sub_env, attrs={"a2_w": a2_w}, name="cheb")
    h_dc = b.dc_block(raw_h, 20.0, name="mf_dc")
    h_bp = b.svf(
        b.svf(
            b.svf(b.svf(h_dc, "hp2", 110.0, impl="bq"), "hp2", 110.0, impl="bq"),
            "lp2",
            280.0,
            impl="bq",
        ),
        "lp2",
        280.0,
        impl="bq",
        name="mf_bp",
    )
    h_st = b.gain(b.merge_ch(h_bp, h_bp, channels="stereo"), mf_g, name="h_mf")

    wet_out = b.gain(b.parallel_sum((x_pul, h_st), (1.0, 1.0)), out_g)
    return b.build(b.wet_dry(x, wet_out, wet))
