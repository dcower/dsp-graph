"""Low-end dynamics Alchemist plugins (`split_band_bass`, `sub_pocket_sc`, `djent_lowend_lock`)."""

from __future__ import annotations

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import (
    p_clamp,
    p_cond_ge,
    p_const,
    p_db_to_lin,
    p_max,
    p_one_minus_inv,
)
from dsp_graph.core.registry import register_plugin


@register_plugin(
    "split_band_bass",
    domain="dynamics",
    summary="LR4 split-band bass processor with mono sub comp, ADAA1 grit, and 165 Hz clamp (pdc=0).",
)
def build_split_band_bass() -> DspGraph:
    """LR4 split-band bass processor + mono sub comp + ADAA1 grit + 165 Hz clamp (`pdc=0`)."""
    g = GraphBuilder(
        "split_band_bass",
        desc="AlchemistGen Split-Band Bass Processor + 165Hz Palm-Mute Dynamic Clamp",
        comments=(
            "LR4 split-band bass processor with blk32 AR mono sub comp and ADAA1 grit (pdc=0).",
        ),
        category="bus",
        u_eps=0.0005,
    )
    fc_hz = g.param("fc_hz", "Split Crossover (Hz)", 120.0, 350.0, 200.0, step=5.0)
    sub_thr = g.param("sub_thr_db", "Sub Comp Thresh (dB)", -36.0, -4.0, -16.0, step=0.5)
    sub_rat = g.param("sub_ratio", "Sub Comp Ratio (:1)", 1.0, 12.0, 6.0, step=0.5)
    grit_pct = g.param("grit_pct", "Grit Drive (%)", 0.0, 100.0, 30.0, step=1.0)
    clank_db = g.param("clank_db", "1.1kHz Clank Boost (dB)", -4.0, 6.0, 2.0, step=0.1)
    mud_max = g.param("mud_max_db", "165Hz Palm-Mute Clamp (dB)", 0.0, 8.0, 3.0, step=0.2)
    mud_thr = g.param("mud_thr_db", "Palm-Mute Thresh (dB)", -36.0, -4.0, -18.0, step=0.5)
    bal_db = g.param("balance_db", "Sub vs Grit Balance (dB)", -6.0, 6.0, 0.0, step=0.1)

    sub_slope = g.derive("sub_slope", p_one_minus_inv(sub_rat))
    sub_mk = g.derive("sub_mk", p_max(0.0, (-sub_thr - 14.0) * sub_slope * 0.30))
    drv_amt = g.derive("drv_amt", grit_pct * 0.01)
    grit_drv = g.derive("grit_drv", 1.0 + drv_amt * 4.5)
    grit_asym = g.derive("grit_asym", 0.14 * drv_amt)
    grit_wet = g.derive("grit_wet", 0.65 * drv_amt)
    grit_comp = g.derive("grit_comp", 1.0 / (1.0 + drv_amt * 1.15))
    sub_bal = g.derive("sub_bal", p_db_to_lin(0.5 * bal_db))
    grit_bal = g.derive("grit_bal", p_db_to_lin(-0.5 * bal_db))

    x = g.input()
    sub, grt = g.lr4_split(x, (fc_hz,), name="xo")

    sub_m = g.mono_mix(sub, name="sub_m")
    sub_env = g.env_follower(
        sub_m, mode="abs", hop=32, att_ms=12.0, rel_ms=48.0, link_expr=1.0, name="sub_det"
    )
    sub_g = g.gain_curve(
        sub_env,
        curve="soft_knee_comp",
        attrs={
            "thr_db": sub_thr,
            "slope": sub_slope,
            "max_gr_db": 40.0,
            "knee_db": 0.0,
            "makeup_db": sub_mk,
            "input_domain": "amp",
        },
        name="sub_gc",
    )
    sub_out = g.gain(g.mod_gain(sub_m, sub_g, name="sub_c"), sub_bal, name="sub_out")

    grt_nl = g.anti_alias(
        grt,
        policy="adaa1",
        shaper="asym_tanh",
        attrs={"drive": grit_drv, "bias": grit_asym, "norm": 1.0},
        name="grt_aa",
    )
    grt_dc = g.dc_block(grt_nl, fc_hz=25.0, name="grt_dc")
    grt_mix = g.parallel_sum(
        (grt, grt_dc), (p_const(1.0) - grit_wet, grit_wet * grit_comp), name="grt_mix"
    )
    grt_eq = g.svf(
        g.svf(grt_mix, "bell", 1100.0, q=1.1, gain_db=clank_db, name="clank"),
        "lp2",
        5500.0,
        impl="bq",
        name="grt_lp",
    )
    grt_out = g.gain(grt_eq, grit_bal, name="grt_out")

    comb = g.parallel_sum((sub_out, grt_out), (1.0, 1.0), name="comb")
    m_bp = g.svf(comb, "bp", 165.0, q=1.15, impl="bq", name="mud_bp")
    mud_env = g.env_follower(
        m_bp, mode="max_abs", hop=32, att_ms=8.0, rel_ms=45.0, link_expr=1.0, name="mud_det"
    )
    sub_frac = g.gain_curve(
        mud_env,
        curve="sub_frac_comp",
        attrs={"thr_db": mud_thr, "slope": 0.45, "max_gr_db": mud_max, "input_domain": "amp"},
        name="mud_gc",
    )
    return g.build(
        g.parallel_sum((comb, g.mod_gain(m_bp, sub_frac, name="mud_app")), (1.0, -1.0), name="out")
    )


@register_plugin(
    "sub_pocket_sc",
    domain="dynamics",
    summary="External-SC (ch 3/4) zero-phase-at-rest dynamic low-shelf pocket ducker with growl warmth (pdc=0).",
)
def build_sub_pocket_sc() -> DspGraph:
    """External-SC (`spl2/spl3`) zero-phase-at-rest dynamic low-shelf pocket ducker + growl warmth (`pdc=0`)."""
    g = GraphBuilder(
        "sub_pocket_sc",
        desc="AlchemistGen Zero-Phase Dynamic Low-Shelf Sub Pocket Sidechain + Growl Warmth",
        comments=(
            "Zero-phase-at-rest dynamic low-shelf pocket sidechain with blk32 AR and growl warmth (pdc=0).",
        ),
        category="edge",
        u_eps=0.0005,
    )
    xo_hz = g.param("xover_hz", "Sub Crossover Freq (Hz)", 60.0, 220.0, 110.0, step=1.0)
    sc_thr = g.param("sc_thresh_db", "SC Threshold (dB)", -40.0, 0.0, -20.0, step=0.5)
    max_duck = g.param("max_duck_db", "Max Sub Duck (dB)", 0.0, 12.0, 2.2, step=0.1)
    att_ms = g.param("att_ms", "Attack (ms)", 0.5, 20.0, 0.8, step=0.1)
    rel_ms = g.param("rel_ms", "Release (ms)", 10.0, 150.0, 18.0, step=1.0)
    warm_pct = g.param("warmth_pct", "Growl Even-Harmonic Warmth (%)", 0.0, 50.0, 16.0, step=1.0)
    sub_mono = g.param(
        "sub_mono_force",
        "Sub Mono Force",
        0.0,
        1.0,
        1.0,
        step=1.0,
        learnable=False,
        enum_labels=("Off", "On"),
    )

    warm_k = g.derive("warm_k", (warm_pct * 0.01) * 0.30)
    dc_blend = g.derive("dc_blend", p_clamp((warm_k - 0.0005) * (1.0 / 0.005), 0.0, 1.0))
    mono_amt = g.derive("mono_amt", p_cond_ge(sub_mono, 0.5, 1.0, 0.0))

    x = g.input()
    sc = g.sidechain_input((2, 3), name="sc_in")
    # Zero-phase-at-rest dynamic low-shelf: lp1(x) = x - hp1(x); exact 0 deg / 0 dB when g_duck=1, mono=0, warm=0.
    hp_sub = g.svf(x, "hp1", xo_hz, name="hp_sub")
    lp_sub = g.parallel_sum((x, hp_sub), (1.0, -1.0), name="lp_sub")
    sub_m = g.mono_blend(lp_sub, mono_amt, name="sub_m")

    sc_bp = g.svf(sc, "bp", 95.0, q=0.65, impl="bq", name="sc_bp")
    sc_env = g.env_follower(
        sc_bp, mode="abs_mid", hop=32, att_ms=att_ms, rel_ms=rel_ms, link_expr=1.0, name="sc_det"
    )
    g_duck = g.gain_curve(
        sc_env,
        curve="soft_knee_comp",
        attrs={
            "thr_db": sc_thr,
            "slope": 0.45,
            "max_gr_db": max_duck,
            "knee_db": 0.0,
            "input_domain": "amp",
        },
        name="duck_gc",
    )
    sub_out = g.mod_gain(sub_m, g_duck, name="sub_out")

    grw_w = g.waveshaper(hp_sub, "quad_warm", attrs={"k": warm_k}, name="warm")
    warm_only = g.parallel_sum((grw_w, hp_sub), (1.0, -1.0), name="warm_only")
    warm_dc = g.dc_block(warm_only, fc_hz=25.0, blend=dc_blend, name="dc")
    return g.build(g.parallel_sum((x, sub_out, lp_sub, warm_dc), (1.0, 1.0, -1.0, 1.0), name="out"))


@register_plugin(
    "djent_lowend_lock",
    domain="dynamics",
    summary="3-band LR4+AP2 low-end lock with sub tightener, bloom clamp, and growl exciter (pdc=0).",
)
def build_djent_lowend_lock() -> DspGraph:
    """3-band LR4+AP2 low-end lock: sub tightener + bloom clamp + growl exciter (`pdc=0`)."""
    g = GraphBuilder(
        "djent_lowend_lock",
        desc="AlchemistGen Low-End Lock (Dynamic Chug Clamp + Sub Tightener + Harmonic Punch)",
        comments=(
            "3-band LR4+AP2 low-end lock with blk32 AR sub tightener and bloom clamp (pdc=0).",
        ),
        category="leaf",
        u_eps=0.0005,
    )
    fc_sub = g.param("fc_sub", "Sub Tightener Xover (Hz)", 60.0, 150.0, 95.0, step=1.0)
    fc_hi = g.param("fc_hi", "Chug Clamp Hi-Freq (Hz)", 160.0, 360.0, 240.0, step=5.0)
    sub_thr = g.param("sub_thr_db", "Sub Tight Thresh (dB)", -36.0, 0.0, -14.0, step=0.5)
    sub_rat = g.param("sub_ratio", "Sub Tight Ratio (:1)", 1.0, 8.0, 2.5, step=0.1)
    chug_thr = g.param("chug_thr_db", "Chug Clamp Thresh (dB)", -36.0, 0.0, -18.0, step=0.5)
    chug_max = g.param("chug_max_db", "Chug Max Clamp (dB)", 0.0, 9.0, 3.5, step=0.1)
    chug_rel = g.param("chug_rel_ms", "Chug Release (ms)", 15.0, 150.0, 40.0, step=1.0)
    palm_pct = g.param(
        "palm_select_pct", "Palm-Mute Bloom Selectivity (%)", 0.0, 100.0, 55.0, step=5.0
    )
    growl_pct = g.param("growl_pct", "Harmonic Punch / Phone Growl (%)", 0.0, 100.0, 22.0, step=1.0)
    mono_pct = g.param("sub_mono_pct", "Sub Mono Lock (%)", 0.0, 100.0, 100.0, step=5.0)
    sub_trim = g.param("sub_trim_db", "Sub Level Trim (dB)", -6.0, 6.0, 0.0, step=0.1)

    fc_hi_s = g.derive("fc_hi_s", p_max(fc_sub + 40.0, fc_hi))
    sub_slope = g.derive("sub_slope", p_one_minus_inv(sub_rat))
    bloom_sel = g.derive("bloom_sel", palm_pct * 0.01)
    harm_gain = g.derive("harm_gain", (growl_pct * 0.01) * 2.5)
    sub_mono = g.derive("sub_mono", mono_pct * 0.01)

    x = g.input()
    sub, chug, hi = g.lr4_split(x, (fc_sub, fc_hi_s), name="xo")
    sub_m = g.mono_blend(sub, sub_mono, name="sub_m")

    sub_env = g.env_follower(
        sub_m, mode="max_abs", hop=32, att_ms=26.0, rel_ms=22.0, link_expr=1.0, name="sub_det"
    )
    g_sub = g.gain_curve(
        sub_env,
        curve="soft_knee_comp",
        attrs={
            "thr_db": sub_thr,
            "slope": sub_slope,
            "max_gr_db": 4.5,
            "knee_db": 4.0,
            "makeup_db": sub_trim,
            "input_domain": "amp",
        },
        name="sub_gc",
    )
    sub_out = g.mod_gain(sub_m, g_sub, name="sub_out")

    chug_env = g.env_follower(
        chug, mode="max_abs", hop=32, att_ms=3.5, rel_ms=chug_rel, link_expr=1.0, name="chug_det"
    )
    hi_env = g.env_follower(
        hi, mode="max_abs", hop=32, att_ms=8.0, rel_ms=55.0, link_expr=1.0, name="hi_det"
    )
    g_chug_ms = g.gain_curve(
        chug_env,
        env_sig2=hi_env,
        curve="bloom_comp",
        attrs={
            "thr_db": chug_thr,
            "slope": 0.55,
            "max_gr_db": chug_max,
            "bloom_sel": bloom_sel,
            "knee_db": 4.0,
            "input_domain": "amp",
            "side_weight": 0.72,
        },
        out_channels="ctrl_stereo",
        name="chug_gc",
    )
    chug_out = g.from_ms(
        g.mod_gain(g.to_ms(chug, name="c_ms"), g_chug_ms, name="c_mg"), name="chug_out"
    )

    h_src = g.parallel_sum(
        (g.mono_mix(sub_out, name="hs_sub"), g.mono_mix(chug, name="hs_ch")),
        (1.0, 0.65),
        name="h_src",
    )
    h_dc1 = g.dc_block(
        g.waveshaper(h_src, "soft_rect", attrs={"eps": 4e-6}, name="fw1"), fc_hz=45.0, name="hdc1"
    )
    h_dc2 = g.dc_block(
        g.waveshaper(h_dc1, "soft_rect", attrs={"eps": 4e-6}, name="fw2"), fc_hz=45.0, name="hdc2"
    )
    h_env_sig = g.parallel_sum((sub_env, chug_env), (0.5, 0.5), name="h_env")
    h_dc3 = g.dc_block(
        g.waveshaper(
            h_src,
            "norm_odd_tanh",
            attrs={"drive": 2.8, "lin_k": 0.72, "env_floor": 0.04},
            env_sig=h_env_sig,
            name="hod",
        ),
        fc_hz=45.0,
        name="hdc3",
    )
    h_raw = g.parallel_sum((h_dc1, h_dc2, h_dc3), (0.85, 1.45, 1.05), name="h_raw")
    h_bp = g.svf(
        g.svf(
            g.svf(
                g.svf(h_raw, "hp2", 260.0, impl="bq", name="hh1"),
                "hp2",
                260.0,
                impl="bq",
                name="hh2",
            ),
            "lp2",
            1650.0,
            impl="bq",
            name="hl1",
        ),
        "lp2",
        1650.0,
        impl="bq",
        name="hl2",
    )
    return g.build(
        g.parallel_sum((sub_out, chug_out, hi, h_bp), (1.0, 1.0, 1.0, harm_gain), name="out")
    )
