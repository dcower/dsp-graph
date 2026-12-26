"""Saturation and harmonic excitement Alchemist plugins."""

from __future__ import annotations

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import (
    p_clamp,
    p_cond_gt,
    p_cond_lt,
    p_const,
    p_db_to_lin,
    p_max,
    p_pow,
    p_select3,
)
from dsp_graph.core.registry import register_plugin
from dsp_graph.plugins._analog_helpers import INV_SQRT2, log_pot_taper


@register_plugin(
    "hf_air_exciter",
    domain="saturation",
    summary="Parallel >5 kHz ADAA1 even-order harmonic air exciter (pdc=0).",
)
def build_hf_air_exciter() -> DspGraph:
    """Parallel >5 kHz ADAA1 even-order harmonic air exciter (`pdc=0`)."""
    g = GraphBuilder(
        "hf_air_exciter",
        desc="AlchemistGen Parallel HF Harmonic Air Exciter (ADAA1 Even-Order, Zero-Latency)",
        comments=("Parallel >5 kHz ADAA1 even-order harmonic air exciter (pdc=0).",),
        u_eps=0.0002,
    )
    fc_hz = g.param("fc_hz", "Exciter HPF (Hz)", 4500.0, 9500.0, 5500.0, step=50.0)
    drive = g.param("drive", "Harmonic Drive", 0.50, 4.00, 1.20, step=0.05)
    air_pct = g.param("air_blend_pct", "Air Blend (%)", 0.0, 35.0, 0.0, step=0.5)
    lp_hz = g.param("de_harsh_lpf_hz", "Anti-Fizz LPF (Hz)", 11000.0, 17500.0, 15500.0, step=100.0)
    blend = g.derive("blend", air_pct * 0.01)
    g.bypass_when("d_blend <= 0.00001")

    x = g.input()
    hf = g.svf(x, "hp2", fc_hz, impl="bq", name="pre_hp")
    air = g.anti_alias(hf, policy="adaa1", shaper="even_quad", attrs={"drive": drive}, name="sh")
    air_hp = g.svf(air, "hp2", fc_hz, impl="bq", name="post_hp")
    air_bp = g.svf(air_hp, "lp2", lp_hz, impl="bq", name="post_lp")
    return g.build(g.parallel_sum((x, air_bp), (p_const(1.0), blend), name="mix"))


@register_plugin(
    "console_bus_sat",
    domain="saturation",
    summary="2x/4x HIIR OS console bus saturator, micro-clipper, and dynamic HF silk (pdc=4/5).",
)
def build_console_bus_sat() -> DspGraph:
    """2x/4x HIIR OS console bus saturator + micro-clipper + dynamic HF silk (`pdc=4/5`)."""
    g = GraphBuilder(
        "console_bus_sat",
        desc="AlchemistGen 2x/4x-OS Console Bus Saturator + Peak Micro-Clipper + HF Silk",
        comments=(
            "2x/4x HIIR oversampled console bus saturator, micro-clipper, and HF silk (pdc=4 @2x, 5 @4x).",
        ),
        category="bus",
        u_eps=0.0005,
    )
    os_mode = g.param(
        "os_mode",
        "Oversampling Mode",
        0.0,
        1.0,
        1.0,
        step=1.0,
        learnable=False,
        enum_labels=("2x Elliptic OS", "4x Elliptic OS"),
    )
    topo = g.param(
        "topology",
        "Console Topology",
        0.0,
        2.0,
        1.0,
        step=1.0,
        learnable=False,
        enum_labels=("Clean Console", "Iron Transformer", "Tape Silk"),
    )
    in_drive_db = g.param("in_drive_db", "Input Drive (dB)", -6.0, 12.0, 0.0, step=0.1)
    sat_pct = g.param("sat_pct", "Transformer Saturation (%)", 0.0, 100.0, 25.0, step=1.0)
    silk_pct = g.param("silk_pct", "Tape HF Silk (%)", 0.0, 100.0, 20.0, step=1.0)
    ceil_db = g.param("clip_ceil_db", "Micro-Clip Ceiling (dBFS)", -18.0, 6.0, 0.0, step=0.1)
    knee_pct = g.param("clip_knee_pct", "Clip Knee (%)", 0.0, 100.0, 35.0, step=1.0)
    out_trim_db = g.param("out_trim_db", "Output Trim (dB)", -12.0, 6.0, 0.0, step=0.1)
    wet_pct = g.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 100.0, step=1.0)

    in_drive = g.derive("in_drive", p_db_to_lin(in_drive_db))
    out_trim = g.derive("out_trim", p_db_to_lin(out_trim_db))
    sat_amt = g.derive("sat_amt", sat_pct * 0.01)
    silk_amt = g.derive("silk_amt", silk_pct * 0.01)
    wet = g.derive("wet", wet_pct * 0.01)
    dry = g.derive("dry", p_const(1.0) - wet)

    sat_drv = g.derive(
        "sat_drv",
        p_select3(topo, 0.65 + 1.75 * sat_amt, 0.75 + 2.35 * sat_amt, 0.80 + 2.60 * sat_amt),
    )
    sat_bias = g.derive("sat_bias", p_select3(topo, 0.11 * sat_amt, 0.30 * sat_amt, 0.07 * sat_amt))
    iron_db = g.derive("iron_db", p_select3(topo, 0.0, 1.8 * sat_amt, 0.9 * sat_amt) * wet)
    iron_de_db = g.derive("iron_de_db", -0.92 * iron_db)
    iron_fc = g.derive("iron_fc", p_select3(topo, 160.0, 160.0, 95.0))
    silk_fc = g.derive("silk_fc", p_select3(topo, 10800.0, 10800.0, 9200.0))
    silk_base_db = g.derive("silk_base_db", -p_select3(topo, 1.8, 1.8, 2.4) * silk_amt * wet)
    silk_dyn_db = g.derive("silk_dyn_db", -p_select3(topo, 3.0, 3.0, 3.8) * silk_amt * wet)

    clip_ceil = g.derive("clip_ceil", p_db_to_lin(ceil_db))
    knee_ratio = g.derive("knee_ratio", 0.98 - 0.50 * (knee_pct * 0.01))
    clip_blend = g.derive("clip_blend", p_cond_lt(ceil_db, 5.95, 1.0, 0.0))
    dc_blend = g.derive("dc_blend", p_clamp((sat_amt - 0.005) * (1.0 / 0.02), 0.0, 1.0))
    g.bypass_when(
        "d_wet < 0.0001 || (d_sat_amt < 0.001 && d_silk_amt < 0.001 && d_clip_blend < 0.5 && abs(p_in_drive_db) < 0.0001 && abs(p_out_trim_db) < 0.0001)"
    )

    x = g.input()
    x_pre = g.svf(x, "ls", iron_fc, gain_db=iron_db, name="pre_iron")

    def _os_nl(sg: GraphBuilder, z):
        zd = sg.gain(z, in_drive, name="drv")
        zs = sg.waveshaper(zd, "asym_tanh", attrs={"drive": sat_drv, "bias": sat_bias}, name="sat")
        zm = sg.parallel_sum((zd, zs), (p_const(1.0) - sat_amt, sat_amt), name="sat_mix")
        zc = sg.waveshaper(
            zm,
            "soft_knee_clip",
            attrs={"ceil": clip_ceil, "knee_ratio": knee_ratio, "blend": clip_blend},
            name="clip",
        )
        zo = sg.gain(zc, out_trim, name="trim")
        return sg.parallel_sum((z, zo), (dry, wet), name="os_mix")

    y_os = g.oversample(
        x_pre, factor=4, sub_fn=_os_nl, mode_kind="2x_or_4x", mode_expr=os_mode, name="os"
    )
    y_de = g.svf(y_os, "ls", iron_fc, gain_db=iron_de_db, name="de_iron")
    y_dc = g.dc_block(y_de, fc_hz=18.0, blend=dc_blend, name="dc")

    hf_det = g.svf(y_dc, "hp2", 6500.0, impl="bq", name="hf_det")
    hf_env = g.env_follower(
        hf_det, mode="max_abs", hop=32, att_ms=3.0, rel_ms=45.0, link_expr=1.0, name="hf_env"
    )
    dyn_k = g.gain_curve(
        hf_env,
        curve="linear_ramp",
        attrs={"offset": -0.05, "scale": 4.0, "lo": 0.0, "hi": 1.0},
        name="dyn_k",
    )
    sb = g.svf(y_dc, "hs", silk_fc, gain_db=silk_base_db, name="silk_b")
    sd = g.svf(y_dc, "hs", silk_fc, gain_db=silk_dyn_db, name="silk_d")
    return g.build(g.crossfade(sb, sd, dyn_k, name="silk_mix"))


@register_plugin(
    "band_loudness_shaper",
    domain="saturation",
    summary="4x/1x OS 3-band LR4+AP2 cubic/quartic loudness waveshaper (pdc=5/0).",
)
def build_band_loudness_shaper() -> DspGraph:
    """4x/1x OS 3-band LR4+AP2 cubic/quartic loudness waveshaper (`pdc=5/0`)."""
    g = GraphBuilder(
        "band_loudness_shaper",
        desc="AlchemistGen 3-Band LR4 4x-OS Cubic/Quartic Loudness Waveshaper",
        comments=(
            "3-band LR4+AP2 4x/1x oversampled cubic/quartic loudness waveshaper (pdc=5 @4x, 0 @1x).",
        ),
        category="bus",
        u_eps=0.0005,
    )
    in_drive_db = g.param("in_drive_db", "Input Drive (dB)", -6.0, 6.0, 0.0, step=0.1)
    curve = g.param("curve", "Curve (-50..+50)", -50.0, 50.0, 0.0, step=1.0)
    eff_lo_p = g.param("eff_lo_pct", "Low Effect (%)", 0.0, 100.0, 50.0, step=1.0)
    eff_mid_p = g.param("eff_mid_pct", "Mid Effect (%)", 0.0, 100.0, 30.0, step=1.0)
    eff_hi_p = g.param("eff_hi_pct", "High Effect (%)", 0.0, 100.0, 15.0, step=1.0)
    fc_lo = g.param("lo_mid_xover_hz", "Low-Mid Xover (Hz)", 100.0, 500.0, 240.0, step=5.0)
    fc_hi = g.param("mid_hi_xover_hz", "Mid-High Xover (Hz)", 1200.0, 6000.0, 2400.0, step=50.0)
    clip_0db = g.param(
        "clip_0db",
        "Clip 0dB",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Soft Roll-Off (Headroom)", "Clip 0 dB"),
    )
    out_trim_db = g.param("out_trim_db", "Output Trim (dB)", -6.0, 6.0, 0.0, step=0.1)
    os_mode = g.param(
        "os_mode",
        "Oversampling Mode",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("4x OS (HQ)", "1x OS (Fast Screen)"),
    )

    in_drive = g.derive("in_drive", p_db_to_lin(in_drive_db))
    out_trim = g.derive("out_trim", p_db_to_lin(out_trim_db))
    eff_lo = g.derive("eff_lo", p_clamp(eff_lo_p * 0.01, 0.0, 1.0))
    eff_mid = g.derive("eff_mid", p_clamp(eff_mid_p * 0.01, 0.0, 1.0))
    eff_hi = g.derive("eff_hi", p_clamp(eff_hi_p * 0.01, 0.0, 1.0))
    fc_hi_s = g.derive("fc_hi_s", p_max(fc_lo * 2.0, fc_hi))
    g.bypass_when(
        "d_eff_lo < 0.0001",
        "d_eff_mid < 0.0001",
        "d_eff_hi < 0.0001",
        "abs(p_in_drive_db) < 0.0001",
        "abs(p_out_trim_db) < 0.0001",
    )

    x = g.input()
    xd = g.gain(x, in_drive, name="drv")

    def _os_3band(sg: GraphBuilder, z):
        lo, mid, hi = sg.lr4_split(z, (fc_lo, fc_hi_s), name="xo")
        y_lo = sg.waveshaper(
            lo,
            "loudness_shaper_poly",
            attrs={"curve": curve, "eff": eff_lo, "clip_0db": clip_0db},
            name="i_lo",
        )
        y_md = sg.waveshaper(
            mid,
            "loudness_shaper_poly",
            attrs={"curve": curve, "eff": eff_mid, "clip_0db": clip_0db},
            name="i_md",
        )
        y_hi = sg.waveshaper(
            hi,
            "loudness_shaper_poly",
            attrs={"curve": curve, "eff": eff_hi, "clip_0db": clip_0db},
            name="i_hi",
        )
        return sg.parallel_sum((y_lo, y_md, y_hi), (1.0, 1.0, 1.0), name="sum")

    y_os = g.oversample(
        xd, factor=4, sub_fn=_os_3band, mode_kind="4x_or_1x", mode_expr=os_mode, name="os"
    )
    return g.build(g.gain(y_os, out_trim, name="trim"))


@register_plugin(
    "ms_tube_side_sculpt",
    domain="saturation",
    summary="4x-OS M/S tube sculptor with side fizz de-esser and >6k cohesion focuser (pdc=5/0).",
)
def build_ms_tube_side_sculpt() -> DspGraph:
    """4x-OS M/S Tube Sculptor + Side Fizz De-Esser + >6k Cohesion Focuser (pdc=5/0)."""
    b = GraphBuilder(
        "ms_tube_side_sculpt",
        desc="Alchemist 4x-OS M/S Tube Sculptor + Side Fizz De-Esser & >6k Cohesion Focuser",
        category="master",
    )
    mid_pct = b.param(
        "mid_triode_pct", "Mid Triode Drive (%)", 0.0, 100.0, 24.0, step=1.0, unit_scale=0.01
    )
    bias_pct = b.param(
        "mid_even_bias_pct", "Mid Even Bias (%)", 0.0, 100.0, 42.0, step=1.0, unit_scale=0.01
    )
    side_pct = b.param(
        "side_pentode_pct", "Side Pentode Air (%)", 0.0, 100.0, 18.0, step=1.0, unit_scale=0.01
    )
    de_thr = b.param(
        "side_deess_thresh_db", "Side 2.5-6k De-Ess Thresh (dB)", -36.0, -6.0, -18.0, step=0.5
    )
    de_cut = b.param("side_deess_cut_db", "Side De-Ess Max Cut (dB)", 0.0, 6.0, 2.0, step=0.1)
    coh_tgt = b.param("cohesion_corr", ">6k Side Cohesion Target Corr", 0.20, 0.85, 0.45, step=0.01)
    coh_tuck = b.param("max_side_tuck_db", ">6k Max Side Tuck (dB)", 0.0, 10.0, 4.0, step=0.1)
    clip_db = b.param(
        "soft_clip_ceil_db", "Soft-Clip Ceiling (dBFS, +6=Off)", -6.0, 6.0, 6.0, step=0.1
    )
    wet_pct = b.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 100.0, step=1.0, unit_scale=0.01)
    os_mode = b.param(
        "os_mode",
        "Oversampling Mode",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("4x OS (HQ)", "1x OS (Fast Screen)"),
    )

    md = b.derive("mid_drv", mid_pct * 0.01)
    mb = b.derive("mid_bias", bias_pct * 0.01)
    sa = b.derive("side_air", side_pct * 0.01)
    wet = b.derive("wet", wet_pct * 0.01)
    dry = b.derive("dry", 1.0 - wet)
    g_m = b.derive("g_m", 0.70 + 2.25 * md)
    b2_m = b.derive("b2_m", 0.36 * md * (0.25 + 0.75 * mb))
    k_even_m = b.derive("k_even_m", 0.16 * md * mb)
    iron_db = b.derive("iron_db", 1.60 * md * wet)
    g_s = b.derive("g_s", 0.60 + 2.40 * sa)
    coh_gmin = b.derive("coh_g_min", p_db_to_lin(-coh_tuck))
    clip_thr = b.derive("clip_thr", p_db_to_lin(clip_db))
    clip_on = b.derive("clip_on", p_cond_lt(clip_db, 5.95, 1.0, 0.0))

    x = b.input("stereo")
    m_x, s_x = b.split_ch(b.to_ms(x))

    s_bp = b.svf(s_x, "bp", 3873.0, q=1.1, impl="bq", name="de_bp")
    de_env = b.env_follower(
        s_bp, mode="abs", hop=32, att_ms=2.0, rel_ms=35.0, pool="max", init_val=0.0, name="de_env"
    )
    de_k = b.gain(
        b.gain_curve(
            de_env,
            curve="deess_ratio",
            attrs={"thr_db": de_thr, "max_cut_db": de_cut, "ratio_k": 0.85},
        ),
        wet,
        name="de_k",
    )
    s_de = b.parallel_sum((s_x, b.mod_gain(s_bp, de_k)), (1.0, -1.0), name="s_deess")

    hi_lr = b.svf(x, "hp2", 6000.0, impl="bq", name="hi_det")
    hm, hs = b.split_ch(b.to_ms(hi_lr))
    hi_em = b.env_follower(hm, mode="power", hop=64, att_ms=120.0, rel_ms=120.0, init_val=1e-10)
    hi_es = b.env_follower(hs, mode="power", hop=64, att_ms=120.0, rel_ms=120.0, init_val=1e-10)
    g_req = b.ratio_curve(
        hi_em,
        hi_es,
        curve="corr_guard",
        attrs={"min_corr": coh_tgt, "min_gain": coh_gmin, "min_corr_eps": 0.0},
    )
    coh_sm = b.env_follower(
        g_req,
        mode="passthrough",
        hop=64,
        att_ms=25.0,
        rel_ms=120.0,
        direction=-1,
        pool="min",
        init_val=1.0,
        name="coh_sm",
    )
    coh_al = b.gain_curve(
        coh_sm, curve="coh_alpha", attrs={"g_min": coh_gmin, "wet": wet}, name="coh_alpha"
    )
    s_hs = b.svf(s_de, "hs", 5800.0, q=INV_SQRT2, gain_db=-p_max(coh_tuck, 0.1), name="coh_hs")
    s_coh = b.crossfade(s_de, s_hs, coh_al, name="s_coh")

    m_pre = b.svf(m_x, "ls", 140.0, q=INV_SQRT2, gain_db=iron_db, name="pre_ls")
    ms_pre = b.merge_ch(m_pre, s_coh, channels="ms")

    def _ms_nl_sub(sb: GraphBuilder, ms_in):
        mo, so = sb.split_ch(ms_in)
        ym = sb.waveshaper(
            mo,
            "triode_tube",
            attrs={"drive": g_m, "bias": b2_m, "k_even": k_even_m, "blend": md},
            name="triode",
        )
        s_hi = sb.svf(so, "hp1", 220.0, name="s_hp1")
        s_lo = sb.parallel_sum((so, s_hi), (1.0, -1.0), name="s_lo")
        ys_hi = sb.waveshaper(
            s_hi, "pentode_atan", attrs={"drive": g_s, "blend": sa}, name="pentode"
        )
        ys = sb.parallel_sum((s_lo, ys_hi), (1.0, 1.0), name="ys")
        lr_p = sb.from_ms(sb.merge_ch(ym, ys, channels="ms"))
        lr_c = sb.waveshaper(
            lr_p,
            "soft_knee_clip",
            attrs={"ceil": clip_thr, "knee_ratio": 0.70, "blend": clip_on},
            name="clip",
        )
        lr_in = sb.from_ms(ms_in)
        return sb.to_ms(sb.parallel_sum((lr_in, lr_c), (dry, wet), name="ms_wet"), name="ms_out")

    ms_os = b.oversample(
        ms_pre,
        factor=4,
        mode_kind="4x_or_1x",
        mode_expr=os_mode,
        ms_pair=True,
        sub_fn=_ms_nl_sub,
        name="os4",
    )
    om, os_ = b.split_ch(ms_os)
    om_de = b.svf(om, "ls", 140.0, q=INV_SQRT2, gain_db=-0.92 * iron_db, name="de_ls")
    om_dc = b.dc_block(om_de, 18.0, blend=p_cond_gt(md, 0.001, 1.0, 0.0), name="dc_m")
    return b.build(b.from_ms(b.merge_ch(om_dc, os_, channels="ms")))


@register_plugin(
    "diode_overdrive",
    domain="saturation",
    summary="2x HIIR OS symmetrical Shockley-diode overdrive with active tone stage (pdc=4).",
)
def build_diode_overdrive() -> DspGraph:
    """Symmetrical Shockley-diode overdrive pedal with active tone control (`pdc=4`)."""
    g = GraphBuilder(
        "diode_overdrive",
        desc="AlchemistGen Diode Overdrive (2x OS Shockley Clipper + Active Tone)",
        comments=(
            "Symmetrical antiparallel Shockley-diode overdrive with drive-coupled feedback LPF,",
            "clean dry feedthrough, active RC tone biquad, and linear output level (pdc=4 @2x OS).",
        ),
        category="track",
        u_eps=0.0005,
    )
    drive = g.param("drive", "Drive", 0.0, 10.0, 5.0, step=0.05)
    tone = g.param("tone", "Tone", 0.0, 10.0, 5.0, step=0.05)
    level = g.param("level", "Level", 0.0, 10.0, 5.0, step=0.05)

    # Feedback network: 4.7 kOhm input, 43 kOhm + 390 kOhm log-15 drive pot, 68 pF comp cap.
    r_in_fb_ohm = 4_700.0
    r_fb_min_ohm = 43_000.0
    r_fb_pot_ohm = 390_000.0
    c_fb_f = 68e-12
    i_sat_a = 7.4e-15
    u_d = g.derive("u_d", p_clamp(drive * 0.1, 0.0, 1.0))
    rf = g.derive("rf", r_fb_min_ohm + r_fb_pot_ohm * log_pot_taper(u_d, 15.0))
    gd = g.derive("gd", rf / r_in_fb_ohm)
    wp = g.derive("wp", 1.0 / (rf * c_fb_f))
    k_d = g.derive("kd", rf * i_sat_a)

    # Active tone network (classic 2-pole / 1-zero RC op-amp shelving/tilt biquad, E24 910 Ohm R_in).
    tone_taper_exp = 0.16  # reverse-audio-taper potentiometer law
    u_t = g.derive("u_t", p_cond_gt(tone, 0.0001, p_pow(tone * 0.1, tone_taper_exp), 0.0))
    r_tone_pot_ohm = 20_000.0
    r_tone_shunt_ohm = 220.0
    r_tone_mid_ohm = 1_000.0
    c_t = 0.22e-6
    r_in = 910.0
    ra = g.derive("ra", u_t * r_tone_pot_ohm)
    rb = g.derive("rb", (1.0 - u_t) * r_tone_pot_ohm)
    wab = g.derive("wab", r_tone_pot_ohm * r_tone_shunt_ohm + ra * rb)
    t_bs1 = g.derive("t_bs1", c_t * (wab + r_tone_mid_ohm * ra))
    t_as2 = g.derive("t_as2", r_in * c_t * c_t * wab)
    t_as1 = g.derive("t_as1", r_tone_pot_ohm * r_in * c_t + c_t * (wab + r_in * rb))

    # Linear post-stage output level (3 dB per knob unit centered at 5.0).
    out_g = g.derive("out_g", 0.0785 * p_db_to_lin(3.0 * (level - 5.0)))

    x = g.input()

    def _clip_sub(sb: GraphBuilder, s_in):
        v_in = sb.gain(s_in, 2.81, name="in_scale")
        v1 = sb.analog_biquad(
            v_in, bs1=1.0, bs0=0.0, as1=1.0, as0=1.0 / (4_700.0 * 47e-9), name="pre_hp"
        )
        v_pre = sb.analog_biquad(
            sb.gain(v1, gd, name="drv_gain"), bs0=wp, as1=1.0, as0=wp, name="fb_lp"
        )
        # Silicon diode thermal voltage: n * V_T at 300 K.
        v_d = sb.waveshaper(
            v_pre, "shockley_diode", attrs={"k": k_d, "nvt": 1.85 * 0.02585}, name="diode"
        )
        return sb.parallel_sum((v1, v_d), (0.558, 1.0), name="clip_sum")

    y_os = g.oversample(x, factor=2, sub_fn=_clip_sub, name="os2")
    y_hp = g.analog_biquad(
        y_os, bs1=1.0, bs0=0.0, as1=1.0, as0=1.0 / (100_000.0 * 150e-9), name="out_hp"
    )
    y_tone = g.analog_biquad(
        y_hp,
        bs2=0.0,
        bs1=t_bs1,
        bs0=r_tone_pot_ohm,
        as2=t_as2,
        as1=t_as1,
        as0=r_tone_pot_ohm,
        name="tone_bq",
    )
    return g.build(g.gain(y_tone, out_g, name="out_lvl"))
