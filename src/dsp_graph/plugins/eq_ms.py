"""EQ and Mid/Side Alchemist plugins."""

from __future__ import annotations

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import (
    p_abs,
    p_clamp,
    p_cond_ge,
    p_cond_gt,
    p_cond_lt,
    p_const,
    p_db_to_lin,
    p_max,
    p_min,
    p_pow,
)
from dsp_graph.core.registry import register_plugin
from dsp_graph.plugins._analog_helpers import INV_SQRT2


@register_plugin(
    "elliptical_ms_eq",
    domain="eq_ms",
    summary="Phase-coherent elliptical M/S EQ with adaptive phase guard and narrow-only width.",
)
def build_elliptical_ms_eq() -> DspGraph:
    """Phase-coherent elliptical M/S EQ + adaptive phase guard + narrow-only width."""
    b = GraphBuilder(
        "elliptical_ms_eq",
        desc="Alchemist Elliptical M/S EQ (Phase-Coherent AP Bass Mono + Adaptive Guard + M/S Sculpt)",
        category="master",
    )
    fc = b.param("mono_below_hz", "Elliptical Side HPF (Hz)", 60.0, 200.0, 138.0, step=1.0)
    mono_pct = b.param(
        "ellip_mono_pct",
        "Elliptical Bass Mono Amount (%)",
        0.0,
        100.0,
        100.0,
        step=1.0,
        unit_scale=0.01,
    )
    pg_corr = b.param(
        "phase_guard_corr", "Phase Guard Min Corr", 0.0, 0.50, 0.14, step=0.02, torch_init=0.14
    )
    s_body = b.param("side_lmid_240_db", "Side Low-Mid Body 240Hz (dB)", -4.0, 4.0, 2.0, step=0.1)
    m_pkt = b.param("mid_clar_550_db", "Mid Clarity Pocket 550Hz (dB)", -4.0, 4.0, 0.0, step=0.1)
    m_pres = b.param("mid_pres_2k8_db", "Mid Presence 2.8kHz (dB)", -4.0, 4.0, 0.0, step=0.1)
    s_air = b.param("side_air_4k_db", "Side Air Shelf 4.0kHz (dB)", -4.0, 4.0, 0.8, step=0.1)
    s_wid = b.param("side_width_db", "Broadband Side Width (dB)", -3.0, 4.0, 1.2, step=0.1)
    mix_pct = b.param("mix_pct", "Global Mix (%)", 0.0, 100.0, 100.0, step=1.0, unit_scale=0.01)
    w_mode = b.param(
        "width_mode",
        "Width Mode",
        0.0,
        1.0,
        1.0,
        step=1.0,
        learnable=False,
        enum_labels=("Always-On", "Adaptive Narrow-Only"),
    )

    mono_amt = b.derive("mono_amt", mono_pct * 0.01)
    side_w_g = b.derive("side_w_g", p_db_to_lin(s_wid))
    mix_w = b.derive("mix_w", mix_pct * 0.01)
    b.bypass_when("d_mix_w <= 0.0001")

    x = b.input("stereo")
    qg_rms = b.log_rms_env(
        x,
        hpf_hz=150.0,
        win_ms=50.0,
        att_s=1.50,
        rel_s=1.20,
        floor_db=-60.0,
        warmup_blocks=4,
        name="qg_rms",
    )
    qg_ds = b.gain_curve(
        qg_rms,
        curve="smoothstep_db",
        attrs={"input_domain": "db", "lo_db": -25.5, "hi_db": -18.0, "depth": 1.0},
        name="qg_ds",
    )
    eff_mono = b.gain_curve(
        qg_ds,
        curve="linear_ramp",
        attrs={"offset": 0.0, "scale": mono_amt, "lo": 0.0, "hi": 1.0},
        name="eff_mono",
    )

    m0, s0 = b.split_ch(b.to_ms(x))
    m_al = b.svf(m0, "ap2", fc, impl="bq", name="m_ap")
    s_hp = b.svf(b.svf(s0, "hp2", fc, impl="bq", name="s_hp1"), "hp2", fc, impl="bq", name="s_hp2")
    s_ap = b.svf(s0, "ap2", fc, impl="bq", name="s_ap")
    s_el = b.crossfade(s_ap, s_hp, eff_mono, name="s_ellip")
    m_eq = b.svf(
        b.svf(m_al, "bell", 550.0, q=0.90, gain_db=m_pkt, name="m_pkt"),
        "bell",
        2800.0,
        q=0.80,
        gain_db=m_pres,
        name="m_pres",
    )
    s_eq = b.svf(
        b.svf(s_el, "bell", 240.0, q=0.85, gain_db=s_body, name="s_body"),
        "hs",
        4000.0,
        q=INV_SQRT2,
        gain_db=s_air,
        name="s_air",
    )

    em = b.env_follower(
        m_eq, mode="power", hop=32, att_ms=160.0, rel_ms=160.0, init_val=1e-9, name="pg_em"
    )
    es = b.env_follower(
        s_eq, mode="power", hop=32, att_ms=160.0, rel_ms=160.0, init_val=1e-9, name="pg_es"
    )
    pg_tgt = b.ratio_curve(
        em, es, curve="corr_guard", attrs={"min_corr": pg_corr, "min_gain": 0.30}, name="pg_tgt"
    )
    pg_g = b.env_follower(
        pg_tgt, mode="passthrough", hop=32, att_ms=35.0, rel_ms=35.0, init_val=1.0, name="pg_g"
    )
    pg_sq = b.ratio_curve(pg_g, pg_g, curve="mul", name="pg_sq")

    nem = b.env_follower(
        m_al, mode="power", hop=32, att_ms=250.0, rel_ms=250.0, init_val=1e-9, name="nar_em"
    )
    nes = b.env_follower(
        s_el, mode="power", hop=32, att_ms=250.0, rel_ms=250.0, init_val=1e-9, name="nar_es"
    )
    nar_tgt = b.ratio_curve(
        nem, nes, curve="corr_ramp", attrs={"lo": 0.50, "span": 0.28}, name="nar_tgt"
    )
    nar_g = b.env_follower(
        nar_tgt, mode="passthrough", hop=32, att_ms=35.0, rel_ms=35.0, init_val=0.0, name="nar_g"
    )

    s_bl_nar = b.crossfade(s_el, s_eq, nar_g, name="s_bl_nar")
    nar_pg2 = b.ratio_curve(nar_g, pg_sq, curve="mul", name="nar_pg2")
    eff_w_nar = b.gain_curve(
        nar_pg2, curve="one_plus_scaled", attrs={"scale": side_w_g - 1.0}, name="eff_w_nar"
    )
    s_nar = b.mod_gain(b.mod_gain(s_bl_nar, pg_g), eff_w_nar, name="s_nar")

    alw_w = b.gain_curve(
        pg_sq,
        curve="one_plus_scaled",
        attrs={"scale": p_cond_gt(side_w_g, 1.0, side_w_g - 1.0, 0.0)},
        name="eff_w_alw",
    )
    s_alw_base = b.gain(s_eq, p_cond_gt(side_w_g, 1.0, 1.0, side_w_g))
    s_alw = b.mod_gain(b.mod_gain(s_alw_base, pg_g), alw_w, name="s_alw")
    s_out = b.select(w_mode, s_nar, s_alw, name="s_out")

    wet = b.from_ms(b.merge_ch(m_eq, s_out, channels="ms"))
    return b.build(b.wet_dry(x, wet, mix_w))


@register_plugin(
    "banded_ms_stage",
    domain="eq_ms",
    summary="Frequency-banded M/S stage with phase-coherent sub-mono and narrow auto-restore.",
)
def build_banded_ms_stage() -> DspGraph:
    """Frequency-banded M/S stage with phase-coherent sub-mono & narrow auto-restore."""
    b = GraphBuilder(
        "banded_ms_stage",
        desc="Alchemist Frequency-Banded M/S Stage (Phase-Coherent Sub-Mono + 5-Band Width + Smooth Phase Guard)",
        category="bus",
    )
    sub_hz = b.param("sub_hz", "Sub Mono HPF (Hz)", 60.0, 220.0, 140.0, step=1.0)
    sub_pct = b.param(
        "sub_mono_pct", "Sub Mono Amount (%)", 0.0, 100.0, 100.0, step=1.0, unit_scale=0.01
    )
    s_lmid = b.param("s_lmid", "Side Low-Mid 260Hz (dB)", -6.0, 6.0, 0.0, step=0.1)
    s_mid = b.param("s_mid", "Side Mid 680Hz (dB)", -6.0, 6.0, 0.0, step=0.1)
    s_pres = b.param("s_pres", "Side Presence 2.5kHz (dB)", -8.0, 4.0, -2.5, step=0.1)
    s_air = b.param("s_air", "Side Air Shelf 6.2kHz (dB)", -9.0, 4.0, -3.0, step=0.1)
    wide_trim = b.param("wide_trim", "Wide Broadband Side Trim (dB)", -6.0, 4.0, 0.0, step=0.1)
    nar_boost = b.param("nar_boost", "Narrow-Mode Side Boost (dB)", -2.0, 6.0, 2.2, step=0.1)
    pg_corr = b.param("phase_guard_corr", "Phase Guard Min Corr", 0.0, 0.65, 0.28, step=0.01)
    nar_ctr = b.param("nar_gate_corr", "Narrow Gate Center Corr", 0.15, 0.75, 0.42, step=0.01)
    wet_pct = b.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 100.0, step=1.0, unit_scale=0.01)
    wide_mid = b.param("wide_mid", "Wide-Mode Mid Make-Up (dB)", -3.0, 3.0, 0.0, step=0.1)
    wide_mpres = b.param("wide_mpres", "Wide-Mode Mid Pres 3.5kHz (dB)", -4.0, 4.0, 0.0, step=0.1)

    mono_amt = b.derive("mono_amt", sub_pct * 0.01)
    wt_g = b.derive("wt_g", p_db_to_lin(wide_trim))
    nb_g = b.derive("nb_g", p_db_to_lin(nar_boost))
    wm_g = b.derive("wm_g", p_db_to_lin(wide_mid))
    mix_w = b.derive("mix_w", wet_pct * 0.01)
    b.bypass_when("d_mix_w <= 0.0001")

    x = b.input("stereo")
    m0, s0 = b.split_ch(b.to_ms(x))
    byp_sub = p_cond_lt(mono_amt, 0.0001, 1.0, 0.0)
    m_out = b.svf(m0, "ap2", sub_hz, impl="bq", bypass_when=byp_sub, name="m_ap")
    s_hp = b.svf(
        b.svf(s0, "hp2", sub_hz, impl="bq", bypass_when=byp_sub, name="s_hp1"),
        "hp2",
        sub_hz,
        impl="bq",
        bypass_when=byp_sub,
        name="s_hp2",
    )
    s_al = b.svf(s0, "ap2", sub_hz, impl="bq", bypass_when=byp_sub, name="s_ap")
    s_base = b.parallel_sum((s_hp, s_al), (mono_amt, p_const(1.0) - mono_amt), name="s_base")

    s_sh = b.svf(s_base, "bell", 260.0, q=0.80, gain_db=s_lmid)
    s_sh = b.svf(s_sh, "bell", 680.0, q=0.85, gain_db=s_mid)
    s_sh = b.svf(s_sh, "bell", 2500.0, q=0.70, gain_db=s_pres)
    s_sh = b.gain(b.svf(s_sh, "hs", 6200.0, q=INV_SQRT2, gain_db=s_air), wt_g)

    in_em = b.env_follower(
        m_out, mode="power", hop=64, att_ms=180.0, rel_ms=180.0, init_val=1e-9, name="in_em"
    )
    in_es = b.env_follower(
        s_base, mode="power", hop=64, att_ms=180.0, rel_ms=180.0, init_val=1e-9, name="in_es"
    )
    nar_tgt = b.ratio_curve(
        in_em, in_es, curve="corr_ramp", attrs={"lo": nar_ctr - 0.14, "span": 0.28}
    )
    nar_g = b.env_follower(
        nar_tgt, mode="passthrough", hop=64, att_ms=70.0, rel_ms=70.0, init_val=0.0, name="nar_g"
    )

    m_wide = b.svf(b.gain(m_out, wm_g), "bell", 3500.0, q=0.58, gain_db=wide_mpres)
    m_st = b.crossfade(m_wide, m_out, nar_g, name="m_stage")
    s_st = b.crossfade(s_sh, b.gain(s_base, nb_g), nar_g, name="s_stage")

    o_em = b.env_follower(
        m_st, mode="power", hop=64, att_ms=180.0, rel_ms=180.0, init_val=1e-9, name="out_em"
    )
    o_es = b.env_follower(
        s_st, mode="power", hop=64, att_ms=180.0, rel_ms=180.0, init_val=1e-9, name="out_es"
    )
    pg_tgt = b.ratio_curve(
        o_em, o_es, curve="corr_guard", attrs={"min_corr": pg_corr, "min_gain": 0.32}
    )
    pg_g = b.env_follower(
        pg_tgt, mode="passthrough", hop=64, att_ms=70.0, rel_ms=70.0, init_val=1.0, name="pg_g"
    )

    wet = b.from_ms(b.merge_ch(m_st, b.mod_gain(s_st, pg_g), channels="ms"))
    return b.build(b.wet_dry(x, wet, mix_w))


@register_plugin(
    "spectral_tilt_microeq_v2",
    domain="eq_ms",
    summary="10-band minimum-phase mastering Micro-EQ with M/S tilts and 150 Hz HPF log-RMS Quiet Guard.",
)
def build_spectral_tilt_microeq_v2() -> DspGraph:
    """10-band minimum-phase mastering Micro-EQ + M/S tilts + 150 Hz HPF log-RMS Quiet Guard."""
    b = GraphBuilder(
        "spectral_tilt_microeq_v2",
        desc="Alchemist 10-Band Minimum-Phase Mastering Micro-EQ v2 (Full-Band Dynamic Quiet Guard)",
        category="master",
    )
    b01 = b.param("b01_35_db", "B01: 35 Hz Sub (dB)", -3.5, 3.5, 0.00, step=0.05)
    b02 = b.param("b02_70_db", "B02: 70 Hz Punch (dB)", -3.5, 3.5, 1.10, step=0.05)
    b03 = b.param("b03_140_db", "B03: 140 Hz Upper-Bass (dB)", -3.5, 3.5, -0.60, step=0.05)
    b04 = b.param("b04_280_db", "B04: 280 Hz Low-Mid (dB)", -3.5, 3.5, -0.85, step=0.05)
    b05 = b.param("b05_560_db", "B05: 560 Hz Boxiness (dB)", -3.5, 3.5, -0.80, step=0.05)
    b06 = b.param("b06_1k1_db", "B06: 1.1 kHz Nasal (dB)", -3.5, 3.5, -0.95, step=0.05)
    b07 = b.param("b07_2k2_db", "B07: 2.2 kHz Upper-Mid (dB)", -3.5, 3.5, 0.00, step=0.05)
    b08 = b.param("b08_4k2_db", "B08: 4.2 kHz Presence (dB)", -3.5, 3.5, 1.00, step=0.05)
    b09 = b.param("b09_7k8_db", "B09: 7.8 kHz Sheen (dB)", -3.5, 3.5, 1.80, step=0.05)
    b10 = b.param("b10_13k5_db", "B10: 13.5 kHz Air (dB)", -3.5, 3.5, 2.00, step=0.05)
    c_sc = b.param(
        "curve_scale_pct", "Curve Scale / Damping (%)", 0.0, 100.0, 100.0, step=1.0, unit_scale=0.01
    )
    mt = b.param("mid_tilt_db", "Mid Tonal Tilt (dB @ 1kHz)", -1.5, 1.5, 0.00, step=0.05)
    st = b.param("side_air_tilt_db", "Side Air Tilt (dB @ 3.2kHz)", -2.0, 2.5, 0.60, step=0.05)
    qg_pct = b.param(
        "quiet_guard_pct", "Full-Band Quiet Guard (%)", 0.0, 100.0, 100.0, step=1.0, unit_scale=0.01
    )
    out_db = b.param("out_trim_db", "Output Trim (dB)", -3.0, 3.0, 0.00, step=0.05)
    q_lo = b.param(
        "quiet_bypass_db",
        "Quiet Bypass Below (dBFS)",
        -38.0,
        -14.0,
        -26.0,
        step=0.5,
        learnable=False,
    )
    q_hi = b.param(
        "loud_active_db",
        "Loud Full Active Above (dBFS)",
        -22.0,
        -8.0,
        -15.0,
        step=0.5,
        learnable=False,
    )

    cs = b.derive("curve_sc", c_sc * 0.01)
    qg_d = b.derive("qg_depth", qg_pct * 0.01)
    og = b.derive("out_gain", p_db_to_lin(out_db))

    x = b.input("stereo")
    rms_db = b.log_rms_env(
        x,
        hpf_hz=150.0,
        win_ms=50.0,
        att_s=1.80,
        rel_s=2.20,
        floor_db=-60.0,
        warmup_blocks=4,
        name="qg_rms",
    )
    ds_tgt = b.gain_curve(
        rms_db,
        curve="smoothstep_db",
        attrs={
            "input_domain": "db",
            "lo_db": q_lo,
            "hi_db": p_max(q_lo + 2.0, q_hi),
            "depth": qg_d,
        },
        name="qg_ds",
    )
    bands = (
        (35.0, 1.35, b01 * cs),
        (70.0, 1.41, b02 * cs),
        (140.0, 1.41, b03 * cs),
        (280.0, 1.41, b04 * cs),
        (560.0, 1.41, b05 * cs),
        (1100.0, 1.41, b06 * cs),
        (2200.0, 1.41, b07 * cs),
        (4200.0, 1.41, b08 * cs),
        (7800.0, 1.41, b09 * cs),
        (13500.0, 1.25, b10 * cs),
    )
    y = b.dyn_svf_bank(
        x,
        ds_tgt,
        bands=bands,
        mid_tilt_db=mt,
        side_tilt_db=st,
        ctrl_hop=32,
        ctrl_glide_ms=50.0,
        name="microeq",
    )
    return b.build(b.gain(y, og))


@register_plugin(
    "dyn_lowmid_clarity",
    domain="eq_ms",
    summary="3-band dynamic low-mid / box / upper-mid clarity sculptor with quiet guard.",
)
def build_dyn_lowmid_clarity() -> DspGraph:
    """3-band dynamic low-mid / box / upper-mid clarity sculptor + quiet guard."""
    b = GraphBuilder(
        "dyn_lowmid_clarity",
        desc="Alchemist Dynamic Low-Mid & Congestion Clarity Sculptor (Zero-Latency Cytomic SVF)",
        category="leaf",
    )
    hpf_hz = b.param("hpf_hz", "HPF (Hz, 0=Off)", 0.0, 400.0, 82.0, step=1.0)
    lpf_hz = b.param("lpf_hz", "LPF (Hz, 22000=Off)", 2000.0, 22000.0, 10500.0, step=50.0)
    fa = b.param("fa_hz", "Low-Mid Center (Hz)", 150.0, 450.0, 280.0, step=5.0)
    tha = b.param("thr_a_db", "Low-Mid Dyn Thresh (dBFS)", -45.0, 0.0, -20.0, step=0.5)
    mca = b.param("max_cut_a", "Low-Mid Max Cut (dB)", 0.0, 7.5, 3.5, step=0.1)
    fb = b.param("fb_hz", "Box/Congestion Center (Hz)", 420.0, 1100.0, 620.0, step=10.0)
    thb = b.param("thr_b_db", "Box Dyn Thresh (dBFS)", -45.0, 0.0, -21.0, step=0.5)
    mcb = b.param("max_cut_b", "Box Max Cut (dB)", 0.0, 7.5, 3.0, step=0.1)
    qg_db = b.param(
        "quiet_guard_db", "Quiet Guard Below (dBFS)", -90.0, -10.0, -26.0, step=0.5, learnable=False
    )
    pres_db = b.param("pres_3k2_db", "Presence 3.2kHz Lift (dB)", -3.0, 4.0, 0.0, step=0.1)
    wet_pct = b.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 100.0, step=1.0, unit_scale=0.01)
    fc = b.param("fc_hz", "Upper-Mid Center (Hz)", 1200.0, 5500.0, 2600.0, step=25.0)
    thc = b.param("thr_c_db", "Upper-Mid Dyn Thresh (dBFS)", -45.0, 0.0, -22.0, step=0.5)
    mcc = b.param("max_cut_c", "Upper-Mid Max Cut (dB)", 0.0, 6.0, 0.0, step=0.1)

    wet = b.derive("wet", wet_pct * 0.01)
    x = b.input("stereo")
    y0 = b.svf(
        x,
        "hp2",
        p_max(15.0, hpf_hz),
        impl="bq",
        bypass_when=p_cond_lt(hpf_hz, 5.0, 1.0, 0.0),
        name="hpf",
    )
    y0 = b.svf(
        y0,
        "lp2",
        p_min(19400.0, lpf_hz),
        impl="bq",
        bypass_when=p_cond_ge(lpf_hz, 21900.0, 1.0, 0.0),
        name="lpf",
    )
    mono_s, _ = b.split_ch(b.mono_mix(y0))

    er = b.env_follower(
        y0, mode="power", hop=16, att_ms=35.0, rel_ms=180.0, init_val=1e-10, name="env_rms"
    )
    qg = b.gain_curve(
        er,
        curve="smoothstep_db",
        attrs={"lo_db": qg_db, "hi_db": qg_db + 6.0, "bypass_lt": -89.0},
        name="qg",
    )

    y = y0
    for tag, f_p, q_bp, q_eq, th_p, mc_p in (
        ("a", fa, 0.85, 1.05, tha, mca),
        ("b", fb, 0.90, 1.15, thb, mcb),
        ("c", fc, 0.95, 1.25, thc, mcc),
    ):
        det = b.svf(mono_s, "bp", f_p, q=q_bp, name=f"det_{tag}")
        ed = b.env_follower(
            det, mode="power", hop=16, att_ms=10.0, rel_ms=65.0, init_val=1e-10, name=f"env_{tag}"
        )
        cut_raw = b.gain_curve(
            ed,
            curve="soft_knee_comp",
            attrs={
                "thr_db": th_p,
                "slope": 0.65,
                "max_gr_db": mc_p,
                "knee_db": 0.0,
                "output_mode": "gr_db",
            },
            name=f"cut_{tag}",
        )
        cut_g = b.ratio_curve(cut_raw, qg, curve="mul", name=f"cg_{tag}")
        cut_sm = b.env_follower(
            cut_g,
            mode="passthrough",
            hop=1,
            att_ms=4.0,
            rel_ms=4.0,
            init_val=0.0,
            name=f"csm_{tag}",
        )
        y = b.dyn_bell(
            y, cut_sm, fc_hz=f_p, q=q_eq, impl="fixed_pole", scale=-1.0, name=f"eq_{tag}"
        )

    y = b.svf(y, "bell", 3200.0, q=0.72, gain_db=pres_db, name="pres")
    return b.build(b.wet_dry(x, y, wet))


@register_plugin(
    "graphic_eq_7",
    domain="eq_ms",
    summary=(
        "7-band octave guitar graphic EQ pedal (100 Hz to 6.4 kHz + level, LTI-fusable, pdc=0)."
    ),
)
def build_graphic_eq_7() -> DspGraph:
    """7-band octave analog gyrator graphic EQ stompbox (`pdc=0`, 100% LTI-fusable)."""
    g = GraphBuilder(
        "graphic_eq_7",
        desc="AlchemistGen 7-Band Graphic EQ Pedal (100 Hz - 6.4 kHz + Output Level)",
        comments=(
            "Seven-band octave analog gyrator graphic equalizer (100..3200 Hz resonant bands",
            "plus 6400 Hz 1st-order high shelf) with output level trim (pdc=0).",
        ),
        category="track",
        u_eps=0.0005,
    )
    g100 = g.param("band_100_db", "100 Hz (dB)", -15.0, 15.0, 0.0, step=0.1)
    g200 = g.param("band_200_db", "200 Hz (dB)", -15.0, 15.0, 0.0, step=0.1)
    g400 = g.param("band_400_db", "400 Hz (dB)", -15.0, 15.0, 0.0, step=0.1)
    g800 = g.param("band_800_db", "800 Hz (dB)", -15.0, 15.0, 0.0, step=0.1)
    g1k6 = g.param("band_1600_db", "1.6 kHz (dB)", -15.0, 15.0, 0.0, step=0.1)
    g3k2 = g.param("band_3200_db", "3.2 kHz (dB)", -15.0, 15.0, 0.0, step=0.1)
    g6k4 = g.param("band_6400_db", "6.4 kHz (dB)", -15.0, 15.0, 0.0, step=0.1)
    lvl_db = g.param("level_db", "Level (dB)", -15.0, 15.0, 0.0, step=0.1)

    # Standard E12 active gyrator graphic EQ network: 10k slider pot, 3.3k series, 10k input R.
    pot_ohm = 10_000.0
    r_ser_ohm = 3_300.0
    r_in_ohm = 10_000.0
    c_shelf_f = 47e-9
    r_shelf_ohm = 8_200.0
    r_ratio = r_ser_ohm / r_in_ohm  # 0.33
    s2_scale = r_ratio / 10.0  # 0.033 (10x decade scaling on s^2 term)
    s1_scale = 1.0 / r_in_ohm
    # W-taper center-detent fader law (2% end-stop margin + sub-linear curve for fine boosts).
    fader_span = 0.98
    fader_exp = 0.60
    out_g = g.derive("out_g", p_db_to_lin(lvl_db))
    x = g.input("stereo")
    y = x
    for tag, gp, rbnd, c1, c2 in (
        ("b100", g100, 100_000.0, 1.5e-6, 5.6e-8),
        ("b200", g200, 47_000.0, 6.8e-7, 3.3e-8),
        ("b400", g400, 100_000.0, 3.3e-7, 1.5e-8),
        ("b800", g800, 100_000.0, 1.5e-7, 8.0e-9),
        ("b1k6", g1k6, 82_000.0, 1.0e-7, 4.0e-9),
        ("b3k2", g3k2, 82_000.0, 3.9e-8, 2.0e-9),
    ):
        d = g.derive(f"d_{tag}", p_clamp(gp / 15.0, -1.0, 1.0))
        ad = g.derive(f"ad_{tag}", p_abs(d))
        t = g.derive(f"t_{tag}", p_cond_lt(ad, 1e-4, 0.0, p_pow(ad * fader_span, fader_exp)))
        u = g.derive(f"u_{tag}", p_cond_lt(d, 0.0, 0.5 - 0.5 * t, 0.5 + 0.5 * t))
        ra = g.derive(f"ra_{tag}", u * pot_ohm)
        rb = g.derive(f"rb_{tag}", pot_ohm - ra)
        dr = g.derive(f"dr_{tag}", (ra - rb) * r_ser_ohm)
        as2 = g.derive(
            f"as2_{tag}", (c2 * c1 * s2_scale) * (rbnd * pot_ohm + (ra + r_ser_ohm) * rb)
        )
        as1 = g.derive(
            f"as1_{tag}", ((ra + r_ser_ohm) * rb * c1 + (c2 + c1) * (r_ser_ohm * 1e3)) * s1_scale
        )
        bs2 = g.derive(f"bs2_{tag}", as2 + (c2 * c1 * s2_scale) * dr)
        bs1 = g.derive(f"bs1_{tag}", as1 + (c1 * s1_scale) * dr)
        y = g.analog_biquad(y, bs2=bs2, bs1=bs1, bs0=1.0, as2=as2, as1=as1, as0=1.0, name=tag)
    d6 = g.derive("d_b6k4", p_clamp(g6k4 / 15.0, -1.0, 1.0))
    ad6 = g.derive("ad_b6k4", p_abs(d6))
    t6 = g.derive("t_b6k4", p_cond_lt(ad6, 1e-4, 0.0, p_pow(ad6 * fader_span, fader_exp)))
    u6 = g.derive("u_b6k4", p_cond_lt(d6, 0.0, 0.5 - 0.5 * t6, 0.5 + 0.5 * t6))
    ra6 = g.derive("ra_b6k4", u6 * pot_ohm)
    rb6 = g.derive("rb_b6k4", pot_ohm - ra6)
    as1_6 = g.derive(
        "as1_b6k4", ((ra6 + r_ser_ohm) * rb6 * c_shelf_f + r_shelf_ohm * c_shelf_f * 1e3) * s1_scale
    )
    bs1_6 = g.derive("bs1_b6k4", as1_6 + (c_shelf_f * r_ratio) * (ra6 - rb6))
    y = g.analog_biquad(y, bs2=0.0, bs1=bs1_6, bs0=1.0, as2=0.0, as1=as1_6, as0=1.0, name="b6k4")
    return g.build(g.gain(y, out_g, name="out_lvl"))
