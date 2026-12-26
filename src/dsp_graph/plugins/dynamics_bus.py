"""Bus dynamics Alchemist plugins."""

from __future__ import annotations

import math

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import (
    p_clamp,
    p_cond_gt,
    p_cond_lt,
    p_const,
    p_db_to_lin,
    p_max,
    p_min,
    p_one_minus_inv,
)
from dsp_graph.core.registry import register_plugin
from dsp_graph.plugins._analog_helpers import INV_SQRT2


@register_plugin(
    "vca_glue_clip",
    domain="dynamics",
    summary="SSL SC-HPF VCA glue + NY parallel crush + 2x HIIR/Kaiser OS + DC block (pdc=4).",
)
def build_vca_glue_clip() -> DspGraph:
    """SSL SC-HPF VCA glue + NY parallel crush + 2x HIIR/Kaiser OS + DC block (`pdc=4`)."""
    g = GraphBuilder(
        "vca_glue_clip",
        desc="AlchemistGen SSL SC-HPF VCA Glue + NY Parallel Crush + 2x-OS Micro-Clipper",
        comments=("SSL SC-HPF VCA glue, NY parallel crush, and 2x-OS micro-clipper (pdc=4).",),
        u_eps=0.001,
    )
    sc_hpf = g.param("sc_hpf_hz", "Sidechain HPF (Hz)", 60.0, 180.0, 100.0, step=1.0)
    thr_db = g.param(
        "thresh_db", "VCA Threshold (dB)", -28.0, -6.0, -6.0, step=0.1, torch_init=-18.0
    )
    ratio = g.param("ratio", "VCA Ratio (:1)", 1.0, 8.0, 1.0, step=0.05)
    att_ms = g.param("att_ms", "VCA Attack (ms)", 2.0, 35.0, 15.0, step=0.5)
    rel_ms = g.param("rel_ms", "VCA Release (ms)", 30.0, 180.0, 80.0, step=1.0)
    par_pct = g.param("par_mix_pct", "NY Parallel Crush Mix (%)", 0.0, 55.0, 0.0, step=0.5)
    sat_pct = g.param("sat_pct", "Transformer Saturation (%)", 0.0, 40.0, 0.0, step=0.5)
    ceil_db = g.param("clip_ceil_db", "Peak Micro-Clip Ceiling (dBFS)", -6.0, 0.5, 0.5, step=0.05)
    max_gr = g.param("max_gr_db", "Max VCA GR Cap (dB)", 1.0, 18.0, 12.0, step=0.5)
    link_pct = g.param("stereo_link_pct", "Stereo Link (%)", 0.0, 100.0, 100.0, step=1.0)

    slope = g.derive("vca_slope", p_one_minus_inv(ratio))
    par_mix = g.derive("par_mix", par_pct * 0.01)
    dry_sc = g.derive("par_dry_scale", p_const(1.0) - 0.35 * par_mix)
    st_link = g.derive("st_link", link_pct * 0.01)
    sat_amt = g.derive("sat_amt", sat_pct * 0.01)
    sat_drv = g.derive("sat_drv", 0.75 + 2.35 * sat_amt)
    sat_bias = g.derive("sat_bias", 0.25 * sat_amt)
    clip_ceil = g.derive("clip_ceil", p_db_to_lin(ceil_db))
    clip_blend = g.derive("clip_blend", p_clamp((0.50 - ceil_db) * (1.0 / 0.15), 0.0, 1.0))
    dc_blend = g.derive("dc_blend", p_clamp((sat_amt - 0.005) * (1.0 / 0.02), 0.0, 1.0))
    g.bypass_when(
        "d_vca_slope <= 0.0001",
        "d_par_mix <= 0.0001",
        "d_sat_amt <= 0.0001",
        "d_clip_blend <= 0.0001",
    )

    x = g.input()
    sc = g.svf(x, "hp2", sc_hpf, impl="bq", name="sc_hp")
    vca_env = g.env_follower(
        sc, mode="power", hop=32, att_ms=att_ms, rel_ms=rel_ms, link_expr=st_link, name="vca_det"
    )
    vca_g = g.gain_curve(
        vca_env,
        curve="soft_knee_comp",
        attrs={"thr_db": thr_db, "slope": slope, "max_gr_db": max_gr, "knee_db": 4.0},
        name="vca_gc",
    )
    y_vca = g.mod_gain(x, vca_g, name="vca_out")
    ny_bp = g.svf(
        g.svf(x, "hp2", 140.0, impl="bq", name="ny_hp"), "lp2", 4000.0, impl="bq", name="ny_lp"
    )
    ny_env = g.env_follower(
        ny_bp, mode="power", hop=32, att_ms=5.0, rel_ms=65.0, link_expr=st_link, name="ny_det"
    )
    ny_g = g.gain_curve(
        ny_env,
        curve="soft_knee_comp",
        attrs={
            "thr_db": -26.0,
            "slope": 0.875,
            "max_gr_db": 18.0,
            "makeup_db": 4.5,
            "knee_db": 4.0,
        },
        name="ny_gc",
    )
    ny_sat = g.waveshaper(
        g.mod_gain(ny_bp, ny_g, name="ny_pre"), "fast_tanh", attrs={"drive": 1.15}, name="ny_sat"
    )
    y_pre = g.parallel_sum((y_vca, ny_sat), (dry_sc, par_mix), name="ny_mix")
    y_os = g.anti_alias(
        y_pre,
        policy="os2x",
        shaper="asym_tanh_clip",
        attrs={
            "sat_amt": sat_amt,
            "sat_drv": sat_drv,
            "sat_bias": sat_bias,
            "clip_ceil": clip_ceil,
            "clip_blend": clip_blend,
        },
        name="os2x",
    )
    return g.build(g.dc_block(y_os, fc_hz=18.0, blend=dc_blend, name="dc"))


@register_plugin(
    "mb4_lr4_dyn",
    domain="dynamics",
    summary="4-band LR4+AP2 phase-coherent multiband comp + gated upward density (pdc=0).",
)
def build_mb4_lr4_dyn() -> DspGraph:
    """4-band LR4+AP2 phase-coherent multiband comp + gated upward density (`pdc=0`)."""
    g = GraphBuilder(
        "mb4_lr4_dyn",
        desc="AlchemistGen 4-Band Phase-Coherent LR4+AP2 Multiband Dynamics",
        comments=("4-band phase-coherent LR4+AP2 multiband dynamics (pdc=0).",),
        category="master",
        u_eps=0.0002,
    )
    names = ("Low", "LowMid", "HiMid", "Air")
    thr_inits = (-18.0, -18.0, -20.0, -24.0)
    ballistics = ((25.0, 40.0), (20.0, 55.0), (12.0, 45.0), (8.0, 35.0))
    thrs = [
        g.param(
            f"down_thr_{i}",
            f"{names[i]} Down Thresh (dB)",
            -28.0,
            -6.0,
            -6.0,
            step=0.5,
            torch_init=thr_inits[i],
        )
        for i in range(4)
    ]
    rats = [
        g.param(
            f"down_ratio_{i}", f"{names[i]} Down Ratio", 1.0, 4.0, 1.0, step=0.05, torch_init=1.3
        )
        for i in range(4)
    ]
    ups = [
        g.param(f"up_amt_{i}", f"{names[i]} Upward Amt", 0.0, 0.45, 0.0, step=0.01)
        for i in range(4)
    ]
    wet_pct = g.param("wet_mix_pct", "Wet Mix (%)", 0.0, 100.0, 0.0, step=0.5)
    wet_mix = g.derive("wet_mix", wet_pct * 0.01)
    slps = [g.derive(f"slp_{i}", p_one_minus_inv(rats[i])) for i in range(4)]
    g.bypass_when(
        "d_wet_mix < 0.0001 || (d_slp_0 < 0.0001 && d_slp_1 < 0.0001 && d_slp_2 < 0.0001 && d_slp_3 < 0.0001 "
        "&& p_up_amt_0 < 0.0001 && p_up_amt_1 < 0.0001 && p_up_amt_2 < 0.0001 && p_up_amt_3 < 0.0001)"
    )

    bands = g.lr4_split(g.input(), (120.0, 600.0, 3200.0), name="xo")
    proc_bands = []
    for i, b_sig in enumerate(bands):
        att_ms, rel_ms = ballistics[i]
        env = g.env_follower(
            b_sig,
            mode="power",
            hop=32,
            att_ms=att_ms,
            rel_ms=rel_ms,
            link_expr=1.0,
            smooth_alpha=0.125,
            name=f"det{i}",
        )
        gain = g.gain_curve(
            env,
            curve="mb_down_up",
            attrs={
                "thr_db": thrs[i],
                "slope": slps[i],
                "up_amt": ups[i],
                "wet_mix": wet_mix,
                "max_gr_db": 4.5,
                "max_up_db": 3.0,
            },
            name=f"mb{i}",
        )
        proc_bands.append(g.mod_gain(b_sig, gain, name=f"bg{i}"))
    return g.build(g.parallel_sum(proc_bands, (1.0, 1.0, 1.0, 1.0), name="sum"))


@register_plugin(
    "rear_parallel_bus",
    domain="dynamics",
    summary="Dual-mono unlinked parallel rear-bus FET compressor + even-order warmth (pdc=0).",
)
def build_rear_parallel_bus() -> DspGraph:
    """Dual-mono unlinked parallel rear-bus FET compressor + even-order warmth (`pdc=0`)."""
    g = GraphBuilder(
        "rear_parallel_bus",
        desc="AlchemistGen Dual-Mono Unlinked Parallel Compressor (Rear Bus)",
        comments=("Dual-mono unlinked parallel FET compressor with blk32 AR and warmth (pdc=0).",),
        category="bus",
        u_eps=0.001,
    )
    sc_hpf = g.param("sc_hpf_hz", "Wet HPF (Hz)", 20.0, 250.0, 90.0, step=5.0)
    thr_db = g.param("thresh_db", "Threshold (dB)", -45.0, -6.0, -24.0, step=0.5)
    ratio = g.param("ratio", "Ratio (:1)", 1.5, 12.0, 4.0, step=0.5)
    att_ms = g.param("att_ms", "Attack (ms)", 0.5, 30.0, 4.0, step=0.5)
    rel_ms = g.param("rel_ms", "Release (ms)", 20.0, 250.0, 65.0, step=5.0)
    sat_pct = g.param("sat_pct", "FET Transformer Warmth (%)", 0.0, 40.0, 12.0, step=1.0)
    wet_db = g.param(
        "wet_db", "Parallel Wet Level (dB)", -60.0, 0.0, -11.0, step=0.5, torch_init=-18.0
    )
    dry_db = g.param("dry_trim_db", "Dry Level Trim (dB)", -6.0, 6.0, 0.0, step=0.1)

    slope = g.derive("slope", p_one_minus_inv(ratio))
    warm_k = g.derive("warm_k", (sat_pct * 0.01) * 0.28)
    auto_mk = g.derive("auto_mk_db", p_max(0.0, (-thr_db - 12.0) * slope * 0.55))
    wet_g = g.derive("wet_g", p_cond_lt(wet_db, -59.499, 0.0, p_db_to_lin(wet_db + auto_mk)))
    dry_g = g.derive("dry_g", p_db_to_lin(dry_db))
    dc_blend = g.derive("dc_blend", p_clamp((warm_k - 0.0005) * (1.0 / 0.005), 0.0, 1.0))
    g.bypass_when("d_wet_g <= 0.00001", "abs(p_dry_trim_db) < 0.0001")

    x = g.input()
    w = g.svf(x, "hp2", sc_hpf, impl="bq", name="wet_hp")
    env = g.env_follower(
        w, mode="abs", hop=32, att_ms=att_ms, rel_ms=rel_ms, link_expr=0.0, name="det"
    )
    gr_g = g.gain_curve(
        env,
        curve="soft_knee_comp",
        attrs={
            "thr_db": thr_db,
            "slope": slope,
            "max_gr_db": 24.0,
            "knee_db": 4.0,
            "input_domain": "amp",
        },
        name="fet_gc",
    )
    wc = g.mod_gain(w, gr_g, name="comp")
    ws = g.waveshaper(wc, "fet_warm", attrs={"k": warm_k}, name="warm")
    wd = g.dc_block(ws, fc_hz=22.0, blend=dc_blend, name="dc")
    return g.build(g.parallel_sum((x, wd), (dry_g, wet_g), name="mix"))


@register_plugin(
    "shell_authority_bus",
    domain="dynamics",
    summary="Drum shell authority bus: attack snap + mud carve + parallel FET glue + room bloom.",
)
def build_shell_authority_bus() -> DspGraph:
    """Drum shell authority bus: attack snap + mud carve + parallel FET glue + room bloom."""
    b = GraphBuilder(
        "shell_authority_bus",
        desc="Alchemist Drum Shell Authority Bus (Attack-Preserved Parallel 2nd/3rd Glue + Mud Carve + Room Bloom)",
        category="bus",
    )
    in_db = b.param("in_trim_db", "Input Trim (dB)", -12.0, 6.0, 0.0, step=0.1)
    att_db = b.param("attack_snap_db", "Attack Snap 160/2.4k (dB)", 0.0, 3.5, 1.2, step=0.1)
    mud_fc = b.param("mud_freq_hz", "Mud Carve Freq (Hz)", 300.0, 700.0, 450.0, step=10.0)
    mud_db = b.param("mud_cut_db", "Mud Carve Gain (dB)", -4.0, 1.0, -1.2, step=0.1)
    thr_db = b.param("glue_thresh_db", "Parallel Glue Thresh (dB)", -42.0, -12.0, -27.0, step=0.5)
    drv = b.param("harm_drive", "2nd/3rd Harmonic Drive", 1.0, 3.0, 1.55, step=0.05)
    body_db = b.param("body_190_db", "190Hz Dynamic Shell Body (dB)", 0.0, 4.5, 2.0, step=0.1)
    room_pct = b.param("room_bloom_pct", "Decorrelated Room Bloom (%)", 0.0, 35.0, 10.0, step=0.5)
    par_db = b.param("par_blend_db", "Parallel Shell Blend (dB)", -60.0, 0.0, -12.5, step=0.5)
    s_hi_db = b.param("side_hi_trim_db", "Dry >5.5kHz Side Trim (dB)", -4.0, 0.0, -0.6, step=0.1)
    q_db = b.param(
        "quiet_guard_db", "Quiet Guard Gate (dBFS)", -60.0, -15.0, -34.0, step=1.0, learnable=False
    )
    out_db = b.param("out_trim_db", "Output Trim (dB)", -6.0, 6.0, 0.0, step=0.1)

    in_g = b.derive("in_gain", p_db_to_lin(in_db))
    out_g = b.derive("out_gain", p_db_to_lin(out_db))
    wet_lin = b.derive("wet_lin", p_cond_gt(par_db, -59.5, p_db_to_lin(par_db), 0.0))
    auto_mk = b.derive("auto_mk_db", p_max(0.0, (-thr_db - 14.0) * (0.875 * 0.56)))
    body_max = b.derive("body_max", p_db_to_lin(body_db) - 1.0)
    room_g = b.derive("room_g", room_pct * 0.011)

    x0 = b.gain(b.input("stereo"), in_g, name="x_in")
    q_rms = b.env_follower(
        x0, mode="power", hop=32, att_ms=100.0, rel_ms=280.0, init_val=1e-10, name="q_rms"
    )
    q_tgt = b.gain_curve(q_rms, curve="smoothstep_db", attrs={"lo_db": q_db, "hi_db": q_db + 6.0})
    q_bl = b.env_follower(
        q_tgt, mode="passthrough", hop=32, att_ms=50.0, rel_ms=50.0, init_val=0.0, name="q_bl"
    )
    rm_gate = b.gain_curve(
        q_rms, curve="smoothstep_db", attrs={"lo_db": -26.0, "hi_db": -20.0}, name="rm_gate"
    )

    dm, ds = b.split_ch(b.to_ms(x0))
    dry = b.from_ms(
        b.merge_ch(dm, b.svf(ds, "hs", 5500.0, q=INV_SQRT2, gain_db=s_hi_db), channels="ms")
    )
    dry = b.dyn_bell(dry, q_bl, fc_hz=mud_fc, q=1.0, impl="zdf", scale=mud_db, name="mud_bell")

    sc_a = b.svf(b.svf(x0, "hp2", 250.0, impl="bq"), "lp2", 7500.0, impl="bq", name="sc_att")
    af = b.env_follower(
        sc_a, mode="max_abs", hop=16, att_ms=0.5, rel_ms=5.0, pool="max", init_val=1e-6
    )
    as_ = b.env_follower(
        sc_a, mode="max_abs", hop=16, att_ms=28.0, rel_ms=120.0, pool="max", init_val=1e-6
    )
    on_db = b.ratio_curve(
        af,
        as_,
        curve="onset_db",
        attrs={"thr_db": 1.8, "slope": 0.70, "max_db": att_db, "input_domain": "amp"},
    )
    att_t = b.ratio_curve(on_db, q_bl, curve="mul")
    att_g = b.env_follower(
        att_t, mode="passthrough", hop=16, att_ms=0.3, rel_ms=7.0, init_val=0.0, name="att_g"
    )
    dry = b.dyn_bell(dry, att_g, fc_hz=160.0, q=0.75, impl="zdf", scale=0.72, name="att_lo")
    dry = b.dyn_bell(dry, att_g, fc_hz=2400.0, q=0.65, impl="zdf", scale=1.0, name="att_hi")

    w = b.svf(
        b.svf(
            b.svf(b.svf(x0, "hp2", 140.0, impl="bq"), "hp2", 140.0, impl="bq"),
            "lp2",
            4000.0,
            impl="bq",
        ),
        "lp2",
        4000.0,
        impl="bq",
        name="sh_bp",
    )
    wm, ws = b.split_ch(b.to_ms(w))
    w = b.from_ms(b.merge_ch(wm, b.gain(ws, 0.60), channels="ms"))
    cr_pk = b.env_follower(
        w, mode="max_abs", hop=16, att_ms=1.0, rel_ms=25.0, pool="max", init_val=0.0
    )
    cr_rms = b.env_follower(
        w, mode="max_abs", hop=16, att_ms=55.0, rel_ms=55.0, pool="avg", init_val=1e-6
    )
    cr_sq = b.ratio_curve(cr_rms, cr_rms, curve="mul")
    sp_f = b.ratio_curve(cr_pk, cr_sq, curve="crest_spike", name="sp_frac")
    ge = b.env_follower(
        w,
        mode="max_abs",
        hop=16,
        att_ms=0.6,
        rel_ms=75.0,
        rel_fast_ms=26.0,
        rel_mod_sig=sp_f,
        pool="max",
        init_val=0.0,
        name="glue_env",
    )
    gg = b.gain_curve(
        ge,
        curve="soft_knee_comp",
        attrs={
            "input_domain": "amp",
            "thr_db": thr_db,
            "slope": 0.875,
            "max_gr_db": 40.0,
            "knee_db": 3.0,
            "makeup_db": auto_mk,
        },
        name="glue_g",
    )
    w = b.mod_gain(w, gg)
    w = b.dc_block(b.waveshaper(w, "asym_fet_triode", attrs={"drive": drv}, name="sat"), 22.0)

    bd_f = b.env_follower(
        w, mode="max_abs", hop=16, att_ms=1.0, rel_ms=15.0, pool="max", init_val=1e-4
    )
    bd_s = b.env_follower(
        w, mode="max_abs", hop=16, att_ms=45.0, rel_ms=45.0, pool="max", init_val=1e-4
    )
    bd_tr = b.ratio_curve(bd_f, bd_s, curve="trig_ratio", attrs={"offset": -1.50, "scale": 0.85})
    bd_e = b.env_follower(bd_tr, mode="passthrough", hop=16, att_ms=0.1, rel_ms=45.0, init_val=0.0)
    w_res = b.mod_gain(b.gain(b.svf(w, "bp", 190.0, q=3.0, impl="bq"), body_max), bd_e)
    w = b.parallel_sum((w, w_res), (1.0, 1.0))

    rm = b.hadamard_fdn(
        w,
        room_g,
        gate_sig=rm_gate,
        rt60=0.28,
        damp_hz=3600.0,
        hp_hz=220.0,
        side_hp_hz=250.0,
        width=0.70,
        name="room",
    )
    w_all = b.parallel_sum((w, rm), (1.0, 1.0))
    par_g = b.gain(q_bl, wet_lin, name="par_g")
    out = b.gain(b.parallel_sum((dry, b.mod_gain(w_all, par_g)), (1.0, 1.0)), out_g)
    return b.build(out)


@register_plugin(
    "stomp_comp",
    domain="dynamics",
    summary="Stereo-linked peak-sensing stomp compressor with analog buffer EQ and linear-gain AR smoothing (pdc=0).",
)
def build_stomp_comp() -> DspGraph:
    """Stereo-linked feedback linear-gain stompbox compressor (`pdc=0`).

    Uses a 300 Hz high-passed stereo mean-abs sidechain driving a sample-exact
    feedback VCA (`-8.0 dB` threshold, 1570 Hz 1-pole gain smoother) followed by
    a continuous-time 70 Hz / 12 kHz analog output buffer filter.
    """
    b = GraphBuilder(
        "stomp_comp",
        desc="AlchemistGen Stomp Compressor (Feedback Linear-Gain VCA + Analog Buffer)",
        comments=(
            "Stereo-linked feedback linear-gain stomp compressor with analog buffer EQ (pdc=0).",
            "Sample-exact feedback VCA with 300 Hz sidechain HPF and 1570 Hz gain smoother.",
        ),
        category="dynamics",
        u_eps=0.001,
    )
    sus_db = b.param("sustain_db", "Sustain (dB)", 0.0, 36.0, 10.0, step=0.1)
    rel_ms = b.param("release_ms", "Release (ms)", 100.0, 2500.0, 250.0, step=5.0)
    lvl_db = b.param("level_db", "Level (dB)", -24.0, 6.0, 0.0, step=0.1)
    att_ms = b.param("attack_ms", "Attack (ms)", 0.5, 30.0, 2.0, step=0.05)

    pre_g = b.derive("pre_g", p_db_to_lin(p_clamp(sus_db, 0.0, 36.0)))
    post_g = b.derive("post_g", p_db_to_lin(p_min(lvl_db, 6.0)))
    rel_eff = b.derive("rel_eff", p_max(rel_ms, 100.0))

    x = b.input("stereo")
    w_det = 2.0 * math.pi * 300.0
    x_det = b.analog_biquad(
        x,
        bs2=0.0,
        bs1=1.0,
        bs0=0.0,
        as2=0.0,
        as1=1.0,
        as0=w_det,
        name="det_hp",
    )
    # 10 kOhm x 10 nF RC control-voltage smoother (~1.59 kHz).
    det_lpf_hz = 1.0 / (2.0 * math.pi * 10_000.0 * 10e-9)
    vca = b.feedback_vca(
        x,
        x_det,
        pre_g=pre_g,
        att_ms=att_ms,
        rel_ms=rel_eff,
        thr=10.0 ** (-8.0 / 20.0),
        lpf_hz=det_lpf_hz,
        name="fb_vca",
    )
    w_hp = 2.0 * math.pi * 70.0
    w_lp = 2.0 * math.pi * 12000.0
    xf = b.analog_biquad(
        vca,
        bs2=0.0,
        bs1=w_lp,
        bs0=0.0,
        as2=1.0,
        as1=w_hp + w_lp,
        as0=w_hp * w_lp,
        name="buf_eq",
    )
    return b.build(b.gain(xf, post_g, name="out_lvl"))


@register_plugin(
    "stomp_gate",
    domain="dynamics",
    summary="Stereo-linked dual-threshold downward expander and noise gate pedal with smooth AR gain (pdc=0).",
)
def build_stomp_gate() -> DspGraph:
    """Dual-threshold downward expander and hard noise gate stompbox (`pdc=0`)."""
    b = GraphBuilder(
        "stomp_gate",
        desc="AlchemistGen Stomp Expander/Gate (Dual-Threshold Downward Expander + Hard Gate)",
        comments=(
            "Stereo-linked peak-sensing dual-threshold downward expander + hard noise gate (pdc=0).",
            "Expands smoothly with (level / exp_thr)^ratio below exp_thr and mutes below gate_thr.",
        ),
        category="dynamics",
        u_eps=0.001,
    )
    gate_thr = b.param("gate_thresh_db", "Gate Threshold (dB)", -80.0, 0.0, -60.0, step=0.5)
    exp_thr = b.param("exp_thresh_db", "Expander Threshold (dB)", -80.0, 0.0, -48.0, step=0.5)
    ratio = b.param("ratio", "Expander Ratio", 0.1, 1.0, 0.5, step=0.01)
    rel_ms = b.param("release_ms", "Release (ms)", 40.0, 3000.0, 600.0, step=5.0)

    # Match 10^(-2/(T*sr)) -> tau = T / ln(100)
    rel_tau = b.derive("rel_tau", p_max(rel_ms, 40.0) / math.log(100.0))

    x = b.input("stereo")
    pk = b.env_follower(
        x,
        mode="max_abs",
        hop=1,
        att_ms=0.05,
        rel_ms=18.0,
        init_val=0.0,
        name="pk_det",
    )
    g_tgt = b.gain_curve(
        pk,
        curve="exp_gate",
        attrs={
            "input_domain": "amp",
            "exp_thr_db": exp_thr,
            "gate_thr_db": gate_thr,
            "ratio": ratio,
        },
        name="gate_gc",
    )
    g_sm = b.env_follower(
        g_tgt,
        mode="passthrough",
        hop=1,
        att_ms=0.22,
        rel_ms=rel_tau,
        direction=1,
        init_val=1.0,
        name="gain_ar",
    )
    return b.build(b.mod_gain(x, g_sm, name="vca"))
