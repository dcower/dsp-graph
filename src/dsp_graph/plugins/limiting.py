"""True-peak limiting Alchemist plugins (`adaptive_dual_limiter`)."""

from __future__ import annotations

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import p_cond_lt, p_db_to_lin
from dsp_graph.core.registry import register_plugin


@register_plugin(
    "adaptive_dual_limiter",
    domain="limiting",
    summary="Dual-stage Opto + 4x HIIR sub-shave/clip + 24-sample lookahead adaptive limiter (pdc=29).",
)
def build_adaptive_dual_limiter() -> DspGraph:
    """Dual-stage Opto + 4x HIIR sub-shave/clip + 24-sample lookahead adaptive limiter."""
    b = GraphBuilder(
        "adaptive_dual_limiter",
        desc="Alchemist Zero-Kick-Pump Dual-Stage Adaptive Lookahead True-Peak Limiter (Clip-Before-Limit)",
        category="master",
        comments=(
            "Generated via OversampleTPClip + LookaheadPeakPool + DualReleaseEnv + RaisedCosineSmooth.",
        ),
    )
    drv_db = b.param(
        "input_drive_db", "Input Drive (dB)", -6.0, 12.0, 0.0, step=0.1, torch_init=2.0
    )
    opto_cap = b.param("opto_gr_cap_db", "Stage 1 Opto GR Cap (dB)", 0.0, 2.5, 1.0, step=0.1)
    sub_shave = b.param("sub_shave_db", "Sub Micro-Shave (dB)", 0.0, 2.0, 1.0, step=0.1)
    rel_tr = b.param("trans_rel_ms", "ADL Transient Release (ms)", 5.0, 25.0, 8.5, step=0.5)
    rel_su = b.param("sust_rel_ms", "ADL Sustain Release (ms)", 60.0, 220.0, 115.0, step=5.0)
    ch_link_p = b.param("chan_link_pct", "Channel Link (%)", 50.0, 100.0, 75.0, step=1.0)
    tp_db = b.param("tp_ceiling_db", "True-Peak Ceiling (dBTP)", -2.5, -0.3, -1.35, step=0.05)
    wet_pct = b.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 100.0, step=1.0)
    bb_clip = b.param(
        "bb_clip_amt",
        "Stage 2A Clip-Before-Limit Blend (0=Pure Lim, 1=Clip)",
        0.0,
        1.0,
        1.0,
        step=0.01,
    )
    ms_link_p = b.param("ms_link_pct", "M/S Dynamic Link (%)", 55.0, 100.0, 100.0, step=1.0)

    in_drv = b.derive("in_drive", p_db_to_lin(drv_db))
    opto_min = b.derive("opto_min_gr", p_db_to_lin(-opto_cap))
    tp_ceil = b.derive("tp_ceil", p_db_to_lin(tp_db))
    lim_ceil = b.derive("lim_ceil", tp_ceil * 0.925)
    opto_thr = b.derive("opto_thr", tp_ceil * 0.28)
    ch_link = b.derive("ch_link", ch_link_p * 0.01)
    ms_link = b.derive("ms_link", ms_link_p * 0.01)
    wet = b.derive("wet", wet_pct * 0.01)
    ms_on = b.derive("ms_on", p_cond_lt(ms_link, 0.999, 1.0, 0.0))
    b.bypass_when("d_wet <= 0.00001")

    x = b.input("stereo")
    dry_la = b.delay_samples(x, 24, name="la_dry")
    xd = b.gain(x, in_drv, name="in_drv_g")

    sc_hp = b.svf(b.mono_mix(xd), "hp2", 250.0, impl="bq", name="opto_hp")
    sc_rms2 = b.env_follower(
        sc_hp, mode="power", hop=64, att_ms=150.0, rel_ms=150.0, init_val=0.0, name="sc_rms2"
    )
    tgt_op = b.gain_curve(
        sc_rms2, curve="opto_macro_gr", attrs={"thr": opto_thr, "min_gr": opto_min}, name="opto_tgt"
    )
    op_f = b.env_follower(
        tgt_op,
        mode="passthrough",
        hop=64,
        att_ms=80.0,
        rel_ms=350.0,
        pool="min",
        direction=-1,
        init_val=1.0,
        name="op_f",
    )
    op_s = b.env_follower(
        tgt_op,
        mode="passthrough",
        hop=64,
        att_ms=80.0,
        rel_ms=800.0,
        pool="min",
        direction=-1,
        init_val=1.0,
        name="op_s",
    )
    op_eff = b.parallel_sum((op_f, op_s), (0.65, 0.35), name="op_eff")
    x1 = b.mod_gain(xd, op_eff, name="x_opto")
    x_st1 = b.select(p_cond_lt(opto_cap, 0.0101, 0.0, 1.0), x1, xd, name="st1_sel")

    y_shv, tp_lr, tp_ms, sub_pk = b.oversample_tp_clip(
        x_st1,
        factor=4,
        sub_fc_hz=130.0,
        sub_shave_db=sub_shave,
        bb_clip_amt=bb_clip,
        lim_ceil=lim_ceil,
        name="os4",
    )
    tp_max = b.gain_curve(tp_lr, curve="max_ch", out_channels="ctrl_mono", name="tp_max")

    pk4 = b.env_follower(
        tp_max,
        mode="passthrough",
        hop=32,
        att_ms=0.05,
        rel_ms=4.0,
        pool="max",
        init_val=0.0,
        name="pk4",
    )
    r150 = b.env_follower(
        y_shv, mode="power", hop=32, att_ms=150.0, rel_ms=150.0, init_val=0.0, name="r150"
    )
    u_crest = b.ratio_curve(pk4, r150, curve="adl_u_crest", name="u_cr")
    gamma = b.ratio_curve(sub_pk, tp_max, curve="adl_gamma_sub", name="gam")
    sub_r_sm = b.env_follower(
        gamma,
        mode="passthrough",
        hop=32,
        att_ms=2.0,
        rel_ms=20.0,
        pool="max",
        init_val=0.0,
        name="subr",
    )
    beta_tr = b.ratio_curve(u_crest, sub_r_sm, curve="adl_beta_blend", name="beta_tr")

    det = b.gain_curve(
        tp_lr,
        curve="adl_det_link",
        env_sig2=tp_ms,
        attrs={"ch_link": ch_link, "ms_link": ms_link},
        out_channels="ctrl_stereo",
        name="det",
    )
    win_pk = b.lookahead_peak_pool(det, la_len=24, name="wpk")
    tgt_gr = b.gain_curve(win_pk, curve="inv_ceil_gr", attrs={"ceil": lim_ceil}, name="tgr")
    raw_gr = b.dual_release_env(
        tgt_gr,
        beta_tr,
        att_ms=0.25,
        rel_trans_ms=rel_tr,
        rel_sus_ms=rel_su,
        rel_slow_ms=160.0,
        max_slow_w=0.20,
        name="drel",
    )
    eff_gr = b.raised_cosine_smooth(
        raw_gr, sm_len=12, blend_raw=bb_clip, init_val=1.0, name="rc_sm"
    )

    y_la = b.delay_samples(y_shv, 24, name="la_y")
    pre_lr = b.mod_gain(y_la, eff_gr, name="pre_lr")
    pre_ms = b.from_ms(b.mod_gain(b.to_ms(y_la, name="la_ms"), eff_gr, name="ms_g"), name="pre_ms")
    pre_out = b.select(ms_on, pre_ms, pre_lr, name="pre_sel")
    lim_out = b.waveshaper(
        pre_out, "soft_knee_clip", attrs={"ceil": lim_ceil, "knee_ratio": 0.96}, name="isp_guard"
    )
    return b.build(b.wet_dry(dry_la, lim_out, wet, name="wet_mix"))
