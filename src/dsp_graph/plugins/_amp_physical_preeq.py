"""Physical Koren 12AX7 + E24 RC pre-EQ 2-stage tube amplifier head builder."""

from __future__ import annotations

from dataclasses import dataclass

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph, Signal
from dsp_graph.core.params import p_clamp, p_cond_lt, p_db_to_lin, p_pow
from dsp_graph.plugins._amp_physical import (
    TriodeStageSpec,
    _add_cathode_shelf,
    _add_rc_filter,
    _add_triode,
    _apply_presence_rc,
)
from dsp_graph.plugins._analog_helpers import (
    INV_SQRT2,
    add_bright_cap_drive,
    log_pot_taper,
    log_pot_taper_scalar,
    tone_pot,
)


@dataclass(frozen=True)
class PhysicalPreEqAmpSpec:
    """Physical pre-EQ 2-stage tube amplifier head specification."""

    name: str
    desc: str
    comment: str
    default_drive: float
    os_factor: int
    # Input coupling & optional Miller LPF (Ohms, Farads)
    in_hp_r: float
    in_hp_c: float
    in_lp_r: float | None
    in_lp_c: float | None
    # Pre-distortion passive 3rd-order FMV tone stack
    r1: float
    r2: float
    r3: float
    r4: float
    c1: float
    c2: float
    c3: float
    # Drive network feeding stage 1 ("bright_cap" or "rc_shelf")
    bright_drive_network: str
    g1_lo: float
    # Two cascaded Koren 12AX7 common-cathode stages
    st1: TriodeStageSpec
    st2: TriodeStageSpec
    # Interstage and post-preamp RC networks
    hp1_r: float
    hp1_c: float
    lp1_r: float | None
    lp1_c: float | None
    hp2_r: float
    hp2_c: float
    lp2_r: float | None
    lp2_c: float | None
    # Presence, power stage, and body shelf
    pres_r_ohm: float
    pres_c_f: float
    pres_q: float
    pres_db: float
    pres_exp: float
    post_scale: float
    pa_ceil: float
    vol_exp: float
    # Optional drive network parameters
    g0_lo: float = 0.0
    br_hi: float = 0.0
    br_r_ohm: float = 10_000.0
    br_c_f: float = 1.0e-8
    drv_exp: float = 1.0
    drv_pot_ohm: float = 1.0e6
    drv_r_ser: float = 100_000.0
    drv_c_br: float = 1.2e-10
    # Tone-stack and control tapers
    pb: float = 1.0
    pm: float = 1.0
    pt: float = 1.0
    bass_log_ratio: float = 0.0
    mid_log_ratio: float = 0.0
    treble_log_ratio: float = 0.0
    drive_log_ratio: float = 0.0
    vol_log_ratio: float = 0.0
    # Optional cathode-bypass / body shelf
    cath_r_ohm: float | None = None
    cath_c_f: float | None = None
    cath_rp_ohm: float = 100_000.0
    ls_hz: float | None = None
    ls_q: float = INV_SQRT2
    ls_db: float = 0.0
    # Optional hardware switches
    has_bright_switch: bool = False
    bright_off_db: float = -1.0
    bright_hz: float = 5000.0
    has_deep_switch: bool = False
    deep_off_db: float = -5.6
    deep_hz: float = 340.0


def build_physical_preeq_amp(sp: PhysicalPreEqAmpSpec) -> DspGraph:
    """Build a pre-EQ FMV + 2x/4x HIIR OS 2-stage Koren 12AX7 + E24 RC tube amplifier head."""
    pdc_n = 4 if sp.os_factor == 2 else 5
    g = GraphBuilder(
        sp.name,
        desc=sp.desc,
        comments=(
            sp.comment,
            "Pre-distortion passive FMV tone stack feeding a bright-cap drive pot,",
            f"{sp.os_factor}x HIIR OS Koren 12AX7 2-stage preamp, presence, and PA (pdc={pdc_n}).",
        ),
        category="track",
        u_eps=0.0005,
    )
    drive = g.param("drive", "Drive", 0.0, 10.0, sp.default_drive, step=0.05)
    bass = g.param("bass", "Bass", 0.0, 10.0, 5.0, step=0.05)
    mid = g.param("mid", "Mid", 0.0, 10.0, 5.0, step=0.05)
    treble = g.param("treble", "Treble", 0.0, 10.0, 6.0, step=0.05)
    presence = g.param("presence", "Presence", 0.0, 10.0, 5.0, step=0.05)
    volume = g.param("volume", "Volume", 0.0, 10.0, 7.0, step=0.05)
    level_db = g.param("level_db", "Output Level (dB)", -12.0, 12.0, 0.0, step=0.1)
    bright = (
        g.param(
            "bright",
            "Bright Switch",
            0.0,
            1.0,
            1.0,
            step=1.0,
            learnable=False,
            enum_labels=("Off", "On"),
        )
        if sp.has_bright_switch
        else None
    )
    deep = (
        g.param(
            "deep",
            "Deep Switch",
            0.0,
            1.0,
            1.0,
            step=1.0,
            learnable=False,
            enum_labels=("Off", "On"),
        )
        if sp.has_deep_switch
        else None
    )

    b_pot = tone_pot(g, "b_pot", bass, sp.pb, sp.bass_log_ratio)
    m_pot = tone_pot(g, "m_pot", mid, sp.pm, sp.mid_log_ratio)
    t_pot = tone_pot(g, "t_pot", treble, sp.pt, sp.treble_log_ratio)
    pr_n = g.derive("pr_n", p_clamp(presence * 0.1, 1e-4, 1.0))
    pres_db = g.derive("pres_db", sp.pres_db * p_pow(pr_n, sp.pres_exp))
    if sp.vol_log_ratio > 1.0:
        v_u = g.derive("v_u", p_clamp(volume * 0.1, 0.0, 1.0))
        v_ref = log_pot_taper_scalar(0.7, sp.vol_log_ratio, floor=0.06)
        v_gain = g.derive("v_gain", log_pot_taper(v_u, sp.vol_log_ratio, floor=0.06) / v_ref)
    else:
        v_n = g.derive("v_n", p_clamp(volume / 7.0, 0.05, 2.0))
        v_gain = g.derive("v_gain", p_pow(v_n, sp.vol_exp))
    out_gain = g.derive("out_gain", v_gain * p_db_to_lin(level_db))

    h0 = _add_rc_filter(g, g.input(), sp.in_hp_r, sp.in_hp_c, sp.in_lp_r, sp.in_lp_c, "in_bp")
    ts = g.tone_stack(
        h0,
        bass=b_pot,
        mid=m_pot,
        treble=t_pot,
        r1=sp.r1,
        r2=sp.r2,
        r3=sp.r3,
        r4=sp.r4,
        c1=sp.c1,
        c2=sp.c2,
        c3=sp.c3,
        name="tonestack",
    )
    if sp.bright_drive_network == "bright_cap":
        drive_pot = g.derive("drive_pot", log_pot_taper(drive * 0.1, max(sp.drive_log_ratio, 15.0)))
        pre_in = add_bright_cap_drive(
            g,
            ts,
            drive_pot,
            pot_ohm=sp.drv_pot_ohm,
            series_r_ohm=sp.drv_r_ser,
            bright_cap_f=sp.drv_c_br,
            gain_scale=sp.g1_lo,
            eps=1e-6,
            prefix="drv",
            name="drv_br",
        )
    else:
        d_n = g.derive("d_n", p_clamp(drive * 0.1, 1e-4, 1.0))
        g_lo = g.derive("g_lo", sp.g0_lo + sp.g1_lo * p_pow(d_n, sp.drv_exp))
        g_hi = g.derive("g_hi", g_lo + sp.br_hi)
        w_br = 1.0 / (sp.br_r_ohm * sp.br_c_f)
        pre_in = g.analog_biquad(
            ts,
            bs2=0.0,
            bs1=g_hi,
            bs0=g.derive("br_bs0", g_lo * w_br),
            as2=0.0,
            as1=1.0,
            as0=w_br,
            name="drv_br",
        )

    def _preamp_sub(sb: GraphBuilder, s_in: Signal) -> Signal:
        s1 = _add_triode(sb, s_in, sp.st1, "st1")
        s1_f = _add_rc_filter(sb, s1, sp.hp1_r, sp.hp1_c, sp.lp1_r, sp.lp1_c, "st1_bp")
        s2 = _add_triode(sb, s1_f, sp.st2, "st2")
        return _add_rc_filter(sb, s2, sp.hp2_r, sp.hp2_c, sp.lp2_r, sp.lp2_c, "st2_bp")

    pre = g.oversample(pre_in, factor=sp.os_factor, sub_fn=_preamp_sub, name=f"os{sp.os_factor}")
    pres = _apply_presence_rc(g, pre, sp.pres_r_ohm, sp.pres_c_f, pres_db, sp.pres_q)
    pa_out = g.waveshaper(
        g.gain(pres, sp.post_scale, name="pa_vol"),
        "fast_tanh",
        attrs={"drive": 1.0 / sp.pa_ceil},
        name="pa_clip",
    )
    warm = _add_cathode_shelf(
        g,
        pa_out,
        sp.cath_r_ohm,
        sp.cath_c_f,
        sp.cath_rp_ohm,
        sp.ls_hz,
        sp.ls_q,
        sp.ls_db,
    )
    if bright is not None:
        br_db = g.derive("br_db", p_cond_lt(bright, 0.5, sp.bright_off_db, 0.0))
        warm = g.svf(warm, "hs", sp.bright_hz, q=0.65, gain_db=br_db, impl="bq", name="sw_brt")
    if deep is not None:
        dp_db = g.derive("dp_db", p_cond_lt(deep, 0.5, sp.deep_off_db, 0.0))
        warm = g.svf(warm, "ls", sp.deep_hz, q=0.55, gain_db=dp_db, impl="bq", name="sw_dp")
    return g.build(g.gain(warm, out_gain, name="out_lvl"))
