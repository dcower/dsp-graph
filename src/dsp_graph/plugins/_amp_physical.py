"""Physical Koren 12AX7 + E24 RC tube amplifier head builders.

All coupling filters, Miller rolloffs, bright-cap drive dividers, and passive FMV
tone stacks are parameterized in physical Ohms, Farads, and Volts. Each tube stage
compiles to a Koren 12AX7 ``TriodeStage`` with exact DC-centered load-line lookup.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph, Signal
from dsp_graph.core.params import Val, p_clamp, p_cond_lt, p_db_to_lin, p_pow
from dsp_graph.plugins._analog_helpers import (
    cathode_bypass_shelf_coeffs,
    exp_taper,
    log_pot_taper,
    log_pot_taper_scalar,
    rc_bandpass_coeffs,
    rc_highpass_coeffs,
    rc_lowpass_coeffs,
    tone_pot,
)

_TWO_PI = 2.0 * math.pi

# Bridged-T bright-cap drive divider component values (E24 standard parts).
_BR_POT_OHM = 250_000.0
_BR_BRIGHT_CAP_F = 1.0e-9
_BR_LOAD_OHM = 2.2e6
_BR_SHUNT_R1_OHM = 220_000.0
_BR_SHUNT_R2_OHM = 510_000.0
_BR_INPUT_R_OHM = 1.1e6
_BR_VINTAGE_RC: tuple[float, float] = (2.2e6, 82e-12)
_BR_MODERN_RC: tuple[float, float] = (510_000.0, 2.0e-9)


@dataclass(frozen=True)
class TriodeStageSpec:
    """Physical component values for one Koren 12AX7 common-cathode stage."""

    r_plate_ohm: float
    r_cathode_ohm: float
    v_bplus: float = 300.0
    r_stopper_ohm: float = 0.0
    r_grid_ohm: float = 1.0e6
    c_couple_f: float = 2.2e-8
    in_scale: float = 1.0
    out_scale: float = 1.0
    dc_hp_hz: float = 10.0
    cathode_bypassed: bool = True
    invert: bool = True


@dataclass(frozen=True)
class PhysicalTubeAmp3Spec:
    """Physical 3-stage post-EQ tube amplifier head specification."""

    name: str
    desc: str
    comment: str
    default_drive: float
    os_factor: int
    # Input coupling & HF Miller rolloff (Ohms, Farads)
    in_hp_r: float
    in_hp_c: float
    in_lp_r: float | None
    in_lp_c: float | None
    # Three cascaded Koren 12AX7 common-cathode stages
    st1: TriodeStageSpec
    st2: TriodeStageSpec
    st3: TriodeStageSpec
    # Bright-cap drive network between stage 1 and stage 2
    bright_drive_network: str
    g1_lo: float
    lp1_r: float | None
    lp1_c: float | None
    # Interstage and post-preamp RC coupling / Miller networks
    hp2_r: float
    hp2_c: float
    lp2_r: float | None
    lp2_c: float | None
    hp3_r: float
    hp3_c: float
    lp3_r: float | None
    lp3_c: float | None
    # Passive 3rd-order FMV tone stack (Ohms, Farads, pot tapers)
    r1: float
    r2: float
    r3: float
    r4: float
    c1: float
    c2: float
    c3: float
    # Power stage and presence network
    vol_slope: float
    pa_ceil: float
    post_scale: float
    pres_r_ohm: float
    pres_c_f: float
    pres_db: float
    # Optional drive network parameters for "rc_shelf" and "bright_cap" modes
    br_hp_r: float | None = None
    br_hp_c: float | None = None
    br_r_ohm: float = 10_000.0
    br_c_f: float = 1.0e-8
    g0_lo: float = 0.0
    br_hi: float = 0.0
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
    audio_taper_vol: bool = True
    vol_log_ratio: float = 0.0
    pres_exp: float = 1.0
    pres_bq_q: float = 0.0
    # Power stage options
    use_pa_sag: bool = True
    pa_sag_k: float = 0.6
    pa_post: float = 1.0
    pa_lp_r: float | None = None
    pa_lp_c: float | None = None
    # Optional cathode-bypass low shelf (physical RC or gentle cut biquad)
    cath_r_ohm: float | None = None
    cath_c_f: float | None = None
    cath_rp_ohm: float = 100_000.0
    cath_ls_hz: float | None = None
    cath_ls_q: float = 0.5
    cath_ls_db: float = 0.0
    # Optional hardware voicing switches
    has_bottom_switch: bool = False
    bottom_off_db: float = -1.25
    bottom_hz: float = 190.0
    has_bright_switch: bool = False
    bright_on_db: float = 0.35
    bright_hz: float = 1800.0


def _rc_filter_coeffs(
    hp_r: float, hp_c: float, lp_r: float | None, lp_c: float | None
) -> tuple[float, float, float, float, float, float]:
    if lp_r is not None and lp_c is not None:
        return rc_bandpass_coeffs(hp_r, hp_c, lp_r, lp_c)
    return rc_highpass_coeffs(hp_r, hp_c)


def _add_rc_filter(
    g: GraphBuilder,
    sig: Signal,
    hp_r: float,
    hp_c: float,
    lp_r: float | None,
    lp_c: float | None,
    name: str,
) -> Signal:
    c = _rc_filter_coeffs(hp_r, hp_c, lp_r, lp_c)
    return g.analog_biquad(
        sig, bs2=c[0], bs1=c[1], bs0=c[2], as2=c[3], as1=c[4], as0=c[5], name=name
    )


def _add_rc_lpf(
    g: GraphBuilder, sig: Signal, r_ohm: float | None, c_f: float | None, name: str
) -> Signal:
    if r_ohm is None or c_f is None:
        return sig
    c = rc_lowpass_coeffs(r_ohm, c_f)
    return g.analog_biquad(
        sig, bs2=c[0], bs1=c[1], bs0=c[2], as2=c[3], as1=c[4], as0=c[5], name=name
    )


def _add_triode(sb: GraphBuilder, sig: Signal, spec: TriodeStageSpec, name: str) -> Signal:
    return sb.triode_stage(
        sig,
        r_plate_ohm=spec.r_plate_ohm,
        r_cathode_ohm=spec.r_cathode_ohm,
        v_bplus=spec.v_bplus,
        r_stopper_ohm=spec.r_stopper_ohm,
        r_grid_ohm=spec.r_grid_ohm,
        c_couple_f=spec.c_couple_f,
        in_scale=spec.in_scale,
        out_scale=spec.out_scale,
        dc_hp_hz=spec.dc_hp_hz,
        cathode_bypassed=spec.cathode_bypassed,
        invert=spec.invert,
        name=name,
    )


def _add_cathode_shelf(
    g: GraphBuilder,
    sig: Signal,
    cath_r: float | None,
    cath_c: float | None,
    cath_rp: float,
    ls_hz: float | None,
    ls_q: float,
    ls_db: float,
) -> Signal:
    if cath_r is not None and cath_c is not None:
        c = cathode_bypass_shelf_coeffs(cath_r, cath_c, cath_rp)
        return g.analog_biquad(
            sig, bs2=0.0, bs1=c[0], bs0=c[1], as2=0.0, as1=c[2], as0=c[3], name="cath_ls"
        )
    if ls_hz is not None and abs(ls_db) > 1e-4:
        return g.svf(sig, "ls", ls_hz, q=ls_q, gain_db=ls_db, impl="bq", name="cath_ls")
    return sig


def _derive_drive_rc_coeffs(
    g: GraphBuilder, sp: PhysicalTubeAmp3Spec, drive: Val
) -> tuple[Val | float, Val | float, Val | float, Val | float, Val | float, Val | float]:
    if sp.bright_drive_network in ("vintage_rc", "modern_rc"):
        drive_pot = g.derive("drive_pot", log_pot_taper(drive * 0.1, 15.0))
        r_lo = g.derive("r_lo", drive_pot * _BR_POT_OHM)
        r_hi = g.derive("r_hi", _BR_POT_OHM - r_lo)
        r_mix, c_mix = _BR_VINTAGE_RC if sp.bright_drive_network == "vintage_rc" else _BR_MODERN_RC
        tau_mix = r_mix * c_mix
        shunt_prod = _BR_SHUNT_R1_OHM * _BR_SHUNT_R2_OHM
        inv_as0 = 1.0 / (_BR_POT_OHM * _BR_LOAD_OHM + r_mix * _BR_LOAD_OHM + shunt_prod)
        pre_g = g.derive(
            "pre_g", (sp.g1_lo * _BR_SHUNT_R2_OHM * _BR_INPUT_R_OHM * inv_as0) * drive_pot
        )
        return (
            g.derive("br_bs2", pre_g * (tau_mix * _BR_BRIGHT_CAP_F) * r_hi),
            g.derive("br_bs1", pre_g * (tau_mix + r_hi * _BR_BRIGHT_CAP_F)),
            pre_g,
            g.derive(
                "br_as2",
                (tau_mix * _BR_BRIGHT_CAP_F * inv_as0) * r_hi * (r_lo * _BR_LOAD_OHM + shunt_prod),
            ),
            g.derive(
                "br_as1",
                inv_as0
                * (
                    r_lo * r_hi * (_BR_LOAD_OHM * _BR_BRIGHT_CAP_F)
                    + r_hi
                    * (shunt_prod * _BR_BRIGHT_CAP_F + r_mix * (_BR_LOAD_OHM * _BR_BRIGHT_CAP_F))
                    + tau_mix * (_BR_POT_OHM * _BR_LOAD_OHM + shunt_prod)
                ),
            ),
            1.0,
        )
    if sp.drive_log_ratio > 1.0:
        drive_norm = g.derive("drive_norm", p_clamp(drive * 0.1, 0.0, 1.0))
        d_raw = exp_taper(drive_norm, sp.drive_log_ratio)
        drive_taper = g.derive(
            "drive_taper", d_raw if sp.drive_log_ratio >= 50.0 else d_raw * 0.98 + 0.01
        )
        gain_lo = g.derive("gain_lo", sp.g0_lo + sp.g1_lo * drive_taper)
    else:
        drive_norm = g.derive("drive_norm", p_clamp(drive * 0.1, 1e-4, 1.0))
        gain_lo = g.derive("gain_lo", sp.g0_lo + sp.g1_lo * p_pow(drive_norm, sp.drv_exp))
    gain_hi = g.derive("gain_hi", gain_lo + sp.br_hi)
    w_br = 1.0 / (sp.br_r_ohm * sp.br_c_f)
    if sp.br_hp_r is not None and sp.br_hp_c is not None:
        w_br_hp = 1.0 / (sp.br_hp_r * sp.br_hp_c)
        return (
            gain_hi,
            g.derive("br_bs1", gain_lo * w_br),
            0.0,
            1.0,
            w_br_hp + w_br,
            w_br_hp * w_br,
        )
    return (0.0, gain_hi, g.derive("br_bs0", gain_lo * w_br), 0.0, 1.0, w_br)


def _apply_presence_rc(
    g: GraphBuilder,
    sig: Signal,
    r_ohm: float,
    c_f: float,
    pres_db_val: Val,
    pres_bq_q: float,
) -> Signal:
    w_pres = 1.0 / (r_ohm * c_f)
    if pres_bq_q > 0.0:
        return g.svf(
            sig,
            "hs",
            w_pres / _TWO_PI,
            q=pres_bq_q,
            gain_db=pres_db_val,
            impl="bq",
            name="presence",
        )
    pres_lin = g.derive("pres_lin", p_db_to_lin(pres_db_val))
    return g.analog_biquad(
        sig, bs2=0.0, bs1=pres_lin, bs0=w_pres, as2=0.0, as1=1.0, as0=w_pres, name="presence"
    )


def build_physical_tube_amp_3stage(sp: PhysicalTubeAmp3Spec) -> DspGraph:
    """Build a 2x/4x HIIR OS 3-stage Koren 12AX7 + E24 RC tube amplifier head."""
    pdc_n = 4 if sp.os_factor == 2 else 5
    g = GraphBuilder(
        sp.name,
        desc=sp.desc,
        comments=(
            sp.comment,
            f"{sp.os_factor}x HIIR OS physical Koren 12AX7 3-stage preamp, E24 RC coupling,",
            f"passive FMV tone stack, presence shelf, and power stage (pdc={pdc_n}).",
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
    bottom = (
        g.param(
            "bottom",
            "Bottom Boost",
            0.0,
            1.0,
            1.0,
            step=1.0,
            learnable=False,
            enum_labels=("Off", "On"),
        )
        if sp.has_bottom_switch
        else None
    )
    bright = (
        g.param(
            "bright",
            "Bright Switch",
            0.0,
            1.0,
            0.0,
            step=1.0,
            learnable=False,
            enum_labels=("Off", "On"),
        )
        if sp.has_bright_switch
        else None
    )

    br_c = _derive_drive_rc_coeffs(g, sp, drive)
    bass_pot = tone_pot(g, "bass_pot", bass, sp.pb, sp.bass_log_ratio)
    mid_pot = tone_pot(g, "mid_pot", mid, sp.pm, sp.mid_log_ratio)
    treble_pot = tone_pot(g, "treble_pot", treble, sp.pt, sp.treble_log_ratio)

    if sp.vol_log_ratio > 1.0:
        vol_norm = g.derive("vol_norm", p_clamp(volume * 0.1, 0.0, 1.0))
        vol_ref = log_pot_taper_scalar(0.7, sp.vol_log_ratio)
        pa_gain = g.derive(
            "pa_gain", (sp.post_scale / vol_ref) * log_pot_taper(vol_norm, sp.vol_log_ratio)
        )
    elif sp.audio_taper_vol:
        vol_norm = g.derive("vol_norm", p_clamp(volume / 7.0, 0.02, 2.0))
        pa_gain = g.derive("pa_gain", sp.post_scale * p_pow(vol_norm, sp.vol_slope))
    else:
        pa_gain = g.derive("pa_gain", sp.post_scale * p_db_to_lin(sp.vol_slope * (volume - 7.0)))
    if sp.pres_exp != 1.0:
        pres_norm = g.derive("pres_norm", p_clamp(presence * 0.1, 1e-4, 1.0))
        pres_db_val = g.derive("pres_db_val", sp.pres_db * p_pow(pres_norm, sp.pres_exp))
    else:
        pres_db_val = g.derive("pres_db_val", (sp.pres_db * 0.1) * presence)
    out_gain = g.derive("out_gain", p_db_to_lin(level_db))

    def _preamp_sub(sb: GraphBuilder, s_in: Signal) -> Signal:
        h0 = _add_rc_filter(sb, s_in, sp.in_hp_r, sp.in_hp_c, sp.in_lp_r, sp.in_lp_c, "in_bp")
        s1 = _add_triode(sb, h0, sp.st1, "st1")
        d_br = sb.analog_biquad(
            s1,
            bs2=br_c[0],
            bs1=br_c[1],
            bs0=br_c[2],
            as2=br_c[3],
            as1=br_c[4],
            as0=br_c[5],
            name="drv_br",
        )
        d_lp = _add_rc_lpf(sb, d_br, sp.lp1_r, sp.lp1_c, "drv_lp")
        s2 = _add_triode(sb, d_lp, sp.st2, "st2")
        s2_f = _add_rc_filter(sb, s2, sp.hp2_r, sp.hp2_c, sp.lp2_r, sp.lp2_c, "st2_bp")
        s3 = _add_triode(sb, s2_f, sp.st3, "st3")
        return _add_rc_filter(sb, s3, sp.hp3_r, sp.hp3_c, sp.lp3_r, sp.lp3_c, "st3_bp")

    pre = g.oversample(g.input(), factor=sp.os_factor, sub_fn=_preamp_sub, name=f"os{sp.os_factor}")
    ts = g.tone_stack(
        pre,
        bass=bass_pot,
        mid=mid_pot,
        treble=treble_pot,
        r1=sp.r1,
        r2=sp.r2,
        r3=sp.r3,
        r4=sp.r4,
        c1=sp.c1,
        c2=sp.c2,
        c3=sp.c3,
        name="tonestack",
    )
    if sp.use_pa_sag:
        post = _add_cathode_shelf(
            g,
            ts,
            sp.cath_r_ohm,
            sp.cath_c_f,
            sp.cath_rp_ohm,
            sp.cath_ls_hz,
            sp.cath_ls_q,
            sp.cath_ls_db,
        )
        post = _apply_presence_rc(g, post, sp.pres_r_ohm, sp.pres_c_f, pres_db_val, sp.pres_bq_q)
        post = g.power_amp_sag(
            post,
            pre_g=pa_gain,
            sag_k=sp.pa_sag_k,
            att_ms=300.0,
            rel_ms=70.0,
            post_g=sp.pa_post,
            ceil=sp.pa_ceil,
            name="pa_sag",
        )
        post = _add_rc_lpf(g, post, sp.pa_lp_r, sp.pa_lp_c, "pa_lp")
    else:
        pa_out = g.waveshaper(
            g.gain(ts, pa_gain, name="pa_vol"),
            "fast_tanh",
            attrs={"drive": 1.0 / sp.pa_ceil},
            name="pa_clip",
        )
        pa_out = _add_rc_lpf(g, pa_out, sp.pa_lp_r, sp.pa_lp_c, "pa_lp")
        post = _apply_presence_rc(g, pa_out, sp.pres_r_ohm, sp.pres_c_f, pres_db_val, sp.pres_bq_q)
        post = _add_cathode_shelf(
            g,
            post,
            sp.cath_r_ohm,
            sp.cath_c_f,
            sp.cath_rp_ohm,
            sp.cath_ls_hz,
            sp.cath_ls_q,
            sp.cath_ls_db,
        )
    if bottom is not None:
        bot_db = g.derive("bot_db", p_cond_lt(bottom, 0.5, sp.bottom_off_db, 0.0))
        post = g.svf(post, "ls", sp.bottom_hz, q=0.65, gain_db=bot_db, impl="bq", name="sw_bot")
    if bright is not None:
        br_db = g.derive("br_db", p_cond_lt(bright, 0.5, 0.0, sp.bright_on_db))
        post = g.svf(post, "hs", sp.bright_hz, q=0.65, gain_db=br_db, impl="bq", name="sw_brt")
    return g.build(g.gain(post, out_gain, name="out_lvl"))
