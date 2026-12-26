"""Additional guitar amplifier head plugins (`modern_rhythm_amp`, `clean_amp`)."""

from __future__ import annotations

import math

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import p_clamp, p_cond_lt, p_db_to_lin
from dsp_graph.core.registry import register_plugin
from dsp_graph.plugins._amp_physical import (
    PhysicalTubeAmp3Spec,
    TriodeStageSpec,
    build_physical_tube_amp_3stage,
)
from dsp_graph.plugins._analog_helpers import (
    add_bright_cap_drive,
    cathode_bypass_shelf_coeffs,
    log_pot_taper,
    log_pot_taper_scalar,
    rc_corner_hz,
    rc_divider_shelf_coeffs,
    rc_highpass_coeffs,
    rc_lowpass_coeffs,
)

_TWO_PI = 2.0 * math.pi

# Physical Koren 12AX7 + E24 RC parameters for a 3-stage American tight high-gain rhythm head.
_MODERN_RHYTHM_SPEC = PhysicalTubeAmp3Spec(
    name="modern_rhythm_amp",
    desc="AlchemistGen Modern Rhythm Tube Amp (2x OS Koren 12AX7 + E24 RC + FMV + PA Sag)",
    comment="Three-stage tight high-gain American rhythm tube amplifier head.",
    default_drive=4.0,
    os_factor=2,
    in_hp_r=1.0e6,
    in_hp_c=1.0e-9,
    in_lp_r=100_000.0,
    in_lp_c=3.0e-10,
    st1=TriodeStageSpec(
        r_plate_ohm=68_000.0,
        r_cathode_ohm=3_000.0,
        v_bplus=300.0,
        r_stopper_ohm=27_000.0,
        r_grid_ohm=1.0e6,
        c_couple_f=0.0,
        in_scale=2.88,
        out_scale=0.0368,
        dc_hp_hz=10.0,
    ),
    st2=TriodeStageSpec(
        r_plate_ohm=62_000.0,
        r_cathode_ohm=1_500.0,
        v_bplus=300.0,
        r_stopper_ohm=390_000.0,
        r_grid_ohm=1.0e6,
        c_couple_f=0.0,
        in_scale=4.42,
        out_scale=0.031,
        dc_hp_hz=10.0,
    ),
    st3=TriodeStageSpec(
        r_plate_ohm=82_000.0,
        r_cathode_ohm=1_600.0,
        v_bplus=300.0,
        r_stopper_ohm=91_000.0,
        r_grid_ohm=1.0e6,
        c_couple_f=0.0,
        in_scale=2.98,
        out_scale=0.0164,
        dc_hp_hz=10.0,
    ),
    bright_drive_network="modern_rc",
    g1_lo=35.3,
    lp1_r=100_000.0,
    lp1_c=6.2e-10,
    hp2_r=1.0e6,
    hp2_c=3.0e-9,
    lp2_r=100_000.0,
    lp2_c=7.5e-10,
    hp3_r=1.0e6,
    hp3_c=1.6e-9,
    lp3_r=100_000.0,
    lp3_c=6.8e-10,
    # High-Z FMV bass-pot load (10 MOhm).
    r1=39_000.0,
    r2=1.0e7,
    r3=15_000.0,
    r4=240_000.0,
    c1=5.6e-10,
    c2=1.3e-8,
    c3=2.2e-8,
    bass_log_ratio=15.0,
    vol_slope=1.0,
    audio_taper_vol=True,
    vol_log_ratio=15.0,
    pa_ceil=1.44,
    post_scale=0.788,
    use_pa_sag=True,
    pa_sag_k=5.18,
    pa_post=0.822,
    pa_lp_r=10_000.0,
    pa_lp_c=2.4e-9,
    pres_r_ohm=10_000.0,
    pres_c_f=1.8e-9,
    pres_db=18.0,
    pres_exp=1.0,
    pres_bq_q=0.65,
    cath_ls_hz=rc_corner_hz(10_000.0, 5.6e-8),
    cath_ls_q=0.45,
    cath_ls_db=1.73,
)


@register_plugin(
    "modern_rhythm_amp",
    domain="saturation",
    summary=(
        "2x HIIR OS 3-stage tight high-gain rhythm tube amp with physical Koren 12AX7 triodes, "
        "E24 RC coupling, passive FMV tone stack, feedback PA sag, and presence shelf (pdc=4)."
    ),
)
def build_modern_rhythm_amp() -> DspGraph:
    """Modern high-gain tight rhythm guitar amplifier head (`pdc=4`)."""
    return build_physical_tube_amp_3stage(_MODERN_RHYTHM_SPEC)


@register_plugin(
    "clean_amp",
    domain="saturation",
    summary=(
        "2x HIIR OS clean/pushed American tube amp with pre-distortion passive FMV tone stack, "
        "physical Koren 12AX7 triode stages, 2-cap NFB presence, and B+ sag (pdc=4)."
    ),
)
def build_clean_amp() -> DspGraph:
    """Clean / pushed American tube amplifier head (physical Koren 12AX7 triodes, `pdc=4`)."""
    g = GraphBuilder(
        "clean_amp",
        desc="AlchemistGen Clean Tube Amp Head (Pre-EQ FMV + 2x OS Koren 12AX7 Triodes + PA Sag)",
        comments=(
            "Clean and pushed-channel American tube amplifier head built from E24 passive RC",
            "networks, a pre-EQ FMV tone stack, bright-cap drive pot, 2x HIIR OS physical Koren",
            "12AX7 common-cathode triodes, 2-cap NFB presence, and feedback B+ sag (pdc=4).",
        ),
        category="track",
        u_eps=0.0005,
    )
    drive = g.param("drive", "Drive", 0.0, 10.0, 5.0, step=0.05)
    bass = g.param("bass", "Bass", 0.0, 10.0, 5.0, step=0.05)
    mid = g.param("mid", "Mid", 0.0, 10.0, 5.0, step=0.05)
    treble = g.param("treble", "Treble", 0.0, 10.0, 6.0, step=0.05)
    presence = g.param("presence", "Presence", 0.0, 10.0, 5.0, step=0.05)
    volume = g.param("volume", "Volume", 0.0, 10.0, 7.0, step=0.05)
    level_db = g.param("level_db", "Output Level (dB)", -12.0, 12.0, 0.0, step=0.1)
    mode = g.param(
        "mode",
        "Channel Mode",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Clean", "Pushed"),
    )

    bass_pot = g.derive("bass_pot", log_pot_taper(bass * 0.1, 15.0))
    mid_pot = g.derive("mid_pot", log_pot_taper(mid * 0.1, 15.0))
    treble_pot = g.derive("treble_pot", log_pot_taper(treble * 0.1, 15.0))
    drive_pot = g.derive("drive_pot", log_pot_taper(drive * 0.1, 15.0))
    # Mode-switched FMV treble cap (E24: 270 pF Clean, 1.8 nF Pushed).
    treble_cap_f = g.derive("treble_cap_f", p_cond_lt(mode, 0.5, 2.7e-10, 1.8e-09))

    # Input grid-leak coupling (1.2 MOhm / 9.1 nF) and cathode-bypass shelf (1.5 kOhm || 1.3 uF).
    in_hp = rc_highpass_coeffs(r_ohm=1.2e6, c_f=9.1e-9)
    cath_sh = cathode_bypass_shelf_coeffs(
        r_cathode_ohm=1_500.0, c_cathode_f=1.3e-6, r_plate_ohm=110_000.0
    )
    # Bright-cap drive pot (1 MOhm audio, 91 kOhm series R, 120 pF bright cap) + Miller LPF.
    miller_lp = rc_lowpass_coeffs(r_ohm=62_000.0, c_f=4.3e-10)

    # Mode-switched interstage RC divider shelf (3.3 MOhm series, E24 shunt & treble-bypass cap).
    clean_sh = rc_divider_shelf_coeffs(
        r_series_ohm=3.3e6, r_shunt_ohm=330_000.0, c_bypass_f=3.6e-11
    )
    pushed_sh = rc_divider_shelf_coeffs(
        r_series_ohm=3.3e6, r_shunt_ohm=510_000.0, c_bypass_f=2.7e-9
    )
    interstage_bs1 = g.derive("interstage_bs1", p_cond_lt(mode, 0.5, clean_sh[0], pushed_sh[0]))
    interstage_bs0 = g.derive("interstage_bs0", p_cond_lt(mode, 0.5, clean_sh[1], pushed_sh[1]))
    interstage_as0 = g.derive("interstage_as0", p_cond_lt(mode, 0.5, clean_sh[3], pushed_sh[3]))

    # Physical 2-cap NFB Presence network (250 kOhm pot + mode-switched E24 shunt/zero caps & R).
    pres_norm = g.derive("pres_norm", p_clamp(presence * 0.1, 0.0, 1.0))
    pres_pot_ohm = g.derive("pres_pot_ohm", (pres_norm * 0.98 + 0.01) * 250_000.0)
    c_pr_p = g.derive("c_pr_p", p_cond_lt(mode, 0.5, 2.0e-9, 2.4e-9))
    c_pr_z = g.derive("c_pr_z", p_cond_lt(mode, 0.5, 2.0e-9, 2.7e-9))
    r_pr_lo = g.derive("r_pr_lo", p_cond_lt(mode, 0.5, 220_000.0, 270_000.0))
    r_pr_hf = g.derive("r_pr_hf", p_cond_lt(mode, 0.5, 33_000.0, 10_000.0))
    pres_bs1 = g.derive("pres_bs1", pres_pot_ohm * c_pr_z)
    pres_as2 = g.derive("pres_as2", pres_pot_ohm * c_pr_z * (r_pr_hf * c_pr_p))
    pres_as1 = g.derive("pres_as1", (pres_pot_ohm + r_pr_lo) * c_pr_p)
    mode_trim = g.derive("mode_trim", p_cond_lt(mode, 0.5, 1.31, 0.301))

    # Log-15 master volume driving feedback B+ supply sag + soft-knee PA, then clean level_db.
    vol_norm = g.derive("vol_norm", p_clamp(volume * 0.1, 0.0, 1.0))
    vol_ref = log_pot_taper_scalar(0.7, 15.0, floor=0.06)
    pa_pre = g.derive("pa_pre", (0.943 / vol_ref) * log_pot_taper(vol_norm, 15.0, floor=0.06))
    out_gain = g.derive("out_gain", p_db_to_lin(level_db))

    x = g.input()
    h_in = g.analog_biquad(
        x,
        bs2=in_hp[0],
        bs1=in_hp[1],
        bs0=in_hp[2],
        as2=in_hp[3],
        as1=in_hp[4],
        as0=in_hp[5],
        name="in_hp",
    )
    h_ca = g.analog_biquad(
        h_in,
        bs2=0.0,
        bs1=cath_sh[0],
        bs0=cath_sh[1],
        as2=0.0,
        as1=cath_sh[2],
        as0=cath_sh[3],
        name="cath_ls",
    )
    ts = g.tone_stack(
        h_ca,
        bass=bass_pot,
        mid=mid_pot,
        treble=treble_pot,
        r1=270_000.0,
        r2=300_000.0,
        r3=27_000.0,
        r4=130_000.0,
        c1=treble_cap_f,
        c2=6.8e-08,
        c3=4.3e-08,
        name="tonestack",
    )
    d_br = add_bright_cap_drive(
        g,
        ts,
        drive_pot,
        pot_ohm=1e6,
        series_r_ohm=91_000.0,
        bright_cap_f=1.2e-10,
        gain_scale=21.3,
        eps=1e-6,
        prefix="drv",
        name="drv_br",
    )
    pre_in = g.analog_biquad(
        d_br,
        bs2=miller_lp[0],
        bs1=miller_lp[1],
        bs0=miller_lp[2],
        as2=miller_lp[3],
        as1=miller_lp[4],
        as0=miller_lp[5],
        name="pre_lp",
    )

    def _tubes_sub(sb: GraphBuilder, s_in):
        v1 = sb.triode_stage(
            s_in,
            r_plate_ohm=82_000.0,
            r_cathode_ohm=2_000.0,
            v_bplus=300.0,
            r_stopper_ohm=15_000.0,
            r_grid_ohm=1_000_000.0,
            c_couple_f=2.4e-8,
            in_scale=1.61,
            out_scale=0.0412,
            dc_hp_hz=3.4,
            name="v1",
        )
        mid_f = sb.analog_biquad(
            v1,
            bs2=0.0,
            bs1=interstage_bs1,
            bs0=interstage_bs0,
            as2=0.0,
            as1=1.0,
            as0=interstage_as0,
            name="mode_sh",
        )
        return sb.triode_stage(
            mid_f,
            r_plate_ohm=82_000.0,
            r_cathode_ohm=1_500.0,
            v_bplus=300.0,
            r_stopper_ohm=220_000.0,
            r_grid_ohm=1_000_000.0,
            c_couple_f=1.8e-9,
            in_scale=3.09,
            out_scale=0.0214,
            dc_hp_hz=10.0,
            name="v2",
        )

    pre = g.oversample(pre_in, factor=2, sub_fn=_tubes_sub, name="os2")
    pres = g.analog_biquad(
        pre,
        bs2=0.0,
        bs1=pres_bs1,
        bs0=1.0,
        as2=pres_as2,
        as1=pres_as1,
        as0=1.0,
        name="pres_nfb",
    )
    trimmed = g.gain(pres, mode_trim, name="mode_trim")
    pa = g.power_amp_sag(
        trimmed,
        pre_g=pa_pre,
        sag_k=47.1,
        att_ms=300.0,
        rel_ms=70.0,
        post_g=0.762,
        ceil=1.14,
        name="pa_sag",
    )
    return g.build(g.gain(pa, out_gain, name="out_lvl"))


# Physical Koren 12AX7 + E24 RC parameters for a high-headroom British tube head.
_HI_HEADROOM_SPEC = PhysicalTubeAmp3Spec(
    name="hi_headroom_amp",
    desc="AlchemistGen High-Headroom British Tube Amp (2x OS Koren 12AX7 + E24 RC + FMV + PA Sag)",
    comment="Punchy high-headroom British tube amplifier head for clean guitar or driven bass.",
    default_drive=4.5,
    os_factor=2,
    in_hp_r=1.0e6,
    in_hp_c=7.5e-9,
    in_lp_r=100_000.0,
    in_lp_c=1.0e-10,
    st1=TriodeStageSpec(
        r_plate_ohm=100_000.0,
        r_cathode_ohm=1_600.0,
        v_bplus=300.0,
        r_stopper_ohm=33_000.0,
        r_grid_ohm=1.0e6,
        c_couple_f=0.0,
        in_scale=0.803,
        out_scale=0.013,
        dc_hp_hz=10.0,
    ),
    st2=TriodeStageSpec(
        r_plate_ohm=56_000.0,
        r_cathode_ohm=3_300.0,
        v_bplus=300.0,
        r_stopper_ohm=15_000.0,
        r_grid_ohm=1.0e6,
        c_couple_f=0.0,
        in_scale=1.04,
        out_scale=0.016,
        dc_hp_hz=10.0,
    ),
    st3=TriodeStageSpec(
        r_plate_ohm=100_000.0,
        r_cathode_ohm=2_200.0,
        v_bplus=300.0,
        r_stopper_ohm=6_200.0,
        r_grid_ohm=1.0e6,
        c_couple_f=0.0,
        in_scale=1.04,
        out_scale=0.036,
        dc_hp_hz=10.0,
    ),
    bright_drive_network="rc_shelf",
    br_r_ohm=100_000.0,
    br_c_f=3.3e-11,
    g0_lo=0.053,
    g1_lo=48.9,
    br_hi=0.026,
    drive_log_ratio=15.0,
    lp1_r=None,
    lp1_c=None,
    hp2_r=1.0e6,
    hp2_c=5.6e-9,
    lp2_r=None,
    lp2_c=None,
    hp3_r=1.0e6,
    hp3_c=9.1e-9,
    lp3_r=100_000.0,
    lp3_c=1.0e-10,
    r1=75_000.0,
    r2=2.2e6,
    r3=33_000.0,
    r4=180_000.0,
    c1=6.2e-10,
    c2=2.7e-8,
    c3=7.5e-8,
    bass_log_ratio=30.0,
    vol_slope=1.0,
    audio_taper_vol=True,
    vol_log_ratio=15.0,
    pa_ceil=0.429,
    post_scale=1.45,
    use_pa_sag=True,
    pa_sag_k=1.66,
    pa_post=0.87,
    pa_lp_r=10_000.0,
    pa_lp_c=1.6e-9,
    pres_r_ohm=10_000.0,
    pres_c_f=6.2e-9,
    pres_db=5.89,
    pres_exp=4.68,
    cath_ls_hz=rc_corner_hz(10_000.0, 8.2e-8),
    cath_ls_q=0.45,
    cath_ls_db=0.57,
)


@register_plugin(
    "hi_headroom_amp",
    domain="saturation",
    summary=(
        "2x HIIR OS high-headroom British tube head with physical Koren 12AX7 triodes, E24 RC "
        "coupling, audio-taper master volume, feedback PA sag, and FMV tone stack (pdc=4)."
    ),
)
def build_hi_headroom_amp() -> DspGraph:
    """High-headroom British tube amplifier head (`pdc=4`)."""
    return build_physical_tube_amp_3stage(_HI_HEADROOM_SPEC)
