"""Bass tube amplifier head plugins (`bass_tube_amp`, `vintage_bass_amp`)."""

from __future__ import annotations

import math

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import p_abs, p_clamp, p_cond_lt, p_db_to_lin
from dsp_graph.core.registry import register_plugin
from dsp_graph.plugins._analog_helpers import (
    INV_SQRT2,
    add_baxandall_eq,
    bright_cap_drive_coeffs,
    log_pot_taper,
    rc_bandpass_coeffs,
    rc_corner_hz,
    rc_lowpass_coeffs,
    second_order_hpf_coeffs,
)

_TWO_PI = 2.0 * math.pi

# 5-position passive inductor midrange selector switch: upper frequency bounds (Hz) and peak Q.
_MID_TAP_BOUNDS_HZ: tuple[float, float, float, float] = (385.0, 720.0, 1260.0, 2200.0)
_MID_TAP_Q: tuple[float, float, float, float, float] = (0.833, 1.73, 1.52, 2.38, 1.64)

# Rotary coupling-cap low-cut switch (FAC): 470 kOhm grid leak with E12 coupling capacitors.
_FAC_GRID_R_OHM = 470_000.0
_FAC_CAP_LO_F = 56e-9  # ~6.0 Hz full-range
_FAC_CAP_MID_F = 3.3e-9  # ~103 Hz tight
_FAC_CAP_HI_F = 1.8e-9  # ~188 Hz lead cut

# Vintage Baxandall shelving pivot frequencies (Hz) and cut/boost spans (dB).
_VINT_BASS_PIVOT_HZ = 20.0
_VINT_BASS_CUT_SHIFT_HZ = 7.0
_VINT_BASS_BOOST_SHIFT_HZ = 14.0
_VINT_TREBLE_PIVOT_HZ = 300.0
_VINT_TREBLE_CUT_SHIFT_HZ = 1200.0
_VINT_TREBLE_BOOST_SHIFT_HZ = 320.0
_VINT_EQ_BOOST_FLOOR_DB = 0.2  # Center-detent slight boost bias in Baxandall wiper taper


@register_plugin(
    "bass_tube_amp",
    domain="saturation",
    summary=(
        "Classic tube bass amplifier head with quadratic soft-knee preamp & power stage, "
        "exact Baxandall bass/treble network, dynamic-Q 5-band mid selector, and Ultra-Lo/Hi (pdc=0)."
    ),
)
def build_bass_tube_amp() -> DspGraph:
    """Classic tube bass amplifier head with Baxandall + dynamic-Q mid controls (`pdc=0`)."""
    g = GraphBuilder(
        "bass_tube_amp",
        desc="AlchemistGen Bass Tube Amp Head (Soft-Knee Preamp + Baxandall/Mid EQ + Tube PA)",
        comments=(
            "Classic tube bass amplifier with 15:1 log gain/master, quadratic soft-knee preamp,",
            "exact Baxandall bass/treble, dynamic-Q midrange, Ultra-Lo/Hi, 4th-order 36 Hz HPF,",
            "and quadratic soft-knee power stage (pdc=0).",
        ),
        category="track",
        u_eps=0.0005,
    )
    gain = g.param("gain", "Gain", 0.0, 10.0, 6.0, step=0.05)
    bass = g.param("bass", "Bass", 0.0, 10.0, 5.0, step=0.05)
    mid = g.param("mid", "Midrange", 0.0, 10.0, 5.0, step=0.05)
    mid_hz = g.param("mid_freq_hz", "Mid Frequency (Hz)", 220.0, 3500.0, 2800.0, step=10.0)
    treble = g.param("treble", "Treble", 0.0, 10.0, 5.0, step=0.05)
    master = g.param("master", "Master", 0.0, 10.0, 6.0, step=0.05)
    level_db = g.param("level_db", "Output Level (dB)", -12.0, 12.0, 0.0, step=0.1)
    ultra_lo = g.param(
        "ultra_lo",
        "Ultra-Lo Switch",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Off", "On"),
    )
    ultra_hi = g.param(
        "ultra_hi",
        "Ultra-Hi Switch",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Off", "On"),
    )

    gain_norm = g.derive("gain_norm", p_clamp(gain * 0.1, 0.0, 1.0))
    pre_gain = g.derive("pre_gain", log_pot_taper(gain_norm, 15.0) * 9.0)
    master_norm = g.derive("master_norm", p_clamp(master * 0.1, 0.0, 1.0))
    master_gain = g.derive("master_gain", log_pot_taper(master_norm, 15.0) * 0.8)
    output_gain = g.derive("output_gain", p_db_to_lin(level_db))

    # Baxandall bass (-15..+22 dB @ 40 Hz) + treble (-18..+18 dB @ 250 Hz pivot).
    bass_norm = g.derive("bass_norm", p_clamp(bass * 0.1, 0.0, 1.0))
    bass_db = g.derive(
        "bass_db", p_cond_lt(bass_norm, 0.5, bass_norm * 30.0 - 15.0, (bass_norm - 0.5) * 44.0)
    )
    bass_lin = g.derive("bass_lin", p_db_to_lin(bass_db))
    treble_norm = g.derive("treble_norm", p_clamp(treble * 0.1, 0.0, 1.0))
    treble_lin = g.derive("treble_lin", p_db_to_lin(treble_norm * 36.0 - 18.0))
    w_bass = _TWO_PI * 40.0
    w_treble = g.derive(
        "w_treble", _TWO_PI * p_cond_lt(treble_norm, 0.5, 250.0 / treble_lin, 250.0 * treble_lin)
    )
    wp_treble = g.derive("wp_treble", p_cond_lt(treble_lin, 1.0, w_treble * treble_lin, w_treble))
    wz_treble = g.derive("wz_treble", p_cond_lt(treble_lin, 1.0, w_treble, w_treble / treble_lin))
    wp_bass = g.derive("wp_bass", p_cond_lt(bass_lin, 1.0, w_bass / bass_lin, w_bass))
    wz_bass = g.derive("wz_bass", p_cond_lt(bass_lin, 1.0, w_bass, w_bass * bass_lin))

    # 5-position inductor-tap dynamic-Q midrange bell.
    mid_norm = g.derive("mid_norm", p_clamp(mid * 0.1, 0.0, 1.0))
    mid_db = g.derive("mid_db", mid_norm * 30.0 - 15.0)
    b0, b1, b2, b3 = _MID_TAP_BOUNDS_HZ
    q0, q1, q2, q3, q4 = _MID_TAP_Q
    mid_q_max = g.derive(
        "mid_q_max",
        p_cond_lt(
            mid_hz,
            b0,
            q0,
            p_cond_lt(mid_hz, b1, q1, p_cond_lt(mid_hz, b2, q2, p_cond_lt(mid_hz, b3, q3, q4))),
        ),
    )
    mid_q = g.derive("mid_q", 0.3 + 2.0 * p_abs(mid_norm - 0.5) * (mid_q_max - 0.3))
    w_mid = g.derive("w_mid", _TWO_PI * mid_hz)
    w_mid_sq = g.derive("w_mid_sq", w_mid * w_mid)
    mid_lin = g.derive("mid_lin", p_db_to_lin(p_abs(mid_db)))
    mid_num_s1 = g.derive(
        "mid_num_s1", p_cond_lt(mid_db, 0.0, w_mid / mid_q, w_mid * mid_lin / mid_q)
    )
    mid_den_s1 = g.derive(
        "mid_den_s1", p_cond_lt(mid_db, 0.0, w_mid * mid_lin / mid_q, w_mid / mid_q)
    )

    # Ultra-Hi (+10 dB shelf @ 3.4 kHz) & Ultra-Lo (-10 dB @ 500 Hz Q=0.9, +7 dB @ 40 Hz Q=0.4).
    w_uhi = _TWO_PI * 3400.0
    uhi_num_s1 = g.derive("uhi_num_s1", p_cond_lt(ultra_hi, 0.5, 1.0, 3.16))
    w_500 = _TWO_PI * 500.0
    gain_500 = 10.0 ** (10.0 / 20.0)
    ultra_lo_mid_den_s1 = g.derive(
        "ultra_lo_mid_den_s1", p_cond_lt(ultra_lo, 0.5, w_500 / 0.9, w_500 * gain_500 / 0.9)
    )
    w_40 = _TWO_PI * 40.0
    gain_40 = 10.0 ** (7.0 / 20.0)
    ultra_lo_bass_num_s1 = g.derive(
        "ultra_lo_bass_num_s1", p_cond_lt(ultra_lo, 0.5, w_40 / 0.4, w_40 * gain_40 / 0.4)
    )

    w_10 = _TWO_PI * 10.0
    hp36_c = second_order_hpf_coeffs(fc_hz=36.0, q=INV_SQRT2)

    x = g.input()
    y = g.gain(x, pre_gain, name="in_gain")
    y = g.analog_biquad(y, bs2=0.0, bs1=1.0, bs0=0.0, as2=0.0, as1=1.0, as0=w_10, name="in_hp")
    y = g.waveshaper(y, "quad_knee_clip", attrs={"ceil": 1.0, "knee_ratio": 0.5}, name="pre_clip")
    y = g.gain(y, master_gain, name="mas_gain")
    y = add_baxandall_eq(
        g,
        y,
        bass_lin=bass_lin,
        treble_lin=treble_lin,
        wp_bass=wp_bass,
        wz_bass=wz_bass,
        wp_treble=wp_treble,
        wz_treble=wz_treble,
        bass_scale=True,
        prefix="bax",
        name="bax_eq",
    )
    y = g.analog_biquad(
        y,
        bs2=1.0,
        bs1=mid_num_s1,
        bs0=w_mid_sq,
        as2=1.0,
        as1=mid_den_s1,
        as0=w_mid_sq,
        name="mid_eq",
    )
    y = g.analog_biquad(
        y, bs2=0.0, bs1=uhi_num_s1, bs0=w_uhi, as2=0.0, as1=1.0, as0=w_uhi, name="uhi"
    )
    y = g.analog_biquad(
        y,
        bs2=1.0,
        bs1=w_500 / 0.9,
        bs0=w_500 * w_500,
        as2=1.0,
        as1=ultra_lo_mid_den_s1,
        as0=w_500 * w_500,
        name="ulo_mid",
    )
    y = g.analog_biquad(
        y,
        bs2=1.0,
        bs1=ultra_lo_bass_num_s1,
        bs0=w_40 * w_40,
        as2=1.0,
        as1=w_40 / 0.4,
        as0=w_40 * w_40,
        name="ulo_lo",
    )
    y = g.analog_biquad(
        y,
        bs2=hp36_c[0],
        bs1=hp36_c[1],
        bs0=hp36_c[2],
        as2=hp36_c[3],
        as1=hp36_c[4],
        as0=hp36_c[5],
        name="hp36_1",
    )
    y = g.analog_biquad(
        y,
        bs2=hp36_c[0],
        bs1=hp36_c[1],
        bs0=hp36_c[2],
        as2=hp36_c[3],
        as1=hp36_c[4],
        as0=hp36_c[5],
        name="hp36_2",
    )
    y = g.waveshaper(y, "quad_knee_clip", attrs={"ceil": 1.0, "knee_ratio": 0.5}, name="pa_clip")
    return g.build(g.gain(y, output_gain, name="out_lvl"))


@register_plugin(
    "vintage_bass_amp",
    domain="saturation",
    summary=(
        "4x HIIR OS thick midrange vintage British tube bass/guitar head with 2-stage preamp, "
        "asymmetric Baxandall Bass/Treble + HF-Drive tone stack, and 4x OS power stage (pdc=10)."
    ),
)
def build_vintage_bass_amp() -> DspGraph:
    """Vintage British bass/guitar tube amplifier head with Baxandall tone stack (`pdc=10`)."""
    g = GraphBuilder(
        "vintage_bass_amp",
        desc="AlchemistGen Vintage British Bass/Guitar Tube Amp (4x OS Preamp + Baxandall EQ)",
        comments=(
            "Thick midrange-voiced vintage British tube bass/guitar amplifier head with",
            "2-stage 4x OS preamp, asymmetric Baxandall Bass/Treble + HF-Drive, and 4x OS PA (pdc=10).",
        ),
        category="track",
        u_eps=0.0005,
    )
    drive = g.param("drive", "Drive", 0.0, 10.0, 6.0, step=0.05)
    bass = g.param("bass", "Bass", 0.0, 10.0, 5.0, step=0.05)
    mid = g.param("mid", "Mid", 0.0, 10.0, 5.0, step=0.05)
    treble = g.param("treble", "Treble", 0.0, 10.0, 6.0, step=0.05)
    presence = g.param("presence", "Presence", 0.0, 10.0, 5.0, step=0.05)
    volume = g.param("volume", "Volume", 0.0, 10.0, 7.0, step=0.05)
    level_db = g.param("level_db", "Output Level (dB)", -12.0, 12.0, 0.0, step=0.1)
    fac = g.param("fac", "Low-Cut Voicing (FAC)", 0.0, 5.0, 2.0, step=1.0, learnable=False)

    # Log-30 drive pot with bright cap (1 MOhm pot, 200 pF E24 bright cap, 50 kOhm series R).
    drive_norm = g.derive("drive_norm", p_clamp(drive * 0.1, 0.0, 1.0))
    drive_pot = g.derive(
        "drive_pot", p_clamp(log_pot_taper(drive_norm, 30.0) - 0.005, 0.005, 0.995)
    )
    bright_cap_f = 2.0e-10
    pre_gain = 10.0
    drv_bs1, drv_bs0, drv_as0 = bright_cap_drive_coeffs(
        g,
        drive_pot,
        pot_ohm=1e6,
        series_r_ohm=50e3,
        bright_cap_f=bright_cap_f,
        gain_scale=pre_gain,
        eps=0.0,
        prefix="drv",
    )

    # 3-position rotary FAC low-cut switch (1 / (R_grid * C) rad/s across FAC 0/1, 2/3, 4/5).
    w_fac = g.derive(
        "w_fac",
        p_cond_lt(
            fac,
            1.5,
            1.0 / (_FAC_GRID_R_OHM * _FAC_CAP_LO_F),
            p_cond_lt(
                fac,
                3.5,
                1.0 / (_FAC_GRID_R_OHM * _FAC_CAP_MID_F),
                1.0 / (_FAC_GRID_R_OHM * _FAC_CAP_HI_F),
            ),
        ),
    )

    # Continuous-time asymmetric Baxandall 2-band shelving tone stack (single AnalogBiquad).
    bass_norm = g.derive("bass_norm", p_clamp(bass * 0.1, 0.0, 1.0))
    bass_offset = g.derive(
        "bass_offset", p_cond_lt(bass_norm, 0.5, 2.0 * (0.5 - bass_norm), 2.0 * (bass_norm - 0.5))
    )
    bass_db = g.derive(
        "bass_db",
        p_cond_lt(
            bass_norm, 0.5, -13.8 * bass_offset, 16.5 * bass_offset + _VINT_EQ_BOOST_FLOOR_DB
        ),
    )
    bass_hz = g.derive(
        "bass_hz",
        p_cond_lt(
            bass_norm,
            0.5,
            _VINT_BASS_PIVOT_HZ - _VINT_BASS_CUT_SHIFT_HZ * bass_offset * bass_offset,
            _VINT_BASS_PIVOT_HZ + _VINT_BASS_BOOST_SHIFT_HZ * bass_offset * bass_offset,
        ),
    )
    bass_lin = g.derive("bass_lin", p_db_to_lin(bass_db))
    w_bass = g.derive("w_bass", _TWO_PI * bass_hz)
    wp_bass = g.derive("wp_bass", p_cond_lt(bass_norm, 0.5, w_bass / bass_lin, w_bass))
    wz_bass = g.derive("wz_bass", p_cond_lt(bass_norm, 0.5, w_bass, w_bass * bass_lin))

    treble_norm = g.derive("treble_norm", p_clamp(treble * 0.1, 0.0, 1.0))
    treble_offset = g.derive(
        "treble_offset",
        p_cond_lt(treble_norm, 0.5, 2.0 * (0.5 - treble_norm), 2.0 * (treble_norm - 0.5)),
    )
    treble_db = g.derive(
        "treble_db",
        p_cond_lt(
            treble_norm,
            0.5,
            -13.8 * treble_offset,
            13.8 * treble_offset + _VINT_EQ_BOOST_FLOOR_DB,
        ),
    )
    treble_hz = g.derive(
        "treble_hz",
        p_cond_lt(
            treble_norm,
            0.5,
            _VINT_TREBLE_PIVOT_HZ + _VINT_TREBLE_CUT_SHIFT_HZ * treble_offset,
            _VINT_TREBLE_PIVOT_HZ + _VINT_TREBLE_BOOST_SHIFT_HZ * treble_offset,
        ),
    )
    treble_lin = g.derive("treble_lin", p_db_to_lin(treble_db))
    w_treble = g.derive("w_treble", _TWO_PI * treble_hz)
    wp_treble = g.derive("wp_treble", p_cond_lt(treble_norm, 0.5, w_treble * treble_lin, w_treble))
    wz_treble = g.derive("wz_treble", p_cond_lt(treble_norm, 0.5, w_treble, w_treble / treble_lin))

    w_hf = 1.0 / (10_000.0 * 1.2e-8)
    hf_drive_gain = g.derive("hf_drive_gain", p_db_to_lin(13.1 * p_clamp(presence * 0.1, 0.0, 1.0)))
    mid_db = g.derive("mid_db", -2.0 + 0.6 * (mid - 5.0))
    output_gain = g.derive("output_gain", p_db_to_lin(level_db + 1.5 * (volume - 7.0)))

    # E24 RC interstage coupling and Miller/grid-stopper low-pass networks.
    in_c = rc_bandpass_coeffs(1.0e6, 3.3e-9, 100_000.0, 1.0e-10)
    st1_c = rc_bandpass_coeffs(1.0e6, 4.3e-9, 100_000.0, 1.0e-10)
    pre_lp_c = rc_lowpass_coeffs(100_000.0, 2.7e-10)
    pa_lp_c = rc_lowpass_coeffs(100_000.0, 2.7e-10)

    def _pre_sub(sb: GraphBuilder, s_in):
        h0 = sb.analog_biquad(
            s_in,
            bs2=in_c[0],
            bs1=in_c[1],
            bs0=in_c[2],
            as2=in_c[3],
            as1=in_c[4],
            as0=in_c[5],
            name="in_bp",
        )
        hb = sb.analog_biquad(
            h0,
            bs2=0.0,
            bs1=drv_bs1,
            bs0=drv_bs0,
            as2=0.0,
            as1=1.0,
            as0=drv_as0,
            name="drv_br",
        )
        s1 = sb.triode_stage(
            hb,
            r_plate_ohm=120_000.0,
            r_cathode_ohm=1_100.0,
            v_bplus=300.0,
            r_stopper_ohm=200_000.0,
            r_grid_ohm=1.0e6,
            c_couple_f=0.0,
            in_scale=0.880,
            out_scale=0.0236,
            dc_hp_hz=10.0,
            cathode_bypassed=True,
            invert=True,
            name="st1",
        )
        s1_f = sb.analog_biquad(
            s1,
            bs2=st1_c[0],
            bs1=st1_c[1],
            bs0=st1_c[2],
            as2=st1_c[3],
            as1=st1_c[4],
            as0=st1_c[5],
            name="st1_bp",
        )
        s2 = sb.triode_stage(
            s1_f,
            r_plate_ohm=75_000.0,
            r_cathode_ohm=2_200.0,
            v_bplus=300.0,
            r_stopper_ohm=1_300.0,
            r_grid_ohm=1.0e6,
            c_couple_f=0.0,
            in_scale=1.19,
            out_scale=0.0213,
            dc_hp_hz=10.0,
            cathode_bypassed=True,
            invert=True,
            name="st2",
        )
        return sb.analog_biquad(
            s2,
            bs2=pre_lp_c[0],
            bs1=pre_lp_c[1],
            bs0=pre_lp_c[2],
            as2=pre_lp_c[3],
            as1=pre_lp_c[4],
            as0=pre_lp_c[5],
            name="pre_lp",
        )

    def _pa_sub(sb: GraphBuilder, s_in):
        return sb.triode_stage(
            s_in,
            r_plate_ohm=75_000.0,
            r_cathode_ohm=1_300.0,
            v_bplus=300.0,
            r_stopper_ohm=82_000.0,
            r_grid_ohm=1.0e6,
            c_couple_f=0.0,
            in_scale=1.87,
            out_scale=0.00581,
            dc_hp_hz=10.0,
            cathode_bypassed=True,
            invert=False,
            name="pa_tube",
        )

    x = g.input()
    x_fac = g.analog_biquad(
        x, bs2=0.0, bs1=1.0, bs0=0.0, as2=0.0, as1=1.0, as0=w_fac, name="fac_hp"
    )
    pre = g.oversample(x_fac, factor=4, sub_fn=_pre_sub, name="os4")
    eq = add_baxandall_eq(
        g,
        pre,
        bass_lin=bass_lin,
        treble_lin=treble_lin,
        wp_bass=wp_bass,
        wz_bass=wz_bass,
        wp_treble=wp_treble,
        wz_treble=wz_treble,
        bass_scale=False,
        prefix="bax",
        name="bax_eq",
    )
    eq = g.analog_biquad(
        eq, bs2=0.0, bs1=hf_drive_gain, bs0=w_hf, as2=0.0, as1=1.0, as0=w_hf, name="hf_drv"
    )
    eq = g.svf(
        eq,
        "bell",
        rc_corner_hz(10_000.0, 6.8e-8),
        q=INV_SQRT2,
        gain_db=mid_db,
        impl="bq",
        name="mid_body",
    )
    pa = g.oversample(eq, factor=4, sub_fn=_pa_sub, name="pa_os4")
    pa = g.analog_biquad(
        pa,
        bs2=pa_lp_c[0],
        bs1=pa_lp_c[1],
        bs0=pa_lp_c[2],
        as2=pa_lp_c[3],
        as1=pa_lp_c[4],
        as0=pa_lp_c[5],
        name="pa_lp",
    )
    return g.build(g.gain(pa, output_gain, name="out_lvl"))
