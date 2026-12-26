"""Overdrive and fuzz stompbox Alchemist plugins (`blues_drive`, `fuzz_drive`).

Component values in ``blues_drive`` follow standard E12 passive RC networks where physical
decomposition applies; remaining stage gains, biases, and corner frequencies specify the
voicing for the 2x-oversampled overdrive topologies.
"""

from __future__ import annotations

import math

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import p_clamp, p_cond_lt, p_db_to_lin, p_pow
from dsp_graph.core.registry import register_plugin
from dsp_graph.plugins._analog_helpers import (
    pole_zero_biquad_coeffs,
    rc_highpass_coeffs,
    rc_lowpass_coeffs,
    second_order_hpf_coeffs,
)

_TWO_PI = 2.0 * math.pi

# Passive RC tone network (E12 values) for blues_drive, scaled by 1e8 for float32 conditioning.
_BD_TONE_POT_OHM = 10_000.0
_BD_TONE_CAP_F = 18e-9
_BD_SHUNT_R_OHM = 5_600.0
_BD_SHUNT_CAP_F = 5.6e-9
_BD_SERIES_R_OHM = 2_700.0
_BD_RC_SCALE = 1e8

# Asymmetric 3:2 sine-knee soft clipper limits and linear window breakpoints.
_BD_CLIP_POS = 1.2
_BD_CLIP_NEG = -0.8
_BD_KNEE_POS = 0.3
_BD_KNEE_NEG = -0.2

# Fixed post-clip low-mid warmth peaking filter (boost-in-numerator analog biquad form).
_BD_WARMTH_HZ = 150.0
_BD_WARMTH_DB = 4.5
_BD_WARMTH_Q = 2.5


@register_plugin(
    "blues_drive",
    domain="saturation",
    summary=(
        "2x HIIR OS asymmetrical sine-knee blues overdrive pedal with drive-coupled voicing, "
        "passive RC tone network, and 150 Hz warmth peak (pdc=4)."
    ),
)
def build_blues_drive() -> DspGraph:
    """Asymmetrical discrete overdrive stompbox (`pdc=4` @ 2x HIIR OS)."""
    g = GraphBuilder(
        "blues_drive",
        desc="AlchemistGen Blues Drive (2x OS Asymmetric Sine-Knee Overdrive + Passive Tone)",
        comments=(
            "2x HIIR oversampled asymmetric sine-knee overdrive with drive-coupled pre-HPF,",
            "passive E12 RC tone network, 150 Hz warmth peak, and drive-coupled post-LPF (pdc=4).",
        ),
        category="track",
        u_eps=0.0005,
    )
    drive = g.param("drive", "Drive", 0.0, 10.0, 5.0, step=0.05)
    tone = g.param("tone", "Tone", 0.0, 10.0, 5.0, step=0.05)
    level = g.param("level", "Level", 0.0, 10.0, 5.0, step=0.05)

    drive_norm = g.derive("drive_norm", p_clamp(drive * 0.1, 0.0, 1.0))
    tone_norm = g.derive("tone_norm", p_clamp(tone * 0.1, 0.0, 1.0))
    level_norm = g.derive("level_norm", p_clamp(level * 0.1, 0.0, 1.0))

    # Drive shifts both the pre-clip HPF (560 -> 300 Hz) and post-clip LPF (3200 -> 1360 Hz).
    drive_hp_rad = g.derive("drive_hp_rad", _TWO_PI * (560.0 - 260.0 * drive_norm))
    drive_gain = g.derive("drive_gain", p_db_to_lin(30.4 + 22.2 * drive_norm))
    drive_lp_rad = g.derive("drive_lp_rad", _TWO_PI * (3200.0 - 1840.0 * drive_norm))
    output_gain = g.derive("output_gain", p_db_to_lin((level_norm - 1.0) * 30.0))

    # Passive RC tone bridge: H(s) = (1 + R_pot*C_t*s)(1 + R_sh*C_sh*s) / (2*R_max*C_t*R_sh*C_sh*s^2 + ...)
    tone_pot_ohm = g.derive(
        "tone_pot_ohm",
        p_cond_lt(
            tone_norm,
            1e-6,
            0.0,
            _BD_TONE_POT_OHM * p_pow(p_clamp(tone_norm, 1e-6, 1.0), 0.2),
        ),
    )
    tau_shunt = _BD_SHUNT_R_OHM * _BD_SHUNT_CAP_F
    tau_tone_max = _BD_TONE_POT_OHM * _BD_TONE_CAP_F
    tone_num_s2 = g.derive(
        "tone_num_s2", (tone_pot_ohm * _BD_TONE_CAP_F * tau_shunt) * _BD_RC_SCALE
    )
    tone_num_s1 = g.derive(
        "tone_num_s1", (tone_pot_ohm * _BD_TONE_CAP_F + tau_shunt) * _BD_RC_SCALE
    )
    tone_den_s2 = (2.0 * tau_tone_max * tau_shunt) * _BD_RC_SCALE
    tone_den_s1 = (
        2.0 * tau_tone_max + (_BD_SHUNT_R_OHM + _BD_SERIES_R_OHM) * _BD_SHUNT_CAP_F
    ) * _BD_RC_SCALE

    # Input emphasis network (E24 RC pole/zero pairs modeling FET input coupling + treble cut).
    pre_c = pole_zero_biquad_coeffs(zeros_hz=(234.0, 1450.0), poles_hz=(35.5, 2120.0), hf_gain=0.18)
    hp88_c = second_order_hpf_coeffs(fc_hz=88.0, q=0.5)
    warmth_rad = _TWO_PI * _BD_WARMTH_HZ
    warmth_gain = 10.0 ** (_BD_WARMTH_DB / 20.0)

    def _clip_sub(sb: GraphBuilder, s_in):
        return sb.waveshaper(
            s_in,
            "asym_sine_clip",
            attrs={
                "c_pos": _BD_CLIP_POS,
                "c_neg": _BD_CLIP_NEG,
                "k_pos": _BD_KNEE_POS,
                "k_neg": _BD_KNEE_NEG,
            },
            name="sclip",
        )

    x = g.input()
    pre = g.analog_biquad(
        x,
        bs2=pre_c[0],
        bs1=pre_c[1],
        bs0=pre_c[2],
        as2=pre_c[3],
        as1=pre_c[4],
        as0=pre_c[5],
        name="pre_voicing",
    )
    pre = g.analog_biquad(
        pre,
        bs2=hp88_c[0],
        bs1=hp88_c[1],
        bs0=hp88_c[2],
        as2=hp88_c[3],
        as1=hp88_c[4],
        as0=hp88_c[5],
        name="pre_hp88",
    )
    pre = g.analog_biquad(
        pre, bs2=0.0, bs1=1.0, bs0=0.0, as2=0.0, as1=1.0, as0=drive_hp_rad, name="pre_dhp"
    )
    clipped = g.oversample(
        g.gain(pre, drive_gain, name="drv_g"), factor=2, sub_fn=_clip_sub, name="os2"
    )
    toned = g.analog_biquad(
        clipped,
        bs2=tone_num_s2,
        bs1=tone_num_s1,
        bs0=_BD_RC_SCALE,
        as2=tone_den_s2,
        as1=tone_den_s1,
        as0=2.0 * _BD_RC_SCALE,
        name="tone_bq",
    )
    warmed = g.analog_biquad(
        toned,
        bs2=1.0,
        bs1=(warmth_gain / _BD_WARMTH_Q) * warmth_rad,
        bs0=warmth_rad * warmth_rad,
        as2=1.0,
        as1=(1.0 / _BD_WARMTH_Q) * warmth_rad,
        as0=warmth_rad * warmth_rad,
        name="pk150",
    )
    out = g.analog_biquad(
        warmed,
        bs2=0.0,
        bs1=0.0,
        bs0=drive_lp_rad,
        as2=0.0,
        as1=1.0,
        as0=drive_lp_rad,
        name="post_lp",
    )
    return g.build(g.gain(out, output_gain, name="out_lvl"))


@register_plugin(
    "fuzz_drive",
    domain="saturation",
    summary=(
        "2x HIIR OS 2-stage cascaded high-gain fuzz/overdrive stompbox with passive "
        "LP/HP tilt tone stack (pdc=4)."
    ),
)
def build_fuzz_drive() -> DspGraph:
    """2-stage cascaded fuzz/overdrive pedal with asymmetric clipping stages (`pdc=4`)."""
    g = GraphBuilder(
        "fuzz_drive",
        desc="AlchemistGen Fuzz Drive (2x OS 2-Stage Cascaded Fuzz + Passive Tilt Tone)",
        comments=(
            "2x HIIR oversampled 2-stage asymmetric cascaded fuzz/overdrive stompbox",
            "feeding a passive LP/HP tilt crossfade tone stack (pdc=4).",
        ),
        category="track",
        u_eps=0.0005,
    )
    drive = g.param("drive", "Drive", 0.0, 10.0, 4.0, step=0.05)
    tone = g.param("tone", "Tone", 0.0, 10.0, 5.0, step=0.05)
    level = g.param("level", "Level", 0.0, 10.0, 7.0, step=0.05)

    # Stage drive, passive RC tone crossfade taper, and output level curves.
    drive_norm = g.derive("drive_norm", p_clamp(drive * 0.1, 1e-4, 1.0))
    drive_gain = g.derive("drive_gain", 18.0 + 140.0 * p_pow(drive_norm, 1.6))
    tone_blend = g.derive("tone_blend", p_pow(p_clamp(tone * 0.1, 1e-4, 1.0), 0.45))
    lp_weight = g.derive("lp_weight", (1.0 - tone_blend) * 0.64)
    hp_weight = g.derive("hp_weight", tone_blend * 1.36)
    output_gain = g.derive("output_gain", 0.62 * p_db_to_lin(3.0 * (level - 7.0)))

    # Standard E24 passive RC networks (coupling, interstage, LP/HP tilt tone, output buffer).
    pre_hp = rc_highpass_coeffs(r_ohm=20_000.0, c_f=130e-9)  # ~61 Hz input coupling
    mid_hp = rc_highpass_coeffs(r_ohm=130_000.0, c_f=220e-9)  # ~5.6 Hz interstage coupling
    tone_lp = rc_lowpass_coeffs(r_ohm=22_000.0, c_f=620e-12)  # ~11.7 kHz LP leg
    tone_hp = rc_highpass_coeffs(r_ohm=20_000.0, c_f=9.1e-9)  # ~874 Hz HP leg
    post_lp = rc_lowpass_coeffs(r_ohm=10_000.0, c_f=1.1e-9)  # ~14.5 kHz output LPF

    def _fuzz_sub(sb: GraphBuilder, s_in):
        filtered_in = sb.analog_biquad(
            s_in,
            bs2=pre_hp[0],
            bs1=pre_hp[1],
            bs0=pre_hp[2],
            as2=pre_hp[3],
            as1=pre_hp[4],
            as0=pre_hp[5],
            name="pre_bp",
        )
        stage1 = sb.waveshaper(
            filtered_in,
            "asym_tanh",
            attrs={"drive": drive_gain, "bias": 0.0, "norm": -0.81},
            name="st1",
        )
        interstage = sb.analog_biquad(
            stage1,
            bs2=mid_hp[0],
            bs1=mid_hp[1],
            bs0=mid_hp[2],
            as2=mid_hp[3],
            as1=mid_hp[4],
            as0=mid_hp[5],
            name="mid_bp",
        )
        return sb.waveshaper(
            interstage,
            "asym_tanh",
            attrs={"drive": 1.2, "bias": 0.0, "norm": -0.35},
            name="st2",
        )

    x = g.input()
    fuzz_out = g.oversample(x, factor=2, sub_fn=_fuzz_sub, name="os2")
    low_branch = g.analog_biquad(
        fuzz_out,
        bs2=tone_lp[0],
        bs1=tone_lp[1],
        bs0=tone_lp[2],
        as2=tone_lp[3],
        as1=tone_lp[4],
        as0=tone_lp[5],
        name="tone_lp",
    )
    high_branch = g.analog_biquad(
        fuzz_out,
        bs2=tone_hp[0],
        bs1=tone_hp[1],
        bs0=tone_hp[2],
        as2=tone_hp[3],
        as1=tone_hp[4],
        as0=tone_hp[5],
        name="tone_hp",
    )
    toned = g.parallel_sum((low_branch, high_branch), (lp_weight, hp_weight), name="tone_mix")
    smoothed = g.analog_biquad(
        toned,
        bs2=post_lp[0],
        bs1=post_lp[1],
        bs0=post_lp[2],
        as2=post_lp[3],
        as1=post_lp[4],
        as0=post_lp[5],
        name="post_lp",
    )
    return g.build(g.gain(smoothed, output_gain, name="out_lvl"))
