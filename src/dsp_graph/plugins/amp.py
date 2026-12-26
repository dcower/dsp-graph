"""Guitar amplifier and preamp Alchemist plugins."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import p_clamp, p_cond_lt, p_db_to_lin, p_pow
from dsp_graph.core.registry import register_plugin
from dsp_graph.plugins._amp_physical import (
    PhysicalTubeAmp3Spec,
    TriodeStageSpec,
    build_physical_tube_amp_3stage,
)
from dsp_graph.plugins._analog_helpers import INV_SQRT2, exp_taper, rc_corner_hz

_TWO_PI = 2.0 * math.pi


def _synth_4x12_cab_ir(length: int = 512, sr: float = 48000.0) -> tuple[float, ...]:
    """Procedurally generate a clean closed-back 4x12 guitar speaker cabinet impulse response."""
    # Minimum-phase-like damped modal sum representing 12" speaker cone + closed-back enclosure:
    # cabinet thump (105 Hz), body (240 Hz), midrange voice (880 Hz, 1.75 kHz), cone breakup (3.2 kHz),
    # plus short damped baffle/grille early reflections.
    modes: tuple[tuple[float, float, float, float], ...] = (
        (105.0, 260.0, 0.42, 0.0),
        (235.0, 420.0, 0.28, 0.35),
        (540.0, 620.0, -0.18, 0.8),
        (920.0, 780.0, 0.26, 0.15),
        (1780.0, 950.0, 0.34, 0.55),
        (2850.0, 1350.0, 0.24, 1.1),
        (4150.0, 2100.0, -0.14, 0.4),
    )
    raw = [0.0] * length
    for n in range(length):
        t = n / sr
        v = 0.0
        for freq, damp, amp, ph in modes:
            v += amp * math.exp(-damp * t) * math.sin(_TWO_PI * freq * t + ph)
        # Apply smooth raised-cosine fade-out on the last 32 samples to guarantee clean truncation
        if n >= length - 32:
            u = (length - 1 - n) / 31.0
            v *= 0.5 - 0.5 * math.cos(math.pi * u)
        raw[n] = v
    # Add short closed-back enclosure early reflections (0.6 ms, 1.4 ms, 2.5 ms)
    taps = list(raw)
    for delay_samps, refl_g in ((29, -0.22), (67, 0.16), (119, -0.11), (181, 0.07)):
        for n in range(delay_samps, length):
            taps[n] += refl_g * raw[n - delay_samps]
    # Gentle 1-pole HF smoothing (~5.2 kHz) modeling speaker voice-coil inductance & cone mass
    a_lp = math.exp(-_TWO_PI * 5200.0 / sr)
    y_lp = 0.0
    for n in range(length):
        y_lp = (1.0 - a_lp) * taps[n] + a_lp * y_lp
        taps[n] = y_lp
    # Normalize to unity RMS spectral gain around guitar midrange (~1 kHz)
    energy = math.sqrt(sum(v * v for v in taps) + 1e-18)
    scale = 0.45 / energy
    return tuple(v * scale for v in taps)


def build_cab_sim_with_ir(
    ir_taps: Sequence[float],
    *,
    name: str = "cab_sim",
    desc: str = "AlchemistGen Guitar Cabinet Simulator (UPOLA FIR + Mic/Resonance Shaping)",
    block_size: int = 128,
    ir_taps_r: Sequence[float] | None = None,
) -> DspGraph:
    """Build a differentiable guitar cabinet simulator using any custom FIR impulse response."""
    g = GraphBuilder(
        name,
        desc=desc,
        comments=(
            "Uniform Partitioned Overlap-Add FIR cabinet convolution followed by",
            "differentiable speaker resonance, voice-coil presence, mic edge/proximity,",
            f"and sub/fizz filtering (pdc={block_size}).",
        ),
        category="track",
        u_eps=0.0005,
    )
    res_db = g.param("resonance_db", "Cab Resonance (dB)", -6.0, 9.0, 0.0, step=0.1)
    pres_db = g.param("presence_db", "Speaker Presence (dB)", -6.0, 6.0, 0.0, step=0.1)
    mic_edge = g.param("mic_edge", "Mic Center-to-Edge", 0.0, 10.0, 5.0, step=0.1)
    mic_dist = g.param("mic_dist", "Mic Distance", 0.0, 10.0, 0.0, step=0.1)
    hpf_hz = g.param("hpf_hz", "Low-Cut HPF (Hz)", 20.0, 250.0, 75.0, step=1.0)
    lpf_hz = g.param("lpf_hz", "High-Cut LPF (Hz)", 3000.0, 16000.0, 8500.0, step=50.0)
    level_db = g.param("level_db", "Output Level (dB)", -18.0, 12.0, 0.0, step=0.1)

    # Mic center-to-edge shifts a gentle high-shelf around 2.2 kHz (-5 dB edge to +5 dB cap)
    edge_db = g.derive("edge_db", (5.0 - mic_edge) * 1.0)
    # Mic distance reduces close-mic proximity bass around 140 Hz (0 to -10 dB)
    prox_db = g.derive("prox_db", -1.0 * mic_dist)
    out_gain = g.derive("out_gain", p_db_to_lin(level_db))
    hp_on = g.derive("hp_on", p_cond_lt(hpf_hz, 20.5, 0.0, 1.0))
    hp_off = g.derive("hp_off", 1.0 - hp_on)
    lp_on = g.derive("lp_on", p_cond_lt(lpf_hz, 15999.0, 1.0, 0.0))
    lp_off = g.derive("lp_off", 1.0 - lp_on)

    x = g.input()
    y = g.fir_conv(x, ir_taps, taps_r=ir_taps_r, block_size=block_size, name="cab_ir")
    y = g.svf(y, "bell", 105.0, q=1.6, gain_db=res_db, impl="bq", name="cab_res")
    y = g.svf(y, "ls", 140.0, q=INV_SQRT2, gain_db=prox_db, impl="bq", name="mic_prox")
    y = g.svf(y, "hs", 2200.0, q=INV_SQRT2, gain_db=edge_db, impl="bq", name="mic_edge_sh")
    y = g.svf(y, "hs", 3200.0, q=INV_SQRT2, gain_db=pres_db, impl="bq", name="spk_pres")
    y_hp = g.svf(y, "hp2", hpf_hz, q=INV_SQRT2, impl="bq", name="cab_hp")
    y = g.parallel_sum((y, y_hp), (hp_off, hp_on), name="hp_byp")
    y_lp = g.svf(y, "lp2", lpf_hz, q=INV_SQRT2, impl="bq", name="cab_lp")
    y = g.parallel_sum((y, y_lp), (lp_off, lp_on), name="lp_byp")
    return g.build(g.gain(y, out_gain, name="out_lvl"))


@register_plugin(
    "cab_sim",
    domain="saturation",
    summary=(
        "UPOLA FIR guitar speaker cabinet simulator with differentiable cabinet resonance, "
        "mic center-to-edge/proximity shaping, and HPF/LPF filters (pdc=128)."
    ),
)
def build_cab_sim() -> DspGraph:
    """Built-in synthetic 4x12 speaker cabinet simulator (`pdc=128`)."""
    return build_cab_sim_with_ir(
        _synth_4x12_cab_ir(512, sr=48000.0), name="cab_sim", block_size=128
    )


# Physical Koren 12AX7 + E24 RC parameters for a 3-stage high-gain tube head.
_HIGH_GAIN_SPEC = PhysicalTubeAmp3Spec(
    name="high_gain_amp",
    desc="AlchemistGen High-Gain Tube Amp Head (4x OS Koren 12AX7 + E24 RC + FMV Tone Stack)",
    comment="High-gain cascaded Koren 12AX7 tube guitar amplifier head with bright-cap drive.",
    default_drive=1.0,
    os_factor=4,
    in_hp_r=1.0e6,
    in_hp_c=2.4e-9,
    in_lp_r=100_000.0,
    in_lp_c=3.0e-10,
    st1=TriodeStageSpec(
        r_plate_ohm=91_000.0,
        r_cathode_ohm=2_000.0,
        v_bplus=300.0,
        r_stopper_ohm=33_000.0,
        r_grid_ohm=1.0e6,
        c_couple_f=0.0,
        in_scale=1.57,
        out_scale=0.074,
        dc_hp_hz=10.0,
    ),
    st2=TriodeStageSpec(
        r_plate_ohm=91_000.0,
        r_cathode_ohm=1_500.0,
        v_bplus=300.0,
        r_stopper_ohm=43_000.0,
        r_grid_ohm=1.0e6,
        c_couple_f=0.0,
        in_scale=3.20,
        out_scale=0.055,
        dc_hp_hz=10.0,
    ),
    st3=TriodeStageSpec(
        r_plate_ohm=82_000.0,
        r_cathode_ohm=1_800.0,
        v_bplus=300.0,
        r_stopper_ohm=91_000.0,
        r_grid_ohm=1.0e6,
        c_couple_f=0.0,
        in_scale=2.07,
        out_scale=0.015,
        dc_hp_hz=10.0,
    ),
    bright_drive_network="rc_shelf",
    br_hp_r=1.0e6,
    br_hp_c=1.6e-9,
    br_r_ohm=100_000.0,
    br_c_f=8.2e-10,
    g0_lo=0.60,
    g1_lo=11.3,
    br_hi=9.42,
    drv_exp=1.44,
    lp1_r=100_000.0,
    lp1_c=3.3e-10,
    hp2_r=1.0e6,
    hp2_c=1.2e-8,
    lp2_r=100_000.0,
    lp2_c=5.6e-10,
    hp3_r=1.0e6,
    hp3_c=3.3e-8,
    lp3_r=100_000.0,
    lp3_c=2.4e-10,
    r1=39_000.0,
    r2=2.2e6,
    r3=30_000.0,
    r4=220_000.0,
    c1=2.4e-10,
    c2=6.8e-9,
    c3=3.3e-8,
    pb=1.3,
    pm=1.0,
    pt=1.75,
    bass_log_ratio=15.0,
    vol_slope=1.08,
    audio_taper_vol=True,
    pa_ceil=0.584,
    post_scale=0.676,
    use_pa_sag=False,
    pa_lp_r=None,
    pa_lp_c=None,
    pres_r_ohm=10_000.0,
    pres_c_f=2.0e-8,
    pres_db=4.28,
    cath_ls_hz=rc_corner_hz(10_000.0, 5.1e-8),
    cath_ls_q=0.47,
    cath_ls_db=0.64,
)


@register_plugin(
    "high_gain_amp",
    domain="saturation",
    summary=(
        "4x HIIR OS high-gain cascaded Koren 12AX7 tube preamp with E24 RC coupling, bright-cap "
        "drive, passive 3rd-order FMV tone stack, soft-clipped power stage, and presence (pdc=5)."
    ),
)
def build_high_gain_amp() -> DspGraph:
    """High-gain tube guitar amplifier head (Koren 12AX7 + E24 RC + FMV + PA, `pdc=5`)."""
    return build_physical_tube_amp_3stage(_HIGH_GAIN_SPEC)


# Resonant inductor wah sweep bounds (heel -> toe) and 2nd-harmonic inductor nonlinearity.
_WAH_F_MIN_HZ = 425.0
_WAH_F_MAX_HZ = 2140.0
_WAH_Q_HEEL = 9.0
_WAH_Q_TOE = 2.3
_WAH_PEAK_HEEL_DB = 39.0
_WAH_PEAK_TOE_DB = 26.0
_WAH_POST_HEEL = 0.12
_WAH_POST_TOE = 0.56
_WAH_H2_HP_HZ = 300.0
_WAH_H2_MIX = 0.1
_WAH_POT_TAPER_BASE = 56.0


@register_plugin(
    "wah_pedal",
    domain="saturation",
    summary=(
        "Inductor-topology swept resonant wah pedal with quadratic 2nd-harmonic saturation "
        "and wet/dry blend (pdc=0)."
    ),
)
def build_wah_pedal() -> DspGraph:
    """Swept resonant inductor wah pedal with 2nd-harmonic saturation (`pdc=0`)."""
    g = GraphBuilder(
        "wah_pedal",
        desc="AlchemistGen Resonant Inductor Wah Pedal (Analog RLC + 2nd-Harmonic Tap)",
        comments=(
            "Continuous-time swept 2nd-order inductor wah filter (425 Hz to 2.14 kHz)",
            "with a 300 Hz high-passed quadratic 2nd-harmonic saturation blend (pdc=0).",
        ),
        category="track",
        u_eps=0.0005,
    )
    pedal = g.param("pedal", "Pedal Sweep", 0.0, 10.0, 5.0, step=0.05)
    mix_pct = g.param("mix_pct", "Wet Mix (%)", 0.0, 100.0, 100.0, step=1.0)
    level_db = g.param("level_db", "Output Level (dB)", -12.0, 12.0, 0.0, step=0.1)

    pedal_norm = g.derive("pedal_norm", p_clamp(pedal * 0.1, 0.0, 1.0))
    # Single log-taper potentiometer drives sweep frequency, damping Q, and inductor gain.
    pot_taper = g.derive("pot_taper", exp_taper(pedal_norm, _WAH_POT_TAPER_BASE))
    q_taper = g.derive("q_taper", p_pow(p_clamp(pot_taper, 1e-6, 1.0), 0.60))

    peak_db = g.derive(
        "peak_db", _WAH_PEAK_HEEL_DB + (_WAH_PEAK_TOE_DB - _WAH_PEAK_HEEL_DB) * pot_taper
    )
    peak_gain = g.derive("peak_gain", p_db_to_lin(peak_db))
    center_hz = g.derive("center_hz", _WAH_F_MIN_HZ + (_WAH_F_MAX_HZ - _WAH_F_MIN_HZ) * pot_taper)
    q_factor = g.derive("q_factor", _WAH_Q_HEEL + (_WAH_Q_TOE - _WAH_Q_HEEL) * q_taper)
    post_gain = g.derive("post_gain", _WAH_POST_HEEL + (_WAH_POST_TOE - _WAH_POST_HEEL) * pot_taper)

    w0 = g.derive("w0", _TWO_PI * center_hz)
    w0_sq = g.derive("w0_sq", w0 * w0)
    den_s1 = g.derive("den_s1", w0 / q_factor)
    num_s1 = g.derive("num_s1", post_gain * w0 * peak_gain / q_factor)
    num_s0 = g.derive("num_s0", post_gain * w0_sq)
    wet_mix = g.derive("wet_mix", p_clamp(mix_pct * 0.01, 0.0, 1.0))
    dry_mix = g.derive("dry_mix", 1.0 - wet_mix)
    output_gain = g.derive("output_gain", p_db_to_lin(level_db))

    x = g.input()
    resonant = g.analog_biquad(
        x, bs2=post_gain, bs1=num_s1, bs0=num_s0, as2=1.0, as1=den_s1, as0=w0_sq, name="rlc"
    )
    harmonic_sq = g.mod_gain(resonant, resonant, name="ind_sq")
    harmonic_hp = g.analog_biquad(
        harmonic_sq,
        bs2=0.0,
        bs1=1.0,
        bs0=0.0,
        as2=0.0,
        as1=1.0,
        as0=_TWO_PI * _WAH_H2_HP_HZ,
        name="ind_hp",
    )
    wah_out = g.parallel_sum((resonant, harmonic_hp), (1.0, _WAH_H2_MIX), name="wah_sum")
    mixed = g.parallel_sum((x, wah_out), (dry_mix, wet_mix), name="mix")
    return g.build(g.gain(mixed, output_gain, name="out_lvl"))
