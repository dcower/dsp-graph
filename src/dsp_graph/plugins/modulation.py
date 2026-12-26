"""Modulation, reverb, and pitch Alchemist plugins (`analog_flanger`, `amp_tremolo`, `hall_reverb`, `room_reverb`, `analog_chorus`, `pitch_harmonizer`)."""

from __future__ import annotations

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import p_clamp, p_cond_lt, p_db_to_lin, p_pow
from dsp_graph.core.registry import register_plugin
from dsp_graph.plugins._analog_helpers import (
    INV_SQRT2,
    chebyshev1_lpf_stages,
    first_order_bandpass_coeffs,
    log_pot_taper,
    second_order_lpf_coeffs,
)

# Analog flanger linear delay sweep geometry and coupled loop-filter bandpass center.
_FLANGER_CENTER_MS = 2.50
_FLANGER_SWEEP_MS = 2.00
# Coupled loop HPF tracks geometric-mean bandpass center (~1.47e4 = sqrt(tone_hz * hp_hz)^2).
_FLANGER_LOOP_MID_SQ = 147.0 * 100.0  # Hz^(3/2) coupling scale for gentle anti-mud tracking

# 6th-order 0.1 dB-ripple Chebyshev-I BBD anti-aliasing LPF (fc=9 kHz) + wet bandpass bounds.
_BBD_AA_STAGES_HZ_Q: tuple[tuple[float, float], ...] = chebyshev1_lpf_stages(6, 0.1, 9000.0)
_BBD_BANDPASS_HP_HZ = 12.0
_BBD_BANDPASS_LP_HZ = 2800.0

# Hall reverb pre-delay scales linearly with Hall Size (50% -> 2.5 ms, 100% -> 5.0 ms).
_HALL_SIZE_TO_PREDELAY_MS = 0.05


@register_plugin(
    "analog_flanger",
    domain="spatial",
    summary=(
        "Analog BBD-style stereo/mono flanger with linear sine delay sweep, feedback resonance, "
        "and coupled loop bandpass tone damping (pdc=0)."
    ),
)
def build_analog_flanger() -> DspGraph:
    """Analog stereo/mono flanger pedal built on `ModDelay` (`pdc=0`)."""
    g = GraphBuilder(
        "analog_flanger",
        desc="AlchemistGen Analog Flanger (Modulated Feedback Comb + Coupled Loop Tone Filter)",
        comments=(
            "Parallel dry + linear sine-sweep modulated feedback delay flanger (0.5..4.5 ms)",
            "with bilinear loop LPF, coupled 1st-order HPF, and stereo/mono LFO (pdc=0).",
        ),
        category="spatial",
        u_eps=0.001,
    )
    rate_hz = g.param("rate_hz", "LFO Rate (Hz)", 0.05, 8.0, 0.25, step=0.01)
    depth_pct = g.param("depth_pct", "Depth (%)", 0.0, 100.0, 75.0, step=1.0)
    fb_pct = g.param("feedback_pct", "Feedback (%)", -85.0, 85.0, 45.0, step=1.0)
    tone_hz = g.param("tone_hz", "Tone LPF (Hz)", 800.0, 16000.0, 10000.0, step=50.0)
    wet_pct = g.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 65.0, step=1.0)
    mono_lfo = g.param(
        "mono_lfo",
        "LFO Mode",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Stereo", "Mono"),
    )

    depth_norm = g.derive("depth_norm", p_clamp(depth_pct * 0.01, 0.0, 1.0))
    delay_min_ms = g.derive("delay_min_ms", _FLANGER_CENTER_MS - _FLANGER_SWEEP_MS * depth_norm)
    delay_max_ms = g.derive("delay_max_ms", _FLANGER_CENTER_MS + _FLANGER_SWEEP_MS * depth_norm)
    feedback_gain = g.derive("feedback_gain", p_clamp(fb_pct * 0.01, -0.85, 0.85))
    # Lower LPF tone settings raise the paired HPF slightly to keep feedback from muddying up.
    loop_hp_hz = g.derive(
        "loop_hp_hz",
        _FLANGER_LOOP_MID_SQ / p_pow(p_clamp(tone_hz, 200.0, 16000.0), 0.5),
    )
    wet_gain = g.derive("wet_gain", p_clamp(wet_pct * 0.01, 0.0, 1.0))
    stereo_phase_deg = g.derive("stereo_phase_deg", p_cond_lt(mono_lfo, 0.5, 90.0, 0.0))
    g.bypass_when("p_wet_pct < 0.001")

    x = g.input("stereo")
    lfo = g.lfo(rate_hz, shape="sin", stereo_phase_deg=stereo_phase_deg, name="flng_lfo")
    flanged = g.mod_delay(
        x,
        rate_hz,
        delay_min_ms=delay_min_ms,
        delay_max_ms=delay_max_ms,
        feedback=feedback_gain,
        tone_hz=tone_hz,
        hp_hz=loop_hp_hz,
        lpf_mode="bilinear",
        stereo_phase_deg=stereo_phase_deg,
        lfo_shape="sin",
        sweep="lin",
        max_samples=2048,
        lfo=lfo,
        name="flng",
    )
    return g.build(g.parallel_sum((x, flanged), (1.0, wet_gain), name="mix"))


@register_plugin(
    "amp_tremolo",
    domain="spatial",
    summary=(
        "Optocoupler LDR amplitude tremolo and stereo autopanner with three rectifier "
        "character modes (Tube / Mild / Opto) (pdc=0)."
    ),
)
def build_amp_tremolo() -> DspGraph:
    """Optocoupler LDR amplitude tremolo / autopan pedal built on `LfoTremolo` (`pdc=0`)."""
    g = GraphBuilder(
        "amp_tremolo",
        desc="AlchemistGen Amp Tremolo (Optocoupler LDR Divider + 3 Rectifier Modes)",
        comments=(
            "Half-wave-rectified sine LFO driving a slew-limited optocoupler LDR voltage",
            "divider with 7.5 Hz optical smoothing and selectable stereo phase (pdc=0).",
        ),
        category="spatial",
        u_eps=0.001,
    )
    rate_hz = g.param("rate_hz", "Rate (Hz)", 0.1, 25.0, 3.0, step=0.05)
    depth_pct = g.param("depth_pct", "Depth (%)", 0.0, 100.0, 60.0, step=1.0)
    waveform = g.param("waveform", "Mode (Tube/Mild/Opto)", 0.0, 1.0, 0.0, step=0.02)
    stereo_deg = g.param("stereo_phase_deg", "Stereo Phase (deg)", 0.0, 180.0, 0.0, step=1.0)

    depth_norm = g.derive("depth_norm", p_clamp(depth_pct * 0.01, 0.0, 1.0))
    g.bypass_when("p_depth_pct < 0.001")

    x = g.input("stereo")
    return g.build(
        g.lfo_tremolo(
            x,
            rate_hz,
            depth=depth_norm,
            waveform=waveform,
            stereo_phase_deg=stereo_deg,
            lfo_phase_deg=180.0,
            mode="opto_ldr",
            name="trem",
        )
    )


@register_plugin(
    "hall_reverb",
    domain="spatial",
    summary=(
        "Stereo concert-hall FDN reverb with Jot high-shelf damping, Schroeder input diffusion, "
        "size-scaled pre-delay, and linear dry/wet crossfade (pdc=0)."
    ),
)
def build_hall_reverb() -> DspGraph:
    """Stereo hall reverb built on 8-line `HadamardFDN` (`pdc=0`)."""
    g = GraphBuilder(
        "hall_reverb",
        desc="AlchemistGen Hall Reverb (8-Line Householder FDN Stereo Hall)",
        comments=(
            "Decorrelated 8-line Householder FDN stereo concert-hall reverb with Jot",
            "high-shelf damping, 2-stage allpass diffusion, and modulated tank (pdc=0).",
        ),
        category="spatial",
        u_eps=0.001,
    )
    decay_s = g.param("decay_s", "Decay Time (s)", 0.3, 12.0, 1.5, step=0.05)
    size_pct = g.param("size_pct", "Hall Size (%)", 10.0, 100.0, 50.0, step=1.0)
    hf_damp = g.param("hf_damp_hz", "HF Damping (Hz)", 1200.0, 14000.0, 5200.0, step=50.0)
    wet_pct = g.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 20.0, step=0.5)
    level_db = g.param("level_db", "Output Level (dB)", -18.0, 6.0, 0.0, step=0.1)

    wet_mix = g.derive("wet_mix", p_clamp(wet_pct * 0.01, 0.0, 1.0))
    dry_mix = g.derive("dry_mix", 1.0 - wet_mix)
    pre_delay_ms = g.derive(
        "pre_delay_ms", _HALL_SIZE_TO_PREDELAY_MS * p_clamp(size_pct, 10.0, 100.0)
    )
    hf_decay_ratio = g.derive("hf_decay_ratio", p_clamp(hf_damp / 5500.0, 0.12, 1.25))
    rt60_hi = g.derive("rt60_hi", decay_s * p_pow(hf_decay_ratio, 0.60))
    output_gain = g.derive("output_gain", p_db_to_lin(level_db))
    g.bypass_when("p_wet_pct < 0.001 && abs(p_level_db) < 0.001")

    x = g.input("stereo")
    tail = g.hadamard_fdn(
        x,
        room_gain=1.0,
        n_lines=8,
        rt60=decay_s,
        rt60_hi=rt60_hi,
        damp_hz=5500.0,
        hp_hz=20.0,
        width=1.0,
        pre_delay_ms=pre_delay_ms,
        wet_db=-3.1,
        fdn_lpf_hz=20000.0,
        er_db=-60.0,
        primes=(1223, 1451, 1721, 2039, 2411, 2851, 3371, 3989),
        in_diff_g=0.55,
        mod_depth=24.0,
        mod_rate_hz=0.85,
        in_filter_mode="1pole",
        name="hall8",
    )
    mixed = g.parallel_sum((x, tail), (dry_mix, wet_mix), name="mix")
    return g.build(g.gain(mixed, output_gain, name="out_lvl"))


@register_plugin(
    "room_reverb",
    domain="spatial",
    summary=(
        "Stereo room FDN reverb with adjustable pre-delay, tight decay, input BPF, "
        "Jot high-shelf damping, and linear dry/wet crossfade (pdc=0)."
    ),
)
def build_room_reverb() -> DspGraph:
    """Stereo room reverb built on 8-line `HadamardFDN` (`pdc=0`)."""
    g = GraphBuilder(
        "room_reverb",
        desc="AlchemistGen Room Reverb (8-Line Householder FDN Stereo Room)",
        comments=(
            "Tight 8-line Householder FDN stereo room reverb with input 1-pole BPF,",
            "Jot shelf damping, allpass diffusion, and linear dry/wet crossfade (pdc=0).",
        ),
        category="spatial",
        u_eps=0.001,
    )
    decay_s = g.param("decay_s", "Decay Time (s)", 0.15, 2.5, 0.62, step=0.02)
    pre_ms = g.param("pre_delay_ms", "Pre-Delay (ms)", 0.0, 80.0, 25.0, step=0.5)
    hf_damp = g.param("hf_damp_hz", "HF Damping (Hz)", 1200.0, 14000.0, 5000.0, step=50.0)
    wet_pct = g.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 15.0, step=0.5)
    level_db = g.param("level_db", "Output Level (dB)", -18.0, 6.0, 0.0, step=0.1)

    wet_mix = g.derive("wet_mix", p_clamp(wet_pct * 0.01, 0.0, 1.0))
    dry_mix = g.derive("dry_mix", 1.0 - wet_mix)
    rt60_hi = g.derive("rt60_hi", 0.72 * decay_s)
    output_gain = g.derive("output_gain", p_db_to_lin(level_db))
    g.bypass_when("p_wet_pct < 0.001 && abs(p_level_db) < 0.001")

    x = g.input("stereo")
    tail = g.hadamard_fdn(
        x,
        room_gain=1.0,
        n_lines=8,
        rt60=decay_s,
        rt60_hi=rt60_hi,
        damp_hz=3500.0,
        hp_hz=120.0,
        width=1.0,
        pre_delay_ms=pre_ms,
        wet_db=3.8,
        fdn_lpf_hz=hf_damp,
        er_db=-60.0,
        in_diff_g=0.55,
        mod_depth=8.0,
        mod_rate_hz=0.80,
        in_filter_mode="1pole",
        name="room8",
    )
    mixed = g.parallel_sum((x, tail), (dry_mix, wet_mix), name="mix")
    return g.build(g.gain(mixed, output_gain, name="out_lvl"))


@register_plugin(
    "analog_chorus",
    domain="spatial",
    summary=(
        "Dual-mode stereo BBD analog chorus pedal (Classic BBD / Dual-Filter Mono-Wet) "
        "with triangle LFO modulation and wet tone shaping (pdc=0)."
    ),
)
def build_analog_chorus() -> DspGraph:
    """Dual-mode stereo BBD analog chorus stompbox built on `ModDelay` (`pdc=0`)."""
    g = GraphBuilder(
        "analog_chorus",
        desc="AlchemistGen Analog Chorus (Dual-Mode BBD Modulated Delay + Wet Filters)",
        comments=(
            "Mode 0: Classic warm BBD stereo chorus (6th-order anti-alias LPFs, 108 deg stereo).",
            "Mode 1: Dual-filter mono-wet stereo chorus (passive HPF+2xLPF, L=dry+wet, R=dry).",
        ),
        category="spatial",
        u_eps=0.001,
    )
    rate_hz = g.param("rate_hz", "LFO Rate (Hz)", 0.05, 7.0, 0.6, step=0.01)
    depth_pct = g.param("depth_pct", "Depth (%)", 0.0, 100.0, 70.0, step=1.0)
    low_db = g.param("low_db", "Wet Low Tone (dB)", -12.0, 12.0, 0.0, step=0.2)
    high_db = g.param("high_db", "Wet High Tone (dB)", -12.0, 12.0, 0.0, step=0.2)
    wet_pct = g.param("wet_pct", "Effect Level (%)", 0.0, 100.0, 100.0, step=1.0)
    mono_lfo = g.param(
        "mono_lfo",
        "LFO Mode",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Stereo", "Mono"),
    )
    mode = g.param(
        "mode",
        "Chorus Mode",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Classic BBD", "Dual-Filter Mono-Wet"),
    )

    is_dual_filter = g.derive("is_dual_filter", p_cond_lt(mode, 0.5, 0.0, 1.0))
    is_classic = g.derive("is_classic", 1.0 - is_dual_filter)
    depth_norm = g.derive("depth_norm", p_clamp(depth_pct * 0.01, 0.0, 1.0))
    wet_norm = g.derive("wet_norm", p_clamp(wet_pct * 0.01, 0.0, 1.0))

    # Mode 0 sweeps 5.5 +- 0.99 ms; Mode 1 sweeps around 6.0 ms with gentle center drift.
    classic_mod_ms = g.derive("classic_mod_ms", 0.01 + 0.98 * depth_norm)
    dual_mod_ms = g.derive("dual_mod_ms", 0.05 + 1.08 * depth_norm)
    dual_center_ms = g.derive(
        "dual_center_ms", p_cond_lt(depth_norm, 0.5, 6.0, 6.0 - 0.30 * depth_norm)
    )
    delay_min_ms = g.derive(
        "delay_min_ms",
        is_classic * (5.5 - classic_mod_ms) + is_dual_filter * (dual_center_ms - dual_mod_ms),
    )
    delay_max_ms = g.derive(
        "delay_max_ms",
        is_classic * (5.5 + classic_mod_ms) + is_dual_filter * (dual_center_ms + dual_mod_ms),
    )
    # Classic BBD stereo offset (108 deg asymmetric quadrature for wider shimmer without mono cancellation).
    stereo_phase_deg = g.derive(
        "stereo_phase_deg", is_classic * p_cond_lt(mono_lfo, 0.5, 108.0, 0.0)
    )
    classic_wet_gain = g.derive(
        "classic_wet_gain",
        is_classic * p_cond_lt(wet_norm, 1e-4, 0.0, log_pot_taper(wet_norm, 70.0)),
    )
    dual_wet_gain = g.derive(
        "dual_wet_gain",
        is_dual_filter
        * p_cond_lt(wet_norm, 1e-4, 0.0, p_db_to_lin(2.0) * log_pot_taper(wet_norm, 15.0)),
    )
    wet_hp_hz = g.derive("wet_hp_hz", 100.0 * p_pow(9.0, p_clamp((low_db + 12.0) / 24.0, 0.0, 1.0)))
    wet_lp_hz = g.derive(
        "wet_lp_hz", 1000.0 * p_pow(9.0, p_clamp((high_db + 12.0) / 24.0, 0.0, 1.0))
    )
    # In stereo dual-filter mode, wet sums only into L while R stays pure dry (classic split-stereo BBD).
    right_wet_enable = g.derive("right_wet_enable", p_cond_lt(mono_lfo, 0.5, 0.0, 1.0))
    g.bypass_when("p_wet_pct < 0.001")

    x = g.input("stereo")
    lfo = g.lfo(rate_hz, shape="tri", stereo_phase_deg=stereo_phase_deg, name="bbd_lfo")
    delayed = g.mod_delay(
        x,
        rate_hz,
        delay_min_ms=delay_min_ms,
        delay_max_ms=delay_max_ms,
        feedback=0.0,
        tone_hz=19000.0,
        stereo_phase_deg=stereo_phase_deg,
        lfo_shape="tri",
        sweep="lin",
        max_samples=2048,
        lfo=lfo,
        name="bbd",
    )
    # Mode 0: Warm BBD emphasis + 6th-order anti-alias lowpass + coupling bandpass.
    classic_wet = g.svf(delayed, "bell", 830.0, q=1.0, gain_db=1.5, impl="bq", name="bbd_pk")
    for idx, (fc_hz, q_val) in enumerate(_BBD_AA_STAGES_HZ_Q):
        lp_c = second_order_lpf_coeffs(fc_hz, q_val)
        classic_wet = g.analog_biquad(
            classic_wet,
            bs2=lp_c[0],
            bs1=lp_c[1],
            bs0=lp_c[2],
            as2=lp_c[3],
            as1=lp_c[4],
            as0=lp_c[5],
            name=f"bbd_lp{idx}",
        )
    bp_c = first_order_bandpass_coeffs(hp_hz=_BBD_BANDPASS_HP_HZ, lp_hz=_BBD_BANDPASS_LP_HZ)
    classic_wet = g.analog_biquad(
        classic_wet,
        bs2=bp_c[0],
        bs1=bp_c[1],
        bs0=bp_c[2],
        as2=bp_c[3],
        as1=bp_c[4],
        as0=bp_c[5],
        name="bbd_bp",
    )
    # Mode 1: Passive HPF + Butterworth-like 2x LPF wet filters with L-only wet output in stereo.
    dual_wet = g.svf(delayed, "hp2", wet_hp_hz, q=0.80, impl="bq", name="m1_hp")
    dual_wet = g.svf(dual_wet, "lp2", wet_lp_hz, q=INV_SQRT2, impl="bq", name="m1_lp1")
    dual_wet = g.svf(dual_wet, "lp2", wet_lp_hz, q=INV_SQRT2, impl="bq", name="m1_lp2")
    wet_l, wet_r = g.split_ch(dual_wet, name="m1_sp")
    dual_wet = g.merge_ch(
        wet_l, g.gain(wet_r, right_wet_enable, name="m1_rm"), channels="stereo", name="m1_mg"
    )
    return g.build(
        g.parallel_sum(
            (x, classic_wet, dual_wet), (1.0, classic_wet_gain, dual_wet_gain), name="mix"
        )
    )


@register_plugin(
    "pitch_harmonizer",
    domain="spatial",
    summary=(
        "Dual-voice stereo pitch shifter / octave harmonizer with independent ±24 semitone "
        "shifts, voice level trims, and wet/dry blend (pdc=0)."
    ),
)
def build_pitch_harmonizer() -> DspGraph:
    """Dual-voice real-time stereo pitch shifter and harmonizer built on `PitchShift` (`pdc=0`)."""
    g = GraphBuilder(
        "pitch_harmonizer",
        desc="AlchemistGen Dual-Voice Pitch Harmonizer (2x Hann-Windowed PitchShift + Wet Mix)",
        comments=(
            "Parallel dry + two independent dual-tap Hann-windowed pitch-shift voices (-24..+24 st)",
            "with per-voice dB levels and master wet mix (pdc=0).",
        ),
        category="spatial",
        u_eps=0.001,
    )
    v1_st = g.param("voice1_st", "Voice 1 Shift (st)", -24.0, 24.0, -12.0, step=0.1)
    v1_db = g.param("voice1_db", "Voice 1 Level (dB)", -48.0, 6.0, 0.0, step=0.1)
    v2_st = g.param("voice2_st", "Voice 2 Shift (st)", -24.0, 24.0, 0.0, step=0.1)
    v2_db = g.param("voice2_db", "Voice 2 Level (dB)", -48.0, 6.0, -12.0, step=0.1)
    dry_db = g.param("dry_db", "Dry Level (dB)", -48.0, 6.0, -3.0, step=0.1)
    win_ms = g.param("window_ms", "Window (ms)", 15.0, 80.0, 36.0, step=1.0)
    wet_pct = g.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 100.0, step=0.5)
    _notes = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "Bb", "B")
    scale_mode = g.param(
        "scale_mode",
        "Scale Mode",
        0.0,
        2.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Chromatic", "Major", "Minor"),
    )
    scale_root = g.param(
        "scale_root", "Scale Root", 0.0, 11.0, 0.0, step=1.0, learnable=False, enum_labels=_notes
    )
    v1_dia = g.param(
        "voice1_diatonic", "Voice 1 Diatonic Steps", -7.0, 7.0, -7.0, step=1.0, learnable=False
    )
    v2_dia = g.param(
        "voice2_diatonic", "Voice 2 Diatonic Steps", -7.0, 7.0, 0.0, step=1.0, learnable=False
    )

    wet_factor = g.derive("wet_factor", p_clamp(wet_pct * 0.01, 0.0, 1.0))
    dry_gain = g.derive("dry_gain", p_db_to_lin(dry_db))
    v1_gain = g.derive("v1_gain", p_db_to_lin(v1_db) * wet_factor)
    v2_gain = g.derive("v2_gain", p_db_to_lin(v2_db) * wet_factor)

    x = g.input("stereo")
    v1, v2 = (
        g.pitch_shift(
            x,
            st,
            window_ms=win_ms,
            max_samples=4096,
            scale_mode=scale_mode,
            scale_root=scale_root,
            diatonic_step=dia,
            name=nm,
        )
        for st, dia, nm in ((v1_st, v1_dia, "v1"), (v2_st, v2_dia, "v2"))
    )
    return g.build(g.parallel_sum((x, v1, v2), (dry_gain, v1_gain, v2_gain), name="mix"))
