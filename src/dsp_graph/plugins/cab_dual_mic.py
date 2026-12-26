"""Dual-mic movable-placement guitar cabinet simulator (`dual_mic_cab`)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import p_cond_lt, p_db_to_lin, p_max
from dsp_graph.core.registry import register_plugin
from dsp_graph.plugins._analog_helpers import INV_SQRT2

_TWO_PI = 2.0 * math.pi
_SPEED_OF_SOUND_M_S = 343.0
# 0..10 distance knob spans 0..30 cm -> 30.0 / 343.0 ms per unit.
_MS_PER_DIST_UNIT = 30.0 / _SPEED_OF_SOUND_M_S
_MAX_ANGLE_DEG = 45.0


def _synth_zone_ir(
    modes: Sequence[tuple[float, float, float, float]],
    reflections: Sequence[tuple[int, float]],
    lp_hz: float,
    *,
    length: int = 512,
    sr: float = 48000.0,
) -> tuple[float, ...]:
    raw = [0.0] * length
    for n in range(length):
        t = n / sr
        v = 0.0
        for freq, damp, amp, ph in modes:
            v += amp * math.exp(-damp * t) * math.sin(_TWO_PI * freq * t + ph)
        if n >= length - 32:
            u = (length - 1 - n) / 31.0
            v *= 0.5 - 0.5 * math.cos(math.pi * u)
        raw[n] = v
    taps = list(raw)
    for delay_samps, refl_g in reflections:
        for n in range(delay_samps, length):
            taps[n] += refl_g * raw[n - delay_samps]
    a_lp = math.exp(-_TWO_PI * lp_hz / sr)
    y_lp = 0.0
    for n in range(length):
        y_lp = (1.0 - a_lp) * taps[n] + a_lp * y_lp
        taps[n] = y_lp
    energy = math.sqrt(sum(v * v for v in taps) + 1e-18)
    scale = 0.45 / energy
    return tuple(v * scale for v in taps)


def _synth_cab_mic_grid(
    voicing: str,
    *,
    length: int = 512,
    sr: float = 48000.0,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Synthesize 4 phase-aligned `(cap_close, edge_close, cap_far, edge_far)` speaker IRs."""
    if voicing == "dynamic":
        base_modes = (
            (105.0, 260.0, 0.36, 0.0),
            (235.0, 420.0, 0.25, 0.35),
            (540.0, 620.0, -0.17, 0.8),
            (920.0, 780.0, 0.26, 0.15),
            (1780.0, 950.0, 0.36, 0.55),
            (2850.0, 1300.0, 0.32, 1.1),
            (4150.0, 1950.0, -0.22, 0.4),
        )
        lp_cap, lp_edge = 6200.0, 3900.0
    elif voicing == "ribbon":
        base_modes = (
            (110.0, 240.0, 0.52, 0.0),
            (220.0, 380.0, 0.34, 0.30),
            (510.0, 580.0, -0.15, 0.75),
            (880.0, 740.0, 0.24, 0.15),
            (1620.0, 980.0, 0.24, 0.55),
            (2550.0, 1450.0, 0.15, 1.05),
            (3700.0, 2250.0, -0.09, 0.4),
        )
        lp_cap, lp_edge = 4600.0, 3100.0
    else:
        raise ValueError(f"Unknown synthetic cab mic voicing: {voicing!r}")

    close_refl = ((29, -0.18), (67, 0.12), (119, -0.08))
    far_refl = ((58, -0.24), (103, 0.18), (157, -0.13), (217, 0.09))

    def _variant(edge: bool, far: bool) -> tuple[float, ...]:
        modes = []
        for idx, (freq, damp, amp, ph) in enumerate(base_modes):
            if edge:
                # Edge emphasizes enclosure body/low-mids and attenuates dust-cap cone breakup.
                wt = 1.25 if idx <= 1 else (0.95 if idx <= 3 else (0.52 if idx == 4 else 0.32))
                f_shift = 0.96 if idx >= 4 else 1.0
                ph_shift = 0.25 if idx >= 4 else 0.0
            else:
                wt, f_shift, ph_shift = 1.0, 1.0, 0.0
            if far and idx == 0:
                wt *= 0.68  # Pull back reduces near-field proximity bump
            elif far and idx >= 3:
                wt *= 0.92
            modes.append((freq * f_shift, damp, amp * wt, ph + ph_shift))
        lp_hz = (lp_edge if edge else lp_cap) * (0.92 if far else 1.0)
        return _synth_zone_ir(modes, far_refl if far else close_refl, lp_hz, length=length, sr=sr)

    return (
        _variant(edge=False, far=False),
        _variant(edge=True, far=False),
        _variant(edge=False, far=True),
        _variant(edge=True, far=True),
    )


def build_dual_mic_cab_with_grids(
    grid_a: Sequence[Sequence[float]],
    grid_b: Sequence[Sequence[float]],
    *,
    name: str = "dual_mic_cab",
    desc: str = (
        "AlchemistGen Dual-Mic Movable Cabinet Simulator (2x2 MorphFIR + Angle EQ + ToF Delay)"
    ),
    block_size: int = 128,
) -> DspGraph:
    """Build a differentiable dual-mic cabinet simulator from two 4-IR `(cap_c, edge_c, cap_f, edge_f)` grids."""
    if len(grid_a) != 4 or len(grid_b) != 4:
        raise ValueError("grid_a and grid_b must each contain 4 basis IRs (cap/edge x close/far)")
    g = GraphBuilder(
        name,
        desc=desc,
        comments=(
            "Dual-mic cabinet simulator with 2x2 bilinear FIR morphing (cap-edge x close-far),",
            "off-axis angle filtering, min-subtracted acoustic ToF delay, and phase flip",
            f"(pdc={block_size}).",
        ),
        category="track",
        u_eps=0.0005,
    )
    a_pos = g.param("mic_a_pos", "Mic A Cap-to-Edge", 0.0, 10.0, 2.5, step=0.1)
    a_dist = g.param("mic_a_dist", "Mic A Distance", 0.0, 10.0, 1.0, step=0.1)
    a_ang = g.param("mic_a_angle", "Mic A Angle (deg)", 0.0, 45.0, 0.0, step=0.5)
    b_pos = g.param("mic_b_pos", "Mic B Cap-to-Edge", 0.0, 10.0, 6.5, step=0.1)
    b_dist = g.param("mic_b_dist", "Mic B Distance", 0.0, 10.0, 2.0, step=0.1)
    b_ang = g.param("mic_b_angle", "Mic B Angle (deg)", 0.0, 45.0, 0.0, step=0.5)
    blend = g.param("mic_blend", "Mic A/B Blend (%)", 0.0, 100.0, 35.0, step=0.5)
    res_db = g.param("resonance_db", "Cab Resonance (dB)", -6.0, 9.0, 0.0, step=0.1)
    hpf_hz = g.param("hpf_hz", "Low-Cut HPF (Hz)", 20.0, 250.0, 70.0, step=1.0)
    lpf_hz = g.param("lpf_hz", "High-Cut LPF (Hz)", 3000.0, 16000.0, 9500.0, step=50.0)
    level_db = g.param("level_db", "Output Level (dB)", -18.0, 12.0, 0.0, step=0.1)
    b_phase = g.param(
        "mic_b_phase",
        "Mic B Polarity",
        0.0,
        1.0,
        0.0,
        step=1.0,
        learnable=False,
        enum_labels=("Normal", "Invert"),
    )

    ax = g.derive("ax", a_pos * 0.1)
    ad = g.derive("ad", a_dist * 0.1)
    aw_cc = g.derive("aw_cc", (1.0 - ax) * (1.0 - ad))
    aw_ec = g.derive("aw_ec", ax * (1.0 - ad))
    aw_cf = g.derive("aw_cf", (1.0 - ax) * ad)
    aw_ef = g.derive("aw_ef", ax * ad)
    a_ang_n = g.derive("a_ang_n", a_ang * (1.0 / _MAX_ANGLE_DEG))
    a_hs_db = g.derive("a_hs_db", -6.0 * a_ang_n)
    a_mid_db = g.derive("a_mid_db", -4.0 * a_ang_n)

    bx = g.derive("bx", b_pos * 0.1)
    bd = g.derive("bd", b_dist * 0.1)
    bw_cc = g.derive("bw_cc", (1.0 - bx) * (1.0 - bd))
    bw_ec = g.derive("bw_ec", bx * (1.0 - bd))
    bw_cf = g.derive("bw_cf", (1.0 - bx) * bd)
    bw_ef = g.derive("bw_ef", bx * bd)
    b_ang_n = g.derive("b_ang_n", b_ang * (1.0 / _MAX_ANGLE_DEG))
    b_hs_db = g.derive("b_hs_db", -6.0 * b_ang_n)
    b_mid_db = g.derive("b_mid_db", -4.0 * b_ang_n)

    # Min-subtracted relative acoustic time-of-flight delay (0 extra delay when equidistant).
    delay_a_ms = g.derive("delay_a_ms", p_max(0.0, (a_dist - b_dist) * _MS_PER_DIST_UNIT))
    delay_b_ms = g.derive("delay_b_ms", p_max(0.0, (b_dist - a_dist) * _MS_PER_DIST_UNIT))

    blend_b = g.derive("blend_b", blend * 0.01)
    gain_a = g.derive("gain_a", 1.0 - blend_b)
    gain_b = g.derive("gain_b", p_cond_lt(b_phase, 0.5, blend_b, -blend_b))
    out_gain = g.derive("out_gain", p_db_to_lin(level_db))
    hp_on = g.derive("hp_on", p_cond_lt(hpf_hz, 20.5, 0.0, 1.0))
    hp_off = g.derive("hp_off", 1.0 - hp_on)
    lp_on = g.derive("lp_on", p_cond_lt(lpf_hz, 15999.0, 1.0, 0.0))
    lp_off = g.derive("lp_off", 1.0 - lp_on)

    x = g.input()
    ma = g.morph_fir_conv(x, grid_a, (aw_cc, aw_ec, aw_cf, aw_ef), block_size=block_size, name="ma")
    ma = g.svf(ma, "hs", 4500.0, q=INV_SQRT2, gain_db=a_hs_db, impl="bq", name="ma_hs")
    ma = g.svf(ma, "bell", 550.0, q=1.0, gain_db=a_mid_db, impl="bq", name="ma_mid")
    ma = g.frac_delay(ma, delay_a_ms, fb=0.0, max_samples=128, name="ma_tof")

    mb = g.morph_fir_conv(x, grid_b, (bw_cc, bw_ec, bw_cf, bw_ef), block_size=block_size, name="mb")
    mb = g.svf(mb, "hs", 4500.0, q=INV_SQRT2, gain_db=b_hs_db, impl="bq", name="mb_hs")
    mb = g.svf(mb, "bell", 550.0, q=1.0, gain_db=b_mid_db, impl="bq", name="mb_mid")
    mb = g.frac_delay(mb, delay_b_ms, fb=0.0, max_samples=128, name="mb_tof")

    y = g.parallel_sum((ma, mb), (gain_a, gain_b), name="mic_sum")
    y = g.svf(y, "bell", 105.0, q=1.6, gain_db=res_db, impl="bq", name="cab_res")
    y_hp = g.svf(y, "hp2", hpf_hz, q=INV_SQRT2, impl="bq", name="cab_hp")
    y = g.parallel_sum((y, y_hp), (hp_off, hp_on), name="hp_byp")
    y_lp = g.svf(y, "lp2", lpf_hz, q=INV_SQRT2, impl="bq", name="cab_lp")
    y = g.parallel_sum((y, y_lp), (lp_off, lp_on), name="lp_byp")
    return g.build(g.gain(y, out_gain, name="out_lvl"))


@register_plugin(
    "dual_mic_cab",
    domain="saturation",
    summary=(
        "Dual-mic movable-placement cabinet simulator with 2x2 bilinear FIR morphing, "
        "off-axis angle EQ, acoustic time-of-flight delay, and polarity flip (pdc=128)."
    ),
)
def build_dual_mic_cab() -> DspGraph:
    """Built-in synthetic dynamic + ribbon dual-mic movable cabinet simulator (`pdc=128`)."""
    return build_dual_mic_cab_with_grids(
        _synth_cab_mic_grid("dynamic", length=512, sr=48000.0),
        _synth_cab_mic_grid("ribbon", length=512, sr=48000.0),
        name="dual_mic_cab",
        block_size=128,
    )
