"""Shared physical-unit s-domain filter and potentiometer taper helpers for analog plugins."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from dsp_graph.core.params import Val, p_clamp, p_cond_lt, p_pow

if TYPE_CHECKING:
    from dsp_graph.builder import GraphBuilder
    from dsp_graph.core.graph import Signal

_TWO_PI = 2.0 * math.pi
INV_SQRT2 = math.sqrt(0.5)


def butterworth_q(order: int) -> tuple[float, ...]:
    """Return biquad section Q factors for an even-order Butterworth cascade."""
    if order < 2 or order % 2 != 0:
        raise ValueError(f"Butterworth cascade expects an even order >= 2, got {order}")
    return tuple(
        1.0 / (2.0 * math.cos(math.pi * (2 * k + 1) / (2 * order))) for k in range(order // 2)
    )


def rc_corner_hz(r_ohm: float, c_f: float) -> float:
    """Return the -3 dB corner frequency (Hz) for a first-order RC network."""
    if r_ohm <= 0.0 or c_f <= 0.0:
        raise ValueError(f"Expected positive R and C, got r_ohm={r_ohm}, c_f={c_f}")
    return 1.0 / (_TWO_PI * r_ohm * c_f)


def exp_taper(norm: Val, ratio: float) -> Val:
    """Standard exponential/audio-taper curve mapping ``norm in [0, 1]`` to ``[0, 1]``."""
    return (p_pow(ratio, norm) - 1.0) / (ratio - 1.0)


def log_pot_taper(norm: Val, ratio: float, *, floor: float = 0.01) -> Val:
    """Audio-taper potentiometer law with physical end-stop resistance (default 1% floor)."""
    return exp_taper(p_clamp(norm, 0.0, 1.0), ratio) * 0.98 + floor


def log_pot_taper_scalar(norm: float, ratio: float, *, floor: float = 0.01) -> float:
    """Scalar compile-time companion to :func:`log_pot_taper` for reference-point scaling."""
    u = max(0.0, min(1.0, float(norm)))
    return ((ratio**u - 1.0) / (ratio - 1.0)) * 0.98 + floor


def chebyshev1_lpf_stages(
    order: int, ripple_db: float, fc_hz: float
) -> tuple[tuple[float, float], ...]:
    """Return analog Chebyshev Type-I lowpass biquad stages ``(fc_k_hz, q_k)`` high-Q first."""
    if order < 2 or order % 2 != 0:
        raise ValueError(f"Chebyshev-I cascade expects an even order >= 2, got {order}")
    eps = math.sqrt(10.0 ** (ripple_db / 10.0) - 1.0)
    mu = math.asinh(1.0 / eps) / order
    sinh_mu, cosh_mu = math.sinh(mu), math.cosh(mu)
    stages: list[tuple[float, float]] = []
    for k in range(order // 2):
        theta = math.pi * (2 * k + 1) / (2 * order)
        re = -sinh_mu * math.sin(theta)
        im = cosh_mu * math.cos(theta)
        radius = math.hypot(re, im)
        stages.append((fc_hz * radius, radius / (-2.0 * re)))
    stages.sort(key=lambda item: item[0], reverse=True)
    return tuple(stages)


def tone_pot(g: GraphBuilder, key: str, param: Val, exp_v: float, log_ratio: float) -> Val:
    """Derive a tone-stack pot taper (audio-taper log pot when ``log_ratio > 1``, else ``x^exp``)."""
    if log_ratio > 1.0:
        return g.derive(key, log_pot_taper(param * 0.1, log_ratio))
    return g.derive(key, p_pow(p_clamp(param * 0.1, 1e-4, 1.0), exp_v))


def bright_cap_drive_coeffs(
    g: GraphBuilder,
    drive_pot: Val,
    *,
    pot_ohm: float = 1e6,
    series_r_ohm: float = 100e3,
    bright_cap_f: float = 1.2e-10,
    gain_scale: float = 1.0,
    eps: float = 1e-6,
    prefix: str = "drv",
) -> tuple[Val, Val, Val]:
    """Derive 1st-order bright-cap drive pot divider coeffs ``(bs1, bs0, as0)`` on ``g``."""
    r_lo = g.derive(f"{prefix}_r_lo", drive_pot * pot_ohm)
    r_hi = g.derive(f"{prefix}_r_hi", pot_ohm - r_lo)
    den_s1 = g.derive(f"{prefix}_den_s1", r_hi * (series_r_ohm + r_lo) * bright_cap_f + eps)
    num_s1 = g.derive(
        f"{prefix}_num_s1",
        (gain_scale * drive_pot * r_hi * (bright_cap_f * pot_ohm)) / den_s1,
    )
    num_s0 = g.derive(f"{prefix}_num_s0", (gain_scale * drive_pot * pot_ohm) / den_s1)
    den_s0 = g.derive(f"{prefix}_den_s0", (pot_ohm + series_r_ohm) / den_s1)
    return (num_s1, num_s0, den_s0)


def add_bright_cap_drive(
    g: GraphBuilder,
    x: Signal,
    drive_pot: Val,
    *,
    pot_ohm: float = 1e6,
    series_r_ohm: float = 100e3,
    bright_cap_f: float = 1.2e-10,
    gain_scale: float = 1.0,
    eps: float = 1e-6,
    prefix: str = "drv",
    name: str = "drv_br",
) -> Signal:
    """Insert a 1st-order bright-cap drive potentiometer divider (`AnalogBiquad`)."""
    num_s1, num_s0, den_s0 = bright_cap_drive_coeffs(
        g,
        drive_pot,
        pot_ohm=pot_ohm,
        series_r_ohm=series_r_ohm,
        bright_cap_f=bright_cap_f,
        gain_scale=gain_scale,
        eps=eps,
        prefix=prefix,
    )
    return g.analog_biquad(
        x, bs2=0.0, bs1=num_s1, bs0=num_s0, as2=0.0, as1=1.0, as0=den_s0, name=name
    )


def add_baxandall_eq(
    g: GraphBuilder,
    x: Signal,
    *,
    bass_lin: Val,
    treble_lin: Val,
    wp_bass: Val,
    wz_bass: Val,
    wp_treble: Val,
    wz_treble: Val,
    bass_scale: bool = False,
    prefix: str = "bax",
    name: str = "bax_eq",
) -> Signal:
    """Insert a 2nd-order continuous-time Baxandall shelving tone stack (`AnalogBiquad`)."""
    den_s0 = g.derive(f"{prefix}_den_s0", wp_treble * wp_bass)
    hf_gain = (
        g.derive(f"{prefix}_hf_gain", (den_s0 * bass_lin) / (wz_treble * wz_bass))
        if bass_scale
        else treble_lin
    )
    num_s1 = g.derive(f"{prefix}_num_s1", hf_gain * (wz_bass + wz_treble))
    num_s0 = g.derive(f"{prefix}_num_s0", hf_gain * wz_bass * wz_treble)
    den_s1 = g.derive(f"{prefix}_den_s1", wp_bass + wp_treble)
    return g.analog_biquad(
        x,
        bs2=hf_gain,
        bs1=num_s1,
        bs0=num_s0,
        as2=1.0,
        as1=den_s1,
        as0=den_s0,
        name=name,
    )


def add_mono_switch(g: GraphBuilder, x: Signal, mono_param: Val, *, prefix: str = "in") -> Signal:
    """Optionally collapse stereo input to mono via M/S side muting."""
    side_g = g.derive(f"{prefix}_side_g", p_cond_lt(mono_param, 0.5, 1.0, 0.0))
    xm, xs = g.split_ch(g.to_ms(x, name=f"{prefix}_ms"))
    return g.from_ms(
        g.merge_ch(xm, g.gain(xs, side_g, name=f"{prefix}_side_mute"), channels="ms"),
        name=f"{prefix}_lr",
    )


def second_order_lpf_coeffs(
    fc_hz: float, q: float
) -> tuple[float, float, float, float, float, float]:
    """Return s-domain biquad coeffs ``(b2, b1, b0, a2, a1, a0)`` for a 2nd-order LPF."""
    w0 = _TWO_PI * fc_hz
    w0_sq = w0 * w0
    return (0.0, 0.0, w0_sq, 1.0, w0 / q, w0_sq)


def second_order_hpf_coeffs(
    fc_hz: float, q: float
) -> tuple[float, float, float, float, float, float]:
    """Return s-domain biquad coeffs ``(b2, b1, b0, a2, a1, a0)`` for a 2nd-order HPF."""
    w0 = _TWO_PI * fc_hz
    return (1.0, 0.0, 0.0, 1.0, w0 / q, w0 * w0)


def first_order_bandpass_coeffs(
    hp_hz: float, lp_hz: float
) -> tuple[float, float, float, float, float, float]:
    """Return s-domain coeffs for cascaded 1st-order HPF (``hp_hz``) + LPF (``lp_hz``)."""
    w_hp = _TWO_PI * hp_hz
    w_lp = _TWO_PI * lp_hz
    return (0.0, w_lp, 0.0, 1.0, w_hp + w_lp, w_hp * w_lp)


def pole_zero_biquad_coeffs(
    zeros_hz: tuple[float, float],
    poles_hz: tuple[float, float],
    hf_gain: float,
) -> tuple[float, float, float, float, float, float]:
    """Return s-domain biquad coeffs from two real zero/pole frequencies (Hz) and HF gain."""
    wz1, wz2 = _TWO_PI * zeros_hz[0], _TWO_PI * zeros_hz[1]
    wp1, wp2 = _TWO_PI * poles_hz[0], _TWO_PI * poles_hz[1]
    return (
        hf_gain,
        hf_gain * (wz1 + wz2),
        hf_gain * wz1 * wz2,
        1.0,
        wp1 + wp2,
        wp1 * wp2,
    )


def rc_shelf_coeffs(
    fz_hz: float, fp_hz: float, dc_gain: float
) -> tuple[float, float, float, float]:
    """Return 1st-order RC shelf coeffs ``(bs1, bs0, as1, as0)`` normalized so ``as1 = 1.0``.

    Implements ``H(s) = dc_gain * (1 + s / w_z) / (1 + s / w_p)`` scaled by ``w_p``.
    """
    w_z = _TWO_PI * fz_hz
    w_p = _TWO_PI * fp_hz
    return (dc_gain * (w_p / w_z), dc_gain * w_p, 1.0, w_p)


def rc_highpass_coeffs(r_ohm: float, c_f: float) -> tuple[float, float, float, float, float, float]:
    """Return s-domain coeffs for a 1st-order RC coupling HPF ``H(s) = s / (s + 1/(R*C))``."""
    return (0.0, 1.0, 0.0, 0.0, 1.0, 1.0 / (r_ohm * c_f))


def rc_lowpass_coeffs(r_ohm: float, c_f: float) -> tuple[float, float, float, float, float, float]:
    """Return s-domain coeffs for a 1st-order RC/Miller LPF ``H(s) = w_c / (s + w_c)``."""
    w_c = 1.0 / (r_ohm * c_f)
    return (0.0, 0.0, w_c, 0.0, 1.0, w_c)


def rc_bandpass_coeffs(
    r_hp_ohm: float, c_hp_f: float, r_lp_ohm: float, c_lp_f: float
) -> tuple[float, float, float, float, float, float]:
    """Return s-domain coeffs for cascaded physical RC HPF and RC/Miller LPF stages."""
    w_hp = 1.0 / (r_hp_ohm * c_hp_f)
    w_lp = 1.0 / (r_lp_ohm * c_lp_f)
    return (0.0, w_lp, 0.0, 1.0, w_hp + w_lp, w_hp * w_lp)


def rc_divider_shelf_coeffs(
    r_series_ohm: float, r_shunt_ohm: float, c_bypass_f: float
) -> tuple[float, float, float, float]:
    """Return 1st-order resistive divider coeffs with treble-bypass cap across ``r_series``."""
    dc_gain = r_shunt_ohm / (r_series_ohm + r_shunt_ohm)
    w_z = 1.0 / (r_series_ohm * c_bypass_f)
    r_par = (r_series_ohm * r_shunt_ohm) / (r_series_ohm + r_shunt_ohm)
    w_p = 1.0 / (r_par * c_bypass_f)
    return (dc_gain * (w_p / w_z), dc_gain * w_p, 1.0, w_p)


def cathode_bypass_shelf_coeffs(
    r_cathode_ohm: float,
    c_cathode_f: float,
    r_plate_ohm: float,
    *,
    mu: float = 100.0,
    r_p_ohm: float = 62_500.0,
) -> tuple[float, float, float, float]:
    """Return 1st-order 12AX7 cathode-bypass RC shelf coeffs normalized so ``as1 = 1.0``."""
    w_z = 1.0 / (r_cathode_ohm * c_cathode_f)
    boost = 1.0 + ((mu + 1.0) * r_cathode_ohm) / (r_p_ohm + r_plate_ohm)
    w_p = w_z * boost
    return (boost, w_p, 1.0, w_p)
