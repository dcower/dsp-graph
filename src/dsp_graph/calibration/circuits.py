"""Standard preferred-value (E12/E24/E96) component snapping and RC helpers."""

from __future__ import annotations

import math

_TWO_PI = 2.0 * math.pi

E_SERIES: dict[str, tuple[float, ...]] = {
    "E12": (10, 12, 15, 18, 22, 27, 33, 39, 47, 56, 68, 82),
    "E24": (
        10,
        11,
        12,
        13,
        15,
        16,
        18,
        20,
        22,
        24,
        27,
        30,
        33,
        36,
        39,
        43,
        47,
        51,
        56,
        62,
        68,
        75,
        82,
        91,
    ),
    "E96": tuple(round(10.0 * (10.0 ** (i / 96.0)), 2) for i in range(96)),
}


def snap_e_series(val: float, series: str = "E24") -> float:
    """Snap a positive component value (Ohms or Farads) to the nearest log-space E-series value."""
    fv = float(val)
    if fv <= 0.0:
        return 0.0
    key = series.upper()
    if key not in E_SERIES:
        raise ValueError(f"Unsupported E-series {series!r}; expected one of {sorted(E_SERIES)}")
    table = E_SERIES[key]
    exp = math.floor(math.log10(fv)) - 1
    best = fv
    best_err = float("inf")
    for e in (exp - 1, exp, exp + 1):
        scale = 10.0**e
        for mant in table:
            cand = mant * scale
            err = abs(math.log(cand / fv))
            if err < best_err:
                best_err = err
                best = cand
    sig = 4 if key == "E96" else 3
    return float(f"{best:.{sig}g}")


def snap_e12(val: float) -> float:
    """Snap a positive component value to the nearest E12 preferred value."""
    return snap_e_series(val, "E12")


def snap_e24(val: float) -> float:
    """Snap a positive component value to the nearest E24 preferred value."""
    return snap_e_series(val, "E24")


def snap_e96(val: float) -> float:
    """Snap a positive component value to the nearest E96 preferred value."""
    return snap_e_series(val, "E96")


def rc_to_fc(r_ohm: float, c_f: float) -> float:
    """Return the -3 dB corner frequency (Hz) of a 1st-order RC network."""
    if r_ohm <= 0.0 or c_f <= 0.0:
        raise ValueError(f"Expected positive R and C, got r_ohm={r_ohm}, c_f={c_f}")
    return 1.0 / (_TWO_PI * float(r_ohm) * float(c_f))


def fc_to_rc(
    fc_hz: float,
    *,
    r_ohm: float = 100_000.0,
    series: str = "E24",
) -> tuple[float, float]:
    """Convert a target corner frequency (Hz) to snapped ``(r_ohm, c_f)`` values."""
    if fc_hz <= 0.0 or r_ohm <= 0.0:
        raise ValueError(f"Expected positive fc_hz and r_ohm, got fc_hz={fc_hz}, r_ohm={r_ohm}")
    r_snapped = snap_e_series(r_ohm, series)
    c_raw = 1.0 / (_TWO_PI * float(fc_hz) * r_snapped)
    return r_snapped, snap_e_series(c_raw, series)
