"""FFT trig caching, Cytomic half-angle SVF, and RBJ biquad frequency-response kernels.

All Cytomic SVF transfer functions operate in half-angle trigonometric coordinates
to avoid float32 pole cancellation below 300 Hz.
"""

from __future__ import annotations

import math

import torch

from dsp_graph.kernels.ar_env import _as_t

_FFT_TRIG_CACHE: dict[tuple[int, str], tuple[torch.Tensor, ...]] = {}

SVF_BAND_FREQS_HZ: tuple[float, ...] = (
    35.0,
    70.0,
    140.0,
    280.0,
    560.0,
    1100.0,
    2200.0,
    4200.0,
    7800.0,
    13500.0,
)
SVF_BAND_QS: tuple[float, ...] = (1.35, 1.41, 1.41, 1.41, 1.41, 1.41, 1.41, 1.41, 1.41, 1.25)
SVF_BAND_MAX_DB: float = 2.5


def next_fft_size(n: int, pad: int = 8192) -> int:
    """Return the smallest power-of-two FFT size at least ``n + pad``."""
    return 1 << math.ceil(math.log2(max(2, int(n) + int(pad))))


def get_fft_trigs(n_fft: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Return cached ``(cos w, sin w, cos 2w, sin 2w, cos w/2, sin w/2)`` tensors."""
    key = (int(n_fft), str(device))
    if key not in _FFT_TRIG_CACHE:
        w = (2.0 * math.pi / n_fft) * torch.arange(
            n_fft // 2 + 1, dtype=torch.float32, device=device
        )
        _FFT_TRIG_CACHE[key] = (
            torch.cos(w),
            torch.sin(w),
            torch.cos(2.0 * w),
            torch.sin(2.0 * w),
            torch.cos(0.5 * w),
            torch.sin(0.5 * w),
        )
    return _FFT_TRIG_CACHE[key]


_INV_SQRT2 = math.sqrt(0.5)


def _bf(v: float | torch.Tensor, device: torch.device) -> torch.Tensor:
    t = _as_t(v, torch.float32, device)
    if t.ndim == 0 or (t.ndim == 3 and t.shape[-1] == 1):
        return t
    return t.unsqueeze(-1)


def cytomic_svf_freqz(
    g: torch.Tensor,
    k: torch.Tensor | float,
    m0: torch.Tensor | float,
    m1: torch.Tensor | float,
    m2: torch.Tensor | float,
    ch: torch.Tensor,
    sh: torch.Tensor,
) -> torch.Tensor:
    """Evaluate a complex64 Cytomic trapezoidal SVF transfer function in half-angle coords."""
    c2, s2, sc = ch * ch, sh * sh, sh * ch
    g2_c2 = (g * g) * c2
    dr, di = g2_c2 - s2, (g * k) * sc
    nr, ni = m0 * dr + m2 * g2_c2, (m0 * k + m1) * (g * sc)
    den = dr * dr + di * di + 1e-24
    return torch.complex((nr * dr + ni * di) / den, (ni * dr - nr * di) / den)


def _cytomic_gk(
    fc_hz: float | torch.Tensor, q: float | torch.Tensor, sr: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.tan((math.pi / float(sr)) * torch.clamp(_bf(fc_hz, device), 15.0, 0.44 * sr))
    k = 1.0 / torch.clamp(_bf(q, device), min=0.1)
    return g, k


def cytomic_lp2_freqz(
    fc_hz: float | torch.Tensor,
    sr: float,
    n_fft: int,
    device: torch.device,
    q: float = _INV_SQRT2,
) -> torch.Tensor:
    """Return the complex64 2-pole Cytomic low-pass frequency response."""
    g, k = _cytomic_gk(fc_hz, q, sr, device)
    return cytomic_svf_freqz(g, k, 0.0, 0.0, 1.0, *get_fft_trigs(n_fft, device)[4:])


def cytomic_hp2_freqz(
    fc_hz: float | torch.Tensor,
    sr: float,
    n_fft: int,
    device: torch.device,
    q: float = _INV_SQRT2,
) -> torch.Tensor:
    """Return the complex64 2-pole Cytomic high-pass frequency response."""
    g, k = _cytomic_gk(fc_hz, q, sr, device)
    return cytomic_svf_freqz(g, k, 1.0, -k, -1.0, *get_fft_trigs(n_fft, device)[4:])


def cytomic_ap2_freqz(
    fc_hz: float | torch.Tensor,
    sr: float,
    n_fft: int,
    device: torch.device,
    q: float = _INV_SQRT2,
) -> torch.Tensor:
    """Return the complex64 2-pole Cytomic all-pass frequency response."""
    g, k = _cytomic_gk(fc_hz, q, sr, device)
    return cytomic_svf_freqz(g, k, 1.0, -2.0 * k, 0.0, *get_fft_trigs(n_fft, device)[4:])


def cytomic_bp_freqz(
    fc_hz: float | torch.Tensor,
    q: float | torch.Tensor,
    sr: float,
    n_fft: int,
    device: torch.device,
) -> torch.Tensor:
    """Return the complex64 Cytomic band-pass frequency response."""
    g, k = _cytomic_gk(fc_hz, q, sr, device)
    return cytomic_svf_freqz(g, k, 0.0, k, 0.0, *get_fft_trigs(n_fft, device)[4:])


def cytomic_elliptical_lr4_ap2(
    fc_hz: torch.Tensor, sr: float, n_fft: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return phase-matched LR4 high-pass (Side) and AP2 (Mid) half-angle responses."""
    hp2 = cytomic_hp2_freqz(fc_hz, sr, n_fft, device)
    return hp2 * hp2, cytomic_ap2_freqz(fc_hz, sr, n_fft, device)


def rbj_lowshelf_coeffs(
    fc: float, gain_db: torch.Tensor, sr: float = 44100.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute normalized RBJ low-shelf biquad coefficients ``(b0, b1, b2, a1, a2)``."""
    A, w0 = (
        torch.pow(10.0, gain_db / 40.0),
        2.0 * math.pi * min(float(fc), 0.45 * float(sr)) / float(sr),
    )
    sA, cw, al = torch.sqrt(A), math.cos(w0), math.sin(w0) * _INV_SQRT2
    a0 = (A + 1.0) + (A - 1.0) * cw + 2.0 * sA * al
    return (
        (A * ((A + 1.0) - (A - 1.0) * cw + 2.0 * sA * al)) / a0,
        (2.0 * A * ((A - 1.0) - (A + 1.0) * cw)) / a0,
        (A * ((A + 1.0) - (A - 1.0) * cw - 2.0 * sA * al)) / a0,
        (-2.0 * ((A - 1.0) + (A + 1.0) * cw)) / a0,
        ((A + 1.0) + (A - 1.0) * cw - 2.0 * sA * al) / a0,
    )


def rbj_highshelf_coeffs(
    fc: float, gain_db: torch.Tensor, sr: float = 44100.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute normalized RBJ high-shelf biquad coefficients ``(b0, b1, b2, a1, a2)``."""
    A, w0 = (
        torch.pow(10.0, gain_db / 40.0),
        2.0 * math.pi * min(float(fc), 0.45 * float(sr)) / float(sr),
    )
    sA, cw, al = torch.sqrt(A), math.cos(w0), math.sin(w0) * _INV_SQRT2
    a0 = (A + 1.0) - (A - 1.0) * cw + 2.0 * sA * al
    return (
        (A * ((A + 1.0) + (A - 1.0) * cw + 2.0 * sA * al)) / a0,
        (-2.0 * A * ((A - 1.0) + (A + 1.0) * cw)) / a0,
        (A * ((A + 1.0) + (A - 1.0) * cw - 2.0 * sA * al)) / a0,
        (2.0 * ((A - 1.0) - (A + 1.0) * cw)) / a0,
        ((A + 1.0) - (A - 1.0) * cw - 2.0 * sA * al) / a0,
    )


def fft_biquad_freqz(
    b0: float | torch.Tensor,
    b1: float | torch.Tensor,
    b2: float | torch.Tensor,
    a1: float | torch.Tensor,
    a2: float | torch.Tensor,
    n_fft: int,
    device: torch.device,
) -> torch.Tensor:
    """Evaluate a normalized biquad frequency response over ``n_fft // 2 + 1`` bins."""
    cw, sw, c2w, s2w, _, _ = get_fft_trigs(n_fft, device)
    b0, b1, b2, a1, a2 = (_bf(v, device) for v in (b0, b1, b2, a1, a2))
    nr, ni, dr, di = (
        b0 + b1 * cw + b2 * c2w,
        -(b1 * sw + b2 * s2w),
        1.0 + a1 * cw + a2 * c2w,
        -(a1 * sw + a2 * s2w),
    )
    den = dr * dr + di * di + 1e-24
    return torch.complex((nr * dr + ni * di) / den, (ni * dr - nr * di) / den)


def fft_apply_lti(x: torch.Tensor, H: torch.Tensor, n_fft: int) -> torch.Tensor:
    """Apply complex transfer function ``H`` to ``x`` via zero-padded ``rfft``."""
    return torch.fft.irfft(torch.fft.rfft(x, n=n_fft) * H, n=n_fft)[..., : x.shape[-1]]


def _cmul(
    ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return ar * br - ai * bi, ar * bi + ai * br


def _cdiv(
    ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor, eps: float = 1e-24
) -> tuple[torch.Tensor, torch.Tensor]:
    denom = br * br + bi * bi + eps
    return (ar * br + ai * bi) / denom, (ai * br - ar * bi) / denom


def _svf_ri(
    g: torch.Tensor,
    k: torch.Tensor,
    m0: torch.Tensor | float,
    m1: torch.Tensor | float,
    m2: torch.Tensor | float,
    ch: torch.Tensor,
    sh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    c2, s2, sc = ch * ch, sh * sh, sh * ch
    g2_c2 = (g * g) * c2
    return _cdiv(m0 * (g2_c2 - s2) + m2 * g2_c2, (m0 * k + m1) * (g * sc), g2_c2 - s2, (g * k) * sc)


def _svf_ls_ri(
    fc_hz: float, gain_db: torch.Tensor, q: float, sr: float, ch: torch.Tensor, sh: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    sr_s = max(float(sr), 8000.0)
    A = torch.pow(10.0, gain_db / 40.0)
    return _svf_ri(
        math.tan(math.pi * min(float(fc_hz), sr_s * 0.42) / sr_s) / torch.sqrt(A),
        torch.full_like(A, 1.0 / float(q)),
        1.0,
        (A - 1.0) / float(q),
        A * A - 1.0,
        ch,
        sh,
    )


def _svf_hs_ri(
    fc_hz: float,
    gain_db: torch.Tensor,
    q: float,
    sr: float,
    ch: torch.Tensor,
    sh: torch.Tensor,
    max_r: float = 0.44,
) -> tuple[torch.Tensor, torch.Tensor]:
    sr_s = max(float(sr), 8000.0)
    A = torch.pow(10.0, gain_db / 40.0)
    return _svf_ri(
        math.tan(math.pi * min(float(fc_hz), sr_s * max_r) / sr_s) * torch.sqrt(A),
        torch.full_like(A, 1.0 / float(q)),
        A * A,
        ((1.0 - A) * A) / float(q),
        1.0 - A * A,
        ch,
        sh,
    )


def master_svf_10band_response(
    bands_db: torch.Tensor,
    sr: float,
    cos_half_w: torch.Tensor,
    sin_half_w: torch.Tensor,
    *,
    mid_tilt_db: torch.Tensor | None = None,
    side_tilt_db: torch.Tensor | None = None,
    curve_scale: float = 1.0,
    clamp_bounds: bool = True,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Compute the 10-band Cytomic SVF + M/S tilt response matching ``spectral_tilt_microeq_v2``."""
    eff_db = (
        torch.clamp(bands_db, -SVF_BAND_MAX_DB, SVF_BAND_MAX_DB) if clamp_bounds else bands_db
    ) * float(curve_scale)
    lead = eff_db.shape[:-1]
    ch = cos_half_w.view(*((1,) * len(lead)), -1)
    sh = sin_half_w.view(*((1,) * len(lead)), -1)
    vb = (*((1,) * len(lead)), 10, 1)
    sr_s = max(float(sr), 8000.0)
    fc_v = torch.tensor(SVF_BAND_FREQS_HZ, dtype=eff_db.dtype, device=eff_db.device).view(*vb)
    q_v = torch.tensor(SVF_BAND_QS, dtype=eff_db.dtype, device=eff_db.device).view(*vb)
    A = torch.pow(10.0, eff_db.unsqueeze(-1) / 40.0)
    k = 1.0 / (q_v * A)
    br, bi = _svf_ri(
        torch.tan((math.pi / sr_s) * torch.clamp(fc_v, min=15.0, max=sr_s * 0.45)),
        k,
        1.0,
        k * (A * A - 1.0),
        0.0,
        ch.unsqueeze(-2),
        sh.unsqueeze(-2),
    )
    hr, hi = br[..., 0, :], bi[..., 0, :]
    for idx in range(1, 10):
        hr, hi = _cmul(hr, hi, br[..., idx, :], bi[..., idx, :])
    hmr, hmi, hsr, hsi = hr, hi, hr, hi
    if mid_tilt_db is not None:
        mt = (torch.clamp(mid_tilt_db, -1.5, 1.5) if clamp_bounds else mid_tilt_db).reshape(
            *lead, 1
        )
        hmr, hmi = _cmul(
            *_cmul(hmr, hmi, *_svf_ls_ri(650.0, -0.5 * mt, 0.58, sr, ch, sh)),
            *_svf_hs_ri(1600.0, 0.5 * mt, 0.58, sr, ch, sh, max_r=0.42),
        )
    if side_tilt_db is not None:
        st = (torch.clamp(side_tilt_db, -2.0, 2.5) if clamp_bounds else side_tilt_db).reshape(
            *lead, 1
        )
        hsr, hsi = _cmul(
            *_cmul(hsr, hsi, *_svf_hs_ri(3200.0, st, 0.65, sr, ch, sh, max_r=0.44)),
            *_svf_ls_ri(220.0, -0.25 * st, 0.65, sr, ch, sh),
        )
    return (hmr, hmi), (hsr, hsi)


def analog_biquad_freqz(
    bs2: float | torch.Tensor,
    bs1: float | torch.Tensor,
    bs0: float | torch.Tensor,
    as2: float | torch.Tensor,
    as1: float | torch.Tensor,
    as0: float | torch.Tensor,
    sr: float,
    n_fft: int,
    device: torch.device,
) -> torch.Tensor:
    """Bilinear-transformed continuous-time 1st/2nd-order rational frequency response."""
    c_dtype = torch.float32 if device.type == "mps" else torch.float64
    b2_s, b1_s, b0_s, a2_s, a1_s, a0_s = (
        torch.as_tensor(v, dtype=c_dtype, device=device) for v in (bs2, bs1, bs0, as2, as1, as0)
    )
    k = 2.0 * max(float(sr), 8000.0)
    is_1st = bool(
        float(torch.max(torch.abs(a2_s)).detach().item()) < 1e-24
        and float(torch.max(torch.abs(b2_s)).detach().item()) < 1e-24
    )
    if is_1st:
        a0 = a1_s * k + a0_s
        b0 = ((b1_s * k + b0_s) / a0).to(torch.float32)
        b1 = ((b0_s - b1_s * k) / a0).to(torch.float32)
        b2 = torch.zeros_like(b0)
        a1 = ((a0_s - a1_s * k) / a0).to(torch.float32)
        a2 = torch.zeros_like(b0)
    else:
        k2 = k * k
        a0 = a2_s * k2 + a1_s * k + a0_s
        b0 = ((b2_s * k2 + b1_s * k + b0_s) / a0).to(torch.float32)
        b1 = (2.0 * (b0_s - b2_s * k2) / a0).to(torch.float32)
        b2 = ((b2_s * k2 - b1_s * k + b0_s) / a0).to(torch.float32)
        a1 = (2.0 * (a0_s - a2_s * k2) / a0).to(torch.float32)
        a2 = ((a2_s * k2 - a1_s * k + a0_s) / a0).to(torch.float32)
    return fft_biquad_freqz(b0, b1, b2, a1, a2, n_fft, device)


__all__ = [
    "SVF_BAND_FREQS_HZ",
    "SVF_BAND_MAX_DB",
    "SVF_BAND_QS",
    "analog_biquad_freqz",
    "cytomic_ap2_freqz",
    "cytomic_bp_freqz",
    "cytomic_elliptical_lr4_ap2",
    "cytomic_hp2_freqz",
    "cytomic_lp2_freqz",
    "cytomic_svf_freqz",
    "fft_apply_lti",
    "fft_biquad_freqz",
    "get_fft_trigs",
    "master_svf_10band_response",
    "next_fft_size",
    "rbj_highshelf_coeffs",
    "rbj_lowshelf_coeffs",
]
