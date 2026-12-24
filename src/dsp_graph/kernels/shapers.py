"""Closed-form ADAA1 waveshaper primitives, Kaiser 2x oversampling, and pumping metric."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import scipy.signal as sig
import torch
import torch.nn.functional as F

_LN3 = math.log(3.0)
_FT_F1_3 = 0.5 + (4.0 / 3.0) * math.log(4.0)
_OS_FILTER_CACHE: dict[tuple[int, int, float, str], torch.Tensor] = {}


def apply_adaa1(
    x: torch.Tensor,
    f0_fn: Callable[[torch.Tensor], torch.Tensor],
    F1_fn: Callable[[torch.Tensor], torch.Tensor],
    eps: float = 1e-4,
) -> torch.Tensor:
    """Apply NaN-safe 1st-order ADAA (0.5-sample group delay, sanitized backward denominator)."""
    xp = F.pad(x[..., :-1], (1, 0), value=0.0)
    dx = x - xp
    sm = torch.abs(dx) < eps
    return torch.where(
        sm, f0_fn(0.5 * (x + xp)), (F1_fn(x) - F1_fn(xp)) / torch.where(sm, torch.ones_like(dx), dx)
    )


def loudness_shaper_coeffs(
    curve: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute polynomial coefficients ``(p1, p2, p3, p4)`` for the loudness shaper curve."""
    c = torch.clamp(curve * 0.01, -0.5, 0.5)
    D = 0.0625 - 0.25 * c + 0.25 * c * c
    return 1.5 + c, -2.0 * c - D, c - 0.5 + 2.0 * D, -D


def loudness_shaper_f0(
    x: torch.Tensor,
    p1: torch.Tensor | float,
    p2: torch.Tensor | float,
    p3: torch.Tensor | float,
    p4: torch.Tensor | float,
    clip_0db: bool = False,
) -> torch.Tensor:
    """Evaluate the loudness shaper polynomial transfer function ``f0(x)``."""
    u, d = torch.abs(x), F.relu(torch.abs(x) - 1.0)
    y_out = torch.ones_like(u) if clip_0db else (1.0 + 0.5 * (d * d) / (0.5 + d))
    return torch.sign(x) * torch.where(u <= 1.0, u * (p1 + u * (p2 + u * (p3 + u * p4))), y_out)


def loudness_shaper_F1(
    x: torch.Tensor,
    p1: torch.Tensor | float,
    p2: torch.Tensor | float,
    p3: torch.Tensor | float,
    p4: torch.Tensor | float,
    clip_0db: bool = False,
) -> torch.Tensor:
    """Evaluate the closed-form first antiderivative ``F1(x)`` of ``loudness_shaper_f0``."""
    u, d = torch.abs(x), F.relu(torch.abs(x) - 1.0)
    f1_1 = 0.5 * p1 + (1.0 / 3.0) * p2 + 0.25 * p3 + 0.2 * p4
    f1_out = (
        (f1_1 + d)
        if clip_0db
        else (f1_1 + 0.75 * d + 0.25 * (d * d) + 0.125 * torch.log1p(2.0 * d))
    )
    return torch.where(
        u <= 1.0,
        (u * u) * (0.5 * p1 + u * ((1.0 / 3.0) * p2 + u * (0.25 * p3 + u * 0.2 * p4))),
        f1_out,
    )


def fast_tanh(u: torch.Tensor) -> torch.Tensor:
    """Evaluate the clamped Padé rational ``tanh`` approximation matching JSFX ``fast_tanh``."""
    uc = torch.clamp(u, -3.0, 3.0)
    u2 = uc * uc
    return uc * (27.0 + u2) / (27.0 + 9.0 * u2)


def fast_tanh_F1(u: torch.Tensor) -> torch.Tensor:
    """Evaluate the closed-form first antiderivative ``F1(u)`` of ``fast_tanh``."""
    au = torch.abs(u)
    uc = torch.clamp(au, max=3.0)
    return torch.where(
        au <= 3.0,
        (1.0 / 18.0) * (uc * uc) + (4.0 / 3.0) * (torch.log(3.0 + uc * uc) - _LN3),
        _FT_F1_3 + F.relu(au - 3.0),
    )


def soft_knee_clip(x: torch.Tensor, ceil_v: torch.Tensor, knee_v: torch.Tensor) -> torch.Tensor:
    """Apply a symmetric ``fast_tanh`` soft-knee clipper with threshold ``knee_v`` and ceiling ``ceil_v``."""
    ax = torch.abs(x)
    head = torch.clamp(ceil_v - knee_v, min=1e-4)
    return torch.sign(x) * torch.where(
        ax <= knee_v, ax, knee_v + head * fast_tanh(F.relu(ax - knee_v) / head)
    )


def even_quad_f0(x: torch.Tensor) -> torch.Tensor:
    """Evaluate the even quadratic waveshaper ``x^2 / (1 + |x|)``."""
    return (x * x) / (1.0 + torch.abs(x))


def even_quad_F1(x: torch.Tensor) -> torch.Tensor:
    """Evaluate the closed-form first antiderivative ``F1(x)`` of ``even_quad_f0``."""
    u = torch.abs(x)
    return torch.sign(x) * (0.5 * u * u - u + torch.log1p(u))


def atan_f0(x: torch.Tensor, g_s: torch.Tensor) -> torch.Tensor:
    """Evaluate the gain-normalized ``atan(g_s * x) / g_s`` soft saturator."""
    return torch.atan(g_s * x) / torch.clamp(g_s, min=1e-4)


def atan_F1(x: torch.Tensor, g_s: torch.Tensor) -> torch.Tensor:
    """Evaluate the closed-form first antiderivative ``F1(x)`` of ``atan_f0``."""
    u = g_s * x
    return (u * torch.atan(u) - 0.5 * torch.log1p(u * u)) / torch.clamp(g_s * g_s, min=1e-8)


def get_kaiser_os_filter(
    factor: int = 2, taps_per_phase: int = 16, beta: float = 9.0, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Return a cached odd-length Kaiser-windowed FIR oversampling filter kernel."""
    dev = torch.device(device)
    key = (int(factor), int(taps_per_phase), float(beta), str(dev))
    if key not in _OS_FILTER_CACHE:
        n_taps = factor * taps_per_phase + (1 - (factor * taps_per_phase) % 2)
        _OS_FILTER_CACHE[key] = (
            torch.from_numpy(
                sig.firwin(n_taps, cutoff=0.90 / factor, window=("kaiser", beta)).astype(np.float32)
            )
            .to(dev)
            .view(1, 1, -1)
        )
    return _OS_FILTER_CACHE[key]


def upsample_fir(x: torch.Tensor, factor: int, h: torch.Tensor) -> torch.Tensor:
    """Upsample ``x`` by integer ``factor`` using polyphase FIR filter ``h``."""
    y = F.conv_transpose1d(x, h * float(factor), stride=factor, padding=(h.shape[-1] - 1) // 2)
    tgt = x.shape[-1] * factor
    return y[..., :tgt] if y.shape[-1] >= tgt else F.pad(y, (0, tgt - y.shape[-1]))


def downsample_fir(x: torch.Tensor, factor: int, h: torch.Tensor) -> torch.Tensor:
    """Downsample ``x`` by integer ``factor`` using anti-aliasing FIR filter ``h``."""
    return F.conv1d(x, h, stride=factor, padding=(h.shape[-1] - 1) // 2)


def apply_os2x(
    x: torch.Tensor,
    fn: Callable[[torch.Tensor], torch.Tensor],
    taps_per_phase: int = 16,
    beta: float = 9.0,
) -> torch.Tensor:
    """Apply nonlinear waveshaper ``fn`` inside a linear-phase 2x Kaiser FIR polyphase domain."""
    lead, N = x.shape[:-1], x.shape[-1]
    S = int(math.prod(lead)) if lead else 1
    h = get_kaiser_os_filter(2, taps_per_phase=taps_per_phase, beta=beta, device=x.device)
    x2 = upsample_fir(x.reshape(S, 1, N), 2, h).reshape(*lead, N * 2)
    return downsample_fir(fn(x2).reshape(S, 1, N * 2), 2, h).reshape(*lead, N)


def measure_stem_lfo_pumping_ratio(x: torch.Tensor | np.ndarray, sr: int = 44100) -> float:
    """Measure 1-6 Hz envelope pumping PSD peak-to-median ratio on active stereo stem windows.

    Computes a 50 Hz (20 ms RMS dB) envelope Welch PSD over 1-6 Hz relative to the
    0.5-12 Hz median background. Returns ``1.0`` for silent or short (<1.3 s) clips.
    """
    arr = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :] if arr.shape[0] == 2 else arr.T[None, :, :]
    elif arr.ndim != 3:
        return 1.0
    win = max(1, round(0.020 * sr))
    best_ratio = 1.0
    for s_idx in range(arr.shape[0]):
        mono = 0.5 * (arr[s_idx, 0].astype(np.float64) + arr[s_idx, 1].astype(np.float64))
        nf = len(mono) // win
        if nf < 64:
            continue
        env = np.sqrt(np.mean(mono[: nf * win].reshape(nf, win) ** 2, axis=1) + 1e-12)
        if float(np.max(env)) < 10.0 ** (-58.0 / 20.0):
            continue
        env_db = 20.0 * np.log10(np.maximum(env, 1e-5))
        if float(np.std(env_db)) < 0.35:
            continue
        env_db = env_db - float(np.mean(env_db))
        freqs, psd = sig.welch(env_db, fs=50.0, nperseg=min(512, len(env_db)))
        m_band = (freqs >= 1.0) & (freqs <= 6.0)
        m_bg = (freqs >= 0.5) & (freqs <= 12.0)
        if not np.any(m_band) or not np.any(m_bg):
            continue
        peak = float(np.max(psd[m_band]))
        med = float(np.median(psd[m_bg])) + 1e-9
        best_ratio = max(best_ratio, peak / med)
    return round(float(best_ratio), 3)


__all__ = [
    "apply_adaa1",
    "apply_os2x",
    "atan_F1",
    "atan_f0",
    "downsample_fir",
    "even_quad_F1",
    "even_quad_f0",
    "fast_tanh",
    "fast_tanh_F1",
    "get_kaiser_os_filter",
    "loudness_shaper_F1",
    "loudness_shaper_coeffs",
    "loudness_shaper_f0",
    "measure_stem_lfo_pumping_ratio",
    "soft_knee_clip",
    "upsample_fir",
]
