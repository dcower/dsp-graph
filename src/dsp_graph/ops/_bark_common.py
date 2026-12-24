"""Shared Torch Bark-band projections and EEL2 24-Bark preamble helpers."""

from __future__ import annotations

import math
from typing import Any

import torch

from dsp_graph.ops.base import TorchLowerContext
from dsp_graph.ops.spectral_tables import LN10_INV_10

N_BARK = 24


def bark_runtime_params(
    ad: dict[str, Any], Z: torch.Tensor, ctx: TorchLowerContext
) -> tuple[int, int, float, str, float]:
    """Return ``(n_fft, hop, hop_s, ar_backend, fft_power_norm)`` for a Bark rule."""
    n_fft_w, hop_w = int(ad["n_fft"]), int(ad["hop"])
    hop_s = hop_w / max(float(ctx.sr), 8000.0)
    ar_bk = "torch" if Z.real.dtype == torch.float64 else ctx.ar_backend
    fft_pn = 1.0 / ((n_fft_w * 0.25) ** 2)
    return n_fft_w, hop_w, hop_s, ar_bk, fft_pn


def stft_stereo_power(Z: torch.Tensor, fft_pn: float, *, eps: float = 0.0) -> torch.Tensor:
    """Compute average stereo STFT power normalized by ``fft_pn``."""
    p = (
        0.5
        * (Z[:, 0].real ** 2 + Z[:, 0].imag ** 2 + Z[:, 1].real ** 2 + Z[:, 1].imag ** 2)
        * fft_pn
    )
    return p + eps if eps else p


def bark_sfm_db(
    b_m: torch.Tensor,
    pwr: torch.Tensor,
    b_sum: torch.Tensor,
    nb: torch.Tensor,
) -> torch.Tensor:
    """Compute per-Bark spectral flatness measure in dB."""
    return (torch.matmul(b_m, torch.log(pwr)) / nb - torch.log(b_sum / nb + 1e-18)) * LN10_INV_10


def log_band_mask(
    fc: torch.Tensor,
    lo_hz: torch.Tensor,
    hi_hz: torch.Tensor,
    *,
    lo_mul: float,
    lo_span: float,
    hi_mul: float,
    hi_span: float,
) -> torch.Tensor:
    """Compute a smooth trapezoidal band mask in log-frequency space."""
    log_fc = torch.log(fc)
    return torch.clamp((log_fc - torch.log(lo_hz * lo_mul)) / math.log(lo_span), 0.0, 1.0) * (
        torch.clamp((torch.log(hi_hz * hi_mul) - log_fc) / math.log(hi_span), 0.0, 1.0)
    )


def eel_bark_spread_init(nid: str, nbk: int = N_BARK) -> str:
    """Return EEL2 initialization line for Bark edges, spread matrix, and center freqs."""
    return (
        f"wola_init_bark_edges({nid}_ed); wola_init_spread_mat({nid}_sp, {nbk}); "
        f"{nid}_b=0; loop({nbk}, {nid}_fc[{nid}_b]=sqrt({nid}_ed[{nid}_b]*{nid}_ed[{nid}_b+1]); "
        f"{nid}_b+=1;);"
    )


def eel_bark_bins_init(nid: str, half_w: int, nbk: int = N_BARK) -> str:
    """Return EEL2 ``@slider`` line initializing Bark bin bounds and interpolation weights."""
    return (
        f"  wola_init_bark_bins({nid}_klo, {nid}_khi, {nid}_ed, {half_w}, {nid}_bhz, sr_s, {nbk}); "
        f"wola_init_bark_interp({nid}_b0, {nid}_b1, {nid}_wt, {half_w}, {nid}_bhz, {nbk});"
    )


def eel_log_mask_expr(
    f_var: str,
    lo_var: str,
    hi_var: str,
    *,
    lo_mul: float,
    lo_span: float,
    hi_mul: float,
    hi_span: float,
) -> str:
    """Return EEL2 trapezoidal log-frequency mask expression matching ``log_band_mask``."""
    return (
        f"max(0.0,min(1.0,(log({f_var})-log({lo_var}*{lo_mul:.2f}))/log({lo_span:.2f})))*"
        f"max(0.0,min(1.0,(log({hi_var}*{hi_mul:.2f})-log({f_var}))/log({hi_span:.2f})))"
    )


def eel_pack_and_fft(st: dict[str, Any], n_fft_w: int) -> list[str]:
    """Return EEL2 hop preamble lines to clear hop counter, window, and FFT stereo buffers."""
    return [
        f"  {st['hc']} = 0;",
        f"  wola_pack_real({st['fftL']}, {st['inL']}, {st['win']}, {st['ip']}, {n_fft_w}, {st['rmask']}); "
        f"wola_pack_real({st['fftR']}, {st['inR']}, {st['win']}, {st['ip']}, {n_fft_w}, {st['rmask']});",
        f"  fft({st['fftL']}, {n_fft_w}); fft_permute({st['fftL']}, {n_fft_w}); "
        f"fft({st['fftR']}, {n_fft_w}); fft_permute({st['fftR']}, {n_fft_w});",
    ]


__all__ = [
    "N_BARK",
    "bark_runtime_params",
    "bark_sfm_db",
    "eel_bark_bins_init",
    "eel_bark_spread_init",
    "eel_log_mask_expr",
    "eel_pack_and_fft",
    "log_band_mask",
    "stft_stereo_power",
]
