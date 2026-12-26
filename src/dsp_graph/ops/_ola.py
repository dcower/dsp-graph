"""Shared differentiable COLA overlap-add STFT helper for time-varying spectral ops."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class OlaAnalysis:
    """Precomputed Hann sqrt-windowed STFT analysis state for COLA overlap-add synthesis."""

    X: torch.Tensor  # [B, C, nf, K] complex rfft frames
    t_fr: torch.Tensor  # [nf] frame-center timestamps (seconds)
    w: torch.Tensor  # [K] angular frequencies (rad/sample)
    z1: torch.Tensor  # [K] complex unit delay e^(-jw)
    swin: torch.Tensor  # [nfft] sqrt-Hann analysis/synthesis window
    base_idx: torch.Tensor  # [nf * nfft] scatter indices for overlap-add
    norm: torch.Tensor  # [t_pad] COLA window-sum normalization
    nfft: int
    pad: int
    t_pad: int
    bs: int
    n_ch: int
    n_samps: int


def analyze_ola(sig: torch.Tensor, sr_f: float, nfft: int, hop: int) -> OlaAnalysis:
    """Analyze `[B, C, T]` into Hann COLA overlap-add frames and unit-circle frequencies."""
    dev = sig.device
    bs, n_ch, n_samps = sig.shape
    pad = nfft
    win = torch.hann_window(nfft, dtype=torch.float32, device=dev)
    swin = torch.sqrt(win)
    xp = F.pad(sig, (pad, pad))
    t_pad = int(xp.shape[-1])
    frames = xp.unfold(-1, nfft, hop) * swin
    nf = int(frames.shape[2])
    t_fr = (
        torch.arange(nf, dtype=torch.float32, device=dev) * float(hop) + (0.5 * nfft - float(pad))
    ) / sr_f
    w = (2.0 * math.pi / nfft) * torch.arange(nfft // 2 + 1, dtype=torch.float32, device=dev)
    z1 = torch.complex(torch.cos(-w), torch.sin(-w))
    X = torch.fft.rfft(frames, dim=-1)
    base_idx = (
        torch.arange(nf, dtype=torch.long, device=dev)[:, None] * hop
        + torch.arange(nfft, dtype=torch.long, device=dev)[None, :]
    ).reshape(-1)
    norm = torch.zeros(t_pad, dtype=torch.float32, device=dev)
    norm.index_add_(0, base_idx, win.repeat(nf))
    norm = norm.clamp(min=1e-12)
    return OlaAnalysis(
        X=X,
        t_fr=t_fr,
        w=w,
        z1=z1,
        swin=swin,
        base_idx=base_idx,
        norm=norm,
        nfft=nfft,
        pad=pad,
        t_pad=t_pad,
        bs=bs,
        n_ch=n_ch,
        n_samps=n_samps,
    )


def synth_ola_channel(ana: OlaAnalysis, ch: int, h_ch: torch.Tensor) -> torch.Tensor:
    """Apply frequency response `h_ch` (`[nf, K]` or `[B, nf, K]`) to channel `ch` via COLA OLA."""
    h_mul = h_ch if h_ch.ndim == 3 else h_ch.unsqueeze(0)
    y_fr = torch.fft.irfft(ana.X[:, ch] * h_mul, n=ana.nfft, dim=-1) * ana.swin
    acc = torch.zeros((ana.bs, ana.t_pad), dtype=torch.float32, device=ana.X.device)
    acc.index_add_(1, ana.base_idx, y_fr.reshape(ana.bs, -1))
    return (acc / ana.norm.unsqueeze(0))[:, ana.pad : ana.pad + ana.n_samps]
