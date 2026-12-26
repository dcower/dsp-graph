"""Reusable differentiable spectral and loudness matching losses for DSP calibration."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn


def make_log_band_matrix(
    nfft: int,
    sr: float,
    *,
    f_min: float = 50.0,
    f_max: float = 14000.0,
    n_bands: int = 43,
) -> torch.Tensor:
    """Build a ``[n_bands_active, nfft // 2 + 1]`` log-spaced power-averaging matrix."""
    freqs = np.fft.rfftfreq(int(nfft), d=1.0 / float(sr))
    edges = np.geomspace(float(f_min), float(f_max), int(n_bands) + 1)
    rows: list[np.ndarray] = []
    for e0, e1 in itertools.pairwise(edges):
        mask = (freqs >= e0) & (freqs < e1)
        if np.any(mask):
            rows.append(mask.astype(np.float32) / float(mask.sum()))
    if not rows:
        raise ValueError(f"No FFT bins matched [{f_min}, {f_max}] Hz for nfft={nfft}, sr={sr}")
    return torch.from_numpy(np.stack(rows, axis=0))


def _ensure_2d(sig: torch.Tensor) -> torch.Tensor:
    if sig.ndim == 1:
        return sig.unsqueeze(0)
    if sig.ndim == 3:
        return sig.reshape(-1, sig.shape[-1])
    if sig.ndim != 2:
        raise ValueError(f"Expected 1D, 2D, or 3D audio tensor, got shape {tuple(sig.shape)}")
    return sig


class LogBandSTFTLoss(nn.Module):
    """Multi-resolution masked log-frequency STFT magnitude loss in dB."""

    def __init__(
        self,
        sr: float = 48000.0,
        *,
        nffts: Sequence[int] = (2048, 8192),
        f_min: float = 50.0,
        f_max: float = 14000.0,
        n_bands: int = 43,
        floor_db: float = -65.0,
        eps: float = 1e-10,
    ) -> None:
        super().__init__()
        self.sr = float(sr)
        self.nffts = tuple(int(n) for n in nffts)
        self.floor_db = float(floor_db)
        self.eps = float(eps)
        for nfft in self.nffts:
            bmat = make_log_band_matrix(nfft, self.sr, f_min=f_min, f_max=f_max, n_bands=n_bands)
            self.register_buffer(f"bmat_{nfft}", bmat, persistent=False)
            self.register_buffer(f"win_{nfft}", torch.hann_window(nfft), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        yh = _ensure_2d(pred)
        yr = _ensure_2d(target)
        total = yh.new_zeros(())
        for nfft in self.nffts:
            if yh.shape[-1] < nfft or yr.shape[-1] < nfft:
                continue
            bmat: torch.Tensor = getattr(self, f"bmat_{nfft}")
            win: torch.Tensor = getattr(self, f"win_{nfft}")
            sh = (
                torch.stft(
                    yh, nfft, nfft // 4, win_length=nfft, window=win, return_complex=True
                ).abs()
                ** 2
            )
            sr_ = (
                torch.stft(
                    yr, nfft, nfft // 4, win_length=nfft, window=win, return_complex=True
                ).abs()
                ** 2
            )
            bh_db = 10.0 * torch.log10(torch.einsum("bf,kft->kbt", bmat, sh) + self.eps)
            br_db = 10.0 * torch.log10(torch.einsum("bf,kft->kbt", bmat, sr_) + self.eps)
            mask = (br_db > self.floor_db).to(yh.dtype)
            total = total + (torch.abs(bh_db - br_db) * mask).sum() / mask.sum().clamp(min=1.0)
        return total


class WelchSpectralMAELoss(nn.Module):
    """Long-term Welch PSD log-band MAE loss (in dB) matching offline spectral evaluation."""

    bmat: torch.Tensor
    win: torch.Tensor

    def __init__(
        self,
        sr: float = 48000.0,
        *,
        nfft: int = 16384,
        hop: int = 4096,
        f_min: float = 50.0,
        f_max: float = 14000.0,
        n_bands: int = 43,
        eps: float = 1e-16,
    ) -> None:
        super().__init__()
        self.sr = float(sr)
        self.nfft = int(nfft)
        self.hop = int(hop)
        self.eps = float(eps)
        bmat = make_log_band_matrix(self.nfft, self.sr, f_min=f_min, f_max=f_max, n_bands=n_bands)
        self.register_buffer("bmat", bmat, persistent=False)
        self.register_buffer("win", torch.hann_window(self.nfft), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        yh = _ensure_2d(pred)
        yr = _ensure_2d(target)
        if yh.shape[-1] < self.nfft or yr.shape[-1] < self.nfft:
            return yh.new_zeros(())
        bmat = self.bmat
        win = self.win
        ph = (
            torch.stft(
                yh,
                self.nfft,
                self.hop,
                win_length=self.nfft,
                window=win,
                return_complex=True,
                center=False,
            ).abs()
            ** 2
        ).mean(dim=-1)
        pr = (
            torch.stft(
                yr,
                self.nfft,
                self.hop,
                win_length=self.nfft,
                window=win,
                return_complex=True,
                center=False,
            ).abs()
            ** 2
        ).mean(dim=-1)
        bh = ph @ bmat.T + self.eps
        br = pr @ bmat.T + self.eps
        return torch.abs(10.0 * torch.log10(bh / br)).mean()


class MultiResMatchLoss(nn.Module):
    """Combined multi-resolution STFT + long-term Welch PSD + RMS dB matching loss."""

    def __init__(
        self,
        sr: float = 48000.0,
        *,
        stft_weight: float = 0.5,
        welch_weight: float = 1.5,
        rms_weight: float = 2.5,
        nffts: Sequence[int] = (2048, 8192),
        welch_nfft: int = 16384,
        welch_hop: int = 4096,
        f_min: float = 50.0,
        f_max: float = 14000.0,
        n_bands: int = 43,
        floor_db: float = -65.0,
    ) -> None:
        super().__init__()
        self.stft_weight = float(stft_weight)
        self.welch_weight = float(welch_weight)
        self.rms_weight = float(rms_weight)
        self.stft_loss = LogBandSTFTLoss(
            sr=sr, nffts=nffts, f_min=f_min, f_max=f_max, n_bands=n_bands, floor_db=floor_db
        )
        self.welch_loss = WelchSpectralMAELoss(
            sr=sr, nfft=welch_nfft, hop=welch_hop, f_min=f_min, f_max=f_max, n_bands=n_bands
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        yh = _ensure_2d(pred)
        yr = _ensure_2d(target)
        loss = self.stft_weight * self.stft_loss(yh, yr) + self.welch_weight * self.welch_loss(
            yh, yr
        )
        rh = torch.sqrt((yh * yh).mean(dim=-1) + 1e-12)
        rr = torch.sqrt((yr * yr).mean(dim=-1) + 1e-12)
        rms_db = torch.abs(20.0 * torch.log10(rh / rr)).mean()
        return loss + self.rms_weight * rms_db
