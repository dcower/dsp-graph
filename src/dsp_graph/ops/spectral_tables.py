"""Cached WOLA STFT Hann window, Bark aggregation/spreading, flanking, and Gauss tables."""

from __future__ import annotations

import math

import numpy as np
import torch

INV_LN2 = 1.0 / math.log(2.0)
LN10_20 = math.log(10.0) / 20.0
LN10_INV_10 = 10.0 / math.log(10.0)
BARK_EDGES = np.array(
    [
        20,
        100,
        200,
        300,
        400,
        510,
        630,
        770,
        920,
        1080,
        1270,
        1480,
        1720,
        2000,
        2320,
        2700,
        3150,
        3700,
        4400,
        5300,
        6400,
        7700,
        9500,
        12000,
        15500,
    ],
    dtype=np.float32,
)
_WOLA_CACHE: dict[tuple[int, int, int, str, torch.dtype], dict[str, torch.Tensor]] = {}


def get_wola_tables(
    n_fft: int, hop: int, sr: int, dev: torch.device, dt: torch.dtype
) -> dict[str, torch.Tensor]:
    """Cached Hann window, Bark aggregation/spreading/interp, flanking & Gauss kernels."""
    key = (int(n_fft), int(hop), int(sr), str(dev), dt)
    cached = _WOLA_CACHE.get(key)
    if cached is not None:
        return cached
    half, n_bark = n_fft // 2, 24
    sr_s = max(float(sr), 8000.0)
    bin_hz = sr_s / float(n_fft)
    win = torch.hann_window(n_fft, periodic=True, dtype=dt, device=dev)

    f_la, f_lb, f_ha, f_hb = 2.0 ** (-0.55), 2.0 ** (-0.20), 2.0**0.20, 2.0**0.55
    lo_a, lo_b, hi_a, hi_b = [], [], [], []
    for k in range(half + 1):
        a1 = max(2, math.floor(k * f_la + 0.5))
        b1 = max(a1 + 1, math.floor(k * f_lb + 0.5))
        a2 = min(half - 1, math.floor(k * f_ha + 0.5))
        b2 = min(half, max(a2 + 1, math.floor(k * f_hb + 0.5)))
        lo_a.append(a1)
        lo_b.append(b1)
        hi_a.append(a2)
        hi_b.append(b2)
    lo_a_t = torch.tensor(lo_a, dtype=torch.long, device=dev)
    lo_b_t = torch.tensor(lo_b, dtype=torch.long, device=dev)
    hi_a_t = torch.tensor(hi_a, dtype=torch.long, device=dev)
    hi_b_t = torch.tensor(hi_b, dtype=torch.long, device=dev)

    sp = np.zeros((n_bark, n_bark), dtype=np.float32)
    for i in range(n_bark):
        for j in range(n_bark):
            dz = (i - j) + 0.474
            sp[i, j] = 10.0 ** ((15.81 + 7.5 * dz - 17.5 * math.sqrt(1.0 + dz * dz)) / 10.0)
        sp[i] /= max(float(sp[i].sum()), 1e-10)

    b_mat = np.zeros((n_bark, half + 1), dtype=np.float32)
    nb_arr = np.zeros(n_bark, dtype=np.float32)
    i_mat = np.zeros((half + 1, n_bark), dtype=np.float32)
    bin_bark = np.zeros(half + 1, dtype=np.int64)
    for b in range(n_bark):
        klo = max(1, min(half - 1, math.floor(BARK_EDGES[b] / bin_hz + 0.5)))
        khi = max(klo, min(half - 1, math.floor(min(BARK_EDGES[b + 1], sr_s * 0.48) / bin_hz)))
        b_mat[b, klo : khi + 1] = 1.0
        nb_arr[b] = float(khi - klo + 1)
    for k in range(half + 1):
        fk = k * bin_hz
        zb = 13.0 * math.atan(0.00076 * fk) + 3.5 * math.atan((fk / 7500.0) ** 2)
        bin_bark[k] = max(0, min(n_bark - 1, math.floor(zb)))
        if 1 <= k < half:
            zp = max(0.0, min(float(n_bark - 1) - 1e-4, zb - 0.5))
            b0 = math.floor(zp)
            b1 = min(n_bark - 1, b0 + 1)
            i_mat[k, b0] = 1.0 - (zp - b0)
            i_mat[k, b1] = zp - b0

    bark_fc = np.sqrt(BARK_EDGES[:-1] * BARK_EDGES[1:])
    cmask = np.clip((np.log(bark_fc) - math.log(220.0)) / math.log(1.55), 0.0, 1.0) * np.clip(
        (math.log(4800.0) - np.log(bark_fc)) / math.log(1.45), 0.0, 1.0
    )
    fk_arr = np.maximum(20.0, np.arange(half + 1, dtype=np.float32) * bin_hz)
    hp_r4 = (fk_arr / 150.0) ** 4
    hp_wt = (hp_r4 / (1.0 + hp_r4)).astype(np.float32)
    hp_wt[0] = 0.0
    hp_wt[half] = 0.0
    k_idx = np.arange(half + 1, dtype=np.float32)
    log2_f = np.log(np.maximum(k_idx * bin_hz, 1e-6)) * INV_LN2
    end_mask = np.ones(half + 1, dtype=np.float32)
    end_mask[0] = 0.0
    end_mask[half] = 0.0
    dt_ms = (hop / sr_s) * 1000.0
    d = np.arange(-10, 11, dtype=np.float32)
    kp = np.exp(-0.5 * (d / (52.0 / dt_ms)) ** 2)
    kp /= kp.sum()
    ks = np.exp(-0.5 * (d / (105.0 / dt_ms)) ** 2)
    ks /= ks.sum()

    tbl: dict[str, torch.Tensor] = {
        "win": win,
        "lo_a": lo_a_t,
        "lo_b": lo_b_t,
        "hi_a": hi_a_t,
        "hi_b": hi_b_t,
        "inv_w1": 1.0 / (lo_b_t - lo_a_t).to(dt),
        "inv_w2": 1.0 / (hi_b_t - hi_a_t).to(dt),
        "log2_f": torch.from_numpy(log2_f).to(device=dev, dtype=dt),
        "end_mask": torch.from_numpy(end_mask).to(device=dev, dtype=dt),
        "B_mat": torch.from_numpy(b_mat).to(device=dev, dtype=dt),
        "nb_arr": torch.from_numpy(nb_arr).to(device=dev, dtype=dt),
        "S_bark": torch.from_numpy(sp).to(device=dev, dtype=dt),
        "I_mat": torch.from_numpy(i_mat).to(device=dev, dtype=dt),
        "bark_fc": torch.from_numpy(bark_fc.astype(np.float32)).to(device=dev, dtype=dt),
        "bark_idx": torch.arange(n_bark, dtype=dt, device=dev),
        "cmask": torch.from_numpy(cmask.astype(np.float32)).to(device=dev, dtype=dt),
        "hp_wt": torch.from_numpy(hp_wt).to(device=dev, dtype=dt),
        "fk_bins": torch.from_numpy(fk_arr).to(device=dev, dtype=dt),
        "bin_bark": torch.from_numpy(bin_bark).to(device=dev),
        "bark_sm_kern": torch.tensor([[[0.20, 0.60, 0.20]]], dtype=dt, device=dev),
        "gauss_p": torch.from_numpy(kp.astype(np.float32)).to(device=dev, dtype=dt).view(1, 1, 21),
        "gauss_s": torch.from_numpy(ks.astype(np.float32)).to(device=dev, dtype=dt).view(1, 1, 21),
        "fhz": torch.from_numpy(np.arange(half + 1, dtype=np.float32) * bin_hz).to(
            device=dev, dtype=dt
        ),
    }
    _WOLA_CACHE[key] = tbl
    return tbl


__all__ = ["BARK_EDGES", "INV_LN2", "LN10_20", "LN10_INV_10", "get_wola_tables"]
