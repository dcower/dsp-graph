"""Shared audio generators, spectral metrics, and ysfx runner for `dsp_graph` tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dsp_graph import _ysfx as ysfx_py

REPO_ROOT = Path(__file__).resolve().parents[1]
JSFX_ORIG_DIR = REPO_ROOT / "jsfx" / "alchemist"
JSFX_GEN_DIR = REPO_ROOT / "jsfx" / "alchemist_gen"
SR = 44100


def make_test_audio(sr: int = SR, dur_s: float = 1.5, seed: int = 42) -> np.ndarray:
    """Rich full-band stereo program material `[2, N]` covering sub, mids, transients & air."""
    rng = np.random.default_rng(seed)
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = 0.20 + 0.80 * (np.sin(2.0 * np.pi * 2.2 * t) ** 2)
    pulse = np.zeros(n, dtype=np.float64)
    for k in range(0, n, max(1, int(0.18 * sr))):
        ln = min(int(0.03 * sr), n - k)
        pulse[k : k + ln] = np.exp(-np.arange(ln) / (0.005 * sr))
    sig_l = (
        0.18 * np.sin(2.0 * np.pi * 62.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 190.0 * t + 0.2)
        + 0.11 * np.sin(2.0 * np.pi * 520.0 * t + 0.6)
        + 0.08 * np.sin(2.0 * np.pi * 1850.0 * t)
        + 0.06 * np.sin(2.0 * np.pi * 5600.0 * t)
        + 0.04 * np.sin(2.0 * np.pi * 10500.0 * t)
        + 0.05 * rng.standard_normal(n)
    ) * env + 0.22 * pulse * rng.standard_normal(n)
    sig_r = (
        0.18 * np.sin(2.0 * np.pi * 62.0 * t + 0.05)
        + 0.13 * np.sin(2.0 * np.pi * 215.0 * t + 0.9)
        + 0.10 * np.sin(2.0 * np.pi * 610.0 * t + 1.1)
        + 0.08 * np.sin(2.0 * np.pi * 2100.0 * t + 0.4)
        + 0.06 * np.sin(2.0 * np.pi * 6300.0 * t + 0.7)
        + 0.04 * np.sin(2.0 * np.pi * 11200.0 * t + 0.3)
        + 0.05 * rng.standard_normal(n)
    ) * env + 0.18 * pulse * rng.standard_normal(n)
    return np.stack([sig_l, sig_r], axis=0).astype(np.float32)


def make_sc_audio(sr: int = SR, dur_s: float = 1.5, seed: int = 99) -> np.ndarray:
    """Kick/snare-like stereo external sidechain key `[2, N]`."""
    rng = np.random.default_rng(seed)
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sc_env = np.exp(-((t % 0.125) / 0.025))
    sc_l = (
        0.35 * np.sin(2.0 * np.pi * 95.0 * t)
        + 0.18 * np.sin(2.0 * np.pi * 1800.0 * t)
        + 0.05 * rng.standard_normal(n)
    ) * sc_env
    sc_r = (
        0.35 * np.sin(2.0 * np.pi * 95.0 * t + 0.05)
        + 0.18 * np.sin(2.0 * np.pi * 1950.0 * t + 0.4)
        + 0.05 * rng.standard_normal(n)
    ) * sc_env
    return np.stack([sc_l, sc_r], axis=0).astype(np.float32)


def erb32_mae_db(
    a: np.ndarray,
    b: np.ndarray,
    sr: int = SR,
    f_lo: float = 40.0,
    f_hi: float = 18000.0,
) -> float:
    """32-band ERB magnitude MAE (dB) between two `[N]` signals."""
    n = min(a.shape[-1], b.shape[-1])
    w = np.hanning(n)
    fa = np.abs(np.fft.rfft(a[:n].astype(np.float64) * w)) + 1e-12
    fb = np.abs(np.fft.rfft(b[:n].astype(np.float64) * w)) + 1e-12
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    edges = np.geomspace(f_lo, f_hi, 33)
    diffs: list[float] = []
    for i in range(32):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if not np.any(mask):
            continue
        ma = 20.0 * np.log10(np.sqrt(np.mean(fa[mask] ** 2)) + 1e-12)
        mb = 20.0 * np.log10(np.sqrt(np.mean(fb[mask] ** 2)) + 1e-12)
        diffs.append(abs(ma - mb))
    return float(np.mean(diffs)) if diffs else 0.0


def erb32_mae_stereo(a: np.ndarray, b: np.ndarray, sr: int = SR, f_hi: float = 18000.0) -> float:
    return 0.5 * (
        erb32_mae_db(a[0], b[0], sr=sr, f_hi=f_hi) + erb32_mae_db(a[1], b[1], sr=sr, f_hi=f_hi)
    )


def align_pdc(y: np.ndarray, pdc: int) -> np.ndarray:
    if pdc <= 0:
        return y
    out = np.zeros_like(y)
    if pdc < y.shape[-1]:
        out[:, :-pdc] = y[:, pdc:]
    return out


def corr_and_mae(
    a: np.ndarray,
    b: np.ndarray,
    *,
    skip: int = 128,
    f_hi: float = 18000.0,
) -> tuple[float, float]:
    n = min(a.shape[-1], b.shape[-1])
    aa = a[:, skip:n].astype(np.float64)
    bb = b[:, skip:n].astype(np.float64)
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb)) + 1e-12
    corr = float(np.sum(aa * bb) / denom)
    return corr, erb32_mae_stereo(aa, bb, f_hi=f_hi)


def best_corr_and_mae(a: np.ndarray, b: np.ndarray, *, max_shift: int = 16) -> tuple[float, float]:
    aa = a.astype(np.float64)
    bb = b.astype(np.float64)
    n = min(aa.shape[-1], bb.shape[-1])
    best_c = -1.0
    best_s = 0
    for sh in range(-max_shift, max_shift + 1):
        if sh >= 0:
            x1, x2 = aa[:, sh:n], bb[:, : n - sh]
        else:
            x1, x2 = aa[:, : n + sh], bb[:, -sh:n]
        c = float(np.sum(x1 * x2) / (np.linalg.norm(x1) * np.linalg.norm(x2) + 1e-12))
        if c > best_c:
            best_c, best_s = c, sh
    if best_s >= 0:
        x1, x2 = aa[:, best_s:n], bb[:, : n - best_s]
    else:
        x1, x2 = aa[:, : n + best_s], bb[:, -best_s:n]
    return best_c, erb32_mae_stereo(x1, x2)


def run_jsfx(
    jsfx_path: Path,
    x_cn: np.ndarray,
    *,
    sliders: list[float] | None = None,
    sc_cn: np.ndarray | None = None,
    sr: int = SR,
    compensate_pdc: bool = True,
) -> tuple[np.ndarray, int]:
    """Run one `.jsfx` through `dsp_graph._ysfx`, returning `(y_cn[float32], pdc_samples)`."""
    in_arr = np.concatenate([x_cn, sc_cn], axis=0) if sc_cn is not None else x_cn
    in_nc = np.ascontiguousarray(in_arr.T, dtype=np.float32)
    proc = ysfx_py.JSFXProcessor(str(jsfx_path), sr=sr, import_root=REPO_ROOT / "jsfx")
    try:
        if sliders is not None:
            proc.set_sliders([float(v) for v in sliders])
        out = proc.process(in_nc, compensate_pdc=compensate_pdc)
        pdc = round(float(proc.pdc_delay))
        return np.ascontiguousarray(out[:, :2].T, dtype=np.float32), pdc
    finally:
        proc.close()
