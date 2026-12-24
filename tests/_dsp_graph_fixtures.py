"""Shared fixtures, audio generators, metrics, and 30-plugin specs for `dsp_graph` tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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


# Complete 30-plugin test matrix covering all registered DSP graphs.
PLUGIN_CONFIGS: dict[str, dict[str, Any]] = {
    # --- Core Dynamics & Saturation (4) ---
    "hf_air_exciter": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral": None,
        "neutral_tol": 0.005,
        "active": {
            "fc_hz": 5800.0,
            "drive": 2.1,
            "air_blend_pct": 22.0,
            "de_harsh_lpf_hz": 14800.0,
        },
        "pt_js_mae": 0.03,
        "pt_js_corr": 0.999,
        "js_orig_mae": 0.03,
        "js_orig_corr": 0.999,
        "align_mode": "best",
    },
    "drum_bleed_expander": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral": None,
        "neutral_tol": 0.005,
        "active": {
            "thresh_db": -22.0,
            "ratio": 2.6,
            "max_atten_db": 9.0,
            "att_ms": 2.0,
            "rel_ms": 95.0,
            "sc_hp_hz": 80.0,
            "sc_lp_hz": 3500.0,
        },
        "pt_js_mae": 0.08,
        "pt_js_corr": 0.996,
        "js_orig_mae": 0.08,
        "js_orig_corr": 0.996,
        "align_mode": "best",
    },
    "vca_glue_clip": {
        "pdc_def": 4,
        "pdc_act": 4,
        "neutral": None,
        "neutral_tol": 0.005,
        "active": {
            "sc_hpf_hz": 110.0,
            "thresh_db": -20.0,
            "ratio": 3.5,
            "att_ms": 12.0,
            "rel_ms": 75.0,
            "par_mix_pct": 25.0,
            "sat_pct": 18.0,
            "clip_ceil_db": -1.5,
            "max_gr_db": 12.0,
            "stereo_link_pct": 100.0,
        },
        "pt_js_mae": 0.10,
        "pt_js_corr": 0.945,
        "js_orig_mae": 1.25,
        "js_orig_corr": 0.998,
        "align_mode": "best",
        "check_fusion_equiv": True,
    },
    "mb4_lr4_dyn": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral": None,
        "neutral_tol": 0.005,
        "active": {
            "down_thr_0": -20.0,
            "down_thr_1": -18.0,
            "down_thr_2": -22.0,
            "down_thr_3": -24.0,
            "down_ratio_0": 2.4,
            "down_ratio_1": 2.2,
            "down_ratio_2": 2.6,
            "down_ratio_3": 2.0,
            "up_amt_0": 0.20,
            "up_amt_1": 0.18,
            "up_amt_2": 0.25,
            "up_amt_3": 0.22,
            "wet_mix_pct": 85.0,
        },
        "pt_js_mae": 0.08,
        "pt_js_corr": 0.997,
        "js_orig_mae": 0.02,
        "js_orig_corr": 0.999,
        "align_mode": "best",
        "check_fusion_equiv": True,
    },
    # --- Utility, Bus & Low-End (9) ---
    "stem_trim_align": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral": {"bal_db": 0.0, "delay_ms": 0.0, "polarity": 0.0},
        "active": {"bal_db": 2.4, "delay_ms": 1.35, "polarity": 0.0},
        "pt_js_mae": 0.05,
    },
    "ducked_stereo_delay": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral": {"wet_mix_pct": 0.0, "out_mode": 0.0},
        "active": {
            "delay_l_ms": 120.0,
            "delay_r_ms": 185.0,
            "feedback": 0.28,
            "hpf_hz": 320.0,
            "lpf_hz": 4500.0,
            "duck_depth_db": 6.0,
            "duck_thresh_db": -22.0,
            "wet_mix_pct": 55.0,
            "out_mode": 0.0,
        },
        "extra": {
            "label": "ext_sc",
            "vals": {"out_mode": 2.0, "wet_mix_pct": 100.0},
            "pt_js_mae": 0.20,
        },
        "pt_js_mae": 0.15,
    },
    "rear_parallel_bus": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral": {"wet_db": -60.0, "dry_trim_db": 0.0},
        "active": {
            "sc_hpf_hz": 90.0,
            "thresh_db": -24.0,
            "ratio": 4.0,
            "att_ms": 4.0,
            "rel_ms": 65.0,
            "sat_pct": 16.0,
            "wet_db": -10.0,
            "dry_trim_db": 0.0,
        },
        "pt_js_mae": 0.15,
    },
    "console_bus_sat": {
        "pdc_def": 5,
        "pdc_act": 4,
        "neutral": {
            "os_mode": 0.0,
            "in_drive_db": 0.0,
            "sat_pct": 0.0,
            "silk_pct": 0.0,
            "clip_ceil_db": 6.0,
            "out_trim_db": 0.0,
            "wet_pct": 100.0,
        },
        "active": {
            "os_mode": 0.0,
            "topology": 2.0,
            "in_drive_db": 1.5,
            "sat_pct": 35.0,
            "silk_pct": 28.0,
            "clip_ceil_db": -1.5,
            "clip_knee_pct": 40.0,
            "out_trim_db": -0.5,
            "wet_pct": 90.0,
        },
        "extra": {
            "label": "4x_os",
            "vals": {"os_mode": 1.0, "topology": 1.0, "sat_pct": 30.0},
            "pdc": 5,
            "pt_js_mae": 0.20,
        },
        "pt_js_mae": 0.15,
    },
    "band_loudness_shaper": {
        "pdc_def": 5,
        "pdc_act": 5,
        "neutral": {
            "in_drive_db": 0.0,
            "eff_lo_pct": 0.0,
            "eff_mid_pct": 0.0,
            "eff_hi_pct": 0.0,
            "out_trim_db": 0.0,
            "os_mode": 0.0,
        },
        "active": {
            "in_drive_db": 1.0,
            "curve": 20.0,
            "eff_lo_pct": 45.0,
            "eff_mid_pct": 35.0,
            "eff_hi_pct": 20.0,
            "lo_mid_xover_hz": 240.0,
            "mid_hi_xover_hz": 2400.0,
            "clip_0db": 0.0,
            "out_trim_db": 0.0,
            "os_mode": 0.0,
        },
        "extra": {
            "label": "1x_os",
            "vals": {"os_mode": 1.0, "eff_mid_pct": 30.0},
            "pdc": 0,
            "pt_js_mae": 0.20,
        },
        "pt_js_mae": 0.15,
    },
    "vocal_serial_deess": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral": {
            "fet_ratio": 1.0,
            "opto_cap_db": 0.0,
            "makeup_db": 0.0,
            "deess_max_cut_db": 0.0,
        },
        "active": {
            "fet_thr_db": -20.0,
            "fet_ratio": 4.0,
            "fet_rel_ms": 60.0,
            "opto_thr_db": -20.0,
            "opto_cap_db": 3.5,
            "makeup_db": 1.5,
            "deess_fc_hz": 6800.0,
            "deess_thr_db": -24.0,
            "deess_max_cut_db": 4.5,
        },
        "pt_js_mae": 0.35,
    },
    "split_band_bass": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral_mono": True,
        "neutral_f_hi": 2000.0,
        "neutral": {
            "sub_ratio": 1.0,
            "grit_pct": 0.0,
            "clank_db": 0.0,
            "mud_max_db": 0.0,
            "balance_db": 0.0,
        },
        "active": {
            "fc_hz": 200.0,
            "sub_thr_db": -18.0,
            "sub_ratio": 5.0,
            "grit_pct": 35.0,
            "clank_db": 2.2,
            "mud_max_db": 3.5,
            "mud_thr_db": -20.0,
            "balance_db": 0.5,
        },
        "pt_js_mae": 0.15,
    },
    "sub_pocket_sc": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral": {"max_duck_db": 0.0, "warmth_pct": 0.0, "sub_mono_force": 0.0},
        "active": {
            "xover_hz": 120.0,
            "sc_thresh_db": -22.0,
            "max_duck_db": 5.5,
            "att_ms": 1.0,
            "rel_ms": 22.0,
            "warmth_pct": 22.0,
            "sub_mono_force": 1.0,
        },
        "pt_js_mae": 0.15,
    },
    "djent_lowend_lock": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral": {
            "sub_ratio": 1.0,
            "chug_max_db": 0.0,
            "growl_pct": 0.0,
            "sub_mono_pct": 0.0,
            "sub_trim_db": 0.0,
        },
        "active": {
            "fc_sub": 110.0,
            "fc_hi": 240.0,
            "sub_thr_db": -18.0,
            "sub_ratio": 3.0,
            "chug_thr_db": -22.0,
            "chug_max_db": 4.5,
            "chug_rel_ms": 40.0,
            "palm_select_pct": 55.0,
            "growl_pct": 22.0,
            "sub_mono_pct": 100.0,
            "sub_trim_db": -0.5,
        },
        "pt_js_mae": 0.15,
        "check_fusion_equiv": True,
    },
    # --- EQ, M/S & Spatial (10) ---
    "elliptical_ms_eq": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral_tol": 0.02,
        "align_pdc": True,
        "neutral": {"mix_pct": 0.0},
        "active": {
            "mono_below_hz": 138.0,
            "ellip_mono_pct": 100.0,
            "phase_guard_corr": 0.14,
            "side_lmid_240_db": 2.0,
            "mid_clar_550_db": -1.0,
            "mid_pres_2k8_db": 0.8,
            "side_air_4k_db": 1.2,
            "side_width_db": 1.4,
            "mix_pct": 100.0,
            "width_mode": 1.0,
        },
        "extra": {"label": "Always-On", "vals": {"width_mode": 0.0}, "pt_js_mae": 0.30},
        "pt_js_mae": 0.25,
    },
    "banded_ms_stage": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral_tol": 0.02,
        "align_pdc": True,
        "neutral": {"wet_pct": 0.0},
        "active": {
            "sub_hz": 140.0,
            "sub_mono_pct": 100.0,
            "s_lmid": 1.0,
            "s_mid": -1.2,
            "s_pres": -2.5,
            "s_air": -3.0,
            "wide_trim": -0.8,
            "nar_boost": 2.2,
            "phase_guard_corr": 0.28,
            "nar_gate_corr": 0.42,
            "wet_pct": 100.0,
            "wide_mid": 0.5,
            "wide_mpres": -0.6,
        },
        "pt_js_mae": 0.25,
    },
    "spectral_tilt_microeq_v2": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral_tol": 0.02,
        "align_pdc": True,
        "neutral": {
            "curve_scale_pct": 0.0,
            "mid_tilt_db": 0.0,
            "side_air_tilt_db": 0.0,
            "out_trim_db": 0.0,
        },
        "active": {
            "b01_35_db": 0.5,
            "b02_70_db": 1.4,
            "b03_140_db": -0.7,
            "b04_280_db": -1.0,
            "b05_560_db": -0.9,
            "b06_1k1_db": -1.1,
            "b07_2k2_db": 0.4,
            "b08_4k2_db": 1.2,
            "b09_7k8_db": 1.8,
            "b10_13k5_db": 2.0,
            "curve_scale_pct": 100.0,
            "mid_tilt_db": 0.4,
            "side_air_tilt_db": 0.9,
            "quiet_guard_pct": 100.0,
            "out_trim_db": 0.0,
            "quiet_bypass_db": -26.0,
            "loud_active_db": -15.0,
        },
        "extra": {"label": "QG=0%", "vals": {"quiet_guard_pct": 0.0}, "pt_js_mae": 0.40},
        "pt_js_mae": 0.35,
    },
    "kick_bass_apf_pultec": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral_tol": 0.02,
        "align_pdc": True,
        "neutral": {"wet_pct": 0.0},
        "active": {
            "ap_fc": 160.0,
            "ap_q": 0.95,
            "phase_lock_mode": 2.0,
            "pb_fc": 68.0,
            "pb_db": 3.0,
            "pc_db": 2.2,
            "mf_db": -13.0,
            "harm_2f_weight": 0.70,
            "out_trim_db": 0.0,
            "wet_pct": 100.0,
        },
        "extra": {"label": "AP2 Off", "vals": {"phase_lock_mode": 0.0}, "pt_js_mae": 0.35},
        "pt_js_mae": 0.30,
    },
    "dyn_lowmid_clarity": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral_tol": 0.02,
        "align_pdc": True,
        "neutral": {
            "hpf_hz": 0.0,
            "lpf_hz": 22000.0,
            "max_cut_a": 0.0,
            "max_cut_b": 0.0,
            "max_cut_c": 0.0,
            "pres_3k2_db": 0.0,
            "wet_pct": 100.0,
        },
        "active": {
            "hpf_hz": 82.0,
            "lpf_hz": 10500.0,
            "fa_hz": 280.0,
            "thr_a_db": -24.0,
            "max_cut_a": 3.5,
            "fb_hz": 620.0,
            "thr_b_db": -26.0,
            "max_cut_b": 3.0,
            "quiet_guard_db": -26.0,
            "pres_3k2_db": 0.8,
            "wet_pct": 100.0,
            "fc_hz": 2600.0,
            "thr_c_db": -28.0,
            "max_cut_c": 2.5,
        },
        "pt_js_mae": 0.30,
    },
    "sub_lfo_stabilizer": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral_tol": 0.02,
        "align_pdc": True,
        "neutral": {
            "hpf_hz": 0.0,
            "lpf_hz": 22000.0,
            "out_gain_db": 0.0,
            "sub_mono_pct": 0.0,
            "stab_amt_pct": 0.0,
            "sub_trim_db": 0.0,
            "loud_boost_db": 0.0,
        },
        "active": {
            "hpf_hz": 28.0,
            "lpf_hz": 16000.0,
            "out_gain_db": 0.0,
            "xo_fc_hz": 175.0,
            "sub_mono_pct": 95.0,
            "stab_amt_pct": 92.0,
            "max_up_db": 9.5,
            "max_dn_db": 9.5,
            "deadband_db": 0.2,
            "sub_trim_db": 1.2,
            "hi_byp_db": -10.0,
            "sub_dom_gate_db": -20.0,
            "loud_boost_db": 0.0,
        },
        "pt_js_mae": 0.50,
    },
    "dyn_punch_deharsh": {
        "pdc_def": 24,
        "pdc_act": 24,
        "neutral_tol": 0.02,
        "align_pdc": True,
        "neutral": {"wet_pct": 0.0},
        "active": {
            "low_punch_db": 1.5,
            "snap_db": 1.6,
            "onset_thresh_db": 2.4,
            "deharsh_thresh_db": -26.0,
            "deharsh_max_cut_db": 3.0,
            "deharsh_side_bias_db": 3.0,
            "quiet_bypass_db": -30.0,
            "wet_pct": 100.0,
            "sustain_db": -1.5,
        },
        "pt_js_mae": 0.45,
        "check_fusion_equiv": True,
    },
    "shell_authority_bus": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral_tol": 0.02,
        "align_pdc": True,
        "neutral": {
            "in_trim_db": 0.0,
            "attack_snap_db": 0.0,
            "mud_cut_db": 0.0,
            "par_blend_db": -60.0,
            "side_hi_trim_db": 0.0,
            "out_trim_db": 0.0,
            "room_bloom_pct": 0.0,
        },
        "active": {
            "in_trim_db": 0.0,
            "attack_snap_db": 1.5,
            "mud_freq_hz": 450.0,
            "mud_cut_db": -1.8,
            "glue_thresh_db": -27.0,
            "harm_drive": 1.55,
            "body_190_db": 2.2,
            "room_bloom_pct": 0.0,
            "par_blend_db": -12.5,
            "side_hi_trim_db": -0.8,
            "quiet_guard_db": -34.0,
            "out_trim_db": 0.0,
        },
        "extra": {"label": "Room=15%", "vals": {"room_bloom_pct": 15.0}, "pt_js_mae": 0.60},
        "pt_js_mae": 0.55,
    },
    "velvet_detune_stage": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral_tol": 0.02,
        "align_pdc": True,
        "neutral": {
            "sub_mono_pct": 0.0,
            "side_trim_150_400_db": 0.0,
            "side_trim_400_1k_db": 0.0,
            "side_trim_1k_2k5_db": 0.0,
            "side_trim_2k5_6k_db": 0.0,
            "side_trim_hi_6k_db": 0.0,
            "width_pct": 0.0,
            "detune_mix_pct": 0.0,
            "narrow_widen_db": 0.0,
            "wet_pct": 100.0,
        },
        "active": {
            "sub_xover_hz": 150.0,
            "sub_mono_pct": 100.0,
            "side_trim_150_400_db": -1.5,
            "side_trim_400_1k_db": 0.8,
            "side_trim_1k_2k5_db": 1.2,
            "side_trim_2k5_6k_db": -1.0,
            "side_trim_hi_6k_db": -2.0,
            "width_pct": 25.0,
            "detune_mix_pct": 18.0,
            "detune_cents": 8.5,
            "narrow_widen_db": 1.5,
            "wet_pct": 100.0,
            "quad_mode": 0.0,
        },
        "extra": {
            "label": "PureQuad",
            "vals": {"quad_mode": 1.0, "detune_mix_pct": 0.0},
            "pt_js_mae": 0.50,
        },
        "pt_js_mae": 0.45,
    },
    "ms_tube_side_sculpt": {
        "pdc_def": 5,
        "pdc_act": 5,
        "neutral_tol": 0.02,
        "align_pdc": True,
        "neutral": {
            "mid_triode_pct": 0.0,
            "side_pentode_pct": 0.0,
            "side_deess_cut_db": 0.0,
            "max_side_tuck_db": 0.0,
            "soft_clip_ceil_db": 6.0,
            "wet_pct": 100.0,
            "os_mode": 0.0,
        },
        "active": {
            "mid_triode_pct": 30.0,
            "mid_even_bias_pct": 45.0,
            "side_pentode_pct": 24.0,
            "side_deess_thresh_db": -22.0,
            "side_deess_cut_db": 2.5,
            "cohesion_corr": 0.55,
            "max_side_tuck_db": 4.0,
            "soft_clip_ceil_db": -1.0,
            "wet_pct": 100.0,
            "os_mode": 0.0,
        },
        "extra": {"label": "1x OS", "vals": {"os_mode": 1.0}, "pdc": 0, "pt_js_mae": 0.40},
        "pt_js_mae": 0.35,
    },
    # --- Spectral, Reverb & Limiting (7) ---
    "fdn_depth": {
        "pdc_def": 0,
        "pdc_act": 0,
        "neutral": None,
        "skip_neutral": True,
        "skip": 128,
        "active": {
            "pre_delay_ms": 18.0,
            "decay_s": 0.65,
            "hf_damp_hz": 5500.0,
            "lf_hp_hz": 320.0,
            "stereo_width": 1.0,
            "wet_db": 0.0,
            "fdn_lpf_hz": 20000.0,
            "er_db": -60.0,
        },
        "extra": {
            "label": "LPF+ER",
            "vals": {"fdn_lpf_hz": 5800.0, "er_db": -10.0},
            "skip": 128,
            "pt_js_mae": 0.25,
            "js_orig_mae": 0.02,
        },
        "pt_js_mae": 0.20,
        "js_orig_mae": 0.02,
    },
    "adaptive_dual_limiter": {
        "pdc_def": 29,
        "pdc_act": 29,
        "skip": 29,
        "neutral": {"wet_pct": 0.0},
        "active": {
            "input_drive_db": 3.5,
            "opto_gr_cap_db": 1.0,
            "sub_shave_db": 0.8,
            "trans_rel_ms": 8.5,
            "sust_rel_ms": 115.0,
            "chan_link_pct": 75.0,
            "tp_ceiling_db": -1.35,
            "wet_pct": 100.0,
            "bb_clip_amt": 1.0,
            "ms_link_pct": 100.0,
        },
        "extra": {
            "label": "MS70+PureLim",
            "vals": {"ms_link_pct": 70.0, "bb_clip_amt": 0.0},
            "skip": 64,
            "pt_js_mae": 0.35,
            "js_orig_mae": 0.02,
        },
        "pt_js_mae": 0.25,
        "js_orig_mae": 0.02,
    },
    "spectral_deharsh": {
        "pdc_def": 2047,
        "pdc_act": 2047,
        "skip": 2047,
        "neutral": {"strength": 0.0, "max_cut_db": 0.0},
        "active": {
            "lo_hz": 1500.0,
            "hi_hz": 12000.0,
            "thresh_db": 3.0,
            "max_cut_db": 9.0,
            "strength": 1.2,
            "knee_db": 2.0,
            "attack_ms": 15.0,
            "release_ms": 90.0,
        },
        "pt_js_mae": 0.08,
        "js_orig_mae": 0.02,
    },
    "bark_unmask_eq": {
        "pdc_def": 1023,
        "pdc_act": 1023,
        "skip": 1023,
        "neutral": {"depth_pct": 0.0, "max_cut_db": 0.0},
        "active": {
            "min_hz": 180.0,
            "max_hz": 6500.0,
            "max_cut_db": 4.0,
            "depth_pct": 75.0,
            "margin_db": 6.0,
            "att_ms": 5.0,
            "rel_ms": 55.0,
            "mid_focus_pct": 85.0,
            "zero_sum_pct": 50.0,
            "sc_gate_db": -52.0,
            "wet_pct": 100.0,
            "transient_trig_pct": 0.0,
        },
        "pt_js_mae": 0.25,
        "js_orig_mae": 0.02,
    },
    "auditory_unmask_eq": {
        "pdc_def": 2047,
        "pdc_act": 2047,
        "skip": 2047,
        "neutral": {"unmask_tame_pct": 0.0, "unmask_recover_pct": 0.0},
        "active": {
            "unmask_tame_pct": 45.0,
            "unmask_recover_pct": 35.0,
            "unmask_bright_tilt_db": 0.25,
            "low_limit_hz": 90.0,
            "high_limit_hz": 14000.0,
            "unmask_max_move_db": 3.0,
            "quiet_guard_db": -36.0,
            "wet_pct": 100.0,
        },
        "extra": {
            "label": "QG_quiet",
            "quiet_scale": 0.01,
            "vals": {"quiet_guard_db": -24.0},
            "skip": 2048,
            "max_mae": 0.01,
        },
        "pt_js_mae": 0.25,
        "js_orig_mae": 0.02,
    },
    "sub_contour": {
        "pdc_def": 9215,
        "pdc_act": 9215,
        "skip": 9215,
        "neutral": {"sub_contrast_pct": 0.0, "sub_gain_db": 0.0},
        "active": {
            "sub_contrast_pct": 45.0,
            "mode": 0.0,
            "sub_gain_db": 0.8,
            "sub_low_hz": 25.0,
            "sub_high_hz": 220.0,
            "channel_mode": 0.0,
            "side_contrast_pct": 0.0,
            "side_mode": 0.0,
            "monitor": 0.0,
            "mix_pct": 100.0,
        },
        "extra": {
            "label": "Smooth+MS",
            "vals": {"mode": 1.0, "channel_mode": 1.0, "side_contrast_pct": 35.0, "side_mode": 1.0},
            "skip": 2048,
            "pt_js_mae": 0.25,
            "js_orig_mae": 0.02,
        },
        "pt_js_mae": 0.20,
        "js_orig_mae": 0.02,
    },
    "tonal_fizz_suppressor": {
        "pdc_def": 2047,
        "pdc_act": 2047,
        "skip": 2047,
        "neutral": {"tonal_pct": 0.0, "fizz_pct": 0.0},
        "active": {
            "tonal_min_hz": 1000.0,
            "tonal_max_hz": 6500.0,
            "fizz_min_hz": 3200.0,
            "fizz_max_hz": 10500.0,
            "tonal_pct": 55.0,
            "fizz_pct": 55.0,
            "side_bias_pct": 70.0,
            "transient_protect_pct": 65.0,
            "rel_ms": 95.0,
            "quiet_guard_db": -40.0,
            "wet_pct": 100.0,
        },
        "pt_js_mae": 0.25,
        "js_orig_mae": 0.02,
    },
}
