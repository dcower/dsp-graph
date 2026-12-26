"""Generic capture manifest evaluator with optional ysfx parity and RT throughput checks."""

from __future__ import annotations

import json
import math
import tempfile
import time
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dsp_graph._ysfx import JSFXProcessor, is_ysfx_available
from dsp_graph.backends import compile_torch_module, write_generated_jsfx
from dsp_graph.calibration.losses import make_log_band_matrix
from dsp_graph.core.graph import DspGraph


@dataclass(frozen=True)
class TrackScore:
    """Per-track capture comparison metrics."""

    name: str
    mae_db: float
    drms_db: float
    sub_mae_db: float
    ysfx_esr_db: float | None = None


@dataclass(frozen=True)
class ManifestReport:
    """Aggregate capture evaluation report across a manifest."""

    plugin_name: str
    n_tracks: int
    median_mae_db: float
    median_abs_drms_db: float
    median_sub_mae_db: float
    worst_track: TrackScore | None
    tracks: tuple[TrackScore, ...]
    jsfx_rt_mono: float | None = None
    jsfx_rt_stereo: float | None = None

    def format_summary(self) -> str:
        w = self.worst_track
        w_str = f"{w.name}({w.mae_db:.2f}dB, {w.drms_db:+.2f})" if w is not None else "n/a"
        rt_str = ""
        if self.jsfx_rt_mono is not None:
            rt_str = f" | mono={self.jsfx_rt_mono:.1f}xRT"
        if self.jsfx_rt_stereo is not None:
            rt_str += f" stereo={self.jsfx_rt_stereo:.1f}xRT"
        return (
            f"{self.plugin_name:22s} (n={self.n_tracks:2d}) | "
            f"medMAE={self.median_mae_db:.2f}dB med|dR|={self.median_abs_drms_db:.2f}dB "
            f"subMAE={self.median_sub_mae_db:.2f}dB | worst={w_str}{rt_str}"
        )


def _read_wav_f32(path: Path) -> tuple[np.ndarray, int]:
    """Read PCM16/24/32 or IEEE-float32 WAV as ``(samples, channels)`` float32 array."""
    data = path.read_bytes()
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        pos = 12
        fmt_tag = 0
        n_ch = 1
        sr = 48000
        bits = 16
        raw = b""
        while pos + 8 <= len(data):
            cid = data[pos : pos + 4]
            csz = int.from_bytes(data[pos + 4 : pos + 8], "little")
            body = data[pos + 8 : pos + 8 + csz]
            if cid == b"fmt " and len(body) >= 16:
                fmt_tag = int.from_bytes(body[0:2], "little")
                n_ch = int.from_bytes(body[2:4], "little")
                sr = int.from_bytes(body[4:8], "little")
                bits = int.from_bytes(body[14:16], "little")
            elif cid == b"data":
                raw = body
            pos += 8 + csz + (csz & 1)
        if fmt_tag == 3 and bits == 32:
            arr = np.frombuffer(raw, dtype="<f4").reshape(-1, n_ch).copy()
            return arr, sr
        if fmt_tag == 1 and bits == 24:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            v = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            v = np.where(v & 0x800000, v - 0x1000000, v)
            return (v.astype(np.float32) / 8388608.0).reshape(-1, n_ch), sr
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        return (np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0).reshape(-1, n_ch), sr
    if sw == 4:
        return (np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0).reshape(
            -1, n_ch
        ), sr
    raise ValueError(f"Unsupported WAV format in {path}")


def _welch_smae_np(a: np.ndarray, b: np.ndarray, sr: int, bmat: np.ndarray) -> float:
    nfft = 16384
    hop = 4096
    n = min(len(a), len(b))
    if n < nfft:
        return 0.0
    win = np.hanning(nfft).astype(np.float64)
    pa = np.zeros(nfft // 2 + 1, dtype=np.float64)
    rb = np.zeros(nfft // 2 + 1, dtype=np.float64)
    for i in range(0, n - nfft + 1, hop):
        pa += np.abs(np.fft.rfft(a[i : i + nfft] * win)) ** 2
        rb += np.abs(np.fft.rfft(b[i : i + nfft] * win)) ** 2
    ea = bmat @ pa + 1e-30
    eb = bmat @ rb + 1e-30
    return float(np.mean(np.abs(10.0 * np.log10(ea / eb))))


def _extract_track_params(
    rec: Mapping[str, Any], target_module: str | None
) -> Mapping[str, Any] | None:
    if target_module is None:
        pm = rec.get("params", {})
        return pm if float(pm.get("power", 1.0)) >= 0.5 else None
    if "modules" in rec:
        for mid, pm in rec["modules"]:
            if mid == target_module and float(pm.get("power", 1.0)) >= 0.5:
                return pm
        return None
    if rec.get("module") == target_module:
        pm = rec.get("params", {})
        return pm if float(pm.get("power", 1.0)) >= 0.5 else None
    return None


def _measure_jsfx_rt(proc: JSFXProcessor, audio_nc: np.ndarray, sr: int, n_rep: int = 3) -> float:
    dur = audio_nc.shape[0] / float(sr)
    proc.process(audio_nc[: min(4096, audio_nc.shape[0])], compensate_pdc=True)
    t0 = time.perf_counter()
    for _ in range(n_rep):
        proc.process(audio_nc, compensate_pdc=True)
    elapsed = time.perf_counter() - t0
    return (dur * n_rep) / max(elapsed, 1e-9)


def evaluate_capture_manifest(
    graph: DspGraph,
    manifest_path: str | Path,
    param_map: Callable[[Mapping[str, Any]], Mapping[str, float]],
    *,
    target_module: str | None = None,
    track_filter: Callable[[Mapping[str, Any]], bool] | None = None,
    check_ysfx: bool = False,
    benchmark_rt: bool = False,
) -> ManifestReport:
    """Evaluate a compiled ``DspGraph`` against a capture ``manifest.json``."""
    mpath = Path(manifest_path)
    mdir = mpath.parent
    man = json.loads(mpath.read_text(encoding="utf-8"))
    renders_dir = mdir / "renders"
    bypass_wav = renders_dir / "00_bypass.wav"
    if not bypass_wav.exists():
        bypass_wav = mdir / "00_bypass.wav"
    x0, sr = _read_wav_f32(bypass_wav)
    ex = man.get("excitation", {})
    g0, g1 = ex.get("guitar_span", ex.get("bass_span", [0, len(x0)]))
    p0, p1 = ex.get("pink_lo", ex.get("chirp_span", [0, min(len(x0), 81920)]))
    bmat = make_log_band_matrix(16384, float(sr)).numpy().astype(np.float64)

    x_st = x0 if x0.shape[1] == 2 else np.repeat(x0[:, :1], 2, axis=1)
    xt = torch.from_numpy(np.ascontiguousarray(x_st.T)).unsqueeze(0)
    mod = compile_torch_module(graph, sr=sr)

    js_proc: JSFXProcessor | None = None
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    rt_mono: float | None = None
    rt_stereo: float | None = None
    try:
        if (check_ysfx or benchmark_rt) and is_ysfx_available():
            tmp_ctx = tempfile.TemporaryDirectory()
            p_js = write_generated_jsfx(graph, jsfx_root=Path(tmp_ctx.name))
            js_proc = JSFXProcessor(
                str(p_js), sr=sr, import_root=Path(__file__).resolve().parents[3] / "jsfx"
            )
            if benchmark_rt:
                js_proc.set_sliders([float(v) for v in mod.to_sliders()])
                seg = np.ascontiguousarray(x_st[: min(len(x_st), sr * 2)], dtype=np.float32)
                seg_m = np.ascontiguousarray(np.repeat(seg[:, :1], 2, axis=1), dtype=np.float32)
                rt_mono = _measure_jsfx_rt(js_proc, seg_m, sr)
                seg_s = seg.copy()
                seg_s[:, 1] = -seg_s[:, 1]
                rt_stereo = _measure_jsfx_rt(js_proc, seg_s, sr)

        scores: list[TrackScore] = []
        for rec in man.get("tracks", ()):
            nm = str(rec["name"])
            if nm == "00_bypass":
                continue
            pm = _extract_track_params(rec, target_module)
            if pm is None or (track_filter is not None and not track_filter(pm)):
                continue
            rp = renders_dir / f"{nm}.wav"
            if not rp.exists():
                rp = mdir / f"{nm}.wav"
            if not rp.exists():
                continue
            yr = _read_wav_f32(rp)[0][:, 0]
            ov = {k: float(v) for k, v in param_map(pm).items()}
            with torch.no_grad():
                yh = mod(xt, param_overrides=ov)[0, 0].numpy()
            mg = _welch_smae_np(yh[g0:g1], yr[g0:g1], sr, bmat)
            dg = 20.0 * math.log10(
                (float(np.sqrt(np.mean(yh[g0:g1] ** 2))) + 1e-12)
                / (float(np.sqrt(np.mean(yr[g0:g1] ** 2))) + 1e-12)
            )
            mp = _welch_smae_np(yh[p0:p1], yr[p0:p1], sr, bmat)
            esr_db: float | None = None
            if check_ysfx and js_proc is not None and not scores:
                sl_vals = [float(ov.get(p.key, p.default)) for p in graph.params]
                js_proc.set_sliders(sl_vals)
                yj = js_proc.process(
                    np.ascontiguousarray(x_st[g0:g1], dtype=np.float32), compensate_pdc=True
                )[:, 0]
                a = yh[g0:g1][256:-256]
                b = yj[256:-256]
                esr_db = 10.0 * math.log10(
                    (float(np.sum((a - b) ** 2)) + 1e-30) / (float(np.sum(a**2)) + 1e-30)
                )
            scores.append(TrackScore(nm, mg, dg, mp, esr_db))
    finally:
        if js_proc is not None:
            js_proc.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    if not scores:
        return ManifestReport(
            graph.name, 0, float("nan"), float("nan"), float("nan"), None, (), rt_mono, rt_stereo
        )
    worst = max(scores, key=lambda t: t.mae_db)
    return ManifestReport(
        plugin_name=graph.name,
        n_tracks=len(scores),
        median_mae_db=float(np.median([t.mae_db for t in scores])),
        median_abs_drms_db=float(np.median([abs(t.drms_db) for t in scores])),
        median_sub_mae_db=float(np.median([t.sub_mae_db for t in scores])),
        worst_track=worst,
        tracks=tuple(scores),
        jsfx_rt_mono=rt_mono,
        jsfx_rt_stereo=rt_stereo,
    )
