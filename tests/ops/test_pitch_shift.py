"""Unit, pitch-accuracy, autograd, and PT<->JSFX parity tests for the `PitchShift` op."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

import dsp_graph as dg
from dsp_graph._ysfx import JSFXProcessor, is_ysfx_available

SR = 48000
REPO_ROOT = Path(__file__).resolve().parents[2]
HAS_YSFX = is_ysfx_available()


def _build_pitch_graph() -> dg.DspGraph:
    g = dg.GraphBuilder("test_pitch_shift", desc="Test PitchShift")
    semi = g.param("semitones", "Pitch (st)", -24.0, 24.0, -12.0, step=0.1)
    win = g.param("window_ms", "Window (ms)", 10.0, 80.0, 36.0, step=1.0)
    x = g.input("stereo")
    return g.build(g.pitch_shift(x, semi, window_ms=win, max_samples=4096, name="ps"))


@pytest.mark.parametrize(
    "semitones,target_hz", [(-12.0, 220.0), (12.0, 880.0), (-7.0, 440.0 * 2.0 ** (-7.0 / 12.0))]
)
def test_pitch_shift_frequency_accuracy(semitones: float, target_hz: float) -> None:
    gr = _build_pitch_graph()
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mod.set_param_values({"semitones": semitones, "window_ms": 36.0})
    t = torch.arange(SR, dtype=torch.float32) / float(SR)
    tone = 0.5 * torch.sin(2.0 * math.pi * 440.0 * t)
    x = torch.stack([tone, tone], dim=0).unsqueeze(0)
    with torch.no_grad():
        y = mod(x)[0, 0, 4096:].numpy()
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), 1.0 / SR)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - target_hz) < 8.0, (
        f"semitones={semitones}: peak {peak_hz:.1f} Hz != {target_hz:.1f} Hz"
    )


def test_pitch_shift_autograd_and_batch() -> None:
    gr = _build_pitch_graph()
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mod.set_param_values({"semitones": -5.0, "window_ms": 32.0})
    x = torch.randn(2, 2, 4096, requires_grad=True)
    y = mod(x)
    assert y.shape == (2, 2, 4096)
    loss = (y**2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in mod.parameters())


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge not available")
@pytest.mark.parametrize("semitones", [-12.0, -5.0, 0.0, 7.0, 12.0])
def test_pitch_shift_pt_jsfx_parity(semitones: float) -> None:
    gr = _build_pitch_graph()
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mod.set_param_values({"semitones": semitones, "window_ms": 36.0})
    sl = mod.to_sliders()

    rng = np.random.default_rng(42)
    t = np.arange(24000, dtype=np.float32) / float(SR)
    s_l = (0.3 * np.sin(2.0 * math.pi * 330.0 * t) + 0.1 * rng.standard_normal(len(t))).astype(
        np.float32
    )
    s_r = (0.3 * np.sin(2.0 * math.pi * 440.0 * t) + 0.1 * rng.standard_normal(len(t))).astype(
        np.float32
    )
    x_cn = np.stack([s_l, s_r], axis=0)

    with torch.no_grad():
        y_pt = mod(
            torch.from_numpy(x_cn).unsqueeze(0),
            param_overrides={"semitones": semitones, "window_ms": 36.0},
        )[0].numpy()

    with tempfile.TemporaryDirectory() as td:
        js_p = dg.write_generated_jsfx(gr, jsfx_root=Path(td))
        proc = JSFXProcessor(str(js_p), sr=SR, block_size=256, import_root=REPO_ROOT / "jsfx")
        try:
            proc.set_sliders(sl)
            y_js = proc.process(
                np.ascontiguousarray(x_cn.T, dtype=np.float32), compensate_pdc=True
            )[:, :2].T
        finally:
            proc.close()

    diff = y_pt[:, 2048:] - y_js[:, 2048:]
    esr_db = 10.0 * math.log10(
        (float(np.sum(diff**2)) + 1e-30) / (float(np.sum(y_pt[:, 2048:] ** 2)) + 1e-30)
    )
    assert esr_db < -85.0, f"semitones={semitones}: PT<->JSFX ESR={esr_db:.2f} dB >= -85 dB"


def test_pitch_shift_diatonic_major_vs_minor() -> None:
    """D4 shifted by -4th (-3 diatonic steps) yields A3 (-5 st) in C Major and Ab3 (-6 st) in C Minor."""
    gr = dg.build_plugin("pitch_harmonizer")
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    f_in = 293.6648  # D4
    t = torch.arange(SR, dtype=torch.float32) / float(SR)
    tone = 0.5 * torch.sin(2.0 * math.pi * f_in * t)
    x = torch.stack([tone, tone], dim=0).unsqueeze(0)

    def _peak_st(sig_1d: np.ndarray) -> float:
        seg = sig_1d[SR // 3 :]
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        fr = np.fft.rfftfreq(len(seg), 1.0 / SR)
        return 12.0 * math.log2(max(float(fr[int(np.argmax(spec))]), 1.0) / f_in)

    base = {
        "voice1_st": -5.0,
        "voice1_db": 0.0,
        "voice2_db": -48.0,
        "dry_db": -48.0,
        "scale_root": 0.0,
        "voice1_diatonic": -3.0,
    }
    with torch.no_grad():
        st_maj = _peak_st(mod(x, param_overrides={**base, "scale_mode": 1.0})[0, 0].numpy())
        st_min = _peak_st(mod(x, param_overrides={**base, "scale_mode": 2.0})[0, 0].numpy())
    assert abs(st_maj - (-5.0)) < 0.6, f"C Major D4 -4th expected -5 st, got {st_maj:+.2f} st"
    assert abs(st_min - (-6.0)) < 0.6, f"C Minor D4 -4th expected -6 st, got {st_min:+.2f} st"
    assert st_maj - st_min > 0.6, (
        f"Expected Major > Minor by ~1 st: maj={st_maj:+.2f}, min={st_min:+.2f}"
    )

    if HAS_YSFX:
        js_p = REPO_ROOT / "jsfx/alchemist_gen/pitch_harmonizer"
        x_cn = np.ascontiguousarray(x[0].numpy().T, dtype=np.float32)
        js_res = {}
        for mode_v in (1.0, 2.0):
            mod.set_param_values({**base, "scale_mode": mode_v})
            proc = JSFXProcessor(str(js_p), sr=SR, block_size=256, import_root=REPO_ROOT / "jsfx")
            try:
                proc.set_sliders(mod.to_sliders())
                js_res[mode_v] = _peak_st(proc.process(x_cn, compensate_pdc=True)[:, 0])
            finally:
                proc.close()
        assert abs(js_res[1.0] - (-5.0)) < 0.6
        assert abs(js_res[2.0] - (-6.0)) < 0.6
        assert js_res[1.0] - js_res[2.0] > 0.6
