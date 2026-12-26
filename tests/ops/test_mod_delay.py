"""Unit, autograd, MPS, and JSFX parity tests for `ModDelay`."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

import dsp_graph as dg
from dsp_graph._ysfx import JSFXProcessor, is_ysfx_available
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions

SR = 48000
HAS_YSFX = is_ysfx_available()
HAS_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_md_graph(sweep: str = "exp", lfo_shape: str = "tri") -> dg.DspGraph:
    g = dg.GraphBuilder("test_mod_delay", desc="Test ModDelay")
    rate = g.param("rate_hz", "Rate (Hz)", 0.05, 8.0, 0.35)
    dmin = g.param("delay_min_ms", "Min Delay (ms)", 0.2, 10.0, 0.6)
    dmax = g.param("delay_max_ms", "Max Delay (ms)", 0.5, 25.0, 3.8)
    fb = g.param("feedback", "Feedback", -0.85, 0.85, 0.45)
    tone = g.param("tone_hz", "Tone (Hz)", 500.0, 18000.0, 8000.0)
    st = g.param("stereo_phase_deg", "Stereo Phase (deg)", 0.0, 180.0, 90.0)
    x = g.input()
    y = g.mod_delay(
        x,
        rate,
        delay_min_ms=dmin,
        delay_max_ms=dmax,
        feedback=fb,
        tone_hz=tone,
        stereo_phase_deg=st,
        sweep=sweep,
        lfo_shape=lfo_shape,
        name="md",
    )
    return g.build(g.parallel_sum((x, y), (1.0, 0.7), name="mix"))


def test_mod_delay_autograd() -> None:
    gr = _build_md_graph()
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    x = torch.randn(1, 2, 4096, requires_grad=True)
    y = mod(x)
    (y**2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in mod.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.skipif(not HAS_MPS, reason="MPS unavailable")
def test_mod_delay_mps_parity() -> None:
    gr = _build_md_graph()
    x = np.random.default_rng(11).standard_normal((2, 8192)).astype(np.float32) * 0.2
    mc = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mm = dg.compile_torch_module(gr, sr=SR, device="mps")
    with torch.no_grad():
        yc = mc(torch.from_numpy(x).unsqueeze(0))[0].numpy()
        ym = mm(torch.from_numpy(x).unsqueeze(0).to("mps")).cpu()[0].numpy()
    esr = 10.0 * math.log10((np.sum((yc - ym) ** 2) + 1e-30) / np.sum(yc**2))
    assert esr < -90.0, f"ModDelay MPS ESR {esr:.2f} dB"


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge unavailable")
@pytest.mark.parametrize("fb,sweep", [(0.45, "exp"), (-0.35, "lin")])
def test_mod_delay_jsfx_parity(fb: float, sweep: str) -> None:
    gr = _build_md_graph(sweep=sweep)
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mod.set_param_values(
        {
            "rate_hz": 0.25,
            "delay_min_ms": 0.8,
            "delay_max_ms": 3.2,
            "feedback": fb,
            "tone_hz": 9000.0,
            "stereo_phase_deg": 90.0,
        }
    )
    t = np.arange(32768, dtype=np.float64) / float(SR)
    # Guitar-like multi-harmonic signal so comb notches & Doppler tracking match cleanly
    s = (
        0.18 * np.sin(2.0 * math.pi * 220.0 * t)
        + 0.12 * np.sin(2.0 * math.pi * 440.0 * t + 0.5)
        + 0.08 * np.sin(2.0 * math.pi * 880.0 * t + 1.1)
    )
    x = np.stack([s, s], axis=0).astype(np.float32)
    with torch.no_grad():
        y_pt = mod(torch.from_numpy(x).unsqueeze(0))[0].numpy()

    with tempfile.TemporaryDirectory() as td:
        p = dg.write_generated_jsfx(gr, jsfx_root=Path(td))
        assert not lint_eel_case_collisions(p.read_text(encoding="utf-8"))
        proc = JSFXProcessor(str(p), sr=SR, import_root=REPO_ROOT / "jsfx")
        try:
            proc.set_sliders([float(v) for v in mod.to_sliders()])
            y_nc = proc.process(np.ascontiguousarray(x.T, dtype=np.float32), compensate_pdc=True)
        finally:
            proc.close()
        y_js = np.ascontiguousarray(y_nc[:, :2].T, dtype=np.float32)

    s0, s1 = 4096, 32768 - 1024
    esr = 10.0 * math.log10(
        (np.sum((y_pt[:, s0:s1] - y_js[:, s0:s1]) ** 2) + 1e-30) / np.sum(y_pt[:, s0:s1] ** 2)
    )
    assert esr < -22.0, f"ModDelay fb={fb} sweep={sweep} PT<->JS ESR {esr:.2f} dB"
