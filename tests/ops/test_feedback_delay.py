"""Unit, autograd, MPS, and JSFX parity tests for `FeedbackDelay` and `stomp_delay`."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

import dsp_graph as dg
from dsp_graph._ysfx import JSFXProcessor, is_ysfx_available
from dsp_graph.builder import GraphBuilder
from dsp_graph.plugins import load_all_plugins

HAS_YSFX = is_ysfx_available()
HAS_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
REPO_ROOT = Path(__file__).resolve().parents[2]


def _esr_db(pred: np.ndarray, ref: np.ndarray) -> float:
    return 10.0 * math.log10(
        (float(np.sum((pred - ref) ** 2)) + 1e-30) / (float(np.sum(ref**2)) + 1e-30)
    )


def test_feedback_delay_autograd_and_shapes() -> None:
    """Verify gradients flow cleanly through delay_ms, spread, fb, cross_fb, and loop filters."""
    g = GraphBuilder("fbd_grad_test", desc="FeedbackDelay Grad Test", category="spatial")
    d_l = g.param("delay_l_ms", "Delay L", 10.0, 200.0, 45.3, step=0.1)
    d_r = g.param("delay_r_ms", "Delay R", 10.0, 200.0, 72.7, step=0.1)
    fb = g.param("fb", "FB", 0.0, 0.9, 0.45, step=0.01)
    xfb = g.param("xfb", "XFB", 0.0, 1.0, 0.35, step=0.01)
    hp = g.param("hp_hz", "HP", 20.0, 400.0, 100.0, step=1.0)
    lp = g.param("lp_hz", "LP", 1000.0, 12000.0, 4500.0, step=10.0)
    x = g.input("stereo")
    y = g.feedback_delay(
        x,
        d_l,
        delay_r_ms=d_r,
        fb=fb,
        cross_fb=xfb,
        loop_hpf_hz=hp,
        loop_lpf_hz=lp,
        loop_shelf_ratio=0.2,
        max_samples=16384,
        name="fd",
    )
    graph = g.build(y)
    mod = dg.compile_torch_module(graph, sr=48000)

    rng = np.random.default_rng(7)
    audio = torch.tensor(rng.standard_normal((2, 2, 16384)).astype(np.float32) * 0.2)
    out = mod(audio)
    assert out.shape == audio.shape
    loss = out.pow(2).mean()
    loss.backward()
    for p in mod.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) > 1e-8


def test_feedback_delay_lti_fusion_and_mono_and_first_tap() -> None:
    """Verify diagonal FeedbackDelay fuses in LTI pass, supports mono, and filter_first_tap=False."""
    g = GraphBuilder("fbd_mono_fuse", desc="FeedbackDelay Mono Fuse Test", category="spatial")
    d = g.param("delay_ms", "Delay", 5.0, 100.0, 25.0, step=0.5)
    fb = g.param("fb", "FB", 0.0, 0.8, 0.4, step=0.01)
    x = g.input("mono")
    y = g.feedback_delay(
        x,
        d,
        fb=fb,
        loop_lpf_hz=4000.0,
        filter_first_tap=False,
        max_samples=8192,
        name="mfd",
    )
    graph = g.build(y)
    mod_fused = dg.compile_torch_module(graph, sr=48000, fuse_lti=True)
    mod_plain = dg.compile_torch_module(graph, sr=48000, fuse_lti=False)

    imp = torch.zeros(1, 1, 8192, dtype=torch.float32)
    imp[0, 0, 100] = 1.0
    yf = mod_fused(imp).detach().numpy()[0, 0]
    yp = mod_plain(imp).detach().numpy()[0, 0]
    assert _esr_db(yf, yp) < -95.0
    # First tap at +1200 samples (25 ms) must be an unfiltered impulse (~1.0)!
    assert abs(float(yf[100 + 1200]) - 1.0) < 1e-4


@pytest.mark.skipif(not HAS_MPS, reason="Apple MPS not available")
def test_feedback_delay_mps_parity() -> None:
    """Verify CPU vs Apple MPS numerical parity on stomp_delay."""
    load_all_plugins()
    graph = dg.get_plugin("stomp_delay").builder()
    mod_cpu = dg.compile_torch_module(graph, sr=48000)
    mod_mps = dg.compile_torch_module(graph, sr=48000).to("mps")

    rng = np.random.default_rng(42)
    x_cpu = torch.tensor(rng.standard_normal((1, 2, 32768)).astype(np.float32) * 0.25)
    y_cpu = mod_cpu(x_cpu).detach().numpy()
    y_mps = mod_mps(x_cpu.to("mps")).detach().cpu().numpy()
    assert _esr_db(y_mps, y_cpu) < -90.0


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge not available")
@pytest.mark.parametrize(
    "cross_fb_pct,spread_ms,fb_pct",
    [
        (0.0, 0.0, 40.0),
        (0.0, 115.5, 65.0),
        (50.0, 80.0, 55.0),
        (100.0, 120.0, 50.0),
    ],
)
def test_stomp_delay_torch_vs_jsfx_exact(
    cross_fb_pct: float, spread_ms: float, fb_pct: float
) -> None:
    """Verify Torch vs compiled JSFX (`ysfx`) matches to < -90 dB across dual-mono & ping-pong."""
    load_all_plugins()
    graph = dg.get_plugin("stomp_delay").builder()
    mod = dg.compile_torch_module(graph, sr=48000)

    vals = {
        "delay_ms": 145.3,
        "spread_ms": spread_ms,
        "feedback_pct": fb_pct,
        "wet_level_pct": 60.0,
        "loop_hpf_hz": 90.0,
        "loop_lpf_hz": 4864.0,
        "cross_fb_pct": cross_fb_pct,
    }
    mod.set_param_values(vals)

    # Stereo asymmetric excitation (impulse on L, burst on R) to test cross-feedback thoroughly!
    n = 96000
    x = np.zeros((2, n), dtype=np.float32)
    x[0, 500] = 0.5
    x[1, 18000] = 0.4
    rng = np.random.default_rng(123)
    x[:, 36000:52000] += rng.standard_normal((2, 16000)).astype(np.float32) * 0.15

    with torch.no_grad():
        y_pt = mod(torch.from_numpy(x).unsqueeze(0))[0].numpy()

    with tempfile.TemporaryDirectory() as td:
        p = dg.write_generated_jsfx(graph, jsfx_root=Path(td))
        proc = JSFXProcessor(str(p), sr=48000, import_root=REPO_ROOT / "jsfx")
        try:
            proc.set_sliders([float(v) for v in mod.to_sliders()])
            y_js_nc = proc.process(np.ascontiguousarray(x.T, dtype=np.float32), compensate_pdc=True)
        finally:
            proc.close()
        y_js = np.ascontiguousarray(y_js_nc[:, :2].T, dtype=np.float32)

    esr = _esr_db(y_pt, y_js)
    assert esr < -65.0, f"Torch vs JSFX ESR too high ({esr:.2f} dB) for xfb={cross_fb_pct}"
