"""Unit, autograd, MPS, and JSFX parity tests for `AllpassPhaser` and `phaser_4stage`."""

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


def test_allpass_phaser_autograd_and_mono() -> None:
    """Verify gradients flow through rate, sweep bounds, feedback, and stereo phase."""
    g = GraphBuilder("ph_grad_test", desc="AllpassPhaser Grad Test", category="spatial")
    rate = g.param("rate_hz", "Rate", 0.1, 5.0, 0.8, step=0.05)
    fmin = g.param("f_min_hz", "Min Hz", 80.0, 600.0, 220.0, step=5.0)
    fmax = g.param("f_max_hz", "Max Hz", 800.0, 5000.0, 2200.0, step=10.0)
    fb = g.param("fb", "FB", -0.8, 0.8, 0.45, step=0.01)
    st = g.param("st_deg", "Stereo Deg", 0.0, 180.0, 90.0, step=1.0)
    x = g.input("stereo")
    y = g.allpass_phaser(
        x,
        rate,
        f_min_hz=fmin,
        f_max_hz=fmax,
        feedback=fb,
        stereo_phase_deg=st,
        n_stages=4,
        sweep="log",
        lfo_shape="sin",
        name="ph",
    )
    mod = dg.compile_torch_module(g.build(y), sr=48000)
    rng = np.random.default_rng(11)
    audio = torch.tensor(rng.standard_normal((2, 2, 16384)).astype(np.float32) * 0.2)
    out = mod(audio)
    assert out.shape == audio.shape
    out.pow(2).mean().backward()
    for p in mod.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) > 1e-8


@pytest.mark.skipif(not HAS_MPS, reason="Apple MPS not available")
def test_phaser_4stage_mps_parity() -> None:
    """Verify CPU vs Apple MPS numerical parity on phaser_4stage."""
    load_all_plugins()
    graph = dg.get_plugin("phaser_4stage").builder()
    mod_cpu = dg.compile_torch_module(graph, sr=48000)
    mod_mps = dg.compile_torch_module(graph, sr=48000).to("mps")

    rng = np.random.default_rng(19)
    x_cpu = torch.tensor(rng.standard_normal((1, 2, 32768)).astype(np.float32) * 0.2)
    y_cpu = mod_cpu(x_cpu).detach().numpy()
    y_mps = mod_mps(x_cpu.to("mps")).detach().cpu().numpy()
    assert _esr_db(y_mps, y_cpu) < -90.0


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge not available")
@pytest.mark.parametrize(
    "res_pct,rate_hz,mono_lfo",
    [
        (0.0, 0.5, 0.0),
        (55.0, 0.5, 0.0),
        (75.0, 1.2, 1.0),
    ],
)
def test_phaser_4stage_torch_vs_jsfx(res_pct: float, rate_hz: float, mono_lfo: float) -> None:
    """Verify quasi-static OLA PyTorch matches sample-rate JSFX (`ysfx`) cleanly."""
    load_all_plugins()
    graph = dg.get_plugin("phaser_4stage").builder()
    mod = dg.compile_torch_module(graph, sr=48000)
    vals = {
        "rate_hz": rate_hz,
        "resonance_pct": res_pct,
        "wet_level_pct": 50.0,
        "f_min_hz": 230.0,
        "f_max_hz": 2250.0,
        "stereo_phase_deg": 120.0,
        "mono_lfo": mono_lfo,
    }
    mod.set_param_values(vals)

    rng = np.random.default_rng(77)
    x = rng.standard_normal((2, 48000)).astype(np.float32) * 0.15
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

    esr = _esr_db(y_pt[:, 1024:-1024], y_js[:, 1024:-1024])
    assert esr < -24.0, f"Torch OLA vs JSFX ESR too high ({esr:.2f} dB) for res={res_pct}"
