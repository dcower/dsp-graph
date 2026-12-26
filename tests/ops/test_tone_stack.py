"""Unit, autograd, LTI-fusion, MPS, and JSFX parity tests for `ToneStack`."""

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

HAS_YSFX = is_ysfx_available()
HAS_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
REPO_ROOT = Path(__file__).resolve().parents[2]


def _esr_db(pred: np.ndarray, ref: np.ndarray) -> float:
    return 10.0 * math.log10(
        (float(np.sum((pred - ref) ** 2)) + 1e-30) / (float(np.sum(ref**2)) + 1e-30)
    )


def _build_ts_graph(channels: str = "stereo") -> dg.DspGraph:
    g = GraphBuilder(f"ts_test_{channels}", desc="ToneStack Test", category="eq")
    b = g.param("bass", "Bass", 0.0, 1.0, 0.45, step=0.01)
    m = g.param("mid", "Mid", 0.0, 1.0, 0.55, step=0.01)
    t = g.param("treble", "Treble", 0.0, 1.0, 0.65, step=0.01)
    x = g.input(channels)
    y = g.tone_stack(x, b, m, t, name="ts")
    return g.build(y)


def test_tone_stack_autograd_and_lti_fusion() -> None:
    """Verify gradients flow through bass/mid/treble and LTI fusion matches standalone."""
    gr = _build_ts_graph("stereo")
    mod_f = dg.compile_torch_module(gr, sr=48000, fuse_lti=True)
    mod_p = dg.compile_torch_module(gr, sr=48000, fuse_lti=False)

    rng = np.random.default_rng(5)
    x = torch.tensor(rng.standard_normal((2, 2, 16384)).astype(np.float32) * 0.25)
    yf = mod_f(x)
    yp = mod_p(x)
    assert _esr_db(yf.detach().numpy(), yp.detach().numpy()) < -95.0
    yf.pow(2).mean().backward()
    for p in mod_f.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) > 1e-7


@pytest.mark.skipif(not HAS_MPS, reason="Apple MPS not available")
def test_tone_stack_mps_parity() -> None:
    """Verify CPU vs Apple MPS numerical parity on ToneStack."""
    gr = _build_ts_graph("stereo")
    mod_cpu = dg.compile_torch_module(gr, sr=48000)
    mod_mps = dg.compile_torch_module(gr, sr=48000).to("mps")
    rng = np.random.default_rng(13)
    x = torch.tensor(rng.standard_normal((1, 2, 16384)).astype(np.float32) * 0.25)
    assert _esr_db(mod_mps(x.to("mps")).detach().cpu().numpy(), mod_cpu(x).detach().numpy()) < -55.0


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge not available")
@pytest.mark.parametrize(
    "bass,mid,treble",
    [
        (0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (1.0, 0.2, 0.9),
        (0.2, 1.0, 0.1),
    ],
)
def test_tone_stack_torch_vs_jsfx_exact(bass: float, mid: float, treble: float) -> None:
    """Verify 3rd-order passive ToneStack matches between PyTorch FFT and JSFX DF-II-T."""
    gr = _build_ts_graph("stereo")
    mod = dg.compile_torch_module(gr, sr=48000)
    mod.set_param_values({"bass": bass, "mid": mid, "treble": treble})

    rng = np.random.default_rng(29)
    x = rng.standard_normal((2, 32768)).astype(np.float32) * 0.25
    with torch.no_grad():
        y_pt = mod(torch.from_numpy(x).unsqueeze(0))[0].numpy()

    with tempfile.TemporaryDirectory() as td:
        p = dg.write_generated_jsfx(gr, jsfx_root=Path(td))
        proc = JSFXProcessor(str(p), sr=48000, import_root=REPO_ROOT / "jsfx")
        try:
            proc.set_sliders([float(v) for v in mod.to_sliders()])
            y_js_nc = proc.process(np.ascontiguousarray(x.T, dtype=np.float32), compensate_pdc=True)
        finally:
            proc.close()
        y_js = np.ascontiguousarray(y_js_nc[:, :2].T, dtype=np.float32)

    esr = _esr_db(y_pt[:, 2048:-2048], y_js[:, 2048:-2048])
    assert esr < -58.0, f"ToneStack PT vs JSFX ESR too high ({esr:.2f} dB)"
