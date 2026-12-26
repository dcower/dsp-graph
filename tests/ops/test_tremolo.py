"""Unit, autograd, MPS, and JSFX parity tests for `LfoTremolo`."""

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


def _build_trem_graph() -> dg.DspGraph:
    g = dg.GraphBuilder("test_lfo_tremolo", desc="Test LfoTremolo")
    rate = g.param("rate_hz", "Rate (Hz)", 0.1, 15.0, 2.5)
    depth = g.param("depth", "Depth", 0.0, 1.0, 0.7)
    wf = g.param("waveform", "Waveform", 0.0, 1.0, 0.5)
    st = g.param("stereo_phase_deg", "Stereo Phase (deg)", 0.0, 180.0, 90.0)
    x = g.input()
    return g.build(
        g.lfo_tremolo(x, rate, depth=depth, waveform=wf, stereo_phase_deg=st, name="trm")
    )


def test_tremolo_autograd() -> None:
    gr = _build_trem_graph()
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    x = torch.randn(1, 2, 4096, requires_grad=True)
    y = mod(x)
    (y**2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in mod.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.skipif(not HAS_MPS, reason="MPS unavailable")
def test_tremolo_mps_parity() -> None:
    gr = _build_trem_graph()
    x = np.random.default_rng(7).standard_normal((2, 8192)).astype(np.float32) * 0.25
    mc = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mm = dg.compile_torch_module(gr, sr=SR, device="mps")
    with torch.no_grad():
        yc = mc(torch.from_numpy(x).unsqueeze(0))[0].numpy()
        ym = mm(torch.from_numpy(x).unsqueeze(0).to("mps")).cpu()[0].numpy()
    esr = 10.0 * math.log10((np.sum((yc - ym) ** 2) + 1e-30) / np.sum(yc**2))
    assert esr < -100.0, f"LfoTremolo MPS ESR {esr:.2f} dB"


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge unavailable")
@pytest.mark.parametrize("wf,st_deg", [(0.0, 0.0), (0.5, 90.0), (1.0, 180.0)])
def test_tremolo_jsfx_exact_parity(wf: float, st_deg: float) -> None:
    gr = _build_trem_graph()
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mod.set_param_values(
        {"rate_hz": 3.2, "depth": 0.75, "waveform": wf, "stereo_phase_deg": st_deg}
    )
    x = np.random.default_rng(19).standard_normal((2, 16384)).astype(np.float32) * 0.3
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
    esr = 10.0 * math.log10((np.sum((y_pt - y_js) ** 2) + 1e-30) / np.sum(y_pt**2))
    assert esr < -105.0, f"LfoTremolo wf={wf} st={st_deg} PT<->JS ESR {esr:.2f} dB"
