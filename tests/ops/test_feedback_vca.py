"""Unit, autograd, MPS, and JSFX parity tests for `FeedbackVca`."""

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


def _build_fbv_graph() -> dg.DspGraph:
    g = dg.GraphBuilder("test_fb_vca", desc="Test FeedbackVca")
    sus = g.param("sustain_db", "Sustain (dB)", 0.0, 36.0, 12.0)
    rel = g.param("release_ms", "Release (ms)", 100.0, 2500.0, 250.0)
    att = g.param("attack_ms", "Attack (ms)", 0.5, 30.0, 2.0)
    pre_g = g.derive("pre_g", dg.p_db_to_lin(sus))
    x = g.input("stereo")
    return g.build(g.feedback_vca(x, x, pre_g=pre_g, att_ms=att, rel_ms=rel, name="fbv"))


def test_feedback_vca_autograd() -> None:
    gr = _build_fbv_graph()
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    x = (torch.randn(1, 2, 4096) * 0.4).requires_grad_(True)
    y = mod(x)
    (y**2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in mod.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.skipif(not HAS_MPS, reason="MPS unavailable")
def test_feedback_vca_mps_parity() -> None:
    gr = _build_fbv_graph()
    x = np.random.default_rng(7).standard_normal((2, 8192)).astype(np.float32) * 0.35
    mc = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mm = dg.compile_torch_module(gr, sr=SR, device="mps")
    with torch.no_grad():
        yc = mc(torch.from_numpy(x).unsqueeze(0))[0].numpy()
        ym = mm(torch.from_numpy(x).unsqueeze(0).to("mps")).cpu()[0].numpy()
    esr = 10.0 * math.log10((np.sum((yc - ym) ** 2) + 1e-30) / np.sum(yc**2))
    assert esr < -100.0, f"FeedbackVca MPS ESR {esr:.2f} dB"


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge unavailable")
@pytest.mark.parametrize("sus_db,rel_ms", [(0.0, 250.0), (12.0, 150.0), (24.0, 800.0)])
def test_feedback_vca_jsfx_exact_parity(sus_db: float, rel_ms: float) -> None:
    gr = _build_fbv_graph()
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mod.set_param_values({"sustain_db": sus_db, "release_ms": rel_ms, "attack_ms": 2.0})
    x = np.random.default_rng(19).standard_normal((2, 16384)).astype(np.float32) * 0.35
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
    assert esr < -100.0, f"FeedbackVca sus={sus_db} rel={rel_ms} PT<->JS ESR {esr:.2f} dB"


def test_feedback_vca_rejects_mono() -> None:
    g = dg.GraphBuilder("fbv_mono", desc="mono reject")
    x = g.input("mono")
    with pytest.raises(ValueError, match="stereo"):
        g.feedback_vca(x, x, name="vca")
