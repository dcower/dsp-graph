"""Unit, autograd, MPS, and JSFX parity tests for `PowerAmpSag`."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

import dsp_graph as dg
from dsp_graph._ysfx import JSFXProcessor, is_ysfx_available
from dsp_graph.ops.power_sag import _PowerAmpSagFn
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions

SR = 48000
HAS_YSFX = is_ysfx_available()
HAS_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_psag_graph() -> dg.DspGraph:
    g = dg.GraphBuilder("test_psag", desc="Test PowerAmpSag", category="track")
    pg = g.param("pre_g", "Pre Gain", 0.1, 10.0, 2.5)
    sk = g.param("sag_k", "Sag K", 0.0, 30.0, 12.0)
    og = g.param("post_g", "Post Gain", 0.1, 4.0, 1.2)
    cv = g.param("ceil", "Ceiling", 0.2, 3.0, 1.4)
    x = g.input("stereo")
    return g.build(
        g.power_amp_sag(
            x, pre_g=pg, sag_k=sk, att_ms=300.0, rel_ms=70.0, post_g=og, ceil=cv, name="ps"
        )
    )


def test_power_amp_sag_autograd_finite_diff() -> None:
    torch.manual_seed(11)
    # Piece-wise envelope: clear attack phase (0..64) then clear release phase (64..128)
    # avoiding finite-diff crossing the small (1 - rel_c) step at |ys| == env.
    ramp = torch.cat([torch.linspace(0.4, 0.9, 64), torch.full((64,), 0.05)])
    x = ramp.view(1, 1, -1).expand(1, 2, -1).clone().requires_grad_(True)
    p_vals = [2.2, 12.0, 0.02, 0.98, 1.3, 1.4]
    params = [torch.tensor(v, dtype=torch.float32, requires_grad=True) for v in p_vals]
    w = torch.randn(1, 2, 128)
    y = _PowerAmpSagFn.apply(x, *params)
    ((y * w).sum()).backward()

    eps = 1e-3
    assert x.grad is not None
    for idx in (4, 32, 70, 110):
        xp, xm = x.detach().clone(), x.detach().clone()
        xp[0, 0, idx] += eps
        xm[0, 0, idx] -= eps
        fd = (
            (_PowerAmpSagFn.apply(xp, *params) - _PowerAmpSagFn.apply(xm, *params)) * w
        ).sum().item() / (2 * eps)
        ag = x.grad[0, 0, idx].item()
        assert abs(ag - fd) < 2e-2 * max(1.0, abs(fd)), f"x grad mismatch @ {idx}: ag={ag} fd={fd}"

    for j, p in enumerate(params):
        assert p.grad is not None
        e_j = 1e-4 if j in (2, 3) else 1e-3
        pp = [t.detach().clone() for t in params]
        pm = [t.detach().clone() for t in params]
        pp[j] = pp[j] + e_j
        pm[j] = pm[j] - e_j
        fd = (
            (_PowerAmpSagFn.apply(x.detach(), *pp) - _PowerAmpSagFn.apply(x.detach(), *pm)) * w
        ).sum().item() / (2 * e_j)
        ag = p.grad.item()
        assert abs(ag - fd) < 2e-2 * max(1.0, abs(fd)), f"param[{j}] grad mismatch: ag={ag} fd={fd}"


@pytest.mark.skipif(not HAS_MPS, reason="MPS unavailable")
def test_power_amp_sag_mps_parity() -> None:
    gr = _build_psag_graph()
    x = np.random.default_rng(7).standard_normal((2, 4096)).astype(np.float32) * 0.4
    mc = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mm = dg.compile_torch_module(gr, sr=SR, device="mps")
    with torch.no_grad():
        yc = mc(torch.from_numpy(x).unsqueeze(0))[0].numpy()
        ym = mm(torch.from_numpy(x).unsqueeze(0).to("mps")).cpu()[0].numpy()
    esr = 10.0 * math.log10((np.sum((yc - ym) ** 2) + 1e-30) / np.sum(yc**2))
    assert esr < -100.0, f"PowerAmpSag MPS ESR {esr:.2f} dB"


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge unavailable")
def test_power_amp_sag_jsfx_exact_parity() -> None:
    gr = _build_psag_graph()
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mod.set_param_values({"pre_g": 3.0, "sag_k": 12.0, "post_g": 1.1, "ceil": 1.4})
    rng = np.random.default_rng(42)
    t = np.arange(8192, dtype=np.float32) / float(SR)
    env = np.where((t > 0.02) & (t < 0.12), 1.0, 0.2).astype(np.float32)
    x = np.stack(
        [
            env * (0.5 * np.sin(2.0 * np.pi * 196.0 * t) + 0.15 * rng.standard_normal(len(t))),
            env * (0.45 * np.sin(2.0 * np.pi * 247.0 * t) + 0.15 * rng.standard_normal(len(t))),
        ],
        axis=0,
    ).astype(np.float32)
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
    assert esr < -100.0, f"PowerAmpSag PT<->JS ESR {esr:.2f} dB"


def test_power_amp_sag_rejects_mono() -> None:
    g = dg.GraphBuilder("psag_mono", desc="mono reject")
    x = g.input("mono")
    with pytest.raises(ValueError, match="stereo"):
        g.power_amp_sag(x, name="psag")
