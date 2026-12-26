"""Unit, autograd, MPS, and 1x/2x-OS JSFX parity tests for `DynamicBiasTube`."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

import dsp_graph as dg
from dsp_graph._ysfx import JSFXProcessor, is_ysfx_available
from dsp_graph.ops.dynamic_bias_tube import _DynamicBiasTubeFn
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions

SR = 48000
HAS_YSFX = is_ysfx_available()
HAS_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_tube_graph(use_os: bool = False) -> dg.DspGraph:
    g = dg.GraphBuilder(
        "test_dbt_os" if use_os else "test_dbt", desc="Test DynamicBiasTube", category="track"
    )
    drv = g.param("drive", "Drive", 0.2, 20.0, 4.0)
    bi = g.param("bias", "Bias", -1.5, 1.5, -0.35)
    kp = g.param("k_pos", "K Pos", 0.2, 4.0, 1.4)
    kn = g.param("k_neg", "K Neg", 0.2, 4.0, 0.75)
    gthr = g.param("grid_thr", "Grid Thr", 0.0, 3.0, 0.45)
    chg = g.param("grid_charge_ms", "Charge ms", 0.0, 20.0, 3.0)
    rel = g.param("grid_release_ms", "Release ms", 5.0, 200.0, 50.0)
    hp = g.param("dc_hp_hz", "DC HP Hz", 0.0, 80.0, 12.0)
    osc = g.param("out_scale", "Out Scale", -3.0, 3.0, -0.8)
    x = g.input("stereo")

    def _stage(b: dg.GraphBuilder, sig: dg.Signal) -> dg.Signal:
        return b.dynamic_bias_tube(
            sig,
            drive=drv,
            bias=bi,
            k_pos=kp,
            k_neg=kn,
            grid_thr=gthr,
            grid_charge_ms=chg,
            grid_release_ms=rel,
            dc_hp_hz=hp,
            out_scale=osc,
            name="v1",
        )

    y = g.oversample(x, factor=2, sub_fn=_stage, name="os2") if use_os else _stage(g, x)
    return g.build(y)


def test_dynamic_bias_tube_blocking_and_dc_centering() -> None:
    g = _make_tube_graph(use_os=False)
    mod = dg.compile_torch_module(g, sr=SR, device="cpu")
    z = torch.zeros(1, 2, 1024)
    with torch.no_grad():
        yz = mod(z)
    assert float(yz.abs().max().item()) < 1e-6

    t = torch.arange(4800, dtype=torch.float32) / float(SR)
    x = 0.8 * torch.sin(2.0 * math.pi * 220.0 * t).unsqueeze(0).unsqueeze(0).expand(1, 2, -1)
    with torch.no_grad():
        y_blk = mod(x, param_overrides={"drive": 6.0, "grid_charge_ms": 2.0})
        y_noblk = mod(x, param_overrides={"drive": 6.0, "grid_charge_ms": 0.0})
    diff = float((y_blk - y_noblk).abs().mean().item())
    assert diff > 0.02, f"Expected noticeable grid-blocking shift, got diff={diff}"


def test_dynamic_bias_tube_rejects_mono() -> None:
    g = dg.GraphBuilder("dbt_mono", desc="mono reject")
    x = g.input("mono")
    with pytest.raises(ValueError, match="stereo"):
        g.dynamic_bias_tube(x, name="tube")


def test_dynamic_bias_tube_autograd_finite_diff() -> None:
    torch.manual_seed(7)
    x = (0.4 * torch.randn(1, 2, 256)).requires_grad_(True)
    p_vals = [3.5, -0.25, 1.3, 0.8, 0.35, 0.008, 0.998, 0.995, -0.9]
    params = [torch.tensor(v, dtype=torch.float32, requires_grad=True) for v in p_vals]
    w = torch.randn(1, 2, 256)

    y = _DynamicBiasTubeFn.apply(x, *params)
    ((y * w).sum()).backward()

    eps = 1e-3
    assert x.grad is not None
    for idx in (5, 42, 128, 210):
        xp = x.detach().clone()
        xm = x.detach().clone()
        xp[0, 0, idx] += eps
        xm[0, 0, idx] -= eps
        fd = (
            (_DynamicBiasTubeFn.apply(xp, *params) - _DynamicBiasTubeFn.apply(xm, *params)) * w
        ).sum().item() / (2 * eps)
        ag = x.grad[0, 0, idx].item()
        assert abs(ag - fd) < 2e-2 * max(1.0, abs(fd)), f"x grad mismatch @ {idx}: ag={ag} fd={fd}"

    for j, p in enumerate(params):
        assert p.grad is not None
        e_j = 1e-4 if j in (5, 6, 7) else 1e-3
        pp = [t.detach().clone() for t in params]
        pm = [t.detach().clone() for t in params]
        pp[j] = pp[j] + e_j
        pm[j] = pm[j] - e_j
        fd = (
            (_DynamicBiasTubeFn.apply(x.detach(), *pp) - _DynamicBiasTubeFn.apply(x.detach(), *pm))
            * w
        ).sum().item() / (2 * e_j)
        ag = p.grad.item()
        assert abs(ag - fd) < 3e-2 * max(1.0, abs(fd)), f"param[{j}] grad mismatch: ag={ag} fd={fd}"


@pytest.mark.skipif(not HAS_MPS, reason="MPS unavailable")
def test_dynamic_bias_tube_mps_parity() -> None:
    gr = _make_tube_graph(use_os=False)
    x = np.random.default_rng(7).standard_normal((2, 4096)).astype(np.float32) * 0.35
    mc = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mm = dg.compile_torch_module(gr, sr=SR, device="mps")
    with torch.no_grad():
        yc = mc(torch.from_numpy(x).unsqueeze(0))[0].numpy()
        ym = mm(torch.from_numpy(x).unsqueeze(0).to("mps")).cpu()[0].numpy()
    esr = 10.0 * math.log10((np.sum((yc - ym) ** 2) + 1e-30) / np.sum(yc**2))
    assert esr < -100.0, f"DynamicBiasTube MPS ESR {esr:.2f} dB"


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge unavailable")
@pytest.mark.parametrize("use_os", [False, True])
def test_dynamic_bias_tube_jsfx_parity(use_os: bool) -> None:
    gr = _make_tube_graph(use_os=use_os)
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    ov = {
        "drive": 5.5,
        "bias": -0.4,
        "k_pos": 1.6,
        "k_neg": 0.7,
        "grid_thr": 0.4,
        "grid_charge_ms": 3.0,
        "grid_release_ms": 40.0,
        "dc_hp_hz": 10.0,
        "out_scale": -0.85,
    }
    mod.set_param_values(ov)
    rng = np.random.default_rng(123)
    t = np.arange(8192, dtype=np.float32) / float(SR)
    env = np.where((t > 0.02) & (t < 0.12), 1.0, 0.15).astype(np.float32)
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
    s0 = 128 if use_os else 0
    s1 = x.shape[1] - (128 if use_os else 0)
    if not use_os:
        esr = 10.0 * math.log10(
            (np.sum((y_pt[:, s0:s1] - y_js[:, s0:s1]) ** 2) + 1e-30) / np.sum(y_pt[:, s0:s1] ** 2)
        )
        assert esr < -100.0, f"DynamicBiasTube 1x PT<->JS ESR {esr:.2f} dB"
    else:
        # 2x OS uses linear-phase Kaiser FIR in PyTorch vs HIIR polyphase IIR in JSFX:
        # verify tight RMS and 1/3-octave magnitude-spectrum parity.
        a, b = y_pt[:, s0:s1], y_js[:, s0:s1]
        rms_db = abs(
            20.0 * math.log10((np.sqrt(np.mean(a**2)) + 1e-12) / (np.sqrt(np.mean(b**2)) + 1e-12))
        )
        fa = np.abs(np.fft.rfft(a, axis=-1)) + 1e-6
        fb = np.abs(np.fft.rfft(b, axis=-1)) + 1e-6
        freqs = np.fft.rfftfreq(a.shape[-1], d=1.0 / SR)
        errs = []
        for f0 in np.geomspace(80.0, 14000.0, 24):
            m = (freqs >= f0 * 0.89) & (freqs <= f0 * 1.12)
            if m.any():
                ea = float(np.sqrt(np.mean(fa[:, m] ** 2)))
                eb = float(np.sqrt(np.mean(fb[:, m] ** 2)))
                errs.append(abs(20.0 * math.log10(ea / eb)))
        smae = float(np.mean(errs))
        assert rms_db < 0.05, f"DynamicBiasTube 2x OS RMS delta {rms_db:.4f} dB"
        assert smae < 0.15, f"DynamicBiasTube 2x OS 1/3-oct MAE {smae:.4f} dB"
