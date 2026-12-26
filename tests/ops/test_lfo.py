"""Unit, autograd, and JSFX parity tests for the `Lfo` op and graph-level LFO composition."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

import dsp_graph as dg
from dsp_graph._ysfx import JSFXProcessor, is_ysfx_available

HAS_YSFX = is_ysfx_available()
REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("shape", ["sin", "tri", "morph"])
def test_lfo_range_and_autograd(shape: str) -> None:
    g = dg.GraphBuilder(f"test_lfo_{shape}", desc="Test Lfo")
    rate = g.param("rate_hz", "Rate", 0.1, 10.0, 2.0, step=0.1)
    wf = g.param("waveform", "Waveform", 0.0, 1.0, 0.5, step=0.05)
    duty = g.param("duty", "Duty", 0.1, 0.9, 0.35, step=0.05)
    lfo = g.lfo(rate, shape=shape, duty=duty, stereo_phase_deg=90.0, waveform=wf, name="lfo")
    x = g.input("stereo")
    graph = g.build(g.lfo_tremolo(x, rate, depth=1.0, waveform=wf, lfo=lfo, name="trm"))

    mod = dg.compile_torch_module(graph, sr=48000)
    t_in = torch.ones(1, 2, 4096)
    y = mod(t_in)
    assert y.shape == t_in.shape
    assert float(y.detach().min().item()) >= -1e-5
    assert float(y.detach().max().item()) <= 1.0 + 1e-5
    assert not torch.allclose(y[:, 0], y[:, 1])

    loss = (y**2).mean()
    loss.backward()
    grads = [
        float(p.grad.abs().max().item())
        for p in mod.parameters()
        if p.grad is not None and torch.isfinite(p.grad).all()
    ]
    assert grads and max(grads) > 1e-8


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge not available")
@pytest.mark.parametrize("shape", ["sin", "tri", "morph"])
def test_lfo_jsfx_parity(shape: str) -> None:
    g = dg.GraphBuilder(f"test_lfo_jsfx_{shape}", desc="Test Lfo JSFX")
    rate = g.param("rate_hz", "Rate", 0.1, 10.0, 2.5, step=0.1)
    lfo = g.lfo(
        rate,
        shape=shape,
        duty=0.4,
        stereo_phase_deg=120.0,
        init_phase_deg=45.0,
        waveform=0.75,
        name="lfo",
    )
    x = g.input("stereo")
    graph = g.build(g.lfo_tremolo(x, rate, depth=1.0, waveform=0.75, lfo=lfo, name="trm"))
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((8192, 2)).astype(np.float32) * 0.25
    xt = torch.from_numpy(x_np.T.copy()).unsqueeze(0)
    y_pt = dg.compile_torch_module(graph, sr=48000)(xt).squeeze(0).T.detach().numpy()
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / f"lfo_{shape}.jsfx"
        jp.write_text(dg.emit_jsfx(graph), encoding="utf-8")
        proc = JSFXProcessor(str(jp), sr=48000, block_size=256, import_root=REPO_ROOT / "jsfx")
        try:
            y_js = np.asarray(proc.process(x_np, compensate_pdc=False)[:, :2], dtype=np.float32)
        finally:
            proc.close()
    assert float(np.mean(np.abs(y_pt - y_js))) < 5e-4


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge not available")
def test_external_lfo_composition_phaser_and_mod_delay() -> None:
    rng = np.random.default_rng(11)
    x_np = rng.standard_normal((16384, 2)).astype(np.float32) * 0.15
    xt = torch.from_numpy(x_np.T.copy()).unsqueeze(0)

    def _build_ph(ext: bool) -> dg.DspGraph:
        g = dg.GraphBuilder(f"ph_{ext}", desc="Phaser LFO")
        rate = g.param("rate_hz", "Rate", 0.1, 5.0, 0.8, step=0.05)
        x = g.input("stereo")
        if ext:
            lfo = g.lfo(rate, shape="tri", stereo_phase_deg=120.0, init_phase_deg=90.0, name="lfo")
            y = g.allpass_phaser(
                x,
                rate,
                f_min_hz=230.0,
                f_max_hz=2250.0,
                feedback=0.5,
                sweep="log",
                sweep_exp=1.6,
                topology="resonant_biquad",
                lfo=lfo,
                name="ph",
            )
        else:
            y = g.allpass_phaser(
                x,
                rate,
                f_min_hz=230.0,
                f_max_hz=2250.0,
                feedback=0.5,
                stereo_phase_deg=120.0,
                lfo_phase_deg=90.0,
                sweep="log",
                sweep_exp=1.6,
                lfo_shape="tri",
                topology="resonant_biquad",
                name="ph",
            )
        return g.build(y)

    g_ext, g_int = _build_ph(True), _build_ph(False)
    y_ext = dg.compile_torch_module(g_ext, sr=48000)(xt)
    y_int = dg.compile_torch_module(g_int, sr=48000)(xt)
    # Interior frames match directly; edge OLA pad frames clamp external LFO to [0, T-1].
    assert float((y_ext - y_int)[:, :, 1024:-1024].detach().abs().max().item()) < 1e-4

    gb = dg.GraphBuilder("ph_grad", desc="Phaser LFO Grad")
    rate = gb.param("rate_hz", "Rate", 0.2, 5.0, 1.0, step=0.1)
    x = gb.input("stereo")
    lfo = gb.lfo(rate, shape="tri", stereo_phase_deg=90.0, name="lfo")
    yg = gb.allpass_phaser(
        x, rate, f_min_hz=250.0, f_max_hz=2000.0, feedback=0.4, sweep="log", lfo=lfo
    )
    mg = dg.compile_torch_module(gb.build(yg), sr=48000)
    mg(xt).pow(2).mean().backward()
    for p in mg.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) > 1e-8

    def _build_md(ext: bool) -> dg.DspGraph:
        g = dg.GraphBuilder(f"md_{ext}", desc="ModDelay LFO")
        rate = g.param("rate_hz", "Rate", 0.1, 5.0, 0.4, step=0.05)
        x = g.input("stereo")
        if ext:
            lfo = g.lfo(rate, shape="sin", stereo_phase_deg=90.0, name="lfo")
            y = g.mod_delay(
                x, rate, delay_min_ms=0.5, delay_max_ms=4.0, feedback=0.4, sweep="lin", lfo=lfo
            )
        else:
            y = g.mod_delay(
                x,
                rate,
                delay_min_ms=0.5,
                delay_max_ms=4.0,
                feedback=0.4,
                stereo_phase_deg=90.0,
                lfo_shape="sin",
                sweep="lin",
            )
        return g.build(y)

    ym_ext = dg.compile_torch_module(_build_md(True), sr=48000)(xt)
    ym_int = dg.compile_torch_module(_build_md(False), sr=48000)(xt)
    assert float((ym_ext - ym_int)[:, :, 2048:-2048].detach().abs().max().item()) < 1e-4
