"""Unit tests for `dsp_graph.ops.filters_lti` and `dsp_graph.ops.filters_dyn`."""

from __future__ import annotations

import math

import pytest
import torch

import dsp_graph as dg
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions

SR = 44100


def _sine_batch(freqs_hz: list[float], n: int = 2048, amp: float = 0.5) -> torch.Tensor:
    t = torch.arange(n, dtype=torch.float32) / float(SR)
    waves = [amp * torch.sin(2.0 * math.pi * f * t) for f in freqs_hz]
    return torch.stack([torch.stack([w, w], dim=0) for w in waves], dim=0)


def _rms_db(x: torch.Tensor, skip: int = 512) -> torch.Tensor:
    seg = x[..., skip:]
    return 20.0 * torch.log10(torch.sqrt(seg.pow(2).mean(dim=-1) + 1e-12))


def _svf_gain_db(
    mode: str,
    probe_hz: float,
    *,
    fc_hz: float = 1000.0,
    q: float = 0.7071067811865476,
    gain_db: float = 0.0,
) -> float:
    gb = dg.GraphBuilder(f"svf_{mode}", desc=f"SVF {mode}")
    _ = gb.param("gain", "Gain", 0.5, 2.0, 1.0)
    x = gb.input()
    y = gb.svf(x, mode, fc_hz, q=q, gain_db=gain_db, name="f")
    graph = gb.build(y)
    assert not lint_eel_case_collisions(dg.emit_jsfx(graph))
    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    sig = _sine_batch([probe_hz])
    with torch.no_grad():
        out = mod(sig)
    return float((_rms_db(out) - _rms_db(sig))[0, 0].item())


def test_svf_frequency_responses() -> None:
    # Low-pass: flat below fc, attenuated well above fc
    assert _svf_gain_db("lp2", 100.0, fc_hz=1000.0) == pytest.approx(0.0, abs=0.15)
    assert _svf_gain_db("lp2", 1000.0, fc_hz=1000.0) == pytest.approx(-3.01, abs=0.2)
    assert _svf_gain_db("lp2", 8000.0, fc_hz=1000.0) < -30.0

    # High-pass 2nd-order and 1st-order
    assert _svf_gain_db("hp2", 8000.0, fc_hz=1000.0) == pytest.approx(0.0, abs=0.15)
    assert _svf_gain_db("hp2", 1000.0, fc_hz=1000.0) == pytest.approx(-3.01, abs=0.2)
    assert _svf_gain_db("hp2", 100.0, fc_hz=1000.0) < -30.0
    # hp1 uses DC-complement (x - lp), so passband magnitude scales by a/(1-a*z^-1)*(1-z^-1)
    a_hp1 = math.exp(-2.0 * math.pi * 1000.0 / SR)
    w_8k = 2.0 * math.pi * 8000.0 / SR
    exp_hp1_8k = 20.0 * math.log10(
        abs(1.0 - (1.0 - a_hp1) / (1.0 - a_hp1 * complex(math.cos(-w_8k), math.sin(-w_8k))))
    )
    assert _svf_gain_db("hp1", 8000.0, fc_hz=1000.0) == pytest.approx(exp_hp1_8k, abs=0.1)
    assert _svf_gain_db("hp1", 100.0, fc_hz=1000.0) < -18.0

    # Band-pass: unity at fc, attenuated away from fc
    assert _svf_gain_db("bp", 1000.0, fc_hz=1000.0, q=2.0) == pytest.approx(0.0, abs=0.25)
    assert _svf_gain_db("bp", 100.0, fc_hz=1000.0, q=2.0) < -20.0
    assert _svf_gain_db("bp", 8000.0, fc_hz=1000.0, q=2.0) < -20.0

    # Bell at 0 dB is exact identity; +6 dB boosts fc and leaves far bands near 0 dB
    assert _svf_gain_db("bell", 1000.0, fc_hz=1000.0, q=1.5, gain_db=0.0) == pytest.approx(
        0.0, abs=0.05
    )
    assert _svf_gain_db("bell", 1000.0, fc_hz=1000.0, q=1.5, gain_db=6.0) == pytest.approx(
        6.0, abs=0.25
    )
    assert _svf_gain_db("bell", 100.0, fc_hz=1000.0, q=1.5, gain_db=6.0) == pytest.approx(
        0.0, abs=0.25
    )

    # Low/High shelves
    assert _svf_gain_db("ls", 100.0, fc_hz=800.0, q=0.707, gain_db=6.0) == pytest.approx(
        6.0, abs=0.3
    )
    assert _svf_gain_db("ls", 10000.0, fc_hz=800.0, q=0.707, gain_db=6.0) == pytest.approx(
        0.0, abs=0.2
    )
    assert _svf_gain_db("hs", 10000.0, fc_hz=2000.0, q=0.707, gain_db=-6.0) == pytest.approx(
        -6.0, abs=0.3
    )
    assert _svf_gain_db("hs", 100.0, fc_hz=2000.0, q=0.707, gain_db=-6.0) == pytest.approx(
        0.0, abs=0.2
    )

    # AP2 preserves magnitude at all frequencies
    for f_hz in (120.0, 1000.0, 6000.0):
        assert _svf_gain_db("ap2", f_hz, fc_hz=1000.0, q=1.2) == pytest.approx(0.0, abs=0.1)

    # Invalid mode (e.g. unsupported "notch") rejected explicitly
    gb = dg.GraphBuilder("bad_svf", desc="bad")
    with pytest.raises(ValueError, match="Unknown SVF mode"):
        gb.svf(gb.input(), "notch", 1000.0)


def test_dc_block_lr4_split_and_frac_delay() -> None:
    # DCBlock removes DC offset and preserves midband
    gb_dc = dg.GraphBuilder("dc_blk", desc="DCBlock")
    fc = gb_dc.param("fc_hz", "FC", 5.0, 100.0, 20.0)
    x = gb_dc.input()
    graph_dc = gb_dc.build(gb_dc.dc_block(x, fc_hz=fc, blend=1.0, name="dc"))
    assert not lint_eel_case_collisions(dg.emit_jsfx(graph_dc))
    mod_dc = dg.compile_torch_module(graph_dc, sr=SR, device="cpu")
    sig_dc = torch.ones(2, 2, 2048, dtype=torch.float32) * 0.5
    sig_dc.requires_grad_(True)
    y_dc = mod_dc(sig_dc)
    assert float(y_dc[:, :, -256:].abs().max().item()) < 0.08
    y_dc.pow(2).mean().backward()
    assert mod_dc.raw_u.grad is not None and torch.all(torch.isfinite(mod_dc.raw_u.grad))

    # LR4Split sums flat in magnitude (phase-coherent AP2 alignment)
    gb_lr = dg.GraphBuilder("lr4_sum", desc="LR4Split")
    _ = gb_lr.param("gain", "Gain", 0.5, 2.0, 1.0)
    x = gb_lr.input()
    b0, b1, b2 = gb_lr.lr4_split(x, (200.0, 2000.0), name="xo")
    graph_lr = gb_lr.build(gb_lr.parallel_sum((b0, b1, b2), (1.0, 1.0, 1.0), name="sum"))
    assert not lint_eel_case_collisions(dg.emit_jsfx(graph_lr))
    mod_lr = dg.compile_torch_module(graph_lr, sr=SR, device="cpu")
    probes = _sine_batch([80.0, 800.0, 6000.0], n=4096)
    with torch.no_grad():
        y_lr = mod_lr(probes)
    win = torch.hann_window(2048, dtype=probes.dtype)
    in_w = probes[..., 2048:] * win
    out_w = y_lr[..., 2048:] * win
    diff_db = (_rms_db(out_w, skip=0) - _rms_db(in_w, skip=0)).abs()
    assert float(diff_db.max().item()) < 0.05

    # FracDelay exact integer delay on impulse (independent L/R)
    gb_fd = dg.GraphBuilder("frac_dly", desc="FracDelay")
    dl = gb_fd.param("dl_ms", "DL", 0.0, 5.0, 1000.0 * 10.0 / SR)
    dr = gb_fd.param("dr_ms", "DR", 0.0, 5.0, 1000.0 * 20.0 / SR)
    x = gb_fd.input()
    graph_fd = gb_fd.build(gb_fd.frac_delay(x, dl, delay_r_ms=dr, fb=0.0, max_samples=256))
    assert not lint_eel_case_collisions(dg.emit_jsfx(graph_fd))
    mod_fd = dg.compile_torch_module(graph_fd, sr=SR, device="cpu")
    imp = torch.zeros(2, 2, 256, dtype=torch.float32)
    imp[:, :, 5] = 1.0
    y_fd = mod_fd(imp)
    assert int(torch.argmax(y_fd[0, 0].abs()).item()) == 15
    assert int(torch.argmax(y_fd[0, 1].abs()).item()) == 25
    y_fd.pow(2).mean().backward()
    assert mod_fd.raw_u.grad is not None and torch.all(torch.isfinite(mod_fd.raw_u.grad))


def test_svf_parametric_grads_and_b2() -> None:
    gb = dg.GraphBuilder("svf_grad", desc="SVF parametric grads")
    fc = gb.param("fc_hz", "FC", 200.0, 4000.0, 1000.0)
    q = gb.param("q", "Q", 0.4, 4.0, 1.2)
    gain_db = gb.param("gain_db", "Gain", -6.0, 6.0, 3.0)
    x = gb.input()
    y = gb.svf(x, "bell", fc, q=q, gain_db=gain_db, name="bell")
    y = gb.svf(y, "lp2", fc, q=q, name="lp")
    graph = gb.build(y)
    assert not lint_eel_case_collisions(dg.emit_jsfx(graph))
    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    x_b2 = _sine_batch([400.0, 1500.0], n=1024)
    mod.zero_grad(set_to_none=True)
    out = mod(x_b2)
    assert out.shape == x_b2.shape and torch.all(torch.isfinite(out))
    out.pow(2).mean().backward()
    assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))


def test_filters_dyn_b2_broadcast_and_grads() -> None:
    gb = dg.GraphBuilder("dyn_filt", desc="DynBell and DynSVFBank")
    g_low = gb.param("g_low", "GLow", -6.0, 6.0, -3.0)
    g_hi = gb.param("g_hi", "GHi", -6.0, 6.0, 2.5)
    mt = gb.param("mid_tilt", "MidTilt", -3.0, 3.0, 1.0)
    st = gb.param("side_tilt", "SideTilt", -3.0, 3.0, -1.0)
    x = gb.input()
    env = gb.env_follower(x, mode="abs", hop=16, att_ms=5.0, rel_ms=50.0, name="env")
    ctrl_db = gb.gain_curve(
        env, curve="linear_ramp", attrs={"offset": 0.0, "scale": -12.0, "lo": -6.0, "hi": 0.0}
    )
    y_db = gb.dyn_bell(x, ctrl_db, fc_hz=1200.0, q=1.5, impl="zdf", scale=1.0, name="db")
    y_bank = gb.dyn_svf_bank(
        y_db,
        env,
        bands=[(250.0, 1.2, g_low), (3200.0, 1.0, g_hi)],
        mid_tilt_db=mt,
        side_tilt_db=st,
        name="bank",
    )
    graph = gb.build(y_bank)
    code = dg.emit_jsfx(graph)
    assert not lint_eel_case_collisions(code)

    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    x_b2 = _sine_batch([250.0, 3200.0], n=1024, amp=0.4)
    # Per-batch [B=2] param_overrides exercises DynSVFBank broadcast path
    ov_low = torch.tensor([-4.0, 4.0], dtype=torch.float32, requires_grad=True)
    ov_mt = torch.tensor([-2.0, 2.0], dtype=torch.float32, requires_grad=True)
    mod.zero_grad(set_to_none=True)
    y = mod(x_b2, param_overrides={"g_low": ov_low, "mid_tilt": ov_mt})
    assert y.shape == x_b2.shape and torch.all(torch.isfinite(y))
    # Distinct per-batch overrides should produce measurably different responses
    assert float((y[0] - y[1]).abs().max().item()) > 0.05
    y.pow(2).mean().backward()
    assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))
    assert ov_low.grad is not None and torch.all(torch.isfinite(ov_low.grad))
    assert ov_mt.grad is not None and torch.all(torch.isfinite(ov_mt.grad))

    # Fixed-pole JSFX emit check + invalid impl rejection
    gb_fp = dg.GraphBuilder("dyn_fp", desc="fixed_pole")
    xf = gb_fp.input()
    ef = gb_fp.env_follower(xf, mode="abs", hop=16, att_ms=5.0, rel_ms=50.0)
    gf = gb_fp.build(gb_fp.dyn_bell(xf, ef, fc_hz=900.0, impl="fixed_pole"))
    assert "svf_dyn_fixed" in dg.emit_jsfx(gf)
    with pytest.raises(ValueError, match="dyn_bell impl"):
        gb_fp.dyn_bell(xf, ef, fc_hz=900.0, impl="bad")
