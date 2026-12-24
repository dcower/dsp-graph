"""Unit tests for `dsp_graph.ops.gain_curves_limiter` and `dsp_graph.ops.limiter_ops`."""

from __future__ import annotations

import math

import pytest
import torch

import dsp_graph as dg
from dsp_graph.ops.gain_curves import GAIN_CURVES
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions

SR = 44100


def _build_limiter_curve_graph(curve_name: str) -> dg.DspGraph:
    gb = dg.GraphBuilder(f"test_lim_gc_{curve_name}", desc=f"Limiter curve {curve_name}")
    ceil_lin = gb.param("ceil_lin", "Ceil", 0.1, 1.0, 0.7)
    link = gb.param("link", "Link", 0.0, 1.0, 0.5)
    x = gb.input()
    if curve_name == "opto_macro_gr":
        e = gb.env_follower(x, mode="power", hop=16, att_ms=5.0, rel_ms=50.0, name="e")
        g = gb.gain_curve(e, curve=curve_name, attrs={"thr": ceil_lin, "min_gr": 0.5}, name="gc")
    elif curve_name == "inv_ceil_gr":
        e = gb.env_follower(x, mode="abs", hop=1, att_ms=0.05, rel_ms=5.0, link_expr=0.0, name="e")
        g = gb.gain_curve(e, curve=curve_name, attrs={"ceil": ceil_lin}, name="gc")
    elif curve_name == "max_ch":
        xd = gb.gain(x, ceil_lin, name="xd")
        e = gb.env_follower(xd, mode="abs", hop=1, att_ms=0.05, rel_ms=5.0, link_expr=0.0, name="e")
        g = gb.gain_curve(e, curve=curve_name, out_channels="ctrl_mono", name="gc")
    elif curve_name == "adl_det_link":
        e_lr = gb.env_follower(
            x, mode="abs", hop=1, att_ms=0.05, rel_ms=5.0, link_expr=0.0, name="elr"
        )
        xm = gb.to_ms(x, name="ms")
        e_ms = gb.env_follower(
            xm, mode="abs", hop=1, att_ms=0.05, rel_ms=5.0, link_expr=0.0, name="ems"
        )
        g = gb.gain_curve(
            e_lr,
            curve=curve_name,
            env_sig2=e_ms,
            attrs={"ch_link": link, "ms_link": link},
            name="gc",
        )
    elif curve_name == "coh_alpha":
        e = gb.env_follower(x, mode="abs", hop=16, att_ms=5.0, rel_ms=50.0, name="e")
        g = gb.gain_curve(e, curve=curve_name, attrs={"g_min": 0.2, "wet": link}, name="gc")
    else:
        raise AssertionError(f"Unexpected curve: {curve_name}")
    return gb.build(gb.mod_gain(x, g, name="mg"))


@pytest.mark.parametrize(
    "curve_name",
    ["opto_macro_gr", "inv_ceil_gr", "max_ch", "adl_det_link", "coh_alpha"],
)
def test_limiter_gain_curves_b2_zero_grad_jsfx(curve_name: str) -> None:
    assert curve_name in GAIN_CURVES
    graph = _build_limiter_curve_graph(curve_name)
    code = dg.emit_jsfx(graph)
    assert "@sample" in code
    assert not lint_eel_case_collisions(code)

    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    with torch.no_grad():
        yz = mod(torch.zeros(2, 2, 256, dtype=torch.float32))
    assert torch.all(torch.isfinite(yz))
    assert float(yz.abs().max().item()) == 0.0

    gen = torch.Generator().manual_seed(11)
    x_b2 = torch.randn(2, 2, 512, generator=gen, dtype=torch.float32) * 0.8
    mod.zero_grad(set_to_none=True)
    y = mod(x_b2)
    assert y.shape == x_b2.shape and torch.all(torch.isfinite(y))
    y.pow(2).mean().backward()
    assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))


def test_adl_det_link_ms_vs_lr_branch() -> None:
    graph = _build_limiter_curve_graph("adl_det_link")
    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    x = torch.zeros(1, 2, 256, dtype=torch.float32)
    # Non-degenerate stereo impulse where L != R and M (0.75) != S (0.25)
    x[:, 0, 64] = 1.0
    x[:, 1, 64] = 0.5

    # ms_link = 1.0 -> LR linking branch
    mod.set_param_values({"link": 1.0})
    with torch.no_grad():
        y_lr = mod(x)
    # ms_link = 0.5 -> MS linking branch
    mod.set_param_values({"link": 0.5})
    with torch.no_grad():
        y_ms = mod(x)
    assert torch.all(torch.isfinite(y_lr)) and torch.all(torch.isfinite(y_ms))
    assert float((y_lr - y_ms).abs().max().item()) > 1e-4


def test_lookahead_peak_pool_exact_window() -> None:
    la = 8
    gb = dg.GraphBuilder("test_lapk", desc="LookaheadPeakPool test")
    _ = gb.param("gain", "Gain", 0.5, 2.0, 1.0)
    x = gb.input()
    pk = gb.lookahead_peak_pool(x, la_len=la, name="lapk")
    graph = gb.build(pk)
    code = dg.emit_jsfx(graph)
    assert not lint_eel_case_collisions(code)

    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    x_b2 = torch.zeros(2, 2, 128, dtype=torch.float32)
    x_b2[0, 0, 30] = 0.9
    x_b2[1, 1, 50] = 0.6
    with torch.no_grad():
        y = mod(x_b2)
    # Held over [30 .. 30 + la] inclusive
    assert torch.allclose(y[0, 0, 30 : 30 + la + 1], torch.full((la + 1,), 0.9))
    assert y[0, 0, 29].item() == 0.0
    assert y[0, 0, 30 + la + 1].item() == 0.0
    assert torch.allclose(y[1, 1, 50 : 50 + la + 1], torch.full((la + 1,), 0.6))
    assert y[1, 1, 49].item() == 0.0


def test_lookahead_peak_pool_validation() -> None:
    gb = dg.GraphBuilder("bad_lapk", desc="bad")
    x = gb.input()
    with pytest.raises(ValueError, match="la_len must be >= 1"):
        gb.lookahead_peak_pool(x, la_len=0)


def test_dual_release_env_behavior_and_grads() -> None:
    gb = dg.GraphBuilder("test_dual_rel", desc="DualReleaseEnv test")
    rel_tr = gb.param("rel_tr", "RelTrans", 2.0, 20.0, 6.0)
    rel_su = gb.param("rel_su", "RelSus", 40.0, 200.0, 120.0)
    x = gb.input()
    # Build two separate graphs to compare beta=1 (fast transient) vs beta=0 (slow sustain)
    beta = gb.param("beta", "Beta", 0.0, 1.0, 1.0)
    b_sig = gb.gain_curve(
        gb.env_follower(x, mode="abs", hop=1, att_ms=0.05, rel_ms=0.05, name="eb"),
        curve="linear_ramp",
        attrs={"offset": 0.0, "scale": 0.0, "lo": 0.0, "hi": 1.0},
        name="b0",
    )
    b_mod = gb.parallel_sum((b_sig,), (0.0,), name="bz")
    # Use a positive constant control via gain_curve one_plus_scaled(0) * beta
    b_one = gb.gain_curve(b_mod, curve="one_plus_scaled", attrs={"scale": 0.0}, name="one")
    b_ctrl = gb.gain(b_one, beta, name="bctrl")
    tgt = gb.gain_curve(
        gb.env_follower(x, mode="abs", hop=1, att_ms=0.05, rel_ms=0.05, name="ea"),
        curve="inv_ceil_gr",
        attrs={"ceil": 0.25},
        name="tgt",
    )
    gr = gb.dual_release_env(
        tgt,
        b_ctrl,
        att_ms=0.1,
        rel_trans_ms=rel_tr,
        rel_sus_ms=rel_su,
        rel_slow_ms=160.0,
        max_slow_w=0.25,
        name="dr",
    )
    sc = gb.sidechain_input()
    graph = gb.build(gb.mod_gain(sc, gr, name="out"))
    code = dg.emit_jsfx(graph)
    assert not lint_eel_case_collisions(code)

    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    # Step burst then silence: transient GR releases faster than sustain GR
    x_b2 = torch.zeros(2, 2, 1024, dtype=torch.float32)
    x_b2[:, :, :128] = 1.0
    ones = torch.ones_like(x_b2)

    mod.set_param_values({"beta": 1.0})
    with torch.no_grad():
        g_fast = mod(x_b2, key=ones)
    mod.set_param_values({"beta": 0.0})
    with torch.no_grad():
        g_slow = mod(x_b2, key=ones)

    assert torch.all(torch.isfinite(g_fast)) and torch.all(torch.isfinite(g_slow))
    # After burst ends, fast release recovers closer to 1.0 than slow release
    assert g_fast[0, 0, 500].item() > g_slow[0, 0, 500].item() + 0.05
    # Output never exceeds target GR (1.0 in silence, <= 0.25 during burst)
    assert float(g_fast[:, :, 127].max().item()) <= 0.25 + 1e-4

    # Finite gradients
    mod.zero_grad(set_to_none=True)
    g = mod(x_b2, key=ones)
    g.pow(2).mean().backward()
    assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))


def test_raised_cosine_smooth_and_validation() -> None:
    gb = dg.GraphBuilder("test_rc", desc="RaisedCosineSmooth test")
    b_raw = gb.param("b_raw", "BlendRaw", 0.0, 1.0, 0.5)
    x = gb.input()
    sm = gb.raised_cosine_smooth(x, sm_len=12, blend_raw=b_raw, init_val=1.0, name="rc")
    graph = gb.build(sm)
    assert not lint_eel_case_collisions(dg.emit_jsfx(graph))
    with pytest.raises(ValueError, match="sm_len must be >= 2"):
        gb.raised_cosine_smooth(x, sm_len=1)

    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    x_step = torch.ones(2, 2, 128, dtype=torch.float32)
    x_step[:, :, 32:] = 0.2
    mod.set_param_values({"b_raw": 0.0})
    with torch.no_grad():
        y_sm = mod(x_step)
    # Monotonic fall from 1.0 to 0.2 across sm_len=12
    assert y_sm[0, 0, 31].item() == pytest.approx(1.0, abs=1e-6)
    assert 0.2 < y_sm[0, 0, 37].item() < 1.0
    assert y_sm[0, 0, 44].item() == pytest.approx(0.2, abs=1e-5)

    mod.set_param_values({"b_raw": 1.0})
    y_inst = mod(x_step)
    # Instant min(sm, raw) drops immediately to 0.2 at sample 32
    assert y_inst[0, 0, 32].item() == pytest.approx(0.2, abs=1e-6)
    y_inst.pow(2).mean().backward()
    assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))


def test_oversample_tp_clip_and_brickwall_hot_burst() -> None:
    ceil_db = -1.0
    ceil_lin = math.pow(10.0, ceil_db / 20.0)
    gb = dg.GraphBuilder("test_brickwall", desc="Brickwall lookahead limiter")
    drive = gb.param("drive", "Drive", 1.0, 10.0, 1.0)
    sub_shave = gb.param("sub_shave", "SubShave", 0.0, 1.0, 0.5)
    x = gb.input()
    xd = gb.gain(x, drive, name="drv")
    y_shv, tp_lr, _tp_ms, _sub_pk = gb.oversample_tp_clip(
        xd,
        factor=4,
        sub_fc_hz=130.0,
        sub_shave_db=sub_shave,
        bb_clip_amt=1.0,
        lim_ceil=ceil_lin,
        name="ostp",
    )
    pk = gb.lookahead_peak_pool(tp_lr, la_len=24, name="pk")
    tgt_gr = gb.gain_curve(pk, curve="inv_ceil_gr", attrs={"ceil": ceil_lin}, name="igr")
    gr_sm = gb.raised_cosine_smooth(tgt_gr, sm_len=12, blend_raw=1.0, init_val=1.0, name="rsm")
    y_del = gb.delay_samples(y_shv, 24, name="dly")
    out = gb.mod_gain(y_del, gr_sm, name="lim")
    graph = gb.build(out)
    assert graph.pdc_samples == 29
    code = dg.emit_jsfx(graph)
    assert not lint_eel_case_collisions(code)

    with pytest.raises(ValueError, match="factor=4"):
        gb.oversample_tp_clip(xd, factor=2)

    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    # Zero input safety
    with torch.no_grad():
        yz = mod(torch.zeros(2, 2, 256, dtype=torch.float32))
    assert torch.all(torch.isfinite(yz))

    # Hot +18 dB burst (amplitude ~7.943) with B=2
    t = torch.arange(1024, dtype=torch.float32) / SR
    burst_env = torch.where((t >= 0.004) & (t < 0.012), torch.ones_like(t), torch.zeros_like(t))
    amp_18db = math.pow(10.0, 18.0 / 20.0)
    sig_l = amp_18db * burst_env * torch.sin(2.0 * math.pi * 997.0 * t)
    sig_r = amp_18db * burst_env * torch.sin(2.0 * math.pi * 1500.0 * t)
    x_hot = torch.stack([sig_l, sig_r], dim=0).unsqueeze(0).repeat(2, 1, 1)
    x_hot[1] *= 0.8

    mod.zero_grad(set_to_none=True)
    y_hot = mod(x_hot)
    assert y_hot.shape == x_hot.shape
    assert torch.all(torch.isfinite(y_hot))
    # Brickwall ceiling guarantee (allow tiny FIR ringing slack <= 0.1 dB)
    peak_out = float(y_hot.abs().max().item())
    assert peak_out <= ceil_lin * math.pow(10.0, 0.1 / 20.0)

    y_hot.pow(2).mean().backward()
    assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))
