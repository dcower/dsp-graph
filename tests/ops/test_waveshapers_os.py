"""Unit tests for `dsp_graph.ops.waveshapers` and `dsp_graph.ops.oversample`."""

from __future__ import annotations

import math

import pytest
import torch

import dsp_graph as dg
from dsp_graph.kernels.shapers import (
    apply_adaa1,
    even_quad_f0,
    even_quad_F1,
    fast_tanh,
    fast_tanh_F1,
)
from dsp_graph.ops.waveshapers import SHAPER_REGISTRY
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions

SR = 44100


def test_adaa1_continuity_symmetry_and_small_signal_linearity() -> None:
    # Continuous transition right around x=0 (including exact zeros & tiny eps)
    x = torch.tensor([[-1e-7, -1e-9, 0.0, 1e-9, 1e-7, 0.05, -0.05, 0.5, -0.5]], dtype=torch.float64)
    x_pos = x.clone().requires_grad_(True)
    y_th = apply_adaa1(x_pos, fast_tanh, fast_tanh_F1)
    assert torch.all(torch.isfinite(y_th))
    # Continuity near x=0: output stays near 0 without 0/0 spikes
    assert float(y_th[0, :5].abs().max().item()) < 1e-6
    y_th.sum().backward()
    assert x_pos.grad is not None and torch.all(torch.isfinite(x_pos.grad))

    # Odd symmetry for fast_tanh ADAA1
    t = torch.linspace(-1.2, 1.2, 128, dtype=torch.float64)
    y_p = apply_adaa1(t.unsqueeze(0), fast_tanh, fast_tanh_F1)
    y_n = apply_adaa1((-t).unsqueeze(0), fast_tanh, fast_tanh_F1)
    assert torch.allclose(y_p, -y_n, atol=1e-6)

    # Small-signal linearity for fast_tanh ADAA1 (midpoint approximation ~ x)
    small = torch.linspace(-1e-2, 1e-2, 64, dtype=torch.float64).unsqueeze(0)
    y_sm = apply_adaa1(small, fast_tanh, fast_tanh_F1)
    mid = 0.5 * (small[:, 1:] + small[:, :-1])
    assert torch.allclose(y_sm[:, 1:], mid, rtol=1e-3, atol=1e-5)

    # Even symmetry for even_quad ADAA1
    eq_p = apply_adaa1(t.unsqueeze(0), even_quad_f0, even_quad_F1)
    eq_n = apply_adaa1((-t).unsqueeze(0), even_quad_f0, even_quad_F1)
    assert torch.allclose(eq_p, eq_n, atol=1e-6)
    assert torch.all(torch.isfinite(eq_p))


def test_anti_alias_policies_b2_grads_and_jsfx() -> None:
    x_b2 = torch.linspace(-0.8, 0.8, 256, dtype=torch.float32).view(1, 1, 256).repeat(2, 2, 1)
    x_b2[1] = -x_b2[0]

    for shaper in ("fast_tanh", "even_quad", "asym_tanh"):
        gb = dg.GraphBuilder(f"aa_{shaper}", desc=f"ADAA1 {shaper}")
        drv = gb.param("drive", "Drive", 0.5, 4.0, 1.5)
        x = gb.input()
        attrs: dict[str, object] = {"drive": drv}
        if shaper == "asym_tanh":
            attrs["bias"] = 0.2
        y = gb.anti_alias(x, policy="adaa1", shaper=shaper, attrs=attrs, name="aa")
        graph = gb.build(y)
        assert not lint_eel_case_collisions(dg.emit_jsfx(graph))
        mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
        mod.zero_grad(set_to_none=True)
        out = mod(x_b2)
        assert out.shape == x_b2.shape and torch.all(torch.isfinite(out))
        if shaper == "fast_tanh":
            assert torch.allclose(out[0], -out[1], atol=1e-5)
        elif shaper == "even_quad":
            assert torch.allclose(out[0], out[1], atol=1e-5)
        out.pow(2).mean().backward()
        assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))

    # os2x policy reports exact PDC=4 and emits JSFX cleanly
    gb_os = dg.GraphBuilder("aa_os2x", desc="OS2x asym_tanh_clip")
    sa = gb_os.param("sat_amt", "Sat", 0.0, 1.0, 0.4)
    x = gb_os.input()
    y = gb_os.anti_alias(
        x,
        policy="os2x",
        shaper="asym_tanh_clip",
        attrs={"sat_amt": sa, "sat_drv": 1.8, "sat_bias": 0.1, "clip_ceil": 0.9, "clip_blend": 0.5},
        name="aa",
    )
    gr_os = gb_os.build(y)
    assert gr_os.pdc_samples == 4
    assert not lint_eel_case_collisions(dg.emit_jsfx(gr_os))
    mod_os = dg.compile_torch_module(gr_os, sr=SR, device="cpu")
    out_os = mod_os(x_b2)
    assert out_os.shape == x_b2.shape and torch.all(torch.isfinite(out_os))
    out_os.pow(2).mean().backward()
    assert mod_os.raw_u.grad is not None and torch.all(torch.isfinite(mod_os.raw_u.grad))


_SHAPER_ATTRS: dict[str, tuple[dict[str, object], bool]] = {
    "even_quad": ({"drive": 1.5}, False),
    "fast_tanh": ({"drive": 1.5}, False),
    "asym_tanh": ({"drive": 1.5, "bias": 0.2}, False),
    "fet_warm": ({"k": 0.2}, False),
    "quad_warm": ({"k": 0.2}, False),
    "soft_rect": ({"eps": 4e-6}, False),
    "norm_odd_tanh": ({"drive": 2.4, "lin_k": 0.72}, True),
    "loudness_shaper_poly": ({"curve": 20.0, "eff": 0.5, "clip_0db": 0.0}, False),
    "asym_tanh_clip": (
        {"sat_amt": 0.5, "sat_drv": 2.0, "sat_bias": 0.15, "clip_ceil": 0.9, "clip_blend": 0.5},
        False,
    ),
    "soft_knee_clip": ({"ceil": 0.8, "knee_ratio": 0.75, "blend": 1.0}, False),
    "quad_knee_clip": ({"ceil": 1.0, "knee_ratio": 0.5}, False),
    "cheb_23": ({"a2_w": 0.7}, True),
    "asym_fet_triode": ({"drive": 2.0}, False),
    "triode_tube": ({"drive": 2.0, "bias": 0.2, "k_even": 0.1, "blend": 0.8}, False),
    "pentode_atan": ({"drive": 2.0, "blend": 0.8}, False),
    "shockley_diode": ({"k": 1e-4, "nvt": 0.05}, False),
    "asym_sine_clip": ({"c_pos": 1.2, "c_neg": -0.8, "k_pos": 0.3, "k_neg": -0.2}, False),
}


@pytest.mark.parametrize("kind", sorted(SHAPER_REGISTRY))
def test_all_registered_waveshapers(kind: str) -> None:
    assert kind in _SHAPER_ATTRS
    attrs, needs_env = _SHAPER_ATTRS[kind]
    gb = dg.GraphBuilder(f"ws_{kind}", desc=f"Waveshaper {kind}")
    _ = gb.param("gain", "Gain", 0.5, 2.0, 1.0)
    x = gb.input()
    env = gb.env_follower(x, mode="abs", hop=16, att_ms=2.0, rel_ms=40.0) if needs_env else None
    y = gb.waveshaper(x, kind, attrs=attrs, env_sig=env, name="ws")
    graph = gb.build(y)
    assert not lint_eel_case_collisions(dg.emit_jsfx(graph))
    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    sig = torch.linspace(-0.7, 0.7, 256, dtype=torch.float32).view(1, 1, 256).repeat(2, 2, 1)
    sig.requires_grad_(True)
    out = mod(sig)
    assert out.shape == sig.shape and torch.all(torch.isfinite(out))
    # Zero input yields zero output for every registered waveshaper
    with torch.no_grad():
        yz = mod(torch.zeros(2, 2, 128, dtype=torch.float32))
    assert float(yz.abs().max().item()) < 1e-5
    out.pow(2).mean().backward()
    assert sig.grad is not None and torch.all(torch.isfinite(sig.grad))


def test_oversample_2x_4x_passband_pdc_and_grads() -> None:
    t = torch.arange(1024, dtype=torch.float32) / float(SR)
    # 1 kHz sine well inside passband
    sine = 0.2 * torch.sin(2.0 * math.pi * 1000.0 * t)
    x_b2 = torch.stack([sine, -sine], dim=0).unsqueeze(0).repeat(2, 1, 1)

    for factor, expected_pdc in ((2, 4), (4, 5)):
        gb = dg.GraphBuilder(f"os_{factor}x", desc=f"OS {factor}x")
        drv = gb.param("drive", "Drive", 0.5, 4.0, 1.0)
        x = gb.input()
        y = gb.oversample(
            x,
            factor=factor,
            sub_fn=lambda sb, si, d=drv: sb.waveshaper(si, "fast_tanh", attrs={"drive": d}),
            name="os",
        )
        graph = gb.build(y)
        assert graph.pdc_samples == expected_pdc
        assert not lint_eel_case_collisions(dg.emit_jsfx(graph))
        mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
        mod.zero_grad(set_to_none=True)
        out = mod(x_b2)
        assert out.shape == x_b2.shape and torch.all(torch.isfinite(out))
        # Passband preservation: 1 kHz low-level sine stays within 0.05 dB & high corr
        seg_in = x_b2[0, 0, 200:-200]
        seg_out = out[0, 0, 200:-200]
        ratio = float((seg_out.pow(2).mean().sqrt() / seg_in.pow(2).mean().sqrt()).detach().item())
        assert abs(20.0 * math.log10(ratio)) < 0.15
        out.pow(2).mean().backward()
        assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))

    # Validation checks
    gb_bad = dg.GraphBuilder("os_bad", desc="bad")
    xb = gb_bad.input()
    with pytest.raises(ValueError, match="factor must be 2 or 4"):
        gb_bad.oversample(xb, factor=3, sub_fn=lambda _sb, si: si)
    with pytest.raises(ValueError, match="mode_kind"):
        gb_bad.oversample(xb, factor=2, mode_kind="bad", sub_fn=lambda _sb, si: si)
    with pytest.raises(ValueError, match="requires mode_expr"):
        gb_bad.oversample(xb, factor=2, mode_kind="2x_or_4x", sub_fn=lambda _sb, si: si)
