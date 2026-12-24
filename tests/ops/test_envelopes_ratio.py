"""Unit tests for `dsp_graph.ops.envelopes` and `dsp_graph.ops.ratio_curves`."""

from __future__ import annotations

import math

import pytest
import torch

import dsp_graph as dg
from dsp_graph.ops.ratio_curves import RATIO_CURVES
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions

SR = 44100


def test_env_follower_attack_release_monotonicity() -> None:
    gb = dg.GraphBuilder("env_ar", desc="EnvFollower AR step")
    att = gb.param("att_ms", "Att", 1.0, 40.0, 5.0)
    rel = gb.param("rel_ms", "Rel", 10.0, 200.0, 50.0)
    x = gb.input()
    sc = gb.sidechain_input()
    env = gb.env_follower(x, mode="abs", hop=1, att_ms=att, rel_ms=rel, link_expr=1.0, name="e")
    graph = gb.build(gb.mod_gain(sc, env, name="out"))
    assert not lint_eel_case_collisions(dg.emit_jsfx(graph))

    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    # Step up [0..512), step down [512..1024)
    x_step = torch.zeros(2, 2, 1024, dtype=torch.float32)
    x_step[0, :, :512] = 1.0
    x_step[1, :, :512] = 0.5
    ones = torch.ones_like(x_step)
    mod.zero_grad(set_to_none=True)
    y = mod(x_step, key=ones)
    assert y.shape == (2, 2, 1024)
    assert torch.all(torch.isfinite(y))
    # Monotonic rise during attack
    rise = y[0, 0, :512]
    assert torch.all(rise[1:] >= rise[:-1] - 1e-6)
    assert rise[-1].item() > 0.85
    # Monotonic fall during release
    fall = y[0, 0, 512:]
    assert torch.all(fall[1:] <= fall[:-1] + 1e-6)
    assert fall[-1].item() < rise[-1].item() * 0.85
    # Scaling linearity for B=2
    assert torch.allclose(y[1], 0.5 * y[0], atol=1e-5)

    y.pow(2).mean().backward()
    assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))


def test_env_follower_stereo_linked_vs_unlinked() -> None:
    def _run_link(link_val: float) -> torch.Tensor:
        gb = dg.GraphBuilder("env_lk", desc="link test")
        _ = gb.param("gain", "Gain", 0.5, 2.0, 1.0)
        x = gb.input()
        sc = gb.sidechain_input()
        e = gb.env_follower(x, mode="abs", hop=16, att_ms=2.0, rel_ms=40.0, link_expr=link_val)
        graph = gb.build(gb.mod_gain(sc, e, name="out"))
        assert not lint_eel_case_collisions(dg.emit_jsfx(graph))
        mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
        sig = torch.zeros(2, 2, 512, dtype=torch.float32)
        sig[:, 0, :] = 1.0  # L hot, R silent
        with torch.no_grad():
            return mod(sig, key=torch.ones_like(sig))

    e_unlinked = _run_link(0.0)
    assert e_unlinked.shape == (2, 2, 512)
    assert e_unlinked[0, 0, -1].item() > 0.8
    assert e_unlinked[0, 1, -1].item() == pytest.approx(0.0, abs=1e-6)

    e_partial = _run_link(0.5)
    assert e_partial.shape == (2, 2, 512)
    assert e_partial[0, 0, -1].item() > e_partial[0, 1, -1].item() > 0.2

    e_linked = _run_link(1.0)
    assert e_linked.shape == (2, 2, 512)
    assert torch.allclose(e_linked[:, 0], e_linked[:, 1], atol=1e-6)
    assert e_linked[0, 0, -1].item() == pytest.approx(0.5 * e_unlinked[0, 0, -1].item(), abs=1e-4)


def test_log_rms_env_and_validation() -> None:
    gb = dg.GraphBuilder("log_rms", desc="LogRMSEnv test")
    _ = gb.param("gain", "Gain", 0.5, 2.0, 1.0)
    x = gb.input()
    sc = gb.sidechain_input()
    e = gb.log_rms_env(x, hpf_hz=150.0, win_ms=10.0, att_s=0.1, rel_s=0.2, floor_db=-60.0)
    graph = gb.build(gb.mod_gain(sc, e, name="out"))
    assert not lint_eel_case_collisions(dg.emit_jsfx(graph))
    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")

    t = torch.arange(1536, dtype=torch.float32) / SR
    sine_hi = 0.5 * torch.sin(2.0 * math.pi * 1000.0 * t)
    x_b2 = torch.stack(
        [
            torch.zeros(2, 1536, dtype=torch.float32),
            torch.stack([sine_hi, sine_hi], dim=0),
        ],
        dim=0,
    )
    with torch.no_grad():
        y = mod(x_b2, key=torch.ones_like(x_b2))
    assert y.shape == (2, 2, 1536) and torch.all(torch.isfinite(y))
    # Silence sits at floor_db; 1 kHz tone is well above -20 dB
    assert y[0, 0, -1].item() == pytest.approx(-60.0, abs=1e-3)
    assert y[1, 0, -1].item() > -20.0

    with pytest.raises(ValueError, match="hop"):
        gb.env_follower(x, hop=7)
    with pytest.raises(ValueError, match="mode"):
        gb.env_follower(x, mode="bogus")
    with pytest.raises(ValueError, match="pool"):
        gb.env_follower(x, pool="median")
    with pytest.raises(ValueError, match="direction"):
        gb.env_follower(x, direction=0)


_RATIO_CURVE_SPECS: dict[str, tuple[dict[str, object], tuple[float, float] | None]] = {
    "corr_guard": ({"min_corr": 0.3, "min_gain": 0.25}, (0.25, 1.0)),
    "corr_ramp": ({"lo": 0.0, "span": 0.5}, (0.0, 1.0)),
    "ms_db_ramp": ({"thr_db": 0.0, "span_db": 6.0}, (0.0, 1.0)),
    "db_diff_smoothstep": ({"offset_db": 0.0, "width_db": 4.0}, (0.0, 1.0)),
    "onset_db": ({"thr_db": 1.0, "slope": 0.5, "max_db": 4.0}, (0.0, 4.0)),
    "sust_gate": ({}, (0.0, 1.0)),
    "sust_tail_db": ({"sust_db": 3.0}, (0.0, 3.0)),
    "weighted_amp": ({"wa": 0.5, "wb": 0.5}, (0.0, 10.0)),
    "ms_weighted_amp": ({"side_k": 0.8}, (0.0, 10.0)),
    "lfo_stab_gain": ({"deadband_db": 0.5, "max_up_db": 6.0, "max_dn_db": 6.0}, (0.45, 2.1)),
    "crest_spike": ({}, (0.0, 1.0)),
    "trig_ratio": ({"offset": -1.5, "scale": 0.85}, (0.0, 1.0)),
    "mul": ({}, None),
    "add": ({"wa": 0.6, "wb": 0.4}, None),
    "lerp_gain": ({"amt": 0.5}, None),
    "one_minus_mul": ({}, None),
    "gate_bypass": ({}, None),
    "adl_u_crest": ({}, None),
    "adl_gamma_sub": ({}, (0.0, 1.0)),
    "adl_beta_blend": ({}, (0.0, 1.0)),
}


@pytest.mark.parametrize("curve_name", sorted(RATIO_CURVES))
def test_all_ratio_curves_bounds_b2_grads_jsfx(curve_name: str) -> None:
    assert curve_name in _RATIO_CURVE_SPECS
    attrs, bounds = _RATIO_CURVE_SPECS[curve_name]

    gb = dg.GraphBuilder(f"rc_{curve_name}", desc=f"RatioCurve {curve_name}")
    g_a = gb.param("g_a", "GA", 0.2, 3.0, 1.2)
    x = gb.input()
    sc = gb.sidechain_input()
    ea = gb.env_follower(gb.gain(x, g_a), mode="power", hop=16, att_ms=4.0, rel_ms=40.0, name="ea")
    eb = gb.env_follower(x, mode="power", hop=16, att_ms=12.0, rel_ms=80.0, name="eb")
    rc = gb.ratio_curve(ea, eb, curve=curve_name, attrs=attrs, name="rc")
    graph = gb.build(gb.mod_gain(sc, rc, name="out"))
    assert not lint_eel_case_collisions(dg.emit_jsfx(graph))

    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    gen = torch.Generator().manual_seed(23)
    x_b2 = torch.randn(2, 2, 512, generator=gen, dtype=torch.float32) * 0.4
    mod.zero_grad(set_to_none=True)
    y = mod(x_b2, key=torch.ones_like(x_b2))
    assert y.shape == (2, 2, 512)
    assert torch.all(torch.isfinite(y))
    if bounds is not None:
        lo, hi = bounds
        assert float(y.min().item()) >= lo - 1e-5
        assert float(y.max().item()) <= hi + 1e-5
    y.pow(2).mean().backward()
    assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))


def test_ratio_curve_monotonicity_and_duplicate_rejection() -> None:
    gb = dg.GraphBuilder("rc_mono", desc="RatioCurve monotonicity")
    _ = gb.param("gain", "Gain", 0.5, 2.0, 1.0)
    x = gb.input()
    ea = gb.env_follower(x, mode="abs", hop=1, att_ms=0.05, rel_ms=0.05, name="ea")
    # Use constant ratio ramp via sidechain input as eb
    sc = gb.sidechain_input()
    eb_sc = gb.env_follower(sc, mode="abs", hop=1, att_ms=0.05, rel_ms=0.05, name="esc")
    rc = gb.ratio_curve(ea, eb_sc, curve="corr_ramp", attrs={"lo": -0.5, "span": 1.0})
    graph = gb.build(gb.mod_gain(sc, rc, name="out"))
    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    # Hold final value for 32 samples so the 1-pole envelope (att_ms=0.05) fully settles
    sa = torch.cat([torch.linspace(0.05, 1.0, 64), torch.ones(32)]).view(1, 1, 96).repeat(1, 2, 1)
    sb = torch.full_like(sa, 0.5)
    with torch.no_grad():
        # mod_gain scales sb (0.5) by corr_ramp, so divide by 0.5
        out = mod(sa, key=sb)[0, 0] / 0.5
    # corr = (sa - sb)/(sa + sb) is strictly increasing with sa -> corr_ramp is non-decreasing
    assert torch.all(out[1:] >= out[:-1] - 1e-6)
    assert out[0].item() == pytest.approx(0.0, abs=1e-5)
    assert out[-1].item() == pytest.approx(5.0 / 6.0, abs=1e-3)

    def _noop(*_args: object, **_kwargs: object) -> None:
        return None

    with pytest.raises(ValueError, match="Duplicate RatioCurve"):
        dg.ops.register_ratio_curve("corr_ramp", _noop, _noop)  # type: ignore[arg-type]
