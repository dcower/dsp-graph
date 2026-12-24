"""Unit tests for `dsp_graph.ops.gain_curves` (soft-knee math + all registered core curves)."""

from __future__ import annotations

import math

import pytest
import torch

import dsp_graph as dg
from dsp_graph.ops.gain_curves import GAIN_CURVES
from dsp_graph.ops.gain_curves_dyn import _soft_knee_expand_db, _soft_knee_gr_db
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions

SR = 44100


def _make_signal(batch: int = 1, n: int = 512, amp: float = 0.25, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 2, n, generator=g, dtype=torch.float32) * amp


def _assert_jsfx_clean(graph: dg.DspGraph) -> str:
    code = dg.emit_jsfx(graph)
    assert "@sample" in code
    assert not lint_eel_case_collisions(code)
    return code


def test_soft_knee_gr_db_piecewise_and_caps() -> None:
    slope = 0.5
    knee = 4.0
    hk = 0.5 * knee
    ov = torch.tensor([-10.0, -hk, -1.0, 0.0, 1.0, hk, 6.0, 40.0], dtype=torch.float64)

    # Hard cap, soft knee
    gr = _soft_knee_gr_db(ov, slope, max_gr_db=10.0, knee_db=knee, cap_mode="hard")
    assert gr[0].item() == 0.0
    assert gr[1].item() == pytest.approx(0.0, abs=1e-12)
    # Exact quadratic knee: slope * (ov + hk)^2 / (2 * knee)
    for idx in (2, 3, 4):
        expected = slope * ((ov[idx].item() + hk) ** 2) / (2.0 * knee)
        assert gr[idx].item() == pytest.approx(expected, abs=1e-12)
    # Exact linear slope above +hk, capped at max_gr_db
    assert gr[5].item() == pytest.approx(slope * hk, abs=1e-12)
    assert gr[6].item() == pytest.approx(slope * 6.0, abs=1e-12)
    assert gr[7].item() == pytest.approx(10.0, abs=1e-12)

    # Hard knee (knee_db=0)
    gr_hk = _soft_knee_gr_db(ov, slope, max_gr_db=10.0, knee_db=0.0, cap_mode="hard")
    assert torch.all(gr_hk[:4] == 0.0)
    assert gr_hk[4].item() == pytest.approx(0.5, abs=1e-12)
    assert gr_hk[6].item() == pytest.approx(3.0, abs=1e-12)
    assert gr_hk[7].item() == pytest.approx(10.0, abs=1e-12)

    # Tanh cap vs hard cap: smooth saturation strictly below cap for moderate overshoot
    ov_ext = torch.cat([ov, torch.tensor([80.0], dtype=torch.float64)])
    gr_th = _soft_knee_gr_db(ov_ext, slope, max_gr_db=10.0, knee_db=knee, cap_mode="tanh")
    assert gr_th[0].item() == 0.0
    assert 0.0 < gr_th[6].item() < gr[6].item()
    # At ov=40 (u=2.0), fast_tanh Pade yields 10 * 62/63; at ov=80 (u=4.0>=3.0), saturates at 10
    assert gr_th[7].item() == pytest.approx(10.0 * 62.0 / 63.0, abs=1e-12)
    assert gr_th[8].item() == pytest.approx(10.0, abs=1e-12)
    assert torch.all(gr_th >= 0.0) and torch.all(gr_th <= 10.0 + 1e-6)

    # Tiny and zero max_gr_db (both float and tensor) for both cap modes
    for cap_val in (0.0, 1e-6, 1e-4, 1e-3):
        cap_t = torch.tensor(cap_val, dtype=torch.float64)
        for mode in ("hard", "tanh"):
            out_f = _soft_knee_gr_db(ov, slope, max_gr_db=cap_val, knee_db=knee, cap_mode=mode)
            out_t = _soft_knee_gr_db(ov, slope, max_gr_db=cap_t, knee_db=knee, cap_mode=mode)
            assert torch.all(torch.isfinite(out_f))
            assert torch.all(torch.isfinite(out_t))
            assert torch.allclose(out_f, out_t, atol=1e-12)
            assert float(out_f.max().item()) <= cap_val + 1e-12
            if cap_val == 0.0:
                assert torch.all(out_f == 0.0)


def test_soft_knee_gr_db_tensor_cap_and_boundary_grads() -> None:
    knee = 4.0
    hk = 0.5 * knee
    for cap_mode in ("hard", "tanh"):
        for cap_val in (0.0, 1e-5, 6.0):
            ov = torch.tensor([-hk, 0.0, hk], dtype=torch.float32, requires_grad=True)
            slp = torch.tensor(0.6, dtype=torch.float32, requires_grad=True)
            cap = torch.tensor(cap_val, dtype=torch.float32, requires_grad=True)
            out = _soft_knee_gr_db(ov, slp, cap, knee_db=knee, cap_mode=cap_mode)
            out.sum().backward()
            assert torch.all(torch.isfinite(out))
            assert ov.grad is not None and torch.all(torch.isfinite(ov.grad))
            assert slp.grad is not None and torch.all(torch.isfinite(slp.grad))
            assert cap.grad is not None and torch.all(torch.isfinite(cap.grad))
            if cap_val == 6.0 and cap_mode == "hard":
                # Derivatives at -hk, 0, +hk for slope*quad/linear: 0, slope/2, slope
                assert ov.grad[0].item() == pytest.approx(0.0, abs=1e-6)
                assert ov.grad[1].item() == pytest.approx(0.3, abs=1e-6)
                assert ov.grad[2].item() == pytest.approx(0.6, abs=1e-6)


def test_soft_knee_expand_db_piecewise_and_grads() -> None:
    knee = 6.0
    hk = 0.5 * knee
    slope = torch.tensor(0.75, dtype=torch.float32, requires_grad=True)
    max_att = torch.tensor(9.0, dtype=torch.float32, requires_grad=True)
    under = torch.tensor([-8.0, -hk, 0.0, hk, 6.0, 30.0], dtype=torch.float32, requires_grad=True)
    att = _soft_knee_expand_db(under, slope, max_att, knee_db=knee)
    assert att[0].item() == 0.0
    assert att[1].item() == pytest.approx(0.0, abs=1e-6)
    assert att[2].item() == pytest.approx(0.75 * hk * hk / (2.0 * knee), abs=1e-6)
    assert att[3].item() == pytest.approx(0.75 * hk, abs=1e-6)
    assert att[4].item() == pytest.approx(4.5, abs=1e-6)
    assert att[5].item() == pytest.approx(9.0, abs=1e-6)
    att.sum().backward()
    assert under.grad is not None and torch.all(torch.isfinite(under.grad))
    assert slope.grad is not None and torch.all(torch.isfinite(slope.grad))
    assert max_att.grad is not None and torch.all(torch.isfinite(max_att.grad))

    att_f = _soft_knee_expand_db(under.detach(), 0.75, 9.0, knee_db=knee)
    assert torch.allclose(att.detach(), att_f, atol=1e-6)


def test_duplicate_gain_curve_rejected() -> None:
    def _noop(*_args: object, **_kwargs: object) -> None:
        return None

    with pytest.raises(ValueError, match="Duplicate GainCurve"):
        dg.ops.register_gain_curve("soft_knee_comp", _noop, _noop)  # type: ignore[arg-type]


_CORE_CURVE_SPECS: dict[str, tuple[dict[str, object], bool, str | None]] = {
    "smoothstep_db": ({"lo_db": -30.0, "hi_db": -12.0, "depth": 0.8, "floor": 0.05}, False, None),
    "inv_smoothstep_db": ({"hi_db": -12.0, "width_db": 4.0}, False, None),
    "one_plus_scaled": ({"scale": 0.5}, False, None),
    "db_to_lin": ({"scale": 1.0, "input_domain": "db"}, False, None),
    "db_to_m1": ({"scale": 1.0, "input_domain": "db"}, False, None),
    "soft_knee_comp": (
        {"thr_db": -18.0, "slope": 0.5, "max_gr_db": 9.0, "knee_db": 4.0, "cap_mode": "tanh"},
        False,
        None,
    ),
    "soft_knee_expand": (
        {"thr_db": -18.0, "slope": 0.6, "max_atten_db": 8.0, "knee_db": 6.0},
        False,
        None,
    ),
    "linear_ramp": ({"offset": 0.1, "scale": 2.0, "lo": 0.0, "hi": 1.0}, False, None),
    "deess_ratio": ({"thr_db": -18.0, "max_cut_db": 6.0, "input_domain": "amp"}, False, None),
    "sub_frac_comp": ({"thr_db": -20.0, "slope": 0.5, "max_gr_db": 6.0}, False, None),
    "bloom_comp": (
        {"thr_db": -20.0, "slope": 0.55, "max_gr_db": 6.0, "bloom_sel": 0.6},
        True,
        "ctrl_stereo",
    ),
    "mb_down_up": (
        {"thr_db": -18.0, "slope": 0.4, "up_amt": 0.3, "wet_mix": 0.8},
        False,
        None,
    ),
}


@pytest.mark.parametrize("curve_name", sorted(_CORE_CURVE_SPECS))
def test_registered_core_gain_curves(curve_name: str) -> None:
    assert curve_name in GAIN_CURVES
    attrs, needs_env2, out_ch = _CORE_CURVE_SPECS[curve_name]

    gb = dg.GraphBuilder(f"test_gc_{curve_name}", desc=f"GainCurve {curve_name}")
    drive = gb.param("drive", "Drive", 0.1, 4.0, 1.0)
    x = gb.input()
    xd = gb.gain(x, drive, name="drv")
    e1 = gb.env_follower(xd, mode="power", hop=16, att_ms=5.0, rel_ms=40.0, name="e1")
    e2 = (
        gb.env_follower(xd, mode="power", hop=16, att_ms=10.0, rel_ms=80.0, name="e2")
        if needs_env2
        else None
    )
    g = gb.gain_curve(
        e1, curve=curve_name, attrs=attrs, env_sig2=e2, out_channels=out_ch, name="gc"
    )
    out = gb.mod_gain(xd, g, name="mg")
    graph = gb.build(out)

    _assert_jsfx_clean(graph)
    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")

    # Zero-input NaN safety
    z = torch.zeros(2, 2, 256, dtype=torch.float32)
    with torch.no_grad():
        yz = mod(z)
    assert yz.shape == z.shape
    assert torch.all(torch.isfinite(yz))

    # B=2 forward & finite backward
    x_b2 = _make_signal(batch=2, n=512, amp=0.3, seed=7)
    mod.zero_grad(set_to_none=True)
    y = mod(x_b2)
    assert y.shape == x_b2.shape
    assert torch.all(torch.isfinite(y))
    y.pow(2).mean().backward()
    assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))


def test_soft_knee_comp_db_to_lin_exact_values() -> None:
    gb = dg.GraphBuilder("gc_exact_comp", desc="Exact soft knee comp check")
    thr = gb.param("thr_db", "Thr", -40.0, 0.0, -12.0)
    x = gb.input()
    e = gb.env_follower(x, mode="power", hop=1, att_ms=0.05, rel_ms=0.05, name="e")
    g = gb.gain_curve(
        e,
        curve="soft_knee_comp",
        attrs={
            "thr_db": thr,
            "slope": 0.5,
            "max_gr_db": 12.0,
            "knee_db": 0.0,
            "cap_mode": "hard",
            "makeup_db": 0.0,
        },
        name="gc",
    )
    gr = gb.build(gb.mod_gain(x, g))
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    # Constant amplitude 1.0 (0 dBFS), threshold -12 dB -> 12 dB over -> 6 dB GR
    x_const = torch.ones(1, 2, 512, dtype=torch.float32)
    with torch.no_grad():
        y = mod(x_const)
    expected = math.pow(10.0, -6.0 / 20.0)
    assert y[0, 0, -1].item() == pytest.approx(expected, rel=1e-3)
