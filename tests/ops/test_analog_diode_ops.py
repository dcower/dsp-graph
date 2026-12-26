"""Unit and dual-backend parity tests for `AnalogBiquad` and `shockley_diode` waveshaper."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import scipy.signal as sig
import torch

import dsp_graph as dg
from dsp_graph._ysfx import JSFXProcessor, is_ysfx_available
from dsp_graph.core.params import p_cond_gt, p_pow
from dsp_graph.kernels.shapers import shockley_diode_clip
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions

SR = 48000
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_shockley_diode_residual_and_gradcheck() -> None:
    u = torch.linspace(-25.0, 25.0, 41, dtype=torch.float64, requires_grad=True)
    k = torch.tensor(2.5e-9, dtype=torch.float64, requires_grad=True)
    nvt = torch.tensor(0.048, dtype=torch.float64, requires_grad=True)

    v = shockley_diode_clip(u, k, nvt)
    # Odd symmetry: f(-u) == -f(u)
    assert torch.allclose(v, -torch.flip(v, dims=(0,)), atol=1e-10)
    # Exact KCL equation residual: v + k*sinh(v/nvt) - u == 0
    resid = v + k * torch.sinh(v / nvt) - u
    assert float(resid.abs().max().item()) < 1e-9

    # Analytical IFT gradients match central finite differences (keep k >> eps > 0)
    u_g = torch.linspace(-4.0, 4.0, 17, dtype=torch.float64, requires_grad=True)
    k_g = torch.tensor(1e-3, dtype=torch.float64, requires_grad=True)
    nvt_g = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(shockley_diode_clip, (u_g, k_g, nvt_g), eps=1e-6, atol=1e-4)


def test_analog_biquad_matches_scipy_bilinear_and_fuses() -> None:
    # Build a 2-stage chain: 1st-order 720 Hz HPF -> 2nd-order active tone biquad
    g = dg.GraphBuilder("test_abq", desc="Test AnalogBiquad Chain")
    tone = g.param("tone", "Tone", 0.0, 10.0, 5.0, step=0.1)
    u = g.derive("u", p_cond_gt(tone, 0.0001, p_pow(tone * 0.1, 0.1602), 0.0))
    ra = g.derive("ra", u * 20000.0)
    rb = g.derive("rb", (1.0 - u) * 20000.0)
    wab = g.derive("wab", 20000.0 * 220.0 + ra * rb)

    x = g.input()
    hp = g.analog_biquad(x, bs1=1.0, bs0=0.0, as1=1.0, as0=2.0 * math.pi * 720.0, name="hp1")
    out = g.analog_biquad(
        hp,
        bs2=0.0,
        bs1=0.22e-6 * (wab + 1000.0 * ra),
        bs0=20000.0,
        as2=910.3 * 0.22e-6 * 0.22e-6 * wab,
        as1=20000.0 * 910.3 * 0.22e-6 + 0.22e-6 * (wab + 910.3 * rb),
        as0=20000.0,
        name="tone_bq",
    )
    gr = g.build(out)

    mod_fused = dg.compile_torch_module(gr, sr=SR, device="cpu", fuse_lti=True)
    mod_raw = dg.compile_torch_module(gr, sr=SR, device="cpu", fuse_lti=False)
    assert mod_fused.fusion_plan.fused_rfft_count == 1

    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((2, 8192)).astype(np.float32) * 0.25
    x_t = torch.from_numpy(x_np).unsqueeze(0)

    for tv in (0.0, 5.0, 10.0):
        mod_fused.set_param_values({"tone": tv})
        mod_raw.set_param_values({"tone": tv})
        yf = mod_fused(x_t)
        yr = mod_raw(x_t)
        assert float((yf - yr).abs().max().item()) < 1e-5

        # Verify against scipy.signal.bilinear + lfilter reference
        b1, a1 = sig.bilinear([1.0, 0.0], [1.0, 2.0 * math.pi * 720.0], fs=SR)
        uv = (tv * 0.1) ** 0.1602 if tv > 0 else 0.0
        rav, rbv = uv * 20000.0, (1.0 - uv) * 20000.0
        wabv = 20000.0 * 220.0 + rav * rbv
        b2, a2 = sig.bilinear(
            [0.0, 0.22e-6 * (wabv + 1000.0 * rav), 20000.0],
            [
                910.3 * 0.22e-6 * 0.22e-6 * wabv,
                20000.0 * 910.3 * 0.22e-6 + 0.22e-6 * (wabv + 910.3 * rbv),
                20000.0,
            ],
            fs=SR,
        )
        y_ref = sig.lfilter(b2, a2, sig.lfilter(b1, a1, x_np[0].astype(np.float64)))
        diff = np.max(np.abs(yf[0, 0].detach().numpy()[512:-512] - y_ref[512:-512]))
        assert diff < 1e-4

        # Verify finite gradients through tone param
        loss = yf.pow(2).mean()
        loss.backward()
        assert mod_fused.raw_u.grad is not None
        assert torch.isfinite(mod_fused.raw_u.grad).all()
        mod_fused.zero_grad()


def test_oversampled_analog_biquad_and_shockley_jsfx_parity() -> None:
    g = dg.GraphBuilder("test_os_diode", desc="Test OS AnalogBiquad + Shockley Diode")
    drv = g.param("drive", "Drive", 0.0, 10.0, 5.0, step=0.1)
    rf = g.derive("rf", 41000.0 * p_pow(10.0, (1.7 * (drv * 0.1)) * 0.4342944819))
    gd = g.derive("gd", rf / 4700.0)
    wp = g.derive("wp", 1.0 / (rf * 60e-12))
    k_d = g.derive("kd", rf * 1.5e-14)

    x = g.input()

    def _os_sub(sb: dg.GraphBuilder, s_in):
        v1 = sb.analog_biquad(
            sb.gain(s_in, 2.7), bs1=1.0, bs0=0.0, as1=1.0, as0=2.0 * math.pi * 720.0, name="hp"
        )
        vp = sb.analog_biquad(sb.gain(v1, gd), bs0=wp, as1=1.0, as0=wp, name="lp")
        vd = sb.waveshaper(vp, "shockley_diode", attrs={"k": k_d, "nvt": 0.048}, name="diode")
        return sb.parallel_sum((v1, vd), (0.6, 1.0), name="sum")

    y = g.oversample(x, factor=2, sub_fn=_os_sub, name="os2")
    out = g.gain(y, 0.08)
    gr = g.build(out)

    jsfx_src = dg.emit_jsfx(gr)
    assert not lint_eel_case_collisions(jsfx_src)
    if not is_ysfx_available():
        pytest.skip("libysfx_bridge unavailable")

    t = np.arange(SR // 2, dtype=np.float32) / SR
    sig_m = (
        0.25 * np.sin(2 * np.pi * 220.0 * t)
        + 0.18 * np.sin(2 * np.pi * 660.0 * t)
        + 0.10 * np.sin(2 * np.pi * 1500.0 * t)
    ).astype(np.float32)
    x_cn = np.stack([sig_m, sig_m], axis=0)
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu", fuse_lti=True)
    mod.set_param_values({"drive": 6.5})
    with torch.no_grad():
        y_pt = mod(torch.from_numpy(x_cn).unsqueeze(0))[0].numpy()

    with tempfile.TemporaryDirectory() as td:
        p = dg.write_generated_jsfx(gr, jsfx_root=Path(td))
        proc = JSFXProcessor(str(p), sr=SR, import_root=REPO_ROOT / "jsfx")
        try:
            proc.set_sliders([float(v) for v in mod.to_sliders()])
            y_js_nc = proc.process(
                np.ascontiguousarray(x_cn.T, dtype=np.float32), compensate_pdc=True
            )
            pdc = round(float(proc.pdc_delay))
        finally:
            proc.close()
        y_js = np.ascontiguousarray(y_js_nc[:, :2].T, dtype=np.float32)
    assert pdc == 4
    a = y_pt[:, 512:-512].astype(np.float64)
    b = y_js[:, 512:-512].astype(np.float64)
    # HIIR 2x elliptic has ~3.39-sample non-integer group delay vs pdc=4 integer shift
    best_corr = max(
        float(
            np.sum(a[:, 1:-1] * np.roll(b, sh, axis=-1)[:, 1:-1])
            / (
                np.linalg.norm(a[:, 1:-1]) * np.linalg.norm(np.roll(b, sh, axis=-1)[:, 1:-1])
                + 1e-12
            )
        )
        for sh in (-1, 0, 1)
    )
    rms_db = abs(
        20.0 * math.log10((np.sqrt(np.mean(a * a)) + 1e-12) / (np.sqrt(np.mean(b * b)) + 1e-12))
    )
    assert best_corr > 0.99, f"Torch vs JSFX best_corr={best_corr:.6f}"
    assert rms_db < 0.02, f"Torch vs JSFX rms diff={rms_db:.5f} dB"
