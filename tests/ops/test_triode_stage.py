"""Unit tests for physical Koren 12AX7 `TriodeStage` op."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

import dsp_graph as dg
from dsp_graph._ysfx import JSFXProcessor, is_ysfx_available
from dsp_graph.ops.triode_stage import _TriodeStageFn, build_triode_lut_py
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions

SR = 48000
REPO_ROOT = Path(__file__).resolve().parents[2]
HAS_YSFX = is_ysfx_available()
HAS_MPS = torch.backends.mps.is_available()


def _make_triode_graph(
    *, use_os: bool = False, cathode_bypassed: bool = True, r_k: float = 1_500.0
) -> dg.DspGraph:
    g = dg.GraphBuilder("triode_test", desc="Physical Koren 12AX7 stage test")
    r_p = g.param(
        "r_plate_ohm", "Plate Resistor (Ohm)", 47_000.0, 220_000.0, 100_000.0, step=1000.0
    )
    r_k_p = g.param("r_cathode_ohm", "Cathode Resistor (Ohm)", 470.0, 39_000.0, r_k, step=10.0)
    v_bp = g.param("v_bplus", "B+ Supply (V)", 150.0, 450.0, 300.0, step=5.0)
    in_sc = g.param("in_scale", "Grid Drive (V)", 0.1, 10.0, 2.0, step=0.1)
    out_sc = g.param("out_scale", "Plate Tap Scale", 0.001, 0.05, 0.01, step=0.001)
    r_stop = g.param(
        "r_stopper_ohm", "Grid Stopper (Ohm)", 1_000.0, 220_000.0, 68_000.0, step=1000.0
    )
    c_cpl_nf = g.param("c_couple_nf", "Coupling Cap (nF)", 0.0, 100.0, 22.0, step=1.0)
    c_cpl = g.derive("c_couple_f", c_cpl_nf * 1e-9)
    dc_hp = g.param("dc_hp_hz", "Output HPF (Hz)", 0.0, 40.0, 10.0, step=0.5)

    x = g.input("stereo")
    if use_os:

        def _sub(sb: dg.GraphBuilder, s_in: dg.Signal) -> dg.Signal:
            return sb.triode_stage(
                s_in,
                r_plate_ohm=r_p,
                r_cathode_ohm=r_k_p,
                v_bplus=v_bp,
                r_stopper_ohm=r_stop,
                r_grid_ohm=1_000_000.0,
                c_couple_f=c_cpl,
                in_scale=in_sc,
                out_scale=out_sc,
                dc_hp_hz=dc_hp,
                cathode_bypassed=cathode_bypassed,
                name="v1",
            )

        y = g.oversample(x, factor=2, sub_fn=_sub, name="os2")
    else:
        y = g.triode_stage(
            x,
            r_plate_ohm=r_p,
            r_cathode_ohm=r_k_p,
            v_bplus=v_bp,
            r_stopper_ohm=r_stop,
            r_grid_ohm=1_000_000.0,
            c_couple_f=c_cpl,
            in_scale=in_sc,
            out_scale=out_sc,
            dc_hp_hz=dc_hp,
            cathode_bypassed=cathode_bypassed,
            name="v1",
        )
    return g.build(y)


def test_triode_stage_operating_point_and_modes() -> None:
    lut_byp, vk0 = build_triode_lut_py(
        100_000.0, 1_500.0, 300.0, 100.0, 1.4, 1060.0, 600.0, 300.0, True, True
    )
    assert 1.35 <= vk0 <= 1.55, f"Expected 12AX7 Vk0 ~ 1.46 V, got {vk0:.3f} V"
    # Small-signal voltage gain around vgk = -vk0 should be ~ -61 V/V.
    u0 = (-vk0 + 16.0) * (512.0 / 20.0)
    idx = int(u0)
    slope_v_per_grid_v = (lut_byp[idx + 1] - lut_byp[idx]) * (512.0 / 20.0)
    assert -68.0 <= slope_v_per_grid_v <= -55.0, f"Unexpected 12AX7 Av={slope_v_per_grid_v:.2f}"

    lut_unbyp, vk0_u = build_triode_lut_py(
        100_000.0, 1_500.0, 300.0, 100.0, 1.4, 1060.0, 600.0, 300.0, False, True
    )
    assert abs(vk0_u - vk0) < 1e-12
    slope_unbyp = (lut_unbyp[idx + 1] - lut_unbyp[idx]) * (512.0 / 20.0)
    assert abs(slope_unbyp) < abs(slope_v_per_grid_v) * 0.6

    # Cold clipper (Rk=10k) clips negative plate swing harder than positive.
    lut_cold, vk0_c = build_triode_lut_py(
        100_000.0, 10_000.0, 350.0, 100.0, 1.4, 1060.0, 600.0, 300.0, True, True
    )
    assert vk0_c > 3.0
    assert abs(lut_cold[-1]) > 2.5 * abs(lut_cold[0])


def test_triode_stage_grid_blocking_and_mono_reject() -> None:
    g = _make_triode_graph(use_os=False)
    mod = dg.compile_torch_module(g, sr=SR, device="cpu")
    z = torch.zeros(1, 2, 1024)
    with torch.no_grad():
        assert float(mod(z).abs().max().item()) < 1e-6

    t = torch.arange(4800, dtype=torch.float32) / float(SR)
    x = 0.8 * torch.sin(2.0 * math.pi * 220.0 * t).unsqueeze(0).unsqueeze(0).expand(1, 2, -1)
    with torch.no_grad():
        y_blk = mod(x, param_overrides={"in_scale": 5.0, "c_couple_nf": 22.0})
        y_noblk = mod(x, param_overrides={"in_scale": 5.0, "c_couple_nf": 0.0})
    assert float((y_blk - y_noblk).abs().mean().item()) > 0.02

    gm = dg.GraphBuilder("triode_mono", desc="mono reject")
    xm = gm.input("mono")
    with pytest.raises(ValueError, match="stereo"):
        gm.triode_stage(xm, name="v1")


def test_triode_stage_autograd_finite_diff() -> None:
    torch.manual_seed(11)
    x = (0.5 * torch.randn(1, 2, 256)).requires_grad_(True)
    p_vals = [100_000.0, 1_500.0, 300.0, 3.0, 0.01, 0.02, 0.008, 0.998, 0.995]
    params = [
        torch.tensor(v, dtype=torch.float64 if j < 3 else torch.float32, requires_grad=True)
        for j, v in enumerate(p_vals)
    ]
    w = torch.randn(1, 2, 256)
    cfg = (100.0, 1.4, 1060.0, 600.0, 300.0, 1, 1)

    y = _TriodeStageFn.apply(x, *params, cfg)
    ((y * w).sum()).backward()

    assert x.grad is not None
    eps_x = 1e-3
    for idx in (8, 55, 130, 210):
        xp, xm = x.detach().clone(), x.detach().clone()
        xp[0, 0, idx] += eps_x
        xm[0, 0, idx] -= eps_x
        fd = (
            (_TriodeStageFn.apply(xp, *params, cfg) - _TriodeStageFn.apply(xm, *params, cfg)) * w
        ).sum().item() / (2 * eps_x)
        ag = x.grad[0, 0, idx].item()
        assert abs(ag - fd) < 3e-2 * max(1.0, abs(fd)), f"x grad @ {idx}: ag={ag} fd={fd}"

    eps_list = [100.0, 0.5, 1.0, 1e-3, 1e-4, 1e-3, 1e-5, 1e-5, 1e-4]
    for j, (p, e_j) in enumerate(zip(params, eps_list, strict=True)):
        assert p.grad is not None
        pp = [t.detach().clone() for t in params]
        pm = [t.detach().clone() for t in params]
        pp[j] = pp[j] + e_j
        pm[j] = pm[j] - e_j
        fd = (
            (
                _TriodeStageFn.apply(x.detach(), *pp, cfg)
                - _TriodeStageFn.apply(x.detach(), *pm, cfg)
            )
            * w
        ).sum().item() / (2 * e_j)
        ag = p.grad.item()
        assert abs(ag - fd) < 3e-2 * max(1e-3, abs(fd)), f"param[{j}] grad: ag={ag} fd={fd}"


@pytest.mark.skipif(not HAS_MPS, reason="MPS unavailable")
def test_triode_stage_mps_parity() -> None:
    gr = _make_triode_graph(use_os=True)
    x = np.random.default_rng(7).standard_normal((2, 4096)).astype(np.float32) * 0.45
    mc = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mm = dg.compile_torch_module(gr, sr=SR, device="mps")
    with torch.no_grad():
        yc = mc(torch.from_numpy(x).unsqueeze(0))[0].numpy()
        ym = mm(torch.from_numpy(x).unsqueeze(0).to("mps")).cpu()[0].numpy()
    esr = 10.0 * math.log10((np.sum((yc - ym) ** 2) + 1e-30) / np.sum(yc**2))
    assert esr < -100.0, f"TriodeStage MPS ESR {esr:.2f} dB"


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge unavailable")
@pytest.mark.parametrize("use_os,cath_byp", [(False, True), (True, True), (True, False)])
def test_triode_stage_jsfx_exact_parity(use_os: bool, cath_byp: bool) -> None:
    gr = _make_triode_graph(use_os=use_os, cathode_bypassed=cath_byp)
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    mod.set_param_values({"in_scale": 4.5, "r_cathode_ohm": 1_800.0, "v_bplus": 350.0})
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
    s0 = 128 if use_os else 0
    s1 = x.shape[1] - (128 if use_os else 0)
    if not use_os:
        esr = 10.0 * math.log10(
            (np.sum((y_pt[:, s0:s1] - y_js[:, s0:s1]) ** 2) + 1e-30) / np.sum(y_pt[:, s0:s1] ** 2)
        )
        assert esr < -100.0, f"TriodeStage 1x PT<->JS ESR {esr:.2f} dB"
    else:
        # 2x OS uses linear-phase Kaiser FIR in PyTorch vs HIIR polyphase IIR in JSFX.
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
        assert rms_db < 0.15, f"TriodeStage os={use_os} byp={cath_byp} RMS diff {rms_db:.3f} dB"
        assert max(errs) < 0.6, (
            f"TriodeStage os={use_os} byp={cath_byp} max 1/3-oct err {max(errs):.3f} dB"
        )
