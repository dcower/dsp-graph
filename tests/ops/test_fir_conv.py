"""Unit, LTI-fusion, autograd, MPS, and JSFX UPOLA parity tests for `FirConv`."""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import dsp_graph as dg
from dsp_graph._ysfx import JSFXProcessor, is_ysfx_available
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions

SR = 48000
HAS_YSFX = is_ysfx_available()
HAS_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_stereo_audio(n: int = 8192, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / float(SR)
    l_ch = 0.22 * np.sin(2.0 * math.pi * 220.0 * t) + 0.08 * rng.standard_normal(n)
    r_ch = 0.20 * np.sin(2.0 * math.pi * 330.0 * t + 0.4) + 0.08 * rng.standard_normal(n)
    return np.stack([l_ch, r_ch], axis=0).astype(np.float32)


def _synthetic_cab_ir(length: int = 512, sr: int = SR, seed: int = 7) -> tuple[float, ...]:
    """Generate a clean synthetic damped resonant speaker impulse response."""
    t = np.arange(length, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(seed)
    ir = (
        0.55 * np.exp(-t * 420.0) * np.sin(2.0 * math.pi * 115.0 * t + 0.15)
        + 0.35 * np.exp(-t * 850.0) * np.sin(2.0 * math.pi * 1650.0 * t + 0.4)
        + 0.22 * np.exp(-t * 1400.0) * np.sin(2.0 * math.pi * 3100.0 * t + 0.8)
        + 0.08 * np.exp(-t * 650.0) * rng.standard_normal(length)
    )
    ir[0] += 0.25
    ir /= float(np.sqrt(np.sum(ir**2)) + 1e-12)
    return tuple(float(v) for v in ir)


def _build_fir_graph(
    taps: tuple[float, ...],
    *,
    taps_r: tuple[float, ...] | None = None,
    block_size: int | None = 128,
) -> dg.DspGraph:
    g = dg.GraphBuilder("test_fir_conv", desc="Test FirConv")
    gain_db = g.param("gain_db", "Gain (dB)", -12.0, 12.0, 0.0)
    x = g.input()
    y = g.fir_conv(x, taps, taps_r=taps_r, block_size=block_size, name="conv")
    y = g.gain(y, dg.p_db_to_lin(gain_db), name="out_g")
    return g.build(y)


def _run_jsfx(js_path: Path, x_cn: np.ndarray, sliders: list[float]) -> tuple[np.ndarray, int]:
    proc = JSFXProcessor(str(js_path), sr=SR, import_root=REPO_ROOT / "jsfx")
    try:
        proc.set_sliders([float(v) for v in sliders])
        y_nc = proc.process(np.ascontiguousarray(x_cn.T, dtype=np.float32), compensate_pdc=True)
        pdc = int(proc.pdc_delay)
    finally:
        proc.close()
    return np.ascontiguousarray(y_nc[:, :2].T, dtype=np.float32), pdc


def test_fir_conv_lti_fusion_and_autograd() -> None:
    ir = _synthetic_cab_ir(512)
    gr = _build_fir_graph(ir, block_size=128)
    assert gr.pdc_samples == 128

    mod_fused = dg.compile_torch_module(gr, sr=SR, device="cpu", fuse_lti=True)
    mod_plain = dg.compile_torch_module(gr, sr=SR, device="cpu", fuse_lti=False)
    x = torch.from_numpy(_make_stereo_audio(8192)).unsqueeze(0).requires_grad_(True)
    y_f = mod_fused(x)
    y_p = mod_plain(x)
    assert torch.allclose(y_f, y_p, atol=1e-5, rtol=1e-4)

    loss = (y_f**2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert float(x.grad.abs().max().item()) > 1e-4


@pytest.mark.skipif(not HAS_MPS, reason="MPS unavailable")
def test_fir_conv_mps_parity() -> None:
    ir = _synthetic_cab_ir(1024)
    gr = _build_fir_graph(ir, block_size=128)
    x_np = _make_stereo_audio(8192)
    m_cpu = dg.compile_torch_module(gr, sr=SR, device="cpu")
    m_mps = dg.compile_torch_module(gr, sr=SR, device="mps")
    with torch.no_grad():
        y_cpu = m_cpu(torch.from_numpy(x_np).unsqueeze(0)).squeeze(0).numpy()
        y_mps = m_mps(torch.from_numpy(x_np).unsqueeze(0).to("mps")).cpu().squeeze(0).numpy()
    esr = 10.0 * math.log10((np.sum((y_cpu - y_mps) ** 2) + 1e-30) / np.sum(y_cpu**2))
    assert esr < -95.0, f"FirConv MPS ESR {esr:.2f} dB"


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge unavailable")
@pytest.mark.parametrize(
    "ir_len,block_size",
    [
        (24, None),  # auto -> Direct 0-PDC (const-unrolled shift-register)
        (21, 0),  # explicit Direct 0-PDC (shift-register)
        (40, 0),  # explicit Direct 0-PDC (mirrored-ring 4x loop)
        (48, None),  # auto -> UPOLA block_size=64
        (64, 64),  # UPOLA 1-part
        (512, 128),  # UPOLA 4-part
        (700, 128),  # NUPOLS 2-stage (final P=2)
        (2048, 128),  # NUPOLS 4-stage (2x128 + 1x256 + 1x512 + 1x1024)
        (4096, 128),  # NUPOLS 5-stage (up to B=2048)
        (6000, 128),  # NUPOLS 5-stage (final P=2 at B=2048)
    ],
)
def test_fir_conv_jsfx_upola_parity(ir_len: int, block_size: int | None) -> None:
    ir = _synthetic_cab_ir(ir_len)
    gr = _build_fir_graph(ir, block_size=block_size)
    exp_pdc = (
        (0 if ir_len <= 24 else (64 if ir_len <= 64 else 128)) if block_size is None else block_size
    )
    assert gr.pdc_samples == exp_pdc
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    # First half mono, second half stereo to test mono fast-path + L->R transition sync
    x_cn = _make_stereo_audio(SR)
    x_cn[1, : SR // 2] = x_cn[0, : SR // 2]
    with torch.no_grad():
        y_pt = mod(torch.from_numpy(x_cn).unsqueeze(0)).squeeze(0).numpy()

    with tempfile.TemporaryDirectory() as td:
        gen = dg.write_generated_jsfx(gr, jsfx_root=Path(td))
        assert not lint_eel_case_collisions(gen.read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        y_js, pdc = _run_jsfx(gen, x_cn, mod.to_sliders())
        dt = time.perf_counter() - t0
    assert pdc == exp_pdc
    s0, s1 = ir_len + 256, x_cn.shape[-1] - pdc - 64
    esr = 10.0 * math.log10(
        (np.sum((y_pt[:, s0:s1] - y_js[:, s0:s1]) ** 2) + 1e-30) / np.sum(y_pt[:, s0:s1] ** 2)
    )
    assert esr < -105.0, (
        f"FirConv L={ir_len} B={block_size} PT<->JS ESR {esr:.2f} dB (rt={1.0 / dt:.1f}x)"
    )


@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge unavailable")
@pytest.mark.parametrize("ir_len,block_size", [(21, 0), (512, 128)])
def test_fir_conv_true_stereo_jsfx_parity(ir_len: int, block_size: int) -> None:
    ir_l = _synthetic_cab_ir(ir_len, seed=11)
    ir_r = _synthetic_cab_ir(ir_len, seed=29)
    gr = _build_fir_graph(ir_l, taps_r=ir_r, block_size=block_size)
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu")
    x_cn = _make_stereo_audio(16384)
    with torch.no_grad():
        y_pt = mod(torch.from_numpy(x_cn).unsqueeze(0)).squeeze(0).numpy()

    with tempfile.TemporaryDirectory() as td:
        gen = dg.write_generated_jsfx(gr, jsfx_root=Path(td))
        assert not lint_eel_case_collisions(gen.read_text(encoding="utf-8"))
        y_js, pdc = _run_jsfx(gen, x_cn, mod.to_sliders())
    assert pdc == block_size
    s0, s1 = ir_len + 256, x_cn.shape[-1] - pdc - 64
    for c in (0, 1):
        esr = 10.0 * math.log10(
            (np.sum((y_pt[c, s0:s1] - y_js[c, s0:s1]) ** 2) + 1e-30) / np.sum(y_pt[c, s0:s1] ** 2)
        )
        assert esr < -105.0, f"True-stereo FirConv L={ir_len} ch{c} PT<->JS ESR {esr:.2f} dB"
