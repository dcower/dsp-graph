"""Unit, autograd, batched, fusion, JSFX parity, and mic-recovery tests for `MorphFirConv`."""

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
from dsp_graph.calibration.losses import MultiResMatchLoss, make_log_band_matrix
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions
from dsp_graph.plugins import load_all_plugins

SR = 48000
HAS_YSFX = is_ysfx_available()
REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_stereo_audio(n: int = 8192, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / float(SR)
    l_ch = 0.22 * np.sin(2.0 * math.pi * 220.0 * t) + 0.08 * rng.standard_normal(n)
    r_ch = 0.20 * np.sin(2.0 * math.pi * 330.0 * t + 0.4) + 0.08 * rng.standard_normal(n)
    return np.stack([l_ch, r_ch], axis=0).astype(np.float32)


def _synth_basis_ir(length: int = 512, seed: int = 0) -> tuple[float, ...]:
    t = np.arange(length, dtype=np.float64) / float(SR)
    rng = np.random.default_rng(seed)
    f0 = 110.0 + 35.0 * seed
    f1 = 1200.0 + 420.0 * seed
    ir = (
        0.50 * np.exp(-t * 360.0) * np.sin(2.0 * math.pi * f0 * t + 0.1 * seed)
        + 0.30 * np.exp(-t * 900.0) * np.sin(2.0 * math.pi * f1 * t + 0.3 * seed)
        + 0.07 * np.exp(-t * 700.0) * rng.standard_normal(length)
    )
    ir[0] += 0.2
    ir /= float(np.sqrt(np.sum(ir**2)) + 1e-12)
    return tuple(float(v) for v in ir)


def _build_morph_graph(
    basis: tuple[tuple[float, ...], ...], *, block_size: int = 128, with_eq: bool = False
) -> dg.DspGraph:
    g = dg.GraphBuilder("test_morph_fir", desc="Test MorphFirConv")
    w0 = g.param("w0", "Weight 0", 0.0, 1.0, 0.35, step=0.01)
    w1 = g.param("w1", "Weight 1", 0.0, 1.0, 0.25, step=0.01)
    w2 = g.param("w2", "Weight 2", 0.0, 1.0, 0.25, step=0.01)
    w3 = g.param("w3", "Weight 3", 0.0, 1.0, 0.15, step=0.01)
    x = g.input()
    y = g.morph_fir_conv(x, basis, (w0, w1, w2, w3), block_size=block_size, name="morph")
    if with_eq:
        y = g.svf(y, "hs", 2800.0, q=0.7071, gain_db=2.5, impl="bq", name="post_hs")
    return g.build(y)


def _esr_db(ref: np.ndarray, test: np.ndarray) -> float:
    err = float(np.sum((ref - test) ** 2))
    sig = float(np.sum(ref**2)) + 1e-18
    return 10.0 * math.log10(max(err, 1e-24) / sig)


def test_morph_fir_conv_linearity_fusion_batched_and_grad() -> None:
    basis = tuple(_synth_basis_ir(512, seed=i) for i in range(4))
    x_np = _make_stereo_audio(4096, seed=11)
    x_t = torch.from_numpy(x_np).unsqueeze(0)

    # 1. Exact linearity vs manually blended FIR + LTI fusion equivalence
    g_eq = _build_morph_graph(basis, with_eq=True)
    m_fused = dg.CompiledDspModule(g_eq, sr=SR, fuse_lti=True)
    m_unfused = dg.CompiledDspModule(g_eq, sr=SR, fuse_lti=False)
    ov = {"w0": 0.42, "w1": 0.18, "w2": 0.27, "w3": 0.13}
    with torch.no_grad():
        yf = m_fused(x_t, param_overrides=ov)
        yu = m_unfused(x_t, param_overrides=ov)
    assert _esr_db(yf.numpy(), yu.numpy()) < -105.0

    # Compare bare MorphFirConv against explicit linear FIR blend
    g_bare = _build_morph_graph(basis, with_eq=False)
    m_bare = dg.CompiledDspModule(g_bare, sr=SR, fuse_lti=True)
    taps_mix = sum(ov[f"w{i}"] * np.asarray(basis[i], dtype=np.float64) for i in range(4))
    n_fft = 1 << (4096 + 512 - 1).bit_length()
    y_ref = np.fft.irfft(
        np.fft.rfft(x_np.astype(np.float64), n=n_fft, axis=-1) * np.fft.rfft(taps_mix, n=n_fft),
        n=n_fft,
        axis=-1,
    )[..., :4096]
    with torch.no_grad():
        y_m = m_bare(x_t, param_overrides=ov)[0].numpy().astype(np.float64)
    assert _esr_db(y_ref, y_m) < -115.0

    # 2. Batched (B, 1, 1) overrides parity
    ov_b = {
        "w0": torch.tensor([0.7, 0.1]),
        "w1": torch.tensor([0.1, 0.6]),
        "w2": torch.tensor([0.1, 0.2]),
        "w3": torch.tensor([0.1, 0.1]),
    }
    x_b = x_t.repeat(2, 1, 1)
    with torch.no_grad():
        y_bat = m_bare(x_b, param_overrides=ov_b)
        y_0 = m_bare(x_t, param_overrides={k: float(v[0]) for k, v in ov_b.items()})
        y_1 = m_bare(x_t, param_overrides={k: float(v[1]) for k, v in ov_b.items()})
    assert y_bat.shape == x_b.shape
    assert _esr_db(y_0.numpy(), y_bat[0:1].numpy()) < -115.0
    assert _esr_db(y_1.numpy(), y_bat[1:2].numpy()) < -115.0

    # 3. Finite-difference gradient check on MorphFirConv weight
    w0_t = torch.tensor(0.35, requires_grad=True)
    y_g = m_bare(x_t, param_overrides={"w0": w0_t, "w1": 0.25, "w2": 0.25, "w3": 0.15})
    loss = (y_g**2).mean()
    loss.backward()
    assert w0_t.grad is not None and torch.isfinite(w0_t.grad)
    eps = 1e-3
    with torch.no_grad():
        lp = (
            m_bare(x_t, param_overrides={"w0": 0.35 + eps, "w1": 0.25, "w2": 0.25, "w3": 0.15}) ** 2
        ).mean()
        lm = (
            m_bare(x_t, param_overrides={"w0": 0.35 - eps, "w1": 0.25, "w2": 0.25, "w3": 0.15}) ** 2
        ).mean()
    fd = float((lp - lm) / (2.0 * eps))
    assert abs(float(w0_t.grad.item()) - fd) < 1e-4 * (abs(fd) + 1.0)


@pytest.mark.skipif(not HAS_YSFX, reason="libysfx_bridge not available")
def test_morph_fir_conv_jsfx_parity_and_dual_mic_rt() -> None:
    basis = tuple(_synth_basis_ir(512, seed=i) for i in range(4))
    g = _build_morph_graph(basis, block_size=128)
    code = dg.emit_jsfx(g)
    assert not lint_eel_case_collisions(code)

    x_np = _make_stereo_audio(8192, seed=99)
    x_t = torch.from_numpy(x_np).unsqueeze(0)
    mod = dg.CompiledDspModule(g, sr=SR)

    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "alchemist_gen" / "test_morph_fir"
        fp.parent.mkdir(parents=True)
        fp.write_text(code, encoding="utf-8")
        proc = JSFXProcessor(str(fp), sr=SR, block_size=256, import_root=REPO_ROOT / "jsfx")
        x_nc = np.ascontiguousarray(x_np.T)
        for ws in ((0.7, 0.1, 0.15, 0.05), (0.0, 0.5, 0.0, 0.5), (0.2, 0.3, 0.4, 0.1)):
            ov = {f"w{i}": w for i, w in enumerate(ws)}
            with torch.no_grad():
                y_pt = mod(x_t, param_overrides=ov)[0].numpy()
            proc.set_sliders(list(ws))
            y_js = proc.process(x_nc, reset=True, compensate_pdc=True).T
            assert _esr_db(y_pt, y_js) < -105.0

    # Benchmark dual_mic_cab JSFX real-time throughput (1.0 s audio)
    load_all_plugins()
    g_cab = dg.build_plugin("dual_mic_cab")
    cab_js = REPO_ROOT / "jsfx" / g_cab.js_path
    if cab_js.exists():
        x_1s = np.ascontiguousarray(_make_stereo_audio(SR, seed=7).T)
        proc_cab = JSFXProcessor(str(cab_js), sr=SR, block_size=256, import_root=REPO_ROOT / "jsfx")
        proc_cab.process(x_1s[:1024], compensate_pdc=True)
        t0 = time.perf_counter()
        proc_cab.process(x_1s, compensate_pdc=True)
        rt = 1.0 / max(time.perf_counter() - t0, 1e-6)
        assert rt > 2.0, f"dual_mic_cab stereo throughput too slow: {rt:.1f}x RT"


def test_dual_mic_cab_differentiable_recovery() -> None:
    torch.manual_seed(0)
    load_all_plugins()
    g = dg.build_plugin("dual_mic_cab")
    x_np = _make_stereo_audio(16384, seed=17)
    x_t = torch.from_numpy(x_np).unsqueeze(0)

    target_ov = {
        "mic_a_pos": 7.5,
        "mic_a_dist": 3.5,
        "mic_b_pos": 1.5,
        "mic_b_dist": 1.0,
        "mic_blend": 65.0,
    }
    mod_ref = dg.CompiledDspModule(g, sr=SR)
    with torch.no_grad():
        y_tgt = mod_ref(x_t, param_overrides=target_ov)

    # Start far from the target mic positions and optimize only the mic placement + blend knobs.
    fixed_keys = {
        "mic_a_angle": 0.0,
        "mic_b_angle": 0.0,
        "resonance_db": 0.0,
        "hpf_hz": 70.0,
        "lpf_hz": 9500.0,
        "level_db": 0.0,
        "mic_b_phase": 0.0,
    }
    mod = dg.CompiledDspModule(g, sr=SR, fixed_params=fixed_keys)
    mod.set_param_values(
        {
            "mic_a_pos": 1.0,
            "mic_a_dist": 0.5,
            "mic_b_pos": 8.5,
            "mic_b_dist": 5.5,
            "mic_blend": 15.0,
        }
    )
    loss_fn = MultiResMatchLoss(sr=SR)
    band_mat = make_log_band_matrix(16384, sr=SR, n_bands=48)

    def _band_mae_db(pred: torch.Tensor, tgt: torch.Tensor) -> float:
        sp = torch.fft.rfft(pred[0, 0]).abs().square()
        st = torch.fft.rfft(tgt[0, 0]).abs().square()
        bp = torch.matmul(band_mat, sp).clamp_min(1e-12).log10() * 10.0
        bt = torch.matmul(band_mat, st).clamp_min(1e-12).log10() * 10.0
        return float((bp - bt).abs().mean().item())

    with torch.no_grad():
        mae_before = _band_mae_db(mod(x_t), y_tgt)
        # Coarse 5-point delay pre-screen (at neutral 50% blend) avoids comb-filter local minima.
        best_init = (1.0, 0.5)
        best_loss = float("inf")
        for da_c, db_c in ((0.5, 4.5), (1.0, 3.0), (2.0, 2.0), (3.0, 1.0), (4.5, 0.5)):
            mod.set_param_values({"mic_a_dist": da_c, "mic_b_dist": db_c, "mic_blend": 50.0})
            lv = float(loss_fn(mod(x_t), y_tgt).item())
            if lv < best_loss:
                best_loss = lv
                best_init = (da_c, db_c)
        mod.set_param_values(
            {"mic_a_dist": best_init[0], "mic_b_dist": best_init[1], "mic_blend": 15.0}
        )

    opt = torch.optim.Adam(mod.parameters(), lr=0.12)
    for _ in range(120):
        opt.zero_grad()
        loss = loss_fn(mod(x_t), y_tgt)
        loss.backward()
        opt.step()

    with torch.no_grad():
        mae_after = _band_mae_db(mod(x_t), y_tgt)
    assert mae_before > 1.0, f"Expected non-trivial initial error, got {mae_before:.2f} dB"
    assert mae_after < 0.4, f"Mic recovery MAE too high: {mae_before:.2f} -> {mae_after:.2f} dB"
