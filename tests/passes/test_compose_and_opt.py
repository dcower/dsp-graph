"""Unit and parity tests for `compose_graphs`, `freeze_graph_params`, and `optimize_graph` passes."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

import dsp_graph as dg
from dsp_graph._ysfx import JSFXProcessor, is_ysfx_available
from dsp_graph.plugins import load_all_plugins

SR = 48000
REPO_ROOT = Path(__file__).resolve().parents[2]
HAS_YSFX = is_ysfx_available()


def _esr_db(a: np.ndarray, b: np.ndarray, skip: int = 1024) -> float:
    d = a[..., skip:] - b[..., skip:]
    ref = b[..., skip:]
    return 10.0 * math.log10((float(np.sum(d**2)) + 1e-30) / (float(np.sum(ref**2)) + 1e-30))


def test_fuse_gains_and_first_order_biquads_exact_torch() -> None:
    """Unity gain elision, gain cascade fusion, and 1st-order AnalogBiquad product must be exact."""
    g = dg.GraphBuilder("test_opt_bq", desc="Test Gain + AnalogBiquad Fusion")
    drv = g.param("drive", "Drive", 0.0, 10.0, 5.0)
    x = g.input("stereo")
    y = g.gain(x, 1.0, name="g_unity")
    y = g.gain(y, 1.5, name="g1")
    y = g.gain(y, 0.5 + 0.1 * drv, name="g2")
    y = g.analog_biquad(
        y, bs2=0.0, bs1=1.0, bs0=0.0, as2=0.0, as1=1.0, as0=200.0 * 2.0 * math.pi, name="hp"
    )
    y = g.analog_biquad(
        y,
        bs2=0.0,
        bs1=0.0,
        bs0=5000.0 * 2.0 * math.pi,
        as2=0.0,
        as1=1.0,
        as0=5000.0 * 2.0 * math.pi,
        name="lp",
    )
    gr = g.build(y)

    gr_opt, st = dg.optimize_graph_with_stats(gr)
    assert st.gains_elided == 1
    assert st.gains_fused == 1
    assert st.biquads_fused == 1
    assert len(gr_opt.nodes) == 3  # Input -> Gain -> AnalogBiquad

    x_t = torch.randn(1, 2, 8192)
    m_raw = dg.compile_torch_module(gr, sr=SR, device="cpu")
    m_opt = dg.compile_torch_module(gr_opt, sr=SR, device="cpu")
    with torch.no_grad():
        y_raw = m_raw(x_t)[0].numpy()
        y_opt = m_opt(x_t)[0].numpy()
    assert _esr_db(y_opt, y_raw) < -110.0


def test_fuse_same_factor_oversample_exact_and_reduces_pdc() -> None:
    """Adjacent fixed same-factor `Oversample` blocks merge cleanly and save one HIIR PDC stage."""
    g1 = dg.GraphBuilder("os_a", desc="OS A")
    xa = g1.input("stereo")
    ya = g1.oversample(
        xa,
        factor=4,
        sub_fn=lambda sb, s: sb.waveshaper(s, "fast_tanh", attrs={"drive": 2.0}),
        name="os",
    )
    ga = g1.build(g1.gain(ya, 0.8, name="out_g"))

    g2 = dg.GraphBuilder("os_b", desc="OS B")
    xb = g2.input("stereo")
    yb = g2.oversample(
        xb,
        factor=4,
        sub_fn=lambda sb, s: sb.waveshaper(s, "fast_tanh", attrs={"drive": 1.5}),
        name="os",
    )
    gb = g2.build(yb)

    raw = dg.compose_graphs([("a", ga), ("b", gb)], name="os_chain", optimize=False)
    opt, st = dg.optimize_graph_with_stats(raw)
    assert st.oversamples_fused == 1
    assert raw.pdc_samples == 10
    assert opt.pdc_samples == 5


def test_fold_static_lti_into_fir_lossless() -> None:
    """Frozen cab post-EQ filters fold into `FirConv` taps with < -100 dB error."""
    load_all_plugins()
    g_cab = dg.build_plugin("cab_sim")
    # Freeze all shaping knobs, leaving `level_db` live so PyTorch module has >= 1 param
    frz_ov = {p.key: p.default for p in g_cab.params if p.key != "level_db"}
    g_frz = dg.freeze_graph_params(g_cab, frz_ov, sr=SR)
    g_opt, st = dg.optimize_graph_with_stats(g_frz, sr=SR)
    assert st.lti_folded_into_fir >= 3

    x_t = torch.randn(1, 2, 16384)
    m_raw = dg.compile_torch_module(g_frz, sr=SR, device="cpu")
    m_opt = dg.compile_torch_module(g_opt, sr=SR, device="cpu")
    with torch.no_grad():
        y_raw = m_raw(x_t)[0].numpy()
        y_opt = m_opt(x_t)[0].numpy()
    assert _esr_db(y_opt, y_raw) < -100.0

    # Also verify full-freeze (0 sliders) emits valid JSFX
    g_zero = dg.optimize_graph(dg.freeze_graph_params(g_cab, freeze_all=True, sr=SR), sr=SR)
    assert len(g_zero.params) == 0
    assert "alc_mono_lock" in dg.emit_jsfx(g_zero, optimize=False)


@pytest.mark.ysfx
@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge not available")
def test_composed_rig_with_stereo_tail_prefix_mono_fastpath() -> None:
    """Composed `OD -> Amp -> Cab -> Delay` keeps prefix `alc_mono_lock` and matches serial chain."""
    load_all_plugins()
    stages = [
        ("od", dg.build_plugin("diode_overdrive")),
        ("amp", dg.build_plugin("high_gain_amp")),
        ("cab", dg.build_plugin("cab_sim")),
        ("dly", dg.build_plugin("stomp_delay")),
    ]
    g_rig = dg.compose_graphs(stages, name="test_rig_4stage", optimize=True)
    src = dg.emit_jsfx(g_rig, optimize=False)
    assert "alc_mono_lock" in src

    rng = np.random.default_rng(11)
    x_mo = np.repeat(rng.standard_normal((1, 24000)).astype(np.float32) * 0.10, 2, axis=0)
    x_hyb = x_mo.copy()
    x_hyb[1, 12000:] = rng.standard_normal(12000).astype(np.float32) * 0.10

    # Serial reference through the 4 standalone generated JSFX plugins
    y_sep = np.ascontiguousarray(x_hyb.T, dtype=np.float32)
    for _, sg in stages:
        p = JSFXProcessor(
            str(REPO_ROOT / "jsfx" / sg.js_path),
            sr=SR,
            block_size=256,
            import_root=REPO_ROOT / "jsfx",
        )
        try:
            y_sep = np.ascontiguousarray(
                p.process(y_sep, compensate_pdc=True)[:, :2], dtype=np.float32
            )
        finally:
            p.close()

    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "rig.jsfx"
        jp.write_text(src, encoding="utf-8")
        p = JSFXProcessor(str(jp), sr=SR, block_size=256, import_root=REPO_ROOT / "jsfx")
        try:
            y_rig = p.process(np.ascontiguousarray(x_hyb.T, dtype=np.float32), compensate_pdc=True)[
                :, :2
            ]
        finally:
            p.close()

    esr_all = _esr_db(y_rig.T, y_sep.T, skip=2048)
    esr_post = _esr_db(y_rig[12000:].T, y_sep[12000:].T, skip=256)
    # Serial JSFX quantizes intermediate stages to float32 while composed stays float64 (~-100 dB floor)
    assert esr_all < -95.0, f"Composed rig ESR={esr_all:.1f} dB >= -95 dB"
    assert esr_post < -95.0, f"Composed rig post-handoff ESR={esr_post:.1f} dB >= -95 dB"


def test_lower_long_lti_to_fir_and_tail_guard() -> None:
    """Opt-in `lower_long_lti=True` folds >=10 fast-decay static filters into 1 FirConv, rejects slow rings."""
    # Case 1: 16-band mid/high static SVF EQ cascade -> fast decay -> lowers to 1 FirConv
    b1 = dg.GraphBuilder("eq16_fast", desc="16-band Static EQ")
    out_db = b1.param("out_db", "Out dB", -12.0, 12.0, 0.0)
    s = b1.input("stereo")
    for k in range(16):
        fc = 420.0 * (1.22**k)
        gdb = 2.5 if (k % 2 == 0) else -2.0
        s = b1.svf(s, "bell", fc_hz=fc, q=1.4, gain_db=gdb, name=f"eq{k}")
    s = b1.gain(s, dg.p_db_to_lin(out_db), name="out")
    g_raw = b1.build(s)

    # Default optimize_graph leaves time-domain (0 PDC preserved)
    g_def, st_def = dg.optimize_graph_with_stats(g_raw, sr=SR)
    assert st_def.lti_chains_lowered_to_fir == 0
    assert g_def.pdc_samples == 0

    # Opt-in lower_long_lti=True replaces all 16 SVFs with one FirConv
    g_fft, st_fft = dg.optimize_graph_with_stats(g_raw, sr=SR, lower_long_lti=True)
    assert st_fft.lti_chains_lowered_to_fir == 1
    assert sum(1 for n in g_fft.nodes if n.op == "SVF") == 0
    assert sum(1 for n in g_fft.nodes if n.op == "FirConv") == 1
    assert g_fft.pdc_samples in (0, 256)

    # PyTorch exact parity
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((2, 16384)).astype(np.float32) * 0.15
    x_pt = torch.from_numpy(x_np).unsqueeze(0)
    with torch.no_grad():
        y_raw = dg.compile_torch_module(g_raw, sr=SR)(x_pt).squeeze(0).numpy()
        y_fft = dg.compile_torch_module(g_fft, sr=SR)(x_pt).squeeze(0).numpy()
    assert _esr_db(y_fft, y_raw, skip=2048) < -95.0

    # JSFX exact parity when ysfx is available
    if HAS_YSFX:
        x_nc = np.ascontiguousarray(rng.standard_normal((32768, 2)).astype(np.float32) * 0.15)
        with tempfile.TemporaryDirectory() as td:
            p_raw = Path(td) / "raw.jsfx"
            p_fft = Path(td) / "fft.jsfx"
            p_raw.write_text(dg.emit_jsfx(g_raw, optimize=False), encoding="utf-8")
            p_fft.write_text(dg.emit_jsfx(g_fft, optimize=False), encoding="utf-8")
            pr = JSFXProcessor(str(p_raw), sr=SR, import_root=REPO_ROOT / "jsfx")
            pf = JSFXProcessor(str(p_fft), sr=SR, import_root=REPO_ROOT / "jsfx")
            try:
                yr = pr.process(x_nc, compensate_pdc=True)[:, :2]
                yf = pf.process(x_nc, compensate_pdc=True)[:, :2]
            finally:
                pr.close()
                pf.close()
        esr_js = _esr_db(yf.T, yr.T, skip=2048)
        assert esr_js < -95.0, f"lower_long_lti JSFX ESR={esr_js:.1f} dB >= -95 dB"

    # Case 2: 12-SVF chain containing a razor-sharp 25 Hz Q=12 bell -> tail guard rejects lowering
    b2 = dg.GraphBuilder("eq12_slow_ring", desc="Slow Ring EQ")
    s2 = b2.input("stereo")
    s2 = b2.svf(s2, "bell", fc_hz=25.0, q=12.0, gain_db=-12.0, name="sub_notch")
    for k in range(11):
        s2 = b2.svf(s2, "bell", fc_hz=500.0 + 300.0 * k, q=1.5, gain_db=1.5, name=f"b{k}")
    g_slow = b2.build(s2)
    g_slow_opt, st_slow = dg.optimize_graph_with_stats(g_slow, sr=SR, lower_long_lti=True)
    assert st_slow.lti_chains_lowered_to_fir == 0
    assert sum(1 for n in g_slow_opt.nodes if n.op == "SVF") == 12
    assert g_slow_opt.pdc_samples == 0
