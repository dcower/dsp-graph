"""PyTorch/MPS compilation, forward/backward, batching, and compiler extension tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from _dsp_graph_fixtures import PLUGIN_CONFIGS, SR, make_sc_audio, make_test_audio

import dsp_graph as dg
from dsp_graph._core_helpers import dsp_plugin_spec as dps
from dsp_graph.plugins import load_all_plugins


@pytest.mark.parametrize("plugin_name", sorted(PLUGIN_CONFIGS))
def test_plugin_torch_forward_backward(plugin_name: str) -> None:
    load_all_plugins()
    cfg = PLUGIN_CONFIGS[plugin_name]
    gr = dg.build_plugin(plugin_name)
    use_sc = gr.has_sidechain
    x_cn = make_test_audio()
    sc_cn = make_sc_audio()
    x_t = torch.from_numpy(x_cn).unsqueeze(0)
    k_t = torch.from_numpy(sc_cn).unsqueeze(0) if use_sc else None

    # 1. DspPluginSpec 1:1 parity
    orig_spec = dps.DSP_PLUGIN_SPECS[f"alchemist/{plugin_name}"]
    gen_spec = gr.to_plugin_spec()
    assert len(gen_spec.sliders) == len(orig_spec.sliders)
    for gs, ss in zip(gen_spec.sliders, orig_spec.sliders):
        assert gs.idx == ss.idx and gs.key == ss.key
        assert abs(gs.min_val - ss.min_val) < 1e-4 and abs(gs.max_val - ss.max_val) < 1e-4
        assert abs(gs.default - ss.default) < 1e-4

    # 2. PyTorch forward/backward + gradient finiteness
    act = cfg["active"]
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu", fuse_lti=True, batch_env=True)
    mod.set_param_values(act)
    kw = {"key": k_t} if use_sc else {}

    mod.zero_grad(set_to_none=True)
    y_pt_t = mod(x_t, **kw)
    assert torch.all(torch.isfinite(y_pt_t)), f"{plugin_name}: non-finite pt_gen"
    loss = (y_pt_t - x_t).pow(2).mean() + 0.05 * y_pt_t.pow(2).mean()
    loss.backward()
    assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))

    # 3. Fused-LTI + Batched-Env equivalence
    if cfg.get("check_fusion_equiv"):
        mod_u = dg.compile_torch_module(gr, sr=SR, device="cpu", fuse_lti=False, batch_env=False)
        mod.set_param_values(act)
        mod_u.set_param_values(act)
        mod.zero_grad(set_to_none=True)
        mod_u.zero_grad(set_to_none=True)
        yf = mod(x_t, **kw)
        yu = mod_u(x_t, **kw)
        assert float((yf - yu).abs().max().item()) < 1e-5, f"{plugin_name}: fusion fwd mismatch"
        yf.pow(2).mean().backward()
        yu.pow(2).mean().backward()
        grad_diff = float((mod.raw_u.grad - mod_u.raw_u.grad).abs().max().item())
        assert grad_diff < 1e-5, f"{plugin_name}: fusion grad mismatch"

    # 4. MPS smoke forward when available
    if torch.backends.mps.is_available():
        mod_m = dg.compile_torch_module(gr, sr=SR, device="mps", fuse_lti=True, batch_env=True)
        mod_m.set_param_values(act)
        with torch.no_grad():
            ym = mod_m(x_t.to("mps"), **({"key": k_t.to("mps")} if use_sc else {}))
        assert torch.all(torch.isfinite(ym.cpu())), f"{plugin_name}: non-finite MPS output"


def test_batch_b2_all_plugins() -> None:
    load_all_plugins()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    x_cn = make_test_audio()
    sc_cn = make_sc_audio()
    x_b2 = torch.stack([torch.from_numpy(x_cn), torch.from_numpy(x_cn * 0.7)], dim=0).to(dev)
    k_b2 = torch.stack([torch.from_numpy(sc_cn), torch.from_numpy(sc_cn * 0.8)], dim=0).to(dev)
    for plugin_name in sorted(PLUGIN_CONFIGS):
        cfg = PLUGIN_CONFIGS[plugin_name]
        gr = dg.build_plugin(plugin_name)
        mod = dg.compile_torch_module(
            gr, sr=SR, device=dev, fuse_lti=True, batch_env=True, max_os_factor=2
        )
        mod.set_param_values(cfg["active"])
        mod.zero_grad(set_to_none=True)
        kw = {"key": k_b2} if gr.has_sidechain else {}
        y = mod(x_b2, **kw)
        assert tuple(y.shape) == tuple(x_b2.shape), f"{plugin_name}: B=2 shape {y.shape}"
        assert torch.all(torch.isfinite(y.detach().cpu())), (
            f"{plugin_name}: B=2 non-finite fwd on {dev}"
        )
        loss = (y - x_b2).pow(2).mean() + 0.05 * y.pow(2).mean()
        loss.backward()
        assert mod.raw_u.grad is not None, f"{plugin_name}: B=2 missing grad"
        assert torch.all(torch.isfinite(mod.raw_u.grad.detach().cpu())), (
            f"{plugin_name}: B=2 non-finite grad on {dev}"
        )

    gr_st = dg.build_plugin("spectral_tilt_microeq_v2")
    mod_st = dg.compile_torch_module(gr_st, sr=SR, device="cpu", fuse_lti=True, batch_env=True)
    mod_st.set_param_values(PLUGIN_CONFIGS["spectral_tilt_microeq_v2"]["active"])
    x_cpu = x_b2.detach().cpu()
    y_cpu = mod_st(x_cpu)
    assert torch.all(torch.isfinite(y_cpu))
    (y_cpu - x_cpu).pow(2).mean().backward()
    assert mod_st.raw_u.grad is not None and torch.all(torch.isfinite(mod_st.raw_u.grad))


def test_compiler_extensions_and_os_caps() -> None:
    load_all_plugins()
    x_cn = make_test_audio()
    x_b2 = torch.stack([torch.from_numpy(x_cn), torch.from_numpy(x_cn * 0.75)], dim=0)

    gr_w = dg.build_plugin("dyn_punch_deharsh")
    mod_w = dg.compile_torch_module(
        gr_w,
        sr=SR,
        device="cpu",
        rail_overrides={"low_punch_db": (0.0, 2.5, 1.0), "wet_pct": (20.0, 100.0)},
        fixed_params={"deharsh_max_cut_db": 0.0, "sustain_db": -0.5},
        u_eps=0.02,
    )
    assert "deharsh_max_cut_db" not in mod_w.keys
    assert "sustain_db" not in mod_w.keys
    assert len(mod_w.keys) == len(gr_w.params) - 2
    sl = mod_w.to_sliders()
    assert len(sl) == len(gr_w.params)
    assert abs(dps.get_slider_val("alchemist/dyn_punch_deharsh", sl, "deharsh_max_cut_db")) < 1e-4
    assert abs(dps.get_slider_val("alchemist/dyn_punch_deharsh", sl, "sustain_db") + 0.5) < 1e-4
    op = mod_w.to_recipe_op(track=3, custom_name="TestDyn")
    assert op["track"] == 3 and op["custom_name"] == "TestDyn"
    assert len(op["sliders"]) == len(gr_w.params)

    with pytest.raises(KeyError):
        dg.compile_torch_module(gr_w, fixed_params={"no_such_param": 1.0})
    with pytest.raises(ValueError):
        dg.compile_torch_module(gr_w, rail_overrides={"wet_pct": (0.0, 200.0)})

    gr_st = dg.build_plugin("spectral_tilt_microeq_v2")
    mod_st = dg.compile_torch_module(gr_st, sr=SR, device="cpu")
    ov_tilt = torch.tensor([-1.5, 2.0], dtype=torch.float32, requires_grad=True)
    y_st = mod_st(x_b2, param_overrides={"side_air_tilt_db": ov_tilt})
    assert torch.all(torch.isfinite(y_st))
    y_st.pow(2).mean().backward()
    assert ov_tilt.grad is not None and torch.all(torch.isfinite(ov_tilt.grad))

    gr_bm = dg.build_plugin("banded_ms_stage")
    mod_bm = dg.compile_torch_module(gr_bm, sr=SR, device="cpu")
    ov_w = torch.tensor([-3.0, 3.0], dtype=torch.float32, requires_grad=True)
    y_bm = mod_bm(x_b2, param_overrides={"s_pres": ov_w})
    assert torch.all(torch.isfinite(y_bm))
    y_bm.pow(2).mean().backward()
    assert ov_w.grad is not None and torch.all(torch.isfinite(ov_w.grad))

    for pname in ("band_loudness_shaper", "adaptive_dual_limiter"):
        gr_p = dg.build_plugin(pname)
        act_p = PLUGIN_CONFIGS[pname]["active"]
        m_full = dg.compile_torch_module(gr_p, sr=SR, device="cpu", max_os_factor=None)
        m_os2 = dg.compile_torch_module(gr_p, sr=SR, device="cpu", max_os_factor=2)
        m_os1 = dg.compile_torch_module(gr_p, sr=SR, device="cpu", use_oversampling=False)
        for m in (m_full, m_os2, m_os1):
            m.set_param_values(act_p)
        with torch.no_grad():
            y4 = m_full(x_b2)
            y2 = m_os2(x_b2)
            y1 = m_os1(x_b2)
        for yt in (y4, y2, y1):
            assert torch.all(torch.isfinite(yt))
        assert y4.shape == y2.shape == y1.shape == x_b2.shape
