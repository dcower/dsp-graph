"""Unified parametrized pytest + CLI verification suite for all 30 modular `dsp_graph` plugins."""
from __future__ import annotations

import argparse
import ast
import contextlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import pytest  # type: ignore[import-not-found]
except ImportError:
    class _PytestShim:
        class mark:
            @staticmethod
            def parametrize(*_args: Any, **_kwargs: Any):
                return lambda fn: fn

            @staticmethod
            def skipif(*_args: Any, **_kwargs: Any):
                return lambda fn: fn

            @staticmethod
            def ysfx(fn):
                return fn

        @staticmethod
        @contextlib.contextmanager
        def raises(exc_type: type[BaseException]):
            try:
                yield
            except exc_type:
                return
            raise AssertionError(f"Expected {exc_type.__name__} to be raised")

    pytest = _PytestShim()  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
DG_DIR = REPO_ROOT / "src" / "dsp_graph"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import dsp_graph as dg
from dsp_graph._core_helpers import dsp_plugin_spec as dps
from dsp_graph._ysfx import is_ysfx_available
from dsp_graph.cli import main as cli_main
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions
from dsp_graph.plugins import load_all_plugins

from _dsp_graph_fixtures import (
    JSFX_GEN_DIR,
    JSFX_ORIG_DIR,
    PLUGIN_CONFIGS,
    SR,
    align_pdc,
    best_corr_and_mae,
    corr_and_mae,
    make_sc_audio,
    make_test_audio,
    run_jsfx,
)

HAS_YSFX = is_ysfx_available()
_LAYER_FORBIDDEN: dict[str, set[str]] = {
    "core": {"passes", "ops", "backends", "plugins", "builder", "cli"},
    "passes": {"ops", "backends", "plugins", "builder", "cli"},
    "ops": {"backends", "plugins", "builder", "cli"},
    "builder": {"backends", "plugins", "cli"},
    "backends": {"plugins", "cli"},
}
_STRUCTURAL_PRIVACY_RX = re.compile(
    r"(/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|BEGIN [A-Z ]*PRIVATE KEY)"
)


def _collect_top_level_imports(tree: ast.AST) -> list[str]:
    mods: list[str] = []

    def _walk(stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, ast.If):
                test = st.test
                is_tc = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                    isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
                )
                if not is_tc:
                    _walk(st.body)
                    _walk(st.orelse)
            elif isinstance(st, ast.Import):
                mods.extend(alias.name for alias in st.names)
            elif isinstance(st, ast.ImportFrom) and st.module:
                mods.append(st.module)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue

    _walk(getattr(tree, "body", []))
    return mods


def _dg_rel_module(py_path: Path) -> str:
    rel = py_path.relative_to(DG_DIR).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _count_silent_broad_excepts(root: Path) -> int:
    hits = 0
    for py in sorted(root.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            is_broad = node.type is None or (isinstance(node.type, ast.Name) and node.type.id in {"Exception", "BaseException"})
            if not is_broad:
                continue
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                hits += 1
    return hits


def test_architecture_and_compiler_invariants() -> None:
    load_all_plugins()
    names = dg.list_plugins()
    assert len(names) == 30, f"Expected 30 plugins, got {len(names)}: {names}"
    assert set(names) == set(PLUGIN_CONFIGS), "PLUGIN_CONFIGS keys != PLUGIN_REGISTRY keys"
    for nm in names:
        assert f"alchemist/{nm}" in dps.DSP_PLUGIN_SPECS, f"Missing DSP_PLUGIN_SPECS entry for {nm}"

    assert len(dg.list_ops()) == 38, f"Expected 38 ops, got {len(dg.list_ops())}"
    for op_name, handler in dg.OP_REGISTRY.items():
        assert isinstance(handler, dg.OpHandler), f"{op_name} does not satisfy OpHandler protocol"

    # Check every core compiler module: max LOC <= 450, strict layer DAG, 0 import cycles
    prod_files = [
        p
        for p in sorted(DG_DIR.rglob("*.py"))
        if "_core_helpers" not in p.parts and p.name != "_ysfx.py"
    ]
    assert len(prod_files) == 43, f"Expected 43 core dsp_graph modules, got {len(prod_files)}"
    prefix = "dsp_graph."
    adj: dict[str, set[str]] = {}
    for py in prod_files:
        text = py.read_text(encoding="utf-8")
        loc = len(text.splitlines())
        assert loc <= 450, f"Module exceeds 450 LOC cap: {py.relative_to(DG_DIR)} ({loc} LOC)"
        mod = _dg_rel_module(py)
        layer = mod.split(".")[0] if mod else ""
        tree = ast.parse(text, filename=str(py))
        deps: set[str] = set()
        for imp in _collect_top_level_imports(tree):
            if imp.startswith(prefix):
                tgt = imp[len(prefix) :]
                tgt_layer = tgt.split(".")[0]
                if layer in _LAYER_FORBIDDEN and tgt_layer in _LAYER_FORBIDDEN[layer]:
                    raise AssertionError(f"Layer violation: {mod} -> {tgt}")
                if tgt != mod:
                    deps.add(tgt)
        adj[mod] = deps

    state: dict[str, int] = {}

    def _dfs(u: str, stack: list[str]) -> None:
        state[u] = 1
        for v in adj.get(u, ()):
            if v not in adj:
                continue
            if state.get(v, 0) == 1:
                raise AssertionError(f"Circular import detected: {' -> '.join(stack + [v])}")
            if state.get(v, 0) == 0:
                _dfs(v, stack + [v])
        state[u] = 2

    for u in sorted(adj):
        if state.get(u, 0) == 0:
            _dfs(u, [u])

    # Cycle / forward-ref rejection
    with pytest.raises(ValueError):
        dg.DspGraph(
            name="bad",
            desc="bad",
            js_path="alchemist_gen/bad",
            category="bus",
            params=(),
            derived=(),
            nodes=(
                dg.DspNode(
                    "a",
                    "Gain",
                    (dg.Signal("b", 0, "stereo", 0),),
                    (("gain", 1.0),),
                    (dg.Signal("a", 0, "stereo", 0),),
                ),
            ),
            output=dg.Signal("a", 0, "stereo", 0),
        )

    # Auto-PDC branch alignment ring emit check (+ optional ysfx impulse test)
    gb = dg.GraphBuilder("auto_pdc_test", desc="Auto PDC test")
    sat_pct = gb.param("sat_pct", "Sat (%)", 0.0, 40.0, 10.0, step=0.5)
    sa = gb.derive("sat_amt", sat_pct * 0.01)
    sd = gb.derive("sat_drv", 0.75 + 2.35 * sa)
    sb = gb.derive("sat_bias", 0.25 * sa)
    inp = gb.input()
    wet = gb.anti_alias(
        inp,
        policy="os2x",
        shaper="asym_tanh_clip",
        attrs={"sat_amt": sa, "sat_drv": sd, "sat_bias": sb, "clip_ceil": 1.0, "clip_blend": 0.0},
        name="os",
    )
    gr = gb.build(gb.parallel_sum((inp, wet), (0.5, 0.5), name="blend"))
    assert gr.pdc_samples == 4
    code = dg.emit_jsfx(gr)
    assert "Auto PDC branch align (+4 samples" in code
    if HAS_YSFX:
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "alchemist_gen" / "auto_pdc_test"
            fp.parent.mkdir(parents=True)
            fp.write_text(code, encoding="utf-8")
            imp = np.zeros((2, 256), dtype=np.float32)
            imp[:, 0] = 0.5
            y, pdc = run_jsfx(fp, imp, sliders=[0.0], compensate_pdc=False)
            assert pdc == 4
            assert int(np.argmax(np.abs(y[0]))) == 4
            assert abs(float(y[0, 4]) - 0.5) < 1e-4
            assert float(np.max(np.abs(y[0, :4]))) < 1e-6
            assert float(np.max(np.abs(y[0, 5:]))) < 1e-4

    # Synthetic EEL2 case-collision lint test
    bad_eel = "@sample\nfoo_Bar = 1.0;\nfoo_bar = 2.0;\n"
    cols = lint_eel_case_collisions(bad_eel)
    assert cols and cols[0][0] == "foo_bar", f"Expected collision on foo_bar, got {cols}"


def _compare_pair(
    a: np.ndarray,
    b: np.ndarray,
    cfg: dict[str, Any],
    pdc: int,
    *,
    skip_override: int | None = None,
) -> tuple[float, float]:
    if cfg.get("align_mode") == "best":
        return best_corr_and_mae(a, b)
    bb = align_pdc(b, pdc) if cfg.get("align_pdc") else b
    skip = int(skip_override if skip_override is not None else cfg.get("skip", 128))
    return corr_and_mae(a, bb, skip=skip)


@pytest.mark.parametrize("plugin_name", sorted(PLUGIN_CONFIGS))
def test_plugin_parity(plugin_name: str) -> None:
    load_all_plugins()
    cfg = PLUGIN_CONFIGS[plugin_name]
    gr = dg.build_plugin(plugin_name)
    use_sc = gr.has_sidechain
    x_cn = make_test_audio()
    sc_cn = make_sc_audio()
    x_t = torch.from_numpy(x_cn).unsqueeze(0)
    k_t = torch.from_numpy(sc_cn).unsqueeze(0) if use_sc else None
    sc_arg = sc_cn if use_sc else None

    # 1. DspPluginSpec 1:1 parity
    orig_spec = dps.DSP_PLUGIN_SPECS[f"alchemist/{plugin_name}"]
    gen_spec = gr.to_plugin_spec()
    assert len(gen_spec.sliders) == len(orig_spec.sliders)
    for gs, ss in zip(gen_spec.sliders, orig_spec.sliders):
        assert gs.idx == ss.idx and gs.key == ss.key
        assert abs(gs.min_val - ss.min_val) < 1e-4 and abs(gs.max_val - ss.max_val) < 1e-4
        assert abs(gs.default - ss.default) < 1e-4

    # 2. Emit + EEL2 lint + PyTorch forward/backward (always run, no ysfx needed)
    act = cfg["active"]
    mod = dg.compile_torch_module(gr, sr=SR, device="cpu", fuse_lti=True, batch_env=True)
    mod.set_param_values(act)
    act_sl = mod.to_sliders()
    kw = {"key": k_t} if use_sc else {}

    mod.zero_grad(set_to_none=True)
    y_pt_t = mod(x_t, **kw)
    assert torch.all(torch.isfinite(y_pt_t)), f"{plugin_name}: non-finite pt_gen"
    loss = (y_pt_t - x_t).pow(2).mean() + 0.05 * y_pt_t.pow(2).mean()
    loss.backward()
    assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))
    y_pt = y_pt_t.detach().squeeze(0).numpy().astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        gen_path = dg.write_generated_jsfx(gr, jsfx_root=Path(td))
        assert not lint_eel_case_collisions(gen_path.read_text(encoding="utf-8"))

        # 3. Optional real-time ysfx JSFX <-> PyTorch parity (enabled when libysfx_bridge is built)
        if HAS_YSFX:
            y_init, pdc_def = run_jsfx(gen_path, x_cn, sliders=None, sc_cn=sc_arg)
            assert np.all(np.isfinite(y_init)), f"{plugin_name}: non-finite @init output"
            assert pdc_def == cfg["pdc_def"], f"{plugin_name}: default pdc {pdc_def} != {cfg['pdc_def']}"

            if not cfg.get("skip_neutral"):
                if cfg.get("neutral") is None:
                    neu_in, y_neu, pdc_n = x_cn, y_init, pdc_def
                else:
                    neu_sl = orig_spec.pack_sliders(**cfg["neutral"])
                    neu_in = np.stack([x_cn[0], x_cn[0]], axis=0) if cfg.get("neutral_mono") else x_cn
                    y_neu, pdc_n = run_jsfx(gen_path, neu_in, sliders=neu_sl, sc_cn=sc_arg)
                neu_skip = int(cfg.get("skip", 128))
                y_neu_cmp = align_pdc(y_neu, pdc_n) if cfg.get("align_pdc") else y_neu
                _, neu_mae = (
                    best_corr_and_mae(neu_in, y_neu)
                    if cfg.get("align_mode") == "best"
                    else corr_and_mae(neu_in, y_neu_cmp, skip=neu_skip, f_hi=float(cfg.get("neutral_f_hi", 18000.0)))
                )
                assert neu_mae <= float(cfg.get("neutral_tol", 0.015)), f"{plugin_name}: neutral MAE {neu_mae:.5f} dB"

            y_js_gen, pdc_act = run_jsfx(gen_path, x_cn, sliders=act_sl, sc_cn=sc_arg)
            assert np.all(np.isfinite(y_js_gen))
            assert pdc_act == cfg["pdc_act"], f"{plugin_name}: active pdc {pdc_act} != {cfg['pdc_act']}"
            c_pj, mae_pj = _compare_pair(y_pt, y_js_gen, cfg, pdc_act)
            assert mae_pj <= float(cfg["pt_js_mae"]), f"{plugin_name}: pt<->js MAE {mae_pj:.4f} > {cfg['pt_js_mae']}"
            if "pt_js_corr" in cfg:
                assert c_pj >= float(cfg["pt_js_corr"]), f"{plugin_name}: pt<->js corr {c_pj:.5f} < {cfg['pt_js_corr']}"

            orig_path = JSFX_ORIG_DIR / plugin_name
            if orig_path.exists():
                y_js_orig, _ = run_jsfx(orig_path, x_cn, sliders=act_sl, sc_cn=sc_arg)
                c_jo, mae_jo = _compare_pair(y_js_gen, y_js_orig, cfg, pdc_act)
                if "js_orig_mae" in cfg:
                    assert mae_jo <= float(cfg["js_orig_mae"]), f"{plugin_name}: js<->orig MAE {mae_jo:.4f}"
                if "js_orig_corr" in cfg:
                    assert c_jo >= float(cfg["js_orig_corr"]), f"{plugin_name}: js<->orig corr {c_jo:.5f}"

            if "extra" in cfg:
                ex = cfg["extra"]
                ex_vals = {**act, **ex["vals"]}
                ex_sl = orig_spec.pack_sliders(**ex_vals)
                if "quiet_scale" in ex:
                    xq = (x_cn * float(ex["quiet_scale"])).astype(np.float32)
                    ygq, _ = run_jsfx(gen_path, xq, sliders=ex_sl, sc_cn=sc_arg)
                    _, q_mae = corr_and_mae(ygq, xq, skip=int(ex.get("skip", 2048)))
                    assert q_mae <= float(ex["max_mae"]), f"{plugin_name} ({ex['label']}): {q_mae:.5f} dB"
                else:
                    mod.set_param_values(ex_vals)
                    with torch.no_grad():
                        y_ex_pt = mod(x_t, **kw).squeeze(0).numpy().astype(np.float32)
                    y_ex_js, pdc_ex = run_jsfx(gen_path, x_cn, sliders=ex_sl, sc_cn=sc_arg)
                    if "pdc" in ex:
                        assert pdc_ex == ex["pdc"], f"{plugin_name} ({ex['label']}): pdc {pdc_ex} != {ex['pdc']}"
                    _, m_ex = _compare_pair(y_ex_pt, y_ex_js, cfg, pdc_ex, skip_override=ex.get("skip"))
                    assert m_ex <= float(ex["pt_js_mae"]), f"{plugin_name} ({ex['label']}): pt<->js {m_ex:.4f} dB"

        # 4. Fused-LTI + Batched-Env equivalence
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
            assert float((mod.raw_u.grad - mod_u.raw_u.grad).abs().max().item()) < 1e-5, f"{plugin_name}: fusion grad mismatch"

    # 5. MPS smoke forward when available
    if torch.backends.mps.is_available():
        mod_m = dg.compile_torch_module(gr, sr=SR, device="mps", fuse_lti=True, batch_env=True)
        mod_m.set_param_values(act)
        with torch.no_grad():
            ym = mod_m(x_t.to("mps"), **({"key": k_t.to("mps")} if use_sc else {}))
        assert torch.all(torch.isfinite(ym.cpu())), f"{plugin_name}: non-finite MPS output"


@pytest.mark.ysfx
@pytest.mark.skipif(not HAS_YSFX, reason="libysfx_bridge not built (optional native/ysfx_bridge/build.sh)")
def test_ysfx_native_available() -> None:
    assert HAS_YSFX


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
        assert torch.all(torch.isfinite(y.detach().cpu())), f"{plugin_name}: B=2 non-finite fwd on {dev}"
        loss = (y - x_b2).pow(2).mean() + 0.05 * y.pow(2).mean()
        loss.backward()
        assert mod.raw_u.grad is not None, f"{plugin_name}: B=2 missing grad"
        assert torch.all(torch.isfinite(mod.raw_u.grad.detach().cpu())), f"{plugin_name}: B=2 non-finite grad on {dev}"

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
    assert abs(dps.get_slider_val("alchemist/dyn_punch_deharsh", sl, "deharsh_max_cut_db") - 0.0) < 1e-4
    assert abs(dps.get_slider_val("alchemist/dyn_punch_deharsh", sl, "sustain_db") - (-0.5)) < 1e-4
    op = mod_w.to_recipe_op(track=3, custom_name="TestDyn")
    assert op["track"] == 3 and op["custom_name"] == "TestDyn" and len(op["sliders"]) == len(gr_w.params)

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


def test_ssot_spec_helpers_and_dead_fx() -> None:
    assert len(dps.DSP_PLUGIN_SPECS) == 30
    assert dps.slider_idx0("alchemist/adaptive_dual_limiter", "input_drive_db") == 0
    assert dps.slider_idx0("alchemist/adaptive_dual_limiter", "ms_link_pct") == 9
    op = {
        "op": "insert_jsfx",
        "track": 0,
        "js_path": "alchemist/adaptive_dual_limiter",
        "sliders": dps.DSP_PLUGIN_SPECS["alchemist/adaptive_dual_limiter"].default_sliders(),
    }
    assert dps.get_slider_val("alchemist/adaptive_dual_limiter", op["sliders"], "input_drive_db") == 0.0
    assert dps.get_slider_val("alchemist/unknown", op["sliders"], "foo", default=-99.0) == -99.0
    dps.set_slider_vals(op, {"input_drive_db": 2.5, "tp_ceiling_db": -1.0})
    assert abs(dps.get_slider_val(op["js_path"], op["sliders"], "input_drive_db") - 2.5) < 1e-6
    assert abs(dps.get_slider_val(op["js_path"], op["sliders"], "tp_ceiling_db") - (-1.0)) < 1e-6
    dps.set_slider_vals(op, {"input_drive_db": 50.0}, delta=True, clamp_to_spec=True)
    assert abs(dps.get_slider_val(op["js_path"], op["sliders"], "input_drive_db") - 12.0) < 1e-6

    assert len(dps.DEAD_FX_RULES) == 8
    dead_cases = [
        ("alchemist/split_band_bass", {"sub_ratio": 1.0, "grit_pct": 0.0, "clank_db": 0.0, "mud_max_db": 0.0}),
        ("alchemist/console_bus_sat", {"sat_pct": 0.0, "silk_pct": 0.0}),
        ("alchemist/rear_parallel_bus", {"wet_db": -60.0}),
        ("alchemist/vca_glue_clip", {"ratio": 1.0, "par_mix_pct": 0.0, "sat_pct": 0.0}),
        ("alchemist/vocal_serial_deess", {"fet_ratio": 1.0, "opto_cap_db": 0.0, "deess_max_cut_db": 0.0}),
        ("alchemist/drum_bleed_expander", {"ratio": 1.0, "max_atten_db": 6.0}),
        ("alchemist/ducked_stereo_delay", {"wet_mix_pct": 0.0}),
        ("alchemist/djent_lowend_lock", {"sub_ratio": 1.0, "chug_max_db": 0.0}),
    ]
    for jp, vals in dead_cases:
        dop = {"op": "insert_jsfx", "track": 1, "js_path": jp, "sliders": dps.DSP_PLUGIN_SPECS[jp].pack_sliders(**vals)}
        assert dps.evaluate_dead_fx(dop) is not None, f"Expected dead FX for {jp}"
        bop = {**dop, "bypassed": True}
        assert dps.evaluate_dead_fx(bop) is None
    active_sat = {
        "op": "insert_jsfx",
        "track": 1,
        "js_path": "alchemist/console_bus_sat",
        "sliders": dps.DSP_PLUGIN_SPECS["alchemist/console_bus_sat"].pack_sliders(sat_pct=25.0, silk_pct=0.0),
    }
    assert dps.evaluate_dead_fx(active_sat) is None


def test_cli_commands() -> None:
    assert cli_main(["list"]) == 0
    assert cli_main(["inspect", "vca_glue_clip"]) == 0
    assert cli_main(["audit"]) == 0
    assert cli_main(["emit", "--all", "--check", "--out-dir", str(REPO_ROOT / "jsfx")]) == 0


def test_hygiene_and_privacy() -> None:
    assert _count_silent_broad_excepts(DG_DIR) == 0
    files = [
        *sorted(DG_DIR.rglob("*.py")),
        Path(__file__),
        Path(__file__).with_name("_dsp_graph_fixtures.py"),
        JSFX_ORIG_DIR / "lib_core.jsfx-inc",
    ]
    if JSFX_GEN_DIR.exists():
        files.extend(p for p in sorted(JSFX_GEN_DIR.iterdir()) if p.is_file())
    hits: list[str] = []
    for fp in files:
        txt = fp.read_text(encoding="utf-8")
        if _STRUCTURAL_PRIVACY_RX.search(txt):
            hits.append(str(fp))
    assert not hits, f"privacy_hits={hits[:10]}"


def test_quickstart_example() -> None:
    with tempfile.TemporaryDirectory() as td:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "examples" / "quickstart_compile.py"), "--out-dir", td],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "custom_eq_sat.jsfx" in res.stdout
        assert (Path(td) / "custom_eq_sat.jsfx").is_file()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified 30-plugin dsp_graph verification runner")
    parser.parse_args(argv)
    test_architecture_and_compiler_invariants()
    test_ssot_spec_helpers_and_dead_fx()
    test_compiler_extensions_and_os_caps()
    test_batch_b2_all_plugins()
    test_hygiene_and_privacy()
    test_cli_commands()
    test_quickstart_example()
    for nm in sorted(PLUGIN_CONFIGS):
        test_plugin_parity(nm)
    print(f"ALL 30/30 dsp_graph tests PASS (ysfx={'enabled' if HAS_YSFX else 'skipped'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
