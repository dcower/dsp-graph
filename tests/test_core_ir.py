"""Core IR, architecture DAG invariants, SSOT plugin specs, and hygiene/privacy tests."""

from __future__ import annotations

import ast
import re
import tempfile
from pathlib import Path

import numpy as np
import pytest
from _fixtures_audio import JSFX_GEN_DIR, JSFX_ORIG_DIR, run_jsfx
from _fixtures_plugins import PLUGIN_CONFIGS

import dsp_graph as dg
from dsp_graph import spec as dps
from dsp_graph._ysfx import is_ysfx_available
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions
from dsp_graph.plugins import load_all_plugins

REPO_ROOT = Path(__file__).resolve().parents[1]
DG_DIR = REPO_ROOT / "src" / "dsp_graph"

HAS_YSFX = is_ysfx_available()
_LAYER_FORBIDDEN: dict[str, set[str]] = {
    "core": {"passes", "ops", "backends", "plugins", "builder", "cli"},
    "passes": {"ops", "backends", "plugins", "builder", "cli"},
    "ops": {"backends", "plugins", "builder", "cli"},
    "builder": {"backends", "plugins", "cli"},
    "backends": {"plugins", "cli"},
}
_STRUCTURAL_PRIVACY_RX = re.compile(
    r"(/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|192\.168\.\d+\.\d+"
    r"|10\.\d+\.\d+\.\d+|BEGIN [A-Z ]*PRIVATE KEY)"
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
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name) and node.type.id in {"Exception", "BaseException"}
            )
            if not is_broad:
                continue
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                hits += 1
    return hits


def test_architecture_and_compiler_invariants() -> None:
    load_all_plugins()
    names = dg.list_plugins()
    assert len(names) == 61, f"Expected 61 plugins, got {len(names)}: {names}"
    assert set(names) == set(PLUGIN_CONFIGS), "PLUGIN_CONFIGS keys != PLUGIN_REGISTRY keys"
    for nm in names:
        assert f"alchemist/{nm}" in dps.DSP_PLUGIN_SPECS, f"Missing DSP_PLUGIN_SPECS entry for {nm}"

    assert len(dg.list_ops()) == 52, f"Expected 52 ops, got {len(dg.list_ops())}"
    for op_name, handler in dg.OP_REGISTRY.items():
        assert isinstance(handler, dg.OpHandler), f"{op_name} does not satisfy OpHandler protocol"

    # Check every core compiler module: max LOC <= 550, strict layer DAG, 0 import cycles
    prod_files = [p for p in sorted(DG_DIR.rglob("*.py")) if p.name != "_ysfx.py"]
    assert len(prod_files) >= 44, f"Expected >= 44 core dsp_graph modules, got {len(prod_files)}"
    prefix = "dsp_graph."
    adj: dict[str, set[str]] = {}
    for py in prod_files:
        text = py.read_text(encoding="utf-8")
        loc = len(text.splitlines())
        assert loc <= 550, f"Module exceeds 550 LOC cap: {py.relative_to(DG_DIR)} ({loc} LOC)"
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
                raise AssertionError(f"Circular import detected: {' -> '.join([*stack, v])}")
            if state.get(v, 0) == 0:
                _dfs(v, [*stack, v])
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


def test_ssot_spec_helpers_and_dead_fx() -> None:
    assert len(dps.DSP_PLUGIN_SPECS) == 61
    assert dps.slider_idx0("alchemist/adaptive_dual_limiter", "input_drive_db") == 0
    assert dps.slider_idx0("alchemist/adaptive_dual_limiter", "ms_link_pct") == 9
    op = {
        "op": "insert_jsfx",
        "track": 0,
        "js_path": "alchemist/adaptive_dual_limiter",
        "sliders": dps.DSP_PLUGIN_SPECS["alchemist/adaptive_dual_limiter"].default_sliders(),
    }
    assert (
        dps.get_slider_val("alchemist/adaptive_dual_limiter", op["sliders"], "input_drive_db")
        == 0.0
    )
    assert dps.get_slider_val("alchemist/unknown", op["sliders"], "foo", default=-99.0) == -99.0
    dps.set_slider_vals(op, {"input_drive_db": 2.5, "tp_ceiling_db": -1.0})
    assert abs(dps.get_slider_val(op["js_path"], op["sliders"], "input_drive_db") - 2.5) < 1e-6
    assert abs(dps.get_slider_val(op["js_path"], op["sliders"], "tp_ceiling_db") - (-1.0)) < 1e-6
    dps.set_slider_vals(op, {"input_drive_db": 50.0}, delta=True, clamp_to_spec=True)
    assert abs(dps.get_slider_val(op["js_path"], op["sliders"], "input_drive_db") - 12.0) < 1e-6

    assert len(dps.DEAD_FX_RULES) == 8
    dead_cases = [
        (
            "alchemist/split_band_bass",
            {"sub_ratio": 1.0, "grit_pct": 0.0, "clank_db": 0.0, "mud_max_db": 0.0},
        ),
        ("alchemist/console_bus_sat", {"sat_pct": 0.0, "silk_pct": 0.0}),
        ("alchemist/rear_parallel_bus", {"wet_db": -60.0}),
        ("alchemist/vca_glue_clip", {"ratio": 1.0, "par_mix_pct": 0.0, "sat_pct": 0.0}),
        (
            "alchemist/vocal_serial_deess",
            {"fet_ratio": 1.0, "opto_cap_db": 0.0, "deess_max_cut_db": 0.0},
        ),
        ("alchemist/drum_bleed_expander", {"ratio": 1.0, "max_atten_db": 6.0}),
        ("alchemist/ducked_stereo_delay", {"wet_mix_pct": 0.0}),
        ("alchemist/djent_lowend_lock", {"sub_ratio": 1.0, "chug_max_db": 0.0}),
    ]
    for jp, vals in dead_cases:
        dop = {
            "op": "insert_jsfx",
            "track": 1,
            "js_path": jp,
            "sliders": dps.DSP_PLUGIN_SPECS[jp].pack_sliders(**vals),
        }
        assert dps.evaluate_dead_fx(dop) is not None, f"Expected dead FX for {jp}"
        bop = {**dop, "bypassed": True}
        assert dps.evaluate_dead_fx(bop) is None
    active_sat = {
        "op": "insert_jsfx",
        "track": 1,
        "js_path": "alchemist/console_bus_sat",
        "sliders": dps.DSP_PLUGIN_SPECS["alchemist/console_bus_sat"].pack_sliders(
            sat_pct=25.0, silk_pct=0.0
        ),
    }
    assert dps.evaluate_dead_fx(active_sat) is None


def test_hygiene_and_privacy() -> None:
    assert _count_silent_broad_excepts(DG_DIR) == 0
    tests_dir = Path(__file__).resolve().parent
    files = [
        *sorted(DG_DIR.rglob("*.py")),
        *sorted(tests_dir.glob("test_*.py")),
        tests_dir / "_fixtures_audio.py",
        tests_dir / "_fixtures_plugins.py",
        JSFX_ORIG_DIR / "lib_core.jsfx-inc",
    ]
    if JSFX_GEN_DIR.exists():
        files.extend(p for p in sorted(JSFX_GEN_DIR.iterdir()) if p.is_file())
    hits = [
        str(fp) for fp in files if _STRUCTURAL_PRIVACY_RX.search(fp.read_text(encoding="utf-8"))
    ]
    assert not hits, f"privacy_hits={hits[:10]}"


def test_fmt_num_ulp_invariance() -> None:
    import math

    from dsp_graph.core.expr_lower import fmt_num

    for val in (842164322.8602101, 1326474.8315064, 12971.5144579842):
        assert fmt_num(val) == fmt_num(math.nextafter(val, 0.0))
        assert fmt_num(val) == fmt_num(math.nextafter(val, math.inf))
    assert fmt_num(1.0) == "1.0"
    assert fmt_num(48000.0) == "48000.0"
    assert fmt_num(-2.5) == "(-2.5)"
