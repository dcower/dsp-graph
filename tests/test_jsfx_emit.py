"""JSFX emission, EEL2 case-collision lint, and optional native ysfx parity tests."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from _fixtures_audio import (
    JSFX_ORIG_DIR,
    SR,
    align_pdc,
    best_corr_and_mae,
    corr_and_mae,
    make_sc_audio,
    make_test_audio,
    run_jsfx,
)
from _fixtures_plugins import PLUGIN_CONFIGS

import dsp_graph as dg
from dsp_graph import spec as dps
from dsp_graph._ysfx import is_ysfx_available
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions
from dsp_graph.plugins import load_all_plugins

HAS_YSFX = is_ysfx_available()
REQUIRE_YSFX = os.environ.get("DSP_GRAPH_REQUIRE_YSFX", "").strip().lower() in {"1", "true", "yes"}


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
def test_jsfx_emit_and_parity(plugin_name: str) -> None:
    load_all_plugins()
    cfg = PLUGIN_CONFIGS[plugin_name]
    gr = dg.build_plugin(plugin_name)
    orig_spec = dps.DSP_PLUGIN_SPECS[f"alchemist/{plugin_name}"]

    with tempfile.TemporaryDirectory() as td:
        gen_path = dg.write_generated_jsfx(gr, jsfx_root=Path(td))
        assert not lint_eel_case_collisions(gen_path.read_text(encoding="utf-8"))

        if not HAS_YSFX:
            if REQUIRE_YSFX:
                pytest.fail(
                    "DSP_GRAPH_REQUIRE_YSFX=1 but libysfx_bridge is unavailable "
                    "(set DSP_GRAPH_YSFX_LIB or run native/ysfx_bridge/build.sh)"
                )
            return

        use_sc = gr.has_sidechain
        x_cn = make_test_audio()
        sc_cn = make_sc_audio()
        x_t = torch.from_numpy(x_cn).unsqueeze(0)
        k_t = torch.from_numpy(sc_cn).unsqueeze(0) if use_sc else None
        sc_arg = sc_cn if use_sc else None
        kw = {"key": k_t} if use_sc else {}

        act = cfg["active"]
        mod = dg.compile_torch_module(gr, sr=SR, device="cpu", fuse_lti=True, batch_env=True)
        mod.set_param_values(act)
        act_sl = mod.to_sliders()
        with torch.no_grad():
            y_pt = mod(x_t, **kw).squeeze(0).numpy().astype(np.float32)

        y_init, pdc_def = run_jsfx(gen_path, x_cn, sliders=None, sc_cn=sc_arg)
        assert np.all(np.isfinite(y_init)), f"{plugin_name}: non-finite @init output"
        assert pdc_def == cfg["pdc_def"], (
            f"{plugin_name}: default pdc {pdc_def} != {cfg['pdc_def']}"
        )

        if not cfg.get("skip_neutral"):
            if cfg.get("neutral") is None:
                neu_in, y_neu, pdc_n = x_cn, y_init, pdc_def
            else:
                neu_sl = orig_spec.pack_sliders(**cfg["neutral"])
                neu_in = np.stack([x_cn[0], x_cn[0]], axis=0) if cfg.get("neutral_mono") else x_cn
                y_neu, pdc_n = run_jsfx(gen_path, neu_in, sliders=neu_sl, sc_cn=sc_arg)
            neu_skip = int(cfg.get("skip", 128))
            y_neu_cmp = align_pdc(y_neu, pdc_n) if cfg.get("align_pdc") else y_neu
            if cfg.get("align_mode") == "best":
                _, neu_mae = best_corr_and_mae(neu_in, y_neu)
            else:
                _, neu_mae = corr_and_mae(
                    neu_in,
                    y_neu_cmp,
                    skip=neu_skip,
                    f_hi=float(cfg.get("neutral_f_hi", 18000.0)),
                )
            tol = float(cfg.get("neutral_tol", 0.015))
            assert neu_mae <= tol, f"{plugin_name}: neutral MAE {neu_mae:.5f} dB"

        y_js_gen, pdc_act = run_jsfx(gen_path, x_cn, sliders=act_sl, sc_cn=sc_arg)
        assert np.all(np.isfinite(y_js_gen))
        assert pdc_act == cfg["pdc_act"], f"{plugin_name}: active pdc {pdc_act} != {cfg['pdc_act']}"
        c_pj, mae_pj = _compare_pair(y_pt, y_js_gen, cfg, pdc_act)
        assert mae_pj <= float(cfg["pt_js_mae"]), (
            f"{plugin_name}: pt<->js MAE {mae_pj:.4f} > {cfg['pt_js_mae']}"
        )
        if "pt_js_corr" in cfg:
            assert c_pj >= float(cfg["pt_js_corr"]), (
                f"{plugin_name}: pt<->js corr {c_pj:.5f} < {cfg['pt_js_corr']}"
            )

        orig_path = JSFX_ORIG_DIR / plugin_name
        if orig_path.exists():
            y_js_orig, _ = run_jsfx(orig_path, x_cn, sliders=act_sl, sc_cn=sc_arg)
            c_jo, mae_jo = _compare_pair(y_js_gen, y_js_orig, cfg, pdc_act)
            if "js_orig_mae" in cfg:
                assert mae_jo <= float(cfg["js_orig_mae"]), (
                    f"{plugin_name}: js<->orig MAE {mae_jo:.4f}"
                )
            if "js_orig_corr" in cfg:
                assert c_jo >= float(cfg["js_orig_corr"]), (
                    f"{plugin_name}: js<->orig corr {c_jo:.5f}"
                )

        if "extra" in cfg:
            ex = cfg["extra"]
            ex_vals = {**act, **ex["vals"]}
            ex_sl = orig_spec.pack_sliders(**ex_vals)
            if "quiet_scale" in ex:
                xq = (x_cn * float(ex["quiet_scale"])).astype(np.float32)
                ygq, _ = run_jsfx(gen_path, xq, sliders=ex_sl, sc_cn=sc_arg)
                _, q_mae = corr_and_mae(ygq, xq, skip=int(ex.get("skip", 2048)))
                assert q_mae <= float(ex["max_mae"]), (
                    f"{plugin_name} ({ex['label']}): {q_mae:.5f} dB"
                )
            else:
                mod.set_param_values(ex_vals)
                with torch.no_grad():
                    y_ex_pt = mod(x_t, **kw).squeeze(0).numpy().astype(np.float32)
                y_ex_js, pdc_ex = run_jsfx(gen_path, x_cn, sliders=ex_sl, sc_cn=sc_arg)
                if "pdc" in ex:
                    assert pdc_ex == ex["pdc"], (
                        f"{plugin_name} ({ex['label']}): pdc {pdc_ex} != {ex['pdc']}"
                    )
                _, m_ex = _compare_pair(y_ex_pt, y_ex_js, cfg, pdc_ex, skip_override=ex.get("skip"))
                assert m_ex <= float(ex["pt_js_mae"]), (
                    f"{plugin_name} ({ex['label']}): pt<->js {m_ex:.4f} dB"
                )


@pytest.mark.ysfx
@pytest.mark.skipif(
    not HAS_YSFX and not REQUIRE_YSFX,
    reason="libysfx_bridge not built (optional native/ysfx_bridge/build.sh)",
)
def test_ysfx_native_available() -> None:
    assert HAS_YSFX, "DSP_GRAPH_REQUIRE_YSFX=1 but libysfx_bridge is unavailable"


@pytest.mark.ysfx
@pytest.mark.skipif(not HAS_YSFX, reason="ysfx bridge not available")
@pytest.mark.parametrize("plugin_name", ["high_gain_amp", "diode_overdrive", "cab_sim"])
def test_dynamic_mono_fastpath_exact_transition(plugin_name: str) -> None:
    """Mono fast-path + mid-stream mono->stereo state handoff must be bit-identical to stereo."""
    gr = dg.build_plugin(plugin_name)
    src = dg.emit_jsfx(gr)
    assert "alc_mono_lock" in src
    gen_path = Path(__file__).resolve().parents[1] / "jsfx" / gr.js_path

    rng = np.random.default_rng(7)
    x_st = (rng.standard_normal((2, 16384)).astype(np.float32)) * 0.12
    x_hyb = np.vstack([x_st[0], x_st[0]])
    x_hyb[1, 8192:] = x_st[1, 8192:]
    # Force stereo from sample 0 via a tiny 1e-12 nudge on sample 0 of R (decays before 8192)
    x_forced = x_hyb.copy()
    x_forced[1, 0] += 1e-7

    y_hyb, _ = run_jsfx(gen_path, x_hyb)
    y_ref, _ = run_jsfx(gen_path, x_forced)
    diff = y_hyb[:, 8192:] - y_ref[:, 8192:]
    esr_db = 10.0 * np.log10(
        (float(np.sum(diff**2)) + 1e-30) / (float(np.sum(y_ref[:, 8192:] ** 2)) + 1e-30)
    )
    assert esr_db < -120.0, f"{plugin_name} mono->stereo handoff ESR={esr_db:.1f} dB >= -120 dB"
