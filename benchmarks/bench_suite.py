"""Repeatable JSFX (`ysfx`) & PyTorch benchmark + regression-guard suite for `dsp-graph`.

Usage:
  python benchmarks/bench_suite.py --save benchmarks/baseline.json
  python benchmarks/bench_suite.py --compare benchmarks/baseline.json --max-regression-pct 15
  python benchmarks/bench_suite.py --quick
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
JSFX_ROOT = REPO_ROOT / "jsfx"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import dsp_graph as dg  # noqa: E402
from dsp_graph._ysfx import JSFXProcessor, is_ysfx_available  # noqa: E402
from dsp_graph.plugins import load_all_plugins  # noqa: E402

SR = 48000
SINGLE_PLUGINS = (
    "diode_overdrive",
    "blues_drive",
    "high_gain_amp",
    "modern_rhythm_amp",
    "bass_tube_amp",
    "vintage_bass_amp",
    "classic_mark_clean",
    "cab_sim",
    "stomp_comp",
    "stomp_delay",
    "tape_echo",
    "hall_reverb",
    "phaser_4stage",
    "analog_flanger",
    "analog_chorus",
    "amp_tremolo",
    "pitch_harmonizer",
)


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _esr_db(a: np.ndarray, b: np.ndarray, skip: int = 2048) -> float:
    d = a[skip:] - b[skip:]
    ref = b[skip:]
    return 10.0 * math.log10((float(np.sum(d**2)) + 1e-30) / (float(np.sum(ref**2)) + 1e-30))


def _bench_jsfx_file(
    js_path: Path, x: np.ndarray, *, repeats: int, compensate_pdc: bool = False
) -> tuple[float, np.ndarray]:
    times: list[float] = []
    y_last = np.empty((0, 2), dtype=np.float32)
    for _ in range(repeats):
        proc = JSFXProcessor(str(js_path), sr=SR, block_size=256, import_root=JSFX_ROOT)
        try:
            proc.process(x[:4096], compensate_pdc=False)
            t0 = time.perf_counter()
            y_last = np.ascontiguousarray(
                proc.process(x, compensate_pdc=compensate_pdc)[:, :2], dtype=np.float32
            )
            times.append((time.perf_counter() - t0) * 1000.0)
        finally:
            proc.close()
    return float(statistics.median(times)), y_last


def _bench_serial_chain(
    graphs: list[dg.DspGraph], x: np.ndarray, *, repeats: int
) -> tuple[float, np.ndarray]:
    times: list[float] = []
    y_last = x
    for _ in range(repeats):
        y = x
        t_acc = 0.0
        for g in graphs:
            proc = JSFXProcessor(
                str(JSFX_ROOT / g.js_path), sr=SR, block_size=256, import_root=JSFX_ROOT
            )
            try:
                proc.process(y[:4096], compensate_pdc=False)
                t0 = time.perf_counter()
                y = np.ascontiguousarray(
                    proc.process(y, compensate_pdc=True)[:, :2], dtype=np.float32
                )
                t_acc += (time.perf_counter() - t0) * 1000.0
            finally:
                proc.close()
        times.append(t_acc)
        y_last = y
    return float(statistics.median(times)), y_last


def run_benchmarks(*, dur_s: float, repeats: int, device: str) -> dict[str, Any]:
    load_all_plugins()
    n_samps = int(SR * dur_s)
    rng = np.random.default_rng(0)
    x_st = np.ascontiguousarray(rng.standard_normal((n_samps, 2)).astype(np.float32) * 0.10)
    x_mo = np.ascontiguousarray(np.repeat(x_st[:, :1], 2, axis=1))

    report: dict[str, Any] = {
        "meta": {
            "git_sha": _git_sha(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "sr": SR,
            "dur_s": dur_s,
            "repeats": repeats,
            "torch_device": device,
        },
        "jsfx_plugins": {},
        "jsfx_chains": {},
        "jsfx_domain_dispatch": {},
        "torch_fwd_bwd": {},
    }

    if is_ysfx_available():
        for nm in SINGLE_PLUGINS:
            g = dg.build_plugin(nm)
            jp = JSFX_ROOT / g.js_path
            ms_mo, _ = _bench_jsfx_file(jp, x_mo, repeats=repeats)
            ms_st, _ = _bench_jsfx_file(jp, x_st, repeats=repeats)
            report["jsfx_plugins"][nm] = {
                "mono_ms": round(ms_mo, 2),
                "mono_xrt": round((dur_s * 1000.0) / ms_mo, 1),
                "mono_core_pct": round(ms_mo / (dur_s * 10.0), 2),
                "stereo_ms": round(ms_st, 2),
                "stereo_xrt": round((dur_s * 1000.0) / ms_st, 1),
            }

        # Chain fusion benchmarks: separate plugins vs composed + optimized (live & frozen)
        g_od = dg.build_plugin("diode_overdrive")
        g_amp = dg.build_plugin("high_gain_amp")
        g_cab = dg.build_plugin("cab_sim")
        g_dly = dg.build_plugin("stomp_delay")
        g_cmp = dg.build_plugin("stomp_comp")
        g_bs = dg.build_plugin("bass_tube_amp")

        # Same-factor 4x OS chain to exercise fuse_oversample directly
        b1 = dg.GraphBuilder("os4_stage_a", desc="OS4 A")
        ga4 = b1.build(
            b1.gain(
                b1.oversample(
                    b1.input("stereo"),
                    factor=4,
                    sub_fn=lambda sb, s: sb.waveshaper(s, "fast_tanh", attrs={"drive": 2.0}),
                    name="os",
                ),
                0.85,
                name="g",
            )
        )
        b2 = dg.GraphBuilder("os4_stage_b", desc="OS4 B")
        gb4 = b2.build(
            b2.oversample(
                b2.input("stereo"),
                factor=4,
                sub_fn=lambda sb, s: sb.waveshaper(s, "fast_tanh", attrs={"drive": 1.6}),
                name="os",
            )
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            chain_defs = [
                (
                    "guitar_rig_3stage_od_amp_cab",
                    [("od", g_od), ("amp", g_amp), ("cab", g_cab)],
                    True,
                ),
                (
                    "guitar_rig_4stage_with_delay",
                    [("od", g_od), ("amp", g_amp), ("cab", g_cab), ("dly", g_dly)],
                    True,
                ),
                (
                    "bass_rig_3stage_comp_amp_cab",
                    [("cmp", g_cmp), ("amp", g_bs), ("cab", g_cab)],
                    True,
                ),
            ]
            for cname, stages, has_sep in chain_defs:
                entry: dict[str, Any] = {}
                if has_sep:
                    ms_sep, y_sep = _bench_serial_chain(
                        [g for _, g in stages], x_mo, repeats=repeats
                    )
                    entry["separate_ms"] = round(ms_sep, 2)
                    entry["separate_xrt"] = round((dur_s * 1000.0) / ms_sep, 1)
                else:
                    ms_sep, y_sep = 0.0, x_mo

                # Composed + fused (live params)
                g_live, st_live = dg.optimize_graph_with_stats(
                    dg.compose_graphs(stages, name=f"{cname}_live", optimize=False)
                )
                jp_l = td_p / f"{cname}_live.jsfx"
                jp_l.write_text(dg.emit_jsfx(g_live, optimize=False), encoding="utf-8")
                ms_l, y_l = _bench_jsfx_file(jp_l, x_mo, repeats=repeats, compensate_pdc=True)
                esr_skip = min(len(y_sep) // 2, 192000 if "delay" in cname else 2048)
                entry["fused_live_ms"] = round(ms_l, 2)
                entry["fused_live_xrt"] = round((dur_s * 1000.0) / ms_l, 1)
                entry["fused_live_speedup"] = round(ms_sep / ms_l, 2)
                entry["fused_live_esr_db"] = round(_esr_db(y_l, y_sep, skip=esr_skip), 1)
                entry["fused_live_stats"] = st_live.__dict__

                # Composed + fused (frozen front-end params)
                g_frz, st_frz = dg.optimize_graph_with_stats(
                    dg.compose_graphs(stages, name=f"{cname}_frz", freeze_all=True, optimize=False)
                )
                jp_f = td_p / f"{cname}_frz.jsfx"
                jp_f.write_text(dg.emit_jsfx(g_frz, optimize=False), encoding="utf-8")
                ms_f, y_f = _bench_jsfx_file(jp_f, x_mo, repeats=repeats, compensate_pdc=True)
                entry["fused_frozen_ms"] = round(ms_f, 2)
                entry["fused_frozen_xrt"] = round((dur_s * 1000.0) / ms_f, 1)
                entry["fused_frozen_speedup"] = round(ms_sep / ms_f, 2)
                entry["fused_frozen_esr_db"] = round(_esr_db(y_f, y_sep, skip=esr_skip), 1)
                entry["fused_frozen_stats"] = st_frz.__dict__
                report["jsfx_chains"][cname] = entry

            # Same-factor OS4 fusion benchmark (unfused vs fused)
            g_os_raw = dg.compose_graphs([("a", ga4), ("b", gb4)], name="os4_raw", optimize=False)
            g_os_opt, st_os = dg.optimize_graph_with_stats(g_os_raw)
            jp_r = td_p / "os4_raw.jsfx"
            jp_o = td_p / "os4_opt.jsfx"
            jp_r.write_text(dg.emit_jsfx(g_os_raw, optimize=False), encoding="utf-8")
            jp_o.write_text(dg.emit_jsfx(g_os_opt, optimize=False), encoding="utf-8")
            ms_r, y_r = _bench_jsfx_file(jp_r, x_mo, repeats=repeats, compensate_pdc=True)
            ms_o, y_o = _bench_jsfx_file(jp_o, x_mo, repeats=repeats, compensate_pdc=True)
            report["jsfx_chains"]["dual_os4_boundary_fusion"] = {
                "separate_ms": round(ms_r, 2),
                "fused_live_ms": round(ms_o, 2),
                "fused_live_speedup": round(ms_r / ms_o, 2),
                "pdc_before": g_os_raw.pdc_samples,
                "pdc_after": g_os_opt.pdc_samples,
                "fused_live_esr_db": round(_esr_db(y_o, y_r), 1),
                "fused_live_stats": st_os.__dict__,
            }

            # Domain-dispatch benchmarks: Direct 0-PDC vs UPOLA, 2048t NUPOLS, and 16-SVF -> FFT
            t_ir16 = np.arange(16, dtype=np.float64) / float(SR)
            ir16 = tuple(
                float(v)
                for v in (np.exp(-t_ir16 * 6000.0) * np.cos(2.0 * math.pi * 1200.0 * t_ir16))
            )
            g_s_up = dg.GraphBuilder("fir16_upola", desc="FIR16 UPOLA")
            g_s_up_g = g_s_up.build(g_s_up.fir_conv(g_s_up.input("stereo"), ir16, block_size=64))
            g_s_dir = dg.GraphBuilder("fir16_direct", desc="FIR16 Direct")
            g_s_dir_g = g_s_dir.build(
                g_s_dir.fir_conv(g_s_dir.input("stereo"), ir16, block_size=None)
            )
            jp_su = td_p / "fir16_upola.jsfx"
            jp_sd = td_p / "fir16_direct.jsfx"
            jp_su.write_text(dg.emit_jsfx(g_s_up_g, optimize=False), encoding="utf-8")
            jp_sd.write_text(dg.emit_jsfx(g_s_dir_g, optimize=False), encoding="utf-8")
            ms_su_mo, y_su = _bench_jsfx_file(jp_su, x_mo, repeats=repeats, compensate_pdc=True)
            ms_sd_mo, y_sd = _bench_jsfx_file(jp_sd, x_mo, repeats=repeats, compensate_pdc=True)
            ms_su_st, _ = _bench_jsfx_file(jp_su, x_st, repeats=repeats, compensate_pdc=False)
            ms_sd_st, _ = _bench_jsfx_file(jp_sd, x_st, repeats=repeats, compensate_pdc=False)
            report["jsfx_domain_dispatch"]["short_fir_16t_auto_direct"] = {
                "baseline_ms": round(ms_su_mo, 2),
                "smart_ms": round(ms_sd_mo, 2),
                "speedup": round(ms_su_mo / ms_sd_mo, 2),
                "stereo_baseline_ms": round(ms_su_st, 2),
                "stereo_smart_ms": round(ms_sd_st, 2),
                "pdc_before": g_s_up_g.pdc_samples,
                "pdc_after": g_s_dir_g.pdc_samples,
                "esr_db": round(_esr_db(y_sd, y_su), 1),
            }

            t_ir2k = np.arange(2048, dtype=np.float64) / float(SR)
            ir2k_a = 0.55 * np.exp(-t_ir2k * 420.0) * np.sin(
                2.0 * math.pi * 115.0 * t_ir2k + 0.15
            ) + 0.35 * np.exp(-t_ir2k * 850.0) * np.sin(2.0 * math.pi * 1650.0 * t_ir2k + 0.4)
            ir2k_a[0] += 0.25
            ir2k_a /= float(np.sqrt(np.sum(ir2k_a**2)) + 1e-12)
            ir2k = tuple(float(v) for v in ir2k_a)
            g_2k_nu = dg.GraphBuilder("cab2048_nupols", desc="Cab 2048 NUPOLS")
            g_2k_nu_g = g_2k_nu.build(
                g_2k_nu.fir_conv(g_2k_nu.input("stereo"), ir2k, block_size=128)
            )
            g_2k_b5 = dg.GraphBuilder("cab2048_upola512", desc="Cab 2048 UPOLA 512")
            g_2k_b5_g = g_2k_b5.build(
                g_2k_b5.fir_conv(g_2k_b5.input("stereo"), ir2k, block_size=512)
            )
            jp_nu = td_p / "cab2048_nupols.jsfx"
            jp_b5 = td_p / "cab2048_upola512.jsfx"
            jp_nu.write_text(dg.emit_jsfx(g_2k_nu_g, optimize=False), encoding="utf-8")
            jp_b5.write_text(dg.emit_jsfx(g_2k_b5_g, optimize=False), encoding="utf-8")
            ms_nu_mo, y_nu = _bench_jsfx_file(jp_nu, x_mo, repeats=repeats, compensate_pdc=True)
            ms_b5_mo, y_b5 = _bench_jsfx_file(jp_b5, x_mo, repeats=repeats, compensate_pdc=True)
            ms_nu_st, _ = _bench_jsfx_file(jp_nu, x_st, repeats=repeats, compensate_pdc=False)
            report["jsfx_domain_dispatch"]["cab_2048t_nupols_pdc128"] = {
                "baseline_ms": round(ms_b5_mo, 2),
                "smart_ms": round(ms_nu_mo, 2),
                "speedup": round(ms_b5_mo / ms_nu_mo, 2),
                "stereo_smart_ms": round(ms_nu_st, 2),
                "pdc_before": g_2k_b5_g.pdc_samples,
                "pdc_after": g_2k_nu_g.pdc_samples,
                "esr_db": round(_esr_db(y_nu, y_b5), 1),
            }

            b_eq = dg.GraphBuilder("eq16_bench", desc="16-SVF Static EQ")
            s_eq = b_eq.input("stereo")
            for k in range(16):
                s_eq = b_eq.svf(
                    s_eq,
                    "bell",
                    fc_hz=420.0 * (1.22**k),
                    q=1.4,
                    gain_db=2.5 if (k % 2 == 0) else -2.0,
                    name=f"eq{k}",
                )
            g_eq_td = b_eq.build(s_eq)
            g_eq_fd, st_eq = dg.optimize_graph_with_stats(g_eq_td, sr=SR, lower_long_lti=True)
            jp_etd = td_p / "eq16_td.jsfx"
            jp_efd = td_p / "eq16_fd.jsfx"
            jp_etd.write_text(dg.emit_jsfx(g_eq_td, optimize=False), encoding="utf-8")
            jp_efd.write_text(dg.emit_jsfx(g_eq_fd, optimize=False), encoding="utf-8")
            ms_etd_mo, y_etd = _bench_jsfx_file(jp_etd, x_mo, repeats=repeats, compensate_pdc=True)
            ms_efd_mo, y_efd = _bench_jsfx_file(jp_efd, x_mo, repeats=repeats, compensate_pdc=True)
            ms_etd_st, _ = _bench_jsfx_file(jp_etd, x_st, repeats=repeats, compensate_pdc=False)
            ms_efd_st, _ = _bench_jsfx_file(jp_efd, x_st, repeats=repeats, compensate_pdc=False)
            fir_taps_n = next(len(n.attr("taps")) for n in g_eq_fd.nodes if n.op == "FirConv")
            report["jsfx_domain_dispatch"]["eq_cascade_16svf_to_fft"] = {
                "baseline_ms": round(ms_etd_mo, 2),
                "smart_ms": round(ms_efd_mo, 2),
                "speedup": round(ms_etd_mo / ms_efd_mo, 2),
                "stereo_baseline_ms": round(ms_etd_st, 2),
                "stereo_smart_ms": round(ms_efd_st, 2),
                "fir_taps": fir_taps_n,
                "pdc_before": g_eq_td.pdc_samples,
                "pdc_after": g_eq_fd.pdc_samples,
                "esr_db": round(_esr_db(y_efd, y_etd), 1),
                "stats": st_eq.__dict__,
            }

    # PyTorch forward + backward throughput (batch=2 x 1s)
    torch_dev = torch.device(device)
    x_pt = torch.randn(2, 2, SR, device=torch_dev)
    torch_targets = [
        ("diode_overdrive", dg.build_plugin("diode_overdrive")),
        ("high_gain_amp", dg.build_plugin("high_gain_amp")),
        ("cab_sim", dg.build_plugin("cab_sim")),
        (
            "composed_guitar_rig",
            dg.compose_graphs(
                [
                    ("od", dg.build_plugin("diode_overdrive")),
                    ("amp", dg.build_plugin("high_gain_amp")),
                    ("cab", dg.build_plugin("cab_sim")),
                ],
                name="pt_guitar_rig",
                optimize=True,
            ),
        ),
    ]
    for nm, g in torch_targets:
        mod = dg.compile_torch_module(g, sr=SR, device=device)
        # Warmup
        y = mod(x_pt)
        (y**2).mean().backward()
        mod.zero_grad(set_to_none=True)
        if torch_dev.type == "mps":
            torch.mps.synchronize()
        ts: list[float] = []
        for _ in range(max(2, repeats)):
            t0 = time.perf_counter()
            y = mod(x_pt)
            (y**2).mean().backward()
            if torch_dev.type == "mps":
                torch.mps.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
            mod.zero_grad(set_to_none=True)
        report["torch_fwd_bwd"][nm] = {"step_ms": round(float(statistics.median(ts)), 2)}

    return report


def _print_report(
    rep: dict[str, Any], baseline: dict[str, Any] | None, max_reg_pct: float | None
) -> int:
    m = rep["meta"]
    print(
        f"=== dsp-graph Benchmark Suite ({m['git_sha']} | {m['machine']} | {m['dur_s']}s @ {m['sr']}Hz, med/{m['repeats']}) ==="
    )
    regressions: list[str] = []

    def _cmp(cur: float, base_v: float | None, label: str) -> str:
        if base_v is None or base_v <= 0:
            return ""
        pct = ((cur - base_v) / base_v) * 100.0
        tag = f" ({pct:+.1f}%)"
        if max_reg_pct is not None and pct > max_reg_pct:
            regressions.append(f"{label}: {base_v:.1f}ms -> {cur:.1f}ms ({pct:+.1f}%)")
            tag += " [REGRESS]"
        return tag

    if rep["jsfx_plugins"]:
        print("\n[JSFX Individual Plugins (ysfx single-core)]")
        base_p = (baseline or {}).get("jsfx_plugins", {})
        for nm, d in rep["jsfx_plugins"].items():
            b_mo = base_p.get(nm, {}).get("mono_ms")
            print(
                f"  {nm:20s} | mono={d['mono_ms']:6.1f}ms ({d['mono_xrt']:5.1f}x RT, {d['mono_core_pct']:4.2f}% core){_cmp(d['mono_ms'], b_mo, nm)} "
                f"| stereo={d['stereo_ms']:6.1f}ms ({d['stereo_xrt']:5.1f}x RT)"
            )

    if rep["jsfx_chains"]:
        print("\n[JSFX Multi-Stage Chains (Separate vs Composed+Fused)]")
        base_c = (baseline or {}).get("jsfx_chains", {})
        for nm, d in rep["jsfx_chains"].items():
            b_fl = base_c.get(nm, {}).get("fused_live_ms")
            line = (
                f"  {nm:30s} | sep={d['separate_ms']:6.1f}ms | fused_live={d['fused_live_ms']:6.1f}ms "
                f"({d['fused_live_speedup']:.2f}x, ESR={d['fused_live_esr_db']:6.1f}dB){_cmp(d['fused_live_ms'], b_fl, nm)}"
            )
            if "fused_frozen_ms" in d:
                line += (
                    f" | frozen={d['fused_frozen_ms']:6.1f}ms ({d['fused_frozen_speedup']:.2f}x, "
                    f"ESR={d['fused_frozen_esr_db']:6.1f}dB)"
                )
            print(line)

    if rep.get("jsfx_domain_dispatch"):
        print("\n[JSFX Domain Dispatch (Direct 0-PDC / Gardner NUPOLS / Long-LTI->FFT)]")
        base_d = (baseline or {}).get("jsfx_domain_dispatch", {})
        for nm, d in rep["jsfx_domain_dispatch"].items():
            b_sm = base_d.get(nm, {}).get("smart_ms")
            extra = f" | stereo={d['stereo_smart_ms']:5.1f}ms" if "stereo_smart_ms" in d else ""
            taps = f" | taps={d['fir_taps']}" if "fir_taps" in d else ""
            print(
                f"  {nm:30s} | base={d['baseline_ms']:6.1f}ms -> smart={d['smart_ms']:6.1f}ms "
                f"({d['speedup']:.2f}x, pdc={d['pdc_before']}->{d['pdc_after']}, ESR={d['esr_db']:6.1f}dB)"
                f"{extra}{taps}{_cmp(d['smart_ms'], b_sm, f'dispatch:{nm}')}"
            )

    if rep["torch_fwd_bwd"]:
        print(f"\n[PyTorch Forward+Backward ({m['torch_device']}, B=2 x 1s)]")
        base_t = (baseline or {}).get("torch_fwd_bwd", {})
        for nm, d in rep["torch_fwd_bwd"].items():
            b_s = base_t.get(nm, {}).get("step_ms")
            print(
                f"  {nm:24s} | step={d['step_ms']:6.1f}ms{_cmp(d['step_ms'], b_s, f'torch:{nm}')}"
            )

    if regressions:
        print(f"\nREGRESSION GATE FAILED ({len(regressions)} items > +{max_reg_pct:.1f}%):")
        for r in regressions:
            print(f"  - {r}")
        return 1
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="dsp-graph JSFX & PyTorch benchmark suite")
    ap.add_argument(
        "--dur", type=float, default=10.0, help="Audio duration in seconds (default: 10)"
    )
    ap.add_argument(
        "--repeats", type=int, default=3, help="Repeats per benchmark (median reported)"
    )
    ap.add_argument("--quick", action="store_true", help="Fast 2s / 1-repeat smoke run")
    ap.add_argument("--device", default="cpu", help="PyTorch device (cpu or mps)")
    ap.add_argument("--save", type=Path, default=None, help="Save JSON benchmark report to path")
    ap.add_argument(
        "--compare", type=Path, default=None, help="Compare against saved JSON baseline"
    )
    ap.add_argument(
        "--max-regression-pct", type=float, default=None, help="Fail if any item regresses > pct"
    )
    args = ap.parse_args()

    dur = 2.0 if args.quick else args.dur
    reps = 1 if args.quick else args.repeats
    rep = run_benchmarks(dur_s=dur, repeats=reps, device=args.device)
    base = (
        json.loads(args.compare.read_text(encoding="utf-8"))
        if args.compare and args.compare.exists()
        else None
    )
    rc = _print_report(rep, base, args.max_regression_pct)
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved benchmark report -> {args.save}")
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
