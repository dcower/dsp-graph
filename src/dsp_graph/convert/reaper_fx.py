"""Built-in converters for common REAPER native FX and JSFX plugins."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from dsp_graph.builder import GraphBuilder
from dsp_graph.convert.registry import ConvertedStage, FxConverterRegistry
from dsp_graph.core.params import p_clamp, p_db_to_lin, p_one_minus_inv
from dsp_graph.core.registry import PLUGIN_REGISTRY, build_plugin

_REAEQ_MODE_MAP: dict[str, str] = {
    "lowshelf": "ls",
    "highshelf": "hs",
    "band": "bell",
    "band(legacy)": "bell",
    "band(alt)": "bell",
    "parallelband": "bell",
    "hpf": "hp2",
    "lpf": "lp2",
    "notch": "notch",
    "bandpass": "bp",
    "allpass": "ap2",
}


def _bw_oct_to_q(bw_oct: float) -> float:
    bw = max(0.05, min(4.0, float(bw_oct)))
    return 1.0 / (2.0 * math.sinh(math.log(2.0) * 0.5 * bw))


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(float(lo), min(float(hi), float(v)))


def _slug(text: str, fallback: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return clean[:24] or fallback


def _try_float(val: Any) -> float | None:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_slider_tokens(raw: Any) -> list[float]:
    if isinstance(raw, (list, tuple)):
        return [fv if (fv := _try_float(x)) is not None else 0.0 for x in raw]
    if isinstance(raw, str):
        return [fv for tok in raw.strip().split() if (fv := _try_float(tok)) is not None]
    return []


def _extract_js_param(fx: Mapping[str, Any], *substrs: str, default: float = 0.0) -> float:
    params = fx.get("params")
    if not isinstance(params, Mapping):
        return float(default)
    for k, v in params.items():
        kl = str(k).lower()
        if any(s in kl for s in substrs):
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return float(default)


class ReaEqConverter:
    """Convert decoded Cockos ReaEQ FX dicts into differentiable `SVF` biquad cascades."""

    name = "reaeq"

    def matches(self, fx: Mapping[str, Any]) -> bool:
        return (
            str(fx.get("decoder", "")).lower() == "reaeq"
            or "reaeq" in str(fx.get("name", "")).lower()
        )

    def convert(self, fx: Mapping[str, Any], *, slot_idx: int = 0) -> ConvertedStage | None:
        raw_bands = fx.get("active_bands") or fx.get("bands") or ()
        bands = [b for b in raw_bands if isinstance(b, Mapping) and b.get("enabled", True)]
        if not bands:
            return None

        g = GraphBuilder(
            f"reaeq_s{slot_idx}",
            desc="Converted ReaEQ parametric filter cascade",
            category="track",
        )
        init_p: dict[str, float] = {}
        sig = g.input("stereo")
        kept = 0
        for idx, b in enumerate(bands):
            btype = str(b.get("type", "Band")).strip().lower().replace(" ", "")
            mode = _REAEQ_MODE_MAP.get(btype)
            if mode is None:
                continue
            fc0 = _clamp(float(b.get("freq_hz", b.get("freq", 1000.0))), 20.0, 20000.0)
            bw = b.get("bw_oct", b.get("bw"))
            q0 = _clamp(
                float(b["q"])
                if "q" in b
                else (_bw_oct_to_q(float(bw)) if bw is not None else 0.71),
                0.15,
                12.0,
            )
            gain0 = _clamp(float(b.get("gain_db", 0.0)), -18.0, 18.0)

            fc_p = g.param(
                f"b{idx}_fc_hz", f"Band {idx + 1} Freq (Hz)", 20.0, 20000.0, fc0, step=1.0
            )
            q_p = g.param(f"b{idx}_q", f"Band {idx + 1} Q", 0.15, 12.0, q0, step=0.05)
            init_p[f"b{idx}_fc_hz"] = fc0
            init_p[f"b{idx}_q"] = q0
            if mode in ("ls", "hs", "bell"):
                gn_p = g.param(
                    f"b{idx}_gain_db", f"Band {idx + 1} Gain (dB)", -18.0, 18.0, gain0, step=0.1
                )
                init_p[f"b{idx}_gain_db"] = gain0
                sig = g.svf(sig, mode, fc_p, q=q_p, gain_db=gn_p, impl="bq", name=f"b{idx}")
            else:
                sig = g.svf(sig, mode, fc_p, q=q_p, impl="bq", name=f"b{idx}")
            kept += 1

        if kept == 0:
            return None
        return ConvertedStage(
            name="reaeq",
            graph=g.build(sig),
            init_params=init_p,
            source_name=str(fx.get("name", "ReaEQ")),
            slot_idx=slot_idx,
            metadata={"bands": kept},
        )


class ReaCompConverter:
    """Convert non-sidechain decoded ReaComp dicts into `EnvFollower` + `soft_knee_comp` graphs."""

    name = "reacomp"

    def matches(self, fx: Mapping[str, Any]) -> bool:
        return (
            str(fx.get("decoder", "")).lower() == "reacomp"
            or "reacomp" in str(fx.get("name", "")).lower()
        )

    def convert(self, fx: Mapping[str, Any], *, slot_idx: int = 0) -> ConvertedStage | None:
        if fx.get("is_sidechain"):
            return None
        thr0 = _clamp(float(fx.get("thresh_db", -18.0)), -60.0, 0.0)
        rat0 = _clamp(float(fx.get("ratio", 3.0)), 1.0, 20.0)
        att0 = _clamp(float(fx.get("attack_ms", 10.0)), 0.5, 200.0)
        rel0 = _clamp(float(fx.get("release_ms", 120.0)), 10.0, 1500.0)
        knee0 = _clamp(float(fx.get("knee_db", 6.0)), 0.0, 24.0)
        dry0 = _clamp(float(fx.get("dry_db", -120.0)), -120.0, 12.0)
        wet0 = _clamp(float(fx.get("wet_db", 0.0)), -60.0, 12.0)
        det_hp = _clamp(float(fx.get("hpf_hz", 0.0)), 0.0, 2000.0)
        det_lp = _clamp(float(fx.get("lpf_hz", 20000.0)), 500.0, 20000.0)

        g = GraphBuilder(
            f"reacomp_s{slot_idx}",
            desc="Converted ReaComp soft-knee dynamics processor",
            category="track",
        )
        thr = g.param("thresh_db", "Threshold (dB)", -60.0, 0.0, thr0, step=0.5)
        rat = g.param("ratio", "Ratio (:1)", 1.0, 20.0, rat0, step=0.1)
        att = g.param("attack_ms", "Attack (ms)", 0.5, 200.0, att0, step=0.5)
        rel = g.param("release_ms", "Release (ms)", 10.0, 1500.0, rel0, step=1.0)
        wet_db = g.param("wet_db", "Wet (dB)", -60.0, 12.0, wet0, step=0.2)

        slope = g.derive("slope", p_one_minus_inv(rat))
        wet_g = g.derive("wet_g", p_db_to_lin(wet_db))
        dry_lin = 0.0 if dry0 <= -80.0 else 10.0 ** (dry0 / 20.0)

        x = g.input("stereo")
        det = x
        if det_hp >= 25.0:
            det = g.svf(det, "hp2", det_hp, q=0.7071, impl="bq", name="det_hp")
        if det_lp <= 18000.0:
            det = g.svf(det, "lp2", det_lp, q=0.7071, impl="bq", name="det_lp")
        env = g.env_follower(
            det, mode="power", hop=32, att_ms=att, rel_ms=rel, link_expr=1.0, name="env"
        )
        gr = g.gain_curve(
            env,
            curve="soft_knee_comp",
            attrs={
                "thr_db": thr,
                "slope": slope,
                "max_gr_db": 40.0,
                "knee_db": knee0,
                "input_domain": "amp",
            },
            name="gc",
        )
        y_wet = g.mod_gain(x, gr, name="vca")
        out = (
            g.parallel_sum((x, y_wet), (dry_lin, wet_g), name="mix")
            if dry_lin > 1e-4
            else g.gain(y_wet, wet_g, name="wet_lvl")
        )
        init_p = {
            "thresh_db": thr0,
            "ratio": rat0,
            "attack_ms": att0,
            "release_ms": rel0,
            "wet_db": wet0,
        }
        return ConvertedStage(
            name="reacomp",
            graph=g.build(out),
            init_params=init_p,
            source_name=str(fx.get("name", "ReaComp")),
            slot_idx=slot_idx,
        )


class ReaGateConverter:
    """Convert non-sidechain decoded ReaGate dicts onto `stomp_gate`."""

    name = "reagate"

    def matches(self, fx: Mapping[str, Any]) -> bool:
        return (
            str(fx.get("decoder", "")).lower() == "reagate"
            or "reagate" in str(fx.get("name", "")).lower()
        )

    def convert(self, fx: Mapping[str, Any], *, slot_idx: int = 0) -> ConvertedStage | None:
        if fx.get("is_sidechain"):
            return None
        thr0 = _clamp(float(fx.get("thresh_db", -50.0)), -80.0, 0.0)
        rel0 = _clamp(float(fx.get("release_ms", 200.0)), 40.0, 3000.0)
        graph = build_plugin("stomp_gate")
        return ConvertedStage(
            name="reagate",
            graph=graph,
            init_params={
                "gate_thresh_db": thr0,
                "exp_thresh_db": min(0.0, thr0 + 6.0),
                "release_ms": rel0,
            },
            source_name=str(fx.get("name", "ReaGate")),
            slot_idx=slot_idx,
        )


class JsfxVolumeConverter:
    """Convert `utility/volume` and `sstillwell/volscale` JSFX into a learnable `Gain`."""

    name = "jsfx_volume"
    _PATHS = frozenset({"utility/volume", "sstillwell/volscale"})

    def matches(self, fx: Mapping[str, Any]) -> bool:
        jp = str(fx.get("js_path", "")).replace("\\", "/").strip().lower()
        return jp in self._PATHS

    def convert(self, fx: Mapping[str, Any], *, slot_idx: int = 0) -> ConvertedStage | None:
        jp = str(fx.get("js_path", "")).replace("\\", "/").strip().lower()
        toks = _parse_slider_tokens(fx.get("js_sliders") or fx.get("sliders"))
        if "params" in fx:
            gain_db = _extract_js_param(fx, "adjust", "gain", "volume", "scale", default=0.0)
        elif toks:
            gain_db = toks[0] if jp == "utility/volume" else 20.0 * math.log10(max(toks[0], 1e-4))
        else:
            gain_db = 0.0
        gain_db = _clamp(gain_db, -24.0, 24.0)
        g = GraphBuilder(f"vol_s{slot_idx}", desc="Converted JSFX gain trim", category="track")
        p_db = g.param("gain_db", "Gain (dB)", -24.0, 24.0, gain_db, step=0.1)
        x = g.input("stereo")
        return ConvertedStage(
            name="vol_trim",
            graph=g.build(g.gain(x, p_db_to_lin(p_db), name="trim")),
            init_params={"gain_db": gain_db},
            source_name=jp,
            slot_idx=slot_idx,
        )


class JsfxTremoloConverter:
    """Convert `guitar/tremolo` JSFX onto `amp_tremolo`."""

    name = "jsfx_tremolo"

    def matches(self, fx: Mapping[str, Any]) -> bool:
        return str(fx.get("js_path", "")).replace("\\", "/").strip().lower() == "guitar/tremolo"

    def convert(self, fx: Mapping[str, Any], *, slot_idx: int = 0) -> ConvertedStage | None:
        toks = _parse_slider_tokens(fx.get("js_sliders") or fx.get("sliders"))
        rate0 = _extract_js_param(fx, "freq", default=(toks[0] if len(toks) > 0 else 4.0))
        amt_db = _extract_js_param(fx, "amount", default=(toks[1] if len(toks) > 1 else -6.0))
        sep0 = _extract_js_param(fx, "stereo", "sep", default=(toks[2] if len(toks) > 2 else 0.0))
        depth_pct = _clamp((1.0 - 10.0 ** (-abs(amt_db) / 20.0)) * 100.0, 0.0, 100.0)
        graph = build_plugin("amp_tremolo")
        return ConvertedStage(
            name="tremolo",
            graph=graph,
            init_params={
                "rate_hz": _clamp(rate0, 0.1, 25.0),
                "depth_pct": depth_pct,
                "waveform": 0.0,
                "stereo_phase_deg": _clamp(abs(sep0) * 180.0, 0.0, 180.0),
            },
            source_name="guitar/tremolo",
            slot_idx=slot_idx,
        )


class JsfxStereoEnhancerConverter:
    """Convert `loser/stereoEnhancer` JSFX into a learnable M/S side-width graph."""

    name = "jsfx_stereo_enhancer"

    def matches(self, fx: Mapping[str, Any]) -> bool:
        jp = str(fx.get("js_path", "")).replace("\\", "/").strip().lower()
        return jp == "loser/stereoenhancer"

    def convert(self, fx: Mapping[str, Any], *, slot_idx: int = 0) -> ConvertedStage | None:
        toks = _parse_slider_tokens(fx.get("js_sliders") or fx.get("sliders"))
        w_pct = _extract_js_param(
            fx, "width", "high", default=(toks[1] if len(toks) > 1 else 100.0)
        )
        width0 = _clamp(w_pct * 0.01, 0.0, 2.5)
        g = GraphBuilder(
            f"width_s{slot_idx}", desc="Converted stereo width enhancer", category="track"
        )
        p_w = g.param("width", "Stereo Width", 0.0, 2.5, width0, step=0.01)
        x = g.input("stereo")
        ms = g.to_ms(x, name="ms_in")
        mid, side = g.split_ch(ms, name="sp")
        side_g = g.gain(side, p_clamp(p_w, 0.0, 2.5), name="sw")
        out = g.from_ms(g.merge_ch(mid, side_g, channels="ms", name="mg"), name="ms_out")
        return ConvertedStage(
            name="stereo_enhancer",
            graph=g.build(out),
            init_params={"width": width0},
            source_name="loser/stereoEnhancer",
            slot_idx=slot_idx,
        )


class AlchemistJsfxConverter:
    """Convert any `alchemist/*` or `alchemist_gen/*` JSFX directly back into its `DspGraph`."""

    name = "alchemist_jsfx"

    def matches(self, fx: Mapping[str, Any]) -> bool:
        jp = str(fx.get("js_path", "")).replace("\\", "/").strip()
        if not jp.startswith(("alchemist/", "alchemist_gen/")):
            return False
        pname = jp.split("/", 1)[1]
        return pname in PLUGIN_REGISTRY

    def convert(self, fx: Mapping[str, Any], *, slot_idx: int = 0) -> ConvertedStage | None:
        jp = str(fx.get("js_path", "")).replace("\\", "/").strip()
        pname = jp.split("/", 1)[1]
        if pname not in PLUGIN_REGISTRY:
            return None
        graph = build_plugin(pname)
        toks = _parse_slider_tokens(fx.get("js_sliders") or fx.get("sliders"))
        init_p: dict[str, float] = {}
        for p in graph.params:
            idx = p.idx - 1
            if idx < len(toks):
                init_p[p.key] = _clamp(toks[idx], p.lo, p.hi)
            else:
                init_p[p.key] = float(p.default)
        return ConvertedStage(
            name=_slug(pname, "plugin"),
            graph=graph,
            init_params=init_p,
            source_name=jp,
            slot_idx=slot_idx,
        )


def default_fx_converter_registry() -> FxConverterRegistry:
    """Return a fresh `FxConverterRegistry` populated with all built-in REAPER/JSFX converters."""
    reg = FxConverterRegistry()
    reg.register(AlchemistJsfxConverter(), priority=10)
    reg.register(ReaEqConverter(), priority=5)
    reg.register(ReaCompConverter(), priority=5)
    reg.register(ReaGateConverter(), priority=5)
    reg.register(JsfxVolumeConverter(), priority=5)
    reg.register(JsfxTremoloConverter(), priority=5)
    reg.register(JsfxStereoEnhancerConverter(), priority=5)
    return reg
