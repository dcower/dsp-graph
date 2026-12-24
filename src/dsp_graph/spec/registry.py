"""Lazy plugin-spec registry, slider accessors, and declarative dead-FX rules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dsp_graph.spec.models import DspPluginSpec


def _build_registry_from_dsp_graph() -> dict[str, DspPluginSpec]:
    """Derive all registered ``alchemist/<name>`` specs from ``dsp_graph.plugins``."""
    from dsp_graph.plugins import build_all_plugins, load_all_plugins

    load_all_plugins()
    return {
        f"alchemist/{graph.name}": graph.to_plugin_spec(js_path=f"alchemist/{graph.name}")
        for graph in build_all_plugins().values()
    }


class _LazySpecRegistry(dict[str, DspPluginSpec]):
    """Zero-cycle lazy ``dict`` populated once on first access from ``dsp_graph``."""

    def __init__(self) -> None:
        super().__init__()
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            super().update(_build_registry_from_dsp_graph())
            self._loaded = True

    def __getitem__(self, key: str) -> DspPluginSpec:
        self._ensure_loaded()
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        self._ensure_loaded()
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        self._ensure_loaded()
        return super().__contains__(key)

    def __iter__(self):
        self._ensure_loaded()
        return super().__iter__()

    def __len__(self) -> int:
        self._ensure_loaded()
        return super().__len__()

    def __bool__(self) -> bool:
        self._ensure_loaded()
        return super().__len__() > 0

    def keys(self):
        self._ensure_loaded()
        return super().keys()

    def values(self):
        self._ensure_loaded()
        return super().values()

    def items(self):
        self._ensure_loaded()
        return super().items()

    def copy(self) -> dict[str, DspPluginSpec]:
        self._ensure_loaded()
        return dict(super().items())

    def __repr__(self) -> str:
        self._ensure_loaded()
        return super().__repr__()

    def __eq__(self, other: object) -> bool:
        self._ensure_loaded()
        return super().__eq__(other)

    def __ne__(self, other: object) -> bool:
        self._ensure_loaded()
        return super().__ne__(other)


DSP_PLUGIN_SPECS: dict[str, DspPluginSpec] = _LazySpecRegistry()


def slider_idx0(js_path: str, key: str) -> int:
    """Return the 0-indexed REAPER ``PARMENV`` slider index for ``(js_path, key)``."""
    jp = str(js_path).strip()
    spec = DSP_PLUGIN_SPECS[jp]
    return spec.get_slider(key).idx - 1


def get_slider_val(
    js_path: str,
    sliders: Sequence[float] | None,
    key: str,
    default: float | None = None,
) -> float | None:
    """Read a slider value from ``sliders`` by canonical ``key`` (or ``default`` if absent)."""
    if sliders is None:
        return default
    spec = DSP_PLUGIN_SPECS.get(str(js_path).strip())
    if spec is None:
        return default
    idx0 = spec.get_slider(key).idx - 1
    if 0 <= idx0 < len(sliders):
        return float(sliders[idx0])
    return default


def set_slider_vals(
    op: dict[str, Any],
    updates: Mapping[str, float],
    *,
    delta: bool = False,
    clamp_to_spec: bool = True,
) -> dict[str, Any]:
    """Update ``op["sliders"]`` by canonical slider keys (optionally relative and clamped)."""
    jp = str(op.get("js_path", "")).strip()
    spec = DSP_PLUGIN_SPECS[jp]
    raw_sl = op.get("sliders")
    if raw_sl is None or len(raw_sl) < spec.n_sliders:
        sl = spec.default_sliders()
        if raw_sl is not None:
            for i, v in enumerate(raw_sl[: spec.n_sliders]):
                sl[i] = float(v)
    else:
        sl = [float(v) for v in raw_sl]
    for key, raw_v in updates.items():
        s = spec.get_slider(key)
        idx0 = s.idx - 1
        nv = (sl[idx0] + float(raw_v)) if delta else float(raw_v)
        if clamp_to_spec:
            nv = max(s.min_val, min(s.max_val, nv))
        sl[idx0] = nv
    op["sliders"] = sl
    return op


# Canonical declarative dead/no-op JSFX rules:
#   js_path -> (combinator: "all"|"any", tuple[(key, op, threshold), ...])
# where op in ("le", "abs_le").
DEAD_FX_RULES: Mapping[str, tuple[str, tuple[tuple[str, str, float], ...]]] = {
    "alchemist/split_band_bass": (
        "all",
        (
            ("sub_ratio", "le", 1.03),
            ("grit_pct", "le", 0.5),
            ("clank_db", "abs_le", 0.15),
            ("mud_max_db", "le", 0.2),
        ),
    ),
    "alchemist/console_bus_sat": (
        "all",
        (("sat_pct", "le", 0.5), ("silk_pct", "le", 0.5)),
    ),
    "alchemist/rear_parallel_bus": (
        "all",
        (("wet_db", "le", -50.0),),
    ),
    "alchemist/vca_glue_clip": (
        "all",
        (("ratio", "le", 1.03), ("par_mix_pct", "le", 0.5), ("sat_pct", "le", 0.5)),
    ),
    "alchemist/vocal_serial_deess": (
        "all",
        (("fet_ratio", "le", 1.05), ("opto_cap_db", "le", 0.2), ("deess_max_cut_db", "le", 0.2)),
    ),
    "alchemist/drum_bleed_expander": (
        "any",
        (("ratio", "le", 1.03), ("max_atten_db", "le", 0.2)),
    ),
    "alchemist/ducked_stereo_delay": (
        "all",
        (("wet_mix_pct", "le", 0.5),),
    ),
    "alchemist/djent_lowend_lock": (
        "all",
        (("sub_ratio", "le", 1.03), ("chug_max_db", "le", 0.2)),
    ),
}


def evaluate_dead_fx(op: Mapping[str, Any]) -> str | None:
    """Return a human-readable reason if an ``insert_jsfx`` op is a dead no-op, else ``None``."""
    if not isinstance(op, Mapping) or op.get("op") != "insert_jsfx" or op.get("bypassed"):
        return None
    jp = str(op.get("js_path", "")).strip()
    if jp.startswith("alchemist_gen/"):
        jp = "alchemist/" + jp.split("/", 1)[1]
    rule = DEAD_FX_RULES.get(jp)
    if rule is None:
        return None
    spec = DSP_PLUGIN_SPECS.get(jp)
    sl = op.get("sliders")
    if (
        spec is None
        or not isinstance(sl, Sequence)
        or isinstance(sl, (str, bytes))
        or len(sl) < spec.n_sliders
    ):
        return None
    comb, conds = rule
    matches: list[bool] = []
    parts: list[str] = []
    for key, cmp_op, thr in conds:
        val = float(sl[spec.get_slider(key).idx - 1])
        ok = (abs(val) <= thr) if cmp_op == "abs_le" else (val <= thr)
        matches.append(ok)
        parts.append(f"{key}={val:.2f}")
    is_dead = all(matches) if comb == "all" else any(matches)
    return ", ".join(parts) if is_dead else None


__all__ = [
    "DEAD_FX_RULES",
    "DSP_PLUGIN_SPECS",
    "evaluate_dead_fx",
    "get_slider_val",
    "set_slider_vals",
    "slider_idx0",
]
