"""Typed single-source-of-truth JSFX plugin and slider specification models."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _slugify_key(label: str, idx: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    if not slug:
        return f"slider{idx}"
    if slug[0].isdigit():
        slug = f"s_{slug}"
    return slug


def _format_like(new_val: float, old_tok: str) -> str:
    """Format ``new_val`` preserving ``old_tok``'s decimal/integer style without losing precision."""
    tok = old_tok.strip()
    if "." in tok:
        decimals = len(tok.split(".", 1)[1])
        cand = f"{new_val:.{decimals}f}"
        if abs(float(cand) - new_val) <= 1e-7:
            return cand
        return f"{new_val:g}"
    if abs(new_val - round(new_val)) <= 1e-7:
        return str(round(new_val))
    return f"{new_val:g}"


@dataclass(frozen=True)
class SliderSpec:
    """Typed specification for one 1-indexed JSFX ``sliderN:`` parameter."""

    idx: int
    name: str
    min_val: float
    max_val: float
    default: float
    key: str = ""

    def __post_init__(self) -> None:
        if int(self.idx) < 1:
            raise ValueError(f"SliderSpec.idx must be >= 1, got {self.idx}")
        if not self.name or not self.name.strip():
            raise ValueError(f"SliderSpec.name must be non-empty for slider{self.idx}")
        if not (
            math.isfinite(self.min_val)
            and math.isfinite(self.max_val)
            and math.isfinite(self.default)
        ):
            raise ValueError(
                f"SliderSpec slider{self.idx} ({self.name}) has non-finite bounds/default"
            )
        if self.min_val > self.max_val:
            raise ValueError(
                f"SliderSpec slider{self.idx} ({self.name}): min_val={self.min_val} > max_val={self.max_val}"
            )
        if not (self.min_val - 1e-6 <= self.default <= self.max_val + 1e-6):
            raise ValueError(
                f"SliderSpec slider{self.idx} ({self.name}): default={self.default} outside [{self.min_val}, {self.max_val}]"
            )
        if not self.key:
            object.__setattr__(self, "key", _slugify_key(self.name, int(self.idx)))
        elif not self.key.isidentifier():
            raise ValueError(
                f"SliderSpec slider{self.idx}: key={self.key!r} must be a valid Python identifier"
            )

    @property
    def index(self) -> int:
        """Return the 1-indexed slider number."""
        return self.idx


@dataclass(frozen=True)
class DspPluginSpec:
    """Single-source-of-truth specification for one compiled JSFX plugin."""

    js_path: str
    sliders: tuple[SliderSpec, ...]
    category: str = "bus"
    module_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.js_path or not self.js_path.strip():
            raise ValueError("DspPluginSpec.js_path must be non-empty")
        if not self.sliders:
            raise ValueError(f"DspPluginSpec({self.js_path}) must define >= 1 slider")
        idxs = [s.idx for s in self.sliders]
        expected = list(range(1, len(self.sliders) + 1))
        if idxs != expected:
            raise ValueError(
                f"DspPluginSpec({self.js_path}) has non-contiguous slider indices: {idxs} != {expected}"
            )
        keys = [s.key for s in self.sliders]
        if len(set(keys)) != len(keys):
            raise ValueError(f"DspPluginSpec({self.js_path}) has duplicate slider keys: {keys}")

    @property
    def n_sliders(self) -> int:
        """Return total number of declared sliders."""
        return len(self.sliders)

    def slider_keys(self) -> tuple[str, ...]:
        """Return ordered canonical Python parameter keys for sliders ``1..N``."""
        return tuple(s.key for s in self.sliders)

    def default_sliders(self) -> list[float]:
        """Return default slider values ordered ``1..N``."""
        return [float(s.default) for s in self.sliders]

    def get_slider(self, name_or_key: str) -> SliderSpec:
        """Look up a ``SliderSpec`` by canonical ``key`` or exact JSFX header ``name``."""
        for s in self.sliders:
            if s.key == name_or_key:
                return s
        for s in self.sliders:
            if s.name == name_or_key:
                return s
        raise KeyError(
            f"{self.js_path}: unknown slider {name_or_key!r}; valid keys: {list(self.slider_keys())}"
        )

    def to_rails(
        self,
        param_names: Sequence[str | tuple[str, str]] | None = None,
        overrides: Mapping[str, tuple[float, float, float]] | None = None,
        *,
        tol: float = 1e-6,
    ) -> tuple[tuple[str, float, float, float], ...]:
        """Return ordered ``(name, lo, hi, init)`` rail tuples derived from ``SliderSpec``."""
        items: Sequence[str | tuple[str, str]] = (
            self.slider_keys() if param_names is None else param_names
        )
        ov_map = dict(overrides or {})
        consumed_ov: set[str] = set()
        rails: list[tuple[str, float, float, float]] = []

        for item in items:
            if isinstance(item, str):
                rail_name, slider_ref = item, item
            elif (
                isinstance(item, tuple) and len(item) == 2 and all(isinstance(x, str) for x in item)
            ):
                rail_name, slider_ref = item
            else:
                raise TypeError(
                    f"{self.js_path}.to_rails: param_names entry must be str or (rail_name, slider_ref), got {item!r}"
                )
            spec = self.get_slider(slider_ref)
            ov_key: str | None = (
                rail_name if rail_name in ov_map else (slider_ref if slider_ref in ov_map else None)
            )
            if ov_key is not None:
                consumed_ov.add(ov_key)
                ov = ov_map[ov_key]
                if not isinstance(ov, Sequence) or isinstance(ov, (str, bytes)) or len(ov) != 3:
                    raise ValueError(
                        f"{self.js_path}.to_rails({rail_name!r}): override must be (lo, hi, init), got {ov!r}"
                    )
                o_lo, o_hi, o_init = float(ov[0]), float(ov[1]), float(ov[2])
                if not (math.isfinite(o_lo) and math.isfinite(o_hi) and math.isfinite(o_init)):
                    raise ValueError(
                        f"{self.js_path}.to_rails({rail_name!r}): non-finite override {(o_lo, o_hi, o_init)}"
                    )
                if o_lo > o_hi:
                    raise ValueError(
                        f"{self.js_path}.to_rails({rail_name!r}): override lo={o_lo} > hi={o_hi}"
                    )
                if not (o_lo - tol <= o_init <= o_hi + tol):
                    raise ValueError(
                        f"{self.js_path}.to_rails({rail_name!r}): override init={o_init} outside [{o_lo}, {o_hi}]"
                    )
                if o_lo < spec.min_val - tol or o_hi > spec.max_val + tol:
                    raise ValueError(
                        f"{self.js_path}.to_rails({rail_name!r}): override [{o_lo}, {o_hi}] exceeds "
                        f"JSFX slider{spec.idx} bounds [{spec.min_val}, {spec.max_val}]"
                    )
                rails.append((rail_name, o_lo, o_hi, o_init))
            else:
                rails.append(
                    (rail_name, float(spec.min_val), float(spec.max_val), float(spec.default))
                )

        unused_ov = sorted(set(ov_map) - consumed_ov)
        if unused_ov:
            raise KeyError(f"{self.js_path}.to_rails: unknown override key(s) {unused_ov}")
        return tuple(rails)

    def pack_sliders(self, **named_values: float) -> list[float]:
        """Build the ordered ``1..N`` slider list by name (omitted sliders use defaults)."""
        by_key = {s.key: i for i, s in enumerate(self.sliders)}
        by_name = {s.name: i for i, s in enumerate(self.sliders)}
        vals = self.default_sliders()
        assigned: set[int] = set()
        tol = 1e-4

        for k, raw_v in named_values.items():
            idx = by_key.get(k)
            if idx is None:
                idx = by_name.get(k)
            if idx is None:
                raise KeyError(
                    f"{self.js_path}.pack_sliders: unknown slider {k!r}; valid keys: {list(by_key)}"
                )
            if idx in assigned:
                raise ValueError(
                    f"{self.js_path}.pack_sliders: duplicate assignment for slider{idx + 1} ({k!r})"
                )
            assigned.add(idx)
            fv = float(raw_v)
            spec = self.sliders[idx]
            if not math.isfinite(fv):
                raise ValueError(
                    f"{self.js_path} slider{spec.idx} ({spec.key}): non-finite value {raw_v!r}"
                )
            if not (spec.min_val - tol <= fv <= spec.max_val + tol):
                raise ValueError(
                    f"{self.js_path} slider{spec.idx} ({spec.key}): {fv} outside [{spec.min_val}, {spec.max_val}]"
                )
            vals[idx] = fv
        return vals

    def validate_sliders(self, values: Sequence[float], *, tol: float = 1e-4) -> list[str]:
        """Validate slider count, finiteness, and ``[min_val, max_val]`` bounds."""
        errors: list[str] = []
        vals = list(values)
        if len(vals) != len(self.sliders):
            errors.append(f"{self.js_path}: slider count {len(vals)} != spec {len(self.sliders)}")
            return errors
        for val, spec in zip(vals, self.sliders, strict=True):
            fv = float(val)
            if not math.isfinite(fv):
                errors.append(
                    f"{self.js_path} slider{spec.idx} ({spec.name}): non-finite value {val!r}"
                )
            elif not (spec.min_val - tol <= fv <= spec.max_val + tol):
                errors.append(
                    f"{self.js_path} slider{spec.idx} ({spec.name}): {fv} outside [{spec.min_val}, {spec.max_val}]"
                )
        return errors

    def sync_jsfx_header(
        self,
        jsfx_root: Path | str | None = None,
        dry_run: bool = True,
        *,
        tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Sync ``sliderN:def<min,max,step>`` lines in the ``.jsfx`` file from this spec."""
        from dsp_graph.spec.jsfx_io import sync_jsfx_header_file

        return sync_jsfx_header_file(self, jsfx_root=jsfx_root, dry_run=dry_run, tol=tol)


def _s(idx: int, key: str, name: str, min_val: float, max_val: float, default: float) -> SliderSpec:
    return SliderSpec(
        idx=idx,
        key=key,
        name=name,
        min_val=float(min_val),
        max_val=float(max_val),
        default=float(default),
    )


def _spec(
    js_path: str,
    rows: Sequence[tuple[int, str, str, float, float, float]],
    *,
    category: str = "bus",
    module_names: tuple[str, ...] = (),
) -> DspPluginSpec:
    return DspPluginSpec(
        js_path=js_path,
        sliders=tuple(_s(*r) for r in rows),
        category=category,
        module_names=module_names,
    )


__all__ = ["DspPluginSpec", "SliderSpec"]
