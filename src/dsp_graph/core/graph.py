"""Immutable DAG IR (`Signal`, `DspNode`, `DspGraph`) and op-agnostic `CoreGraphBuilder`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dsp_graph._core_helpers.dsp_plugin_spec import DspPluginSpec
from dsp_graph.core.params import Param, Val, _as_val, p_param, p_ref

VALID_CHANNELS = frozenset(
    {"mono", "stereo", "ms", "ctrl_mono", "ctrl_stereo", "spec_stereo", "spec_ctrl"}
)


@dataclass(frozen=True)
class Signal:
    """Typed edge handle referencing one output port of a `DspNode`."""

    node_id: str
    port: int
    channels: str
    pdc: int
    name: str = ""

    def __post_init__(self) -> None:
        if self.channels not in VALID_CHANNELS:
            raise ValueError(
                f"Invalid channel layout {self.channels!r}; expected one of {sorted(VALID_CHANNELS)}"
            )
        if int(self.pdc) < 0:
            raise ValueError(f"Signal PDC must be >= 0, got {self.pdc}")


@dataclass(frozen=True)
class DspNode:
    """Immutable primitive node inside a `DspGraph` DAG."""

    id: str
    op: str
    inputs: tuple[Signal, ...]
    attrs: tuple[tuple[str, Any], ...] = ()
    outputs: tuple[Signal, ...] = ()

    def attr(self, key: str, default: Any = None) -> Any:
        for k, v in self.attrs:
            if k == key:
                return v
        return default

    def attr_dict(self) -> dict[str, Any]:
        return dict(self.attrs)


@dataclass(frozen=True)
class DspGraph:
    """Immutable verified DAG definition for a single dual-backend DSP plugin."""

    name: str
    desc: str
    js_path: str
    category: str
    params: tuple[Param, ...]
    derived: tuple[tuple[str, Val], ...]
    nodes: tuple[DspNode, ...]
    output: Signal
    bypass_cond: tuple[str, ...] = ()
    pdc_samples: int = 0
    has_sidechain: bool = False
    u_eps: float = 0.0002
    comments: tuple[str, ...] = ()
    extra_meta: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        idxs = [p.idx for p in self.params]
        if idxs != list(range(1, len(self.params) + 1)):
            raise ValueError(f"DspGraph({self.name}): non-contiguous param indices {idxs}")
        keys = [p.key for p in self.params]
        if len(set(keys)) != len(keys):
            raise ValueError(f"DspGraph({self.name}): duplicate param keys {keys}")
        node_map: dict[str, DspNode] = {}
        for n in self.nodes:
            if n.id in node_map:
                raise ValueError(f"DspGraph({self.name}): duplicate node id {n.id!r}")
            for inp in n.inputs:
                if inp.node_id not in node_map:
                    raise ValueError(
                        f"DspGraph({self.name}): node {n.id!r} references unknown or forward (cyclic) node {inp.node_id!r}"
                    )
            node_map[n.id] = n
        if self.output.node_id not in node_map:
            raise ValueError(
                f"DspGraph({self.name}): output references unknown node {self.output.node_id!r}"
            )

    def param_map(self) -> dict[str, Param]:
        return {p.key: p for p in self.params}

    def derived_map(self) -> dict[str, Val]:
        return dict(self.derived)

    def node_map(self) -> dict[str, DspNode]:
        return {n.id: n for n in self.nodes}

    def consumer_counts(self) -> dict[tuple[str, int], int]:
        counts: dict[tuple[str, int], int] = {}
        for n in self.nodes:
            for inp in n.inputs:
                k = (inp.node_id, inp.port)
                counts[k] = counts.get(k, 0) + 1
        out_k = (self.output.node_id, self.output.port)
        counts[out_k] = counts.get(out_k, 0) + 1
        return counts

    def to_plugin_spec(
        self,
        js_path: str | None = None,
        module_names: tuple[str, ...] = (),
    ) -> DspPluginSpec:
        """Auto-export SSOT `DspPluginSpec` matching `_core_helpers/dsp_plugin_spec.py`."""
        return DspPluginSpec(
            js_path=js_path or self.js_path,
            sliders=tuple(p.to_slider_spec() for p in self.params),
            category=self.category,
            module_names=module_names,
        )

    def to_rails(self) -> tuple[tuple[str, float, float, float], ...]:
        """Return PyTorch `BoundedParamModule` rails directly from declared `Param`s."""
        return tuple(p.to_rail() for p in self.params)


def _norm_attrs(attrs: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    items: list[tuple[str, Any]] = []
    for k, v in attrs.items():
        if isinstance(v, list):
            v = tuple(v)
        elif isinstance(v, dict):
            v = tuple(sorted(v.items()))
        items.append((k, v))
    return tuple(items)


class CoreGraphBuilder:
    """Minimal op-agnostic DAG builder subclassed by `builder.GraphBuilder`."""

    def __init__(
        self,
        name: str,
        *,
        desc: str,
        js_path: str | None = None,
        category: str = "bus",
        u_eps: float = 0.0002,
        comments: Sequence[str] = (),
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.name = str(name)
        self.desc = str(desc)
        self.js_path = str(js_path or f"alchemist_gen/{name}")
        self.category = str(category)
        self.u_eps = float(u_eps)
        self.comments = tuple(str(c) for c in comments)
        self.extra_meta = tuple((str(k), v) for k, v in (meta or {}).items())
        self._params: list[Param] = []
        self._derived: list[tuple[str, Val]] = []
        self._nodes: list[DspNode] = []
        self._counter: dict[str, int] = {}
        self._bypass_cond: tuple[str, ...] = ()
        self._has_sc = False

    def _nid(self, prefix: str) -> str:
        c = self._counter.get(prefix, 0)
        self._counter[prefix] = c + 1
        return f"{prefix}_{c}" if c > 0 else prefix

    def _add(
        self,
        op: str,
        inputs: Sequence[Signal],
        out_specs: Sequence[tuple[str, int, str]],
        attrs: Mapping[str, Any] | None = None,
        *,
        name: str | None = None,
    ) -> tuple[Signal, ...]:
        nid = name or self._nid(op)
        outs = tuple(
            Signal(node_id=nid, port=i, channels=ch, pdc=int(pdc), name=nm or nid)
            for i, (ch, pdc, nm) in enumerate(out_specs)
        )
        self._nodes.append(
            DspNode(
                id=nid,
                op=op,
                inputs=tuple(inputs),
                attrs=_norm_attrs(attrs or {}),
                outputs=outs,
            )
        )
        return outs

    def spawn_sub_builder(self, suffix: str = "os", *, desc: str = "") -> CoreGraphBuilder:
        """Spawn a child builder of the same concrete subclass (`GraphBuilder`) with zero cycle."""
        return type(self)(
            f"{self.name}_{suffix}",
            desc=desc or f"Subgraph for {self.name}",
            category=self.category,
        )

    def mark_sidechain(self) -> None:
        self._has_sc = True

    def param(
        self,
        key: str,
        label: str,
        lo: float,
        hi: float,
        default: float,
        *,
        step: float = 0.1,
        unit_scale: float = 1.0,
        torch_init: float | None = None,
        torch_lo: float | None = None,
        torch_hi: float | None = None,
        learnable: bool = True,
        enum_labels: Sequence[str] | None = None,
    ) -> Val:
        p = Param(
            idx=len(self._params) + 1,
            key=key,
            label=label,
            lo=float(lo),
            hi=float(hi),
            default=float(default),
            step=float(step),
            unit_scale=float(unit_scale),
            torch_init=torch_init,
            torch_lo=torch_lo,
            torch_hi=torch_hi,
            learnable=bool(learnable),
            enum_labels=tuple(str(x) for x in enum_labels) if enum_labels is not None else None,
        )
        self._params.append(p)
        return p_param(key)

    def derive(self, key: str, expr: Val | float) -> Val:
        if not key.isidentifier():
            raise ValueError(f"Derived key must be a valid Python identifier, got {key!r}")
        if any(k == key for k, _ in self._derived):
            raise ValueError(f"Duplicate derived key {key!r}")
        self._derived.append((key, _as_val(expr)))
        return p_ref(key)

    def bypass_when(self, *conds: str) -> None:
        self._bypass_cond = tuple(str(c) for c in conds)

    def build(self, output: Signal) -> DspGraph:
        return DspGraph(
            name=self.name,
            desc=self.desc,
            js_path=self.js_path,
            category=self.category,
            params=tuple(self._params),
            derived=tuple(self._derived),
            nodes=tuple(self._nodes),
            output=output,
            bypass_cond=self._bypass_cond,
            pdc_samples=int(output.pdc),
            has_sidechain=self._has_sc,
            u_eps=self.u_eps,
            comments=self.comments,
            extra_meta=self.extra_meta,
        )
