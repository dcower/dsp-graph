"""Extensible REAPER / JSFX -> `DspGraph` converter registry and chain composer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

from dsp_graph.core.graph import DspGraph
from dsp_graph.passes.compose import compose_graphs


@dataclass(frozen=True)
class ConvertedStage:
    """One converted FX slot ready for standalone compilation or chain composition."""

    name: str
    graph: DspGraph
    init_params: dict[str, float]
    source_name: str
    slot_idx: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConvertedChain:
    """Serial composition of converted FX slots into a single `DspGraph`."""

    graph: DspGraph
    init_params: dict[str, float]
    stages: tuple[ConvertedStage, ...]
    skipped: tuple[dict[str, Any], ...] = ()


@runtime_checkable
class FxConverter(Protocol):
    """Protocol for converting a decoded REAPER / JSFX FX dict into a `ConvertedStage`."""

    name: str

    def matches(self, fx: Mapping[str, Any]) -> bool: ...

    def convert(self, fx: Mapping[str, Any], *, slot_idx: int = 0) -> ConvertedStage | None: ...


class FxConverterRegistry:
    """Priority-ordered registry mapping decoded REAPER/JSFX FX dicts to `DspGraph`s."""

    def __init__(self) -> None:
        self._entries: list[tuple[int, int, FxConverter]] = []
        self._seq = 0

    def register(self, converter: FxConverter, *, priority: int = 0) -> None:
        """Register an `FxConverter` (higher `priority` is tried first)."""
        self._entries.append((int(priority), self._seq, converter))
        self._seq += 1
        self._entries.sort(key=lambda item: (-item[0], item[1]))

    def list_converters(self) -> tuple[str, ...]:
        """Return registered converter names in resolution order."""
        return tuple(c.name for _, _, c in self._entries)

    def convert_fx(self, fx: Mapping[str, Any], *, slot_idx: int = 0) -> ConvertedStage | None:
        """Convert a single decoded FX dict using the first matching converter."""
        if fx.get("bypassed") or fx.get("offline"):
            return None
        for _, _, conv in self._entries:
            if conv.matches(fx):
                res = conv.convert(fx, slot_idx=slot_idx)
                if res is not None:
                    return res
        return None

    def convert_fx_chain(
        self,
        fx_list: Sequence[Mapping[str, Any]],
        *,
        name: str = "converted_chain",
        js_path: str | None = None,
        desc: str | None = None,
        optimize: bool = True,
        sr: float = 48000.0,
    ) -> ConvertedChain | None:
        """Convert an ordered FX list and compose all matched slots into one `DspGraph`."""
        stages: list[ConvertedStage] = []
        skipped: list[dict[str, Any]] = []
        used_prefixes: dict[str, int] = {}

        for idx, fx in enumerate(fx_list):
            if fx.get("bypassed") or fx.get("offline"):
                continue
            slot = int(fx.get("slot_idx", idx))
            st = self.convert_fx(fx, slot_idx=slot)
            if st is None:
                skipped.append(dict(fx))
                continue
            base = st.name
            cnt = used_prefixes.get(base, 0)
            used_prefixes[base] = cnt + 1
            pfx = base if cnt == 0 else f"{base}_{cnt}"
            stages.append(
                ConvertedStage(
                    name=pfx,
                    graph=st.graph,
                    init_params=dict(st.init_params),
                    source_name=st.source_name,
                    slot_idx=st.slot_idx,
                    metadata=dict(st.metadata),
                )
            )

        if not stages:
            return None

        if len(stages) == 1:
            s0 = stages[0]
            g0 = s0.graph
            if name != "converted_chain" or js_path is not None:
                g0 = replace(
                    g0,
                    name=name,
                    js_path=js_path or f"alchemist_gen/{name}",
                )
            return ConvertedChain(
                graph=g0,
                init_params=dict(s0.init_params),
                stages=(s0,),
                skipped=tuple(skipped),
            )

        composed = compose_graphs(
            [(st.name, st.graph) for st in stages],
            name=name,
            js_path=js_path,
            desc=desc or f"Converted FX chain ({', '.join(st.name for st in stages)})",
            optimize=optimize,
            sr=sr,
        )
        init_all: dict[str, float] = {}
        for st in stages:
            for k, v in st.init_params.items():
                init_all[f"{st.name}_{k}"] = float(v)
        return ConvertedChain(
            graph=composed,
            init_params=init_all,
            stages=tuple(stages),
            skipped=tuple(skipped),
        )
