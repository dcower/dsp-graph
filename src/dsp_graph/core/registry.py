"""Unified op-handler and plugin registries for `dsp_graph`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from dsp_graph.core.graph import DspGraph, DspNode

if TYPE_CHECKING:
    import torch

    from dsp_graph.ops.base import JsfxEmitContext, TorchLowerContext


@runtime_checkable
class OpHandler(Protocol):
    """Dual-backend lowering & compiler-pass protocol for one `DspNode.op`."""

    op_name: str

    # --- Compiler Pass Metadata Hooks (sensible defaults on BaseOpHandler) ---
    def is_lti_chainable(self, node: DspNode) -> bool: ...
    def is_lti_split(self, node: DspNode) -> bool: ...
    def is_static_lti(self, node: DspNode) -> bool: ...
    def should_bypass_lti(self, node: DspNode, ctx: TorchLowerContext) -> bool: ...
    def extra_fft_tail(self, node: DspNode, ctx: TorchLowerContext) -> int: ...
    def env_batch_key(self, node: DspNode) -> tuple[Any, ...] | None: ...
    def has_dynamic_pdc(self, node: DspNode) -> bool: ...

    # --- PyTorch Backend Hooks ---
    def torch_freqz(
        self,
        node: DspNode,
        n_fft: int,
        ctx: TorchLowerContext,
        *,
        sr_override: float | None = None,
    ) -> torch.Tensor: ...

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None: ...

    def lower_torch_batch(self, nodes: Sequence[DspNode], ctx: TorchLowerContext) -> None: ...

    # --- JSFX Backend Hook ---
    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None: ...


@dataclass(frozen=True)
class PluginEntry:
    name: str
    domain: str
    builder: Callable[[], DspGraph]
    summary: str = ""


OP_REGISTRY: dict[str, OpHandler] = {}
PLUGIN_REGISTRY: dict[str, PluginEntry] = {}


def register_op(op_name: str) -> Callable[[type], type]:
    """Class decorator instantiating and registering an `OpHandler` under `op_name`."""

    def _wrap(cls: type) -> type:
        inst = cls()
        inst.op_name = op_name
        if op_name in OP_REGISTRY:
            raise ValueError(f"Duplicate OpHandler registration for {op_name!r}")
        OP_REGISTRY[op_name] = inst
        return cls

    return _wrap


def get_op_handler(op_name: str) -> OpHandler:
    handler = OP_REGISTRY.get(op_name)
    if handler is None:
        raise KeyError(f"Unregistered DspNode op: {op_name!r} (known: {sorted(OP_REGISTRY)})")
    return handler


def list_ops() -> tuple[str, ...]:
    return tuple(sorted(OP_REGISTRY))


def register_plugin(
    name: str,
    *,
    domain: str,
    summary: str = "",
) -> Callable[[Callable[[], DspGraph]], Callable[[], DspGraph]]:
    """Function decorator registering a `build_<name>() -> DspGraph` plugin builder."""

    def _wrap(fn: Callable[[], DspGraph]) -> Callable[[], DspGraph]:
        if name in PLUGIN_REGISTRY:
            raise ValueError(f"Duplicate plugin registration for {name!r}")
        PLUGIN_REGISTRY[name] = PluginEntry(name=name, domain=domain, builder=fn, summary=summary)
        return fn

    return _wrap


def get_plugin(name: str) -> PluginEntry:
    entry = PLUGIN_REGISTRY.get(name)
    if entry is None:
        raise KeyError(f"Unknown plugin {name!r} (known: {sorted(PLUGIN_REGISTRY)})")
    return entry


def list_plugins(domain: str | None = None) -> tuple[str, ...]:
    return tuple(
        sorted(k for k, v in PLUGIN_REGISTRY.items() if domain is None or v.domain == domain)
    )


def build_plugin(name: str) -> DspGraph:
    return get_plugin(name).builder()


def build_all_plugins(domain: str | None = None) -> dict[str, DspGraph]:
    return {k: PLUGIN_REGISTRY[k].builder() for k in list_plugins(domain=domain)}
