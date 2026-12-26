"""Shared lowering contexts and default `BaseOpHandler` for `dsp_graph/ops/`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from dsp_graph.core.expr_lower import eval_val_torch, val_to_eel
from dsp_graph.core.graph import DspGraph, DspNode, Signal
from dsp_graph.passes.eel_allocator import EelMemAllocator
from dsp_graph.passes.lti_fusion import FusedLTIPlan

if TYPE_CHECKING:

    class BuilderMixinBase:
        """Type-checking host surface implemented by `GraphBuilder`."""

        name: str
        desc: str
        js_path: str
        category: str
        _nodes: list[DspNode]

        def _nid(self, prefix: str) -> str: ...
        def _add(
            self,
            op: str,
            inputs: Sequence[Signal],
            out_specs: Sequence[tuple[str, int, str]],
            attrs: Mapping[str, Any] | None = None,
            *,
            name: str | None = None,
        ) -> tuple[Signal, ...]: ...
        def mark_sidechain(self) -> None: ...
        def spawn_sub_builder(self, suffix: str = "os", *, desc: str = "") -> Any: ...
        def input(self, channels: str = "stereo", *, name: str = "in") -> Signal: ...
else:
    BuilderMixinBase = object


@dataclass
class OpContext:
    """Base metadata shared across lowering contexts."""

    graph: DspGraph


@dataclass
class TorchLowerContext(OpContext):
    """Per-forward-pass execution context passed to `OpHandler.lower_torch`."""

    x_in: torch.Tensor
    key_in: torch.Tensor | None
    sr: float
    batch_size: int
    n_samples: int
    n_fft: int
    device: torch.device
    params: Mapping[str, torch.Tensor]
    derived: Mapping[str, torch.Tensor]
    ar_backend: str
    fusion_plan: FusedLTIPlan | None
    static_h_cache: dict[tuple[str, int, str], torch.Tensor]
    env_vals: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict)
    rfft_cache: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict)
    sr_override: float | None = None
    use_oversampling: bool = True
    max_os_factor: int | None = None
    param_overrides: Mapping[str, torch.Tensor] | None = None

    def get_sig(self, sig: Signal) -> torch.Tensor:
        return self.env_vals[(sig.node_id, sig.port)]

    def set_out(self, node: DspNode, val: torch.Tensor, port: int = 0) -> None:
        self.env_vals[(node.id, port)] = val

    def eval_val(self, expr: Any, *, sr: float | None = None) -> torch.Tensor:
        sr_f = float(self.sr if sr is None else sr)
        eff_params = (
            {**self.params, **self.param_overrides} if self.param_overrides else self.params
        )
        return eval_val_torch(expr, eff_params, self.derived, sr_f, self.device)

    def get_rfft(self, sig: Signal) -> torch.Tensor:
        key = (sig.node_id, sig.port)
        sp = self.rfft_cache.get(key)
        if sp is None:
            sp = torch.fft.rfft(self.env_vals[key], n=self.n_fft, dim=-1)
            if self.fusion_plan is not None and key in self.fusion_plan.shared_rfft_groups:
                self.rfft_cache[key] = sp
        return sp

    def spawn_sub_context(
        self,
        *,
        x_in: torch.Tensor,
        sr: float,
        n_fft: int,
    ) -> TorchLowerContext:
        """Create an isolated child context for `Oversample` subgraphs."""
        return TorchLowerContext(
            graph=self.graph,
            x_in=x_in,
            key_in=None,
            sr=float(sr),
            batch_size=int(x_in.shape[0]),
            n_samples=int(x_in.shape[-1]),
            n_fft=int(n_fft),
            device=self.device,
            params=self.params,
            derived=self.derived,
            ar_backend=self.ar_backend,
            fusion_plan=None,
            static_h_cache=self.static_h_cache,
            sr_override=float(sr),
            use_oversampling=self.use_oversampling,
            max_os_factor=self.max_os_factor,
            param_overrides=self.param_overrides,
        )


@dataclass
class JsfxEmitContext(OpContext):
    """Mutable emission accumulator passed to `OpHandler.emit_jsfx`."""

    param_sliders: Mapping[str, int]
    mem: EelMemAllocator
    init_clr: list[str] = field(default_factory=list)
    extra_init_lines: list[str] = field(default_factory=list)
    update_lines: list[str] = field(default_factory=list)
    helper_fns: list[str] = field(default_factory=list)
    sample_lines: list[str] = field(default_factory=list)
    emit_mono_fastpath: bool = False
    mono_sample_lines: list[str] = field(default_factory=list)
    sync_lr_lines: list[str] = field(default_factory=list)
    sig_vars: dict[tuple[str, int], tuple[str, ...]] = field(default_factory=dict)
    # Op-family private compile-time state (e.g. ctx.ext["stft"], ctx.ext["spec_ctrl"])
    ext: dict[str, dict[str, Any]] = field(default_factory=dict)

    def get_vars(self, sig: Signal) -> tuple[str, ...]:
        return self.sig_vars[(sig.node_id, sig.port)]

    def set_vars(self, node: DspNode, vars_tup: tuple[str, ...], port: int = 0) -> None:
        self.sig_vars[(node.id, port)] = vars_tup

    def eel(self, expr: Any) -> str:
        return val_to_eel(expr, self.param_sliders)

    def ns(self, family: str) -> dict[str, Any]:
        return self.ext.setdefault(family, {})


class BaseOpHandler:
    """Default mixin implementation of `OpHandler` — subclasses override only what they need."""

    op_name: str = ""
    supports_batched_params: bool = True

    def is_lti_chainable(self, node: DspNode) -> bool:
        return False

    def is_lti_split(self, node: DspNode) -> bool:
        return False

    def is_static_lti(self, node: DspNode) -> bool:
        return False

    def should_bypass_lti(self, node: DspNode, ctx: TorchLowerContext) -> bool:
        return False

    def extra_fft_tail(self, node: DspNode, ctx: TorchLowerContext) -> int:
        return 0

    def env_batch_key(self, node: DspNode) -> tuple[Any, ...] | None:
        return None

    def has_dynamic_pdc(self, node: DspNode) -> bool:
        return False

    def torch_freqz(
        self,
        node: DspNode,
        n_fft: int,
        ctx: TorchLowerContext,
        *,
        sr_override: float | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(f"{self.op_name} is not an LTI frequency-response op")

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        raise NotImplementedError(f"{self.op_name} missing lower_torch")

    def lower_torch_batch(self, nodes: Sequence[DspNode], ctx: TorchLowerContext) -> None:
        for n in nodes:
            self.lower_torch(n, ctx)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        raise NotImplementedError(f"{self.op_name} missing emit_jsfx")
