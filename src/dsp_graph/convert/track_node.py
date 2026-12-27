"""Differentiable track-FX wrapper (`DspGraphTrackNode`) for mix-graph optimization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import torch
import torch.nn as nn

from dsp_graph.backends.torch_compiler import CompiledDspModule
from dsp_graph.convert.registry import ConvertedChain, ConvertedStage
from dsp_graph.core.graph import DspGraph


class DspGraphTrackNode(nn.Module):
    """Drop-in PyTorch `nn.Module` wrapping a converted `DspGraph` for end-to-end mix training.

    Compatible with mix-graph track FX hooks:
    - Accepts `(2, N)`, `(B, 2, N)`, or `(B, S, 2, N)` stereo tensors.
    - Enforces an optional normalized trust box around initial artist parameter values via
      `project_trust_box()`.
    - Exposes `param_snapshot()`, `param_deltas()`, and `to_recipe_ops(track_idx)`.
    """

    is_dsp_graph_node: bool = True

    def __init__(
        self,
        graph: DspGraph,
        *,
        init_params: Mapping[str, float] | None = None,
        fixed_params: Mapping[str, float] | None = None,
        sr: int = 44100,
        device: torch.device | str = "cpu",
        trust_box_frac: float | None = 0.25,
        source_name: str = "",
        slot_idx: int = 0,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.graph = graph
        self.sr = int(sr)
        self.source_name = str(source_name or graph.name)
        self.slot_idx = int(slot_idx)
        self.trust_box_frac = None if trust_box_frac is None else float(trust_box_frac)
        self.metadata = dict(metadata or {})
        mod = CompiledDspModule(
            graph,
            sr=self.sr,
            device=device,
            fixed_params=fixed_params,
        )
        self.add_module("compiled", mod)
        if init_params:
            valid = {k: float(v) for k, v in init_params.items() if k in mod.keys}
            if valid:
                mod.set_param_values(valid)

        with torch.no_grad():
            u0 = torch.sigmoid(mod.raw_u).detach().clone()
        self.register_buffer("u_init", u0)
        self._init_snapshot: dict[str, float] = self.param_snapshot()

    @property
    def module(self) -> CompiledDspModule:
        return cast(CompiledDspModule, self._modules["compiled"])

    @classmethod
    def from_converted(
        cls,
        converted: ConvertedStage | ConvertedChain,
        *,
        sr: int = 44100,
        device: torch.device | str = "cpu",
        trust_box_frac: float | None = 0.25,
        fixed_params: Mapping[str, float] | None = None,
    ) -> DspGraphTrackNode:
        """Build a `DspGraphTrackNode` directly from a `ConvertedStage` or `ConvertedChain`."""
        src = (
            converted.source_name
            if isinstance(converted, ConvertedStage)
            else ",".join(st.source_name for st in converted.stages)
        )
        slot = converted.slot_idx if isinstance(converted, ConvertedStage) else 0
        meta = (
            converted.metadata
            if isinstance(converted, ConvertedStage)
            else {"stages": [st.name for st in converted.stages]}
        )
        return cls(
            converted.graph,
            init_params=converted.init_params,
            fixed_params=fixed_params,
            sr=sr,
            device=device,
            trust_box_frac=trust_box_frac,
            source_name=src,
            slot_idx=slot,
            metadata=meta,
        )

    def forward(
        self,
        x: torch.Tensor,
        param_overrides: Mapping[str, torch.Tensor | float] | None = None,
    ) -> torch.Tensor:
        was_2d = x.ndim == 2
        x_in = x.unsqueeze(0) if was_2d else x
        y = self.module(x_in, param_overrides=param_overrides)
        return y.squeeze(0) if was_2d else y

    @torch.no_grad()
    def project_trust_box(self) -> None:
        """Clamp raw parameter logits so normalized values stay within `±trust_box_frac` of init."""
        mod = self.module
        if self.trust_box_frac is None or not mod.keys:
            return
        u_init = self.u_init
        if not isinstance(u_init, torch.Tensor):
            return
        u_eps = float(self.graph.u_eps)
        lo_u = (u_init - self.trust_box_frac).clamp(u_eps, 1.0 - u_eps)
        hi_u = (u_init + self.trust_box_frac).clamp(u_eps, 1.0 - u_eps)
        u_cur = torch.sigmoid(mod.raw_u).clamp(lo_u, hi_u)
        mod.raw_u.data.copy_(torch.logit(u_cur))

    def param_snapshot(self) -> dict[str, float]:
        """Return current decoded physical parameter values."""
        mod = self.module
        with torch.no_grad():
            dec = mod.decode()
            return {k: round(float(dec[k].item()), 5) for k in mod.keys}

    def param_deltas(self) -> dict[str, float]:
        """Return per-parameter deltas `(current - initial)` for all learnable knobs."""
        cur = self.param_snapshot()
        return {
            k: round(cur[k] - self._init_snapshot.get(k, cur[k]), 5)
            for k in cur
            if abs(cur[k] - self._init_snapshot.get(k, cur[k])) > 1e-6
        }

    def to_recipe_ops(self, track_idx: int, custom_name: str | None = None) -> list[dict[str, Any]]:
        """Emit REAPER recipe op(s) reflecting the optimized `dsp-graph` plugin state."""
        return [
            self.module.to_recipe_op(
                track=int(track_idx),
                custom_name=custom_name or f"AlchemistGen:{self.graph.name}",
            )
        ]
