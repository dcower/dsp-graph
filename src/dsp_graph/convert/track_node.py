"""Differentiable track-FX wrapper (`DspGraphTrackNode`) for mix-graph optimization."""

from __future__ import annotations

import math
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn

from dsp_graph.backends import emit_jsfx as emit_graph_jsfx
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

    def emit_jsfx(
        self,
        effects_dir: str | Path | None = None,
        *,
        sync_includes: bool = True,
        include_src: str | Path | None = None,
    ) -> Path:
        """Emit this node's compiled JSFX to `effects_dir / graph.js_path` and sync runtime includes."""
        eff_root = (
            Path(effects_dir).expanduser().resolve()
            if effects_dir is not None
            else (Path.home() / "Library" / "Application Support" / "REAPER" / "Effects")
        )
        dst = eff_root / self.graph.js_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(emit_graph_jsfx(self.graph), encoding="utf-8")

        if sync_includes:
            candidates: list[Path] = []
            if include_src is not None:
                candidates.append(Path(include_src).expanduser())
            candidates.extend(
                [
                    Path(__file__).resolve().parents[3]
                    / "jsfx"
                    / "alchemist"
                    / "lib_core.jsfx-inc",
                    Path.cwd() / "jsfx" / "alchemist" / "lib_core.jsfx-inc",
                    Path.home()
                    / "Library"
                    / "Application Support"
                    / "REAPER"
                    / "Effects"
                    / "alchemist"
                    / "lib_core.jsfx-inc",
                ]
            )
            inc_src = next((c for c in candidates if c.is_file()), None)
            if inc_src is not None:
                inc_dst = eff_root / "alchemist" / "lib_core.jsfx-inc"
                inc_dst.parent.mkdir(parents=True, exist_ok=True)
                if inc_src.resolve() != inc_dst.resolve() and (
                    not inc_dst.is_file() or inc_dst.read_bytes() != inc_src.read_bytes()
                ):
                    shutil.copy2(inc_src, inc_dst)
        return dst

    def verify_jsfx_parity(
        self,
        audio: np.ndarray,
        *,
        effects_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Compare PyTorch output against emitted JSFX (`ysfx`) on stereo `(N, 2)` audio."""
        from reaper_kit.render.jsfx_host import run_jsfx

        self.emit_jsfx(effects_dir=effects_dir, sync_includes=True)
        x_np = np.asarray(audio, dtype=np.float32)
        if x_np.ndim != 2 or x_np.shape[1] != 2:
            raise ValueError(f"Expected stereo (N, 2) audio, got shape {x_np.shape}")
        with torch.no_grad():
            u_buf = cast(torch.Tensor, self.u_init)
            x_t = torch.from_numpy(np.ascontiguousarray(x_np.T)).unsqueeze(0).to(u_buf.device)
            y_pt = self(x_t)[0].detach().cpu().numpy().T
        op = self.to_recipe_ops(0)[0]
        y_js = np.asarray(
            run_jsfx(str(op["js_path"]), list(op.get("sliders") or ()), x_np, self.sr),
            dtype=np.float32,
        )
        n_f = x_np.shape[0]
        pdc = int(self.graph.pdc_samples)
        if 0 < pdc < n_f:
            y_pt_c = y_pt[: n_f - pdc]
            y_js_c = y_js[pdc:n_f]
        else:
            y_pt_c, y_js_c = y_pt, y_js
        rms_pt = float(np.sqrt(np.mean(y_pt_c**2)) + 1e-12)
        rms_js = float(np.sqrt(np.mean(y_js_c**2)) + 1e-12)
        return {
            "rms_pt": round(rms_pt, 6),
            "rms_js": round(rms_js, 6),
            "d_rms_db": round(20.0 * math.log10(rms_js / rms_pt), 4),
            "pdc": pdc,
            "finite": bool(np.isfinite(y_js).all()),
        }
