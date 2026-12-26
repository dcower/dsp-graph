"""Passive 3-band analog tube tone stack op (`ToneStack`) and `ToneStackBuilderMixin`.

Implements the exact 3rd-order continuous-time passive FMV 3-band
RC tone stack network (Yeh & Smith, DAFx-06), lowered via bilinear transform to a
differentiable LTI-fusable transfer function in PyTorch and a 3rd-order Direct Form II
Transposed filter in EEL2 JSFX.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val, is_static_val
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.filters_lti import _cache_ctx, _eval_lti_standalone

_TS_KEYS: tuple[str, ...] = (
    "bass",
    "mid",
    "treble",
    "r1",
    "r2",
    "r3",
    "r4",
    "c1",
    "c2",
    "c3",
)


def _eval_fmv_bilinear_torch(
    bass: torch.Tensor,
    mid: torch.Tensor,
    treble: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    r3: torch.Tensor,
    r4: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
    sr_f: float,
    n_fft: int,
    device: torch.device,
) -> torch.Tensor:
    """Exact bilinear-transformed 3rd-order passive FMV tone stack H(z)."""
    # Scale R by 1e-6 and C by 1e6 so s-domain products stay O(1..1e4) even in MPS float32!
    c_dtype = torch.float32 if device.type == "mps" else torch.float64
    r1s = torch.as_tensor(r1, dtype=c_dtype, device=device) * 1e-3
    r2s = torch.as_tensor(r2, dtype=c_dtype, device=device) * 1e-3
    r3s = torch.as_tensor(r3, dtype=c_dtype, device=device) * 1e-3
    r4s = torch.as_tensor(r4, dtype=c_dtype, device=device) * 1e-3
    c1s = torch.as_tensor(c1, dtype=c_dtype, device=device) * 1e3
    c2s = torch.as_tensor(c2, dtype=c_dtype, device=device) * 1e3
    c3s = torch.as_tensor(c3, dtype=c_dtype, device=device) * 1e3
    bp = torch.as_tensor(bass, dtype=c_dtype, device=device).clamp(1e-4, 1.0)
    mp = torch.as_tensor(mid, dtype=c_dtype, device=device).clamp(1e-4, 1.0)
    tp = torch.as_tensor(treble, dtype=c_dtype, device=device).clamp(0.0, 1.0)

    rb = bp * r2s
    rm = mp * r3s
    c12 = c1s * c2s
    c13 = c1s * c3s
    c23 = c2s * c3s
    c123 = c12 * c3s
    rbm = rb + rm
    r14 = r1s + r4s

    b1 = tp * c1s * r1s + (c1s + c2s) * rbm + c3s * rm
    b2 = (
        tp * (c12 + c13) * r1s * r4s
        + c12 * r14 * rbm
        + c13 * (r1s * rm + r4s * rbm + rb * rm)
        + c23 * rb * rm
    )
    b3 = c123 * (tp * r1s * r4s * rb + r14 * rb * rm)

    a0 = torch.ones_like(r1s)
    a1 = c1s * (r1s + rbm) + c2s * (r4s + rbm) + c3s * (r4s + rm)
    a2 = (
        c12 * (r1s * r4s + r14 * rbm)
        + c13 * (r1s * r4s + r1s * rm + r4s * rbm + rb * rm)
        + c23 * (r4s * rb + rb * rm)
    )
    a3 = c123 * (r1s * r4s * rb + r14 * rb * rm)

    k = 2.0 * max(sr_f, 8000.0)
    k2, k3 = k * k, k * k * k
    bk3, bk2, bk1 = b3 * k3, b2 * k2, b1 * k
    ak3, ak2, ak1 = a3 * k3, a2 * k2, a1 * k
    A0 = ak3 + ak2 + ak1 + a0
    B0 = ((bk3 + bk2 + bk1) / A0).to(torch.float32)
    B1 = ((-3.0 * bk3 - bk2 + bk1) / A0).to(torch.float32)
    B2 = ((3.0 * bk3 - bk2 - bk1) / A0).to(torch.float32)
    B3 = ((-bk3 + bk2 - bk1) / A0).to(torch.float32)
    A1 = ((-3.0 * ak3 - ak2 + ak1 + 3.0 * a0) / A0).to(torch.float32)
    A2 = ((3.0 * ak3 - ak2 - ak1 + 3.0 * a0) / A0).to(torch.float32)
    A3 = ((-ak3 + ak2 - ak1 + a0) / A0).to(torch.float32)

    w = (2.0 * math.pi / n_fft) * torch.arange(n_fft // 2 + 1, dtype=torch.float32, device=device)
    z1 = torch.complex(torch.cos(-w), torch.sin(-w))
    z2 = z1 * z1
    z3 = z2 * z1
    return (B0 + B1 * z1 + B2 * z2 + B3 * z3) / (1.0 + A1 * z1 + A2 * z2 + A3 * z3)


@register_op("ToneStack")
class ToneStackOp(BaseOpHandler):
    """Exact 3rd-order passive analog 3-band tube tone stack (`bass`, `mid`, `treble` in `[0, 1]`)."""

    def is_lti_chainable(self, node: DspNode) -> bool:
        return True

    def is_static_lti(self, node: DspNode) -> bool:
        ad = node.attr_dict()
        return all(is_static_val(ad[k]) for k in _TS_KEYS)

    def torch_freqz(
        self, node: DspNode, n_fft: int, ctx: TorchLowerContext, *, sr_override: float | None = None
    ) -> torch.Tensor:
        use_cache, sr_f, ck = _cache_ctx(node, n_fft, ctx, sr_override)
        use_cache = use_cache and self.is_static_lti(node)
        if use_cache and ck in ctx.static_h_cache:
            return ctx.static_h_cache[ck]
        ad = node.attr_dict()
        bass = ctx.eval_val(ad["bass"], sr=sr_f)
        mid = ctx.eval_val(ad["mid"], sr=sr_f)
        treble = ctx.eval_val(ad["treble"], sr=sr_f)
        r1 = ctx.eval_val(ad["r1"], sr=sr_f)
        r2 = ctx.eval_val(ad["r2"], sr=sr_f)
        r3 = ctx.eval_val(ad["r3"], sr=sr_f)
        r4 = ctx.eval_val(ad["r4"], sr=sr_f)
        c1 = ctx.eval_val(ad["c1"], sr=sr_f)
        c2 = ctx.eval_val(ad["c2"], sr=sr_f)
        c3 = ctx.eval_val(ad["c3"], sr=sr_f)
        H = _eval_fmv_bilinear_torch(
            bass, mid, treble, r1, r2, r3, r4, c1, c2, c3, sr_f, n_fft, ctx.device
        )
        if use_cache:
            ctx.static_h_cache[ck] = H
        return H

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        _eval_lti_standalone(self, node, ctx)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid, ad = node.id, node.attr_dict()
        in_tup = ctx.get_vars(node.inputs[0])
        is_mono = len(in_tup) == 1

        bp_e = ctx.eel(ad["bass"])
        mp_e = ctx.eel(ad["mid"])
        tp_e = ctx.eel(ad["treble"])
        r1_e = ctx.eel(ad["r1"])
        r2_e = ctx.eel(ad["r2"])
        r3_e = ctx.eel(ad["r3"])
        r4_e = ctx.eel(ad["r4"])
        c1_e = ctx.eel(ad["c1"])
        c2_e = ctx.eel(ad["c2"])
        c3_e = ctx.eel(ad["c3"])

        if is_mono:
            ctx.init_clr.append(f"{nid}_m.fmv_clr();")
            ctx.update_lines.append(
                f"  {nid}_m.fmv_set({bp_e}, {mp_e}, {tp_e}, {r1_e}, {r2_e}, {r3_e}, {r4_e}, {c1_e}, {c2_e}, {c3_e}, sr_s);"
            )
            ov = f"ts_{nid}"
            ctx.sample_lines.append(f"  {ov} = {nid}_m.fmv_proc({in_tup[0]});")
            ctx.set_vars(node, (ov,))
        else:
            il, ir = in_tup
            ctx.init_clr.append(f"{nid}_l.fmv_clr(); {nid}_r.fmv_clr();")
            ctx.update_lines.extend(
                [
                    f"  {nid}_l.fmv_set({bp_e}, {mp_e}, {tp_e}, {r1_e}, {r2_e}, {r3_e}, {r4_e}, {c1_e}, {c2_e}, {c3_e}, sr_s);",
                    f"  {nid}_r.b0 = {nid}_l.b0; {nid}_r.b1 = {nid}_l.b1; {nid}_r.b2 = {nid}_l.b2; {nid}_r.b3 = {nid}_l.b3;",
                    f"  {nid}_r.a1 = {nid}_l.a1; {nid}_r.a2 = {nid}_l.a2; {nid}_r.a3 = {nid}_l.a3;",
                ]
            )
            ol, or_ = f"ts_{nid}_l", f"ts_{nid}_r"
            l_line = f"  {ol} = {nid}_l.fmv_proc({il});"
            ctx.sample_lines.append(f"{l_line} {or_} = {nid}_r.fmv_proc({ir});")
            if ctx.emit_mono_fastpath:
                ctx.mono_sample_lines.append(l_line)
                ctx.sync_lr_lines.append(
                    f"{nid}_r.z1 = {nid}_l.z1; {nid}_r.z2 = {nid}_l.z2; {nid}_r.z3 = {nid}_l.z3;"
                )
            ctx.set_vars(node, (ol, or_))


class ToneStackBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `ToneStack`."""

    def tone_stack(
        self,
        x: Signal,
        bass: Val | float,
        mid: Val | float,
        treble: Val | float,
        *,
        r1: Val | float = 250_000.0,
        r2: Val | float = 500_000.0,
        r3: Val | float = 25_000.0,
        r4: Val | float = 39_000.0,
        c1: Val | float = 470e-12,
        c2: Val | float = 22e-9,
        c3: Val | float = 22e-9,
        name: str | None = None,
    ) -> Signal:
        """Exact 3rd-order passive analog 3-band tone stack (`bass, mid, treble` in `[0, 1]`)."""
        attrs: dict[str, Any] = {
            "bass": _as_val(bass),
            "mid": _as_val(mid),
            "treble": _as_val(treble),
            "r1": _as_val(r1),
            "r2": _as_val(r2),
            "r3": _as_val(r3),
            "r4": _as_val(r4),
            "c1": _as_val(c1),
            "c2": _as_val(c2),
            "c3": _as_val(c3),
        }
        return self._add("ToneStack", (x,), ((x.channels, x.pdc, name or ""),), attrs, name=name)[0]


__all__ = ["ToneStackBuilderMixin", "ToneStackOp"]
