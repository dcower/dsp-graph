"""Waveshaper and anti-aliasing op handlers with `@register_shaper` sub-registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.registry import register_op
from dsp_graph.kernels.shapers import (
    apply_adaa1,
    apply_os2x,
    even_quad_f0,
    even_quad_F1,
    fast_tanh,
    fast_tanh_F1,
)
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

TorchShaperFn = Callable[..., torch.Tensor]
JsfxShaperFn = Callable[..., None]


@dataclass(frozen=True)
class ShaperEntry:
    """Registered PyTorch and JSFX implementation pair for a named waveshaper."""

    name: str
    eval_torch: TorchShaperFn
    emit_jsfx: JsfxShaperFn


SHAPER_REGISTRY: dict[str, ShaperEntry] = {}


def register_shaper(name: str, *, eval_torch: TorchShaperFn, emit_jsfx: JsfxShaperFn) -> None:
    """Register a waveshaper primitive for both PyTorch and EEL2 backends."""
    if name in SHAPER_REGISTRY:
        raise ValueError(f"Duplicate shaper registration for {name!r}")
    SHAPER_REGISTRY[name] = ShaperEntry(name=name, eval_torch=eval_torch, emit_jsfx=emit_jsfx)


def eval_shaper_torch(
    z: torch.Tensor,
    kind: str,
    ad: Mapping[str, Any],
    ctx: TorchLowerContext,
    *,
    env_sig: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate a registered waveshaper primitive in PyTorch."""
    entry = SHAPER_REGISTRY.get(kind)
    if entry is None:
        raise ValueError(f"Unsupported waveshaper kind: {kind!r}")
    return entry.eval_torch(z, ad, ctx, env_sig=env_sig)


def emit_shaper_jsfx(
    kind: str,
    ad: Mapping[str, Any],
    ctx: JsfxEmitContext,
    *,
    nid: str,
    pairs: Sequence[tuple[str, str, str]],
    env_var: str | None = None,
    target_lines: list[str] | None = None,
    guarded: bool = False,
    default_knee_ratio: float | None = None,
) -> None:
    """Emit EEL2 code for a registered waveshaper (reused by `Oversample`)."""
    entry = SHAPER_REGISTRY.get(kind)
    if entry is None:
        raise ValueError(f"Unsupported Waveshaper in JSFX emitter: {kind!r}")
    lines = ctx.sample_lines if target_lines is None else target_lines
    entry.emit_jsfx(
        ad,
        ctx,
        nid=nid,
        pairs=pairs,
        env_var=env_var,
        lines=lines,
        guarded=guarded,
        default_knee_ratio=default_knee_ratio,
    )


@register_op("Waveshaper")
class WaveshaperHandler(BaseOpHandler):
    """Memoryless (or envelope-normalized) waveshaper primitive."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        env_sig = ctx.get_sig(node.inputs[1]) if len(node.inputs) > 1 else None
        ad = node.attr_dict()
        ctx.set_out(node, eval_shaper_torch(sig, ad["kind"], ad, ctx, env_sig=env_sig))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        in_tup = ctx.get_vars(node.inputs[0])
        nid = node.id
        if len(in_tup) == 1:
            ol = f"ws_{nid}"
            pairs: tuple[tuple[str, str, str], ...] = ((in_tup[0], ol, ""),)
            out_tup: tuple[str, ...] = (ol,)
        else:
            ol, or_ = f"ws_{nid}_l", f"ws_{nid}_r"
            pairs = ((in_tup[0], ol, "_l"), (in_tup[1], or_, "_r"))
            out_tup = (ol, or_)
        env_var = ctx.get_vars(node.inputs[1])[0] if len(node.inputs) > 1 else None
        emit_shaper_jsfx(
            node.attr("kind"), node.attr_dict(), ctx, nid=nid, pairs=pairs, env_var=env_var
        )
        if ctx.emit_mono_fastpath and len(in_tup) == 2:
            emit_shaper_jsfx(
                node.attr("kind"),
                node.attr_dict(),
                ctx,
                nid=nid,
                pairs=((in_tup[0], ol, "_l"),),
                env_var=env_var,
                target_lines=ctx.mono_sample_lines,
            )
        ctx.set_vars(node, out_tup)


@register_op("AntiAlias")
class AntiAliasHandler(BaseOpHandler):
    """Anti-aliasing wrapper supporting `none`, `adaa1`, and `os2x` HIIR-Kaiser OS."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        policy = ad["policy"]
        shaper = ad["shaper"]
        if policy == "none":
            out = eval_shaper_torch(sig, shaper, ad, ctx)
        elif policy == "adaa1":
            drv = ctx.eval_val(ad.get("drive", 1.0))
            if shaper == "even_quad":
                out = apply_adaa1(sig * drv, even_quad_f0, even_quad_F1) / drv.clamp(min=1e-4)
            elif shaper == "fast_tanh":
                out = apply_adaa1(sig * drv, fast_tanh, fast_tanh_F1) / drv.clamp(min=1e-4)
            elif shaper == "asym_tanh":
                drv_c = drv.clamp(min=1e-4)
                bias = ctx.eval_val(ad.get("bias", 0.0))
                bias_th = fast_tanh(bias)
                if "norm" in ad:
                    norm = ctx.eval_val(ad["norm"])
                else:
                    denom = torch.clamp(
                        drv_c * torch.clamp(1.0 - bias_th * bias_th, min=0.25),
                        min=1e-4,
                    )
                    norm = 1.0 / denom
                out = (
                    apply_adaa1(
                        sig * drv_c + bias,
                        lambda u: fast_tanh(u) - bias_th,
                        lambda u: fast_tanh_F1(u) - bias_th * u,
                    )
                    * norm
                )
            else:
                raise ValueError(f"Unsupported ADAA1 shaper: {shaper!r}")
        elif policy == "os2x":
            out = sig + apply_os2x(sig, lambda z: eval_shaper_torch(z, shaper, ad, ctx) - z)
        else:
            raise ValueError(f"Unsupported AntiAlias policy: {policy!r}")
        ctx.set_out(node, out)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ad = node.attr_dict()
        nid = node.id
        policy = ad["policy"]
        shaper = ad["shaper"]
        ol, or_ = f"aa_{nid}_l", f"aa_{nid}_r"
        if policy == "none":
            emit_shaper_jsfx(shaper, ad, ctx, nid=nid, pairs=((il, ol, "_l"), (ir, or_, "_r")))
        elif policy == "adaa1":
            drv = ctx.eel(ad.get("drive", 1.0))
            ctx.init_clr.append(f"{nid}_shl.xp = 0.0; {nid}_shr.xp = 0.0;")
            if shaper == "asym_tanh":
                bias = ctx.eel(ad.get("bias", 0.0))
                ctx.update_lines.append(f"  {nid}_bth = fast_tanh({bias});")
                if "norm" in ad:
                    nrm = ctx.eel(ad["norm"])
                else:
                    nrm = f"(1.0 / max({drv} * max(1.0 - {nid}_bth * {nid}_bth, 0.25), 0.0001))"
                ctx.update_lines.append(f"  {nid}_nrm = {nrm};")
                ctx.sample_lines.append(
                    f"  {ol} = {nid}_shl.adaa1_asym_tanh({il}, {drv}, {bias}, {nid}_bth, {nid}_nrm);"
                )
                ctx.sample_lines.append(
                    f"  {or_} = {nid}_shr.adaa1_asym_tanh({ir}, {drv}, {bias}, {nid}_bth, {nid}_nrm);"
                )
            else:
                fn_nm = "adaa1_even" if shaper == "even_quad" else "adaa1_fast_tanh"
                ctx.sample_lines.append(
                    f"  {ol} = {nid}_shl.{fn_nm}({il} * {drv}) / max({drv}, 0.0001);"
                )
                ctx.sample_lines.append(
                    f"  {or_} = {nid}_shr.{fn_nm}({ir} * {drv}) / max({drv}, 0.0001);"
                )
        elif policy == "os2x":
            if shaper != "asym_tanh_clip":
                raise ValueError(f"Unsupported os2x shaper: {shaper!r}")
            sat_amt = ctx.eel(ad["sat_amt"])
            sat_drv = ctx.eel(ad["sat_drv"])
            sat_bias = ctx.eel(ad["sat_bias"])
            clip_ceil = ctx.eel(ad["clip_ceil"])
            clip_blend = ctx.eel(ad["clip_blend"])
            kr_s = fmt_num(float(ad.get("knee_ratio", 0.82)))
            ctx.update_lines.extend(
                [
                    f"  {nid}_sat_th = fast_tanh({sat_bias});",
                    (
                        f"  {nid}_sat_norm = 1.0 / max({sat_drv} * "
                        f"max(1.0 - {nid}_sat_th * {nid}_sat_th, 0.25), 0.0001);"
                    ),
                    f"  {nid}_knee = {clip_ceil} * {kr_s};",
                ]
            )
            ctx.helper_fns.append(
                f"function nl2x_{nid}(z) local(ys, yc) (\n"
                f"  {sat_amt} > 0.0001 ? (\n"
                f"    ys = (fast_tanh(z * {sat_drv} + {sat_bias}) - {nid}_sat_th) * {nid}_sat_norm;\n"
                f"    ys = (1.0 - {sat_amt}) * z + {sat_amt} * ys;\n  ) : (ys = z;);\n"
                f"  {clip_blend} > 0.0001 ? (\n"
                f"    yc = soft_knee_clip(ys, {clip_ceil}, {nid}_knee);\n"
                f"    ys + {clip_blend} * (yc - ys);\n  ) : (ys;);\n);"
            )
            ctx.init_clr.append(
                f"{nid}_u1la.s1_clr(); {nid}_u1lb.s1_clr(); {nid}_d1la.s1_clr(); {nid}_d1lb.s1_clr();\n"
                f"{nid}_u1ra.s1_clr(); {nid}_u1rb.s1_clr(); {nid}_d1ra.s1_clr(); {nid}_d1rb.s1_clr();"
            )
            ring = ctx.mem.alloc_stereo_ring(f"osb_{nid}", 4)
            rn, rsz, rmask = ring.name, ring.size, ring.mask
            act = ad.get("active_expr") or f"({sat_amt} > 0.0001 || {clip_blend} > 0.0001)"
            ctx.sample_lines.extend(
                [
                    f"  ({act}) ? (",
                    f"    {nid}_l20 = nl2x_{nid}({nid}_u1la.s1_brA({il})); {nid}_l21 = nl2x_{nid}({nid}_u1lb.s1_brB({il}));",
                    f"    {ol} = 0.5 * ({nid}_d1la.s1_brA({nid}_l21) + {nid}_d1lb.s1_brB({nid}_l20));",
                    f"    {nid}_r20 = nl2x_{nid}({nid}_u1ra.s1_brA({ir})); {nid}_r21 = nl2x_{nid}({nid}_u1rb.s1_brB({ir}));",
                    f"    {or_} = 0.5 * ({nid}_d1ra.s1_brA({nid}_r21) + {nid}_d1rb.s1_brB({nid}_r20));",
                    "  ) : (",
                    f"    {rn}_ri = ({rn}_i + {rsz} - 4) & {rmask};",
                    f"    {ol} = {rn}_l[{rn}_ri]; {or_} = {rn}_r[{rn}_ri];",
                    f"    {rn}_l[{rn}_i] = {il}; {rn}_r[{rn}_i] = {ir}; {rn}_i = ({rn}_i + 1) & {rmask};",
                    "  );",
                ]
            )
        else:
            raise ValueError(f"Unsupported AntiAlias policy in JSFX emitter: {policy!r}")
        ctx.set_vars(node, (ol, or_))


class WaveshaperBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `Waveshaper` and `AntiAlias`."""

    def waveshaper(
        self,
        x: Signal,
        kind: str,
        *,
        attrs: Mapping[str, Any] | None = None,
        env_sig: Signal | None = None,
        name: str | None = None,
    ) -> Signal:
        inps = (x,) if env_sig is None else (x, env_sig)
        return self._add(
            "Waveshaper",
            inps,
            ((x.channels, max(s.pdc for s in inps), name or ""),),
            {"kind": kind, **(attrs or {})},
            name=name,
        )[0]

    def anti_alias(
        self,
        x: Signal,
        *,
        policy: str,
        shaper: str,
        attrs: Mapping[str, Any] | None = None,
        active_expr: str | None = None,
        name: str | None = None,
    ) -> Signal:
        if x.channels != "stereo":
            raise ValueError(f"anti_alias expects stereo signal, got {x.channels}")
        if policy not in ("none", "adaa1", "os2x"):
            raise ValueError(f"Unknown AntiAlias policy {policy!r}")
        add_pdc = 4 if policy == "os2x" else 0
        return self._add(
            "AntiAlias",
            (x,),
            ((x.channels, x.pdc + add_pdc, name or ""),),
            {"policy": policy, "shaper": shaper, "active_expr": active_expr, **(attrs or {})},
            name=name,
        )[0]
