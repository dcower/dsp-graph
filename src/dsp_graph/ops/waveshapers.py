"""Waveshaper and anti-aliasing op handlers with `@register_shaper` sub-registry."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from dsp_graph._core_helpers.diff_ar_ops import (
    apply_adaa1,
    apply_os2x,
    even_quad_f0,
    even_quad_F1,
    fast_tanh,
    fast_tanh_F1,
    soft_knee_clip,
)
from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, JsfxEmitContext, TorchLowerContext

TorchShaperFn = Callable[..., torch.Tensor]
JsfxShaperFn = Callable[..., None]


@dataclass(frozen=True)
class ShaperEntry:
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


def _shaper_pair(name: str, tfn: TorchShaperFn, jfn: JsfxShaperFn) -> None:
    register_shaper(name, eval_torch=tfn, emit_jsfx=jfn)


def _t_even_quad(z, ad, ctx, *, env_sig=None):
    drv = ctx.eval_val(ad.get("drive", 1.0))
    return even_quad_f0(z * drv) / drv.clamp(min=1e-4)


def _j_even_quad(ad, ctx, *, nid, pairs, lines, **_):
    del nid
    drv = ctx.eel(ad.get("drive", 1.0))
    lines.extend(f"  {yo} = even_f0({xi} * {drv}) / max({drv}, 0.0001);" for xi, yo, _ in pairs)


def _t_fast_tanh(z, ad, ctx, *, env_sig=None):
    drv = ctx.eval_val(ad.get("drive", 1.0))
    return fast_tanh(z * drv) / drv.clamp(min=1e-4)


def _j_fast_tanh(ad, ctx, *, nid, pairs, lines, **_):
    del nid
    drv = ctx.eel(ad.get("drive", 1.0))
    lines.extend(f"  {yo} = fast_tanh({xi} * {drv}) / max({drv}, 0.0001);" for xi, yo, _ in pairs)


def _t_asym_tanh(z, ad, ctx, *, env_sig=None):
    drv = ctx.eval_val(ad.get("drive", 1.0))
    bias = ctx.eval_val(ad.get("bias", 0.0))
    bias_th = fast_tanh(bias)
    if "norm" in ad:
        norm = ctx.eval_val(ad["norm"])
    else:
        denom = torch.clamp(drv * torch.clamp(1.0 - bias_th * bias_th, min=0.25), min=1e-4)
        norm = 1.0 / denom
    return (fast_tanh(z * drv + bias) - bias_th) * norm


def _j_asym_tanh(ad, ctx, *, nid, pairs, lines, **_):
    drv = ctx.eel(ad.get("drive", 1.0))
    bias = ctx.eel(ad.get("bias", 0.0))
    ctx.update_lines.append(f"  {nid}_bth = fast_tanh({bias});")
    if "norm" in ad:
        nrm = ctx.eel(ad["norm"])
    else:
        nrm = f"(1.0 / max({drv} * max(1.0 - {nid}_bth * {nid}_bth, 0.25), 0.0001))"
    ctx.update_lines.append(f"  {nid}_nrm = {nrm};")
    lines.extend(
        f"  {yo} = (fast_tanh({xi} * {drv} + {bias}) - {nid}_bth) * {nid}_nrm;"
        for xi, yo, _ in pairs
    )


def _t_fet_warm(z, ad, ctx, *, env_sig=None):
    k = ctx.eval_val(ad["k"])
    xc = torch.clamp(z, -2.0, 2.0)
    return xc + k * (xc * xc) - 0.12 * k * (xc * xc * xc)


def _j_fet_warm(ad, ctx, *, nid, pairs, lines, **_):
    k_e = ctx.eel(ad["k"])
    for xi, yo, suf in pairs:
        c = f"{nid}_c{suf}"
        lines.append(f"  {c} = max(-2.0, min(2.0, {xi}));")
        lines.append(f"  {yo} = {c} + {k_e} * ({c} * {c}) - 0.12 * {k_e} * ({c} * {c} * {c});")


def _t_quad_warm(z, ad, ctx, *, env_sig=None):
    k = ctx.eval_val(ad["k"])
    xc = torch.clamp(z, -2.0, 2.0)
    return xc + k * (xc * xc)


def _j_quad_warm(ad, ctx, *, nid, pairs, lines, **_):
    k_e = ctx.eel(ad["k"])
    for xi, yo, suf in pairs:
        c = f"{nid}_c{suf}"
        lines.append(f"  {c} = max(-2.0, min(2.0, {xi}));")
        lines.append(f"  {yo} = {c} + {k_e} * ({c} * {c});")


def _t_soft_rect(z, ad, ctx, *, env_sig=None):
    eps = float(ad.get("eps", 4e-6))
    return torch.sqrt(z * z + eps) - math.sqrt(eps)


def _j_soft_rect(ad, ctx, *, nid, pairs, lines, **_):
    del ctx, nid
    eps = float(ad.get("eps", 4e-6))
    eps_e = fmt_num(eps)
    sq_e = fmt_num(math.sqrt(eps))
    lines.extend(f"  {yo} = sqrt({xi} * {xi} + {eps_e}) - {sq_e};" for xi, yo, _ in pairs)


def _t_norm_odd_tanh(z, ad, ctx, *, env_sig=None):
    if env_sig is None:
        raise ValueError("norm_odd_tanh requires env_sig")
    drv = ctx.eval_val(ad.get("drive", 2.8))
    lin_k = ctx.eval_val(ad.get("lin_k", 0.72))
    h_env = torch.clamp(env_sig, min=float(ad.get("env_floor", 0.04)))
    hn = z / h_env
    return (fast_tanh(hn * drv) - lin_k * hn) * h_env


def _j_norm_odd_tanh(ad, ctx, *, nid, pairs, env_var, lines, **_):
    if env_var is None:
        raise ValueError("norm_odd_tanh requires env_var in JSFX emitter")
    drv = ctx.eel(ad.get("drive", 2.8))
    lk = ctx.eel(ad.get("lin_k", 0.72))
    env_fl = fmt_num(float(ad.get("env_floor", 0.04)))
    lines.append(f"  {nid}_he = max({env_var}, {env_fl});")
    for xi, yo, suf in pairs:
        lines.append(f"  {nid}_hn{suf} = {xi} / {nid}_he;")
        lines.append(
            f"  {yo} = (fast_tanh({nid}_hn{suf} * {drv}) - {lk} * {nid}_hn{suf}) * {nid}_he;"
        )


def _t_loudness_shaper_poly(z, ad, ctx, *, env_sig=None):
    c_v = torch.clamp(ctx.eval_val(ad["curve"]) * 0.01, -0.5, 0.5)
    eff = ctx.eval_val(ad["eff"])
    inf_a = 1.5 + c_v
    inf_b = -2.0 * c_v
    inf_c = c_v - 0.5
    inf_d = 0.0625 - 0.25 * c_v + 0.25 * c_v * c_v
    ax = torch.abs(z)
    omx = 1.0 - ax
    y_in = ax * (inf_a + ax * (inf_b + inf_c * ax)) - inf_d * ax * ax * omx * omx
    dx = F.relu(ax - 1.0)
    y_soft = 1.0 + 0.5 * (dx * dx) / (0.5 + dx)
    y_over = torch.where(ctx.eval_val(ad.get("clip_0db", 0.0)) >= 0.5, torch.ones_like(ax), y_soft)
    return z + eff * (torch.sign(z) * torch.where(ax <= 1.0, y_in, y_over) - z)


def _j_loudness_shaper_poly(ad, ctx, *, nid, pairs, lines, **_):
    cv = ctx.eel(ad["curve"])
    eff = ctx.eel(ad["eff"])
    clp = ctx.eel(ad.get("clip_0db", 0.0))
    ctx.update_lines.extend(
        [
            f"  {nid}_cv = max(-0.5, min(0.5, {cv} * 0.01));",
            f"  {nid}_A = 1.5 + {nid}_cv; {nid}_B = -2.0 * {nid}_cv; {nid}_C = {nid}_cv - 0.5;",
            f"  {nid}_D = 0.0625 - 0.25 * {nid}_cv + 0.25 * {nid}_cv * {nid}_cv;",
        ]
    )
    for xi, yo, _ in pairs:
        lines.append(
            f"  {yo} = loudness_shaper_fn({xi}, {eff}, {nid}_A, {nid}_B, {nid}_C, {nid}_D, {clp});"
        )


def _t_asym_tanh_clip(z, ad, ctx, *, env_sig=None):
    sat_amt = ctx.eval_val(ad["sat_amt"])
    sat_drv = ctx.eval_val(ad["sat_drv"])
    sat_bias = ctx.eval_val(ad["sat_bias"])
    sat_bias_th = fast_tanh(sat_bias)
    sat_denom = torch.clamp(
        sat_drv * torch.clamp(1.0 - sat_bias_th * sat_bias_th, min=0.25), min=1e-4
    )
    sat_norm = 1.0 / sat_denom
    ceil_v = ctx.eval_val(ad["clip_ceil"])
    z_sat = (1.0 - sat_amt) * z + sat_amt * (
        (fast_tanh(z * sat_drv + sat_bias) - sat_bias_th) * sat_norm
    )
    knee_v = ceil_v * float(ad.get("knee_ratio", 0.82))
    return z_sat + ctx.eval_val(ad["clip_blend"]) * (soft_knee_clip(z_sat, ceil_v, knee_v) - z_sat)


def _j_asym_tanh_clip(ad, ctx, *, nid, pairs, lines, **_):
    sat_amt = ctx.eel(ad["sat_amt"])
    sat_drv = ctx.eel(ad["sat_drv"])
    sat_bias = ctx.eel(ad["sat_bias"])
    ceil_e = ctx.eel(ad["clip_ceil"])
    clip_blend = ctx.eel(ad["clip_blend"])
    kr_s = fmt_num(float(ad.get("knee_ratio", 0.82)))
    ctx.update_lines.extend(
        [
            f"  {nid}_sat_th = fast_tanh({sat_bias});",
            (
                f"  {nid}_sat_norm = 1.0 / max({sat_drv} * "
                f"max(1.0 - {nid}_sat_th * {nid}_sat_th, 0.25), 0.0001);"
            ),
            f"  {nid}_knee = {ceil_e} * {kr_s};",
        ]
    )
    for xi, yo, suf in pairs:
        zs = f"{nid}_zs{suf}"
        lines.append(
            f"  {zs} = (1.0 - {sat_amt}) * {xi} + {sat_amt} * "
            f"((fast_tanh({xi} * {sat_drv} + {sat_bias}) - {nid}_sat_th) * {nid}_sat_norm);"
        )
        lines.append(
            f"  {yo} = {zs} + {clip_blend} * (soft_knee_clip({zs}, {ceil_e}, {nid}_knee) - {zs});"
        )


def _t_soft_knee_clip(z, ad, ctx, *, env_sig=None):
    ceil_v = ctx.eval_val(ad["ceil"])
    y_c = soft_knee_clip(z, ceil_v, ceil_v * ctx.eval_val(ad.get("knee_ratio", 0.82)))
    if "blend" in ad:
        return z + ctx.eval_val(ad["blend"]) * (y_c - z)
    return y_c


def _j_soft_knee_clip(ad, ctx, *, nid, pairs, lines, guarded=False, default_knee_ratio=None, **_):
    cl = ctx.eel(ad["ceil"])
    dkr = (0.70 if guarded else 0.82) if default_knee_ratio is None else default_knee_ratio
    kr = ctx.eel(ad.get("knee_ratio", dkr))
    if guarded:
        bl = ctx.eel(ad["blend"]) if "blend" in ad else "1.0"
        ctx.update_lines.append(f"  {nid}_cl = {cl}; {nid}_kn = {cl} * {kr};")
        for xi, yo, _ in pairs:
            lines.append(
                f"  {yo} = ({bl} > 0.0001) ? "
                f"({xi} + {bl} * (soft_knee_clip({xi}, {nid}_cl, {nid}_kn) - {xi})) : {xi};"
            )
    elif "blend" in ad:
        bl = ctx.eel(ad["blend"])
        for xi, yo, _ in pairs:
            lines.append(
                f"  {yo} = {xi} + {bl} * (soft_knee_clip({xi}, {cl}, {cl} * {kr}) - {xi});"
            )
    else:
        for xi, yo, _ in pairs:
            lines.append(f"  {yo} = soft_knee_clip({xi}, {cl}, {cl} * {kr});")


def _t_cheb_23(z, ad, ctx, *, env_sig=None):
    if env_sig is None:
        raise ValueError("cheb_23 requires env_sig")
    a2_w = ctx.eval_val(ad.get("a2_w", 0.70))
    env = torch.sqrt(torch.clamp(env_sig, min=1e-12))
    u = torch.clamp(z / (env * 1.41421356 + 3e-4), -1.35, 1.35)
    u2 = u * u
    raw_h = (a2_w * (2.0 * u2) + (1.0 - a2_w) * (u * (4.0 * u2 - 3.0))) * env
    return torch.where(env > 1e-5, raw_h, torch.zeros_like(raw_h))


def _j_cheb_23(ad, ctx, *, nid, pairs, env_var, lines, **_):
    if env_var is None:
        raise ValueError("cheb_23 requires env_var in JSFX emitter")
    a2w = ctx.eel(ad.get("a2_w", 0.70))
    lines.append(f"  {nid}_ev = sqrt(max({env_var}, 0.000000000001));")
    for xi, yo, suf in pairs:
        u = f"{nid}_u{suf}"
        u2 = f"{nid}_u2{suf}"
        lines.extend(
            [
                f"  {nid}_ev > 0.00001 ? (",
                f"    {u} = max(-1.35, min(1.35, {xi} / ({nid}_ev * 1.41421356 + 0.0003)));",
                f"    {u2} = {u} * {u};",
                f"    {yo} = ({a2w} * (2.0 * {u2}) + (1.0 - {a2w}) * ({u} * (4.0 * {u2} - 3.0))) * {nid}_ev;",
                f"  ) : ({yo} = 0.0;);",
            ]
        )


def _t_asym_fet_triode(z, ad, ctx, *, env_sig=None):
    drv = ctx.eval_val(ad["drive"])
    bias_dc = 0.14 * F.relu((drv - 1.0) * 0.5)
    bias_th = fast_tanh(bias_dc)
    sat_norm = 1.0 / torch.clamp(drv * torch.clamp(1.0 - bias_th * bias_th, min=0.40), min=1e-4)
    s_in = z * drv + 0.22 * (drv - 1.0) * z * torch.clamp(torch.abs(z), max=1.0) + bias_dc
    return (fast_tanh(s_in) - bias_th) * sat_norm


def _j_asym_fet_triode(ad, ctx, *, nid, pairs, lines, **_):
    drv = ctx.eel(ad["drive"])
    ctx.update_lines.extend(
        [
            f"  {nid}_drv = max(1.0, {drv}); {nid}_a2 = 0.22 * ({nid}_drv - 1.0);",
            f"  {nid}_bdc = 0.14 * max(0.0, ({nid}_drv - 1.0) * 0.5); {nid}_bth = fast_tanh({nid}_bdc);",
            f"  {nid}_nrm = 1.0 / max({nid}_drv * max(1.0 - {nid}_bth * {nid}_bth, 0.40), 0.0001);",
        ]
    )
    for xi, yo, _ in pairs:
        lines.append(
            f"  {yo} = (fast_tanh({xi} * {nid}_drv + "
            f"{nid}_a2 * {xi} * min(abs({xi}), 1.0) + {nid}_bdc) - {nid}_bth) * {nid}_nrm;"
        )


def _t_triode_tube(z, ad, ctx, *, env_sig=None):
    drv = ctx.eval_val(ad["drive"])
    bias = ctx.eval_val(ad["bias"])
    k_even = ctx.eval_val(ad["k_even"])
    blend = ctx.eval_val(ad["blend"])
    bth = fast_tanh(bias)
    norm = 1.0 / torch.clamp(drv * torch.clamp(1.0 - bth * bth, min=0.25), min=1e-4)
    sat = (fast_tanh(drv * z + bias) - bth) * norm + k_even * even_quad_f0(z)
    return z + blend * (sat - z)


def _j_triode_tube(ad, ctx, *, nid, pairs, lines, guarded=False, **_):
    drv = ctx.eel(ad["drive"])
    bias = ctx.eel(ad["bias"])
    kev = ctx.eel(ad["k_even"])
    bl = ctx.eel(ad["blend"])
    ctx.update_lines.append(f"  {nid}_bth = fast_tanh({bias});")
    ctx.update_lines.append(
        f"  {nid}_nrm = 1.0 / max({drv} * max(1.0 - {nid}_bth * {nid}_bth, 0.25), 0.0001);"
    )
    for xi, yo, _ in pairs:
        expr = (
            f"{xi} + {bl} * (((fast_tanh({drv} * {xi} + {bias}) - {nid}_bth) * "
            f"{nid}_nrm + {kev} * even_f0({xi})) - {xi})"
        )
        if guarded:
            lines.append(f"  {yo} = ({bl} > 0.0001) ? ({expr}) : {xi};")
        else:
            lines.append(f"  {yo} = {expr};")


def _t_pentode_atan(z, ad, ctx, *, env_sig=None):
    drv = ctx.eval_val(ad["drive"])
    blend = ctx.eval_val(ad["blend"])
    return z + blend * (torch.atan(drv * z) / torch.clamp(drv, min=1e-4) - z)


def _j_pentode_atan(ad, ctx, *, nid, pairs, lines, guarded=False, **_):
    drv = ctx.eel(ad["drive"])
    bl = ctx.eel(ad["blend"])
    ctx.update_lines.append(f"  {nid}_idrv = 1.0 / max({drv}, 0.0001);")
    for xi, yo, _ in pairs:
        expr = f"{xi} + {bl} * (atan({drv} * {xi}) * {nid}_idrv - {xi})"
        if guarded:
            lines.append(f"  {yo} = ({bl} > 0.0001) ? ({expr}) : {xi};")
        else:
            lines.append(f"  {yo} = {expr};")


for _n, _t, _j in (
    ("even_quad", _t_even_quad, _j_even_quad),
    ("fast_tanh", _t_fast_tanh, _j_fast_tanh),
    ("asym_tanh", _t_asym_tanh, _j_asym_tanh),
    ("fet_warm", _t_fet_warm, _j_fet_warm),
    ("quad_warm", _t_quad_warm, _j_quad_warm),
    ("soft_rect", _t_soft_rect, _j_soft_rect),
    ("norm_odd_tanh", _t_norm_odd_tanh, _j_norm_odd_tanh),
    ("loudness_shaper_poly", _t_loudness_shaper_poly, _j_loudness_shaper_poly),
    ("asym_tanh_clip", _t_asym_tanh_clip, _j_asym_tanh_clip),
    ("soft_knee_clip", _t_soft_knee_clip, _j_soft_knee_clip),
    ("cheb_23", _t_cheb_23, _j_cheb_23),
    ("asym_fet_triode", _t_asym_fet_triode, _j_asym_fet_triode),
    ("triode_tube", _t_triode_tube, _j_triode_tube),
    ("pentode_atan", _t_pentode_atan, _j_pentode_atan),
):
    _shaper_pair(_n, _t, _j)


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


class WaveshaperBuilderMixin:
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
