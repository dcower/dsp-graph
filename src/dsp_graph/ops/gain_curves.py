"""`GainCurve` op + `@register_gain_curve` registry for utility/gating curves."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn.functional as F

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

_TorchCurveFn = Callable[
    [DspNode, Mapping[str, Any], torch.Tensor, float, TorchLowerContext], torch.Tensor
]
_JsfxCurveFn = Callable[[DspNode, Mapping[str, Any], JsfxEmitContext], None]
_JsfxPerChFn = Callable[[str, Mapping[str, Any], str, str, str, str, str, JsfxEmitContext], None]

GAIN_CURVES: dict[str, tuple[_TorchCurveFn, _JsfxCurveFn]] = {}


def _soft_knee_quad(
    x_db: torch.Tensor, slope: torch.Tensor | float, knee_db: float
) -> torch.Tensor:
    """Shared quadratic soft-knee curve core (0 below ``-knee/2``, linear above ``+knee/2``)."""
    if knee_db <= 1e-6:
        return F.relu(x_db) * slope
    hk = 0.5 * knee_db
    quad = slope * torch.pow(torch.clamp(x_db + hk, min=0.0), 2) / (2.0 * knee_db)
    return torch.where(
        x_db <= -hk,
        torch.zeros_like(x_db),
        torch.where(x_db < hk, quad, slope * x_db),
    )


def register_gain_curve(name: str, torch_fn: _TorchCurveFn, jsfx_fn: _JsfxCurveFn) -> None:
    """Register a dual-backend ``GainCurve`` implementation under ``name``."""
    if name in GAIN_CURVES:
        raise ValueError(f"Duplicate GainCurve registration: {name!r}")
    GAIN_CURVES[name] = (torch_fn, jsfx_fn)


def per_ch(fn: _JsfxPerChFn) -> _JsfxCurveFn:
    """Wrap a per-channel JSFX gain-curve emitter to handle mono and stereo inputs."""

    def _emit(node: DspNode, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
        in_tup = ctx.get_vars(node.inputs[0])
        domain = str(ad.get("input_domain", "power"))
        db_const = "ALC_LN10_INV_20" if domain == "amp" else "ALC_LN10_INV_10"
        is_mono = len(in_tup) == 1
        outs: list[str] = []
        for ci, ev in enumerate(in_tup):
            suf = "" if is_mono else ("_l" if ci == 0 else "_r")
            gv = f"gc_{node.id}{suf}"
            lvl = f"log(max({ev}, 0.000000000001)) * {db_const}"
            fn(node.id, ad, suf, gv, ev, lvl, domain, ctx)
            outs.append(gv)
        ctx.set_vars(node, tuple(outs))

    return _emit


def _t_smoothstep_db(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
    del n
    lo = ctx.eval_val(ad["lo_db"])
    hi = ctx.eval_val(ad["hi_db"])
    lvl = e if ad.get("input_domain", "power") == "db" else dbs * torch.log10(e.clamp(min=1e-14))
    u = torch.clamp((lvl - lo) / torch.clamp(hi - lo, min=1.0), 0.0, 1.0)
    y = u * u * (3.0 - 2.0 * u)
    if "depth" in ad:
        dep = ctx.eval_val(ad["depth"])
        y = (1.0 - dep) + dep * y
    if ad.get("bypass_lt") is not None:
        y = torch.where(lo <= ctx.eval_val(ad["bypass_lt"]), torch.ones_like(y), y)
    if "floor" in ad:
        return torch.maximum(ctx.eval_val(ad["floor"]), y)
    return y


def _j_smoothstep_db(
    nid: str,
    ad: Mapping[str, Any],
    suf: str,
    gv: str,
    ev: str,
    lvl: str,
    dom: str,
    ctx: JsfxEmitContext,
) -> None:
    del nid, suf
    lo = ctx.eel(ad["lo_db"])
    hi = ctx.eel(ad["hi_db"])
    src = ev if dom == "db" else lvl
    core = f"fast_smoothstep(({src} - {lo}) / max({hi} - {lo}, 1.0))"
    if "depth" in ad:
        dep = ctx.eel(ad["depth"])
        core = f"((1.0 - {dep}) + {dep} * {core})"
    if ad.get("bypass_lt") is not None:
        core = f"(({lo} <= {ctx.eel(ad['bypass_lt'])}) ? 1.0 : {core})"
    if "floor" in ad:
        ctx.sample_lines.append(f"  {gv} = max({ctx.eel(ad['floor'])}, {core});")
    else:
        ctx.sample_lines.append(f"  {gv} = {core};")


def _t_inv_smoothstep_db(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
    del n
    hi = ctx.eval_val(ad["hi_db"])
    w = ctx.eval_val(ad.get("width_db", 3.0))
    lvl = e if ad.get("input_domain", "power") == "db" else dbs * torch.log10(e.clamp(min=1e-12))
    u = torch.clamp((hi - lvl) / torch.clamp(w, min=1e-4), 0.0, 1.0)
    sm = u * u * (3.0 - 2.0 * u)
    if ad.get("bypass_ge") is not None:
        return torch.where(hi >= ctx.eval_val(ad["bypass_ge"]), torch.ones_like(sm), sm)
    return sm


def _j_inv_smoothstep_db(
    nid: str,
    ad: Mapping[str, Any],
    suf: str,
    gv: str,
    ev: str,
    lvl: str,
    dom: str,
    ctx: JsfxEmitContext,
) -> None:
    del nid, suf
    hi = ctx.eel(ad["hi_db"])
    w = ctx.eel(ad.get("width_db", 3.0))
    src = ev if dom == "db" else lvl
    core = f"fast_smoothstep(({hi} - ({src})) / max({w}, 0.0001))"
    if ad.get("bypass_ge") is not None:
        ctx.sample_lines.append(f"  {gv} = ({hi} >= {ctx.eel(ad['bypass_ge'])}) ? 1.0 : {core};")
    else:
        ctx.sample_lines.append(f"  {gv} = {core};")


def _t_one_plus_scaled(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
    del n, dbs
    return 1.0 + e * ctx.eval_val(ad["scale"])


def _j_one_plus_scaled(
    nid: str,
    ad: Mapping[str, Any],
    suf: str,
    gv: str,
    ev: str,
    lvl: str,
    dom: str,
    ctx: JsfxEmitContext,
) -> None:
    del nid, suf, lvl, dom
    ctx.sample_lines.append(f"  {gv} = 1.0 + {ev} * {ctx.eel(ad['scale'])};")


def _t_db_to_lin(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
    del n, dbs
    return torch.pow(10.0, (e * ctx.eval_val(ad.get("scale", 1.0))) / 20.0)


def _j_db_to_lin(
    nid: str,
    ad: Mapping[str, Any],
    suf: str,
    gv: str,
    ev: str,
    lvl: str,
    dom: str,
    ctx: JsfxEmitContext,
) -> None:
    del nid, suf, lvl, dom
    sc = ctx.eel(ad.get("scale", 1.0))
    ctx.sample_lines.append(f"  {gv} = exp(({ev} * {sc}) * ALC_LN10_20);")


def _t_db_to_m1(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
    del n, dbs
    return torch.pow(10.0, (e * ctx.eval_val(ad.get("scale", 1.0))) / 20.0) - 1.0


def _j_db_to_m1(
    nid: str,
    ad: Mapping[str, Any],
    suf: str,
    gv: str,
    ev: str,
    lvl: str,
    dom: str,
    ctx: JsfxEmitContext,
) -> None:
    del nid, suf, lvl, dom
    sc = ctx.eel(ad.get("scale", 1.0))
    ctx.sample_lines.append(f"  {gv} = exp(({ev} * {sc}) * ALC_LN10_20) - 1.0;")


def _t_linear_ramp(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
    del n, dbs
    off = ctx.eval_val(ad.get("offset", 0.0))
    sc = ctx.eval_val(ad.get("scale", 1.0))
    return torch.clamp((e + off) * sc, float(ad.get("lo", 0.0)), float(ad.get("hi", 1.0)))


def _j_linear_ramp(
    nid: str,
    ad: Mapping[str, Any],
    suf: str,
    gv: str,
    ev: str,
    lvl: str,
    dom: str,
    ctx: JsfxEmitContext,
) -> None:
    from dsp_graph.core.expr_lower import fmt_num

    del nid, suf, lvl, dom
    off = ctx.eel(ad.get("offset", 0.0))
    sc = ctx.eel(ad.get("scale", 1.0))
    lo = fmt_num(float(ad.get("lo", 0.0)))
    hi = fmt_num(float(ad.get("hi", 1.0)))
    ctx.sample_lines.append(f"  {gv} = max({lo}, min({hi}, ({ev} + {off}) * {sc}));")


def _t_exp_gate(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
    del n, dbs
    e_th = torch.pow(10.0, ctx.eval_val(ad["exp_thr_db"]) / 20.0).clamp(min=1e-7)
    g_th = torch.pow(10.0, ctx.eval_val(ad["gate_thr_db"]) / 20.0).clamp(min=1e-7)
    ratio = ctx.eval_val(ad["ratio"]).clamp(min=0.05)
    amp = e.clamp(min=1e-12)
    exp_g = torch.pow((amp / e_th).clamp(min=1e-7, max=1.0), ratio)
    above = (amp >= e_th) & (amp >= g_th)
    gated = amp < g_th
    return torch.where(
        above, torch.ones_like(amp), torch.where(gated, torch.zeros_like(amp), exp_g)
    )


def _j_exp_gate(
    nid: str,
    ad: Mapping[str, Any],
    suf: str,
    gv: str,
    ev: str,
    lvl: str,
    dom: str,
    ctx: JsfxEmitContext,
) -> None:
    del lvl, dom
    eth_v = f"eg_eth_{nid}"
    gth_v = f"eg_gth_{nid}"
    rat_v = f"eg_rat_{nid}"
    if suf in ("", "_l"):
        ctx.update_lines.append(f"  {eth_v} = exp(({ctx.eel(ad['exp_thr_db'])}) * ALC_LN10_20);")
        ctx.update_lines.append(f"  {gth_v} = exp(({ctx.eel(ad['gate_thr_db'])}) * ALC_LN10_20);")
        ctx.update_lines.append(f"  {rat_v} = max(0.05, {ctx.eel(ad['ratio'])});")
    ctx.sample_lines.append(
        f"  {gv} = (({ev} >= {eth_v}) && ({ev} >= {gth_v})) ? 1.0 : "
        f"(({ev} < {gth_v}) ? 0.0 : pow(min(1.0, max(0.0000001, {ev} / max({eth_v}, 0.0000001))), {rat_v}));"
    )


for _name, _tfn, _jfn in (
    ("smoothstep_db", _t_smoothstep_db, per_ch(_j_smoothstep_db)),
    ("inv_smoothstep_db", _t_inv_smoothstep_db, per_ch(_j_inv_smoothstep_db)),
    ("one_plus_scaled", _t_one_plus_scaled, per_ch(_j_one_plus_scaled)),
    ("db_to_lin", _t_db_to_lin, per_ch(_j_db_to_lin)),
    ("db_to_m1", _t_db_to_m1, per_ch(_j_db_to_m1)),
    ("linear_ramp", _t_linear_ramp, per_ch(_j_linear_ramp)),
    ("exp_gate", _t_exp_gate, per_ch(_j_exp_gate)),
):
    register_gain_curve(_name, _tfn, _jfn)


@register_op("GainCurve")
class GainCurveOp(BaseOpHandler):
    """Single- or dual-input gain computer dispatched via `GAIN_CURVES` sub-registry."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ad = node.attr_dict()
        cv = str(ad["curve"])
        entry = GAIN_CURVES.get(cv)
        if entry is None:
            raise ValueError(f"Unsupported GainCurve: {cv!r}")
        e = ctx.get_sig(node.inputs[0])
        dbs = 20.0 if str(ad.get("input_domain", "power")) == "amp" else 10.0
        ctx.set_out(node, entry[0](node, ad, e, dbs, ctx))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        ad = node.attr_dict()
        cv = str(ad["curve"])
        entry = GAIN_CURVES.get(cv)
        if entry is None:
            raise ValueError(f"Unsupported GainCurve in JSFX emitter: {cv!r}")
        entry[1](node, ad, ctx)


class GainCurveBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` method for `GainCurve` nodes."""

    def gain_curve(
        self,
        env_sig: Signal,
        *,
        curve: str,
        attrs: Mapping[str, Any] | None = None,
        env_sig2: Signal | None = None,
        out_channels: str | None = None,
        name: str | None = None,
    ) -> Signal:
        inps = (env_sig,) if env_sig2 is None else (env_sig, env_sig2)
        return self._add(
            "GainCurve",
            inps,
            ((out_channels or env_sig.channels, max(s.pdc for s in inps), name or ""),),
            {"curve": curve, **(attrs or {})},
            name=name,
        )[0]
