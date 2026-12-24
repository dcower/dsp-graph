"""`RatioCurve` op + `@register_ratio_curve` sub-registry for all 20 curves + mixin."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn.functional as F

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.registry import register_op
from dsp_graph.kernels.shapers import fast_tanh
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

_TorchRatioFn = Callable[
    [torch.Tensor, torch.Tensor, Mapping[str, Any], TorchLowerContext], torch.Tensor
]
_JsfxRatioFn = Callable[[str, str, str, str, Mapping[str, Any], JsfxEmitContext], None]

RATIO_CURVES: dict[str, tuple[_TorchRatioFn, _JsfxRatioFn]] = {}


def register_ratio_curve(name: str, torch_fn: _TorchRatioFn, jsfx_fn: _JsfxRatioFn) -> None:
    """Register a dual-backend ``RatioCurve`` implementation under ``name``."""
    if name in RATIO_CURVES:
        raise ValueError(f"Duplicate RatioCurve registration: {name!r}")
    RATIO_CURVES[name] = (torch_fn, jsfx_fn)


def _t_corr_guard(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    r_min = ctx.eval_val(ad["min_corr"])
    g_min = ctx.eval_val(ad["min_gain"])
    ratio_max = (1.0 - r_min) / torch.clamp(1.0 + r_min, min=1e-4)
    g2 = (sa.clamp(min=0.0) / sb.clamp(min=1e-12)) * ratio_max
    g_tgt = torch.maximum(g_min, torch.clamp(torch.sqrt(g2.clamp(min=0.0) + 1e-12), max=1.0))
    active = (r_min > float(ad.get("min_corr_eps", 0.005))) & ((sa + sb) > 1e-10)
    return torch.where(active, g_tgt, torch.ones_like(g_tgt))


def _j_corr_guard(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    r_min = ctx.eel(ad["min_corr"])
    g_min = ctx.eel(ad["min_gain"])
    eps = fmt_num(float(ad.get("min_corr_eps", 0.005)))
    ctx.update_lines.append(
        f"  {nid}_rmax = ({r_min} > {eps}) ? ((1.0 - {r_min}) / max(1.0 + {r_min}, 0.0001)) : 999.0;"
    )
    ctx.sample_lines.append(
        f"  (({r_min} > {eps}) && (({sa} + {sb}) > 0.0000000001) && "
        f"({sb} > {nid}_rmax * max({sa}, 0.000000000001))) ? ("
        f"{ov} = max({g_min}, min(1.0, sqrt({nid}_rmax * max({sa}, 0.0) / max({sb}, 0.000000000001))));"
        f") : ({ov} = 1.0;);"
    )


def _t_corr_ramp(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    lo = ctx.eval_val(ad["lo"])
    span = ctx.eval_val(ad.get("span", 0.28))
    corr = (sa - sb) / torch.clamp(sa + sb, min=1e-10)
    return torch.clamp((corr - lo) / torch.clamp(span, min=1e-4), 0.0, 1.0)


def _j_corr_ramp(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid
    lo = ctx.eel(ad["lo"])
    sp = ctx.eel(ad.get("span", 0.28))
    ctx.sample_lines.append(
        f"  {ov} = (({sa} + {sb}) > 0.0000000001) ? "
        f"max(0.0, min(1.0, ((({sa} - {sb}) / max({sa} + {sb}, 0.0000000001)) - {lo}) / max({sp}, 0.0001))) : 0.0;"
    )


def _t_ms_db_ramp(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    thr_db = ctx.eval_val(ad["thr_db"])
    span_db = ctx.eval_val(ad.get("span_db", 3.2))
    ratio_db = 10.0 * torch.log10((sb + 1e-12) / (sa + 1e-12))
    return torch.clamp((thr_db - ratio_db) / torch.clamp(span_db, min=1e-4), 0.0, 1.0)


def _j_ms_db_ramp(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid
    thr = ctx.eel(ad["thr_db"])
    sp = ctx.eel(ad.get("span_db", 3.2))
    ctx.sample_lines.append(
        f"  {ov} = max(0.0, min(1.0, ({thr} - "
        f"(ALC_LN10_INV_10 * log(({sb} + 0.000000000001) / ({sa} + 0.000000000001)))) / max({sp}, 0.0001)));"
    )


def _t_db_diff_smoothstep(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    off = ctx.eval_val(ad["offset_db"])
    w = ctx.eval_val(ad.get("width_db", 3.0))
    diff = 10.0 * torch.log10(sa.clamp(min=1e-12)) - 10.0 * torch.log10(sb.clamp(min=1e-12))
    u = torch.clamp((diff - off) / torch.clamp(w, min=1e-4), 0.0, 1.0)
    sm = u * u * (3.0 - 2.0 * u)
    if ad.get("bypass_lt") is not None:
        return torch.where(off <= ctx.eval_val(ad["bypass_lt"]), torch.ones_like(sm), sm)
    return sm


def _j_db_diff_smoothstep(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid
    off = ctx.eel(ad["offset_db"])
    w = ctx.eel(ad.get("width_db", 3.0))
    diff_expr = (
        f"(ALC_LN10_INV_10 * (log(max({sa}, 0.000000000001)) - log(max({sb}, 0.000000000001))))"
    )
    core = f"fast_smoothstep(({diff_expr} - {off}) / max({w}, 0.0001))"
    if ad.get("bypass_lt") is not None:
        ctx.sample_lines.append(f"  {ov} = ({off} <= {ctx.eel(ad['bypass_lt'])}) ? 1.0 : {core};")
    else:
        ctx.sample_lines.append(f"  {ov} = {core};")


def _t_onset_db(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    thr_db = ctx.eval_val(ad["thr_db"])
    slp = ctx.eval_val(ad.get("slope", 0.48))
    mdb = ctx.eval_val(ad["max_db"])
    sc = 20.0 if str(ad.get("input_domain", "amp")) == "amp" else 10.0
    diff_db = sc * torch.log10((sa + 1e-6) / (sb + 1e-6))
    return torch.minimum(mdb, slp * F.relu(diff_db - thr_db))


def _j_onset_db(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid
    thr = ctx.eel(ad["thr_db"])
    slp = ctx.eel(ad.get("slope", 0.48))
    mdb = ctx.eel(ad["max_db"])
    dbc = "ALC_LN10_INV_20" if str(ad.get("input_domain", "amp")) == "amp" else "ALC_LN10_INV_10"
    ctx.sample_lines.append(
        f"  {ov} = min({mdb}, {slp} * max(0.0, log(({sa} + 0.000001) / ({sb} + 0.000001)) * {dbc} - {thr}));"
    )


def _t_sust_gate(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    del ad, ctx
    return torch.clamp((sa / torch.clamp(sb * 0.85, min=1e-6)) - 0.20, 0.0, 0.8) * 1.25


def _j_sust_gate(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid, ad
    ctx.sample_lines.append(
        f"  {ov} = min(1.0, max(0.0, ({sa} / max({sb} * 0.85, 0.000001)) - 0.20) * 1.25);"
    )


def _t_sust_tail_db(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    diff_db = 10.0 * torch.log10((sa + 1e-12) / (sb + 1e-12))
    return ctx.eval_val(ad["sust_db"]) * fast_tanh(F.relu(diff_db + 1.0) / 4.0)


def _j_sust_tail_db(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid
    sust = ctx.eel(ad["sust_db"])
    ctx.sample_lines.append(
        f"  {ov} = {sust} * fast_tanh(max(0.0, "
        f"log(({sa} + 0.000000000001) / ({sb} + 0.000000000001)) * ALC_LN10_INV_10 + 1.0) * 0.25);"
    )


def _t_weighted_amp(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    wa = ctx.eval_val(ad.get("wa", 1.0))
    wb = ctx.eval_val(ad.get("wb", 1.0))
    return torch.sqrt(torch.clamp(wa * sa + wb * sb, min=1e-12))


def _j_weighted_amp(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid
    wa = ctx.eel(ad.get("wa", 1.0))
    wb = ctx.eel(ad.get("wb", 1.0))
    ctx.sample_lines.append(f"  {ov} = sqrt(max(0.000000000001, {wa} * {sa} + {wb} * {sb}));")


def _t_ms_weighted_amp(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    sk = ctx.eval_val(ad.get("side_k", 1.0))
    return torch.sqrt(torch.clamp(sa * sa + (sk * sb) * (sk * sb), min=1e-12))


def _j_ms_weighted_amp(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid
    sk = ctx.eel(ad.get("side_k", 1.0))
    ctx.sample_lines.append(
        f"  {ov} = sqrt(max(0.000000000001, {sa} * {sa} + ({sk} * {sb}) * ({sk} * {sb})));"
    )


def _t_lfo_stab_gain(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    dband = ctx.eval_val(ad["deadband_db"])
    mup = ctx.eval_val(ad["max_up_db"])
    mdn = ctx.eval_val(ad["max_dn_db"])
    diff_db = 10.0 * torch.log10(sa.clamp(min=1e-12)) - 10.0 * torch.log10(sb.clamp(min=1e-12))
    boost_db = torch.minimum(mup, F.relu(diff_db - dband) * 0.95)
    cut_db = torch.minimum(mdn, F.relu(-diff_db - dband) * 0.85)
    return torch.pow(10.0, (boost_db - cut_db) / 20.0)


def _j_lfo_stab_gain(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    dband = ctx.eel(ad["deadband_db"])
    mup = ctx.eel(ad["max_up_db"])
    mdn = ctx.eel(ad["max_dn_db"])
    ctx.sample_lines.append(
        f"  {nid}_dd = ALC_LN10_INV_10 * (log(max({sa}, 0.000000000001)) - log(max({sb}, 0.000000000001)));"
    )
    ctx.sample_lines.append(
        f"  {ov} = {nid}_dd > {dband} ? exp(min({mup}, ({nid}_dd - {dband}) * 0.95) * ALC_LN10_20) : "
        f"({nid}_dd < -({dband}) ? exp(-min({mdn}, (-{nid}_dd - {dband}) * 0.85) * ALC_LN10_20) : 1.0);"
    )


def _t_crest_spike(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    del ad, ctx
    return torch.clamp((sa / torch.sqrt(sb + 1e-12).clamp(min=1e-5) - 1.6) * 0.45, 0.0, 1.0)


def _j_crest_spike(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid, ad
    ctx.sample_lines.append(
        f"  {ov} = max(0.0, min(1.0, ({sa} / max(sqrt({sb} + 0.000000000001), 0.00001) - 1.6) * 0.45));"
    )


def _t_trig_ratio(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    del ctx
    offset = float(ad.get("offset", -1.50))
    scale = float(ad.get("scale", 0.85))
    return torch.clamp((sa / torch.clamp(sb, min=1e-4) + offset) * scale, 0.0, 1.0)


def _j_trig_ratio(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid
    offset = fmt_num(float(ad.get("offset", -1.50)))
    scale = fmt_num(float(ad.get("scale", 0.85)))
    ctx.sample_lines.append(
        f"  {ov} = max(0.0, min(1.0, ({sa} / max({sb}, 0.0001) + {offset}) * {scale}));"
    )


def _t_adl_u_crest(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    del ad, ctx
    return (sa / (torch.sqrt(sb.clamp(min=1e-12)) + 1e-6) - 2.2387) * 0.7637


def _j_adl_u_crest(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid, ad
    ctx.sample_lines.append(
        f"  {ov} = ({sa} / (sqrt(max({sb}, 0.000000000001)) + 0.000001) - 2.2387) * 0.7637;"
    )


def _t_adl_gamma_sub(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    del ad, ctx
    return torch.where(sb > 0.001, torch.clamp(sa / (sb + 1e-6), max=1.0), torch.zeros_like(sb))


def _j_adl_gamma_sub(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid, ad
    ctx.sample_lines.append(f"  {ov} = {sb} > 0.001 ? min(1.0, {sa} / ({sb} + 0.000001)) : 0.0;")


def _t_adl_beta_blend(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    del ad, ctx
    u = torch.clamp(torch.maximum(sa, (sb - 0.38) * 4.0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _j_adl_beta_blend(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del ad
    ctx.sample_lines.append(f"  {nid}_ur = max(0.0, min(1.0, max({sa}, ({sb} - 0.38) * 4.0)));")
    ctx.sample_lines.append(f"  {ov} = {nid}_ur * {nid}_ur * (3.0 - 2.0 * {nid}_ur);")


def _t_add(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    return ctx.eval_val(ad.get("wa", 1.0)) * sa + ctx.eval_val(ad.get("wb", 1.0)) * sb


def _j_add(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid
    wa = ctx.eel(ad.get("wa", 1.0))
    wb = ctx.eel(ad.get("wb", 1.0))
    ctx.sample_lines.append(f"  {ov} = {wa} * {sa} + {wb} * {sb};")


def _t_lerp_gain(
    sa: torch.Tensor, sb: torch.Tensor, ad: Mapping[str, Any], ctx: TorchLowerContext
) -> torch.Tensor:
    return 1.0 + (ctx.eval_val(ad.get("amt", 1.0)) * sa) * (sb - 1.0)


def _j_lerp_gain(
    nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> None:
    del nid
    amt = ctx.eel(ad.get("amt", 1.0))
    ctx.sample_lines.append(f"  {ov} = 1.0 + ({amt} * {sa}) * ({sb} - 1.0);")


def _j_simple(
    expr_fn: Callable[[str, str, Mapping[str, Any], JsfxEmitContext], str],
) -> _JsfxRatioFn:
    def _emit(
        nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
    ) -> None:
        del nid
        ctx.sample_lines.append(f"  {ov} = {expr_fn(sa, sb, ad, ctx)};")

    return _emit


for _name, _tfn, _jfn in (
    ("corr_guard", _t_corr_guard, _j_corr_guard),
    ("corr_ramp", _t_corr_ramp, _j_corr_ramp),
    ("ms_db_ramp", _t_ms_db_ramp, _j_ms_db_ramp),
    ("db_diff_smoothstep", _t_db_diff_smoothstep, _j_db_diff_smoothstep),
    ("onset_db", _t_onset_db, _j_onset_db),
    ("sust_gate", _t_sust_gate, _j_sust_gate),
    ("sust_tail_db", _t_sust_tail_db, _j_sust_tail_db),
    ("weighted_amp", _t_weighted_amp, _j_weighted_amp),
    ("ms_weighted_amp", _t_ms_weighted_amp, _j_ms_weighted_amp),
    ("lfo_stab_gain", _t_lfo_stab_gain, _j_lfo_stab_gain),
    ("crest_spike", _t_crest_spike, _j_crest_spike),
    ("trig_ratio", _t_trig_ratio, _j_trig_ratio),
    ("mul", lambda sa, sb, ad, ctx: sa * sb, _j_simple(lambda sa, sb, ad, ctx: f"{sa} * {sb}")),
    ("add", _t_add, _j_add),
    ("lerp_gain", _t_lerp_gain, _j_lerp_gain),
    (
        "one_minus_mul",
        lambda sa, sb, ad, ctx: (1.0 - sa) * (1.0 - sb),
        _j_simple(lambda sa, sb, ad, ctx: f"(1.0 - {sa}) * (1.0 - {sb})"),
    ),
    (
        "gate_bypass",
        lambda sa, sb, ad, ctx: sa * sb,
        _j_simple(lambda sa, sb, ad, ctx: f"{sa} * {sb}"),
    ),
    ("adl_u_crest", _t_adl_u_crest, _j_adl_u_crest),
    ("adl_gamma_sub", _t_adl_gamma_sub, _j_adl_gamma_sub),
    ("adl_beta_blend", _t_adl_beta_blend, _j_adl_beta_blend),
):
    register_ratio_curve(_name, _tfn, _jfn)


@register_op("RatioCurve")
class RatioCurveOp(BaseOpHandler):
    """Dual-input ratio, correlation, onset, and control combiner via `RATIO_CURVES`."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ad = node.attr_dict()
        cv = str(ad["curve"])
        entry = RATIO_CURVES.get(cv)
        if entry is None:
            raise ValueError(f"Unsupported RatioCurve: {cv!r}")
        sig_a = ctx.get_sig(node.inputs[0])
        sig_b = ctx.get_sig(node.inputs[1])
        ctx.set_out(node, entry[0](sig_a, sig_b, ad, ctx))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        ad = node.attr_dict()
        cv = str(ad["curve"])
        entry = RATIO_CURVES.get(cv)
        if entry is None:
            raise ValueError(f"Unsupported RatioCurve in JSFX emitter: {cv!r}")
        ov = f"rc_{node.id}"
        va = ctx.get_vars(node.inputs[0])[0]
        vb = ctx.get_vars(node.inputs[1])[0]
        entry[1](node.id, ov, va, vb, ad, ctx)
        ctx.set_vars(node, (ov,))


class RatioCurveBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` method for `RatioCurve` nodes."""

    def ratio_curve(
        self,
        sig_a: Signal,
        sig_b: Signal,
        *,
        curve: str,
        attrs: Mapping[str, Any] | None = None,
        name: str | None = None,
    ) -> Signal:
        return self._add(
            "RatioCurve",
            (sig_a, sig_b),
            (("ctrl_mono", max(sig_a.pdc, sig_b.pdc), name or ""),),
            {"curve": curve, **(attrs or {})},
            name=name,
        )[0]
