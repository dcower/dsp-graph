"""`RatioCurve` op + `@register_ratio_curve` sub-registry for all 20 curves + mixin."""
from __future__ import annotations

from typing import Any, Callable, Mapping

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, JsfxEmitContext, TorchLowerContext

_TorchRatioFn = Callable[[Any, Any, Mapping[str, Any], TorchLowerContext], Any]
_JsfxRatioFn = Callable[[str, str, str, str, Mapping[str, Any], JsfxEmitContext], None]

RATIO_CURVES: dict[str, tuple[_TorchRatioFn, _JsfxRatioFn]] = {}


def register_ratio_curve(name: str, torch_fn: _TorchRatioFn, jsfx_fn: _JsfxRatioFn) -> None:
    if name in RATIO_CURVES:
        raise ValueError(f"Duplicate RatioCurve registration: {name!r}")
    RATIO_CURVES[name] = (torch_fn, jsfx_fn)


def _t_corr_guard(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch

    r_min, g_min = ctx.eval_val(ad["min_corr"]), ctx.eval_val(ad["min_gain"])
    ratio_max = (1.0 - r_min) / torch.clamp(1.0 + r_min, min=1e-4)
    g2 = (sa.clamp(min=0.0) / sb.clamp(min=1e-12)) * ratio_max
    g_tgt = torch.maximum(g_min, torch.clamp(torch.sqrt(g2.clamp(min=0.0) + 1e-12), max=1.0))
    active = (r_min > float(ad.get("min_corr_eps", 0.005))) & ((sa + sb) > 1e-10)
    return torch.where(active, g_tgt, torch.ones_like(g_tgt))


def _j_corr_guard(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    r_min, g_min = ctx.eel(ad["min_corr"]), ctx.eel(ad["min_gain"])
    eps = fmt_num(float(ad.get("min_corr_eps", 0.005)))
    ctx.update_lines.append(f"  {nid}_rmax = ({r_min} > {eps}) ? ((1.0 - {r_min}) / max(1.0 + {r_min}, 0.0001)) : 999.0;")
    ctx.sample_lines.append(
        f"  (({r_min} > {eps}) && (({sa} + {sb}) > 0.0000000001) && ({sb} > {nid}_rmax * max({sa}, 0.000000000001))) ? ("
        f"{ov} = max({g_min}, min(1.0, sqrt({nid}_rmax * max({sa}, 0.0) / max({sb}, 0.000000000001))));"
        f") : ({ov} = 1.0;);"
    )


def _t_corr_ramp(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch

    lo, span = ctx.eval_val(ad["lo"]), ctx.eval_val(ad.get("span", 0.28))
    return torch.clamp(((sa - sb) / torch.clamp(sa + sb, min=1e-10) - lo) / torch.clamp(span, min=1e-4), 0.0, 1.0)


def _j_corr_ramp(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    lo, sp = ctx.eel(ad["lo"]), ctx.eel(ad.get("span", 0.28))
    ctx.sample_lines.append(
        f"  {ov} = (({sa} + {sb}) > 0.0000000001) ? max(0.0, min(1.0, ((({sa} - {sb}) / max({sa} + {sb}, 0.0000000001)) - {lo}) / max({sp}, 0.0001))) : 0.0;"
    )


def _t_ms_db_ramp(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch

    thr_db, span_db = ctx.eval_val(ad["thr_db"]), ctx.eval_val(ad.get("span_db", 3.2))
    return torch.clamp((thr_db - 10.0 * torch.log10((sb + 1e-12) / (sa + 1e-12))) / torch.clamp(span_db, min=1e-4), 0.0, 1.0)


def _j_ms_db_ramp(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    thr, sp = ctx.eel(ad["thr_db"]), ctx.eel(ad.get("span_db", 3.2))
    ctx.sample_lines.append(
        f"  {ov} = max(0.0, min(1.0, ({thr} - (ALC_LN10_INV_10 * log(({sb} + 0.000000000001) / ({sa} + 0.000000000001)))) / max({sp}, 0.0001)));"
    )


def _t_db_diff_smoothstep(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch

    off, w = ctx.eval_val(ad["offset_db"]), ctx.eval_val(ad.get("width_db", 3.0))
    diff = 10.0 * torch.log10(sa.clamp(min=1e-12)) - 10.0 * torch.log10(sb.clamp(min=1e-12))
    u = torch.clamp((diff - off) / torch.clamp(w, min=1e-4), 0.0, 1.0)
    sm = u * u * (3.0 - 2.0 * u)
    return torch.where(off <= ctx.eval_val(ad["bypass_lt"]), torch.ones_like(sm), sm) if ad.get("bypass_lt") is not None else sm


def _j_db_diff_smoothstep(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    off, w = ctx.eel(ad["offset_db"]), ctx.eel(ad.get("width_db", 3.0))
    core = f"fast_smoothstep(((ALC_LN10_INV_10 * (log(max({sa}, 0.000000000001)) - log(max({sb}, 0.000000000001)))) - {off}) / max({w}, 0.0001))"
    ctx.sample_lines.append(f"  {ov} = ({off} <= {ctx.eel(ad['bypass_lt'])}) ? 1.0 : {core};" if ad.get("bypass_lt") is not None else f"  {ov} = {core};")


def _t_onset_db(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch
    import torch.nn.functional as F

    thr_db, slp, mdb = ctx.eval_val(ad["thr_db"]), ctx.eval_val(ad.get("slope", 0.48)), ctx.eval_val(ad["max_db"])
    sc = 20.0 if str(ad.get("input_domain", "amp")) == "amp" else 10.0
    return torch.minimum(mdb, slp * F.relu(sc * torch.log10((sa + 1e-6) / (sb + 1e-6)) - thr_db))


def _j_onset_db(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    thr, slp, mdb = ctx.eel(ad["thr_db"]), ctx.eel(ad.get("slope", 0.48)), ctx.eel(ad["max_db"])
    dbc = "ALC_LN10_INV_20" if str(ad.get("input_domain", "amp")) == "amp" else "ALC_LN10_INV_10"
    ctx.sample_lines.append(f"  {ov} = min({mdb}, {slp} * max(0.0, log(({sa} + 0.000001) / ({sb} + 0.000001)) * {dbc} - {thr}));")


def _t_sust_gate(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch

    return torch.clamp((sa / torch.clamp(sb * 0.85, min=1e-6)) - 0.20, 0.0, 0.8) * 1.25


def _j_sust_gate(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    ctx.sample_lines.append(f"  {ov} = min(1.0, max(0.0, ({sa} / max({sb} * 0.85, 0.000001)) - 0.20) * 1.25);")


def _t_sust_tail_db(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch
    import torch.nn.functional as F
    from dsp_graph._core_helpers.diff_ar_ops import fast_tanh

    return ctx.eval_val(ad["sust_db"]) * fast_tanh(F.relu(10.0 * torch.log10((sa + 1e-12) / (sb + 1e-12)) + 1.0) / 4.0)


def _j_sust_tail_db(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    ctx.sample_lines.append(
        f"  {ov} = {ctx.eel(ad['sust_db'])} * fast_tanh(max(0.0, log(({sa} + 0.000000000001) / ({sb} + 0.000000000001)) * ALC_LN10_INV_10 + 1.0) * 0.25);"
    )


def _t_weighted_amp(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch

    return torch.sqrt(torch.clamp(ctx.eval_val(ad.get("wa", 1.0)) * sa + ctx.eval_val(ad.get("wb", 1.0)) * sb, min=1e-12))


def _j_weighted_amp(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    ctx.sample_lines.append(f"  {ov} = sqrt(max(0.000000000001, {ctx.eel(ad.get('wa', 1.0))} * {sa} + {ctx.eel(ad.get('wb', 1.0))} * {sb}));")


def _t_ms_weighted_amp(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch

    sk = ctx.eval_val(ad.get("side_k", 1.0))
    return torch.sqrt(torch.clamp(sa * sa + (sk * sb) * (sk * sb), min=1e-12))


def _j_ms_weighted_amp(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    sk = ctx.eel(ad.get("side_k", 1.0))
    ctx.sample_lines.append(f"  {ov} = sqrt(max(0.000000000001, {sa} * {sa} + ({sk} * {sb}) * ({sk} * {sb})));")


def _t_lfo_stab_gain(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch
    import torch.nn.functional as F

    dband, mup, mdn = ctx.eval_val(ad["deadband_db"]), ctx.eval_val(ad["max_up_db"]), ctx.eval_val(ad["max_dn_db"])
    diff_db = 10.0 * torch.log10(sa.clamp(min=1e-12)) - 10.0 * torch.log10(sb.clamp(min=1e-12))
    return torch.pow(10.0, (torch.minimum(mup, F.relu(diff_db - dband) * 0.95) - torch.minimum(mdn, F.relu(-diff_db - dband) * 0.85)) / 20.0)


def _j_lfo_stab_gain(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    dband, mup, mdn = ctx.eel(ad["deadband_db"]), ctx.eel(ad["max_up_db"]), ctx.eel(ad["max_dn_db"])
    ctx.sample_lines.append(f"  {nid}_dd = ALC_LN10_INV_10 * (log(max({sa}, 0.000000000001)) - log(max({sb}, 0.000000000001)));")
    ctx.sample_lines.append(
        f"  {ov} = {nid}_dd > {dband} ? exp(min({mup}, ({nid}_dd - {dband}) * 0.95) * ALC_LN10_20) : "
        f"({nid}_dd < -({dband}) ? exp(-min({mdn}, (-{nid}_dd - {dband}) * 0.85) * ALC_LN10_20) : 1.0);"
    )


def _t_crest_spike(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch

    return torch.clamp((sa / torch.sqrt(sb + 1e-12).clamp(min=1e-5) - 1.6) * 0.45, 0.0, 1.0)


def _j_crest_spike(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    ctx.sample_lines.append(f"  {ov} = max(0.0, min(1.0, ({sa} / max(sqrt({sb} + 0.000000000001), 0.00001) - 1.6) * 0.45));")


def _t_trig_ratio(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch

    return torch.clamp((sa / torch.clamp(sb, min=1e-4) + float(ad.get("offset", -1.50))) * float(ad.get("scale", 0.85)), 0.0, 1.0)


def _j_trig_ratio(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    ctx.sample_lines.append(f"  {ov} = max(0.0, min(1.0, ({sa} / max({sb}, 0.0001) + {fmt_num(float(ad.get('offset', -1.50)))}) * {fmt_num(float(ad.get('scale', 0.85)))}));")


def _t_adl_u_crest(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch

    return (sa / (torch.sqrt(sb.clamp(min=1e-12)) + 1e-6) - 2.2387) * 0.7637


def _j_adl_u_crest(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    ctx.sample_lines.append(f"  {ov} = ({sa} / (sqrt(max({sb}, 0.000000000001)) + 0.000001) - 2.2387) * 0.7637;")


def _t_adl_gamma_sub(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch

    return torch.where(sb > 0.001, torch.clamp(sa / (sb + 1e-6), max=1.0), torch.zeros_like(sb))


def _j_adl_gamma_sub(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    ctx.sample_lines.append(f"  {ov} = {sb} > 0.001 ? min(1.0, {sa} / ({sb} + 0.000001)) : 0.0;")


def _t_adl_beta_blend(sa: Any, sb: Any, ad: Mapping[str, Any], ctx: TorchLowerContext) -> Any:
    import torch

    u = torch.clamp(torch.maximum(sa, (sb - 0.38) * 4.0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _j_adl_beta_blend(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    ctx.sample_lines.append(f"  {nid}_ur = max(0.0, min(1.0, max({sa}, ({sb} - 0.38) * 4.0)));")
    ctx.sample_lines.append(f"  {ov} = {nid}_ur * {nid}_ur * (3.0 - 2.0 * {nid}_ur);")


def _j_simple(expr_fn: Callable[[str, str, Mapping[str, Any], JsfxEmitContext], str]) -> _JsfxRatioFn:
    def _emit(nid: str, ov: str, sa: str, sb: str, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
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
    ("add", lambda sa, sb, ad, ctx: ctx.eval_val(ad.get("wa", 1.0)) * sa + ctx.eval_val(ad.get("wb", 1.0)) * sb, _j_simple(lambda sa, sb, ad, ctx: f"{ctx.eel(ad.get('wa', 1.0))} * {sa} + {ctx.eel(ad.get('wb', 1.0))} * {sb}")),
    ("lerp_gain", lambda sa, sb, ad, ctx: 1.0 + (ctx.eval_val(ad.get("amt", 1.0)) * sa) * (sb - 1.0), _j_simple(lambda sa, sb, ad, ctx: f"1.0 + ({ctx.eel(ad.get('amt', 1.0))} * {sa}) * ({sb} - 1.0)")),
    ("one_minus_mul", lambda sa, sb, ad, ctx: (1.0 - sa) * (1.0 - sb), _j_simple(lambda sa, sb, ad, ctx: f"(1.0 - {sa}) * (1.0 - {sb})")),
    ("gate_bypass", lambda sa, sb, ad, ctx: sa * sb, _j_simple(lambda sa, sb, ad, ctx: f"{sa} * {sb}")),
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
        ctx.set_out(node, entry[0](ctx.get_sig(node.inputs[0]), ctx.get_sig(node.inputs[1]), ad, ctx))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        ad = node.attr_dict()
        cv = str(ad["curve"])
        entry = RATIO_CURVES.get(cv)
        if entry is None:
            raise ValueError(f"Unsupported RatioCurve in JSFX emitter: {cv!r}")
        ov = f"rc_{node.id}"
        entry[1](node.id, ov, ctx.get_vars(node.inputs[0])[0], ctx.get_vars(node.inputs[1])[0], ad, ctx)
        ctx.set_vars(node, (ov,))


class RatioCurveBuilderMixin:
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
