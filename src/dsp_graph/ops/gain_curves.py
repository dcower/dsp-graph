"""`GainCurve` op + `@register_gain_curve` registry for core envelope/comp/expand curves."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn.functional as F

from dsp_graph._core_helpers.diff_ar_ops import fast_tanh
from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, JsfxEmitContext, TorchLowerContext

_TorchCurveFn = Callable[[DspNode, Mapping[str, Any], Any, float, TorchLowerContext], Any]
_JsfxCurveFn = Callable[[DspNode, Mapping[str, Any], JsfxEmitContext], None]
_JsfxPerChFn = Callable[[str, Mapping[str, Any], str, str, str, str, str, JsfxEmitContext], None]

GAIN_CURVES: dict[str, tuple[_TorchCurveFn, _JsfxCurveFn]] = {}


def _soft_knee_gr_db(
    ov_db: Any,
    slope: Any,
    max_gr_db: Any,
    knee_db: float = 4.0,
    cap_mode: str = "hard",
) -> Any:
    if knee_db <= 1e-6:
        gr = F.relu(ov_db) * slope
    else:
        hk = 0.5 * knee_db
        quad = slope * torch.pow(torch.clamp(ov_db + hk, min=0.0), 2) / (2.0 * knee_db)
        gr = torch.where(
            ov_db <= -hk,
            torch.zeros_like(ov_db),
            torch.where(ov_db < hk, quad, slope * ov_db),
        )
    gr = torch.clamp(gr, min=0.0)
    if cap_mode == "tanh":
        cap_t = (
            max_gr_db
            if isinstance(max_gr_db, torch.Tensor)
            else torch.as_tensor(float(max_gr_db), dtype=gr.dtype, device=gr.device)
        )
        return torch.where(
            cap_t > 1e-4,
            cap_t * fast_tanh(gr / torch.clamp(cap_t, min=1e-4)),
            torch.zeros_like(gr),
        )
    if isinstance(max_gr_db, torch.Tensor):
        return torch.minimum(gr, max_gr_db)
    return torch.clamp(gr, max=float(max_gr_db))


def _soft_knee_expand_db(
    under_db: Any,
    slope: Any,
    max_att_db: Any,
    knee_db: float = 6.0,
) -> Any:
    hk = 0.5 * knee_db
    quad = slope * torch.pow(torch.clamp(under_db + hk, min=0.0), 2) / (2.0 * knee_db)
    att = torch.where(
        under_db <= -hk,
        torch.zeros_like(under_db),
        torch.where(under_db < hk, quad, slope * under_db),
    )
    att = torch.clamp(att, min=0.0)
    if isinstance(max_att_db, torch.Tensor):
        return torch.minimum(att, max_att_db)
    return torch.clamp(att, max=float(max_att_db))


def register_gain_curve(name: str, torch_fn: _TorchCurveFn, jsfx_fn: _JsfxCurveFn) -> None:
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
    n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext
) -> Any:
    del n
    lo = ctx.eval_val(ad["lo_db"])
    hi = ctx.eval_val(ad["hi_db"])
    if ad.get("input_domain", "power") == "db":
        lvl = e
    else:
        lvl = dbs * torch.log10(e.clamp(min=1e-14))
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
    n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext
) -> Any:
    del n
    hi = ctx.eval_val(ad["hi_db"])
    w = ctx.eval_val(ad.get("width_db", 3.0))
    if ad.get("input_domain", "power") == "db":
        lvl = e
    else:
        lvl = dbs * torch.log10(e.clamp(min=1e-12))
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
    n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext
) -> Any:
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
    n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext
) -> Any:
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
    n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext
) -> Any:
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


def _t_soft_knee_comp(
    n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext
) -> Any:
    del n
    thr = ctx.eval_val(ad["thr_db"])
    slope = ctx.eval_val(ad["slope"])
    max_gr = ctx.eval_val(ad["max_gr_db"])
    ov_db = dbs * torch.log10(e.clamp(min=1e-12)) - thr
    gr_db = _soft_knee_gr_db(
        ov_db,
        slope,
        max_gr,
        knee_db=float(ad.get("knee_db", 4.0)),
        cap_mode=str(ad.get("cap_mode", "hard")),
    )
    if str(ad.get("output_mode", "gain")) == "gr_db":
        return gr_db
    makeup_db = ctx.eval_val(ad.get("makeup_db", 0.0))
    return torch.pow(10.0, (makeup_db - gr_db) / 20.0)


def _j_soft_knee_comp(
    nid: str,
    ad: Mapping[str, Any],
    suf: str,
    gv: str,
    ev: str,
    lvl: str,
    dom: str,
    ctx: JsfxEmitContext,
) -> None:
    del ev, dom
    thr = ctx.eel(ad["thr_db"])
    slp = ctx.eel(ad["slope"])
    mgr = ctx.eel(ad["max_gr_db"])
    knee = float(ad.get("knee_db", 4.0))
    cap_mode = str(ad.get("cap_mode", "hard"))
    mk = ctx.eel(ad.get("makeup_db", 0.0))
    cap_arg = "40.0" if cap_mode == "tanh" else mgr
    if knee <= 1e-6:
        raw_gr = f"(max(0.0, ({lvl}) - {thr}) * {slp})"
    elif abs(knee - 4.0) < 1e-6:
        raw_gr = f"soft_knee_gr(({lvl}) - {thr}, {slp}, {cap_arg})"
    else:
        raw_gr = f"soft_knee_gr_k(({lvl}) - {thr}, {slp}, {cap_arg}, {fmt_num(knee)})"
    if cap_mode == "tanh":
        ctx.sample_lines.append(
            f"  {nid}_gr{suf} = ({mgr} > 0.0001) ? "
            f"({mgr} * fast_tanh({raw_gr} / max({mgr}, 0.0001))) : 0.0;"
        )
    else:
        ctx.sample_lines.append(f"  {nid}_gr{suf} = min({raw_gr}, {mgr});")
    if str(ad.get("output_mode", "gain")) == "gr_db":
        ctx.sample_lines.append(f"  {gv} = {nid}_gr{suf};")
    else:
        ctx.sample_lines.append(f"  {gv} = exp(({mk} - {nid}_gr{suf}) * ALC_LN10_20);")


def _t_soft_knee_expand(
    n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext
) -> Any:
    del n
    thr = ctx.eval_val(ad["thr_db"])
    slope = ctx.eval_val(ad["slope"])
    mat = ctx.eval_val(ad["max_atten_db"])
    under_db = thr - dbs * torch.log10(e.clamp(min=1e-12))
    att = _soft_knee_expand_db(under_db, slope, mat, knee_db=float(ad.get("knee_db", 6.0)))
    return torch.pow(10.0, -att / 20.0)


def _j_soft_knee_expand(
    nid: str,
    ad: Mapping[str, Any],
    suf: str,
    gv: str,
    ev: str,
    lvl: str,
    dom: str,
    ctx: JsfxEmitContext,
) -> None:
    del nid, suf, ev, dom
    thr = ctx.eel(ad["thr_db"])
    slp = ctx.eel(ad["slope"])
    mat = ctx.eel(ad["max_atten_db"])
    knee = fmt_num(float(ad.get("knee_db", 6.0)))
    ctx.sample_lines.append(
        f"  {gv} = exp(-soft_knee_expand({thr} - ({lvl}), {slp}, {mat}, {knee}) * ALC_LN10_20);"
    )


def _t_linear_ramp(
    n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext
) -> Any:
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
    del nid, suf, lvl, dom
    off = ctx.eel(ad.get("offset", 0.0))
    sc = ctx.eel(ad.get("scale", 1.0))
    lo = fmt_num(float(ad.get("lo", 0.0)))
    hi = fmt_num(float(ad.get("hi", 1.0)))
    ctx.sample_lines.append(f"  {gv} = max({lo}, min({hi}, ({ev} + {off}) * {sc}));")


def _t_deess_ratio(
    n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext
) -> Any:
    del n, dbs
    thr_lin = torch.clamp(torch.pow(10.0, ctx.eval_val(ad["thr_db"]) / 20.0), min=1e-6)
    max_att = 1.0 - torch.pow(10.0, -ctx.eval_val(ad["max_cut_db"]) / 20.0)
    ratio_k = float(ad.get("ratio_k", 0.85))
    over = torch.clamp(e / thr_lin, min=1.0) - 1.0
    raw = F.relu(1.0 - 1.0 / (1.0 + ratio_k * over))
    return torch.where(
        max_att > 1e-4,
        max_att * fast_tanh(raw / torch.clamp(max_att, min=1e-4)),
        torch.zeros_like(raw),
    )


def _j_deess_ratio(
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
    thr = ctx.eel(ad["thr_db"])
    mcut = ctx.eel(ad["max_cut_db"])
    rk = fmt_num(float(ad.get("ratio_k", 0.85)))
    ctx.update_lines.append(f"  {nid}_tl = max(10.0 ^ ({thr} / 20.0), 0.000001);")
    ctx.update_lines.append(f"  {nid}_ma = 1.0 - 10.0 ^ (-{mcut} / 20.0);")
    ctx.sample_lines.append(f"  {nid}_ov{suf} = max({ev} / {nid}_tl, 1.0);")
    ctx.sample_lines.append(
        f"  {nid}_ra{suf} = max(0.0, 1.0 - 1.0 / (1.0 + {rk} * ({nid}_ov{suf} - 1.0)));"
    )
    ctx.sample_lines.append(
        f"  {gv} = {nid}_ma > 0.0001 ? ({nid}_ma * fast_tanh({nid}_ra{suf} / {nid}_ma)) : 0.0;"
    )


def _t_sub_frac_comp(
    n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext
) -> Any:
    del n
    excess = F.relu(dbs * torch.log10(e.clamp(min=1e-12)) - ctx.eval_val(ad["thr_db"]))
    cut = torch.minimum(ctx.eval_val(ad["max_gr_db"]), excess * ctx.eval_val(ad["slope"]))
    return 1.0 - torch.pow(10.0, -cut / 20.0)


def _j_sub_frac_comp(
    nid: str,
    ad: Mapping[str, Any],
    suf: str,
    gv: str,
    ev: str,
    lvl: str,
    dom: str,
    ctx: JsfxEmitContext,
) -> None:
    del ev, dom
    mgr = ctx.eel(ad["max_gr_db"])
    thr = ctx.eel(ad["thr_db"])
    slp = ctx.eel(ad["slope"])
    ctx.sample_lines.append(f"  {nid}_cd{suf} = min({mgr}, max(0.0, ({lvl}) - {thr}) * {slp});")
    ctx.sample_lines.append(f"  {gv} = 1.0 - exp(-{nid}_cd{suf} * ALC_LN10_20);")


def _t_bloom_comp(
    n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext
) -> Any:
    env_hi = ctx.get_sig(n.inputs[1])
    thr = ctx.eval_val(ad["thr_db"])
    slope = ctx.eval_val(ad.get("slope", 0.55))
    mgr = ctx.eval_val(ad["max_gr_db"])
    sel = ctx.eval_val(ad.get("bloom_sel", 0.55))
    c_db = dbs * torch.log10(e.clamp(min=1e-12))
    h_db = dbs * torch.log10(env_hi.clamp(min=1e-12))
    raw = _soft_knee_gr_db(c_db - thr, slope, 40.0, knee_db=float(ad.get("knee_db", 4.0)))
    bt = torch.clamp((c_db - h_db + 8.0) * (1.0 / 9.0), 0.0, 1.0)
    gr_db = torch.minimum(mgr, raw * ((1.0 - sel) + sel * (bt * bt * (3.0 - 2.0 * bt))))
    if n.outputs[0].channels == "ctrl_stereo":
        side_w = float(ad.get("side_weight", 1.0))
        return torch.cat(
            [torch.pow(10.0, -gr_db / 20.0), torch.pow(10.0, -(gr_db * side_w) / 20.0)],
            dim=1,
        )
    return torch.pow(10.0, -gr_db / 20.0)


def _j_bloom_comp(n: DspNode, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    nid = n.id
    ev_c = ctx.get_vars(n.inputs[0])[0]
    ev_h = ctx.get_vars(n.inputs[1])[0]
    dbc = "ALC_LN10_INV_20" if str(ad.get("input_domain", "power")) == "amp" else "ALC_LN10_INV_10"
    thr = ctx.eel(ad["thr_db"])
    slp = ctx.eel(ad.get("slope", 0.55))
    mgr = ctx.eel(ad["max_gr_db"])
    sel = ctx.eel(ad.get("bloom_sel", 0.55))
    knee = float(ad.get("knee_db", 4.0))
    side_w = float(ad.get("side_weight", 1.0))
    ctx.sample_lines.append(
        f"  {nid}_cdb = log(max({ev_c}, 0.000000000001)) * {dbc}; "
        f"{nid}_hdb = log(max({ev_h}, 0.000000000001)) * {dbc};"
    )
    if abs(knee - 4.0) < 1e-6:
        rc = f"soft_knee_gr({nid}_cdb - {thr}, {slp}, 40.0)"
    else:
        rc = f"soft_knee_gr_k({nid}_cdb - {thr}, {slp}, 40.0, {fmt_num(knee)})"
    ctx.sample_lines.append(f"  {nid}_rc = {rc};")
    ctx.sample_lines.append(
        f"  {nid}_bt = max(0.0, min(1.0, ({nid}_cdb - {nid}_hdb + 8.0) * (1.0 / 9.0)));"
    )
    ctx.sample_lines.append(
        f"  {nid}_bw = (1.0 - {sel}) + {sel} * ({nid}_bt * {nid}_bt * (3.0 - 2.0 * {nid}_bt));"
    )
    ctx.sample_lines.append(f"  {nid}_gr = min({mgr}, {nid}_rc * {nid}_bw);")
    if n.outputs[0].channels == "ctrl_stereo":
        gm, gs = f"gc_{nid}_m", f"gc_{nid}_s"
        ctx.sample_lines.append(f"  {gm} = exp(-{nid}_gr * ALC_LN10_20);")
        ctx.sample_lines.append(f"  {gs} = exp(-({nid}_gr * {fmt_num(side_w)}) * ALC_LN10_20);")
        ctx.set_vars(n, (gm, gs))
    else:
        gv = f"gc_{nid}"
        ctx.sample_lines.append(f"  {gv} = exp(-{nid}_gr * ALC_LN10_20);")
        ctx.set_vars(n, (gv,))


def _t_mb_down_up(
    n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext
) -> Any:
    del n, dbs
    thr = ctx.eval_val(ad["thr_db"])
    slope = ctx.eval_val(ad["slope"])
    up_amt = ctx.eval_val(ad["up_amt"])
    wmix = ctx.eval_val(ad["wet_mix"])
    max_gr = float(ad.get("max_gr_db", 4.5))
    max_up = float(ad.get("max_up_db", 3.0))
    lvl_db = 10.0 * torch.log10(e.clamp(min=1e-12))
    gr_db = _soft_knee_gr_db(lvl_db - thr, slope, max_gr, knee_db=4.0)
    ug = torch.clamp((lvl_db + 52.0) * (1.0 / 16.0), 0.0, 1.0)
    up_raw = up_amt * F.relu((thr - 6.0) - lvl_db)
    up_db = max_up * fast_tanh(up_raw * (1.0 / max_up)) * (ug * ug * ug)
    return 1.0 + wmix * (torch.pow(10.0, (up_db - gr_db) / 20.0) - 1.0)


def _j_mb_down_up(
    nid: str,
    ad: Mapping[str, Any],
    suf: str,
    gv: str,
    ev: str,
    lvl: str,
    dom: str,
    ctx: JsfxEmitContext,
) -> None:
    del ev, dom
    thr = ctx.eel(ad["thr_db"])
    slp = ctx.eel(ad["slope"])
    up_a = ctx.eel(ad["up_amt"])
    wm = ctx.eel(ad["wet_mix"])
    mgr = fmt_num(float(ad.get("max_gr_db", 4.5)))
    mup = fmt_num(float(ad.get("max_up_db", 3.0)))
    ctx.sample_lines.append(f"  {nid}_lv{suf} = {lvl};")
    ctx.sample_lines.append(f"  {nid}_gr{suf} = soft_knee_gr({nid}_lv{suf} - {thr}, {slp}, {mgr});")
    ctx.sample_lines.append(
        f"  {nid}_ug{suf} = min(1.0, max(0.0, ({nid}_lv{suf} + 52.0) * (1.0 / 16.0)));"
    )
    ctx.sample_lines.append(f"  {nid}_un{suf} = max(0.0, ({thr} - 6.0) - {nid}_lv{suf});")
    ctx.sample_lines.append(f"  {nid}_ur{suf} = {up_a} * {nid}_un{suf};")
    ctx.sample_lines.append(
        f"  {nid}_up{suf} = {nid}_ur{suf} > 0.000001 ? "
        f"({mup} * fast_tanh({nid}_ur{suf} * (1.0 / {mup})) * "
        f"{nid}_ug{suf} * {nid}_ug{suf} * {nid}_ug{suf}) : 0.0;"
    )
    ctx.sample_lines.append(
        f"  {gv} = 1.0 + {wm} * (exp(({nid}_up{suf} - {nid}_gr{suf}) * ALC_LN10_20) - 1.0);"
    )


for _name, _tfn, _jfn in (
    ("smoothstep_db", _t_smoothstep_db, per_ch(_j_smoothstep_db)),
    ("inv_smoothstep_db", _t_inv_smoothstep_db, per_ch(_j_inv_smoothstep_db)),
    ("one_plus_scaled", _t_one_plus_scaled, per_ch(_j_one_plus_scaled)),
    ("db_to_lin", _t_db_to_lin, per_ch(_j_db_to_lin)),
    ("db_to_m1", _t_db_to_m1, per_ch(_j_db_to_m1)),
    ("soft_knee_comp", _t_soft_knee_comp, per_ch(_j_soft_knee_comp)),
    ("soft_knee_expand", _t_soft_knee_expand, per_ch(_j_soft_knee_expand)),
    ("linear_ramp", _t_linear_ramp, per_ch(_j_linear_ramp)),
    ("deess_ratio", _t_deess_ratio, per_ch(_j_deess_ratio)),
    ("sub_frac_comp", _t_sub_frac_comp, per_ch(_j_sub_frac_comp)),
    ("bloom_comp", _t_bloom_comp, _j_bloom_comp),
    ("mb_down_up", _t_mb_down_up, per_ch(_j_mb_down_up)),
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


class GainCurveBuilderMixin:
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
