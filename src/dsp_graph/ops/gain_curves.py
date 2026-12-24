"""`GainCurve` op + `@register_gain_curve` sub-registry for all 17 curves + mixin."""
from __future__ import annotations

from typing import Any, Callable, Mapping

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, JsfxEmitContext, TorchLowerContext

_TorchCurveFn = Callable[[DspNode, Mapping[str, Any], Any, float, TorchLowerContext], Any]
_JsfxCurveFn = Callable[[DspNode, Mapping[str, Any], JsfxEmitContext], None]
_JsfxPerChFn = Callable[[str, Mapping[str, Any], str, str, str, str, str, JsfxEmitContext], None]

GAIN_CURVES: dict[str, tuple[_TorchCurveFn, _JsfxCurveFn]] = {}


def _soft_knee_gr_db(ov_db: Any, slope: Any, max_gr_db: Any, knee_db: float = 4.0, cap_mode: str = "hard") -> Any:
    import torch
    import torch.nn.functional as F
    from dsp_graph._core_helpers.diff_ar_ops import fast_tanh

    if knee_db <= 1e-6:
        gr = F.relu(ov_db) * slope
    else:
        hk = 0.5 * knee_db
        quad = slope * torch.pow(torch.clamp(ov_db + hk, min=0.0), 2) / (2.0 * knee_db)
        gr = torch.where(ov_db <= -hk, torch.zeros_like(ov_db), torch.where(ov_db < hk, quad, slope * ov_db))
    gr = torch.clamp(gr, min=0.0)
    if cap_mode == "tanh":
        cap_t = max_gr_db if isinstance(max_gr_db, torch.Tensor) else torch.as_tensor(float(max_gr_db), dtype=gr.dtype, device=gr.device)
        return torch.where(cap_t > 1e-4, cap_t * fast_tanh(gr / torch.clamp(cap_t, min=1e-4)), torch.zeros_like(gr))
    return torch.minimum(gr, max_gr_db) if isinstance(max_gr_db, torch.Tensor) else torch.clamp(gr, max=float(max_gr_db))


def _soft_knee_expand_db(under_db: Any, slope: Any, max_att_db: Any, knee_db: float = 6.0) -> Any:
    import torch

    hk = 0.5 * knee_db
    quad = slope * torch.pow(torch.clamp(under_db + hk, min=0.0), 2) / (2.0 * knee_db)
    att = torch.where(under_db <= -hk, torch.zeros_like(under_db), torch.where(under_db < hk, quad, slope * under_db))
    return torch.minimum(torch.clamp(att, min=0.0), max_att_db) if isinstance(max_att_db, torch.Tensor) else torch.clamp(att, 0.0, float(max_att_db))


def register_gain_curve(name: str, torch_fn: _TorchCurveFn, jsfx_fn: _JsfxCurveFn) -> None:
    if name in GAIN_CURVES:
        raise ValueError(f"Duplicate GainCurve registration: {name!r}")
    GAIN_CURVES[name] = (torch_fn, jsfx_fn)


def _per_ch(fn: _JsfxPerChFn) -> _JsfxCurveFn:
    def _emit(node: DspNode, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
        in_tup = ctx.get_vars(node.inputs[0])
        db_const = "ALC_LN10_INV_20" if str(ad.get("input_domain", "power")) == "amp" else "ALC_LN10_INV_10"
        is_mono = len(in_tup) == 1
        outs: list[str] = []
        for ci, ev in enumerate(in_tup):
            suf = "" if is_mono else ("_l" if ci == 0 else "_r")
            gv = f"gc_{node.id}{suf}"
            lvl = f"log(max({ev}, 0.000000000001)) * {db_const}"
            fn(node.id, ad, suf, gv, ev, lvl, str(ad.get("input_domain", "power")), ctx)
            outs.append(gv)
        ctx.set_vars(node, tuple(outs))

    return _emit


def _t_smoothstep_db(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    lo, hi = ctx.eval_val(ad["lo_db"]), ctx.eval_val(ad["hi_db"])
    lvl = e if ad.get("input_domain", "power") == "db" else dbs * torch.log10(e.clamp(min=1e-14))
    u = torch.clamp((lvl - lo) / torch.clamp(hi - lo, min=1.0), 0.0, 1.0)
    y = u * u * (3.0 - 2.0 * u)
    if "depth" in ad:
        dep = ctx.eval_val(ad["depth"])
        y = (1.0 - dep) + dep * y
    if ad.get("bypass_lt") is not None:
        y = torch.where(lo <= ctx.eval_val(ad["bypass_lt"]), torch.ones_like(y), y)
    return torch.maximum(ctx.eval_val(ad["floor"]), y) if "floor" in ad else y


def _j_smoothstep_db(nid: str, ad: Mapping[str, Any], suf: str, gv: str, ev: str, lvl: str, dom: str, ctx: JsfxEmitContext) -> None:
    lo, hi = ctx.eel(ad["lo_db"]), ctx.eel(ad["hi_db"])
    core = f"fast_smoothstep(({ev if dom == 'db' else lvl} - {lo}) / max({hi} - {lo}, 1.0))"
    if "depth" in ad:
        dep = ctx.eel(ad["depth"])
        core = f"((1.0 - {dep}) + {dep} * {core})"
    if ad.get("bypass_lt") is not None:
        core = f"(({lo} <= {ctx.eel(ad['bypass_lt'])}) ? 1.0 : {core})"
    ctx.sample_lines.append(f"  {gv} = max({ctx.eel(ad['floor'])}, {core});" if "floor" in ad else f"  {gv} = {core};")


def _t_inv_smoothstep_db(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    hi, w = ctx.eval_val(ad["hi_db"]), ctx.eval_val(ad.get("width_db", 3.0))
    lvl = e if ad.get("input_domain", "power") == "db" else dbs * torch.log10(e.clamp(min=1e-12))
    u = torch.clamp((hi - lvl) / torch.clamp(w, min=1e-4), 0.0, 1.0)
    sm = u * u * (3.0 - 2.0 * u)
    return torch.where(hi >= ctx.eval_val(ad["bypass_ge"]), torch.ones_like(sm), sm) if ad.get("bypass_ge") is not None else sm


def _j_inv_smoothstep_db(nid: str, ad: Mapping[str, Any], suf: str, gv: str, ev: str, lvl: str, dom: str, ctx: JsfxEmitContext) -> None:
    hi, w = ctx.eel(ad["hi_db"]), ctx.eel(ad.get("width_db", 3.0))
    core = f"fast_smoothstep(({hi} - ({ev if dom == 'db' else lvl})) / max({w}, 0.0001))"
    ctx.sample_lines.append(f"  {gv} = ({hi} >= {ctx.eel(ad['bypass_ge'])}) ? 1.0 : {core};" if ad.get("bypass_ge") is not None else f"  {gv} = {core};")


def _t_one_plus_scaled(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    return 1.0 + e * ctx.eval_val(ad["scale"])


def _j_one_plus_scaled(nid: str, ad: Mapping[str, Any], suf: str, gv: str, ev: str, lvl: str, dom: str, ctx: JsfxEmitContext) -> None:
    ctx.sample_lines.append(f"  {gv} = 1.0 + {ev} * {ctx.eel(ad['scale'])};")


def _t_db_to_lin(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    return torch.pow(10.0, (e * ctx.eval_val(ad.get("scale", 1.0))) / 20.0)


def _j_db_to_lin(nid: str, ad: Mapping[str, Any], suf: str, gv: str, ev: str, lvl: str, dom: str, ctx: JsfxEmitContext) -> None:
    ctx.sample_lines.append(f"  {gv} = exp(({ev} * {ctx.eel(ad.get('scale', 1.0))}) * ALC_LN10_20);")


def _t_db_to_m1(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    return torch.pow(10.0, (e * ctx.eval_val(ad.get("scale", 1.0))) / 20.0) - 1.0


def _j_db_to_m1(nid: str, ad: Mapping[str, Any], suf: str, gv: str, ev: str, lvl: str, dom: str, ctx: JsfxEmitContext) -> None:
    ctx.sample_lines.append(f"  {gv} = exp(({ev} * {ctx.eel(ad.get('scale', 1.0))}) * ALC_LN10_20) - 1.0;")


def _t_opto_macro_gr(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    thr, min_gr = ctx.eval_val(ad["thr"]), ctx.eval_val(ad["min_gr"])
    sc_rms = torch.sqrt(e.clamp(min=1e-12))
    return torch.where(sc_rms > thr, torch.maximum(min_gr, torch.pow(torch.clamp(thr / sc_rms.clamp(min=1e-6), min=1e-6), 1.0 / 3.0)), torch.ones_like(sc_rms))


def _j_opto_macro_gr(n: DspNode, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    nid, ev = n.id, ctx.get_vars(n.inputs[0])[0]
    thr, min_gr = ctx.eel(ad["thr"]), ctx.eel(ad["min_gr"])
    ov = f"gc_{nid}"
    ctx.sample_lines.append(f"  {nid}_sr = sqrt(max({ev}, 0.000000000001));")
    ctx.sample_lines.append(f"  {ov} = {nid}_sr > ({thr}) ? max({min_gr}, (({thr}) / {nid}_sr) ^ 0.33333333) : 1.0;")
    ctx.set_vars(n, (ov,))


def _t_inv_ceil_gr(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    cv = ctx.eval_val(ad["ceil"])
    return torch.where(e > cv, cv / e.clamp(min=1e-6), torch.ones_like(e))


def _j_inv_ceil_gr(n: DspNode, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    in_tup, cv = ctx.get_vars(n.inputs[0]), ctx.eel(ad["ceil"])
    is_mono = len(in_tup) == 1
    outs: list[str] = []
    for ci, ev in enumerate(in_tup):
        gv = f"gc_{n.id}{'' if is_mono else ('_l' if ci == 0 else '_r')}"
        outs.append(gv)
        ctx.sample_lines.append(f"  {gv} = {ev} > ({cv}) ? (({cv}) / max({ev}, 0.000001)) : 1.0;")
    ctx.set_vars(n, tuple(outs))


def _t_max_ch(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    return torch.maximum(e[:, 0], e[:, 1]).unsqueeze(1)


def _j_max_ch(n: DspNode, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    tl, tr = ctx.get_vars(n.inputs[0])
    ov = f"gc_{n.id}"
    ctx.sample_lines.append(f"  {ov} = max({tl}, {tr});")
    ctx.set_vars(n, (ov,))


def _t_adl_det_link(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    tp_ms = ctx.get_sig(n.inputs[1])
    ch_lk, ms_lk = ctx.eval_val(ad["ch_link"]), ctx.eval_val(ad["ms_link"])
    tp_max = torch.maximum(e[:, 0], e[:, 1])
    det_lr = torch.stack([ch_lk * tp_max + (1.0 - ch_lk) * e[:, 0], ch_lk * tp_max + (1.0 - ch_lk) * e[:, 1]], dim=1)
    dm = torch.where(tp_ms[:, 0] >= tp_ms[:, 1], tp_max, ms_lk * tp_max + (1.0 - ms_lk) * tp_ms[:, 0])
    ds = torch.where(tp_ms[:, 1] >= tp_ms[:, 0], tp_max, ms_lk * tp_max + (1.0 - ms_lk) * tp_ms[:, 1])
    return torch.stack([dm, ds], dim=1) if float(ms_lk.detach().item()) < 0.999 else det_lr


def _j_adl_det_link(n: DspNode, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    nid = n.id
    tl, tr = ctx.get_vars(n.inputs[0])
    tm, ts = ctx.get_vars(n.inputs[1])
    ch_lk, ms_lk = ctx.eel(ad["ch_link"]), ctx.eel(ad["ms_link"])
    ol, or_ = f"gc_{nid}_l", f"gc_{nid}_r"
    ctx.sample_lines.append(f"  {nid}_tmax = max({tl}, {tr});")
    ctx.sample_lines.append(f"  ({ms_lk}) < 0.999 ? (")
    ctx.sample_lines.append(f"    {ol} = {tm} >= {ts} ? {nid}_tmax : ({ms_lk} * {nid}_tmax + (1.0 - {ms_lk}) * {tm});")
    ctx.sample_lines.append(f"    {or_} = {ts} >= {tm} ? {nid}_tmax : ({ms_lk} * {nid}_tmax + (1.0 - {ms_lk}) * {ts});")
    ctx.sample_lines.append("  ) : (")
    ctx.sample_lines.append(f"    {ol} = {ch_lk} * {nid}_tmax + (1.0 - {ch_lk}) * {tl};")
    ctx.sample_lines.append(f"    {or_} = {ch_lk} * {nid}_tmax + (1.0 - {ch_lk}) * {tr};")
    ctx.sample_lines.append("  );")
    ctx.set_vars(n, (ol, or_))


def _t_coh_alpha(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    g_min, wet = ctx.eval_val(ad["g_min"]), ctx.eval_val(ad.get("wet", 1.0))
    return torch.clamp((1.0 - e) / torch.clamp(1.0 - g_min, min=1e-4), 0.0, 1.0) * wet


def _j_coh_alpha(nid: str, ad: Mapping[str, Any], suf: str, gv: str, ev: str, lvl: str, dom: str, ctx: JsfxEmitContext) -> None:
    gm, wet = ctx.eel(ad["g_min"]), ctx.eel(ad.get("wet", 1.0))
    ctx.sample_lines.append(f"  {gv} = max(0.0, min(1.0, (1.0 - {ev}) / max(1.0 - {gm}, 0.0001))) * {wet};")


def _t_soft_knee_comp(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    thr, slope, max_gr = ctx.eval_val(ad["thr_db"]), ctx.eval_val(ad["slope"]), ctx.eval_val(ad["max_gr_db"])
    gr_db = _soft_knee_gr_db(dbs * torch.log10(e.clamp(min=1e-12)) - thr, slope, max_gr, knee_db=float(ad.get("knee_db", 4.0)), cap_mode=str(ad.get("cap_mode", "hard")))
    return gr_db if str(ad.get("output_mode", "gain")) == "gr_db" else torch.pow(10.0, (ctx.eval_val(ad.get("makeup_db", 0.0)) - gr_db) / 20.0)


def _j_soft_knee_comp(nid: str, ad: Mapping[str, Any], suf: str, gv: str, ev: str, lvl: str, dom: str, ctx: JsfxEmitContext) -> None:
    thr, slp, mgr = ctx.eel(ad["thr_db"]), ctx.eel(ad["slope"]), ctx.eel(ad["max_gr_db"])
    knee, cap_mode, mk = float(ad.get("knee_db", 4.0)), str(ad.get("cap_mode", "hard")), ctx.eel(ad.get("makeup_db", 0.0))
    cap_arg = "40.0" if cap_mode == "tanh" else mgr
    if knee <= 1e-6:
        raw_gr = f"(max(0.0, ({lvl}) - {thr}) * {slp})"
    elif abs(knee - 4.0) < 1e-6:
        raw_gr = f"soft_knee_gr(({lvl}) - {thr}, {slp}, {cap_arg})"
    else:
        raw_gr = f"soft_knee_gr_k(({lvl}) - {thr}, {slp}, {cap_arg}, {fmt_num(knee)})"
    if cap_mode == "tanh":
        ctx.sample_lines.append(f"  {nid}_gr{suf} = ({mgr} > 0.0001) ? ({mgr} * fast_tanh({raw_gr} / max({mgr}, 0.0001))) : 0.0;")
    else:
        ctx.sample_lines.append(f"  {nid}_gr{suf} = min({raw_gr}, {mgr});")
    ctx.sample_lines.append(f"  {gv} = {nid}_gr{suf};" if str(ad.get("output_mode", "gain")) == "gr_db" else f"  {gv} = exp(({mk} - {nid}_gr{suf}) * ALC_LN10_20);")


def _t_soft_knee_expand(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    thr, slope, mat = ctx.eval_val(ad["thr_db"]), ctx.eval_val(ad["slope"]), ctx.eval_val(ad["max_atten_db"])
    att = _soft_knee_expand_db(thr - dbs * torch.log10(e.clamp(min=1e-12)), slope, mat, knee_db=float(ad.get("knee_db", 6.0)))
    return torch.pow(10.0, -att / 20.0)


def _j_soft_knee_expand(nid: str, ad: Mapping[str, Any], suf: str, gv: str, ev: str, lvl: str, dom: str, ctx: JsfxEmitContext) -> None:
    thr, slp, mat = ctx.eel(ad["thr_db"]), ctx.eel(ad["slope"]), ctx.eel(ad["max_atten_db"])
    ctx.sample_lines.append(f"  {gv} = exp(-soft_knee_expand({thr} - ({lvl}), {slp}, {mat}, {fmt_num(float(ad.get('knee_db', 6.0)))}) * ALC_LN10_20);")


def _t_linear_ramp(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    return torch.clamp((e + ctx.eval_val(ad.get("offset", 0.0))) * ctx.eval_val(ad.get("scale", 1.0)), float(ad.get("lo", 0.0)), float(ad.get("hi", 1.0)))


def _j_linear_ramp(nid: str, ad: Mapping[str, Any], suf: str, gv: str, ev: str, lvl: str, dom: str, ctx: JsfxEmitContext) -> None:
    off, sc = ctx.eel(ad.get("offset", 0.0)), ctx.eel(ad.get("scale", 1.0))
    ctx.sample_lines.append(f"  {gv} = max({fmt_num(float(ad.get('lo', 0.0)))}, min({fmt_num(float(ad.get('hi', 1.0)))}, ({ev} + {off}) * {sc}));")


def _t_deess_ratio(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch
    import torch.nn.functional as F
    from dsp_graph._core_helpers.diff_ar_ops import fast_tanh

    thr_lin = torch.clamp(torch.pow(10.0, ctx.eval_val(ad["thr_db"]) / 20.0), min=1e-6)
    max_att = 1.0 - torch.pow(10.0, -ctx.eval_val(ad["max_cut_db"]) / 20.0)
    raw = F.relu(1.0 - 1.0 / (1.0 + float(ad.get("ratio_k", 0.85)) * (torch.clamp(e / thr_lin, min=1.0) - 1.0)))
    return torch.where(max_att > 1e-4, max_att * fast_tanh(raw / torch.clamp(max_att, min=1e-4)), torch.zeros_like(raw))


def _j_deess_ratio(nid: str, ad: Mapping[str, Any], suf: str, gv: str, ev: str, lvl: str, dom: str, ctx: JsfxEmitContext) -> None:
    thr, mcut, rk = ctx.eel(ad["thr_db"]), ctx.eel(ad["max_cut_db"]), fmt_num(float(ad.get("ratio_k", 0.85)))
    ctx.update_lines.append(f"  {nid}_tl = max(10.0 ^ ({thr} / 20.0), 0.000001);")
    ctx.update_lines.append(f"  {nid}_ma = 1.0 - 10.0 ^ (-{mcut} / 20.0);")
    ctx.sample_lines.append(f"  {nid}_ov{suf} = max({ev} / {nid}_tl, 1.0);")
    ctx.sample_lines.append(f"  {nid}_ra{suf} = max(0.0, 1.0 - 1.0 / (1.0 + {rk} * ({nid}_ov{suf} - 1.0)));")
    ctx.sample_lines.append(f"  {gv} = {nid}_ma > 0.0001 ? ({nid}_ma * fast_tanh({nid}_ra{suf} / {nid}_ma)) : 0.0;")


def _t_sub_frac_comp(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch
    import torch.nn.functional as F

    cut = torch.minimum(ctx.eval_val(ad["max_gr_db"]), F.relu(dbs * torch.log10(e.clamp(min=1e-12)) - ctx.eval_val(ad["thr_db"])) * ctx.eval_val(ad["slope"]))
    return 1.0 - torch.pow(10.0, -cut / 20.0)


def _j_sub_frac_comp(nid: str, ad: Mapping[str, Any], suf: str, gv: str, ev: str, lvl: str, dom: str, ctx: JsfxEmitContext) -> None:
    ctx.sample_lines.append(f"  {nid}_cd{suf} = min({ctx.eel(ad['max_gr_db'])}, max(0.0, ({lvl}) - {ctx.eel(ad['thr_db'])}) * {ctx.eel(ad['slope'])});")
    ctx.sample_lines.append(f"  {gv} = 1.0 - exp(-{nid}_cd{suf} * ALC_LN10_20);")


def _t_bloom_comp(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch

    env_hi = ctx.get_sig(n.inputs[1])
    thr, slope, mgr = ctx.eval_val(ad["thr_db"]), ctx.eval_val(ad.get("slope", 0.55)), ctx.eval_val(ad["max_gr_db"])
    sel = ctx.eval_val(ad.get("bloom_sel", 0.55))
    c_db, h_db = dbs * torch.log10(e.clamp(min=1e-12)), dbs * torch.log10(env_hi.clamp(min=1e-12))
    raw = _soft_knee_gr_db(c_db - thr, slope, 40.0, knee_db=float(ad.get("knee_db", 4.0)))
    bt = torch.clamp((c_db - h_db + 8.0) * (1.0 / 9.0), 0.0, 1.0)
    gr_db = torch.minimum(mgr, raw * ((1.0 - sel) + sel * (bt * bt * (3.0 - 2.0 * bt))))
    if n.outputs[0].channels == "ctrl_stereo":
        return torch.cat([torch.pow(10.0, -gr_db / 20.0), torch.pow(10.0, -(gr_db * float(ad.get("side_weight", 1.0))) / 20.0)], dim=1)
    return torch.pow(10.0, -gr_db / 20.0)


def _j_bloom_comp(n: DspNode, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    nid = n.id
    ev_c, ev_h = ctx.get_vars(n.inputs[0])[0], ctx.get_vars(n.inputs[1])[0]
    dbc = "ALC_LN10_INV_20" if str(ad.get("input_domain", "power")) == "amp" else "ALC_LN10_INV_10"
    thr, slp, mgr, sel = ctx.eel(ad["thr_db"]), ctx.eel(ad.get("slope", 0.55)), ctx.eel(ad["max_gr_db"]), ctx.eel(ad.get("bloom_sel", 0.55))
    knee, side_w = float(ad.get("knee_db", 4.0)), float(ad.get("side_weight", 1.0))
    ctx.sample_lines.append(f"  {nid}_cdb = log(max({ev_c}, 0.000000000001)) * {dbc}; {nid}_hdb = log(max({ev_h}, 0.000000000001)) * {dbc};")
    rc = f"soft_knee_gr({nid}_cdb - {thr}, {slp}, 40.0)" if abs(knee - 4.0) < 1e-6 else f"soft_knee_gr_k({nid}_cdb - {thr}, {slp}, 40.0, {fmt_num(knee)})"
    ctx.sample_lines.append(f"  {nid}_rc = {rc};")
    ctx.sample_lines.append(f"  {nid}_bt = max(0.0, min(1.0, ({nid}_cdb - {nid}_hdb + 8.0) * (1.0 / 9.0)));")
    ctx.sample_lines.append(f"  {nid}_bw = (1.0 - {sel}) + {sel} * ({nid}_bt * {nid}_bt * (3.0 - 2.0 * {nid}_bt));")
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


def _t_mb_down_up(n: DspNode, ad: Mapping[str, Any], e: Any, dbs: float, ctx: TorchLowerContext) -> Any:
    import torch
    import torch.nn.functional as F
    from dsp_graph._core_helpers.diff_ar_ops import fast_tanh

    thr, slope = ctx.eval_val(ad["thr_db"]), ctx.eval_val(ad["slope"])
    up_amt, wmix = ctx.eval_val(ad["up_amt"]), ctx.eval_val(ad["wet_mix"])
    max_gr, max_up = float(ad.get("max_gr_db", 4.5)), float(ad.get("max_up_db", 3.0))
    lvl_db = 10.0 * torch.log10(e.clamp(min=1e-12))
    gr_db = _soft_knee_gr_db(lvl_db - thr, slope, max_gr, knee_db=4.0)
    ug = torch.clamp((lvl_db + 52.0) * (1.0 / 16.0), 0.0, 1.0)
    up_db = max_up * fast_tanh((up_amt * F.relu((thr - 6.0) - lvl_db)) * (1.0 / max_up)) * (ug * ug * ug)
    return 1.0 + wmix * (torch.pow(10.0, (up_db - gr_db) / 20.0) - 1.0)


def _j_mb_down_up(nid: str, ad: Mapping[str, Any], suf: str, gv: str, ev: str, lvl: str, dom: str, ctx: JsfxEmitContext) -> None:
    thr, slp, up_a, wm = ctx.eel(ad["thr_db"]), ctx.eel(ad["slope"]), ctx.eel(ad["up_amt"]), ctx.eel(ad["wet_mix"])
    mgr, mup = fmt_num(float(ad.get("max_gr_db", 4.5))), fmt_num(float(ad.get("max_up_db", 3.0)))
    ctx.sample_lines.append(f"  {nid}_lv{suf} = {lvl};")
    ctx.sample_lines.append(f"  {nid}_gr{suf} = soft_knee_gr({nid}_lv{suf} - {thr}, {slp}, {mgr});")
    ctx.sample_lines.append(f"  {nid}_ug{suf} = min(1.0, max(0.0, ({nid}_lv{suf} + 52.0) * (1.0 / 16.0)));")
    ctx.sample_lines.append(f"  {nid}_un{suf} = max(0.0, ({thr} - 6.0) - {nid}_lv{suf});")
    ctx.sample_lines.append(f"  {nid}_ur{suf} = {up_a} * {nid}_un{suf};")
    ctx.sample_lines.append(
        f"  {nid}_up{suf} = {nid}_ur{suf} > 0.000001 ? ({mup} * fast_tanh({nid}_ur{suf} * (1.0 / {mup})) * {nid}_ug{suf} * {nid}_ug{suf} * {nid}_ug{suf}) : 0.0;"
    )
    ctx.sample_lines.append(f"  {gv} = 1.0 + {wm} * (exp(({nid}_up{suf} - {nid}_gr{suf}) * ALC_LN10_20) - 1.0);")


for _name, _tfn, _jfn in (
    ("smoothstep_db", _t_smoothstep_db, _per_ch(_j_smoothstep_db)),
    ("inv_smoothstep_db", _t_inv_smoothstep_db, _per_ch(_j_inv_smoothstep_db)),
    ("one_plus_scaled", _t_one_plus_scaled, _per_ch(_j_one_plus_scaled)),
    ("db_to_lin", _t_db_to_lin, _per_ch(_j_db_to_lin)),
    ("db_to_m1", _t_db_to_m1, _per_ch(_j_db_to_m1)),
    ("opto_macro_gr", _t_opto_macro_gr, _j_opto_macro_gr),
    ("inv_ceil_gr", _t_inv_ceil_gr, _j_inv_ceil_gr),
    ("max_ch", _t_max_ch, _j_max_ch),
    ("adl_det_link", _t_adl_det_link, _j_adl_det_link),
    ("coh_alpha", _t_coh_alpha, _per_ch(_j_coh_alpha)),
    ("soft_knee_comp", _t_soft_knee_comp, _per_ch(_j_soft_knee_comp)),
    ("soft_knee_expand", _t_soft_knee_expand, _per_ch(_j_soft_knee_expand)),
    ("linear_ramp", _t_linear_ramp, _per_ch(_j_linear_ramp)),
    ("deess_ratio", _t_deess_ratio, _per_ch(_j_deess_ratio)),
    ("sub_frac_comp", _t_sub_frac_comp, _per_ch(_j_sub_frac_comp)),
    ("bloom_comp", _t_bloom_comp, _j_bloom_comp),
    ("mb_down_up", _t_mb_down_up, _per_ch(_j_mb_down_up)),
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
