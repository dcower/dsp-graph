"""Dynamics gain curves (compressor, expander, de-esser, bloom, multiband) for `GainCurve`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode
from dsp_graph.kernels.shapers import fast_tanh
from dsp_graph.ops.base import JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.gain_curves import _soft_knee_quad, per_ch, register_gain_curve


def _soft_knee_gr_db(
    ov_db: torch.Tensor,
    slope: torch.Tensor | float,
    max_gr_db: torch.Tensor | float,
    knee_db: float = 4.0,
    cap_mode: str = "hard",
) -> torch.Tensor:
    gr = torch.clamp(_soft_knee_quad(ov_db, slope, knee_db), min=0.0)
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
    under_db: torch.Tensor,
    slope: torch.Tensor | float,
    max_att_db: torch.Tensor | float,
    knee_db: float = 6.0,
) -> torch.Tensor:
    att = torch.clamp(_soft_knee_quad(under_db, slope, knee_db), min=0.0)
    if isinstance(max_att_db, torch.Tensor):
        return torch.minimum(att, max_att_db)
    return torch.clamp(att, max=float(max_att_db))


def _t_soft_knee_comp(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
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
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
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


def _t_deess_ratio(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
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
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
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
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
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
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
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
    ("soft_knee_comp", _t_soft_knee_comp, per_ch(_j_soft_knee_comp)),
    ("soft_knee_expand", _t_soft_knee_expand, per_ch(_j_soft_knee_expand)),
    ("deess_ratio", _t_deess_ratio, per_ch(_j_deess_ratio)),
    ("sub_frac_comp", _t_sub_frac_comp, per_ch(_j_sub_frac_comp)),
    ("bloom_comp", _t_bloom_comp, _j_bloom_comp),
    ("mb_down_up", _t_mb_down_up, per_ch(_j_mb_down_up)),
):
    register_gain_curve(_name, _tfn, _jfn)
