"""Limiter, detector-linking, macro GR, and coherence curves for `GainCurve`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from dsp_graph.core.graph import DspNode
from dsp_graph.ops.base import JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.gain_curves import per_ch, register_gain_curve


def _t_opto_macro_gr(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
    del n, dbs
    thr = ctx.eval_val(ad["thr"])
    min_gr = ctx.eval_val(ad["min_gr"])
    sc_rms = torch.sqrt(e.clamp(min=1e-12))
    ratio = torch.clamp(thr / sc_rms.clamp(min=1e-6), min=1e-6)
    gr = torch.maximum(min_gr, torch.pow(ratio, 1.0 / 3.0))
    return torch.where(sc_rms > thr, gr, torch.ones_like(sc_rms))


def _j_opto_macro_gr(n: DspNode, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    nid = n.id
    ev = ctx.get_vars(n.inputs[0])[0]
    thr = ctx.eel(ad["thr"])
    min_gr = ctx.eel(ad["min_gr"])
    ov = f"gc_{nid}"
    ctx.sample_lines.append(f"  {nid}_sr = sqrt(max({ev}, 0.000000000001));")
    ctx.sample_lines.append(
        f"  {ov} = {nid}_sr > ({thr}) ? max({min_gr}, (({thr}) / {nid}_sr) ^ 0.33333333) : 1.0;"
    )
    ctx.set_vars(n, (ov,))


def _t_inv_ceil_gr(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
    del n, dbs
    cv = ctx.eval_val(ad["ceil"])
    return torch.where(e > cv, cv / e.clamp(min=1e-6), torch.ones_like(e))


def _j_inv_ceil_gr(n: DspNode, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    in_tup = ctx.get_vars(n.inputs[0])
    cv = ctx.eel(ad["ceil"])
    is_mono = len(in_tup) == 1
    outs: list[str] = []
    for ci, ev in enumerate(in_tup):
        suf = "" if is_mono else ("_l" if ci == 0 else "_r")
        gv = f"gc_{n.id}{suf}"
        outs.append(gv)
        ctx.sample_lines.append(f"  {gv} = {ev} > ({cv}) ? (({cv}) / max({ev}, 0.000001)) : 1.0;")
    ctx.set_vars(n, tuple(outs))


def _t_max_ch(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
    del n, ad, dbs, ctx
    return torch.maximum(e[:, 0], e[:, 1]).unsqueeze(1)


def _j_max_ch(n: DspNode, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    del ad
    tl, tr = ctx.get_vars(n.inputs[0])
    ov = f"gc_{n.id}"
    ctx.sample_lines.append(f"  {ov} = max({tl}, {tr});")
    ctx.set_vars(n, (ov,))


def _t_adl_det_link(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
    del dbs
    tp_ms = ctx.get_sig(n.inputs[1])
    ch_lk = ctx.eval_val(ad["ch_link"])
    ms_lk = ctx.eval_val(ad["ms_link"])
    tp_max = torch.maximum(e[:, 0], e[:, 1])
    if float(ms_lk.detach().item()) < 0.999:
        dm = torch.where(
            tp_ms[:, 0] >= tp_ms[:, 1],
            tp_max,
            ms_lk * tp_max + (1.0 - ms_lk) * tp_ms[:, 0],
        )
        ds = torch.where(
            tp_ms[:, 1] >= tp_ms[:, 0],
            tp_max,
            ms_lk * tp_max + (1.0 - ms_lk) * tp_ms[:, 1],
        )
        return torch.stack([dm, ds], dim=1)
    det_l = ch_lk * tp_max + (1.0 - ch_lk) * e[:, 0]
    det_r = ch_lk * tp_max + (1.0 - ch_lk) * e[:, 1]
    return torch.stack([det_l, det_r], dim=1)


def _j_adl_det_link(n: DspNode, ad: Mapping[str, Any], ctx: JsfxEmitContext) -> None:
    nid = n.id
    tl, tr = ctx.get_vars(n.inputs[0])
    tm, ts = ctx.get_vars(n.inputs[1])
    ch_lk = ctx.eel(ad["ch_link"])
    ms_lk = ctx.eel(ad["ms_link"])
    ol, or_ = f"gc_{nid}_l", f"gc_{nid}_r"
    ctx.sample_lines.append(f"  {nid}_tmax = max({tl}, {tr});")
    ctx.sample_lines.append(f"  ({ms_lk}) < 0.999 ? (")
    ctx.sample_lines.append(
        f"    {ol} = {tm} >= {ts} ? {nid}_tmax : ({ms_lk} * {nid}_tmax + (1.0 - {ms_lk}) * {tm});"
    )
    ctx.sample_lines.append(
        f"    {or_} = {ts} >= {tm} ? {nid}_tmax : ({ms_lk} * {nid}_tmax + (1.0 - {ms_lk}) * {ts});"
    )
    ctx.sample_lines.append("  ) : (")
    ctx.sample_lines.append(f"    {ol} = {ch_lk} * {nid}_tmax + (1.0 - {ch_lk}) * {tl};")
    ctx.sample_lines.append(f"    {or_} = {ch_lk} * {nid}_tmax + (1.0 - {ch_lk}) * {tr};")
    ctx.sample_lines.append("  );")
    ctx.set_vars(n, (ol, or_))


def _t_coh_alpha(
    n: DspNode, ad: Mapping[str, Any], e: torch.Tensor, dbs: float, ctx: TorchLowerContext
) -> torch.Tensor:
    del n, dbs
    g_min = ctx.eval_val(ad["g_min"])
    wet = ctx.eval_val(ad.get("wet", 1.0))
    return torch.clamp((1.0 - e) / torch.clamp(1.0 - g_min, min=1e-4), 0.0, 1.0) * wet


def _j_coh_alpha(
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
    gm = ctx.eel(ad["g_min"])
    wet = ctx.eel(ad.get("wet", 1.0))
    ctx.sample_lines.append(
        f"  {gv} = max(0.0, min(1.0, (1.0 - {ev}) / max(1.0 - {gm}, 0.0001))) * {wet};"
    )


for _name, _tfn, _jfn in (
    ("opto_macro_gr", _t_opto_macro_gr, _j_opto_macro_gr),
    ("inv_ceil_gr", _t_inv_ceil_gr, _j_inv_ceil_gr),
    ("max_ch", _t_max_ch, _j_max_ch),
    ("adl_det_link", _t_adl_det_link, _j_adl_det_link),
    ("coh_alpha", _t_coh_alpha, per_ch(_j_coh_alpha)),
):
    register_gain_curve(_name, _tfn, _jfn)
