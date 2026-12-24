"""Oversampled DAG subgraph op handler (per-channel and stereo-coupled `ms_pair`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspGraph, DspNode, Signal
from dsp_graph.core.params import Val
from dsp_graph.core.registry import get_op_handler, register_op
from dsp_graph.kernels.freqz import get_fft_trigs, next_fft_size
from dsp_graph.kernels.shapers import (
    apply_os2x,
    downsample_fir,
    get_kaiser_os_filter,
    upsample_fir,
)
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.waveshapers import emit_shaper_jsfx

_LTI_SUB_OPS = frozenset({"LR4Split", "SVF", "DCBlock"})


@register_op("Oversample")
class OversampleHandler(BaseOpHandler):
    """HIIR 2x/4x (or dynamically switched) oversampled subgraph wrapper."""

    def has_dynamic_pdc(self, node: DspNode) -> bool:
        return str(node.attr("mode_kind", "fixed")) != "fixed"

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        factor = int(ad["factor"])
        mode_kind = str(ad.get("mode_kind", "fixed"))
        mode_expr = ad.get("mode_expr")
        sub_nodes: Sequence[DspNode] = ad["sub_nodes"]
        sub_out: Signal = ad["sub_output"]
        sr_f = float(ctx.sr)
        dev = ctx.device

        eff_factor = factor
        if mode_kind == "2x_or_4x" and mode_expr is not None:
            eff_factor = (
                4 if float(ctx.eval_val(mode_expr).detach().reshape(-1)[0].item()) >= 0.5 else 2
            )
        elif mode_kind == "4x_or_1x" and mode_expr is not None:
            eff_factor = (
                1 if float(ctx.eval_val(mode_expr).detach().reshape(-1)[0].item()) >= 0.5 else 4
            )
        if not ctx.use_oversampling:
            eff_factor = 1
        elif ctx.max_os_factor is not None:
            mc = max(1, int(ctx.max_os_factor))
            eff_factor = 1 if mc < 2 else min(eff_factor, 2 if mc < 4 else 4)

        has_lti_sub = any(sn.op in _LTI_SUB_OPS for sn in sub_nodes)

        def _eval_sub(z, sr_os: float):
            n_fft_os = next_fft_size(z.shape[-1], 2048) if has_lti_sub else 0
            if n_fft_os > 0:
                get_fft_trigs(n_fft_os, dev)
            sub_ctx = ctx.spawn_sub_context(x_in=z, sr=sr_os, n_fft=n_fft_os)
            for sn in sub_nodes:
                get_op_handler(sn.op).lower_torch(sn, sub_ctx)
            return sub_ctx.get_sig(sub_out)

        if eff_factor == 1:
            out = _eval_sub(sig, sr_f)
        elif not has_lti_sub:

            def _sub_delta(z):
                return _eval_sub(z, sr_f * eff_factor) - z

            if eff_factor == 2:
                out = sig + apply_os2x(sig, _sub_delta)
            else:
                h2 = get_kaiser_os_filter(2, taps_per_phase=16, beta=9.0, device=dev)
                lead_s, n_s = sig.shape[:-1], sig.shape[-1]
                s_flat = int(math.prod(lead_s)) if lead_s else 1
                x2 = upsample_fir(sig.reshape(s_flat, 1, n_s), 2, h2)
                x4 = upsample_fir(x2, 2, h2).reshape(*lead_s, n_s * 4)
                d4 = _sub_delta(x4).reshape(s_flat, 1, n_s * 4)
                d2 = downsample_fir(d4, 2, h2)
                d1 = downsample_fir(d2, 2, h2).reshape(*lead_s, n_s)
                out = sig + d1
        else:
            h2 = get_kaiser_os_filter(2, taps_per_phase=16, beta=9.0, device=dev)
            lead_s, n_s = sig.shape[:-1], sig.shape[-1]
            s_flat = int(math.prod(lead_s)) if lead_s else 1
            x_up = upsample_fir(sig.reshape(s_flat, 1, n_s), 2, h2)
            if eff_factor == 4:
                x_up = upsample_fir(x_up, 2, h2)
            y_os = _eval_sub(x_up.reshape(*lead_s, n_s * eff_factor), sr_f * eff_factor)
            y_dn = y_os.reshape(s_flat, 1, n_s * eff_factor)
            if eff_factor == 4:
                y_dn = downsample_fir(y_dn, 2, h2)
            out = downsample_fir(y_dn, 2, h2).reshape(*lead_s, n_s)
        ctx.set_out(node, out)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ad = node.attr_dict()
        nid = node.id
        factor = int(ad["factor"])
        mode_kind = str(ad.get("mode_kind", "fixed"))
        mode_expr = ad.get("mode_expr")
        sub_nodes: Sequence[DspNode] = ad["sub_nodes"]
        sub_out: Signal = ad["sub_output"]
        ol, or_ = f"os_{nid}_l", f"os_{nid}_r"

        if mode_kind == "2x_or_4x":
            me = ctx.eel(mode_expr)
            ctx.update_lines.extend(
                [
                    f"  {nid}_is4x = ({me} >= 0.5) ? 1 : 0;",
                    f"  {nid}_is1x = 0;",
                    f"  {nid}_sr_os = {nid}_is4x ? (sr_s * 4.0) : (sr_s * 2.0);",
                    f"  pdc_delay = {nid}_is4x ? 5 : 4;",
                ]
            )
        elif mode_kind == "4x_or_1x":
            me = ctx.eel(mode_expr)
            ctx.update_lines.extend(
                [
                    f"  {nid}_is1x = ({me} >= 0.5) ? 1 : 0;",
                    f"  {nid}_is4x = !{nid}_is1x;",
                    f"  {nid}_sr_os = {nid}_is1x ? sr_s : (sr_s * 4.0);",
                    f"  pdc_delay = {nid}_is1x ? 0 : 5;",
                ]
            )
        else:
            ctx.update_lines.extend(
                [
                    f"  {nid}_is4x = {1 if factor == 4 else 0};",
                    f"  {nid}_is1x = 0;",
                    f"  {nid}_sr_os = sr_s * {fmt_num(float(factor))};",
                ]
            )

        if ad.get("ms_pair", False):
            self._emit_ms_pair(nid, il, ir, ol, or_, sub_nodes, sub_out, ctx)
        else:
            self._emit_per_channel(nid, il, ir, ol, or_, factor, mode_kind, sub_nodes, sub_out, ctx)
        ctx.set_vars(node, (ol, or_))

    def _emit_ms_pair(
        self,
        nid: str,
        il: str,
        ir: str,
        ol: str,
        or_: str,
        sub_nodes: Sequence[DspNode],
        sub_out: Signal,
        ctx: JsfxEmitContext,
    ) -> None:
        sub_vars: dict[tuple[str, int], tuple[str, ...]] = {}
        sub_body: list[str] = []
        sub_loc: list[str] = []
        sub_init: list[str] = []
        for sn in sub_nodes:
            snid, sad, sop = f"{nid}_{sn.id}", sn.attr_dict(), sn.op
            if sop == "Input":
                sub_vars[(sn.id, 0)] = ("m_os", "s_os")
            elif sop == "SplitCh":
                t = sub_vars[(sn.inputs[0].node_id, sn.inputs[0].port)]
                sub_vars[(sn.id, 0)] = (t[0],)
                sub_vars[(sn.id, 1)] = (t[1],)
            elif sop == "MergeCh":
                sub_vars[(sn.id, 0)] = (
                    sub_vars[(sn.inputs[0].node_id, sn.inputs[0].port)][0],
                    sub_vars[(sn.inputs[1].node_id, sn.inputs[1].port)][0],
                )
            elif sop == "MSMatrix":
                a, b = sub_vars[(sn.inputs[0].node_id, sn.inputs[0].port)]
                oa, ob = f"v_{sn.id}_a", f"v_{sn.id}_b"
                sub_loc.extend([oa, ob])
                if sad["mode"] == "to_ms":
                    sub_body.append(f"  {oa} = 0.5 * ({a} + {b}); {ob} = 0.5 * ({a} - {b});")
                else:
                    sub_body.append(f"  {oa} = {a} + {b}; {ob} = {a} - {b};")
                sub_vars[(sn.id, 0)] = (oa, ob)
            elif sop == "SVF" and sad["mode"] == "hp1":
                t = sub_vars[(sn.inputs[0].node_id, sn.inputs[0].port)]
                fc_e = ctx.eel(sad["fc_hz"])
                ctx.update_lines.append(
                    f"  {snid}_a = exp(-2.0 * $pi * max(1.0, {fc_e}) / {nid}_sr_os);"
                )
                sub_init.append(f"{snid}_st.hp1_clr();")
                ov = f"v_{sn.id}"
                sub_loc.append(ov)
                sub_body.append(f"  {ov} = {snid}_st.hp1_proc({t[0]}, {snid}_a);")
                sub_vars[(sn.id, 0)] = (ov,)
            elif sop == "Waveshaper":
                t = sub_vars[(sn.inputs[0].node_id, sn.inputs[0].port)]
                if len(t) == 1:
                    ov = f"v_{sn.id}"
                    sub_loc.append(ov)
                    pairs_ms: tuple[tuple[str, str, str], ...] = ((t[0], ov, ""),)
                else:
                    ol_, or__ = f"v_{sn.id}_l", f"v_{sn.id}_r"
                    sub_loc.extend([ol_, or__])
                    pairs_ms = ((t[0], ol_, "_l"), (t[1], or__, "_r"))
                emit_shaper_jsfx(
                    sad["kind"],
                    sad,
                    ctx,
                    nid=snid,
                    pairs=pairs_ms,
                    target_lines=sub_body,
                    guarded=True,
                    default_knee_ratio=0.70,
                )
                sub_vars[(sn.id, 0)] = tuple(yo for _, yo, _ in pairs_ms)
            elif sop == "ParallelSum":
                weights = sad["weights"]
                inps_t = [sub_vars[(sr_ref.node_id, sr_ref.port)] for sr_ref in sn.inputs]
                if len(inps_t[0]) == 1:
                    ov = f"v_{sn.id}"
                    sub_loc.append(ov)
                    terms = [
                        f"({ctx.eel(w_e)}) * {ti[0]}"
                        for ti, w_e in zip(inps_t, weights, strict=True)
                    ]
                    sub_body.append(f"  {ov} = {' + '.join(terms)};")
                    sub_vars[(sn.id, 0)] = (ov,)
                else:
                    ol_, or__ = f"v_{sn.id}_l", f"v_{sn.id}_r"
                    sub_loc.extend([ol_, or__])
                    tl = [
                        f"({ctx.eel(w_e)}) * {ti[0]}"
                        for ti, w_e in zip(inps_t, weights, strict=True)
                    ]
                    tr = [
                        f"({ctx.eel(w_e)}) * {ti[1]}"
                        for ti, w_e in zip(inps_t, weights, strict=True)
                    ]
                    sub_body.append(f"  {ol_} = {' + '.join(tl)}; {or__} = {' + '.join(tr)};")
                    sub_vars[(sn.id, 0)] = (ol_, or__)
            else:
                raise ValueError(f"Unsupported ms_pair Oversample op: {sop!r}")
        ret_a, ret_b = sub_vars[(sub_out.node_id, sub_out.port)]
        loc_str = f" local({', '.join(sub_loc)})" if sub_loc else ""
        ctx.helper_fns.append(
            f"function osms_{nid}(m_os, s_os){loc_str} (\n"
            + "\n".join(sub_body)
            + f"\n  {nid}_oa = {ret_a}; {nid}_ob = {ret_b};\n);"
        )
        ctx.init_clr.extend(sub_init)
        ctx.init_clr.append(
            f"{nid}_u1la.s1_clr(); {nid}_u1lb.s1_clr(); {nid}_d1la.s1_clr(); {nid}_d1lb.s1_clr();\n"
            f"{nid}_u1ra.s1_clr(); {nid}_u1rb.s1_clr(); {nid}_d1ra.s1_clr(); {nid}_d1rb.s1_clr();\n"
            f"{nid}_u2la.s2_clr(); {nid}_u2lb.s2_clr(); {nid}_d2la.s2_clr(); {nid}_d2lb.s2_clr();\n"
            f"{nid}_u2ra.s2_clr(); {nid}_u2rb.s2_clr(); {nid}_d2ra.s2_clr(); {nid}_d2rb.s2_clr();"
        )
        ctx.sample_lines.extend(
            [
                f"  {nid}_is1x ? (",
                f"    osms_{nid}({il}, {ir}); {ol} = {nid}_oa; {or_} = {nid}_ob;",
                "  ) : (",
                f"    {nid}_m20 = {nid}_u1la.s1_brA({il}); {nid}_m21 = {nid}_u1lb.s1_brB({il});",
                f"    {nid}_s20 = {nid}_u1ra.s1_brA({ir}); {nid}_s21 = {nid}_u1rb.s1_brB({ir});",
                f"    osms_{nid}({nid}_u2la.s2_brA({nid}_m20), {nid}_u2ra.s2_brA({nid}_s20)); {nid}_l40 = {nid}_oa; {nid}_r40 = {nid}_ob;",
                f"    osms_{nid}({nid}_u2lb.s2_brB({nid}_m20), {nid}_u2rb.s2_brB({nid}_s20)); {nid}_l41 = {nid}_oa; {nid}_r41 = {nid}_ob;",
                f"    osms_{nid}({nid}_u2la.s2_brA({nid}_m21), {nid}_u2ra.s2_brA({nid}_s21)); {nid}_l42 = {nid}_oa; {nid}_r42 = {nid}_ob;",
                f"    osms_{nid}({nid}_u2lb.s2_brB({nid}_m21), {nid}_u2rb.s2_brB({nid}_s21)); {nid}_l43 = {nid}_oa; {nid}_r43 = {nid}_ob;",
                f"    {nid}_dl0 = 0.5 * ({nid}_d2la.s2_brA({nid}_l41) + {nid}_d2lb.s2_brB({nid}_l40));",
                f"    {nid}_dl1 = 0.5 * ({nid}_d2la.s2_brA({nid}_l43) + {nid}_d2lb.s2_brB({nid}_l42));",
                f"    {ol} = 0.5 * ({nid}_d1la.s1_brA({nid}_dl1) + {nid}_d1lb.s1_brB({nid}_dl0));",
                f"    {nid}_dr0 = 0.5 * ({nid}_d2ra.s2_brA({nid}_r41) + {nid}_d2rb.s2_brB({nid}_r40));",
                f"    {nid}_dr1 = 0.5 * ({nid}_d2ra.s2_brA({nid}_r43) + {nid}_d2rb.s2_brB({nid}_r42));",
                f"    {or_} = 0.5 * ({nid}_d1ra.s1_brA({nid}_dr1) + {nid}_d1rb.s1_brB({nid}_dr0));",
                "  );",
            ]
        )

    def _emit_per_channel(
        self,
        nid: str,
        il: str,
        ir: str,
        ol: str,
        or_: str,
        factor: int,
        mode_kind: str,
        sub_nodes: Sequence[DspNode],
        sub_out: Signal,
        ctx: JsfxEmitContext,
    ) -> None:
        sub_vars: dict[tuple[str, int], str] = {}
        sub_body: list[str] = []
        sub_locals: list[str] = []
        sub_init: list[str] = []
        sub_upd: list[str] = []
        for sn in sub_nodes:
            snid, sad, sop = f"{nid}_{sn.id}", sn.attr_dict(), sn.op
            if sop == "Input":
                sub_vars[(sn.id, 0)] = "x_os"
            elif sop == "Gain":
                sv = sub_vars[(sn.inputs[0].node_id, sn.inputs[0].port)]
                ov = f"v_{sn.id}"
                sub_locals.append(ov)
                sub_body.append(f"  {ov} = {sv} * {ctx.eel(sad['gain'])};")
                sub_vars[(sn.id, 0)] = ov
            elif sop == "Waveshaper":
                sv = sub_vars[(sn.inputs[0].node_id, sn.inputs[0].port)]
                ov = f"v_{sn.id}"
                sub_locals.append(ov)
                emit_shaper_jsfx(
                    sad["kind"],
                    sad,
                    ctx,
                    nid=snid,
                    pairs=((sv, ov, ""),),
                    target_lines=sub_body,
                    guarded=False,
                    default_knee_ratio=0.82,
                )
                sub_vars[(sn.id, 0)] = ov
            elif sop == "LR4Split":
                sv = sub_vars[(sn.inputs[0].node_id, sn.inputs[0].port)]
                freqs_raw = sad["freqs_hz"]
                cur_v = [sv]
                for s_idx, f_expr in enumerate(freqs_raw):
                    f_str = ctx.eel(f_expr)
                    for b_idx in range(s_idx):
                        ap_nm = f"{sn.id}_ap{s_idx}_b{b_idx}"
                        sub_init.append(f"this.{ap_nm}.svf_clr();")
                        sub_upd.append(f"this.{ap_nm}.svf_set({f_str}, {nid}_sr_os);")
                        nv = f"ap_{sn.id}_{s_idx}_{b_idx}"
                        sub_locals.append(nv)
                        sub_body.append(f"  {nv} = this.{ap_nm}.svf_ap2({cur_v[b_idx]});")
                        cur_v[b_idx] = nv
                    src_v = cur_v[-1]
                    sp_nm = f"{sn.id}_s{s_idx}"
                    sub_init.append(f"this.{sp_nm}_lp.lr4_clr(); this.{sp_nm}_hp.lr4_clr();")
                    sub_upd.append(
                        f"this.{sp_nm}_lp.lr4_set({f_str}, {nid}_sr_os); this.{sp_nm}_hp.lr4_set({f_str}, {nid}_sr_os);"
                    )
                    lv, hv = f"lo_{sn.id}_{s_idx}", f"hi_{sn.id}_{s_idx}"
                    sub_locals.extend([lv, hv])
                    sub_body.append(
                        f"  {lv} = this.{sp_nm}_lp.lr4_lp({src_v}); {hv} = this.{sp_nm}_hp.lr4_hp({src_v});"
                    )
                    cur_v[-1] = lv
                    cur_v.append(hv)
                for b_idx in range(len(freqs_raw) + 1):
                    sub_vars[(sn.id, b_idx)] = cur_v[b_idx]
            elif sop == "ParallelSum":
                weights = sad["weights"]
                terms = [
                    f"({ctx.eel(w_e)}) * {sub_vars[(sr_ref.node_id, sr_ref.port)]}"
                    for sr_ref, w_e in zip(sn.inputs, weights, strict=True)
                ]
                ov = f"v_{sn.id}"
                sub_locals.append(ov)
                sub_body.append(f"  {ov} = {' + '.join(terms)};")
                sub_vars[(sn.id, 0)] = ov
            else:
                raise ValueError(f"Unsupported Oversample subgraph op in JSFX emitter: {sop!r}")
        ret_v = sub_vars[(sub_out.node_id, sub_out.port)]
        loc_str = f" local({', '.join(sub_locals)})" if sub_locals else ""
        ctx.helper_fns.append(
            f"function osfn_{nid}(x_os){loc_str} (\n" + "\n".join(sub_body) + f"\n  {ret_v};\n);"
        )
        if sub_init:
            ctx.helper_fns.append(f"function osclr_{nid}() (\n  " + "\n  ".join(sub_init) + "\n);")
            ctx.helper_fns.append(f"function osupd_{nid}() (\n  " + "\n  ".join(sub_upd) + "\n);")
            ctx.init_clr.append(f"{nid}_stL.osclr_{nid}(); {nid}_stR.osclr_{nid}();")
            ctx.update_lines.append(f"  {nid}_stL.osupd_{nid}(); {nid}_stR.osupd_{nid}();")
        ctx.init_clr.append(
            f"{nid}_u1la.s1_clr(); {nid}_u1lb.s1_clr(); {nid}_d1la.s1_clr(); {nid}_d1lb.s1_clr();\n"
            f"{nid}_u1ra.s1_clr(); {nid}_u1rb.s1_clr(); {nid}_d1ra.s1_clr(); {nid}_d1rb.s1_clr();"
        )
        if factor == 4 or mode_kind == "2x_or_4x":
            ctx.init_clr.append(
                f"{nid}_u2la.s2_clr(); {nid}_u2lb.s2_clr(); {nid}_d2la.s2_clr(); {nid}_d2lb.s2_clr();\n"
                f"{nid}_u2ra.s2_clr(); {nid}_u2rb.s2_clr(); {nid}_d2ra.s2_clr(); {nid}_d2rb.s2_clr();"
            )
        ctx.sample_lines.extend(
            [
                f"  {nid}_is1x ? (",
                f"    {ol} = {nid}_stL.osfn_{nid}({il});",
                f"    {or_} = {nid}_stR.osfn_{nid}({ir});",
                "  ) : (",
                f"    {nid}_l20 = {nid}_u1la.s1_brA({il}); {nid}_l21 = {nid}_u1lb.s1_brB({il});",
                f"    {nid}_r20 = {nid}_u1ra.s1_brA({ir}); {nid}_r21 = {nid}_u1rb.s1_brB({ir});",
            ]
        )
        if factor == 4 or mode_kind == "2x_or_4x":
            ctx.sample_lines.extend(
                [
                    f"    {nid}_is4x ? (",
                    f"      {nid}_l40 = {nid}_stL.osfn_{nid}({nid}_u2la.s2_brA({nid}_l20));",
                    f"      {nid}_l41 = {nid}_stL.osfn_{nid}({nid}_u2lb.s2_brB({nid}_l20));",
                    f"      {nid}_l42 = {nid}_stL.osfn_{nid}({nid}_u2la.s2_brA({nid}_l21));",
                    f"      {nid}_l43 = {nid}_stL.osfn_{nid}({nid}_u2lb.s2_brB({nid}_l21));",
                    f"      {nid}_dl0 = 0.5 * ({nid}_d2la.s2_brA({nid}_l41) + {nid}_d2lb.s2_brB({nid}_l40));",
                    f"      {nid}_dl1 = 0.5 * ({nid}_d2la.s2_brA({nid}_l43) + {nid}_d2lb.s2_brB({nid}_l42));",
                    f"      {ol} = 0.5 * ({nid}_d1la.s1_brA({nid}_dl1) + {nid}_d1lb.s1_brB({nid}_dl0));",
                    f"      {nid}_r40 = {nid}_stR.osfn_{nid}({nid}_u2ra.s2_brA({nid}_r20));",
                    f"      {nid}_r41 = {nid}_stR.osfn_{nid}({nid}_u2rb.s2_brB({nid}_r20));",
                    f"      {nid}_r42 = {nid}_stR.osfn_{nid}({nid}_u2ra.s2_brA({nid}_r21));",
                    f"      {nid}_r43 = {nid}_stR.osfn_{nid}({nid}_u2rb.s2_brB({nid}_r21));",
                    f"      {nid}_dr0 = 0.5 * ({nid}_d2ra.s2_brA({nid}_r41) + {nid}_d2rb.s2_brB({nid}_r40));",
                    f"      {nid}_dr1 = 0.5 * ({nid}_d2ra.s2_brA({nid}_r43) + {nid}_d2rb.s2_brB({nid}_r42));",
                    f"      {or_} = 0.5 * ({nid}_d1ra.s1_brA({nid}_dr1) + {nid}_d1rb.s1_brB({nid}_dr0));",
                    "    ) : (",
                    f"      {ol} = 0.5 * ({nid}_d1la.s1_brA({nid}_stL.osfn_{nid}({nid}_l21)) + {nid}_d1lb.s1_brB({nid}_stL.osfn_{nid}({nid}_l20)));",
                    f"      {or_} = 0.5 * ({nid}_d1ra.s1_brA({nid}_stR.osfn_{nid}({nid}_r21)) + {nid}_d1rb.s1_brB({nid}_stR.osfn_{nid}({nid}_r20)));",
                    "    );",
                ]
            )
        else:
            ctx.sample_lines.extend(
                [
                    f"    {ol} = 0.5 * ({nid}_d1la.s1_brA({nid}_stL.osfn_{nid}({nid}_l21)) + {nid}_d1lb.s1_brB({nid}_stL.osfn_{nid}({nid}_l20)));",
                    f"    {or_} = 0.5 * ({nid}_d1ra.s1_brA({nid}_stR.osfn_{nid}({nid}_r21)) + {nid}_d1rb.s1_brB({nid}_stR.osfn_{nid}({nid}_r20)));",
                ]
            )
        ctx.sample_lines.append("  );")


class OversampleBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `Oversample`."""

    def oversample(
        self,
        x: Signal,
        *,
        factor: int = 2,
        sub_fn: Any,
        mode_kind: str = "fixed",
        mode_expr: Val | None = None,
        ms_pair: bool = False,
        name: str | None = None,
    ) -> Signal:
        if factor not in (2, 4):
            raise ValueError(f"oversample factor must be 2 or 4, got {factor}")
        if mode_kind not in ("fixed", "2x_or_4x", "4x_or_1x"):
            raise ValueError(f"Unknown oversample mode_kind {mode_kind!r}")
        if mode_kind != "fixed" and mode_expr is None:
            raise ValueError(f"oversample mode_kind={mode_kind!r} requires mode_expr")
        sub_b = self.spawn_sub_builder("os", desc=f"OS subgraph for {self.name}")
        sub_in = sub_b.input(channels="ms" if ms_pair else x.channels, name="os_in")
        sub_out = sub_fn(sub_b, sub_in)
        sub_graph = DspGraph(
            name=sub_b.name,
            desc=sub_b.desc,
            js_path=sub_b.js_path,
            category=self.category,
            params=(),
            derived=(),
            nodes=tuple(sub_b._nodes),
            output=sub_out,
            pdc_samples=0,
        )
        add_pdc = 4 if (factor == 2 and mode_kind == "fixed") else 5
        return self._add(
            "Oversample",
            (x,),
            ((x.channels, x.pdc + add_pdc, name or ""),),
            {
                "factor": int(factor),
                "mode_kind": mode_kind,
                "mode_expr": mode_expr,
                "ms_pair": bool(ms_pair),
                "sub_nodes": sub_graph.nodes,
                "sub_output": sub_graph.output,
            },
            name=name,
        )[0]
