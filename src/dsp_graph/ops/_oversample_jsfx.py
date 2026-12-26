"""JSFX emission helpers for `Oversample` (per-channel and stereo-coupled `ms_pair`)."""

from __future__ import annotations

from collections.abc import Sequence

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.ops.base import JsfxEmitContext
from dsp_graph.ops.dynamic_bias_tube import emit_dynamic_bias_tube_os_subop
from dsp_graph.ops.triode_stage import emit_triode_stage_os_subop
from dsp_graph.ops.waveshapers import emit_shaper_jsfx


def _emit_clr_s1(nid: str) -> str:
    return (
        f"{nid}_u1la.s1_clr(); {nid}_u1lb.s1_clr(); {nid}_d1la.s1_clr(); {nid}_d1lb.s1_clr();\n"
        f"{nid}_u1ra.s1_clr(); {nid}_u1rb.s1_clr(); {nid}_d1ra.s1_clr(); {nid}_d1rb.s1_clr();"
    )


def _emit_clr_s2(nid: str) -> str:
    return (
        f"{nid}_u2la.s2_clr(); {nid}_u2lb.s2_clr(); {nid}_d2la.s2_clr(); {nid}_d2lb.s2_clr();\n"
        f"{nid}_u2ra.s2_clr(); {nid}_u2rb.s2_clr(); {nid}_d2ra.s2_clr(); {nid}_d2rb.s2_clr();"
    )


def emit_oversample_ms_pair(
    nid: str,
    il: str,
    ir: str,
    ol: str,
    or_: str,
    sub_nodes: Sequence[DspNode],
    sub_out: Signal,
    ctx: JsfxEmitContext,
) -> None:
    """Emit JSFX helper and 4x/1x stereo-coupled M/S oversampling loop."""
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
                    f"({ctx.eel(w_e)}) * {ti[0]}" for ti, w_e in zip(inps_t, weights, strict=True)
                ]
                sub_body.append(f"  {ov} = {' + '.join(terms)};")
                sub_vars[(sn.id, 0)] = (ov,)
            else:
                ol_, or__ = f"v_{sn.id}_l", f"v_{sn.id}_r"
                sub_loc.extend([ol_, or__])
                tl = [
                    f"({ctx.eel(w_e)}) * {ti[0]}" for ti, w_e in zip(inps_t, weights, strict=True)
                ]
                tr = [
                    f"({ctx.eel(w_e)}) * {ti[1]}" for ti, w_e in zip(inps_t, weights, strict=True)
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
    ctx.init_clr.append(_emit_clr_s1(nid) + "\n" + _emit_clr_s2(nid))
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


def _emit_per_channel_subnode(
    nid: str,
    sn: DspNode,
    ctx: JsfxEmitContext,
    sub_vars: dict[tuple[str, int], str],
    sub_body: list[str],
    sub_locals: list[str],
    sub_init: list[str],
    sub_upd: list[str],
    sub_sync: list[str],
) -> None:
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
        kind = sad["kind"]
        if kind == "asym_tanh":
            drv = ctx.eel(sad.get("drive", 1.0))
            bias = ctx.eel(sad.get("bias", 0.0))
            ctx.update_lines.append(f"  {snid}_bth = fast_tanh({bias});")
            nrm = (
                ctx.eel(sad["norm"])
                if "norm" in sad
                else f"(1.0 / max({drv} * max(1.0 - {snid}_bth * {snid}_bth, 0.25), 0.0001))"
            )
            ctx.update_lines.append(f"  {snid}_nrm = {nrm};")
            for loc_v in ("_ft_u", "_ft_u2", "_ft_t"):
                if loc_v not in sub_locals:
                    sub_locals.append(loc_v)
            sub_body.append(
                f"  _ft_u = {sv} * {drv} + {bias}; _ft_u > 3.0 ? _ft_t = 1.0 : (_ft_u < -3.0 ? _ft_t = -1.0 : (_ft_u2 = _ft_u * _ft_u; _ft_t = _ft_u * (27.0 + _ft_u2) / (27.0 + 9.0 * _ft_u2);));"
            )
            sub_body.append(f"  {ov} = (_ft_t - {snid}_bth) * {snid}_nrm;")
        else:
            emit_shaper_jsfx(
                kind,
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
                sub_sync.append(
                    f"{nid}_stR.{ap_nm}.ic1eq = {nid}_stL.{ap_nm}.ic1eq; "
                    f"{nid}_stR.{ap_nm}.ic2eq = {nid}_stL.{ap_nm}.ic2eq;"
                )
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
            sub_sync.extend(
                f"{nid}_stR.{sp_nm}_{fl}.{st}.ic1eq = {nid}_stL.{sp_nm}_{fl}.{st}.ic1eq; "
                f"{nid}_stR.{sp_nm}_{fl}.{st}.ic2eq = {nid}_stL.{sp_nm}_{fl}.{st}.ic2eq;"
                for fl in ("lp", "hp")
                for st in ("a", "b")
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
    elif sop == "AnalogBiquad":
        sv = sub_vars[(sn.inputs[0].node_id, sn.inputs[0].port)]
        c_args = ", ".join(ctx.eel(sad[k]) for k in ("bs2", "bs1", "bs0", "as2", "as1", "as0"))
        sub_init.append(f"this.{sn.id}.bq_clr();")
        sub_upd.append(f"this.{sn.id}.bq_set_analog({c_args}, {nid}_sr_os);")
        sub_sync.append(
            f"{nid}_stR.{sn.id}.z1 = {nid}_stL.{sn.id}.z1; {nid}_stR.{sn.id}.z2 = {nid}_stL.{sn.id}.z2;"
        )
        ov = f"v_{sn.id}"
        sub_locals.append(ov)
        sub_body.append(
            f"  {ov} = this.{sn.id}.b0 * {sv} + this.{sn.id}.z1; "
            f"this.{sn.id}.z1 = this.{sn.id}.b1 * {sv} - this.{sn.id}.a1 * {ov} + this.{sn.id}.z2; "
            f"this.{sn.id}.z2 = this.{sn.id}.b2 * {sv} - this.{sn.id}.a2 * {ov};"
        )
        sub_vars[(sn.id, 0)] = ov
    elif sop == "DynamicBiasTube":
        sub_vars[(sn.id, 0)] = emit_dynamic_bias_tube_os_subop(
            nid,
            sn,
            sub_vars[(sn.inputs[0].node_id, sn.inputs[0].port)],
            ctx,
            sub_init,
            sub_upd,
            sub_sync,
            sub_locals,
            sub_body,
        )
    elif sop == "TriodeStage":
        sub_vars[(sn.id, 0)] = emit_triode_stage_os_subop(
            nid,
            sn,
            sub_vars[(sn.inputs[0].node_id, sn.inputs[0].port)],
            ctx,
            sub_init,
            sub_upd,
            sub_sync,
            sub_locals,
            sub_body,
        )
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


def emit_oversample_per_channel(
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
    """Emit JSFX helper and 2x/4x per-channel oversampling loop with optional mono fast-path."""
    sub_vars: dict[tuple[str, int], str] = {}
    sub_body: list[str] = []
    sub_locals: list[str] = []
    sub_init: list[str] = []
    sub_upd: list[str] = []
    sub_sync: list[str] = []
    for sn in sub_nodes:
        _emit_per_channel_subnode(
            nid, sn, ctx, sub_vars, sub_body, sub_locals, sub_init, sub_upd, sub_sync
        )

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
    ctx.init_clr.append(_emit_clr_s1(nid))
    if factor == 4 or mode_kind == "2x_or_4x":
        ctx.init_clr.append(_emit_clr_s2(nid))

    def _os4_ch(ch: str, xi: str, yo: str, st: str) -> list[str]:
        return [
            f"  {nid}_{ch}20 = {nid}_u1{ch}a.s1_brA({xi}); {nid}_{ch}21 = {nid}_u1{ch}b.s1_brB({xi});",
            f"  {nid}_{ch}40 = {nid}_{st}.osfn_{nid}({nid}_u2{ch}a.s2_brA({nid}_{ch}20));",
            f"  {nid}_{ch}41 = {nid}_{st}.osfn_{nid}({nid}_u2{ch}b.s2_brB({nid}_{ch}20));",
            f"  {nid}_{ch}42 = {nid}_{st}.osfn_{nid}({nid}_u2{ch}a.s2_brA({nid}_{ch}21));",
            f"  {nid}_{ch}43 = {nid}_{st}.osfn_{nid}({nid}_u2{ch}b.s2_brB({nid}_{ch}21));",
            f"  {nid}_d{ch}0 = 0.5 * ({nid}_d2{ch}a.s2_brA({nid}_{ch}41) + {nid}_d2{ch}b.s2_brB({nid}_{ch}40));",
            f"  {nid}_d{ch}1 = 0.5 * ({nid}_d2{ch}a.s2_brA({nid}_{ch}43) + {nid}_d2{ch}b.s2_brB({nid}_{ch}42));",
            f"  {yo} = 0.5 * ({nid}_d1{ch}a.s1_brA({nid}_d{ch}1) + {nid}_d1{ch}b.s1_brB({nid}_d{ch}0));",
        ]

    def _os2_ch(ch: str, xi: str, yo: str, st: str) -> list[str]:
        return [
            f"  {nid}_{ch}20 = {nid}_u1{ch}a.s1_brA({xi}); {nid}_{ch}21 = {nid}_u1{ch}b.s1_brB({xi});",
            f"  {nid}_y20{ch} = {nid}_{st}.osfn_{nid}({nid}_{ch}20); {nid}_y21{ch} = {nid}_{st}.osfn_{nid}({nid}_{ch}21);",
            f"  {yo} = 0.5 * ({nid}_d1{ch}a.s1_brA({nid}_y21{ch}) + {nid}_d1{ch}b.s1_brB({nid}_y20{ch}));",
        ]

    def _dyn_lines(chs: Sequence[tuple[str, str, str, str]]) -> list[str]:
        out: list[str] = [f"  {nid}_is1x ? ("]
        out.extend(f"    {yo} = {nid}_{st}.osfn_{nid}({xi});" for _, xi, yo, st in chs)
        out.append("  ) : (")
        if factor == 4 or mode_kind == "2x_or_4x":
            out.append(f"    {nid}_is4x ? (")
            for c in chs:
                out.extend("    " + ln for ln in _os4_ch(*c))
            out.append("    ) : (")
            for c in chs:
                out.extend("    " + ln for ln in _os2_ch(*c))
            out.append("    );")
        else:
            for c in chs:
                out.extend("  " + ln for ln in _os2_ch(*c))
        out.append("  );")
        return out

    l_spec, r_spec = ("l", il, ol, "stL"), ("r", ir, or_, "stR")
    if mode_kind == "fixed":
        fn_ch = _os4_ch if factor == 4 else _os2_ch
        l_lines = fn_ch(*l_spec)
        ctx.sample_lines.extend(l_lines + fn_ch(*r_spec))
        if ctx.emit_mono_fastpath:
            ctx.mono_sample_lines.extend(l_lines)
    else:
        ctx.sample_lines.extend(_dyn_lines((l_spec, r_spec)))
        if ctx.emit_mono_fastpath:
            ctx.mono_sample_lines.extend(_dyn_lines((l_spec,)))
    if ctx.emit_mono_fastpath:
        sync_body = list(sub_sync)
        st_specs = [("u1", 4), ("d1", 4)] + (
            [("u2", 2), ("d2", 2)] if (factor == 4 or mode_kind == "2x_or_4x") else []
        )
        for tag, np_ in st_specs:
            for br in ("a", "b"):
                sync_body.extend(
                    f"{nid}_{tag}r{br}.p{pi}.x1 = {nid}_{tag}l{br}.p{pi}.x1; "
                    f"{nid}_{tag}r{br}.p{pi}.y1 = {nid}_{tag}l{br}.p{pi}.y1;"
                    for pi in range(np_)
                )
        ctx.helper_fns.append(f"function ossync_{nid}() (\n  " + "\n  ".join(sync_body) + "\n);")
        ctx.sync_lr_lines.append(f"ossync_{nid}();")
