"""Lookahead true-peak limiter op handlers (4 ops)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.kernels.ar_env import frame_ar_env
from dsp_graph.kernels.freqz import (
    cytomic_hp2_freqz,
    cytomic_lp2_freqz,
    get_fft_trigs,
    next_fft_size,
)
from dsp_graph.kernels.shapers import (
    downsample_fir,
    get_kaiser_os_filter,
    soft_knee_clip,
    upsample_fir,
)
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext
from dsp_graph.passes.eel_allocator import next_pow2


@register_op("OversampleTPClip")
class OversampleTPClipHandler(BaseOpHandler):
    """4x HIIR up/down + LR4 sub-shave + 0 ms broadband soft-clip + TP/sub_pk taps."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        bs, n_samps = ctx.batch_size, ctx.n_samples
        sr_f, dev = float(ctx.sr), ctx.device
        sub_fc = float(ad["sub_fc_hz"])
        sub_shave = ctx.eval_val(ad["sub_shave_db"])
        bb_amt = ctx.eval_val(ad["bb_clip_amt"])
        lim_c = ctx.eval_val(ad["lim_ceil"])
        sub_c = lim_c * (0.86 - 0.16 * sub_shave)
        sub_k = sub_c * 0.55
        bb_c = lim_c * 0.992
        bb_k = lim_c * 0.78

        eff_factor = 4
        if not ctx.use_oversampling:
            eff_factor = 1
        elif ctx.max_os_factor is not None:
            mc = max(1, int(ctx.max_os_factor))
            eff_factor = 1 if mc < 2 else (2 if mc < 4 else 4)

        if eff_factor == 1:
            x_os = sig
            h2 = None
        else:
            h2 = get_kaiser_os_filter(2, taps_per_phase=16, beta=9.0, device=dev)
            x_up = upsample_fir(sig.reshape(bs * 2, 1, n_samps), 2, h2)
            if eff_factor == 4:
                x_up = upsample_fir(x_up, 2, h2)
            x_os = x_up.reshape(bs, 2, n_samps * eff_factor)

        n_os = n_samps * eff_factor
        n_fft_os = next_fft_size(n_os, 2048)
        get_fft_trigs(n_fft_os, dev)
        x_sp = torch.fft.rfft(x_os, n=n_fft_os, dim=-1)
        lo_os = torch.fft.irfft(
            x_sp * (cytomic_lp2_freqz(sub_fc, sr_f * eff_factor, n_fft_os, dev) ** 2),
            n=n_fft_os,
            dim=-1,
        )[..., :n_os]
        hi_os = torch.fft.irfft(
            x_sp * (cytomic_hp2_freqz(sub_fc, sr_f * eff_factor, n_fft_os, dev) ** 2),
            n=n_fft_os,
            dim=-1,
        )[..., :n_os]
        sub_gate = torch.clamp((sub_shave - 0.01) / 0.02, 0.0, 1.0)
        y_os = x_os + sub_gate * ((soft_knee_clip(lo_os, sub_c, sub_k) + hi_os) - x_os)
        y_os = y_os + bb_amt * (soft_knee_clip(y_os, bb_c, bb_k) - y_os)

        if eff_factor == 1:
            y_shv = y_os
        else:
            # Delta-add keeps the oversampled passband flat to 22 kHz.
            if h2 is None:
                raise RuntimeError("oversample_tp_clip FIR kernel missing for oversampled mode")
            d_dn = (y_os - x_os).reshape(bs * 2, 1, n_os)
            if eff_factor == 4:
                d_dn = downsample_fir(d_dn, 2, h2)
            d1 = downsample_fir(d_dn, 2, h2).reshape(bs, 2, n_samps)
            y_shv = sig + d1

        y_v = y_os.reshape(bs, 2, n_samps, eff_factor)
        tpl = torch.maximum(y_v[:, 0].abs().amax(dim=-1), y_shv[:, 0].abs())
        tpr = torch.maximum(y_v[:, 1].abs().amax(dim=-1), y_shv[:, 1].abs())
        tpm = torch.maximum(
            (0.5 * (y_v[:, 0] + y_v[:, 1])).abs().amax(dim=-1),
            (0.5 * (y_shv[:, 0] + y_shv[:, 1])).abs(),
        )
        tps = torch.maximum(
            (0.5 * (y_v[:, 0] - y_v[:, 1])).abs().amax(dim=-1),
            (0.5 * (y_shv[:, 0] - y_shv[:, 1])).abs(),
        )
        sub_pk = lo_os.reshape(bs, 2, n_samps, eff_factor).abs().amax(dim=(1, 3)).unsqueeze(1)
        ctx.set_out(node, y_shv, 0)
        ctx.set_out(node, torch.stack([tpl, tpr], dim=1), 1)
        ctx.set_out(node, torch.stack([tpm, tps], dim=1), 2)
        ctx.set_out(node, sub_pk, 3)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ad = node.attr_dict()
        nid = node.id
        sub_fc = fmt_num(float(ad["sub_fc_hz"]))
        sub_db_e, bb_e, lc_e = (
            ctx.eel(ad["sub_shave_db"]),
            ctx.eel(ad["bb_clip_amt"]),
            ctx.eel(ad["lim_ceil"]),
        )
        ctx.helper_fns.append(
            f"function {nid}_s4(x) local(lo, hi, ls, y) (\n"
            f"  lo = this.lp_b.bq_proc(this.lp_a.bq_proc(x));\n"
            f"  hi = this.hp_b.bq_proc(this.hp_a.bq_proc(x));\n"
            f"  this.sub_pk = max(this.sub_pk, abs(lo));\n"
            f"  {nid}_shon ? (ls = soft_knee_clip(lo, {nid}_sc, {nid}_sk); y = ls + hi;) : (y = x;);\n"
            f"  {nid}_bb > 0.001 ? (y + {nid}_bb * (soft_knee_clip(y, {nid}_bc, {nid}_bk) - y)) : y;\n);"
        )
        ctx.init_clr.append(
            f"{nid}_u1la.s1_clr(); {nid}_u1lb.s1_clr(); {nid}_u2la.s2_clr(); {nid}_u2lb.s2_clr(); "
            f"{nid}_d2la.s2_clr(); {nid}_d2lb.s2_clr(); {nid}_d1la.s1_clr(); {nid}_d1lb.s1_clr(); "
            f"{nid}_u1ra.s1_clr(); {nid}_u1rb.s1_clr(); {nid}_u2ra.s2_clr(); {nid}_u2rb.s2_clr(); "
            f"{nid}_d2ra.s2_clr(); {nid}_d2rb.s2_clr(); {nid}_d1ra.s1_clr(); {nid}_d1rb.s1_clr(); "
            f"{nid}_sL.lp_a.bq_clr(); {nid}_sL.lp_b.bq_clr(); {nid}_sL.hp_a.bq_clr(); {nid}_sL.hp_b.bq_clr(); {nid}_sL.sub_pk = 0.0; "
            f"{nid}_sR.lp_a.bq_clr(); {nid}_sR.lp_b.bq_clr(); {nid}_sR.hp_a.bq_clr(); {nid}_sR.hp_b.bq_clr(); {nid}_sR.sub_pk = 0.0;"
        )
        ctx.update_lines.extend(
            [
                f"  {nid}_sr4 = sr_s * 4.0; {nid}_sdb = {sub_db_e}; {nid}_shon = {nid}_sdb > 0.01 ? 1 : 0;",
                f"  {nid}_lc = {lc_e}; {nid}_sc = {nid}_lc * (0.86 - 0.16 * {nid}_sdb); {nid}_sk = {nid}_sc * 0.55;",
                f"  {nid}_bc = {nid}_lc * 0.992; {nid}_bk = {nid}_lc * 0.78; {nid}_bb = {bb_e};",
                f"  {nid}_sL.lp_a.bq_set_lp({sub_fc}, {nid}_sr4); {nid}_sL.lp_b.bq_set_lp({sub_fc}, {nid}_sr4);",
                f"  {nid}_sL.hp_a.bq_set_hp({sub_fc}, {nid}_sr4); {nid}_sL.hp_b.bq_set_hp({sub_fc}, {nid}_sr4);",
                f"  {nid}_sR.lp_a.bq_set_lp({sub_fc}, {nid}_sr4); {nid}_sR.lp_b.bq_set_lp({sub_fc}, {nid}_sr4);",
                f"  {nid}_sR.hp_a.bq_set_hp({sub_fc}, {nid}_sr4); {nid}_sR.hp_b.bq_set_hp({sub_fc}, {nid}_sr4);",
            ]
        )
        ol, or_ = f"os_{nid}_l", f"os_{nid}_r"
        tpl, tpr = f"os_{nid}_tpl", f"os_{nid}_tpr"
        tpm, tps, spk = f"os_{nid}_tpm", f"os_{nid}_tps", f"os_{nid}_spk"
        ctx.sample_lines.extend(
            [
                f"  {nid}_sL.sub_pk = 0.0; {nid}_l20 = {nid}_u1la.s1_brA({il}); {nid}_l21 = {nid}_u1lb.s1_brB({il});",
                f"  {nid}_l40 = {nid}_sL.{nid}_s4({nid}_u2la.s2_brA({nid}_l20)); {nid}_l41 = {nid}_sL.{nid}_s4({nid}_u2lb.s2_brB({nid}_l20));",
                f"  {nid}_l42 = {nid}_sL.{nid}_s4({nid}_u2la.s2_brA({nid}_l21)); {nid}_l43 = {nid}_sL.{nid}_s4({nid}_u2lb.s2_brB({nid}_l21));",
                f"  {tpl} = max(max(abs({nid}_l40), abs({nid}_l41)), max(abs({nid}_l42), abs({nid}_l43)));",
                f"  {nid}_dl0 = 0.5 * ({nid}_d2la.s2_brA({nid}_l41) + {nid}_d2lb.s2_brB({nid}_l40)); {nid}_dl1 = 0.5 * ({nid}_d2la.s2_brA({nid}_l43) + {nid}_d2lb.s2_brB({nid}_l42));",
                f"  {ol} = 0.5 * ({nid}_d1la.s1_brA({nid}_dl1) + {nid}_d1lb.s1_brB({nid}_dl0));",
                f"  {nid}_sR.sub_pk = 0.0; {nid}_r20 = {nid}_u1ra.s1_brA({ir}); {nid}_r21 = {nid}_u1rb.s1_brB({ir});",
                f"  {nid}_r40 = {nid}_sR.{nid}_s4({nid}_u2ra.s2_brA({nid}_r20)); {nid}_r41 = {nid}_sR.{nid}_s4({nid}_u2rb.s2_brB({nid}_r20));",
                f"  {nid}_r42 = {nid}_sR.{nid}_s4({nid}_u2ra.s2_brA({nid}_r21)); {nid}_r43 = {nid}_sR.{nid}_s4({nid}_u2rb.s2_brB({nid}_r21));",
                f"  {tpr} = max(max(abs({nid}_r40), abs({nid}_r41)), max(abs({nid}_r42), abs({nid}_r43)));",
                f"  {nid}_dr0 = 0.5 * ({nid}_d2ra.s2_brA({nid}_r41) + {nid}_d2rb.s2_brB({nid}_r40)); {nid}_dr1 = 0.5 * ({nid}_d2ra.s2_brA({nid}_r43) + {nid}_d2rb.s2_brB({nid}_r42));",
                f"  {or_} = 0.5 * ({nid}_d1ra.s1_brA({nid}_dr1) + {nid}_d1rb.s1_brB({nid}_dr0));",
                f"  {tpl} = max({tpl}, abs({ol})); {tpr} = max({tpr}, abs({or_}));",
                f"  {tpm} = max(max(max(0.5*abs({nid}_l40+{nid}_r40), 0.5*abs({nid}_l41+{nid}_r41)), max(0.5*abs({nid}_l42+{nid}_r42), 0.5*abs({nid}_l43+{nid}_r43))), 0.5*abs({ol}+{or_}));",
                f"  {tps} = max(max(max(0.5*abs({nid}_l40-{nid}_r40), 0.5*abs({nid}_l41-{nid}_r41)), max(0.5*abs({nid}_l42-{nid}_r42), 0.5*abs({nid}_l43-{nid}_r43))), 0.5*abs({ol}-{or_}));",
                f"  {spk} = max({nid}_sL.sub_pk, {nid}_sR.sub_pk);",
            ]
        )
        ctx.set_vars(node, (ol, or_), 0)
        ctx.set_vars(node, (tpl, tpr), 1)
        ctx.set_vars(node, (tpm, tps), 2)
        ctx.set_vars(node, (spk,), 3)


@register_op("LookaheadPeakPool")
class LookaheadPeakPoolHandler(BaseOpHandler):
    """Causal sliding max pool over `[n - la_len .. n]`."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        la_len = int(node.attr("la_len"))
        ctx.set_out(node, F.max_pool1d(F.pad(sig, (la_len, 0)), kernel_size=la_len + 1, stride=1))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        in_tup = ctx.get_vars(node.inputs[0])
        nid = node.id
        la_len = int(node.attr("la_len"))
        rsz = max(8, next_pow2(la_len + 2))
        rmask = rsz - 1
        outs: list[str] = []
        for ci, iv in enumerate(in_tup):
            suf = "" if len(in_tup) == 1 else ("_l" if ci == 0 else "_r")
            rb = ctx.mem.alloc(rsz)
            ctx.extra_init_lines.append(f"{nid}_rb{suf} = {rb};")
            ctx.init_clr.append(f"{nid}_pk{suf} = 0.0;")
            ov = f"lapk_{nid}{suf}"
            outs.append(ov)
            ctx.sample_lines.extend(
                [
                    f"  {nid}_old{suf} = {nid}_rb{suf}[({nid}_i - {la_len + 1}) & {rmask}]; {nid}_rb{suf}[{nid}_i] = {iv};",
                    f"  {iv} >= {nid}_pk{suf} ? ({nid}_pk{suf} = {iv};) : ({nid}_old{suf} >= {nid}_pk{suf} * 0.9999 ? (",
                    f"    {nid}_pk{suf} = 0.0; {nid}_m = 0; loop({la_len + 1}, {nid}_pk{suf} = max({nid}_pk{suf}, {nid}_rb{suf}[({nid}_i - {nid}_m) & {rmask}]); {nid}_m += 1;);",
                    f"  )); {ov} = {nid}_pk{suf};",
                ]
            )
        ctx.init_clr.append(f"{nid}_i = 0;")
        ctx.sample_lines.append(f"  {nid}_i = ({nid}_i + 1) & {rmask};")
        ctx.set_vars(node, tuple(outs))


@register_op("DualReleaseEnv")
class DualReleaseEnvHandler(BaseOpHandler):
    """Program-dependent fast-transient / slow-sustain GR follower."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        tgt_gr = ctx.get_sig(node.inputs[0])
        beta = ctx.get_sig(node.inputs[1])
        ad = node.attr_dict()
        bs, n_ch, n_samps = ctx.batch_size, tgt_gr.shape[1], ctx.n_samples
        sr_f = float(ctx.sr)
        att_ms = ctx.eval_val(ad["att_ms"])
        rel_tr = ctx.eval_val(ad["rel_trans_ms"])
        rel_su = ctx.eval_val(ad["rel_sus_ms"])
        rel_sl = ctx.eval_val(ad["rel_slow_ms"])
        max_sw = float(ad["max_slow_w"])
        a_att = torch.exp(-1.0 / (sr_f * att_ms.clamp(min=0.05) * 0.001))
        r_tr = 1.0 - torch.exp(-1.0 / (sr_f * rel_tr.clamp(min=0.05) * 0.001))
        r_su = 1.0 - torch.exp(-1.0 / (sr_f * rel_su.clamp(min=0.05) * 0.001))
        a_rel_dyn = 1.0 - (r_su + beta * (r_tr - r_su))
        a_sl = torch.exp(-1.0 / (sr_f * rel_sl.clamp(min=0.05) * 0.001))
        w_slow = max_sw * (1.0 - beta)
        w_fast = 1.0 - w_slow
        aa_e = a_att.reshape(-1, 1).expand(bs, n_ch)
        asl_e = a_sl.reshape(-1, 1).expand(bs, n_ch)
        gr_f = frame_ar_env(
            tgt_gr,
            aa_e,
            a_rel_dyn.expand(bs, n_ch, n_samps),
            hop=16,
            init_val=1.0,
            direction=-1,
            pool="min",
            backend=ctx.ar_backend,
        )
        gr_s = frame_ar_env(
            tgt_gr,
            aa_e,
            asl_e,
            hop=16,
            init_val=1.0,
            direction=-1,
            pool="min",
            backend=ctx.ar_backend,
        )
        ctx.set_out(node, torch.minimum(tgt_gr, w_fast * gr_f + w_slow * gr_s))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        in_tup = ctx.get_vars(node.inputs[0])
        beta_v = ctx.get_vars(node.inputs[1])[0]
        ad = node.attr_dict()
        nid = node.id
        att_e, rtr_e = ctx.eel(ad["att_ms"]), ctx.eel(ad["rel_trans_ms"])
        rsu_e, rsl_e = ctx.eel(ad["rel_sus_ms"]), ctx.eel(ad["rel_slow_ms"])
        max_sw = fmt_num(float(ad["max_slow_w"]))
        ctx.update_lines.extend(
            [
                f"  {nid}_att = 1.0 - exp(-1.0 / (sr_s * max({att_e}, 0.05) * 0.001));",
                f"  {nid}_rtr = 1.0 - exp(-1.0 / (sr_s * max({rtr_e}, 0.05) * 0.001));",
                f"  {nid}_rsu = 1.0 - exp(-1.0 / (sr_s * max({rsu_e}, 0.05) * 0.001));",
                f"  {nid}_rsl = 1.0 - exp(-1.0 / (sr_s * max({rsl_e}, 0.05) * 0.001));",
            ]
        )
        ctx.sample_lines.append(
            f"  {nid}_rd = {nid}_rsu + {beta_v} * ({nid}_rtr - {nid}_rsu); "
            f"{nid}_ws = {max_sw} * (1.0 - {beta_v}); {nid}_wf = 1.0 - {nid}_ws;"
        )
        outs: list[str] = []
        for ci, tv in enumerate(in_tup):
            suf = "" if len(in_tup) == 1 else ("_l" if ci == 0 else "_r")
            ctx.init_clr.append(f"{nid}_gf{suf} = 1.0; {nid}_gs{suf} = 1.0;")
            ov = f"dr_{nid}{suf}"
            outs.append(ov)
            ctx.sample_lines.extend(
                [
                    f"  {nid}_gf{suf} += ({tv} < {nid}_gf{suf} ? {nid}_att : {nid}_rd) * ({tv} - {nid}_gf{suf});",
                    f"  {nid}_gs{suf} += ({tv} < {nid}_gs{suf} ? {nid}_att : {nid}_rsl) * ({tv} - {nid}_gs{suf});",
                    f"  {ov} = min({tv}, {nid}_wf * {nid}_gf{suf} + {nid}_ws * {nid}_gs{suf});",
                ]
            )
        ctx.set_vars(node, tuple(outs))


@register_op("RaisedCosineSmooth")
class RaisedCosineSmoothHandler(BaseOpHandler):
    """Normalized Hann FIR attack smoother with optional instant `min(sm, raw)` blend."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        sm_len = int(ad["sm_len"])
        init_v = float(ad.get("init_val", 1.0))
        bs, n_ch, n_samps = ctx.batch_size, sig.shape[1], ctx.n_samples
        idx_k = torch.arange(sm_len, dtype=sig.dtype, device=ctx.device)
        cw = 0.5 - 0.5 * torch.cos(2.0 * math.pi * (idx_k + 0.5) / float(sm_len))
        cw = (cw / cw.sum()).view(1, 1, sm_len)
        acc = F.conv1d(
            F.pad(sig.reshape(bs * n_ch, 1, n_samps), (sm_len - 1, 0), value=init_v), cw
        ).reshape(bs, n_ch, n_samps)
        if "blend_raw" in ad:
            b_raw = ctx.eval_val(ad["blend_raw"])
            acc = acc + b_raw * (torch.minimum(acc, sig) - acc)
        ctx.set_out(node, acc)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        in_tup = ctx.get_vars(node.inputs[0])
        ad = node.attr_dict()
        nid = node.id
        sm_len = int(ad["sm_len"])
        init_v = fmt_num(float(ad.get("init_val", 1.0)))
        rsz = max(8, next_pow2(sm_len + 2))
        rmask = rsz - 1
        wb = ctx.mem.alloc(rsz)
        ctx.extra_init_lines.append(
            f"{nid}_w = {wb}; wola_fill_hann_weights({nid}_w, {sm_len}); {nid}_i = 0;"
        )
        sufs = [
            "" if len(in_tup) == 1 else ("_l" if ci == 0 else "_r") for ci in range(len(in_tup))
        ]
        for suf, iv in zip(sufs, in_tup, strict=True):
            rb = ctx.mem.alloc(rsz)
            ctx.extra_init_lines.append(
                f"{nid}_rb{suf} = {rb}; {nid}_k = 0; loop({rsz}, {nid}_rb{suf}[{nid}_k] = {init_v}; {nid}_k += 1;);"
            )
            ctx.sample_lines.append(f"  {nid}_rb{suf}[{nid}_i] = {iv}; {nid}_acc{suf} = 0.0;")
        acc_terms = " ".join(
            f"{nid}_acc{suf} += {nid}_wk * {nid}_rb{suf}[{nid}_idx];" for suf in sufs
        )
        ctx.sample_lines.append(
            f"  {nid}_k = 0; loop({sm_len}, {nid}_idx = ({nid}_i - {nid}_k) & {rmask}; {nid}_wk = {nid}_w[{nid}_k]; {acc_terms} {nid}_k += 1;);"
        )
        ctx.sample_lines.append(f"  {nid}_i = ({nid}_i + 1) & {rmask};")
        b_raw = ctx.eel(ad["blend_raw"]) if "blend_raw" in ad else None
        outs: list[str] = []
        for suf, iv in zip(sufs, in_tup, strict=True):
            ov = f"rc_{nid}{suf}"
            outs.append(ov)
            if b_raw is not None:
                ctx.sample_lines.append(
                    f"  {ov} = ({b_raw}) > 0.001 ? ({nid}_acc{suf} + ({b_raw}) * (min({nid}_acc{suf}, {iv}) - {nid}_acc{suf})) : {nid}_acc{suf};"
                )
            else:
                ctx.sample_lines.append(f"  {ov} = {nid}_acc{suf};")
        ctx.set_vars(node, tuple(outs))


class LimiterOpsBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for lookahead true-peak limiter primitives."""

    def oversample_tp_clip(
        self,
        x: Signal,
        *,
        factor: int = 4,
        sub_fc_hz: float = 130.0,
        sub_shave_db: Val | float = 0.0,
        bb_clip_amt: Val | float = 1.0,
        lim_ceil: Val | float = 0.85,
        name: str | None = None,
    ) -> tuple[Signal, Signal, Signal, Signal]:
        if x.channels != "stereo":
            raise ValueError(f"oversample_tp_clip expects stereo signal, got {x.channels}")
        if int(factor) != 4:
            raise ValueError(f"oversample_tp_clip expects factor=4, got {factor}")
        add_pdc = 5
        nid = name or self._nid("os_tp")
        outs = self._add(
            "OversampleTPClip",
            (x,),
            (
                ("stereo", x.pdc + add_pdc, f"{nid}_y"),
                ("stereo", x.pdc + add_pdc, f"{nid}_tplr"),
                ("stereo", x.pdc + add_pdc, f"{nid}_tpms"),
                ("ctrl_mono", x.pdc + add_pdc, f"{nid}_subpk"),
            ),
            {
                "factor": int(factor),
                "sub_fc_hz": float(sub_fc_hz),
                "sub_shave_db": _as_val(sub_shave_db),
                "bb_clip_amt": _as_val(bb_clip_amt),
                "lim_ceil": _as_val(lim_ceil),
            },
            name=nid,
        )
        return outs[0], outs[1], outs[2], outs[3]

    def lookahead_peak_pool(
        self, x: Signal, *, la_len: int = 24, name: str | None = None
    ) -> Signal:
        if int(la_len) < 1:
            raise ValueError(f"lookahead_peak_pool la_len must be >= 1, got {la_len}")
        return self._add(
            "LookaheadPeakPool",
            (x,),
            ((x.channels, x.pdc, name or ""),),
            {"la_len": int(la_len)},
            name=name,
        )[0]

    def dual_release_env(
        self,
        tgt_gr: Signal,
        beta_trans: Signal,
        *,
        att_ms: Val | float = 0.25,
        rel_trans_ms: Val | float = 8.5,
        rel_sus_ms: Val | float = 115.0,
        rel_slow_ms: Val | float = 160.0,
        max_slow_w: float = 0.20,
        name: str | None = None,
    ) -> Signal:
        pdc_out = max(tgt_gr.pdc, beta_trans.pdc)
        return self._add(
            "DualReleaseEnv",
            (tgt_gr, beta_trans),
            ((tgt_gr.channels, pdc_out, name or ""),),
            {
                "att_ms": _as_val(att_ms),
                "rel_trans_ms": _as_val(rel_trans_ms),
                "rel_sus_ms": _as_val(rel_sus_ms),
                "rel_slow_ms": _as_val(rel_slow_ms),
                "max_slow_w": float(max_slow_w),
            },
            name=name,
        )[0]

    def raised_cosine_smooth(
        self,
        x: Signal,
        *,
        sm_len: int = 12,
        blend_raw: Val | float | None = None,
        init_val: float = 1.0,
        name: str | None = None,
    ) -> Signal:
        if int(sm_len) < 2:
            raise ValueError(f"raised_cosine_smooth sm_len must be >= 2, got {sm_len}")
        attrs: dict[str, Any] = {"sm_len": int(sm_len), "init_val": float(init_val)}
        if blend_raw is not None:
            attrs["blend_raw"] = _as_val(blend_raw)
        return self._add(
            "RaisedCosineSmooth", (x,), ((x.channels, x.pdc, name or ""),), attrs, name=name
        )[0]
