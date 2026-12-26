"""Phase-coherent Linkwitz-Riley crossover (`LR4Split`) and fractional delay (`FracDelay`)."""

from __future__ import annotations

import math
from typing import Any

import torch

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode
from dsp_graph.core.params import is_static_val
from dsp_graph.core.registry import register_op
from dsp_graph.kernels.freqz import cytomic_ap2_freqz, cytomic_hp2_freqz, cytomic_lp2_freqz
from dsp_graph.ops.base import BaseOpHandler, JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.filters_lti import _cache_ctx, _eval_lti_standalone, _eval_param


@register_op("LR4Split")
class LR4SplitOp(BaseOpHandler):
    """Phase-coherent 2..7-band Linkwitz-Riley 4th-order crossover with AP2 alignment."""

    supports_batched_params = False

    def is_lti_split(self, node: DspNode) -> bool:
        return True

    def is_static_lti(self, node: DspNode) -> bool:
        return all(is_static_val(f) for f in node.attr("freqs_hz", ()))

    def torch_freqz(
        self, node: DspNode, n_fft: int, ctx: TorchLowerContext, *, sr_override: float | None = None
    ) -> torch.Tensor:
        use_cache, sr_f, ck = _cache_ctx(node, n_fft, ctx, sr_override)
        use_cache = use_cache and self.is_static_lti(node)
        if use_cache and ck in ctx.static_h_cache:
            return ctx.static_h_cache[ck]
        freqs_raw = node.attr("freqs_hz", ())
        k_bands = len(freqs_raw) + 1
        band_hs = [
            torch.ones(n_fft // 2 + 1, dtype=torch.complex64, device=ctx.device)
            for _ in range(k_bands)
        ]
        for s_idx, f_expr in enumerate(freqs_raw):
            fc = _eval_param(f_expr, sr_f, ctx)
            lp4, hp4 = (
                cytomic_lp2_freqz(fc, sr_f, n_fft, ctx.device) ** 2,
                cytomic_hp2_freqz(fc, sr_f, n_fft, ctx.device) ** 2,
            )
            ap2 = cytomic_ap2_freqz(fc, sr_f, n_fft, ctx.device)
            for b_idx in range(k_bands):
                band_hs[b_idx] = band_hs[b_idx] * (
                    ap2 if b_idx < s_idx else (lp4 if b_idx == s_idx else hp4)
                )
        H = torch.stack(band_hs, dim=0)
        if use_cache:
            ctx.static_h_cache[ck] = H
        return H

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        H_k = self.torch_freqz(node, ctx.n_fft, ctx, sr_override=ctx.sr_override)
        bands = torch.fft.irfft(
            ctx.get_rfft(node.inputs[0]).unsqueeze(1) * H_k.unsqueeze(0).unsqueeze(2),
            n=ctx.n_fft,
            dim=-1,
        )[..., : ctx.n_samples]
        for b_idx in range(len(node.outputs)):
            ctx.set_out(node, bands[:, b_idx], port=b_idx)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid, in_tup, freqs_raw = node.id, ctx.get_vars(node.inputs[0]), node.attr("freqs_hz", ())
        k_bands = len(freqs_raw) + 1
        ctx.sample_lines.append(f"  // Phase-coherent {k_bands}-band LR4+AP2 split")
        if len(in_tup) == 1:
            cur_m = [in_tup[0]]
            for s_idx, f_expr in enumerate(freqs_raw):
                f_str = ctx.eel(f_expr)
                for b_idx in range(s_idx):
                    ap = f"{nid}_ap{s_idx}_b{b_idx}"
                    ctx.init_clr.append(f"{ap}.svf_clr();")
                    ctx.update_lines.append(f"  {ap}.svf_set({f_str}, sr_s);")
                    ctx.sample_lines.append(f"  {ap}_v = {ap}.svf_ap2({cur_m[b_idx]});")
                    cur_m[b_idx] = f"{ap}_v"
                sp = f"{nid}_s{s_idx}"
                ctx.init_clr.append(f"{sp}_lp.lr4_clr(); {sp}_hp.lr4_clr();")
                ctx.update_lines.append(
                    f"  {sp}_lp.lr4_set({f_str}, sr_s); {sp}_hp.lr4_set({f_str}, sr_s);"
                )
                ctx.sample_lines.append(
                    f"  {sp}_lo = {sp}_lp.lr4_lp({cur_m[-1]}); {sp}_hi = {sp}_hp.lr4_hp({cur_m[-1]});"
                )
                cur_m[-1] = f"{sp}_lo"
                cur_m.append(f"{sp}_hi")
            for b_idx in range(k_bands):
                ctx.set_vars(node, (cur_m[b_idx],), port=b_idx)
        else:
            cur_l, cur_r = [in_tup[0]], [in_tup[1]]
            for s_idx, f_expr in enumerate(freqs_raw):
                f_str = ctx.eel(f_expr)
                for b_idx in range(s_idx):
                    ap = f"{nid}_ap{s_idx}_b{b_idx}"
                    ctx.init_clr.append(f"{ap}_l.svf_clr(); {ap}_r.svf_clr();")
                    ctx.update_lines.append(
                        f"  {ap}_l.svf_set({f_str}, sr_s); {ap}_r.svf_set({f_str}, sr_s);"
                    )
                    ctx.sample_lines.append(
                        f"  {ap}_vl = {ap}_l.svf_ap2({cur_l[b_idx]}); {ap}_vr = {ap}_r.svf_ap2({cur_r[b_idx]});"
                    )
                    cur_l[b_idx], cur_r[b_idx] = f"{ap}_vl", f"{ap}_vr"
                sp = f"{nid}_s{s_idx}"
                ctx.init_clr.append(
                    f"{sp}_lp_l.lr4_clr(); {sp}_hp_l.lr4_clr(); {sp}_lp_r.lr4_clr(); {sp}_hp_r.lr4_clr();"
                )
                ctx.update_lines.append(
                    f"  {sp}_lp_l.lr4_set({f_str}, sr_s); {sp}_hp_l.lr4_set({f_str}, sr_s); {sp}_lp_r.lr4_set({f_str}, sr_s); {sp}_hp_r.lr4_set({f_str}, sr_s);"
                )
                ctx.sample_lines.append(
                    f"  {sp}_lol = {sp}_lp_l.lr4_lp({cur_l[-1]}); {sp}_hil = {sp}_hp_l.lr4_hp({cur_l[-1]});"
                )
                ctx.sample_lines.append(
                    f"  {sp}_lor = {sp}_lp_r.lr4_lp({cur_r[-1]}); {sp}_hir = {sp}_hp_r.lr4_hp({cur_r[-1]});"
                )
                cur_l[-1], cur_r[-1] = f"{sp}_lol", f"{sp}_lor"
                cur_l.append(f"{sp}_hil")
                cur_r.append(f"{sp}_hir")
            for b_idx in range(k_bands):
                ctx.set_vars(node, (cur_l[b_idx], cur_r[b_idx]), port=b_idx)


@register_op("FracDelay")
class FracDelayOp(BaseOpHandler):
    """Fractional feedback delay line (mono or independent stereo L/R)."""

    supports_batched_params = False

    def is_lti_chainable(self, node: DspNode) -> bool:
        return True

    def is_static_lti(self, node: DspNode) -> bool:
        ad = node.attr_dict()
        return (
            is_static_val(ad["delay_ms"])
            and is_static_val(ad.get("delay_r_ms", 0.0))
            and is_static_val(ad["fb"])
        )

    def extra_fft_tail(self, node: DspNode, ctx: TorchLowerContext) -> int:
        ad = node.attr_dict()
        sr_f = float(ctx.sr if ctx.sr_override is None else ctx.sr_override)
        dl_v = float(ctx.eval_val(ad["delay_ms"], sr=sr_f).detach().item())
        dr_v = (
            float(ctx.eval_val(ad["delay_r_ms"], sr=sr_f).detach().item())
            if "delay_r_ms" in ad
            else dl_v
        )
        fb_v = float(ctx.eval_val(ad["fb"], sr=sr_f).detach().item())
        max_d_s = max(dl_v, dr_v) * 0.001
        if fb_v > 0.01:
            tail_s = min(
                3.8,
                max(0.05, max_d_s * (math.ceil(math.log(1e-4) / math.log(max(fb_v, 0.05))) + 1)),
            )
        else:
            tail_s = max_d_s + 0.02
        return math.ceil(tail_s * sr_f)

    def torch_freqz(
        self, node: DspNode, n_fft: int, ctx: TorchLowerContext, *, sr_override: float | None = None
    ) -> torch.Tensor:
        use_cache, sr_f, ck = _cache_ctx(node, n_fft, ctx, sr_override)
        use_cache = use_cache and self.is_static_lti(node)
        if use_cache and ck in ctx.static_h_cache:
            return ctx.static_h_cache[ck]
        ad = node.attr_dict()
        fb, interp, max_s = (
            ctx.eval_val(ad["fb"], sr=sr_f),
            str(ad.get("interp", "linear")),
            float(max(2, int(ad["max_samples"]) - 2)),
        )
        w = (2.0 * math.pi / n_fft) * torch.arange(
            n_fft // 2 + 1, dtype=torch.float32, device=ctx.device
        )

        def _delay_tf(d_expr: Any) -> torch.Tensor:
            ds = (ctx.eval_val(d_expr, sr=sr_f) * (sr_f * 0.001)).clamp(0.0, max_s)
            if interp == "linear":
                d0 = torch.floor(ds).detach()
                fr, ph = ds - d0, -w * d0
                z_d = torch.complex(torch.cos(ph), torch.sin(ph)) * (
                    (1.0 - fr) + fr * torch.complex(torch.cos(-w), torch.sin(-w))
                )
            else:
                z_d = torch.complex(torch.cos(-w * ds), torch.sin(-w * ds))
            return z_d / (1.0 - fb * z_d + 1e-12)

        d_r = ad.get("delay_r_ms")
        H = (
            _delay_tf(ad["delay_ms"])
            if d_r is None
            else torch.stack([_delay_tf(ad["delay_ms"]), _delay_tf(d_r)], dim=0)
        )
        if use_cache:
            ctx.static_h_cache[ck] = H
        return H

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        _eval_lti_standalone(self, node, ctx)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid, ad, (il, ir) = node.id, node.attr_dict(), ctx.get_vars(node.inputs[0])
        max_s = int(ad["max_samples"])
        ring = ctx.mem.alloc_stereo_ring(f"fd_{nid}", max_s)
        rn, rmask, ms_lim = ring.name, ring.mask, fmt_num(float(max_s - 2))
        dl_e = ctx.eel(ad["delay_ms"])
        dr_e = ctx.eel(ad["delay_r_ms"]) if "delay_r_ms" in ad else dl_e
        fb_e = ctx.eel(ad["fb"])
        ol, or_ = f"fdo_{nid}_l", f"fdo_{nid}_r"
        ctx.update_lines.extend(
            [
                f"  {nid}_dsl = max(0.0, min({ms_lim}, {dl_e} * sr_s * 0.001));",
                f"  {nid}_d0l = floor({nid}_dsl); {nid}_dfl = {nid}_dsl - {nid}_d0l;",
                f"  {nid}_dsr = max(0.0, min({ms_lim}, {dr_e} * sr_s * 0.001));",
                f"  {nid}_d0r = floor({nid}_dsr); {nid}_dfr = {nid}_dsr - {nid}_d0r;",
            ]
        )
        fb_is_zero = is_static_val(ad["fb"]) and float(ad["fb"].args[0]) == 0.0
        if fb_is_zero:
            ctx.sample_lines.extend(
                [
                    f"  {rn}_l[{rn}_i] = {il}; {rn}_r[{rn}_i] = {ir};",
                    f"  {nid}_r0l = ({rn}_i - {nid}_d0l) & {rmask}; {nid}_r1l = ({rn}_i - {nid}_d0l - 1) & {rmask};",
                    f"  {nid}_r0r = ({rn}_i - {nid}_d0r) & {rmask}; {nid}_r1r = ({rn}_i - {nid}_d0r - 1) & {rmask};",
                    f"  {ol} = {rn}_l[{nid}_r0l] * (1.0 - {nid}_dfl) + {rn}_l[{nid}_r1l] * {nid}_dfl;",
                    f"  {or_} = {rn}_r[{nid}_r0r] * (1.0 - {nid}_dfr) + {rn}_r[{nid}_r1r] * {nid}_dfr;",
                    f"  {rn}_i = ({rn}_i + 1) & {rmask};",
                ]
            )
        else:
            ctx.sample_lines.extend(
                [
                    f"  {nid}_r0l = ({rn}_i - {nid}_d0l) & {rmask}; {nid}_r1l = ({rn}_i - {nid}_d0l - 1) & {rmask};",
                    f"  {nid}_r0r = ({rn}_i - {nid}_d0r) & {rmask}; {nid}_r1r = ({rn}_i - {nid}_d0r - 1) & {rmask};",
                    f"  {ol} = {rn}_l[{nid}_r0l] * (1.0 - {nid}_dfl) + {rn}_l[{nid}_r1l] * {nid}_dfl;",
                    f"  {or_} = {rn}_r[{nid}_r0r] * (1.0 - {nid}_dfr) + {rn}_r[{nid}_r1r] * {nid}_dfr;",
                    f"  {rn}_l[{rn}_i] = {il} + {fb_e} * {ol}; {rn}_r[{rn}_i] = {ir} + {fb_e} * {or_};",
                    f"  {rn}_i = ({rn}_i + 1) & {rmask};",
                ]
            )
        ctx.set_vars(node, (ol, or_))
