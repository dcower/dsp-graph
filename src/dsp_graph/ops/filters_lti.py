"""LTI filter & delay ops (`SVF`, `DCBlock`, `LR4Split`, `FracDelay`) + mixin."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from dsp_graph._core_helpers.diff_ar_ops import (
    cytomic_ap2_freqz,
    cytomic_bp_freqz,
    cytomic_hp2_freqz,
    cytomic_lp2_freqz,
    cytomic_svf_freqz,
    fft_biquad_freqz,
    get_fft_trigs,
)
from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val, eval_static_val, is_static_val
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, JsfxEmitContext, TorchLowerContext

_VALID_SVF_MODES = frozenset({"lp2", "hp2", "bp", "ap2", "bell", "ls", "hs", "hp1"})
_BW_Q = 0.7071067811865476


def svf_node_freqz(
    mode: str, fc_t: Any, q_t: Any, gain_db_t: Any, sr: float, n_fft: int, device: Any
) -> Any:
    """Compute exact Cytomic SVF / 1-pole HPF frequency response for `rfft` evaluation."""
    q_f = float(q_t.item()) if isinstance(q_t, torch.Tensor) and not q_t.requires_grad else q_t
    if mode in ("lp2", "hp2", "ap2"):
        if isinstance(q_f, torch.Tensor):
            ch, sh = get_fft_trigs(n_fft, device)[4:]
            g = torch.tan((math.pi / sr) * torch.clamp(fc_t.unsqueeze(-1), 15.0, 0.44 * sr))
            k = 1.0 / torch.clamp(q_f.unsqueeze(-1), min=0.1)
            coeffs = (
                (0.0, 0.0, 1.0)
                if mode == "lp2"
                else ((1.0, -k, -1.0) if mode == "hp2" else (1.0, -2.0 * k, 0.0))
            )
            return cytomic_svf_freqz(g, k, *coeffs, ch, sh)
        fn = {"lp2": cytomic_lp2_freqz, "hp2": cytomic_hp2_freqz, "ap2": cytomic_ap2_freqz}[mode]
        return fn(fc_t, sr, n_fft, device, q=float(q_f))
    if mode == "hp1":
        fc_v = torch.as_tensor(fc_t, dtype=torch.float32, device=device)
        a = torch.exp(-2.0 * math.pi * torch.clamp(fc_v, min=1.0) / max(sr, 8000.0))
        return 1.0 - fft_biquad_freqz(1.0 - a, 0.0, 0.0, -a, 0.0, n_fft, device)
    if mode == "bp":
        return cytomic_bp_freqz(fc_t, q_f, sr, n_fft, device)
    ch, sh = get_fft_trigs(n_fft, device)[4:]
    fc_v = torch.as_tensor(fc_t, dtype=torch.float32, device=device)
    qv = torch.as_tensor(q_t, dtype=torch.float32, device=device).clamp(min=0.1)
    A = torch.pow(10.0, torch.as_tensor(gain_db_t, dtype=torch.float32, device=device) / 40.0)
    if mode == "bell":
        g = torch.tan((math.pi / sr) * torch.clamp(fc_v, 15.0, 0.45 * sr))
        k = 1.0 / torch.clamp(qv * A, min=0.05)
        return cytomic_svf_freqz(g, k, 1.0, k * (A * A - 1.0), 0.0, ch, sh)
    if mode == "ls":
        g = torch.tan((math.pi / sr) * torch.clamp(fc_v, 15.0, 0.42 * sr)) / torch.sqrt(
            A.clamp(min=0.1)
        )
        return cytomic_svf_freqz(g, 1.0 / qv, 1.0, (A - 1.0) / qv, A * A - 1.0, ch, sh)
    if mode == "hs":
        g = torch.tan((math.pi / sr) * torch.clamp(fc_v, 15.0, 0.44 * sr)) * torch.sqrt(
            A.clamp(min=0.1)
        )
        return cytomic_svf_freqz(g, 1.0 / qv, A * A, ((1.0 - A) * A) / qv, 1.0 - A * A, ch, sh)
    raise ValueError(f"Unsupported SVF mode: {mode!r}")


def _svf_call(mode: str, impl: str, inst: str, sig_expr: str) -> str:
    return (
        f"{inst}.bq_proc({sig_expr})"
        if (impl == "bq" and mode in ("lp2", "hp2", "bp", "ap2"))
        else f"{inst}.svf_{mode}({sig_expr})"
    )


def _svf_set_lines(
    mode: str, impl: str, inst: str, ad: Mapping[str, Any], ctx: JsfxEmitContext
) -> list[str]:
    fc, q = ctx.eel(ad["fc_hz"]), ctx.eel(ad["q"])
    is_bw = is_static_val(ad["q"]) and abs(eval_static_val(ad["q"]) - _BW_Q) < 1e-5
    if impl == "bq" and mode in ("hp2", "lp2", "bp", "ap2"):
        tag = mode[:2]
        if mode == "bp":
            return [f"  {inst}.bq_set_bp({fc}, {q}, sr_s);"]
        return [
            f"  {inst}.bq_set_{tag}({fc}, sr_s);"
            if is_bw
            else f"  {inst}.bq_set_{tag}_q({fc}, {q}, sr_s);"
        ]
    if mode in ("lp2", "hp2", "bp", "ap2"):
        return [
            f"  {inst}.svf_set({fc}, sr_s);" if is_bw else f"  {inst}.svf_set_q({fc}, {q}, sr_s);"
        ]
    if mode in ("bell", "ls", "hs"):
        return [f"  {inst}.svf_set_{mode}({fc}, {ctx.eel(ad['gain_db'])}, {q}, sr_s);"]
    raise ValueError(f"Unsupported SVF mode: {mode!r}")


def _eval_lti_standalone(handler: BaseOpHandler, node: DspNode, ctx: TorchLowerContext) -> None:
    if handler.should_bypass_lti(node, ctx):
        ctx.set_out(node, ctx.get_sig(node.inputs[0]))
        return
    x_spec = ctx.get_rfft(node.inputs[0])
    H = handler.torch_freqz(node, ctx.n_fft, ctx, sr_override=ctx.sr_override)
    ctx.set_out(node, torch.fft.irfft(x_spec * H, n=ctx.n_fft, dim=-1)[..., : ctx.n_samples])


def _cache_ctx(
    node: DspNode, n_fft: int, ctx: TorchLowerContext, sr_override: float | None
) -> tuple[bool, float, tuple[str, int, str]]:
    eff_sr = float(ctx.sr if sr_override is None else sr_override)
    use_cache = sr_override is None and ctx.sr_override is None
    return use_cache, eff_sr, (node.id, int(n_fft), str(ctx.device))


def _eval_param(expr: Any, sr_f: float, ctx: TorchLowerContext) -> Any:
    return eval_static_val(expr, sr_f) if is_static_val(expr) else ctx.eval_val(expr, sr=sr_f)


@register_op("SVF")
class SVFOp(BaseOpHandler):
    """Cytomic SVF, RBJ biquad, or 1-pole HPF node."""

    def is_lti_chainable(self, node: DspNode) -> bool:
        return True

    def is_static_lti(self, node: DspNode) -> bool:
        ad = node.attr_dict()
        return all(is_static_val(ad[k]) for k in ("fc_hz", "q", "gain_db"))

    def should_bypass_lti(self, node: DspNode, ctx: TorchLowerContext) -> bool:
        byp_expr = node.attr("bypass_when")
        if byp_expr is None:
            return False
        sr_f = float(ctx.sr if ctx.sr_override is None else ctx.sr_override)
        return float(ctx.eval_val(byp_expr, sr=sr_f).detach().item()) >= 0.5

    def torch_freqz(
        self, node: DspNode, n_fft: int, ctx: TorchLowerContext, *, sr_override: float | None = None
    ) -> Any:
        use_cache, sr_f, ck = _cache_ctx(node, n_fft, ctx, sr_override)
        use_cache = use_cache and self.is_static_lti(node)
        if use_cache and ck in ctx.static_h_cache:
            return ctx.static_h_cache[ck]
        ad = node.attr_dict()
        H = svf_node_freqz(
            ad["mode"],
            _eval_param(ad["fc_hz"], sr_f, ctx),
            _eval_param(ad["q"], sr_f, ctx),
            _eval_param(ad["gain_db"], sr_f, ctx),
            sr_f,
            n_fft,
            ctx.device,
        )
        if use_cache:
            ctx.static_h_cache[ck] = H
        return H

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        _eval_lti_standalone(self, node, ctx)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid, ad, in_tup = node.id, node.attr_dict(), ctx.get_vars(node.inputs[0])
        mode, impl, byp_expr = ad["mode"], ad.get("impl", "svf"), ad.get("bypass_when")
        if mode == "hp1":
            ctx.update_lines.append(
                f"  {nid}_a = exp(-2.0 * $pi * max(1.0, {ctx.eel(ad['fc_hz'])}) / sr_s);"
            )
            if len(in_tup) == 1:
                ctx.init_clr.append(f"{nid}_m.hp1_clr();")
                ov = f"f_{nid}"
                ctx.sample_lines.append(f"  {ov} = {nid}_m.hp1_proc({in_tup[0]}, {nid}_a);")
                ctx.set_vars(node, (ov,))
            else:
                ctx.init_clr.append(f"{nid}_l.hp1_clr(); {nid}_r.hp1_clr();")
                ol, or_ = f"f_{nid}_l", f"f_{nid}_r"
                ctx.sample_lines.append(
                    f"  {ol} = {nid}_l.hp1_proc({in_tup[0]}, {nid}_a); {or_} = {nid}_r.hp1_proc({in_tup[1]}, {nid}_a);"
                )
                ctx.set_vars(node, (ol, or_))
            return
        clr = "bq_clr" if (impl == "bq" and mode in ("lp2", "hp2", "bp", "ap2")) else "svf_clr"
        if byp_expr is not None:
            ctx.update_lines.append(f"  {nid}_byp = ({ctx.eel(byp_expr)}) >= 0.5 ? 1 : 0;")
        if len(in_tup) == 1:
            ctx.init_clr.append(f"{nid}_m.{clr}();")
            ctx.update_lines.extend(_svf_set_lines(mode, impl, f"{nid}_m", ad, ctx))
            ov, cm = f"f_{nid}", _svf_call(mode, impl, f"{nid}_m", in_tup[0])
            ctx.sample_lines.append(
                f"  {ov} = {nid}_byp ? {in_tup[0]} : {cm};"
                if byp_expr is not None
                else f"  {ov} = {cm};"
            )
            ctx.set_vars(node, (ov,))
        else:
            il, ir = in_tup
            ctx.init_clr.append(f"{nid}_l.{clr}(); {nid}_r.{clr}();")
            ctx.update_lines.extend(_svf_set_lines(mode, impl, f"{nid}_l", ad, ctx))
            ctx.update_lines.extend(_svf_set_lines(mode, impl, f"{nid}_r", ad, ctx))
            ol, or_ = f"f_{nid}_l", f"f_{nid}_r"
            cl, cr = _svf_call(mode, impl, f"{nid}_l", il), _svf_call(mode, impl, f"{nid}_r", ir)
            line = (
                f"  {nid}_byp ? ({ol} = {il}; {or_} = {ir};) : ({ol} = {cl}; {or_} = {cr};);"
                if byp_expr is not None
                else f"  {ol} = {cl}; {or_} = {cr};"
            )
            ctx.sample_lines.append(line)
            ctx.set_vars(node, (ol, or_))


@register_op("DCBlock")
class DCBlockOp(BaseOpHandler):
    """One-pole DC blocker with optional dry/wet blend."""

    def is_lti_chainable(self, node: DspNode) -> bool:
        return True

    def is_static_lti(self, node: DspNode) -> bool:
        b = node.attr("blend")
        return is_static_val(node.attr("fc_hz")) and (b is None or is_static_val(b))

    def torch_freqz(
        self, node: DspNode, n_fft: int, ctx: TorchLowerContext, *, sr_override: float | None = None
    ) -> Any:
        use_cache, sr_f, ck = _cache_ctx(node, n_fft, ctx, sr_override)
        stat_all = self.is_static_lti(node)
        if use_cache and stat_all and ck in ctx.static_h_cache:
            return ctx.static_h_cache[ck]
        fc_expr = node.attr("fc_hz")
        if is_static_val(fc_expr):
            ck_dc = (f"{node.id}:base", int(n_fft), str(ctx.device))
            H_dc = ctx.static_h_cache.get(ck_dc) if use_cache else None
            if H_dc is None:
                r_f = math.exp(
                    -2.0 * math.pi * max(eval_static_val(fc_expr, sr_f), 1.0) / max(sr_f, 8000.0)
                )
                H_dc = fft_biquad_freqz(1.0, -1.0, 0.0, -r_f, 0.0, n_fft, ctx.device)
                if use_cache:
                    ctx.static_h_cache[ck_dc] = H_dc
        else:
            r = torch.exp(
                -2.0
                * math.pi
                * torch.clamp(ctx.eval_val(fc_expr, sr=sr_f), min=1.0)
                / max(sr_f, 8000.0)
            )
            H_dc = fft_biquad_freqz(1.0, -1.0, 0.0, -r, 0.0, n_fft, ctx.device)
        b_expr = node.attr("blend")
        H = H_dc if b_expr is None else (1.0 + ctx.eval_val(b_expr, sr=sr_f) * (H_dc - 1.0))
        if use_cache and stat_all:
            ctx.static_h_cache[ck] = H
        return H

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        _eval_lti_standalone(self, node, ctx)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid, in_tup = node.id, ctx.get_vars(node.inputs[0])
        fc_e, b_expr = ctx.eel(node.attr("fc_hz")), node.attr("blend")
        if len(in_tup) == 1:
            ctx.init_clr.append(f"{nid}_m.dc_clr();")
            ctx.update_lines.append(f"  {nid}_m.dc_set({fc_e}, sr_s);")
            ov = f"dc_{nid}"
            if b_expr is None:
                ctx.sample_lines.append(f"  {ov} = {nid}_m.dc_proc({in_tup[0]});")
            else:
                b_e = ctx.eel(b_expr)
                ctx.sample_lines.append(
                    f"  {ov} = {b_e} > 0.0001 ? ({in_tup[0]} + {b_e} * ({nid}_m.dc_proc({in_tup[0]}) - {in_tup[0]})) : {in_tup[0]};"
                )
            ctx.set_vars(node, (ov,))
        else:
            il, ir = in_tup
            ctx.init_clr.append(f"{nid}_l.dc_clr(); {nid}_r.dc_clr();")
            ctx.update_lines.append(
                f"  {nid}_l.dc_set({fc_e}, sr_s); {nid}_r.dc_set({fc_e}, sr_s);"
            )
            ol, or_ = f"dc_{nid}_l", f"dc_{nid}_r"
            if b_expr is None:
                ctx.sample_lines.append(
                    f"  {ol} = {nid}_l.dc_proc({il}); {or_} = {nid}_r.dc_proc({ir});"
                )
            else:
                b_e = ctx.eel(b_expr)
                ctx.sample_lines.extend(
                    [
                        f"  {b_e} > 0.0001 ? (",
                        f"    {ol}_raw = {nid}_l.dc_proc({il}); {or_}_raw = {nid}_r.dc_proc({ir});",
                        f"    {ol} = {il} + {b_e} * ({ol}_raw - {il}); {or_} = {ir} + {b_e} * ({or_}_raw - {ir});",
                        f"  ) : ({ol} = {il}; {or_} = {ir};);",
                    ]
                )
            ctx.set_vars(node, (ol, or_))


@register_op("LR4Split")
class LR4SplitOp(BaseOpHandler):
    """Phase-coherent 2..7-band Linkwitz-Riley 4th-order crossover with AP2 alignment."""

    def is_lti_split(self, node: DspNode) -> bool:
        return True

    def is_static_lti(self, node: DspNode) -> bool:
        return all(is_static_val(f) for f in node.attr("freqs_hz", ()))

    def torch_freqz(
        self, node: DspNode, n_fft: int, ctx: TorchLowerContext, *, sr_override: float | None = None
    ) -> Any:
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
    ) -> Any:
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


class FilterLtiBuilderMixin:
    """`GraphBuilder` methods for LTI filters, crossovers, and fractional delays."""

    def svf(
        self,
        x: Signal,
        mode: str,
        fc_hz: Val | float,
        *,
        q: Val | float = _BW_Q,
        gain_db: Val | float = 0.0,
        impl: str = "svf",
        bypass_when: Val | float | None = None,
        name: str | None = None,
    ) -> Signal:
        if mode not in _VALID_SVF_MODES:
            raise ValueError(f"Unknown SVF mode {mode!r}; expected {sorted(_VALID_SVF_MODES)}")
        attrs: dict[str, Any] = {
            "mode": mode,
            "fc_hz": _as_val(fc_hz),
            "q": _as_val(q),
            "gain_db": _as_val(gain_db),
            "impl": str(impl),
        }
        if bypass_when is not None:
            attrs["bypass_when"] = _as_val(bypass_when)
        return self._add("SVF", (x,), ((x.channels, x.pdc, name or ""),), attrs, name=name)[0]

    def dc_block(
        self,
        x: Signal,
        fc_hz: Val | float = 18.0,
        *,
        blend: Val | float | None = None,
        name: str | None = None,
    ) -> Signal:
        return self._add(
            "DCBlock",
            (x,),
            ((x.channels, x.pdc, name or ""),),
            {"fc_hz": _as_val(fc_hz), "blend": None if blend is None else _as_val(blend)},
            name=name,
        )[0]

    def lr4_split(
        self, x: Signal, freqs_hz: Sequence[Val | float], *, name: str | None = None
    ) -> tuple[Signal, ...]:
        freqs = tuple(_as_val(f) for f in freqs_hz)
        if not (1 <= len(freqs) <= 6):
            raise ValueError(f"lr4_split expects 1..6 crossover freqs, got {freqs}")
        nid = name or self._nid("lr4")
        return self._add(
            "LR4Split",
            (x,),
            tuple((x.channels, x.pdc, f"{nid}_b{i}") for i in range(len(freqs) + 1)),
            {"freqs_hz": freqs},
            name=nid,
        )

    def frac_delay(
        self,
        x: Signal,
        delay_ms: Val | float,
        *,
        delay_r_ms: Val | float | None = None,
        fb: Val | float = 0.0,
        max_samples: int = 2048,
        interp: str = "linear",
        name: str | None = None,
    ) -> Signal:
        if interp not in ("linear", "exact"):
            raise ValueError(f"Unknown FracDelay interp {interp!r}")
        attrs: dict[str, Any] = {
            "delay_ms": _as_val(delay_ms),
            "fb": _as_val(fb),
            "max_samples": int(max_samples),
            "interp": interp,
        }
        if delay_r_ms is not None:
            attrs["delay_r_ms"] = _as_val(delay_r_ms)
        return self._add("FracDelay", (x,), ((x.channels, x.pdc, name or ""),), attrs, name=name)[0]
