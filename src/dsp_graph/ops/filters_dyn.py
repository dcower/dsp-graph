"""Dynamic filter ops (`DynBell`, `DynSVFBank`) + mixin."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.kernels.freqz import (
    cytomic_bp_freqz,
    cytomic_svf_freqz,
    get_fft_trigs,
)
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext


def _bell_shelf_freqz(
    mode: str,
    fc_t: Any,
    q_t: Any,
    gain_db_t: Any,
    sr: float,
    n_fft: int,
    device: Any,
) -> Any:
    """Self-contained Cytomic bell/ls/hs frequency response (keeps zero intra-ops imports)."""
    ch, sh = get_fft_trigs(n_fft, device)[4:]
    fc_v = torch.as_tensor(fc_t, dtype=torch.float32, device=device)
    qv = torch.as_tensor(q_t, dtype=torch.float32, device=device).clamp(min=0.1)
    A = torch.pow(10.0, torch.as_tensor(gain_db_t, dtype=torch.float32, device=device) / 40.0)
    if fc_v.ndim == 1:
        fc_v = fc_v.unsqueeze(-1)
    if qv.ndim == 1:
        qv = qv.unsqueeze(-1)
    if A.ndim == 1:
        A = A.unsqueeze(-1)
    if fc_v.ndim > 0 or qv.ndim > 0 or A.ndim > 0:
        ch = ch.unsqueeze(0)
        sh = sh.unsqueeze(0)
    if mode == "bell":
        g = torch.tan((math.pi / sr) * torch.clamp(fc_v, 15.0, 0.45 * sr))
        k = 1.0 / torch.clamp(qv * A, min=0.05)
        return cytomic_svf_freqz(g, k, 1.0, k * (A * A - 1.0), 0.0, ch, sh)
    if mode == "ls":
        g = torch.tan((math.pi / sr) * torch.clamp(fc_v, 15.0, 0.42 * sr)) / torch.sqrt(
            A.clamp(min=0.1)
        )
        k = 1.0 / qv
        return cytomic_svf_freqz(g, k, 1.0, (A - 1.0) / qv, A * A - 1.0, ch, sh)
    if mode == "hs":
        g = torch.tan((math.pi / sr) * torch.clamp(fc_v, 15.0, 0.44 * sr)) * torch.sqrt(
            A.clamp(min=0.1)
        )
        k = 1.0 / qv
        return cytomic_svf_freqz(g, k, A * A, ((1.0 - A) * A) / qv, 1.0 - A * A, ch, sh)
    raise ValueError(f"Unsupported dynamic SVF mode: {mode!r}")


@register_op("DynBell")
class DynBellOp(BaseOpHandler):
    """Dynamic peaking bell (`zdf` or `fixed_pole` bandpass-modulation)."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ad = node.attr_dict()
        sig = ctx.get_sig(node.inputs[0])
        ctrl = ctx.get_sig(node.inputs[1])
        fc = ctx.eval_val(ad["fc_hz"])
        q = ctx.eval_val(ad["q"])
        sc = ctx.eval_val(ad.get("scale", 1.0))
        x_sp = torch.fft.rfft(sig, n=ctx.n_fft, dim=-1)
        H_bp = cytomic_bp_freqz(fc, q, float(ctx.sr), ctx.n_fft, ctx.device)
        bp = torch.fft.irfft(x_sp * H_bp, n=ctx.n_fft, dim=-1)[..., : ctx.n_samples]
        m = torch.pow(10.0, (ctrl * sc) / 20.0) - 1.0
        ctx.set_out(node, sig + m * bp)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        ad = node.attr_dict()
        in_tup = ctx.get_vars(node.inputs[0])
        ctrl_v = ctx.get_vars(node.inputs[1])[0]
        fc_e = ctx.eel(ad["fc_hz"])
        q_e = ctx.eel(ad["q"])
        sc_e = ctx.eel(ad.get("scale", 1.0))
        impl = str(ad.get("impl", "zdf"))
        if impl == "fixed_pole":
            ctx.sample_lines.append(f"  {nid}_m = exp(({ctrl_v} * {sc_e}) * ALC_LN10_20) - 1.0;")
            if len(in_tup) == 1:
                ctx.init_clr.append(f"{nid}_st.svf_clr();")
                ctx.update_lines.append(f"  {nid}_st.svf_set_q({fc_e}, {q_e}, sr_s);")
                ov = f"db_{nid}"
                ctx.sample_lines.append(f"  {ov} = {nid}_st.svf_dyn_fixed({in_tup[0]}, {nid}_m);")
                ctx.set_vars(node, (ov,))
            else:
                ctx.init_clr.append(f"{nid}_l.svf_clr(); {nid}_r.svf_clr();")
                ctx.update_lines.append(
                    f"  {nid}_l.svf_set_q({fc_e}, {q_e}, sr_s); {nid}_r.svf_set_q({fc_e}, {q_e}, sr_s);"
                )
                ol, or_ = f"db_{nid}_l", f"db_{nid}_r"
                ctx.sample_lines.append(
                    f"  {ol} = {nid}_l.svf_dyn_fixed({in_tup[0]}, {nid}_m); {or_} = {nid}_r.svf_dyn_fixed({in_tup[1]}, {nid}_m);"
                )
                ctx.set_vars(node, (ol, or_))
        else:
            ctx.update_lines.append(
                f"  {nid}_g = tan($pi * min(max({fc_e}, 15.0), 0.44 * sr_s) / sr_s);"
            )
            ctx.update_lines.append(f"  {nid}_k = 1.0 / max({q_e}, 0.1);")
            ctx.sample_lines.append(f"  {nid}_A = exp(({ctrl_v} * {sc_e}) * (ALC_LN10_20 * 0.5));")
            if len(in_tup) == 1:
                ctx.init_clr.append(f"{nid}_st.svf_clr();")
                ov = f"db_{nid}"
                ctx.sample_lines.append(
                    f"  {ov} = {nid}_st.svf_bell_dyn({in_tup[0]}, {nid}_g, {nid}_k, {nid}_A);"
                )
                ctx.set_vars(node, (ov,))
            else:
                ctx.init_clr.append(f"{nid}_l.svf_clr(); {nid}_r.svf_clr();")
                ol, or_ = f"db_{nid}_l", f"db_{nid}_r"
                ctx.sample_lines.append(
                    f"  {ol} = {nid}_l.svf_bell_dyn({in_tup[0]}, {nid}_g, {nid}_k, {nid}_A); "
                    f"{or_} = {nid}_r.svf_bell_dyn({in_tup[1]}, {nid}_g, {nid}_k, {nid}_A);"
                )
                ctx.set_vars(node, (ol, or_))


@register_op("DynSVFBank")
class DynSVFBankOp(BaseOpHandler):
    """Multi-band quiet-guarded SVF bank with Mid/Side tilt shelves and control glide."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ad = node.attr_dict()
        sig = ctx.get_sig(node.inputs[0])
        sc_sig = ctx.get_sig(node.inputs[1])
        ds = sc_sig[:, 0].mean(dim=-1)
        sr_f = float(ctx.sr)
        H_base = torch.ones(
            (ctx.batch_size, ctx.n_fft // 2 + 1), dtype=torch.complex64, device=ctx.device
        )
        for fc_v, q_v, g_expr in ad["bands"]:
            gdb = ctx.eval_val(g_expr).reshape(-1).expand(ctx.batch_size) * ds
            H_base = H_base * _bell_shelf_freqz("bell", fc_v, q_v, gdb, sr_f, ctx.n_fft, ctx.device)
        mt_db = ctx.eval_val(ad["mid_tilt_db"]).reshape(-1).expand(ctx.batch_size) * ds
        st_db = ctx.eval_val(ad["side_tilt_db"]).reshape(-1).expand(ctx.batch_size) * ds
        H_m = (
            H_base
            * _bell_shelf_freqz("ls", 650.0, 0.58, -0.5 * mt_db, sr_f, ctx.n_fft, ctx.device)
            * _bell_shelf_freqz("hs", 1600.0, 0.58, 0.5 * mt_db, sr_f, ctx.n_fft, ctx.device)
        )
        H_s = (
            H_base
            * _bell_shelf_freqz("hs", 3200.0, 0.65, st_db, sr_f, ctx.n_fft, ctx.device)
            * _bell_shelf_freqz("ls", 220.0, 0.65, -0.25 * st_db, sr_f, ctx.n_fft, ctx.device)
        )
        m0 = 0.5 * (sig[:, 0] + sig[:, 1])
        s0 = 0.5 * (sig[:, 0] - sig[:, 1])
        ym = torch.fft.irfft(torch.fft.rfft(m0, n=ctx.n_fft, dim=-1) * H_m, n=ctx.n_fft, dim=-1)[
            ..., : ctx.n_samples
        ]
        ys = torch.fft.irfft(torch.fft.rfft(s0, n=ctx.n_fft, dim=-1) * H_s, n=ctx.n_fft, dim=-1)[
            ..., : ctx.n_samples
        ]
        ctx.set_out(node, torch.stack([ym + ys, ym - ys], dim=1))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        ad = node.attr_dict()
        il, ir = ctx.get_vars(node.inputs[0])
        sc_v = ctx.get_vars(node.inputs[1])[0]
        bands = ad["bands"]
        mt_e = ctx.eel(ad["mid_tilt_db"])
        st_e = ctx.eel(ad["side_tilt_db"])
        chop = int(ad.get("ctrl_hop", 32))
        cgl_ms = float(ad.get("ctrl_glide_ms", 50.0))
        upd_body: list[str] = []
        for bi, (fc_v, q_v, g_expr) in enumerate(bands):
            ge = ctx.eel(g_expr)
            ctx.init_clr.append(f"{nid}_b{bi}l.svf_clr(); {nid}_b{bi}r.svf_clr();")
            upd_body.append(
                f"  {nid}_b{bi}l.svf_set_bell({fmt_num(fc_v)}, ({ge}) * ds, {fmt_num(q_v)}, sr_s); "
                f"{nid}_b{bi}r.svf_set_bell({fmt_num(fc_v)}, ({ge}) * ds, {fmt_num(q_v)}, sr_s);"
            )
        ctx.init_clr.append(
            f"{nid}_ml.svf_clr(); {nid}_mh.svf_clr(); {nid}_sh.svf_clr(); {nid}_sl.svf_clr(); "
            f"{nid}_cnt = 0; {nid}_last = -1.0; {nid}_cur = 1.0;"
        )
        upd_body.append(f"  {nid}_mt = ({mt_e}) * ds; {nid}_st = ({st_e}) * ds;")
        upd_body.append(
            f"  {nid}_ml.svf_set_ls(650.0, -0.5 * {nid}_mt, 0.58, sr_s); {nid}_mh.svf_set_hs(1600.0, 0.5 * {nid}_mt, 0.58, sr_s);"
        )
        upd_body.append(
            f"  {nid}_sh.svf_set_hs(3200.0, {nid}_st, 0.65, sr_s); {nid}_sl.svf_set_ls(220.0, -0.25 * {nid}_st, 0.65, sr_s);"
        )
        upd_body.append(f"  {nid}_last = ds;")
        ctx.helper_fns.append(f"function svfbank_upd_{nid}(ds) (\n" + "\n".join(upd_body) + "\n);")
        ctx.update_lines.append(
            f"  {nid}_glide = exp(-{fmt_num(chop)} / (sr_s * {fmt_num(cgl_ms * 0.001)}));"
        )
        ctx.update_lines.append(f"  {nid}_last = -1.0; svfbank_upd_{nid}({nid}_cur);")
        ctx.sample_lines.append(f"  {nid}_cnt += 1; {nid}_cnt >= {chop} ? (")
        ctx.sample_lines.append(
            f"    {nid}_cnt = 0; {nid}_cur = {nid}_glide * {nid}_cur + (1.0 - {nid}_glide) * {sc_v};"
        )
        ctx.sample_lines.append(
            f"    abs({nid}_cur - {nid}_last) > 0.002 ? svfbank_upd_{nid}({nid}_cur);"
        )
        ctx.sample_lines.append("  );")
        ctx.sample_lines.append(f"  {nid}_xl = {il}; {nid}_xr = {ir};")
        for bi in range(len(bands)):
            ctx.sample_lines.append(
                f"  {nid}_xl = {nid}_b{bi}l.svf_bell({nid}_xl); {nid}_xr = {nid}_b{bi}r.svf_bell({nid}_xr);"
            )
        ctx.sample_lines.append(
            f"  {nid}_m = 0.5 * ({nid}_xl + {nid}_xr); {nid}_s = 0.5 * ({nid}_xl - {nid}_xr);"
        )
        ctx.sample_lines.append(f"  {nid}_m = {nid}_mh.svf_hs({nid}_ml.svf_ls({nid}_m));")
        ctx.sample_lines.append(f"  {nid}_s = {nid}_sl.svf_ls({nid}_sh.svf_hs({nid}_s));")
        ol, or_ = f"sb_{nid}_l", f"sb_{nid}_r"
        ctx.sample_lines.append(f"  {ol} = {nid}_m + {nid}_s; {or_} = {nid}_m - {nid}_s;")
        ctx.set_vars(node, (ol, or_))


class FilterDynBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` methods for dynamic peaking bells and multi-band SVF banks."""

    def dyn_bell(
        self,
        x: Signal,
        ctrl_db: Signal,
        *,
        fc_hz: Val | float,
        q: Val | float = 1.0,
        impl: str = "zdf",
        scale: Val | float = 1.0,
        name: str | None = None,
    ) -> Signal:
        if impl not in ("zdf", "fixed_pole"):
            raise ValueError(f"dyn_bell impl must be 'zdf' or 'fixed_pole', got {impl!r}")
        pdc_out = max(x.pdc, ctrl_db.pdc)
        return self._add(
            "DynBell",
            (x, ctrl_db),
            ((x.channels, pdc_out, name or ""),),
            {"fc_hz": _as_val(fc_hz), "q": _as_val(q), "impl": impl, "scale": _as_val(scale)},
            name=name,
        )[0]

    def dyn_svf_bank(
        self,
        x: Signal,
        scale_sig: Signal,
        *,
        bands: Sequence[tuple[float, float, Val | float]],
        mid_tilt_db: Val | float = 0.0,
        side_tilt_db: Val | float = 0.0,
        ctrl_hop: int = 32,
        ctrl_glide_ms: float = 50.0,
        name: str | None = None,
    ) -> Signal:
        if x.channels != "stereo":
            raise ValueError(f"dyn_svf_bank expects stereo signal, got {x.channels}")
        btup = tuple((float(fc), float(q), _as_val(gdb)) for fc, q, gdb in bands)
        pdc_out = max(x.pdc, scale_sig.pdc)
        return self._add(
            "DynSVFBank",
            (x, scale_sig),
            ((x.channels, pdc_out, name or ""),),
            {
                "bands": btup,
                "mid_tilt_db": _as_val(mid_tilt_db),
                "side_tilt_db": _as_val(side_tilt_db),
                "ctrl_hop": int(ctrl_hop),
                "ctrl_glide_ms": float(ctrl_glide_ms),
            },
            name=name,
        )[0]
