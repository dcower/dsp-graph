"""LFO-modulated N-stage all-pass phaser op (`AllpassPhaser`) and `PhaserBuilderMixin`."""

from __future__ import annotations

import math

import torch

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.ops._ola import analyze_ola, synth_ola_channel
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.lfo import eval_lfo_wave_torch, sample_ctrl_at_frames

_OLA_NFFT = 1024
_OLA_HOP = 256


@register_op("AllpassPhaser")
class AllpassPhaserOp(BaseOpHandler):
    """LFO-modulated all-pass phaser (global-feedback N-stage AP1 or resonant-biquad + 2x AP1).

    Accepts an optional external ``lfo`` control signal (`[0, 1]`, mono or stereo) for
    explicit graph-level LFO composition, or synthesizes an internal LFO when omitted.
    In PyTorch, evaluates the quasi-static transfer function over COLA overlap-add frames
    (``nfft=1024, hop=256``), differentiable on CPU, CUDA, and MPS.
    In JSFX, emits sample-by-sample bilinear stages via `lib_core.jsfx-inc` primitives.
    """

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])  # [B, C, T]
        ext_lfo = ctx.get_sig(node.inputs[1]) if len(node.inputs) > 1 else None
        ad = node.attr_dict()
        n_stages = int(ad["n_stages"])
        sweep = str(ad.get("sweep", "lin"))
        lfo_shape = str(ad.get("lfo_shape", "sin"))
        topology = str(ad.get("topology", "ap_feedback"))
        sr_f = float(ctx.sr)
        rate_hz = ctx.eval_val(ad["rate_hz"]).clamp(0.01, 20.0)
        f_min = ctx.eval_val(ad["f_min_hz"]).clamp(20.0, 0.40 * sr_f)
        f_max = torch.maximum(ctx.eval_val(ad["f_max_hz"]).clamp(40.0, 0.44 * sr_f), f_min + 1.0)
        fb = ctx.eval_val(ad["feedback"]).clamp(-0.95, 0.95)
        sweep_exp = ctx.eval_val(ad.get("sweep_exp", 1.0)).clamp(0.25, 4.0)
        st_rad = ctx.eval_val(ad["stereo_phase_deg"]) * (math.pi / 180.0)
        ph0_rad = ctx.eval_val(ad["lfo_phase_deg"]) * (math.pi / 180.0)

        ana = analyze_ola(sig, sr_f, _OLA_NFFT, _OLA_HOP)
        z1 = ana.z1
        z2 = z1 * z1
        lfo_fr = sample_ctrl_at_frames(ext_lfo, ana.t_fr, sr_f) if ext_lfo is not None else None
        outs_ch: list[torch.Tensor] = []

        for ch in range(ana.n_ch):
            if lfo_fr is not None:
                lfo_ch = ch if lfo_fr.shape[1] > 1 else 0
                u = lfo_fr[:, lfo_ch, :].clamp(0.0, 1.0)  # [B, nf]
                is_batched = True
            else:
                ph = (2.0 * math.pi) * rate_hz * ana.t_fr + ph0_rad + (st_rad if ch == 1 else 0.0)
                u = eval_lfo_wave_torch(ph, lfo_shape)  # [nf]
                is_batched = False

            if sweep == "log":
                sweep_u = torch.pow(u.clamp(min=0.0), sweep_exp)
                fc = (
                    (f_max * torch.pow(f_min / f_max, sweep_u))
                    if topology == "resonant_biquad"
                    else (f_min * torch.pow(f_max / f_min, sweep_u))
                )
            else:
                fc = f_min + (f_max - f_min) * u
            fc = fc.clamp(20.0, 0.44 * sr_f)

            if topology == "resonant_biquad":
                # Resonant 2-stage allpass feedback biquad H_12(s) + polarity inversion + 2x AP1.
                c_b = sr_f / (math.pi * fc)
                k_r = fb.clamp(0.0, 0.95)
                c2 = c_b * c_b
                bs2, bs1 = 1.0 + k_r, -(2.0 + k_r)
                as2, as1, as0 = 1.0 + k_r, 2.0 * (1.0 - k_r), 1.0 + k_r
                a0_d = as2 * c2 + as1 * c_b + as0
                b0 = (bs2 * c2 + bs1 * c_b + 1.0) / a0_d
                b1 = (2.0 * (1.0 - bs2 * c2)) / a0_d
                b2 = (bs2 * c2 - bs1 * c_b + 1.0) / a0_d
                a1 = (2.0 * (as0 - as2 * c2)) / a0_d
                a2 = (as2 * c2 - as1 * c_b + as0) / a0_d
                z1_v = z1.view(1, 1, -1) if is_batched else z1[None, :]
                z2_v = z2.view(1, 1, -1) if is_batched else z2[None, :]
                h12 = (b0.unsqueeze(-1) + b1.unsqueeze(-1) * z1_v + b2.unsqueeze(-1) * z2_v) / (
                    1.0 + a1.unsqueeze(-1) * z1_v + a2.unsqueeze(-1) * z2_v
                )
                ap_a = ((c_b - 1.0) / (c_b + 1.0)).unsqueeze(-1)
                h_ap1 = (ap_a - z1_v) / (1.0 - ap_a * z1_v)
                h_ph = -h12 * h_ap1 * h_ap1
            else:
                ka = torch.tan((math.pi / sr_f) * fc)
                a_c = ((1.0 - ka) / (1.0 + ka)).unsqueeze(-1)
                z1_v = z1.view(1, 1, -1) if is_batched else z1[None, :]
                a1_h = (-a_c + z1_v) / (1.0 - a_c * z1_v)
                an = a1_h
                for _ in range(n_stages - 1):
                    an = an * a1_h
                h_ph = an / (1.0 - fb * z1_v * an + 1e-9)

            outs_ch.append(synth_ola_channel(ana, ch, h_ph))

        ctx.set_out(node, torch.stack(outs_ch, dim=1))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid, ad = node.id, node.attr_dict()
        in_tup = ctx.get_vars(node.inputs[0])
        is_mono = len(in_tup) == 1
        ext_tup = ctx.get_vars(node.inputs[1]) if len(node.inputs) > 1 else None
        n_stages = int(ad["n_stages"])
        sweep = str(ad.get("sweep", "lin"))
        lfo_shape = str(ad.get("lfo_shape", "sin"))
        topology = str(ad.get("topology", "ap_feedback"))

        rate_e = ctx.eel(ad["rate_hz"])
        fmin_e = ctx.eel(ad["f_min_hz"])
        fmax_e = ctx.eel(ad["f_max_hz"])
        fb_e = ctx.eel(ad["feedback"])
        sexp_e = ctx.eel(ad.get("sweep_exp", 1.0))
        st_e = ctx.eel(ad["stereo_phase_deg"])
        ph0_e = ctx.eel(ad["lfo_phase_deg"])

        def _u_var(suf: str, idx: int, ph_v: str) -> tuple[list[str], str]:
            if ext_tup is not None:
                return [], ext_tup[idx if len(ext_tup) > 1 else 0]
            uv = f"{nid}_u{suf}"
            if lfo_shape == "tri":
                return [f"  {uv} = lfo_tri({ph_v}, 0.5, 2.0, 2.0);"], uv
            return [f"  {uv} = lfo_sin({ph_v});"], uv

        def _fc_expr(uv: str) -> str:
            if sweep == "log":
                su = f"(max(0.0, {uv}) ^ {nid}_se)"
                if topology == "resonant_biquad":
                    return f"{nid}_fmax * ({nid}_frat ^ {su})"
                return f"{nid}_fmin * (({nid}_fmax / {nid}_fmin) ^ {su})"
            return f"{nid}_fmin + ({nid}_fmax - {nid}_fmin) * {uv}"

        upd = [
            f"  {nid}_fmin = max(20.0, min(0.40 * sr_s, {fmin_e}));",
            f"  {nid}_fmax = max({nid}_fmin + 1.0, min(0.44 * sr_s, {fmax_e}));",
            f"  {nid}_se = max(0.25, min(4.0, {sexp_e}));",
        ]
        if ext_tup is None:
            upd.extend(
                [
                    f"  {nid}_dph = max(0.01, min(20.0, {rate_e})) / sr_s;",
                    f"  {nid}_st = ({st_e}) / 360.0;",
                ]
            )

        ch_list = [("l", 0, in_tup[0])] if is_mono else [("l", 0, in_tup[0]), ("r", 1, in_tup[1])]
        out_vars = (f"ph_{nid}",) if is_mono else (f"ph_{nid}_l", f"ph_{nid}_r")
        init_parts = [] if ext_tup is not None else [f"{nid}_ph = ({ph0_e}) / 360.0;"]

        if topology == "resonant_biquad":
            for suf, _, _ in ch_list:
                init_parts.append(
                    f"{nid}_r{suf}.res_ap2_clr(); {nid}_a1{suf}.ap1_bi_clr(); {nid}_a2{suf}.ap1_bi_clr();"
                )
            upd.extend(
                [
                    f"  {nid}_frat = {nid}_fmin / {nid}_fmax;",
                    f"  {nid}_kr = max(0.0, min(0.95, {fb_e}));",
                    f"  {nid}_bs2 = 1.0 + {nid}_kr; {nid}_bs1 = -(2.0 + {nid}_kr);",
                    f"  {nid}_as2 = 1.0 + {nid}_kr; {nid}_as1 = 2.0 * (1.0 - {nid}_kr); {nid}_as0 = 1.0 + {nid}_kr;",
                ]
            )
            ctx.init_clr.append(" ".join(init_parts))
            ctx.update_lines.extend(upd)
            for (suf, idx, xi), yo in zip(ch_list, out_vars, strict=True):
                ph_v = f"{nid}_ph" if idx == 0 else f"{nid}_phr"
                if ext_tup is None and idx == 1:
                    ctx.sample_lines.append(
                        f"  {nid}_phr = {nid}_ph + {nid}_st; {nid}_phr -= floor({nid}_phr);"
                    )
                u_lines, uv = _u_var(suf, idx, ph_v)
                ctx.sample_lines.extend(u_lines)
                ctx.sample_lines.extend(
                    [
                        f"  {nid}_fc = max(20.0, min(0.44 * sr_s, {_fc_expr(uv)}));",
                        f"  {nid}_cb = sr_s / ($pi * {nid}_fc);",
                        f"  {nid}_y1 = -{nid}_r{suf}.res_ap2_proc({xi}, {nid}_cb, {nid}_bs2, {nid}_bs1, {nid}_as2, {nid}_as1, {nid}_as0);",
                        f"  {nid}_apa = ({nid}_cb - 1.0) / ({nid}_cb + 1.0);",
                        f"  {yo} = {nid}_a2{suf}.ap1_bi_proc({nid}_a1{suf}.ap1_bi_proc({nid}_y1, {nid}_apa), {nid}_apa);",
                    ]
                )
        else:
            for suf, _, _ in ch_list:
                init_parts.append(f"{nid}_fb{suf} = 0.0;")
                init_parts.extend(f"{nid}_s{suf}{s}.ap1_df2_clr();" for s in range(n_stages))
            upd.append(f"  {nid}_fb = max(-0.95, min(0.95, {fb_e}));")
            ctx.init_clr.append(" ".join(init_parts))
            ctx.update_lines.extend(upd)
            for (suf, idx, xi), yo in zip(ch_list, out_vars, strict=True):
                ph_v = f"{nid}_ph" if idx == 0 else f"{nid}_phr"
                if ext_tup is None and idx == 1:
                    ctx.sample_lines.append(
                        f"  {nid}_phr = {nid}_ph + {nid}_st; {nid}_phr -= floor({nid}_phr);"
                    )
                u_lines, uv = _u_var(suf, idx, ph_v)
                ctx.sample_lines.extend(u_lines)
                ctx.sample_lines.extend(
                    [
                        f"  {nid}_fc = max(20.0, min(0.44 * sr_s, {_fc_expr(uv)}));",
                        f"  {nid}_ka = tan($pi * {nid}_fc / sr_s);",
                        f"  {nid}_a = (1.0 - {nid}_ka) / (1.0 + {nid}_ka);",
                        f"  {nid}_v = {xi} + {nid}_fb * {nid}_fb{suf};",
                    ]
                )
                for s in range(n_stages):
                    ctx.sample_lines.append(
                        f"  {nid}_v = {nid}_s{suf}{s}.ap1_df2_proc({nid}_v, {nid}_a);"
                    )
                ctx.sample_lines.append(f"  {nid}_fb{suf} = {nid}_v; {yo} = {nid}_v;")

        if ext_tup is None:
            ctx.sample_lines.append(f"  {nid}_ph += {nid}_dph; {nid}_ph >= 1.0 ? {nid}_ph -= 1.0;")
        ctx.set_vars(node, out_vars)


class PhaserBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `AllpassPhaser`."""

    def allpass_phaser(
        self,
        x: Signal,
        rate_hz: Val | float,
        *,
        f_min_hz: Val | float = 230.0,
        f_max_hz: Val | float = 2250.0,
        feedback: Val | float = 0.0,
        stereo_phase_deg: Val | float = 90.0,
        lfo_phase_deg: Val | float = 0.0,
        n_stages: int = 4,
        sweep: str = "lin",
        sweep_exp: Val | float = 1.0,
        lfo_shape: str = "sin",
        topology: str = "ap_feedback",
        lfo: Signal | None = None,
        name: str | None = None,
    ) -> Signal:
        """N-stage LFO-modulated all-pass phaser (`pdc=0`)."""
        if x.channels not in ("mono", "stereo"):
            raise ValueError(f"allpass_phaser expects mono or stereo, got {x.channels}")
        if n_stages < 1 or n_stages > 12:
            raise ValueError(f"allpass_phaser n_stages must be in [1, 12], got {n_stages}")
        if sweep not in ("lin", "log"):
            raise ValueError(f"allpass_phaser sweep must be 'lin' or 'log', got {sweep!r}")
        if lfo_shape not in ("sin", "tri"):
            raise ValueError(f"allpass_phaser lfo_shape must be 'sin' or 'tri', got {lfo_shape!r}")
        if topology not in ("ap_feedback", "resonant_biquad"):
            raise ValueError(
                f"allpass_phaser topology must be 'ap_feedback' or 'resonant_biquad', got {topology!r}"
            )
        inputs: tuple[Signal, ...] = (x,) if lfo is None else (x, lfo)
        attrs = {
            "rate_hz": _as_val(rate_hz),
            "f_min_hz": _as_val(f_min_hz),
            "f_max_hz": _as_val(f_max_hz),
            "feedback": _as_val(feedback),
            "stereo_phase_deg": _as_val(stereo_phase_deg),
            "lfo_phase_deg": _as_val(lfo_phase_deg),
            "n_stages": int(n_stages),
            "sweep": sweep,
            "sweep_exp": _as_val(sweep_exp),
            "lfo_shape": lfo_shape,
            "topology": topology,
        }
        return self._add(
            "AllpassPhaser", inputs, ((x.channels, x.pdc, name or ""),), attrs, name=name
        )[0]
