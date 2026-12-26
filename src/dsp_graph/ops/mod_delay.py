"""LFO-modulated fractional feedback delay op (`ModDelay`) and `ModDelayBuilderMixin`.

Covers analog flangers, choruses, and modulated comb/vibrato delays. Accepts an
optional external `Lfo` control signal (`[0, 1]`) for explicit graph composition.
Evaluates the quasi-static modulated comb transfer function over COLA overlap-add
frames in PyTorch (fully differentiable on CPU/CUDA/MPS) and emits a sample-rate
linearly-interpolated feedback ring buffer using `lib_core.jsfx-inc` helpers (`pdc=0`).
"""

from __future__ import annotations

import math

import torch

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.ops._ola import analyze_ola, synth_ola_channel
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.lfo import eval_lfo_wave_torch, sample_ctrl_at_frames

_OLA_NFFT = 2048
_OLA_HOP = 256


@register_op("ModDelay")
class ModDelayOp(BaseOpHandler):
    """LFO-modulated fractional feedback delay line with 1-pole loop tone filter."""

    supports_batched_params = False

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])  # [B, C, T]
        ext_lfo = ctx.get_sig(node.inputs[1]) if len(node.inputs) > 1 else None
        ad = node.attr_dict()
        sweep = str(ad.get("sweep", "exp"))
        lfo_shape = str(ad.get("lfo_shape", "tri"))
        lpf_mode = str(ad.get("lpf_mode", "exp"))
        sr_f = float(ctx.sr)
        rate_hz = ctx.eval_val(ad["rate_hz"]).clamp(0.01, 20.0)
        d_min = ctx.eval_val(ad["delay_min_ms"]).clamp(0.1, 40.0)
        d_max = torch.maximum(ctx.eval_val(ad["delay_max_ms"]).clamp(0.2, 50.0), d_min + 0.05)
        fb = ctx.eval_val(ad["feedback"]).clamp(-0.95, 0.95)
        tone_hz = ctx.eval_val(ad["tone_hz"]).clamp(200.0, 0.45 * sr_f)
        hp_hz = ctx.eval_val(ad.get("hp_hz", 0.0)).clamp(0.0, 0.40 * sr_f)
        duty = ctx.eval_val(ad.get("lfo_duty", 0.5)).clamp(0.05, 0.95)
        st_rad = ctx.eval_val(ad["stereo_phase_deg"]) * (math.pi / 180.0)
        ph0_rad = ctx.eval_val(ad["lfo_phase_deg"]) * (math.pi / 180.0)

        ana = analyze_ola(sig, sr_f, _OLA_NFFT, _OLA_HOP)
        z1 = ana.z1

        if lpf_mode == "bilinear":
            kl = (math.pi / sr_f) * tone_hz
            bl0 = kl / (1.0 + kl)
            al1 = (kl - 1.0) / (1.0 + kl)
            h_f = (bl0 * (1.0 + z1)) / (1.0 + al1 * z1)
        else:
            a_lp = torch.exp((-2.0 * math.pi) * tone_hz / sr_f)
            h_f = (1.0 - a_lp) / (1.0 - a_lp * z1)

        if float(hp_hz.detach().item()) > 1.0 or hp_hz.requires_grad:
            kh = (math.pi / sr_f) * hp_hz.clamp(min=1.0)
            bh0 = 1.0 / (1.0 + kh)
            ah1 = (kh - 1.0) / (1.0 + kh)
            h_hp = (bh0 * (1.0 - z1)) / (1.0 + ah1 * z1)
            use_hp = (hp_hz > 1.0).to(torch.float32)
            h_f = h_f * (1.0 - use_hp + use_hp * h_hp)

        lfo_fr = sample_ctrl_at_frames(ext_lfo, ana.t_fr, sr_f) if ext_lfo is not None else None
        outs_ch: list[torch.Tensor] = []

        for ch in range(ana.n_ch):
            if lfo_fr is not None:
                lfo_ch = ch if lfo_fr.shape[1] > 1 else 0
                u = lfo_fr[:, lfo_ch, :].clamp(0.0, 1.0)  # [B, nf]
                is_batched = True
            else:
                ph = (2.0 * math.pi) * rate_hz * ana.t_fr + ph0_rad + (st_rad if ch == 1 else 0.0)
                u = eval_lfo_wave_torch(ph, lfo_shape, duty=duty)
                is_batched = False
            d_ms = (
                d_min * torch.pow(d_max / d_min, u)
                if sweep == "exp"
                else d_min + (d_max - d_min) * u
            )
            d_samps = (d_ms * (sr_f * 0.001)).clamp(1.0, float(ana.nfft // 2 - 2))
            ang = -d_samps.unsqueeze(-1) * (ana.w.view(1, 1, -1) if is_batched else ana.w[None, :])
            z_d = torch.complex(torch.cos(ang), torch.sin(ang))
            h_fv = h_f.view(1, 1, -1) if is_batched else h_f[None, :]
            loop_h = h_fv * z_d
            h_comb = loop_h / (1.0 - fb * loop_h + 1e-9)
            outs_ch.append(synth_ola_channel(ana, ch, h_comb))

        ctx.set_out(node, torch.stack(outs_ch, dim=1).to(sig.dtype))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ext_tup = ctx.get_vars(node.inputs[1]) if len(node.inputs) > 1 else None
        ad = node.attr_dict()
        nid = node.id
        sweep = str(ad.get("sweep", "exp"))
        lfo_shape = str(ad.get("lfo_shape", "tri"))
        lpf_mode = str(ad.get("lpf_mode", "exp"))
        max_samps = int(ad.get("max_samples", 4096))
        hp_val = ad.get("hp_hz", 0.0)
        has_hp = not (isinstance(hp_val, (int, float)) and float(hp_val) <= 1.0)

        ring = ctx.mem.alloc_stereo_ring(f"md_{nid}", max_samps)
        ol, or_ = f"mdo_{nid}_l", f"mdo_{nid}_r"

        rate_e = ctx.eel(ad["rate_hz"])
        dmin_e = ctx.eel(ad["delay_min_ms"])
        dmax_e = ctx.eel(ad["delay_max_ms"])
        fb_e = ctx.eel(ad["feedback"])
        tn_e = ctx.eel(ad["tone_hz"])
        hp_e = ctx.eel(hp_val) if has_hp else "0.0"
        duty_e = ctx.eel(ad.get("lfo_duty", 0.5))
        st_e = ctx.eel(ad["stereo_phase_deg"])
        ph0_e = ctx.eel(ad["lfo_phase_deg"])

        init_parts = [] if ext_tup is not None else [f"{nid}_ph = ({ph0_e}) / 360.0;"]
        if lpf_mode == "bilinear":
            init_parts.append(f"{nid}_l.mod_dly_bi_clr(); {nid}_r.mod_dly_bi_clr();")
        else:
            init_parts.append(f"{nid}_lpl = 0.0; {nid}_lpr = 0.0;")
            if has_hp:
                init_parts.append(f"{nid}_hpl.hp1_bi_clr(); {nid}_hpr.hp1_bi_clr();")
        ctx.init_clr.append(" ".join(init_parts))

        upd = [
            f"  {nid}_dmin = max(0.1, min(40.0, {dmin_e}));",
            f"  {nid}_dmax = max({nid}_dmin + 0.05, min(50.0, {dmax_e}));",
            f"  {nid}_drat = {nid}_dmax / {nid}_dmin;",
            f"  {nid}_fb = max(-0.95, min(0.95, {fb_e}));",
            f"  {nid}_tn = max(200.0, min(0.45 * sr_s, {tn_e}));",
        ]
        if ext_tup is None:
            upd.extend(
                [
                    f"  {nid}_dph = max(0.01, min(20.0, {rate_e})) / sr_s;",
                    f"  {nid}_du = max(0.05, min(0.95, {duty_e}));",
                    f"  {nid}_idu = 1.0 / {nid}_du; {nid}_idu1 = 1.0 / (1.0 - {nid}_du);",
                    f"  {nid}_st = ({st_e}) / 360.0;",
                ]
            )
        if lpf_mode == "bilinear":
            upd.extend(
                [
                    f"  {nid}_kl = $pi * {nid}_tn / sr_s;",
                    f"  {nid}_blp = {nid}_kl / (1.0 + {nid}_kl); {nid}_alp = (1.0 - {nid}_kl) / (1.0 + {nid}_kl);",
                ]
            )
        else:
            upd.extend(
                [
                    f"  {nid}_alp = exp(-2.0 * $pi * {nid}_tn / sr_s);",
                    f"  {nid}_blp = 1.0 - {nid}_alp;",
                ]
            )
        if has_hp:
            upd.extend(
                [
                    f"  {nid}_hp = max(0.0, min(0.40 * sr_s, {hp_e}));",
                    f"  {nid}_kh = $pi * max(1.0, {nid}_hp) / sr_s;",
                    f"  {nid}_bhp = 1.0 / (1.0 + {nid}_kh); {nid}_ahp = (1.0 - {nid}_kh) / (1.0 + {nid}_kh);",
                ]
            )
        if lpf_mode == "bilinear":
            hp_flag = f"({nid}_hp > 1.0)" if has_hp else "0"
            bhp_v = f"{nid}_bhp" if has_hp else "0.0"
            ahp_v = f"{nid}_ahp" if has_hp else "0.0"
            upd.append(
                f"  {nid}_l.mod_dly_bi_set({nid}_fb, {nid}_blp, {nid}_alp, {bhp_v}, {ahp_v}, {hp_flag}); "
                f"{nid}_r.mod_dly_bi_set({nid}_fb, {nid}_blp, {nid}_alp, {bhp_v}, {ahp_v}, {hp_flag});"
            )
        ctx.update_lines.extend(upd)

        max_d = float(ring.size - 2)
        for idx, (suf, xin, xout, rbuf) in enumerate(
            (("l", il, ol, f"{ring.name}_l"), ("r", ir, or_, f"{ring.name}_r"))
        ):
            if ext_tup is not None:
                u = ext_tup[idx if len(ext_tup) > 1 else 0]
            else:
                ph_expr = f"{nid}_ph" if idx == 0 else f"({nid}_ph + {nid}_st)"
                u = f"{nid}_u{suf}"
                if lfo_shape == "tri":
                    ctx.sample_lines.append(
                        f"  {u} = lfo_tri({ph_expr}, {nid}_du, {nid}_idu, {nid}_idu1);"
                    )
                else:
                    ctx.sample_lines.append(f"  {u} = lfo_sin({ph_expr});")
            dm = f"{nid}_dm{suf}"
            ds = f"{nid}_ds{suf}"
            raw = f"{nid}_rw{suf}"
            lp = f"{nid}_lp{suf}"
            dm_expr = (
                f"{nid}_dmin * pow({nid}_drat, {u})"
                if sweep == "exp"
                else f"{nid}_dmin + ({nid}_dmax - {nid}_dmin) * {u}"
            )
            if lpf_mode == "bilinear":
                ctx.sample_lines.extend(
                    [
                        f"  {dm} = {dm_expr};",
                        f"  {ds} = max(1.0, min({max_d:.1f}, {dm} * sr_s * 0.001));",
                        f"  {xout} = {nid}_{suf}.mod_dly_bi_step({rbuf}, {ring.name}_i, {ring.mask}, {xin}, {ds});",
                    ]
                )
            else:
                ctx.sample_lines.extend(
                    [
                        f"  {dm} = {dm_expr};",
                        f"  {ds} = max(1.0, min({max_d:.1f}, {dm} * sr_s * 0.001));",
                        f"  {raw} = ring_read_lin({rbuf}, {ring.name}_i, {ring.mask}, {ds});",
                        f"  {lp} = {nid}_blp * {raw} + {nid}_alp * {lp};",
                    ]
                )
                tap = lp
                if has_hp:
                    hy = f"{nid}_hy{suf}"
                    ctx.sample_lines.append(
                        f"  {hy} = {nid}_hp > 1.0 ? {nid}_hp{suf}.hp1_bi_proc({lp}, {nid}_bhp, {nid}_ahp) : {lp};"
                    )
                    tap = hy
                ctx.sample_lines.extend(
                    [
                        f"  {rbuf}[{ring.name}_i] = {xin} + {nid}_fb * {tap};",
                        f"  {xout} = {tap};",
                    ]
                )
        ctx.sample_lines.append(f"  {ring.name}_i = ({ring.name}_i + 1) & {ring.mask};")
        if ext_tup is None:
            ctx.sample_lines.append(f"  {nid}_ph += {nid}_dph; {nid}_ph >= 1.0 ? {nid}_ph -= 1.0;")
        ctx.set_vars(node, (ol, or_))


class ModDelayBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `ModDelay`."""

    def mod_delay(
        self,
        x: Signal,
        rate_hz: Val | float,
        *,
        delay_min_ms: Val | float = 0.5,
        delay_max_ms: Val | float = 5.0,
        feedback: Val | float = 0.4,
        tone_hz: Val | float = 12000.0,
        hp_hz: Val | float = 0.0,
        lpf_mode: str = "exp",
        lfo_duty: Val | float = 0.5,
        stereo_phase_deg: Val | float = 90.0,
        lfo_phase_deg: Val | float = 0.0,
        lfo_shape: str = "tri",
        sweep: str = "exp",
        max_samples: int = 4096,
        lfo: Signal | None = None,
        name: str | None = None,
    ) -> Signal:
        """LFO-modulated fractional feedback delay line (flanger/chorus/vibrato, `pdc=0`)."""
        if x.channels != "stereo":
            raise ValueError(f"mod_delay expects stereo signal, got {x.channels}")
        if lfo_shape not in ("tri", "sin"):
            raise ValueError(f"mod_delay lfo_shape must be 'tri' or 'sin', got {lfo_shape!r}")
        if sweep not in ("exp", "lin"):
            raise ValueError(f"mod_delay sweep must be 'exp' or 'lin', got {sweep!r}")
        if lpf_mode not in ("exp", "bilinear"):
            raise ValueError(f"mod_delay lpf_mode must be 'exp' or 'bilinear', got {lpf_mode!r}")
        inputs: tuple[Signal, ...] = (x,) if lfo is None else (x, lfo)
        return self._add(
            "ModDelay",
            inputs,
            (("stereo", x.pdc, name or ""),),
            {
                "rate_hz": _as_val(rate_hz),
                "delay_min_ms": _as_val(delay_min_ms),
                "delay_max_ms": _as_val(delay_max_ms),
                "feedback": _as_val(feedback),
                "tone_hz": _as_val(tone_hz),
                "hp_hz": _as_val(hp_hz),
                "lpf_mode": lpf_mode,
                "lfo_duty": _as_val(lfo_duty),
                "stereo_phase_deg": _as_val(stereo_phase_deg),
                "lfo_phase_deg": _as_val(lfo_phase_deg),
                "lfo_shape": lfo_shape,
                "sweep": sweep,
                "max_samples": int(max_samples),
            },
            name=name,
        )[0]
