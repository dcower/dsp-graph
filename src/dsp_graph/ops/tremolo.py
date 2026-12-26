"""LFO-modulated amplitude tremolo / autopan op (`LfoTremolo`) and `TremoloBuilderMixin`."""

from __future__ import annotations

import math

import torch

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.lfo import eval_lfo_wave_torch

_INV_TANH_4P5 = 1.0 / math.tanh(4.5)

# Optocoupler / LDR voltage-divider model constants (standard tube-amp optical tremolo).
_OPTO_BLK = 32
_OPTO_POT_OHM = 50_000.0
_OPTO_LOAD_OHM = 75_000.0
_OPTO_LDR_ON_OHM = 1_000.0
_OPTO_LDR_DARK_OHM = 10_001_000.0
_OPTO_SLEW_OHM_PER_S = 15e6
_OPTO_LPF_HZ = 7.5
_OPTO_BIAS_TUBE = 0.45  # Half-wave rectification threshold in classic tube-amp bias tremolo
_OPTO_MAKEUP_GAIN = (_OPTO_POT_OHM + _OPTO_LOAD_OHM) / _OPTO_POT_OHM  # 2.5 -> unity when dark


@register_op("LfoTremolo")
class LfoTremoloOp(BaseOpHandler):
    """LFO amplitude modulator: linear sine/triangle/soft-square or optocoupler LDR divider.

    In ``mode="linear"``, accepts an optional external ``lfo`` control signal (`[0, 1]`).
    In ``mode="opto_ldr"``, a half-wave-rectified sine LFO drives a photoresistor (LDR)
    shunting a 50 kOhm intensity pot against a 75 kOhm load resistor, with upward dark-time
    slew limiting and a 7.5 Hz optical response filter updated every 32 samples.
    """

    supports_batched_params = False

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])  # [B, C, T]
        ext_lfo = ctx.get_sig(node.inputs[1]) if len(node.inputs) > 1 else None
        ad = node.attr_dict()
        mode = str(ad.get("mode", "linear"))
        sr_f = float(ctx.sr)
        dev = ctx.device
        _, n_ch, n_samps = sig.shape

        depth = ctx.eval_val(ad["depth"]).clamp(0.0, 1.0)
        wf = ctx.eval_val(ad["waveform"]).clamp(0.0, 1.0)
        st_rad = ctx.eval_val(ad["stereo_phase_deg"]) * (math.pi / 180.0)
        ph0_rad = ctx.eval_val(ad["lfo_phase_deg"]) * (math.pi / 180.0)

        if mode == "opto_ldr":
            rate_hz = ctx.eval_val(ad["rate_hz"]).clamp(0.3, 25.0)
            n_blk = (n_samps + _OPTO_BLK - 1) // _OPTO_BLK
            fs_blk = sr_f / float(_OPTO_BLK)
            dph_blk = (2.0 * math.pi) * rate_hz / fs_blk
            slew_max = _OPTO_SLEW_OHM_PER_S * (float(_OPTO_BLK) / sr_f)
            inten = torch.sqrt(depth.clamp(min=1e-12))
            r_tap = inten * _OPTO_POT_OHM
            r_rem = _OPTO_POT_OHM - r_tap
            wc_t = (2.0 * math.pi * _OPTO_LPF_HZ) / (2.0 * fs_blk)
            b_lp = wc_t / (1.0 + wc_t)
            a_lp = (1.0 - wc_t) / (1.0 + wc_t)
            wf_f = float(wf.detach().item())
            frac = torch.arange(_OPTO_BLK, dtype=torch.float32, device=dev) / float(_OPTO_BLK)

            outs_o: list[torch.Tensor] = []
            for ch in range(n_ch):
                ph_start = ph0_rad + (st_rad if ch == 1 else 0.0)
                k = torch.arange(n_blk, dtype=torch.float32, device=dev)
                lfo = torch.sin(ph_start + k * dph_blk)
                if wf_f < 0.25:
                    rect = torch.clamp(lfo - _OPTO_BIAS_TUBE, min=0.0)
                elif wf_f < 0.75:
                    rect = torch.clamp(lfo, min=0.0)
                else:
                    rect = torch.clamp(0.25 * (lfo + 1.0), min=0.0)
                r_tgt = _OPTO_LDR_ON_OHM / (rect + 1e-4) + _OPTO_LDR_ON_OHM
                r_cur = torch.full((), _OPTO_LDR_DARK_OHM, dtype=torch.float32, device=dev)
                g_prev = torch.ones((), dtype=torch.float32, device=dev)
                lp_x = torch.ones((), dtype=torch.float32, device=dev)
                lp_y = torch.ones((), dtype=torch.float32, device=dev)
                g_starts: list[torch.Tensor] = []
                g_ends: list[torch.Tensor] = []
                for bi in range(n_blk):
                    r_cur = torch.minimum(r_tgt[bi], r_cur + slew_max)
                    r_eff = r_rem + (r_tap * r_cur) / (r_tap + r_cur + 1e-9)
                    g_raw = _OPTO_MAKEUP_GAIN * r_eff / (r_eff + _OPTO_LOAD_OHM)
                    lp_y = b_lp * (g_raw + lp_x) + a_lp * lp_y
                    lp_x = g_raw
                    g_starts.append(g_prev)
                    g_ends.append(lp_y)
                    g_prev = lp_y
                gs = torch.stack(g_starts)
                ge = torch.stack(g_ends)
                g_env = (gs[:, None] + (ge - gs)[:, None] * frac[None, :]).reshape(-1)[:n_samps]
                outs_o.append(sig[:, ch, :] * g_env[None, :])
            ctx.set_out(node, torch.stack(outs_o, dim=1).to(sig.dtype))
            return

        if ext_lfo is not None:
            u = ext_lfo if ext_lfo.shape[1] == n_ch else ext_lfo.expand(-1, n_ch, -1)
            ctx.set_out(node, (sig * (1.0 - depth * u.clamp(0.0, 1.0))).to(sig.dtype))
            return

        rate_hz = ctx.eval_val(ad["rate_hz"]).clamp(0.05, 25.0)
        t = torch.arange(n_samps, dtype=torch.float32, device=dev) / sr_f
        outs: list[torch.Tensor] = []
        for ch in range(n_ch):
            ph = (2.0 * math.pi) * rate_hz * t + ph0_rad + (st_rad if ch == 1 else 0.0)
            u = eval_lfo_wave_torch(ph, "morph", waveform=wf)
            outs.append(sig[:, ch, :] * (1.0 - depth * u)[None, :])
        ctx.set_out(node, torch.stack(outs, dim=1).to(sig.dtype))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ext_tup = ctx.get_vars(node.inputs[1]) if len(node.inputs) > 1 else None
        ad = node.attr_dict()
        nid = node.id
        mode = str(ad.get("mode", "linear"))
        ol, or_ = f"trm_{nid}_l", f"trm_{nid}_r"

        rate_e = ctx.eel(ad["rate_hz"])
        dep_e = ctx.eel(ad["depth"])
        wf_e = ctx.eel(ad["waveform"])
        st_e = ctx.eel(ad["stereo_phase_deg"])
        ph0_e = ctx.eel(ad["lfo_phase_deg"])

        if mode == "opto_ldr":
            w_lpf = 2.0 * math.pi * _OPTO_LPF_HZ
            ctx.init_clr.append(
                f"{nid}_ph = ({ph0_e}) / 360.0; {nid}_cnt = 0; "
                f"{nid}_ol.opto_ldr_clr({_OPTO_LDR_DARK_OHM:.1f}); "
                f"{nid}_or.opto_ldr_clr({_OPTO_LDR_DARK_OHM:.1f});"
            )
            ctx.update_lines.extend(
                [
                    f"  {nid}_rate = max(0.3, min(25.0, {rate_e}));",
                    f"  {nid}_fsb = sr_s / {_OPTO_BLK}.0;",
                    f"  {nid}_dph = {nid}_rate / {nid}_fsb;",
                    f"  {nid}_slew = {_OPTO_SLEW_OHM_PER_S:.1f} * ({_OPTO_BLK}.0 / sr_s);",
                    f"  {nid}_int = sqrt(max(0.0, min(1.0, {dep_e})));",
                    f"  {nid}_rtap = {nid}_int * {_OPTO_POT_OHM:.1f}; {nid}_rrem = {_OPTO_POT_OHM:.1f} - {nid}_rtap;",
                    f"  {nid}_wf = max(0.0, min(1.0, {wf_e}));",
                    f"  {nid}_st = ({st_e}) / 360.0;",
                    f"  {nid}_wct = {w_lpf:.12f} / (2.0 * {nid}_fsb);",
                    f"  {nid}_blp = {nid}_wct / (1.0 + {nid}_wct); {nid}_alp = (1.0 - {nid}_wct) / (1.0 + {nid}_wct);",
                ]
            )
            step_args = (
                f"{nid}_wf, {nid}_rtap, {nid}_rrem, {_OPTO_LDR_ON_OHM:.1f}, {_OPTO_LOAD_OHM:.1f}, "
                f"{_OPTO_MAKEUP_GAIN:.6f}, {nid}_slew, {nid}_blp, {nid}_alp, {_OPTO_BLK}.0"
            )
            ctx.sample_lines.extend(
                [
                    f"  {nid}_cnt <= 0 ? (",
                    f"    {nid}_ol.opto_ldr_step(sin(2.0 * $pi * {nid}_ph), {step_args});",
                    f"    {nid}_or.opto_ldr_step(sin(2.0 * $pi * ({nid}_ph + {nid}_st)), {step_args});",
                    f"    {nid}_ph += {nid}_dph; {nid}_ph >= 1.0 ? {nid}_ph -= 1.0;",
                    f"    {nid}_cnt = {_OPTO_BLK};",
                    "  );",
                    f"  {ol} = {il} * {nid}_ol.g; {or_} = {ir} * {nid}_or.g;",
                    f"  {nid}_ol.g += {nid}_ol.dg; {nid}_or.g += {nid}_or.dg; {nid}_cnt -= 1;",
                ]
            )
            ctx.set_vars(node, (ol, or_))
            return

        if ext_tup is not None:
            ul = ext_tup[0]
            ur = ext_tup[1] if len(ext_tup) > 1 else ul
            ctx.update_lines.append(f"  {nid}_dep = max(0.0, min(1.0, {dep_e}));")
            ctx.sample_lines.append(
                f"  {ol} = {il} * (1.0 - {nid}_dep * {ul}); {or_} = {ir} * (1.0 - {nid}_dep * {ur});"
            )
            ctx.set_vars(node, (ol, or_))
            return

        ctx.init_clr.append(f"{nid}_ph = ({ph0_e}) / 360.0;")
        ctx.update_lines.extend(
            [
                f"  {nid}_dph = max(0.05, min(25.0, {rate_e})) / sr_s;",
                f"  {nid}_dep = max(0.0, min(1.0, {dep_e}));",
                f"  {nid}_wf = max(0.0, min(1.0, {wf_e}));",
                f"  {nid}_w0 = max(0.0, min(1.0, 1.0 - 2.0 * {nid}_wf));",
                f"  {nid}_w1 = max(0.0, min(1.0, 1.0 - abs(2.0 * {nid}_wf - 1.0)));",
                f"  {nid}_w2 = max(0.0, min(1.0, 2.0 * {nid}_wf - 1.0));",
                f"  {nid}_st = ({st_e}) / 360.0;",
            ]
        )
        inv_t = f"{_INV_TANH_4P5:.12f}"
        for suf, xin, xout, ph_expr in (
            ("l", il, ol, f"{nid}_ph"),
            ("r", ir, or_, f"({nid}_ph + {nid}_st)"),
        ):
            u = f"{nid}_u{suf}"
            ctx.sample_lines.extend(
                [
                    f"  {u} = {nid}_w0 * lfo_sin({ph_expr}) + {nid}_w1 * lfo_tri({ph_expr}, 0.5, 2.0, 2.0) + {nid}_w2 * lfo_soft_sq({ph_expr}, {inv_t});",
                    f"  {xout} = {xin} * (1.0 - {nid}_dep * {u});",
                ]
            )
        ctx.sample_lines.append(f"  {nid}_ph += {nid}_dph; {nid}_ph >= 1.0 ? {nid}_ph -= 1.0;")
        ctx.set_vars(node, (ol, or_))


class TremoloBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `LfoTremolo`."""

    def lfo_tremolo(
        self,
        x: Signal,
        rate_hz: Val | float,
        *,
        depth: Val | float = 0.6,
        waveform: Val | float = 0.0,
        stereo_phase_deg: Val | float = 0.0,
        lfo_phase_deg: Val | float = 0.0,
        mode: str = "linear",
        lfo: Signal | None = None,
        name: str | None = None,
    ) -> Signal:
        """LFO amplitude tremolo / stereo autopan (`pdc=0`)."""
        if x.channels != "stereo":
            raise ValueError(f"lfo_tremolo expects stereo signal, got {x.channels}")
        if mode not in ("linear", "opto_ldr"):
            raise ValueError(f"lfo_tremolo mode must be 'linear' or 'opto_ldr', got {mode!r}")
        inputs: tuple[Signal, ...] = (x,) if lfo is None else (x, lfo)
        return self._add(
            "LfoTremolo",
            inputs,
            (("stereo", x.pdc, name or ""),),
            {
                "rate_hz": _as_val(rate_hz),
                "depth": _as_val(depth),
                "waveform": _as_val(waveform),
                "stereo_phase_deg": _as_val(stereo_phase_deg),
                "lfo_phase_deg": _as_val(lfo_phase_deg),
                "mode": mode,
            },
            name=name,
        )[0]
