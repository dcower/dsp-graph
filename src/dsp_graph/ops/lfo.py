"""First-class differentiable LFO generator op (`Lfo`) and shared modulation helpers.

Produces a `[0, 1]` control signal (`mono` or `stereo`) usable as a composable
modulation input to `AllpassPhaser`, `ModDelay`, `LfoTremolo`, or `ModGain`.
Also provides `sample_ctrl_at_frames()` for differentiable COLA STFT frame sampling
so graph-level LFO composition stays fast in PyTorch and zero-overhead in JSFX.
"""

from __future__ import annotations

import math

import torch

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

_INV_TANH_4P5 = 1.0 / math.tanh(4.5)
_VALID_LFO_SHAPES = frozenset({"sin", "tri", "morph"})


def eval_lfo_wave_torch(
    ph_rad: torch.Tensor,
    shape: str,
    *,
    duty: torch.Tensor | float = 0.5,
    waveform: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Evaluate a `[0, 1]` LFO waveform at phase `ph_rad` (radians)."""
    if shape == "tri":
        cyc = torch.remainder(ph_rad / (2.0 * math.pi) + 0.25, 1.0)
        d = torch.as_tensor(duty, dtype=ph_rad.dtype, device=ph_rad.device).clamp(0.05, 0.95)
        return torch.where(cyc < d, cyc / d, (1.0 - cyc) / (1.0 - d))
    if shape == "morph":
        wf = torch.as_tensor(waveform, dtype=ph_rad.dtype, device=ph_rad.device).clamp(0.0, 1.0)
        s_ph = torch.sin(ph_rad)
        u_sin = 0.5 + 0.5 * s_ph
        cyc = torch.remainder(ph_rad / (2.0 * math.pi) + 0.25, 1.0)
        u_tri = 1.0 - 2.0 * torch.abs(cyc - 0.5)
        u_sq = 0.5 + 0.5 * torch.tanh(4.5 * s_ph) * _INV_TANH_4P5
        w0 = (1.0 - 2.0 * wf).clamp(0.0, 1.0)
        w1 = (1.0 - torch.abs(2.0 * wf - 1.0)).clamp(0.0, 1.0)
        w2 = (2.0 * wf - 1.0).clamp(0.0, 1.0)
        return w0 * u_sin + w1 * u_tri + w2 * u_sq
    return 0.5 + 0.5 * torch.sin(ph_rad)


def sample_ctrl_at_frames(ctrl: torch.Tensor, t_fr: torch.Tensor, sr_f: float) -> torch.Tensor:
    """Differentiably sample a `[B, C, T]` control signal at frame-center times `t_fr` `[nf]`.

    Uses clamped linear interpolation to preserve exact phase gradients with respect to
    upstream `Lfo` parameters (`rate_hz`, `init_phase_deg`, `stereo_phase_deg`, `duty`).
    Returns `[B, C, nf]`.
    """
    n_samps = int(ctrl.shape[-1])
    pos = (t_fr * sr_f).clamp(0.0, float(max(0, n_samps - 1)))
    idx0 = torch.floor(pos).to(torch.long)
    idx1 = (idx0 + 1).clamp(max=max(0, n_samps - 1))
    frac = (pos - idx0.to(pos.dtype)).view(1, 1, -1)
    c0 = ctrl.index_select(-1, idx0)
    c1 = ctrl.index_select(-1, idx1)
    return c0 + (c1 - c0) * frac


@register_op("Lfo")
class LfoOp(BaseOpHandler):
    """Differentiable sample-rate LFO control signal generator (`[0, 1]`, `pdc=0`)."""

    supports_batched_params = False

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ad = node.attr_dict()
        shape = str(ad.get("shape", "sin"))
        channels = str(ad.get("channels", "stereo"))
        n_ch = 2 if channels == "stereo" else 1
        sr_f = float(ctx.sr)
        dev = ctx.device
        n_samps = ctx.n_samples

        rate_hz = ctx.eval_val(ad["rate_hz"]).clamp(0.01, 25.0)
        duty = ctx.eval_val(ad.get("duty", 0.5)).clamp(0.05, 0.95)
        wf = ctx.eval_val(ad.get("waveform", 0.0)).clamp(0.0, 1.0)
        st_rad = ctx.eval_val(ad.get("stereo_phase_deg", 0.0)) * (math.pi / 180.0)
        ph0_rad = ctx.eval_val(ad.get("init_phase_deg", 0.0)) * (math.pi / 180.0)

        t = torch.arange(n_samps, dtype=torch.float32, device=dev) / sr_f
        ch_outs: list[torch.Tensor] = []
        for ch in range(n_ch):
            ph = (2.0 * math.pi) * rate_hz * t + ph0_rad + (st_rad if ch == 1 else 0.0)
            ch_outs.append(eval_lfo_wave_torch(ph, shape, duty=duty, waveform=wf))
        out = torch.stack(ch_outs, dim=0).unsqueeze(0).expand(ctx.batch_size, -1, -1)
        ctx.set_out(node, out)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid, ad = node.id, node.attr_dict()
        shape = str(ad.get("shape", "sin"))
        channels = str(ad.get("channels", "stereo"))
        is_mono = channels != "stereo"

        rate_e = ctx.eel(ad["rate_hz"])
        duty_e = ctx.eel(ad.get("duty", 0.5))
        wf_e = ctx.eel(ad.get("waveform", 0.0))
        st_e = ctx.eel(ad.get("stereo_phase_deg", 0.0))
        ph0_e = ctx.eel(ad.get("init_phase_deg", 0.0))

        ctx.init_clr.append(f"{nid}_ph = ({ph0_e}) / 360.0;")
        upd = [
            f"  {nid}_dph = max(0.01, min(25.0, {rate_e})) / sr_s;",
            f"  {nid}_st = ({st_e}) / 360.0;",
        ]
        if shape == "tri":
            upd.extend(
                [
                    f"  {nid}_du = max(0.05, min(0.95, {duty_e}));",
                    f"  {nid}_idu = 1.0 / {nid}_du; {nid}_idu1 = 1.0 / (1.0 - {nid}_du);",
                ]
            )
        elif shape == "morph":
            upd.extend(
                [
                    f"  {nid}_wf = max(0.0, min(1.0, {wf_e}));",
                    f"  {nid}_w0 = max(0.0, min(1.0, 1.0 - 2.0 * {nid}_wf));",
                    f"  {nid}_w1 = max(0.0, min(1.0, 1.0 - abs(2.0 * {nid}_wf - 1.0)));",
                    f"  {nid}_w2 = max(0.0, min(1.0, 2.0 * {nid}_wf - 1.0));",
                ]
            )
        ctx.update_lines.extend(upd)

        def _wave_expr(ph_var: str) -> str:
            if shape == "tri":
                return f"lfo_tri({ph_var}, {nid}_du, {nid}_idu, {nid}_idu1)"
            if shape == "morph":
                return (
                    f"({nid}_w0 * lfo_sin({ph_var}) + "
                    f"{nid}_w1 * lfo_tri({ph_var}, 0.5, 2.0, 2.0) + "
                    f"{nid}_w2 * lfo_soft_sq({ph_var}, {_INV_TANH_4P5:.12f}))"
                )
            return f"lfo_sin({ph_var})"

        if is_mono:
            ov = f"lfo_{nid}"
            ctx.sample_lines.extend(
                [
                    f"  {ov} = {_wave_expr(f'{nid}_ph')};",
                    f"  {nid}_ph += {nid}_dph; {nid}_ph >= 1.0 ? {nid}_ph -= 1.0;",
                ]
            )
            ctx.set_vars(node, (ov,))
            return

        ol, or_ = f"lfo_{nid}_l", f"lfo_{nid}_r"
        ctx.sample_lines.extend(
            [
                f"  {ol} = {_wave_expr(f'{nid}_ph')};",
                f"  {nid}_phr = {nid}_ph + {nid}_st; {nid}_phr -= floor({nid}_phr);",
                f"  {or_} = {_wave_expr(f'{nid}_phr')};",
                f"  {nid}_ph += {nid}_dph; {nid}_ph >= 1.0 ? {nid}_ph -= 1.0;",
            ]
        )
        ctx.set_vars(node, (ol, or_))


class LfoBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `Lfo`."""

    def lfo(
        self,
        rate_hz: Val | float,
        *,
        shape: str = "sin",
        duty: Val | float = 0.5,
        stereo_phase_deg: Val | float = 0.0,
        init_phase_deg: Val | float = 0.0,
        waveform: Val | float = 0.0,
        channels: str = "stereo",
        name: str | None = None,
    ) -> Signal:
        """Create a differentiable `[0, 1]` LFO control signal (`pdc=0`)."""
        if shape not in _VALID_LFO_SHAPES:
            raise ValueError(f"lfo shape must be one of {sorted(_VALID_LFO_SHAPES)}, got {shape!r}")
        if channels not in ("mono", "stereo"):
            raise ValueError(f"lfo channels must be 'mono' or 'stereo', got {channels!r}")
        return self._add(
            "Lfo",
            (),
            ((channels, 0, name or ""),),
            {
                "rate_hz": _as_val(rate_hz),
                "shape": shape,
                "duty": _as_val(duty),
                "stereo_phase_deg": _as_val(stereo_phase_deg),
                "init_phase_deg": _as_val(init_phase_deg),
                "waveform": _as_val(waveform),
                "channels": channels,
            },
            name=name,
        )[0]


__all__ = ["LfoBuilderMixin", "LfoOp", "eval_lfo_wave_torch", "sample_ctrl_at_frames"]
