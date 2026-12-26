"""Routing, M/S, delay-alignment, and parallel mixing ops (`13` ops + mixin)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val, p_const
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext
from dsp_graph.passes.pdc_align import emit_pdc_align


@register_op("Input")
class InputOp(BaseOpHandler):
    """Primary audio input node."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ctx.set_out(node, ctx.x_in)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        ctx.set_vars(node, ("in_l", "in_r"))
        ctx.sample_lines.append("  in_l = spl0; in_r = spl1;")
        if ctx.emit_mono_fastpath:
            ctx.mono_sample_lines.append("  in_l = spl0;")


@register_op("SidechainInput")
class SidechainInputOp(BaseOpHandler):
    """External stereo sidechain input node (default channels 2/3 -> spl2/spl3)."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ctx.set_out(node, ctx.key_in if ctx.key_in is not None else torch.zeros_like(ctx.x_in))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        c0, c1 = node.attr("ch_pair", (2, 3))
        nid = node.id
        ctx.set_vars(node, (f"sc_{nid}_l", f"sc_{nid}_r"))
        ctx.sample_lines.append(f"  sc_{nid}_l = spl{c0}; sc_{nid}_r = spl{c1};")


@register_op("Gain")
class GainOp(BaseOpHandler):
    """Static or parametric scalar / independent stereo L/R linear gain."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        g = ctx.eval_val(ad["gain"])
        if "gain_r" in ad:
            gr = ctx.eval_val(ad["gain_r"])
            if isinstance(g, torch.Tensor) and g.ndim == 3:
                g = g.squeeze(1)
            if isinstance(gr, torch.Tensor) and gr.ndim == 3:
                gr = gr.squeeze(1)
            ctx.set_out(node, torch.stack([sig[:, 0] * g, sig[:, 1] * gr], dim=1))
        else:
            ctx.set_out(node, sig * g)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        ad = node.attr_dict()
        in_tup = ctx.get_vars(node.inputs[0])
        g_e = ctx.eel(ad["gain"])
        if len(in_tup) == 1:
            ov = f"g_{nid}"
            ctx.sample_lines.append(f"  {ov} = {in_tup[0]} * {g_e};")
            ctx.set_vars(node, (ov,))
        else:
            il, ir = in_tup
            gr_e = ctx.eel(ad["gain_r"]) if "gain_r" in ad else g_e
            ol, or_ = f"g_{nid}_l", f"g_{nid}_r"
            ctx.sample_lines.append(f"  {ol} = {il} * {g_e}; {or_} = {ir} * {gr_e};")
            if ctx.emit_mono_fastpath:
                ctx.mono_sample_lines.append(f"  {ol} = {il} * {g_e};")
            ctx.set_vars(node, (ol, or_))


@register_op("MSMatrix")
class MSMatrixOp(BaseOpHandler):
    """Lossless Mid/Side encode (`to_ms`) and decode (`from_ms`) matrix."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        if node.attr("mode") == "to_ms":
            out = torch.stack([0.5 * (sig[:, 0] + sig[:, 1]), 0.5 * (sig[:, 0] - sig[:, 1])], dim=1)
        else:
            out = torch.stack([sig[:, 0] + sig[:, 1], sig[:, 0] - sig[:, 1]], dim=1)
        ctx.set_out(node, out)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        il, ir = ctx.get_vars(node.inputs[0])
        ol, or_ = f"ms_{nid}_a", f"ms_{nid}_b"
        if node.attr("mode") == "to_ms":
            ctx.sample_lines.append(f"  {ol} = 0.5 * ({il} + {ir}); {or_} = 0.5 * ({il} - {ir});")
        else:
            ctx.sample_lines.append(f"  {ol} = {il} + {ir}; {or_} = {il} - {ir};")
        ctx.set_vars(node, (ol, or_))


@register_op("SplitCh")
class SplitChOp(BaseOpHandler):
    """Split a stereo/MS signal into two mono channel signals."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ctx.set_out(node, sig[:, 0:1], port=0)
        ctx.set_out(node, sig[:, 1:2], port=1)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ctx.set_vars(node, (il,), port=0)
        ctx.set_vars(node, (ir,), port=1)


@register_op("MergeCh")
class MergeChOp(BaseOpHandler):
    """Merge two mono signals into a stereo or MS signal."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sa = ctx.get_sig(node.inputs[0])
        sb = ctx.get_sig(node.inputs[1])
        ctx.set_out(node, torch.cat([sa, sb], dim=1))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        va = ctx.get_vars(node.inputs[0])[0]
        vb = ctx.get_vars(node.inputs[1])[0]
        ctx.set_vars(node, (va, vb))


@register_op("DelaySamples")
class DelaySamplesOp(BaseOpHandler):
    """Integer-sample stereo delay ring advancing signal PDC."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ns = int(node.attr("n_samples", 0))
        if ns <= 0:
            ctx.set_out(node, sig)
        elif ns >= sig.shape[-1]:
            ctx.set_out(node, torch.zeros_like(sig))
        else:
            ctx.set_out(node, F.pad(sig[..., :-ns], (ns, 0)))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        il, ir = ctx.get_vars(node.inputs[0])
        ns = int(node.attr("n_samples", 0))
        if ns <= 0:
            ctx.set_vars(node, (il, ir))
            return
        ring = ctx.mem.alloc_stereo_ring(f"dly_{nid}", ns)
        rn, rsz, rmask = ring.name, ring.size, ring.mask
        ol, or_ = f"dl_{nid}_l", f"dl_{nid}_r"
        ctx.sample_lines.append(f"  {rn}_l[{rn}_i] = {il}; {rn}_r[{rn}_i] = {ir};")
        ctx.sample_lines.append(f"  {rn}_ri = ({rn}_i + {rsz} - {ns}) & {rmask};")
        ctx.sample_lines.append(f"  {ol} = {rn}_l[{rn}_ri]; {or_} = {rn}_r[{rn}_ri];")
        ctx.sample_lines.append(f"  {rn}_i = ({rn}_i + 1) & {rmask};")
        ctx.set_vars(node, (ol, or_))


@register_op("MonoMix")
class MonoMixOp(BaseOpHandler):
    """Collapse a stereo signal to dual-mono `(L+R)/2`."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        m = 0.5 * (sig[:, 0] + sig[:, 1])
        ctx.set_out(node, torch.stack([m, m], dim=1))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        il, ir = ctx.get_vars(node.inputs[0])
        om = f"mm_{nid}"
        ctx.sample_lines.append(f"  {om} = 0.5 * ({il} + {ir});")
        ctx.set_vars(node, (om, om))


@register_op("MonoBlend")
class MonoBlendOp(BaseOpHandler):
    """Blend stereo signal toward dual-mono by a scalar expr or control signal."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        if len(node.inputs) > 1:
            amt = ctx.get_sig(node.inputs[1])[:, 0]
        else:
            amt = ctx.eval_val(node.attr("amount"))
            if isinstance(amt, torch.Tensor) and amt.ndim == 3:
                amt = amt.squeeze(1)
        m = 0.5 * (sig[:, 0] + sig[:, 1])
        ctx.set_out(
            node,
            torch.stack(
                [sig[:, 0] + amt * (m - sig[:, 0]), sig[:, 1] + amt * (m - sig[:, 1])], dim=1
            ),
        )

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        il, ir = ctx.get_vars(node.inputs[0])
        amt_e = (
            ctx.get_vars(node.inputs[1])[0]
            if len(node.inputs) > 1
            else ctx.eel(node.attr("amount"))
        )
        om, ol, or_ = f"mb_{nid}_m", f"mb_{nid}_l", f"mb_{nid}_r"
        ctx.sample_lines.append(f"  {om} = 0.5 * ({il} + {ir});")
        ctx.sample_lines.append(
            f"  {ol} = {il} + {amt_e} * ({om} - {il}); {or_} = {ir} + {amt_e} * ({om} - {ir});"
        )
        ctx.set_vars(node, (ol, or_))


@register_op("Select")
class SelectOp(BaseOpHandler):
    """Static/slider-time branch selector choosing `sig_true` if `cond >= 0.5` else `sig_false`."""

    supports_batched_params = False

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        cond = ctx.eval_val(node.attr("cond"))
        st = ctx.get_sig(node.inputs[0])
        sf = ctx.get_sig(node.inputs[1])
        ctx.set_out(node, st if float(cond.detach().item()) >= 0.5 else sf)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        c_e = ctx.eel(node.attr("cond"))
        ttup = ctx.get_vars(node.inputs[0])
        ftup = ctx.get_vars(node.inputs[1])
        if len(ttup) == 1:
            ov = f"sel_{nid}"
            ctx.sample_lines.append(f"  {ov} = (({c_e}) >= 0.5) ? {ttup[0]} : {ftup[0]};")
            ctx.set_vars(node, (ov,))
        else:
            ol, or_ = f"sel_{nid}_l", f"sel_{nid}_r"
            ctx.sample_lines.append(
                f"  ({c_e}) >= 0.5 ? ({ol} = {ttup[0]}; {or_} = {ttup[1]};) : ({ol} = {ftup[0]}; {or_} = {ftup[1]};);"
            )
            ctx.set_vars(node, (ol, or_))


@register_op("Crossfade")
class CrossfadeOp(BaseOpHandler):
    """Linear crossfade `a + mix * (b - a)` driven by a control signal."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sa = ctx.get_sig(node.inputs[0])
        sb = ctx.get_sig(node.inputs[1])
        mx = ctx.get_sig(node.inputs[2])
        ctx.set_out(node, sa + mx * (sb - sa))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        atup = ctx.get_vars(node.inputs[0])
        btup = ctx.get_vars(node.inputs[1])
        mtup = ctx.get_vars(node.inputs[2])
        if len(atup) == 1:
            ov = f"cf_{nid}"
            ctx.sample_lines.append(f"  {ov} = {atup[0]} + {mtup[0]} * ({btup[0]} - {atup[0]});")
            ctx.set_vars(node, (ov,))
        else:
            ml, mr = (mtup[0], mtup[0]) if len(mtup) == 1 else mtup
            ol, or_ = f"cf_{nid}_l", f"cf_{nid}_r"
            ctx.sample_lines.append(
                f"  {ol} = {atup[0]} + {ml} * ({btup[0]} - {atup[0]}); {or_} = {atup[1]} + {mr} * ({btup[1]} - {atup[1]});"
            )
            ctx.set_vars(node, (ol, or_))


@register_op("ModGain")
class ModGainOp(BaseOpHandler):
    """Per-sample multiplicative gain modulation with automatic JSFX PDC branch alignment."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        g_sig = ctx.get_sig(node.inputs[1])
        ctx.set_out(node, sig * g_sig)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        s_ref, g_ref = node.inputs[0], node.inputs[1]
        tgt_pdc = max(s_ref.pdc, g_ref.pdc)
        stup = ctx.get_vars(s_ref)
        gtup = ctx.get_vars(g_ref)
        if len(stup) == 1:
            ov = f"mg_{nid}"
            ctx.sample_lines.append(f"  {ov} = {stup[0]} * {gtup[0]};")
            ctx.set_vars(node, (ov,))
        else:
            sl, sr = emit_pdc_align(ctx, s_ref, tgt_pdc, f"{nid}_s")
            gl, gr = (gtup[0], gtup[0]) if len(gtup) == 1 else gtup
            ol, or_ = f"mg_{nid}_l", f"mg_{nid}_r"
            ctx.sample_lines.append(f"  {ol} = {sl} * {gl}; {or_} = {sr} * {gr};")
            if ctx.emit_mono_fastpath and len(gtup) == 1 and s_ref.pdc == g_ref.pdc:
                ctx.mono_sample_lines.append(f"  {ol} = {sl} * {gl};")
            ctx.set_vars(node, (ol, or_))


@register_op("ParallelSum")
class ParallelSumOp(BaseOpHandler):
    """Weighted sum of N signals with automatic JSFX PDC alignment across branches."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        weights = node.attr("weights", ())
        acc = ctx.get_sig(node.inputs[0]) * ctx.eval_val(weights[0])
        for s_ref, w_expr in zip(node.inputs[1:], weights[1:], strict=True):
            acc = acc + ctx.get_sig(s_ref) * ctx.eval_val(w_expr)
        ctx.set_out(node, acc)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        tgt_pdc = max(s.pdc for s in node.inputs)
        weights = node.attr("weights", ())
        if node.outputs[0].channels in ("ctrl_mono", "mono"):
            m_terms: list[str] = []
            for s_ref, w_expr in zip(node.inputs, weights, strict=True):
                vt = ctx.get_vars(s_ref)
                m_terms.append(f"({ctx.eel(w_expr)}) * {vt[0]}")
            ov = f"ps_{nid}"
            ctx.sample_lines.append(f"  {ov} = {' + '.join(m_terms)};")
            ctx.set_vars(node, (ov,))
        else:
            l_terms: list[str] = []
            r_terms: list[str] = []
            for bi, (s_ref, w_expr) in enumerate(zip(node.inputs, weights, strict=True)):
                al, ar = emit_pdc_align(ctx, s_ref, tgt_pdc, f"{nid}_b{bi}")
                w_e = ctx.eel(w_expr)
                l_terms.append(f"({w_e}) * {al}")
                r_terms.append(f"({w_e}) * {ar}")
            ol, or_ = f"ps_{nid}_l", f"ps_{nid}_r"
            ctx.sample_lines.append(f"  {ol} = {' + '.join(l_terms)};")
            ctx.sample_lines.append(f"  {or_} = {' + '.join(r_terms)};")
            if ctx.emit_mono_fastpath:
                ctx.mono_sample_lines.append(f"  {ol} = {' + '.join(l_terms)};")
            ctx.set_vars(node, (ol, or_))


class RoutingBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` methods for routing, M/S, delay, crossfade, and parallel sums."""

    def input(self, channels: str = "stereo", name: str = "in") -> Signal:
        return self._add("Input", (), ((channels, 0, name),), {"channels": channels}, name=name)[0]

    def sidechain_input(self, ch_pair: tuple[int, int] = (2, 3), name: str = "sc_in") -> Signal:
        self.mark_sidechain()
        return self._add(
            "SidechainInput", (), (("stereo", 0, name),), {"ch_pair": ch_pair}, name=name
        )[0]

    def gain(
        self,
        x: Signal,
        gain_lin: Val | float,
        *,
        gain_r: Val | float | None = None,
        name: str | None = None,
    ) -> Signal:
        attrs: dict[str, Any] = {"gain": _as_val(gain_lin)}
        if gain_r is not None:
            attrs["gain_r"] = _as_val(gain_r)
        return self._add("Gain", (x,), ((x.channels, x.pdc, name or ""),), attrs, name=name)[0]

    def split_ch(self, x: Signal, *, name: str | None = None) -> tuple[Signal, Signal]:
        if x.channels not in ("stereo", "ms"):
            raise ValueError(f"split_ch expects stereo or ms input, got {x.channels}")
        nid = name or self._nid("split")
        s0, s1 = self._add(
            "SplitCh",
            (x,),
            (("mono", x.pdc, f"{nid}_0"), ("mono", x.pdc, f"{nid}_1")),
            {},
            name=nid,
        )
        return (s0, s1)

    def merge_ch(
        self, a: Signal, b: Signal, *, channels: str = "stereo", name: str | None = None
    ) -> Signal:
        if channels not in ("stereo", "ms"):
            raise ValueError(f"merge_ch target channels must be stereo or ms, got {channels}")
        return self._add(
            "MergeCh",
            (a, b),
            ((channels, max(a.pdc, b.pdc), name or ""),),
            {"channels": channels},
            name=name,
        )[0]

    def delay_samples(self, x: Signal, n_samples: int, *, name: str | None = None) -> Signal:
        ns = int(n_samples)
        if ns < 0:
            raise ValueError(f"delay_samples must be >= 0, got {ns}")
        return self._add(
            "DelaySamples",
            (x,),
            ((x.channels, x.pdc + ns, name or ""),),
            {"n_samples": ns},
            name=name,
        )[0]

    def mono_mix(self, x: Signal, *, name: str | None = None) -> Signal:
        if x.channels != "stereo":
            raise ValueError(f"mono_mix expects stereo input, got {x.channels}")
        return self._add("MonoMix", (x,), (("stereo", x.pdc, name or ""),), {}, name=name)[0]

    def mono_blend(
        self, x: Signal, amount: Val | float | Signal, *, name: str | None = None
    ) -> Signal:
        if x.channels != "stereo":
            raise ValueError(f"mono_blend expects stereo input, got {x.channels}")
        if isinstance(amount, Signal):
            return self._add(
                "MonoBlend",
                (x, amount),
                (("stereo", max(x.pdc, amount.pdc), name or ""),),
                {},
                name=name,
            )[0]
        return self._add(
            "MonoBlend",
            (x,),
            (("stereo", x.pdc, name or ""),),
            {"amount": _as_val(amount)},
            name=name,
        )[0]

    def select(
        self,
        cond_expr: Val | float,
        sig_true: Signal,
        sig_false: Signal,
        *,
        name: str | None = None,
    ) -> Signal:
        if sig_true.channels != sig_false.channels:
            raise ValueError(
                f"select channel mismatch: {sig_true.channels} vs {sig_false.channels}"
            )
        pdc_out = max(sig_true.pdc, sig_false.pdc)
        return self._add(
            "Select",
            (sig_true, sig_false),
            ((sig_true.channels, pdc_out, name or ""),),
            {"cond": _as_val(cond_expr)},
            name=name,
        )[0]

    def crossfade(
        self, sig_a: Signal, sig_b: Signal, mix_sig: Signal, *, name: str | None = None
    ) -> Signal:
        pdc_out = max(sig_a.pdc, sig_b.pdc, mix_sig.pdc)
        return self._add(
            "Crossfade",
            (sig_a, sig_b, mix_sig),
            ((sig_a.channels, pdc_out, name or ""),),
            {},
            name=name,
        )[0]

    def to_ms(self, x: Signal, *, name: str | None = None) -> Signal:
        if x.channels != "stereo":
            raise ValueError(f"to_ms expects stereo input, got {x.channels}")
        return self._add(
            "MSMatrix", (x,), (("ms", x.pdc, name or ""),), {"mode": "to_ms"}, name=name
        )[0]

    def from_ms(self, x: Signal, *, name: str | None = None) -> Signal:
        if x.channels != "ms":
            raise ValueError(f"from_ms expects ms input, got {x.channels}")
        return self._add(
            "MSMatrix", (x,), (("stereo", x.pdc, name or ""),), {"mode": "from_ms"}, name=name
        )[0]

    def mod_gain(self, sig: Signal, gain_sig: Signal, *, name: str | None = None) -> Signal:
        return self._add(
            "ModGain",
            (sig, gain_sig),
            ((sig.channels, max(sig.pdc, gain_sig.pdc), name or ""),),
            name=name,
        )[0]

    def parallel_sum(
        self, sigs: Sequence[Signal], weights: Sequence[Val | float], *, name: str | None = None
    ) -> Signal:
        if len(sigs) != len(weights) or not sigs:
            raise ValueError("parallel_sum requires non-empty equal-length sigs and weights")
        pdc_out = max(s.pdc for s in sigs)
        return self._add(
            "ParallelSum",
            tuple(sigs),
            ((sigs[0].channels, pdc_out, name or ""),),
            {"weights": tuple(_as_val(w) for w in weights)},
            name=name,
        )[0]

    def wet_dry(
        self, dry: Signal, wet: Signal, mix: Val | float, *, name: str | None = None
    ) -> Signal:
        mix_v = _as_val(mix)
        return self.parallel_sum(
            (dry, wet), (p_const(1.0) - mix_v, mix_v), name=name or self._nid("wet_dry")
        )
