"""Oversampled DAG subgraph op handler (per-channel and stereo-coupled `ms_pair`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val
from dsp_graph.core.registry import get_op_handler, register_op
from dsp_graph.kernels.freqz import get_fft_trigs, next_fft_size
from dsp_graph.kernels.shapers import (
    apply_os2x,
    downsample_fir,
    get_kaiser_os_filter,
    upsample_fir,
)
from dsp_graph.ops._oversample_jsfx import emit_oversample_ms_pair, emit_oversample_per_channel
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

_LTI_SUB_OPS = frozenset(
    {"LR4Split", "SVF", "DCBlock", "AnalogBiquad", "DynamicBiasTube", "TriodeStage"}
)


@register_op("Oversample")
class OversampleHandler(BaseOpHandler):
    """HIIR 2x/4x (or dynamically switched) oversampled subgraph wrapper."""

    def has_dynamic_pdc(self, node: DspNode) -> bool:
        return str(node.attr("mode_kind", "fixed")) != "fixed"

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        factor = int(ad["factor"])
        mode_kind = str(ad.get("mode_kind", "fixed"))
        mode_expr = ad.get("mode_expr")
        sub_nodes: Sequence[DspNode] = ad["sub_nodes"]
        sub_out: Signal = ad["sub_output"]
        sr_f = float(ctx.sr)
        dev = ctx.device

        eff_factor = factor
        if mode_kind == "2x_or_4x" and mode_expr is not None:
            eff_factor = (
                4 if float(ctx.eval_val(mode_expr).detach().reshape(-1)[0].item()) >= 0.5 else 2
            )
        elif mode_kind == "4x_or_1x" and mode_expr is not None:
            eff_factor = (
                1 if float(ctx.eval_val(mode_expr).detach().reshape(-1)[0].item()) >= 0.5 else 4
            )
        if not ctx.use_oversampling:
            eff_factor = 1
        elif ctx.max_os_factor is not None:
            mc = max(1, int(ctx.max_os_factor))
            eff_factor = 1 if mc < 2 else min(eff_factor, 2 if mc < 4 else 4)

        has_lti_sub = any(sn.op in _LTI_SUB_OPS for sn in sub_nodes)

        def _eval_sub(z, sr_os: float):
            n_fft_os = next_fft_size(z.shape[-1], 2048) if has_lti_sub else 0
            if n_fft_os > 0:
                get_fft_trigs(n_fft_os, dev)
            sub_ctx = ctx.spawn_sub_context(x_in=z, sr=sr_os, n_fft=n_fft_os)
            for sn in sub_nodes:
                get_op_handler(sn.op).lower_torch(sn, sub_ctx)
            return sub_ctx.get_sig(sub_out)

        if eff_factor == 1:
            out = _eval_sub(sig, sr_f)
        elif not has_lti_sub:

            def _sub_delta(z):
                return _eval_sub(z, sr_f * eff_factor) - z

            if eff_factor == 2:
                out = sig + apply_os2x(sig, _sub_delta)
            else:
                h2 = get_kaiser_os_filter(2, taps_per_phase=16, beta=9.0, device=dev)
                lead_s, n_s = sig.shape[:-1], sig.shape[-1]
                s_flat = int(math.prod(lead_s)) if lead_s else 1
                x2 = upsample_fir(sig.reshape(s_flat, 1, n_s), 2, h2)
                x4 = upsample_fir(x2, 2, h2).reshape(*lead_s, n_s * 4)
                d4 = _sub_delta(x4).reshape(s_flat, 1, n_s * 4)
                d2 = downsample_fir(d4, 2, h2)
                d1 = downsample_fir(d2, 2, h2).reshape(*lead_s, n_s)
                out = sig + d1
        else:
            h2 = get_kaiser_os_filter(2, taps_per_phase=16, beta=9.0, device=dev)
            lead_s, n_s = sig.shape[:-1], sig.shape[-1]
            s_flat = int(math.prod(lead_s)) if lead_s else 1
            x_up = upsample_fir(sig.reshape(s_flat, 1, n_s), 2, h2)
            if eff_factor == 4:
                x_up = upsample_fir(x_up, 2, h2)
            y_os = _eval_sub(x_up.reshape(*lead_s, n_s * eff_factor), sr_f * eff_factor)
            y_dn = y_os.reshape(s_flat, 1, n_s * eff_factor)
            if eff_factor == 4:
                y_dn = downsample_fir(y_dn, 2, h2)
            out = downsample_fir(y_dn, 2, h2).reshape(*lead_s, n_s)
        ctx.set_out(node, out)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ad = node.attr_dict()
        nid = node.id
        factor = int(ad["factor"])
        mode_kind = str(ad.get("mode_kind", "fixed"))
        mode_expr = ad.get("mode_expr")
        sub_nodes: Sequence[DspNode] = ad["sub_nodes"]
        sub_out: Signal = ad["sub_output"]
        ol, or_ = f"os_{nid}_l", f"os_{nid}_r"

        if mode_kind == "2x_or_4x":
            me = ctx.eel(mode_expr)
            ctx.update_lines.extend(
                [
                    f"  {nid}_is4x = ({me} >= 0.5) ? 1 : 0;",
                    f"  {nid}_is1x = 0;",
                    f"  {nid}_sr_os = {nid}_is4x ? (sr_s * 4.0) : (sr_s * 2.0);",
                    f"  pdc_delay = {nid}_is4x ? 5 : 4;",
                ]
            )
        elif mode_kind == "4x_or_1x":
            me = ctx.eel(mode_expr)
            ctx.update_lines.extend(
                [
                    f"  {nid}_is1x = ({me} >= 0.5) ? 1 : 0;",
                    f"  {nid}_is4x = !{nid}_is1x;",
                    f"  {nid}_sr_os = {nid}_is1x ? sr_s : (sr_s * 4.0);",
                    f"  pdc_delay = {nid}_is1x ? 0 : 5;",
                ]
            )
        else:
            ctx.update_lines.extend(
                [
                    f"  {nid}_is4x = {1 if factor == 4 else 0};",
                    f"  {nid}_is1x = 0;",
                    f"  {nid}_sr_os = sr_s * {fmt_num(float(factor))};",
                ]
            )

        if ad.get("ms_pair", False):
            emit_oversample_ms_pair(nid, il, ir, ol, or_, sub_nodes, sub_out, ctx)
        else:
            emit_oversample_per_channel(
                nid, il, ir, ol, or_, factor, mode_kind, sub_nodes, sub_out, ctx
            )
        ctx.set_vars(node, (ol, or_))


class OversampleBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `Oversample`."""

    def oversample(
        self,
        x: Signal,
        *,
        factor: int = 2,
        sub_fn: Any,
        mode_kind: str = "fixed",
        mode_expr: Val | None = None,
        ms_pair: bool = False,
        name: str | None = None,
    ) -> Signal:
        if x.channels not in ("stereo", "ms"):
            raise ValueError(f"oversample expects stereo or ms signal, got {x.channels}")
        if factor not in (2, 4):
            raise ValueError(f"oversample factor must be 2 or 4, got {factor}")
        if mode_kind not in ("fixed", "2x_or_4x", "4x_or_1x"):
            raise ValueError(f"Unknown oversample mode_kind {mode_kind!r}")
        if mode_kind != "fixed" and mode_expr is None:
            raise ValueError(f"oversample mode_kind={mode_kind!r} requires mode_expr")
        sub_b = self.spawn_sub_builder("os", desc=f"OS subgraph for {self.name}")
        sub_out = sub_fn(sub_b, sub_b.input(channels="ms" if ms_pair else x.channels, name="os_in"))
        add_pdc = 4 if (factor == 2 and mode_kind == "fixed") else 5
        attrs = {
            "factor": int(factor),
            "mode_kind": mode_kind,
            "mode_expr": mode_expr,
            "ms_pair": bool(ms_pair),
            "sub_nodes": tuple(sub_b._nodes),
            "sub_output": sub_out,
        }
        return self._add(
            "Oversample", (x,), ((x.channels, x.pdc + add_pdc, name or ""),), attrs, name=name
        )[0]
