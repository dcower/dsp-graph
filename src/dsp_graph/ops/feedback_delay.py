"""Filtered stereo/mono feedback delay op (`FeedbackDelay`) with optional cross-feedback."""

from __future__ import annotations

import math
from typing import Any

import torch

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val, is_static_val
from dsp_graph.core.registry import register_op
from dsp_graph.kernels.freqz import analog_biquad_freqz, next_fft_size
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.filters_lti import _cache_ctx, _eval_lti_standalone

_LOOP_COEFF_KEYS: tuple[str, ...] = ("bs2", "bs1", "bs0", "as2", "as1", "as0")


def _has_loop_filter(ad: dict[str, Any]) -> bool:
    return bool(ad.get("has_loop_filter", False))


def _is_zero_cross_fb(ad: dict[str, Any]) -> bool:
    c = ad.get("cross_fb", 0.0)
    return isinstance(c, (int, float)) and abs(float(c)) < 1e-12


def _delay_line_tf(
    d_expr: Any,
    w: torch.Tensor,
    sr_f: float,
    max_s: float,
    interp: str,
    ctx: TorchLowerContext,
) -> torch.Tensor:
    """Complex frequency response of a causal fractional delay line (`d >= 1.0`)."""
    ds = (ctx.eval_val(d_expr, sr=sr_f) * (sr_f * 0.001)).clamp(1.0, max_s)
    if interp == "linear":
        d0 = torch.floor(ds).detach()
        fr = ds - d0
        ph = -w * d0
        return torch.complex(torch.cos(ph), torch.sin(ph)) * (
            (1.0 - fr) + fr * torch.complex(torch.cos(-w), torch.sin(-w))
        )
    return torch.complex(torch.cos(-w * ds), torch.sin(-w * ds))


def _loop_filter_tf(
    ad: dict[str, Any], sr_f: float, n_fft: int, ctx: TorchLowerContext
) -> torch.Tensor | None:
    if not _has_loop_filter(ad):
        return None
    bs2, bs1, bs0, as2, as1, as0 = (ctx.eval_val(ad[k], sr=sr_f) for k in _LOOP_COEFF_KEYS)
    return analog_biquad_freqz(bs2, bs1, bs0, as2, as1, as0, sr_f, n_fft, ctx.device)


@register_op("FeedbackDelay")
class FeedbackDelayOp(BaseOpHandler):
    """Stereo or mono fractional feedback delay with loop biquad filter and cross-feedback.

    In PyTorch, evaluates the exact O(N log N) closed-form transfer function (including the
    exact 2x2 stereo cross-feedback matrix inverse when ``cross_fb != 0``), remaining
    fully differentiable with respect to delay time, feedback, cross-feedback, and loop
    filter parameters on CPU, CUDA, and Apple MPS.
    """

    supports_batched_params = False

    def is_lti_chainable(self, node: DspNode) -> bool:
        return _is_zero_cross_fb(node.attr_dict())

    def is_static_lti(self, node: DspNode) -> bool:
        ad = node.attr_dict()
        if not _is_zero_cross_fb(ad):
            return False
        keys = ["delay_ms", "fb"]
        if "delay_r_ms" in ad:
            keys.append("delay_r_ms")
        if _has_loop_filter(ad):
            keys.extend(_LOOP_COEFF_KEYS)
        return all(is_static_val(ad[k]) for k in keys)

    def extra_fft_tail(self, node: DspNode, ctx: TorchLowerContext) -> int:
        ad = node.attr_dict()
        sr_f = float(ctx.sr if ctx.sr_override is None else ctx.sr_override)
        dl_v = float(ctx.eval_val(ad["delay_ms"], sr=sr_f).detach().item())
        dr_v = (
            float(ctx.eval_val(ad["delay_r_ms"], sr=sr_f).detach().item())
            if "delay_r_ms" in ad
            else dl_v
        )
        fb_v = min(0.995, max(0.0, float(ctx.eval_val(ad["fb"], sr=sr_f).detach().item())))
        max_d_s = max(dl_v, dr_v) * 0.001
        if fb_v > 0.01:
            n_echoes = math.ceil(math.log(1e-4) / math.log(max(fb_v, 0.05))) + 1
            max_tail = 8.0 if fb_v > 0.90 else 4.0
            tail_s = min(max_tail, max(0.05, max_d_s * n_echoes))
        else:
            tail_s = min(4.0, max_d_s + 0.05)
        return math.ceil(tail_s * sr_f)

    def torch_freqz(
        self, node: DspNode, n_fft: int, ctx: TorchLowerContext, *, sr_override: float | None = None
    ) -> torch.Tensor:
        use_cache, sr_f, ck = _cache_ctx(node, n_fft, ctx, sr_override)
        use_cache = use_cache and self.is_static_lti(node)
        if use_cache and ck in ctx.static_h_cache:
            return ctx.static_h_cache[ck]
        ad = node.attr_dict()
        fb_cap = 0.999 if _has_loop_filter(ad) else 0.995
        fb = ctx.eval_val(ad["fb"], sr=sr_f).clamp(0.0, fb_cap)
        interp = str(ad.get("interp", "linear"))
        max_s = float(max(2, int(ad["max_samples"]) - 2))
        filt_first = bool(ad.get("filter_first_tap", True))
        w = (2.0 * math.pi / n_fft) * torch.arange(
            n_fft // 2 + 1, dtype=torch.float32, device=ctx.device
        )
        h_loop = _loop_filter_tf(ad, sr_f, n_fft, ctx)

        def _ch_tf(d_expr: Any) -> torch.Tensor:
            z_d = _delay_line_tf(d_expr, w, sr_f, max_s, interp, ctx)
            a_tf = z_d if h_loop is None else z_d * h_loop
            num = a_tf if filt_first else z_d
            return num / (1.0 - fb * a_tf + 1e-12)

        d_r = ad.get("delay_r_ms")
        H = (
            _ch_tf(ad["delay_ms"])
            if d_r is None
            else torch.stack([_ch_tf(ad["delay_ms"]), _ch_tf(d_r)], dim=0)
        )
        if use_cache:
            ctx.static_h_cache[ck] = H
        return H

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ad = node.attr_dict()
        if _is_zero_cross_fb(ad) or node.inputs[0].channels == "mono":
            _eval_lti_standalone(self, node, ctx)
            return

        sig = ctx.get_sig(node.inputs[0])
        sr_f = float(ctx.sr if ctx.sr_override is None else ctx.sr_override)
        tail = self.extra_fft_tail(node, ctx)
        n_fft = max(ctx.n_fft, next_fft_size(ctx.n_samples, pad=tail))
        fb_cap = 0.999 if _has_loop_filter(ad) else 0.995
        fb = ctx.eval_val(ad["fb"], sr=sr_f).clamp(0.0, fb_cap)
        cross = ctx.eval_val(ad.get("cross_fb", 0.0), sr=sr_f).clamp(0.0, 1.0)
        interp = str(ad.get("interp", "linear"))
        max_s = float(max(2, int(ad["max_samples"]) - 2))
        filt_first = bool(ad.get("filter_first_tap", True))
        w = (2.0 * math.pi / n_fft) * torch.arange(
            n_fft // 2 + 1, dtype=torch.float32, device=ctx.device
        )
        h_loop = _loop_filter_tf(ad, sr_f, n_fft, ctx)
        z_l = _delay_line_tf(ad["delay_ms"], w, sr_f, max_s, interp, ctx)
        z_r = (
            _delay_line_tf(ad["delay_r_ms"], w, sr_f, max_s, interp, ctx)
            if "delay_r_ms" in ad
            else z_l
        )
        a_l = z_l if h_loop is None else z_l * h_loop
        a_r = z_r if h_loop is None else z_r * h_loop

        same_fb = fb * (1.0 - cross)
        x_fb = fb * cross
        m11 = 1.0 - same_fb * a_l
        m22 = 1.0 - same_fb * a_r
        det = m11 * m22 - (x_fb * x_fb) * (a_l * a_r) + 1e-12

        X = torch.fft.rfft(sig, n=n_fft, dim=-1)
        xl, xr = X[:, 0], X[:, 1]
        ul = (m22 * xl + (x_fb * a_r) * xr) / det
        ur = ((x_fb * a_l) * xl + m11 * xr) / det
        yl = (a_l if filt_first else z_l) * ul
        yr = (a_r if filt_first else z_r) * ur
        Y = torch.stack([yl, yr], dim=1)
        ctx.set_out(node, torch.fft.irfft(Y, n=n_fft, dim=-1)[..., : ctx.n_samples])

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid, ad = node.id, node.attr_dict()
        in_tup = ctx.get_vars(node.inputs[0])
        is_mono = len(in_tup) == 1
        max_s = int(ad["max_samples"])
        has_flt = _has_loop_filter(ad)
        filt_first = bool(ad.get("filter_first_tap", True))
        fb_cap_s = "0.999" if has_flt else "0.995"
        dl_e = ctx.eel(ad["delay_ms"])
        fb_e = ctx.eel(ad["fb"])

        if is_mono:
            ring_sz = 1 << max(3, (max_s - 1).bit_length())
            ring = ctx.mem.alloc_mono_ring(f"fbd_{nid}", ring_sz)
            rn, rmask, ms_lim = ring.name, ring.mask, fmt_num(float(ring.size - 2))
            if has_flt:
                c_args = ", ".join(ctx.eel(ad[k]) for k in _LOOP_COEFF_KEYS)
                ctx.init_clr.append(f"{nid}_bm.bq_clr();")
                ctx.update_lines.append(f"  {nid}_bm.bq_set_analog({c_args}, sr_s);")
            ctx.update_lines.extend(
                [
                    f"  {nid}_fb = max(0.0, min({fb_cap_s}, {fb_e}));",
                    f"  {nid}_ds = max(1.0, min({ms_lim}, {dl_e} * sr_s * 0.001));",
                    f"  {nid}_d0 = floor({nid}_ds); {nid}_df = {nid}_ds - {nid}_d0;",
                ]
            )
            ov = f"fbdo_{nid}"
            ctx.sample_lines.extend(
                [
                    f"  {nid}_r0 = ({rn}_i - {nid}_d0) & {rmask}; {nid}_r1 = ({rn}_i - {nid}_d0 - 1) & {rmask};",
                    f"  {nid}_raw = {rn}_l[{nid}_r0] * (1.0 - {nid}_df) + {rn}_l[{nid}_r1] * {nid}_df;",
                ]
            )
            if has_flt:
                ctx.sample_lines.extend(
                    [
                        f"  {nid}_flt = {nid}_bm.bq_proc({nid}_raw);",
                        f"  {rn}_l[{rn}_i] = {in_tup[0]} + {nid}_fb * {nid}_flt;",
                        f"  {ov} = {nid}_flt;" if filt_first else f"  {ov} = {nid}_raw;",
                    ]
                )
            else:
                ctx.sample_lines.extend(
                    [
                        f"  {rn}_l[{rn}_i] = {in_tup[0]} + {nid}_fb * {nid}_raw;",
                        f"  {ov} = {nid}_raw;",
                    ]
                )
            ctx.sample_lines.append(f"  {rn}_i = ({rn}_i + 1) & {rmask};")
            ctx.set_vars(node, (ov,))
            return

        il, ir = in_tup
        ring = ctx.mem.alloc_stereo_ring(f"fbd_{nid}", max(8, max_s - 1))
        rn, rmask, ms_lim = ring.name, ring.mask, fmt_num(float(ring.size - 2))
        dr_e = ctx.eel(ad["delay_r_ms"]) if "delay_r_ms" in ad else dl_e
        has_cross = not _is_zero_cross_fb(ad)
        cross_e = ctx.eel(ad.get("cross_fb", 0.0)) if has_cross else "0.0"

        if has_flt:
            c_args = ", ".join(ctx.eel(ad[k]) for k in _LOOP_COEFF_KEYS)
            ctx.init_clr.append(f"{nid}_bl.bq_clr(); {nid}_br.bq_clr();")
            ctx.update_lines.append(
                f"  {nid}_bl.bq_set_analog({c_args}, sr_s); {nid}_br.bq_set_analog({c_args}, sr_s);"
            )
        ctx.update_lines.extend(
            [
                f"  {nid}_fb = max(0.0, min({fb_cap_s}, {fb_e}));",
                f"  {nid}_dsl = max(1.0, min({ms_lim}, {dl_e} * sr_s * 0.001));",
                f"  {nid}_d0l = floor({nid}_dsl); {nid}_dfl = {nid}_dsl - {nid}_d0l;",
                f"  {nid}_dsr = max(1.0, min({ms_lim}, {dr_e} * sr_s * 0.001));",
                f"  {nid}_d0r = floor({nid}_dsr); {nid}_dfr = {nid}_dsr - {nid}_d0r;",
            ]
        )
        if has_cross:
            ctx.update_lines.append(f"  {nid}_xfb = max(0.0, min(1.0, {cross_e}));")

        ol, or_ = f"fbdo_{nid}_l", f"fbdo_{nid}_r"
        # Inlined linear ring-buffer read avoids per-sample EEL2 call overhead on lightweight delays.
        ctx.sample_lines.extend(
            [
                f"  {nid}_r0l = ({rn}_i - {nid}_d0l) & {rmask}; {nid}_r1l = ({rn}_i - {nid}_d0l - 1) & {rmask};",
                f"  {nid}_r0r = ({rn}_i - {nid}_d0r) & {rmask}; {nid}_r1r = ({rn}_i - {nid}_d0r - 1) & {rmask};",
                f"  {nid}_rawl = {rn}_l[{nid}_r0l] * (1.0 - {nid}_dfl) + {rn}_l[{nid}_r1l] * {nid}_dfl;",
                f"  {nid}_rawr = {rn}_r[{nid}_r0r] * (1.0 - {nid}_dfr) + {rn}_r[{nid}_r1r] * {nid}_dfr;",
            ]
        )
        if has_flt:
            ctx.sample_lines.append(
                f"  {nid}_fltl = {nid}_bl.bq_proc({nid}_rawl); {nid}_fltr = {nid}_br.bq_proc({nid}_rawr);"
            )
            fl_var, fr_var = f"{nid}_fltl", f"{nid}_fltr"
        else:
            fl_var, fr_var = f"{nid}_rawl", f"{nid}_rawr"

        if has_cross:
            ctx.sample_lines.extend(
                [
                    f"  {rn}_l[{rn}_i] = {il} + {nid}_fb * ((1.0 - {nid}_xfb) * {fl_var} + {nid}_xfb * {fr_var});",
                    f"  {rn}_r[{rn}_i] = {ir} + {nid}_fb * ((1.0 - {nid}_xfb) * {fr_var} + {nid}_xfb * {fl_var});",
                ]
            )
        else:
            ctx.sample_lines.append(
                f"  {rn}_l[{rn}_i] = {il} + {nid}_fb * {fl_var}; {rn}_r[{rn}_i] = {ir} + {nid}_fb * {fr_var};"
            )
        ctx.sample_lines.append(f"  {rn}_i = ({rn}_i + 1) & {rmask};")
        if has_flt and filt_first:
            ctx.sample_lines.append(f"  {ol} = {nid}_fltl; {or_} = {nid}_fltr;")
        else:
            ctx.sample_lines.append(f"  {ol} = {nid}_rawl; {or_} = {nid}_rawr;")
        ctx.set_vars(node, (ol, or_))


class FeedbackDelayBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `FeedbackDelay`."""

    def feedback_delay(
        self,
        x: Signal,
        delay_ms: Val | float,
        *,
        delay_r_ms: Val | float | None = None,
        fb: Val | float = 0.0,
        cross_fb: Val | float = 0.0,
        loop_bs: tuple[Val | float, Val | float, Val | float] | None = None,
        loop_as: tuple[Val | float, Val | float, Val | float] | None = None,
        loop_hpf_hz: Val | float | None = None,
        loop_lpf_hz: Val | float | None = None,
        loop_shelf_ratio: Val | float = 0.0,
        filter_first_tap: bool = True,
        max_samples: int = 131072,
        interp: str = "linear",
        name: str | None = None,
    ) -> Signal:
        """Filtered stereo or mono fractional feedback delay with optional cross-feedback."""
        if interp not in ("linear", "exact"):
            raise ValueError(f"Unknown FeedbackDelay interp {interp!r}")
        if (loop_bs is None) != (loop_as is None):
            raise ValueError("loop_bs and loop_as must either both be provided or both be None")
        if loop_bs is not None and (loop_hpf_hz is not None or loop_lpf_hz is not None):
            raise ValueError("Specify either (loop_bs, loop_as) or (loop_hpf_hz / loop_lpf_hz)")

        attrs: dict[str, Any] = {
            "delay_ms": _as_val(delay_ms),
            "fb": _as_val(fb),
            "cross_fb": _as_val(cross_fb),
            "filter_first_tap": bool(filter_first_tap),
            "max_samples": int(max_samples),
            "interp": interp,
            "has_loop_filter": False,
        }
        if delay_r_ms is not None:
            attrs["delay_r_ms"] = _as_val(delay_r_ms)

        if loop_bs is not None and loop_as is not None:
            attrs["has_loop_filter"] = True
            for k, v in zip(_LOOP_COEFF_KEYS, (*loop_bs, *loop_as), strict=True):
                attrs[k] = _as_val(v)
        elif loop_hpf_hz is not None or loop_lpf_hz is not None:
            attrs["has_loop_filter"] = True
            two_pi = 2.0 * math.pi
            w_hp = (_as_val(loop_hpf_hz) * two_pi) if loop_hpf_hz is not None else None
            w_lp = (_as_val(loop_lpf_hz) * two_pi) if loop_lpf_hz is not None else None
            alpha = _as_val(loop_shelf_ratio)
            if w_hp is not None and w_lp is not None:
                # H(s) = [s / (s + w_hp)] * [(alpha*s + w_lp) / (s + w_lp)]
                bs2, bs1, bs0 = alpha, w_lp, _as_val(0.0)
                as2, as1, as0 = _as_val(1.0), w_hp + w_lp, w_hp * w_lp
            elif w_hp is not None:
                # H(s) = s / (s + w_hp)
                bs2, bs1, bs0 = _as_val(0.0), _as_val(1.0), _as_val(0.0)
                as2, as1, as0 = _as_val(0.0), _as_val(1.0), w_hp
            elif w_lp is not None:
                # H(s) = (alpha*s + w_lp) / (s + w_lp)
                bs2, bs1, bs0 = _as_val(0.0), alpha, w_lp
                as2, as1, as0 = _as_val(0.0), _as_val(1.0), w_lp
            else:
                raise ValueError("loop filter requires loop_hpf_hz or loop_lpf_hz")
            for k, v in zip(_LOOP_COEFF_KEYS, (bs2, bs1, bs0, as2, as1, as0), strict=True):
                attrs[k] = _as_val(v)

        return self._add(
            "FeedbackDelay", (x,), ((x.channels, x.pdc, name or ""),), attrs, name=name
        )[0]
