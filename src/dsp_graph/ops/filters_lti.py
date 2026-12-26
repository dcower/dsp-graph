"""LTI filter ops (`SVF`, `DCBlock`) + `FilterLtiBuilderMixin`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val, eval_static_val, is_static_val
from dsp_graph.core.registry import register_op
from dsp_graph.kernels.freqz import (
    analog_biquad_freqz,
    cytomic_ap2_freqz,
    cytomic_bp_freqz,
    cytomic_hp2_freqz,
    cytomic_lp2_freqz,
    cytomic_svf_freqz,
    fft_biquad_freqz,
    get_fft_trigs,
)
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

_VALID_SVF_MODES = frozenset({"lp2", "hp2", "bp", "ap2", "bell", "ls", "hs", "hp1"})
_BW_Q = math.sqrt(0.5)


def svf_node_freqz(
    mode: str,
    fc_t: torch.Tensor | float,
    q_t: torch.Tensor | float,
    gain_db_t: torch.Tensor | float,
    sr: float,
    n_fft: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute exact Cytomic SVF / 1-pole HPF frequency response for `rfft` evaluation."""
    q_f = float(q_t.item()) if isinstance(q_t, torch.Tensor) and not q_t.requires_grad else q_t
    if mode in ("lp2", "hp2", "ap2"):
        if isinstance(q_f, torch.Tensor):
            ch, sh = get_fft_trigs(n_fft, device)[4:]
            fc_v = torch.as_tensor(fc_t, dtype=torch.float32, device=device)
            g = torch.tan((math.pi / sr) * torch.clamp(fc_v.unsqueeze(-1), 15.0, 0.44 * sr))
            k = 1.0 / torch.clamp(q_f.unsqueeze(-1), min=0.1)
            m0, m1, m2 = (
                (0.0, 0.0, 1.0)
                if mode == "lp2"
                else ((1.0, -k, -1.0) if mode == "hp2" else (1.0, -2.0 * k, 0.0))
            )
            return cytomic_svf_freqz(g, k, m0, m1, m2, ch, sh)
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


def _eval_param(expr: Any, sr_f: float, ctx: TorchLowerContext) -> torch.Tensor | float:
    return eval_static_val(expr, sr_f) if is_static_val(expr) else ctx.eval_val(expr, sr=sr_f)


@register_op("SVF")
class SVFOp(BaseOpHandler):
    """Cytomic SVF, RBJ biquad, or 1-pole HPF node."""

    def is_lti_chainable(self, node: DspNode) -> bool:
        return True

    def is_static_lti(self, node: DspNode) -> bool:
        ad = node.attr_dict()
        byp = ad.get("bypass_when")
        return all(is_static_val(ad[k]) for k in ("fc_hz", "q", "gain_db")) and (
            byp is None or is_static_val(byp)
        )

    def should_bypass_lti(self, node: DspNode, ctx: TorchLowerContext) -> bool:
        byp_expr = node.attr("bypass_when")
        if byp_expr is None:
            return False
        sr_f = float(ctx.sr if ctx.sr_override is None else ctx.sr_override)
        byp = ctx.eval_val(byp_expr, sr=sr_f).detach()
        if byp.numel() > 1:
            return bool(torch.all(byp >= 0.5).item())
        return float(byp.item()) >= 0.5

    def torch_freqz(
        self, node: DspNode, n_fft: int, ctx: TorchLowerContext, *, sr_override: float | None = None
    ) -> torch.Tensor:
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
        byp_expr = ad.get("bypass_when")
        if byp_expr is not None:
            byp = ctx.eval_val(byp_expr, sr=sr_f)
            if byp.numel() > 1:
                H = torch.where(
                    byp.reshape(-1, 1, 1) >= 0.5,
                    torch.ones((), dtype=H.dtype, device=H.device),
                    H,
                )
            elif float(byp.detach().item()) >= 0.5:
                H = torch.ones_like(H)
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
                if ctx.emit_mono_fastpath:
                    ctx.mono_sample_lines.append(
                        f"  {ol} = {nid}_l.hp1_proc({in_tup[0]}, {nid}_a);"
                    )
                    ctx.sync_lr_lines.append(f"{nid}_r.x1 = {nid}_l.x1; {nid}_r.y1 = {nid}_l.y1;")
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
            if ctx.emit_mono_fastpath:
                ml = (
                    f"  {ol} = {nid}_byp ? {il} : {cl};"
                    if byp_expr is not None
                    else f"  {ol} = {cl};"
                )
                ctx.mono_sample_lines.append(ml)
                if clr == "bq_clr":
                    ctx.sync_lr_lines.append(f"{nid}_r.z1 = {nid}_l.z1; {nid}_r.z2 = {nid}_l.z2;")
                else:
                    ctx.sync_lr_lines.append(
                        f"{nid}_r.ic1eq = {nid}_l.ic1eq; {nid}_r.ic2eq = {nid}_l.ic2eq;"
                    )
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
    ) -> torch.Tensor:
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
                if ctx.emit_mono_fastpath:
                    ctx.mono_sample_lines.append(f"  {ol} = {nid}_l.dc_proc({il});")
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
                if ctx.emit_mono_fastpath:
                    ctx.mono_sample_lines.append(
                        f"  {ol} = {b_e} > 0.0001 ? ({il} + {b_e} * ({nid}_l.dc_proc({il}) - {il})) : {il};"
                    )
            if ctx.emit_mono_fastpath:
                ctx.sync_lr_lines.append(f"{nid}_r.x1 = {nid}_l.x1; {nid}_r.y1 = {nid}_l.y1;")
            ctx.set_vars(node, (ol, or_))


@register_op("AnalogBiquad")
class AnalogBiquadOp(BaseOpHandler):
    """Exact 1st/2nd-order continuous-time rational filter lowered via bilinear transform."""

    _COEFF_KEYS = ("bs2", "bs1", "bs0", "as2", "as1", "as0")

    def is_lti_chainable(self, node: DspNode) -> bool:
        return True

    def is_static_lti(self, node: DspNode) -> bool:
        ad = node.attr_dict()
        return all(is_static_val(ad[k]) for k in self._COEFF_KEYS)

    def torch_freqz(
        self, node: DspNode, n_fft: int, ctx: TorchLowerContext, *, sr_override: float | None = None
    ) -> torch.Tensor:
        use_cache, sr_f, ck = _cache_ctx(node, n_fft, ctx, sr_override)
        use_cache = use_cache and self.is_static_lti(node)
        if use_cache and ck in ctx.static_h_cache:
            return ctx.static_h_cache[ck]
        ad = node.attr_dict()
        bs2, bs1, bs0, as2, as1, as0 = (_eval_param(ad[k], sr_f, ctx) for k in self._COEFF_KEYS)
        H = analog_biquad_freqz(bs2, bs1, bs0, as2, as1, as0, sr_f, n_fft, ctx.device)
        if use_cache:
            ctx.static_h_cache[ck] = H
        return H

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        _eval_lti_standalone(self, node, ctx)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid, ad, in_tup = node.id, node.attr_dict(), ctx.get_vars(node.inputs[0])
        c_args = ", ".join(ctx.eel(ad[k]) for k in self._COEFF_KEYS)
        if len(in_tup) == 1:
            ctx.init_clr.append(f"{nid}_m.bq_clr();")
            ctx.update_lines.append(f"  {nid}_m.bq_set_analog({c_args}, sr_s);")
            ov = f"abq_{nid}"
            ctx.sample_lines.append(f"  {ov} = {nid}_m.bq_proc({in_tup[0]});")
            ctx.set_vars(node, (ov,))
        else:
            il, ir = in_tup
            ctx.init_clr.append(f"{nid}_l.bq_clr(); {nid}_r.bq_clr();")
            ctx.update_lines.append(
                f"  {nid}_l.bq_set_analog({c_args}, sr_s); {nid}_r.bq_set_analog({c_args}, sr_s);"
            )
            ol, or_ = f"abq_{nid}_l", f"abq_{nid}_r"
            ctx.sample_lines.append(
                f"  {ol} = {nid}_l.bq_proc({il}); {or_} = {nid}_r.bq_proc({ir});"
            )
            if ctx.emit_mono_fastpath:
                ctx.mono_sample_lines.append(f"  {ol} = {nid}_l.bq_proc({il});")
                ctx.sync_lr_lines.append(f"{nid}_r.z1 = {nid}_l.z1; {nid}_r.z2 = {nid}_l.z2;")
            ctx.set_vars(node, (ol, or_))


class FilterLtiBuilderMixin(BuilderMixinBase):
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

    def analog_biquad(
        self,
        x: Signal,
        *,
        bs2: Val | float = 0.0,
        bs1: Val | float = 0.0,
        bs0: Val | float = 1.0,
        as2: Val | float = 0.0,
        as1: Val | float = 0.0,
        as0: Val | float = 1.0,
        name: str | None = None,
    ) -> Signal:
        """Exact 1st/2nd-order continuous-time filter ``(bs2*s^2+bs1*s+bs0)/(as2*s^2+as1*s+as0)`` via bilinear transform."""
        return self._add(
            "AnalogBiquad",
            (x,),
            ((x.channels, x.pdc, name or ""),),
            {
                "bs2": _as_val(bs2),
                "bs1": _as_val(bs1),
                "bs0": _as_val(bs0),
                "as2": _as_val(as2),
                "as1": _as_val(as1),
                "as0": _as_val(as0),
            },
            name=name,
        )[0]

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
