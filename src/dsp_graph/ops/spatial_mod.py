"""Spatial modulation op handlers (`QuadAllPass`, `DualGrainDetune`)."""

from __future__ import annotations

import math

import torch

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.kernels.freqz import cytomic_hp2_freqz, cytomic_lp2_freqz
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

_NIEMITALO_QA: tuple[float, ...] = (
    0.6923878**2,
    0.9360654322959**2,
    0.9882295226860**2,
    0.9987488452737**2,
)
_NIEMITALO_QB: tuple[float, ...] = (
    0.4021921162426**2,
    0.8561710882420**2,
    0.9722909545651**2,
    0.9952884791278**2,
)


def _allpass_schroeder_freqz(
    delay_samp: int, g: float, n_fft: int, device: torch.device
) -> torch.Tensor:
    """Exact frequency response of `u = x - g*d; y = d + g*u`."""
    w = (2.0 * math.pi / n_fft) * torch.arange(n_fft // 2 + 1, dtype=torch.float32, device=device)
    zd = torch.complex(torch.cos(-w * float(delay_samp)), torch.sin(-w * float(delay_samp)))
    return (g + zd) / (1.0 + g * zd)


@register_op("QuadAllPass")
class QuadAllPassHandler(BaseOpHandler):
    """Velvet Schroeder AP3 diffuser followed by Niemitalo 90-degree quadrature network."""

    supports_batched_params = False

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        mix = ctx.eval_val(ad["mix"])
        if float(mix.detach().item()) <= 1e-5:
            ctx.set_out(node, torch.zeros_like(sig))
            return
        sr_f, dev, n_fft, n_samps = float(ctx.sr), ctx.device, ctx.n_fft, ctx.n_samples
        pure = float(ctx.eval_val(ad["pure_quad"]).detach().item()) >= 0.5
        lo_hz = float(ad.get("lo_hz", 350.0))
        hi_hz = float(ad.get("hi_hz_pure", 4500.0) if pure else ad.get("hi_hz", 4800.0))
        omega = torch.linspace(0.0, math.pi, n_fft // 2 + 1, dtype=torch.float32, device=dev)
        z1 = torch.complex(torch.cos(-omega), torch.sin(-omega))
        z2 = z1 * z1
        h_a = z1.clone()
        for c in _NIEMITALO_QA:
            h_a = h_a * ((c - z2) / (1.0 - c * z2))
        h_b = torch.ones_like(z1)
        for c in _NIEMITALO_QB:
            h_b = h_b * ((c - z2) / (1.0 - c * z2))
        h_bp = (cytomic_hp2_freqz(lo_hz, sr_f, n_fft, dev) ** 2) * (
            cytomic_lp2_freqz(hi_hz, sr_f, n_fft, dev) ** 2
        )
        m_sp = torch.fft.rfft(0.5 * (sig[:, 0] + sig[:, 1]), n=n_fft, dim=-1)
        if pure:
            h_q = h_bp * (math.sqrt(0.5) * (h_a - h_b))
            sq = torch.fft.irfft(m_sp * h_q, n=n_fft, dim=-1)[..., :n_samps] * mix
            out = torch.stack([sq, -sq], dim=1)
        else:
            sc_sr = sr_f / 44100.0
            d0 = min(max(math.floor(59.0 * sc_sr + 0.5), 16), 1000)
            d1 = min(max(math.floor(131.0 * sc_sr + 0.5), 32), 1000)
            d2 = min(max(math.floor(223.0 * sc_sr + 0.5), 48), 1000)
            h_v = (
                _allpass_schroeder_freqz(d0, 0.62, n_fft, dev)
                * _allpass_schroeder_freqz(d1, -0.58, n_fft, dev)
                * _allpass_schroeder_freqz(d2, 0.52, n_fft, dev)
            )
            va = torch.fft.irfft(m_sp * (h_bp * h_v * h_a), n=n_fft, dim=-1)[..., :n_samps] * mix
            vb = torch.fft.irfft(m_sp * (h_bp * h_v * h_b), n=n_fft, dim=-1)[..., :n_samps] * mix
            out = torch.stack([va, vb], dim=1)
        ctx.set_out(node, out)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ad = node.attr_dict()
        nid = node.id
        mix_e, pq_e = ctx.eel(ad["mix"]), ctx.eel(ad["pure_quad"])
        lo_hz = fmt_num(float(ad.get("lo_hz", 350.0)))
        hi_hz = fmt_num(float(ad.get("hi_hz", 4800.0)))
        hi_p = fmt_num(float(ad.get("hi_hz_pure", 4500.0)))
        for k in range(3):
            ctx.mem.alloc_mono_ring(f"vp{k}_{nid}", 1024)
        ctx.init_clr.append(
            f"{nid}_hp.lr4_clr(); {nid}_lp.lr4_clr(); {nid}_z1 = 0.0; "
            f"{nid}_qa0.qap2_clr(); {nid}_qa1.qap2_clr(); {nid}_qa2.qap2_clr(); {nid}_qa3.qap2_clr(); "
            f"{nid}_qb0.qap2_clr(); {nid}_qb1.qap2_clr(); {nid}_qb2.qap2_clr(); {nid}_qb3.qap2_clr();"
        )
        ctx.update_lines.extend(
            [
                f"  {nid}_pure = ({pq_e}) >= 0.5 ? 1 : 0;",
                f"  {nid}_hp.lr4_set({lo_hz}, sr_s); {nid}_lp.lr4_set({nid}_pure ? {hi_p} : {hi_hz}, sr_s);",
                f"  {nid}_l0 = min(max(floor(59.0 * sr_s / 44100.0 + 0.5), 16), 1000);",
                f"  {nid}_l1 = min(max(floor(131.0 * sr_s / 44100.0 + 0.5), 32), 1000);",
                f"  {nid}_l2 = min(max(floor(223.0 * sr_s / 44100.0 + 0.5), 48), 1000);",
            ]
        )
        ol, or_ = f"qa_{nid}_l", f"qa_{nid}_r"
        ctx.sample_lines.extend(
            [
                f"  {mix_e} > 0.0001 ? (",
                f"    {nid}_src = {nid}_lp.lr4_lp({nid}_hp.lr4_hp(0.5 * ({il} + {ir})));",
                f"    {nid}_pure ? ({nid}_v = {nid}_src;) : (",
                f"      {nid}_d0 = vp0_{nid}_l[vp0_{nid}_i]; {nid}_u0 = {nid}_src - 0.62 * {nid}_d0; vp0_{nid}_l[vp0_{nid}_i] = {nid}_u0; {nid}_v0 = {nid}_d0 + 0.62 * {nid}_u0; vp0_{nid}_i = (vp0_{nid}_i + 1) >= {nid}_l0 ? 0 : vp0_{nid}_i + 1;",
                f"      {nid}_d1 = vp1_{nid}_l[vp1_{nid}_i]; {nid}_u1 = {nid}_v0 + 0.58 * {nid}_d1; vp1_{nid}_l[vp1_{nid}_i] = {nid}_u1; {nid}_v1 = {nid}_d1 - 0.58 * {nid}_u1; vp1_{nid}_i = (vp1_{nid}_i + 1) >= {nid}_l1 ? 0 : vp1_{nid}_i + 1;",
                f"      {nid}_d2 = vp2_{nid}_l[vp2_{nid}_i]; {nid}_u2 = {nid}_v1 - 0.52 * {nid}_d2; vp2_{nid}_l[vp2_{nid}_i] = {nid}_u2; {nid}_v = {nid}_d2 + 0.52 * {nid}_u2; vp2_{nid}_i = (vp2_{nid}_i + 1) >= {nid}_l2 ? 0 : vp2_{nid}_i + 1;",
                "    );",
                f"    {nid}_var = {nid}_qa3.qap2({nid}_qa2.qap2({nid}_qa1.qap2({nid}_qa0.qap2({nid}_v, 0.4794008657), 0.8762184935), 0.9765975895), 0.9974992559);",
                f"    {nid}_va = {nid}_z1; {nid}_z1 = {nid}_var;",
                f"    {nid}_vb = {nid}_qb3.qap2({nid}_qb2.qap2({nid}_qb1.qap2({nid}_qb0.qap2({nid}_v, 0.1617584983), 0.7330289323), 0.9453497003), 0.9905991566);",
                f"    {nid}_pure ? ({nid}_sq = ALC_SQRT2_INV * ({nid}_va - {nid}_vb) * ({mix_e}); {ol} = {nid}_sq; {or_} = -{nid}_sq;) : ({ol} = ({mix_e}) * {nid}_va; {or_} = ({mix_e}) * {nid}_vb;);",
                f"  ) : ({ol} = 0.0; {or_} = 0.0;);",
            ]
        )
        ctx.set_vars(node, (ol, or_))


@register_op("DualGrainDetune")
class DualGrainDetuneHandler(BaseOpHandler):
    """Dual-grain detuned stereo pitch shifter (linear in Torch, cubic Hermite in JSFX)."""

    supports_batched_params = False

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        mix = ctx.eval_val(ad["mix"])
        if float(mix.detach().item()) <= 1e-5:
            ctx.set_out(node, torch.zeros_like(sig))
            return
        sr_f, dev, n_fft, n_samps = float(ctx.sr), ctx.device, ctx.n_fft, ctx.n_samples
        cents = ctx.eval_val(ad["detune_cents"])
        h_bp = (cytomic_hp2_freqz(float(ad.get("lo_hz", 380.0)), sr_f, n_fft, dev) ** 2) * (
            cytomic_lp2_freqz(float(ad.get("hi_hz", 4500.0)), sr_f, n_fft, dev) ** 2
        )
        m_bp = torch.fft.irfft(
            torch.fft.rfft(0.5 * (sig[:, 0] + sig[:, 1]), n=n_fft, dim=-1) * h_bp, n=n_fft, dim=-1
        )[..., :n_samps]
        grain = max(float(math.floor(float(ad.get("grain_ms", 28.0)) * 0.001 * sr_f + 0.5)), 128.0)
        base_l = max(float(math.floor(float(ad.get("base_l_ms", 11.0)) * 0.001 * sr_f + 0.5)), 32.0)
        base_r = max(float(math.floor(float(ad.get("base_r_ms", 17.0)) * 0.001 * sr_f + 0.5)), 48.0)
        dp_l = (torch.pow(2.0, cents / 1200.0) - 1.0) / grain
        dp_r = (1.0 - torch.pow(2.0, -cents / 1200.0)) / grain
        idx_t = torch.arange(n_samps, dtype=torch.float32, device=dev)

        def _grain_read(ph0: float, dp, base_d: float, sweep_up: bool):
            p_a = torch.remainder(ph0 + idx_t * dp, 1.0)
            p_b = torch.remainder(p_a + 0.5, 1.0)
            d_a = base_d + (p_a if sweep_up else (1.0 - p_a)) * grain
            d_b = base_d + (p_b if sweep_up else (1.0 - p_b)) * grain

            def _lerp(d_vec):
                rf = idx_t - d_vec
                i0 = torch.floor(rf).to(torch.long)
                fr = rf - i0.to(torch.float32)
                v0 = torch.where(
                    (i0 >= 0) & (i0 < n_samps),
                    m_bp[:, i0.clamp(0, n_samps - 1)],
                    torch.zeros_like(m_bp),
                )
                i1 = i0 + 1
                v1 = torch.where(
                    (i1 >= 0) & (i1 < n_samps),
                    m_bp[:, i1.clamp(0, n_samps - 1)],
                    torch.zeros_like(m_bp),
                )
                return v0 * (1.0 - fr) + v1 * fr

            return torch.sin(math.pi * p_a) * _lerp(d_a) + torch.sin(math.pi * p_b) * _lerp(d_b)

        mp_l = _grain_read(0.0, dp_l, base_l, False) * mix
        mp_r = _grain_read(0.25, dp_r, base_r, True) * mix
        ctx.set_out(node, torch.stack([mp_l, mp_r], dim=1))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ad = node.attr_dict()
        nid = node.id
        mix_e, cents_e = ctx.eel(ad["mix"]), ctx.eel(ad["detune_cents"])
        lo_hz = fmt_num(float(ad.get("lo_hz", 380.0)))
        hi_hz = fmt_num(float(ad.get("hi_hz", 4500.0)))
        gr_s = fmt_num(float(ad.get("grain_ms", 28.0)) * 0.001)
        bl_s = fmt_num(float(ad.get("base_l_ms", 11.0)) * 0.001)
        br_s = fmt_num(float(ad.get("base_r_ms", 17.0)) * 0.001)
        ctx.mem.alloc_mono_ring(f"mp_{nid}", 4096)
        ctx.init_clr.append(
            f"{nid}_hp.lr4_clr(); {nid}_lp.lr4_clr(); {nid}_phl = 0.0; {nid}_phr = 0.25;"
        )
        ctx.helper_fns.append(
            f"function mpherm_{nid}(df) local(rf, i0, f, xm1, x0, x1, x2, c0, c1, c2, c3) (\n"
            f"  rf = mp_{nid}_i - df; i0 = floor(rf); f = rf - i0;\n"
            f"  xm1 = mp_{nid}_l[(i0 - 1) & 4095]; x0 = mp_{nid}_l[i0 & 4095];\n"
            f"  x1 = mp_{nid}_l[(i0 + 1) & 4095]; x2 = mp_{nid}_l[(i0 + 2) & 4095];\n"
            f"  c0 = x0; c1 = 0.5 * (x1 - xm1); c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2;\n"
            f"  c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1); ((c3 * f + c2) * f + c1) * f + c0;\n);"
        )
        ctx.update_lines.extend(
            [
                f"  {nid}_hp.lr4_set({lo_hz}, sr_s); {nid}_lp.lr4_set({hi_hz}, sr_s);",
                f"  {nid}_gr = max(floor({gr_s} * sr_s + 0.5), 128);",
                f"  {nid}_bl = max(floor({bl_s} * sr_s + 0.5), 32); {nid}_br = max(floor({br_s} * sr_s + 0.5), 48);",
                f"  {nid}_dpl = ((2.0 ^ (({cents_e}) / 1200.0)) - 1.0) / {nid}_gr;",
                f"  {nid}_dpr = (1.0 - (2.0 ^ (-({cents_e}) / 1200.0))) / {nid}_gr;",
            ]
        )
        # Legacy output var name preserved verbatim for < 1e-6 golden JSFX parity.
        ol, or_ = f"mp_{nid}_l", f"mp_{nid}_r"
        ctx.sample_lines.extend(
            [
                f"  {mix_e} > 0.0001 ? (",
                f"    mp_{nid}_l[mp_{nid}_i] = {nid}_lp.lr4_lp({nid}_hp.lr4_hp(0.5 * ({il} + {ir})));",
                f"    {nid}_pLA = {nid}_phl; {nid}_pLB = {nid}_pLA + 0.5; {nid}_pLB >= 1.0 ? {nid}_pLB -= 1.0;",
                f"    {ol} = ({mix_e}) * (sin($pi * {nid}_pLA) * mpherm_{nid}({nid}_bl + (1.0 - {nid}_pLA) * {nid}_gr) + sin($pi * {nid}_pLB) * mpherm_{nid}({nid}_bl + (1.0 - {nid}_pLB) * {nid}_gr));",
                f"    {nid}_pRA = {nid}_phr; {nid}_pRB = {nid}_pRA + 0.5; {nid}_pRB >= 1.0 ? {nid}_pRB -= 1.0;",
                f"    {or_} = ({mix_e}) * (sin($pi * {nid}_pRA) * mpherm_{nid}({nid}_br + {nid}_pRA * {nid}_gr) + sin($pi * {nid}_pRB) * mpherm_{nid}({nid}_br + {nid}_pRB * {nid}_gr));",
                f"    {nid}_phl += {nid}_dpl; {nid}_phl >= 1.0 ? {nid}_phl -= 1.0; {nid}_phr += {nid}_dpr; {nid}_phr >= 1.0 ? {nid}_phr -= 1.0;",
                f"    mp_{nid}_i = (mp_{nid}_i + 1) & 4095;",
                f"  ) : ({ol} = 0.0; {or_} = 0.0;);",
            ]
        )
        ctx.set_vars(node, (ol, or_))


class SpatialModBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `QuadAllPass` and `DualGrainDetune`."""

    def quad_allpass(
        self,
        x: Signal,
        mix: Val | float,
        *,
        pure_quad: Val | float = 0.0,
        lo_hz: float = 350.0,
        hi_hz: float = 4800.0,
        hi_hz_pure: float = 4500.0,
        name: str | None = None,
    ) -> Signal:
        if x.channels != "stereo":
            raise ValueError(f"quad_allpass expects stereo signal, got {x.channels}")
        return self._add(
            "QuadAllPass",
            (x,),
            (("stereo", x.pdc, name or ""),),
            {
                "mix": _as_val(mix),
                "pure_quad": _as_val(pure_quad),
                "lo_hz": float(lo_hz),
                "hi_hz": float(hi_hz),
                "hi_hz_pure": float(hi_hz_pure),
            },
            name=name,
        )[0]

    def dual_grain_detune(
        self,
        x: Signal,
        mix: Val | float,
        detune_cents: Val | float,
        *,
        lo_hz: float = 380.0,
        hi_hz: float = 4500.0,
        grain_ms: float = 28.0,
        base_l_ms: float = 11.0,
        base_r_ms: float = 17.0,
        name: str | None = None,
    ) -> Signal:
        if x.channels != "stereo":
            raise ValueError(f"dual_grain_detune expects stereo signal, got {x.channels}")
        return self._add(
            "DualGrainDetune",
            (x,),
            (("stereo", x.pdc, name or ""),),
            {
                "mix": _as_val(mix),
                "detune_cents": _as_val(detune_cents),
                "lo_hz": float(lo_hz),
                "hi_hz": float(hi_hz),
                "grain_ms": float(grain_ms),
                "base_l_ms": float(base_l_ms),
                "base_r_ms": float(base_r_ms),
            },
            name=name,
        )[0]
