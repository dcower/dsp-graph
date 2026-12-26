"""Feedback delay network (`HadamardFDN`) op handler (4-line IR + 8-line Householder)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.kernels.freqz import cytomic_hp2_freqz
from dsp_graph.ops._fdn8_engine import (
    FDN8_BASE_PRIMES,
    emit_fdn8_jsfx,
    householder8_fdn_forward,
)
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

_FDN_IR_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}


def _hadamard_fdn_ir(
    sr: int,
    *,
    rt60: float,
    damp_hz: float,
    hp_hz: float,
    side_hp_hz: float,
    width: float,
    ir_len: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic stereo IR of the 4x4 Hadamard FDN."""
    sr_s = max(float(sr), 8000.0)
    sr_scale = sr_s / 44100.0
    ap_l_len = max(16, min(507, math.floor(139 * sr_scale + 0.5)))
    ap_r_len = max(16, min(507, math.floor(173 * sr_scale + 0.5)))
    ap_g = 0.45
    lens = [
        max(64, min(4031, math.floor(0.01731 * sr_s + 0.5))),
        max(64, min(4031, math.floor(0.02113 * sr_s + 0.5))),
        max(64, min(4031, math.floor(0.02687 * sr_s + 0.5))),
        max(64, min(4031, math.floor(0.03371 * sr_s + 0.5))),
    ]
    gs = [min(0.92, 10.0 ** (-3.0 * (ln / sr_s) / rt60)) for ln in lens]
    g_avg = 0.25 * sum(gs)
    fdn_in_g = math.sqrt(max(0.15, 1.0 - g_avg * g_avg)) * 0.72
    damp_a = math.exp(-2.0 * math.pi * damp_hz / sr_s)
    damp_b = 1.0 - damp_a

    def _run_imp(ch: int) -> np.ndarray:
        out = np.zeros((2, ir_len), dtype=np.float32)
        fdn = np.zeros((4, 4096), dtype=np.float64)
        ap_b = np.zeros((2, 512), dtype=np.float64)
        lp = [0.0, 0.0, 0.0, 0.0]
        for n in range(ir_len):
            x0 = 1.0 if (n == 0 and ch == 0) else 0.0
            x1 = 1.0 if (n == 0 and ch == 1) else 0.0
            rd0 = ap_b[0, (n - ap_l_len) & 511]
            av0 = -ap_g * x0 + rd0
            ap_b[0, n & 511] = x0 + ap_g * av0
            rd1 = ap_b[1, (n - ap_r_len) & 511]
            av1 = -ap_g * x1 + rd1
            ap_b[1, n & 511] = x1 + ap_g * av1
            s = [0.0, 0.0, 0.0, 0.0]
            for k in range(4):
                tk = fdn[k, (n - lens[k]) & 4095]
                lp[k] = damp_a * lp[k] + damp_b * tk
                s[k] = lp[k] * gs[k]
            h0 = 0.5 * (s[0] + s[1] + s[2] + s[3])
            h1 = 0.5 * (s[0] - s[1] + s[2] - s[3])
            h2 = 0.5 * (s[0] + s[1] - s[2] - s[3])
            h3 = 0.5 * (s[0] - s[1] - s[2] + s[3])
            fdn[0, n & 4095] = h0 + av0 * fdn_in_g
            fdn[1, n & 4095] = h1 + av1 * fdn_in_g
            fdn[2, n & 4095] = h2 + av0 * fdn_in_g * 0.707
            fdn[3, n & 4095] = h3 - av1 * fdn_in_g * 0.707
            out[0, n] = 0.5 * (s[0] + s[2] - s[1] + s[3])
            out[1, n] = 0.5 * (s[1] + s[3] + s[0] - s[2])
        return out

    return _run_imp(0), _run_imp(1)


@register_op("HadamardFDN")
class HadamardFDNHandler(BaseOpHandler):
    """4-line modulated Hadamard FDN or 8-line Householder FDN with optional Jot shelf & diffusion."""

    supports_batched_params = False

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        sr_f, dev, n_fft, n_samps = float(ctx.sr), ctx.device, ctx.n_fft, ctx.n_samples
        if int(ad.get("n_lines", 4)) == 8:
            rt60_hi_val = ad.get("rt60_hi")
            out = householder8_fdn_forward(
                sig,
                sr_f,
                pre_delay_ms=ctx.eval_val(ad.get("pre_delay_ms", 0.0)),
                decay_s=ctx.eval_val(ad["rt60"]),
                hf_damp_hz=ctx.eval_val(ad["damp_hz"]),
                lf_hp_hz=ctx.eval_val(ad["hp_hz"]),
                stereo_width=ctx.eval_val(ad["width"]),
                wet_db=ctx.eval_val(ad.get("wet_db", 0.0)),
                fdn_lpf_hz=ctx.eval_val(ad.get("fdn_lpf_hz", 20000.0)),
                er_db=ctx.eval_val(ad.get("er_db", -60.0)),
                primes=tuple(int(p) for p in ad.get("primes", FDN8_BASE_PRIMES)),
                rt60_hi=ctx.eval_val(rt60_hi_val) if rt60_hi_val is not None else None,
                in_diff_g=float(ad.get("in_diff_g", 0.0)),
                in_filter_mode=str(ad.get("in_filter_mode", "lr4")),
            )
            ctx.set_out(node, out)
            return

        rg = ctx.eval_val(ad["room_gain"])
        if float(rg.detach().item()) <= 1e-5:
            ctx.set_out(node, torch.zeros_like(sig))
            return
        rt60_f = float(ctx.eval_val(ad["rt60"]).detach().item())
        damp_f = float(ctx.eval_val(ad["damp_hz"]).detach().item())
        hp_f = float(ctx.eval_val(ad["hp_hz"]).detach().item())
        width_f = float(ctx.eval_val(ad["width"]).detach().item())
        gate = ctx.get_sig(node.inputs[1])[:, 0] if len(node.inputs) > 1 else 1.0
        ir_len = min(n_samps, 8192)
        ck = (round(sr_f), rt60_f, damp_f, ir_len, str(dev))
        cached_ir = _FDN_IR_CACHE.get(ck)
        if cached_ir is None:
            ir0_np, ir1_np = _hadamard_fdn_ir(
                round(sr_f),
                rt60=rt60_f,
                damp_hz=damp_f,
                hp_hz=hp_f,
                side_hp_hz=float(ad["side_hp_hz"]),
                width=width_f,
                ir_len=ir_len,
            )
            cached_ir = (
                torch.tensor(ir0_np, dtype=torch.float32, device=dev),
                torch.tensor(ir1_np, dtype=torch.float32, device=dev),
            )
            _FDN_IR_CACHE[ck] = cached_ir
        hp_in = cytomic_hp2_freqz(hp_f, sr_f, n_fft, dev)
        hp_sd = cytomic_hp2_freqz(float(ad["side_hp_hz"]), sr_f, n_fft, dev)
        x_f = torch.fft.irfft(torch.fft.rfft(sig, n=n_fft, dim=-1) * hp_in, n=n_fft, dim=-1)[
            ..., :n_samps
        ]
        h0 = torch.fft.rfft(cached_ir[0], n=n_fft, dim=-1)
        h1 = torch.fft.rfft(cached_ir[1], n=n_fft, dim=-1)
        xl_sp = torch.fft.rfft(x_f[:, 0], n=n_fft, dim=-1)
        xr_sp = torch.fft.rfft(x_f[:, 1], n=n_fft, dim=-1)
        rl = torch.fft.irfft(xl_sp * h0[0] + xr_sp * h1[0], n=n_fft, dim=-1)[..., :n_samps]
        rr = torch.fft.irfft(xl_sp * h0[1] + xr_sp * h1[1], n=n_fft, dim=-1)[..., :n_samps]
        rm_m = 0.5 * (rl + rr)
        rm_s = (
            torch.fft.irfft(
                torch.fft.rfft(0.5 * (rl - rr), n=n_fft, dim=-1) * hp_sd, n=n_fft, dim=-1
            )[..., :n_samps]
            * width_f
        )
        sc = rg * gate
        ctx.set_out(node, torch.stack([(rm_m + rm_s) * sc, (rm_m - rm_s) * sc], dim=1))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ad = node.attr_dict()
        nid = node.id
        ol, or_ = f"fdn_{nid}_l", f"fdn_{nid}_r"
        if int(ad.get("n_lines", 4)) == 8:
            emit_fdn8_jsfx(node, nid, il, ir, ol, or_, ad, ctx)
        else:
            self._emit_fdn4(node, nid, il, ir, ol, or_, ad, ctx)
        ctx.set_vars(node, (ol, or_))

    def _emit_fdn4(self, node, nid, il, ir, ol, or_, ad, ctx: JsfxEmitContext) -> None:
        rg_e = ctx.eel(ad["room_gain"])
        gate_v = ctx.get_vars(node.inputs[1])[0] if len(node.inputs) > 1 else "1.0"
        rt60, damp_hz, hp_hz = ctx.eel(ad["rt60"]), ctx.eel(ad["damp_hz"]), ctx.eel(ad["hp_hz"])
        shp_hz = fmt_num(float(ad["side_hp_hz"]))
        wid = ctx.eel(ad["width"])
        for k in range(4):
            ctx.mem.alloc_mono_ring(f"fdn{k}_{nid}", 4096)
        ctx.mem.alloc_mono_ring(f"fapl_{nid}", 512)
        ctx.mem.alloc_mono_ring(f"fapr_{nid}", 512)
        ctx.init_clr.append(
            f"{nid}_hpl.bq_clr(); {nid}_hpr.bq_clr(); {nid}_shp.bq_clr(); "
            f"{nid}_lp0 = 0.0; {nid}_lp1 = 0.0; {nid}_lp2 = 0.0; {nid}_lp3 = 0.0; "
            f"{nid}_p1 = 0.0; {nid}_p2 = 0.5 * $pi; {nid}_p3 = $pi;"
        )
        ctx.update_lines.extend(
            [
                f"  {nid}_hpl.bq_set_hp({hp_hz}, sr_s); {nid}_hpr.bq_set_hp({hp_hz}, sr_s); {nid}_shp.bq_set_hp({shp_hz}, sr_s);",
                f"  {nid}_al0 = max(16, min(507, floor(139 * sr_s / 44100.0 + 0.5))); {nid}_ar0 = max(16, min(507, floor(173 * sr_s / 44100.0 + 0.5)));",
                f"  {nid}_d0 = max(64, min(4031, floor(0.01731 * sr_s + 0.5))); {nid}_d1 = max(64, min(4031, floor(0.02113 * sr_s + 0.5)));",
                f"  {nid}_d2 = max(64, min(4031, floor(0.02687 * sr_s + 0.5))); {nid}_d3 = max(64, min(4031, floor(0.03371 * sr_s + 0.5)));",
                f"  {nid}_g0 = min(0.92, 10.0 ^ (-3.0 * ({nid}_d0 / sr_s) / {rt60})); {nid}_g1 = min(0.92, 10.0 ^ (-3.0 * ({nid}_d1 / sr_s) / {rt60}));",
                f"  {nid}_g2 = min(0.92, 10.0 ^ (-3.0 * ({nid}_d2 / sr_s) / {rt60})); {nid}_g3 = min(0.92, 10.0 ^ (-3.0 * ({nid}_d3 / sr_s) / {rt60}));",
                f"  {nid}_ga = 0.25 * ({nid}_g0 + {nid}_g1 + {nid}_g2 + {nid}_g3); {nid}_ing = sqrt(max(0.15, 1.0 - {nid}_ga * {nid}_ga)) * 0.72;",
                f"  {nid}_da = exp(-2.0 * $pi * {damp_hz} / sr_s); {nid}_db = 1.0 - {nid}_da; {nid}_ld = 0.00020 * sr_s;",
                f"  {nid}_li1 = 2.0 * $pi * 0.41 / sr_s; {nid}_li2 = 2.0 * $pi * 0.59 / sr_s; {nid}_li3 = 2.0 * $pi * 0.77 / sr_s;",
            ]
        )
        ctx.sample_lines.extend(
            [
                f"  {rg_e} > 0.0001 ? (",
                f"    {nid}_rl = {nid}_hpl.bq_proc({il}); {nid}_rr = {nid}_hpr.bq_proc({ir});",
                f"    {nid}_av0 = -0.45 * {nid}_rl + fapl_{nid}_l[(fapl_{nid}_i - {nid}_al0) & 511]; fapl_{nid}_l[fapl_{nid}_i] = {nid}_rl + 0.45 * {nid}_av0;",
                f"    {nid}_av1 = -0.45 * {nid}_rr + fapr_{nid}_l[(fapl_{nid}_i - {nid}_ar0) & 511]; fapr_{nid}_l[fapl_{nid}_i] = {nid}_rr + 0.45 * {nid}_av1; fapl_{nid}_i = (fapl_{nid}_i + 1) & 511;",
                f"    {nid}_p1 += {nid}_li1; {nid}_p1 > 2.0 * $pi ? {nid}_p1 -= 2.0 * $pi; {nid}_p2 += {nid}_li2; {nid}_p2 > 2.0 * $pi ? {nid}_p2 -= 2.0 * $pi; {nid}_p3 += {nid}_li3; {nid}_p3 > 2.0 * $pi ? {nid}_p3 -= 2.0 * $pi;",
                f"    {nid}_t0 = fdn0_{nid}_l[(fdn0_{nid}_i - {nid}_d0) & 4095];",
                f"    {nid}_pf1 = fdn0_{nid}_i - ({nid}_d1 + sin({nid}_p1) * {nid}_ld); {nid}_i1 = floor({nid}_pf1); {nid}_f1 = {nid}_pf1 - {nid}_i1; {nid}_t1 = fdn1_{nid}_l[{nid}_i1 & 4095] * (1.0 - {nid}_f1) + fdn1_{nid}_l[({nid}_i1 + 1) & 4095] * {nid}_f1;",
                f"    {nid}_pf2 = fdn0_{nid}_i - ({nid}_d2 + sin({nid}_p2) * {nid}_ld); {nid}_i2 = floor({nid}_pf2); {nid}_f2 = {nid}_pf2 - {nid}_i2; {nid}_t2 = fdn2_{nid}_l[{nid}_i2 & 4095] * (1.0 - {nid}_f2) + fdn2_{nid}_l[({nid}_i2 + 1) & 4095] * {nid}_f2;",
                f"    {nid}_pf3 = fdn0_{nid}_i - ({nid}_d3 + sin({nid}_p3) * {nid}_ld); {nid}_i3 = floor({nid}_pf3); {nid}_f3 = {nid}_pf3 - {nid}_i3; {nid}_t3 = fdn3_{nid}_l[{nid}_i3 & 4095] * (1.0 - {nid}_f3) + fdn3_{nid}_l[({nid}_i3 + 1) & 4095] * {nid}_f3;",
                f"    {nid}_lp0 = {nid}_da * {nid}_lp0 + {nid}_db * {nid}_t0; {nid}_s0 = {nid}_lp0 * {nid}_g0;",
                f"    {nid}_lp1 = {nid}_da * {nid}_lp1 + {nid}_db * {nid}_t1; {nid}_s1 = {nid}_lp1 * {nid}_g1;",
                f"    {nid}_lp2 = {nid}_da * {nid}_lp2 + {nid}_db * {nid}_t2; {nid}_s2 = {nid}_lp2 * {nid}_g2;",
                f"    {nid}_lp3 = {nid}_da * {nid}_lp3 + {nid}_db * {nid}_t3; {nid}_s3 = {nid}_lp3 * {nid}_g3;",
                f"    fdn0_{nid}_l[fdn0_{nid}_i] = 0.5 * ({nid}_s0 + {nid}_s1 + {nid}_s2 + {nid}_s3) + {nid}_av0 * {nid}_ing;",
                f"    fdn1_{nid}_l[fdn0_{nid}_i] = 0.5 * ({nid}_s0 - {nid}_s1 + {nid}_s2 - {nid}_s3) + {nid}_av1 * {nid}_ing;",
                f"    fdn2_{nid}_l[fdn0_{nid}_i] = 0.5 * ({nid}_s0 + {nid}_s1 - {nid}_s2 - {nid}_s3) + {nid}_av0 * {nid}_ing * 0.707;",
                f"    fdn3_{nid}_l[fdn0_{nid}_i] = 0.5 * ({nid}_s0 - {nid}_s1 - {nid}_s2 + {nid}_s3) - {nid}_av1 * {nid}_ing * 0.707;",
                f"    fdn0_{nid}_i = (fdn0_{nid}_i + 1) & 4095;",
                f"    {nid}_ol0 = 0.5 * ({nid}_s0 + {nid}_s2 - {nid}_s1 + {nid}_s3); {nid}_or0 = 0.5 * ({nid}_s1 + {nid}_s3 + {nid}_s0 - {nid}_s2);",
                f"    {nid}_rmm = 0.5 * ({nid}_ol0 + {nid}_or0); {nid}_rms = {nid}_shp.bq_proc(0.5 * ({nid}_ol0 - {nid}_or0)) * {wid};",
                f"    {ol} = ({nid}_rmm + {nid}_rms) * (({rg_e}) * {gate_v}); {or_} = ({nid}_rmm - {nid}_rms) * (({rg_e}) * {gate_v});",
                f"  ) : ({ol} = 0.0; {or_} = 0.0;);",
            ]
        )


class SpatialFdnBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `HadamardFDN`."""

    def hadamard_fdn(
        self,
        x: Signal,
        room_gain: Val | float = 1.0,
        *,
        gate_sig: Signal | None = None,
        n_lines: int = 4,
        rt60: Val | float = 0.28,
        rt60_hi: Val | float | None = None,
        damp_hz: Val | float = 3600.0,
        hp_hz: Val | float = 220.0,
        side_hp_hz: float = 250.0,
        width: Val | float = 0.70,
        pre_delay_ms: Val | float = 0.0,
        wet_db: Val | float = 0.0,
        fdn_lpf_hz: Val | float = 20000.0,
        er_db: Val | float = -60.0,
        primes: tuple[int, ...] = FDN8_BASE_PRIMES,
        in_diff_g: float = 0.0,
        mod_depth: float = 0.0,
        mod_rate_hz: float = 0.85,
        in_filter_mode: str = "lr4",
        name: str | None = None,
    ) -> Signal:
        if int(n_lines) not in (4, 8):
            raise ValueError(f"hadamard_fdn n_lines must be 4 or 8, got {n_lines}")
        if x.channels != "stereo":
            raise ValueError(f"hadamard_fdn expects stereo signal, got {x.channels}")
        if in_filter_mode not in ("lr4", "1pole"):
            raise ValueError(
                f"hadamard_fdn in_filter_mode must be 'lr4' or '1pole', got {in_filter_mode!r}"
            )
        inps = (x,) if gate_sig is None else (x, gate_sig)
        attrs: dict[str, Any] = {
            "n_lines": int(n_lines),
            "room_gain": _as_val(room_gain),
            "rt60": _as_val(rt60),
            "damp_hz": _as_val(damp_hz),
            "hp_hz": _as_val(hp_hz),
            "side_hp_hz": float(side_hp_hz),
            "width": _as_val(width),
            "pre_delay_ms": _as_val(pre_delay_ms),
            "wet_db": _as_val(wet_db),
            "fdn_lpf_hz": _as_val(fdn_lpf_hz),
            "er_db": _as_val(er_db),
            "primes": tuple(int(p) for p in primes),
            "in_diff_g": float(in_diff_g),
            "mod_depth": float(mod_depth),
            "mod_rate_hz": float(mod_rate_hz),
            "in_filter_mode": in_filter_mode,
        }
        if rt60_hi is not None:
            attrs["rt60_hi"] = _as_val(rt60_hi)
        return self._add(
            "HadamardFDN",
            inps,
            (("stereo", max(s.pdc for s in inps), name or ""),),
            attrs,
            name=name,
        )[0]
