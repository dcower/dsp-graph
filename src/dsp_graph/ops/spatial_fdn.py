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
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

_FDN_IR_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}
_FDN8_BASE_PRIMES: tuple[int, ...] = (601, 709, 829, 977, 1151, 1361, 1607, 1889)
_FDN8_ER_TAP_MS: tuple[float, ...] = (11.3, 15.7, 19.9, 24.1, 29.3, 35.1)
_FDN8_GRID_CACHE: dict[tuple[int, str, Any], tuple[Any, ...]] = {}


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


def _householder8_fdn_forward(
    sig: torch.Tensor,
    sr: float,
    *,
    pre_delay_ms: torch.Tensor,
    decay_s: torch.Tensor,
    hf_damp_hz: torch.Tensor,
    lf_hp_hz: torch.Tensor,
    stereo_width: torch.Tensor,
    wet_db: torch.Tensor,
    fdn_lpf_hz: torch.Tensor,
    er_db: torch.Tensor,
) -> torch.Tensor:
    """Closed-form Sherman-Morrison O(N log N) 8-line Householder FDN + ERs."""
    n_samps = sig.shape[-1]
    dev, dt = sig.device, sig.dtype
    sr_f = float(sr)
    sr_scale = sr_f / 44100.0
    t60_val = float(decay_s.detach().item())
    tail_samps = math.ceil(max(0.5, min(3.5, t60_val * 1.35)) * sr_f)
    n_fft = 1 << (max(1, n_samps + tail_samps) - 1).bit_length()
    gk = (n_fft, str(dev), dt)
    grid = _FDN8_GRID_CACHE.get(gk)
    if grid is None:
        delays = torch.tensor(
            [max(1, math.floor(p * sr_scale + 0.5)) for p in _FDN8_BASE_PRIMES],
            dtype=dt,
            device=dev,
        )
        er_delays = torch.tensor(
            [max(1, math.floor(ms * 0.001 * sr_f + 0.5)) for ms in _FDN8_ER_TAP_MS],
            dtype=dt,
            device=dev,
        )
        omega = torch.linspace(0.0, math.pi, n_fft // 2 + 1, dtype=dt, device=dev)
        z_inv = torch.complex(torch.cos(-omega), torch.sin(-omega))
        z_inv2 = z_inv * z_inv
        ph_m = -delays[:, None] * omega[None, :]
        ph_er = -er_delays[:, None] * omega[None, :]
        b_l = torch.tensor([0.5, 0.0, -0.5, 0.0, 0.5, 0.0, -0.5, 0.0], dtype=dt, device=dev)
        b_r = torch.tensor([0.0, 0.5, 0.0, -0.5, 0.0, 0.5, 0.0, -0.5], dtype=dt, device=dev)
        c_mat = torch.tensor(
            [
                [1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0],
                [1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0],
            ],
            dtype=dt,
            device=dev,
        ) * (1.0 / math.sqrt(8.0))
        grid = (
            delays,
            omega,
            z_inv,
            z_inv2,
            torch.complex(torch.cos(ph_m), torch.sin(ph_m)),
            torch.complex(torch.cos(ph_er), torch.sin(ph_er)),
            b_l,
            b_r,
            c_mat,
        )
        _FDN8_GRID_CACHE[gk] = grid
    delays, omega, z_inv, z_inv2, z_m, z_er, b_l, b_r, c_mat = grid

    t60 = decay_s.clamp(0.25, 3.0)
    f_damp = hf_damp_hz.clamp(1500.0, min(12000.0, 0.45 * sr_f))
    f_hp = lf_hp_hz.clamp(20.0, 0.45 * sr_f)
    width = stereo_width.clamp(0.0, 1.5)
    wet_g = torch.pow(10.0, wet_db.clamp(-40.0, 0.0) / 20.0)

    w0 = 2.0 * math.pi * f_hp / sr_f
    cw, sw = torch.cos(w0), torch.sin(w0)
    alpha = sw * 0.7071067811865476
    a0 = 1.0 + alpha
    b0, b1 = (0.5 * (1.0 + cw)) / a0, -(1.0 + cw) / a0
    a1, a2 = (-2.0 * cw) / a0, (1.0 - alpha) / a0
    h_hp1 = (b0 + b1 * z_inv + b0 * z_inv2) / (1.0 + a1 * z_inv + a2 * z_inv2)
    h_in = h_hp1 * h_hp1
    if float(fdn_lpf_hz.detach().item()) < 19500.0:
        f_lp = fdn_lpf_hz.clamp(3000.0, min(19500.0, 0.45 * sr_f))
        wl = 2.0 * math.pi * f_lp / sr_f
        cwl, swl = torch.cos(wl), torch.sin(wl)
        allp = swl * 0.7071067811865476
        a0l = 1.0 + allp
        bl0, bl1 = (0.5 * (1.0 - cwl)) / a0l, (1.0 - cwl) / a0l
        al1, al2 = (-2.0 * cwl) / a0l, (1.0 - allp) / a0l
        h_in = h_in * ((bl0 + bl1 * z_inv + bl0 * z_inv2) / (1.0 + al1 * z_inv + al2 * z_inv2))

    pd_samps = (pre_delay_ms * 0.001 * sr_f).clamp(0.0, 4090.0)
    d0 = torch.floor(pd_samps).detach()
    frac = pd_samps - d0
    ph_pd = -d0 * omega
    h_pd = torch.complex(torch.cos(ph_pd), torch.sin(ph_pd)) * ((1.0 - frac) + frac * z_inv)

    g = torch.pow(10.0, -3.0 * delays / (sr_f * t60))
    damp_p = torch.exp(-2.0 * math.pi * f_damp / sr_f)
    h_damp = (1.0 - damp_p) / (1.0 - damp_p * z_inv)
    lam = (g[:, None] * h_damp[None, :]) * z_m
    r = lam / (1.0 - lam)

    inv_denom = 0.25 / (1.0 + 0.25 * r.sum(dim=0))
    c_cx = c_mat.to(dtype=r.dtype)
    cr = torch.matmul(c_cx, r)
    rb_l = r * b_l[:, None]
    rb_r = r * b_r[:, None]
    t_l = torch.matmul(c_cx, rb_l) - (rb_l.sum(dim=0) * inv_denom)[None, :] * cr
    t_r = torch.matmul(c_cx, rb_r) - (rb_r.sum(dim=0) * inv_denom)[None, :] * cr
    c_ll, c_lr, c_rl, c_rr = h_pd * t_l[0], h_pd * t_r[0], h_pd * t_l[1], h_pd * t_r[1]

    if float(er_db.detach().item()) > -59.5 or er_db.requires_grad:
        er_g = torch.where(
            er_db <= -59.5, torch.zeros_like(er_db), torch.pow(10.0, er_db.clamp(-60.0, 0.0) / 20.0)
        )
        c_ll = c_ll + er_g * (0.42 * z_er[0] + 0.30 * z_er[2] + 0.22 * z_er[4])
        c_lr = c_lr + er_g * (0.14 * z_er[1] + 0.10 * z_er[3] + 0.08 * z_er[5])
        c_rl = c_rl + er_g * (0.14 * z_er[0] + 0.10 * z_er[2] + 0.08 * z_er[4])
        c_rr = c_rr + er_g * (0.36 * z_er[1] + 0.26 * z_er[3] + 0.18 * z_er[5])

    scale = wet_g * h_in
    mid_l, side_l = 0.5 * (c_ll + c_rl), 0.5 * (c_ll - c_rl) * width
    mid_r, side_r = 0.5 * (c_lr + c_rr), 0.5 * (c_lr - c_rr) * width
    h_ll, h_lr = scale * (mid_l + side_l), scale * (mid_r + side_r)
    h_rl, h_rr = scale * (mid_l - side_l), scale * (mid_r - side_r)

    x_sp = torch.fft.rfft(sig, n=n_fft, dim=-1)
    xl, xr = x_sp[:, 0], x_sp[:, 1]
    y_sp = torch.stack(
        [h_ll[None, :] * xl + h_lr[None, :] * xr, h_rl[None, :] * xl + h_rr[None, :] * xr], dim=1
    )
    return torch.fft.irfft(y_sp, n=n_fft, dim=-1)[..., :n_samps]


@register_op("HadamardFDN")
class HadamardFDNHandler(BaseOpHandler):
    """4-line modulated Hadamard FDN or 8-line Householder FDN with band-limited LPF & ERs."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        sr_f, dev, n_fft, n_samps = float(ctx.sr), ctx.device, ctx.n_fft, ctx.n_samples
        if int(ad.get("n_lines", 4)) == 8:
            out = _householder8_fdn_forward(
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
            self._emit_fdn8(node, nid, il, ir, ol, or_, ad, ctx)
        else:
            self._emit_fdn4(node, nid, il, ir, ol, or_, ad, ctx)
        ctx.set_vars(node, (ol, or_))

    def _emit_fdn8(self, node, nid, il, ir, ol, or_, ad, ctx: JsfxEmitContext) -> None:
        pd_e = ctx.eel(ad.get("pre_delay_ms", 0.0))
        t60_e, damp_e, hp_e = ctx.eel(ad["rt60"]), ctx.eel(ad["damp_hz"]), ctx.eel(ad["hp_hz"])
        wid_e = ctx.eel(ad["width"])
        wet_e = ctx.eel(ad.get("wet_db", 0.0))
        lpf_e = ctx.eel(ad.get("fdn_lpf_hz", 20000.0))
        er_e = ctx.eel(ad.get("er_db", -60.0))
        pd_l_b = ctx.mem.alloc(4096)
        pd_r_b = ctx.mem.alloc(4096)
        fb = [ctx.mem.alloc(4096) for _ in range(8)]
        ctx.extra_init_lines.append(
            f"{nid}_pd_l = {pd_l_b}; {nid}_pd_r = {pd_r_b}; {nid}_pdw = 0; {nid}_fw = 0;"
        )
        ctx.extra_init_lines.append(" ".join(f"{nid}_b{k} = {fb[k]};" for k in range(8)))
        ctx.init_clr.append(
            f"{nid}_hp1l.bq_clr(); {nid}_hp2l.bq_clr(); {nid}_hp1r.bq_clr(); {nid}_hp2r.bq_clr(); "
            f"{nid}_lpl.bq_clr(); {nid}_lpr.bq_clr(); "
            + " ".join(f"{nid}_y{k} = 0.0;" for k in range(8))
        )
        er_s = (0.0113, 0.0157, 0.0199, 0.0241, 0.0293, 0.0351)
        ctx.update_lines.extend(
            [
                f"  {nid}_srs = sr_s / 44100.0;",
                "  "
                + " ".join(
                    f"{nid}_m{k} = max(1, floor({p}.0 * {nid}_srs + 0.5));"
                    for k, p in enumerate(_FDN8_BASE_PRIMES)
                ),
                "  "
                + " ".join(
                    f"{nid}_e{k} = max(1, floor({t} * sr_s + 0.5));" for k, t in enumerate(er_s)
                ),
                f"  {nid}_pds = min(max(({pd_e}) * 0.001 * sr_s, 0.0), 4090.0); {nid}_pd0 = floor({nid}_pds); {nid}_pdf = {nid}_pds - {nid}_pd0;",
                f"  {nid}_t60 = min(max({t60_e}, 0.25), 3.0);",
                "  "
                + " ".join(
                    f"{nid}_g{k} = 10.0 ^ (-3.0 * {nid}_m{k} / (sr_s * {nid}_t60));"
                    for k in range(8)
                ),
                f"  {nid}_dp = exp(-2.0 * $pi * min(max({damp_e}, 1500.0), 12000.0) / sr_s); {nid}_da = 1.0 - {nid}_dp;",
                f"  {nid}_hp1l.bq_set_hp({hp_e}, sr_s); {nid}_hp2l.bq_set_hp({hp_e}, sr_s); {nid}_hp1r.bq_set_hp({hp_e}, sr_s); {nid}_hp2r.bq_set_hp({hp_e}, sr_s);",
                f"  {nid}_lpon = ({lpf_e}) < 19500.0;",
                f"  {nid}_lpon ? ({nid}_lpl.bq_set_lp(min(max({lpf_e}, 3000.0), 19500.0), sr_s); {nid}_lpr.bq_set_lp(min(max({lpf_e}, 3000.0), 19500.0), sr_s););",
                f"  {nid}_erg = ({er_e}) <= -59.5 ? 0.0 : (10.0 ^ (min(max({er_e}, -60.0), 0.0) / 20.0));",
                f"  {nid}_wid = min(max({wid_e}, 0.0), 1.5); {nid}_wg = 10.0 ^ (min(max({wet_e}, -40.0), 0.0) / 20.0);",
            ]
        )
        ctx.sample_lines.extend(
            [
                f"  {nid}_xl = {nid}_hp2l.bq_proc({nid}_hp1l.bq_proc({il})); {nid}_xr = {nid}_hp2r.bq_proc({nid}_hp1r.bq_proc({ir}));",
                f"  {nid}_lpon ? ({nid}_xl = {nid}_lpl.bq_proc({nid}_xl); {nid}_xr = {nid}_lpr.bq_proc({nid}_xr););",
                f"  {nid}_pd_l[{nid}_pdw] = {nid}_xl; {nid}_pd_r[{nid}_pdw] = {nid}_xr;",
                f"  {nid}_r0 = ({nid}_pdw - {nid}_pd0) & 4095; {nid}_r1 = ({nid}_pdw - {nid}_pd0 - 1) & 4095;",
                f"  {nid}_ul = {nid}_pd_l[{nid}_r0] * (1.0 - {nid}_pdf) + {nid}_pd_l[{nid}_r1] * {nid}_pdf;",
                f"  {nid}_ur = {nid}_pd_r[{nid}_r0] * (1.0 - {nid}_pdf) + {nid}_pd_r[{nid}_r1] * {nid}_pdf;",
                f"  {nid}_erg > 0.00001 ? (",
                f"    {nid}_t0 = {nid}_pd_l[({nid}_pdw - {nid}_e0) & 4095]; {nid}_t1 = {nid}_pd_r[({nid}_pdw - {nid}_e1) & 4095];",
                f"    {nid}_t2 = {nid}_pd_l[({nid}_pdw - {nid}_e2) & 4095]; {nid}_t3 = {nid}_pd_r[({nid}_pdw - {nid}_e3) & 4095];",
                f"    {nid}_t4 = {nid}_pd_l[({nid}_pdw - {nid}_e4) & 4095]; {nid}_t5 = {nid}_pd_r[({nid}_pdw - {nid}_e5) & 4095];",
                f"    {nid}_el = {nid}_erg * (0.42 * {nid}_t0 + 0.14 * {nid}_t1 + 0.30 * {nid}_t2 + 0.10 * {nid}_t3 + 0.22 * {nid}_t4 + 0.08 * {nid}_t5);",
                f"    {nid}_er = {nid}_erg * (0.14 * {nid}_t0 + 0.36 * {nid}_t1 + 0.10 * {nid}_t2 + 0.26 * {nid}_t3 + 0.08 * {nid}_t4 + 0.18 * {nid}_t5);",
                f"  ) : ({nid}_el = 0.0; {nid}_er = 0.0;);",
                f"  {nid}_pdw = ({nid}_pdw + 1) & 4095;",
            ]
        )
        for k in range(8):
            ctx.sample_lines.append(
                f"  {nid}_y{k} = {nid}_da * {nid}_g{k} * {nid}_b{k}[({nid}_fw - {nid}_m{k}) & 4095] + {nid}_dp * {nid}_y{k};"
            )
        ctx.sample_lines.append(
            f"  {nid}_hs = 0.25 * ({' + '.join(f'{nid}_y{k}' for k in range(8))}); {nid}_il = 0.5 * {nid}_ul; {nid}_ir = 0.5 * {nid}_ur;"
        )
        signs = ("+", "+", "-", "-", "+", "+", "-", "-")
        for k in range(8):
            inj = f"{nid}_il" if k % 2 == 0 else f"{nid}_ir"
            sg = "" if signs[k] == "+" else "-"
            ctx.sample_lines.append(
                f"  {nid}_b{k}[{nid}_fw] = {sg}{inj} + ({nid}_y{k} - {nid}_hs);"
            )
        ctx.sample_lines.extend(
            [
                f"  {nid}_fw = ({nid}_fw + 1) & 4095;",
                f"  {nid}_tl = 0.3535533905932738 * ({nid}_y0 + {nid}_y1 - {nid}_y2 + {nid}_y3 + {nid}_y4 - {nid}_y5 - {nid}_y6 - {nid}_y7) + {nid}_el;",
                f"  {nid}_tr = 0.3535533905932738 * ({nid}_y0 + {nid}_y1 + {nid}_y2 - {nid}_y3 - {nid}_y4 + {nid}_y5 - {nid}_y6 - {nid}_y7) + {nid}_er;",
                f"  {nid}_mm = 0.5 * ({nid}_tl + {nid}_tr); {nid}_ms = 0.5 * ({nid}_tl - {nid}_tr) * {nid}_wid;",
                f"  {ol} = {nid}_wg * ({nid}_mm + {nid}_ms); {or_} = {nid}_wg * ({nid}_mm - {nid}_ms);",
            ]
        )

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
            f"{nid}_p1 = 0.0; {nid}_p2 = 1.57079632679; {nid}_p3 = 3.14159265359;"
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
                f"    {nid}_p1 += {nid}_li1; {nid}_p1 > 6.28318530718 ? {nid}_p1 -= 6.28318530718; {nid}_p2 += {nid}_li2; {nid}_p2 > 6.28318530718 ? {nid}_p2 -= 6.28318530718; {nid}_p3 += {nid}_li3; {nid}_p3 > 6.28318530718 ? {nid}_p3 -= 6.28318530718;",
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
        damp_hz: Val | float = 3600.0,
        hp_hz: Val | float = 220.0,
        side_hp_hz: float = 250.0,
        width: Val | float = 0.70,
        pre_delay_ms: Val | float = 0.0,
        wet_db: Val | float = 0.0,
        fdn_lpf_hz: Val | float = 20000.0,
        er_db: Val | float = -60.0,
        name: str | None = None,
    ) -> Signal:
        if int(n_lines) not in (4, 8):
            raise ValueError(f"hadamard_fdn n_lines must be 4 or 8, got {n_lines}")
        inps = (x,) if gate_sig is None else (x, gate_sig)
        return self._add(
            "HadamardFDN",
            inps,
            (("stereo", max(s.pdc for s in inps), name or ""),),
            {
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
            },
            name=name,
        )[0]
