"""8-line Householder FDN engine (PyTorch closed-form Sherman-Morrison + EEL2 emitter).

Supports legacy 1-pole loop LPF + LR4 input filters (used by `fdn_depth`) as well as
Jot 1-pole high-shelf loop absorption, custom prime sets, 2-stage Schroeder input
allpass diffusion, 1-pole bilinear input filters, and allpass-interpolated tank modulation
(used by `hall_reverb` and `room_reverb`).
"""

from __future__ import annotations

import math
from typing import Any

import torch

from dsp_graph.core.graph import DspNode
from dsp_graph.ops.base import JsfxEmitContext

FDN8_BASE_PRIMES: tuple[int, ...] = (601, 709, 829, 977, 1151, 1361, 1607, 1889)
_FDN8_ER_TAP_MS: tuple[float, ...] = (11.3, 15.7, 19.9, 24.1, 29.3, 35.1)
_DIFF_L_44K: tuple[int, int] = (142, 263)
_DIFF_R_44K: tuple[int, int] = (167, 293)
_MOD_MULTS: tuple[float, ...] = (1.0, 1.13, 0.87, 1.29, 0.93, 1.07, 0.81, 1.19)
_FDN8_GRID_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}


def householder8_fdn_forward(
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
    primes: tuple[int, ...] = FDN8_BASE_PRIMES,
    rt60_hi: torch.Tensor | None = None,
    in_diff_g: float = 0.0,
    in_filter_mode: str = "lr4",
) -> torch.Tensor:
    """Closed-form Sherman-Morrison O(N log N) 8-line Householder FDN + ERs."""
    n_samps = sig.shape[-1]
    dev, dt = sig.device, sig.dtype
    sr_f = float(sr)
    sr_scale = sr_f / 44100.0
    t60_val = float(decay_s.detach().item())
    tail_samps = math.ceil(max(0.5, min(6.0, t60_val * 1.35)) * sr_f)
    n_fft = 1 << (max(1, n_samps + tail_samps) - 1).bit_length()
    gk = (n_fft, str(dev), dt, primes, round(sr_f))
    grid = _FDN8_GRID_CACHE.get(gk)
    if grid is None:
        delays = torch.tensor(
            [max(1, math.floor(p * sr_scale + 0.5)) for p in primes],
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

    t60 = decay_s.clamp(0.15, 12.0)
    f_damp = hf_damp_hz.clamp(800.0, min(14000.0, 0.45 * sr_f))
    f_hp = lf_hp_hz.clamp(15.0, 0.45 * sr_f)
    width = stereo_width.clamp(0.0, 1.5)
    wet_g = torch.pow(10.0, wet_db.clamp(-40.0, 12.0) / 20.0)

    if in_filter_mode == "1pole":
        kh = (math.pi / sr_f) * f_hp
        bh0 = 1.0 / (1.0 + kh)
        ah1 = (kh - 1.0) / (1.0 + kh)
        h_in = (bh0 * (1.0 - z_inv)) / (1.0 + ah1 * z_inv)
        if float(fdn_lpf_hz.detach().item()) < 19500.0 or fdn_lpf_hz.requires_grad:
            f_lp = fdn_lpf_hz.clamp(500.0, min(19500.0, 0.45 * sr_f))
            kl = (math.pi / sr_f) * f_lp
            bl0 = kl / (1.0 + kl)
            al1 = (kl - 1.0) / (1.0 + kl)
            use_lp = (fdn_lpf_hz < 19500.0).to(dt)
            h_lp_in = (bl0 * (1.0 + z_inv)) / (1.0 + al1 * z_inv)
            h_in = h_in * (1.0 - use_lp + use_lp * h_lp_in)
    else:
        w0 = 2.0 * math.pi * f_hp / sr_f
        cw, sw = torch.cos(w0), torch.sin(w0)
        alpha = sw * math.sqrt(0.5)
        a0 = 1.0 + alpha
        b0, b1 = (0.5 * (1.0 + cw)) / a0, -(1.0 + cw) / a0
        a1, a2 = (-2.0 * cw) / a0, (1.0 - alpha) / a0
        h_hp1 = (b0 + b1 * z_inv + b0 * z_inv2) / (1.0 + a1 * z_inv + a2 * z_inv2)
        h_in = h_hp1 * h_hp1
        if float(fdn_lpf_hz.detach().item()) < 19500.0:
            f_lp = fdn_lpf_hz.clamp(3000.0, min(19500.0, 0.45 * sr_f))
            wl = 2.0 * math.pi * f_lp / sr_f
            cwl, swl = torch.cos(wl), torch.sin(wl)
            allp = swl * math.sqrt(0.5)
            a0l = 1.0 + allp
            bl0, bl1 = (0.5 * (1.0 - cwl)) / a0l, (1.0 - cwl) / a0l
            al1, al2 = (-2.0 * cwl) / a0l, (1.0 - allp) / a0l
            h_in = h_in * ((bl0 + bl1 * z_inv + bl0 * z_inv2) / (1.0 + al1 * z_inv + al2 * z_inv2))

    pd_samps = (pre_delay_ms * 0.001 * sr_f).clamp(0.0, 4090.0)
    d0 = torch.floor(pd_samps).detach()
    frac = pd_samps - d0
    ph_pd = -d0 * omega
    h_pd = torch.complex(torch.cos(ph_pd), torch.sin(ph_pd)) * ((1.0 - frac) + frac * z_inv)

    h_dif_l = torch.ones_like(z_inv)
    h_dif_r = torch.ones_like(z_inv)
    if in_diff_g > 1e-6:
        dg = float(in_diff_g)
        for d_44 in _DIFF_L_44K:
            dm = max(1, math.floor(d_44 * sr_scale + 0.5))
            zd = torch.complex(torch.cos(-dm * omega), torch.sin(-dm * omega))
            h_dif_l = h_dif_l * ((dg + zd) / (1.0 + dg * zd))
        for d_44 in _DIFF_R_44K:
            dm = max(1, math.floor(d_44 * sr_scale + 0.5))
            zd = torch.complex(torch.cos(-dm * omega), torch.sin(-dm * omega))
            h_dif_r = h_dif_r * ((dg + zd) / (1.0 + dg * zd))

    g_lo = torch.pow(10.0, -3.0 * delays / (sr_f * t60))
    damp_p = torch.exp(-2.0 * math.pi * f_damp / sr_f)
    h_damp = (1.0 - damp_p) / (1.0 - damp_p * z_inv)
    if rt60_hi is not None:
        t60_h = rt60_hi.clamp(0.05, 16.0)
        g_hi = torch.pow(10.0, -3.0 * delays / (sr_f * t60_h)).clamp(max=0.998)
        s_hi = g_hi / g_lo.clamp(min=1e-6)
        h_abs = g_lo[:, None] * (h_damp[None, :] + s_hi[:, None] * (1.0 - h_damp[None, :]))
        lam = h_abs * z_m
    else:
        lam = (g_lo[:, None] * h_damp[None, :]) * z_m
    r = lam / (1.0 - lam)

    inv_denom = 0.25 / (1.0 + 0.25 * r.sum(dim=0))
    c_cx = c_mat.to(dtype=r.dtype)
    cr = torch.matmul(c_cx, r)
    rb_l = r * b_l[:, None]
    rb_r = r * b_r[:, None]
    t_l = torch.matmul(c_cx, rb_l) - (rb_l.sum(dim=0) * inv_denom)[None, :] * cr
    t_r = torch.matmul(c_cx, rb_r) - (rb_r.sum(dim=0) * inv_denom)[None, :] * cr
    c_ll = h_pd * h_dif_l * t_l[0]
    c_lr = h_pd * h_dif_r * t_r[0]
    c_rl = h_pd * h_dif_l * t_l[1]
    c_rr = h_pd * h_dif_r * t_r[1]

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


def emit_fdn8_jsfx(
    node: DspNode,
    nid: str,
    il: str,
    ir: str,
    ol: str,
    or_: str,
    ad: dict[str, Any],
    ctx: JsfxEmitContext,
) -> None:
    """Emit sample-rate EEL2 code for 8-line Householder FDN."""
    del node
    primes = tuple(int(p) for p in ad.get("primes", FDN8_BASE_PRIMES))
    has_jot = ad.get("rt60_hi") is not None
    in_diff_g = float(ad.get("in_diff_g", 0.0))
    mod_depth = float(ad.get("mod_depth", 0.0))
    mod_rate = float(ad.get("mod_rate_hz", 0.85))
    in_fmode = str(ad.get("in_filter_mode", "lr4"))

    buf_len = 8192 if max(primes) > 1900 else 4096
    buf_mask = buf_len - 1

    pd_e = ctx.eel(ad.get("pre_delay_ms", 0.0))
    t60_e, damp_e, hp_e = ctx.eel(ad["rt60"]), ctx.eel(ad["damp_hz"]), ctx.eel(ad["hp_hz"])
    wid_e = ctx.eel(ad["width"])
    wet_e = ctx.eel(ad.get("wet_db", 0.0))
    lpf_e = ctx.eel(ad.get("fdn_lpf_hz", 20000.0))
    er_e = ctx.eel(ad.get("er_db", -60.0))
    t60h_e = ctx.eel(ad["rt60_hi"]) if has_jot else ""

    pd_l_b = ctx.mem.alloc(4096)
    pd_r_b = ctx.mem.alloc(4096)
    fb = [ctx.mem.alloc(buf_len) for _ in range(8)]
    ctx.extra_init_lines.append(
        f"{nid}_pd_l = {pd_l_b}; {nid}_pd_r = {pd_r_b}; {nid}_pdw = 0; {nid}_fw = 0;"
    )
    ctx.extra_init_lines.append(" ".join(f"{nid}_b{k} = {fb[k]};" for k in range(8)))

    if in_diff_g > 1e-6:
        dbufs = [ctx.mem.alloc(1024) for _ in range(4)]
        ctx.extra_init_lines.append(
            f"{nid}_dl0 = {dbufs[0]}; {nid}_dl1 = {dbufs[1]}; "
            f"{nid}_dr0 = {dbufs[2]}; {nid}_dr1 = {dbufs[3]}; {nid}_dw = 0;"
        )

    clr_parts: list[str] = []
    if in_fmode == "1pole":
        clr_parts.append(
            f"{nid}_hxl = 0.0; {nid}_hyl = 0.0; {nid}_hxr = 0.0; {nid}_hyr = 0.0; "
            f"{nid}_lxl = 0.0; {nid}_lyl = 0.0; {nid}_lxr = 0.0; {nid}_lyr = 0.0;"
        )
    else:
        clr_parts.append(
            f"{nid}_hp1l.bq_clr(); {nid}_hp2l.bq_clr(); {nid}_hp1r.bq_clr(); {nid}_hp2r.bq_clr(); "
            f"{nid}_lpl.bq_clr(); {nid}_lpr.bq_clr();"
        )
    clr_parts.append(" ".join(f"{nid}_y{k} = 0.0;" for k in range(8)))
    if has_jot:
        clr_parts.append(" ".join(f"{nid}_lp{k} = 0.0;" for k in range(8)))
    if mod_depth > 1e-6:
        clr_parts.append(
            " ".join(f"{nid}_mp{k} = {k * (2.0 * math.pi / 8.0):.6f};" for k in range(8))
        )
    ctx.init_clr.append(" ".join(clr_parts))

    er_s = (0.0113, 0.0157, 0.0199, 0.0241, 0.0293, 0.0351)
    upd = [
        f"  {nid}_srs = sr_s / 44100.0;",
        "  "
        + " ".join(
            f"{nid}_m{k} = max(1, floor({p}.0 * {nid}_srs + 0.5));" for k, p in enumerate(primes)
        ),
        "  "
        + " ".join(f"{nid}_e{k} = max(1, floor({t} * sr_s + 0.5));" for k, t in enumerate(er_s)),
        f"  {nid}_pds = min(max(({pd_e}) * 0.001 * sr_s, 0.0), 4090.0); {nid}_pd0 = floor({nid}_pds); {nid}_pdf = {nid}_pds - {nid}_pd0;",
        f"  {nid}_t60 = min(max({t60_e}, 0.15), 12.0);",
        "  "
        + " ".join(
            f"{nid}_g{k} = 10.0 ^ (-3.0 * {nid}_m{k} / (sr_s * {nid}_t60));" for k in range(8)
        ),
        f"  {nid}_dp = exp(-2.0 * $pi * min(max({damp_e}, 800.0), 14000.0) / sr_s); {nid}_da = 1.0 - {nid}_dp;",
    ]
    if has_jot:
        upd.append(f"  {nid}_t60h = min(max({t60h_e}, 0.05), 16.0);")
        upd.append(
            "  "
            + " ".join(
                f"{nid}_sh{k} = min(0.998, 10.0 ^ (-3.0 * {nid}_m{k} / (sr_s * {nid}_t60h))) / max({nid}_g{k}, 0.000001);"
                for k in range(8)
            )
        )
    if in_diff_g > 1e-6:
        upd.append(
            f"  {nid}_dm0 = max(1, min(1020, floor({_DIFF_L_44K[0]}.0 * {nid}_srs + 0.5))); "
            f"{nid}_dm1 = max(1, min(1020, floor({_DIFF_L_44K[1]}.0 * {nid}_srs + 0.5))); "
            f"{nid}_dm2 = max(1, min(1020, floor({_DIFF_R_44K[0]}.0 * {nid}_srs + 0.5))); "
            f"{nid}_dm3 = max(1, min(1020, floor({_DIFF_R_44K[1]}.0 * {nid}_srs + 0.5)));"
        )
    if mod_depth > 1e-6:
        upd.append(
            "  "
            + " ".join(
                f"{nid}_mi{k} = {2.0 * math.pi * mod_rate * _MOD_MULTS[k]:.8f} / sr_s;"
                for k in range(8)
            )
        )
    if in_fmode == "1pole":
        upd.extend(
            [
                f"  {nid}_kh = $pi * min(max({hp_e}, 15.0), 0.45 * sr_s) / sr_s;",
                f"  {nid}_bhp = 1.0 / (1.0 + {nid}_kh); {nid}_ahp = (1.0 - {nid}_kh) / (1.0 + {nid}_kh);",
                f"  {nid}_lpon = ({lpf_e}) < 19500.0;",
                f"  {nid}_kl = $pi * min(max({lpf_e}, 500.0), 0.45 * sr_s) / sr_s;",
                f"  {nid}_blp = {nid}_kl / (1.0 + {nid}_kl); {nid}_alp = (1.0 - {nid}_kl) / (1.0 + {nid}_kl);",
            ]
        )
    else:
        upd.extend(
            [
                f"  {nid}_hp1l.bq_set_hp({hp_e}, sr_s); {nid}_hp2l.bq_set_hp({hp_e}, sr_s); {nid}_hp1r.bq_set_hp({hp_e}, sr_s); {nid}_hp2r.bq_set_hp({hp_e}, sr_s);",
                f"  {nid}_lpon = ({lpf_e}) < 19500.0;",
                f"  {nid}_lpon ? ({nid}_lpl.bq_set_lp(min(max({lpf_e}, 3000.0), 19500.0), sr_s); {nid}_lpr.bq_set_lp(min(max({lpf_e}, 3000.0), 19500.0), sr_s););",
            ]
        )
    upd.extend(
        [
            f"  {nid}_erg = ({er_e}) <= -59.5 ? 0.0 : (10.0 ^ (min(max({er_e}, -60.0), 0.0) / 20.0));",
            f"  {nid}_wid = min(max({wid_e}, 0.0), 1.5); {nid}_wg = 10.0 ^ (min(max({wet_e}, -40.0), 12.0) / 20.0);",
        ]
    )
    ctx.update_lines.extend(upd)

    if in_fmode == "1pole":
        ctx.sample_lines.extend(
            [
                f"  {nid}_hyl = {nid}_bhp * ({il} - {nid}_hxl) + {nid}_ahp * {nid}_hyl; {nid}_hxl = {il};",
                f"  {nid}_hyr = {nid}_bhp * ({ir} - {nid}_hxr) + {nid}_ahp * {nid}_hyr; {nid}_hxr = {ir};",
                f"  {nid}_lpon ? (",
                f"    {nid}_lyl = {nid}_blp * ({nid}_hyl + {nid}_lxl) + {nid}_alp * {nid}_lyl; {nid}_lxl = {nid}_hyl; {nid}_xl = {nid}_lyl;",
                f"    {nid}_lyr = {nid}_blp * ({nid}_hyr + {nid}_lxr) + {nid}_alp * {nid}_lyr; {nid}_lxr = {nid}_hyr; {nid}_xr = {nid}_lyr;",
                f"  ) : ({nid}_xl = {nid}_hyl; {nid}_xr = {nid}_hyr;);",
            ]
        )
    else:
        ctx.sample_lines.extend(
            [
                f"  {nid}_xl = {nid}_hp2l.bq_proc({nid}_hp1l.bq_proc({il})); {nid}_xr = {nid}_hp2r.bq_proc({nid}_hp1r.bq_proc({ir}));",
                f"  {nid}_lpon ? ({nid}_xl = {nid}_lpl.bq_proc({nid}_xl); {nid}_xr = {nid}_lpr.bq_proc({nid}_xr););",
            ]
        )

    ctx.sample_lines.extend(
        [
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

    if in_diff_g > 1e-6:
        dg_s = f"{in_diff_g:.6f}"
        ctx.sample_lines.extend(
            [
                f"  {nid}_rd = {nid}_dl0[({nid}_dw - {nid}_dm0) & 1023]; {nid}_dv = {nid}_ul - {dg_s} * {nid}_rd; {nid}_dl0[{nid}_dw] = {nid}_dv; {nid}_ul = {nid}_rd + {dg_s} * {nid}_dv;",
                f"  {nid}_rd = {nid}_dl1[({nid}_dw - {nid}_dm1) & 1023]; {nid}_dv = {nid}_ul - {dg_s} * {nid}_rd; {nid}_dl1[{nid}_dw] = {nid}_dv; {nid}_ul = {nid}_rd + {dg_s} * {nid}_dv;",
                f"  {nid}_rd = {nid}_dr0[({nid}_dw - {nid}_dm2) & 1023]; {nid}_dv = {nid}_ur - {dg_s} * {nid}_rd; {nid}_dr0[{nid}_dw] = {nid}_dv; {nid}_ur = {nid}_rd + {dg_s} * {nid}_dv;",
                f"  {nid}_rd = {nid}_dr1[({nid}_dw - {nid}_dm3) & 1023]; {nid}_dv = {nid}_ur - {dg_s} * {nid}_rd; {nid}_dr1[{nid}_dw] = {nid}_dv; {nid}_ur = {nid}_rd + {dg_s} * {nid}_dv;",
                f"  {nid}_dw = ({nid}_dw + 1) & 1023;",
            ]
        )

    for k in range(8):
        if mod_depth > 1e-6:
            ctx.sample_lines.extend(
                [
                    f"  {nid}_mp{k} += {nid}_mi{k}; {nid}_mp{k} >= 2.0 * $pi ? {nid}_mp{k} -= 2.0 * $pi;",
                    f"  {nid}_df = {nid}_m{k} + {mod_depth:.4f} * sin({nid}_mp{k}); {nid}_di = floor({nid}_df); {nid}_fr = {nid}_df - {nid}_di;",
                    f"  {nid}_s0 = {nid}_b{k}[({nid}_fw - {nid}_di + 1) & {buf_mask}]; {nid}_s1 = {nid}_b{k}[({nid}_fw - {nid}_di) & {buf_mask}];",
                    f"  {nid}_s2 = {nid}_b{k}[({nid}_fw - {nid}_di - 1) & {buf_mask}]; {nid}_s3 = {nid}_b{k}[({nid}_fw - {nid}_di - 2) & {buf_mask}];",
                    f"  {nid}_c1 = 0.5 * ({nid}_s2 - {nid}_s0); {nid}_c2 = {nid}_s0 - 2.5 * {nid}_s1 + 2.0 * {nid}_s2 - 0.5 * {nid}_s3;",
                    f"  {nid}_c3 = 0.5 * ({nid}_s3 - {nid}_s0) + 1.5 * ({nid}_s1 - {nid}_s2);",
                    f"  {nid}_rd = (({nid}_c3 * {nid}_fr + {nid}_c2) * {nid}_fr + {nid}_c1) * {nid}_fr + {nid}_s1;",
                ]
            )
            rd_expr = f"{nid}_rd"
        else:
            rd_expr = f"{nid}_b{k}[({nid}_fw - {nid}_m{k}) & {buf_mask}]"

        if has_jot:
            ctx.sample_lines.append(
                f"  {nid}_lp{k} = {nid}_da * {rd_expr} + {nid}_dp * {nid}_lp{k}; "
                f"{nid}_y{k} = {nid}_g{k} * ({nid}_lp{k} + {nid}_sh{k} * ({rd_expr} - {nid}_lp{k}));"
            )
        else:
            ctx.sample_lines.append(
                f"  {nid}_y{k} = {nid}_da * {nid}_g{k} * {rd_expr} + {nid}_dp * {nid}_y{k};"
            )

    ctx.sample_lines.append(
        f"  {nid}_hs = 0.25 * ({' + '.join(f'{nid}_y{k}' for k in range(8))}); {nid}_il = 0.5 * {nid}_ul; {nid}_ir = 0.5 * {nid}_ur;"
    )
    signs = ("+", "+", "-", "-", "+", "+", "-", "-")
    for k in range(8):
        inj = f"{nid}_il" if k % 2 == 0 else f"{nid}_ir"
        sg = "" if signs[k] == "+" else "-"
        ctx.sample_lines.append(f"  {nid}_b{k}[{nid}_fw] = {sg}{inj} + ({nid}_y{k} - {nid}_hs);")
    ctx.sample_lines.extend(
        [
            f"  {nid}_fw = ({nid}_fw + 1) & {buf_mask};",
            f"  {nid}_tl = {1.0 / math.sqrt(8.0):.16g} * ({nid}_y0 + {nid}_y1 - {nid}_y2 + {nid}_y3 + {nid}_y4 - {nid}_y5 - {nid}_y6 - {nid}_y7) + {nid}_el;",
            f"  {nid}_tr = {1.0 / math.sqrt(8.0):.16g} * ({nid}_y0 + {nid}_y1 + {nid}_y2 - {nid}_y3 - {nid}_y4 + {nid}_y5 - {nid}_y6 - {nid}_y7) + {nid}_er;",
            f"  {nid}_mm = 0.5 * ({nid}_tl + {nid}_tr); {nid}_ms = 0.5 * ({nid}_tl - {nid}_tr) * {nid}_wid;",
            f"  {ol} = {nid}_wg * ({nid}_mm + {nid}_ms); {or_} = {nid}_wg * ({nid}_mm - {nid}_ms);",
        ]
    )
