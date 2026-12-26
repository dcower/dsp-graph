"""Waveshaper curve definitions registered into `dsp_graph.ops.waveshapers`."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.kernels.shapers import (
    even_quad_f0,
    fast_tanh,
    shockley_diode_clip,
    soft_knee_clip,
)
from dsp_graph.ops.waveshapers import register_shaper


def _t_even_quad(z, ad, ctx, *, env_sig=None):
    del env_sig
    drv = ctx.eval_val(ad.get("drive", 1.0))
    return even_quad_f0(z * drv) / drv.clamp(min=1e-4)


def _j_even_quad(ad, ctx, *, nid, pairs, lines, **_):
    del nid
    drv = ctx.eel(ad.get("drive", 1.0))
    lines.extend(f"  {yo} = even_f0({xi} * {drv}) / max({drv}, 0.0001);" for xi, yo, _ in pairs)


def _t_fast_tanh(z, ad, ctx, *, env_sig=None):
    del env_sig
    drv = ctx.eval_val(ad.get("drive", 1.0))
    return fast_tanh(z * drv) / drv.clamp(min=1e-4)


def _j_fast_tanh(ad, ctx, *, nid, pairs, lines, **_):
    del nid
    drv = ctx.eel(ad.get("drive", 1.0))
    lines.extend(f"  {yo} = fast_tanh({xi} * {drv}) / max({drv}, 0.0001);" for xi, yo, _ in pairs)


def _t_asym_tanh(z, ad, ctx, *, env_sig=None):
    del env_sig
    drv = ctx.eval_val(ad.get("drive", 1.0))
    bias = ctx.eval_val(ad.get("bias", 0.0))
    bias_th = fast_tanh(bias)
    if "norm" in ad:
        norm = ctx.eval_val(ad["norm"])
    else:
        denom = torch.clamp(drv * torch.clamp(1.0 - bias_th * bias_th, min=0.25), min=1e-4)
        norm = 1.0 / denom
    return (fast_tanh(z * drv + bias) - bias_th) * norm


def _j_asym_tanh(ad, ctx, *, nid, pairs, lines, **_):
    drv = ctx.eel(ad.get("drive", 1.0))
    bias = ctx.eel(ad.get("bias", 0.0))
    ctx.update_lines.append(f"  {nid}_bth = fast_tanh({bias});")
    if "norm" in ad:
        nrm = ctx.eel(ad["norm"])
    else:
        nrm = f"(1.0 / max({drv} * max(1.0 - {nid}_bth * {nid}_bth, 0.25), 0.0001))"
    ctx.update_lines.append(f"  {nid}_nrm = {nrm};")
    lines.extend(
        f"  {yo} = (fast_tanh({xi} * {drv} + {bias}) - {nid}_bth) * {nid}_nrm;"
        for xi, yo, _ in pairs
    )


def _t_fet_warm(z, ad, ctx, *, env_sig=None):
    del env_sig
    k = ctx.eval_val(ad["k"])
    xc = torch.clamp(z, -2.0, 2.0)
    return xc + k * (xc * xc) - 0.12 * k * (xc * xc * xc)


def _j_fet_warm(ad, ctx, *, nid, pairs, lines, **_):
    k_e = ctx.eel(ad["k"])
    for xi, yo, suf in pairs:
        c = f"{nid}_c{suf}"
        lines.append(f"  {c} = max(-2.0, min(2.0, {xi}));")
        lines.append(f"  {yo} = {c} + {k_e} * ({c} * {c}) - 0.12 * {k_e} * ({c} * {c} * {c});")


def _t_quad_warm(z, ad, ctx, *, env_sig=None):
    del env_sig
    k = ctx.eval_val(ad["k"])
    xc = torch.clamp(z, -2.0, 2.0)
    return xc + k * (xc * xc)


def _j_quad_warm(ad, ctx, *, nid, pairs, lines, **_):
    k_e = ctx.eel(ad["k"])
    for xi, yo, suf in pairs:
        c = f"{nid}_c{suf}"
        lines.append(f"  {c} = max(-2.0, min(2.0, {xi}));")
        lines.append(f"  {yo} = {c} + {k_e} * ({c} * {c});")


def _t_soft_rect(z, ad, ctx, *, env_sig=None):
    del ctx, env_sig
    eps = float(ad.get("eps", 4e-6))
    return torch.sqrt(z * z + eps) - math.sqrt(eps)


def _j_soft_rect(ad, ctx, *, nid, pairs, lines, **_):
    del ctx, nid
    eps = float(ad.get("eps", 4e-6))
    eps_e = fmt_num(eps)
    sq_e = fmt_num(math.sqrt(eps))
    lines.extend(f"  {yo} = sqrt({xi} * {xi} + {eps_e}) - {sq_e};" for xi, yo, _ in pairs)


def _t_norm_odd_tanh(z, ad, ctx, *, env_sig=None):
    if env_sig is None:
        raise ValueError("norm_odd_tanh requires env_sig")
    drv = ctx.eval_val(ad.get("drive", 2.8))
    lin_k = ctx.eval_val(ad.get("lin_k", 0.72))
    h_env = torch.clamp(env_sig, min=float(ad.get("env_floor", 0.04)))
    hn = z / h_env
    return (fast_tanh(hn * drv) - lin_k * hn) * h_env


def _j_norm_odd_tanh(ad, ctx, *, nid, pairs, env_var, lines, **_):
    if env_var is None:
        raise ValueError("norm_odd_tanh requires env_var in JSFX emitter")
    drv = ctx.eel(ad.get("drive", 2.8))
    lk = ctx.eel(ad.get("lin_k", 0.72))
    env_fl = fmt_num(float(ad.get("env_floor", 0.04)))
    lines.append(f"  {nid}_he = max({env_var}, {env_fl});")
    for xi, yo, suf in pairs:
        lines.append(f"  {nid}_hn{suf} = {xi} / {nid}_he;")
        lines.append(
            f"  {yo} = (fast_tanh({nid}_hn{suf} * {drv}) - {lk} * {nid}_hn{suf}) * {nid}_he;"
        )


def _t_loudness_shaper_poly(z, ad, ctx, *, env_sig=None):
    del env_sig
    c_v = torch.clamp(ctx.eval_val(ad["curve"]) * 0.01, -0.5, 0.5)
    eff = ctx.eval_val(ad["eff"])
    inf_a = 1.5 + c_v
    inf_b = -2.0 * c_v
    inf_c = c_v - 0.5
    inf_d = 0.0625 - 0.25 * c_v + 0.25 * c_v * c_v
    ax = torch.abs(z)
    omx = 1.0 - ax
    y_in = ax * (inf_a + ax * (inf_b + inf_c * ax)) - inf_d * ax * ax * omx * omx
    dx = F.relu(ax - 1.0)
    y_soft = 1.0 + 0.5 * (dx * dx) / (0.5 + dx)
    y_over = torch.where(ctx.eval_val(ad.get("clip_0db", 0.0)) >= 0.5, torch.ones_like(ax), y_soft)
    return z + eff * (torch.sign(z) * torch.where(ax <= 1.0, y_in, y_over) - z)


def _j_loudness_shaper_poly(ad, ctx, *, nid, pairs, lines, **_):
    cv = ctx.eel(ad["curve"])
    eff = ctx.eel(ad["eff"])
    clp = ctx.eel(ad.get("clip_0db", 0.0))
    ctx.update_lines.extend(
        [
            f"  {nid}_cv = max(-0.5, min(0.5, {cv} * 0.01));",
            f"  {nid}_A = 1.5 + {nid}_cv; {nid}_B = -2.0 * {nid}_cv; {nid}_C = {nid}_cv - 0.5;",
            f"  {nid}_D = 0.0625 - 0.25 * {nid}_cv + 0.25 * {nid}_cv * {nid}_cv;",
        ]
    )
    for xi, yo, _ in pairs:
        lines.append(
            f"  {yo} = loudness_shaper_fn({xi}, {eff}, {nid}_A, {nid}_B, {nid}_C, {nid}_D, {clp});"
        )


def _t_asym_tanh_clip(z, ad, ctx, *, env_sig=None):
    del env_sig
    sat_amt = ctx.eval_val(ad["sat_amt"])
    sat_drv = ctx.eval_val(ad["sat_drv"])
    sat_bias = ctx.eval_val(ad["sat_bias"])
    sat_bias_th = fast_tanh(sat_bias)
    sat_denom = torch.clamp(
        sat_drv * torch.clamp(1.0 - sat_bias_th * sat_bias_th, min=0.25), min=1e-4
    )
    sat_norm = 1.0 / sat_denom
    ceil_v = ctx.eval_val(ad["clip_ceil"])
    z_sat = (1.0 - sat_amt) * z + sat_amt * (
        (fast_tanh(z * sat_drv + sat_bias) - sat_bias_th) * sat_norm
    )
    knee_v = ceil_v * float(ad.get("knee_ratio", 0.82))
    return z_sat + ctx.eval_val(ad["clip_blend"]) * (soft_knee_clip(z_sat, ceil_v, knee_v) - z_sat)


def _j_asym_tanh_clip(ad, ctx, *, nid, pairs, lines, **_):
    sat_amt = ctx.eel(ad["sat_amt"])
    sat_drv = ctx.eel(ad["sat_drv"])
    sat_bias = ctx.eel(ad["sat_bias"])
    ceil_e = ctx.eel(ad["clip_ceil"])
    clip_blend = ctx.eel(ad["clip_blend"])
    kr_s = fmt_num(float(ad.get("knee_ratio", 0.82)))
    ctx.update_lines.extend(
        [
            f"  {nid}_sat_th = fast_tanh({sat_bias});",
            (
                f"  {nid}_sat_norm = 1.0 / max({sat_drv} * "
                f"max(1.0 - {nid}_sat_th * {nid}_sat_th, 0.25), 0.0001);"
            ),
            f"  {nid}_knee = {ceil_e} * {kr_s};",
        ]
    )
    for xi, yo, suf in pairs:
        zs = f"{nid}_zs{suf}"
        lines.append(
            f"  {zs} = (1.0 - {sat_amt}) * {xi} + {sat_amt} * "
            f"((fast_tanh({xi} * {sat_drv} + {sat_bias}) - {nid}_sat_th) * {nid}_sat_norm);"
        )
        lines.append(
            f"  {yo} = {zs} + {clip_blend} * (soft_knee_clip({zs}, {ceil_e}, {nid}_knee) - {zs});"
        )


def _t_soft_knee_clip(z, ad, ctx, *, env_sig=None):
    del env_sig
    ceil_v = ctx.eval_val(ad["ceil"])
    y_c = soft_knee_clip(z, ceil_v, ceil_v * ctx.eval_val(ad.get("knee_ratio", 0.82)))
    if "blend" in ad:
        return z + ctx.eval_val(ad["blend"]) * (y_c - z)
    return y_c


def _t_quad_knee_clip(z, ad, ctx, *, env_sig=None):
    del env_sig
    cl = ctx.eval_val(ad.get("ceil", 1.0))
    kn = cl * ctx.eval_val(ad.get("knee_ratio", 0.5))
    ax = torch.abs(z)
    sat = 2.0 * cl - kn
    head = torch.clamp(cl - kn, min=1e-4)
    d = torch.clamp(sat - ax, min=0.0)
    yq = cl - (d * d) / (4.0 * head)
    mag = torch.where(ax <= kn, ax, torch.where(ax >= sat, cl, yq))
    return torch.sign(z) * mag


def _j_quad_knee_clip(ad, ctx, *, nid, pairs, lines, **_):
    cl = ctx.eel(ad.get("ceil", 1.0))
    kr = ctx.eel(ad.get("knee_ratio", 0.5))
    ctx.update_lines.extend(
        [
            f"  {nid}_cl = {cl}; {nid}_kn = {nid}_cl * {kr};",
            f"  {nid}_sat = 2.0 * {nid}_cl - {nid}_kn;",
            f"  {nid}_inv4h = 0.25 / max({nid}_cl - {nid}_kn, 0.0001);",
        ]
    )
    for xi, yo, _ in pairs:
        lines.append(
            f"  {yo} = quad_knee_clip_r({xi}, {nid}_cl, {nid}_kn, {nid}_sat, {nid}_inv4h);"
        )


def _j_soft_knee_clip(ad, ctx, *, nid, pairs, lines, guarded=False, default_knee_ratio=None, **_):
    cl = ctx.eel(ad["ceil"])
    dkr = (0.70 if guarded else 0.82) if default_knee_ratio is None else default_knee_ratio
    kr = ctx.eel(ad.get("knee_ratio", dkr))
    if guarded:
        bl = ctx.eel(ad["blend"]) if "blend" in ad else "1.0"
        ctx.update_lines.append(f"  {nid}_cl = {cl}; {nid}_kn = {cl} * {kr};")
        for xi, yo, _ in pairs:
            lines.append(
                f"  {yo} = ({bl} > 0.0001) ? "
                f"({xi} + {bl} * (soft_knee_clip({xi}, {nid}_cl, {nid}_kn) - {xi})) : {xi};"
            )
    elif "blend" in ad:
        bl = ctx.eel(ad["blend"])
        for xi, yo, _ in pairs:
            lines.append(
                f"  {yo} = {xi} + {bl} * (soft_knee_clip({xi}, {cl}, {cl} * {kr}) - {xi});"
            )
    else:
        for xi, yo, _ in pairs:
            lines.append(f"  {yo} = soft_knee_clip({xi}, {cl}, {cl} * {kr});")


def _t_cheb_23(z, ad, ctx, *, env_sig=None):
    if env_sig is None:
        raise ValueError("cheb_23 requires env_sig")
    a2_w = ctx.eval_val(ad.get("a2_w", 0.70))
    env = torch.sqrt(torch.clamp(env_sig, min=1e-12))
    u = torch.clamp(z / (env * 1.41421356 + 3e-4), -1.35, 1.35)
    u2 = u * u
    raw_h = (a2_w * (2.0 * u2) + (1.0 - a2_w) * (u * (4.0 * u2 - 3.0))) * env
    return torch.where(env > 1e-5, raw_h, torch.zeros_like(raw_h))


def _j_cheb_23(ad, ctx, *, nid, pairs, env_var, lines, **_):
    if env_var is None:
        raise ValueError("cheb_23 requires env_var in JSFX emitter")
    a2w = ctx.eel(ad.get("a2_w", 0.70))
    lines.append(f"  {nid}_ev = sqrt(max({env_var}, 0.000000000001));")
    for xi, yo, suf in pairs:
        u = f"{nid}_u{suf}"
        u2 = f"{nid}_u2{suf}"
        lines.extend(
            [
                f"  {nid}_ev > 0.00001 ? (",
                f"    {u} = max(-1.35, min(1.35, {xi} / ({nid}_ev * 1.41421356 + 0.0003)));",
                f"    {u2} = {u} * {u};",
                f"    {yo} = ({a2w} * (2.0 * {u2}) + (1.0 - {a2w}) * ({u} * (4.0 * {u2} - 3.0))) * {nid}_ev;",
                f"  ) : ({yo} = 0.0;);",
            ]
        )


def _t_asym_fet_triode(z, ad, ctx, *, env_sig=None):
    del env_sig
    drv = ctx.eval_val(ad["drive"])
    bias_dc = 0.14 * F.relu((drv - 1.0) * 0.5)
    bias_th = fast_tanh(bias_dc)
    sat_norm = 1.0 / torch.clamp(drv * torch.clamp(1.0 - bias_th * bias_th, min=0.40), min=1e-4)
    s_in = z * drv + 0.22 * (drv - 1.0) * z * torch.clamp(torch.abs(z), max=1.0) + bias_dc
    return (fast_tanh(s_in) - bias_th) * sat_norm


def _j_asym_fet_triode(ad, ctx, *, nid, pairs, lines, **_):
    drv = ctx.eel(ad["drive"])
    ctx.update_lines.extend(
        [
            f"  {nid}_drv = max(1.0, {drv}); {nid}_a2 = 0.22 * ({nid}_drv - 1.0);",
            f"  {nid}_bdc = 0.14 * max(0.0, ({nid}_drv - 1.0) * 0.5); {nid}_bth = fast_tanh({nid}_bdc);",
            f"  {nid}_nrm = 1.0 / max({nid}_drv * max(1.0 - {nid}_bth * {nid}_bth, 0.40), 0.0001);",
        ]
    )
    for xi, yo, _ in pairs:
        lines.append(
            f"  {yo} = (fast_tanh({xi} * {nid}_drv + "
            f"{nid}_a2 * {xi} * min(abs({xi}), 1.0) + {nid}_bdc) - {nid}_bth) * {nid}_nrm;"
        )


def _t_triode_tube(z, ad, ctx, *, env_sig=None):
    del env_sig
    drv = ctx.eval_val(ad["drive"])
    bias = ctx.eval_val(ad["bias"])
    k_even = ctx.eval_val(ad["k_even"])
    blend = ctx.eval_val(ad["blend"])
    bth = fast_tanh(bias)
    norm = 1.0 / torch.clamp(drv * torch.clamp(1.0 - bth * bth, min=0.25), min=1e-4)
    sat = (fast_tanh(drv * z + bias) - bth) * norm + k_even * even_quad_f0(z)
    return z + blend * (sat - z)


def _j_triode_tube(ad, ctx, *, nid, pairs, lines, guarded=False, **_):
    drv = ctx.eel(ad["drive"])
    bias = ctx.eel(ad["bias"])
    kev = ctx.eel(ad["k_even"])
    bl = ctx.eel(ad["blend"])
    ctx.update_lines.append(f"  {nid}_bth = fast_tanh({bias});")
    ctx.update_lines.append(
        f"  {nid}_nrm = 1.0 / max({drv} * max(1.0 - {nid}_bth * {nid}_bth, 0.25), 0.0001);"
    )
    for xi, yo, _ in pairs:
        expr = (
            f"{xi} + {bl} * (((fast_tanh({drv} * {xi} + {bias}) - {nid}_bth) * "
            f"{nid}_nrm + {kev} * even_f0({xi})) - {xi})"
        )
        if guarded:
            lines.append(f"  {yo} = ({bl} > 0.0001) ? ({expr}) : {xi};")
        else:
            lines.append(f"  {yo} = {expr};")


def _t_pentode_atan(z, ad, ctx, *, env_sig=None):
    del env_sig
    drv = ctx.eval_val(ad["drive"])
    blend = ctx.eval_val(ad["blend"])
    return z + blend * (torch.atan(drv * z) / torch.clamp(drv, min=1e-4) - z)


def _j_pentode_atan(ad, ctx, *, nid, pairs, lines, guarded=False, **_):
    drv = ctx.eel(ad["drive"])
    bl = ctx.eel(ad["blend"])
    ctx.update_lines.append(f"  {nid}_idrv = 1.0 / max({drv}, 0.0001);")
    for xi, yo, _ in pairs:
        expr = f"{xi} + {bl} * (atan({drv} * {xi}) * {nid}_idrv - {xi})"
        if guarded:
            lines.append(f"  {yo} = ({bl} > 0.0001) ? ({expr}) : {xi};")
        else:
            lines.append(f"  {yo} = {expr};")


def _t_shockley_diode(z, ad, ctx, *, env_sig=None):
    del env_sig
    k = ctx.eval_val(ad["k"])
    nvt = ctx.eval_val(ad["nvt"])
    return shockley_diode_clip(z, k, nvt)


def _j_shockley_diode(ad, ctx, *, nid, pairs, lines, **_):
    k_e = ctx.eel(ad["k"])
    nvt_e = ctx.eel(ad["nvt"])
    lut_n = 2048
    lut_max = lut_n - 1
    lut_base = ctx.mem.alloc(lut_n, avoid_64k_cross=True)
    ctx.update_lines.extend(
        [
            f"  {nid}_k = max({k_e}, (10.0 ^ (-30)));",
            f"  {nid}_nvt = max({nvt_e}, 0.000001);",
            f"  {nid}_inv_nvt = 1.0 / {nid}_nvt;",
            f"  {nid}_lc = max(0.05, {nid}_nvt * log(max(2.0, 2.0 * {nid}_nvt / {nid}_k)));",
            f"  {nid}_li = 0;",
            f"  loop({lut_n},",
            f"    {nid}_lt = {nid}_li / {float(lut_max):.1f};",
            f"    {nid}_lu = {nid}_lt < 0.999999 ? ({nid}_lc * {nid}_lt / (1.0 - {nid}_lt)) : ({nid}_lc * 1000000.0);",
            f"    0[{lut_base} + {nid}_li] = shockley_diode({nid}_lu, {nid}_k, {nid}_nvt, {nid}_inv_nvt);",
            f"    {nid}_li += 1;",
            "  );",
        ]
    )
    for xi, yo, _ in pairs:
        lines.extend(
            [
                f"  {nid}_au = abs({xi});",
                f"  {nid}_tf = ({nid}_au / ({nid}_au + {nid}_lc)) * {float(lut_max):.1f};",
                f"  {nid}_ti = min({lut_max - 1}, floor({nid}_tf));",
                f"  {nid}_tv = 0[{lut_base} + {nid}_ti] + ({nid}_tf - {nid}_ti) * (0[{lut_base} + {nid}_ti + 1] - 0[{lut_base} + {nid}_ti]);",
                f"  {yo} = {xi} < 0.0 ? -{nid}_tv : {nid}_tv;",
            ]
        )


def _t_asym_sine_clip(z, ad, ctx, *, env_sig=None):
    del env_sig
    cp = ctx.eval_val(ad["c_pos"])
    cn = ctx.eval_val(ad["c_neg"])
    kp = ctx.eval_val(ad["k_pos"])
    kn = ctx.eval_val(ad["k_neg"])
    fp = torch.clamp(cp - kp, min=1e-4)
    fn = torch.clamp(kn - cn, min=1e-4)
    hp = 0.5 * math.pi
    xp_max = kp + fp * hp
    xn_min = kn - fn * hp
    pos_knee = kp + fp * torch.sin(torch.clamp((z - kp) / fp, 0.0, hp))
    neg_knee = kn - fn * torch.sin(torch.clamp((kn - z) / fn, 0.0, hp))
    y = torch.where(z > kp, torch.where(z >= xp_max, cp, pos_knee), z)
    return torch.where(z < kn, torch.where(z <= xn_min, cn, neg_knee), y)


def _j_asym_sine_clip(ad, ctx, *, nid, pairs, lines, **_):
    cp_e = ctx.eel(ad["c_pos"])
    cn_e = ctx.eel(ad["c_neg"])
    kp_e = ctx.eel(ad["k_pos"])
    kn_e = ctx.eel(ad["k_neg"])
    ctx.update_lines.extend(
        [
            f"  {nid}_cp = {cp_e}; {nid}_cn = {cn_e}; {nid}_kp = {kp_e}; {nid}_kn = {kn_e};",
            f"  {nid}_fp = max({nid}_cp - {nid}_kp, 0.0001); {nid}_ifp = 1.0 / {nid}_fp;",
            f"  {nid}_fn = max({nid}_kn - {nid}_cn, 0.0001); {nid}_ifn = 1.0 / {nid}_fn;",
            f"  {nid}_xp = {nid}_kp + {nid}_fp * ($pi * 0.5);",
            f"  {nid}_xn = {nid}_kn - {nid}_fn * ($pi * 0.5);",
        ]
    )
    for xi, yo, _ in pairs:
        lines.extend(
            [
                f"  {xi} >= {nid}_xp ? ({yo} = {nid}_cp;)",
                f"  : {xi} > {nid}_kp ? ({yo} = {nid}_kp + {nid}_fp * sin(({xi} - {nid}_kp) * {nid}_ifp);)",
                f"  : {xi} <= {nid}_xn ? ({yo} = {nid}_cn;)",
                f"  : {xi} < {nid}_kn ? ({yo} = {nid}_kn - {nid}_fn * sin(({nid}_kn - {xi}) * {nid}_ifn);)",
                f"  : ({yo} = {xi};);",
            ]
        )


for _n, _t, _j in (
    ("even_quad", _t_even_quad, _j_even_quad),
    ("fast_tanh", _t_fast_tanh, _j_fast_tanh),
    ("asym_tanh", _t_asym_tanh, _j_asym_tanh),
    ("fet_warm", _t_fet_warm, _j_fet_warm),
    ("quad_warm", _t_quad_warm, _j_quad_warm),
    ("soft_rect", _t_soft_rect, _j_soft_rect),
    ("norm_odd_tanh", _t_norm_odd_tanh, _j_norm_odd_tanh),
    ("loudness_shaper_poly", _t_loudness_shaper_poly, _j_loudness_shaper_poly),
    ("asym_tanh_clip", _t_asym_tanh_clip, _j_asym_tanh_clip),
    ("soft_knee_clip", _t_soft_knee_clip, _j_soft_knee_clip),
    ("quad_knee_clip", _t_quad_knee_clip, _j_quad_knee_clip),
    ("cheb_23", _t_cheb_23, _j_cheb_23),
    ("asym_fet_triode", _t_asym_fet_triode, _j_asym_fet_triode),
    ("triode_tube", _t_triode_tube, _j_triode_tube),
    ("pentode_atan", _t_pentode_atan, _j_pentode_atan),
    ("shockley_diode", _t_shockley_diode, _j_shockley_diode),
    ("asym_sine_clip", _t_asym_sine_clip, _j_asym_sine_clip),
):
    register_shaper(_n, eval_torch=_t, emit_jsfx=_j)
