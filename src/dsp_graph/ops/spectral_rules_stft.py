"""STFT-bin spectral gain rules: `deharsh_prom` and `sub_contour_wiener`."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from dsp_graph.core.graph import DspNode
from dsp_graph.kernels.ar_env import ar_env
from dsp_graph.ops.base import JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.spectral_tables import INV_LN2, LN10_20
from dsp_graph.ops.spectral_wola import register_spectral_rule
from dsp_graph.passes.eel_allocator import next_pow2


@register_spectral_rule("deharsh_prom")
class DeharshPromRule:
    """Flanking-shoulder prominence suppressor with soft-knee tanh cap and AR smoothing."""

    rule_name = "deharsh_prom"

    def apply_torch(
        self,
        node: DspNode,
        Z: torch.Tensor,
        ctrls: list[torch.Tensor],
        Z_sc: torch.Tensor | None,
        tbl: dict[str, torch.Tensor],
        ctx: TorchLowerContext,
    ) -> torch.Tensor:
        del Z_sc
        ad = node.attr_dict()
        bs, f_b = ctx.batch_size, Z.shape[-2]
        hop_s = int(ad["hop"]) / max(float(ctx.sr), 8000.0)
        ar_bk = "torch" if Z.real.dtype == torch.float64 else ctx.ar_backend
        prom = ctrls[0]
        p_lo = ctx.eval_val(ad["lo_hz"]).clamp(200.0, 8000.0)
        p_hi = ctx.eval_val(ad["hi_hz"]).clamp(2500.0, 18000.0)
        p_thr = ctx.eval_val(ad["thresh_db"]).clamp(0.5, 12.0)
        p_max = ctx.eval_val(ad["max_cut_db"]).clamp(0.0, 18.0)
        p_str = ctx.eval_val(ad["strength"]).clamp(0.0, 2.5)
        p_knee = ctx.eval_val(ad["knee_db"]).clamp(0.5, 6.0)
        p_att = ctx.eval_val(ad["attack_ms"]).clamp(2.0, 100.0)
        p_rel = ctx.eval_val(ad["release_ms"]).clamp(20.0, 400.0)
        lf = tbl["log2_f"][None, :]
        s_lo = torch.sigmoid(((lf - torch.log(p_lo) * INV_LN2) / 0.15).clamp(-40.0, 40.0))
        s_hi = torch.sigmoid(((torch.log(p_hi) * INV_LN2 - lf) / 0.15).clamp(-40.0, 40.0))
        b_mask = (s_lo * s_hi * tbl["end_mask"][None, :]).unsqueeze(-1)
        beta = 3.0 / p_knee
        excess = F.softplus(beta * (prom - p_thr), beta=1.0, threshold=20.0) / beta
        tgt_cut = p_max * torch.tanh((excess * p_str * b_mask) / p_max.clamp(min=1e-5))
        for _ in range(2):
            tgt_cut = F.pad(
                0.25 * tgt_cut[:, :-2] + 0.5 * tgt_cut[:, 1:-1] + 0.25 * tgt_cut[:, 2:],
                (0, 0, 1, 1),
            )
        g_att_a = torch.exp(-hop_s / (p_att * 0.001)).reshape(-1, 1).expand(bs, f_b)
        g_rel_a = torch.exp(-hop_s / (p_rel * 0.001)).reshape(-1, 1).expand(bs, f_b)
        cut_st = ar_env(tgt_cut, g_att_a, g_rel_a, 0.0, 1, backend=ar_bk)
        return Z * torch.exp(-cut_st * LN10_20).unsqueeze(1)

    def emit_jsfx(
        self,
        node: DspNode,
        st: dict[str, Any],
        sc_st: dict[str, Any] | None,
        ctx: JsfxEmitContext,
    ) -> None:
        del sc_st
        nid = node.id
        ad = node.attr_dict()
        n_fft_w, half_w, hop_w = st["n_fft"], st["half"], st["hop"]
        mem = ctx.mem
        p_env_b = mem.alloc(half_w + 4)
        d_db_b = mem.alloc(half_w + 4)
        cs_b = mem.alloc(half_w + 4)
        tc_b = mem.alloc(half_w + 4)
        sm_b = mem.alloc(half_w + 4)
        cst_b = mem.alloc(half_w + 4)
        bm_b = mem.alloc(half_w + 4)
        la_b = mem.alloc(half_w + 4)
        lb_b = mem.alloc(half_w + 4)
        ha_b = mem.alloc(half_w + 4)
        hb_b = mem.alloc(half_w + 4)
        ctx.extra_init_lines.append(
            f"{nid}_pe = {p_env_b}; {nid}_ddb = {d_db_b}; {nid}_cs = {cs_b}; {nid}_tc = {tc_b}; "
            f"{nid}_sm = {sm_b}; {nid}_st = {cst_b}; {nid}_bm = {bm_b}; "
            f"{nid}_la = {la_b}; {nid}_lb = {lb_b}; {nid}_ha = {ha_b}; {nid}_hb = {hb_b};"
        )
        ctx.extra_init_lines.append(
            f"{nid}_fla = 2.0^(-0.55); {nid}_flb = 2.0^(-0.20); {nid}_fha = 2.0^0.20; {nid}_fhb = 2.0^0.55; {nid}_k = 0; "
            f"loop({half_w + 1}, {nid}_pe[{nid}_k] = 0.00000000000001; "
            f"{nid}_a1 = max(2, floor({nid}_k*{nid}_fla+0.5)); {nid}_b1 = max({nid}_a1+1, floor({nid}_k*{nid}_flb+0.5)); "
            f"{nid}_a2 = min({half_w - 1}, floor({nid}_k*{nid}_fha+0.5)); {nid}_b2 = min({half_w}, max({nid}_a2+1, floor({nid}_k*{nid}_fhb+0.5))); "
            f"{nid}_la[{nid}_k]={nid}_a1; {nid}_lb[{nid}_k]={nid}_b1; {nid}_ha[{nid}_k]={nid}_a2; {nid}_hb[{nid}_k]={nid}_b2; {nid}_k+=1;);"
        )
        ctx.update_lines.extend(
            [
                f"  {nid}_hs = {hop_w} / sr_s; {nid}_bhz = sr_s / {n_fft_w}; {nid}_iln2 = 1.0 / log(2.0);",
                f"  {nid}_lo = min(max({ctx.eel(ad['lo_hz'])}, 200.0), 8000.0); {nid}_hi = min(max({ctx.eel(ad['hi_hz'])}, 2500.0), 18000.0);",
                f"  {nid}_thr = min(max({ctx.eel(ad['thresh_db'])}, 0.5), 12.0); {nid}_mc = min(max({ctx.eel(ad['max_cut_db'])}, 0.0), 18.0);",
                f"  {nid}_str = min(max({ctx.eel(ad['strength'])}, 0.0), 2.5); {nid}_beta = 3.0 / min(max({ctx.eel(ad['knee_db'])}, 0.5), 6.0); {nid}_ib = 1.0 / {nid}_beta;",
                f"  {nid}_pa = exp(-{nid}_hs / 0.025); {nid}_pr = exp(-{nid}_hs / 0.080);",
                f"  {nid}_ga = exp(-{nid}_hs / (min(max({ctx.eel(ad['attack_ms'])}, 2.0), 100.0)*0.001)); {nid}_gr = exp(-{nid}_hs / (min(max({ctx.eel(ad['release_ms'])}, 20.0), 400.0)*0.001));",
                f"  {nid}_llo = log({nid}_lo)*{nid}_iln2; {nid}_lhi = log({nid}_hi)*{nid}_iln2; {nid}_bm[0]=0.0; {nid}_bm[{half_w}]=0.0; {nid}_k=1;",
                f"  loop({half_w - 1}, {nid}_lf = log({nid}_k*{nid}_bhz)*{nid}_iln2; {nid}_bm[{nid}_k] = (1.0/(1.0+exp(-min(max(({nid}_lf-{nid}_llo)/0.15,-40.0),40.0)))) * (1.0/(1.0+exp(-min(max(({nid}_lhi-{nid}_lf)/0.15,-40.0),40.0)))); {nid}_k+=1;);",
            ]
        )
        st["hop_lines"] = [
            f"  {st['hc']} = 0;",
            f"  wola_pack_real({st['fftL']}, {st['inL']}, {st['win']}, {st['ip']}, {n_fft_w}, {st['rmask']}); wola_pack_real({st['fftR']}, {st['inR']}, {st['win']}, {st['ip']}, {n_fft_w}, {st['rmask']});",
            f"  fft({st['fftL']}, {n_fft_w}); fft_permute({st['fftL']}, {n_fft_w}); fft({st['fftR']}, {n_fft_w}); fft_permute({st['fftR']}, {n_fft_w});",
            f"  {nid}_cs[0] = 0.0; {nid}_k = 0; loop({half_w + 1}, {nid}_k2 = {nid}_k*2; {nid}_p = 0.5*({st['fftL']}[{nid}_k2]*{st['fftL']}[{nid}_k2]+{st['fftL']}[{nid}_k2+1]*{st['fftL']}[{nid}_k2+1]+{st['fftR']}[{nid}_k2]*{st['fftR']}[{nid}_k2]+{st['fftR']}[{nid}_k2+1]*{st['fftR']}[{nid}_k2+1]);",
            f"    {nid}_v = {nid}_pe[{nid}_k]; {nid}_v = {nid}_p > {nid}_v ? ({nid}_pa*{nid}_v+(1.0-{nid}_pa)*{nid}_p) : ({nid}_pr*{nid}_v+(1.0-{nid}_pr)*{nid}_p); {nid}_pe[{nid}_k] = {nid}_v;",
            f"    {nid}_d = log({nid}_v + 0.000000000000000001) * ALC_LN10_INV_10; {nid}_ddb[{nid}_k] = {nid}_d; {nid}_cs[{nid}_k+1] = {nid}_cs[{nid}_k] + {nid}_d; {nid}_k += 1;);",
            f"  {nid}_tc[0]=0.0; {nid}_tc[{half_w}]=0.0; {nid}_k=1; loop({half_w - 1},",
            f"    {nid}_a1={nid}_la[{nid}_k]; {nid}_b1={nid}_lb[{nid}_k]; {nid}_a2={nid}_ha[{nid}_k]; {nid}_b2={nid}_hb[{nid}_k];",
            f"    {nid}_z={nid}_beta*(({nid}_ddb[{nid}_k]-0.5*(({nid}_cs[{nid}_b1]-{nid}_cs[{nid}_a1])/({nid}_b1-{nid}_a1)+({nid}_cs[{nid}_b2]-{nid}_cs[{nid}_a2])/({nid}_b2-{nid}_a2)))-{nid}_thr);",
            f"    {nid}_sp={nid}_z>20.0?{nid}_z:({nid}_z<-30.0?0.0:log(1.0+exp({nid}_z))); {nid}_rc=({nid}_sp*{nid}_ib)*{nid}_str*{nid}_bm[{nid}_k];",
            f"    {nid}_mc>0.00001?({nid}_u={nid}_rc/{nid}_mc; {nid}_th={nid}_u>10.0?1.0:({nid}_eu=exp(2.0*{nid}_u);({nid}_eu-1.0)/({nid}_eu+1.0)); {nid}_tc[{nid}_k]={nid}_mc*{nid}_th;):({nid}_tc[{nid}_k]=0.0;); {nid}_k+=1;);",
            f"  loop(2, {nid}_sm[0]=0.0; {nid}_sm[{half_w}]=0.0; {nid}_k=1; loop({half_w - 1}, {nid}_sm[{nid}_k]=0.25*{nid}_tc[{nid}_k-1]+0.5*{nid}_tc[{nid}_k]+0.25*{nid}_tc[{nid}_k+1]; {nid}_k+=1;); {nid}_k=1; loop({half_w - 1}, {nid}_tc[{nid}_k]={nid}_sm[{nid}_k]; {nid}_k+=1;););",
            f"  {nid}_k=1; loop({half_w - 1}, {nid}_v={nid}_st[{nid}_k]; {nid}_t={nid}_tc[{nid}_k]; {nid}_v={nid}_t>{nid}_v?({nid}_ga*{nid}_v+(1.0-{nid}_ga)*{nid}_t):({nid}_gr*{nid}_v+(1.0-{nid}_gr)*{nid}_t); {nid}_st[{nid}_k]={nid}_v; {nid}_v>0.000001?wola_apply_gain_pair({st['fftL']},{st['fftR']},{nid}_k,{n_fft_w},exp(-{nid}_v*ALC_LN10_20)); {nid}_k+=1;);",
        ]
        st["skip_ifft"] = False
        st["is_pair"] = False


@register_spectral_rule("sub_contour_wiener")
class SubContourWienerRule:
    """Dual-channel packed real-FFT Wiener sub-band contrast sculptor."""

    rule_name = "sub_contour_wiener"

    def apply_torch(
        self,
        node: DspNode,
        Z: torch.Tensor,
        ctrls: list[torch.Tensor],
        Z_sc: torch.Tensor | None,
        tbl: dict[str, torch.Tensor],
        ctx: TorchLowerContext,
    ) -> torch.Tensor:
        del ctrls, Z_sc
        ad = node.attr_dict()
        bs, f_b, t_len = ctx.batch_size, Z.shape[-2], Z.shape[-1]
        dt_r = Z.real.dtype
        k_cap = int(ad.get("k_cap", 128))
        c_main = ctx.eval_val(ad["contrast_pct"])
        mode_m = ctx.eval_val(ad["mode"])
        g_db = ctx.eval_val(ad["gain_db"])
        f_lo_r = ctx.eval_val(ad["low_hz"])
        f_hi_r = ctx.eval_val(ad["high_hz"])
        ms_mode = ctx.eval_val(ad["ms_mode"])
        c_side = ctx.eval_val(ad["side_contrast_pct"])
        mode_s = ctx.eval_val(ad["side_mode"])
        mon_i = round(float(ctx.eval_val(ad["monitor"]).detach().item()))
        f_lo = torch.clamp(torch.minimum(f_lo_r, f_hi_r - 10.0), min=10.0)
        f_hi = torch.maximum(f_hi_r, f_lo + 10.0)
        fhz = tbl["fhz"][:k_cap].view(1, k_cap, 1)
        dc_m = torch.ones(1, k_cap, 1, dtype=dt_r, device=ctx.device)
        dc_m[:, 0, :] = 0.0
        mw = (
            torch.clamp((fhz - 0.5 * f_lo) / torch.clamp(1.5 * f_lo, min=1.0), 0.0, 1.0)
            * torch.clamp((2.0 * f_hi - fhz) / torch.clamp(1.5 * f_hi, min=1.0), 0.0, 1.0)
            * dc_m
        )
        w_sum = torch.clamp(mw.sum(dim=1, keepdim=True), min=1e-6)
        g_make = torch.pow(10.0, g_db / 20.0)
        r_frames = int(ad.get("r_frames", 10))
        is_ms = float(ms_mode.detach().item()) >= 0.5

        def _sc_ch(z_c: torch.Tensor, contr_p: torch.Tensor, m_val: torch.Tensor) -> torch.Tensor:
            zs = z_c[:, :k_cap, :]
            pw = zs.real**2 + zs.imag**2
            pw_f = pw.reshape(bs * k_cap, 1, t_len)
            m_sm = float((m_val >= 0.5).detach().item())
            ker = tbl["gauss_s"] if m_sm > 0.5 else tbl["gauss_p"]
            bg = F.conv1d(F.pad(pw_f, (r_frames, r_frames)), ker).reshape(bs, k_cap, t_len)
            fg = bg if m_sm > 0.5 else pw
            bgm = torch.sqrt(bg + 1e-24)
            fgm = torch.sqrt(fg + 1e-24)
            den_l2 = (mw * bg).sum(dim=1, keepdim=True)
            b_rms = torch.sqrt(den_l2 / w_sum + 1e-24)
            ref_sp = (
                0.88 * ((mw * bg * bgm).sum(dim=1, keepdim=True) / (den_l2 + 1e-24))
                + 0.12 * b_rms
                + 1e-12
            )
            rp = (bgm / ref_sp) ** 2
            pk_g = 1.54 if m_sm > 0.5 else 1.50
            span = 0.3803843 if m_sm > 0.5 else 1.0417379
            r_tm = torch.clamp(
                0.50 * (fgm / (bgm + 0.12 * b_rms + 1e-12))
                + 0.50
                * (
                    torch.sqrt((mw * fg).sum(dim=1, keepdim=True) / w_sum + 1e-24) / (b_rms + 1e-12)
                ),
                0.25,
                6.0,
            )
            gp = (
                pk_g
                * (0.045 + 0.955 * (rp / (rp + 0.57 * 0.57)))
                * (1.0 if m_sm > 0.5 else torch.pow(r_tm, 1.80))
            )
            gp = torch.where(gp > 1.0, 1.0 + span * torch.tanh((gp - 1.0) / span), gp)
            gn = torch.clamp(
                0.96
                * (1.0 + 0.82 * ((0.44 * 0.44) / (rp + 0.44 * 0.44)))
                * (1.0 if m_sm > 0.5 else torch.pow(r_tm, -0.62)),
                0.58,
                2.20,
            )
            c_abs = torch.abs(contr_p) * 0.01
            g_raw = (1.0 - c_abs) + c_abs * torch.where(contr_p >= 0.0, gp, gn)
            g_tot = 1.0 + mw * (g_raw * g_make - 1.0)
            g_eff = (mw * g_tot) if mon_i == 2 else (g_tot - 1.0)
            return F.pad(zs * g_eff, (0, 0, 0, f_b - k_cap))

        d0 = _sc_ch(Z[:, 0], c_main, mode_m)
        d1 = _sc_ch(Z[:, 1], c_side if is_ms else c_main, mode_s if is_ms else mode_m)
        return torch.stack([d0, d1], dim=1)

    def emit_jsfx(
        self,
        node: DspNode,
        st: dict[str, Any],
        sc_st: dict[str, Any] | None,
        ctx: JsfxEmitContext,
    ) -> None:
        del sc_st
        nid = node.id
        ad = node.attr_dict()
        n_fft_w, hop_w, rf_w = st["n_fft"], st["hop"], st["rf"]
        k_cap = int(ad.get("k_cap", 128))
        ring_f = max(32, next_pow2(2 * rf_w + 2))
        rf_mask = ring_f - 1
        ker_len = 2 * rf_w + 1
        mem = ctx.mem
        mask_w_b = mem.alloc(k_cap)
        ker_p_b = mem.alloc(32)
        ker_s_b = mem.alloc(32)
        tmp_fg_b = mem.alloc(k_cap)
        tmp_bg_b = mem.alloc(k_cap)
        r_re0 = mem.alloc(ring_f * k_cap)
        r_im0 = mem.alloc(ring_f * k_cap)
        r_pw0 = mem.alloc(ring_f * k_cap)
        r_re1 = mem.alloc(ring_f * k_cap)
        r_im1 = mem.alloc(ring_f * k_cap)
        r_pw1 = mem.alloc(ring_f * k_cap)
        ctx.extra_init_lines.append(
            f"{nid}_mw = {mask_w_b}; {nid}_kp = {ker_p_b}; {nid}_ks = {ker_s_b}; "
            f"{nid}_tfg = {tmp_fg_b}; {nid}_tbg = {tmp_bg_b}; "
            f"{nid}_re0 = {r_re0}; {nid}_im0 = {r_im0}; {nid}_pw0 = {r_pw0}; "
            f"{nid}_re1 = {r_re1}; {nid}_im1 = {r_im1}; {nid}_pw1 = {r_pw1}; {nid}_fw = 0;"
        )
        ctx.helper_fns.append(
            f"function {nid}_comp_ch(ring_re, ring_im, ring_pw, f_c, contr_pct, mode_i, g_make, mon_i, out_ch)\n"
            f"  local(k, j, fidx, cbase, ker_p, acc_bg, wk, c_abs, bg_p, bg_m, fg_p, fg_m, nl3, dl2, rl3, brms, rsp, bfg, r_sp, rp, kp, kn, pkg, gsp, rtm, gtm, graw, gpos, gneg, capl, spn, gtot, geff, xr, xi, k2, m2, e2x, th) (\n"
            f"  cbase = f_c * {k_cap}; c_abs = abs(contr_pct) * 0.01;\n"
            f"  (c_abs < 0.00001 && abs(g_make - 1.0) < 0.00001 && mon_i != 2) ? 0 : (\n"
            f"    ker_p = (mode_i == 0) ? {nid}_kp : {nid}_ks; nl3 = 0.0; dl2 = 0.0; bfg = 0.0; k = 1;\n"
            f"    loop({nid}_kact - 1, wk = {nid}_mw[k]; wk > 0.0005 ? (\n"
            f"      acc_bg = 0.0; j = 0; loop({ker_len}, fidx = (f_c + j - {rf_w}) & {rf_mask}; acc_bg += ker_p[j] * ring_pw[fidx * {k_cap} + k]; j += 1;);\n"
            f"      {nid}_tbg[k] = acc_bg; fg_p = (mode_i == 0) ? ring_pw[cbase + k] : acc_bg; {nid}_tfg[k] = fg_p;\n"
            f"      bg_m = sqrt(acc_bg + 0.000000000000000000000001); nl3 += wk * acc_bg * bg_m; dl2 += wk * acc_bg; bfg += wk * fg_p;\n"
            f"    ) : ({nid}_tbg[k] = 0.0; {nid}_tfg[k] = 0.0;); k += 1;);\n"
            f"    rl3 = nl3 / (dl2 + 0.000000000000000000000001); brms = sqrt((dl2 / {nid}_wsum) + 0.000000000000000000000001);\n"
            f"    rsp = 0.88 * rl3 + 0.12 * brms + 0.000000000001; bfg = sqrt((bfg / {nid}_wsum) + 0.000000000000000000000001);\n"
            f"    kp = 0.3249; kn = 0.1936; pkg = (mode_i == 0) ? 1.50 : 1.54; capl = (mode_i == 0) ? 2.0417379 : 1.3803843; spn = max(capl - 1.0, 0.05); k = 1;\n"
            f"    loop({nid}_kact - 1, wk = {nid}_mw[k]; wk > 0.0005 ? (\n"
            f"      bg_p = {nid}_tbg[k]; fg_p = {nid}_tfg[k]; bg_m = sqrt(bg_p + 0.000000000000000000000001); fg_m = sqrt(fg_p + 0.000000000000000000000001);\n"
            f"      c_abs < 0.00001 ? (graw = 1.0;) : contr_pct > 0.0 ? (\n"
            f"        r_sp = bg_m / rsp; rp = r_sp * r_sp; gsp = pkg * (0.045 + 0.955 * (rp / (rp + kp)));\n"
            f"        mode_i == 0 ? (rtm = max(0.25, min(6.0, 0.50 * (fg_m / (bg_m + 0.12 * brms + 0.000000000001)) + 0.50 * (bfg / (brms + 0.000000000001)))); gtm = pow(rtm, 1.80);) : (gtm = 1.0;);\n"
            f"        gpos = gsp * gtm; gpos > 1.0 ? (rtm = (gpos - 1.0) / spn; th = rtm > 8.0 ? 1.0 : (rtm < -8.0 ? -1.0 : (e2x = exp(2.0 * rtm); (e2x - 1.0) / (e2x + 1.0))); gpos = 1.0 + spn * th;);\n"
            f"        graw = (1.0 - c_abs) + c_abs * gpos;\n"
            f"      ) : (\n"
            f"        r_sp = bg_m / rsp; rp = r_sp * r_sp; gsp = 0.96 * (1.0 + 0.82 * (kn / (rp + kn)));\n"
            f"        mode_i == 0 ? (rtm = max(0.25, min(6.0, 0.50 * (fg_m / (bg_m + 0.12 * brms + 0.000000000001)) + 0.50 * (bfg / (brms + 0.000000000001)))); gtm = pow(rtm, -0.62);) : (gtm = 1.0;);\n"
            f"        gneg = max(0.58, min(2.20, gsp * gtm)); graw = (1.0 - c_abs) + c_abs * gneg;\n"
            f"      );\n"
            f"      gtot = 1.0 + wk * (graw * g_make - 1.0); geff = (mon_i == 2) ? (wk * gtot) : (gtot - 1.0);\n"
            f"      xr = ring_re[cbase + k] * geff; xi = ring_im[cbase + k] * geff; k2 = k * 2; m2 = ({n_fft_w} - k) * 2;\n"
            f"      out_ch == 0 ? ({st['fftL']}[k2] += xr; {st['fftL']}[k2 + 1] += xi; {st['fftL']}[m2] += xr; {st['fftL']}[m2 + 1] -= xi;)\n"
            f"                  : ({st['fftL']}[k2] -= xi; {st['fftL']}[k2 + 1] += xr; {st['fftL']}[m2] += xi; {st['fftL']}[m2 + 1] += xr;);\n"
            f"    ); k += 1;);\n"
            f"  );\n"
            f");"
        )
        flo_e, fhi_e = ctx.eel(ad["low_hz"]), ctx.eel(ad["high_hz"])
        ctx.update_lines.extend(
            [
                f"  {nid}_cm = {ctx.eel(ad['contrast_pct'])}; {nid}_md = floor({ctx.eel(ad['mode'])} + 0.5); {nid}_gm = exp(({ctx.eel(ad['gain_db'])}) * ALC_LN10_20);",
                f"  {nid}_ms = floor({ctx.eel(ad['ms_mode'])} + 0.5); {nid}_cs = {ctx.eel(ad['side_contrast_pct'])}; {nid}_mds = floor({ctx.eel(ad['side_mode'])} + 0.5); {nid}_mon = floor({ctx.eel(ad['monitor'])} + 0.5);",
                f"  {nid}_dtm = ({hop_w} / sr_s) * 1000.0; {nid}_spg = 52.0 / {nid}_dtm; {nid}_ssg = 105.0 / {nid}_dtm; {nid}_sp = 0.0; {nid}_ss = 0.0; {nid}_j = 0;",
                f"  loop({ker_len}, {nid}_d = {nid}_j - {rf_w}; {nid}_vp = exp(-0.5*({nid}_d/{nid}_spg)*({nid}_d/{nid}_spg)); {nid}_vs = exp(-0.5*({nid}_d/{nid}_ssg)*({nid}_d/{nid}_ssg)); {nid}_kp[{nid}_j] = {nid}_vp; {nid}_ks[{nid}_j] = {nid}_vs; {nid}_sp += {nid}_vp; {nid}_ss += {nid}_vs; {nid}_j += 1;);",
                f"  {nid}_j = 0; loop({ker_len}, {nid}_kp[{nid}_j] /= {nid}_sp; {nid}_ks[{nid}_j] /= {nid}_ss; {nid}_j += 1;);",
                f"  {nid}_flo = max(10.0, min({flo_e}, ({fhi_e}) - 10.0)); {nid}_fhi = max({fhi_e}, {nid}_flo + 10.0); {nid}_bhz = sr_s / {n_fft_w}; {nid}_kact = 0; {nid}_wsum = 0.0; {nid}_mw[0] = 0.0; {nid}_k = 1;",
                f"  loop({k_cap - 1}, {nid}_fhz = {nid}_k * {nid}_bhz; {nid}_wl = max(0.0, min(1.0, ({nid}_fhz - 0.5*{nid}_flo) / max(1.5*{nid}_flo, 1.0))); {nid}_wh = max(0.0, min(1.0, (2.0*{nid}_fhi - {nid}_fhz) / max(1.5*{nid}_fhi, 1.0))); {nid}_mw[{nid}_k] = {nid}_wl * {nid}_wh; {nid}_mw[{nid}_k] > 0.0005 ? ({nid}_kact = {nid}_k + 1; {nid}_wsum += {nid}_mw[{nid}_k];); {nid}_k += 1;);",
                f"  {nid}_wsum = max({nid}_wsum, 0.000001);",
                f"  {nid}_act = ({nid}_mon == 2 || abs({nid}_gm - 1.0) > 0.00001 || abs({nid}_cm) > 0.001 || ({nid}_ms == 1 && abs({nid}_cs) > 0.001));",
            ]
        )
        st["hop_lines"] = [
            f"  {st['hc']} = 0;",
            f"  wola_pack_real_pair({st['fftL']}, {st['inL']}, {st['inR']}, {st['win']}, {st['ip']}, {n_fft_w}, {st['rmask']});",
            f"  fft({st['fftL']}, {n_fft_w}); fft_permute({st['fftL']}, {n_fft_w});",
            f"  {nid}_wb = {nid}_fw * {k_cap};",
            f"  {nid}_re0[{nid}_wb] = {st['fftL']}[0]; {nid}_im0[{nid}_wb] = 0.0; {nid}_pw0[{nid}_wb] = {st['fftL']}[0]*{st['fftL']}[0];",
            f"  {nid}_re1[{nid}_wb] = {st['fftL']}[1]; {nid}_im1[{nid}_wb] = 0.0; {nid}_pw1[{nid}_wb] = {st['fftL']}[1]*{st['fftL']}[1];",
            f"  {nid}_k = 1; loop({nid}_kact - 1, {nid}_k2 = {nid}_k*2; {nid}_m2 = ({n_fft_w}-{nid}_k)*2; {nid}_zr = {st['fftL']}[{nid}_k2]; {nid}_zi = {st['fftL']}[{nid}_k2+1]; {nid}_mr = {st['fftL']}[{nid}_m2]; {nid}_mi = {st['fftL']}[{nid}_m2+1];",
            f"    {nid}_r0 = 0.5*({nid}_zr+{nid}_mr); {nid}_i0 = 0.5*({nid}_zi-{nid}_mi); {nid}_r1 = 0.5*({nid}_zi+{nid}_mi); {nid}_i1 = 0.5*({nid}_mr-{nid}_zr);",
            f"    {nid}_re0[{nid}_wb+{nid}_k] = {nid}_r0; {nid}_im0[{nid}_wb+{nid}_k] = {nid}_i0; {nid}_pw0[{nid}_wb+{nid}_k] = {nid}_r0*{nid}_r0+{nid}_i0*{nid}_i0;",
            f"    {nid}_re1[{nid}_wb+{nid}_k] = {nid}_r1; {nid}_im1[{nid}_wb+{nid}_k] = {nid}_i1; {nid}_pw1[{nid}_wb+{nid}_k] = {nid}_r1*{nid}_r1+{nid}_i1*{nid}_i1; {nid}_k += 1;);",
            f"  {nid}_fc = ({nid}_fw - {rf_w}) & {rf_mask}; {nid}_fw = ({nid}_fw + 1) & {rf_mask};",
            f"  {nid}_act ? (memset({st['fftL']}, 0.0, {n_fft_w * 2});",
            f"    {nid}_comp_ch({nid}_re0, {nid}_im0, {nid}_pw0, {nid}_fc, {nid}_cm, {nid}_md, {nid}_gm, {nid}_mon, 0);",
            f"    {nid}_comp_ch({nid}_re1, {nid}_im1, {nid}_pw1, {nid}_fc, ({nid}_ms==1)?{nid}_cs:{nid}_cm, ({nid}_ms==1)?{nid}_mds:{nid}_md, {nid}_gm, {nid}_mon, 1);",
            f"    fft_ipermute({st['fftL']}, {n_fft_w}); ifft({st['fftL']}, {n_fft_w});",
            "  );",
        ]
        st["skip_ifft"] = True
        st["act_var"] = f"{nid}_act"
        st["is_pair"] = True
