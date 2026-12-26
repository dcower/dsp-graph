"""Dual-path tonal whistle and broadband fizz spectral rule (`tonal_fizz_dual`)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from dsp_graph.core.graph import DspNode
from dsp_graph.kernels.ar_env import ar_env
from dsp_graph.ops._bark_common import (
    N_BARK,
    bark_runtime_params,
    eel_bark_bins_init,
    eel_log_mask_expr,
    log_band_mask,
    stft_stereo_power,
)
from dsp_graph.ops.base import JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.spectral_tables import INV_LN2, LN10_20
from dsp_graph.ops.spectral_wola import register_spectral_rule


@register_spectral_rule("tonal_fizz_dual")
class TonalFizzDualRule:
    """Dual-path tonal whistle killer (M+S linked) + side-weighted broadband fizz suppressor."""

    rule_name = "tonal_fizz_dual"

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
        _n_fft_w, _hop_w, hop_s, ar_bk, fft_pn = bark_runtime_params(ad, Z, ctx)
        bs, f_b, dt_r = ctx.batch_size, Z.shape[-2], Z.real.dtype
        ton_lo = ctx.eval_val(ad["tonal_min_hz"])
        ton_hi = torch.maximum(ton_lo + 200.0, ctx.eval_val(ad["tonal_max_hz"]))
        fiz_lo = ctx.eval_val(ad["fizz_min_hz"])
        fiz_hi = torch.maximum(fiz_lo + 400.0, ctx.eval_val(ad["fizz_max_hz"]))
        ton_d, fiz_d = ctx.eval_val(ad["tonal_pct"]) * 0.01, ctx.eval_val(ad["fizz_pct"]) * 0.01
        sb, tprot = (
            ctx.eval_val(ad["side_bias_pct"]) * 0.01,
            ctx.eval_val(ad["transient_protect_pct"]) * 0.01,
        )
        rel_s = torch.clamp(ctx.eval_val(ad["rel_ms"]) * 0.001, min=0.025)
        qg_db = ctx.eval_val(ad["quiet_guard_db"])
        w_side = torch.where(sb >= 0.5, torch.ones_like(sb), sb / torch.clamp(1.0 - sb, min=0.01))
        w_mid = torch.where(sb >= 0.5, (1.0 - sb) / torch.clamp(sb, min=0.01), torch.ones_like(sb))

        pwr = stft_stereo_power(Z, fft_pn)
        frame_pwr = torch.clamp(pwr[:, 1:-1, :].sum(dim=1) / 3.0, min=1e-18)
        rms_env = ar_env(
            frame_pwr, math.exp(-hop_s / 0.030), math.exp(-hop_s / 0.180), 1e-8, 1, backend=ar_bk
        )
        q_sc = torch.clamp(
            (10.0 * torch.log10(rms_env + 1e-18) - qg_db) / 12.0, 0.0, 1.0
        ).unsqueeze(1)
        p_env = ar_env(
            pwr,
            math.exp(-hop_s / 0.026),
            torch.exp(-hop_s / rel_s).reshape(-1, 1).expand(bs, f_b),
            1e-14,
            1,
            backend=ar_bk,
        )
        db_bin = 10.0 * torch.log10(p_env + 1e-18)
        b_m, nb = tbl["B_mat"], tbl["nb_arr"].view(1, N_BARK, 1)
        sum_p, sum_raw = torch.matmul(b_m, p_env + 1e-18), torch.matmul(b_m, pwr)
        bark_mean = torch.matmul(b_m, db_bin) / nb
        sfm_b = torch.exp(torch.matmul(b_m, torch.log(p_env + 1e-18)) / nb) / (sum_p / nb + 1e-18)
        bark_tau = torch.clamp((0.58 - sfm_b) / 0.38, 0.0, 1.0)
        bark_eta = torch.clamp((sfm_b - 0.45) / 0.32, 0.0, 1.0)

        e_tot = 10.0 * torch.log10(sum_raw + 1e-18)
        pos_flux = F.relu(e_tot - F.pad(e_tot[:, :, :-1], (1, 0), value=-120.0))
        fe = ar_env(pos_flux, 0.0, math.exp(-hop_s / 0.045), 0.0, 1, backend=ar_bk)
        b_tprot = 1.0 - tprot * torch.clamp((fe - 1.8) / 6.0, 0.0, 1.0)
        cur_body = bark_mean[:, 9:15, :].mean(dim=1)
        ba_s = math.exp(-hop_s / 0.180)
        body_ref = ar_env(
            cur_body, ba_s, ba_s, cur_body[:, 0].detach(), 1, backend=ar_bk
        ).unsqueeze(1)

        fk = tbl["fhz"].view(1, f_b, 1)
        ton_mask = ((fk >= ton_lo) & (fk <= ton_hi)).to(dt_r)
        bb_idx = tbl["bin_bark"]
        prom_a = F.relu((db_bin - bark_mean[:, bb_idx, :]) - 3.0)
        ton_tgt = (
            torch.clamp(
                bark_tau[:, bb_idx, :] * prom_a * ton_d * 0.78 * b_tprot[:, bb_idx, :] * q_sc,
                max=6.5,
            )
            * ton_mask
        )
        for _ in range(2):
            ton_tgt = F.pad(
                0.25 * ton_tgt[:, :-2] + 0.5 * ton_tgt[:, 1:-1] + 0.25 * ton_tgt[:, 2:],
                (0, 0, 1, 1),
            )
        ton_st = ar_env(
            ton_tgt,
            math.exp(-hop_s / 0.024),
            torch.exp(-hop_s / rel_s).reshape(-1, 1).expand(bs, f_b),
            0.0,
            1,
            backend=ar_bk,
        )

        fc = tbl["bark_fc"].view(1, N_BARK, 1)
        f_mask = log_band_mask(
            fc, fiz_lo, fiz_hi, lo_mul=0.78, lo_span=1.55, hi_mul=1.22, hi_span=1.50
        )
        p_pink = body_ref - 4.0 * (torch.log(fc / 1600.0) * INV_LN2) - 2.5
        f_tgt = torch.clamp(
            bark_eta * F.relu(bark_mean - p_pink) * fiz_d * 0.55 * f_mask * b_tprot * q_sc, max=4.8
        )
        f_st = ar_env(
            f_tgt,
            math.exp(-hop_s / 0.032),
            torch.exp(-hop_s / rel_s).reshape(-1, 1).expand(bs, N_BARK),
            0.0,
            1,
            backend=ar_bk,
        )
        cf = torch.matmul(tbl["I_mat"], f_st)

        gm = torch.exp(-torch.clamp(ton_st + cf * w_mid, max=6.5) * LN10_20)
        gs = torch.exp(-torch.clamp(ton_st + cf * w_side, max=7.5) * LN10_20)
        zm, zs = 0.5 * (Z[:, 0] + Z[:, 1]) * gm, 0.5 * (Z[:, 0] - Z[:, 1]) * gs
        return torch.stack([zm + zs, zm - zs], dim=1)

    def emit_jsfx(
        self, node: DspNode, st: dict[str, Any], sc_st: dict[str, Any] | None, ctx: JsfxEmitContext
    ) -> None:
        del sc_st
        nid, ad, mem = node.id, node.attr_dict(), ctx.mem
        n_fft_w, half_w, hop_w, rmask, nbk = st["n_fft"], st["half"], st["hop"], st["rmask"], N_BARK
        pb, pe, dbb = (mem.alloc(half_w + 4) for _ in range(3))
        ttg, tsm, tst = (mem.alloc(half_w + 4) for _ in range(3))
        bb0, bb1, bwt, bbk = (mem.alloc(half_w + 4) for _ in range(4))
        be, bklo, bkhi, bfc = (mem.alloc(28) for _ in range(4))
        bmn, btau, beta, bpe = (mem.alloc(28) for _ in range(4))
        bfl, btp, bfm, bfs = (mem.alloc(28) for _ in range(4))
        ctx.extra_init_lines.append(
            f"{nid}_pb={pb}; {nid}_pe={pe}; {nid}_db={dbb}; {nid}_tt={ttg}; {nid}_tsm={tsm}; {nid}_tst={tst}; "
            f"{nid}_b0={bb0}; {nid}_b1={bb1}; {nid}_wt={bwt}; {nid}_bk={bbk}; {nid}_ed={be}; {nid}_klo={bklo}; {nid}_khi={bkhi}; "
            f"{nid}_fc={bfc}; {nid}_mn={bmn}; {nid}_tau={btau}; {nid}_eta={beta}; {nid}_prev_e={bpe}; {nid}_fl={bfl}; {nid}_tp={btp}; {nid}_fm={bfm}; {nid}_fs={bfs};"
        )
        ctx.extra_init_lines.append(
            f"wola_init_bark_edges({nid}_ed); {nid}_b=0; loop({nbk}, {nid}_fc[{nid}_b]=sqrt({nid}_ed[{nid}_b]*{nid}_ed[{nid}_b+1]); {nid}_prev_e[{nid}_b]=-120.0; {nid}_tp[{nid}_b]=1.0; {nid}_b+=1;); {nid}_k=0; loop({half_w + 1}, {nid}_pe[{nid}_k]=0.00000000000001; {nid}_k+=1;);"
        )
        ctx.init_clr.append(f"{nid}_rmse = 0.00000001; {nid}_br = -40.0; {nid}_bri = 0;")
        fm_e = eel_log_mask_expr(
            f"{nid}_f",
            f"{nid}_fmin",
            f"{nid}_fmax",
            lo_mul=0.78,
            lo_span=1.55,
            hi_mul=1.22,
            hi_span=1.50,
        )
        ctx.update_lines.extend(
            [
                f"  {nid}_tmin = {ctx.eel(ad['tonal_min_hz'])}; {nid}_tmax = max({nid}_tmin+200.0, {ctx.eel(ad['tonal_max_hz'])});",
                f"  {nid}_fmin = {ctx.eel(ad['fizz_min_hz'])}; {nid}_fmax = max({nid}_fmin+400.0, {ctx.eel(ad['fizz_max_hz'])});",
                f"  {nid}_td = ({ctx.eel(ad['tonal_pct'])})*0.01; {nid}_fd = ({ctx.eel(ad['fizz_pct'])})*0.01; {nid}_sb = ({ctx.eel(ad['side_bias_pct'])})*0.01;",
                f"  {nid}_tprot = ({ctx.eel(ad['transient_protect_pct'])})*0.01; {nid}_rels = max(0.025, ({ctx.eel(ad['rel_ms'])})*0.001); {nid}_qg = {ctx.eel(ad['quiet_guard_db'])};",
                f"  {nid}_sb >= 0.5 ? ({nid}_ws=1.0; {nid}_wm=(1.0-{nid}_sb)/max({nid}_sb,0.01);) : ({nid}_wm=1.0; {nid}_ws={nid}_sb/max(1.0-{nid}_sb,0.01););",
                f"  {nid}_hs={hop_w}/sr_s; {nid}_bhz=sr_s/{n_fft_w}; {nid}_pn=1.0/(({n_fft_w}*0.25)*({n_fft_w}*0.25)); {nid}_iln2=1.0/log(2.0);",
                f"  {nid}_pa=exp(-{nid}_hs/0.026); {nid}_pr=exp(-{nid}_hs/{nid}_rels); {nid}_ta=exp(-{nid}_hs/0.024); {nid}_tr=exp(-{nid}_hs/{nid}_rels);",
                f"  {nid}_fa=exp(-{nid}_hs/0.032); {nid}_fr=exp(-{nid}_hs/{nid}_rels); {nid}_flr=exp(-{nid}_hs/0.045); {nid}_ra=exp(-{nid}_hs/0.030); {nid}_rr=exp(-{nid}_hs/0.180); {nid}_bsa=exp(-{nid}_hs/0.180);",
                f"  {nid}_kt0=max(4,min({half_w - 4},floor({nid}_tmin/{nid}_bhz+0.5))); {nid}_kt1=max({nid}_kt0+2,min({half_w - 2},floor({nid}_tmax/{nid}_bhz+0.5)));",
                eel_bark_bins_init(nid, half_w, nbk),
                f"  {nid}_b=0; loop({nbk}, {nid}_f={nid}_fc[{nid}_b]; {nid}_fm[{nid}_b]={fm_e}; {nid}_b+=1;);",
                f"  {nid}_k=0; loop({half_w + 1}, {nid}_bk[{nid}_k]=max(0,min({nbk - 1},floor(wola_hz_to_bark({nid}_k*{nid}_bhz)))); {nid}_k+=1;);",
            ]
        )
        st["hop_lines"] = [
            f"  {st['hc']} = 0;",
            f"  {nid}_fp = 0.0; {nid}_idx = {st['ip']}; {nid}_i = 0; loop({n_fft_w}, {nid}_w={st['win']}[{nid}_i]; {nid}_xl={st['inL']}[{nid}_idx]; {nid}_xr={st['inR']}[{nid}_idx]; {nid}_fp+=0.5*({nid}_xl*{nid}_xl+{nid}_xr*{nid}_xr); {nid}_i2={nid}_i*2; {st['fftL']}[{nid}_i2]={nid}_xl*{nid}_w; {st['fftL']}[{nid}_i2+1]=0.0; {st['fftR']}[{nid}_i2]={nid}_xr*{nid}_w; {st['fftR']}[{nid}_i2+1]=0.0; {nid}_idx=({nid}_idx+1)&{rmask}; {nid}_i+=1;);",
            f"  {nid}_fp /= {n_fft_w}; {nid}_rmse = {nid}_fp > {nid}_rmse ? ({nid}_ra*{nid}_rmse+(1.0-{nid}_ra)*{nid}_fp) : ({nid}_rr*{nid}_rmse+(1.0-{nid}_rr)*{nid}_fp);",
            f"  {nid}_qsc = max(0.0, min(1.0, (log({nid}_rmse+0.000000000000000001)*ALC_LN10_INV_10 - {nid}_qg) / 12.0));",
            f"  fft({st['fftL']}, {n_fft_w}); fft_permute({st['fftL']}, {n_fft_w}); fft({st['fftR']}, {n_fft_w}); fft_permute({st['fftR']}, {n_fft_w});",
            f"  (({nid}_td > 0.0001 || {nid}_fd > 0.0001) && {nid}_qsc > 0.0001) ? (",
            f"    {nid}_k=0; loop({half_w + 1}, {nid}_k2={nid}_k*2; {nid}_p=0.5*({st['fftL']}[{nid}_k2]*{st['fftL']}[{nid}_k2]+{st['fftL']}[{nid}_k2+1]*{st['fftL']}[{nid}_k2+1]+{st['fftR']}[{nid}_k2]*{st['fftR']}[{nid}_k2]+{st['fftR']}[{nid}_k2+1]*{st['fftR']}[{nid}_k2+1])*{nid}_pn; {nid}_pb[{nid}_k]={nid}_p;",
            f"      {nid}_v={nid}_pe[{nid}_k]; {nid}_v={nid}_p>{nid}_v?({nid}_pa*{nid}_v+(1.0-{nid}_pa)*{nid}_p):({nid}_pr*{nid}_v+(1.0-{nid}_pr)*{nid}_p); {nid}_pe[{nid}_k]={nid}_v; {nid}_db[{nid}_k]=log({nid}_v+0.000000000000000001)*ALC_LN10_INV_10; {nid}_tt[{nid}_k]=0.0; {nid}_k+=1;);",
            f"    {nid}_bsm=0.0; {nid}_bcn=0; {nid}_b=0; loop({nbk}, {nid}_kl={nid}_klo[{nid}_b]; {nid}_kh={nid}_khi[{nid}_b]; {nid}_nb={nid}_kh-{nid}_kl+1; {nid}_spv=0.0; {nid}_srw=0.0; {nid}_sln=0.0; {nid}_sdb=0.0; {nid}_k={nid}_kl;",
            f"      loop({nid}_nb, {nid}_pv={nid}_pe[{nid}_k]+0.000000000000000001; {nid}_spv+={nid}_pv; {nid}_srw+={nid}_pb[{nid}_k]; {nid}_sln+=log({nid}_pv); {nid}_sdb+={nid}_db[{nid}_k]; {nid}_k+=1;);",
            f"      {nid}_mdb={nid}_sdb/{nid}_nb; {nid}_mn[{nid}_b]={nid}_mdb; {nid}_sfm=exp({nid}_sln/{nid}_nb)/({nid}_spv/{nid}_nb+0.000000000000000001); {nid}_tau[{nid}_b]=max(0.0,min(1.0,(0.58-{nid}_sfm)/0.38)); {nid}_eta[{nid}_b]=max(0.0,min(1.0,({nid}_sfm-0.45)/0.32));",
            f"      {nid}_et=log({nid}_srw+0.000000000000000001)*ALC_LN10_INV_10; {nid}_pf=max(0.0,{nid}_et-{nid}_prev_e[{nid}_b]); {nid}_prev_e[{nid}_b]={nid}_et; {nid}_fe={nid}_fl[{nid}_b]; {nid}_fe={nid}_pf>{nid}_fe?{nid}_pf:({nid}_flr*{nid}_fe+(1.0-{nid}_flr)*{nid}_pf); {nid}_fl[{nid}_b]={nid}_fe; {nid}_tp[{nid}_b]=1.0-{nid}_tprot*max(0.0,min(1.0,({nid}_fe-1.8)/6.0));",
            f"      ({nid}_b>=9 && {nid}_b<=14)?({nid}_bsm+={nid}_mdb; {nid}_bcn+=1;); {nid}_b+=1;);",
            f"    {nid}_cb={nid}_bsm/max({nid}_bcn,1); {nid}_bri==0?({nid}_br={nid}_cb; {nid}_bri=1;):({nid}_br={nid}_bsa*{nid}_br+(1.0-{nid}_bsa)*{nid}_cb;);",
            f"    {nid}_td>0.0001?({nid}_k={nid}_kt0; loop({nid}_kt1-{nid}_kt0+1, {nid}_b={nid}_bk[{nid}_k]; {nid}_tb={nid}_tau[{nid}_b]; {nid}_tb>0.01?({nid}_pr0={nid}_db[{nid}_k]-{nid}_mn[{nid}_b]; {nid}_pr0>3.0?({nid}_tt[{nid}_k]=min(6.5,{nid}_tb*({nid}_pr0-3.0)*{nid}_td*0.78*{nid}_tp[{nid}_b]*{nid}_qsc););); {nid}_k+=1;);",
            f"      loop(2, {nid}_tsm[0]=0.0; {nid}_tsm[{half_w}]=0.0; {nid}_k=1; loop({half_w - 1}, {nid}_tsm[{nid}_k]=0.25*{nid}_tt[{nid}_k-1]+0.5*{nid}_tt[{nid}_k]+0.25*{nid}_tt[{nid}_k+1]; {nid}_k+=1;); {nid}_k=1; loop({half_w - 1}, {nid}_tt[{nid}_k]={nid}_tsm[{nid}_k]; {nid}_k+=1;);););",
            f"    {nid}_k=1; loop({half_w - 1}, {nid}_v={nid}_tst[{nid}_k]; {nid}_t={nid}_tt[{nid}_k]; {nid}_tst[{nid}_k]={nid}_t>{nid}_v?({nid}_ta*{nid}_v+(1.0-{nid}_ta)*{nid}_t):({nid}_tr*{nid}_v+(1.0-{nid}_tr)*{nid}_t); {nid}_k+=1;);",
            f"    {nid}_b=0; loop({nbk}, {nid}_ft=0.0; ({nid}_fd>0.0001 && {nid}_fm[{nid}_b]>0.001 && {nid}_eta[{nid}_b]>0.01)?({nid}_fex=max(0.0,{nid}_mn[{nid}_b]-({nid}_br-4.0*(log({nid}_fc[{nid}_b]/1600.0)*{nid}_iln2)-2.5)); {nid}_ft=min(4.8,{nid}_eta[{nid}_b]*{nid}_fex*{nid}_fd*0.55*{nid}_fm[{nid}_b]*{nid}_tp[{nid}_b]*{nid}_qsc););",
            f"      {nid}_v={nid}_fs[{nid}_b]; {nid}_fs[{nid}_b]={nid}_ft>{nid}_v?({nid}_fa*{nid}_v+(1.0-{nid}_fa)*{nid}_ft):({nid}_fr*{nid}_v+(1.0-{nid}_fr)*{nid}_ft); {nid}_b+=1;);",
            f"    {nid}_k=1; loop({half_w - 1}, {nid}_ct={nid}_tst[{nid}_k]; {nid}_i0={nid}_b0[{nid}_k]; {nid}_i1={nid}_b1[{nid}_k]; {nid}_cf={nid}_fs[{nid}_i0]+{nid}_wt[{nid}_k]*({nid}_fs[{nid}_i1]-{nid}_fs[{nid}_i0]); {nid}_cm=min(6.5,{nid}_ct+{nid}_cf*{nid}_wm); {nid}_cs=min(7.5,{nid}_ct+{nid}_cf*{nid}_ws); ({nid}_cm>0.0001||{nid}_cs>0.0001)?wola_apply_ms_pair({st['fftL']},{st['fftR']},{nid}_k,{n_fft_w},exp(-{nid}_cm*ALC_LN10_20),exp(-{nid}_cs*ALC_LN10_20)); {nid}_k+=1;);",
            f"  ) : ({nid}_b=0; loop({nbk}, {nid}_fs[{nid}_b]*={nid}_fr; {nid}_b+=1;););",
        ]
        st["skip_ifft"] = False
        st["is_pair"] = False
