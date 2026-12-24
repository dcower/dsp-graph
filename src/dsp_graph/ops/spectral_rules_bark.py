"""Zwicker 24-Bark spectral rules: `bark_unmask_sc`, `auditory_unmask`, `tonal_fizz_dual`."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from dsp_graph._core_helpers.diff_ar_ops import ar_env
from dsp_graph.core.graph import DspNode
from dsp_graph.ops.base import JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.spectral_wola import (
    INV_LN2,
    LN10_20,
    LN10_INV_10,
    register_spectral_rule,
)


@register_spectral_rule("bark_unmask_sc")
class BarkUnmaskSCRule:
    """Dual-STFT sidechain Bark masking blame-allocation dynamic M/S unmasker."""

    rule_name = "bark_unmask_sc"

    def apply_torch(
        self,
        node: DspNode,
        Z: torch.Tensor,
        ctrls: list[torch.Tensor],
        Z_sc: torch.Tensor | None,
        tbl: dict[str, torch.Tensor],
        ctx: TorchLowerContext,
    ) -> torch.Tensor:
        del ctrls
        assert Z_sc is not None
        ad = node.attr_dict()
        n_fft_w, hop_w = int(ad["n_fft"]), int(ad["hop"])
        bs, t_len, dt_r = ctx.batch_size, Z.shape[-1], Z.real.dtype
        hop_s = hop_w / max(float(ctx.sr), 8000.0)
        ar_bk = "torch" if dt_r == torch.float64 else ctx.ar_backend
        fft_pn = 1.0 / ((n_fft_w * 0.25) ** 2)
        min_hz = ctx.eval_val(ad["min_hz"])
        max_hz = torch.maximum(min_hz + 300.0, ctx.eval_val(ad["max_hz"]))
        max_cut = ctx.eval_val(ad["max_cut_db"])
        depth = ctx.eval_val(ad["depth_pct"]) * 0.01
        margin_db = ctx.eval_val(ad["margin_db"])
        att_ms, rel_ms = ctx.eval_val(ad["att_ms"]), ctx.eval_val(ad["rel_ms"])
        mid_foc = ctx.eval_val(ad["mid_focus_pct"]) * 0.01
        comp_amt = ctx.eval_val(ad["zero_sum_pct"]) * 0.01
        sc_gate = ctx.eval_val(ad["sc_gate_db"])
        trig = (ctx.eval_val(ad["transient_trig_pct"]) * 0.01).clamp(0.0, 1.0)

        ZM, ZS, ZSC = (
            0.5 * (Z[:, 0] + Z[:, 1]),
            0.5 * (Z[:, 0] - Z[:, 1]),
            0.5 * (Z_sc[:, 0] + Z_sc[:, 1]),
        )
        pmk = (ZM.real**2 + ZM.imag**2) * fft_pn
        psk = (ZS.real**2 + ZS.imag**2) * fft_pn
        ptk = (ZSC.real**2 + ZSC.imag**2) * fft_pn
        b_m, s_b, nb = tbl["B_mat"], tbl["S_bark"], tbl["nb_arr"].view(1, 24, 1)
        pm_mid, pm_side, pt = torch.matmul(b_m, pmk), torch.matmul(b_m, psk), torch.matmul(b_m, ptk)
        pm = 2.0 * (0.75 * pm_mid + 0.25 * pm_side)
        cm_sp = torch.matmul(s_b, pm)
        sfm_db = (
            torch.matmul(b_m, torch.log(pmk + psk + 1e-18)) / nb
            - torch.log((pm_mid + pm_side) / nb + 1e-18)
        ) * LN10_INV_10
        tau = torch.clamp((-sfm_db - 1.2) / 9.0, 0.0, 1.0)
        tm_db = 10.0 * torch.log10(cm_sp + 1e-18) - (4.5 + 3.5 * tau)
        pt_db = 10.0 * torch.log10(pt + 1e-18)
        sc_pwr = torch.clamp(
            (ZSC.real**2 + ZSC.imag**2).sum(dim=1) * (2.0 / (n_fft_w * n_fft_w * 0.375)), min=0.0
        )
        ex_b = (
            F.relu(tm_db - pt_db + margin_db)
            * torch.sigmoid(2.0 * (10.0 * torch.log10(sc_pwr + 1e-18).unsqueeze(1) - sc_gate))
            * torch.sigmoid(2.0 * (pt_db - (sc_gate - 6.0)))
        )
        blame = pm * torch.matmul(s_b.T, ex_b / (cm_sp + 1e-18))
        log_fc = torch.log(tbl["bark_fc"])
        b_mask = (
            torch.clamp((log_fc - torch.log(min_hz * 0.72)) / math.log(1.65), 0.0, 1.0)
            * torch.clamp((torch.log(max_hz * 1.25) - log_fc) / math.log(1.55), 0.0, 1.0)
        ).view(1, 24, 1)
        att_fl, rel_fl = 0.010 * (1.0 - trig) + 0.002 * trig, 0.035 * (1.0 - trig) + 0.025 * trig
        att_a = torch.exp(-hop_s / torch.maximum(att_ms * 0.001, att_fl)).expand(bs, 24)
        rel_a = torch.exp(-hop_s / torch.maximum(rel_ms * 0.001, rel_fl)).expand(bs, 24)
        if float(trig.detach().item()) > 1e-5 or trig.requires_grad:
            sc_env = torch.sqrt(sc_pwr + 1e-18)
            sc_f = ar_env(
                sc_env, math.exp(-hop_s / 0.002), math.exp(-hop_s / 0.035), 0.0, 1, backend=ar_bk
            )
            sc_s = ar_env(
                sc_env, math.exp(-hop_s / 0.220), math.exp(-hop_s / 0.220), 0.0, 1, backend=ar_bk
            )
            eff_tg: Any = (
                (1.0 - trig)
                + trig
                * torch.sigmoid(1.5 * (20.0 * torch.log10((sc_f + 1e-7) / (sc_s + 1e-7)) - 2.0))
            ).unsqueeze(1)
        else:
            eff_tg = 1.0
        tgt_m = torch.minimum(max_cut, blame * depth * 0.30) * b_mask * eff_tg
        cut_m = torch.clamp(ar_env(tgt_m, att_a, rel_a, 0.0, 1, backend=ar_bk), min=0.0)
        cut_s = cut_m * (1.0 - mid_foc)
        lost_p = F.relu(
            (
                pm_mid * (1.0 - torch.pow(10.0, -cut_m / 10.0))
                + pm_side * (1.0 - torch.pow(10.0, -cut_s / 10.0))
            ).sum(dim=1)
        )
        unm_w = torch.sigmoid(12.0 * (0.35 - blame)) * tbl["cmask"].view(1, 24, 1)
        unm_p = ((pm_mid + pm_side) * unm_w).sum(dim=1)
        tgt_comp = torch.minimum(
            torch.tensor(0.65, dtype=dt_r, device=ctx.device),
            comp_amt * 10.0 * torch.log10(torch.clamp(1.0 + lost_p / (unm_p + 1e-9), min=1e-6)),
        )
        comp_env = torch.clamp(
            ar_env(
                tgt_comp,
                att_a[:, 0],
                torch.tensor(math.exp(-hop_s / 0.140), dtype=dt_r, device=ctx.device).expand(bs),
                0.0,
                1,
                backend=ar_bk,
            ),
            min=0.0,
        )
        lift = unm_w * comp_env.unsqueeze(1)
        eff = F.pad(
            torch.stack([cut_m - lift, cut_s - lift], dim=1).reshape(bs * 2, 24, t_len),
            (0, 0, 1, 1),
            mode="replicate",
        )
        sm = (0.20 * eff[:, :-2] + 0.60 * eff[:, 1:-1] + 0.20 * eff[:, 2:]).reshape(
            bs, 2, 24, t_len
        )
        zmo = ZM * torch.exp(-torch.matmul(tbl["I_mat"], sm[:, 0]) * LN10_20)
        zso = ZS * torch.exp(-torch.matmul(tbl["I_mat"], sm[:, 1]) * LN10_20)
        return torch.stack([zmo + zso, zmo - zso], dim=1)

    def emit_jsfx(
        self, node: DspNode, st: dict[str, Any], sc_st: dict[str, Any] | None, ctx: JsfxEmitContext
    ) -> None:
        assert sc_st is not None
        nid, ad, mem = node.id, node.attr_dict(), ctx.mem
        n_fft_w, half_w, hop_w, rmask, nbk = st["n_fft"], st["half"], st["hop"], st["rmask"], 24
        bb0, bb1, bwt = mem.alloc(half_w + 4), mem.alloc(half_w + 4), mem.alloc(half_w + 4)
        be, bklo, bkhi, bfc = mem.alloc(28), mem.alloc(28), mem.alloc(28), mem.alloc(28)
        bmk, bcm, bpm, bpmm = mem.alloc(28), mem.alloc(28), mem.alloc(28), mem.alloc(28)
        bpms, bpt, btau, bbl = mem.alloc(28), mem.alloc(28), mem.alloc(28), mem.alloc(28)
        bcm_m, bcs, bsm, bss, spmat = (
            mem.alloc(28),
            mem.alloc(28),
            mem.alloc(28),
            mem.alloc(28),
            mem.alloc(600),
        )
        ctx.extra_init_lines.append(
            f"{nid}_b0={bb0}; {nid}_b1={bb1}; {nid}_wt={bwt}; {nid}_ed={be}; {nid}_klo={bklo}; {nid}_khi={bkhi}; {nid}_fc={bfc}; "
            f"{nid}_mk={bmk}; {nid}_cmask={bcm}; {nid}_b_pm={bpm}; {nid}_b_pmm={bpmm}; {nid}_b_pms={bpms}; {nid}_b_pt={bpt}; "
            f"{nid}_tau={btau}; {nid}_bl={bbl}; {nid}_cutm={bcm_m}; {nid}_cuts={bcs}; {nid}_smm={bsm}; {nid}_sms={bss}; {nid}_sp={spmat};"
        )
        ctx.extra_init_lines.append(
            f"wola_init_bark_edges({nid}_ed); wola_init_spread_mat({nid}_sp, {nbk}); {nid}_b=0; loop({nbk}, {nid}_fc[{nid}_b]=sqrt({nid}_ed[{nid}_b]*{nid}_ed[{nid}_b+1]); {nid}_b+=1;);"
        )
        ctx.init_clr.append(f"{nid}_cenv = 0.0; {nid}_sf = 0.0; {nid}_ss = 0.0;")
        ctx.update_lines.extend(
            [
                f"  {nid}_minf = {ctx.eel(ad['min_hz'])}; {nid}_maxf = max({nid}_minf + 300.0, {ctx.eel(ad['max_hz'])});",
                f"  {nid}_mcut = {ctx.eel(ad['max_cut_db'])}; {nid}_dep = ({ctx.eel(ad['depth_pct'])}) * 0.01; {nid}_mgn = {ctx.eel(ad['margin_db'])};",
                f"  {nid}_mfoc = ({ctx.eel(ad['mid_focus_pct'])}) * 0.01; {nid}_sfoc = 1.0 - {nid}_mfoc; {nid}_cmp = ({ctx.eel(ad['zero_sum_pct'])}) * 0.01;",
                f"  {nid}_gate = {ctx.eel(ad['sc_gate_db'])}; {nid}_trig = max(0.0, min(1.0, ({ctx.eel(ad['transient_trig_pct'])}) * 0.01));",
                f"  {nid}_hs = {hop_w} / sr_s; {nid}_bhz = sr_s / {n_fft_w}; {nid}_pn = 1.0 / (({n_fft_w}*0.25)*({n_fft_w}*0.25));",
                f"  {nid}_afl = 0.010*(1.0-{nid}_trig)+0.002*{nid}_trig; {nid}_rfl = 0.035*(1.0-{nid}_trig)+0.025*{nid}_trig;",
                f"  {nid}_aa = exp(-{nid}_hs/max({nid}_afl, ({ctx.eel(ad['att_ms'])})*0.001)); {nid}_ra = exp(-{nid}_hs/max({nid}_rfl, ({ctx.eel(ad['rel_ms'])})*0.001));",
                f"  {nid}_cra = exp(-{nid}_hs/0.140); {nid}_sfa = exp(-{nid}_hs/0.002); {nid}_sfr = exp(-{nid}_hs/0.035); {nid}_ssa = exp(-{nid}_hs/0.220);",
                f"  wola_init_bark_bins({nid}_klo, {nid}_khi, {nid}_ed, {half_w}, {nid}_bhz, sr_s, {nbk}); wola_init_bark_interp({nid}_b0, {nid}_b1, {nid}_wt, {half_w}, {nid}_bhz, {nbk});",
                f"  {nid}_b=0; loop({nbk}, {nid}_f={nid}_fc[{nid}_b]; {nid}_mk[{nid}_b]=max(0.0,min(1.0,(log({nid}_f)-log({nid}_minf*0.72))/log(1.65)))*max(0.0,min(1.0,(log({nid}_maxf*1.25)-log({nid}_f))/log(1.55))); {nid}_cmask[{nid}_b]=max(0.0,min(1.0,(log({nid}_f)-log(220.0))/log(1.55)))*max(0.0,min(1.0,(log(4800.0)-log({nid}_f))/log(1.45))); {nid}_b+=1;);",
            ]
        )
        st["hop_lines"] = [
            f"  {st['hc']} = 0;",
            f"  {nid}_scp = 0.0; {nid}_idx = {st['ip']}; {nid}_i = 0;",
            f"  loop({n_fft_w}, {nid}_w={st['win']}[{nid}_i]; {nid}_i2={nid}_i*2; {nid}_sv=0.5*({sc_st['inL']}[{nid}_idx]+{sc_st['inR']}[{nid}_idx]); {nid}_scp+={nid}_sv*{nid}_sv;",
            f"    {st['fftL']}[{nid}_i2]={st['inL']}[{nid}_idx]*{nid}_w; {st['fftL']}[{nid}_i2+1]=0.0; {st['fftR']}[{nid}_i2]={st['inR']}[{nid}_idx]*{nid}_w; {st['fftR']}[{nid}_i2+1]=0.0;",
            f"    {sc_st['fftL']}[{nid}_i2]={nid}_sv*{nid}_w; {sc_st['fftL']}[{nid}_i2+1]=0.0; {nid}_idx=({nid}_idx+1)&{rmask}; {nid}_i+=1;);",
            f"  {nid}_scdb = log({nid}_scp/{n_fft_w}+0.000000000000000001)*ALC_LN10_INV_10; {nid}_etg = 1.0;",
            f"  {nid}_trig > 0.0001 ? ({nid}_se=sqrt({nid}_scp/{n_fft_w}+0.000000000000000001); {nid}_sf={nid}_se>{nid}_sf?({nid}_sfa*{nid}_sf+(1.0-{nid}_sfa)*{nid}_se):({nid}_sfr*{nid}_sf+(1.0-{nid}_sfr)*{nid}_se); {nid}_ss={nid}_ssa*{nid}_ss+(1.0-{nid}_ssa)*{nid}_se; {nid}_tdb=log(({nid}_sf+0.0000001)/({nid}_ss+0.0000001))*ALC_LN10_INV_20; {nid}_etg=(1.0-{nid}_trig)+{nid}_trig*(1.0/(1.0+exp(-1.5*({nid}_tdb-2.0)))););",
            f"  fft({st['fftL']}, {n_fft_w}); fft_permute({st['fftL']}, {n_fft_w}); fft({st['fftR']}, {n_fft_w}); fft_permute({st['fftR']}, {n_fft_w}); fft({sc_st['fftL']}, {n_fft_w}); fft_permute({sc_st['fftL']}, {n_fft_w});",
            f"  ({nid}_dep > 0.0001 && {nid}_mcut > 0.0001) ? (",
            f"    {nid}_b=0; loop({nbk}, {nid}_kl={nid}_klo[{nid}_b]; {nid}_kh={nid}_khi[{nid}_b]; {nid}_nb={nid}_kh-{nid}_kl+1; {nid}_pmm=0.0; {nid}_pms=0.0; {nid}_pts=0.0; {nid}_sln=0.0; {nid}_k={nid}_kl;",
            f"      loop({nid}_nb, {nid}_k2={nid}_k*2; {nid}_lr={st['fftL']}[{nid}_k2]; {nid}_li={st['fftL']}[{nid}_k2+1]; {nid}_rr={st['fftR']}[{nid}_k2]; {nid}_ri={st['fftR']}[{nid}_k2+1]; {nid}_mre=0.5*({nid}_lr+{nid}_rr); {nid}_mim=0.5*({nid}_li+{nid}_ri); {nid}_sre=0.5*({nid}_lr-{nid}_rr); {nid}_sim=0.5*({nid}_li-{nid}_ri);",
            f"        {nid}_pk=({nid}_mre*{nid}_mre+{nid}_mim*{nid}_mim)*{nid}_pn; {nid}_ps=({nid}_sre*{nid}_sre+{nid}_sim*{nid}_sim)*{nid}_pn; {nid}_pmm+={nid}_pk; {nid}_pms+={nid}_ps; {nid}_sln+=log({nid}_pk+{nid}_ps+0.000000000000000001);",
            f"        {nid}_sr={sc_st['fftL']}[{nid}_k2]; {nid}_si={sc_st['fftL']}[{nid}_k2+1]; {nid}_pts+=({nid}_sr*{nid}_sr+{nid}_si*{nid}_si)*{nid}_pn; {nid}_k+=1;);",
            f"      {nid}_b_pmm[{nid}_b]={nid}_pmm; {nid}_b_pms[{nid}_b]={nid}_pms; {nid}_b_pm[{nid}_b]=2.0*(0.75*{nid}_pmm+0.25*{nid}_pms); {nid}_b_pt[{nid}_b]={nid}_pts;",
            f"      {nid}_am=({nid}_pmm+{nid}_pms)/{nid}_nb; {nid}_sfm=({nid}_sln/{nid}_nb-log({nid}_am+0.000000000000000001))*ALC_LN10_INV_10; {nid}_tau[{nid}_b]=max(0.0,min(1.0,(-{nid}_sfm-1.2)/9.0)); {nid}_bl[{nid}_b]=0.0; {nid}_b+=1;);",
            f"    {nid}_scdb > {nid}_gate ? ({nid}_b=0; loop({nbk}, {nid}_ptd=log({nid}_b_pt[{nid}_b]+0.000000000000000001)*ALC_LN10_INV_10; {nid}_ptd>({nid}_gate-6.0)?(",
            f"      {nid}_cmv=0.0; {nid}_ro={nid}_b*{nbk}; {nid}_i=0; loop({nbk}, {nid}_cmv+={nid}_sp[{nid}_ro+{nid}_i]*{nid}_b_pm[{nid}_i]; {nid}_i+=1;);",
            f"      {nid}_tmd=log({nid}_cmv+0.000000000000000001)*ALC_LN10_INV_10-(4.5+3.5*{nid}_tau[{nid}_b]); {nid}_ex=max(0.0,{nid}_tmd-{nid}_ptd+{nid}_mgn);",
            f"      {nid}_ex>0.001?({nid}_icm=1.0/max({nid}_cmv,0.000000000000000001); {nid}_i=0; loop({nbk}, {nid}_bl[{nid}_i]+=({nid}_sp[{nid}_ro+{nid}_i]*{nid}_b_pm[{nid}_i]*{nid}_icm)*{nid}_ex; {nid}_i+=1;););); {nid}_b+=1;););",
            f"    {nid}_lp=0.0; {nid}_up=0.0; {nid}_i=0; loop({nbk}, {nid}_tm=min({nid}_mcut,{nid}_bl[{nid}_i]*{nid}_dep*0.30)*{nid}_mk[{nid}_i]*{nid}_etg; {nid}_ts={nid}_tm*{nid}_sfoc;",
            f"      {nid}_v={nid}_cutm[{nid}_i]; {nid}_v={nid}_tm>{nid}_v?({nid}_aa*{nid}_v+(1.0-{nid}_aa)*{nid}_tm):({nid}_ra*{nid}_v+(1.0-{nid}_ra)*{nid}_tm); {nid}_cutm[{nid}_i]={nid}_v;",
            f"      {nid}_w={nid}_cuts[{nid}_i]; {nid}_w={nid}_ts>{nid}_w?({nid}_aa*{nid}_w+(1.0-{nid}_aa)*{nid}_ts):({nid}_ra*{nid}_w+(1.0-{nid}_ra)*{nid}_ts); {nid}_cuts[{nid}_i]={nid}_w;",
            f"      {nid}_v>0.01?({nid}_lp+={nid}_b_pmm[{nid}_i]*(1.0-exp(-{nid}_v*log(10.0)/10.0))+{nid}_b_pms[{nid}_i]*(1.0-exp(-{nid}_w*log(10.0)/10.0)););",
            f"      ({nid}_bl[{nid}_i]<0.35 && {nid}_cmask[{nid}_i]>0.01)?({nid}_up+=({nid}_b_pmm[{nid}_i]+{nid}_b_pms[{nid}_i])*{nid}_cmask[{nid}_i];); {nid}_i+=1;);",
            f"    {nid}_tc=0.0; ({nid}_cmp>0.001 && {nid}_lp>0.0000000001 && {nid}_up>0.000000001)?({nid}_tc=min(0.65,{nid}_cmp*log(1.0+{nid}_lp/{nid}_up)*ALC_LN10_INV_10););",
            f"    {nid}_cenv={nid}_tc>{nid}_cenv?({nid}_aa*{nid}_cenv+(1.0-{nid}_aa)*{nid}_tc):({nid}_cra*{nid}_cenv+(1.0-{nid}_cra)*{nid}_tc);",
            f"    {nid}_i=0; loop({nbk}, {nid}_m1=max(0,{nid}_i-1); {nid}_p1=min({nbk - 1},{nid}_i+1); {nid}_l0=({nid}_bl[{nid}_i]<0.35)?({nid}_cenv*{nid}_cmask[{nid}_i]):0.0; {nid}_lm=({nid}_bl[{nid}_m1]<0.35)?({nid}_cenv*{nid}_cmask[{nid}_m1]):0.0; {nid}_lp1=({nid}_bl[{nid}_p1]<0.35)?({nid}_cenv*{nid}_cmask[{nid}_p1]):0.0;",
            f"      {nid}_smm[{nid}_i]=0.20*({nid}_cutm[{nid}_m1]-{nid}_lm)+0.60*({nid}_cutm[{nid}_i]-{nid}_l0)+0.20*({nid}_cutm[{nid}_p1]-{nid}_lp1);",
            f"      {nid}_sms[{nid}_i]=0.20*({nid}_cuts[{nid}_m1]-{nid}_lm)+0.60*({nid}_cuts[{nid}_i]-{nid}_l0)+0.20*({nid}_cuts[{nid}_p1]-{nid}_lp1); {nid}_i+=1;);",
            f"    {nid}_k=1; loop({half_w - 1}, {nid}_i0={nid}_b0[{nid}_k]; {nid}_i1={nid}_b1[{nid}_k]; {nid}_wv={nid}_wt[{nid}_k]; {nid}_mv={nid}_smm[{nid}_i0]+{nid}_wv*({nid}_smm[{nid}_i1]-{nid}_smm[{nid}_i0]); {nid}_sv={nid}_sms[{nid}_i0]+{nid}_wv*({nid}_sms[{nid}_i1]-{nid}_sms[{nid}_i0]);",
            f"      (abs({nid}_mv)>0.0001 || abs({nid}_sv)>0.0001)?wola_apply_ms_pair({st['fftL']},{st['fftR']},{nid}_k,{n_fft_w},exp(-{nid}_mv*ALC_LN10_20),exp(-{nid}_sv*ALC_LN10_20)); {nid}_k+=1;);",
            "  );",
        ]
        st["skip_ifft"] = False
        st["is_pair"] = False


@register_spectral_rule("auditory_unmask")
class AuditoryUnmaskRule:
    """Self-referenced 24-Bark masking tamer/recoverer with 150 Hz HPF Quiet Guard."""

    rule_name = "auditory_unmask"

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
        n_fft_w, hop_w = int(ad["n_fft"]), int(ad["hop"])
        bs, t_len = ctx.batch_size, Z.shape[-1]
        hop_s = hop_w / max(float(ctx.sr), 8000.0)
        ar_bk = "torch" if Z.real.dtype == torch.float64 else ctx.ar_backend
        fft_pn = 1.0 / ((n_fft_w * 0.25) ** 2)
        tame, rec = ctx.eval_val(ad["tame_pct"]) * 0.01, ctx.eval_val(ad["recover_pct"]) * 0.01
        tilt = ctx.eval_val(ad["bright_tilt_db"])
        lo_lim, hi_lim = ctx.eval_val(ad["low_limit_hz"]), ctx.eval_val(ad["high_limit_hz"])
        mm, qg_db = ctx.eval_val(ad["max_move_db"]), ctx.eval_val(ad["quiet_guard_db"])
        pwr = (
            0.5
            * (Z[:, 0].real ** 2 + Z[:, 0].imag ** 2 + Z[:, 1].real ** 2 + Z[:, 1].imag ** 2)
            * fft_pn
            + 1e-18
        )
        hp_fp = (pwr[:, 1:-1, :] * tbl["hp_wt"][1:-1].view(1, -1, 1)).sum(dim=1) / 3.0
        frame_db = torch.clamp(10.0 * torch.log10(hp_fp + 1e-18), min=-60.0)
        nw = min(4, t_len)
        rms_db = (
            frame_db
            if nw >= t_len
            else torch.cat(
                [
                    frame_db[:, :nw],
                    ar_env(
                        frame_db[:, nw:],
                        math.exp(-hop_s / 1.500),
                        math.exp(-hop_s / 2.000),
                        frame_db[:, nw - 1].detach(),
                        1,
                        backend=ar_bk,
                    ),
                ],
                dim=-1,
            )
        )
        q_sc = torch.clamp((rms_db - qg_db) / 8.0, 0.0, 1.0).unsqueeze(1)
        b_m, s_b, nb = tbl["B_mat"], tbl["S_bark"], tbl["nb_arr"].view(1, 24, 1)
        b_b = torch.matmul(b_m, pwr)
        b_e = 10.0 * torch.log10(b_b + 1e-18)
        sfm_db = (
            torch.matmul(b_m, torch.log(pwr)) / nb - torch.log(b_b / nb + 1e-18)
        ) * LN10_INV_10
        alp = torch.clamp((-sfm_db - 1.2) / 9.0, 0.0, 1.0)
        fk = tbl["fk_bins"].unsqueeze(0)
        cnt = (
            torch.pow(1000.0 / fk, (3.15 - tilt) / 3.0103)
            * (1.0 + 0.85 * torch.pow(220.0 / fk, 1.15))
            / (1.0 + (fk / 4600.0) ** 3)
        )
        b_ref = 10.0 * torch.log10(torch.matmul(cnt, b_m.T) + 1e-12)
        b_ref = b_ref - b_ref[:, 3:19].mean(dim=1, keepdim=True)
        fc = tbl["bark_fc"].unsqueeze(0)
        b_msk = (
            torch.clamp((torch.log(fc) - torch.log(lo_lim * 0.70)) / math.log(1.90), 0.0, 1.0)
            * torch.clamp((torch.log(hi_lim * 1.15) - torch.log(fc)) / math.log(1.45), 0.0, 1.0)
        ).unsqueeze(-1)
        cur_ro = (b_e[:, 3:19, :] - b_ref[:, 3:19].unsqueeze(-1)).mean(dim=1)
        ra = math.exp(-hop_s / 0.220)
        ro_env = ar_env(cur_ro, ra, ra, cur_ro[:, 0].detach(), 1, backend=ar_bk)
        b_t = 10.0 * torch.log10(torch.matmul(s_b, b_b) + 1e-18) - (
            alp * torch.clamp(14.5 + tbl["bark_idx"].view(1, 24, 1), max=26.0) + (1.0 - alp) * 5.5
        )
        ri = ro_env.unsqueeze(1) + b_ref.unsqueeze(-1)
        up1 = F.relu(
            10.0 * torch.log10(torch.diagonal(s_b, -1).view(1, 23, 1) * b_b[:, :-1, :] + 1e-18)
            - b_e[:, 1:, :]
            + 5.0
        )
        up2 = F.relu(
            10.0 * torch.log10(torch.diagonal(s_b, -2).view(1, 22, 1) * b_b[:, :-2, :] + 1e-18)
            - b_e[:, 2:, :]
            + 7.0
        )
        m_tm = (
            0.72 * F.relu((b_e - ri) - 0.6)
            + 0.28 * torch.clamp(F.pad(up1, (0, 0, 0, 1)) + 0.5 * F.pad(up2, (0, 0, 0, 2)), max=8.0)
        ) * (1.0 + 0.60 * (1.0 - alp))
        m_rc = torch.clamp((alp - 0.15) / 0.45, 0.0, 1.0) * (
            0.70 * F.relu((ri - b_e) - 0.6) + 0.30 * torch.clamp(F.relu((b_t + 4.0) - b_e), max=6.0)
        )
        raw_dg = (
            torch.clamp(rec * 0.85 * m_rc - tame * 0.95 * m_tm, min=-mm, max=0.80 * mm)
            * b_msk
            * q_sc
        )
        wi = torch.pow(b_b + 1e-12, 0.30) * b_msk
        dg = torch.clamp(
            raw_dg
            - (
                (wi * raw_dg).sum(dim=1, keepdim=True)
                / torch.clamp(wi.sum(dim=1, keepdim=True), min=1e-12)
            )
            * b_msk,
            min=-mm,
            max=0.85 * mm,
        )
        b_sm = (
            F.conv1d(
                F.pad(dg.permute(0, 2, 1).reshape(bs * t_len, 1, 24), (1, 1), mode="replicate"),
                tbl["bark_sm_kern"],
            )
            .reshape(bs, t_len, 24)
            .permute(0, 2, 1)
        )
        ga, gr = math.exp(-hop_s / 0.035), math.exp(-hop_s / 0.180)
        b_st = ar_env(F.relu(b_sm), ga, gr, 0.0, 1, backend=ar_bk) - ar_env(
            F.relu(-b_sm), ga, gr, 0.0, 1, backend=ar_bk
        )
        return Z * torch.exp(torch.matmul(tbl["I_mat"], b_st) * LN10_20).unsqueeze(1)

    def emit_jsfx(
        self, node: DspNode, st: dict[str, Any], sc_st: dict[str, Any] | None, ctx: JsfxEmitContext
    ) -> None:
        del sc_st
        nid, ad, mem = node.id, node.attr_dict(), ctx.mem
        n_fft_w, half_w, hop_w, rmask, nbk = st["n_fft"], st["half"], st["hop"], st["rmask"], 24
        pb, bb0, bb1, bwt, hpw = (
            mem.alloc(half_w + 4),
            mem.alloc(half_w + 4),
            mem.alloc(half_w + 4),
            mem.alloc(half_w + 4),
            mem.alloc(half_w + 4),
        )
        be, bklo, bkhi, bfc = mem.alloc(28), mem.alloc(28), mem.alloc(28), mem.alloc(28)
        bref, bmk, b_pow, b_e = mem.alloc(28), mem.alloc(28), mem.alloc(28), mem.alloc(28)
        bal, b_c, b_t, bdg = mem.alloc(28), mem.alloc(28), mem.alloc(28), mem.alloc(28)
        bsm, bst, spmat = mem.alloc(28), mem.alloc(28), mem.alloc(600)
        ctx.extra_init_lines.append(
            f"{nid}_pb={pb}; {nid}_b0={bb0}; {nid}_b1={bb1}; {nid}_wt={bwt}; {nid}_hpw={hpw}; {nid}_ed={be}; {nid}_klo={bklo}; {nid}_khi={bkhi}; "
            f"{nid}_fc={bfc}; {nid}_ref={bref}; {nid}_mk={bmk}; {nid}_bpow={b_pow}; {nid}_b_e={b_e}; {nid}_alp={bal}; {nid}_b_c={b_c}; {nid}_b_t={b_t}; "
            f"{nid}_dg={bdg}; {nid}_sm={bsm}; {nid}_st={bst}; {nid}_sp={spmat};"
        )
        ctx.extra_init_lines.append(
            f"wola_init_bark_edges({nid}_ed); wola_init_spread_mat({nid}_sp, {nbk}); {nid}_b=0; loop({nbk}, {nid}_fc[{nid}_b]=sqrt({nid}_ed[{nid}_b]*{nid}_ed[{nid}_b+1]); {nid}_b+=1;);"
        )
        ctx.init_clr.append(f"{nid}_rmsd = -60.0; {nid}_rmsw = 0; {nid}_ro = -40.0; {nid}_roi = 0;")
        ctx.update_lines.extend(
            [
                f"  {nid}_tm = ({ctx.eel(ad['tame_pct'])})*0.01; {nid}_rc = ({ctx.eel(ad['recover_pct'])})*0.01; {nid}_tilt = {ctx.eel(ad['bright_tilt_db'])};",
                f"  {nid}_lol = {ctx.eel(ad['low_limit_hz'])}; {nid}_hil = {ctx.eel(ad['high_limit_hz'])}; {nid}_mm = {ctx.eel(ad['max_move_db'])}; {nid}_qg = {ctx.eel(ad['quiet_guard_db'])};",
                f"  {nid}_hs = {hop_w}/sr_s; {nid}_bhz = sr_s/{n_fft_w}; {nid}_pn = 1.0/(({n_fft_w}*0.25)*({n_fft_w}*0.25));",
                f"  {nid}_ga=exp(-{nid}_hs/0.035); {nid}_gr=exp(-{nid}_hs/0.180); {nid}_ra=exp(-{nid}_hs/1.500); {nid}_rr=exp(-{nid}_hs/2.000); {nid}_rsa=exp(-{nid}_hs/0.220);",
                f"  wola_init_bark_bins({nid}_klo, {nid}_khi, {nid}_ed, {half_w}, {nid}_bhz, sr_s, {nbk}); wola_init_bark_interp({nid}_b0, {nid}_b1, {nid}_wt, {half_w}, {nid}_bhz, {nbk});",
                f"  {nid}_sexp = (3.15 - {nid}_tilt) / 3.0103; {nid}_rmn = 0.0; {nid}_rcnt = 0; {nid}_b = 0;",
                f"  loop({nbk}, {nid}_rs=0.0; {nid}_kl={nid}_klo[{nid}_b]; {nid}_kh={nid}_khi[{nid}_b]; {nid}_k={nid}_kl; loop({nid}_kh-{nid}_kl+1, {nid}_fk=max(20.0,{nid}_k*{nid}_bhz); {nid}_af={nid}_fk/4600.0; {nid}_bf=220.0/{nid}_fk; {nid}_rs+=((1000.0/{nid}_fk)^{nid}_sexp)*(1.0+0.85*({nid}_bf^1.15))/(1.0+{nid}_af*{nid}_af*{nid}_af); {nid}_k+=1;);",
                f"    {nid}_ref[{nid}_b]=log({nid}_rs+0.000000000001)*ALC_LN10_INV_10; ({nid}_b>=3 && {nid}_b<=18)?({nid}_rmn+={nid}_ref[{nid}_b]; {nid}_rcnt+=1;);",
                f"    {nid}_f={nid}_fc[{nid}_b]; {nid}_mk[{nid}_b]=max(0.0,min(1.0,(log({nid}_f)-log({nid}_lol*0.70))/log(1.90)))*max(0.0,min(1.0,(log({nid}_hil*1.15)-log({nid}_f))/log(1.45))); {nid}_b+=1;);",
                f"  {nid}_rmn /= max({nid}_rcnt, 1); {nid}_b=0; loop({nbk}, {nid}_ref[{nid}_b]-={nid}_rmn; {nid}_b+=1;);",
                f"  {nid}_k=0; loop({half_w + 1}, ({nid}_k==0 || {nid}_k=={half_w})?({nid}_hpw[{nid}_k]=0.0;):({nid}_hr=({nid}_k*{nid}_bhz)/150.0; {nid}_h2={nid}_hr*{nid}_hr; {nid}_h4={nid}_h2*{nid}_h2; {nid}_hpw[{nid}_k]={nid}_h4/(1.0+{nid}_h4);); {nid}_k+=1;);",
            ]
        )
        st["hop_lines"] = [
            f"  {st['hc']} = 0;",
            f"  wola_pack_real({st['fftL']}, {st['inL']}, {st['win']}, {st['ip']}, {n_fft_w}, {rmask}); wola_pack_real({st['fftR']}, {st['inR']}, {st['win']}, {st['ip']}, {n_fft_w}, {rmask});",
            f"  fft({st['fftL']}, {n_fft_w}); fft_permute({st['fftL']}, {n_fft_w}); fft({st['fftR']}, {n_fft_w}); fft_permute({st['fftR']}, {n_fft_w});",
            f"  (({nid}_tm > 0.0001 || {nid}_rc > 0.0001) && {nid}_mm > 0.0001) ? (",
            f"    {nid}_hps=0.0; {nid}_k=0; loop({half_w + 1}, {nid}_k2={nid}_k*2; {nid}_p=0.5*({st['fftL']}[{nid}_k2]*{st['fftL']}[{nid}_k2]+{st['fftL']}[{nid}_k2+1]*{st['fftL']}[{nid}_k2+1]+{st['fftR']}[{nid}_k2]*{st['fftR']}[{nid}_k2]+{st['fftR']}[{nid}_k2+1]*{st['fftR']}[{nid}_k2+1])*{nid}_pn; {nid}_pb[{nid}_k]={nid}_p; {nid}_hps+={nid}_p*{nid}_hpw[{nid}_k]; {nid}_k+=1;);",
            f"    {nid}_fdb = max(-60.0, log({nid}_hps/3.0+0.000000000000000001)*ALC_LN10_INV_10);",
            f"    {nid}_rmsw < 4 ? ({nid}_rmsd={nid}_fdb; {nid}_rmsw+=1;) : ({nid}_rmsd={nid}_fdb>{nid}_rmsd?({nid}_ra*{nid}_rmsd+(1.0-{nid}_ra)*{nid}_fdb):({nid}_rr*{nid}_rmsd+(1.0-{nid}_rr)*{nid}_fdb););",
            f"    {nid}_qsc = max(0.0, min(1.0, ({nid}_rmsd - {nid}_qg) / 8.0));",
            f"    {nid}_rn=0.0; {nid}_rd=0.0; {nid}_b=0; loop({nbk}, {nid}_kl={nid}_klo[{nid}_b]; {nid}_kh={nid}_khi[{nid}_b]; {nid}_nb={nid}_kh-{nid}_kl+1; {nid}_spv=0.0; {nid}_sln=0.0; {nid}_k={nid}_kl; loop({nid}_nb, {nid}_pk={nid}_pb[{nid}_k]+0.000000000000000001; {nid}_spv+={nid}_pk; {nid}_sln+=log({nid}_pk); {nid}_k+=1;);",
            f"      {nid}_bpow[{nid}_b]={nid}_spv; {nid}_eb=log({nid}_spv+0.000000000000000001)*ALC_LN10_INV_10; {nid}_b_e[{nid}_b]={nid}_eb; {nid}_sfm=({nid}_sln/{nid}_nb-log({nid}_spv/{nid}_nb+0.000000000000000001))*ALC_LN10_INV_10; {nid}_alp[{nid}_b]=max(0.0,min(1.0,(-{nid}_sfm-1.2)/9.0)); ({nid}_b>=3 && {nid}_b<=18)?({nid}_rn+={nid}_eb-{nid}_ref[{nid}_b]; {nid}_rd+=1.0;); {nid}_b+=1;);",
            f"    {nid}_cro={nid}_rn/max({nid}_rd,0.000000000001); {nid}_roi==0?({nid}_ro={nid}_cro; {nid}_roi=1;):({nid}_ro={nid}_rsa*{nid}_ro+(1.0-{nid}_rsa)*{nid}_cro;);",
            f"    {nid}_i=0; loop({nbk}, {nid}_ci=0.0; {nid}_rw={nid}_i*{nbk}; {nid}_j=0; loop({nbk}, {nid}_ci+={nid}_sp[{nid}_rw+{nid}_j]*{nid}_bpow[{nid}_j]; {nid}_j+=1;); {nid}_b_c[{nid}_i]={nid}_ci; {nid}_ai={nid}_alp[{nid}_i]; {nid}_b_t[{nid}_i]=log({nid}_ci+0.000000000000000001)*ALC_LN10_INV_10-({nid}_ai*min(26.0,14.5+{nid}_i)+(1.0-{nid}_ai)*5.5); {nid}_i+=1;);",
            f"    {nid}_ws=0.0; {nid}_gws=0.0; {nid}_i=0; loop({nbk}, {nid}_ei={nid}_b_e[{nid}_i]; {nid}_ri={nid}_ro+{nid}_ref[{nid}_i]; {nid}_ai={nid}_alp[{nid}_i]; {nid}_mi={nid}_mk[{nid}_i]; {nid}_exr=max(0.0,({nid}_ei-{nid}_ri)-0.6); {nid}_um=0.0;",
            f"      {nid}_i<{nbk - 1}?({nid}_um+=max(0.0,log({nid}_sp[({nid}_i+1)*{nbk}+{nid}_i]*{nid}_bpow[{nid}_i]+0.000000000000000001)*ALC_LN10_INV_10-{nid}_b_e[{nid}_i+1]+5.0););",
            f"      {nid}_i<{nbk - 2}?({nid}_um+=0.5*max(0.0,log({nid}_sp[({nid}_i+2)*{nbk}+{nid}_i]*{nid}_bpow[{nid}_i]+0.000000000000000001)*ALC_LN10_INV_10-{nid}_b_e[{nid}_i+2]+7.0););",
            f"      {nid}_mt=(0.72*{nid}_exr+0.28*min({nid}_um,8.0))*(1.0+0.60*(1.0-{nid}_ai)); {nid}_mr=max(0.0,min(1.0,({nid}_ai-0.15)/0.45))*(0.70*max(0.0,({nid}_ri-{nid}_ei)-0.6)+0.30*min(max(0.0,({nid}_b_t[{nid}_i]+4.0)-{nid}_ei),6.0));",
            f"      {nid}_rdg=max(-{nid}_mm,min(0.80*{nid}_mm,{nid}_rc*0.85*{nid}_mr-{nid}_tm*0.95*{nid}_mt))*{nid}_mi*{nid}_qsc; {nid}_dg[{nid}_i]={nid}_rdg; {nid}_wi=(({nid}_bpow[{nid}_i]+0.000000000001)^0.30)*{nid}_mi; {nid}_ws+={nid}_wi; {nid}_gws+={nid}_wi*{nid}_rdg; {nid}_i+=1;);",
            f"    {nid}_mdg={nid}_gws/max({nid}_ws,0.000000000001); {nid}_i=0; loop({nbk}, {nid}_dg[{nid}_i]=max(-{nid}_mm,min(0.85*{nid}_mm,{nid}_dg[{nid}_i]-{nid}_mdg*{nid}_mk[{nid}_i])); {nid}_i+=1;);",
            f"    {nid}_i=0; loop({nbk}, {nid}_sm[{nid}_i]=0.20*{nid}_dg[max(0,{nid}_i-1)]+0.60*{nid}_dg[{nid}_i]+0.20*{nid}_dg[min({nbk - 1},{nid}_i+1)]; {nid}_i+=1;);",
            f"    {nid}_i=0; loop({nbk}, {nid}_tv={nid}_sm[{nid}_i]; {nid}_sv={nid}_st[{nid}_i]; {nid}_sv=abs({nid}_tv)>abs({nid}_sv)?({nid}_ga*{nid}_sv+(1.0-{nid}_ga)*{nid}_tv):({nid}_gr*{nid}_sv+(1.0-{nid}_gr)*{nid}_tv); {nid}_st[{nid}_i]={nid}_sv; {nid}_i+=1;);",
            f"    {nid}_k=1; loop({half_w - 1}, {nid}_i0={nid}_b0[{nid}_k]; {nid}_i1={nid}_b1[{nid}_k]; {nid}_gdb={nid}_st[{nid}_i0]+{nid}_wt[{nid}_k]*({nid}_st[{nid}_i1]-{nid}_st[{nid}_i0]); abs({nid}_gdb)>0.0001?wola_apply_gain_pair({st['fftL']},{st['fftR']},{nid}_k,{n_fft_w},exp({nid}_gdb*ALC_LN10_20)); {nid}_k+=1;);",
            f"  ) : ({nid}_b=0; loop({nbk}, {nid}_st[{nid}_b]*={nid}_gr; {nid}_b+=1;););",
        ]
        st["skip_ifft"] = False
        st["is_pair"] = False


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
        n_fft_w, hop_w = int(ad["n_fft"]), int(ad["hop"])
        bs, f_b, dt_r = ctx.batch_size, Z.shape[-2], Z.real.dtype
        hop_s = hop_w / max(float(ctx.sr), 8000.0)
        ar_bk = "torch" if dt_r == torch.float64 else ctx.ar_backend
        fft_pn = 1.0 / ((n_fft_w * 0.25) ** 2)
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

        pwr = (
            0.5
            * (Z[:, 0].real ** 2 + Z[:, 0].imag ** 2 + Z[:, 1].real ** 2 + Z[:, 1].imag ** 2)
            * fft_pn
        )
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
            torch.exp(-hop_s / rel_s).expand(bs, f_b),
            1e-14,
            1,
            backend=ar_bk,
        )
        db_bin = 10.0 * torch.log10(p_env + 1e-18)
        b_m, nb = tbl["B_mat"], tbl["nb_arr"].view(1, 24, 1)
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
            torch.exp(-hop_s / rel_s).expand(bs, f_b),
            0.0,
            1,
            backend=ar_bk,
        )

        fc = tbl["bark_fc"].view(1, 24, 1)
        f_mask = torch.clamp(
            (torch.log(fc) - torch.log(fiz_lo * 0.78)) / math.log(1.55), 0.0, 1.0
        ) * torch.clamp((torch.log(fiz_hi * 1.22) - torch.log(fc)) / math.log(1.50), 0.0, 1.0)
        p_pink = body_ref - 4.0 * (torch.log(fc / 1600.0) * INV_LN2) - 2.5
        f_tgt = torch.clamp(
            bark_eta * F.relu(bark_mean - p_pink) * fiz_d * 0.55 * f_mask * b_tprot * q_sc, max=4.8
        )
        f_st = ar_env(
            f_tgt,
            math.exp(-hop_s / 0.032),
            torch.exp(-hop_s / rel_s).expand(bs, 24),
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
        n_fft_w, half_w, hop_w, rmask, nbk = st["n_fft"], st["half"], st["hop"], st["rmask"], 24
        pb, pe, dbb = mem.alloc(half_w + 4), mem.alloc(half_w + 4), mem.alloc(half_w + 4)
        ttg, tsm, tst = mem.alloc(half_w + 4), mem.alloc(half_w + 4), mem.alloc(half_w + 4)
        bb0, bb1, bwt, bbk = (
            mem.alloc(half_w + 4),
            mem.alloc(half_w + 4),
            mem.alloc(half_w + 4),
            mem.alloc(half_w + 4),
        )
        be, bklo, bkhi, bfc = mem.alloc(28), mem.alloc(28), mem.alloc(28), mem.alloc(28)
        bmn, btau, beta, bpe = mem.alloc(28), mem.alloc(28), mem.alloc(28), mem.alloc(28)
        bfl, btp, bfm, bfs = mem.alloc(28), mem.alloc(28), mem.alloc(28), mem.alloc(28)
        ctx.extra_init_lines.append(
            f"{nid}_pb={pb}; {nid}_pe={pe}; {nid}_db={dbb}; {nid}_tt={ttg}; {nid}_tsm={tsm}; {nid}_tst={tst}; "
            f"{nid}_b0={bb0}; {nid}_b1={bb1}; {nid}_wt={bwt}; {nid}_bk={bbk}; {nid}_ed={be}; {nid}_klo={bklo}; {nid}_khi={bkhi}; "
            f"{nid}_fc={bfc}; {nid}_mn={bmn}; {nid}_tau={btau}; {nid}_eta={beta}; {nid}_prev_e={bpe}; {nid}_fl={bfl}; {nid}_tp={btp}; {nid}_fm={bfm}; {nid}_fs={bfs};"
        )
        ctx.extra_init_lines.append(
            f"wola_init_bark_edges({nid}_ed); {nid}_b=0; loop({nbk}, {nid}_fc[{nid}_b]=sqrt({nid}_ed[{nid}_b]*{nid}_ed[{nid}_b+1]); {nid}_prev_e[{nid}_b]=-120.0; {nid}_tp[{nid}_b]=1.0; {nid}_b+=1;); {nid}_k=0; loop({half_w + 1}, {nid}_pe[{nid}_k]=0.00000000000001; {nid}_k+=1;);"
        )
        ctx.init_clr.append(f"{nid}_rmse = 0.00000001; {nid}_br = -40.0; {nid}_bri = 0;")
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
                f"  wola_init_bark_bins({nid}_klo, {nid}_khi, {nid}_ed, {half_w}, {nid}_bhz, sr_s, {nbk}); wola_init_bark_interp({nid}_b0, {nid}_b1, {nid}_wt, {half_w}, {nid}_bhz, {nbk});",
                f"  {nid}_b=0; loop({nbk}, {nid}_f={nid}_fc[{nid}_b]; {nid}_fm[{nid}_b]=max(0.0,min(1.0,(log({nid}_f)-log({nid}_fmin*0.78))/log(1.55)))*max(0.0,min(1.0,(log({nid}_fmax*1.22)-log({nid}_f))/log(1.50))); {nid}_b+=1;);",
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
