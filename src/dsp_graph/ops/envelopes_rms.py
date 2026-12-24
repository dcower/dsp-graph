"""Macro log-RMS tracker op (`LogRMSEnv`) and HPF log-RMS helper."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode
from dsp_graph.core.registry import register_op
from dsp_graph.kernels.ar_env import ar_env
from dsp_graph.kernels.freqz import cytomic_hp2_freqz, fft_apply_lti
from dsp_graph.ops.base import BaseOpHandler, JsfxEmitContext, TorchLowerContext


def _hp_log_rms_general(
    x: torch.Tensor,
    sr: int,
    n_fft: int,
    *,
    hpf_hz: float = 150.0,
    win_ms: float = 50.0,
    att_s: float = 1.80,
    rel_s: float = 2.20,
    floor_db: float = -60.0,
    warmup_blocks: int = 4,
    warm_tau_s: float = 0.04,
) -> torch.Tensor:
    """HPF + pre-windowed dB-domain log-RMS tracker upsampled to `[BS, 1, N]`."""
    BS, _C, N = x.shape
    if hpf_hz > 1.0:
        hp = cytomic_hp2_freqz(hpf_hz, sr, n_fft, x.device)
        xf = fft_apply_lti(x, hp.unsqueeze(0), n_fft)
    else:
        xf = x
    p_hp = (
        0.5 * (xf[:, 0] * xf[:, 0] + xf[:, 1] * xf[:, 1])
        if xf.shape[1] >= 2
        else xf[:, 0] * xf[:, 0]
    )
    hop = max(64, math.floor(sr * (win_ms * 0.001)))
    pad = (hop - (N % hop)) % hop
    xp = F.pad(p_hp, (0, pad), mode="replicate") if pad else p_hp
    nf = xp.shape[-1] // hop
    win_db = torch.clamp(
        10.0 * torch.log10(xp.view(BS, nf, hop).mean(dim=-1) + 1e-14), min=floor_db
    )
    ws = hop / float(sr)
    nw = max(1, min(nf, int(warmup_blocks)))
    wa = math.exp(-ws / max(warm_tau_s, 1e-3))
    if nw <= 1:
        env_blk = ar_env(
            win_db,
            math.exp(-ws / att_s),
            math.exp(-ws / rel_s),
            init_val=win_db[:, 0].detach(),
            direction=1,
        )
    else:
        env_w = win_db[:, 0]
        warm_list = [env_w]
        for idx in range(1, nw):
            env_w = wa * env_w + (1.0 - wa) * win_db[:, idx]
            warm_list.append(env_w)
        warm_t = torch.stack(warm_list, dim=-1)
        if nw >= nf:
            env_blk = warm_t
        else:
            tail_t = ar_env(
                win_db[:, nw:],
                math.exp(-ws / att_s),
                math.exp(-ws / rel_s),
                init_val=env_w.detach(),
                direction=1,
            )
            env_blk = torch.cat([warm_t, tail_t], dim=-1)
    return env_blk.repeat_interleave(hop, dim=-1)[..., :N].unsqueeze(1)


@register_op("LogRMSEnv")
class LogRMSEnvOp(BaseOpHandler):
    """HPF pre-windowed dB-domain macro log-RMS loudness tracker."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ad = node.attr_dict()
        sig = ctx.get_sig(node.inputs[0])
        ctx.set_out(
            node,
            _hp_log_rms_general(
                sig,
                int(ctx.sr),
                ctx.n_fft,
                hpf_hz=float(ad.get("hpf_hz", 150.0)),
                win_ms=float(ad.get("win_ms", 50.0)),
                att_s=float(ad.get("att_s", 1.80)),
                rel_s=float(ad.get("rel_s", 2.20)),
                floor_db=float(ad.get("floor_db", -60.0)),
                warmup_blocks=int(ad.get("warmup_blocks", 4)),
                warm_tau_s=float(ad.get("warm_tau_s", 0.04)),
            ),
        )

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        ad = node.attr_dict()
        il, ir = ctx.get_vars(node.inputs[0])
        hpf_hz = float(ad.get("hpf_hz", 150.0))
        win_ms = float(ad.get("win_ms", 50.0))
        att_s = float(ad.get("att_s", 1.80))
        rel_s = float(ad.get("rel_s", 2.20))
        fl_db = float(ad.get("floor_db", -60.0))
        wb = int(ad.get("warmup_blocks", 4))
        wt = float(ad.get("warm_tau_s", 0.04))
        ctx.init_clr.append(
            f"{nid}_hl.bq_clr(); {nid}_hr.bq_clr(); "
            f"{nid}_sum = 0.0; {nid}_cnt = 0; {nid}_wcnt = 0; {nid}_init = 0; {nid}_db = {fmt_num(fl_db)};"
        )
        ctx.update_lines.append(
            f"  {nid}_hl.bq_set_hp({fmt_num(hpf_hz)}, sr_s); {nid}_hr.bq_set_hp({fmt_num(hpf_hz)}, sr_s);"
        )
        ctx.update_lines.append(f"  {nid}_wlen = max(64, floor(sr_s * {fmt_num(win_ms * 0.001)}));")
        ctx.update_lines.append(f"  {nid}_ws = {nid}_wlen / sr_s;")
        ctx.update_lines.append(
            f"  {nid}_att = exp(-{nid}_ws / {fmt_num(att_s)}); {nid}_rel = exp(-{nid}_ws / {fmt_num(rel_s)});"
        )
        ctx.update_lines.append(f"  {nid}_wa = exp(-{nid}_ws / {fmt_num(wt)});")
        ctx.sample_lines.append(
            f"  {nid}_fl = {nid}_hl.bq_proc({il}); {nid}_fr = {nid}_hr.bq_proc({ir});"
        )
        ctx.sample_lines.append(
            f"  {nid}_sum += 0.5 * ({nid}_fl * {nid}_fl + {nid}_fr * {nid}_fr); {nid}_cnt += 1;"
        )
        ctx.sample_lines.append(f"  {nid}_cnt >= {nid}_wlen ? (")
        ctx.sample_lines.append(
            f"    {nid}_wdb = max(ALC_LN10_INV_10 * log(max({nid}_sum / {nid}_cnt, 0.00000000000001)), {fmt_num(fl_db)});"
        )
        ctx.sample_lines.append(f"    {nid}_sum = 0.0; {nid}_cnt = 0;")
        ctx.sample_lines.append(
            f"    {nid}_init == 0 ? ({nid}_init = 1; {nid}_wcnt = 1; {nid}_db = {nid}_wdb;) :"
        )
        ctx.sample_lines.append(
            f"    {nid}_wcnt < {wb} ? ({nid}_wcnt += 1; {nid}_db = {nid}_wa * {nid}_db + (1.0 - {nid}_wa) * {nid}_wdb;) :"
        )
        ctx.sample_lines.append(
            f"    {nid}_wdb > {nid}_db ? ({nid}_db = {nid}_att * {nid}_db + (1.0 - {nid}_att) * {nid}_wdb;) :"
        )
        ctx.sample_lines.append(
            f"    ({nid}_db = {nid}_rel * {nid}_db + (1.0 - {nid}_rel) * {nid}_wdb;);"
        )
        ctx.sample_lines.append("  );")
        ctx.set_vars(node, (f"{nid}_db",))
