"""Envelope-follower op (`EnvFollower`) and `EnvelopeBuilderMixin`."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from dsp_graph.core.expr_lower import fmt_num, scalar_t
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val, eval_static_val, is_static_val
from dsp_graph.core.registry import register_op
from dsp_graph.kernels.ar_env import frame_ar_env
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

_VALID_ENV_MODES = frozenset({"power", "abs", "max_abs", "abs_mid", "passthrough"})
_VALID_ENV_POOLS = frozenset({"avg", "max", "min"})


def _det_pair(s: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(left, right, avg/mono)` rectified detector tensor."""
    if mode == "power":
        if s.shape[1] == 1:
            p_ = s[:, 0] * s[:, 0]
            return p_, p_, p_
        pl_, pr_ = s[:, 0] * s[:, 0], s[:, 1] * s[:, 1]
        return pl_, pr_, 0.5 * (pl_ + pr_)
    if mode == "abs":
        if s.shape[1] == 1:
            a_ = torch.abs(s[:, 0])
            return a_, a_, a_
        pl_, pr_ = torch.abs(s[:, 0]), torch.abs(s[:, 1])
        return pl_, pr_, 0.5 * (pl_ + pr_)
    if mode == "max_abs":
        pk_ = (
            torch.abs(s[:, 0])
            if s.shape[1] == 1
            else torch.maximum(torch.abs(s[:, 0]), torch.abs(s[:, 1]))
        )
        return pk_, pk_, pk_
    if mode == "abs_mid":
        am_ = torch.abs(s[:, 0]) if s.shape[1] == 1 else torch.abs(0.5 * (s[:, 0] + s[:, 1]))
        return am_, am_, am_
    return s[:, 0], s[:, 0], s[:, 0]


def _alpha_t(ms_expr: Any, ctx: TorchLowerContext) -> torch.Tensor:
    sr_f = float(ctx.sr)
    if is_static_val(ms_expr):
        return scalar_t(
            math.exp(-1.0 / (sr_f * max(eval_static_val(ms_expr, sr_f), 0.05) * 0.001)), ctx.device
        )
    return torch.exp(-1.0 / (sr_f * ctx.eval_val(ms_expr).clamp(min=0.05) * 0.001))


@register_op("EnvFollower")
class EnvFollowerOp(BaseOpHandler):
    """Block-pooled attack/release envelope follower with parallel batching support."""

    def env_batch_key(self, node: DspNode) -> tuple[Any, ...] | None:
        if len(node.inputs) > 1:
            return None
        ad = node.attr_dict()
        return (
            int(ad["hop"]),
            str(ad["mode"]),
            float(ad.get("smooth_alpha", 0.0)),
            node.outputs[0].channels,
            str(ad.get("pool", "avg")),
            int(ad.get("direction", 1)),
            float(ad.get("init_val", 0.0)),
        )

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        self.lower_torch_batch((node,), ctx)

    def lower_torch_batch(self, nodes: Sequence[DspNode], ctx: TorchLowerContext) -> None:
        lead = nodes[0]
        ad = lead.attr_dict()
        mode = str(ad["mode"])
        hop = int(ad["hop"])
        pool = str(ad.get("pool", "avg"))
        direction = int(ad.get("direction", 1))
        init_val = float(ad.get("init_val", 0.0))
        mono = lead.outputs[0].channels == "ctrl_mono"
        BS = ctx.batch_size
        sr_f = float(ctx.sr)
        sigs = [ctx.get_sig(m.inputs[0]) for m in nodes]
        a_atts = [_alpha_t(m.attr("att_ms"), ctx) for m in nodes]
        a_rels = [_alpha_t(m.attr("rel_ms"), ctx) for m in nodes]

        if len(nodes) == 1:
            pl, pr, pavg = _det_pair(sigs[0], mode)
            aa_1 = a_atts[0].reshape(-1).expand(BS)
            ar_1 = a_rels[0].reshape(-1).expand(BS)
            if "rel_fast_ms" in ad and len(lead.inputs) > 1:
                rf_t = ctx.eval_val(ad["rel_fast_ms"])
                a_rf = (
                    torch.exp(-1.0 / (sr_f * rf_t.clamp(min=0.05) * 0.001)).reshape(-1).expand(BS)
                )
                rmod = ctx.get_sig(lead.inputs[1])[:, 0]
                rel_dyn = ar_1.unsqueeze(-1) + (a_rf.unsqueeze(-1) - ar_1.unsqueeze(-1)) * rmod
                env = frame_ar_env(
                    pavg,
                    aa_1,
                    rel_dyn,
                    hop=hop,
                    init_val=init_val,
                    direction=direction,
                    pool=pool,
                    backend=ctx.ar_backend,
                )
                ctx.set_out(lead, env.unsqueeze(1))
            elif mono:
                env = frame_ar_env(
                    pavg,
                    aa_1,
                    ar_1,
                    hop=hop,
                    init_val=init_val,
                    direction=direction,
                    pool=pool,
                    backend=ctx.ar_backend,
                )
                ctx.set_out(lead, env.unsqueeze(1))
            else:
                lk = ctx.eval_val(ad["link"]).reshape(-1, 1)
                det = torch.stack([lk * pavg + (1.0 - lk) * pl, lk * pavg + (1.0 - lk) * pr], dim=1)
                env = frame_ar_env(
                    det,
                    a_atts[0].reshape(-1, 1).expand(BS, 2),
                    a_rels[0].reshape(-1, 1).expand(BS, 2),
                    hop=hop,
                    init_val=init_val,
                    direction=direction,
                    pool=pool,
                    backend=ctx.ar_backend,
                )
                ctx.set_out(lead, env)
            return

        k_env = len(nodes)
        pls, prs, pavgs = zip(*(_det_pair(s, mode) for s in sigs), strict=True)
        pavg_b = torch.stack(pavgs, dim=1)
        if mono:
            aa_b = torch.stack([t.reshape(-1).expand(BS) for t in a_atts], dim=1)
            ar_b = torch.stack([t.reshape(-1).expand(BS) for t in a_rels], dim=1)
            env_b = frame_ar_env(
                pavg_b,
                aa_b,
                ar_b,
                hop=hop,
                init_val=init_val,
                direction=direction,
                pool=pool,
                backend=ctx.ar_backend,
            )
            for i, m in enumerate(nodes):
                ctx.set_out(m, env_b[:, i : i + 1, :])
        else:
            pl_b = torch.stack(pls, dim=1)
            pr_b = torch.stack(prs, dim=1)
            lks = torch.stack(
                [ctx.eval_val(m.attr("link")).reshape(-1).expand(BS) for m in nodes], dim=1
            ).unsqueeze(-1)
            det_b = torch.stack(
                [lks * pavg_b + (1.0 - lks) * pl_b, lks * pavg_b + (1.0 - lks) * pr_b], dim=2
            )
            aa_b = (
                torch.stack([t.reshape(-1).expand(BS) for t in a_atts], dim=1)
                .unsqueeze(-1)
                .expand(BS, k_env, 2)
            )
            ar_b = (
                torch.stack([t.reshape(-1).expand(BS) for t in a_rels], dim=1)
                .unsqueeze(-1)
                .expand(BS, k_env, 2)
            )
            env_b = frame_ar_env(
                det_b,
                aa_b,
                ar_b,
                hop=hop,
                init_val=init_val,
                direction=direction,
                pool=pool,
                backend=ctx.ar_backend,
            )
            for i, m in enumerate(nodes):
                ctx.set_out(m, env_b[:, i, :, :])

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid = node.id
        ad = node.attr_dict()
        in_tup = ctx.get_vars(node.inputs[0])
        hop = int(ad["hop"])
        mode = str(ad["mode"])
        pool = str(ad.get("pool", "avg"))
        direction = int(ad.get("direction", 1))
        init_val = float(ad.get("init_val", 0.0))
        sm_a = float(ad.get("smooth_alpha", 0.0))
        att_e = ctx.eel(ad["att_ms"])
        rel_e = ctx.eel(ad["rel_ms"])
        ctx.update_lines.append(
            f"  {nid}_att = exp(-{fmt_num(hop)} / (sr_s * max(0.05, {att_e}) * 0.001));"
        )
        ctx.update_lines.append(
            f"  {nid}_rel = exp(-{fmt_num(hop)} / (sr_s * max(0.05, {rel_e}) * 0.001));"
        )
        init_suf = (
            f" {nid}_d.env = {fmt_num(init_val)}; {nid}_d.sm = {fmt_num(init_val)};"
            if init_val != 0.0
            else ""
        )

        def _det_call(inst: str, x_e: str) -> str:
            if direction == -1 or pool == "min":
                return (
                    f"{inst}.ar_sample_min({x_e}, {nid}_att, {nid}_rel)"
                    if hop == 1
                    else f"{inst}.ar_blk_n_min({x_e}, {hop}, {nid}_att, {nid}_rel)"
                )
            if pool == "max":
                if sm_a > 0.0:
                    return f"{inst}.ar_blk_n_max_sm({x_e}, {hop}, {nid}_att, {nid}_rel, {fmt_num(sm_a)})"
                return f"{inst}.ar_blk_n_max({x_e}, {hop}, {nid}_att, {nid}_rel)"
            if hop == 1:
                return f"{inst}.ar_sample({x_e}, {nid}_att, {nid}_rel)"
            if hop == 16:
                return f"{inst}.ar_blk16({x_e}, {nid}_att, {nid}_rel)"
            if hop == 32 and sm_a > 0.0:
                return f"{inst}.ar_blk32_sm({x_e}, {nid}_att, {nid}_rel, {fmt_num(sm_a)})"
            if hop == 32:
                return f"{inst}.ar_blk32({x_e}, {nid}_att, {nid}_rel)"
            return f"{inst}.ar_blk_n({x_e}, {hop}, {nid}_att, {nid}_rel)"

        if "rel_fast_ms" in ad and len(node.inputs) > 1:
            rf_e = ctx.eel(ad["rel_fast_ms"])
            rmod_v = ctx.get_vars(node.inputs[1])[0]
            ctx.update_lines.append(
                f"  {nid}_rf = exp(-{fmt_num(hop)} / (sr_s * max(0.05, {rf_e}) * 0.001));"
            )
            ctx.init_clr.append(f"{nid}_d.det_clr();{init_suf}")
            ov = f"env_{nid}"
            if len(in_tup) == 1:
                raw_e = (
                    f"({in_tup[0]} * {in_tup[0]})"
                    if mode == "power"
                    else (
                        f"abs({in_tup[0]})" if mode in ("abs", "max_abs", "abs_mid") else in_tup[0]
                    )
                )
            else:
                il, ir = in_tup
                raw_e = (
                    f"0.5 * ({il} * {il} + {ir} * {ir})"
                    if mode == "power"
                    else (
                        f"max(abs({il}), abs({ir}))"
                        if mode == "max_abs"
                        else f"0.5 * (abs({il}) + abs({ir}))"
                    )
                )
            ctx.sample_lines.append(
                f"  {nid}_rel_d = {nid}_rel + ({nid}_rf - {nid}_rel) * {rmod_v};"
            )
            if direction == -1 or pool == "min":
                c_expr = (
                    f"{nid}_d.ar_sample_min({raw_e}, {nid}_att, {nid}_rel_d)"
                    if hop == 1
                    else f"{nid}_d.ar_blk_n_min({raw_e}, {hop}, {nid}_att, {nid}_rel_d)"
                )
            elif pool == "max":
                c_expr = f"{nid}_d.ar_blk_n_max({raw_e}, {hop}, {nid}_att, {nid}_rel_d)"
            else:
                c_expr = (
                    f"{nid}_d.ar_sample({raw_e}, {nid}_att, {nid}_rel_d)"
                    if hop == 1
                    else f"{nid}_d.ar_blk_n({raw_e}, {hop}, {nid}_att, {nid}_rel_d)"
                )
            ctx.sample_lines.append(f"  {ov} = {c_expr};")
            ctx.set_vars(node, (ov,))
        elif mode == "passthrough":
            ctx.init_clr.append(f"{nid}_d.det_clr();{init_suf}")
            ov = f"env_{nid}"
            ctx.sample_lines.append(f"  {ov} = {_det_call(f'{nid}_d', in_tup[0])};")
            ctx.set_vars(node, (ov,))
        elif node.outputs[0].channels == "ctrl_mono":
            if len(in_tup) == 1:
                ix = in_tup[0]
                mono_e = f"({ix} * {ix})" if mode == "power" else f"abs({ix})"
            else:
                il, ir = in_tup
                if mode == "power":
                    mono_e = f"0.5 * ({il} * {il} + {ir} * {ir})"
                elif mode == "abs":
                    mono_e = f"0.5 * (abs({il}) + abs({ir}))"
                elif mode == "max_abs":
                    mono_e = f"max(abs({il}), abs({ir}))"
                elif mode == "abs_mid":
                    mono_e = f"abs(0.5 * ({il} + {ir}))"
                else:
                    raise ValueError(f"Unsupported EnvFollower mode: {mode!r}")
            ctx.init_clr.append(f"{nid}_d.det_clr();{init_suf}")
            ov = f"env_{nid}"
            ctx.sample_lines.append(f"  {ov} = {_det_call(f'{nid}_d', mono_e)};")
            ctx.set_vars(node, (ov,))
        else:
            il, ir = in_tup
            pl_e, pr_e = (
                (f"({il} * {il})", f"({ir} * {ir})")
                if mode == "power"
                else (f"abs({il})", f"abs({ir})")
            )
            lk_e = ctx.eel(ad["link"])
            ctx.init_clr.append(f"{nid}_dl.det_clr(); {nid}_dr.det_clr();")
            ol, or_ = f"env_{nid}_l", f"env_{nid}_r"
            ctx.sample_lines.append(
                f"  {nid}_pl = {pl_e}; {nid}_pr = {pr_e}; {nid}_pa = 0.5 * ({nid}_pl + {nid}_pr);"
            )
            ctx.sample_lines.append(
                f"  {ol} = {_det_call(f'{nid}_dl', f'{lk_e} * {nid}_pa + (1.0 - {lk_e}) * {nid}_pl')};"
            )
            ctx.sample_lines.append(
                f"  {or_} = {_det_call(f'{nid}_dr', f'{lk_e} * {nid}_pa + (1.0 - {lk_e}) * {nid}_pr')};"
            )
            ctx.set_vars(node, (ol, or_))


class EnvelopeBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` methods for envelope followers and macro log-RMS trackers."""

    def env_follower(
        self,
        x: Signal,
        *,
        mode: str = "power",
        hop: int = 32,
        att_ms: Val | float = 15.0,
        rel_ms: Val | float = 80.0,
        rel_fast_ms: Val | float | None = None,
        rel_mod_sig: Signal | None = None,
        link_expr: Val | float = 1.0,
        smooth_alpha: float = 0.0,
        pool: str = "avg",
        direction: int = 1,
        init_val: float = 0.0,
        name: str | None = None,
    ) -> Signal:
        if hop not in (1, 4, 16, 32, 64):
            raise ValueError(f"EnvFollower hop must be in (1,4,16,32,64), got {hop}")
        if mode not in _VALID_ENV_MODES:
            raise ValueError(f"Unknown EnvFollower mode {mode!r}")
        if pool not in _VALID_ENV_POOLS:
            raise ValueError(f"Unknown EnvFollower pool {pool!r}")
        if direction not in (1, -1):
            raise ValueError(f"EnvFollower direction must be 1 or -1, got {direction}")
        is_linked = (
            x.channels in ("ctrl_mono", "mono")
            or mode in ("max_abs", "abs_mid")
            or (is_static_val(link_expr) and eval_static_val(link_expr) >= 0.999)
        )
        out_ch = "ctrl_mono" if is_linked else "ctrl_stereo"
        inps = (x,) if rel_mod_sig is None else (x, rel_mod_sig)
        attrs: dict[str, Any] = {
            "mode": mode,
            "hop": int(hop),
            "att_ms": _as_val(att_ms),
            "rel_ms": _as_val(rel_ms),
            "link": _as_val(link_expr),
            "smooth_alpha": float(smooth_alpha),
            "pool": pool,
            "direction": int(direction),
            "init_val": float(init_val),
        }
        if rel_fast_ms is not None and rel_mod_sig is not None:
            attrs["rel_fast_ms"] = _as_val(rel_fast_ms)
        return self._add(
            "EnvFollower", inps, ((out_ch, max(s.pdc for s in inps), name or ""),), attrs, name=name
        )[0]

    def log_rms_env(
        self,
        x: Signal,
        *,
        hpf_hz: float = 150.0,
        win_ms: float = 50.0,
        att_s: float = 1.80,
        rel_s: float = 2.20,
        floor_db: float = -60.0,
        warmup_blocks: int = 4,
        warm_tau_s: float = 0.04,
        name: str | None = None,
    ) -> Signal:
        if x.channels != "stereo":
            raise ValueError(f"log_rms_env expects stereo signal, got {x.channels}")
        return self._add(
            "LogRMSEnv",
            (x,),
            (("ctrl_mono", x.pdc, name or ""),),
            {
                "hpf_hz": float(hpf_hz),
                "win_ms": float(win_ms),
                "att_s": float(att_s),
                "rel_s": float(rel_s),
                "floor_db": float(floor_db),
                "warmup_blocks": int(warmup_blocks),
                "warm_tau_s": float(warm_tau_s),
            },
            name=name,
        )[0]
