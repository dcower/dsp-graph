"""Physical Koren 12AX7 common-cathode triode stage op (`TriodeStage`).

Parameterized directly by physical circuit components: anode load resistor ``r_plate_ohm``,
cathode bias resistor ``r_cathode_ohm``, supply voltage ``v_bplus``, grid-stopper ``r_stopper_ohm``,
grid-leak ``r_grid_ohm``, input coupling capacitor ``c_couple_f``, and published Koren (1996)
12AX7 tube constants. Uses a 513-point load-line LUT over ``v_gk in [-16, +4] V`` for fast,
sample-exact parity between C++17/PyTorch autograd and REAPER JSFX (`pdc=0` standalone).
"""

from __future__ import annotations

import ctypes
import math
from typing import Any

import torch

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.kernels._cpp_jit import f32_ptr as _fp
from dsp_graph.ops._triode_cpp import (
    DBL_P,
    LUT_N,
    build_triode_lut_py,
    get_triode_cpp_lib,
)
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

_TWO_PI = 2.0 * math.pi


def _d64_ptr(t: torch.Tensor) -> Any:
    return ctypes.cast(t.data_ptr(), DBL_P)


class _TriodeStageFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        rp: torch.Tensor,
        rk: torch.Tensor,
        vb_sup: torch.Tensor,
        in_sc: torch.Tensor,
        out_sc: torch.Tensor,
        gdiv: torch.Tensor,
        achg: torch.Tensor,
        arel: torch.Tensor,
        dcp: torch.Tensor,
        tube_cfg: tuple[float, float, float, float, float, int, int],
    ) -> torch.Tensor:
        dev, dtype = x.device, x.dtype
        orig_shape = x.shape
        n_samps = int(orig_shape[-1])
        bc = int(x.numel() // max(1, n_samps))
        x_cpu = x.detach().to(device="cpu", dtype=torch.float32).contiguous().reshape(bc, n_samps)
        phys_t = (rp, rk, vb_sup, in_sc, out_sc, gdiv, achg, arel, dcp)
        vals = [float(t.detach().item()) for t in phys_t]
        mu, ex, kg1, kp, kvb, byp, inv = tube_cfg
        y = torch.empty_like(x_cpu)
        vb_h = torch.empty_like(x_cpu)
        yt_h = torch.empty_like(x_cpu)
        yo_h = torch.empty_like(x_cpu)
        lut_t = torch.empty(LUT_N + 1, dtype=torch.float64)
        vk0_t = torch.empty(1, dtype=torch.float64)
        lib = get_triode_cpp_lib()
        if lib is not None:
            lib.cpp_triode_fwd(
                _fp(x_cpu),
                bc,
                n_samps,
                vals[0],
                vals[1],
                vals[2],
                mu,
                ex,
                kg1,
                kp,
                kvb,
                byp,
                inv,
                vals[3],
                vals[4],
                vals[5],
                vals[6],
                vals[7],
                vals[8],
                _fp(y),
                _fp(vb_h),
                _fp(yt_h),
                _fp(yo_h),
                _d64_ptr(lut_t),
                _d64_ptr(vk0_t),
            )
        else:
            lut_l, vk0_v = build_triode_lut_py(
                vals[0], vals[1], vals[2], mu, ex, kg1, kp, kvb, bool(byp), bool(inv)
            )
            lut_t.copy_(torch.tensor(lut_l, dtype=torch.float64))
            vk0_t[0] = vk0_v
            in_s, out_s, gd, ac, ar, dp = vals[3:]
            dcg = 0.5 * (1.0 + dp) if dp > 0.0 else 1.0
            xn, yn = x_cpu.numpy(), y.numpy()
            vbn, ytn, yon = vb_h.numpy(), yt_h.numpy(), yo_h.numpy()
            for ci in range(bc):
                vb_s = dcx = dcy = 0.0
                for t in range(n_samps):
                    vbn[ci, t] = vb_s
                    v = float(xn[ci, t]) * in_s - vb_s
                    vgk = v - vk0_v
                    if vgk > 0.0:
                        vgk_e = vgk * gd
                        vb_s = ar * (vb_s + ac * vgk)
                    else:
                        vgk_e = vgk
                        vb_s = ar * vb_s
                    if abs(vb_s) < 1e-12:
                        vb_s = 0.0
                    u = max(0.0, min(512.0, (vgk_e + 16.0) * (512.0 / 20.0)))
                    idx = min(511, math.floor(u))
                    dvp = lut_l[idx] + (u - idx) * (lut_l[idx + 1] - lut_l[idx])
                    yt = dvp * out_s
                    ytn[ci, t] = yt
                    yo = (dcg * (yt - dcx) + dp * dcy) if dp > 0.0 else yt
                    if dp > 0.0:
                        dcx, dcy = yt, yo
                    yon[ci, t] = yo
                    yn[ci, t] = yo
        ctx.save_for_backward(x_cpu, vb_h, yt_h, yo_h, lut_t, vk0_t)
        ctx.vals = vals
        ctx.tube_cfg = tube_cfg
        ctx.orig_shape = orig_shape
        ctx.dev = dev
        ctx.dtype = dtype
        ctx.sc_meta = [(t.device, t.dtype) for t in phys_t]
        return y.reshape(orig_shape).to(device=dev, dtype=dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_cpu, vb_h, yt_h, yo_h, lut_t, vk0_t = ctx.saved_tensors
        bc, n_samps = x_cpu.shape
        gy = (
            grad_out.detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
            .reshape(bc, n_samps)
        )
        gx = torch.empty_like(x_cpu)
        g_sc = torch.zeros(9, dtype=torch.float64)
        mu, ex, kg1, kp, kvb, byp, inv = ctx.tube_cfg
        vals = ctx.vals
        lib = get_triode_cpp_lib()
        if lib is None:
            raise RuntimeError("C++ compiler required for TriodeStage backward pass")
        lib.cpp_triode_bwd(
            _fp(x_cpu),
            _fp(vb_h),
            _fp(yt_h),
            _fp(yo_h),
            _fp(gy),
            _d64_ptr(lut_t),
            float(vk0_t[0].item()),
            bc,
            n_samps,
            vals[0],
            vals[1],
            vals[2],
            mu,
            ex,
            kg1,
            kp,
            kvb,
            byp,
            inv,
            vals[3],
            vals[4],
            vals[5],
            vals[6],
            vals[7],
            vals[8],
            _fp(gx),
            _d64_ptr(g_sc),
        )
        out_grads: list[torch.Tensor | None] = [
            gx.reshape(ctx.orig_shape).to(device=ctx.dev, dtype=ctx.dtype)
        ]
        for j, (sdev, sdt) in enumerate(ctx.sc_meta):
            out_grads.append(g_sc[j].to(device=sdev, dtype=sdt))
        out_grads.append(None)
        return tuple(out_grads)


def _triode_init_lines(
    nid: str, ad: dict[str, Any], ctx: JsfxEmitContext, sr_var: str
) -> tuple[str, str, str, str]:
    rp_e = ctx.eel(ad["r_plate_ohm"])
    rk_e = ctx.eel(ad["r_cathode_ohm"])
    vb_e = ctx.eel(ad["v_bplus"])
    lut_addr = ctx.mem.alloc(LUT_N + 1)
    lut_v = f"{nid}_lut"
    vk0_v = f"{nid}_vk0"
    byp = 1 if ad.get("cathode_bypassed", True) else 0
    inv = 1 if ad.get("invert", True) else 0
    init_s = f"{lut_v} = {lut_addr}; {nid}_rp_l = -1.0; {nid}_rk_l = -1.0; {nid}_vb_l = -1.0;"
    upd_s = (
        f"({rp_e}) != {nid}_rp_l || ({rk_e}) != {nid}_rk_l || ({vb_e}) != {nid}_vb_l ? ("
        f"{nid}_rp_l = {rp_e}; {nid}_rk_l = {rk_e}; {nid}_vb_l = {vb_e}; "
        f"{vk0_v} = triode_build_lut({lut_v}, {nid}_rp_l, {nid}_rk_l, {nid}_vb_l, "
        f"{float(ad['mu']):.10g}, {float(ad['ex']):.10g}, {float(ad['kg1']):.10g}, "
        f"{float(ad['kp']):.10g}, {float(ad['kvb']):.10g}, {byp}, {inv}););"
    )
    set_args = ", ".join(
        [
            vk0_v,
            ctx.eel(ad["in_scale"]),
            ctx.eel(ad["out_scale"]),
            ctx.eel(ad["r_stopper_ohm"]),
            ctx.eel(ad["r_grid_ohm"]),
            ctx.eel(ad["c_couple_f"]),
            f"{float(ad['r_grid_on']):.10g}",
            ctx.eel(ad["dc_hp_hz"]),
            sr_var,
        ]
    )
    return lut_v, init_s, upd_s, set_args


def _is_non_positive_literal(val: Any) -> bool:
    return isinstance(val, (int, float)) and float(val) <= 0.0


def _is_zero_dc_hp_literal(val: Any) -> bool:
    return isinstance(val, (int, float)) and float(val) <= 1e-4


def emit_triode_stage_os_subop(
    nid: str,
    sn: DspNode,
    sv: str,
    ctx: JsfxEmitContext,
    sub_init: list[str],
    sub_upd: list[str],
    sub_sync: list[str],
    sub_locals: list[str],
    sub_body: list[str],
) -> str:
    """Emit an inlined per-channel physical `TriodeStage` inside an `Oversample` subgraph."""
    ad = sn.attr_dict()
    sid = sn.id
    st = f"this.{sid}"
    lut_v, init_lut, upd_lut, set_args = _triode_init_lines(f"{nid}_{sid}", ad, ctx, f"{nid}_sr_os")
    ctx.init_clr.append(init_lut)
    ctx.update_lines.append(f"  {upd_lut}")
    sub_init.append(f"{st}.triode_clr();")
    sub_upd.append(f"{st}.triode_set({set_args});")
    sub_sync.append(
        f"{nid}_stR.{sid}.vb = {nid}_stL.{sid}.vb; "
        f"{nid}_stR.{sid}.dcx = {nid}_stL.{sid}.dcx; "
        f"{nid}_stR.{sid}.dcy = {nid}_stL.{sid}.dcy;"
    )
    has_blocking = not (
        _is_non_positive_literal(ad["c_couple_f"]) or _is_non_positive_literal(ad["r_grid_ohm"])
    )
    has_dc_hp = not _is_zero_dc_hp_literal(ad["dc_hp_hz"])
    v_v = f"v_{sid}"
    vgk_v = f"vgk_{sid}"
    u_v = f"u_{sid}"
    idx_v = f"idx_{sid}"
    yt_v = f"yt_{sid}"
    ov = f"o_{sid}"
    sub_locals.extend([v_v, vgk_v, u_v, idx_v, yt_v, ov])
    if has_blocking:
        sub_body.append(
            f"  {v_v} = {sv} * {st}.in_sc - {st}.vb - {st}.vk0;\n"
            f"  {v_v} > 0.0 ? (\n"
            f"    {vgk_v} = {v_v} * {st}.gdiv;\n"
            f"    {st}.vb = {st}.arel * ({st}.vb + {st}.achg * {v_v});\n"
            f"  ) : (\n"
            f"    {vgk_v} = {v_v};\n"
            f"    {st}.vb = {st}.arel * {st}.vb;\n"
            f"  );\n"
            f"  abs({st}.vb) < 0.000000000001 ? {st}.vb = 0.0;"
        )
    else:
        sub_body.append(f"  {vgk_v} = {sv} * {st}.in_sc - {st}.vk0;")
    sub_body.append(
        f"  {u_v} = max(0.0, min(512.0, ({vgk_v} + 16.0) * 25.6));\n"
        f"  {idx_v} = min(511, floor({u_v}));\n"
        f"  {yt_v} = ({lut_v}[{idx_v}] + ({u_v} - {idx_v}) * "
        f"({lut_v}[{idx_v} + 1] - {lut_v}[{idx_v}])) * {st}.out_sc;"
    )
    if has_dc_hp:
        sub_body.append(
            f"  {ov} = {st}.dcg * ({yt_v} - {st}.dcx) + {st}.dcp * {st}.dcy;\n"
            f"  {st}.dcx = {yt_v}; {st}.dcy = {ov};"
        )
        return ov
    sub_body.append(f"  {ov} = {yt_v};")
    return ov


@register_op("TriodeStage")
class TriodeStageOp(BaseOpHandler):
    """Physical Koren 12AX7 common-cathode triode stage with grid-blocking RC and AC coupling."""

    supports_batched_params = False

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        sr_f = float(ctx.sr)
        rp = ctx.eval_val(ad["r_plate_ohm"]).clamp(min=100.0)
        rk = ctx.eval_val(ad["r_cathode_ohm"]).clamp(min=10.0)
        vb_sup = ctx.eval_val(ad["v_bplus"]).clamp(min=20.0)
        r_stop = ctx.eval_val(ad["r_stopper_ohm"]).clamp(min=0.0)
        r_grid = ctx.eval_val(ad["r_grid_ohm"]).clamp(min=0.0)
        c_cpl = ctx.eval_val(ad["c_couple_f"]).clamp(min=0.0)
        r_gon = float(ad["r_grid_on"])
        in_sc = ctx.eval_val(ad["in_scale"]).clamp(min=1e-6)
        out_sc = ctx.eval_val(ad["out_scale"])
        gdiv = r_gon / (r_stop + r_gon).clamp(min=1.0)
        active = (c_cpl > 0.0) & (r_grid > 0.0)
        tau_c = ((r_stop + r_gon).clamp(min=1.0) * c_cpl.clamp(min=1e-15)) * sr_f
        tau_r = (r_grid.clamp(min=1.0) * c_cpl.clamp(min=1e-15)) * sr_f
        achg = torch.where(active, -torch.expm1(-1.0 / tau_c), torch.zeros_like(c_cpl))
        arel = torch.where(active, torch.exp(-1.0 / tau_r), torch.zeros_like(c_cpl))
        hp_hz = ctx.eval_val(ad["dc_hp_hz"])
        wc = _TWO_PI * hp_hz.clamp(min=0.0)
        dcp = torch.where(
            hp_hz > 1e-4,
            ((2.0 * sr_f - wc) / (2.0 * sr_f + wc)).clamp(min=0.0),
            torch.zeros_like(hp_hz),
        )
        tube_cfg = (
            float(ad["mu"]),
            float(ad["ex"]),
            float(ad["kg1"]),
            float(ad["kp"]),
            float(ad["kvb"]),
            1 if ad.get("cathode_bypassed", True) else 0,
            1 if ad.get("invert", True) else 0,
        )
        out = _TriodeStageFn.apply(
            sig, rp, rk, vb_sup, in_sc, out_sc, gdiv, achg, arel, dcp, tube_cfg
        )
        ctx.set_out(node, out)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ad = node.attr_dict()
        nid = node.id
        ol, or_ = f"tr_{nid}_l", f"tr_{nid}_r"
        lut_v, init_lut, upd_lut, set_args = _triode_init_lines(nid, ad, ctx, "sr_s")
        ctx.init_clr.append(f"{init_lut} {nid}_l.triode_clr(); {nid}_r.triode_clr();")
        ctx.update_lines.extend(
            [
                f"  {upd_lut}",
                f"  {nid}_l.triode_set({set_args});",
                f"  {nid}_r.triode_set({set_args});",
            ]
        )
        l_line = f"  {ol} = {nid}_l.triode_proc({il}, {lut_v});"
        r_line = f"  {or_} = {nid}_r.triode_proc({ir}, {lut_v});"
        ctx.sample_lines.extend([l_line, r_line])
        if ctx.emit_mono_fastpath:
            ctx.mono_sample_lines.append(l_line)
            ctx.sync_lr_lines.append(
                f"{nid}_r.vb = {nid}_l.vb; {nid}_r.dcx = {nid}_l.dcx; {nid}_r.dcy = {nid}_l.dcy;"
            )
        ctx.set_vars(node, (ol, or_))


class TriodeStageBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `TriodeStage`."""

    def triode_stage(
        self,
        x: Signal,
        *,
        r_plate_ohm: Val | float = 100_000.0,
        r_cathode_ohm: Val | float = 1_500.0,
        v_bplus: Val | float = 300.0,
        r_stopper_ohm: Val | float = 68_000.0,
        r_grid_ohm: Val | float = 1_000_000.0,
        c_couple_f: Val | float = 22e-9,
        in_scale: Val | float = 1.0,
        out_scale: Val | float = 0.01,
        dc_hp_hz: Val | float = 10.0,
        cathode_bypassed: bool = True,
        invert: bool = True,
        mu: float = 100.0,
        ex: float = 1.4,
        kg1: float = 1060.0,
        kp: float = 600.0,
        kvb: float = 300.0,
        r_grid_on: float = 1500.0,
        name: str = "triode",
    ) -> Signal:
        """Apply a physical Koren 12AX7 common-cathode triode stage (`pdc=0` standalone)."""
        if x.channels != "stereo":
            raise ValueError(f"triode_stage expects stereo signal, got {x.channels}")
        return self._add(
            "TriodeStage",
            (x,),
            ((x.channels, x.pdc, name or ""),),
            {
                "r_plate_ohm": _as_val(r_plate_ohm),
                "r_cathode_ohm": _as_val(r_cathode_ohm),
                "v_bplus": _as_val(v_bplus),
                "r_stopper_ohm": _as_val(r_stopper_ohm),
                "r_grid_ohm": _as_val(r_grid_ohm),
                "c_couple_f": _as_val(c_couple_f),
                "in_scale": _as_val(in_scale),
                "out_scale": _as_val(out_scale),
                "dc_hp_hz": _as_val(dc_hp_hz),
                "cathode_bypassed": bool(cathode_bypassed),
                "invert": bool(invert),
                "mu": float(mu),
                "ex": float(ex),
                "kg1": float(kg1),
                "kp": float(kp),
                "kvb": float(kvb),
                "r_grid_on": float(r_grid_on),
            },
            name=name,
        )[0]
