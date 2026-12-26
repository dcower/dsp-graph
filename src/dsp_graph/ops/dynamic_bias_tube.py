"""Dynamic grid-bias vacuum-tube triode stage op (`DynamicBiasTube`).

Models a common-cathode triode stage with:
1. Dynamic grid-conduction blocking distortion (1-pole RC bias capacitor
   charging on positive grid excursions above ``grid_thr`` and releasing
   smoothly with ``grid_release_ms``).
2. C2-smooth asymmetric hyperbolic-tangent static transfer curve
   ``phi(w) = tanh(k_pos * w) / k_pos`` (``w >= 0``) and
   ``tanh(k_neg * w) / k_neg`` (``w < 0``), shifted by quiescent operating
   point ``bias`` and DC-centered at ``v = 0``.
3. Exact 1-pole bilinear AC coupling-capacitor high-pass filter
   (``dc_hp_hz``) with unity passband gain.

Runs standalone at 1x sample rate or per-channel inside `Oversample` (2x/4x),
with a compiled C++17 double-precision forward/adjoint kernel and sample-exact
EEL2 JSFX code generation (`pdc=0` standalone).
"""

from __future__ import annotations

import ctypes
import math
from typing import Any

import torch

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.kernels._cpp_jit import F32P as _F32P
from dsp_graph.kernels._cpp_jit import compile_cpp_kernel
from dsp_graph.kernels._cpp_jit import f32_ptr as _fp
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

_TWO_PI = 2.0 * math.pi
_LN_0P01 = math.log(0.01)

_CPP_SRC = r"""
#include <cmath>
extern "C" {
static inline double eval_phi(double w, double kp, double kn) {
    if (w >= 0.0) return std::tanh(kp * w) / kp;
    return std::tanh(kn * w) / kn;
}
void cpp_dbt_fwd(const float* x, int BC, int N,
                 double drive, double bias, double kp, double kn,
                 double gthr, double achg, double arel, double dcp, double oscale,
                 float* y, float* vb_hist, float* yt_hist, float* yo_hist) {
    double phi0 = eval_phi(bias, kp, kn);
    double dcg = (dcp > 0.0) ? (0.5 * (1.0 + dcp)) : 1.0;
    for (int bc = 0; bc < BC; ++bc) {
        int off = bc * N;
        double vb = 0.0, dcx = 0.0, dcy = 0.0;
        for (int t = 0; t < N; ++t) {
            int i = off + t;
            vb_hist[i] = (float)vb;
            double v = (double)x[i] * drive - vb;
            double ex = (v > gthr) ? (v - gthr) : 0.0;
            double w = v + bias;
            double k = (w >= 0.0) ? kp : kn;
            double th = std::tanh(k * w);
            double yt = oscale * (th / k - phi0);
            yt_hist[i] = (float)yt;
            vb = arel * (vb + achg * ex);
            if (std::fabs(vb) < 1e-12) vb = 0.0;
            double yo;
            if (dcp > 0.0) {
                yo = dcg * (yt - dcx) + dcp * dcy;
                dcx = yt;
                dcy = yo;
            } else {
                yo = yt;
            }
            yo_hist[i] = (float)yo;
            y[i] = (float)yo;
        }
    }
}
void cpp_dbt_bwd(const float* x, const float* vb_hist, const float* yt_hist,
                 const float* yo_hist, const float* gy, int BC, int N,
                 double drive, double bias, double kp, double kn,
                 double gthr, double achg, double arel, double dcp, double oscale,
                 float* gx, float* g_scalars) {
    double phi0 = eval_phi(bias, kp, kn);
    double dcg = (dcp > 0.0) ? (0.5 * (1.0 + dcp)) : 1.0;
    double s_drv = 0.0, s_bias = 0.0, s_kp = 0.0, s_kn = 0.0;
    double s_gthr = 0.0, s_achg = 0.0, s_arel = 0.0, s_dcp = 0.0, s_osc = 0.0;
    double s_phi0 = 0.0;
    for (int bc = 0; bc < BC; ++bc) {
        int off = bc * N;
        double adj_vb = 0.0, adj_y_next = 0.0;
        for (int t = N - 1; t >= 0; --t) {
            int i = off + t;
            double xi = (double)x[i];
            double vb = (double)vb_hist[i];
            double yt = (double)yt_hist[i];
            double yt_prev = (t > 0) ? (double)yt_hist[i - 1] : 0.0;
            double yo_prev = (t > 0) ? (double)yo_hist[i - 1] : 0.0;
            double gyt;
            if (dcp > 0.0) {
                double adj_y = (double)gy[i] + dcp * adj_y_next;
                s_dcp += adj_y * (yo_prev + 0.5 * (yt - yt_prev));
                gyt = dcg * (adj_y - adj_y_next);
                adj_y_next = adj_y;
            } else {
                gyt = (double)gy[i];
            }
            double v = xi * drive - vb;
            double ex = (v > gthr) ? (v - gthr) : 0.0;
            double w = v + bias;
            double k = (w >= 0.0) ? kp : kn;
            double th = std::tanh(k * w);
            double sech2 = 1.0 - th * th;
            double phi_w = th / k;
            s_osc += gyt * (phi_w - phi0);
            double d_phi = gyt * oscale;
            s_phi0 -= d_phi;
            double dw = d_phi * sech2;
            double dk = d_phi * (w * sech2 - phi_w) / k;
            if (w >= 0.0) s_kp += dk; else s_kn += dk;

            s_arel += adj_vb * (vb + achg * ex);
            s_achg += adj_vb * arel * ex;
            double dex = adj_vb * arel * achg;
            double dv = dw;
            if (v > gthr) {
                dv += dex;
                s_gthr -= dex;
            }
            s_bias += dw;
            s_drv += dv * xi;
            gx[i] = (float)(dv * drive);
            adj_vb = adj_vb * arel - dv;
        }
    }
    double k0 = (bias >= 0.0) ? kp : kn;
    double th0 = std::tanh(k0 * bias);
    double sech2_0 = 1.0 - th0 * th0;
    s_bias += s_phi0 * sech2_0;
    double dk0 = s_phi0 * (bias * sech2_0 - th0 / k0) / k0;
    if (bias >= 0.0) s_kp += dk0; else s_kn += dk0;

    g_scalars[0] = (float)s_drv;
    g_scalars[1] = (float)s_bias;
    g_scalars[2] = (float)s_kp;
    g_scalars[3] = (float)s_kn;
    g_scalars[4] = (float)s_gthr;
    g_scalars[5] = (float)s_achg;
    g_scalars[6] = (float)s_arel;
    g_scalars[7] = (float)s_dcp;
    g_scalars[8] = (float)s_osc;
}
}
"""


def _get_cpp_lib() -> Any:
    d9 = [ctypes.c_double] * 9
    i2 = [ctypes.c_int, ctypes.c_int]
    return compile_cpp_kernel(
        "dbt",
        _CPP_SRC,
        {
            "cpp_dbt_fwd": [_F32P, *i2, *d9, _F32P, _F32P, _F32P, _F32P],
            "cpp_dbt_bwd": [_F32P] * 5 + i2 + d9 + [_F32P, _F32P],
        },
    )


def _eval_phi_py(w: float, kp: float, kn: float) -> float:
    return math.tanh(kp * w) / kp if w >= 0.0 else math.tanh(kn * w) / kn


class _DynamicBiasTubeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        drive: torch.Tensor,
        bias: torch.Tensor,
        kp: torch.Tensor,
        kn: torch.Tensor,
        gthr: torch.Tensor,
        achg: torch.Tensor,
        arel: torch.Tensor,
        dcp: torch.Tensor,
        oscale: torch.Tensor,
    ) -> torch.Tensor:
        dev, dtype = x.device, x.dtype
        orig_shape = x.shape
        n_samps = int(orig_shape[-1])
        bc = int(x.numel() // max(1, n_samps))
        x_cpu = x.detach().to(device="cpu", dtype=torch.float32).contiguous().reshape(bc, n_samps)
        vals = [
            float(t.detach().item()) for t in (drive, bias, kp, kn, gthr, achg, arel, dcp, oscale)
        ]
        y, vb_h, yt_h, yo_h = (torch.empty_like(x_cpu) for _ in range(4))
        lib = _get_cpp_lib()
        if lib is not None:
            lib.cpp_dbt_fwd(_fp(x_cpu), bc, n_samps, *vals, _fp(y), _fp(vb_h), _fp(yt_h), _fp(yo_h))
        else:
            drv, bi, k_p, k_n, gt, ac, ar, dp, os_ = vals
            phi0 = _eval_phi_py(bi, k_p, k_n)
            dcg = 0.5 * (1.0 + dp) if dp > 0.0 else 1.0
            xn, yn, vbn, ytn, yon = (
                x_cpu.numpy(),
                y.numpy(),
                vb_h.numpy(),
                yt_h.numpy(),
                yo_h.numpy(),
            )
            for c_i in range(bc):
                vb = dcx = dcy = 0.0
                for t in range(n_samps):
                    vbn[c_i, t] = vb
                    v = float(xn[c_i, t]) * drv - vb
                    ex = (v - gt) if v > gt else 0.0
                    w = v + bi
                    yt = os_ * (_eval_phi_py(w, k_p, k_n) - phi0)
                    ytn[c_i, t] = yt
                    vb = ar * (vb + ac * ex)
                    if abs(vb) < 1e-12:
                        vb = 0.0
                    if dp > 0.0:
                        yo = dcg * (yt - dcx) + dp * dcy
                        dcx, dcy = yt, yo
                    else:
                        yo = yt
                    yon[c_i, t] = yo
                    yn[c_i, t] = yo
        ctx.save_for_backward(x_cpu, vb_h, yt_h, yo_h)
        ctx.vals = vals
        ctx.orig_shape = orig_shape
        ctx.dev = dev
        ctx.dtype = dtype
        ctx.sc_meta = [
            (t.device, t.dtype) for t in (drive, bias, kp, kn, gthr, achg, arel, dcp, oscale)
        ]
        return y.reshape(orig_shape).to(device=dev, dtype=dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_cpu, vb_h, yt_h, yo_h = ctx.saved_tensors
        bc, n_samps = x_cpu.shape
        gy = (
            grad_out.detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
            .reshape(bc, n_samps)
        )
        gx = torch.empty_like(x_cpu)
        g_sc = torch.zeros(9, dtype=torch.float32)
        lib = _get_cpp_lib()
        if lib is not None:
            lib.cpp_dbt_bwd(
                _fp(x_cpu),
                _fp(vb_h),
                _fp(yt_h),
                _fp(yo_h),
                _fp(gy),
                bc,
                n_samps,
                *ctx.vals,
                _fp(gx),
                _fp(g_sc),
            )
        else:
            drv, bi, k_p, k_n, gt, ac, ar, dp, os_ = ctx.vals
            phi0 = _eval_phi_py(bi, k_p, k_n)
            dcg = 0.5 * (1.0 + dp) if dp > 0.0 else 1.0
            xn, vbn, ytn, yon, gyn, gxn = (
                x_cpu.numpy(),
                vb_h.numpy(),
                yt_h.numpy(),
                yo_h.numpy(),
                gy.numpy(),
                gx.numpy(),
            )
            acc = [0.0] * 10
            for c_i in range(bc):
                adj_vb = adj_yn = 0.0
                for t in range(n_samps - 1, -1, -1):
                    xi, vb, yt = float(xn[c_i, t]), float(vbn[c_i, t]), float(ytn[c_i, t])
                    ytp = float(ytn[c_i, t - 1]) if t > 0 else 0.0
                    yop = float(yon[c_i, t - 1]) if t > 0 else 0.0
                    if dp > 0.0:
                        adj_y = float(gyn[c_i, t]) + dp * adj_yn
                        acc[7] += adj_y * (yop + 0.5 * (yt - ytp))
                        gyt = dcg * (adj_y - adj_yn)
                        adj_yn = adj_y
                    else:
                        gyt = float(gyn[c_i, t])
                    v = xi * drv - vb
                    ex = (v - gt) if v > gt else 0.0
                    w = v + bi
                    k = k_p if w >= 0.0 else k_n
                    th = math.tanh(k * w)
                    s2 = 1.0 - th * th
                    pw = th / k
                    acc[8] += gyt * (pw - phi0)
                    dphi = gyt * os_
                    acc[9] -= dphi
                    dw = dphi * s2
                    dk = dphi * (w * s2 - pw) / k
                    acc[2 if w >= 0.0 else 3] += dk
                    acc[6] += adj_vb * (vb + ac * ex)
                    acc[5] += adj_vb * ar * ex
                    dex = adj_vb * ar * ac
                    dv = dw + (dex if v > gt else 0.0)
                    if v > gt:
                        acc[4] -= dex
                    acc[1] += dw
                    acc[0] += dv * xi
                    gxn[c_i, t] = dv * drv
                    adj_vb = adj_vb * ar - dv
            k0 = k_p if bi >= 0.0 else k_n
            th0 = math.tanh(k0 * bi)
            s2_0 = 1.0 - th0 * th0
            acc[1] += acc[9] * s2_0
            acc[2 if bi >= 0.0 else 3] += acc[9] * (bi * s2_0 - th0 / k0) / k0
            for j in range(9):
                g_sc[j] = float(acc[j])

        out_grads: list[torch.Tensor] = [
            gx.reshape(ctx.orig_shape).to(device=ctx.dev, dtype=ctx.dtype)
        ]
        for j, (sdev, sdt) in enumerate(ctx.sc_meta):
            out_grads.append(g_sc[j].to(device=sdev, dtype=sdt))
        return tuple(out_grads)


def _dbt_set_args(ad: dict[str, Any], ctx: JsfxEmitContext, sr_var: str) -> str:
    return ", ".join(
        [
            ctx.eel(ad["drive"]),
            ctx.eel(ad["bias"]),
            ctx.eel(ad["k_pos"]),
            ctx.eel(ad["k_neg"]),
            ctx.eel(ad["grid_thr"]),
            ctx.eel(ad["grid_charge_ms"]),
            ctx.eel(ad["grid_release_ms"]),
            ctx.eel(ad["dc_hp_hz"]),
            ctx.eel(ad["out_scale"]),
            sr_var,
        ]
    )


def emit_dynamic_bias_tube_os_subop(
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
    """Emit a per-channel `DynamicBiasTube` stage inside an `Oversample` subgraph."""
    ad = sn.attr_dict()
    st = f"this.{sn.id}"
    sub_init.append(f"{st}.dbt_clr();")
    sub_upd.append(f"{st}.dbt_set({_dbt_set_args(ad, ctx, f'{nid}_sr_os')});")
    sub_sync.append(
        f"{nid}_stR.{sn.id}.vb = {nid}_stL.{sn.id}.vb; "
        f"{nid}_stR.{sn.id}.dcx = {nid}_stL.{sn.id}.dcx; "
        f"{nid}_stR.{sn.id}.dcy = {nid}_stL.{sn.id}.dcy;"
    )
    ov = f"v_{sn.id}"
    tmp = f"t_{sn.id}"
    sub_locals.extend(
        [ov, f"{tmp}_v", f"{tmp}_ex", f"{tmp}_w", f"{tmp}_k", f"{tmp}_z", f"{tmp}_e", f"{tmp}_yt"]
    )
    # Inlined inside the 2x/4x OS hot loop to avoid per-sample EEL2 call overhead; matches dbt_proc().
    sub_body.extend(
        [
            f"  {tmp}_v = {sv} * {st}.drv - {st}.vb;",
            f"  {tmp}_ex = ({tmp}_v > {st}.gthr) ? ({tmp}_v - {st}.gthr) : 0.0;",
            f"  {tmp}_w = {tmp}_v + {st}.bi;",
            f"  {tmp}_k = ({tmp}_w >= 0.0) ? {st}.kp : {st}.kn;",
            f"  {tmp}_z = max(-18.0, min(18.0, {tmp}_k * {tmp}_w));",
            f"  {tmp}_e = exp(2.0 * {tmp}_z);",
            f"  {tmp}_yt = {st}.osc * (({tmp}_e - 1.0) / (({tmp}_e + 1.0) * {tmp}_k) - {st}.phi0);",
            f"  {st}.vb = {st}.arel * ({st}.vb + {st}.achg * {tmp}_ex);",
            f"  abs({st}.vb) < 0.000000000001 ? {st}.vb = 0.0;",
            f"  {st}.dcp > 0.0 ? ({ov} = {st}.dcg * ({tmp}_yt - {st}.dcx) + {st}.dcp * {st}.dcy; {st}.dcx = {tmp}_yt; {st}.dcy = {ov};) : ({ov} = {tmp}_yt;);",
        ]
    )
    return ov


@register_op("DynamicBiasTube")
class DynamicBiasTubeOp(BaseOpHandler):
    """Vacuum-tube triode stage with dynamic grid-blocking RC bias and AC coupling HPF."""

    supports_batched_params = False

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        sr_f = float(ctx.sr)
        drv = ctx.eval_val(ad["drive"]).clamp(min=1e-6)
        bi = ctx.eval_val(ad["bias"])
        kp = ctx.eval_val(ad["k_pos"]).clamp(min=1e-4)
        kn = ctx.eval_val(ad["k_neg"]).clamp(min=1e-4)
        gthr = ctx.eval_val(ad["grid_thr"]).clamp(min=0.0)
        chg_ms = ctx.eval_val(ad["grid_charge_ms"])
        achg = torch.where(
            chg_ms > 1e-6,
            (1.0 / (chg_ms.clamp(min=1e-6) * 1e-3 * sr_f)).clamp(max=0.5),
            torch.zeros_like(chg_ms),
        )
        rel_ms = ctx.eval_val(ad["grid_release_ms"]).clamp(min=0.1)
        arel = torch.exp(_LN_0P01 / (rel_ms * 1e-3 * sr_f))
        hp_hz = ctx.eval_val(ad["dc_hp_hz"])
        wc = _TWO_PI * hp_hz.clamp(min=0.0)
        dcp = torch.where(
            hp_hz > 1e-4,
            ((2.0 * sr_f - wc) / (2.0 * sr_f + wc)).clamp(min=0.0),
            torch.zeros_like(hp_hz),
        )
        oscale = ctx.eval_val(ad["out_scale"])
        out = _DynamicBiasTubeFn.apply(sig, drv, bi, kp, kn, gthr, achg, arel, dcp, oscale)
        ctx.set_out(node, out)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ad = node.attr_dict()
        nid = node.id
        ol, or_ = f"dbt_{nid}_l", f"dbt_{nid}_r"
        args = _dbt_set_args(ad, ctx, "sr_s")
        ctx.init_clr.append(f"{nid}_l.dbt_clr(); {nid}_r.dbt_clr();")
        ctx.update_lines.extend([f"  {nid}_l.dbt_set({args});", f"  {nid}_r.dbt_set({args});"])
        l_line = f"  {ol} = {nid}_l.dbt_proc({il});"
        r_line = f"  {or_} = {nid}_r.dbt_proc({ir});"
        ctx.sample_lines.extend([l_line, r_line])
        if ctx.emit_mono_fastpath:
            ctx.mono_sample_lines.append(l_line)
            ctx.sync_lr_lines.append(
                f"{nid}_r.vb = {nid}_l.vb; {nid}_r.dcx = {nid}_l.dcx; {nid}_r.dcy = {nid}_l.dcy;"
            )
        ctx.set_vars(node, (ol, or_))


class DynamicBiasTubeBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `DynamicBiasTube`."""

    def dynamic_bias_tube(
        self,
        x: Signal,
        *,
        drive: Val | float = 1.0,
        bias: Val | float = 0.0,
        k_pos: Val | float = 1.0,
        k_neg: Val | float = 1.0,
        grid_thr: Val | float = 0.5,
        grid_charge_ms: Val | float = 3.0,
        grid_release_ms: Val | float = 50.0,
        dc_hp_hz: Val | float = 7.0,
        out_scale: Val | float = 1.0,
        name: str = "tube",
    ) -> Signal:
        """Apply a dynamic grid-bias vacuum-tube triode stage (`pdc=0` standalone)."""
        if x.channels != "stereo":
            raise ValueError(f"dynamic_bias_tube expects stereo signal, got {x.channels}")
        return self._add(
            "DynamicBiasTube",
            (x,),
            ((x.channels, x.pdc, name or ""),),
            {
                "drive": _as_val(drive),
                "bias": _as_val(bias),
                "k_pos": _as_val(k_pos),
                "k_neg": _as_val(k_neg),
                "grid_thr": _as_val(grid_thr),
                "grid_charge_ms": _as_val(grid_charge_ms),
                "grid_release_ms": _as_val(grid_release_ms),
                "dc_hp_hz": _as_val(dc_hp_hz),
                "out_scale": _as_val(out_scale),
            },
            name=name,
        )[0]
