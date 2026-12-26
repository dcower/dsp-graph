"""Feedback power-supply sag and soft-knee output stage op (`PowerAmpSag`).

Models a tube power-amplifier B+ supply sag loop followed by a C1-smooth
quadratic soft-knee output clipper (`pdc=0`):

1. Feedback supply sag per channel:
   ``g = exp(-sag_k * env^3)``, ``y_s = (x * pre_g) * g``
   ``env_next = env + (|y_s| - env) * att_c`` if ``|y_s| >= env`` else ``env * rel_c``
   (self-regulating feedback loop — monotonically compresses loud peaks without
   ever collapsing).
2. C1 quadratic soft-knee symmetric clipper (`ceil`): linear for ``|u| <= 0.5``,
   quadratic knee for ``0.5 < |u| < 1.5``, saturated at ``±ceil`` for ``|u| >= 1.5``.

Includes a compiled C++17 double-precision forward/adjoint kernel and sample-exact
EEL2 JSFX code generation (`pdc=0`).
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

_LN_10 = math.log(10.0)

_CPP_SRC = r"""
#include <cmath>
extern "C" {
static inline double qk_fwd(double x, double ceil_v, double* dy_dx) {
    double u = x / ceil_v;
    double au = std::fabs(u);
    if (au <= 0.5) {
        *dy_dx = 1.0;
        return x;
    }
    if (au >= 1.5) {
        *dy_dx = 0.0;
        return (u >= 0.0) ? ceil_v : -ceil_v;
    }
    double d = 1.5 - au;
    *dy_dx = d;
    double s = (u >= 0.0) ? 1.0 : -1.0;
    return s * (1.0 - 0.5 * d * d) * ceil_v;
}
void cpp_psag_fwd(const float* x, int BC, int N,
                  double pre_g, double sag_k, double att_c, double rel_c,
                  double post_g, double ceil_v,
                  float* y, float* env_hist, float* ys_hist) {
    for (int bc = 0; bc < BC; ++bc) {
        int off = bc * N;
        double env = 0.0;
        for (int t = 0; t < N; ++t) {
            int i = off + t;
            env_hist[i] = (float)env;
            double g = std::exp(-sag_k * env * env * env);
            double ys = (double)x[i] * pre_g * g;
            ys_hist[i] = (float)ys;
            double ays = std::fabs(ys);
            if (ays >= env) {
                env = env + (ays - env) * att_c;
            } else {
                env = env * rel_c;
            }
            if (env < 1e-5) env = 0.0;
            double dydx = 0.0;
            y[i] = (float)qk_fwd(ys * post_g, ceil_v, &dydx);
        }
    }
}
void cpp_psag_bwd(const float* x, const float* env_hist, const float* ys_hist,
                  const float* gy, int BC, int N,
                  double pre_g, double sag_k, double att_c, double rel_c,
                  double post_g, double ceil_v,
                  float* gx, float* g_scalars) {
    double s_pre = 0.0, s_sag = 0.0, s_att = 0.0, s_rel = 0.0, s_post = 0.0, s_ceil = 0.0;
    for (int bc = 0; bc < BC; ++bc) {
        int off = bc * N;
        double adj_env = 0.0;
        for (int t = N - 1; t >= 0; --t) {
            int i = off + t;
            double xi = (double)x[i];
            double env = (double)env_hist[i];
            double ys = (double)ys_hist[i];
            double g = std::exp(-sag_k * env * env * env);

            double z = ys * post_g;
            double dydz = 0.0;
            double yo = qk_fwd(z, ceil_v, &dydz);
            double gyo = (double)gy[i];
            double dz = gyo * dydz;
            // d(yo)/d(ceil_v) = (yo - z * dydz) / ceil_v
            s_ceil += gyo * (yo - z * dydz) / ceil_v;
            s_post += dz * ys;
            double dys = dz * post_g;

            double ays = std::fabs(ys);
            double denv_prev = 0.0;
            if (ays >= env) {
                s_att += adj_env * (ays - env);
                dys += adj_env * att_c * ((ys >= 0.0) ? 1.0 : -1.0);
                denv_prev = adj_env * (1.0 - att_c);
            } else {
                s_rel += adj_env * env;
                denv_prev = adj_env * rel_c;
            }

            gx[i] = (float)(dys * pre_g * g);
            s_pre += dys * xi * g;
            double dg = dys * xi * pre_g;
            s_sag += dg * g * (-env * env * env);
            adj_env = denv_prev + dg * g * (-3.0 * sag_k * env * env);
        }
    }
    g_scalars[0] = (float)s_pre;
    g_scalars[1] = (float)s_sag;
    g_scalars[2] = (float)s_att;
    g_scalars[3] = (float)s_rel;
    g_scalars[4] = (float)s_post;
    g_scalars[5] = (float)s_ceil;
}
}
"""


def _get_cpp_lib() -> Any:
    return compile_cpp_kernel(
        "psag",
        _CPP_SRC,
        {
            "cpp_psag_fwd": [
                _F32P,
                ctypes.c_int,
                ctypes.c_int,
                *[ctypes.c_double] * 6,
                *([_F32P] * 3),
            ],
            "cpp_psag_bwd": [
                *([_F32P] * 4),
                ctypes.c_int,
                ctypes.c_int,
                *[ctypes.c_double] * 6,
                _F32P,
                _F32P,
            ],
        },
    )


class _PowerAmpSagFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        pre_g: torch.Tensor,
        sag_k: torch.Tensor,
        att_c: torch.Tensor,
        rel_c: torch.Tensor,
        post_g: torch.Tensor,
        ceil_v: torch.Tensor,
    ) -> torch.Tensor:
        dev, dtype = x.device, x.dtype
        orig_shape = x.shape
        n_samps = int(orig_shape[-1])
        bc = int(x.numel() // max(1, n_samps))
        x_cpu = x.detach().to(device="cpu", dtype=torch.float32).contiguous().reshape(bc, n_samps)
        vals = [float(t.detach().item()) for t in (pre_g, sag_k, att_c, rel_c, post_g, ceil_v)]
        y = torch.empty_like(x_cpu)
        env_h = torch.empty_like(x_cpu)
        ys_h = torch.empty_like(x_cpu)
        lib = _get_cpp_lib()
        if lib is not None:
            lib.cpp_psag_fwd(_fp(x_cpu), bc, n_samps, *vals, _fp(y), _fp(env_h), _fp(ys_h))
        else:
            pg, sk, ac, rc, og, cv = vals
            xn, yn, en, ysn = x_cpu.numpy(), y.numpy(), env_h.numpy(), ys_h.numpy()
            for ci in range(bc):
                env = 0.0
                for t in range(n_samps):
                    en[ci, t] = env
                    g = math.exp(-sk * env * env * env)
                    ys = float(xn[ci, t]) * pg * g
                    ysn[ci, t] = ys
                    ays = abs(ys)
                    env = (env + (ays - env) * ac) if ays >= env else (env * rc)
                    if env < 1e-5:
                        env = 0.0
                    u = (ys * og) / cv
                    au = abs(u)
                    if au <= 0.5:
                        yn[ci, t] = ys * og
                    elif au >= 1.5:
                        yn[ci, t] = cv if u >= 0.0 else -cv
                    else:
                        d = 1.5 - au
                        yn[ci, t] = (1.0 if u >= 0.0 else -1.0) * (1.0 - 0.5 * d * d) * cv
        ctx.save_for_backward(x_cpu, env_h, ys_h)
        ctx.vals = vals
        ctx.orig_shape = orig_shape
        ctx.dev = dev
        ctx.dtype = dtype
        ctx.sc_meta = [(t.device, t.dtype) for t in (pre_g, sag_k, att_c, rel_c, post_g, ceil_v)]
        return y.reshape(orig_shape).to(device=dev, dtype=dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_cpu, env_h, ys_h = ctx.saved_tensors
        bc, n_samps = x_cpu.shape
        gy = (
            grad_out.detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
            .reshape(bc, n_samps)
        )
        gx = torch.empty_like(x_cpu)
        g_sc = torch.zeros(6, dtype=torch.float32)
        lib = _get_cpp_lib()
        if lib is not None:
            lib.cpp_psag_bwd(
                _fp(x_cpu),
                _fp(env_h),
                _fp(ys_h),
                _fp(gy),
                bc,
                n_samps,
                *ctx.vals,
                _fp(gx),
                _fp(g_sc),
            )
        else:
            pg, sk, ac, rc, og, cv = ctx.vals
            xn, en, ysn, gyn, gxn = (
                x_cpu.numpy(),
                env_h.numpy(),
                ys_h.numpy(),
                gy.numpy(),
                gx.numpy(),
            )
            acc = [0.0] * 6
            for ci in range(bc):
                adj_env = 0.0
                for t in range(n_samps - 1, -1, -1):
                    xi, env, ys = float(xn[ci, t]), float(en[ci, t]), float(ysn[ci, t])
                    g = math.exp(-sk * env * env * env)
                    z = ys * og
                    u = z / cv
                    au = abs(u)
                    if au <= 0.5:
                        yo, dydz = z, 1.0
                    elif au >= 1.5:
                        yo, dydz = (cv if u >= 0.0 else -cv), 0.0
                    else:
                        d = 1.5 - au
                        yo, dydz = (1.0 if u >= 0.0 else -1.0) * (1.0 - 0.5 * d * d) * cv, d
                    gyo = float(gyn[ci, t])
                    dz = gyo * dydz
                    acc[5] += gyo * (yo - z * dydz) / cv
                    acc[4] += dz * ys
                    dys = dz * og
                    ays = abs(ys)
                    if ays >= env:
                        acc[2] += adj_env * (ays - env)
                        dys += adj_env * ac * (1.0 if ys >= 0.0 else -1.0)
                        denv_prev = adj_env * (1.0 - ac)
                    else:
                        acc[3] += adj_env * env
                        denv_prev = adj_env * rc
                    gxn[ci, t] = dys * pg * g
                    acc[0] += dys * xi * g
                    dg = dys * xi * pg
                    acc[1] += dg * g * (-env * env * env)
                    adj_env = denv_prev + dg * g * (-3.0 * sk * env * env)
            for j in range(6):
                g_sc[j] = float(acc[j])
        grads = [gx.reshape(ctx.orig_shape).to(device=ctx.dev, dtype=ctx.dtype)]
        for j, (sdev, sdt) in enumerate(ctx.sc_meta):
            grads.append(g_sc[j].to(device=sdev, dtype=sdt))
        return tuple(grads)


@register_op("PowerAmpSag")
class PowerAmpSagOp(BaseOpHandler):
    """Tube power-amp feedback B+ supply sag + C1 quadratic soft-knee output clipper (`pdc=0`)."""

    supports_batched_params = False

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])
        ad = node.attr_dict()
        sr_f = float(ctx.sr)
        pre_g = ctx.eval_val(ad["pre_g"]).clamp(min=0.0)
        sag_k = ctx.eval_val(ad["sag_k"]).clamp(min=0.0)
        att_ms = ctx.eval_val(ad["att_ms"]).clamp(min=1.0).cpu().to(torch.float64)
        rel_ms = ctx.eval_val(ad["rel_ms"]).clamp(min=1.0).cpu().to(torch.float64)
        att_c = -torch.expm1((-2.0 * _LN_10) / (sr_f * att_ms * 1e-3))
        rel_c = torch.exp((-2.0 * _LN_10) / (sr_f * rel_ms * 1e-3))
        post_g = ctx.eval_val(ad["post_g"]).clamp(min=0.0)
        ceil_v = ctx.eval_val(ad["ceil"]).clamp(min=1e-4)
        ctx.set_out(node, _PowerAmpSagFn.apply(sig, pre_g, sag_k, att_c, rel_c, post_g, ceil_v))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ad = node.attr_dict()
        nid = node.id
        ol, or_ = f"psag_{nid}_l", f"psag_{nid}_r"
        ctx.init_clr.append(f"{nid}_l.psag_clr(); {nid}_r.psag_clr();")
        ctx.update_lines.extend(
            [
                f"  {nid}_pg = max(0.0, {ctx.eel(ad['pre_g'])});",
                f"  {nid}_sk = max(0.0, {ctx.eel(ad['sag_k'])});",
                f"  {nid}_ac = 1.0 - exp(-log(100.0) / (sr_s * max(1.0, {ctx.eel(ad['att_ms'])}) * 0.001));",
                f"  {nid}_rc = exp(-log(100.0) / (sr_s * max(1.0, {ctx.eel(ad['rel_ms'])}) * 0.001));",
                f"  {nid}_og = max(0.0, {ctx.eel(ad['post_g'])});",
                f"  {nid}_cv = max(0.0001, {ctx.eel(ad['ceil'])});",
                f"  {nid}_icv = 1.0 / {nid}_cv;",
            ]
        )
        args = f"{nid}_pg, {nid}_sk, {nid}_ac, {nid}_rc, {nid}_og, {nid}_cv, {nid}_icv"
        l_line = f"  {ol} = {nid}_l.psag_proc({il}, {args});"
        r_line = f"  {or_} = {nid}_r.psag_proc({ir}, {args});"
        ctx.sample_lines.extend([l_line, r_line])
        if ctx.emit_mono_fastpath:
            ctx.mono_sample_lines.append(l_line)
            ctx.sync_lr_lines.append(f"{nid}_r.env = {nid}_l.env;")
        ctx.set_vars(node, (ol, or_))


class PowerAmpSagBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `PowerAmpSag`."""

    def power_amp_sag(
        self,
        x: Signal,
        *,
        pre_g: Val | float = 1.0,
        sag_k: Val | float = 12.0,
        att_ms: Val | float = 300.0,
        rel_ms: Val | float = 70.0,
        post_g: Val | float = 1.0,
        ceil: Val | float = 1.4,
        name: str = "psag",
    ) -> Signal:
        """Apply feedback B+ supply sag and C1 quadratic soft-knee clipping (`pdc=0`)."""
        if x.channels != "stereo":
            raise ValueError(f"power_amp_sag expects stereo signal, got {x.channels}")
        return self._add(
            "PowerAmpSag",
            (x,),
            ((x.channels, x.pdc, name or ""),),
            {
                "pre_g": _as_val(pre_g),
                "sag_k": _as_val(sag_k),
                "att_ms": _as_val(att_ms),
                "rel_ms": _as_val(rel_ms),
                "post_g": _as_val(post_g),
                "ceil": _as_val(ceil),
            },
            name=name,
        )[0]
