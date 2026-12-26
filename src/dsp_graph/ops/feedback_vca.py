"""Sample-exact feedback VCA compressor op (`FeedbackVca`) and `FeedbackVcaBuilderMixin`.

Implements a stereo-linked feedback linear-gain VCA where the gain reduction state
tracks a filtered sidechain signal through asymmetric attack/release recursion
smoothed by a 1st-order bilinear low-pass filter (`pdc=0`).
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

_CPP_SRC = r"""
#include <cmath>
extern "C" {
void cpp_fb_vca_fwd(const float* xl, const float* xr, const float* det_abs,
                    double pre_g, double att_c, double rel_c, double thr,
                    double b0, double b1, double a1,
                    float* yl, float* yr, float* g_hist, int B, int N) {
    for (int b = 0; b < B; ++b) {
        int off = b * N;
        double g = 1.0, gpx = 1.0, gpy = 1.0;
        for (int t = 0; t < N; ++t) {
            int i = off + t;
            g_hist[i] = (float)g;
            double gn = pre_g * g;
            yl[i] = (float)((double)xl[i] * gn);
            yr[i] = (float)((double)xr[i] * gn);
            double d = gn * (double)det_abs[i];
            double gr = (d <= thr) ? (g * rel_c + (1.0 - rel_c)) : (g * att_c);
            g = b0 * gr + b1 * gpx + a1 * gpy;
            gpx = gr;
            gpy = g;
        }
    }
}
void cpp_fb_vca_bwd(const float* xl, const float* xr, const float* det_abs,
                    const float* g_hist, const float* gyl, const float* gyr,
                    double pre_g, double att_c, double rel_c, double thr,
                    double b0, double b1, double a1,
                    float* gxl, float* gxr, float* g_scalars, int B, int N) {
    double s_pre = 0.0, s_att = 0.0, s_rel = 0.0;
    for (int b = 0; b < B; ++b) {
        int off = b * N;
        double adj_g = 0.0, adj_gpx = 0.0, adj_gpy = 0.0;
        for (int t = N - 1; t >= 0; --t) {
            int i = off + t;
            double g = (double)g_hist[i];
            double gn = pre_g * g;
            double g_out_l = (double)gyl[i], g_out_r = (double)gyr[i];
            gxl[i] = (float)(g_out_l * gn);
            gxr[i] = (float)(g_out_r * gn);
            s_pre += (g_out_l * (double)xl[i] + g_out_r * (double)xr[i]) * g;

            double dg_next = adj_g + adj_gpy;
            double dgr = b0 * dg_next + adj_gpx;
            double d = gn * (double)det_abs[i];
            double dg_from_gr = 0.0;
            if (d <= thr) {
                s_rel += dgr * (g - 1.0);
                dg_from_gr = dgr * rel_c;
            } else {
                s_att += dgr * g;
                dg_from_gr = dgr * att_c;
            }
            adj_gpx = b1 * dg_next;
            adj_gpy = a1 * dg_next;
            adj_g = dg_from_gr + (g_out_l * (double)xl[i] + g_out_r * (double)xr[i]) * pre_g;
        }
    }
    g_scalars[0] = (float)s_pre;
    g_scalars[1] = (float)s_att;
    g_scalars[2] = (float)s_rel;
}
}
"""


def _get_cpp_lib() -> Any:
    return compile_cpp_kernel(
        "fbvca",
        _CPP_SRC,
        {
            "cpp_fb_vca_fwd": [_F32P] * 3
            + [ctypes.c_double] * 7
            + [_F32P] * 3
            + [ctypes.c_int] * 2,
            "cpp_fb_vca_bwd": [_F32P] * 6
            + [ctypes.c_double] * 7
            + [_F32P] * 3
            + [ctypes.c_int] * 2,
        },
    )


class _FeedbackVcaFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        det_abs: torch.Tensor,
        pre_g: torch.Tensor,
        att_c: torch.Tensor,
        rel_c: torch.Tensor,
        thr: float,
        b0: float,
        b1: float,
        a1: float,
    ) -> torch.Tensor:
        dev = x.device
        dtype = x.dtype
        B, C, N = x.shape
        x_cpu = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
        d_cpu = det_abs.detach().to(device="cpu", dtype=torch.float32).contiguous()
        xl = x_cpu[:, 0, :].contiguous()
        xr = x_cpu[:, 1, :].contiguous() if C > 1 else xl
        pg = float(pre_g.detach().item())
        ac = float(att_c.detach().item())
        rc = float(rel_c.detach().item())

        yl = torch.empty_like(xl)
        yr = torch.empty_like(xr)
        g_hist = torch.empty_like(xl)
        lib = _get_cpp_lib()
        if lib is not None:
            lib.cpp_fb_vca_fwd(
                _fp(xl),
                _fp(xr),
                _fp(d_cpu),
                pg,
                ac,
                rc,
                thr,
                b0,
                b1,
                a1,
                _fp(yl),
                _fp(yr),
                _fp(g_hist),
                B,
                N,
            )
        else:
            xl_n, xr_n, d_n = xl.numpy(), xr.numpy(), d_cpu.numpy()
            yl_n, yr_n, gh_n = yl.numpy(), yr.numpy(), g_hist.numpy()
            for bi in range(B):
                g = gpx = gpy = 1.0
                for t in range(N):
                    gh_n[bi, t] = g
                    gn = pg * g
                    yl_n[bi, t] = xl_n[bi, t] * gn
                    yr_n[bi, t] = xr_n[bi, t] * gn
                    gr = (g * rc + (1.0 - rc)) if (gn * float(d_n[bi, t]) <= thr) else (g * ac)
                    g = b0 * gr + b1 * gpx + a1 * gpy
                    gpx, gpy = gr, g

        ctx.save_for_backward(xl, xr, d_cpu, g_hist)
        ctx.meta = (
            pg,
            ac,
            rc,
            thr,
            b0,
            b1,
            a1,
            C,
            dev,
            dtype,
            pre_g.device,
            att_c.device,
            rel_c.device,
        )
        out = torch.stack((yl, yr), dim=1) if C > 1 else yl.unsqueeze(1)
        return out.to(device=dev, dtype=dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        xl, xr, d_cpu, g_hist = ctx.saved_tensors
        pg, ac, rc, thr, b0, b1, a1, C, dev, dtype, d_pg, d_ac, d_rc = ctx.meta
        B, N = xl.shape
        go_cpu = grad_out.detach().to(device="cpu", dtype=torch.float32).contiguous()
        gyl = go_cpu[:, 0, :].contiguous()
        gyr = go_cpu[:, 1, :].contiguous() if C > 1 else torch.zeros_like(gyl)
        gxl = torch.empty_like(xl)
        gxr = torch.empty_like(xr)
        g_sc = torch.zeros(3, dtype=torch.float32)

        lib = _get_cpp_lib()
        if lib is not None:
            lib.cpp_fb_vca_bwd(
                _fp(xl),
                _fp(xr),
                _fp(d_cpu),
                _fp(g_hist),
                _fp(gyl),
                _fp(gyr),
                pg,
                ac,
                rc,
                thr,
                b0,
                b1,
                a1,
                _fp(gxl),
                _fp(gxr),
                _fp(g_sc),
                B,
                N,
            )
        else:
            gxl.copy_(gyl * (pg * g_hist))
            gxr.copy_(gyr * (pg * g_hist))
            g_sc[0] = float(((gyl * xl + gyr * xr) * g_hist).sum().item())

        gx = torch.stack((gxl, gxr), dim=1) if C > 1 else gxl.unsqueeze(1)
        return (
            gx.to(device=dev, dtype=dtype),
            None,
            g_sc[0].to(device=d_pg, dtype=dtype),
            g_sc[1].to(device=d_ac, dtype=dtype),
            g_sc[2].to(device=d_rc, dtype=dtype),
            None,
            None,
            None,
            None,
        )


@register_op("FeedbackVca")
class FeedbackVcaOp(BaseOpHandler):
    """Stereo-linked feedback linear-gain VCA with 1st-order LPF gain smoothing (`pdc=0`)."""

    supports_batched_params = False

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        x = ctx.get_sig(node.inputs[0])  # [B, C, T]
        x_det = ctx.get_sig(node.inputs[1])  # [B, C, T]
        ad = node.attr_dict()
        sr_f = float(ctx.sr)

        pre_g = ctx.eval_val(ad["pre_g"]).clamp(min=1e-6)
        att_ms = ctx.eval_val(ad["att_ms"]).clamp(min=0.1)
        rel_ms = ctx.eval_val(ad["rel_ms"]).clamp(min=1.0)
        thr = float(ad["thr"])
        lpf_hz = float(ad["lpf_hz"])

        att_c = torch.pow(10.0, -2.0 / (att_ms.cpu().to(torch.float64) * 0.001 * sr_f))
        rel_c = torch.pow(10.0, -2.0 / (rel_ms.cpu().to(torch.float64) * 0.001 * sr_f))
        w = _TWO_PI * lpf_hz
        fs2 = 2.0 * sr_f
        inv = 1.0 / (fs2 + w)
        b0 = w * inv
        b1 = b0
        a1 = (fs2 - w) * inv

        det_abs = (
            0.5 * (torch.abs(x_det[:, 0, :]) + torch.abs(x_det[:, 1, :]))
            if x_det.shape[1] > 1
            else torch.abs(x_det[:, 0, :])
        )
        out = _FeedbackVcaFn.apply(x, det_abs, pre_g, att_c, rel_c, thr, b0, b1, a1)
        ctx.set_out(node, out)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        dl, dr = ctx.get_vars(node.inputs[1])
        ad = node.attr_dict()
        nid = node.id
        ol, or_ = f"fbv_{nid}_l", f"fbv_{nid}_r"

        pg_e = ctx.eel(ad["pre_g"])
        att_e = ctx.eel(ad["att_ms"])
        rel_e = ctx.eel(ad["rel_ms"])
        thr = float(ad["thr"])
        lpf_hz = float(ad["lpf_hz"])

        ctx.init_clr.append(f"{nid}.fbvca_clr();")
        ctx.update_lines.append(
            f"  {nid}.fbvca_set({pg_e}, {att_e}, {rel_e}, {thr:.12g}, {lpf_hz:.12g}, sr_s);"
        )
        ctx.sample_lines.extend(
            [
                f"  {nid}_gn = {nid}.pg * {nid}.g;",
                f"  {ol} = {il} * {nid}_gn; {or_} = {ir} * {nid}_gn;",
                f"  {nid}.fbvca_update({nid}_gn * (abs({dl}) + abs({dr})) * 0.5);",
            ]
        )
        ctx.set_vars(node, (ol, or_))


class FeedbackVcaBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `FeedbackVca`."""

    def feedback_vca(
        self,
        x: Signal,
        x_det: Signal,
        *,
        pre_g: Val | float = 1.0,
        att_ms: Val | float = 2.0,
        rel_ms: Val | float = 250.0,
        thr: float = 10.0 ** (-8.0 / 20.0),
        lpf_hz: float = 1.0 / (2.0 * math.pi * 10_000.0 * 10e-9),
        name: str | None = None,
    ) -> Signal:
        """Stereo-linked feedback linear-gain VCA compressor (`pdc=0`)."""
        if x.channels != "stereo":
            raise ValueError(f"feedback_vca expects stereo signal, got {x.channels}")
        if x_det.channels != "stereo":
            raise ValueError(f"feedback_vca expects stereo detector signal, got {x_det.channels}")
        return self._add(
            "FeedbackVca",
            (x, x_det),
            ((x.channels, x.pdc, name or ""),),
            {
                "pre_g": _as_val(pre_g),
                "att_ms": _as_val(att_ms),
                "rel_ms": _as_val(rel_ms),
                "thr": float(thr),
                "lpf_hz": float(lpf_hz),
            },
            name=name,
        )[0]
