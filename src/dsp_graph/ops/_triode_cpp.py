"""C++17 Koren 12AX7 triode load-line kernel and Python fallback for `TriodeStage`."""

from __future__ import annotations

import ctypes
import math
from typing import Any

from dsp_graph.kernels._cpp_jit import F32P as _F32P
from dsp_graph.kernels._cpp_jit import compile_cpp_kernel

LUT_N = 512
V_MIN = -16.0
V_MAX = 4.0
V_SPAN = V_MAX - V_MIN
DBL_P = ctypes.POINTER(ctypes.c_double)

_CPP_SRC = r"""
#include <cmath>
extern "C" {
static inline double koren_ip(double vgk, double vpk, double mu, double ex,
                              double kg1, double kp, double kvb) {
    if (vpk <= 0.0) return 0.0;
    double u = kp * (1.0 / mu + vgk / std::sqrt(kvb + vpk * vpk));
    double sp = (u > 30.0) ? u : ((u > -30.0) ? std::log1p(std::exp(u)) : 0.0);
    double e1 = (vpk / kp) * sp;
    return (e1 > 0.0) ? (2.0 * std::pow(e1, ex) / kg1) : 0.0;
}
static double build_lut(double* lut, double rp, double rk, double vb,
                        double mu, double ex, double kg1, double kp, double kvb,
                        int byp, int inv) {
    double lo = 0.0, hi = vb / std::fmax(rp + rk, 1.0);
    for (int it = 0; it < 48; ++it) {
        double mid = 0.5 * (lo + hi);
        double f = mid - koren_ip(-mid * rk, vb - mid * (rp + rk), mu, ex, kg1, kp, kvb);
        if (f > 0.0) hi = mid; else lo = mid;
    }
    double ip0 = 0.5 * (lo + hi);
    double vk0 = ip0 * rk;
    double sgn = inv ? -1.0 : 1.0;
    for (int i = 0; i <= 512; ++i) {
        double vg = -16.0 + i * (20.0 / 512.0);
        double l = 0.0;
        double h = byp ? ((vb - vk0) / std::fmax(rp, 1.0)) : (vb / std::fmax(rp + rk, 1.0));
        for (int it = 0; it < 40; ++it) {
            double mid = 0.5 * (l + h);
            double vpk = byp ? (vb - vk0 - mid * rp) : (vb - mid * (rp + rk));
            double vgk_e = byp ? vg : (vg - (mid - ip0) * rk);
            double f = mid - koren_ip(vgk_e, vpk, mu, ex, kg1, kp, kvb);
            if (f > 0.0) h = mid; else l = mid;
        }
        lut[i] = sgn * rp * (0.5 * (l + h) - ip0);
    }
    double u0 = (-vk0 + 16.0) * (512.0 / 20.0);
    if (u0 < 0.0) u0 = 0.0;
    if (u0 > 512.0) u0 = 512.0;
    int i0 = (int)std::floor(u0);
    if (i0 > 511) i0 = 511;
    double lut0 = lut[i0] + (u0 - i0) * (lut[i0 + 1] - lut[i0]);
    for (int i = 0; i <= 512; ++i) lut[i] -= lut0;
    return vk0;
}
void cpp_triode_fwd(const float* x, int BC, int N,
                    double rp, double rk, double vb_sup,
                    double mu, double ex, double kg1, double kp, double kvb,
                    int byp, int inv,
                    double in_sc, double out_sc, double gdiv, double achg, double arel, double dcp,
                    float* y, float* vb_hist, float* yt_hist, float* yo_hist,
                    double* lut_out, double* vk0_out) {
    double vk0 = build_lut(lut_out, rp, rk, vb_sup, mu, ex, kg1, kp, kvb, byp, inv);
    *vk0_out = vk0;
    double dcg = (dcp > 0.0) ? (0.5 * (1.0 + dcp)) : 1.0;
    for (int bc = 0; bc < BC; ++bc) {
        int off = bc * N;
        double vb = 0.0, dcx = 0.0, dcy = 0.0;
        for (int t = 0; t < N; ++t) {
            int i = off + t;
            vb_hist[i] = (float)vb;
            double v = (double)x[i] * in_sc - vb;
            double vgk = v - vk0;
            double vgk_e;
            if (vgk > 0.0) {
                vgk_e = vgk * gdiv;
                vb = arel * (vb + achg * vgk);
            } else {
                vgk_e = vgk;
                vb = arel * vb;
            }
            if (std::fabs(vb) < 1e-12) vb = 0.0;
            double u = (vgk_e + 16.0) * (512.0 / 20.0);
            if (u < 0.0) u = 0.0;
            if (u > 512.0) u = 512.0;
            int idx = (int)std::floor(u);
            if (idx > 511) idx = 511;
            double fr = u - idx;
            double dvp = lut_out[idx] + fr * (lut_out[idx + 1] - lut_out[idx]);
            double yt = dvp * out_sc;
            yt_hist[i] = (float)yt;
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
void cpp_triode_bwd(const float* x, const float* vb_hist, const float* yt_hist,
                    const float* yo_hist, const float* gy, const double* lut, double vk0,
                    int BC, int N,
                    double rp, double rk, double vb_sup,
                    double mu, double ex, double kg1, double kp, double kvb,
                    int byp, int inv,
                    double in_sc, double out_sc, double gdiv, double achg, double arel, double dcp,
                    float* gx, double* g_scalars) {
    double dcg = (dcp > 0.0) ? (0.5 * (1.0 + dcp)) : 1.0;
    double g_in = 0.0, g_out = 0.0, g_gdiv = 0.0, g_achg = 0.0, g_arel = 0.0;
    double g_dcp = 0.0, g_vk0 = 0.0;
    double g_lut[513] = {0.0};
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
                g_dcp += adj_y * (yo_prev + 0.5 * (yt - yt_prev));
                gyt = dcg * (adj_y - adj_y_next);
                adj_y_next = adj_y;
            } else {
                gyt = (double)gy[i];
            }
            double v = xi * in_sc - vb;
            double vgk = v - vk0;
            double vgk_e = (vgk > 0.0) ? (vgk * gdiv) : vgk;
            double u = (vgk_e + 16.0) * (512.0 / 20.0);
            int clamped = 0;
            if (u < 0.0) { u = 0.0; clamped = 1; }
            if (u > 512.0) { u = 512.0; clamped = 1; }
            int idx = (int)std::floor(u);
            if (idx > 511) idx = 511;
            double fr = u - idx;
            double dvp = lut[idx] + fr * (lut[idx + 1] - lut[idx]);
            g_out += gyt * dvp;
            double g_dvp = gyt * out_sc;
            g_lut[idx] += g_dvp * (1.0 - fr);
            g_lut[idx + 1] += g_dvp * fr;
            double g_vgke = clamped ? 0.0 : (g_dvp * (lut[idx + 1] - lut[idx]) * (512.0 / 20.0));
            double g_vgk = 0.0;
            if (vgk > 0.0) {
                g_gdiv += g_vgke * vgk;
                g_vgk = g_vgke * gdiv;
                g_arel += adj_vb * (vb + achg * vgk);
                g_achg += adj_vb * arel * vgk;
                g_vgk += adj_vb * arel * achg;
            } else {
                g_vgk = g_vgke;
                g_arel += adj_vb * vb;
            }
            g_vk0 -= g_vgk;
            double g_v = g_vgk;
            g_in += g_v * xi;
            gx[i] = (float)(g_v * in_sc);
            adj_vb = adj_vb * arel - g_v;
        }
    }
    double lp[513], lm[513];
    double params[3] = {rp, rk, vb_sup};
    double eps[3] = {
        std::fmax(0.5, rp * 1e-4), std::fmax(0.1, rk * 1e-4), std::fmax(0.01, vb_sup * 1e-4)
    };
    double g_phys[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < 3; ++k) {
        double pp[3] = {params[0], params[1], params[2]};
        double pm[3] = {params[0], params[1], params[2]};
        pp[k] += eps[k];
        pm[k] = std::fmax(1.0, pm[k] - eps[k]);
        double vkp = build_lut(lp, pp[0], pp[1], pp[2], mu, ex, kg1, kp, kvb, byp, inv);
        double vkm = build_lut(lm, pm[0], pm[1], pm[2], mu, ex, kg1, kp, kvb, byp, inv);
        double dot = g_vk0 * (vkp - vkm);
        for (int i = 0; i <= 512; ++i) dot += g_lut[i] * (lp[i] - lm[i]);
        g_phys[k] = dot / (pp[k] - pm[k]);
    }
    g_scalars[0] = g_phys[0];
    g_scalars[1] = g_phys[1];
    g_scalars[2] = g_phys[2];
    g_scalars[3] = g_in;
    g_scalars[4] = g_out;
    g_scalars[5] = g_gdiv;
    g_scalars[6] = g_achg;
    g_scalars[7] = g_arel;
    g_scalars[8] = g_dcp;
}
}
"""

_CI, _CD = ctypes.c_int, ctypes.c_double
_SIGNATURES: dict[str, list[Any]] = {
    "cpp_triode_fwd": [
        _F32P,
        _CI,
        _CI,
        _CD,
        _CD,
        _CD,
        _CD,
        _CD,
        _CD,
        _CD,
        _CD,
        _CI,
        _CI,
        _CD,
        _CD,
        _CD,
        _CD,
        _CD,
        _CD,
        _F32P,
        _F32P,
        _F32P,
        _F32P,
        DBL_P,
        DBL_P,
    ],
    "cpp_triode_bwd": [
        _F32P,
        _F32P,
        _F32P,
        _F32P,
        _F32P,
        DBL_P,
        _CD,
        _CI,
        _CI,
        _CD,
        _CD,
        _CD,
        _CD,
        _CD,
        _CD,
        _CD,
        _CD,
        _CI,
        _CI,
        _CD,
        _CD,
        _CD,
        _CD,
        _CD,
        _CD,
        _F32P,
        DBL_P,
    ],
}


def get_triode_cpp_lib() -> ctypes.CDLL | None:
    """Compile or return cached C++17 `TriodeStage` kernel library."""
    return compile_cpp_kernel("triode", _CPP_SRC, _SIGNATURES)


def _koren_ip_py(
    vgk: float, vpk: float, mu: float, ex: float, kg1: float, kp: float, kvb: float
) -> float:
    if vpk <= 0.0:
        return 0.0
    u = kp * (1.0 / mu + vgk / math.sqrt(kvb + vpk * vpk))
    sp = u if u > 30.0 else (math.log1p(math.exp(u)) if u > -30.0 else 0.0)
    e1 = (vpk / kp) * sp
    return (2.0 * (e1**ex) / kg1) if e1 > 0.0 else 0.0


def build_triode_lut_py(
    rp: float,
    rk: float,
    vb_sup: float,
    mu: float,
    ex: float,
    kg1: float,
    kp: float,
    kvb: float,
    byp: bool,
    inv: bool,
) -> tuple[list[float], float]:
    """Build the 513-point Koren 12AX7 load-line LUT and quiescent cathode voltage ``Vk0``."""
    lo, hi = 0.0, vb_sup / max(rp + rk, 1.0)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if mid - _koren_ip_py(-mid * rk, vb_sup - mid * (rp + rk), mu, ex, kg1, kp, kvb) > 0.0:
            hi = mid
        else:
            lo = mid
    ip0 = 0.5 * (lo + hi)
    vk0 = ip0 * rk
    sgn = -1.0 if inv else 1.0
    lut: list[float] = []
    for i in range(LUT_N + 1):
        vg = V_MIN + i * (V_SPAN / LUT_N)
        l_i = 0.0
        h_i = ((vb_sup - vk0) / max(rp, 1.0)) if byp else (vb_sup / max(rp + rk, 1.0))
        for _ in range(40):
            mid = 0.5 * (l_i + h_i)
            vpk = (vb_sup - vk0 - mid * rp) if byp else (vb_sup - mid * (rp + rk))
            vgk_e = vg if byp else (vg - (mid - ip0) * rk)
            if mid - _koren_ip_py(vgk_e, vpk, mu, ex, kg1, kp, kvb) > 0.0:
                h_i = mid
            else:
                l_i = mid
        lut.append(sgn * rp * (0.5 * (l_i + h_i) - ip0))
    u0 = max(0.0, min(512.0, (-vk0 + 16.0) * (512.0 / 20.0)))
    i0 = min(511, math.floor(u0))
    lut0 = lut[i0] + (u0 - i0) * (lut[i0 + 1] - lut[i0])
    return [v - lut0 for v in lut], vk0
