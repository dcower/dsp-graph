"""Differentiable Clarke-adjoint AR envelopes and associative scan kernels.

Provides O(1)-graph-depth asymmetric 1-pole AR envelopes via a zero-copy Apple
Silicon Metal shader (``torch.mps.compile_shader``), a multi-threaded C++17
float64-adjoint backend, and a pure-PyTorch CPU/MPS fallback, plus a Blelloch
parallel affine scan for symmetric 1-pole smoothers.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import math
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_LOG = logging.getLogger(__name__)

_METAL_SRC = r"""
#include <metal_stdlib>
using namespace metal;
kernel void ar_env_fwd(device const float* x [[buffer(0)]], device const float* a_att [[buffer(1)]],
    device const float* a_rel [[buffer(2)]], device const float* init_y [[buffer(3)]],
    device float* y [[buffer(4)]], device const int* p [[buffer(5)]], uint s [[thread_position_in_grid]]) {
    int S = p[0], N = p[1], dir = p[2], tv = p[3]; if ((int)s >= S) return;
    int b = (int)s * N; float aa = a_att[s], arc = tv ? 0.0f : a_rel[s], st = init_y[s];
    for (int t = 0; t < N; ++t) {
        float xt = x[b + t], ar = tv ? a_rel[b + t] : arc;
        float a = ((dir > 0) ? (xt > st) : (xt < st)) ? aa : ar;
        st = a * st + (1.0f - a) * xt; y[b + t] = st;
    }
}
kernel void ar_env_bwd(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
    device const float* gy [[buffer(2)]], device const float* a_att [[buffer(3)]],
    device const float* a_rel [[buffer(4)]], device const float* init_y [[buffer(5)]],
    device float* gx [[buffer(6)]], device float* gaa [[buffer(7)]], device float* gar [[buffer(8)]],
    device const int* p [[buffer(9)]], uint s [[thread_position_in_grid]]) {
    int S = p[0], N = p[1], dir = p[2], tv = p[3]; if ((int)s >= S) return;
    int b = (int)s * N; float aa = a_att[s], arc = tv ? 0.0f : a_rel[s], y0 = init_y[s];
    float adj = 0.0f, s_aa = 0.0f, s_ar = 0.0f;
    for (int t = N - 1; t >= 0; --t) {
        float xt = x[b + t], yp = (t > 0) ? y[b + t - 1] : y0, ar = tv ? a_rel[b + t] : arc;
        bool att = (dir > 0) ? (xt > yp) : (xt < yp); float a = att ? aa : ar;
        adj += gy[b + t]; gx[b + t] = (1.0f - a) * adj; float da = adj * (yp - xt);
        if (att) { s_aa += da; if (tv) gar[b + t] = 0.0f; }
        else { if (tv) gar[b + t] = da; else s_ar += da; }
        adj *= a;
    }
    gaa[s] = s_aa; if (!tv) gar[s] = s_ar;
}
"""

_CPP_SRC = r"""
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>
extern "C" {
void cpp_ar_env_fwd(const float* x, const float* a_att, const float* a_rel, const float* iy,
                    float* y, int S, int N, int dir, int tv) {
    auto run = [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            int b = s * N; float aa = a_att[s], arc = tv ? 0.0f : a_rel[s], st = iy[s];
            const float *xs = x + b, *ars = tv ? (a_rel + b) : nullptr; float* ys = y + b;
            for (int t = 0; t < N; ++t) {
                float xt = xs[t], ar = tv ? ars[t] : arc;
                float a = ((dir > 0) ? (xt > st) : (xt < st)) ? aa : ar;
                st = a * st + (1.0f - a) * xt; ys[t] = st;
            }
        }
    };
    int nt = std::min(S, (int)std::max(1u, std::thread::hardware_concurrency()));
    if (nt <= 1 || (long long)S * N < 65536) { run(0, S); return; }
    std::vector<std::thread> th; th.reserve(nt);
    for (int i = 0; i < nt; ++i) th.emplace_back(run, (i * S) / nt, ((i + 1) * S) / nt);
    for (auto& t : th) t.join();
}
void cpp_ar_env_bwd(const float* x, const float* y, const float* gy, const float* a_att,
                    const float* a_rel, const float* iy, float* gx, float* gaa, float* gar,
                    int S, int N, int dir, int tv) {
    auto run = [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            int b = s * N; double aa = a_att[s], arc = tv ? 0.0f : a_rel[s], y0 = iy[s];
            const float *xs = x + b, *ys = y + b, *gys = gy + b, *ars = tv ? (a_rel + b) : nullptr;
            float *gxs = gx + b, *gars = tv ? (gar + b) : nullptr;
            double adj = 0.0, s_aa = 0.0, s_ar = 0.0;
            for (int t = N - 1; t >= 0; --t) {
                double xt = xs[t], yp = (t > 0) ? (double)ys[t - 1] : y0, ar = tv ? (double)ars[t] : arc;
                bool att = (dir > 0) ? (xt > yp) : (xt < yp); double a = att ? aa : ar;
                adj += gys[t]; gxs[t] = (float)((1.0 - a) * adj); double da = adj * (yp - xt);
                if (att) { s_aa += da; if (tv) gars[t] = 0.0f; }
                else { if (tv) gars[t] = (float)da; else s_ar += da; }
                adj *= a;
            }
            gaa[s] = (float)s_aa; if (!tv) gar[s] = (float)s_ar;
        }
    };
    int nt = std::min(S, (int)std::max(1u, std::thread::hardware_concurrency()));
    if (nt <= 1 || (long long)S * N < 65536) { run(0, S); return; }
    std::vector<std::thread> th; th.reserve(nt);
    for (int i = 0; i < nt; ++i) th.emplace_back(run, (i * S) / nt, ((i + 1) * S) / nt);
    for (auto& t : th) t.join();
}
}
"""

_INIT_LOCK = threading.Lock()
_METAL_LIB, _METAL_TRIED, _CPP_LIB, _CPP_TRIED = None, False, None, False
_F32P = ctypes.POINTER(ctypes.c_float)


def _get_metal_lib():
    global _METAL_LIB, _METAL_TRIED
    if _METAL_TRIED:
        return _METAL_LIB
    with _INIT_LOCK:
        if not _METAL_TRIED:
            _METAL_TRIED = True
            if torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"):
                try:
                    _METAL_LIB = torch.mps.compile_shader(_METAL_SRC)
                except (RuntimeError, OSError) as exc:
                    _LOG.warning(
                        "Metal AR shader compile failed (%s); falling back to C++/Torch", exc
                    )
                    _METAL_LIB = None
    return _METAL_LIB


def _get_cpp_lib():
    global _CPP_LIB, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP_LIB
    with _INIT_LOCK:
        if not _CPP_TRIED:
            _CPP_TRIED = True
            try:
                cdir = (
                    Path(
                        os.environ.get("DSP_GRAPH_CACHE_DIR")
                        or (Path(tempfile.gettempdir()) / "dsp_graph_cache")
                    )
                    / "diff_ar_ops"
                )
                cdir.mkdir(parents=True, exist_ok=True)
                tag = hashlib.sha256(_CPP_SRC.encode("utf-8")).hexdigest()[:12]
                cpp_p, so_p = cdir / f"diff_ar_{tag}.cpp", cdir / f"libdiff_ar_{tag}.so"
                if not so_p.exists():
                    cpp_p.write_text(_CPP_SRC, encoding="utf-8")
                    tmp_so = cdir / f".tmp_{tag}.so"
                    subprocess.run(
                        [
                            "clang++",
                            "-O3",
                            "-shared",
                            "-fPIC",
                            "-std=c++17",
                            "-pthread",
                            str(cpp_p),
                            "-o",
                            str(tmp_so),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    tmp_so.replace(so_p)
                lib = ctypes.CDLL(str(so_p))
                lib.cpp_ar_env_fwd.argtypes = [_F32P] * 5 + [ctypes.c_int] * 4
                lib.cpp_ar_env_bwd.argtypes = [_F32P] * 9 + [ctypes.c_int] * 4
                _CPP_LIB = lib
            except (OSError, subprocess.SubprocessError) as exc:
                _LOG.warning("C++ AR kernel compile/load failed (%s); falling back to Torch", exc)
                _CPP_LIB = None
    return _CPP_LIB


class _MetalAREnvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        a_att: torch.Tensor,
        a_rel: torch.Tensor,
        init_y: torch.Tensor,
        direction: int,
    ):
        x_c = x.contiguous()
        S, N = x_c.shape
        tv = 1 if a_rel.ndim == 2 else 0
        aa_c = a_att.contiguous().view(S)
        ar_c = a_rel.contiguous().view(S, N) if tv else a_rel.contiguous().view(S)
        iy_c = init_y.contiguous().view(S)
        y = torch.empty_like(x_c)
        params = torch.tensor([S, N, int(direction), tv], dtype=torch.int32, device=x_c.device)
        _get_metal_lib().ar_env_fwd(x_c, aa_c, ar_c, iy_c, y, params, threads=S)
        ctx.save_for_backward(x_c, y, aa_c, ar_c, iy_c, params)
        ctx.tv = tv
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_c, y, aa_c, ar_c, iy_c, params = ctx.saved_tensors
        S, N = x_c.shape
        gx, gaa = torch.empty_like(x_c), torch.empty((S,), dtype=x_c.dtype, device=x_c.device)
        gar = torch.empty((S, N) if ctx.tv else (S,), dtype=x_c.dtype, device=x_c.device)
        _get_metal_lib().ar_env_bwd(
            x_c, y, grad_y.contiguous(), aa_c, ar_c, iy_c, gx, gaa, gar, params, threads=S
        )
        return gx, gaa, gar, None, None


class _CppAREnvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        a_att: torch.Tensor,
        a_rel: torch.Tensor,
        init_y: torch.Tensor,
        direction: int,
    ):
        dev, (S, N), tv = x.device, x.shape, (1 if a_rel.ndim == 2 else 0)
        x_np = np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)
        aa_np = np.ascontiguousarray(a_att.detach().cpu().numpy().reshape(S), dtype=np.float32)
        ar_np = np.ascontiguousarray(
            a_rel.detach().cpu().numpy().reshape((S, N) if tv else (S,)), dtype=np.float32
        )
        iy_np, y_np = (
            np.ascontiguousarray(init_y.detach().cpu().numpy().reshape(S), dtype=np.float32),
            np.empty_like(x_np),
        )
        _get_cpp_lib().cpp_ar_env_fwd(
            *(a.ctypes.data_as(_F32P) for a in (x_np, aa_np, ar_np, iy_np, y_np)),
            S,
            N,
            int(direction),
            tv,
        )
        ctx.saved_np, ctx.meta = (x_np, y_np, aa_np, ar_np, iy_np), (dev, S, N, int(direction), tv)
        return torch.from_numpy(y_np).to(dev)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_np, y_np, aa_np, ar_np, iy_np = ctx.saved_np
        dev, S, N, direction, tv = ctx.meta
        gy_np = np.ascontiguousarray(grad_y.detach().cpu().numpy(), dtype=np.float32)
        gx_np, gaa_np, gar_np = (
            np.empty_like(x_np),
            np.empty((S,), dtype=np.float32),
            np.empty((S, N) if tv else (S,), dtype=np.float32),
        )
        _get_cpp_lib().cpp_ar_env_bwd(
            *(
                a.ctypes.data_as(_F32P)
                for a in (x_np, y_np, gy_np, aa_np, ar_np, iy_np, gx_np, gaa_np, gar_np)
            ),
            S,
            N,
            direction,
            tv,
        )
        return (
            torch.from_numpy(gx_np).to(dev),
            torch.from_numpy(gaa_np).to(dev),
            torch.from_numpy(gar_np).to(dev),
            None,
            None,
        )


class _TorchAREnvFn(torch.autograd.Function):
    """Pure-PyTorch float64-adjoint Clarke AR fallback (works on CPU & MPS without compiler)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        a_att: torch.Tensor,
        a_rel: torch.Tensor,
        init_y: torch.Tensor,
        direction: int,
    ):
        S, N, tv = x.shape[0], x.shape[1], (1 if a_rel.ndim == 2 else 0)
        xd, aa, ar, st = (t.detach().cpu().double() for t in (x, a_att, a_rel, init_y))
        st, yd = st.clone(), torch.empty((S, N), dtype=torch.float64)
        for t in range(N):
            xt, art = xd[:, t], (ar[:, t] if tv else ar)
            a = torch.where((xt > st) if direction > 0 else (xt < st), aa, art)
            st = a * st + (1.0 - a) * xt
            yd[:, t] = st
        y = yd.to(device=x.device, dtype=x.dtype)
        ctx.save_for_backward(x, y, a_att, a_rel, init_y)
        ctx.meta = (int(direction), tv)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, y, a_att, a_rel, init_y = ctx.saved_tensors
        direction, tv = ctx.meta
        S, N = x.shape
        xd, yd, gyd, aa, ar, y0 = (
            t.detach().cpu().double() for t in (x, y, grad_y, a_att, a_rel, init_y)
        )
        adj, s_aa, s_ar, z = (torch.zeros(S, dtype=torch.float64) for _ in range(4))
        gxd = torch.empty((S, N), dtype=torch.float64)
        gard = torch.empty((S, N), dtype=torch.float64) if tv else None
        for t in range(N - 1, -1, -1):
            xt = xd[:, t]
            yp = yd[:, t - 1] if t > 0 else y0
            art = ar[:, t] if tv else ar
            att = (xt > yp) if direction > 0 else (xt < yp)
            a = torch.where(att, aa, art)
            adj = adj + gyd[:, t]
            gxd[:, t] = (1.0 - a) * adj
            da = adj * (yp - xt)
            s_aa = s_aa + torch.where(att, da, z)
            if tv and gard is not None:
                gard[:, t] = torch.where(att, z, da)
            else:
                s_ar = s_ar + torch.where(att, z, da)
            adj = adj * a
        kw = {"device": x.device, "dtype": x.dtype}
        return (
            gxd.to(**kw),
            s_aa.to(**kw),
            (gard.to(**kw) if (tv and gard is not None) else s_ar.to(**kw)),
            None,
            None,
        )


def _as_t(v: float | torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return (
        (v if (v.dtype == dtype and v.device == device) else v.to(device=device, dtype=dtype))
        if isinstance(v, torch.Tensor)
        else torch.tensor(v, dtype=dtype, device=device)
    )


def _prep_ar(
    x: torch.Tensor,
    a_att: float | torch.Tensor,
    a_rel: float | torch.Tensor,
    init_val: float | torch.Tensor,
) -> tuple[tuple[int, ...], int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lead, N = tuple(x.shape[:-1]), x.shape[-1]
    S, sh = (int(math.prod(lead)) if lead else 1), (lead if lead else (1,))
    aa = _as_t(a_att, x.dtype, x.device).expand(sh).reshape(S)
    ar_t = _as_t(a_rel, x.dtype, x.device)
    ar = (
        ar_t.expand(*lead, N).reshape(S, N)
        if (ar_t.ndim == x.ndim and ar_t.shape[-1] == N)
        else ar_t.expand(sh).reshape(S)
    )
    iy = _as_t(init_val, x.dtype, x.device).expand(sh).reshape(S)
    return lead, N, x.reshape(S, N), aa, ar, iy


def ar_env(
    x: torch.Tensor,
    a_att: float | torch.Tensor,
    a_rel: float | torch.Tensor,
    init_val: float | torch.Tensor = 0.0,
    direction: int = 1,
    backend: str = "auto",
) -> torch.Tensor:
    """Compute an exact O(1)-depth differentiable asymmetric 1-pole AR envelope.

    Selects Metal on Apple MPS, compiled C++17 float64-adjoint on CPU, or the
    pure-PyTorch fallback based on ``backend`` and available runtimes.
    """
    lead, N, x2, aa, ar, iy = _prep_ar(x, a_att, a_rel, init_val)
    bk = backend.lower()
    fn: type[torch.autograd.Function]
    if bk == "torch":
        fn = _TorchAREnvFn
    elif bk == "cpp" and _get_cpp_lib() is not None:
        fn = _CppAREnvFn
    elif bk in ("auto", "metal") and x.device.type == "mps" and _get_metal_lib() is not None:
        fn = _MetalAREnvFn
    elif _get_cpp_lib() is not None:
        fn = _CppAREnvFn
    else:
        fn = _TorchAREnvFn
    return fn.apply(x2, aa, ar, iy, int(direction)).reshape(*lead, N)


def _safe_pow_hop(a: torch.Tensor, hop: float) -> torch.Tensor:
    return torch.where(a > 1e-7, torch.pow(torch.clamp(a, min=1e-7), hop), torch.zeros_like(a))


def frame_ar_env(
    x: torch.Tensor,
    a_att: float | torch.Tensor,
    a_rel: float | torch.Tensor,
    *,
    hop: int = 32,
    init_val: float | torch.Tensor = 0.0,
    direction: int = 1,
    pool: str = "avg",
    backend: str = "auto",
) -> torch.Tensor:
    """Compute a decimated frame-rate asymmetric AR envelope upsampled to input length."""
    if hop <= 1 or x.shape[-1] <= hop:
        return ar_env(x, a_att, a_rel, init_val=init_val, direction=direction, backend=backend)
    lead, N = x.shape[:-1], x.shape[-1]
    S = int(math.prod(lead)) if lead else 1
    sh = lead if lead else (1,)
    x2 = x.reshape(S, N)
    pad = (hop - (N % hop)) % hop
    xp = F.pad(x2, (0, pad), mode="replicate") if pad else x2
    nf = xp.shape[-1] // hop
    xv = xp.view(S, nf, hop)
    xf = (
        xv.amax(dim=-1)
        if pool == "max"
        else (xv.amin(dim=-1) if pool == "min" else xv.mean(dim=-1))
    )
    aa_f = _safe_pow_hop(_as_t(a_att, x.dtype, x.device).expand(sh).reshape(S), float(hop))
    ar_t = _as_t(a_rel, x.dtype, x.device)
    if ar_t.ndim == x.ndim and ar_t.shape[-1] == N:
        ar2 = ar_t.expand(*lead, N).reshape(S, N)
        arp = F.pad(ar2, (0, pad), mode="replicate") if pad else ar2
        ar_f = _safe_pow_hop(arp.view(S, nf, hop).mean(dim=-1), float(hop))
    else:
        ar_f = _safe_pow_hop(ar_t.expand(sh).reshape(S), float(hop))
    iy = _as_t(init_val, x.dtype, x.device).expand(sh).reshape(S)
    yf = ar_env(xf, aa_f, ar_f, init_val=iy, direction=direction, backend=backend)
    return (
        F.interpolate(yf.unsqueeze(1), size=N, mode="linear", align_corners=False)
        .squeeze(1)
        .reshape(*lead, N)
    )


def blelloch_affine_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute the O(log2 T) parallel affine scan ``y[t] = a[t] * y[t-1] + b[t]``."""
    T, ca, cb, step = b.shape[-1], a, b, 1
    while step < T:
        ah, bh = ca[..., step:], cb[..., step:]
        ca = torch.cat([ca[..., :step], ah * ca[..., :-step]], dim=-1)
        cb = torch.cat([cb[..., :step], ah * cb[..., :-step] + bh], dim=-1)
        step <<= 1
    return cb


def sym_onepole_scan(
    x: torch.Tensor, a: float | torch.Tensor, init_val: float | torch.Tensor = 0.0
) -> torch.Tensor:
    """Apply a symmetric 1-pole smoother ``y[t] = a*y[t-1] + (1-a)*x[t]`` via parallel scan."""
    at = _as_t(a, x.dtype, x.device)
    af = at.unsqueeze(-1).expand_as(x) if at.ndim < x.ndim else at.expand_as(x)
    b, iy = (1.0 - af) * x, _as_t(init_val, x.dtype, x.device)
    if (iy.ndim > 0) or (float(iy.item()) != 0.0):
        iy0 = iy.expand(x.shape[:-1]) if iy.ndim < x.ndim else iy[..., 0]
        b = torch.cat([b[..., :1] + af[..., :1] * iy0.unsqueeze(-1), b[..., 1:]], dim=-1)
    return blelloch_affine_scan(af, b)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve a target PyTorch device, falling back from unavailable MPS to CPU."""
    if device is not None:
        dev = torch.device(device)
        return (
            torch.device("cpu")
            if (dev.type == "mps" and not torch.backends.mps.is_available())
            else dev
        )
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


__all__ = [
    "ar_env",
    "blelloch_affine_scan",
    "frame_ar_env",
    "resolve_device",
    "sym_onepole_scan",
]
