"""Dual-backend lowering for `Val` scalar expression trees (PyTorch & EEL2)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from dsp_graph.core.params import Val
from dsp_graph.kernels.shapers import fast_tanh

_SCALAR_CACHE: dict[tuple[str, float], Any] = {}


def scalar_t(v: float, device: torch.device) -> torch.Tensor:
    """Return a float32 scalar tensor on `device` (cached on non-CPU devices)."""
    fv = float(v)
    if device.type == "cpu":
        return torch.tensor(fv, dtype=torch.float32, device=device)
    k = (str(device), fv)
    t = _SCALAR_CACHE.get(k)
    if t is None:
        t = torch.tensor(fv, dtype=torch.float32, device=device)
        if len(_SCALAR_CACHE) < 4096:
            _SCALAR_CACHE[k] = t
    return t


def fmt_num(x: float) -> str:
    """Format a finite float literal safely for EEL2 (parenthesizing negatives)."""
    if not math.isfinite(x):
        raise ValueError(f"Non-finite constant in JSFX emitter: {x}")
    if x == 0.0:
        return "0.0"
    ax = abs(x)
    if ax < 1e-6 or ax >= 1e6:
        m_str, e_str = f"{x:.10e}".split("e")
        m_clean = m_str.rstrip("0")
        if m_clean.endswith("."):
            m_clean += "0"
        exp_i = int(e_str)
        exp_s = f"({exp_i})" if exp_i < 0 else str(exp_i)
        return f"({m_clean} * (10.0 ^ {exp_s}))"
    elif abs(x - round(x)) <= 1e-9 and abs(round(x)) >= 1:
        s = f"{float(round(x)):.1f}"
    else:
        dec = min(10, max(1, 11 - math.floor(math.log10(ax)))) if ax >= 1.0 else 10
        s = f"{x:.{dec}f}".rstrip("0")
        if s.endswith("."):
            s += "0"
    return f"({s})" if x < 0.0 else s


def fmt_slider_val(v: float, step: float) -> str:
    """Format a slider default/bound literal matched to its `step` precision."""
    if step >= 1.0 and abs(v - round(v)) <= 1e-7:
        return f"{v:.1f}"
    dec = 0
    s = f"{step:.6f}".rstrip("0")
    if "." in s:
        dec = len(s.split(".", 1)[1])
    dec = max(1, min(4, dec))
    return f"{v:.{dec}f}"


def eval_val_torch(
    v: Any,
    params: Mapping[str, torch.Tensor],
    derived: Mapping[str, torch.Tensor],
    sr: float,
    device: torch.device,
) -> torch.Tensor:
    """Lower a `Val` expression tree to a differentiable PyTorch tensor."""
    if isinstance(v, (int, float)):
        return scalar_t(float(v), device)
    if not isinstance(v, Val):
        raise TypeError(f"Expected Val or number, got {type(v).__name__}: {v!r}")
    op = v.op
    if op == "const":
        return scalar_t(float(v.args[0]), device)
    if op == "param":
        return params[v.args[0]]
    if op == "ref":
        return derived[v.args[0]]
    if op == "neg":
        return -eval_val_torch(v.args[0], params, derived, sr, device)
    if op == "add":
        return eval_val_torch(v.args[0], params, derived, sr, device) + eval_val_torch(
            v.args[1], params, derived, sr, device
        )
    if op == "sub":
        return eval_val_torch(v.args[0], params, derived, sr, device) - eval_val_torch(
            v.args[1], params, derived, sr, device
        )
    if op == "mul":
        return eval_val_torch(v.args[0], params, derived, sr, device) * eval_val_torch(
            v.args[1], params, derived, sr, device
        )
    if op == "div":
        return eval_val_torch(v.args[0], params, derived, sr, device) / eval_val_torch(
            v.args[1], params, derived, sr, device
        )
    if op == "pow10":
        return torch.pow(10.0, eval_val_torch(v.args[0], params, derived, sr, device))
    if op == "clamp":
        x = eval_val_torch(v.args[0], params, derived, sr, device)
        lo = eval_val_torch(v.args[1], params, derived, sr, device)
        hi = eval_val_torch(v.args[2], params, derived, sr, device)
        return torch.minimum(torch.maximum(x, lo), hi)
    if op == "max":
        return torch.maximum(
            eval_val_torch(v.args[0], params, derived, sr, device),
            eval_val_torch(v.args[1], params, derived, sr, device),
        )
    if op == "min":
        return torch.minimum(
            eval_val_torch(v.args[0], params, derived, sr, device),
            eval_val_torch(v.args[1], params, derived, sr, device),
        )
    if op == "tau_alpha":
        ms = torch.clamp(eval_val_torch(v.args[0], params, derived, sr, device), min=0.05)
        hop = float(v.args[1])
        return torch.exp(-hop / (max(sr, 8000.0) * ms * 0.001))
    if op == "exp_dc":
        fc = torch.clamp(eval_val_torch(v.args[0], params, derived, sr, device), min=1.0)
        return torch.exp(-2.0 * math.pi * fc / max(sr, 8000.0))
    if op == "one_minus_inv":
        r = torch.clamp(eval_val_torch(v.args[0], params, derived, sr, device), min=1.0)
        return 1.0 - 1.0 / r
    if op == "fast_tanh":
        return fast_tanh(eval_val_torch(v.args[0], params, derived, sr, device))
    if op == "cond_lt":
        x = eval_val_torch(v.args[0], params, derived, sr, device)
        thr = eval_val_torch(v.args[1], params, derived, sr, device)
        tv = eval_val_torch(v.args[2], params, derived, sr, device)
        fv = eval_val_torch(v.args[3], params, derived, sr, device)
        return torch.where(x < thr, tv, fv)
    if op == "cond_ge":
        x = eval_val_torch(v.args[0], params, derived, sr, device)
        thr = eval_val_torch(v.args[1], params, derived, sr, device)
        tv = eval_val_torch(v.args[2], params, derived, sr, device)
        fv = eval_val_torch(v.args[3], params, derived, sr, device)
        return torch.where(x >= thr, tv, fv)
    if op == "select3":
        sel = eval_val_torch(v.args[0], params, derived, sr, device)
        v0 = eval_val_torch(v.args[1], params, derived, sr, device)
        v1 = eval_val_torch(v.args[2], params, derived, sr, device)
        v2 = eval_val_torch(v.args[3], params, derived, sr, device)
        return torch.where(sel < 0.5, v0, torch.where(sel < 1.5, v1, v2))
    if op == "cond_gt":
        x = eval_val_torch(v.args[0], params, derived, sr, device)
        thr = eval_val_torch(v.args[1], params, derived, sr, device)
        tv = eval_val_torch(v.args[2], params, derived, sr, device)
        fv = eval_val_torch(v.args[3], params, derived, sr, device)
        return torch.where(x > thr, tv, fv)
    if op == "abs":
        return torch.abs(eval_val_torch(v.args[0], params, derived, sr, device))
    if op == "sqrt":
        return torch.sqrt(
            torch.clamp(eval_val_torch(v.args[0], params, derived, sr, device), min=0.0)
        )
    if op == "pow":
        return torch.pow(
            torch.clamp(eval_val_torch(v.args[0], params, derived, sr, device), min=1e-12),
            eval_val_torch(v.args[1], params, derived, sr, device),
        )
    if op == "smoothstep":
        u = torch.clamp(eval_val_torch(v.args[0], params, derived, sr, device), 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)
    raise ValueError(f"Unsupported Val op in torch_backend: {op!r}")


def val_to_eel(v: Any, param_sliders: Mapping[str, int]) -> str:
    """Lower a `Val` expression tree to an EEL2 scalar expression string."""
    if isinstance(v, (int, float)):
        return fmt_num(float(v))
    if not isinstance(v, Val):
        raise TypeError(f"Expected Val or number, got {type(v).__name__}: {v!r}")
    op = v.op
    if op == "const":
        return fmt_num(float(v.args[0]))
    if op == "param":
        key = v.args[0]
        return f"p_{key}"
    if op == "ref":
        return f"d_{v.args[0]}"
    if op == "neg":
        return f"(-{val_to_eel(v.args[0], param_sliders)})"
    if op == "add":
        return f"({val_to_eel(v.args[0], param_sliders)} + {val_to_eel(v.args[1], param_sliders)})"
    if op == "sub":
        return f"({val_to_eel(v.args[0], param_sliders)} - {val_to_eel(v.args[1], param_sliders)})"
    if op == "mul":
        return f"({val_to_eel(v.args[0], param_sliders)} * {val_to_eel(v.args[1], param_sliders)})"
    if op == "div":
        return f"({val_to_eel(v.args[0], param_sliders)} / {val_to_eel(v.args[1], param_sliders)})"
    if op == "pow10":
        return f"(10.0 ^ {val_to_eel(v.args[0], param_sliders)})"
    if op == "clamp":
        x, lo, hi = (val_to_eel(a, param_sliders) for a in v.args)
        return f"max({lo}, min({hi}, {x}))"
    if op == "max":
        return (
            f"max({val_to_eel(v.args[0], param_sliders)}, {val_to_eel(v.args[1], param_sliders)})"
        )
    if op == "min":
        return (
            f"min({val_to_eel(v.args[0], param_sliders)}, {val_to_eel(v.args[1], param_sliders)})"
        )
    if op == "tau_alpha":
        ms = val_to_eel(v.args[0], param_sliders)
        hop = fmt_num(float(v.args[1]))
        return f"exp(-{hop} / (sr_s * max(0.05, {ms}) * 0.001))"
    if op == "exp_dc":
        fc = val_to_eel(v.args[0], param_sliders)
        return f"exp(-2.0 * $pi * max(1.0, {fc}) / sr_s)"
    if op == "one_minus_inv":
        r = val_to_eel(v.args[0], param_sliders)
        return f"(1.0 - 1.0 / max(1.0, {r}))"
    if op == "fast_tanh":
        return f"fast_tanh({val_to_eel(v.args[0], param_sliders)})"
    if op == "cond_lt":
        x, thr, tv, fv = (val_to_eel(a, param_sliders) for a in v.args)
        return f"(({x} < {thr}) ? {tv} : {fv})"
    if op == "cond_ge":
        x, thr, tv, fv = (val_to_eel(a, param_sliders) for a in v.args)
        return f"(({x} >= {thr}) ? {tv} : {fv})"
    if op == "select3":
        sel, v0, v1, v2 = (val_to_eel(a, param_sliders) for a in v.args)
        return f"(({sel} < 0.5) ? {v0} : (({sel} < 1.5) ? {v1} : {v2}))"
    if op == "cond_gt":
        x, thr, tv, fv = (val_to_eel(a, param_sliders) for a in v.args)
        return f"(({x} > {thr}) ? {tv} : {fv})"
    if op == "abs":
        return f"abs({val_to_eel(v.args[0], param_sliders)})"
    if op == "sqrt":
        return f"sqrt(max(0.0, {val_to_eel(v.args[0], param_sliders)}))"
    if op == "pow":
        return f"(max(0.0, {val_to_eel(v.args[0], param_sliders)}) ^ {val_to_eel(v.args[1], param_sliders)})"
    if op == "smoothstep":
        return f"fast_smoothstep({val_to_eel(v.args[0], param_sliders)})"
    raise ValueError(f"Unsupported Val op in JSFX emitter: {op!r}")
