"""Core parameter specifications and scalar expression AST (`Val`)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Param:
    """One 1-indexed JSFX slider + bounded PyTorch optimization rail."""

    idx: int
    key: str
    label: str
    lo: float
    hi: float
    default: float
    step: float = 0.1
    unit_scale: float = 1.0
    # Optional PyTorch-only interior init (e.g. JSFX default=-6 bypass, PyTorch init=-18 live grad)
    torch_init: float | None = None
    # Optional PyTorch-only tightened rail bounds (must sit inside [lo, hi])
    torch_lo: float | None = None
    torch_hi: float | None = None
    learnable: bool = True
    # Optional JSFX enum labels rendered as {A,B,...} after slider step
    enum_labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if int(self.idx) < 1:
            raise ValueError(f"Param idx must be >= 1, got {self.idx}")
        if not self.key.isidentifier():
            raise ValueError(f"Param key must be a valid Python identifier, got {self.key!r}")
        if float(self.lo) > float(self.hi):
            raise ValueError(f"Param {self.key}: lo={self.lo} > hi={self.hi}")
        if not (float(self.lo) - 1e-6 <= float(self.default) <= float(self.hi) + 1e-6):
            raise ValueError(f"Param {self.key}: default={self.default} outside [{self.lo}, {self.hi}]")
        if self.torch_lo is not None and float(self.torch_lo) < float(self.lo) - 1e-6:
            raise ValueError(f"Param {self.key}: torch_lo={self.torch_lo} < lo={self.lo}")
        if self.torch_hi is not None and float(self.torch_hi) > float(self.hi) + 1e-6:
            raise ValueError(f"Param {self.key}: torch_hi={self.torch_hi} > hi={self.hi}")

    def to_slider_spec(self) -> Any:
        from dsp_graph._core_helpers.dsp_plugin_spec import SliderSpec

        return SliderSpec(
            idx=int(self.idx),
            name=self.label,
            min_val=float(self.lo),
            max_val=float(self.hi),
            default=float(self.default),
            key=self.key,
        )

    def to_rail(self) -> tuple[str, float, float, float]:
        r_lo = float(self.lo if self.torch_lo is None else self.torch_lo)
        r_hi = float(self.hi if self.torch_hi is None else self.torch_hi)
        r_init = float(self.default if self.torch_init is None else self.torch_init)
        return (self.key, r_lo, r_hi, r_init)


@dataclass(frozen=True)
class Val:
    """Immutable scalar expression tree compiling cleanly to both PyTorch tensors and EEL2."""

    op: str
    args: tuple[Any, ...] = ()

    def __add__(self, other: Val | float | int) -> Val:
        return Val("add", (self, _as_val(other)))

    def __radd__(self, other: Val | float | int) -> Val:
        return Val("add", (_as_val(other), self))

    def __sub__(self, other: Val | float | int) -> Val:
        return Val("sub", (self, _as_val(other)))

    def __rsub__(self, other: Val | float | int) -> Val:
        return Val("sub", (_as_val(other), self))

    def __mul__(self, other: Val | float | int) -> Val:
        return Val("mul", (self, _as_val(other)))

    def __rmul__(self, other: Val | float | int) -> Val:
        return Val("mul", (_as_val(other), self))

    def __truediv__(self, other: Val | float | int) -> Val:
        return Val("div", (self, _as_val(other)))

    def __rtruediv__(self, other: Val | float | int) -> Val:
        return Val("div", (_as_val(other), self))

    def __neg__(self) -> Val:
        return Val("neg", (self,))


def _as_val(x: Any) -> Val:
    if isinstance(x, Val):
        return x
    if isinstance(x, Param):
        return Val("param", (x.key,))
    if isinstance(x, (int, float)):
        return Val("const", (float(x),))
    raise TypeError(f"Expected Val, Param, or number, got {type(x).__name__}: {x!r}")


def p_const(v: float) -> Val:
    return Val("const", (float(v),))


def p_param(key: str) -> Val:
    return Val("param", (str(key),))


def p_ref(key: str) -> Val:
    """Reference a named derived expression defined on the graph."""
    return Val("ref", (str(key),))


def p_db_to_lin(db: Val | float) -> Val:
    return Val("pow10", (_as_val(db) * (1.0 / 20.0),))


def p_tau_alpha(ms: Val | float, hop: int = 1) -> Val:
    return Val("tau_alpha", (_as_val(ms), float(hop)))


def p_exp_dc(fc_hz: Val | float) -> Val:
    return Val("exp_dc", (_as_val(fc_hz),))


def p_one_minus_inv(ratio: Val | float) -> Val:
    return Val("one_minus_inv", (_as_val(ratio),))


def p_clamp(x: Val | float, lo: Val | float, hi: Val | float) -> Val:
    return Val("clamp", (_as_val(x), _as_val(lo), _as_val(hi)))


def p_max(a: Val | float, b: Val | float) -> Val:
    return Val("max", (_as_val(a), _as_val(b)))


def p_min(a: Val | float, b: Val | float) -> Val:
    return Val("min", (_as_val(a), _as_val(b)))


def p_fast_tanh(x: Val | float) -> Val:
    return Val("fast_tanh", (_as_val(x),))


def p_cond_lt(x: Val | float, thr: Val | float, t_val: Val | float, f_val: Val | float) -> Val:
    """Return `t_val` if `x < thr` else `f_val`."""
    return Val("cond_lt", (_as_val(x), _as_val(thr), _as_val(t_val), _as_val(f_val)))


def p_cond_ge(x: Val | float, thr: Val | float, t_val: Val | float, f_val: Val | float) -> Val:
    """Return `t_val` if `x >= thr` else `f_val`."""
    return Val("cond_ge", (_as_val(x), _as_val(thr), _as_val(t_val), _as_val(f_val)))


def p_select3(sel: Val | float, v0: Val | float, v1: Val | float, v2: Val | float) -> Val:
    """Return `v0` if `sel < 0.5`, `v1` if `sel < 1.5`, else `v2`."""
    return Val("select3", (_as_val(sel), _as_val(v0), _as_val(v1), _as_val(v2)))


def p_cond_gt(x: Val | float, thr: Val | float, t_val: Val | float, f_val: Val | float) -> Val:
    """Return `t_val` if `x > thr` else `f_val`."""
    return Val("cond_gt", (_as_val(x), _as_val(thr), _as_val(t_val), _as_val(f_val)))


def p_abs(x: Val | float) -> Val:
    return Val("abs", (_as_val(x),))


def p_sqrt(x: Val | float) -> Val:
    return Val("sqrt", (_as_val(x),))


def p_pow(base: Val | float, exp: Val | float) -> Val:
    return Val("pow", (_as_val(base), _as_val(exp)))


def p_smoothstep(x: Val | float) -> Val:
    return Val("smoothstep", (_as_val(x),))


def is_static_val(v: Any) -> bool:
    """Return True if expression is a pure compile-time constant (no param references)."""
    if isinstance(v, (int, float)):
        return True
    if not isinstance(v, Val):
        return False
    if v.op == "const":
        return True
    if v.op in ("param", "ref"):
        return False
    return all(is_static_val(a) for a in v.args)


def eval_static_val(v: Any, sr: float = 44100.0) -> float:
    """Evaluate a constant `Val` expression in float64."""
    if isinstance(v, (int, float)):
        return float(v)
    if not isinstance(v, Val):
        raise TypeError(f"Expected Val or number, got {type(v).__name__}: {v!r}")
    op = v.op
    if op == "const":
        return float(v.args[0])
    if op == "neg":
        return -eval_static_val(v.args[0], sr)
    if op == "add":
        return eval_static_val(v.args[0], sr) + eval_static_val(v.args[1], sr)
    if op == "sub":
        return eval_static_val(v.args[0], sr) - eval_static_val(v.args[1], sr)
    if op == "mul":
        return eval_static_val(v.args[0], sr) * eval_static_val(v.args[1], sr)
    if op == "div":
        return eval_static_val(v.args[0], sr) / eval_static_val(v.args[1], sr)
    if op == "pow10":
        return float(10.0 ** eval_static_val(v.args[0], sr))
    if op == "clamp":
        x, lo, hi = (eval_static_val(a, sr) for a in v.args)
        return max(lo, min(hi, x))
    if op == "max":
        return max(eval_static_val(v.args[0], sr), eval_static_val(v.args[1], sr))
    if op == "min":
        return min(eval_static_val(v.args[0], sr), eval_static_val(v.args[1], sr))
    if op == "tau_alpha":
        ms = max(0.05, eval_static_val(v.args[0], sr))
        hop = float(v.args[1])
        return math.exp(-hop / (max(sr, 8000.0) * ms * 0.001))
    if op == "exp_dc":
        fc = max(1.0, eval_static_val(v.args[0], sr))
        return math.exp(-2.0 * math.pi * fc / max(sr, 8000.0))
    if op == "one_minus_inv":
        r = max(1.0, eval_static_val(v.args[0], sr))
        return 1.0 - 1.0 / r
    if op == "fast_tanh":
        x = max(-3.0, min(3.0, eval_static_val(v.args[0], sr)))
        x2 = x * x
        return x * (27.0 + x2) / (27.0 + 9.0 * x2)
    if op == "cond_lt":
        x, thr, tv, fv = (eval_static_val(a, sr) for a in v.args)
        return tv if x < thr else fv
    if op == "cond_ge":
        x, thr, tv, fv = (eval_static_val(a, sr) for a in v.args)
        return tv if x >= thr else fv
    if op == "select3":
        sel, v0, v1, v2 = (eval_static_val(a, sr) for a in v.args)
        return v0 if sel < 0.5 else (v1 if sel < 1.5 else v2)
    if op == "cond_gt":
        x, thr, tv, fv = (eval_static_val(a, sr) for a in v.args)
        return tv if x > thr else fv
    if op == "abs":
        return abs(eval_static_val(v.args[0], sr))
    if op == "sqrt":
        return math.sqrt(max(0.0, eval_static_val(v.args[0], sr)))
    if op == "pow":
        return float(max(0.0, eval_static_val(v.args[0], sr)) ** eval_static_val(v.args[1], sr))
    if op == "smoothstep":
        u = max(0.0, min(1.0, eval_static_val(v.args[0], sr)))
        return u * u * (3.0 - 2.0 * u)
    raise ValueError(f"Unsupported static Val op: {op!r}")
