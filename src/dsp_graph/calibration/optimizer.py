"""Pure-IR attribute promotion and two-stage E-series physical circuit calibrator."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from dsp_graph.backends import CompiledDspModule, compile_torch_module
from dsp_graph.calibration.circuits import snap_e_series
from dsp_graph.calibration.losses import MultiResMatchLoss
from dsp_graph.core.graph import DspGraph, DspNode
from dsp_graph.core.params import Param, Val, eval_static_val, is_static_val, p_param
from dsp_graph.passes.compose import freeze_graph_params

AttrSpec = tuple[float, float] | tuple[float, float, float]


@dataclass(frozen=True)
class CalibrationResult:
    """Result returned by :func:`calibrate_circuit`."""

    frozen_graph: DspGraph
    raw_values: dict[str, float]
    snapped_values: dict[str, float]
    fit_loss: float
    polish_loss: float
    e_series: str


def _extract_attr_float(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, Val) and is_static_val(val):
        return float(eval_static_val(val, 48000.0))
    raise ValueError(f"Attribute value is not static/numeric: {val!r}")


def _parse_spec_target(spec_key: str) -> tuple[str | None, str, str]:
    if "." not in spec_key:
        raise ValueError(f"Expected 'node.attr' or 'os/sub.attr', got {spec_key!r}")
    node_path, attr = spec_key.rsplit(".", 1)
    if "/" in node_path:
        os_id, sub_id = node_path.split("/", 1)
        return os_id, sub_id, attr
    return None, node_path, attr


def _replace_node_attr(
    node: DspNode, attr: str, new_val: Val, spec_key: str
) -> tuple[DspNode, float]:
    found = False
    old_f = 0.0
    new_attrs: list[tuple[str, Any]] = []
    for k, v in node.attrs:
        if k == attr:
            old_f = _extract_attr_float(v)
            new_attrs.append((k, new_val))
            found = True
        else:
            new_attrs.append((k, v))
    if not found:
        raise KeyError(f"Attribute {spec_key!r} not found on node {node.id!r}")
    return DspNode(node.id, node.op, node.inputs, tuple(new_attrs), node.outputs), old_f


def promote_attrs_to_params(
    graph: DspGraph,
    attr_specs: Mapping[str, AttrSpec],
) -> tuple[DspGraph, dict[str, str]]:
    """Promote constant node attrs (including inside ``Oversample``) to learnable ``Param``s."""
    cal_params: list[Param] = list(graph.params)
    key_map: dict[str, str] = {}
    nodes_list = list(graph.nodes)

    for i, (spec_key, bounds) in enumerate(attr_specs.items()):
        if len(bounds) == 2:
            lo, hi = float(bounds[0]), float(bounds[1])
            init_override: float | None = None
        elif len(bounds) == 3:
            lo, hi, init_override = float(bounds[0]), float(bounds[1]), float(bounds[2])
        else:
            raise ValueError(f"attr_specs[{spec_key!r}] must have len 2 or 3, got {bounds!r}")
        if lo >= hi:
            raise ValueError(f"attr_specs[{spec_key!r}] requires lo < hi, got ({lo}, {hi})")
        os_id, node_id, attr = _parse_spec_target(spec_key)
        cal_key = f"__cal_{i}"
        new_val = p_param(cal_key)

        matched = False
        old_val = 0.0
        for ni, node in enumerate(nodes_list):
            if os_id is None:
                if node.id == node_id:
                    nodes_list[ni], old_val = _replace_node_attr(node, attr, new_val, spec_key)
                    matched = True
                    break
            elif node.id == os_id:
                sub_new: list[DspNode] = []
                new_attrs: list[tuple[str, Any]] = []
                for k, v in node.attrs:
                    if k == "sub_nodes":
                        for sn in v:
                            if sn.id == node_id:
                                sn_upd, old_val = _replace_node_attr(sn, attr, new_val, spec_key)
                                sub_new.append(sn_upd)
                                matched = True
                            else:
                                sub_new.append(sn)
                        new_attrs.append((k, tuple(sub_new)))
                    else:
                        new_attrs.append((k, v))
                nodes_list[ni] = DspNode(
                    node.id, node.op, node.inputs, tuple(new_attrs), node.outputs
                )
                break
        if not matched:
            raise KeyError(f"Target node for {spec_key!r} not found in graph {graph.name!r}")

        init = old_val if init_override is None else init_override
        init = max(lo + 1e-12, min(hi - 1e-12, init))
        cal_params.append(
            Param(
                idx=len(cal_params) + 1,
                key=cal_key,
                label=spec_key,
                lo=lo,
                hi=hi,
                default=init,
                step=max((hi - lo) * 1e-4, 1e-12),
                learnable=True,
            )
        )
        key_map[spec_key] = cal_key

    promoted = DspGraph(
        name=graph.name,
        desc=graph.desc,
        js_path=graph.js_path,
        category=graph.category,
        params=tuple(cal_params),
        derived=graph.derived,
        nodes=tuple(nodes_list),
        output=graph.output,
        comments=graph.comments,
        u_eps=graph.u_eps,
    )
    return promoted, key_map


def _normalize_overrides(
    param_overrides: Mapping[str, float | Sequence[float] | torch.Tensor] | None,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor] | None, bool]:
    if not param_overrides:
        return None, False
    out: dict[str, torch.Tensor] = {}
    is_batched = False
    for k, raw in param_overrides.items():
        t = torch.as_tensor(raw, dtype=torch.float32, device=device)
        if t.ndim == 1 and t.shape[0] == batch_size and batch_size > 1:
            is_batched = True
        out[k] = t
    return out, is_batched


def _forward_with_overrides(
    mod: CompiledDspModule,
    x: torch.Tensor,
    ov: dict[str, torch.Tensor] | None,
    is_batched: bool,
    force_loop: bool,
) -> tuple[torch.Tensor, bool]:
    if ov is None or not is_batched:
        return mod(x, param_overrides=ov), force_loop
    if not force_loop:
        try:
            y_try = mod(x, param_overrides=ov)
            if y_try.shape == x.shape:
                return y_try, False
            force_loop = True
        except (RuntimeError, ValueError):
            force_loop = True
    bs = x.shape[0]
    ys: list[torch.Tensor] = []
    for i in range(bs):
        item_ov = {k: (v[i] if v.ndim == 1 else v) for k, v in ov.items()}
        ys.append(mod(x[i : i + 1], param_overrides=item_ov))
    return torch.cat(ys, dim=0), True


def _run_stage(
    mod: CompiledDspModule,
    x: torch.Tensor,
    y_target: torch.Tensor,
    ov: dict[str, torch.Tensor] | None,
    is_batched: bool,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    steps: int,
    lr: float,
    key_map: Mapping[str, str],
    active_specs: Sequence[str],
    fixed_overrides: Mapping[str, float],
) -> tuple[dict[str, float], float]:
    opt_params = [p for p in mod.parameters() if p.requires_grad]
    if steps <= 0 or not opt_params:
        with torch.no_grad():
            yh, _ = _forward_with_overrides(mod, x, ov, is_batched, False)
            lv = float(loss_fn(yh, y_target).item())
        vals = dict(fixed_overrides)
        with torch.no_grad():
            dec = mod.decode()
            for spec_k in active_specs:
                vals[spec_k] = float(dec[key_map[spec_k]].item())
        return vals, lv

    opt = torch.optim.Adam(opt_params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.08)
    force_loop = False
    best_loss = math.inf
    best_vals = dict(fixed_overrides)
    for _ in range(steps):
        opt.zero_grad()
        yh, force_loop = _forward_with_overrides(mod, x, ov, is_batched, force_loop)
        loss = loss_fn(yh, y_target)
        if not torch.isfinite(loss):
            break
        lv = float(loss.item())
        if lv < best_loss:
            best_loss = lv
            with torch.no_grad():
                dec = mod.decode()
                cur = dict(fixed_overrides)
                for spec_k in active_specs:
                    cur[spec_k] = float(dec[key_map[spec_k]].item())
                best_vals = cur
        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_params, 1.5)
        opt.step()
        sched.step()
    return best_vals, best_loss


def calibrate_circuit(
    graph: DspGraph,
    x: torch.Tensor,
    y_target: torch.Tensor,
    attr_specs: Mapping[str, AttrSpec],
    *,
    param_overrides: Mapping[str, float | Sequence[float] | torch.Tensor] | None = None,
    sr: int = 48000,
    rc_keys: Sequence[str] = (),
    e_series: str = "E24",
    steps: int = 200,
    polish_steps: int = 40,
    lr: float = 0.03,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    device: torch.device | str = "cpu",
) -> CalibrationResult:
    """Calibrate constant circuit attributes directly inside ``graph`` with E-series snapping."""
    dev = torch.device(device)
    x_dev = x.to(device=dev, dtype=torch.float32)
    y_dev = y_target.to(device=dev, dtype=torch.float32)
    if x_dev.ndim == 2:
        x_dev = x_dev.unsqueeze(0)
    if y_dev.ndim == 2:
        y_dev = y_dev.unsqueeze(0)
    if x_dev.shape[0] == 1 and y_dev.shape[0] > 1:
        x_dev = x_dev.expand(y_dev.shape[0], -1, -1).contiguous()

    ov, is_batched = _normalize_overrides(param_overrides, int(x_dev.shape[0]), dev)
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = (
        MultiResMatchLoss(sr=float(sr)).to(dev) if loss_fn is None else loss_fn
    )
    promoted, key_map = promote_attrs_to_params(graph, attr_specs)
    # Keep user-facing params out of optimization unless explicitly overridden.
    fixed_user = {p.key: float(p.default) for p in graph.params}

    mod1 = compile_torch_module(promoted, sr=sr, device=dev, fixed_params=fixed_user)
    raw_vals, fit_loss = _run_stage(
        mod1,
        x_dev,
        y_dev,
        ov,
        is_batched,
        criterion,
        steps,
        lr,
        key_map,
        list(attr_specs.keys()),
        {},
    )

    rc_set = set(rc_keys)
    snapped_vals = {
        k: (snap_e_series(v, e_series) if k in rc_set else float(v)) for k, v in raw_vals.items()
    }
    if polish_steps > 0 and rc_set and len(rc_set) < len(attr_specs):
        fixed_pol = dict(fixed_user)
        for rk in rc_set:
            if rk in key_map:
                fixed_pol[key_map[rk]] = snapped_vals[rk]
        cont_keys = [k for k in attr_specs if k not in rc_set]
        mod2 = compile_torch_module(promoted, sr=sr, device=dev, fixed_params=fixed_pol)
        # Initialize continuous params from Stage 1 solution.
        with torch.no_grad():
            mod2.set_param_values({key_map[k]: snapped_vals[k] for k in cont_keys})
        snapped_vals, polish_loss = _run_stage(
            mod2,
            x_dev,
            y_dev,
            ov,
            is_batched,
            criterion,
            polish_steps,
            lr * 0.5,
            key_map,
            cont_keys,
            {k: snapped_vals[k] for k in rc_set if k in snapped_vals},
        )
    else:
        polish_loss = fit_loss

    freeze_map = {key_map[k]: float(v) for k, v in snapped_vals.items()}
    frozen = freeze_graph_params(promoted, freeze_map, sr=float(sr))
    # Restore exact original user-facing param indices/metadata if any promoted params vanished.
    if not all(p.key in {fp.key for fp in graph.params} for p in frozen.params):
        raise RuntimeError("Internal calibration error: promoted parameter remained unfrozen")
    frozen = DspGraph(
        name=graph.name,
        desc=graph.desc,
        js_path=graph.js_path,
        category=graph.category,
        params=graph.params,
        derived=frozen.derived,
        nodes=frozen.nodes,
        output=frozen.output,
        comments=graph.comments,
        u_eps=graph.u_eps,
    )
    return CalibrationResult(
        frozen_graph=frozen,
        raw_values=raw_vals,
        snapped_values=snapped_vals,
        fit_loss=fit_loss,
        polish_loss=polish_loss,
        e_series=e_series,
    )
