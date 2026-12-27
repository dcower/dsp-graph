"""Multi-stage `DspGraph` chain composer (`compose_graphs`) and parameter freezing (`freeze_graph_params`).

Enables compiling an entire multi-plugin signal chain (e.g., overdrive -> amp -> cab -> delay)
into a single fused `DspGraph` and single dual-backend artifact (PyTorch module + REAPER JSFX),
automatically unlocking cross-stage oversample merging, biquad cascading, and static FIR folding.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dsp_graph.core.graph import DspGraph, DspNode, Signal
from dsp_graph.core.params import (
    Param,
    Val,
    eval_static_val,
    is_static_val,
    p_const,
    p_param,
    p_ref,
)
from dsp_graph.passes.graph_opt import optimize_graph

StageSpec = DspGraph | tuple[str, DspGraph] | tuple[str, DspGraph, Mapping[str, float]]


def _rewrite_val(
    v: Any,
    param_map: Mapping[str, Val],
    ref_map: Mapping[str, Val],
) -> Any:
    if isinstance(v, Val):
        if v.op == "param":
            return param_map.get(str(v.args[0]), v)
        if v.op == "ref":
            return ref_map.get(str(v.args[0]), v)
        new_args = tuple(_rewrite_val(a, param_map, ref_map) for a in v.args)
        return Val(v.op, new_args)
    if isinstance(v, tuple):
        return tuple(_rewrite_val(x, param_map, ref_map) for x in v)
    return v


def _rewrite_node_attrs(
    attrs: tuple[tuple[str, Any], ...],
    param_map: Mapping[str, Val],
    ref_map: Mapping[str, Val],
) -> tuple[tuple[str, Any], ...]:
    out: list[tuple[str, Any]] = []
    for k, v in attrs:
        if k == "sub_nodes":
            sn_new = tuple(
                DspNode(
                    sn.id,
                    sn.op,
                    sn.inputs,
                    _rewrite_node_attrs(sn.attrs, param_map, ref_map),
                    sn.outputs,
                )
                for sn in v
            )
            out.append((k, sn_new))
        else:
            out.append((k, _rewrite_val(v, param_map, ref_map)))
    return tuple(out)


def freeze_graph_params(
    graph: DspGraph,
    overrides: Mapping[str, float] | None = None,
    *,
    freeze_all: bool = False,
    sr: float = 48000.0,
) -> DspGraph:
    """Substitute frozen `Param`s with constants and fold any newly static `derived` expressions."""
    ov = dict(overrides or {})
    param_sub: dict[str, Val] = {}
    kept_params: list[Param] = []
    for p in graph.params:
        if freeze_all or p.key in ov:
            val = float(ov.get(p.key, p.default))
            val = max(float(p.lo), min(float(p.hi), val))
            param_sub[p.key] = p_const(val)
        else:
            kept_params.append(
                Param(
                    idx=len(kept_params) + 1,
                    key=p.key,
                    label=p.label,
                    lo=p.lo,
                    hi=p.hi,
                    default=p.default,
                    step=p.step,
                    unit_scale=p.unit_scale,
                    torch_init=p.torch_init,
                    torch_lo=p.torch_lo,
                    torch_hi=p.torch_hi,
                    learnable=p.learnable,
                    enum_labels=p.enum_labels,
                )
            )

    ref_sub: dict[str, Val] = {}
    kept_derived: list[tuple[str, Val]] = []
    for dk, expr in graph.derived:
        rew = _rewrite_val(expr, param_sub, ref_sub)
        if isinstance(rew, Val) and is_static_val(rew):
            ref_sub[dk] = p_const(eval_static_val(rew, sr))
        else:
            kept_derived.append((dk, rew))

    new_nodes = tuple(
        DspNode(n.id, n.op, n.inputs, _rewrite_node_attrs(n.attrs, param_sub, ref_sub), n.outputs)
        for n in graph.nodes
    )
    return DspGraph(
        name=graph.name,
        desc=graph.desc,
        js_path=graph.js_path,
        category=graph.category,
        params=tuple(kept_params),
        derived=tuple(kept_derived),
        nodes=new_nodes,
        output=graph.output,
        bypass_cond=() if (freeze_all or ov) else graph.bypass_cond,
        pdc_samples=graph.pdc_samples,
        has_sidechain=graph.has_sidechain,
        u_eps=graph.u_eps,
        comments=graph.comments,
        extra_meta=graph.extra_meta,
    )


def _normalize_stage(idx: int, item: StageSpec) -> tuple[str, DspGraph, Mapping[str, float] | None]:
    if isinstance(item, DspGraph):
        return f"s{idx}", item, None
    if len(item) == 2:
        return str(item[0]), item[1], None
    return str(item[0]), item[1], item[2]


def compose_graphs(
    stages: Sequence[StageSpec],
    *,
    name: str,
    desc: str | None = None,
    js_path: str | None = None,
    category: str = "track",
    freeze_overrides: bool = True,
    freeze_all: bool = False,
    optimize: bool = True,
    sr: float = 48000.0,
) -> DspGraph:
    """Compose a serial chain of `DspGraph`s into a single namespaced, optionally fused `DspGraph`."""
    if not stages:
        raise ValueError("compose_graphs requires at least one stage")

    all_params: list[Param] = []
    all_derived: list[tuple[str, Val]] = []
    all_nodes: list[DspNode] = []
    prev_out: Signal | None = None
    has_sc = False
    comments: list[str] = []

    for idx, raw_stage in enumerate(stages):
        prefix, g_stage, ov = _normalize_stage(idx, raw_stage)
        if not prefix.isidentifier():
            raise ValueError(f"Stage prefix must be a valid identifier, got {prefix!r}")
        if g_stage.has_sidechain:
            has_sc = True

        if freeze_all or (freeze_overrides and ov):
            g_stage = freeze_graph_params(g_stage, ov, freeze_all=freeze_all, sr=sr)
        elif ov:
            # Update defaults without freezing
            updated_p = tuple(
                Param(
                    idx=p.idx,
                    key=p.key,
                    label=p.label,
                    lo=p.lo,
                    hi=p.hi,
                    default=max(p.lo, min(p.hi, float(ov.get(p.key, p.default)))),
                    step=p.step,
                    unit_scale=p.unit_scale,
                    torch_init=p.torch_init,
                    torch_lo=p.torch_lo,
                    torch_hi=p.torch_hi,
                    learnable=p.learnable,
                    enum_labels=p.enum_labels,
                )
                for p in g_stage.params
            )
            g_stage = DspGraph(
                name=g_stage.name,
                desc=g_stage.desc,
                js_path=g_stage.js_path,
                category=g_stage.category,
                params=updated_p,
                derived=g_stage.derived,
                nodes=g_stage.nodes,
                output=g_stage.output,
                bypass_cond=g_stage.bypass_cond,
                pdc_samples=g_stage.pdc_samples,
                has_sidechain=g_stage.has_sidechain,
                u_eps=g_stage.u_eps,
                comments=g_stage.comments,
                extra_meta=g_stage.extra_meta,
            )

        p_rename: dict[str, Val] = {}
        for p in g_stage.params:
            nk = f"{prefix}_{p.key}"
            p_rename[p.key] = p_param(nk)
            all_params.append(
                Param(
                    idx=len(all_params) + 1,
                    key=nk,
                    label=f"{prefix}: {p.label}",
                    lo=p.lo,
                    hi=p.hi,
                    default=p.default,
                    step=p.step,
                    unit_scale=p.unit_scale,
                    torch_init=p.torch_init,
                    torch_lo=p.torch_lo,
                    torch_hi=p.torch_hi,
                    learnable=p.learnable,
                    enum_labels=p.enum_labels,
                )
            )

        d_rename: dict[str, Val] = {}
        for dk, expr in g_stage.derived:
            ndk = f"{prefix}_{dk}"
            all_derived.append((ndk, _rewrite_val(expr, p_rename, d_rename)))
            d_rename[dk] = p_ref(ndk)

        pdc_off = 0 if prev_out is None else prev_out.pdc
        sig_map: dict[tuple[str, int], Signal] = {}
        for n in g_stage.nodes:
            if n.op == "Input":
                if prev_out is None:
                    in_sig = Signal("in", 0, n.outputs[0].channels, 0, "in")
                    all_nodes.append(DspNode("in", "Input", (), n.attrs, (in_sig,)))
                    sig_map[(n.id, 0)] = in_sig
                else:
                    sig_map[(n.id, 0)] = prev_out
                continue
            nid2 = f"{prefix}_{n.id}"
            n_in = tuple(sig_map[(s.node_id, s.port)] for s in n.inputs)
            n_out = tuple(
                Signal(nid2, s.port, s.channels, s.pdc + pdc_off, s.name) for s in n.outputs
            )
            for s_old, s_new in zip(n.outputs, n_out, strict=True):
                sig_map[(s_old.node_id, s_old.port)] = s_new
            n_attrs = _rewrite_node_attrs(n.attrs, p_rename, d_rename)
            all_nodes.append(DspNode(nid2, n.op, n_in, n_attrs, n_out))

        prev_out = sig_map[(g_stage.output.node_id, g_stage.output.port)]
        comments.append(f"Stage {idx} ({prefix}): {g_stage.name}")

    if prev_out is None:
        raise ValueError("compose_graphs produced no output signal")
    composed = DspGraph(
        name=name,
        desc=desc or f"Composed DSP Graph ({name})",
        js_path=js_path or f"alchemist_gen/{name}",
        category=category,
        params=tuple(all_params),
        derived=tuple(all_derived),
        nodes=tuple(all_nodes),
        output=prev_out,
        bypass_cond=(),
        pdc_samples=prev_out.pdc,
        has_sidechain=has_sc,
        comments=tuple(comments),
    )
    return optimize_graph(composed, sr=sr) if optimize else composed


def _inline_branch(
    prefix: str,
    sub_g: DspGraph,
    in_sig: Signal,
    init_p: Mapping[str, float] | None,
    params_out: list[Param],
    derived_out: list[tuple[str, Val]],
    nodes_out: list[DspNode],
) -> tuple[Signal, dict[str, float]]:
    """Inline `sub_g` under `prefix_`, wiring its `Input` node to `in_sig`."""
    p_rename: dict[str, Val] = {}
    renamed_init: dict[str, float] = {}
    ip = init_p or {}
    for p in sub_g.params:
        nk = f"{prefix}_{p.key}"
        val = max(float(p.lo), min(float(p.hi), float(ip.get(p.key, p.default))))
        params_out.append(
            Param(
                idx=len(params_out) + 1,
                key=nk,
                label=f"{prefix}: {p.label}",
                lo=p.lo,
                hi=p.hi,
                default=val,
                step=p.step,
                unit_scale=p.unit_scale,
                torch_init=p.torch_init,
                torch_lo=p.torch_lo,
                torch_hi=p.torch_hi,
                learnable=p.learnable,
                enum_labels=p.enum_labels,
            )
        )
        p_rename[p.key] = p_param(nk)
        renamed_init[nk] = val

    d_rename: dict[str, Val] = {}
    for dk, expr in sub_g.derived:
        ndk = f"{prefix}_{dk}"
        derived_out.append((ndk, _rewrite_val(expr, p_rename, d_rename)))
        d_rename[dk] = p_ref(ndk)

    sig_map: dict[tuple[str, int], Signal] = {}
    for n in sub_g.nodes:
        if n.op == "Input":
            sig_map[(n.id, 0)] = in_sig
            continue
        nid2 = f"{prefix}_{n.id}"
        n_in = tuple(sig_map[(s.node_id, s.port)] for s in n.inputs)
        n_out = tuple(
            Signal(nid2, s.port, s.channels, s.pdc + in_sig.pdc, s.name) for s in n.outputs
        )
        for s_old, s_new in zip(n.outputs, n_out, strict=True):
            sig_map[(s_old.node_id, s_old.port)] = s_new
        n_attrs = _rewrite_node_attrs(n.attrs, p_rename, d_rename)
        nodes_out.append(DspNode(nid2, n.op, n_in, n_attrs, n_out))

    return sig_map[(sub_g.output.node_id, sub_g.output.port)], renamed_init


def compose_parallel(
    branch_a: DspGraph | None,
    branch_b: DspGraph | None,
    *,
    name: str,
    desc: str | None = None,
    js_path: str | None = None,
    category: str = "track",
    xfade_default: float = 50.0,
    level_a_db: float = 0.0,
    level_b_db: float = 0.0,
    init_a: Mapping[str, float] | None = None,
    init_b: Mapping[str, float] | None = None,
    prefix_a: str = "ra",
    prefix_b: str = "rb",
    optimize: bool = False,
    sr: float = 48000.0,
) -> tuple[DspGraph, dict[str, float]]:
    """Compose two stereo branches in parallel using `ParallelSum` and a learnable `xfade` mix.

    Either `branch_a` or `branch_b` may be `None` to act as a direct pass-through wire
    (useful for parallel dry/wet compression, bi-amp clean/dirty splits, or dual-amp blends).
    """
    if branch_a is None and branch_b is None:
        raise ValueError("compose_parallel requires at least one non-None branch")
    if not prefix_a.isidentifier() or not prefix_b.isidentifier() or prefix_a == prefix_b:
        raise ValueError(f"Invalid branch prefixes: {prefix_a!r}, {prefix_b!r}")

    in_sig = Signal("in", 0, "stereo", 0, "in")
    all_params: list[Param] = []
    all_derived: list[tuple[str, Val]] = []
    all_nodes: list[DspNode] = [DspNode("in", "Input", (), (("channels", "stereo"),), (in_sig,))]
    init_all: dict[str, float] = {}

    if branch_a is not None:
        out_a, ia = _inline_branch(
            prefix_a, branch_a, in_sig, init_a, all_params, all_derived, all_nodes
        )
        init_all.update(ia)
    else:
        out_a = in_sig

    if branch_b is not None:
        out_b, ib = _inline_branch(
            prefix_b, branch_b, in_sig, init_b, all_params, all_derived, all_nodes
        )
        init_all.update(ib)
    else:
        out_b = in_sig

    xf0 = max(0.0, min(100.0, float(xfade_default)))
    all_params.append(
        Param(
            idx=len(all_params) + 1,
            key="xfade",
            label="Rail Mix (%)",
            lo=0.0,
            hi=100.0,
            default=xf0,
            step=0.1,
        )
    )
    init_all["xfade"] = xf0
    xf_p = p_param("xfade")
    ga_base = 10.0 ** (float(level_a_db) / 20.0)
    gb_base = 10.0 ** (float(level_b_db) / 20.0)
    w_a = (p_const(1.0) - xf_p * p_const(0.01)) * p_const(ga_base)
    w_b = (xf_p * p_const(0.01)) * p_const(gb_base)
    out_sig = Signal("mix", 0, "stereo", max(out_a.pdc, out_b.pdc), "mix")
    all_nodes.append(
        DspNode("mix", "ParallelSum", (out_a, out_b), (("weights", (w_a, w_b)),), (out_sig,))
    )

    has_sc = bool(
        (branch_a is not None and branch_a.has_sidechain)
        or (branch_b is not None and branch_b.has_sidechain)
    )
    par_graph = DspGraph(
        name=name,
        desc=desc or f"Parallel dual-branch DSP Graph ({name})",
        js_path=js_path or f"alchemist_gen/{name}",
        category=category,
        params=tuple(all_params),
        derived=tuple(all_derived),
        nodes=tuple(all_nodes),
        output=out_sig,
        bypass_cond=(),
        pdc_samples=out_sig.pdc,
        has_sidechain=has_sc,
        comments=(
            f"Branch A ({prefix_a}): {branch_a.name if branch_a is not None else 'pass-through'}",
            f"Branch B ({prefix_b}): {branch_b.name if branch_b is not None else 'pass-through'}",
        ),
    )
    if optimize:
        par_graph = optimize_graph(par_graph, sr=sr)
    return par_graph, init_all
