"""Pure IR-to-IR optimization passes (`optimize_graph`) for standalone plugins & composed chains.

Implements four exact, zero-quality-loss passes usable by both PyTorch and JSFX backends:
1. `fuse_gains`: elides static unity gains and merges adjacent scalar `Gain` cascades.
2. `fuse_biquads`: algebraically merges adjacent 1st-order `AnalogBiquad` cascades into a single
   2nd-order `AnalogBiquad` (top-level and inside `Oversample` subgraphs — bit-exact under bilinear).
3. `fuse_oversample`: merges adjacent fixed-factor `Oversample` blocks (including intervening
   single-consumer `Gain` / `AnalogBiquad` stages) into one shared oversampled region, eliminating
   redundant HIIR polyphase transitions and reducing PDC.
4. `fold_fir`: folds adjacent static `Gain` / `SVF` / `AnalogBiquad` / `ToneStack` filters into a
   dual-mono `FirConv` impulse response whenever residual tail energy is `< -100 dB` (lossless).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from dsp_graph.core.graph import DspGraph, DspNode, Signal
from dsp_graph.core.params import Val, _as_val, eval_static_val, is_static_val, p_const
from dsp_graph.passes.fir_fold import fold_static_lti_into_fir, lower_long_lti_to_fir

_ABQ_KEYS = ("bs2", "bs1", "bs0", "as2", "as1", "as0")


@dataclass(frozen=True)
class GraphOptStats:
    """Counts of optimizations applied by `optimize_graph_with_stats`."""

    gains_elided: int = 0
    gains_fused: int = 0
    biquads_fused: int = 0
    oversamples_fused: int = 0
    lti_folded_into_fir: int = 0
    lti_chains_lowered_to_fir: int = 0


def _fold_val(v: Any, sr: float = 48000.0) -> Val:
    val = _as_val(v)
    if is_static_val(val):
        return p_const(eval_static_val(val, sr))
    return val


def _is_zero_val(v: Any) -> bool:
    val = _as_val(v)
    return is_static_val(val) and abs(eval_static_val(val, 48000.0)) < 1e-24


def _is_one_val(v: Any) -> bool:
    val = _as_val(v)
    return is_static_val(val) and abs(eval_static_val(val, 48000.0) - 1.0) < 1e-12


def _mul_val(a: Any, b: Any, sr: float = 48000.0) -> Val:
    va, vb = _fold_val(a, sr), _fold_val(b, sr)
    if _is_zero_val(va) or _is_zero_val(vb):
        return p_const(0.0)
    if _is_one_val(va):
        return vb
    if _is_one_val(vb):
        return va
    return _fold_val(va * vb, sr)


def _add_val(a: Any, b: Any, sr: float = 48000.0) -> Val:
    va, vb = _fold_val(a, sr), _fold_val(b, sr)
    if _is_zero_val(va):
        return vb
    if _is_zero_val(vb):
        return va
    return _fold_val(va + vb, sr)


def _rewire_signal(sig: Signal, repl: dict[tuple[str, int], Signal]) -> Signal:
    seen: set[tuple[str, int]] = set()
    cur = sig
    while (cur.node_id, cur.port) in repl:
        key = (cur.node_id, cur.port)
        if key in seen:
            break
        seen.add(key)
        cur = repl[key]
    return cur


def _consumer_counts(nodes: Sequence[DspNode], output: Signal) -> dict[tuple[str, int], int]:
    cc: dict[tuple[str, int], int] = {}
    for n in nodes:
        for inp in n.inputs:
            k = (inp.node_id, inp.port)
            cc[k] = cc.get(k, 0) + 1
    ok = (output.node_id, output.port)
    cc[ok] = cc.get(ok, 0) + 1
    return cc


def _prune_dead_nodes(
    nodes: Sequence[DspNode], output: Signal, repl: dict[tuple[str, int], Signal]
) -> tuple[tuple[DspNode, ...], Signal]:
    rewired: list[DspNode] = []
    for n in nodes:
        new_in = tuple(_rewire_signal(s, repl) for s in n.inputs)
        if new_in != n.inputs:
            n = DspNode(n.id, n.op, new_in, n.attrs, n.outputs)
        rewired.append(n)
    new_out = _rewire_signal(output, repl)
    nmap = {n.id: n for n in rewired}
    live: set[str] = set()
    stack = [new_out.node_id]
    while stack:
        nid = stack.pop()
        if nid in live or nid not in nmap:
            continue
        live.add(nid)
        stack.extend(inp.node_id for inp in nmap[nid].inputs)
    for n in rewired:
        if n.op in ("Input", "SidechainInput"):
            live.add(n.id)
    kept = tuple(n for n in rewired if n.id in live)
    return kept, new_out


def _recompute_pdc(
    nodes: Sequence[DspNode], output: Signal
) -> tuple[tuple[DspNode, ...], Signal, int]:
    """Recompute exact Signal.pdc values forward through a DAG after PDC-reducing rewrites."""
    sig_pdc: dict[tuple[str, int], int] = {}
    out_nodes: list[DspNode] = []
    for n in nodes:
        new_in = tuple(
            Signal(s.node_id, s.port, s.channels, sig_pdc.get((s.node_id, s.port), s.pdc), s.name)
            for s in n.inputs
        )
        base_pdc = max((s.pdc for s in new_in), default=0)
        ad = n.attr_dict()
        if n.op == "Oversample":
            fac = int(ad["factor"])
            mk = str(ad.get("mode_kind", "fixed"))
            add = 4 if (fac == 2 and mk == "fixed") else 5
            nd_pdc = base_pdc + add
        elif n.op == "DelaySamples":
            nd_pdc = base_pdc + int(ad.get("n_samples", 0))
        elif n.op in ("FirConv", "MorphFirConv"):
            nd_pdc = base_pdc + int(ad.get("block_size", 128))
        elif n.op == "AntiAlias" and ad.get("policy") == "os2x":
            nd_pdc = base_pdc + 4
        else:
            # Preserve any op-specific intrinsic latency (e.g. Lookahead/WOLA) from existing delta
            orig_in_pdc = max((s.pdc for s in n.inputs), default=0)
            orig_out_pdc = n.outputs[0].pdc if n.outputs else orig_in_pdc
            nd_pdc = base_pdc + max(0, orig_out_pdc - orig_in_pdc)
        new_outs = tuple(Signal(s.node_id, s.port, s.channels, nd_pdc, s.name) for s in n.outputs)
        for s in new_outs:
            sig_pdc[(s.node_id, s.port)] = s.pdc
        out_nodes.append(DspNode(n.id, n.op, new_in, n.attrs, new_outs))
    new_out = Signal(
        output.node_id,
        output.port,
        output.channels,
        sig_pdc.get((output.node_id, output.port), output.pdc),
        output.name,
    )
    return tuple(out_nodes), new_out, new_out.pdc


def _opt_nodes_gains_and_biquads(
    nodes: Sequence[DspNode],
    output: Signal,
    *,
    sr: float,
    fuse_gains: bool,
    fuse_biquads: bool,
) -> tuple[tuple[DspNode, ...], Signal, int, int, int]:
    cur_nodes = tuple(nodes)
    cur_out = output
    elided = fused_g = fused_bq = 0

    for _ in range(16):
        changed = False
        cc = _consumer_counts(cur_nodes, cur_out)
        nmap = {n.id: n for n in cur_nodes}
        repl: dict[tuple[str, int], Signal] = {}
        new_list: list[DspNode] = []

        for n in cur_nodes:
            ad = n.attr_dict()
            if fuse_gains and n.op == "Gain" and "gain_r" not in ad:
                g_v = _fold_val(ad["gain"], sr)
                src = _rewire_signal(n.inputs[0], repl)
                if _is_one_val(g_v):
                    repl[(n.id, 0)] = src
                    elided += 1
                    changed = True
                    continue
                pred = nmap.get(src.node_id)
                if (
                    pred is not None
                    and pred.op == "Gain"
                    and "gain_r" not in pred.attr_dict()
                    and cc.get((pred.id, 0), 0) == 1
                    and (pred.id, 0) not in repl
                ):
                    g_comb = _mul_val(pred.attr("gain"), g_v, sr)
                    new_attrs = tuple((k, g_comb if k == "gain" else v) for k, v in n.attrs)
                    n2 = DspNode(n.id, "Gain", pred.inputs, new_attrs, n.outputs)
                    new_list.append(n2)
                    fused_g += 1
                    changed = True
                    continue

            if fuse_biquads and n.op == "AnalogBiquad":
                src = _rewire_signal(n.inputs[0], repl)
                pred = nmap.get(src.node_id)
                if (
                    pred is not None
                    and pred.op == "AnalogBiquad"
                    and cc.get((pred.id, 0), 0) == 1
                    and (pred.id, 0) not in repl
                    and _is_zero_val(pred.attr("bs2"))
                    and _is_zero_val(pred.attr("as2"))
                    and _is_zero_val(ad["bs2"])
                    and _is_zero_val(ad["as2"])
                ):
                    b1, b0 = pred.attr("bs1"), pred.attr("bs0")
                    a1, a0 = pred.attr("as1"), pred.attr("as0")
                    d1, d0 = ad["bs1"], ad["bs0"]
                    c1, c0 = ad["as1"], ad["as0"]
                    merged = {
                        "bs2": _mul_val(b1, d1, sr),
                        "bs1": _add_val(_mul_val(b1, d0, sr), _mul_val(b0, d1, sr), sr),
                        "bs0": _mul_val(b0, d0, sr),
                        "as2": _mul_val(a1, c1, sr),
                        "as1": _add_val(_mul_val(a1, c0, sr), _mul_val(a0, c1, sr), sr),
                        "as0": _mul_val(a0, c0, sr),
                    }
                    new_attrs = tuple((k, merged[k]) for k in _ABQ_KEYS)
                    n2 = DspNode(n.id, "AnalogBiquad", pred.inputs, new_attrs, n.outputs)
                    new_list.append(n2)
                    fused_bq += 1
                    changed = True
                    continue

            if n.op == "Oversample":
                sn_in: tuple[DspNode, ...] = ad["sub_nodes"]
                so_in: Signal = ad["sub_output"]
                sn_out, so_out, e2, fg2, fb2 = _opt_nodes_gains_and_biquads(
                    sn_in,
                    so_in,
                    sr=sr * int(ad["factor"]),
                    fuse_gains=fuse_gains,
                    fuse_biquads=fuse_biquads,
                )
                if e2 or fg2 or fb2:
                    elided += e2
                    fused_g += fg2
                    fused_bq += fb2
                    new_attrs = tuple(
                        (
                            k,
                            sn_out if k == "sub_nodes" else (so_out if k == "sub_output" else v),
                        )
                        for k, v in n.attrs
                    )
                    n = DspNode(n.id, n.op, n.inputs, new_attrs, n.outputs)
                    changed = True
            new_list.append(n)

        if not changed:
            break
        cur_nodes, cur_out = _prune_dead_nodes(new_list, cur_out, repl)

    return cur_nodes, cur_out, elided, fused_g, fused_bq


def _rename_subgraph(
    sub_nodes: Sequence[DspNode], sub_out: Signal, prefix: str, in_sig: Signal
) -> tuple[list[DspNode], Signal]:
    """Prefix all non-Input node ids in a subgraph and rewire its Input to `in_sig`."""
    id_map: dict[str, str] = {}
    out_list: list[DspNode] = []
    in_ids: set[str] = set()
    for n in sub_nodes:
        if n.op == "Input":
            in_ids.add(n.id)
        else:
            id_map[n.id] = f"{prefix}_{n.id}"

    def _map_sig(s: Signal) -> Signal:
        if s.node_id in in_ids:
            return in_sig
        return Signal(id_map[s.node_id], s.port, s.channels, 0, s.name)

    for n in sub_nodes:
        if n.op == "Input":
            continue
        nid2 = id_map[n.id]
        n_in = tuple(_map_sig(s) for s in n.inputs)
        n_out = tuple(Signal(nid2, s.port, s.channels, 0, s.name) for s in n.outputs)
        out_list.append(DspNode(nid2, n.op, n_in, n.attrs, n_out))
    return out_list, _map_sig(sub_out)


def _pass_fuse_oversample(
    nodes: Sequence[DspNode], output: Signal
) -> tuple[tuple[DspNode, ...], Signal, int]:
    """Fuse `Oversample(fixed) -> [Gain|AnalogBiquad]* -> Oversample(fixed)` into one OS block."""
    cur_nodes = tuple(nodes)
    cur_out = output
    fused = 0
    for _ in range(8):
        cc = _consumer_counts(cur_nodes, cur_out)
        nmap = {n.id: n for n in cur_nodes}
        merged_hit = False
        for n in cur_nodes:
            ad = n.attr_dict()
            if n.op != "Oversample" or ad.get("mode_kind", "fixed") != "fixed" or ad.get("ms_pair"):
                continue
            # Walk backward across single-consumer Gain nodes to find a same-factor predecessor OS
            mids: list[DspNode] = []
            cur_s = n.inputs[0]
            pred_os: DspNode | None = None
            target_fac = int(ad["factor"])
            while True:
                p = nmap.get(cur_s.node_id)
                if p is None or cc.get((p.id, 0), 0) != 1:
                    break
                pad = p.attr_dict()
                if p.op == "Oversample":
                    if (
                        pad.get("mode_kind", "fixed") == "fixed"
                        and not pad.get("ms_pair")
                        and int(pad["factor"]) == target_fac
                    ):
                        pred_os = p
                    break
                if p.op == "Gain" and "gain_r" not in pad:
                    mids.append(p)
                    cur_s = p.inputs[0]
                    continue
                break
            if pred_os is None:
                continue
            mids.reverse()
            pad = pred_os.attr_dict()
            new_fac = max(int(pad["factor"]), int(ad["factor"]))
            in_ch = pred_os.inputs[0].channels
            os_in = DspNode(
                "os_in",
                "Input",
                (),
                (("channels", in_ch),),
                (Signal("os_in", 0, in_ch, 0, "os_in"),),
            )
            sub_a, out_a = _rename_subgraph(
                pad["sub_nodes"], pad["sub_output"], "a", os_in.outputs[0]
            )
            cur_sub_sig = out_a
            mid_sub: list[DspNode] = []
            for mi, mn in enumerate(mids):
                mnid = f"m{mi}_{mn.id}"
                msig = Signal(mnid, 0, in_ch, 0, mnid)
                mid_sub.append(DspNode(mnid, mn.op, (cur_sub_sig,), mn.attrs, (msig,)))
                cur_sub_sig = msig
            sub_b, out_b = _rename_subgraph(ad["sub_nodes"], ad["sub_output"], "b", cur_sub_sig)
            all_sub = (os_in, *sub_a, *mid_sub, *sub_b)
            new_attrs = tuple(
                (
                    k,
                    new_fac
                    if k == "factor"
                    else (all_sub if k == "sub_nodes" else (out_b if k == "sub_output" else v)),
                )
                for k, v in n.attrs
            )
            merged_node = DspNode(n.id, "Oversample", pred_os.inputs, new_attrs, n.outputs)
            skip_ids = {pred_os.id, *(m.id for m in mids)}
            new_list = [
                merged_node if x.id == n.id else x for x in cur_nodes if x.id not in skip_ids
            ]
            cur_nodes, cur_out, _ = _recompute_pdc(new_list, cur_out)
            fused += 1
            merged_hit = True
            break
        if not merged_hit:
            break
    return cur_nodes, cur_out, fused


def optimize_graph_with_stats(
    graph: DspGraph,
    *,
    sr: float = 48000.0,
    fuse_gains: bool = True,
    fuse_biquads: bool = True,
    fuse_oversample: bool = True,
    fold_fir: bool = True,
    lower_long_lti: bool = False,
    min_lti_chain_len: int = 10,
    lti_fir_block_size: int = 256,
) -> tuple[DspGraph, GraphOptStats]:
    """Run all enabled IR-to-IR fusion passes and return `(optimized_graph, stats)`."""
    nodes = graph.nodes
    out = graph.output
    g_el = g_fu = bq_fu = os_fu = fir_fo = lti_lo = 0

    for _ in range(4):
        n0, o0, e1, f1, b1 = _opt_nodes_gains_and_biquads(
            nodes, out, sr=sr, fuse_gains=fuse_gains, fuse_biquads=fuse_biquads
        )
        g_el += e1
        g_fu += f1
        bq_fu += b1
        o_cnt = 0
        if fuse_oversample:
            n0, o0, o_cnt = _pass_fuse_oversample(n0, o0)
            os_fu += o_cnt
        f_cnt = 0
        if fold_fir:
            n0, o0, f_cnt = fold_static_lti_into_fir(n0, o0, sr=sr)
            fir_fo += f_cnt
        l_cnt = 0
        if lower_long_lti:
            n0, o0, l_cnt = lower_long_lti_to_fir(
                n0,
                o0,
                sr=sr,
                min_chain_len=min_lti_chain_len,
                block_size=lti_fir_block_size,
            )
            lti_lo += l_cnt
        nodes, out = n0, o0
        if (e1 + f1 + b1 + o_cnt + f_cnt + l_cnt) == 0:
            break

    nodes, out, pdc_total = _recompute_pdc(nodes, out)
    opt_graph = DspGraph(
        name=graph.name,
        desc=graph.desc,
        js_path=graph.js_path,
        category=graph.category,
        params=graph.params,
        derived=graph.derived,
        nodes=nodes,
        output=out,
        bypass_cond=graph.bypass_cond,
        pdc_samples=pdc_total,
        has_sidechain=graph.has_sidechain,
        u_eps=graph.u_eps,
        comments=graph.comments,
        extra_meta=graph.extra_meta,
    )
    return opt_graph, GraphOptStats(
        gains_elided=g_el,
        gains_fused=g_fu,
        biquads_fused=bq_fu,
        oversamples_fused=os_fu,
        lti_folded_into_fir=fir_fo,
        lti_chains_lowered_to_fir=lti_lo,
    )


def optimize_graph(
    graph: DspGraph,
    *,
    sr: float = 48000.0,
    fuse_gains: bool = True,
    fuse_biquads: bool = True,
    fuse_oversample: bool = True,
    fold_fir: bool = True,
    lower_long_lti: bool = False,
    min_lti_chain_len: int = 10,
    lti_fir_block_size: int = 256,
) -> DspGraph:
    """Return an optimized `DspGraph` with exact IR-level operator fusion applied."""
    opt_g, _ = optimize_graph_with_stats(
        graph,
        sr=sr,
        fuse_gains=fuse_gains,
        fuse_biquads=fuse_biquads,
        fuse_oversample=fuse_oversample,
        fold_fir=fold_fir,
        lower_long_lti=lower_long_lti,
        min_lti_chain_len=min_lti_chain_len,
        lti_fir_block_size=lti_fir_block_size,
    )
    return opt_g
