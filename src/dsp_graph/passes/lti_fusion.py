"""LTI FFT chain fusion and shared-`rfft` fan-out optimization pass."""
from __future__ import annotations

from dataclasses import dataclass, field

from dsp_graph.core.graph import DspGraph, DspNode
from dsp_graph.core.registry import get_op_handler


@dataclass(frozen=True)
class FusedLTIPlan:
    """Result of the `fuse_lti_chains` DAG optimization pass."""

    enabled: bool
    # head node_id -> ordered tuple of fused nodes belonging to this single FFT pass
    chains: dict[str, tuple[DspNode, ...]] = field(default_factory=dict)
    # node_ids absorbed into a predecessor chain's FFT pass
    absorbed: frozenset[str] = frozenset()
    # (input_node_id, input_port) -> tuple of LTI head node_ids sharing one rfft(input)
    shared_rfft_groups: dict[tuple[str, int], tuple[str, ...]] = field(default_factory=dict)
    raw_lti_nodes: int = 0
    fused_rfft_count: int = 0
    fused_irfft_count: int = 0


def fuse_lti_chains(graph: DspGraph, *, enabled: bool = True) -> FusedLTIPlan:
    """Fuse contiguous single-consumer LTI filters and share `rfft` across parallel fan-outs."""
    chainable_ids: set[str] = set()
    split_ids: set[str] = set()
    lti_nodes: list[DspNode] = []
    for n in graph.nodes:
        h = get_op_handler(n.op)
        is_ch = h.is_lti_chainable(n)
        is_sp = h.is_lti_split(n)
        if is_ch:
            chainable_ids.add(n.id)
        if is_sp:
            split_ids.add(n.id)
        if is_ch or is_sp:
            lti_nodes.append(n)

    if not enabled:
        return FusedLTIPlan(
            enabled=False,
            chains={n.id: (n,) for n in lti_nodes},
            absorbed=frozenset(),
            shared_rfft_groups={},
            raw_lti_nodes=len(lti_nodes),
            fused_rfft_count=len(lti_nodes),
            fused_irfft_count=len(lti_nodes),
        )

    cc = graph.consumer_counts()
    node_map = graph.node_map()
    chains_mut: dict[str, list[DspNode]] = {}
    absorbed: set[str] = set()
    head_of: dict[str, str] = {}

    for n in graph.nodes:
        if n.id not in chainable_ids:
            continue
        inp = n.inputs[0]
        inp_node = node_map.get(inp.node_id)
        if (
            inp_node is not None
            and inp_node.id in chainable_ids
            and cc.get((inp.node_id, inp.port), 0) == 1
            and inp_node.id in head_of
            and n.attr("bypass_when") is None
            and inp_node.attr("bypass_when") is None
            and inp.channels == n.outputs[0].channels
        ):
            h_id = head_of[inp_node.id]
            chains_mut[h_id].append(n)
            absorbed.add(n.id)
            head_of[n.id] = h_id
        else:
            chains_mut[n.id] = [n]
            head_of[n.id] = n.id

    for n in graph.nodes:
        if n.id in split_ids:
            chains_mut[n.id] = [n]
            head_of[n.id] = n.id

    by_src: dict[tuple[str, int], list[str]] = {}
    for h_id, nodes in chains_mut.items():
        first = nodes[0]
        src_key = (first.inputs[0].node_id, first.inputs[0].port)
        by_src.setdefault(src_key, []).append(h_id)

    shared_groups = {k: tuple(v) for k, v in by_src.items() if len(v) > 1}
    fused_rfft_count = len(by_src)
    fused_irfft_count = sum(
        (len(nodes[0].outputs) if nodes[0].id in split_ids else 1)
        for nodes in chains_mut.values()
    )
    return FusedLTIPlan(
        enabled=True,
        chains={k: tuple(v) for k, v in chains_mut.items()},
        absorbed=frozenset(absorbed),
        shared_rfft_groups=shared_groups,
        raw_lti_nodes=len(lti_nodes),
        fused_rfft_count=fused_rfft_count,
        fused_irfft_count=fused_irfft_count,
    )
