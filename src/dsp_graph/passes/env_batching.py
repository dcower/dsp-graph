"""Parallel envelope-follower batching optimization pass."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from dsp_graph.core.graph import DspGraph, DspNode
from dsp_graph.core.registry import get_op_handler
from dsp_graph.passes.lti_fusion import FusedLTIPlan


@dataclass(frozen=True)
class BatchedEnvPlan:
    """Result of the `batch_parallel_env_followers` DAG optimization pass."""

    enabled: bool
    # leader node_id -> ordered tuple of batchable nodes run in one launch
    groups: dict[str, tuple[DspNode, ...]] = field(default_factory=dict)
    # non-leader node_ids absorbed into a leader's batched launch
    absorbed: frozenset[str] = frozenset()
    # execution order of active (non-LTI-absorbed) nodes with independent followers adjacent
    exec_order: tuple[DspNode, ...] = ()
    raw_env_nodes: int = 0
    batched_launches: int = 0


def batch_parallel_env_followers(
    graph: DspGraph,
    lti_plan: FusedLTIPlan | None = None,
    *,
    enabled: bool = True,
) -> BatchedEnvPlan:
    """Batch independent envelope followers sharing the same `OpHandler.env_batch_key`."""
    lti_abs = lti_plan.absorbed if lti_plan is not None else frozenset()
    active = [n for n in graph.nodes if n.id not in lti_abs]
    batch_keys: dict[str, tuple[Any, ...] | None] = {
        n.id: get_op_handler(n.op).env_batch_key(n) for n in active
    }
    raw_env = sum(1 for k in batch_keys.values() if k is not None)
    if not enabled or raw_env < 2:
        return BatchedEnvPlan(
            enabled=enabled,
            exec_order=tuple(active),
            raw_env_nodes=raw_env,
            batched_launches=raw_env,
        )

    exec_of = {n.id: n.id for n in active}
    if lti_plan is not None:
        for h_id, chain in lti_plan.chains.items():
            for cn in chain:
                exec_of[cn.id] = h_id

    active_map = {n.id: n for n in active}
    deps = {n.id: {exec_of[s.node_id] for s in n.inputs} for n in active}
    indeg = {nid: len(d) for nid, d in deps.items()}
    children: dict[str, list[str]] = {n.id: [] for n in active}
    for nid, d in deps.items():
        for p in d:
            children[p].append(nid)

    ready = [n.id for n in active if indeg[n.id] == 0]
    exec_order: list[DspNode] = []
    groups: dict[str, tuple[DspNode, ...]] = {}
    absorbed: set[str] = set()
    launches = 0
    while ready:
        non_env = [nid for nid in ready if batch_keys[nid] is None]
        if non_env:
            pick = non_env[0]
            ready.remove(pick)
            exec_order.append(active_map[pick])
            for c in children[pick]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    ready.append(c)
            continue
        buckets: dict[tuple[Any, ...], list[DspNode]] = {}
        for nid in ready:
            node = active_map[nid]
            key = batch_keys[nid]
            if key is not None:
                buckets.setdefault((node.op, key), []).append(node)
        ready.clear()
        for grp in buckets.values():
            launches += 1
            leader = grp[0]
            exec_order.append(leader)
            if len(grp) > 1:
                groups[leader.id] = tuple(grp)
                absorbed.update(m.id for m in grp[1:])
            for m in grp:
                for c in children[m.id]:
                    indeg[c] -= 1
                    if indeg[c] == 0:
                        ready.append(c)

    return BatchedEnvPlan(
        enabled=True,
        groups=groups,
        absorbed=frozenset(absorbed),
        exec_order=tuple(exec_order),
        raw_env_nodes=raw_env,
        batched_launches=launches,
    )
