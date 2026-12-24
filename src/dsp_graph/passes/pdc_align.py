"""PDC propagation analysis and EEL2 delay-matching ring emitters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dsp_graph.core.graph import DspGraph, Signal
from dsp_graph.core.registry import get_op_handler
from dsp_graph.passes.eel_allocator import EelMemAllocator, RingBufSpec

if TYPE_CHECKING:
    from dsp_graph.ops.base import JsfxEmitContext


@dataclass(frozen=True)
class PdcPlan:
    """Verified PDC metadata for one `DspGraph`."""

    output_pdc: int
    edge_deltas: dict[tuple[str, int], int] = field(default_factory=dict)
    has_dynamic_pdc: bool = False


def analyze_pdc(graph: DspGraph) -> PdcPlan:
    """Validate output PDC, detect dynamic-PDC ops, and precompute branch alignment deltas."""
    if int(graph.output.pdc) != int(graph.pdc_samples):
        raise ValueError(
            f"DspGraph({graph.name}): output.pdc={graph.output.pdc} != pdc_samples={graph.pdc_samples}"
        )
    has_dyn = any(get_op_handler(n.op).has_dynamic_pdc(n) for n in graph.nodes)
    edge_deltas: dict[tuple[str, int], int] = {}
    for n in graph.nodes:
        if len(n.inputs) >= 2:
            tgt = max(s.pdc for s in n.inputs)
            for bi, s in enumerate(n.inputs):
                diff = int(tgt - s.pdc)
                if diff > 0:
                    edge_deltas[(n.id, bi)] = diff
    return PdcPlan(
        output_pdc=int(graph.pdc_samples),
        edge_deltas=edge_deltas,
        has_dynamic_pdc=has_dyn,
    )


def emit_pdc_align(
    ctx: JsfxEmitContext,
    sig: Signal,
    tgt_pdc: int,
    tag: str,
) -> tuple[str, str]:
    """Emit a stereo power-of-2 delay ring when `tgt_pdc > sig.pdc`; else return input vars."""
    vl, vr = ctx.get_vars(sig)
    diff = int(tgt_pdc - sig.pdc)
    if diff <= 0:
        return vl, vr
    ring = ctx.mem.alloc_stereo_ring(f"pdc_{tag}", diff)
    rn = ring.name
    rsz = ring.size
    rmask = ring.mask
    al_l = f"{tag}_al_l"
    al_r = f"{tag}_al_r"
    ctx.sample_lines.append(f"  // Auto PDC branch align (+{diff} samples on {tag})")
    ctx.sample_lines.append(f"  {rn}_ri = ({rn}_i + {rsz} - {diff}) & {rmask};")
    ctx.sample_lines.append(f"  {al_l} = {rn}_l[{rn}_ri]; {al_r} = {rn}_r[{rn}_ri];")
    ctx.sample_lines.append(f"  {rn}_l[{rn}_i] = {vl}; {rn}_r[{rn}_i] = {vr};")
    ctx.sample_lines.append(f"  {rn}_i = ({rn}_i + 1) & {rmask};")
    return al_l, al_r


def emit_bypass_ring(
    mem: EelMemAllocator,
    pdc_samples: int,
    has_dyn_pdc: bool,
) -> tuple[RingBufSpec, list[str]]:
    """Reserve the stereo `byp` ring and return EEL2 bypass-path sample lines."""
    ring = mem.alloc_stereo_ring("byp", pdc_samples)
    rn = ring.name
    rsz = ring.size
    rmask = ring.mask
    pdc_e = "pdc_delay" if has_dyn_pdc else str(int(pdc_samples))
    lines = [
        f"  {rn}_l[{rn}_i] = spl0; {rn}_r[{rn}_i] = spl1;",
        f"  {rn}_ri = ({rn}_i + {rsz} - {pdc_e}) & {rmask};",
        f"  spl0 = {rn}_l[{rn}_ri]; spl1 = {rn}_r[{rn}_ri];",
        f"  {rn}_i = ({rn}_i + 1) & {rmask};",
    ]
    return ring, lines
