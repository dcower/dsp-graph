"""Compiler optimization and codegen passes for `dsp_graph`."""

from dsp_graph.passes.eel_allocator import (
    EelMemAllocator,
    RingBufSpec,
    lint_eel_case_collisions,
    next_pow2,
)
from dsp_graph.passes.env_batching import (
    BatchedEnvPlan,
    batch_parallel_env_followers,
)
from dsp_graph.passes.lti_fusion import (
    FusedLTIPlan,
    fuse_lti_chains,
)
from dsp_graph.passes.pdc_align import (
    PdcPlan,
    analyze_pdc,
    emit_bypass_ring,
    emit_pdc_align,
)

__all__ = [
    "BatchedEnvPlan",
    "EelMemAllocator",
    "FusedLTIPlan",
    "PdcPlan",
    "RingBufSpec",
    "analyze_pdc",
    "batch_parallel_env_followers",
    "emit_bypass_ring",
    "emit_pdc_align",
    "fuse_lti_chains",
    "lint_eel_case_collisions",
    "next_pow2",
]
