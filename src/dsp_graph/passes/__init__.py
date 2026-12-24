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
    "RingBufSpec",
    "EelMemAllocator",
    "next_pow2",
    "lint_eel_case_collisions",
    "PdcPlan",
    "analyze_pdc",
    "emit_pdc_align",
    "emit_bypass_ring",
    "FusedLTIPlan",
    "fuse_lti_chains",
    "BatchedEnvPlan",
    "batch_parallel_env_followers",
]
