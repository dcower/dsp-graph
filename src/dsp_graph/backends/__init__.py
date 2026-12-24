"""Dual-backend compilers (`torch_compiler` and `jsfx_compiler`) for `dsp_graph`."""

from __future__ import annotations

from dsp_graph.backends.jsfx_compiler import (
    emit_all_plugins,
    emit_jsfx,
    write_generated_jsfx,
)
from dsp_graph.backends.torch_compiler import (
    CompiledDspModule,
    compile_torch_module,
)

__all__ = [
    "CompiledDspModule",
    "compile_torch_module",
    "emit_all_plugins",
    "emit_jsfx",
    "write_generated_jsfx",
]
