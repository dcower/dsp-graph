"""Public single-source-of-truth JSFX plugin spec models, registry, and header I/O."""

from __future__ import annotations

from dsp_graph.spec.jsfx_io import (
    audit_all_jsfx_specs,
    audit_jsfx_spec,
    build_parser,
    main,
    parse_jsfx_header,
    resolve_jsfx_file,
    sync_all_jsfx_headers,
    sync_jsfx_header_file,
    validate_recipe_ops_sliders,
)
from dsp_graph.spec.models import DspPluginSpec, SliderSpec
from dsp_graph.spec.registry import (
    DEAD_FX_RULES,
    DSP_PLUGIN_SPECS,
    evaluate_dead_fx,
    get_slider_val,
    set_slider_vals,
    slider_idx0,
)

__all__ = [
    "DEAD_FX_RULES",
    "DSP_PLUGIN_SPECS",
    "DspPluginSpec",
    "SliderSpec",
    "audit_all_jsfx_specs",
    "audit_jsfx_spec",
    "build_parser",
    "evaluate_dead_fx",
    "get_slider_val",
    "main",
    "parse_jsfx_header",
    "resolve_jsfx_file",
    "set_slider_vals",
    "slider_idx0",
    "sync_all_jsfx_headers",
    "sync_jsfx_header_file",
    "validate_recipe_ops_sliders",
]
