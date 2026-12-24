"""Backward-compatible re-exports for ``dsp_graph.kernels`` and ``dsp_graph.spec``."""

from __future__ import annotations

from dsp_graph._core_helpers import bounded_param, diff_ar_ops, dsp_plugin_spec

__all__ = ["bounded_param", "diff_ar_ops", "dsp_plugin_spec"]
