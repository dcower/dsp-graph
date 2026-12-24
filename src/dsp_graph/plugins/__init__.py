"""Domain-organized Alchemist 2.0 plugin catalog (30 / 30 plugins)."""

from __future__ import annotations

from dsp_graph.core.registry import (
    PLUGIN_REGISTRY,
    build_all_plugins,
    build_plugin,
    get_plugin,
    list_plugins,
)
from dsp_graph.plugins import (
    dynamics_bus,
    dynamics_lowend,
    dynamics_surgical,
    eq_ms,
    limiting,
    saturation,
    spatial,
    spectral,
    utility,
)

_PLUGIN_MODULES = (
    utility,
    eq_ms,
    dynamics_bus,
    dynamics_surgical,
    dynamics_lowend,
    saturation,
    spatial,
    spectral,
    limiting,
)


def load_all_plugins() -> tuple[str, ...]:
    """Ensure all 9 domain plugin modules are imported and return sorted plugin names."""
    _ = _PLUGIN_MODULES
    return list_plugins()


__all__ = [
    "PLUGIN_REGISTRY",
    "build_all_plugins",
    "build_plugin",
    "get_plugin",
    "list_plugins",
    "load_all_plugins",
]
