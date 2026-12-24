"""Backward-compatible shim re-exporting ``dsp_graph.spec``."""

from __future__ import annotations

from dsp_graph.spec import *  # noqa: F403
from dsp_graph.spec import __all__ as __all__
from dsp_graph.spec.jsfx_io import main

if __name__ == "__main__":
    raise SystemExit(main())
