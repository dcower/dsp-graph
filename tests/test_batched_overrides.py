"""Regression test verifying batched per-item param_overrides across all 60 built-in plugins."""

from __future__ import annotations

import pytest
import torch

import dsp_graph as dg
from dsp_graph.plugins import load_all_plugins

load_all_plugins()
_ALL_PLUGINS = sorted(dg.list_plugins())


@pytest.mark.parametrize("plugin_name", _ALL_PLUGINS)
def test_batched_param_overrides_parity(plugin_name: str) -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 2, 4096) * 0.25
    key = torch.randn(2, 2, 4096) * 0.25

    gr = dg.build_plugin(plugin_name)
    mod = dg.compile_torch_module(gr, sr=48000, device="cpu")
    ov_b: dict[str, torch.Tensor] = {}
    ov_0: dict[str, float] = {}
    ov_1: dict[str, float] = {}
    for p in gr.params:
        v0 = float(p.default if not p.learnable else p.lo + 0.35 * (p.hi - p.lo))
        v1 = float(p.default if not p.learnable else p.lo + 0.72 * (p.hi - p.lo))
        ov_b[p.key] = torch.tensor([v0, v1])
        ov_0[p.key] = v0
        ov_1[p.key] = v1

    kw0 = {"key": key[0:1]} if gr.has_sidechain else {}
    kw1 = {"key": key[1:2]} if gr.has_sidechain else {}
    kwb = {"key": key} if gr.has_sidechain else {}
    with torch.no_grad():
        y_ref = torch.cat(
            [mod(x[0:1], param_overrides=ov_0, **kw0), mod(x[1:2], param_overrides=ov_1, **kw1)],
            dim=0,
        )
        y_bat = mod(x, param_overrides=ov_b, **kwb)

    assert y_bat.shape == y_ref.shape == x.shape
    assert torch.isfinite(y_bat).all()
    assert float((y_bat - y_ref).abs().max().item()) < 1e-3
