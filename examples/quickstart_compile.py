"""Quickstart (< 10 s on CPU): build one EQ + saturator graph, train in PyTorch, emit REAPER JSFX."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch

import dsp_graph as dg
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions


def build_eq_saturator() -> dg.DspGraph:
    g = dg.GraphBuilder(
        "custom_eq_sat",
        desc="Custom Tilt Shelf EQ + ADAA1 Soft Saturator",
        comments=("Compiled from Python by dsp-graph quickstart.",),
    )
    low_db = g.param("low_db", "Low Shelf (dB)", -6.0, 6.0, 0.0, step=0.1)
    air_db = g.param("air_db", "High Shelf (dB)", -6.0, 6.0, 0.0, step=0.1)
    drive = g.param("drive", "Saturation Drive", 0.5, 4.0, 1.0, step=0.05)
    mix_pct = g.param("mix_pct", "Wet Mix (%)", 0.0, 100.0, 35.0, step=1.0)
    mix = g.derive("mix", mix_pct * 0.01)

    x = g.input()
    eq = g.svf(x, "ls", 180.0, q=0.707, gain_db=low_db, impl="bq", name="ls")
    eq = g.svf(eq, "hs", 4500.0, q=0.707, gain_db=air_db, impl="bq", name="hs")
    sat = g.anti_alias(eq, policy="adaa1", shaper="fast_tanh", attrs={"drive": drive}, name="sat")
    return g.build(g.parallel_sum((eq, sat), (1.0 - mix, mix), name="blend"))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="dsp-graph quickstart: compile EQ+saturator to PyTorch + JSFX"
    )
    ap.add_argument("--out-dir", default=str(Path(tempfile.gettempdir()) / "dsp_graph_quickstart"))
    args = ap.parse_args()

    sr = 48000
    n = 16384
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    dry = 0.30 * torch.sin(2.0 * torch.pi * 110.0 * t) + 0.15 * torch.sin(
        2.0 * torch.pi * 6000.0 * t
    )
    x = torch.stack([dry, dry], dim=0).unsqueeze(0)  # [1, 2, N]

    graph = build_eq_saturator()

    # 1. Generate a target signal using the same graph with hidden parameter values
    teacher = dg.compile_torch_module(graph, sr=sr, device="cpu", fuse_lti=True, batch_env=True)
    teacher.set_param_values({"low_db": 2.5, "air_db": -2.0, "drive": 2.2, "mix_pct": 60.0})
    with torch.no_grad():
        target = teacher(x)

    # 2. Optimize student parameters end-to-end with PyTorch autograd
    student = dg.compile_torch_module(graph, sr=sr, device="cpu", fuse_lti=True, batch_env=True)
    opt = torch.optim.Adam([student.raw_u], lr=0.25)
    loss_0 = loss_n = 0.0
    for step in range(25):
        opt.zero_grad()
        y = student(x)
        loss = (y - target).pow(2).mean()
        if step == 0:
            loss_0 = float(loss.item())
        loss.backward()
        opt.step()
        loss_n = float(loss.item())

    # 3. Emit real-time REAPER JSFX and verify zero EEL2 case collisions
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsfx_src = dg.emit_jsfx(graph, strict_case_lint=True)
    assert not lint_eel_case_collisions(jsfx_src)
    out_path = out_dir / "custom_eq_sat.jsfx"
    out_path.write_text(jsfx_src, encoding="utf-8")

    learned = (
        student.to_param_dict()
        if hasattr(student, "to_param_dict")
        else dict(zip(student.keys, student.to_sliders(), strict=True))
    )
    print(
        f"dsp-graph quickstart OK | loss: {loss_0:.3e} -> {loss_n:.3e} | learned={ {k: round(float(v), 2) for k, v in learned.items()} }"
    )
    print(f"emitted JSFX: {out_path} ({len(jsfx_src.splitlines())} lines, 0 EEL2 collisions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
