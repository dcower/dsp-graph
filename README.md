# dsp-graph

**Write audio DSP once in Python. Compile to differentiable PyTorch/MPS and real-time REAPER JSFX.**

`dsp-graph` is a compact, modular dual-backend DSP DAG compiler (`38` registered primitives, `30` production studio plugins, `43` core modules all `<= 450 LOC`). Every plugin is defined **once** as a typed signal graph and lowered to:

1. **Differentiable PyTorch (`cpu` / Apple `mps`)** — fused LTI FFT chains, batched envelope followers, Clarke-adjoint AR envelopes, ADAA1 / 2x-4x oversampling, and bounded-interior learnable parameters.
2. **Zero-switch REAPER JSFX (EEL2)** — deterministic memory allocation, automatic branch PDC alignment, and strict EEL2 case-collision linting.

Part of the **Mix Alchemist** ecosystem:
- Showcase & Interactive Explainer: [`dcower/mix-alchemist-site`](https://github.com/dcower/mix-alchemist-site)
- Neuro-symbolic multitrack mixing engine: [`dcower/mix-alchemist`](https://github.com/dcower/mix-alchemist)
- Headless REAPER automation & DSP kit: [`dcower/reaper-kit`](https://github.com/dcower/reaper-kit)

## Architecture

```mermaid
flowchart LR
    G["GraphBuilder / DspGraph IR<br/>(38 primitives, 30 plugins)"] --> P["Compiler Passes<br/>(LTI Fusion · Env Batching ·<br/>PDC Align · EEL2 Allocator)"]
    P --> PT["PyTorch Backend<br/>(Autograd · CPU / MPS · B>=1)"]
    P --> JS["JSFX Backend<br/>(30 Real-Time .jsfx +<br/>Case-Collision Lint)"]
    JS -.-> Y["Optional ysfx Bridge<br/>(Apache-2.0 jpcima/ysfx<br/>parity verification)"]
    PT -.-> Y
```

## Quick Example (Python -> PyTorch + JSFX)

```python
import torch
import dsp_graph as dg

g = dg.GraphBuilder("custom_eq_sat", desc="Shelf EQ + ADAA1 Saturator")
low_db = g.param("low_db", "Low Shelf (dB)", -6.0, 6.0, 0.0, step=0.1)
air_db = g.param("air_db", "High Shelf (dB)", -6.0, 6.0, 0.0, step=0.1)
drive  = g.param("drive", "Saturation Drive", 0.5, 4.0, 1.0, step=0.05)
mix    = g.derive("mix", g.param("mix_pct", "Wet Mix (%)", 0.0, 100.0, 35.0, step=1.0) * 0.01)

x   = g.input()
eq  = g.svf(x, "ls", 180.0, q=0.707, gain_db=low_db, impl="bq", name="ls")
eq  = g.svf(eq, "hs", 4500.0, q=0.707, gain_db=air_db, impl="bq", name="hs")
sat = g.anti_alias(eq, policy="adaa1", shaper="fast_tanh", attrs={"drive": drive}, name="sat")
graph = g.build(g.parallel_sum((eq, sat), (1.0 - mix, mix), name="blend"))

# 1. Differentiable PyTorch module
mod = dg.compile_torch_module(graph, sr=48000, device="cpu", fuse_lti=True, batch_env=True)
y = mod(torch.randn(1, 2, 16384))
y.pow(2).mean().backward()

# 2. Real-time REAPER JSFX plugin
jsfx_source = dg.emit_jsfx(graph, strict_case_lint=True)
```

Run the complete end-to-end training & JSFX emission demo in `< 10 s` on CPU:

```bash
uv venv && uv pip install -e ".[audio,dev]"
.venv/bin/python examples/quickstart_compile.py
```

## CLI Quickstart

```bash
dsp-graph list                               # List all 30 plugins by domain
dsp-graph inspect vca_glue_clip              # Graph nodes, PDC, LTI fusion & env batch stats
dsp-graph audit                              # Verify specs, ops & EEL2 case-collision lint
dsp-graph emit --all --check --out-dir jsfx  # Verify 30/30 checked-in .jsfx match compiler output
```

## Verified Dual-Backend Parity

All **30/30** generated plugins in [`jsfx/alchemist_gen/`](jsfx/alchemist_gen/) are verified against:
- **Golden snapshot drift**: `max_pt_diff < 1e-6`, `max_grad_diff < 1e-6`, `max_js_diff < 1e-6` across all 30 plugins
- **Fused vs. unfused PyTorch equivalence**: `< 1e-5` forward & backward max abs diff
- **Batched execution (`B=2`)**: finite forward outputs and gradients on both CPU and Apple MPS
- **REAPER / `ysfx` real-time parity**: exact PDC alignment, `0` EEL2 case collisions, and `< 0.015 dB` neutral flatness

## Installation

```bash
# Core (Python >= 3.10, numpy, scipy, torch)
pip install -e .

# With optional audio I/O and test tooling
pip install -e ".[audio,dev]"
```

### Optional Native `ysfx` Parity Bridge

`dsp-graph` ships **zero compiled binaries**. CPU-only `pytest` runs all architecture, PyTorch autograd, LTI fusion, batched, CLI, and JSFX emission checks out of the box and skips native `ysfx` parity checks cleanly when `libysfx_bridge` is not built.

To enable in-process JSFX execution and live PyTorch <-> JSFX parity tests (builds upstream Apache-2.0 [`jpcima/ysfx`](https://github.com/jpcima/ysfx)):

```bash
./native/ysfx_bridge/build.sh
pytest -q tests/
```

## Using Generated JSFX in REAPER

Copy both `jsfx/alchemist/lib_core.jsfx-inc` and `jsfx/alchemist_gen/` into your REAPER `Effects/` directory so each plugin's `import alchemist/lib_core.jsfx-inc` resolves cleanly.

## License

MIT — see [`LICENSE`](LICENSE).
