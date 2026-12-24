# dsp-graph

[![CI](https://github.com/dcower/dsp-graph/actions/workflows/ci.yml/badge.svg)](https://github.com/dcower/dsp-graph/actions/workflows/ci.yml)

Define audio DSP graphs in Python and compile them to differentiable PyTorch modules and REAPER JSFX plugins.

`dsp-graph` provides a typed DAG compiler covering 38 registered primitives and 30 studio plugins across 64 modules (max 504 LOC per module). Each plugin is defined once as a signal graph and lowered to two backends:

1. **PyTorch (`cpu` / Apple `mps`)** — fused LTI FFT chains, batched envelope followers, Clarke-adjoint AR envelopes, ADAA1 / 2x-4x oversampling, and interior-bounded learnable parameters.
2. **REAPER JSFX (EEL2)** — deterministic memory allocation, automatic branch PDC alignment, and EEL2 case-collision linting.

Related repositories:
- [`dcower/mix-alchemist-site`](https://github.com/dcower/mix-alchemist-site) — showcase and interactive walkthrough
- [`dcower/mix-alchemist`](https://github.com/dcower/mix-alchemist) — multitrack mixing engine
- [`dcower/reaper-kit`](https://github.com/dcower/reaper-kit) — headless REAPER automation and DSP utilities

## Architecture

```mermaid
flowchart LR
    G["GraphBuilder / DspGraph IR<br/>(38 primitives, 30 plugins)"] --> P["Compiler Passes<br/>(LTI Fusion · Env Batching ·<br/>PDC Align · EEL2 Allocator)"]
    P --> PT["PyTorch Backend<br/>(Autograd · CPU / MPS · B>=1)"]
    P --> JS["JSFX Backend<br/>(30 .jsfx + Case-Collision Lint)"]
    JS -.-> Y["Optional ysfx Bridge<br/>(Apache-2.0 jpcima/ysfx)"]
    PT -.-> Y
```

Package layout under `src/dsp_graph/`:
- `core/` — immutable DAG IR (`Signal`, `DspNode`, `DspGraph`), parameter expressions, registries
- `kernels/` — differentiable AR envelopes (Metal/C++/Torch), half-angle Cytomic SVF/biquad `freqz`, ADAA1/OS2x shapers, bounded parameter helpers
- `spec/` — `SliderSpec`, `DspPluginSpec`, lazy plugin registry, JSFX header sync and auditing
- `passes/` — LTI chain fusion, parallel envelope batching, PDC alignment, EEL2 memory allocation & lint
- `ops/` — 38 dual-backend op handlers, waveshaper/gain/ratio sub-registries, and WOLA spectral rules
- `backends/` — PyTorch module compiler and REAPER JSFX emitter
- `plugins/` — 30 registered plugin graph definitions
- `_core_helpers/` — thin backward-compatibility re-export shims for `kernels/` and `spec/`

## Quick Example

```python
import torch
import dsp_graph as dg

g = dg.GraphBuilder("custom_eq_sat", desc="Shelf EQ + ADAA1 Saturator")
low_db = g.param("low_db", "Low Shelf (dB)", -6.0, 6.0, 0.0, step=0.1)
air_db = g.param("air_db", "High Shelf (dB)", -6.0, 6.0, 0.0, step=0.1)
drive = g.param("drive", "Saturation Drive", 0.5, 4.0, 1.0, step=0.05)
mix = g.derive("mix", g.param("mix_pct", "Wet Mix (%)", 0.0, 100.0, 35.0, step=1.0) * 0.01)

x = g.input()
eq = g.svf(x, "ls", 180.0, q=0.707, gain_db=low_db, impl="bq", name="ls")
eq = g.svf(eq, "hs", 4500.0, q=0.707, gain_db=air_db, impl="bq", name="hs")
sat = g.anti_alias(eq, policy="adaa1", shaper="fast_tanh", attrs={"drive": drive}, name="sat")
graph = g.build(g.parallel_sum((eq, sat), (1.0 - mix, mix), name="blend"))

# Differentiable PyTorch module
mod = dg.compile_torch_module(graph, sr=48000, device="cpu", fuse_lti=True, batch_env=True)
y = mod(torch.randn(1, 2, 16384))
y.pow(2).mean().backward()

# REAPER JSFX plugin
jsfx_source = dg.emit_jsfx(graph, strict_case_lint=True)
```

Run the end-to-end training and JSFX emission example on CPU:

```bash
uv venv && uv pip install -e ".[audio,dev]"
.venv/bin/python examples/quickstart_compile.py
```

## CLI

```bash
dsp-graph list                               # List all 30 plugins by domain
dsp-graph inspect vca_glue_clip              # Graph nodes, PDC, LTI fusion & env batch stats
dsp-graph audit                              # Verify specs, ops & EEL2 case-collision lint
dsp-graph emit --all --check --out-dir jsfx  # Verify checked-in .jsfx match compiler output
```

## Backend Parity

All 30 generated plugins in [`jsfx/alchemist_gen/`](jsfx/alchemist_gen/) are tested for:
- Fused vs. unfused PyTorch equivalence (`< 1e-5` forward and backward max abs diff)
- Batched execution (`B=2`) with finite outputs and gradients on CPU and MPS
- Checked-in JSFX drift (`dsp-graph emit --all --check --out-dir jsfx`), exact PDC alignment, and zero EEL2 case collisions
- Optional in-process `ysfx` parity when `libysfx_bridge` is built

## Installation

```bash
# Core (Python >= 3.10, numpy, scipy, torch)
pip install -e .

# With optional audio I/O and test tooling
pip install -e ".[audio,dev]"
```

### Optional Native `ysfx` Parity Bridge

No compiled binaries are committed to the repository. CPU-only `pytest` runs all IR, autograd, LTI fusion, batching, CLI, and JSFX emission tests out of the box and skips native `ysfx` checks when `libysfx_bridge` is absent.

To build the optional in-process JSFX runner (upstream Apache-2.0 [`jpcima/ysfx`](https://github.com/jpcima/ysfx)):

```bash
./native/ysfx_bridge/build.sh
DSP_GRAPH_REQUIRE_YSFX=1 pytest -q tests/test_jsfx_emit.py
```

CI runs `test-linux` (`ruff`, `mypy`, CLI/JSFX drift, quickstart, unit tests) and `ysfx-parity` (cached native `libysfx_bridge.so` running real EEL2 <-> PyTorch parity with `DSP_GRAPH_REQUIRE_YSFX=1`) on every push and PR via [`.github/workflows/ci.yml`](.github/workflows/ci.yml). macOS tests run weekly and on manual dispatch via [`.github/workflows/macos.yml`](.github/workflows/macos.yml).

## Using Generated JSFX in REAPER

Copy both `jsfx/alchemist/lib_core.jsfx-inc` and `jsfx/alchemist_gen/` into your REAPER `Effects/` directory so each plugin's `import alchemist/lib_core.jsfx-inc` resolves.

## License

MIT — see [`LICENSE`](LICENSE).
