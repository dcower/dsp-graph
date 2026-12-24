# Optional Native `ysfx` Parity Bridge

`dsp-graph` ships **source only** (no compiled binaries) for the optional in-process
JSFX runner built on upstream [jpcima/ysfx](https://github.com/jpcima/ysfx) (Apache-2.0).

## Build (macOS / Linux)

```bash
./native/ysfx_bridge/build.sh
```

Pass `YSFX_SRC_DIR=/path/to/ysfx` to reuse an existing checkout, or point `DSP_GRAPH_YSFX_LIB`
at a prebuilt `libysfx_bridge.{dylib,so,dll}` to enable `ysfx` parity tests in `pytest`.
