"""Quiet command-line interface for the modular `dsp_graph` compiler."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from dsp_graph.backends.jsfx_compiler import (
    emit_jsfx,
    write_generated_jsfx,
)
from dsp_graph.core.registry import (
    OP_REGISTRY,
    PLUGIN_REGISTRY,
    build_all_plugins,
    build_plugin,
    get_op_handler,
    list_ops,
    list_plugins,
)
from dsp_graph.ops.base import JsfxEmitContext
from dsp_graph.passes.eel_allocator import (
    EelMemAllocator,
    lint_eel_case_collisions,
)
from dsp_graph.passes.env_batching import batch_parallel_env_followers
from dsp_graph.passes.lti_fusion import fuse_lti_chains
from dsp_graph.passes.pdc_align import analyze_pdc, emit_bypass_ring


def _default_jsfx_root() -> Path:
    return Path(__file__).resolve().parents[2] / "jsfx"


def _load_plugins() -> None:
    from dsp_graph.plugins import load_all_plugins

    load_all_plugins()


def _cmd_list(args: argparse.Namespace) -> int:
    _load_plugins()
    names = list_plugins(domain=args.domain)
    if args.verbose or args.domain is not None:
        print(f"PLUGINS ({len(names)})" + (f" domain={args.domain}" if args.domain else ""))
        for nm in names:
            g = build_plugin(nm)
            dom = PLUGIN_REGISTRY[nm].domain
            sc = " sc" if g.has_sidechain else ""
            print(f"  {nm:26s} dom={dom:10s} sl={len(g.params):2d} pdc={g.pdc_samples:4d}{sc}")
        return 0

    by_dom: dict[str, list[str]] = {}
    for nm in names:
        by_dom.setdefault(PLUGIN_REGISTRY[nm].domain, []).append(nm)
    print(f"PLUGINS: {len(names)} total across {len(by_dom)} domains (use --verbose for full list)")
    for dom in sorted(by_dom):
        items = by_dom[dom]
        print(f"  {dom:12s} ({len(items):2d}): {', '.join(items)}")
    return 0


def _cmd_emit(args: argparse.Namespace) -> int:
    _load_plugins()
    root = Path(args.out_dir) if args.out_dir else _default_jsfx_root()
    if args.all:
        targets = list(list_plugins())
    else:
        targets = list(args.names)
        if not targets:
            print("ERROR: specify --all or one or more plugin names")
            return 2

    drift: list[str] = []
    emitted: list[Path] = []
    for nm in targets:
        g = build_plugin(nm)
        out_path = root / g.js_path
        src = emit_jsfx(g)
        if args.check:
            if not out_path.exists() or out_path.read_text(encoding="utf-8") != src:
                drift.append(nm)
        else:
            write_generated_jsfx(g, jsfx_root=root)
            emitted.append(out_path)

    if args.check:
        if drift:
            print(
                f"EMIT CHECK FAIL: {len(drift)}/{len(targets)} drifted -> {', '.join(drift[:12])}"
            )
            return 1
        print(f"EMIT CHECK OK: {len(targets)}/{len(targets)} match {root}")
        return 0

    print(f"EMIT OK: wrote {len(emitted)} plugin(s) to {root}")
    if args.verbose:
        for p in emitted:
            print(f"  {p}")
    return 0


def _estimate_mem_words(name: str) -> int:
    g = build_plugin(name)
    ps = {p.key: p.idx for p in g.params}
    pdc_plan = analyze_pdc(g)
    ctx = JsfxEmitContext(graph=g, param_sliders=ps, mem=EelMemAllocator(0))
    if g.pdc_samples > 0:
        emit_bypass_ring(ctx.mem, g.pdc_samples, pdc_plan.has_dynamic_pdc)
    for node in g.nodes:
        get_op_handler(node.op).emit_jsfx(node, ctx)
    return int(ctx.mem.total_words)


def _cmd_inspect(args: argparse.Namespace) -> int:
    _load_plugins()
    g = build_plugin(args.name)
    entry = PLUGIN_REGISTRY[args.name]
    lti = fuse_lti_chains(g, enabled=True)
    env = batch_parallel_env_followers(g, lti, enabled=True)
    op_hist = Counter(n.op for n in g.nodes)
    mem_words = _estimate_mem_words(args.name)
    pdc_plan = analyze_pdc(g)
    top_ops = ", ".join(f"{k}:{v}" for k, v in op_hist.most_common(8))
    print(f"PLUGIN: {g.name} | domain={entry.domain} | js_path={g.js_path}")
    print(
        f"  sliders={len(g.params)} pdc={g.pdc_samples} dyn_pdc={pdc_plan.has_dynamic_pdc} sc={g.has_sidechain}"
    )
    print(f"  nodes={len(g.nodes)} mem_words={mem_words}")
    print(f"  lti_fusion: raw={lti.raw_lti_nodes} -> fused_rfft={lti.fused_rfft_count}")
    print(f"  env_batch : raw={env.raw_env_nodes} -> launches={env.batched_launches}")
    print(f"  ops ({len(op_hist)}): {top_ops}")
    if args.verbose:
        for p in g.params:
            print(
                f"    slider{p.idx}: {p.key} [{p.lo}, {p.hi}] def={p.default} learn={p.learnable}"
            )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    from dsp_graph._core_helpers import dsp_plugin_spec as dps

    _load_plugins()
    graphs = build_all_plugins()
    errors: list[str] = []
    used_ops: set[str] = set()
    collisions_total = 0

    for nm, g in sorted(graphs.items()):
        spec_key = f"alchemist/{nm}"
        if spec_key not in dps.DSP_PLUGIN_SPECS:
            errors.append(f"{nm}: missing DSP_PLUGIN_SPECS[{spec_key!r}]")
        else:
            ospec = dps.DSP_PLUGIN_SPECS[spec_key]
            gspec = g.to_plugin_spec()
            if len(gspec.sliders) != len(ospec.sliders):
                errors.append(f"{nm}: slider count {len(gspec.sliders)} != {len(ospec.sliders)}")
            else:
                for gs, os_ in zip(gspec.sliders, ospec.sliders):
                    if gs.idx != os_.idx or gs.key != os_.key:
                        errors.append(f"{nm}: slider {gs.idx} key {gs.key} != {os_.key}")
                        break
                    if abs(gs.min_val - os_.min_val) > 1e-4 or abs(gs.max_val - os_.max_val) > 1e-4:
                        errors.append(f"{nm}: slider {gs.key} bounds mismatch")
                        break
                    if abs(gs.default - os_.default) > 1e-4:
                        errors.append(f"{nm}: slider {gs.key} default mismatch")
                        break
        for n in g.nodes:
            used_ops.add(n.op)
            if n.op not in OP_REGISTRY:
                errors.append(f"{nm}: unregistered op {n.op!r}")
        src = emit_jsfx(g, strict_case_lint=False)
        cols = lint_eel_case_collisions(src)
        if cols:
            collisions_total += len(cols)
            errors.append(f"{nm}: EEL2 case collisions {cols}")

    unreg_ops = sorted(used_ops - set(OP_REGISTRY))
    dead_ops = sorted(set(list_ops()) - used_ops)
    status = "OK" if (not errors and not unreg_ops) else "FAIL"
    print(
        f"AUDIT {status}: plugins={len(graphs)} ops_used={len(used_ops)}/{len(OP_REGISTRY)} collisions={collisions_total} errors={len(errors)}"
    )
    if dead_ops:
        print(f"  unused_ops ({len(dead_ops)}): {', '.join(dead_ops)}")
    for err in errors[:10]:
        print(f"  ERR: {err}")
    if len(errors) > 10:
        print(f"  ... ({len(errors) - 10} more errors)")
    return 0 if status == "OK" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsp-graph", description="Dual-backend DSP DAG compiler CLI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List registered plugins")
    p_list.add_argument("--domain", default=None, help="Filter by plugin domain")
    p_list.add_argument("--verbose", action="store_true", help="Print full plugin table")
    p_list.set_defaults(func=_cmd_list)

    p_emit = sub.add_parser("emit", help="Emit REAPER .jsfx files")
    p_emit.add_argument("names", nargs="*", help="Plugin name(s) to emit")
    p_emit.add_argument("--all", action="store_true", help="Emit all registered plugins")
    p_emit.add_argument("--out-dir", default=None, help="Root jsfx output dir (default: jsfx)")
    p_emit.add_argument(
        "--check", action="store_true", help="Verify disk matches emitted bytes without writing"
    )
    p_emit.add_argument("--verbose", action="store_true", help="Print written paths")
    p_emit.set_defaults(func=_cmd_emit)

    p_insp = sub.add_parser("inspect", help="Inspect one plugin graph & compiler metrics")
    p_insp.add_argument("name", help="Plugin name")
    p_insp.add_argument("--verbose", action="store_true", help="Include slider list")
    p_insp.set_defaults(func=_cmd_inspect)

    p_audit = sub.add_parser("audit", help="Audit all registered plugins, specs, ops & EEL2 casing")
    p_audit.add_argument("--verbose", action="store_true", help="Verbose audit output")
    p_audit.set_defaults(func=_cmd_audit)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
