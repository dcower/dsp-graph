"""JSFX header parsing, synchronization, spec auditing, and recipe slider validation."""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dsp_graph.spec.models import DspPluginSpec, SliderSpec, _format_like
from dsp_graph.spec.registry import DSP_PLUGIN_SPECS

_SLIDER_RX = re.compile(
    r"^slider(\d+)\s*:\s*([^<\r\n]+)<([^,]+),([^,]+),([^>]+)>(.*)$", re.MULTILINE
)
_SLIDER_LINE_RX = re.compile(r"^slider(\d+)(\s*:\s*)([^<\r\n]+)<([^,]+),([^,]+),([^>]+)>(.*)$")
_DEFAULT_JSFX_ROOT = Path(__file__).resolve().parents[3] / "jsfx"


def resolve_jsfx_file(js_path: str, jsfx_root: Path | str | None = None) -> Path:
    """Resolve an ``alchemist/...`` JSFX path to its on-disk file."""
    root = Path(jsfx_root) if jsfx_root is not None else _DEFAULT_JSFX_ROOT
    direct = root / js_path
    if direct.is_file():
        return direct
    with_ext = root / f"{js_path}.jsfx"
    if with_ext.is_file():
        return with_ext
    raise FileNotFoundError(f"JSFX file not found for {js_path!r} under {root}")


def parse_jsfx_header(jsfx_file: Path | str) -> list[SliderSpec]:
    """Parse all ``sliderN:default<min,max,step...>label`` declarations from a JSFX file."""
    p = Path(jsfx_file)
    txt = p.read_text(encoding="utf-8", errors="replace")
    parsed: list[SliderSpec] = []
    for m in _SLIDER_RX.finditer(txt):
        idx = int(m.group(1))
        default = float(m.group(2).strip())
        min_val = float(m.group(3).strip())
        max_val = float(m.group(4).strip())
        label = m.group(6).strip() or f"slider{idx}"
        parsed.append(
            SliderSpec(idx=idx, name=label, min_val=min_val, max_val=max_val, default=default)
        )
    parsed.sort(key=lambda s: s.idx)
    if not parsed:
        raise ValueError(f"No sliderN: declarations found in JSFX {p}")
    idxs = [s.idx for s in parsed]
    if idxs != list(range(1, len(parsed) + 1)):
        raise ValueError(f"Non-contiguous JSFX slider indices in {p}: {idxs}")
    return parsed


def sync_jsfx_header_file(
    spec_obj: DspPluginSpec,
    *,
    jsfx_root: Path | str | None = None,
    dry_run: bool = True,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Sync ``sliderN:def<min,max,step>`` lines in the ``.jsfx`` file from ``spec_obj``."""
    fpath = resolve_jsfx_file(spec_obj.js_path, jsfx_root=jsfx_root)
    raw_text = fpath.read_text(encoding="utf-8", errors="replace")
    lines = raw_text.splitlines(keepends=True)
    by_idx = {s.idx: s for s in spec_obj.sliders}
    found_idxs: set[int] = set()
    diffs: list[dict[str, Any]] = []
    new_lines: list[str] = []

    for raw_line in lines:
        if raw_line.endswith("\r\n"):
            body, eol = raw_line[:-2], "\r\n"
        elif raw_line.endswith("\n"):
            body, eol = raw_line[:-1], "\n"
        else:
            body, eol = raw_line, ""

        m = _SLIDER_LINE_RX.match(body)
        if m is None:
            new_lines.append(raw_line)
            continue

        idx = int(m.group(1))
        if idx not in by_idx:
            raise ValueError(
                f"{spec_obj.js_path} ({fpath}): unexpected slider{idx} not in DspPluginSpec"
            )
        found_idxs.add(idx)
        spec = by_idx[idx]
        colon, old_def, old_min, old_max, old_step, old_tail = (
            m.group(2),
            m.group(3),
            m.group(4),
            m.group(5),
            m.group(6),
            m.group(7),
        )

        new_def = (
            old_def
            if abs(float(old_def.strip()) - spec.default) <= tol
            else _format_like(spec.default, old_def)
        )
        new_min = (
            old_min
            if abs(float(old_min.strip()) - spec.min_val) <= tol
            else _format_like(spec.min_val, old_min)
        )
        new_max = (
            old_max
            if abs(float(old_max.strip()) - spec.max_val) <= tol
            else _format_like(spec.max_val, old_max)
        )

        if "//" in old_tail:
            label_part, comment_rest = old_tail.split("//", 1)
            comment_suffix = "//" + comment_rest
        else:
            label_part, comment_suffix = old_tail, ""

        if label_part.strip().lower() == spec.name.strip().lower():
            new_tail = old_tail
        else:
            lead_ws = label_part[: len(label_part) - len(label_part.lstrip())]
            trail_ws = label_part[len(label_part.rstrip()) :] if comment_suffix else ""
            new_tail = f"{lead_ws}{spec.name}{trail_ws}{comment_suffix}"

        new_body = f"slider{idx}{colon}{new_def}<{new_min},{new_max},{old_step}>{new_tail}"
        if new_body != body:
            diffs.append({"slider": idx, "old": body, "new": new_body})
        new_lines.append(new_body + eol)

    missing = sorted(set(by_idx) - found_idxs)
    if missing:
        raise ValueError(
            f"{spec_obj.js_path} ({fpath}): missing sliderN lines in JSFX header: {missing}"
        )

    if diffs and not dry_run:
        fpath.write_text("".join(new_lines), encoding="utf-8")

    return {
        "js_path": spec_obj.js_path,
        "file": str(fpath),
        "dry_run": bool(dry_run),
        "changed": bool(diffs),
        "n_diffs": len(diffs),
        "diffs": diffs,
    }


def audit_jsfx_spec(
    spec: DspPluginSpec,
    *,
    jsfx_root: Path | str | None = None,
    tol: float = 1e-4,
) -> list[str]:
    """Audit one ``DspPluginSpec`` against its on-disk JSFX ``sliderN:`` header."""
    errors: list[str] = []
    try:
        fpath = resolve_jsfx_file(spec.js_path, jsfx_root=jsfx_root)
    except FileNotFoundError as exc:
        return [str(exc)]
    try:
        hdr = parse_jsfx_header(fpath)
    except ValueError as exc:
        return [str(exc)]
    if len(hdr) != len(spec.sliders):
        errors.append(f"{spec.js_path}: header slider count {len(hdr)} != spec {len(spec.sliders)}")
        return errors
    for h, s in zip(hdr, spec.sliders, strict=True):
        if h.idx != s.idx:
            errors.append(f"{spec.js_path}: slider idx mismatch header={h.idx} vs spec={s.idx}")
        if abs(h.min_val - s.min_val) > tol:
            errors.append(
                f"{spec.js_path} slider{s.idx} ({s.name}): min mismatch header={h.min_val} vs spec={s.min_val}"
            )
        if abs(h.max_val - s.max_val) > tol:
            errors.append(
                f"{spec.js_path} slider{s.idx} ({s.name}): max mismatch header={h.max_val} vs spec={s.max_val}"
            )
        if abs(h.default - s.default) > tol:
            errors.append(
                f"{spec.js_path} slider{s.idx} ({s.name}): default mismatch header={h.default} vs spec={s.default}"
            )
        if h.name.strip().lower() != s.name.strip().lower():
            errors.append(
                f"{spec.js_path} slider{s.idx}: name mismatch header={h.name!r} vs spec={s.name!r}"
            )
    return errors


def audit_all_jsfx_specs(
    *,
    jsfx_root: Path | str | None = None,
    specs: Mapping[str, DspPluginSpec] | None = None,
    ops: Sequence[Mapping[str, Any]] | None = None,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Audit every registered JSFX ``sliderN:`` header against its spec and optional ops."""
    reg = specs if specs is not None else DSP_PLUGIN_SPECS
    errors: list[str] = []
    sliders_checked = 0
    for spec in reg.values():
        sliders_checked += spec.n_sliders
        errors.extend(audit_jsfx_spec(spec, jsfx_root=jsfx_root, tol=tol))
    ops_checked = 0
    if ops is not None:
        jsfx_ops = [o for o in ops if o.get("op") == "insert_jsfx"]
        ops_checked = len(jsfx_ops)
        errors.extend(
            validate_recipe_ops_sliders(
                jsfx_ops,
                specs=reg,
                jsfx_root=jsfx_root,
                require_registered=True,
                tol=tol,
            )
        )
    return {
        "passed": len(errors) == 0,
        "plugins_checked": len(reg),
        "sliders_checked": sliders_checked,
        "ops_checked": ops_checked,
        "errors": errors,
    }


def sync_all_jsfx_headers(
    jsfx_root: Path | str | None = None,
    *,
    specs: Mapping[str, DspPluginSpec] | None = None,
    dry_run: bool = True,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Run ``sync_jsfx_header`` across every plugin in ``DSP_PLUGIN_SPECS``."""
    reg = specs if specs is not None else DSP_PLUGIN_SPECS
    results: list[dict[str, Any]] = []
    total_diffs = 0
    changed_files: list[str] = []
    for spec in reg.values():
        res = spec.sync_jsfx_header(jsfx_root=jsfx_root, dry_run=dry_run, tol=tol)
        results.append(res)
        total_diffs += int(res["n_diffs"])
        if res["changed"]:
            changed_files.append(spec.js_path)
    return {
        "dry_run": bool(dry_run),
        "plugins_checked": len(reg),
        "changed_plugins": len(changed_files),
        "total_diffs": total_diffs,
        "changed_files": changed_files,
        "results": results,
    }


def validate_recipe_ops_sliders(
    ops: Sequence[Mapping[str, Any]],
    *,
    specs: Mapping[str, DspPluginSpec] | None = None,
    jsfx_root: Path | str | None = None,
    require_registered: bool = False,
    tol: float = 1e-4,
) -> list[str]:
    """Verify every ``insert_jsfx`` op has in-bounds sliders matching its spec."""
    reg = specs if specs is not None else DSP_PLUGIN_SPECS
    errors: list[str] = []
    for idx_op, op in enumerate(ops):
        if op.get("op") != "insert_jsfx":
            continue
        jp = str(op.get("js_path", "")).strip()
        sliders = op.get("sliders")
        if not isinstance(sliders, Sequence) or isinstance(sliders, (str, bytes)):
            errors.append(
                f"op[{idx_op}] ({jp}): sliders must be a sequence, got {type(sliders).__name__}"
            )
            continue
        spec = reg.get(jp)
        if spec is not None:
            errors.extend(f"op[{idx_op}] {err}" for err in spec.validate_sliders(sliders, tol=tol))
        elif jp.startswith("alchemist/"):
            if require_registered:
                errors.append(
                    f"op[{idx_op}]: unregistered Alchemist JSFX {jp!r} missing from DSP_PLUGIN_SPECS"
                )
            else:
                try:
                    hdr = parse_jsfx_header(resolve_jsfx_file(jp, jsfx_root=jsfx_root))
                    tmp_spec = DspPluginSpec(js_path=jp, sliders=tuple(hdr))
                    errors.extend(
                        f"op[{idx_op}] {err}" for err in tmp_spec.validate_sliders(sliders, tol=tol)
                    )
                except (FileNotFoundError, ValueError) as exc:
                    errors.append(f"op[{idx_op}] ({jp}): {exc}")
    return errors


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone JSFX spec auditor and header sync argument parser."""
    ap = argparse.ArgumentParser(description="JSFX SSOT Spec Auditor & Header Sync CLI")
    ap.add_argument(
        "--sync-headers",
        action="store_true",
        help="Check or update sliderN headers in JSFX files from DSP_PLUGIN_SPECS",
    )
    ap.add_argument(
        "--apply", action="store_true", help="Write header updates in-place (default is dry-run)"
    )
    ap.add_argument(
        "--audit", action="store_true", help="Run full header<->spec audit across DSP_PLUGIN_SPECS"
    )
    ap.add_argument(
        "--jsfx-root",
        type=str,
        default=None,
        help="Optional JSFX root directory (defaults to jsfx/)",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """Run the standalone JSFX spec auditor or header sync CLI."""
    args = build_parser().parse_args(argv)
    if args.sync_headers:
        rep = sync_all_jsfx_headers(jsfx_root=args.jsfx_root, dry_run=not args.apply)
        mode = "apply" if args.apply else "dry-run"
        print(
            f"[dsp_plugin_spec] sync-headers ({mode}): plugins={rep['plugins_checked']} "
            f"changed={rep['changed_plugins']} diffs={rep['total_diffs']}"
        )
        for res in rep["results"]:
            for d in res["diffs"][:3]:
                print(f"  {res['js_path']} slider{d['slider']}: {d['old']} -> {d['new']}")
        return 0
    rep_a = audit_all_jsfx_specs(jsfx_root=args.jsfx_root)
    print(
        f"[dsp_plugin_spec] audit: passed={rep_a['passed']} plugins={rep_a['plugins_checked']} "
        f"sliders={rep_a['sliders_checked']} errors={len(rep_a['errors'])}"
    )
    for err in rep_a["errors"][:10]:
        print(f"  ERR: {err}")
    return 0 if rep_a["passed"] else 1


__all__ = [
    "audit_all_jsfx_specs",
    "audit_jsfx_spec",
    "build_parser",
    "main",
    "parse_jsfx_header",
    "resolve_jsfx_file",
    "sync_all_jsfx_headers",
    "sync_jsfx_header_file",
    "validate_recipe_ops_sliders",
]
