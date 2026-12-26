"""Direct time-domain FIR and Gardner Non-Uniform Partitioned Overlap-Add (NUPOLS) emitters.

Split out from `fir_conv.py` to keep both modules concise and maintainable:
- `emit_direct_fir_jsfx`: 0-PDC mirrored ring-buffer direct MAC FIR (optimal for `<= 32` taps,
  4x unrolled with zero wrap branches and L-only mono fast-path + ring sync).
- `plan_nupols_stages`: schedules power-of-2 Gardner non-uniform partitions (`2*B0 + 1*2B0 + ...`)
  at exact latency `pdc = B0`.
- `emit_nupols_jsfx`: shared `in_ring` + shared circular `ola` buffer NUPOLS emitter for long
  dual-mono IRs (`n_parts > 4`), cutting FFT/MAC work ~2-3x with bit-exact parity.
"""

from __future__ import annotations

from dataclasses import dataclass

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.ops.base import JsfxEmitContext
from dsp_graph.passes.eel_allocator import next_pow2


@dataclass(frozen=True)
class NupolsStage:
    """Single power-of-2 stage in a Gardner non-uniform partitioned convolver."""

    block_size: int
    ir_offset: int
    n_parts: int

    @property
    def n_fft(self) -> int:
        return 2 * self.block_size

    @property
    def stride(self) -> int:
        return 4 * self.block_size


def plan_nupols_stages(
    n_taps: int, base_block: int, *, max_stage_block: int = 2048
) -> tuple[NupolsStage, ...]:
    """Compute a causal Gardner NUPOLS partition schedule covering `[0, n_taps)` at `pdc = base_block`."""
    stages: list[NupolsStage] = [NupolsStage(block_size=base_block, ir_offset=0, n_parts=2)]
    cur = 2 * base_block
    prev_b = base_block
    cap = max(base_block, min(max_stage_block, 2048))
    while cur < n_taps:
        next_b = min(prev_b * 2, cap)
        rem = n_taps - cur
        if rem <= next_b:
            stages.append(NupolsStage(block_size=next_b, ir_offset=cur, n_parts=1))
            break
        if 2 * next_b > cap:
            n_p = (rem + next_b - 1) // next_b
            stages.append(NupolsStage(block_size=next_b, ir_offset=cur, n_parts=n_p))
            break
        if rem <= (3 * next_b) // 2:
            stages.append(NupolsStage(block_size=next_b, ir_offset=cur, n_parts=2))
            break
        stages.append(NupolsStage(block_size=next_b, ir_offset=cur, n_parts=1))
        cur += next_b
        prev_b = next_b
    return tuple(stages)


def _emit_rev_taps_init(h_base: int, taps: tuple[float, ...], n_pad: int) -> list[str]:
    """Emit `@init` assignments storing reversed zero-padded taps for forward 4x-unrolled MAC."""
    lines: list[str] = []
    padded = list(taps) + [0.0] * (n_pad - len(taps))
    rev = list(reversed(padded))
    chunk: list[str] = []
    for k, v in enumerate(rev):
        if v != 0.0:
            chunk.append(f"0[{h_base + k}]={fmt_num(v)};")
            if len(chunk) >= 8:
                lines.append(" ".join(chunk))
                chunk = []
    if chunk:
        lines.append(" ".join(chunk))
    return lines


def _emit_const_unrolled_direct_fir(
    nid: str,
    il: str,
    ir: str,
    taps_l: tuple[float, ...],
    taps_r: tuple[float, ...] | None,
    ctx: JsfxEmitContext,
) -> tuple[str, str]:
    """Emit zero-memory scalar shift-register constant-unrolled FIR (`<= 24` taps, `pdc = 0`)."""
    n_taps = max(len(taps_l), len(taps_r) if taps_r is not None else 0)
    ol, or_ = f"fir_{nid}_l", f"fir_{nid}_r"
    zl = [f"{nid}_zl{k}" for k in range(1, n_taps)]
    zr = [f"{nid}_zr{k}" for k in range(1, n_taps)]
    if zl:
        ctx.init_clr.append(" ".join(f"{v}=0;" for v in zl))
        ctx.init_clr.append(" ".join(f"{v}=0;" for v in zr))

    def _dot_expr(x_var: str, z_vars: list[str], taps: tuple[float, ...]) -> str:
        terms: list[str] = []
        for k, v in enumerate(taps):
            if v == 0.0:
                continue
            src = x_var if k == 0 else z_vars[k - 1]
            terms.append(f"{fmt_num(v)}*{src}")
        return " + ".join(terms) if terms else "0.0"

    def _shift_line(x_var: str, z_vars: list[str]) -> str:
        if not z_vars:
            return ""
        parts = [f"{z_vars[k]}={z_vars[k - 1]};" for k in range(len(z_vars) - 1, 0, -1)]
        parts.append(f"{z_vars[0]}={x_var};")
        return "  " + " ".join(parts)

    t_r = taps_l if taps_r is None else taps_r
    ctx.sample_lines.append(f"  {ol} = {_dot_expr(il, zl, taps_l)};")
    ctx.sample_lines.append(f"  {or_} = {_dot_expr(ir, zr, t_r)};")
    sl = _shift_line(il, zl)
    sr_ln = _shift_line(ir, zr)
    if sl:
        ctx.sample_lines.append(sl)
        ctx.sample_lines.append(sr_ln)

    if taps_r is None and ctx.emit_mono_fastpath:
        ctx.mono_sample_lines.append(f"  {ol} = {_dot_expr(il, zl, taps_l)};")
        if sl:
            ctx.mono_sample_lines.append(sl)
            ctx.sync_lr_lines.append(" ".join(f"{rv}={lv};" for lv, rv in zip(zl, zr, strict=True)))
    return ol, or_


def emit_direct_fir_jsfx(
    nid: str,
    il: str,
    ir: str,
    taps_l: tuple[float, ...],
    taps_r: tuple[float, ...] | None,
    ctx: JsfxEmitContext,
) -> tuple[str, str]:
    """Emit 0-PDC direct time-domain FIR (scalar shift-register `<= 24` taps, mirrored ring above)."""
    max_len = max(len(taps_l), len(taps_r) if taps_r is not None else 0)
    if max_len <= 24:
        return _emit_const_unrolled_direct_fir(nid, il, ir, taps_l, taps_r, ctx)
    n_pad = ((max_len + 3) // 4) * 4
    n_q = n_pad // 4
    ol, or_ = f"fir_{nid}_l", f"fir_{nid}_r"
    ctx.init_clr.append(f"{nid}_wp = 0;")

    if taps_r is None:
        h_base = ctx.mem.alloc(n_pad, avoid_64k_cross=True)
        rb_l = ctx.mem.alloc(2 * n_pad, avoid_64k_cross=True)
        rb_r = ctx.mem.alloc(2 * n_pad, avoid_64k_cross=True)
        ctx.extra_init_lines.extend(_emit_rev_taps_init(h_base, taps_l, n_pad))

        ctx.sample_lines.extend(
            [
                f"  0[{rb_l} + {nid}_wp] = {il}; 0[{rb_l + n_pad} + {nid}_wp] = {il};",
                f"  0[{rb_r} + {nid}_wp] = {ir}; 0[{rb_r + n_pad} + {nid}_wp] = {ir};",
                f"  {ol} = 0.0; {or_} = 0.0;",
                f"  {nid}_hp = {h_base}; {nid}_rl = {rb_l + 1} + {nid}_wp; {nid}_rr = {rb_r + 1} + {nid}_wp;",
                f"  loop({n_q},",
                f"    {nid}_h0 = {nid}_hp[0]; {nid}_h1 = {nid}_hp[1]; {nid}_h2 = {nid}_hp[2]; {nid}_h3 = {nid}_hp[3];",
                f"    {ol} += {nid}_h0*{nid}_rl[0] + {nid}_h1*{nid}_rl[1] + {nid}_h2*{nid}_rl[2] + {nid}_h3*{nid}_rl[3];",
                f"    {or_} += {nid}_h0*{nid}_rr[0] + {nid}_h1*{nid}_rr[1] + {nid}_h2*{nid}_rr[2] + {nid}_h3*{nid}_rr[3];",
                f"    {nid}_hp += 4; {nid}_rl += 4; {nid}_rr += 4;",
                "  );",
                f"  {nid}_wp += 1; {nid}_wp >= {n_pad} ? {nid}_wp = 0;",
            ]
        )
        if ctx.emit_mono_fastpath:
            ctx.mono_sample_lines.extend(
                [
                    f"  0[{rb_l} + {nid}_wp] = {il}; 0[{rb_l + n_pad} + {nid}_wp] = {il};",
                    f"  {ol} = 0.0;",
                    f"  {nid}_hp = {h_base}; {nid}_rl = {rb_l + 1} + {nid}_wp;",
                    f"  loop({n_q},",
                    f"    {ol} += {nid}_hp[0]*{nid}_rl[0] + {nid}_hp[1]*{nid}_rl[1] + {nid}_hp[2]*{nid}_rl[2] + {nid}_hp[3]*{nid}_rl[3];",
                    f"    {nid}_hp += 4; {nid}_rl += 4;",
                    "  );",
                    f"  {nid}_wp += 1; {nid}_wp >= {n_pad} ? {nid}_wp = 0;",
                ]
            )
            ctx.sync_lr_lines.append(f"memcpy({rb_r}, {rb_l}, {2 * n_pad});")
        return ol, or_

    hl_base = ctx.mem.alloc(n_pad, avoid_64k_cross=True)
    hr_base = ctx.mem.alloc(n_pad, avoid_64k_cross=True)
    rb_l = ctx.mem.alloc(2 * n_pad, avoid_64k_cross=True)
    rb_r = ctx.mem.alloc(2 * n_pad, avoid_64k_cross=True)
    ctx.extra_init_lines.extend(_emit_rev_taps_init(hl_base, taps_l, n_pad))
    ctx.extra_init_lines.extend(_emit_rev_taps_init(hr_base, taps_r, n_pad))
    ctx.sample_lines.extend(
        [
            f"  0[{rb_l} + {nid}_wp] = {il}; 0[{rb_l + n_pad} + {nid}_wp] = {il};",
            f"  0[{rb_r} + {nid}_wp] = {ir}; 0[{rb_r + n_pad} + {nid}_wp] = {ir};",
            f"  {ol} = 0.0; {or_} = 0.0;",
            f"  {nid}_hl = {hl_base}; {nid}_hr = {hr_base};",
            f"  {nid}_rl = {rb_l + 1} + {nid}_wp; {nid}_rr = {rb_r + 1} + {nid}_wp;",
            f"  loop({n_q},",
            f"    {ol} += {nid}_hl[0]*{nid}_rl[0] + {nid}_hl[1]*{nid}_rl[1] + {nid}_hl[2]*{nid}_rl[2] + {nid}_hl[3]*{nid}_rl[3];",
            f"    {or_} += {nid}_hr[0]*{nid}_rr[0] + {nid}_hr[1]*{nid}_rr[1] + {nid}_hr[2]*{nid}_rr[2] + {nid}_hr[3]*{nid}_rr[3];",
            f"    {nid}_hl += 4; {nid}_hr += 4; {nid}_rl += 4; {nid}_rr += 4;",
            "  );",
            f"  {nid}_wp += 1; {nid}_wp >= {n_pad} ? {nid}_wp = 0;",
        ]
    )
    return ol, or_


def _emit_stage_ir_init(taps: tuple[float, ...], stage: NupolsStage, h_base: int) -> list[str]:
    """Emit `@init` FFT precomputation for one NUPOLS stage."""
    lines: list[str] = []
    inv_n = fmt_num(1.0 / float(stage.n_fft))
    n_taps = len(taps)
    for p in range(stage.n_parts):
        p_base = h_base + p * stage.stride
        start = stage.ir_offset + p * stage.block_size
        end = min(start + stage.block_size, n_taps)
        chunk: list[str] = []
        for k in range(max(0, end - start)):
            v = taps[start + k]
            if v != 0.0:
                chunk.append(f"0[{p_base + 2 * k}]={fmt_num(v)};")
                if len(chunk) >= 8:
                    lines.append(" ".join(chunk))
                    chunk = []
        if chunk:
            lines.append(" ".join(chunk))
        lines.append(
            f"fft({p_base}, {stage.n_fft}); "
            f"_fi = 0; loop({stage.stride}, 0[{p_base} + _fi] *= {inv_n}; _fi += 1;);"
        )
    return lines


def _emit_ola_add_lines(
    nid: str,
    src_buf: int,
    ola_base: int,
    ola_n: int,
    ola_mask: int,
    offset: int,
    n_complex: int,
    indent: str,
) -> list[str]:
    """Add `n_complex` complex pairs from `src_buf` into circular `ola_base` at `(gp + offset) & mask`."""
    return [
        f"{indent}{nid}_wp = ({nid}_gp + {offset}) & {ola_mask};",
        f"{indent}{nid}_c1 = min({n_complex}, {ola_n} - {nid}_wp);",
        f"{indent}{nid}_op = {ola_base} + 2 * {nid}_wp; {nid}_sp = {src_buf};",
        f"{indent}loop({nid}_c1 * 0.5,",
        f"{indent}  {nid}_op[0] += {nid}_sp[0]; {nid}_op[1] += {nid}_sp[1];",
        f"{indent}  {nid}_op[2] += {nid}_sp[2]; {nid}_op[3] += {nid}_sp[3];",
        f"{indent}  {nid}_op += 4; {nid}_sp += 4;",
        f"{indent});",
        f"{indent}{nid}_c2 = {n_complex} - {nid}_c1;",
        f"{indent}{nid}_c2 > 0 ? (",
        f"{indent}  {nid}_op = {ola_base};",
        f"{indent}  loop({nid}_c2 * 0.5,",
        f"{indent}    {nid}_op[0] += {nid}_sp[0]; {nid}_op[1] += {nid}_sp[1];",
        f"{indent}    {nid}_op[2] += {nid}_sp[2]; {nid}_op[3] += {nid}_sp[3];",
        f"{indent}    {nid}_op += 4; {nid}_sp += 4;",
        f"{indent}  );",
        f"{indent});",
    ]


def emit_nupols_jsfx(
    nid: str,
    il: str,
    ir: str,
    taps_l: tuple[float, ...],
    base_block: int,
    ctx: JsfxEmitContext,
) -> tuple[str, str]:
    """Emit dual-mono complex-packed Gardner NUPOLS (`pdc = base_block`) with shared OLA ring."""
    stages = plan_nupols_stages(len(taps_l), base_block)
    max_b = max(s.block_size for s in stages)
    in_n = max_b
    in_mask = in_n - 1
    max_future = max((s.ir_offset - s.block_size + base_block) + 2 * s.block_size for s in stages)
    ola_n = next_pow2(max(4 * max_b, max_future + 1))
    ola_mask = ola_n - 1

    in_ring = ctx.mem.alloc(2 * in_n, avoid_64k_cross=True)
    ola_base = ctx.mem.alloc(2 * ola_n, avoid_64k_cross=True)
    tmp_base = ctx.mem.alloc(4 * max_b, avoid_64k_cross=True)
    multi_max_b = max((s.block_size for s in stages if s.n_parts > 1), default=0)
    acc_base = ctx.mem.alloc(4 * multi_max_b, avoid_64k_cross=True) if multi_max_b > 0 else 0

    stage_mem: list[tuple[int, int]] = []
    for idx, st in enumerate(stages):
        h_b = ctx.mem.alloc(st.n_parts * st.stride, avoid_64k_cross=True)
        fdl_b = ctx.mem.alloc(st.n_parts * st.stride, avoid_64k_cross=True) if st.n_parts > 1 else 0
        ctx.extra_init_lines.extend(_emit_stage_ir_init(taps_l, st, h_b))
        if st.n_parts > 1:
            ctx.init_clr.append(f"{nid}_f{idx} = 0;")
        stage_mem.append((h_b, fdl_b))
    ctx.init_clr.append(f"{nid}_gp = 0;")

    ol, or_ = f"fir_{nid}_l", f"fir_{nid}_r"

    def _body(xl: str, xr: str) -> list[str]:
        out: list[str] = [
            f"  {nid}_ro = {ola_base} + 2 * {nid}_gp;",
            f"  {ol} = 0[{nid}_ro]; {or_} = 0[{nid}_ro + 1];",
            f"  0[{nid}_ro] = 0.0; 0[{nid}_ro + 1] = 0.0;",
            f"  {nid}_ip = {in_ring} + 2 * ({nid}_gp & {in_mask});",
            f"  0[{nid}_ip] = {xl}; 0[{nid}_ip + 1] = {xr};",
            f"  {nid}_gp = ({nid}_gp + 1) & {ola_mask};",
        ]
        # Nest power-of-2 stage triggers so 127/128 samples take only ONE branch!
        for idx, (st, (h_b, fdl_b)) in enumerate(zip(stages, stage_mem, strict=True)):
            ind = "  " * (idx + 1)
            in_ind = ind + "  "
            b_s, n_fft, stride = st.block_size, st.n_fft, st.stride
            offset = st.ir_offset - b_s + base_block
            out.append(f"{ind}({nid}_gp & {b_s - 1}) == 0 ? (")
            out.append(
                f"{in_ind}{nid}_is = {in_ring} + 2 * (({nid}_gp + {in_n - b_s}) & {in_mask});"
            )
            if st.n_parts == 1:
                out.extend(
                    [
                        f"{in_ind}memcpy({tmp_base}, {nid}_is, {2 * b_s});",
                        f"{in_ind}memset({tmp_base + 2 * b_s}, 0.0, {2 * b_s});",
                        f"{in_ind}fft({tmp_base}, {n_fft});",
                        f"{in_ind}convolve_c({tmp_base}, {h_b}, {n_fft});",
                        f"{in_ind}ifft({tmp_base}, {n_fft});",
                    ]
                )
                src_buf = tmp_base
            elif st.n_parts == 2:
                n_q = stride // 4
                out.extend(
                    [
                        f"{in_ind}{nid}_cur = {fdl_b} + {nid}_f{idx} * {stride};",
                        f"{in_ind}memcpy({nid}_cur, {nid}_is, {2 * b_s});",
                        f"{in_ind}memset({nid}_cur + {2 * b_s}, 0.0, {2 * b_s});",
                        f"{in_ind}fft({nid}_cur, {n_fft});",
                        f"{in_ind}memcpy({acc_base}, {nid}_cur, {stride});",
                        f"{in_ind}convolve_c({acc_base}, {h_b}, {n_fft});",
                        f"{in_ind}memcpy({tmp_base}, {fdl_b} + (1 - {nid}_f{idx}) * {stride}, {stride});",
                        f"{in_ind}convolve_c({tmp_base}, {h_b + stride}, {n_fft});",
                        f"{in_ind}{nid}_ap = {acc_base}; {nid}_tp = {tmp_base};",
                        f"{in_ind}loop({n_q},",
                        f"{in_ind}  {nid}_ap[0] += {nid}_tp[0]; {nid}_ap[1] += {nid}_tp[1];",
                        f"{in_ind}  {nid}_ap[2] += {nid}_tp[2]; {nid}_ap[3] += {nid}_tp[3];",
                        f"{in_ind}  {nid}_ap += 4; {nid}_tp += 4;",
                        f"{in_ind});",
                        f"{in_ind}ifft({acc_base}, {n_fft});",
                        f"{in_ind}{nid}_f{idx} = 1 - {nid}_f{idx};",
                    ]
                )
                src_buf = acc_base
            else:
                n_q = stride // 4
                out.extend(
                    [
                        f"{in_ind}{nid}_cur = {fdl_b} + {nid}_f{idx} * {stride};",
                        f"{in_ind}memcpy({nid}_cur, {nid}_is, {2 * b_s});",
                        f"{in_ind}memset({nid}_cur + {2 * b_s}, 0.0, {2 * b_s});",
                        f"{in_ind}fft({nid}_cur, {n_fft});",
                        f"{in_ind}memset({acc_base}, 0.0, {stride});",
                        f"{in_ind}{nid}_p = 0;",
                        f"{in_ind}loop({st.n_parts},",
                        f"{in_ind}  {nid}_si = {nid}_f{idx} - {nid}_p; {nid}_si < 0 ? {nid}_si += {st.n_parts};",
                        f"{in_ind}  memcpy({tmp_base}, {fdl_b} + {nid}_si * {stride}, {stride});",
                        f"{in_ind}  convolve_c({tmp_base}, {h_b} + {nid}_p * {stride}, {n_fft});",
                        f"{in_ind}  {nid}_ap = {acc_base}; {nid}_tp = {tmp_base};",
                        f"{in_ind}  loop({n_q},",
                        f"{in_ind}    {nid}_ap[0] += {nid}_tp[0]; {nid}_ap[1] += {nid}_tp[1];",
                        f"{in_ind}    {nid}_ap[2] += {nid}_tp[2]; {nid}_ap[3] += {nid}_tp[3];",
                        f"{in_ind}    {nid}_ap += 4; {nid}_tp += 4;",
                        f"{in_ind}  );",
                        f"{in_ind}  {nid}_p += 1;",
                        f"{in_ind});",
                        f"{in_ind}ifft({acc_base}, {n_fft});",
                        f"{in_ind}{nid}_f{idx} += 1; {nid}_f{idx} >= {st.n_parts} ? {nid}_f{idx} = 0;",
                    ]
                )
                src_buf = acc_base
            out.extend(
                _emit_ola_add_lines(
                    nid, src_buf, ola_base, ola_n, ola_mask, offset, 2 * b_s, in_ind
                )
            )
        out.extend("  " * (idx + 1) + ");" for idx in range(len(stages) - 1, -1, -1))
        return out

    ctx.sample_lines.extend(_body(il, ir))
    if ctx.emit_mono_fastpath:
        ctx.mono_sample_lines.extend(_body(il, il))
    return ol, or_
