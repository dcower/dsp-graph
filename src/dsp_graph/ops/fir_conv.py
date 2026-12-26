"""Smart 3-tier FIR convolution op (`FirConv`) and `FirConvBuilderMixin`.

Executes exact linear FIR convolution in O(N log N) via FFT multiplication in PyTorch
(fully LTI-fusable with adjacent `SVF`, `AnalogBiquad`, and `ToneStack` nodes, and
differentiable w.r.t. all upstream audio and downstream parameters) and automatically
selects the optimal EEL2 JSFX backend by IR length and latency budget:
- Direct 4x-unrolled time-domain FIR (`block_size == 0`, or auto for `<= 32` taps, `pdc = 0`)
- Uniform Partitioned Overlap-Add UPOLA (`n_parts <= 4` or true-stereo, `pdc = block_size`)
- Gardner Non-Uniform Partitioned Overlap-Add NUPOLS (`n_parts > 4`, dual-mono, `pdc = block_size`)
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from dsp_graph.core.expr_lower import fmt_num
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.registry import register_op
from dsp_graph.ops._fir_nupols import emit_direct_fir_jsfx, emit_nupols_jsfx
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.filters_lti import _eval_lti_standalone
from dsp_graph.passes.eel_allocator import next_pow2


def _normalize_taps(taps: Sequence[float], label: str) -> tuple[float, ...]:
    vals = tuple(float(v) for v in taps)
    if not vals:
        raise ValueError(f"FirConv {label} must contain at least 1 tap")
    if len(vals) > 8192:
        raise ValueError(f"FirConv {label} length {len(vals)} exceeds maximum 8192 taps")
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"FirConv {label} contains non-finite tap: {v!r}")
    return vals


def _emit_ir_init_lines(
    buf_expr: str,
    taps: tuple[float, ...],
    b_size: int,
    n_fft: int,
    n_parts: int,
    h_base: int,
) -> list[str]:
    """Emit compact EEL2 `@init` code loading FIR partitions and precomputing scaled FFTs."""
    lines: list[str] = []
    inv_n = fmt_num(1.0 / float(n_fft))
    stride = 2 * n_fft
    n_taps = len(taps)
    for p in range(n_parts):
        p_base = h_base + p * stride
        start = p * b_size
        end = min(start + b_size, n_taps)
        # Write non-zero taps into real slots (2*k) of partition buffer
        chunk: list[str] = []
        for k in range(end - start):
            v = taps[start + k]
            if v != 0.0:
                chunk.append(f"{buf_expr}[{p_base + 2 * k}]={fmt_num(v)};")
                if len(chunk) >= 8:
                    lines.append(" ".join(chunk))
                    chunk = []
        if chunk:
            lines.append(" ".join(chunk))
        lines.append(
            f"fft({p_base}, {n_fft}); "
            f"_fi = 0; loop({stride}, {buf_expr}[{p_base} + _fi] *= {inv_n}; _fi += 1;);"
        )
    return lines


def emit_upola_dual_mono_sample_lines(
    nid: str,
    xl: str,
    xr: str,
    b_size: int,
    n_fft: int,
    n_parts: int,
    stride: int,
    h_base: int,
    fdl_base: int,
    acc_base: int,
    tmp_base: int,
    in_base: int,
    out_base: int,
    ov_base: int,
    ol: str,
    or_: str,
) -> list[str]:
    """Emit dual-mono complex-packed UPOLA `@sample` lines using pre-FFT'd partitions at `h_base`."""
    n_q = stride // 4
    return [
        f"  {ol} = 0[{out_base} + 2 * {nid}_pos]; {or_} = 0[{out_base} + 2 * {nid}_pos + 1];",
        f"  0[{in_base} + 2 * {nid}_pos] = {xl}; 0[{in_base} + 2 * {nid}_pos + 1] = {xr};",
        f"  {nid}_pos += 1;",
        f"  {nid}_pos >= {b_size} ? (",
        f"    {nid}_cur = {fdl_base} + {nid}_fdl * {stride};",
        f"    memcpy({nid}_cur, {in_base}, {2 * b_size});",
        f"    memset({nid}_cur + {2 * b_size}, 0.0, {2 * b_size});",
        f"    fft({nid}_cur, {n_fft});",
        f"    memset({acc_base}, 0.0, {stride});",
        f"    {nid}_p = 0;",
        f"    loop({n_parts},",
        f"      {nid}_si = {nid}_fdl - {nid}_p; {nid}_si < 0 ? {nid}_si += {n_parts};",
        f"      {nid}_xp = {fdl_base} + {nid}_si * {stride};",
        f"      {nid}_hp = {h_base} + {nid}_p * {stride};",
        f"      memcpy({tmp_base}, {nid}_xp, {stride});",
        f"      convolve_c({tmp_base}, {nid}_hp, {n_fft});",
        f"      {nid}_ap = {acc_base}; {nid}_tp = {tmp_base};",
        f"      loop({n_q},",
        f"        {nid}_ap[0] += {nid}_tp[0]; {nid}_ap[1] += {nid}_tp[1];",
        f"        {nid}_ap[2] += {nid}_tp[2]; {nid}_ap[3] += {nid}_tp[3];",
        f"        {nid}_ap += 4; {nid}_tp += 4;",
        "      );",
        f"      {nid}_p += 1;",
        "    );",
        f"    ifft({acc_base}, {n_fft});",
        f"    {nid}_k = 0;",
        f"    loop({2 * b_size},",
        f"      0[{out_base} + {nid}_k] = 0[{acc_base} + {nid}_k] + 0[{ov_base} + {nid}_k];",
        f"      0[{ov_base} + {nid}_k] = 0[{acc_base} + {2 * b_size} + {nid}_k];",
        f"      {nid}_k += 1;",
        "    );",
        f"    {nid}_fdl += 1; {nid}_fdl >= {n_parts} ? {nid}_fdl = 0;",
        f"    {nid}_pos = 0;",
        "  );",
    ]


@register_op("FirConv")
class FirConvHandler(BaseOpHandler):
    """Exact linear FIR convolution (FFT in PyTorch, UPOLA FFT in EEL2 JSFX)."""

    def is_lti_chainable(self, node: DspNode) -> bool:
        return node.attr("taps_r") is None

    def is_static_lti(self, node: DspNode) -> bool:
        return node.attr("taps_r") is None

    def extra_fft_tail(self, node: DspNode, ctx: TorchLowerContext) -> int:
        del ctx
        taps_l: tuple[float, ...] = node.attr("taps")
        taps_r: tuple[float, ...] | None = node.attr("taps_r")
        return max(len(taps_l), len(taps_r) if taps_r is not None else 0)

    def torch_freqz(
        self,
        node: DspNode,
        n_fft: int,
        ctx: TorchLowerContext,
        *,
        sr_override: float | None = None,
    ) -> torch.Tensor:
        del sr_override
        taps: tuple[float, ...] = node.attr("taps")
        h = torch.tensor(taps, dtype=torch.float32, device=ctx.device)
        return torch.fft.rfft(h, n=n_fft)

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        taps_r = node.attr("taps_r")
        if taps_r is None:
            _eval_lti_standalone(self, node, ctx)
            return
        sig = ctx.get_sig(node.inputs[0])
        taps_l: tuple[float, ...] = node.attr("taps")
        h_l = torch.tensor(taps_l, dtype=torch.float32, device=ctx.device)
        h_r = torch.tensor(taps_r, dtype=torch.float32, device=ctx.device)
        n_fft = max(
            ctx.n_fft, 1 << (sig.shape[-1] + max(len(taps_l), len(taps_r)) - 1).bit_length()
        )
        hl_f = torch.fft.rfft(h_l, n=n_fft)
        hr_f = torch.fft.rfft(h_r, n=n_fft)
        H = torch.stack([hl_f, hr_f], dim=0).unsqueeze(0)
        X = torch.fft.rfft(sig.to(torch.float32), n=n_fft, dim=-1)
        y = torch.fft.irfft(X * H, n=n_fft, dim=-1)[..., : sig.shape[-1]]
        ctx.set_out(node, y.to(sig.dtype))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        nid = node.id
        taps_l: tuple[float, ...] = node.attr("taps")
        taps_r: tuple[float, ...] | None = node.attr("taps_r")
        b_size = int(node.attr("block_size"))

        if b_size == 0:
            ctx.set_vars(node, emit_direct_fir_jsfx(nid, il, ir, taps_l, taps_r, ctx))
            return

        n_fft = 2 * b_size
        stride = 2 * n_fft
        max_len = max(len(taps_l), len(taps_r) if taps_r is not None else 0)
        n_parts = max(1, (max_len + b_size - 1) // b_size)

        if taps_r is None and n_parts > 4:
            ctx.set_vars(node, emit_nupols_jsfx(nid, il, ir, taps_l, b_size, ctx))
            return

        if taps_r is None:
            # Dual-mono IR: complex-pack (xL + j*xR) * h = (xL*h) + j*(xR*h) in ONE FFT!
            h_base = ctx.mem.alloc(n_parts * stride, avoid_64k_cross=True)
            fdl_base = ctx.mem.alloc(n_parts * stride, avoid_64k_cross=True)
            acc_base = ctx.mem.alloc(stride, avoid_64k_cross=True)
            tmp_base = ctx.mem.alloc(stride, avoid_64k_cross=True)
            in_base = ctx.mem.alloc(2 * b_size, avoid_64k_cross=True)
            out_base = ctx.mem.alloc(2 * b_size, avoid_64k_cross=True)
            ov_base = ctx.mem.alloc(2 * b_size, avoid_64k_cross=True)

            ctx.extra_init_lines.extend(
                _emit_ir_init_lines("0", taps_l, b_size, n_fft, n_parts, h_base)
            )
            ctx.init_clr.append(f"{nid}_pos = 0; {nid}_fdl = 0;")

            ol, or_ = f"fir_{nid}_l", f"fir_{nid}_r"
            ctx.sample_lines.extend(
                emit_upola_dual_mono_sample_lines(
                    nid,
                    il,
                    ir,
                    b_size,
                    n_fft,
                    n_parts,
                    stride,
                    h_base,
                    fdl_base,
                    acc_base,
                    tmp_base,
                    in_base,
                    out_base,
                    ov_base,
                    ol,
                    or_,
                )
            )
            if ctx.emit_mono_fastpath:
                ctx.mono_sample_lines.extend(
                    emit_upola_dual_mono_sample_lines(
                        nid,
                        il,
                        il,
                        b_size,
                        n_fft,
                        n_parts,
                        stride,
                        h_base,
                        fdl_base,
                        acc_base,
                        tmp_base,
                        in_base,
                        out_base,
                        ov_base,
                        ol,
                        or_,
                    )
                )
            ctx.set_vars(node, (ol, or_))
            return

        # True-stereo distinct L/R IRs: run two independent real-input UPOLA chains
        hl_base = ctx.mem.alloc(n_parts * stride, avoid_64k_cross=True)
        hr_base = ctx.mem.alloc(n_parts * stride, avoid_64k_cross=True)
        fdl_l = ctx.mem.alloc(n_parts * stride, avoid_64k_cross=True)
        fdl_r = ctx.mem.alloc(n_parts * stride, avoid_64k_cross=True)
        acc_l = ctx.mem.alloc(stride, avoid_64k_cross=True)
        acc_r = ctx.mem.alloc(stride, avoid_64k_cross=True)
        tmp_base = ctx.mem.alloc(stride, avoid_64k_cross=True)
        in_l = ctx.mem.alloc(b_size, avoid_64k_cross=True)
        in_r = ctx.mem.alloc(b_size, avoid_64k_cross=True)
        out_l = ctx.mem.alloc(b_size, avoid_64k_cross=True)
        out_r = ctx.mem.alloc(b_size, avoid_64k_cross=True)
        ov_l = ctx.mem.alloc(b_size, avoid_64k_cross=True)
        ov_r = ctx.mem.alloc(b_size, avoid_64k_cross=True)

        ctx.extra_init_lines.extend(
            _emit_ir_init_lines("0", taps_l, b_size, n_fft, n_parts, hl_base)
        )
        ctx.extra_init_lines.extend(
            _emit_ir_init_lines("0", taps_r, b_size, n_fft, n_parts, hr_base)
        )
        ctx.init_clr.append(f"{nid}_pos = 0; {nid}_fdl = 0;")

        ol, or_ = f"fir_{nid}_l", f"fir_{nid}_r"
        n_q = stride // 4
        ctx.sample_lines.extend(
            [
                f"  {ol} = 0[{out_l} + {nid}_pos]; {or_} = 0[{out_r} + {nid}_pos];",
                f"  0[{in_l} + {nid}_pos] = {il}; 0[{in_r} + {nid}_pos] = {ir};",
                f"  {nid}_pos += 1;",
                f"  {nid}_pos >= {b_size} ? (",
                f"    {nid}_cl = {fdl_l} + {nid}_fdl * {stride}; {nid}_cr = {fdl_r} + {nid}_fdl * {stride};",
                f"    memset({nid}_cl, 0.0, {stride}); memset({nid}_cr, 0.0, {stride});",
                f"    {nid}_k = 0; loop({b_size}, 0[{nid}_cl + 2*{nid}_k] = 0[{in_l} + {nid}_k]; 0[{nid}_cr + 2*{nid}_k] = 0[{in_r} + {nid}_k]; {nid}_k += 1;);",
                f"    fft({nid}_cl, {n_fft}); fft({nid}_cr, {n_fft});",
                f"    memset({acc_l}, 0.0, {stride}); memset({acc_r}, 0.0, {stride});",
                f"    {nid}_p = 0;",
                f"    loop({n_parts},",
                f"      {nid}_si = {nid}_fdl - {nid}_p; {nid}_si < 0 ? {nid}_si += {n_parts};",
                f"      {nid}_xpl = {fdl_l} + {nid}_si * {stride}; {nid}_hpl = {hl_base} + {nid}_p * {stride};",
                f"      memcpy({tmp_base}, {nid}_xpl, {stride}); convolve_c({tmp_base}, {nid}_hpl, {n_fft});",
                f"      {nid}_ap = {acc_l}; {nid}_tp = {tmp_base};",
                f"      loop({n_q}, {nid}_ap[0]+={nid}_tp[0]; {nid}_ap[1]+={nid}_tp[1]; {nid}_ap[2]+={nid}_tp[2]; {nid}_ap[3]+={nid}_tp[3]; {nid}_ap+=4; {nid}_tp+=4;);",
                f"      {nid}_xpr = {fdl_r} + {nid}_si * {stride}; {nid}_hpr = {hr_base} + {nid}_p * {stride};",
                f"      memcpy({tmp_base}, {nid}_xpr, {stride}); convolve_c({tmp_base}, {nid}_hpr, {n_fft});",
                f"      {nid}_ap = {acc_r}; {nid}_tp = {tmp_base};",
                f"      loop({n_q}, {nid}_ap[0]+={nid}_tp[0]; {nid}_ap[1]+={nid}_tp[1]; {nid}_ap[2]+={nid}_tp[2]; {nid}_ap[3]+={nid}_tp[3]; {nid}_ap+=4; {nid}_tp+=4;);",
                f"      {nid}_p += 1;",
                "    );",
                f"    ifft({acc_l}, {n_fft}); ifft({acc_r}, {n_fft});",
                f"    {nid}_k = 0;",
                f"    loop({b_size},",
                f"      0[{out_l} + {nid}_k] = 0[{acc_l} + 2*{nid}_k] + 0[{ov_l} + {nid}_k];",
                f"      0[{ov_l} + {nid}_k] = 0[{acc_l} + 2*({b_size} + {nid}_k)];",
                f"      0[{out_r} + {nid}_k] = 0[{acc_r} + 2*{nid}_k] + 0[{ov_r} + {nid}_k];",
                f"      0[{ov_r} + {nid}_k] = 0[{acc_r} + 2*({b_size} + {nid}_k)];",
                f"      {nid}_k += 1;",
                "    );",
                f"    {nid}_fdl += 1; {nid}_fdl >= {n_parts} ? {nid}_fdl = 0;",
                f"    {nid}_pos = 0;",
                "  );",
            ]
        )
        ctx.set_vars(node, (ol, or_))


class FirConvBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `FirConv`."""

    def fir_conv(
        self,
        x: Signal,
        taps: Sequence[float],
        *,
        taps_r: Sequence[float] | None = None,
        block_size: int | None = None,
        name: str | None = None,
    ) -> Signal:
        """Linear FIR convolution (`block_size=None` auto-picks 0-PDC direct <= 32 taps else 128)."""
        if x.channels != "stereo":
            raise ValueError(f"fir_conv expects stereo signal, got {x.channels}")
        tl = _normalize_taps(taps, "taps")
        tr = _normalize_taps(taps_r, "taps_r") if taps_r is not None else None
        max_len = max(len(tl), len(tr) if tr is not None else 0)
        if block_size is None:
            bs = 0 if max_len <= 24 else (64 if max_len <= 64 else 128)
        elif int(block_size) == 0:
            if max_len > 512:
                raise ValueError(
                    f"fir_conv direct mode (block_size=0) supports <= 512 taps, got {max_len}"
                )
            bs = 0
        else:
            bs = next_pow2(max(16, int(block_size)))
            if bs > 2048:
                raise ValueError(f"fir_conv block_size must be <= 2048, got {bs}")
        return self._add(
            "FirConv",
            (x,),
            (("stereo", x.pdc + bs, name or ""),),
            {"taps": tl, "taps_r": tr, "block_size": bs},
            name=name,
        )[0]
