"""Differentiable multi-IR morphing FIR convolution op (`MorphFirConv`).

Blends `K` (2..16) time-aligned impulse responses by scalar or parametric weights
directly in the frequency domain:
- PyTorch: caches per-basis `rfft` spectra and computes the weighted complex sum
  `H_eff(f) = sum_k w_k * H_k(f)` (exact, LTI-fusable, smoothly differentiable w.r.t.
  all weight expressions and upstream audio).
- EEL2 JSFX: pre-FFTs each basis IR once in `@init`, linearly blends the partitioned
  spectra in `update_params()` (`@slider`), and runs dual-mono complex-packed UPOLA
  in `@sample` with zero extra per-sample CPU over a single static FIR.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext
from dsp_graph.ops.filters_lti import _eval_lti_standalone
from dsp_graph.ops.fir_conv import (
    _emit_ir_init_lines,
    _normalize_taps,
    emit_upola_dual_mono_sample_lines,
)
from dsp_graph.passes.eel_allocator import next_pow2

_MAX_BASIS_IRS = 16
_MAX_MORPH_TAPS = 4096
_MAX_MORPH_BLOCK = 1024


@register_op("MorphFirConv")
class MorphFirConvHandler(BaseOpHandler):
    """Differentiable frequency-domain linear blend of `K` FIR impulse responses."""

    def is_lti_chainable(self, node: DspNode) -> bool:
        del node
        return True

    def is_static_lti(self, node: DspNode) -> bool:
        del node
        return False

    def extra_fft_tail(self, node: DspNode, ctx: TorchLowerContext) -> int:
        del ctx
        basis: tuple[tuple[float, ...], ...] = node.attr("basis_taps")
        return max(len(t) for t in basis)

    def _get_basis_fft(self, node: DspNode, n_fft: int, ctx: TorchLowerContext) -> torch.Tensor:
        ck = (f"morph_basis:{node.id}", int(n_fft), str(ctx.device))
        cached = ctx.static_h_cache.get(ck)
        if cached is not None:
            return cached
        basis: tuple[tuple[float, ...], ...] = node.attr("basis_taps")
        max_len = max(len(t) for t in basis)
        padded = torch.zeros((len(basis), max_len), dtype=torch.float32, device=ctx.device)
        for idx, taps in enumerate(basis):
            padded[idx, : len(taps)] = torch.tensor(taps, dtype=torch.float32, device=ctx.device)
        h_basis = torch.fft.rfft(padded, n=n_fft, dim=-1)
        ctx.static_h_cache[ck] = h_basis
        return h_basis

    def torch_freqz(
        self,
        node: DspNode,
        n_fft: int,
        ctx: TorchLowerContext,
        *,
        sr_override: float | None = None,
    ) -> torch.Tensor:
        sr_f = float(ctx.sr if sr_override is None else sr_override)
        h_basis = self._get_basis_fft(node, n_fft, ctx)
        w_exprs: tuple[Val, ...] = node.attr("weights")
        ws_raw = [ctx.eval_val(expr, sr=sr_f) for expr in w_exprs]
        b_w = max((int(w.shape[0]) if w.ndim >= 1 else 1) for w in ws_raw)
        w_cols = [w.reshape(-1, 1).expand(b_w, 1) for w in ws_raw]
        w_mat = torch.stack(w_cols, dim=1).to(h_basis.real.dtype)
        return (w_mat * h_basis.unsqueeze(0)).sum(dim=1, keepdim=True)

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        _eval_lti_standalone(self, node, ctx)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        nid = node.id
        basis: tuple[tuple[float, ...], ...] = node.attr("basis_taps")
        weights: tuple[Val, ...] = node.attr("weights")
        b_size = int(node.attr("block_size"))
        n_fft = 2 * b_size
        stride = 2 * n_fft
        max_len = max(len(t) for t in basis)
        n_parts = max(1, (max_len + b_size - 1) // b_size)
        total = n_parts * stride
        k_cnt = len(basis)

        h_bases = [ctx.mem.alloc(total, avoid_64k_cross=True) for _ in range(k_cnt)]
        h_eff = ctx.mem.alloc(total, avoid_64k_cross=True)
        fdl_base = ctx.mem.alloc(total, avoid_64k_cross=True)
        acc_base = ctx.mem.alloc(stride, avoid_64k_cross=True)
        tmp_base = ctx.mem.alloc(stride, avoid_64k_cross=True)
        in_base = ctx.mem.alloc(2 * b_size, avoid_64k_cross=True)
        out_base = ctx.mem.alloc(2 * b_size, avoid_64k_cross=True)
        ov_base = ctx.mem.alloc(2 * b_size, avoid_64k_cross=True)

        for k, taps_k in enumerate(basis):
            ctx.extra_init_lines.extend(
                _emit_ir_init_lines("0", taps_k, b_size, n_fft, n_parts, h_bases[k])
            )
        ctx.init_clr.append(f"{nid}_pos = 0; {nid}_fdl = 0;")

        for k, w_expr in enumerate(weights):
            ctx.update_lines.append(f"  {nid}_w{k} = {ctx.eel(w_expr)};")
        blend_terms = " + ".join(f"{nid}_w{k} * 0[{h_bases[k]} + {nid}_mi]" for k in range(k_cnt))
        ctx.update_lines.append(
            f"  {nid}_mi = 0; loop({total}, 0[{h_eff} + {nid}_mi] = {blend_terms}; {nid}_mi += 1;);"
        )

        ol, or_ = f"mfir_{nid}_l", f"mfir_{nid}_r"
        ctx.sample_lines.extend(
            emit_upola_dual_mono_sample_lines(
                nid,
                il,
                ir,
                b_size,
                n_fft,
                n_parts,
                stride,
                h_eff,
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
                    h_eff,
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


class MorphFirConvBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `MorphFirConv`."""

    def morph_fir_conv(
        self,
        x: Signal,
        basis_taps: Sequence[Sequence[float]],
        weights: Sequence[Val | float],
        *,
        block_size: int = 128,
        name: str | None = None,
    ) -> Signal:
        """Linearly blend `K` FIR impulse responses by differentiable weights (`pdc=block_size`)."""
        if x.channels != "stereo":
            raise ValueError(f"morph_fir_conv expects stereo signal, got {x.channels}")
        k_cnt = len(basis_taps)
        if k_cnt < 2 or k_cnt > _MAX_BASIS_IRS:
            raise ValueError(f"morph_fir_conv expects 2..{_MAX_BASIS_IRS} basis IRs, got {k_cnt}")
        if len(weights) != k_cnt:
            raise ValueError(
                f"morph_fir_conv weight count ({len(weights)}) must match basis IRs ({k_cnt})"
            )
        norm_basis: list[tuple[float, ...]] = []
        for idx, taps in enumerate(basis_taps):
            nt = _normalize_taps(taps, f"basis_taps[{idx}]")
            if len(nt) > _MAX_MORPH_TAPS:
                raise ValueError(
                    f"morph_fir_conv basis_taps[{idx}] length {len(nt)} exceeds {_MAX_MORPH_TAPS}"
                )
            norm_basis.append(nt)
        bs = next_pow2(max(16, int(block_size)))
        if bs > _MAX_MORPH_BLOCK:
            raise ValueError(f"morph_fir_conv block_size must be <= {_MAX_MORPH_BLOCK}, got {bs}")
        w_vals = tuple(_as_val(w) for w in weights)
        return self._add(
            "MorphFirConv",
            (x,),
            (("stereo", x.pdc + bs, name or ""),),
            {
                "basis_taps": tuple(norm_basis),
                "weights": w_vals,
                "block_size": bs,
            },
            name=name,
        )[0]
