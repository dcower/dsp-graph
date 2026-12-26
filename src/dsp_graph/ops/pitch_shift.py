"""Real-time dual-tap Hann-windowed pitch shifter op (`PitchShift`) and `PitchShiftBuilderMixin`."""

from __future__ import annotations

import math

import torch

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import Val, _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, BuilderMixinBase, JsfxEmitContext, TorchLowerContext

_TWO_PI = 2.0 * math.pi


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


_MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)
_PC_TO_DEG_MAJ = (0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6)
_PC_TO_DEG_MIN = (0, 0, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6)


def _diatonic_shift_st(midi_note: int, root: int, mode: int, step: int) -> float:
    """Compute exact diatonic semitone shift for a detected MIDI note."""
    scale = _MAJOR_SCALE if mode == 1 else _MINOR_SCALE
    pc_map = _PC_TO_DEG_MAJ if mode == 1 else _PC_TO_DEG_MIN
    pc = (midi_note - root) % 12
    deg = pc_map[pc]
    tgt_deg = deg + step
    oct_off = tgt_deg // 7
    deg_mod = tgt_deg - oct_off * 7
    return float(scale[deg_mod] + 12 * oct_off - scale[deg])


def _track_diatonic_semitones(
    mono: torch.Tensor,
    sr_f: float,
    mode: int,
    root: int,
    step: int,
    hop: int = 256,
    win: int = 512,
) -> torch.Tensor:
    """Block-wise lightweight difference-function pitch tracker -> per-sample diatonic shift (st)."""
    n_samps = mono.shape[-1]
    n_hops = (n_samps + hop - 1) // hop
    x_np = mono.detach().cpu().numpy()
    default_st = _diatonic_shift_st(60 + root, root, mode, step)
    cur_st = default_st
    lags = list(range(48, 752, 2))
    out_st = [default_st] * n_hops
    for h in range(n_hops):
        end = min(n_samps, (h + 1) * hop)
        if end < 256 + 752:
            out_st[h] = cur_st
            continue
        seg = x_np[end - 256 : end : 2]
        energy = float((seg * seg).sum())
        if energy < 1e-6:
            out_st[h] = cur_st
            continue
        best_lag, best_d = 0, 1e30
        for lag in lags:
            ref = x_np[end - 256 - lag : end - lag : 2]
            diff = seg - ref
            d_val = float((diff * diff).sum())
            if d_val < best_d:
                best_d, best_lag = d_val, lag
        if best_lag > 0 and best_d < 0.35 * energy:
            f0 = sr_f / float(best_lag)
            midi_n = round(69.0 + 12.0 * math.log2(f0 / 440.0))
            cur_st = _diatonic_shift_st(midi_n, root, mode, step)
        out_st[h] = cur_st
    st_blk = torch.tensor(out_st, dtype=torch.float64, device=mono.device)
    return st_blk.repeat_interleave(hop)[:n_samps]


@register_op("PitchShift")
class PitchShiftOp(BaseOpHandler):
    """Differentiable dual-tap Hann-windowed pitch shifter with optional diatonic pitch tracking."""

    supports_batched_params = False

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        sig = ctx.get_sig(node.inputs[0])  # [B, C, T]
        ad = node.attr_dict()
        sr_f = float(ctx.sr)
        dev = ctx.device
        bsz, n_ch, n_samps = sig.shape
        max_s = _next_pow2(max(256, int(ad["max_samples"])))

        semi = ctx.eval_val(ad["semitones"]).clamp(-24.0, 24.0)
        win_ms = ctx.eval_val(ad["window_ms"]).clamp(5.0, 120.0)
        sc_mode = round(float(ctx.eval_val(ad["scale_mode"]).item())) if "scale_mode" in ad else 0
        sc_root = (
            round(float(ctx.eval_val(ad["scale_root"]).item())) % 12 if "scale_root" in ad else 0
        )
        dia_step = (
            round(float(ctx.eval_val(ad["diatonic_step"]).item())) if "diatonic_step" in ad else 0
        )

        p_dtype = torch.float32 if dev.type == "mps" else torch.float64
        w_f = (win_ms * (0.001 * sr_f)).round().clamp(64.0, float(max_s - 4))
        if sc_mode in (1, 2):
            mono0 = sig[0].mean(dim=0)
            semi_t = _track_diatonic_semitones(mono0, sr_f, sc_mode, sc_root, dia_step).to(p_dtype)
            dphi_t = (1.0 - torch.pow(2.0, semi_t / 12.0)) / w_f.to(p_dtype)
            ph_acc = torch.cumsum(dphi_t, dim=0) - dphi_t[0]
            p1 = torch.remainder(ph_acc, 1.0).to(torch.float32)
        else:
            ratio = torch.pow(2.0, semi.to(p_dtype) / 12.0)
            dphi = (1.0 - ratio) / w_f.to(p_dtype)
            idx_n = torch.arange(n_samps, dtype=p_dtype, device=dev)
            p1 = torch.remainder(idx_n * dphi, 1.0).to(torch.float32)
        p2 = torch.remainder(p1 + 0.5, 1.0)
        w1 = 0.5 * (1.0 - torch.cos(_TWO_PI * p1))
        w2 = 1.0 - w1

        d1 = p1 * w_f
        d2 = p2 * w_f
        idx_f = torch.arange(n_samps, dtype=torch.float32, device=dev)

        # Vectorized causal linear-interpolated tap gather (0-padded for n - i < 0)
        pad_sig = torch.nn.functional.pad(sig.to(torch.float32), (1, 0))  # index 0 is zero sentinel

        def _gather_tap(delay: torch.Tensor) -> torch.Tensor:
            i0 = torch.floor(delay)
            frac = delay - i0
            pos0 = idx_f - i0
            pos1 = pos0 - 1.0
            m0 = (pos0 >= 0.0).to(torch.float32)
            m1 = (pos1 >= 0.0).to(torch.float32)
            g0 = torch.where(pos0 >= 0.0, pos0.long() + 1, torch.zeros_like(pos0, dtype=torch.long))
            g1 = torch.where(pos1 >= 0.0, pos1.long() + 1, torch.zeros_like(pos1, dtype=torch.long))
            s0 = pad_sig.index_select(2, g0) * m0.view(1, 1, -1)
            s1 = pad_sig.index_select(2, g1) * m1.view(1, 1, -1)
            return s0 + frac.view(1, 1, -1) * (s1 - s0)

        y = w1.view(1, 1, -1) * _gather_tap(d1) + w2.view(1, 1, -1) * _gather_tap(d2)
        if y.shape != (bsz, n_ch, n_samps):
            raise RuntimeError(f"pitch_shift shape mismatch: got {tuple(y.shape)}")
        ctx.set_out(node, y.to(sig.dtype))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        il, ir = ctx.get_vars(node.inputs[0])
        ad = node.attr_dict()
        nid = node.id
        ol, or_ = f"pso_{nid}_l", f"pso_{nid}_r"
        max_s = _next_pow2(max(256, int(ad["max_samples"])))
        ring = ctx.mem.alloc_stereo_ring(f"ps_{nid}", max_s)
        mask = ring.size - 1
        bl, br = f"{ring.name}_l", f"{ring.name}_r"

        semi_e = ctx.eel(ad["semitones"])
        win_e = ctx.eel(ad["window_ms"])
        has_dia = "scale_mode" in ad

        ctx.init_clr.append(f"{nid}_wp = 0; {nid}_ph = 0;")
        ctx.update_lines.extend(
            [
                f"  {nid}_semi = max(-24.0, min(24.0, {semi_e}));",
                f"  {nid}_w = max(64, min({ring.size - 4}, floor(max(5.0, min(120.0, {win_e})) * 0.001 * sr_s + 0.5)));",
                f"  {nid}_dphi = (1.0 - pow(2.0, {nid}_semi / 12.0)) / {nid}_w;",
            ]
        )
        if has_dia:
            tbl_buf = ctx.mem.alloc_mono_ring(f"ps_{nid}_tbl", 64)
            tb = f"{tbl_buf.name}_l"
            sm_e = ctx.eel(ad["scale_mode"])
            sr_e = ctx.eel(ad["scale_root"])
            ds_e = ctx.eel(ad["diatonic_step"])
            ctx.init_clr.extend(
                [
                    f"{nid}_hop = 0; {nid}_cur_st = 0;",
                    f"ps_init_diatonic_tables({tb});",
                ]
            )
            ctx.update_lines.extend(
                [
                    f"  {nid}_sm = floor({sm_e} + 0.5);",
                    f"  {nid}_sr = floor({sr_e} + 0.5) % 12;",
                    f"  {nid}_ds = floor({ds_e} + 0.5);",
                    f"  {nid}_sm >= 1 ? ({nid}_dphi = ps_diatonic_dphi({tb}, {nid}_sm, {nid}_ds, {nid}_w););",
                ]
            )
            ctx.sample_lines.extend(
                [
                    f"  {bl}[{nid}_wp] = {il}; {br}[{nid}_wp] = {ir};",
                    f"  {nid}_sm >= 1 && {nid}_ds != 0 && abs({nid}_ds) != 7 ? (",
                    f"    {nid}_hop += 1;",
                    f"    {nid}_hop >= 256 ? ({nid}_hop = 0; {nid}_dphi = ps_amdf_dphi({bl}, {br}, {nid}_wp, {ring.size}, {mask}, {tb}, {nid}_sm, {nid}_sr, {nid}_ds, {nid}_w, sr_s, {nid}_dphi););",
                    "  );",
                ]
            )
        else:
            ctx.sample_lines.append(f"  {bl}[{nid}_wp] = {il}; {br}[{nid}_wp] = {ir};")

        # Inlined dual-tap Hann read avoids 4x/sample 7-arg EEL2 call overhead.
        ctx.sample_lines.extend(
            [
                f"  {nid}_p1 = {nid}_ph; {nid}_p2 = {nid}_p1 + 0.5; {nid}_p2 >= 1.0 ? {nid}_p2 -= 1.0;",
                f"  {nid}_w1 = 0.5 * (1.0 - cos(2.0 * $pi * {nid}_p1)); {nid}_w2 = 1.0 - {nid}_w1;",
                f"  {nid}_d1 = {nid}_p1 * {nid}_w; {nid}_i1 = floor({nid}_d1); {nid}_f1 = {nid}_d1 - {nid}_i1;",
                f"  {nid}_a1 = ({nid}_wp - {nid}_i1 + {ring.size}) & {mask}; {nid}_b1 = ({nid}_a1 - 1 + {ring.size}) & {mask};",
                f"  {nid}_d2 = {nid}_p2 * {nid}_w; {nid}_i2 = floor({nid}_d2); {nid}_f2 = {nid}_d2 - {nid}_i2;",
                f"  {nid}_a2 = ({nid}_wp - {nid}_i2 + {ring.size}) & {mask}; {nid}_b2 = ({nid}_a2 - 1 + {ring.size}) & {mask};",
                (
                    f"  {ol} = {nid}_w1 * ({bl}[{nid}_a1] + {nid}_f1 * ({bl}[{nid}_b1] - {bl}[{nid}_a1]))"
                    f" + {nid}_w2 * ({bl}[{nid}_a2] + {nid}_f2 * ({bl}[{nid}_b2] - {bl}[{nid}_a2]));"
                ),
                (
                    f"  {or_} = {nid}_w1 * ({br}[{nid}_a1] + {nid}_f1 * ({br}[{nid}_b1] - {br}[{nid}_a1]))"
                    f" + {nid}_w2 * ({br}[{nid}_a2] + {nid}_f2 * ({br}[{nid}_b2] - {br}[{nid}_a2]));"
                ),
                f"  {nid}_ph += {nid}_dphi; {nid}_ph -= floor({nid}_ph);",
                f"  {nid}_wp = ({nid}_wp + 1) & {mask};",
            ]
        )
        ctx.set_vars(node, (ol, or_))


class PitchShiftBuilderMixin(BuilderMixinBase):
    """`GraphBuilder` mixin for `PitchShift`."""

    def pitch_shift(
        self,
        x: Signal,
        semitones: Val | float,
        *,
        window_ms: Val | float = 36.0,
        max_samples: int = 4096,
        scale_mode: Val | float | None = None,
        scale_root: Val | float | None = None,
        diatonic_step: Val | float | None = None,
        name: str | None = None,
    ) -> Signal:
        """Dual-tap Hann-windowed fractional-delay pitch shifter with optional diatonic mode (`pdc=0`)."""
        if x.channels != "stereo":
            raise ValueError(f"pitch_shift expects stereo signal, got {x.channels}")
        attrs: dict[str, object] = {
            "semitones": _as_val(semitones),
            "window_ms": _as_val(window_ms),
            "max_samples": int(max_samples),
        }
        if scale_mode is not None:
            attrs["scale_mode"] = _as_val(scale_mode)
            attrs["scale_root"] = _as_val(0.0 if scale_root is None else scale_root)
            attrs["diatonic_step"] = _as_val(0.0 if diatonic_step is None else diatonic_step)
        return self._add(
            "PitchShift",
            (x,),
            (("stereo", x.pdc, name or ""),),
            attrs,
            name=name,
        )[0]
