"""WOLA STFT analysis/synthesis ops, cached tables, and `@register_spectral_rule` registry."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F

from dsp_graph._core_helpers.diff_ar_ops import ar_env
from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import _as_val
from dsp_graph.core.registry import register_op
from dsp_graph.ops.base import BaseOpHandler, JsfxEmitContext, TorchLowerContext

if TYPE_CHECKING:
    from dsp_graph.core.params import Val

INV_LN2 = 1.0 / math.log(2.0)
LN10_20 = math.log(10.0) / 20.0
LN10_INV_10 = 10.0 / math.log(10.0)
BARK_EDGES = np.array(
    [
        20,
        100,
        200,
        300,
        400,
        510,
        630,
        770,
        920,
        1080,
        1270,
        1480,
        1720,
        2000,
        2320,
        2700,
        3150,
        3700,
        4400,
        5300,
        6400,
        7700,
        9500,
        12000,
        15500,
    ],
    dtype=np.float32,
)
_WOLA_CACHE: dict[tuple[int, int, int, str, torch.dtype], dict[str, torch.Tensor]] = {}


def get_wola_tables(
    n_fft: int, hop: int, sr: int, dev: torch.device, dt: torch.dtype
) -> dict[str, torch.Tensor]:
    """Cached Hann window, Bark aggregation/spreading/interp, flanking & Gauss kernels."""
    key = (int(n_fft), int(hop), int(sr), str(dev), dt)
    cached = _WOLA_CACHE.get(key)
    if cached is not None:
        return cached
    half, n_bark = n_fft // 2, 24
    sr_s = max(float(sr), 8000.0)
    bin_hz = sr_s / float(n_fft)
    win = torch.hann_window(n_fft, periodic=True, dtype=dt, device=dev)

    f_la, f_lb, f_ha, f_hb = 2.0 ** (-0.55), 2.0 ** (-0.20), 2.0**0.20, 2.0**0.55
    lo_a, lo_b, hi_a, hi_b = [], [], [], []
    for k in range(half + 1):
        a1 = max(2, math.floor(k * f_la + 0.5))
        b1 = max(a1 + 1, math.floor(k * f_lb + 0.5))
        a2 = min(half - 1, math.floor(k * f_ha + 0.5))
        b2 = min(half, max(a2 + 1, math.floor(k * f_hb + 0.5)))
        lo_a.append(a1)
        lo_b.append(b1)
        hi_a.append(a2)
        hi_b.append(b2)
    lo_a_t = torch.tensor(lo_a, dtype=torch.long, device=dev)
    lo_b_t = torch.tensor(lo_b, dtype=torch.long, device=dev)
    hi_a_t = torch.tensor(hi_a, dtype=torch.long, device=dev)
    hi_b_t = torch.tensor(hi_b, dtype=torch.long, device=dev)

    sp = np.zeros((n_bark, n_bark), dtype=np.float32)
    for i in range(n_bark):
        for j in range(n_bark):
            dz = (i - j) + 0.474
            sp[i, j] = 10.0 ** ((15.81 + 7.5 * dz - 17.5 * math.sqrt(1.0 + dz * dz)) / 10.0)
        sp[i] /= max(float(sp[i].sum()), 1e-10)

    b_mat = np.zeros((n_bark, half + 1), dtype=np.float32)
    nb_arr = np.zeros(n_bark, dtype=np.float32)
    i_mat = np.zeros((half + 1, n_bark), dtype=np.float32)
    bin_bark = np.zeros(half + 1, dtype=np.int64)
    for b in range(n_bark):
        klo = max(1, min(half - 1, math.floor(BARK_EDGES[b] / bin_hz + 0.5)))
        khi = max(klo, min(half - 1, math.floor(min(BARK_EDGES[b + 1], sr_s * 0.48) / bin_hz)))
        b_mat[b, klo : khi + 1] = 1.0
        nb_arr[b] = float(khi - klo + 1)
    for k in range(half + 1):
        fk = k * bin_hz
        zb = 13.0 * math.atan(0.00076 * fk) + 3.5 * math.atan((fk / 7500.0) ** 2)
        bin_bark[k] = max(0, min(n_bark - 1, math.floor(zb)))
        if 1 <= k < half:
            zp = max(0.0, min(float(n_bark - 1) - 1e-4, zb - 0.5))
            b0 = math.floor(zp)
            b1 = min(n_bark - 1, b0 + 1)
            i_mat[k, b0] = 1.0 - (zp - b0)
            i_mat[k, b1] = zp - b0

    bark_fc = np.sqrt(BARK_EDGES[:-1] * BARK_EDGES[1:])
    cmask = np.clip((np.log(bark_fc) - math.log(220.0)) / math.log(1.55), 0.0, 1.0) * np.clip(
        (math.log(4800.0) - np.log(bark_fc)) / math.log(1.45), 0.0, 1.0
    )
    fk_arr = np.maximum(20.0, np.arange(half + 1, dtype=np.float32) * bin_hz)
    hp_r4 = (fk_arr / 150.0) ** 4
    hp_wt = (hp_r4 / (1.0 + hp_r4)).astype(np.float32)
    hp_wt[0] = 0.0
    hp_wt[half] = 0.0
    k_idx = np.arange(half + 1, dtype=np.float32)
    log2_f = np.log(np.maximum(k_idx * bin_hz, 1e-6)) * INV_LN2
    end_mask = np.ones(half + 1, dtype=np.float32)
    end_mask[0] = 0.0
    end_mask[half] = 0.0
    dt_ms = (hop / sr_s) * 1000.0
    d = np.arange(-10, 11, dtype=np.float32)
    kp = np.exp(-0.5 * (d / (52.0 / dt_ms)) ** 2)
    kp /= kp.sum()
    ks = np.exp(-0.5 * (d / (105.0 / dt_ms)) ** 2)
    ks /= ks.sum()

    tbl: dict[str, torch.Tensor] = {
        "win": win,
        "lo_a": lo_a_t,
        "lo_b": lo_b_t,
        "hi_a": hi_a_t,
        "hi_b": hi_b_t,
        "inv_w1": 1.0 / (lo_b_t - lo_a_t).to(dt),
        "inv_w2": 1.0 / (hi_b_t - hi_a_t).to(dt),
        "log2_f": torch.from_numpy(log2_f).to(device=dev, dtype=dt),
        "end_mask": torch.from_numpy(end_mask).to(device=dev, dtype=dt),
        "B_mat": torch.from_numpy(b_mat).to(device=dev, dtype=dt),
        "nb_arr": torch.from_numpy(nb_arr).to(device=dev, dtype=dt),
        "S_bark": torch.from_numpy(sp).to(device=dev, dtype=dt),
        "I_mat": torch.from_numpy(i_mat).to(device=dev, dtype=dt),
        "bark_fc": torch.from_numpy(bark_fc.astype(np.float32)).to(device=dev, dtype=dt),
        "bark_idx": torch.arange(n_bark, dtype=dt, device=dev),
        "cmask": torch.from_numpy(cmask.astype(np.float32)).to(device=dev, dtype=dt),
        "hp_wt": torch.from_numpy(hp_wt).to(device=dev, dtype=dt),
        "fk_bins": torch.from_numpy(fk_arr).to(device=dev, dtype=dt),
        "bin_bark": torch.from_numpy(bin_bark).to(device=dev),
        "bark_sm_kern": torch.tensor([[[0.20, 0.60, 0.20]]], dtype=dt, device=dev),
        "gauss_p": torch.from_numpy(kp.astype(np.float32)).to(device=dev, dtype=dt).view(1, 1, 21),
        "gauss_s": torch.from_numpy(ks.astype(np.float32)).to(device=dev, dtype=dt).view(1, 1, 21),
        "fhz": torch.from_numpy(np.arange(half + 1, dtype=np.float32) * bin_hz).to(
            device=dev, dtype=dt
        ),
    }
    _WOLA_CACHE[key] = tbl
    return tbl


class SpectralRule(Protocol):
    """Dual-backend spectral gain rule executed inside `SpectralGainApply`."""

    rule_name: str

    def apply_torch(
        self,
        node: DspNode,
        Z: torch.Tensor,
        ctrls: list[torch.Tensor],
        Z_sc: torch.Tensor | None,
        tbl: dict[str, torch.Tensor],
        ctx: TorchLowerContext,
    ) -> torch.Tensor: ...

    def emit_jsfx(
        self,
        node: DspNode,
        st: dict[str, Any],
        sc_st: dict[str, Any] | None,
        ctx: JsfxEmitContext,
    ) -> None: ...


SPECTRAL_RULES: dict[str, SpectralRule] = {}


def register_spectral_rule(rule_name: str) -> Callable[[type], type]:
    """Class decorator registering a spectral gain rule for `SpectralGainApply`."""

    def _wrap(cls: type) -> type:
        inst = cls()
        inst.rule_name = rule_name
        if rule_name in SPECTRAL_RULES:
            raise ValueError(f"Duplicate spectral rule registration for {rule_name!r}")
        SPECTRAL_RULES[rule_name] = inst
        return cls

    return _wrap


def get_spectral_rule(rule_name: str) -> SpectralRule:
    rule = SPECTRAL_RULES.get(rule_name)
    if rule is None:
        raise KeyError(
            f"Unsupported SpectralGainApply rule: {rule_name!r} (known: {sorted(SPECTRAL_RULES)})"
        )
    return rule


def list_spectral_rules() -> tuple[str, ...]:
    return tuple(sorted(SPECTRAL_RULES))


@register_op("STFTAnalysis")
class STFTAnalysisHandler(BaseOpHandler):
    """Hann WOLA STFT analysis with optional M/S encoding and dual-STFT sidechain state."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ad = node.attr_dict()
        sig = ctx.get_sig(node.inputs[0])
        n_fft_w, hop_w = int(ad["n_fft"]), int(ad["hop"])
        tbl = get_wola_tables(n_fft_w, hop_w, int(ctx.sr), ctx.device, sig.dtype)
        ms_flag = "ms_mode" in ad and float(ctx.eval_val(ad["ms_mode"]).detach().item()) >= 0.5
        x_st = (
            torch.stack([0.5 * (sig[:, 0] + sig[:, 1]), 0.5 * (sig[:, 0] - sig[:, 1])], dim=1)
            if ms_flag
            else sig
        )
        xp = F.pad(x_st, (n_fft_w - hop_w, n_fft_w - 1))
        Z = torch.stft(
            xp.reshape(ctx.batch_size * 2, -1),
            n_fft=n_fft_w,
            hop_length=hop_w,
            win_length=n_fft_w,
            window=tbl["win"],
            center=False,
            return_complex=True,
        ).reshape(ctx.batch_size, 2, n_fft_w // 2 + 1, -1)
        ctx.set_out(node, Z)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid, ad = node.id, node.attr_dict()
        il, ir = ctx.get_vars(node.inputs[0])
        n_fft_w, hop_w, rf_w = int(ad["n_fft"]), int(ad["hop"]), int(ad.get("r_frames", 0))
        half_w, rmask = n_fft_w // 2, n_fft_w - 1
        win_b, in_l_b, in_r_b = (
            ctx.mem.alloc(n_fft_w),
            ctx.mem.alloc(n_fft_w),
            ctx.mem.alloc(n_fft_w),
        )
        fft_l_b = ctx.mem.alloc(n_fft_w * 2)
        fft_r_b = ctx.mem.alloc(n_fft_w * 2) if rf_w == 0 else fft_l_b
        ms_e = ctx.eel(ad["ms_mode"]) if "ms_mode" in ad else None
        ctx.extra_init_lines.append(
            f"{nid}_win = {win_b}; {nid}_inL = {in_l_b}; {nid}_inR = {in_r_b}; "
            f"{nid}_fftL = {fft_l_b}; {nid}_fftR = {fft_r_b};"
        )
        ctx.extra_init_lines.append(f"wola_fill_hann({nid}_win, {n_fft_w});")
        ctx.init_clr.append(f"{nid}_ip = 0; {nid}_hc = 0;")
        if ms_e is not None:
            ctx.sample_lines.append(
                f"  ({ms_e}) >= 0.5 ? ({nid}_inL[{nid}_ip] = 0.5 * ({il} + {ir}); "
                f"{nid}_inR[{nid}_ip] = 0.5 * ({il} - {ir});) : "
                f"({nid}_inL[{nid}_ip] = {il}; {nid}_inR[{nid}_ip] = {ir};);"
            )
        else:
            ctx.sample_lines.append(f"  {nid}_inL[{nid}_ip] = {il}; {nid}_inR[{nid}_ip] = {ir};")
        ctx.sample_lines.append(f"  {nid}_ip = ({nid}_ip + 1) & {rmask}; {nid}_hc += 1;")
        ctx.ns("stft")[nid] = {
            "nid": nid,
            "n_fft": n_fft_w,
            "half": half_w,
            "hop": hop_w,
            "rf": rf_w,
            "rmask": rmask,
            "win": f"{nid}_win",
            "inL": f"{nid}_inL",
            "inR": f"{nid}_inR",
            "fftL": f"{nid}_fftL",
            "fftR": f"{nid}_fftR",
            "ip": f"{nid}_ip",
            "hc": f"{nid}_hc",
            "ms_e": ms_e,
            "fft_done": False,
        }
        ctx.set_vars(node, (nid,))


@register_op("SpectralEnv")
class SpectralEnvHandler(BaseOpHandler):
    """Per-bin frame-rate AR envelope smoother over STFT power."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ad = node.attr_dict()
        spec = ctx.get_sig(node.inputs[0])
        n_fft_w, hop_w = int(ad["n_fft"]), int(ad["hop"])
        hop_s = hop_w / max(float(ctx.sr), 8000.0)
        att_ms, rel_ms = ctx.eval_val(ad["att_ms"]), ctx.eval_val(ad["rel_ms"])
        init_v = float(ad.get("init_val", 1e-14))
        if torch.is_complex(spec):
            pwr = 0.5 * (
                spec[:, 0].real ** 2
                + spec[:, 0].imag ** 2
                + spec[:, 1].real ** 2
                + spec[:, 1].imag ** 2
            )
            if str(ad.get("mode", "power_avg")) == "power_norm":
                pwr = pwr * (1.0 / ((n_fft_w * 0.25) ** 2))
        else:
            pwr = spec
        ar_bk = "torch" if pwr.dtype == torch.float64 else ctx.ar_backend
        aa = torch.exp(-hop_s / (att_ms.clamp(min=0.5) * 0.001)).expand(
            ctx.batch_size, pwr.shape[1]
        )
        ar = torch.exp(-hop_s / (rel_ms.clamp(min=0.5) * 0.001)).expand(
            ctx.batch_size, pwr.shape[1]
        )
        ctx.set_out(node, ar_env(pwr, aa, ar, init_v, 1, backend=ar_bk))

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        spec_id = ctx.get_vars(node.inputs[0])[0]
        ctx.ns("spec_ctrl")[node.id] = {"kind": "env", "src": spec_id, "ad": node.attr_dict()}
        ctx.set_vars(node, (node.id,))


@register_op("SpectralKernel")
class SpectralKernelHandler(BaseOpHandler):
    """Fixed frequency/time-axis STFT kernel (flanking prominence, Bark agg/spread, Gauss)."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ad = node.attr_dict()
        s_in = ctx.get_sig(node.inputs[0])
        kind = str(ad["kind"])
        n_fft_w, hop_w = int(ad["n_fft"]), int(ad["hop"])
        dt_r = s_in.real.dtype if torch.is_complex(s_in) else s_in.dtype
        tbl = get_wola_tables(n_fft_w, hop_w, int(ctx.sr), ctx.device, dt_r)
        if kind == "flanking_prom":
            d_db = 10.0 * torch.log10(s_in + 1e-18)
            cs = F.pad(torch.cumsum(d_db, dim=-2), (0, 0, 1, 0))
            m1 = (cs[:, tbl["lo_b"]] - cs[:, tbl["lo_a"]]) * tbl["inv_w1"][None, :, None]
            m2 = (cs[:, tbl["hi_b"]] - cs[:, tbl["hi_a"]]) * tbl["inv_w2"][None, :, None]
            ctx.set_out(node, d_db - 0.5 * (m1 + m2))
        elif kind == "bark_power":
            if torch.is_complex(s_in):
                fft_pn = 1.0 / ((n_fft_w * 0.25) ** 2)
                pwr = (
                    0.5
                    * (
                        s_in[:, 0].real ** 2
                        + s_in[:, 0].imag ** 2
                        + s_in[:, 1].real ** 2
                        + s_in[:, 1].imag ** 2
                    )
                    * fft_pn
                )
            else:
                pwr = s_in
            ctx.set_out(node, torch.matmul(tbl["B_mat"].unsqueeze(0), pwr))
        elif kind == "bark_spread":
            ctx.set_out(node, torch.matmul(tbl["S_bark"].unsqueeze(0), s_in))
        elif kind == "temporal_gauss":
            ctx.set_out(node, s_in)
        else:
            raise ValueError(f"Unsupported SpectralKernel kind: {kind!r}")

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        spec_id = ctx.get_vars(node.inputs[0])[0]
        ctx.ns("spec_ctrl")[node.id] = {"kind": "kernel", "src": spec_id, "ad": node.attr_dict()}
        ctx.set_vars(node, (node.id,))


@register_op("SpectralGainApply")
class SpectralGainApplyHandler(BaseOpHandler):
    """Dispatches spectral gain rules registered via `@register_spectral_rule`."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ad = node.attr_dict()
        Z = ctx.get_sig(node.inputs[0])
        n_fft_w, hop_w = int(ad["n_fft"]), int(ad["hop"])
        n_ctrl, has_sc = int(ad.get("n_ctrl", 0)), bool(ad.get("has_sc", False))
        ctrls = [ctx.get_sig(node.inputs[1 + i]) for i in range(n_ctrl)]
        Z_sc = ctx.get_sig(node.inputs[1 + n_ctrl]) if has_sc else None
        tbl = get_wola_tables(n_fft_w, hop_w, int(ctx.sr), ctx.device, Z.real.dtype)
        ctx.set_out(
            node, get_spectral_rule(str(ad["rule"])).apply_torch(node, Z, ctrls, Z_sc, tbl, ctx)
        )

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        ad = node.attr_dict()
        stft_ns = ctx.ns("stft")
        spec_id = ctx.get_vars(node.inputs[0])[0]
        st = stft_ns[spec_id]
        n_ctrl, has_sc = int(ad.get("n_ctrl", 0)), bool(ad.get("has_sc", False))
        sc_st = stft_ns[ctx.get_vars(node.inputs[1 + n_ctrl])[0]] if has_sc else None
        get_spectral_rule(str(ad["rule"])).emit_jsfx(node, st, sc_st, ctx)
        ctx.set_vars(node, (spec_id,))


@register_op("ISTFTSynthesis")
class ISTFTSynthesisHandler(BaseOpHandler):
    """Exact Hann WOLA inverse STFT synthesis (4x or 8x COLA normalization)."""

    def lower_torch(self, node: DspNode, ctx: TorchLowerContext) -> None:
        ad = node.attr_dict()
        Z = ctx.get_sig(node.inputs[0])
        n_fft_w, hop_w = int(ad["n_fft"]), int(ad["hop"])
        tbl = get_wola_tables(n_fft_w, hop_w, int(ctx.sr), ctx.device, Z.real.dtype)
        f_b, t_len = Z.shape[-2], Z.shape[-1]
        ola_scale_t = (1.0 / 3.0) if (n_fft_w / float(hop_w)) >= 7.5 else (2.0 / 3.0)
        frames = torch.fft.irfft(Z.reshape(ctx.batch_size * 2, f_b, t_len), n=n_fft_w, dim=-2) * (
            tbl["win"][None, :, None] * ola_scale_t
        )
        out_len = (t_len - 1) * hop_w + n_fft_w
        y_pad = (
            F.fold(frames, output_size=(1, out_len), kernel_size=(1, n_fft_w), stride=(1, hop_w))
            .squeeze(1)
            .squeeze(1)
        )
        pad_l = n_fft_w - hop_w
        y_t = y_pad[:, pad_l : pad_l + ctx.n_samples].reshape(ctx.batch_size, 2, ctx.n_samples)
        if "ms_mode" in ad and float(ctx.eval_val(ad["ms_mode"]).detach().item()) >= 0.5:
            y_t = torch.stack([y_t[:, 0] + y_t[:, 1], y_t[:, 0] - y_t[:, 1]], dim=1)
        ctx.set_out(node, y_t)

    def emit_jsfx(self, node: DspNode, ctx: JsfxEmitContext) -> None:
        nid, ad = node.id, node.attr_dict()
        spec_id = ctx.get_vars(node.inputs[0])[0]
        st = ctx.ns("stft")[spec_id]
        n_fft_w, hop_w = st["n_fft"], st["hop"]
        out_sz, out_mask = n_fft_w * 2, n_fft_w * 2 - 1
        ola_s = (
            f"(1.0 / 3.0) / {n_fft_w}"
            if (n_fft_w / float(hop_w)) >= 7.5
            else f"(2.0 / 3.0) / {n_fft_w}"
        )
        out_l_b, out_r_b = ctx.mem.alloc(out_sz), ctx.mem.alloc(out_sz)
        ctx.extra_init_lines.append(
            f"{nid}_outL = {out_l_b}; {nid}_outR = {out_r_b}; {nid}_op = 0; {nid}_ola = {ola_s};"
        )
        ctx.sample_lines.append(f"{st['hc']} >= {hop_w} ? (")
        ctx.sample_lines.extend("  " + hln for hln in st.get("hop_lines", []))
        if not st.get("skip_ifft", False):
            ctx.sample_lines.extend(
                [
                    f"    fft_ipermute({st['fftL']}, {n_fft_w}); ifft({st['fftL']}, {n_fft_w});",
                    f"    fft_ipermute({st['fftR']}, {n_fft_w}); ifft({st['fftR']}, {n_fft_w});",
                    f"    wola_unpack_ola_1ch({nid}_outL, {st['fftL']}, {st['win']}, {nid}_op, {out_mask}, {n_fft_w}, {nid}_ola);",
                    f"    wola_unpack_ola_1ch({nid}_outR, {st['fftR']}, {st['win']}, {nid}_op, {out_mask}, {n_fft_w}, {nid}_ola);",
                ]
            )
        else:
            ctx.sample_lines.append(
                f"    {st['act_var']} ? wola_unpack_ola_pair({nid}_outL, {nid}_outR, {st['fftL']}, {st['win']}, {nid}_op, {out_mask}, {n_fft_w}, {nid}_ola);"
            )
        ctx.sample_lines.append(");")
        ol, or_ = f"istft_{nid}_l", f"istft_{nid}_r"
        ctx.sample_lines.extend(
            [
                f"  {ol} = {nid}_outL[{nid}_op]; {or_} = {nid}_outR[{nid}_op];",
                f"  {nid}_outL[{nid}_op] = 0.0; {nid}_outR[{nid}_op] = 0.0; {nid}_op = ({nid}_op + 1) & {out_mask};",
            ]
        )
        if "ms_mode" in ad:
            ctx.sample_lines.append(
                f"  ({ctx.eel(ad['ms_mode'])}) >= 0.5 ? ({nid}_dl = {ol} + {or_}; {nid}_dr = {ol} - {or_}; {ol} = {nid}_dl; {or_} = {nid}_dr;);"
            )
        ctx.set_vars(node, (ol, or_))


class SpectralBuilderMixin:
    """`GraphBuilder` mixin for WOLA STFT spectral processing ops."""

    def stft_analysis(
        self,
        x: Signal,
        *,
        n_fft: int = 2048,
        hop: int = 512,
        r_frames: int = 0,
        ms_mode: Val | float | None = None,
        k_cap: int | None = None,
        name: str | None = None,
    ) -> Signal:
        """Hann WOLA STFT analysis (auto `pdc = (n_fft - 1) + r_frames * hop`)."""
        if x.channels not in ("stereo", "mono"):
            raise ValueError(f"stft_analysis expects stereo/mono audio, got {x.channels}")
        n_fft_i, hop_i, rf_i = int(n_fft), int(hop), int(r_frames)
        attrs: dict[str, Any] = {"n_fft": n_fft_i, "hop": hop_i, "r_frames": rf_i}
        if ms_mode is not None:
            attrs["ms_mode"] = _as_val(ms_mode)
        if k_cap is not None:
            attrs["k_cap"] = int(k_cap)
        return self._add(
            "STFTAnalysis",
            (x,),
            (("spec_stereo", x.pdc + (n_fft_i - 1) + rf_i * hop_i, name or ""),),
            attrs,
            name=name,
        )[0]

    def spectral_env(
        self,
        spec: Signal,
        *,
        att_ms: Val | float = 25.0,
        rel_ms: Val | float = 80.0,
        n_fft: int = 2048,
        hop: int = 512,
        init_val: float = 1e-14,
        mode: str = "power_avg",
        name: str | None = None,
    ) -> Signal:
        """Per-bin frame-rate AR envelope smoother over STFT power."""
        attrs = {
            "att_ms": _as_val(att_ms),
            "rel_ms": _as_val(rel_ms),
            "n_fft": int(n_fft),
            "hop": int(hop),
            "init_val": float(init_val),
            "mode": str(mode),
        }
        return self._add(
            "SpectralEnv", (spec,), (("spec_ctrl", spec.pdc, name or ""),), attrs, name=name
        )[0]

    def spectral_kernel(
        self,
        spec_in: Signal,
        *,
        kind: str,
        n_fft: int = 2048,
        hop: int = 512,
        n_bark: int = 24,
        attrs: Mapping[str, Any] | None = None,
        name: str | None = None,
    ) -> Signal:
        """Fixed frequency/time-axis STFT kernel (Bark agg/spread, flanking prom, Gauss)."""
        all_attrs = {
            "kind": str(kind),
            "n_fft": int(n_fft),
            "hop": int(hop),
            "n_bark": int(n_bark),
            **(attrs or {}),
        }
        return self._add(
            "SpectralKernel",
            (spec_in,),
            (("spec_ctrl", spec_in.pdc, name or ""),),
            all_attrs,
            name=name,
        )[0]

    def spectral_gain_apply(
        self,
        spec: Signal,
        *,
        rule: str,
        n_fft: int = 2048,
        hop: int = 512,
        ctrl_sigs: Sequence[Signal] = (),
        sc_spec: Signal | None = None,
        quiet_env: Signal | None = None,
        attrs: Mapping[str, Any] | None = None,
        name: str | None = None,
    ) -> Signal:
        """Apply spectral gain rule symmetrically to bins `k` and `N-k` (optional SC & QG)."""
        inps: list[Signal] = [spec, *ctrl_sigs]
        if sc_spec is not None:
            inps.append(sc_spec)
        if quiet_env is not None:
            inps.append(quiet_env)
        all_attrs = {
            "rule": str(rule),
            "n_fft": int(n_fft),
            "hop": int(hop),
            "n_ctrl": len(ctrl_sigs),
            "has_sc": sc_spec is not None,
            "has_qg": quiet_env is not None,
            **(attrs or {}),
        }
        return self._add(
            "SpectralGainApply",
            tuple(inps),
            (("spec_stereo", max(s.pdc for s in inps), name or ""),),
            all_attrs,
            name=name,
        )[0]

    def istft_synthesis(
        self,
        spec: Signal,
        *,
        n_fft: int = 2048,
        hop: int = 512,
        r_frames: int = 0,
        delta_mode: bool = False,
        ms_mode: Val | float | None = None,
        mon_mode: Val | float | None = None,
        mix: Val | float | None = None,
        name: str | None = None,
    ) -> Signal:
        """Exact Hann WOLA inverse STFT synthesis (4x or 8x COLA normalization)."""
        attrs: dict[str, Any] = {
            "n_fft": int(n_fft),
            "hop": int(hop),
            "r_frames": int(r_frames),
            "delta_mode": bool(delta_mode),
        }
        if ms_mode is not None:
            attrs["ms_mode"] = _as_val(ms_mode)
        if mon_mode is not None:
            attrs["mon_mode"] = _as_val(mon_mode)
        if mix is not None:
            attrs["mix"] = _as_val(mix)
        return self._add(
            "ISTFTSynthesis", (spec,), (("stereo", spec.pdc, name or ""),), attrs, name=name
        )[0]
