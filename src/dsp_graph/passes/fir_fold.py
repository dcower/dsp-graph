"""Lossless static LTI -> `FirConv` folding (`fold_static_lti_into_fir`, `lower_long_lti_to_fir`)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from dsp_graph.core.graph import DspNode, Signal
from dsp_graph.core.params import eval_static_val, is_static_val
from dsp_graph.passes.eel_allocator import next_pow2

_ABQ_KEYS = ("bs2", "bs1", "bs0", "as2", "as1", "as0")
_TS_KEYS = ("bass", "mid", "treble", "r1", "r2", "r3", "r4", "c1", "c2", "c3")


def eval_static_lti_freqz_np(node: DspNode, n_fft: int, sr: float) -> np.ndarray | None:
    """Return exact float64 `rfft` response of a static single-input LTI node, or None if not static."""
    ad = node.attr_dict()
    sr_s = max(float(sr), 8000.0)
    w = (2.0 * math.pi / float(n_fft)) * np.arange(n_fft // 2 + 1, dtype=np.float64)
    z1 = np.exp(-1j * w)
    z2 = z1 * z1

    if node.op == "Gain":
        if "gain_r" in ad or not is_static_val(ad["gain"]):
            return None
        g = eval_static_val(ad["gain"], sr_s)
        return np.full(n_fft // 2 + 1, complex(g, 0.0), dtype=np.complex128)

    if node.op == "AnalogBiquad":
        if not all(is_static_val(ad[k]) for k in _ABQ_KEYS):
            return None
        bs2, bs1, bs0, as2, as1, as0 = (eval_static_val(ad[k], sr_s) for k in _ABQ_KEYS)
        k = 2.0 * sr_s
        if abs(as2) < 1e-24 and abs(bs2) < 1e-24:
            a0 = as1 * k + as0
            b0, b1, b2 = (bs1 * k + bs0) / a0, (bs0 - bs1 * k) / a0, 0.0
            a1, a2 = (as0 - as1 * k) / a0, 0.0
        else:
            k2 = k * k
            a0 = as2 * k2 + as1 * k + as0
            b0 = (bs2 * k2 + bs1 * k + bs0) / a0
            b1 = 2.0 * (bs0 - bs2 * k2) / a0
            b2 = (bs2 * k2 - bs1 * k + bs0) / a0
            a1 = 2.0 * (as0 - as2 * k2) / a0
            a2 = (as2 * k2 - as1 * k + as0) / a0
        return (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)

    if node.op == "SVF":
        if ad.get("bypass_when") is not None:
            return None
        mode, impl = str(ad["mode"]), str(ad.get("impl", "svf"))
        if not all(is_static_val(ad[k]) for k in ("fc_hz", "q", "gain_db")):
            return None
        fc = eval_static_val(ad["fc_hz"], sr_s)
        q = eval_static_val(ad["q"], sr_s)
        gdb = eval_static_val(ad["gain_db"], sr_s)
        if mode == "hp1":
            a = math.exp(-2.0 * math.pi * max(1.0, fc) / sr_s)
            return ((1.0 + a) * 0.5 * (1.0 - z1)) / (1.0 - a * z1)
        if impl == "bq" and mode in ("lp2", "hp2", "bp", "ap2"):
            w0 = 2.0 * math.pi * max(15.0, min(fc, 0.44 * sr_s)) / sr_s
            cw, sw = math.cos(w0), math.sin(w0)
            alpha = sw / (2.0 * max(q, 0.1)) if mode == "bp" else sw * math.sqrt(0.5)
            a0 = 1.0 + alpha
            if mode == "lp2":
                b0 = (0.5 * (1.0 - cw)) / a0
                b1, b2 = (1.0 - cw) / a0, b0
            elif mode == "hp2":
                b0 = (0.5 * (1.0 + cw)) / a0
                b1, b2 = -(1.0 + cw) / a0, b0
            elif mode == "bp":
                b0, b1, b2 = alpha / a0, 0.0, -alpha / a0
            else:
                b0, b1, b2 = (1.0 - alpha) / a0, (-2.0 * cw) / a0, 1.0
            a1 = (-2.0 * cw) / a0
            a2 = (1.0 - alpha) / a0 if mode != "ap2" else b0
            return (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)
        ch, sh = np.cos(0.5 * w), np.sin(0.5 * w)
        if mode == "bell":
            A = 10.0 ** (gdb / 40.0)
            g = math.tan(math.pi * min(max(fc, 15.0), 0.45 * sr_s) / sr_s)
            kv = 1.0 / max(q * A, 0.05)
            m0, m1, m2 = 1.0, kv * (A * A - 1.0), 0.0
        elif mode == "ls":
            A, qs = 10.0 ** (gdb / 40.0), max(q, 0.1)
            g = math.tan(math.pi * min(max(fc, 15.0), 0.42 * sr_s) / sr_s) / math.sqrt(max(A, 0.1))
            kv, m0, m1, m2 = 1.0 / qs, 1.0, (A - 1.0) / qs, A * A - 1.0
        elif mode == "hs":
            A, qs = 10.0 ** (gdb / 40.0), max(q, 0.1)
            g = math.tan(math.pi * min(max(fc, 15.0), 0.44 * sr_s) / sr_s) * math.sqrt(max(A, 0.1))
            kv, m0, m1, m2 = 1.0 / qs, A * A, ((1.0 - A) * A) / qs, 1.0 - A * A
        else:
            g = math.tan(math.pi * min(max(fc, 15.0), 0.44 * sr_s) / sr_s)
            kv = 1.0 / max(q, 0.1)
            m0, m1, m2 = (
                (0.0, 0.0, 1.0)
                if mode == "lp2"
                else (
                    (1.0, -kv, -1.0)
                    if mode == "hp2"
                    else ((0.0, kv, 0.0) if mode == "bp" else (1.0, -2.0 * kv, 0.0))
                )
            )
        ch2, sh2, sc = ch * ch, sh * sh, sh * ch
        g2c2 = (g * g) * ch2
        dr, di = g2c2 - sh2, (g * kv) * sc
        nr, ni = m0 * dr + m2 * g2c2, (m0 * kv + m1) * (g * sc)
        return (nr + 1j * ni) / (dr + 1j * di)

    if node.op == "ToneStack":
        if not all(is_static_val(ad[k]) for k in _TS_KEYS):
            return None
        bp = max(1e-4, min(1.0, eval_static_val(ad["bass"], sr_s)))
        mp = max(1e-4, min(1.0, eval_static_val(ad["mid"], sr_s)))
        tp = max(0.0, min(1.0, eval_static_val(ad["treble"], sr_s)))
        r1, r2, r3, r4 = (eval_static_val(ad[k], sr_s) * 1e-3 for k in ("r1", "r2", "r3", "r4"))
        cap1, cap2, cap3 = (eval_static_val(ad[k], sr_s) * 1e3 for k in ("c1", "c2", "c3"))
        rb, rm = bp * r2, mp * r3
        c12, c13, c23, c123 = cap1 * cap2, cap1 * cap3, cap2 * cap3, cap1 * cap2 * cap3
        rbm, r14 = rb + rm, r1 + r4
        b1 = tp * cap1 * r1 + (cap1 + cap2) * rbm + cap3 * rm
        b2 = (
            tp * (c12 + c13) * r1 * r4
            + c12 * r14 * rbm
            + c13 * (r1 * rm + r4 * rbm + rb * rm)
            + c23 * rb * rm
        )
        b3 = c123 * (tp * r1 * r4 * rb + r14 * rb * rm)
        a1 = cap1 * (r1 + rbm) + cap2 * (r4 + rbm) + cap3 * (r4 + rm)
        a2 = (
            c12 * (r1 * r4 + r14 * rbm)
            + c13 * (r1 * r4 + r1 * rm + r4 * rbm + rb * rm)
            + c23 * (r4 * rb + rb * rm)
        )
        a3 = c123 * (r1 * r4 * rb + r14 * rb * rm)
        k = 2.0 * sr_s
        k2, k3 = k * k, k * k * k
        bk3, bk2, bk1 = b3 * k3, b2 * k2, b1 * k
        ak3, ak2, ak1 = a3 * k3, a2 * k2, a1 * k
        A0 = max(ak3 + ak2 + ak1 + 1.0, 1e-18)
        z3 = z2 * z1
        B0 = (bk3 + bk2 + bk1) / A0
        B1 = (-3.0 * bk3 - bk2 + bk1) / A0
        B2 = (3.0 * bk3 - bk2 - bk1) / A0
        B3 = (-bk3 + bk2 - bk1) / A0
        A1 = (-3.0 * ak3 - ak2 + ak1 + 3.0) / A0
        A2 = (3.0 * ak3 - ak2 - ak1 + 3.0) / A0
        A3 = (-ak3 + ak2 - ak1 + 1.0) / A0
        return (B0 + B1 * z1 + B2 * z2 + B3 * z3) / (1.0 + A1 * z1 + A2 * z2 + A3 * z3)

    return None


def _cc_local(nodes: Sequence[DspNode], output: Signal) -> dict[tuple[str, int], int]:
    cc: dict[tuple[str, int], int] = {}
    for n in nodes:
        for inp in n.inputs:
            k = (inp.node_id, inp.port)
            cc[k] = cc.get(k, 0) + 1
    ok = (output.node_id, output.port)
    cc[ok] = cc.get(ok, 0) + 1
    return cc


def fold_static_lti_into_fir(
    nodes: Sequence[DspNode],
    output: Signal,
    *,
    sr: float,
    max_tail_ratio: float = 1e-10,
) -> tuple[tuple[DspNode, ...], Signal, int]:
    """Fold adjacent static LTI filters into dual-mono `FirConv` taps whenever tail < -100 dB."""
    cur_nodes = tuple(nodes)
    cur_out = output
    folded = 0

    for _ in range(32):
        cc = _cc_local(cur_nodes, cur_out)
        nmap = {n.id: n for n in cur_nodes}
        did_fold = False

        for idx, n in enumerate(cur_nodes):
            if n.op != "FirConv" or n.attr("taps_r") is not None:
                continue
            taps = np.asarray(n.attr("taps"), dtype=np.float64)
            n_taps = len(taps)
            n_fft = 1 << max(13, (4 * n_taps - 1).bit_length())
            H_ir = np.fft.rfft(taps, n=n_fft)

            pred = nmap.get(n.inputs[0].node_id)
            if pred is not None and cc.get((pred.id, 0), 0) == 1:
                H_f = eval_static_lti_freqz_np(pred, n_fft, sr)
                if H_f is not None:
                    h_full = np.fft.irfft(H_ir * H_f, n=n_fft)
                    tot_e = float(np.sum(h_full * h_full)) + 1e-30
                    if float(np.sum(h_full[n_taps:] ** 2)) / tot_e < max_tail_ratio:
                        new_taps = tuple(float(v) for v in h_full[:n_taps])
                        new_attrs = tuple((k, new_taps if k == "taps" else v) for k, v in n.attrs)
                        n2 = DspNode(n.id, "FirConv", pred.inputs, new_attrs, n.outputs)
                        cur_nodes = tuple(
                            n2 if x.id == n.id else x for x in cur_nodes if x.id != pred.id
                        )
                        folded += 1
                        did_fold = True
                        break

            if cc.get((n.id, 0), 0) == 1:
                succ = next(
                    (x for x in cur_nodes[idx + 1 :] if any(s.node_id == n.id for s in x.inputs)),
                    None,
                )
                if succ is not None and len(succ.inputs) == 1:
                    H_f = eval_static_lti_freqz_np(succ, n_fft, sr)
                    if H_f is not None:
                        h_full = np.fft.irfft(H_ir * H_f, n=n_fft)
                        tot_e = float(np.sum(h_full * h_full)) + 1e-30
                        if float(np.sum(h_full[n_taps:] ** 2)) / tot_e < max_tail_ratio:
                            new_taps = tuple(float(v) for v in h_full[:n_taps])
                            new_attrs = tuple(
                                (k, new_taps if k == "taps" else v) for k, v in n.attrs
                            )
                            n2 = DspNode(n.id, "FirConv", n.inputs, new_attrs, n.outputs)
                            old_k = (succ.id, 0)
                            new_s = n2.outputs[0]
                            rew_list: list[DspNode] = []
                            for x in cur_nodes:
                                if x.id == succ.id:
                                    continue
                                if x.id == n.id:
                                    rew_list.append(n2)
                                else:
                                    ni = tuple(
                                        new_s if (s.node_id, s.port) == old_k else s
                                        for s in x.inputs
                                    )
                                    rew_list.append(
                                        DspNode(x.id, x.op, ni, x.attrs, x.outputs)
                                        if ni != x.inputs
                                        else x
                                    )
                            cur_nodes = tuple(rew_list)
                            if (cur_out.node_id, cur_out.port) == old_k:
                                cur_out = new_s
                            folded += 1
                            did_fold = True
                            break
        if not did_fold:
            break
    return cur_nodes, cur_out, folded


_STATIC_LTI_FILTER_OPS = frozenset({"SVF", "AnalogBiquad", "ToneStack"})


def lower_long_lti_to_fir(
    nodes: Sequence[DspNode],
    output: Signal,
    *,
    sr: float,
    min_chain_len: int = 10,
    fir_len: int = 2048,
    block_size: int = 256,
    max_tail_ratio: float = 1e-10,
) -> tuple[tuple[DspNode, ...], Signal, int]:
    """Lower contiguous cascades of `>= min_chain_len` static stereo LTI filters to one `FirConv`.

    Only replaces a cascade when its combined impulse response decays below `max_tail_ratio`
    (`-100 dB` by default) within `<= fir_len` taps, automatically trimming to the shortest
    block-aligned length (or 0-PDC direct FIR when `<= 32` taps). Chains with slow low-frequency
    resonances whose tail exceeds `max_tail_ratio` remain untouched in time-domain.
    """
    cur_nodes = tuple(nodes)
    cur_out = output
    bs = next_pow2(max(16, int(block_size)))
    max_len = max(bs, min(8192, int(fir_len)))
    n_fft = 1 << max(13, (4 * max_len - 1).bit_length())
    lowered = 0

    for _ in range(16):
        cc = _cc_local(cur_nodes, cur_out)
        nmap = {n.id: n for n in cur_nodes}
        # Precompute frequency responses for static single-input stereo LTI candidates
        freqz_map: dict[str, np.ndarray] = {}
        for n in cur_nodes:
            if (
                n.op in (*_STATIC_LTI_FILTER_OPS, "Gain")
                and len(n.inputs) == 1
                and len(n.outputs) == 1
                and n.inputs[0].channels == "stereo"
                and n.outputs[0].channels == "stereo"
            ):
                hf = eval_static_lti_freqz_np(n, n_fft, sr)
                if hf is not None:
                    freqz_map[n.id] = hf

        # Identify maximal single-consumer linear chains ending at each candidate tail
        did_lower = False
        visited_tails: set[str] = set()
        for tail in cur_nodes:
            if tail.id not in freqz_map or tail.id in visited_tails:
                continue
            # Only start from the end of a chain (either cc!=1 or consumer is not in freqz_map)
            if cc.get((tail.id, 0), 0) == 1:
                succ = next(
                    (
                        x
                        for x in cur_nodes
                        if len(x.inputs) == 1
                        and x.inputs[0].node_id == tail.id
                        and x.inputs[0].port == 0
                    ),
                    None,
                )
                if succ is not None and succ.id in freqz_map:
                    continue

            chain: list[DspNode] = [tail]
            cur = tail
            while True:
                pred = nmap.get(cur.inputs[0].node_id)
                if (
                    pred is None
                    or cur.inputs[0].port != 0
                    or pred.id not in freqz_map
                    or cc.get((pred.id, 0), 0) != 1
                ):
                    break
                chain.append(pred)
                cur = pred
            chain.reverse()
            visited_tails.add(tail.id)

            n_filters = sum(1 for c in chain if c.op in _STATIC_LTI_FILTER_OPS)
            if n_filters < min_chain_len:
                continue

            h_tot = np.ones(n_fft // 2 + 1, dtype=np.complex128)
            for c in chain:
                h_tot *= freqz_map[c.id]
            h_full = np.fft.irfft(h_tot, n=n_fft)
            tot_e = float(np.sum(h_full * h_full)) + 1e-30

            # Pick shortest valid tap length meeting the lossless tail energy threshold
            cand_lens: list[int] = [24]
            ln = bs
            while ln < max_len:
                cand_lens.append(ln)
                ln += bs
            cand_lens.append(max_len)
            chosen_len: int | None = None
            for cl in cand_lens:
                if float(np.sum(h_full[cl:] ** 2)) / tot_e < max_tail_ratio:
                    chosen_len = cl
                    break
            if chosen_len is None:
                continue

            eff_bs = 0 if chosen_len <= 24 else bs
            new_taps = tuple(float(v) for v in h_full[:chosen_len])
            head = chain[0]
            new_out = Signal(
                tail.id, 0, "stereo", head.inputs[0].pdc + eff_bs, tail.outputs[0].name
            )
            fir_node = DspNode(
                tail.id,
                "FirConv",
                head.inputs,
                (("taps", new_taps), ("taps_r", None), ("block_size", eff_bs)),
                (new_out,),
            )
            drop_ids = {c.id for c in chain[:-1]}
            cur_nodes = tuple(
                fir_node if x.id == tail.id else x for x in cur_nodes if x.id not in drop_ids
            )
            if cur_out.node_id == tail.id and cur_out.port == 0:
                cur_out = new_out
            lowered += 1
            did_lower = True
            break
        if not did_lower:
            break
    return cur_nodes, cur_out, lowered
