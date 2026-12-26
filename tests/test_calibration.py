"""Tests for `dsp_graph.calibration` (losses, E-series snapping, optimizer, evaluator)."""

from __future__ import annotations

import json
import math
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

import dsp_graph as dg
from dsp_graph.calibration import (
    LogBandSTFTLoss,
    MultiResMatchLoss,
    WelchSpectralMAELoss,
    calibrate_circuit,
    evaluate_capture_manifest,
    fc_to_rc,
    make_log_band_matrix,
    promote_attrs_to_params,
    rc_to_fc,
    snap_e12,
    snap_e24,
    snap_e96,
    snap_e_series,
)


def test_e_series_and_rc_helpers() -> None:
    assert snap_e12(1150.0) == 1200.0
    assert snap_e24(99000.0) == 100000.0
    assert snap_e24(1520.0) == 1500.0
    assert snap_e96(1002.0) == 1000.0
    assert snap_e_series(0.0, "E24") == 0.0
    with pytest.raises(ValueError, match="E-series"):
        snap_e_series(100.0, "E999")
    r_ohm, c_f = fc_to_rc(1000.0, r_ohm=10_000.0, series="E24")
    assert r_ohm == 10_000.0
    fc_actual = rc_to_fc(r_ohm, c_f)
    assert abs(fc_actual - 1000.0) < 60.0


def test_calibration_losses_zero_and_grad() -> None:
    sr = 48000.0
    bmat = make_log_band_matrix(2048, sr)
    assert bmat.shape[1] == 1025
    t = torch.arange(24000, dtype=torch.float32) / sr
    sig = (0.3 * torch.sin(2.0 * math.pi * 220.0 * t)).unsqueeze(0).unsqueeze(0).expand(2, 2, -1)
    pred = (sig * 1.4).clone().detach().requires_grad_(True)

    stft_l = LogBandSTFTLoss(sr=sr)
    welch_l = WelchSpectralMAELoss(sr=sr)
    multi_l = MultiResMatchLoss(sr=sr)

    assert float(stft_l(sig, sig).item()) < 1e-4
    assert float(welch_l(sig, sig).item()) < 1e-4
    assert float(multi_l(sig, sig).item()) < 1e-4

    loss = multi_l(pred, sig)
    assert float(loss.item()) > 1.0
    loss.backward()
    assert pred.grad is not None and float(pred.grad.abs().max().item()) > 0.0


def test_promote_and_calibrate_circuit_with_oversample() -> None:
    def _build_test_amp(gain_val: float, drive_val: float) -> dg.DspGraph:
        g = dg.GraphBuilder("cal_test_amp", desc="calibration test graph")
        lvl = g.param("level", "Level", 0.0, 2.0, 1.0, step=0.05)

        def _sub(sb: dg.GraphBuilder, s_in: dg.Signal) -> dg.Signal:
            return sb.waveshaper(
                s_in, "fast_tanh", attrs={"drive": drive_val, "norm": 1.0}, name="ws"
            )

        y = g.oversample(g.input("stereo"), factor=2, sub_fn=_sub, name="os2")
        y = g.gain(y, gain_val, name="trim")
        return g.build(g.gain(y, lvl, name="out"))

    base = _build_test_amp(gain_val=0.45, drive_val=1.2)
    target = _build_test_amp(gain_val=0.82, drive_val=2.6)

    promoted, key_map = promote_attrs_to_params(
        base, {"trim.gain": (0.1, 2.0), "os2/ws.drive": (0.5, 5.0)}
    )
    assert set(key_map.keys()) == {"trim.gain", "os2/ws.drive"}
    assert len(promoted.params) == len(base.params) + 2

    rng = np.random.default_rng(0)
    x = torch.from_numpy((0.25 * rng.standard_normal((2, 2, 16384))).astype(np.float32))
    mod_tgt = dg.compile_torch_module(target, sr=48000)
    with torch.no_grad():
        y_tgt = mod_tgt(x, param_overrides={"level": [0.8, 1.3]})

    res = calibrate_circuit(
        base,
        x,
        y_tgt,
        {"trim.gain": (0.1, 2.0), "os2/ws.drive": (0.5, 5.0)},
        param_overrides={"level": [0.8, 1.3]},
        sr=48000,
        steps=40,
        polish_steps=0,
        lr=0.15,
    )
    assert len(res.frozen_graph.params) == len(base.params)
    assert res.fit_loss < 2.0


def test_evaluate_capture_manifest() -> None:
    sr = 48000
    g = dg.GraphBuilder("eval_test", desc="eval test")
    gain_db = g.param("gain_db", "Gain (dB)", -12.0, 12.0, 0.0, step=0.1)
    y = g.gain(g.input("stereo"), g.derive("gl", dg.p_db_to_lin(gain_db)), name="g")
    gr = g.build(y)

    rng = np.random.default_rng(7)
    audio = (0.15 * rng.standard_normal(sr)).astype(np.float32)

    def _write_pcm16(path: Path, x: np.ndarray) -> None:
        pcm = np.clip(x * 32767.0, -32768.0, 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        renders = root / "renders"
        renders.mkdir()
        _write_pcm16(renders / "00_bypass.wav", audio)
        _write_pcm16(renders / "01_plus6.wav", audio * (10.0 ** (6.0 / 20.0)))
        manifest = {
            "schema_version": 1,
            "excitation": {"sr": sr, "guitar_span": [0, sr], "pink_lo": [0, sr]},
            "tracks": [
                {"name": "00_bypass", "params": {"power": 0.0}},
                {"name": "01_plus6", "params": {"power": 1.0, "gain": 6.0}},
            ],
        }
        mpath = root / "manifest.json"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
        rep = evaluate_capture_manifest(gr, mpath, lambda p: {"gain_db": float(p.get("gain", 0.0))})
        assert rep.n_tracks == 1
        assert rep.median_mae_db < 0.05
        assert rep.median_abs_drms_db < 0.05
        assert "eval_test" in rep.format_summary()
