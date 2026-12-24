"""Unit tests for routing, spatial (`fdn`/`mod`), and spectral (`wola`/rules) ops."""

from __future__ import annotations

import math

import pytest
import torch

import dsp_graph as dg
from dsp_graph.ops.spectral_wola import get_wola_tables, list_spectral_rules
from dsp_graph.passes.eel_allocator import lint_eel_case_collisions

SR = 44100


def _rand_stereo(batch: int = 2, n: int = 1024, amp: float = 0.25, seed: int = 3) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 2, n, generator=g, dtype=torch.float32) * amp


def test_routing_ms_identity_gain_pan_dry_wet_and_utility_ops() -> None:
    x_b2 = _rand_stereo(batch=2, n=256)
    sc_b2 = _rand_stereo(batch=2, n=256, seed=9)

    # 1. M/S encode -> decode exact identity
    gb_ms = dg.GraphBuilder("rt_ms", desc="MS identity")
    _ = gb_ms.param("gain", "Gain", 0.5, 2.0, 1.0)
    x = gb_ms.input()
    y = gb_ms.from_ms(gb_ms.to_ms(x, name="enc"), name="dec")
    gr_ms = gb_ms.build(y)
    assert not lint_eel_case_collisions(dg.emit_jsfx(gr_ms))
    with torch.no_grad():
        out_ms = dg.compile_torch_module(gr_ms, sr=SR, device="cpu")(x_b2)
    assert torch.allclose(out_ms, x_b2, atol=1e-6)

    # 2. SplitCh -> MergeCh exact identity
    gb_sp = dg.GraphBuilder("rt_split", desc="Split/Merge identity")
    _ = gb_sp.param("gain", "Gain", 0.5, 2.0, 1.0)
    xs = gb_sp.input()
    c0, c1 = gb_sp.split_ch(xs, name="sp")
    gr_sp = gb_sp.build(gb_sp.merge_ch(c0, c1, channels="stereo", name="mg"))
    assert not lint_eel_case_collisions(dg.emit_jsfx(gr_sp))
    with torch.no_grad():
        out_sp = dg.compile_torch_module(gr_sp, sr=SR, device="cpu")(x_b2)
    assert torch.allclose(out_sp, x_b2, atol=1e-6)

    # 3. Independent L/R gain (pan) + dry/wet + MonoMix + MonoBlend + DelaySamples
    gb_g = dg.GraphBuilder("rt_gain_dw", desc="Gain/Pan/DryWet")
    gl = gb_g.param("gl", "GL", 0.0, 2.0, 0.5)
    gr_p = gb_g.param("gr", "GR", 0.0, 2.0, 1.5)
    mix = gb_g.param("mix", "Mix", 0.0, 1.0, 0.4)
    xg = gb_g.input()
    panned = gb_g.gain(xg, gl, gain_r=gr_p, name="pan")
    mixed = gb_g.wet_dry(xg, panned, mix, name="wd")
    gr_g = gb_g.build(mixed)
    assert not lint_eel_case_collisions(dg.emit_jsfx(gr_g))
    mod_g = dg.compile_torch_module(gr_g, sr=SR, device="cpu")
    y_g = mod_g(x_b2)
    expected_l = 0.6 * x_b2[:, 0] + 0.4 * (0.5 * x_b2[:, 0])
    expected_r = 0.6 * x_b2[:, 1] + 0.4 * (1.5 * x_b2[:, 1])
    assert torch.allclose(y_g[:, 0], expected_l, atol=1e-5)
    assert torch.allclose(y_g[:, 1], expected_r, atol=1e-5)
    y_g.pow(2).mean().backward()
    assert mod_g.raw_u.grad is not None and torch.all(torch.isfinite(mod_g.raw_u.grad))

    # 4. Select, Crossfade, MonoMix, MonoBlend, SidechainInput, DelaySamples
    gb_u = dg.GraphBuilder("rt_util", desc="Select/Crossfade/Mono/Delay")
    sel_p = gb_u.param("sel", "Sel", 0.0, 1.0, 1.0)
    xu = gb_u.input()
    sc = gb_u.sidechain_input()
    mm = gb_u.mono_mix(xu, name="mm")
    mb = gb_u.mono_blend(xu, 0.5, name="mb")
    dl = gb_u.delay_samples(xu, 6, name="dl")
    sel = gb_u.select(sel_p, mb, mm, name="sel")
    env = gb_u.env_follower(sc, mode="abs", hop=16, att_ms=2.0, rel_ms=20.0, name="env")
    cf = gb_u.crossfade(sel, dl, env, name="cf")
    gr_u = gb_u.build(cf)
    assert gr_u.has_sidechain
    assert gr_u.pdc_samples == 6
    assert not lint_eel_case_collisions(dg.emit_jsfx(gr_u))
    mod_u = dg.compile_torch_module(gr_u, sr=SR, device="cpu")
    y_u = mod_u(x_b2, key=sc_b2)
    assert y_u.shape == x_b2.shape and torch.all(torch.isfinite(y_u))
    # Pure MonoMix check: L == R == (L+R)/2
    gb_mm = dg.GraphBuilder("rt_mm", desc="mm")
    _ = gb_mm.param("gain", "Gain", 0.5, 2.0, 1.0)
    gr_mm = gb_mm.build(gb_mm.mono_mix(gb_mm.input()))
    with torch.no_grad():
        ymm = dg.compile_torch_module(gr_mm, sr=SR, device="cpu")(x_b2)
    assert torch.allclose(ymm[:, 0], ymm[:, 1], atol=1e-6)
    assert torch.allclose(ymm[:, 0], 0.5 * (x_b2[:, 0] + x_b2[:, 1]), atol=1e-6)


@pytest.mark.parametrize("n_lines", [4, 8])
def test_spatial_fdn_decay_stability_zero_and_b2(n_lines: int) -> None:
    gb = dg.GraphBuilder(f"fdn_{n_lines}", desc=f"FDN {n_lines}-line")
    rg = gb.param("room_gain", "RoomGain", 0.0, 2.0, 1.0)
    rt60 = gb.param("rt60", "RT60", 0.25, 1.5, 0.35)
    damp = gb.param("damp_hz", "Damp", 2000.0, 9000.0, 4500.0)
    x = gb.input()
    y = gb.hadamard_fdn(
        x,
        rg,
        n_lines=n_lines,
        rt60=rt60,
        damp_hz=damp,
        hp_hz=200.0,
        width=0.8,
        pre_delay_ms=2.0,
        fdn_lpf_hz=8000.0,
        er_db=-18.0,
        name="fdn",
    )
    graph = gb.build(y)
    assert not lint_eel_case_collisions(dg.emit_jsfx(graph))
    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")

    # Zero input => exact zero output
    with torch.no_grad():
        yz = mod(torch.zeros(2, 2, 1024, dtype=torch.float32))
    assert torch.all(torch.isfinite(yz))
    assert float(yz.abs().max().item()) == 0.0

    # Impulse decay & stability (short 8192-sample window)
    imp = torch.zeros(2, 2, 8192, dtype=torch.float32)
    imp[0, 0, 16] = 1.0
    imp[1, 1, 16] = 0.7
    mod.zero_grad(set_to_none=True)
    y_imp = mod(imp)
    assert y_imp.shape == imp.shape and torch.all(torch.isfinite(y_imp))
    # Tail energy in final quarter is strictly lower than early quarter (stable decay)
    e_early = float(y_imp[0, :, 1024:3072].pow(2).mean().item())
    e_late = float(y_imp[0, :, 6144:8192].pow(2).mean().item())
    assert e_early > 1e-6
    assert e_late < e_early

    y_imp.pow(2).mean().backward()
    assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))


def test_spatial_mod_quad_allpass_and_detune() -> None:
    x_b2 = _rand_stereo(batch=2, n=1024, amp=0.3, seed=5)
    z_b2 = torch.zeros_like(x_b2)

    for pure in (0.0, 1.0):
        gb = dg.GraphBuilder(f"qap_{int(pure)}", desc="QuadAllPass")
        mix = gb.param("mix", "Mix", 0.0, 1.0, 0.5)
        x = gb.input()
        graph = gb.build(gb.quad_allpass(x, mix, pure_quad=pure, name="qap"))
        assert not lint_eel_case_collisions(dg.emit_jsfx(graph))
        mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
        with torch.no_grad():
            assert float(mod(z_b2).abs().max().item()) == 0.0
        mod.zero_grad(set_to_none=True)
        y = mod(x_b2)
        assert y.shape == x_b2.shape and torch.all(torch.isfinite(y))
        if pure >= 0.5:
            # Pure quadrature emits anti-phase stereo pair [sq, -sq]
            assert torch.allclose(y[:, 0], -y[:, 1], atol=1e-5)
        y.pow(2).mean().backward()
        assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))

    gb_d = dg.GraphBuilder("dgd", desc="DualGrainDetune")
    mix_d = gb_d.param("mix", "Mix", 0.0, 1.0, 0.5)
    cents = gb_d.param("cents", "Cents", 1.0, 20.0, 8.0)
    xd = gb_d.input()
    gr_d = gb_d.build(gb_d.dual_grain_detune(xd, mix_d, cents, name="dgd"))
    assert not lint_eel_case_collisions(dg.emit_jsfx(gr_d))
    mod_d = dg.compile_torch_module(gr_d, sr=SR, device="cpu")
    with torch.no_grad():
        assert float(mod_d(z_b2).abs().max().item()) == 0.0
    mod_d.zero_grad(set_to_none=True)
    y_d = mod_d(x_b2)
    assert y_d.shape == x_b2.shape and torch.all(torch.isfinite(y_d))
    y_d.pow(2).mean().backward()
    assert mod_d.raw_u.grad is not None and torch.all(torch.isfinite(mod_d.raw_u.grad))


@pytest.mark.parametrize("n_fft,hop,ms_mode", [(512, 128, 0.0), (512, 64, 0.0), (512, 128, 1.0)])
def test_wola_unity_reconstruction(n_fft: int, hop: int, ms_mode: float) -> None:
    gb = dg.GraphBuilder(f"wola_{n_fft}_{hop}_{int(ms_mode)}", desc="WOLA unity")
    _ = gb.param("gain", "Gain", 0.5, 2.0, 1.0)
    x = gb.input()
    spec = gb.stft_analysis(x, n_fft=n_fft, hop=hop, ms_mode=ms_mode, name="stft")
    y = gb.istft_synthesis(spec, n_fft=n_fft, hop=hop, ms_mode=ms_mode, name="istft")
    graph = gb.build(y)
    assert graph.pdc_samples == n_fft - 1
    assert not lint_eel_case_collisions(dg.emit_jsfx(graph))
    mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
    x_b2 = _rand_stereo(batch=2, n=2048, amp=0.3, seed=17)
    x_b2.requires_grad_(True)
    out = mod(x_b2)
    assert out.shape == x_b2.shape and torch.all(torch.isfinite(out))
    # Interior region away from window boundaries reconstructs to machine precision
    err = float((out[..., n_fft:-n_fft] - x_b2[..., n_fft:-n_fft]).abs().max().item())
    assert err < 1e-5
    out.pow(2).mean().backward()
    assert x_b2.grad is not None and torch.all(torch.isfinite(x_b2.grad))

    # WOLA tables cache returns same object
    t1 = get_wola_tables(n_fft, hop, SR, torch.device("cpu"), torch.float32)
    t2 = get_wola_tables(n_fft, hop, SR, torch.device("cpu"), torch.float32)
    assert t1 is t2


def test_spectral_rules_stft_and_bark_b2_grads() -> None:
    expected_rules = {
        "auditory_unmask",
        "bark_unmask_sc",
        "deharsh_prom",
        "sub_contour_wiener",
        "tonal_fizz_dual",
    }
    assert set(list_spectral_rules()) == expected_rules

    n_fft, hop = 512, 128
    t = torch.arange(2048, dtype=torch.float32) / float(SR)
    tone = 0.25 * torch.sin(2.0 * math.pi * 2400.0 * t)
    x_b2 = _rand_stereo(batch=2, n=2048, amp=0.12, seed=21) + tone.view(1, 1, -1)
    sc_b2 = _rand_stereo(batch=2, n=2048, amp=0.15, seed=29)

    configs: dict[str, tuple[dict[str, object], bool, bool]] = {
        "deharsh_prom": (
            {
                "lo_hz": 1200.0,
                "hi_hz": 12000.0,
                "thresh_db": 3.0,
                "max_cut_db": 9.0,
                "strength": 1.2,
                "knee_db": 2.0,
                "attack_ms": 15.0,
                "release_ms": 80.0,
            },
            True,
            False,
        ),
        "sub_contour_wiener": (
            {
                "contrast_pct": 40.0,
                "mode": 0.0,
                "gain_db": 0.0,
                "low_hz": 40.0,
                "high_hz": 300.0,
                "ms_mode": 0.0,
                "side_contrast_pct": 0.0,
                "side_mode": 0.0,
                "monitor": 0.0,
                "k_cap": 64,
                "r_frames": 10,
            },
            False,
            False,
        ),
        "bark_unmask_sc": (
            {
                "min_hz": 200.0,
                "max_hz": 6000.0,
                "max_cut_db": 6.0,
                "depth_pct": 60.0,
                "margin_db": 3.0,
                "att_ms": 12.0,
                "rel_ms": 80.0,
                "mid_focus_pct": 50.0,
                "zero_sum_pct": 25.0,
                "sc_gate_db": -40.0,
                "transient_trig_pct": 50.0,
            },
            False,
            True,
        ),
        "auditory_unmask": (
            {
                "tame_pct": 50.0,
                "recover_pct": 30.0,
                "bright_tilt_db": 0.0,
                "low_limit_hz": 200.0,
                "high_limit_hz": 12000.0,
                "max_move_db": 4.0,
                "quiet_guard_db": -50.0,
            },
            False,
            False,
        ),
        "tonal_fizz_dual": (
            {
                "tonal_min_hz": 1200.0,
                "tonal_max_hz": 9000.0,
                "fizz_min_hz": 4000.0,
                "fizz_max_hz": 16000.0,
                "tonal_pct": 60.0,
                "fizz_pct": 40.0,
                "side_bias_pct": 70.0,
                "transient_protect_pct": 50.0,
                "rel_ms": 80.0,
                "quiet_guard_db": -50.0,
            },
            False,
            False,
        ),
    }

    for rule_name, (raw_attrs, needs_prom, needs_sc) in configs.items():
        gb = dg.GraphBuilder(f"sp_{rule_name}", desc=f"Spectral rule {rule_name}")
        gain_p = gb.param("in_gain", "InGain", 0.2, 2.0, 1.0)
        x = gb.gain(gb.input(), gain_p, name="ig")
        spec = gb.stft_analysis(x, n_fft=n_fft, hop=hop, name="an")
        ctrls: tuple[dg.Signal, ...] = ()
        if needs_prom:
            pe = gb.spectral_env(spec, att_ms=25.0, rel_ms=80.0, n_fft=n_fft, hop=hop, name="se")
            pr = gb.spectral_kernel(pe, kind="flanking_prom", n_fft=n_fft, hop=hop, name="sk")
            ctrls = (pr,)
        sc_spec = None
        if needs_sc:
            sc_spec = gb.stft_analysis(gb.sidechain_input(), n_fft=n_fft, hop=hop, name="scan")
        z_out = gb.spectral_gain_apply(
            spec,
            rule=rule_name,
            n_fft=n_fft,
            hop=hop,
            ctrl_sigs=ctrls,
            sc_spec=sc_spec,
            attrs=raw_attrs,
            name="ga",
        )
        out = gb.istft_synthesis(z_out, n_fft=n_fft, hop=hop, name="sy")
        if rule_name == "sub_contour_wiener":
            # sub_contour_wiener returns the spectral delta
            out = gb.parallel_sum((x, out), (1.0, 1.0), name="sum")
        graph = gb.build(out)
        assert not lint_eel_case_collisions(dg.emit_jsfx(graph))
        mod = dg.compile_torch_module(graph, sr=SR, device="cpu")
        kw = {"key": sc_b2} if needs_sc else {}
        mod.zero_grad(set_to_none=True)
        y = mod(x_b2, **kw)
        assert y.shape == x_b2.shape and torch.all(torch.isfinite(y))
        y.pow(2).mean().backward()
        assert mod.raw_u.grad is not None and torch.all(torch.isfinite(mod.raw_u.grad))
