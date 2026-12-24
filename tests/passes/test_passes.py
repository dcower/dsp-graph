"""Unit tests for all 4 compiler passes in `dsp_graph.passes`."""

from __future__ import annotations

import pytest
import torch

import dsp_graph as dg
from dsp_graph.passes.eel_allocator import EelMemAllocator, lint_eel_case_collisions, next_pow2
from dsp_graph.passes.env_batching import batch_parallel_env_followers
from dsp_graph.passes.lti_fusion import fuse_lti_chains
from dsp_graph.passes.pdc_align import analyze_pdc, emit_bypass_ring

SR = 44100


def _rand_audio(batch: int = 2, n: int = 1024, seed: int = 13) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 2, n, generator=g, dtype=torch.float32) * 0.3


def test_lti_fusion_equivalence_and_shared_rfft() -> None:
    gb = dg.GraphBuilder("pass_lti", desc="LTI fusion test")
    fc_lp = gb.param("fc_lp", "LP", 500.0, 8000.0, 2800.0)
    g_bell = gb.param("g_bell", "Bell", -6.0, 6.0, 3.0)
    x = gb.input()
    # Single-consumer chain of 3 LTI ops -> fuses into 1 rfft + 1 irfft
    c = gb.dc_block(x, 20.0, name="dc")
    c = gb.svf(c, "bell", 1000.0, q=1.2, gain_db=g_bell, name="bell")
    c = gb.svf(c, "lp2", fc_lp, name="lp")
    # Parallel fan-out from `x` -> shares rfft(x) with `dc`
    b_lo, b_hi = gb.lr4_split(x, (300.0,), name="xo")
    out = gb.parallel_sum((c, b_lo, b_hi), (0.5, 0.25, 0.25), name="sum")
    graph = gb.build(out)

    plan_on = fuse_lti_chains(graph, enabled=True)
    plan_off = fuse_lti_chains(graph, enabled=False)
    assert plan_on.enabled and not plan_off.enabled
    assert plan_on.raw_lti_nodes == 4
    assert plan_on.fused_rfft_count == 1
    assert plan_on.absorbed == frozenset({"bell", "lp"})
    assert len(plan_on.shared_rfft_groups) == 1
    assert plan_on.fused_irfft_count == 3  # 1 chain + 2 split bands
    assert plan_off.fused_rfft_count == 4

    mod_f = dg.compile_torch_module(graph, sr=SR, device="cpu", fuse_lti=True, batch_env=False)
    mod_u = dg.compile_torch_module(graph, sr=SR, device="cpu", fuse_lti=False, batch_env=False)
    x_b2 = _rand_audio(batch=2, n=1024)
    yf = mod_f(x_b2)
    yu = mod_u(x_b2)
    assert float((yf - yu).abs().max().item()) < 1e-5
    yf.pow(2).mean().backward()
    yu.pow(2).mean().backward()
    assert float((mod_f.raw_u.grad - mod_u.raw_u.grad).abs().max().item()) < 1e-5

    # bypass_when prevents chain absorption
    gb_bp = dg.GraphBuilder("pass_lti_byp", desc="LTI bypass test")
    xb = gb_bp.input()
    s1 = gb_bp.svf(xb, "lp2", 2000.0, bypass_when=0.0, name="s1")
    s2 = gb_bp.svf(s1, "hp2", 200.0, name="s2")
    plan_bp = fuse_lti_chains(gb_bp.build(s2), enabled=True)
    assert not plan_bp.absorbed


def test_env_batching_mono_and_stereo_equivalence() -> None:
    gb = dg.GraphBuilder("pass_env", desc="Env batching test")
    t1 = gb.param("t1", "T1", -30.0, -6.0, -18.0)
    t2 = gb.param("t2", "T2", -30.0, -6.0, -22.0)
    x = gb.input()
    b0, b1, b2 = gb.lr4_split(x, (250.0, 2500.0), name="xo")
    # 3 independent mono EnvFollowers sharing identical batch key
    e0 = gb.env_follower(b0, mode="power", hop=16, att_ms=5.0, rel_ms=40.0, name="e0")
    e1 = gb.env_follower(b1, mode="power", hop=16, att_ms=8.0, rel_ms=60.0, name="e1")
    e2 = gb.env_follower(b2, mode="power", hop=16, att_ms=12.0, rel_ms=90.0, name="e2")
    # 2 independent stereo unlinked EnvFollowers sharing identical batch key
    s0 = gb.env_follower(b0, mode="abs", hop=16, att_ms=4.0, rel_ms=30.0, link_expr=0.0, name="s0")
    s1 = gb.env_follower(b1, mode="abs", hop=16, att_ms=6.0, rel_ms=50.0, link_expr=0.0, name="s1")
    g0 = gb.gain_curve(
        e0, curve="soft_knee_comp", attrs={"thr_db": t1, "slope": 0.5, "max_gr_db": 6.0}
    )
    g1 = gb.gain_curve(
        e1, curve="soft_knee_comp", attrs={"thr_db": t2, "slope": 0.5, "max_gr_db": 6.0}
    )
    g2 = gb.gain_curve(
        e2, curve="soft_knee_comp", attrs={"thr_db": t1, "slope": 0.4, "max_gr_db": 6.0}
    )
    y0 = gb.mod_gain(gb.mod_gain(b0, g0), s0)
    y1 = gb.mod_gain(gb.mod_gain(b1, g1), s1)
    y2 = gb.mod_gain(b2, g2)
    graph = gb.build(gb.parallel_sum((y0, y1, y2), (1.0, 1.0, 1.0), name="sum"))

    lti_plan = fuse_lti_chains(graph, enabled=True)
    ep_on = batch_parallel_env_followers(graph, lti_plan, enabled=True)
    ep_off = batch_parallel_env_followers(graph, lti_plan, enabled=False)
    assert ep_on.enabled and not ep_off.enabled
    assert ep_on.raw_env_nodes == 5
    assert ep_on.batched_launches == 2  # 1 mono group (3) + 1 stereo group (2)
    assert ep_on.absorbed == frozenset({"e1", "e2", "s1"})
    assert ep_off.batched_launches == 5

    mod_b = dg.compile_torch_module(graph, sr=SR, device="cpu", fuse_lti=True, batch_env=True)
    mod_u = dg.compile_torch_module(graph, sr=SR, device="cpu", fuse_lti=True, batch_env=False)
    x_b2 = _rand_audio(batch=2, n=1024)
    yb = mod_b(x_b2)
    yu = mod_u(x_b2)
    assert float((yb - yu).abs().max().item()) < 1e-5
    yb.pow(2).mean().backward()
    yu.pow(2).mean().backward()
    assert float((mod_b.raw_u.grad - mod_u.raw_u.grad).abs().max().item()) < 1e-5


def test_pdc_align_analysis_and_branch_emission() -> None:
    gb = dg.GraphBuilder("pass_pdc", desc="PDC align test")
    x = gb.input()
    delayed = gb.delay_samples(x, 12, name="d12")
    fast = gb.gain(x, 0.5, name="dry")
    out = gb.parallel_sum((delayed, fast), (0.5, 0.5), name="sum")
    graph = gb.build(out)

    plan = analyze_pdc(graph)
    assert plan.output_pdc == 12
    assert not plan.has_dynamic_pdc
    assert plan.edge_deltas == {("sum", 1): 12}

    code = dg.emit_jsfx(graph)
    assert "Auto PDC branch align (+12 samples on sum_b1)" in code
    assert not lint_eel_case_collisions(code)

    # Dynamic PDC detection via Oversample 2x_or_4x
    gb_dyn = dg.GraphBuilder("pass_pdc_dyn", desc="Dynamic PDC")
    mode = gb_dyn.param("mode", "Mode", 0.0, 1.0, 0.0)
    xd = gb_dyn.input()
    yd = gb_dyn.oversample(
        xd,
        factor=4,
        mode_kind="2x_or_4x",
        mode_expr=mode,
        sub_fn=lambda sb, si: sb.waveshaper(si, "fast_tanh", attrs={"drive": 1.0}),
    )
    gr_dyn = gb_dyn.build(yd)
    plan_dyn = analyze_pdc(gr_dyn)
    assert plan_dyn.has_dynamic_pdc
    assert plan_dyn.output_pdc == 5

    # Mismatched output.pdc vs pdc_samples raises ValueError
    bad_graph = dg.DspGraph(
        name="bad_pdc",
        desc="bad",
        js_path="alchemist_gen/bad_pdc",
        category="bus",
        params=(),
        derived=(),
        nodes=graph.nodes,
        output=graph.output,
        pdc_samples=99,
    )
    with pytest.raises(ValueError, match=r"output\.pdc=12 != pdc_samples=99"):
        analyze_pdc(bad_graph)

    # emit_bypass_ring static & dynamic forms
    mem = EelMemAllocator()
    ring_s, lines_s = emit_bypass_ring(mem, 12, False)
    assert ring_s.stereo and ring_s.size == next_pow2(13)
    assert any("- 12)" in ln for ln in lines_s)
    ring_d, lines_d = emit_bypass_ring(mem, 5, True)
    assert ring_d.base >= ring_s.base + 2 * ring_s.size
    assert any("- pdc_delay)" in ln for ln in lines_d)


def test_eel_allocator_non_overlapping_and_case_lint() -> None:
    assert [next_pow2(n) for n in (0, 1, 2, 3, 5, 8, 9)] == [1, 1, 2, 4, 8, 8, 16]

    mem = EelMemAllocator()
    ranges: list[tuple[int, int]] = []

    def _record(start: int, length: int) -> None:
        end = start + length
        for rs, re in ranges:
            assert end <= rs or start >= re, f"Overlap [{start},{end}) vs [{rs},{re})"
        ranges.append((start, end))

    a0 = mem.alloc(10, align=4)
    _record(a0, 10)
    a1 = mem.alloc(32, align=8)
    assert a1 % 8 == 0
    _record(a1, 32)

    # 64K bank crossing avoidance
    mem.sync(65500)
    a_cross = mem.alloc(100, align=4, avoid_64k_cross=True)
    assert a_cross == 65536
    assert (a_cross & 0xFFFF) + 100 <= 65536
    _record(a_cross, 100)

    r_st = mem.alloc_stereo_ring("st", 20)
    assert r_st.stereo and r_st.size == 32 and r_st.mask == 31
    _record(r_st.base, 2 * r_st.size)

    r_mo = mem.alloc_mono_ring("mo", 64)
    assert not r_mo.stereo and r_mo.size == 64 and r_mo.mask == 63
    _record(r_mo.base, r_mo.size)

    assert mem.total_words == r_mo.base + r_mo.size
    init_lines = mem.emit_init_lines()
    assert init_lines[0] == f"memset(0, 0.0, {mem.total_words});"
    assert any("st_l =" in ln and "st_r =" in ln for ln in init_lines)
    assert any("mo_l =" in ln and "mo_r =" not in ln for ln in init_lines)

    # EEL2 case-collision linter ignores comments, strings, hex literals, and keywords
    clean_src = (
        "desc: Foo foo\n"
        "@init\n"
        "// bar Bar\n"
        '/* Baz baz */ s = "Qux qux"; h = 0xAbC;\n'
        "x = MIN(1.0, min(2.0, 3.0));\n"
    )
    assert lint_eel_case_collisions(clean_src) == []

    dirty_src = "@sample\nmyGain = 1.0;\nmygain = 0.5;\n"
    assert lint_eel_case_collisions(dirty_src) == [("mygain", ("myGain", "mygain"))]
