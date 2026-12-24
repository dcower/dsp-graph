"""WOLA / STFT spectral-domain Alchemist plugins."""

from __future__ import annotations

from dsp_graph.builder import GraphBuilder
from dsp_graph.core.graph import DspGraph
from dsp_graph.core.params import p_cond_lt
from dsp_graph.core.registry import register_plugin


@register_plugin(
    "spectral_deharsh",
    domain="spectral",
    summary="75%-overlap Hann WOLA STFT resonant-prominence de-harsher (pdc=2047).",
)
def build_spectral_deharsh() -> DspGraph:
    """75%-overlap Hann WOLA STFT (N=2048, hop=512) resonant-prominence de-harsher."""
    b = GraphBuilder(
        "spectral_deharsh",
        desc="Alchemist Differentiable Spectral-Prominence De-Harsher",
        category="bus",
        comments=(
            "Generated via STFTAnalysis -> SpectralEnv -> SpectralKernel -> SpectralGainApply -> ISTFTSynthesis.",
        ),
    )
    lo_hz = b.param("lo_hz", "Lo Freq (Hz)", 200.0, 8000.0, 1500.0, step=10.0)
    hi_hz = b.param("hi_hz", "Hi Freq (Hz)", 2500.0, 18000.0, 12000.0, step=10.0)
    thr_db = b.param("thresh_db", "Threshold (dB)", 0.5, 12.0, 3.0, step=0.1)
    max_cut = b.param("max_cut_db", "Max Cut (dB)", 0.0, 18.0, 9.0, step=0.1)
    strength = b.param("strength", "Strength", 0.0, 2.5, 1.0, step=0.05)
    knee_db = b.param("knee_db", "Knee (dB)", 0.5, 6.0, 2.0, step=0.1)
    att_ms = b.param("attack_ms", "Attack (ms)", 2.0, 100.0, 15.0, step=0.5)
    rel_ms = b.param("release_ms", "Release (ms)", 20.0, 400.0, 90.0, step=1.0)

    x = b.input("stereo")
    Z = b.stft_analysis(x, n_fft=2048, hop=512, name="stft")
    p_env = b.spectral_env(Z, att_ms=25.0, rel_ms=80.0, n_fft=2048, hop=512, name="penv")
    prom = b.spectral_kernel(p_env, kind="flanking_prom", n_fft=2048, hop=512, name="prom")
    Z_out = b.spectral_gain_apply(
        Z,
        rule="deharsh_prom",
        n_fft=2048,
        hop=512,
        ctrl_sigs=(prom,),
        attrs={
            "lo_hz": lo_hz,
            "hi_hz": hi_hz,
            "thresh_db": thr_db,
            "max_cut_db": max_cut,
            "strength": strength,
            "knee_db": knee_db,
            "attack_ms": att_ms,
            "release_ms": rel_ms,
        },
        name="apply",
    )
    return b.build(b.istft_synthesis(Z_out, n_fft=2048, hop=512, name="istft"))


@register_plugin(
    "bark_unmask_eq",
    domain="spectral",
    summary="24-Bark Schroeder simultaneous cross-track unmasker with SC ch 3/4 (pdc=1023).",
)
def build_bark_unmask_eq() -> DspGraph:
    """24-Bark Schroeder simultaneous cross-track unmasker (ch 1/2 masker, ch 3/4 target SC)."""
    b = GraphBuilder(
        "bark_unmask_eq",
        desc="Alchemist Bark Unmask EQ (24-Bark Schroeder Simultaneous Cross-Track Unmasker)",
        category="edge",
        comments=(
            "Generated via dual STFTAnalysis + SpectralGainApply(bark_unmask_sc) + ISTFTSynthesis.",
        ),
    )
    min_hz = b.param("min_hz", "Min Freq (Hz)", 60.0, 4000.0, 180.0, step=10.0)
    max_hz = b.param("max_hz", "Max Freq (Hz)", 1500.0, 14000.0, 6500.0, step=100.0)
    max_cut = b.param("max_cut_db", "Max Cut (dB)", 0.0, 10.0, 3.5, step=0.1)
    depth_pct = b.param("depth_pct", "Depth (%)", 0.0, 100.0, 45.0, step=1.0)
    margin_db = b.param("margin_db", "Margin (dB)", -12.0, 24.0, 4.0, step=0.5)
    att_ms = b.param("att_ms", "Attack (ms)", 1.0, 30.0, 5.0, step=1.0)
    rel_ms = b.param("rel_ms", "Release (ms)", 15.0, 200.0, 55.0, step=5.0)
    mid_foc = b.param("mid_focus_pct", "Mid Focus (%)", 0.0, 100.0, 80.0, step=1.0)
    zsum_pct = b.param("zero_sum_pct", "Zero-Sum Comp (%)", 0.0, 100.0, 50.0, step=1.0)
    sc_gate = b.param("sc_gate_db", "SC Gate (dBFS)", -75.0, -20.0, -52.0, step=1.0)
    wet_pct = b.param("wet_pct", "Wet (%)", 0.0, 100.0, 100.0, step=1.0)
    trig_pct = b.param("transient_trig_pct", "Transient Trigger (%)", 0.0, 100.0, 0.0, step=1.0)

    wet = b.derive("wet", wet_pct * 0.01)
    x = b.input("stereo")
    sc = b.sidechain_input((2, 3), name="sc")
    Z = b.stft_analysis(x, n_fft=1024, hop=256, name="stft_m")
    Z_sc = b.stft_analysis(sc, n_fft=1024, hop=256, name="stft_sc")
    Z_out = b.spectral_gain_apply(
        Z,
        rule="bark_unmask_sc",
        n_fft=1024,
        hop=256,
        sc_spec=Z_sc,
        attrs={
            "min_hz": min_hz,
            "max_hz": max_hz,
            "max_cut_db": max_cut,
            "depth_pct": depth_pct,
            "margin_db": margin_db,
            "att_ms": att_ms,
            "rel_ms": rel_ms,
            "mid_focus_pct": mid_foc,
            "zero_sum_pct": zsum_pct,
            "sc_gate_db": sc_gate,
            "transient_trig_pct": trig_pct,
        },
        name="apply",
    )
    y_wet = b.istft_synthesis(Z_out, n_fft=1024, hop=256, name="istft")
    return b.build(b.wet_dry(x, y_wet, wet, name="wet_mix"))


@register_plugin(
    "auditory_unmask_eq",
    domain="spectral",
    summary="24-Bark masking & entropy dynamic mastering EQ with HP150 log-RMS Quiet Guard (pdc=2047).",
)
def build_auditory_unmask_eq() -> DspGraph:
    """24-Bark masking & entropy dynamic mastering EQ with Parseval HP150 log-RMS Quiet Guard."""
    b = GraphBuilder(
        "auditory_unmask_eq",
        desc="Alchemist Auditory Unmask EQ (24-Bark Masking & Entropy Dynamic Mastering EQ)",
        category="master",
        comments=(
            "Generated via STFTAnalysis -> SpectralGainApply(auditory_unmask + HP150 log-RMS QG) -> ISTFTSynthesis.",
        ),
    )
    tame = b.param("unmask_tame_pct", "Tame (%)", 0.0, 100.0, 30.0, step=1.0)
    rec = b.param("unmask_recover_pct", "Recover (%)", 0.0, 100.0, 25.0, step=1.0)
    tilt = b.param("unmask_bright_tilt_db", "Bright Tilt (dB/oct)", -2.0, 2.0, 0.0, step=0.05)
    lo_lim = b.param("low_limit_hz", "Low Limit (Hz)", 30.0, 400.0, 90.0, step=5.0)
    hi_lim = b.param("high_limit_hz", "High Limit (Hz)", 4000.0, 18000.0, 14000.0, step=100.0)
    mm = b.param("unmask_max_move_db", "Max Move (dB)", 0.0, 6.0, 2.5, step=0.1)
    qg_db = b.param("quiet_guard_db", "Quiet Guard (dBFS)", -45.0, -10.0, -24.0, step=1.0)
    wet_pct = b.param("wet_pct", "Wet (%)", 0.0, 100.0, 100.0, step=1.0)

    wet = b.derive("wet", wet_pct * 0.01)
    x = b.input("stereo")
    Z = b.stft_analysis(x, n_fft=2048, hop=512, name="stft")
    Z_out = b.spectral_gain_apply(
        Z,
        rule="auditory_unmask",
        n_fft=2048,
        hop=512,
        attrs={
            "tame_pct": tame,
            "recover_pct": rec,
            "bright_tilt_db": tilt,
            "low_limit_hz": lo_lim,
            "high_limit_hz": hi_lim,
            "max_move_db": mm,
            "quiet_guard_db": qg_db,
        },
        name="apply",
    )
    y_wet = b.istft_synthesis(Z_out, n_fft=2048, hop=512, name="istft")
    return b.build(b.wet_dry(x, y_wet, wet, name="wet_mix"))


@register_plugin(
    "sub_contour",
    domain="spectral",
    summary="Linear-phase 8x-overlap Hann WOLA STFT low-end contrast processor (pdc=9215).",
)
def build_sub_contour() -> DspGraph:
    """Linear-phase 8x-overlap Hann WOLA STFT low-end contrast processor (pdc=9215)."""
    b = GraphBuilder(
        "sub_contour",
        desc="Alchemist Sub Contour (Linear-Phase Spectral-Temporal Low-End Contrast)",
        category="master",
        comments=(
            "Generated via dual-channel packed STFTAnalysis(4096, 512, r_frames=10) + Wiener-Sigmoid delta-add.",
        ),
    )
    contr = b.param(
        "sub_contrast_pct", "Contrast (%)", -100.0, 100.0, 0.0, step=1.0, torch_init=25.0
    )
    mode = b.param(
        "mode", "Mode", 0.0, 1.0, 0.0, step=1.0, enum_labels=("Punchy", "Smooth"), learnable=False
    )
    gain_db = b.param("sub_gain_db", "Gain (dB)", -6.0, 6.0, 0.0, step=0.1, torch_init=0.5)
    lo_hz = b.param("sub_low_hz", "Low Freq (Hz)", 20.0, 250.0, 20.0, step=1.0)
    hi_hz = b.param("sub_high_hz", "High Freq (Hz)", 60.0, 300.0, 250.0, step=1.0)
    ch_mode = b.param(
        "channel_mode",
        "Channel Mode",
        0.0,
        1.0,
        0.0,
        step=1.0,
        enum_labels=("Stereo", "Mid/Side"),
        learnable=False,
    )
    side_c = b.param(
        "side_contrast_pct",
        "Side Contrast (%) [M/S]",
        -100.0,
        100.0,
        0.0,
        step=1.0,
        learnable=False,
    )
    side_m = b.param(
        "side_mode",
        "Side Mode [M/S]",
        0.0,
        1.0,
        0.0,
        step=1.0,
        enum_labels=("Punchy", "Smooth"),
        learnable=False,
    )
    mon = b.param(
        "monitor",
        "Monitor",
        0.0,
        2.0,
        0.0,
        step=1.0,
        enum_labels=("Normal", "Listen (Diff)", "Solo Action Region"),
        learnable=False,
    )
    mix_pct = b.param("mix_pct", "Mix (%)", 0.0, 100.0, 100.0, step=1.0)

    mix = b.derive("mix", mix_pct * 0.01)
    x = b.input("stereo")
    Z = b.stft_analysis(
        x, n_fft=4096, hop=512, r_frames=10, ms_mode=ch_mode, k_cap=128, name="stft"
    )
    Z_out = b.spectral_gain_apply(
        Z,
        rule="sub_contour_wiener",
        n_fft=4096,
        hop=512,
        attrs={
            "k_cap": 128,
            "r_frames": 10,
            "contrast_pct": contr,
            "mode": mode,
            "gain_db": gain_db,
            "low_hz": lo_hz,
            "high_hz": hi_hz,
            "ms_mode": ch_mode,
            "side_contrast_pct": side_c,
            "side_mode": side_m,
            "monitor": mon,
        },
        name="apply",
    )
    delta = b.istft_synthesis(
        Z_out, n_fft=4096, hop=512, r_frames=10, delta_mode=True, ms_mode=ch_mode, name="istft"
    )
    normal = b.parallel_sum((x, delta), (1.0, mix), name="add_delta")
    out = b.select(p_cond_lt(mon, 0.5, 1.0, 0.0), normal, delta, name="mon_sel")
    return b.build(out)


@register_plugin(
    "tonal_fizz_suppressor",
    domain="spectral",
    summary="Dual-criterion 24-Bark SFM tonal whistle killer + pink-rock fizz silk suppressor (pdc=2047).",
)
def build_tonal_fizz_suppressor() -> DspGraph:
    """Dual-criterion 24-Bark SFM tonal whistle killer + pink-rock fizz silk suppressor."""
    b = GraphBuilder(
        "tonal_fizz_suppressor",
        desc="Alchemist Tonal & Fizz Suppressor (Dual-Criterion 24-Bark SFM + Pink-Tilt)",
        category="leaf",
        comments=(
            "Generated via STFTAnalysis -> SpectralGainApply(tonal_fizz_dual) -> ISTFTSynthesis.",
        ),
    )
    ton_lo = b.param("tonal_min_hz", "Tonal Min Freq (Hz)", 300.0, 3000.0, 1000.0, step=25.0)
    ton_hi = b.param("tonal_max_hz", "Tonal Max Freq (Hz)", 2500.0, 14000.0, 6500.0, step=100.0)
    fiz_lo = b.param("fizz_min_hz", "Fizz Min Freq (Hz)", 1500.0, 7000.0, 3200.0, step=50.0)
    fiz_hi = b.param("fizz_max_hz", "Fizz Max Freq (Hz)", 5000.0, 16000.0, 10500.0, step=100.0)
    ton_p = b.param("tonal_pct", "Tonal Suppress (%)", 0.0, 100.0, 45.0, step=1.0)
    fiz_p = b.param("fizz_pct", "Fizz Silk (%)", 0.0, 100.0, 45.0, step=1.0)
    side_b = b.param("side_bias_pct", "Fizz Side Bias (%)", 0.0, 100.0, 70.0, step=1.0)
    tprot = b.param("transient_protect_pct", "Transient Protect (%)", 0.0, 100.0, 65.0, step=1.0)
    rel_ms = b.param("rel_ms", "Release (ms)", 30.0, 300.0, 95.0, step=5.0)
    qg_db = b.param("quiet_guard_db", "Quiet Guard (dBFS)", -60.0, -12.0, -32.0, step=1.0)
    wet_pct = b.param("wet_pct", "Wet (%)", 0.0, 100.0, 100.0, step=1.0)

    wet = b.derive("wet", wet_pct * 0.01)
    x = b.input("stereo")
    Z = b.stft_analysis(x, n_fft=2048, hop=512, name="stft")
    Z_out = b.spectral_gain_apply(
        Z,
        rule="tonal_fizz_dual",
        n_fft=2048,
        hop=512,
        attrs={
            "tonal_min_hz": ton_lo,
            "tonal_max_hz": ton_hi,
            "fizz_min_hz": fiz_lo,
            "fizz_max_hz": fiz_hi,
            "tonal_pct": ton_p,
            "fizz_pct": fiz_p,
            "side_bias_pct": side_b,
            "transient_protect_pct": tprot,
            "rel_ms": rel_ms,
            "quiet_guard_db": qg_db,
        },
        name="apply",
    )
    y_wet = b.istft_synthesis(Z_out, n_fft=2048, hop=512, name="istft")
    return b.build(b.wet_dry(x, y_wet, wet, name="wet_mix"))
