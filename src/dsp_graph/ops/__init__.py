"""Dual-backend `OpHandler` modules and `*BuilderMixin` exports.

Importing this package registers all 52 `DspNode` ops and all sub-registries
(`GAIN_CURVES`, `RATIO_CURVES`, `SHAPER_REGISTRY`, `SPECTRAL_RULES`) in
deterministic dependency order.
"""

from __future__ import annotations

from dsp_graph.ops import (
    dynamic_bias_tube,
    envelopes,
    envelopes_rms,
    feedback_delay,
    feedback_vca,
    filters_crossover,
    filters_dyn,
    filters_lti,
    fir_conv,
    fir_morph,
    gain_curves,
    gain_curves_dyn,
    gain_curves_limiter,
    lfo,
    limiter_ops,
    mod_delay,
    oversample,
    phaser,
    pitch_shift,
    power_sag,
    ratio_curves,
    routing,
    spatial_fdn,
    spatial_mod,
    spectral_rules_bark,
    spectral_rules_stft,
    spectral_rules_tonal,
    spectral_tables,
    spectral_wola,
    tone_stack,
    tremolo,
    triode_stage,
    waveshaper_curves,
    waveshapers,
)
from dsp_graph.ops.base import (
    BaseOpHandler,
    JsfxEmitContext,
    OpContext,
    TorchLowerContext,
)
from dsp_graph.ops.dynamic_bias_tube import DynamicBiasTubeBuilderMixin
from dsp_graph.ops.envelopes import EnvelopeBuilderMixin
from dsp_graph.ops.feedback_delay import FeedbackDelayBuilderMixin
from dsp_graph.ops.feedback_vca import FeedbackVcaBuilderMixin
from dsp_graph.ops.filters_dyn import FilterDynBuilderMixin
from dsp_graph.ops.filters_lti import FilterLtiBuilderMixin
from dsp_graph.ops.fir_conv import FirConvBuilderMixin
from dsp_graph.ops.fir_morph import MorphFirConvBuilderMixin
from dsp_graph.ops.gain_curves import (
    GainCurveBuilderMixin,
    register_gain_curve,
)
from dsp_graph.ops.lfo import LfoBuilderMixin
from dsp_graph.ops.limiter_ops import LimiterOpsBuilderMixin
from dsp_graph.ops.mod_delay import ModDelayBuilderMixin
from dsp_graph.ops.oversample import OversampleBuilderMixin
from dsp_graph.ops.phaser import PhaserBuilderMixin
from dsp_graph.ops.pitch_shift import PitchShiftBuilderMixin
from dsp_graph.ops.power_sag import PowerAmpSagBuilderMixin
from dsp_graph.ops.ratio_curves import (
    RatioCurveBuilderMixin,
    register_ratio_curve,
)
from dsp_graph.ops.routing import RoutingBuilderMixin
from dsp_graph.ops.spatial_fdn import SpatialFdnBuilderMixin
from dsp_graph.ops.spatial_mod import SpatialModBuilderMixin
from dsp_graph.ops.spectral_tables import get_wola_tables
from dsp_graph.ops.spectral_wola import (
    SpectralBuilderMixin,
    get_spectral_rule,
    list_spectral_rules,
    register_spectral_rule,
)
from dsp_graph.ops.tone_stack import ToneStackBuilderMixin
from dsp_graph.ops.tremolo import TremoloBuilderMixin
from dsp_graph.ops.triode_stage import TriodeStageBuilderMixin
from dsp_graph.ops.waveshapers import (
    WaveshaperBuilderMixin,
    emit_shaper_jsfx,
    eval_shaper_torch,
    register_shaper,
)

__all__ = [
    "BaseOpHandler",
    "DynamicBiasTubeBuilderMixin",
    "EnvelopeBuilderMixin",
    "FeedbackDelayBuilderMixin",
    "FeedbackVcaBuilderMixin",
    "FilterDynBuilderMixin",
    "FilterLtiBuilderMixin",
    "FirConvBuilderMixin",
    "GainCurveBuilderMixin",
    "JsfxEmitContext",
    "LfoBuilderMixin",
    "LimiterOpsBuilderMixin",
    "ModDelayBuilderMixin",
    "MorphFirConvBuilderMixin",
    "OpContext",
    "OversampleBuilderMixin",
    "PhaserBuilderMixin",
    "PitchShiftBuilderMixin",
    "PowerAmpSagBuilderMixin",
    "RatioCurveBuilderMixin",
    "RoutingBuilderMixin",
    "SpatialFdnBuilderMixin",
    "SpatialModBuilderMixin",
    "SpectralBuilderMixin",
    "ToneStackBuilderMixin",
    "TorchLowerContext",
    "TremoloBuilderMixin",
    "TriodeStageBuilderMixin",
    "WaveshaperBuilderMixin",
    "dynamic_bias_tube",
    "emit_shaper_jsfx",
    "envelopes",
    "envelopes_rms",
    "eval_shaper_torch",
    "feedback_delay",
    "feedback_vca",
    "filters_crossover",
    "filters_dyn",
    "filters_lti",
    "fir_conv",
    "fir_morph",
    "gain_curves",
    "gain_curves_dyn",
    "gain_curves_limiter",
    "get_spectral_rule",
    "get_wola_tables",
    "lfo",
    "limiter_ops",
    "list_spectral_rules",
    "mod_delay",
    "oversample",
    "phaser",
    "pitch_shift",
    "power_sag",
    "ratio_curves",
    "register_gain_curve",
    "register_ratio_curve",
    "register_shaper",
    "register_spectral_rule",
    "routing",
    "spatial_fdn",
    "spatial_mod",
    "spectral_rules_bark",
    "spectral_rules_stft",
    "spectral_rules_tonal",
    "spectral_tables",
    "spectral_wola",
    "tone_stack",
    "tremolo",
    "triode_stage",
    "waveshaper_curves",
    "waveshapers",
]
