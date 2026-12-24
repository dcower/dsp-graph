"""Dual-backend `OpHandler` modules and `*BuilderMixin` exports.

Importing this package registers all 38 `DspNode` ops and all sub-registries
(`GAIN_CURVES`, `RATIO_CURVES`, `SHAPER_REGISTRY`, `SPECTRAL_RULES`) in
deterministic dependency order.
"""
from __future__ import annotations

from dsp_graph.ops import (
    envelopes,
    filters_dyn,
    filters_lti,
    gain_curves,
    limiter_ops,
    oversample,
    ratio_curves,
    routing,
    spatial_fdn,
    spatial_mod,
    spectral_rules_bark,
    spectral_rules_stft,
    spectral_wola,
    waveshapers,
)
from dsp_graph.ops.base import (
    BaseOpHandler,
    JsfxEmitContext,
    OpContext,
    TorchLowerContext,
)
from dsp_graph.ops.envelopes import EnvelopeBuilderMixin
from dsp_graph.ops.filters_dyn import FilterDynBuilderMixin
from dsp_graph.ops.filters_lti import FilterLtiBuilderMixin
from dsp_graph.ops.gain_curves import (
    GainCurveBuilderMixin,
    register_gain_curve,
)
from dsp_graph.ops.limiter_ops import LimiterOpsBuilderMixin
from dsp_graph.ops.oversample import OversampleBuilderMixin
from dsp_graph.ops.ratio_curves import (
    RatioCurveBuilderMixin,
    register_ratio_curve,
)
from dsp_graph.ops.routing import RoutingBuilderMixin
from dsp_graph.ops.spatial_fdn import SpatialFdnBuilderMixin
from dsp_graph.ops.spatial_mod import SpatialModBuilderMixin
from dsp_graph.ops.spectral_wola import (
    SpectralBuilderMixin,
    get_spectral_rule,
    get_wola_tables,
    list_spectral_rules,
    register_spectral_rule,
)
from dsp_graph.ops.waveshapers import (
    WaveshaperBuilderMixin,
    emit_shaper_jsfx,
    eval_shaper_torch,
    register_shaper,
)

__all__ = [
    "OpContext",
    "TorchLowerContext",
    "JsfxEmitContext",
    "BaseOpHandler",
    "RoutingBuilderMixin",
    "FilterLtiBuilderMixin",
    "FilterDynBuilderMixin",
    "EnvelopeBuilderMixin",
    "GainCurveBuilderMixin",
    "RatioCurveBuilderMixin",
    "WaveshaperBuilderMixin",
    "OversampleBuilderMixin",
    "LimiterOpsBuilderMixin",
    "SpatialFdnBuilderMixin",
    "SpatialModBuilderMixin",
    "SpectralBuilderMixin",
    "register_gain_curve",
    "register_ratio_curve",
    "register_shaper",
    "register_spectral_rule",
    "get_spectral_rule",
    "list_spectral_rules",
    "get_wola_tables",
    "eval_shaper_torch",
    "emit_shaper_jsfx",
    "routing",
    "filters_lti",
    "filters_dyn",
    "envelopes",
    "gain_curves",
    "ratio_curves",
    "waveshapers",
    "oversample",
    "limiter_ops",
    "spatial_fdn",
    "spatial_mod",
    "spectral_wola",
    "spectral_rules_stft",
    "spectral_rules_bark",
]
