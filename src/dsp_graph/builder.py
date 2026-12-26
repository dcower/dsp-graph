"""Typed `GraphBuilder` facade composing `CoreGraphBuilder` and all op mixins."""

from __future__ import annotations

from dsp_graph.core.graph import CoreGraphBuilder
from dsp_graph.ops import (
    DynamicBiasTubeBuilderMixin,
    EnvelopeBuilderMixin,
    FeedbackDelayBuilderMixin,
    FeedbackVcaBuilderMixin,
    FilterDynBuilderMixin,
    FilterLtiBuilderMixin,
    FirConvBuilderMixin,
    GainCurveBuilderMixin,
    LfoBuilderMixin,
    LimiterOpsBuilderMixin,
    ModDelayBuilderMixin,
    MorphFirConvBuilderMixin,
    OversampleBuilderMixin,
    PhaserBuilderMixin,
    PitchShiftBuilderMixin,
    PowerAmpSagBuilderMixin,
    RatioCurveBuilderMixin,
    RoutingBuilderMixin,
    SpatialFdnBuilderMixin,
    SpatialModBuilderMixin,
    SpectralBuilderMixin,
    ToneStackBuilderMixin,
    TremoloBuilderMixin,
    TriodeStageBuilderMixin,
    WaveshaperBuilderMixin,
)


class GraphBuilder(
    CoreGraphBuilder,
    RoutingBuilderMixin,
    FilterLtiBuilderMixin,
    FirConvBuilderMixin,
    MorphFirConvBuilderMixin,
    FeedbackDelayBuilderMixin,
    FilterDynBuilderMixin,
    EnvelopeBuilderMixin,
    FeedbackVcaBuilderMixin,
    GainCurveBuilderMixin,
    RatioCurveBuilderMixin,
    WaveshaperBuilderMixin,
    DynamicBiasTubeBuilderMixin,
    TriodeStageBuilderMixin,
    PowerAmpSagBuilderMixin,
    OversampleBuilderMixin,
    PhaserBuilderMixin,
    PitchShiftBuilderMixin,
    LfoBuilderMixin,
    ModDelayBuilderMixin,
    TremoloBuilderMixin,
    LimiterOpsBuilderMixin,
    SpatialFdnBuilderMixin,
    SpatialModBuilderMixin,
    SpectralBuilderMixin,
    ToneStackBuilderMixin,
):
    """Full dual-backend DSP DAG builder supporting all 52 registered primitives."""


__all__ = ["GraphBuilder"]
