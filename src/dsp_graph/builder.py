"""Typed `GraphBuilder` facade composing `CoreGraphBuilder` and all op mixins."""

from __future__ import annotations

from dsp_graph.core.graph import CoreGraphBuilder
from dsp_graph.ops import (
    EnvelopeBuilderMixin,
    FilterDynBuilderMixin,
    FilterLtiBuilderMixin,
    GainCurveBuilderMixin,
    LimiterOpsBuilderMixin,
    OversampleBuilderMixin,
    RatioCurveBuilderMixin,
    RoutingBuilderMixin,
    SpatialFdnBuilderMixin,
    SpatialModBuilderMixin,
    SpectralBuilderMixin,
    WaveshaperBuilderMixin,
)


class GraphBuilder(
    CoreGraphBuilder,
    RoutingBuilderMixin,
    FilterLtiBuilderMixin,
    FilterDynBuilderMixin,
    EnvelopeBuilderMixin,
    GainCurveBuilderMixin,
    RatioCurveBuilderMixin,
    WaveshaperBuilderMixin,
    OversampleBuilderMixin,
    LimiterOpsBuilderMixin,
    SpatialFdnBuilderMixin,
    SpatialModBuilderMixin,
    SpectralBuilderMixin,
):
    """Full dual-backend DSP DAG builder supporting all 38 registered primitives."""


__all__ = ["GraphBuilder"]
