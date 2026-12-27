"""Public REAPER / JSFX -> `DspGraph` converter framework and track-node wrapper."""

from dsp_graph.convert.reaper_fx import (
    AlchemistJsfxConverter,
    JsfxStereoEnhancerConverter,
    JsfxTremoloConverter,
    JsfxVolumeConverter,
    ReaCompConverter,
    ReaEqConverter,
    ReaGateConverter,
    default_fx_converter_registry,
)
from dsp_graph.convert.registry import (
    ConvertedChain,
    ConvertedStage,
    FxConverter,
    FxConverterRegistry,
)
from dsp_graph.convert.track_node import DspGraphTrackNode

__all__ = [
    "AlchemistJsfxConverter",
    "ConvertedChain",
    "ConvertedStage",
    "DspGraphTrackNode",
    "FxConverter",
    "FxConverterRegistry",
    "JsfxStereoEnhancerConverter",
    "JsfxTremoloConverter",
    "JsfxVolumeConverter",
    "ReaCompConverter",
    "ReaEqConverter",
    "ReaGateConverter",
    "default_fx_converter_registry",
]
