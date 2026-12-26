"""Reusable differentiable calibration, spectral losses, E-series snapping, and evaluation."""

from dsp_graph.calibration.circuits import (
    E_SERIES,
    fc_to_rc,
    rc_to_fc,
    snap_e12,
    snap_e24,
    snap_e96,
    snap_e_series,
)
from dsp_graph.calibration.evaluator import (
    ManifestReport,
    TrackScore,
    evaluate_capture_manifest,
)
from dsp_graph.calibration.losses import (
    LogBandSTFTLoss,
    MultiResMatchLoss,
    WelchSpectralMAELoss,
    make_log_band_matrix,
)
from dsp_graph.calibration.optimizer import (
    AttrSpec,
    CalibrationResult,
    calibrate_circuit,
    promote_attrs_to_params,
)

__all__ = [
    "E_SERIES",
    "AttrSpec",
    "CalibrationResult",
    "LogBandSTFTLoss",
    "ManifestReport",
    "MultiResMatchLoss",
    "TrackScore",
    "WelchSpectralMAELoss",
    "calibrate_circuit",
    "evaluate_capture_manifest",
    "fc_to_rc",
    "make_log_band_matrix",
    "promote_attrs_to_params",
    "rc_to_fc",
    "snap_e12",
    "snap_e24",
    "snap_e96",
    "snap_e_series",
]
