"""Deep Module 3: Horizon-keyed online conformal calibration engine, policies, and evaluator."""

from __future__ import annotations

from macroshock.calibration._engine import (
    EVENT_PRECEDENCE,
    CalibratedBundle,
    CalibratedRun,
    Calibrator,
    OnlineCalibrationEngine,
    SettledOutcome,
    resolve_regime_bucket,
)
from macroshock.calibration._metrics import (
    EvaluationReport,
    RegimeMetrics,
    RegimeMixingError,
    evaluate,
)
from macroshock.calibration._policies import (
    ACICalibrator,
    ECCCalibrator,
    NativeCalibrator,
    VCPICalibrator,
)

__all__ = [
    "EVENT_PRECEDENCE",
    "ACICalibrator",
    "CalibratedBundle",
    "CalibratedRun",
    "Calibrator",
    "ECCCalibrator",
    "EvaluationReport",
    "NativeCalibrator",
    "OnlineCalibrationEngine",
    "RegimeMetrics",
    "RegimeMixingError",
    "SettledOutcome",
    "VCPICalibrator",
    "evaluate",
    "resolve_regime_bucket",
]
