"""Deep Module 2: Causal rolling forecasting engine, checkpointing, and expanding baselines."""

from __future__ import annotations

from macroshock.forecasting._rolling import (
    DEFAULT_QUANTILES,
    DenseContiguousGrid,
    EventAnchorGrid,
    ExperimentCellSpec,
    ForecastBundle,
    Forecaster,
    ForecastRun,
    LicenseTag,
    LiveOrigin,
    NonFiniteForecastError,
    OriginSchedule,
    run_rolling_forecasts,
)
from macroshock.forecasting.baselines import FakeForecaster, LogHARHoDForecaster

__all__ = [
    "DEFAULT_QUANTILES",
    "DenseContiguousGrid",
    "EventAnchorGrid",
    "ExperimentCellSpec",
    "FakeForecaster",
    "ForecastBundle",
    "ForecastRun",
    "Forecaster",
    "LicenseTag",
    "LiveOrigin",
    "LogHARHoDForecaster",
    "NonFiniteForecastError",
    "OriginSchedule",
    "run_rolling_forecasts",
]
