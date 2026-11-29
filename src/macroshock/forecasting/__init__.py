"""Deep Module 2: Causal rolling forecasting engine, checkpointing, baselines, and TimesFM 3.0."""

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
from macroshock.forecasting.timesfm3 import (
    MAX_CONTEXT_LEN,
    TIMESFM3_DECILES,
    ContextLimitError,
    TimesFM3Backend,
    TimesFM3BatchRequest,
    TimesFM3Config,
    TimesFM3Forecaster,
    WeightHygieneError,
)

__all__ = [
    "DEFAULT_QUANTILES",
    "MAX_CONTEXT_LEN",
    "TIMESFM3_DECILES",
    "ContextLimitError",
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
    "TimesFM3Backend",
    "TimesFM3BatchRequest",
    "TimesFM3Config",
    "TimesFM3Forecaster",
    "WeightHygieneError",
    "run_rolling_forecasts",
]
