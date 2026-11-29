"""OHLCV feed protocol (Seam 1) and in-memory adapter."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

import pandas as pd

OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")

RawOHLCVFrame = pd.DataFrame


def empty_ohlcv_frame() -> RawOHLCVFrame:
    """Return an empty UTC-indexed OHLCV DataFrame with canonical float64 columns."""
    index = pd.DatetimeIndex([], dtype="datetime64[s, UTC]")
    return pd.DataFrame(
        {col: pd.Series(dtype="float64") for col in OHLCV_COLUMNS},
        index=index,
    )


def ensure_utc_datetime(dt: datetime, name: str) -> datetime:
    """Validate that a datetime is timezone-aware and convert it to UTC."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware UTC, got naive datetime: {dt!r}")
    return dt.astimezone(UTC)


@runtime_checkable
class OHLCVFeed(Protocol):
    """Seam 1 protocol for fetching raw hourly OHLCV frames."""

    def fetch_ohlcv(
        self,
        symbols: tuple[str, ...],
        start_utc: datetime,
        end_utc: datetime,
    ) -> Mapping[str, RawOHLCVFrame]: ...


class InMemoryFeed:
    """Deterministic in-memory OHLCVFeed adapter backed by preloaded frames."""

    def __init__(self, frames: Mapping[str, RawOHLCVFrame]) -> None:
        stored: dict[str, RawOHLCVFrame] = {}
        for symbol, frame in frames.items():
            if not frame.empty:
                missing_cols = [c for c in OHLCV_COLUMNS if c not in frame.columns]
                if missing_cols:
                    raise ValueError(
                        f"Frame for {symbol!r} is missing required columns: {missing_cols}"
                    )
                if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
                    raise ValueError(
                        f"Frame for {symbol!r} must have a timezone-aware DatetimeIndex"
                    )
                stored[symbol] = frame.loc[:, list(OHLCV_COLUMNS)].copy()
            else:
                stored[symbol] = empty_ohlcv_frame()
        self._frames = stored

    def fetch_ohlcv(
        self,
        symbols: tuple[str, ...],
        start_utc: datetime,
        end_utc: datetime,
    ) -> Mapping[str, RawOHLCVFrame]:
        start = ensure_utc_datetime(start_utc, "start_utc")
        end = ensure_utc_datetime(end_utc, "end_utc")
        if end <= start:
            raise ValueError(f"end_utc ({end.isoformat()}) must be strictly after start_utc")

        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)

        out: dict[str, RawOHLCVFrame] = {}
        for symbol in symbols:
            frame = self._frames.get(symbol)
            if frame is None or frame.empty:
                out[symbol] = empty_ohlcv_frame()
                continue
            utc_index = frame.index.tz_convert("UTC")
            mask = (utc_index >= start_ts) & (utc_index < end_ts)
            sliced = frame.loc[mask].copy()
            sliced.index = utc_index[mask]
            out[symbol] = sliced
        return out
