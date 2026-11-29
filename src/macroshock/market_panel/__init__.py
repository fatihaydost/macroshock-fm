"""Deep Module 1: Asset Panel construction, OHLCV hygiene, and intra-bar risk targets."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd

from macroshock.market_panel._calendar import (
    CalendarAlignmentReport,
    EventFamily,
    MacroCalendar,
    MacroEvent,
    load_calendar,
    validate_calendar_alignment,
)
from macroshock.market_panel._hygiene import (
    HygieneFlag,
    classify_ohlc_bars,
    compute_hygiene_mask,
)
from macroshock.market_panel._targets import TargetKind, compute_targets
from macroshock.market_panel.feeds import (
    OHLCV_COLUMNS,
    BinanceFuturesFeed,
    InMemoryFeed,
    OHLCVFeed,
    RawOHLCVFrame,
    YahooCMEFeed,
    empty_ohlcv_frame,
    ensure_utc_datetime,
)

ScheduleKind = Literal["CME_23x5", "CRYPTO_24x7"]

_VALID_SCHEDULES: frozenset[str] = frozenset({"CME_23x5", "CRYPTO_24x7"})
_CRYPTO_SUFFIXES: tuple[str, ...] = ("USDT", "USDC", "BUSD", "PERP")


class MixedScheduleError(ValueError):
    """Raised when a PanelSpec mixes incompatible Trading Schedules or symbols."""


@dataclass(frozen=True)
class PanelSpec:
    """Declarative specification for a homogeneous Asset Panel."""

    panel_id: str
    schedule: ScheduleKind
    symbols: tuple[str, ...]
    negative_controls: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


CME_PANEL_SPEC = PanelSpec(
    panel_id="cme_23x5",
    schedule="CME_23x5",
    symbols=("ES=F", "NQ=F", "ZN=F", "GC=F", "6E=F", "HG=F", "CL=F", "NG=F"),
    negative_controls={"FOMC": ("CL=F", "NG=F")},
)

CRYPTO_PANEL_SPEC = PanelSpec(
    panel_id="crypto_24x7",
    schedule="CRYPTO_24x7",
    symbols=("BTCUSDT", "ETHUSDT"),
    negative_controls={},
)

_KNOWN_CME_SYMBOLS: frozenset[str] = frozenset(CME_PANEL_SPEC.symbols)
_KNOWN_CRYPTO_SYMBOLS: frozenset[str] = frozenset(CRYPTO_PANEL_SPEC.symbols)


@dataclass(frozen=True)
class PanelDataset:
    """Aligned, hygiene-masked Asset Panel containing hourly risk targets and close prices."""

    spec: PanelSpec
    timestamps_utc: np.ndarray
    targets: Mapping[TargetKind, np.ndarray]
    hygiene: np.ndarray
    close: np.ndarray
    fingerprint: str


def _infer_symbol_schedule(symbol: str) -> ScheduleKind | None:
    upper = symbol.upper()
    if symbol in _KNOWN_CME_SYMBOLS or upper.endswith("=F"):
        return "CME_23x5"
    if symbol in _KNOWN_CRYPTO_SYMBOLS or upper.endswith(_CRYPTO_SUFFIXES):
        return "CRYPTO_24x7"
    return None


def _validate_panel_spec(spec: PanelSpec) -> None:
    if spec.schedule not in _VALID_SCHEDULES:
        raise MixedScheduleError(
            f"Unsupported schedule {spec.schedule!r}; expected one of {sorted(_VALID_SCHEDULES)}"
        )
    if not spec.symbols:
        raise ValueError("PanelSpec.symbols must be non-empty")
    if len(set(spec.symbols)) != len(spec.symbols):
        raise ValueError("PanelSpec.symbols must not contain duplicates")

    mismatched = [
        (symbol, inferred)
        for symbol in spec.symbols
        if (inferred := _infer_symbol_schedule(symbol)) is not None and inferred != spec.schedule
    ]
    if mismatched:
        details = ", ".join(f"{sym} ({sched})" for sym, sched in mismatched)
        raise MixedScheduleError(
            f"PanelSpec {spec.panel_id!r} has schedule {spec.schedule!r} "
            f"but includes incompatible symbols: {details}"
        )


def _normalize_frame(
    symbol: str,
    frame: RawOHLCVFrame | None,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> RawOHLCVFrame:
    if frame is None or frame.empty:
        return empty_ohlcv_frame()

    missing_cols = [c for c in OHLCV_COLUMNS if c not in frame.columns]
    if missing_cols:
        raise ValueError(f"Frame for {symbol!r} is missing required columns: {missing_cols}")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"Frame for {symbol!r} must have a timezone-aware DatetimeIndex")

    utc_idx = frame.index.tz_convert("UTC")
    in_range = (utc_idx >= start_ts) & (utc_idx < end_ts)
    if not bool(in_range.any()):
        return empty_ohlcv_frame()

    normalized = frame.loc[in_range, list(OHLCV_COLUMNS)].astype("float64").copy()
    # Sort by raw UTC timestamp BEFORE calling .floor("h") so unsorted intraday timestamps
    # (e.g., [13:30Z, 13:00Z]) deterministically pick the chronologically latest row on dedup.
    normalized.index = utc_idx[in_range].as_unit("s")
    normalized = normalized.sort_index(kind="mergesort")
    normalized.index = normalized.index.floor("h").as_unit("s")

    if normalized.index.has_duplicates:
        o = normalized["open"].to_numpy(dtype=np.float64)
        h = normalized["high"].to_numpy(dtype=np.float64)
        low_arr = normalized["low"].to_numpy(dtype=np.float64)
        c = normalized["close"].to_numpy(dtype=np.float64)
        _, _, is_valid = classify_ohlc_bars(
            o[np.newaxis, :],
            h[np.newaxis, :],
            low_arr[np.newaxis, :],
            c[np.newaxis, :],
            np.ones((1, len(o)), dtype=bool),
        )
        # Prefer valid OHLC rows over invalid rows when collapsing duplicate floored UTC hours,
        # breaking ties deterministically in favor of the latest row.
        order = np.lexsort((np.arange(len(o)), is_valid[0].astype(np.int8)))
        ordered = normalized.iloc[order]
        deduped = ordered.loc[~ordered.index.duplicated(keep="last")]
        normalized = deduped.sort_index(kind="mergesort")

    return normalized


def _build_grid(
    schedule: ScheduleKind,
    normalized_frames: Mapping[str, RawOHLCVFrame],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> pd.DatetimeIndex:
    if schedule == "CRYPTO_24x7":
        first_hour = start_ts.ceil("h")
        if first_hour >= end_ts:
            return pd.DatetimeIndex([], dtype="datetime64[s, UTC]")
        return pd.date_range(
            start=first_hour,
            end=end_ts,
            freq="1h",
            inclusive="left",
            unit="s",
        )

    non_empty = [frame.index for frame in normalized_frames.values() if not frame.empty]
    if not non_empty:
        return pd.DatetimeIndex([], dtype="datetime64[s, UTC]")
    grid = non_empty[0]
    for idx in non_empty[1:]:
        grid = grid.union(idx)
    return grid.sort_values().as_unit("s")


def _canonical_float_bytes(arr: np.ndarray) -> bytes:
    canonical = np.asarray(arr, dtype="<f8")
    canonical = np.where(np.isnan(canonical), np.nan, canonical + 0.0)
    return canonical.tobytes()


def _compute_fingerprint(
    spec: PanelSpec,
    timestamps_utc: np.ndarray,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(spec.panel_id.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(spec.schedule.encode("utf-8"))
    hasher.update(b"\x00")
    for symbol in spec.symbols:
        hasher.update(symbol.encode("utf-8"))
        hasher.update(b"\x00")
    hasher.update(timestamps_utc.astype("<i8").tobytes())
    for arr in (open_, high, low, close, volume):
        hasher.update(_canonical_float_bytes(arr))
    return hasher.hexdigest()


def build_panel(
    spec: PanelSpec,
    *,
    feed: OHLCVFeed,
    start_utc: datetime,
    end_utc: datetime,
) -> PanelDataset:
    """Build a calendar-free PanelDataset from an OHLCVFeed over [start_utc, end_utc)."""
    _validate_panel_spec(spec)
    start = ensure_utc_datetime(start_utc, "start_utc")
    end = ensure_utc_datetime(end_utc, "end_utc")
    if end <= start:
        raise ValueError(f"end_utc ({end.isoformat()}) must be strictly after start_utc")

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    raw_frames = feed.fetch_ohlcv(spec.symbols, start, end)
    normalized_frames = {
        symbol: _normalize_frame(symbol, raw_frames.get(symbol), start_ts, end_ts)
        for symbol in spec.symbols
    }

    grid = _build_grid(spec.schedule, normalized_frames, start_ts, end_ts)

    n_assets = len(spec.symbols)
    n_bars = len(grid)
    open_ = np.full((n_assets, n_bars), np.nan, dtype=np.float64)
    high = np.full((n_assets, n_bars), np.nan, dtype=np.float64)
    low = np.full((n_assets, n_bars), np.nan, dtype=np.float64)
    close = np.full((n_assets, n_bars), np.nan, dtype=np.float64)
    volume = np.full((n_assets, n_bars), np.nan, dtype=np.float64)
    present_mask = np.zeros((n_assets, n_bars), dtype=bool)

    if n_bars > 0:
        for asset_idx, symbol in enumerate(spec.symbols):
            frame = normalized_frames[symbol]
            if frame.empty:
                continue
            positions = grid.get_indexer(frame.index)
            valid_pos = positions >= 0
            pos = positions[valid_pos]
            open_[asset_idx, pos] = frame["open"].to_numpy(dtype=np.float64)[valid_pos]
            high[asset_idx, pos] = frame["high"].to_numpy(dtype=np.float64)[valid_pos]
            low[asset_idx, pos] = frame["low"].to_numpy(dtype=np.float64)[valid_pos]
            close[asset_idx, pos] = frame["close"].to_numpy(dtype=np.float64)[valid_pos]
            volume[asset_idx, pos] = frame["volume"].to_numpy(dtype=np.float64)[valid_pos]
            present_mask[asset_idx, pos] = True

    if spec.schedule == "CME_23x5" and n_bars > 0:
        _, _, is_valid_ohlc = classify_ohlc_bars(open_, high, low, close, present_mask)
        # Retain active CME trading bars where at least half (>= 4/8) of assets have valid OHLC.
        keep_bars = is_valid_ohlc.sum(axis=0) * 2 >= n_assets
        grid = grid[keep_bars]
        open_ = open_[:, keep_bars]
        high = high[:, keep_bars]
        low = low[:, keep_bars]
        close = close[:, keep_bars]
        volume = volume[:, keep_bars]
        present_mask = present_mask[:, keep_bars]

    hygiene = compute_hygiene_mask(open_, high, low, close, volume, present_mask)
    targets = compute_targets(open_, high, low, close, volume, hygiene)
    timestamps_utc = grid.tz_localize(None).to_numpy(dtype="datetime64[s]")
    fingerprint = _compute_fingerprint(spec, timestamps_utc, open_, high, low, close, volume)

    return PanelDataset(
        spec=spec,
        timestamps_utc=timestamps_utc,
        targets=targets,
        hygiene=hygiene,
        close=close,
        fingerprint=fingerprint,
    )


__all__ = [
    "CME_PANEL_SPEC",
    "CRYPTO_PANEL_SPEC",
    "BinanceFuturesFeed",
    "CalendarAlignmentReport",
    "EventFamily",
    "HygieneFlag",
    "InMemoryFeed",
    "MacroCalendar",
    "MacroEvent",
    "MixedScheduleError",
    "OHLCVFeed",
    "PanelDataset",
    "PanelSpec",
    "RawOHLCVFrame",
    "ScheduleKind",
    "TargetKind",
    "YahooCMEFeed",
    "build_panel",
    "load_calendar",
    "validate_calendar_alignment",
]
