"""Deep Module 1: Asset Panel construction, OHLCV hygiene, risk targets, and causal windows."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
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
from macroshock.market_panel.encoders import (
    BinarySpikeEncoder,
    CovariateEncoder,
    EncodedCovariates,
    HoDFourierEncoder,
    SignedRampEncoder,
    _datetime_to_epoch_seconds,
)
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
LeakageRegime = Literal[
    "STRICT_POST_CUTOFF",
    "PRE_CUTOFF_CONTAMINATION_FLAGGED",
    "LIVE_PREREGISTERED",
]
UnderfillPolicy = Literal["strict", "truncate_and_record"]

TIMESFM3_CUTOFF_UTC: datetime = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
MAX_VARIATES: int = 32

_VALID_SCHEDULES: frozenset[str] = frozenset({"CME_23x5", "CRYPTO_24x7"})
_VALID_UNDERFILL_POLICIES: frozenset[str] = frozenset({"strict", "truncate_and_record"})
_CRYPTO_SUFFIXES: tuple[str, ...] = ("USDT", "USDC", "BUSD", "PERP")
_RV_INVALID_BITS: np.uint16 = np.uint16(
    HygieneFlag.BAD_OHLC | HygieneFlag.ROLL_GAP | HygieneFlag.MISSING
)
_ILAR_INVALID_BITS: np.uint16 = np.uint16(
    HygieneFlag.BAD_OHLC | HygieneFlag.ROLL_GAP | HygieneFlag.MISSING | HygieneFlag.ZERO_VOLUME
)


class MixedScheduleError(ValueError):
    """Raised when a PanelSpec mixes incompatible Trading Schedules or symbols."""


class UnderfilledContextError(ValueError):
    """Raised when strict context extraction lacks enough settled Hourly Bars."""


class InsufficientValidHistoryError(ValueError):
    """Raised when masked gaps exceed max_ffill_bars or lack any prior valid settled bar."""


class VariateLimitError(ValueError):
    """Raised when total panel symbols plus Ex-Ante Covariate channels exceeds 32."""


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
    normalized.index = utc_idx[in_range]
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
        first_hour = start_ts.ceil("h").as_unit("s")
        end_ceil = end_ts.ceil("h").as_unit("s")
        if first_hour >= end_ceil:
            return pd.DatetimeIndex([], dtype="datetime64[s, UTC]")
        return pd.date_range(
            start=first_hour,
            end=end_ceil,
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


@dataclass(frozen=True)
class CausalWindow:
    """Strictly causal input slice at one Forecast Origin with future targets absent.

    Shape contract:
    - ``target_hours``: ``(H,)`` ``datetime64[s]`` UTC (index 0 is ``h=1``, index 1 is ``h=2``)
    - ``past_targets``: ``(A, L_actual)`` ``float64`` (100% finite after causal forward-fill)
    - ``past_hygiene``: ``(A, L_actual)`` ``uint16`` (raw un-filled ``HygieneFlag`` bitmask)
    - ``past_covariates``: ``(C, L_actual)`` ``float32`` (transposed from ``EncodedCovariates``)
    - ``future_covariates``: ``(C, H)`` ``float32`` (transposed from ``EncodedCovariates``)
    """

    panel_id: str
    origin_ts: datetime
    target_hours: np.ndarray
    target_kind: TargetKind
    symbols: tuple[str, ...]
    past_targets: np.ndarray
    past_hygiene: np.ndarray
    past_covariates: np.ndarray
    future_covariates: np.ndarray
    covariate_names: tuple[str, ...]
    requested_context_len: int | None
    actual_context_len: int
    underfilled: bool
    leakage_regime: LeakageRegime


def _extract_causal_past_targets(
    target_matrix: np.ndarray,
    hygiene_matrix: np.ndarray,
    invalid_bits: np.uint16,
    start_idx: int,
    end_idx: int,
    max_ffill_bars: int,
    symbols: tuple[str, ...],
    target: TargetKind,
) -> np.ndarray:
    """Slice past targets zero-copy when unmasked, or causally forward-fill up to max_ffill_bars."""
    raw_slice = target_matrix[:, start_idx:end_idx]
    window_hygiene = hygiene_matrix[:, start_idx:end_idx]
    window_masked = ((window_hygiene & invalid_bits) != 0) | (~np.isfinite(raw_slice))

    if not bool(window_masked.any()):
        return raw_slice if raw_slice.dtype == np.float64 else raw_slice.astype(np.float64)

    filled = np.array(raw_slice, dtype=np.float64, copy=True)
    window_len = end_idx - start_idx
    pos = np.arange(window_len, dtype=np.int64)

    for asset_idx in range(len(symbols)):
        asset_masked = window_masked[asset_idx]
        if not bool(asset_masked.any()):
            continue

        valid = ~asset_masked
        last_valid_pos = np.maximum.accumulate(np.where(valid, pos, -1))
        leading_mask = last_valid_pos < 0

        if bool(leading_mask.any()):
            search_floor = max(0, start_idx - max_ffill_bars)
            seed_idx: int | None = None
            for j in range(start_idx - 1, search_floor - 1, -1):
                if (int(hygiene_matrix[asset_idx, j]) & int(invalid_bits)) == 0 and bool(
                    np.isfinite(target_matrix[asset_idx, j])
                ):
                    seed_idx = j
                    break

            if seed_idx is None:
                raise InsufficientValidHistoryError(
                    f"Asset {symbols[asset_idx]!r} ({target}) has a masked bar at window index 0 "
                    f"with no valid settled bar within {max_ffill_bars} prior bars."
                )

            leading_count = int(np.sum(leading_mask))
            max_leading_run = (start_idx + leading_count - 1) - seed_idx
            if max_leading_run > max_ffill_bars:
                raise InsufficientValidHistoryError(
                    f"Asset {symbols[asset_idx]!r} ({target}) exceeded "
                    f"max_ffill_bars={max_ffill_bars} consecutive masked bars "
                    f"(leading run={max_leading_run})."
                )
            filled[asset_idx, leading_mask] = float(target_matrix[asset_idx, seed_idx])

        in_window_fill = asset_masked & (~leading_mask)
        if bool(in_window_fill.any()):
            run_lens = pos[in_window_fill] - last_valid_pos[in_window_fill]
            max_run = int(np.max(run_lens))
            if max_run > max_ffill_bars:
                raise InsufficientValidHistoryError(
                    f"Asset {symbols[asset_idx]!r} ({target}) exceeded "
                    f"max_ffill_bars={max_ffill_bars} consecutive masked bars "
                    f"(run={max_run})."
                )
            filled[asset_idx, in_window_fill] = filled[asset_idx, last_valid_pos[in_window_fill]]

    return filled


def extract_window(
    panel: PanelDataset,
    *,
    origin_ts: datetime,
    target: TargetKind,
    context_len: int | None,
    horizon: int,
    calendar: MacroCalendar,
    encoder: CovariateEncoder,
    underfill_policy: Literal["strict", "truncate_and_record"] = "strict",
    max_ffill_bars: int = 24,
    live_mode: bool = False,
) -> CausalWindow:
    """Extract a strictly causal CausalWindow at Forecast Origin ``origin_ts``.

    Enforces:
    - Settled-bar boundary ``bar_open + 1h <= origin_ts`` (future targets structurally absent).
    - ``target_hours == [origin_ts + k*1h for k in range(horizon)]`` (``datetime64[s]`` UTC).
    - Variate cap ``len(panel.spec.symbols) + C <= 32`` (``VariateLimitError``).
    - Causal-only forward-fill up to ``max_ffill_bars`` with zero-copy slicing when unmasked.
    - Cutoff regime tagging relative to ``TIMESFM3_CUTOFF_UTC`` (2026-09-01T00:00:00Z).
    """
    origin_utc = ensure_utc_datetime(origin_ts, "origin_ts")
    if target not in panel.targets:
        raise ValueError(
            f"Unsupported or missing target {target!r} in panel {panel.spec.panel_id!r}"
        )
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError(f"horizon must be an int >= 1, got {horizon!r}")
    if context_len is not None and (
        isinstance(context_len, bool) or not isinstance(context_len, int) or context_len < 1
    ):
        raise ValueError(f"context_len must be None or an int >= 1, got {context_len!r}")
    if (
        isinstance(max_ffill_bars, bool)
        or not isinstance(max_ffill_bars, int)
        or max_ffill_bars < 0
    ):
        raise ValueError(f"max_ffill_bars must be an int >= 0, got {max_ffill_bars!r}")
    if underfill_policy not in _VALID_UNDERFILL_POLICIES:
        raise ValueError(
            f"Unsupported underfill_policy {underfill_policy!r}; "
            f"expected one of {sorted(_VALID_UNDERFILL_POLICIES)}"
        )

    ts_raw = np.asarray(panel.timestamps_utc)
    if ts_raw.ndim != 1 or not np.issubdtype(ts_raw.dtype, np.datetime64):
        raise ValueError("PanelDataset.timestamps_utc must be a 1D datetime64 array")
    ts_s = ts_raw.astype("datetime64[s]")
    if len(ts_s) > 0 and bool(np.any(np.isnat(ts_s))):
        raise ValueError("PanelDataset.timestamps_utc must not contain NaT values")
    ts_secs = ts_s.astype(np.int64)
    if len(ts_secs) > 1 and bool(np.any(ts_secs[1:] <= ts_secs[:-1])):
        raise ValueError("PanelDataset.timestamps_utc must be strictly monotonically increasing")

    target_matrix = panel.targets[target]
    n_assets = len(panel.spec.symbols)
    n_bars = len(ts_secs)
    if target_matrix.shape != (n_assets, n_bars):
        raise ValueError(
            f"Panel target {target!r} shape {target_matrix.shape} does not match "
            f"(n_assets={n_assets}, n_bars={n_bars})"
        )
    if panel.hygiene.shape != (n_assets, n_bars):
        raise ValueError(
            f"Panel hygiene shape {panel.hygiene.shape} does not match "
            f"(n_assets={n_assets}, n_bars={n_bars})"
        )

    origin_epoch_s = _datetime_to_epoch_seconds(origin_utc)
    # Hourly Bar anchored at UTC open settles at bar_open + 1h <= origin_ts.
    settled_cutoff_s = origin_epoch_s - 3600
    end_idx = int(np.searchsorted(ts_secs, settled_cutoff_s, side="right"))

    if context_len is None:
        start_idx = 0
        actual_context_len = end_idx
        underfilled = False
    elif end_idx < context_len:
        if underfill_policy == "strict":
            raise UnderfilledContextError(
                f"Panel {panel.spec.panel_id!r} has {end_idx} settled bars before "
                f"{origin_utc.isoformat()}, fewer than requested context_len={context_len}."
            )
        start_idx = 0
        actual_context_len = end_idx
        underfilled = True
    else:
        start_idx = end_idx - context_len
        actual_context_len = context_len
        underfilled = False

    if actual_context_len == 0:
        raise InsufficientValidHistoryError(
            f"Panel {panel.spec.panel_id!r} has 0 settled bars before "
            f"origin_ts={origin_utc.isoformat()}."
        )

    target_secs = origin_epoch_s + np.arange(horizon, dtype=np.int64) * 3600
    target_hours = target_secs.astype("datetime64[s]")

    past_ts = ts_s[start_idx:end_idx]
    combined_ts = np.concatenate((past_ts, target_hours))
    encoded = encoder.encode(combined_ts, origin_ts=origin_utc, calendar=calendar)
    if encoded.values.shape[0] != len(combined_ts):
        raise ValueError(
            f"CovariateEncoder {encoder.name!r} returned {encoded.values.shape[0]} rows, "
            f"expected {len(combined_ts)}"
        )
    if not bool(np.all(np.isfinite(encoded.values))):
        raise ValueError(f"CovariateEncoder {encoder.name!r} produced non-finite covariate values")

    n_covariates = len(encoded.channel_names)
    total_variates = n_assets + n_covariates
    if total_variates > MAX_VARIATES:
        raise VariateLimitError(
            f"Panel {panel.spec.panel_id!r} ({n_assets} symbols) + encoder {encoder.name!r} "
            f"({n_covariates} channels) = {total_variates} variates exceeds limit {MAX_VARIATES}."
        )

    # Transpose EncodedCovariates (T, C) -> CausalWindow (C, L_actual) and (C, H) float32.
    past_covariates = np.ascontiguousarray(
        encoded.values[:actual_context_len].T,
        dtype=np.float32,
    )
    future_covariates = np.ascontiguousarray(
        encoded.values[actual_context_len:].T,
        dtype=np.float32,
    )

    past_hygiene = panel.hygiene[:, start_idx:end_idx]
    invalid_bits = (
        _ILAR_INVALID_BITS if target in ("ilar_gk", "ilar_parkinson") else _RV_INVALID_BITS
    )
    past_targets = _extract_causal_past_targets(
        target_matrix=target_matrix,
        hygiene_matrix=panel.hygiene,
        invalid_bits=invalid_bits,
        start_idx=start_idx,
        end_idx=end_idx,
        max_ffill_bars=max_ffill_bars,
        symbols=panel.spec.symbols,
        target=target,
    )

    if live_mode:
        leakage_regime: LeakageRegime = "LIVE_PREREGISTERED"
    elif origin_utc >= TIMESFM3_CUTOFF_UTC:
        leakage_regime = "STRICT_POST_CUTOFF"
    else:
        leakage_regime = "PRE_CUTOFF_CONTAMINATION_FLAGGED"

    return CausalWindow(
        panel_id=panel.spec.panel_id,
        origin_ts=origin_utc,
        target_hours=target_hours,
        target_kind=target,
        symbols=panel.spec.symbols,
        past_targets=past_targets,
        past_hygiene=past_hygiene,
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        covariate_names=encoded.channel_names,
        requested_context_len=context_len,
        actual_context_len=actual_context_len,
        underfilled=underfilled,
        leakage_regime=leakage_regime,
    )


__all__ = [
    "CME_PANEL_SPEC",
    "CRYPTO_PANEL_SPEC",
    "MAX_VARIATES",
    "TIMESFM3_CUTOFF_UTC",
    "BinanceFuturesFeed",
    "BinarySpikeEncoder",
    "CalendarAlignmentReport",
    "CausalWindow",
    "CovariateEncoder",
    "EncodedCovariates",
    "EventFamily",
    "HoDFourierEncoder",
    "HygieneFlag",
    "InMemoryFeed",
    "InsufficientValidHistoryError",
    "LeakageRegime",
    "MacroCalendar",
    "MacroEvent",
    "MixedScheduleError",
    "OHLCVFeed",
    "PanelDataset",
    "PanelSpec",
    "RawOHLCVFrame",
    "ScheduleKind",
    "SignedRampEncoder",
    "TargetKind",
    "UnderfillPolicy",
    "UnderfilledContextError",
    "VariateLimitError",
    "YahooCMEFeed",
    "build_panel",
    "extract_window",
    "load_calendar",
    "validate_calendar_alignment",
]
