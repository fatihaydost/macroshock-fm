"""OHLCV feed protocol (Seam 1), in-memory adapter, and live Yahoo/Binance feeds."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
import requests

from macroshock.market_panel._hygiene import classify_ohlc_bars

OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")

RawOHLCVFrame = pd.DataFrame
HttpGetFn = Callable[[str, Mapping[str, Any]], Any]
ClockFn = Callable[[], datetime]

_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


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


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _http_get_json_with_retries(
    session: requests.Session,
    url: str,
    params: Mapping[str, Any],
    *,
    timeout: float,
    max_retries: int,
    backoff_seconds: float,
) -> Any:
    last_error: Exception | None = None
    last_status: int | None = None
    last_body: str = ""

    for attempt in range(max_retries):
        try:
            response = session.get(url, params=params, timeout=timeout)
            if response.status_code == 200:
                return response.json()
            last_status = response.status_code
            last_body = response.text[:200]
        except requests.RequestException as exc:
            last_error = exc
        if attempt + 1 < max_retries and backoff_seconds > 0.0:
            time.sleep(backoff_seconds * (attempt + 1))

    if last_error is not None:
        raise RuntimeError(f"HTTP GET failed for {url}: {last_error}") from last_error
    raise RuntimeError(f"HTTP GET failed for {url}: status={last_status} body={last_body!r}")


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


def _to_float_array(values: Any, expected_len: int, field_name: str) -> np.ndarray:
    if values is None:
        return np.full(expected_len, np.nan, dtype=np.float64)
    if len(values) != expected_len:
        raise ValueError(
            f"Yahoo quote field {field_name!r} length ({len(values)}) does not match "
            f"timestamp length ({expected_len})"
        )
    return np.array(
        [np.nan if v is None else float(v) for v in values],
        dtype=np.float64,
    )


def _dedup_exact_raw_timestamps(frame: RawOHLCVFrame) -> RawOHLCVFrame:
    """Deduplicate identical raw UTC timestamps without double-counting volume."""
    if not frame.index.has_duplicates:
        return frame
    o = frame["open"].to_numpy(dtype=np.float64)
    h = frame["high"].to_numpy(dtype=np.float64)
    low_arr = frame["low"].to_numpy(dtype=np.float64)
    c = frame["close"].to_numpy(dtype=np.float64)
    _, _, is_valid = classify_ohlc_bars(
        o[np.newaxis, :],
        h[np.newaxis, :],
        low_arr[np.newaxis, :],
        c[np.newaxis, :],
        np.ones((1, len(o)), dtype=bool),
    )
    order = np.lexsort((np.arange(len(o)), is_valid[0].astype(np.int8)))
    ordered = frame.iloc[order]
    deduped = ordered.loc[~ordered.index.duplicated(keep="last")]
    return deduped.sort_index(kind="mergesort")


def _collapse_floored_hour_collisions(frame: RawOHLCVFrame) -> RawOHLCVFrame:
    """Collapse distinct raw timestamps that floor to the same UTC hour.

    Input ``frame`` must already be sorted chronologically by raw UTC timestamp and have
    unique raw timestamps. For each floored UTC hour:
    - Prefer valid OHLC rows over invalid/NaN rows.
    - When multiple valid rows share one floored UTC hour (intraday split such as
      13:00Z + 13:30Z), merge OHLC chronologically (first open, max high, min low,
      last close) and sum finite volumes.
    - When no rows are valid OHLC, keep the chronologically latest row.
    """
    floored = frame.index.floor("h").as_unit("s")
    if not floored.has_duplicates:
        out = frame.copy()
        out.index = floored
        return out

    o = frame["open"].to_numpy(dtype=np.float64)
    h = frame["high"].to_numpy(dtype=np.float64)
    low_arr = frame["low"].to_numpy(dtype=np.float64)
    c = frame["close"].to_numpy(dtype=np.float64)
    v = frame["volume"].to_numpy(dtype=np.float64)
    _, _, is_valid_mat = classify_ohlc_bars(
        o[np.newaxis, :],
        h[np.newaxis, :],
        low_arr[np.newaxis, :],
        c[np.newaxis, :],
        np.ones((1, len(o)), dtype=bool),
    )
    is_valid = is_valid_mat[0]

    floored_secs = floored.tz_localize(None).to_numpy(dtype="datetime64[s]").astype(np.int64)
    unique_secs, start_indices = np.unique(floored_secs, return_index=True)
    end_indices = np.append(start_indices[1:], len(floored_secs))

    n_out = len(unique_secs)
    out_o = np.empty(n_out, dtype=np.float64)
    out_h = np.empty(n_out, dtype=np.float64)
    out_l = np.empty(n_out, dtype=np.float64)
    out_c = np.empty(n_out, dtype=np.float64)
    out_v = np.empty(n_out, dtype=np.float64)

    for out_idx, (s_idx, e_idx) in enumerate(zip(start_indices, end_indices, strict=True)):
        if e_idx - s_idx == 1:
            out_o[out_idx] = o[s_idx]
            out_h[out_idx] = h[s_idx]
            out_l[out_idx] = low_arr[s_idx]
            out_c[out_idx] = c[s_idx]
            out_v[out_idx] = v[s_idx]
            continue

        valid_positions = np.flatnonzero(is_valid[s_idx:e_idx]) + s_idx
        if len(valid_positions) == 0:
            latest = e_idx - 1
            out_o[out_idx] = o[latest]
            out_h[out_idx] = h[latest]
            out_l[out_idx] = low_arr[latest]
            out_c[out_idx] = c[latest]
            out_v[out_idx] = v[latest]
        elif len(valid_positions) == 1:
            pos = int(valid_positions[0])
            out_o[out_idx] = o[pos]
            out_h[out_idx] = h[pos]
            out_l[out_idx] = low_arr[pos]
            out_c[out_idx] = c[pos]
            out_v[out_idx] = v[pos]
        else:
            out_o[out_idx] = o[int(valid_positions[0])]
            out_h[out_idx] = float(np.max(h[valid_positions]))
            out_l[out_idx] = float(np.min(low_arr[valid_positions]))
            out_c[out_idx] = c[int(valid_positions[-1])]
            vols = v[valid_positions]
            finite_vols = vols[np.isfinite(vols)]
            out_v[out_idx] = float(np.sum(finite_vols)) if len(finite_vols) > 0 else np.nan

    out_index = pd.to_datetime(unique_secs, unit="s", utc=True).as_unit("s")
    return pd.DataFrame(
        {
            "open": out_o,
            "high": out_h,
            "low": out_l,
            "close": out_c,
            "volume": out_v,
        },
        index=out_index,
    )


class YahooCMEFeed:
    """Live keyless Yahoo Finance v8 1h OHLCVFeed adapter for CME 23/5 futures."""

    BASE_URL = "https://query2.finance.yahoo.com/v8/finance/chart"

    def __init__(
        self,
        *,
        http_get: HttpGetFn | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
    ) -> None:
        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {max_retries}")
        self._http_get = http_get
        self._timeout = timeout
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._session: requests.Session | None = None

    def _get_json(self, url: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
        if self._http_get is not None:
            payload = self._http_get(url, params)
            if not isinstance(payload, Mapping):
                raise RuntimeError(f"Expected JSON object from Yahoo feed, got {type(payload)!r}")
            return payload
        if self._session is None:
            session = requests.Session()
            session.headers.update({"User-Agent": _DEFAULT_USER_AGENT})
            self._session = session
        payload = _http_get_json_with_retries(
            self._session,
            url,
            params,
            timeout=self._timeout,
            max_retries=self._max_retries,
            backoff_seconds=self._backoff_seconds,
        )
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"Expected JSON object from Yahoo Finance, got {type(payload)!r}")
        return payload

    def _parse_symbol_payload(
        self,
        symbol: str,
        payload: Mapping[str, Any],
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
    ) -> RawOHLCVFrame:
        chart = payload.get("chart")
        if not isinstance(chart, Mapping):
            raise RuntimeError(f"Malformed Yahoo chart payload for {symbol!r}")
        if chart.get("error"):
            raise RuntimeError(f"Yahoo Finance error for {symbol!r}: {chart['error']}")

        results = chart.get("result") or []
        if not results:
            return empty_ohlcv_frame()

        result = results[0]
        raw_timestamps = result.get("timestamp") or []
        if not raw_timestamps:
            return empty_ohlcv_frame()

        indicators = result.get("indicators") or {}
        quotes = indicators.get("quote") or []
        if not quotes:
            return empty_ohlcv_frame()
        quote = quotes[0]

        n = len(raw_timestamps)
        # Always convert Unix epochs to UTC first (never local-tz before floor) for DST safety.
        raw_utc = pd.to_datetime(raw_timestamps, unit="s", utc=True).as_unit("s")
        frame = pd.DataFrame(
            {
                "open": _to_float_array(quote.get("open"), n, "open"),
                "high": _to_float_array(quote.get("high"), n, "high"),
                "low": _to_float_array(quote.get("low"), n, "low"),
                "close": _to_float_array(quote.get("close"), n, "close"),
                "volume": _to_float_array(quote.get("volume"), n, "volume"),
            },
            index=raw_utc,
        )

        in_range = (frame.index >= start_ts) & (frame.index < end_ts)
        if not bool(in_range.any()):
            return empty_ohlcv_frame()

        # Sort by raw UTC timestamp BEFORE calling .floor("h") so colliding :00/:30 rows
        # are always ordered chronologically regardless of input order.
        frame = frame.loc[in_range].sort_index(kind="mergesort")
        frame = _dedup_exact_raw_timestamps(frame)
        return _collapse_floored_hour_collisions(frame)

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
        params = {
            "interval": "1h",
            "period1": int(start.timestamp()),
            "period2": int(end.timestamp()),
            "includePrePost": "true",
        }

        out: dict[str, RawOHLCVFrame] = {}
        for symbol in symbols:
            url = f"{self.BASE_URL}/{symbol}"
            payload = self._get_json(url, params)
            out[symbol] = self._parse_symbol_payload(symbol, payload, start_ts, end_ts)
        return out


class BinanceFuturesFeed:
    """Live keyless Binance USDT-M Futures 1h OHLCVFeed with forward pagination."""

    BASE_URL = "https://fapi.binance.com/fapi/v1/klines"
    MAX_LIMIT = 1500
    BAR_DURATION_MS = 3_600_000

    def __init__(
        self,
        *,
        http_get: HttpGetFn | None = None,
        clock: ClockFn | None = None,
        limit: int = MAX_LIMIT,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
    ) -> None:
        if not (1 <= limit <= self.MAX_LIMIT):
            raise ValueError(f"limit must be in [1, {self.MAX_LIMIT}], got {limit}")
        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {max_retries}")
        self._http_get = http_get
        self._clock = clock if clock is not None else _utc_now
        self._limit = limit
        self._timeout = timeout
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._session: requests.Session | None = None

    def _get_page(self, params: Mapping[str, Any]) -> list[Any]:
        if self._http_get is not None:
            payload = self._http_get(self.BASE_URL, params)
        else:
            if self._session is None:
                session = requests.Session()
                session.headers.update({"User-Agent": _DEFAULT_USER_AGENT})
                self._session = session
            payload = _http_get_json_with_retries(
                self._session,
                self.BASE_URL,
                params,
                timeout=self._timeout,
                max_retries=self._max_retries,
                backoff_seconds=self._backoff_seconds,
            )
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected Binance klines payload: {payload!r}")
        return payload

    def _fetch_symbol(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        now_ms: int,
    ) -> RawOHLCVFrame:
        request_end_ms = end_ms - 1
        cursor_ms = start_ms
        rows: list[tuple[int, float, float, float, float, float]] = []
        seen_open_ms: set[int] = set()

        while cursor_ms <= request_end_ms:
            params = {
                "symbol": symbol,
                "interval": "1h",
                "startTime": cursor_ms,
                "endTime": request_end_ms,
                "limit": self._limit,
            }
            page = self._get_page(params)
            if not page:
                break

            last_open_ms: int | None = None
            for kline in page:
                open_time_ms = int(kline[0])
                close_time_ms = int(kline[6])
                if last_open_ms is None or open_time_ms > last_open_ms:
                    last_open_ms = open_time_ms

                if open_time_ms < start_ms or open_time_ms >= end_ms:
                    continue
                # Drop any in-progress unclosed Hourly Bar to prevent partial-bar lookahead.
                if close_time_ms > now_ms:
                    continue
                if open_time_ms in seen_open_ms:
                    continue
                seen_open_ms.add(open_time_ms)
                rows.append(
                    (
                        open_time_ms,
                        float(kline[1]),
                        float(kline[2]),
                        float(kline[3]),
                        float(kline[4]),
                        float(kline[5]),
                    )
                )

            if len(page) < self._limit or last_open_ms is None:
                break

            next_cursor_ms = last_open_ms + self.BAR_DURATION_MS
            if next_cursor_ms <= cursor_ms:
                break
            cursor_ms = next_cursor_ms

        if not rows:
            return empty_ohlcv_frame()

        rows.sort(key=lambda r: r[0])
        open_times_ms = [r[0] for r in rows]
        index = pd.to_datetime(open_times_ms, unit="ms", utc=True).floor("h").as_unit("s")
        return pd.DataFrame(
            {
                "open": np.array([r[1] for r in rows], dtype=np.float64),
                "high": np.array([r[2] for r in rows], dtype=np.float64),
                "low": np.array([r[3] for r in rows], dtype=np.float64),
                "close": np.array([r[4] for r in rows], dtype=np.float64),
                "volume": np.array([r[5] for r in rows], dtype=np.float64),
            },
            index=index,
        )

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

        now_utc = ensure_utc_datetime(self._clock(), "clock()")
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        now_ms = int(now_utc.timestamp() * 1000)

        return {
            symbol: self._fetch_symbol(symbol, start_ms, end_ms, now_ms)
            for symbol in symbols
        }
