"""Seam S1 & S2 tests for macroshock.market_panel (hygiene, feeds, calendar, encoders, windows)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from macroshock.market_panel import (
    CME_PANEL_SPEC,
    CRYPTO_PANEL_SPEC,
    TIMESFM3_CUTOFF_UTC,
    BinanceFuturesFeed,
    BinarySpikeEncoder,
    CalendarAlignmentReport,
    CausalWindow,
    CovariateEncoder,
    EncodedCovariates,
    HoDFourierEncoder,
    HygieneFlag,
    InMemoryFeed,
    InsufficientValidHistoryError,
    MacroCalendar,
    MacroEvent,
    MixedScheduleError,
    OHLCVFeed,
    PanelSpec,
    SignedRampEncoder,
    UnderfilledContextError,
    VariateLimitError,
    YahooCMEFeed,
    build_panel,
    extract_window,
    load_calendar,
    validate_calendar_alignment,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
CALENDAR_PATH = REPO_ROOT / "data" / "macro_calendar_2024_2026.json"


def _make_ohlcv_frame(
    timestamps: list[str],
    rows: list[tuple[float, float, float, float, float]],
) -> pd.DataFrame:
    index = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    return pd.DataFrame(rows, index=index, columns=["open", "high", "low", "close", "volume"])


def test_build_panel_exact_gk_parkinson_ilar_literals() -> None:
    """Verify exact closed-form GK, Parkinson, and ILaR targets against independent literals."""
    frame = _make_ohlcv_frame(
        timestamps=["2026-09-01T12:00:00Z", "2026-09-01T13:00:00Z"],
        rows=[
            (100.0, 110.0, 90.0, 100.0, 10_000.0),
            (100.0, 104.0, 98.0, 102.0, 10_000.0),
        ],
    )
    spec = PanelSpec(
        panel_id="synthetic_cme_single",
        schedule="CME_23x5",
        symbols=("ES=F",),
        negative_controls={},
    )
    feed = InMemoryFeed({"ES=F": frame})
    start_utc = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)
    end_utc = datetime(2026, 9, 1, 14, 0, tzinfo=UTC)

    panel = build_panel(spec, feed=feed, start_utc=start_utc, end_utc=end_utc)

    assert panel.spec == spec
    assert panel.timestamps_utc.dtype == np.dtype("datetime64[s]")
    assert np.array_equal(
        panel.timestamps_utc,
        np.array(["2026-09-01T12:00:00", "2026-09-01T13:00:00"], dtype="datetime64[s]"),
    )
    assert panel.hygiene.dtype == np.uint16
    assert np.array_equal(
        panel.hygiene,
        np.array([[HygieneFlag.OK, HygieneFlag.OK]], dtype=np.uint16),
    )
    assert np.allclose(panel.close, np.array([[100.0, 102.0]]), atol=1e-12)

    # Bar 1 independent closed-form literals (O=100, H=110, L=90, C=100, V=10_000)
    assert np.isclose(panel.targets["log_rv_gk"][0, 0], -3.90532727, atol=1e-6)
    assert np.isclose(panel.targets["log_rv_parkinson"][0, 0], -4.23196153, atol=1e-6)
    assert np.isclose(panel.targets["ilar_gk"][0, 0], -8.86041891, atol=1e-6)
    assert np.isclose(panel.targets["ilar_parkinson"][0, 0], -9.02373604, atol=1e-6)

    # Bar 2 independent closed-form literals (O=100, H=104, L=98, C=102, V=10_000, prev_close=100)
    assert np.isclose(panel.targets["log_rv_gk"][0, 1], -6.42898493, atol=1e-6)
    assert np.isclose(panel.targets["log_rv_parkinson"][0, 1], -6.66591513, atol=1e-6)
    assert np.isclose(panel.targets["ilar_gk"][0, 1], -10.13214906, atol=1e-6)
    assert np.isclose(panel.targets["ilar_parkinson"][0, 1], -10.25061416, atol=1e-6)

    # Deterministic SHA-256 fingerprint
    assert len(panel.fingerprint) == 64
    panel_repeat = build_panel(spec, feed=feed, start_utc=start_utc, end_utc=end_utc)
    assert panel.fingerprint == panel_repeat.fingerprint


def test_build_panel_flags_roll_gap_zero_vol_bad_ohlc_and_clamps_negative_gk() -> None:
    """Pin Review Focus #5: hygiene bitmask rules, zero volume, bad OHLC, and eps clamping."""
    timestamps = [f"2026-09-02T{hour:02d}:00:00Z" for hour in range(10, 18)]
    cl_rows = [
        # t=0: anchor bar (prev_close -> 100.0)
        (100.0, 102.0, 99.0, 100.0, 10_000.0),
        # t=1: |open/prev_close - 1| = 0.024 <= 0.025 -> OK
        (102.4, 104.0, 100.0, 100.0, 10_000.0),
        # t=2: |open/prev_close - 1| = 0.031 > 0.025 -> ROLL_GAP
        (103.1, 105.0, 100.0, 100.0, 10_000.0),
        # t=3: V=0 -> ZERO_VOLUME (RV finite, ILaR NaN)
        (100.0, 104.0, 98.0, 100.0, 0.0),
        # t=4: L > O -> BAD_OHLC (all targets NaN; prev_close remains 100.0)
        (100.0, 105.0, 101.0, 102.0, 10_000.0),
        # t=5: flat zero-range bar -> FLAT_BAR, clamped at log(1e-11)
        (100.0, 100.0, 100.0, 100.0, 10_000.0),
        # t=6: non-flat marubozu where raw GK (7.28e-12) < eps (1e-11) < raw Parkinson (2.31e-11)
        (100.0, 100.0008, 100.0, 100.0008, 10_000.0),
        # t=7: 5% full marubozu (O=100, H=105, L=100, C=105); note 0.5 - (2*ln(2)-1) = +0.1137 > 0,
        # so raw GK = +2.7067e-4 > eps (GK < 0 is impossible for valid OHLC).
        (100.0, 105.0, 100.0, 105.0, 10_000.0),
    ]
    es_rows = [(5000.0, 5010.0, 4990.0, 5000.0, 50_000.0)] * len(timestamps)

    spec = PanelSpec(
        panel_id="synthetic_cme_hygiene",
        schedule="CME_23x5",
        symbols=("CL=F", "ES=F"),
        negative_controls={"FOMC": ("CL=F",)},
    )
    feed = InMemoryFeed(
        {
            "CL=F": _make_ohlcv_frame(timestamps, cl_rows),
            "ES=F": _make_ohlcv_frame(timestamps, es_rows),
        }
    )
    panel = build_panel(
        spec,
        feed=feed,
        start_utc=datetime(2026, 9, 2, 10, 0, tzinfo=UTC),
        end_utc=datetime(2026, 9, 2, 18, 0, tzinfo=UTC),
    )

    cl_flags = panel.hygiene[0]
    log_rv_gk = panel.targets["log_rv_gk"][0]
    log_rv_p = panel.targets["log_rv_parkinson"][0]
    ilar_gk = panel.targets["ilar_gk"][0]
    ilar_p = panel.targets["ilar_parkinson"][0]

    # t=0 anchor & t=1 (0.024 gap) stay OK
    assert cl_flags[0] == HygieneFlag.OK
    assert cl_flags[1] == HygieneFlag.OK

    # t=2 (0.031 gap) sets ROLL_GAP
    assert bool(cl_flags[2] & HygieneFlag.ROLL_GAP)
    assert not bool(cl_flags[2] & HygieneFlag.BAD_OHLC)

    # t=3 (V=0) sets ZERO_VOLUME: RV finite, ILaR NaN
    assert cl_flags[3] == HygieneFlag.ZERO_VOLUME
    assert np.isfinite(log_rv_gk[3])
    assert np.isfinite(log_rv_p[3])
    assert np.isnan(ilar_gk[3])
    assert np.isnan(ilar_p[3])

    # t=4 (L > O) sets BAD_OHLC: all targets NaN
    assert cl_flags[4] == HygieneFlag.BAD_OHLC
    assert np.isnan(log_rv_gk[4])
    assert np.isnan(log_rv_p[4])
    assert np.isnan(ilar_gk[4])
    assert np.isnan(ilar_p[4])

    # t=5 flat bar sets FLAT_BAR and clamps at log(1e-11) = -25.32843602
    assert cl_flags[5] == HygieneFlag.FLAT_BAR
    assert np.isclose(log_rv_gk[5], -25.32843602, atol=1e-6)
    assert np.isclose(log_rv_p[5], -25.32843602, atol=1e-6)
    assert np.isfinite(ilar_gk[5])
    assert np.isclose(ilar_gk[5], -19.57197329, atol=1e-6)

    # t=6 non-flat sub-eps marubozu clamps GK at log(1e-11) while Parkinson stays unclamped
    assert cl_flags[6] == HygieneFlag.OK
    assert np.isclose(log_rv_gk[6], -25.32843602, atol=1e-6)
    assert np.isclose(log_rv_p[6], -24.49192747, atol=1e-6)
    assert np.isfinite(ilar_gk[6])
    assert np.isclose(ilar_gk[6], -19.57197729, atol=1e-6)

    # t=7 5% marubozu stays OK with finite exact GK and ILaR literals
    assert cl_flags[7] == HygieneFlag.OK
    assert np.isfinite(log_rv_gk[7])
    assert np.isfinite(ilar_gk[7])
    assert np.isclose(log_rv_gk[7], -8.21459537, atol=1e-6)
    assert np.isclose(ilar_gk[7], -11.03944804, atol=1e-6)


def test_build_panel_rejects_mixed_cme_and_crypto_schedule() -> None:
    """Enforce ADR-0001 panel separation, CME >=4/8 active bar filter, and Crypto 24/7 grid."""
    assert len(CME_PANEL_SPEC.symbols) == 8
    assert CME_PANEL_SPEC.negative_controls == {"FOMC": ("CL=F", "NG=F")}
    assert CRYPTO_PANEL_SPEC.symbols == ("BTCUSDT", "ETHUSDT")

    start_utc = datetime(2026, 9, 3, 12, 0, tzinfo=UTC)
    end_utc = datetime(2026, 9, 3, 15, 0, tzinfo=UTC)
    valid_bar = (100.0, 102.0, 99.0, 101.0, 10_000.0)
    bad_bar = (100.0, 102.0, 101.0, 101.0, 10_000.0)  # L > O -> BAD_OHLC

    # 1. Mixed CME + Crypto symbols must raise MixedScheduleError under either schedule
    mixed_feed = InMemoryFeed(
        {
            "ES=F": _make_ohlcv_frame(["2026-09-03T12:00:00Z"], [valid_bar]),
            "BTCUSDT": _make_ohlcv_frame(["2026-09-03T12:00:00Z"], [valid_bar]),
        }
    )
    for schedule in ("CME_23x5", "CRYPTO_24x7"):
        mixed_spec = PanelSpec(
            panel_id=f"mixed_{schedule}",
            schedule=schedule,
            symbols=("ES=F", "BTCUSDT"),
            negative_controls={},
        )
        with pytest.raises(MixedScheduleError):
            build_panel(mixed_spec, feed=mixed_feed, start_utc=start_utc, end_utc=end_utc)

    # 2. CME_23x5 drops bars with < 4/8 valid OHLC assets and retains bars with >= 4/8
    cme_frames: dict[str, pd.DataFrame] = {}
    for idx, symbol in enumerate(CME_PANEL_SPEC.symbols):
        ts_list: list[str] = []
        rows: list[tuple[float, float, float, float, float]] = []
        # 12:00Z: only 3 valid assets (idx 0,1,2) + 1 BAD_OHLC (idx 3) + 4 missing -> 3/8 -> DROP
        if idx < 3:
            ts_list.append("2026-09-03T12:00:00Z")
            rows.append(valid_bar)
        elif idx == 3:
            ts_list.append("2026-09-03T12:00:00Z")
            rows.append(bad_bar)
        # 13:00Z: 4 valid assets (idx 0..3) + 4 missing -> 4/8 -> KEEP
        if idx < 4:
            ts_list.append("2026-09-03T13:00:00Z")
            rows.append(valid_bar)
        # 14:00Z: all 8 valid assets -> 8/8 -> KEEP
        ts_list.append("2026-09-03T14:00:00Z")
        rows.append(valid_bar)
        cme_frames[symbol] = _make_ohlcv_frame(ts_list, rows)

    cme_panel = build_panel(
        CME_PANEL_SPEC,
        feed=InMemoryFeed(cme_frames),
        start_utc=start_utc,
        end_utc=end_utc,
    )
    assert np.array_equal(
        cme_panel.timestamps_utc,
        np.array(["2026-09-03T13:00:00", "2026-09-03T14:00:00"], dtype="datetime64[s]"),
    )
    assert np.array_equal(cme_panel.hygiene[:4, 0], np.full(4, HygieneFlag.OK, dtype=np.uint16))
    assert np.array_equal(
        cme_panel.hygiene[4:, 0], np.full(4, HygieneFlag.MISSING, dtype=np.uint16)
    )
    assert np.array_equal(cme_panel.hygiene[:, 1], np.full(8, HygieneFlag.OK, dtype=np.uint16))

    # 3. CRYPTO_24x7 preserves continuous hourly UTC grid even when intermediate hours are missing
    crypto_start = datetime(2026, 9, 5, 0, 0, tzinfo=UTC)  # Saturday UTC
    crypto_end = datetime(2026, 9, 5, 4, 0, tzinfo=UTC)
    crypto_feed = InMemoryFeed(
        {
            "BTCUSDT": _make_ohlcv_frame(
                ["2026-09-05T00:00:00Z", "2026-09-05T03:00:00Z"],
                [valid_bar, valid_bar],
            ),
            "ETHUSDT": _make_ohlcv_frame(
                ["2026-09-05T00:00:00Z"],
                [valid_bar],
            ),
        }
    )
    crypto_panel = build_panel(
        CRYPTO_PANEL_SPEC,
        feed=crypto_feed,
        start_utc=crypto_start,
        end_utc=crypto_end,
    )
    expected_crypto_ts = np.array(
        [
            "2026-09-05T00:00:00",
            "2026-09-05T01:00:00",
            "2026-09-05T02:00:00",
            "2026-09-05T03:00:00",
        ],
        dtype="datetime64[s]",
    )
    assert np.array_equal(crypto_panel.timestamps_utc, expected_crypto_ts)
    # BTCUSDT: OK at 00:00 & 03:00, MISSING at 01:00 & 02:00
    assert np.array_equal(
        crypto_panel.hygiene[0],
        np.array(
            [HygieneFlag.OK, HygieneFlag.MISSING, HygieneFlag.MISSING, HygieneFlag.OK],
            dtype=np.uint16,
        ),
    )
    # ETHUSDT: OK at 00:00, MISSING at 01:00, 02:00, 03:00
    assert np.array_equal(
        crypto_panel.hygiene[1],
        np.array(
            [HygieneFlag.OK, HygieneFlag.MISSING, HygieneFlag.MISSING, HygieneFlag.MISSING],
            dtype=np.uint16,
        ),
    )
    assert np.all(np.isnan(crypto_panel.targets["log_rv_gk"][0, 1:3]))
    assert np.isfinite(crypto_panel.targets["log_rv_gk"][0, 0])
    assert np.isfinite(crypto_panel.targets["log_rv_gk"][0, 3])


def test_yahoo_cme_feed_floors_utc_dedups_half_hour_and_handles_nov1_dst() -> None:
    """Pin Review Focus #1 & Carryover Minor #2: UTC-first floor, :30 dedup, Nov 1 DST fallback."""
    sample_payload = json.loads(
        (FIXTURES_DIR / "yahoo_cme_sample.json").read_text(encoding="utf-8")
    )
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_http_get(url: str, params: dict[str, Any]) -> dict[str, Any]:
        calls.append((url, dict(params)))
        return sample_payload

    feed = YahooCMEFeed(http_get=fake_http_get)
    assert isinstance(feed, OHLCVFeed)

    start_utc = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    end_utc = datetime(2026, 11, 1, 18, 0, tzinfo=UTC)
    frames = feed.fetch_ohlcv(("ZN=F",), start_utc, end_utc)

    assert len(calls) == 1
    assert calls[0][0].endswith("/ZN=F")
    assert calls[0][1]["interval"] == "1h"

    frame = frames["ZN=F"]
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert frame.index.tz == UTC
    assert frame.index.dtype == pd.DatetimeTZDtype("s", UTC)
    assert frame.index.is_monotonic_increasing
    assert not frame.index.has_duplicates

    expected_idx = pd.DatetimeIndex(
        [
            "2026-11-01T04:00:00Z",
            "2026-11-01T05:00:00Z",
            "2026-11-01T06:00:00Z",
            "2026-11-01T07:00:00Z",
            "2026-11-01T13:00:00Z",
            "2026-11-01T14:00:00Z",
            "2026-11-01T15:00:00Z",
        ]
    ).as_unit("s")
    assert frame.index.equals(expected_idx)

    # Nov 1 DST fallback: 05:00Z (01:00 EDT) and 06:00Z (01:00 EST) stay distinct with exact OHLC
    row_05 = frame.loc[pd.Timestamp("2026-11-01T05:00:00Z")]
    row_06 = frame.loc[pd.Timestamp("2026-11-01T06:00:00Z")]
    assert tuple(row_05[["open", "high", "low", "close", "volume"]]) == (
        108.25,
        109.0,
        108.0,
        108.75,
        1400.0,
    )
    assert tuple(row_06[["open", "high", "low", "close", "volume"]]) == (
        108.75,
        109.25,
        108.5,
        109.0,
        1100.0,
    )

    # Unsorted [13:30Z, 13:00Z] intraday split sorts raw UTC first, merges OHLC & combines volume
    row_13 = frame.loc[pd.Timestamp("2026-11-01T13:00:00Z")]
    assert tuple(row_13[["open", "high", "low", "close", "volume"]]) == (
        109.0,
        112.0,
        108.5,
        111.5,
        1600.0,
    )

    # Null 14:00Z + valid 14:30Z keeps the valid bar verbatim
    row_14 = frame.loc[pd.Timestamp("2026-11-01T14:00:00Z")]
    assert tuple(row_14[["open", "high", "low", "close", "volume"]]) == (
        111.5,
        113.0,
        111.0,
        112.5,
        750.0,
    )

    # Exact duplicate raw timestamp 15:00Z keeps valid row without double-counting volume
    row_15 = frame.loc[pd.Timestamp("2026-11-01T15:00:00Z")]
    assert tuple(row_15[["open", "high", "low", "close", "volume"]]) == (
        112.5,
        114.0,
        112.0,
        113.5,
        900.0,
    )

    # End-to-end build_panel with YahooCMEFeed produces datetime64[s] UTC timestamps & clean OHLC
    spec = PanelSpec(
        panel_id="cme_zn_dst",
        schedule="CME_23x5",
        symbols=("ZN=F",),
        negative_controls={},
    )
    panel = build_panel(spec, feed=feed, start_utc=start_utc, end_utc=end_utc)
    assert panel.timestamps_utc.dtype == np.dtype("datetime64[s]")
    assert len(panel.timestamps_utc) == 7
    assert np.all((panel.hygiene & np.uint16(HygieneFlag.BAD_OHLC)) == 0)

    # Carryover Minor #2: unsorted [13:30Z, 13:00Z] in build_panel/_normalize_frame selects 13:30Z
    unsorted_frame = _make_ohlcv_frame(
        timestamps=["2026-11-01T13:30:00Z", "2026-11-01T13:00:00Z"],
        rows=[
            (110.5, 112.0, 110.0, 111.5, 600.0),
            (109.0, 111.0, 108.5, 110.0, 1000.0),
        ],
    )
    panel_unsorted = build_panel(
        spec,
        feed=InMemoryFeed({"ZN=F": unsorted_frame}),
        start_utc=datetime(2026, 11, 1, 13, 0, tzinfo=UTC),
        end_utc=datetime(2026, 11, 1, 14, 0, tzinfo=UTC),
    )
    assert len(panel_unsorted.timestamps_utc) == 1
    assert np.isclose(panel_unsorted.close[0, 0], 111.5, atol=1e-12)


def test_binance_futures_feed_paginates_and_drops_unclosed_candle() -> None:
    """Pin Review Focus #2: forward startTime pagination >1,500 bars and unclosed candle drop."""
    page1 = json.loads((FIXTURES_DIR / "binance_klines_page1.json").read_text(encoding="utf-8"))
    page2 = json.loads((FIXTURES_DIR / "binance_klines_page2.json").read_text(encoding="utf-8"))
    assert len(page1) == 1500
    assert len(page2) == 3

    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_http_get(url: str, params: dict[str, Any]) -> list[list[Any]]:
        calls.append((url, dict(params)))
        if len(calls) == 1:
            return page1
        if len(calls) == 2:
            return page2
        return []

    # Freeze clock 30 minutes into bar 1502 (open=14:00Z, close=14:59:59.999Z -> unclosed!)
    frozen_now = datetime(2026, 11, 2, 14, 30, tzinfo=UTC)
    feed = BinanceFuturesFeed(http_get=fake_http_get, clock=lambda: frozen_now)
    assert isinstance(feed, OHLCVFeed)

    start_utc = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    end_utc = datetime(2026, 11, 2, 15, 0, tzinfo=UTC)
    frames = feed.fetch_ohlcv(("BTCUSDT",), start_utc, end_utc)

    assert len(calls) == 2
    assert calls[0][1]["symbol"] == "BTCUSDT"
    assert calls[0][1]["interval"] == "1h"
    assert calls[0][1]["startTime"] == int(start_utc.timestamp() * 1000)
    assert calls[1][1]["startTime"] == int(page1[-1][0]) + 3_600_000

    frame = frames["BTCUSDT"]
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert frame.index.tz == UTC
    assert frame.index.dtype == pd.DatetimeTZDtype("s", UTC)
    assert frame.index.is_monotonic_increasing
    assert not frame.index.has_duplicates
    assert len(frame) == 1502
    assert frame.index[0] == pd.Timestamp("2026-09-01T00:00:00Z")
    assert frame.index[-1] == pd.Timestamp("2026-11-02T13:00:00Z")
    assert pd.Timestamp("2026-11-02T14:00:00Z") not in frame.index
    assert np.isclose(frame.iloc[0]["open"], 60000.0, atol=1e-9)
    assert np.isclose(frame.iloc[-1]["volume"], 2501.0, atol=1e-9)


def test_load_calendar_dst_and_alignment_validator() -> None:
    """Verify official tier1_core calendar DST/BLS shifts and calendar alignment validator."""
    cal = load_calendar(CALENDAR_PATH, tier="tier1_core")
    assert isinstance(cal, MacroCalendar)
    assert cal.schema_version == "1.0.0"

    by_id = {ev.event_id: ev for ev in cal.events}
    families_present = {ev.event_family for ev in cal.events}
    assert families_present == {"FOMC", "CPI", "NFP", "EIA_OIL", "EIA_GAS"}
    assert all(ev.event_family != "BOJ" for ev in cal.events)

    # Pin exact EDT -> EST transitions and live December 2026 targets
    assert by_id["2026-10-28_FOMC"].shock_hour == datetime(2026, 10, 28, 18, 0, tzinfo=UTC)
    assert by_id["2026-12-09_FOMC"].shock_hour == datetime(2026, 12, 9, 19, 0, tzinfo=UTC)
    assert by_id["2026-12-04_NFP"].scheduled_utc == datetime(2026, 12, 4, 13, 30, tzinfo=UTC)
    assert by_id["2026-12-04_NFP"].shock_hour == datetime(2026, 12, 4, 13, 0, tzinfo=UTC)
    assert by_id["2026-12-10_CPI"].scheduled_utc == datetime(2026, 12, 10, 13, 30, tzinfo=UTC)
    assert by_id["2026-12-10_CPI"].shock_hour == datetime(2026, 12, 10, 13, 0, tzinfo=UTC)

    # Pin verified H1 2026 BLS holiday/lapse shifts (zero heuristic first-Friday mistakes)
    for expected_id in (
        "2026-01-09_NFP",
        "2026-02-11_NFP",
        "2026-02-13_CPI",
        "2026-05-08_NFP",
        "2026-07-02_NFP",
    ):
        assert expected_id in by_id
    for wrong_heuristic_id in ("2026-01-02_NFP", "2026-02-06_NFP", "2026-07-03_NFP"):
        assert wrong_heuristic_id not in by_id

    # Verify filter_families and known_as_of (-30d for FOMC/CPI/NFP, -7d for EIA)
    dec_fomc = by_id["2026-12-09_FOMC"]
    assert dec_fomc.known_before_utc == dec_fomc.scheduled_utc - timedelta(days=30)
    fomc_only = cal.filter_families(("FOMC",))
    assert all(ev.event_family == "FOMC" for ev in fomc_only.events)
    just_before_known = dec_fomc.known_before_utc - timedelta(seconds=1)
    known_before = {ev.event_id for ev in fomc_only.known_as_of(just_before_known)}
    known_at = {ev.event_id for ev in fomc_only.known_as_of(dec_fomc.known_before_utc)}
    assert "2026-12-09_FOMC" not in known_before
    assert "2026-12-09_FOMC" in known_at

    # Build a synthetic ZN=F panel with exact 3.0x linear RV uplift on Oct 28 FOMC & Dec 4 NFP.
    # Calm bar (O=C=100, H=100*e^a, L=100*e^-a) has RV_GK = 0.5*(2a)^2 = 2a^2;
    # Shock bar with half-log-range a*sqrt(3) has exact RV_GK = 3.0 * (2a^2).
    a_calm = 0.005
    a_shock = a_calm * math.sqrt(3.0)
    calm_bar = (100.0, 100.0 * math.exp(a_calm), 100.0 * math.exp(-a_calm), 100.0, 10_000.0)
    shock_bar = (100.0, 100.0 * math.exp(a_shock), 100.0 * math.exp(-a_shock), 100.0, 25_000.0)

    ts_list = [
        "2026-10-28T17:00:00Z",
        "2026-10-28T18:00:00Z",  # FOMC shock_hour (3.0x)
        "2026-10-29T17:00:00Z",
        "2026-10-29T18:00:00Z",  # Calm hour (1.0x)
        "2026-12-04T12:00:00Z",
        "2026-12-04T13:00:00Z",  # NFP shock_hour (3.0x)
    ]
    rows = [calm_bar, shock_bar, calm_bar, calm_bar, calm_bar, shock_bar]
    spec = PanelSpec(
        panel_id="synthetic_zn_alignment",
        schedule="CME_23x5",
        symbols=("ZN=F",),
        negative_controls={},
    )
    panel = build_panel(
        spec,
        feed=InMemoryFeed({"ZN=F": _make_ohlcv_frame(ts_list, rows)}),
        start_utc=datetime(2026, 10, 28, 0, 0, tzinfo=UTC),
        end_utc=datetime(2026, 12, 5, 0, 0, tzinfo=UTC),
    )

    good_cal = MacroCalendar(
        events=(by_id["2026-10-28_FOMC"], by_id["2026-12-04_NFP"]),
        schema_version="1.0.0",
    )
    good_report = validate_calendar_alignment(panel, good_cal, min_uplift_ratio=1.5)
    assert isinstance(good_report, CalendarAlignmentReport)
    assert good_report.passed is True
    assert good_report.checked_events == 2
    assert good_report.flagged_event_ids == ()
    assert np.isclose(good_report.median_uplift_by_family["FOMC"], 3.0, atol=1e-6)
    assert np.isclose(good_report.median_uplift_by_family["NFP"], 3.0, atol=1e-6)

    # Deliberately shift FOMC to the wrong calm date (2026-10-29 18:00Z) -> must fail & flag it
    wrong_event = MacroEvent(
        event_id="2026-10-29_FOMC_WRONG",
        event_family="FOMC",
        scheduled_utc=datetime(2026, 10, 29, 18, 0, tzinfo=UTC),
        shock_hour=datetime(2026, 10, 29, 18, 0, tzinfo=UTC),
        known_before_utc=datetime(2026, 9, 29, 18, 0, tzinfo=UTC),
        source_ref="deliberately shifted synthetic test event",
    )
    bad_cal = MacroCalendar(
        events=(wrong_event, by_id["2026-12-04_NFP"]),
        schema_version="1.0.0",
    )
    bad_report = validate_calendar_alignment(panel, bad_cal, min_uplift_ratio=1.5)
    assert bad_report.passed is False
    assert "2026-10-29_FOMC_WRONG" in bad_report.flagged_event_ids
    assert "2026-12-04_NFP" not in bad_report.flagged_event_ids


def test_validate_calendar_alignment_flags_dst_aftershock_and_allows_elevated_turmoil() -> None:
    """With >=5 calm same-hour bars, flag +1h aftershocks without false-flagging turmoil bars."""
    a_calm = 0.005

    def bar_with_rv_scale(scale: float) -> tuple[float, float, float, float, float]:
        half_range = a_calm * math.sqrt(scale)
        return (
            100.0,
            100.0 * math.exp(half_range),
            100.0 * math.exp(-half_range),
            100.0,
            10_000.0,
        )

    ts_list: list[str] = []
    rows: list[tuple[float, float, float, float, float]] = []

    # 6 calm days covering 12:00Z, 13:00Z, 17:00Z, 18:00Z, 19:00Z -> >=5 calm same-hour bars each
    for day in range(1, 7):
        for hour in (12, 13, 17, 18, 19):
            ts_list.append(f"2026-10-{day:02d}T{hour:02d}:00:00Z")
            rows.append(bar_with_rv_scale(1.0))

    # Two normal FOMC days (18:00Z = 4.0x calm) so FOMC family median stays >= 1.5x
    for day in (10, 12):
        ts_list.extend([f"2026-10-{day:02d}T17:00:00Z", f"2026-10-{day:02d}T18:00:00Z"])
        rows.extend([bar_with_rv_scale(1.0), bar_with_rv_scale(4.0)])

    # +1h DST-shifted FOMC day: true shock at 18:00Z (10x calm), aftershock at 19:00Z (3x calm)
    # -> uplift_prev = 0.30x (< 0.75), uplift_same_hr = 3.0x (>= 1.5): MUST be flagged!
    ts_list.extend(
        [
            "2026-10-28T17:00:00Z",
            "2026-10-28T18:00:00Z",
            "2026-10-28T19:00:00Z",
        ]
    )
    rows.extend([bar_with_rv_scale(1.0), bar_with_rv_scale(10.0), bar_with_rv_scale(3.0)])

    # Two normal NFP days (13:00Z = 4.0x calm) + one elevated-baseline turmoil NFP day
    # (12:00Z = 13.0x calm, 13:00Z = 11.5x calm -> uplift_prev ~ 0.885x, uplift_same_hr = 11.5x)
    for day in (15, 16):
        ts_list.extend([f"2026-10-{day:02d}T12:00:00Z", f"2026-10-{day:02d}T13:00:00Z"])
        rows.extend([bar_with_rv_scale(1.0), bar_with_rv_scale(4.0)])
    ts_list.extend(["2026-10-20T12:00:00Z", "2026-10-20T13:00:00Z"])
    rows.extend([bar_with_rv_scale(13.0), bar_with_rv_scale(11.5)])

    spec = PanelSpec(
        panel_id="synthetic_zn_same_hr_guard",
        schedule="CME_23x5",
        symbols=("ZN=F",),
        negative_controls={},
    )
    panel = build_panel(
        spec,
        feed=InMemoryFeed({"ZN=F": _make_ohlcv_frame(ts_list, rows)}),
        start_utc=datetime(2026, 10, 1, 0, 0, tzinfo=UTC),
        end_utc=datetime(2026, 10, 30, 0, 0, tzinfo=UTC),
    )

    def mk_event(eid: str, family: str, shock_iso: str) -> MacroEvent:
        shock = datetime.fromisoformat(shock_iso.replace("Z", "+00:00"))
        return MacroEvent(
            event_id=eid,
            event_family=family,  # type: ignore[arg-type]
            scheduled_utc=shock,
            shock_hour=shock,
            known_before_utc=shock - timedelta(days=30),
            source_ref="synthetic test",
        )

    # 1. +1h DST-shifted aftershock bar MUST be flagged even with healthy family median
    shifted_cal = MacroCalendar(
        events=(
            mk_event("2026-10-10_FOMC", "FOMC", "2026-10-10T18:00:00Z"),
            mk_event("2026-10-12_FOMC", "FOMC", "2026-10-12T18:00:00Z"),
            mk_event("2026-10-28_FOMC_PLUS1H", "FOMC", "2026-10-28T19:00:00Z"),
        ),
        schema_version="1.0.0",
    )
    shifted_report = validate_calendar_alignment(panel, shifted_cal, min_uplift_ratio=1.5)
    assert shifted_report.passed is False
    assert "2026-10-28_FOMC_PLUS1H" in shifted_report.flagged_event_ids
    assert "2026-10-10_FOMC" not in shifted_report.flagged_event_ids
    assert "2026-10-12_FOMC" not in shifted_report.flagged_event_ids

    # 2. Genuine elevated-baseline turmoil bar (prev=13x, shock=11.5x) MUST NOT be falsely flagged
    turmoil_cal = MacroCalendar(
        events=(
            mk_event("2026-10-15_NFP", "NFP", "2026-10-15T13:00:00Z"),
            mk_event("2026-10-16_NFP", "NFP", "2026-10-16T13:00:00Z"),
            mk_event("2026-10-20_NFP_TURMOIL", "NFP", "2026-10-20T13:00:00Z"),
        ),
        schema_version="1.0.0",
    )
    turmoil_report = validate_calendar_alignment(panel, turmoil_cal, min_uplift_ratio=1.5)
    assert turmoil_report.passed is True
    assert turmoil_report.flagged_event_ids == ()

    # 3. When fam_median < min_uplift_ratio, all low uplift_prev events in that family are flagged
    low_median_cal = MacroCalendar(
        events=(mk_event("2026-10-20_NFP_SOLO", "NFP", "2026-10-20T13:00:00Z"),),
        schema_version="1.0.0",
    )
    low_median_report = validate_calendar_alignment(panel, low_median_cal, min_uplift_ratio=1.5)
    assert low_median_report.passed is False
    assert low_median_report.flagged_event_ids == ("2026-10-20_NFP_SOLO",)


def test_extract_window_enforces_settled_bar_boundary_and_cutoff_regime() -> None:
    """Seam S2: enforce bar_open + 1h <= origin_ts, target_hours, zero-copy view, and regime."""
    assert TIMESFM3_CUTOFF_UTC == datetime(2026, 9, 1, 0, 0, tzinfo=UTC)

    start_utc = datetime(2026, 8, 31, 18, 0, tzinfo=UTC)
    n_bars = 12  # 2026-08-31T18:00Z .. 2026-09-01T05:00Z
    timestamps = [
        (start_utc + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(n_bars)
    ]
    # Give each bar a distinct half-range so every bar's log_rv_gk is uniquely identifiable
    rows = [
        (100.0, 100.0 + 0.5 * (i + 1), 100.0 - 0.5 * (i + 1), 100.0, 10_000.0)
        for i in range(n_bars)
    ]
    spec = PanelSpec(
        panel_id="cme_cutoff_probe",
        schedule="CME_23x5",
        symbols=("ES=F",),
        negative_controls={},
    )
    panel = build_panel(
        spec,
        feed=InMemoryFeed({"ES=F": _make_ohlcv_frame(timestamps, rows)}),
        start_utc=start_utc,
        end_utc=start_utc + timedelta(hours=n_bars),
    )

    empty_cal = MacroCalendar(events=(), schema_version="1.0.0")
    encoder = HoDFourierEncoder()
    assert isinstance(encoder, CovariateEncoder)
    assert encoder.name == "hod_fourier"

    # 1. Pre-cutoff origin: 2026-08-31T23:00:00Z -> settled bars are 18Z..22Z (indices 0..4).
    #    Bar 5 (23:00Z = origin_ts) MUST NOT appear in past_targets.
    pre_origin = datetime(2026, 8, 31, 23, 0, tzinfo=UTC)
    pre_win = extract_window(
        panel,
        origin_ts=pre_origin,
        target="log_rv_gk",
        context_len=4,
        horizon=2,
        calendar=empty_cal,
        encoder=encoder,
    )
    assert isinstance(pre_win, CausalWindow)
    assert pre_win.panel_id == "cme_cutoff_probe"
    assert pre_win.origin_ts == pre_origin
    assert pre_win.target_kind == "log_rv_gk"
    assert pre_win.symbols == ("ES=F",)
    assert pre_win.requested_context_len == 4
    assert pre_win.actual_context_len == 4
    assert pre_win.underfilled is False
    assert pre_win.leakage_regime == "PRE_CUTOFF_CONTAMINATION_FLAGGED"

    assert np.array_equal(
        pre_win.target_hours,
        np.array(["2026-08-31T23:00:00", "2026-09-01T00:00:00"], dtype="datetime64[s]"),
    )
    assert pre_win.past_targets.shape == (1, 4)
    assert pre_win.past_targets.dtype == np.float64
    assert pre_win.past_hygiene.shape == (1, 4)
    assert pre_win.past_hygiene.dtype == np.uint16
    # Bars 1..4 (19Z..22Z) included; bar 5 (23Z = origin_ts) strictly excluded
    assert np.array_equal(pre_win.past_targets, panel.targets["log_rv_gk"][:, 1:5])
    assert not np.isclose(pre_win.past_targets[0, -1], panel.targets["log_rv_gk"][0, 5])
    # Unmasked window uses zero-copy slices directly into panel buffers
    assert np.shares_memory(pre_win.past_targets, panel.targets["log_rv_gk"])
    assert np.shares_memory(pre_win.past_hygiene, panel.hygiene)

    # Covariates shape (C, L_actual) and (C, H), dtype float32, independent HoD Fourier literals
    assert pre_win.covariate_names == ("hod_sin", "hod_cos")
    assert pre_win.past_covariates.shape == (2, 4)
    assert pre_win.past_covariates.dtype == np.float32
    assert pre_win.future_covariates.shape == (2, 2)
    assert pre_win.future_covariates.dtype == np.float32
    # future_covariates[:, 0] = 23:00Z -> (sin(23pi/12), cos(23pi/12)) = (-0.25881904, 0.9659258)
    assert np.allclose(pre_win.future_covariates[:, 0], [-0.25881904, 0.9659258], atol=1e-6)
    # future_covariates[:, 1] = 00:00Z -> (sin(0), cos(0)) = (0.0, 1.0)
    assert np.allclose(pre_win.future_covariates[:, 1], [0.0, 1.0], atol=1e-6)

    # 2. Strict post-cutoff boundary: 2026-09-01T00:00:00Z -> settled bars 18Z..23Z (indices 0..5).
    post_origin = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    post_win = extract_window(
        panel,
        origin_ts=post_origin,
        target="log_rv_gk",
        context_len=4,
        horizon=3,
        calendar=empty_cal,
        encoder=encoder,
    )
    assert post_win.leakage_regime == "STRICT_POST_CUTOFF"
    assert np.array_equal(post_win.past_targets, panel.targets["log_rv_gk"][:, 2:6])
    assert not np.isclose(post_win.past_targets[0, -1], panel.targets["log_rv_gk"][0, 6])
    assert np.array_equal(
        post_win.target_hours,
        np.array(
            ["2026-09-01T00:00:00", "2026-09-01T01:00:00", "2026-09-01T02:00:00"],
            dtype="datetime64[s]",
        ),
    )

    # 3. Mid-hour origin (00:30Z): 00:00Z bar closes at 01:00Z > 00:30Z, so 00:00Z is STILL excluded
    mid_win = extract_window(
        panel,
        origin_ts=datetime(2026, 9, 1, 0, 30, tzinfo=UTC),
        target="log_rv_gk",
        context_len=4,
        horizon=1,
        calendar=empty_cal,
        encoder=encoder,
    )
    assert np.array_equal(mid_win.past_targets, panel.targets["log_rv_gk"][:, 2:6])

    # 4. live_mode=True tags LIVE_PREREGISTERED; naive origin_ts raises ValueError
    live_win = extract_window(
        panel,
        origin_ts=post_origin,
        target="log_rv_gk",
        context_len=4,
        horizon=2,
        calendar=empty_cal,
        encoder=encoder,
        live_mode=True,
    )
    assert live_win.leakage_regime == "LIVE_PREREGISTERED"

    with pytest.raises(ValueError, match="timezone-aware"):
        extract_window(
            panel,
            origin_ts=datetime(2026, 9, 1, 0, 0),
            target="log_rv_gk",
            context_len=4,
            horizon=2,
            calendar=empty_cal,
            encoder=encoder,
        )


def test_binary_spike_encoder_dst_and_known_before_guard() -> None:
    """Seam S2: verify BinarySpikeEncoder across EDT/EST DST, known_before_utc, and variate cap."""
    cal = load_calendar(CALENDAR_PATH, tier="tier1_core")
    encoder = BinarySpikeEncoder()
    assert isinstance(encoder, CovariateEncoder)
    assert encoder.name == "binary_spike"

    probe_ts = np.array(
        [
            "2026-10-28T17:00:00",  # 0: FOMC EDT - 1h
            "2026-10-28T18:00:00",  # 1: FOMC EDT shock_hour (14:00 EDT = 18:00Z)
            "2026-10-28T19:00:00",  # 2: FOMC EDT + 1h
            "2026-12-04T12:00:00",  # 3: NFP EST - 1h
            "2026-12-04T13:00:00",  # 4: NFP EST shock_hour (08:30 EST = 13:30Z -> 13:00Z)
            "2026-12-04T14:00:00",  # 5: NFP EST + 1h
            "2026-12-09T18:00:00",  # 6: FOMC EST - 1h
            "2026-12-09T19:00:00",  # 7: FOMC EST shock_hour (14:00 EST = 19:00Z)
            "2026-12-09T20:00:00",  # 8: FOMC EST + 1h
        ],
        dtype="datetime64[s]",
    )

    origin_all_known = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    encoded = encoder.encode(probe_ts, origin_ts=origin_all_known, calendar=cal)
    assert isinstance(encoded, EncodedCovariates)
    assert encoded.values.dtype == np.float32
    assert encoded.values.shape == (len(probe_ts), 7)  # 2 HoD + 5 tier1_core families
    assert encoded.channel_names[:2] == ("hod_sin", "hod_cos")
    assert len(encoded.channel_names) == 7

    fomc_col = next(i for i, name in enumerate(encoded.channel_names) if name.endswith("FOMC"))
    nfp_col = next(i for i, name in enumerate(encoded.channel_names) if name.endswith("NFP"))

    # Exact EDT (18:00Z) and EST (19:00Z) FOMC spikes, zero on +/-1h neighbors
    assert np.array_equal(
        encoded.values[:, fomc_col],
        np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32),
    )
    # Exact EST (13:00Z) NFP spike, zero on +/-1h neighbors
    assert np.array_equal(
        encoded.values[:, nfp_col],
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    # Independent HoD Fourier literals: 18:00Z -> (-1, 0), 12:00Z -> (0, -1)
    assert np.allclose(encoded.values[1, :2], [-1.0, 0.0], atol=1e-6)
    assert np.allclose(encoded.values[3, :2], [0.0, -1.0], atol=1e-6)

    # Prefix Invariance: encoding prefix equals slicing full encoding
    prefix_encoded = encoder.encode(probe_ts[:5], origin_ts=origin_all_known, calendar=cal)
    assert np.array_equal(prefix_encoded.values, encoded.values[:5])

    # known_before_utc guard: 2026-12-09_FOMC known_before_utc == 2026-11-09T19:00:00Z
    dec_fomc = next(ev for ev in cal.events if ev.event_id == "2026-12-09_FOMC")
    just_before = encoder.encode(
        probe_ts,
        origin_ts=dec_fomc.known_before_utc - timedelta(seconds=1),
        calendar=cal,
    )
    exactly_at = encoder.encode(
        probe_ts,
        origin_ts=dec_fomc.known_before_utc,
        calendar=cal,
    )
    # Channel schema remains stable (C=7), Oct FOMC stays 1.0, Dec FOMC masked until known_before
    assert just_before.channel_names == encoded.channel_names
    assert just_before.values[1, fomc_col] == 1.0
    assert just_before.values[7, fomc_col] == 0.0
    assert exactly_at.values[7, fomc_col] == 1.0

    # End-to-end h=2 live-lock future_covariates on Dec 4 NFP (origin=12:00Z, shock=13:00Z)
    valid_bar = (100.0, 102.0, 99.0, 101.0, 10_000.0)
    dec4_ts = [f"2026-12-04T{h:02d}:00:00Z" for h in range(8, 15)]
    dec4_panel = build_panel(
        PanelSpec(
            panel_id="crypto_nfp_probe",
            schedule="CRYPTO_24x7",
            symbols=("BTCUSDT",),
            negative_controls={},
        ),
        feed=InMemoryFeed({"BTCUSDT": _make_ohlcv_frame(dec4_ts, [valid_bar] * len(dec4_ts))}),
        start_utc=datetime(2026, 12, 4, 8, 0, tzinfo=UTC),
        end_utc=datetime(2026, 12, 4, 15, 0, tzinfo=UTC),
    )
    nfp_win = extract_window(
        dec4_panel,
        origin_ts=datetime(2026, 12, 4, 12, 0, tzinfo=UTC),
        target="log_rv_gk",
        context_len=4,
        horizon=2,
        calendar=cal,
        encoder=encoder,
        live_mode=True,
    )
    assert nfp_win.past_covariates.shape == (7, 4)
    assert nfp_win.future_covariates.shape == (7, 2)
    assert nfp_win.future_covariates[nfp_col, 0] == 0.0  # h=1 -> 12:00Z
    assert nfp_win.future_covariates[nfp_col, 1] == 1.0  # h=2 -> 13:00Z (NFP shock_hour)

    # VariateLimitError exact boundary: 25 symbols + 7 covariates = 32 (OK), 26 + 7 = 33 (REJECT)
    def _build_crypto_n_symbols(count: int) -> Any:
        syms = tuple(f"SYM{i:02d}USDT" for i in range(count))
        frames = {
            sym: _make_ohlcv_frame(
                ["2026-12-04T10:00:00Z", "2026-12-04T11:00:00Z"],
                [valid_bar, valid_bar],
            )
            for sym in syms
        }
        return build_panel(
            PanelSpec(
                panel_id=f"crypto_{count}",
                schedule="CRYPTO_24x7",
                symbols=syms,
                negative_controls={},
            ),
            feed=InMemoryFeed(frames),
            start_utc=datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
            end_utc=datetime(2026, 12, 4, 12, 0, tzinfo=UTC),
        )

    panel_32 = _build_crypto_n_symbols(25)
    win_32 = extract_window(
        panel_32,
        origin_ts=datetime(2026, 12, 4, 12, 0, tzinfo=UTC),
        target="log_rv_gk",
        context_len=2,
        horizon=1,
        calendar=cal,
        encoder=encoder,
    )
    assert len(win_32.symbols) + len(win_32.covariate_names) == 32

    panel_33 = _build_crypto_n_symbols(26)
    with pytest.raises(VariateLimitError):
        extract_window(
            panel_33,
            origin_ts=datetime(2026, 12, 4, 12, 0, tzinfo=UTC),
            target="log_rv_gk",
            context_len=2,
            horizon=1,
            calendar=cal,
            encoder=encoder,
        )


def test_extract_window_ffill_policy_underfill_and_expanding_mode() -> None:
    """Seam S2: verify <=24 causal ffill (including leading seed), >24 error, underfill & None."""
    start_utc = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    n_bars = 40
    timestamps = [
        (start_utc + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(n_bars)
    ]

    def _build_gap_panel(zero_vol_start: int, zero_vol_len: int) -> Any:
        btc_rows: list[tuple[float, float, float, float, float]] = []
        eth_rows: list[tuple[float, float, float, float, float]] = []
        for i in range(n_bars):
            spread = 1.0 + 0.05 * (i % 7)
            vol = 0.0 if (zero_vol_start <= i < zero_vol_start + zero_vol_len) else 10_000.0
            btc_rows.append((100.0, 100.0 + spread, 100.0 - spread, 100.0, vol))
            # Simulate a real 4% futures roll-gap (> 2.5%) on ETHUSDT starting at bar 15
            if i == 15:
                eth_rows.append((104.0, 109.0, 103.0, 104.0, 20_000.0))
            elif i > 15:
                eth_rows.append((104.0, 105.0 + 0.02 * i, 103.0 - 0.02 * i, 104.0, 20_000.0))
            else:
                eth_rows.append((100.0, 101.0 + 0.02 * i, 99.0 - 0.02 * i, 100.0, 20_000.0))

        return build_panel(
            CRYPTO_PANEL_SPEC,
            feed=InMemoryFeed(
                {
                    "BTCUSDT": _make_ohlcv_frame(timestamps, btc_rows),
                    "ETHUSDT": _make_ohlcv_frame(timestamps, eth_rows),
                }
            ),
            start_utc=start_utc,
            end_utc=start_utc + timedelta(hours=n_bars),
        )

    cal = MacroCalendar(events=(), schema_version="1.0.0")
    encoder = HoDFourierEncoder()

    # 1. Exact 24 consecutive ZERO_VOLUME bars (bars 4..27) starting at window index 0
    #    origin_ts = bar 34 -> settled bars 0..33; context_len = 30 -> window bars 4..33.
    #    Window indices 0..23 on BTCUSDT are ZERO_VOLUME and must seed from panel bar 3!
    panel_24 = _build_gap_panel(zero_vol_start=4, zero_vol_len=24)
    origin_34 = start_utc + timedelta(hours=34)
    seed_ilar = float(panel_24.targets["ilar_gk"][0, 3])
    assert math.isfinite(seed_ilar)
    assert np.all(np.isnan(panel_24.targets["ilar_gk"][0, 4:28]))

    win_ilar = extract_window(
        panel_24,
        origin_ts=origin_34,
        target="ilar_gk",
        context_len=30,
        horizon=2,
        calendar=cal,
        encoder=encoder,
        max_ffill_bars=24,
    )
    assert np.all(np.isfinite(win_ilar.past_targets))
    # Leading 24 masked bars filled causally from earlier panel bar 3
    assert np.allclose(win_ilar.past_targets[0, :24], seed_ilar, atol=1e-12)
    # Bar 28 (window index 24) resumes its true realized value
    assert np.isclose(win_ilar.past_targets[0, 24], panel_24.targets["ilar_gk"][0, 28], atol=1e-12)
    # Raw past_hygiene preserves ZERO_VOLUME bits and source panel stays unmutated
    assert np.all(win_ilar.past_hygiene[0, :24] == HygieneFlag.ZERO_VOLUME)
    assert np.all(np.isnan(panel_24.targets["ilar_gk"][0, 4:28]))
    # ETHUSDT ROLL_GAP at panel bar 15 (window index 11) is causally forward-filled from bar 14
    assert bool(win_ilar.past_hygiene[1, 11] & HygieneFlag.ROLL_GAP)
    assert np.isclose(
        win_ilar.past_targets[1, 11],
        panel_24.targets["ilar_gk"][1, 14],
        atol=1e-12,
    )
    assert not np.isclose(
        win_ilar.past_targets[1, 11],
        panel_24.targets["ilar_gk"][1, 15],
        atol=1e-6,
    )

    # 2. 25 consecutive ZERO_VOLUME bars (bars 4..28) raises InsufficientValidHistoryError for ilar
    panel_25 = _build_gap_panel(zero_vol_start=4, zero_vol_len=25)
    # 2a. All 25 leading masked bars inside window
    with pytest.raises(InsufficientValidHistoryError):
        extract_window(
            panel_25,
            origin_ts=origin_34,
            target="ilar_gk",
            context_len=30,
            horizon=2,
            calendar=cal,
            encoder=encoder,
            max_ffill_bars=24,
        )
    # 2b. 25 consecutive masked bars strictly inside window (context_len=34 starts at bar 0)
    with pytest.raises(InsufficientValidHistoryError):
        extract_window(
            panel_25,
            origin_ts=origin_34,
            target="ilar_gk",
            context_len=34,
            horizon=2,
            calendar=cal,
            encoder=encoder,
            max_ffill_bars=24,
        )
    # 2c. 25 consecutive masked bars straddling start_idx (5 pre-window + 20 leading in-window)
    with pytest.raises(InsufficientValidHistoryError):
        extract_window(
            panel_25,
            origin_ts=origin_34,
            target="ilar_gk",
            context_len=25,
            horizon=2,
            calendar=cal,
            encoder=encoder,
            max_ffill_bars=24,
        )
    # 2d. Same 25 ZERO_VOLUME bars DO NOT invalidate log_rv_gk (only ROLL_GAP on ETH is filled)
    win_rv = extract_window(
        panel_25,
        origin_ts=origin_34,
        target="log_rv_gk",
        context_len=30,
        horizon=2,
        calendar=cal,
        encoder=encoder,
        max_ffill_bars=24,
    )
    assert np.allclose(win_rv.past_targets[0], panel_25.targets["log_rv_gk"][0, 4:34], atol=1e-12)
    assert np.isclose(
        win_rv.past_targets[1, 11],
        panel_25.targets["log_rv_gk"][1, 14],
        atol=1e-12,
    )

    # 3. Leading masked bar with no prior valid bar in panel -> InsufficientValidHistoryError
    panel_no_seed = _build_gap_panel(zero_vol_start=0, zero_vol_len=3)
    with pytest.raises(InsufficientValidHistoryError):
        extract_window(
            panel_no_seed,
            origin_ts=origin_34,
            target="ilar_gk",
            context_len=None,
            horizon=2,
            calendar=cal,
            encoder=encoder,
        )

    # 4. underfill_policy="strict" vs "truncate_and_record" (only 34 settled bars < 100 requested)
    with pytest.raises(UnderfilledContextError):
        extract_window(
            panel_24,
            origin_ts=origin_34,
            target="ilar_gk",
            context_len=100,
            horizon=2,
            calendar=cal,
            encoder=encoder,
            underfill_policy="strict",
        )

    trunc_win = extract_window(
        panel_24,
        origin_ts=origin_34,
        target="ilar_gk",
        context_len=100,
        horizon=2,
        calendar=cal,
        encoder=encoder,
        underfill_policy="truncate_and_record",
    )
    assert trunc_win.requested_context_len == 100
    assert trunc_win.actual_context_len == 34
    assert trunc_win.underfilled is True
    assert trunc_win.past_targets.shape == (2, 34)
    assert trunc_win.past_covariates.shape == (2, 34)
    assert np.all(np.isfinite(trunc_win.past_targets))

    # 5. Expanding mode (context_len=None) returns all settled history < origin_ts
    exp_win = extract_window(
        panel_24,
        origin_ts=origin_34,
        target="ilar_gk",
        context_len=None,
        horizon=2,
        calendar=cal,
        encoder=encoder,
    )
    assert exp_win.requested_context_len is None
    assert exp_win.actual_context_len == 34
    assert exp_win.underfilled is False
    assert exp_win.past_targets.shape == (2, 34)
    assert exp_win.past_hygiene.shape == (2, 34)
    assert np.all(np.isfinite(exp_win.past_targets))


def test_binary_spike_encoder_explicit_families_and_validation() -> None:
    """Verify explicit families subset ordering and invalid/duplicate family rejection."""
    cal_full = load_calendar(CALENDAR_PATH, tier="full_12")
    subset_encoder = BinarySpikeEncoder(families=("NFP", "FOMC"))
    assert subset_encoder.name == "binary_spike"

    probe_ts = np.array(
        [
            "2026-12-04T13:00:00",  # NFP shock_hour
            "2026-12-09T19:00:00",  # FOMC shock_hour
            "2026-12-10T13:00:00",  # CPI shock_hour (excluded from subset)
        ],
        dtype="datetime64[s]",
    )
    encoded = subset_encoder.encode(
        probe_ts,
        origin_ts=datetime(2026, 12, 1, 0, 0, tzinfo=UTC),
        calendar=cal_full,
    )
    assert encoded.channel_names == ("hod_sin", "hod_cos", "spike_NFP", "spike_FOMC")
    assert encoded.values.shape == (3, 4)
    assert np.array_equal(encoded.values[:, 2], np.array([1.0, 0.0, 0.0], dtype=np.float32))
    assert np.array_equal(encoded.values[:, 3], np.array([0.0, 1.0, 0.0], dtype=np.float32))

    with pytest.raises(ValueError, match="Unknown event families"):
        BinarySpikeEncoder(families=("FOMC", "BOJ"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicates"):
        BinarySpikeEncoder(families=("FOMC", "FOMC"))


def test_signed_ramp_exact_values_prefix_invariance_and_variate_cap() -> None:
    """Seam S2: verify full_12 calendar, SignedRampEncoder math, prefix invariance & variate cap."""
    # --- Part 1: Verified full_12 calendar preserves exact 294 tier1_core events & excludes BOJ ---
    cal_t1 = load_calendar(CALENDAR_PATH, tier="tier1_core")
    cal_full = load_calendar(CALENDAR_PATH, tier="full_12")
    assert len(cal_t1.events) == 294
    assert {ev.event_family for ev in cal_t1.events} == {
        "FOMC",
        "CPI",
        "NFP",
        "EIA_OIL",
        "EIA_GAS",
    }

    expected_full_12 = {
        "FOMC",
        "CPI",
        "NFP",
        "EIA_OIL",
        "EIA_GAS",
        "PCE",
        "PPI",
        "ISM_MFG",
        "RETAIL_SALES",
        "ECB",
        "BOE",
        "UST_AUCTION",
    }
    assert {ev.event_family for ev in cal_full.events} == expected_full_12
    assert all(ev.event_family != "BOJ" for ev in cal_full.events)
    assert len(cal_full.events) > len(cal_t1.events)

    by_id = {ev.event_id: ev for ev in cal_full.events}
    # Verify official DST and post-shutdown schedule anchors across all 7 added families
    assert by_id["2026-09-10_ECB"].scheduled_utc == datetime(2026, 9, 10, 12, 15, tzinfo=UTC)
    assert by_id["2026-09-10_ECB"].shock_hour == datetime(2026, 9, 10, 12, 0, tzinfo=UTC)
    assert by_id["2026-10-29_ECB"].scheduled_utc == datetime(2026, 10, 29, 13, 15, tzinfo=UTC)
    assert by_id["2026-10-29_ECB"].shock_hour == datetime(2026, 10, 29, 13, 0, tzinfo=UTC)
    assert by_id["2026-09-17_BOE"].scheduled_utc == datetime(2026, 9, 17, 11, 0, tzinfo=UTC)
    assert by_id["2026-11-05_BOE"].scheduled_utc == datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
    assert by_id["2026-01-22_PCE"].scheduled_utc == datetime(2026, 1, 22, 15, 0, tzinfo=UTC)
    assert by_id["2026-12-23_PCE"].scheduled_utc == datetime(2026, 12, 23, 13, 30, tzinfo=UTC)
    assert by_id["2025-05-15_PPI"].scheduled_utc == datetime(2025, 5, 15, 12, 30, tzinfo=UTC)
    assert by_id["2026-12-15_PPI"].scheduled_utc == datetime(2026, 12, 15, 13, 30, tzinfo=UTC)
    assert by_id["2026-01-05_ISM_MFG"].scheduled_utc == datetime(2026, 1, 5, 15, 0, tzinfo=UTC)
    assert by_id["2026-12-01_ISM_MFG"].scheduled_utc == datetime(2026, 12, 1, 15, 0, tzinfo=UTC)
    assert by_id["2026-08-14_RETAIL_SALES"].scheduled_utc == datetime(
        2026, 8, 14, 12, 30, tzinfo=UTC
    )
    assert by_id["2026-12-16_RETAIL_SALES"].scheduled_utc == datetime(
        2026, 12, 16, 13, 30, tzinfo=UTC
    )
    ust_10y = by_id["2026-12-08_UST_AUCTION_10Y"]
    ust_30y = by_id["2026-12-10_UST_AUCTION_30Y"]
    assert ust_10y.scheduled_utc == datetime(2026, 12, 8, 18, 0, tzinfo=UTC)
    assert ust_10y.known_before_utc == ust_10y.scheduled_utc - timedelta(days=7)
    assert ust_30y.scheduled_utc == datetime(2026, 12, 10, 18, 0, tzinfo=UTC)
    assert ust_30y.known_before_utc == ust_30y.scheduled_utc - timedelta(days=7)
    assert by_id["2026-12-17_ECB"].known_before_utc == by_id[
        "2026-12-17_ECB"
    ].scheduled_utc - timedelta(days=30)

    # --- Part 2: SignedRampEncoder protocol, validation, and cell_id-safe name ---
    encoder = SignedRampEncoder()
    assert isinstance(encoder, CovariateEncoder)
    assert encoder.name == "signed_ramp"
    custom_encoder = SignedRampEncoder(tau_hours=12.0, radius_hours=24.0)
    assert custom_encoder.name != encoder.name
    assert "12" in custom_encoder.name and "24" in custom_encoder.name

    with pytest.raises(ValueError, match="tau_hours"):
        SignedRampEncoder(tau_hours=0.0)
    with pytest.raises(ValueError, match="radius_hours"):
        SignedRampEncoder(radius_hours=-1.0)
    with pytest.raises(ValueError, match="Unknown event families"):
        SignedRampEncoder(families=("BOJ",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicates"):
        SignedRampEncoder(families=("CPI", "CPI"))

    # --- Part 3: Exact piecewise formula literals & equidistant upcoming tie-break ---
    dec_fomc = by_id["2026-12-09_FOMC"]  # shock_hour = 2026-12-09T19:00:00Z
    fomc_single = MacroCalendar(events=(dec_fomc,), schema_version="1.0.0")
    t_star = dec_fomc.shock_hour
    offsets_h = (-49, -48, -6, 0, 6, 48, 49)
    probe_grid = np.array(
        [
            np.datetime64(int((t_star + timedelta(hours=dt)).timestamp()), "s")
            for dt in offsets_h
        ],
        dtype="datetime64[s]",
    )

    origin_known = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    encoded = encoder.encode(probe_grid, origin_ts=origin_known, calendar=fomc_single)
    assert isinstance(encoded, EncodedCovariates)
    assert encoded.values.dtype == np.float32
    assert encoded.channel_names == ("hod_sin", "hod_cos", "ramp_FOMC")
    assert encoded.values.shape == (len(offsets_h), 3)

    ramp_col = encoded.values[:, 2]
    assert math.isclose(float(ramp_col[0]), 0.0, abs_tol=1e-7)  # dt = -49h
    assert math.isclose(float(ramp_col[1]), -0.00033546, abs_tol=1e-6)  # dt = -48h (-e^-8)
    assert math.isclose(float(ramp_col[2]), -0.36787944, abs_tol=1e-6)  # dt = -6h (-e^-1)
    assert math.isclose(float(ramp_col[3]), 1.0, abs_tol=1e-7)  # dt = 0h
    assert math.isclose(float(ramp_col[4]), 0.36787944, abs_tol=1e-6)  # dt = +6h (+e^-1)
    assert math.isclose(float(ramp_col[5]), 0.00033546, abs_tol=1e-6)  # dt = +48h (+e^-8)
    assert math.isclose(float(ramp_col[6]), 0.0, abs_tol=1e-7)  # dt = +49h

    # Prefix Invariance: encode(grid[:k], origin_ts=o) == encode(grid, origin_ts=o)[:k]
    for k in (0, 1, 3, 5, len(probe_grid)):
        prefix_enc = encoder.encode(probe_grid[:k], origin_ts=origin_known, calendar=fomc_single)
        assert prefix_enc.channel_names == encoded.channel_names
        assert np.array_equal(prefix_enc.values, encoded.values[:k])

    # known_before_utc guard: masked 1s before known_before_utc, visible at exact boundary
    before_known = encoder.encode(
        probe_grid,
        origin_ts=dec_fomc.known_before_utc - timedelta(seconds=1),
        calendar=fomc_single,
    )
    assert before_known.channel_names == encoded.channel_names
    assert np.array_equal(before_known.values[:, 2], np.zeros(len(probe_grid), dtype=np.float32))
    at_known = encoder.encode(
        probe_grid,
        origin_ts=dec_fomc.known_before_utc,
        calendar=fomc_single,
    )
    assert np.array_equal(at_known.values, encoded.values)

    # Equidistant tie-break: two events 12h apart -> midpoint picks upcoming event (dt = -6h)
    t_ev1 = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    t_ev2 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    tie_cal = MacroCalendar(
        events=(
            MacroEvent("ev1", "FOMC", t_ev1, t_ev1, t_ev1 - timedelta(days=30), "test"),
            MacroEvent("ev2", "FOMC", t_ev2, t_ev2, t_ev2 - timedelta(days=30), "test"),
        ),
        schema_version="1.0.0",
    )
    mid_ts = np.array(["2026-12-01T06:00:00"], dtype="datetime64[s]")
    mid_enc = encoder.encode(mid_ts, origin_ts=t_ev1, calendar=tie_cal)
    assert math.isclose(float(mid_enc.values[0, 2]), -0.36787944, abs_tol=1e-6)

    # --- Part 4: full_12 on 8 CME assets stays strictly at 22 <= 32 variates ---
    valid_bar = (100.0, 102.0, 99.0, 101.0, 10_000.0)
    cme_ts = [f"2026-12-09T{h:02d}:00:00Z" for h in range(10, 21)]
    cme_panel = build_panel(
        CME_PANEL_SPEC,
        feed=InMemoryFeed(
            {
                sym: _make_ohlcv_frame(cme_ts, [valid_bar] * len(cme_ts))
                for sym in CME_PANEL_SPEC.symbols
            }
        ),
        start_utc=datetime(2026, 12, 9, 10, 0, tzinfo=UTC),
        end_utc=datetime(2026, 12, 9, 21, 0, tzinfo=UTC),
    )
    win_full_12 = extract_window(
        cme_panel,
        origin_ts=datetime(2026, 12, 9, 18, 0, tzinfo=UTC),
        target="log_rv_gk",
        context_len=6,
        horizon=2,
        calendar=cal_full,
        encoder=encoder,
        live_mode=True,
    )
    assert len(win_full_12.symbols) == 8
    assert len(win_full_12.covariate_names) == 14  # 2 HoD + 12 full_12 ramp channels
    assert len(win_full_12.symbols) + len(win_full_12.covariate_names) == 22 <= 32
    assert win_full_12.past_covariates.shape == (14, 6)
    assert win_full_12.future_covariates.shape == (14, 2)
    fomc_ch = win_full_12.covariate_names.index("ramp_FOMC")
    # origin=18:00Z -> h=1 is 18:00Z (dt=-1h -> -exp(-1/6)), h=2 is 19:00Z (dt=0 -> 1.0)
    assert math.isclose(float(win_full_12.future_covariates[fomc_ch, 0]), -0.84648172, abs_tol=1e-6)
    assert math.isclose(float(win_full_12.future_covariates[fomc_ch, 1]), 1.0, abs_tol=1e-7)


def test_build_panel_crypto_handles_microsecond_wall_clock_bounds() -> None:
    """Microsecond bounds and sub-second bar timestamps must not fail pandas unit cast."""
    bar = (100.0, 102.0, 99.0, 101.0, 10_000.0)
    raw_ts = [
        "2026-11-29T01:00:00.250000Z",
        "2026-11-29T02:00:00.500000Z",
        "2026-11-29T03:00:00.000000Z",
    ]
    feed = InMemoryFeed(
        {
            "BTCUSDT": _make_ohlcv_frame(raw_ts, [bar, bar, bar]),
            "ETHUSDT": _make_ohlcv_frame(raw_ts, [bar, bar, bar]),
        }
    )
    panel = build_panel(
        CRYPTO_PANEL_SPEC,
        feed=feed,
        start_utc=datetime(2026, 11, 29, 0, 55, 12, 123456, tzinfo=UTC),
        end_utc=datetime(2026, 11, 29, 3, 55, 12, 654321, tzinfo=UTC),
    )
    expected = np.array(
        ["2026-11-29T01:00:00", "2026-11-29T02:00:00", "2026-11-29T03:00:00"],
        dtype="datetime64[s]",
    )
    assert np.array_equal(panel.timestamps_utc, expected)
    assert np.all(panel.hygiene == 0)



