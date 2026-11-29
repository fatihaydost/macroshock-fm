"""Seam S1 tests for macroshock.market_panel (hygiene, schedules, RV/ILaR targets)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from macroshock.market_panel import (
    CME_PANEL_SPEC,
    CRYPTO_PANEL_SPEC,
    HygieneFlag,
    InMemoryFeed,
    MixedScheduleError,
    PanelSpec,
    build_panel,
)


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


