"""Seam S7 opt-in live API and GPU smoke tests (excluded from default offline CI)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from macroshock.market_panel import (
    CME_PANEL_SPEC,
    CRYPTO_PANEL_SPEC,
    BinanceFuturesFeed,
    HygieneFlag,
    YahooCMEFeed,
    build_panel,
)


def _latest_cme_48h_window(now_utc: datetime) -> tuple[datetime, datetime]:
    """Return a live 48h UTC window ending in an active CME trading session."""
    # CME is closed from Friday ~22:00Z until Sunday ~23:00Z.
    if now_utc.weekday() == 5:  # Saturday
        end_utc = (now_utc - timedelta(days=1)).replace(hour=22, minute=0, second=0, microsecond=0)
    elif now_utc.weekday() == 6 and now_utc.hour < 23:  # Sunday before reopen
        end_utc = (now_utc - timedelta(days=2)).replace(hour=22, minute=0, second=0, microsecond=0)
    else:
        end_utc = now_utc.replace(microsecond=0)
    return end_utc - timedelta(hours=48), end_utc


@pytest.mark.live
def test_live_yahoo_cme_48h_contract() -> None:
    """Verify live Yahoo Finance v8 1h contract over 48h on CME_PANEL_SPEC."""
    now_utc = datetime.now(UTC)
    start_utc, end_utc = _latest_cme_48h_window(now_utc)
    feed = YahooCMEFeed()

    panel = build_panel(
        CME_PANEL_SPEC,
        feed=feed,
        start_utc=start_utc,
        end_utc=end_utc,
    )

    assert len(panel.timestamps_utc) > 0
    assert panel.timestamps_utc.dtype == np.dtype("datetime64[s]")
    assert np.all(np.diff(panel.timestamps_utc.astype("int64")) > 0)
    bad_ohlc = int(np.sum((panel.hygiene & np.uint16(HygieneFlag.BAD_OHLC)) != 0))
    assert bad_ohlc == 0


@pytest.mark.live
def test_live_binance_futures_48h_contract() -> None:
    """Verify live Binance USDT-M Futures 1h contract over 48h on CRYPTO_PANEL_SPEC."""
    end_utc = datetime.now(UTC).replace(microsecond=0)
    start_utc = end_utc - timedelta(hours=48)
    feed = BinanceFuturesFeed()

    raw_frames = feed.fetch_ohlcv(CRYPTO_PANEL_SPEC.symbols, start_utc, end_utc)
    for symbol in CRYPTO_PANEL_SPEC.symbols:
        frame = raw_frames[symbol]
        assert len(frame) >= 46
        assert frame.index.tz == UTC
        assert frame.index.is_monotonic_increasing
        assert not frame.index.has_duplicates
        # Every returned bar must already be closed (open + 1h <= now_utc)
        last_close_boundary = frame.index[-1].to_pydatetime() + timedelta(hours=1)
        assert last_close_boundary <= datetime.now(UTC) + timedelta(seconds=5)

    panel = build_panel(
        CRYPTO_PANEL_SPEC,
        feed=feed,
        start_utc=start_utc,
        end_utc=end_utc,
    )

    assert len(panel.timestamps_utc) >= 47
    assert panel.timestamps_utc.dtype == np.dtype("datetime64[s]")
    assert np.all(np.diff(panel.timestamps_utc.astype("int64")) > 0)
    bad_ohlc = int(np.sum((panel.hygiene & np.uint16(HygieneFlag.BAD_OHLC)) != 0))
    assert bad_ohlc == 0
