"""Per-bar OHLCV hygiene bitmask definitions and validation."""

from __future__ import annotations

from enum import IntFlag

import numpy as np

ROLL_GAP_THRESHOLD: float = 0.025


class HygieneFlag(IntFlag):
    """Bitmask recording per-bar data quality conditions for an Hourly Bar."""

    OK = 0
    BAD_OHLC = 1
    ROLL_GAP = 2
    ZERO_VOLUME = 4
    FLAT_BAR = 8
    MISSING = 16


def classify_ohlc_bars(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    present_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify each (asset, bar) cell into (is_missing, is_bad_ohlc, is_valid_ohlc)."""
    is_missing = (~present_mask) | (
        np.isnan(open_) & np.isnan(high) & np.isnan(low) & np.isnan(close)
    )
    ohlc_finite = np.isfinite(open_) & np.isfinite(high) & np.isfinite(low) & np.isfinite(close)
    ohlc_positive = (open_ > 0.0) & (high > 0.0) & (low > 0.0) & (close > 0.0)
    ohlc_ordered = (
        (high >= low)
        & (high >= open_)
        & (high >= close)
        & (low <= open_)
        & (low <= close)
    )
    is_valid_ohlc = (~is_missing) & ohlc_finite & ohlc_positive & ohlc_ordered
    is_bad_ohlc = (~is_missing) & (~is_valid_ohlc)
    return is_missing, is_bad_ohlc, is_valid_ohlc


def compute_hygiene_mask(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    present_mask: np.ndarray,
    *,
    roll_gap_threshold: float = ROLL_GAP_THRESHOLD,
) -> np.ndarray:
    """Compute per-asset, per-bar uint16 HygieneFlag bitmask."""
    is_missing, is_bad_ohlc, is_valid_ohlc = classify_ohlc_bars(
        open_, high, low, close, present_mask
    )

    is_zero_volume = (~is_missing) & ((~np.isfinite(volume)) | (volume <= 0.0))
    is_flat_bar = is_valid_ohlc & (high == low)

    n_assets, n_bars = open_.shape
    is_roll_gap = np.zeros((n_assets, n_bars), dtype=bool)
    for asset_idx in range(n_assets):
        prev_close: float | None = None
        for bar_idx in range(n_bars):
            if not is_valid_ohlc[asset_idx, bar_idx]:
                continue
            bar_open = float(open_[asset_idx, bar_idx])
            if prev_close is not None and abs(bar_open / prev_close - 1.0) > roll_gap_threshold:
                is_roll_gap[asset_idx, bar_idx] = True
            prev_close = float(close[asset_idx, bar_idx])

    flags = np.zeros((n_assets, n_bars), dtype=np.uint16)
    flags[is_missing] |= np.uint16(HygieneFlag.MISSING)
    flags[is_bad_ohlc] |= np.uint16(HygieneFlag.BAD_OHLC)
    flags[is_roll_gap] |= np.uint16(HygieneFlag.ROLL_GAP)
    flags[is_zero_volume] |= np.uint16(HygieneFlag.ZERO_VOLUME)
    flags[is_flat_bar] |= np.uint16(HygieneFlag.FLAT_BAR)
    return flags
