"""Intra-bar Volatility (Garman-Klass, Parkinson) and Illiquidity-at-Risk (ILaR) targets."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from macroshock.market_panel._hygiene import HygieneFlag

TargetKind = Literal["log_rv_gk", "log_rv_parkinson", "ilar_gk", "ilar_parkinson"]

RV_EPS: float = 1e-11
_PARKINSON_DENOM: float = 4.0 * math.log(2.0)
_GK_CO_COEFF: float = 2.0 * math.log(2.0) - 1.0


def compute_targets(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    hygiene: np.ndarray,
    *,
    eps: float = RV_EPS,
) -> dict[TargetKind, np.ndarray]:
    """Compute exact intra-bar RV and ILaR targets with eps clamping."""
    rv_valid = (hygiene & np.uint16(HygieneFlag.MISSING | HygieneFlag.BAD_OHLC)) == 0
    ilar_valid = (
        rv_valid
        & ((hygiene & np.uint16(HygieneFlag.ZERO_VOLUME)) == 0)
        & np.isfinite(volume)
        & (volume > 0.0)
        & np.isfinite(close)
        & (close > 0.0)
    )

    safe_o = np.where(rv_valid, open_, 1.0)
    safe_h = np.where(rv_valid, high, 1.0)
    safe_l = np.where(rv_valid, low, 1.0)
    safe_c = np.where(rv_valid, close, 1.0)

    log_hl = np.log(safe_h / safe_l)
    log_co = np.log(safe_c / safe_o)

    rv_gk = np.maximum(0.5 * (log_hl**2) - _GK_CO_COEFF * (log_co**2), eps)
    rv_parkinson = np.maximum((log_hl**2) / _PARKINSON_DENOM, eps)

    log_rv_gk_raw = np.log(rv_gk)
    log_rv_p_raw = np.log(rv_parkinson)

    log_rv_gk = np.where(rv_valid, log_rv_gk_raw, np.nan)
    log_rv_parkinson = np.where(rv_valid, log_rv_p_raw, np.nan)

    safe_dollar_vol = np.where(ilar_valid, volume * close, 1.0)
    half_log_dollar_vol = 0.5 * np.log(safe_dollar_vol)

    ilar_gk = np.where(ilar_valid, 0.5 * log_rv_gk_raw - half_log_dollar_vol, np.nan)
    ilar_parkinson = np.where(ilar_valid, 0.5 * log_rv_p_raw - half_log_dollar_vol, np.nan)

    return {
        "log_rv_gk": log_rv_gk,
        "log_rv_parkinson": log_rv_parkinson,
        "ilar_gk": ilar_gk,
        "ilar_parkinson": ilar_parkinson,
    }
