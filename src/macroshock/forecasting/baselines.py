"""Tier-1 FakeForecaster double and expanding causal Corsi Log-HAR baselines (B0/B1)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import datetime

import numpy as np

from macroshock.forecasting._rolling import (
    DEFAULT_QUANTILES,
    ForecastBundle,
    LicenseTag,
    NonFiniteForecastError,
    validate_quantiles,
)
from macroshock.market_panel import CausalWindow, HygieneFlag

ValuesFn = Callable[[CausalWindow, tuple[float, ...]], np.ndarray]

_HAR_LAGS: tuple[int, ...] = (1, 6, 24, 168)
_HOD_CHANNEL_NAMES: frozenset[str] = frozenset({"hod_sin", "hod_cos"})
_RV_INVALID_BITS: np.uint16 = np.uint16(
    HygieneFlag.BAD_OHLC | HygieneFlag.ROLL_GAP | HygieneFlag.MISSING
)
_ILAR_INVALID_BITS: np.uint16 = np.uint16(
    HygieneFlag.BAD_OHLC | HygieneFlag.ROLL_GAP | HygieneFlag.MISSING | HygieneFlag.ZERO_VOLUME
)


class FakeForecaster:
    """Deterministic Tier-1 test double implementing Seam 3 (Forecaster, no fit())."""

    def __init__(
        self,
        *,
        name: str = "fake_forecaster",
        license_tag: LicenseTag = "APACHE_2_0",
        constant_quantiles: Sequence[float] | None = None,
        values_fn: ValuesFn | None = None,
    ) -> None:
        if not name:
            raise ValueError("FakeForecaster.name must be non-empty")
        if constant_quantiles is not None and values_fn is not None:
            raise ValueError("Specify at most one of constant_quantiles or values_fn")
        self._name = name
        self._license_tag: LicenseTag = license_tag
        self._constant_quantiles = (
            None
            if constant_quantiles is None
            else np.asarray(constant_quantiles, dtype=np.float64)
        )
        self._values_fn = values_fn
        self.call_count: int = 0
        self.seen_origins: list[datetime] = []
        self.batch_sizes: list[int] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def license_tag(self) -> LicenseTag:
        return self._license_tag

    def _predict_window(
        self,
        window: CausalWindow,
        quantiles: tuple[float, ...],
    ) -> np.ndarray:
        n_assets = len(window.symbols)
        n_horizon = len(window.target_hours)
        n_quantiles = len(quantiles)

        if self._values_fn is not None:
            raw = np.asarray(self._values_fn(window, quantiles), dtype=np.float64)
            if raw.shape != (n_assets, n_horizon, n_quantiles):
                raise ValueError(
                    f"FakeForecaster values_fn returned shape {raw.shape}, "
                    f"expected {(n_assets, n_horizon, n_quantiles)}"
                )
            return raw

        if self._constant_quantiles is not None:
            if self._constant_quantiles.ndim == 1:
                if len(self._constant_quantiles) != n_quantiles:
                    raise ValueError(
                        f"constant_quantiles length ({len(self._constant_quantiles)}) does not "
                        f"match requested quantiles ({n_quantiles})"
                    )
                return np.broadcast_to(
                    self._constant_quantiles[None, None, :],
                    (n_assets, n_horizon, n_quantiles),
                ).copy()
            if self._constant_quantiles.shape == (n_assets, n_horizon, n_quantiles):
                return self._constant_quantiles.copy()
            raise ValueError(
                f"constant_quantiles shape {self._constant_quantiles.shape} does not match "
                f"expected {(n_assets, n_horizon, n_quantiles)}"
            )

        q_arr = np.asarray(quantiles, dtype=np.float64)
        last_settled = np.asarray(window.past_targets[:, -1], dtype=np.float64)
        h_offsets = np.arange(n_horizon, dtype=np.float64) * 0.05
        return (
            last_settled[:, None, None]
            + h_offsets[None, :, None]
            + (q_arr[None, None, :] - 0.5)
        )

    def forecast_batch(
        self,
        windows: Sequence[CausalWindow],
        *,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> list[ForecastBundle]:
        canonical_q = validate_quantiles(quantiles)
        self.call_count += 1
        self.batch_sizes.append(len(windows))

        bundles: list[ForecastBundle] = []
        for win in windows:
            self.seen_origins.append(win.origin_ts)
            values = self._predict_window(win, canonical_q)
            bundles.append(
                ForecastBundle(
                    panel_id=win.panel_id,
                    origin_ts=win.origin_ts,
                    target_hours=win.target_hours.copy(),
                    symbols=win.symbols,
                    target_kind=win.target_kind,
                    quantiles=canonical_q,
                    values=values,
                    forecaster_name=self._name,
                    license_tag=self._license_tag,
                    leakage_regime=win.leakage_regime,
                    crossing_fixed_count=0,
                    underfilled=win.underfilled,
                    actual_context_len=win.actual_context_len,
                )
            )
        return bundles


def _fit_centered_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, float]:
    """Fit exact L2-penalized linear regression with an unpenalized intercept."""
    x_mean = x_train.mean(axis=0)
    y_mean = float(y_train.mean())
    x_centered = x_train - x_mean
    y_centered = y_train - y_mean

    n_features = x_train.shape[1]
    gram = x_centered.T @ x_centered
    gram.flat[:: n_features + 1] += alpha
    rhs = x_centered.T @ y_centered

    try:
        coef = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coef, *_ = np.linalg.lstsq(gram, rhs, rcond=None)

    intercept = y_mean - float(x_mean @ coef)
    return coef, intercept


def _build_har_matrix(
    y: np.ndarray,
    cumsum_y: np.ndarray,
    t_indices: np.ndarray,
    lags: tuple[int, ...],
) -> np.ndarray:
    """Compute causal Corsi HAR rolling means at origin indices t_indices (using only < t)."""
    out = np.empty((len(t_indices), len(lags)), dtype=np.float64)
    for col_idx, lag in enumerate(lags):
        if lag == 1:
            out[:, col_idx] = y[t_indices - 1]
        else:
            out[:, col_idx] = (cumsum_y[t_indices] - cumsum_y[t_indices - lag]) / float(lag)
    return out


class LogHARHoDForecaster:
    """Expanding per-asset direct Corsi Log-HAR (1/6/24/168) + HoD (+ Calendar) Ridge baseline.

    Conforms to ADR-0003 (no public fit()): fits strictly causally inside forecast_batch() using
    only CausalWindow.past_targets / past_covariates and emits empirical causal training-residual
    quantiles for each requested horizon step h = 1..H.
    """

    def __init__(
        self,
        use_calendar: bool = True,
        alpha: float = 1.0,
        *,
        name: str | None = None,
    ) -> None:
        if not isinstance(use_calendar, bool):
            raise ValueError(f"use_calendar must be a bool, got {use_calendar!r}")
        if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
            raise ValueError(f"alpha must be finite and > 0, got {alpha!r}")
        self._use_calendar = use_calendar
        self._alpha = float(alpha)
        if name is not None:
            self._name = name
        else:
            base_name = "log_har_hod_cal" if use_calendar else "log_har_hod"
            self._name = base_name if self._alpha == 1.0 else f"{base_name}_a{self._alpha:g}"
        if not self._name:
            raise ValueError("LogHARHoDForecaster.name must be non-empty")

    @property
    def name(self) -> str:
        return self._name

    @property
    def license_tag(self) -> LicenseTag:
        return "APACHE_2_0"

    @property
    def use_calendar(self) -> bool:
        return self._use_calendar

    @property
    def alpha(self) -> float:
        return self._alpha

    def _select_covariate_indices(self, covariate_names: tuple[str, ...]) -> list[int]:
        if self._use_calendar:
            return list(range(len(covariate_names)))
        return [
            idx for idx, ch_name in enumerate(covariate_names) if ch_name in _HOD_CHANNEL_NAMES
        ]

    def _forecast_asset_horizon(
        self,
        *,
        y: np.ndarray,
        cumsum_y: np.ndarray,
        valid_bar: np.ndarray,
        past_cov: np.ndarray,
        fut_cov_h: np.ndarray,
        horizon_step: int,
        q_arr: np.ndarray,
    ) -> np.ndarray:
        ctx_len = len(y)
        active_lags = tuple(w for w in _HAR_LAGS if ctx_len - horizon_step - w + 1 >= 2)
        if not active_lags:
            pool = y[valid_bar] if bool(np.any(valid_bar)) else y
            return np.asarray(np.quantile(pool, q_arr), dtype=np.float64)

        max_lag = active_lags[-1]
        # Training origins t satisfy t >= max_lag and target index t + h - 1 <= ctx_len - 1 < L.
        t_origins = np.arange(max_lag, ctx_len - horizon_step + 1, dtype=np.int64)
        target_indices = t_origins + (horizon_step - 1)

        valid_targets = valid_bar[target_indices]
        if int(np.sum(valid_targets)) >= 2:
            t_fit = t_origins[valid_targets]
            y_idx = target_indices[valid_targets]
        else:
            t_fit = t_origins
            y_idx = target_indices

        har_train = _build_har_matrix(y, cumsum_y, t_fit, active_lags)
        n_cov = past_cov.shape[0]
        if n_cov > 0:
            cov_train = past_cov[:, y_idx].T
            x_train = np.hstack((har_train, cov_train))
        else:
            x_train = har_train

        y_train = y[y_idx]
        coef, intercept = _fit_centered_ridge(x_train, y_train, self._alpha)
        y_hat_train = x_train @ coef + intercept
        residuals = y_train - y_hat_train

        har_pred = np.array(
            [
                y[ctx_len - 1] if lag == 1 else float(np.mean(y[ctx_len - lag : ctx_len]))
                for lag in active_lags
            ],
            dtype=np.float64,
        )
        x_pred = np.concatenate((har_pred, fut_cov_h)) if n_cov > 0 else har_pred

        point_pred = float(x_pred @ coef + intercept)
        q_preds = point_pred + np.asarray(np.quantile(residuals, q_arr), dtype=np.float64)
        if not bool(np.all(np.isfinite(q_preds))):
            raise NonFiniteForecastError(
                f"LogHARHoDForecaster ({self._name}) produced non-finite quantiles"
            )
        return q_preds

    def forecast_batch(
        self,
        windows: Sequence[CausalWindow],
        *,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> list[ForecastBundle]:
        canonical_q = validate_quantiles(quantiles)
        q_arr = np.asarray(canonical_q, dtype=np.float64)
        bundles: list[ForecastBundle] = []

        for win in windows:
            past_targets = np.asarray(win.past_targets, dtype=np.float64)
            if not bool(np.all(np.isfinite(past_targets))):
                raise NonFiniteForecastError(
                    f"Non-finite past_targets encountered at origin_ts={win.origin_ts.isoformat()}"
                )

            cov_indices = self._select_covariate_indices(win.covariate_names)
            if cov_indices:
                past_cov = np.asarray(win.past_covariates[cov_indices], dtype=np.float64)
                fut_cov = np.asarray(win.future_covariates[cov_indices], dtype=np.float64)
                if not (
                    bool(np.all(np.isfinite(past_cov))) and bool(np.all(np.isfinite(fut_cov)))
                ):
                    raise NonFiniteForecastError(
                        "Non-finite covariates encountered at "
                        f"origin_ts={win.origin_ts.isoformat()}"
                    )
            else:
                past_cov = np.empty((0, win.actual_context_len), dtype=np.float64)
                fut_cov = np.empty((0, len(win.target_hours)), dtype=np.float64)

            n_assets = len(win.symbols)
            n_horizon = len(win.target_hours)
            n_quantiles = len(canonical_q)
            values = np.empty((n_assets, n_horizon, n_quantiles), dtype=np.float64)

            invalid_bits = (
                _ILAR_INVALID_BITS
                if win.target_kind in ("ilar_gk", "ilar_parkinson")
                else _RV_INVALID_BITS
            )

            for asset_idx in range(n_assets):
                y = past_targets[asset_idx]
                cumsum_y = np.empty(len(y) + 1, dtype=np.float64)
                cumsum_y[0] = 0.0
                np.cumsum(y, out=cumsum_y[1:])
                valid_bar = (win.past_hygiene[asset_idx] & invalid_bits) == 0

                for h_idx in range(n_horizon):
                    values[asset_idx, h_idx, :] = self._forecast_asset_horizon(
                        y=y,
                        cumsum_y=cumsum_y,
                        valid_bar=valid_bar,
                        past_cov=past_cov,
                        fut_cov_h=fut_cov[:, h_idx],
                        horizon_step=h_idx + 1,
                        q_arr=q_arr,
                    )

            bundles.append(
                ForecastBundle(
                    panel_id=win.panel_id,
                    origin_ts=win.origin_ts,
                    target_hours=win.target_hours.copy(),
                    symbols=win.symbols,
                    target_kind=win.target_kind,
                    quantiles=canonical_q,
                    values=values,
                    forecaster_name=self._name,
                    license_tag=self.license_tag,
                    leakage_regime=win.leakage_regime,
                    crossing_fixed_count=0,
                    underfilled=win.underfilled,
                    actual_context_len=win.actual_context_len,
                )
            )

        return bundles
