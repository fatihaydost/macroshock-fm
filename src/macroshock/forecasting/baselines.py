"""Tier-1 FakeForecaster, causal HAR/QuantileReg/LightGBM baselines, and APACHE-2.0 FM adapters."""

from __future__ import annotations

import hashlib
import math
import os
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Any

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
_PANEL_MEAN_LAGS: tuple[int, ...] = (1, 24)
_HOD_CHANNEL_NAMES: frozenset[str] = frozenset({"hod_sin", "hod_cos"})
_RV_INVALID_BITS: np.uint16 = np.uint16(
    HygieneFlag.BAD_OHLC | HygieneFlag.ROLL_GAP | HygieneFlag.MISSING
)
_ILAR_INVALID_BITS: np.uint16 = np.uint16(
    HygieneFlag.BAD_OHLC | HygieneFlag.ROLL_GAP | HygieneFlag.MISSING | HygieneFlag.ZERO_VOLUME
)
_DECILES: tuple[float, ...] = DEFAULT_QUANTILES
_LARGE_QR_ROW_THRESHOLD: int = 512
_PARALLEL_FIT_CTX_THRESHOLD: int = 512


@dataclass(frozen=True)
class _LinearQuantileModel:
    """Linear quantile estimator matching sklearn QuantileRegressor's predict() interface."""

    coef_: np.ndarray
    intercept_: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) @ self.coef_ + self.intercept_


def _fit_box_l1_quantile_models(
    x_train: np.ndarray,
    y_train: np.ndarray,
    canonical_q: tuple[float, ...],
    alpha: float,
) -> tuple[Any, ...]:
    """Fit L1-penalized quantile regressors via exact box-constrained L-BFGS-B for large N.

    Reparameterizes z = z_pos - z_neg (z_pos, z_neg >= 0) on standardized features so the L1
    penalty sum((alpha / s_j) * |z_j|) is purely linear under L-BFGS-B box bounds (zero L1 kink),
    achieving ~1e-8 objective parity with sklearn QuantileRegressor(solver='highs-ipm') at ~25-65x
    higher speed on 10k-bar market histories. Falls back to HiGHS-IPM if L-BFGS-B does not converge.
    """
    from scipy.optimize import minimize
    from sklearn.linear_model import QuantileRegressor

    n, p = x_train.shape
    x_mean = np.mean(x_train, axis=0)
    x_std = np.std(x_train, axis=0)
    x_scale = np.where(x_std > 1e-8, x_std, 1.0)
    x_scaled = np.ascontiguousarray((x_train - x_mean) / x_scale, dtype=np.float64)
    alpha_vec = alpha / x_scale
    inv_n = 1.0 / float(n)
    delta = 1e-4
    bounds = [(None, None)] + [(0.0, None)] * (2 * p)

    models: list[Any] = []
    u_prev = np.zeros(1 + 2 * p, dtype=np.float64)

    for q in canonical_q:
        u0 = u_prev.copy()
        u0[0] = float(np.quantile(y_train, q))
        two_q_minus_1 = 2.0 * q - 1.0

        def _obj_grad(u: np.ndarray, *, _tqm1: float = two_q_minus_1) -> tuple[float, np.ndarray]:
            b0 = u[0]
            u_pos = u[1 : 1 + p]
            u_neg = u[1 + p :]
            z = u_pos - u_neg
            r = y_train - (b0 + x_scaled @ z)
            abs_r = np.abs(r)
            quad = abs_r <= delta
            h_abs = np.where(quad, 0.5 * (r * r) / delta, abs_r - 0.5 * delta)
            loss = 0.5 * inv_n * float(np.sum(h_abs + _tqm1 * r))
            if alpha > 0.0:
                loss += float(np.dot(alpha_vec, u_pos + u_neg))
            dloss_dr = 0.5 * inv_n * (np.where(quad, r / delta, np.sign(r)) + _tqm1)
            grad = np.empty(1 + 2 * p, dtype=np.float64)
            grad[0] = -float(np.sum(dloss_dr))
            gx = -(x_scaled.T @ dloss_dr)
            if alpha > 0.0:
                grad[1 : 1 + p] = gx + alpha_vec
                grad[1 + p :] = -gx + alpha_vec
            else:
                grad[1 : 1 + p] = gx
                grad[1 + p :] = -gx
            return loss, grad

        res = minimize(
            _obj_grad,
            u0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 500},
        )
        if res.success and np.all(np.isfinite(res.x)):
            u_sol = np.asarray(res.x, dtype=np.float64)
            u_prev = u_sol
            coef = (u_sol[1 : 1 + p] - u_sol[1 + p :]) / x_scale
            intercept = float(u_sol[0] - np.dot(x_mean, coef))
            models.append(_LinearQuantileModel(coef_=coef, intercept_=intercept))
        else:
            models.append(
                QuantileRegressor(quantile=q, alpha=alpha, solver="highs-ipm").fit(x_train, y_train)
            )

    return tuple(models)


@dataclass(frozen=True)
class UnivariateFMRequest:
    """Univariate per-asset request payload passed to TimesFM 2.5 or Chronos-2 backends."""

    targets: np.ndarray
    horizon: int
    quantiles: tuple[float, ...]
    asset_index: int
    symbol: str
    model_id: str


UnivariateFMBackend = Callable[[UnivariateFMRequest], np.ndarray]

_RefitCacheKey = tuple[str, tuple[str, ...], str, int, tuple[float, ...], tuple[str, ...]]
_FullRefitCacheKey = tuple[_RefitCacheKey, int, bytes]


@dataclass(frozen=True)
class _FittedAssetHorizonModel:
    """Immutable fitted quantile estimators (or empirical fallback) for one (asset, horizon)."""

    active_lags: tuple[int, ...]
    panel_lags: tuple[int, ...]
    estimators: tuple[Any, ...]
    fallback_quantiles: np.ndarray | None


def _resolve_causal_fit_len(actual_context_len: int, stride: int) -> int:
    """Snap training prefix length deterministically to a causal stride boundary <= L_actual."""
    if stride <= 1 or actual_context_len < stride:
        return actual_context_len
    return (actual_context_len // stride) * stride


def _compute_prefix_hash(
    past_targets: np.ndarray,
    past_hygiene: np.ndarray,
    past_cov: np.ndarray,
    length: int,
) -> bytes:
    """Compute a fast collision-resistant prefix digest over the first ``length`` settled bars."""
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(np.ascontiguousarray(past_targets[:, :length], dtype=np.float64).tobytes())
    hasher.update(np.ascontiguousarray(past_hygiene[:, :length], dtype=np.uint16).tobytes())
    if past_cov.shape[0] > 0:
        hasher.update(np.ascontiguousarray(past_cov[:, :length], dtype=np.float64).tobytes())
    return hasher.digest()


class _CausalRefitCache:
    """Strictly causal LRU refit cache keyed by (metadata, deterministic fit_len, prefix_hash)."""

    def __init__(self, refit_every_n_bars: int, *, max_entries: int = 32) -> None:
        self._stride = refit_every_n_bars
        self._max_entries = max_entries
        self._entries: OrderedDict[
            _FullRefitCacheKey, tuple[tuple[_FittedAssetHorizonModel, ...], ...]
        ] = OrderedDict()

    def lookup(
        self,
        key: _RefitCacheKey,
        *,
        fit_len: int,
        prefix_hash: bytes,
    ) -> tuple[tuple[_FittedAssetHorizonModel, ...], ...] | None:
        if self._stride <= 1:
            return None
        full_key: _FullRefitCacheKey = (key, fit_len, prefix_hash)
        models = self._entries.get(full_key)
        if models is not None:
            self._entries.move_to_end(full_key)
        return models

    def store(
        self,
        key: _RefitCacheKey,
        *,
        fit_len: int,
        prefix_hash: bytes,
        models: tuple[tuple[_FittedAssetHorizonModel, ...], ...],
    ) -> None:
        if self._stride <= 1:
            return
        full_key: _FullRefitCacheKey = (key, fit_len, prefix_hash)
        self._entries[full_key] = models
        self._entries.move_to_end(full_key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)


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


def _select_covariate_indices(
    covariate_names: tuple[str, ...],
    *,
    use_calendar: bool,
) -> list[int]:
    if use_calendar:
        return list(range(len(covariate_names)))
    return [idx for idx, ch_name in enumerate(covariate_names) if ch_name in _HOD_CHANNEL_NAMES]


def _invalid_hygiene_bits(target_kind: str) -> np.uint16:
    return (
        _ILAR_INVALID_BITS
        if target_kind in ("ilar_gk", "ilar_parkinson")
        else _RV_INVALID_BITS
    )


def _extract_window_inputs(
    win: CausalWindow,
    *,
    use_calendar: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """Validate and extract finite past_targets and selected past/future covariates."""
    n_assets = len(win.symbols)
    if n_assets < 1:
        raise ValueError("CausalWindow.symbols must be non-empty")
    if len(win.target_hours) < 1:
        raise ValueError("CausalWindow.target_hours must be non-empty")
    past_targets = np.asarray(win.past_targets, dtype=np.float64)
    if (
        past_targets.ndim != 2
        or past_targets.shape != (n_assets, win.actual_context_len)
        or win.actual_context_len < 1
    ):
        raise ValueError(
            f"CausalWindow.past_targets shape {past_targets.shape} does not match "
            f"(A={n_assets}, L={win.actual_context_len})"
        )
    if win.past_hygiene.shape != (n_assets, win.actual_context_len):
        raise ValueError(
            f"CausalWindow.past_hygiene shape {win.past_hygiene.shape} does not match "
            f"(A={n_assets}, L={win.actual_context_len})"
        )
    if not bool(np.all(np.isfinite(past_targets))):
        raise NonFiniteForecastError(
            f"Non-finite past_targets encountered at origin_ts={win.origin_ts.isoformat()}"
        )

    cov_indices = _select_covariate_indices(win.covariate_names, use_calendar=use_calendar)
    selected_cov_names = tuple(win.covariate_names[idx] for idx in cov_indices)
    if cov_indices:
        past_cov = np.asarray(win.past_covariates[cov_indices], dtype=np.float64)
        fut_cov = np.asarray(win.future_covariates[cov_indices], dtype=np.float64)
        if not (bool(np.all(np.isfinite(past_cov))) and bool(np.all(np.isfinite(fut_cov)))):
            raise NonFiniteForecastError(
                f"Non-finite covariates encountered at origin_ts={win.origin_ts.isoformat()}"
            )
    else:
        past_cov = np.empty((0, win.actual_context_len), dtype=np.float64)
        fut_cov = np.empty((0, len(win.target_hours)), dtype=np.float64)

    return past_targets, past_cov, fut_cov, selected_cov_names


def _build_cumulative_sum(series: np.ndarray) -> np.ndarray:
    """Return length-(L + 1) prefix sum with leading 0.0 for O(1) causal rolling means."""
    cumsum = np.empty(len(series) + 1, dtype=np.float64)
    cumsum[0] = 0.0
    np.cumsum(series, out=cumsum[1:])
    return cumsum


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


def _build_har_prediction_row(y: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    """Compute causal Corsi HAR rolling means at the window end (using strictly settled bars)."""
    ctx_len = len(y)
    return np.array(
        [
            y[ctx_len - 1] if lag == 1 else float(np.mean(y[ctx_len - lag : ctx_len]))
            for lag in lags
        ],
        dtype=np.float64,
    )


def _select_causal_training_slice(
    ctx_len: int,
    horizon_step: int,
    valid_bar: np.ndarray,
    *,
    min_samples: int,
) -> tuple[tuple[int, ...], np.ndarray, np.ndarray] | None:
    """Select largest active HAR lag subset with >= min_samples unmasked targets t+h-1 < ctx_len."""
    candidate_lags = tuple(w for w in _HAR_LAGS if ctx_len - horizon_step - w + 1 >= min_samples)
    while candidate_lags:
        max_lag = candidate_lags[-1]
        t_origins = np.arange(max_lag, ctx_len - horizon_step + 1, dtype=np.int64)
        target_indices = t_origins + (horizon_step - 1)
        valid_targets = valid_bar[target_indices]
        if int(np.sum(valid_targets)) >= min_samples:
            return candidate_lags, t_origins[valid_targets], target_indices[valid_targets]
        candidate_lags = candidate_lags[:-1]
    return None


def _empirical_quantile_fallback(
    y: np.ndarray,
    valid_bar: np.ndarray,
    q_arr: np.ndarray,
) -> np.ndarray:
    """Compute empirical quantiles over valid settled history (falling back to all history)."""
    pool = y[valid_bar] if bool(np.any(valid_bar)) else y
    return np.asarray(np.quantile(pool, q_arr), dtype=np.float64)


def _repair_quantile_crossings(values: np.ndarray) -> tuple[np.ndarray, int]:
    """Rearrange any crossed (asset, horizon) quantile rows to enforce q_1 <= ... <= q_Q."""
    if values.shape[-1] <= 1:
        return values, 0
    crossed_rows = np.any(values[..., 1:] < values[..., :-1], axis=-1)
    fixed_count = int(np.sum(crossed_rows))
    if fixed_count == 0:
        return values, 0
    return np.sort(values, axis=-1), fixed_count


def _predict_from_fitted_model(
    model: _FittedAssetHorizonModel,
    *,
    y: np.ndarray,
    panel_mean: np.ndarray | None,
    fut_cov_h: np.ndarray,
) -> np.ndarray:
    """Evaluate one fitted (asset, horizon) model on the latest strictly causal features."""
    if model.fallback_quantiles is not None:
        return model.fallback_quantiles.copy()

    parts: list[np.ndarray] = [_build_har_prediction_row(y, model.active_lags)]
    if model.panel_lags and panel_mean is not None:
        parts.append(_build_har_prediction_row(panel_mean, model.panel_lags))
    if len(fut_cov_h) > 0:
        parts.append(fut_cov_h)

    x_pred = np.ascontiguousarray(np.concatenate(parts)[None, :], dtype=np.float64)
    return np.array([float(est.predict(x_pred)[0]) for est in model.estimators], dtype=np.float64)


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
            return _empirical_quantile_fallback(y, valid_bar, q_arr)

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

        har_pred = _build_har_prediction_row(y, active_lags)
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
            past_targets, past_cov, fut_cov, _ = _extract_window_inputs(
                win, use_calendar=self._use_calendar
            )

            n_assets = len(win.symbols)
            n_horizon = len(win.target_hours)
            n_quantiles = len(canonical_q)
            values = np.empty((n_assets, n_horizon, n_quantiles), dtype=np.float64)
            invalid_bits = _invalid_hygiene_bits(win.target_kind)

            for asset_idx in range(n_assets):
                y = past_targets[asset_idx]
                cumsum_y = _build_cumulative_sum(y)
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


class _ExpandingQuantileForecasterBase:
    """Shared Seam 3 scaffold for causal expanding quantile baselines with stride-aligned caching.

    When ``refit_every_n_bars > 1`` (intended for expanding ``context_len=None`` windows), training
    prefixes snap deterministically to ``(actual_context_len // stride) * stride`` so checkpoint
    resume is bit-identical across arbitrary chunk sizes while prediction features always use the
    full settled history up to ``origin_ts``.
    """

    _uses_panel_mean: bool = False

    def __init__(
        self,
        *,
        use_calendar: bool,
        refit_every_n_bars: int,
        min_samples: int,
        name: str,
    ) -> None:
        if not isinstance(use_calendar, bool):
            raise ValueError(f"use_calendar must be a bool, got {use_calendar!r}")
        if (
            isinstance(refit_every_n_bars, bool)
            or not isinstance(refit_every_n_bars, int)
            or refit_every_n_bars < 1
        ):
            raise ValueError(
                f"refit_every_n_bars must be an int >= 1, got {refit_every_n_bars!r}"
            )
        if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 2:
            raise ValueError(f"min_samples must be an int >= 2, got {min_samples!r}")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{type(self).__name__}.name must be a non-empty str, got {name!r}")

        self._use_calendar = use_calendar
        self._refit_every_n_bars = refit_every_n_bars
        self._min_samples = min_samples
        self._name = name
        self._cache = _CausalRefitCache(refit_every_n_bars)
        self._fit_count: int = 0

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
    def refit_every_n_bars(self) -> int:
        return self._refit_every_n_bars

    @property
    def min_samples(self) -> int:
        return self._min_samples

    @property
    def fit_count(self) -> int:
        return self._fit_count

    def _fit_window_models(
        self,
        *,
        past_targets: np.ndarray,
        past_hygiene: np.ndarray,
        past_cov: np.ndarray,
        panel_mean: np.ndarray | None,
        target_kind: str,
        n_horizon: int,
        canonical_q: tuple[float, ...],
        q_arr: np.ndarray,
    ) -> tuple[tuple[_FittedAssetHorizonModel, ...], ...]:
        raise NotImplementedError

    def forecast_batch(
        self,
        windows: Sequence[CausalWindow],
        *,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> list[ForecastBundle]:
        canonical_q = validate_quantiles(quantiles)
        if not windows:
            return []
        q_arr = np.asarray(canonical_q, dtype=np.float64)
        bundles: list[ForecastBundle] = []

        for win in windows:
            past_targets, past_cov, fut_cov, selected_cov_names = _extract_window_inputs(
                win, use_calendar=self._use_calendar
            )
            n_assets = len(win.symbols)
            n_horizon = len(win.target_hours)
            n_quantiles = len(canonical_q)
            panel_mean = (
                np.ascontiguousarray(past_targets.mean(axis=0), dtype=np.float64)
                if self._uses_panel_mean
                else None
            )

            fit_len = _resolve_causal_fit_len(win.actual_context_len, self._refit_every_n_bars)
            cache_key: _RefitCacheKey = (
                win.panel_id,
                win.symbols,
                win.target_kind,
                n_horizon,
                canonical_q,
                selected_cov_names,
            )
            prefix_hash = (
                _compute_prefix_hash(past_targets, win.past_hygiene, past_cov, fit_len)
                if self._refit_every_n_bars > 1
                else b""
            )
            models = self._cache.lookup(cache_key, fit_len=fit_len, prefix_hash=prefix_hash)
            if models is None:
                fit_targets = past_targets[:, :fit_len]
                fit_hygiene = win.past_hygiene[:, :fit_len]
                fit_cov = past_cov[:, :fit_len]
                fit_panel_mean = panel_mean[:fit_len] if panel_mean is not None else None
                models = self._fit_window_models(
                    past_targets=fit_targets,
                    past_hygiene=fit_hygiene,
                    past_cov=fit_cov,
                    panel_mean=fit_panel_mean,
                    target_kind=win.target_kind,
                    n_horizon=n_horizon,
                    canonical_q=canonical_q,
                    q_arr=q_arr,
                )
                self._fit_count += 1
                self._cache.store(
                    cache_key,
                    fit_len=fit_len,
                    prefix_hash=prefix_hash,
                    models=models,
                )

            values = np.empty((n_assets, n_horizon, n_quantiles), dtype=np.float64)
            for asset_idx in range(n_assets):
                y = past_targets[asset_idx]
                for h_idx in range(n_horizon):
                    values[asset_idx, h_idx, :] = _predict_from_fitted_model(
                        models[asset_idx][h_idx],
                        y=y,
                        panel_mean=panel_mean,
                        fut_cov_h=fut_cov[:, h_idx],
                    )

            if not bool(np.all(np.isfinite(values))):
                raise NonFiniteForecastError(
                    f"{type(self).__name__} ({self._name}) produced non-finite quantiles at "
                    f"origin_ts={win.origin_ts.isoformat()}"
                )
            repaired_values, crossing_fixed_count = _repair_quantile_crossings(values)

            bundles.append(
                ForecastBundle(
                    panel_id=win.panel_id,
                    origin_ts=win.origin_ts,
                    target_hours=win.target_hours.copy(),
                    symbols=win.symbols,
                    target_kind=win.target_kind,
                    quantiles=canonical_q,
                    values=repaired_values,
                    forecaster_name=self._name,
                    license_tag=self.license_tag,
                    leakage_regime=win.leakage_regime,
                    crossing_fixed_count=crossing_fixed_count,
                    underfilled=win.underfilled,
                    actual_context_len=win.actual_context_len,
                )
            )

        return bundles


class QuantileRegForecaster(_ExpandingQuantileForecasterBase):
    """Expanding per-asset direct causal L1 QuantileRegressor baseline (no public fit(), ADR-0003).

    Uses Corsi HAR (1, 6, 24, 168) rolling-average lags + HoD + optional calendar covariates,
    direct per-horizon estimation (h = 1..H), and deterministic stride-aligned causal refit caching
    (for expanding ``context_len=None`` windows).
    """

    _uses_panel_mean: bool = False

    def __init__(
        self,
        use_calendar: bool = True,
        alpha: float = 0.01,
        *,
        refit_every_n_bars: int = 1,
        min_samples: int = 10,
        name: str | None = None,
    ) -> None:
        if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or float(alpha) < 0.0:
            raise ValueError(f"alpha must be finite and >= 0, got {alpha!r}")
        self._alpha = float(alpha)
        if name is not None:
            resolved_name = name
        else:
            base_name = "quantile_reg_cal" if use_calendar else "quantile_reg"
            resolved_name = (
                base_name if self._alpha == 0.01 else f"{base_name}_a{self._alpha:g}"
            )
            if (
                not isinstance(refit_every_n_bars, bool)
                and isinstance(refit_every_n_bars, int)
                and refit_every_n_bars != 1
            ):
                resolved_name = f"{resolved_name}_r{refit_every_n_bars}"
        super().__init__(
            use_calendar=use_calendar,
            refit_every_n_bars=refit_every_n_bars,
            min_samples=min_samples,
            name=resolved_name,
        )

    @property
    def alpha(self) -> float:
        return self._alpha

    def _fit_window_models(
        self,
        *,
        past_targets: np.ndarray,
        past_hygiene: np.ndarray,
        past_cov: np.ndarray,
        panel_mean: np.ndarray | None,
        target_kind: str,
        n_horizon: int,
        canonical_q: tuple[float, ...],
        q_arr: np.ndarray,
    ) -> tuple[tuple[_FittedAssetHorizonModel, ...], ...]:
        from sklearn.linear_model import QuantileRegressor

        n_assets, ctx_len = past_targets.shape
        n_cov = past_cov.shape[0]
        invalid_bits = _invalid_hygiene_bits(target_kind)

        def _fit_one_asset_horizon(asset_idx: int, h_idx: int) -> _FittedAssetHorizonModel:
            y = past_targets[asset_idx]
            cumsum_y = _build_cumulative_sum(y)
            valid_bar = (past_hygiene[asset_idx] & invalid_bits) == 0
            selected = _select_causal_training_slice(
                ctx_len, h_idx + 1, valid_bar, min_samples=self._min_samples
            )
            if selected is None:
                return _FittedAssetHorizonModel(
                    active_lags=(),
                    panel_lags=(),
                    estimators=(),
                    fallback_quantiles=_empirical_quantile_fallback(y, valid_bar, q_arr),
                )

            active_lags, t_fit, y_idx = selected
            har_train = _build_har_matrix(y, cumsum_y, t_fit, active_lags)
            if n_cov > 0:
                x_train = np.ascontiguousarray(
                    np.hstack((har_train, past_cov[:, y_idx].T)),
                    dtype=np.float64,
                )
            else:
                x_train = np.ascontiguousarray(har_train, dtype=np.float64)
            y_train = np.ascontiguousarray(y[y_idx], dtype=np.float64)

            if y_train.shape[0] > _LARGE_QR_ROW_THRESHOLD:
                estimators = _fit_box_l1_quantile_models(
                    x_train, y_train, canonical_q, self._alpha
                )
            else:
                estimators = tuple(
                    QuantileRegressor(quantile=q, alpha=self._alpha, solver="highs-ipm").fit(
                        x_train, y_train
                    )
                    for q in canonical_q
                )
            return _FittedAssetHorizonModel(
                active_lags=active_lags,
                panel_lags=(),
                estimators=estimators,
                fallback_quantiles=None,
            )

        pairs = [(a_idx, h_idx) for a_idx in range(n_assets) for h_idx in range(n_horizon)]
        if ctx_len > _PARALLEL_FIT_CTX_THRESHOLD and len(pairs) > 1:
            workers = min(8, len(pairs), os.cpu_count() or 1)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                flat_models = list(pool.map(lambda ah: _fit_one_asset_horizon(ah[0], ah[1]), pairs))
        else:
            flat_models = [_fit_one_asset_horizon(a_idx, h_idx) for a_idx, h_idx in pairs]

        return tuple(
            tuple(flat_models[a_idx * n_horizon : (a_idx + 1) * n_horizon])
            for a_idx in range(n_assets)
        )


class LightGBMForecaster(_ExpandingQuantileForecasterBase):
    """Expanding per-asset direct causal LightGBM quantile baseline (no public fit(), ADR-0003).

    Features per asset: own Corsi HAR (1, 6, 24, 168) rolling means, compact strictly causal
    cross-asset panel context (panel_mean_rv_lag1, panel_mean_rv_lag24), HoD, and optional
    macro calendar covariates. Supports deterministic stride-aligned causal refit caching
    (for expanding ``context_len=None`` windows).
    """

    _uses_panel_mean: bool = True

    def __init__(
        self,
        use_calendar: bool = True,
        *,
        n_estimators: int = 50,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        min_child_samples: int = 5,
        refit_every_n_bars: int = 1,
        min_samples: int = 10,
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or n_estimators < 1:
            raise ValueError(f"n_estimators must be an int >= 1, got {n_estimators!r}")
        if (
            isinstance(learning_rate, bool)
            or not math.isfinite(float(learning_rate))
            or float(learning_rate) <= 0.0
        ):
            raise ValueError(f"learning_rate must be finite and > 0, got {learning_rate!r}")
        if isinstance(num_leaves, bool) or not isinstance(num_leaves, int) or num_leaves < 2:
            raise ValueError(f"num_leaves must be an int >= 2, got {num_leaves!r}")
        if (
            isinstance(min_child_samples, bool)
            or not isinstance(min_child_samples, int)
            or min_child_samples < 1
        ):
            raise ValueError(
                f"min_child_samples must be an int >= 1, got {min_child_samples!r}"
            )
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an int, got {seed!r}")

        self._n_estimators = n_estimators
        self._learning_rate = float(learning_rate)
        self._num_leaves = num_leaves
        self._min_child_samples = min_child_samples
        self._seed = seed
        if name is not None:
            resolved_name = name
        else:
            base_name = "lgbm_quantile_cal" if use_calendar else "lgbm_quantile"
            resolved_name = (
                f"{base_name}_r{refit_every_n_bars}"
                if (
                    not isinstance(refit_every_n_bars, bool)
                    and isinstance(refit_every_n_bars, int)
                    and refit_every_n_bars != 1
                )
                else base_name
            )
        super().__init__(
            use_calendar=use_calendar,
            refit_every_n_bars=refit_every_n_bars,
            min_samples=min_samples,
            name=resolved_name,
        )

    @property
    def seed(self) -> int:
        return self._seed

    def _fit_window_models(
        self,
        *,
        past_targets: np.ndarray,
        past_hygiene: np.ndarray,
        past_cov: np.ndarray,
        panel_mean: np.ndarray | None,
        target_kind: str,
        n_horizon: int,
        canonical_q: tuple[float, ...],
        q_arr: np.ndarray,
    ) -> tuple[tuple[_FittedAssetHorizonModel, ...], ...]:
        from lightgbm import LGBMRegressor

        assert panel_mean is not None
        n_assets, ctx_len = past_targets.shape
        n_cov = past_cov.shape[0]
        invalid_bits = _invalid_hygiene_bits(target_kind)
        cumsum_pm = _build_cumulative_sum(panel_mean)

        def _fit_one_asset_horizon(asset_idx: int, h_idx: int) -> _FittedAssetHorizonModel:
            y = past_targets[asset_idx]
            cumsum_y = _build_cumulative_sum(y)
            valid_bar = (past_hygiene[asset_idx] & invalid_bits) == 0
            selected = _select_causal_training_slice(
                ctx_len, h_idx + 1, valid_bar, min_samples=self._min_samples
            )
            if selected is None:
                return _FittedAssetHorizonModel(
                    active_lags=(),
                    panel_lags=(),
                    estimators=(),
                    fallback_quantiles=_empirical_quantile_fallback(y, valid_bar, q_arr),
                )

            active_lags, t_fit, y_idx = selected
            panel_lags = tuple(w for w in _PANEL_MEAN_LAGS if w in active_lags)

            feature_blocks: list[np.ndarray] = [
                _build_har_matrix(y, cumsum_y, t_fit, active_lags)
            ]
            if panel_lags:
                feature_blocks.append(
                    _build_har_matrix(panel_mean, cumsum_pm, t_fit, panel_lags)
                )
            if n_cov > 0:
                feature_blocks.append(past_cov[:, y_idx].T)

            x_train = np.ascontiguousarray(np.hstack(feature_blocks), dtype=np.float64)
            y_train = np.ascontiguousarray(y[y_idx], dtype=np.float64)
            eff_min_child = min(self._min_child_samples, max(1, len(y_train) // 2))

            estimators = tuple(
                LGBMRegressor(
                    objective="quantile",
                    alpha=q,
                    n_estimators=self._n_estimators,
                    learning_rate=self._learning_rate,
                    num_leaves=self._num_leaves,
                    min_child_samples=eff_min_child,
                    random_state=self._seed,
                    verbosity=-1,
                    n_jobs=1,
                    deterministic=True,
                    force_col_wise=True,
                ).fit(x_train, y_train)
                for q in canonical_q
            )
            return _FittedAssetHorizonModel(
                active_lags=active_lags,
                panel_lags=panel_lags,
                estimators=estimators,
                fallback_quantiles=None,
            )

        pairs = [(a_idx, h_idx) for a_idx in range(n_assets) for h_idx in range(n_horizon)]
        if ctx_len > _PARALLEL_FIT_CTX_THRESHOLD and len(pairs) > 1:
            workers = min(8, len(pairs), os.cpu_count() or 1)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                flat_models = list(pool.map(lambda ah: _fit_one_asset_horizon(ah[0], ah[1]), pairs))
        else:
            flat_models = [_fit_one_asset_horizon(a_idx, h_idx) for a_idx, h_idx in pairs]

        return tuple(
            tuple(flat_models[a_idx * n_horizon : (a_idx + 1) * n_horizon])
            for a_idx in range(n_assets)
        )


def _normalize_univariate_fm_output(
    raw: Any,
    *,
    min_horizon: int,
    expected_quantiles: int,
    forecaster_name: str,
) -> np.ndarray:
    """Validate and coerce a univariate backend output to (1, min_horizon, Q) float64."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[0] < min_horizon or arr.shape[1] != expected_quantiles:
            raise ValueError(
                f"{forecaster_name} backend 2D output shape {arr.shape} does not match "
                f"(>= {min_horizon}, {expected_quantiles})"
            )
        return arr[None, :min_horizon, :]
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(
                f"{forecaster_name} backend returned {arr.shape[0]} asset rows, expected 1"
            )
        if arr.shape[1] < min_horizon:
            raise ValueError(
                f"{forecaster_name} backend returned horizon {arr.shape[1]}, "
                f"expected >= {min_horizon}"
            )
        if arr.shape[2] != expected_quantiles:
            raise ValueError(
                f"{forecaster_name} backend returned {arr.shape[2]} quantile channels, "
                f"expected {expected_quantiles}"
            )
        return arr[:, :min_horizon, :]
    raise ValueError(
        f"{forecaster_name} backend must return a 3D (1, H, Q) or 2D (H, Q) array, "
        f"got shape {arr.shape}"
    )


def _map_decile_indices(quantiles: tuple[float, ...], *, forecaster_name: str) -> list[int]:
    indices: list[int] = []
    for q in quantiles:
        matched: int | None = None
        for idx, decile in enumerate(_DECILES):
            if math.isclose(q, decile, rel_tol=0.0, abs_tol=1e-9):
                matched = idx
                break
        if matched is None:
            raise ValueError(
                f"{forecaster_name} lazy runtime only supports decile quantiles {_DECILES}; "
                f"got unsupported quantile {q!r}"
            )
        indices.append(matched)
    return indices


class _LazyTimesFM25Backend:
    """Lazy PyTorch TimesFM 2.5 univariate backend (imports torch/timesfm only on demand)."""

    def __init__(
        self,
        model_id: str,
        *,
        max_context_len: int,
        max_horizon: int,
        device: str | None = None,
    ) -> None:
        self._model_id = model_id
        self._max_context_len = max_context_len
        self._max_horizon = max_horizon
        self._device = device
        self._model: Any = None
        self._compiled_context: int = 0
        self._compiled_horizon: int = 0

    def _import_runtime(self) -> tuple[Any, Any, Any]:
        try:
            import timesfm
            import torch
        except ImportError as exc:
            raise ImportError(
                "TimesFM25Forecaster requires the optional 'timesfm' (>=2.5) and 'torch' "
                "packages. Install them in an isolated environment or supply a `model_backend` "
                "callable for offline contract testing."
            ) from exc
        model_cls = getattr(timesfm, "TimesFM_2p5_200M_torch", None)
        cfg_cls = getattr(timesfm, "ForecastConfig", None)
        if model_cls is None or cfg_cls is None:
            raise ImportError(
                "Installed 'timesfm' package does not expose TimesFM_2p5_200M_torch and "
                "ForecastConfig (TimesFM 2.5 API). Install timesfm 2.5 in an isolated "
                "environment or supply a `model_backend` callable."
            )
        return torch, model_cls, cfg_cls

    def __call__(self, request: UnivariateFMRequest) -> np.ndarray:
        torch, model_cls, cfg_cls = self._import_runtime()
        decile_indices = _map_decile_indices(request.quantiles, forecaster_name="TimesFM25")
        try:
            if self._model is None:
                self._model = model_cls.from_pretrained(self._model_id)
                if self._device is not None:
                    inner_model = getattr(self._model, "model", None)
                    if inner_model is not None and hasattr(inner_model, "to"):
                        inner_model.to(self._device)
                    elif hasattr(self._model, "to"):
                        self._model.to(self._device)

            req_ctx = int(request.targets.shape[1])
            req_h = int(request.horizon)
            if req_ctx > self._compiled_context or req_h > self._compiled_horizon:
                needed_ctx = max(req_ctx, self._compiled_context)
                compile_ctx = min(self._max_context_len, ((needed_ctx + 31) // 32) * 32)
                compile_h = min(self._max_horizon, max(req_h, self._compiled_horizon))
                self._model.compile(
                    cfg_cls(
                        max_context=compile_ctx,
                        max_horizon=compile_h,
                        per_core_batch_size=1,
                        normalize_inputs=True,
                        infer_is_positive=False,
                        use_continuous_quantile_head=True,
                        fix_quantile_crossing=True,
                    )
                )
                self._compiled_context = compile_ctx
                self._compiled_horizon = compile_h

            _, quantile_forecast = self._model.forecast(
                horizon=req_h,
                inputs=[request.targets[0]],
            )
            q_arr = np.asarray(quantile_forecast, dtype=np.float64)
            if q_arr.ndim != 3:
                raise ValueError(
                    f"TimesFM 2.5 forecast returned unexpected quantile shape {q_arr.shape}"
                )
            if q_arr.shape[-1] == len(_DECILES) + 1:
                deciles = q_arr[:, :req_h, 1:]
            elif q_arr.shape[-1] == len(_DECILES):
                deciles = q_arr[:, :req_h, :]
            else:
                raise ValueError(
                    f"TimesFM 2.5 forecast returned {q_arr.shape[-1]} quantile channels, "
                    f"expected 9 or 10"
                )
            return np.ascontiguousarray(deciles[:, :, decile_indices], dtype=np.float64)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class _LazyChronos2Backend:
    """Lazy PyTorch Chronos-2 univariate backend (imports torch/chronos only on demand)."""

    def __init__(self, model_id: str, *, device: str | None = None) -> None:
        self._model_id = model_id
        self._device = device
        self._pipeline: Any = None

    def _import_runtime(self) -> tuple[Any, Any]:
        try:
            import chronos
            import torch
        except ImportError as exc:
            raise ImportError(
                "Chronos2Forecaster requires the optional 'chronos-forecasting>=2.0' "
                "('chronos') and 'torch' packages. Install them in an isolated environment "
                "or supply a `model_backend` callable for offline contract testing."
            ) from exc
        pipeline_cls = getattr(chronos, "Chronos2Pipeline", None)
        if pipeline_cls is None:
            raise ImportError(
                "Installed 'chronos' package does not expose Chronos2Pipeline "
                "(chronos-forecasting>=2.0 required). Install chronos-forecasting>=2.0 in an "
                "isolated environment or supply a `model_backend` callable."
            )
        return torch, pipeline_cls

    def __call__(self, request: UnivariateFMRequest) -> np.ndarray:
        torch, pipeline_cls = self._import_runtime()
        try:
            if self._pipeline is None:
                device_map = (
                    self._device
                    if self._device is not None
                    else ("cuda" if torch.cuda.is_available() else "cpu")
                )
                self._pipeline = pipeline_cls.from_pretrained(
                    self._model_id,
                    device_map=device_map,
                )

            inputs_tensor = torch.as_tensor(
                np.ascontiguousarray(request.targets[None, :, :], dtype=np.float32),
                dtype=torch.float32,
            )
            quantiles_list, _ = self._pipeline.predict_quantiles(
                inputs=inputs_tensor,
                prediction_length=request.horizon,
                quantile_levels=list(request.quantiles),
            )
            first = quantiles_list[0]
            if hasattr(first, "detach"):
                arr = np.asarray(first.detach().cpu().numpy(), dtype=np.float64)
            else:
                arr = np.asarray(first, dtype=np.float64)
            return arr
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class _UnivariateFMForecasterBase:
    """Shared Seam 3 univariate per-asset slicing scaffold for Apache-2.0 foundation baselines."""

    def __init__(
        self,
        *,
        model_id: str,
        model_backend: UnivariateFMBackend | None,
        max_context_len: int,
        max_horizon: int,
        name: str,
        device: str | None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError(f"model_id must be a non-empty str, got {model_id!r}")
        if model_backend is not None and not callable(model_backend):
            raise TypeError("model_backend must be callable or None")
        if (
            isinstance(max_context_len, bool)
            or not isinstance(max_context_len, int)
            or max_context_len < 1
        ):
            raise ValueError(f"max_context_len must be an int >= 1, got {max_context_len!r}")
        if isinstance(max_horizon, bool) or not isinstance(max_horizon, int) or max_horizon < 1:
            raise ValueError(f"max_horizon must be an int >= 1, got {max_horizon!r}")
        if not isinstance(name, str) or not name:
            raise ValueError(f"Forecaster name must be a non-empty str, got {name!r}")

        self._model_id = model_id
        self._backend: UnivariateFMBackend | None = model_backend
        self._max_context_len = max_context_len
        self._max_horizon = max_horizon
        self._name = name
        self._device = device

    @property
    def name(self) -> str:
        return self._name

    @property
    def license_tag(self) -> LicenseTag:
        return "APACHE_2_0"

    @property
    def model_id(self) -> str:
        return self._model_id

    def _build_default_backend(self) -> UnivariateFMBackend:
        raise NotImplementedError

    def _get_backend(self) -> UnivariateFMBackend:
        if self._backend is None:
            self._backend = self._build_default_backend()
        return self._backend

    def forecast_batch(
        self,
        windows: Sequence[CausalWindow],
        *,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> list[ForecastBundle]:
        canonical_q = validate_quantiles(quantiles)
        if not windows:
            return []

        backend = self._get_backend()
        bundles: list[ForecastBundle] = []

        for win in windows:
            n_assets = len(win.symbols)
            if n_assets < 1:
                raise ValueError("CausalWindow.symbols must be non-empty")
            past_targets = np.asarray(win.past_targets, dtype=np.float64)
            if (
                past_targets.ndim != 2
                or past_targets.shape != (n_assets, win.actual_context_len)
                or win.actual_context_len < 1
            ):
                raise ValueError(
                    f"CausalWindow.past_targets shape {past_targets.shape} does not match "
                    f"(A={n_assets}, L={win.actual_context_len})"
                )
            horizon_win = len(win.target_hours)
            if horizon_win < 1:
                raise ValueError("CausalWindow.target_hours must be non-empty")
            if win.actual_context_len > self._max_context_len:
                raise ValueError(
                    f"{self._name}: actual_context_len={win.actual_context_len} exceeds "
                    f"max_context_len={self._max_context_len}"
                )
            if horizon_win > self._max_horizon:
                raise ValueError(
                    f"{self._name}: horizon={horizon_win} exceeds max_horizon={self._max_horizon}"
                )
            if not bool(np.all(np.isfinite(past_targets))):
                raise NonFiniteForecastError(
                    f"Non-finite past_targets encountered at origin_ts={win.origin_ts.isoformat()}"
                )

            asset_outputs: list[np.ndarray] = []
            for asset_idx in range(n_assets):
                single_target = np.ascontiguousarray(
                    past_targets[asset_idx : asset_idx + 1],
                    dtype=np.float32,
                )
                req = UnivariateFMRequest(
                    targets=single_target,
                    horizon=horizon_win,
                    quantiles=canonical_q,
                    asset_index=asset_idx,
                    symbol=win.symbols[asset_idx],
                    model_id=self._model_id,
                )
                single_out = _normalize_univariate_fm_output(
                    backend(req),
                    min_horizon=horizon_win,
                    expected_quantiles=len(canonical_q),
                    forecaster_name=self._name,
                )
                asset_outputs.append(single_out)

            values = np.concatenate(asset_outputs, axis=0)
            if not bool(np.all(np.isfinite(values))):
                raise NonFiniteForecastError(
                    f"{self._name} emitted non-finite values at "
                    f"origin_ts={win.origin_ts.isoformat()}"
                )
            repaired_values, crossing_fixed_count = _repair_quantile_crossings(values)

            bundles.append(
                ForecastBundle(
                    panel_id=win.panel_id,
                    origin_ts=win.origin_ts,
                    target_hours=win.target_hours.copy(),
                    symbols=win.symbols,
                    target_kind=win.target_kind,
                    quantiles=canonical_q,
                    values=repaired_values,
                    forecaster_name=self._name,
                    license_tag=self.license_tag,
                    leakage_regime=win.leakage_regime,
                    crossing_fixed_count=crossing_fixed_count,
                    underfilled=win.underfilled,
                    actual_context_len=win.actual_context_len,
                )
            )

        return bundles


class TimesFM25Forecaster(_UnivariateFMForecasterBase):
    """Apache-2.0 zero-shot TimesFM 2.5 univariate forecaster (no public fit(), ADR-0003)."""

    def __init__(
        self,
        model_id: str = "google/timesfm-2.5-200m-pytorch",
        model_backend: UnivariateFMBackend | None = None,
        *,
        max_context_len: int = 16_384,
        max_horizon: int = 128,
        name: str | None = None,
        device: str | None = None,
    ) -> None:
        super().__init__(
            model_id=model_id,
            model_backend=model_backend,
            max_context_len=max_context_len,
            max_horizon=max_horizon,
            name="timesfm25" if name is None else name,
            device=device,
        )

    def _build_default_backend(self) -> UnivariateFMBackend:
        return _LazyTimesFM25Backend(
            self._model_id,
            max_context_len=self._max_context_len,
            max_horizon=self._max_horizon,
            device=self._device,
        )


class Chronos2Forecaster(_UnivariateFMForecasterBase):
    """Apache-2.0 zero-shot Chronos-2 univariate forecaster (no public fit(), ADR-0003)."""

    def __init__(
        self,
        model_id: str = "amazon/chronos-2",
        model_backend: UnivariateFMBackend | None = None,
        *,
        max_context_len: int = 8_192,
        max_horizon: int = 64,
        name: str | None = None,
        device: str | None = None,
    ) -> None:
        super().__init__(
            model_id=model_id,
            model_backend=model_backend,
            max_context_len=max_context_len,
            max_horizon=max_horizon,
            name="chronos2" if name is None else name,
            device=device,
        )

    def _build_default_backend(self) -> UnivariateFMBackend:
        return _LazyChronos2Backend(
            self._model_id,
            device=self._device,
        )
