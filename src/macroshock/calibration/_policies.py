"""Horizon-keyed online conformal calibration policies (Native, ACI, VCPI, and two-sided ECC)."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from datetime import datetime
from typing import Literal

import numpy as np

from macroshock.calibration._engine import (
    CalibratedBundle,
    SettledOutcome,
    _dt64_to_utc_datetime,
)
from macroshock.forecasting import ForecastBundle

_CALM_BUCKET: str = "CALM"
_ALL_MACRO_BUCKET: str = "ALL_MACRO"
_OTHER_MACRO_BUCKET: str = "OTHER_MACRO"
_ENERGY_BUCKETS: frozenset[str] = frozenset({"EIA_OIL", "EIA_GAS"})
_NON_MACRO_POOL_BUCKETS: frozenset[str] = frozenset({"CALM", "EIA_OIL", "EIA_GAS"})
_ECC_EXPLICIT_BUCKETS: frozenset[str] = frozenset(
    {"CALM", "FOMC", "CPI", "NFP", "EIA_OIL", "EIA_GAS", "OTHER_MACRO"}
)
_QUANTILE_MATCH_ATOL: float = 1e-9
_NORMAL_Q90_Z: float = 1.2815515655446004


def _fold_ecc_bucket(bucket: str) -> str:
    """Fold secondary macro families into OTHER_MACRO and reject reserved ALL_MACRO."""
    if bucket == _ALL_MACRO_BUCKET:
        raise ValueError(
            f"Reserved shrinkage pool bucket {_ALL_MACRO_BUCKET!r} cannot be passed as an "
            "ECC regime bucket"
        )
    if bucket in _ECC_EXPLICIT_BUCKETS:
        return bucket
    return _OTHER_MACRO_BUCKET


def _find_quantile_index(quantiles: tuple[float, ...], target_level: float) -> int:
    """Locate target quantile level in a ForecastBundle.quantiles tuple with float tolerance."""
    for idx, q in enumerate(quantiles):
        if math.isclose(q, target_level, abs_tol=_QUANTILE_MATCH_ATOL):
            return idx
    raise ValueError(
        f"Required quantile level {target_level:.4g} not found in bundle.quantiles={quantiles!r}"
    )


def _finite_sample_conformal_quantile(scores: deque[float], alpha: float) -> float:
    """Compute finite-sample conformal quantile at level 1 - alpha over non-empty scores.

    Uses rank k = ceil((n + 1) * (1 - alpha)) clamped to [1, n], matching
    quantile level ceil((n + 1) * (1 - alpha)) / n clamped to [0, 1].
    """
    n = len(scores)
    if n == 0:
        return 0.0
    if n == 1:
        return float(scores[0])
    rank = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha) - 1e-12)))
    if n <= 128:
        return float(sorted(scores)[rank - 1])
    arr = np.fromiter(scores, dtype=np.float64, count=n)
    return float(np.partition(arr, rank - 1)[rank - 1])


def _apply_shifted_quantiles(
    raw_row: np.ndarray,
    *,
    q_hi_idx: int,
    delta_hi: float,
    q_lo_idx: int | None,
    delta_lo: float | None,
) -> np.ndarray:
    """Shift upper (and optional lower) quantiles while enforcing strict monotonicity.

    Anchors the calibrated outer quantiles whenever q_lo_cal <= q_hi_cal and clamps
    intermediate quantiles into [q_lo_cal, q_hi_cal] so tightening adjustments are
    preserved rather than overwritten by neighboring raw deciles.
    """
    out = np.array(raw_row, dtype=np.float64, copy=True)
    n_q = out.shape[0]
    if n_q > 1 and (out[1:] < out[:-1]).any():
        out = np.maximum.accumulate(out)

    q_hi_cal = float(out[q_hi_idx]) + delta_hi
    if q_lo_idx is not None and delta_lo is not None:
        q_lo_cal = float(out[q_lo_idx]) - delta_lo
        if q_lo_cal > q_hi_cal:
            mid = 0.5 * q_lo_cal + 0.5 * q_hi_cal
            q_lo_cal = mid
            q_hi_cal = mid

        out[q_lo_idx] = q_lo_cal
        out[q_hi_idx] = q_hi_cal
        if q_lo_idx > 0:
            np.minimum(out[:q_lo_idx], q_lo_cal, out=out[:q_lo_idx])
        if q_hi_idx > q_lo_idx + 1:
            mid_slice = out[q_lo_idx + 1 : q_hi_idx]
            np.clip(mid_slice, q_lo_cal, q_hi_cal, out=mid_slice)
        if q_hi_idx + 1 < n_q:
            np.maximum(out[q_hi_idx + 1 :], q_hi_cal, out=out[q_hi_idx + 1 :])
    else:
        out[q_hi_idx] = q_hi_cal
        if q_hi_idx > 0:
            np.minimum(out[:q_hi_idx], q_hi_cal, out=out[:q_hi_idx])
        if q_hi_idx + 1 < n_q:
            np.maximum(out[q_hi_idx + 1 :], q_hi_cal, out=out[q_hi_idx + 1 :])

    if n_q > 1 and (out[1:] < out[:-1]).any():
        out = np.maximum.accumulate(out)
    return out


class NativeCalibrator:
    """Identity pass-through calibrator preserving raw forecaster quantiles untouched."""

    def __init__(self, *, name: str = "native") -> None:
        if not isinstance(name, str) or not name:
            raise ValueError(f"NativeCalibrator name must be a non-empty str, got {name!r}")
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def calibrate(
        self,
        bundle: ForecastBundle,
        *,
        horizon_regimes: tuple[str, ...],
    ) -> CalibratedBundle:
        if len(horizon_regimes) != len(bundle.target_hours):
            raise ValueError(
                f"len(horizon_regimes) ({len(horizon_regimes)}) does not match "
                f"bundle horizon ({len(bundle.target_hours)})"
            )
        return CalibratedBundle(
            forecast=bundle,
            calibrated_values=bundle.values.copy(),
            policy_name=self._name,
            warmup_used=False,
        )

    def observe(self, outcome: SettledOutcome) -> None:
        _ = outcome

    def clone_fresh(self) -> NativeCalibrator:
        return NativeCalibrator(name=self._name)


class ECCCalibrator:
    """Proactive Event-Conditioned Conformal calibrator with negative-control-safe shrinkage.

    State is strictly partitioned by ``(asset, horizon_step, regime_bucket)`` so ``h=1``
    and ``h=2`` residuals never cross-contaminate. A per-``(asset, horizon_step)``
    ``"ALL_MACRO"`` shrinkage pool aggregates scheduled macro shock families while
    explicitly excluding ``"CALM"``, ``"EIA_OIL"``, and ``"EIA_GAS"`` so energy inventory
    jumps never bleed into FOMC negative controls (``CL=F``, ``NG=F``).
    """

    def __init__(
        self,
        alpha: float = 0.10,
        min_bucket_samples: int = 5,
        shrinkage_k: float = 3.0,
        two_sided: bool = True,
        *,
        max_window: int | None = None,
        name: str | None = None,
    ) -> None:
        if not isinstance(two_sided, bool):
            raise ValueError(f"two_sided must be a bool, got {two_sided!r}")
        if isinstance(alpha, bool) or not isinstance(alpha, int | float):
            raise ValueError(f"alpha must be a float, got {alpha!r}")
        alpha_f = float(alpha)
        upper_bound = 0.5 if two_sided else 1.0
        if not math.isfinite(alpha_f) or not (0.0 < alpha_f < upper_bound):
            raise ValueError(
                f"alpha must be strictly in (0, {upper_bound}), got {alpha!r}"
            )
        if (
            isinstance(min_bucket_samples, bool)
            or not isinstance(min_bucket_samples, int)
            or min_bucket_samples < 1
        ):
            raise ValueError(
                f"min_bucket_samples must be an int >= 1, got {min_bucket_samples!r}"
            )
        if isinstance(shrinkage_k, bool) or not isinstance(shrinkage_k, int | float):
            raise ValueError(f"shrinkage_k must be a finite float >= 0, got {shrinkage_k!r}")
        shrinkage_f = float(shrinkage_k)
        if not math.isfinite(shrinkage_f) or shrinkage_f < 0.0:
            raise ValueError(f"shrinkage_k must be a finite float >= 0, got {shrinkage_k!r}")
        if max_window is not None and (
            isinstance(max_window, bool) or not isinstance(max_window, int) or max_window < 1
        ):
            raise ValueError(f"max_window must be None or int >= 1, got {max_window!r}")
        if name is not None and (not isinstance(name, str) or not name):
            raise ValueError(f"name must be None or a non-empty str, got {name!r}")

        self._alpha: float = alpha_f
        self._min_bucket_samples: int = min_bucket_samples
        self._shrinkage_k: float = shrinkage_f
        self._two_sided: bool = two_sided
        self._max_window: int | None = max_window
        self._name: str = "ecc" if name is None else name

        # Keyed strictly by (asset, horizon_step, regime_bucket)
        self._upper_scores: dict[tuple[str, int, str], deque[float]] = {}
        self._lower_scores: dict[tuple[str, int, str], deque[float]] = {}
        # FIFO pending raw forecasts keyed by (origin_ts, target_hour, horizon_step)
        self._pending: dict[
            tuple[datetime, datetime, int],
            deque[tuple[tuple[str, ...], int, int | None, np.ndarray]],
        ] = {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def min_bucket_samples(self) -> int:
        return self._min_bucket_samples

    @property
    def shrinkage_k(self) -> float:
        return self._shrinkage_k

    @property
    def two_sided(self) -> bool:
        return self._two_sided

    def _append_score(
        self,
        store: dict[tuple[str, int, str], deque[float]],
        key: tuple[str, int, str],
        value: float,
    ) -> None:
        buf = store.get(key)
        if buf is None:
            buf = deque(maxlen=self._max_window)
            store[key] = buf
        buf.append(value)

    def _compute_shift(
        self,
        store: Mapping[tuple[str, int, str], deque[float]],
        *,
        asset: str,
        horizon_step: int,
        bucket: str,
    ) -> float:
        bucket_scores = store.get((asset, horizon_step, bucket))
        n_b = 0 if bucket_scores is None else len(bucket_scores)

        if bucket == _CALM_BUCKET:
            if not bucket_scores:
                return 0.0
            return _finite_sample_conformal_quantile(bucket_scores, self._alpha)

        if bucket_scores is not None and n_b >= self._min_bucket_samples:
            return _finite_sample_conformal_quantile(bucket_scores, self._alpha)

        if bucket in _ENERGY_BUCKETS:
            # Energy inventory buckets shrink toward CALM, never toward ALL_MACRO.
            calm_scores = store.get((asset, horizon_step, _CALM_BUCKET))
            prior = (
                _finite_sample_conformal_quantile(calm_scores, self._alpha)
                if calm_scores
                else 0.0
            )
        else:
            # Macro shock buckets shrink toward EIA-excluded ALL_MACRO, then CALM, then 0.0.
            macro_scores = store.get((asset, horizon_step, _ALL_MACRO_BUCKET))
            if macro_scores:
                prior = _finite_sample_conformal_quantile(macro_scores, self._alpha)
            else:
                calm_scores = store.get((asset, horizon_step, _CALM_BUCKET))
                prior = (
                    _finite_sample_conformal_quantile(calm_scores, self._alpha)
                    if calm_scores
                    else 0.0
                )

        if not bucket_scores:
            return prior

        q_b = _finite_sample_conformal_quantile(bucket_scores, self._alpha)
        weight = n_b / (n_b + self._shrinkage_k)
        return weight * q_b + (1.0 - weight) * prior

    def calibrate(
        self,
        bundle: ForecastBundle,
        *,
        horizon_regimes: tuple[str, ...],
    ) -> CalibratedBundle:
        horizon = len(bundle.target_hours)
        if len(horizon_regimes) != horizon:
            raise ValueError(
                f"len(horizon_regimes) ({len(horizon_regimes)}) does not match "
                f"bundle horizon ({horizon})"
            )

        q_hi_idx = _find_quantile_index(bundle.quantiles, 1.0 - self._alpha)
        q_lo_idx = (
            _find_quantile_index(bundle.quantiles, self._alpha) if self._two_sided else None
        )

        # Validate all horizons and timestamps before mutating self._pending.
        folded_buckets: list[str] = []
        target_dts: list[datetime] = []
        for h_idx in range(horizon):
            raw_bucket = horizon_regimes[h_idx]
            if not isinstance(raw_bucket, str) or not raw_bucket:
                raise ValueError(
                    f"horizon_regimes[{h_idx}] must be a non-empty str, got {raw_bucket!r}"
                )
            folded_buckets.append(_fold_ecc_bucket(raw_bucket))
            target_dts.append(_dt64_to_utc_datetime(bundle.target_hours[h_idx]))

        calibrated = np.empty_like(bundle.values, dtype=np.float64)
        pending_updates: list[
            tuple[
                tuple[datetime, datetime, int],
                tuple[tuple[str, ...], int, int | None, np.ndarray],
            ]
        ] = []
        for h_idx in range(horizon):
            horizon_step = h_idx + 1
            bucket = folded_buckets[h_idx]
            pending_key = (bundle.origin_ts, target_dts[h_idx], horizon_step)
            pending_entry = (
                bundle.symbols,
                q_hi_idx,
                q_lo_idx,
                bundle.values[:, h_idx, :].copy(),
            )
            pending_updates.append((pending_key, pending_entry))

            for a_idx, sym in enumerate(bundle.symbols):
                delta_hi = self._compute_shift(
                    self._upper_scores,
                    asset=sym,
                    horizon_step=horizon_step,
                    bucket=bucket,
                )
                delta_lo = (
                    self._compute_shift(
                        self._lower_scores,
                        asset=sym,
                        horizon_step=horizon_step,
                        bucket=bucket,
                    )
                    if self._two_sided
                    else None
                )
                calibrated[a_idx, h_idx, :] = _apply_shifted_quantiles(
                    bundle.values[a_idx, h_idx, :],
                    q_hi_idx=q_hi_idx,
                    delta_hi=delta_hi,
                    q_lo_idx=q_lo_idx,
                    delta_lo=delta_lo,
                )

        result = CalibratedBundle(
            forecast=bundle,
            calibrated_values=calibrated,
            policy_name=self._name,
            warmup_used=False,
        )
        for pending_key, pending_entry in pending_updates:
            self._pending.setdefault(pending_key, deque()).append(pending_entry)
        return result

    def observe(self, outcome: SettledOutcome) -> None:
        bucket = _fold_ecc_bucket(outcome.regime_bucket)
        pending_key = (outcome.origin_ts, outcome.target_hour, outcome.horizon_step)
        entries = self._pending.get(pending_key)
        if not entries:
            raise KeyError(
                f"No pending calibrated forecast for origin_ts={outcome.origin_ts.isoformat()}, "
                f"target_hour={outcome.target_hour.isoformat()}, "
                f"horizon_step={outcome.horizon_step}; call calibrate() before observe()."
            )
        pending_symbols, q_hi_idx, q_lo_idx, raw_slice = entries[0]

        sym_to_pending_idx = {sym: idx for idx, sym in enumerate(pending_symbols)}
        missing = [s for s in outcome.symbols if s not in sym_to_pending_idx]
        if missing:
            raise ValueError(
                f"SettledOutcome symbols {missing} were not present in calibrated forecast"
            )

        entries.popleft()
        if not entries:
            del self._pending[pending_key]

        include_in_all_macro = bucket not in _NON_MACRO_POOL_BUCKETS
        h_step = outcome.horizon_step

        for out_idx, sym in enumerate(outcome.symbols):
            if not bool(outcome.hygiene_ok[out_idx]):
                continue
            y = float(outcome.realized[out_idx])
            if not math.isfinite(y):
                continue

            p_idx = sym_to_pending_idx[sym]
            q_hi_raw = float(raw_slice[p_idx, q_hi_idx])
            s_hi = y - q_hi_raw
            if math.isfinite(s_hi):
                self._append_score(self._upper_scores, (sym, h_step, bucket), s_hi)
                if include_in_all_macro:
                    self._append_score(
                        self._upper_scores, (sym, h_step, _ALL_MACRO_BUCKET), s_hi
                    )

            if self._two_sided and q_lo_idx is not None:
                q_lo_raw = float(raw_slice[p_idx, q_lo_idx])
                s_lo = q_lo_raw - y
                if math.isfinite(s_lo):
                    self._append_score(self._lower_scores, (sym, h_step, bucket), s_lo)
                    if include_in_all_macro:
                        self._append_score(
                            self._lower_scores, (sym, h_step, _ALL_MACRO_BUCKET), s_lo
                        )

    def clone_fresh(self) -> ECCCalibrator:
        return ECCCalibrator(
            alpha=self._alpha,
            min_bucket_samples=self._min_bucket_samples,
            shrinkage_k=self._shrinkage_k,
            two_sided=self._two_sided,
            max_window=self._max_window,
            name=self._name,
        )


def _validate_alpha_and_two_sided(alpha: float, two_sided: bool) -> float:
    """Validate two_sided bool and finite alpha within (0, 0.5) or (0, 1.0)."""
    if not isinstance(two_sided, bool):
        raise ValueError(f"two_sided must be a bool, got {two_sided!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, int | float):
        raise ValueError(f"alpha must be a float, got {alpha!r}")
    alpha_f = float(alpha)
    upper_bound = 0.5 if two_sided else 1.0
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < upper_bound):
        raise ValueError(f"alpha must be strictly in (0, {upper_bound}), got {alpha!r}")
    return alpha_f


def _validate_horizon_step(horizon_step: int) -> None:
    if isinstance(horizon_step, bool) or not isinstance(horizon_step, int) or horizon_step < 1:
        raise ValueError(f"horizon_step must be an int >= 1, got {horizon_step!r}")


class ACICalibrator:
    """Reactive Adaptive Conformal Inference (Gibbs & Candes 2021), horizon-keyed per (asset, h).

    Maintains an adaptive miscoverage target ``alpha_t`` and rolling window of raw conformity
    scores per ``(asset, horizon_step)``. On ``observe()``, evaluates miscoverage against the
    calibrated bound issued at ``calibrate()`` and updates
    ``alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), alpha_min, alpha_max)``.
    """

    def __init__(
        self,
        alpha: float = 0.10,
        gamma: float = 0.05,
        window: int = 250,
        alpha_min: float = 0.005,
        alpha_max: float = 0.50,
        two_sided: bool = True,
        *,
        name: str | None = None,
    ) -> None:
        alpha_f = _validate_alpha_and_two_sided(alpha, two_sided)
        if isinstance(gamma, bool) or not isinstance(gamma, int | float):
            raise ValueError(f"gamma must be a finite float >= 0, got {gamma!r}")
        gamma_f = float(gamma)
        if not math.isfinite(gamma_f) or gamma_f < 0.0:
            raise ValueError(f"gamma must be a finite float >= 0, got {gamma!r}")
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError(f"window must be an int >= 1, got {window!r}")
        if isinstance(alpha_min, bool) or not isinstance(alpha_min, int | float):
            raise ValueError(f"alpha_min must be a finite float, got {alpha_min!r}")
        if isinstance(alpha_max, bool) or not isinstance(alpha_max, int | float):
            raise ValueError(f"alpha_max must be a finite float, got {alpha_max!r}")
        alpha_min_f = float(alpha_min)
        alpha_max_f = float(alpha_max)
        if not (
            math.isfinite(alpha_min_f)
            and math.isfinite(alpha_max_f)
            and 0.0 <= alpha_min_f <= alpha_f <= alpha_max_f <= 1.0
        ):
            raise ValueError(
                f"Expected 0 <= alpha_min ({alpha_min!r}) <= alpha ({alpha!r}) "
                f"<= alpha_max ({alpha_max!r}) <= 1"
            )
        if name is not None and (not isinstance(name, str) or not name):
            raise ValueError(f"name must be None or a non-empty str, got {name!r}")

        self._alpha: float = alpha_f
        self._gamma: float = gamma_f
        self._window: int = window
        self._alpha_min: float = alpha_min_f
        self._alpha_max: float = alpha_max_f
        self._two_sided: bool = two_sided
        self._name: str = "aci" if name is None else name

        # Keyed strictly by (asset, horizon_step)
        self._upper_alpha: dict[tuple[str, int], float] = {}
        self._lower_alpha: dict[tuple[str, int], float] = {}
        self._upper_scores: dict[tuple[str, int], deque[float]] = {}
        self._lower_scores: dict[tuple[str, int], deque[float]] = {}
        # FIFO pending (symbols, q_hi_idx, q_lo_idx, raw_slice, cal_slice)
        self._pending: dict[
            tuple[datetime, datetime, int],
            deque[tuple[tuple[str, ...], int, int | None, np.ndarray, np.ndarray]],
        ] = {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def gamma(self) -> float:
        return self._gamma

    @property
    def window(self) -> int:
        return self._window

    @property
    def alpha_min(self) -> float:
        return self._alpha_min

    @property
    def alpha_max(self) -> float:
        return self._alpha_max

    @property
    def two_sided(self) -> bool:
        return self._two_sided

    def current_alpha(
        self,
        symbol: str,
        horizon_step: int = 1,
        *,
        side: Literal["upper", "lower"] = "upper",
    ) -> float:
        """Return the current adaptive miscoverage level for (symbol, horizon_step)."""
        _validate_horizon_step(horizon_step)
        if side == "upper":
            return self._upper_alpha.get((symbol, horizon_step), self._alpha)
        if side == "lower":
            if not self._two_sided:
                raise ValueError("Lower-side alpha is unavailable when two_sided=False")
            return self._lower_alpha.get((symbol, horizon_step), self._alpha)
        raise ValueError(f"side must be 'upper' or 'lower', got {side!r}")

    def _append_score(
        self,
        store: dict[tuple[str, int], deque[float]],
        key: tuple[str, int],
        value: float,
    ) -> None:
        buf = store.get(key)
        if buf is None:
            buf = deque(maxlen=self._window)
            store[key] = buf
        buf.append(value)

    def calibrate(
        self,
        bundle: ForecastBundle,
        *,
        horizon_regimes: tuple[str, ...],
    ) -> CalibratedBundle:
        horizon = len(bundle.target_hours)
        if len(horizon_regimes) != horizon:
            raise ValueError(
                f"len(horizon_regimes) ({len(horizon_regimes)}) does not match "
                f"bundle horizon ({horizon})"
            )

        q_hi_idx = _find_quantile_index(bundle.quantiles, 1.0 - self._alpha)
        q_lo_idx = (
            _find_quantile_index(bundle.quantiles, self._alpha) if self._two_sided else None
        )

        # Validate all horizons and timestamps before mutating self._pending.
        target_dts: list[datetime] = []
        for h_idx in range(horizon):
            bucket = horizon_regimes[h_idx]
            if not isinstance(bucket, str) or not bucket:
                raise ValueError(
                    f"horizon_regimes[{h_idx}] must be a non-empty str, got {bucket!r}"
                )
            target_dts.append(_dt64_to_utc_datetime(bundle.target_hours[h_idx]))

        calibrated = np.empty_like(bundle.values, dtype=np.float64)
        pending_updates: list[
            tuple[
                tuple[datetime, datetime, int],
                tuple[tuple[str, ...], int, int | None, np.ndarray, np.ndarray],
            ]
        ] = []
        for h_idx in range(horizon):
            horizon_step = h_idx + 1

            for a_idx, sym in enumerate(bundle.symbols):
                key = (sym, horizon_step)
                scores_hi = self._upper_scores.get(key)
                alpha_hi = self._upper_alpha.get(key, self._alpha)
                delta_hi = (
                    _finite_sample_conformal_quantile(scores_hi, alpha_hi) if scores_hi else 0.0
                )

                if self._two_sided:
                    scores_lo = self._lower_scores.get(key)
                    alpha_lo = self._lower_alpha.get(key, self._alpha)
                    delta_lo: float | None = (
                        _finite_sample_conformal_quantile(scores_lo, alpha_lo)
                        if scores_lo
                        else 0.0
                    )
                else:
                    delta_lo = None

                calibrated[a_idx, h_idx, :] = _apply_shifted_quantiles(
                    bundle.values[a_idx, h_idx, :],
                    q_hi_idx=q_hi_idx,
                    delta_hi=delta_hi,
                    q_lo_idx=q_lo_idx,
                    delta_lo=delta_lo,
                )

            pending_key = (bundle.origin_ts, target_dts[h_idx], horizon_step)
            pending_entry = (
                bundle.symbols,
                q_hi_idx,
                q_lo_idx,
                bundle.values[:, h_idx, :].copy(),
                calibrated[:, h_idx, :].copy(),
            )
            pending_updates.append((pending_key, pending_entry))

        result = CalibratedBundle(
            forecast=bundle,
            calibrated_values=calibrated,
            policy_name=self._name,
            warmup_used=False,
        )
        for pending_key, pending_entry in pending_updates:
            self._pending.setdefault(pending_key, deque()).append(pending_entry)
        return result

    def observe(self, outcome: SettledOutcome) -> None:
        pending_key = (outcome.origin_ts, outcome.target_hour, outcome.horizon_step)
        entries = self._pending.get(pending_key)
        if not entries:
            raise KeyError(
                f"No pending calibrated forecast for origin_ts={outcome.origin_ts.isoformat()}, "
                f"target_hour={outcome.target_hour.isoformat()}, "
                f"horizon_step={outcome.horizon_step}; call calibrate() before observe()."
            )
        pending_symbols, q_hi_idx, q_lo_idx, raw_slice, cal_slice = entries[0]

        sym_to_pending_idx = {sym: idx for idx, sym in enumerate(pending_symbols)}
        missing = [s for s in outcome.symbols if s not in sym_to_pending_idx]
        if missing:
            raise ValueError(
                f"SettledOutcome symbols {missing} were not present in calibrated forecast"
            )

        entries.popleft()
        if not entries:
            del self._pending[pending_key]

        h_step = outcome.horizon_step
        for out_idx, sym in enumerate(outcome.symbols):
            if not bool(outcome.hygiene_ok[out_idx]):
                continue
            y = float(outcome.realized[out_idx])
            if not math.isfinite(y):
                continue

            p_idx = sym_to_pending_idx[sym]
            key = (sym, h_step)

            q_hi_raw = float(raw_slice[p_idx, q_hi_idx])
            q_hi_cal = float(cal_slice[p_idx, q_hi_idx])
            s_hi = y - q_hi_raw
            if math.isfinite(s_hi):
                self._append_score(self._upper_scores, key, s_hi)
                err_hi = 1.0 if y > q_hi_cal else 0.0
                alpha_prev = self._upper_alpha.get(key, self._alpha)
                alpha_next = alpha_prev + self._gamma * (self._alpha - err_hi)
                self._upper_alpha[key] = min(self._alpha_max, max(self._alpha_min, alpha_next))

            if self._two_sided and q_lo_idx is not None:
                q_lo_raw = float(raw_slice[p_idx, q_lo_idx])
                q_lo_cal = float(cal_slice[p_idx, q_lo_idx])
                s_lo = q_lo_raw - y
                if math.isfinite(s_lo):
                    self._append_score(self._lower_scores, key, s_lo)
                    err_lo = 1.0 if y < q_lo_cal else 0.0
                    alpha_prev_lo = self._lower_alpha.get(key, self._alpha)
                    alpha_next_lo = alpha_prev_lo + self._gamma * (self._alpha - err_lo)
                    self._lower_alpha[key] = min(
                        self._alpha_max, max(self._alpha_min, alpha_next_lo)
                    )

    def clone_fresh(self) -> ACICalibrator:
        return ACICalibrator(
            alpha=self._alpha,
            gamma=self._gamma,
            window=self._window,
            alpha_min=self._alpha_min,
            alpha_max=self._alpha_max,
            two_sided=self._two_sided,
            name=self._name,
        )


class VCPICalibrator:
    """Reactive causal EWMA volatility-scaled conformal calibrator, horizon-keyed per (asset, h).

    Tracks a per-``(asset, horizon_step)`` causal EWMA variance ``v_t`` of squared median
    residuals ``r_t^2 = (y_t - q50_raw_t)^2`` with scale
    ``sigma_t = sqrt(max(v_t, min_scale^2))`` (seeded causally on cold start from the raw
    forecast quantile spread), maintains rolling normalized conformity scores
    ``(y_t - q90_raw_t) / sigma_t`` (and symmetrically ``(q10_raw_t - y_t) / sigma_t`` when
    ``two_sided=True``), and shifts quantiles by ``sigma_t * Q_{1 - alpha}``.
    """

    def __init__(
        self,
        alpha: float = 0.10,
        ewma_lambda: float = 0.94,
        window: int = 250,
        min_scale: float = 1e-4,
        two_sided: bool = True,
        *,
        name: str | None = None,
    ) -> None:
        alpha_f = _validate_alpha_and_two_sided(alpha, two_sided)
        if isinstance(ewma_lambda, bool) or not isinstance(ewma_lambda, int | float):
            raise ValueError(f"ewma_lambda must be a finite float in [0, 1), got {ewma_lambda!r}")
        lam_f = float(ewma_lambda)
        if not math.isfinite(lam_f) or not (0.0 <= lam_f < 1.0):
            raise ValueError(f"ewma_lambda must be a finite float in [0, 1), got {ewma_lambda!r}")
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError(f"window must be an int >= 1, got {window!r}")
        if isinstance(min_scale, bool) or not isinstance(min_scale, int | float):
            raise ValueError(f"min_scale must be a finite float > 0, got {min_scale!r}")
        min_scale_f = float(min_scale)
        if not math.isfinite(min_scale_f) or min_scale_f <= 0.0:
            raise ValueError(f"min_scale must be a finite float > 0, got {min_scale!r}")
        if name is not None and (not isinstance(name, str) or not name):
            raise ValueError(f"name must be None or a non-empty str, got {name!r}")

        self._alpha: float = alpha_f
        self._ewma_lambda: float = lam_f
        self._window: int = window
        self._min_scale: float = min_scale_f
        self._min_scale_sq: float = min_scale_f * min_scale_f
        self._two_sided: bool = two_sided
        self._name: str = "vcpi" if name is None else name

        # Keyed strictly by (asset, horizon_step)
        self._ewma_var: dict[tuple[str, int], float] = {}
        self._upper_scores: dict[tuple[str, int], deque[float]] = {}
        self._lower_scores: dict[tuple[str, int], deque[float]] = {}
        # FIFO pending (symbols, q_hi_idx, q_med_idx, q_lo_idx, raw_slice, issued_sigmas)
        self._pending: dict[
            tuple[datetime, datetime, int],
            deque[
                tuple[
                    tuple[str, ...],
                    int,
                    int,
                    int | None,
                    np.ndarray,
                    tuple[float, ...],
                ]
            ],
        ] = {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def ewma_lambda(self) -> float:
        return self._ewma_lambda

    @property
    def window(self) -> int:
        return self._window

    @property
    def min_scale(self) -> float:
        return self._min_scale

    @property
    def two_sided(self) -> bool:
        return self._two_sided

    def _scale_for(self, key: tuple[str, int]) -> float | None:
        var = self._ewma_var.get(key)
        if var is None:
            return None
        return math.sqrt(max(var, self._min_scale_sq))

    def _prior_sigma(
        self,
        raw_row: np.ndarray,
        *,
        q_hi_idx: int,
        q_med_idx: int,
        q_lo_idx: int | None,
    ) -> float:
        """Derive a strictly causal cold-start scale prior from raw forecast quantile spread."""
        q_hi_raw = float(raw_row[q_hi_idx])
        q_med_raw = float(raw_row[q_med_idx])
        if self._two_sided and q_lo_idx is not None:
            q_lo_raw = float(raw_row[q_lo_idx])
            if q_hi_raw > q_lo_raw:
                return max((q_hi_raw - q_lo_raw) / (2.0 * _NORMAL_Q90_Z), self._min_scale)
        if q_hi_raw > q_med_raw:
            return max((q_hi_raw - q_med_raw) / _NORMAL_Q90_Z, self._min_scale)
        return max(1.0, self._min_scale)

    def current_scale(self, symbol: str, horizon_step: int = 1) -> float | None:
        """Return the current causal EWMA volatility scale for (symbol, horizon_step), or None."""
        _validate_horizon_step(horizon_step)
        return self._scale_for((symbol, horizon_step))

    def _append_score(
        self,
        store: dict[tuple[str, int], deque[float]],
        key: tuple[str, int],
        value: float,
    ) -> None:
        buf = store.get(key)
        if buf is None:
            buf = deque(maxlen=self._window)
            store[key] = buf
        buf.append(value)

    def calibrate(
        self,
        bundle: ForecastBundle,
        *,
        horizon_regimes: tuple[str, ...],
    ) -> CalibratedBundle:
        horizon = len(bundle.target_hours)
        if len(horizon_regimes) != horizon:
            raise ValueError(
                f"len(horizon_regimes) ({len(horizon_regimes)}) does not match "
                f"bundle horizon ({horizon})"
            )

        q_hi_idx = _find_quantile_index(bundle.quantiles, 1.0 - self._alpha)
        q_med_idx = _find_quantile_index(bundle.quantiles, 0.50)
        q_lo_idx = (
            _find_quantile_index(bundle.quantiles, self._alpha) if self._two_sided else None
        )

        # Validate all horizons and timestamps before mutating self._pending.
        target_dts: list[datetime] = []
        for h_idx in range(horizon):
            bucket = horizon_regimes[h_idx]
            if not isinstance(bucket, str) or not bucket:
                raise ValueError(
                    f"horizon_regimes[{h_idx}] must be a non-empty str, got {bucket!r}"
                )
            target_dts.append(_dt64_to_utc_datetime(bundle.target_hours[h_idx]))

        calibrated = np.empty_like(bundle.values, dtype=np.float64)
        pending_updates: list[
            tuple[
                tuple[datetime, datetime, int],
                tuple[
                    tuple[str, ...],
                    int,
                    int,
                    int | None,
                    np.ndarray,
                    tuple[float, ...],
                ],
            ]
        ] = []
        for h_idx in range(horizon):
            horizon_step = h_idx + 1
            issued_sigmas: list[float] = []

            for a_idx, sym in enumerate(bundle.symbols):
                key = (sym, horizon_step)
                sigma = self._scale_for(key)

                if sigma is None:
                    issued_sigma = self._prior_sigma(
                        bundle.values[a_idx, h_idx, :],
                        q_hi_idx=q_hi_idx,
                        q_med_idx=q_med_idx,
                        q_lo_idx=q_lo_idx,
                    )
                    issued_sigmas.append(issued_sigma)
                    delta_hi = 0.0
                    delta_lo: float | None = 0.0 if self._two_sided else None
                else:
                    issued_sigmas.append(sigma)
                    scores_hi = self._upper_scores.get(key)
                    delta_hi = (
                        sigma * _finite_sample_conformal_quantile(scores_hi, self._alpha)
                        if scores_hi
                        else 0.0
                    )
                    if self._two_sided:
                        scores_lo = self._lower_scores.get(key)
                        delta_lo = (
                            sigma * _finite_sample_conformal_quantile(scores_lo, self._alpha)
                            if scores_lo
                            else 0.0
                        )
                    else:
                        delta_lo = None

                calibrated[a_idx, h_idx, :] = _apply_shifted_quantiles(
                    bundle.values[a_idx, h_idx, :],
                    q_hi_idx=q_hi_idx,
                    delta_hi=delta_hi,
                    q_lo_idx=q_lo_idx,
                    delta_lo=delta_lo,
                )

            pending_key = (bundle.origin_ts, target_dts[h_idx], horizon_step)
            pending_entry = (
                bundle.symbols,
                q_hi_idx,
                q_med_idx,
                q_lo_idx,
                bundle.values[:, h_idx, :].copy(),
                tuple(issued_sigmas),
            )
            pending_updates.append((pending_key, pending_entry))

        result = CalibratedBundle(
            forecast=bundle,
            calibrated_values=calibrated,
            policy_name=self._name,
            warmup_used=False,
        )
        for pending_key, pending_entry in pending_updates:
            self._pending.setdefault(pending_key, deque()).append(pending_entry)
        return result

    def observe(self, outcome: SettledOutcome) -> None:
        pending_key = (outcome.origin_ts, outcome.target_hour, outcome.horizon_step)
        entries = self._pending.get(pending_key)
        if not entries:
            raise KeyError(
                f"No pending calibrated forecast for origin_ts={outcome.origin_ts.isoformat()}, "
                f"target_hour={outcome.target_hour.isoformat()}, "
                f"horizon_step={outcome.horizon_step}; call calibrate() before observe()."
            )
        pending_symbols, q_hi_idx, q_med_idx, q_lo_idx, raw_slice, issued_sigmas = entries[0]

        sym_to_pending_idx = {sym: idx for idx, sym in enumerate(pending_symbols)}
        missing = [s for s in outcome.symbols if s not in sym_to_pending_idx]
        if missing:
            raise ValueError(
                f"SettledOutcome symbols {missing} were not present in calibrated forecast"
            )

        entries.popleft()
        if not entries:
            del self._pending[pending_key]

        h_step = outcome.horizon_step
        for out_idx, sym in enumerate(outcome.symbols):
            if not bool(outcome.hygiene_ok[out_idx]):
                continue
            y = float(outcome.realized[out_idx])
            if not math.isfinite(y):
                continue

            p_idx = sym_to_pending_idx[sym]
            key = (sym, h_step)

            q_med_raw = float(raw_slice[p_idx, q_med_idx])
            r_sq = (y - q_med_raw) ** 2
            if not math.isfinite(r_sq):
                continue

            prev_var = self._ewma_var.get(key)
            issued_sigma = issued_sigmas[p_idx]
            v_base = issued_sigma * issued_sigma if prev_var is None else prev_var
            # Strictly causal: normalize using forecast-time scale, then update EWMA variance.
            self._ewma_var[key] = self._ewma_lambda * v_base + (1.0 - self._ewma_lambda) * r_sq

            q_hi_raw = float(raw_slice[p_idx, q_hi_idx])
            s_hi = (y - q_hi_raw) / issued_sigma
            if math.isfinite(s_hi):
                self._append_score(self._upper_scores, key, s_hi)

            if self._two_sided and q_lo_idx is not None:
                q_lo_raw = float(raw_slice[p_idx, q_lo_idx])
                s_lo = (q_lo_raw - y) / issued_sigma
                if math.isfinite(s_lo):
                    self._append_score(self._lower_scores, key, s_lo)

    def clone_fresh(self) -> VCPICalibrator:
        return VCPICalibrator(
            alpha=self._alpha,
            ewma_lambda=self._ewma_lambda,
            window=self._window,
            min_scale=self._min_scale,
            two_sided=self._two_sided,
            name=self._name,
        )
