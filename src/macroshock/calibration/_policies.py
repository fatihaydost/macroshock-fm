"""Horizon-keyed online conformal calibration policies (Native and two-sided ECC)."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from datetime import datetime

import numpy as np

from macroshock.calibration._engine import (
    CalibratedBundle,
    SettledOutcome,
    _dt64_to_utc_datetime,
)
from macroshock.forecasting import ForecastBundle

_CALM_BUCKET: str = "CALM"
_ALL_MACRO_BUCKET: str = "ALL_MACRO"
_ENERGY_BUCKETS: frozenset[str] = frozenset({"EIA_OIL", "EIA_GAS"})
_NON_MACRO_POOL_BUCKETS: frozenset[str] = frozenset({"CALM", "EIA_OIL", "EIA_GAS"})
_QUANTILE_MATCH_ATOL: float = 1e-9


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
    rank = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha) - 1e-12)))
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
    if out.shape[0] > 1 and bool(np.any(out[1:] < out[:-1])):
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
            out[:q_lo_idx] = np.minimum(out[:q_lo_idx], q_lo_cal)
        if q_hi_idx > q_lo_idx + 1:
            out[q_lo_idx + 1 : q_hi_idx] = np.clip(
                out[q_lo_idx + 1 : q_hi_idx], q_lo_cal, q_hi_cal
            )
        if q_hi_idx + 1 < out.shape[0]:
            out[q_hi_idx + 1 :] = np.maximum(out[q_hi_idx + 1 :], q_hi_cal)
    else:
        out[q_hi_idx] = q_hi_cal
        if q_hi_idx > 0:
            out[:q_hi_idx] = np.minimum(out[:q_hi_idx], q_hi_cal)
        if q_hi_idx + 1 < out.shape[0]:
            out[q_hi_idx + 1 :] = np.maximum(out[q_hi_idx + 1 :], q_hi_cal)

    if out.shape[0] > 1 and bool(np.any(out[1:] < out[:-1])):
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

        calibrated = np.empty_like(bundle.values, dtype=np.float64)
        for h_idx in range(horizon):
            horizon_step = h_idx + 1
            bucket = horizon_regimes[h_idx]
            if not isinstance(bucket, str) or not bucket:
                raise ValueError(
                    f"horizon_regimes[{h_idx}] must be a non-empty str, got {bucket!r}"
                )

            target_dt = _dt64_to_utc_datetime(bundle.target_hours[h_idx])
            pending_key = (bundle.origin_ts, target_dt, horizon_step)
            pending_entry = (
                bundle.symbols,
                q_hi_idx,
                q_lo_idx,
                bundle.values[:, h_idx, :].copy(),
            )
            self._pending.setdefault(pending_key, deque()).append(pending_entry)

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

        return CalibratedBundle(
            forecast=bundle,
            calibrated_values=calibrated,
            policy_name=self._name,
            warmup_used=False,
        )

    def observe(self, outcome: SettledOutcome) -> None:
        pending_key = (outcome.origin_ts, outcome.target_hour, outcome.horizon_step)
        entries = self._pending.get(pending_key)
        if not entries:
            raise KeyError(
                f"No pending calibrated forecast for origin_ts={outcome.origin_ts.isoformat()}, "
                f"target_hour={outcome.target_hour.isoformat()}, "
                f"horizon_step={outcome.horizon_step}; call calibrate() before observe()."
            )
        pending_symbols, q_hi_idx, q_lo_idx, raw_slice = entries.popleft()
        if not entries:
            del self._pending[pending_key]

        sym_to_pending_idx = {sym: idx for idx, sym in enumerate(pending_symbols)}
        missing = [s for s in outcome.symbols if s not in sym_to_pending_idx]
        if missing:
            raise ValueError(
                f"SettledOutcome symbols {missing} were not present in calibrated forecast"
            )

        bucket = outcome.regime_bucket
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
