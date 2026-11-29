"""Horizon-keyed online calibration engine, delay queue, and core Seam S5 types (ADR-0004)."""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable

import numpy as np

from macroshock.forecasting import ForecastBundle, ForecastRun, LicenseTag, NonFiniteForecastError
from macroshock.market_panel import (
    HygieneFlag,
    LeakageRegime,
    MacroCalendar,
    MacroEvent,
    PanelDataset,
    TargetKind,
)

EVENT_PRECEDENCE: tuple[str, ...] = (
    "FOMC",
    "NFP",
    "CPI",
    "PCE",
    "PPI",
    "ISM_MFG",
    "RETAIL_SALES",
    "ECB",
    "BOE",
    "UST_AUCTION",
    "EIA_OIL",
    "EIA_GAS",
    "OTHER_MACRO",
)

_PRECEDENCE_RANK: Mapping[str, int] = {
    bucket: rank for rank, bucket in enumerate(EVENT_PRECEDENCE)
}
_EPOCH_UTC: datetime = datetime(1970, 1, 1, 0, 0, tzinfo=UTC)
_RV_INVALID_BITS: np.uint16 = np.uint16(
    HygieneFlag.BAD_OHLC | HygieneFlag.ROLL_GAP | HygieneFlag.MISSING
)
_ILAR_INVALID_BITS: np.uint16 = np.uint16(
    HygieneFlag.BAD_OHLC | HygieneFlag.ROLL_GAP | HygieneFlag.MISSING | HygieneFlag.ZERO_VOLUME
)


def _ensure_utc(dt: datetime, field_name: str) -> datetime:
    """Validate that dt is a timezone-aware datetime and normalize it to UTC."""
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be a timezone-aware datetime, got {dt!r}")
    return dt.astimezone(UTC)


def _dt64_to_utc_datetime(value: np.datetime64) -> datetime:
    """Convert a scalar datetime64[s] value to a UTC datetime without assuming nanoseconds."""
    arr = np.asarray(value, dtype="datetime64[s]")
    if bool(np.isnat(arr)):
        raise ValueError("Timestamp must not be NaT")
    epoch_s = int(arr.astype(np.int64))
    return _EPOCH_UTC + timedelta(seconds=epoch_s)


def _datetime_to_exact_epoch_s(dt: datetime) -> int | None:
    """Return exact integer UTC epoch seconds if dt has zero microseconds, else None."""
    utc_dt = dt.astimezone(UTC)
    if utc_dt.microsecond != 0:
        return None
    return int((utc_dt - _EPOCH_UTC) // timedelta(seconds=1))


def _invalid_hygiene_bits(target_kind: TargetKind) -> np.uint16:
    """Return target-appropriate HygieneFlag invalidation bitmask."""
    if target_kind in ("ilar_gk", "ilar_parkinson"):
        return _ILAR_INVALID_BITS
    return _RV_INVALID_BITS


def _build_panel_time_index(panel: PanelDataset) -> dict[int, int]:
    """Validate panel.timestamps_utc and map UTC epoch seconds to bar column index."""
    ts_raw = np.asarray(panel.timestamps_utc)
    if ts_raw.ndim != 1 or not np.issubdtype(ts_raw.dtype, np.datetime64):
        raise ValueError("PanelDataset.timestamps_utc must be a 1D datetime64 array")
    ts_s = ts_raw.astype("datetime64[s]")
    if len(ts_s) > 0 and bool(np.any(np.isnat(ts_s))):
        raise ValueError("PanelDataset.timestamps_utc must not contain NaT values")
    ts_secs = ts_s.astype(np.int64)
    if len(ts_secs) > 1 and bool(np.any(ts_secs[1:] <= ts_secs[:-1])):
        raise ValueError("PanelDataset.timestamps_utc must be strictly monotonically increasing")
    return {int(sec): idx for idx, sec in enumerate(ts_secs)}


def _build_calendar_index(calendar: MacroCalendar) -> dict[datetime, tuple[MacroEvent, ...]]:
    """Index MacroCalendar events by exact shock_hour UTC for O(1) lookup."""
    grouped: dict[datetime, list[MacroEvent]] = {}
    for ev in calendar.events:
        grouped.setdefault(ev.shock_hour, []).append(ev)
    return {hour: tuple(evs) for hour, evs in grouped.items()}


def _resolve_regime_bucket_indexed(
    target_hour: datetime,
    calendar_index: Mapping[datetime, tuple[MacroEvent, ...]],
    origin_ts: datetime | None,
) -> str:
    """Resolve regime bucket for target_hour using EVENT_PRECEDENCE.

    When origin_ts is provided, strictly inspects ONLY events with known_before_utc <= origin_ts.
    When origin_ts is None, considers all scheduled events at target_hour (for ex-post evaluation).
    """
    candidates = calendar_index.get(target_hour)
    if not candidates:
        return "CALM"

    best_bucket: str | None = None
    best_rank = len(EVENT_PRECEDENCE)
    for ev in candidates:
        if origin_ts is not None and ev.known_before_utc > origin_ts:
            continue
        bucket = ev.event_family if ev.event_family in _PRECEDENCE_RANK else "OTHER_MACRO"
        rank = _PRECEDENCE_RANK[bucket]
        if rank < best_rank:
            best_rank = rank
            best_bucket = bucket
    return "CALM" if best_bucket is None else best_bucket


def resolve_regime_bucket(
    target_hour: datetime,
    calendar: MacroCalendar,
    origin_ts: datetime,
) -> str:
    """Resolve ex-ante regime bucket for target_hour using deterministic EVENT_PRECEDENCE.

    Strictly inspects ONLY Macro Events with ``known_before_utc <= origin_ts``.
    Returns ``"CALM"`` if no known event falls on ``target_hour``.
    """
    target_utc = _ensure_utc(target_hour, "target_hour")
    origin_utc = _ensure_utc(origin_ts, "origin_ts")

    best_bucket: str | None = None
    best_rank = len(EVENT_PRECEDENCE)
    for ev in calendar.known_as_of(origin_utc):
        if ev.shock_hour != target_utc:
            continue
        bucket = ev.event_family if ev.event_family in _PRECEDENCE_RANK else "OTHER_MACRO"
        rank = _PRECEDENCE_RANK[bucket]
        if rank < best_rank:
            best_rank = rank
            best_bucket = bucket
    return "CALM" if best_bucket is None else best_bucket


@dataclass(frozen=True)
class SettledOutcome:
    """Realized target values and hygiene validity for one settled (origin_ts, horizon_step)."""

    origin_ts: datetime
    target_hour: datetime
    horizon_step: int
    symbols: tuple[str, ...]
    realized: np.ndarray
    hygiene_ok: np.ndarray
    regime_bucket: str

    def __post_init__(self) -> None:
        origin_utc = _ensure_utc(self.origin_ts, "origin_ts")
        target_utc = _ensure_utc(self.target_hour, "target_hour")
        if (
            isinstance(self.horizon_step, bool)
            or not isinstance(self.horizon_step, int)
            or self.horizon_step < 1
        ):
            raise ValueError(f"horizon_step must be an int >= 1, got {self.horizon_step!r}")
        if not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("SettledOutcome.symbols must be non-empty with unique symbols")
        if not isinstance(self.regime_bucket, str) or not self.regime_bucket:
            raise ValueError(
                f"SettledOutcome.regime_bucket must be a non-empty str, got {self.regime_bucket!r}"
            )

        realized = np.array(self.realized, dtype=np.float64, copy=True)
        hygiene_ok = np.array(self.hygiene_ok, dtype=bool, copy=True)
        expected_shape = (len(self.symbols),)
        if realized.shape != expected_shape:
            raise ValueError(
                f"SettledOutcome.realized shape {realized.shape} != expected {expected_shape}"
            )
        if hygiene_ok.shape != expected_shape:
            raise ValueError(
                f"SettledOutcome.hygiene_ok shape {hygiene_ok.shape} != expected {expected_shape}"
            )

        object.__setattr__(self, "origin_ts", origin_utc)
        object.__setattr__(self, "target_hour", target_utc)
        object.__setattr__(self, "realized", realized)
        object.__setattr__(self, "hygiene_ok", hygiene_ok)


@dataclass(frozen=True)
class CalibratedBundle:
    """Immutable calibrated quantile forecast wrapping its source ForecastBundle."""

    forecast: ForecastBundle
    calibrated_values: np.ndarray
    policy_name: str
    warmup_used: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.forecast, ForecastBundle):
            raise TypeError(
                f"CalibratedBundle.forecast must be a ForecastBundle, got {type(self.forecast)!r}"
            )
        if not isinstance(self.policy_name, str) or not self.policy_name:
            raise ValueError(
                f"CalibratedBundle.policy_name must be a non-empty str, got {self.policy_name!r}"
            )
        if not isinstance(self.warmup_used, bool):
            raise ValueError(
                f"CalibratedBundle.warmup_used must be a bool, got {self.warmup_used!r}"
            )

        values = np.array(self.calibrated_values, dtype=np.float64, copy=True)
        if values.shape != self.forecast.values.shape:
            raise ValueError(
                f"CalibratedBundle.calibrated_values shape {values.shape} does not match "
                f"forecast.values shape {self.forecast.values.shape}"
            )
        if not bool(np.all(np.isfinite(values))):
            raise NonFiniteForecastError(
                f"Calibrator {self.policy_name!r} produced non-finite calibrated_values at "
                f"origin_ts={self.forecast.origin_ts.isoformat()}"
            )
        if values.shape[-1] > 1 and bool(np.any(values[..., 1:] < values[..., :-1])):
            raise ValueError(
                f"Calibrator {self.policy_name!r} violated quantile monotonicity at "
                f"origin_ts={self.forecast.origin_ts.isoformat()}"
            )

        object.__setattr__(self, "calibrated_values", values)

    @property
    def panel_id(self) -> str:
        return self.forecast.panel_id

    @property
    def origin_ts(self) -> datetime:
        return self.forecast.origin_ts

    @property
    def target_hours(self) -> np.ndarray:
        return self.forecast.target_hours

    @property
    def symbols(self) -> tuple[str, ...]:
        return self.forecast.symbols

    @property
    def target_kind(self) -> TargetKind:
        return self.forecast.target_kind

    @property
    def quantiles(self) -> tuple[float, ...]:
        return self.forecast.quantiles

    @property
    def values(self) -> np.ndarray:
        return self.calibrated_values

    @property
    def forecaster_name(self) -> str:
        return self.forecast.forecaster_name

    @property
    def license_tag(self) -> LicenseTag:
        return self.forecast.license_tag

    @property
    def leakage_regime(self) -> LeakageRegime:
        return self.forecast.leakage_regime

    @property
    def underfilled(self) -> bool:
        return self.forecast.underfilled

    @property
    def actual_context_len(self) -> int:
        return self.forecast.actual_context_len


@dataclass(frozen=True)
class CalibratedRun:
    """Chronologically ordered collection of CalibratedBundles produced by one calibration pass."""

    forecast_run: ForecastRun
    policy_name: str
    warmup_before_utc: datetime | None
    bundles: tuple[CalibratedBundle, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.forecast_run, ForecastRun):
            raise TypeError(
                f"CalibratedRun.forecast_run must be a ForecastRun, got {type(self.forecast_run)!r}"
            )
        if not isinstance(self.policy_name, str) or not self.policy_name:
            raise ValueError(
                f"CalibratedRun.policy_name must be a non-empty str, got {self.policy_name!r}"
            )
        if self.warmup_before_utc is not None:
            warmup_utc = _ensure_utc(self.warmup_before_utc, "warmup_before_utc")
            object.__setattr__(self, "warmup_before_utc", warmup_utc)
        for bundle in self.bundles:
            if not isinstance(bundle, CalibratedBundle):
                raise TypeError(
                    f"CalibratedRun.bundles must contain CalibratedBundle, got {type(bundle)!r}"
                )


@runtime_checkable
class Calibrator(Protocol):
    """Protocol for strictly causal, horizon-keyed online conformal calibrators."""

    @property
    def name(self) -> str: ...

    def calibrate(
        self,
        bundle: ForecastBundle,
        *,
        horizon_regimes: tuple[str, ...],
    ) -> CalibratedBundle: ...

    def observe(self, outcome: SettledOutcome) -> None: ...

    def clone_fresh(self) -> Calibrator: ...


def _resolve_settled_targets(
    *,
    target_hour: datetime,
    symbols: tuple[str, ...],
    ts_to_pos: Mapping[int, int],
    symbol_to_idx: Mapping[str, int],
    target_matrix: np.ndarray,
    hygiene_matrix: np.ndarray,
    invalid_bits: np.uint16,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve realized target vector and hygiene_ok mask for one settled target_hour."""
    n_assets = len(symbols)
    realized = np.full(n_assets, np.nan, dtype=np.float64)
    hygiene_ok = np.zeros(n_assets, dtype=bool)

    epoch_s = _datetime_to_exact_epoch_s(target_hour)
    if epoch_s is None:
        return realized, hygiene_ok
    pos = ts_to_pos.get(epoch_s)
    if pos is None:
        return realized, hygiene_ok

    invalid_int = int(invalid_bits)
    for out_idx, sym in enumerate(symbols):
        panel_idx = symbol_to_idx[sym]
        val = float(target_matrix[panel_idx, pos])
        flag = int(hygiene_matrix[panel_idx, pos])
        is_ok = ((flag & invalid_int) == 0) and math.isfinite(val)
        realized[out_idx] = val
        hygiene_ok[out_idx] = is_ok
    return realized, hygiene_ok


class OnlineCalibrationEngine:
    """Sequential horizon-keyed calibration driver with h-step settlement delay queue."""

    @staticmethod
    def run(
        forecast_run: ForecastRun,
        *,
        panel: PanelDataset,
        calendar: MacroCalendar,
        calibrator: Calibrator,
        warmup_before_utc: datetime | None = None,
    ) -> CalibratedRun:
        """Run a ForecastRun causally through a Calibrator using a settlement min-heap.

        Pending (bundle, h) predictions enter a min-heap keyed by ``target_hour + 1h``.
        Before calibrating ``bundle_t`` at ``origin_ts``, ONLY outcomes satisfying
        ``target_hour + 1h <= origin_ts`` are flushed and passed to ``calibrator.observe()``.

        When ``warmup_before_utc`` is provided, bundles with ``origin_ts < warmup_before_utc``
        still participate in the delay queue (warming calibrator state) but are excluded from
        ``CalibratedRun.bundles``. Retained post-warmup bundles carry ``warmup_used=True`` and
        ``CalibratedRun.warmup_before_utc`` is preserved ONLY when at least one bundle actually
        preceded ``warmup_before_utc``; otherwise cold-start runs set ``warmup_used=False`` and
        ``warmup_before_utc=None``.
        """
        target_kind = forecast_run.spec.target
        if forecast_run.spec.panel_id != panel.spec.panel_id:
            raise ValueError(
                f"ForecastRun panel_id ({forecast_run.spec.panel_id!r}) does not match "
                f"panel.spec.panel_id ({panel.spec.panel_id!r})"
            )
        if target_kind not in panel.targets:
            raise ValueError(
                f"Target {target_kind!r} not found in panel {panel.spec.panel_id!r}"
            )

        warmup_utc = (
            _ensure_utc(warmup_before_utc, "warmup_before_utc")
            if warmup_before_utc is not None
            else None
        )
        ts_to_pos = _build_panel_time_index(panel)
        symbol_to_idx = {sym: idx for idx, sym in enumerate(panel.spec.symbols)}
        cal_index = _build_calendar_index(calendar)
        target_matrix = panel.targets[target_kind]
        invalid_bits = _invalid_hygiene_bits(target_kind)

        n_assets = len(panel.spec.symbols)
        n_bars = len(ts_to_pos)
        if target_matrix.shape != (n_assets, n_bars):
            raise ValueError(
                f"Panel target {target_kind!r} shape {target_matrix.shape} does not match "
                f"({n_assets}, {n_bars})"
            )
        if panel.hygiene.shape != (n_assets, n_bars):
            raise ValueError(
                f"Panel hygiene shape {panel.hygiene.shape} does not match ({n_assets}, {n_bars})"
            )

        for bundle in forecast_run.bundles:
            if bundle.panel_id != panel.spec.panel_id:
                raise ValueError(
                    f"Bundle panel_id ({bundle.panel_id!r}) does not match "
                    f"panel.spec.panel_id ({panel.spec.panel_id!r})"
                )
            if bundle.target_kind != target_kind:
                raise ValueError(
                    f"Bundle target_kind ({bundle.target_kind!r}) does not match "
                    f"forecast_run.spec.target ({target_kind!r})"
                )
            missing_syms = [s for s in bundle.symbols if s not in symbol_to_idx]
            if missing_syms:
                raise ValueError(
                    f"Bundle symbols {missing_syms} not present in panel {panel.spec.panel_id!r}"
                )

        active_calibrator = calibrator.clone_fresh()
        ordered_bundles = sorted(forecast_run.bundles, key=lambda b: b.origin_ts)

        # Min-heap ordered by (settlement_ts, origin_ts, horizon_step, seq) so pending
        # outcomes are flushed strictly once target_hour + 1h <= current origin_ts.
        pending_heap: list[
            tuple[datetime, datetime, int, int, datetime, tuple[str, ...], str]
        ] = []
        seq = 0
        warmup_bundle_count = 0
        output_bundles: list[CalibratedBundle] = []

        for bundle in ordered_bundles:
            origin_utc = bundle.origin_ts

            while pending_heap and pending_heap[0][0] <= origin_utc:
                _, p_origin, p_h, _, p_target_hour, p_symbols, p_regime = heapq.heappop(
                    pending_heap
                )
                realized, hygiene_ok = _resolve_settled_targets(
                    target_hour=p_target_hour,
                    symbols=p_symbols,
                    ts_to_pos=ts_to_pos,
                    symbol_to_idx=symbol_to_idx,
                    target_matrix=target_matrix,
                    hygiene_matrix=panel.hygiene,
                    invalid_bits=invalid_bits,
                )
                active_calibrator.observe(
                    SettledOutcome(
                        origin_ts=p_origin,
                        target_hour=p_target_hour,
                        horizon_step=p_h,
                        symbols=p_symbols,
                        realized=realized,
                        hygiene_ok=hygiene_ok,
                        regime_bucket=p_regime,
                    )
                )

            target_hours_dt = tuple(_dt64_to_utc_datetime(th) for th in bundle.target_hours)
            horizon_regimes = tuple(
                _resolve_regime_bucket_indexed(th, cal_index, origin_utc)
                for th in target_hours_dt
            )
            cal_bundle = active_calibrator.calibrate(bundle, horizon_regimes=horizon_regimes)

            for h_idx, target_dt in enumerate(target_hours_dt):
                horizon_step = h_idx + 1
                settlement_ts = target_dt + timedelta(hours=1)
                heapq.heappush(
                    pending_heap,
                    (
                        settlement_ts,
                        origin_utc,
                        horizon_step,
                        seq,
                        target_dt,
                        bundle.symbols,
                        horizon_regimes[h_idx],
                    ),
                )
                seq += 1

            if warmup_utc is None:
                if cal_bundle.warmup_used:
                    cal_bundle = replace(cal_bundle, warmup_used=False)
                output_bundles.append(cal_bundle)
            elif origin_utc < warmup_utc:
                warmup_bundle_count += 1
            else:
                used_warmup = warmup_bundle_count > 0
                if cal_bundle.warmup_used != used_warmup:
                    cal_bundle = replace(cal_bundle, warmup_used=used_warmup)
                output_bundles.append(cal_bundle)

        effective_warmup_utc = (
            warmup_utc if (warmup_utc is not None and warmup_bundle_count > 0) else None
        )
        return CalibratedRun(
            forecast_run=forecast_run,
            policy_name=active_calibrator.name,
            warmup_before_utc=effective_warmup_utc,
            bundles=tuple(output_bundles),
        )
