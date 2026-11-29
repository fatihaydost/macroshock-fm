"""Causal rolling forecast runner, Seam 3 Forecaster protocol, and OriginSchedule."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from macroshock.forecasting._checkpoint import (
    build_checkpoint_meta,
    compute_cell_id,
    datetime_to_epoch_us,
    load_checkpoint,
    save_checkpoint_atomic,
)
from macroshock.market_panel import (
    CausalWindow,
    CovariateEncoder,
    LeakageRegime,
    MacroCalendar,
    PanelDataset,
    TargetKind,
    UnderfillPolicy,
    extract_window,
)
from macroshock.market_panel.encoders import _datetime_to_epoch_seconds
from macroshock.market_panel.feeds import ensure_utc_datetime

LicenseTag = Literal["APACHE_2_0", "NON_COMMERCIAL_RESEARCH_ONLY"]

DEFAULT_QUANTILES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

_VALID_LICENSE_TAGS: frozenset[str] = frozenset({"APACHE_2_0", "NON_COMMERCIAL_RESEARCH_ONLY"})
_VALID_LEAKAGE_REGIMES: frozenset[str] = frozenset(
    {"STRICT_POST_CUTOFF", "PRE_CUTOFF_CONTAMINATION_FLAGGED", "LIVE_PREREGISTERED"}
)
_VALID_UNDERFILL_POLICIES: frozenset[str] = frozenset({"strict", "truncate_and_record"})
_VALID_TARGETS: frozenset[str] = frozenset(
    {"log_rv_gk", "log_rv_parkinson", "ilar_gk", "ilar_parkinson"}
)
_EPOCH_UTC: datetime = datetime(1970, 1, 1, 0, 0, tzinfo=UTC)


class NonFiniteForecastError(ValueError):
    """Raised when a Forecaster emits NaN or infinite quantile predictions."""


def validate_quantiles(quantiles: Sequence[float]) -> tuple[float, ...]:
    """Validate and canonicalize a strictly increasing quantile sequence in (0, 1)."""
    if len(quantiles) == 0:
        raise ValueError("quantiles must be non-empty")
    parsed: list[float] = []
    for q in quantiles:
        if isinstance(q, bool):
            raise ValueError(f"quantile must be a float in (0, 1), got bool {q!r}")
        qf = float(q)
        if not math.isfinite(qf) or not (0.0 < qf < 1.0):
            raise ValueError(f"Each quantile must be finite and strictly in (0, 1), got {q!r}")
        if parsed and qf <= parsed[-1]:
            raise ValueError(f"quantiles must be strictly increasing, got {tuple(quantiles)!r}")
        parsed.append(qf)
    return tuple(parsed)


@dataclass(frozen=True)
class ForecastBundle:
    """Quantile forecast output at one Forecast Origin with explicit license and regime tags."""

    panel_id: str
    origin_ts: datetime
    target_hours: np.ndarray
    symbols: tuple[str, ...]
    target_kind: TargetKind
    quantiles: tuple[float, ...]
    values: np.ndarray
    forecaster_name: str
    license_tag: LicenseTag
    leakage_regime: LeakageRegime
    crossing_fixed_count: int
    underfilled: bool
    actual_context_len: int

    def __post_init__(self) -> None:
        origin_utc = ensure_utc_datetime(self.origin_ts, "origin_ts")
        if self.license_tag not in _VALID_LICENSE_TAGS:
            raise ValueError(
                f"Unsupported license_tag {self.license_tag!r}; "
                f"expected one of {sorted(_VALID_LICENSE_TAGS)}"
            )
        if self.leakage_regime not in _VALID_LEAKAGE_REGIMES:
            raise ValueError(
                f"Unsupported leakage_regime {self.leakage_regime!r}; "
                f"expected one of {sorted(_VALID_LEAKAGE_REGIMES)}"
            )
        if not self.symbols:
            raise ValueError("ForecastBundle.symbols must be non-empty")
        if self.target_kind not in _VALID_TARGETS:
            raise ValueError(
                f"Unsupported target_kind {self.target_kind!r}; "
                f"expected one of {sorted(_VALID_TARGETS)}"
            )
        quantiles = validate_quantiles(self.quantiles)

        th_raw = np.asarray(self.target_hours)
        if th_raw.ndim != 1 or len(th_raw) == 0 or not np.issubdtype(th_raw.dtype, np.datetime64):
            raise ValueError("ForecastBundle.target_hours must be a non-empty 1D datetime64 array")
        th_s = th_raw.astype("datetime64[s]")
        if bool(np.any(np.isnat(th_s))):
            raise ValueError("ForecastBundle.target_hours must not contain NaT values")

        values = np.asarray(self.values, dtype=np.float64)
        expected_shape = (len(self.symbols), len(th_s), len(quantiles))
        if values.shape != expected_shape:
            raise ValueError(
                f"ForecastBundle.values shape {values.shape} does not match "
                f"expected (A, H, Q) = {expected_shape}"
            )
        if (
            isinstance(self.crossing_fixed_count, bool)
            or not isinstance(self.crossing_fixed_count, int)
            or self.crossing_fixed_count < 0
        ):
            raise ValueError(
                f"crossing_fixed_count must be an int >= 0, got {self.crossing_fixed_count!r}"
            )
        if (
            isinstance(self.actual_context_len, bool)
            or not isinstance(self.actual_context_len, int)
            or self.actual_context_len < 0
        ):
            raise ValueError(
                f"actual_context_len must be an int >= 0, got {self.actual_context_len!r}"
            )

        object.__setattr__(self, "origin_ts", origin_utc)
        object.__setattr__(self, "target_hours", th_s)
        object.__setattr__(self, "quantiles", quantiles)
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class ExperimentCellSpec:
    """Specification of one reproducible forecasting experiment cell."""

    panel_id: str
    target: TargetKind
    context_len: int | None
    horizon: int
    encoder: CovariateEncoder
    underfill_policy: UnderfillPolicy = "strict"
    max_ffill_bars: int = 24

    def __post_init__(self) -> None:
        if not self.panel_id:
            raise ValueError("ExperimentCellSpec.panel_id must be non-empty")
        if self.target not in _VALID_TARGETS:
            raise ValueError(
                f"Unsupported ExperimentCellSpec.target {self.target!r}; "
                f"expected one of {sorted(_VALID_TARGETS)}"
            )
        if self.context_len is not None and (
            isinstance(self.context_len, bool)
            or not isinstance(self.context_len, int)
            or self.context_len < 1
        ):
            raise ValueError(
                f"ExperimentCellSpec.context_len must be None or int >= 1, got {self.context_len!r}"
            )
        if (
            isinstance(self.horizon, bool)
            or not isinstance(self.horizon, int)
            or self.horizon < 1
        ):
            raise ValueError(f"ExperimentCellSpec.horizon must be int >= 1, got {self.horizon!r}")
        if self.underfill_policy not in _VALID_UNDERFILL_POLICIES:
            raise ValueError(
                f"Unsupported underfill_policy {self.underfill_policy!r}; "
                f"expected one of {sorted(_VALID_UNDERFILL_POLICIES)}"
            )
        if (
            isinstance(self.max_ffill_bars, bool)
            or not isinstance(self.max_ffill_bars, int)
            or self.max_ffill_bars < 0
        ):
            raise ValueError(
                f"ExperimentCellSpec.max_ffill_bars must be int >= 0, got {self.max_ffill_bars!r}"
            )


@dataclass(frozen=True)
class EventAnchorGrid:
    """OriginSchedule selecting Shock Hours + local neighbors + deterministic calm controls."""

    start_utc: datetime
    end_utc: datetime
    neighbor_offsets: tuple[int, ...] = (-1, 0, 1, 2)
    calm_sample_size: int = 80
    seed: int = 42

    def __post_init__(self) -> None:
        start = ensure_utc_datetime(self.start_utc, "start_utc")
        end = ensure_utc_datetime(self.end_utc, "end_utc")
        if end <= start:
            raise ValueError(f"end_utc ({end.isoformat()}) must be strictly after start_utc")

        offsets: list[int] = []
        for off in self.neighbor_offsets:
            if isinstance(off, bool) or not isinstance(off, int):
                raise ValueError(f"neighbor_offsets must contain ints, got {off!r}")
            offsets.append(off)
        if (
            isinstance(self.calm_sample_size, bool)
            or not isinstance(self.calm_sample_size, int)
            or self.calm_sample_size < 0
        ):
            raise ValueError(
                f"calm_sample_size must be an int >= 0, got {self.calm_sample_size!r}"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an int, got {self.seed!r}")

        object.__setattr__(self, "start_utc", start)
        object.__setattr__(self, "end_utc", end)
        object.__setattr__(self, "neighbor_offsets", tuple(offsets))


@dataclass(frozen=True)
class DenseContiguousGrid:
    """OriginSchedule selecting every active panel bar in [start_utc, end_utc)."""

    start_utc: datetime
    end_utc: datetime

    def __post_init__(self) -> None:
        start = ensure_utc_datetime(self.start_utc, "start_utc")
        end = ensure_utc_datetime(self.end_utc, "end_utc")
        if end <= start:
            raise ValueError(f"end_utc ({end.isoformat()}) must be strictly after start_utc")
        object.__setattr__(self, "start_utc", start)
        object.__setattr__(self, "end_utc", end)


@dataclass(frozen=True)
class LiveOrigin:
    """OriginSchedule selecting a single Forecast Origin tagged LIVE_PREREGISTERED."""

    origin_ts: datetime

    def __post_init__(self) -> None:
        origin = ensure_utc_datetime(self.origin_ts, "origin_ts")
        object.__setattr__(self, "origin_ts", origin)


OriginSchedule = EventAnchorGrid | DenseContiguousGrid | LiveOrigin


@dataclass(frozen=True)
class ForecastRun:
    """Ordered, auditable collection of ForecastBundles produced by one experiment cell."""

    cell_id: str
    spec: ExperimentCellSpec
    forecaster_name: str
    license_tag: LicenseTag
    bundles: tuple[ForecastBundle, ...]


@runtime_checkable
class Forecaster(Protocol):
    """Seam 3 protocol for strictly causal forecasters (NO public fit(), ADR-0003)."""

    @property
    def name(self) -> str: ...

    @property
    def license_tag(self) -> LicenseTag: ...

    def forecast_batch(
        self,
        windows: Sequence[CausalWindow],
        *,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> list[ForecastBundle]: ...


def _epoch_seconds_to_datetime(epoch_s: int) -> datetime:
    return _EPOCH_UTC + timedelta(seconds=int(epoch_s))


def _serialize_schedule(schedule: OriginSchedule) -> dict[str, Any]:
    if isinstance(schedule, EventAnchorGrid):
        return {
            "kind": "EventAnchorGrid",
            "start_utc": schedule.start_utc.isoformat(),
            "end_utc": schedule.end_utc.isoformat(),
            "neighbor_offsets": list(schedule.neighbor_offsets),
            "calm_sample_size": schedule.calm_sample_size,
            "seed": schedule.seed,
        }
    if isinstance(schedule, DenseContiguousGrid):
        return {
            "kind": "DenseContiguousGrid",
            "start_utc": schedule.start_utc.isoformat(),
            "end_utc": schedule.end_utc.isoformat(),
        }
    if isinstance(schedule, LiveOrigin):
        return {
            "kind": "LiveOrigin",
            "origin_ts": schedule.origin_ts.isoformat(),
        }
    raise TypeError(f"Unsupported OriginSchedule: {type(schedule)!r}")


def resolve_origin_schedule(
    panel: PanelDataset,
    *,
    calendar: MacroCalendar,
    schedule: OriginSchedule,
) -> tuple[datetime, ...]:
    """Resolve an OriginSchedule into strictly ascending, deduplicated UTC Forecast Origins."""
    if isinstance(schedule, LiveOrigin):
        return (schedule.origin_ts,)

    ts_raw = np.asarray(panel.timestamps_utc)
    if ts_raw.ndim != 1 or not np.issubdtype(ts_raw.dtype, np.datetime64):
        raise ValueError("PanelDataset.timestamps_utc must be a 1D datetime64 array")
    ts_s = ts_raw.astype("datetime64[s]")
    if len(ts_s) > 0 and bool(np.any(np.isnat(ts_s))):
        raise ValueError("PanelDataset.timestamps_utc must not contain NaT values")
    ts_secs = ts_s.astype(np.int64)
    if len(ts_secs) > 1 and bool(np.any(ts_secs[1:] <= ts_secs[:-1])):
        raise ValueError("PanelDataset.timestamps_utc must be strictly monotonically increasing")

    if isinstance(schedule, DenseContiguousGrid):
        start_sec = _datetime_to_epoch_seconds(schedule.start_utc)
        end_sec = _datetime_to_epoch_seconds(schedule.end_utc)
        in_range = ts_secs[(ts_secs >= start_sec) & (ts_secs < end_sec)]
        return tuple(_epoch_seconds_to_datetime(int(sec)) for sec in in_range)

    if isinstance(schedule, EventAnchorGrid):
        start_sec = _datetime_to_epoch_seconds(schedule.start_utc)
        end_sec = _datetime_to_epoch_seconds(schedule.end_utc)
        in_range_secs = ts_secs[(ts_secs >= start_sec) & (ts_secs < end_sec)]
        if len(in_range_secs) == 0:
            return ()
        in_range_set = {int(sec) for sec in in_range_secs}

        all_event_shock_secs = np.array(
            sorted({_datetime_to_epoch_seconds(ev.shock_hour) for ev in calendar.events}),
            dtype=np.int64,
        )

        event_anchor_secs: set[int] = set()
        for shock_sec in all_event_shock_secs:
            shock_int = int(shock_sec)
            if start_sec <= shock_int < end_sec:
                for offset in schedule.neighbor_offsets:
                    candidate = shock_int + offset * 3600
                    if candidate in in_range_set:
                        event_anchor_secs.add(candidate)

        if len(all_event_shock_secs) == 0:
            is_calm = np.ones(len(in_range_secs), dtype=bool)
        else:
            idx = np.searchsorted(all_event_shock_secs, in_range_secs)
            right_idx = np.minimum(idx, len(all_event_shock_secs) - 1)
            left_idx = np.maximum(idx - 1, 0)
            dist_right = np.where(
                idx < len(all_event_shock_secs),
                np.abs(all_event_shock_secs[right_idx] - in_range_secs),
                np.iinfo(np.int64).max,
            )
            dist_left = np.where(
                idx > 0,
                np.abs(in_range_secs - all_event_shock_secs[left_idx]),
                np.iinfo(np.int64).max,
            )
            min_dist = np.minimum(dist_left, dist_right)
            # Calm anchors must be strictly > |2|h (> 7200s) away from every event in calendar.
            is_calm = min_dist > 2 * 3600

        if event_anchor_secs:
            not_event_anchor = np.array(
                [int(sec) not in event_anchor_secs for sec in in_range_secs],
                dtype=bool,
            )
            is_calm &= not_event_anchor

        calm_candidates = in_range_secs[is_calm]
        if schedule.calm_sample_size == 0 or len(calm_candidates) == 0:
            chosen_calm: set[int] = set()
        elif len(calm_candidates) <= schedule.calm_sample_size:
            chosen_calm = {int(sec) for sec in calm_candidates}
        else:
            rng = np.random.default_rng(schedule.seed)
            chosen_idx = rng.choice(
                len(calm_candidates),
                size=schedule.calm_sample_size,
                replace=False,
            )
            chosen_calm = {int(calm_candidates[int(i)]) for i in chosen_idx}

        selected_secs = sorted(event_anchor_secs | chosen_calm)
        return tuple(_epoch_seconds_to_datetime(sec) for sec in selected_secs)

    raise TypeError(f"Unsupported OriginSchedule: {type(schedule)!r}")


def _sanitize_bundle(
    bundle: ForecastBundle,
    *,
    window: CausalWindow,
    expected_quantiles: tuple[float, ...],
    forecaster: Forecaster,
) -> ForecastBundle:
    """Verify bundle contract, reject NaN/inf, and repair crossed quantiles deterministically."""
    if bundle.panel_id != window.panel_id:
        raise ValueError(
            f"Bundle panel_id {bundle.panel_id!r} does not match window {window.panel_id!r}"
        )
    if bundle.origin_ts != window.origin_ts:
        raise ValueError(
            f"Bundle origin_ts {bundle.origin_ts.isoformat()} does not match "
            f"window {window.origin_ts.isoformat()}"
        )
    if not np.array_equal(bundle.target_hours, window.target_hours):
        raise ValueError("Bundle target_hours does not match window target_hours")
    if bundle.symbols != window.symbols:
        raise ValueError("Bundle symbols does not match window symbols")
    if bundle.target_kind != window.target_kind:
        raise ValueError("Bundle target_kind does not match window target_kind")
    if bundle.quantiles != expected_quantiles:
        raise ValueError(
            f"Bundle quantiles {bundle.quantiles!r} does not match expected {expected_quantiles!r}"
        )
    if bundle.forecaster_name != forecaster.name:
        raise ValueError(
            f"Bundle forecaster_name {bundle.forecaster_name!r} does not match {forecaster.name!r}"
        )
    if bundle.license_tag != forecaster.license_tag:
        raise ValueError(
            f"Bundle license_tag {bundle.license_tag!r} does not match {forecaster.license_tag!r}"
        )
    if bundle.leakage_regime != window.leakage_regime:
        raise ValueError(
            f"Bundle leakage_regime {bundle.leakage_regime!r} does not match "
            f"window {window.leakage_regime!r}"
        )
    if bundle.underfilled != window.underfilled:
        raise ValueError("Bundle underfilled flag does not match window")
    if bundle.actual_context_len != window.actual_context_len:
        raise ValueError("Bundle actual_context_len does not match window")

    values = np.asarray(bundle.values, dtype=np.float64)
    if not bool(np.all(np.isfinite(values))):
        raise NonFiniteForecastError(
            f"Forecaster {forecaster.name!r} emitted non-finite values at "
            f"origin_ts={window.origin_ts.isoformat()}"
        )

    if values.shape[-1] > 1:
        crossed_rows = np.any(np.diff(values, axis=-1) < 0.0, axis=-1)
        fixed_now = int(np.sum(crossed_rows))
    else:
        fixed_now = 0

    repaired_values = np.maximum.accumulate(values, axis=-1) if fixed_now > 0 else values.copy()

    return ForecastBundle(
        panel_id=bundle.panel_id,
        origin_ts=bundle.origin_ts,
        target_hours=bundle.target_hours.copy(),
        symbols=bundle.symbols,
        target_kind=bundle.target_kind,
        quantiles=bundle.quantiles,
        values=repaired_values,
        forecaster_name=bundle.forecaster_name,
        license_tag=bundle.license_tag,
        leakage_regime=bundle.leakage_regime,
        crossing_fixed_count=bundle.crossing_fixed_count + fixed_now,
        underfilled=bundle.underfilled,
        actual_context_len=bundle.actual_context_len,
    )


def run_rolling_forecasts(
    panel: PanelDataset,
    *,
    calendar: MacroCalendar,
    forecaster: Forecaster,
    spec: ExperimentCellSpec,
    schedule: OriginSchedule,
    checkpoint_dir: Path | None = None,
    chunk_size: int = 16,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> ForecastRun:
    """Execute a causal rolling forecast sweep with optional atomic Parquet/JSON checkpointing."""
    if spec.panel_id != panel.spec.panel_id:
        raise ValueError(
            f"ExperimentCellSpec.panel_id ({spec.panel_id!r}) does not match "
            f"panel.spec.panel_id ({panel.spec.panel_id!r})"
        )
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be an int >= 1, got {chunk_size!r}")
    if forecaster.license_tag not in _VALID_LICENSE_TAGS:
        raise ValueError(f"Unsupported forecaster license_tag {forecaster.license_tag!r}")

    canonical_quantiles = validate_quantiles(quantiles)
    origins = resolve_origin_schedule(panel, calendar=calendar, schedule=schedule)
    live_mode = isinstance(schedule, LiveOrigin)
    schedule_payload = _serialize_schedule(schedule)

    cell_id = compute_cell_id(
        panel_id=spec.panel_id,
        target=spec.target,
        context_len=spec.context_len,
        horizon=spec.horizon,
        encoder=spec.encoder,
        underfill_policy=spec.underfill_policy,
        max_ffill_bars=spec.max_ffill_bars,
        forecaster_name=forecaster.name,
        license_tag=forecaster.license_tag,
        panel_fingerprint=panel.fingerprint,
        calendar=calendar,
        schedule_payload=schedule_payload,
        quantiles=canonical_quantiles,
    )

    completed: dict[datetime, ForecastBundle] = {}
    if checkpoint_dir is not None:
        base_meta = build_checkpoint_meta(
            cell_id=cell_id,
            panel_id=panel.spec.panel_id,
            panel_fingerprint=panel.fingerprint,
            symbols=panel.spec.symbols,
            target_kind=spec.target,
            context_len=spec.context_len,
            horizon=spec.horizon,
            encoder=spec.encoder,
            underfill_policy=spec.underfill_policy,
            max_ffill_bars=spec.max_ffill_bars,
            forecaster_name=forecaster.name,
            license_tag=forecaster.license_tag,
            quantiles=canonical_quantiles,
            schedule_payload=schedule_payload,
            total_origins=len(origins),
            completed_origins=(),
        )
        loaded = load_checkpoint(
            checkpoint_dir,
            cell_id=cell_id,
            expected_meta=base_meta,
            bundle_factory=ForecastBundle,
        )
        origin_set = set(origins)
        unexpected = [ts for ts in loaded if ts not in origin_set]
        if unexpected:
            raise ValueError(
                f"Checkpoint for cell_id={cell_id!r} contains unexpected origins not in schedule"
            )
        completed.update(loaded)

    remaining_origins = [ts for ts in origins if ts not in completed]

    for start_idx in range(0, len(remaining_origins), chunk_size):
        chunk_origins = remaining_origins[start_idx : start_idx + chunk_size]
        windows = [
            extract_window(
                panel,
                origin_ts=origin_ts,
                target=spec.target,
                context_len=spec.context_len,
                horizon=spec.horizon,
                calendar=calendar,
                encoder=spec.encoder,
                underfill_policy=spec.underfill_policy,
                max_ffill_bars=spec.max_ffill_bars,
                live_mode=live_mode,
            )
            for origin_ts in chunk_origins
        ]

        raw_bundles = forecaster.forecast_batch(windows, quantiles=canonical_quantiles)
        if len(raw_bundles) != len(windows):
            raise ValueError(
                f"Forecaster {forecaster.name!r} returned {len(raw_bundles)} bundles "
                f"for {len(windows)} windows"
            )

        for win, raw_bundle in zip(windows, raw_bundles, strict=True):
            sanitized = _sanitize_bundle(
                raw_bundle,
                window=win,
                expected_quantiles=canonical_quantiles,
                forecaster=forecaster,
            )
            completed[win.origin_ts] = sanitized

        if checkpoint_dir is not None:
            ordered_so_far = [
                completed[ts]
                for ts in sorted(completed, key=datetime_to_epoch_us)
            ]
            meta = build_checkpoint_meta(
                cell_id=cell_id,
                panel_id=panel.spec.panel_id,
                panel_fingerprint=panel.fingerprint,
                symbols=panel.spec.symbols,
                target_kind=spec.target,
                context_len=spec.context_len,
                horizon=spec.horizon,
                encoder=spec.encoder,
                underfill_policy=spec.underfill_policy,
                max_ffill_bars=spec.max_ffill_bars,
                forecaster_name=forecaster.name,
                license_tag=forecaster.license_tag,
                quantiles=canonical_quantiles,
                schedule_payload=schedule_payload,
                total_origins=len(origins),
                completed_origins=[b.origin_ts for b in ordered_so_far],
            )
            save_checkpoint_atomic(
                checkpoint_dir,
                cell_id=cell_id,
                bundles=ordered_so_far,
                meta=meta,
            )

    if (
        checkpoint_dir is not None
        and len(origins) == 0
        and not (Path(checkpoint_dir) / f"{cell_id}.meta.json").exists()
    ):
        empty_meta = build_checkpoint_meta(
            cell_id=cell_id,
            panel_id=panel.spec.panel_id,
            panel_fingerprint=panel.fingerprint,
            symbols=panel.spec.symbols,
            target_kind=spec.target,
            context_len=spec.context_len,
            horizon=spec.horizon,
            encoder=spec.encoder,
            underfill_policy=spec.underfill_policy,
            max_ffill_bars=spec.max_ffill_bars,
            forecaster_name=forecaster.name,
            license_tag=forecaster.license_tag,
            quantiles=canonical_quantiles,
            schedule_payload=schedule_payload,
            total_origins=0,
            completed_origins=(),
        )
        save_checkpoint_atomic(
            checkpoint_dir,
            cell_id=cell_id,
            bundles=(),
            meta=empty_meta,
        )

    ordered_bundles = tuple(completed[ts] for ts in origins)
    return ForecastRun(
        cell_id=cell_id,
        spec=spec,
        forecaster_name=forecaster.name,
        license_tag=forecaster.license_tag,
        bundles=ordered_bundles,
    )
