"""Deep Module 4: Cryptographic bar-open preregistration locks and post-settlement scorecards."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np

from macroshock.calibration import CalibratedBundle
from macroshock.calibration._metrics import pinball_loss
from macroshock.forecasting import ForecastBundle, LicenseTag, NonFiniteForecastError
from macroshock.market_panel import (
    HygieneFlag,
    MacroCalendar,
    MacroEvent,
    PanelDataset,
    TargetKind,
)
from macroshock.market_panel.feeds import ensure_utc_datetime
from macroshock.preregister._crypto import (
    LOCK_SCHEMA_VERSION,
    SCORECARD_SCHEMA_VERSION,
    atomic_write_bytes_exclusive,
    atomic_write_bytes_replace,
    canonical_json_bytes,
    format_sha256_sidecar,
    format_utc_iso,
    parse_utc_iso,
    sanitize_lock_component,
    sha256_hex,
    verify_lock_digest,
)

Clock = Callable[[], datetime]

LICENSE_NOTICE_NON_COMMERCIAL: str = (
    "timesfm-non-commercial-license-v1.0 — static research benchmark record only"
)
LICENSE_NOTICE_APACHE: str = "Apache-2.0 — static research benchmark record"

_TRAILING_CALM_HOURS: int = 20 * 24  # Trailing 20-day (480-hour) calm baseline
_QUANTILE_MATCH_ATOL: float = 1e-9
_EPOCH_UTC: datetime = datetime(1970, 1, 1, 0, 0, tzinfo=UTC)
_VALID_TARGETS: frozenset[str] = frozenset(
    {"log_rv_gk", "log_rv_parkinson", "ilar_gk", "ilar_parkinson"}
)
_RV_INVALID_BITS: np.uint16 = np.uint16(
    HygieneFlag.BAD_OHLC | HygieneFlag.ROLL_GAP | HygieneFlag.MISSING
)
_ILAR_INVALID_BITS: np.uint16 = np.uint16(
    HygieneFlag.BAD_OHLC | HygieneFlag.ROLL_GAP | HygieneFlag.MISSING | HygieneFlag.ZERO_VOLUME
)


class LateSealError(ValueError):
    """Raised when seal_lock() is called at or after event.shock_hour (ADR-0005)."""


class ClockSkewError(ValueError):
    """Raised when clock() precedes bundle.origin_ts during seal_lock() (ADR-0005)."""


class TargetEventMismatchError(ValueError):
    """Raised when horizon_step, bundle target_hours, and MacroEvent timestamps do not align."""


class LockAlreadyExistsError(FileExistsError):
    """Raised when a deterministic <lock_id>.json or .sha256 already exists (never overwrite)."""


class TamperedLockError(ValueError):
    """Raised when a lock JSON fails SHA-256 verification or internal integrity checks."""


class UnsettledTargetError(ValueError):
    """Raised when score_lock() runs before bar settlement or before panel contains target_hour."""


def utc_now() -> datetime:
    """Production Seam 4 Clock returning current timezone-aware UTC time."""
    return datetime.now(UTC)


@dataclass(frozen=True)
class FrozenClock:
    """Deterministic Seam 4 Clock adapter pinned to a fixed UTC timestamp."""

    current_utc: datetime

    def __post_init__(self) -> None:
        normalized = ensure_utc_datetime(self.current_utc, "current_utc")
        object.__setattr__(self, "current_utc", normalized)

    def __call__(self) -> datetime:
        return self.current_utc


@dataclass(frozen=True)
class LockReceipt:
    """Immutable receipt returned after atomically sealing a bar-open Preregistered Lock."""

    lock_id: str
    lock_path: Path
    digest_path: Path
    sha256: str
    event_id: str
    panel_id: str
    target_kind: TargetKind
    target_hour: datetime
    horizon_step: int
    sealed_at: datetime
    license_tag: LicenseTag


@dataclass(frozen=True)
class AssetLockOutcome:
    """Post-settlement realization and scoring diagnostics for one symbol in a lock."""

    symbol: str
    realized: float
    q10: float
    q50: float
    q90: float
    hit_q90: bool
    pinball_q90: float
    shock_ratio: float
    hygiene_ok: bool


@dataclass(frozen=True)
class LockScorecard:
    """Immutable post-settlement verification and per-asset audit for one Preregistered Lock."""

    lock_id: str
    sha256_verified: bool
    sealed_before_target: bool
    event_id: str
    target_hour: datetime
    scored_at: datetime
    scorecard_path: Path
    per_asset: Mapping[str, AssetLockOutcome]


def _dt64_to_utc_datetime(value: np.datetime64) -> datetime:
    arr = np.asarray(value, dtype="datetime64[s]")
    if bool(np.isnat(arr)):
        raise ValueError("Timestamp must not be NaT")
    epoch_s = int(arr.astype(np.int64))
    return _EPOCH_UTC + timedelta(seconds=epoch_s)


def _datetime_to_exact_epoch_s(dt: datetime) -> int | None:
    utc_dt = dt.astimezone(UTC)
    if utc_dt.microsecond != 0:
        return None
    return int((utc_dt - _EPOCH_UTC) // timedelta(seconds=1))


def _find_quantile_index(quantiles: tuple[float, ...], target_level: float) -> int:
    for idx, q in enumerate(quantiles):
        if math.isclose(q, target_level, abs_tol=_QUANTILE_MATCH_ATOL):
            return idx
    raise ValueError(
        f"Required quantile level {target_level:.4g} not found in bundle.quantiles={quantiles!r}"
    )


def _license_notice_for(license_tag: LicenseTag) -> str:
    if license_tag == "NON_COMMERCIAL_RESEARCH_ONLY":
        return LICENSE_NOTICE_NON_COMMERCIAL
    return LICENSE_NOTICE_APACHE


def _invalid_hygiene_bits(target_kind: TargetKind) -> np.uint16:
    if target_kind in ("ilar_gk", "ilar_parkinson"):
        return _ILAR_INVALID_BITS
    return _RV_INVALID_BITS


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _build_lock_id(
    *,
    event_id: str,
    panel_id: str,
    target_kind: str,
    forecaster_name: str,
    actual_context_len: int,
    policy_name: str,
    horizon_step: int,
) -> str:
    event_seg = sanitize_lock_component(event_id, "event.event_id")
    panel_seg = sanitize_lock_component(panel_id, "bundle.panel_id")
    target_seg = sanitize_lock_component(target_kind, "bundle.target_kind")
    forecaster_seg = sanitize_lock_component(forecaster_name, "bundle.forecaster_name")
    ctx_seg = sanitize_lock_component(f"ctx{actual_context_len}", "ctx_tag")
    policy_seg = sanitize_lock_component(policy_name, "policy_name")
    return (
        f"{event_seg}__{panel_seg}__{target_seg}__{forecaster_seg}"
        f"__{ctx_seg}__{policy_seg}__h{horizon_step}"
    )


def _derive_lock_stem(lock_path: Path) -> str:
    if lock_path.name.endswith(".json"):
        return lock_path.name[:-5]
    return lock_path.stem


def _verify_and_parse_lock(lock_path: Path) -> tuple[dict[str, Any], str]:
    """Verify SHA-256 sidecar and internal ADR-0005 lock invariants; raise TamperedLockError."""
    if not lock_path.exists():
        raise FileNotFoundError(f"Lock file does not exist: {lock_path}")

    base = _derive_lock_stem(lock_path)
    digest_path = lock_path.parent / f"{base}.sha256"

    try:
        raw_bytes, actual_sha256 = verify_lock_digest(lock_path, digest_path)
    except (OSError, ValueError) as exc:
        raise TamperedLockError(f"Lock integrity check failed for {lock_path.name}: {exc}") from exc

    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TamperedLockError(f"Lock JSON is malformed for {lock_path.name}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise TamperedLockError(f"Lock JSON root must be an object in {lock_path.name}")

    required_keys = (
        "schema_version",
        "lock_id",
        "event_id",
        "panel_id",
        "target_kind",
        "origin_ts_utc",
        "target_hour_utc",
        "event_scheduled_utc",
        "sealed_at_utc",
        "horizon_step",
        "symbols",
        "predictions",
        "license_tag",
        "license_notice",
        "weights_in_repo",
    )
    missing = [key for key in required_keys if key not in parsed]
    if missing:
        raise TamperedLockError(
            f"Lock JSON {lock_path.name} is missing required fields: {missing}"
        )

    if parsed["lock_id"] != base:
        raise TamperedLockError(
            f"Lock JSON lock_id {parsed['lock_id']!r} does not match filename stem {base!r}"
        )
    if parsed["weights_in_repo"] is not False:
        raise TamperedLockError(
            f"Lock JSON {lock_path.name} violates ADR-0005 weights_in_repo=False invariant"
        )
    horizon_step_val = parsed["horizon_step"]
    if (
        isinstance(horizon_step_val, bool)
        or not isinstance(horizon_step_val, int)
        or horizon_step_val < 1
    ):
        raise TamperedLockError(
            f"Lock JSON {lock_path.name} has invalid horizon_step={horizon_step_val!r}"
        )
    if parsed["license_tag"] not in ("APACHE_2_0", "NON_COMMERCIAL_RESEARCH_ONLY"):
        raise TamperedLockError(
            f"Lock JSON {lock_path.name} has unsupported license_tag={parsed['license_tag']!r}"
        )
    license_notice = parsed["license_notice"]
    if not isinstance(license_notice, str) or not license_notice.strip():
        raise TamperedLockError(
            f"Lock JSON {lock_path.name} has invalid license_notice={license_notice!r}"
        )

    try:
        origin_ts = parse_utc_iso(parsed["origin_ts_utc"], "origin_ts_utc")
        sealed_at = parse_utc_iso(parsed["sealed_at_utc"], "sealed_at_utc")
        target_hour = parse_utc_iso(parsed["target_hour_utc"], "target_hour_utc")
        scheduled_utc = parse_utc_iso(parsed["event_scheduled_utc"], "event_scheduled_utc")
    except ValueError as exc:
        raise TamperedLockError(f"Invalid timestamp in {lock_path.name}: {exc}") from exc

    expected_target_hour = origin_ts + timedelta(hours=horizon_step_val - 1)
    if target_hour != expected_target_hour:
        raise TamperedLockError(
            f"Lock JSON {lock_path.name} violates horizon alignment: "
            f"origin_ts ({origin_ts.isoformat()}) + (h={horizon_step_val} - 1)h "
            f"!= target_hour ({target_hour.isoformat()})"
        )

    bar_close_utc = target_hour + timedelta(hours=1)
    if not (origin_ts <= sealed_at < target_hour <= scheduled_utc < bar_close_utc):
        raise TamperedLockError(
            f"Lock JSON {lock_path.name} violates ADR-0005 bar-open ordering invariant: "
            f"origin={origin_ts.isoformat()}, sealed={sealed_at.isoformat()}, "
            f"target={target_hour.isoformat()}, scheduled={scheduled_utc.isoformat()}"
        )

    predictions = parsed["predictions"]
    symbols = parsed["symbols"]
    if (
        not isinstance(symbols, list)
        or not symbols
        or not all(isinstance(s, str) and bool(s) for s in symbols)
        or len(set(symbols)) != len(symbols)
    ):
        raise TamperedLockError(f"Lock JSON {lock_path.name} has invalid or duplicate symbols list")
    if not isinstance(predictions, Mapping):
        raise TamperedLockError(f"Lock JSON {lock_path.name} has invalid predictions mapping")
    for sym in symbols:
        entry = predictions.get(sym)
        if not isinstance(entry, Mapping):
            raise TamperedLockError(f"Lock JSON {lock_path.name} missing predictions for {sym!r}")
        for q_key in ("q10", "q50", "q90"):
            q_val = entry.get(q_key)
            if (
                isinstance(q_val, bool)
                or not isinstance(q_val, int | float)
                or not math.isfinite(float(q_val))
            ):
                raise TamperedLockError(
                    f"Lock JSON {lock_path.name} has invalid {q_key} for {sym!r}"
                )
        if not (float(entry["q10"]) <= float(entry["q50"]) <= float(entry["q90"])):
            raise TamperedLockError(
                f"Lock JSON {lock_path.name} has non-monotonic quantiles for {sym!r}"
            )

    return parsed, actual_sha256


def seal_lock(
    bundle: ForecastBundle | CalibratedBundle,
    *,
    event: MacroEvent,
    horizon_step: int,
    policy_name: str,
    output_dir: Path,
    clock: Clock = utc_now,
) -> LockReceipt:
    """Seal a bar-open cryptographic Preregistered Lock strictly before event.shock_hour opens.

    Enforces ADR-0005 invariants:
    - ``1 <= horizon_step <= len(bundle.target_hours)`` and
      ``bundle.target_hours[horizon_step - 1] == event.shock_hour`` (else TargetEventMismatchError)
    - ``event.shock_hour <= event.scheduled_utc < event.shock_hour + 1h``
      (else TargetEventMismatchError)
    - ``sealed_at >= bundle.origin_ts`` (else ClockSkewError)
    - ``sealed_at < event.shock_hour`` (else LateSealError)
    - Never overwrites an existing lock or digest file (LockAlreadyExistsError).
    """
    if not isinstance(bundle, (ForecastBundle, CalibratedBundle)):
        raise TypeError(
            "bundle must be a ForecastBundle or CalibratedBundle, "
            f"got {type(bundle)!r}"
        )
    if not isinstance(event, MacroEvent):
        raise TypeError(f"event must be a MacroEvent, got {type(event)!r}")
    if not isinstance(policy_name, str) or not policy_name.strip():
        raise ValueError(f"policy_name must be a non-empty str, got {policy_name!r}")
    clean_policy_name = policy_name.strip()

    if not bundle.symbols or len(set(bundle.symbols)) != len(bundle.symbols):
        raise ValueError(
            f"bundle.symbols must be non-empty with unique symbols, got {bundle.symbols!r}"
        )

    n_horizon = len(bundle.target_hours)
    if (
        isinstance(horizon_step, bool)
        or not isinstance(horizon_step, int)
        or not (1 <= horizon_step <= n_horizon)
    ):
        raise TargetEventMismatchError(
            f"horizon_step must be an int in [1, {n_horizon}], got {horizon_step!r}"
        )

    h_idx = horizon_step - 1
    target_hour = _dt64_to_utc_datetime(bundle.target_hours[h_idx])
    origin_ts = ensure_utc_datetime(bundle.origin_ts, "bundle.origin_ts")
    event_shock = ensure_utc_datetime(event.shock_hour, "event.shock_hour")
    event_scheduled = ensure_utc_datetime(event.scheduled_utc, "event.scheduled_utc")
    event_known_before = ensure_utc_datetime(event.known_before_utc, "event.known_before_utc")

    expected_target_hour = origin_ts + timedelta(hours=horizon_step - 1)
    if target_hour != expected_target_hour:
        raise TargetEventMismatchError(
            f"bundle.target_hours[{h_idx}] ({target_hour.isoformat()}) does not match "
            f"origin_ts + (horizon_step - 1)h ({expected_target_hour.isoformat()})"
        )
    if not (event_shock <= event_scheduled < event_shock + timedelta(hours=1)):
        raise TargetEventMismatchError(
            f"MacroEvent {event.event_id!r} scheduled_utc ({event_scheduled.isoformat()}) "
            f"does not fall inside [shock_hour, shock_hour + 1h) ({event_shock.isoformat()})"
        )
    if target_hour != event_shock:
        raise TargetEventMismatchError(
            f"bundle.target_hours[{h_idx}] ({target_hour.isoformat()}) does not match "
            f"event {event.event_id!r} shock_hour ({event_shock.isoformat()})"
        )

    sealed_at = ensure_utc_datetime(clock(), "clock()")

    if sealed_at < origin_ts:
        raise ClockSkewError(
            f"clock() ({sealed_at.isoformat()}) precedes bundle.origin_ts ({origin_ts.isoformat()})"
        )
    if sealed_at >= event_shock:
        raise LateSealError(
            f"clock() ({sealed_at.isoformat()}) is at or after target shock_hour "
            f"({event_shock.isoformat()}); ADR-0005 requires sealing strictly before bar open"
        )

    slice_values = np.asarray(bundle.values[:, h_idx, :], dtype=np.float64)
    if not bool(np.all(np.isfinite(slice_values))):
        raise NonFiniteForecastError(
            f"Cannot seal lock for {event.event_id!r}: non-finite quantiles at h={horizon_step}"
        )
    if slice_values.shape[-1] > 1 and bool(np.any(slice_values[:, 1:] < slice_values[:, :-1])):
        raise ValueError(
            f"Cannot seal lock for {event.event_id!r}: non-monotonic quantiles at h={horizon_step}"
        )

    q10_idx = _find_quantile_index(bundle.quantiles, 0.10)
    q50_idx = _find_quantile_index(bundle.quantiles, 0.50)
    q90_idx = _find_quantile_index(bundle.quantiles, 0.90)

    lock_id = _build_lock_id(
        event_id=event.event_id,
        panel_id=bundle.panel_id,
        target_kind=bundle.target_kind,
        forecaster_name=bundle.forecaster_name,
        actual_context_len=bundle.actual_context_len,
        policy_name=clean_policy_name,
        horizon_step=horizon_step,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / f"{lock_id}.json"
    digest_path = out_dir / f"{lock_id}.sha256"

    if lock_path.parent.resolve() != out_dir.resolve():
        raise ValueError(f"Derived lock_path {lock_path} escapes output_dir {out_dir}")
    if lock_path.exists() or digest_path.exists():
        raise LockAlreadyExistsError(
            f"Preregistered lock {lock_id!r} already exists in {out_dir}; refusing to overwrite"
        )

    predictions: dict[str, dict[str, Any]] = {}
    for a_idx, sym in enumerate(bundle.symbols):
        row = slice_values[a_idx]
        predictions[sym] = {
            "q10": float(row[q10_idx]),
            "q50": float(row[q50_idx]),
            "q90": float(row[q90_idx]),
            "quantiles": {
                f"{q:.6g}": float(row[q_idx]) for q_idx, q in enumerate(bundle.quantiles)
            },
        }

    is_calibrated = isinstance(bundle, CalibratedBundle)
    payload: dict[str, Any] = {
        "schema_version": LOCK_SCHEMA_VERSION,
        "lock_id": lock_id,
        "bundle_type": "CalibratedBundle" if is_calibrated else "ForecastBundle",
        "event_id": event.event_id,
        "event_family": event.event_family,
        "event_scheduled_utc": format_utc_iso(event_scheduled),
        "event_known_before_utc": format_utc_iso(event_known_before),
        "event_source_ref": event.source_ref,
        "panel_id": bundle.panel_id,
        "target_kind": bundle.target_kind,
        "forecaster_name": bundle.forecaster_name,
        "policy_name": clean_policy_name,
        "calibrator_name": bundle.policy_name if is_calibrated else None,
        "warmup_used": bundle.warmup_used if is_calibrated else False,
        "horizon_step": horizon_step,
        "origin_ts_utc": format_utc_iso(origin_ts),
        "target_hour_utc": format_utc_iso(target_hour),
        "sealed_at_utc": format_utc_iso(sealed_at),
        "actual_context_len": bundle.actual_context_len,
        "underfilled": bundle.underfilled,
        "leakage_regime": bundle.leakage_regime,
        "license_tag": bundle.license_tag,
        "license_notice": _license_notice_for(bundle.license_tag),
        "weights_in_repo": False,
        "quantiles": [float(q) for q in bundle.quantiles],
        "symbols": list(bundle.symbols),
        "predictions": predictions,
    }

    lock_bytes = canonical_json_bytes(payload)
    digest = sha256_hex(lock_bytes)
    sidecar_bytes = format_sha256_sidecar(digest, lock_path.name)

    try:
        atomic_write_bytes_exclusive(lock_path, lock_bytes)
    except FileExistsError as exc:
        raise LockAlreadyExistsError(
            f"Preregistered lock {lock_id!r} already exists at {lock_path}; refusing to overwrite"
        ) from exc

    try:
        atomic_write_bytes_exclusive(digest_path, sidecar_bytes)
    except FileExistsError as exc:
        lock_path.unlink(missing_ok=True)
        raise LockAlreadyExistsError(
            f"Digest sidecar for {lock_id!r} already exists at {digest_path}; refusing to overwrite"
        ) from exc
    except Exception:
        lock_path.unlink(missing_ok=True)
        raise

    return LockReceipt(
        lock_id=lock_id,
        lock_path=lock_path,
        digest_path=digest_path,
        sha256=digest,
        event_id=event.event_id,
        panel_id=bundle.panel_id,
        target_kind=bundle.target_kind,
        target_hour=target_hour,
        horizon_step=horizon_step,
        sealed_at=sealed_at,
        license_tag=bundle.license_tag,
    )


def _compute_trailing_calm_median(
    *,
    target_series: np.ndarray,
    hygiene_series: np.ndarray,
    invalid_bits: int,
    hist_start: int,
    hist_end: int,
    shock_mask_window: np.ndarray | None,
) -> float | None:
    if hist_end <= hist_start:
        return None
    vals = target_series[hist_start:hist_end]
    flags = hygiene_series[hist_start:hist_end]
    valid = ((flags & invalid_bits) == 0) & np.isfinite(vals)
    if shock_mask_window is not None:
        valid = valid & (~shock_mask_window)
    if not bool(np.any(valid)):
        return None
    median_val = float(np.median(vals[valid]))
    return median_val if math.isfinite(median_val) else None


def score_lock(
    lock_path: Path,
    *,
    panel: PanelDataset,
    clock: Clock = utc_now,
    calendar: MacroCalendar | None = None,
) -> LockScorecard:
    """Verify cryptographic integrity and score a settled Preregistered Lock against panel.

    Enforces:
    - Exact raw-byte SHA-256 verification against sibling ``<lock_id>.sha256`` plus internal
      ADR-0005 timestamp ordering (``TamperedLockError`` on any mismatch).
    - Settlement clock check ``clock() >= target_hour + 1h`` and presence of ``target_hour`` in
      ``panel.timestamps_utc`` (``UnsettledTargetError``).
    - Never mutates ``<lock_id>.json`` or ``<lock_id>.sha256``; writes
      ``<lock_id>.scorecard.json`` atomically next to the lock.
    """
    path = Path(lock_path)
    lock_data, lock_sha256 = _verify_and_parse_lock(path)

    lock_id = str(lock_data["lock_id"])
    event_id = str(lock_data["event_id"])
    lock_panel_id = str(lock_data["panel_id"])
    target_kind_raw = str(lock_data["target_kind"])
    if target_kind_raw not in _VALID_TARGETS:
        raise TamperedLockError(f"Unsupported target_kind {target_kind_raw!r} in lock {lock_id!r}")
    target_kind = cast(TargetKind, target_kind_raw)

    target_hour = parse_utc_iso(lock_data["target_hour_utc"], "target_hour_utc")
    sealed_at = parse_utc_iso(lock_data["sealed_at_utc"], "sealed_at_utc")
    sealed_before_target = sealed_at < target_hour

    scored_at = ensure_utc_datetime(clock(), "clock()")
    settlement_utc = target_hour + timedelta(hours=1)
    if scored_at < settlement_utc:
        raise UnsettledTargetError(
            f"Cannot score lock {lock_id!r} at {scored_at.isoformat()}: target bar "
            f"{target_hour.isoformat()} does not settle until {settlement_utc.isoformat()}"
        )

    if panel.spec.panel_id != lock_panel_id:
        raise ValueError(
            f"Panel panel_id ({panel.spec.panel_id!r}) does not match lock panel_id "
            f"({lock_panel_id!r})"
        )
    if target_kind not in panel.targets:
        raise ValueError(f"Target {target_kind!r} not found in panel {panel.spec.panel_id!r}")

    ts_raw = np.asarray(panel.timestamps_utc)
    if ts_raw.ndim != 1 or not np.issubdtype(ts_raw.dtype, np.datetime64):
        raise ValueError("PanelDataset.timestamps_utc must be a 1D datetime64 array")
    ts_s = ts_raw.astype("datetime64[s]")
    if len(ts_s) > 0 and bool(np.any(np.isnat(ts_s))):
        raise ValueError("PanelDataset.timestamps_utc must not contain NaT values")
    ts_secs = ts_s.astype(np.int64)
    if len(ts_secs) > 1 and bool(np.any(ts_secs[1:] <= ts_secs[:-1])):
        raise ValueError("PanelDataset.timestamps_utc must be strictly monotonically increasing")

    target_matrix = panel.targets[target_kind]
    n_assets = len(panel.spec.symbols)
    n_bars = len(ts_secs)
    if target_matrix.shape != (n_assets, n_bars):
        raise ValueError(
            f"Panel target {target_kind!r} shape {target_matrix.shape} does not match "
            f"({n_assets}, {n_bars})"
        )
    if panel.hygiene.shape != (n_assets, n_bars):
        raise ValueError(
            f"Panel hygiene shape {panel.hygiene.shape} does not match ({n_assets}, {n_bars})"
        )

    target_epoch_s = _datetime_to_exact_epoch_s(target_hour)
    if target_epoch_s is None:
        raise UnsettledTargetError(
            f"Target hour {target_hour.isoformat()} is not aligned to whole UTC seconds"
        )
    pos_idx = int(np.searchsorted(ts_secs, target_epoch_s, side="left"))
    if pos_idx >= n_bars or int(ts_secs[pos_idx]) != target_epoch_s:
        raise UnsettledTargetError(
            f"Target hour {target_hour.isoformat()} is not yet present in panel "
            f"{panel.spec.panel_id!r}"
        )

    symbol_to_idx = {sym: idx for idx, sym in enumerate(panel.spec.symbols)}
    lock_symbols = tuple(str(s) for s in lock_data["symbols"])
    missing_syms = [sym for sym in lock_symbols if sym not in symbol_to_idx]
    if missing_syms:
        raise ValueError(
            f"Lock symbols {missing_syms} are absent from panel {panel.spec.panel_id!r}"
        )

    window_start_s = target_epoch_s - _TRAILING_CALM_HOURS * 3600
    hist_start = int(np.searchsorted(ts_secs, window_start_s, side="left"))
    hist_end = pos_idx

    shock_mask_window: np.ndarray | None = None
    if calendar is not None and hist_end > hist_start:
        shock_secs = {
            sec
            for ev in calendar.events
            if (sec := _datetime_to_exact_epoch_s(ev.shock_hour)) is not None
        }
        if shock_secs:
            window_ts = ts_secs[hist_start:hist_end]
            shock_mask_window = np.array([int(s) in shock_secs for s in window_ts], dtype=bool)

    invalid_bits = int(_invalid_hygiene_bits(target_kind))
    predictions = lock_data["predictions"]
    per_asset: dict[str, AssetLockOutcome] = {}
    per_asset_json: dict[str, dict[str, Any]] = {}

    for sym in lock_symbols:
        p_idx = symbol_to_idx[sym]
        pred = predictions[sym]
        q10 = float(pred["q10"])
        q50 = float(pred["q50"])
        q90 = float(pred["q90"])

        raw_val = float(target_matrix[p_idx, pos_idx])
        flag = int(panel.hygiene[p_idx, pos_idx])
        hygiene_ok = ((flag & invalid_bits) == 0) and math.isfinite(raw_val)

        if hygiene_ok:
            realized = raw_val
            hit_q90 = bool(realized <= q90)
            pb90 = pinball_loss(realized, q90, 0.90)
            median_calm = _compute_trailing_calm_median(
                target_series=target_matrix[p_idx],
                hygiene_series=panel.hygiene[p_idx],
                invalid_bits=invalid_bits,
                hist_start=hist_start,
                hist_end=hist_end,
                shock_mask_window=shock_mask_window,
            )
            if median_calm is None:
                shock_ratio = math.nan
            else:
                try:
                    ratio = math.exp(realized - median_calm)
                    shock_ratio = ratio if math.isfinite(ratio) else math.nan
                except OverflowError:
                    shock_ratio = math.nan
        else:
            realized = raw_val if math.isfinite(raw_val) else math.nan
            hit_q90 = False
            pb90 = math.nan
            shock_ratio = math.nan

        outcome = AssetLockOutcome(
            symbol=sym,
            realized=realized,
            q10=q10,
            q50=q50,
            q90=q90,
            hit_q90=hit_q90,
            pinball_q90=pb90,
            shock_ratio=shock_ratio,
            hygiene_ok=hygiene_ok,
        )
        per_asset[sym] = outcome
        per_asset_json[sym] = {
            "realized": _finite_or_none(realized),
            "q10": q10,
            "q50": q50,
            "q90": q90,
            "hit_q90": hit_q90,
            "pinball_q90": _finite_or_none(pb90),
            "shock_ratio": _finite_or_none(shock_ratio),
            "hygiene_ok": hygiene_ok,
        }

    base = _derive_lock_stem(path)
    scorecard_path = path.parent / f"{base}.scorecard.json"
    scorecard_payload: dict[str, Any] = {
        "schema_version": SCORECARD_SCHEMA_VERSION,
        "lock_id": lock_id,
        "lock_sha256": lock_sha256,
        "sha256_verified": True,
        "sealed_before_target": sealed_before_target,
        "event_id": event_id,
        "panel_id": lock_panel_id,
        "panel_fingerprint": panel.fingerprint,
        "target_kind": target_kind,
        "horizon_step": int(lock_data["horizon_step"]),
        "policy_name": str(lock_data.get("policy_name", "")),
        "sealed_at_utc": format_utc_iso(sealed_at),
        "target_hour_utc": format_utc_iso(target_hour),
        "scored_at_utc": format_utc_iso(scored_at),
        "license_tag": str(lock_data["license_tag"]),
        "license_notice": str(lock_data["license_notice"]),
        "weights_in_repo": False,
        "per_asset": per_asset_json,
    }
    atomic_write_bytes_replace(scorecard_path, canonical_json_bytes(scorecard_payload))

    return LockScorecard(
        lock_id=lock_id,
        sha256_verified=True,
        sealed_before_target=sealed_before_target,
        event_id=event_id,
        target_hour=target_hour,
        scored_at=scored_at,
        scorecard_path=scorecard_path,
        per_asset=per_asset,
    )


__all__ = [
    "LICENSE_NOTICE_APACHE",
    "LICENSE_NOTICE_NON_COMMERCIAL",
    "AssetLockOutcome",
    "Clock",
    "ClockSkewError",
    "FrozenClock",
    "LateSealError",
    "LockAlreadyExistsError",
    "LockReceipt",
    "LockScorecard",
    "TamperedLockError",
    "TargetEventMismatchError",
    "UnsettledTargetError",
    "score_lock",
    "seal_lock",
    "utc_now",
]
