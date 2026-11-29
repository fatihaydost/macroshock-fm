"""Deterministic cell_id hashing and atomic Parquet/JSON checkpointing."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from macroshock.market_panel.feeds import ensure_utc_datetime

if TYPE_CHECKING:
    from macroshock.forecasting._rolling import ForecastBundle
    from macroshock.market_panel._calendar import MacroCalendar

CHECKPOINT_SCHEMA_VERSION = "1.0"

_EPOCH_UTC: datetime = datetime(1970, 1, 1, 0, 0, tzinfo=UTC)
_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def datetime_to_epoch_us(dt: datetime) -> int:
    """Convert a timezone-aware datetime to exact integer UTC microseconds since Unix epoch."""
    utc_dt = ensure_utc_datetime(dt, "dt")
    delta = utc_dt - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def epoch_us_to_datetime(epoch_us: int) -> datetime:
    """Convert integer UTC microseconds since Unix epoch back to a UTC datetime."""
    return _EPOCH_UTC + timedelta(microseconds=int(epoch_us))


def _sanitize_slug(text: str, max_len: int = 32) -> str:
    cleaned = _SLUG_RE.sub("_", text).strip("_")
    if not cleaned:
        cleaned = "item"
    return cleaned[:max_len]


def _calendar_fingerprint(calendar: MacroCalendar) -> str:
    hasher = hashlib.sha256()
    hasher.update(calendar.schema_version.encode("utf-8"))
    hasher.update(b"\x00")
    for ev in calendar.events:
        row = (
            f"{ev.event_id}|{ev.event_family}|"
            f"{datetime_to_epoch_us(ev.scheduled_utc)}|"
            f"{datetime_to_epoch_us(ev.shock_hour)}|"
            f"{datetime_to_epoch_us(ev.known_before_utc)}\n"
        )
        hasher.update(row.encode("utf-8"))
    return hasher.hexdigest()


def _encoder_identity(encoder: Any) -> dict[str, Any]:
    families = getattr(encoder, "_families", None)
    return {
        "name": str(encoder.name),
        "families": None if families is None else [str(fam) for fam in families],
    }


def compute_cell_id(
    *,
    panel_id: str,
    target: str,
    context_len: int | None,
    horizon: int,
    encoder: Any,
    underfill_policy: str,
    max_ffill_bars: int,
    forecaster_name: str,
    license_tag: str,
    panel_fingerprint: str,
    calendar: MacroCalendar,
    schedule_payload: Mapping[str, Any],
    quantiles: Sequence[float],
) -> str:
    """Compute a deterministic, filesystem-safe cell_id hashing all run parameters."""
    canonical_payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "panel_id": panel_id,
        "panel_fingerprint": panel_fingerprint,
        "target": target,
        "context_len": context_len,
        "horizon": horizon,
        "encoder": _encoder_identity(encoder),
        "underfill_policy": underfill_policy,
        "max_ffill_bars": max_ffill_bars,
        "forecaster_name": forecaster_name,
        "license_tag": license_tag,
        "calendar_fingerprint": _calendar_fingerprint(calendar),
        "schedule": dict(schedule_payload),
        "quantiles": [float(q) for q in quantiles],
    }
    encoded = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    slug = (
        f"{_sanitize_slug(panel_id)}__{_sanitize_slug(target)}__"
        f"{_sanitize_slug(forecaster_name)}__{digest}"
    )
    return slug


def build_checkpoint_meta(
    *,
    cell_id: str,
    panel_id: str,
    panel_fingerprint: str,
    symbols: tuple[str, ...],
    target_kind: str,
    context_len: int | None,
    horizon: int,
    encoder: Any,
    underfill_policy: str,
    max_ffill_bars: int,
    forecaster_name: str,
    license_tag: str,
    quantiles: tuple[float, ...],
    schedule_payload: Mapping[str, Any],
    total_origins: int,
    completed_origins: Sequence[datetime],
) -> dict[str, Any]:
    """Build JSON-serializable metadata accompanying a checkpoint Parquet file."""
    sorted_origins = sorted(ensure_utc_datetime(ts, "origin_ts") for ts in completed_origins)
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "cell_id": cell_id,
        "panel_id": panel_id,
        "panel_fingerprint": panel_fingerprint,
        "symbols": list(symbols),
        "target_kind": target_kind,
        "context_len": context_len,
        "horizon": horizon,
        "encoder": _encoder_identity(encoder),
        "underfill_policy": underfill_policy,
        "max_ffill_bars": max_ffill_bars,
        "forecaster_name": forecaster_name,
        "license_tag": license_tag,
        "quantiles": [float(q) for q in quantiles],
        "schedule": dict(schedule_payload),
        "total_origins": total_origins,
        "completed_count": len(sorted_origins),
        "completed_origins_utc": [ts.isoformat() for ts in sorted_origins],
        "completed_origins_epoch_us": [datetime_to_epoch_us(ts) for ts in sorted_origins],
    }


def _quantile_column_names(n_quantiles: int) -> tuple[str, ...]:
    return tuple(f"q_{idx}" for idx in range(n_quantiles))


def _bundles_to_arrow_table(
    bundles: Sequence[ForecastBundle],
    n_quantiles: int,
) -> pa.Table:
    q_cols = _quantile_column_names(n_quantiles)
    schema_fields = [
        pa.field("origin_epoch_us", pa.int64()),
        pa.field("asset_idx", pa.int32()),
        pa.field("horizon_idx", pa.int32()),
        pa.field("target_hour_epoch_s", pa.int64()),
        pa.field("symbol", pa.string()),
        pa.field("leakage_regime", pa.string()),
        pa.field("crossing_fixed_count", pa.int32()),
        pa.field("underfilled", pa.bool_()),
        pa.field("actual_context_len", pa.int32()),
        *(pa.field(col, pa.float64()) for col in q_cols),
    ]
    schema = pa.schema(schema_fields)

    if not bundles:
        return schema.empty_table()

    ordered_bundles = sorted(bundles, key=lambda b: datetime_to_epoch_us(b.origin_ts))

    origin_us_chunks: list[np.ndarray] = []
    asset_idx_chunks: list[np.ndarray] = []
    horizon_idx_chunks: list[np.ndarray] = []
    target_sec_chunks: list[np.ndarray] = []
    symbols_list: list[str] = []
    regimes_list: list[str] = []
    crossing_chunks: list[np.ndarray] = []
    underfilled_chunks: list[np.ndarray] = []
    ctx_chunks: list[np.ndarray] = []
    q_chunks: list[list[np.ndarray]] = [[] for _ in range(n_quantiles)]

    for bundle in ordered_bundles:
        n_assets = len(bundle.symbols)
        n_horizon = len(bundle.target_hours)
        n_rows = n_assets * n_horizon

        origin_us = datetime_to_epoch_us(bundle.origin_ts)
        target_secs = bundle.target_hours.astype("datetime64[s]").astype(np.int64)
        values = np.asarray(bundle.values, dtype=np.float64)

        origin_us_chunks.append(np.full(n_rows, origin_us, dtype=np.int64))
        asset_idx_chunks.append(np.repeat(np.arange(n_assets, dtype=np.int32), n_horizon))
        horizon_idx_chunks.append(np.tile(np.arange(n_horizon, dtype=np.int32), n_assets))
        target_sec_chunks.append(np.tile(target_secs, n_assets))
        for sym in bundle.symbols:
            symbols_list.extend([sym] * n_horizon)
        regimes_list.extend([bundle.leakage_regime] * n_rows)
        crossing_chunks.append(np.full(n_rows, bundle.crossing_fixed_count, dtype=np.int32))
        underfilled_chunks.append(np.full(n_rows, bundle.underfilled, dtype=np.bool_))
        ctx_chunks.append(np.full(n_rows, bundle.actual_context_len, dtype=np.int32))

        flat_vals = values.reshape(n_rows, n_quantiles)
        for q_idx in range(n_quantiles):
            q_chunks[q_idx].append(np.ascontiguousarray(flat_vals[:, q_idx], dtype=np.float64))

    arrays: dict[str, Any] = {
        "origin_epoch_us": pa.array(np.concatenate(origin_us_chunks), type=pa.int64()),
        "asset_idx": pa.array(np.concatenate(asset_idx_chunks), type=pa.int32()),
        "horizon_idx": pa.array(np.concatenate(horizon_idx_chunks), type=pa.int32()),
        "target_hour_epoch_s": pa.array(np.concatenate(target_sec_chunks), type=pa.int64()),
        "symbol": pa.array(symbols_list, type=pa.string()),
        "leakage_regime": pa.array(regimes_list, type=pa.string()),
        "crossing_fixed_count": pa.array(np.concatenate(crossing_chunks), type=pa.int32()),
        "underfilled": pa.array(np.concatenate(underfilled_chunks), type=pa.bool_()),
        "actual_context_len": pa.array(np.concatenate(ctx_chunks), type=pa.int32()),
    }
    for q_idx, col in enumerate(q_cols):
        arrays[col] = pa.array(np.concatenate(q_chunks[q_idx]), type=pa.float64())

    return pa.table(arrays, schema=schema)


def _atomic_write_bytes(target_path: Path, payload: bytes, *, prefix: str, suffix: str) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=prefix,
            suffix=suffix,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_parquet(target_path: Path, table: pa.Table, *, prefix: str) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=prefix,
            suffix=".parquet.tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            pq.write_table(table, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def save_checkpoint_atomic(
    checkpoint_dir: Path,
    *,
    cell_id: str,
    bundles: Sequence[ForecastBundle],
    meta: Mapping[str, Any],
) -> None:
    """Atomically persist <cell_id>.parquet and <cell_id>.meta.json via temp file + os.replace."""
    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_quantiles = len(meta["quantiles"])
    table = _bundles_to_arrow_table(bundles, n_quantiles=n_quantiles)

    parquet_path = out_dir / f"{cell_id}.parquet"
    meta_path = out_dir / f"{cell_id}.meta.json"
    prefix = f".{cell_id}."

    # Persist data table first, then commit metadata file second as atomic commit marker.
    _atomic_write_parquet(parquet_path, table, prefix=prefix)
    meta_bytes = (
        json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(meta_path, meta_bytes, prefix=prefix, suffix=".meta.json.tmp")


_INVARIANT_META_KEYS: tuple[str, ...] = (
    "schema_version",
    "cell_id",
    "panel_id",
    "panel_fingerprint",
    "symbols",
    "target_kind",
    "context_len",
    "horizon",
    "encoder",
    "underfill_policy",
    "max_ffill_bars",
    "forecaster_name",
    "license_tag",
    "quantiles",
    "schedule",
)


def load_checkpoint(
    checkpoint_dir: Path,
    *,
    cell_id: str,
    expected_meta: Mapping[str, Any],
    bundle_factory: Callable[..., ForecastBundle],
) -> dict[datetime, ForecastBundle]:
    """Load previously committed bundles for cell_id, validating strict metadata agreement."""
    out_dir = Path(checkpoint_dir)
    parquet_path = out_dir / f"{cell_id}.parquet"
    meta_path = out_dir / f"{cell_id}.meta.json"

    if not meta_path.exists():
        return {}
    if not parquet_path.exists():
        raise ValueError(
            f"Checkpoint metadata exists at {meta_path} but data file {parquet_path} is missing"
        )

    stored_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(stored_meta, Mapping):
        raise ValueError(f"Checkpoint metadata at {meta_path} must be a JSON object")

    for key in _INVARIANT_META_KEYS:
        if stored_meta.get(key) != expected_meta.get(key):
            raise ValueError(
                f"Checkpoint metadata mismatch for cell_id={cell_id!r} on field {key!r}: "
                f"stored={stored_meta.get(key)!r} != expected={expected_meta.get(key)!r}"
            )

    committed_us_list = stored_meta.get("completed_origins_epoch_us", [])
    if not isinstance(committed_us_list, list):
        raise ValueError(f"Checkpoint metadata at {meta_path} has invalid completed origins list")
    committed_us_set = {int(v) for v in committed_us_list}
    if len(committed_us_set) != len(committed_us_list):
        raise ValueError(f"Checkpoint metadata at {meta_path} contains duplicate origin timestamps")
    if stored_meta.get("completed_count") != len(committed_us_set):
        raise ValueError(
            f"Checkpoint metadata at {meta_path} has completed_count="
            f"{stored_meta.get('completed_count')!r} != len(completed_origins)="
            f"{len(committed_us_set)}"
        )
    if not committed_us_set:
        return {}

    symbols = tuple(str(s) for s in expected_meta["symbols"])
    quantiles = tuple(float(q) for q in expected_meta["quantiles"])
    n_assets = len(symbols)
    n_horizon = int(expected_meta["horizon"])
    n_quantiles = len(quantiles)
    q_cols = _quantile_column_names(n_quantiles)

    table = pq.read_table(parquet_path)
    required_cols = {
        "origin_epoch_us",
        "asset_idx",
        "horizon_idx",
        "target_hour_epoch_s",
        "symbol",
        "leakage_regime",
        "crossing_fixed_count",
        "underfilled",
        "actual_context_len",
        *q_cols,
    }
    missing = required_cols - set(table.column_names)
    if missing:
        raise ValueError(
            f"Checkpoint parquet at {parquet_path} is missing columns: {sorted(missing)}"
        )

    origin_us_arr = table.column("origin_epoch_us").to_numpy(zero_copy_only=False).astype(np.int64)
    asset_idx_arr = table.column("asset_idx").to_numpy(zero_copy_only=False).astype(np.int64)
    horizon_idx_arr = table.column("horizon_idx").to_numpy(zero_copy_only=False).astype(np.int64)
    target_sec_arr = (
        table.column("target_hour_epoch_s").to_numpy(zero_copy_only=False).astype(np.int64)
    )
    symbol_arr = table.column("symbol").to_pylist()
    regime_arr = table.column("leakage_regime").to_pylist()
    crossing_arr = (
        table.column("crossing_fixed_count").to_numpy(zero_copy_only=False).astype(np.int64)
    )
    underfilled_arr = table.column("underfilled").to_numpy(zero_copy_only=False).astype(bool)
    ctx_arr = table.column("actual_context_len").to_numpy(zero_copy_only=False).astype(np.int64)
    q_matrix = np.column_stack(
        [table.column(col).to_numpy(zero_copy_only=False).astype(np.float64) for col in q_cols]
    )

    rows_by_origin: dict[int, list[int]] = {}
    for row_idx, orig_us in enumerate(origin_us_arr):
        orig_int = int(orig_us)
        if orig_int in committed_us_set:
            rows_by_origin.setdefault(orig_int, []).append(row_idx)

    expected_rows = n_assets * n_horizon
    bundles: dict[datetime, ForecastBundle] = {}
    for orig_int in sorted(committed_us_set):
        row_indices = rows_by_origin.get(orig_int, [])
        if len(row_indices) != expected_rows:
            raise ValueError(
                f"Corrupted checkpoint {parquet_path}: origin_epoch_us={orig_int} has "
                f"{len(row_indices)} rows, expected {expected_rows}"
            )

        values = np.empty((n_assets, n_horizon, n_quantiles), dtype=np.float64)
        seen_pairs = np.zeros((n_assets, n_horizon), dtype=bool)
        target_secs = np.full(n_horizon, -1, dtype=np.int64)
        target_set = np.zeros(n_horizon, dtype=bool)

        first_row = row_indices[0]
        leakage_regime = str(regime_arr[first_row])
        crossing_fixed_count = int(crossing_arr[first_row])
        underfilled = bool(underfilled_arr[first_row])
        actual_context_len = int(ctx_arr[first_row])

        for row_idx in row_indices:
            a_idx = int(asset_idx_arr[row_idx])
            h_idx = int(horizon_idx_arr[row_idx])
            if not (0 <= a_idx < n_assets and 0 <= h_idx < n_horizon):
                raise ValueError(
                    f"Corrupted checkpoint {parquet_path}: out-of-range (asset={a_idx}, h={h_idx})"
                )
            if seen_pairs[a_idx, h_idx]:
                raise ValueError(
                    f"Corrupted checkpoint {parquet_path}: duplicate (asset={a_idx}, h={h_idx})"
                )
            if symbol_arr[row_idx] != symbols[a_idx]:
                raise ValueError(
                    f"Corrupted checkpoint {parquet_path}: symbol mismatch at asset {a_idx}"
                )
            if (
                str(regime_arr[row_idx]) != leakage_regime
                or int(crossing_arr[row_idx]) != crossing_fixed_count
                or bool(underfilled_arr[row_idx]) != underfilled
                or int(ctx_arr[row_idx]) != actual_context_len
            ):
                raise ValueError(
                    f"Corrupted checkpoint {parquet_path}: inconsistent bundle metadata "
                    f"for origin_epoch_us={orig_int}"
                )
            seen_pairs[a_idx, h_idx] = True
            t_sec = int(target_sec_arr[row_idx])
            if target_set[h_idx]:
                if target_secs[h_idx] != t_sec:
                    raise ValueError(
                        f"Corrupted checkpoint {parquet_path}: "
                        f"inconsistent target_hour at h={h_idx}"
                    )
            else:
                target_secs[h_idx] = t_sec
                target_set[h_idx] = True
            values[a_idx, h_idx, :] = q_matrix[row_idx]

        if not bool(np.all(np.isfinite(values))):
            raise ValueError(
                f"Corrupted checkpoint {parquet_path}: non-finite values "
                f"for origin_epoch_us={orig_int}"
            )

        origin_dt = epoch_us_to_datetime(orig_int)
        bundles[origin_dt] = bundle_factory(
            panel_id=str(expected_meta["panel_id"]),
            origin_ts=origin_dt,
            target_hours=target_secs.astype("datetime64[s]"),
            symbols=symbols,
            target_kind=expected_meta["target_kind"],
            quantiles=quantiles,
            values=values,
            forecaster_name=str(expected_meta["forecaster_name"]),
            license_tag=expected_meta["license_tag"],
            leakage_regime=leakage_regime,
            crossing_fixed_count=crossing_fixed_count,
            underfilled=underfilled,
            actual_context_len=actual_context_len,
        )

    return bundles
