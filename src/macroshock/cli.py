"""Thin composition root CLI for MacroShock-FM live preregistration and validation workflows."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from macroshock.calibration import (
    ACICalibrator,
    Calibrator,
    ECCCalibrator,
    EvaluationReport,
    NativeCalibrator,
    OnlineCalibrationEngine,
    VCPICalibrator,
    evaluate,
)
from macroshock.forecasting import (
    Chronos2Forecaster,
    DenseContiguousGrid,
    EventAnchorGrid,
    ExperimentCellSpec,
    FakeForecaster,
    Forecaster,
    ForecastRun,
    LightGBMForecaster,
    LiveOrigin,
    LogHARHoDForecaster,
    OriginSchedule,
    QuantileRegForecaster,
    TimesFM3Config,
    TimesFM3Forecaster,
    TimesFM25Forecaster,
    run_rolling_forecasts,
)
from macroshock.forecasting.timesfm3 import _LazyTimesFM3EvaluatorBackend
from macroshock.market_panel import (
    CME_PANEL_SPEC,
    CRYPTO_PANEL_SPEC,
    TIMESFM3_CUTOFF_UTC,
    BinanceFuturesFeed,
    BinarySpikeEncoder,
    CovariateEncoder,
    HoDFourierEncoder,
    MacroCalendar,
    MacroEvent,
    OHLCVFeed,
    PanelDataset,
    PanelSpec,
    ScheduleKind,
    SignedRampEncoder,
    TargetKind,
    UnderfillPolicy,
    YahooCMEFeed,
    build_panel,
    load_calendar,
    validate_calendar_alignment,
)
from macroshock.market_panel._calendar import (
    FULL_12_FAMILIES,
    TIER1_CORE_FAMILIES,
    CalendarTier,
)
from macroshock.market_panel.feeds import ensure_utc_datetime
from macroshock.preregister import (
    Clock,
    ClockSkewError,
    LateSealError,
    LockAlreadyExistsError,
    TamperedLockError,
    TargetEventMismatchError,
    UnsettledTargetError,
    _verify_and_parse_lock,
    score_lock,
    seal_lock,
    utc_now,
)
from macroshock.preregister._crypto import (
    atomic_write_bytes_replace,
    canonical_json_bytes,
    format_utc_iso,
    parse_utc_iso,
    sanitize_lock_component,
)
from macroshock.reporting import (
    generate_figures,
    load_reports_json,
    render_markdown_tables,
    save_reports_json,
)

FeedFactory = Callable[[str], OHLCVFeed]
ForecasterFactory = Callable[[str], Forecaster]
ForecasterMode = Literal["all", "timesfm3", "log_har", "fake"]
MatrixSuite = Literal["core", "dense", "ablations", "all"]
EncoderKind = Literal["hod", "binary", "ramp"]
MatrixPeriod = Literal["post_cutoff", "pre_cutoff"]

PANEL_CACHE_SCHEMA_VERSION: str = "1.0"
DEFAULT_CALENDAR_PATH: Path = Path("data/macro_calendar_2024_2026.json")
DEFAULT_CACHE_DIR: Path = Path(".cache/panels")
DEFAULT_LOCKS_DIR: Path = Path("locks")
DEFAULT_REPORTS_DIR: Path = Path("reports")
DEFAULT_LIVE_TARGETS: tuple[TargetKind, ...] = ("log_rv_gk", "ilar_gk")
DEFAULT_LIVE_CONTEXTS: tuple[int, ...] = (2048, 8192)
DEFAULT_CORE_CONTEXTS: tuple[int, ...] = (512, 2048, 4096, 8192)
DEFAULT_DENSE_CONTEXT: int = 2048
DEFAULT_ABLATION_CONTEXTS: tuple[int, ...] = (2048, 8192)
DEFAULT_MAX_CONTEXT: int = 15360
DEFAULT_MATRIX_MAX_FFILL_BARS: int = 168
DEFAULT_PRE_START_UTC: str = "2026-05-01T00:00:00Z"
DEFAULT_POST_START_UTC: str = "2026-09-01T00:00:00Z"

_VALID_MATRIX_FORECASTERS: frozenset[str] = frozenset(
    {
        "all",
        "baselines",
        "timesfm3",
        "log_har",
        "quantile_reg",
        "lightgbm",
        "timesfm25",
        "chronos2",
        "fake",
    }
)

_TARGET_COLUMNS: tuple[TargetKind, ...] = (
    "log_rv_gk",
    "log_rv_parkinson",
    "ilar_gk",
    "ilar_parkinson",
)
_VALID_TARGETS: frozenset[str] = frozenset(_TARGET_COLUMNS)


_EPOCH_UTC: datetime = datetime(1970, 1, 1, 0, 0, tzinfo=UTC)


def _replay_start_for_panel(
    panel: PanelDataset,
    *,
    context_len: int | None,
    underfill_policy: UnderfillPolicy,
) -> datetime:
    """Return earliest replay origin >= TIMESFM3_CUTOFF_UTC satisfying settled-bar history."""
    replay_start = TIMESFM3_CUTOFF_UTC
    n_bars = len(panel.timestamps_utc)
    if n_bars == 0:
        return replay_start

    ts_secs = np.asarray(panel.timestamps_utc, dtype="datetime64[s]").astype(np.int64)
    # Any origin requires at least 1 settled bar (bar_open + 1h <= origin_ts).
    min_settled_origin = _EPOCH_UTC + timedelta(seconds=int(ts_secs[0]) + 3600)
    if min_settled_origin > replay_start:
        replay_start = min_settled_origin

    if underfill_policy == "strict" and context_len is not None:
        if n_bars < context_len:
            return _EPOCH_UTC + timedelta(seconds=int(ts_secs[-1]) + 3600)
        min_strict_origin = _EPOCH_UTC + timedelta(
            seconds=int(ts_secs[context_len - 1]) + 3600
        )
        if min_strict_origin > replay_start:
            replay_start = min_strict_origin
    return replay_start


def _atomic_write_parquet(target_path: Path, table: pa.Table) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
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


def save_panel_cache(panel: PanelDataset, cache_dir: Path) -> Path:
    """Atomically persist a PanelDataset as <panel_id>.parquet + <panel_id>.meta.json."""
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_id = sanitize_lock_component(panel.spec.panel_id, "panel.spec.panel_id")

    parquet_path = out_dir / f"{safe_id}.parquet"
    meta_path = out_dir / f"{safe_id}.meta.json"

    schema = pa.schema(
        [
            pa.field("asset_idx", pa.int32()),
            pa.field("bar_idx", pa.int64()),
            pa.field("timestamp_epoch_s", pa.int64()),
            pa.field("symbol", pa.string()),
            pa.field("close", pa.float64()),
            pa.field("hygiene", pa.uint16()),
            *(pa.field(col, pa.float64()) for col in _TARGET_COLUMNS),
        ]
    )

    n_assets = len(panel.spec.symbols)
    ts_secs = np.asarray(panel.timestamps_utc, dtype="datetime64[s]").astype(np.int64)
    n_bars = len(ts_secs)

    if n_bars == 0:
        table = schema.empty_table()
    else:
        asset_idx_arr = np.repeat(np.arange(n_assets, dtype=np.int32), n_bars)
        bar_idx_arr = np.tile(np.arange(n_bars, dtype=np.int64), n_assets)
        ts_tiled = np.tile(ts_secs, n_assets)
        symbols_list: list[str] = []
        for sym in panel.spec.symbols:
            symbols_list.extend([sym] * n_bars)

        arrays: dict[str, Any] = {
            "asset_idx": pa.array(asset_idx_arr, type=pa.int32()),
            "bar_idx": pa.array(bar_idx_arr, type=pa.int64()),
            "timestamp_epoch_s": pa.array(ts_tiled, type=pa.int64()),
            "symbol": pa.array(symbols_list, type=pa.string()),
            "close": pa.array(
                np.ascontiguousarray(panel.close, dtype=np.float64).ravel(),
                type=pa.float64(),
            ),
            "hygiene": pa.array(
                np.ascontiguousarray(panel.hygiene, dtype=np.uint16).ravel(),
                type=pa.uint16(),
            ),
        }
        for col in _TARGET_COLUMNS:
            arrays[col] = pa.array(
                np.ascontiguousarray(panel.targets[col], dtype=np.float64).ravel(),
                type=pa.float64(),
            )
        table = pa.table(arrays, schema=schema)

    meta = {
        "schema_version": PANEL_CACHE_SCHEMA_VERSION,
        "panel_id": panel.spec.panel_id,
        "schedule": panel.spec.schedule,
        "symbols": list(panel.spec.symbols),
        "negative_controls": {
            fam: list(syms) for fam, syms in panel.spec.negative_controls.items()
        },
        "n_bars": n_bars,
        "fingerprint": panel.fingerprint,
    }

    _atomic_write_parquet(parquet_path, table)
    atomic_write_bytes_replace(meta_path, canonical_json_bytes(meta))
    return parquet_path


def load_panel_cache(cache_dir: Path, panel_id: str) -> PanelDataset:
    """Load a cached PanelDataset from <cache_dir>/<panel_id>.parquet + .meta.json."""
    in_dir = Path(cache_dir)
    safe_id = sanitize_lock_component(panel_id, "panel_id")
    parquet_path = in_dir / f"{safe_id}.parquet"
    meta_path = in_dir / f"{safe_id}.meta.json"

    if not meta_path.exists() or not parquet_path.exists():
        raise FileNotFoundError(
            f"Cached panel {panel_id!r} not found in {in_dir}; run `macroshock fetch` first."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    symbols = tuple(str(s) for s in meta["symbols"])
    neg_controls = {
        str(fam): tuple(str(s) for s in syms)
        for fam, syms in meta.get("negative_controls", {}).items()
    }
    spec = PanelSpec(
        panel_id=str(meta["panel_id"]),
        schedule=cast(ScheduleKind, str(meta["schedule"])),
        symbols=symbols,
        negative_controls=neg_controls,
    )
    n_assets = len(symbols)
    n_bars = int(meta["n_bars"])
    fingerprint = str(meta["fingerprint"])

    table = pq.read_table(parquet_path)
    if n_bars == 0:
        timestamps_utc = np.array([], dtype="datetime64[s]")
        close = np.empty((n_assets, 0), dtype=np.float64)
        hygiene = np.empty((n_assets, 0), dtype=np.uint16)
        targets: dict[TargetKind, np.ndarray] = {
            col: np.empty((n_assets, 0), dtype=np.float64) for col in _TARGET_COLUMNS
        }
        return PanelDataset(
            spec=spec,
            timestamps_utc=timestamps_utc,
            targets=targets,
            hygiene=hygiene,
            close=close,
            fingerprint=fingerprint,
        )

    expected_rows = n_assets * n_bars
    if table.num_rows != expected_rows:
        raise ValueError(
            f"Cached panel {parquet_path} has {table.num_rows} rows, expected {expected_rows}"
        )

    ts_col = table.column("timestamp_epoch_s").to_numpy(zero_copy_only=False).astype(np.int64)
    timestamps_utc = ts_col[:n_bars].astype("datetime64[s]")
    close = (
        table.column("close")
        .to_numpy(zero_copy_only=False)
        .astype(np.float64)
        .reshape(n_assets, n_bars)
    )
    hygiene = (
        table.column("hygiene")
        .to_numpy(zero_copy_only=False)
        .astype(np.uint16)
        .reshape(n_assets, n_bars)
    )
    targets = {
        col: (
            table.column(col)
            .to_numpy(zero_copy_only=False)
            .astype(np.float64)
            .reshape(n_assets, n_bars)
        )
        for col in _TARGET_COLUMNS
    }
    return PanelDataset(
        spec=spec,
        timestamps_utc=timestamps_utc,
        targets=targets,
        hygiene=hygiene,
        close=close,
        fingerprint=fingerprint,
    )


def _resolve_panel_specs(selection: str) -> tuple[PanelSpec, ...]:
    key = selection.strip().lower()
    if key in ("cme", "cme_23x5"):
        return (CME_PANEL_SPEC,)
    if key in ("crypto", "crypto_24x7"):
        return (CRYPTO_PANEL_SPEC,)
    if key == "all":
        return (CME_PANEL_SPEC, CRYPTO_PANEL_SPEC)
    raise ValueError(
        f"Unsupported --panel value {selection!r}; expected 'cme', 'crypto', or 'all'"
    )


def _parse_targets(raw: str) -> tuple[TargetKind, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("--targets must specify at least one target kind")
    invalid = [item for item in items if item not in _VALID_TARGETS]
    if invalid:
        raise ValueError(
            f"Unsupported target(s) {invalid}; expected subset of {sorted(_VALID_TARGETS)}"
        )
    deduped = tuple(dict.fromkeys(cast(TargetKind, item) for item in items))
    return deduped


def _parse_contexts(raw: str) -> tuple[int, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("--contexts must specify at least one positive integer")
    parsed: list[int] = []
    for item in items:
        val = int(item)
        if val < 1:
            raise ValueError(f"Context length must be >= 1, got {val}")
        if val not in parsed:
            parsed.append(val)
    return tuple(parsed)


def _default_feed_for(panel_id: str, clock: Clock) -> OHLCVFeed:
    if panel_id == CME_PANEL_SPEC.panel_id:
        return YahooCMEFeed()
    if panel_id == CRYPTO_PANEL_SPEC.panel_id:
        return BinanceFuturesFeed(clock=clock)
    raise ValueError(f"No default live feed configured for panel_id={panel_id!r}")


@dataclass(frozen=True)
class _SealJob:
    forecaster_key: str
    context_len: int | None
    policies: tuple[str, ...]


def _build_seal_jobs(mode: ForecasterMode, contexts: tuple[int, ...]) -> tuple[_SealJob, ...]:
    jobs: list[_SealJob] = []
    # Fast CPU baseline first so fast locks are never delayed behind GPU replays.
    if mode in ("all", "log_har"):
        jobs.append(_SealJob("log_har", None, ("native",)))
    if mode in ("all", "timesfm3"):
        for ctx in contexts:
            jobs.append(_SealJob("timesfm3", ctx, ("native", "ecc_pure")))
    elif mode == "fake":
        for ctx in contexts:
            jobs.append(_SealJob("fake", ctx, ("native", "ecc_pure")))
    return tuple(jobs)


def _find_event(calendar: MacroCalendar, event_id: str) -> MacroEvent:
    for ev in calendar.events:
        if ev.event_id == event_id:
            return ev
    raise ValueError(f"Event {event_id!r} not found in loaded calendar")


def _cmd_fetch(
    args: argparse.Namespace,
    *,
    clock: Clock,
    feed_factory: FeedFactory | None,
) -> int:
    specs = _resolve_panel_specs(args.panel)
    now_utc = ensure_utc_datetime(clock(), "clock()")
    end_utc = parse_utc_iso(args.end, "--end") if args.end else now_utc
    start_utc = (
        parse_utc_iso(args.start, "--start")
        if args.start
        else (end_utc - timedelta(days=720))
    )
    cache_dir = Path(args.cache_dir)

    for spec in specs:
        feed = (
            feed_factory(spec.panel_id)
            if feed_factory is not None
            else _default_feed_for(spec.panel_id, clock)
        )
        panel = build_panel(spec, feed=feed, start_utc=start_utc, end_utc=end_utc)
        parquet_path = save_panel_cache(panel, cache_dir)
        print(
            f"Fetched {spec.panel_id}: {len(panel.timestamps_utc)} bars "
            f"({len(spec.symbols)} symbols, fingerprint={panel.fingerprint[:12]}) "
            f"-> {parquet_path}"
        )
    return 0


def _cmd_validate_cal(args: argparse.Namespace) -> int:
    calendar = load_calendar(Path(args.calendar), tier=cast(CalendarTier, args.tier))
    panel = load_panel_cache(Path(args.cache_dir), args.panel_id)
    report = validate_calendar_alignment(
        panel,
        calendar,
        min_uplift_ratio=float(args.min_uplift_ratio),
    )

    print(
        f"Calendar alignment ({args.panel_id}, tier={args.tier}): "
        f"checked={report.checked_events} passed={report.passed}"
    )
    for fam, med in sorted(report.median_uplift_by_family.items()):
        print(f"  {fam}: median_uplift={med:.3f}x")
    if report.flagged_event_ids:
        print(f"  flagged ({len(report.flagged_event_ids)}): {', '.join(report.flagged_event_ids)}")
    return 0 if report.passed else 1


def _cmd_seal(
    args: argparse.Namespace,
    *,
    clock: Clock,
    forecaster_factory: ForecasterFactory | None = None,
) -> int:
    tier = cast(CalendarTier, args.tier)
    calendar = load_calendar(Path(args.calendar), tier=tier)
    event = _find_event(calendar, args.event)
    specs = _resolve_panel_specs(args.panel)
    targets = _parse_targets(args.targets)
    contexts = _parse_contexts(args.contexts)
    horizon_step = int(args.horizon_step)
    if horizon_step < 1:
        raise ValueError(f"--horizon-step must be >= 1, got {horizon_step}")
    max_ffill_bars = int(args.max_ffill_bars)
    if max_ffill_bars < 0:
        raise ValueError(f"--max-ffill-bars must be >= 0, got {max_ffill_bars}")

    live_origin_ts = event.shock_hour - timedelta(hours=horizon_step - 1)
    mode = cast(ForecasterMode, args.forecaster)
    jobs = _build_seal_jobs(mode, contexts)
    underfill_policy = cast(UnderfillPolicy, args.underfill_policy)
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None

    now_utc = ensure_utc_datetime(clock(), "clock()")
    if args.dry_run:
        if now_utc < live_origin_ts:
            window_status = "BEFORE_ORIGIN (wait until origin_ts)"
        elif now_utc >= event.shock_hour:
            window_status = "AFTER_BAR_OPEN (LateSealError would trigger)"
        else:
            window_status = "OPEN (ready to seal)"
        print(
            f"[DRY-RUN] event={event.event_id} shock_hour={format_utc_iso(event.shock_hour)} "
            f"origin_ts={format_utc_iso(live_origin_ts)} h={horizon_step} "
            f"max_ffill_bars={max_ffill_bars} clock={format_utc_iso(now_utc)} "
            f"status={window_status}"
        )
        planned = 0
        # Phase 1: fast native locks (log_har first, then single-window LiveOrigin native)
        for job in jobs:
            if "native" not in job.policies:
                continue
            ctx_label = f"ctx{job.context_len}" if job.context_len is not None else "expand"
            for spec in specs:
                for target in targets:
                    planned += 1
                    print(
                        f"  plan[{planned:02d}]: {event.event_id} | {spec.panel_id} | "
                        f"{target} | {job.forecaster_key} | {ctx_label} | native | "
                        f"h{horizon_step}"
                    )
        # Phase 2: post-cutoff ECC-Pure replays (horizon-aligned offset only)
        for job in jobs:
            if "ecc_pure" not in job.policies:
                continue
            ctx_label = f"ctx{job.context_len}" if job.context_len is not None else "expand"
            for spec in specs:
                for target in targets:
                    planned += 1
                    print(
                        f"  plan[{planned:02d}]: {event.event_id} | {spec.panel_id} | "
                        f"{target} | {job.forecaster_key} | {ctx_label} | ecc_pure | "
                        f"h{horizon_step}"
                    )
        print(f"[DRY-RUN] Total planned locks: {planned} (no files written)")
        return 0

    # Preflight ADR-0005 bar-open check before running expensive model inference.
    if now_utc < live_origin_ts:
        raise ClockSkewError(
            f"clock() ({format_utc_iso(now_utc)}) precedes live origin_ts "
            f"({format_utc_iso(live_origin_ts)}) for {event.event_id}"
        )
    if now_utc >= event.shock_hour:
        raise LateSealError(
            f"clock() ({format_utc_iso(now_utc)}) is at or after target shock_hour "
            f"({format_utc_iso(event.shock_hour)}) for {event.event_id}"
        )

    horizon = max(4, horizon_step)
    families = FULL_12_FAMILIES if tier == "full_12" else TIER1_CORE_FAMILIES
    encoder = BinarySpikeEncoder(families=families)

    forecasters: dict[str, Forecaster] = {}
    for key in dict.fromkeys(j.forecaster_key for j in jobs):
        if forecaster_factory is not None:
            forecasters[key] = forecaster_factory(key)
        elif key == "timesfm3":
            forecasters[key] = TimesFM3Forecaster(
                TimesFM3Config(
                    model_id=args.model_id,
                    multivariate=True,
                    horizon=horizon,
                )
            )
        elif key == "fake":
            forecasters[key] = FakeForecaster(name="fake_mv_t3", license_tag="APACHE_2_0")
        elif key == "log_har":
            forecasters[key] = LogHARHoDForecaster(use_calendar=True, alpha=1.0)
        else:
            raise ValueError(f"Unsupported forecaster key: {key!r}")

    loaded_panels: dict[str, PanelDataset] = {
        spec.panel_id: load_panel_cache(cache_dir, spec.panel_id) for spec in specs
    }
    # Only query the exact horizon-aligned shock offset -(horizon_step - 1) so post-shock
    # neighbors (0, +1, +2) do not burn live GPU budget without contributing h-step residuals.
    replay_offsets: tuple[int, ...] = (-(horizon_step - 1),)
    sealed_count = 0

    def _seal_live_calibrated(cal_run: Any, policy: str) -> None:
        nonlocal sealed_count
        live_cal_bundle = cal_run.bundles[-1]
        if live_cal_bundle.origin_ts != live_origin_ts:
            raise RuntimeError(
                f"Expected final calibrated bundle at {live_origin_ts.isoformat()}, "
                f"got {live_cal_bundle.origin_ts.isoformat()}"
            )
        receipt = seal_lock(
            live_cal_bundle,
            event=event,
            horizon_step=horizon_step,
            policy_name=policy,
            output_dir=output_dir,
            clock=clock,
        )
        sealed_count += 1
        print(
            f"Sealed [{sealed_count:02d}] {receipt.lock_id} "
            f"sha256={receipt.sha256[:16]} -> {receipt.lock_path}"
        )

    pending_ecc_jobs: list[
        tuple[PanelDataset, _SealJob, ExperimentCellSpec, Forecaster, ForecastRun]
    ] = []

    # Phase 1: Seal all fast locks first (log_har CPU baseline, then single-window LiveOrigin
    # native locks) before running any multi-origin ECC-Pure post-cutoff GPU replay.
    for job in jobs:
        forecaster = forecasters[job.forecaster_key]
        for spec in specs:
            panel = loaded_panels[spec.panel_id]
            for target in targets:
                cell_spec = ExperimentCellSpec(
                    panel_id=spec.panel_id,
                    target=target,
                    context_len=job.context_len,
                    horizon=horizon,
                    encoder=encoder,
                    underfill_policy=underfill_policy,
                    max_ffill_bars=max_ffill_bars,
                )
                live_run = run_rolling_forecasts(
                    panel,
                    calendar=calendar,
                    forecaster=forecaster,
                    spec=cell_spec,
                    schedule=LiveOrigin(live_origin_ts),
                    checkpoint_dir=checkpoint_dir,
                )

                if "native" in job.policies:
                    native_cal = OnlineCalibrationEngine.run(
                        live_run,
                        panel=panel,
                        calendar=calendar,
                        calibrator=NativeCalibrator(name="native"),
                        warmup_before_utc=None,
                    )
                    _seal_live_calibrated(native_cal, "native")

                if "ecc_pure" in job.policies:
                    pending_ecc_jobs.append((panel, job, cell_spec, forecaster, live_run))

    # Phase 2: Execute strict post-cutoff (>= 2026-09-01) ECC-Pure replays and seal locks.
    for panel, job, cell_spec, forecaster, live_run in pending_ecc_jobs:
        replay_start = _replay_start_for_panel(
            panel,
            context_len=job.context_len,
            underfill_policy=underfill_policy,
        )
        replay_run: ForecastRun | None = None
        if live_origin_ts > replay_start:
            replay_run = run_rolling_forecasts(
                panel,
                calendar=calendar,
                forecaster=forecaster,
                spec=cell_spec,
                schedule=EventAnchorGrid(
                    start_utc=replay_start,
                    end_utc=live_origin_ts,
                    neighbor_offsets=replay_offsets,
                    calm_sample_size=80,
                    seed=42,
                ),
                checkpoint_dir=checkpoint_dir,
            )

        replay_bundles = () if replay_run is None else replay_run.bundles
        combined_run = ForecastRun(
            cell_id=live_run.cell_id,
            spec=cell_spec,
            forecaster_name=forecaster.name,
            license_tag=forecaster.license_tag,
            bundles=replay_bundles + live_run.bundles,
        )
        ecc_cal = OnlineCalibrationEngine.run(
            combined_run,
            panel=panel,
            calendar=calendar,
            calibrator=ECCCalibrator(name="ecc_pure"),
            warmup_before_utc=None,
        )
        _seal_live_calibrated(ecc_cal, "ecc_pure")

    print(f"Sealed {sealed_count} lock(s) into {output_dir}")
    return 0


def _discover_lock_files(locks_dir: Path, *, force: bool) -> list[Path]:
    if not locks_dir.exists():
        raise FileNotFoundError(f"Locks directory not found: {locks_dir}")
    candidates = sorted(
        p
        for p in locks_dir.glob("*.json")
        if not p.name.endswith(".scorecard.json") and not p.name.endswith(".meta.json")
    )
    if force:
        return candidates
    unscored: list[Path] = []
    for path in candidates:
        base = path.name[:-5] if path.name.endswith(".json") else path.stem
        if not (path.parent / f"{base}.scorecard.json").exists():
            unscored.append(path)
    return unscored


def _cmd_score(args: argparse.Namespace, *, clock: Clock) -> int:
    cache_dir = Path(args.cache_dir)
    calendar: MacroCalendar | None = None
    if args.calendar is not None:
        calendar = load_calendar(Path(args.calendar), tier=cast(CalendarTier, args.tier))
    elif DEFAULT_CALENDAR_PATH.exists():
        calendar = load_calendar(DEFAULT_CALENDAR_PATH, tier=cast(CalendarTier, args.tier))

    single_mode = args.lock is not None
    if single_mode:
        lock_paths = [Path(args.lock)]
    else:
        lock_paths = _discover_lock_files(Path(args.locks_dir), force=bool(args.force))

    if not lock_paths:
        print(f"No unscored lock files found in {args.locks_dir}")
        return 0

    loaded_panels: dict[str, PanelDataset] = {}
    scored_count = 0
    skipped_unsettled = 0

    for lock_path in lock_paths:
        # Verify cryptographic digest & schema before loading cached panels so any
        # tamper immediately surfaces as TamperedLockError.
        lock_data, _ = _verify_and_parse_lock(lock_path)
        panel_id = str(lock_data["panel_id"])
        panel = loaded_panels.get(panel_id)
        if panel is None:
            panel = load_panel_cache(cache_dir, panel_id)
            loaded_panels[panel_id] = panel

        try:
            scorecard = score_lock(lock_path, panel=panel, clock=clock, calendar=calendar)
        except UnsettledTargetError as exc:
            if not single_mode and args.skip_unsettled:
                skipped_unsettled += 1
                print(f"SKIP (unsettled): {lock_path.name} ({exc})")
                continue
            raise

        scored_count += 1
        valid_outcomes = [o for o in scorecard.per_asset.values() if o.hygiene_ok]
        hits = sum(1 for o in valid_outcomes if o.hit_q90)
        mean_pb = (
            math.fsum(o.pinball_q90 for o in valid_outcomes) / len(valid_outcomes)
            if valid_outcomes
            else math.nan
        )
        print(
            f"Scored {scorecard.lock_id}: sha256_ok={scorecard.sha256_verified} "
            f"hits={hits}/{len(valid_outcomes)} mean_pinball_q90={mean_pb:.4f} "
            f"-> {scorecard.scorecard_path}"
        )

    print(f"Scored {scored_count} lock(s) (skipped_unsettled={skipped_unsettled})")
    return 0


@dataclass(frozen=True)
class _MatrixJob:
    """Declarative specification for one benchmark matrix cell."""

    suite: Literal["core", "dense", "ablations"]
    cell_label: str
    panel_id: str
    target: TargetKind
    tier: CalendarTier
    forecaster_key: str
    encoder_kind: EncoderKind
    context_len: int | None
    schedule_kind: Literal["event_anchor", "dense"]
    period: MatrixPeriod
    underfill_policy: UnderfillPolicy
    policies: tuple[str, ...]


def _parse_forecasters_selection(raw: str) -> set[str]:
    tokens = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not tokens:
        raise ValueError("--forecasters must specify at least one forecaster key")
    invalid = [tok for tok in tokens if tok not in _VALID_MATRIX_FORECASTERS]
    if invalid:
        raise ValueError(
            f"Unsupported --forecasters value(s) {invalid}; "
            f"expected subset of {sorted(_VALID_MATRIX_FORECASTERS)}"
        )
    selected: set[str] = set()
    for tok in tokens:
        if tok == "all":
            selected.update({"timesfm3", "log_har", "quantile_reg", "lightgbm"})
        elif tok == "baselines":
            selected.update({"log_har", "quantile_reg", "lightgbm"})
        else:
            selected.add(tok)
    return selected


def _parse_horizons(raw: str) -> tuple[int, ...]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("--horizons must specify at least one positive integer")
    horizons: list[int] = []
    for part in parts:
        val = int(part)
        if val < 1:
            raise ValueError(f"Horizon step must be >= 1, got {val}")
        if val not in horizons:
            horizons.append(val)
    return tuple(horizons)


def _earliest_origin_for_panel(
    panel: PanelDataset,
    *,
    base_start_utc: datetime,
    context_len: int | None,
    underfill_policy: UnderfillPolicy,
) -> datetime:
    """Return earliest UTC origin >= base_start_utc satisfying settled-bar history."""
    start = ensure_utc_datetime(base_start_utc, "base_start_utc")
    n_bars = len(panel.timestamps_utc)
    if n_bars == 0:
        return start
    ts_secs = np.asarray(panel.timestamps_utc, dtype="datetime64[s]").astype(np.int64)
    min_settled = _EPOCH_UTC + timedelta(seconds=int(ts_secs[0]) + 3600)
    if min_settled > start:
        start = min_settled
    if underfill_policy == "strict" and context_len is not None:
        if n_bars < context_len:
            raise ValueError(
                f"Panel {panel.spec.panel_id!r} has {n_bars} bars, fewer than strict "
                f"context_len={context_len}"
            )
        min_strict = _EPOCH_UTC + timedelta(seconds=int(ts_secs[context_len - 1]) + 3600)
        if min_strict > start:
            start = min_strict
    return start


def _build_encoder(encoder_kind: EncoderKind, tier: CalendarTier) -> CovariateEncoder:
    if encoder_kind == "hod":
        return HoDFourierEncoder()
    families = FULL_12_FAMILIES if tier == "full_12" else TIER1_CORE_FAMILIES
    if encoder_kind == "binary":
        return BinarySpikeEncoder(families=families)
    if encoder_kind == "ramp":
        return SignedRampEncoder(families=families)
    raise ValueError(f"Unsupported encoder_kind: {encoder_kind!r}")


def _build_calibrator(policy: str) -> Calibrator:
    if policy == "native":
        return NativeCalibrator(name="native")
    if policy == "aci":
        return ACICalibrator(name="aci")
    if policy == "vcpi":
        return VCPICalibrator(name="vcpi")
    if policy == "ecc_pure":
        return ECCCalibrator(name="ecc_pure")
    if policy == "ecc_warmed":
        return ECCCalibrator(name="ecc_warmed")
    raise ValueError(f"Unsupported calibration policy: {policy!r}")


def _ctx_tag(context_len: int | None) -> str:
    return f"ctx{context_len}" if context_len is not None else "expand"


def _build_matrix_jobs(
    *,
    suite: MatrixSuite,
    selected_forecasters: set[str],
    core_contexts: tuple[int, ...],
    dense_context: int,
    ablation_contexts: tuple[int, ...],
    max_context: int,
    underfill_policy: UnderfillPolicy,
    include_pre_cutoff: bool,
) -> tuple[_MatrixJob, ...]:
    jobs: list[_MatrixJob] = []

    def _add(
        *,
        job_suite: Literal["core", "dense", "ablations"],
        prefix: str,
        panel_id: str,
        target: TargetKind,
        tier: CalendarTier,
        fkey: str,
        enc: EncoderKind,
        ctx: int | None,
        sched: Literal["event_anchor", "dense"],
        period: MatrixPeriod,
        uf_policy: UnderfillPolicy,
        policies: tuple[str, ...],
    ) -> None:
        p_tag = "post" if period == "post_cutoff" else "pre"
        uf_suffix = f"__{uf_policy}" if uf_policy == "truncate_and_record" else ""
        label = (
            f"{prefix}__{p_tag}__{panel_id}__{target}__{tier}__{fkey}__{_ctx_tag(ctx)}{uf_suffix}"
        )
        jobs.append(
            _MatrixJob(
                suite=job_suite,
                cell_label=label,
                panel_id=panel_id,
                target=target,
                tier=tier,
                forecaster_key=fkey,
                encoder_kind=enc,
                context_len=ctx,
                schedule_kind=sched,
                period=period,
                underfill_policy=uf_policy,
                policies=policies,
            )
        )

    # 1. Core Scaling Sweep (EventAnchorGrid, CME 23/5 x log_rv_gk x tier1_core)
    if suite in ("core", "all"):
        periods: tuple[MatrixPeriod, ...] = (
            ("post_cutoff", "pre_cutoff") if include_pre_cutoff else ("post_cutoff",)
        )
        for period in periods:
            core_policies = ("native", "ecc_pure") if period == "post_cutoff" else ("native",)
            if "timesfm3" in selected_forecasters:
                for fkey, enc in (
                    ("timesfm3_t1_uni", "hod"),
                    ("timesfm3_t2_mv_hod", "hod"),
                    ("timesfm3_t3_mv_binary", "binary"),
                    ("timesfm3_t4_mv_ramp", "ramp"),
                ):
                    for ctx in core_contexts:
                        _add(
                            job_suite="core",
                            prefix="core",
                            panel_id=CME_PANEL_SPEC.panel_id,
                            target="log_rv_gk",
                            tier="tier1_core",
                            fkey=fkey,
                            enc=cast(EncoderKind, enc),
                            ctx=ctx,
                            sched="event_anchor",
                            period=period,
                            uf_policy=underfill_policy,
                            policies=core_policies,
                        )
            if "log_har" in selected_forecasters:
                for fkey, enc in (("log_har_b0", "hod"), ("log_har_b1", "binary")):
                    _add(
                        job_suite="core",
                        prefix="core",
                        panel_id=CME_PANEL_SPEC.panel_id,
                        target="log_rv_gk",
                        tier="tier1_core",
                        fkey=fkey,
                        enc=cast(EncoderKind, enc),
                        ctx=None,
                        sched="event_anchor",
                        period=period,
                        uf_policy=underfill_policy,
                        policies=core_policies,
                    )
            if "quantile_reg" in selected_forecasters:
                _add(
                    job_suite="core",
                    prefix="core",
                    panel_id=CME_PANEL_SPEC.panel_id,
                    target="log_rv_gk",
                    tier="tier1_core",
                    fkey="quantile_reg",
                    enc="binary",
                    ctx=None,
                    sched="event_anchor",
                    period=period,
                    uf_policy=underfill_policy,
                    policies=core_policies,
                )
            if "lightgbm" in selected_forecasters:
                _add(
                    job_suite="core",
                    prefix="core",
                    panel_id=CME_PANEL_SPEC.panel_id,
                    target="log_rv_gk",
                    tier="tier1_core",
                    fkey="lightgbm",
                    enc="binary",
                    ctx=None,
                    sched="event_anchor",
                    period=period,
                    uf_policy=underfill_policy,
                    policies=core_policies,
                )
            if "timesfm25" in selected_forecasters:
                for ctx in core_contexts:
                    _add(
                        job_suite="core",
                        prefix="core",
                        panel_id=CME_PANEL_SPEC.panel_id,
                        target="log_rv_gk",
                        tier="tier1_core",
                        fkey="timesfm25",
                        enc="hod",
                        ctx=ctx,
                        sched="event_anchor",
                        period=period,
                        uf_policy=underfill_policy,
                        policies=core_policies,
                    )
            if "chronos2" in selected_forecasters:
                for ctx in core_contexts:
                    if ctx <= 8192:
                        _add(
                            job_suite="core",
                            prefix="core",
                            panel_id=CME_PANEL_SPEC.panel_id,
                            target="log_rv_gk",
                            tier="tier1_core",
                            fkey="chronos2",
                            enc="hod",
                            ctx=ctx,
                            sched="event_anchor",
                            period=period,
                            uf_policy=underfill_policy,
                            policies=core_policies,
                        )
            if "fake" in selected_forecasters:
                for fkey, enc in (
                    ("fake_t2_hod", "hod"),
                    ("fake_t3_binary", "binary"),
                    ("fake_t4_ramp", "ramp"),
                ):
                    for ctx in core_contexts:
                        _add(
                            job_suite="core",
                            prefix="core",
                            panel_id=CME_PANEL_SPEC.panel_id,
                            target="log_rv_gk",
                            tier="tier1_core",
                            fkey=fkey,
                            enc=cast(EncoderKind, enc),
                            ctx=ctx,
                            sched="event_anchor",
                            period=period,
                            uf_policy=underfill_policy,
                            policies=core_policies,
                        )

    # 2. Dense Contiguous Calibration Strip (DenseContiguousGrid post-cutoff CME log_rv_gk @ 2048)
    if suite in ("dense", "all"):
        dense_policies: tuple[str, ...] = (
            ("native", "aci", "vcpi", "ecc_pure", "ecc_warmed")
            if include_pre_cutoff
            else ("native", "aci", "vcpi", "ecc_pure")
        )
        if "timesfm3" in selected_forecasters:
            _add(
                job_suite="dense",
                prefix="dense",
                panel_id=CME_PANEL_SPEC.panel_id,
                target="log_rv_gk",
                tier="tier1_core",
                fkey="timesfm3_t3_mv_binary",
                enc="binary",
                ctx=dense_context,
                sched="dense",
                period="post_cutoff",
                uf_policy=underfill_policy,
                policies=dense_policies,
            )
        if "log_har" in selected_forecasters:
            _add(
                job_suite="dense",
                prefix="dense",
                panel_id=CME_PANEL_SPEC.panel_id,
                target="log_rv_gk",
                tier="tier1_core",
                fkey="log_har_b1",
                enc="binary",
                ctx=None,
                sched="dense",
                period="post_cutoff",
                uf_policy=underfill_policy,
                policies=dense_policies,
            )
        if "quantile_reg" in selected_forecasters:
            _add(
                job_suite="dense",
                prefix="dense",
                panel_id=CME_PANEL_SPEC.panel_id,
                target="log_rv_gk",
                tier="tier1_core",
                fkey="quantile_reg_dense",
                enc="binary",
                ctx=None,
                sched="dense",
                period="post_cutoff",
                uf_policy=underfill_policy,
                policies=dense_policies,
            )
        if "lightgbm" in selected_forecasters:
            _add(
                job_suite="dense",
                prefix="dense",
                panel_id=CME_PANEL_SPEC.panel_id,
                target="log_rv_gk",
                tier="tier1_core",
                fkey="lightgbm_dense",
                enc="binary",
                ctx=None,
                sched="dense",
                period="post_cutoff",
                uf_policy=underfill_policy,
                policies=dense_policies,
            )
        if "fake" in selected_forecasters:
            _add(
                job_suite="dense",
                prefix="dense",
                panel_id=CME_PANEL_SPEC.panel_id,
                target="log_rv_gk",
                tier="tier1_core",
                fkey="fake_t3_binary",
                enc="binary",
                ctx=dense_context,
                sched="dense",
                period="post_cutoff",
                uf_policy=underfill_policy,
                policies=dense_policies,
            )

    # 3. Targeted One-Factor Ablations (EventAnchorGrid post-cutoff)
    if suite in ("ablations", "all"):
        abl_policies = ("native", "ecc_pure")

        # (a) ilar_gk on CME 23/5
        if "timesfm3" in selected_forecasters:
            for fkey, enc in (
                ("timesfm3_t2_mv_hod", "hod"),
                ("timesfm3_t3_mv_binary", "binary"),
                ("timesfm3_t4_mv_ramp", "ramp"),
            ):
                for ctx in ablation_contexts:
                    _add(
                        job_suite="ablations",
                        prefix="ablation_ilar",
                        panel_id=CME_PANEL_SPEC.panel_id,
                        target="ilar_gk",
                        tier="tier1_core",
                        fkey=fkey,
                        enc=cast(EncoderKind, enc),
                        ctx=ctx,
                        sched="event_anchor",
                        period="post_cutoff",
                        uf_policy=underfill_policy,
                        policies=abl_policies,
                    )
        if "log_har" in selected_forecasters:
            _add(
                job_suite="ablations",
                prefix="ablation_ilar",
                panel_id=CME_PANEL_SPEC.panel_id,
                target="ilar_gk",
                tier="tier1_core",
                fkey="log_har_b1",
                enc="binary",
                ctx=None,
                sched="event_anchor",
                period="post_cutoff",
                uf_policy=underfill_policy,
                policies=abl_policies,
            )
        if "fake" in selected_forecasters:
            for ctx in ablation_contexts:
                _add(
                    job_suite="ablations",
                    prefix="ablation_ilar",
                    panel_id=CME_PANEL_SPEC.panel_id,
                    target="ilar_gk",
                    tier="tier1_core",
                    fkey="fake_t3_binary",
                    enc="binary",
                    ctx=ctx,
                    sched="event_anchor",
                    period="post_cutoff",
                    uf_policy=underfill_policy,
                    policies=abl_policies,
                )

        # (b) log_rv_parkinson sensitivity parity on CME 23/5
        if "timesfm3" in selected_forecasters:
            for ctx in ablation_contexts:
                _add(
                    job_suite="ablations",
                    prefix="ablation_parkinson",
                    panel_id=CME_PANEL_SPEC.panel_id,
                    target="log_rv_parkinson",
                    tier="tier1_core",
                    fkey="timesfm3_t3_mv_binary",
                    enc="binary",
                    ctx=ctx,
                    sched="event_anchor",
                    period="post_cutoff",
                    uf_policy=underfill_policy,
                    policies=abl_policies,
                )
        if "log_har" in selected_forecasters:
            _add(
                job_suite="ablations",
                prefix="ablation_parkinson",
                panel_id=CME_PANEL_SPEC.panel_id,
                target="log_rv_parkinson",
                tier="tier1_core",
                fkey="log_har_b1",
                enc="binary",
                ctx=None,
                sched="event_anchor",
                period="post_cutoff",
                uf_policy=underfill_policy,
                policies=abl_policies,
            )
        if "fake" in selected_forecasters:
            for ctx in ablation_contexts:
                _add(
                    job_suite="ablations",
                    prefix="ablation_parkinson",
                    panel_id=CME_PANEL_SPEC.panel_id,
                    target="log_rv_parkinson",
                    tier="tier1_core",
                    fkey="fake_t3_binary",
                    enc="binary",
                    ctx=ctx,
                    sched="event_anchor",
                    period="post_cutoff",
                    uf_policy=underfill_policy,
                    policies=abl_policies,
                )

        # (c) full_12 vs tier1_core on CME 23/5
        if "timesfm3" in selected_forecasters:
            for fkey, enc in (
                ("timesfm3_t3_mv_binary", "binary"),
                ("timesfm3_t4_mv_ramp", "ramp"),
            ):
                for ctx in ablation_contexts:
                    _add(
                        job_suite="ablations",
                        prefix="ablation_full12",
                        panel_id=CME_PANEL_SPEC.panel_id,
                        target="log_rv_gk",
                        tier="full_12",
                        fkey=fkey,
                        enc=cast(EncoderKind, enc),
                        ctx=ctx,
                        sched="event_anchor",
                        period="post_cutoff",
                        uf_policy=underfill_policy,
                        policies=abl_policies,
                    )
        if "log_har" in selected_forecasters:
            _add(
                job_suite="ablations",
                prefix="ablation_full12",
                panel_id=CME_PANEL_SPEC.panel_id,
                target="log_rv_gk",
                tier="full_12",
                fkey="log_har_b1",
                enc="binary",
                ctx=None,
                sched="event_anchor",
                period="post_cutoff",
                uf_policy=underfill_policy,
                policies=abl_policies,
            )
        if "fake" in selected_forecasters:
            for ctx in ablation_contexts:
                _add(
                    job_suite="ablations",
                    prefix="ablation_full12",
                    panel_id=CME_PANEL_SPEC.panel_id,
                    target="log_rv_gk",
                    tier="full_12",
                    fkey="fake_t3_binary",
                    enc="binary",
                    ctx=ctx,
                    sched="event_anchor",
                    period="post_cutoff",
                    uf_policy=underfill_policy,
                    policies=abl_policies,
                )

        # (d) Crypto 24/7 standard contexts (<= 8192) & baselines BEFORE max-context 15360 probes
        # so any CUDA OOM -> CPU fallback on ctx=15360 never degrades earlier GPU cells.
        for crypto_target in ("log_rv_gk", "ilar_gk"):
            tgt = cast(TargetKind, crypto_target)
            if "timesfm3" in selected_forecasters:
                for ctx in ablation_contexts:
                    _add(
                        job_suite="ablations",
                        prefix="ablation_crypto",
                        panel_id=CRYPTO_PANEL_SPEC.panel_id,
                        target=tgt,
                        tier="tier1_core",
                        fkey="timesfm3_t3_mv_binary",
                        enc="binary",
                        ctx=ctx,
                        sched="event_anchor",
                        period="post_cutoff",
                        uf_policy=underfill_policy,
                        policies=abl_policies,
                    )
            if "log_har" in selected_forecasters:
                _add(
                    job_suite="ablations",
                    prefix="ablation_crypto",
                    panel_id=CRYPTO_PANEL_SPEC.panel_id,
                    target=tgt,
                    tier="tier1_core",
                    fkey="log_har_b1",
                    enc="binary",
                    ctx=None,
                    sched="event_anchor",
                    period="post_cutoff",
                    uf_policy=underfill_policy,
                    policies=abl_policies,
                )
            if "fake" in selected_forecasters:
                for ctx in ablation_contexts:
                    _add(
                        job_suite="ablations",
                        prefix="ablation_crypto",
                        panel_id=CRYPTO_PANEL_SPEC.panel_id,
                        target=tgt,
                        tier="tier1_core",
                        fkey="fake_t3_binary",
                        enc="binary",
                        ctx=ctx,
                        sched="event_anchor",
                        period="post_cutoff",
                        uf_policy=underfill_policy,
                        policies=abl_policies,
                    )

        # (d-max) Crypto 24/7 strict max-context (15360) probes placed at tail of matrix
        if max_context not in ablation_contexts:
            for crypto_target in ("log_rv_gk", "ilar_gk"):
                tgt = cast(TargetKind, crypto_target)
                if "timesfm3" in selected_forecasters:
                    _add(
                        job_suite="ablations",
                        prefix="ablation_crypto",
                        panel_id=CRYPTO_PANEL_SPEC.panel_id,
                        target=tgt,
                        tier="tier1_core",
                        fkey="timesfm3_t3_mv_binary",
                        enc="binary",
                        ctx=max_context,
                        sched="event_anchor",
                        period="post_cutoff",
                        uf_policy=underfill_policy,
                        policies=abl_policies,
                    )
                if "fake" in selected_forecasters:
                    _add(
                        job_suite="ablations",
                        prefix="ablation_crypto",
                        panel_id=CRYPTO_PANEL_SPEC.panel_id,
                        target=tgt,
                        tier="tier1_core",
                        fkey="fake_t3_binary",
                        enc="binary",
                        ctx=max_context,
                        sched="event_anchor",
                        period="post_cutoff",
                        uf_policy=underfill_policy,
                        policies=abl_policies,
                    )

        # (e) Explicit truncate_and_record max-history ctx=15360 probe on CME 23/5 (tail)
        if "timesfm3" in selected_forecasters:
            _add(
                job_suite="ablations",
                prefix="ablation_cme_maxhist",
                panel_id=CME_PANEL_SPEC.panel_id,
                target="log_rv_gk",
                tier="tier1_core",
                fkey="timesfm3_t3_mv_binary",
                enc="binary",
                ctx=max_context,
                sched="event_anchor",
                period="post_cutoff",
                uf_policy="truncate_and_record",
                policies=abl_policies,
            )
        if "fake" in selected_forecasters:
            _add(
                job_suite="ablations",
                prefix="ablation_cme_maxhist",
                panel_id=CME_PANEL_SPEC.panel_id,
                target="log_rv_gk",
                tier="tier1_core",
                fkey="fake_t3_binary",
                enc="binary",
                ctx=max_context,
                sched="event_anchor",
                period="post_cutoff",
                uf_policy="truncate_and_record",
                policies=abl_policies,
            )

    return tuple(jobs)


def _instantiate_matrix_forecaster(
    key: str,
    *,
    model_id: str,
    horizon: int,
    shared_timesfm3_backend: list[_LazyTimesFM3EvaluatorBackend | None],
    forecaster_factory: ForecasterFactory | None,
) -> Forecaster:
    if forecaster_factory is not None:
        return forecaster_factory(key)

    if key.startswith("timesfm3_"):
        multivariate = key != "timesfm3_t1_uni"
        cfg = TimesFM3Config(model_id=model_id, multivariate=multivariate, horizon=horizon)
        if shared_timesfm3_backend[0] is None:
            shared_timesfm3_backend[0] = _LazyTimesFM3EvaluatorBackend(cfg)
        return TimesFM3Forecaster(cfg, model_backend=shared_timesfm3_backend[0], name=key)
    if key == "log_har_b0":
        return LogHARHoDForecaster(use_calendar=False, alpha=1.0, name="log_har_hod")
    if key == "log_har_b1":
        return LogHARHoDForecaster(use_calendar=True, alpha=1.0, name="log_har_hod_cal")
    if key == "quantile_reg":
        return QuantileRegForecaster(use_calendar=True, refit_every_n_bars=1)
    if key == "quantile_reg_dense":
        return QuantileRegForecaster(use_calendar=True, refit_every_n_bars=24)
    if key == "lightgbm":
        return LightGBMForecaster(use_calendar=True, refit_every_n_bars=1)
    if key == "lightgbm_dense":
        return LightGBMForecaster(use_calendar=True, refit_every_n_bars=24)
    if key == "timesfm25":
        return TimesFM25Forecaster(name="timesfm25")
    if key == "chronos2":
        return Chronos2Forecaster(name="chronos2")
    if key.startswith("fake_"):
        return FakeForecaster(name=key, license_tag="APACHE_2_0")
    raise ValueError(f"Unsupported matrix forecaster key: {key!r}")


def _make_schedule(
    job: _MatrixJob,
    *,
    start_utc: datetime,
    end_utc: datetime,
    calm_sample_size: int,
    seed: int,
) -> OriginSchedule:
    if job.schedule_kind == "dense":
        return DenseContiguousGrid(start_utc=start_utc, end_utc=end_utc)
    return EventAnchorGrid(
        start_utc=start_utc,
        end_utc=end_utc,
        calm_sample_size=calm_sample_size,
        seed=seed,
    )


def _cmd_run_matrix(
    args: argparse.Namespace,
    *,
    forecaster_factory: ForecasterFactory | None = None,
) -> int:
    suite = cast(MatrixSuite, args.suite)
    selected_forecasters = _parse_forecasters_selection(args.forecasters)
    horizons = _parse_horizons(args.horizons)
    max_horizon = max(4, max(horizons))
    underfill_policy = cast(UnderfillPolicy, args.underfill_policy)
    max_ffill_bars = int(args.max_ffill_bars)
    if max_ffill_bars < 0:
        raise ValueError(f"--max-ffill-bars must be >= 0, got {max_ffill_bars}")
    calm_sample_size = int(args.calm_sample_size)
    if calm_sample_size < 0:
        raise ValueError(f"--calm-sample-size must be >= 0, got {calm_sample_size}")
    seed = int(args.seed)

    if args.contexts is not None:
        override_ctxs = _parse_contexts(args.contexts)
        core_contexts = override_ctxs
        dense_context = override_ctxs[0]
        ablation_contexts = override_ctxs
    else:
        core_contexts = DEFAULT_CORE_CONTEXTS
        dense_context = DEFAULT_DENSE_CONTEXT
        ablation_contexts = DEFAULT_ABLATION_CONTEXTS

    max_context = int(args.max_context)
    if max_context < 1:
        raise ValueError(f"--max-context must be >= 1, got {max_context}")

    post_start = parse_utc_iso(args.post_start, "--post-start")
    if post_start < TIMESFM3_CUTOFF_UTC:
        raise ValueError(
            f"--post-start ({format_utc_iso(post_start)}) must be >= "
            f"{format_utc_iso(TIMESFM3_CUTOFF_UTC)} (ADR-0003 strict post-cutoff quarantine)"
        )
    pre_start = parse_utc_iso(args.pre_start, "--pre-start")
    if args.include_pre_cutoff and pre_start >= TIMESFM3_CUTOFF_UTC:
        raise ValueError(
            f"--pre-start ({format_utc_iso(pre_start)}) must be strictly before "
            f"{format_utc_iso(TIMESFM3_CUTOFF_UTC)}"
        )

    jobs = _build_matrix_jobs(
        suite=suite,
        selected_forecasters=selected_forecasters,
        core_contexts=core_contexts,
        dense_context=dense_context,
        ablation_contexts=ablation_contexts,
        max_context=max_context,
        underfill_policy=underfill_policy,
        include_pre_cutoff=bool(args.include_pre_cutoff),
    )

    if args.dry_run:
        print(
            f"[DRY-RUN] suite={suite} forecasters={sorted(selected_forecasters)} "
            f"horizons={list(horizons)} max_ffill_bars={max_ffill_bars} "
            f"include_pre_cutoff={bool(args.include_pre_cutoff)} "
            f"output_dir={args.output_dir}"
        )
        total_reports = 0
        for idx, job in enumerate(jobs, start=1):
            total_reports += len(job.policies) * len(horizons)
            print(
                f"  cell[{idx:03d}] {job.suite:9s} | {job.period:11s} | {job.panel_id:11s} | "
                f"{job.target:16s} | {job.tier:10s} | {job.forecaster_key:22s} | "
                f"{_ctx_tag(job.context_len):8s} | {job.underfill_policy:19s} | "
                f"{job.schedule_kind:12s} | policies={','.join(job.policies)}"
            )
        print(
            f"[DRY-RUN] Total planned cells: {len(jobs)}, "
            f"total reports: {total_reports} (no files written)"
        )
        return 0

    if not jobs:
        raise ValueError(
            f"No matrix cells matched --suite {suite!r} with --forecasters {args.forecasters!r}"
        )

    cache_dir = Path(args.cache_dir)
    calendar_path = Path(args.calendar)
    output_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None

    loaded_panels: dict[str, PanelDataset] = {
        pid: load_panel_cache(cache_dir, pid)
        for pid in sorted({job.panel_id for job in jobs})
    }
    loaded_calendars: dict[CalendarTier, MacroCalendar] = {
        tier: load_calendar(calendar_path, tier=tier)
        for tier in sorted({job.tier for job in jobs})
    }

    if args.end is not None:
        global_end_utc = parse_utc_iso(args.end, "--end")
    else:
        latest_secs = [
            int(np.asarray(p.timestamps_utc, dtype="datetime64[s]").astype(np.int64)[-1]) + 3600
            for p in loaded_panels.values()
            if len(p.timestamps_utc) > 0
        ]
        if not latest_secs:
            raise ValueError("Loaded panel cache(s) contain 0 bars; cannot infer --end")
        global_end_utc = _EPOCH_UTC + timedelta(seconds=max(latest_secs))

    # Compute common strict start origin for Core Scaling Sweep per period so all context
    # lengths and expanding baselines score the exact same origin set.
    core_common_start: dict[MatrixPeriod, datetime] = {}
    for period in ("post_cutoff", "pre_cutoff"):
        period_core_jobs = [j for j in jobs if j.suite == "core" and j.period == period]
        if not period_core_jobs:
            continue
        cme_panel = loaded_panels[CME_PANEL_SPEC.panel_id]
        base_start = post_start if period == "post_cutoff" else pre_start
        strict_ctxs = [
            j.context_len
            for j in period_core_jobs
            if j.context_len is not None and j.underfill_policy == "strict"
        ]
        max_core_ctx = max(strict_ctxs) if strict_ctxs else None
        core_common_start[period] = _earliest_origin_for_panel(
            cme_panel,
            base_start_utc=base_start,
            context_len=max_core_ctx,
            underfill_policy="strict" if max_core_ctx is not None else underfill_policy,
        )

    forecasters_cache: dict[str, Forecaster] = {}
    shared_timesfm3_backend: list[_LazyTimesFM3EvaluatorBackend | None] = [None]
    reports: dict[str, EvaluationReport] = {}

    for job_idx, job in enumerate(jobs, start=1):
        t_job = time.perf_counter()
        forecaster = forecasters_cache.get(job.forecaster_key)
        if forecaster is None:
            forecaster = _instantiate_matrix_forecaster(
                job.forecaster_key,
                model_id=args.model_id,
                horizon=max_horizon,
                shared_timesfm3_backend=shared_timesfm3_backend,
                forecaster_factory=forecaster_factory,
            )
            forecasters_cache[job.forecaster_key] = forecaster

        panel = loaded_panels[job.panel_id]
        calendar = loaded_calendars[job.tier]
        encoder = _build_encoder(job.encoder_kind, job.tier)

        cell_spec = ExperimentCellSpec(
            panel_id=job.panel_id,
            target=job.target,
            context_len=job.context_len,
            horizon=max_horizon,
            encoder=encoder,
            underfill_policy=job.underfill_policy,
            max_ffill_bars=max_ffill_bars,
        )

        if job.suite == "core":
            eff_start = core_common_start[job.period]
        else:
            base_start = post_start if job.period == "post_cutoff" else pre_start
            eff_start = _earliest_origin_for_panel(
                panel,
                base_start_utc=base_start,
                context_len=job.context_len,
                underfill_policy=job.underfill_policy,
            )

        eff_end = TIMESFM3_CUTOFF_UTC if job.period == "pre_cutoff" else global_end_utc
        if eff_end <= eff_start:
            raise ValueError(
                f"Matrix cell {job.cell_label!r} has empty origin window "
                f"[{format_utc_iso(eff_start)}, {format_utc_iso(eff_end)})"
            )

        schedule = _make_schedule(
            job,
            start_utc=eff_start,
            end_utc=eff_end,
            calm_sample_size=calm_sample_size,
            seed=seed,
        )
        forecast_run = run_rolling_forecasts(
            panel,
            calendar=calendar,
            forecaster=forecaster,
            spec=cell_spec,
            schedule=schedule,
            checkpoint_dir=checkpoint_dir,
        )

        warmup_run: ForecastRun | None = None
        if "ecc_warmed" in job.policies:
            pre_eff_start = _earliest_origin_for_panel(
                panel,
                base_start_utc=pre_start,
                context_len=job.context_len,
                underfill_policy=job.underfill_policy,
            )
            if TIMESFM3_CUTOFF_UTC > pre_eff_start:
                warmup_schedule = _make_schedule(
                    job,
                    start_utc=pre_eff_start,
                    end_utc=TIMESFM3_CUTOFF_UTC,
                    calm_sample_size=calm_sample_size,
                    seed=seed,
                )
                warmup_run = run_rolling_forecasts(
                    panel,
                    calendar=calendar,
                    forecaster=forecaster,
                    spec=cell_spec,
                    schedule=warmup_schedule,
                    checkpoint_dir=checkpoint_dir,
                )

        for policy in job.policies:
            calibrator = _build_calibrator(policy)
            if policy == "ecc_warmed":
                pre_bundles = () if warmup_run is None else warmup_run.bundles
                if not pre_bundles:
                    print(
                        f"NOTICE: skipping ecc_warmed for {job.cell_label} "
                        "(zero pre-cutoff warmup bundles available)",
                        file=sys.stderr,
                    )
                    continue
                combined_run = ForecastRun(
                    cell_id=forecast_run.cell_id,
                    spec=cell_spec,
                    forecaster_name=forecaster.name,
                    license_tag=forecaster.license_tag,
                    bundles=pre_bundles + forecast_run.bundles,
                )
                cal_run = OnlineCalibrationEngine.run(
                    combined_run,
                    panel=panel,
                    calendar=calendar,
                    calibrator=calibrator,
                    warmup_before_utc=TIMESFM3_CUTOFF_UTC,
                )
            else:
                cal_run = OnlineCalibrationEngine.run(
                    forecast_run,
                    panel=panel,
                    calendar=calendar,
                    calibrator=calibrator,
                    warmup_before_utc=None,
                )

            for h_step in horizons:
                report_key = f"{job.cell_label}__{policy}__h{h_step}"
                reports[report_key] = evaluate(
                    cal_run,
                    panel=panel,
                    calendar=calendar,
                    horizon_step=h_step,
                    allow_mixed_regimes=False,
                )

        print(
            f"[{job_idx:02d}/{len(jobs):02d}] {job.cell_label} "
            f"({len(forecast_run.bundles)} origins, {time.perf_counter() - t_job:.1f}s)",
            flush=True,
        )

    metadata: dict[str, Any] = {
        "suite": suite,
        "forecasters": sorted(selected_forecasters),
        "horizons": list(horizons),
        "core_contexts": list(core_contexts),
        "dense_context": dense_context,
        "ablation_contexts": list(ablation_contexts),
        "max_context": max_context,
        "max_ffill_bars": max_ffill_bars,
        "underfill_policy": underfill_policy,
        "include_pre_cutoff": bool(args.include_pre_cutoff),
        "pre_start_utc": format_utc_iso(pre_start),
        "post_start_utc": format_utc_iso(post_start),
        "end_utc": format_utc_iso(global_end_utc),
        "calm_sample_size": calm_sample_size,
        "seed": seed,
    }
    reports_path = save_reports_json(
        reports,
        output_dir / "reports.json",
        metadata=metadata,
    )
    print(f"Saved {len(reports)} evaluation report(s) -> {reports_path}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reports = load_reports_json(input_path)
    md_text = render_markdown_tables(reports)
    summary_path = output_dir / "summary.md"
    atomic_write_bytes_replace(summary_path, md_text.encode("utf-8"))
    print(f"Rendered Markdown summary ({len(reports)} report(s)) -> {summary_path}")

    if not args.no_figures:
        fig_paths = generate_figures(reports, output_dir=output_dir, dpi=int(args.dpi))
        for path in fig_paths:
            print(f"Generated figure -> {path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level MacroShock-FM CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="macroshock",
        description="MacroShock-FM benchmark and cryptographic live preregistration CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser(
        "fetch",
        help="Fetch CME 23/5 and/or Crypto 24/7 hourly panels into local Parquet cache.",
    )
    p_fetch.add_argument(
        "--panel",
        default="all",
        choices=("cme", "crypto", "all", "cme_23x5", "crypto_24x7"),
        help="Panel(s) to fetch (default: all).",
    )
    p_fetch.add_argument(
        "--start",
        default=None,
        help="Start UTC ISO-8601 timestamp (default: end - 720 days).",
    )
    p_fetch.add_argument(
        "--end",
        default=None,
        help="End UTC ISO-8601 timestamp (default: current UTC time).",
    )
    p_fetch.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local Parquet cache directory (default: .cache/panels).",
    )

    p_val = sub.add_parser(
        "validate-cal",
        help="Validate historical macro calendar alignment against cached CME panel.",
    )
    p_val.add_argument(
        "--calendar",
        type=Path,
        default=DEFAULT_CALENDAR_PATH,
        help="Path to official macro calendar JSON.",
    )
    p_val.add_argument(
        "--tier",
        default="tier1_core",
        choices=("tier1_core", "full_12"),
        help="Calendar tier to validate (default: tier1_core).",
    )
    p_val.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local Parquet cache directory (default: .cache/panels).",
    )
    p_val.add_argument(
        "--panel-id",
        default=CME_PANEL_SPEC.panel_id,
        help="Cached CME panel_id to audit (default: cme_23x5).",
    )
    p_val.add_argument(
        "--min-uplift-ratio",
        type=float,
        default=1.5,
        help="Minimum volatility uplift ratio required per family/event (default: 1.5).",
    )

    p_seal = sub.add_parser(
        "seal",
        help="Seal bar-open cryptographic h=2 preregistration locks for a scheduled Macro Event.",
    )
    p_seal.add_argument(
        "--event",
        required=True,
        help="Calendar event_id to seal (e.g., 2026-12-04_NFP, 2026-12-09_FOMC, 2026-12-10_CPI).",
    )
    p_seal.add_argument(
        "--calendar",
        type=Path,
        default=DEFAULT_CALENDAR_PATH,
        help="Path to official macro calendar JSON.",
    )
    p_seal.add_argument(
        "--tier",
        default="tier1_core",
        choices=("tier1_core", "full_12"),
        help="Calendar tier for BinarySpikeEncoder (default: tier1_core).",
    )
    p_seal.add_argument(
        "--panel",
        default="all",
        choices=("cme", "crypto", "all", "cme_23x5", "crypto_24x7"),
        help="Panel(s) to seal (default: all).",
    )
    p_seal.add_argument(
        "--targets",
        default=",".join(DEFAULT_LIVE_TARGETS),
        help="Comma-separated target kinds (default: log_rv_gk,ilar_gk).",
    )
    p_seal.add_argument(
        "--horizon-step",
        type=int,
        default=2,
        help="Target horizon step (default: 2 for ADR-0005 strict bar-open proof).",
    )
    p_seal.add_argument(
        "--forecaster",
        default="all",
        choices=("all", "timesfm3", "log_har", "fake"),
        help="Forecaster set to seal (default: all = 5 matched live configs).",
    )
    p_seal.add_argument(
        "--contexts",
        default=",".join(str(c) for c in DEFAULT_LIVE_CONTEXTS),
        help="Comma-separated TimesFM3 context lengths (default: 2048,8192).",
    )
    p_seal.add_argument(
        "--model-id",
        default="google/timesfm-3.0-pytorch",
        help="External Hugging Face model ID for TimesFM 3.0.",
    )
    p_seal.add_argument(
        "--underfill-policy",
        default="strict",
        choices=("strict", "truncate_and_record"),
        help="Context underfill handling (default: strict).",
    )
    p_seal.add_argument(
        "--max-ffill-bars",
        type=int,
        default=DEFAULT_MATRIX_MAX_FFILL_BARS,
        help="Causal forward-fill gap cap inside past_targets (default: 168 for Yahoo CME).",
    )
    p_seal.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local Parquet cache directory (default: .cache/panels).",
    )
    p_seal.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional directory for resumable forecast checkpoints during ECC-Pure replay.",
    )
    p_seal.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_LOCKS_DIR,
        help="Directory where lock .json and .sha256 files are written (default: locks).",
    )
    p_seal.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and print planned lock configs without running models or writing.",
    )

    p_score = sub.add_parser(
        "score",
        help="Verify SHA-256 integrity and score settled preregistration lock(s).",
    )
    p_score.add_argument(
        "--lock",
        type=Path,
        default=None,
        help="Single <lock_id>.json file to score.",
    )
    p_score.add_argument(
        "--locks-dir",
        type=Path,
        default=DEFAULT_LOCKS_DIR,
        help="Directory containing lock .json files to score (default: locks).",
    )
    p_score.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local Parquet cache directory with refreshed panels (default: .cache/panels).",
    )
    p_score.add_argument(
        "--calendar",
        type=Path,
        default=None,
        help="Optional calendar JSON used to exclude scheduled shock hours from 20d calm median.",
    )
    p_score.add_argument(
        "--tier",
        default="tier1_core",
        choices=("tier1_core", "full_12"),
        help="Calendar tier when --calendar is loaded (default: tier1_core).",
    )
    p_score.add_argument(
        "--force",
        action="store_true",
        help="Re-score locks in --locks-dir even if a .scorecard.json already exists.",
    )
    p_score.add_argument(
        "--skip-unsettled",
        action="store_true",
        help="In --locks-dir mode, skip locks whose target bar has not yet settled.",
    )

    p_matrix = sub.add_parser(
        "run-matrix",
        help="Execute Spec §6 benchmark matrix suites (core, dense, ablations) into reports.json.",
    )
    p_matrix.add_argument(
        "--suite",
        default="all",
        choices=("core", "dense", "ablations", "all"),
        help="Benchmark suite to run (default: all = core + dense + ablations).",
    )
    p_matrix.add_argument(
        "--forecasters",
        default="all",
        help=(
            "Comma-separated forecaster keys: all, baselines, timesfm3, log_har, quantile_reg, "
            "lightgbm, timesfm25, chronos2, fake (default: all)."
        ),
    )
    p_matrix.add_argument(
        "--contexts",
        default=None,
        help="Optional comma-separated context-length override (default: Spec §6 contexts).",
    )
    p_matrix.add_argument(
        "--max-context",
        type=int,
        default=DEFAULT_MAX_CONTEXT,
        help="Max-history context probe length for Crypto strict & CME truncate probes (15360).",
    )
    p_matrix.add_argument(
        "--horizons",
        default="1,2",
        help="Comma-separated evaluation horizons (default: 1,2 for h=1 benchmark & h=2 parity).",
    )
    p_matrix.add_argument(
        "--calendar",
        type=Path,
        default=DEFAULT_CALENDAR_PATH,
        help="Path to official macro calendar JSON.",
    )
    p_matrix.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local Parquet cache directory (default: .cache/panels).",
    )
    p_matrix.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional directory for resumable chunked forecast checkpoints.",
    )
    p_matrix.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory where reports.json is written (default: reports).",
    )
    p_matrix.add_argument(
        "--model-id",
        default="google/timesfm-3.0-pytorch",
        help="External Hugging Face model ID for TimesFM 3.0.",
    )
    p_matrix.add_argument(
        "--max-ffill-bars",
        type=int,
        default=DEFAULT_MATRIX_MAX_FFILL_BARS,
        help="Causal forward-fill gap cap inside past_targets (default: 168 for Yahoo CME).",
    )
    p_matrix.add_argument(
        "--underfill-policy",
        default="strict",
        choices=("strict", "truncate_and_record"),
        help="Context underfill policy for standard cells (default: strict).",
    )
    p_matrix.add_argument(
        "--pre-start",
        default=DEFAULT_PRE_START_UTC,
        help="Pre-cutoff diagnostic window start UTC ISO-8601 (default: 2026-05-01T00:00:00Z).",
    )
    p_matrix.add_argument(
        "--post-start",
        default=DEFAULT_POST_START_UTC,
        help="Strict post-cutoff start UTC ISO-8601 (default: 2026-09-01T00:00:00Z).",
    )
    p_matrix.add_argument(
        "--end",
        default=None,
        help="End UTC ISO-8601 timestamp (default: inferred from cached panel end).",
    )
    p_matrix.add_argument(
        "--include-pre-cutoff",
        action="store_true",
        help="Include pre-cutoff (< 2026-09-01 UTC) diagnostic cells and ECC-Warmed sensitivity.",
    )
    p_matrix.add_argument(
        "--calm-sample-size",
        type=int,
        default=80,
        help="Calm anchor count for EventAnchorGrid cells (default: 80).",
    )
    p_matrix.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for EventAnchorGrid calm control sampling (default: 42).",
    )
    p_matrix.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and print planned matrix cells without running models or writing.",
    )

    p_report = sub.add_parser(
        "report",
        help="Render regime-quarantined Markdown tables and 4 PNG figures from reports.json.",
    )
    p_report.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_REPORTS_DIR / "reports.json",
        help="Path to saved reports.json produced by `macroshock run-matrix`.",
    )
    p_report.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory where summary.md and PNG figures are written (default: reports).",
    )
    p_report.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Output PNG resolution in DPI (default: 150).",
    )
    p_report.add_argument(
        "--no-figures",
        action="store_true",
        help="Render summary.md only and skip PNG figure generation.",
    )

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    clock: Clock = utc_now,
    feed_factory: FeedFactory | None = None,
    forecaster_factory: ForecasterFactory | None = None,
) -> int:
    """CLI entrypoint returning process exit status (0 on success, non-zero on error)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "fetch":
            return _cmd_fetch(args, clock=clock, feed_factory=feed_factory)
        if args.command == "validate-cal":
            return _cmd_validate_cal(args)
        if args.command == "seal":
            return _cmd_seal(args, clock=clock, forecaster_factory=forecaster_factory)
        if args.command == "score":
            return _cmd_score(args, clock=clock)
        if args.command == "run-matrix":
            return _cmd_run_matrix(args, forecaster_factory=forecaster_factory)
        if args.command == "report":
            return _cmd_report(args)
        raise ValueError(f"Unknown command: {args.command!r}")
    except (
        LateSealError,
        ClockSkewError,
        TargetEventMismatchError,
        LockAlreadyExistsError,
        TamperedLockError,
        UnsettledTargetError,
        FileNotFoundError,
        ImportError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
