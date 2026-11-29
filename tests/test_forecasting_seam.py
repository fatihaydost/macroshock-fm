"""Seam S3 & S4 tests: causal rolling forecasting, checkpointing, Log-HAR, and TimesFM3 contract."""

from __future__ import annotations

import json
import math
import os
import sys
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from macroshock.forecasting import (
    DEFAULT_QUANTILES,
    Chronos2Forecaster,
    ContextLimitError,
    DenseContiguousGrid,
    EventAnchorGrid,
    ExperimentCellSpec,
    FakeForecaster,
    ForecastBundle,
    Forecaster,
    ForecastRun,
    LightGBMForecaster,
    LiveOrigin,
    LogHARHoDForecaster,
    NonFiniteForecastError,
    QuantileRegForecaster,
    TimesFM3BatchRequest,
    TimesFM3Config,
    TimesFM3Forecaster,
    TimesFM25Forecaster,
    UnivariateFMRequest,
    WeightHygieneError,
    run_rolling_forecasts,
)
from macroshock.market_panel import (
    BinarySpikeEncoder,
    CausalWindow,
    HoDFourierEncoder,
    HygieneFlag,
    InMemoryFeed,
    InsufficientValidHistoryError,
    MacroCalendar,
    MacroEvent,
    PanelDataset,
    PanelSpec,
    VariateLimitError,
    build_panel,
)


def _ohlcv_from_log_rv(
    timestamps: list[datetime],
    log_rv_series: np.ndarray,
    *,
    volumes: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build exact synthetic OHLCV where Garman-Klass log_rv_gk equals log_rv_series.

    For O = C = 100, H = 100 * exp(d), L = 100 * exp(-d):
        ln(C/O) = 0, ln(H/L) = 2*d => rv_gk = 0.5 * (2*d)^2 = 2 * d^2.
    Choosing d = sqrt(0.5 * exp(y)) reproduces log_rv_gk == y with zero roll gaps.
    """
    n = len(timestamps)
    d = np.sqrt(0.5 * np.exp(log_rv_series))
    open_ = np.full(n, 100.0, dtype=np.float64)
    close = np.full(n, 100.0, dtype=np.float64)
    high = 100.0 * np.exp(d)
    low = 100.0 * np.exp(-d)
    vol = np.full(n, 10_000.0, dtype=np.float64) if volumes is None else volumes.astype(np.float64)
    index = pd.DatetimeIndex(timestamps, tz=UTC).as_unit("s")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=index,
    )


def _build_synthetic_ar1_shock_panel(
    *,
    start_utc: datetime,
    n_bars: int,
    fomc_indices: tuple[int, ...],
    fomc_shock_size: float = 2.5,
    seed: int = 12345,
) -> tuple[PanelDataset, MacroCalendar, list[datetime]]:
    """Create a 2-asset CME synthetic AR(1) + HoD + FOMC shock panel and matching calendar."""
    rng = np.random.default_rng(seed)
    timestamps = [start_utc + timedelta(hours=i) for i in range(n_bars)]
    fomc_set = set(fomc_indices)

    zn_y = np.empty(n_bars, dtype=np.float64)
    cl_y = np.empty(n_bars, dtype=np.float64)
    zn_prev = -6.0
    cl_prev = -5.5
    for i, ts in enumerate(timestamps):
        hod_angle = 2.0 * math.pi * (ts.hour / 24.0)
        hod_effect = 0.35 * math.sin(hod_angle) - 0.20 * math.cos(hod_angle)
        shock = fomc_shock_size if i in fomc_set else 0.0
        zn_val = -2.4 + 0.60 * zn_prev + hod_effect + shock + float(rng.normal(0.0, 0.12))
        cl_val = -2.2 + 0.60 * cl_prev + 0.5 * hod_effect + float(rng.normal(0.0, 0.12))
        zn_y[i] = zn_val
        cl_y[i] = cl_val
        # Keep AR(1) state anchored to calm dynamics so post-shock persistence stays bounded
        zn_prev = zn_val - 0.75 * shock
        cl_prev = cl_val

    spec = PanelSpec(
        panel_id="synthetic_cme_2",
        schedule="CME_23x5",
        symbols=("ZN=F", "CL=F"),
        negative_controls={"FOMC": ("CL=F",)},
    )
    feed = InMemoryFeed(
        {
            "ZN=F": _ohlcv_from_log_rv(timestamps, zn_y),
            "CL=F": _ohlcv_from_log_rv(timestamps, cl_y),
        }
    )
    panel = build_panel(
        spec,
        feed=feed,
        start_utc=start_utc,
        end_utc=start_utc + timedelta(hours=n_bars),
    )

    events = tuple(
        MacroEvent(
            event_id=f"SYNTH_FOMC_{idx}",
            event_family="FOMC",
            scheduled_utc=timestamps[idx],
            shock_hour=timestamps[idx],
            known_before_utc=timestamps[idx] - timedelta(days=30),
            source_ref="synthetic-test",
        )
        for idx in fomc_indices
    )
    calendar = MacroCalendar(events=events, schema_version="1.0.0")
    return panel, calendar, timestamps


def _mutate_future_targets(panel: PanelDataset, origin_ts: datetime, factor: float) -> PanelDataset:
    """Clone PanelDataset and multiply ALL target values with bar_open >= origin_ts by factor."""
    origin_s = np.datetime64(origin_ts.astimezone(UTC).replace(tzinfo=None), "s")
    future_mask = panel.timestamps_utc >= origin_s
    assert bool(np.any(future_mask)), "Expected at least one bar >= origin_ts to mutate"

    mutated_targets = {}
    for target_kind, arr in panel.targets.items():
        copied = arr.copy()
        copied[:, future_mask] = copied[:, future_mask] * factor
        mutated_targets[target_kind] = copied

    mutated_close = panel.close.copy()
    mutated_close[:, future_mask] = mutated_close[:, future_mask] * factor

    return PanelDataset(
        spec=panel.spec,
        timestamps_utc=panel.timestamps_utc.copy(),
        targets=mutated_targets,
        hygiene=panel.hygiene.copy(),
        close=mutated_close,
        fingerprint=f"{panel.fingerprint}_mutated",
    )


def test_future_mutation_oracle_for_log_har_b0_and_b1() -> None:
    """Seam S3: Future-Mutation Oracle + direct h=1/h=2 shock lift for LogHAR B0 vs B1."""
    # Start 396 hours before 2026-09-01T18:00Z so bar 396 is strictly post-cutoff (>= 2026-09-01Z).
    fomc_target_utc = datetime(2026, 9, 1, 18, 0, tzinfo=UTC)
    start_utc = fomc_target_utc - timedelta(hours=396)
    n_bars = 410
    fomc_indices = (190, 238, 286, 334, 396)

    panel, calendar, timestamps = _build_synthetic_ar1_shock_panel(
        start_utc=start_utc,
        n_bars=n_bars,
        fomc_indices=fomc_indices,
        fomc_shock_size=2.5,
    )

    b0 = LogHARHoDForecaster(use_calendar=False, alpha=1.0)
    b1 = LogHARHoDForecaster(use_calendar=True, alpha=1.0)
    assert isinstance(b0, Forecaster)
    assert isinstance(b1, Forecaster)
    assert b0.license_tag == "APACHE_2_0"
    assert b1.license_tag == "APACHE_2_0"
    # ADR-0003: Forecaster contract has NO public fit() method.
    assert not hasattr(Forecaster, "fit")
    assert not hasattr(b0, "fit")
    assert not hasattr(b1, "fit")

    # origin_h1 = bar 396 -> h=1 (index 0) targets the FOMC shock hour.
    # origin_h2 = bar 395 -> h=2 (index 1) targets the FOMC shock hour.
    origin_h1 = timestamps[396]
    origin_h2 = timestamps[395]
    pre_cutoff_origin = timestamps[360]  # < 2026-09-01T00:00Z

    spec_binary = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=None,
        horizon=2,
        encoder=BinarySpikeEncoder(),
    )
    spec_hod = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=None,
        horizon=2,
        encoder=HoDFourierEncoder(),
    )

    for origin_ts, shock_h_idx in ((origin_h1, 0), (origin_h2, 1)):
        schedule = DenseContiguousGrid(
            start_utc=origin_ts,
            end_utc=origin_ts + timedelta(hours=1),
        )
        run_b0_clean = run_rolling_forecasts(
            panel, calendar=calendar, forecaster=b0, spec=spec_binary, schedule=schedule
        )
        run_b1_clean = run_rolling_forecasts(
            panel, calendar=calendar, forecaster=b1, spec=spec_binary, schedule=schedule
        )

        # Future-Mutation Oracle: multiply ALL targets with bar_open >= origin_ts by 1000.0
        mutated_panel = _mutate_future_targets(panel, origin_ts=origin_ts, factor=1000.0)
        run_b0_mutated = run_rolling_forecasts(
            mutated_panel, calendar=calendar, forecaster=b0, spec=spec_binary, schedule=schedule
        )
        run_b1_mutated = run_rolling_forecasts(
            mutated_panel, calendar=calendar, forecaster=b1, spec=spec_binary, schedule=schedule
        )

        bundle_b0 = run_b0_clean.bundles[0]
        bundle_b1 = run_b1_clean.bundles[0]
        bundle_b0_mut = run_b0_mutated.bundles[0]
        bundle_b1_mut = run_b1_mutated.bundles[0]

        assert bundle_b0.values.shape == (2, 2, len(DEFAULT_QUANTILES))
        assert bundle_b1.values.shape == (2, 2, len(DEFAULT_QUANTILES))
        assert bundle_b0.leakage_regime == "STRICT_POST_CUTOFF"
        assert bundle_b1.leakage_regime == "STRICT_POST_CUTOFF"
        assert np.all(np.isfinite(bundle_b0.values))
        assert np.all(np.isfinite(bundle_b1.values))
        assert np.all(np.diff(bundle_b0.values, axis=-1) >= 0.0)
        assert np.all(np.diff(bundle_b1.values, axis=-1) >= 0.0)

        # Exact bit-identical invariance for BOTH h=1 and h=2 under 1000x future corruption
        assert np.array_equal(bundle_b0.values, bundle_b0_mut.values)
        assert bundle_b0.values.tobytes() == bundle_b0_mut.values.tobytes()
        assert np.array_equal(bundle_b1.values, bundle_b1_mut.values)
        assert bundle_b1.values.tobytes() == bundle_b1_mut.values.tobytes()

        # B1 must predict substantially higher q50 and q90 than B0 on ZN=F during the FOMC shock
        q50_idx = DEFAULT_QUANTILES.index(0.5)
        q90_idx = DEFAULT_QUANTILES.index(0.9)
        zn_idx = bundle_b1.symbols.index("ZN=F")
        assert bundle_b1.values[zn_idx, shock_h_idx, q50_idx] > (
            bundle_b0.values[zn_idx, shock_h_idx, q50_idx] + 1.0
        )
        assert bundle_b1.values[zn_idx, shock_h_idx, q90_idx] > (
            bundle_b0.values[zn_idx, shock_h_idx, q90_idx] + 1.0
        )

    # B0 must ignore calendar spike channels even when passed a BinarySpikeEncoder window
    sched_h1 = DenseContiguousGrid(start_utc=origin_h1, end_utc=origin_h1 + timedelta(hours=1))
    b0_via_binary = run_rolling_forecasts(
        panel, calendar=calendar, forecaster=b0, spec=spec_binary, schedule=sched_h1
    )
    b0_via_hod = run_rolling_forecasts(
        panel, calendar=calendar, forecaster=b0, spec=spec_hod, schedule=sched_h1
    )
    assert np.array_equal(b0_via_binary.bundles[0].values, b0_via_hod.bundles[0].values)

    # Pre-cutoff origin must be tagged PRE_CUTOFF_CONTAMINATION_FLAGGED
    pre_sched = DenseContiguousGrid(
        start_utc=pre_cutoff_origin,
        end_utc=pre_cutoff_origin + timedelta(hours=1),
    )
    pre_run = run_rolling_forecasts(
        panel, calendar=calendar, forecaster=b1, spec=spec_binary, schedule=pre_sched
    )
    assert pre_run.bundles[0].leakage_regime == "PRE_CUTOFF_CONTAMINATION_FLAGGED"


def test_quantile_monotonicity_repair_and_nonfinite_rejection() -> None:
    """Seam S3: crossed quantiles are repaired & counted; NaN/inf raises NonFiniteForecastError."""
    start_utc = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    panel, calendar, timestamps = _build_synthetic_ar1_shock_panel(
        start_utc=start_utc,
        n_bars=30,
        fomc_indices=(10,),
    )
    spec = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=12,
        horizon=2,
        encoder=HoDFourierEncoder(),
    )
    schedule = DenseContiguousGrid(
        start_utc=timestamps[20],
        end_utc=timestamps[21],
    )

    # 1. Crossed quantiles across all (A=2, H=2) rows -> sorted output & crossing_fixed_count == 4
    crossed = [3.0, 2.0, 2.5, 4.0, 5.0, 4.5, 7.0, 8.0, 9.0]
    forecaster_crossed = FakeForecaster(constant_quantiles=crossed)
    assert isinstance(forecaster_crossed, Forecaster)
    assert not hasattr(forecaster_crossed, "fit")

    run_repaired = run_rolling_forecasts(
        panel,
        calendar=calendar,
        forecaster=forecaster_crossed,
        spec=spec,
        schedule=schedule,
    )
    bundle = run_repaired.bundles[0]
    assert isinstance(bundle, ForecastBundle)
    assert bundle.values.shape == (2, 2, 9)
    assert np.all(np.diff(bundle.values, axis=-1) >= 0.0)
    expected_repaired = np.array([3.0, 3.0, 3.0, 4.0, 5.0, 5.0, 7.0, 8.0, 9.0], dtype=np.float64)
    for a in range(2):
        for h in range(2):
            assert np.array_equal(bundle.values[a, h], expected_repaired)
    assert bundle.crossing_fixed_count == 4

    # 2. Single crossed (asset, horizon) row -> exact count == 1
    def _single_row_crossing(win, quantiles):
        arr = np.broadcast_to(
            np.arange(len(quantiles), dtype=np.float64),
            (len(win.symbols), len(win.target_hours), len(quantiles)),
        ).copy()
        arr[1, 0, 1] = arr[1, 0, 0] - 1.5
        return arr

    run_single = run_rolling_forecasts(
        panel,
        calendar=calendar,
        forecaster=FakeForecaster(values_fn=_single_row_crossing),
        spec=spec,
        schedule=schedule,
    )
    assert run_single.bundles[0].crossing_fixed_count == 1
    assert np.all(np.diff(run_single.bundles[0].values, axis=-1) >= 0.0)

    # 3. NaN, +inf, -inf all raise NonFiniteForecastError
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_quantiles = [1.0, 2.0, bad_val, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        with pytest.raises(NonFiniteForecastError):
            run_rolling_forecasts(
                panel,
                calendar=calendar,
                forecaster=FakeForecaster(constant_quantiles=bad_quantiles),
                spec=spec,
                schedule=schedule,
            )


def test_atomic_checkpoint_resume_bit_identical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Seam S3 (Review Focus #4): atomic temp+os.replace checkpointing & bit-identical resume."""
    start_utc = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    panel, calendar, timestamps = _build_synthetic_ar1_shock_panel(
        start_utc=start_utc,
        n_bars=40,
        fomc_indices=(15,),
    )
    spec = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=16,
        horizon=2,
        encoder=BinarySpikeEncoder(),
        max_ffill_bars=24,
    )
    # Exactly 10 origins: timestamps[20..29]
    schedule = DenseContiguousGrid(
        start_utc=timestamps[20],
        end_utc=timestamps[30],
    )

    def _deterministic_values(win, quantiles):
        q_arr = np.asarray(quantiles, dtype=np.float64)
        base = win.past_targets[:, -1]
        out = np.empty((len(win.symbols), len(win.target_hours), len(q_arr)), dtype=np.float64)
        for h_idx in range(len(win.target_hours)):
            out[:, h_idx, :] = base[:, None] + 0.13 * (h_idx + 1) + (q_arr[None, :] - 0.5)
        # Inject one deterministic crossing on every 3rd origin to verify crossing_fixed_count too
        if win.origin_ts.hour % 3 == 0:
            out[0, 0, 2] = out[0, 0, 1] - 0.25
        return out

    # 1. Uninterrupted reference run (no checkpointing)
    ref_forecaster = FakeForecaster(name="det_fake", values_fn=_deterministic_values)
    expected_run = run_rolling_forecasts(
        panel,
        calendar=calendar,
        forecaster=ref_forecaster,
        spec=spec,
        schedule=schedule,
        checkpoint_dir=None,
        chunk_size=4,
    )
    assert isinstance(expected_run, ForecastRun)
    assert len(expected_run.bundles) == 10
    assert len(ref_forecaster.seen_origins) == 10

    # 2. Mid-run interrupted run after chunk 1 (4 origins persisted), spying on real os.replace
    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def _spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        replace_calls.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _spy_replace)

    crash_origin = timestamps[24]  # First origin of chunk 2 (index 4)

    def _crash_on_chunk_2(win, quantiles):
        if win.origin_ts == crash_origin:
            raise RuntimeError("Simulated interruption after chunk 1")
        return _deterministic_values(win, quantiles)

    crashing_forecaster = FakeForecaster(name="det_fake", values_fn=_crash_on_chunk_2)
    with pytest.raises(RuntimeError, match="Simulated interruption after chunk 1"):
        run_rolling_forecasts(
            panel,
            calendar=calendar,
            forecaster=crashing_forecaster,
            spec=spec,
            schedule=schedule,
            checkpoint_dir=tmp_path,
            chunk_size=4,
        )

    # Verify atomic temp-file + os.replace persistence of exactly chunk 1 (4 origins)
    parquet_path = tmp_path / f"{expected_run.cell_id}.parquet"
    meta_path = tmp_path / f"{expected_run.cell_id}.meta.json"
    assert parquet_path.exists()
    assert meta_path.exists()
    assert any(src != dst and dst == parquet_path for src, dst in replace_calls)
    assert any(src != dst and dst == meta_path for src, dst in replace_calls)
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []

    meta_chunk1 = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_chunk1["cell_id"] == expected_run.cell_id
    assert meta_chunk1["completed_count"] == 4
    assert meta_chunk1["max_ffill_bars"] == 24
    table_chunk1 = pq.read_table(parquet_path)
    assert len(set(table_chunk1.column("origin_epoch_us").to_pylist())) == 4

    # 3. Resume in a second call: forecaster MUST ONLY be invoked on the remaining 6 origins
    resumed_forecaster = FakeForecaster(name="det_fake", values_fn=_deterministic_values)
    resumed_run = run_rolling_forecasts(
        panel,
        calendar=calendar,
        forecaster=resumed_forecaster,
        spec=spec,
        schedule=schedule,
        checkpoint_dir=tmp_path,
        chunk_size=4,
    )

    assert resumed_run.cell_id == expected_run.cell_id
    assert resumed_forecaster.seen_origins == timestamps[24:30]
    assert len(resumed_run.bundles) == len(expected_run.bundles) == 10

    for got, exp in zip(resumed_run.bundles, expected_run.bundles, strict=True):
        assert got.panel_id == exp.panel_id
        assert got.origin_ts == exp.origin_ts
        assert np.array_equal(got.target_hours, exp.target_hours)
        assert got.target_hours.dtype == exp.target_hours.dtype
        assert got.symbols == exp.symbols
        assert got.target_kind == exp.target_kind
        assert got.quantiles == exp.quantiles
        assert np.array_equal(got.values, exp.values)
        assert got.values.tobytes() == exp.values.tobytes()
        assert got.forecaster_name == exp.forecaster_name
        assert got.license_tag == exp.license_tag
        assert got.leakage_regime == exp.leakage_regime
        assert got.crossing_fixed_count == exp.crossing_fixed_count
        assert got.underfilled == exp.underfilled
        assert got.actual_context_len == exp.actual_context_len

    # 4. Re-running on a fully completed checkpoint makes 0 forecaster calls
    noop_forecaster = FakeForecaster(name="det_fake", values_fn=_deterministic_values)
    cached_run = run_rolling_forecasts(
        panel,
        calendar=calendar,
        forecaster=noop_forecaster,
        spec=spec,
        schedule=schedule,
        checkpoint_dir=tmp_path,
        chunk_size=4,
    )
    assert noop_forecaster.call_count == 0
    assert len(cached_run.bundles) == 10
    for got, exp in zip(cached_run.bundles, expected_run.bundles, strict=True):
        assert got.values.tobytes() == exp.values.tobytes()

    # 5. Distinct max_ffill_bars changes cell_id so checkpoints never collide
    spec_ffill_168 = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=16,
        horizon=2,
        encoder=BinarySpikeEncoder(),
        max_ffill_bars=168,
    )
    other_run = run_rolling_forecasts(
        panel,
        calendar=calendar,
        forecaster=FakeForecaster(name="det_fake", values_fn=_deterministic_values),
        spec=spec_ffill_168,
        schedule=schedule,
        checkpoint_dir=tmp_path,
        chunk_size=4,
    )
    assert other_run.cell_id != expected_run.cell_id
    other_meta = json.loads((tmp_path / f"{other_run.cell_id}.meta.json").read_text("utf-8"))
    assert other_meta["max_ffill_bars"] == 168


def test_origin_schedules_and_max_ffill_bars_passthrough() -> None:
    """Seam S3: verify EventAnchorGrid, LiveOrigin, and ExperimentCellSpec.max_ffill_bars."""
    start_utc = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    n_bars = 120
    # Event 1 inside [bar 40, bar 100) at bar 60; Event 2 right at boundary bar 100 (outside range)
    panel, calendar, timestamps = _build_synthetic_ar1_shock_panel(
        start_utc=start_utc,
        n_bars=n_bars,
        fomc_indices=(60, 100),
    )

    spec = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=24,
        horizon=2,
        encoder=BinarySpikeEncoder(),
    )

    # 1. EventAnchorGrid: ShockHour(60) + offsets(-1, 0, 1, 2) + 10 deterministic calm bars > |2|h
    event_grid = EventAnchorGrid(
        start_utc=timestamps[40],
        end_utc=timestamps[100],
        neighbor_offsets=(-1, 0, 1, 2),
        calm_sample_size=10,
        seed=42,
    )
    run_1 = run_rolling_forecasts(
        panel, calendar=calendar, forecaster=FakeForecaster(), spec=spec, schedule=event_grid
    )
    run_2 = run_rolling_forecasts(
        panel, calendar=calendar, forecaster=FakeForecaster(), spec=spec, schedule=event_grid
    )

    origins_1 = [b.origin_ts for b in run_1.bundles]
    origins_2 = [b.origin_ts for b in run_2.bundles]
    assert origins_1 == origins_2  # deterministic under seed=42
    assert origins_1 == sorted(set(origins_1))  # strictly ascending, deduplicated
    assert len(origins_1) == 4 + 10  # 4 event-anchor offsets + 10 calm anchors

    expected_event_anchors = {timestamps[59], timestamps[60], timestamps[61], timestamps[62]}
    assert expected_event_anchors.issubset(set(origins_1))

    # Every calm anchor must be strictly > 2h away from ALL calendar events (both bar 60 & bar 100)
    calm_origins = set(origins_1) - expected_event_anchors
    assert len(calm_origins) == 10
    for calm_ts in calm_origins:
        assert timestamps[40] <= calm_ts < timestamps[100]
        for ev in calendar.events:
            assert abs((calm_ts - ev.shock_hour).total_seconds()) > 2 * 3600

    # 2. LiveOrigin sets live_mode=True (LIVE_PREREGISTERED) even past last panel bar
    live_ts = timestamps[-1] + timedelta(hours=1)
    live_run = run_rolling_forecasts(
        panel,
        calendar=calendar,
        forecaster=FakeForecaster(),
        spec=spec,
        schedule=LiveOrigin(origin_ts=live_ts),
    )
    assert len(live_run.bundles) == 1
    assert live_run.bundles[0].origin_ts == live_ts
    assert live_run.bundles[0].leakage_regime == "LIVE_PREREGISTERED"

    # 3. max_ffill_bars passthrough: 30-bar ZERO_VOLUME gap fails at default 24, succeeds at 30
    vols = np.full(n_bars, 10_000.0, dtype=np.float64)
    vols[10:40] = 0.0  # 30 consecutive ZERO_VOLUME bars
    log_rv = np.full(n_bars, -6.0, dtype=np.float64)
    gap_panel = build_panel(
        PanelSpec(panel_id="gap_cme", schedule="CME_23x5", symbols=("ZN=F", "CL=F")),
        feed=InMemoryFeed(
            {
                "ZN=F": _ohlcv_from_log_rv(timestamps, log_rv, volumes=vols),
                "CL=F": _ohlcv_from_log_rv(timestamps, log_rv),
            }
        ),
        start_utc=start_utc,
        end_utc=start_utc + timedelta(hours=n_bars),
    )
    gap_sched = DenseContiguousGrid(start_utc=timestamps[60], end_utc=timestamps[61])

    spec_default_ffill = ExperimentCellSpec(
        panel_id="gap_cme",
        target="ilar_gk",
        context_len=55,
        horizon=2,
        encoder=HoDFourierEncoder(),
    )
    assert spec_default_ffill.max_ffill_bars == 24
    with pytest.raises(InsufficientValidHistoryError):
        run_rolling_forecasts(
            gap_panel,
            calendar=calendar,
            forecaster=FakeForecaster(),
            spec=spec_default_ffill,
            schedule=gap_sched,
        )

    spec_wider_ffill = ExperimentCellSpec(
        panel_id="gap_cme",
        target="ilar_gk",
        context_len=55,
        horizon=2,
        encoder=HoDFourierEncoder(),
        max_ffill_bars=30,
    )
    gap_run = run_rolling_forecasts(
        gap_panel,
        calendar=calendar,
        forecaster=FakeForecaster(),
        spec=spec_wider_ffill,
        schedule=gap_sched,
    )
    assert len(gap_run.bundles) == 1
    assert np.all(np.isfinite(gap_run.bundles[0].values))


def _make_synthetic_causal_window(
    *,
    n_assets: int,
    n_covariates: int,
    context_len: int,
    horizon: int = 4,
    origin_ts: datetime = datetime(2026, 9, 15, 18, 0, tzinfo=UTC),
) -> CausalWindow:
    """Build a deterministic finite CausalWindow directly for Seam S4 contract testing."""
    symbols = tuple(f"SYM{i}=F" for i in range(n_assets))
    covariate_names = tuple(f"cov_{j}" for j in range(n_covariates))
    origin_np = np.datetime64(origin_ts.astimezone(UTC).replace(tzinfo=None), "s")
    target_hours = origin_np + np.arange(horizon, dtype=np.int64) * np.timedelta64(3600, "s")

    # Distinct per-asset and per-covariate patterns catch packing or slicing errors immediately.
    asset_offsets = np.arange(n_assets, dtype=np.float64)[:, None] * 10.0
    time_ramp = np.linspace(-6.0, -5.0, context_len, dtype=np.float64)[None, :]
    past_targets = asset_offsets + time_ramp
    past_hygiene = np.zeros((n_assets, context_len), dtype=np.uint16)

    if n_covariates > 0:
        cov_ids = (np.arange(n_covariates, dtype=np.float32)[:, None] + 1.0) * 0.1
        past_covariates = np.broadcast_to(cov_ids, (n_covariates, context_len)).copy()
        future_covariates = np.broadcast_to(cov_ids + 0.5, (n_covariates, horizon)).copy()
    else:
        past_covariates = np.empty((0, context_len), dtype=np.float32)
        future_covariates = np.empty((0, horizon), dtype=np.float32)

    return CausalWindow(
        panel_id="synthetic_s4",
        origin_ts=origin_ts,
        target_hours=target_hours,
        target_kind="log_rv_gk",
        symbols=symbols,
        past_targets=past_targets,
        past_hygiene=past_hygiene,
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        covariate_names=covariate_names,
        requested_context_len=context_len,
        actual_context_len=context_len,
        underfilled=False,
        leakage_regime="STRICT_POST_CUTOFF",
    )


def test_timesfm3_contract_packing_masks_adaptive_batch_and_limits() -> None:
    """Seam S4: TimesFM3Forecaster masks, univariate slicing, limits, adaptive batch, license."""
    spy_requests: list[TimesFM3BatchRequest] = []

    def _spy_backend(req: TimesFM3BatchRequest) -> np.ndarray:
        spy_requests.append(req)
        last_val = req.targets[:, -1].astype(np.float64)
        deciles = np.asarray(DEFAULT_QUANTILES, dtype=np.float64)
        h_steps = np.arange(req.horizon, dtype=np.float64) * 0.1
        return (
            last_val[:, None, None]
            + h_steps[None, :, None]
            + (deciles[None, None, :] - 0.5)
        )

    # 1. Multivariate mode: (A=8, C=7, L=2048, H=4) -> target_mask=[1]*8+[0]*7, batch=2
    cfg_mv = TimesFM3Config()
    fc_mv = TimesFM3Forecaster(cfg_mv, model_backend=_spy_backend)
    assert isinstance(fc_mv, Forecaster)
    assert fc_mv.license_tag == "NON_COMMERCIAL_RESEARCH_ONLY"
    assert not hasattr(TimesFM3Forecaster, "fit")
    assert not hasattr(fc_mv, "fit")

    # Empty batch returns [] without touching backend or importing torch/timesfm3
    assert fc_mv.forecast_batch([]) == []
    assert len(spy_requests) == 0

    # Zero-covariate multivariate window sets past_future_covariates=None and target_mask=[1]*A
    win_nocov = _make_synthetic_causal_window(n_assets=3, n_covariates=0, context_len=64, horizon=4)
    nocov_bundles = fc_mv.forecast_batch([win_nocov])
    assert len(nocov_bundles) == 1
    assert spy_requests[-1].past_future_covariates is None
    assert list(spy_requests[-1].target_mask) == [1, 1, 1]
    assert list(spy_requests[-1].past_future_mask) == [0, 0, 0]
    spy_requests.clear()

    win_mv = _make_synthetic_causal_window(n_assets=8, n_covariates=7, context_len=2048, horizon=4)
    bundles_mv = fc_mv.forecast_batch([win_mv])
    assert len(bundles_mv) == 1
    assert len(spy_requests) == 1

    req_mv = spy_requests[0]
    assert req_mv.multivariate is True
    assert req_mv.asset_index is None
    assert req_mv.horizon == 4
    assert req_mv.targets.shape == (8, 2048)
    assert req_mv.targets.dtype == np.float32
    assert np.allclose(req_mv.targets, win_mv.past_targets.astype(np.float32))
    assert req_mv.past_future_covariates is not None
    assert req_mv.past_future_covariates.shape == (7, 2048 + 4)
    assert req_mv.past_future_covariates.dtype == np.float32
    assert np.array_equal(req_mv.past_future_covariates[:, :2048], win_mv.past_covariates)
    assert np.array_equal(req_mv.past_future_covariates[:, 2048:], win_mv.future_covariates)
    assert list(req_mv.target_mask) == [1] * 8 + [0] * 7
    assert list(req_mv.past_future_mask) == [0] * 8 + [1] * 7
    assert req_mv.per_core_batch_size == 2
    assert req_mv.use_symmetric_averaging is True
    assert req_mv.sort_quantiles is True
    assert req_mv.padding_mode == "none"
    assert req_mv.use_znorm is False

    bundle_mv = bundles_mv[0]
    assert bundle_mv.license_tag == "NON_COMMERCIAL_RESEARCH_ONLY"
    assert bundle_mv.leakage_regime == "STRICT_POST_CUTOFF"
    assert bundle_mv.values.shape == (8, 4, 9)
    assert bundle_mv.quantiles == DEFAULT_QUANTILES
    assert np.all(np.isfinite(bundle_mv.values))
    assert np.all(bundle_mv.values[..., 1:] >= bundle_mv.values[..., :-1])

    # 2. Quantile subsetting (0.1, 0.5, 0.9) and unsupported quantile rejection
    subset_bundles = fc_mv.forecast_batch([win_mv], quantiles=(0.1, 0.5, 0.9))
    assert subset_bundles[0].quantiles == (0.1, 0.5, 0.9)
    assert subset_bundles[0].values.shape == (8, 4, 3)
    assert np.array_equal(subset_bundles[0].values, bundle_mv.values[:, :, [0, 4, 8]])

    with pytest.raises(ValueError, match="decile"):
        fc_mv.forecast_batch([win_mv], quantiles=(0.05, 0.5, 0.95))

    # 3. Univariate mode: slices each asset independently with zero covariates, target_mask=[1]
    spy_requests.clear()
    cfg_uni = TimesFM3Config(multivariate=False)
    fc_uni = TimesFM3Forecaster(cfg_uni, model_backend=_spy_backend)
    assert fc_uni.license_tag == "NON_COMMERCIAL_RESEARCH_ONLY"
    assert fc_uni.name != fc_mv.name

    win_uni = _make_synthetic_causal_window(n_assets=4, n_covariates=7, context_len=512, horizon=4)
    bundles_uni = fc_uni.forecast_batch([win_uni])
    assert len(bundles_uni) == 1
    assert len(spy_requests) == 4
    for asset_idx, req in enumerate(spy_requests):
        assert req.multivariate is False
        assert req.asset_index == asset_idx
        assert req.targets.shape == (1, 512)
        assert np.allclose(req.targets[0], win_uni.past_targets[asset_idx].astype(np.float32))
        assert req.past_future_covariates is None
        assert list(req.target_mask) == [1]
        assert list(req.past_future_mask) == [0]
        assert req.per_core_batch_size == 2

    assert bundles_uni[0].values.shape == (4, 4, 9)
    # Asset index order must be preserved in reassembled output.
    for asset_idx in range(4):
        expected_q50_h1 = float(win_uni.past_targets[asset_idx, -1].astype(np.float32))
        assert math.isclose(bundles_uni[0].values[asset_idx, 0, 4], expected_q50_h1, abs_tol=1e-5)

    # 4. Adaptive per_core_batch_size boundaries
    #    (ctx=8192, variates=16) -> 2; (ctx=8192, variates=18) -> 1; (ctx=15360, variates=10) -> 1
    spy_requests.clear()
    for ctx_len, n_a, n_c, expected_bs in (
        (2048, 8, 7, 2),
        (8192, 8, 8, 2),
        (8192, 8, 10, 1),
        (15360, 2, 8, 1),
        (512, 8, 24, 1),  # exactly 32 variates allowed, batch=1
    ):
        w = _make_synthetic_causal_window(
            n_assets=n_a, n_covariates=n_c, context_len=ctx_len, horizon=4
        )
        fc_mv.forecast_batch([w])
        assert spy_requests[-1].per_core_batch_size == expected_bs

    # 5. Hard limits: A + C > 32 -> VariateLimitError; L_actual > 15360 -> ContextLimitError
    win_too_many_variates = _make_synthetic_causal_window(
        n_assets=9, n_covariates=24, context_len=512, horizon=4
    )
    with pytest.raises(VariateLimitError):
        fc_mv.forecast_batch([win_too_many_variates])

    win_too_long_ctx = _make_synthetic_causal_window(
        n_assets=2, n_covariates=2, context_len=15361, horizon=4
    )
    with pytest.raises(ContextLimitError):
        fc_mv.forecast_batch([win_too_long_ctx])

    # 6. Non-finite backend predictions raise NonFiniteForecastError; crossed deciles sorted
    def _nan_backend(req: TimesFM3BatchRequest) -> np.ndarray:
        out = np.zeros((req.targets.shape[0], req.horizon, 9), dtype=np.float64)
        out[0, 0, 4] = float("nan")
        return out

    fc_nan = TimesFM3Forecaster(cfg_mv, model_backend=_nan_backend)
    with pytest.raises(NonFiniteForecastError):
        fc_nan.forecast_batch([win_mv])

    def _crossed_backend(req: TimesFM3BatchRequest) -> np.ndarray:
        out = np.broadcast_to(
            np.arange(1, 10, dtype=np.float64)[None, None, :],
            (req.targets.shape[0], req.horizon, 9),
        ).copy()
        out[0, 0, 0], out[0, 0, 1] = 2.5, 1.5
        return out

    fc_crossed = TimesFM3Forecaster(cfg_mv, model_backend=_crossed_backend)
    repaired_bundle = fc_crossed.forecast_batch([win_mv], quantiles=(0.1, 0.5, 0.9))[0]
    assert repaired_bundle.crossing_fixed_count == 1
    assert repaired_bundle.values[0, 0, 0] == 1.5
    assert np.all(repaired_bundle.values[..., 1:] >= repaired_bundle.values[..., :-1])

    # Univariate mode at ctx=15360 switches adaptive per_core_batch_size to 1
    spy_requests.clear()
    win_uni_15k = _make_synthetic_causal_window(
        n_assets=2, n_covariates=0, context_len=15360, horizon=4
    )
    fc_uni.forecast_batch([win_uni_15k])
    assert len(spy_requests) == 2
    assert all(r.per_core_batch_size == 1 for r in spy_requests)

    # 7. Preflight Ruling 3: lazy import keeps torch and timesfm3 out of offline CI
    assert "torch" not in sys.modules
    assert "timesfm3" not in sys.modules

    # 8. End-to-end Seam S3 + S4 check: run_rolling_forecasts with h=2 horizon & Future-Mutation
    start_utc = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    panel, calendar, timestamps = _build_synthetic_ar1_shock_panel(
        start_utc=start_utc, n_bars=40, fomc_indices=(25,)
    )
    spec_h2 = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=16,
        horizon=2,
        encoder=BinarySpikeEncoder(),
    )
    sched = DenseContiguousGrid(start_utc=timestamps[25], end_utc=timestamps[26])
    clean_run = run_rolling_forecasts(
        panel, calendar=calendar, forecaster=fc_mv, spec=spec_h2, schedule=sched
    )
    mutated_panel = _mutate_future_targets(panel, origin_ts=timestamps[25], factor=1000.0)
    mut_run = run_rolling_forecasts(
        mutated_panel, calendar=calendar, forecaster=fc_mv, spec=spec_h2, schedule=sched
    )
    assert clean_run.license_tag == "NON_COMMERCIAL_RESEARCH_ONLY"
    assert clean_run.bundles[0].values.shape == (2, 2, 9)
    assert clean_run.bundles[0].values.tobytes() == mut_run.bundles[0].values.tobytes()


def test_timesfm3_rejects_repo_local_weight_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Seam S4 (ADR-0005): reject any model_id resolving inside repo_root; allow HF & external."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    external_cache = tmp_path / "external_hf_cache"
    external_cache.mkdir()
    sibling_prefix_dir = tmp_path / "repo_external_cache"
    sibling_prefix_dir.mkdir()

    # Create a real weight file inside repo_root and a symlink outside pointing into repo_root
    local_weights_dir = repo_root / "weights"
    local_weights_dir.mkdir()
    local_safetensors = local_weights_dir / "model.safetensors"
    local_safetensors.write_bytes(b"stub")

    outside_symlink_into_repo = external_cache / "link_to_repo_weights"
    outside_symlink_into_repo.symlink_to(local_weights_dir)

    # Create a directory inside repo_root masquerading as a Hugging Face repo ID
    fake_local_hf_dir = repo_root / "google" / "timesfm-3.0-pytorch"
    fake_local_hf_dir.mkdir(parents=True)

    forbidden_model_ids = [
        str(repo_root),
        str(local_weights_dir),
        str(local_safetensors),
        str(repo_root / "nested" / "nonexistent.bin"),
        str(repo_root / "checkpoints" / "model.ckpt"),
        "./weights/model.safetensors",
        "weights/model.safetensors",
        "weights/timesfm3",
        "model.safetensors",
        "model.bin",
        "model.ckpt",
        f"../{repo_root.name}/weights/model.safetensors",
        str(outside_symlink_into_repo),
        f"file://{local_safetensors}",
        "google/timesfm-3.0-pytorch",  # exists as a real dir inside fake_local_hf_dir!
    ]

    for bad_id in forbidden_model_ids:
        cfg = TimesFM3Config(model_id=bad_id, repo_root=repo_root)
        with pytest.raises(WeightHygieneError):
            TimesFM3Forecaster(cfg)

    # Removing the local masquerading directory allows the canonical Hugging Face repo ID again
    fake_local_hf_dir.rmdir()
    (repo_root / "google").rmdir()

    allowed_model_ids = [
        "google/timesfm-3.0-pytorch",
        str(external_cache),
        str(external_cache / "timesfm3" / "model.safetensors"),
        str(sibling_prefix_dir / "model.safetensors"),
    ]
    for ok_id in allowed_model_ids:
        fc = TimesFM3Forecaster(TimesFM3Config(model_id=ok_id, repo_root=repo_root))
        assert fc.license_tag == "NON_COMMERCIAL_RESEARCH_ONLY"

    # Padded model_id is stripped on TimesFM3Config so validation & from_pretrained match
    padded_cfg = TimesFM3Config(model_id="  google/timesfm-3.0-pytorch  ", repo_root=repo_root)
    assert padded_cfg.model_id == "google/timesfm-3.0-pytorch"
    assert TimesFM3Forecaster(padded_cfg).config.model_id == "google/timesfm-3.0-pytorch"

    # Relative ../... resolving into repo_root from a subdir must raise WeightHygieneError
    # even when repo_root / "../local_weights" also exists outside the repo!
    subdir = repo_root / "subdir"
    subdir.mkdir()
    outside_decoy = tmp_path / "local_weights"
    outside_decoy.mkdir()
    inside_weights = repo_root / "local_weights"
    inside_weights.mkdir()
    with monkeypatch.context() as mp:
        mp.chdir(subdir)
        with pytest.raises(WeightHygieneError):
            TimesFM3Forecaster(TimesFM3Config(model_id="../local_weights", repo_root=repo_root))
        with pytest.raises(WeightHygieneError):
            TimesFM3Forecaster(
                TimesFM3Config(model_id="../weights/model.safetensors", repo_root=repo_root)
            )

    # Default repo_root=None auto-detects enclosing git repository / worktree root
    with pytest.raises(WeightHygieneError):
        TimesFM3Forecaster(TimesFM3Config(model_id="./weights/model.safetensors"))
    default_fc = TimesFM3Forecaster(TimesFM3Config(model_id="google/timesfm-3.0-pytorch"))
    assert default_fc.license_tag == "NON_COMMERCIAL_RESEARCH_ONLY"

    # Invoking from outside the repo (cwd=tmp_path) still rejects absolute repo-local paths!
    actual_repo_root = Path(__file__).resolve().parents[1]
    with monkeypatch.context() as mp:
        mp.chdir(tmp_path)
        with pytest.raises(WeightHygieneError):
            TimesFM3Forecaster(
                TimesFM3Config(model_id=str(actual_repo_root / "weights" / "model.safetensors"))
            )
        outside_fc = TimesFM3Forecaster(
            TimesFM3Config(model_id=str(external_cache / "model.safetensors"))
        )
        assert outside_fc.license_tag == "NON_COMMERCIAL_RESEARCH_ONLY"


def test_future_mutation_oracle_quantile_reg_and_lightgbm() -> None:
    """Seam S3: Future-Mutation Oracle, monotonicity, fallback & causal refit cache for QR/LGBM."""
    # Start 192h before 2026-09-10T18:00Z so bar 192 is strictly post-cutoff (>= 2026-09-01Z)
    # and all 4 Corsi HAR lags (1, 6, 24, 168) are active with 2 historical FOMC shocks (~8.3%).
    fomc_target_utc = datetime(2026, 9, 10, 18, 0, tzinfo=UTC)
    start_utc = fomc_target_utc - timedelta(hours=192)
    n_bars = 198
    fomc_indices = (174, 184, 192)

    panel, calendar, timestamps = _build_synthetic_ar1_shock_panel(
        start_utc=start_utc,
        n_bars=n_bars,
        fomc_indices=fomc_indices,
        fomc_shock_size=2.5,
        seed=2026,
    )

    qr_cal = QuantileRegForecaster(use_calendar=True, alpha=0.01, refit_every_n_bars=1)
    lgbm_cal = LightGBMForecaster(
        use_calendar=True,
        n_estimators=4,
        refit_every_n_bars=1,
        seed=42,
    )

    # Default name includes _r{stride} when refit_every_n_bars != 1, keeping exact names at stride 1
    assert qr_cal.name == "quantile_reg_cal"
    assert lgbm_cal.name == "lgbm_quantile_cal"
    assert QuantileRegForecaster(refit_every_n_bars=24).name == "quantile_reg_cal_r24"
    assert (
        QuantileRegForecaster(use_calendar=False, refit_every_n_bars=24).name
        == "quantile_reg_r24"
    )
    assert LightGBMForecaster(refit_every_n_bars=24).name == "lgbm_quantile_cal_r24"
    assert (
        LightGBMForecaster(use_calendar=False, refit_every_n_bars=24).name
        == "lgbm_quantile_r24"
    )

    # Seam 3 & ADR-0003 contracts: Apache-2.0 license and NO public fit() method.
    for cls, inst in ((QuantileRegForecaster, qr_cal), (LightGBMForecaster, lgbm_cal)):
        assert isinstance(inst, Forecaster)
        assert inst.license_tag == "APACHE_2_0"
        assert not hasattr(cls, "fit")
        assert not hasattr(inst, "fit")
        assert inst.fit_count == 0

    spec_binary = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=None,
        horizon=2,
        encoder=BinarySpikeEncoder(),
    )

    # 1. Future-Mutation Oracle on BOTH h=1 (origin=bar 192, q10/q50/q90) and h=2 (origin=bar 191)
    fast_q = (0.1, 0.5, 0.9)
    pair_q = (0.5, 0.9)
    origin_h1 = timestamps[192]
    origin_h2 = timestamps[191]
    qr_h1_clean_bundle: ForecastBundle | None = None
    for origin_ts, test_q in ((origin_h1, fast_q), (origin_h2, pair_q)):
        sched = DenseContiguousGrid(
            start_utc=origin_ts,
            end_utc=origin_ts + timedelta(hours=1),
        )
        mutated_panel = _mutate_future_targets(panel, origin_ts=origin_ts, factor=1000.0)

        for fc in (qr_cal, lgbm_cal):
            clean_run = run_rolling_forecasts(
                panel,
                calendar=calendar,
                forecaster=fc,
                spec=spec_binary,
                schedule=sched,
                quantiles=test_q,
            )
            mut_run = run_rolling_forecasts(
                mutated_panel,
                calendar=calendar,
                forecaster=fc,
                spec=spec_binary,
                schedule=sched,
                quantiles=test_q,
            )

            clean_b = clean_run.bundles[0]
            mut_b = mut_run.bundles[0]
            assert clean_b.license_tag == "APACHE_2_0"
            assert clean_b.leakage_regime == "STRICT_POST_CUTOFF"
            assert clean_b.values.shape == (2, 2, len(test_q))
            assert np.all(np.isfinite(clean_b.values))
            assert np.all(np.diff(clean_b.values, axis=-1) >= 0.0)

            # Bit-identical invariance for BOTH h=1 and h=2 under 1000x future target corruption.
            assert np.array_equal(clean_b.values, mut_b.values)
            assert clean_b.values.tobytes() == mut_b.values.tobytes()

            if fc is qr_cal and origin_ts == origin_h1:
                qr_h1_clean_bundle = clean_b

    # 2. use_calendar=False ignores macro spike channels identically under Binary vs HoD encoders
    #    and QuantileReg(use_calendar=True) lifts ZN=F q50/q90 on the FOMC shock hour.
    spec_bin_h1 = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=None,
        horizon=1,
        encoder=BinarySpikeEncoder(),
    )
    spec_hod_h1 = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=None,
        horizon=1,
        encoder=HoDFourierEncoder(),
    )
    sched_h1 = DenseContiguousGrid(start_utc=origin_h1, end_utc=origin_h1 + timedelta(hours=1))
    qr_nocal = QuantileRegForecaster(use_calendar=False, alpha=0.01)
    lgbm_nocal = LightGBMForecaster(use_calendar=False, n_estimators=5, seed=42)
    for fc_nocal in (qr_nocal, lgbm_nocal):
        run_bin = run_rolling_forecasts(
            panel,
            calendar=calendar,
            forecaster=fc_nocal,
            spec=spec_bin_h1,
            schedule=sched_h1,
            quantiles=pair_q,
        )
        run_hod = run_rolling_forecasts(
            panel,
            calendar=calendar,
            forecaster=fc_nocal,
            spec=spec_hod_h1,
            schedule=sched_h1,
            quantiles=pair_q,
        )
        assert run_bin.bundles[0].values.tobytes() == run_hod.bundles[0].values.tobytes()
        if fc_nocal is qr_nocal:
            assert qr_h1_clean_bundle is not None
            zn_idx = qr_h1_clean_bundle.symbols.index("ZN=F")
            assert qr_h1_clean_bundle.values[zn_idx, 0, fast_q.index(0.5)] > (
                run_bin.bundles[0].values[zn_idx, 0, 0] + 1.0
            )
            assert qr_h1_clean_bundle.values[zn_idx, 0, fast_q.index(0.9)] > (
                run_bin.bundles[0].values[zn_idx, 0, 1] + 1.0
            )

    # 3. Short-window empirical quantile fallback & masked-target hygiene exclusion
    spec_short = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=6,
        horizon=2,
        encoder=BinarySpikeEncoder(),
    )
    for fc_short in (
        QuantileRegForecaster(min_samples=10),
        LightGBMForecaster(n_estimators=8, min_samples=10, seed=42),
    ):
        short_run = run_rolling_forecasts(
            panel, calendar=calendar, forecaster=fc_short, spec=spec_short, schedule=sched_h1
        )
        short_vals = short_run.bundles[0].values
        assert short_vals.shape == (2, 2, len(DEFAULT_QUANTILES))
        assert np.all(np.isfinite(short_vals))
        assert np.all(np.diff(short_vals, axis=-1) >= 0.0)

    # Masked targets (< min_samples valid bars) must be excluded rather than fitted.
    base_win = _make_synthetic_causal_window(n_assets=2, n_covariates=0, context_len=30, horizon=1)
    masked_targets = np.full((2, 30), -10.0, dtype=np.float64)
    masked_targets[:, 26:] = -2.0
    masked_hygiene = np.full((2, 30), int(HygieneFlag.ROLL_GAP), dtype=np.uint16)
    masked_hygiene[:, 26:] = int(HygieneFlag.OK)
    masked_win = CausalWindow(
        panel_id=base_win.panel_id,
        origin_ts=base_win.origin_ts,
        target_hours=base_win.target_hours,
        target_kind=base_win.target_kind,
        symbols=base_win.symbols,
        past_targets=masked_targets,
        past_hygiene=masked_hygiene,
        past_covariates=base_win.past_covariates,
        future_covariates=base_win.future_covariates,
        covariate_names=base_win.covariate_names,
        requested_context_len=30,
        actual_context_len=30,
        underfilled=False,
        leakage_regime=base_win.leakage_regime,
    )
    for fc_mask in (
        QuantileRegForecaster(min_samples=10),
        LightGBMForecaster(n_estimators=8, min_samples=10, seed=42),
    ):
        b_mask = fc_mask.forecast_batch([masked_win], quantiles=fast_q)[0]
        assert np.allclose(b_mask.values, -2.0, atol=1e-9)

    # 4. LightGBM cross-asset panel_mean_rv sensitivity (identical asset-0 history, varied asset-1)
    ctx_ca = 80
    rng_ca = np.random.default_rng(7)
    y1 = rng_ca.normal(-5.0, 4.0, size=ctx_ca)
    y0 = np.empty(ctx_ca, dtype=np.float64)
    y0[0] = -4.0
    # Asset 0 is driven strictly by asset 1's prior bar (captured via panel_mean_rv_lag1).
    y0[1:] = -4.0 + 0.5 * (y1[:-1] + 5.0) + rng_ca.normal(0.0, 0.05, size=ctx_ca - 1)
    y1_high = y1.copy()
    y1_low = y1.copy()
    y1_high[-1] = 3.0
    y1_low[-1] = -13.0
    base_ca = _make_synthetic_causal_window(
        n_assets=2, n_covariates=0, context_len=ctx_ca, horizon=1
    )
    win_ca_high = CausalWindow(
        panel_id="ca_test",
        origin_ts=base_ca.origin_ts,
        target_hours=base_ca.target_hours,
        target_kind=base_ca.target_kind,
        symbols=base_ca.symbols,
        past_targets=np.vstack((y0, y1_high)),
        past_hygiene=base_ca.past_hygiene,
        past_covariates=base_ca.past_covariates,
        future_covariates=base_ca.future_covariates,
        covariate_names=base_ca.covariate_names,
        requested_context_len=ctx_ca,
        actual_context_len=ctx_ca,
        underfilled=False,
        leakage_regime=base_ca.leakage_regime,
    )
    win_ca_low = CausalWindow(
        panel_id="ca_test",
        origin_ts=base_ca.origin_ts,
        target_hours=base_ca.target_hours,
        target_kind=base_ca.target_kind,
        symbols=base_ca.symbols,
        past_targets=np.vstack((y0, y1_low)),
        past_hygiene=base_ca.past_hygiene,
        past_covariates=base_ca.past_covariates,
        future_covariates=base_ca.future_covariates,
        covariate_names=base_ca.covariate_names,
        requested_context_len=ctx_ca,
        actual_context_len=ctx_ca,
        underfilled=False,
        leakage_regime=base_ca.leakage_regime,
    )
    lgbm_ca = LightGBMForecaster(use_calendar=False, n_estimators=12, min_child_samples=5, seed=42)
    b_ca_high = lgbm_ca.forecast_batch([win_ca_high], quantiles=(0.5,))[0]
    b_ca_low = lgbm_ca.forecast_batch([win_ca_low], quantiles=(0.5,))[0]
    assert b_ca_high.values[0, 0, 0] > b_ca_low.values[0, 0, 0] + 1.5
    # Own-asset QuantileRegForecaster is unaffected by asset 1's state when asset 0 is unchanged.
    qr_ca = QuantileRegForecaster(use_calendar=False, alpha=0.01)
    q_ca_high = qr_ca.forecast_batch([win_ca_high], quantiles=(0.5,))[0]
    q_ca_low = qr_ca.forecast_batch([win_ca_low], quantiles=(0.5,))[0]
    assert q_ca_high.values[0, 0, 0] == q_ca_low.values[0, 0, 0]

    # 5. Strictly causal refit_every_n_bars=24 cache reuse + out-of-order & mutated-prefix safety
    # 6 contiguous hourly origins: bars 70..75 -> refits at L=48 and L=72 (fit_count == 2)
    spec_cache = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=None,
        horizon=1,
        encoder=BinarySpikeEncoder(),
    )
    dense_sched = DenseContiguousGrid(start_utc=timestamps[70], end_utc=timestamps[76])
    mutated_at_75 = _mutate_future_targets(panel, origin_ts=timestamps[75], factor=1000.0)

    for factory in (
        lambda: QuantileRegForecaster(use_calendar=True, alpha=0.01, refit_every_n_bars=24),
        lambda: LightGBMForecaster(
            use_calendar=True, n_estimators=6, refit_every_n_bars=24, seed=42
        ),
    ):
        fc_cached = factory()
        cached_run = run_rolling_forecasts(
            panel,
            calendar=calendar,
            forecaster=fc_cached,
            spec=spec_cache,
            schedule=dense_sched,
            chunk_size=4,
            quantiles=pair_q,
        )
        assert len(cached_run.bundles) == 6
        assert fc_cached.fit_count == 2
        for b in cached_run.bundles:
            assert np.all(np.isfinite(b.values))
            assert np.all(np.diff(b.values, axis=-1) >= 0.0)

        # Future-Mutation Oracle with refit_every_n_bars=24: corrupting >= bar 75 leaves all
        # 6 bundles (including bar 75 reusing the bar 72 model) bit-identical.
        fc_cached_mut = factory()
        cached_mut_run = run_rolling_forecasts(
            mutated_at_75,
            calendar=calendar,
            forecaster=fc_cached_mut,
            spec=spec_cache,
            schedule=dense_sched,
            chunk_size=4,
            quantiles=pair_q,
        )
        assert fc_cached_mut.fit_count == 2
        for b_clean, b_mut in zip(cached_run.bundles, cached_mut_run.bundles, strict=True):
            assert b_clean.values.tobytes() == b_mut.values.tobytes()

        # Out-of-order causality guard: fitting L=76 first MUST NOT be reused for earlier L=66!
        fc_ooo = factory()
        sched_76 = DenseContiguousGrid(start_utc=timestamps[76], end_utc=timestamps[77])
        sched_66 = DenseContiguousGrid(start_utc=timestamps[66], end_utc=timestamps[67])
        run_rolling_forecasts(
            panel,
            calendar=calendar,
            forecaster=fc_ooo,
            spec=spec_cache,
            schedule=sched_76,
            quantiles=pair_q,
        )
        assert fc_ooo.fit_count == 1
        ooo_66 = run_rolling_forecasts(
            panel,
            calendar=calendar,
            forecaster=fc_ooo,
            spec=spec_cache,
            schedule=sched_66,
            quantiles=pair_q,
        )
        assert fc_ooo.fit_count == 2

        fc_fresh_66 = factory()
        fresh_66 = run_rolling_forecasts(
            panel,
            calendar=calendar,
            forecaster=fc_fresh_66,
            spec=spec_cache,
            schedule=sched_66,
            quantiles=pair_q,
        )
        assert ooo_66.bundles[0].values.tobytes() == fresh_66.bundles[0].values.tobytes()

        # Mutated-past isolation: altering past bars < 70 prevents cache hit on same forecaster.
        past_mut_targets = {k: v.copy() for k, v in panel.targets.items()}
        past_mut_targets["log_rv_gk"][:, :10] += 3.0
        past_mut_panel = PanelDataset(
            spec=panel.spec,
            timestamps_utc=panel.timestamps_utc.copy(),
            targets=past_mut_targets,
            hygiene=panel.hygiene.copy(),
            close=panel.close.copy(),
            fingerprint=f"{panel.fingerprint}_past_mut",
        )
        sched_70 = DenseContiguousGrid(start_utc=timestamps[70], end_utc=timestamps[71])
        fits_before = fc_cached.fit_count
        run_rolling_forecasts(
            past_mut_panel,
            calendar=calendar,
            forecaster=fc_cached,
            spec=spec_cache,
            schedule=sched_70,
            quantiles=pair_q,
        )
        assert fc_cached.fit_count == fits_before + 1


def test_timesfm25_and_chronos2_contracts_with_fake_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Seam S3: TimesFM25 & Chronos2 Apache-2.0 contract, univariate slicing, lazy imports."""
    for cls, expected_model_id in (
        (TimesFM25Forecaster, "google/timesfm-2.5-200m-pytorch"),
        (Chronos2Forecaster, "amazon/chronos-2"),
    ):
        spy_requests: list[UnivariateFMRequest] = []

        def _spy_backend(
            req: UnivariateFMRequest,
            _log: list[UnivariateFMRequest] = spy_requests,
        ) -> np.ndarray:
            _log.append(req)
            last_val = float(req.targets[0, -1])
            q_arr = np.asarray(req.quantiles, dtype=np.float64)
            h_steps = np.arange(req.horizon, dtype=np.float64) * 0.1
            return (
                last_val
                + h_steps[None, :, None]
                + (q_arr[None, None, :] - 0.5)
            )

        fc = cls(model_backend=_spy_backend)
        assert isinstance(fc, Forecaster)
        assert fc.license_tag == "APACHE_2_0"
        assert fc.model_id == expected_model_id
        assert not hasattr(cls, "fit")
        assert not hasattr(fc, "fit")

        # Empty batch returns [] without touching backend or importing optional packages.
        assert fc.forecast_batch([]) == []
        assert len(spy_requests) == 0

        # Multi-asset window -> strict univariate (1, L) float32 slicing in asset order.
        win = _make_synthetic_causal_window(n_assets=4, n_covariates=5, context_len=128, horizon=3)
        bundles = fc.forecast_batch([win])
        assert len(bundles) == 1
        assert len(spy_requests) == 4

        for asset_idx, req in enumerate(spy_requests):
            assert isinstance(req, UnivariateFMRequest)
            assert req.targets.shape == (1, 128)
            assert req.targets.dtype == np.float32
            assert req.horizon == 3
            assert req.quantiles == DEFAULT_QUANTILES
            assert req.asset_index == asset_idx
            assert req.symbol == win.symbols[asset_idx]
            assert req.model_id == expected_model_id
            assert np.allclose(req.targets[0], win.past_targets[asset_idx].astype(np.float32))

        bundle = bundles[0]
        assert bundle.license_tag == "APACHE_2_0"
        assert bundle.leakage_regime == "STRICT_POST_CUTOFF"
        assert bundle.values.shape == (4, 3, len(DEFAULT_QUANTILES))
        assert np.all(np.isfinite(bundle.values))
        assert np.all(np.diff(bundle.values, axis=-1) >= 0.0)
        for asset_idx in range(4):
            expected_q50_h1 = float(win.past_targets[asset_idx, -1].astype(np.float32))
            assert math.isclose(bundle.values[asset_idx, 0, 4], expected_q50_h1, abs_tol=1e-5)

        # Custom quantile subset (0.1, 0.5, 0.9) returns exact (A, H, 3) shape.
        spy_requests.clear()
        subset_bundles = fc.forecast_batch([win], quantiles=(0.1, 0.5, 0.9))
        assert subset_bundles[0].values.shape == (4, 3, 3)
        assert subset_bundles[0].quantiles == (0.1, 0.5, 0.9)
        assert len(spy_requests) == 4
        assert all(req.quantiles == (0.1, 0.5, 0.9) for req in spy_requests)

        # Crossed quantiles are repaired & counted; NaN/inf raises NonFiniteForecastError.
        def _crossed_backend(req: UnivariateFMRequest) -> np.ndarray:
            arr = np.broadcast_to(
                np.arange(1, len(req.quantiles) + 1, dtype=np.float64)[None, None, :],
                (1, req.horizon, len(req.quantiles)),
            ).copy()
            if req.asset_index == 0:
                arr[0, 0, 0], arr[0, 0, 1] = 3.0, 1.0
            return arr

        fc_crossed = cls(model_backend=_crossed_backend)
        repaired = fc_crossed.forecast_batch([win])[0]
        assert repaired.crossing_fixed_count == 1
        assert np.all(np.diff(repaired.values, axis=-1) >= 0.0)

        def _nan_backend(req: UnivariateFMRequest) -> np.ndarray:
            arr = np.zeros((1, req.horizon, len(req.quantiles)), dtype=np.float64)
            arr[0, 0, 0] = float("nan")
            return arr

        fc_nan = cls(model_backend=_nan_backend)
        with pytest.raises(NonFiniteForecastError):
            fc_nan.forecast_batch([win])

        # End-to-end run_rolling_forecasts + Future-Mutation Oracle invariance.
        start_utc = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
        panel, calendar, timestamps = _build_synthetic_ar1_shock_panel(
            start_utc=start_utc, n_bars=40, fomc_indices=(25,)
        )
        spec_h2 = ExperimentCellSpec(
            panel_id=panel.spec.panel_id,
            target="log_rv_gk",
            context_len=16,
            horizon=2,
            encoder=BinarySpikeEncoder(),
        )
        sched = DenseContiguousGrid(start_utc=timestamps[25], end_utc=timestamps[26])
        clean_run = run_rolling_forecasts(
            panel, calendar=calendar, forecaster=fc, spec=spec_h2, schedule=sched
        )
        mut_panel = _mutate_future_targets(panel, origin_ts=timestamps[25], factor=1000.0)
        mut_run = run_rolling_forecasts(
            mut_panel, calendar=calendar, forecaster=fc, spec=spec_h2, schedule=sched
        )
        assert clean_run.license_tag == "APACHE_2_0"
        assert clean_run.bundles[0].values.shape == (2, 2, len(DEFAULT_QUANTILES))
        assert clean_run.bundles[0].values.tobytes() == mut_run.bundles[0].values.tobytes()

        # Default lazy backend does not import anything on init or empty batch.
        lazy_fc = cls()
        assert lazy_fc.forecast_batch([]) == []

    # Tier-1 CI hygiene: torch, timesfm, chronos MUST remain absent from sys.modules.
    assert "torch" not in sys.modules
    assert "timesfm" not in sys.modules
    assert "chronos" not in sys.modules

    # Lazy ImportError when optional dependencies are absent and forecast_batch is non-empty.
    win_small = _make_synthetic_causal_window(n_assets=2, n_covariates=0, context_len=16, horizon=2)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "timesfm", None)
    monkeypatch.setitem(sys.modules, "chronos", None)
    with pytest.raises(ImportError, match="timesfm"):
        TimesFM25Forecaster().forecast_batch([win_small])
    with pytest.raises(ImportError, match="chronos"):
        Chronos2Forecaster().forecast_batch([win_small])


def test_refit_cache_checkpoint_resume_bit_identical(tmp_path: Path) -> None:
    """Seam S3: refit_every_n_bars=24 checkpoint resume is bit-identical across chunk sizes."""
    fomc_target_utc = datetime(2026, 9, 10, 18, 0, tzinfo=UTC)
    start_utc = fomc_target_utc - timedelta(hours=90)
    panel, calendar, timestamps = _build_synthetic_ar1_shock_panel(
        start_utc=start_utc,
        n_bars=100,
        fomc_indices=(30, 44, 58, 72),
        fomc_shock_size=2.5,
        seed=2027,
    )
    spec = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target="log_rv_gk",
        context_len=None,
        horizon=2,
        encoder=BinarySpikeEncoder(),
    )
    # 6 contiguous hourly origins: L=70..75 (crosses stride boundary 72 under stride=24).
    dense_sched = DenseContiguousGrid(start_utc=timestamps[70], end_utc=timestamps[76])
    fast_q = (0.5, 0.9)

    class _InterruptAfterFirstBatch:
        """Thin wrapper raising on the 2nd forecast_batch call to simulate crash after chunk 1."""

        def __init__(self, inner: Forecaster) -> None:
            self._inner = inner
            self._calls = 0

        @property
        def name(self) -> str:
            return self._inner.name

        @property
        def license_tag(self):
            return self._inner.license_tag

        def forecast_batch(self, windows, *, quantiles=DEFAULT_QUANTILES):
            self._calls += 1
            if self._calls > 1:
                raise RuntimeError("Simulated crash after chunk 1")
            return self._inner.forecast_batch(windows, quantiles=quantiles)

    def _make_qr() -> QuantileRegForecaster:
        return QuantileRegForecaster(use_calendar=True, alpha=0.01, refit_every_n_bars=24)

    def _make_lgbm() -> LightGBMForecaster:
        return LightGBMForecaster(
            use_calendar=True, n_estimators=5, refit_every_n_bars=24, seed=42
        )

    cases = (
        ("qr_chunk2", "qr", _make_qr, 2),
        ("lgbm_chunk2", "lgbm", _make_lgbm, 2),
        ("lgbm_midstride_chunk3", "lgbm", _make_lgbm, 3),
    )

    reference_runs: dict[str, ForecastRun] = {}
    for label, model_key, factory, chunk_size in cases:
        ckpt_dir = tmp_path / label
        expected_run = reference_runs.get(model_key)
        if expected_run is None:
            uninterrupted_fc = factory()
            expected_run = run_rolling_forecasts(
                panel,
                calendar=calendar,
                forecaster=uninterrupted_fc,
                spec=spec,
                schedule=dense_sched,
                checkpoint_dir=None,
                chunk_size=chunk_size,
                quantiles=fast_q,
            )
            assert len(expected_run.bundles) == 6
            assert uninterrupted_fc.fit_count == 2
            reference_runs[model_key] = expected_run

        with pytest.raises(RuntimeError, match="Simulated crash after chunk 1"):
            run_rolling_forecasts(
                panel,
                calendar=calendar,
                forecaster=_InterruptAfterFirstBatch(factory()),
                spec=spec,
                schedule=dense_sched,
                checkpoint_dir=ckpt_dir,
                chunk_size=chunk_size,
                quantiles=fast_q,
            )

        resumed_fc = factory()
        resumed_run = run_rolling_forecasts(
            panel,
            calendar=calendar,
            forecaster=resumed_fc,
            spec=spec,
            schedule=dense_sched,
            checkpoint_dir=ckpt_dir,
            chunk_size=chunk_size,
            quantiles=fast_q,
        )
        assert resumed_run.cell_id == expected_run.cell_id
        assert len(resumed_run.bundles) == len(expected_run.bundles) == 6
        for exp_b, got_b in zip(expected_run.bundles, resumed_run.bundles, strict=True):
            assert got_b.origin_ts == exp_b.origin_ts
            assert got_b.values.tobytes() == exp_b.values.tobytes()


def test_chronos2_and_timesfm25_lazy_backends_runtime_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Seam S3: verify lazy Chronos-2 3D (1, 1, L) tensor input & TimesFM 2.5 ForecastConfig."""
    assert "torch" not in sys.modules
    assert "chronos" not in sys.modules
    assert "timesfm" not in sys.modules

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)
            self.shape = self._arr.shape
            self.ndim = self._arr.ndim
            self.dtype = self._arr.dtype

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def empty_cache() -> None:
            pass

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32
    fake_torch.cuda = _FakeCuda()
    fake_torch.as_tensor = lambda x, dtype=None: _FakeTensor(np.asarray(x, dtype=dtype))

    # 1. Chronos2Pipeline.predict_quantiles must receive 3D (batch=1, variates=1, history=L)
    chronos_seen_shapes: list[tuple[int, ...]] = []
    chronos_seen_devices: list[str] = []

    class _FakeChronos2Pipeline:
        @classmethod
        def from_pretrained(cls, model_id: str, *, device_map: str) -> _FakeChronos2Pipeline:
            chronos_seen_devices.append(device_map)
            return cls()

        def predict_quantiles(
            self,
            *,
            inputs: _FakeTensor,
            prediction_length: int,
            quantile_levels: list[float],
        ) -> tuple[list[_FakeTensor], list[_FakeTensor]]:
            chronos_seen_shapes.append(inputs.shape)
            if inputs.ndim != 3:
                raise ValueError(
                    f"Chronos2Pipeline.predict_quantiles requires 3D inputs, got {inputs.shape}"
                )
            last_val = float(inputs.numpy()[0, 0, -1])
            q_arr = np.asarray(quantile_levels, dtype=np.float32)
            h_steps = np.arange(prediction_length, dtype=np.float32) * 0.1
            out = last_val + h_steps[None, :, None] + (q_arr[None, None, :] - 0.5)
            return [_FakeTensor(out)], [_FakeTensor(out[:, :, 1])]

    fake_chronos = types.ModuleType("chronos")
    fake_chronos.Chronos2Pipeline = _FakeChronos2Pipeline

    # 2. TimesFM_2p5_200M_torch must receive infer_is_positive=False, per_core_batch_size=1, device
    tfm25_compiled_configs: list[dict[str, object]] = []
    tfm25_devices: list[str] = []

    class _FakeInnerModule:
        def to(self, device: str) -> None:
            tfm25_devices.append(device)

    class _FakeForecastConfig:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class _FakeTimesFM25Model:
        def __init__(self) -> None:
            self.model = _FakeInnerModule()

        @classmethod
        def from_pretrained(cls, model_id: str) -> _FakeTimesFM25Model:
            return cls()

        def compile(self, cfg: _FakeForecastConfig) -> None:
            tfm25_compiled_configs.append(cfg.kwargs)

        def forecast(
            self, *, horizon: int, inputs: list[np.ndarray]
        ) -> tuple[np.ndarray, np.ndarray]:
            last_val = float(inputs[0][-1])
            deciles = np.asarray(DEFAULT_QUANTILES, dtype=np.float64)
            h_steps = np.arange(horizon, dtype=np.float64) * 0.1
            # 10 channels: [mean, q10..q90]
            q_deciles = last_val + h_steps[None, :, None] + (deciles[None, None, :] - 0.5)
            mean_col = q_deciles[:, :, 4:5]
            return mean_col[:, :, 0], np.concatenate((mean_col, q_deciles), axis=-1)

    fake_timesfm = types.ModuleType("timesfm")
    fake_timesfm.TimesFM_2p5_200M_torch = _FakeTimesFM25Model
    fake_timesfm.ForecastConfig = _FakeForecastConfig

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "chronos", fake_chronos)
    monkeypatch.setitem(sys.modules, "timesfm", fake_timesfm)

    win = _make_synthetic_causal_window(n_assets=2, n_covariates=0, context_len=35, horizon=2)
    req_q = (0.1, 0.5, 0.9)

    chronos_fc = Chronos2Forecaster()
    chronos_bundle = chronos_fc.forecast_batch([win], quantiles=req_q)[0]
    assert chronos_seen_shapes == [(1, 1, 35), (1, 1, 35)]
    assert chronos_seen_devices == ["cpu"]
    assert chronos_bundle.license_tag == "APACHE_2_0"
    assert chronos_bundle.values.shape == (2, 2, 3)
    for asset_idx in range(2):
        expected_q50 = float(win.past_targets[asset_idx, -1].astype(np.float32))
        assert math.isclose(chronos_bundle.values[asset_idx, 0, 1], expected_q50, abs_tol=1e-5)

    tfm25_fc = TimesFM25Forecaster(device="cpu")
    tfm25_bundle = tfm25_fc.forecast_batch([win], quantiles=req_q)[0]
    assert tfm25_devices == ["cpu"]
    assert len(tfm25_compiled_configs) == 1
    assert tfm25_compiled_configs[0]["infer_is_positive"] is False
    assert tfm25_compiled_configs[0]["per_core_batch_size"] == 1
    assert tfm25_compiled_configs[0]["max_context"] == 64  # patch-32 aligned >= 35
    assert tfm25_bundle.license_tag == "APACHE_2_0"
    assert tfm25_bundle.values.shape == (2, 2, 3)
    for asset_idx in range(2):
        expected_q50 = float(win.past_targets[asset_idx, -1].astype(np.float32))
        assert math.isclose(tfm25_bundle.values[asset_idx, 0, 1], expected_q50, abs_tol=1e-5)

    # 3. Item 4: TimesFM3 lazy backend strips model_id & releases OOM traceback before CPU fallback
    import dataclasses

    class _FakeOOM(RuntimeError):
        pass

    exc_during_fallback: list[BaseException | None] = []
    oom_loaded_ids: list[str] = []
    moved_devices: list[str] = []

    class _FakeCudaOOM:
        OutOfMemoryError = _FakeOOM

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def empty_cache() -> None:
            exc_during_fallback.append(sys.exc_info()[1])

    fake_torch.cuda = _FakeCudaOOM()
    fake_torch.device = lambda d: str(d)

    @dataclasses.dataclass
    class _FakeTfm3Cfg:
        device: str
        per_core_batch_size: int
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES

    class _FakeTfm3Model:
        def to(self, device: str) -> None:
            exc_during_fallback.append(sys.exc_info()[1])
            moved_devices.append(str(device))

    class _FakeTfm3Output:
        def __init__(self, quantiles: np.ndarray) -> None:
            self.quantiles = quantiles

    class _FakeTimesFM3Evaluator:
        def __init__(self, device: str, per_core_batch_size: int) -> None:
            self.device = device
            self.config = _FakeTfm3Cfg(device=device, per_core_batch_size=per_core_batch_size)
            self.model = _FakeTfm3Model()
            self._calls = 0

        @classmethod
        def from_pretrained(
            cls, model_id: str, *, device: str, per_core_batch_size: int
        ) -> _FakeTimesFM3Evaluator:
            oom_loaded_ids.append(model_id)
            return cls(device=device, per_core_batch_size=per_core_batch_size)

        def predict_batch(self, *, contexts: list[np.ndarray], horizon: int, **_kwargs: object):
            self._calls += 1
            if self._calls == 1:
                raise _FakeOOM("Simulated 4 GB RTX 3050 CUDA OOM")
            ctx = contexts[0]
            deciles = np.asarray(DEFAULT_QUANTILES, dtype=np.float64)
            out = ctx[:, -1:].astype(np.float64)[:, :, None] + (deciles[None, None, :] - 0.5)
            return [_FakeTfm3Output(np.repeat(out, horizon, axis=1))]

    fake_tfm3 = types.ModuleType("timesfm3")
    fake_tfm3.TimesFM3Evaluator = _FakeTimesFM3Evaluator
    monkeypatch.setitem(sys.modules, "timesfm3", fake_tfm3)

    tfm3_oom_fc = TimesFM3Forecaster(
        TimesFM3Config(model_id="  google/timesfm-3.0-pytorch  ", allow_cpu_fallback=True),
        device="cuda",
    )
    tfm3_oom_bundle = tfm3_oom_fc.forecast_batch([win], quantiles=req_q)[0]
    assert oom_loaded_ids == ["google/timesfm-3.0-pytorch"]
    assert moved_devices == ["cpu"]
    # Traceback MUST already be cleared (sys.exc_info()[1] is None) when fallback frees VRAM!
    assert exc_during_fallback and all(exc is None for exc in exc_during_fallback)
    assert not hasattr(tfm3_oom_fc._backend, "_requested_device")
    assert tfm3_oom_bundle.values.shape == (2, 2, 3)


def test_box_l1_quantile_solver_matches_sklearn_highs_ipm() -> None:
    """Large-N box-constrained L1 L-BFGS-B solver must match sklearn HiGHS-IPM objective."""
    from sklearn.linear_model import QuantileRegressor

    from macroshock.forecasting.baselines import _fit_box_l1_quantile_models

    rng = np.random.default_rng(7)
    x = rng.standard_normal((600, 6))
    y = -8.0 + x @ np.array([0.5, -0.3, 0.2, 0.0, 0.0, 0.4]) + rng.standard_normal(600) * 0.5
    qs = (0.1, 0.5, 0.9)
    alpha = 0.01

    fast_models = _fit_box_l1_quantile_models(x, y, qs, alpha)
    for q, fast_m in zip(qs, fast_models, strict=True):
        ref_m = QuantileRegressor(quantile=q, alpha=alpha, solver="highs-ipm").fit(x, y)
        pred_fast = fast_m.predict(x)
        pred_ref = ref_m.predict(x)
        obj_fast = float(
            np.mean(np.maximum(q * (y - pred_fast), (q - 1.0) * (y - pred_fast)))
            + alpha * np.sum(np.abs(fast_m.coef_))
        )
        obj_ref = float(
            np.mean(np.maximum(q * (y - pred_ref), (q - 1.0) * (y - pred_ref)))
            + alpha * np.sum(np.abs(ref_m.coef_))
        )
        assert abs(obj_fast - obj_ref) < 1e-5
        assert np.max(np.abs(pred_fast - pred_ref)) < 5e-3





