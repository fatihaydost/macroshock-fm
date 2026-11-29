"""Seam S3 tests: causal rolling forecasting, atomic checkpointing, and expanding Log-HAR."""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from macroshock.forecasting import (
    DEFAULT_QUANTILES,
    DenseContiguousGrid,
    EventAnchorGrid,
    ExperimentCellSpec,
    FakeForecaster,
    ForecastBundle,
    Forecaster,
    ForecastRun,
    LiveOrigin,
    LogHARHoDForecaster,
    NonFiniteForecastError,
    run_rolling_forecasts,
)
from macroshock.market_panel import (
    BinarySpikeEncoder,
    HoDFourierEncoder,
    InMemoryFeed,
    InsufficientValidHistoryError,
    MacroCalendar,
    MacroEvent,
    PanelDataset,
    PanelSpec,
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
