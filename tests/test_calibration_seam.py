"""Seam S5 tests: horizon-keyed online calibration engine, Native, two-sided ECC, and evaluate()."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from macroshock.calibration import (
    EVENT_PRECEDENCE,
    ACICalibrator,
    CalibratedBundle,
    CalibratedRun,
    Calibrator,
    ECCCalibrator,
    EvaluationReport,
    NativeCalibrator,
    OnlineCalibrationEngine,
    RegimeMetrics,
    RegimeMixingError,
    SettledOutcome,
    VCPICalibrator,
    evaluate,
    resolve_regime_bucket,
)
from macroshock.forecasting import (
    DEFAULT_QUANTILES,
    DenseContiguousGrid,
    ExperimentCellSpec,
    FakeForecaster,
    ForecastBundle,
    ForecastRun,
    run_rolling_forecasts,
)
from macroshock.market_panel import (
    TIMESFM3_CUTOFF_UTC,
    HoDFourierEncoder,
    HygieneFlag,
    InMemoryFeed,
    LeakageRegime,
    MacroCalendar,
    MacroEvent,
    PanelDataset,
    PanelSpec,
    TargetKind,
    build_panel,
)


def _ohlcv_from_log_rv(
    timestamps: list[datetime],
    log_rv_series: np.ndarray,
    *,
    volumes: np.ndarray | None = None,
    open_multipliers: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build exact synthetic OHLCV where Garman-Klass log_rv_gk equals log_rv_series.

    For O = C = base, H = base * exp(d), L = base * exp(-d):
        ln(C/O) = 0, ln(H/L) = 2*d => rv_gk = 0.5 * (2*d)^2 = 2 * d^2.
    Choosing d = sqrt(0.5 * exp(y)) reproduces log_rv_gk == y cleanly.
    """
    n = len(timestamps)
    d = np.sqrt(0.5 * np.exp(log_rv_series))
    base = np.full(n, 100.0, dtype=np.float64)
    if open_multipliers is not None:
        base = base * open_multipliers.astype(np.float64)
    open_ = base.copy()
    close = base.copy()
    high = base * np.exp(d)
    low = base * np.exp(-d)
    vol = np.full(n, 10_000.0, dtype=np.float64) if volumes is None else volumes.astype(np.float64)
    index = pd.DatetimeIndex(timestamps, tz=UTC).as_unit("s")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=index,
    )


def _make_panel(
    *,
    panel_id: str,
    symbols: tuple[str, ...],
    timestamps: list[datetime],
    log_rv_by_symbol: dict[str, np.ndarray],
    negative_controls: dict[str, tuple[str, ...]] | None = None,
    volumes_by_symbol: dict[str, np.ndarray] | None = None,
    open_mult_by_symbol: dict[str, np.ndarray] | None = None,
) -> PanelDataset:
    spec = PanelSpec(
        panel_id=panel_id,
        schedule="CME_23x5",
        symbols=symbols,
        negative_controls={} if negative_controls is None else negative_controls,
    )
    frames = {
        sym: _ohlcv_from_log_rv(
            timestamps,
            log_rv_by_symbol[sym],
            volumes=None if volumes_by_symbol is None else volumes_by_symbol.get(sym),
            open_multipliers=None
            if open_mult_by_symbol is None
            else open_mult_by_symbol.get(sym),
        )
        for sym in symbols
    }
    return build_panel(
        spec,
        feed=InMemoryFeed(frames),
        start_utc=timestamps[0],
        end_utc=timestamps[-1] + timedelta(hours=1),
    )


def _make_bundle(
    *,
    panel_id: str,
    origin_ts: datetime,
    symbols: tuple[str, ...],
    values: np.ndarray,
    target_kind: TargetKind = "log_rv_gk",
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    forecaster_name: str = "fake",
    leakage_regime: LeakageRegime | None = None,
) -> ForecastBundle:
    horizon = values.shape[1]
    target_hours = np.array(
        [
            np.datetime64(int((origin_ts + timedelta(hours=k)).timestamp()), "s")
            for k in range(horizon)
        ],
        dtype="datetime64[s]",
    )
    regime: LeakageRegime
    if leakage_regime is not None:
        regime = leakage_regime
    elif origin_ts >= TIMESFM3_CUTOFF_UTC:
        regime = "STRICT_POST_CUTOFF"
    else:
        regime = "PRE_CUTOFF_CONTAMINATION_FLAGGED"

    return ForecastBundle(
        panel_id=panel_id,
        origin_ts=origin_ts,
        target_hours=target_hours,
        symbols=symbols,
        target_kind=target_kind,
        quantiles=quantiles,
        values=values.astype(np.float64),
        forecaster_name=forecaster_name,
        license_tag="APACHE_2_0",
        leakage_regime=regime,
        crossing_fixed_count=0,
        underfilled=False,
        actual_context_len=32,
    )


def _make_forecast_run(
    *,
    panel: PanelDataset,
    bundles: list[ForecastBundle],
    target: TargetKind = "log_rv_gk",
    horizon: int = 2,
    forecaster_name: str = "fake",
) -> ForecastRun:
    spec = ExperimentCellSpec(
        panel_id=panel.spec.panel_id,
        target=target,
        context_len=32,
        horizon=horizon,
        encoder=HoDFourierEncoder(),
    )
    return ForecastRun(
        cell_id="test_cell_s5",
        spec=spec,
        forecaster_name=forecaster_name,
        license_tag="APACHE_2_0",
        bundles=tuple(bundles),
    )


def _linear_deciles(q10: float, q90: float) -> np.ndarray:
    """Return 9 linearly spaced deciles from q10 to q90."""
    return np.linspace(q10, q90, len(DEFAULT_QUANTILES), dtype=np.float64)


@dataclass
class _SpyCalibrator:
    """Minimal Calibrator implementation recording exact calibrate/observe ordering."""

    trace: list[tuple[object, ...]] = field(default_factory=list)
    clone_calls: int = 0

    @property
    def name(self) -> str:
        return "spy"

    def calibrate(
        self,
        bundle: ForecastBundle,
        *,
        horizon_regimes: tuple[str, ...],
    ) -> CalibratedBundle:
        self.trace.append(("calibrate", bundle.origin_ts, horizon_regimes))
        return CalibratedBundle(
            forecast=bundle,
            calibrated_values=bundle.values.copy(),
            policy_name=self.name,
            warmup_used=False,
        )

    def observe(self, outcome: SettledOutcome) -> None:
        self.trace.append(
            (
                "observe",
                outcome.origin_ts,
                outcome.target_hour,
                outcome.horizon_step,
                outcome.regime_bucket,
                outcome.hygiene_ok.copy(),
                outcome.realized.copy(),
            )
        )

    def clone_fresh(self) -> _SpyCalibrator:
        self.clone_calls += 1
        return _SpyCalibrator(trace=self.trace)


def test_online_engine_horizon_keyed_delay_queue_and_warmup_isolation() -> None:
    """Verify h-step settlement delay causality, h=1/h=2 isolation, and warmup_before_utc."""
    # --- Part 1: Strict h-step delay queue causality (ADR-0004) ---
    base = datetime(2026, 9, 1, 10, 0, tzinfo=UTC)
    timestamps = [base + timedelta(hours=i) for i in range(10)]
    symbols = ("ZN=F", "CL=F")
    panel = _make_panel(
        panel_id="cme_delay_test",
        symbols=symbols,
        timestamps=timestamps,
        log_rv_by_symbol={
            "ZN=F": np.full(len(timestamps), -5.0, dtype=np.float64),
            "CL=F": np.full(len(timestamps), -5.5, dtype=np.float64),
        },
    )
    calendar = MacroCalendar(events=(), schema_version="1.0")

    origins = [datetime(2026, 9, 1, h, 0, tzinfo=UTC) for h in (12, 13, 14, 15)]
    base_deciles = _linear_deciles(-6.0, -4.0)
    raw_vals = np.broadcast_to(base_deciles, (2, 2, 9)).copy()

    # Deliberately pass bundles out of chronological order to verify sorting by origin_ts.
    bundles = [
        _make_bundle(panel_id=panel.spec.panel_id, origin_ts=ts, symbols=symbols, values=raw_vals)
        for ts in (origins[2], origins[0], origins[3], origins[1])
    ]
    run = _make_forecast_run(panel=panel, bundles=bundles, horizon=2)

    spy = _SpyCalibrator()
    assert isinstance(spy, Calibrator)
    assert isinstance(NativeCalibrator(), Calibrator)
    assert isinstance(ECCCalibrator(), Calibrator)

    cal_run = OnlineCalibrationEngine.run(
        run,
        panel=panel,
        calendar=calendar,
        calibrator=spy,
        warmup_before_utc=None,
    )
    assert isinstance(cal_run, CalibratedRun)
    assert spy.clone_calls == 1
    assert [cb.forecast.origin_ts for cb in cal_run.bundles] == origins
    assert all(cb.warmup_used is False for cb in cal_run.bundles)

    # Locate index of each calibrate call in the exact execution trace.
    cal_idx = {
        entry[1]: idx for idx, entry in enumerate(spy.trace) if entry[0] == "calibrate"
    }
    obs_before_13 = [
        (entry[1], entry[2], entry[3])
        for entry in spy.trace[: cal_idx[origins[1]]]
        if entry[0] == "observe"
    ]
    obs_before_14 = [
        (entry[1], entry[2], entry[3])
        for entry in spy.trace[: cal_idx[origins[2]]]
        if entry[0] == "observe"
    ]

    t12, t13, t14 = origins[0], origins[1], origins[2]
    # At origin=13:00Z: h=1 targeting 12:00Z ([12:00Z, 13:00Z)) IS settled,
    # but h=2 targeting 13:00Z ([13:00Z, 14:00Z)) is NOT settled yet!
    assert (t12, t12, 1) in obs_before_13
    assert (t12, t13, 2) not in obs_before_13

    # At origin=14:00Z: h=2 targeting 13:00Z IS now settled and observed before calibrate(14:00Z),
    # while origin=13:00Z's h=2 targeting 14:00Z is still unsettled!
    assert (t12, t13, 2) in obs_before_14
    assert (t13, t13, 1) in obs_before_14
    assert (t13, t14, 2) not in obs_before_14

    # --- Part 2: Strict h=1 vs h=2 state isolation (no cross-contamination) ---
    # Realized y == -4.0 for all bars. Raw forecast predicts q90 = -4.05 at h=1 (residual +0.05)
    # and q90 = -8.0 at h=2 (residual +4.0).
    iso_start = datetime(2026, 9, 2, 0, 0, tzinfo=UTC)
    iso_timestamps = [iso_start + timedelta(hours=i) for i in range(12)]
    iso_panel = _make_panel(
        panel_id="cme_h_iso",
        symbols=("ZN=F",),
        timestamps=iso_timestamps,
        log_rv_by_symbol={"ZN=F": np.full(len(iso_timestamps), -4.0, dtype=np.float64)},
    )
    iso_vals = np.empty((1, 2, 9), dtype=np.float64)
    iso_vals[0, 0, :] = _linear_deciles(-6.0, -4.05)  # h=1: y - q90 = +0.05
    iso_vals[0, 1, :] = _linear_deciles(-10.0, -8.0)  # h=2: y - q90 = +4.00
    iso_bundles = [
        _make_bundle(
            panel_id=iso_panel.spec.panel_id,
            origin_ts=iso_timestamps[i],
            symbols=("ZN=F",),
            values=iso_vals,
        )
        for i in range(8)
    ]
    iso_run = _make_forecast_run(panel=iso_panel, bundles=iso_bundles, horizon=2)
    ecc_template = ECCCalibrator(alpha=0.10, min_bucket_samples=5, shrinkage_k=3.0, two_sided=True)
    iso_cal = OnlineCalibrationEngine.run(
        iso_run,
        panel=iso_panel,
        calendar=calendar,
        calibrator=ecc_template,
    )
    # Verify clone_fresh kept template untouched and instance calling style works identically.
    iso_cal_repeat = OnlineCalibrationEngine().run(
        iso_run,
        panel=iso_panel,
        calendar=calendar,
        calibrator=ecc_template,
    )
    for b1, b2 in zip(iso_cal.bundles, iso_cal_repeat.bundles, strict=True):
        np.testing.assert_array_equal(b1.calibrated_values, b2.calibrated_values)

    # At step 1 (origin_ts=01:00Z): h=1 settled (+0.05), h=2 unsettled -> h=2 shift MUST be 0.0!
    assert math.isclose(float(iso_cal.bundles[1].calibrated_values[0, 0, -1]), -4.0, abs_tol=1e-9)
    assert math.isclose(float(iso_cal.bundles[1].calibrated_values[0, 1, -1]), -8.0, abs_tol=1e-9)

    # At step 2 (origin_ts = 02:00Z): h=2 from step 0 has now settled (+4.00);
    # h=1 MUST remain shifted by +0.05 only (no bleed from h=2's +4.00!),
    # and h=2 MUST be shifted by +4.00 (no bleed from h=1's +0.05!).
    assert math.isclose(float(iso_cal.bundles[2].calibrated_values[0, 0, -1]), -4.0, abs_tol=1e-9)
    assert math.isclose(float(iso_cal.bundles[2].calibrated_values[0, 1, -1]), -4.0, abs_tol=1e-9)

    # --- Part 3: Warmup isolation (Decision 1-A: ECC-Warmed vs ECC-Pure) ---
    # 5 pre-cutoff FOMC shock bars (< 2026-09-01Z) with +3.0 upper residual, followed by
    # post-cutoff bars (>= 2026-09-01Z) including a post-cutoff FOMC shock.
    pre_start = datetime(2026, 8, 31, 14, 0, tzinfo=UTC)
    warm_timestamps = [pre_start + timedelta(hours=i) for i in range(20)]
    fomc_pre_hours = [pre_start + timedelta(hours=k) for k in (0, 2, 4, 6, 8)]
    fomc_post_hour = datetime(2026, 9, 1, 2, 0, tzinfo=UTC)  # Sep 1 02Z
    fomc_all = [*fomc_pre_hours, fomc_post_hour]
    fomc_set = set(fomc_all)

    zn_realized = np.array(
        [-2.0 if ts in fomc_set else -5.9 for ts in warm_timestamps],
        dtype=np.float64,
    )
    warm_panel = _make_panel(
        panel_id="cme_warmup",
        symbols=("ZN=F",),
        timestamps=warm_timestamps,
        log_rv_by_symbol={"ZN=F": zn_realized},
    )
    warm_events = tuple(
        MacroEvent(
            event_id=f"fomc_{idx}",
            event_family="FOMC",
            scheduled_utc=ts + timedelta(minutes=30),
            shock_hour=ts,
            known_before_utc=ts - timedelta(days=30),
            source_ref="test_fed",
        )
        for idx, ts in enumerate(fomc_all)
    )
    warm_cal = MacroCalendar(events=warm_events, schema_version="1.0")

    # Raw forecast predicts q10=-7.0, q50=-6.0, q90=-5.0 (FOMC y-q90=+3.0, calm y-q90=-0.9).
    warm_raw = _linear_deciles(-7.0, -5.0)[np.newaxis, np.newaxis, :]
    warm_bundles = [
        _make_bundle(
            panel_id=warm_panel.spec.panel_id,
            origin_ts=ts,
            symbols=("ZN=F",),
            values=warm_raw,
        )
        for ts in warm_timestamps
    ]
    warm_run = _make_forecast_run(panel=warm_panel, bundles=warm_bundles, horizon=1)

    # Without warmup_before_utc, mixing PRE_CUTOFF and STRICT_POST_CUTOFF raises RegimeMixingError.
    unsplit_cal = OnlineCalibrationEngine.run(
        warm_run,
        panel=warm_panel,
        calendar=warm_cal,
        calibrator=ECCCalibrator(),
        warmup_before_utc=None,
    )
    with pytest.raises(RegimeMixingError):
        evaluate(unsplit_cal, panel=warm_panel, calendar=warm_cal, horizon_step=1)

    # With warmup_before_utc=TIMESFM3_CUTOFF_UTC (ECC-Warmed): pre-cutoff bundles warm up state
    # and are dropped from CalibratedRun.bundles; post-cutoff bundles carry warmup_used=True.
    warmed_cal = OnlineCalibrationEngine.run(
        warm_run,
        panel=warm_panel,
        calendar=warm_cal,
        calibrator=ECCCalibrator(),
        warmup_before_utc=TIMESFM3_CUTOFF_UTC,
    )
    assert warmed_cal.warmup_before_utc == TIMESFM3_CUTOFF_UTC
    assert len(warmed_cal.bundles) > 0
    assert all(cb.forecast.origin_ts >= TIMESFM3_CUTOFF_UTC for cb in warmed_cal.bundles)
    assert all(cb.warmup_used is True for cb in warmed_cal.bundles)

    # Post-cutoff FOMC shock at 2026-09-01T02:00Z MUST already carry +3.0 shift (-5.0 + 3.0 = -2.0).
    post_fomc_bundle = next(
        cb for cb in warmed_cal.bundles if cb.forecast.origin_ts == fomc_post_hour
    )
    assert math.isclose(float(post_fomc_bundle.calibrated_values[0, 0, -1]), -2.0, abs_tol=1e-9)

    # Evaluate scores strictly post-cutoff without RegimeMixingError!
    report = evaluate(warmed_cal, panel=warm_panel, calendar=warm_cal, horizon_step=1)
    assert isinstance(report, EvaluationReport)
    assert report.leakage_regime == "STRICT_POST_CUTOFF"
    assert report.warmup_before_utc == TIMESFM3_CUTOFF_UTC
    assert report.by_regime["FOMC"].n == 1
    assert report.by_regime["FOMC"].cov_q90 == 1.0


def test_ecc_cold_start_fallback_multi_event_precedence_and_negative_control_isolation() -> None:
    """Pin Review Focus #3: cold start, precedence, two-sided ECC & EIA-excluded ALL_MACRO."""
    # --- Part 1: Deterministic EVENT_PRECEDENCE & known_before_utc guard ---
    assert EVENT_PRECEDENCE == (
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

    t_multi = datetime(2026, 10, 14, 14, 0, tzinfo=UTC)
    ev_cpi = MacroEvent(
        event_id="cpi_1",
        event_family="CPI",
        scheduled_utc=t_multi + timedelta(minutes=30),
        shock_hour=t_multi,
        known_before_utc=t_multi - timedelta(days=30),
        source_ref="bls",
    )
    ev_eia_oil = MacroEvent(
        event_id="eia_oil_1",
        event_family="EIA_OIL",
        scheduled_utc=t_multi + timedelta(minutes=30),
        shock_hour=t_multi,
        known_before_utc=t_multi - timedelta(days=7),
        source_ref="eia",
    )
    ev_fomc_late = MacroEvent(
        event_id="fomc_unannounced",
        event_family="FOMC",
        scheduled_utc=t_multi + timedelta(minutes=45),
        shock_hour=t_multi,
        known_before_utc=t_multi + timedelta(minutes=15),  # NOT known at t_multi!
        source_ref="fed",
    )
    multi_cal = MacroCalendar(events=(ev_eia_oil, ev_cpi, ev_fomc_late), schema_version="1.0")

    # At origin_ts = t_multi: FOMC is not yet known -> CPI beats EIA_OIL deterministically.
    assert resolve_regime_bucket(t_multi, multi_cal, t_multi) == "CPI"
    # Once FOMC is known (origin_ts = t_multi + 20m): FOMC outranks CPI and EIA_OIL.
    assert resolve_regime_bucket(t_multi, multi_cal, t_multi + timedelta(minutes=20)) == "FOMC"
    # Non-event hour resolves to CALM.
    assert resolve_regime_bucket(t_multi + timedelta(hours=1), multi_cal, t_multi) == "CALM"

    # --- Part 2: Cold-start zero-crash fallback (empty -> 0.0, then calm -> CALM) ---
    cold_ecc = ECCCalibrator(alpha=0.10, min_bucket_samples=5, shrinkage_k=3.0, two_sided=True)
    t0 = datetime(2026, 9, 10, 12, 0, tzinfo=UTC)
    raw_0 = _linear_deciles(-7.0, -5.0)[np.newaxis, np.newaxis, :]
    b0 = _make_bundle(panel_id="cme_cold", origin_ts=t0, symbols=("ZN=F",), values=raw_0)

    # Cold-start on unseen FOMC before ANY observations -> shift 0.0, zero exceptions.
    cal_cold_fomc = cold_ecc.calibrate(b0, horizon_regimes=("FOMC",))
    np.testing.assert_allclose(cal_cold_fomc.calibrated_values, raw_0, atol=1e-12)

    # Observe one calm outcome with upper residual +0.20 (y = -4.80) and lower residual -2.20,
    # then observe a second calm outcome with lower surprise y = -7.15 (s_lo = +0.15).
    b_calm1 = _make_bundle(
        panel_id="cme_cold",
        origin_ts=t0 + timedelta(hours=1),
        symbols=("ZN=F",),
        values=raw_0,
    )
    cold_ecc.calibrate(b_calm1, horizon_regimes=("CALM",))
    cold_ecc.observe(
        SettledOutcome(
            origin_ts=b_calm1.origin_ts,
            target_hour=b_calm1.origin_ts,
            horizon_step=1,
            symbols=("ZN=F",),
            realized=np.array([-4.80], dtype=np.float64),
            hygiene_ok=np.array([True], dtype=bool),
            regime_bucket="CALM",
        )
    )
    b_calm2 = _make_bundle(
        panel_id="cme_cold",
        origin_ts=t0 + timedelta(hours=2),
        symbols=("ZN=F",),
        values=raw_0,
    )
    cold_ecc.calibrate(b_calm2, horizon_regimes=("CALM",))
    cold_ecc.observe(
        SettledOutcome(
            origin_ts=b_calm2.origin_ts,
            target_hour=b_calm2.origin_ts,
            horizon_step=1,
            symbols=("ZN=F",),
            realized=np.array([-7.15], dtype=np.float64),
            hygiene_ok=np.array([True], dtype=bool),
            regime_bucket="CALM",
        )
    )
    # Now FOMC has 0 FOMC and 0 ALL_MACRO samples -> MUST fall back cleanly to CALM shifts!
    b_unseen = _make_bundle(
        panel_id="cme_cold",
        origin_ts=t0 + timedelta(hours=3),
        symbols=("ZN=F",),
        values=raw_0,
    )
    cal_fallback = cold_ecc.calibrate(b_unseen, horizon_regimes=("FOMC",))
    assert math.isclose(float(cal_fallback.calibrated_values[0, 0, -1]), -5.0 + 0.20, abs_tol=1e-9)
    assert math.isclose(float(cal_fallback.calibrated_values[0, 0, 0]), -7.0 - 0.15, abs_tol=1e-9)

    # --- Part 3: Two-sided proactive ECC widening + calm isolation + EIA-excluded ALL_MACRO ---
    # Stream with ZN=F and NG=F (negative control for FOMC):
    # - Raw forecast always predicts q10 = -7.0, q50 = -6.0, q90 = -5.0 for both assets.
    # - 10 calm hours: ZN=F y = -4.90 (s_hi=+0.10), alternating with -7.10 (s_lo=+0.10);
    #   NG=F y = -4.90 (s_hi=+0.10) / -7.10 (s_lo=+0.10).
    # - 5 EIA_GAS hours BEFORE FOMC probes: NG=F jumps y=-2.50 (s_hi=+2.50), ZN=F stays calm.
    # - 5 FOMC hours: ZN=F has 4 upside shocks (s_hi=+3.00) and 1 downside shock (s_lo=+1.50);
    #   NG=F stays muted at y = -4.95 (s_hi=+0.05) on all 5 FOMC hours!
    # - Final calm, FOMC, and EIA_GAS probe hours verify calibrated quantiles directly.
    start = datetime(2026, 9, 15, 0, 0, tzinfo=UTC)
    n_bars = 40
    timestamps = [start + timedelta(hours=i) for i in range(n_bars)]

    eia_gas_indices = [4, 7, 10, 13, 16, 36]
    fomc_indices = [18, 20, 22, 24, 26, 34]  # first FOMC at idx 18 is AFTER 5 EIA_GAS spikes!
    calm_probe_idx = 32
    fomc_probe_idx = 34
    eia_probe_idx = 36

    zn_y = np.empty(n_bars, dtype=np.float64)
    ng_y = np.empty(n_bars, dtype=np.float64)
    for i in range(n_bars):
        # Calm baseline: alternating mild +0.10 upper / +0.10 lower residuals
        calm_val = -4.90 if (i % 2 == 0) else -7.10
        zn_y[i] = calm_val
        ng_y[i] = calm_val

    for idx in eia_gas_indices:
        zn_y[idx] = -4.90  # ZN=F unaffected by EIA_GAS
        ng_y[idx] = -2.50  # NG=F +2.50 shock on EIA_GAS!

    for j, idx in enumerate(fomc_indices):
        # 4 upside shocks (+3.00 above q90=-5.0) and 1 downside surprise (+1.50 below q10=-7.0)
        zn_y[idx] = -8.50 if j == 2 else -2.00
        ng_y[idx] = -4.95  # NG=F muted +0.05 on FOMC (negative control!)

    panel = _make_panel(
        panel_id="cme_neg_ctrl",
        symbols=("ZN=F", "NG=F"),
        timestamps=timestamps,
        log_rv_by_symbol={"ZN=F": zn_y, "NG=F": ng_y},
        negative_controls={"FOMC": ("NG=F",)},
    )
    events: list[MacroEvent] = []
    for k, idx in enumerate(eia_gas_indices):
        ts = timestamps[idx]
        events.append(
            MacroEvent(
                event_id=f"eia_gas_{k}",
                event_family="EIA_GAS",
                scheduled_utc=ts + timedelta(minutes=30),
                shock_hour=ts,
                known_before_utc=ts - timedelta(days=7),
                source_ref="eia",
            )
        )
    for k, idx in enumerate(fomc_indices):
        ts = timestamps[idx]
        events.append(
            MacroEvent(
                event_id=f"fomc_{k}",
                event_family="FOMC",
                scheduled_utc=ts + timedelta(minutes=30),
                shock_hour=ts,
                known_before_utc=ts - timedelta(days=30),
                source_ref="fed",
            )
        )
    calendar = MacroCalendar(events=tuple(events), schema_version="1.0")

    raw_vals = np.broadcast_to(_linear_deciles(-7.0, -5.0), (2, 1, 9)).copy()
    bundles = [
        _make_bundle(
            panel_id=panel.spec.panel_id,
            origin_ts=ts,
            symbols=("ZN=F", "NG=F"),
            values=raw_vals,
        )
        for ts in timestamps
    ]
    run = _make_forecast_run(panel=panel, bundles=bundles, horizon=1)

    cal_run = OnlineCalibrationEngine.run(
        run,
        panel=panel,
        calendar=calendar,
        calibrator=ECCCalibrator(alpha=0.10, min_bucket_samples=5, shrinkage_k=3.0, two_sided=True),
    )

    # Check 1: At first FOMC (idx 18), NG=F has already seen FIVE +2.50 EIA_GAS jumps,
    # yet ALL_MACRO MUST exclude EIA_GAS so NG=F falls back to CALM (+0.10), NOT +2.50!
    first_fomc_ng_q90 = float(cal_run.bundles[fomc_indices[0]].calibrated_values[1, 0, -1])
    assert math.isclose(first_fomc_ng_q90, -5.0 + 0.10, abs_tol=1e-9)

    # Check 2: At second FOMC (idx 20, n_FOMC=1 < min_bucket_samples=5), NG=F's ALL_MACRO
    # STILL excludes EIA_GAS -> NG=F q90 shift is +0.05 (NOT polluted by +2.50)!
    second_fomc_ng_q90 = float(cal_run.bundles[fomc_indices[1]].calibrated_values[1, 0, -1])
    assert math.isclose(second_fomc_ng_q90, -5.0 + 0.05, abs_tol=1e-9)

    # Check 3: At probe FOMC (idx 34, after 5 FOMC shocks):
    # ZN=F proactively widens BOTH q90 UP (+3.00 -> -2.00) AND q10 DOWN (-1.50 -> -8.50),
    # while maintaining strict quantile monotonicity!
    fomc_probe_vals = cal_run.bundles[fomc_probe_idx].calibrated_values
    zn_fomc_deciles = fomc_probe_vals[0, 0, :]
    ng_fomc_deciles = fomc_probe_vals[1, 0, :]
    assert math.isclose(float(zn_fomc_deciles[-1]), -5.0 + 3.00, abs_tol=1e-9)
    assert math.isclose(float(zn_fomc_deciles[0]), -7.0 - 1.50, abs_tol=1e-9)
    assert bool(np.all(zn_fomc_deciles[1:] >= zn_fomc_deciles[:-1]))
    # NG=F negative control stays tight on FOMC (+0.05, zero EIA_GAS bleed!).
    assert math.isclose(float(ng_fomc_deciles[-1]), -5.0 + 0.05, abs_tol=1e-9)

    # Check 4: At calm probe (idx 32), ZN=F is NOT widened by FOMC (+0.10 only)!
    calm_probe_zn = cal_run.bundles[calm_probe_idx].calibrated_values[0, 0, :]
    assert math.isclose(float(calm_probe_zn[-1]), -5.0 + 0.10, abs_tol=1e-9)
    assert math.isclose(float(calm_probe_zn[0]), -7.0 - 0.10, abs_tol=1e-9)

    # Check 5: At EIA_GAS probe (idx 36), NG=F DOES proactively widen (+2.50 -> -2.50)!
    eia_probe_ng_q90 = float(cal_run.bundles[eia_probe_idx].calibrated_values[1, 0, -1])
    assert math.isclose(eia_probe_ng_q90, -5.0 + 2.50, abs_tol=1e-9)

    # --- Part 4: Exact hierarchical shrinkage formula w = n_b / (n_b + shrinkage_k) ---
    # Verify macro bucket shrinks toward ALL_MACRO, while EIA_OIL shrinks toward CALM.
    shrink_ecc = ECCCalibrator(alpha=0.10, min_bucket_samples=5, shrinkage_k=3.0, two_sided=False)
    st = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    s_raw = _linear_deciles(-7.0, -5.0)[np.newaxis, np.newaxis, :]

    def _step(offset_h: int, regime: str, realized_y: float) -> CalibratedBundle:
        ts = st + timedelta(hours=offset_h)
        b = _make_bundle(panel_id="shrink", origin_ts=ts, symbols=("ZN=F",), values=s_raw)
        cb = shrink_ecc.calibrate(b, horizon_regimes=(regime,))
        shrink_ecc.observe(
            SettledOutcome(
                origin_ts=ts,
                target_hour=ts,
                horizon_step=1,
                symbols=("ZN=F",),
                realized=np.array([realized_y], dtype=np.float64),
                hygiene_ok=np.array([True], dtype=bool),
                regime_bucket=regime,
            )
        )
        return cb

    # 2 CALM observations with residual +0.20 (y = -4.80)
    _step(0, "CALM", -4.80)
    _step(1, "CALM", -4.80)
    # 4 CPI observations with residual +5.00 (y = 0.00) -> enters ALL_MACRO
    for h in range(2, 6):
        _step(h, "CPI", 0.00)
    # 1 FOMC obs with residual +1.00 (y=-4.00) -> ALL_MACRO has [5,5,5,5,1], q90_macro=5.0
    _step(6, "FOMC", -4.00)
    # Next FOMC: n_b = 1 < 5, w = 1 / (1 + 3) = 0.25 -> delta_hi = 0.25 * 1.0 + 0.75 * 5.0 = 4.00!
    fomc_shrunk = _step(7, "FOMC", -4.00)
    assert math.isclose(float(fomc_shrunk.calibrated_values[0, 0, -1]), -5.0 + 4.00, abs_tol=1e-9)
    # two_sided=False MUST keep q10 unchanged (-7.0).
    assert math.isclose(float(fomc_shrunk.calibrated_values[0, 0, 0]), -7.0, abs_tol=1e-9)

    # 1 EIA_OIL observation with residual +2.20 (y = -2.80) -> MUST NOT enter ALL_MACRO!
    _step(8, "EIA_OIL", -2.80)
    # Next EIA_OIL: n_b = 1 < 5, shrinks toward CALM (+0.20), NOT ALL_MACRO (+5.00):
    # w = 1 / (1 + 3) = 0.25 -> delta_hi = 0.25 * 2.20 + 0.75 * 0.20 = 0.70!
    eia_shrunk = _step(9, "EIA_OIL", -2.80)
    assert math.isclose(float(eia_shrunk.calibrated_values[0, 0, -1]), -5.0 + 0.70, abs_tol=1e-9)

    # Verify masked outcome (hygiene_ok=False) is completely ignored by ECCCalibrator.
    b_bad = _make_bundle(
        panel_id="shrink",
        origin_ts=st + timedelta(hours=10),
        symbols=("ZN=F",),
        values=s_raw,
    )
    shrink_ecc.calibrate(b_bad, horizon_regimes=("CALM",))
    shrink_ecc.observe(
        SettledOutcome(
            origin_ts=b_bad.origin_ts,
            target_hour=b_bad.origin_ts,
            horizon_step=1,
            symbols=("ZN=F",),
            realized=np.array([999.0], dtype=np.float64),
            hygiene_ok=np.array([False], dtype=bool),
            regime_bucket="CALM",
        )
    )
    b_after_bad = _make_bundle(
        panel_id="shrink",
        origin_ts=st + timedelta(hours=11),
        symbols=("ZN=F",),
        values=s_raw,
    )
    cal_after_bad = shrink_ecc.calibrate(b_after_bad, horizon_regimes=("CALM",))
    assert math.isclose(float(cal_after_bad.calibrated_values[0, 0, -1]), -5.0 + 0.20, abs_tol=1e-9)


def test_evaluate_exact_wilson_pinball_winkler_and_regime_mixing_guard() -> None:
    """Verify exact Wilson95, Pinball(q90), Winkler80, hygiene exclusion, and RegimeMixingError."""
    calendar_empty = MacroCalendar(events=(), schema_version="1.0")

    def _run_native_eval(
        y_values: list[float],
        q10_val: float,
        q50_val: float,
        q90_val: float,
        *,
        start_utc: datetime = datetime(2026, 9, 10, 0, 0, tzinfo=UTC),
    ) -> EvaluationReport:
        n = len(y_values)
        ts_list = [start_utc + timedelta(hours=i) for i in range(n)]
        panel = _make_panel(
            panel_id="cme_metrics",
            symbols=("ZN=F",),
            timestamps=ts_list,
            log_rv_by_symbol={"ZN=F": np.array(y_values, dtype=np.float64)},
        )
        # Build piecewise-linear monotonic deciles passing through exact (q10, q50, q90).
        deciles = np.concatenate(
            [
                np.linspace(q10_val, q50_val, 5, dtype=np.float64),
                np.linspace(q50_val, q90_val, 5, dtype=np.float64)[1:],
            ]
        )
        raw_vals = deciles[np.newaxis, np.newaxis, :]
        bundles = [
            _make_bundle(
                panel_id=panel.spec.panel_id,
                origin_ts=ts,
                symbols=("ZN=F",),
                values=raw_vals,
            )
            for ts in ts_list
        ]
        run = _make_forecast_run(panel=panel, bundles=bundles, horizon=1)
        cal_run = OnlineCalibrationEngine.run(
            run,
            panel=panel,
            calendar=calendar_empty,
            calibrator=NativeCalibrator(),
        )
        return evaluate(cal_run, panel=panel, calendar=calendar_empty, horizon_step=1)

    # --- Part 1: Independent closed-form Wilson 95% CI literals (atol=1e-5) ---
    # 3 hits out of 8 (y <= q90=1.5): (0.136844, 0.694258)
    rep_3_8 = _run_native_eval([1.0] * 3 + [2.0] * 5, q10_val=0.5, q50_val=1.0, q90_val=1.5)
    m_3_8 = rep_3_8.by_regime["CALM"]
    assert isinstance(m_3_8, RegimeMetrics)
    assert m_3_8.n == 8
    assert math.isclose(m_3_8.cov_q90, 3.0 / 8.0, abs_tol=1e-12)
    assert math.isclose(m_3_8.wilson_ci_95[0], 0.136844, abs_tol=1e-5)
    assert math.isclose(m_3_8.wilson_ci_95[1], 0.694258, abs_tol=1e-5)

    # 4 hits out of 8: (0.215216, 0.784784)
    rep_4_8 = _run_native_eval([1.0] * 4 + [2.0] * 4, q10_val=0.5, q50_val=1.0, q90_val=1.5)
    m_4_8 = rep_4_8.by_regime["CALM"]
    assert m_4_8.n == 8
    assert math.isclose(m_4_8.cov_q90, 0.5, abs_tol=1e-12)
    assert math.isclose(m_4_8.wilson_ci_95[0], 0.215216, abs_tol=1e-5)
    assert math.isclose(m_4_8.wilson_ci_95[1], 0.784784, abs_tol=1e-5)

    # 45 hits out of 50: (0.786398, 0.956524)
    rep_45_50 = _run_native_eval([1.0] * 45 + [2.0] * 5, q10_val=0.5, q50_val=1.0, q90_val=1.5)
    m_45_50 = rep_45_50.by_regime["CALM"]
    assert m_45_50.n == 50
    assert math.isclose(m_45_50.cov_q90, 0.90, abs_tol=1e-12)
    assert math.isclose(m_45_50.wilson_ci_95[0], 0.786398, abs_tol=1e-5)
    assert math.isclose(m_45_50.wilson_ci_95[1], 0.956524, abs_tol=1e-5)

    # --- Part 2: Exact Pinball(q=0.90), Winkler(80%), MAE & widths ---
    # Pinball q=0.90: y=2.0, q90=1.5 -> 0.45
    rep_hi = _run_native_eval([2.0], q10_val=0.5, q50_val=1.0, q90_val=1.5)
    assert math.isclose(rep_hi.by_regime["CALM"].pinball_q90, 0.45, abs_tol=1e-6)
    # Pinball q=0.90: y=1.0, q90=1.5 -> 0.05
    rep_lo = _run_native_eval([1.0], q10_val=0.5, q50_val=1.0, q90_val=1.5)
    assert math.isclose(rep_lo.by_regime["CALM"].pinball_q90, 0.05, abs_tol=1e-6)

    # Winkler 80% ([0.5, 1.5], alpha=0.20, penalty=10x):
    # y=1.0 -> 1.0; y=2.0 -> 1.0 + 10*0.5 = 6.0; y=0.2 -> 1.0 + 10*0.3 = 4.0 => mean = 11/3.
    # MAE vs q50=1.0: (0.0 + 1.0 + 0.8) / 3 = 0.6.
    # Pinball_q90: (0.05 + 0.45 + 0.13) / 3 = 0.21.
    # Widths: q90-q50 = 0.5, q90-q10 = 1.0.
    rep_wink = _run_native_eval([1.0, 2.0, 0.2], q10_val=0.5, q50_val=1.0, q90_val=1.5)
    m_wink = rep_wink.by_regime["CALM"]
    assert math.isclose(m_wink.winkler_80, 11.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(m_wink.mae, 0.6, abs_tol=1e-6)
    assert math.isclose(m_wink.pinball_q90, 0.21, abs_tol=1e-6)
    assert math.isclose(m_wink.width_q90_q50, 0.5, abs_tol=1e-6)
    assert math.isclose(m_wink.width_q90_q10, 1.0, abs_tol=1e-6)
    # Mean pinball over 9 linear deciles [0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.375, 1.5]:
    # Bar y=1.0: sum([0.05, 0.075, 0.075, 0.05, 0.0, 0.05, 0.075, 0.075, 0.05]) = 0.50
    # Bar y=2.0: sum([0.15, 0.275, 0.375, 0.45, 0.50, 0.525, 0.525, 0.50, 0.45]) = 3.75
    # Bar y=0.2: sum([0.27, 0.34, 0.385, 0.405, 0.40, 0.37, 0.315, 0.235, 0.13]) = 2.85
    # Overall mean = (0.50 + 3.75 + 2.85) / 27 = 7.10 / 27.
    assert math.isclose(m_wink.mean_pinball, 7.10 / 27.0, abs_tol=1e-6)

    # --- Part 3: RegimeMixingError guard, ROLL_GAP & ZERO_VOLUME exclusion, negative controls ---
    ts_mix = [
        datetime(2026, 8, 31, 22, 0, tzinfo=UTC),  # PRE_CUTOFF
        datetime(2026, 8, 31, 23, 0, tzinfo=UTC),  # PRE_CUTOFF
        datetime(2026, 9, 1, 0, 0, tzinfo=UTC),  # STRICT_POST_CUTOFF (calm)
        datetime(2026, 9, 1, 1, 0, tzinfo=UTC),  # STRICT_POST_CUTOFF (FOMC, CL=F has ROLL_GAP!)
        datetime(2026, 9, 1, 2, 0, tzinfo=UTC),  # STRICT_POST_CUTOFF (FOMC, clean)
        datetime(2026, 9, 1, 3, 0, tzinfo=UTC),  # STRICT_POST_CUTOFF (calm, ZN=F ZERO_VOLUME)
    ]
    # +4% open-to-prior-close jump at idx 3 -> ROLL_GAP
    cl_mult = np.array([1.0, 1.0, 1.0, 1.04, 1.04, 1.04], dtype=np.float64)
    zn_vols = np.array([10_000.0, 10_000.0, 10_000.0, 10_000.0, 10_000.0, 0.0], dtype=np.float64)
    mix_panel = _make_panel(
        panel_id="cme_guard",
        symbols=("ZN=F", "CL=F"),
        timestamps=ts_mix,
        log_rv_by_symbol={
            "ZN=F": np.array([-5.0, -5.0, -5.0, -3.0, -3.0, -5.0], dtype=np.float64),
            "CL=F": np.array([-5.0, -5.0, -5.0, -5.0, -5.0, -5.0], dtype=np.float64),
        },
        negative_controls={"FOMC": ("CL=F",)},
        volumes_by_symbol={"ZN=F": zn_vols},
        open_mult_by_symbol={"CL=F": cl_mult},
    )
    assert bool(mix_panel.hygiene[1, 3] & HygieneFlag.ROLL_GAP)
    assert bool(mix_panel.hygiene[0, 5] & HygieneFlag.ZERO_VOLUME)

    fomc_cal = MacroCalendar(
        events=(
            MacroEvent(
                event_id="fomc_sep1_a",
                event_family="FOMC",
                scheduled_utc=ts_mix[3] + timedelta(minutes=30),
                shock_hour=ts_mix[3],
                known_before_utc=ts_mix[3] - timedelta(days=30),
                source_ref="fed",
            ),
            MacroEvent(
                event_id="fomc_sep1_b",
                event_family="FOMC",
                scheduled_utc=ts_mix[4] + timedelta(minutes=30),
                shock_hour=ts_mix[4],
                known_before_utc=ts_mix[4] - timedelta(days=30),
                source_ref="fed",
            ),
        ),
        schema_version="1.0",
    )

    raw_2a = np.broadcast_to(_linear_deciles(-6.0, -4.0), (2, 1, 9)).copy()
    all_bundles = [
        _make_bundle(
            panel_id=mix_panel.spec.panel_id,
            origin_ts=ts,
            symbols=("ZN=F", "CL=F"),
            values=raw_2a,
        )
        for ts in ts_mix
    ]
    mixed_run = _make_forecast_run(panel=mix_panel, bundles=all_bundles, horizon=1)
    mixed_cal = OnlineCalibrationEngine.run(
        mixed_run,
        panel=mix_panel,
        calendar=fomc_cal,
        calibrator=NativeCalibrator(),
    )

    # Mixed regimes MUST raise RegimeMixingError when allow_mixed_regimes=False.
    with pytest.raises(RegimeMixingError):
        evaluate(mixed_cal, panel=mix_panel, calendar=fomc_cal, horizon_step=1)

    # Explicitly allowing mixed regimes succeeds and conservatively flags PRE_CUTOFF.
    mixed_report = evaluate(
        mixed_cal,
        panel=mix_panel,
        calendar=fomc_cal,
        horizon_step=1,
        allow_mixed_regimes=True,
    )
    assert mixed_report.leakage_regime == "PRE_CUTOFF_CONTAMINATION_FLAGGED"

    # Strictly post-cutoff run (4 origins x 2 assets = 8 asset-bar pairs):
    # CL=F idx 3 has ROLL_GAP -> excluded_bars_count == 1 (ZERO_VOLUME stays valid for log_rv_gk).
    post_run = _make_forecast_run(panel=mix_panel, bundles=all_bundles[2:], horizon=1)
    post_cal = OnlineCalibrationEngine.run(
        post_run,
        panel=mix_panel,
        calendar=fomc_cal,
        calibrator=NativeCalibrator(),
    )
    post_report = evaluate(post_cal, panel=mix_panel, calendar=fomc_cal, horizon_step=1)
    assert post_report.panel_id == "cme_guard"
    assert post_report.target_kind == "log_rv_gk"
    assert post_report.forecaster_name == "fake"
    assert post_report.policy_name == "native"
    assert post_report.leakage_regime == "STRICT_POST_CUTOFF"
    assert post_report.warmup_before_utc is None
    assert post_report.horizon_step == 1
    assert post_report.excluded_bars_count == 1
    assert post_report.by_regime["CALM"].n == 4  # idx 2 & idx 5 x 2 assets
    assert post_report.by_regime["ALL_SHOCKS"].n == 3  # ZN 3, ZN 4, CL 4 (CL 3 excluded)
    assert post_report.by_regime["FOMC"].n == 3
    assert post_report.by_asset["ZN=F"].n == 4
    assert post_report.by_asset["CL=F"].n == 3
    assert post_report.by_asset["ZN=F::ALL_SHOCKS"].n == 2
    assert post_report.by_asset["CL=F::ALL_SHOCKS"].n == 1
    # Negative control summary evaluates CL=F on FOMC hours (excluding ROLL_GAP -> n=1, cov=1.0).
    assert post_report.negative_control_summary["FOMC"].n == 1
    assert post_report.negative_control_summary["FOMC"].cov_q90 == 1.0
    assert post_report.negative_control_summary["FOMC::CL=F"].n == 1

    # On ilar_gk, BOTH CL=F ROLL_GAP (idx 3) and ZN=F ZERO_VOLUME (idx 5) are excluded -> 2!
    ilar_bundles = [
        _make_bundle(
            panel_id=mix_panel.spec.panel_id,
            origin_ts=ts,
            symbols=("ZN=F", "CL=F"),
            values=raw_2a,
            target_kind="ilar_gk",
        )
        for ts in ts_mix[2:]
    ]
    ilar_run = _make_forecast_run(
        panel=mix_panel,
        bundles=ilar_bundles,
        target="ilar_gk",
        horizon=1,
    )
    ilar_cal = OnlineCalibrationEngine.run(
        ilar_run,
        panel=mix_panel,
        calendar=fomc_cal,
        calibrator=NativeCalibrator(),
    )
    ilar_report = evaluate(ilar_cal, panel=mix_panel, calendar=fomc_cal, horizon_step=1)
    assert ilar_report.target_kind == "ilar_gk"
    assert ilar_report.excluded_bars_count == 2
    assert ilar_report.by_regime["CALM"].n == 3  # ZN idx 5 excluded for ZERO_VOLUME
    assert ilar_report.by_regime["ALL_SHOCKS"].n == 3


def test_ecc_monotonicity_repair_missing_panel_bars_and_empty_run() -> None:
    """Verify monotonicity under tightening/crossing shifts, missing bars, and empty runs."""
    t0 = datetime(2026, 9, 20, 0, 0, tzinfo=UTC)
    raw = _linear_deciles(-7.0, -5.0)[np.newaxis, np.newaxis, :]  # [-7.0, -6.75, ..., -5.0]

    # Case 1: Over-covering calm tightening (delta_hi = -1.5, q90_cal = -6.5 crosses q40..q80).
    # Verify q90_cal stays exact (-6.5), q10 stays anchored, and full vector is monotonic!
    tight_ecc = ECCCalibrator(alpha=0.10, min_bucket_samples=5, shrinkage_k=3.0, two_sided=False)
    b1 = _make_bundle(panel_id="mono", origin_ts=t0, symbols=("ZN=F",), values=raw)
    tight_ecc.calibrate(b1, horizon_regimes=("CALM",))
    tight_ecc.observe(
        SettledOutcome(
            origin_ts=t0,
            target_hour=t0,
            horizon_step=1,
            symbols=("ZN=F",),
            realized=np.array([-6.5], dtype=np.float64),  # s_hi = -6.5 - (-5.0) = -1.5
            hygiene_ok=np.array([True], dtype=bool),
            regime_bucket="CALM",
        )
    )
    b2 = _make_bundle(
        panel_id="mono",
        origin_ts=t0 + timedelta(hours=1),
        symbols=("ZN=F",),
        values=raw,
    )
    cal_tight = tight_ecc.calibrate(b2, horizon_regimes=("CALM",))
    v_tight = cal_tight.calibrated_values[0, 0, :]
    assert math.isclose(float(v_tight[-1]), -6.5, abs_tol=1e-9)
    assert math.isclose(float(v_tight[0]), -7.0, abs_tol=1e-9)
    assert bool(np.all(v_tight[1:] >= v_tight[:-1]))

    # Verify CalibratedBundle delegates ForecastBundle metadata cleanly for Task 7 seal_lock.
    assert cal_tight.panel_id == "mono"
    assert cal_tight.origin_ts == b2.origin_ts
    assert cal_tight.symbols == ("ZN=F",)
    assert cal_tight.target_kind == "log_rv_gk"
    assert cal_tight.license_tag == "APACHE_2_0"
    assert cal_tight.leakage_regime == "STRICT_POST_CUTOFF"
    np.testing.assert_array_equal(cal_tight.values, cal_tight.calibrated_values)

    # Case 2: Pathological crossing where prior tightening exceeds a narrow bundle's raw width
    # (q10_cal = -6.1 - (-4.0) = -2.1 > q90_cal = -5.9 + (-1.0) = -6.9) repairs cleanly.
    cross_ecc = ECCCalibrator(alpha=0.10, min_bucket_samples=5, shrinkage_k=3.0, two_sided=True)
    b_wide = _make_bundle(
        panel_id="cross",
        origin_ts=t0,
        symbols=("ZN=F",),
        values=_linear_deciles(-10.0, -5.0)[np.newaxis, np.newaxis, :],
    )
    cross_ecc.calibrate(b_wide, horizon_regimes=("CALM",))
    cross_ecc.observe(
        SettledOutcome(
            origin_ts=t0,
            target_hour=t0,
            horizon_step=1,
            symbols=("ZN=F",),
            realized=np.array([-6.0], dtype=np.float64),  # s_hi=-1.0, s_lo=-4.0
            hygiene_ok=np.array([True], dtype=bool),
            regime_bucket="CALM",
        )
    )
    b_narrow = _make_bundle(
        panel_id="cross",
        origin_ts=t0 + timedelta(hours=1),
        symbols=("ZN=F",),
        values=_linear_deciles(-6.1, -5.9)[np.newaxis, np.newaxis, :],
    )
    cal_cross = cross_ecc.calibrate(b_narrow, horizon_regimes=("CALM",))
    v_cross = cal_cross.calibrated_values[0, 0, :]
    assert bool(np.all(np.isfinite(v_cross)))
    assert bool(np.all(v_cross[1:] >= v_cross[:-1]))

    # Case 3: Missing panel bars (beyond panel end) & empty ForecastRun -> zero crash, exact counts.
    panel = _make_panel(
        panel_id="cme_edge",
        symbols=("ZN=F", "CL=F"),
        timestamps=[t0, t0 + timedelta(hours=1)],
        log_rv_by_symbol={
            "ZN=F": np.array([-5.0, -5.0], dtype=np.float64),
            "CL=F": np.array([-5.0, -5.0], dtype=np.float64),
        },
    )
    cal_empty = MacroCalendar(events=(), schema_version="1.0")
    raw_2 = np.broadcast_to(_linear_deciles(-6.0, -4.0), (2, 2, 9)).copy()
    # Bundle at t0+1h has h=1 at t0+1h (in panel) and h=2 at t0+2h (ABSENT from panel!).
    b_edge = _make_bundle(
        panel_id="cme_edge",
        origin_ts=t0 + timedelta(hours=1),
        symbols=("ZN=F", "CL=F"),
        values=raw_2,
    )
    b_later = _make_bundle(
        panel_id="cme_edge",
        origin_ts=t0 + timedelta(hours=5),
        symbols=("ZN=F", "CL=F"),
        values=raw_2,
    )
    run_missing = _make_forecast_run(panel=panel, bundles=[b_edge, b_later], horizon=2)
    cal_missing = OnlineCalibrationEngine.run(
        run_missing,
        panel=panel,
        calendar=cal_empty,
        calibrator=ECCCalibrator(),
    )
    rep_h2 = evaluate(cal_missing, panel=panel, calendar=cal_empty, horizon_step=2)
    assert rep_h2.excluded_bars_count == 4  # both bundles x 2 assets target bars absent from panel
    assert rep_h2.by_regime["CALM"].n == 0
    assert math.isnan(rep_h2.by_regime["CALM"].cov_q90)
    assert math.isnan(rep_h2.by_regime["CALM"].wilson_ci_95[0])

    # Empty ForecastRun
    empty_run = _make_forecast_run(panel=panel, bundles=[], horizon=1)
    empty_cal = OnlineCalibrationEngine.run(
        empty_run,
        panel=panel,
        calendar=cal_empty,
        calibrator=NativeCalibrator(),
    )
    assert empty_cal.bundles == ()
    empty_rep = evaluate(empty_cal, panel=panel, calendar=cal_empty, horizon_step=1)
    assert empty_rep.excluded_bars_count == 0
    assert empty_rep.by_regime["CALM"].n == 0
    assert empty_rep.by_regime["ALL_SHOCKS"].n == 0


    # Case 4: End-to-end wiring from Module 1 -> Module 2 (run_rolling_forecasts) -> Module 3.
    e2e_ts = [t0 + timedelta(hours=i) for i in range(20)]
    e2e_panel = _make_panel(
        panel_id="cme_e2e",
        symbols=("ZN=F", "CL=F"),
        timestamps=e2e_ts,
        log_rv_by_symbol={
            "ZN=F": np.full(len(e2e_ts), -4.5, dtype=np.float64),
            "CL=F": np.full(len(e2e_ts), -5.0, dtype=np.float64),
        },
        negative_controls={"FOMC": ("CL=F",)},
    )
    e2e_spec = ExperimentCellSpec(
        panel_id="cme_e2e",
        target="log_rv_gk",
        context_len=8,
        horizon=2,
        encoder=HoDFourierEncoder(),
    )
    e2e_run = run_rolling_forecasts(
        e2e_panel,
        calendar=cal_empty,
        forecaster=FakeForecaster(constant_quantiles=_linear_deciles(-7.0, -5.5)),
        spec=e2e_spec,
        schedule=DenseContiguousGrid(start_utc=e2e_ts[8], end_utc=e2e_ts[18]),
    )
    e2e_cal = OnlineCalibrationEngine.run(
        e2e_run,
        panel=e2e_panel,
        calendar=cal_empty,
        calibrator=ECCCalibrator(),
    )
    e2e_rep_h1 = evaluate(e2e_cal, panel=e2e_panel, calendar=cal_empty, horizon_step=1)
    e2e_rep_h2 = evaluate(e2e_cal, panel=e2e_panel, calendar=cal_empty, horizon_step=2)
    assert e2e_rep_h1.by_regime["CALM"].n == 20
    assert e2e_rep_h2.by_regime["CALM"].n == 20
    # After cold start (1st bar h=1, first 2 bars h=2), ECC shifts q90 up to cover realized y.
    assert e2e_rep_h1.by_regime["CALM"].cov_q90 >= 0.85
    assert e2e_rep_h2.by_regime["CALM"].cov_q90 >= 0.80


def test_aci_exact_trajectory_and_vcpi_reactive_lag() -> None:
    """Seam S5: exact ACI 2-step trajectory, horizon isolation, and ACI/VCPI 1h lag vs ECC."""
    # --- Part 1: Protocol conformance, validation, and exact ACI 2-step alpha trajectory ---
    aci = ACICalibrator(
        alpha=0.10,
        gamma=0.05,
        window=250,
        alpha_min=0.005,
        alpha_max=0.50,
        two_sided=True,
    )
    vcpi = VCPICalibrator(
        alpha=0.10,
        ewma_lambda=0.94,
        window=250,
        min_scale=1e-4,
        two_sided=True,
    )
    assert isinstance(aci, Calibrator)
    assert isinstance(vcpi, Calibrator)
    assert aci.name == "aci"
    assert vcpi.name == "vcpi"
    assert math.isclose(aci.current_alpha("ZN=F", horizon_step=1), 0.10, abs_tol=1e-12)
    assert vcpi.current_scale("ZN=F", horizon_step=1) is None

    with pytest.raises(ValueError, match="gamma"):
        ACICalibrator(gamma=-0.01)
    with pytest.raises(ValueError, match="window"):
        ACICalibrator(window=0)
    with pytest.raises(ValueError, match="ewma_lambda"):
        VCPICalibrator(ewma_lambda=1.0)
    with pytest.raises(ValueError, match="min_scale"):
        VCPICalibrator(min_scale=0.0)

    t0 = datetime(2026, 9, 10, 0, 0, tzinfo=UTC)
    raw_1 = _linear_deciles(-7.0, -5.0)[np.newaxis, np.newaxis, :]

    # Step 1: MISS (y = -4.0 > q90_cal = -5.0) -> alpha_1 = 0.10 + 0.05*(0.10 - 1.0) = 0.0550
    b0 = _make_bundle(panel_id="aci_traj", origin_ts=t0, symbols=("ZN=F",), values=raw_1)
    cb0 = aci.calibrate(b0, horizon_regimes=("CALM",))
    assert math.isclose(float(cb0.calibrated_values[0, 0, -1]), -5.0, abs_tol=1e-12)
    aci.observe(
        SettledOutcome(
            origin_ts=t0,
            target_hour=t0,
            horizon_step=1,
            symbols=("ZN=F",),
            realized=np.array([-4.0], dtype=np.float64),
            hygiene_ok=np.array([True], dtype=bool),
            regime_bucket="CALM",
        )
    )
    assert math.isclose(aci.current_alpha("ZN=F", horizon_step=1), 0.0550, abs_tol=1e-12)
    # Lower side hit (-4.0 >= -7.0) -> lower alpha increases to 0.10 + 0.05*0.10 = 0.1050
    assert math.isclose(
        aci.current_alpha("ZN=F", horizon_step=1, side="lower"), 0.1050, abs_tol=1e-12
    )
    # h=2 state remains completely untouched at initial 0.10!
    assert math.isclose(aci.current_alpha("ZN=F", horizon_step=2), 0.10, abs_tol=1e-12)

    # Step 2: HIT (y = -4.5 <= q90_cal = -4.0) -> alpha_2 = 0.0550 + 0.05*(0.10 - 0.0) = 0.0600
    t1 = t0 + timedelta(hours=1)
    b1 = _make_bundle(panel_id="aci_traj", origin_ts=t1, symbols=("ZN=F",), values=raw_1)
    cb1 = aci.calibrate(b1, horizon_regimes=("CALM",))
    assert math.isclose(float(cb1.calibrated_values[0, 0, -1]), -4.0, abs_tol=1e-9)
    aci.observe(
        SettledOutcome(
            origin_ts=t1,
            target_hour=t1,
            horizon_step=1,
            symbols=("ZN=F",),
            realized=np.array([-4.5], dtype=np.float64),
            hygiene_ok=np.array([True], dtype=bool),
            regime_bucket="CALM",
        )
    )
    assert math.isclose(aci.current_alpha("ZN=F", horizon_step=1), 0.0600, abs_tol=1e-12)

    # Masked outcome (hygiene_ok=False) MUST leave ACI alpha and VCPI scale untouched!
    t2 = t0 + timedelta(hours=2)
    b2 = _make_bundle(panel_id="aci_traj", origin_ts=t2, symbols=("ZN=F",), values=raw_1)
    aci.calibrate(b2, horizon_regimes=("CALM",))
    aci.observe(
        SettledOutcome(
            origin_ts=t2,
            target_hour=t2,
            horizon_step=1,
            symbols=("ZN=F",),
            realized=np.array([99.0], dtype=np.float64),
            hygiene_ok=np.array([False], dtype=bool),
            regime_bucket="CALM",
        )
    )
    assert math.isclose(aci.current_alpha("ZN=F", horizon_step=1), 0.0600, abs_tol=1e-12)

    vcpi.calibrate(b2, horizon_regimes=("CALM",))
    vcpi.observe(
        SettledOutcome(
            origin_ts=t2,
            target_hour=t2,
            horizon_step=1,
            symbols=("ZN=F",),
            realized=np.array([99.0], dtype=np.float64),
            hygiene_ok=np.array([False], dtype=bool),
            regime_bucket="CALM",
        )
    )
    assert vcpi.current_scale("ZN=F", horizon_step=1) is None

    # Exact 2-step VCPI causal EWMA scale literal (ewma_lambda=0.94, q10=-7, q50=-6, q90=-5):
    # Cold-start causal raw-spread prior: sigma_0 = (q90 - q10) / (2 * 1.2815515655446004)
    #   = 1.0 / 1.2815515655446004 -> v_0 = sigma_0^2 = 0.6088745603774325
    # Step 1: y=-5.0 -> r_0 = 1.0 -> v_1 = 0.94*v_0 + 0.06*1.0 -> sigma_1 = sqrt(v_1)
    # Step 2: y=-2.0 -> r_1 = 4.0 -> v_2 = 0.94*v_1 + 0.06*16.0 -> sigma_2 = sqrt(v_2)
    z_q90 = 1.2815515655446004
    v_0 = (1.0 / z_q90) ** 2
    v_1_expected = 0.94 * v_0 + 0.06 * 1.0
    v_2_expected = 0.94 * v_1_expected + 0.06 * 16.0

    t3 = t0 + timedelta(hours=3)
    b3 = _make_bundle(panel_id="aci_traj", origin_ts=t3, symbols=("ZN=F",), values=raw_1)
    vcpi.calibrate(b3, horizon_regimes=("CALM",))
    # current_scale remains None until first valid settled observe()
    assert vcpi.current_scale("ZN=F", horizon_step=1) is None
    vcpi.observe(
        SettledOutcome(
            origin_ts=t3,
            target_hour=t3,
            horizon_step=1,
            symbols=("ZN=F",),
            realized=np.array([-5.0], dtype=np.float64),
            hygiene_ok=np.array([True], dtype=bool),
            regime_bucket="CALM",
        )
    )
    assert math.isclose(
        vcpi.current_scale("ZN=F", horizon_step=1) or 0.0,
        math.sqrt(v_1_expected),
        abs_tol=1e-12,
    )
    assert vcpi.current_scale("ZN=F", horizon_step=2) is None

    t4 = t0 + timedelta(hours=4)
    b4 = _make_bundle(panel_id="aci_traj", origin_ts=t4, symbols=("ZN=F",), values=raw_1)
    vcpi.calibrate(b4, horizon_regimes=("CALM",))
    vcpi.observe(
        SettledOutcome(
            origin_ts=t4,
            target_hour=t4,
            horizon_step=1,
            symbols=("ZN=F",),
            realized=np.array([-2.0], dtype=np.float64),
            hygiene_ok=np.array([True], dtype=bool),
            regime_bucket="CALM",
        )
    )
    assert math.isclose(
        vcpi.current_scale("ZN=F", horizon_step=1) or 0.0,
        math.sqrt(v_2_expected),
        abs_tol=1e-12,
    )

    # --- Part 2: Strict h=1 vs h=2 horizon isolation for both ACI and VCPI ---
    iso_start = datetime(2026, 9, 12, 0, 0, tzinfo=UTC)
    iso_ts = [iso_start + timedelta(hours=i) for i in range(10)]
    iso_panel = _make_panel(
        panel_id="cme_reactive_h_iso",
        symbols=("ZN=F",),
        timestamps=iso_ts,
        log_rv_by_symbol={"ZN=F": np.full(len(iso_ts), -4.0, dtype=np.float64)},
    )
    iso_vals = np.empty((1, 2, 9), dtype=np.float64)
    iso_vals[0, 0, :] = _linear_deciles(-6.0, -4.05)  # h=1: s_hi = +0.05
    iso_vals[0, 1, :] = _linear_deciles(-10.0, -8.0)  # h=2: s_hi = +4.00
    iso_bundles = [
        _make_bundle(
            panel_id=iso_panel.spec.panel_id,
            origin_ts=ts,
            symbols=("ZN=F",),
            values=iso_vals,
        )
        for ts in iso_ts[:6]
    ]
    iso_run = _make_forecast_run(panel=iso_panel, bundles=iso_bundles, horizon=2)
    empty_cal = MacroCalendar(events=(), schema_version="1.0")

    iso_vals_clean_h2 = np.empty((1, 2, 9), dtype=np.float64)
    iso_vals_clean_h2[0, 0, :] = _linear_deciles(-6.0, -4.05)  # h=1: identical to iso_vals
    iso_vals_clean_h2[0, 1, :] = _linear_deciles(-6.0, -4.05)  # h=2: no +4.00 shock
    iso_bundles_clean_h2 = [
        _make_bundle(
            panel_id=iso_panel.spec.panel_id,
            origin_ts=ts,
            symbols=("ZN=F",),
            values=iso_vals_clean_h2,
        )
        for ts in iso_ts[:6]
    ]
    iso_run_clean_h2 = _make_forecast_run(panel=iso_panel, bundles=iso_bundles_clean_h2, horizon=2)

    for policy in (
        ACICalibrator(alpha=0.10, gamma=0.05, window=250, two_sided=True),
        VCPICalibrator(alpha=0.10, ewma_lambda=0.94, window=250, two_sided=True),
    ):
        iso_cal = OnlineCalibrationEngine.run(
            iso_run, panel=iso_panel, calendar=empty_cal, calibrator=policy
        )
        iso_cal_clean_h2 = OnlineCalibrationEngine.run(
            iso_run_clean_h2, panel=iso_panel, calendar=empty_cal, calibrator=policy
        )
        # Step 1: only h=1 has settled (+0.05); h=2 is still unsettled -> unchanged at -8.0!
        assert float(iso_cal.bundles[1].calibrated_values[0, 0, -1]) > -4.05
        assert math.isclose(
            float(iso_cal.bundles[1].calibrated_values[0, 1, -1]), -8.0, abs_tol=1e-9
        )
        # Step 2: h=2 settled (+4.00) -> h=2 shifts up strongly while h=1 is bit-identical to
        # the run without h=2's +4.00 shock (proving zero cross-horizon contamination!).
        assert float(iso_cal.bundles[2].calibrated_values[0, 1, -1]) >= -4.0
        for b_shock, b_clean in zip(iso_cal.bundles, iso_cal_clean_h2.bundles, strict=True):
            np.testing.assert_array_equal(
                b_shock.calibrated_values[:, 0, :],
                b_clean.calibrated_values[:, 0, :],
            )
            assert bool(
                np.all(b_shock.calibrated_values[..., 1:] >= b_shock.calibrated_values[..., :-1])
            )

        if isinstance(policy, ACICalibrator):
            assert math.isclose(
                float(iso_cal.bundles[1].calibrated_values[0, 0, -1]), -4.0, abs_tol=1e-9
            )
            assert math.isclose(
                float(iso_cal.bundles[2].calibrated_values[0, 0, -1]), -4.0, abs_tol=1e-9
            )
            assert math.isclose(
                float(iso_cal.bundles[2].calibrated_values[0, 1, -1]), -4.0, abs_tol=1e-9
            )

    # --- Part 3: Reactive 1h lag (ACI & VCPI) vs Proactive catch (ECC) on an isolated shock ---
    # Stream structure (90 contiguous hours, horizon=1, raw q10=-7.0, q50=-6.0, q90=-5.0):
    # - Bars 0..4: 5 historical FOMC shocks (y=-2.0, s_hi=+3.0) so ECC learns FOMC shift.
    # - Bars 5..84: 80 calm hours cycling through 20 calm levels so ACI equilibrates near
    #   alpha_t ~ 0.10 and VCPI EWMA decays completely to calm sigma ~ 1.0.
    # - Bar 85 (t*): isolated planned FOMC shock (y = -2.0).
    # - Bar 86 (t* + 1h): calm bar again.
    start = datetime(2026, 9, 15, 0, 0, tzinfo=UTC)
    n_bars = 90
    timestamps = [start + timedelta(hours=i) for i in range(n_bars)]
    calm_cycle = [
        -5.40,
        -5.35,
        -5.30,
        -5.25,
        -5.20,
        -5.15,
        -5.10,
        -5.05,
        -5.00,
        -4.95,
        -4.90,
        -4.88,
        -4.85,
        -4.82,
        -4.80,
        -4.78,
        -4.75,
        -4.70,
        -4.65,
        -4.60,
    ]
    t_star_idx = 85
    shock_indices = [0, 1, 2, 3, 4, t_star_idx]

    y_series = np.empty(n_bars, dtype=np.float64)
    for i in range(n_bars):
        y_series[i] = calm_cycle[i % len(calm_cycle)]
    for idx in shock_indices:
        y_series[idx] = -2.0  # +3.0 above q90_raw=-5.0, +4.0 above q50_raw=-6.0

    lag_panel = _make_panel(
        panel_id="cme_reactive_vs_proactive",
        symbols=("ZN=F",),
        timestamps=timestamps,
        log_rv_by_symbol={"ZN=F": y_series},
    )
    lag_events = tuple(
        MacroEvent(
            event_id=f"fomc_hist_{k}",
            event_family="FOMC",
            scheduled_utc=timestamps[idx] + timedelta(minutes=30),
            shock_hour=timestamps[idx],
            known_before_utc=timestamps[idx] - timedelta(days=30),
            source_ref="fed",
        )
        for k, idx in enumerate(shock_indices)
    )
    lag_cal = MacroCalendar(events=lag_events, schema_version="1.0")
    lag_bundles = [
        _make_bundle(
            panel_id=lag_panel.spec.panel_id,
            origin_ts=ts,
            symbols=("ZN=F",),
            values=raw_1,
        )
        for ts in timestamps
    ]
    lag_run = _make_forecast_run(panel=lag_panel, bundles=lag_bundles, horizon=1)

    aci_run = OnlineCalibrationEngine.run(
        lag_run,
        panel=lag_panel,
        calendar=lag_cal,
        calibrator=ACICalibrator(alpha=0.10, gamma=0.05, window=250, two_sided=True),
    )
    vcpi_run = OnlineCalibrationEngine.run(
        lag_run,
        panel=lag_panel,
        calendar=lag_cal,
        calibrator=VCPICalibrator(alpha=0.10, ewma_lambda=0.94, window=250, two_sided=True),
    )
    ecc_run = OnlineCalibrationEngine.run(
        lag_run,
        panel=lag_panel,
        calendar=lag_cal,
        calibrator=ECCCalibrator(alpha=0.10, min_bucket_samples=5, shrinkage_k=3.0, two_sided=True),
    )

    y_shock = float(y_series[t_star_idx])  # -2.0
    aci_q90_t = float(aci_run.bundles[t_star_idx].calibrated_values[0, 0, -1])
    aci_q90_next = float(aci_run.bundles[t_star_idx + 1].calibrated_values[0, 0, -1])
    vcpi_q90_t = float(vcpi_run.bundles[t_star_idx].calibrated_values[0, 0, -1])
    vcpi_q90_next = float(vcpi_run.bundles[t_star_idx + 1].calibrated_values[0, 0, -1])
    ecc_q90_t = float(ecc_run.bundles[t_star_idx].calibrated_values[0, 0, -1])
    ecc_q90_next = float(ecc_run.bundles[t_star_idx + 1].calibrated_values[0, 0, -1])

    # Reactive ACI misses t* and widens 1 hour LATE at t* + 1h (when market is calm again!)
    assert y_shock > aci_q90_t
    assert aci_q90_next > aci_q90_t + 1.0

    # Reactive VCPI misses t* and widens 1 hour LATE at t* + 1h via EWMA residual surge!
    assert y_shock > vcpi_q90_t
    assert vcpi_q90_next > vcpi_q90_t + 0.04

    # Proactive ECC catches t* BEFORE it occurs and snaps straight back down at t* + 1h!
    assert y_shock <= ecc_q90_t
    assert math.isclose(ecc_q90_t, -2.0, abs_tol=1e-9)
    assert ecc_q90_next < ecc_q90_t - 2.0

    # Verify two_sided=False leaves q10 untouched for both ACI and VCPI
    aci_1s = ACICalibrator(alpha=0.10, gamma=0.05, two_sided=False)
    vcpi_1s = VCPICalibrator(alpha=0.10, ewma_lambda=0.94, two_sided=False)
    for pol_1s in (aci_1s, vcpi_1s):
        res_1s = OnlineCalibrationEngine.run(
            lag_run, panel=lag_panel, calendar=lag_cal, calibrator=pol_1s
        )
        assert math.isclose(
            float(res_1s.bundles[t_star_idx + 1].calibrated_values[0, 0, 0]), -7.0, abs_tol=1e-9
        )

    # Verify ACI alpha_min / alpha_max clipping bounds
    aci_clip = ACICalibrator(alpha=0.10, gamma=0.50, alpha_min=0.005, alpha_max=0.50)
    b_clip = _make_bundle(panel_id="aci_clip", origin_ts=t0, symbols=("ZN=F",), values=raw_1)
    aci_clip.calibrate(b_clip, horizon_regimes=("CALM",))
    aci_clip.observe(
        SettledOutcome(
            origin_ts=t0,
            target_hour=t0,
            horizon_step=1,
            symbols=("ZN=F",),
            realized=np.array([-1.0], dtype=np.float64),  # miss -> 0.10 - 0.45 -> clipped to 0.005
            hygiene_ok=np.array([True], dtype=bool),
            regime_bucket="CALM",
        )
    )
    assert math.isclose(aci_clip.current_alpha("ZN=F", horizon_step=1), 0.005, abs_tol=1e-12)


def test_vcpi_cold_start_median_hit_no_explosion_h1_and_h2() -> None:
    """Regression: exact median hit y_0 == q50_0 must never collapse VCPI scale on h=1 or h=2."""
    start = datetime(2026, 9, 14, 0, 0, tzinfo=UTC)
    # Bar 0 (h=1 target) & Bar 1 (h=2 target of origin 0) both hit q50=-6.0 exactly,
    # followed by +0.5 misses above q90_raw=-5.0 (y=-4.5) on subsequent bars.
    y_vals = np.array([-6.0, -6.0, -4.5, -4.5, -4.5, -4.5, -4.5, -4.5], dtype=np.float64)
    timestamps = [start + timedelta(hours=i) for i in range(len(y_vals))]
    panel = _make_panel(
        panel_id="cme_vcpi_cold_start_guard",
        symbols=("NG=F",),
        timestamps=timestamps,
        log_rv_by_symbol={"NG=F": y_vals},
    )
    empty_cal = MacroCalendar(events=(), schema_version="1.0")
    raw_spread = np.broadcast_to(_linear_deciles(-7.0, -5.0), (1, 2, 9)).copy()
    raw_zero_width = np.full((1, 2, 9), -6.0, dtype=np.float64)

    for label, raw_vals, two_sided in (
        ("two_sided_spread", raw_spread, True),
        ("one_sided_spread", raw_spread, False),
        ("degenerate_zero_width", raw_zero_width, True),
    ):
        bundles = [
            _make_bundle(
                panel_id=panel.spec.panel_id,
                origin_ts=ts,
                symbols=("NG=F",),
                values=raw_vals,
            )
            for ts in timestamps[:6]
        ]
        run = _make_forecast_run(panel=panel, bundles=bundles, horizon=2)
        cal_run = OnlineCalibrationEngine.run(
            run,
            panel=panel,
            calendar=empty_cal,
            calibrator=VCPICalibrator(
                alpha=0.10,
                ewma_lambda=0.94,
                window=250,
                min_scale=1e-4,
                two_sided=two_sided,
            ),
        )
        for step_idx, cb in enumerate(cal_run.bundles):
            for h_idx in (0, 1):
                deciles = cb.calibrated_values[0, h_idx, :]
                q10_raw = float(raw_vals[0, h_idx, 0])
                q90_raw = float(raw_vals[0, h_idx, -1])
                q10_cal = float(deciles[0])
                q90_cal = float(deciles[-1])
                assert bool(np.all(np.isfinite(deciles))), f"{label} step={step_idx} h={h_idx + 1}"
                assert bool(np.all(deciles[1:] >= deciles[:-1])), (
                    f"{label} step={step_idx} h={h_idx + 1} violated monotonicity"
                )
                assert abs(q90_cal - q90_raw) < 5.0, (
                    f"{label} step={step_idx} h={h_idx + 1} q90 exploded: "
                    f"raw={q90_raw}, cal={q90_cal}"
                )
                assert abs(q10_cal - q10_raw) < 5.0, (
                    f"{label} step={step_idx} h={h_idx + 1} q10 exploded: "
                    f"raw={q10_raw}, cal={q10_cal}"
                )


def test_ecc_other_macro_folding_all_macro_guard_and_per_family_eval() -> None:
    """Items 2: PCE/ECB fold into shared OTHER_MACRO, EIA stays excluded, ALL_MACRO rejected."""
    # Timeline (20 hourly bars, all strictly post-cutoff):
    # - Bars 0..2: 3 PCE shocks (+2.00 above q90=-5.0 -> y=-3.00)
    # - Bars 3..4: 2 ECB shocks (+2.00 -> y=-3.00)  => OTHER_MACRO now has 5 samples (min_bucket=5)
    # - Bars 5..9: 5 FOMC shocks (+5.00 -> y=0.00)  => ALL_MACRO has [2,2,2,2,2,5,5,5,5,5] (q90=5.0)
    # - Bars 10..12: 3 EIA_OIL & 2 EIA_GAS shocks (+9.00 -> y=+4.00) => MUST NOT enter OTHER/ALL
    # - Bar 14: PCE probe -> OTHER_MACRO has n=5 >= 5, so shift is EXACT +2.00 (NOT shrunk to 5.0!)
    # - Bar 15: ECB probe -> shares OTHER_MACRO -> shift is EXACT +2.00!
    # - Bar 16: unseen NFP probe -> shrinks to ALL_MACRO (+5.00, NOT EIA's +9.00!)
    start = datetime(2026, 9, 21, 0, 0, tzinfo=UTC)
    n_bars = 18
    timestamps = [start + timedelta(hours=i) for i in range(n_bars)]

    pce_indices = (0, 1, 2, 14)
    ecb_indices = (3, 4, 15)
    fomc_indices = (5, 6, 7, 8, 9)
    eia_oil_indices = (10, 11)
    eia_gas_indices = (12, 13)
    nfp_probe_idx = 16

    y_vals = np.full(n_bars, -5.0, dtype=np.float64)
    for idx in (*pce_indices, *ecb_indices):
        y_vals[idx] = -3.0  # +2.00 residual
    for idx in fomc_indices:
        y_vals[idx] = 0.0  # +5.00 residual
    for idx in (*eia_oil_indices, *eia_gas_indices):
        y_vals[idx] = 4.0  # +9.00 residual (energy negative-control exclusion check)
    y_vals[nfp_probe_idx] = -2.0

    panel = _make_panel(
        panel_id="cme_other_macro_fold",
        symbols=("ZN=F",),
        timestamps=timestamps,
        log_rv_by_symbol={"ZN=F": y_vals},
    )

    events: list[MacroEvent] = []
    for fam, indices in (
        ("PCE", pce_indices),
        ("ECB", ecb_indices),
        ("FOMC", fomc_indices),
        ("EIA_OIL", eia_oil_indices),
        ("EIA_GAS", eia_gas_indices),
        ("NFP", (nfp_probe_idx,)),
    ):
        for k, idx in enumerate(indices):
            ts = timestamps[idx]
            events.append(
                MacroEvent(
                    event_id=f"{fam.lower()}_{k}",
                    event_family=fam,
                    scheduled_utc=ts + timedelta(minutes=30),
                    shock_hour=ts,
                    known_before_utc=ts - timedelta(days=30),
                    source_ref="test_cal",
                )
            )
    calendar = MacroCalendar(events=tuple(events), schema_version="1.0")

    raw_vals = _linear_deciles(-7.0, -5.0)[np.newaxis, np.newaxis, :]
    bundles = [
        _make_bundle(
            panel_id=panel.spec.panel_id,
            origin_ts=ts,
            symbols=("ZN=F",),
            values=raw_vals,
        )
        for ts in timestamps
    ]
    run = _make_forecast_run(panel=panel, bundles=bundles, horizon=1)
    cal_run = OnlineCalibrationEngine.run(
        run,
        panel=panel,
        calendar=calendar,
        calibrator=ECCCalibrator(alpha=0.10, min_bucket_samples=5, shrinkage_k=3.0, two_sided=True),
    )

    # PCE and ECB folded into shared OTHER_MACRO (n=5 >= min_bucket_samples) -> exact +2.00 shift
    assert math.isclose(float(cal_run.bundles[14].calibrated_values[0, 0, -1]), -3.0, abs_tol=1e-9)
    assert math.isclose(float(cal_run.bundles[15].calibrated_values[0, 0, -1]), -3.0, abs_tol=1e-9)
    # Unseen NFP uses ALL_MACRO (+5.00), completely unaffected by EIA_OIL/EIA_GAS (+9.00)!
    assert math.isclose(
        float(cal_run.bundles[nfp_probe_idx].calibrated_values[0, 0, -1]),
        0.0,
        abs_tol=1e-9,
    )

    # Verify PCE/ECB alone ALSO feed ALL_MACRO for an unseen macro family (before any FOMC)
    ecc_direct = ECCCalibrator(alpha=0.10, min_bucket_samples=5, shrinkage_k=3.0, two_sided=False)
    for step_i, fam in enumerate(("PCE", "ECB")):
        ts = start + timedelta(hours=step_i)
        b = _make_bundle(panel_id="direct_fold", origin_ts=ts, symbols=("ZN=F",), values=raw_vals)
        ecc_direct.calibrate(b, horizon_regimes=(fam,))
        ecc_direct.observe(
            SettledOutcome(
                origin_ts=ts,
                target_hour=ts,
                horizon_step=1,
                symbols=("ZN=F",),
                realized=np.array([-3.0], dtype=np.float64),  # +2.00 residual
                hygiene_ok=np.array([True], dtype=bool),
                regime_bucket=fam,
            )
        )
    ts_nfp = start + timedelta(hours=2)
    b_nfp = _make_bundle(
        panel_id="direct_fold", origin_ts=ts_nfp, symbols=("ZN=F",), values=raw_vals
    )
    cal_nfp = ecc_direct.calibrate(b_nfp, horizon_regimes=("NFP",))
    # Unseen NFP shrinks toward ALL_MACRO containing PCE + ECB (+2.00 -> -3.00)
    assert math.isclose(float(cal_nfp.calibrated_values[0, 0, -1]), -3.0, abs_tol=1e-9)

    # Direct observe() with reserved regime_bucket="ALL_MACRO" MUST raise ValueError
    with pytest.raises(ValueError, match="ALL_MACRO"):
        ecc_direct.observe(
            SettledOutcome(
                origin_ts=ts_nfp,
                target_hour=ts_nfp,
                horizon_step=1,
                symbols=("ZN=F",),
                realized=np.array([-1.0], dtype=np.float64),
                hygiene_ok=np.array([True], dtype=bool),
                regime_bucket="ALL_MACRO",
            )
        )

    # evaluate().by_regime MUST still report PCE and ECB individually!
    report = evaluate(cal_run, panel=panel, calendar=calendar, horizon_step=1)
    assert "PCE" in report.by_regime
    assert "ECB" in report.by_regime
    assert report.by_regime["PCE"].n == len(pce_indices)
    assert report.by_regime["ECB"].n == len(ecb_indices)
    assert report.by_regime["EIA_OIL"].n == len(eia_oil_indices)
    assert report.by_regime["EIA_GAS"].n == len(eia_gas_indices)


def test_calibrators_atomic_pending_updates_and_zero_warmup_guard() -> None:
    """Items 5 & 6: atomic _pending on exceptions across ECC/ACI/VCPI & zero-warmup guard."""
    t0 = datetime(2026, 9, 25, 0, 0, tzinfo=UTC)
    raw_2h = np.broadcast_to(_linear_deciles(-7.0, -5.0), (1, 2, 9)).copy()
    b_2h = _make_bundle(panel_id="atomic", origin_ts=t0, symbols=("ZN=F",), values=raw_2h)

    for cal in (
        ECCCalibrator(alpha=0.10, two_sided=True),
        ACICalibrator(alpha=0.10, gamma=0.05, two_sided=True),
        VCPICalibrator(alpha=0.10, ewma_lambda=0.94, two_sided=True),
    ):
        # 1. Failed calibrate() on horizon 2 must NOT leak horizon 1 into _pending
        with pytest.raises(ValueError, match="horizon_regimes"):
            cal.calibrate(b_2h, horizon_regimes=("CALM", ""))
        with pytest.raises(KeyError):
            cal.observe(
                SettledOutcome(
                    origin_ts=t0,
                    target_hour=t0,
                    horizon_step=1,
                    symbols=("ZN=F",),
                    realized=np.array([-4.0], dtype=np.float64),
                    hygiene_ok=np.array([True], dtype=bool),
                    regime_bucket="CALM",
                )
            )

        # 2. Failed observe() with mismatched symbols must NOT drop pending or corrupt state
        cal.calibrate(b_2h, horizon_regimes=("CALM", "CALM"))
        with pytest.raises(ValueError, match="symbols"):
            cal.observe(
                SettledOutcome(
                    origin_ts=t0,
                    target_hour=t0,
                    horizon_step=1,
                    symbols=("CL=F",),  # mismatched symbol!
                    realized=np.array([-1.0], dtype=np.float64),
                    hygiene_ok=np.array([True], dtype=bool),
                    regime_bucket="CALM",
                )
            )
        # Subsequent valid observe() for the exact same pending entry MUST still succeed!
        cal.observe(
            SettledOutcome(
                origin_ts=t0,
                target_hour=t0,
                horizon_step=1,
                symbols=("ZN=F",),
                realized=np.array([-4.0], dtype=np.float64),  # +1.0 upper residual
                hygiene_ok=np.array([True], dtype=bool),
                regime_bucket="CALM",
            )
        )
        # Verify the valid observation took effect on the next calibration
        b_next = _make_bundle(
            panel_id="atomic",
            origin_ts=t0 + timedelta(hours=1),
            symbols=("ZN=F",),
            values=raw_2h,
        )
        cb_next = cal.calibrate(b_next, horizon_regimes=("CALM", "CALM"))
        assert float(cb_next.calibrated_values[0, 0, -1]) > -5.0

    # 3. Zero-warmup guard: passing warmup_before_utc with zero bundles < cutoff yields
    #    warmup_used=False and CalibratedRun.warmup_before_utc=None!
    post_ts = [datetime(2026, 9, 2, h, 0, tzinfo=UTC) for h in range(5)]
    post_panel = _make_panel(
        panel_id="cme_zero_warmup",
        symbols=("ZN=F",),
        timestamps=post_ts,
        log_rv_by_symbol={"ZN=F": np.full(len(post_ts), -5.0, dtype=np.float64)},
    )
    empty_cal = MacroCalendar(events=(), schema_version="1.0")
    raw_1h = _linear_deciles(-7.0, -5.0)[np.newaxis, np.newaxis, :]
    post_bundles = [
        _make_bundle(
            panel_id=post_panel.spec.panel_id,
            origin_ts=ts,
            symbols=("ZN=F",),
            values=raw_1h,
        )
        for ts in post_ts
    ]
    post_run = _make_forecast_run(panel=post_panel, bundles=post_bundles, horizon=1)
    cold_run = OnlineCalibrationEngine.run(
        post_run,
        panel=post_panel,
        calendar=empty_cal,
        calibrator=ECCCalibrator(name="ecc_warmed"),
        warmup_before_utc=TIMESFM3_CUTOFF_UTC,
    )
    assert cold_run.warmup_before_utc is None
    assert len(cold_run.bundles) == len(post_ts)
    assert all(cb.warmup_used is False for cb in cold_run.bundles)
    cold_rep = evaluate(cold_run, panel=post_panel, calendar=empty_cal, horizon_step=1)
    assert cold_rep.warmup_before_utc is None



