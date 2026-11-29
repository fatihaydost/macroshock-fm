"""Tests for publication reporting, regime-quarantine guards, figures, and matrix/report CLI."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import macroshock
from macroshock.calibration import EvaluationReport, RegimeMetrics
from macroshock.cli import main as cli_main
from macroshock.cli import save_panel_cache
from macroshock.market_panel import (
    CME_PANEL_SPEC,
    CRYPTO_PANEL_SPEC,
    TIMESFM3_CUTOFF_UTC,
    InMemoryFeed,
    LeakageRegime,
    MacroEvent,
    PanelDataset,
    PanelSpec,
    TargetKind,
    build_panel,
)
from macroshock.reporting import (
    EXPECTED_FIGURE_FILENAMES,
    generate_figures,
    load_reports_json,
    render_markdown_tables,
    save_reports_json,
    select_binary_vs_ramp_entries,
    select_calibration_tradeoff_entries,
    select_context_scaling_series,
    select_negative_control_entries,
)

PNG_MAGIC: bytes = b"\x89PNG\r\n\x1a\n"


def _metrics(
    *,
    n: int,
    cov_q90: float,
    ci_lo: float,
    ci_hi: float,
    pinball_q90: float,
    winkler_80: float = 1.45,
    mae: float = 0.55,
    mean_pinball: float = 0.24,
    width_q90_q50: float = 1.10,
    width_q90_q10: float = 2.20,
) -> RegimeMetrics:
    return RegimeMetrics(
        n=n,
        mae=mae,
        pinball_q90=pinball_q90,
        mean_pinball=mean_pinball,
        winkler_80=winkler_80,
        cov_q90=cov_q90,
        wilson_ci_95=(ci_lo, ci_hi),
        width_q90_q50=width_q90_q50,
        width_q90_q10=width_q90_q10,
    )


def _empty_metrics() -> RegimeMetrics:
    return RegimeMetrics(
        n=0,
        mae=math.nan,
        pinball_q90=math.nan,
        mean_pinball=math.nan,
        winkler_80=math.nan,
        cov_q90=math.nan,
        wilson_ci_95=(math.nan, math.nan),
        width_q90_q50=math.nan,
        width_q90_q10=math.nan,
    )


def _make_report(
    *,
    panel_id: str = "cme_23x5",
    target_kind: TargetKind = "log_rv_gk",
    forecaster_name: str = "timesfm3_t3_mv_binary",
    policy_name: str = "native",
    leakage_regime: LeakageRegime = "STRICT_POST_CUTOFF",
    warmup_before_utc: datetime | None = None,
    horizon_step: int = 1,
    excluded_bars_count: int = 2,
    calm_cov: float = 0.90,
    calm_ci: tuple[float, float] = (0.786398, 0.956524),
    calm_pb: float = 0.14,
    calm_width_90_10: float = 2.10,
    shock_cov: float = 0.75,
    shock_ci: tuple[float, float] = (0.58, 0.87),
    shock_pb: float = 0.24,
    fomc_cov: float = 0.75,
    fomc_ci: tuple[float, float] = (0.40, 0.93),
    include_neg_controls: bool = True,
    include_empty_family: bool = False,
) -> EvaluationReport:
    by_regime: dict[str, RegimeMetrics] = {
        "CALM": _metrics(
            n=50,
            cov_q90=calm_cov,
            ci_lo=calm_ci[0],
            ci_hi=calm_ci[1],
            pinball_q90=calm_pb,
            winkler_80=1.20,
            mae=0.42,
            width_q90_q50=1.05,
            width_q90_q10=calm_width_90_10,
        ),
        "ALL_SHOCKS": _metrics(
            n=32,
            cov_q90=shock_cov,
            ci_lo=shock_ci[0],
            ci_hi=shock_ci[1],
            pinball_q90=shock_pb,
            winkler_80=1.85,
            mae=0.68,
            width_q90_q50=1.42,
            width_q90_q10=2.65,
        ),
        "FOMC": _metrics(
            n=8,
            cov_q90=fomc_cov,
            ci_lo=fomc_ci[0],
            ci_hi=fomc_ci[1],
            pinball_q90=shock_pb + 0.02,
            winkler_80=1.95,
            mae=0.71,
            width_q90_q50=1.48,
            width_q90_q10=2.70,
        ),
        "CPI": _metrics(
            n=8,
            cov_q90=0.875,
            ci_lo=0.529,
            ci_hi=0.978,
            pinball_q90=shock_pb - 0.02,
            winkler_80=1.70,
            mae=0.61,
            width_q90_q50=1.35,
            width_q90_q10=2.50,
        ),
        "EIA_GAS": _metrics(
            n=8,
            cov_q90=0.875,
            ci_lo=0.529,
            ci_hi=0.978,
            pinball_q90=0.21,
            winkler_80=1.55,
            mae=0.58,
            width_q90_q50=1.25,
            width_q90_q10=2.40,
        ),
    }
    if include_empty_family:
        by_regime["NFP"] = _empty_metrics()

    by_asset: dict[str, RegimeMetrics] = {
        "ES=F": _metrics(
            n=20,
            cov_q90=shock_cov,
            ci_lo=0.53,
            ci_hi=0.89,
            pinball_q90=shock_pb,
            width_q90_q50=1.35,
        ),
        "ES=F::ALL_SHOCKS": _metrics(
            n=8,
            cov_q90=shock_cov,
            ci_lo=0.41,
            ci_hi=0.93,
            pinball_q90=shock_pb,
            width_q90_q50=1.45,
        ),
        "ES=F::CALM": _metrics(
            n=12,
            cov_q90=calm_cov,
            ci_lo=0.65,
            ci_hi=0.98,
            pinball_q90=calm_pb,
            width_q90_q50=1.02,
        ),
        "CL=F::ALL_SHOCKS": _metrics(
            n=8,
            cov_q90=0.875,
            ci_lo=0.53,
            ci_hi=0.98,
            pinball_q90=0.16,
            width_q90_q50=1.08,
        ),
        "NG=F::ALL_SHOCKS": _metrics(
            n=8,
            cov_q90=0.875,
            ci_lo=0.53,
            ci_hi=0.98,
            pinball_q90=0.19,
            width_q90_q50=1.18,
        ),
    }

    neg_controls: dict[str, RegimeMetrics] = {}
    if include_neg_controls:
        neg_controls = {
            "FOMC": _metrics(
                n=6,
                cov_q90=0.8333,
                ci_lo=0.436,
                ci_hi=0.970,
                pinball_q90=0.15,
                width_q90_q50=1.06,
                width_q90_q10=2.05,
            ),
            "FOMC::CL=F": _metrics(
                n=3,
                cov_q90=1.0,
                ci_lo=0.438,
                ci_hi=1.0,
                pinball_q90=0.14,
                width_q90_q50=1.04,
                width_q90_q10=2.00,
            ),
            "FOMC::NG=F": _metrics(
                n=3,
                cov_q90=0.6667,
                ci_lo=0.208,
                ci_hi=0.939,
                pinball_q90=0.17,
                width_q90_q50=1.09,
                width_q90_q10=2.12,
            ),
        }

    return EvaluationReport(
        panel_id=panel_id,
        target_kind=target_kind,
        forecaster_name=forecaster_name,
        policy_name=policy_name,
        leakage_regime=leakage_regime,
        warmup_before_utc=warmup_before_utc,
        horizon_step=horizon_step,
        excluded_bars_count=excluded_bars_count,
        by_regime=by_regime,
        by_asset=by_asset,
        negative_control_summary=neg_controls,
    )


def _ohlcv_from_log_rv(timestamps: list[datetime], log_rv_series: np.ndarray) -> pd.DataFrame:
    n = len(timestamps)
    d = np.sqrt(0.5 * np.exp(log_rv_series))
    base = np.full(n, 100.0, dtype=np.float64)
    index = pd.DatetimeIndex(timestamps, tz=UTC).as_unit("s")
    return pd.DataFrame(
        {
            "open": base,
            "high": base * np.exp(d),
            "low": base * np.exp(-d),
            "close": base,
            "volume": np.full(n, 10_000.0, dtype=np.float64),
        },
        index=index,
    )


def _make_panel(
    spec: PanelSpec,
    timestamps: list[datetime],
    log_rv_by_symbol: dict[str, np.ndarray],
) -> PanelDataset:
    frames = {sym: _ohlcv_from_log_rv(timestamps, log_rv_by_symbol[sym]) for sym in spec.symbols}
    return build_panel(
        spec,
        feed=InMemoryFeed(frames),
        start_utc=timestamps[0],
        end_utc=timestamps[-1] + timedelta(hours=1),
    )


def test_render_markdown_tables_never_pools_pre_and_post_cutoff(tmp_path: Path) -> None:
    """Verifies strict regime separation, Wilson CI brackets, ECC labels, and JSON round-trip."""
    assert hasattr(macroshock, "reporting")

    reports: dict[str, EvaluationReport] = {
        "post_t3_ctx2048_ecc_pure": _make_report(
            forecaster_name="timesfm3_t3_mv_binary",
            policy_name="ecc_pure",
            leakage_regime="STRICT_POST_CUTOFF",
            warmup_before_utc=None,
            calm_cov=0.90,
            calm_ci=(0.786398, 0.956524),
            shock_cov=0.875,
            shock_ci=(0.719, 0.950),
            include_empty_family=True,
        ),
        "post_t3_ctx2048_ecc_warmed": _make_report(
            forecaster_name="timesfm3_t3_mv_binary",
            policy_name="ecc_warmed",
            leakage_regime="STRICT_POST_CUTOFF",
            warmup_before_utc=TIMESFM3_CUTOFF_UTC,
            calm_cov=0.90,
            calm_ci=(0.786398, 0.956524),
            shock_cov=0.90625,
            shock_ci=(0.758, 0.968),
        ),
        "pre_t3_ctx2048_native": _make_report(
            forecaster_name="timesfm3_t3_mv_binary",
            policy_name="native",
            leakage_regime="PRE_CUTOFF_CONTAMINATION_FLAGGED",
            warmup_before_utc=None,
            shock_cov=0.375,
            shock_ci=(0.136844, 0.694258),
        ),
        "live_dec4_nfp_h2": _make_report(
            forecaster_name="timesfm3_t3_mv_binary",
            policy_name="ecc_pure",
            leakage_regime="LIVE_PREREGISTERED",
            warmup_before_utc=None,
            horizon_step=2,
        ),
    }

    md = render_markdown_tables(reports)

    post_hdr = "## Strict Post-Cutoff (>= 2026-09-01 UTC)"
    pre_hdr = "## Pre-Cutoff Contamination-Flagged (< 2026-09-01 UTC)"
    live_hdr = "## Live Preregistered"

    assert post_hdr in md
    assert pre_hdr in md
    assert live_hdr in md

    pos_post = md.index(post_hdr)
    pos_pre = md.index(pre_hdr)
    pos_live = md.index(live_hdr)
    assert pos_post < pos_pre < pos_live

    post_section = md[pos_post:pos_pre]
    pre_section = md[pos_pre:pos_live]
    live_section = md[pos_live:]

    # Hard ADR-0003 anti-pooling check: keys strictly confined to their own regime section
    assert "post_t3_ctx2048_ecc_pure" in post_section
    assert "post_t3_ctx2048_ecc_warmed" in post_section
    assert "pre_t3_ctx2048_native" not in post_section
    assert "live_dec4_nfp_h2" not in post_section

    assert "pre_t3_ctx2048_native" in pre_section
    assert "post_t3_ctx2048_ecc_pure" not in pre_section
    assert "live_dec4_nfp_h2" not in pre_section

    assert "live_dec4_nfp_h2" in live_section
    assert "pre_t3_ctx2048_native" not in live_section

    # ECC-Pure vs ECC-Warmed sensitivity labels preserved explicitly
    assert "ECC-Pure" in post_section
    assert "ECC-Warmed (pre-cutoff warmup sensitivity)" in post_section

    # Exact Wilson 95% CI bracket formatting & required metric columns
    assert "[78.6%, 95.7%]" in post_section
    assert "[13.7%, 69.4%]" in pre_section
    for col_token in (
        "Cov90 (%)",
        "Wilson 95% CI",
        "Pinball(q90)",
        "Mean Pinball",
        "Winkler 80%",
        "MAE",
        "W(q90-q50)",
        "W(q90-q10)",
    ):
        assert col_token in post_section
    assert "| Pinball(q90) | Mean Pinball |" in post_section
    assert "| 0.2400 |" in post_section

    # Event family and negative-control splits present
    for split_token in ("FOMC", "CPI", "EIA_GAS", "FOMC::CL=F", "FOMC::NG=F"):
        assert split_token in post_section

    # JSON round-trip preserves exact fields + NaN metrics without writing non-standard NaN tokens
    json_path = tmp_path / "reports.json"
    written = save_reports_json(reports, json_path)
    assert written == json_path
    raw_text = json_path.read_text(encoding="utf-8")
    assert "NaN" not in raw_text
    assert "Infinity" not in raw_text

    loaded = load_reports_json(json_path)
    assert set(loaded.keys()) == set(reports.keys())
    for key, orig in reports.items():
        got = loaded[key]
        assert got.panel_id == orig.panel_id
        assert got.target_kind == orig.target_kind
        assert got.forecaster_name == orig.forecaster_name
        assert got.policy_name == orig.policy_name
        assert got.leakage_regime == orig.leakage_regime
        assert got.warmup_before_utc == orig.warmup_before_utc
        assert got.horizon_step == orig.horizon_step
        assert got.excluded_bars_count == orig.excluded_bars_count
        assert got.by_regime["CALM"] == orig.by_regime["CALM"]
        assert got.by_regime["ALL_SHOCKS"] == orig.by_regime["ALL_SHOCKS"]
        assert got.negative_control_summary == orig.negative_control_summary

    assert math.isnan(loaded["post_t3_ctx2048_ecc_pure"].by_regime["NFP"].cov_q90)
    assert loaded["post_t3_ctx2048_ecc_pure"].by_regime["NFP"].n == 0


def test_generate_figures_creates_nonempty_pngs(tmp_path: Path) -> None:
    """Renders all 4 headless Agg publication figures with strict regime separation."""
    reports: dict[str, EvaluationReport] = {
        "core__post__cme_23x5__log_rv_gk__timesfm3_t3_mv_binary__ctx512__native__h1": _make_report(
            forecaster_name="timesfm3_t3_mv_binary",
            policy_name="native",
            shock_pb=0.554,
            shock_cov=0.546,
            shock_ci=(0.41, 0.68),
        ),
        "core__post__cme_23x5__log_rv_gk__timesfm3_t3_mv_binary__ctx2048__native__h1": _make_report(
            forecaster_name="timesfm3_t3_mv_binary",
            policy_name="native",
            shock_pb=0.330,
            shock_cov=0.690,
            shock_ci=(0.55, 0.80),
        ),
        "core__post__cme_23x5__log_rv_gk__timesfm3_t3_mv_binary__ctx8192__native__h1": _make_report(
            forecaster_name="timesfm3_t3_mv_binary",
            policy_name="native",
            shock_pb=0.258,
            shock_cov=0.755,
            shock_ci=(0.62, 0.86),
        ),
        "core__post__cme_23x5__log_rv_gk__timesfm3_t3_mv_binary__ctx2048__ecc_pure__h1": (
            _make_report(
                forecaster_name="timesfm3_t3_mv_binary",
                policy_name="ecc_pure",
                shock_pb=0.310,
                shock_cov=0.880,
                shock_ci=(0.74, 0.95),
            )
        ),
        "core__post__cme_23x5__log_rv_gk__timesfm3_t3_mv_binary__ctx8192__ecc_pure__h1": (
            _make_report(
                forecaster_name="timesfm3_t3_mv_binary",
                policy_name="ecc_pure",
                shock_pb=0.240,
                shock_cov=0.905,
                shock_ci=(0.78, 0.96),
            )
        ),
        "core__post__cme_23x5__log_rv_gk__timesfm3_t2_mv_hod__ctx2048__native__h1": _make_report(
            forecaster_name="timesfm3_t2_mv_hod",
            policy_name="native",
            shock_pb=0.601,
            shock_cov=0.468,
            shock_ci=(0.34, 0.60),
        ),
        "core__post__cme_23x5__log_rv_gk__timesfm3_t4_mv_ramp__ctx2048__native__h1": _make_report(
            forecaster_name="timesfm3_t4_mv_ramp",
            policy_name="native",
            shock_pb=0.462,
            shock_cov=0.532,
            shock_ci=(0.40, 0.66),
        ),
        "dense__post__cme_23x5__log_rv_gk__timesfm3_t3_mv_binary__ctx2048__aci__h1": _make_report(
            forecaster_name="timesfm3_t3_mv_binary",
            policy_name="aci",
            calm_width_90_10=2.35,
            shock_cov=0.74,
        ),
        "dense__post__cme_23x5__log_rv_gk__timesfm3_t3_mv_binary__ctx2048__vcpi__h1": _make_report(
            forecaster_name="timesfm3_t3_mv_binary",
            policy_name="vcpi",
            calm_width_90_10=2.28,
            shock_cov=0.78,
        ),
        "dense__post__cme_23x5__log_rv_gk__timesfm3_t3_mv_binary__ctx2048__ecc_pure__h1": (
            _make_report(
                forecaster_name="timesfm3_t3_mv_binary",
                policy_name="ecc_pure",
                warmup_before_utc=None,
                calm_width_90_10=2.05,
                shock_cov=0.89,
            )
        ),
        "dense__post__cme_23x5__log_rv_gk__timesfm3_t3_mv_binary__ctx2048__ecc_warmed__h1": (
            _make_report(
                forecaster_name="timesfm3_t3_mv_binary",
                policy_name="ecc_warmed",
                warmup_before_utc=TIMESFM3_CUTOFF_UTC,
                calm_width_90_10=2.02,
                shock_cov=0.91,
            )
        ),
        "core__pre__crypto_24x7__log_rv_gk__single_no_neg_ctrl": _make_report(
            panel_id="crypto_24x7",
            forecaster_name="timesfm3_t3_mv_binary",
            policy_name="native",
            leakage_regime="PRE_CUTOFF_CONTAMINATION_FLAGGED",
            shock_pb=0.290,
            shock_cov=0.720,
            include_neg_controls=False,
        ),
    }

    full_dir = tmp_path / "full_figs"
    paths = generate_figures(reports, output_dir=full_dir, dpi=40)
    assert [p.name for p in paths] == list(EXPECTED_FIGURE_FILENAMES)
    for path in paths:
        assert path.exists()
        raw = path.read_bytes()
        assert len(raw) > 1000
        assert raw[:8] == PNG_MAGIC


def test_cli_run_matrix_dry_run_and_offline_fake_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verifies run-matrix --dry-run, ImportError handling, and offline run-matrix -> report."""
    # 1. Dry-run prints full benchmark matrix plan without touching disk
    dry_out = tmp_path / "dry_reports"
    rc_dry = cli_main(
        [
            "run-matrix",
            "--suite",
            "all",
            "--include-pre-cutoff",
            "--output-dir",
            str(dry_out),
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    dry_stdout = capsys.readouterr().out
    assert "[DRY-RUN]" in dry_stdout
    assert "max_ffill_bars=168" in dry_stdout
    assert "ctx512" in dry_stdout
    assert "ctx2048" in dry_stdout
    assert "ctx4096" in dry_stdout
    assert "ctx8192" in dry_stdout
    assert "ctx15360" in dry_stdout
    assert "truncate_and_record" in dry_stdout
    assert "ilar_gk" in dry_stdout
    assert "log_rv_parkinson" in dry_stdout
    assert "full_12" in dry_stdout
    assert "crypto_24x7" in dry_stdout
    assert "ecc_warmed" in dry_stdout
    assert "quantile_reg_dense" in dry_stdout
    assert not dry_out.exists()

    # Targeted dense quantile_reg dry-run succeeds cleanly (Item 10)
    rc_qr_dense = cli_main(
        [
            "run-matrix",
            "--suite",
            "dense",
            "--forecasters",
            "quantile_reg",
            "--dry-run",
        ]
    )
    assert rc_qr_dense == 0
    qr_dense_stdout = capsys.readouterr().out
    assert "quantile_reg_dense" in qr_dense_stdout
    assert "Total planned cells: 1" in qr_dense_stdout

    # All <= 8192 cells must be scheduled strictly before any ctx15360 max-context probe
    cell_lines = [line for line in dry_stdout.splitlines() if "cell[" in line]
    idx_15360 = [i for i, ln in enumerate(cell_lines) if "ctx15360" in ln]
    idx_non_15360 = [i for i, ln in enumerate(cell_lines) if "ctx15360" not in ln]
    assert idx_15360 and idx_non_15360
    assert max(idx_non_15360) < min(idx_15360)

    # 2. ImportError in CLI exits cleanly with exit code 1 and concise stderr message
    def _failing_factory(_key: str) -> object:
        raise ImportError("optional timesfm extra missing")

    # Compact synthetic cached CME + Crypto panels spanning 2026-08-31 .. 2026-09-02T16Z (64h)
    start = datetime(2026, 8, 31, 0, 0, tzinfo=UTC)
    n_hours = 64
    timestamps = [start + timedelta(hours=i) for i in range(n_hours)]

    pre_fomc = MacroEvent(
        event_id="2026-08-31_FOMC",
        event_family="FOMC",
        scheduled_utc=datetime(2026, 8, 31, 18, 0, tzinfo=UTC),
        shock_hour=datetime(2026, 8, 31, 18, 0, tzinfo=UTC),
        known_before_utc=datetime(2026, 8, 1, 18, 0, tzinfo=UTC),
        source_ref="Synthetic Pre-Cutoff FOMC",
    )
    post_fomc = MacroEvent(
        event_id="2026-09-01_FOMC",
        event_family="FOMC",
        scheduled_utc=datetime(2026, 9, 1, 18, 0, tzinfo=UTC),
        shock_hour=datetime(2026, 9, 1, 18, 0, tzinfo=UTC),
        known_before_utc=datetime(2026, 8, 2, 18, 0, tzinfo=UTC),
        source_ref="Synthetic Post-Cutoff FOMC",
    )
    post_pce = MacroEvent(
        event_id="2026-09-02_PCE",
        event_family="PCE",
        scheduled_utc=datetime(2026, 9, 2, 6, 30, tzinfo=UTC),
        shock_hour=datetime(2026, 9, 2, 6, 0, tzinfo=UTC),
        known_before_utc=datetime(2026, 8, 3, 6, 30, tzinfo=UTC),
        source_ref="Synthetic Post-Cutoff PCE",
    )
    post_gas = MacroEvent(
        event_id="2026-09-02_EIA_GAS",
        event_family="EIA_GAS",
        scheduled_utc=datetime(2026, 9, 2, 8, 30, tzinfo=UTC),
        shock_hour=datetime(2026, 9, 2, 8, 0, tzinfo=UTC),
        known_before_utc=datetime(2026, 8, 26, 8, 30, tzinfo=UTC),
        source_ref="Synthetic Post-Cutoff EIA Gas",
    )

    cal_path = tmp_path / "cal_matrix.json"
    cal_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "events": [
                    {
                        "event_id": ev.event_id,
                        "event_family": ev.event_family,
                        "scheduled_utc": ev.scheduled_utc.isoformat().replace("+00:00", "Z"),
                        "shock_hour": ev.shock_hour.isoformat().replace("+00:00", "Z"),
                        "known_before_utc": ev.known_before_utc.isoformat().replace("+00:00", "Z"),
                        "source_ref": ev.source_ref,
                    }
                    for ev in (pre_fomc, post_fomc, post_pce, post_gas)
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    idx_pre_fomc = timestamps.index(pre_fomc.shock_hour)
    idx_post_fomc = timestamps.index(post_fomc.shock_hour)
    idx_post_gas = timestamps.index(post_gas.shock_hour)
    idx_post_pce = timestamps.index(post_pce.shock_hour)

    cme_rv: dict[str, np.ndarray] = {}
    for s_idx, sym in enumerate(CME_PANEL_SPEC.symbols):
        arr = np.full(n_hours, -6.2 + 0.05 * s_idx, dtype=np.float64)
        if sym not in ("CL=F", "NG=F"):
            arr[idx_pre_fomc] = -4.2
            arr[idx_post_fomc] = -4.1
            arr[idx_post_pce] = -4.7
        if sym == "NG=F":
            arr[idx_post_gas] = -4.0
        cme_rv[sym] = arr

    crypto_rv: dict[str, np.ndarray] = {}
    for s_idx, sym in enumerate(CRYPTO_PANEL_SPEC.symbols):
        arr = np.full(n_hours, -5.8 + 0.05 * s_idx, dtype=np.float64)
        arr[idx_pre_fomc] = -4.3
        arr[idx_post_fomc] = -4.2
        crypto_rv[sym] = arr

    cache_dir = tmp_path / "cache"
    save_panel_cache(_make_panel(CME_PANEL_SPEC, timestamps, cme_rv), cache_dir)
    save_panel_cache(_make_panel(CRYPTO_PANEL_SPEC, timestamps, crypto_rv), cache_dir)

    rc_imp = cli_main(
        [
            "run-matrix",
            "--suite",
            "core",
            "--forecasters",
            "fake",
            "--contexts",
            "8",
            "--horizons",
            "1",
            "--calendar",
            str(cal_path),
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(tmp_path / "imp_out"),
        ],
        forecaster_factory=_failing_factory,  # type: ignore[arg-type]
    )
    assert rc_imp == 1
    assert "ERROR: optional timesfm extra missing" in capsys.readouterr().err

    # 3. End-to-end offline run-matrix across core + dense + ablations with fake forecaster
    matrix_out = tmp_path / "matrix_out"
    rc_run = cli_main(
        [
            "run-matrix",
            "--suite",
            "all",
            "--forecasters",
            "fake",
            "--contexts",
            "8",
            "--max-context",
            "16",
            "--horizons",
            "1,2",
            "--include-pre-cutoff",
            "--pre-start",
            "2026-08-31T12:00:00Z",
            "--post-start",
            "2026-09-01T00:00:00Z",
            "--end",
            "2026-09-02T12:00:00Z",
            "--calm-sample-size",
            "2",
            "--calendar",
            str(cal_path),
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(matrix_out),
        ]
    )
    assert rc_run == 0
    _ = capsys.readouterr()

    reports_json = matrix_out / "reports.json"
    assert reports_json.exists()
    raw_payload = json.loads(reports_json.read_text(encoding="utf-8"))
    assert raw_payload["metadata"]["max_ffill_bars"] == 168

    loaded_reports = load_reports_json(reports_json)
    assert len(loaded_reports) > 10
    regimes_seen = {r.leakage_regime for r in loaded_reports.values()}
    assert regimes_seen == {"STRICT_POST_CUTOFF", "PRE_CUTOFF_CONTAMINATION_FLAGGED"}
    policies_seen = {r.policy_name for r in loaded_reports.values()}
    assert {"native", "aci", "vcpi", "ecc_pure", "ecc_warmed"} <= policies_seen
    assert any(r.warmup_before_utc == TIMESFM3_CUTOFF_UTC for r in loaded_reports.values())
    assert any(r.panel_id == "crypto_24x7" for r in loaded_reports.values())
    assert any(r.target_kind == "ilar_gk" for r in loaded_reports.values())
    assert any(r.target_kind == "log_rv_parkinson" for r in loaded_reports.values())

    # 4. Reproducible `macroshock report` renders full 2-regime summary.md (--no-figures)
    #    and renders summary.md + all 4 PNG figures cleanly on the post-cutoff report set
    rendered_md_dir = tmp_path / "rendered_md"
    rc_rep_md = cli_main(
        [
            "report",
            "--input",
            str(reports_json),
            "--output-dir",
            str(rendered_md_dir),
            "--no-figures",
        ]
    )
    assert rc_rep_md == 0
    summary_md_path = rendered_md_dir / "summary.md"
    assert summary_md_path.exists()
    assert list(rendered_md_dir.glob("*.png")) == []
    summary_text = summary_md_path.read_text(encoding="utf-8")
    assert "## Strict Post-Cutoff (>= 2026-09-01 UTC)" in summary_text
    assert "## Pre-Cutoff Contamination-Flagged (< 2026-09-01 UTC)" in summary_text
    assert "ECC-Pure" in summary_text
    assert "ECC-Warmed (pre-cutoff warmup sensitivity)" in summary_text
    assert "| Pinball(q90) | Mean Pinball |" in summary_text

    # 5. Item 6 CLI guard: when panel has zero pre-cutoff warmup bars, ecc_warmed is skipped
    post_only_ts = [datetime(2026, 9, 1, 0, 0, tzinfo=UTC) + timedelta(hours=i) for i in range(24)]
    post_only_rv = {
        sym: np.full(len(post_only_ts), -6.0, dtype=np.float64) for sym in CME_PANEL_SPEC.symbols
    }
    post_only_cache = tmp_path / "post_only_cache"
    save_panel_cache(_make_panel(CME_PANEL_SPEC, post_only_ts, post_only_rv), post_only_cache)
    skip_warm_out = tmp_path / "skip_warm_out"
    rc_skip = cli_main(
        [
            "run-matrix",
            "--suite",
            "dense",
            "--forecasters",
            "fake",
            "--contexts",
            "8",
            "--horizons",
            "1",
            "--include-pre-cutoff",
            "--calendar",
            str(cal_path),
            "--cache-dir",
            str(post_only_cache),
            "--output-dir",
            str(skip_warm_out),
        ]
    )
    assert rc_skip == 0
    captured_skip = capsys.readouterr()
    assert "skipping ecc_warmed" in captured_skip.err
    skip_reports_json = skip_warm_out / "reports.json"
    skip_reports = load_reports_json(skip_reports_json)
    assert not any("ecc_warmed" in key for key in skip_reports)
    assert all(rep.warmup_before_utc is None for rep in skip_reports.values())

    rendered_dir = tmp_path / "rendered"
    rc_rep = cli_main(
        [
            "report",
            "--input",
            str(skip_reports_json),
            "--output-dir",
            str(rendered_dir),
            "--dpi",
            "40",
        ]
    )
    assert rc_rep == 0
    assert (rendered_dir / "summary.md").exists()
    for fig_name in EXPECTED_FIGURE_FILENAMES:
        fig_path = rendered_dir / fig_name
        assert fig_path.exists()
        assert fig_path.read_bytes()[:8] == PNG_MAGIC


def test_figure_selection_apples_to_apples_on_multi_suite_reports() -> None:
    """Asserts matched primary-slice selection across all 4 plots on full multi-suite reports."""
    reports: dict[str, EvaluationReport] = {}

    # Core CME log_rv_gk tier1_core h=1 & h=2 across T1..T4 @ 512, 2048, 8192 (Native & ECC-Pure)
    for h_step in (1, 2):
        for fkey in (
            "timesfm3_t1_uni",
            "timesfm3_t2_mv_hod",
            "timesfm3_t3_mv_binary",
            "timesfm3_t4_mv_ramp",
        ):
            for ctx in (512, 2048, 8192):
                for pol in ("native", "ecc_pure"):
                    key = (
                        f"core__post__cme_23x5__log_rv_gk__tier1_core__{fkey}"
                        f"__ctx{ctx}__{pol}__h{h_step}"
                    )
                    reports[key] = _make_report(
                        panel_id="cme_23x5",
                        target_kind="log_rv_gk",
                        forecaster_name=fkey,
                        policy_name=pol,
                        horizon_step=h_step,
                        shock_pb=0.25 if "t3" in fkey else 0.45,
                        shock_cov=0.80 if "t3" in fkey else 0.55,
                    )

        # Supervised baselines in core (note: log_har_hod_cal contains "hod"!)
        for fkey in ("log_har_hod", "log_har_hod_cal", "lgbm_quantile_cal"):
            key = (
                f"core__post__cme_23x5__log_rv_gk__tier1_core__{fkey}__expand__native__h{h_step}"
            )
            reports[key] = _make_report(
                panel_id="cme_23x5",
                target_kind="log_rv_gk",
                forecaster_name=fkey,
                policy_name="native",
                horizon_step=h_step,
                shock_pb=0.27,
                shock_cov=0.66,
            )

    # Dense calibration strip (cme_23x5 log_rv_gk h=1) across 5 policies
    for pol, warmup in (
        ("native", None),
        ("aci", None),
        ("vcpi", None),
        ("ecc_pure", None),
        ("ecc_warmed", TIMESFM3_CUTOFF_UTC),
    ):
        key = (
            f"dense__post__cme_23x5__log_rv_gk__tier1_core__timesfm3_t3_mv_binary"
            f"__ctx2048__{pol}__h1"
        )
        reports[key] = _make_report(
            panel_id="cme_23x5",
            target_kind="log_rv_gk",
            forecaster_name="timesfm3_t3_mv_binary",
            policy_name=pol,
            warmup_before_utc=warmup,
            horizon_step=1,
            shock_cov=0.90 if pol.startswith("ecc") else 0.72,
        )

    # Ablations that must NOT contaminate core scaling, binary_vs_ramp, dense, or heatmap top-6
    for fkey in ("timesfm3_t2_mv_hod", "timesfm3_t3_mv_binary", "timesfm3_t4_mv_ramp"):
        for ctx in (2048, 8192):
            key = (
                f"ablation_ilar__post__cme_23x5__ilar_gk__tier1_core__{fkey}"
                f"__ctx{ctx}__native__h1"
            )
            reports[key] = _make_report(
                panel_id="cme_23x5",
                target_kind="ilar_gk",
                forecaster_name=fkey,
                policy_name="native",
                horizon_step=1,
                shock_pb=0.12,
                shock_cov=0.64,
            )

    for fkey in ("timesfm3_t3_mv_binary", "timesfm3_t4_mv_ramp"):
        key = (
            f"ablation_full12__post__cme_23x5__log_rv_gk__full_12__{fkey}"
            "__ctx8192__native__h1"
        )
        reports[key] = _make_report(
            panel_id="cme_23x5",
            target_kind="log_rv_gk",
            forecaster_name=fkey,
            policy_name="native",
            horizon_step=1,
            shock_pb=0.99,  # Sentinel that must never overwrite core ctx=8192
            shock_cov=0.10,
        )

    reports[
        "ablation_crypto__post__crypto_24x7__log_rv_gk__tier1_core__"
        "timesfm3_t3_mv_binary__ctx15360__native__h1"
    ] = _make_report(
        panel_id="crypto_24x7",
        target_kind="log_rv_gk",
        forecaster_name="timesfm3_t3_mv_binary",
        policy_name="native",
        horizon_step=1,
        include_neg_controls=False,
    )

    reports[
        "ablation_cme_maxhist__post__cme_23x5__log_rv_gk__tier1_core__"
        "timesfm3_t3_mv_binary__ctx15360__truncate_and_record__native__h1"
    ] = _make_report(
        panel_id="cme_23x5",
        target_kind="log_rv_gk",
        forecaster_name="timesfm3_t3_mv_binary",
        policy_name="native",
        horizon_step=1,
        shock_pb=0.95,
        shock_cov=0.15,
    )

    entries = list(reports.items())

    # 1. Context scaling: T3 and T4 MUST be present on matched core log_rv_gk strict h=1
    selected_series, _ = select_context_scaling_series(entries)
    series_forecasters = {
        pts[0][2].forecaster_name for _lbl, pts in selected_series if pts
    }
    assert {
        "timesfm3_t3_mv_binary",
        "timesfm3_t4_mv_ramp",
        "timesfm3_t2_mv_hod",
        "timesfm3_t1_uni",
    } <= series_forecasters
    for _lbl, pts in selected_series:
        for ctx, rkey, rep in pts:
            assert rkey.startswith("core__")
            assert rep.panel_id == "cme_23x5"
            assert rep.target_kind == "log_rv_gk"
            assert rep.horizon_step == 1
            assert "full_12" not in rkey
            assert "truncate_and_record" not in rkey
            assert ctx in (512, 2048, 8192)
            # Confirm core T3@8192 was NOT overwritten by ablation_full12 sentinel (0.99)
            if rep.forecaster_name == "timesfm3_t3_mv_binary" and ctx == 8192:
                assert rep.by_regime["ALL_SHOCKS"].pinball_q90 == pytest.approx(0.25)

    # 2. Binary vs Ramp: strictly matched log_rv_gk strict ctx=8192; log_har_hod_cal excluded
    enc_selected, _ = select_binary_vs_ramp_entries(entries)
    enc_map = {enc: (ctx, rkey, rep) for enc, ctx, rkey, rep in enc_selected}
    assert list(enc_map.keys()) == ["Univariate", "HoD-only", "Binary 0/1", "Signed Ramp"]
    for enc_name, (ctx, rkey, rep) in enc_map.items():
        assert ctx == 8192, f"{enc_name} should use matched ctx=8192, got {ctx}"
        assert rkey.startswith("core__")
        assert rep.panel_id == "cme_23x5"
        assert rep.target_kind == "log_rv_gk"
        assert rep.horizon_step == 1
        assert rep.policy_name == "native"
        assert not rep.forecaster_name.startswith("log_har")

    # 3. Calibration trade-off: strictly matched dense cme_23x5 log_rv_gk h=1 strip
    cal_selected = select_calibration_tradeoff_entries(entries)
    assert len(cal_selected) == 5
    assert {rep.policy_name for _k, rep in cal_selected} == {
        "native",
        "aci",
        "vcpi",
        "ecc_pure",
        "ecc_warmed",
    }
    for rkey, rep in cal_selected:
        assert rkey.startswith("dense__")
        assert rep.panel_id == "cme_23x5"
        assert rep.target_kind == "log_rv_gk"
        assert rep.horizon_step == 1

    # 4. Negative-control heatmap: core/dense models prioritized ahead of ablations
    hm_selected = select_negative_control_entries(entries, max_cols=6)
    assert len(hm_selected) == 6
    for rkey, rep in hm_selected:
        assert not rkey.startswith("ablation_")
        assert rep.panel_id == "cme_23x5"
        assert rep.target_kind == "log_rv_gk"
        assert rep.horizon_step == 1
    hm_forecasters = {rep.forecaster_name for _k, rep in hm_selected}
    assert "timesfm3_t3_mv_binary" in hm_forecasters
    assert any(name.startswith(("log_har", "lgbm")) for name in hm_forecasters)

    # 5. Item 8: @<ctx> keys (e.g. "timesfm3_t3@2048") parse cleanly through public selectors
    at_entries = [
        (
            "timesfm3_t3@512",
            _make_report(forecaster_name="timesfm3_t3", policy_name="native", shock_pb=0.40),
        ),
        (
            "timesfm3_t3@2048",
            _make_report(forecaster_name="timesfm3_t3", policy_name="native", shock_pb=0.25),
        ),
        (
            "timesfm3_t4@2048",
            _make_report(forecaster_name="timesfm3_t4", policy_name="native", shock_pb=0.35),
        ),
    ]
    at_series, at_fallback = select_context_scaling_series(at_entries)
    assert at_fallback == []
    assert any([ctx for ctx, _k, _r in pts] == [512, 2048] for _lbl, pts in at_series)
    at_enc, _ = select_binary_vs_ramp_entries(at_entries)
    at_enc_map = {enc: ctx for enc, ctx, _k, _r in at_enc}
    assert at_enc_map == {"Binary 0/1": 2048, "Signed Ramp": 2048}


def test_generate_figures_all_empty_nan_reports_under_w_error(tmp_path: Path) -> None:
    """All-n=0 (NaN) reports and empty dicts render 4 valid PNGs with zero warnings."""
    empty_report = EvaluationReport(
        panel_id="cme_23x5",
        target_kind="log_rv_gk",
        forecaster_name="timesfm3_t3_mv_binary",
        policy_name="native",
        leakage_regime="STRICT_POST_CUTOFF",
        warmup_before_utc=None,
        horizon_step=1,
        excluded_bars_count=10,
        by_regime={"CALM": _empty_metrics(), "ALL_SHOCKS": _empty_metrics()},
        by_asset={"ES=F::ALL_SHOCKS": _empty_metrics()},
        negative_control_summary={"FOMC::CL=F": _empty_metrics()},
    )

    nan_dir = tmp_path / "nan_figs"
    nan_paths = generate_figures({"all_empty_nan": empty_report}, output_dir=nan_dir, dpi=40)
    assert [p.name for p in nan_paths] == list(EXPECTED_FIGURE_FILENAMES)
    for path in nan_paths:
        assert path.exists()
        raw = path.read_bytes()
        assert len(raw) > 500
        assert raw[:8] == PNG_MAGIC

    empty_dir = tmp_path / "zero_figs"
    empty_paths = generate_figures({}, output_dir=empty_dir, dpi=40)
    assert [p.name for p in empty_paths] == list(EXPECTED_FIGURE_FILENAMES)
    for path in empty_paths:
        assert path.exists()
        assert path.read_bytes()[:8] == PNG_MAGIC


def test_load_reports_json_rejects_corrupted_and_nonstandard_tokens(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Corrupted reports.json raises ValueError cleanly and exits 1 via CLI without traceback."""
    valid_path = tmp_path / "valid.json"
    save_reports_json({"ok": _make_report()}, valid_path)
    valid_doc = json.loads(valid_path.read_text(encoding="utf-8"))

    # Case 1: Missing required top-level report key ('panel_id')
    missing_key_doc = json.loads(json.dumps(valid_doc))
    del missing_key_doc["reports"]["ok"]["panel_id"]
    p_missing = tmp_path / "missing_key.json"
    p_missing.write_text(json.dumps(missing_key_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="panel_id"):
        load_reports_json(p_missing)

    # Case 2: Non-dict by_regime container
    bad_container_doc = json.loads(json.dumps(valid_doc))
    bad_container_doc["reports"]["ok"]["by_regime"] = ["not", "a", "dict"]
    p_bad_container = tmp_path / "bad_container.json"
    p_bad_container.write_text(json.dumps(bad_container_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="by_regime"):
        load_reports_json(p_bad_container)

    # Case 3: Missing required metric key inside by_regime entry
    missing_metric_doc = json.loads(json.dumps(valid_doc))
    del missing_metric_doc["reports"]["ok"]["by_regime"]["CALM"]["mae"]
    p_missing_metric = tmp_path / "missing_metric.json"
    p_missing_metric.write_text(json.dumps(missing_metric_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="mae"):
        load_reports_json(p_missing_metric)

    # Case 4: Non-string panel_id
    bad_str_doc = json.loads(json.dumps(valid_doc))
    bad_str_doc["reports"]["ok"]["panel_id"] = 12345
    p_bad_str = tmp_path / "bad_str.json"
    p_bad_str.write_text(json.dumps(bad_str_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="panel_id"):
        load_reports_json(p_bad_str)

    # Case 5: Raw non-RFC-8259 Infinity and NaN JSON tokens
    raw_inf_text = valid_path.read_text(encoding="utf-8").replace('"mae": 0.42', '"mae": Infinity')
    p_inf = tmp_path / "raw_inf.json"
    p_inf.write_text(raw_inf_text, encoding="utf-8")
    with pytest.raises(ValueError, match="Infinity"):
        load_reports_json(p_inf)

    raw_nan_text = valid_path.read_text(encoding="utf-8").replace('"mae": 0.42', '"mae": NaN')
    p_nan = tmp_path / "raw_nan.json"
    p_nan.write_text(raw_nan_text, encoding="utf-8")
    with pytest.raises(ValueError, match="NaN"):
        load_reports_json(p_nan)

    # CLI `report` turns corrupted files into exit code 1 + concise ERROR on stderr
    for bad_file in (p_missing, p_bad_container, p_inf):
        rc = cli_main(["report", "--input", str(bad_file), "--output-dir", str(tmp_path / "out")])
        assert rc == 1
        assert "ERROR:" in capsys.readouterr().err
