"""Seam S6 tests: cryptographic bar-open preregistration locks, scorecards, and CLI."""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import macroshock
from macroshock.calibration import (
    CalibratedBundle,
    ECCCalibrator,
    OnlineCalibrationEngine,
)
from macroshock.cli import load_panel_cache, save_panel_cache
from macroshock.cli import main as cli_main
from macroshock.forecasting import (
    DEFAULT_QUANTILES,
    EventAnchorGrid,
    ExperimentCellSpec,
    FakeForecaster,
    ForecastBundle,
    ForecastRun,
    LicenseTag,
    LiveOrigin,
    run_rolling_forecasts,
)
from macroshock.market_panel import (
    CME_PANEL_SPEC,
    CRYPTO_PANEL_SPEC,
    TIMESFM3_CUTOFF_UTC,
    BinarySpikeEncoder,
    InMemoryFeed,
    MacroCalendar,
    MacroEvent,
    PanelDataset,
    PanelSpec,
    TargetKind,
    build_panel,
)
from macroshock.preregister import (
    AssetLockOutcome,
    Clock,
    ClockSkewError,
    FrozenClock,
    LateSealError,
    LockAlreadyExistsError,
    LockReceipt,
    LockScorecard,
    TamperedLockError,
    TargetEventMismatchError,
    UnsettledTargetError,
    score_lock,
    seal_lock,
    utc_now,
)

DEC4_NFP = MacroEvent(
    event_id="2026-12-04_NFP",
    event_family="NFP",
    scheduled_utc=datetime(2026, 12, 4, 13, 30, tzinfo=UTC),
    shock_hour=datetime(2026, 12, 4, 13, 0, tzinfo=UTC),
    known_before_utc=datetime(2026, 11, 4, 13, 30, tzinfo=UTC),
    source_ref="BLS Employment Situation Schedule 2026 (Nov 2026 ref)",
)


def _ohlcv_from_log_rv(
    timestamps: list[datetime],
    log_rv_series: np.ndarray,
    *,
    volumes: np.ndarray | None = None,
    open_multipliers: np.ndarray | None = None,
) -> pd.DataFrame:
    """Construct synthetic OHLCV bars whose Garman-Klass log_rv_gk equals log_rv_series."""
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
    spec: PanelSpec,
    timestamps: list[datetime],
    log_rv_by_symbol: dict[str, np.ndarray],
    *,
    volumes_by_symbol: dict[str, np.ndarray] | None = None,
    open_mult_by_symbol: dict[str, np.ndarray] | None = None,
) -> PanelDataset:
    frames = {
        sym: _ohlcv_from_log_rv(
            timestamps,
            log_rv_by_symbol[sym],
            volumes=None if volumes_by_symbol is None else volumes_by_symbol.get(sym),
            open_multipliers=None
            if open_mult_by_symbol is None
            else open_mult_by_symbol.get(sym),
        )
        for sym in spec.symbols
    }
    return build_panel(
        spec,
        feed=InMemoryFeed(frames),
        start_utc=timestamps[0],
        end_utc=timestamps[-1] + timedelta(hours=1),
    )


def _make_dec4_bundle(
    *,
    panel_id: str = CME_PANEL_SPEC.panel_id,
    symbols: tuple[str, ...] = CME_PANEL_SPEC.symbols,
    target_kind: TargetKind = "log_rv_gk",
    origin_ts: datetime = datetime(2026, 12, 4, 12, 0, tzinfo=UTC),
    horizon: int = 4,
    forecaster_name: str = "timesfm3_mv",
    license_tag: LicenseTag = "NON_COMMERCIAL_RESEARCH_ONLY",
    actual_context_len: int = 2048,
    q10: float = -7.0,
    q50: float = -5.5,
    q90: float = -4.5,
    policy_name: str | None = "ecc_pure",
) -> ForecastBundle | CalibratedBundle:
    target_hours = np.array(
        [
            np.datetime64(
                (origin_ts + timedelta(hours=k)).replace(tzinfo=None),
                "s",
            )
            for k in range(horizon)
        ],
        dtype="datetime64[s]",
    )
    q_template = np.linspace(q10, q90, len(DEFAULT_QUANTILES), dtype=np.float64)
    q_template[4] = q50
    values = np.broadcast_to(
        q_template[None, None, :],
        (len(symbols), horizon, len(DEFAULT_QUANTILES)),
    ).copy()
    raw = ForecastBundle(
        panel_id=panel_id,
        origin_ts=origin_ts,
        target_hours=target_hours,
        symbols=symbols,
        target_kind=target_kind,
        quantiles=DEFAULT_QUANTILES,
        values=values,
        forecaster_name=forecaster_name,
        license_tag=license_tag,
        leakage_regime="LIVE_PREREGISTERED",
        crossing_fixed_count=0,
        underfilled=False,
        actual_context_len=actual_context_len,
    )
    if policy_name is None:
        return raw
    return CalibratedBundle(
        forecast=raw,
        calibrated_values=values.copy(),
        policy_name=policy_name,
        warmup_used=False,
    )


def test_seal_and_score_lock_end_to_end_with_frozen_clock(tmp_path: Path) -> None:
    """Seals an h=2 CalibratedBundle before Dec 4 NFP bar open and scores post-settlement."""
    assert hasattr(macroshock, "preregister")
    assert hasattr(macroshock, "calibration")
    assert hasattr(macroshock, "forecasting")
    assert hasattr(macroshock, "market_panel")
    assert callable(utc_now)

    # Verify Clock protocol usability with FrozenClock
    seal_clock: Clock = FrozenClock(datetime(2026, 12, 4, 12, 45, tzinfo=UTC))
    score_clock: Clock = FrozenClock(datetime(2026, 12, 4, 14, 5, tzinfo=UTC))

    # Build 60-hour panel spanning [2026-12-02T03:00Z, 2026-12-04T15:00Z)
    start = datetime(2026, 12, 2, 3, 0, tzinfo=UTC)
    timestamps = [start + timedelta(hours=i) for i in range(60)]
    target_idx = timestamps.index(DEC4_NFP.shock_hour)

    # Calm baseline log_rv_gk = -6.0 for all assets; at Dec 4 13:00Z:
    # ES=F realized = -4.0 (miss > q90=-4.5 -> pinball_q90 = 0.90 * 0.5 = 0.45, shock_ratio = e^2)
    # NQ=F realized = -5.0 (hit <= q90=-4.5 -> pinball_q90 = 0.10 * 0.5 = 0.05, shock_ratio = e^1)
    # Other CME assets realized = -6.0 (hit -> pinball_q90 = 0.10 * 1.5 = 0.15, shock_ratio = 1.0)
    log_rv_by_sym: dict[str, np.ndarray] = {}
    for sym in CME_PANEL_SPEC.symbols:
        arr = np.full(len(timestamps), -6.0, dtype=np.float64)
        if sym == "ES=F":
            arr[target_idx] = -4.0
        elif sym == "NQ=F":
            arr[target_idx] = -5.0
        log_rv_by_sym[sym] = arr

    panel = _make_panel(CME_PANEL_SPEC, timestamps, log_rv_by_sym)

    bundle = _make_dec4_bundle(
        panel_id=CME_PANEL_SPEC.panel_id,
        symbols=CME_PANEL_SPEC.symbols,
        target_kind="log_rv_gk",
        forecaster_name="timesfm3_mv",
        license_tag="NON_COMMERCIAL_RESEARCH_ONLY",
        actual_context_len=2048,
        q10=-7.0,
        q50=-5.5,
        q90=-4.5,
        policy_name="ecc_pure",
    )

    receipt = seal_lock(
        bundle,
        event=DEC4_NFP,
        horizon_step=2,
        policy_name="ecc_pure",
        output_dir=tmp_path,
        clock=seal_clock,
    )

    assert isinstance(receipt, LockReceipt)
    expected_lock_id = (
        "2026-12-04_NFP__cme_23x5__log_rv_gk__timesfm3_mv__ctx2048__ecc_pure__h2"
    )
    assert receipt.lock_id == expected_lock_id
    assert receipt.lock_path == tmp_path / f"{expected_lock_id}.json"
    assert receipt.digest_path == tmp_path / f"{expected_lock_id}.sha256"
    assert receipt.event_id == "2026-12-04_NFP"
    assert receipt.panel_id == "cme_23x5"
    assert receipt.target_kind == "log_rv_gk"
    assert receipt.target_hour == datetime(2026, 12, 4, 13, 0, tzinfo=UTC)
    assert receipt.horizon_step == 2
    assert receipt.sealed_at == datetime(2026, 12, 4, 12, 45, tzinfo=UTC)
    assert receipt.license_tag == "NON_COMMERCIAL_RESEARCH_ONLY"

    raw_lock_bytes = receipt.lock_path.read_bytes()
    assert b"\r\n" not in raw_lock_bytes
    assert raw_lock_bytes.endswith(b"\n")
    computed_digest = hashlib.sha256(raw_lock_bytes).hexdigest()
    assert receipt.sha256 == computed_digest
    assert receipt.digest_path.read_text(encoding="utf-8") == (
        f"{computed_digest}  {receipt.lock_path.name}\n"
    )

    lock_payload = json.loads(raw_lock_bytes.decode("utf-8"))
    assert lock_payload["license_tag"] == "NON_COMMERCIAL_RESEARCH_ONLY"
    assert lock_payload["license_notice"] == (
        "timesfm-non-commercial-license-v1.0 — static research benchmark record only"
    )
    assert lock_payload["weights_in_repo"] is False
    assert lock_payload["horizon_step"] == 2
    assert lock_payload["sealed_at_utc"] == "2026-12-04T12:45:00Z"
    assert lock_payload["target_hour_utc"] == "2026-12-04T13:00:00Z"

    # Also verify Apache-2.0 license notice on an uncalibrated baseline ForecastBundle
    apache_bundle = _make_dec4_bundle(
        forecaster_name="log_har_hod_cal",
        license_tag="APACHE_2_0",
        actual_context_len=500,
        policy_name=None,
    )
    apache_receipt = seal_lock(
        apache_bundle,
        event=DEC4_NFP,
        horizon_step=2,
        policy_name="native",
        output_dir=tmp_path,
        clock=seal_clock,
    )
    apache_payload = json.loads(apache_receipt.lock_path.read_text(encoding="utf-8"))
    assert apache_payload["license_tag"] == "APACHE_2_0"
    assert apache_payload["license_notice"] == "Apache-2.0 — static research benchmark record"
    assert apache_payload["weights_in_repo"] is False

    # Score post-settlement at 14:05Z and assert original lock file is completely untouched
    orig_stat = receipt.lock_path.stat()
    orig_digest_bytes = receipt.digest_path.read_bytes()

    scorecard = score_lock(receipt.lock_path, panel=panel, clock=score_clock)
    assert isinstance(scorecard, LockScorecard)
    assert scorecard.lock_id == expected_lock_id
    assert scorecard.sha256_verified is True
    assert scorecard.sealed_before_target is True
    assert scorecard.event_id == "2026-12-04_NFP"
    assert scorecard.target_hour == datetime(2026, 12, 4, 13, 0, tzinfo=UTC)
    assert scorecard.scored_at == datetime(2026, 12, 4, 14, 5, tzinfo=UTC)
    assert scorecard.scorecard_path == tmp_path / f"{expected_lock_id}.scorecard.json"
    assert scorecard.scorecard_path.exists()

    # Exact closed-form checks (non-tautological hand-computed literals)
    es = scorecard.per_asset["ES=F"]
    assert isinstance(es, AssetLockOutcome)
    assert es.hygiene_ok is True
    assert es.realized == pytest.approx(-4.0, abs=1e-9)
    assert es.q10 == pytest.approx(-7.0, abs=1e-9)
    assert es.q50 == pytest.approx(-5.5, abs=1e-9)
    assert es.q90 == pytest.approx(-4.5, abs=1e-9)
    assert es.hit_q90 is False
    assert es.pinball_q90 == pytest.approx(0.45, abs=1e-9)
    assert es.shock_ratio == pytest.approx(7.38905609893065, rel=1e-9)  # exp(2.0)

    nq = scorecard.per_asset["NQ=F"]
    assert nq.hygiene_ok is True
    assert nq.realized == pytest.approx(-5.0, abs=1e-9)
    assert nq.hit_q90 is True
    assert nq.pinball_q90 == pytest.approx(0.05, abs=1e-9)
    assert nq.shock_ratio == pytest.approx(2.718281828459045, rel=1e-9)  # exp(1.0)

    zn = scorecard.per_asset["ZN=F"]
    assert zn.hygiene_ok is True
    assert zn.hit_q90 is True
    assert zn.pinball_q90 == pytest.approx(0.15, abs=1e-9)
    assert zn.shock_ratio == pytest.approx(1.0, rel=1e-9)

    # Original lock and sidecar digest must remain completely untouched
    assert receipt.lock_path.read_bytes() == raw_lock_bytes
    assert receipt.digest_path.read_bytes() == orig_digest_bytes
    assert receipt.lock_path.stat().st_mtime_ns == orig_stat.st_mtime_ns

    # Scorecard JSON is canonical finite UTF-8 LF JSON
    sc_bytes = scorecard.scorecard_path.read_bytes()
    assert b"\r\n" not in sc_bytes
    sc_json = json.loads(sc_bytes.decode("utf-8"))
    assert sc_json["sha256_verified"] is True
    assert sc_json["sealed_before_target"] is True
    assert sc_json["per_asset"]["ES=F"]["pinball_q90"] == pytest.approx(0.45, abs=1e-9)


def test_seal_and_score_error_guards(tmp_path: Path) -> None:
    """Enforces LateSeal, ClockSkew, TargetEventMismatch, LockAlreadyExists, Tampered, Unsettled."""
    bundle = _make_dec4_bundle()

    # 1. LateSealError: 13:01Z >= 13:00Z (and exact boundary 13:00Z >= 13:00Z)
    with pytest.raises(LateSealError):
        seal_lock(
            bundle,
            event=DEC4_NFP,
            horizon_step=2,
            policy_name="ecc_pure",
            output_dir=tmp_path,
            clock=FrozenClock(datetime(2026, 12, 4, 13, 1, tzinfo=UTC)),
        )
    with pytest.raises(LateSealError):
        seal_lock(
            bundle,
            event=DEC4_NFP,
            horizon_step=2,
            policy_name="ecc_pure",
            output_dir=tmp_path,
            clock=FrozenClock(datetime(2026, 12, 4, 13, 0, tzinfo=UTC)),
        )

    # 2. ClockSkewError: 11:55Z < origin_ts (12:00Z)
    with pytest.raises(ClockSkewError):
        seal_lock(
            bundle,
            event=DEC4_NFP,
            horizon_step=2,
            policy_name="ecc_pure",
            output_dir=tmp_path,
            clock=FrozenClock(datetime(2026, 12, 4, 11, 55, tzinfo=UTC)),
        )

    # 3. TargetEventMismatchError: horizon_step=1 targets 12:00Z != 13:00Z, or out-of-range h
    with pytest.raises(TargetEventMismatchError):
        seal_lock(
            bundle,
            event=DEC4_NFP,
            horizon_step=1,
            policy_name="ecc_pure",
            output_dir=tmp_path,
            clock=FrozenClock(datetime(2026, 12, 4, 12, 45, tzinfo=UTC)),
        )
    with pytest.raises(TargetEventMismatchError):
        seal_lock(
            bundle,
            event=DEC4_NFP,
            horizon_step=5,
            policy_name="ecc_pure",
            output_dir=tmp_path,
            clock=FrozenClock(datetime(2026, 12, 4, 12, 45, tzinfo=UTC)),
        )

    # 4. Valid seal followed by duplicate seal -> LockAlreadyExistsError (never overwrites!)
    valid_clock = FrozenClock(datetime(2026, 12, 4, 12, 45, tzinfo=UTC))
    receipt = seal_lock(
        bundle,
        event=DEC4_NFP,
        horizon_step=2,
        policy_name="ecc_pure",
        output_dir=tmp_path,
        clock=valid_clock,
    )
    original_bytes = receipt.lock_path.read_bytes()

    with pytest.raises(LockAlreadyExistsError):
        seal_lock(
            bundle,
            event=DEC4_NFP,
            horizon_step=2,
            policy_name="ecc_pure",
            output_dir=tmp_path,
            clock=FrozenClock(datetime(2026, 12, 4, 12, 50, tzinfo=UTC)),
        )
    assert receipt.lock_path.read_bytes() == original_bytes

    # Build panel with roll-gap on CL=F at target_hour to also verify hygiene_ok=False JSON safety
    start = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    timestamps = [start + timedelta(hours=i) for i in range(30)]
    target_idx = timestamps.index(DEC4_NFP.shock_hour)
    log_rv_by_sym = {sym: np.full(len(timestamps), -6.0) for sym in CME_PANEL_SPEC.symbols}
    open_mult_by_sym: dict[str, np.ndarray] = {}
    cl_mult = np.ones(len(timestamps), dtype=np.float64)
    cl_mult[target_idx:] = 1.05  # +5% open-to-prior-close jump triggers ROLL_GAP at target_idx
    open_mult_by_sym["CL=F"] = cl_mult

    panel = _make_panel(
        CME_PANEL_SPEC,
        timestamps,
        log_rv_by_sym,
        open_mult_by_symbol=open_mult_by_sym,
    )

    # 5. UnsettledTargetError: scoring at 13:55Z (< 14:00Z settlement)
    with pytest.raises(UnsettledTargetError):
        score_lock(
            receipt.lock_path,
            panel=panel,
            clock=FrozenClock(datetime(2026, 12, 4, 13, 55, tzinfo=UTC)),
        )

    # Also UnsettledTargetError if panel doesn't yet contain target_hour (13:00Z)
    short_ts = [start + timedelta(hours=i) for i in range(target_idx)]
    short_panel = _make_panel(
        CME_PANEL_SPEC,
        short_ts,
        {sym: np.full(len(short_ts), -6.0) for sym in CME_PANEL_SPEC.symbols},
    )
    with pytest.raises(UnsettledTargetError):
        score_lock(
            receipt.lock_path,
            panel=short_panel,
            clock=FrozenClock(datetime(2026, 12, 4, 14, 5, tzinfo=UTC)),
        )

    # Hygiene-masked bar (CL=F ROLL_GAP) produces hygiene_ok=False and valid finite JSON (nulls)
    sc = score_lock(
        receipt.lock_path,
        panel=panel,
        clock=FrozenClock(datetime(2026, 12, 4, 14, 5, tzinfo=UTC)),
    )
    assert sc.per_asset["CL=F"].hygiene_ok is False
    assert sc.per_asset["CL=F"].hit_q90 is False
    assert math.isnan(sc.per_asset["CL=F"].pinball_q90)
    assert math.isnan(sc.per_asset["CL=F"].shock_ratio)
    sc_payload = json.loads(sc.scorecard_path.read_text(encoding="utf-8"))
    assert sc_payload["per_asset"]["CL=F"]["hygiene_ok"] is False
    assert sc_payload["per_asset"]["CL=F"]["pinball_q90"] is None
    assert sc_payload["per_asset"]["CL=F"]["shock_ratio"] is None

    # 6. TamperedLockError: 1-byte flip in .json
    tampered = bytearray(original_bytes)
    flip_idx = original_bytes.index(b"-4.5")
    tampered[flip_idx + 3] = ord("6")  # flip -4.5 -> -4.6 (1-byte tamper)
    receipt.lock_path.write_bytes(bytes(tampered))

    with pytest.raises(TamperedLockError):
        score_lock(
            receipt.lock_path,
            panel=panel,
            clock=FrozenClock(datetime(2026, 12, 4, 14, 5, tzinfo=UTC)),
        )

    # Restore valid lock, then remove sidecar .sha256 -> TamperedLockError
    receipt.lock_path.write_bytes(original_bytes)
    receipt.digest_path.unlink()
    with pytest.raises(TamperedLockError):
        score_lock(
            receipt.lock_path,
            panel=panel,
            clock=FrozenClock(datetime(2026, 12, 4, 14, 5, tzinfo=UTC)),
        )

    # 7. Item 7 provenance & schema hardening in seal_lock() and _verify_and_parse_lock()
    # (a) Misaligned origin_ts + (horizon_step - 1)h != target_hour -> TargetEventMismatchError
    misaligned_origin = datetime(2026, 12, 4, 11, 0, tzinfo=UTC)  # 2h before 13:00Z, not 1h!
    misaligned_th = np.array(
        [
            np.datetime64("2026-12-04T11:00:00", "s"),
            np.datetime64("2026-12-04T13:00:00", "s"),  # matches shock_hour, violates origin+(h-1)
        ],
        dtype="datetime64[s]",
    )
    misaligned_bundle = ForecastBundle(
        panel_id=CME_PANEL_SPEC.panel_id,
        origin_ts=misaligned_origin,
        target_hours=misaligned_th,
        symbols=CME_PANEL_SPEC.symbols,
        target_kind="log_rv_gk",
        quantiles=DEFAULT_QUANTILES,
        values=bundle.values[:, :2, :].copy(),
        forecaster_name="timesfm3_mv",
        license_tag="NON_COMMERCIAL_RESEARCH_ONLY",
        leakage_regime="LIVE_PREREGISTERED",
        crossing_fixed_count=0,
        underfilled=False,
        actual_context_len=2048,
    )
    with pytest.raises(TargetEventMismatchError):
        seal_lock(
            misaligned_bundle,
            event=DEC4_NFP,
            horizon_step=2,
            policy_name="ecc_pure",
            output_dir=tmp_path / "hardening",
            clock=valid_clock,
        )

    # (b) Duplicate symbols rejected by seal_lock()
    dup_sym_bundle = _make_dec4_bundle(
        symbols=("ES=F", "ES=F"),
        policy_name=None,
    )
    with pytest.raises(ValueError, match="unique"):
        seal_lock(
            dup_sym_bundle,
            event=DEC4_NFP,
            horizon_step=2,
            policy_name="native",
            output_dir=tmp_path / "hardening",
            clock=valid_clock,
        )

    # (c) Blank policy_name rejected; padded policy_name stripped in lock_id and persisted JSON
    with pytest.raises(ValueError, match="policy_name"):
        seal_lock(
            bundle,
            event=DEC4_NFP,
            horizon_step=2,
            policy_name="   ",
            output_dir=tmp_path / "hardening",
            clock=valid_clock,
        )
    padded_receipt = seal_lock(
        bundle,
        event=DEC4_NFP,
        horizon_step=2,
        policy_name="  ecc_pure  ",
        output_dir=tmp_path / "hardening_padded",
        clock=valid_clock,
    )
    padded_payload = json.loads(padded_receipt.lock_path.read_text(encoding="utf-8"))
    assert padded_payload["policy_name"] == "ecc_pure"
    assert "__ecc_pure__h2" in padded_receipt.lock_id

    # (d) Re-hashed forged locks violating horizon alignment, unique symbols, or license_notice
    def _write_rehashed_lock(mutated: dict, subdir: str) -> Path:
        f_bytes = (
            json.dumps(mutated, sort_keys=True, indent=2, separators=(",", ": ")) + "\n"
        ).encode("utf-8")
        f_dir = tmp_path / subdir
        f_dir.mkdir(parents=True, exist_ok=True)
        f_path = f_dir / f"{mutated['lock_id']}.json"
        f_path.write_bytes(f_bytes)
        f_sha = hashlib.sha256(f_bytes).hexdigest()
        (f_dir / f"{mutated['lock_id']}.sha256").write_text(
            f"{f_sha}  {f_path.name}\n",
            encoding="utf-8",
        )
        return f_path

    base_valid = json.loads(original_bytes.decode("utf-8"))
    # Misaligned origin_ts_utc (11:00Z + (2-1)h != 13:00Z)
    bad_origin_lock = _write_rehashed_lock(
        {**base_valid, "origin_ts_utc": "2026-12-04T11:00:00Z"},
        "forged_origin",
    )
    with pytest.raises(TamperedLockError):
        score_lock(
            bad_origin_lock,
            panel=panel,
            clock=FrozenClock(datetime(2026, 12, 4, 14, 5, tzinfo=UTC)),
        )

    # Duplicate symbols in lock JSON
    bad_dup_lock = _write_rehashed_lock(
        {**base_valid, "symbols": ["ES=F", "ES=F"]},
        "forged_dupsym",
    )
    with pytest.raises(TamperedLockError):
        score_lock(
            bad_dup_lock,
            panel=panel,
            clock=FrozenClock(datetime(2026, 12, 4, 14, 5, tzinfo=UTC)),
        )

    # Blank or non-string license_notice in lock JSON
    for label, bad_notice in (("blank", "   "), ("non_str", 123)):
        bad_notice_lock = _write_rehashed_lock(
            {**base_valid, "license_notice": bad_notice},
            f"forged_notice_{label}",
        )
        with pytest.raises(TamperedLockError):
            score_lock(
                bad_notice_lock,
                panel=panel,
                clock=FrozenClock(datetime(2026, 12, 4, 14, 5, tzinfo=UTC)),
            )


def test_full_vertical_tracer_bullet_cme_and_crypto_offline(tmp_path: Path) -> None:
    """Wires InMemoryFeed -> build_panel -> forecast -> ECC -> seal_lock -> score_lock in < 1s."""
    t0 = time.perf_counter()

    # Create a post-cutoff synthetic timeline covering Oct/Nov/Dec 2026 shocks + Dec 4 NFP
    sep_event = MacroEvent(
        event_id="2026-11-06_NFP",
        event_family="NFP",
        scheduled_utc=datetime(2026, 11, 6, 13, 30, tzinfo=UTC),
        shock_hour=datetime(2026, 11, 6, 13, 0, tzinfo=UTC),
        known_before_utc=datetime(2026, 10, 7, 13, 30, tzinfo=UTC),
        source_ref="BLS 2026",
    )
    calendar = MacroCalendar(events=(sep_event, DEC4_NFP), schema_version="1.0.0")

    # 800 hourly bars from 2026-11-02T00:00Z through 2026-12-05T07:00Z (covers both NFP events)
    start = datetime(2026, 11, 2, 0, 0, tzinfo=UTC)
    timestamps = [start + timedelta(hours=i) for i in range(800)]
    nov_idx = timestamps.index(sep_event.shock_hour)
    dec_idx = timestamps.index(DEC4_NFP.shock_hour)

    encoder = BinarySpikeEncoder()
    forecaster = FakeForecaster(name="fake_mv_t3", license_tag="APACHE_2_0")
    live_origin_ts = DEC4_NFP.shock_hour - timedelta(hours=1)  # 2026-12-04T12:00Z
    seal_clock = FrozenClock(datetime(2026, 12, 4, 12, 45, tzinfo=UTC))
    score_clock = FrozenClock(datetime(2026, 12, 4, 14, 5, tzinfo=UTC))

    for spec in (CME_PANEL_SPEC, CRYPTO_PANEL_SPEC):
        log_rv_by_sym: dict[str, np.ndarray] = {}
        for idx_s, sym in enumerate(spec.symbols):
            series = np.full(len(timestamps), -6.5 + 0.05 * idx_s, dtype=np.float64)
            series[nov_idx] = -3.8  # historical post-cutoff NFP shock
            series[dec_idx] = -4.2  # live Dec 4 NFP shock
            log_rv_by_sym[sym] = series

        panel = _make_panel(spec, timestamps, log_rv_by_sym)

        for target in ("log_rv_gk", "ilar_gk"):
            cell_spec = ExperimentCellSpec(
                panel_id=spec.panel_id,
                target=target,
                context_len=48,
                horizon=4,
                encoder=encoder,
            )
            replay_run = run_rolling_forecasts(
                panel,
                calendar=calendar,
                forecaster=forecaster,
                spec=cell_spec,
                schedule=EventAnchorGrid(
                    start_utc=datetime(2026, 11, 5, 0, 0, tzinfo=UTC),
                    end_utc=live_origin_ts,
                    calm_sample_size=10,
                    seed=42,
                ),
            )
            live_run = run_rolling_forecasts(
                panel,
                calendar=calendar,
                forecaster=forecaster,
                spec=cell_spec,
                schedule=LiveOrigin(live_origin_ts),
            )
            combined = ForecastRun(
                cell_id=live_run.cell_id,
                spec=cell_spec,
                forecaster_name=forecaster.name,
                license_tag=forecaster.license_tag,
                bundles=replay_run.bundles + live_run.bundles,
            )
            cal_run = OnlineCalibrationEngine.run(
                combined,
                panel=panel,
                calendar=calendar,
                calibrator=ECCCalibrator(name="ecc_pure"),
                warmup_before_utc=None,
            )
            live_calibrated = cal_run.bundles[-1]
            assert live_calibrated.origin_ts == live_origin_ts
            assert live_calibrated.leakage_regime == "LIVE_PREREGISTERED"

            receipt = seal_lock(
                live_calibrated,
                event=DEC4_NFP,
                horizon_step=2,
                policy_name="ecc_pure",
                output_dir=tmp_path / "locks",
                clock=seal_clock,
            )
            assert receipt.panel_id == spec.panel_id
            assert receipt.target_kind == target
            assert receipt.lock_path.exists()
            assert receipt.digest_path.exists()

            scorecard = score_lock(
                receipt.lock_path,
                panel=panel,
                clock=score_clock,
                calendar=calendar,
            )
            assert scorecard.sha256_verified is True
            assert scorecard.sealed_before_target is True
            assert set(scorecard.per_asset.keys()) == set(spec.symbols)
            for sym in spec.symbols:
                outcome = scorecard.per_asset[sym]
                assert outcome.hygiene_ok is True
                assert math.isfinite(outcome.pinball_q90)
                assert outcome.shock_ratio > 2.0

    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"Full CME+Crypto vertical tracer took {elapsed:.3f}s (>= 1.0s)"


def test_cli_fetch_validate_cal_seal_and_score_offline(tmp_path: Path) -> None:
    """Exercises thin CLI subcommands fetch, validate-cal, seal (--dry-run + live), and score."""
    # Build synthetic CME and Crypto panels with an aligned post-cutoff NFP spike + Dec 4 NFP
    nov_nfp = MacroEvent(
        event_id="2026-11-27_NFP",
        event_family="NFP",
        scheduled_utc=datetime(2026, 11, 27, 13, 30, tzinfo=UTC),
        shock_hour=datetime(2026, 11, 27, 13, 0, tzinfo=UTC),
        known_before_utc=datetime(2026, 10, 28, 13, 30, tzinfo=UTC),
        source_ref="BLS 2026",
    )
    cal_path = tmp_path / "calendar.json"
    cal_payload = {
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
            for ev in (nov_nfp, DEC4_NFP)
        ],
    }
    cal_path.write_text(json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8")

    start = datetime(2026, 11, 20, 0, 0, tzinfo=UTC)
    n_hours = 360  # covers Nov 20 through Dec 4 23:00Z (> 168h for full HAR lags & alignment)
    timestamps = [start + timedelta(hours=i) for i in range(n_hours)]
    nov_idx = timestamps.index(nov_nfp.shock_hour)
    dec_idx = timestamps.index(DEC4_NFP.shock_hour)

    frames_by_panel: dict[str, dict[str, pd.DataFrame]] = {}
    for spec in (CME_PANEL_SPEC, CRYPTO_PANEL_SPEC):
        panel_frames: dict[str, pd.DataFrame] = {}
        for sym in spec.symbols:
            series = np.full(n_hours, -6.5, dtype=np.float64)
            series[nov_idx] = -4.0  # > 12x uplift vs calm for ZN=F alignment check
            series[dec_idx] = -4.5  # Dec 4 NFP realized shock
            panel_frames[sym] = _ohlcv_from_log_rv(timestamps, series)
        frames_by_panel[spec.panel_id] = panel_frames

    cache_dir = tmp_path / "cache"
    locks_dir = tmp_path / "locks"

    def feed_factory(panel_id: str) -> InMemoryFeed:
        return InMemoryFeed(frames_by_panel[panel_id])

    # 1. CLI `fetch` for both panels
    rc_fetch = cli_main(
        [
            "fetch",
            "--panel",
            "all",
            "--start",
            start.isoformat(),
            "--end",
            (timestamps[-1] + timedelta(hours=1)).isoformat(),
            "--cache-dir",
            str(cache_dir),
        ],
        clock=FrozenClock(datetime(2026, 12, 4, 12, 30, tzinfo=UTC)),
        feed_factory=feed_factory,
    )
    assert rc_fetch == 0
    cme_cached = load_panel_cache(cache_dir, CME_PANEL_SPEC.panel_id)
    crypto_cached = load_panel_cache(cache_dir, CRYPTO_PANEL_SPEC.panel_id)
    assert cme_cached.spec == CME_PANEL_SPEC
    assert crypto_cached.spec == CRYPTO_PANEL_SPEC
    assert len(cme_cached.timestamps_utc) == n_hours
    assert len(crypto_cached.timestamps_utc) == n_hours

    # 2. CLI `validate-cal` passes on aligned CME panel
    rc_val = cli_main(
        [
            "validate-cal",
            "--calendar",
            str(cal_path),
            "--cache-dir",
            str(cache_dir),
        ]
    )
    assert rc_val == 0

    # And `validate-cal` exits non-zero on a flat (unaligned) CME panel
    bad_cache = tmp_path / "bad_cache"
    flat_cme = _make_panel(
        CME_PANEL_SPEC,
        timestamps,
        {sym: np.full(n_hours, -6.5) for sym in CME_PANEL_SPEC.symbols},
    )
    save_panel_cache(flat_cme, bad_cache)
    rc_val_fail = cli_main(
        [
            "validate-cal",
            "--calendar",
            str(cal_path),
            "--cache-dir",
            str(bad_cache),
        ]
    )
    assert rc_val_fail == 1

    # 3. CLI `seal --dry-run` creates zero lock files
    rc_dry = cli_main(
        [
            "seal",
            "--event",
            "2026-12-04_NFP",
            "--calendar",
            str(cal_path),
            "--panel",
            "all",
            "--targets",
            "log_rv_gk,ilar_gk",
            "--forecaster",
            "fake",
            "--contexts",
            "24,48",
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(locks_dir),
            "--dry-run",
        ],
        clock=FrozenClock(datetime(2026, 12, 4, 12, 45, tzinfo=UTC)),
    )
    assert rc_dry == 0
    assert not locks_dir.exists() or list(locks_dir.glob("*.json")) == []

    # 4. CLI `seal` with --forecaster fake (2 contexts x 2 policies = 4 locks per panel x target)
    # plus --forecaster log_har (1 lock per panel x target) => 5 matched configs total!
    # Verify with a spy ECC/fake run that only >= TIMESFM3_CUTOFF_UTC origins are replayed.
    rc_seal_fake = cli_main(
        [
            "seal",
            "--event",
            "2026-12-04_NFP",
            "--calendar",
            str(cal_path),
            "--panel",
            "all",
            "--targets",
            "log_rv_gk,ilar_gk",
            "--forecaster",
            "fake",
            "--contexts",
            "24,48",
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(locks_dir),
        ],
        clock=FrozenClock(datetime(2026, 12, 4, 12, 45, tzinfo=UTC)),
    )
    assert rc_seal_fake == 0

    rc_seal_har = cli_main(
        [
            "seal",
            "--event",
            "2026-12-04_NFP",
            "--calendar",
            str(cal_path),
            "--panel",
            "all",
            "--targets",
            "log_rv_gk,ilar_gk",
            "--forecaster",
            "log_har",
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(locks_dir),
        ],
        clock=FrozenClock(datetime(2026, 12, 4, 12, 46, tzinfo=UTC)),
    )
    assert rc_seal_har == 0

    # 5 matched configs x 2 panels x 2 targets = 20 lock JSONs + 20 SHA-256 sidecars
    lock_files = sorted(
        p for p in locks_dir.glob("*.json") if not p.name.endswith(".scorecard.json")
    )
    sha_files = sorted(locks_dir.glob("*.sha256"))
    assert len(lock_files) == 20
    assert len(sha_files) == 20
    for lf in lock_files:
        payload = json.loads(lf.read_text(encoding="utf-8"))
        assert payload["horizon_step"] == 2
        assert payload["warmup_used"] is False
        assert datetime.fromisoformat(payload["origin_ts_utc"].replace("Z", "+00:00")) >= (
            TIMESFM3_CUTOFF_UTC
        )

    # 5. CLI `score` across --locks-dir after settlement (14:05Z)
    rc_score = cli_main(
        [
            "score",
            "--locks-dir",
            str(locks_dir),
            "--cache-dir",
            str(cache_dir),
            "--calendar",
            str(cal_path),
        ],
        clock=FrozenClock(datetime(2026, 12, 4, 14, 5, tzinfo=UTC)),
    )
    assert rc_score == 0
    scorecard_files = sorted(locks_dir.glob("*.scorecard.json"))
    assert len(scorecard_files) == 20

    # Tamper one lock and score via --lock -> must exit non-zero!
    victim = lock_files[0]
    victim_bytes = victim.read_bytes()
    victim.write_bytes(victim_bytes.replace(b"\"horizon_step\": 2", b"\"horizon_step\": 3", 1))
    rc_tamper = cli_main(
        [
            "score",
            "--lock",
            str(victim),
            "--cache-dir",
            str(cache_dir),
        ],
        clock=FrozenClock(datetime(2026, 12, 4, 14, 5, tzinfo=UTC)),
    )
    assert rc_tamper == 1


def test_cli_seal_ecc_pure_replays_only_post_cutoff_and_forged_late_lock_rejected(
    tmp_path: Path,
) -> None:
    """Proves ECC-Pure replays ONLY >= 2026-09-01 outcomes and forged late locks fail score_lock."""
    pre_nfp = MacroEvent(
        event_id="2026-08-21_NFP",
        event_family="NFP",
        scheduled_utc=datetime(2026, 8, 21, 12, 30, tzinfo=UTC),
        shock_hour=datetime(2026, 8, 21, 12, 0, tzinfo=UTC),
        known_before_utc=datetime(2026, 7, 22, 12, 30, tzinfo=UTC),
        source_ref="Synthetic Pre-Cutoff",
    )
    post_nfp = MacroEvent(
        event_id="2026-11-06_NFP",
        event_family="NFP",
        scheduled_utc=datetime(2026, 11, 6, 13, 30, tzinfo=UTC),
        shock_hour=datetime(2026, 11, 6, 13, 0, tzinfo=UTC),
        known_before_utc=datetime(2026, 10, 7, 13, 30, tzinfo=UTC),
        source_ref="BLS 2026",
    )
    cal_path = tmp_path / "cal_cutoff.json"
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
                    for ev in (pre_nfp, post_nfp, DEC4_NFP)
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Panel spans pre-cutoff Aug 18 through Dec 4 15:00Z on Crypto 24/7
    start = datetime(2026, 8, 18, 0, 0, tzinfo=UTC)
    end_excl = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)
    n_hours = int((end_excl - start).total_seconds() // 3600)
    timestamps = [start + timedelta(hours=i) for i in range(n_hours)]
    pre_idx = timestamps.index(pre_nfp.shock_hour)
    post_idx = timestamps.index(post_nfp.shock_hour)
    dec_idx = timestamps.index(DEC4_NFP.shock_hour)

    # Pre-cutoff shock is HUGE (+8.0 above calm -7.0 -> +1.0); post-cutoff shock is mild (-6.5).
    log_rv_by_sym: dict[str, np.ndarray] = {}
    for sym in CRYPTO_PANEL_SPEC.symbols:
        arr = np.full(n_hours, -7.0, dtype=np.float64)
        arr[pre_idx] = 1.0  # pre-cutoff extreme residual (+8.0) MUST be ignored by ECC-Pure
        arr[post_idx] = -6.5  # post-cutoff mild residual (+0.5)
        arr[dec_idx] = -6.4
        log_rv_by_sym[sym] = arr

    crypto_panel = _make_panel(CRYPTO_PANEL_SPEC, timestamps, log_rv_by_sym)
    cache_dir = tmp_path / "cache"
    locks_dir = tmp_path / "locks"
    save_panel_cache(crypto_panel, cache_dir)

    rc = cli_main(
        [
            "seal",
            "--event",
            "2026-12-04_NFP",
            "--calendar",
            str(cal_path),
            "--panel",
            "crypto",
            "--targets",
            "log_rv_gk",
            "--forecaster",
            "fake",
            "--contexts",
            "24",
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(locks_dir),
        ],
        clock=FrozenClock(datetime(2026, 12, 4, 12, 45, tzinfo=UTC)),
    )
    assert rc == 0

    native_path = (
        locks_dir
        / "2026-12-04_NFP__crypto_24x7__log_rv_gk__fake_mv_t3__ctx24__native__h2.json"
    )
    ecc_path = (
        locks_dir
        / "2026-12-04_NFP__crypto_24x7__log_rv_gk__fake_mv_t3__ctx24__ecc_pure__h2.json"
    )
    native_data = json.loads(native_path.read_text(encoding="utf-8"))
    ecc_data = json.loads(ecc_path.read_text(encoding="utf-8"))
    native_q90 = native_data["predictions"]["BTCUSDT"]["q90"]
    ecc_q90 = ecc_data["predictions"]["BTCUSDT"]["q90"]

    # FakeForecaster predicts q90_raw = -7.0 + 0.05 + 0.40 = -6.55 at h=2.
    # Post-cutoff post_nfp (-6.50) gives exact h=2 residual +0.05 -> ECC-Pure shift = +0.05.
    # Pre-cutoff pre_nfp (+1.00, residual +7.55) MUST be excluded; zero replay would give +0.00.
    assert native_q90 == pytest.approx(-6.55, abs=1e-9)
    assert ecc_q90 == pytest.approx(native_q90 + 0.05, abs=1e-9)
    assert ecc_q90 != native_q90

    # Even if an attacker re-hashes a forged lock with sealed_at >= target_hour, score_lock rejects!
    forged_data = json.loads(native_path.read_text(encoding="utf-8"))
    forged_data["sealed_at_utc"] = "2026-12-04T13:05:00Z"  # after 13:00Z target bar open!
    forged_bytes = (
        json.dumps(forged_data, sort_keys=True, indent=2, separators=(",", ": ")) + "\n"
    ).encode("utf-8")
    forged_path = tmp_path / "forged" / native_path.name
    forged_path.parent.mkdir(parents=True, exist_ok=True)
    forged_path.write_bytes(forged_bytes)
    forged_sha = hashlib.sha256(forged_bytes).hexdigest()
    (forged_path.parent / f"{forged_path.stem}.sha256").write_text(
        f"{forged_sha}  {forged_path.name}\n",
        encoding="utf-8",
    )

    with pytest.raises(TamperedLockError):
        score_lock(
            forged_path,
            panel=crypto_panel,
            clock=FrozenClock(datetime(2026, 12, 4, 14, 5, tzinfo=UTC)),
        )


def test_cli_seal_truncate_and_record_on_post_cutoff_panel(tmp_path: Path) -> None:
    """Seals cleanly with --underfill-policy truncate_and_record when panel starts >= 2026-09-01."""
    post_nfp = MacroEvent(
        event_id="2026-11-06_NFP",
        event_family="NFP",
        scheduled_utc=datetime(2026, 11, 6, 13, 30, tzinfo=UTC),
        shock_hour=datetime(2026, 11, 6, 13, 0, tzinfo=UTC),
        known_before_utc=datetime(2026, 10, 7, 13, 30, tzinfo=UTC),
        source_ref="BLS 2026",
    )
    cal_path = tmp_path / "cal_post.json"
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
                    for ev in (post_nfp, DEC4_NFP)
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # First bar is strictly post-cutoff (2026-12-02T03:00Z >= 2026-09-01T00:00Z) with 60 bars
    # (< calm_sample_size=80 and < context_len=2048), so EventAnchorGrid deterministically visits
    # ts[0] unless _replay_start_for_panel clamps replay_start >= ts[0] + 1h.
    start = datetime(2026, 12, 2, 3, 0, tzinfo=UTC)
    end_excl = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)
    n_hours = int((end_excl - start).total_seconds() // 3600)
    timestamps = [start + timedelta(hours=i) for i in range(n_hours)]

    log_rv_by_sym: dict[str, np.ndarray] = {
        sym: np.full(n_hours, -7.0, dtype=np.float64) for sym in CRYPTO_PANEL_SPEC.symbols
    }

    crypto_panel = _make_panel(CRYPTO_PANEL_SPEC, timestamps, log_rv_by_sym)
    cache_dir = tmp_path / "cache"
    locks_dir = tmp_path / "locks"
    save_panel_cache(crypto_panel, cache_dir)

    rc = cli_main(
        [
            "seal",
            "--event",
            "2026-12-04_NFP",
            "--calendar",
            str(cal_path),
            "--panel",
            "crypto",
            "--targets",
            "log_rv_gk",
            "--forecaster",
            "fake",
            "--contexts",
            "2048",
            "--underfill-policy",
            "truncate_and_record",
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(locks_dir),
        ],
        clock=FrozenClock(datetime(2026, 12, 4, 12, 45, tzinfo=UTC)),
    )
    assert rc == 0

    lock_files = sorted(
        p for p in locks_dir.glob("*.json") if not p.name.endswith(".scorecard.json")
    )
    assert len(lock_files) == 2
    for lf in lock_files:
        payload = json.loads(lf.read_text(encoding="utf-8"))
        assert payload["underfilled"] is True
        assert payload["horizon_step"] == 2


def test_cli_seal_horizon_aligned_replay_offsets_and_fast_locks_first(tmp_path: Path) -> None:
    """Verifies ECC-Pure queries only -(h-1) shock offset and fast locks seal before replay."""
    post_nfp = MacroEvent(
        event_id="2026-11-06_NFP",
        event_family="NFP",
        scheduled_utc=datetime(2026, 11, 6, 13, 30, tzinfo=UTC),
        shock_hour=datetime(2026, 11, 6, 13, 0, tzinfo=UTC),
        known_before_utc=datetime(2026, 10, 7, 13, 30, tzinfo=UTC),
        source_ref="BLS 2026",
    )
    cal_path = tmp_path / "cal_order.json"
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
                    for ev in (post_nfp, DEC4_NFP)
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    start = datetime(2026, 10, 20, 0, 0, tzinfo=UTC)
    end_excl = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)
    n_hours = int((end_excl - start).total_seconds() // 3600)
    timestamps = [start + timedelta(hours=i) for i in range(n_hours)]
    post_idx = timestamps.index(post_nfp.shock_hour)

    log_rv_by_sym: dict[str, np.ndarray] = {}
    for sym in CRYPTO_PANEL_SPEC.symbols:
        arr = np.full(n_hours, -7.0, dtype=np.float64)
        arr[post_idx] = -6.5
        log_rv_by_sym[sym] = arr

    crypto_panel = _make_panel(CRYPTO_PANEL_SPEC, timestamps, log_rv_by_sym)
    cache_dir = tmp_path / "cache"
    locks_dir = tmp_path / "locks"
    save_panel_cache(crypto_panel, cache_dir)

    live_origin_ts = DEC4_NFP.shock_hour - timedelta(hours=1)
    call_log: list[tuple[str, list[datetime], list[str]]] = []

    class _SpyForecaster:
        def __init__(self, key: str, inner: FakeForecaster) -> None:
            self._key = key
            self._inner = inner

        @property
        def name(self) -> str:
            return self._inner.name

        @property
        def license_tag(self) -> LicenseTag:
            return self._inner.license_tag

        def forecast_batch(
            self,
            windows: list,
            *,
            quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
        ) -> list[ForecastBundle]:
            existing_locks = (
                sorted(p.name for p in locks_dir.glob("*.json")) if locks_dir.exists() else []
            )
            call_log.append((self._key, [w.origin_ts for w in windows], existing_locks))
            return self._inner.forecast_batch(windows, quantiles=quantiles)

    def forecaster_factory(key: str) -> _SpyForecaster:
        if key == "timesfm3":
            return _SpyForecaster(
                key,
                FakeForecaster(name="timesfm3_mv", license_tag="NON_COMMERCIAL_RESEARCH_ONLY"),
            )
        if key == "log_har":
            return _SpyForecaster(
                key,
                FakeForecaster(name="log_har_hod_cal", license_tag="APACHE_2_0"),
            )
        return _SpyForecaster(key, FakeForecaster(name="fake_mv_t3", license_tag="APACHE_2_0"))

    rc = cli_main(
        [
            "seal",
            "--event",
            "2026-12-04_NFP",
            "--calendar",
            str(cal_path),
            "--panel",
            "crypto",
            "--targets",
            "log_rv_gk",
            "--forecaster",
            "all",
            "--contexts",
            "24",
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(locks_dir),
        ],
        clock=FrozenClock(datetime(2026, 12, 4, 12, 45, tzinfo=UTC)),
        forecaster_factory=forecaster_factory,
    )
    assert rc == 0

    # Collect all replay origins queried by timesfm3 (< live_origin_ts)
    replay_calls = [
        (key, origins, existing)
        for key, origins, existing in call_log
        if key == "timesfm3" and any(ts < live_origin_ts for ts in origins)
    ]
    assert replay_calls, "Expected ECC-Pure replay forecast_batch calls"

    all_replay_origins = {ts for _, origins, _ in replay_calls for ts in origins}
    # (a) Only -(h-1) = -1h offset before post_nfp is queried; 0, +1, +2 post-shock neighbors absent
    assert post_nfp.shock_hour - timedelta(hours=1) in all_replay_origins
    assert post_nfp.shock_hour not in all_replay_origins
    assert post_nfp.shock_hour + timedelta(hours=1) not in all_replay_origins
    assert post_nfp.shock_hour + timedelta(hours=2) not in all_replay_origins

    # (b) Before the very first ECC-Pure replay call begins, BOTH log_har and timesfm3 native
    # locks must ALREADY be written on disk!
    first_replay_existing = replay_calls[0][2]
    assert any(
        "log_har_hod_cal" in name and "__native__h2.json" in name
        for name in first_replay_existing
    )
    assert any("timesfm3_mv__ctx24__native__h2.json" in name for name in first_replay_existing)
    assert not any("__ecc_pure__h2.json" in name for name in first_replay_existing)

    # All 3 locks present on disk at completion (log_har native, timesfm3 native, timesfm3 ecc_pure)
    final_locks = sorted(p.name for p in locks_dir.glob("*.json"))
    assert len(final_locks) == 3
    assert any("timesfm3_mv__ctx24__ecc_pure__h2.json" in name for name in final_locks)


def test_cli_seal_max_ffill_bars_default_168_and_strict_override(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Item 1: seal handles a 30-bar gap with default --max-ffill-bars 168 and fails at 24."""
    # Strict ExperimentCellSpec default (24) remains completely untouched
    assert (
        ExperimentCellSpec(
            panel_id=CME_PANEL_SPEC.panel_id,
            target="ilar_gk",
            context_len=64,
            horizon=4,
            encoder=BinarySpikeEncoder(),
        ).max_ffill_bars
        == 24
    )

    cal_path = tmp_path / "cal_ffill.json"
    cal_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "events": [
                    {
                        "event_id": DEC4_NFP.event_id,
                        "event_family": DEC4_NFP.event_family,
                        "scheduled_utc": DEC4_NFP.scheduled_utc.isoformat().replace("+00:00", "Z"),
                        "shock_hour": DEC4_NFP.shock_hour.isoformat().replace("+00:00", "Z"),
                        "known_before_utc": DEC4_NFP.known_before_utc.isoformat().replace(
                            "+00:00", "Z"
                        ),
                        "source_ref": DEC4_NFP.source_ref,
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 80 hourly bars ending at 2026-12-04T15:00Z with a 30-bar ZERO_VOLUME outage on NG=F
    end_excl = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)
    n_hours = 80
    start = end_excl - timedelta(hours=n_hours)
    timestamps = [start + timedelta(hours=i) for i in range(n_hours)]

    log_rv_by_sym = {
        sym: np.full(n_hours, -6.5, dtype=np.float64) for sym in CME_PANEL_SPEC.symbols
    }
    ng_vols = np.full(n_hours, 10_000.0, dtype=np.float64)
    ng_vols[20:50] = 0.0  # 30 consecutive ZERO_VOLUME bars (> 24, <= 168)

    gap_panel = _make_panel(
        CME_PANEL_SPEC,
        timestamps,
        log_rv_by_sym,
        volumes_by_symbol={"NG=F": ng_vols},
    )
    cache_dir = tmp_path / "cache"
    save_panel_cache(gap_panel, cache_dir)
    seal_clock = FrozenClock(datetime(2026, 12, 4, 12, 45, tzinfo=UTC))

    # 1. Explicit --max-ffill-bars 24 fails cleanly with exit code 1 on the 30-bar gap
    rc_strict = cli_main(
        [
            "seal",
            "--event",
            "2026-12-04_NFP",
            "--calendar",
            str(cal_path),
            "--panel",
            "cme",
            "--targets",
            "ilar_gk",
            "--forecaster",
            "fake",
            "--contexts",
            "64",
            "--max-ffill-bars",
            "24",
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(tmp_path / "locks_strict"),
        ],
        clock=seal_clock,
    )
    assert rc_strict == 1
    assert "ERROR:" in capsys.readouterr().err

    # 2. Default --max-ffill-bars (168) succeeds cleanly on the exact same 30-bar gap
    locks_default = tmp_path / "locks_default"
    rc_default = cli_main(
        [
            "seal",
            "--event",
            "2026-12-04_NFP",
            "--calendar",
            str(cal_path),
            "--panel",
            "cme",
            "--targets",
            "ilar_gk",
            "--forecaster",
            "fake",
            "--contexts",
            "64",
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(locks_default),
        ],
        clock=seal_clock,
    )
    assert rc_default == 0
    _ = capsys.readouterr()
    sealed_files = sorted(locks_default.glob("*.json"))
    assert len(sealed_files) == 2

    # 3. Negative --max-ffill-bars fails cleanly with exit code 1
    rc_neg = cli_main(
        [
            "seal",
            "--event",
            "2026-12-04_NFP",
            "--calendar",
            str(cal_path),
            "--panel",
            "cme",
            "--max-ffill-bars",
            "-1",
            "--dry-run",
        ],
        clock=seal_clock,
    )
    assert rc_neg == 1
    assert "--max-ffill-bars" in capsys.readouterr().err

