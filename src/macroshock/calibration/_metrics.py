"""Exact probabilistic evaluation metrics, Wilson 95% CI, and RegimeMixingError guard."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from macroshock.calibration._engine import (
    EVENT_PRECEDENCE,
    CalibratedRun,
    _build_calendar_index,
    _build_panel_time_index,
    _datetime_to_exact_epoch_s,
    _dt64_to_utc_datetime,
    _invalid_hygiene_bits,
    _resolve_regime_bucket_indexed,
)
from macroshock.calibration._policies import _find_quantile_index
from macroshock.market_panel import (
    TIMESFM3_CUTOFF_UTC,
    LeakageRegime,
    MacroCalendar,
    PanelDataset,
    TargetKind,
)

_Z_975: float = 1.959963984540054
_WINKLER_ALPHA_80: float = 0.20
_PRECEDENCE_RANK: Mapping[str, int] = {
    bucket: rank for rank, bucket in enumerate(EVENT_PRECEDENCE)
}


class RegimeMixingError(ValueError):
    """Raised when evaluate() receives bundles spanning mixed LeakageRegimes."""


@dataclass(frozen=True)
class RegimeMetrics:
    """Aggregate quantile calibration and sharpness metrics over a scored slice."""

    n: int
    mae: float
    pinball_q90: float
    mean_pinball: float
    winkler_80: float
    cov_q90: float
    wilson_ci_95: tuple[float, float]
    width_q90_q50: float
    width_q90_q10: float


@dataclass(frozen=True)
class EvaluationReport:
    """Auditable regime-quarantined evaluation report for one CalibratedRun."""

    panel_id: str
    target_kind: TargetKind
    forecaster_name: str
    policy_name: str
    leakage_regime: LeakageRegime
    warmup_before_utc: datetime | None
    horizon_step: int
    excluded_bars_count: int
    by_regime: Mapping[str, RegimeMetrics]
    by_asset: Mapping[str, RegimeMetrics]
    negative_control_summary: Mapping[str, RegimeMetrics]


@dataclass(frozen=True)
class _ScoredObservation:
    """Single hygiene-valid scored (asset, target_hour) tuple."""

    y: float
    q10: float
    q50: float
    q90: float
    mean_pinball: float


def pinball_loss(y: float, q_hat: float, tau: float) -> float:
    """Exact quantile pinball (tick) loss max(tau*(y - q), (tau - 1)*(y - q))."""
    if not (0.0 < tau < 1.0):
        raise ValueError(f"tau must be strictly in (0, 1), got {tau!r}")
    err = y - q_hat
    return max(tau * err, (tau - 1.0) * err)


def winkler_score(
    y: float,
    lower: float,
    upper: float,
    *,
    alpha: float = _WINKLER_ALPHA_80,
) -> float:
    """Exact central (1 - alpha) interval Winkler score."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}")
    penalty = 2.0 / alpha
    score = upper - lower
    if y < lower:
        score += penalty * (lower - y)
    elif y > upper:
        score += penalty * (y - upper)
    return score


def wilson_ci_95(hits: int, total: int) -> tuple[float, float]:
    """Exact two-sided 95% Wilson score confidence interval for binomial coverage."""
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total!r}")
    if total == 0:
        return (math.nan, math.nan)
    if not (0 <= hits <= total):
        raise ValueError(f"hits ({hits}) must be in [0, total={total}]")
    p = hits / total
    z2 = _Z_975 * _Z_975
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    radicand = (p * (1.0 - p)) / total + z2 / (4.0 * total * total)
    half = (_Z_975 / denom) * math.sqrt(max(0.0, radicand))
    return (max(0.0, center - half), min(1.0, center + half))


def _summarize_observations(observations: Sequence[_ScoredObservation]) -> RegimeMetrics:
    n = len(observations)
    if n == 0:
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

    abs_errs = [abs(obs.y - obs.q50) for obs in observations]
    pb90s = [pinball_loss(obs.y, obs.q90, 0.90) for obs in observations]
    mean_pbs = [obs.mean_pinball for obs in observations]
    winklers = [
        winkler_score(obs.y, obs.q10, obs.q90, alpha=_WINKLER_ALPHA_80) for obs in observations
    ]
    w90_50s = [obs.q90 - obs.q50 for obs in observations]
    w90_10s = [obs.q90 - obs.q10 for obs in observations]
    hits = sum(1 for obs in observations if obs.y <= obs.q90)

    return RegimeMetrics(
        n=n,
        mae=math.fsum(abs_errs) / n,
        pinball_q90=math.fsum(pb90s) / n,
        mean_pinball=math.fsum(mean_pbs) / n,
        winkler_80=math.fsum(winklers) / n,
        cov_q90=hits / n,
        wilson_ci_95=wilson_ci_95(hits, n),
        width_q90_q50=math.fsum(w90_50s) / n,
        width_q90_q10=math.fsum(w90_10s) / n,
    )


def _resolve_report_leakage_regime(
    calibrated_run: CalibratedRun,
    *,
    allow_mixed_regimes: bool,
) -> LeakageRegime:
    observed_regimes = {cb.forecast.leakage_regime for cb in calibrated_run.bundles}
    if len(observed_regimes) > 1:
        if not allow_mixed_regimes:
            sorted_regimes = ", ".join(sorted(observed_regimes))
            raise RegimeMixingError(
                f"CalibratedRun mixes incompatible LeakageRegimes ({sorted_regimes}); "
                "separate pre-cutoff and strict post-cutoff runs or pass allow_mixed_regimes=True."
            )
        if "PRE_CUTOFF_CONTAMINATION_FLAGGED" in observed_regimes:
            return "PRE_CUTOFF_CONTAMINATION_FLAGGED"
        if "STRICT_POST_CUTOFF" in observed_regimes:
            return "STRICT_POST_CUTOFF"
        return "LIVE_PREREGISTERED"

    if len(observed_regimes) == 1:
        return next(iter(observed_regimes))

    # Empty CalibratedRun.bundles: infer regime deterministically from warmup cutoff or source run.
    if (
        calibrated_run.warmup_before_utc is not None
        and calibrated_run.warmup_before_utc >= TIMESFM3_CUTOFF_UTC
    ):
        return "STRICT_POST_CUTOFF"
    source_regimes = {b.leakage_regime for b in calibrated_run.forecast_run.bundles}
    if len(source_regimes) == 1:
        return next(iter(source_regimes))
    if "PRE_CUTOFF_CONTAMINATION_FLAGGED" in source_regimes:
        return "PRE_CUTOFF_CONTAMINATION_FLAGGED"
    return "STRICT_POST_CUTOFF"


def evaluate(
    calibrated_run: CalibratedRun,
    *,
    panel: PanelDataset,
    calendar: MacroCalendar,
    horizon_step: int = 1,
    allow_mixed_regimes: bool = False,
) -> EvaluationReport:
    """Evaluate a CalibratedRun at a fixed horizon_step with strict regime & hygiene guards."""
    if (
        isinstance(horizon_step, bool)
        or not isinstance(horizon_step, int)
        or horizon_step < 1
    ):
        raise ValueError(f"horizon_step must be an int >= 1, got {horizon_step!r}")
    if not isinstance(allow_mixed_regimes, bool):
        raise ValueError(
            f"allow_mixed_regimes must be a bool, got {allow_mixed_regimes!r}"
        )

    target_kind = calibrated_run.forecast_run.spec.target
    if calibrated_run.forecast_run.spec.panel_id != panel.spec.panel_id:
        raise ValueError(
            f"CalibratedRun panel_id ({calibrated_run.forecast_run.spec.panel_id!r}) "
            f"does not match panel.spec.panel_id ({panel.spec.panel_id!r})"
        )
    if target_kind not in panel.targets:
        raise ValueError(f"Target {target_kind!r} not found in panel {panel.spec.panel_id!r}")

    leakage_regime = _resolve_report_leakage_regime(
        calibrated_run,
        allow_mixed_regimes=allow_mixed_regimes,
    )

    ts_to_pos = _build_panel_time_index(panel)
    symbol_to_idx = {sym: idx for idx, sym in enumerate(panel.spec.symbols)}
    cal_index = _build_calendar_index(calendar)
    target_matrix = panel.targets[target_kind]
    invalid_bits = int(_invalid_hygiene_bits(target_kind))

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

    calm_obs: list[_ScoredObservation] = []
    all_shocks_obs: list[_ScoredObservation] = []
    family_obs: dict[str, list[_ScoredObservation]] = {}

    asset_all_obs: dict[str, list[_ScoredObservation]] = {sym: [] for sym in panel.spec.symbols}
    asset_shock_obs: dict[str, list[_ScoredObservation]] = {sym: [] for sym in panel.spec.symbols}
    asset_calm_obs: dict[str, list[_ScoredObservation]] = {sym: [] for sym in panel.spec.symbols}

    neg_ctrl_family_obs: dict[str, list[_ScoredObservation]] = {
        fam: [] for fam in panel.spec.negative_controls
    }
    neg_ctrl_pair_obs: dict[tuple[str, str], list[_ScoredObservation]] = {
        (fam, sym): []
        for fam, syms in panel.spec.negative_controls.items()
        for sym in syms
    }

    excluded_bars_count = 0
    h_idx = horizon_step - 1

    for cb in calibrated_run.bundles:
        fb = cb.forecast
        if fb.panel_id != panel.spec.panel_id:
            raise ValueError(
                f"Bundle panel_id ({fb.panel_id!r}) does not match "
                f"panel.spec.panel_id ({panel.spec.panel_id!r})"
            )
        if fb.target_kind != target_kind:
            raise ValueError(
                f"Bundle target_kind ({fb.target_kind!r}) does not match "
                f"run target_kind ({target_kind!r})"
            )
        if horizon_step > len(fb.target_hours):
            raise ValueError(
                f"Requested horizon_step={horizon_step} exceeds bundle horizon "
                f"{len(fb.target_hours)} at origin_ts={fb.origin_ts.isoformat()}"
            )
        missing_syms = [s for s in fb.symbols if s not in symbol_to_idx]
        if missing_syms:
            raise ValueError(
                f"Bundle symbols {missing_syms} not present in panel {panel.spec.panel_id!r}"
            )

        q10_idx = _find_quantile_index(fb.quantiles, 0.10)
        q50_idx = _find_quantile_index(fb.quantiles, 0.50)
        q90_idx = _find_quantile_index(fb.quantiles, 0.90)
        quantiles_arr = np.asarray(fb.quantiles, dtype=np.float64)

        target_dt = _dt64_to_utc_datetime(fb.target_hours[h_idx])
        epoch_s = _datetime_to_exact_epoch_s(target_dt)
        pos = None if epoch_s is None else ts_to_pos.get(epoch_s)
        if pos is None:
            excluded_bars_count += len(fb.symbols)
            continue

        # Ex-post evaluation classifies each target bar by its realized calendar regime.
        regime = _resolve_regime_bucket_indexed(target_dt, cal_index, origin_ts=None)
        is_shock = regime != "CALM"

        for a_idx, sym in enumerate(fb.symbols):
            p_idx = symbol_to_idx[sym]
            y = float(target_matrix[p_idx, pos])
            flag = int(panel.hygiene[p_idx, pos])
            if ((flag & invalid_bits) != 0) or not math.isfinite(y):
                excluded_bars_count += 1
                continue

            q_vec = cb.calibrated_values[a_idx, h_idx, :]
            errs = y - q_vec
            pb_all = np.maximum(quantiles_arr * errs, (quantiles_arr - 1.0) * errs)
            obs = _ScoredObservation(
                y=y,
                q10=float(q_vec[q10_idx]),
                q50=float(q_vec[q50_idx]),
                q90=float(q_vec[q90_idx]),
                mean_pinball=float(np.mean(pb_all)),
            )

            asset_all_obs[sym].append(obs)
            if is_shock:
                all_shocks_obs.append(obs)
                family_obs.setdefault(regime, []).append(obs)
                asset_shock_obs[sym].append(obs)
                pair_key = (regime, sym)
                if pair_key in neg_ctrl_pair_obs:
                    neg_ctrl_family_obs[regime].append(obs)
                    neg_ctrl_pair_obs[pair_key].append(obs)
            else:
                calm_obs.append(obs)
                asset_calm_obs[sym].append(obs)

    by_regime: dict[str, RegimeMetrics] = {
        "CALM": _summarize_observations(calm_obs),
        "ALL_SHOCKS": _summarize_observations(all_shocks_obs),
    }
    ordered_families = sorted(
        family_obs,
        key=lambda fam: (_PRECEDENCE_RANK.get(fam, len(EVENT_PRECEDENCE)), fam),
    )
    for fam in ordered_families:
        by_regime[fam] = _summarize_observations(family_obs[fam])

    by_asset: dict[str, RegimeMetrics] = {}
    for sym in panel.spec.symbols:
        by_asset[sym] = _summarize_observations(asset_all_obs[sym])
        by_asset[f"{sym}::ALL_SHOCKS"] = _summarize_observations(asset_shock_obs[sym])
        by_asset[f"{sym}::CALM"] = _summarize_observations(asset_calm_obs[sym])

    negative_control_summary: dict[str, RegimeMetrics] = {}
    for fam, control_syms in panel.spec.negative_controls.items():
        negative_control_summary[fam] = _summarize_observations(neg_ctrl_family_obs[fam])
        for sym in control_syms:
            negative_control_summary[f"{fam}::{sym}"] = _summarize_observations(
                neg_ctrl_pair_obs[(fam, sym)]
            )

    return EvaluationReport(
        panel_id=panel.spec.panel_id,
        target_kind=target_kind,
        forecaster_name=calibrated_run.forecast_run.forecaster_name,
        policy_name=calibrated_run.policy_name,
        leakage_regime=leakage_regime,
        warmup_before_utc=calibrated_run.warmup_before_utc,
        horizon_step=horizon_step,
        excluded_bars_count=excluded_bars_count,
        by_regime=by_regime,
        by_asset=by_asset,
        negative_control_summary=negative_control_summary,
    )
