"""Publication-grade regime-quarantined Markdown tables, JSON persistence, and Agg figures.

Enforces ADR-0003 by strictly partitioning STRICT_POST_CUTOFF, PRE_CUTOFF_CONTAMINATION_FLAGGED,
and LIVE_PREREGISTERED EvaluationReports across both rendered Markdown sections and matplotlib
figures. Imports matplotlib strictly lazily inside generate_figures() via the OO Figure +
FigureCanvasAgg API so Tier-1 CI has zero GUI or pyplot overhead.
"""

from __future__ import annotations

import io
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from macroshock.calibration import EVENT_PRECEDENCE, EvaluationReport, RegimeMetrics
from macroshock.market_panel import LeakageRegime, TargetKind
from macroshock.preregister._crypto import (
    atomic_write_bytes_replace,
    canonical_json_bytes,
    format_utc_iso,
    parse_utc_iso,
)

REPORTS_SCHEMA_VERSION: str = "1.0"

EXPECTED_FIGURE_FILENAMES: tuple[str, ...] = (
    "context_scaling.png",
    "binary_vs_ramp.png",
    "calibration_tradeoff.png",
    "negative_control_heatmap.png",
)

_REGIME_ORDER: tuple[LeakageRegime, ...] = (
    "STRICT_POST_CUTOFF",
    "PRE_CUTOFF_CONTAMINATION_FLAGGED",
    "LIVE_PREREGISTERED",
)

REGIME_SECTION_HEADERS: Mapping[LeakageRegime, str] = {
    "STRICT_POST_CUTOFF": "Strict Post-Cutoff (>= 2026-09-01 UTC)",
    "PRE_CUTOFF_CONTAMINATION_FLAGGED": "Pre-Cutoff Contamination-Flagged (< 2026-09-01 UTC)",
    "LIVE_PREREGISTERED": "Live Preregistered",
}

_VALID_LEAKAGE_REGIMES: frozenset[str] = frozenset(_REGIME_ORDER)
_VALID_TARGETS: frozenset[str] = frozenset(
    {"log_rv_gk", "log_rv_parkinson", "ilar_gk", "ilar_parkinson"}
)
_PRECEDENCE_RANK: Mapping[str, int] = {
    fam: idx for idx, fam in enumerate(EVENT_PRECEDENCE)
}
_CTX_RE: re.Pattern[str] = re.compile(
    r"(?:(?:^|[^a-z0-9])ctx|@)(\d+)(?:$|[^a-z0-9])", re.IGNORECASE
)
_TOKEN_SPLIT_RE: re.Pattern[str] = re.compile(r"[^a-z0-9]+")
_NON_TIMESFM3_BASELINE_PREFIXES: tuple[str, ...] = (
    "log_har",
    "quantile_reg",
    "lgbm",
    "lightgbm",
    "timesfm25",
    "chronos2",
)
_REQUIRED_REPORT_FIELDS: tuple[str, ...] = (
    "panel_id",
    "target_kind",
    "forecaster_name",
    "policy_name",
    "leakage_regime",
    "horizon_step",
    "excluded_bars_count",
    "by_regime",
    "by_asset",
    "negative_control_summary",
)
_REQUIRED_METRIC_FIELDS: tuple[str, ...] = (
    "n",
    "mae",
    "pinball_q90",
    "mean_pinball",
    "winkler_80",
    "cov_q90",
    "wilson_ci_95",
    "width_q90_q50",
    "width_q90_q10",
)
_ENCODING_ORDER: tuple[str, ...] = ("Univariate", "HoD-only", "Binary 0/1", "Signed Ramp")
_ENCODING_PRIORITY: Mapping[str, int] = {
    "Binary 0/1": 0,
    "Signed Ramp": 1,
    "HoD-only": 2,
    "Univariate": 3,
}

# Colorblind-safe Okabe-Ito / Paul Tol scientific palette (8 distinct colors for max_series=8)
_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#4D4D4D",
    "#117733",
)

_POLICY_STYLE: Mapping[str, tuple[str, str]] = {
    "Native": ("#4D4D4D", "o"),
    "ACI": ("#E69F00", "s"),
    "VCPI": ("#56B4E9", "^"),
    "ECC-Pure": ("#009E73", "D"),
    "ECC-Warmed (pre-cutoff warmup sensitivity)": ("#CC79A7", "P"),
}


def format_policy_label(report: EvaluationReport) -> str:
    """Return canonical policy label distinguishing ECC-Pure vs ECC-Warmed sensitivity."""
    raw = report.policy_name.strip()
    lower = raw.lower()

    if lower == "native":
        base = "Native"
    elif lower == "aci":
        base = "ACI"
    elif lower == "vcpi":
        base = "VCPI"
    elif lower.startswith("ecc"):
        base = "ECC-Warmed" if report.warmup_before_utc is not None else "ECC-Pure"
    else:
        base = raw

    if report.warmup_before_utc is not None:
        return f"{base} (pre-cutoff warmup sensitivity)"
    return base


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _fmt_pct(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    return f"{value * 100.0:.1f}%"


def _fmt_wilson_ci(bounds: tuple[float, float]) -> str:
    lo, hi = bounds
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "n/a"
    return f"[{lo * 100.0:.1f}%, {hi * 100.0:.1f}%]"


def _fmt_float(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    return f"{value:.4f}"


def _json_float(value: float) -> float | None:
    val = float(value)
    return val if math.isfinite(val) else None


def _reject_nonstandard_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric token {token!r} is not allowed")


def _parse_json_float(value: Any, field_name: str) -> float:
    if value is None:
        return math.nan
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field_name} must be a finite number or null, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite or null, got {value!r}")
    return val


def _require_nonempty_str(entry: Mapping[str, Any], field: str, ctx: str) -> str:
    if field not in entry:
        raise ValueError(f"{ctx} missing required field {field!r}")
    val = entry[field]
    if not isinstance(val, str) or not val:
        raise ValueError(f"{ctx}.{field} must be a non-empty string, got {val!r}")
    return val


def _serialize_metrics(metrics: RegimeMetrics) -> dict[str, Any]:
    return {
        "n": int(metrics.n),
        "mae": _json_float(metrics.mae),
        "pinball_q90": _json_float(metrics.pinball_q90),
        "mean_pinball": _json_float(metrics.mean_pinball),
        "winkler_80": _json_float(metrics.winkler_80),
        "cov_q90": _json_float(metrics.cov_q90),
        "wilson_ci_95": [
            _json_float(metrics.wilson_ci_95[0]),
            _json_float(metrics.wilson_ci_95[1]),
        ],
        "width_q90_q50": _json_float(metrics.width_q90_q50),
        "width_q90_q10": _json_float(metrics.width_q90_q10),
    }


def _deserialize_metrics(raw: Any, ctx: str) -> RegimeMetrics:
    if not isinstance(raw, dict):
        raise ValueError(f"{ctx} must be a JSON object, got {type(raw).__name__}")
    for field in _REQUIRED_METRIC_FIELDS:
        if field not in raw:
            raise ValueError(f"{ctx} missing required field {field!r}")
    n_raw = raw["n"]
    if isinstance(n_raw, bool) or not isinstance(n_raw, int) or n_raw < 0:
        raise ValueError(f"{ctx}.n must be an int >= 0, got {n_raw!r}")
    ci_raw = raw["wilson_ci_95"]
    if not isinstance(ci_raw, list) or len(ci_raw) != 2:
        raise ValueError(f"{ctx}.wilson_ci_95 must be a 2-element list, got {ci_raw!r}")
    ci_lo = _parse_json_float(ci_raw[0], f"{ctx}.wilson_ci_95[0]")
    ci_hi = _parse_json_float(ci_raw[1], f"{ctx}.wilson_ci_95[1]")
    return RegimeMetrics(
        n=n_raw,
        mae=_parse_json_float(raw["mae"], f"{ctx}.mae"),
        pinball_q90=_parse_json_float(raw["pinball_q90"], f"{ctx}.pinball_q90"),
        mean_pinball=_parse_json_float(raw["mean_pinball"], f"{ctx}.mean_pinball"),
        winkler_80=_parse_json_float(raw["winkler_80"], f"{ctx}.winkler_80"),
        cov_q90=_parse_json_float(raw["cov_q90"], f"{ctx}.cov_q90"),
        wilson_ci_95=(ci_lo, ci_hi),
        width_q90_q50=_parse_json_float(raw["width_q90_q50"], f"{ctx}.width_q90_q50"),
        width_q90_q10=_parse_json_float(raw["width_q90_q10"], f"{ctx}.width_q90_q10"),
    )


def _validate_and_partition_by_regime(
    reports: Mapping[str, EvaluationReport],
) -> dict[LeakageRegime, list[tuple[str, EvaluationReport]]]:
    """Partition reports strictly by LeakageRegime so incompatible regimes are never pooled."""
    buckets: dict[LeakageRegime, list[tuple[str, EvaluationReport]]] = {
        regime: [] for regime in _REGIME_ORDER
    }
    for key, report in reports.items():
        if report.leakage_regime not in _VALID_LEAKAGE_REGIMES:
            raise ValueError(
                f"Report {key!r} has unsupported leakage_regime {report.leakage_regime!r}"
            )
        buckets[report.leakage_regime].append((key, report))

    for regime in _REGIME_ORDER:
        buckets[regime].sort(
            key=lambda item: (
                item[1].panel_id,
                item[1].target_kind,
                item[1].horizon_step,
                item[0],
            )
        )
    return buckets


def _render_md_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_escape_md(cell) for cell in row) + " |")
    return "\n".join(lines)


def _metrics_row_cells(metrics: RegimeMetrics | None) -> tuple[str, ...]:
    if metrics is None:
        return ("0", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a")
    return (
        str(metrics.n),
        _fmt_pct(metrics.cov_q90),
        _fmt_wilson_ci(metrics.wilson_ci_95),
        _fmt_float(metrics.pinball_q90),
        _fmt_float(metrics.mean_pinball),
        _fmt_float(metrics.winkler_80),
        _fmt_float(metrics.mae),
        _fmt_float(metrics.width_q90_q50),
        _fmt_float(metrics.width_q90_q10),
    )


def render_markdown_tables(reports: Mapping[str, EvaluationReport]) -> str:
    """Render regime-quarantined publication Markdown tables from EvaluationReports.

    Enforces ADR-0003: STRICT_POST_CUTOFF, PRE_CUTOFF_CONTAMINATION_FLAGGED, and
    LIVE_PREREGISTERED reports are always rendered under strictly separate top-level
    Markdown sections and are never pooled into a single table.
    """
    partitioned = _validate_and_partition_by_regime(reports)
    parts: list[str] = ["# MacroShock-FM Evaluation Summary"]

    any_section = False
    summary_headers = (
        "Key",
        "Panel",
        "Target",
        "h",
        "Forecaster",
        "Policy",
        "n",
        "Cov90 (%)",
        "Wilson 95% CI",
        "Pinball(q90)",
        "Mean Pinball",
        "Winkler 80%",
        "MAE",
        "W(q90-q50)",
        "W(q90-q10)",
        "Excluded",
    )
    split_headers = (
        "Key",
        "Slice",
        "Panel",
        "Target",
        "h",
        "Forecaster",
        "Policy",
        "n",
        "Cov90 (%)",
        "Wilson 95% CI",
        "Pinball(q90)",
        "Mean Pinball",
        "Winkler 80%",
        "MAE",
        "W(q90-q50)",
        "W(q90-q10)",
    )

    for regime in _REGIME_ORDER:
        entries = partitioned[regime]
        if not entries:
            continue
        any_section = True
        parts.append(f"## {REGIME_SECTION_HEADERS[regime]}")
        if regime == "PRE_CUTOFF_CONTAMINATION_FLAGGED":
            parts.append(
                "> Contamination-flagged diagnostic window (< 2026-09-01 UTC). "
                "Kept strictly separate from post-cutoff headline metrics (ADR-0003)."
            )

        calm_rows: list[tuple[str, ...]] = []
        shock_rows: list[tuple[str, ...]] = []
        family_rows: list[tuple[str, ...]] = []
        neg_ctrl_rows: list[tuple[str, ...]] = []

        for key, report in entries:
            policy_label = format_policy_label(report)
            base_cols = (
                key,
                report.panel_id,
                report.target_kind,
                f"h={report.horizon_step}",
                report.forecaster_name,
                policy_label,
            )
            calm_rows.append(
                base_cols
                + _metrics_row_cells(report.by_regime.get("CALM"))
                + (str(report.excluded_bars_count),)
            )
            shock_rows.append(
                base_cols
                + _metrics_row_cells(report.by_regime.get("ALL_SHOCKS"))
                + (str(report.excluded_bars_count),)
            )

            families = sorted(
                (fam for fam in report.by_regime if fam not in ("CALM", "ALL_SHOCKS")),
                key=lambda fam: (_PRECEDENCE_RANK.get(fam, len(EVENT_PRECEDENCE)), fam),
            )
            for fam in families:
                m = report.by_regime[fam]
                family_rows.append(
                    (
                        key,
                        fam,
                        report.panel_id,
                        report.target_kind,
                        f"h={report.horizon_step}",
                        report.forecaster_name,
                        policy_label,
                    )
                    + _metrics_row_cells(m)
                )

            for ctrl_key in sorted(report.negative_control_summary):
                m = report.negative_control_summary[ctrl_key]
                neg_ctrl_rows.append(
                    (
                        key,
                        ctrl_key,
                        report.panel_id,
                        report.target_kind,
                        f"h={report.horizon_step}",
                        report.forecaster_name,
                        policy_label,
                    )
                    + _metrics_row_cells(m)
                )

        parts.append("### Calm Hours")
        parts.append(_render_md_table(summary_headers, calm_rows))

        parts.append("### All Shocks")
        parts.append(_render_md_table(summary_headers, shock_rows))

        parts.append("### Event Families")
        if family_rows:
            parts.append(_render_md_table(split_headers, family_rows))
        else:
            parts.append("_No event-family shock observations in this regime._")

        parts.append("### Negative Controls")
        if neg_ctrl_rows:
            parts.append(_render_md_table(split_headers, neg_ctrl_rows))
        else:
            parts.append("_No negative-control observations in this regime._")

    if not any_section:
        parts.append("_No evaluation reports provided._")

    return "\n\n".join(parts) + "\n"


def save_reports_json(
    reports: Mapping[str, EvaluationReport],
    output_path: Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically serialize a mapping of EvaluationReports to canonical strict JSON."""
    out_path = Path(output_path)
    serialized_reports: dict[str, Any] = {}
    for key, report in reports.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Report key must be a non-empty str, got {key!r}")
        if report.leakage_regime not in _VALID_LEAKAGE_REGIMES:
            raise ValueError(
                f"Report {key!r} has unsupported leakage_regime {report.leakage_regime!r}"
            )
        serialized_reports[key] = {
            "panel_id": report.panel_id,
            "target_kind": report.target_kind,
            "forecaster_name": report.forecaster_name,
            "policy_name": report.policy_name,
            "leakage_regime": report.leakage_regime,
            "warmup_before_utc": (
                format_utc_iso(report.warmup_before_utc)
                if report.warmup_before_utc is not None
                else None
            ),
            "horizon_step": int(report.horizon_step),
            "excluded_bars_count": int(report.excluded_bars_count),
            "by_regime": {
                k: _serialize_metrics(v) for k, v in report.by_regime.items()
            },
            "by_asset": {
                k: _serialize_metrics(v) for k, v in report.by_asset.items()
            },
            "negative_control_summary": {
                k: _serialize_metrics(v) for k, v in report.negative_control_summary.items()
            },
        }

    payload: dict[str, Any] = {
        "schema_version": REPORTS_SCHEMA_VERSION,
        "metadata": dict(metadata) if metadata is not None else {},
        "reports": serialized_reports,
    }
    atomic_write_bytes_replace(out_path, canonical_json_bytes(payload))
    return out_path


def _deserialize_metrics_map(
    entry: Mapping[str, Any],
    field_name: str,
    ctx: str,
) -> dict[str, RegimeMetrics]:
    raw_map = entry[field_name]
    if not isinstance(raw_map, dict):
        raise ValueError(
            f"{ctx}.{field_name} must be a JSON object, got {type(raw_map).__name__}"
        )
    parsed: dict[str, RegimeMetrics] = {}
    for k, v in raw_map.items():
        if not isinstance(k, str) or not k:
            raise ValueError(
                f"{ctx}.{field_name} keys must be non-empty strings, got {k!r}"
            )
        parsed[k] = _deserialize_metrics(v, f"{ctx}.{field_name}[{k!r}]")
    return parsed


def load_reports_json(path: Path) -> dict[str, EvaluationReport]:
    """Load and strictly validate a mapping of EvaluationReports from reports.json."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Reports JSON file not found: {in_path}")

    raw_text = in_path.read_text(encoding="utf-8")
    raw_doc = json.loads(raw_text, parse_constant=_reject_nonstandard_json_constant)
    if not isinstance(raw_doc, dict) or not isinstance(raw_doc.get("reports"), dict):
        raise ValueError(f"Invalid reports JSON structure in {in_path}")

    reports_out: dict[str, EvaluationReport] = {}
    for key, entry in raw_doc["reports"].items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Report key must be a non-empty string, got {key!r}")
        ctx = f"reports[{key!r}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{ctx} must be a JSON object, got {type(entry).__name__}")

        for field in _REQUIRED_REPORT_FIELDS:
            if field not in entry:
                raise ValueError(f"{ctx} missing required field {field!r}")

        panel_id = _require_nonempty_str(entry, "panel_id", ctx)
        target_raw = _require_nonempty_str(entry, "target_kind", ctx)
        if target_raw not in _VALID_TARGETS:
            raise ValueError(f"{ctx} has unsupported target_kind {target_raw!r}")

        forecaster_name = _require_nonempty_str(entry, "forecaster_name", ctx)
        policy_name = _require_nonempty_str(entry, "policy_name", ctx)

        regime_raw = _require_nonempty_str(entry, "leakage_regime", ctx)
        if regime_raw not in _VALID_LEAKAGE_REGIMES:
            raise ValueError(f"{ctx} has unsupported leakage_regime {regime_raw!r}")

        warmup_raw = entry.get("warmup_before_utc")
        warmup_dt: datetime | None = (
            parse_utc_iso(warmup_raw, f"{ctx}.warmup_before_utc")
            if warmup_raw is not None
            else None
        )

        horizon_step = entry["horizon_step"]
        if isinstance(horizon_step, bool) or not isinstance(horizon_step, int) or horizon_step < 1:
            raise ValueError(f"{ctx} has invalid horizon_step {horizon_step!r}")

        excluded = entry["excluded_bars_count"]
        if isinstance(excluded, bool) or not isinstance(excluded, int) or excluded < 0:
            raise ValueError(f"{ctx} has invalid excluded_bars_count {excluded!r}")

        by_regime = _deserialize_metrics_map(entry, "by_regime", ctx)
        by_asset = _deserialize_metrics_map(entry, "by_asset", ctx)
        neg_ctrl = _deserialize_metrics_map(entry, "negative_control_summary", ctx)

        reports_out[key] = EvaluationReport(
            panel_id=panel_id,
            target_kind=cast(TargetKind, target_raw),
            forecaster_name=forecaster_name,
            policy_name=policy_name,
            leakage_regime=cast(LeakageRegime, regime_raw),
            warmup_before_utc=warmup_dt,
            horizon_step=horizon_step,
            excluded_bars_count=excluded,
            by_regime=by_regime,
            by_asset=by_asset,
            negative_control_summary=neg_ctrl,
        )

    return reports_out


def _parse_context_len(key: str, forecaster_name: str) -> int | None:
    for text in (key, forecaster_name):
        match = _CTX_RE.search(text)
        if match is not None:
            return int(match.group(1))
    return None


def _is_non_timesfm3_baseline(forecaster_name: str, key: str) -> bool:
    fname = forecaster_name.strip().lower()
    if fname.startswith(_NON_TIMESFM3_BASELINE_PREFIXES):
        return True
    key_segments = key.lower().split("__")
    return any(seg.startswith(_NON_TIMESFM3_BASELINE_PREFIXES) for seg in key_segments)


def _match_encoding_tokens(tokens: set[str]) -> str | None:
    if "t4" in tokens or "ramp" in tokens:
        return "Signed Ramp"
    if "t3" in tokens or "binary" in tokens:
        return "Binary 0/1"
    if "t2" in tokens or "hod" in tokens:
        return "HoD-only"
    if "t1" in tokens or "uni" in tokens:
        return "Univariate"
    return None


def _parse_encoding_tag(key: str, forecaster_name: str) -> str | None:
    """Classify TimesFM3/fake covariate encoding using exact token boundaries only."""
    if _is_non_timesfm3_baseline(forecaster_name, key):
        return None
    fn_tokens = {tok for tok in _TOKEN_SPLIT_RE.split(forecaster_name.lower()) if tok}
    matched = _match_encoding_tokens(fn_tokens)
    if matched is not None:
        return matched
    key_tokens = {tok for tok in _TOKEN_SPLIT_RE.split(key.lower()) if tok}
    return _match_encoding_tokens(key_tokens)


def _parse_suite_tag(key: str) -> Literal["core", "dense", "ablation", "other"]:
    first = key.lower().split("__", 1)[0]
    if first == "core":
        return "core"
    if first == "dense":
        return "dense"
    if first.startswith("ablation"):
        return "ablation"
    return "other"


def _parse_tier_tag(key: str) -> Literal["tier1_core", "full_12", "unknown"]:
    parts = set(key.lower().split("__"))
    if "full_12" in parts or "ablation_full12" in parts:
        return "full_12"
    if "tier1_core" in parts:
        return "tier1_core"
    return "unknown"


def _parse_underfill_tag(key: str) -> Literal["strict", "truncate_and_record"]:
    parts = set(key.lower().split("__"))
    if "truncate_and_record" in parts or "ablation_cme_maxhist" in parts:
        return "truncate_and_record"
    return "strict"


def _pick_primary_slice_tuple(
    entries: Sequence[tuple[str, EvaluationReport]],
) -> tuple[str, TargetKind, int]:
    """Select canonical (panel_id, target_kind, horizon_step) preferring CME log_rv_gk h=1."""
    tuples = {(rep.panel_id, rep.target_kind, rep.horizon_step) for _k, rep in entries}
    return min(
        tuples,
        key=lambda t: (
            0 if t[0] == "cme_23x5" else 1,
            0 if t[1] == "log_rv_gk" else 1,
            0 if t[2] == 1 else t[2],
            t,
        ),
    )


def _select_primary_slice(
    entries: Sequence[tuple[str, EvaluationReport]],
    *,
    prefer_suite: Literal["core", "dense"] = "core",
    require_strict: bool = True,
    prefer_tier1: bool = True,
) -> list[tuple[str, EvaluationReport]]:
    """Filter entries to one apples-to-apples (suite, tier, strict, panel, target, h) slice."""
    if not entries:
        return []

    filtered = list(entries)
    if require_strict:
        strict_only = [item for item in filtered if _parse_underfill_tag(item[0]) == "strict"]
        if strict_only:
            filtered = strict_only

    if prefer_tier1:
        tier1_only = [item for item in filtered if _parse_tier_tag(item[0]) != "full_12"]
        if tier1_only:
            filtered = tier1_only

    if prefer_suite == "dense":
        dense_only = [item for item in filtered if _parse_suite_tag(item[0]) == "dense"]
        if dense_only:
            filtered = dense_only
        else:
            core_only = [item for item in filtered if _parse_suite_tag(item[0]) == "core"]
            if core_only:
                filtered = core_only
    else:
        core_only = [item for item in filtered if _parse_suite_tag(item[0]) == "core"]
        if core_only:
            filtered = core_only
        else:
            non_abl = [
                item for item in filtered if _parse_suite_tag(item[0]) not in ("ablation", "dense")
            ]
            if non_abl:
                filtered = non_abl

    primary_tuple = _pick_primary_slice_tuple(filtered)
    return [
        (key, rep)
        for key, rep in filtered
        if (rep.panel_id, rep.target_kind, rep.horizon_step) == primary_tuple
    ]


def _pick_metric_for_scaling(report: EvaluationReport) -> RegimeMetrics | None:
    shock_m = report.by_regime.get("ALL_SHOCKS")
    if shock_m is not None and math.isfinite(shock_m.pinball_q90):
        return shock_m
    calm_m = report.by_regime.get("CALM")
    if calm_m is not None and math.isfinite(calm_m.pinball_q90):
        return calm_m
    return None


def select_context_scaling_series(
    entries: Sequence[tuple[str, EvaluationReport]],
    *,
    max_series: int = 8,
) -> tuple[
    list[tuple[str, list[tuple[int, str, EvaluationReport]]]],
    list[tuple[str, EvaluationReport]],
]:
    """Select matched core context-scaling curves prioritizing Native/ECC-Pure T3, T4, T2, T1."""
    primary = _select_primary_slice(
        entries,
        prefer_suite="core",
        require_strict=True,
        prefer_tier1=True,
    )
    grouped: dict[tuple[str, str], dict[int, tuple[str, EvaluationReport]]] = {}
    fallback: list[tuple[str, EvaluationReport]] = []

    for key, report in primary:
        if _pick_metric_for_scaling(report) is None:
            continue
        ctx = _parse_context_len(key, report.forecaster_name)
        if ctx is not None:
            pol_label = format_policy_label(report)
            series_key = (report.forecaster_name, pol_label)
            ctx_map = grouped.setdefault(series_key, {})
            if ctx not in ctx_map or key < ctx_map[ctx][0]:
                ctx_map[ctx] = (key, report)
        else:
            fallback.append((key, report))

    def _series_priority(item: tuple[tuple[str, str], dict[int, tuple[str, EvaluationReport]]]):
        (fname, pol_label), ctx_map = item
        sample_key = next(iter(ctx_map.values()))[0]
        enc = _parse_encoding_tag(sample_key, fname)
        enc_rank = _ENCODING_PRIORITY.get(enc or "", 4)
        pol_rank = 0 if pol_label == "Native" else (1 if pol_label == "ECC-Pure" else 2)
        return (pol_rank, enc_rank, fname, pol_label)

    ordered: list[tuple[str, list[tuple[int, str, EvaluationReport]]]] = []
    for (fname, pol_label), ctx_map in sorted(grouped.items(), key=_series_priority)[:max_series]:
        pts = [(ctx, k, r) for ctx, (k, r) in sorted(ctx_map.items())]
        sample_rep = pts[0][2]
        label = (
            f"{fname} | {pol_label} "
            f"[{sample_rep.panel_id}, {sample_rep.target_kind}, h={sample_rep.horizon_step}]"
        )
        ordered.append((label, pts))

    fallback.sort(key=lambda item: item[0])
    return ordered, fallback


def select_binary_vs_ramp_entries(
    entries: Sequence[tuple[str, EvaluationReport]],
) -> tuple[
    list[tuple[str, int | None, str, EvaluationReport]],
    list[tuple[str, EvaluationReport]],
]:
    """Select matched core encoding entries at the highest shared strict context length."""
    primary = _select_primary_slice(
        entries,
        prefer_suite="core",
        require_strict=True,
        prefer_tier1=True,
    )
    grouped_native: dict[str, list[tuple[int | None, str, EvaluationReport]]] = {}
    grouped_any: dict[str, list[tuple[int | None, str, EvaluationReport]]] = {}
    fallback: list[tuple[str, EvaluationReport]] = []

    for key, report in primary:
        if _pick_metric_for_scaling(report) is None:
            continue
        enc = _parse_encoding_tag(key, report.forecaster_name)
        if enc is not None:
            ctx = _parse_context_len(key, report.forecaster_name)
            grouped_any.setdefault(enc, []).append((ctx, key, report))
            if report.policy_name.lower() == "native":
                grouped_native.setdefault(enc, []).append((ctx, key, report))
        else:
            fallback.append((key, report))

    ordered_encs = [enc for enc in _ENCODING_ORDER if enc in grouped_any]
    if not ordered_encs:
        fallback.sort(key=lambda item: item[0])
        return [], fallback

    candidates_by_enc: dict[str, list[tuple[int | None, str, EvaluationReport]]] = {
        enc: sorted(
            grouped_native.get(enc) or grouped_any[enc],
            key=lambda item: (-1 if item[0] is None else item[0], item[1]),
        )
        for enc in ordered_encs
    }

    ctx_sets: list[set[int]] = [
        {c for c, _, _ in items if c is not None} for items in candidates_by_enc.values()
    ]
    non_empty_sets = [s for s in ctx_sets if s]
    shared_ctx: int | None = None
    if non_empty_sets:
        common = set.intersection(*non_empty_sets)
        if common:
            shared_ctx = max(common)
        else:
            # Pick context shared by the largest number of encodings (tie-break: highest ctx)
            all_ctxs = set.union(*non_empty_sets)
            shared_ctx = max(
                all_ctxs,
                key=lambda c: (sum(1 for s in non_empty_sets if c in s), c),
            )

    selected: list[tuple[str, int | None, str, EvaluationReport]] = []
    for enc in ordered_encs:
        items = candidates_by_enc[enc]
        chosen: tuple[int | None, str, EvaluationReport] | None = None
        if shared_ctx is not None:
            exact = [item for item in items if item[0] == shared_ctx]
            if exact:
                chosen = exact[0]
        if chosen is None:
            chosen = max(items, key=lambda item: (-1 if item[0] is None else item[0]))
        selected.append((enc, chosen[0], chosen[1], chosen[2]))

    return selected, []


def select_calibration_tradeoff_entries(
    entries: Sequence[tuple[str, EvaluationReport]],
) -> list[tuple[str, EvaluationReport]]:
    """Select matched dense (or fallback core) entries with finite calm width and shock cov."""
    primary = _select_primary_slice(
        entries,
        prefer_suite="dense",
        require_strict=True,
        prefer_tier1=True,
    )
    selected: list[tuple[str, EvaluationReport]] = []
    for key, report in primary:
        calm_m = report.by_regime.get("CALM")
        shock_m = report.by_regime.get("ALL_SHOCKS")
        if calm_m is None or shock_m is None:
            continue
        width_x = (
            calm_m.width_q90_q10
            if math.isfinite(calm_m.width_q90_q10)
            else calm_m.width_q90_q50
        )
        if math.isfinite(width_x) and math.isfinite(shock_m.cov_q90):
            selected.append((key, report))
    return selected


def select_negative_control_entries(
    entries: Sequence[tuple[str, EvaluationReport]],
    *,
    max_cols: int = 6,
) -> list[tuple[str, EvaluationReport]]:
    """Select matched primary CME/log_rv_gk/h=1 models prioritizing core/dense over ablations."""
    if not entries:
        return []

    filtered = list(entries)
    with_neg = [item for item in filtered if item[1].negative_control_summary]
    if with_neg:
        filtered = with_neg

    strict_only = [item for item in filtered if _parse_underfill_tag(item[0]) == "strict"]
    if strict_only:
        filtered = strict_only

    tier1_only = [item for item in filtered if _parse_tier_tag(item[0]) != "full_12"]
    if tier1_only:
        filtered = tier1_only

    primary_tuple = _pick_primary_slice_tuple(filtered)
    filtered = [
        (key, rep)
        for key, rep in filtered
        if (rep.panel_id, rep.target_kind, rep.horizon_step) == primary_tuple
    ]

    core_or_dense = [
        item for item in filtered if _parse_suite_tag(item[0]) in ("core", "dense")
    ]
    if core_or_dense:
        filtered = core_or_dense

    def _hm_priority(item: tuple[str, EvaluationReport]) -> tuple[int, int, int, int, int, str]:
        key, rep = item
        suite = _parse_suite_tag(key)
        suite_rank = 0 if suite == "core" else (1 if suite == "dense" else 2)
        fname = rep.forecaster_name.lower()
        enc = _parse_encoding_tag(key, rep.forecaster_name)
        pol = format_policy_label(rep)
        pol_rank = {"Native": 0, "ECC-Pure": 1, "ACI": 2, "VCPI": 3}.get(pol, 4)

        if enc == "Binary 0/1":
            model_rank = 0
        elif fname.startswith("log_har_hod_cal"):
            model_rank = 1
        elif fname.startswith(("lgbm", "lightgbm")):
            model_rank = 2
        elif enc == "Signed Ramp":
            model_rank = 3
        elif enc == "HoD-only":
            model_rank = 4
        elif enc == "Univariate":
            model_rank = 5
        elif fname.startswith("log_har"):
            model_rank = 6
        else:
            model_rank = 7

        # Tier 0 showcases T3 Native + T3 ECC-Pure + Native baselines/encodings first
        headline_tier = (
            0
            if (enc == "Binary 0/1" and pol in ("Native", "ECC-Pure")) or pol == "Native"
            else 1
        )
        ctx = _parse_context_len(key, rep.forecaster_name)
        ctx_desc = -(ctx if ctx is not None else 0)
        return (headline_tier, model_rank, pol_rank, suite_rank, ctx_desc, key)

    ranked = sorted(filtered, key=_hm_priority)

    # Prefer distinct (forecaster_name, policy_label) pairs at their highest available context
    chosen: list[tuple[str, EvaluationReport]] = []
    seen_pairs: set[tuple[str, str]] = set()
    leftovers: list[tuple[str, EvaluationReport]] = []
    for item in ranked:
        pair = (item[1].forecaster_name, format_policy_label(item[1]))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            chosen.append(item)
            if len(chosen) >= max_cols:
                break
        else:
            leftovers.append(item)

    if len(chosen) < max_cols:
        chosen.extend(leftovers[: max_cols - len(chosen)])
    return chosen[:max_cols]


def _short_label(key: str, report: EvaluationReport) -> str:
    ctx = _parse_context_len(key, report.forecaster_name)
    ctx_part = f"@{ctx}" if ctx is not None else ""
    pol = format_policy_label(report)
    if pol.startswith("ECC-Warmed"):
        pol = "ECC-Warmed"
    return f"{report.forecaster_name}{ctx_part} ({pol}, h={report.horizon_step})"


def _style_axes(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.35, color="#888888")
    ax.set_axisbelow(True)


def _save_figure_atomic(fig: Any, target_path: Path, canvas_cls: Any, *, dpi: int) -> Path:
    buf = io.BytesIO()
    fig.set_dpi(dpi)
    canvas = canvas_cls(fig)
    canvas.print_png(buf)
    atomic_write_bytes_replace(target_path, buf.getvalue())
    return target_path


def _plot_context_scaling(
    partitioned: Mapping[LeakageRegime, list[tuple[str, EvaluationReport]]],
    active_regimes: list[LeakageRegime],
    *,
    figure_cls: Any,
    canvas_cls: Any,
    output_path: Path,
    dpi: int,
) -> Path:
    n_regimes = max(1, len(active_regimes))
    fig = figure_cls(figsize=(6.4 * n_regimes, 7.2), dpi=dpi)
    fig.suptitle("Context-Length Scaling (All Shocks: Pinball q90 & q90 Coverage)", fontsize=12)

    if not active_regimes:
        ax = fig.add_subplot(1, 1, 1)
        ax.text(
            0.5,
            0.5,
            "No evaluation reports available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.axis("off")
        return _save_figure_atomic(fig, output_path, canvas_cls, dpi=dpi)

    for col_idx, regime in enumerate(active_regimes):
        entries = partitioned[regime]
        ax_pb = fig.add_subplot(2, n_regimes, col_idx + 1)
        ax_cov = fig.add_subplot(2, n_regimes, n_regimes + col_idx + 1)
        _style_axes(ax_pb)
        _style_axes(ax_cov)

        selected_series, fallback_entries = select_context_scaling_series(entries)

        regime_title = REGIME_SECTION_HEADERS[regime]
        ax_pb.set_title(f"{regime_title}\nAll Shocks Pinball(q90)", fontsize=10)
        ax_pb.set_ylabel("Pinball Loss (q90, lower is better)", fontsize=9)
        ax_cov.set_title("All Shocks q90 Coverage (Wilson 95% CI)", fontsize=10)
        ax_cov.set_ylabel("q90 Coverage (%)", fontsize=9)
        ax_cov.axhline(90.0, color="#222222", linestyle="--", linewidth=1.0, label="Nominal 90%")

        if selected_series:
            all_ctxs: set[int] = set()
            for idx, (label, pts) in enumerate(selected_series):
                ctxs = [ctx for ctx, _k, _r in pts]
                all_ctxs.update(ctxs)
                metrics_list = [_pick_metric_for_scaling(r) for _c, _k, r in pts]
                pbs = [m.pinball_q90 for m in metrics_list if m is not None]
                covs = [m.cov_q90 * 100.0 for m in metrics_list if m is not None]
                yerr_lo = [
                    max(0.0, (m.cov_q90 - m.wilson_ci_95[0]) * 100.0)
                    if math.isfinite(m.wilson_ci_95[0])
                    else 0.0
                    for m in metrics_list
                    if m is not None
                ]
                yerr_hi = [
                    max(0.0, (m.wilson_ci_95[1] - m.cov_q90) * 100.0)
                    if math.isfinite(m.wilson_ci_95[1])
                    else 0.0
                    for m in metrics_list
                    if m is not None
                ]
                color = _PALETTE[idx % len(_PALETTE)]
                pol_label = format_policy_label(pts[0][2])
                linestyle = (
                    "--"
                    if pol_label == "ECC-Pure"
                    else ("-." if pol_label.startswith("ECC") else "-")
                )
                ax_pb.plot(
                    ctxs,
                    pbs,
                    marker="o",
                    linestyle=linestyle,
                    linewidth=1.8,
                    color=color,
                    label=label,
                )
                ax_cov.errorbar(
                    ctxs,
                    covs,
                    yerr=[yerr_lo, yerr_hi],
                    marker="o",
                    linestyle=linestyle,
                    linewidth=1.8,
                    capsize=3.0,
                    color=color,
                    label=label,
                )

            sorted_ctxs = sorted(all_ctxs)
            if len(sorted_ctxs) > 1 and sorted_ctxs[0] > 0:
                ax_pb.set_xscale("log", base=2)
                ax_cov.set_xscale("log", base=2)
            ax_pb.set_xticks(sorted_ctxs)
            ax_pb.set_xticklabels([str(c) for c in sorted_ctxs], fontsize=8)
            ax_cov.set_xticks(sorted_ctxs)
            ax_cov.set_xticklabels([str(c) for c in sorted_ctxs], fontsize=8)
            ax_cov.set_xlabel("Context Length (Hourly Bars)", fontsize=9)
            ax_cov.set_ylim(0.0, 105.0)
            if ax_pb.get_legend_handles_labels()[0]:
                ax_pb.legend(fontsize=7, loc="upper right")
        elif fallback_entries:
            capped = fallback_entries[:8]
            labels = [_short_label(k, r) for k, r in capped]
            metrics_list = [_pick_metric_for_scaling(r) for _k, r in capped]
            x_pos = np.arange(len(labels))
            pbs = [m.pinball_q90 for m in metrics_list if m is not None]
            covs = [m.cov_q90 * 100.0 for m in metrics_list if m is not None]
            ax_pb.bar(x_pos, pbs, color=_PALETTE[0], alpha=0.85)
            ax_pb.set_xticks(x_pos)
            ax_pb.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
            ax_cov.bar(x_pos, covs, color=_PALETTE[2], alpha=0.85)
            ax_cov.set_xticks(x_pos)
            ax_cov.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
            ax_cov.set_ylim(0.0, 105.0)
        else:
            ax_pb.text(
                0.5,
                0.5,
                "No finite shock metrics",
                ha="center",
                va="center",
                transform=ax_pb.transAxes,
            )
            ax_cov.set_ylim(0.0, 105.0)
            ax_cov.text(
                0.5,
                0.5,
                "No finite coverage metrics",
                ha="center",
                va="center",
                transform=ax_cov.transAxes,
            )

    fig.subplots_adjust(
        left=0.10 if n_regimes == 1 else 0.06,
        right=0.98,
        top=0.87,
        bottom=0.10,
        hspace=0.38,
        wspace=0.26,
    )
    return _save_figure_atomic(fig, output_path, canvas_cls, dpi=dpi)


def _plot_binary_vs_ramp(
    partitioned: Mapping[LeakageRegime, list[tuple[str, EvaluationReport]]],
    active_regimes: list[LeakageRegime],
    *,
    figure_cls: Any,
    canvas_cls: Any,
    output_path: Path,
    dpi: int,
) -> Path:
    n_regimes = max(1, len(active_regimes))
    fig = figure_cls(figsize=(6.4 * n_regimes, 7.0), dpi=dpi)
    fig.suptitle("Covariate Encoding Ablation (HoD-only vs Binary 0/1 vs Signed Ramp)", fontsize=12)

    if not active_regimes:
        ax = fig.add_subplot(1, 1, 1)
        ax.text(
            0.5,
            0.5,
            "No evaluation reports available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.axis("off")
        return _save_figure_atomic(fig, output_path, canvas_cls, dpi=dpi)

    encoding_colors = {
        "Univariate": "#4D4D4D",
        "HoD-only": "#E69F00",
        "Binary 0/1": "#0072B2",
        "Signed Ramp": "#D55E00",
    }

    for col_idx, regime in enumerate(active_regimes):
        entries = partitioned[regime]
        ax_pb = fig.add_subplot(2, n_regimes, col_idx + 1)
        ax_cov = fig.add_subplot(2, n_regimes, n_regimes + col_idx + 1)
        _style_axes(ax_pb)
        _style_axes(ax_cov)

        enc_selected, fallback_entries = select_binary_vs_ramp_entries(entries)

        regime_title = REGIME_SECTION_HEADERS[regime]
        ax_pb.set_title(f"{regime_title}\nAll Shocks Pinball(q90)", fontsize=10)
        ax_pb.set_ylabel("Pinball Loss (q90, lower is better)", fontsize=9)
        ax_cov.set_title("All Shocks q90 Coverage (Wilson 95% CI)", fontsize=10)
        ax_cov.set_ylabel("q90 Coverage (%)", fontsize=9)
        ax_cov.axhline(90.0, color="#222222", linestyle="--", linewidth=1.0)

        if enc_selected:
            bars_pb: list[float] = []
            bars_cov: list[float] = []
            yerr_lo: list[float] = []
            yerr_hi: list[float] = []
            bar_colors: list[str] = []
            bar_labels: list[str] = []

            for enc, ctx_val, _rkey, report in enc_selected:
                best_m = _pick_metric_for_scaling(report)
                if best_m is None:
                    continue
                ctx_suffix = f"\n(ctx={ctx_val})" if ctx_val is not None else ""
                bar_labels.append(f"{enc}{ctx_suffix}")
                bars_pb.append(best_m.pinball_q90)
                bars_cov.append(best_m.cov_q90 * 100.0)
                lo_err = (
                    max(0.0, (best_m.cov_q90 - best_m.wilson_ci_95[0]) * 100.0)
                    if math.isfinite(best_m.wilson_ci_95[0])
                    else 0.0
                )
                hi_err = (
                    max(0.0, (best_m.wilson_ci_95[1] - best_m.cov_q90) * 100.0)
                    if math.isfinite(best_m.wilson_ci_95[1])
                    else 0.0
                )
                yerr_lo.append(lo_err)
                yerr_hi.append(hi_err)
                bar_colors.append(encoding_colors.get(enc, _PALETTE[0]))

            x_pos = np.arange(len(bar_labels))
            ax_pb.bar(x_pos, bars_pb, color=bar_colors, width=0.55, alpha=0.9)
            ax_pb.set_xticks(x_pos)
            ax_pb.set_xticklabels(bar_labels, fontsize=8)

            ax_cov.bar(
                x_pos,
                bars_cov,
                yerr=[yerr_lo, yerr_hi],
                capsize=4.0,
                color=bar_colors,
                width=0.55,
                alpha=0.9,
            )
            ax_cov.set_xticks(x_pos)
            ax_cov.set_xticklabels(bar_labels, fontsize=8)
            ax_cov.set_ylim(0.0, 105.0)
        elif fallback_entries:
            capped = fallback_entries[:6]
            labels = [_short_label(k, r) for k, r in capped]
            metrics_list = [_pick_metric_for_scaling(r) for _k, r in capped]
            x_pos = np.arange(len(labels))
            ax_pb.bar(
                x_pos,
                [m.pinball_q90 for m in metrics_list if m is not None],
                color=_PALETTE[0],
            )
            ax_pb.set_xticks(x_pos)
            ax_pb.set_xticklabels(labels, rotation=20, ha="right", fontsize=7)
            ax_cov.bar(
                x_pos,
                [m.cov_q90 * 100.0 for m in metrics_list if m is not None],
                color=_PALETTE[2],
            )
            ax_cov.set_xticks(x_pos)
            ax_cov.set_xticklabels(labels, rotation=20, ha="right", fontsize=7)
            ax_cov.set_ylim(0.0, 105.0)
        else:
            ax_pb.text(
                0.5,
                0.5,
                "No encoding ablation reports",
                ha="center",
                va="center",
                transform=ax_pb.transAxes,
            )
            ax_cov.set_ylim(0.0, 105.0)
            ax_cov.text(
                0.5,
                0.5,
                "No encoding ablation reports",
                ha="center",
                va="center",
                transform=ax_cov.transAxes,
            )

    fig.subplots_adjust(
        left=0.10 if n_regimes == 1 else 0.06,
        right=0.98,
        top=0.87,
        bottom=0.12,
        hspace=0.40,
        wspace=0.26,
    )
    return _save_figure_atomic(fig, output_path, canvas_cls, dpi=dpi)


def _plot_calibration_tradeoff(
    partitioned: Mapping[LeakageRegime, list[tuple[str, EvaluationReport]]],
    active_regimes: list[LeakageRegime],
    *,
    figure_cls: Any,
    canvas_cls: Any,
    output_path: Path,
    dpi: int,
) -> Path:
    n_regimes = max(1, len(active_regimes))
    fig = figure_cls(figsize=(6.4 * n_regimes, 5.2), dpi=dpi)
    fig.suptitle("Calibration Trade-Off: Shock Coverage vs Calm Interval Width", fontsize=12)

    if not active_regimes:
        ax = fig.add_subplot(1, 1, 1)
        ax.text(
            0.5,
            0.5,
            "No evaluation reports available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.axis("off")
        return _save_figure_atomic(fig, output_path, canvas_cls, dpi=dpi)

    for col_idx, regime in enumerate(active_regimes):
        selected_entries = select_calibration_tradeoff_entries(partitioned[regime])
        ax = fig.add_subplot(1, n_regimes, col_idx + 1)
        _style_axes(ax)
        ax.set_title(REGIME_SECTION_HEADERS[regime], fontsize=10)
        ax.set_xlabel("Calm Interval Width W(q90 - q10) (narrower is sharper)", fontsize=9)
        ax.set_ylabel("All Shocks q90 Coverage (%)", fontsize=9)
        ax.axhline(90.0, color="#222222", linestyle="--", linewidth=1.0, label="Nominal 90%")

        grouped_pts: dict[str, tuple[list[float], list[float], list[float], list[float]]] = {}
        plotted = 0
        for _key, report in selected_entries:
            calm_m = report.by_regime["CALM"]
            shock_m = report.by_regime["ALL_SHOCKS"]
            width_x = (
                calm_m.width_q90_q10
                if math.isfinite(calm_m.width_q90_q10)
                else calm_m.width_q90_q50
            )
            pol_label = format_policy_label(report)
            cov_y = shock_m.cov_q90 * 100.0
            lo_err = (
                max(0.0, (shock_m.cov_q90 - shock_m.wilson_ci_95[0]) * 100.0)
                if math.isfinite(shock_m.wilson_ci_95[0])
                else 0.0
            )
            hi_err = (
                max(0.0, (shock_m.wilson_ci_95[1] - shock_m.cov_q90) * 100.0)
                if math.isfinite(shock_m.wilson_ci_95[1])
                else 0.0
            )
            bucket = grouped_pts.setdefault(pol_label, ([], [], [], []))
            bucket[0].append(width_x)
            bucket[1].append(cov_y)
            bucket[2].append(lo_err)
            bucket[3].append(hi_err)
            plotted += 1

        for idx, (pol_label, (xs, ys, lo_errs, hi_errs)) in enumerate(grouped_pts.items()):
            color, marker = _POLICY_STYLE.get(
                pol_label, (_PALETTE[idx % len(_PALETTE)], "o")
            )
            ax.errorbar(
                xs,
                ys,
                yerr=[lo_errs, hi_errs],
                fmt=marker,
                color=color,
                markersize=7.0,
                capsize=3.0,
                label=pol_label,
            )

        ax.set_ylim(0.0, 105.0)
        if plotted == 0:
            ax.text(
                0.5,
                0.5,
                "No finite calm/shock pairs",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        elif ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7.5, loc="lower right")

    fig.subplots_adjust(
        left=0.10 if n_regimes == 1 else 0.06,
        right=0.98,
        top=0.85,
        bottom=0.14,
        wspace=0.26,
    )
    return _save_figure_atomic(fig, output_path, canvas_cls, dpi=dpi)


def _plot_negative_control_heatmap(
    partitioned: Mapping[LeakageRegime, list[tuple[str, EvaluationReport]]],
    active_regimes: list[LeakageRegime],
    *,
    figure_cls: Any,
    canvas_cls: Any,
    output_path: Path,
    dpi: int,
) -> Path:
    from matplotlib import colormaps

    n_regimes = max(1, len(active_regimes))
    fig = figure_cls(figsize=(6.8 * n_regimes, 5.6), dpi=dpi)
    fig.suptitle("Asset-Selective Response: FOMC vs EIA & Negative Controls (Cov90 %)", fontsize=12)

    if not active_regimes:
        ax = fig.add_subplot(1, 1, 1)
        ax.text(
            0.5,
            0.5,
            "No evaluation reports available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.axis("off")
        return _save_figure_atomic(fig, output_path, canvas_cls, dpi=dpi)

    cmap = colormaps["RdYlGn"].with_extremes(bad="#EAEAEA")

    for col_idx, regime in enumerate(active_regimes):
        entries = select_negative_control_entries(partitioned[regime], max_cols=6)
        ax = fig.add_subplot(1, n_regimes, col_idx + 1)
        ax.set_title(REGIME_SECTION_HEADERS[regime], fontsize=10)

        # Build prioritized slice rows: negative controls first, then FOMC/EIA/CPI/NFP/CALM
        slice_specs: list[tuple[str, str, str]] = []
        seen_specs: set[tuple[str, str]] = set()

        for _key, rep in entries:
            for ctrl_key in sorted(rep.negative_control_summary):
                if "::" in ctrl_key and ("neg", ctrl_key) not in seen_specs:
                    seen_specs.add(("neg", ctrl_key))
                    slice_specs.append(("neg", ctrl_key, f"{ctrl_key} [NegCtrl]"))
        for fam in ("FOMC", "EIA_GAS", "EIA_OIL", "CPI", "NFP", "CALM"):
            if any(fam in rep.by_regime for _, rep in entries) and ("reg", fam) not in seen_specs:
                seen_specs.add(("reg", fam))
                slice_specs.append(("reg", fam, fam))
        for _key, rep in entries:
            for asset_key in sorted(rep.by_asset):
                if (
                    asset_key.endswith("::ALL_SHOCKS")
                    and len(slice_specs) < 10
                    and ("asset", asset_key) not in seen_specs
                ):
                    sym = asset_key.split("::", 1)[0]
                    seen_specs.add(("asset", asset_key))
                    slice_specs.append(("asset", asset_key, f"{sym} (Shock)"))

        if not entries or not slice_specs:
            ax.text(
                0.5,
                0.5,
                "No negative-control slices available",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.axis("off")
            continue

        n_rows = len(slice_specs)
        n_cols = len(entries)
        mat = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
        widths = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

        for r_idx, (src, lookup, _) in enumerate(slice_specs):
            for c_idx, (_key, rep) in enumerate(entries):
                if src == "neg":
                    met = rep.negative_control_summary.get(lookup)
                elif src == "reg":
                    met = rep.by_regime.get(lookup)
                else:
                    met = rep.by_asset.get(lookup)
                if met is not None and math.isfinite(met.cov_q90):
                    mat[r_idx, c_idx] = met.cov_q90 * 100.0
                    widths[r_idx, c_idx] = met.width_q90_q50

        if not bool(np.any(np.isfinite(mat))):
            ax.text(
                0.5,
                0.5,
                "No finite negative-control observations",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.axis("off")
            continue

        masked = np.ma.masked_invalid(mat)
        im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

        col_labels = [_short_label(k, r) for k, r in entries]
        row_labels = [disp for _, _, disp in slice_specs]
        ax.set_xticks(np.arange(n_cols))
        ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=7)
        ax.set_yticks(np.arange(n_rows))
        ax.set_yticklabels(row_labels, fontsize=8)

        for r_idx in range(n_rows):
            for c_idx in range(n_cols):
                val = mat[r_idx, c_idx]
                if math.isfinite(val):
                    w_val = widths[r_idx, c_idx]
                    cell_txt = (
                        f"{val:.0f}%\nW={w_val:.2f}" if math.isfinite(w_val) else f"{val:.0f}%"
                    )
                    text_color = "#111111" if 25.0 <= val <= 85.0 else "#FFFFFF"
                    ax.text(
                        c_idx,
                        r_idx,
                        cell_txt,
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color=text_color,
                    )
                else:
                    ax.text(
                        c_idx, r_idx, "n/a", ha="center", va="center", fontsize=6.5, color="#666"
                    )

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("q90 Coverage (%)", fontsize=8)

    fig.subplots_adjust(
        left=0.20 if n_regimes == 1 else 0.12,
        right=0.94,
        top=0.86,
        bottom=0.24,
        wspace=0.42,
    )
    return _save_figure_atomic(fig, output_path, canvas_cls, dpi=dpi)


def generate_figures(
    reports: Mapping[str, EvaluationReport],
    *,
    output_dir: Path,
    dpi: int = 150,
) -> list[Path]:
    """Generate all 4 headless Agg publication figures with strict ADR-0003 regime separation."""
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 30:
        raise ValueError(f"dpi must be an int >= 30, got {dpi!r}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    partitioned = _validate_and_partition_by_regime(reports)
    active_regimes = [regime for regime in _REGIME_ORDER if partitioned[regime]]

    # Lazy OO matplotlib import: never touches GUI backends or global pyplot state.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    return [
        _plot_context_scaling(
            partitioned,
            active_regimes,
            figure_cls=Figure,
            canvas_cls=FigureCanvasAgg,
            output_path=out_dir / "context_scaling.png",
            dpi=dpi,
        ),
        _plot_binary_vs_ramp(
            partitioned,
            active_regimes,
            figure_cls=Figure,
            canvas_cls=FigureCanvasAgg,
            output_path=out_dir / "binary_vs_ramp.png",
            dpi=dpi,
        ),
        _plot_calibration_tradeoff(
            partitioned,
            active_regimes,
            figure_cls=Figure,
            canvas_cls=FigureCanvasAgg,
            output_path=out_dir / "calibration_tradeoff.png",
            dpi=dpi,
        ),
        _plot_negative_control_heatmap(
            partitioned,
            active_regimes,
            figure_cls=Figure,
            canvas_cls=FigureCanvasAgg,
            output_path=out_dir / "negative_control_heatmap.png",
            dpi=dpi,
        ),
    ]


__all__ = [
    "EXPECTED_FIGURE_FILENAMES",
    "REGIME_SECTION_HEADERS",
    "REPORTS_SCHEMA_VERSION",
    "format_policy_label",
    "generate_figures",
    "load_reports_json",
    "render_markdown_tables",
    "save_reports_json",
    "select_binary_vs_ramp_entries",
    "select_calibration_tradeoff_entries",
    "select_context_scaling_series",
    "select_negative_control_entries",
]
