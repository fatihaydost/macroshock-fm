"""Official ex-ante macroeconomic release calendar and alignment verification."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from macroshock.market_panel._hygiene import HygieneFlag
from macroshock.market_panel.feeds import ensure_utc_datetime

if TYPE_CHECKING:
    from macroshock.market_panel import PanelDataset

EventFamily = Literal[
    "FOMC",
    "CPI",
    "NFP",
    "EIA_OIL",
    "EIA_GAS",
    "PCE",
    "PPI",
    "ISM_MFG",
    "RETAIL_SALES",
    "ECB",
    "BOE",
    "UST_AUCTION",
]

CalendarTier = Literal["tier1_core", "full_12"]

TIER1_CORE_FAMILIES: tuple[EventFamily, ...] = (
    "FOMC",
    "CPI",
    "NFP",
    "EIA_OIL",
    "EIA_GAS",
)

FULL_12_FAMILIES: tuple[EventFamily, ...] = (
    "FOMC",
    "CPI",
    "NFP",
    "EIA_OIL",
    "EIA_GAS",
    "PCE",
    "PPI",
    "ISM_MFG",
    "RETAIL_SALES",
    "ECB",
    "BOE",
    "UST_AUCTION",
)

_VALID_FAMILIES: frozenset[str] = frozenset(FULL_12_FAMILIES)
_TIER1_FAMILY_SET: frozenset[str] = frozenset(TIER1_CORE_FAMILIES)

_PROBE_SYMBOL_BY_FAMILY: Mapping[str, str] = {
    "FOMC": "ZN=F",
    "CPI": "ZN=F",
    "NFP": "ZN=F",
    "EIA_GAS": "NG=F",
}
_STRICT_PER_EVENT_FAMILIES: frozenset[str] = frozenset({"FOMC", "CPI", "NFP"})
_MIN_SAME_HOUR_CALM_BARS: int = 5
_MIN_WEEKLY_FAMILY_EVENTS: int = 5
_SUSTAINED_TURMOIL_MIN_PREV_RATIO: float = 0.75


def floor_utc_hour(dt: datetime) -> datetime:
    """Floor a timezone-aware datetime to its UTC opening hour."""
    utc_dt = ensure_utc_datetime(dt, "dt")
    return utc_dt.replace(minute=0, second=0, microsecond=0)


def _parse_utc_iso(value: str, field_name: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty ISO-8601 UTC string")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return ensure_utc_datetime(parsed, field_name)


@dataclass(frozen=True)
class MacroEvent:
    """A single scheduled Macro Event with verified ex-ante UTC timestamps."""

    event_id: str
    event_family: EventFamily
    scheduled_utc: datetime
    shock_hour: datetime
    known_before_utc: datetime
    source_ref: str

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("MacroEvent.event_id must be non-empty")
        if self.event_family not in _VALID_FAMILIES:
            raise ValueError(
                f"Unsupported event_family {self.event_family!r}; "
                f"expected one of {sorted(_VALID_FAMILIES)}"
            )
        sched = ensure_utc_datetime(self.scheduled_utc, "scheduled_utc")
        shock = ensure_utc_datetime(self.shock_hour, "shock_hour")
        known = ensure_utc_datetime(self.known_before_utc, "known_before_utc")

        expected_shock = floor_utc_hour(sched)
        if shock != expected_shock:
            raise ValueError(
                f"MacroEvent {self.event_id!r} shock_hour ({shock.isoformat()}) must equal "
                f"floor_utc_hour(scheduled_utc) ({expected_shock.isoformat()})"
            )
        if known > sched:
            raise ValueError(
                f"MacroEvent {self.event_id!r} known_before_utc ({known.isoformat()}) "
                f"must be <= scheduled_utc ({sched.isoformat()})"
            )

        object.__setattr__(self, "scheduled_utc", sched)
        object.__setattr__(self, "shock_hour", shock)
        object.__setattr__(self, "known_before_utc", known)


@dataclass(frozen=True)
class MacroCalendar:
    """Immutable official release calendar supporting family filtering and ex-ante queries."""

    events: tuple[MacroEvent, ...]
    schema_version: str

    def filter_families(self, families: Sequence[EventFamily]) -> MacroCalendar:
        """Return a new MacroCalendar restricted to the requested Event Families."""
        invalid = [fam for fam in families if fam not in _VALID_FAMILIES]
        if invalid:
            raise ValueError(f"Unknown event families requested: {invalid}")
        allowed = frozenset(families)
        filtered = tuple(ev for ev in self.events if ev.event_family in allowed)
        return MacroCalendar(events=filtered, schema_version=self.schema_version)

    def known_as_of(self, origin_ts: datetime) -> tuple[MacroEvent, ...]:
        """Return all Macro Events whose schedule was publicly known at or before origin_ts."""
        origin = ensure_utc_datetime(origin_ts, "origin_ts")
        return tuple(ev for ev in self.events if ev.known_before_utc <= origin)


@dataclass(frozen=True)
class CalendarAlignmentReport:
    """Empirical alignment audit of Macro Events against realized Asset Panel volatility."""

    checked_events: int
    median_uplift_by_family: Mapping[str, float]
    flagged_event_ids: tuple[str, ...]
    passed: bool


def load_calendar(
    path: Path,
    *,
    tier: CalendarTier = "tier1_core",
) -> MacroCalendar:
    """Load and validate an official macro calendar JSON file for the requested tier."""
    if tier not in ("tier1_core", "full_12"):
        raise ValueError(f"Unsupported calendar tier {tier!r}; expected 'tier1_core' or 'full_12'")

    cal_path = Path(path)
    raw = json.loads(cal_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Calendar JSON at {cal_path} must be a JSON object")

    schema_version = raw.get("schema_version")
    if not isinstance(schema_version, str) or not schema_version:
        raise ValueError("Calendar JSON must contain a non-empty string 'schema_version'")

    raw_events = raw.get("events")
    if not isinstance(raw_events, list):
        raise ValueError("Calendar JSON must contain a list 'events'")

    parsed_events: list[MacroEvent] = []
    seen_ids: set[str] = set()
    for entry in raw_events:
        if not isinstance(entry, Mapping):
            raise ValueError("Each calendar event entry must be a JSON object")
        event_id = str(entry["event_id"])
        if event_id in seen_ids:
            raise ValueError(f"Duplicate event_id in calendar: {event_id!r}")
        seen_ids.add(event_id)

        family_raw = str(entry["event_family"])
        if family_raw not in _VALID_FAMILIES:
            raise ValueError(
                f"Invalid or disallowed event_family {family_raw!r} on event {event_id!r}"
            )

        ev = MacroEvent(
            event_id=event_id,
            event_family=cast(EventFamily, family_raw),
            scheduled_utc=_parse_utc_iso(str(entry["scheduled_utc"]), "scheduled_utc"),
            shock_hour=_parse_utc_iso(str(entry["shock_hour"]), "shock_hour"),
            known_before_utc=_parse_utc_iso(str(entry["known_before_utc"]), "known_before_utc"),
            source_ref=str(entry["source_ref"]),
        )
        parsed_events.append(ev)

    parsed_events.sort(key=lambda e: (e.scheduled_utc, e.event_family, e.event_id))
    calendar = MacroCalendar(events=tuple(parsed_events), schema_version=schema_version)
    if tier == "tier1_core":
        return calendar.filter_families(TIER1_CORE_FAMILIES)
    return calendar


def validate_calendar_alignment(
    panel: PanelDataset,
    calendar: MacroCalendar,
    *,
    min_uplift_ratio: float = 1.5,
) -> CalendarAlignmentReport:
    """Verify historical calendar timestamps against realized ZN=F and NG=F volatility uplifts."""
    if not math.isfinite(min_uplift_ratio) or min_uplift_ratio <= 0.0:
        raise ValueError(f"min_uplift_ratio must be finite and > 0, got {min_uplift_ratio!r}")

    log_rv_gk = panel.targets["log_rv_gk"]
    symbol_to_idx = {symbol: idx for idx, symbol in enumerate(panel.spec.symbols)}
    ts_seconds = panel.timestamps_utc.astype("datetime64[s]").astype(np.int64)
    ts_to_pos = {int(sec): pos for pos, sec in enumerate(ts_seconds)}
    ts_hours = ((ts_seconds // 3600) % 24).astype(np.int64)

    invalid_mask_bits = np.uint16(HygieneFlag.MISSING | HygieneFlag.BAD_OHLC)

    # Identify all scheduled shock-hour epochs per probe symbol so calm same-hour baselines
    # remain uncontaminated by the events being verified.
    probe_shock_secs: dict[str, set[int]] = defaultdict(set)
    for ev in calendar.events:
        probe = _PROBE_SYMBOL_BY_FAMILY.get(ev.event_family)
        if probe is not None:
            probe_shock_secs[probe].add(int(ev.shock_hour.astimezone(UTC).timestamp()))

    # Precompute valid bar mask and calm same-UTC-hour median log_rv per probe symbol.
    probe_valid: dict[str, np.ndarray] = {}
    probe_same_hour_median: dict[str, dict[int, float]] = {}
    for probe in set(_PROBE_SYMBOL_BY_FAMILY.values()):
        asset_idx = symbol_to_idx.get(probe)
        if asset_idx is None:
            continue
        series = log_rv_gk[asset_idx]
        valid = ((panel.hygiene[asset_idx] & invalid_mask_bits) == 0) & np.isfinite(series)
        probe_valid[probe] = valid

        shock_set = probe_shock_secs.get(probe, set())
        is_calm = valid.copy()
        for sec in shock_set:
            pos = ts_to_pos.get(sec)
            if pos is not None:
                is_calm[pos] = False

        hour_medians: dict[int, float] = {}
        for hour in range(24):
            hour_mask = is_calm & (ts_hours == hour)
            if int(np.sum(hour_mask)) >= _MIN_SAME_HOUR_CALM_BARS:
                hour_medians[hour] = float(np.median(series[hour_mask]))
        probe_same_hour_median[probe] = hour_medians

    family_uplifts: dict[str, list[float]] = defaultdict(list)
    family_records: dict[
        str, list[tuple[str, float, float | None, float | None]]
    ] = defaultdict(list)
    checked_events = 0

    for ev in calendar.events:
        probe = _PROBE_SYMBOL_BY_FAMILY.get(ev.event_family)
        if probe is None or probe not in probe_valid:
            continue

        shock_sec = int(ev.shock_hour.astimezone(UTC).timestamp())
        prev_sec = shock_sec - 3600
        pos_shock = ts_to_pos.get(shock_sec)
        pos_prev = ts_to_pos.get(prev_sec)
        if pos_shock is None or pos_prev is None:
            continue

        valid = probe_valid[probe]
        if not (bool(valid[pos_shock]) and bool(valid[pos_prev])):
            continue

        asset_idx = symbol_to_idx[probe]
        rv_shock = float(log_rv_gk[asset_idx, pos_shock])
        rv_prev = float(log_rv_gk[asset_idx, pos_prev])
        uplift_prev = math.exp(rv_shock - rv_prev)

        shock_utc_hour = ev.shock_hour.astimezone(UTC).hour
        same_hr_base = probe_same_hour_median[probe].get(shock_utc_hour)
        uplift_same_hr = math.exp(rv_shock - same_hr_base) if same_hr_base is not None else None
        prev_hr_base = probe_same_hour_median[probe].get((shock_utc_hour - 1) % 24)
        prev_base = prev_hr_base if prev_hr_base is not None else same_hr_base
        prev_uplift_vs_calm = math.exp(rv_prev - prev_base) if prev_base is not None else None

        checked_events += 1
        family_uplifts[ev.event_family].append(uplift_prev)
        family_records[ev.event_family].append(
            (ev.event_id, uplift_prev, uplift_same_hr, prev_uplift_vs_calm)
        )

    median_uplift_by_family: dict[str, float] = {
        fam: float(np.median(vals)) for fam, vals in sorted(family_uplifts.items())
    }

    flagged: list[str] = []
    for fam, records in family_records.items():
        fam_median = median_uplift_by_family[fam]
        if fam in _STRICT_PER_EVENT_FAMILIES:
            for event_id, uplift_prev, uplift_same_hr, prev_uplift_vs_calm in records:
                if fam_median < min_uplift_ratio and uplift_prev < min_uplift_ratio:
                    flagged.append(event_id)
                    continue
                if uplift_same_hr is not None and uplift_same_hr < min_uplift_ratio:
                    flagged.append(event_id)
                    continue
                if uplift_prev < min_uplift_ratio:
                    # Allow genuine elevated-baseline turmoil (e.g., macro crash already active
                    # at h-1 and sustained at shock_hour) while still catching +1h DST aftershocks
                    # where volatility drops sharply below h-1.
                    is_elevated_prior_turmoil = (
                        uplift_same_hr is not None
                        and uplift_same_hr >= min_uplift_ratio
                        and uplift_prev >= _SUSTAINED_TURMOIL_MIN_PREV_RATIO
                        and prev_uplift_vs_calm is not None
                        and prev_uplift_vs_calm >= min_uplift_ratio
                    )
                    if not is_elevated_prior_turmoil:
                        flagged.append(event_id)
        else:
            # Weekly energy inventory releases can occasionally print in-line with consensus;
            # flag individual dates only if the family median fails or sample size is tiny.
            if fam_median < min_uplift_ratio or len(records) < _MIN_WEEKLY_FAMILY_EVENTS:
                for event_id, uplift_prev, _, _ in records:
                    if uplift_prev < min_uplift_ratio:
                        flagged.append(event_id)

    flagged_ids = tuple(flagged)
    passed = (
        checked_events > 0
        and all(med >= min_uplift_ratio for med in median_uplift_by_family.values())
        and len(flagged_ids) == 0
    )

    return CalendarAlignmentReport(
        checked_events=checked_events,
        median_uplift_by_family=median_uplift_by_family,
        flagged_event_ids=flagged_ids,
        passed=passed,
    )
