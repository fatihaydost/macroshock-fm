"""Ex-ante covariate encoder protocol (Seam 2) and deterministic encoders."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable

import numpy as np

from macroshock.market_panel._calendar import FULL_12_FAMILIES, EventFamily, MacroCalendar
from macroshock.market_panel.feeds import ensure_utc_datetime

_HOD_CHANNELS: tuple[str, str] = ("hod_sin", "hod_cos")
_VALID_FAMILIES: frozenset[str] = frozenset(FULL_12_FAMILIES)
_EPOCH_UTC: datetime = datetime(1970, 1, 1, 0, 0, tzinfo=UTC)
_DEFAULT_RAMP_TAU_HOURS: float = 6.0
_DEFAULT_RAMP_RADIUS_HOURS: float = 48.0


def _validate_families(
    families: Sequence[EventFamily] | None,
    *,
    owner: str,
) -> tuple[EventFamily, ...] | None:
    """Validate optional explicit EventFamily sequence against FULL_12_FAMILIES."""
    if families is None:
        return None
    invalid = [fam for fam in families if fam not in _VALID_FAMILIES]
    if invalid:
        raise ValueError(f"Unknown event families requested: {invalid}")
    if len(set(families)) != len(families):
        raise ValueError(f"{owner} families must not contain duplicates")
    return tuple(families)


def _resolve_active_families(
    families: tuple[EventFamily, ...] | None,
    calendar: MacroCalendar,
) -> tuple[EventFamily, ...]:
    """Resolve active EventFamily ordering from explicit config or calendar presence."""
    if families is not None:
        return families
    present = {ev.event_family for ev in calendar.events}
    return tuple(fam for fam in FULL_12_FAMILIES if fam in present)


def _datetime_to_epoch_seconds(dt: datetime) -> int:
    """Convert a timezone-aware datetime to integer UTC Unix epoch seconds."""
    return int((dt.astimezone(UTC) - _EPOCH_UTC) // timedelta(seconds=1))


def _normalize_utc_timestamps(timestamps_utc: np.ndarray) -> np.ndarray:
    """Validate a 1D numpy datetime64 UTC sequence and cast to datetime64[s]."""
    arr = np.asarray(timestamps_utc)
    if arr.ndim != 1:
        raise ValueError(f"timestamps_utc must be 1D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.datetime64):
        raise ValueError(f"timestamps_utc must have datetime64 dtype, got {arr.dtype}")
    ts_s = arr.astype("datetime64[s]")
    if len(ts_s) > 0 and bool(np.any(np.isnat(ts_s))):
        raise ValueError("timestamps_utc must not contain NaT values")
    return ts_s


def _encode_hod_fourier(ts_secs: np.ndarray) -> np.ndarray:
    """Compute (T, 2) float32 [sin(2*pi*h/24), cos(2*pi*h/24)] from UTC epoch seconds."""
    hours = (ts_secs % 86400).astype(np.float64) / 3600.0
    angles = (2.0 * np.pi / 24.0) * hours
    out = np.empty((len(ts_secs), 2), dtype=np.float32)
    out[:, 0] = np.sin(angles).astype(np.float32)
    out[:, 1] = np.cos(angles).astype(np.float32)
    return out


@dataclass(frozen=True)
class EncodedCovariates:
    """Deterministic Ex-Ante Covariate matrix aligned to a UTC timestamp sequence."""

    values: np.ndarray
    channel_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.values.ndim != 2:
            raise ValueError(
                f"EncodedCovariates.values must be 2D (T, C), got shape {self.values.shape}"
            )
        if self.values.dtype != np.float32:
            raise ValueError(
                f"EncodedCovariates.values must have dtype float32, got {self.values.dtype}"
            )
        if self.values.shape[1] != len(self.channel_names):
            raise ValueError(
                f"EncodedCovariates channel count ({self.values.shape[1]}) does not match "
                f"len(channel_names) ({len(self.channel_names)})"
            )


@runtime_checkable
class CovariateEncoder(Protocol):
    """Seam 2 protocol for deterministic Ex-Ante Covariate encoders."""

    @property
    def name(self) -> str: ...

    def encode(
        self,
        timestamps_utc: np.ndarray,
        *,
        origin_ts: datetime,
        calendar: MacroCalendar,
    ) -> EncodedCovariates: ...


class HoDFourierEncoder:
    """2-channel Hour-of-Day Fourier encoder emitting sin(2*pi*h/24) and cos(2*pi*h/24)."""

    @property
    def name(self) -> str:
        return "hod_fourier"

    def encode(
        self,
        timestamps_utc: np.ndarray,
        *,
        origin_ts: datetime,
        calendar: MacroCalendar,
    ) -> EncodedCovariates:
        ensure_utc_datetime(origin_ts, "origin_ts")
        _ = calendar
        ts_s = _normalize_utc_timestamps(timestamps_utc)
        ts_secs = ts_s.astype(np.int64)
        return EncodedCovariates(
            values=_encode_hod_fourier(ts_secs),
            channel_names=_HOD_CHANNELS,
        )


class BinarySpikeEncoder:
    """HoD Fourier plus binary 0/1 Shock Hour indicator per active Event Family."""

    def __init__(self, families: Sequence[EventFamily] | None = None) -> None:
        self._families: tuple[EventFamily, ...] | None = _validate_families(
            families, owner="BinarySpikeEncoder"
        )

    @property
    def name(self) -> str:
        return "binary_spike"

    def encode(
        self,
        timestamps_utc: np.ndarray,
        *,
        origin_ts: datetime,
        calendar: MacroCalendar,
    ) -> EncodedCovariates:
        origin_utc = ensure_utc_datetime(origin_ts, "origin_ts")
        ts_s = _normalize_utc_timestamps(timestamps_utc)
        ts_secs = ts_s.astype(np.int64)

        active_families = _resolve_active_families(self._families, calendar)
        n_ts = len(ts_secs)
        n_channels = 2 + len(active_families)

        values = np.zeros((n_ts, n_channels), dtype=np.float32)
        values[:, :2] = _encode_hod_fourier(ts_secs)

        if n_ts > 0 and active_families:
            known_events = calendar.known_as_of(origin_utc)
            family_to_col = {fam: 2 + idx for idx, fam in enumerate(active_families)}
            shock_secs_by_col: dict[int, set[int]] = {}
            for ev in known_events:
                col = family_to_col.get(ev.event_family)
                if col is None:
                    continue
                shock_secs_by_col.setdefault(col, set()).add(
                    _datetime_to_epoch_seconds(ev.shock_hour)
                )

            for col, secs_set in shock_secs_by_col.items():
                shock_arr = np.fromiter(secs_set, dtype=np.int64, count=len(secs_set))
                matches = np.isin(ts_secs, shock_arr)
                values[matches, col] = np.float32(1.0)

        channel_names = (
            *_HOD_CHANNELS,
            *(f"spike_{fam}" for fam in active_families),
        )
        return EncodedCovariates(values=values, channel_names=channel_names)


class SignedRampEncoder:
    """HoD Fourier plus 1-channel prefix-invariant signed exponential ramp per Event Family.

    For each timestamp ``t`` and active Event Family, computes UTC wall-clock offset
    ``dt = (t_utc - t*_nearest_utc) / 3600.0`` against the nearest known ``shock_hour``
    satisfying ``known_before_utc <= origin_ts`` (breaking equidistant ties in favor of
    the upcoming event ``dt <= 0``):

    - ``1.0`` when ``dt == 0``
    - ``sign(dt) * exp(-|dt| / tau_hours)`` when ``0 < |dt| <= radius_hours``
    - ``0.0`` when ``|dt| > radius_hours``
    """

    def __init__(
        self,
        tau_hours: float = _DEFAULT_RAMP_TAU_HOURS,
        radius_hours: float = _DEFAULT_RAMP_RADIUS_HOURS,
        families: Sequence[EventFamily] | None = None,
    ) -> None:
        if isinstance(tau_hours, bool) or not isinstance(tau_hours, int | float):
            raise ValueError(f"tau_hours must be a finite float > 0, got {tau_hours!r}")
        tau_f = float(tau_hours)
        if not math.isfinite(tau_f) or tau_f <= 0.0:
            raise ValueError(f"tau_hours must be a finite float > 0, got {tau_hours!r}")

        if isinstance(radius_hours, bool) or not isinstance(radius_hours, int | float):
            raise ValueError(f"radius_hours must be a finite float >= 0, got {radius_hours!r}")
        radius_f = float(radius_hours)
        if not math.isfinite(radius_f) or radius_f < 0.0:
            raise ValueError(f"radius_hours must be a finite float >= 0, got {radius_hours!r}")

        self._tau_hours: float = tau_f
        self._radius_hours: float = radius_f
        self._families: tuple[EventFamily, ...] | None = _validate_families(
            families, owner="SignedRampEncoder"
        )

    @property
    def tau_hours(self) -> float:
        return self._tau_hours

    @property
    def radius_hours(self) -> float:
        return self._radius_hours

    @property
    def name(self) -> str:
        is_default_tau = math.isclose(
            self._tau_hours, _DEFAULT_RAMP_TAU_HOURS, rel_tol=0.0, abs_tol=1e-12
        )
        is_default_radius = math.isclose(
            self._radius_hours, _DEFAULT_RAMP_RADIUS_HOURS, rel_tol=0.0, abs_tol=1e-12
        )
        if is_default_tau and is_default_radius:
            return "signed_ramp"
        return f"signed_ramp_tau{self._tau_hours:g}_r{self._radius_hours:g}"

    def encode(
        self,
        timestamps_utc: np.ndarray,
        *,
        origin_ts: datetime,
        calendar: MacroCalendar,
    ) -> EncodedCovariates:
        origin_utc = ensure_utc_datetime(origin_ts, "origin_ts")
        ts_s = _normalize_utc_timestamps(timestamps_utc)
        ts_secs = ts_s.astype(np.int64)

        active_families = _resolve_active_families(self._families, calendar)
        n_ts = len(ts_secs)
        n_channels = 2 + len(active_families)

        values = np.zeros((n_ts, n_channels), dtype=np.float32)
        values[:, :2] = _encode_hod_fourier(ts_secs)

        if n_ts > 0 and active_families:
            known_events = calendar.known_as_of(origin_utc)
            family_to_col = {fam: 2 + idx for idx, fam in enumerate(active_families)}
            shock_secs_by_col: dict[int, set[int]] = {}
            for ev in known_events:
                col = family_to_col.get(ev.event_family)
                if col is None:
                    continue
                shock_secs_by_col.setdefault(col, set()).add(
                    _datetime_to_epoch_seconds(ev.shock_hour)
                )

            for col, secs_set in shock_secs_by_col.items():
                shock_arr = np.array(sorted(secs_set), dtype=np.int64)
                idx = np.searchsorted(shock_arr, ts_secs, side="left")
                right_idx = np.clip(idx, 0, len(shock_arr) - 1)
                left_idx = np.clip(idx - 1, 0, len(shock_arr) - 1)

                right_secs = shock_arr[right_idx]
                left_secs = shock_arr[left_idx]
                abs_right = np.abs(ts_secs - right_secs)
                abs_left = np.abs(ts_secs - left_secs)
                # Break equidistant ties deterministically toward the upcoming event (dt <= 0).
                nearest_secs = np.where(abs_right <= abs_left, right_secs, left_secs)

                dt_hours = (ts_secs - nearest_secs).astype(np.float64) / 3600.0
                abs_dt = np.abs(dt_hours)
                ramp = np.zeros(n_ts, dtype=np.float64)
                in_radius = (abs_dt > 0.0) & (abs_dt <= self._radius_hours)
                if bool(np.any(in_radius)):
                    ramp[in_radius] = np.sign(dt_hours[in_radius]) * np.exp(
                        -abs_dt[in_radius] / self._tau_hours
                    )
                ramp[dt_hours == 0.0] = 1.0
                values[:, col] = ramp.astype(np.float32)

        channel_names = (
            *_HOD_CHANNELS,
            *(f"ramp_{fam}" for fam in active_families),
        )
        return EncodedCovariates(values=values, channel_names=channel_names)
