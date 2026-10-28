"""Load a .fit file into a per-record telemetry time series plus ride metadata.

The output is built for moment detection: every row is one device record (1 Hz while
the head unit is recording; stopped time is usually *not* recorded, so there can be
gaps, visible in ``elapsed_s`` / ``dt_s``). Missing sensor values are NaN.

Columns of ``FitRide.data`` (index is a plain RangeIndex):

    timestamp         UTC datetime64[ns, UTC]
    elapsed_s         seconds since the first record (wall clock, gaps included)
    dt_s              seconds since the previous record (NaN on the first row)
    lat, lon          degrees (converted from semicircles)
    altitude_m        metres (enhanced_altitude preferred)
    altitude_smooth_m smoothed altitude used for grade / elevation gain
    distance_m        cumulative distance, metres
    speed_mps         metres/second (enhanced_speed preferred)
    heart_rate        bpm
    power_w           watts
    cadence           rpm
    temperature_c     degrees C
    grade_pct         grade derived from smoothed altitude over distance
    device_grade_pct  grade reported by the device, if any
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import fitdecode
import numpy as np
import pandas as pd

SEMICIRCLE_TO_DEG = 180.0 / 2**31

COLUMNS = (
    "timestamp",
    "elapsed_s",
    "dt_s",
    "lat",
    "lon",
    "altitude_m",
    "altitude_smooth_m",
    "distance_m",
    "speed_mps",
    "heart_rate",
    "power_w",
    "cadence",
    "temperature_c",
    "grade_pct",
    "device_grade_pct",
)

# (output column, fit field names in order of preference)
_FIELD_MAP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("altitude_m", ("enhanced_altitude", "altitude")),
    ("distance_m", ("distance",)),
    ("speed_mps", ("enhanced_speed", "speed")),
    ("heart_rate", ("heart_rate",)),
    ("power_w", ("power",)),
    ("cadence", ("cadence",)),
    ("temperature_c", ("temperature",)),
    ("device_grade_pct", ("grade",)),
)


@dataclass(frozen=True)
class FitConfig:
    """Tunables for derived columns."""

    altitude_smooth_s: int = 9  # centred rolling-median window applied to altitude, in rows
    grade_window_s: int = 15  # grade is measured across +/- half this many rows
    min_grade_distance_m: float = 20.0  # below this distance across the window, grade is NaN
    max_abs_grade_pct: float = 40.0  # derived grades beyond this are treated as noise (NaN)
    max_gap_s: float = 5.0  # a recording gap longer than this blanks grade / altitude across it


@dataclass(frozen=True)
class RideMetadata:
    start_time: datetime | None
    elapsed_s: float  # first to last record, wall clock
    timer_s: float | None  # recording time reported by the device session
    total_distance_m: float | None
    manufacturer: str | None
    product: str | None
    sport: str | None
    sub_sport: str | None
    record_count: int


@dataclass(frozen=True)
class FitRide:
    data: pd.DataFrame
    metadata: RideMetadata


def semicircles_to_degrees(value: float) -> float:
    return value * SEMICIRCLE_TO_DEG


def _first_present(rec: Mapping[str, Any], names: Iterable[str]) -> float:
    for name in names:
        v = rec.get(name)
        if isinstance(v, int | float) and not isinstance(v, bool):
            return float(v)
    return float("nan")


def _coord(rec: Mapping[str, Any], name: str) -> float:
    v = rec.get(name)
    if isinstance(v, int | float):
        return semicircles_to_degrees(float(v))
    return float("nan")


def derive_grade(
    altitude_m: pd.Series[float],
    distance_m: pd.Series[float],
    config: FitConfig,
    elapsed_s: pd.Series[float] | None = None,
) -> tuple[pd.Series[float], pd.Series[float]]:
    """Return (smoothed altitude, grade %) from raw altitude and cumulative distance.

    Altitude is median-filtered then mean-filtered to remove barometer quantisation,
    and grade is rise over run across a centred window (not point-to-point), so it is
    stable at low speed. Windows covering less than ``min_grade_distance_m`` give NaN.

    If ``elapsed_s`` is given, recording gaps are respected: grade is NaN wherever the
    grade window contains a record-to-record gap longer than ``config.max_gap_s``, and
    missing altitude is not interpolated across such a gap (smoothed altitude is NaN there).
    """
    half = max(config.grade_window_s // 2, 1)
    gap_blank = pd.Series(False, index=altitude_m.index)
    window_has_gap = pd.Series(False, index=altitude_m.index)
    if elapsed_s is None:
        alt = altitude_m.interpolate(limit_direction="both")
    else:
        valid = altitude_m.notna()
        t = elapsed_s.astype("float64")
        span = t.where(valid).bfill() - t.where(valid).ffill()
        gap_blank = altitude_m.isna() & (span > config.max_gap_s)
        alt = altitude_m.set_axis(t.to_numpy()).interpolate(method="index", limit_direction="both")
        alt = alt.set_axis(altitude_m.index).where(~gap_blank)
        dt = t.diff()
        recent = dt.rolling(2 * half, min_periods=1).max()
        window_has_gap = (recent.shift(-half).fillna(recent) > config.max_gap_s).fillna(False)
    w = max(config.altitude_smooth_s, 1)
    smooth = alt.rolling(w, center=True, min_periods=1).median()
    smooth = smooth.rolling(w, center=True, min_periods=1).mean()
    smooth = smooth.where(~gap_blank)
    dist = distance_m.ffill()
    # Centred window first; where it is unavailable (edges, blanked altitude) fall back to a
    # one-sided window, taking rise and run from the same side so they stay consistent.
    rise = smooth.shift(-half) - smooth.shift(half)
    run = dist.shift(-half) - dist.shift(half)
    for r2, d2 in (
        (smooth.shift(-half) - smooth, dist.shift(-half) - dist),
        (smooth - smooth.shift(half), dist - dist.shift(half)),
    ):
        missing = rise.isna() | run.isna()
        rise = rise.where(~missing, r2)
        run = run.where(~missing, d2)
    grade = (rise / run.where(run >= config.min_grade_distance_m)) * 100.0
    grade = grade.where(grade.abs() <= config.max_abs_grade_pct)
    grade = grade.where(~window_has_gap)
    return smooth, grade


def records_to_frame(
    records: Iterable[Mapping[str, Any]], config: FitConfig | None = None
) -> pd.DataFrame:
    """Build the telemetry frame from decoded ``record`` messages (field name -> value)."""
    cfg = config or FitConfig()
    rows: list[dict[str, Any]] = []
    for rec in records:
        ts = rec.get("timestamp")
        if not isinstance(ts, datetime):
            continue
        row: dict[str, Any] = {"timestamp": ts}
        row["lat"] = _coord(rec, "position_lat")
        row["lon"] = _coord(rec, "position_long")
        for col, names in _FIELD_MAP:
            row[col] = _first_present(rec, names)
        rows.append(row)

    df = pd.DataFrame(rows, columns=["timestamp", "lat", "lon", *[c for c, _ in _FIELD_MAP]])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNS})
    secs = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()
    df["elapsed_s"] = secs
    df["dt_s"] = secs.diff()
    df["altitude_smooth_m"], df["grade_pct"] = derive_grade(
        df["altitude_m"], df["distance_m"], cfg, df["elapsed_s"]
    )
    return df[list(COLUMNS)]


def elevation_gain_m(df: pd.DataFrame) -> float:
    """Total ascent from the smoothed altitude (0 if there is no altitude)."""
    d = df["altitude_smooth_m"].diff()
    return float(d.clip(lower=0).sum())


def _str(v: Any) -> str | None:
    return None if v is None else str(v)


def load_fit(path: str | Path, config: FitConfig | None = None) -> FitRide:
    """Parse a .fit file into a :class:`FitRide`."""
    records: list[dict[str, Any]] = []
    file_id: dict[str, Any] = {}
    device: dict[str, Any] = {}
    session: dict[str, Any] = {}
    sport: dict[str, Any] = {}
    with fitdecode.FitReader(str(path)) as reader:
        for frame in reader:
            if not isinstance(frame, fitdecode.FitDataMessage):
                continue
            values = {f.name: f.value for f in frame.fields}
            if frame.name == "record":
                records.append(values)
            elif frame.name == "file_id":
                file_id = values
            elif frame.name == "device_info" and not device and values.get("product_name"):
                device = values
            elif frame.name == "session" and not session:
                session = values
            elif frame.name == "sport" and not sport:
                sport = values

    df = records_to_frame(records, config)
    start = session.get("start_time")
    if not isinstance(start, datetime):
        start = df["timestamp"].iloc[0].to_pydatetime() if len(df) else None
    elapsed = float(df["elapsed_s"].iloc[-1]) if len(df) else 0.0
    total_dist = session.get("total_distance")
    if total_dist is None and len(df):
        total_dist = float(df["distance_m"].max())
    meta = RideMetadata(
        start_time=start,
        elapsed_s=float(session.get("total_elapsed_time") or elapsed),
        timer_s=_opt_float(session.get("total_timer_time")),
        total_distance_m=_opt_float(total_dist),
        manufacturer=_str(file_id.get("manufacturer") or device.get("manufacturer")),
        product=_str(device.get("product_name") or file_id.get("product")),
        sport=_str(sport.get("sport") or session.get("sport")),
        sub_sport=_str(sport.get("sub_sport") or session.get("sub_sport")),
        record_count=len(df),
    )
    return FitRide(data=df, metadata=meta)


def _opt_float(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) else None


@dataclass(frozen=True)
class RideSummary:
    duration_s: float
    moving_s: float
    distance_m: float
    elevation_gain_m: float
    max_speed_mps: float
    avg_hr: float
    max_hr: float
    avg_power: float
    max_power: float
    max_grade_pct: float


def summarize(ride: FitRide) -> RideSummary:
    df = ride.data
    nan = float("nan")

    def mean(col: str) -> float:
        return float(df[col].mean()) if df[col].notna().any() else nan

    def mx(col: str) -> float:
        return float(df[col].max()) if df[col].notna().any() else nan

    dist = ride.metadata.total_distance_m
    return RideSummary(
        duration_s=ride.metadata.elapsed_s,
        moving_s=ride.metadata.timer_s if ride.metadata.timer_s is not None else float(len(df)),
        distance_m=dist if dist is not None else mx("distance_m"),
        elevation_gain_m=elevation_gain_m(df),
        max_speed_mps=mx("speed_mps"),
        avg_hr=mean("heart_rate"),
        max_hr=mx("heart_rate"),
        avg_power=mean("power_w"),
        max_power=mx("power_w"),
        max_grade_pct=mx("grade_pct"),
    )


def format_summary(ride: FitRide) -> str:
    s = summarize(ride)
    m = ride.metadata

    def hms(sec: float) -> str:
        h, rem = divmod(int(round(sec)), 3600)
        return f"{h}:{rem // 60:02d}:{rem % 60:02d}"

    def num(v: float, fmt: str) -> str:
        return "n/a" if np.isnan(v) else format(v, fmt)

    device = " ".join(x for x in (m.manufacturer, m.product) if x) or "unknown"
    lines = [
        f"Start:      {m.start_time.isoformat() if m.start_time else 'unknown'}",
        f"Device:     {device}",
        f"Duration:   {hms(s.duration_s)} elapsed, {hms(s.moving_s)} recorded",
        f"Distance:   {s.distance_m / 1000:.2f} km",
        f"Elevation:  {s.elevation_gain_m:.0f} m gain",
        f"Max speed:  {num(s.max_speed_mps * 3.6, '.1f')} km/h",
        f"Heart rate: avg {num(s.avg_hr, '.0f')}, max {num(s.max_hr, '.0f')} bpm",
        f"Power:      avg {num(s.avg_power, '.0f')}, max {num(s.max_power, '.0f')} W",
        f"Max grade:  {num(s.max_grade_pct, '.1f')} %",
    ]
    return "\n".join(lines)
