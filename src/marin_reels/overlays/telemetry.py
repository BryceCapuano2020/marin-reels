"""Resample ride telemetry onto clip frame times, plus ride-level context.

Frames are interpolated linearly between the two bracketing device records, but only when
those records are at most ``max_gap_s`` apart: across a recording gap every channel is NaN
and ``valid`` is False, so widgets hide there instead of showing invented numbers.

``Telemetry`` also carries ``pre`` extra frames before the clip start, so rolling widgets
(the power graph) and trigger hysteresis have history on the very first frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import numpy.typing as npt
import pandas as pd

from marin_reels.fit import FitRide
from marin_reels.overlays.config import OverlayConfig
from marin_reels.runs import hysteresis, merge_close
from marin_reels.spots import distance_to_spot_m

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

NAN = float("nan")


@dataclass(frozen=True)
class Climb:
    """A sustained climb, from where grade crossed the exit threshold up to its high point."""

    start_elapsed: float
    top_elapsed: float
    start_alt: float
    top_alt: float
    name: str | None
    start_dist_m: float
    dist_m: FloatArray  # profile x: metres from the climb start, start..top
    alt_m: FloatArray  # profile y

    @property
    def gain_m(self) -> float:
        return self.top_alt - self.start_alt

    @property
    def time_s(self) -> float:
        return self.top_elapsed - self.start_elapsed


@dataclass(frozen=True)
class RideContext:
    """Ride-wide reference values ("normal" for this rider) and climb segments."""

    normal_power_w: float  # NaN if the ride has no power
    peak_power_w: float
    max_hr: float  # NaN if the ride has no heart rate
    climbs: tuple[Climb, ...]
    route_t: FloatArray  # ride elapsed seconds per record
    route_lat: FloatArray
    route_lon: FloatArray

    def climb_at(self, elapsed: float, slack_s: float = 0.0) -> Climb | None:
        """The climb in progress (start <= elapsed < top + slack), if any."""
        for c in self.climbs:
            if c.start_elapsed <= elapsed < c.top_elapsed + slack_s:
                return c
        return None

    def summit_at(self, elapsed: float, max_after_s: float) -> Climb | None:
        """The climb whose top was reached at most ``max_after_s`` ago."""
        for c in self.climbs:
            if c.top_elapsed <= elapsed <= c.top_elapsed + max_after_s:
                return c
        return None


@dataclass(frozen=True)
class FrameState:
    """Everything a widget may look at for one frame."""

    f: int  # clip frame index (negative in the pre-roll)
    k: int  # index into the telemetry arrays
    t: float  # clip time, seconds
    elapsed: float  # ride elapsed seconds
    valid: bool
    speed_kmh: float
    speed_trig_kmh: float  # lightly smoothed, used for triggers
    grade_pct: float
    power_w: float
    power_trig_w: float
    hr_bpm: float
    hr_trig_bpm: float
    hr_phase: float  # beats since the start of the sampled window
    alt_m: float
    dist_m: float
    lat: float
    lon: float
    tel: Telemetry
    ctx: RideContext
    cfg: OverlayConfig


@dataclass
class Telemetry:
    fps: float
    pre: int  # frames of history before the clip
    n: int  # frames in the clip
    e: FloatArray  # ride elapsed seconds per frame
    valid: BoolArray
    speed_kmh: FloatArray
    speed_trig_kmh: FloatArray
    grade_pct: FloatArray
    power_w: FloatArray
    power_trig_w: FloatArray
    hr_bpm: FloatArray
    hr_trig_bpm: FloatArray
    hr_phase: FloatArray
    alt_m: FloatArray
    dist_m: FloatArray
    lat: FloatArray
    lon: FloatArray
    map_on: BoolArray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    map_label: list[str | None] = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.pre + self.n

    def t(self, k: int) -> float:
        return (k - self.pre) / self.fps

    def state(self, k: int, ctx: RideContext, cfg: OverlayConfig) -> FrameState:
        return FrameState(
            f=k - self.pre,
            k=k,
            t=self.t(k),
            elapsed=float(self.e[k]),
            valid=bool(self.valid[k]),
            speed_kmh=float(self.speed_kmh[k]),
            speed_trig_kmh=float(self.speed_trig_kmh[k]),
            grade_pct=float(self.grade_pct[k]),
            power_w=float(self.power_w[k]),
            power_trig_w=float(self.power_trig_w[k]),
            hr_bpm=float(self.hr_bpm[k]),
            hr_trig_bpm=float(self.hr_trig_bpm[k]),
            hr_phase=float(self.hr_phase[k]),
            alt_m=float(self.alt_m[k]),
            dist_m=float(self.dist_m[k]),
            lat=float(self.lat[k]),
            lon=float(self.lon[k]),
            tel=self,
            ctx=ctx,
            cfg=cfg,
        )


# ---- ride rows -----------------------------------------------------------------------


def _col(df: pd.DataFrame, name: str) -> FloatArray:
    if name in df.columns:
        return df[name].to_numpy(dtype=np.float64, na_value=np.nan)
    return np.full(len(df), np.nan)


def _smooth(df: pd.DataFrame, name: str, rows: int) -> FloatArray:
    if name not in df.columns:
        return np.full(len(df), np.nan)
    s = df[name].rolling(max(rows, 1), center=True, min_periods=1).mean()
    return s.to_numpy(dtype=np.float64, na_value=np.nan)


def _check(ride: FitRide) -> pd.DataFrame:
    df = ride.data
    if len(df) < 2:
        raise ValueError("ride has fewer than two records")
    return df


def _ride_t0(df: pd.DataFrame) -> datetime:
    t0: datetime = df["timestamp"].iloc[0].to_pydatetime()
    return t0


def normal_power(ride: FitRide, cfg: OverlayConfig) -> float:
    """The rider's "normal" power: ``cfg.normal_power_w`` or a high percentile of the ride."""
    if cfg.normal_power_w:
        return float(cfg.normal_power_w)
    p = _smooth(_check(ride), "power_w", cfg.power_smooth_rows)
    pos = p[np.isfinite(p) & (p > 0)]
    return float(np.percentile(pos, cfg.normal_power_percentile)) if len(pos) else NAN


def build_context(ride: FitRide, cfg: OverlayConfig) -> RideContext:
    df = _check(ride)
    power = _col(df, "power_w")
    hr = _col(df, "heart_rate")
    max_hr = float(cfg.max_hr) if cfg.max_hr else NAN
    if not cfg.max_hr and np.isfinite(hr).any():
        max_hr = float(np.nanmax(hr))
    peak = float(np.nanmax(power)) if np.isfinite(power).any() else NAN
    return RideContext(
        normal_power_w=normal_power(ride, cfg),
        peak_power_w=peak,
        max_hr=max_hr,
        climbs=tuple(detect_climbs(ride, cfg)),
        route_t=_col(df, "elapsed_s"),
        route_lat=_col(df, "lat"),
        route_lon=_col(df, "lon"),
    )


def detect_climbs(ride: FitRide, cfg: OverlayConfig) -> list[Climb]:
    """Sustained climbs (same hysteresis as moments.py) with a profile up to the high point."""
    df = _check(ride)
    t = _col(df, "elapsed_s")
    grade = _col(df, "grade_pct")
    alt = _col(df, "altitude_smooth_m")
    if not np.isfinite(alt).any():
        alt = _col(df, "altitude_m")
    dist = _col(df, "distance_m")
    lat, lon = _col(df, "lat"), _col(df, "lon")
    brk = [bool(x > cfg.climb_break_gap_s) for x in _col(df, "dt_s")]
    runs = hysteresis(grade.tolist(), cfg.climb_enter_pct, cfg.climb_exit_pct, brk)
    runs = merge_close(runs, t, cfg.climb_merge_gap_s, brk)
    out: list[Climb] = []
    for i, j in runs:
        if t[j] - t[i] < cfg.climb_min_s:
            continue
        seg = alt[i : j + 1]
        if not np.isfinite(seg).any():
            continue
        top = i + int(np.argmax(np.where(np.isfinite(seg), seg, -np.inf)))
        first = i + int(np.flatnonzero(np.isfinite(seg))[0])
        if top <= first or alt[top] - alt[first] < cfg.climb_min_gain_m:
            continue
        sl = slice(first, top + 1)
        ok = np.isfinite(alt[sl]) & np.isfinite(dist[sl])
        if ok.sum() < 2:
            continue
        d = dist[sl][ok] - dist[sl][ok][0]
        keep = np.unique(np.linspace(0, len(d) - 1, min(len(d), 200)).astype(int))
        out.append(
            Climb(
                start_elapsed=float(t[first]),
                top_elapsed=float(t[top]),
                start_alt=float(alt[first]),
                top_alt=float(alt[top]),
                name=_name_near(t, lat, lon, top, cfg),
                start_dist_m=float(dist[sl][ok][0]),
                dist_m=d[keep],
                alt_m=alt[sl][ok][keep],
            )
        )
    return out


def _name_near(
    t: FloatArray, lat: FloatArray, lon: FloatArray, top: int, cfg: OverlayConfig
) -> str | None:
    near = np.flatnonzero(np.abs(t - t[top]) <= cfg.summit_name_slack_s)
    best: tuple[float, str] | None = None
    for spot in cfg.spots:
        d = distance_to_spot_m(lat[near], lon[near], spot)
        d = d[np.isfinite(d)]
        if len(d) and float(d.min()) <= spot.radius_m and (best is None or d.min() < best[0]):
            best = (float(d.min()), spot.name)
    return best[1] if best else None


# ---- resampling ----------------------------------------------------------------------


def _to_utc(ts: datetime) -> pd.Timestamp:
    p = pd.Timestamp(ts)
    if p.tzinfo is None:
        raise ValueError("start/end times must be timezone-aware (UTC)")
    return p.tz_convert("UTC")


def clip_frames(start_utc: datetime, end_utc: datetime, fps: float) -> int:
    n = round((_to_utc(end_utc) - _to_utc(start_utc)).total_seconds() * fps)
    if n < 1:
        raise ValueError("clip has no frames (end_utc must be after start_utc)")
    return n


def sample_telemetry(
    ride: FitRide,
    start_utc: datetime,
    end_utc: datetime,
    fps: float,
    cfg: OverlayConfig,
    ctx: RideContext,
    pre_s: float | None = None,
) -> Telemetry:
    """Resample ``ride`` to the frame times of the clip ``[start_utc, end_utc)``."""
    df = _check(ride)
    n = clip_frames(start_utc, end_utc, fps)
    pre = round((cfg.graph_window_s if pre_s is None else pre_s) * fps)
    t_rows = _col(df, "elapsed_s")
    t0 = _ride_t0(df)
    clip0 = (_to_utc(start_utc) - pd.Timestamp(t0)).total_seconds()
    e = clip0 + (np.arange(-pre, n, dtype=np.float64)) / fps

    idx = np.clip(np.searchsorted(t_rows, e, side="right") - 1, 0, len(t_rows) - 2)
    span = t_rows[idx + 1] - t_rows[idx]
    safe_span = np.where(span > 0, span, 1.0)
    frac = np.clip((e - t_rows[idx]) / safe_span, 0.0, 1.0)
    valid: BoolArray = (e >= t_rows[0] - 1e-6) & (e <= t_rows[-1] + 1e-6) & (span <= cfg.max_gap_s)

    def lerp(col: FloatArray) -> FloatArray:
        v = col[idx] + (col[idx + 1] - col[idx]) * frac
        return np.where(valid, v, np.nan)

    speed = lerp(_col(df, "speed_mps") * 3.6)
    speed_trig = lerp(_smooth(df, "speed_mps", 3) * 3.6)
    hr = lerp(_col(df, "heart_rate"))
    phase = np.cumsum(np.nan_to_num(hr, nan=0.0) / 60.0 / fps)
    tel = Telemetry(
        fps=fps,
        pre=pre,
        n=n,
        e=e,
        valid=valid,
        speed_kmh=speed,
        speed_trig_kmh=speed_trig,
        grade_pct=lerp(_col(df, "grade_pct")),
        power_w=lerp(_smooth(df, "power_w", 3)),
        power_trig_w=lerp(_smooth(df, "power_w", cfg.power_smooth_rows)),
        hr_bpm=hr,
        hr_trig_bpm=lerp(_smooth(df, "heart_rate", cfg.hr_smooth_rows)),
        hr_phase=phase,
        alt_m=lerp(
            _col(df, "altitude_smooth_m")
            if np.isfinite(_col(df, "altitude_smooth_m")).any()
            else _col(df, "altitude_m")
        ),
        dist_m=lerp(_col(df, "distance_m")),
        lat=lerp(_col(df, "lat")),
        lon=lerp(_col(df, "lon")),
    )
    _map_windows(tel, cfg)
    return tel


def _map_windows(tel: Telemetry, cfg: OverlayConfig) -> None:
    """Frames where the mini map is wanted: the opening seconds, and just after reaching a spot."""
    on = np.zeros(tel.total, dtype=bool)
    label: list[str | None] = [None] * tel.total
    open_f = round(cfg.map_open_s * tel.fps)
    on[tel.pre : tel.pre + open_f] = True
    spot_f = max(1, round(cfg.map_spot_s * tel.fps))
    merge_f = round(cfg.map_spot_merge_s * tel.fps)
    for spot in cfg.spots:
        d = distance_to_spot_m(tel.lat, tel.lon, spot)
        inside = np.isfinite(d) & (d <= spot.radius_m) & tel.valid
        runs: list[tuple[int, int]] = []
        start: int | None = None
        for i in range(tel.total + 1):
            if i < tel.total and inside[i]:
                if start is None:
                    start = i
            elif start is not None:
                runs.append((start, i - 1))
                start = None
        merged: list[tuple[int, int]] = []
        for r in runs:
            if merged and r[0] - merged[-1][1] <= merge_f:
                merged[-1] = (merged[-1][0], r[1])
            else:
                merged.append(r)
        for a, _b in merged:
            hi = min(a + spot_f, tel.total)
            on[a:hi] = True
            for k in range(a, hi):
                label[k] = label[k] or spot.name
        for kk in np.flatnonzero(inside[tel.pre : tel.pre + open_f]) + tel.pre:
            label[int(kk)] = label[int(kk)] or spot.name
    tel.map_on = on
    tel.map_label = label


def finite(x: float) -> bool:
    return not math.isnan(x)
