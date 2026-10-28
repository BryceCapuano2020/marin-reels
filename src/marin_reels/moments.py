"""Find candidate moments (climbs, descents, spikes, summits, stops, spots) in telemetry.

Input is a :class:`~marin_reels.fit.FitRide`; output is a time-sorted list of
:class:`Moment` windows, each one a potential video clip. Every threshold lives in
:class:`MomentConfig`.

How windows are built, per kind:

1. Hysteresis: a run starts when the signal passes *enter* and extends back to where it
   crossed *exit*, and ends when it falls below *exit*. Recording gaps (``dt_s`` above
   ``break_gap_s``) always end a run, and NaN counts as "below".
2. Runs separated by less than a merge gap are merged, then runs shorter than the minimum
   duration (or gain) are dropped.
3. The *core* of a window is capped at ``max_clip_s - lead_in_s - lead_out_s``. Longer
   runs keep their highlight stretch (steepest, fastest, hardest), but tags still describe
   the whole run.
4. The core is padded by ``lead_in_s`` / ``lead_out_s``, so a window is never longer than
   ``max_clip_s`` (kept under Instagram's 90 s Reel limit).

"Normal" for the rider comes from the ride itself, see ``MomentConfig.ftp_w`` and
``MomentConfig.max_hr``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import numpy.typing as npt

from marin_reels.fit import FitRide
from marin_reels.spots import SPOTS, Spot, distance_to_spot_m

FloatArray = npt.NDArray[np.float64]
Tag = float | str
Run = tuple[int, int]  # inclusive row range

KINDS = (
    "fast_descent",
    "steep_climb",
    "climb",
    "summit",
    "power_spike",
    "hr_peak",
    "stop",
    "spot",
)


@dataclass(frozen=True)
class MomentConfig:
    # Shared
    break_gap_s: float = 5.0  # a record-to-record gap longer than this ends any run
    lead_in_s: float = 4.0  # padding before the core of a window
    lead_out_s: float = 4.0  # padding after the core
    max_clip_s: float = 85.0  # hard cap on a padded window (Reels allow 90 s)
    # Fast descents (speed, km/h)
    descent_enter_kmh: float = 50.0
    descent_exit_kmh: float = 40.0
    descent_min_s: float = 5.0
    descent_merge_gap_s: float = 10.0
    # Steep stretches (grade, %)
    steep_enter_pct: float = 8.0
    steep_exit_pct: float = 5.0
    steep_min_s: float = 10.0
    steep_merge_gap_s: float = 10.0
    # Sustained climbs (lower grade thresholds, long minimum duration and gain)
    climb_enter_pct: float = 3.5
    climb_exit_pct: float = 1.5
    climb_min_s: float = 90.0
    climb_min_gain_m: float = 30.0
    climb_merge_gap_s: float = 30.0
    # Summit: window from lead to trail seconds around the highest point of a climb
    summit_lead_s: float = 15.0
    summit_trail_s: float = 5.0
    # Power spikes. "Normal" power is ftp_w if given, otherwise the
    # `normal_power_percentile` of the ride's smoothed non-zero power.
    ftp_w: float | None = None
    normal_power_percentile: float = 90.0
    power_spike_factor: float = 1.5  # enter above normal * this
    power_exit_factor: float = 1.2  # exit below normal * this
    power_smooth_rows: int = 5
    power_min_s: float = 3.0
    power_merge_gap_s: float = 5.0
    # Heart rate top zone, as a fraction of max_hr (default: the ride's own max)
    max_hr: float | None = None
    hr_enter_frac: float = 0.90
    hr_exit_frac: float = 0.85
    hr_smooth_rows: int = 5
    hr_min_s: float = 20.0
    hr_merge_gap_s: float = 15.0
    # Stops: speed below stop_speed_mps for stop_min_s, or a recording gap >= stop_gap_s
    stop_speed_mps: float = 0.5
    stop_min_s: float = 20.0
    stop_gap_s: float = 30.0
    stop_merge_gap_s: float = 10.0
    # Named spots
    spots: tuple[Spot, ...] = field(default=SPOTS)
    spot_merge_gap_s: float = 60.0  # re-entering the radius within this is the same pass

    @property
    def core_cap_s(self) -> float:
        return max(self.max_clip_s - self.lead_in_s - self.lead_out_s, 1.0)


@dataclass(frozen=True)
class Moment:
    kind: str
    start: datetime  # UTC, includes lead-in
    end: datetime  # UTC, includes lead-out
    start_elapsed_s: float
    end_elapsed_s: float
    score: float  # 0-1, comparable within a kind only
    tags: dict[str, Tag] = field(default_factory=dict)
    spot: str | None = None
    peak_elapsed_s: float | None = None  # moment of peak effort/speed inside the window

    @property
    def duration_s(self) -> float:
        return self.end_elapsed_s - self.start_elapsed_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "start_elapsed_s": round(self.start_elapsed_s, 1),
            "end_elapsed_s": round(self.end_elapsed_s, 1),
            "duration_s": round(self.duration_s, 1),
            "score": round(self.score, 3),
            "tags": dict(self.tags),
            "spot": self.spot,
            "peak_elapsed_s": None
            if self.peak_elapsed_s is None
            else round(self.peak_elapsed_s, 1),
        }


def _clip01(x: float) -> float:
    return 0.0 if math.isnan(x) else min(max(x, 0.0), 1.0)


def _hysteresis(v: list[float], enter: float, exit_: float, brk: list[bool]) -> list[Run]:
    """Runs where ``v`` rose above ``enter`` and stayed at or above ``exit_``."""
    runs: list[Run] = []
    start: int | None = None
    for i, x in enumerate(v):
        if start is not None and brk[i]:
            runs.append((start, i - 1))
            start = None
        if start is None:
            if x > enter:
                s = i
                while s > 0 and not brk[s] and v[s - 1] >= exit_:
                    s -= 1
                start = s
        elif not x >= exit_:  # also true for NaN
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(v) - 1))
    return runs


def _merge_close(
    runs: list[Run], t: FloatArray, gap_s: float, brk: list[bool] | None = None
) -> list[Run]:
    """Merge runs closer than ``gap_s``; never across a recording break if ``brk`` is given."""
    out: list[Run] = []
    for r in runs:
        if (
            out
            and t[r[0]] - t[out[-1][1]] <= gap_s
            and not (brk is not None and any(brk[out[-1][1] + 1 : r[0] + 1]))
        ):
            out[-1] = (out[-1][0], r[1])
        else:
            out.append(r)
    return out


class _Detector:
    def __init__(self, ride: FitRide, cfg: MomentConfig) -> None:
        df = ride.data
        self.cfg = cfg
        self.n = len(df)
        self.t0: datetime = df["timestamp"].iloc[0].to_pydatetime()
        self.t = df["elapsed_s"].to_numpy(dtype=np.float64)
        dt = df["dt_s"].to_numpy(dtype=np.float64)
        self.brk = [bool(x > cfg.break_gap_s) for x in dt]
        speed = df["speed_mps"].rolling(3, center=True, min_periods=1).mean()
        self.speed_mps = df["speed_mps"].to_numpy(dtype=np.float64)
        self.speed_kmh = (speed * 3.6).to_numpy(dtype=np.float64)
        self.grade = df["grade_pct"].to_numpy(dtype=np.float64)
        self.alt = df["altitude_smooth_m"].to_numpy(dtype=np.float64)
        self.dist = df["distance_m"].to_numpy(dtype=np.float64)
        self.lat = df["lat"].to_numpy(dtype=np.float64)
        self.lon = df["lon"].to_numpy(dtype=np.float64)
        self.power = (
            df["power_w"].rolling(max(cfg.power_smooth_rows, 1), center=True, min_periods=1).mean()
        ).to_numpy(dtype=np.float64)
        self.power_raw = df["power_w"].to_numpy(dtype=np.float64)
        self.hr = (
            df["heart_rate"].rolling(max(cfg.hr_smooth_rows, 1), center=True, min_periods=1).mean()
        ).to_numpy(dtype=np.float64)
        self.hr_raw = df["heart_rate"].to_numpy(dtype=np.float64)
        self.moments: list[Moment] = []
        self.spot_passes: list[tuple[str, float, float]] = []  # name, start_s, end_s

    # ---- helpers -------------------------------------------------------------------

    def _row_range(self, c0: float, c1: float) -> Run:
        i = int(np.searchsorted(self.t, c0, side="left"))
        j = int(np.searchsorted(self.t, c1, side="right")) - 1
        i = min(i, self.n - 1)
        return i, max(j, i)

    def _stats(self, i: int, j: int) -> dict[str, Tag]:
        tags: dict[str, Tag] = {"duration_s": round(float(self.t[j] - self.t[i]), 1)}

        def put(key: str, value: float, nd: int = 1) -> None:
            if not math.isnan(value):
                tags[key] = round(float(value), nd)

        def nanagg(fn: Any, a: FloatArray) -> float:
            seg = a[i : j + 1]
            return float(fn(seg)) if np.isfinite(seg).any() else math.nan

        alt = self.alt[i : j + 1]
        fin = np.flatnonzero(np.isfinite(alt))
        dist = self.dist[j] - self.dist[i]
        put("distance_m", dist, 0)
        if len(fin):
            a0, a1 = alt[fin[0]], alt[fin[-1]]
            put("gain_m", nanagg(np.nanmax, self.alt) - nanagg(np.nanmin, self.alt), 0)
            if dist >= 20.0:
                put("avg_grade_pct", (a1 - a0) / dist * 100.0)
            put("top_elevation_m", nanagg(np.nanmax, self.alt), 0)
        put("max_grade_pct", nanagg(np.nanmax, self.grade))
        put("peak_speed_kmh", nanagg(np.nanmax, self.speed_kmh))
        put("avg_speed_kmh", nanagg(np.nanmean, self.speed_mps) * 3.6)
        put("peak_power_w", nanagg(np.nanmax, self.power_raw), 0)
        put("avg_power_w", nanagg(np.nanmean, self.power_raw), 0)
        put("peak_hr", nanagg(np.nanmax, self.hr_raw), 0)
        put("avg_hr", nanagg(np.nanmean, self.hr_raw), 0)
        return tags

    def _best_stretch(self, i: int, j: int, weight: FloatArray) -> Run:
        """Rows [a, b] within [i, j], at most ``core_cap_s`` long, with the largest weight sum."""
        cap = self.cfg.core_cap_s
        if self.t[j] - self.t[i] <= cap:
            return i, j
        w = np.nan_to_num(weight[i : j + 1], nan=0.0)
        cs = np.concatenate([[0.0], np.cumsum(w)])
        best, best_ab = -1.0, (i, i)
        for a in range(i, j + 1):
            b = int(np.searchsorted(self.t, self.t[a] + cap, side="right")) - 1
            b = min(b, j)
            total = cs[b - i + 1] - cs[a - i]
            if total >= best:  # ties go to the later stretch (nearer the top / end)
                best, best_ab = total, (a, b)
        return best_ab

    def _emit(
        self,
        kind: str,
        c0: float,
        c1: float,
        score: float,
        tags: dict[str, Tag],
        peak_t: float | None = None,
        spot: str | None = None,
    ) -> None:
        cfg = self.cfg
        start = max(c0 - cfg.lead_in_s, 0.0)
        end = min(c1 + cfg.lead_out_s, float(self.t[-1]))
        self.moments.append(
            Moment(
                kind=kind,
                start=self.t0 + timedelta(seconds=start),
                end=self.t0 + timedelta(seconds=end),
                start_elapsed_s=start,
                end_elapsed_s=end,
                score=round(_clip01(score), 3),
                tags=tags,
                spot=spot,
                peak_elapsed_s=peak_t,
            )
        )

    def _runs(
        self,
        values: FloatArray,
        enter: float,
        exit_: float,
        merge_gap_s: float,
        min_s: float,
    ) -> list[Run]:
        runs = _hysteresis(values.tolist(), enter, exit_, self.brk)
        runs = _merge_close(runs, self.t, merge_gap_s, self.brk)
        return [r for r in runs if self.t[r[1]] - self.t[r[0]] >= min_s]

    def _emit_run(
        self,
        kind: str,
        run: Run,
        weight: FloatArray,
        score: float,
        tags: dict[str, Tag],
    ) -> None:
        a, b = self._best_stretch(*run, weight)
        w = np.nan_to_num(weight[a : b + 1], nan=-np.inf)
        peak = int(np.argmax(w)) + a
        self._emit(kind, float(self.t[a]), float(self.t[b]), score, tags, float(self.t[peak]))

    # ---- detectors -----------------------------------------------------------------

    def descents(self) -> None:
        c = self.cfg
        for run in self._runs(
            self.speed_kmh,
            c.descent_enter_kmh,
            c.descent_exit_kmh,
            c.descent_merge_gap_s,
            c.descent_min_s,
        ):
            tags = self._stats(*run)
            peak = float(tags.get("peak_speed_kmh", 0.0))
            dur = float(tags["duration_s"])
            score = 0.7 * _clip01((peak - c.descent_enter_kmh) / 25.0) + 0.3 * _clip01(dur / 40.0)
            self._emit_run("fast_descent", run, self.speed_kmh, score, tags)

    def steep(self) -> None:
        c = self.cfg
        for run in self._runs(
            self.grade, c.steep_enter_pct, c.steep_exit_pct, c.steep_merge_gap_s, c.steep_min_s
        ):
            tags = self._stats(*run)
            avg = float(tags.get("avg_grade_pct", 0.0))
            dur = float(tags["duration_s"])
            score = 0.6 * _clip01((avg - c.steep_enter_pct) / 6.0 + 0.3) + 0.4 * _clip01(dur / 60.0)
            self._emit_run("steep_climb", run, np.maximum(self.grade, 0.0), score, tags)

    def climbs(self) -> None:
        c = self.cfg
        for run in self._runs(
            self.grade, c.climb_enter_pct, c.climb_exit_pct, c.climb_merge_gap_s, c.climb_min_s
        ):
            tags = self._stats(*run)
            gain = float(tags.get("gain_m", 0.0))
            if gain < c.climb_min_gain_m:
                continue
            avg = float(tags.get("avg_grade_pct", 0.0))
            score = 0.5 * _clip01(gain / 200.0) + 0.5 * _clip01(avg / 10.0)
            self._emit_run("climb", run, np.maximum(self.grade, 0.0), score, tags)
            # Summit: the highest point of the climb.
            seg = np.where(
                np.isfinite(self.alt[run[0] : run[1] + 1]), self.alt[run[0] : run[1] + 1], -np.inf
            )
            top = int(np.argmax(seg)) + run[0]
            c0 = max(float(self.t[top]) - c.summit_lead_s, float(self.t[run[0]]))
            c1 = float(self.t[top]) + c.summit_trail_s
            stags = dict(tags)
            self._emit("summit", c0, c1, score, stags, float(self.t[top]))

    def power_spikes(self) -> None:
        c = self.cfg
        pos = self.power[np.isfinite(self.power) & (self.power > 0)]
        if len(pos) == 0:
            return
        normal = c.ftp_w if c.ftp_w else float(np.percentile(pos, c.normal_power_percentile))
        enter, exit_ = normal * c.power_spike_factor, normal * c.power_exit_factor
        for run in self._runs(self.power, enter, exit_, c.power_merge_gap_s, c.power_min_s):
            tags = self._stats(*run)
            tags["normal_power_w"] = round(normal, 0)
            peak = float(tags.get("peak_power_w", enter))
            score = _clip01((peak - enter) / (enter * 0.6)) * 0.8 + 0.2
            self._emit_run("power_spike", run, self.power, score, tags)

    def hr_peaks(self) -> None:
        c = self.cfg
        finite = self.hr_raw[np.isfinite(self.hr_raw)]
        if len(finite) == 0:
            return
        max_hr = c.max_hr if c.max_hr else float(finite.max())
        enter, exit_ = max_hr * c.hr_enter_frac, max_hr * c.hr_exit_frac
        for run in self._runs(self.hr, enter, exit_, c.hr_merge_gap_s, c.hr_min_s):
            tags = self._stats(*run)
            tags["max_hr_ref"] = round(max_hr, 0)
            peak = float(tags.get("peak_hr", enter))
            dur = float(tags["duration_s"])
            score = 0.6 * _clip01((peak - enter) / max(max_hr - enter, 1.0)) + 0.4 * _clip01(
                dur / 120.0
            )
            self._emit_run("hr_peak", run, self.hr, score, tags)

    def stops(self) -> None:
        c = self.cfg
        spans: list[tuple[float, float, float]] = []  # start, end, recording-gap seconds
        stationary = np.isfinite(self.speed_mps) & (self.speed_mps < c.stop_speed_mps)
        start: int | None = None
        for i in range(self.n + 1):
            if i < self.n and stationary[i]:
                if start is None:
                    start = i
            elif start is not None:
                spans.append((float(self.t[start]), float(self.t[i - 1]), 0.0))
                start = None
        for k in range(1, self.n):
            gap = float(self.t[k] - self.t[k - 1])
            if gap >= c.stop_gap_s:
                spans.append((float(self.t[k - 1]), float(self.t[k]), gap))
        spans.sort()
        merged: list[tuple[float, float, float]] = []
        for s, e, g in spans:
            if merged and s - merged[-1][1] <= c.stop_merge_gap_s:
                ps, pe, pg = merged[-1]
                merged[-1] = (ps, max(pe, e), pg + g)
            else:
                merged.append((s, e, g))
        for s, e, g in merged:
            dur = e - s
            if dur < c.stop_min_s:
                continue
            i, j = self._row_range(s, e)
            tags: dict[str, Tag] = {"duration_s": round(dur, 1)}
            if g > 0:
                tags["recording_gap_s"] = round(g, 1)
            if math.isfinite(self.alt[i]):
                tags["elevation_m"] = round(float(self.alt[i]), 0)
            # A stop clip is the arrival; the rest of a long stop is uninteresting.
            self._emit("stop", s, min(e, s + c.core_cap_s), _clip01(dur / 300.0), tags, s)

    def spots(self) -> None:
        c = self.cfg
        for spot in c.spots:
            d = distance_to_spot_m(self.lat, self.lon, spot)
            inside = np.isfinite(d) & (d <= spot.radius_m)
            runs: list[Run] = []
            start: int | None = None
            for i in range(self.n + 1):
                if i < self.n and inside[i]:
                    if start is None:
                        start = i
                elif start is not None:
                    runs.append((start, i - 1))
                    start = None
            for i, j in _merge_close(runs, self.t, c.spot_merge_gap_s):
                seg = np.where(inside[i : j + 1], d[i : j + 1], np.inf)
                near = int(np.argmin(seg)) + i
                c0, c1 = float(self.t[i]), float(self.t[j])
                self.spot_passes.append((spot.name, c0, c1))
                cap = c.core_cap_s
                if c1 - c0 > cap:
                    mid = float(self.t[near])
                    c0 = max(c0, mid - cap / 2)
                    c1 = min(c1, c0 + cap)
                tags = self._stats(*self._row_range(float(self.t[i]), float(self.t[j])))
                tags["closest_m"] = round(float(d[near]), 0)
                score = 0.5 + 0.5 * (1.0 - float(d[near]) / spot.radius_m)
                self._emit("spot", c0, c1, score, tags, float(self.t[near]), spot=spot.name)

    def run(self) -> list[Moment]:
        self.descents()
        self.steep()
        self.climbs()
        self.power_spikes()
        self.hr_peaks()
        self.stops()
        self.spots()
        moments = _dedupe(self.moments, self.cfg.max_clip_s)
        moments = self._attach_spots(moments)
        moments.sort(key=lambda m: (m.start_elapsed_s, KINDS.index(m.kind)))
        return moments

    def _attach_spots(self, moments: list[Moment]) -> list[Moment]:
        out: list[Moment] = []
        for m in moments:
            if m.kind == "spot":
                out.append(m)
                continue
            names: list[str] = []
            for name, s, e in sorted(self.spot_passes, key=lambda p: p[1]):
                if m.start_elapsed_s <= e and s <= m.end_elapsed_s and name not in names:
                    names.append(name)
            out.append(replace(m, spot=", ".join(names)) if names else m)
        return out


def _dedupe(moments: list[Moment], max_clip_s: float) -> list[Moment]:
    """Merge overlapping windows of the same kind (and spot).

    The union is kept (with the tags and score of the better window) if it still fits in
    ``max_clip_s``; otherwise only the higher-scoring window survives.
    """
    kept: list[Moment] = []
    for m in sorted(moments, key=lambda m: m.start_elapsed_s):
        for idx in range(len(kept) - 1, -1, -1):
            k = kept[idx]
            if k.kind != m.kind or k.spot != m.spot or m.start_elapsed_s >= k.end_elapsed_s:
                continue
            best = m if m.score > k.score else k
            start, end = k.start_elapsed_s, max(k.end_elapsed_s, m.end_elapsed_s)
            if end - start <= max_clip_s:
                kept[idx] = replace(
                    best,
                    start=k.start,
                    start_elapsed_s=start,
                    end=k.end if k.end_elapsed_s >= m.end_elapsed_s else m.end,
                    end_elapsed_s=end,
                )
            else:
                kept[idx] = best
            break
        else:
            kept.append(m)
    return kept


def find_moments(ride: FitRide, config: MomentConfig | None = None) -> list[Moment]:
    """Return candidate moments in ``ride``, sorted by start time."""
    if ride.data.empty:
        return []
    return _Detector(ride, config or MomentConfig()).run()


# ---- presentation ------------------------------------------------------------------

_TABLE_TAGS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "fast_descent": (("peak_speed_kmh", "peak", "km/h"), ("avg_grade_pct", "grade", "%")),
    "steep_climb": (("avg_grade_pct", "grade", "%"), ("gain_m", "gain", "m")),
    "climb": (
        ("duration_s", "total", "s"),
        ("avg_grade_pct", "grade", "%"),
        ("gain_m", "gain", "m"),
        ("peak_hr", "hr", ""),
    ),
    "summit": (("top_elevation_m", "elev", "m"), ("gain_m", "gain", "m")),
    "power_spike": (("peak_power_w", "peak", "W"), ("normal_power_w", "normal", "W")),
    "hr_peak": (("peak_hr", "peak", "bpm"), ("duration_s", "total", "s")),
    "stop": (("duration_s", "total", "s"), ("recording_gap_s", "gap", "s")),
    "spot": (("closest_m", "closest", "m"),),
}


def _hms(sec: float) -> str:
    h, rem = divmod(int(round(sec)), 3600)
    return f"{h}:{rem // 60:02d}:{rem % 60:02d}"


def format_moments_table(moments: list[Moment]) -> str:
    if not moments:
        return "No moments found."
    rows = [("kind", "start", "end", "dur", "score", "tags", "spot")]
    for m in moments:
        parts = []
        for key, label, unit in _TABLE_TAGS.get(m.kind, ()):
            v = m.tags.get(key)
            if isinstance(v, float | int):
                parts.append(
                    f"{label} {v:g}{unit if unit in ('%',) else ' ' + unit if unit else ''}"
                )
        rows.append(
            (
                m.kind,
                _hms(m.start_elapsed_s),
                _hms(m.end_elapsed_s),
                f"{m.duration_s:.0f}s",
                f"{m.score:.2f}",
                ", ".join(parts),
                m.spot or "",
            )
        )
    widths = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
    lines = [
        "  ".join(cell.ljust(w) for cell, w in zip(r, widths, strict=True)).rstrip() for r in rows
    ]
    return "\n".join(lines)
