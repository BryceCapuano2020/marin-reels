"""Align the camera clock to the .fit timeline.

Contract (see docs/ARCHITECTURE.md): ``fit_utc = video_start_utc + video_t + offset_s`` where
``video_start_utc`` is the start time read from the container metadata (after the configured
timezone handling; returned in ``SyncResult.video_start_utc``) and ``offset_s`` is what
:func:`estimate_offset` returns.

Two stages:

1. **Coarse (metadata).** ``creation_time`` from ``ffprobe``. Cameras and exporters disagree
   about what it means (local wall time labelled as UTC, export time rather than capture time,
   end rather than start of the recording), so the config says how to read it, and a start that
   falls outside the ride's time span is flagged as low confidence.
2. **Fine (motion).** A "video motion" signal (mean absolute difference between consecutive
   downscaled grayscale frames, binned to a 2 Hz grid) is cross-correlated against a "moving"
   signal from the fit (speed above a threshold; recording gaps count as stopped, since the
   head unit does not record while stopped). Stops are the strongest anchors: going still is a
   sharp edge in both signals. Confidence comes from the correlation peak height and its
   ratio to the best peak elsewhere.

Insta360 Studio exports one file per recording, so a ride with several recordings is a list of
:class:`VideoSegment`; :func:`estimate_offsets` returns one :class:`SyncResult` per file.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
import pandas as pd

from marin_reels.fit import FitRide

Method = Literal["metadata", "motion", "manual"]
FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SyncConfig:
    """Tunables for sync."""

    # metadata interpretation
    camera_tz: str = "America/Los_Angeles"  # zone of the camera's wall clock
    metadata_is_local: bool = False  # creation_time says Z/UTC but is really camera-local time
    metadata_is_end: bool = False  # creation_time is when the file was finished, not started
    span_slack_s: float = 600.0  # a start this far before the ride start is still plausible
    try_alternatives: bool = True  # if the start is implausible, also try other readings
    metadata_confidence_in_span: float = 0.5
    metadata_confidence_out_of_span: float = 0.1
    # video motion signal
    sample_fps: float = 4.0  # frames per second decoded for the motion signal
    frame_width: int = 64
    frame_height: int = 32  # equirect is 2:1
    # fit signal
    moving_speed_mps: float = 0.8  # at or below this counts as stopped
    gap_tol_s: float = 1.0  # no record within this long = stopped (Wahoo skips stopped time)
    min_stop_s: float = 8.0  # shortest still/moving run that counts as an anchor event
    # correlation
    grid_hz: float = 2.0
    smooth_s: float = 2.0  # box smoothing applied to both signals
    search_window_s: float = 600.0  # +/- around the coarse start
    min_overlap_s: float = 30.0
    min_overlap_frac: float = 0.8  # of the video; partial overlaps correlate spuriously high
    peak_exclusion_s: float = 8.0  # peaks closer than this to the best are the same peak
    min_motion_confidence: float = 0.4  # below this the motion result is not trusted
    # anchor verification
    event_search_s: float = 8.0  # look this far either side of the predicted edge
    still_level: float = 0.35  # normalised motion below this = still
    verify_tolerance_s: float = 2.0


@dataclass(frozen=True)
class VideoSegment:
    """One video file; ``start_utc`` overrides the container metadata when given."""

    path: Path
    start_utc: datetime | None = None


@dataclass(frozen=True)
class SyncAnchor:
    """A fit event (stop or start) and what the video showed around it."""

    kind: Literal["stop", "start"]
    fit_utc: datetime
    video_t_s: float  # where the fit event lands in the video at the chosen offset
    residual_s: float | None  # video edge time minus predicted; None if no edge was found


@dataclass(frozen=True)
class SyncResult:
    offset_s: float
    confidence: float  # 0-1
    method: Method
    anchors: list[SyncAnchor] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    video_start_utc: datetime | None = None  # the start offset_s is relative to
    path: Path | None = None


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    anchors: list[SyncAnchor]
    median_abs_residual_s: float | None
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MotionSignal:
    """Normalised motion (0 still .. 1 moving) on a regular grid starting at video t=0."""

    values: FloatArray
    grid_hz: float

    @property
    def duration_s(self) -> float:
        return len(self.values) / self.grid_hz


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


# --------------------------------------------------------------------------- metadata


@dataclass(frozen=True)
class VideoInfo:
    creation_time: datetime | None  # may be naive
    duration_s: float | None


def probe_video(path: Path) -> VideoInfo:
    """Read ``creation_time`` and duration with ffprobe."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_entries",
            "format=duration:format_tags=creation_time:stream_tags=creation_time",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    data = json.loads(out or "{}")
    tags = [data.get("format", {}).get("tags", {})] + [
        s.get("tags", {}) for s in data.get("streams", [])
    ]
    created: datetime | None = None
    for t in tags:
        raw = t.get("creation_time")
        if raw:
            try:
                created = datetime.fromisoformat(raw)
            except ValueError:
                continue
            break
    dur = data.get("format", {}).get("duration")
    return VideoInfo(created, float(dur) if dur is not None else None)


def _ride_span(ride: FitRide) -> tuple[datetime, datetime]:
    ts = ride.data["timestamp"]
    return ts.iloc[0].to_pydatetime(), ts.iloc[-1].to_pydatetime()


def candidate_starts(info: VideoInfo, config: SyncConfig) -> list[tuple[str, datetime]]:
    """Plausible video start times; the configured reading comes first and defines the base."""
    if info.creation_time is None:
        return []
    tz = ZoneInfo(config.camera_tz)
    ct = info.creation_time
    wall = ct.replace(tzinfo=None)
    as_local = wall.replace(tzinfo=tz).astimezone(UTC)
    as_utc = ct.astimezone(UTC) if ct.tzinfo else as_local
    primary = as_local if (config.metadata_is_local or ct.tzinfo is None) else as_utc
    dur = timedelta(seconds=info.duration_s or 0.0)
    if config.metadata_is_end:
        primary -= dur
    cands = [("metadata", primary)]
    seen = {primary}
    for name, base in (("as UTC", as_utc), ("as camera-local", as_local)):
        for end_name, sh in (("start", timedelta(0)), ("end time", -dur)):
            c = base + sh
            if c not in seen:
                seen.add(c)
                cands.append((f"{name}, {end_name}", c))
    return cands


def _in_span(start: datetime, ride: FitRide, config: SyncConfig, dur: float | None) -> bool:
    r0, r1 = _ride_span(ride)
    slack = timedelta(seconds=config.span_slack_s)
    return r0 - slack <= start <= r1 + slack and start + timedelta(seconds=dur or 0.0) >= r0


# --------------------------------------------------------------------------- signals


def _box(x: FloatArray, width: int) -> FloatArray:
    if width <= 1 or len(x) == 0:
        return x
    pad = width // 2
    xp = np.pad(x, pad, mode="edge")
    return np.asarray(np.convolve(xp, np.ones(width) / width, mode="valid")[: len(x)])


def _smooth(x: FloatArray, config: SyncConfig) -> FloatArray:
    return _box(x, max(1, int(round(config.smooth_s * config.grid_hz))))


def fit_moving_signal(ride: FitRide, config: SyncConfig) -> FloatArray:
    """Unsmoothed 1.0 = moving / 0.0 = stopped on the grid, starting at the first fit record."""
    d = ride.data
    t = d["elapsed_s"].to_numpy(dtype=np.float64)
    speed = d["speed_mps"].to_numpy(dtype=np.float64)
    if len(t) == 0:
        return np.zeros(0)
    step = 1.0 / config.grid_hz
    g = np.arange(0.0, t[-1] + step / 2, step)
    hi = np.clip(np.searchsorted(t, g), 0, len(t) - 1)
    lo = np.clip(hi - 1, 0, len(t) - 1)
    nearest = np.where(np.abs(t[lo] - g) <= np.abs(t[hi] - g), lo, hi)
    near_dist = np.abs(t[nearest] - g)
    rec_moving = ~(speed <= config.moving_speed_mps)  # NaN speed counts as moving
    return (rec_moving[nearest] & (near_dist <= config.gap_tol_s)).astype(np.float64)


@dataclass(frozen=True)
class _Event:
    kind: Literal["stop", "start"]
    idx: int  # grid index in ride time


def fit_events(moving: FloatArray, config: SyncConfig) -> list[_Event]:
    """Stop (moving->still) and start (still->moving) edges between sustained runs."""
    b = moving > 0.5
    if len(b) == 0:
        return []
    min_n = int(round(config.min_stop_s * config.grid_hz))
    edges = np.flatnonzero(b[1:] != b[:-1]) + 1
    bounds = [0, *edges.tolist(), len(b)]
    events: list[_Event] = []
    for i in range(1, len(bounds) - 1):
        before = bounds[i] - bounds[i - 1]
        after = bounds[i + 1] - bounds[i]
        if before >= min_n and after >= min_n:
            events.append(_Event("start" if b[bounds[i]] else "stop", bounds[i]))
    return events


def video_motion_signal(path: Path, config: SyncConfig | None = None) -> MotionSignal:
    """Motion on the grid from ffmpeg: mean |frame diff| of small grayscale frames.

    Normalised by the 90th percentile (clipped to 0..1) so ``still_level`` works across
    footage; stabilised 360 footage changes everywhere while moving and is near-static when
    stopped.
    """
    cfg = config or SyncConfig()
    w, h = cfg.frame_width, cfg.frame_height
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-an",
            "-vf",
            f"fps={cfg.sample_fps},scale={w}:{h}:flags=area,format=gray",
            "-f",
            "rawvideo",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    raw_frames = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = len(raw_frames) // (w * h)
    if n < 2:
        return MotionSignal(np.zeros(0), cfg.grid_hz)
    frames = raw_frames[: n * w * h].reshape(n, w * h).astype(np.float32)
    diff = np.abs(np.diff(frames, axis=0)).mean(axis=1)
    # diff[i] sits between frames i and i+1: time (i + 0.5) / fps
    t = (np.arange(n - 1) + 0.5) / cfg.sample_fps
    nbins = int(math.ceil(n / cfg.sample_fps * cfg.grid_hz))
    bins = np.minimum((t * cfg.grid_hz).astype(int), nbins - 1)
    sums = np.bincount(bins, weights=diff, minlength=nbins)
    counts = np.bincount(bins, minlength=nbins)
    binned = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    s = pd.Series(binned).interpolate(limit_direction="both").to_numpy(dtype=np.float64)
    scale = float(np.percentile(s, 90))
    if scale < 0.05:  # effectively no motion anywhere (compression noise only)
        return MotionSignal(np.zeros_like(s), cfg.grid_hz)
    return MotionSignal(np.clip(s / scale, 0.0, 1.0), cfg.grid_hz)


# --------------------------------------------------------------------------- correlation


def _correlate(
    v: FloatArray, f: FloatArray, l0: int, lags: npt.NDArray[np.int64], min_n: int
) -> FloatArray:
    """Pearson r of video signal ``v[k]`` against fit signal ``f[k + l0 + lag]`` per lag."""
    out = np.full(len(lags), -np.inf)
    for i, lag in enumerate(lags):
        j0 = l0 + int(lag)
        k_lo, k_hi = max(0, -j0), min(len(v), len(f) - j0)
        if k_hi - k_lo < min_n:
            continue
        a = v[k_lo:k_hi]
        b = f[k_lo + j0 : k_hi + j0]
        a = a - a.mean()
        b = b - b.mean()
        den = math.sqrt(float(a @ a) * float(b @ b))
        if den > 1e-9:
            out[i] = float(a @ b) / den
    return out


@dataclass(frozen=True)
class _Peak:
    lag: float  # grid steps, sub-sample refined
    r: float
    r_second: float


def _find_peak(r: FloatArray, lags: npt.NDArray[np.int64], excl: int) -> _Peak | None:
    if not np.isfinite(r).any():
        return None
    i = int(np.argmax(r))
    masked = r.copy()
    masked[max(0, i - excl) : i + excl + 1] = -np.inf
    second = float(masked.max()) if np.isfinite(masked).any() else 0.0
    frac = 0.0
    if 0 < i < len(r) - 1 and np.isfinite(r[i - 1]) and np.isfinite(r[i + 1]):
        den = r[i - 1] - 2 * r[i] + r[i + 1]
        if den < -1e-12:
            frac = float(np.clip(0.5 * (r[i - 1] - r[i + 1]) / den, -0.5, 0.5))
    return _Peak(float(lags[i]) + frac, float(r[i]), max(second, 0.0))


def _confidence(p: _Peak) -> float:
    """Peak height times how far it stands above the best peak elsewhere."""
    if p.r <= 0:
        return 0.0
    sharp = (p.r - p.r_second) / p.r
    return float(np.clip(p.r, 0.0, 1.0) * np.clip(sharp / 0.3, 0.0, 1.0))


# --------------------------------------------------------------------------- anchors


def _video_edge(
    sig: FloatArray, grid_hz: float, kind: str, t_pred: float, cfg: SyncConfig
) -> float | None:
    """Time of the still/moving edge nearest ``t_pred`` in the (smoothed) video signal."""
    lo = max(0, int((t_pred - cfg.event_search_s) * grid_hz))
    hi = min(len(sig) - 1, int((t_pred + cfg.event_search_s) * grid_hz))
    if hi - lo < 2:
        return None
    s = sig[lo : hi + 1]
    lvl = cfg.still_level
    if kind == "stop":
        cross = np.flatnonzero((s[:-1] >= lvl) & (s[1:] < lvl))
    else:
        cross = np.flatnonzero((s[:-1] < lvl) & (s[1:] >= lvl))
    if len(cross) == 0:
        return None
    times = np.array([(lo + c + (s[c] - lvl) / (s[c] - s[c + 1])) / grid_hz for c in cross])
    return float(times[np.argmin(np.abs(times - t_pred))])


def check_anchors(
    motion: MotionSignal,
    ride: FitRide,
    video_start_utc: datetime,
    offset_s: float,
    config: SyncConfig,
) -> list[SyncAnchor]:
    """Compare fit stop/start edges with the video's, at the given offset."""
    moving = fit_moving_signal(ride, config)
    r0 = _ride_span(ride)[0]
    t_of_ride0 = (r0 - video_start_utc).total_seconds() - offset_s  # fit grid 0 on video clock
    sig = _smooth(motion.values, config)
    anchors: list[SyncAnchor] = []
    margin = config.event_search_s
    for ev in fit_events(moving, config):
        t_pred = t_of_ride0 + ev.idx / config.grid_hz
        if t_pred < margin or t_pred > motion.duration_s - margin:
            continue
        edge = _video_edge(sig, motion.grid_hz, ev.kind, t_pred, config)
        anchors.append(
            SyncAnchor(
                kind=ev.kind,
                fit_utc=r0 + timedelta(seconds=ev.idx / config.grid_hz),
                video_t_s=t_pred,
                residual_s=None if edge is None else edge - t_pred,
            )
        )
    return anchors


def _anchors_ok(anchors: list[SyncAnchor], tol: float) -> tuple[bool, float | None]:
    res = [abs(a.residual_s) for a in anchors if a.residual_s is not None]
    if not res:
        return False, None
    med = float(np.median(res))
    return med <= tol and len(res) * 2 >= len(anchors), med


# --------------------------------------------------------------------------- public API


def _metadata_result(
    start: datetime | None, ride: FitRide, config: SyncConfig, dur: float | None, notes: list[str]
) -> SyncResult:
    if start is None:
        notes.append("no creation_time in video metadata; start time unknown")
        return SyncResult(0.0, 0.05, "metadata", notes=notes)
    ok = _in_span(start, ride, config, dur)
    if not ok:
        notes.append(
            f"metadata start {start.isoformat()} is outside the ride span; "
            "check camera_tz / metadata_is_local / metadata_is_end"
        )
    conf = config.metadata_confidence_in_span if ok else config.metadata_confidence_out_of_span
    return SyncResult(0.0, conf, "metadata", notes=notes, video_start_utc=start)


def estimate_offset(
    video: Path | VideoSegment,
    ride: FitRide,
    config: SyncConfig | None = None,
    *,
    manual_offset_s: float | None = None,
    motion: MotionSignal | None = None,
) -> SyncResult:
    """Offset such that ``fit_utc = video_start_utc + video_t + offset_s`` (see module doc).

    ``manual_offset_s`` short-circuits everything (method "manual", confidence 1). Otherwise
    the metadata start seeds a motion/fit cross-correlation; if that is not confident enough,
    the metadata-only result (offset 0, low confidence) is returned with notes. ``motion`` can
    carry a precomputed signal (e.g. to reuse it for :func:`verify_offset`).
    """
    cfg = config or SyncConfig()
    seg = video if isinstance(video, VideoSegment) else VideoSegment(Path(video))
    notes: list[str] = []
    have_ffmpeg = ffmpeg_available()
    info = VideoInfo(None, None)
    if have_ffmpeg and seg.path.exists():
        info = probe_video(seg.path)
    cands = candidate_starts(info, cfg)
    if seg.start_utc is not None:
        cands = [("segment start", seg.start_utc)]
        notes.append("using segment start_utc instead of container metadata")
    start = cands[0][1] if cands else None

    if manual_offset_s is not None:
        notes.append("manual override")
        return SyncResult(manual_offset_s, 1.0, "manual", [], notes, start, seg.path)

    base = replace(_metadata_result(start, ride, cfg, info.duration_s, notes), path=seg.path)
    if motion is None:
        if not have_ffmpeg or not seg.path.exists():
            notes.append("cannot read video (no ffmpeg or missing file); motion alignment skipped")
            return base
        motion = video_motion_signal(seg.path, cfg)
    if len(motion.values) == 0 or not np.any(motion.values > cfg.still_level):
        notes.append("video shows no usable motion; motion alignment skipped")
        return base

    fit_sig = _smooth(fit_moving_signal(ride, cfg), cfg)
    vid_sig = _smooth(motion.values, cfg)
    r0, r1 = _ride_span(ride)
    base_start = start if start is not None else r0  # what offset_s is relative to
    min_n = int(max(cfg.min_overlap_s * cfg.grid_hz, cfg.min_overlap_frac * len(vid_sig)))

    # Search seeds: the primary reading always; alternatives only if it is implausible.
    seeds: list[tuple[str, datetime]]
    if start is None:
        seeds = [("ride start (no metadata)", r0)]
    else:
        seeds = [cands[0]]
        if cfg.try_alternatives and not _in_span(start, ride, cfg, info.duration_s):
            seeds += [c for c in cands[1:] if _in_span(c[1], ride, cfg, info.duration_s)]
    window_s = (r1 - r0).total_seconds() if start is None else cfg.search_window_s
    half = int(round(window_s * cfg.grid_hz))
    lags = np.arange(-half, half + 1, dtype=np.int64)
    excl = int(round(cfg.peak_exclusion_s * cfg.grid_hz))

    best: tuple[float, str, datetime, _Peak] | None = None
    for name, seed in seeds:
        l0 = int(round((seed - r0).total_seconds() * cfg.grid_hz))
        peak = _find_peak(_correlate(vid_sig, fit_sig, l0, lags, min_n), lags, excl)
        if peak is not None and (best is None or _confidence(peak) > best[0]):
            best = (_confidence(peak), name, seed, peak)
    if best is None:
        notes.append("video and ride do not overlap enough to correlate")
        return base

    conf, name, seed, peak = best
    if conf < cfg.min_motion_confidence:
        notes.append(
            f"motion alignment not confident (r={peak.r:.2f}, second={peak.r_second:.2f}); "
            "falling back to metadata"
        )
        return base
    offset = (seed - base_start).total_seconds() + peak.lag / cfg.grid_hz
    if name not in ("metadata", "segment start"):
        notes.append(f"configured metadata reading looked wrong; best reading was '{name}'")
    notes.append(f"motion correlation r={peak.r:.2f}, second best {peak.r_second:.2f}")
    anchors = check_anchors(motion, ride, base_start, offset, cfg)
    if not any(a.residual_s is not None for a in anchors):
        notes.append("no stop/start anchors observed; alignment rests on speed variation only")
    return SyncResult(offset, conf, "motion", anchors, notes, base_start, seg.path)


def estimate_offsets(
    videos: Sequence[Path | VideoSegment],
    ride: FitRide,
    config: SyncConfig | None = None,
    *,
    manual_offsets_s: Sequence[float | None] | None = None,
) -> list[SyncResult]:
    """One :class:`SyncResult` per file (a ride may span several recordings/exports)."""
    return [
        estimate_offset(
            v, ride, config, manual_offset_s=manual_offsets_s[i] if manual_offsets_s else None
        )
        for i, v in enumerate(videos)
    ]


def verify_offset(
    video: Path | VideoSegment,
    ride: FitRide,
    result: SyncResult | float,
    config: SyncConfig | None = None,
    *,
    motion: MotionSignal | None = None,
) -> VerifyResult:
    """Check known stops: the fit's speed->0 should line up with the video going still.

    ``result`` is a :class:`SyncResult` or a bare offset (then the video start is re-read
    from the segment / metadata). Passes when most observable anchors agree within
    ``config.verify_tolerance_s``.
    """
    cfg = config or SyncConfig()
    seg = video if isinstance(video, VideoSegment) else VideoSegment(Path(video))
    start = result.video_start_utc if isinstance(result, SyncResult) else None
    offset = result.offset_s if isinstance(result, SyncResult) else float(result)
    if start is None:
        start = seg.start_utc
    if start is None:
        cands = candidate_starts(probe_video(seg.path), cfg)
        start = cands[0][1] if cands else None
    if start is None:
        return VerifyResult(False, [], None, ["video start time unknown"])
    if motion is None:
        motion = video_motion_signal(seg.path, cfg)
    anchors = check_anchors(motion, ride, start, offset, cfg)
    ok, med = _anchors_ok(anchors, cfg.verify_tolerance_s)
    notes = [] if anchors else ["no stop/start events fall inside the video"]
    return VerifyResult(ok, anchors, med, notes)
