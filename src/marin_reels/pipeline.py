"""Ride folder -> reviewed-and-queued clips (the glue between every stage).

``process_ride`` takes a ``rides/<ride_id>/`` folder (one ``.fit`` plus zero or more stabilized
equirect exports) through: telemetry -> moments -> sync -> window mapping -> candidate selection
-> (optional) Gemini scoring -> camera path -> overlays -> render -> captions -> store.

Idempotency: a ride that already has clip rows is skipped. ``force=True`` first *archives* the
old clips (status ``rejected`` plus a ``[pipeline]`` note; posted clips are never touched) and
then rebuilds, so history, notes and the learning loop keep their data and nothing is deleted.

Clip paths are stored relative to ``PipelineConfig.out_dir`` (``paths.out``), which is the
media root of the review page and the ``home`` of the publish job.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from marin_reels.audio import (
    AudioConfig,
    AudioError,
    AudioProfile,
    is_too_windy,
    measure_wind_noise,
)
from marin_reels.captions import (
    CaptionContext,
    CaptionWriter,
    GeminiCaptionWriter,
    TemplateCaptionWriter,
    load_style_examples,
)
from marin_reels.director import DirectorConfig, default_director
from marin_reels.fit import FitRide, load_fit, summarize
from marin_reels.gemini import GeminiError
from marin_reels.moments import Moment, MomentConfig, find_moments
from marin_reels.overlays import OverlayConfig, plan_overlays, render_overlay_track
from marin_reels.render import (
    CameraKeyframe,
    ClipSpec,
    RenderConfig,
    RenderError,
    interpolate_camera,
    probe,
    render_clip,
)
from marin_reels.scoring import (
    FakeScorer,
    GeminiScorer,
    Scorer,
    ScoreResult,
    ScoringConfig,
    ScoringError,
    ScoringInput,
    ScoringWeights,
    camera_path_from_suggestions,
    make_previews_clamped,
    overall_score,
)
from marin_reels.store import Clip, Ride, Store
from marin_reels.sync import (
    SyncConfig,
    SyncError,
    SyncResult,
    VideoSegment,
    candidate_starts,
    estimate_offsets,
    probe_video,
)

log = logging.getLogger(__name__)

VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v")

CONTENT_TYPES = {
    "fast_descent": "descent",
    "climb": "climb",
    "steep_climb": "climb",
    "summit": "scenic",
    "power_spike": "data",
    "hr_peak": "data",
    "stop": "stop",
    "spot": "spot",
}

# Ride statuses written by the pipeline.
STATUS_PROCESSED = "processed"
STATUS_NEEDS_SYNC = "needs_sync"
STATUS_NO_FOOTAGE = "no_footage"


class PipelineError(RuntimeError):
    """The ride folder cannot be processed (missing .fit, unreadable files, ...)."""


@dataclass(frozen=True)
class PipelineConfig:
    """Tunables for the pipeline (stage configs are passed through)."""

    out_dir: Path = Path("out")  # == paths.out; clip paths are stored relative to it
    candidates_to_score: int = 8
    clips_per_ride: int = 3
    min_window_s: float = (
        6.0  # a window clamped below this is dropped / a best window below it ignored
    )
    min_sync_confidence: float | None = None  # default: sync.min_motion_confidence
    wind_warn_ratio: float = 0.7  # above this (but under the drop threshold) flag wind_noise
    thumbnail_quality: int = 3  # ffmpeg -q:v (2 best .. 31 worst)
    moments: MomentConfig = field(default_factory=MomentConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    director: DirectorConfig = field(default_factory=DirectorConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    overlay: OverlayConfig | None = None
    scoring: ScoringConfig | None = None  # default: weights from the store's current weights

    @property
    def sync_threshold(self) -> float:
        if self.min_sync_confidence is not None:
            return self.min_sync_confidence
        return self.sync.min_motion_confidence


@dataclass(frozen=True)
class PlannedClip:
    """A candidate window mapped onto a video file (what a dry run reports)."""

    moment_index: int
    kind: str
    score: float
    video: Path
    start_s: float  # video-relative
    end_s: float
    lead_s: float  # how much of the moment's own lead-in was clamped away at the front
    spot: str | None = None


@dataclass
class RideResult:
    ride_id: str
    status: str  # processed | needs_sync | no_footage | skipped | dry_run | no_clips
    message: str = ""
    moments: int = 0
    clips: list[Clip] = field(default_factory=list)
    planned: list[PlannedClip] = field(default_factory=list)
    sync: list[SyncResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # fallbacks, windy drops, render failures
    windy_dropped: int = 0
    caption_fallbacks: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)  # stage -> wall seconds (summed)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time a block: add to ``timings[name]`` and log it at INFO."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.timings[name] = self.timings.get(name, 0.0) + dt
            log.info("[%s] %s: %.1fs", self.ride_id, name, dt)

    @property
    def ok(self) -> bool:
        return self.status in (STATUS_PROCESSED, "skipped", "dry_run", STATUS_NO_FOOTAGE)


# ---------------------------------------------------------------------------- factories


def default_scorer(fake_ai: bool = False) -> Scorer | None:
    """FakeScorer with ``fake_ai``; GeminiScorer when ``GEMINI_API_KEY`` is set; else None."""
    if fake_ai:
        return FakeScorer()
    import os

    if os.environ.get("GEMINI_API_KEY"):
        return GeminiScorer()
    return None


def default_caption_writer(fake_ai: bool = False) -> CaptionWriter:
    """Template captions with ``fake_ai`` or no key; Gemini (template fallback) otherwise."""
    import os

    if not fake_ai and os.environ.get("GEMINI_API_KEY"):
        return GeminiCaptionWriter()
    return TemplateCaptionWriter()


# ---------------------------------------------------------------------------- folder


def find_inputs(ride_dir: Path) -> tuple[Path, list[Path]]:
    """The ``.fit`` file and the video files in a ride folder (hidden files ignored)."""
    if not ride_dir.is_dir():
        raise PipelineError(f"not a ride folder: {ride_dir}")
    files = sorted(p for p in ride_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    fits = [p for p in files if p.suffix.lower() == ".fit"]
    if not fits:
        raise PipelineError(f"no .fit file in {ride_dir}")
    if len(fits) > 1:
        log.warning("several .fit files in %s; using %s", ride_dir, fits[0].name)
    videos = [p for p in files if p.suffix.lower() in VIDEO_EXTENSIONS]
    return fits[0], videos


# ---------------------------------------------------------------------------- helpers


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    return value


def video_start_of(res: SyncResult, video: Path, cfg: SyncConfig, ride: FitRide) -> datetime:
    """The video start that ``res.offset_s`` is relative to (see sync.py's contract)."""
    if res.video_start_utc is not None:
        return res.video_start_utc
    try:
        cands = candidate_starts(probe_video(video), cfg)
    except SyncError:
        cands = []
    if cands:
        return cands[0][1]
    first: datetime = ride.data["timestamp"].iloc[0].to_pydatetime()
    return first


@dataclass(frozen=True)
class _Source:
    path: Path
    start_utc: datetime  # video t=0 in the sync base clock
    offset_s: float
    confidence: float
    duration_s: float

    def video_t(self, utc: datetime) -> float:
        """Video time of a fit UTC instant: fit_utc = start + t + offset."""
        return (utc - self.start_utc).total_seconds() - self.offset_s

    def fit_utc(self, video_t: float) -> datetime:
        return self.start_utc + timedelta(seconds=video_t + self.offset_s)


@dataclass(frozen=True)
class _Candidate:
    index: int  # into the moments list
    moment: Moment
    source: _Source
    start_s: float  # video-relative window
    end_s: float
    lead_s: float  # moment-relative start of the window (>= 0 when the front was clamped)


def map_moments(
    moments: Sequence[Moment], sources: Sequence[_Source], min_window_s: float
) -> list[_Candidate]:
    """Map each moment to the source with the most coverage; clamp to file bounds; drop the rest."""
    out: list[_Candidate] = []
    for i, m in enumerate(moments):
        best: _Candidate | None = None
        best_len = 0.0
        for src in sources:
            vs, ve = src.video_t(m.start), src.video_t(m.end)
            lo, hi = max(vs, 0.0), min(ve, src.duration_s)
            if hi - lo < min_window_s or hi - lo <= best_len:
                continue
            best_len = hi - lo
            best = _Candidate(i, m, src, lo, hi, lo - vs)
        if best is not None:
            out.append(best)
    return out


def select_candidates(cands: Sequence[_Candidate], limit: int) -> list[_Candidate]:
    """Highest moment score first, skipping windows that overlap one already chosen."""
    chosen: list[_Candidate] = []
    for c in sorted(cands, key=lambda c: c.moment.score, reverse=True):
        if len(chosen) >= limit:
            break
        if any(c.moment.start < o.moment.end and o.moment.start < c.moment.end for o in chosen):
            continue
        chosen.append(c)
    return chosen


def trim_path(
    path: Sequence[CameraKeyframe], start_s: float, end_s: float
) -> tuple[CameraKeyframe, ...]:
    """Keyframes for the sub-window ``[start_s, end_s]`` of a path, rebased to start at 0."""
    kf = tuple(path)
    inner = [replace(k, t_s=k.t_s - start_s) for k in kf if start_s < k.t_s < end_s]
    first = replace(interpolate_camera(kf, start_s), t_s=0.0)
    keyframes = [first, *inner]
    if end_s - start_s > keyframes[-1].t_s + 1e-6:
        keyframes.append(replace(interpolate_camera(kf, end_s), t_s=end_s - start_s))
    return tuple(keyframes)


def camera_shares(
    path: Sequence[CameraKeyframe], duration_s: float, step_s: float = 0.25
) -> dict[str, Any]:
    """Share of the clip spent on road / rider / scenery and the number of view changes."""
    kf = tuple(path)
    n = max(int(duration_s / step_s), 1)
    counts = {"road": 0, "rider": 0, "scenery": 0}
    prev: str | None = None
    moves = 0
    for i in range(n):
        yaw = abs(interpolate_camera(kf, (i + 0.5) * step_s).yaw_deg)
        view = "road" if yaw < 45 else "rider" if yaw > 135 else "scenery"
        counts[view] += 1
        if prev is not None and view != prev:
            moves += 1
        prev = view
    return {
        "road_share": round(counts["road"] / n, 3),
        "rider_share": round(counts["rider"] / n, 3),
        "scenery_share": round(counts["scenery"] / n, 3),
        "moves": moves,
    }


def _overlay_names(
    ride: FitRide, start: datetime, end: datetime, fps: int, cfg: OverlayConfig | None
) -> list[str]:
    names: list[str] = []
    for seg in plan_overlays(ride, start, end, fps, cfg):
        if seg.widget not in names:
            names.append(seg.widget)
    return names


def make_thumbnail(clip_path: Path, at_s: float, out: Path, quality: int = 3) -> Path:
    """One JPG frame of a rendered clip."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{max(at_s, 0.0):.3f}", "-i", str(clip_path)]
    cmd += ["-frames:v", "1", "-q:v", str(quality), str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out.exists():
        raise RenderError(f"thumbnail failed: {proc.stderr[-300:]}")
    return out


def moment_snapshot(kind: str, tags: Any, spot: str | None, score: float) -> dict[str, Any]:
    return {"kind": kind, "tags": dict(tags), "spot": spot, "score": round(score, 4)}


def snapshot_moments(store: Store, ride_id: str) -> None:
    """Copy each clip's moment data into its features, before the moment rows are replaced
    (``add_moments`` deletes them and the FK nulls ``clips.moment_id``)."""
    for clip in store.list_clips(ride_id=ride_id):
        if "moment" in clip.features or clip.moment_id is None:
            continue
        try:
            row = store.get_moment(clip.moment_id)
        except KeyError:
            continue
        snap = moment_snapshot(row.kind, row.tags, row.spot, row.score)
        store.update_clip_features(clip.id, {"moment": snap})


def folder_signature(folder: Path, include_hidden: bool = False) -> list[list[Any]]:
    """``[name, size, mtime_ns]`` per file: what a ride folder looked like when processed."""
    out: list[list[Any]] = []
    for p in sorted(folder.iterdir()):
        if p.is_file() and (include_hidden or not p.name.startswith(".")):
            st = p.stat()
            out.append([p.name, st.st_size, st.st_mtime_ns])
    return out


def archive_clips(store: Store, ride_id: str) -> int:
    """Reject the ride's old clips with a note (posted clips are left alone)."""
    n = 0
    for clip in store.list_clips(ride_id=ride_id):
        if clip.status in ("rejected", "posted"):
            continue
        store.reject(clip.id)
        store.add_note(clip.id, "[pipeline] superseded by re-ingest --force")
        n += 1
    return n


Offsets = float | Mapping[str, float] | None  # one value for every video, or by file name


def resolve_offsets(videos: Sequence[Path], specs: Sequence[str]) -> dict[str, float] | None:
    """Turn repeated ``--offset`` values into ``{file name: seconds}``.

    Each spec is ``NAME=SECONDS`` or a bare ``SECONDS``; bare values are positional (sorted
    filename order) and must then be given once per video. One bare value with several videos is
    ambiguous and rejected.
    """
    if not specs:
        return None
    named: dict[str, float] = {}
    bare: list[float] = []
    for spec in specs:
        name, sep, val = spec.rpartition("=")
        try:
            secs = float(val)
        except ValueError:
            raise PipelineError(
                f"bad --offset {spec!r}: expected SECONDS or NAME=SECONDS"
            ) from None
        if sep:
            if name not in {v.name for v in videos}:
                raise PipelineError(f"--offset names unknown video {name!r}")
            named[name] = secs
        else:
            bare.append(secs)
    if bare:
        if len(bare) != len(videos):
            raise PipelineError(
                f"{len(videos)} video(s) but {len(bare)} bare --offset value(s): "
                "pass one --offset per video (sorted filename order) or --offset NAME=SECONDS"
            )
        named.update(
            {v.name: secs for v, secs in zip(videos, bare, strict=True) if v.name not in named}
        )
    return named


def build_sources(
    videos: Sequence[Path],
    ride: FitRide,
    config: PipelineConfig,
    manual_offset_s: Offsets,
    notes: list[str],
) -> tuple[list[SyncResult], list[_Source]]:
    """Sync every video; the trusted ones (confidence >= threshold) become sources."""
    manual: list[float | None] | None
    if manual_offset_s is None:
        manual = None
    elif isinstance(manual_offset_s, Mapping):
        manual = [manual_offset_s.get(v.name) for v in videos]
    else:
        manual = [manual_offset_s] * len(videos)
    syncs = estimate_offsets(
        [VideoSegment(v) for v in videos], ride, config.sync, manual_offsets_s=manual
    )
    sources: list[_Source] = []
    for video, res in zip(videos, syncs, strict=True):
        if res.confidence < config.sync_threshold:
            notes.append(
                f"{video.name}: sync not trusted (confidence {res.confidence:.2f}, {res.method})"
            )
            continue
        try:
            dur = probe(video).duration_s
        except Exception as exc:
            notes.append(f"{video.name}: unreadable ({exc})")
            continue
        start = video_start_of(res, video, config.sync, ride)
        sources.append(_Source(video, start, res.offset_s, res.confidence, dur))
    return syncs, sources


def render_moment(
    ride_dir: Path,
    index: int,
    out: Path,
    config: PipelineConfig,
    manual_offset_s: Offsets = None,
) -> Path:
    """One-off render of moment ``index`` (default director, no scoring, nothing stored)."""
    fit_path, videos = find_inputs(ride_dir)
    if not videos:
        raise PipelineError(f"no video in {ride_dir}")
    ride = load_fit(fit_path)
    moments = find_moments(ride, config.moments)
    if not 0 <= index < len(moments):
        raise PipelineError(f"moment {index} out of range (ride has {len(moments)})")
    notes: list[str] = []
    _syncs, sources = build_sources(videos, ride, config, manual_offset_s, notes)
    if not sources:
        raise PipelineError("sync not trusted; pass --offset SECONDS. " + "; ".join(notes))
    mapped = map_moments([moments[index]], sources, config.min_window_s)
    if not mapped:
        raise PipelineError(f"moment {index} is not covered by the footage")
    c = replace(mapped[0], index=index)
    m = c.moment
    path = trim_path(default_director(m, config.director), c.lead_s, c.lead_s + c.end_s - c.start_s)
    rcfg = config.render
    start, end = c.source.fit_utc(c.start_s), c.source.fit_utc(c.end_s)
    work = out.parent / f".work_{out.stem}"
    try:
        track = render_overlay_track(
            ride,
            start,
            end,
            work / "overlay.mov",
            rcfg.fps,
            (rcfg.width, rcfg.height),
            config.overlay,
        )
        return render_clip(
            ClipSpec(
                c.source.path, c.start_s, c.end_s, out, path, track,
                AudioProfile("wind_reduced", True, m.kind == "fast_descent"),
                config=rcfg, audio_config=config.audio,
            )
        )  # fmt: skip
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------- main entry


def process_ride(
    ride_dir: Path,
    store: Store,
    config: PipelineConfig,
    *,
    scorer: Scorer | None,
    caption_writer: CaptionWriter,
    dry_run: bool = False,
    force: bool = False,
    manual_offset_s: Offsets = None,
) -> RideResult:
    """Run one ride folder through the pipeline (see the module docstring)."""
    ride_dir = Path(ride_dir)
    ride_id = ride_dir.name
    fit_path, videos = find_inputs(ride_dir)

    existing = store.list_clips(ride_id=ride_id)
    if existing and not force and not dry_run:
        return RideResult(
            ride_id,
            "skipped",
            f"{ride_id}: already has {len(existing)} clip(s); use --force to rebuild",
        )
    result = RideResult(ride_id, STATUS_PROCESSED)
    with result.stage("telemetry"):
        try:
            ride = load_fit(fit_path)
        except Exception as exc:  # fitdecode errors, OSError
            raise PipelineError(f"cannot read {fit_path}: {exc}") from exc
        moments = find_moments(ride, config.moments)
    result.moments = len(moments)
    summary = _clean(asdict(summarize(ride)))
    summary["ingest"] = {"signature": folder_signature(ride_dir)}
    start_utc = ride.metadata.start_time
    if start_utc is None and not ride.data.empty:
        start_utc = ride.data["timestamp"].iloc[0].to_pydatetime()

    def save_ride(status: str) -> None:
        if dry_run:
            return
        store.add_ride(
            Ride(
                id=ride_id,
                folder=str(ride_dir),
                fit_path=str(fit_path),
                video_path=str(videos[0]) if videos else None,
                start_utc=start_utc,
                summary=summary,
                status=status,
            )
        )

    moment_ids: list[int] = []
    if not dry_run:
        if existing and force:
            snapshot_moments(store, ride_id)
            archived = archive_clips(store, ride_id)
            result.notes.append(f"archived {archived} old clip(s)")
        save_ride("new")
        moment_ids = store.add_moments(ride_id, moments)

    if not videos:
        save_ride(STATUS_NO_FOOTAGE)
        result.status = STATUS_NO_FOOTAGE if not dry_run else "dry_run"
        stored = "found" if dry_run else "stored ride and"
        result.message = (
            f"{ride_id}: no footage - {stored} {len(moments)} moment(s)"
            + ("; nothing written" if dry_run else "")
            + "; add a stabilized video export to the folder and re-run"
        )
        return result

    # --- sync
    with result.stage("sync"):
        syncs, sources = build_sources(videos, ride, config, manual_offset_s, result.notes)
    result.sync = syncs
    best_sync = max(syncs, key=lambda s: s.confidence)
    if not dry_run:
        store.set_ride_sync(ride_id, best_sync.offset_s, best_sync.confidence)
    if not sources:
        save_ride(STATUS_NEEDS_SYNC)
        if not dry_run:
            store.set_ride_sync(ride_id, best_sync.offset_s, best_sync.confidence)
            store.set_ride_status(ride_id, STATUS_NEEDS_SYNC)
        result.status = STATUS_NEEDS_SYNC
        result.message = (
            f"{ride_id}: needs sync - best confidence {best_sync.confidence:.2f} < "
            f"{config.sync_threshold:.2f}. Run `marin-reels sync {ride_dir}` to inspect, then "
            f"`marin-reels ingest {ride_dir} --offset SECONDS` with a manual offset"
        )
        return result

    # --- candidates
    mapped = map_moments(moments, sources, config.min_window_s)
    cands = select_candidates(mapped, config.candidates_to_score)
    if dry_run:
        result.status = "dry_run"
        result.planned = [
            PlannedClip(
                c.index,
                c.moment.kind,
                c.moment.score,
                c.source.path,
                c.start_s,
                c.end_s,
                c.lead_s,
                c.moment.spot,
            )
            for c in cands
        ]
        result.message = (
            f"{ride_id}: dry run - {len(moments)} moment(s), {len(mapped)} covered by footage, "
            f"{len(cands)} candidate(s) to score; nothing written"
        )
        return result
    if not cands:
        store.set_ride_status(ride_id, STATUS_PROCESSED)
        result.status = "no_clips"
        result.message = f"{ride_id}: no moments are covered by the footage"
        return result

    scoring_cfg = config.scoring
    if scoring_cfg is None:
        w = store.current_weights()
        scoring_cfg = ScoringConfig(
            weights=ScoringWeights.from_mapping(w.weights) if w else ScoringWeights()
        )
    work = config.out_dir / ride_id / "work"
    try:
        scored = _score_candidates(cands, scorer, scoring_cfg, work, result)
        _render_candidates(
            scored, ride, ride_id, store, moment_ids, caption_writer, config, summary, work, result
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)

    store.set_ride_sync(ride_id, best_sync.offset_s, best_sync.confidence)
    store.set_ride_status(ride_id, STATUS_PROCESSED)
    if not result.clips:
        result.status = "no_clips"
    result.message = (
        f"{ride_id}: {len(result.clips)} clip(s) queued from {len(moments)} moment(s)"
        + (f"; {len(result.notes)} note(s)" if result.notes else "")
    )
    return result


@dataclass(frozen=True)
class _Scored:
    cand: _Candidate
    result: ScoreResult | None  # None: unscored (telemetry only)
    overall: float


def _score_candidates(
    cands: Sequence[_Candidate],
    scorer: Scorer | None,
    cfg: ScoringConfig,
    work: Path,
    result: RideResult,
) -> list[_Scored]:
    out: list[_Scored] = []
    for c in cands:
        tele = c.moment.score
        sr: ScoreResult | None = None
        if scorer is not None:
            try:
                if getattr(scorer, "needs_previews", True):
                    with result.stage("previews"):
                        front, rider, dur = make_previews_clamped(
                            c.source.path, c.start_s, c.end_s, work / "previews"
                        )
                else:  # e.g. FakeScorer: never reads the files, so don't cut them
                    front = rider = Path(os.devnull)
                    dur = c.end_s - c.start_s
                with result.stage("score"):
                    sr = scorer.score(
                        ScoringInput(
                            c.moment.kind, dict(c.moment.tags), c.moment.spot, front, rider, dur
                        )
                    )
            except (ScoringError, GeminiError) as exc:
                result.notes.append(f"scoring failed for moment {c.index} ({c.moment.kind}): {exc}")
            if sr is not None and sr.fallback:
                result.notes.append(
                    f"scoring fell back to telemetry for moment {c.index}: "
                    f"{sr.rationale or 'unknown'}"
                )
                sr = None
        out.append(_Scored(c, sr, overall_score(tele, sr, cfg) if sr is not None else tele))
    out.sort(key=lambda s: s.overall, reverse=True)
    return out


def _render_candidates(
    scored: Sequence[_Scored],
    ride: FitRide,
    ride_id: str,
    store: Store,
    moment_ids: Sequence[int],
    writer: CaptionWriter,
    config: PipelineConfig,
    summary: dict[str, Any],
    work: Path,
    result: RideResult,
) -> None:
    examples = load_style_examples(store)
    rcfg = config.render
    for s in scored:
        if len(result.clips) >= config.clips_per_ride:
            break
        c, m = s.cand, s.cand.moment
        sr = s.result
        win_s, win_e = c.start_s, c.end_s  # video-relative
        if sr is not None and sr.best_end_s > sr.best_start_s:
            b0 = c.start_s + max(sr.best_start_s, 0.0)
            b1 = min(c.start_s + sr.best_end_s, c.end_s)
            if b1 - b0 >= config.min_window_s:
                win_s, win_e = b0, b1
        dur = win_e - win_s
        # camera path is relative to the scored window (Gemini) or the moment (default director)
        if sr is not None:
            base_path = camera_path_from_suggestions(sr, config.director)
            base_origin = c.start_s
        else:
            base_path = default_director(m, config.director)
            base_origin = c.start_s - c.lead_s
        path = trim_path(base_path, win_s - base_origin, win_e - base_origin)

        stem = f"clip_m{moment_ids[c.index]:04d}"
        clip_dir = config.out_dir / ride_id
        out_mp4, out_jpg = clip_dir / f"{stem}.mp4", clip_dir / f"{stem}.jpg"
        try:
            with result.stage("wind"):
                ratio = measure_wind_noise(c.source.path, win_s, win_e, config.audio)
        except AudioError as exc:
            result.notes.append(f"wind analysis failed for moment {c.index}: {exc}")
            ratio = 0.0
        if is_too_windy(ratio, config.audio):
            result.windy_dropped += 1
            result.notes.append(f"dropped moment {c.index} ({m.kind}): too windy ({ratio:.2f})")
            continue

        clip_start, clip_end = c.source.fit_utc(win_s), c.source.fit_utc(win_e)
        try:
            with result.stage("overlay"):
                overlays = _overlay_names(ride, clip_start, clip_end, rcfg.fps, config.overlay)
                track = render_overlay_track(
                    ride,
                    clip_start,
                    clip_end,
                    work / f"overlay_{stem}.mov",
                    rcfg.fps,
                    (rcfg.width, rcfg.height),
                    config.overlay,
                )
            with result.stage("render"):
                render_clip(
                    ClipSpec(
                        source=c.source.path,
                        source_start_s=win_s,
                        source_end_s=win_e,
                        output=out_mp4,
                        camera_path=path,
                        overlay_track=track,
                        audio_profile=AudioProfile("wind_reduced", True, m.kind == "fast_descent"),
                        config=rcfg,
                        audio_config=config.audio,
                    )
                )
            peak_t = dur / 2
            if m.peak_elapsed_s is not None:
                peak_utc = m.start + timedelta(seconds=m.peak_elapsed_s - m.start_elapsed_s)
                peak_t = min(max(c.source.video_t(peak_utc) - win_s, 0.0), max(dur - 0.1, 0.0))
            with result.stage("thumbnail"):
                make_thumbnail(out_mp4, peak_t, out_jpg, config.thumbnail_quality)
        except Exception as exc:  # one bad window must not sink the ride
            result.notes.append(f"render failed for moment {c.index} ({m.kind}): {exc}")
            log.warning("render failed for moment %d: %s", c.index, exc)
            continue

        ctx = CaptionContext(
            m.kind,
            dict(m.tags),
            m.spot,
            summary,
            ride.metadata.start_time.date() if ride.metadata.start_time else None,
            None,
            examples,
        )
        draft = writer.draft(ctx)
        if draft.fallback_reason:
            result.caption_fallbacks.append(draft.fallback_reason)
            result.notes.append(f"caption fallback for moment {c.index}: {draft.fallback_reason}")

        scores: dict[str, float] = {"telemetry": round(m.score, 4)}
        if sr is not None:
            scores["visual_interest"] = round(sr.visual_interest, 4)
            scores["rider_reaction"] = round(sr.rider_reaction, 4)
        flags = list(sr.flags) if sr is not None else []
        if ratio > config.wind_warn_ratio and "wind_noise" not in flags:
            flags.append("wind_noise")
        shares = camera_shares(path, dur)
        features: dict[str, Any] = {
            "content_type": CONTENT_TYPES.get(m.kind, "data"),
            "kind": m.kind,
            "overlays": overlays,
            "camera_path": shares,
            "face_share": shares["rider_share"],
            "spot": m.spot,
            "scores": scores,
            "trial": False,
            "moment": moment_snapshot(m.kind, m.tags, m.spot, m.score),
            "flags": flags,
            "audio": {"wind_ratio": round(ratio, 4)},
            "source": {
                "video": c.source.path.name,
                "start_s": round(win_s, 2),
                "end_s": round(win_e, 2),
            },
            "sync": {
                "offset_s": round(c.source.offset_s, 3),
                "confidence": round(c.source.confidence, 3),
            },
        }
        clip = store.add_clip(
            ride_id,
            moment_id=moment_ids[c.index],
            render_path=str(out_mp4.relative_to(config.out_dir)),
            thumbnail_path=str(out_jpg.relative_to(config.out_dir)),
            duration_s=round(dur, 2),
            features=features,
            rank_score=round(s.overall, 4),
            caption_draft=draft.full_text(),
            status="queued",
        )
        result.clips.append(clip)


__all__ = [
    "CONTENT_TYPES",
    "PipelineConfig",
    "PipelineError",
    "PlannedClip",
    "RideResult",
    "default_caption_writer",
    "default_scorer",
    "build_sources",
    "find_inputs",
    "render_moment",
    "process_ride",
]
