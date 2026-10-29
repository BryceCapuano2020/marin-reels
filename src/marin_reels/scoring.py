"""Score candidate moments with Gemini (pipeline stage 4) and suggest camera angles.

Flow: ``make_previews`` cuts two cheap low-res flat views of a window out of the 360 video
(road ahead + rider), ``Scorer.score`` rates them, ``overall_score`` blends the result with
the telemetry score, and ``camera_path_from_suggestions`` (see ``director.py``) turns the
suggested views into render keyframes. Real Gemini calls only happen in
:class:`GeminiScorer`; tests and dry runs use :class:`FakeScorer`.

Timestamps in a :class:`ScoreResult` are seconds from the start of the previews (= start of
the moment window).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from marin_reels.director import (
    VIEWS,
    DirectorConfig,
    ViewSuggestion,
    build_camera_path,
    default_director,
    default_suggestions,
)
from marin_reels.gemini import (
    GeminiConfig,
    GeminiError,
    GeminiParseError,
    GeminiRequestError,
    Usage,
    generate_parsed,
    generation_config,
    load_json_object,
    make_client,
)
from marin_reels.render import CameraKeyframe, vertical_fov, wrap_yaw

log = logging.getLogger(__name__)

__all__ = [
    "FLAGS",
    "HIGHLIGHT_LABELS",
    "FakeScorer",
    "GeminiScorer",
    "Highlight",
    "PreviewConfig",
    "ScoreResult",
    "Scorer",
    "ScoringConfig",
    "ScoringError",
    "ScoringInput",
    "ScoringWeights",
    "ViewSuggestion",
    "camera_path_from_suggestions",
    "default_director",
    "default_suggestions",
    "make_previews",
    "make_previews_clamped",
    "overall_score",
    "parse_score_json",
]

HIGHLIGHT_LABELS = (
    "fog",
    "view",
    "wildlife",
    "other_riders",
    "effort",
    "reaction",
    "traffic",
    "other",
)
FLAGS = ("blur", "too_dark", "overexposed", "wind_noise", "nothing_happening", "obstructed")
FALLBACK_FLAG = "scoring_failed"

PROMPT = """\
You help edit a cycling Instagram Reels channel (road rides in Marin County, California).
You get two low-resolution, time-aligned views of the same {duration:.0f}-second ride window:
VIDEO 1 is the road ahead. VIDEO 2 is the rider, looking back at their face and body.
Telemetry says this window is a "{kind}"{spot}. Telemetry facts: {tags}.

Judge only what you can see{hear}; never invent events. All times are seconds from the
start of the videos (0 to {duration:.0f}).

- visual_interest (0-1): 0 = featureless road, 1 = stunning (fog, big views, wildlife,
  interesting other riders, dramatic road).
- rider_reaction (0-1): 0 = face not visible or blank, 1 = strong visible effort or emotion
  (grimace, grin, shouting, breathing hard).
- highlights: up to 6 notable moments; label is one of {labels}; note is a few words.
- camera: view changes over time, starting at t=0. Default to "road". Use "rider" only
  while the face shows real effort or reaction, "scenery-left"/"scenery-right" while a view
  is worth showing (left/right of the direction of travel), "custom" with yaw_deg (0 =
  forward, positive = right, -180..180) and pitch_deg (-90..90) for anything else. At most
  6 changes, each view held at least 3 seconds.
- best_window: start_s and end_s of the best sub-clip, at least {min_win:.0f} seconds
  unless the whole window is shorter.
- flags: any of {flags} that apply (empty list if none).
- rationale: at most two plain sentences.
"""


class ScoringError(RuntimeError):
    """Previews could not be made, or Gemini could not be reached."""


# --- data ---------------------------------------------------------------------------------


class MomentLike(Protocol):
    @property
    def kind(self) -> str: ...
    @property
    def tags(self) -> Mapping[str, Any]: ...
    @property
    def spot(self) -> str | None: ...
    @property
    def start_elapsed_s(self) -> float: ...
    @property
    def end_elapsed_s(self) -> float: ...


@dataclass(frozen=True)
class ScoringInput:
    kind: str
    tags: Mapping[str, Any]
    spot: str | None
    front_path: Path  # road-ahead preview
    rider_path: Path  # rider/face preview
    duration_s: float

    @classmethod
    def from_moment(cls, m: MomentLike, front: Path, rider: Path) -> ScoringInput:
        return cls(m.kind, dict(m.tags), m.spot, front, rider, m.end_elapsed_s - m.start_elapsed_s)


@dataclass(frozen=True)
class Highlight:
    t_s: float
    label: str
    note: str = ""


@dataclass(frozen=True)
class ScoreResult:
    visual_interest: float  # 0-1
    rider_reaction: float  # 0-1
    duration_s: float
    highlights: tuple[Highlight, ...] = ()
    camera: tuple[ViewSuggestion, ...] = ()
    best_start_s: float = 0.0
    best_end_s: float = 0.0
    flags: tuple[str, ...] = ()
    rationale: str = ""
    model: str = ""
    usage: Usage | None = None
    fallback: bool = False  # True when scoring failed and the numbers are meaningless


class Scorer(Protocol):
    """Scores a window. Set ``needs_previews = False`` if ``score`` never reads the preview files
    (the pipeline then skips cutting them; absent means True)."""

    def score(self, window: ScoringInput) -> ScoreResult: ...


@dataclass(frozen=True)
class ScoringWeights:
    """Blend of telemetry and Gemini scores. Normalised on use; the learning loop retunes it."""

    telemetry: float = 0.40
    visual_interest: float = 0.35
    rider_reaction: float = 0.25

    @classmethod
    def from_mapping(cls, m: Mapping[str, float]) -> ScoringWeights:
        """From ``Store.current_weights().weights`` (unknown keys ignored)."""
        d = cls()
        return cls(
            float(m.get("telemetry", d.telemetry)),
            float(m.get("visual_interest", d.visual_interest)),
            float(m.get("rider_reaction", d.rider_reaction)),
        )


@dataclass(frozen=True)
class ScoringConfig:
    weights: ScoringWeights = ScoringWeights()
    # Multiplier applied to the overall score for each flag present.
    flag_penalties: Mapping[str, float] = field(
        default_factory=lambda: {
            "nothing_happening": 0.5,
            "blur": 0.6,
            "too_dark": 0.6,
            "obstructed": 0.6,
            "overexposed": 0.85,
            "wind_noise": 0.85,
        }
    )
    max_highlights: int = 8
    max_camera_changes: int = 8
    min_best_window_s: float = 8.0
    max_rationale_chars: int = 300


def overall_score(
    telemetry_score: float, result: ScoreResult, config: ScoringConfig | None = None
) -> float:
    """Blend telemetry and Gemini scores (0-1). Failed scoring falls back to telemetry only."""
    cfg = config or ScoringConfig()

    def fin(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return min(max(v, lo), hi) if math.isfinite(v) else 0.0

    tele = fin(telemetry_score)
    if result.fallback:
        return tele
    w = cfg.weights
    wt, wv, wr = (
        fin(w.telemetry, hi=math.inf),
        fin(w.visual_interest, hi=math.inf),
        fin(w.rider_reaction, hi=math.inf),
    )
    total = wt + wv + wr
    if total <= 0:
        return tele
    s = (wt * tele + wv * fin(result.visual_interest) + wr * fin(result.rider_reaction)) / total
    return min(max(apply_flag_penalties(s, result.flags, cfg), 0.0), 1.0)


def apply_flag_penalties(
    score: float, flags: Iterable[str], config: ScoringConfig | None = None
) -> float:
    """Multiply ``score`` by the penalty of each flag (unknown flags are ignored)."""
    cfg = config or ScoringConfig()
    for flag in flags:
        score *= cfg.flag_penalties.get(flag, 1.0)
    return score


def camera_path_from_suggestions(
    result: ScoreResult, config: DirectorConfig | None = None
) -> list[CameraKeyframe]:
    """Rate-limited keyframes following Gemini's suggested views (see ``director.py``)."""
    return build_camera_path(result.camera, result.duration_s, config)


# --- previews -----------------------------------------------------------------------------


@dataclass(frozen=True)
class PreviewConfig:
    width: int = 360
    height: int = 640
    fps: float = 3.0
    crf: int = 34
    fov_deg: float = 100.0
    front_yaw_deg: float = 0.0
    front_pitch_deg: float = -8.0
    rider_yaw_deg: float = 180.0
    rider_pitch_deg: float = 0.0
    include_audio: bool = False  # mono 16 kHz ~24 kbps; helps wind-noise detection, costs tokens
    ffmpeg: str = "ffmpeg"


def _v360(cfg: PreviewConfig, yaw: float, pitch: float) -> str:
    return (
        f"v360=input=equirect:output=flat:w={cfg.width}:h={cfg.height}:interp=linear"
        f":yaw={wrap_yaw(yaw):.3f}:pitch={pitch:.3f}:h_fov={cfg.fov_deg:.3f}"
        f":v_fov={vertical_fov(cfg.fov_deg, cfg.width, cfg.height):.3f}"
    )


def build_preview_command(
    video: Path,
    start_s: float,
    end_s: float,
    front: Path,
    rider: Path,
    cfg: PreviewConfig,
    has_audio: bool = False,
) -> list[str]:
    graph = (
        f"[0:v]fps={cfg.fps:g},split=2[a][b];"
        f"[a]{_v360(cfg, cfg.front_yaw_deg, cfg.front_pitch_deg)}[f];"
        f"[b]{_v360(cfg, cfg.rider_yaw_deg, cfg.rider_pitch_deg)}[r]"
    )
    cmd = [
        cfg.ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{end_s - start_s:.3f}",
        "-i",
        str(video),
        "-filter_complex",
        graph,
    ]
    audio = ["-c:a", "aac", "-ac", "1", "-ar", "16000", "-b:a", "24k"]
    video_opts = ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(cfg.crf)]
    video_opts += ["-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    for label, out in (("[f]", front), ("[r]", rider)):
        cmd += ["-map", label]
        if cfg.include_audio and has_audio:
            cmd += ["-map", "0:a:0", *audio]
        else:
            cmd += ["-an"]
        cmd += [*video_opts, str(out)]
    return cmd


def make_previews(
    video: Path,
    start_s: float,
    end_s: float,
    out_dir: Path,
    config: PreviewConfig | None = None,
) -> tuple[Path, Path]:
    """Cut low-res (front/road, rider) preview clips of ``video[start_s:end_s]``.

    One ffmpeg pass decodes the 360 video once and writes both views. The window is clamped
    to the video; use :func:`make_previews_clamped` to also learn the actual duration.
    """
    front, rider, _ = make_previews_clamped(video, start_s, end_s, out_dir, config)
    return front, rider


def make_previews_clamped(
    video: Path,
    start_s: float,
    end_s: float,
    out_dir: Path,
    config: PreviewConfig | None = None,
) -> tuple[Path, Path, float]:
    """Like :func:`make_previews` but also returns the real window duration, so
    ``ScoringInput.duration_s`` matches when the window runs past the end of the video."""
    from marin_reels.render import probe

    cfg = config or PreviewConfig()
    if start_s < 0 or end_s <= start_s:
        raise ScoringError(f"invalid window {start_s}..{end_s}")
    try:
        info = probe(video)
    except Exception as e:
        raise ScoringError(f"cannot read {video}: {e}") from e
    if info.duration_s > 0:
        end_s = min(end_s, info.duration_s)
    if end_s <= start_s:
        raise ScoringError(f"window starts at {start_s}s, past the end of the video")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{video.stem}_{int(round(start_s * 1000)):08d}_{int(round(end_s * 1000)):08d}"
    front, rider = out_dir / f"{stem}_front.mp4", out_dir / f"{stem}_rider.mp4"
    has_audio = cfg.include_audio and info.has_audio
    cmd = build_preview_command(video, start_s, end_s, front, rider, cfg, has_audio)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as e:
        raise ScoringError(f"{cfg.ffmpeg} not found") from e
    if proc.returncode != 0 or not front.exists() or not rider.exists():
        raise ScoringError(f"ffmpeg preview failed: {proc.stderr[-1000:]}")
    return front, rider, end_s - start_s


# --- parsing ------------------------------------------------------------------------------


class _HighlightSchema(BaseModel):
    t_s: float = Field(description="Seconds from the start of the videos")
    label: Literal[
        "fog", "view", "wildlife", "other_riders", "effort", "reaction", "traffic", "other"
    ]
    note: str = Field(description="A few words")


class _CameraSchema(BaseModel):
    t_s: float = Field(description="Seconds from the start; first entry is 0")
    view: Literal["road", "rider", "scenery-left", "scenery-right", "custom"]
    yaw_deg: float | None = Field(
        None, description="Only for custom: 0 = forward, positive = right"
    )
    pitch_deg: float | None = Field(None, description="Only for custom: -90..90, positive = up")


class _BestWindowSchema(BaseModel):
    start_s: float
    end_s: float


class ScoreSchema(BaseModel):
    """Response schema sent to Gemini (``response_schema``)."""

    visual_interest: float = Field(description="0 to 1")
    rider_reaction: float = Field(description="0 to 1")
    highlights: list[_HighlightSchema]
    camera: list[_CameraSchema]
    best_window: _BestWindowSchema
    flags: list[
        Literal["blur", "too_dark", "overexposed", "wind_noise", "nothing_happening", "obstructed"]
    ]
    rationale: str


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, str):
        try:
            v = float(v.strip())
        except ValueError:
            return None
    if isinstance(v, int | float) and math.isfinite(v):
        return float(v)
    return None


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(max(v, lo), hi)


def _items(v: Any) -> list[Mapping[str, Any]]:
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def parse_score_json(
    text: str, duration_s: float, config: ScoringConfig | None = None
) -> ScoreResult:
    """Validate and clamp Gemini's JSON. Raises :class:`GeminiParseError` if it is unusable.

    Unusable means: not a JSON object, or neither score is a number. Everything else is
    repaired: scores clamp to [0, 1], times clamp to the window, bad list items are dropped,
    unknown labels/flags are dropped or mapped to ``other``.
    """
    cfg = config or ScoringConfig()
    data = load_json_object(text)
    vi, rr = _num(data.get("visual_interest")), _num(data.get("rider_reaction"))
    if vi is None and rr is None:
        raise GeminiParseError("no usable visual_interest / rider_reaction")
    dur = max(duration_s, 0.0)

    highlights: list[Highlight] = []
    for h in _items(data.get("highlights")):
        t = _num(h.get("t_s"))
        if t is None:
            continue
        label = str(h.get("label", "other")).strip().lower()
        highlights.append(
            Highlight(
                _clamp(t, 0.0, dur),
                label if label in HIGHLIGHT_LABELS else "other",
                str(h.get("note", ""))[:120],
            )
        )
    highlights.sort(key=lambda h: h.t_s)

    camera: list[ViewSuggestion] = []
    for c in _items(data.get("camera")):
        t = _num(c.get("t_s"))
        view = str(c.get("view", "")).strip().lower()
        if t is None or view not in VIEWS:
            continue
        yaw, pitch = _num(c.get("yaw_deg")), _num(c.get("pitch_deg"))
        if view == "custom":
            if yaw is None or pitch is None:
                continue
            camera.append(
                ViewSuggestion(_clamp(t, 0.0, dur), view, wrap_yaw(yaw), _clamp(pitch, -90, 90))
            )
        else:
            camera.append(ViewSuggestion(_clamp(t, 0.0, dur), view))
    camera.sort(key=lambda s: s.t_s)

    best_start, best_end = 0.0, dur
    bw = data.get("best_window")
    if isinstance(bw, dict):
        s, e = _num(bw.get("start_s")), _num(bw.get("end_s"))
        if s is not None and e is not None:
            s, e = _clamp(s, 0.0, dur), _clamp(e, 0.0, dur)
            if e - s >= min(cfg.min_best_window_s, dur) * 0.5:  # ignore degenerate windows
                best_start, best_end = s, e

    raw_flags = data.get("flags")
    flags: list[str] = []
    for f in raw_flags if isinstance(raw_flags, list) else []:
        name = str(f).strip().lower().replace(" ", "_").replace("-", "_")
        if name in FLAGS and name not in flags:
            flags.append(name)

    return ScoreResult(
        visual_interest=_clamp(vi if vi is not None else 0.0, 0.0, 1.0),
        rider_reaction=_clamp(rr if rr is not None else 0.0, 0.0, 1.0),
        duration_s=dur,
        highlights=tuple(highlights[: cfg.max_highlights]),
        camera=tuple(camera[: cfg.max_camera_changes]),
        best_start_s=best_start,
        best_end_s=best_end,
        flags=tuple(flags),
        rationale=str(data.get("rationale", ""))[: cfg.max_rationale_chars],
    )


def fallback_result(duration_s: float, reason: str = "") -> ScoreResult:
    """Neutral result used when Gemini output is unusable; ``overall_score`` ignores it."""
    return ScoreResult(
        visual_interest=0.0,
        rider_reaction=0.0,
        duration_s=duration_s,
        best_start_s=0.0,
        best_end_s=duration_s,
        flags=(FALLBACK_FLAG,),
        rationale=reason[:200],
        fallback=True,
    )


# --- Gemini -------------------------------------------------------------------------------


def build_prompt(window: ScoringInput, include_audio: bool, cfg: ScoringConfig) -> str:
    tags = ", ".join(f"{k}={v}" for k, v in window.tags.items()) or "none"
    return PROMPT.format(
        duration=window.duration_s,
        kind=window.kind,
        spot=f" at {window.spot}" if window.spot else "",
        tags=tags,
        hear=" and hear" if include_audio else "",
        labels=", ".join(HIGHLIGHT_LABELS),
        flags=", ".join(FLAGS),
        min_win=cfg.min_best_window_s,
    )


class GeminiScorer:
    """Scores a window with Gemini. Inject ``client`` in tests; otherwise needs GEMINI_API_KEY.

    Previews up to ``inline_max_bytes`` in total go inline in the request; larger ones are
    uploaded with the Files API (and deleted afterwards). Malformed output is retried, then
    degrades to a ``fallback`` result; request failures raise :class:`ScoringError`.
    """

    needs_previews = True

    def __init__(
        self,
        gemini: GeminiConfig | None = None,
        config: ScoringConfig | None = None,
        client: Any = None,
        *,
        sample_fps: float = 2.0,
        previews_have_audio: bool = False,
        low_media_resolution: bool = True,
        inline_max_bytes: int = 10_000_000,
        sleep: Callable[[float], None] = time.sleep,
        file_poll_s: float = 1.0,
        file_timeout_s: float = 120.0,
    ) -> None:
        self.gemini = gemini or GeminiConfig.from_env()
        self.config = config or ScoringConfig()
        self._client = client
        self.sample_fps = sample_fps
        self.previews_have_audio = previews_have_audio
        self.low_media_resolution = low_media_resolution
        self.inline_max_bytes = inline_max_bytes
        self._sleep = sleep
        self._file_poll_s = file_poll_s
        self._file_timeout_s = file_timeout_s
        self.total_cost_usd = 0.0

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                self._client = make_client(self.gemini)
            except GeminiError as e:
                raise ScoringError(str(e)) from e
        return self._client

    def _video_parts(self, paths: Sequence[Path], uploaded: list[str]) -> list[Any]:
        from google.genai import types

        meta = types.VideoMetadata(fps=self.sample_fps)
        total = sum(p.stat().st_size for p in paths)
        parts: list[Any] = []
        for p in paths:
            if total <= self.inline_max_bytes:
                blob = types.Blob(data=p.read_bytes(), mime_type="video/mp4")
                parts.append(types.Part(inline_data=blob, video_metadata=meta))
                continue
            f = self.client.files.upload(file=str(p), config={"mime_type": "video/mp4"})
            uploaded.append(f.name)
            deadline = time.monotonic() + self._file_timeout_s
            while str(getattr(f.state, "name", f.state)) == "PROCESSING":
                if time.monotonic() > deadline:
                    raise ScoringError(f"timed out waiting for {p.name} to process")
                self._sleep(self._file_poll_s)
                f = self.client.files.get(name=f.name)
            if str(getattr(f.state, "name", f.state)) == "FAILED":
                raise ScoringError(f"Gemini failed to process {p.name}")
            parts.append(
                types.Part(
                    file_data=types.FileData(file_uri=f.uri, mime_type="video/mp4"),
                    video_metadata=meta,
                )
            )
        return parts

    def score(self, window: ScoringInput) -> ScoreResult:
        from google.genai import types

        client = self.client
        uploaded: list[str] = []
        try:
            try:
                parts = self._video_parts([window.front_path, window.rider_path], uploaded)
            except ScoringError:
                raise
            except Exception as e:
                raise ScoringError(f"could not attach previews: {e}") from e
            contents = [
                build_prompt(window, self.previews_have_audio, self.config),
                "VIDEO 1 (road ahead):",
                parts[0],
                "VIDEO 2 (rider):",
                parts[1],
            ]
            extra: dict[str, Any] = {}
            if self.low_media_resolution:
                extra["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_LOW
            gen = generation_config(self.gemini, ScoreSchema, **extra)
            try:
                result, usage = generate_parsed(
                    client,
                    self.gemini,
                    contents,
                    gen,
                    lambda t: parse_score_json(t, window.duration_s, self.config),
                    sleep=self._sleep,
                    label="score",
                )
            except GeminiParseError as e:
                log.warning("unusable Gemini scoring output, using fallback: %s", e)
                return fallback_result(window.duration_s, f"unparseable: {e}")
            except GeminiRequestError as e:
                raise ScoringError(str(e)) from e
        finally:
            for name in uploaded:
                try:
                    client.files.delete(name=name)
                except Exception as e:
                    log.debug("could not delete uploaded file %s: %s", name, e)
        self.total_cost_usd += usage.cost_usd
        return ScoreResult(
            visual_interest=result.visual_interest,
            rider_reaction=result.rider_reaction,
            duration_s=result.duration_s,
            highlights=result.highlights,
            camera=result.camera,
            best_start_s=result.best_start_s,
            best_end_s=result.best_end_s,
            flags=result.flags,
            rationale=result.rationale,
            model=self.gemini.model,
            usage=usage,
        )


# --- fake ---------------------------------------------------------------------------------


class FakeScorer:
    """Deterministic scorer for tests and dry runs: same inputs, same result. Never reads files."""

    needs_previews = False

    def __init__(self) -> None:
        self.calls: list[ScoringInput] = []

    @staticmethod
    def _floats(window: ScoringInput, n: int) -> list[float]:
        key = json.dumps(
            [window.kind, sorted((k, str(v)) for k, v in window.tags.items()), window.spot,
             round(window.duration_s, 1)]
        )  # fmt: skip
        digest = hashlib.sha256(key.encode()).digest()
        return [digest[i] / 255.0 for i in range(n)]

    def score(self, window: ScoringInput) -> ScoreResult:
        self.calls.append(window)
        vi, rr, a, b, c = self._floats(window, 5)
        dur = window.duration_s
        camera: list[ViewSuggestion] = [ViewSuggestion(0.0, "road")]
        if dur >= 20:
            camera.append(ViewSuggestion(round(dur * (0.4 + 0.3 * a), 1), "rider"))
            camera.append(ViewSuggestion(round(dur * (0.75 + 0.15 * b), 1), "road"))
        highlights: Iterable[Highlight] = (
            Highlight(round(dur * c, 1), "view" if vi > 0.5 else "effort", "fake"),
        )
        return ScoreResult(
            visual_interest=round(vi, 3),
            rider_reaction=round(rr, 3),
            duration_s=dur,
            highlights=tuple(highlights),
            camera=tuple(camera),
            best_start_s=0.0,
            best_end_s=dur,
            flags=(),
            rationale="fake score derived from a hash of the inputs",
            model="fake",
        )
