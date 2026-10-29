"""Render a postable 9:16 clip from a stabilized 360 equirectangular video.

Camera paths
------------
A path is a list of `CameraKeyframe`s with `t_s` measured from the start of the clip
(0 = `source_start_s`). One keyframe gives a fixed `v360` view. For several keyframes
we use ONE continuous ffmpeg pass: `v360` accepts runtime commands, so a `sendcmd`
filter in front of it updates yaw/pitch/h_fov/v_fov every `RenderConfig.camera_update_frames`
frames with values linearly interpolated between keyframes (yaw along the shortest arc,
held before the first and after the last keyframe). This avoids the cuts/seams that
segment-and-concat would create. Updates are sparse (default every 2 frames, ~15 Hz)
to keep the command line well under OS argument limits.
"""

import json
import math
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from marin_reels.audio import (
    AudioConfig,
    AudioProfile,
    LoudnessMeasurement,
    build_audio_filter,
    measure_loudness,
)


class RenderError(RuntimeError):
    """Invalid spec or a failed ffmpeg/ffprobe run."""


@dataclass(frozen=True)
class CameraKeyframe:
    """Virtual camera at `t_s` seconds into the clip. `fov_deg` is the horizontal FOV."""

    t_s: float
    yaw_deg: float
    pitch_deg: float
    fov_deg: float


# Road ahead, slightly looking down, ~100 degree horizontal FOV.
DEFAULT_KEYFRAME = CameraKeyframe(t_s=0.0, yaw_deg=0.0, pitch_deg=-8.0, fov_deg=100.0)


@dataclass(frozen=True)
class RenderConfig:
    """Output settings (ARCHITECTURE.md render conventions) and encoder tunables."""

    width: int = 1080
    height: int = 1920
    fps: int = 30
    max_duration_s: float = 90.0  # specs must be strictly shorter
    crf: int = 20
    preset: str = "medium"
    audio_bitrate: str = "160k"
    v360_interp: str = "cubic"
    camera_update_frames: int = 2


@dataclass(frozen=True)
class ClipSpec:
    source: Path
    source_start_s: float
    source_end_s: float
    output: Path
    camera_path: tuple[CameraKeyframe, ...] = (DEFAULT_KEYFRAME,)
    overlay_track: Path | None = None
    audio_profile: AudioProfile = field(default_factory=AudioProfile)
    has_audio: bool = True  # render_clip turns this off if the source has no audio stream
    config: RenderConfig = field(default_factory=RenderConfig)
    audio_config: AudioConfig = field(default_factory=AudioConfig)

    @property
    def duration_s(self) -> float:
        return self.source_end_s - self.source_start_s


@dataclass(frozen=True)
class VideoInfo:
    duration_s: float
    width: int
    height: int
    fps: float
    creation_time: datetime | None
    has_audio: bool
    video_codec: str | None = None


def validate_spec(spec: ClipSpec) -> None:
    if spec.source_start_s < 0 or spec.duration_s <= 0:
        raise RenderError(f"invalid range {spec.source_start_s}..{spec.source_end_s}")
    if spec.duration_s >= spec.config.max_duration_s:
        raise RenderError(
            f"clip is {spec.duration_s:.1f}s; must be < {spec.config.max_duration_s:g}s"
        )
    if not spec.camera_path:
        raise RenderError("camera_path needs at least one keyframe")
    ts = [k.t_s for k in spec.camera_path]
    if ts != sorted(ts):
        raise RenderError("camera keyframes must be sorted by t_s")
    for k in spec.camera_path:
        if not 0 < k.fov_deg < 180:
            raise RenderError(f"fov_deg must be in (0, 180), got {k.fov_deg}")


def vertical_fov(h_fov_deg: float, width: int, height: int) -> float:
    """Rectilinear vertical FOV for a frame of `width` x `height`: tan(v/2)=tan(h/2)*h/w."""
    t = math.tan(math.radians(h_fov_deg) / 2) * height / width
    return math.degrees(2 * math.atan(t))


def _lerp_angle(a: float, b: float, f: float) -> float:
    d = (b - a + 180.0) % 360.0 - 180.0  # shortest arc
    return a + d * f


def interpolate_camera(path: tuple[CameraKeyframe, ...], t_s: float) -> CameraKeyframe:
    """Camera at `t_s`: linear between keyframes, held outside the range."""
    if t_s <= path[0].t_s:
        return replace(path[0], t_s=t_s)
    if t_s >= path[-1].t_s:
        return replace(path[-1], t_s=t_s)
    for a, b in zip(path, path[1:], strict=False):
        if a.t_s <= t_s <= b.t_s:
            f = 0.0 if b.t_s == a.t_s else (t_s - a.t_s) / (b.t_s - a.t_s)
            return CameraKeyframe(
                t_s,
                _lerp_angle(a.yaw_deg, b.yaw_deg, f),
                a.pitch_deg + (b.pitch_deg - a.pitch_deg) * f,
                a.fov_deg + (b.fov_deg - a.fov_deg) * f,
            )
    raise AssertionError("unreachable")  # pragma: no cover


def _v360(spec: ClipSpec, k: CameraKeyframe) -> str:
    c = spec.config
    return (
        f"v360=input=equirect:output=flat:w={c.width}:h={c.height}:interp={c.v360_interp}"
        f":yaw={k.yaw_deg:.3f}:pitch={k.pitch_deg:.3f}"
        f":h_fov={k.fov_deg:.3f}:v_fov={vertical_fov(k.fov_deg, c.width, c.height):.3f}"
    )


def sendcmd_script(spec: ClipSpec) -> str:
    """`sendcmd` commands that animate v360 along the camera path ('' for one keyframe)."""
    if len(spec.camera_path) < 2:
        return ""
    c = spec.config
    step = max(1, c.camera_update_frames) / c.fps
    n = math.ceil(spec.duration_s / step) + 1
    intervals = []
    for i in range(n):
        t = i * step
        k = interpolate_camera(spec.camera_path, t)
        vf = vertical_fov(k.fov_deg, c.width, c.height)
        intervals.append(
            f"{t:.3f} v360 yaw {k.yaw_deg:.3f}, v360 pitch {k.pitch_deg:.3f}, "
            f"v360 h_fov {k.fov_deg:.3f}, v360 v_fov {vf:.3f}"
        )
    return ";".join(intervals)


def build_ffmpeg_command(
    spec: ClipSpec, loudness: LoudnessMeasurement | None = None, ffmpeg: str = "ffmpeg"
) -> list[str]:
    """Pure: the full ffmpeg argv for `spec`. `loudness` enables two-pass loudnorm."""
    validate_spec(spec)
    c = spec.config
    first = spec.camera_path[0]
    script = sendcmd_script(spec)

    cam = [f"sendcmd=c='{script}'"] if script else []
    cam.append(_v360(spec, first))
    cam += [f"fps={c.fps}", "setsar=1", "format=yuv420p"]
    graph = f"[0:v]{','.join(cam)}[cam]"
    vout = "[cam]"
    if spec.overlay_track is not None:
        graph += (
            f";[1:v]fps={c.fps},scale={c.width}:{c.height},format=yuva420p[ov]"
            ";[cam][ov]overlay=format=auto:shortest=1,format=yuv420p[v]"
        )
        vout = "[v]"

    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y"]
    cmd += ["-ss", f"{spec.source_start_s:.3f}", "-t", f"{spec.duration_s:.3f}"]
    cmd += ["-i", str(spec.source)]
    if spec.overlay_track is not None:
        cmd += ["-i", str(spec.overlay_track)]
    cmd += ["-filter_complex", graph, "-map", vout]
    if spec.has_audio:
        af = build_audio_filter(spec.audio_profile, spec.audio_config, loudness)
        cmd += ["-map", "0:a:0", "-af", af]
    else:
        cmd += ["-an"]
    cmd += ["-t", f"{spec.duration_s:.3f}"]
    cmd += ["-c:v", "libx264", "-preset", c.preset, "-crf", str(c.crf), "-pix_fmt", "yuv420p"]
    cmd += ["-r", str(c.fps), "-movflags", "+faststart"]
    if spec.has_audio:
        cmd += ["-c:a", "aac", "-b:a", c.audio_bitrate, "-ar", str(spec.audio_config.sample_rate)]
    cmd += [str(spec.output)]
    return cmd


def _tail(text: str, n: int = 1500) -> str:
    return text[-n:]


def render_clip(spec: ClipSpec) -> Path:
    """Render `spec` to `spec.output` and return it. Raises RenderError with stderr tail."""
    validate_spec(spec)
    if shutil.which("ffmpeg") is None:
        raise RenderError("ffmpeg not found on PATH")
    if not spec.source.exists():
        raise RenderError(f"source not found: {spec.source}")
    spec.output.parent.mkdir(parents=True, exist_ok=True)

    if spec.has_audio and not probe(spec.source).has_audio:
        spec = replace(spec, has_audio=False)

    loudness: LoudnessMeasurement | None = None
    if spec.has_audio:
        loudness = measure_loudness(
            spec.source,
            spec.source_start_s,
            spec.source_end_s,
            spec.audio_profile,
            spec.audio_config,
        )
        if math.isinf(loudness.input_i):  # digital silence: loudnorm can't measure
            loudness = None

    cmd = build_ffmpeg_command(spec, loudness)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RenderError(f"ffmpeg failed ({proc.returncode}): ...{_tail(proc.stderr)}")
    return spec.output


def _parse_fps(rate: str) -> float:
    num, _, den = rate.partition("/")
    try:
        d = float(den) if den else 1.0
        return float(num) / d if d else 0.0
    except ValueError:
        return 0.0


def probe(path: Path) -> VideoInfo:
    """ffprobe `path` into a `VideoInfo`."""
    if shutil.which("ffprobe") is None:
        raise RenderError("ffprobe not found on PATH")
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
        str(path),
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RenderError(f"ffprobe failed for {path}: {_tail(proc.stderr)}")
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise RenderError(f"no video stream in {path}")
    fmt = data.get("format", {})
    duration = float(fmt.get("duration") or video.get("duration") or 0.0)
    tags = {**video.get("tags", {}), **fmt.get("tags", {})}
    created: datetime | None = None
    raw = tags.get("creation_time")
    if raw:
        try:
            created = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            created = None
    return VideoInfo(
        duration_s=duration,
        width=int(video["width"]),
        height=int(video["height"]),
        fps=_parse_fps(video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1"),
        creation_time=created,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        video_codec=video.get("codec_name"),
    )
