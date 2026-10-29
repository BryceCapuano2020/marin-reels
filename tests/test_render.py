import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from marin_reels.audio import (
    AudioConfig,
    AudioProfile,
    LoudnessMeasurement,
    build_audio_filter,
    is_too_windy,
    low_freq_energy_ratio,
    measure_wind_noise,
    parse_loudnorm_json,
)
from marin_reels.render import (
    DEFAULT_KEYFRAME,
    CameraKeyframe,
    ClipSpec,
    RenderConfig,
    RenderError,
    build_ffmpeg_command,
    interpolate_camera,
    probe,
    render_clip,
    sendcmd_script,
    vertical_fov,
)

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg not installed",
)

SMALL = RenderConfig(width=216, height=384, preset="ultrafast", crf=30)


def _spec(tmp_path: Path, **kw: object) -> ClipSpec:
    base: dict[str, object] = {
        "source": tmp_path / "in.mp4",
        "source_start_s": 0.5,
        "source_end_s": 2.5,
        "output": tmp_path / "out.mp4",
    }
    base.update(kw)
    return ClipSpec(**base)  # type: ignore[arg-type]


def _graph(cmd: list[str]) -> str:
    return cmd[cmd.index("-filter_complex") + 1]


# ---- pure ----


def test_vertical_fov_916() -> None:
    assert 129 < vertical_fov(100, 1080, 1920) < 131
    assert vertical_fov(90, 1000, 1000) == pytest.approx(90)


def test_default_keyframe_is_road_ahead() -> None:
    assert DEFAULT_KEYFRAME.yaw_deg == 0
    assert DEFAULT_KEYFRAME.pitch_deg < 0
    assert DEFAULT_KEYFRAME.fov_deg == 100


def test_command_single_keyframe(tmp_path: Path) -> None:
    cmd = build_ffmpeg_command(_spec(tmp_path))
    graph = _graph(cmd)
    assert "v360=input=equirect:output=flat:w=1080:h=1920" in graph
    assert "h_fov=100.000" in graph and "sendcmd" not in graph
    assert cmd[cmd.index("-ss") + 1] == "0.500"
    assert cmd[cmd.index("-t") + 1] == "2.000"
    assert "+faststart" in cmd and "libx264" in cmd and "aac" in cmd
    assert cmd[cmd.index("-ar") + 1] == "48000"
    af = cmd[cmd.index("-af") + 1]
    assert "loudnorm=I=-14" in af and "highpass" not in af


def test_command_wind_and_two_pass(tmp_path: Path) -> None:
    m = LoudnessMeasurement(-25.0, -3.0, 5.0, -35.0, 0.5)
    spec = _spec(tmp_path, audio_profile=AudioProfile(reduce_wind=True))
    af = build_ffmpeg_command(spec, m)
    joined = " ".join(af)
    assert "highpass=f=120" in joined and "afftdn" in joined
    assert "measured_I=-25" in joined and "linear=true" in joined


def test_descent_is_stronger() -> None:
    cfg = AudioConfig()
    normal = build_audio_filter(AudioProfile(reduce_wind=True), cfg)
    descent = build_audio_filter(AudioProfile(reduce_wind=True, descent=True), cfg)
    assert "highpass=f=150" in descent and "nr=20" in descent
    assert normal != descent


def test_command_no_audio(tmp_path: Path) -> None:
    cmd = build_ffmpeg_command(_spec(tmp_path, has_audio=False))
    assert "-an" in cmd and "-af" not in cmd and "aac" not in cmd


def test_command_overlay(tmp_path: Path) -> None:
    cmd = build_ffmpeg_command(_spec(tmp_path, overlay_track=tmp_path / "ov.mov"))
    assert cmd.count("-i") == 2
    assert "overlay=" in _graph(cmd) and "yuva420p" in _graph(cmd)
    assert cmd[cmd.index("-map") + 1] == "[v]"


def test_rejects_long_and_bad_specs(tmp_path: Path) -> None:
    with pytest.raises(RenderError, match="< 90"):
        build_ffmpeg_command(_spec(tmp_path, source_start_s=0, source_end_s=90))
    build_ffmpeg_command(_spec(tmp_path, source_start_s=0, source_end_s=89.9))
    with pytest.raises(RenderError):
        build_ffmpeg_command(_spec(tmp_path, source_start_s=5, source_end_s=5))
    with pytest.raises(RenderError):
        build_ffmpeg_command(_spec(tmp_path, camera_path=()))
    unsorted = (CameraKeyframe(1, 0, 0, 90), CameraKeyframe(0, 0, 0, 90))
    with pytest.raises(RenderError):
        build_ffmpeg_command(_spec(tmp_path, camera_path=unsorted))


def test_interpolation_and_yaw_wrap() -> None:
    path = (CameraKeyframe(0, 0, 0, 80), CameraKeyframe(2, 90, -10, 100))
    mid = interpolate_camera(path, 1.0)
    assert (mid.yaw_deg, mid.pitch_deg, mid.fov_deg) == (45, -5, 90)
    assert interpolate_camera(path, 9).yaw_deg == 90
    wrap = (CameraKeyframe(0, 350, 0, 90), CameraKeyframe(1, 10, 0, 90))
    assert interpolate_camera(wrap, 0.5).yaw_deg == pytest.approx(360)


def test_sendcmd_multi_keyframe(tmp_path: Path) -> None:
    path = (CameraKeyframe(0, 0, 0, 90), CameraKeyframe(2, 60, 0, 90))
    spec = _spec(tmp_path, camera_path=path)
    script = sendcmd_script(spec)
    assert script.startswith("0.000 v360 yaw 0.000")
    assert "v360 yaw 60.000" in script
    assert "sendcmd=c='" in _graph(build_ffmpeg_command(spec))
    assert sendcmd_script(_spec(tmp_path)) == ""


def test_parse_loudnorm_json() -> None:
    err = (
        '[Parsed_loudnorm_0 @ 0x1]\n{\n"input_i" : "-23.5",\n"input_tp" : "-4.0",\n'
        '"input_lra" : "3.0",\n"input_thresh" : "-34.0",\n"output_i" : "-14.0",\n'
        '"target_offset" : "0.2"\n}\n'
    )
    m = parse_loudnorm_json(err)
    assert m.input_i == -23.5 and m.target_offset == 0.2


def test_low_freq_ratio_synthetic() -> None:
    t = np.arange(16000) / 16000
    assert low_freq_energy_ratio(np.sin(2 * np.pi * 60 * t), 16000, 200) > 0.95
    assert low_freq_energy_ratio(np.sin(2 * np.pi * 2000 * t), 16000, 200) < 0.05
    assert low_freq_energy_ratio(np.zeros(100), 16000, 200) == 0.0
    assert is_too_windy(0.9) and not is_too_windy(0.1)


# ---- ffmpeg end to end ----


def _lavfi(out: Path, *inputs: str, extra: list[str] | None = None) -> None:
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for i in inputs:
        cmd += ["-f", "lavfi", "-i", i]
    cmd += [*(extra or []), str(out)]
    subprocess.run(cmd, check=True)


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    p = tmp_path_factory.mktemp("media") / "in.mp4"
    _lavfi(
        p,
        "testsrc2=size=640x320:rate=30",
        "sine=frequency=440:sample_rate=44100",
        extra=["-t", "3", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"],
    )
    return p


@needs_ffmpeg
def test_probe(source: Path) -> None:
    info = probe(source)
    assert (info.width, info.height) == (640, 320)
    assert info.fps == pytest.approx(30)
    assert info.has_audio and info.duration_s == pytest.approx(3, abs=0.2)
    assert info.video_codec == "h264"


@needs_ffmpeg
def test_render_end_to_end(source: Path, tmp_path: Path) -> None:
    spec = _spec(
        tmp_path, source=source, config=SMALL, audio_profile=AudioProfile(reduce_wind=True)
    )
    out = render_clip(spec)
    info = probe(out)
    assert (info.width, info.height) == (216, 384)
    assert info.video_codec == "h264" and info.has_audio
    assert info.fps == pytest.approx(30)
    assert info.duration_s == pytest.approx(2.0, abs=0.15)
    shown = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "stream=codec_name,pix_fmt,sample_rate",
            "-of", "csv=p=0", str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout  # fmt: skip
    assert "yuv420p" in shown and "aac" in shown and "48000" in shown


@needs_ffmpeg
def test_render_multi_keyframe(source: Path, tmp_path: Path) -> None:
    path = (CameraKeyframe(0, -30, -5, 90), CameraKeyframe(2, 30, -5, 110))
    out = render_clip(_spec(tmp_path, source=source, config=SMALL, camera_path=path))
    assert probe(out).duration_s == pytest.approx(2.0, abs=0.15)


@needs_ffmpeg
def test_render_with_overlay(source: Path, tmp_path: Path) -> None:
    ov = tmp_path / "ov.mov"
    _lavfi(
        ov,
        "color=c=red@0.5:size=216x384:rate=30:duration=2,format=yuva420p",
        extra=["-c:v", "qtrle"],
    )
    plain = render_clip(_spec(tmp_path, source=source, config=SMALL, output=tmp_path / "a.mp4"))
    comp = render_clip(
        _spec(tmp_path, source=source, config=SMALL, overlay_track=ov, output=tmp_path / "b.mp4")
    )
    assert probe(comp).duration_s == pytest.approx(2.0, abs=0.15)

    def red_minus_green(p: Path) -> float:
        raw = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", str(p), "-frames:v", "1", "-vf", "scale=1:1",
                "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
            ],
            capture_output=True,
            check=True,
        ).stdout  # fmt: skip
        return float(raw[0]) - float(raw[1])

    assert red_minus_green(comp) > red_minus_green(plain) + 15


@needs_ffmpeg
def test_wind_noise_measure(tmp_path: Path) -> None:
    low = tmp_path / "low.wav"
    high = tmp_path / "high.wav"
    _lavfi(
        low,
        "anoisesrc=color=brown:duration=2:sample_rate=16000:amplitude=0.5",
        extra=["-af", "lowpass=f=100"],
    )
    _lavfi(high, "sine=frequency=2000:duration=2:sample_rate=16000")
    assert measure_wind_noise(low, 0, 2) > 0.8
    assert measure_wind_noise(high, 0, 2) < 0.1


@needs_ffmpeg
def test_render_missing_source(tmp_path: Path) -> None:
    with pytest.raises(RenderError, match="not found"):
        render_clip(_spec(tmp_path))
