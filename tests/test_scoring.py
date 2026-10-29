import json
import math
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fakes_gemini import ApiError, FakeClient, response

from marin_reels.gemini import GeminiConfig, GeminiParseError
from marin_reels.render import probe
from marin_reels.scoring import (
    FakeScorer,
    GeminiScorer,
    Highlight,
    PreviewConfig,
    ScoreResult,
    ScoringConfig,
    ScoringError,
    ScoringInput,
    ScoringWeights,
    ViewSuggestion,
    camera_path_from_suggestions,
    make_previews,
    make_previews_clamped,
    overall_score,
    parse_score_json,
)

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg not installed",
)

GOOD: dict[str, Any] = {
    "visual_interest": 0.8,
    "rider_reaction": 0.6,
    "highlights": [{"t_s": 12.5, "label": "fog", "note": "fog over the bridge"}],
    "camera": [
        {"t_s": 0, "view": "road", "yaw_deg": 0, "pitch_deg": 0},
        {"t_s": 14, "view": "rider", "yaw_deg": 0, "pitch_deg": 0},
    ],
    "best_window": {"start_s": 5, "end_s": 25},
    "flags": ["wind_noise"],
    "rationale": "Foggy and sweaty.",
}


def window(tmp_path: Path, dur: float = 30.0) -> ScoringInput:
    front, rider = tmp_path / "f.mp4", tmp_path / "r.mp4"
    front.write_bytes(b"front-bytes")
    rider.write_bytes(b"rider-bytes")
    return ScoringInput("climb", {"gain_m": 165.0}, "Hawk Hill", front, rider, dur)


def scorer(client: FakeClient, **kw: Any) -> GeminiScorer:
    cfg = GeminiConfig(backoff_s=0.0)
    return GeminiScorer(cfg, client=client, sleep=lambda _s: None, **kw)


# --- parsing ------------------------------------------------------------------------------


def test_parse_valid() -> None:
    r = parse_score_json(json.dumps(GOOD), 30.0)
    assert (r.visual_interest, r.rider_reaction) == (0.8, 0.6)
    assert r.highlights == (Highlight(12.5, "fog", "fog over the bridge"),)
    assert r.camera == (ViewSuggestion(0, "road"), ViewSuggestion(14, "rider"))
    assert (r.best_start_s, r.best_end_s) == (5, 25)
    assert r.flags == ("wind_noise",)
    assert not r.fallback


def test_parse_clamps_and_repairs() -> None:
    bad = {
        "visual_interest": 1.7,
        "rider_reaction": "-3",
        "highlights": [
            {"t_s": 99, "label": "Dragon"},
            {"t_s": "x", "label": "fog"},
            "junk",
        ],
        "camera": [
            {"t_s": -4, "view": "ROAD"},
            {"t_s": 5, "view": "custom", "yaw_deg": 190, "pitch_deg": 120},
            {"t_s": 6, "view": "custom"},
            {"t_s": 7, "view": "moon"},
            {"t_s": float("nan"), "view": "rider"},
        ],
        "best_window": {"start_s": 28, "end_s": 4},
        "flags": ["Too Dark", "none", "bogus", "too_dark", 7],
        "rationale": "x" * 1000,
    }
    r = parse_score_json(json.dumps(bad), 30.0)
    assert (r.visual_interest, r.rider_reaction) == (1.0, 0.0)
    assert r.highlights == (Highlight(30.0, "other", ""),)
    assert r.camera[0] == ViewSuggestion(0.0, "road")
    assert r.camera[1] == ViewSuggestion(5.0, "custom", -170.0, 90.0)
    assert len(r.camera) == 2
    assert (r.best_start_s, r.best_end_s) == (0.0, 30.0)  # inverted window ignored
    assert r.flags == ("too_dark",)
    assert len(r.rationale) == 300


def test_parse_one_score_missing_is_ok() -> None:
    r = parse_score_json('{"visual_interest": 0.4}', 10.0)
    assert (r.visual_interest, r.rider_reaction) == (0.4, 0.0)


def test_parse_strips_code_fences() -> None:
    r = parse_score_json("```json\n" + json.dumps(GOOD) + "\n```", 30.0)
    assert r.visual_interest == 0.8


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "not json",
        "[1, 2]",
        "{}",
        '{"visual_interest": "n/a"}',
        '{"visual_interest": true}',
    ],
)
def test_parse_unusable_raises(text: str) -> None:
    with pytest.raises(GeminiParseError):
        parse_score_json(text, 30.0)


# --- overall score ------------------------------------------------------------------------


def result(
    vi: float, rr: float, flags: tuple[str, ...] = (), fallback: bool = False
) -> ScoreResult:
    return ScoreResult(vi, rr, 30.0, flags=flags, fallback=fallback)


def test_overall_blend_and_weights() -> None:
    assert overall_score(0.5, result(1.0, 1.0)) == pytest.approx(0.4 * 0.5 + 0.35 + 0.25)
    only_tele = ScoringConfig(weights=ScoringWeights(1.0, 0.0, 0.0))
    assert overall_score(0.3, result(1.0, 1.0), only_tele) == pytest.approx(0.3)
    zero = ScoringConfig(weights=ScoringWeights(0.0, 0.0, 0.0))
    assert overall_score(0.3, result(1.0, 1.0), zero) == 0.3


def test_overall_flags_penalise_and_fallback_uses_telemetry() -> None:
    clean = overall_score(0.5, result(0.8, 0.8))
    assert overall_score(0.5, result(0.8, 0.8, ("nothing_happening",))) == pytest.approx(clean / 2)
    assert overall_score(0.5, result(0, 0, ("scoring_failed",), fallback=True)) == 0.5
    assert 0.0 <= overall_score(7.0, result(1, 1)) <= 1.0


def test_weights_from_store_mapping() -> None:
    w = ScoringWeights.from_mapping({"telemetry": 2.0, "unrelated": 9.0})
    assert (w.telemetry, w.visual_interest) == (2.0, 0.35)


# --- GeminiScorer -------------------------------------------------------------------------


def test_gemini_scorer_happy_path(tmp_path: Path) -> None:
    client = FakeClient([response(json.dumps(GOOD), prompt=20_000, out=500, thoughts=500)])
    s = scorer(client)
    r = s.score(window(tmp_path))
    assert r.visual_interest == 0.8
    assert r.model == s.gemini.model
    # 20000 in * $0.30/M + 1000 out * $2.50/M
    assert r.usage is not None
    assert r.usage.cost_usd == pytest.approx(0.006 + 0.0025)
    assert s.total_cost_usd == pytest.approx(r.usage.cost_usd)
    (call,) = client.calls
    assert call["model"] == s.gemini.model
    contents = call["contents"]
    assert "Hawk Hill" in contents[0]
    assert "gain_m=165.0" in contents[0]
    assert "VIDEO 1" in contents[1]
    assert contents[2].inline_data.data == b"front-bytes"
    assert contents[4].inline_data.data == b"rider-bytes"
    assert contents[2].video_metadata.fps == 2.0
    cfg = call["config"]
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_schema is not None
    assert cfg.media_resolution.name == "MEDIA_RESOLUTION_LOW"
    assert client.uploads == []


def test_gemini_scorer_retries_transient_errors(tmp_path: Path) -> None:
    client = FakeClient([ApiError(503), ApiError(429), response(json.dumps(GOOD))])
    r = scorer(client).score(window(tmp_path))
    assert not r.fallback
    assert len(client.calls) == 3


def test_gemini_scorer_retries_malformed_then_succeeds(tmp_path: Path) -> None:
    client = FakeClient([response("oops"), response(json.dumps(GOOD))])
    assert not scorer(client).score(window(tmp_path)).fallback
    assert len(client.calls) == 2


def test_gemini_scorer_malformed_falls_back(tmp_path: Path) -> None:
    client = FakeClient([response("{not json")])
    r = scorer(client).score(window(tmp_path))
    assert r.fallback
    assert r.flags == ("scoring_failed",)
    assert (r.best_start_s, r.best_end_s) == (0.0, 30.0)
    assert overall_score(0.7, r) == 0.7
    assert len(client.calls) == 3  # max_attempts


def test_gemini_scorer_request_failure_raises(tmp_path: Path) -> None:
    with pytest.raises(ScoringError):
        scorer(FakeClient([ApiError(400)])).score(window(tmp_path))
    client = FakeClient([ApiError(503)])
    with pytest.raises(ScoringError):
        scorer(client).score(window(tmp_path))
    assert len(client.calls) == 3


def test_gemini_scorer_uses_files_api_for_big_previews(tmp_path: Path) -> None:
    client = FakeClient([response(json.dumps(GOOD))])
    r = scorer(client, inline_max_bytes=1).score(window(tmp_path))
    assert not r.fallback
    assert len(client.uploads) == 2
    contents = client.calls[0]["contents"]
    assert contents[2].file_data.file_uri == "https://files/1"
    assert sorted(client.deleted) == ["files/1", "files/2"]


def test_gemini_scorer_deletes_uploads_on_failure(tmp_path: Path) -> None:
    client = FakeClient([ApiError(400)])
    with pytest.raises(ScoringError):
        scorer(client, inline_max_bytes=1).score(window(tmp_path))
    assert len(client.deleted) == 2


def test_gemini_scorer_without_key_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ScoringError, match="GEMINI_API_KEY"):
        GeminiScorer().score(window(tmp_path))


# --- FakeScorer and camera path -----------------------------------------------------------


def test_fake_scorer_is_deterministic(tmp_path: Path) -> None:
    w = window(tmp_path)
    f = FakeScorer()
    a, b = f.score(w), f.score(w)
    assert a == b
    assert 0 <= a.visual_interest <= 1
    other = ScoringInput("fast_descent", {}, None, w.front_path, w.rider_path, 30.0)
    assert f.score(other) != a
    assert f.calls == [w, w, other]


def test_camera_path_from_suggestions_uses_result_duration() -> None:
    r = ScoreResult(
        0.5, 0.5, 30.0, camera=(ViewSuggestion(0, "road"), ViewSuggestion(10, "scenery-left"))
    )
    p = camera_path_from_suggestions(r)
    assert p[0].yaw_deg == 0.0
    assert p[-1].yaw_deg == -90.0
    assert camera_path_from_suggestions(ScoreResult(0, 0, 30.0, fallback=True)) == [p[0]]


# --- previews (ffmpeg) --------------------------------------------------------------------


@pytest.fixture
def equirect(tmp_path: Path) -> Path:
    out = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=256x128:rate=10:duration=4",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(out),
        ],
        check=True,
    )  # fmt: skip
    return out


TINY = PreviewConfig(width=90, height=160, fps=2.0)


@needs_ffmpeg
def test_make_previews(equirect: Path, tmp_path: Path) -> None:
    front, rider = make_previews(equirect, 1.0, 3.0, tmp_path / "prev", TINY)
    assert front != rider
    for p in (front, rider):
        info = probe(p)
        assert (info.width, info.height) == (90, 160)
        assert info.fps == pytest.approx(2.0)
        assert info.duration_s == pytest.approx(2.0, abs=0.6)
        assert not info.has_audio
    assert front.read_bytes() != rider.read_bytes()  # different views


@needs_ffmpeg
def test_make_previews_with_audio(equirect: Path, tmp_path: Path) -> None:
    cfg = PreviewConfig(width=90, height=160, fps=2.0, include_audio=True)
    front, _ = make_previews(equirect, 0.0, 2.0, tmp_path, cfg)
    assert probe(front).has_audio


@needs_ffmpeg
def test_make_previews_bad_input(equirect: Path, tmp_path: Path) -> None:
    with pytest.raises(ScoringError):
        make_previews(equirect, 3.0, 2.0, tmp_path, TINY)
    with pytest.raises(ScoringError):
        make_previews(tmp_path / "missing.mp4", 0.0, 2.0, tmp_path, TINY)


def test_overall_score_non_finite_inputs() -> None:
    nan = float("nan")
    assert overall_score(nan, result(0.8, 0.8)) == pytest.approx(0.48)
    assert math.isfinite(overall_score(nan, result(0.8, 0.8)))
    bad_w = ScoringConfig(weights=ScoringWeights(nan, 0.5, nan))
    assert overall_score(0.9, result(0.8, 0.2), bad_w) == pytest.approx(0.8)
    assert overall_score(0.5, result(nan, nan)) == pytest.approx(0.2)
    assert (
        overall_score(nan, result(0.8, 0.8), ScoringConfig(weights=ScoringWeights(nan, nan, nan)))
        == 0.0
    )


def test_scorer_cleans_up_when_second_upload_fails(tmp_path: Path) -> None:
    client = FakeClient([response(json.dumps(GOOD))])
    orig = client.files.upload

    def flaky(file: str, config: Any = None) -> Any:
        if client.uploads:
            raise RuntimeError("boom")
        return orig(file, config)

    client.files.upload = flaky
    with pytest.raises(ScoringError, match="boom"):
        scorer(client, inline_max_bytes=1).score(window(tmp_path))
    assert client.deleted == ["files/1"]
    assert client.calls == []


def test_scorer_cleans_up_when_file_processing_fails(tmp_path: Path) -> None:
    client = FakeClient([response(json.dumps(GOOD))])
    client.files.get = lambda name: SimpleNamespace(
        name=name, uri="u", state=SimpleNamespace(name="FAILED")
    )
    with pytest.raises(ScoringError, match="failed to process"):
        scorer(client, inline_max_bytes=1).score(window(tmp_path))
    assert client.deleted == ["files/1"]


def test_httpx_transport_errors_are_retried(tmp_path: Path) -> None:
    client = FakeClient(
        [httpx.ReadTimeout("slow"), httpx.ConnectError("down"), response(json.dumps(GOOD))]
    )
    assert not scorer(client).score(window(tmp_path)).fallback
    assert len(client.calls) == 3


def test_custom_view_at_pole_gives_valid_render_path() -> None:
    from marin_reels.render import ClipSpec, validate_spec

    r = ScoreResult(
        0.5,
        0.5,
        30.0,
        camera=(ViewSuggestion(0, "road"), ViewSuggestion(10, "custom", 40.0, 90.0)),
    )
    p = camera_path_from_suggestions(r)
    assert all(-90.0 <= k.pitch_deg <= 90.0 for k in p)
    assert p[-1].pitch_deg == 90.0
    validate_spec(ClipSpec(Path("a"), 0, 30, Path("b"), tuple(p)))


def test_schema_camera_has_no_non_null_defaults() -> None:
    from marin_reels.scoring import ScoreSchema

    props = ScoreSchema.model_json_schema()["$defs"]["_CameraSchema"]["properties"]
    for name in ("yaw_deg", "pitch_deg"):
        assert props[name].get("default") is None


@needs_ffmpeg
def test_make_previews_clamps_to_video_end(equirect: Path, tmp_path: Path) -> None:
    front, _, dur = make_previews_clamped(equirect, 2.0, 50.0, tmp_path, TINY)
    assert dur == pytest.approx(2.0, abs=0.3)
    assert probe(front).duration_s == pytest.approx(dur, abs=0.6)
    with pytest.raises(ScoringError, match="past the end"):
        make_previews_clamped(equirect, 30.0, 40.0, tmp_path, TINY)
