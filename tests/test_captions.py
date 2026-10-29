import json
import logging
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fakes_gemini import ApiError, FakeClient, response

from marin_reels.captions import (
    INSTAGRAM_CAPTION_LIMIT,
    CaptionConfig,
    CaptionContext,
    CaptionDraft,
    FakeCaptionWriter,
    GeminiCaptionWriter,
    StyleExample,
    TemplateCaptionWriter,
    finalize_draft,
    fmt_duration,
    load_style_examples,
    truncate_text,
    unsupported_numbers,
)
from marin_reels.gemini import GeminiConfig
from marin_reels.moments import Moment
from marin_reels.store import Ride, open_store

T0 = datetime(2026, 10, 27, 15, 0, tzinfo=UTC)
CFG = CaptionConfig()

CLIMB = CaptionContext(
    kind="climb",
    tags={"gain_m": 165.0, "duration_s": 585.0, "avg_grade_pct": 6.2},
    spot="Hawk Hill",
    ride_summary={"distance_km": 62.4, "elevation_gain_m": 1450},
    ride_date=date(2026, 10, 27),
    series="Every climb in Marin, ranked",
)


def assert_fallback(d: CaptionDraft, ctx: CaptionContext | None = None, prefix: str = "") -> None:
    ctx = ctx or CLIMB
    assert d.fallback_reason is not None
    assert d.fallback_reason.startswith(prefix)
    assert replace(d, fallback_reason=None) == TemplateCaptionWriter().draft(ctx)


def writer(client: FakeClient, **kw: Any) -> GeminiCaptionWriter:
    return GeminiCaptionWriter(
        GeminiConfig(backoff_s=0.0), client=client, sleep=lambda _s: None, **kw
    )


def good(**over: Any) -> str:
    d = {
        "text": "Hawk Hill again. 165 m in 9:45 and my legs have opinions.",
        "hashtags": ["#Marin", "roadcycling", "HawkHill", "climbing", "cyclinglife"],
        "alt_text": "Cyclist climbing Hawk Hill in fog.",
    }
    return json.dumps({**d, **over})


# --- template -----------------------------------------------------------------------------


def test_template_climb() -> None:
    d = TemplateCaptionWriter().draft(CLIMB)
    assert d.text.startswith("Hawk Hill. 165 m in 9:45. 🔥")
    assert "Every climb in Marin, ranked" in d.text
    assert {"marin", "roadcycling", "hawkhill"} <= set(d.hashtags)
    assert "#hawkhill" in d.full_text()
    assert "Hawk Hill" in d.alt_text


@pytest.mark.parametrize(
    ("kind", "tags", "spot", "expect"),
    [
        ("fast_descent", {"peak_speed_kmh": 71.4}, None, "Descent. 71 km/h. 💨"),
        ("summit", {"top_elevation_m": 436.0}, "Mt Tamalpais East Peak", "Top of Mt Tam"),
        ("power_spike", {"peak_power_w": 1004.0}, None, "Sprint. 1004 W."),
        ("hr_peak", {"peak_hr": 181.0}, None, "181 bpm"),
        ("steep_climb", {"avg_grade_pct": 11.2}, None, "Steep one. 11% average"),
        ("stop", {}, None, "Quick stop."),
        ("spot", {}, "Alpine Dam", "Alpine Dam."),
        ("mystery", {}, None, "Marin."),
    ],
)
def test_template_kinds(kind: str, tags: dict[str, Any], spot: str | None, expect: str) -> None:
    d = TemplateCaptionWriter().draft(CaptionContext(kind=kind, tags=tags, spot=spot))
    assert expect in d.text


def test_template_is_deterministic_and_clean_of_missing_tags() -> None:
    ctx = CaptionContext(kind="climb")
    w = TemplateCaptionWriter()
    assert w.draft(ctx) == w.draft(ctx)
    assert "None" not in w.draft(ctx).text


def test_fmt_duration() -> None:
    assert fmt_duration(585) == "9:45"
    assert fmt_duration(3725) == "1:02:05"
    assert fmt_duration(59.6) == "1:00"


# --- length and hashtag rules -------------------------------------------------------------


def test_finalize_enforces_hashtag_range_and_normalisation() -> None:
    many = [f"tag{i}" for i in range(40)]
    d = finalize_draft("hi", many, "", CLIMB, CFG)
    assert CFG.min_hashtags <= len(d.hashtags) <= CFG.max_hashtags
    assert d.hashtags[:3] == ("marin", "roadcycling", "hawkhill")
    d = finalize_draft("hi", ["#Cool Tag!", "COOL TAG", "", "#"], "", CaptionContext("climb"), CFG)
    assert d.hashtags.count("cooltag") == 1
    assert all(t == t.lower() and t.isalnum() for t in d.hashtags)
    assert len(finalize_draft("hi", [], "", CaptionContext("zzz"), CFG).hashtags) >= 3


def test_finalize_truncates_and_strips_inline_hashtags() -> None:
    d = finalize_draft("Big day #marin #fun. " + "word " * 200, [], "a" * 900, CLIMB, CFG)
    assert "#" not in d.text
    assert len(d.text) <= CFG.max_text_chars
    assert len(d.alt_text) <= CFG.max_alt_chars
    assert len(d.full_text()) <= INSTAGRAM_CAPTION_LIMIT


def test_finalize_respects_total_limit_with_tiny_budget() -> None:
    cfg = CaptionConfig(max_text_chars=5000, max_total_chars=100)
    d = finalize_draft("x " * 400, [f"tag{i}" for i in range(8)], "", CLIMB, cfg)
    assert len(d.full_text()) <= 100


def test_full_text_format() -> None:
    assert CaptionDraft("hi", ("a", "b")).full_text() == "hi\n\n#a #b"
    assert CaptionDraft("hi", ()).full_text() == "hi"


# --- fact checking ------------------------------------------------------------------------


def test_unsupported_numbers() -> None:
    assert unsupported_numbers("165 m in 9:45, 6.2% avg, 62 km, 2026", CLIMB) == []
    assert unsupported_numbers("Hit 80 km/h, 1,450 m", CLIMB) == ["80"]
    assert unsupported_numbers("1,450 m of climbing", CLIMB) == []
    assert unsupported_numbers("No digits here", CLIMB) == []


# --- GeminiCaptionWriter ------------------------------------------------------------------


def test_gemini_writer_happy_path() -> None:
    client = FakeClient([response(good(), prompt=800, out=120)])
    w = writer(client)
    d = w.draft(CLIMB)
    assert d.text == "Hawk Hill again. 165 m in 9:45 and my legs have opinions."
    assert d.hashtags[:3] == ("marin", "roadcycling", "hawkhill")
    assert 3 <= len(d.hashtags) <= 8
    assert d.alt_text.startswith("Cyclist")
    assert w.total_cost_usd == pytest.approx(800 * 0.30e-6 + 120 * 2.5e-6)
    prompt = client.calls[0]["contents"]
    assert "gain_m: 165.0" in prompt
    assert "Hawk Hill" in prompt
    assert "Every climb in Marin, ranked" in prompt
    assert "never invent numbers" in prompt
    assert client.calls[0]["config"].response_mime_type == "application/json"


def test_gemini_writer_prompt_includes_few_shot_examples() -> None:
    ctx = CaptionContext(
        "climb",
        examples=[
            StyleExample("Draft A", "Final A", ("shorter please",)),
            StyleExample("Draft B"),
        ],
    )
    client = FakeClient([response(good())])
    writer(client).draft(ctx)
    p = client.calls[0]["contents"]
    assert "Draft: Draft A" in p
    assert "Bryce's edit: Final A" in p
    assert "Bryce's note: shorter please" in p


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "",
        "[]",
        json.dumps({"text": "", "hashtags": []}),
        json.dumps({"hashtags": ["marin"]}),
    ],
)
def test_gemini_writer_malformed_falls_back_to_template(bad: str) -> None:
    client = FakeClient([response(bad)])
    d = writer(client).draft(CLIMB)
    assert_fallback(d, prefix="gemini_error")
    assert len(client.calls) == 3


def test_gemini_writer_retries_then_succeeds() -> None:
    client = FakeClient([ApiError(503), response("nope"), response(good())])
    d = writer(client).draft(CLIMB)
    assert d.text.startswith("Hawk Hill again")


def test_gemini_writer_api_failure_falls_back() -> None:
    assert_fallback(writer(FakeClient([ApiError(400)])).draft(CLIMB), prefix="gemini_error")


def test_gemini_writer_rejected_key_logs_error(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        d = writer(FakeClient([ApiError(401)])).draft(CLIMB)
    assert_fallback(d, prefix="auth")
    assert any(r.levelno == logging.ERROR for r in caplog.records)


def test_gemini_writer_missing_key_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert_fallback(GeminiCaptionWriter(GeminiConfig()).draft(CLIMB), prefix="auth")


def test_gemini_writer_rejects_invented_numbers() -> None:
    client = FakeClient([response(good(text="Crushed it at 42 km/h up Hawk Hill."))])
    assert_fallback(writer(client).draft(CLIMB), prefix="rejected")


def test_gemini_writer_rejects_ai_boilerplate() -> None:
    client = FakeClient([response(good(text="Excited to share this Hawk Hill climb!"))])
    assert_fallback(writer(client).draft(CLIMB), prefix="rejected")


def test_gemini_writer_cleans_oversized_output() -> None:
    long = good(text="Hawk Hill. " * 100, hashtags=[f"t{i}" for i in range(50)])
    d = writer(FakeClient([response(long)])).draft(CLIMB)
    assert len(d.text) <= CFG.max_text_chars
    assert len(d.hashtags) == CFG.max_hashtags
    assert len(d.full_text()) <= INSTAGRAM_CAPTION_LIMIT


def test_gemini_writer_accepts_string_hashtags() -> None:
    d = writer(FakeClient([response(good(hashtags="#marin, #roadcycling #climbing"))])).draft(CLIMB)
    assert {"marin", "roadcycling", "climbing"} <= set(d.hashtags)


def test_custom_fallback_used() -> None:
    canned = CaptionDraft("fallback", ("marin",))
    w = writer(FakeClient([response("bad")]), fallback=FakeCaptionWriter(canned))
    assert replace(w.draft(CLIMB), fallback_reason=None) == canned


def test_fake_writer_records_calls() -> None:
    f = FakeCaptionWriter()
    assert f.draft(CLIMB) == TemplateCaptionWriter().draft(CLIMB)
    assert f.calls == [CLIMB]


# --- few-shot from the store --------------------------------------------------------------


def moment(i: int) -> Moment:
    return Moment(
        "climb",
        T0,
        T0 + timedelta(seconds=30),
        0.0 + i * 100,
        30.0 + i * 100,
        0.5,
        spot="Hawk Hill",
    )


def test_load_style_examples(tmp_path: Path) -> None:
    st = open_store(tmp_path / "db.sqlite")
    st.add_ride(Ride(id="r1", folder="rides/r1"))
    ids = st.add_moments("r1", [moment(i) for i in range(5)])

    def clip(i: int, draft: str) -> int:
        return st.add_clip("r1", moment_id=ids[i], caption_draft=draft).id

    edited = clip(0, "Draft edited")
    st.edit_caption(edited, "Final edited")
    unchanged = clip(1, "Draft same")
    st.edit_caption(unchanged, "Draft same")
    noted = clip(2, "Draft noted")
    st.add_note(noted, "too long")
    clip(3, "")  # no draft: skipped
    clip(4, "Draft never reviewed")  # no final, no notes: skipped
    edited2 = clip(0, "Draft edited 2")
    st.edit_caption(edited2, "Final edited 2")
    st.add_note(edited2, "more face")

    ex = load_style_examples(st, limit=10)
    assert [e.draft for e in ex] == ["Draft edited 2", "Draft edited", "Draft noted", "Draft same"]
    assert ex[0].final == "Final edited 2"
    assert ex[0].notes == ("more face",)
    assert ex[2].final is None
    assert ex[2].notes == ("too long",)
    assert [e.draft for e in load_style_examples(st, limit=2)] == ["Draft edited 2", "Draft edited"]
    assert load_style_examples(st, limit=0) == []
    st.close()


def test_load_style_examples_empty_store(tmp_path: Path) -> None:
    st = open_store(tmp_path / "db.sqlite")
    assert load_style_examples(st) == []
    st.close()


def test_numbers_inside_string_tags_allowed() -> None:
    ctx = CaptionContext("climb", tags={"label": "Route 101 loop"}, ride_summary={"name": "Ride 7"})
    assert unsupported_numbers("Route 101, ride 7", ctx) == []
    assert unsupported_numbers("Route 102", ctx) == ["102"]


def test_truncate_does_not_split_emoji_sequences() -> None:
    family = "👨\u200d👩\u200d👧"
    for n in range(8, 30):
        out = truncate_text("ab " + family * 6 + " tail", n)
        assert not out.rstrip("…").endswith(("\u200d", "\ufe0f"))
    out = truncate_text("hello ❤️❤️❤️❤️❤️", 9)
    assert out == "hello…"
