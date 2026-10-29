from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from marin_reels.moments import Moment
from marin_reels.review import create_app
from marin_reels.store import Ride, open_store

T0 = datetime(2026, 10, 27, 15, 0, tzinfo=UTC)


@pytest.fixture
def media(tmp_path: Path) -> Path:
    root = tmp_path / "out"
    (root / "r1").mkdir(parents=True)
    (root / "r1" / "a.mp4").write_bytes(b"fakevideo")
    (root / "r1" / "a.jpg").write_bytes(b"fakejpg")
    (tmp_path / "secret.txt").write_text("nope")
    return root


@pytest.fixture
def db(tmp_path: Path, media: Path) -> Path:
    path = tmp_path / "data" / "m.db"
    st = open_store(path)
    st.add_ride(Ride(id="r1", folder="rides/r1", start_utc=T0))
    mid = st.add_moments(
        "r1",
        [Moment("steep_climb", T0, T0 + timedelta(seconds=30), 0, 30, 0.8, {"grade_pct": 11.2})],
    )[0]
    st.add_clip(
        "r1",
        moment_id=mid,
        render_path=str(media / "r1" / "a.mp4"),
        thumbnail_path="r1/a.jpg",  # relative to media root
        duration_s=30,
        rank_score=0.5,
        caption_draft="AI <b>draft</b>",
        status="queued",
        features={"content_type": "climb"},
    )
    st.add_clip("r1", rank_score=0.9, caption_draft="second", status="queued")
    st.add_clip("r1", rank_score=0.1, status="rendered", render_path="/etc/hosts")
    st.close()
    return path


@pytest.fixture
def client(db: Path, media: Path) -> TestClient:
    return TestClient(create_app(db, media), follow_redirects=False)


def test_empty_state(tmp_path: Path) -> None:
    c = TestClient(create_app(tmp_path / "e.db", tmp_path))
    r = c.get("/")
    assert r.status_code == 200
    assert "Nothing here" in r.text and "nothing approved" in r.text and "never" in r.text
    for tab in ("approved", "rejected", "posted", "failed", "all"):
        assert c.get("/", params={"status": tab}).status_code == 200


def test_queue_lists_in_rank_order(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    assert html.index("second") < html.index("AI &lt;b&gt;draft")  # escaped, rank order
    assert "Steep climb" in html and "/media/r1/a.jpg" in html
    assert "Review<span" in html  # tab


def test_unknown_tab_and_clip(client: TestClient) -> None:
    assert client.get("/", params={"status": "bogus"}).status_code == 404
    assert client.get("/clips/999").status_code == 404
    assert client.post("/clips/999/approve").status_code == 404


def test_detail_page(client: TestClient) -> None:
    r = client.get("/clips/1")
    assert r.status_code == 200
    assert "<video" in r.text and "/media/r1/a.mp4" in r.text
    assert "grade pct: 11.2" in r.text  # tag chip
    assert "AI &lt;b&gt;draft" in r.text
    assert "No notes yet" in r.text


def test_outside_media_has_no_preview(client: TestClient) -> None:
    r = client.get("/clips/3")
    assert r.status_code == 200 and "No preview available" in r.text and "/etc/hosts" not in r.text


def test_approve_reject_and_next_to_post(client: TestClient, db: Path) -> None:
    r = client.post("/clips/1/approve")
    assert r.status_code == 303 and r.headers["location"] == "/clips/1"
    assert "clip #1" in client.get("/").text  # next to post
    assert (
        client.post("/clips/2/reject", data={"next": "/?status=review"}).headers["location"]
        == "/?status=review"
    )
    st = open_store(db)
    assert st.get_clip(1).status == "approved" and st.get_clip(2).status == "rejected"
    assert "clip #2" not in client.get("/", params={"status": "review"}).text.split("<main>")[0]
    assert "Second" not in client.get("/", params={"status": "review"}).text
    assert "second" in client.get("/", params={"status": "rejected"}).text


def test_redirect_next_is_local_only(client: TestClient) -> None:
    for bad in ("https://evil.example", "//evil.example"):
        r = client.post("/clips/1/approve", data={"next": bad})
        assert r.headers["location"] == "/clips/1"


def test_edit_caption(client: TestClient, db: Path) -> None:
    assert client.post("/clips/1/caption", data={"caption": "  my caption  "}).status_code == 303
    st = open_store(db)
    clip = st.get_clip(1)
    assert clip.caption_final == "my caption" and clip.caption_draft == "AI <b>draft</b>"
    page = client.get("/clips/1").text
    assert "my caption" in page and "AI draft" in page


def test_add_note(client: TestClient, db: Path) -> None:
    client.post("/clips/1/note", data={"body": "more face"})
    client.post("/clips/1/note", data={"body": "   "})  # ignored
    assert [n.body for n in open_store(db).list_notes(1)] == ["more face"]
    page = client.get("/clips/1").text
    assert "more face" in page and "UTC" in page


def test_move_priority(client: TestClient, db: Path) -> None:
    st = open_store(db)
    assert [c.id for c in st.list_clips("queued")] == [2, 1]
    assert client.post("/clips/1/move", data={"direction": "up"}).status_code == 303
    assert [c.id for c in st.list_clips("queued")] == [1, 2]
    client.post("/clips/1/move", data={"direction": "up"})  # already top: no-op
    assert [c.id for c in st.list_clips("queued")] == [1, 2]
    client.post("/clips/1/move", data={"direction": "down"})
    assert [c.id for c in st.list_clips("queued")] == [2, 1]
    assert client.post("/clips/1/move", data={"direction": "sideways"}).status_code == 422


def test_media_served_and_traversal_rejected(client: TestClient) -> None:
    ok = client.get("/media/r1/a.mp4")
    assert ok.status_code == 200 and ok.content == b"fakevideo"
    assert client.get("/media/r1/nope.mp4").status_code == 404
    assert client.get("/media/r1").status_code == 404  # directory
    for bad in ("../secret.txt", "r1/../../secret.txt", "%2e%2e/secret.txt", "..%2fsecret.txt"):
        assert client.get(f"/media/{bad}").status_code == 404, bad
    assert client.get("/media//etc/hosts").status_code == 404


def test_media_symlink_escape_rejected(client: TestClient, media: Path, tmp_path: Path) -> None:
    (media / "link.txt").symlink_to(tmp_path / "secret.txt")
    assert client.get("/media/link.txt").status_code == 404
