from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio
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
    (tmp_path / "secret.mp4").write_text("nope")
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
    assert "second" not in client.get("/", params={"status": "review"}).text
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


def raw_get(app: Any, path: str) -> int:
    """GET ``path`` through the ASGI app without any client-side URL normalisation."""
    status = 0

    async def run() -> None:
        nonlocal status

        sent = False

        async def receive() -> dict[str, Any]:
            nonlocal sent
            if sent:
                return {"type": "http.disconnect"}
            sent = True
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg: dict[str, Any]) -> None:
            nonlocal status
            if msg["type"] == "http.response.start":
                status = msg["status"]

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
            "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
            "headers": [(b"host", b"127.0.0.1:8765")], "server": ("127.0.0.1", 8765),
            "client": ("127.0.0.1", 1),
        }  # fmt: skip
        await app(scope, receive, send)

    anyio.run(run)
    return status


def test_media_raw_traversal_hits_server_check(db: Path, media: Path) -> None:
    app = create_app(db, media)
    assert raw_get(app, "/media/r1/a.mp4") == 200
    for bad in (
        "/media/../secret.mp4",
        "/media/r1/../../secret.mp4",
        "/media/..%2fsecret.mp4",
        "/media/%2e%2e/secret.mp4",
        "/media//etc/hosts",
    ):
        assert raw_get(app, bad) == 404, bad


def test_media_extension_allowlist(client: TestClient, media: Path) -> None:
    (media / "x.db").write_bytes(b"sqlite")
    (media / "x.fit").write_bytes(b"fit")
    assert client.get("/media/x.db").status_code == 404
    assert client.get("/media/x.fit").status_code == 404
    assert client.get("/media/r1/a.jpg").status_code == 200


def test_csrf_origin_check(db: Path, media: Path) -> None:
    c = TestClient(create_app(db, media), base_url="http://127.0.0.1:8765", follow_redirects=False)
    assert c.post("/clips/1/approve", headers={"Origin": "http://evil.example"}).status_code == 403
    assert (
        c.post("/clips/1/approve", headers={"Origin": "http://127.0.0.1:9999"}).status_code == 403
    )
    assert (
        c.post("/clips/1/approve", headers={"Referer": "http://evil.example/x"}).status_code == 403
    )
    assert (
        c.post("/clips/1/approve", headers={"Origin": "http://127.0.0.1:8765"}).status_code == 303
    )
    assert (
        c.post("/clips/1/approve", headers={"Referer": "http://127.0.0.1:8765/"}).status_code == 303
    )
    assert c.post("/clips/1/approve").status_code == 303  # no headers: curl/tests
    assert open_store(db).get_clip(1).status == "approved"


def test_blank_caption_clears_final(client: TestClient, db: Path) -> None:
    client.post("/clips/1/caption", data={"caption": "mine"})
    client.post("/clips/1/caption", data={"caption": "   "})
    clip = open_store(db).get_clip(1)
    assert clip.caption_final is None and clip.caption == "AI <b>draft</b>"


def test_permalink_only_http(client: TestClient, db: Path) -> None:
    st = open_store(db)
    st.record_post(1, posted_at=T0, permalink="javascript:alert(1)")
    st.record_post(2, posted_at=T0, permalink="https://instagram.com/reel/x")
    assert "javascript:" not in client.get("/clips/1").text
    assert 'href="https://instagram.com/reel/x"' in client.get("/clips/2").text


def test_move_uses_tab_statuses(client: TestClient, db: Path) -> None:
    st = open_store(db)  # review tab = clips 2 (.9), 1 (.5), 3 rendered (.1)
    client.post("/clips/3/move", data={"direction": "up", "tab": "review"})
    assert [c.id for c in st.list_clips() if c.status in ("rendered", "queued")] == [2, 1, 3][
        :0
    ] + [2, 3, 1]


def test_media_served_and_traversal_rejected(client: TestClient) -> None:
    ok = client.get("/media/r1/a.mp4")
    assert ok.status_code == 200 and ok.content == b"fakevideo"
    assert client.get("/media/r1/nope.mp4").status_code == 404
    assert client.get("/media/r1").status_code == 404  # directory
    for bad in ("../secret.mp4", "r1/../../secret.mp4", "%2e%2e/secret.mp4", "..%2fsecret.mp4"):
        assert client.get(f"/media/{bad}").status_code == 404, bad
    assert client.get("/media//etc/hosts").status_code == 404


def test_media_symlink_escape_rejected(client: TestClient, media: Path, tmp_path: Path) -> None:
    (media / "link.mp4").symlink_to(tmp_path / "secret.mp4")
    assert client.get("/media/link.mp4").status_code == 404


def test_fmt_feature_renders_nested_values() -> None:
    from marin_reels.review.app import _fmt_feature

    assert _fmt_feature({"road_share": 0.627, "moves": 4}) == "road share: 0.63, moves: 4"
    assert _fmt_feature(["speed", "mini_map"]) == "speed, mini_map"
    assert _fmt_feature([]) == "none"
    assert _fmt_feature(None) == "none"
