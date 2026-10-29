import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from marin_reels import store as store_mod
from marin_reels.moments import Moment
from marin_reels.store import Metrics, Ride, Store, open_store

T0 = datetime(2026, 10, 27, 15, 0, tzinfo=UTC)


@pytest.fixture
def st(tmp_path: Path) -> Store:
    return open_store(tmp_path / "nested" / "dir" / "x.db")


def moment(kind: str = "climb", offset_s: int = 0) -> Moment:
    return Moment(
        kind=kind,
        start=T0 + timedelta(seconds=offset_s),
        end=T0 + timedelta(seconds=offset_s + 30),
        start_elapsed_s=offset_s,
        end_elapsed_s=offset_s + 30,
        score=0.7,
        tags={"grade_pct": 9.5, "label": "steep"},
        spot="Hawk Hill",
    )


def seeded(st: Store) -> tuple[str, int]:
    st.add_ride(Ride(id="r1", folder="rides/r1", start_utc=T0))
    ids = st.add_moments("r1", [moment()])
    return "r1", ids[0]


def test_open_creates_dirs_wal_fk(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b.db"
    st = open_store(path)
    assert path.exists()
    assert st.schema_version == len(store_mod.MIGRATIONS)
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    conn.close()
    with pytest.raises(sqlite3.IntegrityError):
        st._conn.execute("INSERT INTO moments (ride_id, kind, start_utc, end_utc,"
                         " start_elapsed_s, end_elapsed_s, score, created_at)"
                         " VALUES ('nope','k','a','b',0,1,0,'t')")  # fmt: skip


def test_reopen_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "x.db"
    a = open_store(path)
    a.add_ride(Ride(id="r", folder="f"))
    a.close()
    b = open_store(path)
    assert b.get_ride("r").folder == "f"
    assert b.schema_version == len(store_mod.MIGRATIONS)


def test_migrations_upgrade_and_reject_newer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "x.db"
    open_store(path).add_ride(Ride(id="r", folder="f"))
    base = len(store_mod.MIGRATIONS)
    monkeypatch.setattr(
        store_mod,
        "MIGRATIONS",
        [*store_mod.MIGRATIONS, "ALTER TABLE rides ADD COLUMN extra TEXT;\nCREATE TABLE t2 (x)"],
    )
    st = open_store(path)
    assert st.schema_version == base + 1
    assert st._conn.execute("SELECT extra FROM rides").fetchone()[0] is None
    st.close()
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="newer"):
        open_store(path)


def test_failed_migration_rolls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "x.db"
    open_store(path).close()
    monkeypatch.setattr(
        store_mod, "MIGRATIONS", [*store_mod.MIGRATIONS, "CREATE TABLE ok (x);\nBOGUS SQL"]
    )
    with pytest.raises(sqlite3.OperationalError):
        open_store(path)
    monkeypatch.undo()
    st = open_store(path)
    assert st.schema_version == len(store_mod.MIGRATIONS)
    assert st._conn.execute("SELECT name FROM sqlite_master WHERE name='ok'").fetchone() is None


def test_rides(st: Store) -> None:
    r = st.add_ride(
        Ride(id="r1", folder="rides/r1", fit_path="a.fit", start_utc=T0, summary={"km": 42})
    )
    assert r.summary == {"km": 42}
    assert r.start_utc == T0
    assert r.created_at is not None
    st.set_ride_sync("r1", 2.5, 0.9)
    st.set_ride_status("r1", "synced")
    got = st.get_ride("r1")
    assert (got.sync_offset_s, got.sync_confidence, got.status) == (2.5, 0.9, "synced")
    st.add_ride(Ride(id="r1", folder="other"))  # upsert
    assert st.get_ride("r1").folder == "other"
    assert [x.id for x in st.list_rides()] == ["r1"]
    with pytest.raises(KeyError):
        st.get_ride("missing")
    with pytest.raises(ValueError, match="naive"):
        st.add_ride(Ride(id="r2", folder="f", start_utc=datetime(2026, 1, 1)))


def test_moments_replace_and_roundtrip(st: Store) -> None:
    rid, _ = seeded(st)
    ids = st.add_moments(rid, [moment("fast_descent", 100), moment("climb", 0)])
    rows = st.list_moments(rid)
    assert [m.kind for m in rows] == ["climb", "fast_descent"]  # time-sorted, old ones replaced
    assert rows[0].tags == {"grade_pct": 9.5, "label": "steep"}
    assert rows[0].spot == "Hawk Hill"
    assert st.get_moment(ids[0]).kind == "fast_descent"
    with pytest.raises(KeyError):
        st.get_moment(9999)


def test_clips_queue_and_review_actions(st: Store) -> None:
    rid, mid = seeded(st)
    a = st.add_clip(
        rid,
        moment_id=mid,
        render_path="out/r1/a.mp4",
        duration_s=30,
        features={"content_type": "climb", "widgets": ["map"]},
        rank_score=0.5,
        caption_draft="draft a",
        status="queued",
    )
    b = st.add_clip(rid, rank_score=0.9, caption_draft="draft b", status="queued")
    c = st.add_clip(rid, rank_score=0.1)
    assert c.status == "rendered"
    assert [i.clip.id for i in st.list_queue("queued")] == [b.id, a.id]
    item = st.get_queue_item(a.id)
    assert item.kind == "climb" and item.tags["grade_pct"] == 9.5 and item.spot == "Hawk Hill"
    assert st.get_queue_item(b.id).kind is None
    assert st.status_counts()["queued"] == 2

    st.adjust_rank(a.id, 1.0)  # manual bump beats b
    assert [i.clip.id for i in st.list_queue("queued")] == [a.id, b.id]
    assert st.get_clip(a.id).rank == pytest.approx(1.5)
    st.set_rank_score(a.id, 0.0)
    assert st.get_clip(a.id).rank == pytest.approx(1.0)  # adjust survives re-ranking

    assert st.get_clip(a.id).caption == "draft a"
    st.edit_caption(a.id, "final a")
    assert st.get_clip(a.id).caption == "final a"
    assert st.get_clip(a.id).caption_draft == "draft a"
    st.update_clip_features(a.id, {"face_time_s": 4.0})
    assert st.get_clip(a.id).features == {
        "content_type": "climb",
        "widgets": ["map"],
        "face_time_s": 4.0,
    }

    st.approve(a.id)
    st.reject(b.id)
    assert st.get_clip(a.id).status == "approved"
    assert [x.id for x in st.list_clips("rejected")] == [b.id]
    assert len(st.list_clips(ride_id=rid)) == 3
    with pytest.raises(ValueError):
        st.set_clip_status(a.id, "bogus")
    with pytest.raises(ValueError):
        st.add_clip(rid, status="bogus")
    with pytest.raises(ValueError):
        st.list_queue("bogus")
    with pytest.raises(KeyError):
        st.approve(9999)
    with pytest.raises(KeyError):
        st.adjust_rank(9999, 1)


def test_moment_replacement_keeps_clips(st: Store) -> None:
    rid, mid = seeded(st)
    clip = st.add_clip(rid, moment_id=mid)
    st.add_moments(rid, [])
    assert st.get_clip(clip.id).moment_id is None


def test_notes(st: Store) -> None:
    rid, _ = seeded(st)
    clip = st.add_clip(rid)
    st.add_note(clip.id, "  too long  ")
    st.add_note(clip.id, "great angle")
    notes = st.list_notes(clip.id)
    assert [n.body for n in notes] == ["too long", "great angle"]
    assert notes[0].created_at.tzinfo is not None
    with pytest.raises(ValueError):
        st.add_note(clip.id, "   ")
    assert st.list_notes(9999) == []


def test_next_clip_and_posting(st: Store) -> None:
    rid, _ = seeded(st)
    lo = st.add_clip(rid, rank_score=0.2)
    hi = st.add_clip(rid, rank_score=0.8)
    st.add_clip(rid, rank_score=0.99)  # not approved
    assert st.next_clip_to_post() is None
    assert st.last_post_time() is None
    st.approve(lo.id)
    st.approve(hi.id)
    nxt = st.next_clip_to_post()
    assert nxt is not None and nxt.id == hi.id

    failed = st.record_post(hi.id, posted_at=T0, error="boom", slot="morning")
    assert failed.status == "failed" and failed.error == "boom"
    assert st.get_clip(hi.id).status == "approved"  # retryable
    assert st.last_post_time() is None
    nxt = st.next_clip_to_post()
    assert nxt is not None and nxt.id == hi.id

    post = st.record_post(
        hi.id, posted_at=T0 + timedelta(hours=1), ig_media_id="123", permalink="http://x",
        slot="lunch", is_trial=True,
    )  # fmt: skip
    assert post.is_trial and post.slot == "lunch" and post.status == "posted"
    assert st.get_clip(hi.id).status == "posted"
    assert st.last_post_time() == T0 + timedelta(hours=1)
    nxt = st.next_clip_to_post()
    assert nxt is not None and nxt.id == lo.id
    assert [p.status for p in st.list_posts(hi.id)] == ["failed", "posted"]
    assert len(st.list_posts()) == 2


def test_metrics_and_posts_needing_metrics(st: Store) -> None:
    rid, _ = seeded(st)
    clip = st.add_clip(rid)
    st.approve(clip.id)
    post = st.record_post(clip.id, posted_at=T0, ig_media_id="1")
    bad = st.add_clip(rid)
    st.record_post(bad.id, posted_at=T0 - timedelta(days=30), error="x")  # failed: ignored

    assert st.posts_needing_metrics(T0 + timedelta(hours=5)) == []
    assert [b for _, b in st.posts_needing_metrics(T0 + timedelta(days=1))] == ["1d"]
    assert [b for _, b in st.posts_needing_metrics(T0 + timedelta(days=8))] == ["7d"]  # 1d stale

    st.record_metrics(
        Metrics(post.id, "1d", T0 + timedelta(days=1), views=100, reach=80, raw={"a": 1}, saves=3)
    )
    assert [b for _, b in st.posts_needing_metrics(T0 + timedelta(days=8))] == ["7d"]
    st.record_metrics(Metrics(post.id, "1d", T0 + timedelta(days=1, hours=1), views=120))  # upsert
    got = st.get_metrics(post.id)
    assert len(got) == 1 and got[0].views == 120 and got[0].saves is None
    st.record_metrics(Metrics(post.id, "7d", T0 + timedelta(days=7), views=900, raw={"b": 2}))
    assert [m.age_bucket for m in st.get_metrics(post.id)] == ["1d", "7d"]
    assert st.get_metrics(post.id)[1].raw == {"b": 2}
    assert st.posts_needing_metrics(T0 + timedelta(days=30)) == []
    with pytest.raises(ValueError):
        st.record_metrics(Metrics(post.id, "3d", T0))


def test_weights(st: Store) -> None:
    assert st.current_weights() is None
    w1 = st.save_weights({"climb": 1.0}, "initial")
    w2 = st.save_weights({"climb": 1.2, "descent": 0.8}, "retune week 1")
    assert w2.version == w1.version + 1
    cur = st.current_weights()
    assert cur is not None and cur.weights == {"climb": 1.2, "descent": 0.8}
    assert cur.reason == "retune week 1"
    assert [w.reason for w in st.weights_history()] == ["initial", "retune week 1"]


def test_transaction_rolls_back(st: Store) -> None:
    st.add_ride(Ride(id="r", folder="f"))
    st.add_moments("r", [moment("stop", 5)])
    bad = Moment("climb", T0, T0, 0, 1, 0.5, tags={})
    object.__setattr__(bad, "score", None)  # violates NOT NULL mid-batch
    with pytest.raises(sqlite3.IntegrityError):
        st.add_moments("r", [moment(), bad])
    assert [m.kind for m in st.list_moments("r")] == ["stop"]  # original batch survived


def test_move_rank(st: Store) -> None:
    rid, _ = seeded(st)
    ids = [st.add_clip(rid, rank_score=s, status="queued").id for s in (0.9, 0.5, 0.1)]
    other = st.add_clip(rid, rank_score=0.7, status="approved")
    assert st.move_rank(ids[2], "up")
    assert [c.id for c in st.list_clips("queued")] == [ids[0], ids[2], ids[1]]
    assert st.move_rank(ids[0], "down")
    assert [c.id for c in st.list_clips("queued")] == [ids[2], ids[0], ids[1]]
    assert not st.move_rank(ids[2], "up")
    assert not st.move_rank(ids[1], "down")
    assert not st.move_rank(other.id, "up")  # only peers with the same status count
    with pytest.raises(ValueError):
        st.move_rank(ids[0], "left")


def test_move_rank_ties_and_near_ties(st: Store) -> None:
    rid, _ = seeded(st)
    a, b, c = (st.add_clip(rid, rank_score=0.5, status="queued").id for _ in range(3))
    assert [x.id for x in st.list_clips("queued")] == [a, b, c]
    assert st.move_rank(c, "up")
    assert [x.id for x in st.list_clips("queued")] == [a, c, b]  # one place, not two
    assert st.move_rank(a, "down")
    assert [x.id for x in st.list_clips("queued")] == [c, a, b]
    assert st.move_rank(b, "up")
    assert [x.id for x in st.list_clips("queued")] == [c, b, a]

    d, e, f = (st.add_clip(rid, rank_score=0.7 - i * 1e-9, status="approved").id for i in range(3))
    assert st.move_rank(f, "up")
    assert [x.id for x in st.list_clips("approved")] == [d, f, e]
    assert st.move_rank(d, "down")
    assert [x.id for x in st.list_clips("approved")] == [f, d, e]


def test_move_rank_mixed_statuses(st: Store) -> None:
    rid, _ = seeded(st)
    r1 = st.add_clip(rid, rank_score=0.9, status="rendered").id
    q1 = st.add_clip(rid, rank_score=0.8, status="queued").id
    r2 = st.add_clip(rid, rank_score=0.7, status="rendered").id
    ap = st.add_clip(rid, rank_score=0.75, status="approved").id
    view = ("rendered", "queued")

    def visible() -> list[int]:
        return [x.id for x in st.list_clips() if x.status in view]

    assert visible() == [r1, q1, r2]
    assert st.move_rank(r2, "up", view)
    assert visible() == [r1, r2, q1]  # one visible row, despite the approved clip between
    assert st.move_rank(r1, "down", view)
    assert visible() == [r2, r1, q1]
    assert not st.move_rank(q1, "down", view)
    with pytest.raises(ValueError):
        st.move_rank(ap, "up", view)  # not part of that view


def test_failed_posts_hit_cap(tmp_path: Path) -> None:
    st = open_store(tmp_path / "c.db", max_post_attempts=2)
    rid, _ = seeded(st)
    a = st.add_clip(rid, rank_score=0.9)
    b = st.add_clip(rid, rank_score=0.1)
    st.approve(a.id)
    st.approve(b.id)
    st.record_post(a.id, posted_at=T0, error="x")
    nxt = st.next_clip_to_post()
    assert nxt is not None and nxt.id == a.id and st.get_clip(a.id).status == "approved"
    st.record_post(a.id, posted_at=T0, error="")  # empty string is still an error
    assert st.get_clip(a.id).status == "failed"
    nxt = st.next_clip_to_post()
    assert nxt is not None and nxt.id == b.id  # queue not blocked
    assert open_store(tmp_path / "d.db").max_post_attempts == 3


def test_missing_clip_raises(st: Store) -> None:
    with pytest.raises(KeyError):
        st.add_note(999, "x")
    with pytest.raises(KeyError):
        st.record_post(999, posted_at=T0)


def test_clear_caption(st: Store) -> None:
    rid, _ = seeded(st)
    c = st.add_clip(rid, caption_draft="d")
    st.edit_caption(c.id, "mine")
    st.edit_caption(c.id, "")
    got = st.get_clip(c.id)
    assert got.caption_final is None and got.caption == "d"


def test_metrics_window_and_naive(st: Store) -> None:
    rid, _ = seeded(st)
    clip = st.add_clip(rid)
    st.record_post(clip.id, posted_at=T0)
    assert [b for _, b in st.posts_needing_metrics(T0 + timedelta(days=3))] == ["1d"]
    assert st.posts_needing_metrics(T0 + timedelta(days=3, hours=1)) == []  # 1d stale
    assert [b for _, b in st.posts_needing_metrics(T0 + timedelta(days=8))] == ["7d"]
    assert st.posts_needing_metrics(T0 + timedelta(days=11)) == []
    with pytest.raises(ValueError, match="naive"):
        st.posts_needing_metrics(datetime(2026, 11, 1))


def test_publish_intents(st: Store) -> None:
    rid, _ = seeded(st)
    clip = st.add_clip(rid, caption_draft="cap")
    assert st.pending_publishes() == []
    it = st.begin_publish(clip.id, "C1", "cap", started_at=T0, slot="lunch", is_trial=True)
    [got] = st.pending_publishes()
    assert got == it
    assert (got.container_id, got.caption, got.slot, got.is_trial, got.started_at) == (
        "C1", "cap", "lunch", True, T0,
    )  # fmt: skip
    st.resolve_publish(it.id)
    assert st.pending_publishes() == []
    with pytest.raises(KeyError):
        st.begin_publish(999, "C2", "x", started_at=T0)
