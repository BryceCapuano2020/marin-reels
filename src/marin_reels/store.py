"""SQLite store: the system of record for rides, moments, clips, posts and metrics.

Stdlib ``sqlite3`` only. All timestamps are UTC ISO-8601 strings in the database and
timezone-aware ``datetime`` objects in the API. JSON columns hold plain dicts.

Ranking: ``clips.rank_score`` is written by the scoring/learning stages; ``rank_adjust`` is
the manual nudge from the review page (so automatic re-ranking never erases it). The
effective rank is ``rank_score + rank_adjust`` (:attr:`Clip.rank`).

Migrations: ``MIGRATIONS[i]`` upgrades schema version ``i`` to ``i + 1``; append new ones,
never edit old ones. Statements are separated by ``;\\n``.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from marin_reels.moments import Moment

CLIP_STATUSES = ("rendered", "queued", "approved", "rejected", "posted", "failed")
AGE_BUCKETS: dict[str, timedelta] = {"1d": timedelta(days=1), "7d": timedelta(days=7)}

_V1 = """
CREATE TABLE rides (
    id TEXT PRIMARY KEY,
    folder TEXT NOT NULL,
    fit_path TEXT,
    video_path TEXT,
    start_utc TEXT,
    summary_json TEXT NOT NULL DEFAULT '{}',
    sync_offset_s REAL,
    sync_confidence REAL,
    status TEXT NOT NULL DEFAULT 'new',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE moments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ride_id TEXT NOT NULL REFERENCES rides(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    start_utc TEXT NOT NULL,
    end_utc TEXT NOT NULL,
    start_elapsed_s REAL NOT NULL,
    end_elapsed_s REAL NOT NULL,
    score REAL NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '{}',
    spot TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX moments_ride ON moments(ride_id);
CREATE TABLE clips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ride_id TEXT NOT NULL REFERENCES rides(id) ON DELETE CASCADE,
    moment_id INTEGER REFERENCES moments(id) ON DELETE SET NULL,
    render_path TEXT,
    thumbnail_path TEXT,
    duration_s REAL,
    features_json TEXT NOT NULL DEFAULT '{}',
    rank_score REAL NOT NULL DEFAULT 0,
    rank_adjust REAL NOT NULL DEFAULT 0,
    caption_draft TEXT NOT NULL DEFAULT '',
    caption_final TEXT,
    status TEXT NOT NULL DEFAULT 'rendered'
        CHECK (status IN ('rendered','queued','approved','rejected','posted','failed')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX clips_status ON clips(status);
CREATE TABLE notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id INTEGER NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX notes_clip ON notes(clip_id);
CREATE TABLE posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id INTEGER NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    ig_media_id TEXT,
    permalink TEXT,
    posted_at TEXT NOT NULL,
    slot TEXT,
    is_trial INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'posted' CHECK (status IN ('posted','failed')),
    error TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX posts_clip ON posts(clip_id);
CREATE TABLE metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    captured_at TEXT NOT NULL,
    age_bucket TEXT NOT NULL CHECK (age_bucket IN ('1d','7d')),
    views INTEGER, reach INTEGER, avg_watch_time_s REAL, completion_rate REAL,
    likes INTEGER, comments INTEGER, shares INTEGER, saves INTEGER, follows INTEGER,
    raw_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE (post_id, age_bucket)
);
CREATE TABLE ranking_weights (
    version INTEGER PRIMARY KEY AUTOINCREMENT,
    weights_json TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
)
"""

_V2 = """
CREATE TABLE publish_intents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id INTEGER NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    container_id TEXT NOT NULL,
    caption TEXT NOT NULL,
    slot TEXT,
    is_trial INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL
)
"""

MIGRATIONS: list[str] = [_V1, _V2]
RANK_EPS = 1e-6  # smallest rank gap move_rank leaves between neighbours
DEFAULT_MAX_POST_ATTEMPTS = 3
# How long after posting a bucket may still be captured; later it is skipped.
BUCKET_WINDOWS: dict[str, timedelta] = {"1d": timedelta(days=3), "7d": timedelta(days=10)}


def utcnow() -> datetime:
    return datetime.now(UTC)


def _ts(dt: datetime) -> str:
    if dt.tzinfo is None:
        raise ValueError("naive datetime; use UTC-aware datetimes")
    return dt.astimezone(UTC).isoformat()


def _dt(s: str | None) -> datetime | None:
    return None if s is None else datetime.fromisoformat(s)


def _req_dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def _j(v: Mapping[str, Any]) -> str:
    return json.dumps(v, sort_keys=True)


@dataclass(frozen=True)
class Ride:
    id: str
    folder: str
    fit_path: str | None = None
    video_path: str | None = None
    start_utc: datetime | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    sync_offset_s: float | None = None
    sync_confidence: float | None = None
    status: str = "new"
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True)
class MomentRow:
    id: int
    ride_id: str
    kind: str
    start: datetime
    end: datetime
    start_elapsed_s: float
    end_elapsed_s: float
    score: float
    tags: dict[str, Any]
    spot: str | None


@dataclass(frozen=True)
class Clip:
    id: int
    ride_id: str
    moment_id: int | None
    render_path: str | None
    thumbnail_path: str | None
    duration_s: float | None
    features: dict[str, Any]
    rank_score: float
    rank_adjust: float
    caption_draft: str
    caption_final: str | None
    status: str
    created_at: datetime
    updated_at: datetime

    @property
    def rank(self) -> float:
        return self.rank_score + self.rank_adjust

    @property
    def caption(self) -> str:
        """Caption to publish: the edited one if any, else the AI draft."""
        return self.caption_final if self.caption_final is not None else self.caption_draft


@dataclass(frozen=True)
class QueueItem:
    """A clip joined with its moment (may be missing) for list views."""

    clip: Clip
    kind: str | None
    tags: dict[str, Any]
    spot: str | None


@dataclass(frozen=True)
class Note:
    id: int
    clip_id: int
    body: str
    created_at: datetime


@dataclass(frozen=True)
class Post:
    id: int
    clip_id: int
    ig_media_id: str | None
    permalink: str | None
    posted_at: datetime
    slot: str | None
    is_trial: bool
    status: str
    error: str | None


@dataclass(frozen=True)
class PublishIntent:
    """A media_publish call that was (or may have been) sent but whose outcome is unrecorded."""

    id: int
    clip_id: int
    container_id: str
    caption: str
    slot: str | None
    is_trial: bool
    started_at: datetime


@dataclass(frozen=True)
class Metrics:
    post_id: int
    age_bucket: str
    captured_at: datetime
    views: int | None = None
    reach: int | None = None
    avg_watch_time_s: float | None = None
    completion_rate: float | None = None
    likes: int | None = None
    comments: int | None = None
    shares: int | None = None
    saves: int | None = None
    follows: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Weights:
    version: int
    weights: dict[str, float]
    reason: str
    created_at: datetime


def _clip(r: sqlite3.Row) -> Clip:
    return Clip(
        id=r["id"],
        ride_id=r["ride_id"],
        moment_id=r["moment_id"],
        render_path=r["render_path"],
        thumbnail_path=r["thumbnail_path"],
        duration_s=r["duration_s"],
        features=json.loads(r["features_json"]),
        rank_score=r["rank_score"],
        rank_adjust=r["rank_adjust"],
        caption_draft=r["caption_draft"],
        caption_final=r["caption_final"],
        status=r["status"],
        created_at=_req_dt(r["created_at"]),
        updated_at=_req_dt(r["updated_at"]),
    )


def _post(r: sqlite3.Row) -> Post:
    return Post(
        id=r["id"],
        clip_id=r["clip_id"],
        ig_media_id=r["ig_media_id"],
        permalink=r["permalink"],
        posted_at=_req_dt(r["posted_at"]),
        slot=r["slot"],
        is_trial=bool(r["is_trial"]),
        status=r["status"],
        error=r["error"],
    )


class Store:
    def __init__(
        self, conn: sqlite3.Connection, max_post_attempts: int = DEFAULT_MAX_POST_ATTEMPTS
    ) -> None:
        self._conn = conn
        self.max_post_attempts = max_post_attempts

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    @property
    def schema_version(self) -> int:
        row = self._conn.execute("SELECT version FROM schema_version").fetchone()
        return int(row[0])

    # --- rides -------------------------------------------------------------------------

    def add_ride(self, ride: Ride) -> Ride:
        """Insert or update a ride (keyed by id); returns the stored row."""
        now = _ts(utcnow())
        with self._tx() as c:
            c.execute(
                """INSERT INTO rides (id, folder, fit_path, video_path, start_utc, summary_json,
                       sync_offset_s, sync_confidence, status, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET folder=excluded.folder,
                       fit_path=excluded.fit_path, video_path=excluded.video_path,
                       start_utc=excluded.start_utc, summary_json=excluded.summary_json,
                       sync_offset_s=excluded.sync_offset_s,
                       sync_confidence=excluded.sync_confidence, status=excluded.status,
                       updated_at=excluded.updated_at""",
                (
                    ride.id,
                    ride.folder,
                    ride.fit_path,
                    ride.video_path,
                    None if ride.start_utc is None else _ts(ride.start_utc),
                    _j(ride.summary),
                    ride.sync_offset_s,
                    ride.sync_confidence,
                    ride.status,
                    now,
                    now,
                ),
            )
        return self.get_ride(ride.id)

    def get_ride(self, ride_id: str) -> Ride:
        r = self._conn.execute("SELECT * FROM rides WHERE id=?", (ride_id,)).fetchone()
        if r is None:
            raise KeyError(f"no ride {ride_id!r}")
        return self._ride(r)

    def list_rides(self) -> list[Ride]:
        rows = self._conn.execute("SELECT * FROM rides ORDER BY start_utc DESC, id").fetchall()
        return [self._ride(r) for r in rows]

    def set_ride_status(self, ride_id: str, status: str) -> None:
        self._update("rides", ride_id, {"status": status})

    def set_ride_sync(self, ride_id: str, offset_s: float, confidence: float) -> None:
        self._update("rides", ride_id, {"sync_offset_s": offset_s, "sync_confidence": confidence})

    @staticmethod
    def _ride(r: sqlite3.Row) -> Ride:
        return Ride(
            id=r["id"],
            folder=r["folder"],
            fit_path=r["fit_path"],
            video_path=r["video_path"],
            start_utc=_dt(r["start_utc"]),
            summary=json.loads(r["summary_json"]),
            sync_offset_s=r["sync_offset_s"],
            sync_confidence=r["sync_confidence"],
            status=r["status"],
            created_at=_dt(r["created_at"]),
            updated_at=_dt(r["updated_at"]),
        )

    def _update(self, table: str, row_id: str | int, values: Mapping[str, Any]) -> None:
        cols = ", ".join(f"{k}=?" for k in values)
        with self._tx() as c:
            cur = c.execute(
                f"UPDATE {table} SET {cols}, updated_at=? WHERE id=?",  # noqa: S608
                (*values.values(), _ts(utcnow()), row_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"no {table} row {row_id!r}")

    # --- moments -----------------------------------------------------------------------

    def add_moments(self, ride_id: str, moments: Sequence[Moment]) -> list[int]:
        """Replace all of the ride's moments with ``moments`` (delete and reinsert, new ids).

        Clips keep their rows but their ``moment_id`` becomes null, so re-detecting moments
        after clips exist orphans them; fine for now.
        """
        now = _ts(utcnow())
        ids: list[int] = []
        with self._tx() as c:
            c.execute("DELETE FROM moments WHERE ride_id=?", (ride_id,))
            for m in moments:
                cur = c.execute(
                    """INSERT INTO moments (ride_id, kind, start_utc, end_utc, start_elapsed_s,
                           end_elapsed_s, score, tags_json, spot, created_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        ride_id,
                        m.kind,
                        _ts(m.start),
                        _ts(m.end),
                        m.start_elapsed_s,
                        m.end_elapsed_s,
                        m.score,
                        _j(m.tags),
                        m.spot,
                        now,
                    ),
                )
                assert cur.lastrowid is not None
                ids.append(cur.lastrowid)
        return ids

    def list_moments(self, ride_id: str) -> list[MomentRow]:
        rows = self._conn.execute(
            "SELECT * FROM moments WHERE ride_id=? ORDER BY start_utc, id", (ride_id,)
        ).fetchall()
        return [self._moment(r) for r in rows]

    def get_moment(self, moment_id: int) -> MomentRow:
        r = self._conn.execute("SELECT * FROM moments WHERE id=?", (moment_id,)).fetchone()
        if r is None:
            raise KeyError(f"no moment {moment_id}")
        return self._moment(r)

    @staticmethod
    def _moment(r: sqlite3.Row) -> MomentRow:
        return MomentRow(
            id=r["id"],
            ride_id=r["ride_id"],
            kind=r["kind"],
            start=_req_dt(r["start_utc"]),
            end=_req_dt(r["end_utc"]),
            start_elapsed_s=r["start_elapsed_s"],
            end_elapsed_s=r["end_elapsed_s"],
            score=r["score"],
            tags=json.loads(r["tags_json"]),
            spot=r["spot"],
        )

    # --- clips -------------------------------------------------------------------------

    def add_clip(
        self,
        ride_id: str,
        *,
        moment_id: int | None = None,
        render_path: str | None = None,
        thumbnail_path: str | None = None,
        duration_s: float | None = None,
        features: Mapping[str, Any] | None = None,
        rank_score: float = 0.0,
        caption_draft: str = "",
        status: str = "rendered",
    ) -> Clip:
        _check_status(status)
        now = _ts(utcnow())
        with self._tx() as c:
            cur = c.execute(
                """INSERT INTO clips (ride_id, moment_id, render_path, thumbnail_path, duration_s,
                       features_json, rank_score, caption_draft, status, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    ride_id,
                    moment_id,
                    render_path,
                    thumbnail_path,
                    duration_s,
                    _j(features or {}),
                    rank_score,
                    caption_draft,
                    status,
                    now,
                    now,
                ),
            )
            assert cur.lastrowid is not None
            clip_id = cur.lastrowid
        return self.get_clip(clip_id)

    def get_clip(self, clip_id: int) -> Clip:
        r = self._conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        if r is None:
            raise KeyError(f"no clip {clip_id}")
        return _clip(r)

    def list_clips(self, status: str | None = None, ride_id: str | None = None) -> list[Clip]:
        sql, args = "SELECT * FROM clips WHERE 1=1", []
        if status is not None:
            _check_status(status)
            sql += " AND status=?"
            args.append(status)
        if ride_id is not None:
            sql += " AND ride_id=?"
            args.append(ride_id)
        sql += " ORDER BY rank_score + rank_adjust DESC, id"
        return [_clip(r) for r in self._conn.execute(sql, args).fetchall()]

    def list_queue(self, status: str | None = None) -> list[QueueItem]:
        """Clips (best rank first) joined with their moment, optionally for one status."""
        sql = """SELECT c.*, m.kind AS m_kind, m.tags_json AS m_tags, m.spot AS m_spot
                 FROM clips c LEFT JOIN moments m ON m.id = c.moment_id"""
        args: list[Any] = []
        if status is not None:
            _check_status(status)
            sql += " WHERE c.status=?"
            args.append(status)
        sql += " ORDER BY c.rank_score + c.rank_adjust DESC, c.id"
        return [
            QueueItem(
                clip=_clip(r),
                kind=r["m_kind"],
                tags=json.loads(r["m_tags"]) if r["m_tags"] else {},
                spot=r["m_spot"],
            )
            for r in self._conn.execute(sql, args).fetchall()
        ]

    def get_queue_item(self, clip_id: int) -> QueueItem:
        for item in self.list_queue():
            if item.clip.id == clip_id:
                return item
        raise KeyError(f"no clip {clip_id}")

    def status_counts(self) -> dict[str, int]:
        rows = self._conn.execute("SELECT status, COUNT(*) FROM clips GROUP BY status").fetchall()
        counts = dict.fromkeys(CLIP_STATUSES, 0)
        counts.update({r[0]: r[1] for r in rows})
        return counts

    def set_clip_status(self, clip_id: int, status: str) -> None:
        _check_status(status)
        self._update("clips", clip_id, {"status": status})

    def approve(self, clip_id: int) -> None:
        self.set_clip_status(clip_id, "approved")

    def reject(self, clip_id: int) -> None:
        self.set_clip_status(clip_id, "rejected")

    def edit_caption(self, clip_id: int, caption: str | None) -> None:
        """Set the final caption; ``None`` (or empty) clears it so the AI draft is used."""
        caption = caption or None
        self._update("clips", clip_id, {"caption_final": caption})

    def set_rank_score(self, clip_id: int, rank_score: float) -> None:
        self._update("clips", clip_id, {"rank_score": rank_score})

    def adjust_rank(self, clip_id: int, delta: float) -> None:
        with self._tx() as c:
            cur = c.execute(
                "UPDATE clips SET rank_adjust = rank_adjust + ?, updated_at=? WHERE id=?",
                (delta, _ts(utcnow()), clip_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"no clip {clip_id}")

    def move_rank(
        self, clip_id: int, direction: str, statuses: Sequence[str] | None = None
    ) -> bool:
        """Move a clip exactly one place up or down among clips with a status in ``statuses``
        (default: the clip's own status), i.e. the rows visible together in a list.

        The clip and its neighbour swap places; effective ranks are then nudged just enough
        to keep the order strict, so ties and near-ties still move one row. Returns False when
        the clip is already at that end.
        """
        if direction not in ("up", "down"):
            raise ValueError("direction must be 'up' or 'down'")
        clip = self.get_clip(clip_id)
        wanted = tuple(statuses) if statuses is not None else (clip.status,)
        peers = [c for c in self.list_clips() if c.status in wanted]  # best rank first
        i = next((n for n, c in enumerate(peers) if c.id == clip_id), None)
        if i is None:
            raise ValueError("clip is not in the given statuses")
        j = i - 1 if direction == "up" else i + 1
        if j < 0 or j >= len(peers):
            return False
        order = list(peers)
        order[i], order[j] = order[j], order[i]
        new = [c.rank for c in peers]  # descending slot values, kept in place
        for n in range(1, len(new)):
            new[n] = min(new[n], new[n - 1] - RANK_EPS)
        with self._tx() as c:
            for moved, value in zip(order, new, strict=True):
                if abs(value - moved.rank) > 1e-12:
                    c.execute(
                        "UPDATE clips SET rank_adjust = rank_adjust + ?, updated_at=? WHERE id=?",
                        (value - moved.rank, _ts(utcnow()), moved.id),
                    )
        return True

    def update_clip_features(self, clip_id: int, features: Mapping[str, Any]) -> None:
        """Merge ``features`` into the clip's feature dict."""
        merged = {**self.get_clip(clip_id).features, **features}
        self._update("clips", clip_id, {"features_json": _j(merged)})

    # --- notes -------------------------------------------------------------------------

    def add_note(self, clip_id: int, body: str) -> Note:
        body = body.strip()
        if not body:
            raise ValueError("empty note")
        self.get_clip(clip_id)  # KeyError if missing
        now = _ts(utcnow())
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO notes (clip_id, body, created_at) VALUES (?,?,?)",
                (clip_id, body, now),
            )
            assert cur.lastrowid is not None
            note_id = cur.lastrowid
        return Note(note_id, clip_id, body, _req_dt(now))

    def list_notes(self, clip_id: int) -> list[Note]:
        rows = self._conn.execute(
            "SELECT * FROM notes WHERE clip_id=? ORDER BY created_at, id", (clip_id,)
        ).fetchall()
        return [Note(r["id"], r["clip_id"], r["body"], _req_dt(r["created_at"])) for r in rows]

    # --- posting -----------------------------------------------------------------------

    def next_clip_to_post(self) -> Clip | None:
        """Highest-ranked approved clip that has not been posted.

        Clips that failed too many times are set to ``failed`` by :meth:`record_post`, so they
        drop out of the queue until re-approved by hand.
        """
        r = self._conn.execute(
            """SELECT * FROM clips WHERE status='approved'
                 AND id NOT IN (SELECT clip_id FROM posts WHERE status='posted')
               ORDER BY rank_score + rank_adjust DESC, id LIMIT 1"""
        ).fetchone()
        return None if r is None else _clip(r)

    def record_post(
        self,
        clip_id: int,
        *,
        posted_at: datetime,
        ig_media_id: str | None = None,
        permalink: str | None = None,
        slot: str | None = None,
        is_trial: bool = False,
        error: str | None = None,
    ) -> Post:
        """Record a publish attempt. ``error`` not None means failed: the clip stays approved
        for a retry until it has ``max_post_attempts`` failed posts, then becomes ``failed``;
        otherwise the clip becomes ``posted``."""
        self.get_clip(clip_id)  # KeyError if missing
        status = "failed" if error is not None else "posted"
        now = _ts(utcnow())
        with self._tx() as c:
            cur = c.execute(
                """INSERT INTO posts (clip_id, ig_media_id, permalink, posted_at, slot, is_trial,
                       status, error, created_at) VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    clip_id,
                    ig_media_id,
                    permalink,
                    _ts(posted_at),
                    slot,
                    int(is_trial),
                    status,
                    error,
                    now,
                ),
            )
            assert cur.lastrowid is not None
            post_id = cur.lastrowid
            if status == "posted":
                c.execute(
                    "UPDATE clips SET status='posted', updated_at=? WHERE id=?", (now, clip_id)
                )
            else:
                n_failed = c.execute(
                    "SELECT COUNT(*) FROM posts WHERE clip_id=? AND status='failed'", (clip_id,)
                ).fetchone()[0]
                if n_failed >= self.max_post_attempts:
                    c.execute(
                        "UPDATE clips SET status='failed', updated_at=? WHERE id=?", (now, clip_id)
                    )
        return self.get_post(post_id)

    def get_post(self, post_id: int) -> Post:
        r = self._conn.execute("SELECT * FROM posts WHERE id=?", (post_id,)).fetchone()
        if r is None:
            raise KeyError(f"no post {post_id}")
        return _post(r)

    def list_posts(self, clip_id: int | None = None) -> list[Post]:
        if clip_id is None:
            rows = self._conn.execute("SELECT * FROM posts ORDER BY posted_at, id").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM posts WHERE clip_id=? ORDER BY posted_at, id", (clip_id,)
            ).fetchall()
        return [_post(r) for r in rows]

    def last_post_time(self) -> datetime | None:
        r = self._conn.execute("SELECT MAX(posted_at) FROM posts WHERE status='posted'").fetchone()
        return _dt(r[0])

    # --- publish intents (crash/timeout safety around media_publish) ---------------------

    def begin_publish(
        self,
        clip_id: int,
        container_id: str,
        caption: str,
        *,
        started_at: datetime,
        slot: str | None = None,
        is_trial: bool = False,
    ) -> PublishIntent:
        """Persist that ``container_id`` is about to be published, *before* media_publish, so a
        later run can reconcile it instead of creating (and posting) a second container."""
        self.get_clip(clip_id)
        with self._tx() as c:
            cur = c.execute(
                """INSERT INTO publish_intents (clip_id, container_id, caption, slot, is_trial,
                       started_at) VALUES (?,?,?,?,?,?)""",
                (clip_id, container_id, caption, slot, int(is_trial), _ts(started_at)),
            )
            assert cur.lastrowid is not None
            intent_id = cur.lastrowid
        return PublishIntent(intent_id, clip_id, container_id, caption, slot, is_trial, started_at)

    def pending_publishes(self) -> list[PublishIntent]:
        rows = self._conn.execute("SELECT * FROM publish_intents ORDER BY id").fetchall()
        return [
            PublishIntent(
                r["id"],
                r["clip_id"],
                r["container_id"],
                r["caption"],
                r["slot"],
                bool(r["is_trial"]),
                _req_dt(r["started_at"]),
            )
            for r in rows
        ]

    def resolve_publish(self, intent_id: int) -> None:
        with self._tx() as c:
            c.execute("DELETE FROM publish_intents WHERE id=?", (intent_id,))

    # --- metrics -----------------------------------------------------------------------

    def record_metrics(self, m: Metrics) -> None:
        """Insert or replace the metrics for (post, age bucket)."""
        if m.age_bucket not in AGE_BUCKETS:
            raise ValueError(f"unknown age bucket {m.age_bucket!r}")
        with self._tx() as c:
            c.execute(
                """INSERT INTO metrics (post_id, captured_at, age_bucket, views, reach,
                       avg_watch_time_s, completion_rate, likes, comments, shares, saves,
                       follows, raw_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(post_id, age_bucket) DO UPDATE SET
                       captured_at=excluded.captured_at, views=excluded.views,
                       reach=excluded.reach, avg_watch_time_s=excluded.avg_watch_time_s,
                       completion_rate=excluded.completion_rate, likes=excluded.likes,
                       comments=excluded.comments, shares=excluded.shares,
                       saves=excluded.saves, follows=excluded.follows,
                       raw_json=excluded.raw_json""",
                (
                    m.post_id,
                    _ts(m.captured_at),
                    m.age_bucket,
                    m.views,
                    m.reach,
                    m.avg_watch_time_s,
                    m.completion_rate,
                    m.likes,
                    m.comments,
                    m.shares,
                    m.saves,
                    m.follows,
                    _j(m.raw),
                ),
            )

    def get_metrics(self, post_id: int) -> list[Metrics]:
        rows = self._conn.execute(
            "SELECT * FROM metrics WHERE post_id=? ORDER BY age_bucket", (post_id,)
        ).fetchall()
        return [
            Metrics(
                post_id=r["post_id"],
                age_bucket=r["age_bucket"],
                captured_at=_req_dt(r["captured_at"]),
                views=r["views"],
                reach=r["reach"],
                avg_watch_time_s=r["avg_watch_time_s"],
                completion_rate=r["completion_rate"],
                likes=r["likes"],
                comments=r["comments"],
                shares=r["shares"],
                saves=r["saves"],
                follows=r["follows"],
                raw=json.loads(r["raw_json"]),
            )
            for r in rows
        ]

    def posts_needing_metrics(self, now: datetime) -> list[tuple[Post, str]]:
        """(post, bucket) pairs that are old enough for a bucket but have no metrics for it.

        A bucket is only offered while still fresh (``BUCKET_WINDOWS``: the 1d bucket until the
        post is 3 days old, 7d until 10 days); stale ones are skipped rather than recorded
        with the wrong age.
        """
        _ts(now)  # reject naive datetimes
        out: list[tuple[Post, str]] = []
        for post in self.list_posts():
            if post.status != "posted":
                continue
            have = {m.age_bucket for m in self.get_metrics(post.id)}
            age = now - post.posted_at
            for bucket, min_age in AGE_BUCKETS.items():
                if bucket not in have and min_age <= age <= BUCKET_WINDOWS[bucket]:
                    out.append((post, bucket))
        return out

    # --- ranking weights ---------------------------------------------------------------

    def save_weights(self, weights: Mapping[str, float], reason: str = "") -> Weights:
        now = _ts(utcnow())
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO ranking_weights (weights_json, reason, created_at) VALUES (?,?,?)",
                (_j(weights), reason, now),
            )
            assert cur.lastrowid is not None
            version = cur.lastrowid
        return Weights(version, dict(weights), reason, _req_dt(now))

    def current_weights(self) -> Weights | None:
        r = self._conn.execute(
            "SELECT * FROM ranking_weights ORDER BY version DESC LIMIT 1"
        ).fetchone()
        return None if r is None else self._weights(r)

    def weights_history(self) -> list[Weights]:
        rows = self._conn.execute("SELECT * FROM ranking_weights ORDER BY version").fetchall()
        return [self._weights(r) for r in rows]

    @staticmethod
    def _weights(r: sqlite3.Row) -> Weights:
        return Weights(
            r["version"], json.loads(r["weights_json"]), r["reason"], _req_dt(r["created_at"])
        )


def _check_status(status: str) -> None:
    if status not in CLIP_STATUSES:
        raise ValueError(f"unknown clip status {status!r}")


def _migrate(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
    row = conn.execute("SELECT version FROM schema_version").fetchone()
    if row is None:
        conn.execute("INSERT INTO schema_version VALUES (0)")
        current = 0
    else:
        current = int(row[0])
    if current > len(MIGRATIONS):
        raise RuntimeError(
            f"database schema v{current} is newer than this code (v{len(MIGRATIONS)})"
        )
    for version in range(current, len(MIGRATIONS)):
        conn.execute("BEGIN IMMEDIATE")
        try:
            for stmt in MIGRATIONS[version].split(";\n"):
                if stmt.strip():
                    conn.execute(stmt)
            conn.execute("UPDATE schema_version SET version=?", (version + 1,))
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")


def open_store(path: Path | str, max_post_attempts: int = DEFAULT_MAX_POST_ATTEMPTS) -> Store:
    """Open (creating directories and schema as needed) the SQLite store at ``path``.

    ``max_post_attempts``: failed publish attempts after which a clip is marked ``failed``.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(p, isolation_level=None, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    _migrate(conn)
    return Store(conn, max_post_attempts)
