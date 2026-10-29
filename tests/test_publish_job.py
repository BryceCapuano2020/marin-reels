import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from marin_reels.publish.config import JobConfig
from marin_reels.publish.instagram import (
    ApiError,
    Insights,
    PublishedReel,
    Quota,
    TrialParams,
)
from marin_reels.publish.job import (
    choose_slot,
    pull_metrics,
    run_daily,
    slot_for_time,
    slot_mean_views,
)
from marin_reels.store import Metrics, Ride, Store, open_store

LA = ZoneInfo("America/Los_Angeles")
CFG = JobConfig()


def at(day: int, hour: int, minute: int = 0) -> datetime:
    """Local (Pacific) time in November 2026."""
    return datetime(2026, 11, day, hour, minute, tzinfo=LA)


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple[Path, str, bool, TrialParams | None]] = []
        self.fail: Exception | None = None
        self.quota_used = 0
        self.insight_values: dict[str, float] = {
            "views": 1000,
            "reach": 800,
            "saved": 5,
            "shares": 3,
            "likes": 40,
            "comments": 2,
            "ig_reels_avg_watch_time": 12000,
            "follows": 1,
        }
        self.insight_fail: set[str] = set()

    def quota(self) -> Quota:
        return Quota(self.quota_used, 100)

    def publish_reel(
        self,
        video_path: Path,
        caption: str,
        *,
        share_to_feed: bool = True,
        thumb_offset_ms: int | None = None,
        trial: TrialParams | None = None,
    ) -> PublishedReel:
        if self.fail:
            raise self.fail
        self.calls.append((video_path, caption, share_to_feed, trial))
        n = len(self.calls)
        return PublishedReel(f"M{n}", f"C{n}", f"https://ig/{n}")

    def insights(self, media_id: str) -> Insights:
        if media_id in self.insight_fail:
            raise ApiError("boom")
        return Insights(dict(self.insight_values), {"data": [], "id": media_id})


@pytest.fixture
def st(tmp_path: Path) -> Store:
    s = open_store(tmp_path / "db.sqlite")
    s.add_ride(Ride(id="r1", folder="rides/r1"))
    return s


def approved(st: Store, rank: float = 0.5, **features: object) -> int:
    clip = st.add_clip(
        "r1",
        render_path="out/r1/c.mp4",
        duration_s=30.0,
        features=dict(features),
        rank_score=rank,
        caption_draft="draft",
    )
    st.approve(clip.id)
    return clip.id


def test_empty_queue_skips(st: Store) -> None:
    c = FakeClient()
    res = run_daily(st, c, at(2, 9), CFG)
    assert (res.action, res.reason) == ("skipped", "queue_empty")
    assert c.calls == [] and st.list_posts() == []


def test_first_post_waits_for_target_slot_then_posts(st: Store) -> None:
    approved(st)
    c = FakeClient()
    early = run_daily(st, c, at(2, 7, 30), CFG)  # before 08:00 morning slot
    assert early.reason == "waiting_for_slot" and early.eligible_at == at(2, 8)
    res = run_daily(st, c, at(2, 8, 1), CFG)
    assert res.action == "posted" and res.slot == "morning" and res.media_id == "M1"
    post = st.list_posts()[0]
    assert (post.slot, post.ig_media_id, post.permalink) == ("morning", "M1", "https://ig/1")
    assert c.calls[0][1] == "draft"


def test_caption_final_and_relative_path(st: Store, tmp_path: Path) -> None:
    cid = approved(st)
    st.edit_caption(cid, "edited")
    c = FakeClient()
    cfg = JobConfig(home=tmp_path)
    run_daily(st, c, at(2, 9), cfg)
    assert c.calls[0][0] == tmp_path / "out/r1/c.mp4" and c.calls[0][1] == "edited"


def test_guard_blocks_within_20h(st: Store) -> None:
    approved(st)
    approved(st)
    c = FakeClient()
    assert run_daily(st, c, at(2, 8, 5), CFG).action == "posted"
    res = run_daily(st, c, at(3, 3, 0), CFG)  # 19 h later
    assert (res.action, res.reason) == ("skipped", "guard")
    assert res.eligible_at == at(2, 8, 5) + timedelta(hours=20)
    assert len(c.calls) == 1
    # Same-day later invocations are blocked too.
    assert run_daily(st, c, at(2, 18), CFG).reason == "guard"


def test_rotation_and_wrap_skips_a_day(st: Store) -> None:
    for _ in range(5):
        approved(st)
    c = FakeClient()
    slots = []
    when = [at(2, 8), at(3, 12), at(4, 18)]
    for t in when:
        res = run_daily(st, c, t, CFG)
        assert res.action == "posted"
        slots.append(res.slot)
    assert slots == ["morning", "lunch", "evening"]
    # Next target is morning, but 08:00 next day is only 14 h after the evening post.
    assert run_daily(st, c, at(5, 9), CFG).reason == "guard"  # 15 h after the evening post
    nxt = run_daily(st, c, at(5, 18), CFG)
    assert nxt.reason == "waiting_for_slot" and nxt.eligible_at == at(6, 8)
    assert run_daily(st, c, at(6, 8), CFG).slot == "morning"


def test_late_wake_posts_and_records_actual_slot(st: Store) -> None:
    approved(st)
    c = FakeClient()
    # Target is morning; the Mac only wakes at 14:40.
    res = run_daily(st, c, at(2, 14, 40), CFG)
    assert res.action == "posted" and res.slot == "lunch"
    assert st.list_posts()[0].slot == "lunch"


def test_slot_for_time_boundaries() -> None:
    assert slot_for_time(CFG, at(2, 3)) == "evening"  # before the first slot
    assert slot_for_time(CFG, at(2, 8)) == "morning"
    assert slot_for_time(CFG, at(2, 11, 59)) == "morning"
    assert slot_for_time(CFG, at(2, 12)) == "lunch"
    assert slot_for_time(CFG, at(2, 23)) == "evening"


def _post_with_views(st: Store, day: int, slot: str, views: int, trial: bool = False) -> None:
    cid = approved(st)
    post = st.record_post(cid, posted_at=at(day, 12), slot=slot, ig_media_id=f"m{day}{slot}",
                          is_trial=trial)  # fmt: skip
    st.record_metrics(Metrics(post.id, "1d", at(day + 1, 13), views=views))


def test_settles_on_best_slot_after_rotation(st: Store) -> None:
    cfg = JobConfig(rotation_days=5, min_slot_samples=2)
    day = 1
    for slot_name, views in [("morning", 100), ("lunch", 900), ("evening", 400)] * 2:
        _post_with_views(st, day, slot_name, views)
        day += 1
    # A trial post in the morning slot must not count toward the means.
    _post_with_views(st, 7, "morning", 99999, trial=True)
    stats = slot_mean_views(st, cfg)
    assert stats["morning"] == (100.0, 2) and stats["lunch"] == (900.0, 2)
    slot, why = choose_slot(st, cfg, at(20, 9))
    assert (slot.name, why) == ("lunch", "best")


def test_keeps_rotating_without_enough_samples_or_before_window(st: Store) -> None:
    cfg = JobConfig(rotation_days=5, min_slot_samples=2)
    _post_with_views(st, 1, "morning", 100)
    _post_with_views(st, 2, "lunch", 900)
    slot, why = choose_slot(st, cfg, at(20, 9))  # window over, but evening has no samples
    assert why == "rotation" and slot.name == "evening"  # successor of the last post's slot

    _post_with_views(st, 3, "evening", 400)
    _post_with_views(st, 4, "evening", 400)
    _post_with_views(st, 5, "morning", 100)
    _post_with_views(st, 6, "lunch", 900)
    _, why2 = choose_slot(st, cfg, at(3, 9))  # still inside the rotation window
    assert why2 == "rotation"


def test_trial_flag_posts_as_trial(st: Store) -> None:
    approved(st, trial=True)
    c = FakeClient()
    res = run_daily(st, c, at(2, 9), JobConfig(trial_graduation="SS_PERFORMANCE"))
    assert res.is_trial and st.list_posts()[0].is_trial
    trial = c.calls[0][3]
    assert trial is not None and trial.graduation_strategy == "SS_PERFORMANCE"


def test_non_trial_has_no_trial_params(st: Store) -> None:
    approved(st)
    c = FakeClient()
    run_daily(st, c, at(2, 9), CFG)
    assert c.calls[0][3] is None and not st.list_posts()[0].is_trial


def test_failure_recorded_and_attempt_cap(tmp_path: Path) -> None:
    st = open_store(tmp_path / "db.sqlite", max_post_attempts=2)
    st.add_ride(Ride(id="r1", folder="rides/r1"))
    cid = approved(st)
    c = FakeClient()
    c.fail = ApiError("graph down")
    res = run_daily(st, c, at(2, 9), CFG)
    assert res.action == "failed"
    [p] = st.list_posts()
    assert p.status == "failed" and p.error is not None and "graph down" in p.error
    assert st.get_clip(cid).status == "approved"  # retryable
    assert st.last_post_time() is None

    # Cooldown prevents hammering.
    assert run_daily(st, c, at(2, 10), CFG).reason == "retry_cooldown"
    assert len(st.list_posts()) == 1
    # After the cooldown the retry fails again and hits the cap.
    assert run_daily(st, c, at(2, 12), CFG).action == "failed"
    assert st.get_clip(cid).status == "failed"
    assert run_daily(st, c, at(2, 18), CFG).reason == "queue_empty"


def test_failure_then_success_on_retry(st: Store) -> None:
    cid = approved(st)
    c = FakeClient()
    c.fail = ApiError("blip")
    run_daily(st, c, at(2, 9), CFG)
    c.fail = None
    res = run_daily(st, c, at(2, 12), CFG)
    assert res.action == "posted"
    assert st.get_clip(cid).status == "posted"
    assert [p.status for p in st.list_posts(cid)] == ["failed", "posted"]


def test_quota_exhausted_skips_without_recording(st: Store) -> None:
    approved(st)
    c = FakeClient()
    c.quota_used = 100
    res = run_daily(st, c, at(2, 9), CFG)
    assert (res.action, res.reason) == ("skipped", "quota")
    assert st.list_posts() == [] and c.calls == []


def test_missing_render_path_records_failure(st: Store) -> None:
    clip = st.add_clip("r1", caption_draft="x")
    st.approve(clip.id)
    res = run_daily(st, FakeClient(), at(2, 9), CFG)
    assert res.action == "failed" and st.list_posts()[0].status == "failed"


def test_dry_run_does_nothing(st: Store, caplog: pytest.LogCaptureFixture) -> None:
    cid = approved(st, trial=True)
    c = FakeClient()
    with caplog.at_level(logging.INFO, logger="marin_reels.publish.job"):
        res = run_daily(st, c, at(2, 9), JobConfig(dry_run=True))
    assert res.action == "dry_run" and res.clip_id == cid and res.is_trial
    assert c.calls == [] and st.list_posts() == []
    assert "DRY RUN" in caplog.text and "Trial" in caplog.text
    # No client at all behaves the same.
    assert run_daily(st, None, at(2, 9), CFG).action == "dry_run"


def test_pull_metrics_buckets(st: Store) -> None:
    cid = approved(st)
    c = FakeClient()
    post = st.record_post(cid, posted_at=at(2, 9), ig_media_id="mid", slot="morning")

    assert pull_metrics(st, c, at(2, 20)).recorded == []  # too young
    res = pull_metrics(st, c, at(3, 10))
    assert res.recorded == [(post.id, "1d")]
    [m] = st.get_metrics(post.id)
    assert (m.views, m.reach, m.saves, m.shares, m.follows) == (1000, 800, 5, 3, 1)
    assert m.avg_watch_time_s == 12.0 and m.completion_rate == pytest.approx(0.4)
    assert m.raw["id"] == "mid"
    assert pull_metrics(st, c, at(3, 12)).recorded == []  # already have 1d

    res = pull_metrics(st, c, at(9, 10))
    assert res.recorded == [(post.id, "7d")]
    assert {x.age_bucket for x in st.get_metrics(post.id)} == {"1d", "7d"}
    assert pull_metrics(st, c, at(30, 10)).recorded == []  # stale window, nothing left


def test_pull_metrics_errors_and_dry_run(st: Store) -> None:
    c = FakeClient()
    ids = [
        st.record_post(approved(st), posted_at=at(2, 9), ig_media_id=f"m{i}").id for i in range(2)
    ]
    c.insight_fail = {"m0"}
    res = pull_metrics(st, c, at(3, 10))
    assert res.recorded == [(ids[1], "1d")]
    assert res.errors and res.errors[0][0] == ids[0]

    dry = pull_metrics(st, c, at(3, 10), dry_run=True)
    assert dry.pending == [(ids[0], "1d")] and dry.recorded == []
