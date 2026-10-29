"""The daily posting job and metrics pull.

Decision rules for :func:`run_daily` (first match wins):

1. Nothing approved and unposted: skip (never post something weaker).
2. Less than ``guard_hours`` since the last successful post: skip.
3. A failed attempt less than ``retry_cooldown_hours`` ago: skip (avoid burning the retry cap
   on back-to-back invocations).
4. Pick the target slot (rotation, or the best slot once settled). The post becomes eligible
   at the first occurrence of that slot's time at or after ``last_post + guard``; before that,
   skip. A job that runs late (Mac asleep) therefore still posts as soon as it wakes.
5. Post. The slot recorded is the one the *actual* local time falls in, not the target.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, Protocol

from marin_reels.publish.config import JobConfig, Slot
from marin_reels.publish.instagram import (
    Insights,
    InstagramError,
    PublishedReel,
    Quota,
    QuotaExceededError,
    TrialParams,
)
from marin_reels.store import Clip, Metrics, Post, Store

log = logging.getLogger(__name__)

Action = Literal["posted", "dry_run", "skipped", "failed"]


class ReelPublisher(Protocol):
    """What the job needs from an Instagram client (``InstagramClient`` satisfies it)."""

    def quota(self) -> Quota: ...

    def publish_reel(
        self,
        video_path: Path,
        caption: str,
        *,
        share_to_feed: bool = True,
        thumb_offset_ms: int | None = None,
        trial: TrialParams | None = None,
    ) -> PublishedReel: ...

    def insights(self, media_id: str) -> Insights: ...


@dataclass(frozen=True)
class JobResult:
    action: Action
    reason: str
    clip_id: int | None = None
    post_id: int | None = None
    slot: str | None = None
    media_id: str | None = None
    permalink: str | None = None
    is_trial: bool = False
    eligible_at: datetime | None = None


# --- slots ---------------------------------------------------------------------------------


def slot_for_time(config: JobConfig, now: datetime) -> str:
    """Slot that local time ``now`` falls in: the latest slot starting at or before it
    (before the first slot of the day, the last slot of the previous day)."""
    local = now.astimezone(config.tz).time()
    ordered = sorted(config.slots, key=lambda s: s.at)
    current = ordered[-1]
    for s in ordered:
        if s.at <= local:
            current = s
    return current.name


def _slot_by_name(config: JobConfig, name: str | None) -> Slot | None:
    return next((s for s in config.slots if s.name == name), None)


def _posted(store: Store) -> list[Post]:
    return [p for p in store.list_posts() if p.status == "posted"]


def slot_mean_views(store: Store, config: JobConfig) -> dict[str, tuple[float, int]]:
    """slot -> (mean views, samples) from non-trial posts with metrics in the chosen bucket."""
    sums: dict[str, list[float]] = {}
    for post in _posted(store):
        if post.slot is None or post.is_trial:
            continue
        for m in store.get_metrics(post.id):
            if m.age_bucket == config.slot_metric_bucket and m.views is not None:
                sums.setdefault(post.slot, []).append(float(m.views))
    return {k: (sum(v) / len(v), len(v)) for k, v in sums.items()}


def choose_slot(store: Store, config: JobConfig, now: datetime) -> tuple[Slot, str]:
    """Target slot and why: ``rotation`` or ``best``."""
    posted = _posted(store)
    ordered = sorted(config.slots, key=lambda s: s.at)
    if posted:
        first = min(p.posted_at for p in posted)
        if now - first >= timedelta(days=config.rotation_days):
            stats = slot_mean_views(store, config)
            if all(stats.get(s.name, (0.0, 0))[1] >= config.min_slot_samples for s in ordered):
                best = max(ordered, key=lambda s: stats[s.name][0])
                return best, "best"
        last = max(posted, key=lambda p: (p.posted_at, p.id))
        idx = next((i for i, s in enumerate(ordered) if s.name == last.slot), None)
        if idx is not None:
            return ordered[(idx + 1) % len(ordered)], "rotation"
    return ordered[0], "rotation"


def eligible_at(config: JobConfig, slot: Slot, last_post: datetime | None) -> datetime | None:
    """First moment ``slot``'s time of day occurs at or after ``last_post + guard``.

    None when there has been no post (any time is fine once the slot time has passed today;
    callers handle that case with :func:`_slot_start_today`)."""
    if last_post is None:
        return None
    earliest = last_post + timedelta(hours=config.guard_hours)
    day = earliest.astimezone(config.tz).date()
    for offset in range(3):
        cand = datetime.combine(day + timedelta(days=offset), slot.at, tzinfo=config.tz)
        if cand >= earliest:
            return cand
    raise AssertionError("unreachable")  # pragma: no cover


def _slot_start_today(config: JobConfig, slot: Slot, now: datetime) -> datetime:
    return datetime.combine(now.astimezone(config.tz).date(), slot.at, tzinfo=config.tz)


# --- daily post ----------------------------------------------------------------------------


def run_daily(
    store: Store, client: ReelPublisher | None, now: datetime, config: JobConfig
) -> JobResult:
    """Post at most one clip. ``now`` is a tz-aware datetime (passed in so tests can freeze it).

    In dry-run mode (``config.dry_run`` or no ``client``) nothing is sent or recorded."""
    dry = config.dry_run or client is None
    clip = store.next_clip_to_post()
    if clip is None:
        return _skip("queue_empty", "no approved clips waiting; skipping rather than post weaker")

    last = store.last_post_time()
    if last is not None and now - last < timedelta(hours=config.guard_hours):
        return _skip(
            "guard",
            f"last post {last.isoformat()} is under {config.guard_hours:g} h ago",
            clip,
            eligible_at=last + timedelta(hours=config.guard_hours),
        )

    attempts = [p for p in store.list_posts(clip.id) if p.status == "failed"]
    if attempts and now - max(p.posted_at for p in attempts) < timedelta(
        hours=config.retry_cooldown_hours
    ):
        return _skip("retry_cooldown", "recent failed attempt; waiting before retrying", clip)

    target, why = choose_slot(store, config, now)
    ready = eligible_at(config, target, last) or _slot_start_today(config, target, now)
    if now < ready:
        return _skip(
            "waiting_for_slot",
            f"target slot {target.name} ({why}) opens {ready.isoformat()}",
            clip,
            eligible_at=ready,
        )

    slot = slot_for_time(config, now)
    is_trial = bool(clip.features.get("trial"))
    trial = TrialParams(config.trial_graduation) if is_trial else None

    if dry:
        log.info(
            "DRY RUN: would post clip %d (%s) to slot %s (target %s, %s)%s with caption %r",
            clip.id,
            clip.render_path,
            slot,
            target.name,
            why,
            " as a Trial Reel" if is_trial else "",
            clip.caption,
        )
        return JobResult("dry_run", "dry run: nothing sent", clip.id, slot=slot, is_trial=is_trial)

    assert client is not None
    video = _resolve(clip, config)
    try:
        if video is None:
            raise InstagramError(f"clip {clip.id} has no render_path")
        quota = client.quota()
        if quota.remaining <= 0:
            raise QuotaExceededError(f"publishing limit reached ({quota.used}/{quota.total})")
        reel = client.publish_reel(
            video,
            clip.caption,
            share_to_feed=config.share_to_feed,
            thumb_offset_ms=config.thumb_offset_ms,
            trial=trial,
        )
    except QuotaExceededError as exc:
        # Not the clip's fault: do not burn an attempt.
        return _skip("quota", str(exc), clip)
    except Exception as exc:  # any failure is recorded; the store's attempt cap decides
        log.error("posting clip %d failed: %s", clip.id, exc)
        post = store.record_post(
            clip.id,
            posted_at=now,
            slot=slot,
            is_trial=is_trial,
            error=f"{type(exc).__name__}: {exc}",
        )
        return JobResult("failed", str(exc), clip.id, post.id, slot=slot, is_trial=is_trial)

    post = store.record_post(
        clip.id,
        posted_at=now,
        ig_media_id=reel.media_id,
        permalink=reel.permalink,
        slot=slot,
        is_trial=is_trial,
    )
    log.info("posted clip %d as %s in slot %s", clip.id, reel.media_id, slot)
    return JobResult(
        "posted",
        "posted",
        clip.id,
        post.id,
        slot=slot,
        media_id=reel.media_id,
        permalink=reel.permalink,
        is_trial=is_trial,
    )


def _skip(
    reason: str,
    detail: str,
    clip: Clip | None = None,
    eligible_at: datetime | None = None,
) -> JobResult:
    log.info("skip (%s): %s", reason, detail)
    return JobResult("skipped", reason, clip.id if clip else None, eligible_at=eligible_at)


def _resolve(clip: Clip, config: JobConfig) -> Path | None:
    if clip.render_path is None:
        return None
    p = Path(clip.render_path)
    return p if p.is_absolute() or config.home is None else config.home / p


# --- metrics -------------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricsResult:
    recorded: list[tuple[int, str]] = field(default_factory=list)  # (post_id, bucket)
    errors: list[tuple[int, str, str]] = field(default_factory=list)  # (post_id, bucket, error)
    pending: list[tuple[int, str]] = field(default_factory=list)  # dry run: what would be pulled


def pull_metrics(
    store: Store, client: ReelPublisher | None, now: datetime, *, dry_run: bool = False
) -> MetricsResult:
    """Fetch and store insights for every (post, bucket) that is due."""
    result = MetricsResult()
    for post, bucket in store.posts_needing_metrics(now):
        if post.ig_media_id is None:
            continue
        if dry_run or client is None:
            log.info("DRY RUN: would pull %s metrics for post %d", bucket, post.id)
            result.pending.append((post.id, bucket))
            continue
        try:
            ins = client.insights(post.ig_media_id)
        except InstagramError as exc:
            log.error("insights for post %d (%s) failed: %s", post.id, bucket, exc)
            result.errors.append((post.id, bucket, str(exc)))
            continue
        clip = store.get_clip(post.clip_id)
        store.record_metrics(to_metrics(post, bucket, now, ins, clip.duration_s))
        result.recorded.append((post.id, bucket))
    return result


def to_metrics(
    post: Post, bucket: str, now: datetime, ins: Insights, duration_s: float | None
) -> Metrics:
    """Map raw API values onto the store's columns (watch times arrive in ms)."""
    v = ins.values

    def count(name: str) -> int | None:
        return int(v[name]) if name in v else None

    avg_s = v["ig_reels_avg_watch_time"] / 1000 if "ig_reels_avg_watch_time" in v else None
    # No API completion rate: approximate as average watch time over clip length.
    completion = min(avg_s / duration_s, 1.0) if avg_s is not None and duration_s else None
    return Metrics(
        post_id=post.id,
        age_bucket=bucket,
        captured_at=now,
        views=count("views"),
        reach=count("reach"),
        avg_watch_time_s=avg_s,
        completion_rate=completion,
        likes=count("likes"),
        comments=count("comments"),
        shares=count("shares"),
        saves=count("saved"),
        follows=count("follows"),
        raw=ins.raw,
    )
