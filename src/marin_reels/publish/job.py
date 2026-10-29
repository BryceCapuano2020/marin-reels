"""The daily posting job and metrics pull.

Decision rules for :func:`run_daily` (first match wins):

0. Reconcile any unresolved ``publish_intents`` (a media_publish whose outcome was never
   recorded): if it went live, record it; if not and it is older than the grace period, record
   a failure; if still undetermined, stop (never create a second container meanwhile).
1. Nothing approved and unposted: skip (never post something weaker).
2. Guard: at most one successful post per local calendar day (``config.tz``) and at least
   ``min_gap_hours`` since the last successful post.
3. A failed attempt less than ``retry_cooldown_hours`` ago: skip (avoid burning the retry cap
   on back-to-back invocations).
4. Pick the target slot (rotation, or the best slot once settled); before its time of day
   today, skip. A job that runs late (Mac asleep) still posts as soon as it wakes.
5. Post. The slot recorded is the one the *actual* local time falls in, not the target.

Failures that are not the clip's fault (auth, token, quota, rate limit, API/network outage)
skip with a reason and an ``alert`` flag instead of burning one of the clip's attempts.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, Protocol

from marin_reels.publish.config import JobConfig, Slot
from marin_reels.publish.instagram import (
    ApiError,
    AuthError,
    Insights,
    InstagramError,
    PublishedReel,
    PublishUncertainError,
    QuotaExceededError,
    RateLimitError,
    TrialParams,
)
from marin_reels.store import Clip, Metrics, Post, PublishIntent, Store

log = logging.getLogger(__name__)

Action = Literal["posted", "dry_run", "skipped", "failed"]


class ReelPublisher(Protocol):
    """What the job needs from an Instagram client (``InstagramClient`` satisfies it)."""

    def publish_reel(
        self,
        video_path: Path,
        caption: str,
        *,
        share_to_feed: bool = True,
        thumb_offset_ms: int | None = None,
        trial: TrialParams | None = None,
        before_publish: Callable[[str], None] | None = None,
    ) -> PublishedReel: ...

    def check_published(
        self, container_id: str, caption: str, since: datetime
    ) -> PublishedReel | None: ...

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
    detail: str = ""
    alert: bool = False  # needs a human (e.g. auth error), not just a retry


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


def _slot_start_today(config: JobConfig, slot: Slot, now: datetime) -> datetime:
    return datetime.combine(now.astimezone(config.tz).date(), slot.at, tzinfo=config.tz)


def _next_local_midnight(config: JobConfig, now: datetime) -> datetime:
    day = now.astimezone(config.tz).date() + timedelta(days=1)
    return datetime.combine(day, datetime.min.time(), tzinfo=config.tz)


# --- daily post ----------------------------------------------------------------------------


def run_daily(
    store: Store, client: ReelPublisher | None, now: datetime, config: JobConfig
) -> JobResult:
    """Post at most one clip. ``now`` is a tz-aware datetime (passed in so tests can freeze it).

    Dry run happens only when ``config.dry_run`` is set (nothing is sent or recorded); a missing
    client without it is a programming/config error."""
    dry = config.dry_run
    if client is None and not dry:
        raise ValueError("no Instagram client (missing credentials?); use dry_run to simulate")

    pending = store.pending_publishes()
    if pending:
        if dry or client is None:
            log.info("DRY RUN: %d unresolved publish(es) would be reconciled first", len(pending))
            return _skip("publish_pending", "unresolved publish; skipping in dry run")
        blocked = _reconcile(store, client, now, config, pending)
        if blocked is not None:
            return blocked

    clip = store.next_clip_to_post()
    if clip is None:
        return _skip("queue_empty", "no approved clips waiting; skipping rather than post weaker")

    last = store.last_post_time()
    if last is not None:
        if last.astimezone(config.tz).date() == now.astimezone(config.tz).date():
            return _skip(
                "already_posted_today",
                f"already posted on {now.astimezone(config.tz).date()}",
                clip,
                eligible_at=_next_local_midnight(config, now),
            )
        gap = timedelta(hours=config.min_gap_hours)
        if now - last < gap:
            return _skip(
                "min_gap",
                f"last post {last.isoformat()} is under {config.min_gap_hours:g} h ago",
                clip,
                eligible_at=last + gap,
            )

    attempts = [p for p in store.list_posts(clip.id) if p.status == "failed"]
    if attempts and now - max(p.posted_at for p in attempts) < timedelta(
        hours=config.retry_cooldown_hours
    ):
        return _skip("retry_cooldown", "recent failed attempt; waiting before retrying", clip)

    target, why = choose_slot(store, config, now)
    ready = _slot_start_today(config, target, now)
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

    if dry or client is None:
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
        trial_note = " as a Trial Reel" if is_trial else ""
        reason = f"dry run: would post clip {clip.id} in the {slot} slot{trial_note}; nothing sent"
        return JobResult("dry_run", reason, clip.id, slot=slot, is_trial=is_trial)

    return _publish(store, client, clip, now, config, slot, is_trial, trial)


def _publish(
    store: Store,
    client: ReelPublisher,
    clip: Clip,
    now: datetime,
    config: JobConfig,
    slot: str,
    is_trial: bool,
    trial: TrialParams | None,
) -> JobResult:
    video = _resolve(clip, config)
    intents: list[PublishIntent] = []

    def before_publish(container_id: str) -> None:
        intents.append(
            store.begin_publish(
                clip.id, container_id, clip.caption, started_at=now, slot=slot, is_trial=is_trial
            )
        )

    def release() -> None:
        for it in intents:
            store.resolve_publish(it.id)

    try:
        if video is None:
            raise InstagramError(f"clip {clip.id} has no render_path")
        reel = client.publish_reel(
            video,
            clip.caption,
            share_to_feed=config.share_to_feed,
            thumb_offset_ms=config.thumb_offset_ms,
            trial=trial,
            before_publish=before_publish,
        )
    except PublishUncertainError as exc:
        # Might be live. Leave the intent so the next run reconciles; record nothing.
        log.error("publish of clip %d is uncertain: %s", clip.id, exc)
        return JobResult(
            "skipped", "publish_uncertain", clip.id, slot=slot, detail=str(exc), alert=True
        )
    except Exception as exc:
        release()  # definitively not live (or never published)
        skip = _non_clip_failure(exc)
        if skip is not None:
            reason, alert = skip
            log.error("posting clip %d skipped (%s): %s", clip.id, reason, exc)
            return JobResult("skipped", reason, clip.id, slot=slot, detail=str(exc), alert=alert)
        log.error("posting clip %d failed: %s", clip.id, exc)
        post = store.record_post(
            clip.id,
            posted_at=now,
            slot=slot,
            is_trial=is_trial,
            error=f"{type(exc).__name__}: {exc}",
        )
        return JobResult("failed", str(exc), clip.id, post.id, slot=slot, is_trial=is_trial)

    try:
        post = store.record_post(
            clip.id,
            posted_at=now,
            ig_media_id=reel.media_id,
            permalink=reel.permalink,
            slot=slot,
            is_trial=is_trial,
        )
        release()
    except Exception as exc:
        # The Reel is live but unrecorded. The intent row stays, so the next run reconciles it.
        log.error("clip %d is live (%s) but recording failed: %s", clip.id, reel.media_id, exc)
        return JobResult(
            "failed", "record_failed", clip.id, slot=slot, media_id=reel.media_id, alert=True,
            detail=str(exc),
        )  # fmt: skip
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


def _non_clip_failure(exc: Exception) -> tuple[str, bool] | None:
    """(skip reason, needs-human alert) for failures that are not the clip's fault, else None."""
    if isinstance(exc, AuthError):
        return "auth_error", True
    if isinstance(exc, QuotaExceededError):
        return "quota", False
    if isinstance(exc, RateLimitError):
        return "rate_limited", False
    if isinstance(exc, ApiError) and (exc.status is None or exc.status >= 500):
        return "api_unavailable", False
    return None


def _reconcile(
    store: Store,
    client: ReelPublisher,
    now: datetime,
    config: JobConfig,
    pending: list[PublishIntent],
) -> JobResult | None:
    """Settle unresolved publish intents. Returns a result if the run must stop here."""
    grace = timedelta(minutes=config.reconcile_grace_minutes)
    for intent in pending:
        try:
            live = client.check_published(intent.container_id, intent.caption, intent.started_at)
        except InstagramError as exc:
            log.error("cannot reconcile container %s: %s", intent.container_id, exc)
            return JobResult(
                "skipped", "reconcile_failed", intent.clip_id, detail=str(exc),
                alert=isinstance(exc, AuthError),
            )  # fmt: skip
        if live is not None:
            post = store.record_post(
                intent.clip_id,
                posted_at=intent.started_at,
                ig_media_id=live.media_id,
                permalink=live.permalink,
                slot=intent.slot,
                is_trial=intent.is_trial,
            )
            store.resolve_publish(intent.id)
            log.warning("reconciled clip %d: it had gone live as %s", intent.clip_id, live.media_id)
            return JobResult(
                "posted", "reconciled", intent.clip_id, post.id, slot=intent.slot,
                media_id=live.media_id, permalink=live.permalink, is_trial=intent.is_trial,
            )  # fmt: skip
        if now - intent.started_at < grace:
            return _skip("publish_pending", "publish outcome not yet confirmed", None)
        store.record_post(
            intent.clip_id,
            posted_at=now,
            slot=intent.slot,
            is_trial=intent.is_trial,
            error="publish not confirmed live; assumed failed",
        )
        store.resolve_publish(intent.id)
        log.warning("clip %d: publish never went live; recorded as failed", intent.clip_id)
    return None


def _skip(
    reason: str,
    detail: str,
    clip: Clip | None = None,
    eligible_at: datetime | None = None,
) -> JobResult:
    log.info("skip (%s): %s", reason, detail)
    return JobResult(
        "skipped", reason, clip.id if clip else None, eligible_at=eligible_at, detail=detail
    )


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
    if client is None and not dry_run:
        raise ValueError("no Instagram client (missing credentials?); use dry_run to simulate")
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
