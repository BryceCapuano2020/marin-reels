"""Configuration for the publishing package (all tunables live here)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time
from pathlib import Path
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class InstagramConfig:
    """Graph API client settings."""

    # Graph API version; bump here when Meta retires the old one.
    api_version: str = "v23.0"
    graph_host: str = "https://graph.instagram.com"
    rupload_host: str = "https://rupload.facebook.com"
    request_timeout_s: float = 60.0
    upload_timeout_s: float = 600.0
    max_retries: int = 4  # extra attempts after the first, for 5xx / rate-limit responses
    backoff_base_s: float = 2.0  # sleep = base * 2**attempt
    poll_interval_s: float = 5.0
    poll_timeout_s: float = 600.0  # container must be FINISHED within this long
    refresh_before_days: float = 14.0  # refresh the long-lived token this close to expiry
    max_caption_chars: int = 2200


@dataclass(frozen=True)
class Slot:
    """A named posting slot: local wall-clock time of day."""

    name: str
    at: time


DEFAULT_SLOTS: tuple[Slot, ...] = (
    Slot("morning", time(8, 0)),
    Slot("lunch", time(12, 0)),
    Slot("evening", time(18, 0)),
)


@dataclass(frozen=True)
class JobConfig:
    """Daily posting job rules (see PLAN.md, "Review, posting and learning")."""

    slots: tuple[Slot, ...] = DEFAULT_SLOTS
    # Calendar days and slot times are in this zone. launchd fires on the Mac's *system* local
    # time, so keep this equal to the Mac's time zone.
    tz: ZoneInfo = field(default_factory=lambda: ZoneInfo("America/Los_Angeles"))
    # Guard: at most one successful post per local calendar day, and at least this many hours
    # since the last successful post (so a late wake can't stack with the next slot).
    min_gap_hours: float = 12.0
    reconcile_grace_minutes: float = 10.0  # wait this long on an unconfirmed publish before
    # giving up on it and recording a failure
    rotation_days: float = 30.0  # rotate slots this long after the first post, then settle
    min_slot_samples: int = 3  # posts with metrics a slot needs before it can win
    slot_metric_bucket: str = "1d"  # which metrics bucket's views decide the best slot
    retry_cooldown_hours: float = 2.0  # wait this long after a failed attempt before retrying
    share_to_feed: bool = True
    thumb_offset_ms: int | None = None
    trial_graduation: str = "MANUAL"  # MANUAL or SS_PERFORMANCE
    dry_run: bool = False
    home: Path | None = None  # relative clip render paths resolve against this


@dataclass(frozen=True)
class ScheduleConfig:
    """launchd schedule: when the post job and metrics pull fire (local time)."""

    post_times: tuple[time, ...] = tuple(s.at for s in DEFAULT_SLOTS)
    metrics_times: tuple[time, ...] = (time(9, 30), time(15, 30), time(21, 30))
    label_prefix: str = "com.marinreels"
    post_args: tuple[str, ...] = ("post",)  # marin-reels subcommand + args
    metrics_args: tuple[str, ...] = ("pull-metrics",)
    weekly_time: time = time(19, 0)  # Sunday evening: retune weights + weekly report
    weekly_weekday: int = 0  # launchd Weekday: 0 or 7 = Sunday
    weekly_args: tuple[str, ...] = ("weekly",)
