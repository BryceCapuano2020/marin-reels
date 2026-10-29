"""Polling folder watcher: process new ride folders once their files stop changing.

Run ``marin-reels watch`` in a terminal (or under launchd later). A folder is processed when it
holds a ``.fit`` file, every file's size has been unchanged for ``stable_s`` seconds, and the
ride is new or incomplete (see :class:`Watcher`).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from marin_reels.captions import CaptionWriter
from marin_reels.pipeline import (
    STATUS_NEEDS_SYNC,
    STATUS_NO_FOOTAGE,
    PipelineConfig,
    RideResult,
    process_ride,
)
from marin_reels.pipeline import folder_signature as pipeline_signature
from marin_reels.scoring import Scorer
from marin_reels.store import Ride, Store, utcnow

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class WatchConfig:
    poll_s: float = 10.0
    stable_s: float = 30.0  # file sizes and mtimes unchanged for this long
    retry_failed_s: float = 3600.0  # back off this long after a ride raised
    stale_new_s: float = 3600.0  # a ride stuck in `new` this long is a crashed run: redo it


def folder_signature(folder: Path) -> tuple[tuple[str, int, int], ...]:
    """(name, size, mtime) of every file, hidden/partial-copy files included."""
    out = []
    for p in sorted(folder.iterdir()):
        if p.is_file():
            st = p.stat()
            out.append((p.name, st.st_size, st.st_mtime_ns))
    return tuple(out)


class Watcher:
    """Stateful poller; ``poll_once`` is the testable step.

    A ride is (re)processed when it has no store row; when it is ``no_footage`` or
    ``needs_sync`` and the folder's files differ from those it was processed with (e.g. the
    video arrived after the .fit); or when it is stuck in ``new`` (a crashed run).
    """

    def __init__(
        self,
        rides_dir: Path,
        store: Store,
        config: PipelineConfig,
        scorer: Scorer | None,
        caption_writer: CaptionWriter,
        watch: WatchConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.rides_dir = rides_dir
        self.store = store
        self.config = config
        self.scorer = scorer
        self.caption_writer = caption_writer
        self.watch = watch or WatchConfig()
        self._clock = clock
        self._seen: dict[str, tuple[tuple[tuple[str, int, int], ...], float]] = {}
        self._retry_at: dict[str, float] = {}

    def _needs_processing(self, folder: Path, ride: Ride | None) -> bool:
        if ride is None:
            return True
        if ride.status in ("new", "processing"):
            age = (utcnow() - (ride.updated_at or utcnow())).total_seconds()
            return age >= self.watch.stale_new_s
        if ride.status in (STATUS_NO_FOOTAGE, STATUS_NEEDS_SYNC):
            ingest = ride.summary.get("ingest")
            done = ingest.get("signature") if isinstance(ingest, dict) else None
            return done != [list(x) for x in pipeline_signature(folder)]
        return False

    def poll_once(self) -> list[RideResult]:
        results: list[RideResult] = []
        if not self.rides_dir.is_dir():
            return results
        rides = {r.id: r for r in self.store.list_rides()}
        now = self._clock()
        for folder in sorted(p for p in self.rides_dir.iterdir() if p.is_dir()):
            rid = folder.name
            if rid.startswith(".") or self._retry_at.get(rid, 0.0) > now:
                continue
            if not any(f.suffix.lower() == ".fit" for f in folder.iterdir()):
                continue
            sig = folder_signature(folder)
            prev = self._seen.get(rid)
            if prev is None or prev[0] != sig:
                self._seen[rid] = (sig, now)
                continue
            if now - prev[1] < self.watch.stable_s:
                continue
            if not self._needs_processing(folder, rides.get(rid)):
                continue
            try:
                res = process_ride(
                    folder,
                    self.store,
                    self.config,
                    scorer=self.scorer,
                    caption_writer=self.caption_writer,
                )
            except Exception:
                log.exception(
                    "%s: processing failed; retrying in %.0f s", rid, self.watch.retry_failed_s
                )
                self._retry_at[rid] = now + self.watch.retry_failed_s
                continue
            log.info(res.message)
            results.append(res)
        return results


def watch(
    rides_dir: Path,
    store: Store,
    config: PipelineConfig,
    *,
    scorer: Scorer | None = None,
    caption_writer: CaptionWriter,
    watch_config: WatchConfig | None = None,
    max_polls: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Poll forever (or ``max_polls`` times) and process each new, stable ride folder."""
    w = Watcher(rides_dir, store, config, scorer, caption_writer, watch_config)
    n = 0
    while max_polls is None or n < max_polls:
        w.poll_once()
        n += 1
        if max_polls is None or n < max_polls:
            sleep(w.watch.poll_s)
