"""Polling folder watcher: process new ride folders once their files stop changing.

Run ``marin-reels watch`` in a terminal (or under launchd later). A folder is processed when it
holds a ``.fit`` file, every file's size has been unchanged for ``stable_s`` seconds, and the
ride has no store row yet (rides that ended up ``needs_sync`` are not retried automatically;
re-run ``ingest`` with ``--offset``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from marin_reels.captions import CaptionWriter
from marin_reels.pipeline import PipelineConfig, PipelineError, RideResult, process_ride
from marin_reels.scoring import Scorer
from marin_reels.store import Store

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class WatchConfig:
    poll_s: float = 10.0
    stable_s: float = 30.0


def folder_signature(folder: Path) -> tuple[tuple[str, int], ...]:
    return tuple(
        sorted(
            (p.name, p.stat().st_size)
            for p in folder.iterdir()
            if p.is_file() and not p.name.startswith(".")
        )
    )


def known_ride_ids(store: Store) -> set[str]:
    return {r.id for r in store.list_rides()}


class Watcher:
    """Stateful poller; ``poll_once`` is the testable step."""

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
        self._seen: dict[str, tuple[tuple[tuple[str, int], ...], float]] = {}
        self._failed: set[str] = set()

    def poll_once(self) -> list[RideResult]:
        results: list[RideResult] = []
        if not self.rides_dir.is_dir():
            return results
        done = known_ride_ids(self.store)
        now = self._clock()
        for folder in sorted(p for p in self.rides_dir.iterdir() if p.is_dir()):
            rid = folder.name
            if rid in done or rid in self._failed or rid.startswith("."):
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
            try:
                res = process_ride(
                    folder,
                    self.store,
                    self.config,
                    scorer=self.scorer,
                    caption_writer=self.caption_writer,
                )
            except PipelineError as exc:
                log.error("%s: %s", rid, exc)
                self._failed.add(rid)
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
