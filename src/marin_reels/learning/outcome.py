"""One performance number per post.

The outcome is a weighted blend of z-scored metrics:

* ``views`` (log1p), ``avg_watch_time_s`` and ``completion_rate`` as-is, and
  ``shares`` / ``saves`` / ``follows`` as *per-view rates* (views already carry the reach, so
  these measure how engaging a view was). A rate needs views; without them it is missing.
* Each metric is z-scored across the posts in the same cohort and age bucket (1d, 7d), then the
  buckets are averaged with ``bucket_weights`` over the buckets present for that post. So a post
  with only a 1d reading is compared with other 1d readings, never with 7d totals.
* Metrics are blended with ``metric_weights``, renormalised over the metrics a post actually
  has. A post whose available metric weight is below ``min_coverage`` of the total gets no
  score (``None``) rather than a score built from one number.

Trial Reels reach non-followers first, so their numbers are not comparable with normal posts:
they form their own cohort (z-scored among themselves) and are left out of the main target
unless ``include_trial`` is set (then everything is one cohort).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from marin_reels.store import Metrics, Post, Store

DEFAULT_METRIC_WEIGHTS: Mapping[str, float] = {
    "views": 0.30,
    "completion_rate": 0.25,
    "avg_watch_time_s": 0.15,
    "shares": 0.12,
    "saves": 0.12,
    "follows": 0.06,
}


@dataclass(frozen=True)
class OutcomeConfig:
    metric_weights: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_METRIC_WEIGHTS)
    )
    bucket_weights: Mapping[str, float] = field(default_factory=lambda: {"1d": 0.4, "7d": 0.6})
    min_coverage: float = 0.4
    include_trial: bool = False
    z_clip: float = 3.0


@dataclass(frozen=True)
class PostOutcome:
    post_id: int
    clip_id: int
    is_trial: bool
    score: float | None  # None: not enough metrics
    coverage: float  # share of metric weight available, 0-1
    buckets: tuple[str, ...]
    components: Mapping[str, float]  # per-metric z (bucket-averaged)


PostMetrics = tuple[Post, Sequence[Metrics]]


def load_post_metrics(store: Store) -> list[PostMetrics]:
    """Successfully posted posts with whatever metrics have been captured."""
    return [(p, store.get_metrics(p.id)) for p in store.list_posts() if p.status == "posted"]


def metric_value(m: Metrics, name: str) -> float | None:
    """The raw (transformed) value of one metric, or ``None`` if missing."""
    if name == "views":
        return None if m.views is None else math.log1p(max(m.views, 0))
    if name in ("shares", "saves", "follows"):
        count = getattr(m, name)
        if count is None or m.views is None or m.views <= 0:
            return None
        return float(count) / m.views
    v = getattr(m, name, None)
    if v is None or not math.isfinite(float(v)):
        return None
    return float(v)


def _zscores(values: Mapping[int, float], z_clip: float) -> dict[int, float]:
    if len(values) < 2:
        return dict.fromkeys(values, 0.0)
    arr = np.array(list(values.values()), dtype=float)
    sd = float(arr.std())
    if sd < 1e-12:
        return dict.fromkeys(values, 0.0)
    mean = float(arr.mean())
    return {k: float(np.clip((v - mean) / sd, -z_clip, z_clip)) for k, v in values.items()}


def _cohort_outcomes(items: Sequence[PostMetrics], cfg: OutcomeConfig) -> list[PostOutcome]:
    total_w = sum(w for w in cfg.metric_weights.values() if w > 0)
    # z[(metric, bucket)][post_id]
    z: dict[tuple[str, str], dict[int, float]] = {}
    for metric in cfg.metric_weights:
        for bucket in cfg.bucket_weights:
            raw = {
                p.id: v
                for p, ms in items
                for m in ms
                if m.age_bucket == bucket and (v := metric_value(m, metric)) is not None
            }
            z[(metric, bucket)] = _zscores(raw, cfg.z_clip)

    out: list[PostOutcome] = []
    for post, ms in items:
        have = tuple(sorted({m.age_bucket for m in ms if m.age_bucket in cfg.bucket_weights}))
        comps: dict[str, float] = {}
        for metric in cfg.metric_weights:
            num = den = 0.0
            for bucket in cfg.bucket_weights:
                zv = z[(metric, bucket)].get(post.id)
                if zv is not None:
                    num += cfg.bucket_weights[bucket] * zv
                    den += cfg.bucket_weights[bucket]
            if den > 0:
                comps[metric] = num / den
        avail = sum(cfg.metric_weights[k] for k in comps if cfg.metric_weights[k] > 0)
        coverage = avail / total_w if total_w > 0 else 0.0
        score: float | None = None
        if comps and avail > 0 and coverage >= cfg.min_coverage:
            score = sum(cfg.metric_weights[k] * v for k, v in comps.items()) / avail
        out.append(PostOutcome(post.id, post.clip_id, post.is_trial, score, coverage, have, comps))
    return out


def compute_outcomes(
    items: Sequence[PostMetrics], cfg: OutcomeConfig | None = None
) -> dict[int, PostOutcome]:
    """Outcome per post id. Trial posts are z-scored in their own cohort (see module doc)."""
    cfg = cfg or OutcomeConfig()
    if cfg.include_trial:
        cohorts = [list(items)]
    else:
        cohorts = [
            [x for x in items if not x[0].is_trial],
            [x for x in items if x[0].is_trial],
        ]
    result: dict[int, PostOutcome] = {}
    for cohort in cohorts:
        for o in _cohort_outcomes(cohort, cfg):
            result[o.post_id] = o
    return result


def clip_targets(
    outcomes: Mapping[int, PostOutcome], cfg: OutcomeConfig | None = None
) -> dict[int, float]:
    """The main training target: mean outcome per clip over its scored posts. Trial posts are
    excluded unless ``cfg.include_trial``."""
    cfg = cfg or OutcomeConfig()
    by_clip: dict[int, list[float]] = defaultdict(list)
    for o in outcomes.values():
        if o.score is None or (o.is_trial and not cfg.include_trial):
            continue
        by_clip[o.clip_id].append(o.score)
    return {c: float(np.mean(v)) for c, v in by_clip.items()}
