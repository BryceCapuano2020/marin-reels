"""Auto-adjust ranking weights from post outcomes, conservatively.

Weights saved via ``Store.save_weights`` have this shape (JSON, nested)::

    {"scoring": {"telemetry": .4, "visual_interest": .35, "rider_reaction": .25},
     "ranker":  {"type=climb": 0.02, "len=short": 0.01, "note_face": 0.0, ...},
     "telemetry": .4, "visual_interest": .35, "rider_reaction": .25}   # flat mirror

The flat mirror exists because ``scoring.ScoringWeights.from_mapping`` reads top-level keys;
``scoring`` is the canonical copy (use :func:`split_weights` to read either form).

``rank_clip`` = scoring blend of the clip's 0-1 scores (normalised ``scoring`` weights) plus
the sum of ``ranker`` weights over the clip's encoded features (see ``features.encode_features``).

Tuning (:func:`tune_weights`) regresses the per-clip outcome z on the features with ridge
shrinkage *toward the current weights* and then applies safeguards:

* nothing happens below ``min_posts`` scored clips;
* ridge penalty ``prior_strength`` (in pseudo-posts) pulls toward the prior;
* the update is multiplied by ``trust = min(1, n / full_trust_posts)``;
* features seen in fewer than ``min_feature_support`` clips, or constant, are never moved;
* every weight moves at most ``max_ranker_step`` (ranker) / ``max_scoring_step`` (scoring
  blend, which stays a convex combination with a floor) per update;
* ranker weights are bounded by ``max_ranker_weight`` and tiny changes are ignored.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from marin_reels.learning.features import (
    SCORE_KEYS,
    ClipFeatures,
    encode_features,
    encode_frame,
    extract_for_clip,
    is_ranker_column,
)
from marin_reels.learning.outcome import (
    OutcomeConfig,
    clip_targets,
    compute_outcomes,
    load_post_metrics,
)
from marin_reels.scoring import apply_flag_penalties
from marin_reels.store import Store

DEFAULT_SCORING: Mapping[str, float] = {
    "telemetry": 0.40,
    "visual_interest": 0.35,
    "rider_reaction": 0.25,
}
RANKABLE_STATUSES = ("queued", "approved")

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TuneConfig:
    outcome: OutcomeConfig = field(default_factory=OutcomeConfig)
    min_posts: int = 8
    full_trust_posts: int = 40
    prior_strength: float = 10.0
    rank_scale: float = 0.1  # rank units per outcome z-score
    max_ranker_step: float = 0.03
    max_ranker_weight: float = 0.3
    max_scoring_step: float = 0.05
    min_scoring_weight: float = 0.05
    scoring_gain: float = 0.5
    min_feature_support: int = 3
    min_change: float = 0.002
    reason_top_n: int = 4


@dataclass(frozen=True)
class WeightChange:
    group: str  # "ranker" | "scoring"
    name: str
    old: float
    new: float
    why: str

    @property
    def delta(self) -> float:
        return self.new - self.old


@dataclass(frozen=True)
class TuneResult:
    updated: bool
    weights: Mapping[str, Any]  # the weights now in force (nested form)
    changes: Sequence[WeightChange]
    n_clips: int
    trust: float
    reason: str
    version: int | None = None  # new store version when saved


# --- weights dict helpers ------------------------------------------------------------------


def make_weights(scoring: Mapping[str, float], ranker: Mapping[str, float]) -> dict[str, Any]:
    out: dict[str, Any] = {"scoring": dict(scoring), "ranker": dict(ranker)}
    out.update({k: float(scoring[k]) for k in SCORE_KEYS if k in scoring})  # flat mirror
    return out


def split_weights(weights: Mapping[str, Any] | None) -> tuple[dict[str, float], dict[str, float]]:
    """``(scoring, ranker)`` from stored weights; accepts the nested form or flat scoring keys."""
    if not weights:
        return dict(DEFAULT_SCORING), {}
    nested = weights.get("scoring")
    scoring = {k: float(v) for k, v in nested.items()} if isinstance(nested, Mapping) else {}
    # Flat keys are what scoring.ScoringWeights.from_mapping reads, so they win on conflict.
    scoring.update({k: float(weights[k]) for k in SCORE_KEYS if k in weights})
    ranker_raw = weights.get("ranker")
    ranker = {k: float(v) for k, v in ranker_raw.items()} if isinstance(ranker_raw, Mapping) else {}
    return {**DEFAULT_SCORING, **scoring}, ranker


def current_weights(store: Store) -> dict[str, Any]:
    w = store.current_weights()
    return make_weights(*split_weights(w.weights if w else None))


# --- ranking -------------------------------------------------------------------------------


def rank_clip(features: ClipFeatures, weights: Mapping[str, Any] | None = None) -> float:
    """Rank score for a clip: scoring blend (0-1) plus the learned ranker adjustments."""
    scoring, ranker = split_weights(weights)
    scores = features.scores()
    wsum = sum(max(scoring.get(k, 0.0), 0.0) for k in scores)
    base = (
        sum(max(scoring.get(k, 0.0), 0.0) * v for k, v in scores.items()) / wsum
        if wsum > 0
        else 0.0
    )
    base = apply_flag_penalties(base, features.flags)
    if not ranker:
        return base
    enc = encode_features(features)
    return base + sum(w * enc.get(k, 0.0) for k, w in ranker.items() if is_ranker_column(k))


@dataclass(frozen=True)
class RankChange:
    clip_id: int
    old: float
    new: float


def rerank_queue(store: Store, weights: Mapping[str, Any] | None = None) -> list[RankChange]:
    """Recompute ``rank_score`` for queued/approved clips that were never posted. The manual
    ``rank_adjust`` is not touched (the store keeps it in a separate column)."""
    if weights is None:
        weights = current_weights(store)
    posted = {p.clip_id for p in store.list_posts() if p.status == "posted"}
    out: list[RankChange] = []
    for status in RANKABLE_STATUSES:
        for clip in store.list_clips(status=status):
            if clip.id in posted:
                continue
            new = round(rank_clip(extract_for_clip(store, clip), weights), 6)
            if not math.isclose(new, clip.rank_score, abs_tol=1e-9):
                store.set_rank_score(clip.id, new)
                out.append(RankChange(clip.id, clip.rank_score, new))
    return out


# --- fitting -------------------------------------------------------------------------------


def _solve(a: FloatArray, b: FloatArray) -> FloatArray:
    return np.linalg.lstsq(a, b, rcond=None)[0]


def trust_factor(n: int, cfg: TuneConfig) -> float:
    return min(1.0, n / cfg.full_trust_posts) if cfg.full_trust_posts > 0 else 1.0


def fit_ranker(
    features: Sequence[ClipFeatures],
    y: Sequence[float],
    current: Mapping[str, float],
    cfg: TuneConfig,
) -> tuple[dict[str, float], list[WeightChange]]:
    """Shrunk, capped update of the ranker weights. Returns the new weights and the changes."""
    n = len(features)
    yv = np.asarray(y, dtype=float)
    frame = encode_frame(features)
    cols = [
        c
        for c in frame.columns
        if is_ranker_column(c)
        and int((frame[c] != 0).sum()) >= cfg.min_feature_support
        and float(frame[c].std()) > 1e-9
    ]
    new = dict(current)
    changes: list[WeightChange] = []
    if not cols:
        return new, changes

    x = frame[cols].to_numpy(dtype=float)
    xc = x - x.mean(axis=0)
    yc = yv - yv.mean()
    b0 = np.array([current.get(c, 0.0) for c in cols]) / cfg.rank_scale
    lam = cfg.prior_strength
    delta = _solve(xc.T @ xc + lam * np.eye(len(cols)), xc.T @ (yc - xc @ b0))
    coef = b0 + trust_factor(n, cfg) * delta
    for i, c in enumerate(cols):
        old = current.get(c, 0.0)
        target = float(
            np.clip(coef[i] * cfg.rank_scale, -cfg.max_ranker_weight, cfg.max_ranker_weight)
        )
        w = old + float(np.clip(target - old, -cfg.max_ranker_step, cfg.max_ranker_step))
        if abs(w - old) < cfg.min_change:
            continue
        w = round(w, 5)
        new[c] = w
        changes.append(WeightChange("ranker", c, old, w, _why_feature(c, frame[c].to_numpy(), yv)))
    return {k: v for k, v in new.items() if abs(v) >= 1e-5}, changes


def _why_feature(name: str, col: Any, y: FloatArray) -> str:
    on = np.asarray(col) != 0
    if on.all() or not on.any():  # pragma: no cover (filtered earlier by std)
        return name
    return (
        f"clips with it averaged {y[on].mean():+.2f} vs {y[~on].mean():+.2f} without "
        f"(n={int(on.sum())} of {len(y)})"
    )


def fit_scoring(
    features: Sequence[ClipFeatures],
    y: Sequence[float],
    current: Mapping[str, float],
    cfg: TuneConfig,
) -> tuple[dict[str, float], list[WeightChange]]:
    """Shrunk, capped update of the telemetry / visual_interest / rider_reaction blend. Only
    clips that have all three scores take part."""
    base = {k: max(float(current.get(k, DEFAULT_SCORING[k])), 0.0) for k in SCORE_KEYS}
    if sum(base.values()) <= 0:
        base = dict(DEFAULT_SCORING)
    total = sum(base.values())
    w0 = {k: v / total for k, v in base.items()}
    rows = [(f, t) for f, t in zip(features, y, strict=True) if len(f.scores()) == len(SCORE_KEYS)]
    if len(rows) < cfg.min_posts:
        return w0, []
    s = np.array([[f.scores()[k] for k in SCORE_KEYS] for f, _ in rows], dtype=float)
    yv = np.array([t for _, t in rows], dtype=float)
    sd = s.std(axis=0)
    z = (s - s.mean(axis=0)) / np.where(sd < 1e-9, 1.0, sd)
    z[:, sd < 1e-9] = 0.0
    yc = yv - yv.mean()
    beta = _solve(z.T @ z + cfg.prior_strength * np.eye(len(SCORE_KEYS)), z.T @ yc)
    trust = trust_factor(len(rows), cfg)
    raw = np.array([w0[k] for k in SCORE_KEYS]) * np.exp(cfg.scoring_gain * trust * beta)
    tgt = raw / raw.sum()
    tgt = np.maximum(tgt, cfg.min_scoring_weight)
    tgt = tgt / tgt.sum()
    d = tgt - np.array([w0[k] for k in SCORE_KEYS])
    peak = float(np.abs(d).max())
    if peak > cfg.max_scoring_step:
        d = d * (cfg.max_scoring_step / peak)  # scaling keeps the sum at 1
    new: dict[str, float] = {}
    changes: list[WeightChange] = []
    for i, k in enumerate(SCORE_KEYS):
        new[k] = round(w0[k] + float(d[i]), 5)
        if abs(d[i]) >= cfg.min_change:
            corr = float(np.corrcoef(s[:, i], yv)[0, 1]) if sd[i] > 1e-9 else 0.0
            direction = "went with better" if corr >= 0 else "went with worse"
            changes.append(
                WeightChange(
                    "scoring", k, w0[k], new[k], f"higher {k} {direction} outcomes (r={corr:+.2f})"
                )
            )
    if not changes:
        return w0, []
    return new, changes


def build_training_set(store: Store, cfg: TuneConfig) -> tuple[list[ClipFeatures], list[float]]:
    """Features and the outcome target for every clip with a scored (non-trial) post."""
    targets = clip_targets(compute_outcomes(load_post_metrics(store), cfg.outcome), cfg.outcome)
    feats: list[ClipFeatures] = []
    y: list[float] = []
    for clip in store.list_clips():
        if clip.id in targets:
            feats.append(extract_for_clip(store, clip))
            y.append(targets[clip.id])
    return feats, y


def _reason(changes: Sequence[WeightChange], n: int, trust: float, cfg: TuneConfig) -> str:
    top = sorted(changes, key=lambda c: -abs(c.delta))[: cfg.reason_top_n]
    parts = [f"{c.group} {c.name} {c.old:.3f}->{c.new:.3f} ({c.delta:+.3f}; {c.why})" for c in top]
    more = f"; +{len(changes) - len(top)} smaller" if len(changes) > len(top) else ""
    return (
        f"Auto-retune from {n} scored clips (trust {trust:.0%}, ridge toward previous weights, "
        f"step caps {cfg.max_ranker_step}/{cfg.max_scoring_step}). " + "; ".join(parts) + more
    )


def tune_weights(store: Store, cfg: TuneConfig | None = None, save: bool = True) -> TuneResult:
    """Retune and (unless ``save=False``) save new weights; no-ops are not saved."""
    cfg = cfg or TuneConfig()
    now_w = current_weights(store)
    scoring0, ranker0 = split_weights(now_w)
    feats, y = build_training_set(store, cfg)
    n = len(feats)
    trust = trust_factor(n, cfg)
    if n < cfg.min_posts:
        return TuneResult(
            False,
            now_w,
            [],
            n,
            trust,
            f"Only {n} scored clip(s); need at least {cfg.min_posts} before retuning. "
            "Weights unchanged.",
        )
    ranker, rch = fit_ranker(feats, y, ranker0, cfg)
    scoring, sch = fit_scoring(feats, y, scoring0, cfg)
    changes = [*sch, *rch]
    if not changes:
        return TuneResult(
            False, now_w, [], n, trust, f"Checked {n} scored clips; no change was warranted."
        )
    weights = make_weights(scoring, ranker)
    reason = _reason(changes, n, trust, cfg)
    version: int | None = None
    if save:
        version = store.save_weights(cast("Mapping[str, float]", weights), reason).version
    return TuneResult(True, weights, changes, n, trust, reason, version)
