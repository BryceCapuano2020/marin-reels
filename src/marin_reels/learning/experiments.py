"""Trial-Reel experiments: compare arms of an experiment on the outcome score.

A clip joins an experiment via ``clip.features["experiment"] = {"name": ..., "arm": ...}``.
Every scored post of such a clip is one observation for that arm. Each arm is compared with
the baseline arm (``control``/``natural``/``baseline`` if present, else the arm with the most
posts) by the difference in mean outcome, a bootstrap confidence interval and Welch's t. With
fewer than ``min_per_arm`` scored posts in any arm the verdict is "not enough data" - no
estimate is dressed up as a result.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from marin_reels.learning.features import extract_for_clip
from marin_reels.learning.outcome import OutcomeConfig, compute_outcomes, load_post_metrics
from marin_reels.store import Store

BASELINE_NAMES = ("control", "natural", "baseline")


@dataclass(frozen=True)
class ExperimentConfig:
    outcome: OutcomeConfig = field(default_factory=OutcomeConfig)
    min_per_arm: int = 3
    n_boot: int = 2000
    confidence: float = 0.90
    seed: int = 0


@dataclass(frozen=True)
class ArmStats:
    arm: str
    n: int
    mean: float
    sd: float


@dataclass(frozen=True)
class Comparison:
    arm: str
    baseline: str
    diff: float  # arm mean - baseline mean (outcome z units)
    ci_low: float
    ci_high: float
    welch_t: float

    @property
    def significant(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0


@dataclass(frozen=True)
class ExperimentResult:
    name: str
    arms: Sequence[ArmStats]
    comparisons: Sequence[Comparison]
    n_pending: int  # experiment posts without a usable outcome yet
    enough_data: bool
    verdict: str


def welch_t(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    return float((a.mean() - b.mean()) / se) if se > 1e-12 else 0.0


def compare_arms(
    values: dict[str, list[float]], cfg: ExperimentConfig, name: str = "", pending: int = 0
) -> ExperimentResult:
    """Pure comparison of arm -> outcome values."""
    arms = [
        ArmStats(
            a,
            len(v),
            float(np.mean(v)),
            float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
        )
        for a, v in sorted(values.items())
        if v
    ]
    if len(arms) < 2:
        return ExperimentResult(
            name, arms, [], pending, False, "Not enough data: need at least two arms with posts."
        )
    small = [a for a in arms if a.n < cfg.min_per_arm]
    if small:
        need = ", ".join(f"{a.arm} ({a.n}/{cfg.min_per_arm})" for a in small)
        return ExperimentResult(
            name,
            arms,
            [],
            pending,
            False,
            f"Not enough data yet: scored posts per arm short for {need}.",
        )
    base = next((a.arm for a in arms if a.arm.lower() in BASELINE_NAMES), None)
    if base is None:
        base = sorted(arms, key=lambda a: (-a.n, a.arm))[0].arm
    rng = np.random.default_rng(cfg.seed)
    b = np.asarray(values[base], dtype=float)
    lo_q, hi_q = (1 - cfg.confidence) / 2 * 100, (1 + cfg.confidence) / 2 * 100
    comps: list[Comparison] = []
    for a in arms:
        if a.arm == base:
            continue
        x = np.asarray(values[a.arm], dtype=float)
        diffs = np.array(
            [rng.choice(x, len(x)).mean() - rng.choice(b, len(b)).mean() for _ in range(cfg.n_boot)]
        )
        comps.append(
            Comparison(
                a.arm,
                base,
                float(x.mean() - b.mean()),
                float(np.percentile(diffs, lo_q)),
                float(np.percentile(diffs, hi_q)),
                welch_t(x, b),
            )
        )
    sig = [c for c in comps if c.significant]
    pct = f"{cfg.confidence:.0%}"
    if not sig:
        verdict = f"No clear difference vs {base} at {pct} confidence (intervals include zero)."
    else:
        verdict = "; ".join(
            f"{c.arm} {'beats' if c.diff > 0 else 'trails'} {base} by {abs(c.diff):.2f} sd "
            f"({pct} CI {c.ci_low:+.2f} to {c.ci_high:+.2f})"
            for c in sig
        )
    return ExperimentResult(name, arms, comps, pending, True, verdict)


def run_experiments(store: Store, cfg: ExperimentConfig | None = None) -> list[ExperimentResult]:
    """All experiments found in clip features, compared on the outcome score."""
    cfg = cfg or ExperimentConfig()
    outcomes = compute_outcomes(load_post_metrics(store), cfg.outcome)
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    pending: dict[str, int] = defaultdict(int)
    for clip in store.list_clips():
        exp = extract_for_clip(store, clip).experiment
        if exp is None:
            continue
        for post in store.list_posts(clip.id):
            if post.status != "posted":
                continue
            o = outcomes.get(post.id)
            if o is None or o.score is None:
                pending[exp["name"]] += 1
            else:
                values[exp["name"]][exp["arm"]].append(o.score)
    return [
        compare_arms(dict(values[name]), cfg, name, pending[name])
        for name in sorted(set(values) | set(pending))
    ]
