"""``run_weekly``: retune the weights, rerank the queue, write the report."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from marin_reels.learning.experiments import ExperimentConfig
from marin_reels.learning.outcome import OutcomeConfig
from marin_reels.learning.report import (
    Report,
    ReportConfig,
    build_weekly_report,
    write_report,
)
from marin_reels.learning.tune import RankChange, TuneConfig, TuneResult, rerank_queue, tune_weights
from marin_reels.store import Store


@dataclass(frozen=True)
class LearningConfig:
    """Everything tunable in one place. ``outcome`` is shared by all stages."""

    outcome: OutcomeConfig = field(default_factory=OutcomeConfig)
    tune: TuneConfig = field(default_factory=TuneConfig)
    experiments: ExperimentConfig = field(default_factory=ExperimentConfig)
    report: ReportConfig = field(default_factory=ReportConfig)


@dataclass(frozen=True)
class WeeklyResult:
    tune: TuneResult
    reranked: list[RankChange]
    report: Report
    markdown_path: Path
    html_path: Path


def run_weekly(
    store: Store,
    now: datetime,
    out_dir: Path | str,
    cfg: LearningConfig | None = None,
    *,
    dry_run: bool = False,
) -> WeeklyResult:
    """Retune, rerank, report. ``dry_run`` computes everything but saves no weights, leaves the
    queue ranking alone and writes no files (the returned paths are where they would go)."""
    cfg = cfg or LearningConfig()
    tune_cfg = replace(cfg.tune, outcome=cfg.outcome)
    exp_cfg = replace(cfg.experiments, outcome=cfg.outcome)
    rep_cfg = replace(cfg.report, outcome=cfg.outcome, experiments=exp_cfg)
    tuned = tune_weights(store, tune_cfg, save=not dry_run)
    reranked = [] if dry_run else rerank_queue(store)
    report = build_weekly_report(store, now, rep_cfg)
    if dry_run:
        stem = report.now.date().isoformat()
        md, ht = Path(out_dir) / f"{stem}.md", Path(out_dir) / f"{stem}.html"
    else:
        md, ht = write_report(report, out_dir)
    return WeeklyResult(tuned, reranked, report, md, ht)
