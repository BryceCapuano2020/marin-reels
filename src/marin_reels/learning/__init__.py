"""Learning loop: feature log, outcome target, weight retune, experiments, weekly report."""

from marin_reels.learning.experiments import ExperimentConfig, ExperimentResult, run_experiments
from marin_reels.learning.features import ClipFeatures, encode_features, extract_features
from marin_reels.learning.outcome import OutcomeConfig, compute_outcomes
from marin_reels.learning.report import Report, build_weekly_report, render_html, render_markdown
from marin_reels.learning.tune import TuneConfig, rank_clip, rerank_queue, tune_weights
from marin_reels.learning.weekly import LearningConfig, WeeklyResult, run_weekly

__all__ = [
    "ClipFeatures",
    "ExperimentConfig",
    "ExperimentResult",
    "LearningConfig",
    "OutcomeConfig",
    "Report",
    "TuneConfig",
    "WeeklyResult",
    "build_weekly_report",
    "compute_outcomes",
    "encode_features",
    "extract_features",
    "rank_clip",
    "render_html",
    "render_markdown",
    "rerank_queue",
    "run_experiments",
    "run_weekly",
    "tune_weights",
]
