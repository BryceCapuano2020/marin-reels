"""Learning loop: features, outcome, tuning, experiments, report. Synthetic stores, no network."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from marin_reels.learning.experiments import ExperimentConfig, compare_arms, run_experiments
from marin_reels.learning.features import (
    ClipFeatures,
    encode_features,
    encode_frame,
    extract_features,
    extract_for_clip,
    length_bucket,
    note_features,
)
from marin_reels.learning.outcome import (
    OutcomeConfig,
    clip_targets,
    compute_outcomes,
    load_post_metrics,
)
from marin_reels.learning.report import (
    build_weekly_report,
    render_html,
    render_markdown,
    write_report,
)
from marin_reels.learning.tune import (
    TuneConfig,
    fit_ranker,
    fit_scoring,
    make_weights,
    rank_clip,
    rerank_queue,
    split_weights,
    tune_weights,
)
from marin_reels.learning.weekly import run_weekly
from marin_reels.moments import Moment
from marin_reels.scoring import ScoringWeights
from marin_reels.store import Metrics, Ride, Store, open_store

NOW = datetime(2026, 11, 2, 12, 0, tzinfo=UTC)  # a Monday


@dataclass
class Spec:
    kind: str = "climb"
    dur: float = 28.0
    views: int | None = 3000
    completion: float | None = 0.6
    watch: float | None = 12.0
    shares: int | None = 10
    saves: int | None = 20
    follows: int | None = 2
    slot: str = "morning"
    trial: bool = False
    days_ago: float = 3.0
    features: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    spot: str | None = None
    tags: dict[str, Any] = field(default_factory=dict)
    buckets: tuple[str, ...] = ("1d", "7d")
    tele: float = 0.6


def seed_post(st: Store, i: int, s: Spec) -> tuple[int, int]:
    """One ride + moment + clip + post (+ metrics, notes). Returns (clip_id, post_id)."""
    rid = f"ride{i}"
    t0 = NOW - timedelta(days=s.days_ago + 1)
    st.add_ride(Ride(id=rid, folder=f"rides/{rid}", start_utc=t0))
    (mid,) = st.add_moments(
        rid,
        [
            Moment(
                kind=s.kind,
                start=t0,
                end=t0 + timedelta(seconds=30),
                start_elapsed_s=0,
                end_elapsed_s=30,
                score=s.tele,
                tags=s.tags,
                spot=s.spot,
            )
        ],
    )
    clip = st.add_clip(rid, moment_id=mid, duration_s=s.dur, features=s.features, status="approved")
    for n in s.notes:
        st.add_note(clip.id, n)
    post = st.record_post(
        clip.id,
        posted_at=NOW - timedelta(days=s.days_ago),
        slot=s.slot,
        is_trial=s.trial,
        ig_media_id=f"m{i}",
    )
    for b in s.buckets:
        mult = 1.0 if b == "7d" else 0.4
        st.record_metrics(
            Metrics(
                post.id,
                b,
                NOW,
                views=None if s.views is None else int(s.views * mult),
                avg_watch_time_s=s.watch,
                completion_rate=s.completion,
                shares=s.shares,
                saves=s.saves,
                follows=s.follows,
            )
        )
    return clip.id, post.id


@pytest.fixture
def st(tmp_path: Path) -> Store:
    return open_store(tmp_path / "x.db")


def seed_type_driven(st: Store, n: int) -> None:
    """Climbs clearly beat stops; everything else equal."""
    for i in range(n):
        climb = i % 2 == 0
        wob = (i * 7) % 5  # deterministic noise
        seed_post(
            st,
            i,
            Spec(
                kind="climb" if climb else "stop",
                views=(4000 if climb else 1500) + wob * 60,
                completion=(0.7 if climb else 0.4) + wob * 0.005,
                watch=(15.0 if climb else 6.0) + wob * 0.1,
                shares=(40 if climb else 5) + wob,
                saves=(60 if climb else 8) + wob,
                follows=(8 if climb else 1),
                days_ago=1 + (n - i) * 0.1,
            ),
        )


def seed_score_driven(st: Store, n: int) -> None:
    """Outcome follows visual_interest; telemetry and rider_reaction are unrelated."""
    for i in range(n):
        vi = ((i * 7) % 10) / 10 * 0.8 + 0.1
        tele = ((i * 3) % 10) / 10
        rr = ((i * 9) % 10) / 10
        seed_post(
            st,
            i,
            Spec(
                kind="climb",
                views=int(1000 + 4000 * vi),
                completion=0.3 + 0.5 * vi,
                watch=5 + 10 * vi,
                shares=int(5 + 40 * vi),
                saves=int(5 + 40 * vi),
                follows=int(1 + 8 * vi),
                features={"scores": {"visual_interest": vi, "rider_reaction": rr}},
                tele=tele,
                days_ago=1 + (n - i) * 0.1,
            ),
        )


# --- features ------------------------------------------------------------------------------


def test_length_bucket() -> None:
    assert [length_bucket(x) for x in (None, 0, 10, 15, 28, 44, 80)] == [
        None,
        None,
        "short",
        "short",
        "medium",
        "long",
        "xlong",
    ]


def test_note_features_signed_keywords() -> None:
    sig, sent = note_features(["Too long and boring", "need more face, great angle though"])
    assert sig == {"length": -1.0, "interest": -1.0, "face": 1.0, "angle": 1.0}
    assert -1 <= sent <= 1
    assert note_features([]) == ({}, 0.0)
    sig2, _ = note_features(["too long", "drags a bit"])
    assert sig2["length"] == -1.0  # clamped, not -2


def test_extract_and_encode(st: Store) -> None:
    feats = {
        "overlays": ["speed", "map"],
        "camera_path": {"road_share": 0.5, "rider": 0.2, "scenery_share": 0.3, "moves": 4},
        "face_share": 0.15,
        "scores": {"visual_interest": 0.4, "rider_reaction": 0.8},
        "experiment": {"name": "music_vs_natural", "arm": "music"},
    }
    cid, pid = seed_post(
        st,
        1,
        Spec(
            kind="fast_descent",
            dur=22,
            features=feats,
            spot="Alpine Dam",
            tags={"peak_speed_kmh": 64.0, "gain_m": 150.0, "avg_grade_pct": -6.0},
            notes=["too long, boring", "more face please"],
            trial=True,
            slot="lunch",
        ),
    )
    f = extract_for_clip(st, st.get_clip(cid), st.get_post(pid))
    assert f.content_type == "descent"
    assert (f.length_bucket, f.length_s) == ("medium", 22)
    assert f.overlays == ("map", "speed")
    assert (f.road_share, f.rider_share, f.scenery_share, f.camera_moves) == (0.5, 0.2, 0.3, 4)
    assert f.face_share == 0.15
    assert f.has_spot and f.spot == "Alpine Dam"
    assert (f.slot, f.weekday, f.is_trial) == ("lunch", "fri", True)  # NOW-3d = Friday
    assert (f.peak_speed_kmh, f.gain_m, f.grade_pct) == (64.0, 150.0, -6.0)
    assert f.telemetry_score == 0.6  # from the moment
    assert f.scores() == {"telemetry": 0.6, "visual_interest": 0.4, "rider_reaction": 0.8}
    assert f.note_signals == {"length": -1.0, "interest": -1.0, "face": 1.0}
    assert f.experiment == {"name": "music_vs_natural", "arm": "music"}

    enc = encode_features(f)
    assert enc["type=descent"] == 1 and enc["len=medium"] == 1
    assert enc["overlay=map"] == enc["overlay=speed"] == 1
    assert enc["spot"] == 1 and enc["trial"] == 1 and enc["slot=lunch"] == 1
    assert enc["note_length"] == -1 and enc["note_face"] == 1
    assert enc["peak_speed"] == pytest.approx(0.8)
    assert enc["cam_moves"] == 0.5

    df = encode_frame([f, extract_features(st.get_clip(cid))])
    assert list(df.index) == [cid, cid]
    assert df.loc[:, "trial"].tolist() == [1.0, 0.0]
    assert list(df.columns) == sorted(df.columns)


def test_extract_degrades_without_data(st: Store) -> None:
    st.add_ride(Ride(id="r", folder="f"))
    clip = st.add_clip("r")
    f = extract_features(clip)
    assert f.content_type == "scenic" and f.length_bucket is None and f.scores() == {}
    assert encode_features(f) == {"type=scenic": 1.0}
    keyframes = st.add_clip(
        "r", features={"camera_path": [1, 2, 3], "content_type": "fast_descent"}
    )
    f2 = extract_features(keyframes)
    assert f2.camera_moves == 2 and f2.content_type == "descent"


def test_scenic_override_for_high_visual_interest(st: Store) -> None:
    cid, _ = seed_post(
        st, 1, Spec(kind="stop", tele=0.2, features={"scores": {"visual_interest": 0.9}})
    )
    assert extract_for_clip(st, st.get_clip(cid)).content_type == "scenic"
    cid2, _ = seed_post(st, 2, Spec(kind="stop", tele=0.2))
    assert extract_for_clip(st, st.get_clip(cid2)).content_type == "stop"


# --- outcome -------------------------------------------------------------------------------


def test_outcome_orders_posts_and_handles_missing(st: Store) -> None:
    _, good = seed_post(st, 1, Spec(views=9000, completion=0.9, watch=20))
    _, mid = seed_post(st, 2, Spec(views=3000, completion=0.5, watch=10))
    _, bad = seed_post(st, 3, Spec(views=500, completion=0.2, watch=3))
    _, thin = seed_post(
        st, 4, Spec(views=4000, completion=None, watch=None, shares=None, saves=None, follows=None)
    )
    _, only1d = seed_post(st, 5, Spec(views=9500, completion=0.95, watch=21, buckets=("1d",)))
    _, nothing = seed_post(st, 6, Spec(buckets=()))
    out = compute_outcomes(load_post_metrics(st))
    s = {k: v.score for k, v in out.items()}
    assert s[good] is not None and s[mid] is not None and s[bad] is not None
    assert s[good] > s[mid] > s[bad]  # type: ignore[operator]
    assert out[thin].score is None  # views alone is 30% of the weight < 40% coverage
    assert out[thin].coverage == pytest.approx(0.3)
    assert out[nothing].score is None and out[nothing].buckets == ()
    assert out[only1d].buckets == ("1d",) and out[only1d].score is not None
    assert out[only1d].score > out[mid].score  # type: ignore[operator]


def test_outcome_single_post_is_zero_and_rates_need_views(st: Store) -> None:
    _, p = seed_post(st, 1, Spec())
    out = compute_outcomes(load_post_metrics(st))
    assert out[p].score == 0.0  # nothing to compare with
    _, q = seed_post(st, 2, Spec(views=None))
    out = compute_outcomes(load_post_metrics(st))
    assert "views" not in out[q].components and "shares" not in out[q].components
    assert "completion_rate" in out[q].components


def test_trial_posts_are_a_separate_cohort(st: Store) -> None:
    ids = [
        seed_post(st, i, Spec(views=1000 * (i + 1), completion=0.1 * (i + 1)))[1] for i in range(4)
    ]
    t1 = seed_post(st, 10, Spec(trial=True, views=50000, completion=0.9))
    t2 = seed_post(st, 11, Spec(trial=True, views=100, completion=0.1))
    items = load_post_metrics(st)
    cfg = OutcomeConfig()
    out = compute_outcomes(items, cfg)
    assert out[t1[1]].score is not None and out[t1[1]].score > 0 > out[t2[1]].score  # type: ignore[operator]
    targets = clip_targets(out, cfg)
    assert len(targets) == 4
    assert all(c not in targets for c in (t1[0], t2[0]))
    merged_cfg = OutcomeConfig(include_trial=True)
    merged = compute_outcomes(items, merged_cfg)
    assert t1[0] in clip_targets(merged, merged_cfg)
    assert merged[ids[0]].score != out[ids[0]].score  # one cohort changes the z-scores


# --- tuning --------------------------------------------------------------------------------


def test_tune_moves_weights_in_the_right_direction(st: Store) -> None:
    seed_type_driven(st, 30)
    res = tune_weights(st)
    assert res.updated and res.version is not None
    ranker = res.weights["ranker"]
    assert ranker["type=climb"] > 0.005
    assert ranker["type=stop"] < -0.005
    saved = st.current_weights()
    assert saved is not None and saved.version == res.version
    assert split_weights(saved.weights)[1]["type=climb"] == ranker["type=climb"]
    assert saved.reason == res.reason


def test_tune_reason_is_human_readable(st: Store) -> None:
    seed_type_driven(st, 30)
    res = tune_weights(st)
    assert res.reason.startswith("Auto-retune from 30 scored clips")
    assert "ranker type=climb" in res.reason and "averaged" in res.reason
    assert "trust 75%" in res.reason


def test_tune_scoring_blend_follows_visual_interest(st: Store) -> None:
    seed_score_driven(st, 30)
    res = tune_weights(st)
    scoring, _ = split_weights(res.weights)
    assert scoring["visual_interest"] > 0.36
    assert sum(scoring.values()) == pytest.approx(1.0, abs=1e-4)
    assert (
        max(
            abs(scoring[k] - v)
            for k, v in {"telemetry": 0.4, "visual_interest": 0.35, "rider_reaction": 0.25}.items()
        )
        <= 0.05 + 1e-9
    )
    # compatible with scoring.ScoringWeights.from_mapping (flat keys) and the nested form
    stored = st.current_weights()
    assert stored is not None
    for k, v in scoring.items():
        assert stored.weights[k] == pytest.approx(v)
    assert stored.weights["scoring"] == res.weights["scoring"]
    assert split_weights(stored.weights)[0] == scoring
    sw = ScoringWeights.from_mapping(stored.weights)
    assert (sw.telemetry, sw.visual_interest, sw.rider_reaction) == pytest.approx(
        (scoring["telemetry"], scoring["visual_interest"], scoring["rider_reaction"])
    )
    assert sw.visual_interest > 0.36


def test_tune_too_few_posts_changes_nothing(st: Store) -> None:
    seed_type_driven(st, 6)
    res = tune_weights(st)
    assert not res.updated and res.version is None and st.current_weights() is None
    assert "need at least 8" in res.reason


def test_shrinkage_few_samples_move_less_than_many(st: Store, tmp_path: Path) -> None:
    seed_type_driven(st, 10)
    small = tune_weights(st, save=False).weights["ranker"]["type=climb"]
    big_store = open_store(tmp_path / "big.db")
    seed_type_driven(big_store, 40)
    big = tune_weights(big_store, save=False).weights["ranker"]["type=climb"]
    assert 0 < small < big


def test_per_update_cap_and_repeated_updates(st: Store) -> None:
    seed_type_driven(st, 40)
    cfg = TuneConfig(max_ranker_step=0.004, max_scoring_step=0.01)
    first = tune_weights(st, cfg)
    assert abs(first.weights["ranker"]["type=climb"]) <= 0.004 + 1e-9
    assert all(abs(c.delta) <= 0.004 + 1e-9 for c in first.changes if c.group == "ranker")
    assert all(abs(c.delta) <= 0.01 + 1e-9 for c in first.changes if c.group == "scoring")
    second = tune_weights(st, cfg)
    assert second.weights["ranker"]["type=climb"] > first.weights["ranker"]["type=climb"]
    assert second.weights["ranker"]["type=climb"] <= 0.008 + 1e-9
    assert len(st.weights_history()) == 2


def test_features_with_little_support_are_not_moved(st: Store) -> None:
    seed_type_driven(st, 20)
    # a rare overlay on just two clips must not get a weight
    for cid in (1, 2):
        st.update_clip_features(cid, {"overlays": ["rare"]})
    res = tune_weights(st)
    assert "overlay=rare" not in res.weights["ranker"]


def test_rank_clip_and_rerank_preserve_manual_adjust(st: Store) -> None:
    st.add_ride(Ride(id="r", folder="f"))
    a = st.add_clip(
        "r", features={"content_type": "climb", "scores": {"visual_interest": 1.0}}, status="queued"
    )
    b = st.add_clip("r", features={"content_type": "stop"}, status="approved")
    c = st.add_clip("r", features={"content_type": "climb"}, status="rendered")
    st.adjust_rank(a.id, 0.5)
    st.save_weights(
        make_weights(
            {"telemetry": 0.0, "visual_interest": 1.0, "rider_reaction": 0.0},
            {"type=climb": 0.2, "type=stop": -0.1},
        ),
        "test",
    )
    f = extract_for_clip(st, st.get_clip(a.id))
    w = st.current_weights()
    assert w is not None
    assert rank_clip(f, w.weights) == pytest.approx(1.0 + 0.2)
    changes = rerank_queue(st)
    assert {x.clip_id for x in changes} == {a.id, b.id}  # rendered clip untouched
    ra, rb, rc = (st.get_clip(x.id) for x in (a, b, c))
    assert ra.rank_score == pytest.approx(1.2) and ra.rank_adjust == 0.5
    assert ra.rank == pytest.approx(1.7)
    assert rb.rank_score == pytest.approx(-0.1) and rc.rank_score == 0.0
    assert rerank_queue(st) == []  # idempotent


def test_rerank_skips_already_posted(st: Store) -> None:
    cid, _ = seed_post(st, 1, Spec())
    st.set_clip_status(cid, "approved")  # posted but (oddly) approved again
    st.set_rank_score(cid, 0.123)
    st.save_weights(make_weights({"telemetry": 1.0}, {}), "t")
    assert rerank_queue(st) == []
    assert st.get_clip(cid).rank_score == 0.123


# --- experiments ---------------------------------------------------------------------------


def seed_experiment(st: Store, per_arm: int, gap: bool = True, start: int = 100) -> None:
    for arm, base in (("natural", 1000), ("music", 3000 if gap else 1000)):
        for j in range(per_arm):
            seed_post(
                st,
                start + (0 if arm == "natural" else 50) + j,
                Spec(
                    trial=True,
                    views=base + j * 40,
                    completion=(0.7 if base > 1000 else 0.4) + j * 0.01,
                    watch=base / 200 + j * 0.2,
                    features={"experiment": {"name": "music_vs_natural", "arm": arm}},
                ),
            )


def test_experiment_detects_a_clear_difference(st: Store) -> None:
    seed_experiment(st, 6)
    (res,) = run_experiments(st)
    assert res.name == "music_vs_natural" and res.enough_data
    (cmp,) = res.comparisons
    assert cmp.baseline == "natural" and cmp.arm == "music"
    assert cmp.diff > 0 and cmp.ci_low > 0 and cmp.significant and cmp.welch_t > 2
    assert "music beats natural" in res.verdict


def test_experiment_not_enough_data(st: Store) -> None:
    seed_experiment(st, 2)
    (res,) = run_experiments(st)
    assert not res.enough_data and not res.comparisons
    assert res.verdict.startswith("Not enough data")
    assert "music (2/3)" in res.verdict


def test_experiment_no_clear_difference_and_one_arm() -> None:
    cfg = ExperimentConfig()
    same = compare_arms({"a": [0.1, -0.2, 0.0, 0.15], "b": [0.05, -0.1, 0.1, 0.0]}, cfg, "x")
    assert same.enough_data and "No clear difference" in same.verdict
    assert not any(c.significant for c in same.comparisons)
    one = compare_arms({"a": [1.0, 2.0, 3.0]}, cfg, "y")
    assert not one.enough_data and "two arms" in one.verdict


def test_experiment_counts_unscored_posts_as_pending(st: Store) -> None:
    seed_experiment(st, 3)
    seed_post(
        st,
        999,
        Spec(
            trial=True,
            buckets=(),
            features={"experiment": {"name": "music_vs_natural", "arm": "music"}},
        ),
    )
    (res,) = run_experiments(st)
    assert res.n_pending == 1


# --- report --------------------------------------------------------------------------------


def test_report_empty_store_renders(st: Store, tmp_path: Path) -> None:
    rep = build_weekly_report(st, NOW)
    md, html_text = render_markdown(rep), render_html(rep)
    assert "Nothing posted this week" in md and "Nothing posted this week" in html_text
    assert "No weights saved yet" in md
    assert "Nothing was posted this week" in " ".join(rep.suggestions)
    assert html_text.startswith("<!doctype html>") and "prefers-color-scheme" in html_text
    assert "<script" not in html_text
    mdp, htp = write_report(rep, tmp_path / "out" / "reports")
    assert mdp.name == "2026-11-02.md" and htp.name == "2026-11-02.html"
    assert mdp.read_text().startswith("# MarinReels weekly report")


def test_report_populated(st: Store, tmp_path: Path) -> None:
    seed_type_driven(st, 24)
    for i in range(24):  # spread the posts over slots and lengths
        st.update_clip_features(i + 1, {"overlays": ["map"]})
    seed_experiment(st, 4)
    seed_post(
        st,
        500,
        Spec(
            days_ago=1,
            spot="<script>alert(1)</script>",
            views=10,
            completion=0.01,
            watch=0.5,
            notes=["too long"],
            slot="evening",
            dur=50,
        ),
    )
    res = run_weekly(st, NOW, tmp_path / "reports")
    assert res.tune.updated
    md = res.markdown_path.read_text()
    html_text = res.html_path.read_text()
    for needle in (
        "## Posted this week",
        "## Top performers",
        "## Bottom performers",
        "## Ranking weights",
        "## Posting slot performance",
        "## Clip length vs completion",
        "## Experiments",
        "## Suggestions",
        "music_vs_natural",
        "ranker",
    ):
        assert needle in md or needle in html_text, needle
    assert "<svg" in html_text and "morning" in html_text and "xlong" in html_text
    assert "<script>alert" not in html_text and "&lt;script&gt;alert" in html_text
    rep = res.report
    assert rep.weights is not None and rep.weights.changed_this_week
    assert any(c[1] == "type=climb" and c[3] > 0 for c in rep.weights.changes)
    assert rep.top[0].row.outcome is not None and rep.bottom[0].row.outcome is not None
    assert rep.top[0].row.outcome > rep.bottom[0].row.outcome
    assert "climb" in rep.top[0].description
    assert len(rep.posts_this_week) >= 1
    assert any("Experiment 'music_vs_natural'" in s for s in rep.suggestions)
    assert any("climb" in s for s in rep.suggestions)  # content-type advice
    assert any("approved clip" in s for s in rep.suggestions)


def test_report_weight_diff_vs_previous_version(st: Store) -> None:
    st.save_weights(
        make_weights(
            {"telemetry": 0.4, "visual_interest": 0.35, "rider_reaction": 0.25},
            {"type=climb": 0.01},
        ),
        "v1",
    )
    st.save_weights(
        make_weights(
            {"telemetry": 0.3, "visual_interest": 0.45, "rider_reaction": 0.25},
            {"type=climb": 0.03},
        ),
        "v2 reason",
    )
    rep = build_weekly_report(st, NOW + timedelta(days=30))
    assert rep.weights is not None
    assert rep.weights.version == 2 and rep.weights.previous_version == 1
    assert not rep.weights.changed_this_week
    names = {(g, n): (o, nw) for g, n, o, nw in rep.weights.changes}
    assert names[("scoring", "visual_interest")] == pytest.approx((0.35, 0.45))
    assert names[("ranker", "type=climb")] == pytest.approx((0.01, 0.03))
    assert ("scoring", "rider_reaction") not in names
    assert "v2 reason" in render_markdown(rep)


def test_run_weekly_is_safe_on_empty_store(st: Store, tmp_path: Path) -> None:
    res = run_weekly(st, NOW, tmp_path / "r")
    assert not res.tune.updated and res.reranked == []
    assert res.html_path.exists() and res.markdown_path.exists()


def _linear_feats(n: int = 14) -> tuple[list[ClipFeatures], list[float]]:
    feats = [ClipFeatures(clip_id=i, face_share=(i % 7) / 7) for i in range(n)]
    y = [
        3.0 * f.face_share + 0.2 * ((i * 5) % 3 - 1)
        for i, f in enumerate(feats)
        if f.face_share is not None
    ]
    return feats, y


def test_ridge_huge_penalty_leaves_weights_unchanged() -> None:
    feats, y = _linear_feats()
    cfg = TuneConfig(
        prior_strength=1e9, full_trust_posts=1, max_ranker_step=10, max_ranker_weight=10
    )
    new, changes = fit_ranker(feats, y, {}, cfg)
    assert new == {} and changes == []


def test_ridge_tiny_penalty_matches_ols() -> None:
    feats, y = _linear_feats()
    cfg = TuneConfig(
        prior_strength=1e-9, full_trust_posts=1, max_ranker_step=10, max_ranker_weight=10
    )
    new, _ = fit_ranker(feats, y, {}, cfg)
    x = np.array([f.face_share for f in feats], dtype=float)
    slope = np.polyfit(x, np.array(y), 1)[0]
    assert new["face_share"] == pytest.approx(slope * cfg.rank_scale, abs=1e-4)


def test_zero_prior_strength_with_collinear_columns_does_not_crash(st: Store) -> None:
    seed_type_driven(st, 30)
    res = tune_weights(st, TuneConfig(prior_strength=0.0), save=False)
    assert res.updated and res.weights["ranker"]["type=climb"] > 0


def test_all_zero_scoring_weights_fall_back_to_defaults(st: Store) -> None:
    seed_score_driven(st, 30)
    feats = [extract_for_clip(st, c) for c in st.list_clips()]
    targets = clip_targets(compute_outcomes(load_post_metrics(st)))
    y = [targets[f.clip_id] for f in feats]
    zero = {"telemetry": 0.0, "visual_interest": 0.0, "rider_reaction": 0.0}
    new, _ = fit_scoring(feats, y, zero, TuneConfig())
    assert all(np.isfinite(v) for v in new.values())
    assert sum(new.values()) == pytest.approx(1.0, abs=1e-4)
    few, none = fit_scoring(feats[:3], y[:3], zero, TuneConfig())
    assert sum(few.values()) == pytest.approx(1.0) and none == []


def test_flagged_clip_ranks_below_identical_clean_clip(st: Store) -> None:
    st.add_ride(Ride(id="r", folder="f"))
    scores = {"scores": {"telemetry": 0.8, "visual_interest": 0.8, "rider_reaction": 0.8}}
    clean = st.add_clip("r", features=scores, status="queued")
    flagged = st.add_clip(
        "r", features={**scores, "flags": ["blur", "wind_noise"]}, status="queued"
    )
    st.save_weights(
        make_weights(
            {"telemetry": 1.0, "visual_interest": 1.0, "rider_reaction": 1.0}, {"type=scenic": 0.05}
        ),
        "t",
    )
    rerank_queue(st)
    a, b = st.get_clip(clean.id), st.get_clip(flagged.id)
    assert b.rank_score < a.rank_score
    assert a.rank_score == pytest.approx(0.85)
    assert b.rank_score == pytest.approx(0.8 * 0.6 * 0.85 + 0.05)
