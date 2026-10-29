"""Weekly report: what was posted, what worked, what changed and what to try next.

``build_weekly_report`` gathers plain data (:class:`Report`); ``render_markdown`` and
``render_html`` turn it into text. The HTML is one self-contained file (inline CSS with a
light/dark ``prefers-color-scheme`` theme, inline SVG bar charts). Suggestions are rule-based
and only fire when there is enough data behind them.
"""

from __future__ import annotations

import html
import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from marin_reels.learning.experiments import (
    ExperimentConfig,
    ExperimentResult,
    run_experiments,
)
from marin_reels.learning.features import ClipFeatures, extract_for_clip, length_bucket
from marin_reels.learning.outcome import (
    OutcomeConfig,
    PostOutcome,
    compute_outcomes,
    load_post_metrics,
)
from marin_reels.learning.tune import DEFAULT_SCORING, split_weights
from marin_reels.store import Metrics, Post, Store


@dataclass(frozen=True)
class ReportConfig:
    outcome: OutcomeConfig = field(default_factory=OutcomeConfig)
    experiments: ExperimentConfig = field(default_factory=ExperimentConfig)
    window_days: int = 7
    top_n: int = 3
    min_group_n: int = 3  # posts a slot / length / type needs before a suggestion cites it
    min_queue: int = 3  # approved-and-unposted clips below which we nag
    gap_for_advice: float = 0.3  # outcome-z gap between best and worst group to call it out


@dataclass(frozen=True)
class PostRow:
    post_id: int
    clip_id: int
    posted_at: datetime
    slot: str | None
    is_trial: bool
    length_s: float | None
    content_type: str
    views_1d: int | None
    views_7d: int | None
    avg_watch_s: float | None
    completion: float | None
    shares: int | None
    saves: int | None
    follows: int | None
    outcome: float | None
    permalink: str | None = None


@dataclass(frozen=True)
class Performer:
    row: PostRow
    description: str


@dataclass(frozen=True)
class GroupStat:
    label: str
    n: int
    mean_outcome: float | None
    mean_completion: float | None


@dataclass(frozen=True)
class WeightDiff:
    version: int
    created_at: datetime
    reason: str
    changed_this_week: bool
    previous_version: int | None
    changes: Sequence[tuple[str, str, float, float]]  # group, name, old, new


@dataclass(frozen=True)
class Report:
    now: datetime
    week_start: datetime
    posts_this_week: Sequence[PostRow]
    total_posts: int
    scored_posts: int
    avg_outcome_week: float | None
    top: Sequence[Performer]
    bottom: Sequence[Performer]
    weights: WeightDiff | None
    slots: Sequence[GroupStat]
    lengths: Sequence[GroupStat]
    types: Sequence[GroupStat]
    experiments: Sequence[ExperimentResult]
    suggestions: Sequence[str]
    queue_depth: int
    note: str = ""

    @property
    def title(self) -> str:
        return f"MarinReels weekly report - {self.now.date().isoformat()}"


# --- building ------------------------------------------------------------------------------


def _latest(ms: Sequence[Metrics]) -> Metrics | None:
    by = {m.age_bucket: m for m in ms}
    return by.get("7d") or by.get("1d")


def _row(
    post: Post, ms: Sequence[Metrics], feats: ClipFeatures, outcome: PostOutcome | None
) -> PostRow:
    by = {m.age_bucket: m for m in ms}
    last = _latest(ms)
    return PostRow(
        post_id=post.id,
        clip_id=post.clip_id,
        posted_at=post.posted_at,
        slot=post.slot,
        is_trial=post.is_trial,
        length_s=feats.length_s,
        content_type=feats.content_type,
        views_1d=by["1d"].views if "1d" in by else None,
        views_7d=by["7d"].views if "7d" in by else None,
        avg_watch_s=last.avg_watch_time_s if last else None,
        completion=last.completion_rate if last else None,
        shares=last.shares if last else None,
        saves=last.saves if last else None,
        follows=last.follows if last else None,
        outcome=outcome.score if outcome else None,
        permalink=post.permalink,
    )


def describe_features(f: ClipFeatures) -> str:
    bits = [f.content_type]
    if f.length_bucket:
        bits.append(f"{f.length_bucket} ({f.length_s:.0f}s)" if f.length_s else f.length_bucket)
    if f.overlays:
        bits.append("overlays: " + ", ".join(f.overlays))
    if f.face_share is not None:
        bits.append(f"face {f.face_share:.0%}")
    if f.camera_moves is not None:
        bits.append(f"{f.camera_moves} camera moves")
    if f.spot:
        bits.append(f"spot: {f.spot}")
    if f.peak_speed_kmh is not None:
        bits.append(f"peak {f.peak_speed_kmh:.0f} km/h")
    if f.gain_m is not None:
        bits.append(f"+{f.gain_m:.0f} m")
    if f.note_signals:
        bits.append(
            "notes: " + ", ".join(f"{k}{'+' if v > 0 else '-'}" for k, v in f.note_signals.items())
        )
    return " | ".join(bits)


def _mean(xs: Sequence[float]) -> float | None:
    return statistics.fmean(xs) if xs else None


def _group(rows: Sequence[PostRow], key: Callable[[PostRow], str | None]) -> list[GroupStat]:
    buckets: dict[str, list[PostRow]] = defaultdict(list)
    for r in rows:
        k = key(r)
        if k is not None:
            buckets[k].append(r)
    return [
        GroupStat(
            k,
            len(v),
            _mean([r.outcome for r in v if r.outcome is not None]),
            _mean([r.completion for r in v if r.completion is not None]),
        )
        for k, v in sorted(buckets.items())
    ]


def _length_label(r: PostRow) -> str | None:
    return length_bucket(r.length_s)


def weight_diff(store: Store, now: datetime, window_days: int) -> WeightDiff | None:
    hist = store.weights_history()
    if not hist:
        return None
    cur = hist[-1]
    prev = hist[-2] if len(hist) > 1 else None
    s1, r1 = split_weights(cur.weights)
    s0, r0 = split_weights(prev.weights) if prev else (dict(DEFAULT_SCORING), {})
    changes: list[tuple[str, str, float, float]] = []
    for group, a, b in (("scoring", s0, s1), ("ranker", r0, r1)):
        for k in sorted(set(a) | set(b)):
            old, new = a.get(k, 0.0), b.get(k, 0.0)
            if abs(new - old) >= 1e-5:
                changes.append((group, k, old, new))
    changes.sort(key=lambda c: -abs(c[3] - c[2]))
    return WeightDiff(
        cur.version,
        cur.created_at,
        cur.reason,
        cur.created_at >= now - timedelta(days=window_days),
        prev.version if prev else None,
        changes,
    )


def build_weekly_report(store: Store, now: datetime, cfg: ReportConfig | None = None) -> Report:
    cfg = cfg or ReportConfig()
    start = now - timedelta(days=cfg.window_days)
    items = load_post_metrics(store)
    outcomes = compute_outcomes(items, cfg.outcome)
    feats: dict[int, ClipFeatures] = {}
    rows: list[tuple[PostRow, ClipFeatures]] = []
    for post, ms in items:
        if post.clip_id not in feats:
            feats[post.clip_id] = extract_for_clip(store, store.get_clip(post.clip_id), post)
        rows.append(
            (_row(post, ms, feats[post.clip_id], outcomes.get(post.id)), feats[post.clip_id])
        )

    all_rows = [r for r, _ in rows]
    main = [r for r in all_rows if cfg.outcome.include_trial or not r.is_trial]
    week = [r for r in all_rows if start < r.posted_at <= now]
    scored = sorted(
        (x for x in rows if x[0].outcome is not None and x[0] in main),
        key=lambda x: -(x[0].outcome or 0.0),
    )
    k = cfg.top_n
    top = scored[:k]
    bottom = scored[max(k, len(scored) - k) :][::-1] if len(scored) > 1 else []

    def perf(x: tuple[PostRow, ClipFeatures]) -> Performer:
        return Performer(x[0], describe_features(x[1]))

    queue_depth = sum(
        1 for c in store.list_clips(status="approved") if c.id not in {p.clip_id for p, _ in items}
    )
    report = Report(
        now=now,
        week_start=start,
        posts_this_week=week,
        total_posts=len(all_rows),
        scored_posts=len(scored),
        avg_outcome_week=_mean([r.outcome for r in week if r.outcome is not None]),
        top=[perf(x) for x in top],
        bottom=[perf(x) for x in bottom],
        weights=weight_diff(store, now, cfg.window_days),
        slots=_group(main, lambda r: r.slot),
        lengths=_group(main, _length_label),
        types=_group(main, lambda r: r.content_type),
        experiments=run_experiments(store, cfg.experiments),
        suggestions=[],
        queue_depth=queue_depth,
    )
    sugg = make_suggestions(report, [f for _, f in rows], store, items, now, cfg)
    return Report(**{**report.__dict__, "suggestions": sugg})


def _best_worst(
    groups: Sequence[GroupStat], cfg: ReportConfig
) -> tuple[GroupStat, GroupStat] | None:
    ok = [g for g in groups if g.n >= cfg.min_group_n and g.mean_outcome is not None]
    if len(ok) < 2:
        return None
    ok.sort(key=lambda g: g.mean_outcome or 0.0)
    best, worst = ok[-1], ok[0]
    if (best.mean_outcome or 0.0) - (worst.mean_outcome or 0.0) < cfg.gap_for_advice:
        return None
    return best, worst


def make_suggestions(
    rep: Report,
    feats: Sequence[ClipFeatures],
    store: Store,
    items: Sequence[tuple[Post, Sequence[Metrics]]],
    now: datetime,
    cfg: ReportConfig,
) -> list[str]:
    out: list[str] = []
    if not rep.posts_this_week:
        out.append(
            "Nothing was posted this week. Check the queue, the daily job and the posting guard."
        )
    if rep.queue_depth < cfg.min_queue:
        out.append(
            f"Only {rep.queue_depth} approved clip(s) waiting. Approve more so the daily job "
            "never skips for an empty queue."
        )
    stale = [
        p
        for p, ms in items
        if now - p.posted_at > timedelta(days=2) and not any(m.age_bucket == "1d" for m in ms)
    ]
    if stale:
        out.append(
            f"{len(stale)} post(s) older than 2 days have no 1-day metrics. Check the Instagram "
            "token and the insights pull."
        )
    if rep.scored_posts < 8:
        out.append(
            f"Only {rep.scored_posts} post(s) have usable metrics, so the ranking weights barely "
            "move and every pattern below is a hint, not a finding. Keep posting and rotating "
            "slots."
        )
    if (bw := _best_worst(rep.slots, cfg)) is not None:
        out.append(
            f"Slot '{bw[0].label}' leads (mean outcome {bw[0].mean_outcome:+.2f}, n={bw[0].n}) "
            "over "
            f"'{bw[1].label}' ({bw[1].mean_outcome:+.2f}, n={bw[1].n}). Favour it once the "
            "rotation month is over."
        )
    if (bw := _best_worst(rep.lengths, cfg)) is not None:
        out.append(
            f"{bw[0].label} clips outperform {bw[1].label} ones ({bw[0].mean_outcome:+.2f} vs "
            f"{bw[1].mean_outcome:+.2f}); cut toward the {bw[0].label} length."
        )
    if (bw := _best_worst(rep.types, cfg)) is not None:
        out.append(
            f"'{bw[0].label}' content is working best ({bw[0].mean_outcome:+.2f}, n={bw[0].n}); "
            f"'{bw[1].label}' is weakest ({bw[1].mean_outcome:+.2f}, n={bw[1].n}). Pick more "
            f"{bw[0].label} moments."
        )
    comp = [
        (g.label, g.mean_completion)
        for g in rep.lengths
        if g.mean_completion is not None and g.n >= cfg.min_group_n
    ]
    if len(comp) >= 2:
        comp.sort(key=lambda x: x[1] or 0.0)
        if (comp[-1][1] or 0) - (comp[0][1] or 0) >= 0.1:
            out.append(
                f"Completion is {comp[-1][1]:.0%} for {comp[-1][0]} clips vs {comp[0][1]:.0%} for "
                f"{comp[0][0]}: viewers drop off in longer cuts."
            )

    def count(sig: str, sign: int) -> int:
        return sum(1 for f in feats if f.note_signals.get(sig, 0) * sign > 0)

    if count("length", -1) >= 2:
        out.append("Your notes say clips drag or run long; try tighter edits.")
    if count("face", 1) >= 2:
        out.append("You keep asking for more face time; raise the rider-view share.")
    if count("quality", -1) >= 2:
        out.append("Notes flag wind noise, blur or darkness; tighten the clip-quality filters.")
    for e in rep.experiments:
        if e.enough_data and any(c.significant for c in e.comparisons):
            out.append(f"Experiment '{e.name}': {e.verdict}")
        elif not e.enough_data:
            out.append(f"Experiment '{e.name}' needs more posts before a call ({e.verdict}).")
    if rep.weights and rep.weights.changed_this_week and rep.weights.changes:
        c = rep.weights.changes[0]
        out.append(
            f"Largest weight change this week: {c[0]} {c[1]} {c[2]:.3f} -> {c[3]:.3f}. "
            "Sanity-check the next ranked queue."
        )
    return out


# --- rendering -----------------------------------------------------------------------------


def _n(v: float | int | None, spec: str = "{:,.0f}") -> str:
    return "-" if v is None else spec.format(v)


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v:.0%}"


def _z(v: float | None) -> str:
    return "-" if v is None else f"{v:+.2f}"


def _md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _post_cells(r: PostRow) -> list[str]:
    slot = (r.slot or "-") + (" (trial)" if r.is_trial else "")
    length = "-" if r.length_s is None else f"{r.length_s:.0f}s"
    return [
        r.posted_at.strftime("%a %b %d"),
        f"#{r.clip_id}",
        slot,
        r.content_type,
        length,
        _n(r.views_1d),
        _n(r.views_7d),
        _n(r.avg_watch_s, "{:.1f}s"),
        _pct(r.completion),
        _n(r.shares),
        _n(r.saves),
        _n(r.follows),
        _z(r.outcome),
    ]


POST_HEADERS = [
    "Date",
    "Clip",
    "Slot",
    "Type",
    "Len",
    "Views 1d",
    "Views 7d",
    "Watch",
    "Compl.",
    "Shares",
    "Saves",
    "Follows",
    "Outcome",
]


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_md(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _group_rows(groups: Sequence[GroupStat]) -> list[list[str]]:
    return [[g.label, str(g.n), _z(g.mean_outcome), _pct(g.mean_completion)] for g in groups]


GROUP_HEADERS = ["Group", "Posts", "Mean outcome", "Mean completion"]


def _exp_rows(e: ExperimentResult) -> list[list[str]]:
    return [[a.arm, str(a.n), f"{a.mean:+.2f}", f"{a.sd:.2f}"] for a in e.arms]


def render_markdown(r: Report) -> str:
    out = [f"# {r.title}", ""]
    out.append(
        f"Window: {r.week_start.date()} to {r.now.date()}. {len(r.posts_this_week)} post(s) this "
        f"week, {r.total_posts} in total ({r.scored_posts} with usable metrics). "
        f"Approved clips waiting: {r.queue_depth}."
    )
    out += [
        "",
        "Outcome is a z-scored blend of views, watch time, completion, shares, saves and "
        "follows (0 = average post; +1 = one standard deviation better).",
        "",
    ]

    out += ["## Suggestions", ""]
    out += [f"- {s}" for s in r.suggestions] or ["- Nothing to suggest yet."]

    out += ["", "## Posted this week", ""]
    if r.posts_this_week:
        out.append(_md_table(POST_HEADERS, [_post_cells(p) for p in r.posts_this_week]))
    else:
        out.append("Nothing posted this week.")

    for title, perfs in (("Top performers", r.top), ("Bottom performers", r.bottom)):
        out += ["", f"## {title}", ""]
        if perfs:
            out += [
                f"- {p.row.posted_at:%b %d} clip #{p.row.clip_id}, outcome {_z(p.row.outcome)}: "
                f"{p.description}"
                for p in perfs
            ]
        else:
            out.append("Not enough scored posts yet.")

    out += ["", "## Ranking weights", ""]
    if r.weights is None:
        out.append("No weights saved yet; defaults in use.")
    else:
        w = r.weights
        when = "this week" if w.changed_this_week else f"on {w.created_at:%Y-%m-%d}"
        out.append(f"Version {w.version}, saved {when}.")
        out += ["", f"Why: {w.reason or 'no reason recorded'}", ""]
        if w.changes:
            out.append(
                _md_table(
                    ["Group", "Weight", "Old", "New", "Change"],
                    [
                        [g, n, f"{o:.3f}", f"{nw:.3f}", f"{nw - o:+.3f}"]
                        for g, n, o, nw in w.changes
                    ],
                )
            )
        else:
            out.append("No weight differs from the previous version.")

    out += ["", "## Posting slot performance", ""]
    out.append(_md_table(GROUP_HEADERS, _group_rows(r.slots)) if r.slots else "No slot data yet.")
    out += ["", "## Clip length vs completion", ""]
    out.append(
        _md_table(GROUP_HEADERS, _group_rows(r.lengths)) if r.lengths else "No length data yet."
    )
    out += ["", "## Content type", ""]
    out.append(_md_table(GROUP_HEADERS, _group_rows(r.types)) if r.types else "No data yet.")

    out += ["", "## Experiments", ""]
    if not r.experiments:
        out.append("No experiments with posts yet.")
    for e in r.experiments:
        out += [f"### {e.name}", "", e.verdict, ""]
        if e.arms:
            out.append(_md_table(["Arm", "Posts", "Mean outcome", "SD"], _exp_rows(e)))
        if e.n_pending:
            out += ["", f"{e.n_pending} post(s) still waiting for metrics."]
        out.append("")
    return "\n".join(out).rstrip() + "\n"


_CSS = """
:root{--bg:#fafaf7;--fg:#1c1c1a;--muted:#6b6b66;--card:#fff;--line:#e4e3dc;--pos:#2f7d4f;
--neg:#b4482f;--accent:#2b5fd9}
@media (prefers-color-scheme: dark){:root{--bg:#161614;--fg:#ececE6;--muted:#9a9a92;
--card:#1f1f1c;--line:#34342f;--pos:#5fbf84;--neg:#e0805f;--accent:#7aa2ff}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:1.5rem;margin:.2em 0}h2{font-size:1.15rem;margin:2em 0 .6em;
border-bottom:1px solid var(--line);padding-bottom:.25em}h3{font-size:1rem;margin:1.2em 0 .3em}
.sub,.muted{color:var(--muted)}
section{margin-bottom:8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px}
.stats{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}
.stat{flex:1 1 140px}.stat b{display:block;font-size:1.5rem}
.table-wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.88rem}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--muted);font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
ul{padding-left:1.2em}li{margin:.3em 0}
.pos{color:var(--pos)}.neg{color:var(--neg)}
svg{width:100%;height:auto;display:block;margin:8px 0}
svg text{fill:currentColor;font-size:12px}
.bar-pos{fill:var(--pos)}.bar-neg{fill:var(--neg)}.axis{stroke:var(--line)}
code{background:var(--card);padding:1px 4px;border-radius:4px}
"""


def svg_bars(items: Sequence[tuple[str, float | None, str]], title: str) -> str:
    """Horizontal bar chart; each item is (label, value, value text). Zero-centred, so negative
    values grow left in the "negative" colour."""
    rows = [(a, v, t) for a, v, t in items if v is not None and math.isfinite(v)]
    if not rows:
        return ""
    width, label_w, row_h, pad = 640, 130, 26, 6
    plot_w = width - label_w - 90
    peak = max(abs(v) for _, v, _ in rows) or 1.0
    has_neg = any(v < 0 for _, v, _ in rows)
    zero_x = label_w + (plot_w / 2 if has_neg else 0)
    scale = (plot_w / 2 if has_neg else plot_w) / peak
    height = row_h * len(rows) + pad * 2
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        f'<line class="axis" x1="{zero_x}" y1="0" x2="{zero_x}" y2="{height}"/>',
    ]
    for i, (label, v, text) in enumerate(rows):
        y = pad + i * row_h
        w = abs(v) * scale
        x = zero_x if v >= 0 else zero_x - w
        cls = "bar-pos" if v >= 0 else "bar-neg"
        parts.append(
            f'<text x="{label_w - 8}" y="{y + 15}" text-anchor="end">{html.escape(label)}</text>'
            f'<rect class="{cls}" x="{x:.1f}" y="{y + 3}" width="{max(w, 1):.1f}" '
            f'height="{row_h - 8}" rx="3"/>'
            f'<text x="{max(zero_x, x + w) + 6:.1f}" y="{y + 15}">{html.escape(text)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[str]], num_from: int = 1) -> str:
    e = html.escape
    head = "".join(
        f'<th class="{"num" if i >= num_from else ""}">{e(h)}</th>' for i, h in enumerate(headers)
    )
    body = "".join(
        "<tr>"
        + "".join(
            f'<td class="{"num" if i >= num_from else ""}">{e(c)}</td>' for i, c in enumerate(r)
        )
        + "</tr>"
        for r in rows
    )
    return (
        f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def _html_groups(groups: Sequence[GroupStat], what: str, empty: str) -> str:
    if not groups:
        return f"<p class='muted'>{html.escape(empty)}</p>"
    chart = svg_bars(
        [(g.label, g.mean_outcome, f"{_z(g.mean_outcome)} (n={g.n})") for g in groups],
        f"Mean outcome by {what}",
    )
    comp = svg_bars(
        [(g.label, g.mean_completion, f"{_pct(g.mean_completion)}") for g in groups],
        f"Mean completion by {what}",
    )
    return (
        "<p class='sub'>Mean outcome</p>"
        + chart
        + ("<p class='sub'>Mean completion</p>" + comp if comp else "")
        + _html_table(GROUP_HEADERS, _group_rows(groups))
    )


def render_html(r: Report) -> str:
    e = html.escape
    p: list[str] = []
    p.append(f"<h1>{e(r.title)}</h1>")
    p.append(
        f"<p class='sub'>Window {r.week_start.date()} to {r.now.date()}. Outcome is a z-scored "
        "blend of views, watch time, completion, shares, saves and follows (0 = average post).</p>"
    )
    stats = [
        ("Posts this week", str(len(r.posts_this_week))),
        ("Posts in total", str(r.total_posts)),
        ("With metrics", str(r.scored_posts)),
        ("Avg outcome (week)", _z(r.avg_outcome_week)),
        ("Approved waiting", str(r.queue_depth)),
    ]
    p.append(
        '<div class="stats">'
        + "".join(
            f'<div class="card stat"><span class="muted">{e(k)}</span><b>{e(v)}</b></div>'
            for k, v in stats
        )
        + "</div>"
    )

    p.append("<section><h2>Suggestions</h2><ul>")
    p += [f"<li>{e(s)}</li>" for s in r.suggestions] or [
        "<li class='muted'>Nothing to suggest yet.</li>"
    ]
    p.append("</ul></section>")

    p.append("<section><h2>Posted this week</h2>")
    if r.posts_this_week:
        p.append(_html_table(POST_HEADERS, [_post_cells(x) for x in r.posts_this_week], num_from=5))
    else:
        p.append("<p class='muted'>Nothing posted this week.</p>")
    p.append("</section>")

    for title, perfs in (("Top performers", r.top), ("Bottom performers", r.bottom)):
        p.append(f"<section><h2>{title}</h2>")
        if perfs:
            p.append("<ul>")
            for x in perfs:
                cls = "pos" if (x.row.outcome or 0) >= 0 else "neg"
                p.append(
                    f"<li><b class='{cls}'>{_z(x.row.outcome)}</b> clip #{x.row.clip_id}, "
                    f"{x.row.posted_at:%b %d}: <span class='muted'>{e(x.description)}</span></li>"
                )
            p.append("</ul>")
        else:
            p.append("<p class='muted'>Not enough scored posts yet.</p>")
        p.append("</section>")

    p.append("<section><h2>Ranking weights</h2>")
    if r.weights is None:
        p.append("<p class='muted'>No weights saved yet; defaults in use.</p>")
    else:
        w = r.weights
        when = "this week" if w.changed_this_week else f"on {w.created_at:%Y-%m-%d}"
        p.append(f"<p>Version {w.version}, saved {when}.</p>")
        p.append(f"<div class='card'><b>Why</b><br>{e(w.reason or 'no reason recorded')}</div>")
        if w.changes:
            p.append(
                svg_bars(
                    [(f"{g}: {n}", nw - o, f"{nw - o:+.3f}") for g, n, o, nw in w.changes[:12]],
                    "Weight changes",
                )
            )
            p.append(
                _html_table(
                    ["Group", "Weight", "Old", "New", "Change"],
                    [
                        [g, n, f"{o:.3f}", f"{nw:.3f}", f"{nw - o:+.3f}"]
                        for g, n, o, nw in w.changes
                    ],
                    num_from=2,
                )
            )
        else:
            p.append("<p class='muted'>No weight differs from the previous version.</p>")
    p.append("</section>")

    p.append("<section><h2>Posting slot performance</h2>")
    p.append(_html_groups(r.slots, "slot", "No slot data yet."))
    p.append("</section><section><h2>Clip length vs completion</h2>")
    p.append(_html_groups(r.lengths, "length", "No length data yet."))
    p.append("</section><section><h2>Content type</h2>")
    p.append(_html_groups(r.types, "content type", "No data yet."))
    p.append("</section><section><h2>Experiments</h2>")
    if not r.experiments:
        p.append("<p class='muted'>No experiments with posts yet.</p>")
    for ex in r.experiments:
        p.append(f"<h3>{e(ex.name)}</h3><p>{e(ex.verdict)}</p>")
        if ex.arms:
            p.append(_html_table(["Arm", "Posts", "Mean outcome", "SD"], _exp_rows(ex)))
        if ex.n_pending:
            p.append(f"<p class='muted'>{ex.n_pending} post(s) still waiting for metrics.</p>")
    p.append("</section>")

    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{e(r.title)}</title><style>{_CSS}</style></head><body><main>"
        + "".join(p)
        + "</main></body></html>\n"
    )


def write_report(report: Report, out_dir: Path | str) -> tuple[Path, Path]:
    """Write ``YYYY-MM-DD.md`` and ``.html`` into ``out_dir``; returns (md, html) paths."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    stem = report.now.date().isoformat()
    md, ht = d / f"{stem}.md", d / f"{stem}.html"
    md.write_text(render_markdown(report), encoding="utf-8")
    ht.write_text(render_html(report), encoding="utf-8")
    return md, ht


__all__: list[str] = [
    "GroupStat",
    "Performer",
    "PostRow",
    "Report",
    "ReportConfig",
    "WeightDiff",
    "build_weekly_report",
    "render_html",
    "render_markdown",
    "write_report",
]
