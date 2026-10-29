"""Command-line entry point (thin wrappers over the library)."""

import argparse
import json
import logging
import os
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import fitdecode

from marin_reels import gemini
from marin_reels.fit import FitRide, format_summary, load_fit
from marin_reels.moments import find_moments, format_moments_table
from marin_reels.paths import Paths, default_paths
from marin_reels.pipeline import (
    PipelineConfig,
    RideResult,
    build_sources,
    default_caption_writer,
    default_scorer,
    find_inputs,
    process_ride,
    render_moment,
    resolve_offsets,
)
from marin_reels.publish.job import ReelPublisher
from marin_reels.render import ENCODERS, RenderConfig
from marin_reels.store import Store, open_store


class CliError(RuntimeError):
    """A user-facing failure: printed as one line on stderr, exit code 1."""


def _load(path: Path) -> FitRide | None:
    """Load a .fit file; on failure print one line to stderr and return None."""
    try:
        return load_fit(path)
    except FileNotFoundError:
        print(f"error: file not found: {path}", file=sys.stderr)
    except fitdecode.FitError as exc:
        print(f"error: cannot read {path} as a .fit file: {exc}", file=sys.stderr)
    except OSError as exc:
        print(f"error: cannot read {path}: {exc.strerror or exc}", file=sys.stderr)
    return None


def _ride_dir(arg: Path, paths: Paths) -> Path:
    """A ride folder given as a path, or as a bare ride id under ``rides/``."""
    if arg.is_dir():
        return arg
    alt = paths.ride_dir(str(arg))
    if alt.is_dir():
        return alt
    raise CliError(f"ride folder not found: {arg}")


def resolve_encoder(fast: bool = False, env: Mapping[str, str] | None = None) -> str:
    """Video encoder: ``--fast`` means h264_videotoolbox (macOS only); else
    ``MARIN_REELS_ENCODER``; else libx264. CI and tests stay on libx264."""
    if fast:
        if sys.platform != "darwin":
            print("warning: --fast needs macOS VideoToolbox; using libx264", file=sys.stderr)
            return "libx264"
        return "h264_videotoolbox"
    name = (os.environ if env is None else env).get("MARIN_REELS_ENCODER", "").strip()
    if not name:
        return "libx264"
    if name not in ENCODERS:
        raise CliError(f"MARIN_REELS_ENCODER={name!r}: expected one of {', '.join(ENCODERS)}")
    return name


def _config(paths: Paths, fast: bool = False) -> PipelineConfig:
    return PipelineConfig(
        out_dir=paths.out, render=RenderConfig(video_encoder=resolve_encoder(fast))
    )


def _print_result(res: RideResult) -> None:
    print(res.message)
    for clip in res.clips:
        dur = clip.duration_s or 0.0
        print(f"  clip {clip.id}: {clip.render_path} ({dur:.0f}s, rank {clip.rank:.2f})")
    for p in res.planned:
        print(
            f"  would render {p.kind} (score {p.score:.2f}) from {p.video.name} "
            f"{p.start_s:.0f}s-{p.end_s:.0f}s"
        )
    for note in res.notes:
        print(f"  note: {note}")


def _cmd_ingest(args: argparse.Namespace, paths: Paths, store: Store) -> int:
    if args.timings:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ride_dir = _ride_dir(args.ride_dir, paths)
    _fit, videos = find_inputs(ride_dir)
    res = process_ride(
        ride_dir,
        store,
        _config(paths, args.fast),
        scorer=default_scorer(args.fake_ai),
        caption_writer=default_caption_writer(args.fake_ai),
        dry_run=args.dry_run,
        force=args.force,
        manual_offset_s=resolve_offsets(videos, args.offset),
    )
    _print_result(res)
    if args.timings:
        for name, secs in res.timings.items():
            print(f"  {name:<10} {secs:7.1f}s")
        print(f"  {'total':<10} {sum(res.timings.values()):7.1f}s")
    return 1 if res.status == "needs_sync" else 0


def _cmd_watch(args: argparse.Namespace, paths: Paths, store: Store) -> int:
    from marin_reels.ingest import watch

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print(f"watching {paths.rides} (Ctrl-C to stop)")
    try:
        watch(
            paths.rides,
            store,
            _config(paths),
            scorer=default_scorer(args.fake_ai),
            caption_writer=default_caption_writer(args.fake_ai),
        )
    except KeyboardInterrupt:
        print("stopped")
    return 0


def _cmd_sync(args: argparse.Namespace, paths: Paths, store: Store) -> int:
    ride_dir = _ride_dir(args.ride_dir, paths)
    fit_path, videos = find_inputs(ride_dir)
    if not videos:
        raise CliError(f"no video files in {ride_dir}")
    ride = load_fit(fit_path)
    cfg = _config(paths)
    syncs, _sources = build_sources(videos, ride, cfg, None, [])
    for video, res in zip(videos, syncs, strict=True):
        trusted = "ok" if res.confidence >= cfg.sync_threshold else "NOT TRUSTED"
        print(
            f"{video.name}: offset {res.offset_s:+.1f}s, confidence {res.confidence:.2f} "
            f"({res.method}, {trusted})"
        )
        for a in res.anchors:
            resid = "no edge found" if a.residual_s is None else f"residual {a.residual_s:+.1f}s"
            print(f"  anchor {a.kind} at video {a.video_t_s:.1f}s: {resid}")
        for n in res.notes:
            print(f"  note: {n}")
    return 0


def _cmd_render_moment(args: argparse.Namespace, paths: Paths, store: Store) -> int:
    ride_dir = _ride_dir(args.ride_dir, paths)
    out = args.out or paths.out / ride_dir.name / f"moment_{args.moment:02d}.mp4"
    _fit, videos = find_inputs(ride_dir)
    offsets = resolve_offsets(videos, args.offset)
    done = render_moment(ride_dir, args.moment, out, _config(paths), offsets)
    print(f"rendered {done}")
    return 0


def _cmd_review(args: argparse.Namespace, paths: Paths, store: Store) -> int:
    from marin_reels.review.app import serve

    print(f"review page: http://127.0.0.1:{args.port}/")
    store.close()
    serve(paths.db, paths.out, host="127.0.0.1", port=args.port)
    return 0


def _cmd_queue(args: argparse.Namespace, paths: Paths, store: Store) -> int:
    clips = [c for c in store.list_clips() if c.status in ("rendered", "queued", "approved")]
    if not clips:
        print("queue is empty")
        return 0
    for c in sorted(clips, key=lambda c: c.rank, reverse=True):
        preview = c.caption.replace("\n", " ")[:60]
        print(f"{c.id:>4}  {c.status:<9} {c.rank:5.2f}  {c.ride_id}  {preview}")
    return 0


def _instagram_client(paths: Paths) -> ReelPublisher:
    from marin_reels.publish.instagram import InstagramClient, InstagramError, load_credentials

    token_path = paths.home / "data" / "ig_token.json"
    try:
        creds = load_credentials(paths.home / ".env", token_path)
    except InstagramError as exc:
        raise CliError(f"cannot publish: {exc}") from exc
    return InstagramClient(creds, token_path=token_path)


def _cmd_post(args: argparse.Namespace, paths: Paths, store: Store) -> int:
    from marin_reels.publish.config import JobConfig
    from marin_reels.publish.job import run_daily

    client = None if args.dry_run else _instagram_client(paths)
    job = JobConfig(dry_run=args.dry_run, home=paths.out)
    res = run_daily(store, client, datetime.now(UTC), job)
    print(f"{res.action}: {res.reason}" + (f" ({res.detail})" if res.detail else ""))
    return 1 if res.alert else 0


def _cmd_pull_metrics(args: argparse.Namespace, paths: Paths, store: Store) -> int:
    from marin_reels.publish.job import pull_metrics

    client = None if args.dry_run else _instagram_client(paths)
    res = pull_metrics(store, client, datetime.now(UTC), dry_run=args.dry_run)
    print(f"recorded {len(res.recorded)}, pending {len(res.pending)}, errors {len(res.errors)}")
    return 1 if res.errors else 0


def _cmd_weekly(args: argparse.Namespace, paths: Paths, store: Store) -> int:
    from marin_reels.learning import LearningConfig, run_weekly

    res = run_weekly(
        store, datetime.now(UTC), paths.out / "reports", LearningConfig(), dry_run=args.dry_run
    )
    rep = res.report
    verb = "would write" if args.dry_run else "wrote"
    print(f"{verb} {res.markdown_path}")
    print(f"{verb} {res.html_path}")
    print(
        f"{len(rep.posts_this_week)} post(s) this week, {rep.total_posts} in total, "
        f"{rep.queue_depth} clip(s) queued. {res.tune.reason} "
        f"{len(res.reranked)} clip(s) reranked."
        + (f" Suggestions: {' '.join(rep.suggestions)}" if rep.suggestions else "")
    )
    return 0


def _cmd_schedule(args: argparse.Namespace, paths: Paths, store: Store) -> int:
    from marin_reels.publish import schedule
    from marin_reels.publish.config import ScheduleConfig

    cfg = ScheduleConfig()
    if args.action == "show":
        for kind, data in schedule.render_all(cfg, paths.home).items():
            print(f"# {schedule.plist_path(cfg, kind)}")
            print(data.decode())
    elif args.action == "install":
        for p in schedule.install(cfg, paths.home):
            print(f"installed {p}")
    else:
        removed = schedule.uninstall(cfg)
        print("\n".join(f"removed {p}" for p in removed) or "nothing installed")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="marin-reels")
    sub = parser.add_subparsers(dest="command")
    fit_summary = sub.add_parser("fit-summary", help="print a short summary of a .fit file")
    fit_summary.add_argument("path", type=Path, help="path to a .fit file")
    moments = sub.add_parser("moments", help="list candidate moments found in a .fit file")
    moments.add_argument("path", type=Path, help="path to a .fit file")
    moments.add_argument("--json", action="store_true", help="emit JSON instead of a table")

    ingest = sub.add_parser("ingest", help="process a ride folder into queued clips")
    ingest.add_argument("ride_dir", type=Path, help="ride folder (or ride id under rides/)")
    ingest.add_argument("--fake-ai", action="store_true", help="use the fake scorer (no Gemini)")
    ingest.add_argument(
        "--offset",
        action="append",
        default=[],
        metavar="[NAME=]SECONDS",
        help="manual sync offset; once per video (sorted order) or NAME=SECONDS",
    )
    ingest.add_argument("--force", action="store_true", help="rebuild clips (archives old ones)")
    ingest.add_argument("--dry-run", action="store_true", help="plan only; write nothing")
    ingest.add_argument(
        "--fast",
        action="store_true",
        help="use the macOS hardware encoder (h264_videotoolbox); slightly larger files",
    )
    ingest.add_argument("--timings", action="store_true", help="print per-stage wall times")

    watch = sub.add_parser("watch", help="watch rides/ and ingest new ride folders")
    watch.add_argument("--fake-ai", action="store_true")

    sync = sub.add_parser("sync", help="show per-video sync offsets (no render)")
    sync.add_argument("ride_dir", type=Path)

    rm = sub.add_parser("render-moment", help="one-off render of a moment for checking")
    rm.add_argument("ride_dir", type=Path)
    rm.add_argument("--moment", type=int, required=True, help="moment index (see `moments`)")
    rm.add_argument("--out", type=Path)
    rm.add_argument("--offset", action="append", default=[], metavar="[NAME=]SECONDS")

    review = sub.add_parser("review", help="serve the review page on 127.0.0.1")
    review.add_argument("--port", type=int, default=8765)

    sub.add_parser("queue", help="list clips waiting for review or posting")

    post = sub.add_parser("post", help="post the next approved clip (daily job)")
    post.add_argument("--dry-run", action="store_true")
    pm = sub.add_parser("pull-metrics", help="pull Instagram insights for posted clips")
    pm.add_argument("--dry-run", action="store_true")

    weekly = sub.add_parser("weekly", help="retune weights, rerank the queue, write the report")
    weekly.add_argument("--dry-run", action="store_true", help="compute and print; save nothing")

    sched = sub.add_parser("schedule", help="manage the launchd agents")
    sched.add_argument("action", choices=["install", "uninstall", "show"])
    return parser


_STORE_COMMANDS = {
    "ingest": _cmd_ingest,
    "watch": _cmd_watch,
    "sync": _cmd_sync,
    "render-moment": _cmd_render_moment,
    "review": _cmd_review,
    "queue": _cmd_queue,
    "post": _cmd_post,
    "pull-metrics": _cmd_pull_metrics,
    "weekly": _cmd_weekly,
    "schedule": _cmd_schedule,
}


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "fit-summary":
        ride = _load(args.path)
        if ride is None:
            return 1
        print(format_summary(ride))
        return 0
    if args.command == "moments":
        ride = _load(args.path)
        if ride is None:
            return 1
        found = find_moments(ride)
        if args.json:
            print(json.dumps([m.to_dict() for m in found], indent=2))
        else:
            print(format_moments_table(found))
        return 0
    handler = _STORE_COMMANDS.get(args.command)
    if handler is None:
        parser.print_help()
        return 0
    gemini.load_env()
    paths = default_paths()
    try:
        # a dry-run ingest on a fresh install must not create the database
        fresh_dry = args.command == "ingest" and args.dry_run and not paths.db.exists()
        store = open_store(":memory:" if fresh_dry else paths.db)
        try:
            return handler(args, paths, store)
        finally:
            store.close()
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # one line on stderr, exit 1
        print(f"error: {exc}", file=sys.stderr)
        return 1
