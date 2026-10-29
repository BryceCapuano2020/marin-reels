# Architecture

Module map and the contracts between stages. Workers build to these interfaces; change them here first (in the same PR) if a contract has to move.

## Layout

```
$MARIN_REELS_HOME (default: current dir)       # see marin_reels.paths
  rides/<ride_id>/ride.fit                      # input, gitignored
  rides/<ride_id>/video.mp4                     # stabilized 360 equirectangular export (2:1)
  out/<ride_id>/...                             # renders, previews, overlay tracks (gitignored)
  data/marin_reels.db                           # SQLite store (gitignored)
```

`ride_id` is the ride folder name (e.g. `2026-10-27-fat-cake`).

## Stages and modules

| Stage | Module | Contract |
| --- | --- | --- |
| Telemetry | `fit.py` | `load_fit(path) -> FitRide` (`.data` DataFrame, native rows, UTC timestamps) |
| Moments | `moments.py` | `find_moments(ride) -> list[Moment]`; `Moment.to_dict()` is JSON-safe |
| Sync | `sync.py` | `estimate_offset(video, ride) -> SyncResult(offset_s, confidence, method)` where `fit_utc = video_start_utc + video_t + offset_s` |
| Render | `render.py`, `audio.py` | `render_clip(ClipSpec) -> Path`: cut, reframe 360 → 9:16, composite overlay track, clean audio, export |
| Overlays | `overlays/` | `render_overlay_track(ride, start_utc, end_utc, out_path, fps=30, size=(1080, 1920)) -> Path`: transparent video (alpha) with the same duration/fps as the clip |
| Store | `store.py` | SQLite via stdlib `sqlite3`: rides, moments, clips, posts, metrics, notes |
| Review | `review/` | local web page over the store: preview, approve/reject, edit caption, notes |
| Scoring | `scoring.py` | `make_previews(video, start_s, end_s, out_dir) -> (front, rider)`; `Scorer.score(ScoringInput) -> ScoreResult` (Gemini behind a protocol; `FakeScorer` in tests); `overall_score(telemetry, result, config)` |
| Director | `director.py` | `default_director(moment) -> list[CameraKeyframe]` (no Gemini); `camera_path_from_suggestions(result)` (also in `scoring`) rate-limits Gemini's view suggestions |
| Captions | `captions.py` | `CaptionWriter.draft(CaptionContext) -> CaptionDraft` (Gemini with template fallback; fake in tests); `load_style_examples(store)` for few-shot |
| Gemini plumbing | `gemini.py` | shared config (model, prices), retries, cost logging; key from `GEMINI_API_KEY` |
| Publish | `publish/` | Instagram Graph API client + daily job (daily guard, slot rotation, skip on empty queue); `--dry-run` |
| Learning | `learning/` | `run_weekly(store, now, out_dir)`: ridge-shrunk weight retune (`save_weights`: nested `scoring` + `ranker`, flat scoring keys mirrored), `rerank_queue`, trial-experiment comparison, weekly Markdown/HTML report; feature schema in `learning/features.py` |

### Render conventions

- Output: 1080×1920, 30 fps, H.264 (yuv420p, `+faststart`), AAC 48 kHz, loudness ≈ −14 LUFS, < 90 s.
- Reframing uses ffmpeg's `v360` filter (equirect → flat). A camera path is a list of keyframes `(t_s, yaw_deg, pitch_deg, fov_deg)`; milestone 2 uses a single fixed keyframe.
- Encoder: `libx264` (CRF 20, medium) by default; opt in to macOS `h264_videotoolbox` (14 Mb/s, `-allow_sw 1`) with `ingest --fast` or `MARIN_REELS_ENCODER=h264_videotoolbox`. CI/tests stay on libx264.
- Perf: every runtime `v360` command (sendcmd) rebuilds its remap tables (~60 ms at 1080x1920), so `sendcmd_script` emits only what moved; held views cost nothing. `ingest --timings` prints per-stage wall times. Scorers with `needs_previews = False` (FakeScorer) skip the preview cuts.
- Instagram UI safe zone (keep overlays out): top 220 px, bottom 420 px, right 140 px of the 1080×1920 frame.

## Rules

- No real ride data or credentials in git or CI. Tests that need ffmpeg generate media with `lavfi` sources (`testsrc2`, `sine`, `anoisesrc`); keep generated media tiny (low res, a few seconds).
- External services (Gemini, Instagram) sit behind a protocol with a fake; real calls only behind explicit CLI commands, keys from `.env`.
- `cli.py` subcommands are thin wrappers over library functions.

## Pipeline and CLI

`pipeline.process_ride(ride_dir, store, config, *, scorer, caption_writer, dry_run, force, manual_offset_s)` runs a `rides/<ride_id>/` folder (one `.fit`, zero or more `.mp4/.mov/.m4v` exports): load + summarize -> store ride and moments -> sync each video (`estimate_offsets`; below the confidence threshold the ride becomes `needs_sync` and stops, retry with `ingest --offset S`) -> map moment windows onto footage (`fit_utc = video_start_utc + video_t + offset_s`, clamped to file bounds, uncovered moments dropped) -> top N non-overlapping candidates by moment score -> score (Gemini / fake / telemetry only) -> sort by `overall_score` -> for each until K clips are kept: wind check (too windy: drop, try the next), camera path (Gemini suggestions or default director, trimmed to the scorer's best sub-window), overlay track, render, thumbnail (frame at the peak), caption -> `store.add_clip(status="queued")`. Ride statuses: `processed`, `needs_sync`, `no_footage`. No video at all stores the ride and moments and reports "no footage".

Idempotency: a ride with any clip rows is skipped. `--force` archives the old clips (status `rejected` plus a `[pipeline] superseded` note; `posted` clips untouched) and rebuilds. `--dry-run` writes nothing and renders/scores nothing.

Clip `render_path` / `thumbnail_path` are relative to `paths.out` (review media root, publish `JobConfig.home`).

### Clip `features` JSON (read by the learning loop)

```json
{
  "content_type": "descent|climb|scenic|data|stop|spot",   // fast_descent->descent, climb/steep_climb->climb,
                                                           // summit->scenic, power_spike/hr_peak->data
  "kind": "fast_descent",                                  // the moment kind
  "overlays": ["speed", "grade"],                          // widget names from overlays.plan_overlays
  "camera_path": {"road_share": 0.7, "rider_share": 0.2, "scenery_share": 0.1, "moves": 2},
  "face_share": 0.2,                                       // == rider_share
  "spot": "Hawk Hill",                                     // or null
  "scores": {"telemetry": 0.8, "visual_interest": 0.6, "rider_reaction": 0.4},  // Gemini keys omitted when unscored
  "trial": false,
  "flags": ["wind_noise"],                                 // ScoreResult.flags; [] when unscored. "wind_noise" is
                                                           // also added when wind_ratio > PipelineConfig.wind_warn_ratio (0.7)
  "audio": {"wind_ratio": 0.42},
  "source": {"video": "export.mp4", "start_s": 12.0, "end_s": 40.0},   // video-relative
  "sync": {"offset_s": 0.5, "confidence": 0.9},
  "moment": {"kind": "fast_descent", "tags": {...}, "spot": null, "score": 0.7}  // snapshot; survives ingest --force
}
```

### CLI

`ingest <ride_dir|ride_id> [--fake-ai] [--offset S] [--force] [--dry-run] [--fast] [--timings]`, `watch [--fake-ai]` (polling; run in a terminal or under launchd), `sync <ride_dir>`, `render-moment <ride_dir> --moment N [--out P]`, `review [--port 8765]`, `queue`, `post [--dry-run]`, `pull-metrics [--dry-run]`, `schedule install|uninstall|show`. All use `MARIN_REELS_HOME`; errors are one line on stderr with exit 1. Scorer choice: `--fake-ai` -> `FakeScorer`, else `GEMINI_API_KEY` -> `GeminiScorer`, else telemetry only.
