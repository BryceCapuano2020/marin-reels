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
- Instagram UI safe zone (keep overlays out): top 220 px, bottom 420 px, right 140 px of the 1080×1920 frame.

## Rules

- No real ride data or credentials in git or CI. Tests that need ffmpeg generate media with `lavfi` sources (`testsrc2`, `sine`, `anoisesrc`); keep generated media tiny (low res, a few seconds).
- External services (Gemini, Instagram) sit behind a protocol with a fake; real calls only behind explicit CLI commands, keys from `.env`.
- `cli.py` subcommands are thin wrappers over library functions.
