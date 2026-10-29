import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from marin_reels import pipeline
from marin_reels.captions import FakeCaptionWriter
from marin_reels.fit import FitRide, RideMetadata, records_to_frame
from marin_reels.ingest import WatchConfig, Watcher
from marin_reels.overlays import render_overlay_track
from marin_reels.pipeline import (
    PipelineConfig,
    PipelineError,
    camera_shares,
    process_ride,
    select_candidates,
    trim_path,
)
from marin_reels.render import CameraKeyframe, ClipSpec, RenderConfig, probe, render_clip
from marin_reels.scoring import FakeScorer, make_previews_clamped
from marin_reels.store import Store, open_store
from marin_reels.sync import ffmpeg_available

pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg/ffprobe not installed")

T0 = datetime(2026, 5, 1, 17, 0, 0, tzinfo=UTC)
PATTERN = [(True, 12), (False, 12), (True, 16), (False, 15), (True, 15), (False, 7), (True, 13)]
VIDEO_LEN = sum(s for _, s in PATTERN)
TRUE_START_S = 40
RIDE_LEN = 170
FPS = 10
FAST = 16.0  # m/s, 57.6 km/h: every moving stretch is a fast descent


def make_ride() -> FitRide:
    moving_at: dict[int, bool] = {}
    t = TRUE_START_S
    for moving, secs in PATTERN:
        for _ in range(secs):
            moving_at[t] = moving
            t += 1
    recs = []
    for s in range(RIDE_LEN):
        if moving_at.get(s, True):
            fast = s in moving_at
            recs.append(
                {
                    "timestamp": T0 + timedelta(seconds=s),
                    "enhanced_speed": FAST if fast else 6.0,
                    "distance": s * 8.0,
                }
            )
    df = records_to_frame(recs)
    meta = RideMetadata(T0, float(RIDE_LEN), None, None, None, None, None, None, len(df))
    return FitRide(df, meta)


def build_video(out: Path, created: datetime | None, still: bool = False) -> Path:
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if still:
        cmd += ["-f", "lavfi", "-i", "color=c=gray:s=640x320:r=10:d=20"]
        cmd += ["-f", "lavfi", "-i", "sine=f=440:d=20"]
        cmd += ["-map", "0:v", "-map", "1:a", "-shortest"]
    else:
        parts, labels = [], []
        for i, (moving, secs) in enumerate(PATTERN):
            d = secs if moving else 0.1
            cmd += ["-f", "lavfi", "-i", f"testsrc2=s=640x320:r={FPS}:d={d}"]
            if moving:
                parts.append(f"[{i}:v]setpts=PTS-STARTPTS[s{i}]")
            else:
                parts.append(
                    f"[{i}:v]tpad=stop_mode=clone:stop_duration={secs},fps={FPS},"
                    f"trim=duration={secs},setpts=PTS-STARTPTS[s{i}]"
                )
            labels.append(f"[s{i}]")
        graph = ";".join(parts) + f";{''.join(labels)}concat=n={len(PATTERN)}:v=1[v]"
        cmd += ["-f", "lavfi", "-i", f"sine=f=440:d={VIDEO_LEN}"]
        cmd += ["-filter_complex", graph, "-map", "[v]", "-map", f"{len(PATTERN)}:a"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "30", "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "aac"]
    if created is not None:
        cmd += ["-metadata", f"creation_time={created.strftime('%Y-%m-%dT%H:%M:%SZ')}"]
    subprocess.run([*cmd, str(out)], check=True)
    return out


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_video(
        tmp_path_factory.mktemp("vid") / "base.mp4", T0 + timedelta(seconds=TRUE_START_S)
    )


@pytest.fixture(scope="module")
def still_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_video(
        tmp_path_factory.mktemp("still") / "still.mp4", T0 + timedelta(seconds=TRUE_START_S), True
    )


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return open_store(tmp_path / "db.sqlite")


@pytest.fixture(autouse=True)
def patched_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    ride = make_ride()
    monkeypatch.setattr(pipeline, "load_fit", lambda _p: ride)


def make_folder(root: Path, name: str, video: Path | None) -> Path:
    folder = root / "rides" / name
    folder.mkdir(parents=True)
    (folder / "ride.fit").write_bytes(b"not a real fit file")
    if video is not None:
        shutil.copy(video, folder / "export.mp4")
    return folder


def cfg(tmp_path: Path, **kw: object) -> PipelineConfig:
    return PipelineConfig(
        out_dir=tmp_path / "out",
        render=RenderConfig(width=108, height=192, preset="ultrafast", crf=32),
        **kw,  # type: ignore[arg-type]
    )


def run(folder: Path, store: Store, config: PipelineConfig, **kw: object) -> pipeline.RideResult:
    return process_ride(
        folder,
        store,
        config,
        scorer=kw.pop("scorer", FakeScorer()),  # type: ignore[arg-type]
        caption_writer=FakeCaptionWriter(),
        **kw,  # type: ignore[arg-type]
    )


# ---- pure helpers ----


def kf(t: float, yaw: float) -> CameraKeyframe:
    return CameraKeyframe(t, yaw, 0.0, 100.0)


def test_trim_path_rebases_and_interpolates() -> None:
    path = [kf(0, 0), kf(10, 90), kf(20, 90)]
    out = trim_path(path, 5.0, 15.0)
    assert out[0].t_s == 0 and out[-1].t_s == 10
    assert out[0].yaw_deg == pytest.approx(45.0)
    assert [k.t_s for k in out] == sorted(k.t_s for k in out)


def test_camera_shares() -> None:
    s = camera_shares([kf(0, 0), kf(5, 0), kf(5.1, 180), kf(10, 180)], 10.0)
    assert s["road_share"] == pytest.approx(0.5, abs=0.06)
    assert s["rider_share"] == pytest.approx(0.5, abs=0.06)
    assert s["moves"] >= 1
    assert set(s) == {"road_share", "rider_share", "scenery_share", "moves"}


def test_select_candidates_drops_overlaps() -> None:
    ride = make_ride()
    from marin_reels.moments import find_moments

    moments = find_moments(ride)
    assert len(moments) >= 3
    src = pipeline._Source(Path("v.mp4"), T0, 0.0, 1.0, 1000.0)
    cands = pipeline.map_moments(moments, [src], 1.0)
    chosen = select_candidates(cands, 8)
    for i, a in enumerate(chosen):
        for b in chosen[i + 1 :]:
            assert not (a.moment.start < b.moment.end and b.moment.start < a.moment.end)


# ---- end to end ----


def test_end_to_end(tmp_path: Path, store: Store, video: Path) -> None:
    folder = make_folder(tmp_path, "ride-a", video)
    res = run(folder, store, cfg(tmp_path, clips_per_ride=2))
    assert res.status == "processed", res.message + str(res.notes)
    assert len(res.clips) == 2
    assert store.get_ride("ride-a").status == "processed"
    assert store.get_ride("ride-a").sync_confidence is not None
    out = tmp_path / "out"
    for clip in store.list_clips(ride_id="ride-a"):
        assert clip.status == "queued"
        assert clip.render_path and (out / clip.render_path).exists()
        assert clip.thumbnail_path and (out / clip.thumbnail_path).stat().st_size > 0
        assert clip.caption_draft
        assert clip.duration_s and clip.duration_s < 90
        assert probe(out / clip.render_path).width == 108
        f = clip.features
        assert set(f) == {
            "content_type", "kind", "overlays", "camera_path", "face_share", "spot",
            "scores", "trial", "flags", "audio", "source", "sync", "moment",
        }  # fmt: skip
        assert f["content_type"] == "descent" and f["kind"] == "fast_descent"
        assert set(f["camera_path"]) == {"road_share", "rider_share", "scenery_share", "moves"}
        assert f["face_share"] == f["camera_path"]["rider_share"]
        assert set(f["scores"]) == {"telemetry", "visual_interest", "rider_reaction"}
        assert f["trial"] is False and f["flags"] == []
        assert "wind_ratio" in f["audio"]
        assert f["source"]["video"] == "export.mp4"
        assert abs(f["sync"]["offset_s"]) < 3 and f["sync"]["confidence"] > 0.4
        assert isinstance(f["overlays"], list)
    assert not (out / "ride-a" / "work").exists()


def test_telemetry_only_and_idempotent_and_force(tmp_path: Path, store: Store, video: Path) -> None:
    folder = make_folder(tmp_path, "ride-b", video)
    config = cfg(tmp_path, clips_per_ride=1)
    first = run(folder, store, config, scorer=None)
    assert len(first.clips) == 1
    assert set(first.clips[0].features["scores"]) == {"telemetry"}
    again = run(folder, store, config, scorer=None)
    assert again.status == "skipped"
    assert len(store.list_clips(ride_id="ride-b")) == 1
    forced = run(folder, store, config, scorer=None, force=True)
    assert len(forced.clips) == 1
    clips = store.list_clips(ride_id="ride-b")
    assert sorted(c.status for c in clips) == ["queued", "rejected"]
    old = next(c for c in clips if c.status == "rejected")
    assert "superseded" in store.list_notes(old.id)[0].body


def test_windy_clip_is_replaced(
    tmp_path: Path, store: Store, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = make_folder(tmp_path, "ride-c", video)
    calls: list[float] = []

    def windy_first(_p: Path, start: float, _e: float, _c: object = None) -> float:
        calls.append(start)
        return 0.99 if len(calls) == 1 else 0.75

    monkeypatch.setattr(pipeline, "measure_wind_noise", windy_first)
    res = run(folder, store, cfg(tmp_path, clips_per_ride=1))
    assert res.windy_dropped == 1
    assert len(res.clips) == 1
    assert len(calls) == 2
    # second clip is above the warning threshold but under the drop threshold
    assert res.clips[0].features["flags"] == ["wind_noise"]


def test_needs_sync(tmp_path: Path, store: Store, still_video: Path) -> None:
    folder = make_folder(tmp_path, "ride-d", still_video)
    res = run(folder, store, cfg(tmp_path))
    assert res.status == "needs_sync"
    assert "--offset" in res.message
    assert store.get_ride("ride-d").status == "needs_sync"
    assert store.list_clips(ride_id="ride-d") == []
    assert not (tmp_path / "out" / "ride-d").exists()


def test_manual_offset_bypasses_sync(tmp_path: Path, store: Store, still_video: Path) -> None:
    folder = make_folder(tmp_path, "ride-e", still_video)
    res = run(folder, store, cfg(tmp_path, clips_per_ride=1), manual_offset_s=0.0)
    assert res.status == "processed", res.notes
    assert res.clips[0].features["sync"] == {"offset_s": 0.0, "confidence": 1.0}


def test_no_footage(tmp_path: Path, store: Store) -> None:
    folder = make_folder(tmp_path, "ride-f", None)
    res = run(folder, store, cfg(tmp_path))
    assert res.status == "no_footage"
    assert "no footage" in res.message
    assert store.get_ride("ride-f").status == "no_footage"
    assert len(store.list_moments("ride-f")) == res.moments > 0
    assert store.list_clips() == []


def test_dry_run_writes_nothing(tmp_path: Path, store: Store, video: Path) -> None:
    folder = make_folder(tmp_path, "ride-g", video)
    res = run(folder, store, cfg(tmp_path), dry_run=True)
    assert res.status == "dry_run" and res.planned
    assert store.list_rides() == []
    assert not (tmp_path / "out").exists()


def test_missing_fit(tmp_path: Path, store: Store) -> None:
    empty = tmp_path / "rides" / "x"
    empty.mkdir(parents=True)
    with pytest.raises(PipelineError, match="no .fit"):
        run(empty, store, cfg(tmp_path))


# ---- watcher ----


def test_watcher_waits_for_stable_folder(tmp_path: Path, store: Store) -> None:
    folder = make_folder(tmp_path, "ride-w", None)
    now = [0.0]
    w = Watcher(
        tmp_path / "rides",
        store,
        cfg(tmp_path),
        None,
        FakeCaptionWriter(),
        WatchConfig(poll_s=1, stable_s=30),
        clock=lambda: now[0],
    )
    assert w.poll_once() == []  # first sighting
    now[0] = 10
    assert w.poll_once() == []  # stable, but not for long enough
    (folder / "more.mp4").write_bytes(b"x")  # still being copied
    now[0] = 45
    assert w.poll_once() == []
    now[0] = 80
    done = w.poll_once()
    assert [r.ride_id for r in done] == ["ride-w"]
    now[0] = 200
    assert w.poll_once() == []  # already processed


# ---- review fixes ----


def test_trim_path_keeps_pan_without_interior_keyframes() -> None:
    out = trim_path([kf(0, 0), kf(10, 90)], 0.0, 10.0)
    assert [k.t_s for k in out] == [0.0, 10.0]
    assert out[-1].yaw_deg == pytest.approx(90.0)


def test_resolve_offsets(tmp_path: Path) -> None:
    vids = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
    assert pipeline.resolve_offsets(vids, []) is None
    assert pipeline.resolve_offsets(vids, ["1", "2.5"]) == {"a.mp4": 1.0, "b.mp4": 2.5}
    assert pipeline.resolve_offsets(vids, ["b.mp4=3"]) == {"b.mp4": 3.0}
    assert pipeline.resolve_offsets(vids[:1], ["4"]) == {"a.mp4": 4.0}
    with pytest.raises(PipelineError, match="one --offset per video"):
        pipeline.resolve_offsets(vids, ["1"])
    with pytest.raises(PipelineError, match="unknown video"):
        pipeline.resolve_offsets(vids, ["c.mp4=1"])
    with pytest.raises(PipelineError, match="bad --offset"):
        pipeline.resolve_offsets(vids, ["x"])


@pytest.fixture(scope="module")
def early_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # camera clock 10 s early: metadata says the video started 10 s before it really did
    return build_video(
        tmp_path_factory.mktemp("early") / "early.mp4", T0 + timedelta(seconds=TRUE_START_S - 10)
    )


def test_nonzero_offset_window_alignment(
    tmp_path: Path, store: Store, early_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = make_folder(tmp_path, "ride-o", early_video)
    overlay_calls: list[tuple[datetime, datetime]] = []
    specs: list[ClipSpec] = []
    real_overlay, real_render = render_overlay_track, render_clip

    def overlay(ride: FitRide, start: datetime, end: datetime, *a: object, **k: object) -> Path:
        overlay_calls.append((start, end))
        return real_overlay(ride, start, end, *a, **k)  # type: ignore[arg-type]

    def render(spec: ClipSpec) -> Path:
        specs.append(spec)
        return real_render(spec)

    monkeypatch.setattr(pipeline, "render_overlay_track", overlay)
    monkeypatch.setattr(pipeline, "render_clip", render)
    res = run(folder, store, cfg(tmp_path, clips_per_ride=2), scorer=None)
    assert res.status == "processed", res.notes
    assert len(res.clips) == len(specs) == len(overlay_calls) == 2
    true_start = T0 + timedelta(seconds=TRUE_START_S)
    for clip, spec, (o_start, o_end) in zip(res.clips, specs, overlay_calls, strict=True):
        assert clip.features["sync"]["offset_s"] == pytest.approx(10.0, abs=1.0)
        m = store.get_moment(clip.moment_id or 0)
        expected = max((m.start - true_start).total_seconds(), 0.0)
        assert spec.source_start_s == pytest.approx(expected, abs=0.5)
        # overlay covers exactly the rendered window, in fit time
        assert (o_end - o_start).total_seconds() == pytest.approx(spec.duration_s, abs=0.01)
        assert (o_start - true_start).total_seconds() == pytest.approx(spec.source_start_s, abs=0.5)


def test_force_keeps_posted_clip_features(tmp_path: Path, store: Store, video: Path) -> None:
    folder = make_folder(tmp_path, "ride-p", video)
    config = cfg(tmp_path, clips_per_ride=1)
    first = run(folder, store, config)
    clip = first.clips[0]
    assert clip.features["moment"]["kind"] == "fast_descent"
    store.approve(clip.id)
    store.set_clip_status(clip.id, "posted")
    # an older clip without the snapshot (pre-fix data) gets one on --force
    store._conn.execute(
        "UPDATE clips SET features_json=json_remove(features_json, '$.moment') WHERE id=?",
        (clip.id,),
    )
    run(folder, store, config, force=True)
    kept = store.get_clip(clip.id)
    assert kept.status == "posted" and kept.moment_id is None
    assert kept.features["moment"]["kind"] == "fast_descent"
    assert kept.features["content_type"] == "descent"
    from marin_reels.learning.features import extract_for_clip

    assert extract_for_clip(store, kept).content_type == "descent"


def test_dry_run_message_and_no_db(tmp_path: Path, store: Store) -> None:
    folder = make_folder(tmp_path, "ride-q", None)
    res = run(folder, store, cfg(tmp_path), dry_run=True)
    assert "stored" not in res.message and "nothing written" in res.message


# ---- watcher: late video, crashes, stale rows ----


def make_watcher(tmp_path: Path, store: Store, now: list[float], **kw: float) -> Watcher:
    return Watcher(
        tmp_path / "rides",
        store,
        cfg(tmp_path, clips_per_ride=1),
        None,
        FakeCaptionWriter(),
        WatchConfig(poll_s=1, stable_s=30, **kw),
        clock=lambda: now[0],
    )


def settle(w: Watcher, now: list[float]) -> list[pipeline.RideResult]:
    """Poll until the folder has been stable long enough, returning the last poll's results."""
    out: list[pipeline.RideResult] = []
    for _ in range(3):
        now[0] += 40
        out = w.poll_once() or out
    return out


def test_watcher_reprocesses_when_video_arrives_late(
    tmp_path: Path, store: Store, video: Path
) -> None:
    folder = make_folder(tmp_path, "ride-late", None)
    now = [0.0]
    w = make_watcher(tmp_path, store, now)
    done = settle(w, now)
    assert [r.status for r in done] == ["no_footage"]
    assert settle(w, now) == []  # unchanged folder: left alone
    # video is still being copied: hidden temp file counts as "still changing"
    (folder / ".export.mp4.part").write_bytes(b"partial")
    now[0] += 40
    assert w.poll_once() == []
    shutil.copy(video, folder / "export.mp4")
    (folder / ".export.mp4.part").unlink()
    done = settle(w, now)
    assert [r.status for r in done] == ["processed"]
    assert len(done[0].clips) == 1
    assert settle(w, now) == []  # processed rides are final


def test_watcher_survives_crash_and_backs_off(
    tmp_path: Path, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_folder(tmp_path, "ride-x", None)
    make_folder(tmp_path, "ride-y", None)
    calls: list[str] = []
    real = pipeline.process_ride

    def flaky(folder: Path, *a: object, **k: object) -> pipeline.RideResult:
        calls.append(folder.name)
        if folder.name == "ride-x":
            raise RuntimeError("boom")
        return real(folder, *a, **k)  # type: ignore[arg-type]

    from marin_reels import ingest as ingest_mod

    monkeypatch.setattr(ingest_mod, "process_ride", flaky)
    now = [0.0]
    w = make_watcher(tmp_path, store, now)
    done = settle(w, now)
    assert [r.ride_id for r in done] == ["ride-y"]  # y processed despite x raising
    assert calls.count("ride-x") == 1
    now[0] += 600
    w.poll_once()
    assert calls.count("ride-x") == 1  # backing off
    now[0] += 4000
    w.poll_once()
    assert calls.count("ride-x") == 2  # retried after the backoff


def test_watcher_redoes_stale_new_ride(tmp_path: Path, store: Store) -> None:
    from marin_reels.store import Ride

    make_folder(tmp_path, "ride-z", None)
    store.add_ride(Ride("ride-z", "ride-z", status="new"))  # a crashed earlier run
    now = [0.0]
    fresh = make_watcher(tmp_path, store, now)  # default grace: 1 h
    assert settle(fresh, now) == []
    stale = make_watcher(tmp_path, store, now, stale_new_s=0.0)
    done = settle(stale, now)
    assert [r.status for r in done] == ["no_footage"]


# ---- performance guards ----


def test_previews_skipped_when_scorer_does_not_need_them(
    tmp_path: Path, store: Store, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("previews must not be cut for FakeScorer")

    monkeypatch.setattr(pipeline, "make_previews_clamped", boom)
    assert FakeScorer().needs_previews is False
    res = run(make_folder(tmp_path, "ride-p", video), store, cfg(tmp_path, clips_per_ride=1))
    assert len(res.clips) == 1 and not res.notes
    assert "previews" not in res.timings and "score" in res.timings


def test_previews_still_made_for_scorers_that_read_them(
    tmp_path: Path, store: Store, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FileScorer(FakeScorer):
        needs_previews = True

    made: list[Path] = []
    real = make_previews_clamped

    def spy(v: Path, *a: Any, **k: Any) -> Any:
        made.append(v)
        return real(v, *a, **k)

    monkeypatch.setattr("marin_reels.pipeline.make_previews_clamped", spy)
    res = run(
        make_folder(tmp_path, "ride-q", video),
        store,
        cfg(tmp_path, clips_per_ride=1, candidates_to_score=2),
        scorer=FileScorer(),
    )
    assert len(made) == 2 and "previews" in res.timings


def test_manual_offset_skips_motion_signal(
    tmp_path: Path, store: Store, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from marin_reels import sync

    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("motion signal must not be computed with a manual offset")

    monkeypatch.setattr(sync, "video_motion_signal", boom)
    folder = make_folder(tmp_path, "ride-m", video)
    res = run(folder, store, cfg(tmp_path), dry_run=True, manual_offset_s=0.0)
    assert res.sync[0].method == "manual" and res.sync[0].confidence == 1.0
    assert "sync" in res.timings


def test_timings_recorded_per_stage(tmp_path: Path, store: Store, video: Path) -> None:
    res = run(make_folder(tmp_path, "ride-t", video), store, cfg(tmp_path, clips_per_ride=1))
    assert {"telemetry", "sync", "wind", "overlay", "render", "thumbnail"} <= set(res.timings)
    assert all(v >= 0 for v in res.timings.values())
