import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from marin_reels import pipeline
from marin_reels.captions import FakeCaptionWriter
from marin_reels.fit import FitRide, RideMetadata, records_to_frame
from marin_reels.ingest import WatchConfig, Watcher
from marin_reels.pipeline import (
    PipelineConfig,
    PipelineError,
    camera_shares,
    process_ride,
    select_candidates,
    trim_path,
)
from marin_reels.render import CameraKeyframe, RenderConfig, probe
from marin_reels.scoring import FakeScorer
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
            "scores", "trial", "flags", "audio", "source", "sync",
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
