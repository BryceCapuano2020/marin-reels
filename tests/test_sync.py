import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from marin_reels.fit import FitRide, RideMetadata, records_to_frame
from marin_reels.sync import (
    SyncConfig,
    SyncError,
    VideoInfo,
    VideoSegment,
    candidate_starts,
    estimate_offset,
    estimate_offsets,
    ffmpeg_available,
    fit_events,
    fit_moving_signal,
    verify_offset,
)

pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg/ffprobe not installed")

T0 = datetime(2026, 5, 1, 17, 0, 0, tzinfo=UTC)
# (moving?, seconds) in video time; irregular so the correlation has a single peak
PATTERN = [(True, 12), (False, 12), (True, 16), (False, 15), (True, 15), (False, 7), (True, 13)]
VIDEO_LEN = sum(s for _, s in PATTERN)  # 90 s
TRUE_START_S = 40  # video t=0 is this many seconds after the first fit record
RIDE_LEN = 170
FPS = 10


def make_ride(start_s: int = TRUE_START_S) -> FitRide:
    """Moving outside the video; inside it follows PATTERN. Stopped time is not recorded."""
    moving_at: dict[int, bool] = {}
    t = start_s
    for moving, secs in PATTERN:
        for _ in range(secs):
            moving_at[t] = moving
            t += 1
    recs = []
    for s in range(RIDE_LEN):
        if moving_at.get(s, True):
            recs.append(
                {
                    "timestamp": T0 + timedelta(seconds=s),
                    "enhanced_speed": 6.0 + (s % 5) * 0.3,
                    "distance": s * 6.0,
                }
            )
    df = records_to_frame(recs)
    meta = RideMetadata(T0, float(RIDE_LEN), None, None, None, None, None, None, len(df))
    return FitRide(df, meta)


def _segment_filter() -> str:
    parts, labels = [], []
    for i, (moving, secs) in enumerate(PATTERN):
        if moving:
            parts.append(f"[{i}:v]setpts=PTS-STARTPTS[s{i}]")
        else:  # one frame held for the whole stop
            parts.append(
                f"[{i}:v]tpad=stop_mode=clone:stop_duration={secs},fps={FPS},"
                f"trim=duration={secs},setpts=PTS-STARTPTS[s{i}]"
            )
        labels.append(f"[s{i}]")
    return ";".join(parts) + f";{''.join(labels)}concat=n={len(PATTERN)}:v=1[v]"


@pytest.fixture(scope="module")
def base_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("sync") / "base.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for moving, secs in PATTERN:
        d = secs if moving else 0.1
        cmd += ["-f", "lavfi", "-i", f"testsrc2=s=160x80:r={FPS}:d={d}"]
    cmd += ["-filter_complex", _segment_filter(), "-map", "[v]"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "30", "-pix_fmt", "yuv420p"]
    subprocess.run([*cmd, str(out)], check=True)
    return out


def tagged(base: Path, creation_time: str, name: str) -> Path:
    out = base.with_name(name)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(base), "-c", "copy"]
        + ["-metadata", f"creation_time={creation_time}", str(out)],
        check=True,
    )
    return out


def true_start(start_s: int = TRUE_START_S) -> datetime:
    return T0 + timedelta(seconds=start_s)


def test_fit_signal_and_events() -> None:
    cfg = SyncConfig()
    sig = fit_moving_signal(make_ride(), cfg)
    assert sig[0] == 1.0
    ev = fit_events(sig, cfg)
    assert [e.kind for e in ev] == [
        "stop",
        "start",
        "stop",
        "start",
    ]  # the 7 s stop is under min_stop_s
    # first stop begins 12 s into the video (ride time 52 s)
    assert abs(ev[0].idx / cfg.grid_hz - 52) <= 1.0


def test_motion_recovers_offset_with_wrong_metadata(base_video: Path) -> None:
    # metadata claims the video started 25 s early
    meta_start = true_start() - timedelta(seconds=25)
    video = tagged(base_video, meta_start.strftime("%Y-%m-%dT%H:%M:%SZ"), "early.mp4")
    ride = make_ride()
    res = estimate_offset(video, ride)
    assert res.method == "motion"
    assert res.confidence > 0.6
    assert res.video_start_utc == meta_start
    assert abs(res.offset_s - 25.0) <= 0.5
    assert any(a.kind == "stop" and a.residual_s is not None for a in res.anchors)
    ver = verify_offset(video, ride, res)
    assert ver.ok
    assert ver.median_abs_residual_s is not None and ver.median_abs_residual_s <= 1.5
    # a wrong offset fails verification
    assert not verify_offset(video, ride, res.offset_s + 12).ok


def test_local_time_labelled_utc_is_recovered(base_video: Path) -> None:
    # Camera wrote Pacific wall-clock time with a Z suffix (17:00:40 UTC is 10:00:40 PDT)
    wall = true_start().replace(tzinfo=None) - timedelta(hours=7)
    video = tagged(base_video, wall.strftime("%Y-%m-%dT%H:%M:%SZ"), "local.mp4")
    res = estimate_offset(video, make_ride())
    assert res.method == "motion"
    start = res.video_start_utc
    assert start is not None
    assert abs((start + timedelta(seconds=res.offset_s) - true_start()).total_seconds()) <= 0.5
    assert any("looked wrong" in n for n in res.notes)
    # with the right config it is read directly
    res2 = estimate_offset(video, make_ride(), SyncConfig(metadata_is_local=True))
    assert abs(res2.offset_s) <= 0.5 and not any("looked wrong" in n for n in res2.notes)


def test_metadata_only_flags_low_confidence(base_video: Path) -> None:
    ride = make_ride()
    far = tagged(base_video, "2026-05-03T10:00:00Z", "far.mp4")
    cfg = SyncConfig(try_alternatives=False, min_motion_confidence=2.0)  # never accept motion
    res = estimate_offset(far, ride, cfg)
    assert res.method == "metadata" and res.confidence <= 0.1 and res.offset_s == 0.0
    assert any("outside the ride span" in n for n in res.notes)
    near = tagged(base_video, "2026-05-01T17:00:30Z", "near.mp4")
    res = estimate_offset(near, ride, cfg)
    assert res.method == "metadata" and res.confidence == 0.3


def test_no_signal_in_fit_falls_back_to_metadata(base_video: Path) -> None:
    video = tagged(base_video, "2026-05-01T17:00:30Z", "flat.mp4")
    ride0 = make_ride()
    df = ride0.data
    df = df[(df["elapsed_s"] < 40) | (df["elapsed_s"] > 130)]
    df = df.assign(speed_mps=6.0)
    res = estimate_offset(video, FitRide(df.reset_index(drop=True), ride0.metadata))
    assert res.method == "metadata"


def test_manual_override_and_segments(base_video: Path) -> None:
    ride = make_ride()
    video = tagged(base_video, "2026-05-01T17:00:15Z", "m.mp4")
    assert estimate_offset(video, ride, manual_offset_s=3.5).method == "manual"
    seg = VideoSegment(video, start_utc=true_start())
    results = estimate_offsets([seg, video], ride)
    assert [r.path for r in results] == [video, video]
    assert abs(results[0].offset_s) <= 0.5  # start given explicitly, so no correction needed
    assert abs(results[1].offset_s - 25.0) <= 0.5
    assert results[0].confidence > 0.6


def fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def test_video_starting_before_ride(base_video: Path) -> None:
    # video t=0 is 25 s before the first fit record; only 65 of 90 s overlap
    video = tagged(base_video, fmt(true_start(-25) - timedelta(seconds=10)), "before.mp4")
    cfg = SyncConfig(min_overlap_s=30.0)
    res = estimate_offset(video, make_ride(-25), cfg)
    assert res.method == "motion"
    assert abs(res.offset_s - 10.0) <= 0.5


@pytest.mark.parametrize("wrong_by", [700, 3630])
def test_plausible_but_far_off_metadata(base_video: Path, wrong_by: int) -> None:
    # metadata start is "in span" (generous slack) yet beyond the +/-600 s search window
    video = tagged(base_video, fmt(true_start() - timedelta(seconds=wrong_by)), "far_off.mp4")
    res = estimate_offset(video, make_ride(), SyncConfig(span_slack_s=7200.0))
    assert res.method == "motion"
    assert abs(res.offset_s - wrong_by) <= 0.5
    assert any("search window" in n for n in res.notes)


def test_noisy_stills_still_read_as_still(base_video: Path, tmp_path: Path) -> None:
    noisy = tmp_path / "noisy.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(base_video), "-vf", "noise=alls=10:allf=t+u"]
        + ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p"]
        + ["-metadata", f"creation_time={fmt(true_start() - timedelta(seconds=25))}", str(noisy)],
        check=True,
    )
    ride = make_ride()
    res = estimate_offset(noisy, ride)
    assert res.method == "motion" and abs(res.offset_s - 25.0) <= 0.5
    assert verify_offset(noisy, ride, res).ok


def test_unreadable_video_and_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    ride = make_ride()
    res = estimate_offset(bad, ride)
    assert res.method == "metadata" and res.confidence < 0.1
    assert res.notes
    with pytest.raises(SyncError):
        verify_offset(bad, ride, 0.0)
    assert estimate_offset(bad, ride, manual_offset_s=2.0).method == "manual"  # no probing


def test_validation(base_video: Path) -> None:
    with pytest.raises(ValueError):
        VideoSegment(base_video, start_utc=datetime(2026, 5, 1, 17, 0, 0))
    with pytest.raises(ValueError):
        estimate_offsets([base_video, base_video], make_ride(), manual_offsets_s=[1.0])


def test_ambiguous_dst_hour_offers_other_fold() -> None:
    # 2026-11-01 01:30 Pacific happens twice (PDT then PST)
    info = VideoInfo(datetime(2026, 11, 1, 1, 30, 0), 60.0)
    got = {c for _, c in candidate_starts(info, SyncConfig())}
    pdt = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles")).astimezone(UTC)
    assert pdt in got and pdt + timedelta(hours=1) in got
