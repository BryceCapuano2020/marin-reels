import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from marin_reels import cli
from marin_reels.fit import FitRide, RideMetadata, load_fit, records_to_frame
from marin_reels.moments import Moment, MomentConfig, find_moments, format_moments_table
from marin_reels.spots import Spot

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
KMH = 1 / 3.6


@dataclass
class Seg:
    """secs of riding at speed (m/s) and grade (%); gap=True skips the time unrecorded."""

    secs: int
    speed: float
    grade: float = 0.0
    power: float | None = None
    hr: float | None = None
    gap: bool = False


def make_ride(segs: list[Seg], lat_lon: tuple[float, float] | None = None) -> FitRide:
    recs = []
    t, dist, alt = 0, 0.0, 100.0
    for s in segs:
        for _ in range(s.secs):
            t += 1
            dist += s.speed
            alt += s.speed * s.grade / 100.0
            if s.gap:
                continue
            rec = {
                "timestamp": T0 + timedelta(seconds=t),
                "distance": dist,
                "enhanced_altitude": alt,
                "enhanced_speed": s.speed,
            }
            if s.power is not None:
                rec["power"] = s.power
            if s.hr is not None:
                rec["heart_rate"] = s.hr
            recs.append(rec)
    df = records_to_frame(recs)
    if lat_lon is not None:  # ~1.1 m per 1e-5 deg; ride heads north along a meridian
        df["lat"] = lat_lon[0] + df["distance_m"] * 9e-6
        df["lon"] = lat_lon[1]
    meta = RideMetadata(
        T0, float(df["elapsed_s"].iloc[-1]), None, None, None, None, None, None, len(df)
    )
    return FitRide(df, meta)


def of_kind(ms: list[Moment], kind: str) -> list[Moment]:
    return [m for m in ms if m.kind == kind]


NO_SPOTS = MomentConfig(spots=())


def full_profile() -> list[Seg]:
    return [
        Seg(60, 8.0),  # flat
        Seg(200, 4.0, 7.0),  # climb: 56 m gain
        Seg(60, 16.0, -6.0),  # descent at 57.6 km/h
        Seg(30, 0.0),  # stop
        Seg(300, 0.0, gap=True),  # unrecorded
        Seg(60, 8.0),
    ]


def test_profile_finds_climb_summit_descent_stop_sorted() -> None:
    ms = find_moments(make_ride(full_profile()), NO_SPOTS)
    kinds = [m.kind for m in ms]
    assert {"climb", "summit", "fast_descent", "stop"} <= set(kinds)
    assert [m.start_elapsed_s for m in ms] == sorted(m.start_elapsed_s for m in ms)
    (climb,) = of_kind(ms, "climb")
    assert climb.tags["gain_m"] == pytest.approx(56, abs=6)
    assert climb.tags["avg_grade_pct"] == pytest.approx(7.0, abs=0.7)
    (summit,) = of_kind(ms, "summit")
    assert summit.peak_elapsed_s == pytest.approx(260, abs=8)
    (stop,) = of_kind(ms, "stop")
    assert stop.tags["recording_gap_s"] == pytest.approx(300, abs=2)
    (desc,) = of_kind(ms, "fast_descent")
    assert desc.tags["peak_speed_kmh"] == pytest.approx(57.6, abs=0.5)
    assert all(0 <= m.score <= 1 for m in ms)
    assert all(m.start.tzinfo is not None for m in ms)


def test_no_steep_climb_below_threshold_and_steep_above() -> None:
    assert not of_kind(find_moments(make_ride(full_profile()), NO_SPOTS), "steep_climb")
    ride = make_ride([Seg(30, 5.0), Seg(40, 4.0, 10.0), Seg(30, 5.0)])
    (steep,) = of_kind(find_moments(ride, NO_SPOTS), "steep_climb")
    assert steep.tags["avg_grade_pct"] == pytest.approx(10.0, abs=1.0)


def descents(segs: list[Seg], cfg: MomentConfig = NO_SPOTS) -> list[Moment]:
    return of_kind(find_moments(make_ride(segs), cfg), "fast_descent")


def test_hysteresis_stays_in_run_between_enter_and_exit() -> None:
    # 60 -> 45 (above exit 40) -> 60: one descent. 60 -> 30 -> 60 with a long dip: two.
    ok = descents(
        [Seg(20, 8.0), Seg(10, 60 * KMH), Seg(15, 45 * KMH), Seg(10, 60 * KMH), Seg(20, 8.0)]
    )
    assert len(ok) == 1
    cfg = MomentConfig(spots=(), descent_merge_gap_s=2.0)
    two = descents(
        [Seg(20, 8.0), Seg(10, 60 * KMH), Seg(15, 30 * KMH), Seg(10, 60 * KMH), Seg(20, 8.0)], cfg
    )
    assert len(two) == 2


def test_never_enters_below_enter_threshold() -> None:
    assert not descents([Seg(20, 8.0), Seg(30, 48 * KMH), Seg(20, 8.0)])


def test_min_duration() -> None:
    assert not descents([Seg(20, 8.0), Seg(3, 60 * KMH), Seg(20, 8.0)])
    assert len(descents([Seg(20, 8.0), Seg(12, 60 * KMH), Seg(20, 8.0)])) == 1


def test_merging_small_gaps() -> None:
    segs = [Seg(20, 8.0), Seg(12, 60 * KMH), Seg(6, 30 * KMH), Seg(12, 60 * KMH), Seg(20, 8.0)]
    (merged,) = descents(segs)
    assert merged.tags["duration_s"] == pytest.approx(30, abs=3)
    unpadded = MomentConfig(spots=(), descent_merge_gap_s=2.0, lead_in_s=0.0, lead_out_s=0.0)
    assert len(descents(segs, unpadded)) == 2
    # padded windows of the same kind that overlap are merged into one clip
    padded = MomentConfig(spots=(), descent_merge_gap_s=2.0)
    (one,) = descents(segs, padded)
    assert one.duration_s <= padded.max_clip_s


def test_padding_and_clipping_to_ride_bounds() -> None:
    cfg = MomentConfig(spots=(), lead_in_s=5.0, lead_out_s=7.0)
    (d,) = descents([Seg(30, 8.0), Seg(20, 60 * KMH), Seg(30, 8.0)], cfg)
    assert d.duration_s == pytest.approx(20 + 12, abs=3)
    assert d.start_elapsed_s == pytest.approx(31 - 5, abs=2.5)
    assert (d.end - d.start).total_seconds() == pytest.approx(d.duration_s)
    # at the very start of a ride the lead-in is clipped to the first record
    (d,) = descents([Seg(20, 60 * KMH), Seg(30, 8.0)], cfg)
    assert d.start_elapsed_s == 0


def test_long_window_is_capped_but_tags_cover_whole_run() -> None:
    segs = [Seg(20, 8.0), Seg(150, 55 * KMH), Seg(40, 70 * KMH), Seg(110, 55 * KMH), Seg(20, 8.0)]
    (d,) = descents(segs)
    assert d.duration_s <= 85
    assert d.tags["duration_s"] == pytest.approx(300, abs=3)
    # highlight is the fastest stretch
    assert d.peak_elapsed_s is not None
    assert d.start_elapsed_s <= d.peak_elapsed_s <= d.end_elapsed_s
    assert d.tags["peak_speed_kmh"] == pytest.approx(70, abs=0.5)
    assert d.start_elapsed_s < 171 and d.end_elapsed_s > 190  # contains the 70 km/h block


def test_long_climb_window_under_90s_with_whole_climb_tags() -> None:
    ride = make_ride([Seg(30, 6.0), Seg(600, 3.0, 5.0), Seg(30, 6.0)])
    ms = find_moments(ride, NO_SPOTS)
    (climb,) = of_kind(ms, "climb")
    assert climb.duration_s <= 85
    assert climb.tags["duration_s"] == pytest.approx(600, abs=10)
    assert climb.tags["gain_m"] == pytest.approx(90, abs=8)
    assert all(m.duration_s < 90 for m in ms)


def test_recording_gap_splits_runs_and_blanks_grade() -> None:
    segs = [
        Seg(20, 8.0),
        Seg(20, 60 * KMH),
        Seg(8, 60 * KMH, gap=True),
        Seg(20, 60 * KMH),
        Seg(20, 8.0),
    ]
    # 8 s gap is above break_gap_s (5) but below the merge gap (10): still two runs
    ms = descents(segs)
    assert len(ms) == 2
    assert all(float(m.tags["duration_s"]) <= 22 for m in ms)
    df = make_ride(segs).data
    k = int((df["dt_s"] > 5).to_numpy().argmax())
    assert df["grade_pct"].iloc[k - 5 : k + 5].isna().all()


def test_short_dropout_does_not_end_run() -> None:
    segs = [
        Seg(20, 8.0),
        Seg(15, 60 * KMH),
        Seg(3, 60 * KMH, gap=True),
        Seg(15, 60 * KMH),
        Seg(20, 8.0),
    ]
    assert len(descents(segs)) == 1


def test_stop_elevation_tag_omitted_when_altitude_unknown() -> None:
    ride = make_ride([Seg(30, 8.0), Seg(40, 0.0), Seg(30, 8.0)])
    (stop,) = of_kind(find_moments(ride, NO_SPOTS), "stop")
    assert stop.tags["elevation_m"] == pytest.approx(100, abs=1)
    ride.data["altitude_smooth_m"] = float("nan")
    (stop,) = of_kind(find_moments(ride, NO_SPOTS), "stop")
    assert "elevation_m" not in stop.tags and "top_elevation_m" not in stop.tags


def test_stop_from_zero_speed_and_short_stop_ignored() -> None:
    ms = find_moments(
        make_ride([Seg(30, 8.0), Seg(40, 0.0), Seg(30, 8.0), Seg(10, 0.0), Seg(30, 8.0)]), NO_SPOTS
    )
    (stop,) = of_kind(ms, "stop")
    assert stop.tags["duration_s"] == pytest.approx(39, abs=2)
    assert "recording_gap_s" not in stop.tags


def test_power_spike_uses_ride_normal_and_override() -> None:
    segs = [Seg(300, 8.0, power=200.0), Seg(10, 8.0, power=700.0), Seg(300, 8.0, power=200.0)]
    ms = of_kind(find_moments(make_ride(segs), NO_SPOTS), "power_spike")
    assert len(ms) == 1
    assert ms[0].tags["peak_power_w"] == 700
    assert ms[0].tags["normal_power_w"] == pytest.approx(200, abs=50)
    # a high FTP says that 700 W is not that special
    cfg = MomentConfig(spots=(), ftp_w=500.0)
    assert not of_kind(find_moments(make_ride(segs), cfg), "power_spike")
    # steady effort never counts as a spike
    steady = make_ride([Seg(300, 8.0, power=200.0)])
    assert not of_kind(find_moments(steady, NO_SPOTS), "power_spike")


def test_hr_top_zone_relative_to_ride_max_or_config() -> None:
    segs = [Seg(200, 8.0, hr=130.0), Seg(60, 8.0, hr=178.0), Seg(200, 8.0, hr=130.0)]
    (m,) = of_kind(find_moments(make_ride(segs), NO_SPOTS), "hr_peak")
    assert m.tags["peak_hr"] == 178
    assert m.tags["max_hr_ref"] == 178
    # with a 200 bpm max, 178 is under 90 % (180): no top-zone effort
    assert not of_kind(
        find_moments(make_ride(segs), MomentConfig(spots=(), max_hr=200.0)), "hr_peak"
    )


def test_missing_sensors_and_empty_ride() -> None:
    assert find_moments(make_ride([Seg(100, 8.0)]), NO_SPOTS) == []
    empty = FitRide(
        records_to_frame([]), RideMetadata(None, 0, None, None, None, None, None, None, 0)
    )
    assert find_moments(empty) == []


SPOT = Spot("Test Pass", 37.9, -122.5, 150.0)


def test_spot_proximity_and_tagging() -> None:
    # Ride starts ~1 km south of the spot, heading north at 8 m/s, passing through it.
    start_lat = SPOT.lat - 1000 * 9e-6
    segs = [Seg(125, 8.0), Seg(60, 60 * KMH), Seg(125, 8.0)]
    ride = make_ride(segs, lat_lon=(start_lat, SPOT.lon))
    cfg = MomentConfig(spots=(SPOT,))
    ms = find_moments(ride, cfg)
    (spot,) = of_kind(ms, "spot")
    assert spot.spot == "Test Pass"
    assert float(spot.tags["closest_m"]) <= 20
    desc = of_kind(ms, "fast_descent")
    assert desc and desc[0].spot == "Test Pass"  # descent happens inside the radius


def test_spot_not_triggered_when_far() -> None:
    ride = make_ride([Seg(100, 8.0)], lat_lon=(SPOT.lat + 0.05, SPOT.lon))
    assert not of_kind(find_moments(ride, MomentConfig(spots=(SPOT,))), "spot")


def test_spot_re_entry_is_one_pass_and_long_pass_is_capped() -> None:
    ride = make_ride([Seg(400, 0.5)], lat_lon=(SPOT.lat - 0.0005, SPOT.lon))  # dawdles inside
    (spot,) = of_kind(find_moments(ride, MomentConfig(spots=(SPOT,))), "spot")
    assert spot.duration_s <= 85


def test_default_spots_are_sane() -> None:
    from marin_reels.spots import SPOTS

    assert {s.name for s in SPOTS} >= {"Hawk Hill", "Alpine Dam", "White's Hill"}
    assert all(36 < s.lat < 39 and -124 < s.lon < -121 and s.radius_m > 0 for s in SPOTS)


def test_cli_table_and_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ride = make_ride(full_profile(), lat_lon=(37.8275, -122.4990))
    monkeypatch.setattr(cli, "load_fit", lambda _p: ride)
    assert cli.main(["moments", "x.fit"]) == 0
    out = capsys.readouterr().out
    assert "fast_descent" in out and "climb" in out and "0:01:" in out
    assert "37.8" not in out and "122.4" not in out
    assert cli.main(["moments", "x.fit", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert {m["kind"] for m in data} >= {"climb", "fast_descent"}
    assert {"start", "end", "start_elapsed_s", "score", "tags", "spot"} <= set(data[0])
    assert "lat" not in json.dumps(data)


def test_table_empty() -> None:
    assert format_moments_table([]) == "No moments found."


def test_cli_moments_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["moments", "nope.fit"]) == 1
    assert "not found" in capsys.readouterr().err


FAT_CAKE = Path(__file__).parent.parent / "rides" / "Fat_Cake.fit"


@pytest.mark.ride
def test_real_ride_moments() -> None:
    if not FAT_CAKE.exists():
        pytest.skip("rides/Fat_Cake.fit not present")
    ms = find_moments(load_fit(FAT_CAKE))
    kinds = {m.kind for m in ms}
    assert {"climb", "fast_descent"} <= kinds
    assert all(m.duration_s <= 85 for m in ms)
    assert [m.start_elapsed_s for m in ms] == sorted(m.start_elapsed_s for m in ms)
    assert all(0 <= m.score <= 1 for m in ms)
