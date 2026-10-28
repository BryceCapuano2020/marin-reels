from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from marin_reels.cli import main
from marin_reels.fit import (
    COLUMNS,
    FitRide,
    elevation_gain_m,
    load_fit,
    records_to_frame,
    semicircles_to_degrees,
    summarize,
)

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def _ride(n: int, grade: float, speed: float = 5.0, **extra: Any) -> list[dict[str, Any]]:
    """n 1 Hz records climbing at a constant grade (%)."""
    return [
        {
            "timestamp": T0 + timedelta(seconds=i),
            "distance": i * speed,
            "enhanced_altitude": 100.0 + i * speed * grade / 100.0,
            "enhanced_speed": speed,
            **extra,
        }
        for i in range(n)
    ]


def test_semicircle_conversion() -> None:
    assert semicircles_to_degrees(2**30) == pytest.approx(90.0)
    assert semicircles_to_degrees(-(2**30)) == pytest.approx(-90.0)
    recs = _ride(3, 0.0)
    recs[1]["position_lat"] = 2**29
    recs[1]["position_long"] = -(2**30)
    df = records_to_frame(recs)
    assert df["lat"].iloc[1] == pytest.approx(45.0)
    assert df["lon"].iloc[1] == pytest.approx(-90.0)
    assert np.isnan(df["lat"].iloc[0])


def test_columns_and_elapsed() -> None:
    df = records_to_frame(_ride(5, 0.0))
    assert tuple(df.columns) == COLUMNS
    assert df["elapsed_s"].tolist() == [0, 1, 2, 3, 4]
    assert str(df["timestamp"].dt.tz) == "UTC"
    assert np.isnan(df["dt_s"].iloc[0])


def test_missing_fields_are_nan() -> None:
    df = records_to_frame(_ride(5, 0.0))
    for col in ("heart_rate", "power_w", "cadence", "temperature_c", "lat", "lon"):
        assert df[col].isna().all()
    assert df["speed_mps"].notna().all()


def test_present_fields_and_plain_fallback() -> None:
    recs = _ride(3, 0.0, heart_rate=150, power=200, cadence=90, temperature=12)
    del recs[0]["enhanced_speed"]
    recs[0]["speed"] = 7.0
    df = records_to_frame(recs)
    assert df["speed_mps"].iloc[0] == 7.0
    assert df["heart_rate"].tolist() == [150] * 3
    assert df["power_w"].iloc[0] == 200


@pytest.mark.parametrize("grade", [8.0, -6.0, 0.0])
def test_grade_derivation(grade: float) -> None:
    df = records_to_frame(_ride(120, grade))
    mid = df["grade_pct"].iloc[20:100]
    assert mid.to_numpy() == pytest.approx(grade, abs=0.3)


def test_grade_smooths_quantised_altitude() -> None:
    recs = _ride(120, 5.0)
    for r in recs:
        r["enhanced_altitude"] = round(r["enhanced_altitude"])  # 1 m barometer steps
    df = records_to_frame(recs)
    assert df["grade_pct"].iloc[20:100].to_numpy() == pytest.approx(5.0, abs=1.5)


def test_grade_nan_when_stopped() -> None:
    recs = _ride(40, 0.0, speed=0.0)
    df = records_to_frame(recs)
    assert df["grade_pct"].isna().all()


def test_grade_with_gaps_and_missing_altitude() -> None:
    recs = _ride(60, 6.0)
    recs[30]["enhanced_altitude"] = None
    del recs[31:35]
    df = records_to_frame(recs)
    assert df["dt_s"].max() == 5
    assert df["grade_pct"].dropna().iloc[5:-5].to_numpy() == pytest.approx(6.0, abs=1.5)


def test_grade_nan_across_recording_gap() -> None:
    recs = _ride(120, 6.0)
    del recs[50:80]  # 31 s gap
    df = records_to_frame(recs)
    assert df["dt_s"].max() == 31
    gap_row = int(np.nanargmax(df["dt_s"].to_numpy()))
    # windows spanning the gap are blank, far-away windows are fine
    assert df["grade_pct"].iloc[gap_row - 7 : gap_row + 7].isna().all()
    assert df["grade_pct"].iloc[10:35].to_numpy() == pytest.approx(6.0, abs=0.5)
    assert df["grade_pct"].iloc[gap_row + 12 : -12].to_numpy() == pytest.approx(6.0, abs=0.5)


def test_altitude_not_interpolated_across_long_gap() -> None:
    recs = _ride(120, 6.0)
    for i in range(50, 80):  # 30 s of records with no altitude
        recs[i]["enhanced_altitude"] = None
    df = records_to_frame(recs)
    # these rows keep their timestamps (dt == 1) but altitude is unknown for 30 s
    assert df["altitude_smooth_m"].iloc[60:70].isna().all()
    assert df["altitude_smooth_m"].iloc[:40].notna().all()
    # a short dropout is still interpolated
    recs = _ride(60, 6.0)
    recs[30]["enhanced_altitude"] = None
    assert records_to_frame(recs)["altitude_smooth_m"].notna().all()


def test_elevation_gain_and_summary() -> None:
    df = records_to_frame(_ride(100, 10.0, heart_rate=140, power=250))
    assert elevation_gain_m(df) == pytest.approx(99 * 5 * 0.1, abs=4)
    ride = FitRide(df, _meta(df))
    s = summarize(ride)
    assert s.max_hr == 140
    assert s.avg_power == 250
    assert s.max_grade_pct == pytest.approx(10.0, abs=0.5)


def _meta(df: Any) -> Any:
    from marin_reels.fit import RideMetadata

    return RideMetadata(T0, 99.0, 99.0, None, None, None, None, None, len(df))


def test_empty_records() -> None:
    df = records_to_frame([])
    assert tuple(df.columns) == COLUMNS
    assert df.empty


FAT_CAKE = Path(__file__).parent.parent / "rides" / "Fat_Cake.fit"


@pytest.mark.ride
def test_real_ride() -> None:
    if not FAT_CAKE.exists():
        pytest.skip("rides/Fat_Cake.fit not present")
    ride = load_fit(FAT_CAKE)
    df = ride.data
    assert tuple(df.columns) == COLUMNS
    assert len(df) > 1000
    assert df["timestamp"].is_monotonic_increasing
    assert df["lat"].between(-90, 90).all()
    assert df["lon"].between(-180, 180).all()
    assert df["speed_mps"].max() < 30
    assert df["grade_pct"].abs().max() < 40
    s = summarize(ride)
    assert 1_000 < s.distance_m < 500_000
    assert s.elevation_gain_m > 0
    assert ride.metadata.start_time is not None
    assert ride.metadata.manufacturer


def test_cli_fit_summary_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fit-summary", "does-not-exist.fit"]) == 1
    cap = capsys.readouterr()
    assert cap.out == ""
    assert len(cap.err.strip().splitlines()) == 1
    assert "not found" in cap.err


def test_cli_fit_summary_bad_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.fit"
    bad.write_bytes(b"this is not a fit file at all")
    assert main(["fit-summary", str(bad)]) == 1
    assert len(capsys.readouterr().err.strip().splitlines()) == 1
