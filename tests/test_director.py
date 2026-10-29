from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from marin_reels.director import (
    DirectorConfig,
    ViewSuggestion,
    build_camera_path,
    default_director,
    shortest_arc,
)
from marin_reels.moments import Moment
from marin_reels.render import CameraKeyframe, ClipSpec, validate_spec

CFG = DirectorConfig()
T0 = datetime(2026, 10, 27, 15, 0, tzinfo=UTC)


def check_path(path: list[CameraKeyframe], cfg: DirectorConfig = CFG) -> list[tuple[float, float]]:
    """Assert the director's guarantees; return the (start, end) of each move."""
    assert path[0].t_s == 0.0
    assert [k.t_s for k in path] == sorted(k.t_s for k in path)
    assert len({k.t_s for k in path}) == len(path)
    moves: list[tuple[float, float]] = []
    cur_start: float | None = None
    for a, b in zip(path, path[1:], strict=False):
        dt = b.t_s - a.t_s
        dyaw = abs(shortest_arc(a.yaw_deg, b.yaw_deg))
        dpitch = abs(b.pitch_deg - a.pitch_deg)
        assert dyaw / dt <= cfg.max_speed_deg_s + 1e-6, (a, b)
        assert dpitch / dt <= cfg.max_speed_deg_s + 1e-6, (a, b)
        assert -180.0 <= b.yaw_deg < 180.0
        moving = dyaw > 1e-9 or dpitch > 1e-9 or a.fov_deg != b.fov_deg
        if moving and cur_start is None:
            cur_start = a.t_s
        if not moving and cur_start is not None:
            moves.append((cur_start, a.t_s))
            cur_start = None
    if cur_start is not None:
        moves.append((cur_start, path[-1].t_s))
    for (_, e1), (s2, _) in zip(moves, moves[1:], strict=False):
        assert s2 - e1 >= cfg.min_hold_s - 1e-6
    return moves


def test_no_suggestions_is_road() -> None:
    assert build_camera_path([], 30.0) == [CameraKeyframe(0.0, 0.0, -8.0, 100.0)]


def test_road_to_rider_is_smooth_and_limited() -> None:
    p = build_camera_path([ViewSuggestion(0, "road"), ViewSuggestion(10, "rider")], 30.0)
    moves = check_path(p)
    assert len(moves) == 1
    start, end = moves[0]
    assert start < 10 < end  # centred on the suggested time
    assert end - start >= 1.5 * 180 / CFG.max_speed_deg_s - 1e-6
    assert p[-1].yaw_deg == -180.0  # 180 wraps to -180
    validate_spec(ClipSpec(Path("a"), 0, 30, Path("b"), tuple(p)))  # renderer accepts it


def test_yaw_takes_shortest_arc_across_wrap() -> None:
    sug = [ViewSuggestion(0, "custom", 170, 0), ViewSuggestion(10, "custom", -170, 0)]
    p = build_camera_path(sug, 30.0)
    moves = check_path(p)
    assert len(moves) == 1
    assert moves[0][1] - moves[0][0] < 1.5  # a 20 degree move, not 340
    assert all(
        abs(shortest_arc(a.yaw_deg, b.yaw_deg)) <= 20.0 + 1e-6
        for a, b in zip(p, p[1:], strict=False)
    )


def test_hold_time_drops_flip_flops() -> None:
    sug = [
        ViewSuggestion(0, "road"),
        ViewSuggestion(8, "rider"),
        ViewSuggestion(9, "road"),  # too soon after the move: dropped
        ViewSuggestion(10, "scenery-left"),  # also too soon
        ViewSuggestion(25, "scenery-right"),
    ]
    p = build_camera_path(sug, 40.0)
    assert len(check_path(p)) == 2
    assert p[-1].yaw_deg == 90.0


def test_move_that_cannot_finish_before_end_is_dropped() -> None:
    p = build_camera_path([ViewSuggestion(0, "road"), ViewSuggestion(19.5, "rider")], 20.0)
    assert len(p) == 1


def test_first_suggestion_late_starts_on_road() -> None:
    p = build_camera_path([ViewSuggestion(12, "scenery-left")], 30.0)
    assert p[0].yaw_deg == 0.0
    assert p[-1].yaw_deg == -90.0
    check_path(p)


def test_bad_suggestions_ignored() -> None:
    sug = [
        ViewSuggestion(0, "road"),
        ViewSuggestion(5, "custom"),  # no yaw/pitch
        ViewSuggestion(6, "sideways"),  # unknown
        ViewSuggestion(float("nan"), "rider"),
    ]
    assert len(build_camera_path(sug, 30.0)) == 1


def test_custom_pitch_clamped() -> None:
    p = build_camera_path([ViewSuggestion(0, "custom", 10, 200)], 30.0)
    assert p[0].pitch_deg == 90.0


def test_slower_config_slows_moves() -> None:
    slow = DirectorConfig(max_speed_deg_s=20.0)
    sug = [ViewSuggestion(0, "road"), ViewSuggestion(20, "scenery-right")]
    check_path(build_camera_path(sug, 60, slow), slow)


def moment(kind: str, dur: float = 40.0, peak: float | None = 20.0) -> Moment:
    return Moment(
        kind=kind,
        start=T0,
        end=T0 + timedelta(seconds=dur),
        start_elapsed_s=100.0,
        end_elapsed_s=100.0 + dur,
        score=0.5,
        peak_elapsed_s=None if peak is None else 100.0 + peak,
    )


def test_default_fast_descent_stays_on_road() -> None:
    assert len(default_director(moment("fast_descent"))) == 1


def test_default_climb_looks_at_rider_around_peak_then_returns() -> None:
    p = default_director(moment("climb", dur=60, peak=30))
    moves = check_path(p)
    assert len(moves) == 2
    to_rider, back = moves
    assert to_rider[1] <= 30 <= back[0]  # the rider is on screen at the peak
    assert back[0] >= to_rider[1] + CFG.min_hold_s - 1e-6
    mid = [k for k in p if to_rider[1] <= k.t_s <= back[0]]
    assert mid
    assert all(abs(abs(k.yaw_deg) - 180) < 1e-6 for k in mid)
    assert p[-1].yaw_deg == 0.0


def test_default_climb_without_peak_uses_middle() -> None:
    p = default_director(moment("steep_climb", dur=60, peak=None))
    assert any(abs(abs(k.yaw_deg) - 180) < 1e-6 for k in p)


def test_default_summit_pans_to_scenery_and_stays() -> None:
    p = default_director(moment("summit", dur=20, peak=15))
    moves = check_path(p)
    assert len(moves) == 1
    assert moves[0][0] < 15 < moves[0][1]
    assert p[-1].yaw_deg == 90.0


def test_default_stop_shows_rider() -> None:
    p = default_director(moment("stop", dur=30, peak=None))
    assert abs(abs(p[-1].yaw_deg) - 180) < 1e-6


def test_default_peak_outside_window_ignored() -> None:
    check_path(default_director(moment("summit", dur=20, peak=500)))


@pytest.mark.parametrize("kind", ["climb", "summit", "fast_descent", "stop", "spot", "hr_peak"])
def test_default_paths_always_valid(kind: str) -> None:
    for dur in (8.0, 20.0, 85.0):
        check_path(default_director(moment(kind, dur=dur, peak=dur / 2)))


def test_pitch_never_exceeds_poles() -> None:
    for pitch in (90.0, -90.0, 89.99):
        p = build_camera_path(
            [ViewSuggestion(0, "custom", 0, 0), ViewSuggestion(10, "custom", 100, pitch)], 30.0
        )
        assert all(-90.0 <= k.pitch_deg <= 90.0 for k in p)
        assert p[-1].pitch_deg == pitch
        validate_spec(ClipSpec(Path("a"), 0, 30, Path("b"), tuple(p)))


def test_default_rider_pan_keeps_road_first() -> None:
    p = default_director(moment("climb", dur=60, peak=1.0))
    first_move = next(k.t_s for a, k in zip(p, p[1:], strict=False) if k.yaw_deg != a.yaw_deg)
    assert first_move >= 2.0
