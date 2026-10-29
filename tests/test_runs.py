import numpy as np

from marin_reels.runs import hysteresis, merge_close

NO = [False] * 12


def test_run_starts_above_enter_and_extends_back_to_exit() -> None:
    v = [0, 6, 6, 9, 6, 6, 3, 0, 0, 0, 0, 0]
    assert hysteresis([float(x) for x in v], 8.0, 5.0, NO) == [(1, 5)]


def test_never_enters_without_passing_enter() -> None:
    assert hysteresis([7.0] * 12, 8.0, 5.0, NO) == []


def test_nan_ends_run_and_does_not_start_one() -> None:
    nan = float("nan")
    v = [0, 9, 9, nan, 9, 9, 0, 0, 0, 0, 0, 0]
    assert hysteresis(v, 8.0, 5.0, NO) == [(1, 2), (4, 5)]


def test_break_ends_run_and_blocks_backward_extension() -> None:
    brk = [False] * 12
    brk[3] = True  # row 3 follows a recording gap
    v = [6.0, 6.0, 6.0, 6.0, 9.0, 9.0, 0.0, 0, 0, 0, 0, 0]
    # extension back from row 4 stops at the break (row 3), not row 0
    assert hysteresis(v, 8.0, 5.0, brk) == [(3, 5)]
    v2 = [9.0, 9.0, 9.0, 9.0, 9.0, 0, 0, 0, 0, 0, 0, 0]
    assert hysteresis(v2, 8.0, 5.0, brk) == [(0, 2), (3, 4)]


def test_merge_close_by_time_gap() -> None:
    t = np.arange(12, dtype=np.float64)
    assert merge_close([(0, 1), (3, 4), (9, 10)], t, 2.0) == [(0, 4), (9, 10)]
    assert merge_close([(0, 1), (3, 4)], t, 1.0) == [(0, 1), (3, 4)]


def test_merge_close_never_across_break() -> None:
    t = np.arange(12, dtype=np.float64)
    brk = [False] * 12
    brk[2] = True
    assert merge_close([(0, 1), (3, 4)], t, 5.0, brk) == [(0, 1), (3, 4)]
    assert merge_close([(0, 1), (3, 4)], t, 5.0) == [(0, 4)]
