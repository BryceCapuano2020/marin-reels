"""Run detection shared by moments and overlays: hysteresis runs and run merging.

A *run* is an inclusive ``(first_row, last_row)`` pair. ``brk[i]`` is True when row ``i`` follows a
recording gap, so no run may span from row ``i - 1`` to row ``i``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
Run = tuple[int, int]  # inclusive row range


def hysteresis(v: list[float], enter: float, exit_: float, brk: list[bool]) -> list[Run]:
    """Runs where ``v`` rose above ``enter`` and stayed at or above ``exit_``."""
    runs: list[Run] = []
    start: int | None = None
    for i, x in enumerate(v):
        if start is not None and brk[i]:
            runs.append((start, i - 1))
            start = None
        if start is None:
            if x > enter:
                s = i
                while s > 0 and not brk[s] and v[s - 1] >= exit_:
                    s -= 1
                start = s
        elif not x >= exit_:  # also true for NaN
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(v) - 1))
    return runs


def merge_close(
    runs: list[Run], t: FloatArray, gap_s: float, brk: list[bool] | None = None
) -> list[Run]:
    """Merge runs closer than ``gap_s``; never across a recording break if ``brk`` is given."""
    out: list[Run] = []
    for r in runs:
        if (
            out
            and t[r[0]] - t[out[-1][1]] <= gap_s
            and not (brk is not None and any(brk[out[-1][1] + 1 : r[0] + 1]))
        ):
            out[-1] = (out[-1][0], r[1])
        else:
            out.append(r)
    return out
