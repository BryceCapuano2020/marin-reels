"""Virtual director: turn view suggestions into a smooth camera path for ``render.py``.

Suggestions are ``(t_s, view)`` pairs ("be looking at the rider from 12 s"). The path
builder turns them into :class:`~marin_reels.render.CameraKeyframe`s that the renderer
interpolates linearly, with these guarantees (all tunable in :class:`DirectorConfig`):

* no whip pans: yaw and pitch each move at most ``max_speed_deg_s`` (moves are eased with
  smoothstep, sampled at ``ease_steps`` keyframes, so the peak speed is budgeted at 1.5x
  the average), yaw always takes the shortest arc and is wrapped to [-180, 180);
* a view is held for at least ``min_hold_s`` after a move finishes; suggestions that cannot
  be honoured (too soon, too late, or the move would not finish before the clip ends) are
  dropped;
* a move is centred on its suggested time (the cut "happens" at ``t_s``).

:func:`default_director` is the rule-based director that needs no Gemini.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from marin_reels.moments import Moment
from marin_reels.render import CameraKeyframe, wrap_yaw

VIEWS = ("road", "rider", "scenery-left", "scenery-right", "custom")


@dataclass(frozen=True)
class ViewPreset:
    yaw_deg: float
    pitch_deg: float
    fov_deg: float


@dataclass(frozen=True)
class ViewSuggestion:
    """Look at ``view`` from ``t_s`` (clip seconds). ``custom`` needs yaw/pitch."""

    t_s: float
    view: str
    yaw_deg: float | None = None
    pitch_deg: float | None = None


@dataclass(frozen=True)
class DirectorConfig:
    road: ViewPreset = ViewPreset(0.0, -8.0, 100.0)  # same as render.DEFAULT_KEYFRAME
    rider: ViewPreset = ViewPreset(180.0, 0.0, 90.0)
    scenery_left: ViewPreset = ViewPreset(-90.0, 4.0, 105.0)
    scenery_right: ViewPreset = ViewPreset(90.0, 4.0, 105.0)
    custom_fov_deg: float = 100.0
    max_speed_deg_s: float = 80.0  # per axis, peak (eased moves are budgeted at 1.5x average)
    max_fov_speed_deg_s: float = 30.0
    min_transition_s: float = 0.8
    min_hold_s: float = 3.0  # hold a view this long after a move ends before moving again
    max_late_s: float = 2.0  # drop a suggestion that would have to start this late
    ease_steps: int = 6
    # default_director rules
    rider_dwell_s: float = 9.0  # time between the pan to the rider and the pan back
    rider_kinds: tuple[str, ...] = ("climb", "steep_climb", "power_spike", "hr_peak")
    scenery_kinds: tuple[str, ...] = ("summit",)
    scenery_side: str = "scenery-right"
    stop_kinds: tuple[str, ...] = ("stop",)
    min_road_s: float = 2.0  # road shown before the first pan to the rider
    fallback_peak_frac: float = 0.5  # where to look at the rider when a moment has no peak

    def preset(self, view: str) -> ViewPreset:
        return {
            "road": self.road,
            "rider": self.rider,
            "scenery-left": self.scenery_left,
            "scenery-right": self.scenery_right,
        }[view]


def shortest_arc(a: float, b: float) -> float:
    """Signed degrees to turn from yaw ``a`` to yaw ``b`` (in [-180, 180))."""
    return (b - a + 180.0) % 360.0 - 180.0


def _resolve(s: ViewSuggestion, cfg: DirectorConfig) -> ViewPreset | None:
    if s.view == "custom" or (s.view not in VIEWS and s.yaw_deg is not None):
        if s.yaw_deg is None or s.pitch_deg is None:
            return None
        if not (math.isfinite(s.yaw_deg) and math.isfinite(s.pitch_deg)):
            return None
        return ViewPreset(_wrap(s.yaw_deg), max(-90.0, min(90.0, s.pitch_deg)), cfg.custom_fov_deg)
    if s.view in VIEWS:
        return cfg.preset(s.view)
    return None


def _same(a: ViewPreset, b: ViewPreset) -> bool:
    return (
        abs(shortest_arc(a.yaw_deg, b.yaw_deg)) < 1.0
        and abs(a.pitch_deg - b.pitch_deg) < 1.0
        and abs(a.fov_deg - b.fov_deg) < 1.0
    )


def _wrap(yaw: float) -> float:
    y = wrap_yaw(yaw)
    return -180.0 if y >= 180.0 else y  # float rounding can land exactly on +180


def _pitch(p: float) -> float:
    return max(-90.0, min(90.0, p))


def _smoothstep(x: float) -> float:
    return x * x * (3.0 - 2.0 * x)


def _move_duration(a: ViewPreset, b: ViewPreset, cfg: DirectorConfig) -> float:
    angle = max(abs(shortest_arc(a.yaw_deg, b.yaw_deg)), abs(b.pitch_deg - a.pitch_deg))
    d = 1.5 * angle / cfg.max_speed_deg_s  # smoothstep peaks at 1.5x the average speed
    d = max(d, 1.5 * abs(b.fov_deg - a.fov_deg) / cfg.max_fov_speed_deg_s)
    return max(d, cfg.min_transition_s)


def build_camera_path(
    suggestions: Sequence[ViewSuggestion], duration_s: float, cfg: DirectorConfig | None = None
) -> list[CameraKeyframe]:
    """Smooth, rate-limited keyframes (clip-relative seconds) following ``suggestions``."""
    cfg = cfg or DirectorConfig()
    duration_s = max(duration_s, 0.0)
    targets: list[tuple[float, ViewPreset]] = []
    for s in sorted(suggestions, key=lambda s: s.t_s):
        preset = _resolve(s, cfg)
        if preset is None or not math.isfinite(s.t_s):
            continue
        t = max(0.0, min(s.t_s, duration_s))
        if targets and targets[-1][0] == t:
            targets[-1] = (t, preset)
        else:
            targets.append((t, preset))
    if not targets or targets[0][0] > 0.0:
        targets.insert(0, (0.0, cfg.road))
    cur = targets[0][1]
    path = [CameraKeyframe(0.0, _wrap(cur.yaw_deg), cur.pitch_deg, cur.fov_deg)]
    free_from = cfg.min_hold_s  # earliest time the next move may start
    for t, tgt in targets[1:]:
        if _same(cur, tgt):
            continue
        d = _move_duration(cur, tgt, cfg)
        start = max(t - d / 2.0, free_from)
        if start - (t - d / 2.0) > cfg.max_late_s or start + d > duration_s:
            continue
        if path[-1].t_s < start - 1e-6:
            path.append(CameraKeyframe(start, _wrap(cur.yaw_deg), cur.pitch_deg, cur.fov_deg))
        dyaw = shortest_arc(cur.yaw_deg, tgt.yaw_deg)
        for i in range(1, cfg.ease_steps + 1):
            f = i / cfg.ease_steps
            e = _smoothstep(f)
            path.append(
                CameraKeyframe(
                    start + d * f,
                    _wrap(cur.yaw_deg + dyaw * e) if i < cfg.ease_steps else _wrap(tgt.yaw_deg),
                    _pitch(cur.pitch_deg + (tgt.pitch_deg - cur.pitch_deg) * e)
                    if i < cfg.ease_steps
                    else _pitch(tgt.pitch_deg),
                    cur.fov_deg + (tgt.fov_deg - cur.fov_deg) * e
                    if i < cfg.ease_steps
                    else tgt.fov_deg,
                )
            )
        cur = tgt
        free_from = start + d + cfg.min_hold_s
    return path


def default_suggestions(moment: Moment, cfg: DirectorConfig | None = None) -> list[ViewSuggestion]:
    """Rule-based view plan for a moment (no Gemini).

    * road ahead by default;
    * effort moments (climbs, power spikes, HR peaks): look at the rider around
      ``moment.peak_elapsed_s`` for ``rider_dwell_s``, then back to the road;
    * summits: pan to the view (``scenery_side``) at the top and stay there;
    * stops: look at the rider (the face is the content when the bike is still).
    """
    cfg = cfg or DirectorConfig()
    dur = moment.duration_s
    peak = (
        moment.peak_elapsed_s - moment.start_elapsed_s
        if moment.peak_elapsed_s is not None
        else None
    )
    if peak is not None and not 0.0 <= peak <= dur:
        peak = None
    out = [ViewSuggestion(0.0, "road")]
    if moment.kind in cfg.rider_kinds:
        c = peak if peak is not None else dur * cfg.fallback_peak_frac
        # keep a little road first: the pan (centred on c - dwell/2) must start after min_road_s
        lead = cfg.min_road_s + _move_duration(cfg.road, cfg.rider, cfg) / 2
        if dur >= 2 * lead + cfg.rider_dwell_s:
            c = max(c, lead + cfg.rider_dwell_s / 2)
        out += [
            ViewSuggestion(c - cfg.rider_dwell_s / 2, "rider"),
            ViewSuggestion(c + cfg.rider_dwell_s / 2, "road"),
        ]
    elif moment.kind in cfg.scenery_kinds:
        c = peak if peak is not None else dur * 0.7
        out.append(ViewSuggestion(c, cfg.scenery_side))
    elif moment.kind in cfg.stop_kinds:
        out.append(ViewSuggestion(min(cfg.min_hold_s, dur / 2), "rider"))
    return out


def default_director(moment: Moment, cfg: DirectorConfig | None = None) -> list[CameraKeyframe]:
    cfg = cfg or DirectorConfig()
    return build_camera_path(default_suggestions(moment, cfg), moment.duration_s, cfg)
