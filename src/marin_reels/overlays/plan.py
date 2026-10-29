"""Decide which widgets are on screen when, and where.

``plan_overlays`` is pure (no drawing): it samples the telemetry, runs every widget's
hysteresis trigger, then a small scheduler hands out the screen slots:

* at most ``max_widgets`` on screen at once (fading widgets still count);
* when more qualify, the higher priority wins; a lower-priority widget is only bumped
  after it has been on screen for ``min_on_screen_s``;
* a widget that has been shown stays at least ``min_on_screen_s`` even if its trigger
  ends, but is hidden *immediately* when the telemetry has a recording gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from marin_reels.fit import FitRide
from marin_reels.overlays.config import OverlayConfig
from marin_reels.overlays.telemetry import (
    RideContext,
    Telemetry,
    build_context,
    sample_telemetry,
)
from marin_reels.overlays.widgets import Widget, make_widgets

SLOTS = ("top", "bottom")
DESIGN_W, DESIGN_H = 1080, 1920


@dataclass(frozen=True)
class Segment:
    """One widget on screen from ``start_frame`` to ``end_frame`` (exclusive)."""

    widget: str
    slot: str
    start_frame: int
    end_frame: int
    fps: float
    fade_out: bool = True  # False when cut by a recording gap or the end of the clip

    @property
    def start_s(self) -> float:
        return self.start_frame / self.fps

    @property
    def end_s(self) -> float:
        return self.end_frame / self.fps


@dataclass(frozen=True)
class Layout:
    """Slot geometry for an output size (the design is 1080x1920)."""

    cfg: OverlayConfig
    width: int = DESIGN_W
    height: int = DESIGN_H

    @property
    def scale(self) -> float:
        return min(self.width / DESIGN_W, self.height / DESIGN_H)

    def safe_box(self) -> tuple[int, int, int, int]:
        """Pixels outside this box are covered by Instagram's own UI: (x0, y0, x1, y1)."""
        c, k = self.cfg, self.scale
        return (
            0,
            round(c.safe_top_px * k),
            self.width - round(c.safe_right_px * k),
            self.height - round(c.safe_bottom_px * k),
        )

    def origin(self, slot: str, w_px: int, h_px: int) -> tuple[int, int]:
        """Top-left pixel of a widget of the given pixel size in ``slot``."""
        _x0, y0, x1, y1 = self.safe_box()
        m = round(self.cfg.margin_px * self.scale)
        x = m
        if slot == "top":
            return x, y0 + m
        if slot == "bottom":
            return x, y1 - m - h_px
        raise ValueError(f"unknown slot {slot!r}")


@dataclass
class _Shown:
    slot: str
    start: int
    leave_at: int | None = None


@dataclass
class Plan:
    cfg: OverlayConfig
    tel: Telemetry
    ctx: RideContext
    widgets: dict[str, Widget]
    segments: list[Segment] = field(default_factory=list)


def build_plan(
    ride: FitRide,
    start_utc: datetime,
    end_utc: datetime,
    fps: float,
    cfg: OverlayConfig | None = None,
) -> Plan:
    cfg = cfg or OverlayConfig()
    ctx = build_context(ride, cfg)
    tel = sample_telemetry(ride, start_utc, end_utc, fps, cfg, ctx)
    plan = Plan(cfg, tel, ctx, make_widgets(cfg))
    plan.segments = _schedule(plan)
    return plan


def plan_overlays(
    ride: FitRide,
    start_utc: datetime,
    end_utc: datetime,
    fps: float = 30,
    config: OverlayConfig | None = None,
) -> list[Segment]:
    """Which widgets are on screen when, in which slot (pure; nothing is drawn)."""
    return build_plan(ride, start_utc, end_utc, fps, config).segments


def _schedule(plan: Plan) -> list[Segment]:
    cfg, tel = plan.cfg, plan.tel
    fps = tel.fps
    names = list(plan.widgets)  # priority order
    rank = {n: i for i, n in enumerate(names)}
    cap = min(cfg.max_widgets, len(SLOTS))
    min_on = max(1, round(cfg.min_on_screen_s * fps))
    fade = max(1, round(cfg.fade_s * fps))
    act = dict.fromkeys(names, False)
    shown: dict[str, _Shown] = {}
    out: list[Segment] = []

    def close(name: str, end: int, fade_out: bool) -> None:
        sh = shown.pop(name)
        out.append(Segment(name, sh.slot, sh.start, end, fps, fade_out))

    # Seed the hysteresis from the pre-roll, so a widget that was already on just before
    # the clip starts (e.g. speed 45 km/h after being above 50) is on at frame 0.
    for k in range(tel.pre):
        s = tel.state(k, plan.ctx, cfg)
        for n in names:
            act[n] = plan.widgets[n].active(act[n], s)

    for f in range(tel.n):
        s = tel.state(tel.pre + f, plan.ctx, cfg)
        # Hysteresis runs for every widget every frame, shown or not, so a widget that
        # was waiting for a slot still knows whether its trigger is on.
        for n in names:
            act[n] = plan.widgets[n].active(act[n], s)

        for n in list(shown):
            sh = shown[n]
            if not s.valid:
                close(n, f, False)
            elif sh.leave_at is not None:
                if f >= sh.leave_at + fade:
                    close(n, f, True)
            elif not act[n] and f - sh.start >= min_on:
                sh.leave_at = f
                if fade == 0:
                    close(n, f, True)

        if not s.valid:
            continue
        for n in names:
            if not act[n] or n in shown:
                continue
            used = {sh.slot for sh in shown.values()}
            slot = next((x for x in plan.widgets[n].slots if x not in used), None)
            if slot is not None and len(shown) < cap:
                shown[n] = _Shown(slot, f)
                continue
            # Full: bump the lowest-priority widget that outranks nothing and has had its time.
            victims = [
                v
                for v, sh in shown.items()
                if sh.leave_at is None and rank[v] > rank[n] and f - sh.start >= min_on
            ]
            if victims:
                shown[max(victims, key=lambda v: rank[v])].leave_at = f

    for n in list(shown):
        close(n, tel.n, False)
    out.sort(key=lambda g: (g.start_frame, g.widget))
    return out
