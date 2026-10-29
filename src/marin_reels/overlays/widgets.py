"""The eight overlay widgets.

A widget is a small object with:

* ``enter(state)`` / ``exit(state)``: the trigger rule. ``active(was_active, state)`` applies
  them as hysteresis (once active, only ``exit`` can switch it off). ``active`` is always
  False on frames without valid telemetry.
* ``draw(canvas, state, t)``: draws the live parts onto a canvas of ``size`` design units;
  ``draw_static`` draws the parts that do not change during a clip (panel, route, profile
  outline) once, and they are cached.
* ``slots``: preferred screen slots, tried in order.

Widgets are drawn at 1080x1920 design units; the renderer scales them to the output size.
"""

from __future__ import annotations

import math
from collections.abc import Hashable
from typing import ClassVar

import numpy as np
from PIL import Image

from marin_reels.overlays.canvas import DIM, PANEL, RGBA, TRACK, WHITE, Canvas, Point
from marin_reels.overlays.config import WIDGET_NAMES, OverlayConfig
from marin_reels.overlays.telemetry import Climb, FrameState, finite

Size = tuple[int, int]


def _rgba(rgb: tuple[int, int, int], a: int = 255) -> RGBA:
    return (rgb[0], rgb[1], rgb[2], a)


def _above(x: float, thr: float) -> bool:
    return bool(x > thr)  # NaN compares False


def _below_exit(x: float, thr: float) -> bool:
    return not x >= thr  # NaN counts as "below"


def _mmss(sec: float) -> str:
    s = int(round(sec))
    h, rem = divmod(s, 3600)
    return f"{h}:{rem // 60:02d}:{rem % 60:02d}" if h else f"{rem // 60}:{rem % 60:02d}"


class Widget:
    name: ClassVar[str]
    size: ClassVar[Size]  # design units
    slots: ClassVar[tuple[str, ...]] = ("top", "bottom")
    # Left inset of unboxed widgets: room for the text shadow, which would otherwise be cut
    # off at the layer edge. The renderer shifts the layer left by this much.
    pad_x: ClassVar[int] = 0

    def __init__(self, cfg: OverlayConfig) -> None:
        self.cfg = cfg
        self.accent = _rgba(cfg.accent)
        self._static: Image.Image | None = None
        self._static_key: Hashable = None
        self._frame: Image.Image | None = None
        self._frame_key: Hashable = None

    # ---- trigger rules ------------------------------------------------------------

    def enter(self, s: FrameState) -> bool:
        raise NotImplementedError

    def exit(self, s: FrameState) -> bool:
        return not self.enter(s)

    def active(self, was_active: bool, s: FrameState) -> bool:
        if not s.valid:
            return False
        return not self.exit(s) if was_active else self.enter(s)

    # ---- drawing ------------------------------------------------------------------

    def static_key(self, s: FrameState) -> Hashable:
        return 0

    def frame_key(self, s: FrameState) -> Hashable:
        """Equal keys mean an identical picture, so the last render is reused. None: never."""
        return None

    def draw_static(self, c: Canvas, s: FrameState) -> None:
        return

    def draw(self, c: Canvas, s: FrameState, t: float) -> None:
        raise NotImplementedError

    def render(self, s: FrameState, scale: float, font_path: str | None) -> Image.Image:
        """RGBA image of the widget at output scale for state ``s``."""
        ctx_key = (scale, font_path)
        key = self.frame_key(s)
        key = None if key is None else (ctx_key, key)
        if key is not None and key == self._frame_key and self._frame is not None:
            return self._frame
        skey = (ctx_key, self.static_key(s))
        if self._static is None or skey != self._static_key:
            c = Canvas(*self.size, scale=scale, font_path=font_path)
            self.draw_static(c, s)
            self._static, self._static_key = c.img, skey
        c = Canvas(*self.size, scale=scale, font_path=font_path, base=self._static.copy())
        self.draw(c, s, s.t)
        img = c.finish()
        self._frame, self._frame_key = img, key
        return img


class _Threshold(Widget):
    """Widget with a plain enter-above / exit-below rule on one signal."""

    def signal(self, s: FrameState) -> float:
        raise NotImplementedError

    def thresholds(self, s: FrameState) -> tuple[float, float]:
        raise NotImplementedError

    def enter(self, s: FrameState) -> bool:
        return _above(self.signal(s), self.thresholds(s)[0])

    def exit(self, s: FrameState) -> bool:
        return _below_exit(self.signal(s), self.thresholds(s)[1])


# ---- minimal number widgets ----------------------------------------------------------


class SpeedWidget(_Threshold):
    name = "speed"
    size = (580, 250)
    pad_x = 40
    slots = ("top", "bottom")

    def signal(self, s: FrameState) -> float:
        return s.speed_trig_kmh

    def thresholds(self, s: FrameState) -> tuple[float, float]:
        return self.cfg.speed_enter_kmh, self.cfg.speed_exit_kmh

    def frame_key(self, s: FrameState) -> Hashable:
        return round(s.speed_kmh) if finite(s.speed_kmh) else None

    def draw(self, c: Canvas, s: FrameState, t: float) -> None:
        txt = str(round(s.speed_kmh)) if finite(s.speed_kmh) else "--"
        p = self.pad_x
        w = c.text(p, 190, txt, 200)
        x = max(w, c.text_width("00", 200)) + 18
        c.text(p + x, 190, "km/h", 62, DIM)
        c.rrect((p + 6, 218, p + 106, 226), 4, self.accent)


class GradeWidget(_Threshold):
    name = "grade"
    size = (500, 260)
    pad_x = 40
    slots = ("top", "bottom")

    def signal(self, s: FrameState) -> float:
        return s.grade_pct

    def thresholds(self, s: FrameState) -> tuple[float, float]:
        return self.cfg.grade_enter_pct, self.cfg.grade_exit_pct

    def frame_key(self, s: FrameState) -> Hashable:
        return round(s.grade_pct, 1) if finite(s.grade_pct) else None

    def draw(self, c: Canvas, s: FrameState, t: float) -> None:
        p = self.pad_x
        c.text(p + 4, 52, "GRADE", 46, self.accent)
        txt = f"{s.grade_pct:.1f}" if finite(s.grade_pct) else "--"
        w = c.text(p, 218, txt, 180)
        c.text(p + w + 8, 218, "%", 84, DIM)


class HeartRateWidget(_Threshold):
    name = "heart_rate"
    size = (500, 210)
    pad_x = 40
    slots = ("top", "bottom")

    def signal(self, s: FrameState) -> float:
        return s.hr_trig_bpm

    def thresholds(self, s: FrameState) -> tuple[float, float]:
        m = s.ctx.max_hr
        return m * self.cfg.hr_enter_frac, m * self.cfg.hr_exit_frac

    def draw(self, c: Canvas, s: FrameState, t: float) -> None:
        frac = s.hr_phase % 1.0 if finite(s.hr_phase) else 0.0
        pulse = 1.0 + 0.24 * math.exp(-7.0 * frac)
        p = self.pad_x
        _heart(c, p + 62, 100, 3.7 * pulse, self.accent)
        txt = str(round(s.hr_bpm)) if finite(s.hr_bpm) else "--"
        w = c.text(p + 150, 148, txt, 150)
        c.text(p + 150 + max(w, c.text_width("000", 150)) + 14, 148, "bpm", 50, DIM)


def _heart(c: Canvas, cx: float, cy: float, u: float, fill: RGBA) -> None:
    pts: list[Point] = []
    for i in range(72):
        a = 2 * math.pi * i / 72
        x = 16 * math.sin(a) ** 3
        y = 13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)
        pts.append((cx + x * u, cy - (y - 2.0) * u))
    c.polygon(pts, fill)


class PowerWidget(_Threshold):
    """Bike-computer style gauge."""

    name = "power"
    size = (460, 340)
    slots = ("bottom", "top")

    def signal(self, s: FrameState) -> float:
        return s.power_trig_w

    def thresholds(self, s: FrameState) -> tuple[float, float]:
        n = s.ctx.normal_power_w
        return n * self.cfg.power_enter_factor, n * self.cfg.power_exit_factor

    def gauge_max(self, s: FrameState) -> float:
        if self.cfg.power_gauge_max_w:
            return float(self.cfg.power_gauge_max_w)
        peak = s.ctx.peak_power_w
        return max(math.ceil(peak / 100.0) * 100.0, 100.0) if finite(peak) else 1000.0

    def frame_key(self, s: FrameState) -> Hashable:
        return round(s.power_w) if finite(s.power_w) else None

    def draw_static(self, c: Canvas, s: FrameState) -> None:
        c.rrect((0, 0, 460, 340), 40, PANEL)
        c.arc(230, 232, 160, 150, 390, 26, TRACK)
        c.text(230, 52, "POWER", 32, self.accent, "m")

    def draw(self, c: Canvas, s: FrameState, t: float) -> None:
        p = s.power_w if finite(s.power_w) else 0.0
        frac = min(max(p / self.gauge_max(s), 0.0), 1.0)
        if frac > 0.01:
            c.arc(230, 232, 160, 150, 150 + 240 * frac, 26, self.accent)
        c.text(230, 255, str(round(p)) if finite(s.power_w) else "--", 112, WHITE, "m")
        c.text(230, 308, "W", 42, DIM, "m")


# ---- graphical widgets ---------------------------------------------------------------


class ElevationProfileWidget(Widget):
    """Climb profile that fills with the accent colour as you climb."""

    name = "elevation_profile"
    size = (840, 300)
    slots = ("bottom", "top")
    PLOT = (40.0, 100.0, 800.0, 262.0)  # x0, y0, x1, y1

    def _climb(self, s: FrameState) -> Climb | None:
        """The climb being drawn; stays valid through the fade-out just after the top."""
        return s.ctx.climb_at(s.elapsed, self.cfg.fade_s + 0.5)

    def enter(self, s: FrameState) -> bool:
        c = s.ctx.climb_at(s.elapsed)
        return c is not None and c.top_elapsed - s.elapsed > self.cfg.elev_min_remaining_s

    def exit(self, s: FrameState) -> bool:
        return s.ctx.climb_at(s.elapsed) is None

    def static_key(self, s: FrameState) -> Hashable:
        c = self._climb(s)
        return None if c is None else c.start_elapsed

    def _xy(self, d: np.ndarray, a: np.ndarray, d_max: float, lo: float, hi: float) -> list[Point]:
        x0, y0, x1, y1 = self.PLOT
        xs = x0 + d / max(d_max, 1.0) * (x1 - x0)
        ys = y1 - (a - lo) / max(hi - lo, 1.0) * (y1 - y0)
        return [(float(x), float(y)) for x, y in zip(xs, ys, strict=True)]

    @staticmethod
    def _scale(cl: Climb) -> tuple[float, float, float]:
        lo, hi = float(cl.alt_m.min()), float(cl.alt_m.max())
        pad = max((hi - lo) * 0.12, 3.0)
        return float(cl.dist_m[-1]), lo - pad, hi + pad

    def draw_static(self, c: Canvas, s: FrameState) -> None:
        cl = self._climb(s)
        if cl is None:
            return
        d_max, lo, hi = self._scale(cl)
        x0, _y0, x1, y1 = self.PLOT
        c.rrect((0, 0, 840, 300), 40, PANEL)
        pts = self._xy(cl.dist_m, cl.alt_m, d_max, lo, hi)
        c.polygon([(x0, y1), *pts, (x1, y1)], TRACK)
        c.line(pts, 4, (255, 255, 255, 120))

    def draw(self, c: Canvas, s: FrameState, t: float) -> None:
        cl = self._climb(s)
        if cl is None:
            return
        d_max, lo, hi = self._scale(cl)
        x0, _y0, _x1, y1 = self.PLOT
        d_now = min(max(s.dist_m - cl.start_dist_m, 0.0), d_max) if finite(s.dist_m) else 0.0
        m = cl.dist_m <= d_now
        d = np.append(cl.dist_m[m], d_now)
        a_now = float(np.interp(d_now, cl.dist_m, cl.alt_m))
        a = np.append(cl.alt_m[m], a_now)
        pts = self._xy(d, a, d_max, lo, hi)
        if len(pts) >= 2:
            c.polygon([(x0, y1), *pts, (pts[-1][0], y1)], (*self.accent[:3], 205))
            c.line(pts, 6, WHITE)
        px, py = pts[-1]
        c.ellipse(px, py, 15, (*self.accent[:3], 255))
        c.ellipse(px, py, 8, WHITE)
        gain = max(a_now - cl.start_alt, 0.0)
        c.text(40, 72, f"+{gain:.0f} m", 60)
        c.text(800, 70, f"{a_now:.0f} m", 44, DIM, "r")


class PowerGraphWidget(Widget):
    """Rolling power trace for a sprint or attack."""

    name = "power_graph"
    size = (840, 290)
    slots = ("bottom", "top")
    PLOT = (40.0, 92.0, 800.0, 258.0)

    def enter(self, s: FrameState) -> bool:
        return _above(s.power_trig_w, s.ctx.normal_power_w * self.cfg.graph_enter_factor)

    def exit(self, s: FrameState) -> bool:
        return _below_exit(s.power_trig_w, s.ctx.normal_power_w * self.cfg.graph_exit_factor)

    def y_max(self, s: FrameState) -> float:
        peak = s.ctx.peak_power_w
        base = max(s.ctx.normal_power_w * 2.0, 200.0)
        return max(base, math.ceil(peak * 1.1 / 100.0) * 100.0) if finite(peak) else base

    def draw_static(self, c: Canvas, s: FrameState) -> None:
        c.rrect((0, 0, 840, 290), 40, PANEL)
        c.text(40, 62, "POWER", 36, self.accent)

    def draw(self, c: Canvas, s: FrameState, t: float) -> None:
        tel = s.tel
        x0, y0, x1, y1 = self.PLOT
        win = max(int(self.cfg.graph_window_s * tel.fps), 2)
        k0 = max(s.k - win, 0)
        ys = tel.power_w[k0 : s.k + 1]
        n = len(ys)
        ymax = self.y_max(s)
        # x runs over the full window, so the trace scrolls in from the right
        xs = x1 - (np.arange(n)[::-1] / win) * (x1 - x0)
        norm = s.ctx.normal_power_w
        if finite(norm):
            ny = y1 - min(norm / ymax, 1.0) * (y1 - y0)
            c.line([(x0, ny), (x1, ny)], 3, (255, 255, 255, 140), dash=14)
            c.text(x1, ny - 10, "normal", 28, DIM, "r")
        run: list[Point] = []
        runs: list[list[Point]] = []
        for x, p in zip(xs[::2], ys[::2], strict=True):
            if math.isnan(p):
                if run:
                    runs.append(run)
                run = []
            else:
                run.append((float(x), float(y1 - min(max(p, 0.0) / ymax, 1.0) * (y1 - y0))))
        if run:
            runs.append(run)
        for r in runs:
            if len(r) >= 2:
                c.polygon([(r[0][0], y1), *r, (r[-1][0], y1)], (*self.accent[:3], 90))
                c.line(r, 6, self.accent)
        if runs and runs[-1]:
            lx, ly = runs[-1][-1]
            c.ellipse(lx, ly, 11, WHITE)
        c.text(800, 70, f"{s.power_w:.0f} W" if finite(s.power_w) else "-- W", 56, WHITE, "r")


class MiniMapWidget(Widget):
    name = "mini_map"
    size = (400, 450)
    slots = ("top", "bottom")
    BOX = (22.0, 22.0, 378.0, 378.0)

    def __init__(self, cfg: OverlayConfig) -> None:
        super().__init__(cfg)
        self._proj: tuple[float, float, float, float, float] = (0.0, 0.0, 1.0, 0.0, 0.0)

    def enter(self, s: FrameState) -> bool:
        return bool(s.tel.map_on[s.k])

    def static_key(self, s: FrameState) -> Hashable:
        return id(s.tel)

    def _project(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        lat0, lon0, scale, ox, oy = self._proj
        x = (lon - lon0) * math.cos(math.radians(lat0)) * scale + ox
        y = -(lat - lat0) * scale + oy
        return np.stack([x, y], axis=1)

    def draw_static(self, c: Canvas, s: FrameState) -> None:
        cfg, ctx, tel = self.cfg, s.ctx, s.tel
        c.rrect((0, 0, 400, 450), 40, PANEL)
        x0, y0, x1, y1 = self.BOX
        c.rrect(self.BOX, 26, (255, 255, 255, 22))
        lo = float(tel.e[tel.pre]) - cfg.map_context_s
        hi = float(tel.e[-1]) + cfg.map_context_s
        m = (ctx.route_t >= lo) & (ctx.route_t <= hi) & np.isfinite(ctx.route_lat)
        lat, lon, rt = ctx.route_lat[m], ctx.route_lon[m], ctx.route_t[m]
        if len(lat) == 0:
            return
        lat0, lon0 = float(lat.mean()), float(lon.mean())
        cosl = math.cos(math.radians(lat0))
        ex = (lon - lon0) * cosl
        ey = lat - lat0
        span = max(float(np.ptp(ex)), float(np.ptp(ey)), 1e-6)
        pad = 34.0
        scale = (min(x1 - x0, y1 - y0) - 2 * pad) / span
        ox = (x0 + x1) / 2 - (float(ex.min()) + float(ex.max())) / 2 * scale
        oy = (y0 + y1) / 2 + (float(ey.min()) + float(ey.max())) / 2 * scale
        self._proj = (lat0, lon0, scale, ox, oy)
        xy = self._project(lat, lon)
        in_clip = (rt >= float(tel.e[tel.pre])) & (rt <= float(tel.e[-1]))
        for sel, width, colour in (
            (np.ones(len(rt), bool), 7, (255, 255, 255, 110)),
            (in_clip, 9, self.accent),
        ):
            for seg in _split(xy, sel, np.diff(rt, prepend=rt[0]) > self.cfg.max_gap_s):
                c.line(seg, width, colour)

    def draw(self, c: Canvas, s: FrameState, t: float) -> None:
        if finite(s.lat) and finite(s.lon):
            x, y = self._project(np.array([s.lat]), np.array([s.lon]))[0]
            c.ellipse(float(x), float(y), 22, (*self.accent[:3], 110))
            c.ellipse(float(x), float(y), 13, WHITE)
            c.ellipse(float(x), float(y), 7, self.accent)
        label = s.tel.map_label[s.k]
        if label:
            size = c.fit_size(label.upper(), 40, 360)
            c.text(200, 424, label.upper(), size, WHITE, "m")


def _split(xy: np.ndarray, sel: np.ndarray, brk: np.ndarray) -> list[list[Point]]:
    out: list[list[Point]] = []
    cur: list[Point] = []
    for (x, y), ok, b in zip(xy, sel, brk, strict=True):
        if b or not ok:
            if len(cur) >= 2:
                out.append(cur)
            cur = []
        if ok:
            cur.append((float(x), float(y)))
    if len(cur) >= 2:
        out.append(cur)
    return out


class SummitCardWidget(Widget):
    name = "summit_card"
    size = (800, 330)
    slots = ("top", "bottom")

    def enter(self, s: FrameState) -> bool:
        cl = s.ctx.summit_at(s.elapsed, self.cfg.summit_max_after_s)
        if cl is None:
            return False
        return cl.name is not None or not self.cfg.summit_requires_name

    def _shown(self, s: FrameState) -> Climb | None:
        """The climb on the card; stays valid through the fade-out after the cap."""
        return s.ctx.summit_at(s.elapsed, self.cfg.summit_max_after_s + self.cfg.fade_s + 0.5)

    def static_key(self, s: FrameState) -> Hashable:
        cl = self._shown(s)
        return None if cl is None else cl.top_elapsed

    def frame_key(self, s: FrameState) -> Hashable:
        return self.static_key(s)

    def draw(self, c: Canvas, s: FrameState, t: float) -> None:
        cl = self._shown(s)
        if cl is None:
            return
        c.rrect((0, 0, 800, 330), 40, PANEL)
        c.text(44, 70, "SUMMIT", 36, self.accent)
        name = (cl.name or "Summit").upper()
        c.text(44, 150, name, c.fit_size(name, 76, 712))
        c.rrect((44, 172, 134, 180), 4, self.accent)
        c.text(44, 222, "ELEVATION GAINED", 28, DIM)
        c.text(44, 292, f"+{cl.gain_m:.0f} m", 72)
        c.text(440, 222, "CLIMB TIME", 28, DIM)
        c.text(440, 292, _mmss(cl.time_s), 72)


_REGISTRY: dict[str, type[Widget]] = {
    w.name: w
    for w in (
        SummitCardWidget,
        MiniMapWidget,
        SpeedWidget,
        PowerWidget,
        ElevationProfileWidget,
        GradeWidget,
        HeartRateWidget,
        PowerGraphWidget,
    )
}
assert set(_REGISTRY) == set(WIDGET_NAMES)


def make_widgets(cfg: OverlayConfig) -> dict[str, Widget]:
    """Fresh widget instances for the enabled names, in priority order."""
    order = [n for n in cfg.priority if n in cfg.enabled]
    order += [n for n in cfg.enabled if n not in order]
    unknown = [n for n in order if n not in _REGISTRY]
    if unknown:
        raise ValueError(f"unknown overlay widgets: {unknown}")
    return {n: _REGISTRY[n](cfg) for n in order}
