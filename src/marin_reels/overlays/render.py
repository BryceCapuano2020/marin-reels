"""Render the planned widgets to a transparent video (or a single preview frame).

Video format: QuickTime Animation (``qtrle``) in a ``.mov``, 32-bit ARGB. It is lossless,
supports straight alpha, and run-length coding makes the mostly-empty frames tiny and
cheap to encode. ffmpeg composites it natively (``overlay``), unlike VP9/HEVC alpha which
need special decoders. (ProRes 4444 works too but is ~10x larger and slower to encode.)

Performance: widget images are small, cached while their content is unchanged, and
pasted into one reused frame buffer; frames with nothing on screen reuse one blank buffer.
"""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw

from marin_reels.fit import FitRide
from marin_reels.overlays.config import OverlayConfig
from marin_reels.overlays.plan import Layout, Plan, Segment, build_plan

Frame = npt.NDArray[np.uint8]


def _alpha(seg: Segment, f: int, fade_f: int) -> float:
    a = min(1.0, (f - seg.start_frame) / fade_f)
    if seg.fade_out:
        a = min(a, (seg.end_frame - f) / fade_f)
    a = min(max(a, 0.0), 1.0)
    return a * a * (3 - 2 * a)  # smoothstep


class _Compositor:
    """Draws the segments active at a frame into a reused RGBA buffer."""

    def __init__(self, plan: Plan, size: tuple[int, int]) -> None:
        self.plan = plan
        self.size = size
        self.layout = Layout(plan.cfg, *size)
        self.buf: Frame = np.zeros((size[1], size[0], 4), dtype=np.uint8)
        self.dirty: list[tuple[int, int, int, int]] = []
        self.fade_f = max(1, round(plan.cfg.fade_s * plan.tel.fps))

    def clear(self) -> None:
        for x0, y0, x1, y1 in self.dirty:
            self.buf[y0:y1, x0:x1] = 0
        self.dirty = []

    def draw(self, f: int, only: list[tuple[str, str, float]] | None = None) -> Frame:
        """Compose frame ``f``; ``only`` forces (widget, slot, alpha) items instead of the plan."""
        self.clear()
        plan, cfg = self.plan, self.plan.cfg
        s = plan.tel.state(plan.tel.pre + f, plan.ctx, cfg)
        if only is None:
            items = [
                (g.widget, g.slot, _alpha(g, f, self.fade_f))
                for g in plan.segments
                if g.start_frame <= f < g.end_frame
            ]
        else:
            items = only
        k = self.layout.scale
        for name, slot, alpha in items:
            if alpha <= 0:
                continue
            img = plan.widgets[name].render(s, k, cfg.font_path)
            arr = np.asarray(img)
            h, w = arr.shape[:2]
            x, y = self.layout.origin(slot, w, h)
            x = max(x - round(plan.widgets[name].pad_x * k), 0)
            y += round(cfg.fade_rise_px * k * (1 - alpha))
            y = min(y, self.size[1] - h)
            region = self.buf[y : y + h, x : x + w]
            if alpha >= 1.0:
                region[:] = arr
            else:
                region[:] = arr
                region[..., 3] = (arr[..., 3] * alpha + 0.5).astype(np.uint8)
            self.dirty.append((x, y, x + w, y + h))
        return self.buf


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg not found on PATH")
    return exe


def render_overlay_track(
    ride: FitRide,
    start_utc: datetime,
    end_utc: datetime,
    out_path: str | Path,
    fps: int = 30,
    size: tuple[int, int] = (1080, 1920),
    config: OverlayConfig | None = None,
) -> Path:
    """Write a transparent ``.mov`` (qtrle ARGB) with one frame per clip frame.

    The video has exactly ``round((end - start) * fps)`` frames at ``fps``, so it lines up
    with the clip it will be composited onto.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plan = build_plan(ride, start_utc, end_utc, fps, config)
    comp = _Compositor(plan, size)
    cmd = [
        _ffmpeg(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{size[0]}x{size[1]}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "qtrle",
        "-pix_fmt",
        "argb",
        str(out),
    ]
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err)
        assert proc.stdin is not None
        try:
            for f in range(plan.tel.n):
                proc.stdin.write(comp.draw(f).data)
        except BrokenPipeError:
            pass
        finally:
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()
            code = proc.wait()
        if code != 0:
            err.seek(0)
            raise RuntimeError(f"ffmpeg failed ({code}): {err.read().decode(errors='replace')}")
    return out


def _backdrop(size: tuple[int, int]) -> Image.Image:
    """Bright sky-to-asphalt stand-in, for judging legibility on a preview."""
    w, h = size
    img = Image.new("RGB", size)
    d = ImageDraw.Draw(img)
    horizon = int(h * 0.52)
    for y in range(h):
        if y < horizon:
            t = y / horizon
            c = (int(150 + 85 * t), int(190 + 50 * t), int(235 + 15 * t))
        else:
            t = (y - horizon) / (h - horizon)
            c = (int(165 - 45 * t), int(165 - 45 * t), int(160 - 45 * t))
        d.line([(0, y), (w, y)], fill=c)
    d.polygon(
        [(w * 0.44, horizon), (w * 0.56, horizon), (w * 0.95, h), (w * 0.05, h)],
        fill=(110, 110, 108),
    )
    return img


def render_preview_png(
    ride: FitRide,
    at_utc: datetime,
    path: str | Path,
    config: OverlayConfig | None = None,
    size: tuple[int, int] = (1080, 1920),
    widgets: tuple[str, ...] | None = None,
    background: bool = True,
    fps: int = 30,
    preroll_s: float = 25.0,
) -> Path:
    """Render the overlay frame at ``at_utc`` to a PNG.

    By default shows whatever the trigger rules would show then (the plan is run from
    ``preroll_s`` earlier so hysteresis has history). ``widgets`` forces the named widgets
    on instead, regardless of triggers. ``background`` draws a stand-in road scene under
    the overlay so the legibility can be judged; False gives a transparent PNG.
    """
    cfg = config or OverlayConfig()
    start = at_utc - timedelta(seconds=preroll_s)
    end = at_utc + timedelta(seconds=1.0 / fps)
    plan = build_plan(ride, start, end, fps, cfg)
    comp = _Compositor(plan, size)
    f = plan.tel.n - 1
    only = None
    if widgets is not None:
        slots = iter(("top", "bottom"))
        only = [(w, next(slots), 1.0) for w in widgets]
    else:
        # judge the style at full opacity even if the widget just started fading in
        only = [(g.widget, g.slot, 1.0) for g in plan.segments if g.start_frame <= f < g.end_frame]
    frame = comp.draw(f, only)
    overlay = Image.fromarray(frame)
    if background:
        base = _backdrop(size).convert("RGBA")
        base.alpha_composite(overlay)
        overlay = base
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(out)
    return out
