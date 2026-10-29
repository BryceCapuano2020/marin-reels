"""Tiny Pillow drawing layer: supersampled, correct alpha, cached text sprites.

Everything is positioned in *design units* (a 1080 px wide frame). A canvas has a
``scale`` (output px per design unit) and draws internally at ``ss`` times that, then
box-filters down, which gives smooth edges without any Pillow antialiasing support.

Pillow's ``ImageDraw`` on an RGBA image overwrites pixels and darkens the colour of
antialiased edges. To avoid dark fringes every primitive is drawn on a scratch layer
pre-filled with its own colour at alpha 0 and then alpha-composited.

Fonts: the first bold system font found (Arial / DejaVu / Liberation), otherwise Pillow's
bundled default (Aileron, public domain). Nothing is bundled with the package.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

RGBA = tuple[int, int, int, int]
Point = tuple[float, float]

WHITE: RGBA = (255, 255, 255, 255)
DIM: RGBA = (255, 255, 255, 190)
PANEL: RGBA = (10, 12, 16, 150)
TRACK: RGBA = (255, 255, 255, 55)

_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)

PainterFn = Callable[[ImageDraw.ImageDraw, int, int, RGBA], None]
AnyFont = ImageFont.FreeTypeFont | ImageFont.ImageFont


@lru_cache(maxsize=8)
def find_system_font(override: str | None = None) -> str | None:
    """Path of the font to use (``override`` if it exists), or None for Pillow's default."""
    candidates = (override, *_FONT_CANDIDATES) if override else _FONT_CANDIDATES
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    return None


@lru_cache(maxsize=64)
def _font(px: int, override: str | None) -> tuple[AnyFont, bool]:
    """(font, is_fallback)."""
    path = find_system_font(override)
    if path is not None:
        try:
            return ImageFont.truetype(path, px), False
        except OSError:
            pass
    return ImageFont.load_default(size=px), True


@lru_cache(maxsize=4096)
def _sprite(
    text: str, px: int, colour: RGBA, override: str | None
) -> tuple[Image.Image, int, int, float]:
    """Text with soft shadow and thin dark outline.

    Returns (image, anchor_x, anchor_y, advance) where the anchor is the left end of the
    baseline inside the image.
    """
    font, fallback = _font(px, override)
    outline = max(1, round(px * 0.035))
    bold = max(1, round(px * 0.025)) if fallback else 0  # fake weight for the thin default
    blur = max(2, round(px * 0.06))
    off = max(1, round(px * 0.04))
    left, top, right, bottom = font.getbbox(text, anchor="ls", stroke_width=outline + bold)
    pad = blur * 3 + off
    w, h = int(right - left) + 2 * pad, int(bottom - top) + 2 * pad
    ax, ay = pad - int(left), pad - int(top)

    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).text(
        (ax, ay + off),
        text,
        font=font,
        anchor="ls",
        fill=(0, 0, 0, 150),
        stroke_width=outline + bold,
        stroke_fill=(0, 0, 0, 150),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(blur))
    rim = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(rim).text(
        (ax, ay),
        text,
        font=font,
        anchor="ls",
        fill=(0, 0, 0, 110),
        stroke_width=outline + bold,
        stroke_fill=(0, 0, 0, 110),
    )
    fill = Image.new("RGBA", (w, h), (*colour[:3], 0))
    ImageDraw.Draw(fill).text(
        (ax, ay),
        text,
        font=font,
        anchor="ls",
        fill=colour,
        stroke_width=bold,
        stroke_fill=colour,
    )
    shadow.alpha_composite(rim)
    shadow.alpha_composite(fill)
    return shadow, ax, ay, float(font.getlength(text))


def _paste(dst: Image.Image, src: Image.Image, x: int, y: int) -> None:
    """alpha_composite that tolerates sources hanging off the destination."""
    sx0, sy0 = max(0, -x), max(0, -y)
    sx1, sy1 = min(src.width, dst.width - x), min(src.height, dst.height - y)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    if (sx0, sy0, sx1, sy1) != (0, 0, src.width, src.height):
        src = src.crop((sx0, sy0, sx1, sy1))
    dst.alpha_composite(src, (x + sx0, y + sy0))


def _dashes(pts: Sequence[Point], dash: float) -> list[tuple[Point, Point]]:
    out: list[tuple[Point, Point]] = []
    on = True
    left = dash
    for (x0, y0), (x1, y1) in zip(pts, pts[1:], strict=False):
        seg = math.hypot(x1 - x0, y1 - y0)
        pos = 0.0
        while pos < seg:
            step = min(left, seg - pos)
            if on:
                a, b = pos / seg, (pos + step) / seg
                out.append(
                    (
                        (x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
                        (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b),
                    )
                )
            pos += step
            left -= step
            if left <= 1e-9:
                on = not on
                left = dash
    return out


class Canvas:
    """A transparent RGBA drawing surface of ``w`` x ``h`` design units."""

    def __init__(
        self,
        w: float,
        h: float,
        scale: float = 1.0,
        ss: int = 2,
        font_path: str | None = None,
        base: Image.Image | None = None,
    ) -> None:
        self.w, self.h, self.scale, self.ss, self.font_path = w, h, scale, ss, font_path
        self.k = scale * ss  # big-image pixels per design unit
        self.out_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        self.big_size = (self.out_size[0] * ss, self.out_size[1] * ss)
        self.img = base if base is not None else Image.new("RGBA", self.big_size, (0, 0, 0, 0))

    # ---- plumbing -----------------------------------------------------------------

    def finish(self) -> Image.Image:
        """Downsample to the output size (Pillow premultiplies RGBA while resizing)."""
        return self.img.resize(self.out_size, Image.Resampling.BOX)

    def _paint(self, pts: Sequence[Point], pad: float, colour: RGBA, painter: PainterFn) -> None:
        k = self.k
        xs, ys = [p[0] * k for p in pts], [p[1] * k for p in pts]
        x0 = max(0, math.floor(min(xs) - pad * k))
        y0 = max(0, math.floor(min(ys) - pad * k))
        x1 = min(self.big_size[0], math.ceil(max(xs) + pad * k))
        y1 = min(self.big_size[1], math.ceil(max(ys) + pad * k))
        if x1 <= x0 or y1 <= y0:
            return
        tmp = Image.new("RGBA", (x1 - x0, y1 - y0), (*colour[:3], 0))
        painter(ImageDraw.Draw(tmp), x0, y0, colour)
        self.img.alpha_composite(tmp, (x0, y0))

    # ---- primitives (design units) ------------------------------------------------

    def rrect(self, box: tuple[float, float, float, float], radius: float, fill: RGBA) -> None:
        k = self.k
        x0, y0, x1, y1 = box

        def paint(d: ImageDraw.ImageDraw, ox: int, oy: int, c: RGBA) -> None:
            d.rounded_rectangle(
                (x0 * k - ox, y0 * k - oy, x1 * k - ox - 1, y1 * k - oy - 1), radius * k, fill=c
            )

        self._paint([(x0, y0), (x1, y1)], 1, fill, paint)

    def ellipse(self, cx: float, cy: float, r: float, fill: RGBA) -> None:
        k = self.k

        def paint(d: ImageDraw.ImageDraw, ox: int, oy: int, c: RGBA) -> None:
            d.ellipse(
                ((cx - r) * k - ox, (cy - r) * k - oy, (cx + r) * k - ox, (cy + r) * k - oy), c
            )

        self._paint([(cx - r, cy - r), (cx + r, cy + r)], 1, fill, paint)

    def polygon(self, pts: Sequence[Point], fill: RGBA) -> None:
        if len(pts) < 3:
            return
        k = self.k

        def paint(d: ImageDraw.ImageDraw, ox: int, oy: int, c: RGBA) -> None:
            d.polygon([(x * k - ox, y * k - oy) for x, y in pts], fill=c)

        self._paint(pts, 1, fill, paint)

    def line(self, pts: Sequence[Point], width: float, fill: RGBA, dash: float = 0.0) -> None:
        """Polyline with round joints and caps; ``dash`` > 0 draws dashes of that length."""
        if len(pts) < 2:
            return
        if dash > 0:
            for a, b in _dashes(pts, dash):
                self.line([a, b], width, fill)
            return
        k = self.k
        r = width * k / 2

        def paint(d: ImageDraw.ImageDraw, ox: int, oy: int, c: RGBA) -> None:
            xy = [(x * k - ox, y * k - oy) for x, y in pts]
            d.line(xy, fill=c, width=max(1, round(width * k)), joint="curve")
            for x, y in (xy[0], xy[-1]):
                d.ellipse((x - r, y - r, x + r, y + r), fill=c)

        self._paint(pts, width, fill, paint)

    def arc(
        self, cx: float, cy: float, r: float, a0: float, a1: float, width: float, fill: RGBA
    ) -> None:
        """Arc from angle a0 to a1 (degrees, clockwise from 3 o'clock) with round caps.

        ``r`` is the outer radius.
        """
        if a1 <= a0:
            return
        k = self.k
        rr = r - width / 2  # centre-line radius

        def paint(d: ImageDraw.ImageDraw, ox: int, oy: int, c: RGBA) -> None:
            box = ((cx - r) * k - ox, (cy - r) * k - oy, (cx + r) * k - ox, (cy + r) * k - oy)
            d.arc(box, a0, a1, fill=c, width=max(1, round(width * k)))
            e = width * k / 2
            for a in (a0, a1):
                x = (cx + rr * math.cos(math.radians(a))) * k - ox
                y = (cy + rr * math.sin(math.radians(a))) * k - oy
                d.ellipse((x - e, y - e, x + e, y + e), fill=c)

        self._paint([(cx - r, cy - r), (cx + r, cy + r)], 2, fill, paint)

    # ---- text ---------------------------------------------------------------------

    def _sprite(self, text: str, size: float, colour: RGBA) -> tuple[Image.Image, int, int, float]:
        return _sprite(text, max(4, round(size * self.k)), colour, self.font_path)

    def text_width(self, text: str, size: float) -> float:
        if not text:
            return 0.0
        return self._sprite(text, size, WHITE)[3] / self.k

    def text(
        self, x: float, y: float, text: str, size: float, colour: RGBA = WHITE, anchor: str = "l"
    ) -> float:
        """Draw ``text`` with its baseline at ``y``; ``anchor`` is l/m/r. Returns the width."""
        if not text:
            return 0.0
        img, ax, ay, adv = self._sprite(text, size, colour)
        width = adv / self.k
        x0 = x - {"l": 0.0, "m": width / 2, "r": width}[anchor]
        _paste(self.img, img, round(x0 * self.k) - ax, round(y * self.k) - ay)
        return width

    def fit_size(self, text: str, size: float, max_width: float) -> float:
        """Largest font size <= ``size`` for which ``text`` fits in ``max_width``."""
        w = self.text_width(text, size)
        return size if w <= max_width or w == 0 else size * max_width / w


__all__ = ["DIM", "PANEL", "RGBA", "TRACK", "WHITE", "Canvas", "Point", "find_system_font"]
