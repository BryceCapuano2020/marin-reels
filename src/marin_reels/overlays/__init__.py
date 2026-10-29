"""Data overlay widgets, composited as a transparent video track.

Public API:

* :func:`plan_overlays` - which widgets are on screen when (pure, no drawing)
* :func:`render_overlay_track` - transparent ``.mov`` for ffmpeg to composite
* :func:`render_preview_png` - one frame, for checking the style
* :class:`OverlayConfig` - every threshold and layout knob
"""

from marin_reels.overlays.config import WIDGET_NAMES, OverlayConfig
from marin_reels.overlays.plan import Layout, Segment, plan_overlays
from marin_reels.overlays.render import render_overlay_track, render_preview_png

__all__ = [
    "WIDGET_NAMES",
    "Layout",
    "OverlayConfig",
    "Segment",
    "plan_overlays",
    "render_overlay_track",
    "render_preview_png",
]
