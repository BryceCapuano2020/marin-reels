"""Every tunable for the overlay widgets, in one place."""

from __future__ import annotations

from dataclasses import dataclass, field

from marin_reels.spots import SPOTS, Spot

# Default priority order, highest first.
WIDGET_NAMES = (
    "summit_card",
    "mini_map",
    "speed",
    "power",
    "elevation_profile",
    "grade",
    "heart_rate",
    "power_graph",
)

Colour = tuple[int, int, int]


@dataclass(frozen=True)
class OverlayConfig:
    # ---- scheduling -------------------------------------------------------------
    enabled: tuple[str, ...] = WIDGET_NAMES
    # Highest priority first; decides who gets a slot when more than `max_widgets` qualify.
    priority: tuple[str, ...] = WIDGET_NAMES
    max_widgets: int = 2
    min_on_screen_s: float = 2.0  # a widget stays at least this long once shown (no flicker)
    fade_s: float = 0.3
    fade_rise_px: float = 16.0  # widgets drift up this far (1080 px design) while fading in
    max_gap_s: float = 5.0  # never interpolate across a recording gap longer than this

    # ---- layout (1080x1920 design pixels) ------------------------------------------
    safe_top_px: int = 220  # Instagram UI zones, see docs/ARCHITECTURE.md
    safe_bottom_px: int = 420
    safe_right_px: int = 140
    margin_px: int = 40  # extra breathing room inside the safe area
    accent: Colour = (255, 91, 46)
    font_path: str | None = None  # None: first system bold font found, else Pillow's default

    # ---- speed / grade ------------------------------------------------------------
    speed_enter_kmh: float = 50.0
    speed_exit_kmh: float = 40.0
    grade_enter_pct: float = 8.0
    grade_exit_pct: float = 5.0

    # ---- power (gauge and graph) --------------------------------------------------
    # "Normal" is `normal_power_w` if given, else this percentile of the ride's smoothed
    # non-zero power (same as moments.py).
    normal_power_w: float | None = None
    normal_power_percentile: float = 90.0
    power_smooth_rows: int = 5
    power_enter_factor: float = 1.5  # gauge appears above normal * this
    power_exit_factor: float = 1.2
    power_gauge_max_w: float | None = None  # None: ride peak rounded up to 100 W
    graph_enter_factor: float = 1.6  # sprint / attack
    graph_exit_factor: float = 1.25
    graph_window_s: float = 20.0

    # ---- heart rate ---------------------------------------------------------------
    max_hr: float | None = None  # None: the ride's own max
    hr_enter_frac: float = 0.90
    hr_exit_frac: float = 0.85
    hr_smooth_rows: int = 5

    # ---- climbs (elevation profile, summit card) ----------------------------------
    climb_enter_pct: float = 3.5
    climb_exit_pct: float = 1.5
    climb_min_s: float = 90.0
    climb_min_gain_m: float = 30.0
    climb_merge_gap_s: float = 30.0
    climb_break_gap_s: float = 5.0
    elev_min_remaining_s: float = 4.0  # don't pop the profile in right before the summit
    summit_requires_name: bool = True  # only climbs ending at a spot from spots.py get a card
    summit_name_slack_s: float = 15.0  # look this far either side of the top for a spot
    summit_max_after_s: float = 30.0  # sanity cap on "until the end of the clip"

    # ---- mini map -----------------------------------------------------------------
    map_open_s: float = 4.0  # shown for this long at the start of the clip
    map_spot_s: float = 4.0  # ...and this long when passing a named spot
    map_spot_merge_s: float = 60.0  # re-entering a spot within this is the same pass
    map_context_s: float = 300.0  # route shown extends this far beyond the clip
    spots: tuple[Spot, ...] = field(default=SPOTS)
