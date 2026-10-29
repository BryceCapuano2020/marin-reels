import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from marin_reels.fit import FitRide, RideMetadata, load_fit, records_to_frame
from marin_reels.moments import find_moments
from marin_reels.overlays import (
    Layout,
    OverlayConfig,
    Segment,
    plan_overlays,
    render_overlay_track,
    render_preview_png,
)
from marin_reels.overlays.config import WIDGET_NAMES
from marin_reels.overlays.plan import build_plan
from marin_reels.overlays.render import _Compositor
from marin_reels.overlays.telemetry import build_context, sample_telemetry

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
KMH = 1 / 3.6


@dataclass
class Seg:
    secs: int
    speed: float = 5.0
    grade: float = 0.0
    power: float | None = None
    hr: float | None = None
    gap: bool = False  # time passes but nothing is recorded


def make_ride(segs: list[Seg], lat_lon: tuple[float, float] | None = None) -> FitRide:
    recs = []
    t, dist, alt = 0, 0.0, 100.0
    for s in segs:
        for _ in range(s.secs):
            t += 1
            dist += s.speed
            alt += s.speed * s.grade / 100.0
            if s.gap:
                continue
            rec: dict[str, object] = {
                "timestamp": T0 + timedelta(seconds=t),
                "distance": dist,
                "enhanced_altitude": alt,
                "enhanced_speed": s.speed,
            }
            if s.power is not None:
                rec["power"] = s.power
            if s.hr is not None:
                rec["heart_rate"] = s.hr
            recs.append(rec)
    df = records_to_frame(recs)
    if lat_lon is not None:
        df["lat"] = lat_lon[0] + df["distance_m"] * 9e-6
        df["lon"] = lat_lon[1]
    meta = RideMetadata(
        T0, float(df["elapsed_s"].iloc[-1]), None, None, None, None, None, None, len(df)
    )
    return FitRide(df, meta)


def at(s: float) -> datetime:
    return T0 + timedelta(seconds=s)


def only(*names: str, **kw: object) -> OverlayConfig:
    return OverlayConfig(enabled=tuple(names), priority=tuple(names), **kw)  # type: ignore[arg-type]


def segs_of(segments: list[Segment], name: str) -> list[Segment]:
    return [s for s in segments if s.widget == name]


def test_speed_hysteresis() -> None:
    # 10 s slow, 10 s at 55, 10 s at 45 (between exit and enter), 10 s at 35, 10 s slow
    ride = make_ride(
        [Seg(10, 20 * KMH), Seg(10, 55 * KMH), Seg(10, 45 * KMH), Seg(10, 35 * KMH), Seg(10, 5)]
    )
    segs = segs_of(plan_overlays(ride, at(1), at(49), 30, only("speed")), "speed")
    assert len(segs) == 1
    # on at ~10 s, stays through the 45 km/h stretch, leaves around 30 s (+ fade)
    assert 9.5 < segs[0].start_s < 11.5
    assert 29 < segs[0].end_s < 33


def test_never_enters_below_threshold() -> None:
    ride = make_ride([Seg(60, 45 * KMH)])
    assert plan_overlays(ride, at(1), at(59), 30, only("speed")) == []


def test_grade_hysteresis_and_min_on_time() -> None:
    ride = make_ride([Seg(10, 5.0, 0), Seg(1, 5.0, 12), Seg(20, 5.0, 0)])
    # one-second blip above 8%: shown for at least min_on_screen_s anyway
    cfg = only("grade", min_on_screen_s=2.0)
    segs = segs_of(plan_overlays(ride, at(1), at(30), 30, cfg), "grade")
    assert len(segs) <= 1
    for s in segs:
        assert s.end_s - s.start_s >= 2.0


def test_power_gauge_and_graph_relative_to_normal() -> None:
    ride = make_ride([Seg(30, 8, power=200), Seg(10, 8, power=600), Seg(30, 8, power=200)])
    cfg = only("power", "power_graph", normal_power_w=250.0)
    segs = plan_overlays(ride, at(1), at(69), 30, cfg)
    g = segs_of(segs, "power")
    assert len(g) == 1 and 29 < g[0].start_s < 31.5
    assert len(segs_of(segs, "power_graph")) == 1
    # without a spike nothing shows
    flat = make_ride([Seg(60, 8, power=200)])
    assert plan_overlays(flat, at(1), at(59), 30, cfg) == []


def test_normal_power_derived_from_ride() -> None:
    ride = make_ride([Seg(60, 8, power=200), Seg(10, 8, power=800)])
    ctx = build_context(ride, OverlayConfig(normal_power_percentile=80.0))
    assert ctx.normal_power_w == pytest.approx(200.0, rel=0.05)
    ctx2 = build_context(ride, OverlayConfig(normal_power_w=300.0))
    assert ctx2.normal_power_w == 300.0


def test_heart_rate_top_zone() -> None:
    ride = make_ride(
        [Seg(20, 5, hr=120), Seg(20, 5, hr=178), Seg(20, 5, hr=120), Seg(5, 5, hr=180)]
    )
    segs = segs_of(
        plan_overlays(ride, at(1), at(64), 30, only("heart_rate", max_hr=180.0)), "heart_rate"
    )
    assert len(segs) >= 1
    assert 19 < segs[0].start_s < 22
    # ride-max reference: max is 180 here, zone starts at 162
    segs2 = plan_overlays(ride, at(1), at(64), 30, only("heart_rate"))
    assert segs2 and segs2[0].start_s == pytest.approx(segs[0].start_s, abs=1.0)


CLIMB = [Seg(30, 6, 0), Seg(200, 5, 6.0), Seg(40, 6, -1)]


def test_elevation_profile_during_climb_gone_at_summit() -> None:
    ride = make_ride(CLIMB)
    ctx = build_context(ride, OverlayConfig())
    assert len(ctx.climbs) == 1
    top = ctx.climbs[0].top_elapsed
    segs = segs_of(
        plan_overlays(ride, at(20), at(260), 30, only("elevation_profile")), "elevation_profile"
    )
    assert len(segs) == 1
    assert segs[0].start_s + 19 < ctx.climbs[0].start_elapsed + 3
    assert segs[0].end_s + 19 <= top + 1.0  # gone by the summit


def test_summit_card_needs_a_named_climb() -> None:
    ride = make_ride(CLIMB, lat_lon=(37.0, -122.0))
    cfg = only("summit_card")
    assert plan_overlays(ride, at(20), at(260), 30, cfg) == []  # no spot nearby
    hill = OverlayConfig().spots[0]
    spot = type(hill)("Test Hill", 37.0 + 230 * 5 * 9e-6, -122.0, 300.0)
    cfg = only("summit_card", spots=(spot,))
    ctx = build_context(ride, cfg)
    assert ctx.climbs[0].name == "Test Hill"
    segs = segs_of(plan_overlays(ride, at(20), at(260), 30, cfg), "summit_card")
    assert len(segs) == 1
    assert segs[0].start_s + 19 == pytest.approx(ctx.climbs[0].top_elapsed, abs=1.0)
    assert segs[0].end_s * 1 > 0


def test_mini_map_opening_seconds_then_leaves() -> None:
    ride = make_ride([Seg(100, 8)], lat_lon=(37.0, -122.0))
    segs = segs_of(
        plan_overlays(ride, at(10), at(60), 30, only("mini_map", map_open_s=4.0)), "mini_map"
    )
    assert len(segs) == 1
    assert segs[0].start_frame == 0
    assert 4.0 <= segs[0].end_s <= 5.0


def test_mini_map_near_named_spot() -> None:
    ride = make_ride([Seg(100, 8)], lat_lon=(37.0, -122.0))
    spot = OverlayConfig().spots[0].__class__("Here", 37.0 + 50 * 8 * 9e-6, -122.0, 100.0)
    cfg = only("mini_map", spots=(spot,), map_open_s=2.0)
    segs = segs_of(plan_overlays(ride, at(5), at(95), 30, cfg), "mini_map")
    assert len(segs) == 2  # opening, then the spot
    assert 31 < segs[1].start_s < 34  # radius 100 m entered ~300 m (37 s) in, clip starts at 5 s


def test_two_widget_cap_and_priority() -> None:
    # everything triggers at once: fast, steep, powerful, high heart rate
    ride = make_ride(
        [Seg(30, 8, 0, power=200, hr=120), Seg(60, 60 * KMH, 10, power=900, hr=180)],
        lat_lon=(37.0, -122.0),
    )
    cfg = OverlayConfig(normal_power_w=250.0)
    plan = build_plan(ride, at(20), at(90), 30, cfg)
    for f in range(plan.tel.n):
        live = [g for g in plan.segments if g.start_frame <= f < g.end_frame]
        assert len(live) <= 2
        assert len({g.slot for g in live}) == len(live)
    # in the middle of the burst the two highest-priority triggered widgets hold the screen
    mid = 60 * 30
    live_names = {g.widget for g in plan.segments if g.start_frame <= mid < g.end_frame}
    ranked = [
        n for n in cfg.priority if n in {"speed", "power", "grade", "heart_rate", "power_graph"}
    ]
    assert live_names == set(ranked[:2])


def test_no_flicker_min_on_screen() -> None:
    # alternating strong/weak triggers around the speed threshold
    ride = make_ride([Seg(3, 60 * KMH), Seg(3, 30 * KMH)] * 8)
    cfg = only("speed", min_on_screen_s=2.0)
    for s in plan_overlays(ride, at(1), at(45), 30, cfg):
        if s.end_frame < 44 * 30:
            assert s.end_s - s.start_s >= 2.0


def test_gap_hides_widgets_and_is_not_interpolated() -> None:
    ride = make_ride([Seg(20, 60 * KMH), Seg(20, 60 * KMH, gap=True), Seg(20, 60 * KMH)])
    cfg = only("speed")
    plan = build_plan(ride, at(5), at(55), 30, cfg)
    tel = plan.tel
    gap = [k for k in range(tel.total) if 22 < tel.e[k] < 38]
    assert gap and not any(tel.valid[k] for k in gap)
    assert all(np.isnan(tel.speed_kmh[k]) for k in gap)
    segs = segs_of(plan.segments, "speed")
    assert len(segs) == 2
    assert segs[0].fade_out is False  # cut, not faded
    for s in segs:
        a, b = s.start_s + 5, s.end_s + 5
        assert not (a < 38 and b > 21) or b <= 21 or a >= 39  # nothing inside the gap


def test_short_dropout_is_interpolated() -> None:
    ride = make_ride([Seg(10, 5), Seg(3, 5, gap=True), Seg(10, 5)])
    ctx = build_context(ride, OverlayConfig())
    tel = sample_telemetry(ride, at(5), at(20), 30, OverlayConfig(), ctx)
    assert tel.valid[tel.pre :].all()


def test_safe_zone_and_slots() -> None:
    cfg = OverlayConfig(normal_power_w=250.0, summit_requires_name=False)
    ride = make_ride(CLIMB + [Seg(20, 60 * KMH, 0, power=900, hr=180)], lat_lon=(37.0, -122.0))
    plan = build_plan(ride, at(20), at(300), 30, cfg)
    top = plan.ctx.climbs[0].top_elapsed
    comp = _Compositor(plan, (1080, 1920))
    layout = Layout(cfg)
    x0, y0, x1, y1 = layout.safe_box()
    assert (y0, 1920 - y1, 1080 - x1) == (220, 420, 140)
    boxes = []
    for name in WIDGET_NAMES:
        # a frame where the widget has something to show
        e = {"summit_card": top + 2, "elevation_profile": top - 20}.get(name, top + 10)
        mid = int((e - plan.tel.e[plan.tel.pre]) * 30)
        s = plan.tel.state(plan.tel.pre + mid, plan.ctx, cfg)
        for slot in ("top", "bottom"):
            img = plan.widgets[name].render(s, 1.0, None)
            frame = comp.draw(mid, [(name, slot, 1.0)])
            a = frame[..., 3]
            assert a[:y0].max() == 0 and a[y1:].max() == 0 and a[:, x1:].max() == 0
            assert a.max() > 0
            ox, oy = layout.origin(slot, *img.size)
            boxes.append((slot, oy, oy + img.size[1]))
            assert oy >= y0 and oy + img.size[1] <= y1 and ox + img.size[0] <= x1
    top = max(b for sl, _a, b in boxes if sl == "top")
    bottom = min(a for sl, a, _b in boxes if sl == "bottom")
    assert top < bottom  # slots never overlap


def test_safe_zone_scaled_size() -> None:
    cfg = OverlayConfig()
    lay = Layout(cfg, 270, 480)
    assert lay.safe_box() == (0, 55, 270 - 35, 480 - 105)


def test_config_thresholds_are_used() -> None:
    ride = make_ride([Seg(30, 45 * KMH)])
    assert plan_overlays(ride, at(1), at(29), 30, only("speed")) == []
    assert plan_overlays(
        ride, at(1), at(29), 30, only("speed", speed_enter_kmh=40, speed_exit_kmh=30)
    )


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@pytest.mark.skipif(not _has_ffmpeg(), reason="ffmpeg not installed")
def test_end_to_end_render(tmp_path: Path) -> None:
    ride = make_ride([Seg(5, 60 * KMH, power=300, hr=150)], lat_lon=(37.0, -122.0))
    out = tmp_path / "overlay.mov"
    size = (270, 480)
    render_overlay_track(ride, at(1), at(2), out, fps=30, size=size, config=only("speed"))
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=pix_fmt,width,height,nb_read_frames,r_frame_rate",
            "-of",
            "default=nw=1",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    info = dict(line.split("=") for line in probe.split())
    assert info["pix_fmt"] in {"argb", "rgba", "bgra", "abgr", "yuva444p10le"}
    assert (info["width"], info["height"]) == ("270", "480")
    assert info["nb_read_frames"] == "30"
    assert info["r_frame_rate"] == "30/1"
    # composite over solid blue: widget pixels differ, corners stay blue
    comp = tmp_path / "comp.png"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=blue:s=270x480:r=30",
            "-i", str(out), "-filter_complex", "overlay,select=eq(n\\,20)", "-frames:v", "1",
            str(comp),
        ],
        check=True,
    )  # fmt: skip
    img = np.asarray(Image.open(comp).convert("RGB"))
    assert abs(img[0, 0].astype(int) - [0, 0, 255]).max() <= 4
    assert (img != np.array([0, 0, 255])).any()


def test_preview_png_synthetic(tmp_path: Path) -> None:
    ride = make_ride([Seg(60, 60 * KMH, power=300, hr=150)], lat_lon=(37.0, -122.0))
    p = render_preview_png(ride, at(40), tmp_path / "p.png", only("speed"), size=(270, 480))
    img = Image.open(p)
    assert img.size == (270, 480)


FAT_CAKE = Path(__file__).parent.parent / "rides" / "Fat_Cake.fit"


@pytest.mark.ride
def test_real_ride_preview(tmp_path: Path) -> None:
    if not FAT_CAKE.exists():
        pytest.skip("rides/Fat_Cake.fit not present")
    ride = load_fit(FAT_CAKE)
    ms = [m for m in find_moments(ride) if m.kind == "fast_descent"]
    assert ms
    m = max(ms, key=lambda m: float(m.tags["peak_speed_kmh"]))
    t0 = ride.data["timestamp"].iloc[0].to_pydatetime()
    assert m.peak_elapsed_s is not None
    out = render_preview_png(ride, t0 + timedelta(seconds=m.peak_elapsed_s), tmp_path / "d.png")
    assert out.stat().st_size > 1000
    segs = plan_overlays(
        ride,
        t0 + timedelta(seconds=m.start_elapsed_s),
        t0 + timedelta(seconds=m.end_elapsed_s),
        30,
    )
    assert any(s.widget == "speed" for s in segs)


def test_hysteresis_seeded_from_preroll() -> None:
    # fast (55), then 45 km/h (between exit and enter) when the clip starts
    ride = make_ride([Seg(40, 55 * KMH), Seg(40, 45 * KMH)])
    segs = segs_of(plan_overlays(ride, at(45), at(70), 30, only("speed")), "speed")
    assert len(segs) == 1 and segs[0].start_frame == 0


def test_elevation_and_summit_use_their_own_climb_through_fade_out() -> None:
    # a small climb first, then a bigger one: never fall back to the first climb
    ride = make_ride(
        [
            Seg(10, 6, 0),
            Seg(170, 5, 4.0),
            Seg(40, 6, -2),
            Seg(20, 6, 0),
            Seg(200, 5, 6.0),
            Seg(40, 6, -1),
        ],
        lat_lon=(37.0, -122.0),
    )
    cfg = OverlayConfig(summit_requires_name=False)
    plan = build_plan(ride, at(180), at(500), 30, cfg)
    c1 = plan.ctx.climbs[-1]
    assert len(plan.ctx.climbs) == 2 and c1.gain_m > plan.ctx.climbs[0].gain_m * 1.5
    elev = segs_of(plan.segments, "elevation_profile")
    assert elev and elev[-1].fade_out
    w = plan.widgets["elevation_profile"]
    for f in (elev[-1].end_frame - 1, elev[-1].end_frame - 3):  # fade-out frames
        s = plan.tel.state(plan.tel.pre + f, plan.ctx, cfg)
        assert w._climb(s) is c1  # type: ignore[attr-defined]
    summ = plan.widgets["summit_card"]
    s = plan.tel.state(
        plan.tel.pre + int((c1.top_elapsed + 30.5 - plan.tel.e[plan.tel.pre]) * 30), plan.ctx, cfg
    )
    assert summ._shown(s) is c1  # type: ignore[attr-defined]
    only_first = plan.ctx.summit_at(plan.ctx.climbs[0].top_elapsed + 1, 30)
    assert only_first is plan.ctx.climbs[0]


@pytest.mark.skipif(not _has_ffmpeg(), reason="ffmpeg not installed")
def test_render_clip_composites_overlay_track(tmp_path: Path) -> None:
    from marin_reels.render import ClipSpec, RenderConfig, render_clip

    src = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=gray:s=640x320:r=30:d=3",
         "-pix_fmt", "yuv420p", str(src)],
        check=True,
    )  # fmt: skip
    cfg = RenderConfig(width=216, height=384, preset="ultrafast", crf=30)
    ride = make_ride([Seg(10, 60 * KMH)], lat_lon=(37.0, -122.0))
    track = tmp_path / "ov.mov"
    render_overlay_track(ride, at(1), at(3), track, size=(216, 384), config=only("speed"))
    plain = render_clip(ClipSpec(src, 0.5, 2.5, tmp_path / "plain.mp4", config=cfg))
    withov = render_clip(
        ClipSpec(src, 0.5, 2.5, tmp_path / "ov.mp4", overlay_track=track, config=cfg)
    )

    def frame(video: Path, name: str) -> np.ndarray:
        png = tmp_path / f"{name}.png"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", "1.2", "-i", str(video), "-frames:v", "1", str(png)],  # noqa: E501
            check=True,
        )  # fmt: skip
        return np.asarray(Image.open(png).convert("L")).astype(int)

    a, b = frame(plain, "a"), frame(withov, "b")
    lay = Layout(OverlayConfig(), 216, 384)
    x0, y0, x1, y1 = lay.safe_box()
    assert np.abs(a - b)[y0:y1, :x1].max() > 60  # widget pixels (white text) are visible
    assert np.abs(a - b)[:y0].max() <= 4 and np.abs(a - b)[y1:].max() <= 4  # untouched elsewhere
