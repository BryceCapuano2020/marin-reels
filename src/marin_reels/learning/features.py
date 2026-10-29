"""Canonical clip feature schema, extraction and numeric encoding.

Raw inputs (all optional, so partial data degrades gracefully):

* ``clip.duration_s`` and ``clip.features`` (a free-form JSON dict written by the pipeline):
  ``content_type`` (one of :data:`CONTENT_TYPES`), ``overlays`` (or the older ``widgets``): list
  of widget names, ``camera_path``: either a summary dict ``{"road_share", "rider_share",
  "scenery_share", "moves"}`` or a list of keyframes (moves = len - 1), ``face_share`` (0-1),
  ``spot``, ``scores``: ``{"telemetry", "visual_interest", "rider_reaction"}`` (0-1) and
  ``experiment``: ``{"name": ..., "arm": ...}`` and ``flags``: scoring flag strings
  (blur, too_dark, ...) whose penalties the ranker applies.
* The clip's moment (kind, score, tags, spot) for content type and telemetry tags.
* Bryce's notes, turned into signed keyword features by :data:`NOTE_RULES`.
* The post (slot, posted weekday, trial flag) when the clip has been posted.

:func:`encode_features` turns :class:`ClipFeatures` into a sparse ``{column: value}`` dict
(all values roughly in [-1, 1] by fixed scaling, so weights stay comparable between runs);
:func:`encode_frame` stacks many into a DataFrame.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from marin_reels.store import Clip, MomentRow, Note, Post, Store

CONTENT_TYPES = ("climb", "descent", "scenic", "data", "stop", "spot")
LENGTH_BUCKETS: tuple[tuple[str, float], ...] = (
    ("short", 15.0),
    ("medium", 30.0),
    ("long", 45.0),
    ("xlong", math.inf),
)
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
SCORE_KEYS = ("telemetry", "visual_interest", "rider_reaction")

_KIND_TO_TYPE = {
    "fast_descent": "descent",
    "steep_climb": "climb",
    "climb": "climb",
    "summit": "scenic",
    "power_spike": "data",
    "hr_peak": "data",
    "stop": "stop",
    "spot": "spot",
}
_SCENIC_VISUAL = 0.75  # visual_interest this high (and well above telemetry) makes a clip "scenic"

# (regex, signal, sign). A signal's value is the clamped sum of the signs of its matches.
NOTE_RULES: tuple[tuple[str, str, int], ...] = (
    (r"too long|drags?|dragged|cut (it )?shorter|shorten", "length", -1),
    (r"too short|could be longer|cut off too early", "length", 1),
    (r"more face|show (my )?face|more reaction", "face", 1),
    (r"less face|too much face", "face", -1),
    (r"great angle|good angle|nice angle|love the angle", "angle", 1),
    (r"bad angle|wrong angle|awkward angle|angle (is )?off", "angle", -1),
    (r"boring|dull|nothing happens|nothing happening", "interest", -1),
    (r"epic|stunning|beautiful|amazing view|so good|fire", "interest", 1),
    (r"wind noise|too windy|blurry|too dark|shaky", "quality", -1),
)
_POSITIVE = re.compile(r"\b(great|love|loved|good|nice|best|epic|fun|favorite|favourite|perfect)\b")
_NEGATIVE = re.compile(r"\b(bad|meh|boring|worst|hate|awful|ugly|dull|annoying|weak)\b")


@dataclass(frozen=True)
class ClipFeatures:
    clip_id: int
    length_s: float | None = None
    length_bucket: str | None = None
    content_type: str = "scenic"
    overlays: tuple[str, ...] = ()
    road_share: float | None = None
    rider_share: float | None = None
    scenery_share: float | None = None
    camera_moves: int | None = None
    face_share: float | None = None
    spot: str | None = None
    slot: str | None = None
    weekday: str | None = None
    is_trial: bool | None = None
    peak_speed_kmh: float | None = None
    gain_m: float | None = None
    grade_pct: float | None = None
    telemetry_score: float | None = None
    visual_interest: float | None = None
    rider_reaction: float | None = None
    note_signals: Mapping[str, float] = field(default_factory=dict)
    note_sentiment: float = 0.0
    experiment: Mapping[str, str] | None = None
    flags: tuple[str, ...] = ()

    @property
    def has_spot(self) -> bool:
        return self.spot is not None

    def scores(self) -> dict[str, float]:
        """The available scoring components keyed like ``ScoringWeights``."""
        raw = {
            "telemetry": self.telemetry_score,
            "visual_interest": self.visual_interest,
            "rider_reaction": self.rider_reaction,
        }
        return {k: v for k, v in raw.items() if v is not None}


def length_bucket(duration_s: float | None) -> str | None:
    if duration_s is None or not math.isfinite(duration_s) or duration_s <= 0:
        return None
    for name, upper in LENGTH_BUCKETS:
        if duration_s <= upper:
            return name
    return LENGTH_BUCKETS[-1][0]  # pragma: no cover


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _share(v: Any) -> float | None:
    f = _num(v)
    return None if f is None else min(max(f, 0.0), 1.0)


def note_features(notes: Iterable[Note | str]) -> tuple[dict[str, float], float]:
    """Signed keyword signals (``length``, ``face``, ``angle``, ``interest``, ``quality``, each
    in [-1, 1]) and an overall sentiment in [-1, 1] from the written notes."""
    signals: dict[str, float] = {}
    pos = neg = 0
    for n in notes:
        text = (n if isinstance(n, str) else n.body).lower()
        for pattern, signal, sign in NOTE_RULES:
            if re.search(pattern, text):
                signals[signal] = signals.get(signal, 0.0) + sign
        pos += len(_POSITIVE.findall(text))
        neg += len(_NEGATIVE.findall(text))
    signals = {k: min(max(v, -1.0), 1.0) for k, v in signals.items() if v != 0.0}
    total = pos + neg
    return signals, (pos - neg) / total if total else 0.0


def _content_type(
    raw: Mapping[str, Any], moment: MomentRow | None, vi: float | None, tele: float | None
) -> str:
    explicit = raw.get("content_type")
    if isinstance(explicit, str):
        explicit = {"fast_descent": "descent", "steep_climb": "climb"}.get(explicit, explicit)
        if explicit in CONTENT_TYPES:
            return explicit
    if moment is None:
        return "scenic"
    ctype = _KIND_TO_TYPE.get(moment.kind, "data")
    if (
        ctype in ("data", "stop", "spot")
        and vi is not None
        and vi >= _SCENIC_VISUAL
        and vi > (tele if tele is not None else 0.0) + 0.2
    ):
        return "scenic"
    return ctype


def extract_features(
    clip: Clip,
    moment: MomentRow | None = None,
    notes: Sequence[Note | str] = (),
    post: Post | None = None,
) -> ClipFeatures:
    """Pure feature extraction for one clip (see the module docstring for the inputs)."""
    raw = clip.features
    tags: Mapping[str, Any] = moment.tags if moment is not None else {}
    snap = raw.get("moment")  # pipeline snapshot: survives the moment row being deleted
    if moment is None and isinstance(snap, Mapping) and isinstance(snap.get("tags"), Mapping):
        tags = snap["tags"]

    scores_raw = raw.get("scores")
    scores: Mapping[str, Any] = scores_raw if isinstance(scores_raw, Mapping) else {}
    tele = _share(scores.get("telemetry"))
    if tele is None and moment is not None:
        tele = _share(moment.score)
    vi = _share(scores.get("visual_interest"))
    rr = _share(scores.get("rider_reaction"))

    path = raw.get("camera_path")
    road = rider = scenery = None
    moves: int | None = None
    if isinstance(path, Mapping):
        road = _share(path.get("road_share", path.get("road")))
        rider = _share(path.get("rider_share", path.get("rider")))
        scenery = _share(path.get("scenery_share", path.get("scenery")))
        m = _num(path.get("moves"))
        moves = None if m is None else max(int(m), 0)
    elif isinstance(path, list):
        moves = max(len(path) - 1, 0)

    overlays_raw = raw.get("overlays", raw.get("widgets"))
    overlays = (
        tuple(sorted({str(w) for w in overlays_raw})) if isinstance(overlays_raw, list) else ()
    )
    spot_raw = raw.get("spot")
    spot = (moment.spot if moment is not None else None) or (
        spot_raw if isinstance(spot_raw, str) and spot_raw else None
    )
    exp_raw = raw.get("experiment")
    experiment = (
        {"name": str(exp_raw["name"]), "arm": str(exp_raw["arm"])}
        if isinstance(exp_raw, Mapping) and "name" in exp_raw and "arm" in exp_raw
        else None
    )
    flags_raw = raw.get("flags")
    flags = tuple(sorted({str(x) for x in flags_raw})) if isinstance(flags_raw, list) else ()
    length = clip.duration_s if clip.duration_s is not None else _num(raw.get("duration_s"))
    signals, sentiment = note_features(notes)

    return ClipFeatures(
        clip_id=clip.id,
        length_s=length,
        length_bucket=length_bucket(length),
        content_type=_content_type(raw, moment, vi, tele),
        overlays=overlays,
        road_share=road,
        rider_share=rider,
        scenery_share=scenery,
        camera_moves=moves,
        face_share=_share(raw.get("face_share", raw.get("face_time_share"))),
        spot=spot,
        slot=post.slot if post is not None else None,
        weekday=WEEKDAYS[post.posted_at.weekday()] if post is not None else None,
        is_trial=post.is_trial if post is not None else None,
        peak_speed_kmh=_num(tags.get("peak_speed_kmh")),
        gain_m=_num(tags.get("gain_m")),
        grade_pct=_num(tags.get("avg_grade_pct", tags.get("grade_pct"))),
        telemetry_score=tele,
        visual_interest=vi,
        rider_reaction=rr,
        note_signals=signals,
        note_sentiment=sentiment,
        experiment=experiment,
        flags=flags,
    )


def extract_for_clip(store: Store, clip: Clip, post: Post | None = None) -> ClipFeatures:
    """Gather the clip's moment and notes from the store, then :func:`extract_features`."""
    moment: MomentRow | None = None
    if clip.moment_id is not None:
        try:
            moment = store.get_moment(clip.moment_id)
        except KeyError:
            moment = None
    return extract_features(clip, moment, store.list_notes(clip.id), post)


# --- encoding ----------------------------------------------------------------------------

# Columns that describe *when/how it was posted*: known only after posting, so never used by
# the ranker (which scores unposted clips). They still appear in the encoded frame.
POST_CONTEXT_PREFIXES = ("slot=", "weekday=", "trial")


def is_ranker_column(name: str) -> bool:
    """Whether the ranker may weight this column. The ``score_*`` columns are excluded: the
    scoring blend (``scoring`` weights) already accounts for them."""
    return not name.startswith((*POST_CONTEXT_PREFIXES, "score_"))


def encode_features(f: ClipFeatures) -> dict[str, float]:
    """Sparse numeric encoding: one-hots as ``group=value`` -> 1.0, numerics scaled to ~[0, 1],
    note signals as ``note_<signal>`` in [-1, 1]. Missing values are simply absent (= 0)."""
    out: dict[str, float] = {f"type={f.content_type}": 1.0}
    if f.length_bucket:
        out[f"len={f.length_bucket}"] = 1.0
    for w in f.overlays:
        out[f"overlay={w}"] = 1.0
    if f.overlays:
        out["overlay_count"] = min(len(f.overlays) / 4.0, 1.0)
    for name, v in (
        ("cam_road", f.road_share),
        ("cam_rider", f.rider_share),
        ("cam_scenery", f.scenery_share),
        ("face_share", f.face_share),
        ("score_telemetry", f.telemetry_score),
        ("score_visual", f.visual_interest),
        ("score_reaction", f.rider_reaction),
    ):
        if v is not None:
            out[name] = v
    if f.camera_moves is not None:
        out["cam_moves"] = min(f.camera_moves / 8.0, 1.0)
    if f.has_spot:
        out["spot"] = 1.0
    for name, v, scale in (
        ("peak_speed", f.peak_speed_kmh, 80.0),
        ("gain", f.gain_m, 300.0),
        ("grade", f.grade_pct, 10.0),
    ):
        if v is not None:
            out[name] = min(max(v / scale, -1.0), 1.0)
    for sig, v in f.note_signals.items():
        out[f"note_{sig}"] = v
    if f.note_sentiment:
        out["note_sentiment"] = f.note_sentiment
    if f.slot:
        out[f"slot={f.slot}"] = 1.0
    if f.weekday:
        out[f"weekday={f.weekday}"] = 1.0
    if f.is_trial:
        out["trial"] = 1.0
    return out


def encode_frame(features: Sequence[ClipFeatures]) -> pd.DataFrame:
    """Dense DataFrame (index = clip id, zeros for absent columns, sorted columns)."""
    rows = [encode_features(f) for f in features]
    df = pd.DataFrame(rows, index=[f.clip_id for f in features]).fillna(0.0).astype(float)
    return df.reindex(sorted(df.columns), axis=1)
