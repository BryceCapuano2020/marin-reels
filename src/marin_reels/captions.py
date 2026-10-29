"""AI-drafted Instagram captions. Bryce always hand-edits; the draft just saves typing.

``CaptionWriter.draft(ctx)`` returns text + hashtags + alt text. :class:`GeminiCaptionWriter`
asks Gemini (few-shot from Bryce's past edits), then *validates* the answer: no numbers that
are not in the provided facts, no AI-sounding boilerplate, sane length and hashtag count.
Anything that fails validation (or any Gemini error) degrades to the deterministic
:class:`TemplateCaptionWriter`. Store the result of :meth:`CaptionDraft.full_text` as
``clips.caption_draft``.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, Protocol

from pydantic import BaseModel, Field

from marin_reels.gemini import (
    GeminiAuthError,
    GeminiConfig,
    GeminiError,
    GeminiParseError,
    generate_parsed,
    generation_config,
    load_json_object,
    make_client,
)
from marin_reels.store import Store

log = logging.getLogger(__name__)

INSTAGRAM_CAPTION_LIMIT = 2200
INSTAGRAM_HASHTAG_LIMIT = 30

PROMPT = """\
You write Instagram Reel captions for Bryce, a road cyclist riding in Marin County, California.
The reel is raw ride footage with live data on screen. There is no voiceover.

Voice: first person, casual, a bit dry, specific. Short: at most {max_chars} characters, one to
three sentences. At most one or two emojis. Do not sound like an AI: no "excited to share", no
"journey", no hype boilerplate, no questions to the audience unless it is natural.

FACTS you may use (and nothing else; never invent numbers, places, people or weather):
{facts}
{series}
Hashtags: {min_tags} to {max_tags} lowercase tags without the '#', relevant to road cycling in
Marin and to this spot or kind of moment (always include {required}).
Alt text: one plain sentence describing what the video shows, from the facts only.

How Bryce actually writes (his edits to earlier drafts, and his notes). Match this style:
{examples}
Return JSON with text, hashtags and alt_text.
"""


# --- data ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class StyleExample:
    """One past caption: the AI draft, what Bryce posted (if edited), and his notes."""

    draft: str
    final: str | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaptionContext:
    kind: str
    tags: Mapping[str, Any] = field(default_factory=dict)
    spot: str | None = None
    ride_summary: Mapping[str, Any] = field(default_factory=dict)
    ride_date: date | None = None
    series: str | None = None  # recurring series, e.g. "every climb in Marin, ranked"
    examples: Sequence[StyleExample] = ()


@dataclass(frozen=True)
class CaptionDraft:
    text: str
    hashtags: tuple[str, ...]  # lowercase, no '#'
    alt_text: str = ""
    fallback_reason: str | None = None  # set when a non-primary writer produced this

    def full_text(self) -> str:
        """Caption as posted: text, blank line, hashtags."""
        tags = " ".join(f"#{t}" for t in self.hashtags)
        return f"{self.text}\n\n{tags}" if tags else self.text


class CaptionWriter(Protocol):
    def draft(self, ctx: CaptionContext) -> CaptionDraft: ...


@dataclass(frozen=True)
class CaptionConfig:
    max_text_chars: int = 220
    min_hashtags: int = 3
    max_hashtags: int = 8
    required_hashtags: tuple[str, ...] = ("marin", "roadcycling")
    max_alt_chars: int = 300
    max_total_chars: int = INSTAGRAM_CAPTION_LIMIT
    max_examples: int = 6
    ai_tells: tuple[str, ...] = (
        "as an ai",
        "excited to share",
        "thrilled to",
        "delve",
        "unleash",
        "buckle up",
        "embark",
    )


# --- helpers ------------------------------------------------------------------------------


def fmt_duration(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    return f"{h}:{rem // 60:02d}:{rem % 60:02d}" if h else f"{rem // 60}:{rem % 60:02d}"


def _is_num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and v == v


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def normalize_hashtag(tag: str) -> str:
    t = slug(tag.strip().lstrip("#"))
    return t if 0 < len(t) <= 40 else ""


def spot_hashtags(spot: str | None) -> list[str]:
    s = slug(spot) if spot else ""
    return [s] if s else []


_KIND_TAGS: dict[str, tuple[str, ...]] = {
    "climb": ("climbing", "cyclingclimb"),
    "steep_climb": ("climbing", "steepclimb"),
    "summit": ("summit", "climbing"),
    "fast_descent": ("descending", "downhill"),
    "power_spike": ("watts", "sprint"),
    "hr_peak": ("suffering", "cyclinglife"),
    "stop": ("cyclinglife",),
    "spot": ("marincounty",),
}
_FILLER_TAGS = ("cycling", "marincounty", "bayarea", "cyclinglife", "stravaclimb")


def candidate_hashtags(ctx: CaptionContext, cfg: CaptionConfig) -> list[str]:
    """Deterministic hashtag pool, most relevant first (required, spot, series, kind, filler)."""
    pool = [*cfg.required_hashtags, *spot_hashtags(ctx.spot)]
    if ctx.series:
        pool.append(slug(ctx.series.replace("every", "").replace("in marin", ""))[:30])
    pool += [*_KIND_TAGS.get(ctx.kind, ()), *_FILLER_TAGS]
    return _dedupe(normalize_hashtag(t) for t in pool)


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: dict[str, None] = {}
    for i in items:
        if i:
            seen.setdefault(i)
    return list(seen)


def finalize_hashtags(
    proposed: Iterable[str], ctx: CaptionContext, cfg: CaptionConfig
) -> tuple[str, ...]:
    """Required + spot tags first, then proposed ones; padded/trimmed to the configured range."""
    must = [*cfg.required_hashtags, *spot_hashtags(ctx.spot)]
    tags = _dedupe(normalize_hashtag(t) for t in [*must, *proposed])
    if len(tags) < cfg.min_hashtags:
        tags = _dedupe([*tags, *candidate_hashtags(ctx, cfg)])
    limit = min(cfg.max_hashtags, INSTAGRAM_HASHTAG_LIMIT)
    return tuple(tags[:limit])


_JOINERS = "\u200d\ufe0e\ufe0f"  # ZWJ and variation selectors: never end a cut on these


def truncate_text(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    # prefer ending at a sentence, else at a word
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if end >= limit // 2:
        return cut[: end + 1]
    words = cut.rsplit(None, 1)
    # cut at whitespace so an emoji sequence is never split; a single huge token is hard-cut
    cut = words[0] if len(words) == 2 else cut
    return cut.rstrip(_JOINERS + ",;:- ") + "…"


def clean_text(text: str, cfg: CaptionConfig) -> str:
    text = re.sub(r"(?<!\w)#\w+", "", text)  # hashtags belong in the hashtag list
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*\n\s*", "\n\n", text).strip()
    return truncate_text(text, cfg.max_text_chars)


def finalize_draft(
    text: str, hashtags: Iterable[str], alt_text: str, ctx: CaptionContext, cfg: CaptionConfig
) -> CaptionDraft:
    """Clean text, enforce hashtag count and Instagram's length limits."""
    tags = finalize_hashtags(hashtags, ctx, cfg)
    text = clean_text(text, cfg)
    tag_len = len("\n\n" + " ".join(f"#{t}" for t in tags))
    text = truncate_text(text, min(cfg.max_text_chars, cfg.max_total_chars - tag_len))
    alt = re.sub(r"\s+", " ", alt_text).strip()
    return CaptionDraft(text, tags, truncate_text(alt, cfg.max_alt_chars))


# --- fact checking ------------------------------------------------------------------------

_NUM_RE = re.compile(r"\d+(?::\d+)*(?:[.,]\d+)?")


def _flat_strings(m: Mapping[str, Any]) -> Iterable[str]:
    for v in m.values():
        if isinstance(v, str):
            yield v
        elif isinstance(v, Mapping):
            yield from _flat_strings(v)


def _flat_numbers(m: Mapping[str, Any]) -> Iterable[float]:
    for v in m.values():
        if _is_num(v):
            yield float(v)
        elif isinstance(v, Mapping):
            yield from _flat_numbers(v)


def allowed_numbers(ctx: CaptionContext) -> set[str]:
    """Every way the provided facts may legitimately be written in a caption."""
    allowed: set[str] = set()
    for v in [*_flat_numbers(ctx.tags), *_flat_numbers(ctx.ride_summary)]:
        allowed |= {f"{v:g}", f"{v:.0f}", f"{v:.1f}", f"{v:.2f}", str(int(round(v)))}
        if abs(v) < 86400:
            allowed.add(fmt_duration(abs(v)))
        if abs(v) >= 1000:
            allowed |= {f"{v / 1000:.1f}", f"{v / 1000:g}", f"{v / 1000:.0f}"}
        if abs(v) >= 60:
            allowed |= {f"{v / 60:.0f}", f"{v / 60:.1f}", f"{v / 60:g}"}
    for s in (ctx.spot, ctx.series, *_flat_strings(ctx.tags), *_flat_strings(ctx.ride_summary)):
        allowed.update(_NUM_RE.findall(s or ""))
    if ctx.ride_date:
        allowed |= {str(ctx.ride_date.day), str(ctx.ride_date.month), str(ctx.ride_date.year)}
    return allowed


def unsupported_numbers(text: str, ctx: CaptionContext) -> list[str]:
    allowed = allowed_numbers(ctx)
    bad: list[str] = []
    for tok in _NUM_RE.findall(text):
        if tok in allowed or tok.replace(",", "") in allowed or tok.rstrip(".,") in allowed:
            continue
        bad.append(tok)
    return bad


# --- style examples from the store --------------------------------------------------------


def load_style_examples(store: Store, limit: int = 6) -> list[StyleExample]:
    """Few-shot material: Bryce's edited captions first, then clips with only notes, then
    captions he accepted unchanged. Most recent first within each group."""
    edited: list[StyleExample] = []
    noted: list[StyleExample] = []
    accepted: list[StyleExample] = []
    for clip in sorted(store.list_clips(), key=lambda c: c.updated_at, reverse=True):
        if not clip.caption_draft:
            continue
        notes = tuple(n.body for n in store.list_notes(clip.id))
        if clip.caption_final is not None and clip.caption_final != clip.caption_draft:
            edited.append(StyleExample(clip.caption_draft, clip.caption_final, notes))
        elif notes:
            noted.append(StyleExample(clip.caption_draft, None, notes))
        elif clip.caption_final is not None:
            accepted.append(StyleExample(clip.caption_draft, clip.caption_final))
    return [*edited, *noted, *accepted][: max(limit, 0)]


def format_examples(examples: Sequence[StyleExample]) -> str:
    if not examples:
        return "(no examples yet)"
    blocks = []
    for i, ex in enumerate(examples, 1):
        lines = [f"Example {i}", f"Draft: {ex.draft}"]
        if ex.final is not None and ex.final != ex.draft:
            lines.append(f"Bryce's edit: {ex.final}")
        elif ex.final is not None:
            lines.append("Bryce posted it unchanged.")
        lines += [f"Bryce's note: {n}" for n in ex.notes]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_facts(ctx: CaptionContext) -> str:
    lines = [f"- moment: {ctx.kind.replace('_', ' ')}"]
    if ctx.spot:
        lines.append(f"- spot: {ctx.spot}")
    if ctx.ride_date:
        lines.append(f"- ride date: {ctx.ride_date.isoformat()}")
    for k, v in ctx.tags.items():
        lines.append(f"- {k}: {v}")
    for k, v in ctx.ride_summary.items():
        if _is_num(v) or isinstance(v, str):
            lines.append(f"- ride {k}: {v}")
    return "\n".join(lines)


# --- writers ------------------------------------------------------------------------------


class _CaptionSchema(BaseModel):
    """Response schema sent to Gemini."""

    text: str = Field(description="The caption, without hashtags")
    hashtags: list[str] = Field(description="Lowercase tags without '#'")
    alt_text: str = Field(description="One plain sentence describing the video")


def parse_caption_json(text: str) -> tuple[str, list[str], str]:
    data = load_json_object(text)
    body = data.get("text")
    if not isinstance(body, str) or not body.strip():
        raise GeminiParseError("missing caption text")
    raw = data.get("hashtags")
    if isinstance(raw, str):
        raw = re.split(r"[\s,]+", raw)
    tags = [str(t) for t in raw] if isinstance(raw, list) else []
    alt = data.get("alt_text")
    return body, tags, alt if isinstance(alt, str) else ""


class TemplateCaptionWriter:
    """Deterministic caption from tags, e.g. ``Hawk Hill. 165 m in 9:45. 🔥``."""

    def __init__(self, config: CaptionConfig | None = None) -> None:
        self.config = config or CaptionConfig()

    def draft(self, ctx: CaptionContext) -> CaptionDraft:
        t = ctx.tags

        def num(key: str) -> float | None:
            v = t.get(key)
            return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None

        gain, dur, grade = num("gain_m"), num("duration_s"), num("avg_grade_pct")
        speed, elev = num("peak_speed_kmh"), num("top_elevation_m")
        power, hr = num("peak_power_w"), num("peak_hr")
        name = ctx.spot
        facts: list[str] = []
        emoji = "🔥"
        if ctx.kind in ("climb", "steep_climb"):
            head = name or ("Steep one" if ctx.kind == "steep_climb" else "Climb")
            if gain is not None and dur is not None:
                facts.append(f"{gain:.0f} m in {fmt_duration(dur)}")
            elif gain is not None:
                facts.append(f"{gain:.0f} m up")
            elif grade is not None:
                facts.append(f"{grade:.0f}% average")
            if ctx.kind == "steep_climb":
                emoji = "🥵"
        elif ctx.kind == "fast_descent":
            head, emoji = name or "Descent", "💨"
            if speed is not None:
                facts.append(f"{speed:.0f} km/h")
        elif ctx.kind == "summit":
            head, emoji = f"Top of {name}" if name else "Top", "🏔️"
            if elev is not None:
                facts.append(f"{elev:.0f} m")
        elif ctx.kind == "power_spike":
            head, emoji = name or "Sprint", "💥"
            if power is not None:
                facts.append(f"{power:.0f} W")
        elif ctx.kind == "hr_peak":
            head, emoji = name or "Redline", "❤️"
            if hr is not None:
                facts.append(f"{hr:.0f} bpm")
        elif ctx.kind == "stop":
            head, emoji = name or "Quick stop", "☕"
        else:
            head, emoji = name or "Marin", "🌉"
        body = ". ".join([head, *facts]) + f". {emoji}"
        if ctx.series:
            body += f"\n{ctx.series[0].upper()}{ctx.series[1:]}"
        alt = f"Cycling POV clip: {ctx.kind.replace('_', ' ')}" + (f" at {name}" if name else "")
        return finalize_draft(body, [], alt + ".", ctx, self.config)


class FakeCaptionWriter:
    """Test double: records contexts, returns a canned draft (or a template one)."""

    def __init__(self, canned: CaptionDraft | None = None) -> None:
        self.canned = canned
        self.calls: list[CaptionContext] = []
        self._template = TemplateCaptionWriter()

    def draft(self, ctx: CaptionContext) -> CaptionDraft:
        self.calls.append(ctx)
        return self.canned or self._template.draft(ctx)


class GeminiCaptionWriter:
    """Gemini-drafted caption, validated; falls back to ``fallback`` on any problem."""

    def __init__(
        self,
        gemini: GeminiConfig | None = None,
        config: CaptionConfig | None = None,
        client: Any = None,
        fallback: CaptionWriter | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.gemini = gemini or GeminiConfig.from_env()
        self.config = config or CaptionConfig()
        self._client = client
        self.fallback: CaptionWriter = fallback or TemplateCaptionWriter(self.config)
        self._sleep = sleep
        self.total_cost_usd = 0.0

    def build_prompt(self, ctx: CaptionContext) -> str:
        cfg = self.config
        return PROMPT.format(
            max_chars=cfg.max_text_chars,
            facts=format_facts(ctx),
            series=f"This is part of a recurring series: {ctx.series}\n" if ctx.series else "",
            min_tags=cfg.min_hashtags,
            max_tags=cfg.max_hashtags,
            required=", ".join(cfg.required_hashtags),
            examples=format_examples(list(ctx.examples)[: cfg.max_examples]),
        )

    def _validate(self, draft: CaptionDraft, ctx: CaptionContext) -> str | None:
        """Reason the draft must not be used, or None."""
        low = draft.text.lower()
        if len(draft.text) < 3:
            return "empty caption"
        if any(p in low for p in self.config.ai_tells):
            return "AI boilerplate"
        bad = unsupported_numbers(draft.text, ctx) + unsupported_numbers(draft.alt_text, ctx)
        if bad:
            return f"numbers not in the facts: {bad}"
        return None

    def _fallback(self, ctx: CaptionContext, reason: str) -> CaptionDraft:
        return replace(self.fallback.draft(ctx), fallback_reason=reason)

    def draft(self, ctx: CaptionContext) -> CaptionDraft:
        try:
            if self._client is None:
                self._client = make_client(self.gemini)
            (text, tags, alt), usage = generate_parsed(
                self._client,
                self.gemini,
                self.build_prompt(ctx),
                generation_config(self.gemini, _CaptionSchema),
                parse_caption_json,
                sleep=self._sleep,
                label="caption",
            )
        except GeminiAuthError as e:
            log.error("Gemini API key missing or rejected, using fallback captions: %s", e)
            return self._fallback(ctx, f"auth: {e}")
        except GeminiError as e:
            log.warning("Gemini caption failed, using fallback: %s", e)
            return self._fallback(ctx, f"gemini_error: {e}")
        self.total_cost_usd += usage.cost_usd
        draft = finalize_draft(text, tags, alt, ctx, self.config)
        reason = self._validate(draft, ctx)
        if reason:
            log.warning("rejecting Gemini caption (%s), using fallback", reason)
            return self._fallback(ctx, f"rejected: {reason}")
        return draft
