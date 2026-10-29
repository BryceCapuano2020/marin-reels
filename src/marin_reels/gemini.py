"""Shared Gemini plumbing for scoring and captions: config, client, retries, cost.

The official ``google-genai`` SDK is imported lazily so that tests (which inject a fake
client) never need a key or a network. Anything with ``.models.generate_content`` and
(for video) ``.files.upload/get/delete`` works as a client.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

log = logging.getLogger(__name__)

# Verify this model id is still available (and priced as below) before relying on it.
# Override without code changes via env GEMINI_MODEL (read by GeminiConfig.from_env()).
# PLAN.md: Gemini's promotional Flash pricing is due to rise after 2026-12-31. Recheck this
# model id and the prices below then (override via GeminiConfig / env GEMINI_MODEL).
DEFAULT_MODEL = "gemini-2.5-flash"
# USD per 1M tokens (input incl. video, output incl. thinking). Placeholders to recheck.
DEFAULT_INPUT_USD_PER_M = 0.30
DEFAULT_OUTPUT_USD_PER_M = 2.50

RETRYABLE_CODES = frozenset({408, 429, 500, 502, 503, 504})


class GeminiError(RuntimeError):
    """Base class for Gemini failures."""


class GeminiParseError(GeminiError):
    """The model answered, but not with usable JSON."""


class GeminiRequestError(GeminiError):
    """The request failed (after retries) or the key is missing."""


class GeminiAuthError(GeminiRequestError):
    """Missing or rejected API key (not retryable)."""


@dataclass(frozen=True)
class GeminiConfig:
    model: str = DEFAULT_MODEL
    api_key_env: str = "GEMINI_API_KEY"
    input_usd_per_m: float = DEFAULT_INPUT_USD_PER_M
    output_usd_per_m: float = DEFAULT_OUTPUT_USD_PER_M
    max_attempts: int = 3
    backoff_s: float = 2.0  # doubled after each failed attempt
    temperature: float = 0.4
    thinking_budget: int | None = None  # None = model default; 0 disables (cheapest, Flash)
    request_timeout_s: float = 120.0

    @classmethod
    def from_env(cls) -> GeminiConfig:
        """Defaults, with the model taken from env ``GEMINI_MODEL`` if set (also from .env)."""
        load_env()
        return cls(model=os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL)


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    output_tokens: int  # includes thinking tokens, which are billed as output
    cost_usd: float


def estimate_cost(prompt_tokens: int, output_tokens: int, cfg: GeminiConfig) -> float:
    return (prompt_tokens * cfg.input_usd_per_m + output_tokens * cfg.output_usd_per_m) / 1_000_000


def usage_from_response(response: Any, cfg: GeminiConfig) -> Usage:
    meta = getattr(response, "usage_metadata", None)

    def count(name: str) -> int:
        v = getattr(meta, name, None)
        return int(v) if isinstance(v, int | float) and not isinstance(v, bool) else 0

    prompt = count("prompt_token_count")
    out = count("response_token_count") or count("candidates_token_count")
    out += count("thoughts_token_count")
    return Usage(prompt, out, estimate_cost(prompt, out, cfg))


def load_env() -> None:
    """Load ``.env`` (GEMINI_API_KEY etc.) into the environment if python-dotenv is present.

    Existing environment variables win over the file.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        return
    load_dotenv(override=False)


def make_client(cfg: GeminiConfig) -> Any:
    load_env()
    key = os.environ.get(cfg.api_key_env)
    if not key:
        raise GeminiAuthError(f"{cfg.api_key_env} is not set (put it in .env)")
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=key, http_options=types.HttpOptions(timeout=int(cfg.request_timeout_s * 1000))
    )


def generation_config(cfg: GeminiConfig, schema: Any, **extra: Any) -> Any:
    """``GenerateContentConfig`` asking for JSON that matches the pydantic ``schema``."""
    from google.genai import types

    thinking = (
        None
        if cfg.thinking_budget is None
        else types.ThinkingConfig(thinking_budget=cfg.thinking_budget)
    )
    return types.GenerateContentConfig(
        temperature=cfg.temperature,
        response_mime_type="application/json",
        response_schema=schema,
        thinking_config=thinking,
        **extra,
    )


def strip_json_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    return t.strip()


def load_json_object(text: str | None) -> dict[str, Any]:
    if not text or not text.strip():
        raise GeminiParseError("empty response")
    try:
        data = json.loads(strip_json_fences(text))
    except json.JSONDecodeError as e:
        raise GeminiParseError(f"invalid JSON: {e}") from e
    if not isinstance(data, dict):
        raise GeminiParseError(f"expected a JSON object, got {type(data).__name__}")
    return data


def _retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code in RETRYABLE_CODES
    return isinstance(exc, ConnectionError | TimeoutError | httpx.TransportError)


def generate_parsed[T](
    client: Any,
    cfg: GeminiConfig,
    contents: Any,
    gen_config: Any,
    parse: Callable[[str], T],
    *,
    sleep: Callable[[float], None] = time.sleep,
    label: str = "gemini",
) -> tuple[T, Usage]:
    """Call ``generate_content`` and ``parse`` the text, retrying transient/malformed answers.

    Raises :class:`GeminiParseError` if every attempt answered with unparseable output and
    :class:`GeminiRequestError` for API failures. Cost is logged per attempt.
    """
    last: GeminiError | None = None
    delay = cfg.backoff_s
    for attempt in range(1, max(cfg.max_attempts, 1) + 1):
        try:
            response = client.models.generate_content(
                model=cfg.model, contents=contents, config=gen_config
            )
        except Exception as e:
            if getattr(e, "code", None) in (401, 403):
                raise GeminiAuthError(f"{label}: API key rejected: {e}") from e
            if not _retryable(e):
                raise GeminiRequestError(f"{label}: {e}") from e
            last = GeminiRequestError(f"{label}: {e}")
            log.warning("%s attempt %d/%d failed: %s", label, attempt, cfg.max_attempts, e)
        else:
            usage = usage_from_response(response, cfg)
            log.info(
                "%s: %s, %d in / %d out tokens, ~$%.4f",
                label,
                cfg.model,
                usage.prompt_tokens,
                usage.output_tokens,
                usage.cost_usd,
            )
            try:
                return parse(getattr(response, "text", None) or ""), usage
            except GeminiParseError as e:
                last = e
                log.warning("%s attempt %d/%d unparseable: %s", label, attempt, cfg.max_attempts, e)
        if attempt < cfg.max_attempts:
            sleep(delay)
            delay *= 2
    assert last is not None
    raise last
