"""Instagram Graph API client for publishing Reels from a local file.

Uses the "Instagram API with Instagram Login" (host ``graph.instagram.com``): it works for a
professional (Creator) account with no Facebook Page, and supports resumable uploads, so a Reel
can be published straight from a file on this Mac. See ``docs/INSTAGRAM_SETUP.md``.

Flow: create container (``media_type=REELS``, ``upload_type=resumable``) -> POST the bytes to
the returned rupload URI -> poll ``status_code`` until ``FINISHED`` -> ``media_publish``.

Tokens are sent in an ``Authorization`` header (never in URLs) and never logged.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

from marin_reels.publish.config import InstagramConfig

log = logging.getLogger(__name__)
# httpx logs full request URLs at INFO; keep it quiet so nothing sensitive leaks.
logging.getLogger("httpx").setLevel(logging.WARNING)

# --- API names: unverified against live docs, kept here so they are easy to fix -----------

AUTH_SCHEME = "Bearer"  # Authorization header scheme for graph.instagram.com calls
UPLOAD_AUTH_SCHEME = "OAuth"  # Authorization header scheme for the rupload endpoint
REFRESH_PATH = "refresh_access_token"  # GET, grant_type=ig_refresh_token
REFRESH_GRANT_TYPE = "ig_refresh_token"
QUOTA_PATH = "content_publishing_limit"
QUOTA_FIELDS = "quota_usage,config"
# Container status values (status_code field).
STATUS_FINISHED = "FINISHED"
STATUS_IN_PROGRESS = "IN_PROGRESS"
STATUS_ERROR = "ERROR"
STATUS_EXPIRED = "EXPIRED"
STATUS_PUBLISHED = "PUBLISHED"
# Reels insights metrics. All are requested together; any the API rejects are dropped.
REELS_METRICS: tuple[str, ...] = (
    "views",
    "reach",
    "saved",
    "shares",
    "likes",
    "comments",
    "total_interactions",
    "ig_reels_avg_watch_time",  # milliseconds
    "ig_reels_video_view_total_time",  # milliseconds
    "follows",
)
# Graph error codes treated as rate limiting / transient (retry with backoff).
RATE_LIMIT_CODES = frozenset({4, 17, 32, 613, 80002, 80006})
TRANSIENT_CODES = frozenset({1, 2})
AUTH_CODES = frozenset({102, 190})
INVALID_PARAM_CODE = 100  # also what the API returns for an unsupported insights metric
RUPLOAD_PATH = "ig-api-upload"  # fallback rupload path when the container has no ``uri``


# --- errors --------------------------------------------------------------------------------


class InstagramError(Exception):
    """Base class for all publishing errors."""


class ApiError(InstagramError):
    """The Graph API returned an error response."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: int | None = None,
        subcode: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.subcode = subcode


class AuthError(ApiError):
    """Token missing, expired or rejected; needs a human (re-run the setup steps)."""


class RateLimitError(ApiError):
    """Rate-limited and out of retries."""


class QuotaExceededError(InstagramError):
    """The 24 h content publishing limit is used up."""


class UploadError(InstagramError):
    """The byte upload failed."""


class ProcessingError(InstagramError):
    """The container ended in ERROR/EXPIRED or did not finish in time."""

    def __init__(self, message: str, *, status_code: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class InvalidRequestError(InstagramError):
    """Bad input caught before any network call (missing file, caption too long...)."""


# --- credentials and tokens ----------------------------------------------------------------


@dataclass(frozen=True)
class Credentials:
    user_id: str
    access_token: str
    expires_at: datetime | None = None  # unknown for a token that came from .env

    def __repr__(self) -> str:  # never leak the token
        return f"Credentials(user_id={self.user_id!r}, access_token=***)"


def load_credentials(
    env_path: Path | None = None,
    token_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Credentials:
    """Read ``IG_USER_ID`` / ``IG_ACCESS_TOKEN`` from ``.env`` (and the environment).

    A refreshed token persisted at ``token_path`` wins over ``IG_ACCESS_TOKEN``.
    """
    values: dict[str, str] = {}
    if env_path is not None and env_path.exists():
        values.update({k: v for k, v in dotenv_values(env_path).items() if v is not None})
    values.update(os.environ if environ is None else environ)
    user_id = values.get("IG_USER_ID", "").strip()
    token = values.get("IG_ACCESS_TOKEN", "").strip()
    expires_at: datetime | None = None
    if token_path is not None and token_path.exists():
        try:
            saved = json.loads(token_path.read_text())
            token = str(saved["access_token"])
            expires_at = datetime.fromisoformat(saved["expires_at"])
        except (OSError, ValueError, KeyError) as exc:
            log.warning("ignoring unreadable token file %s: %s", token_path, type(exc).__name__)
    if not user_id or not token:
        raise AuthError("IG_USER_ID and IG_ACCESS_TOKEN must be set (see docs/INSTAGRAM_SETUP.md)")
    return Credentials(user_id=user_id, access_token=token, expires_at=expires_at)


def save_token(path: Path, creds: Credentials) -> None:
    """Persist a (refreshed) token, owner-readable only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "access_token": creds.access_token,
        "expires_at": creds.expires_at.isoformat() if creds.expires_at else None,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(payload, f)
    tmp.replace(path)


# --- results -------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrialParams:
    """Trial Reel: shown to non-followers first. ``MANUAL`` or ``SS_PERFORMANCE`` graduation."""

    graduation_strategy: str = "MANUAL"

    def __post_init__(self) -> None:
        if self.graduation_strategy not in ("MANUAL", "SS_PERFORMANCE"):
            raise InvalidRequestError(f"bad graduation_strategy {self.graduation_strategy!r}")


@dataclass(frozen=True)
class PublishedReel:
    media_id: str
    container_id: str
    permalink: str | None


@dataclass(frozen=True)
class Quota:
    used: int
    total: int

    @property
    def remaining(self) -> int:
        return max(self.total - self.used, 0)


@dataclass(frozen=True)
class Insights:
    values: dict[str, float]  # metric name -> value (times still in ms, as the API reports)
    raw: dict[str, Any] = field(default_factory=dict)  # raw JSON plus ``rejected_metrics``
    rejected: tuple[str, ...] = ()


# --- client --------------------------------------------------------------------------------


class InstagramClient:
    """Sync Graph API client. Inject ``transport`` (httpx) and ``sleep`` for tests."""

    def __init__(
        self,
        creds: Credentials,
        config: InstagramConfig | None = None,
        *,
        token_path: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._creds = creds
        self.config = config or InstagramConfig()
        self._token_path = token_path
        self._sleep = sleep
        self._clock = clock
        self._http = httpx.Client(transport=transport, timeout=self.config.request_timeout_s)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> InstagramClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- plumbing -----------------------------------------------------------------------

    @property
    def _base(self) -> str:
        return f"{self.config.graph_host}/{self.config.api_version}"

    def _headers(self, scheme: str = AUTH_SCHEME) -> dict[str, str]:
        return {"Authorization": f"{scheme} {self._creds.access_token}"}

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """One API call with retry/backoff; returns the parsed JSON body or raises."""
        attempt = 0
        while True:
            try:
                resp = self._http.request(
                    method,
                    url,
                    params=params,
                    data=data,
                    content=content,
                    headers=headers if headers is not None else self._headers(),
                    timeout=timeout if timeout is not None else self.config.request_timeout_s,
                )
            except httpx.TransportError as exc:
                if attempt >= self.config.max_retries:
                    raise ApiError(f"network error: {type(exc).__name__}") from None
                self._backoff(attempt)
                attempt += 1
                continue
            err = _parse_error(resp)
            if err is None:
                try:
                    body = resp.json()
                except ValueError:
                    raise ApiError("non-JSON response", status=resp.status_code) from None
                return body if isinstance(body, dict) else {"data": body}
            if _retryable(err) and attempt < self.config.max_retries:
                self._backoff(attempt)
                attempt += 1
                continue
            raise err

    def _backoff(self, attempt: int) -> None:
        self._sleep(self.config.backoff_base_s * (2**attempt))

    # -- token lifecycle ----------------------------------------------------------------

    def ensure_fresh_token(self) -> bool:
        """Refresh the long-lived token if it is close to expiry. Returns True if refreshed.

        With an unknown expiry (token straight from .env) one refresh is attempted; if the API
        refuses (token younger than 24 h) the failure is logged and ignored.
        """
        exp = self._creds.expires_at
        now = self._clock()
        if exp is not None and exp - now > timedelta(days=self.config.refresh_before_days):
            return False
        try:
            self.refresh_token()
        except AuthError:
            raise
        except ApiError as exc:
            if exp is not None and exp <= now:
                raise
            log.warning("token refresh failed (%s); continuing with current token", exc)
            return False
        return True

    def refresh_token(self) -> Credentials:
        body = self._request(
            "GET",
            f"{self.config.graph_host}/{REFRESH_PATH}",
            params={"grant_type": REFRESH_GRANT_TYPE, "access_token": self._creds.access_token},
            headers={},
        )
        token = body.get("access_token")
        expires_in = body.get("expires_in")
        if not isinstance(token, str) or not isinstance(expires_in, int | float):
            raise ApiError("unexpected token refresh response")
        self._creds = Credentials(
            self._creds.user_id, token, self._clock() + timedelta(seconds=expires_in)
        )
        if self._token_path is not None:
            save_token(self._token_path, self._creds)
        log.info("refreshed Instagram token; expires %s", self._creds.expires_at)
        return self._creds

    # -- quota / publishing -------------------------------------------------------------

    def quota(self) -> Quota:
        body = self._request(
            "GET",
            f"{self._base}/{self._creds.user_id}/{QUOTA_PATH}",
            params={"fields": QUOTA_FIELDS},
        )
        rows = body.get("data") or [{}]
        row = rows[0]
        used = int(row.get("quota_usage", 0))
        total = int((row.get("config") or {}).get("quota_total", 100))
        return Quota(used=used, total=total)

    def publish_reel(
        self,
        video_path: Path,
        caption: str,
        *,
        share_to_feed: bool = True,
        thumb_offset_ms: int | None = None,
        trial: TrialParams | None = None,
    ) -> PublishedReel:
        """Publish ``video_path`` as a Reel and return its media id and permalink."""
        if not video_path.is_file():
            raise InvalidRequestError(f"video not found: {video_path}")
        if len(caption) > self.config.max_caption_chars:
            raise InvalidRequestError(f"caption over {self.config.max_caption_chars} chars")
        data = video_path.read_bytes()
        if not data:
            raise InvalidRequestError(f"video is empty: {video_path}")

        self.ensure_fresh_token()
        q = self.quota()
        if q.remaining <= 0:
            raise QuotaExceededError(f"publishing limit reached ({q.used}/{q.total})")

        container = self._create_container(caption, share_to_feed, thumb_offset_ms, trial)
        container_id = str(container["id"])
        self._upload(container_id, container.get("uri"), data)
        self._wait_finished(container_id)
        media = self._request(
            "POST",
            f"{self._base}/{self._creds.user_id}/media_publish",
            data={"creation_id": container_id},
        )
        media_id = str(media["id"])
        return PublishedReel(media_id, container_id, self._permalink_or_none(media_id))

    def _create_container(
        self,
        caption: str,
        share_to_feed: bool,
        thumb_offset_ms: int | None,
        trial: TrialParams | None,
    ) -> dict[str, Any]:
        form: dict[str, Any] = {
            "media_type": "REELS",
            "upload_type": "resumable",
            "caption": caption,
            "share_to_feed": "true" if share_to_feed else "false",
        }
        if thumb_offset_ms is not None:
            form["thumb_offset"] = str(thumb_offset_ms)
        if trial is not None:
            form["trial_params"] = json.dumps({"graduation_strategy": trial.graduation_strategy})
        body = self._request("POST", f"{self._base}/{self._creds.user_id}/media", data=form)
        if "id" not in body:
            raise ApiError("container response had no id")
        return body

    def _upload(self, container_id: str, uri: object, data: bytes) -> None:
        url = (
            uri
            if isinstance(uri, str) and uri
            else f"{self.config.rupload_host}/{RUPLOAD_PATH}/{self.config.api_version}/"
            f"{container_id}"
        )
        headers = {
            **self._headers(UPLOAD_AUTH_SCHEME),
            "offset": "0",
            "file_size": str(len(data)),
        }
        try:
            body = self._request(
                "POST",
                url,
                content=data,
                headers=headers,
                timeout=self.config.upload_timeout_s,
            )
        except ApiError as exc:
            raise UploadError(f"upload failed: {exc}") from exc
        if body.get("success") is False:
            raise UploadError("upload rejected")

    def _wait_finished(self, container_id: str) -> None:
        cfg = self.config
        waited = 0.0
        while True:
            body = self._request(
                "GET",
                f"{self._base}/{container_id}",
                params={"fields": "status_code,status"},
            )
            code = str(body.get("status_code", ""))
            if code in (STATUS_FINISHED, STATUS_PUBLISHED):
                return
            if code in (STATUS_ERROR, STATUS_EXPIRED):
                raise ProcessingError(
                    f"container {code}: {body.get('status', '')}", status_code=code
                )
            if waited >= cfg.poll_timeout_s:
                raise ProcessingError(
                    f"container still {code or 'unknown'} after {cfg.poll_timeout_s:.0f}s",
                    status_code=code or None,
                )
            self._sleep(cfg.poll_interval_s)
            waited += cfg.poll_interval_s

    def permalink(self, media_id: str) -> str | None:
        body = self._request("GET", f"{self._base}/{media_id}", params={"fields": "permalink"})
        link = body.get("permalink")
        return link if isinstance(link, str) else None

    def _permalink_or_none(self, media_id: str) -> str | None:
        """The Reel is already live, so a permalink hiccup must not look like a failed post."""
        try:
            return self.permalink(media_id)
        except InstagramError as exc:
            log.warning("posted %s but could not fetch permalink: %s", media_id, exc)
            return None

    # -- insights -----------------------------------------------------------------------

    def insights(self, media_id: str, metrics: tuple[str, ...] = REELS_METRICS) -> Insights:
        """Fetch insights, dropping any metric the API rejects (code 100) rather than failing."""
        url = f"{self._base}/{media_id}/insights"
        raw: dict[str, Any] = {}
        try:
            raw = self._request("GET", url, params={"metric": ",".join(metrics)})
            values = _insight_values(raw)
            return Insights(values, raw, ())
        except ApiError as exc:
            if exc.code != INVALID_PARAM_CODE:
                raise
        # Some metric is unsupported for this media: ask one at a time and keep what works.
        values = {}
        rejected: list[str] = []
        rows: list[Any] = []
        for metric in metrics:
            try:
                one = self._request("GET", url, params={"metric": metric})
            except ApiError as exc:
                if exc.code != INVALID_PARAM_CODE:
                    raise
                rejected.append(metric)
                continue
            values.update(_insight_values(one))
            rows.extend(one.get("data", []))
        return Insights(values, {"data": rows, "rejected_metrics": rejected}, tuple(rejected))


def _insight_values(body: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in body.get("data", []):
        name = row.get("name")
        vals = row.get("values") or []
        value = vals[0].get("value") if vals else row.get("total_value", {}).get("value")
        if isinstance(name, str) and isinstance(value, int | float) and not isinstance(value, bool):
            out[name] = float(value)
    return out


def _parse_error(resp: httpx.Response) -> ApiError | None:
    """An ApiError for a failed response, or None if it succeeded."""
    error: Mapping[str, Any] = {}
    try:
        body = resp.json()
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            error = body["error"]
    except ValueError:
        pass
    if resp.is_success and not error:
        return None
    code = error.get("code") if isinstance(error.get("code"), int) else None
    sub = error.get("error_subcode") if isinstance(error.get("error_subcode"), int) else None
    msg = str(error.get("message") or f"HTTP {resp.status_code}")
    kw: dict[str, Any] = {"status": resp.status_code, "code": code, "subcode": sub}
    if code in AUTH_CODES or resp.status_code == 401:
        return AuthError(msg, **kw)
    if code in RATE_LIMIT_CODES or resp.status_code == 429:
        return RateLimitError(msg, **kw)
    return ApiError(msg, **kw)


def _retryable(err: ApiError) -> bool:
    return (
        isinstance(err, RateLimitError)
        or (err.status is not None and err.status >= 500)
        or err.code in TRANSIENT_CODES
    )
