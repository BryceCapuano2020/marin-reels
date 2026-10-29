import json
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from marin_reels.publish.config import InstagramConfig
from marin_reels.publish.instagram import (
    REELS_METRICS,
    ApiError,
    AuthError,
    Credentials,
    InsightsUnavailableError,
    InstagramClient,
    InvalidRequestError,
    ProcessingError,
    PublishUncertainError,
    QuotaExceededError,
    RateLimitError,
    TrialParams,
    UploadError,
    load_credentials,
)

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
TOKEN = "SECRET-TOKEN-123"
RUPLOAD = "https://rupload.facebook.com/ig-api-upload/v23.0/C1"


class FakeInstagram:
    """Stateful fake of the Graph API endpoints the client uses."""

    def __init__(self, statuses: list[str] | None = None) -> None:
        self.statuses = list(statuses or ["IN_PROGRESS", "FINISHED"])
        self.requests: list[httpx.Request] = []
        self.forms: dict[str, dict[str, str]] = {}
        self.uploaded: bytes | None = None
        self.quota_used = 3
        self.fail_next: list[httpx.Response] = []
        self.bad_metrics: set[str] = set()
        self.upload_status = 200
        self.permalink_ok = True
        self.publish_mode = "ok"  # ok | timeout | 503
        self.goes_live = False  # with an error mode: did Instagram publish anyway?
        self.live = False
        self.publish_calls = 0
        self.media_posts = 0
        self.recent_media_ok = True

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        if self.fail_next:
            return self.fail_next.pop(0)
        path = req.url.path
        if "rupload" in req.url.host:
            assert req.headers["authorization"] == f"OAuth {TOKEN}"
            assert req.headers["offset"] == "0"
            self.uploaded = req.content
            assert req.headers["file_size"] == str(len(req.content))
            return httpx.Response(self.upload_status, json={"success": self.upload_status == 200})
        if not path.endswith("/refresh_access_token"):  # refresh takes the token as a param
            assert TOKEN not in str(req.url), "token must not appear in URLs"
        if path.endswith("/content_publishing_limit"):
            row = {"quota_usage": self.quota_used, "config": {"quota_total": 100}}
            return httpx.Response(200, json={"data": [row]})
        if path.endswith("/refresh_access_token"):
            return httpx.Response(200, json={"access_token": "NEW-TOKEN", "expires_in": 5184000})
        if req.method == "POST" and path.endswith("/17841/media"):
            self.media_posts += 1
            self.forms["media"] = {k: v[0] for k, v in parse_qs(req.content.decode()).items()}
            return httpx.Response(200, json={"id": "C1", "uri": RUPLOAD})
        if req.method == "POST" and path.endswith("/media_publish"):
            self.publish_calls += 1
            self.forms["publish"] = {k: v[0] for k, v in parse_qs(req.content.decode()).items()}
            if self.publish_mode == "ok" or self.goes_live:
                self.live = True
            if self.publish_mode == "timeout":
                raise httpx.ReadTimeout("slow", request=req)
            if self.publish_mode == "503":
                return httpx.Response(503)
            return httpx.Response(200, json={"id": "M1"})
        if req.method == "GET" and path.endswith("/17841/media"):
            if not self.recent_media_ok:
                return httpx.Response(500)
            row = {
                "id": "M1",
                "timestamp": NOW.strftime("%Y-%m-%dT%H:%M:%S+0000"),
                "caption": self.forms["media"]["caption"],
                "permalink": "https://ig/reel/M1",
            }
            return httpx.Response(200, json={"data": [row] if self.live else []})
        if path.endswith("/C1"):
            if self.live:
                return httpx.Response(200, json={"id": "C1", "status_code": "PUBLISHED"})
            code = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            return httpx.Response(200, json={"id": "C1", "status_code": code, "status": code})
        if path.endswith("/M1"):
            if not self.permalink_ok:
                return httpx.Response(400, json={"error": {"message": "nope", "code": 100}})
            return httpx.Response(200, json={"id": "M1", "permalink": "https://ig/reel/M1"})
        if path.endswith("/insights"):
            wanted = req.url.params["metric"].split(",")
            bad = [m for m in wanted if m in self.bad_metrics]
            if bad:
                err = {"message": f"metric {bad[0]} not supported", "code": 100}
                return httpx.Response(400, json={"error": err})
            data = [{"name": m, "values": [{"value": i + 1}]} for i, m in enumerate(wanted)]
            return httpx.Response(200, json={"data": data})
        raise AssertionError(f"unexpected request {req.method} {req.url}")


def make(
    tmp_path: Path,
    fake: FakeInstagram,
    expires_at: datetime | None = NOW + timedelta(days=50),
) -> tuple[InstagramClient, list[float]]:
    sleeps: list[float] = []
    client = InstagramClient(
        Credentials("17841", TOKEN, expires_at),
        InstagramConfig(poll_interval_s=5, poll_timeout_s=30),
        token_path=tmp_path / "data" / "ig_token.json",
        transport=httpx.MockTransport(fake),
        sleep=sleeps.append,
        clock=lambda: NOW,
    )
    return client, sleeps


@pytest.fixture
def video(tmp_path: Path) -> Path:
    p = tmp_path / "clip.mp4"
    p.write_bytes(b"\x00video-bytes" * 10)
    return p


def test_publish_happy_path(tmp_path: Path, video: Path) -> None:
    fake = FakeInstagram()
    client, sleeps = make(tmp_path, fake)
    reel = client.publish_reel(video, "hello #marin", thumb_offset_ms=1500, share_to_feed=False)
    assert (reel.media_id, reel.container_id, reel.permalink) == ("M1", "C1", "https://ig/reel/M1")
    assert fake.uploaded == video.read_bytes()
    form = fake.forms["media"]
    assert form["media_type"] == "REELS" and form["upload_type"] == "resumable"
    assert form["caption"] == "hello #marin" and form["share_to_feed"] == "false"
    assert form["thumb_offset"] == "1500" and "trial_params" not in form
    assert fake.forms["publish"] == {"creation_id": "C1"}
    assert sleeps == [5]  # one IN_PROGRESS poll
    for r in fake.requests:
        if "rupload" not in r.url.host:
            assert r.headers["authorization"] == f"Bearer {TOKEN}"


def test_trial_params(tmp_path: Path, video: Path) -> None:
    fake = FakeInstagram()
    client, _ = make(tmp_path, fake)
    client.publish_reel(video, "x", trial=TrialParams("SS_PERFORMANCE"))
    assert json.loads(fake.forms["media"]["trial_params"]) == {
        "graduation_strategy": "SS_PERFORMANCE"
    }
    with pytest.raises(InvalidRequestError):
        TrialParams("NOPE")


@pytest.mark.parametrize("code", ["ERROR", "EXPIRED"])
def test_container_error_and_expired(tmp_path: Path, video: Path, code: str) -> None:
    client, _ = make(tmp_path, FakeInstagram([code]))
    with pytest.raises(ProcessingError) as ei:
        client.publish_reel(video, "x")
    assert ei.value.status_code == code


def test_container_poll_timeout(tmp_path: Path, video: Path) -> None:
    client, sleeps = make(tmp_path, FakeInstagram(["IN_PROGRESS"]))
    with pytest.raises(ProcessingError, match="after 30s"):
        client.publish_reel(video, "x")
    assert sum(sleeps) == 30


def test_quota_exhausted_blocks_before_container(tmp_path: Path, video: Path) -> None:
    fake = FakeInstagram()
    fake.quota_used = 100
    client, _ = make(tmp_path, fake)
    with pytest.raises(QuotaExceededError):
        client.publish_reel(video, "x")
    assert not any(r.method == "POST" for r in fake.requests)
    assert client.quota().remaining == 0


def test_input_validation(tmp_path: Path, video: Path) -> None:
    client, _ = make(tmp_path, FakeInstagram())
    with pytest.raises(InvalidRequestError):
        client.publish_reel(tmp_path / "missing.mp4", "x")
    with pytest.raises(InvalidRequestError):
        client.publish_reel(video, "x" * 2201)


def test_upload_failure(tmp_path: Path, video: Path) -> None:
    fake = FakeInstagram()
    fake.upload_status = 400
    client, _ = make(tmp_path, fake)
    with pytest.raises(UploadError):
        client.publish_reel(video, "x")


def test_retry_5xx_then_success_and_exhaustion(tmp_path: Path) -> None:
    fake = FakeInstagram()
    fake.fail_next = [httpx.Response(503), httpx.Response(500)]
    client, sleeps = make(tmp_path, fake)
    assert client.quota().total == 100
    assert sleeps == [2.0, 4.0]  # exponential backoff

    fake.fail_next = [httpx.Response(503) for _ in range(10)]
    with pytest.raises(ApiError) as ei:
        client.quota()
    assert ei.value.status == 503


def test_rate_limit_and_auth_errors(tmp_path: Path) -> None:
    fake = FakeInstagram()
    client, sleeps = make(tmp_path, fake)

    def rl() -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "slow", "code": 4}})

    fake.fail_next = [rl(), rl()]
    client.quota()  # retried through
    assert len(sleeps) == 2

    fake.fail_next = [rl() for _ in range(10)]
    with pytest.raises(RateLimitError):
        client.quota()

    fake.fail_next = [httpx.Response(400, json={"error": {"message": "expired", "code": 190}})]
    with pytest.raises(AuthError):
        client.quota()


def test_permalink_failure_does_not_fail_publish(tmp_path: Path, video: Path) -> None:
    fake = FakeInstagram()
    fake.permalink_ok = False
    client, _ = make(tmp_path, fake)
    reel = client.publish_reel(video, "x")
    assert reel.media_id == "M1" and reel.permalink is None


def test_insights_all_metrics(tmp_path: Path) -> None:
    client, _ = make(tmp_path, FakeInstagram())
    ins = client.insights("M1")
    assert ins.rejected == () and ins.values["views"] == 1.0
    assert "ig_reels_avg_watch_time" in ins.values and len(ins.values) == 10


def test_insights_tolerates_rejected_metric(tmp_path: Path) -> None:
    fake = FakeInstagram()
    fake.bad_metrics = {"follows"}
    client, _ = make(tmp_path, fake)
    ins = client.insights("M1")
    assert ins.rejected == ("follows",)
    assert "follows" not in ins.values and "views" in ins.values
    assert ins.raw["rejected_metrics"] == ["follows"]


def test_token_refresh_persisted_and_not_leaked(tmp_path: Path) -> None:
    fake = FakeInstagram()
    client, _ = make(tmp_path, fake, expires_at=NOW + timedelta(days=3))
    assert client.ensure_fresh_token() is True
    path = tmp_path / "data" / "ig_token.json"
    saved = json.loads(path.read_text())
    assert saved["access_token"] == "NEW-TOKEN"
    assert datetime.fromisoformat(saved["expires_at"]) == NOW + timedelta(seconds=5184000)
    assert path.stat().st_mode & 0o777 == 0o600
    assert client.ensure_fresh_token() is False  # now fresh
    assert "NEW-TOKEN" not in repr(client._creds)


def test_refresh_failure_with_unknown_expiry_is_tolerated(tmp_path: Path) -> None:
    fake = FakeInstagram()
    fake.fail_next = [httpx.Response(400, json={"error": {"message": "too young", "code": 100}})]
    client, _ = make(tmp_path, fake, expires_at=None)
    assert client.ensure_fresh_token() is False


def test_load_credentials(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("IG_USER_ID=42\nIG_ACCESS_TOKEN=fromenv\n")
    tok = tmp_path / "data" / "ig_token.json"
    c = load_credentials(env, tok, environ={})
    assert (c.user_id, c.access_token, c.expires_at) == ("42", "fromenv", None)
    assert "fromenv" not in repr(c)

    tok.parent.mkdir()
    tok.write_text(json.dumps({"access_token": "saved", "expires_at": NOW.isoformat()}))
    c = load_credentials(env, tok, environ={})
    assert c.access_token == "saved" and c.expires_at == NOW

    with pytest.raises(AuthError):
        load_credentials(tmp_path / "nope.env", None, environ={})


def test_container_create_and_publish_are_never_retried(tmp_path: Path, video: Path) -> None:
    fake = FakeInstagram()
    fake.publish_mode = "503"
    client, _ = make(tmp_path, fake)
    with pytest.raises(ApiError):
        client.publish_reel(video, "x")
    assert fake.publish_calls == 1 and fake.media_posts == 1

    fake2 = FakeInstagram()
    fake2.fail_next = [httpx.Response(503)]  # hits the first request: quota GET (retried)
    client2, _ = make(tmp_path, fake2)
    client2.publish_reel(video, "x")  # GET retries are fine
    # A 5xx on container creation is raised, not retried.
    fake3 = FakeInstagram()
    client3, _ = make(tmp_path, fake3)
    orig = fake3.__call__

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path.endswith("/17841/media"):
            fake3.media_posts += 1
            return httpx.Response(502)
        return orig(req)

    client3._http = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(ApiError):
        client3.publish_reel(video, "x")
    assert fake3.media_posts == 1


def test_publish_timeout_but_went_live_counts_as_success(tmp_path: Path, video: Path) -> None:
    fake = FakeInstagram()
    fake.publish_mode = "timeout"
    fake.goes_live = True
    client, _ = make(tmp_path, fake)
    seen: list[str] = []
    reel = client.publish_reel(video, "caption!", before_publish=seen.append)
    assert seen == ["C1"]
    assert reel.media_id == "M1" and reel.permalink == "https://ig/reel/M1"
    assert fake.publish_calls == 1  # exactly one media_publish, no retry


def test_publish_timeout_not_live_raises(tmp_path: Path, video: Path) -> None:
    fake = FakeInstagram()
    fake.publish_mode = "timeout"
    client, _ = make(tmp_path, fake)
    with pytest.raises(ApiError, match="network error"):
        client.publish_reel(video, "x")
    assert fake.publish_calls == 1


def test_publish_timeout_and_liveness_check_fails_is_uncertain(tmp_path: Path, video: Path) -> None:
    fake = FakeInstagram()
    fake.publish_mode = "timeout"
    fake.recent_media_ok = False
    client, _ = make(tmp_path, fake)
    with pytest.raises(PublishUncertainError):
        client.publish_reel(video, "x")
    assert fake.publish_calls == 1


def test_check_published_matches_caption_and_time(tmp_path: Path, video: Path) -> None:
    fake = FakeInstagram()
    fake.forms["media"] = {"caption": "cap"}
    fake.live = True
    client, _ = make(tmp_path, fake)
    assert client.check_published("C1", "cap", NOW) is not None  # via recent media match
    fake.live = False
    assert client.check_published("C1", "cap", NOW) is None
    fake.live = True
    # Same caption but published long before this attempt: not ours.
    late = client.check_published("C1", "cap", NOW + timedelta(hours=1))
    assert late is not None and late.media_id is None  # status PUBLISHED, no matching media


def test_insights_all_rejected_raises(tmp_path: Path) -> None:
    fake = FakeInstagram()
    fake.bad_metrics = set(REELS_METRICS)
    client, _ = make(tmp_path, fake)
    with pytest.raises(InsightsUnavailableError):
        client.insights("M1")


def test_token_precedence(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    tok = tmp_path / "ig_token.json"
    env.write_text("IG_USER_ID=42\nIG_ACCESS_TOKEN=envtok\n")
    exp = (NOW + timedelta(days=30)).isoformat()
    tok.write_text(json.dumps({"access_token": "filetok", "expires_at": exp}))
    os.utime(env, (1000, 1000))
    os.utime(tok, (2000, 2000))
    assert load_credentials(env, tok, {}, NOW).access_token == "filetok"  # file newer

    os.utime(env, (3000, 3000))  # .env edited after: a freshly pasted token wins
    c = load_credentials(env, tok, {}, NOW)
    assert c.access_token == "envtok" and c.expires_at is None

    os.utime(env, (1000, 1000))
    tok.write_text(json.dumps({"access_token": "filetok", "expires_at": NOW.isoformat()}))
    os.utime(tok, (2000, 2000))
    assert load_credentials(env, tok, {}, NOW).access_token == "envtok"  # file expired

    tok.write_text(json.dumps({"access_token": "filetok", "expires_at": None}))
    os.utime(tok, (2000, 2000))
    assert load_credentials(env, tok, {}, NOW).access_token == "filetok"  # unknown expiry ok
    tok.write_text("{not json")
    assert load_credentials(env, tok, {}, NOW).access_token == "envtok"


def test_refresh_tolerates_save_error_and_young_token_auth_error(tmp_path: Path) -> None:
    fake = FakeInstagram()
    client, _ = make(tmp_path, fake, expires_at=NOW + timedelta(days=1))
    (tmp_path / "data").write_text("a file, so mkdir fails")  # token dir cannot be created
    assert client.ensure_fresh_token() is True
    assert client._creds.access_token == "NEW-TOKEN"  # in-memory token still updated

    fake2 = FakeInstagram()
    fake2.fail_next = [httpx.Response(400, json={"error": {"message": "young", "code": 190}})]
    client2, _ = make(tmp_path, fake2, expires_at=None)
    assert client2.ensure_fresh_token() is False

    fake3 = FakeInstagram()
    fake3.fail_next = [httpx.Response(400, json={"error": {"message": "dead", "code": 190}})]
    client3, _ = make(tmp_path, fake3, expires_at=NOW - timedelta(days=1))
    with pytest.raises(AuthError):
        client3.ensure_fresh_token()


def test_save_token_fixes_permissions_of_existing_tmp(tmp_path: Path) -> None:
    from marin_reels.publish.instagram import save_token

    path = tmp_path / "ig_token.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text("old")
    tmp.chmod(0o644)
    save_token(path, Credentials("1", "tok", NOW))
    assert path.stat().st_mode & 0o777 == 0o600


def test_token_never_in_logs_or_errors(
    tmp_path: Path, video: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeInstagram()
    fake.publish_mode = "timeout"
    fake.recent_media_ok = False
    fake.fail_next = [
        httpx.Response(400, json={"error": {"message": "bad", "code": 190}}),
    ]
    client, _ = make(tmp_path, fake)
    texts: list[str] = []
    with caplog.at_level(logging.DEBUG):
        for _ in range(2):  # first: AuthError from fail_next; then the uncertain publish
            try:
                client.publish_reel(video, "x")
            except Exception as exc:  # noqa: BLE001
                texts += [str(exc), repr(exc), repr(exc.__cause__)]
    texts.append(caplog.text)
    texts.append(repr(client._creds))
    assert texts and not any(TOKEN in t for t in texts)
