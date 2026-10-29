"""CLI wiring for the pipeline commands (fakes everywhere; no network)."""

import shutil
from pathlib import Path
from typing import Any

import pytest
from test_pipeline import make_ride, still_video, video  # noqa: F401

from marin_reels import cli as cli_mod
from marin_reels import pipeline as pipeline_mod
from marin_reels.cli import main
from marin_reels.publish import schedule as schedule_mod
from marin_reels.store import Ride, open_store


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MARIN_REELS_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for var in ("IG_USER_ID", "IG_ACCESS_TOKEN", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    ride = make_ride()
    monkeypatch.setattr(pipeline_mod, "load_fit", lambda _p: ride)
    monkeypatch.setattr(cli_mod, "load_fit", lambda _p: ride)
    return tmp_path


def _folder(home: Path, name: str, vid: Path | None = None) -> Path:
    d = home / "rides" / name
    d.mkdir(parents=True)
    (d / "ride.fit").write_bytes(b"x")
    if vid is not None:
        shutil.copy(vid, d / "export.mp4")
    return d


def test_ingest_no_footage_and_queue(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = _folder(home, "r1")
    assert main(["ingest", str(d), "--fake-ai"]) == 0
    assert "no footage" in capsys.readouterr().out
    assert main(["ingest", "r1", "--dry-run"]) == 0  # a bare ride id works too
    assert main(["queue"]) == 0
    assert "queue is empty" in capsys.readouterr().out


def test_ingest_missing_folder(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ingest", "nope"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and err.count("\n") == 1


def test_sync_render_moment_and_needs_sync(
    home: Path,
    video: Path,  # noqa: F811
    still_video: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    d = _folder(home, "r2", video)
    assert main(["sync", str(d)]) == 0
    assert "confidence" in capsys.readouterr().out
    out = home / "m.mp4"
    assert main(["render-moment", str(d), "--moment", "0", "--out", str(out)]) == 0
    assert out.exists()
    assert main(["render-moment", str(d), "--moment", "99"]) == 1
    assert "out of range" in capsys.readouterr().err
    bad = _folder(home, "r3", still_video)
    assert main(["ingest", str(bad)]) == 1
    assert "--offset" in capsys.readouterr().out


def test_queue_lists_clips(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = open_store(home / "data" / "marin_reels.db")
    store.add_ride(Ride("q", "q"))
    clip = store.add_clip("q", status="queued", caption_draft="hello world", rank_score=0.5)
    store.close()
    assert main(["queue"]) == 0
    out = capsys.readouterr().out
    assert str(clip.id) in out and "hello world" in out


def test_post_requires_credentials(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["post"]) == 1
    assert "cannot publish" in capsys.readouterr().err
    assert main(["pull-metrics"]) == 1
    capsys.readouterr()
    assert main(["post", "--dry-run"]) == 0
    assert "queue_empty" in capsys.readouterr().out
    assert main(["pull-metrics", "--dry-run"]) == 0


def test_schedule_show_matches_commands(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["schedule", "show"]) == 0
    out = capsys.readouterr().out
    assert "<string>post</string>" in out and "<string>pull-metrics</string>" in out


def test_schedule_install_uninstall(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(schedule_mod, "install", lambda cfg, h: [h / "a.plist"])
    monkeypatch.setattr(schedule_mod, "uninstall", lambda cfg: [])
    assert main(["schedule", "install"]) == 0
    assert "installed" in capsys.readouterr().out
    assert main(["schedule", "uninstall"]) == 0
    assert "nothing installed" in capsys.readouterr().out


def test_review_and_watch_wiring(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from marin_reels import ingest as ingest_mod
    from marin_reels.review import app as app_mod

    seen: dict[str, object] = {}
    monkeypatch.setattr(
        app_mod, "serve", lambda db, media, host, port: seen.update(host=host, port=port)
    )
    assert main(["review", "--port", "9999"]) == 0
    assert seen == {"host": "127.0.0.1", "port": 9999}

    def interrupted(*_a: object, **_k: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(ingest_mod, "watch", interrupted)
    assert main(["watch", "--fake-ai"]) == 0
    assert "stopped" in capsys.readouterr().out


@pytest.mark.ride
def test_ingest_real_fit_without_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    src = Path(__file__).parent.parent / "rides" / "Fat_Cake.fit"
    if not src.exists():
        pytest.skip("rides/Fat_Cake.fit not present")
    monkeypatch.setenv("MARIN_REELS_HOME", str(tmp_path))
    d = tmp_path / "rides" / "fat-cake"
    d.mkdir(parents=True)
    shutil.copy(src, d / "Fat_Cake.fit")
    assert main(["ingest", str(d)]) == 0
    assert "no footage" in capsys.readouterr().out
    store = open_store(tmp_path / "data" / "marin_reels.db")
    assert store.get_ride("fat-cake").status == "no_footage"
    assert store.list_moments("fat-cake")


def test_dry_run_ingest_does_not_create_db(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = _folder(home, "r-dry")
    assert main(["ingest", str(d), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "nothing written" in out and "stored" not in out
    assert not (home / "data" / "marin_reels.db").exists()


def test_offset_with_several_videos(
    home: Path,
    video: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    d = _folder(home, "r-multi", video)
    shutil.copy(video, d / "second.mp4")
    assert main(["ingest", str(d), "--offset", "5"]) == 1
    err = capsys.readouterr().err
    assert "one --offset per video" in err and err.count("\n") == 1
    assert main(["ingest", str(d), "--offset", "x.mp4=1", "--dry-run"]) == 1
    assert "unknown video" in capsys.readouterr().err
    assert main(["ingest", str(d), "--offset", "0", "--offset", "0", "--dry-run"]) == 0


def test_weekly_dry_run_and_real(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["weekly", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "would write" in out and "queued" in out
    assert not (home / "out" / "reports").exists()
    assert main(["weekly"]) == 0
    assert "wrote" in capsys.readouterr().out
    assert len(list((home / "out" / "reports").glob("*.md"))) == 1


def test_schedule_show_includes_weekly(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["schedule", "show"]) == 0
    out = capsys.readouterr().out
    assert "<string>weekly</string>" in out and "com.marinreels.weekly" in out


def test_resolve_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MARIN_REELS_ENCODER", raising=False)
    assert cli_mod.resolve_encoder() == "libx264"
    assert cli_mod.resolve_encoder(env={"MARIN_REELS_ENCODER": "h264_videotoolbox"}) == (
        "h264_videotoolbox"
    )
    with pytest.raises(cli_mod.CliError, match="MARIN_REELS_ENCODER"):
        cli_mod.resolve_encoder(env={"MARIN_REELS_ENCODER": "nope"})
    monkeypatch.setattr("marin_reels.cli.sys.platform", "darwin")
    assert cli_mod.resolve_encoder(fast=True) == "h264_videotoolbox"
    monkeypatch.setattr("marin_reels.cli.sys.platform", "linux")
    assert cli_mod.resolve_encoder(fast=True) == "libx264"  # falls back (warns on stderr)


def test_ingest_fast_and_env_select_encoder(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[str] = []

    def fake_process(*args: Any, **_kw: Any) -> pipeline_mod.RideResult:
        seen.append(args[2].render.video_encoder)
        res = pipeline_mod.RideResult("r1", "processed", "done")
        res.timings["render"] = 1.5
        return res

    monkeypatch.setattr(cli_mod, "process_ride", fake_process)
    monkeypatch.setattr("marin_reels.cli.sys.platform", "darwin")
    d = _folder(home, "r1")
    monkeypatch.delenv("MARIN_REELS_ENCODER", raising=False)
    assert main(["ingest", str(d), "--fake-ai"]) == 0
    assert main(["ingest", str(d), "--fake-ai", "--fast", "--timings"]) == 0
    assert "render" in capsys.readouterr().out
    monkeypatch.setenv("MARIN_REELS_ENCODER", "h264_videotoolbox")
    assert main(["ingest", str(d), "--fake-ai"]) == 0
    assert seen == ["libx264", "h264_videotoolbox", "h264_videotoolbox"]
