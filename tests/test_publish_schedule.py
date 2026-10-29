import plistlib
from collections.abc import Sequence
from datetime import time
from pathlib import Path

import pytest

from marin_reels.publish.config import ScheduleConfig
from marin_reels.publish.schedule import (
    LaunchctlError,
    install,
    label,
    plist_path,
    render_all,
    render_plist,
    uninstall,
)

CFG = ScheduleConfig()


def test_render_plist_contents(tmp_path: Path) -> None:
    data = render_plist(
        label="com.marinreels.daily",
        program_args=["/venv/bin/marin-reels", "post"],
        times=[time(8, 0), time(12, 30)],
        home=tmp_path,
        log_name="daily",
    )
    d = plistlib.loads(data)
    assert d["Label"] == "com.marinreels.daily"
    assert d["ProgramArguments"] == ["/venv/bin/marin-reels", "post"]
    assert d["StartCalendarInterval"] == [
        {"Hour": 8, "Minute": 0},
        {"Hour": 12, "Minute": 30},
    ]
    assert d["StandardOutPath"] == str(tmp_path / "out" / "logs" / "daily.log")
    assert d["EnvironmentVariables"]["MARIN_REELS_HOME"] == str(tmp_path)
    assert d["WorkingDirectory"] == str(tmp_path)


def test_render_all_has_post_and_metrics(tmp_path: Path) -> None:
    out = render_all(CFG, tmp_path, Path("/x/marin-reels"))
    daily = plistlib.loads(out["daily"])
    metrics = plistlib.loads(out["metrics"])
    assert daily["Label"] == "com.marinreels.daily"
    assert [c["Hour"] for c in daily["StartCalendarInterval"]] == [8, 12, 18]
    assert daily["ProgramArguments"] == ["/x/marin-reels", "post"]
    assert metrics["Label"] == "com.marinreels.metrics"
    assert metrics["ProgramArguments"] == ["/x/marin-reels", "pull-metrics"]
    assert len(metrics["StartCalendarInterval"]) == 3
    weekly = plistlib.loads(out["weekly"])
    assert weekly["ProgramArguments"] == ["/x/marin-reels", "weekly"]
    assert weekly["StartCalendarInterval"] == [{"Weekday": 0, "Hour": 19, "Minute": 0}]


def test_install_and_uninstall_use_runner(tmp_path: Path) -> None:
    cmds: list[list[str]] = []

    def runner(cmd: Sequence[str]) -> int:
        cmds.append(list(cmd))
        return 0

    agents = tmp_path / "LaunchAgents"
    paths = install(
        CFG, tmp_path, executable=Path("/x/marin-reels"), agents_dir=agents, runner=runner, uid=501
    )
    assert paths == [plist_path(CFG, k, agents) for k in ("daily", "metrics", "weekly")]
    assert all(p.exists() for p in paths)
    assert (tmp_path / "out" / "logs").is_dir()
    assert ["launchctl", "bootstrap", "gui/501", str(paths[0])] in cmds
    assert ["launchctl", "bootout", f"gui/501/{label(CFG, 'daily')}"] in cmds

    cmds.clear()
    removed = uninstall(CFG, agents_dir=agents, runner=runner, uid=501)
    assert removed == paths and not any(p.exists() for p in paths)
    assert all(c[1] == "bootout" for c in cmds) and len(cmds) == 3


def test_bootstrap_retried_then_succeeds(tmp_path: Path) -> None:
    calls = {"bootstrap": 0}
    sleeps: list[float] = []

    def runner(cmd: Sequence[str]) -> int:
        if cmd[1] == "bootstrap":
            calls["bootstrap"] += 1
            return 5 if calls["bootstrap"] <= 2 else 0  # first two attempts race with bootout
        return 0

    install(
        CFG, tmp_path, executable=Path("/x"), agents_dir=tmp_path / "la", runner=runner,
        uid=1, sleep=sleeps.append,
    )  # fmt: skip
    assert calls["bootstrap"] == 5 and len(sleeps) == 2  # 3 tries for daily, 1 each for the others


def test_bootstrap_final_failure_raises(tmp_path: Path) -> None:
    def runner(cmd: Sequence[str]) -> int:
        return 5 if cmd[1] == "bootstrap" else 0

    with pytest.raises(LaunchctlError):
        install(
            CFG, tmp_path, executable=Path("/x"), agents_dir=tmp_path / "la", runner=runner,
            uid=1, sleep=lambda _: None,
        )  # fmt: skip
