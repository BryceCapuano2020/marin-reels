import plistlib
from collections.abc import Sequence
from datetime import time
from pathlib import Path

from marin_reels.publish.config import ScheduleConfig
from marin_reels.publish.schedule import (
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


def test_install_and_uninstall_use_runner(tmp_path: Path) -> None:
    cmds: list[list[str]] = []

    def runner(cmd: Sequence[str]) -> None:
        cmds.append(list(cmd))

    agents = tmp_path / "LaunchAgents"
    paths = install(
        CFG, tmp_path, executable=Path("/x/marin-reels"), agents_dir=agents, runner=runner, uid=501
    )
    assert paths == [plist_path(CFG, "daily", agents), plist_path(CFG, "metrics", agents)]
    assert all(p.exists() for p in paths)
    assert (tmp_path / "out" / "logs").is_dir()
    assert ["launchctl", "bootstrap", "gui/501", str(paths[0])] in cmds
    assert ["launchctl", "bootout", f"gui/501/{label(CFG, 'daily')}"] in cmds

    cmds.clear()
    removed = uninstall(CFG, agents_dir=agents, runner=runner, uid=501)
    assert removed == paths and not any(p.exists() for p in paths)
    assert all(c[1] == "bootout" for c in cmds) and len(cmds) == 2
