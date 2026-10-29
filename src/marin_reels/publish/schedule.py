"""launchd integration (macOS): LaunchAgents that fire the post job and the metrics pull.

launchd runs a missed ``StartCalendarInterval`` job when the Mac wakes; combined with the job's
own one-post-per-day guard that gives "post late rather than never, but never twice".

Note: ``StartCalendarInterval`` fires on the Mac's *system* local time, while the job's
slots and "calendar day" use ``JobConfig.tz``; keep the two the same zone.

Two agents are installed: ``<prefix>.daily`` (post job, at each slot time) and
``<prefix>.metrics`` (insights pull). Rendering is pure; install/uninstall shell out to
``launchctl`` through an injectable runner.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
import time as time_mod
from collections.abc import Callable, Sequence
from datetime import time
from pathlib import Path

from marin_reels.publish.config import ScheduleConfig

Runner = Callable[[Sequence[str]], int]  # returns the exit code

DAILY = "daily"
METRICS = "metrics"
WEEKLY = "weekly"
KINDS = (DAILY, METRICS, WEEKLY)


def launch_agents_dir() -> Path:
    return Path.home() / "Library" / "LaunchAgents"


def label(config: ScheduleConfig, kind: str) -> str:
    return f"{config.label_prefix}.{kind}"


def plist_path(config: ScheduleConfig, kind: str, agents_dir: Path | None = None) -> Path:
    return (agents_dir or launch_agents_dir()) / f"{label(config, kind)}.plist"


def default_executable() -> Path:
    """The ``marin-reels`` script next to the running interpreter (the project venv)."""
    return Path(sys.executable).parent / "marin-reels"


def render_plist(
    *,
    label: str,
    program_args: Sequence[str],
    times: Sequence[time],
    home: Path,
    log_name: str,
    weekday: int | None = None,
) -> bytes:
    """Render one LaunchAgent plist (pure)."""
    logs = home / "out" / "logs"
    doc = {
        "Label": label,
        "ProgramArguments": list(program_args),
        "WorkingDirectory": str(home),
        "EnvironmentVariables": {
            "MARIN_REELS_HOME": str(home),
            "PATH": "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin",
        },
        "StartCalendarInterval": [
            {
                **({} if weekday is None else {"Weekday": weekday}),
                "Hour": t.hour,
                "Minute": t.minute,
            }
            for t in times
        ],
        "StandardOutPath": str(logs / f"{log_name}.log"),
        "StandardErrorPath": str(logs / f"{log_name}.err.log"),
        "RunAtLoad": False,
        "ProcessType": "Background",
    }
    return plistlib.dumps(doc, sort_keys=False)


def render_all(
    config: ScheduleConfig, home: Path, executable: Path | None = None
) -> dict[str, bytes]:
    """kind -> plist bytes for all three agents."""
    exe = str(executable or default_executable())
    return {
        DAILY: render_plist(
            label=label(config, DAILY),
            program_args=[exe, *config.post_args],
            times=config.post_times,
            home=home,
            log_name="daily",
        ),
        METRICS: render_plist(
            label=label(config, METRICS),
            program_args=[exe, *config.metrics_args],
            times=config.metrics_times,
            home=home,
            log_name="metrics",
        ),
        WEEKLY: render_plist(
            label=label(config, WEEKLY),
            program_args=[exe, *config.weekly_args],
            times=(config.weekly_time,),
            home=home,
            log_name="weekly",
            weekday=config.weekly_weekday,
        ),
    }


class LaunchctlError(RuntimeError):
    """launchctl refused to load an agent."""


BOOTSTRAP_ATTEMPTS = 4


def _run(cmd: Sequence[str]) -> int:
    return subprocess.run(list(cmd), check=False, capture_output=True).returncode


def install(
    config: ScheduleConfig,
    home: Path,
    *,
    executable: Path | None = None,
    agents_dir: Path | None = None,
    runner: Runner = _run,
    uid: int | None = None,
    sleep: Callable[[float], None] = time_mod.sleep,
) -> list[Path]:
    """Write the plists and (re)load them with launchctl. Returns the plist paths.

    ``bootout`` is asynchronous, so ``bootstrap`` can briefly fail with "service already loaded";
    it is retried a few times and :class:`LaunchctlError` is raised if it never succeeds."""
    domain = f"gui/{os.getuid() if uid is None else uid}"
    (home / "out" / "logs").mkdir(parents=True, exist_ok=True)
    (agents_dir or launch_agents_dir()).mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for kind, data in render_all(config, home, executable).items():
        path = plist_path(config, kind, agents_dir)
        runner(["launchctl", "bootout", f"{domain}/{label(config, kind)}"])  # ok if not loaded
        path.write_bytes(data)
        for attempt in range(BOOTSTRAP_ATTEMPTS):
            rc = runner(["launchctl", "bootstrap", domain, str(path)])
            if rc == 0:
                break
            if attempt < BOOTSTRAP_ATTEMPTS - 1:
                sleep(1.0 * (attempt + 1))
        else:
            raise LaunchctlError(f"launchctl bootstrap {path.name} failed (exit {rc})")
        written.append(path)
    return written


def uninstall(
    config: ScheduleConfig,
    *,
    agents_dir: Path | None = None,
    runner: Runner = _run,
    uid: int | None = None,
) -> list[Path]:
    """Unload and delete the plists. Returns the paths that were removed."""
    domain = f"gui/{os.getuid() if uid is None else uid}"
    removed: list[Path] = []
    for kind in KINDS:
        path = plist_path(config, kind, agents_dir)
        runner(["launchctl", "bootout", f"{domain}/{label(config, kind)}"])
        if path.exists():
            path.unlink()
            removed.append(path)
    return removed
