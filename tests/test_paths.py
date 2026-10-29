from pathlib import Path

import pytest

from marin_reels.paths import Paths, default_paths


def test_layout(tmp_path: Path) -> None:
    p = Paths(tmp_path)
    assert p.ride_dir("r1") == tmp_path / "rides" / "r1"
    assert p.ride_out("r1") == tmp_path / "out" / "r1"
    assert p.db == tmp_path / "data" / "marin_reels.db"


def test_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARIN_REELS_HOME", str(tmp_path))
    assert default_paths().home == tmp_path.resolve()
