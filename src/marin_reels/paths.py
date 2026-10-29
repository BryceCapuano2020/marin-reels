"""Where ride inputs, renders and the database live."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    home: Path

    @property
    def rides(self) -> Path:
        return self.home / "rides"

    @property
    def out(self) -> Path:
        return self.home / "out"

    @property
    def db(self) -> Path:
        return self.home / "data" / "marin_reels.db"

    def ride_dir(self, ride_id: str) -> Path:
        return self.rides / ride_id

    def ride_out(self, ride_id: str) -> Path:
        return self.out / ride_id


def default_paths() -> Paths:
    return Paths(Path(os.environ.get("MARIN_REELS_HOME", ".")).resolve())
