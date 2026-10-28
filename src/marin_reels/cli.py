"""Command-line entry point."""

import argparse
import json
import sys
from pathlib import Path

import fitdecode

from marin_reels.fit import FitRide, format_summary, load_fit
from marin_reels.moments import find_moments, format_moments_table


def _load(path: Path) -> FitRide | None:
    """Load a .fit file; on failure print one line to stderr and return None."""
    try:
        return load_fit(path)
    except FileNotFoundError:
        print(f"error: file not found: {path}", file=sys.stderr)
    except fitdecode.FitError as exc:
        print(f"error: cannot read {path} as a .fit file: {exc}", file=sys.stderr)
    except OSError as exc:
        print(f"error: cannot read {path}: {exc.strerror or exc}", file=sys.stderr)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="marin-reels")
    sub = parser.add_subparsers(dest="command")
    fit_summary = sub.add_parser("fit-summary", help="print a short summary of a .fit file")
    fit_summary.add_argument("path", type=Path, help="path to a .fit file")
    moments = sub.add_parser("moments", help="list candidate moments found in a .fit file")
    moments.add_argument("path", type=Path, help="path to a .fit file")
    moments.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = parser.parse_args(argv)
    if args.command == "fit-summary":
        ride = _load(args.path)
        if ride is None:
            return 1
        print(format_summary(ride))
        return 0
    if args.command == "moments":
        ride = _load(args.path)
        if ride is None:
            return 1
        found = find_moments(ride)
        if args.json:
            print(json.dumps([m.to_dict() for m in found], indent=2))
        else:
            print(format_moments_table(found))
        return 0
    parser.print_help()
    return 0
