"""Command-line entry point."""

import argparse
from pathlib import Path

from marin_reels.fit import format_summary, load_fit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="marin-reels")
    sub = parser.add_subparsers(dest="command")
    fit_summary = sub.add_parser("fit-summary", help="print a short summary of a .fit file")
    fit_summary.add_argument("path", type=Path, help="path to a .fit file")
    args = parser.parse_args(argv)
    if args.command == "fit-summary":
        print(format_summary(load_fit(args.path)))
        return 0
    parser.print_help()
    return 0
