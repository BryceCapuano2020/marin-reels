"""Command-line entry point."""

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="marin-reels")
    parser.parse_args(argv)
    parser.print_help()
    return 0
