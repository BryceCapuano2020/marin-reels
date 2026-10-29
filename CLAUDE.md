# CLAUDE.md

Marin cycling reels pipeline: 360 ride footage + .fit telemetry → Instagram Reels. See `PLAN.md` for the product plan and milestones, `docs/PROCESS.md` for how work is done, `docs/ARCHITECTURE.md` for module contracts (orchestrator + Sonnet subagents, PR flow, auto-merge on green CI).

- Stack: Python 3.12+, uv, ruff, mypy strict, pytest. Code in `src/marin_reels/`.
- Run all checks: `uv run ruff format --check && uv run ruff check && uv run mypy && uv run pytest -m "not ride"`
- Real rides live in `rides/` (gitignored, contains GPS). Example: `rides/Fat_Cake.fit`. Never commit ride data.
- Repo: github.com/BryceCapuano2020/marin-reels (private). Squash-merge only.
