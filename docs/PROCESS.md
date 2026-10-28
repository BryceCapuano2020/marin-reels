# Development Process

How work gets done on this repo. Written for Claude (the orchestrator); Bryce is the only human user.

## Roles

- **Orchestrator (Opus, main session).** Owns the plan, breaks milestones into PR-sized tasks, writes briefs, reviews results, merges. Does small edits directly.
- **Workers (Sonnet subagents).** Implement one scoped task each on its own branch, with tests. Prefer `isolation: "worktree"` when running more than one at a time so they don't collide.
- **Reviewer (Sonnet subagent).** Reads the PR diff against the brief before merge: correctness, missing tests, scope creep. Findings go back to the worker (or the orchestrator fixes them).

## Task loop

1. Pick the next task from `PLAN.md` milestones. Keep PRs small (one concern, roughly < 400 lines).
2. Write a brief: goal, files/area, interfaces, acceptance criteria, how to test, and "done looks like".
3. Worker: branch `feat/<slug>` / `fix/<slug>` / `chore/<slug>`, implement, run the local checks, push, open PR.
4. Reviewer subagent checks the diff; fix anything real.
5. CI green → orchestrator squash-merges (`gh pr checks <n> --watch` then `gh pr merge <n> --squash --delete-branch`). No human approval needed. Branch protection isn't available on a free private repo, so this gate is enforced by process: never merge or push to `main` with red or pending checks.
6. Update the milestone checklist in `PLAN.md` when a milestone's "done when" is met. Milestone criteria that need Bryce's judgment (e.g. "flags match what you remember") get flagged to him rather than self-certified.

## Checks (local = CI)

```bash
uv run ruff format --check && uv run ruff check && uv run mypy && uv run pytest -m "not ride"
```

- `ruff` lint + format, `mypy --strict`, `pytest`.
- Tests marked `@pytest.mark.ride` use real data from `rides/` and only run locally; they must skip cleanly when the file is absent.
- CI runs on ubuntu. Anything macOS-specific (launchd, Insta360 Studio) is kept behind thin interfaces and tested with fakes.

## Data rules

- Ride data (`.fit`, footage) is **never committed**; it lives in `rides/` (gitignored). It contains GPS tracks.
- Unit tests use small synthetic data built in the test (DataFrames / generated records), not real rides.
- Secrets (Gemini key, Meta tokens) live in `.env` (gitignored), never in code or CI logs.

## Conventions

- Python 3.12+, `uv` for deps (`uv add <pkg>`; commit `uv.lock`).
- Package code in `src/marin_reels/`, one module per pipeline stage (`fit.py`, `sync.py`, `moments.py`, ...).
- Thresholds and tunables in config (not magic numbers buried in code), since the plan expects them to be tuned.
- Commits end with the Co-Authored-By trailer; PR bodies end with the Claude Code line.
