#!/usr/bin/env bash
# Squash-merge a PR only after its CI checks exist and pass.
# Usage: scripts/merge-pr.sh <pr-number>
set -euo pipefail
pr="$1"

for _ in $(seq 1 30); do
  if gh pr checks "$pr" >/dev/null 2>&1 || [ $? -eq 8 ]; then break; fi  # 8 = pending
  sleep 5
done

gh pr checks "$pr" --watch --fail-fast --interval 10
gh pr merge "$pr" --squash --delete-branch
