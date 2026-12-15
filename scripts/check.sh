#!/usr/bin/env bash
# The checks CI runs, in one place: `scripts/check.sh` runs both groups,
# `scripts/check.sh lint` or `scripts/check.sh test` one of them. Extra
# arguments go to pytest (`scripts/check.sh test -x -k publisher`).
set -euo pipefail
cd "$(dirname "$0")/.."

# The checks would run other versions than CI and the image install.
venv_matches_lock() {
  local plan pending
  if ! plan=$(poetry sync --with dev --dry-run 2>&1); then
    echo "Could not compare the virtualenv with poetry.lock:" >&2
    echo "$plan" | tail -3 >&2
    return 1
  fi
  pending=$(echo "$plan" \
    | grep -E '^\s+- (Installing|Updating|Downgrading|Removing)' \
    | grep -v 'Already installed' || true)
  if [ -n "$pending" ]; then
    echo "The virtualenv differs from poetry.lock; run: poetry sync --with dev" >&2
    echo "$pending" | head -5 >&2
    return 1
  fi
}

lint() {
  venv_matches_lock
  poetry run ruff check scholar_lens scripts tests eval
  poetry run black --check scholar_lens scripts tests eval
  poetry run mypy  # files: [tool.mypy] in pyproject.toml
  poetry run mypy --strict scholar_lens/domain scholar_lens/application
  poetry run lint-imports
}

test() {
  poetry run pytest tests/ -p no:cacheprovider \
    --cov=scholar_lens --cov=scripts --cov-report=term-missing \
    --cov-report=xml --cov-fail-under=93 "$@"
}

case "${1:-all}" in
  lint) lint ;;
  test) shift; test "$@" ;;
  all) lint; test ;;
  *) echo "usage: $0 [lint|test [pytest args]|all]" >&2; exit 2 ;;
esac
