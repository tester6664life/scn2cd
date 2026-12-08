#!/usr/bin/env bash

cd "${OPENHANDS_PROJECT_DIR:-$PWD}"

if [ -x .venv/bin/ruff ] && [ -x .venv/bin/pytest ]; then
  RUFF=.venv/bin/ruff
  PYTEST=.venv/bin/pytest
else
  RUFF=ruff
  PYTEST=pytest
fi

if ! command -v "$RUFF" >/dev/null 2>&1 || ! command -v "$PYTEST" >/dev/null 2>&1; then
  printf '%s\n' '{"decision": "deny", "reason": "Quality gate failed: fix all ruff and pytest errors before finishing."}'
  exit 2
fi

status=0
"$RUFF" check . || status=1
"$PYTEST" -q || status=1

if [ "$status" -ne 0 ]; then
  printf '%s\n' '{"decision": "deny", "reason": "Quality gate failed: fix all ruff and pytest errors before finishing."}'
  exit 2
fi

exit 0
