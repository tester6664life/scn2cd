#!/usr/bin/env bash
set -e

cd "${OPENHANDS_PROJECT_DIR:-$PWD}"

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip --quiet
.venv/bin/pip install -r requirements.txt pytest ruff
