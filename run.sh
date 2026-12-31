#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
if [ ! -f .venv/.deps_installed ]; then
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/.deps_installed
fi
exec .venv/bin/python -m laz2model "$@"
