#!/usr/bin/env bash
# One-time install: creates .venv and installs the dependencies. Usage: ./setup.sh [dev]
# "dev" also installs matplotlib/pytest/httpx so you can run the tests and the evaluator.
set -euo pipefail
cd "$(dirname "$0")"

pick_python() {
  if [ -n "${PYTHON:-}" ]; then echo "$PYTHON"; return 0; fi
  for c in python3.12 python3.11 python3.10 python3.13 python3; do
    if command -v "$c" >/dev/null 2>&1 && [ "$("$c" -c 'import sys; print(int((3, 10) <= sys.version_info[:2] <= (3, 13)))')" = 1 ]; then echo "$c"; return 0; fi
  done
  return 1
}

PY="$(pick_python)" || { echo "Need Python 3.10 to 3.13 (3.12 recommended). Install one, or run: PYTHON=/path/to/python ./setup.sh"; exit 1; }
echo "Using $("$PY" --version) at $(command -v "$PY")"
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip --quiet
if [ "${1:-}" = "dev" ]; then .venv/bin/pip install -r requirements.txt; else .venv/bin/pip install -r requirements-run.txt; fi
echo "Checking the install (loads all 20 saved models and analyses a sample report)..."
PYTHONPATH=src .venv/bin/python scripts/check_install.py
echo
echo "Setup complete. Start the app with:  ./run.sh"
