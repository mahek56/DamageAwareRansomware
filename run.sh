#!/usr/bin/env bash
# Starts the API and the web UI on http://127.0.0.1:8000 (change with PORT=9000 ./run.sh).
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run ./setup.sh first."; exit 1; }
PORT="${PORT:-8000}"
URL="http://127.0.0.1:${PORT}"
export PYTHONPATH=src
echo "DamageAware is starting at ${URL}  (Ctrl+C to stop)"
( sleep 3; if command -v open >/dev/null 2>&1; then open "$URL"; elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL"; fi ) >/dev/null 2>&1 &
exec .venv/bin/python -m uvicorn damageaware.api.app:app --host 127.0.0.1 --port "$PORT" --log-level warning
