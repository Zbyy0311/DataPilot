#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -d ".venv/bin" ]; then
  PYTHON=".venv/bin/python"
else
  PYTHON="python"
fi

echo "Starting DataPilot backend on http://localhost:8000 ..."
"$PYTHON" -m uvicorn backend.main:app --reload --port 8000
