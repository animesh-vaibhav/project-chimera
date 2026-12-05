#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_EXE=".venv/bin/python"
if [ ! -x "$PYTHON_EXE" ]; then
  echo "[ERROR] Active .venv not found at $PYTHON_EXE."
  exit 1
fi
"$PYTHON_EXE" -m core.runtime
"$PYTHON_EXE" bricks/brick6_neuromechfly/process_b_runner.py --ticks 3000 &
PROC_B_PID=$!
trap 'kill $PROC_B_PID 2>/dev/null || true' EXIT
echo "Starting CHIMERA Process A Mission Control on http://127.0.0.1:8765 ..."
"$PYTHON_EXE" -m uvicorn ui.server:app --host 127.0.0.1 --port 8765
