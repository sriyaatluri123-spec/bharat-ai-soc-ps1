#!/usr/bin/env bash
# One-click offline laptop demo (Linux / macOS / Git Bash).
# Creates a local venv if needed, installs CPU deps, starts Flask on http://127.0.0.1:5000
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

pick_py() {
  if [[ -x "${BHARAT_PYTHON:-}" ]]; then echo "$BHARAT_PYTHON"; return; fi
  if [[ -x /workspace/bharat_arm_ps1/.venv/bin/python ]]; then
    echo /workspace/bharat_arm_ps1/.venv/bin/python; return
  fi
  if [[ -x "$ROOT/.venv/bin/python" ]]; then echo "$ROOT/.venv/bin/python"; return; fi
  if command -v python3 >/dev/null; then echo python3; return; fi
  echo python
}

PY="$(pick_py)"
if [[ ! -x "$ROOT/.venv/bin/python" && "$PY" != /workspace/bharat_arm_ps1/.venv/bin/python ]]; then
  echo "Creating $ROOT/.venv ..."
  "$PY" -m venv "$ROOT/.venv"
  PY="$ROOT/.venv/bin/python"
  "$PY" -m pip install --upgrade pip
  # CPU torch first if not already present
  "$PY" -c "import torch" 2>/dev/null || "$PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  "$PY" -m pip install -r "$ROOT/requirements.txt"
fi
# Prefer the workspace venv if that is what we found
if [[ -x /workspace/bharat_arm_ps1/.venv/bin/python && "$PY" == /workspace/bharat_arm_ps1/.venv/bin/python ]]; then
  :
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
fi

if [[ ! -f "$ROOT/models/crop_pest_vision_int8.onnx" && ! -f "$ROOT/models/crop_pest_vision_fp32.onnx" ]]; then
  echo "No ONNX model under models/. Train first:"
  echo "  $PY vision/train.py"
  echo "Continuing anyway so you can see the UI error if you want to stop with Ctrl+C."
fi

export BHARAT_HOST="${BHARAT_HOST:-127.0.0.1}"
export BHARAT_PORT="${BHARAT_PORT:-5000}"
echo "Starting offline Field Assistant at http://${BHARAT_HOST}:${BHARAT_PORT}"
echo "You can turn the internet off / use airplane mode. Press Ctrl+C to stop."
exec "$PY" "$ROOT/app/app.py"
