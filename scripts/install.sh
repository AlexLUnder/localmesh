#!/usr/bin/env bash
set -euo pipefail

echo "==> LocalMesh Installer (Linux / macOS)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: $PYTHON_BIN is not installed. Please install Python 3.11+ first." >&2
  exit 1
fi

PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
PY_MAJOR="${PY_VER%%.*}"
PY_MINOR="${PY_VER##*.}"
if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 11 ]; }; then
  echo "Error: Python 3.11+ is required (found $PY_VER)." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

if [ ! -d ".venv" ]; then
  echo "==> Creating virtual environment (.venv)..."
  "$PYTHON_BIN" -m venv .venv
fi

echo "==> Installing LocalMesh with PDF/Excel/Chart support..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -e ".[data]"

echo ""
echo "==> Running hardware inspection (localmesh doctor)..."
.venv/bin/localmesh doctor

echo ""
echo "Installation complete!"
echo "Next steps:"
echo "  1. Download engine & recommended GGUF models:"
echo "     .venv/bin/localmesh pull"
echo "  2. Launch the Consumer Web UI + OpenAI-compatible server:"
echo "     .venv/bin/localmesh serve --real --host 0.0.0.0 --port 8000"
echo "  3. Or connect to a stronger Mesh GPU node over Tailscale:"
echo "     .venv/bin/localmesh serve --real --peer http://<GPU_NODE_TAILSCALE_IP>:8000"
