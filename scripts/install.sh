#!/usr/bin/env bash
set -euo pipefail

echo "==> LocalMesh Installer (Linux / macOS)"

is_py311_plus() {
  local bin="$1"
  command -v "$bin" >/dev/null 2>&1 || [ -x "$bin" ] || return 1
  "$bin" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1
}

SELECTED_PYTHON=""
if [ -n "${PYTHON_BIN:-}" ]; then
  if is_py311_plus "$PYTHON_BIN"; then
    SELECTED_PYTHON="$PYTHON_BIN"
  else
    FOUND_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo 'unknown')"
    echo "Error: PYTHON_BIN=$PYTHON_BIN is not Python 3.11+ (found $FOUND_VER)." >&2
    exit 1
  fi
else
  for candidate in \
    python3.13 python3.12 python3.11 python3 \
    /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 \
    /usr/local/bin/python3.13 /usr/local/bin/python3.12 /usr/local/bin/python3.11
  do
    if is_py311_plus "$candidate"; then
      SELECTED_PYTHON="$candidate"
      break
    fi
  done
fi

if [ -z "$SELECTED_PYTHON" ]; then
  FOUND_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo 'not found')"
  echo "Error: Python 3.11+ is required (default python3: $FOUND_VER)." >&2
  echo "" >&2
  echo "Install Python 3.12 and re-run:" >&2
  echo "  - macOS (Homebrew): brew install python@3.12" >&2
  echo "  - Ubuntu/Debian:    sudo apt update && sudo apt install -y python3.12 python3.12-venv" >&2
  echo "  - Or specify path:  PYTHON_BIN=/path/to/python3.12 bash scripts/install.sh" >&2
  exit 1
fi

PY_VER="$("$SELECTED_PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
echo "==> Using Python $PY_VER ($SELECTED_PYTHON)"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

if [ ! -d ".venv" ]; then
  echo "==> Creating virtual environment (.venv)..."
  "$SELECTED_PYTHON" -m venv .venv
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
echo "     .venv/bin/localmesh serve --real --host 0.0.0.0 --port 8000   (prints an access token + login link)"
echo "  3. Or connect to a stronger Mesh GPU node over Tailscale:"
echo "     .venv/bin/localmesh serve --real --peer http://<GPU_NODE_TAILSCALE_IP>:8000"
