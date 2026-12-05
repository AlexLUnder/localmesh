#!/usr/bin/env bash
set -euo pipefail

echo "==> Building standalone LocalMesh Desktop bundle (macOS / Linux)"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

if [ ! -d ".venv" ]; then
  echo "Error: .venv not found. Run 'bash scripts/install.sh' first." >&2
  exit 1
fi

.venv/bin/pip install --quiet pyinstaller
.venv/bin/pyinstaller \
  --noconfirm \
  --clean \
  --name LocalMesh \
  --add-data "config:config" \
  --add-data "src/localmesh/ui:localmesh/ui" \
  --add-data "src/localmesh/data:localmesh/data" \
  src/localmesh/desktop.py

echo ""
echo "Build complete! Bundle located at: $REPO_DIR/dist/LocalMesh"
