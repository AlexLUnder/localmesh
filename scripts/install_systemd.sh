#!/usr/bin/env bash
set -euo pipefail

echo "==> Installing LocalMesh user systemd service (Omarchy / Arch / Linux)"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LOCALMESH_BIN="$REPO_DIR/.venv/bin/localmesh"

if [ ! -x "$LOCALMESH_BIN" ]; then
  echo "Error: $LOCALMESH_BIN not found. Run 'bash scripts/install.sh' first." >&2
  exit 1
fi

HOST="${LOCALMESH_HOST:-0.0.0.0}"
PORT="${LOCALMESH_PORT:-8000}"
EXTRA_ARGS=""
if [ -n "${LOCALMESH_PEER:-}" ]; then
  EXTRA_ARGS="$EXTRA_ARGS --peer $LOCALMESH_PEER"
fi
if [ -n "${LOCALMESH_TIER:-}" ]; then
  EXTRA_ARGS="$EXTRA_ARGS --tier $LOCALMESH_TIER"
fi

UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"
UNIT_FILE="$UNIT_DIR/localmesh.service"

cat > "$UNIT_FILE" <<EOF
[Unit]
Description=LocalMesh — Hardware-Aware Multi-Specialist Local AI Server
After=network-online.target tailscaled.service
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$REPO_DIR
ExecStart=$LOCALMESH_BIN serve --real --host $HOST --port $PORT $EXTRA_ARGS
Restart=on-failure
RestartSec=5
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now localmesh.service

echo ""
echo "LocalMesh systemd service installed and started!"
echo "  Status:  systemctl --user status localmesh"
echo "  Logs:    journalctl --user -u localmesh -f"
echo "  Tip:     Run 'sudo loginctl enable-linger $USER' to keep it running after logout."
