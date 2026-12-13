#!/usr/bin/env bash
set -euo pipefail

# LocalMesh uninstaller for macOS, Linux, and WSL (removes what install.sh added)
# Usage: curl -fsSL https://alexlunder.github.io/localmesh/uninstall.sh | bash
#
# Removes the app folder (~/.localmesh/app: the code and its .venv) and the ~/.local/bin/localmesh link.
# Your data stays: chats, library, models and tokens in ~/.localmesh. Delete that folder yourself to remove them.
# Environment: LOCALMESH_HOME = the install folder, if you chose another one.

INSTALL_DIR="${LOCALMESH_HOME:-$HOME/.localmesh/app}"
INSTALL_DIR="${INSTALL_DIR%/}"  # a trailing slash would make rm follow a link into its target
LINK="$HOME/.local/bin/localmesh"

echo "==> LocalMesh uninstaller"
if [ ! -e "$INSTALL_DIR" ]; then
  echo "Nothing to remove: $INSTALL_DIR does not exist."
else
  # Only ever delete a LocalMesh checkout: never a home folder or a data folder passed by mistake.
  if [ ! -f "$INSTALL_DIR/pyproject.toml" ] || ! grep -q '^name = "localmesh"' "$INSTALL_DIR/pyproject.toml"; then
    echo "Error: $INSTALL_DIR is not a LocalMesh install (no LocalMesh pyproject.toml): not removing it." >&2
    exit 1
  fi
  if [ -L "$INSTALL_DIR" ]; then
    echo "Error: $INSTALL_DIR is a link: not removing it (remove the link, or the folder it points to, yourself)." >&2
    exit 1
  fi
  # a developer's own checkout: never wipe work that is not committed and pushed
  if [ -d "$INSTALL_DIR/.git" ] && command -v git >/dev/null 2>&1; then
    if [ -n "$(git -C "$INSTALL_DIR" status --porcelain 2>/dev/null)" ] || \
       [ -n "$(git -C "$INSTALL_DIR" log --oneline '@{u}..HEAD' 2>/dev/null)" ]; then
      echo "Error: $INSTALL_DIR has uncommitted or unpushed changes: not removing it." >&2
      exit 1
    fi
  fi
  if command -v pgrep >/dev/null 2>&1 && pgrep -f "$INSTALL_DIR/.venv/bin/" >/dev/null 2>&1; then
    echo "Error: LocalMesh is still running from $INSTALL_DIR. Stop it first (Ctrl+C, or: systemctl --user stop localmesh)." >&2
    exit 1
  fi
  rm -rf "$INSTALL_DIR"
  echo "Removed $INSTALL_DIR"
fi
if [ -L "$LINK" ]; then
  case "$(readlink "$LINK")" in
    "$INSTALL_DIR"/*) rm -f "$LINK"; echo "Removed $LINK" ;;
  esac
fi
UNIT="$HOME/.config/systemd/user/localmesh.service"
if [ -f "$UNIT" ] && grep -q "$INSTALL_DIR" "$UNIT"; then
  echo "Note: the systemd user service still points at the removed folder. Remove it with:"
  echo "  systemctl --user disable --now localmesh && rm \"$UNIT\" && systemctl --user daemon-reload"
fi
DATA_DIR="$HOME/.localmesh"
echo ""
echo "LocalMesh is uninstalled. Your data is still in $DATA_DIR (chats, library, models, tokens)."
echo "To delete it too: rm -rf \"$DATA_DIR\""
