#!/usr/bin/env bash
set -euo pipefail

# LocalMesh 1-Liner Installer for macOS, Linux, and WSL
# Usage: curl -fsSL https://alexlunder.github.io/localmesh/install.sh | bash

INSTALL_DIR="${LOCALMESH_HOME:-$HOME/.localmesh/app}"
REPO_URL="https://github.com/AlexLUnder/localmesh.git"

echo "========================================="
echo "  LocalMesh — Local AI Installer"
echo "  Free • Open Source (MIT) • Runs on your devices"
echo "========================================="

if ! command -v git >/dev/null 2>&1; then
  echo "Error: git is required. Please install git and retry." >&2
  exit 1
fi

mkdir -p "$(dirname "$INSTALL_DIR")"
# The newest release, like the in-app updater ("stable"); LOCALMESH_UPDATE_CHANNEL=main follows the development line.
CHANNEL="${LOCALMESH_UPDATE_CHANNEL:-stable}"
latest_release() { git -C "$INSTALL_DIR" tag -l 'v*.*.*' --sort=-v:refname | head -n 1; }
if [ -d "$INSTALL_DIR/.git" ]; then
  echo "[1/3] Updating existing LocalMesh in $INSTALL_DIR..."
  if [ "$CHANNEL" = "main" ]; then
    git -C "$INSTALL_DIR" pull --ff-only origin main
  else
    git -C "$INSTALL_DIR" fetch --quiet --tags origin
    TAG="$(latest_release)"
    [ -n "$TAG" ] && git -C "$INSTALL_DIR" merge --ff-only "$TAG"
  fi
else
  echo "[1/3] Cloning LocalMesh into $INSTALL_DIR..."
  git clone --filter=blob:none "$REPO_URL" "$INSTALL_DIR"
  if [ "$CHANNEL" != "main" ]; then
    TAG="$(latest_release)"
    if [ -n "$TAG" ]; then
      echo "      release $TAG"
      git -C "$INSTALL_DIR" reset --quiet --hard "$TAG"
    fi
  fi
fi

echo "[2/3] Installing Python environment & dependencies..."
cd "$INSTALL_DIR"
bash scripts/install.sh

echo "[3/3] Linking existing local Ollama / LM Studio models (0 GB extra)..."
"$INSTALL_DIR/.venv/bin/localmesh" import-local || true

# Convenience symlink in ~/.local/bin
mkdir -p "$HOME/.local/bin"
ln -sf "$INSTALL_DIR/.venv/bin/localmesh" "$HOME/.local/bin/localmesh"

echo ""
echo "LocalMesh is installed!"
echo "Launch now:"
echo "  $INSTALL_DIR/.venv/bin/localmesh app --real"
echo "(Or download models first: $INSTALL_DIR/.venv/bin/localmesh pull)"
