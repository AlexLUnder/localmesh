#!/usr/bin/env bash
set -euo pipefail

# LocalMesh 1-Liner Installer for macOS, Linux, and WSL
# Usage: curl -fsSL https://alexlunder.github.io/localmesh/install.sh | bash
#
# Installs the newest GitHub release (the one update channel, D10) as a git checkout in ~/.localmesh/app.
# Run it again to update: an existing install updates through `localmesh update` (refused while a job runs).
# Your data (~/.localmesh: chats, library, models, tokens) is never touched.
#
# Environment (all optional):
#   LOCALMESH_HOME            install folder (default ~/.localmesh/app)
#   LOCALMESH_UPDATE_CHANNEL  main = every commit on main (developers only); default: the newest release
#   LOCALMESH_REF             install exactly this branch, tag or commit (testing; CI uses it)
#   LOCALMESH_REPO_URL        clone from here instead of GitHub (testing; CI uses the checked-out source)

INSTALL_DIR="${LOCALMESH_HOME:-$HOME/.localmesh/app}"
REPO_URL="${LOCALMESH_REPO_URL:-https://github.com/AlexLUnder/localmesh.git}"
RELEASES_API="https://api.github.com/repos/AlexLUnder/localmesh/releases/latest"
CHANNEL="${LOCALMESH_UPDATE_CHANNEL:-stable}"
REF="${LOCALMESH_REF:-}"

echo "========================================="
echo "  LocalMesh — Local AI Installer"
echo "  Free • Open Source (MIT) • Runs on your devices"
echo "========================================="

if ! command -v git >/dev/null 2>&1; then
  echo "Error: git is required." >&2
  echo "  - macOS:         xcode-select --install   (or: brew install git)" >&2
  echo "  - Ubuntu/Debian: sudo apt install -y git" >&2
  exit 1
fi

# The release tag GitHub calls "latest" (the same one the in-app updater offers); empty when offline.
latest_release_tag() {
  command -v curl >/dev/null 2>&1 || return 0
  curl -fsSL --max-time 10 -H "Accept: application/vnd.github+json" "$RELEASES_API" 2>/dev/null \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\(v[0-9][0-9.]*\)".*/\1/p' | head -n 1 || true
}
# Fallback: the highest vX.Y.Z tag in the checkout.
highest_local_tag() { git -C "$INSTALL_DIR" tag -l 'v*.*.*' --sort=-v:refname | head -n 1; }

checkout_ref() {
  local ref="$1"
  git -C "$INSTALL_DIR" checkout --quiet --detach "$ref" 2>/dev/null \
    || git -C "$INSTALL_DIR" checkout --quiet --detach "origin/$ref"
}

mkdir -p "$(dirname "$INSTALL_DIR")"
if [ -d "$INSTALL_DIR/.git" ]; then
  echo "[1/3] Updating existing LocalMesh in $INSTALL_DIR..."
  if [ -n "$REF" ]; then
    git -C "$INSTALL_DIR" fetch --quiet --tags origin
    checkout_ref "$REF"
  elif [ -x "$INSTALL_DIR/.venv/bin/localmesh" ]; then
    # the same path as Settings > Check Updates: release tag, fast-forward only, refused while a job runs
    "$INSTALL_DIR/.venv/bin/localmesh" update
  elif [ "$CHANNEL" = "main" ]; then
    git -C "$INSTALL_DIR" pull --ff-only origin main
  else
    git -C "$INSTALL_DIR" fetch --quiet --tags origin
    TAG="$(latest_release_tag)"; [ -n "$TAG" ] || TAG="$(highest_local_tag)"
    [ -n "$TAG" ] && git -C "$INSTALL_DIR" merge --ff-only "$TAG"
  fi
else
  echo "[1/3] Cloning LocalMesh into $INSTALL_DIR..."
  git clone --quiet --filter=blob:none "$REPO_URL" "$INSTALL_DIR"
  if [ -n "$REF" ]; then
    echo "      ref $REF"
    checkout_ref "$REF"
  elif [ "$CHANNEL" != "main" ]; then
    TAG="$(latest_release_tag)"; [ -n "$TAG" ] || TAG="$(highest_local_tag)"
    if [ -n "$TAG" ]; then
      echo "      release $TAG"
      git -C "$INSTALL_DIR" checkout --quiet --detach "$TAG"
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
echo "Update later: localmesh update   ·   Uninstall: curl -fsSL https://alexlunder.github.io/localmesh/uninstall.sh | bash"
