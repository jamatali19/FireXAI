#!/usr/bin/env bash
# =============================================================================
# FireXAI Desktop Launcher
# Runs the Electron application. No terminal stays open.
# =============================================================================

set -euo pipefail

# Resolve the directory of this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DESKTOP_APP_DIR="$SCRIPT_DIR"
FIRE_XAI_DIR="$PROJECT_ROOT/fire-xai-detector"
FRONTEND_DIR="$FIRE_XAI_DIR/frontend"

echo "[FireXAI] Starting launcher from: $SCRIPT_DIR"

# ── Step 1: Build frontend if dist is missing or stale ───────────────────────
DIST_INDEX="$FRONTEND_DIR/dist/index.html"
if [ ! -f "$DIST_INDEX" ]; then
  echo "[FireXAI] Frontend dist not found. Building React app..."
  cd "$FRONTEND_DIR"
  npm install --silent
  npm run build --silent
  cd "$SCRIPT_DIR"
fi

# ── Step 2: Install Electron if missing ──────────────────────────────────────
if [ ! -d "$DESKTOP_APP_DIR/node_modules/electron" ]; then
  echo "[FireXAI] Installing Electron dependencies..."
  cd "$DESKTOP_APP_DIR"
  npm install --silent
fi

# ── Step 3: Launch Electron (detached, no terminal) ──────────────────────────
cd "$DESKTOP_APP_DIR"
exec npx electron . "$@"
