#!/usr/bin/env bash
# =============================================================================
# FireXAI Desktop – One-Time Setup Script
# Run this once to install all dependencies and create the desktop shortcut.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
FIRE_XAI_DIR="$PROJECT_ROOT/fire-xai-detector"
FRONTEND_DIR="$FIRE_XAI_DIR/frontend"
DESKTOP_APP_DIR="$SCRIPT_DIR"

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║      🔥 FireXAI Desktop – Installation Script 🔥        ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# ── Check Node.js ─────────────────────────────────────────────────────────────
if ! command -v node &> /dev/null; then
  echo "❌ Node.js is not installed. Please install Node.js 18+ and re-run."
  exit 1
fi
NODE_VERSION=$(node --version | sed 's/v//')
NODE_MAJOR="${NODE_VERSION%%.*}"
if [ "$NODE_MAJOR" -lt 18 ]; then
  echo "❌ Node.js v$NODE_VERSION is too old. Please install Node.js 18+."
  exit 1
fi
echo "✅ Node.js v$NODE_VERSION detected"

# ── Check Python ──────────────────────────────────────────────────────────────
VENV_PYTHON="$FIRE_XAI_DIR/venv/bin/python"
if [ -f "$VENV_PYTHON" ]; then
  PY_VER=$("$VENV_PYTHON" --version 2>&1)
  echo "✅ Python (venv): $PY_VER"
else
  if command -v python3 &> /dev/null; then
    echo "✅ Python3 detected (no venv — you may need to set one up)"
  else
    echo "⚠️  Python3 not found. The AI backend will not work."
  fi
fi

# ── Install Electron App Dependencies ─────────────────────────────────────────
echo ""
echo "📦 Installing Electron dependencies..."
cd "$DESKTOP_APP_DIR"
npm install --silent
echo "✅ Electron dependencies installed"

# ── Build React Frontend ──────────────────────────────────────────────────────
echo ""
echo "🔨 Building React frontend..."
cd "$FRONTEND_DIR"
npm install --silent
npm run build --silent
echo "✅ React frontend built → $FRONTEND_DIR/dist/"

# ── Create Application Icon ───────────────────────────────────────────────────
mkdir -p "$DESKTOP_APP_DIR/assets"

# If no icon exists, create a placeholder PNG using Python
if [ ! -f "$DESKTOP_APP_DIR/assets/icon.png" ]; then
  echo "🎨 Generating application icon..."
  "$VENV_PYTHON" - <<'PYEOF' 2>/dev/null || echo "   (icon generation skipped – PIL not available)"
try:
    from PIL import Image, ImageDraw, ImageFont
    import os
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Background circle
    draw.ellipse([10, 10, size-10, size-10], fill=(26, 10, 0, 255))
    draw.ellipse([10, 10, size-10, size-10], outline=(251, 146, 60, 200), width=8)
    # Fire emoji-style text
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 280)
    except:
        font = ImageFont.load_default()
    draw.text((size//2, size//2), "🔥", font=font, anchor="mm")
    out = os.path.join(os.path.dirname(os.path.abspath("__file__")), "assets", "icon.png")
    # Actually use absolute path
    script_dir = os.environ.get("DESKTOP_APP_DIR", ".")
    out = os.path.join(script_dir, "assets", "icon.png")
    img.save(out)
    print(f"   Saved icon to {out}")
except Exception as e:
    print(f"   Skipped: {e}")
PYEOF
  # If Python icon generation failed, download a fire SVG fallback
  if [ ! -f "$DESKTOP_APP_DIR/assets/icon.png" ]; then
    # Create a minimal SVG-based PNG using bash
    cat > "$DESKTOP_APP_DIR/assets/icon.svg" <<'SVGEOF'
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="512" height="512">
  <circle cx="50" cy="50" r="48" fill="#1a0a00" stroke="#fb923c" stroke-width="2"/>
  <text y=".9em" font-size="70" x="50%" dominant-baseline="middle" text-anchor="middle" dy="0.1em">🔥</text>
</svg>
SVGEOF
    # Try convert (ImageMagick) as fallback
    if command -v convert &> /dev/null; then
      convert "$DESKTOP_APP_DIR/assets/icon.svg" "$DESKTOP_APP_DIR/assets/icon.png" 2>/dev/null && \
        echo "   Icon created via ImageMagick" || true
    fi
  fi
fi

# ── Create Desktop Shortcut ───────────────────────────────────────────────────
echo ""
echo "🖥️  Installing desktop shortcut..."

# Make launch.sh executable
chmod +x "$DESKTOP_APP_DIR/launch.sh"

# Write the .desktop file with absolute paths
DESKTOP_FILE="$DESKTOP_APP_DIR/FireXAI.desktop"
cat > "$DESKTOP_FILE" <<DESKEOF
[Desktop Entry]
Version=1.0
Type=Application
Name=FireXAI Detector
GenericName=Fire & Smoke Detection
Comment=Explainable AI Fire and Smoke Detection with LIME and SHAP
Exec=$DESKTOP_APP_DIR/launch.sh
Icon=$DESKTOP_APP_DIR/assets/icon.png
Terminal=false
StartupNotify=true
Categories=Science;Education;
Keywords=fire;smoke;detection;AI;XAI;YOLO;
StartupWMClass=FireXAI Detector
DESKEOF

chmod +x "$DESKTOP_FILE"

# Install to user's local applications directory
LOCAL_APPS_DIR="$HOME/.local/share/applications"
mkdir -p "$LOCAL_APPS_DIR"
cp "$DESKTOP_FILE" "$LOCAL_APPS_DIR/FireXAI.desktop"

# Also install on the Desktop itself
DESKTOP_DIR="$HOME/Desktop"
if [ -d "$DESKTOP_DIR" ]; then
  cp "$DESKTOP_FILE" "$DESKTOP_DIR/FireXAI.desktop"
  chmod +x "$DESKTOP_DIR/FireXAI.desktop"
  echo "✅ Shortcut placed on Desktop: $DESKTOP_DIR/FireXAI.desktop"
fi

# Update desktop database
if command -v update-desktop-database &> /dev/null; then
  update-desktop-database "$LOCAL_APPS_DIR" 2>/dev/null || true
fi

echo "✅ Installed to: $LOCAL_APPS_DIR/FireXAI.desktop"

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║                  ✅ Setup Complete!                       ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║  You can now launch FireXAI by:                          ║"
echo "║                                                           ║"
echo "║  Option 1: Double-click 'FireXAI Detector' on Desktop    ║"
echo "║  Option 2: Search 'FireXAI' in your app menu             ║"
echo "║  Option 3: Run: $DESKTOP_APP_DIR/launch.sh"
echo "║                                                           ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
