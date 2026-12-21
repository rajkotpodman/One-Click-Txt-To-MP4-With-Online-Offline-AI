#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
APP_HOME="$HOME/.openaudiodrama"
VENV_DIR="$APP_HOME/venv"
WORKSPACE_DIR="$APP_HOME/workspace"

echo "=== Open Txt-to-Video Studio (Linux Bootstrap Installer) ==="
mkdir -p "$APP_HOME" "$WORKSPACE_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 not found. Install Python 3.10+ using your distro package manager."
  exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/pip" install "pydantic>=2.7.0" "numpy>=1.26.0" "soundfile>=0.12.1" "edge-tts>=7.0.0" "gradio>=5.0.0" "httpx>=0.27.0" "imageio-ffmpeg>=0.5.1" "faster-whisper>=1.1.0" "jiwer>=3.0.4" "kokoro-onnx>=0.4.0"
"$VENV_DIR/bin/pip" install -e "$REPO_DIR"

# Check Devanagari font
if command -v fc-list >/dev/null 2>&1; then
  if ! fc-list :lang=hi | grep -qi "Noto"; then
    echo "[TIP] Install Noto Sans Devanagari for crisp Hindi subtitles: sudo apt-get install -y fonts-noto-core"
  fi
fi

DESKTOP_FILE="$HOME/.local/share/applications/open-txt-to-video-studio.desktop"
mkdir -p "$(dirname "$DESKTOP_FILE")"
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=Open Txt-to-Video Studio
Comment=14-Language AI AudioDrama & Hindi Karaoke Shorts Studio
Exec=$VENV_DIR/bin/python -m app.studio_ui
Path=$REPO_DIR
Terminal=true
Categories=AudioVideo;Video;
EOF

echo "[SUCCESS] Installed! Launch from your app menu or run: $VENV_DIR/bin/python -m app.studio_ui"
