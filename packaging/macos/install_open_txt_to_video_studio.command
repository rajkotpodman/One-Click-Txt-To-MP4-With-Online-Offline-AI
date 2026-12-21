#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
APP_HOME="$HOME/.openaudiodrama"
VENV_DIR="$APP_HOME/venv"
WORKSPACE_DIR="$APP_HOME/workspace"

echo "=== Open Txt-to-Video Studio (macOS Bootstrap Installer) ==="
mkdir -p "$APP_HOME" "$WORKSPACE_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    brew install python@3.11 ffmpeg
  else
    echo "[ERROR] python3 not found. Please install Python 3.10+ from https://www.python.org/downloads/."
    exit 1
  fi
fi

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/pip" install "pydantic>=2.7.0" "numpy>=1.26.0" "soundfile>=0.12.1" "edge-tts>=7.0.0" "gradio>=5.0.0" "httpx>=0.27.0" "imageio-ffmpeg>=0.5.1" "faster-whisper>=1.1.0" "jiwer>=3.0.4" "kokoro-onnx>=0.4.0"
"$VENV_DIR/bin/pip" install -e "$REPO_DIR"

if command -v brew >/dev/null 2>&1; then
  brew list --cask font-noto-sans-devanagari >/dev/null 2>&1 || echo "[TIP] Install Devanagari font via: brew install --cask font-noto-sans-devanagari"
fi

LAUNCHER="$HOME/Desktop/Open Txt-to-Video Studio.command"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
cd "$REPO_DIR"
"$VENV_DIR/bin/python" -m app.studio_ui
EOF
chmod +x "$LAUNCHER"

echo "[SUCCESS] Installed! Double-click 'Open Txt-to-Video Studio.command' on your Desktop."
