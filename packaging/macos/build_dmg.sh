#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT_DIR"

DIST_DIR="$ROOT_DIR/dist"
mkdir -p "$DIST_DIR" build/bin

python3 -m pip install --upgrade pip
pip install "pydantic>=2.7.0" "numpy>=1.26.0" "soundfile>=0.12.1" "edge-tts>=7.0.0" "gradio>=5.0.0" "httpx>=0.27.0" "imageio-ffmpeg>=0.5.1" "faster-whisper>=1.1.0" "jiwer>=3.0.4" "kokoro-onnx>=0.4.0" "pyinstaller>=6.0.0"
pip install --no-deps -e .

FFMPEG_BIN="$(python3 -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
cp "$FFMPEG_BIN" build/bin/ffmpeg
chmod +x build/bin/ffmpeg

pyinstaller --noconfirm --clean --onedir --windowed \
  --name "Open Txt-to-Video Studio" \
  --add-data "openaudiodrama:openaudiodrama" \
  --add-data "app:app" \
  --add-data "kaggle_worker:kaggle_worker" \
  --add-data "samples:samples" \
  --add-binary "build/bin/ffmpeg:." \
  --collect-all gradio \
  --collect-all gradio_client \
  --collect-all safehttpx \
  --collect-all groovy \
  --collect-all edge_tts \
  --collect-all imageio_ffmpeg \
  --collect-all faster_whisper \
  --collect-all kokoro_onnx \
  packaging/launcher.py

# Package standalone .app into Open-Txt-To-Video-Studio-macos.zip
(cd "$DIST_DIR" && ditto -c -k --sequesterRsrc --keepParent "Open Txt-to-Video Studio.app" "Open-Txt-To-Video-Studio-macos.zip")
echo "[OK] Built $DIST_DIR/Open-Txt-To-Video-Studio-macos.zip"
