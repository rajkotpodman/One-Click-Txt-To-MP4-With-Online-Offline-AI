#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT_DIR"

DIST_DIR="$ROOT_DIR/dist"
APPDIR="$ROOT_DIR/build/OpenTxtToVideoStudio.AppDir"

python3 -m pip install --upgrade pip
pip install "pydantic>=2.7.0" "numpy>=1.26.0" "soundfile>=0.12.1" "edge-tts>=7.0.0" "gradio>=5.0.0" "httpx>=0.27.0" "imageio-ffmpeg>=0.5.1" "faster-whisper>=1.1.0" "jiwer>=3.0.4" "kokoro-onnx>=0.4.0" "pyinstaller>=6.0.0"
pip install --no-deps -e .

mkdir -p build/bin
FFMPEG_BIN="$(python3 -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
cp "$FFMPEG_BIN" build/bin/ffmpeg
chmod +x build/bin/ffmpeg

pyinstaller --noconfirm --clean --onedir \
  --name OpenTxtToVideoStudio \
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

rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$DIST_DIR"
cp -R "$DIST_DIR/OpenTxtToVideoStudio/"* "$APPDIR/usr/bin/"

cat > "$APPDIR/AppRun" <<'EOF'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "$0")")"
export PATH="$HERE/usr/bin:$PATH"
exec "$HERE/usr/bin/OpenTxtToVideoStudio" "$@"
EOF
chmod +x "$APPDIR/AppRun"

cat > "$APPDIR/open-txt-to-video-studio.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Open Txt-to-Video Studio
Exec=AppRun
Icon=open-txt-to-video-studio
Categories=AudioVideo;Video;
EOF

# Minimal 1x1 PNG icon placeholder so appimagetool validates cleanly
python3 -c "import base64; open('$APPDIR/open-txt-to-video-studio.png','wb').write(base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='))"

if command -v appimagetool >/dev/null 2>&1; then
  ARCH=x86_64 appimagetool "$APPDIR" "$DIST_DIR/Open-Txt-To-Video-Studio-x86_64.AppImage"
  echo "[OK] Built $DIST_DIR/Open-Txt-To-Video-Studio-x86_64.AppImage"
else
  tar -czf "$DIST_DIR/Open-Txt-To-Video-Studio-linux-x86_64.tar.gz" -C "$APPDIR" .
  echo "[OK] Built $DIST_DIR/Open-Txt-To-Video-Studio-linux-x86_64.tar.gz"
fi
