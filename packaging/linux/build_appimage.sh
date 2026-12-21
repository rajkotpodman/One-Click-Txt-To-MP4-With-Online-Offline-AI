#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
APPDIR="$ROOT_DIR/build/OpenTxtToVideoStudio.AppDir"

rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$DIST_DIR"

cp -R "$ROOT_DIR/openaudiodrama" "$APPDIR/"
cp -R "$ROOT_DIR/app" "$APPDIR/"
cp -R "$ROOT_DIR/packaging" "$APPDIR/"
cp "$ROOT_DIR/pyproject.toml" "$ROOT_DIR/README.md" "$ROOT_DIR/LICENSE" "$APPDIR/"

cat > "$APPDIR/AppRun" <<'EOF'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/packaging/linux/install_open_txt_to_video_studio.sh" "$@"
EOF
chmod +x "$APPDIR/AppRun" "$APPDIR/packaging/linux/install_open_txt_to_video_studio.sh"

cat > "$APPDIR/open-txt-to-video-studio.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Open Txt-to-Video Studio
Exec=AppRun
Icon=applications-multimedia
Categories=AudioVideo;
EOF

if command -v appimagetool >/dev/null 2>&1; then
  ARCH=x86_64 appimagetool "$APPDIR" "$DIST_DIR/Open-Txt-To-Video-Studio-linux-x86_64.AppImage"
  echo "[OK] Built $DIST_DIR/Open-Txt-To-Video-Studio-linux-x86_64.AppImage"
else
  tar -czf "$DIST_DIR/Open-Txt-To-Video-Studio-linux-x86_64.tar.gz" -C "$APPDIR" .
  echo "[OK] appimagetool not found; built $DIST_DIR/Open-Txt-To-Video-Studio-linux-x86_64.tar.gz"
fi
