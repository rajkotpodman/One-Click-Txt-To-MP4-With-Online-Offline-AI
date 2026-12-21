#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
STAGE_DIR="$ROOT_DIR/build/macos_dmg"

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR/Open Txt-to-Video Studio" "$DIST_DIR"

cp -R "$ROOT_DIR/openaudiodrama" "$STAGE_DIR/Open Txt-to-Video Studio/"
cp -R "$ROOT_DIR/app" "$STAGE_DIR/Open Txt-to-Video Studio/"
cp -R "$ROOT_DIR/packaging" "$STAGE_DIR/Open Txt-to-Video Studio/"
cp "$ROOT_DIR/pyproject.toml" "$ROOT_DIR/README.md" "$ROOT_DIR/LICENSE" "$STAGE_DIR/Open Txt-to-Video Studio/"
cp "$ROOT_DIR/packaging/macos/install_open_txt_to_video_studio.command" "$STAGE_DIR/Open Txt-to-Video Studio/Install Studio.command"
chmod +x "$STAGE_DIR/Open Txt-to-Video Studio/Install Studio.command"

if command -v hdiutil >/dev/null 2>&1; then
  hdiutil create -volname "Open Txt-to-Video Studio" -srcfolder "$STAGE_DIR" -ov -format UDZO "$DIST_DIR/Open-Txt-To-Video-Studio-macos.dmg"
  echo "[OK] Built $DIST_DIR/Open-Txt-To-Video-Studio-macos.dmg"
else
  tar -czf "$DIST_DIR/Open-Txt-To-Video-Studio-macos.tar.gz" -C "$STAGE_DIR" .
  echo "[OK] hdiutil not available; built tarball $DIST_DIR/Open-Txt-To-Video-Studio-macos.tar.gz"
fi
