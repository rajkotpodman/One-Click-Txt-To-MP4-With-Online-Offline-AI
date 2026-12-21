# Studio Assets & GitHub CDN GIF Guide

Place your Creator Dark Studio screenshot at:
- `docs/assets/studio_ui_preview.png` (recommended `1280x800` or `1440x900` PNG, `< 1 MB`).

## How to Embed a `< 5 MB` Demo GIF via GitHub CDN
1. Record a 10–15 second clip of Tab 1 (One-Click Hindi `.txt -> MP4`) and compress to `< 5 MB`:
   ```bash
   ffmpeg -i demo.mp4 -vf "fps=12,scale=900:-1:flags=lanczos" -loop 0 studio_demo.gif
   ```
2. Open any new Issue (or comment) on `rajkotpodman/open-txt-to-video-studio`, drag-and-drop `studio_demo.gif` into the editor, and copy the generated `https://github.com/user-attachments/assets/...` URL (no need to submit the issue).
3. Paste the URL into `README.md` under **Studio Preview & Demo GIF**.
