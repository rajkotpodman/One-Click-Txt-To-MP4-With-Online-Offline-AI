# Dark-Studio Line-Art SVG Director

## Pipeline Stages
1. **Scene Planning (`openaudiodrama/video/scene_planner.py`):**
   - Segments script + SRT cues into 8–12 contiguous scenes covering `0.0s` to full audio duration.
   - Enforces `sanitize_svg_code()` and `is_rich_svg()` (`viewBox="0 0 900 780"`, `>= 6` non-rect geometric primitives, rejecting box-only diagrams).
   - Falls back cleanly to topic-neutral Dark-Studio Line-Art templates (`card_templates.py`).
2. **Card Rendering (`openaudiodrama/video/card_renderer.py`):**
   - Priority: Playwright Chromium -> Edge/Chrome headless CLI -> Pillow offline fallback.
   - Content-hash caching in `workspace/<stem>_cards/render_manifest.json` (`--force` to re-render).
3. **Composition (`openaudiodrama/video/topic_video_composer.py`):**
   - 5-second beat-paced Ken Burns motion (`fps=30`, `settb=AVTB`), clamped `xfade`, and locked top single-line ASS captions (`Alignment: 8`, `MarginL/R: 32`, `MarginV: 85`, `Fontsize: 70`).
