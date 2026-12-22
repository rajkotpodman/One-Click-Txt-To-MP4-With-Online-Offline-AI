# Changelog

## v1.0.0 (2026-12-22)
- **Universal Custom AI Provider System:** Added `openaudiodrama/ai_providers.py` and `openaudiodrama/tts/custom_openai_tts.py` supporting Online (Groq, OpenAI, Gemini, OpenRouter, DeepSeek, Recraft), Local/Offline (Ollama, LM Studio, LocalAI, vLLM, Kokoro-FastAPI), and Custom URL+API endpoints with live `/models` discovery for Text, SVG, and TTS roles.
- **Dark-Studio Line-Art SVG Engine:** Added `openaudiodrama/video/scene_planner.py`, `card_templates.py`, `card_renderer.py`, and `topic_video_composer.py` with `is_rich_svg()` quality gate, topic-neutral fallback SVGs, 5-second beat pacing, and locked top single-line captions (`Alignment: 8`, `MarginV: 85`).
- **Gradio Dark Studio UI:** Updated `app/studio_ui.py` with high-contrast Dark Studio styling, pasted `.txt` input, 30s fast topic preview toggle, and **Burn Top Captions** enabled by default.
- **Cross-OS Release Workflows:** Added `.github/workflows/ci.yml` and `.github/workflows/release.yml` for Windows, macOS, and Linux standalone builds.
