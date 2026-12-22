# Universal AI Providers Guide

`openaudiodrama/ai_providers.py` lets you connect any OpenAI-compatible Text, SVG, or TTS endpoint—online or offline.

## Supported Roles
- **Text / Script AI (`text_llm`):** Drives `scene_planner.py` via `POST <base_url>/chat/completions`.
- **SVG / Visual AI (`svg_ai`):** Optional separate provider for per-scene `<svg viewBox="0 0 900 780">` generation (`Same as Text AI` can be toggled off in the UI).
- **TTS Voice AI (`tts_ai`):** Supports `edge_tts`, Google Cloud / Azure auto-routing, Kokoro-FastAPI, or `CustomOpenAITTSEngine` (`POST <base_url>/audio/speech`) outputting 24kHz mono PCM_16 WAV.

## Dynamic Model Discovery
Click **Fetch Models** in the UI or call `fetch_available_models(base_url, api_key)` to query `GET <base_url>/models` and populate the model dropdown automatically. For local servers (`http://localhost:11434/v1`, `http://localhost:1234/v1`, `http://localhost:8880/v1`), API keys are optional.
