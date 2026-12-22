# One-Click Txt-to-MP4 With Online & Offline AI

[![CI](https://github.com/rajkotpodman/One-Click-Txt-To-MP4-With-Online-Offline-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/rajkotpodman/One-Click-Txt-To-MP4-With-Online-Offline-AI/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/rajkotpodman/One-Click-Txt-To-MP4-With-Online-Offline-AI)](https://github.com/rajkotpodman/One-Click-Txt-To-MP4-With-Online-Offline-AI/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)

Turn any `.txt` script (Hindi, English, or multilingual) into a **1080x1920 30fps vertical video** with uniform neural narration, `-16 LUFS` single-bed background music, Dark-Studio Line-Art SVG infographic cards, 5-second beat pacing, and locked top single-line captions—using **any online or local AI provider**.

---

## Live Playable Output Example (1080x1920 · 30s Preview)

<video src="https://github.com/rajkotpodman/One-Click-Txt-To-MP4-With-Online-Offline-AI/releases/download/v1.0.0/jig2_topic_preview_30s.mp4" controls width="360"></video>

https://github.com/rajkotpodman/One-Click-Txt-To-MP4-With-Online-Offline-AI/releases/download/v1.0.0/jig2_topic_preview_30s.mp4

> *Generated from a raw Hindi `.txt` script: uniform `hi-IN-SwaraNeural` narration + `-16 LUFS` single BGM bed + Dark-Studio Line-Art SVG + 5-second beat pacing + locked top single-line captions (`MarginV=85`).*

---

## Core Architecture

1. **Universal AI Providers (`openaudiodrama/ai_providers.py`):**
   - Plug in **Online** (`Groq`, `OpenAI`, `Gemini`, `OpenRouter`, `DeepSeek`, `Recraft`), **Local/Offline** (`Ollama`, `LM Studio`, `LocalAI`, `vLLM`, `Kokoro-FastAPI`), or **Custom AI (Any URL + API)** with dynamic `GET <base_url>/models` discovery.
   - Configure **Text / Script AI**, **SVG / Visual AI**, and **TTS Voice AI** independently in the Gradio Studio UI.
2. **TTS & `-16 LUFS` Audio Mastering (`openaudiodrama/tts/`, `openaudiodrama/audio/`):**
   - Preserves `edge_tts` (`hi-IN-SwaraNeural`), `Google Cloud TTS`, `Azure Speech`, plus `CustomOpenAITTSEngine` (`POST <base_url>/audio/speech`).
   - Uniform `1.0x` prosody, constant `44100 Hz` stereo output, and a single seamless BGM bed ducked via FFmpeg `sidechaincompress` + `loudnorm` (`-16 LUFS`).
3. **Dark-Studio Line-Art SVG Director (`openaudiodrama/video/`):**
   - `scene_planner.py`: Segments script + SRT cues into 8–12 contiguous scenes, requests topic-specific `<svg viewBox="0 0 900 780">` diagrams, sanitizes with `sanitize_svg_code()`, and enforces `is_rich_svg()` (rejecting box-only placeholders in favor of topic-neutral abstract fallbacks).
   - `card_templates.py` & `card_renderer.py`: Renders `1080x1920` Dark-Studio PNG cards via Playwright / Edge-Chrome headless CLI / Pillow fallback with content-hash caching.
   - `topic_video_composer.py`: Applies subtle 5-second beat-paced Ken Burns motion (`fps=30`, `settb=AVTB`), clamped `xfade`, and locked top single-line ASS captions (`Alignment: 8`, `MarginV: 85`, uniform `Fontsize: 70`).

---

## Quick Start (Local 8 GB RAM CPU)

```powershell
git clone https://github.com/rajkotpodman/One-Click-Txt-To-MP4-With-Online-Offline-AI.git
cd One-Click-Txt-To-MP4-With-Online-Offline-AI

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe -m app.studio_ui
```

Open **`http://127.0.0.1:7860`** in your browser:
1. Upload, paste, or select a `.txt` script in **1. One-Click Hindi .txt -> MP4**.
2. Open **AI Providers & Custom API Settings** (optional) to pick Groq, Ollama (`http://localhost:11434/v1`), OpenRouter, Kokoro-FastAPI (`http://localhost:8880/v1`), or any custom URL and click **Fetch Models**.
3. Keep **Burn Top Captions (`--burn-captions`)** enabled, choose **30s Fast Topic Preview Only** or full render, and click **Run One-Click Hindi .txt -> MP4**.

### CLI Pipeline Example

```powershell
.\.venv\Scripts\python.exe -m openaudiodrama.video.scene_planner --stem demo
.\.venv\Scripts\python.exe -m openaudiodrama.video.card_renderer --plan workspace/demo_scene_plan.json --force
.\.venv\Scripts\python.exe -m openaudiodrama.video.topic_video_composer --stem demo --duration 30 --burn-captions --force
```

---

## Standalone Cross-OS Releases (`v1.0.0`)

| OS | Artifact | Notes |
| :--- | :--- | :--- |
| **Windows (x64)** | `Open-Txt-To-Video-Studio-Setup-win64.exe` | Bundled Python, Gradio, `edge-tts`, static FFmpeg |
| **macOS** | `Open-Txt-To-Video-Studio-macos.zip` | `.app` bundle with bundled FFmpeg |
| **Linux (x64)** | `Open-Txt-To-Video-Studio-x86_64.AppImage` | Standalone AppImage (`chmod +x` before running) |
| **Checksums** | `SHA256SUMS.txt` | Verify download integrity |

---

## Documentation
- [AI Providers Guide](docs/AI_PROVIDERS.md)
- [Dark-Studio SVG Director Guide](docs/SVG_DIRECTOR.md)
- [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md)

## License
MIT License — Copyright (c) 2026 Jignesh Kariya (`rajkotpodman`).
