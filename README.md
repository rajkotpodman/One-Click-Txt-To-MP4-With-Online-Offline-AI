# 🎙️ Open Txt-to-Video Studio (`open-txt-to-video-studio`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![CI](https://github.com/rajkotpodman/open-txt-to-video-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/rajkotpodman/open-txt-to-video-studio/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-Installers-10B981.svg)](https://github.com/rajkotpodman/open-txt-to-video-studio/releases)

**Open Txt-to-Video Studio** (powered by the **OpenAudioDrama** engine) is a production-grade, MIT-licensed desktop & CLI studio that turns any raw `.txt` script into:
1. **Humanized Spoken Hindi / Multilingual Podcast Audio** (`-16 LUFS` mastered MP3 + chaptered M4B)
2. **Hum-Free Mood-Matched Background Music** (`sad`, `tense`, `warm`) with FFmpeg sidechain auto-ducking
3. **1080×1920 30fps Vertical Karaoke Shorts / Reels MP4** (pure black background, `Nirmala UI` / `Noto Sans Devanagari` rendering, white-to-yellow word highlighting, rolling auto-scroll, and `.srt` subtitles)

---

## ✨ Key Features

- **Creator Dark Studio UI (`app/studio_ui.py`):** YouTube/Creator dark theme with **Tab 1 — One-Click Hindi `.txt -> MP4`** front and center, plus Script Director, A/B Listening, Kaggle T4 Bridge, and LLM Auth tabs.
- **LLM Script Expansion (Locked Defaults):**
  - Primary: **Groq** (`openai/gpt-oss-120b` with `llama-3.3-70b-versatile` fallback, 429 retry backoff).
  - Alternative: **Google Gemini** (`AIza...` key required; `AQ.` keys are rejected by the endpoint and skipped).
  - Source `.txt` files are strictly **read-only**; expanded scripts save to `workspace/<stem>_expanded_human_speech_hi.txt`.
- **3-Engine TTS Routing + Auto-Fallback:**
  - `edge_tts` (`hi-IN-SwaraNeural` default, free & offline-ready fallback)
  - Optional `google_cloud` (Chirp 3: HD / Neural2 `hi-IN`) & `azure_speech` (F0 Neural `hi-IN` with SSML prosody)
  - Plus `kokoro_cpu` (English offline) & `voxcpm2_gpu` (14-language Kaggle T4 studio)
- **Zero-Secret Guarantees:** API keys are read from environment variables or `~/.openaudiodrama/credentials.json` (outside the repository) and are **never** written to `run_meta.json` or committed to Git.

---

## 🚀 Quick Start (Hindi & English)

### Option A: One-Click OS Bootstrap Installers
Download the latest installer from [GitHub Releases](https://github.com/rajkotpodman/open-txt-to-video-studio/releases):
- **Windows:** `Open-Txt-To-Video-Studio-Setup-win64.exe` or `packaging/windows/install_open_txt_to_video_studio.ps1`
- **macOS:** `Open-Txt-To-Video-Studio-macos.dmg` or `packaging/macos/install_open_txt_to_video_studio.command`
- **Linux:** `Open-Txt-To-Video-Studio-linux-x86_64.AppImage` or `packaging/linux/install_open_txt_to_video_studio.sh`

### Option B: Run from Source
```bash
git clone https://github.com/rajkotpodman/open-txt-to-video-studio.git
cd open-txt-to-video-studio
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements-local.txt

# Launch Creator Dark Studio WebUI:
python -m app.studio_ui

# Or run the locked One-Click Hindi .txt -> MP4 CLI:
# Set GROQ_API_KEY="gsk_..." (or GEMINI_API_KEY="AIza...")
python -m openaudiodrama.agent path/to/your_hindi_script.txt
```

### API Key Rules
- **At least one LLM key** (`GROQ_API_KEY` starting with `gsk_...` or `GEMINI_API_KEY` starting with `AIza...`) is required in the Studio UI for LLM script expansion (`--provider none` is available in CLI for offline cleanup without an LLM).
- **TTS API keys** (`GOOGLE_TTS_API_KEY`, `AZURE_SPEECH_KEY` + `AZURE_SPEECH_REGION`) are **optional**—`edge_tts` (`hi-IN-SwaraNeural`) works out of the box without any TTS API key.

---

## 📚 Documentation

- [Architecture Overview](ARCHITECTURE.md)
- [Contributing Guide](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)
- [Changelog](CHANGELOG.md)

---

## 📜 License & Attribution

- **License:** [MIT License](LICENSE) — Copyright (c) 2026 Jignesh Kariya (`rajkotpodman`)
- **Upstream Open-Source Libraries & Services:** `edge-tts`, `kokoro-onnx`, `faster-whisper`, `VoxCPM2`, `ACE-Step 1.5`, `gradio`, `pydantic`, `imageio-ffmpeg` / `FFmpeg`.
