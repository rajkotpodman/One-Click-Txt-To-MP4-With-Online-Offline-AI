# 🎙️ Open Txt-to-Video Studio (`open-txt-to-video-studio`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![CI](https://github.com/rajkotpodman/open-txt-to-video-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/rajkotpodman/open-txt-to-video-studio/actions/workflows/ci.yml)
[![Release v1.0.3](https://img.shields.io/badge/Release-v1.0.3-10B981.svg)](https://github.com/rajkotpodman/open-txt-to-video-studio/releases/tag/v1.0.3)

Turn any plain `.txt` script into a `-16 LUFS` mastered Hindi/multilingual podcast with hum-free mood BGM and a `1080×1920` white-to-yellow auto-scrolling karaoke Shorts/Reels MP4—100% locally on your desktop.

---

## 🖥️ Studio Preview & Demo GIF

> **Maintainer Note:** Drop your Creator Dark Studio screenshot at `docs/assets/studio_ui_preview.png` or paste a `< 5 MB` GitHub CDN GIF link directly below (drag-and-drop any `.gif` into a GitHub Issue comment to get a permanent `https://github.com/user-attachments/assets/...` URL—see [docs/assets/README.md](docs/assets/README.md)).

```markdown
<!-- Replace with your GitHub CDN GIF or local screenshot once captured: -->
![Open Txt-to-Video Studio Demo](docs/assets/studio_ui_preview.png)
```

---

## 📦 v1.0.3 Standalone Installers (Bundled Python + FFmpeg + Gradio + `edge-tts`)

Download the standalone release bundle from **[Releases (v1.0.3)](https://github.com/rajkotpodman/open-txt-to-video-studio/releases/tag/v1.0.3)**:

| Platform | Installer Artifact | First-Run Notes |
| :--- | :--- | :--- |
| **Windows (x64)** | `Open-Txt-To-Video-Studio-Setup-win64.exe` | Unsigned OSS binary: if Windows SmartScreen appears, click **More info → Run anyway**. |
| **Linux (x86_64)** | `Open-Txt-To-Video-Studio-x86_64.AppImage` | Make executable: `chmod +x Open-Txt-To-Video-Studio-x86_64.AppImage && ./Open-Txt-To-Video-Studio-x86_64.AppImage` |
| **macOS (Apple Silicon / Intel)** | `Open-Txt-To-Video-Studio-macos.zip` | Unzip and Right-Click → **Open** (or `xattr -cr "Open Txt-to-Video Studio.app"` to clear Gatekeeper quarantine). |
| **Verification** | `SHA256SUMS.txt` | Verify integrity: `sha256sum -c SHA256SUMS.txt` (or `CertUtil -hashfile <file> SHA256` on Windows). |

---

## 💸 Why Zero-Billing Works

- **Free Neural TTS Default (`edge_tts`):** Uses `hi-IN-SwaraNeural` out of the box with zero cloud billing or credit card required.
- **Optional Cloud TTS (`google_cloud` / `azure_speech`):** Supply `GOOGLE_TTS_API_KEY` or `AZURE_SPEECH_KEY` + `AZURE_SPEECH_REGION` only if you want Chirp 3: HD / Azure SSML voices—otherwise it routes seamlessly to `edge_tts`.
- **Free-Tier LLM Expansion (`groq`):** Primary `groq` (`openai/gpt-oss-120b` → `llama-3.3-70b-versatile`) works on Groq's free tier (`console.groq.com/keys`, no credit card), with `--provider none` available for 100% offline rule-based cleanup.
- **Local-Only Privacy (`~/.openaudiodrama`):** API keys are stored only in `~/.openaudiodrama/credentials.json` (never inside the repo or `run_meta.json`), and source `.txt` scripts are strictly read-only.

---

## 🚀 Quick Start (From Source)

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

---

## 📚 Documentation & Community

- [Architecture Overview](ARCHITECTURE.md)
- [Contributing Guide](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)
- [Changelog](CHANGELOG.md)
- [Social Launch Drafts (EN / HI / GU)](docs/SOCIAL_LAUNCH_POSTS.md)

---

## 📜 License & Attribution

- **License:** [MIT License](LICENSE) — Copyright (c) 2026 Jignesh Kariya (`rajkotpodman`)
- **Upstream Open-Source Libraries:** `edge-tts`, `kokoro-onnx`, `faster-whisper`, `VoxCPM2`, `ACE-Step 1.5`, `gradio`, `pydantic`, `imageio-ffmpeg` / `FFmpeg`.
