# Changelog

## v1.0.2 (2026-12-21)
- **Creator Dark Studio UI (`app/studio_ui.py`):** YouTube/Creator dark theme, Tab 1 One-Click Hindi `.txt -> MP4` workflow with Groq/Gemini key validation, optional Google Cloud / Azure TTS accordion, and Pro/Store quick actions.
- **Automated Hindi Text-to-MP4 Agent (`openaudiodrama/agent/`):** Locked `groq` (`openai/gpt-oss-120b` -> `llama-3.3-70b-versatile`), `hi-IN-SwaraNeural`, hum-free `-16 LUFS` BGM, and `1080x1920` white-to-yellow auto-scrolling karaoke MP4.
- **Cross-Platform Bootstrap Installers (`packaging/`):** Windows (`.ps1` + Inno Setup `.iss`), macOS (`.command` + `.dmg` builder), and Linux (`.sh` + `.AppImage` builder) + GitHub Actions release workflow.
- **Multi-Language AI Plugin & 3-Engine TTS Routing:** 14 languages, `google_cloud` -> `azure_speech` -> `edge_tts` fallback, and PyAV-free `faster-whisper` QC.

## v1.0.1 (2026-12-18)
- Backported Kaggle-verified VoxCPM2 speaker-anchor pairing and PyAV-free Whisper QC.

## v1.0.0 (2026-12-18)
- Initial release of OpenAudioDrama (Local 8 GB CPU Draft + Kaggle T4 Studio + HF Static Space).
