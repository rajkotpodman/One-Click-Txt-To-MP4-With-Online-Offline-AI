# Architecture Overview

**Open Txt-to-Video Studio** is organized into clean, modular layers:

1. **Autopilot & LLM Script Expander (`openaudiodrama/agent/`)**
   - `script_expander.py`: Reads `.txt` scripts read-only, groups wrapped paragraphs, and rewrites/expands into natural spoken Hindi via **Groq** (`openai/gpt-oss-120b` -> `llama-3.3-70b-versatile`) or **Gemini** (`AIza...`).
   - `auth.py`: Stores credentials strictly outside the repo in `~/.openaudiodrama/credentials.json`.
   - `autopilot.py`: Orchestrates `expand -> manifest -> TTS -> BGM mix (-16 LUFS) -> 1080x1920 karaoke MP4 -> run_meta.json`.

2. **Schema & Script Director (`openaudiodrama/schema.py`, `openaudiodrama/director.py`)**
   - Pydantic v2 `StoryManifest`, `Scene`, and `DialogueLine` models with crash-safe atomic `save()`/`load()`.

3. **3-Engine TTS Layer (`openaudiodrama/tts/`)**
   - `edge_tts_engine.py`: Default free neural Hindi (`hi-IN-SwaraNeural` / `hi-IN-MadhurNeural`) with per-line caching and SSML rate/pitch prosody.
   - `google_cloud_engine.py` & `azure_speech_engine.py`: Optional cloud TTS backends with `expressive_engine.py` priority chain (`google_cloud` -> `azure_speech` -> `edge_tts`).
   - `kokoro_engine.py` & `voxcpm2_engine.py`: English CPU and 14-language Kaggle T4 GPU backends.

4. **QC, Audio Mastering & Video Renderer (`openaudiodrama/qc/`, `openaudiodrama/audio/`)**
   - `qc_gate.py`: PyAV-free `soundfile` + 16 kHz resampling into `faster-whisper` with auto-retry.
   - `bgm_engine.py`: Hum-free procedural mood music (`sad`, `tense`, `warm`) + optional `ACE-Step 1.5`.
   - `mixer_master.py`: FFmpeg `sidechaincompress` auto-ducking + `-16 LUFS` `loudnorm` -> MP3, chaptered M4B, and SRT.

5. **Creator Dark Studio UI (`app/studio_ui.py`) & Cross-Platform Installers (`packaging/`)**
   - Gradio WebUI with One-Click Hindi `.txt -> MP4` tab and native Windows/macOS/Linux bootstrap installers.
