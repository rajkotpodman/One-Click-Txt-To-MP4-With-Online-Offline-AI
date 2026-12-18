# 🎙️ OpenAudioDrama

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![CI](https://github.com/rajkotpodman/OpenAudioDrama/actions/workflows/ci.yml/badge.svg)](https://github.com/rajkotpodman/OpenAudioDrama/actions/workflows/ci.yml)
[![Release v1.0.2](https://img.shields.io/badge/Release-v1.0.2-10B981.svg)](https://github.com/rajkotpodman/OpenAudioDrama/releases/tag/v1.0.2)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Space-FFD21E.svg)](https://huggingface.co/spaces/jigsikaria/OpenAudioDrama-Studio)
[![Kaggle T4 Ready](https://img.shields.io/badge/Kaggle-T4%20Studio%20Ready-20BEFF.svg)](kaggle_worker/openaudiodrama_t4_worker.ipynb)

**OpenAudioDrama** is a production-grade, MIT-licensed, English-first (multilingual-ready) open-source **AudioDrama & Audiobook Studio**.

It solves the three biggest problems in open-source AI audiobooks:
1. **Flat, robotic narration** — parses scenes, speakers, and inline emotion tags (`[whisper]`, `[tense]`, `[sad]`, `[softly]`), and preserves abbreviations (`Dr. Vance`), timestamps (`11:45 PM`), and currency (`$50,000`).
2. **TTS word-skipping & hallucinations** — verifies every synthesized clip with a `faster-whisper` Auto-QC gate and automatically retries failing lines at adjusted speeds, keeping the lowest-WER take.
3. **Missing mood-matched, auto-ducked BGM** — generates scene-tailored background music and applies real FFmpeg **sidechain compression** + `-16 LUFS` broadcast mastering into **MP3** and **chaptered M4B** + **SRT** subtitles.

Runs **100% offline on an 8 GB RAM Windows/Linux CPU PC** (Draft Mode) and scales seamlessly to **Free Kaggle T4 GPUs** (Studio Mode with VoxCPM2 + ACE-Step 1.5).

---

## 🎧 Listen: Before vs. After (25s Showcase)

- **Before (Flat Voice Only):** [samples/audio/demo_before_voice.mp3](samples/audio/demo_before_voice.mp3)
- **After (Mastered AudioDrama + Auto-Ducked BGM):** [samples/audio/demo_after_audiodrama.mp3](samples/audio/demo_after_audiodrama.mp3)
- **Synced Subtitles (`.srt`):** [samples/audio/demo_story.srt](samples/audio/demo_story.srt)

---

## 🏗️ Architecture Pipeline

```mermaid
flowchart LR
    A[Raw Script .txt / .md] --> B[Script Director & Smart Chunker]
    B --> C[StoryManifest JSON]
    C --> D{TTS Engine}
    D -->|8 GB CPU| E[Kokoro-ONNX CPU]
    D -->|Kaggle T4| F[VoxCPM2 Voice Design]
    E --> G[Whisper Auto-QC Gate + Retry]
    F --> G
    G --> H[Pause Sculptor + SRT]
    H --> I{BGM Engine}
    I -->|8 GB CPU| J[Procedural Ambient]
    I -->|Kaggle T4| K[ACE-Step 1.5 + LoRA]
    J --> L[FFmpeg Sidechain Ducking + -16 LUFS]
    K --> L
    L --> M[MP3 + Chaptered M4B + SRT]
```

---

## ⚡ Feature Matrix: Local CPU Draft vs. Kaggle T4 Studio

| Capability | Local 8 GB CPU Draft | Kaggle T4 Studio GPU |
| :--- | :--- | :--- |
| **TTS Engine** | `kokoro-onnx` (24 kHz, multi-voice) | `VoxCPM2` Voice Design (`openbmb/VoxCPM2`, positional `text` + `{lang}_{speaker}` anchors) |
| **BGM Engine** | Hum-free Procedural 48 kHz (`sad`, `tense`, `warm`) | `ACE-Step 1.5` (optional LoRA) + safe procedural fallback |
| **Languages** | `en` (CPU) + `build_story_manifest` | **14 Languages:** `en`, `hi`, `gu`, `mr`, `ta`, `te`, `bn`, `es`, `fr`, `de`, `ja`, `ko`, `zh`, `ar` + ISO fallback |
| **Auto-QC Gate** | `faster-whisper` (`base.en` `int8`) + Auto-Retry | `faster-whisper` + Auto-Retry |
| **Mastering** | FFmpeg Sidechain Ducking + `-16 LUFS` | FFmpeg Sidechain Ducking + `-16 LUFS` |
| **Exports** | `.mp3`, Chaptered `.m4b`, `.srt` | `.mp3`, Chaptered `.m4b`, `.srt` |
| **Crash Recovery** | Atomic `StoryManifest` save + `[SKIP]` resume | Atomic `StoryManifest` save + `[SKIP]` resume |

---

## 🌍 Multi-Language AI Plugin & Verified Kaggle T4 Outputs (v1.0.2)

- **14 Built-in Language Plugins** ([openaudiodrama/plugins/language_plugin.py](openaudiodrama/plugins/language_plugin.py)): `en`, `hi`, `gu`, `mr`, `ta`, `te`, `bn`, `es`, `fr`, `de`, `ja`, `ko`, `zh`, `ar` (with RTL flag & safe ISO 639-1 fallback).
- **Language-Namespaced Speaker Anchors:** VoxCPM2 caches per-speaker voice anchors as `{language}_{speaker}` (e.g. `hi_elena.wav`, `gu_elena.wav`, `en_elena.wav`) and binds `text` positionally across `(*args, **kwargs)` wrappers.
- **Hum-Free Mood Music:** Procedural BGM synthesizes enveloped `sad` (slow minor chord/pluck), `tense` (suspense arpeggio + subtle low pulse), and `warm` (cinematic arpeggio) tracks without continuous sine hum.
- **Verified Kaggle T4 Multilingual Renders:** End-to-end Hindi (`hi`) and Gujarati (`gu`) studio renders verified on Kaggle T4 (`demo_story_hi.mp3`, `demo_story_gu.mp3`).

---

## 📊 Verified Local Benchmark (CPU-Only)

Measured end-to-end on [samples/demo_story.txt](samples/demo_story.txt) (2 scenes, 12 dialogue lines) on a CPU-only Windows PC (8 GB RAM, no GPU):
- **Lines Verified by Whisper Auto-QC:** `12 / 12` (`status=verified`)
- **Average WER:** `0.016` (`0.0` on 8/12 lines, `0.05`–`0.0833` on the remaining 4 lines)
- **Mastered Output:** `73.584s` stereo audio, `2` M4B chapters, `.mp3` (`1.77 MB`), `.m4b` (`1.21 MB`), `.srt` (`1.56 KB`)

---

## 🚀 Quick Start

### 1. Local 8 GB PC (CLI & Gradio Studio UI)
```bash
git clone https://github.com/rajkotpodman/OpenAudioDrama.git
cd OpenAudioDrama
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements-local.txt

# Run full pipeline via CLI:
python -m openaudiodrama.pipeline --script samples/demo_story.txt --work-dir workspace/demo_run --project-name demo_story

# Or launch the lightweight Gradio Studio WebUI:
python -m app.studio_ui
```

### 2. Official Kaggle T4 Batch Bridge (ToS-Compliant)
1. Build a self-contained Kaggle bundle from any `story_manifest.json`:
```bash
python -m kaggle_worker.bridge workspace/demo_manifest.json --out-dir workspace/kaggle_bundle --username YOUR_KAGGLE_USERNAME
```
2. Push via the official Kaggle CLI (or upload `openaudiodrama_t4_worker.ipynb` + `story_manifest.json` manually in Kaggle):
```bash
kaggle kernels push -p "workspace/kaggle_bundle"
```

### 3. Hugging Face Spaces Deployment
Generate a standalone deploy folder ready for `huggingface.co/spaces`:
```bash
python -m hf_space.prepare_space --out-dir workspace/hf_space_deploy
```

---

## 📜 License & Attribution

- **License:** [MIT License](LICENSE) — Copyright (c) 2026 Jignesh Kariya (`rajkotpodman`)
- **Upstream Open-Source Models & Libraries:**
  - [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) & Kokoro-82M
  - [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
  - [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (optional Kaggle T4 GPU plugin)
  - [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) (optional Kaggle T4 GPU BGM plugin)
  - [FFmpeg](https://ffmpeg.org/) via `imageio-ffmpeg`
