---
title: OpenAudioDrama Studio
emoji: 🎙️
colorFrom: indigo
colorTo: slate
sdk: gradio
app_file: app.py
license: mit
short_description: Scene-aware Emotion TTS, Whisper Auto-QC, and Sidechain-Ducked BGM
---

# OpenAudioDrama Studio (Live CPU Demo)

A lightweight CPU-friendly live demo of **OpenAudioDrama** featuring:
- Script Director with scene & inline emotion parsing
- Offline `kokoro-onnx` CPU multi-character voice synthesis
- Optional `faster-whisper` Auto-QC WER verification
- Procedural ambient BGM + FFmpeg sidechain auto-ducking & `-16 LUFS` mastering
