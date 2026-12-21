## Summary
Describe what this PR changes and why.

## Checklist
- [ ] Preserved existing 3-engine TTS routing (`google_cloud`, `azure_speech`, `edge_tts`) and locked `groq` + `edge_tts` defaults.
- [ ] Verified zero secrets, API keys, `credentials.json`, or large media files (`*.mp4`, `*.mp3`, `*.wav`) are included.
- [ ] Ran `python -m app.studio_ui --check-only` and `pytest -q` locally.
