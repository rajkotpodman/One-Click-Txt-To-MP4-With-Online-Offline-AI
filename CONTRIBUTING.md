# Contributing to One-Click Txt-to-MP4 With Online & Offline AI

1. Fork and clone the repository locally.
2. Create a Python 3.10+ virtual environment and install local dependencies (`pip install -r requirements-local.txt`).
3. Keep all secrets, API keys, `.env`, `credentials.json`, `ai_providers.json`, and `workspace/` media files out of commits.
4. Preserve the 3-engine TTS routing (`google_cloud_engine.py`, `azure_speech_engine.py`, `runner.py`) and ensure all tests pass before opening a PR:
   ```bash
   pytest -q
   python -m app.studio_ui --check-only
   ```
