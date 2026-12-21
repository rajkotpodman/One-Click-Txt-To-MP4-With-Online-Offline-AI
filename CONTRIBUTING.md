# Contributing to Open Txt-to-Video Studio

We welcome bug reports, documentation improvements, and pull requests!

## Development Setup
1. Fork and clone the repository:
   ```bash
   git clone https://github.com/rajkotpodman/open-txt-to-video-studio.git
   cd open-txt-to-video-studio
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   pip install -r requirements-local.txt
   ```
3. Run the test suite (mocked, zero external API keys required):
   ```bash
   pytest -v
   python -m app.studio_ui --check-only
   ```

## Guidelines
- Keep unit tests fast and offline (mock external HTTP/API calls).
- Never commit API keys, `.env*` files, `credentials.json`, or large media binaries (`*.mp3`, `*.mp4`, `*.wav`).
- Preserve existing 3-engine TTS routing and crash-safe atomic manifest writes.
