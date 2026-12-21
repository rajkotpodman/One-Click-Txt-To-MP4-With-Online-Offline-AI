# Security Policy

## Credential Handling
- **Never commit secrets:** API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_TTS_API_KEY`, `AZURE_SPEECH_KEY`, `HF_TOKEN`) must never be committed to Git or saved inside `workspace/` or `run_meta.json`.
- **Local-only storage:** Saved keys from the Studio UI or `openaudiodrama.agent.auth` are stored strictly in `~/.openaudiodrama/credentials.json` outside the repository.
- **Read-only input scripts:** Source `.txt` scripts are never overwritten by the pipeline.

## Reporting a Vulnerability
If you discover a security issue, please open a private security advisory on GitHub or contact the maintainer (`rajkotpodman`) directly rather than posting secrets or exploits publicly.
