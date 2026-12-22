# Security Policy

- **Local-Only Credentials:** User API keys and provider preferences are stored outside the repository under `~/.openaudiodrama/` (`credentials.json`, `ai_providers.json` non-secret defaults only) or passed in-memory via environment variables.
- **No Secret Logging:** `run_meta.json`, `*_topic_meta.json`, and UI status messages never write API keys or tokens.
- **SVG Sanitization:** All LLM-generated `<svg>` diagrams pass `sanitize_svg_code()` (stripping `<script>`, `<foreignObject>`, `on*` event attributes, and `javascript:` URIs) and `is_rich_svg()` before rendering.
- **Reporting:** Please open a private GitHub Security Advisory or contact the maintainer (`rajkotpodman`) rather than posting sensitive details in public issues.
