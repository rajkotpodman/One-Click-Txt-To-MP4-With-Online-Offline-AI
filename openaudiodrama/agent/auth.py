from __future__ import annotations

import argparse
import getpass
import json
import os
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

GOOGLE_AI_STUDIO_URL = "https://aistudio.google.com/apikey"
GROQ_KEYS_URL = "https://console.groq.com/keys"

DEFAULT_CREDENTIALS_PATH = Path.home() / ".openaudiodrama" / "credentials.json"


def load_saved_credentials(path: Path = DEFAULT_CREDENTIALS_PATH) -> Dict[str, str]:
    """Load saved provider keys from ~/.openaudiodrama/credentials.json (never inside repo)."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if v}
    except Exception:
        pass
    return {}


def save_credentials(
    updates: Dict[str, str],
    path: Path = DEFAULT_CREDENTIALS_PATH,
) -> Path:
    """Atomically merge and save provider credentials outside the git repository."""
    path.parent.mkdir(parents=True, exist_ok=True)
    current = load_saved_credentials(path)
    for key, val in updates.items():
        cleaned = val.strip()
        if cleaned:
            current[key] = cleaned
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def get_provider_key(
    env_var: str,
    cred_key: Optional[str] = None,
    path: Path = DEFAULT_CREDENTIALS_PATH,
) -> str:
    """Resolve a provider key from environment variable first, then local credentials.json."""
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val
    creds = load_saved_credentials(path)
    return creds.get(cred_key or env_var, "").strip()


def is_valid_gemini_key_format(api_key: str) -> bool:
    """Accept both new Google AI Studio 'AQ.' keys and classic 'AIza' keys."""
    cleaned = api_key.strip()
    return cleaned.startswith("AQ.") or cleaned.startswith("AIza")


def validate_gemini_key(api_key: str, model: str = "gemini-2.5-flash") -> Tuple[bool, str]:
    """Validate a Gemini API key (AQ. or AIza) via native x-goog-api-key header."""
    cleaned = api_key.strip()
    if not is_valid_gemini_key_format(cleaned):
        return False, "Gemini key must start with 'AQ.' or 'AIza'."

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = json.dumps(
        {"contents": [{"parts": [{"text": "Reply with OK."}]}]}
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "x-goog-api-key": cleaned,
            "Content-Type": "application/json",
            "User-Agent": "OpenAudioDrama/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status == 200:
                return True, f"Gemini key verified ({model})."
            return False, f"Unexpected HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        return False, str(exc)


def validate_groq_key(
    api_key: str, model: str = "llama-3.3-70b-versatile"
) -> Tuple[bool, str]:
    """Validate a Groq API key via OpenAI-compatible chat completions."""
    cleaned = api_key.strip()
    url = "https://api.groq.com/openai/v1/chat/completions"
    candidates = [model] if model != "llama-3.3-70b-versatile" else [model, "openai/gpt-oss-120b"]
    last_err = "Unknown error"
    for candidate_model in candidates:
        payload = json.dumps(
            {
                "model": candidate_model,
                "messages": [{"role": "user", "content": "OK"}],
                "max_tokens": 5,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {cleaned}",
                "Content-Type": "application/json",
                "User-Agent": "OpenAudioDrama/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                if resp.status == 200:
                    return True, f"Groq key verified ({candidate_model})."
                last_err = f"Unexpected HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}: {exc.reason}"
            if exc.code != 404:
                return False, last_err
        except Exception as exc:
            return False, str(exc)
    return False, last_err


def open_google_login() -> str:
    """Open Google AI Studio in the user's browser for Sign in with Google."""
    webbrowser.open(GOOGLE_AI_STUDIO_URL)
    return GOOGLE_AI_STUDIO_URL


def open_groq_login() -> str:
    """Open Groq Console in the user's browser for free API key creation."""
    webbrowser.open(GROQ_KEYS_URL)
    return GROQ_KEYS_URL


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Browser login & credential setup for Google Gemini and Groq."
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "groq", "both"],
        default="both",
        help="Which provider to sign in to (default: both)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open browser automatically",
    )
    args = parser.parse_args(argv)

    if args.provider in ("gemini", "both"):
        if not args.no_browser:
            open_google_login()
        print(f"\n[Google Gemini] Sign in with Google at: {GOOGLE_AI_STUDIO_URL}")
        g_key = getpass.getpass("Paste your Gemini key (AQ... or AIza..., or Enter to skip): ").strip()
        if g_key:
            ok, msg = validate_gemini_key(g_key)
            if ok:
                save_credentials({"GEMINI_API_KEY": g_key})
                print(f"[OK] {msg} Saved to {DEFAULT_CREDENTIALS_PATH}")
            else:
                print(f"[WARN] Gemini verification failed: {msg}")

    if args.provider in ("groq", "both"):
        if not args.no_browser:
            open_groq_login()
        print(f"\n[Groq] Sign in (free, no credit card) at: {GROQ_KEYS_URL}")
        q_key = getpass.getpass("Paste your Groq API key (gsk_..., or Enter to skip): ").strip()
        if q_key:
            ok, msg = validate_groq_key(q_key)
            if ok:
                save_credentials({"GROQ_API_KEY": q_key})
                print(f"[OK] {msg} Saved to {DEFAULT_CREDENTIALS_PATH}")
            else:
                print(f"[WARN] Groq verification failed: {msg}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
