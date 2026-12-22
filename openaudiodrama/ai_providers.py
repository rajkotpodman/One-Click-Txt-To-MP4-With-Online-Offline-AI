from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

ProviderRole = Literal["text_llm", "svg_ai", "tts_ai"]

DEFAULT_PROVIDERS_PATH = Path.home() / ".openaudiodrama" / "ai_providers.json"

PROVIDER_PRESETS: Dict[str, Dict[str, str]] = {
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "openai/gpt-oss-120b",
        "kind": "online",
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "kind": "online",
    },
    "Gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-2.5-flash",
        "kind": "online",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "openai/gpt-4o-mini",
        "kind": "online",
    },
    "DeepSeek": {
        "base_url": "https://api.deepseek.com",
        "default_model": "deepseek-chat",
        "kind": "online",
    },
    "Recraft": {
        "base_url": "https://external.api.recraft.ai/v1",
        "default_model": "recraftv3",
        "kind": "online",
    },
    "Ollama (Local)": {
        "base_url": "http://localhost:11434/v1",
        "default_model": "llama3.1:8b",
        "kind": "offline",
    },
    "LM Studio (Local)": {
        "base_url": "http://localhost:1234/v1",
        "default_model": "local-model",
        "kind": "offline",
    },
    "LocalAI (Local)": {
        "base_url": "http://localhost:8080/v1",
        "default_model": "gpt-4",
        "kind": "offline",
    },
    "vLLM (Local)": {
        "base_url": "http://localhost:8000/v1",
        "default_model": "default",
        "kind": "offline",
    },
    "Kokoro-FastAPI (Local TTS)": {
        "base_url": "http://localhost:8880/v1",
        "default_model": "kokoro",
        "kind": "offline",
    },
    "Custom AI (Any URL + API)": {
        "base_url": "",
        "default_model": "",
        "kind": "custom",
    },
}


@dataclass
class AIProviderConfig:
    """Configuration for a Text, SVG, or TTS AI provider (secrets kept in-memory only)."""

    role: ProviderRole
    provider_mode: str = "Groq"
    base_url: str = "https://api.groq.com/openai/v1"
    api_key: str = ""
    model: str = "openai/gpt-oss-120b"
    voice: str = ""

    def to_non_secret_dict(self) -> Dict[str, str]:
        return {
            "role": self.role,
            "provider_mode": self.provider_mode,
            "base_url": self.base_url,
            "model": self.model,
            "voice": self.voice,
        }


def resolve_preset_base_url(provider_mode: str, custom_url: str = "") -> str:
    """Resolve base_url from a preset name or fall back to custom_url."""
    cleaned_custom = (custom_url or "").strip().rstrip("/")
    if cleaned_custom:
        return cleaned_custom
    preset = PROVIDER_PRESETS.get(provider_mode, {})
    return preset.get("base_url", "").rstrip("/")


def fetch_available_models(
    base_url: str,
    api_key: str = "",
    timeout: float = 10.0,
) -> Tuple[List[str], str]:
    """Query OpenAI-compatible GET <base_url>/models and return (model_ids, status_msg)."""
    cleaned_url = (base_url or "").strip().rstrip("/")
    if not cleaned_url:
        return [], "Base URL is empty. Enter a valid URL (e.g. http://localhost:11434/v1)."

    models_url = f"{cleaned_url}/models"
    headers: Dict[str, str] = {
        "Accept": "application/json",
        "User-Agent": "OpenAudioDrama/1.0",
    }
    if (api_key or "").strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    req = urllib.request.Request(models_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
        payload = json.loads(raw)
        ids: List[str] = []
        if isinstance(payload, dict):
            for entry in payload.get("data", []) or []:
                if isinstance(entry, dict) and entry.get("id"):
                    ids.append(str(entry["id"]))
            if not ids:
                for entry in payload.get("models", []) or []:
                    if isinstance(entry, dict) and (entry.get("name") or entry.get("id")):
                        ids.append(str(entry.get("name") or entry.get("id")))
        if not ids:
            return [], f"Connected to {models_url}, but no model IDs were returned."
        return sorted(set(ids)), f"Fetched {len(set(ids))} model(s) from {cleaned_url}."
    except urllib.error.HTTPError as exc:
        return [], f"HTTP {exc.code}: {exc.reason} ({models_url})"
    except Exception as exc:
        return [], f"Could not reach {models_url}: {exc}"


def call_openai_compatible_chat(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 8192,
    json_mode: bool = True,
    timeout: float = 90.0,
) -> str:
    """Call an OpenAI-compatible POST <base_url>/chat/completions endpoint."""
    cleaned_url = (base_url or "").strip().rstrip("/")
    if not cleaned_url:
        raise ValueError("base_url cannot be empty for OpenAI-compatible chat call.")
    endpoint = f"{cleaned_url}/chat/completions"

    body: Dict[str, Any] = {
        "model": model.strip(),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    headers: Dict[str, str] = {
        "Content-Type": "application/json",
        "User-Agent": "OpenAudioDrama/1.0",
    }
    if (api_key or "").strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"]).strip()


def save_provider_defaults(
    configs: Dict[str, AIProviderConfig],
    path: Path = DEFAULT_PROVIDERS_PATH,
) -> Path:
    """Atomically save non-secret AI provider defaults outside the git repository."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {role: cfg.to_non_secret_dict() for role, cfg in configs.items()}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_provider_defaults(path: Path = DEFAULT_PROVIDERS_PATH) -> Dict[str, AIProviderConfig]:
    """Load saved non-secret AI provider defaults from disk."""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        out: Dict[str, AIProviderConfig] = {}
        if isinstance(raw, dict):
            for role, vals in raw.items():
                if isinstance(vals, dict):
                    out[role] = AIProviderConfig(
                        role=vals.get("role", role),  # type: ignore[arg-type]
                        provider_mode=str(vals.get("provider_mode", "Groq")),
                        base_url=str(vals.get("base_url", "")),
                        api_key="",
                        model=str(vals.get("model", "")),
                        voice=str(vals.get("voice", "")),
                    )
        return out
    except Exception:
        return {}
