from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import List, Optional

from openaudiodrama.agent.auth import get_provider_key, is_valid_gemini_key_format

_SYSTEM_PROMPT = (
    "You are an expert Hindi podcast scriptwriter. Rewrite and humanize the provided Hindi "
    "lines into natural, conversational, emotionally engaging spoken Hindi suitable for a "
    "single-host audio drama. Output ONLY clean Hindi sentences, one sentence per line, "
    "with no numbering, no bullet points, no markdown, and no English commentary."
)


def _call_gemini(prompt: str, api_key: str, model: str = "gemini-2.5-flash") -> str:
    """Call native Gemini generateContent endpoint using x-goog-api-key header (supports AQ. & AIza)."""
    cleaned_key = api_key.strip()
    if not is_valid_gemini_key_format(cleaned_key):
        raise ValueError("Gemini API key must start with 'AQ.' or 'AIza'.")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = json.dumps(
        {"contents": [{"parts": [{"text": f"{_SYSTEM_PROMPT}\n\n{prompt}"}]}]}
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "x-goog-api-key": cleaned_key,
            "Content-Type": "application/json",
            "User-Agent": "OpenAudioDrama/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()


def _call_groq(
    prompt: str, api_key: str, model: str = "openai/gpt-oss-120b"
) -> str:
    """Call Groq OpenAI-compatible chat completions API (gpt-oss-120b -> llama-3.3-70b-versatile)."""
    import urllib.error

    url = "https://api.groq.com/openai/v1/chat/completions"
    candidates = (
        [model]
        if model not in ("openai/gpt-oss-120b", "llama-3.3-70b-versatile")
        else ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    )
    last_exc: Optional[Exception] = None
    for candidate_model in candidates:
        payload = json.dumps(
            {
                "model": candidate_model,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.7,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "Content-Type": "application/json",
                "User-Agent": "OpenAudioDrama/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"]).strip()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code != 404:
                raise
    assert last_exc is not None
    raise last_exc


def _call_deepseek(prompt: str, api_key: str, model: str = "deepseek-flash") -> str:
    """Call DeepSeek OpenAI-compatible chat completions API."""
    url = "https://api.deepseek.com/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.7,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
            "User-Agent": "OpenAudioDrama/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"]).strip()


def _clean_lines(raw_text: str) -> List[str]:
    out: List[str] = []
    for ln in raw_text.splitlines():
        cleaned = ln.strip().lstrip("-*•0123456789. )").strip()
        if cleaned:
            out.append(cleaned)
    return out


def expand_hindi_script(
    input_path: Path,
    output_path: Optional[Path] = None,
    provider: str = "groq",
    model: Optional[str] = None,
    target_lines: Optional[int] = None,
    passes: int = 1,
    chunk_size: int = 45,
) -> Path:
    """Humanize and optionally expand a Hindi .txt script into <name>_expanded.txt."""
    import re
    import time

    input_path = Path(input_path)
    if output_path is None:
        output_path = input_path.with_name(f"{input_path.stem}_expanded.txt")
    else:
        output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    raw_text = input_path.read_text(encoding="utf-8")
    # Join short wrapped transcript paragraphs cleanly without modifying the source file
    paras = [
        " ".join(p.splitlines()).strip()
        for p in re.split(r"\r?\n\r?\n+", raw_text.strip())
        if p.strip()
    ]
    base_lines = _clean_lines("\n".join(paras)) if len(paras) > 1 else _clean_lines(raw_text)
    if not base_lines:
        raise ValueError(f"No non-empty lines found in {input_path}")

    norm_provider = provider.strip().lower()
    if norm_provider == "none":
        output_path.write_text("\n".join(base_lines) + "\n", encoding="utf-8")
        return output_path

    gemini_key = get_provider_key("GEMINI_API_KEY")
    groq_key = get_provider_key("GROQ_API_KEY")
    deepseek_key = get_provider_key("DEEPSEEK_API_KEY")

    def _rewrite_chunk(chunk_lines: List[str], expand_hint: bool) -> List[str]:
        instruction = (
            "Rewrite and expand this Hindi speech segment into natural, expressive, conversational "
            "spoken Hindi (preserve all facts, sharp cadence, and rhetorical pauses; one crisp "
            "sentence per line, no numbering or bullets):"
            if expand_hint
            else "Rewrite these Hindi lines into natural, expressive spoken Hindi (one crisp sentence per line, no numbering or bullets):"
        )
        prompt = f"{instruction}\n\n" + " ".join(chunk_lines)

        if norm_provider == "auto":
            # Locked default: use Groq; skip Gemini unless an AIza key is explicitly present
            providers_to_try: List[str] = ["groq"]
            if gemini_key.startswith("AIza"):
                providers_to_try.append("gemini")
        else:
            providers_to_try = [norm_provider]

        last_err: Optional[Exception] = None
        for prov in providers_to_try:
            for attempt in range(3):
                try:
                    if prov == "gemini":
                        if not gemini_key or not gemini_key.startswith("AIza"):
                            raise RuntimeError("Valid AIza GEMINI_API_KEY required for Gemini")
                        raw = _call_gemini(
                            prompt, gemini_key, model=model or "gemini-2.5-flash"
                        )
                        lines = _clean_lines(raw)
                        if lines:
                            return lines
                    elif prov == "groq":
                        if not groq_key:
                            raise RuntimeError("GROQ_API_KEY not set")
                        raw = _call_groq(
                            prompt, groq_key, model=model or "openai/gpt-oss-120b"
                        )
                        lines = _clean_lines(raw)
                        if lines:
                            return lines
                    elif prov == "deepseek":
                        if not deepseek_key:
                            raise RuntimeError("DEEPSEEK_API_KEY not set")
                        raw = _call_deepseek(
                            prompt, deepseek_key, model=model or "deepseek-flash"
                        )
                        lines = _clean_lines(raw)
                        if lines:
                            return lines
                    else:
                        raise ValueError(f"Unsupported provider: {prov!r}")
                except Exception as exc:
                    last_err = exc
                    if "429" in str(exc) and attempt < 2:
                        time.sleep(6 * (attempt + 1))
                        continue
                    break

        if norm_provider == "auto":
            print(f"[EXPANDER] LLM unavailable ({last_err}); using cleaned local lines.")
            return chunk_lines
        raise RuntimeError(f"Script expansion failed for provider={norm_provider}: {last_err}")

    current_lines = list(base_lines)
    total_passes = max(1, int(passes))
    for _ in range(total_passes):
        next_lines: List[str] = []
        need_expand = target_lines is not None and len(current_lines) < target_lines
        for i in range(0, len(current_lines), max(1, int(chunk_size))):
            chunk = current_lines[i : i + max(1, int(chunk_size))]
            next_lines.extend(_rewrite_chunk(chunk, expand_hint=need_expand))
        current_lines = next_lines
        if target_lines is not None and len(current_lines) >= target_lines:
            break

    if target_lines is not None and len(current_lines) > target_lines:
        current_lines = current_lines[:target_lines]

    output_path.write_text("\n".join(current_lines) + "\n", encoding="utf-8")
    return output_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Expand and humanize a Hindi .txt script via Gemini, Groq, or DeepSeek."
    )
    parser.add_argument("input_path", type=Path, help="Input Hindi .txt file")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output .txt path")
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "groq", "deepseek", "none"],
        default="auto",
    )
    parser.add_argument("--model", default=None, help="Optional LLM model override")
    parser.add_argument("--target-lines", type=int, default=None)
    parser.add_argument("--passes", type=int, default=1)
    args = parser.parse_args(argv)

    out = expand_hindi_script(
        input_path=args.input_path,
        output_path=args.output,
        provider=args.provider,
        model=args.model,
        target_lines=args.target_lines,
        passes=args.passes,
    )
    print(f"[EXPANDER] Saved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
