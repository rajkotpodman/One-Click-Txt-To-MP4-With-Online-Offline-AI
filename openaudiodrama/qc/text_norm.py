from __future__ import annotations

import re

_ABBREVIATION_REPLACEMENTS = (
    (re.compile(r"\bdr\.", re.IGNORECASE), "doctor"),
    (re.compile(r"\bmr\.", re.IGNORECASE), "mister"),
    (re.compile(r"\bmrs\.", re.IGNORECASE), "missus"),
    (re.compile(r"\bst\.", re.IGNORECASE), "saint"),
    (re.compile(r"\bprof\.", re.IGNORECASE), "professor"),
)


def normalize_for_wer(text: str) -> str:
    """Normalize reference or ASR hypothesis text fairly for WER comparison."""
    normalized = text.strip().lower()
    if not normalized:
        return ""

    # Normalize common time suffixes and abbreviations
    normalized = re.sub(r"\bp\.m\.", "pm", normalized)
    normalized = re.sub(r"\ba\.m\.", "am", normalized)
    for pattern, replacement in _ABBREVIATION_REPLACEMENTS:
        normalized = pattern.sub(replacement, normalized)

    # Remove thousands commas inside numbers (e.g., 50,000 -> 50000)
    normalized = re.sub(r"(?<=\d),(?=\d)", "", normalized)

    # Replace time colons and dashes with spaces so 11:45 -> 11 45
    normalized = re.sub(r"[:\-\u2014\u2013/]", " ", normalized)

    # Keep alphanumeric characters, apostrophes inside words, and whitespace
    normalized = re.sub(r"[^\w\s']", " ", normalized)
    normalized = re.sub(r"(?<!\w)'|'(?!\w)", " ", normalized)

    return " ".join(normalized.split())
