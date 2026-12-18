from __future__ import annotations

import re

_ABBREVIATION_REPLACEMENTS = (
    (re.compile(r"\bdr\.", re.IGNORECASE), "doctor"),
    (re.compile(r"\bmr\.", re.IGNORECASE), "mister"),
    (re.compile(r"\bmrs\.", re.IGNORECASE), "missus"),
    (re.compile(r"\bst\.", re.IGNORECASE), "saint"),
    (re.compile(r"\bprof\.", re.IGNORECASE), "professor"),
)

_CONTRACTION_REPLACEMENTS = (
    (re.compile(r"\bdon't\b", re.IGNORECASE), "do not"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bcan't\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bit's\b", re.IGNORECASE), "it is"),
    (re.compile(r"\bthat's\b", re.IGNORECASE), "that is"),
    (re.compile(r"\bi'm\b", re.IGNORECASE), "i am"),
    (re.compile(r"\byou're\b", re.IGNORECASE), "you are"),
    (re.compile(r"\bwe're\b", re.IGNORECASE), "we are"),
    (re.compile(r"\bthey're\b", re.IGNORECASE), "they are"),
    (re.compile(r"\bisn't\b", re.IGNORECASE), "is not"),
    (re.compile(r"\baren't\b", re.IGNORECASE), "are not"),
    (re.compile(r"\bwasn't\b", re.IGNORECASE), "was not"),
    (re.compile(r"\bweren't\b", re.IGNORECASE), "were not"),
    (re.compile(r"\bdidn't\b", re.IGNORECASE), "did not"),
    (re.compile(r"\bdoesn't\b", re.IGNORECASE), "does not"),
)

_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_NUMBER_SCALES = {
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
}


def _replace_spoken_numbers(text: str) -> str:
    """Convert contiguous English number words (e.g. 'fifty thousand') to digits."""
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] in _NUMBER_WORDS:
            total = 0
            current = 0
            j = i
            while j < len(tokens):
                tok = tokens[j]
                if tok in _NUMBER_WORDS:
                    current += _NUMBER_WORDS[tok]
                elif tok in _NUMBER_SCALES:
                    scale = _NUMBER_SCALES[tok]
                    if scale == 100:
                        current = (current or 1) * scale
                    else:
                        total += (current or 1) * scale
                        current = 0
                else:
                    break
                j += 1
            out.append(str(total + current))
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def normalize_for_wer(text: str) -> str:
    """Normalize reference or ASR hypothesis text fairly for WER comparison."""
    normalized = text.strip().lower()
    if not normalized:
        return ""

    # Normalize time suffixes and abbreviations
    normalized = re.sub(r"\bp\.m\.", "pm", normalized)
    normalized = re.sub(r"\ba\.m\.", "am", normalized)
    for pattern, replacement in _ABBREVIATION_REPLACEMENTS:
        normalized = pattern.sub(replacement, normalized)

    # Expand common contractions
    for pattern, replacement in _CONTRACTION_REPLACEMENTS:
        normalized = pattern.sub(replacement, normalized)

    # Remove thousands commas inside numbers (e.g., 50,000 -> 50000)
    normalized = re.sub(r"(?<=\d),(?=\d)", "", normalized)

    # Normalize currency like $50000 -> 50000 dollars
    normalized = re.sub(r"\$\s*(\d+(?:\.\d+)?)", r"\1 dollars", normalized)

    # Normalize decimal/time dots and colons between digits (11.45 / 11:45 -> 11 45)
    normalized = re.sub(r"(?<=\d)[.:](?=\d)", " ", normalized)

    # Replace em-dashes, en-dashes, hyphens, colons, and slashes with spaces
    normalized = re.sub(r"[:\-\u2014\u2013/]", " ", normalized)

    # Keep alphanumeric characters, apostrophes inside words, and whitespace
    normalized = re.sub(r"[^\w\s']", " ", normalized)
    normalized = re.sub(r"(?<!\w)'|'(?!\w)", " ", normalized)
    normalized = " ".join(normalized.split())

    # Convert spoken number phrases (e.g., 'fifty thousand' -> '50000')
    normalized = _replace_spoken_numbers(normalized)
    return " ".join(normalized.split())
