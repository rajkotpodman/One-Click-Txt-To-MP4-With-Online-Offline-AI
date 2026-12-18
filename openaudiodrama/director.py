from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openaudiodrama.schema import DialogueLine, Scene, StoryManifest

_ABBREVIATIONS = (
    "Mr.",
    "Mrs.",
    "Ms.",
    "Dr.",
    "Prof.",
    "St.",
    "vs.",
    "e.g.",
    "i.e.",
)

_DOT_SENTINEL = "\u0000"

EMOTION_VOICE_DESIGN: Dict[str, str] = {
    "neutral": "clear, natural storytelling voice with balanced pacing",
    "softly": "gentle, warm, low-volume voice with intimate closeness",
    "whisper": "hushed, breathy whisper with close-mic intimacy",
    "tense": "tight, controlled voice with urgent, suspenseful energy",
    "sad": "somber, heavy-hearted voice with slower, fragile cadence",
    "cheerful": "bright, warm, upbeat voice with lively inflection",
    "angry": "sharp, forceful voice with firm, intense projection",
    "dramatic": "resonant, theatrical voice with rich dynamic contrast",
}

_MELANCHOLIC_KEYWORDS = (
    "rain",
    "grief",
    "tears",
    "midnight",
    "sorrow",
    "weeping",
    "lonely",
    "funeral",
    "mourn",
)
_TENSE_KEYWORDS = (
    "footsteps",
    "shadow",
    "locked",
    "danger",
    "vault",
    "gun",
    "knife",
    "blood",
    "alarm",
    "darkness",
    "whispered",
    "cold",
)

_CHAPTER_RE = re.compile(
    r"^(?:#\s*)?chapter\s+(\d+)?(?:\s*[:\-–—]\s*(.+))?$",
    re.IGNORECASE,
)
_SPEAKER_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9.\s'_-]{0,30}):\s*(.*)$"
)
_EMOTION_TAG_RE = re.compile(r"\[([a-zA-Z][a-zA-Z_-]*)\]")


def _protect_non_breaking_periods(text: str) -> str:
    """Replace periods in ellipses, decimals, and abbreviations with a sentinel."""
    protected = text.replace("...", _DOT_SENTINEL * 3)
    protected = re.sub(r"(?<=\d)\.(?=\d)", _DOT_SENTINEL, protected)

    for abbr in _ABBREVIATIONS:
        escaped = re.escape(abbr)
        pattern = re.compile(rf"(?i)(?<!\w){escaped}")
        protected = pattern.sub(
            lambda m: m.group(0).replace(".", _DOT_SENTINEL),
            protected,
        )
    return protected


def _restore_periods(text: str) -> str:
    return text.replace(_DOT_SENTINEL, ".")


def split_sentences(paragraph: str) -> List[str]:
    """Split a paragraph into sentences without breaking on abbreviations, decimals, or ellipses."""
    cleaned = " ".join(paragraph.strip().split())
    if not cleaned:
        return []

    protected = _protect_non_breaking_periods(cleaned)
    parts = re.split(r'(?<=[.!?])(?:["\'\u201d\u2019)?]*)\s+', protected)
    sentences = [_restore_periods(part).strip() for part in parts if part.strip()]
    return sentences


def _split_on_delimiters(text: str, pattern: str) -> List[str]:
    """Split text on a delimiter regex while keeping the delimiter attached to the left segment."""
    pieces = re.split(f"({pattern})", text)
    if len(pieces) == 1:
        return [text.strip()]

    clauses: List[str] = []
    idx = 0
    while idx < len(pieces):
        segment = pieces[idx]
        delim = pieces[idx + 1] if idx + 1 < len(pieces) else ""
        combined = f"{segment}{delim}".strip()
        if combined:
            clauses.append(combined)
        idx += 2
    return clauses


def _chunk_by_words(text: str, max_words: int) -> List[str]:
    words = text.split()
    return [
        " ".join(words[i : i + max_words])
        for i in range(0, len(words), max_words)
    ]


def _merge_clauses_within_limit(clauses: List[str], max_words: int) -> List[str]:
    merged: List[str] = []
    current = ""
    for clause in clauses:
        if not current:
            current = clause
        elif len(current.split()) + len(clause.split()) <= max_words:
            current = f"{current} {clause}"
        else:
            merged.append(current)
            current = clause
    if current:
        merged.append(current)
    return merged


def split_long_sentence(sentence: str, max_words: int = 26) -> List[str]:
    """Split a sentence exceeding max_words cleanly on ;, —, --, or ,."""
    if len(sentence.split()) <= max_words:
        return [sentence]

    # Primary split on stronger clause boundaries: ;, em-dash, double-hyphen
    primary_clauses = _split_on_delimiters(sentence, r"(?:;|—|--)\s*")
    refined: List[str] = []
    for clause in primary_clauses:
        if len(clause.split()) <= max_words:
            refined.append(clause)
        else:
            # Secondary split on comma followed by whitespace (preserves $50,000)
            comma_clauses = _split_on_delimiters(clause, r",\s+")
            for sub in comma_clauses:
                if len(sub.split()) <= max_words:
                    refined.append(sub)
                else:
                    refined.extend(_chunk_by_words(sub, max_words))

    return _merge_clauses_within_limit(refined, max_words)


def _compute_pause_ms(text: str, is_paragraph_end: bool) -> int:
    stripped = text.rstrip(" \"'\u201d\u2019)")
    if stripped.endswith("..."):
        base = 750
    elif stripped.endswith("?"):
        base = 550
    elif stripped.endswith("!"):
        base = 500
    elif stripped.endswith("."):
        base = 450
    else:
        base = 300

    return base + (450 if is_paragraph_end else 0)


def _extract_speaker_and_emotion(raw_line: str) -> Tuple[str, str, str]:
    """Extract (speaker, emotion, clean_text) from a script line."""
    speaker = "narrator"
    working = raw_line.strip()

    match = _SPEAKER_RE.match(working)
    if match:
        candidate = match.group(1).strip()
        rest = match.group(2).strip()
        # Allow up to 3 words in a speaker name (e.g., "DR. VANCE"), ignore URLs
        if (
            candidate.lower() not in {"http", "https"}
            and len(candidate.split()) <= 3
            and rest
        ):
            speaker = candidate.lower()
            working = rest

    emotions = _EMOTION_TAG_RE.findall(working)
    emotion = emotions[-1].lower() if emotions else "neutral"
    clean_text = _EMOTION_TAG_RE.sub("", working)
    clean_text = " ".join(clean_text.split())
    return speaker, emotion, clean_text


def _assign_bgm_mood(scene_title: str, lines: List[DialogueLine]) -> str:
    corpus = f"{scene_title} " + " ".join(line.text for line in lines)
    lowered = corpus.lower()

    melancholic_hits = sum(1 for kw in _MELANCHOLIC_KEYWORDS if kw in lowered)
    tense_hits = sum(1 for kw in _TENSE_KEYWORDS if kw in lowered)

    if melancholic_hits == 0 and tense_hits == 0:
        return "warm subtle cinematic ambient"
    if tense_hits > melancholic_hits:
        return "tense dark ambient strings"
    if melancholic_hits >= tense_hits:
        return "melancholic slow piano"
    return "warm subtle cinematic ambient"


def _voice_design_for_emotion(emotion: str) -> str:
    return EMOTION_VOICE_DESIGN.get(
        emotion,
        f"{emotion}, expressive storytelling voice",
    )


def parse_script_to_manifest(
    raw_text: str,
    project_name: str = "demo",
    language: str = "en",
    max_words: int = 26,
) -> StoryManifest:
    """Convert a raw .txt or .md story script into a validated StoryManifest."""
    scenes: List[Scene] = []
    current_chapter = 1
    current_title = "Scene 1"
    current_lines: List[DialogueLine] = []
    line_counter = 0

    def flush_scene() -> None:
        nonlocal current_lines
        if not current_lines:
            return
        scene_idx = len(scenes) + 1
        scenes.append(
            Scene(
                scene_id=f"scene_{scene_idx:03d}",
                chapter=current_chapter,
                title=current_title,
                bgm_mood=_assign_bgm_mood(current_title, current_lines),
                lines=current_lines,
            )
        )
        current_lines = []

    raw_lines = raw_text.splitlines()
    idx = 0
    while idx < len(raw_lines):
        stripped = raw_lines[idx].strip()

        if not stripped:
            idx += 1
            continue

        # Scene break
        if stripped == "---" or stripped.upper() == "[SCENE]":
            flush_scene()
            current_title = f"Scene {len(scenes) + 1}"
            idx += 1
            continue

        # Chapter heading
        chap_match = _CHAPTER_RE.match(stripped)
        if chap_match:
            flush_scene()
            if chap_match.group(1):
                current_chapter = int(chap_match.group(1))
            else:
                current_chapter += 1 if scenes else 0
            heading_title = (chap_match.group(2) or "").strip()
            current_title = heading_title or f"Chapter {current_chapter}"
            idx += 1
            continue

        # Group consecutive non-blank, non-structural lines as a paragraph
        # unless a line starts with a speaker prefix, has an emotion tag,
        # or follows a speaker-prefixed line.
        paragraph_parts = [stripped]
        has_speaker_prefix = bool(_SPEAKER_RE.match(stripped))
        idx += 1
        while idx < len(raw_lines):
            next_stripped = raw_lines[idx].strip()
            if (
                not next_stripped
                or next_stripped == "---"
                or next_stripped.upper() == "[SCENE]"
                or _CHAPTER_RE.match(next_stripped)
                or _SPEAKER_RE.match(next_stripped)
                or _EMOTION_TAG_RE.search(next_stripped)
                or has_speaker_prefix
            ):
                break
            paragraph_parts.append(next_stripped)
            idx += 1

        paragraph_text = " ".join(paragraph_parts)
        speaker, emotion, clean_text = _extract_speaker_and_emotion(paragraph_text)
        if not clean_text:
            continue

        sentences = split_sentences(clean_text)
        chunks: List[str] = []
        for sentence in sentences:
            chunks.extend(split_long_sentence(sentence, max_words=max_words))

        voice_design = _voice_design_for_emotion(emotion)
        for chunk_idx, chunk in enumerate(chunks):
            line_counter += 1
            is_para_end = chunk_idx == len(chunks) - 1
            current_lines.append(
                DialogueLine(
                    id=f"line_{line_counter:03d}",
                    speaker=speaker,
                    emotion=emotion,
                    voice_design=voice_design,
                    text=chunk,
                    pause_after_ms=_compute_pause_ms(chunk, is_para_end),
                )
            )

    flush_scene()

    return StoryManifest(
        project_name=project_name,
        language=language,
        scenes=scenes,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a raw .txt or .md story script into an OpenAudioDrama StoryManifest JSON."
    )
    parser.add_argument("input_path", type=Path, help="Path to input .txt or .md script")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path to output manifest JSON",
    )
    parser.add_argument(
        "--project-name",
        default="demo",
        help="Project name for the manifest (default: demo)",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language code (default: en)",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=26,
        help="Maximum words per DialogueLine chunk (default: 26)",
    )
    args = parser.parse_args(argv)

    raw_text = args.input_path.read_text(encoding="utf-8")
    manifest = parse_script_to_manifest(
        raw_text=raw_text,
        project_name=args.project_name,
        language=args.language,
        max_words=args.max_words,
    )
    manifest.save(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
