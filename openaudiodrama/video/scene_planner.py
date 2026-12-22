from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field, model_validator

from openaudiodrama.agent.auth import get_provider_key
from openaudiodrama.ai_providers import AIProviderConfig, call_openai_compatible_chat
from openaudiodrama.audio.ffmpeg_utils import get_ffmpeg_bin

TemplateType = Literal[
    "title_hook",
    "comparison_bars",
    "flowchart_route",
    "stat_callout",
    "warning_grid",
    "timeline_split",
]

VisualType = Literal[
    "route_map",
    "schematic",
    "metaphor_scene",
    "comparison_chart",
    "custom_svg",
]

VISUAL_TYPE_TO_TEMPLATE: Dict[str, TemplateType] = {
    "route_map": "flowchart_route",
    "schematic": "warning_grid",
    "metaphor_scene": "title_hook",
    "comparison_chart": "comparison_bars",
    "custom_svg": "stat_callout",
}

TEMPLATE_TO_VISUAL_TYPE: Dict[str, VisualType] = {
    "flowchart_route": "route_map",
    "warning_grid": "schematic",
    "title_hook": "metaphor_scene",
    "comparison_bars": "comparison_chart",
    "stat_callout": "custom_svg",
    "timeline_split": "comparison_chart",
}

AccentColor = Literal["cyan", "amber", "red", "emerald"]

VALID_TEMPLATES: Tuple[TemplateType, ...] = (
    "title_hook",
    "comparison_bars",
    "flowchart_route",
    "stat_callout",
    "warning_grid",
    "timeline_split",
)

VALID_ACCENTS: Tuple[AccentColor, ...] = ("cyan", "amber", "red", "emerald")
VALID_ICONS: Tuple[str, ...] = (
    "car",
    "shield",
    "ship",
    "map",
    "warning",
    "chart",
    "cpu",
    "globe",
)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS: Tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
)

_SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
_SPEAKER_TAG_RE = re.compile(r"^\[[^\]]+\]\s*")
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_SVG_SCRIPT_RE = re.compile(r"<\s*(script|foreignObject)\b[^>]*>.*?<\s*/\s*\1\s*>", re.I | re.S)
_SVG_SELF_CLOSING_BAD_RE = re.compile(r"<\s*(script|foreignObject)\b[^>]*/\s*>", re.I)
_SVG_EVENT_ATTR_RE = re.compile(r"""\s+on[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.I)
_SVG_JS_URI_RE = re.compile(r"""(href|xlink:href)\s*=\s*["']\s*javascript:[^"']*["']""", re.I)
_SVG_VIEWBOX_RE = re.compile(r"""viewBox\s*=\s*["']\s*0\s+0\s+900\s+780\s*["']""", re.I)
_SVG_NON_RECT_GEOM_RE = re.compile(
    r"<\s*(?:circle|ellipse|path|line|polygon|polyline)\b", re.I
)
_SVG_RECT_RE = re.compile(r"<\s*rect\b", re.I)


def is_rich_svg(svg_code: Optional[str]) -> bool:
    """Reject box-only or sparse SVGs; require viewBox='0 0 900 780' and >= 6 geometric primitives."""
    cleaned = sanitize_svg_code(svg_code)
    if cleaned is None:
        return False
    if not _SVG_VIEWBOX_RE.search(cleaned):
        return False
    geom_count = len(_SVG_NON_RECT_GEOM_RE.findall(cleaned))
    rect_count = len(_SVG_RECT_RE.findall(cleaned))
    if geom_count < 6:
        return False
    if rect_count >= 1 and geom_count < 6:
        return False
    return True


def sanitize_svg_code(raw_svg: Optional[str]) -> Optional[str]:
    """Validate and sanitize an inline SVG string; return None if invalid or unsafe."""
    if not raw_svg or not isinstance(raw_svg, str):
        return None
    cleaned = raw_svg.strip()
    cleaned = _SVG_SCRIPT_RE.sub("", cleaned)
    cleaned = _SVG_SELF_CLOSING_BAD_RE.sub("", cleaned)
    cleaned = _SVG_EVENT_ATTR_RE.sub("", cleaned)
    cleaned = _SVG_JS_URI_RE.sub("", cleaned)

    lower = cleaned.lower()
    start_idx = lower.find("<svg")
    end_idx = lower.rfind("</svg>")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return None
    svg_body = cleaned[start_idx : end_idx + len("</svg>")].strip()
    # Ensure single balanced root <svg>...</svg>
    if svg_body.lower().count("<svg") != svg_body.lower().count("</svg>"):
        return None
    if len(svg_body) < 40:
        return None
    return svg_body


@dataclass(frozen=True)
class SrtCue:
    """Single parsed SRT subtitle cue."""

    index: int
    start_sec: float
    end_sec: float
    text: str


class VisualScene(BaseModel):
    """Single 9:16 Vox-style infographic card aligned to audio time."""

    scene_index: int = Field(ge=1)
    template: TemplateType
    visual_type: Optional[VisualType] = None
    badge: str
    headline: str
    subline: str
    items: List[str] = Field(min_length=2, max_length=4)
    accent_color: AccentColor
    icon_hint: str
    focus_zones: Optional[List[str]] = None
    svg_code: Optional[str] = None
    local_image_path: Optional[str] = None
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _check_bounds(self) -> "VisualScene":
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"Scene {self.scene_index}: end_sec ({self.end_sec}) must exceed start_sec ({self.start_sec})."
            )
        if len(self.headline.split()) > 8:
            raise ValueError(
                f"Scene {self.scene_index}: headline exceeds 8 words: {self.headline!r}"
            )
        if len(self.subline.split()) > 10:
            raise ValueError(
                f"Scene {self.scene_index}: subline exceeds 10 words: {self.subline!r}"
            )
        return self


class ScenePlan(BaseModel):
    """Validated contiguous visual scene plan covering the full audio track."""

    stem: str
    audio_duration_sec: float = Field(gt=0.0)
    generator: str
    model: Optional[str] = None
    scenes: List[VisualScene] = Field(min_length=8, max_length=12)

    @model_validator(mode="after")
    def _check_contiguous_timing(self) -> "ScenePlan":
        if abs(self.scenes[0].start_sec - 0.0) > 1e-6:
            raise ValueError(
                f"scenes[0].start_sec must be 0.0, got {self.scenes[0].start_sec}"
            )
        for idx in range(1, len(self.scenes)):
            prev_end = self.scenes[idx - 1].end_sec
            curr_start = self.scenes[idx].start_sec
            if abs(curr_start - prev_end) > 1e-6:
                raise ValueError(
                    f"Gap or overlap between scene {idx} (end={prev_end}) and scene {idx + 1} (start={curr_start})."
                )
        last_end = self.scenes[-1].end_sec
        if abs(last_end - self.audio_duration_sec) > 0.2:
            raise ValueError(
                f"scenes[-1].end_sec ({last_end}) must match audio_duration_sec ({self.audio_duration_sec}) within ±0.2s."
            )
        return self

    def save(self, path: Path) -> Path:
        """Atomically write the validated scene plan JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(self.model_dump(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "ScenePlan":
        """Load and validate a ScenePlan from disk."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)


def _hms_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt_cues(srt_path: Path) -> List[SrtCue]:
    """Parse an SRT file into clean SrtCue objects."""
    raw = Path(srt_path).read_text(encoding="utf-8")
    blocks = re.split(r"\r?\n\s*\r?\n", raw.strip())
    cues: List[SrtCue] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        time_idx = 1 if _SRT_TIME_RE.search(lines[1]) else 0
        m = _SRT_TIME_RE.search(lines[time_idx])
        if not m:
            continue
        start_sec = _hms_to_sec(m.group(1), m.group(2), m.group(3), m.group(4))
        end_sec = _hms_to_sec(m.group(5), m.group(6), m.group(7), m.group(8))
        if end_sec <= start_sec:
            end_sec = start_sec + 0.2
        text_lines = lines[time_idx + 1 :]
        joined = " ".join(text_lines).strip()
        joined = _SPEAKER_TAG_RE.sub("", joined).strip()
        cues.append(
            SrtCue(
                index=len(cues) + 1,
                start_sec=round(start_sec, 3),
                end_sec=round(end_sec, 3),
                text=joined,
            )
        )
    if not cues:
        raise ValueError(f"No valid SRT cues found in {srt_path}")
    return cues


def probe_audio_duration(audio_path: Path) -> float:
    """Return audio duration in seconds using ffprobe, falling back to ffmpeg -i."""
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    ffmpeg_bin = get_ffmpeg_bin()
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        sibling = Path(ffmpeg_bin).with_name(
            "ffprobe.exe" if os.name == "nt" else "ffprobe"
        )
        if sibling.exists():
            ffprobe_bin = str(sibling)

    if ffprobe_bin:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                val = float(proc.stdout.strip())
                if val > 0:
                    return round(val, 3)
            except ValueError:
                pass

    proc = subprocess.run(
        [ffmpeg_bin, "-i", str(audio_path)],
        capture_output=True,
        text=True,
    )
    match = _DURATION_RE.search(proc.stderr or "")
    if match:
        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float(match.group(3))
        total = hours * 3600 + minutes * 60 + seconds
        if total > 0:
            return round(total, 3)

    raise RuntimeError(f"Could not determine audio duration for {audio_path}")


def _trim_words(text: str, max_words: int, fallback: str = "") -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        cleaned = fallback
    words = cleaned.split()
    if len(words) <= max_words:
        return cleaned
    return " ".join(words[:max_words]).rstrip(",;:-—")


def _normalize_items(raw_items: Sequence[Any], fallback_items: Sequence[str]) -> List[str]:
    items: List[str] = []
    for item in raw_items:
        txt = _trim_words(str(item), 6)
        if txt:
            items.append(txt)
        if len(items) == 4:
            break
    for fb in fallback_items:
        if len(items) >= 2:
            break
        txt = _trim_words(fb, 6)
        if txt and txt not in items:
            items.append(txt)
    while len(items) < 2:
        items.append(f"Point {len(items) + 1}")
    return items[:4]


def _partition_cues(cues: List[SrtCue], target_scenes: int) -> List[Tuple[int, int]]:
    """Partition cue indices [0..len(cues)-1] into target_scenes contiguous ranges."""
    n = len(cues)
    count = max(8, min(12, target_scenes))
    if n < count:
        return []
    ranges: List[Tuple[int, int]] = []
    for i in range(count):
        start_idx = (i * n) // count
        end_idx = ((i + 1) * n) // count - 1
        if end_idx < start_idx:
            end_idx = start_idx
        ranges.append((start_idx, end_idx))
    return ranges


_KEYWORD_RULES: Tuple[Tuple[Tuple[str, ...], TemplateType, AccentColor, str, str], ...] = (
    (
        ("बनाम", "vs", "टेस्ला", "बीवाईडी", "byd", "tesla", "तुलना", "सस्ती", "महंगी"),
        "comparison_bars",
        "cyan",
        "car",
        "MARKET CLASH",
    ),
    (
        ("टैरिफ", "%", "प्रतिशत", "करोड़", "हजार", "डॉलर", "लाख", "ट्रिलियन", "बिलियन"),
        "stat_callout",
        "amber",
        "chart",
        "KEY METRIC",
    ),
    (
        ("किल स्विच", "खतरा", "रिस्क", "कैमरा", "रडार", "लिडार", "lidar", "जासूसी", "सुरक्षा", "चेतावनी"),
        "warning_grid",
        "red",
        "warning",
        "RISK ALERT",
    ),
    (
        ("मेक्सिको", "रास्ता", "रूट", "सप्लाई", "कनेक्ट", "डेटा", "सर्वर", "बंदरगाह", "निर्यात"),
        "flowchart_route",
        "emerald",
        "map",
        "SUPPLY ROUTE",
    ),
    (
        ("1949", "1985", "इतिहास", "पहले", "ताइवान", "प्लाज़ा", "पुराने", "तब"),
        "timeline_split",
        "amber",
        "globe",
        "THEN vs NOW",
    ),
)


def _infer_card_meta(
    text_blob: str,
    scene_pos: int,
    total_scenes: int,
) -> Tuple[TemplateType, AccentColor, str, str]:
    lower = text_blob.lower()
    if scene_pos == 0:
        return "title_hook", "cyan", "globe", "BIG PICTURE"
    if scene_pos == total_scenes - 1:
        return "title_hook", "emerald", "shield", "FINAL TAKEAWAY"

    for keywords, tpl, color, icon, badge in _KEYWORD_RULES:
        if any(kw in lower for kw in keywords):
            return tpl, color, icon, badge

    cycle_tpl: Tuple[TemplateType, ...] = (
        "stat_callout",
        "comparison_bars",
        "flowchart_route",
        "warning_grid",
        "timeline_split",
    )
    tpl = cycle_tpl[scene_pos % len(cycle_tpl)]
    color = VALID_ACCENTS[scene_pos % len(VALID_ACCENTS)]
    icon = VALID_ICONS[scene_pos % len(VALID_ICONS)]
    badge = "DEEP DIVE"
    return tpl, color, icon, badge


def _extract_short_points(cues: Sequence[SrtCue], text_blob: str) -> Tuple[str, str, List[str]]:
    first_text = cues[0].text if cues else text_blob
    clauses = [
        c.strip()
        for c in re.split(r"[।,;|—\-]+", first_text)
        if len(c.strip().split()) >= 2
    ]
    headline = _trim_words(clauses[0] if clauses else first_text, 7, fallback="मुख्य विश्लेषण")

    second_text = cues[min(1, len(cues) - 1)].text if cues else text_blob
    subline = _trim_words(second_text, 9, fallback="मुख्य तथ्य और असर")

    candidates: List[str] = []
    for cue in cues:
        for part in re.split(r"[।,;—]+", cue.text):
            cleaned = _trim_words(part, 5)
            if len(cleaned.split()) >= 2 and cleaned not in candidates:
                candidates.append(cleaned)
            if len(candidates) >= 4:
                break
        if len(candidates) >= 4:
            break

    items = _normalize_items(candidates, ["मुख्य बिंदु 1", "मुख्य बिंदु 2"])
    return headline, subline, items


def _build_offline_scenes(
    cues: List[SrtCue],
    audio_duration_sec: float,
    target_scenes: int = 10,
) -> List[VisualScene]:
    ranges = _partition_cues(cues, target_scenes)
    scenes: List[VisualScene] = []

    if ranges:
        total = len(ranges)
        for i, (start_idx, end_idx) in enumerate(ranges):
            seg_cues = cues[start_idx : end_idx + 1]
            text_blob = " ".join(c.text for c in seg_cues)
            tpl, color, icon, badge = _infer_card_meta(text_blob, i, total)
            headline, subline, items = _extract_short_points(seg_cues, text_blob)

            start_sec = 0.0 if i == 0 else scenes[-1].end_sec
            if i == total - 1:
                end_sec = round(audio_duration_sec, 3)
            else:
                next_cue_start = cues[end_idx + 1].start_sec
                end_sec = round(max(start_sec + 0.5, next_cue_start), 3)

            scenes.append(
                VisualScene(
                    scene_index=i + 1,
                    template=tpl,
                    visual_type=TEMPLATE_TO_VISUAL_TYPE.get(tpl, "custom_svg"),
                    badge=_trim_words(badge, 3, "KEY POINT"),
                    headline=headline,
                    subline=subline,
                    items=items,
                    accent_color=color,
                    icon_hint=icon,
                    focus_zones=["wide", "left", "right", "center"],
                    start_sec=start_sec,
                    end_sec=end_sec,
                )
            )
        return scenes

    # Fallback when fewer than 8 SRT cues exist: evenly slice full duration
    count = max(8, min(12, target_scenes))
    step = audio_duration_sec / count
    all_text = " ".join(c.text for c in cues)
    for i in range(count):
        cue = cues[min(i, len(cues) - 1)]
        tpl, color, icon, badge = _infer_card_meta(cue.text or all_text, i, count)
        headline, subline, items = _extract_short_points([cue], all_text)
        start_sec = 0.0 if i == 0 else scenes[-1].end_sec
        end_sec = round(audio_duration_sec if i == count - 1 else (i + 1) * step, 3)
        scenes.append(
            VisualScene(
                scene_index=i + 1,
                template=tpl,
                badge=_trim_words(badge, 3, "KEY POINT"),
                headline=headline,
                subline=subline,
                items=items,
                accent_color=color,
                icon_hint=icon,
                start_sec=start_sec,
                end_sec=end_sec,
            )
        )
    return scenes


def _build_director_system_prompt() -> str:
    return (
        "You are a Senior Infographic & Dark-Studio Line-Art SVG Director for 9:16 vertical videos (1080x1920). "
        "Read the provided script & SRT cues and invent fresh, topic-specific central visuals (50-65% of canvas) "
        "—never reuse hardcoded examples from unrelated topics and never output box-only or text-heavy diagrams.\n"
        "Segment into 8 to 12 contiguous, non-overlapping scenes covering cue 1 through the final cue. "
        "Return ONLY valid JSON with key 'scenes', a list of objects. Each scene MUST include:\n"
        "- start_cue (int, 1-based), end_cue (int, 1-based)\n"
        "- visual_type: one of [route_map, schematic, metaphor_scene, comparison_chart, custom_svg]\n"
        "- badge: 2-word uppercase label (e.g. 'BIG PICTURE', 'TECH RISK')\n"
        "- headline: punchy complete Hindi phrase (<= 6 words, NO trailing fragments)\n"
        "- subline: <= 10 words summary\n"
        "- items: array of 2 to 4 short 1-3 word labels/metrics (NO sentences)\n"
        "- accent_color: one of [cyan, amber, red, emerald]\n"
        "- icon_hint: one of [car, shield, ship, map, warning, chart, cpu, globe]\n"
        "- focus_zones: [\"wide\", \"left\", \"right\", \"center\"]\n"
        "- svg_code: rich self-contained <svg viewBox=\"0 0 900 780\" xmlns=\"http://www.w3.org/2000/svg\">...</svg> "
        "in Dark-Studio Line-Art style (transparent background, palette #38BDF8 cyan, #FBBF24 amber, #EF4444 red, "
        "#1E293B slate, #F8FAFC white, stroke-width=\"3\" to \"5\", dashed connector arrows, minimal 1-3 word labels). "
        "CRITICAL SVG QUALITY RULES: Every svg_code MUST contain at least 8 geometric elements "
        "(circle, ellipse, path, line, polygon, polyline) — NEVER 1-3 plain <rect> boxes:\n"
        "  * custom_svg / consciousness: glowing brain/neural node graph + dashed signal arcs + dual rings.\n"
        "  * comparison_chart: multi-axis radar/dial/gauge + curved comparison arcs + labeled nodes.\n"
        "  * metaphor_scene: balance scale / shield / barrier + directional flow arrows + layered strokes.\n"
        "  * schematic: multi-layer system architecture with connected sub-modules and telemetry rings.\n"
        "  * route_map: curved geo/supply path arcs + node rings + directional markers."
    )


def _call_groq_scene_planner(
    cues: List[SrtCue],
    script_text: str,
    audio_duration_sec: float,
    api_key: str,
    target_scenes: int = 10,
    text_llm: Optional[AIProviderConfig] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """Request an 8-12 scene Vox-style infographic plan from Groq or custom Text LLM."""
    cue_summary = "\n".join(
        f"[{c.index}] ({c.start_sec:.2f}s-{c.end_sec:.2f}s) {c.text}"
        for c in cues
    )
    system_prompt = _build_director_system_prompt()
    user_prompt = (
        f"Total audio duration: {audio_duration_sec:.2f}s. Total SRT cues: {len(cues)}. "
        f"Target scenes: {target_scenes} (strictly between 8 and 12).\n\n"
        f"SCRIPT EXCERPT:\n{script_text[:3000]}\n\n"
        f"SRT CUES:\n{cue_summary[:12000]}"
    )

    if text_llm is not None and text_llm.base_url.strip():
        content = call_openai_compatible_chat(
            base_url=text_llm.base_url,
            api_key=text_llm.api_key or api_key,
            model=text_llm.model or "openai/gpt-oss-120b",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.3,
            max_tokens=8192,
            json_mode=True,
            timeout=90.0,
        )
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
        parsed = json.loads(content)
        raw_scenes = parsed.get("scenes") if isinstance(parsed, dict) else parsed
        if not isinstance(raw_scenes, list) or not raw_scenes:
            raise ValueError("Custom Text LLM response did not contain a non-empty 'scenes' list.")
        return raw_scenes, text_llm.model or "custom"

    last_exc: Optional[Exception] = None
    for model_name in GROQ_MODELS:
        payload = json.dumps(
            {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.3,
                "max_tokens": 8192,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            GROQ_API_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "Content-Type": "application/json",
                "User-Agent": "OpenAudioDrama/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = str(data["choices"][0]["message"]["content"]).strip()
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
            parsed = json.loads(content)
            raw_scenes = parsed.get("scenes") if isinstance(parsed, dict) else parsed
            if not isinstance(raw_scenes, list) or not raw_scenes:
                raise ValueError("Groq response did not contain a non-empty 'scenes' list.")
            return raw_scenes, model_name
        except urllib.error.HTTPError as exc:
            last_exc = exc
            print(f"[SCENE PLANNER WARN] Groq {model_name} HTTP {exc.code}: {exc.reason}")
            if exc.code not in (400, 404, 429):
                raise
        except Exception as exc:
            last_exc = exc
            print(f"[SCENE PLANNER WARN] Groq {model_name} failed: {exc}")
    assert last_exc is not None
    raise last_exc


def _align_llm_scenes(
    raw_scenes: List[Dict[str, Any]],
    cues: List[SrtCue],
    audio_duration_sec: float,
) -> List[VisualScene]:
    """Align and sanitize LLM-generated scenes to strict cue boundaries and invariants."""
    if not raw_scenes:
        raise ValueError("Expected non-empty scenes list from LLM.")
    if len(raw_scenes) > 12:
        raw_scenes = raw_scenes[:12]
    while len(raw_scenes) < 8:
        raw_scenes.append(dict(raw_scenes[-1]))

    n_cues = len(cues)
    total = len(raw_scenes)
    scenes: List[VisualScene] = []

    for i, item in enumerate(raw_scenes):
        raw_vtype = str(item.get("visual_type", "")).strip()
        vtype: Optional[VisualType] = (
            raw_vtype if raw_vtype in VISUAL_TYPE_TO_TEMPLATE else None  # type: ignore[assignment]
        )
        tpl = str(item.get("template", "")).strip()
        if tpl not in VALID_TEMPLATES:
            if vtype is not None:
                tpl = VISUAL_TYPE_TO_TEMPLATE[vtype]
            else:
                tpl = "title_hook" if i in (0, total - 1) else "stat_callout"
        if vtype is None:
            vtype = TEMPLATE_TO_VISUAL_TYPE.get(tpl, "custom_svg")

        color = str(item.get("accent_color", "cyan")).strip()
        if color not in VALID_ACCENTS:
            color = VALID_ACCENTS[i % len(VALID_ACCENTS)]

        icon = str(item.get("icon_hint", "chart")).strip().lower()
        if icon not in VALID_ICONS:
            icon = VALID_ICONS[i % len(VALID_ICONS)]

        badge = _trim_words(str(item.get("badge", "KEY INSIGHT")), 3, "KEY INSIGHT")
        headline = _trim_words(str(item.get("headline", "मुख्य बिंदु")), 8, "मुख्य बिंदु")
        subline = _trim_words(str(item.get("subline", "मुख्य विश्लेषण")), 10, "मुख्य विश्लेषण")
        raw_items = item.get("items") if isinstance(item.get("items"), list) else []
        items = _normalize_items(raw_items, [headline, subline])
        sanitized_svg = sanitize_svg_code(item.get("svg_code"))
        if sanitized_svg is not None and not is_rich_svg(sanitized_svg):
            print(
                f"[SCENE PLANNER WARN] Scene {i + 1} failed is_rich_svg quality gate; falling back to template '{tpl}'."
            )
            sanitized_svg = None
        elif sanitized_svg is None:
            print(
                f"[SCENE PLANNER WARN] Scene {i + 1} invalid/missing svg_code; falling back to template '{tpl}'."
            )
        raw_zones = item.get("focus_zones")
        focus_zones = (
            [str(z) for z in raw_zones if str(z).strip()][:5]
            if isinstance(raw_zones, list) and raw_zones
            else ["wide", "left", "right", "center"]
        )
        local_img = str(item["local_image_path"]).strip() if item.get("local_image_path") else None

        start_sec = 0.0 if i == 0 else scenes[-1].end_sec

        if i == total - 1:
            end_sec = round(audio_duration_sec, 3)
        else:
            raw_end_cue = item.get("end_cue")
            if isinstance(raw_end_cue, int) and 1 <= raw_end_cue < n_cues:
                candidate_end = cues[raw_end_cue].start_sec
            elif isinstance(item.get("end_sec"), (int, float)):
                target_t = float(item["end_sec"])
                nearest = min(cues[1:], key=lambda c: abs(c.start_sec - target_t))
                candidate_end = nearest.start_sec
            else:
                default_cue_idx = min(n_cues - 1, ((i + 1) * n_cues) // total)
                candidate_end = cues[default_cue_idx].start_sec

            min_end = round(start_sec + 0.5, 3)
            max_end = round(audio_duration_sec - 0.5 * (total - 1 - i), 3)
            end_sec = round(max(min_end, min(max_end, candidate_end)), 3)

        scenes.append(
            VisualScene(
                scene_index=i + 1,
                template=tpl,  # type: ignore[arg-type]
                visual_type=vtype,
                badge=badge,
                headline=headline,
                subline=subline,
                items=items,
                accent_color=color,  # type: ignore[arg-type]
                icon_hint=icon,
                focus_zones=focus_zones,
                svg_code=sanitized_svg,
                local_image_path=local_img,
                start_sec=start_sec,
                end_sec=end_sec,
            )
        )
    return scenes


def _enrich_scenes_with_svg_ai(
    scenes: List[VisualScene],
    svg_ai: AIProviderConfig,
) -> List[VisualScene]:
    """Generate/upgrade per-scene SVGs via a separate SVG AI provider."""
    if not svg_ai.base_url.strip():
        return scenes
    scene_briefs = [
        {
            "scene_index": sc.scene_index,
            "visual_type": sc.visual_type or "custom_svg",
            "headline": sc.headline,
            "items": sc.items,
        }
        for sc in scenes
    ]
    sys_prompt = (
        "You are a Dark-Studio Line-Art SVG Director for 9:16 video (1080x1920). "
        "Return ONLY JSON {\"svgs\": [{\"scene_index\": int, \"svg_code\": \"<svg viewBox='0 0 900 780' ...>...\"}]}. "
        "Every svg_code MUST have viewBox='0 0 900 780', >= 8 geometric elements (circle, ellipse, path, line, polygon), "
        "palette #38BDF8/#FBBF24/#EF4444/#F8FAFC, and ZERO box-only placeholders."
    )
    try:
        content = call_openai_compatible_chat(
            base_url=svg_ai.base_url,
            api_key=svg_ai.api_key,
            model=svg_ai.model or "openai/gpt-oss-120b",
            system_prompt=sys_prompt,
            user_prompt=json.dumps({"scenes": scene_briefs}, ensure_ascii=False),
            temperature=0.3,
            max_tokens=8192,
            json_mode=True,
            timeout=90.0,
        )
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
        parsed = json.loads(content)
        svg_map = {
            int(entry["scene_index"]): str(entry.get("svg_code", ""))
            for entry in (parsed.get("svgs") or [])
            if isinstance(entry, dict) and "scene_index" in entry
        }
        for sc in scenes:
            candidate = svg_map.get(sc.scene_index)
            if candidate and is_rich_svg(candidate):
                sc.svg_code = sanitize_svg_code(candidate)
    except Exception as exc:
        print(f"[SCENE PLANNER WARN] Separate SVG AI failed ({exc}); keeping primary SVGs/fallbacks.")
    return scenes


def plan_scenes(
    script_path: Path,
    srt_path: Path,
    audio_path: Path,
    output_path: Optional[Path] = None,
    stem: Optional[str] = None,
    target_scenes: int = 10,
    use_groq: bool = True,
    text_llm: Optional[AIProviderConfig] = None,
    svg_ai: Optional[AIProviderConfig] = None,
) -> ScenePlan:
    """Build and atomically save a validated 8-12 scene 9:16 visual plan."""
    script_path = Path(script_path)
    srt_path = Path(srt_path)
    audio_path = Path(audio_path)

    resolved_stem = stem or re.sub(r"_expanded.*$", "", script_path.stem)
    if output_path is None:
        output_path = Path("workspace") / f"{resolved_stem}_scene_plan.json"
    else:
        output_path = Path(output_path)

    script_text = script_path.read_text(encoding="utf-8") if script_path.exists() else ""
    cues = parse_srt_cues(srt_path)
    audio_duration_sec = probe_audio_duration(audio_path)

    generator = "offline_fallback"
    used_model: Optional[str] = None
    scenes: Optional[List[VisualScene]] = None

    has_custom_text = text_llm is not None and bool(text_llm.base_url.strip())
    api_key = (
        (text_llm.api_key if text_llm else "") or get_provider_key("GROQ_API_KEY")
    ) if (use_groq or has_custom_text) else ""
    if api_key or has_custom_text:
        try:
            raw_scenes, used_model = _call_groq_scene_planner(
                cues=cues,
                script_text=script_text,
                audio_duration_sec=audio_duration_sec,
                api_key=api_key,
                target_scenes=max(8, min(12, target_scenes)),
                text_llm=text_llm if has_custom_text else None,
            )
            scenes = _align_llm_scenes(raw_scenes, cues, audio_duration_sec)
            generator = text_llm.provider_mode.lower() if has_custom_text and text_llm else "groq"
        except Exception as exc:
            print(f"[SCENE PLANNER WARN] Falling back to offline_fallback: {exc}")
            scenes = None
            used_model = None

    if scenes is None:
        scenes = _build_offline_scenes(
            cues=cues,
            audio_duration_sec=audio_duration_sec,
            target_scenes=max(8, min(12, target_scenes)),
        )
        generator = "offline_fallback"

    if svg_ai is not None and svg_ai.base_url.strip():
        scenes = _enrich_scenes_with_svg_ai(scenes, svg_ai)

    plan = ScenePlan(
        stem=resolved_stem,
        audio_duration_sec=audio_duration_sec,
        generator=generator,
        model=used_model,
        scenes=scenes,
    )
    plan.save(output_path)
    return plan


def _resolve_stem_paths(stem: str, workspace_dir: Path = Path("workspace")) -> Tuple[Path, Path, Path, Path]:
    script_path = workspace_dir / f"{stem}_expanded_human_speech_hi.txt"
    master_dir = workspace_dir / f"{stem}_master"
    srt_candidates = [
        master_dir / f"{stem}.srt",
        master_dir / f"{stem}_podcast.srt",
    ]
    srt_path = next((p for p in srt_candidates if p.exists()), srt_candidates[0])
    audio_candidates = [
        master_dir / f"{stem}_podcast.mp3",
        master_dir / f"{stem}.mp3",
    ]
    audio_path = next((p for p in audio_candidates if p.exists()), audio_candidates[0])
    out_path = workspace_dir / f"{stem}_scene_plan.json"
    return script_path, srt_path, audio_path, out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 8-12 contiguous 9:16 Vox-style visual scenes from script, SRT, and MP3."
    )
    parser.add_argument("--stem", default=None, help="Project stem under workspace/ (e.g. jig2)")
    parser.add_argument("--script", type=Path, default=None, help="Expanded Hindi script .txt path")
    parser.add_argument("--srt", type=Path, default=None, help="SRT subtitle path")
    parser.add_argument("--audio", type=Path, default=None, help="Mastered audio .mp3 path")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output scene_plan.json path")
    parser.add_argument("--target-scenes", type=int, default=10, help="Target scene count (8-12)")
    parser.add_argument("--offline", action="store_true", help="Force deterministic offline fallback")
    parser.add_argument("--force", action="store_true", help="Force re-generation of scene plan")
    args = parser.parse_args(argv)

    if args.stem:
        s_path, srt_path, a_path, out_path = _resolve_stem_paths(args.stem)
        script_path = args.script or s_path
        srt_path = args.srt or srt_path
        audio_path = args.audio or a_path
        output_path = args.output or out_path
    else:
        if not (args.script and args.srt and args.audio):
            parser.error("Provide --stem OR all of --script, --srt, and --audio.")
        script_path = args.script
        srt_path = args.srt
        audio_path = args.audio
        output_path = args.output

    plan = plan_scenes(
        script_path=script_path,
        srt_path=srt_path,
        audio_path=audio_path,
        output_path=output_path,
        stem=args.stem,
        target_scenes=args.target_scenes,
        use_groq=not args.offline,
    )

    print(
        f"[SCENE PLANNER] stem={plan.stem} generator={plan.generator} "
        f"model={plan.model or 'none'} duration={plan.audio_duration_sec:.2f}s "
        f"scenes={len(plan.scenes)}"
    )
    print(f"{'IDX':>3} | {'START':>7} | {'END':>7} | {'DUR':>6} | {'TEMPLATE':<16} | HEADLINE")
    print("-" * 80)
    for sc in plan.scenes:
        dur = sc.end_sec - sc.start_sec
        print(
            f"{sc.scene_index:>3} | {sc.start_sec:>7.2f} | {sc.end_sec:>7.2f} | "
            f"{dur:>6.2f} | {sc.template:<16} | {sc.headline}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
