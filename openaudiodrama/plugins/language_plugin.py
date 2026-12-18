from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from openaudiodrama.schema import StoryManifest


@dataclass(frozen=True)
class LanguagePlugin:
    """Metadata and engine defaults for a supported StoryManifest language."""

    code: str
    name: str
    whisper_lang: str
    default_tts_engine: str
    rtl: bool = False


LANGUAGE_PLUGINS: Dict[str, LanguagePlugin] = {
    "en": LanguagePlugin("en", "English", "en", "kokoro_cpu", False),
    "hi": LanguagePlugin("hi", "Hindi", "hi", "voxcpm2_gpu", False),
    "gu": LanguagePlugin("gu", "Gujarati", "gu", "voxcpm2_gpu", False),
    "mr": LanguagePlugin("mr", "Marathi", "mr", "voxcpm2_gpu", False),
    "ta": LanguagePlugin("ta", "Tamil", "ta", "voxcpm2_gpu", False),
    "te": LanguagePlugin("te", "Telugu", "te", "voxcpm2_gpu", False),
    "bn": LanguagePlugin("bn", "Bengali", "bn", "voxcpm2_gpu", False),
    "es": LanguagePlugin("es", "Spanish", "es", "voxcpm2_gpu", False),
    "fr": LanguagePlugin("fr", "French", "fr", "voxcpm2_gpu", False),
    "de": LanguagePlugin("de", "German", "de", "voxcpm2_gpu", False),
    "ja": LanguagePlugin("ja", "Japanese", "ja", "voxcpm2_gpu", False),
    "ko": LanguagePlugin("ko", "Korean", "ko", "voxcpm2_gpu", False),
    "zh": LanguagePlugin("zh", "Chinese", "zh", "voxcpm2_gpu", False),
    "ar": LanguagePlugin("ar", "Arabic", "ar", "voxcpm2_gpu", True),
}


def get_language_plugin(code: str) -> LanguagePlugin:
    """Resolve a LanguagePlugin by ISO 639-1 code with a safe fallback."""
    cleaned = code.strip().lower().replace("_", "-")
    primary = cleaned.split("-")[0] if cleaned else "en"
    if primary in LANGUAGE_PLUGINS:
        return LANGUAGE_PLUGINS[primary]
    return LanguagePlugin(
        code=primary,
        name=primary.upper(),
        whisper_lang=primary,
        default_tts_engine="voxcpm2_gpu",
        rtl=False,
    )


def build_story_manifest(
    project_name: str,
    language: str,
    scenes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build and validate a StoryManifest dict from structured scene dictionaries."""
    plugin = get_language_plugin(language)
    normalized_scenes: List[Dict[str, Any]] = []
    line_counter = 0

    for scene_idx, raw_scene in enumerate(scenes, start=1):
        raw_lines = raw_scene.get("lines", [])
        normalized_lines: List[Dict[str, Any]] = []
        for raw_line in raw_lines:
            line_counter += 1
            normalized_lines.append(
                {
                    "id": str(raw_line.get("id") or f"line_{line_counter:03d}"),
                    "speaker": str(raw_line.get("speaker") or "narrator"),
                    "emotion": str(raw_line.get("emotion") or "neutral"),
                    "voice_design": str(raw_line.get("voice_design") or ""),
                    "text": str(raw_line["text"]),
                    "pause_after_ms": int(raw_line.get("pause_after_ms", 450)),
                }
            )

        normalized_scenes.append(
            {
                "scene_id": str(raw_scene.get("scene_id") or f"scene_{scene_idx:03d}"),
                "chapter": int(raw_scene.get("chapter", scene_idx)),
                "title": str(raw_scene.get("title") or f"Scene {scene_idx}"),
                "bgm_mood": str(raw_scene.get("bgm_mood") or "warm subtle cinematic ambient"),
                "bgm_lora": raw_scene.get("bgm_lora"),
                "bgm_path": raw_scene.get("bgm_path"),
                "lines": normalized_lines,
            }
        )

    manifest = StoryManifest.model_validate(
        {
            "project_name": project_name,
            "language": plugin.code,
            "tts_engine": plugin.default_tts_engine,
            "scenes": normalized_scenes,
        }
    )
    return manifest.model_dump()
