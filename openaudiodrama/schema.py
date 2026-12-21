from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field


class DialogueLine(BaseModel):
    """Represents a single spoken line in a scene."""

    id: str
    speaker: str = "narrator"
    emotion: str = "neutral"
    voice_design: str = ""
    text: str
    pause_after_ms: int = 450
    status: Literal["pending", "generated", "verified", "failed"] = "pending"
    wer: Optional[float] = None
    attempts: int = 0
    audio_path: Optional[str] = None
    tts_engine: Optional[str] = None


class Scene(BaseModel):
    """Represents an audio drama scene containing ordered dialogue lines and BGM metadata."""

    scene_id: str
    chapter: int
    title: str
    bgm_mood: str
    bgm_lora: Optional[str] = None
    bgm_path: Optional[str] = None
    prosody_rate: Optional[float] = None
    prosody_pitch_hz: Optional[int] = None
    tts_engine: Optional[str] = None
    lines: List[DialogueLine] = Field(default_factory=list)


class StoryManifest(BaseModel):
    """Root manifest for an OpenAudioDrama project."""

    project_name: str
    language: str = "en"
    tts_engine: Literal[
        "kokoro_cpu",
        "voxcpm2_gpu",
        "edge_tts",
        "google_cloud",
        "azure_speech",
        "expressive",
        "auto",
    ] = "kokoro_cpu"
    scenes: List[Scene] = Field(default_factory=list)

    def save(self, path: Union[str, Path]) -> Path:
        """Atomically serialize and write the manifest to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump_json(indent=2)

        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(payload)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            os.replace(tmp_path, target)
            return target
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Union[str, Path]) -> StoryManifest:
        """Load and validate a StoryManifest from a JSON file."""
        target = Path(path)
        return cls.model_validate_json(target.read_text(encoding="utf-8"))
