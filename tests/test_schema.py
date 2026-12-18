import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from openaudiodrama.schema import DialogueLine, Scene, StoryManifest


def _build_sample_manifest() -> StoryManifest:
    return StoryManifest(
        project_name="The Clockwork Harbor",
        scenes=[
            Scene(
                scene_id="scene_001",
                chapter=1,
                title="Fog at the Pier",
                bgm_mood="mysterious_ambient",
                lines=[
                    DialogueLine(
                        id="line_001",
                        text="The harbor bell rang three times before midnight.",
                    ),
                    DialogueLine(
                        id="line_002",
                        speaker="elena",
                        emotion="whisper",
                        voice_design="calm, slightly breathless female voice",
                        text="Did you hear that?",
                        pause_after_ms=600,
                        status="verified",
                        wer=0.0,
                        attempts=1,
                        audio_path="outputs/line_002.wav",
                    ),
                ],
            )
        ],
    )


def test_defaults_and_validation():
    manifest = _build_sample_manifest()

    assert manifest.language == "en"
    assert manifest.tts_engine == "kokoro_cpu"

    first_line = manifest.scenes[0].lines[0]
    assert first_line.speaker == "narrator"
    assert first_line.emotion == "neutral"
    assert first_line.voice_design == ""
    assert first_line.pause_after_ms == 450
    assert first_line.status == "pending"
    assert first_line.wer is None
    assert first_line.attempts == 0
    assert first_line.audio_path is None


def test_invalid_literals_raise_validation_error():
    with pytest.raises(ValidationError):
        DialogueLine(id="bad_line", text="Hello", status="unknown")

    with pytest.raises(ValidationError):
        StoryManifest(project_name="Bad Engine", tts_engine="invalid_engine", scenes=[])


def test_atomic_save_and_load_roundtrip(tmp_path: Path):
    manifest = _build_sample_manifest()
    manifest_path = tmp_path / "nested" / "manifest.json"

    saved_path = manifest.save(manifest_path)

    assert saved_path == manifest_path
    assert manifest_path.exists()
    assert list(manifest_path.parent.glob("*.tmp")) == []

    loaded = StoryManifest.load(manifest_path)
    assert loaded == manifest


def test_atomic_save_preserves_existing_file_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    original = _build_sample_manifest()
    manifest_path = tmp_path / "manifest.json"
    original.save(manifest_path)
    original_raw = manifest_path.read_text(encoding="utf-8")

    updated = original.model_copy(update={"project_name": "Should Not Be Written"})

    def fail_replace(src, dst):
        raise OSError("simulated disk failure during replace")

    monkeypatch.setattr("openaudiodrama.schema.os.replace", fail_replace)

    with pytest.raises(OSError, match="simulated disk failure"):
        updated.save(manifest_path)

    assert manifest_path.read_text(encoding="utf-8") == original_raw
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["project_name"] == "The Clockwork Harbor"
    assert list(tmp_path.glob("*.tmp")) == []
