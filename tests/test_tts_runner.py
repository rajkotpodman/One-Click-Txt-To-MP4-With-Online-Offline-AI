from pathlib import Path

from openaudiodrama.schema import DialogueLine, Scene, StoryManifest
from openaudiodrama.tts.base import emotion_to_speed
from openaudiodrama.tts.kokoro_engine import VOICE_POOL, resolve_voice
from openaudiodrama.tts.runner import run_tts_pipeline


def _create_manifest(path: Path) -> StoryManifest:
    manifest = StoryManifest(
        project_name="tts_unit_test",
        scenes=[
            Scene(
                scene_id="scene_001",
                chapter=1,
                title="Opening",
                bgm_mood="warm subtle cinematic ambient",
                lines=[
                    DialogueLine(id="line_001", speaker="narrator", emotion="neutral", text="One."),
                    DialogueLine(id="line_002", speaker="elena", emotion="whisper", text="Two."),
                    DialogueLine(id="line_003", speaker="dr. vance", emotion="tense", text="Three."),
                ],
            )
        ],
    )
    manifest.save(path)
    return manifest


def test_speaker_voice_mapping_and_emotion_speed():
    assert resolve_voice("narrator") == "af_heart"
    assert resolve_voice("ELENA") == "af_bella"
    assert resolve_voice("Dr. Vance") == "am_fenrir"
    assert resolve_voice("dr_vance") == "am_fenrir"

    # Deterministic hashing for arbitrary speakers
    v1 = resolve_voice("inspector_hale")
    v2 = resolve_voice("inspector_hale")
    assert v1 == v2
    assert v1 in VOICE_POOL

    assert emotion_to_speed("sad") == 0.90
    assert emotion_to_speed("softly") == 0.90
    assert emotion_to_speed("whisper") == 0.90
    assert emotion_to_speed("tense") == 1.06
    assert emotion_to_speed("angry") == 1.06
    assert emotion_to_speed("cheerful") == 1.04
    assert emotion_to_speed("dramatic") == 0.95
    assert emotion_to_speed("neutral") == 1.00
    assert emotion_to_speed("unknown") == 1.00


def test_full_generation_and_resume_skip(tmp_path: Path):
    manifest_path = tmp_path / "manifest.json"
    out_dir = tmp_path / "audio"
    _create_manifest(manifest_path)

    first = run_tts_pipeline(manifest_path, out_dir, engine_name="dummy")
    for line in first.scenes[0].lines:
        assert line.status == "generated"
        assert line.attempts == 1
        assert line.audio_path is not None
        wav_path = Path(line.audio_path)
        if not wav_path.is_absolute():
            wav_path = Path.cwd() / wav_path
        assert wav_path.exists()
        assert wav_path.stat().st_size > 1000

    # Second run must skip all lines without incrementing attempts
    second = run_tts_pipeline(manifest_path, out_dir, engine_name="dummy")
    for line in second.scenes[0].lines:
        assert line.status == "generated"
        assert line.attempts == 1


def test_crash_recovery_regenerates_only_missing_wav(tmp_path: Path):
    manifest_path = tmp_path / "manifest.json"
    out_dir = tmp_path / "audio"
    _create_manifest(manifest_path)

    run_tts_pipeline(manifest_path, out_dir, engine_name="dummy")

    # Simulate crash/deletion of line_002 WAV
    missing_wav = out_dir / "scene_001" / "line_002.wav"
    assert missing_wav.exists()
    missing_wav.unlink()

    recovered = run_tts_pipeline(manifest_path, out_dir, engine_name="dummy")
    lines = recovered.scenes[0].lines

    assert missing_wav.exists()
    assert lines[0].attempts == 1
    assert lines[1].attempts == 2
    assert lines[2].attempts == 1
