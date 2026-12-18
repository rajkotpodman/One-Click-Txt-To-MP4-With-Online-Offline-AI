from pathlib import Path

import numpy as np
import soundfile as sf

from openaudiodrama.audio.bgm_engine import ProceduralAmbientBGMEngine
from openaudiodrama.plugins.language_plugin import (
    LANGUAGE_PLUGINS,
    build_story_manifest,
    get_language_plugin,
)
from openaudiodrama.schema import StoryManifest
from openaudiodrama.tts.voxcpm2_engine import VoxCPM2GPUEngine


def test_language_plugin_known_and_unknown_fallback():
    for code in ("en", "hi", "gu", "mr", "ta", "te", "bn", "es", "fr", "de", "ja", "ko", "zh", "ar"):
        assert code in LANGUAGE_PLUGINS

    en = get_language_plugin("en")
    hi = get_language_plugin("hi-IN")
    gu = get_language_plugin("gu")
    ar = get_language_plugin("ar")
    unknown = get_language_plugin("sw")

    assert en.default_tts_engine == "kokoro_cpu"
    assert hi.code == "hi" and hi.whisper_lang == "hi" and hi.default_tts_engine == "voxcpm2_gpu"
    assert gu.code == "gu" and gu.name == "Gujarati"
    assert ar.rtl is True
    assert unknown.code == "sw" and unknown.whisper_lang == "sw" and unknown.default_tts_engine == "voxcpm2_gpu"


def test_build_story_manifest_validates_against_schema():
    raw_dict = build_story_manifest(
        project_name="Monsoon Mystery",
        language="hi",
        scenes=[
            {
                "title": "Barish Ki Raat",
                "bgm_mood": "melancholic rain",
                "lines": [
                    {"speaker": "narrator", "emotion": "sad", "text": "Raat gehri thi."},
                    {"speaker": "elena", "emotion": "tense", "text": "Darwaza band hai!"},
                ],
            }
        ],
    )

    manifest = StoryManifest.model_validate(raw_dict)
    assert manifest.project_name == "Monsoon Mystery"
    assert manifest.language == "hi"
    assert manifest.tts_engine == "voxcpm2_gpu"
    assert len(manifest.scenes) == 1
    assert manifest.scenes[0].scene_id == "scene_001"
    assert manifest.scenes[0].lines[0].id == "line_001"
    assert manifest.scenes[0].lines[1].id == "line_002"


def test_voxcpm2_language_namespaced_anchors(tmp_path: Path):
    hi_wav = tmp_path / "hi_elena.wav"
    en_wav = tmp_path / "en_elena.wav"
    hi_wav.write_bytes(b"RIFF0000WAVEfmt ")
    en_wav.write_bytes(b"RIFF1111WAVEfmt ")
    (tmp_path / "hi_elena.txt").write_text("Namaste", encoding="utf-8")
    (tmp_path / "en_elena.txt").write_text("Hello", encoding="utf-8")

    engine = VoxCPM2GPUEngine(anchor_dir=tmp_path)
    w_hi, t_hi = engine._resolve_anchor("Elena", None, None, "fallback", language="hi")
    w_en, t_en = engine._resolve_anchor("Elena", None, None, "fallback", language="en")

    assert w_hi == hi_wav and t_hi == "Namaste"
    assert w_en == en_wav and t_en == "Hello"
    assert "hi_elena" in engine._speaker_anchors
    assert "en_elena" in engine._speaker_anchors


def test_hum_free_mood_bgm_outputs_valid_non_silent_audio(tmp_path: Path):
    engine = ProceduralAmbientBGMEngine()
    for mood in ("sad rain piano", "tense dark footsteps", "warm cinematic"):
        out = tmp_path / f"{mood.replace(' ', '_')}.wav"
        engine.generate_bgm(mood=mood, duration_sec=3.0, output_path=out, seed=42)
        assert out.exists()
        audio, sr = sf.read(str(out), dtype="float32")
        assert sr == 48000
        assert audio.ndim == 2 and audio.shape[1] == 2
        assert not np.isnan(audio).any()
        assert float(np.sqrt(np.mean(audio ** 2))) > 0.01
