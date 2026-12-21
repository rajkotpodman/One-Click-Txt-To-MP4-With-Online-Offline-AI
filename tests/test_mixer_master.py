import subprocess
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf

from openaudiodrama.audio.acestep_bgm import AceStepBGMEngine
from openaudiodrama.audio.bgm_engine import ProceduralAmbientBGMEngine, get_bgm_engine
from openaudiodrama.audio.ffmpeg_utils import get_ffmpeg_bin, verify_ffmpeg_capabilities
from openaudiodrama.audio.mixer_master import mix_and_master
from openaudiodrama.qc.text_norm import normalize_for_wer
from openaudiodrama.schema import DialogueLine, Scene, StoryManifest
from openaudiodrama.tts.base import DummyTTSEngine


def test_normalize_for_wer_currency_and_punctuation():
    a = normalize_for_wer("$50,000 — wait, $50,000 is missing!")
    b = normalize_for_wer("50,000 dollars wait 50000 dollars is missing")
    c = normalize_for_wer("$50,000. Wait, $50,000 is missing.")
    d = normalize_for_wer("Fifty thousand dollars... wait, $50,000 is missing!")

    assert jiwer.wer(a, b) == 0.0
    assert jiwer.wer(a, c) == 0.0
    assert jiwer.wer(d, c) == 0.0


def test_ffmpeg_resolver_and_capabilities():
    ffmpeg_bin = get_ffmpeg_bin()
    assert Path(ffmpeg_bin).exists()
    caps = verify_ffmpeg_capabilities()
    assert caps["sidechaincompress"] is True
    assert caps["loudnorm"] is True
    assert caps["aac"] is True
    assert caps["libmp3lame"] is True


def test_procedural_bgm_engine_writes_stereo_wav(tmp_path: Path):
    bgm_path = tmp_path / "bgm.wav"
    engine = ProceduralAmbientBGMEngine()
    out = engine.generate_bgm("melancholic slow piano", duration_sec=3.0, output_path=bgm_path)

    assert out.exists()
    info = sf.info(str(out))
    assert info.samplerate == 48000
    assert info.channels == 2
    assert 2.9 <= info.duration <= 3.1


def test_mix_and_master_and_sidechain_ducking(tmp_path: Path):
    tts = DummyTTSEngine()
    audio_dir = tmp_path / "audio"

    wav1 = audio_dir / "scene_001" / "line_001.wav"
    wav2 = audio_dir / "scene_002" / "line_002.wav"
    tts.synthesize("First scene line.", "narrator", "neutral", wav1)
    tts.synthesize("Second scene line.", "elena", "tense", wav2)

    manifest = StoryManifest(
        project_name="Ducking Test",
        scenes=[
            Scene(
                scene_id="scene_001",
                chapter=1,
                title="Rain",
                bgm_mood="melancholic slow piano",
                lines=[
                    DialogueLine(
                        id="line_001",
                        speaker="narrator",
                        text="First scene line.",
                        pause_after_ms=1200,
                        status="verified",
                        audio_path=str(wav1),
                    )
                ],
            ),
            Scene(
                scene_id="scene_002",
                chapter=2,
                title="Corridor",
                bgm_mood="tense dark ambient strings",
                lines=[
                    DialogueLine(
                        id="line_002",
                        speaker="elena",
                        text="Second scene line.",
                        pause_after_ms=1200,
                        status="verified",
                        audio_path=str(wav2),
                    )
                ],
            ),
        ],
    )
    manifest_path = tmp_path / "manifest.json"
    manifest.save(manifest_path)

    out_dir = tmp_path / "final"
    summary = mix_and_master(manifest_path, out_dir, bgm_engine_name="procedural")

    assert summary["chapters"] == 2
    assert Path(summary["mp3_path"]).exists()
    assert Path(summary["m4b_path"]).exists()
    assert Path(summary["srt_path"]).exists()
    assert summary["mp3_bytes"] > 1000
    assert summary["m4b_bytes"] > 1000

    # Verify FFmpeg sidechaincompress measurably ducks BGM during speech
    ffmpeg_bin = get_ffmpeg_bin()
    sr = 48000
    voice_probe = tmp_path / "probe_voice.wav"
    bgm_probe = tmp_path / "probe_bgm.wav"
    ducked_probe = tmp_path / "probe_ducked.wav"

    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    voice_sig = np.zeros_like(t)
    voice_sig[:sr] = 0.4 * np.sin(2.0 * np.pi * 220.0 * t[:sr])  # Speech in 0..1s, silence 1..2s
    bgm_sig = np.stack(
        [0.15 * np.sin(2.0 * np.pi * 110.0 * t), 0.15 * np.sin(2.0 * np.pi * 110.0 * t)],
        axis=-1,
    )
    sf.write(str(voice_probe), voice_sig, sr, subtype="PCM_16")
    sf.write(str(bgm_probe), bgm_sig, sr, subtype="PCM_16")

    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(bgm_probe),
            "-i",
            str(voice_probe),
            "-filter_complex",
            "[1:a]aformat=channel_layouts=stereo[v];"
            "[0:a][v]sidechaincompress=threshold=0.02:ratio=6:attack=40:release=450[out]",
            "-map",
            "[out]",
            str(ducked_probe),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    ducked, _ = sf.read(str(ducked_probe), dtype="float32")
    assert ducked.shape[0] > int(1.2 * sr)
    rms_during_speech = float(np.sqrt(np.mean(ducked[int(0.2 * sr) : int(0.8 * sr)] ** 2)))
    pause_end = ducked.shape[0]
    pause_start = max(int(1.2 * sr), pause_end - int(0.3 * sr))
    rms_during_pause = float(np.sqrt(np.mean(ducked[pause_start:pause_end] ** 2)))
    assert rms_during_speech < rms_during_pause * 0.6


def test_acestep_engine_selection_lora_forwarding_and_safe_fallback(
    tmp_path: Path, monkeypatch, capsys
):
    selected = get_bgm_engine("acestep_gpu")
    assert isinstance(selected, AceStepBGMEngine)

    # 1. Graceful fallback when GPU/ACE-Step deps are unavailable
    fallback_wav = tmp_path / "fallback.wav"
    out = selected.generate_bgm("melancholic slow piano", duration_sec=2.0, output_path=fallback_wav, lora=None, seed=7)
    assert out == fallback_wav
    assert fallback_wav.exists()
    info = sf.info(str(fallback_wav))
    assert info.samplerate == 48000
    assert info.channels == 2
    assert "Falling back to ProceduralAmbientBGMEngine" in capsys.readouterr().out

    # 2. Fake pipeline + fake torch to verify lora=None vs lora forwarding
    import sys
    import types

    calls = {"load_lora": [], "pipe_calls": []}

    class _FakePipe:
        def load_lora(self, lora_path: str) -> None:
            calls["load_lora"].append(lora_path)

        def __call__(self, **kwargs):
            calls["pipe_calls"].append(kwargs)
            return np.zeros((2, 48000), dtype=np.float32)

    fake_torch = types.SimpleNamespace(
        manual_seed=lambda s: None,
        cuda=types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda s: None),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    engine = AceStepBGMEngine()
    engine._pipeline = _FakePipe()

    base_wav = tmp_path / "base.wav"
    engine.generate_bgm("warm ambient", 20.0, base_wav, lora=None, seed=11)
    assert calls["load_lora"] == []
    assert calls["pipe_calls"][-1]["manual_seeds"] == [11]

    lora_wav = tmp_path / "lora.wav"
    engine.generate_bgm(
        "melancholic",
        20.0,
        lora_wav,
        lora="rajkotpodman/acestep-1.5-custom-lora-sad-english-song",
        seed=12,
    )
    assert calls["load_lora"] == ["rajkotpodman/acestep-1.5-custom-lora-sad-english-song"]
    assert calls["pipe_calls"][-1]["manual_seeds"] == [12]
