from pathlib import Path

import numpy as np
import soundfile as sf

from openaudiodrama.audio.pause_sculptor import assemble_voice_track, sculpt_clip
from openaudiodrama.qc.qc_gate import (
    DummyTranscriber,
    FasterWhisperTranscriber,
    _load_audio_16k_mono,
    run_qc_pipeline,
)
from openaudiodrama.qc.text_norm import normalize_for_wer
from openaudiodrama.schema import DialogueLine, Scene, StoryManifest
from openaudiodrama.tts.base import DummyTTSEngine


def _write_dummy_manifest_with_wavs(tmp_path: Path, count: int = 1) -> tuple[Path, Path]:
    out_dir = tmp_path / "audio"
    engine = DummyTTSEngine()
    lines = []
    for idx in range(1, count + 1):
        wav_path = out_dir / "scene_001" / f"line_{idx:03d}.wav"
        engine.synthesize(
            text="Dr. Vance checked the ledger.",
            speaker="narrator",
            emotion="neutral",
            output_path=wav_path,
        )
        lines.append(
            DialogueLine(
                id=f"line_{idx:03d}",
                speaker="narrator",
                emotion="neutral",
                text="Dr. Vance checked the ledger.",
                pause_after_ms=450,
                status="generated",
                attempts=1,
                audio_path=str(wav_path),
            )
        )

    manifest = StoryManifest(
        project_name="qc_test",
        scenes=[
            Scene(
                scene_id="scene_001",
                chapter=1,
                title="Test Scene",
                bgm_mood="warm subtle cinematic ambient",
                lines=lines,
            )
        ],
    )
    manifest_path = tmp_path / "manifest.json"
    manifest.save(manifest_path)
    return manifest_path, out_dir


def test_normalize_for_wer():
    raw = "Dr. Vance met Mrs. Hale & Mr. Reed at St. Jude's at 11:45 PM for $50,000!"
    norm = normalize_for_wer(raw)
    assert norm == "doctor vance met missus hale mister reed at saint jude's at 11 45 pm for 50000 dollars"


def test_qc_gate_passes_clean_line_first_attempt(tmp_path: Path):
    manifest_path, out_dir = _write_dummy_manifest_with_wavs(tmp_path, count=1)
    transcriber = DummyTranscriber(["Doctor Vance checked the ledger."])

    result = run_qc_pipeline(
        manifest_path=manifest_path,
        out_dir=out_dir,
        tts_engine=DummyTTSEngine(),
        transcriber=transcriber,
    )
    line = result.scenes[0].lines[0]
    assert line.status == "verified"
    assert line.wer == 0.0
    assert line.attempts == 1


def test_qc_gate_auto_retries_and_keeps_lowest_wer(tmp_path: Path):
    manifest_path, out_dir = _write_dummy_manifest_with_wavs(tmp_path, count=1)
    # Call 1 (initial): terrible transcript (WER > 0.18)
    # Call 2 (retry 1): still bad (WER = 0.6)
    # Call 3 (retry 2): exact match (WER = 0.0) -> passes & stops retrying
    transcriber = DummyTranscriber(
        [
            "completely wrong words here",
            "doctor vance wrong wrong wrong",
            "Doctor Vance checked the ledger",
        ]
    )

    result = run_qc_pipeline(
        manifest_path=manifest_path,
        out_dir=out_dir,
        tts_engine=DummyTTSEngine(),
        transcriber=transcriber,
        wer_threshold=0.18,
        max_retries=3,
    )
    reloaded = StoryManifest.load(manifest_path)
    line = reloaded.scenes[0].lines[0]

    assert line.status == "verified"
    assert line.wer == 0.0
    assert line.attempts == 3  # 1 initial + 2 retries
    assert Path(line.audio_path).exists()


def test_qc_gate_marks_failed_when_all_retries_exceed_threshold(tmp_path: Path):
    manifest_path, out_dir = _write_dummy_manifest_with_wavs(tmp_path, count=1)
    transcriber = DummyTranscriber(
        [
            "totally wrong",
            "still wrong",
            "very wrong",
            "always wrong",
        ]
    )

    result = run_qc_pipeline(
        manifest_path=manifest_path,
        out_dir=out_dir,
        tts_engine=DummyTTSEngine(),
        transcriber=transcriber,
        wer_threshold=0.18,
        max_retries=3,
    )
    line = result.scenes[0].lines[0]
    assert line.status == "failed"
    assert line.wer is not None and line.wer > 0.18
    assert line.attempts == 4  # 1 initial + 3 retries


def test_sculpt_clip_and_assemble_voice_track(tmp_path: Path):
    sr = 24000
    lead_silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    t = np.linspace(0.0, 0.25, int(0.25 * sr), endpoint=False, dtype=np.float32)
    burst = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    long_gap = np.zeros(int(1.2 * sr), dtype=np.float32)
    trail_silence = np.zeros(int(0.5 * sr), dtype=np.float32)

    raw = np.concatenate([lead_silence, burst, long_gap, burst, trail_silence])
    sculpted = sculpt_clip(
        raw,
        sr=sr,
        max_internal_silence_ms=850,
        target_internal_silence_ms=320,
        fade_ms=20,
    )

    # Original is 2.70s; outer silence trimmed (~0.08s margin) + gap compressed (1.2s -> 0.32s)
    assert sculpted.size < int(1.1 * sr)

    # Now test assemble_voice_track with 2 verified lines
    manifest_path, out_dir = _write_dummy_manifest_with_wavs(tmp_path, count=2)
    manifest = StoryManifest.load(manifest_path)
    for line in manifest.scenes[0].lines:
        line.status = "verified"
    manifest.save(manifest_path)

    out_wav = tmp_path / "voice.wav"
    out_srt = tmp_path / "subtitles.srt"
    summary = assemble_voice_track(manifest_path, out_wav, out_srt)

    assert summary["lines_included"] == 2
    assert summary["duration_sec"] > 0.8
    assert out_wav.exists()
    assert out_srt.exists()

    info = sf.info(str(out_wav))
    assert info.samplerate == 24000
    assert info.channels == 1

    srt_text = out_srt.read_text(encoding="utf-8")
    assert "00:00:00,000 -->" in srt_text
    assert "[NARRATOR] Dr. Vance checked the ledger." in srt_text


def test_faster_whisper_transcriber_bypasses_pyav_with_16k_mono_array(tmp_path: Path):
    sr = 48000
    t = np.linspace(0.0, 0.5, int(0.5 * sr), endpoint=False, dtype=np.float32)
    stereo = np.stack([0.2 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=-1)
    wav_path = tmp_path / "stereo_48k.wav"
    sf.write(str(wav_path), stereo, sr, subtype="PCM_16")

    audio_16k = _load_audio_16k_mono(wav_path)
    assert audio_16k.ndim == 1
    assert audio_16k.dtype == np.float32
    assert audio_16k.size == 8000

    captured = {}

    class _FakeSeg:
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeModel:
        def transcribe(self, audio_input, vad_filter=True):
            captured["type"] = type(audio_input)
            captured["shape"] = getattr(audio_input, "shape", None)
            captured["vad_filter"] = vad_filter
            return [_FakeSeg("hello"), _FakeSeg("world")], None

    transcriber = FasterWhisperTranscriber()
    transcriber._model = _FakeModel()
    result = transcriber.transcribe(wav_path)

    assert result == "hello world"
    assert captured["type"] is np.ndarray
    assert captured["shape"] == (8000,)
    assert captured["vad_filter"] is True
