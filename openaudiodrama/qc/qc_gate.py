from __future__ import annotations

import argparse
import os
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Sequence

import jiwer
import numpy as np
import soundfile as sf

from openaudiodrama.plugins.language_plugin import get_language_plugin
from openaudiodrama.qc.text_norm import normalize_for_wer
from openaudiodrama.schema import StoryManifest
from openaudiodrama.tts.base import BaseTTSEngine, DummyTTSEngine
from openaudiodrama.tts.kokoro_engine import KokoroCPUEngine

_MIN_AUDIO_DURATION_SEC = 0.25
_RETRY_SPEED_MULTIPLIERS = (0.94, 0.90, 1.04)


class BaseTranscriber(ABC):
    """Abstract base class for ASR verification backends."""

    @abstractmethod
    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> str:
        """Transcribe an audio file and return its text."""


class DummyTranscriber(BaseTranscriber):
    """Deterministic scripted transcriber for zero-download CI tests."""

    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = list(responses)
        self._index = 0

    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> str:
        if not self._responses:
            return ""
        idx = min(self._index, len(self._responses) - 1)
        self._index += 1
        return self._responses[idx]


class FasterWhisperTranscriber(BaseTranscriber):
    """Lightweight CPU transcriber using faster-whisper base.en int8."""

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        language: Optional[str] = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.language = language
        self._model = None

    def _get_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
            )
        return self._model

    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> str:
        model = self._get_model()
        audio_16k = _load_audio_16k_mono(audio_path)
        active_lang = language or self.language
        if active_lang:
            whisper_lang = get_language_plugin(active_lang).whisper_lang
            segments, _ = model.transcribe(audio_16k, vad_filter=True, language=whisper_lang)
        else:
            segments, _ = model.transcribe(audio_16k, vad_filter=True)
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


def _load_audio_16k_mono(audio_path: Path, target_sr: int = 16000) -> np.ndarray:
    """Decode audio via soundfile + linear resample to 16 kHz mono, bypassing PyAV."""
    audio, sr = sf.read(str(audio_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1).astype(np.float32)
    if sr != target_sr and audio.size > 0:
        new_len = max(1, int(round(audio.size * target_sr / sr)))
        old_x = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        new_x = np.linspace(0.0, 1.0, new_len, endpoint=False)
        audio = np.interp(new_x, old_x, audio).astype(np.float32)
    return audio


def _resolve_audio_path(audio_path: Optional[str]) -> Optional[Path]:
    if not audio_path:
        return None
    p = Path(audio_path)
    return p if p.is_absolute() else (Path.cwd() / p)


def _compute_wer_and_duration(
    ref_text: str,
    audio_path: Path,
    transcriber: BaseTranscriber,
    language: Optional[str] = None,
) -> tuple[float, float, str]:
    info = sf.info(str(audio_path))
    duration = float(info.duration)
    if duration <= _MIN_AUDIO_DURATION_SEC:
        return 1.0, duration, ""

    transcript = transcriber.transcribe(audio_path, language=language)
    ref_norm = normalize_for_wer(ref_text)
    hyp_norm = normalize_for_wer(transcript)

    if not ref_norm and not hyp_norm:
        wer_score = 0.0
    elif not ref_norm or not hyp_norm:
        wer_score = 1.0
    else:
        wer_score = float(jiwer.wer(ref_norm, hyp_norm))

    return wer_score, duration, transcript


def run_qc_pipeline(
    manifest_path: Path,
    out_dir: Path,
    tts_engine: Optional[BaseTTSEngine] = None,
    transcriber: Optional[BaseTranscriber] = None,
    wer_threshold: float = 0.18,
    max_retries: int = 3,
    include_failed: bool = False,
) -> StoryManifest:
    """Verify generated dialogue WAVs with ASR WER and auto-retry failing lines."""
    manifest_path = Path(manifest_path)
    out_dir = Path(out_dir)
    manifest = StoryManifest.load(manifest_path)
    active_transcriber = transcriber or FasterWhisperTranscriber()
    target_statuses = {"generated", "failed"} if include_failed else {"generated"}

    for scene in manifest.scenes:
        for line in scene.lines:
            if line.status not in target_statuses:
                continue
            audio_file = _resolve_audio_path(line.audio_path)
            if audio_file is None or not audio_file.exists():
                continue

            best_wer, _, best_transcript = _compute_wer_and_duration(
                line.text, audio_file, active_transcriber, language=manifest.language
            )
            best_is_original = True
            best_tmp_path: Optional[Path] = None
            temp_files: List[Path] = []

            if best_wer <= wer_threshold:
                line.status = "verified"
                line.wer = round(best_wer, 4)
                manifest.save(manifest_path)
                print(
                    f"[QC PASS] {scene.scene_id}/{line.id} "
                    f"wer={line.wer:.4f} | {best_transcript[:60]!r}"
                )
                continue

            if tts_engine is not None and max_retries > 0:
                try:
                    for retry_idx in range(max_retries):
                        mult = _RETRY_SPEED_MULTIPLIERS[
                            retry_idx % len(_RETRY_SPEED_MULTIPLIERS)
                        ]
                        seed = 42 + retry_idx + 1
                        retry_dir = out_dir / scene.scene_id
                        retry_dir.mkdir(parents=True, exist_ok=True)
                        with tempfile.NamedTemporaryFile(
                            dir=retry_dir,
                            prefix=f".{line.id}.retry{retry_idx + 1}.",
                            suffix=".wav",
                            delete=False,
                        ) as tmp_f:
                            tmp_wav = Path(tmp_f.name)
                        temp_files.append(tmp_wav)

                        tts_engine.synthesize(
                            text=line.text,
                            speaker=line.speaker,
                            emotion=line.emotion,
                            output_path=tmp_wav,
                            voice_design=line.voice_design,
                            seed=seed,
                            speed_multiplier=mult,
                        )
                        line.attempts += 1

                        retry_wer, _, retry_transcript = _compute_wer_and_duration(
                            line.text, tmp_wav, active_transcriber, language=manifest.language
                        )
                        print(
                            f"[QC RETRY] {scene.scene_id}/{line.id} "
                            f"attempt={line.attempts} mult={mult:.2f} "
                            f"wer={retry_wer:.4f} | {retry_transcript[:50]!r}"
                        )

                        if retry_wer < best_wer:
                            best_wer = retry_wer
                            best_transcript = retry_transcript
                            best_is_original = False
                            best_tmp_path = tmp_wav

                        if best_wer <= wer_threshold:
                            break

                    if not best_is_original and best_tmp_path is not None:
                        os.replace(best_tmp_path, audio_file)
                except Exception as exc:
                    print(f"[QC WARN] {scene.scene_id}/{line.id} retry error: {exc}")
                finally:
                    for tmp_wav in temp_files:
                        if tmp_wav != best_tmp_path or best_is_original:
                            tmp_wav.unlink(missing_ok=True)

            line.wer = round(best_wer, 4)
            if best_wer <= wer_threshold:
                line.status = "verified"
                manifest.save(manifest_path)
                print(
                    f"[QC PASS] {scene.scene_id}/{line.id} "
                    f"wer={line.wer:.4f} | {best_transcript[:60]!r}"
                )
            else:
                line.status = "failed"
                manifest.save(manifest_path)
                print(
                    f"[QC FAIL] {scene.scene_id}/{line.id} "
                    f"wer={line.wer:.4f} | {best_transcript[:60]!r}"
                )

    return manifest


def _build_tts_engine(name: str) -> BaseTTSEngine:
    normalized = name.strip().lower()
    if normalized == "kokoro_cpu":
        return KokoroCPUEngine()
    if normalized == "dummy":
        return DummyTTSEngine()
    raise ValueError(f"Unsupported TTS engine: {name!r}")


def _build_transcriber(name: str) -> BaseTranscriber:
    normalized = name.strip().lower()
    if normalized == "faster_whisper":
        return FasterWhisperTranscriber()
    if normalized == "dummy":
        return DummyTranscriber([""])
    raise ValueError(f"Unsupported transcriber: {name!r}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Whisper Auto-QC Gate with auto-retry on a StoryManifest."
    )
    parser.add_argument("manifest_path", type=Path, help="Path to StoryManifest JSON")
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for audio clips",
    )
    parser.add_argument(
        "--tts-engine",
        choices=["kokoro_cpu", "dummy"],
        default="kokoro_cpu",
        help="TTS engine for auto-retries (default: kokoro_cpu)",
    )
    parser.add_argument(
        "--transcriber",
        choices=["faster_whisper", "dummy"],
        default="faster_whisper",
        help="Transcriber backend (default: faster_whisper)",
    )
    parser.add_argument(
        "--wer-threshold",
        type=float,
        default=0.18,
        help="Maximum acceptable WER (default: 0.18)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum retry attempts per failing line (default: 3)",
    )
    parser.add_argument(
        "--include-failed",
        action="store_true",
        help="Re-evaluate previously failed lines in addition to generated lines",
    )
    args = parser.parse_args(argv)

    run_qc_pipeline(
        manifest_path=args.manifest_path,
        out_dir=args.out_dir,
        tts_engine=_build_tts_engine(args.tts_engine),
        transcriber=_build_transcriber(args.transcriber),
        wer_threshold=args.wer_threshold,
        max_retries=args.max_retries,
        include_failed=args.include_failed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
