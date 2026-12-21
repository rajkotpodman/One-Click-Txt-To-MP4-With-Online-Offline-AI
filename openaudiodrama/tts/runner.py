from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import List, Optional

from openaudiodrama.schema import StoryManifest
from openaudiodrama.tts.azure_speech_engine import AzureSpeechTTSEngine
from openaudiodrama.tts.base import BaseTTSEngine, DummyTTSEngine
from openaudiodrama.tts.edge_tts_engine import EdgeTTSEngine
from openaudiodrama.tts.expressive_engine import (
    ExpressivePodcastTTSEngine,
    parse_fallback_chain,
)
from openaudiodrama.tts.google_cloud_engine import GoogleCloudTTSEngine
from openaudiodrama.tts.kokoro_engine import KokoroCPUEngine
from openaudiodrama.tts.voxcpm2_engine import VoxCPM2GPUEngine

_MIN_VALID_WAV_BYTES = 1000


def _build_engine(
    engine_name: str,
    language: str = "en",
    fallback_chain: Optional[List[str]] = None,
) -> BaseTTSEngine:
    normalized = engine_name.strip().lower()
    if normalized == "kokoro_cpu":
        return KokoroCPUEngine()
    if normalized == "voxcpm2_gpu":
        return VoxCPM2GPUEngine()
    if normalized == "google_cloud":
        return GoogleCloudTTSEngine(language=language)
    if normalized == "azure_speech":
        return AzureSpeechTTSEngine(language=language)
    if normalized == "edge_tts":
        return EdgeTTSEngine(language=language)
    if normalized in ("expressive", "auto"):
        return ExpressivePodcastTTSEngine(language=language, priority_chain=fallback_chain)
    if normalized == "dummy":
        return DummyTTSEngine()
    raise ValueError(f"Unsupported TTS engine: {engine_name!r}")


def _to_stored_path(path: Path) -> str:
    resolved = path.resolve()
    cwd = Path.cwd().resolve()
    try:
        return resolved.relative_to(cwd).as_posix()
    except ValueError:
        return resolved.as_posix()


def _resolve_existing_audio(audio_path: Optional[str]) -> Optional[Path]:
    if not audio_path:
        return None
    candidate = Path(audio_path)
    if candidate.is_absolute():
        return candidate
    return Path.cwd() / candidate


def run_tts_pipeline(
    manifest_path: Path,
    out_dir: Path,
    engine_name: str = "kokoro_cpu",
    limit: Optional[int] = None,
    force: bool = False,
    fallback_chain: Optional[List[str]] = None,
) -> StoryManifest:
    """Synthesize dialogue lines in a StoryManifest with crash-safe atomic resume."""
    manifest_path = Path(manifest_path)
    out_dir = Path(out_dir)
    manifest = StoryManifest.load(manifest_path)
    engine_cache: dict[str, BaseTTSEngine] = {}

    def get_engine_for(name: str) -> BaseTTSEngine:
        key = name.strip().lower()
        if key not in engine_cache:
            engine_cache[key] = _build_engine(
                key, language=manifest.language, fallback_chain=fallback_chain
            )
        return engine_cache[key]

    synthesized_count = 0
    stop_early = False

    for scene in manifest.scenes:
        for line in scene.lines:
            existing_file = _resolve_existing_audio(line.audio_path)
            if (
                not force
                and line.status in ("generated", "verified")
                and existing_file is not None
                and existing_file.exists()
                and existing_file.stat().st_size > _MIN_VALID_WAV_BYTES
            ):
                print(f"[SKIP] {scene.scene_id}/{line.id} -> {line.audio_path}")
                continue

            selected_engine_name = line.tts_engine or scene.tts_engine or engine_name
            engine = get_engine_for(selected_engine_name)
            target_path = out_dir / scene.scene_id / f"{line.id}.wav"
            synth_kwargs = {
                "text": line.text,
                "speaker": line.speaker,
                "emotion": line.emotion,
                "output_path": target_path,
                "voice_design": line.voice_design,
            }
            synth_params = inspect.signature(engine.synthesize).parameters
            if "speed_multiplier" in synth_params and scene.prosody_rate is not None:
                synth_kwargs["speed_multiplier"] = scene.prosody_rate
            if "pitch_hz" in synth_params and scene.prosody_pitch_hz is not None:
                synth_kwargs["pitch_hz"] = scene.prosody_pitch_hz
            engine.synthesize(**synth_kwargs)

            line.audio_path = _to_stored_path(target_path)
            line.status = "generated"
            line.attempts += 1
            manifest.save(manifest_path)

            print(
                f"[OK] {scene.scene_id}/{line.id} "
                f"({line.speaker}, {line.emotion}) -> {line.audio_path}"
            )

            synthesized_count += 1
            if limit is not None and synthesized_count >= limit:
                stop_early = True
                break

        if stop_early:
            break

    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the OpenAudioDrama resume-safe TTS pipeline on a StoryManifest."
    )
    parser.add_argument("manifest_path", type=Path, help="Path to StoryManifest JSON")
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for synthesized WAV files",
    )
    parser.add_argument(
        "--engine",
        choices=[
            "kokoro_cpu",
            "voxcpm2_gpu",
            "google_cloud",
            "azure_speech",
            "edge_tts",
            "expressive",
            "auto",
            "dummy",
        ],
        default="kokoro_cpu",
        help="TTS engine backend (default: kokoro_cpu)",
    )
    parser.add_argument(
        "--fallback-chain",
        default=None,
        help="Comma-separated priority chain for 'auto'/'expressive' (default: google_cloud,azure_speech,edge_tts)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of newly synthesized lines before stopping",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-synthesize lines even if valid WAV files already exist",
    )
    args = parser.parse_args(argv)

    run_tts_pipeline(
        manifest_path=args.manifest_path,
        out_dir=args.out_dir,
        engine_name=args.engine,
        limit=args.limit,
        force=args.force,
        fallback_chain=parse_fallback_chain(args.fallback_chain) if args.fallback_chain else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
