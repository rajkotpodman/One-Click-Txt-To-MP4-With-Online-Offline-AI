from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, List, Optional

from openaudiodrama.audio.mixer_master import mix_and_master
from openaudiodrama.director import parse_script_to_manifest
from openaudiodrama.qc.qc_gate import (
    BaseTranscriber,
    DummyTranscriber,
    FasterWhisperTranscriber,
    run_qc_pipeline,
)
from openaudiodrama.schema import StoryManifest
from openaudiodrama.tts.base import BaseTTSEngine, DummyTTSEngine
from openaudiodrama.tts.kokoro_engine import KokoroCPUEngine
from openaudiodrama.tts.runner import run_tts_pipeline
from openaudiodrama.tts.voxcpm2_engine import VoxCPM2GPUEngine


def _build_tts(name: str) -> BaseTTSEngine:
    normalized = name.strip().lower()
    if normalized == "kokoro_cpu":
        return KokoroCPUEngine()
    if normalized == "voxcpm2_gpu":
        return VoxCPM2GPUEngine()
    if normalized == "dummy":
        return DummyTTSEngine()
    raise ValueError(f"Unsupported TTS engine: {name!r}")


def _build_transcriber(name: str, manifest: StoryManifest) -> BaseTranscriber:
    normalized = name.strip().lower()
    if normalized == "faster_whisper":
        return FasterWhisperTranscriber()
    if normalized == "dummy":
        expected = [
            line.text
            for scene in manifest.scenes
            for line in scene.lines
            if line.status == "generated"
        ]
        return DummyTranscriber(expected or [""])
    raise ValueError(f"Unsupported transcriber: {name!r}")


def _notify(progress_cb: Optional[Callable[[float, str], None]], frac: float, msg: str) -> None:
    if progress_cb is not None:
        progress_cb(frac, msg)


def run_full_pipeline(
    script_text: Optional[str] = None,
    script_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    work_dir: Path = Path("workspace/studio_run"),
    project_name: str = "audiodrama",
    tts_engine: str = "kokoro_cpu",
    bgm_engine: str = "procedural",
    run_qc: bool = True,
    transcriber_name: str = "faster_whisper",
    wer_threshold: float = 0.18,
    max_retries: int = 3,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, object]:
    """Orchestrate Director -> TTS -> Auto-QC -> Mixer & Master resume-safely."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    target_manifest = (
        Path(manifest_path) if manifest_path is not None else (work_dir / "story_manifest.json")
    )

    # Stage 1: Script Director
    _notify(progress_cb, 0.10, "Stage 1/4: Preparing story manifest...")
    if not target_manifest.exists():
        raw_text: Optional[str] = script_text
        if (raw_text is None or not raw_text.strip()) and script_path is not None:
            raw_text = Path(script_path).read_text(encoding="utf-8")
        if raw_text is None or not raw_text.strip():
            raise ValueError(
                "No existing manifest found and no script_text or script_path provided."
            )
        manifest = parse_script_to_manifest(raw_text, project_name=project_name)
        manifest.save(target_manifest)
    else:
        manifest = StoryManifest.load(target_manifest)

    # Stage 2: Resume-Safe TTS Runner
    _notify(progress_cb, 0.30, f"Stage 2/4: Synthesizing dialogue ({tts_engine})...")
    audio_dir = work_dir / "audio_lines"
    manifest = run_tts_pipeline(
        manifest_path=target_manifest,
        out_dir=audio_dir,
        engine_name=tts_engine,
    )

    # Stage 3: Whisper Auto-QC Gate
    if run_qc:
        _notify(progress_cb, 0.60, f"Stage 3/4: Running Auto-QC ({transcriber_name})...")
        tts_obj = _build_tts(tts_engine)
        transcriber_obj = _build_transcriber(transcriber_name, manifest)
        manifest = run_qc_pipeline(
            manifest_path=target_manifest,
            out_dir=audio_dir,
            tts_engine=tts_obj,
            transcriber=transcriber_obj,
            wer_threshold=wer_threshold,
            max_retries=max_retries,
        )
    else:
        _notify(progress_cb, 0.60, "Stage 3/4: Auto-QC skipped (--no-qc).")

    # Stage 4: Pause Sculptor + Sidechain Ducking + Mastering
    _notify(progress_cb, 0.80, f"Stage 4/4: Mixing BGM ({bgm_engine}) & mastering...")
    final_dir = work_dir / "final"
    mix_summary = mix_and_master(
        manifest_path=target_manifest,
        out_dir=final_dir,
        bgm_engine_name=bgm_engine,
        allow_unverified=not run_qc,
    )

    manifest = StoryManifest.load(target_manifest)
    qc_rows: List[List[object]] = []
    for scene in manifest.scenes:
        for line in scene.lines:
            preview = line.text if len(line.text) <= 80 else f"{line.text[:77]}..."
            qc_rows.append(
                [
                    scene.scene_id,
                    line.id,
                    line.speaker,
                    line.emotion,
                    line.status,
                    line.wer,
                    line.attempts,
                    preview,
                ]
            )

    srt_path = Path(str(mix_summary["srt_path"]))
    srt_preview = srt_path.read_text(encoding="utf-8")[:4000] if srt_path.exists() else ""

    _notify(progress_cb, 1.00, "Render complete.")
    return {
        "manifest_path": str(target_manifest),
        "voice_wav": str(mix_summary["voice_wav"]),
        "master_mp3": str(mix_summary["mp3_path"]),
        "master_m4b": str(mix_summary["m4b_path"]),
        "srt_path": str(srt_path),
        "duration_sec": float(mix_summary["duration_sec"]),
        "chapter_count": int(mix_summary["chapters"]),
        "qc_rows": qc_rows,
        "srt_preview": srt_preview,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the unified OpenAudioDrama pipeline end-to-end."
    )
    parser.add_argument("--script", type=Path, default=None, help="Path to .txt or .md script")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional existing manifest")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("workspace/studio_run"),
        help="Working directory for intermediate & final outputs",
    )
    parser.add_argument("--project-name", default="audiodrama", help="Project name")
    parser.add_argument(
        "--tts-engine",
        choices=["kokoro_cpu", "voxcpm2_gpu", "dummy"],
        default="kokoro_cpu",
        help="TTS engine (default: kokoro_cpu)",
    )
    parser.add_argument(
        "--bgm-engine",
        choices=["procedural", "acestep_gpu"],
        default="procedural",
        help="BGM engine (default: procedural)",
    )
    parser.add_argument("--no-qc", action="store_true", help="Skip Whisper Auto-QC gate")
    args = parser.parse_args(argv)

    result = run_full_pipeline(
        script_path=args.script,
        manifest_path=args.manifest,
        work_dir=args.work_dir,
        project_name=args.project_name,
        tts_engine=args.tts_engine,
        bgm_engine=args.bgm_engine,
        run_qc=not args.no_qc,
    )
    print(
        f"[PIPELINE] duration={result['duration_sec']}s chapters={result['chapter_count']} "
        f"mp3={result['master_mp3']} m4b={result['master_m4b']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
