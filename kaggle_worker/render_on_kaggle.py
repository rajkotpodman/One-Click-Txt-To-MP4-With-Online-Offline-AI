from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path
from typing import List, Optional

from openaudiodrama.pipeline import run_full_pipeline
from openaudiodrama.schema import StoryManifest


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def render_on_kaggle(
    manifest_path: Path,
    work_dir: Path,
    tts_engine: str = "voxcpm2_gpu",
    bgm_engine: str = "acestep_gpu",
    lora_repo: Optional[str] = None,
    fallback_cpu: bool = True,
    run_qc: bool = True,
) -> Path:
    """Run the OpenAudioDrama pipeline on Kaggle T4 and package outputs into a ZIP."""
    manifest_path = Path(manifest_path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    cuda_available = _has_cuda()
    active_tts = tts_engine
    active_bgm = bgm_engine

    if not cuda_available:
        if fallback_cpu:
            if active_tts == "voxcpm2_gpu":
                print("[KAGGLE WORKER] CUDA not detected; falling back to kokoro_cpu.")
                active_tts = "kokoro_cpu"
            if active_bgm == "acestep_gpu":
                print("[KAGGLE WORKER] CUDA not detected; falling back to procedural BGM.")
                active_bgm = "procedural"
        else:
            raise RuntimeError("CUDA GPU not available and --no-fallback-cpu was specified.")

    # Copy manifest into work_dir for resume-safe execution
    working_manifest = work_dir / "story_manifest.json"
    if manifest_path.resolve() != working_manifest.resolve():
        shutil.copy2(manifest_path, working_manifest)

    manifest = StoryManifest.load(working_manifest)
    if lora_repo:
        for scene in manifest.scenes:
            if not scene.bgm_lora:
                scene.bgm_lora = lora_repo
        manifest.save(working_manifest)

    result = run_full_pipeline(
        manifest_path=working_manifest,
        work_dir=work_dir,
        project_name=manifest.project_name,
        tts_engine=active_tts,
        bgm_engine=active_bgm,
        run_qc=run_qc,
        transcriber_name="faster_whisper",
    )

    slug = manifest.project_name.strip().replace(" ", "_") or "audiodrama"
    zip_path = work_dir / f"{slug}_studio_output.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for key in ("master_mp3", "master_m4b", "srt_path", "manifest_path"):
            file_path = Path(str(result[key]))
            if file_path.exists():
                zf.write(file_path, arcname=file_path.name)

    print(f"[KAGGLE WORKER] Packaged studio output -> {zip_path} ({zip_path.stat().st_size} bytes)")
    return zip_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kaggle T4 Studio Worker for OpenAudioDrama."
    )
    parser.add_argument("manifest_path", type=Path, help="Input story_manifest.json")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/kaggle/working/audiodrama_out"),
        help="Working/output directory",
    )
    parser.add_argument(
        "--tts-engine",
        choices=["voxcpm2_gpu", "kokoro_cpu", "dummy"],
        default="voxcpm2_gpu",
    )
    parser.add_argument(
        "--bgm-engine",
        choices=["acestep_gpu", "procedural"],
        default="acestep_gpu",
    )
    parser.add_argument("--lora-repo", default=None, help="Optional ACE-Step LoRA repo/path")
    parser.add_argument(
        "--fallback-cpu",
        action="store_true",
        default=True,
        help="Gracefully fall back to CPU engines if CUDA is unavailable",
    )
    parser.add_argument("--no-qc", action="store_true", help="Skip Whisper Auto-QC")
    args = parser.parse_args(argv)

    render_on_kaggle(
        manifest_path=args.manifest_path,
        work_dir=args.work_dir,
        tts_engine=args.tts_engine,
        bgm_engine=args.bgm_engine,
        lora_repo=args.lora_repo,
        fallback_cpu=args.fallback_cpu,
        run_qc=not args.no_qc,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
