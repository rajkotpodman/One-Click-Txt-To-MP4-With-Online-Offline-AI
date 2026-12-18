from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import List, Optional


def build_deploy_folder(
    out_dir: Optional[Path] = None,
    mode: str = "static",
) -> Path:
    """Build a standalone Hugging Face Spaces deploy folder ('static' or 'gradio')."""
    normalized_mode = mode.strip().lower()
    if normalized_mode not in {"static", "gradio"}:
        raise ValueError(f"Unsupported Space mode: {mode!r}")

    if out_dir is None:
        out_dir = Path(
            "workspace/hf_static_deploy"
            if normalized_mode == "static"
            else "workspace/hf_space_deploy"
        )
    else:
        out_dir = Path(out_dir)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root = Path.cwd()
    hf_dir = root / "hf_space"

    if normalized_mode == "static":
        static_dir = hf_dir / "static_site"
        shutil.copy2(static_dir / "README.md", out_dir / "README.md")
        shutil.copy2(static_dir / "index.html", out_dir / "index.html")

        audio_dest = out_dir / "audio"
        audio_dest.mkdir(parents=True, exist_ok=True)
        for fname in (
            "demo_before_voice.mp3",
            "demo_after_audiodrama.mp3",
            "demo_story_hi.mp3",
            "demo_story_gu.mp3",
            "demo_story.srt",
        ):
            src_file = root / "samples" / "audio" / fname
            if src_file.exists():
                shutil.copy2(src_file, audio_dest / fname)
        return out_dir

    # Gradio mode
    for fname in ("app.py", "README.md", "requirements.txt"):
        shutil.copy2(hf_dir / fname, out_dir / fname)

    shutil.copytree(
        root / "openaudiodrama",
        out_dir / "openaudiodrama",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    samples_dest = out_dir / "samples"
    samples_dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "samples" / "demo_story.txt", samples_dest / "demo_story.txt")
    return out_dir


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package standalone Hugging Face Space deployment directory."
    )
    parser.add_argument(
        "--mode",
        choices=["static", "gradio"],
        default="static",
        help="Space SDK mode (default: static)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Target deploy directory (defaults to workspace/hf_static_deploy or workspace/hf_space_deploy)",
    )
    args = parser.parse_args(argv)
    dest = build_deploy_folder(out_dir=args.out_dir, mode=args.mode)
    print(f"[HF SPACE] Standalone {args.mode} deploy folder ready -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
