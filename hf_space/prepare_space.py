from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import List, Optional


def build_deploy_folder(out_dir: Path = Path("workspace/hf_space_deploy")) -> Path:
    """Build a standalone Hugging Face Spaces deploy folder with zero import errors."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root = Path.cwd()
    hf_dir = root / "hf_space"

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
        "--out-dir",
        type=Path,
        default=Path("workspace/hf_space_deploy"),
        help="Target deploy directory",
    )
    args = parser.parse_args(argv)
    dest = build_deploy_folder(args.out_dir)
    print(f"[HF SPACE] Standalone deploy folder ready -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
