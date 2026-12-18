from __future__ import annotations

import argparse
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from openaudiodrama.schema import StoryManifest

_NOTEBOOK_SRC = Path(__file__).resolve().parent / "openaudiodrama_t4_worker.ipynb"
_WORKER_SRC = Path(__file__).resolve().parent / "render_on_kaggle.py"


def _sanitize_slug(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9-]+", "-", raw.strip().lower()).strip("-")
    return cleaned or fallback


def prepare_kaggle_bundle(
    manifest_path: Path,
    out_dir: Path,
    kaggle_username: str = "YOUR_KAGGLE_USERNAME",
    kernel_slug: Optional[str] = None,
    enable_gpu: bool = True,
) -> Dict[str, object]:
    """Build a Kaggle ToS-compliant batch handoff bundle (NO tunneling or credential reading)."""
    manifest_path = Path(manifest_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = StoryManifest.load(manifest_path)
    safe_user = _sanitize_slug(kaggle_username, "your-kaggle-username")
    default_slug = f"openaudiodrama-{manifest.project_name}"
    safe_slug = _sanitize_slug(kernel_slug or default_slug, "openaudiodrama-worker")

    dest_manifest = out_dir / "story_manifest.json"
    dest_notebook = out_dir / "openaudiodrama_t4_worker.ipynb"
    dest_worker = out_dir / "render_on_kaggle.py"
    dest_meta = out_dir / "kernel-metadata.json"
    dest_zip = out_dir / "kaggle_bundle.zip"

    shutil.copy2(manifest_path, dest_manifest)
    shutil.copy2(_NOTEBOOK_SRC, dest_notebook)
    shutil.copy2(_WORKER_SRC, dest_worker)

    kernel_id = f"{safe_user}/{safe_slug}"
    metadata = {
        "id": kernel_id,
        "title": f"OpenAudioDrama T4 Studio ({safe_slug})",
        "code_file": "openaudiodrama_t4_worker.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": bool(enable_gpu),
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    dest_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in (dest_manifest, dest_notebook, dest_worker, dest_meta):
            zf.write(file_path, arcname=file_path.name)

    push_cmd = f'kaggle kernels push -p "{out_dir.as_posix()}"'
    output_cmd = f'kaggle kernels output {kernel_id} -p "{(out_dir / "kaggle_outputs").as_posix()}"'

    return {
        "out_dir": str(out_dir),
        "kernel_id": kernel_id,
        "bundle_zip": str(dest_zip),
        "metadata_path": str(dest_meta),
        "push_cmd": push_cmd,
        "output_cmd": output_cmd,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build an official Kaggle T4 batch handoff bundle."
    )
    parser.add_argument("manifest_path", type=Path, help="Path to story_manifest.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output bundle directory")
    parser.add_argument(
        "--username",
        default="YOUR_KAGGLE_USERNAME",
        help="Kaggle username (sanitized to alphanumeric + hyphen)",
    )
    parser.add_argument("--slug", default=None, help="Optional Kaggle kernel slug")
    args = parser.parse_args(argv)

    result = prepare_kaggle_bundle(
        manifest_path=args.manifest_path,
        out_dir=args.out_dir,
        kaggle_username=args.username,
        kernel_slug=args.slug,
    )
    print(f"[BRIDGE] Bundle ready -> {result['bundle_zip']}")
    print(f"[BRIDGE] Push:   {result['push_cmd']}")
    print(f"[BRIDGE] Output: {result['output_cmd']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
