from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

from huggingface_hub import HfApi


def _get_hf_api() -> HfApi:
    token = os.environ.get("HF_TOKEN") or None
    return HfApi(token=token)


def check_hf_auth() -> Optional[str]:
    """Return the authenticated Hugging Face username, or None if not authenticated."""
    api = _get_hf_api()
    try:
        info = api.whoami()
    except Exception:
        return None
    if isinstance(info, dict):
        return str(info.get("name") or info.get("fullname") or "") or None
    return None


def deploy_space(
    space_name: str = "OpenAudioDrama-Studio",
    deploy_dir: Path = Path("workspace/hf_space_deploy"),
) -> str:
    """Create (if needed) and upload the standalone HF Space folder."""
    deploy_dir = Path(deploy_dir)
    if not deploy_dir.exists() or not (deploy_dir / "app.py").exists():
        raise FileNotFoundError(
            f"Deploy folder {deploy_dir} is missing app.py. "
            "Run `python -m hf_space.prepare_space` first."
        )

    api = _get_hf_api()
    info = api.whoami()
    username = info.get("name") if isinstance(info, dict) else None
    if not username:
        raise RuntimeError(
            "Not authenticated with Hugging Face. Set HF_TOKEN (write access) or login first."
        )

    repo_id = f"{username}/{space_name}"
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
        private=False,
    )
    api.upload_folder(
        folder_path=str(deploy_dir),
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy OpenAudioDrama Studio v1.0.0",
    )
    live_url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"[HF DEPLOY] Live Space URL: {live_url}")
    return live_url


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deploy OpenAudioDrama Studio to Hugging Face Spaces."
    )
    parser.add_argument(
        "--space-name",
        default="OpenAudioDrama-Studio",
        help="Target Hugging Face Space name (default: OpenAudioDrama-Studio)",
    )
    parser.add_argument(
        "--deploy-dir",
        type=Path,
        default=Path("workspace/hf_space_deploy"),
        help="Path to standalone deploy folder (default: workspace/hf_space_deploy)",
    )
    parser.add_argument(
        "--check-auth-only",
        action="store_true",
        help="Check Hugging Face authentication non-interactively and exit",
    )
    args = parser.parse_args(argv)

    if args.check_auth_only:
        username = check_hf_auth()
        if username:
            print(f"[HF AUTH] Authenticated as: {username}")
            return 0
        print("[HF AUTH] Not authenticated (no valid HF_TOKEN or cached login).")
        return 1

    deploy_space(space_name=args.space_name, deploy_dir=args.deploy_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
