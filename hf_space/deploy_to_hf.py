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
    deploy_dir: Optional[Path] = None,
    mode: str = "static",
) -> str:
    """Create (if needed) and upload the standalone HF Space folder."""
    normalized_mode = mode.strip().lower()
    if normalized_mode not in {"static", "gradio"}:
        raise ValueError(f"Unsupported Space mode: {mode!r}")

    if deploy_dir is None:
        deploy_dir = Path(
            "workspace/hf_static_deploy"
            if normalized_mode == "static"
            else "workspace/hf_space_deploy"
        )
    else:
        deploy_dir = Path(deploy_dir)

    required_file = "index.html" if normalized_mode == "static" else "app.py"
    if not deploy_dir.exists() or not (deploy_dir / required_file).exists():
        raise FileNotFoundError(
            f"Deploy folder {deploy_dir} is missing {required_file}. "
            f"Run `python -m hf_space.prepare_space --mode {normalized_mode}` first."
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
        space_sdk=normalized_mode,
        exist_ok=True,
        private=False,
    )
    api.upload_folder(
        folder_path=str(deploy_dir),
        repo_id=repo_id,
        repo_type="space",
        commit_message=f"Deploy OpenAudioDrama Studio v1.0.0 ({normalized_mode})",
    )
    live_url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"[HF DEPLOY] Live Space URL: {live_url}")
    return live_url


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deploy OpenAudioDrama Studio to Hugging Face Spaces."
    )
    parser.add_argument(
        "--mode",
        choices=["static", "gradio"],
        default="static",
        help="Space SDK mode (default: static)",
    )
    parser.add_argument(
        "--space-name",
        default="OpenAudioDrama-Studio",
        help="Target Hugging Face Space name (default: OpenAudioDrama-Studio)",
    )
    parser.add_argument(
        "--deploy-dir",
        type=Path,
        default=None,
        help="Path to standalone deploy folder",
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

    deploy_space(
        space_name=args.space_name,
        deploy_dir=args.deploy_dir,
        mode=args.mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
