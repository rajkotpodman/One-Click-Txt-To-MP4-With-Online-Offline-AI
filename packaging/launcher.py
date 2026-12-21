from __future__ import annotations

import os
import sys
import threading
import webbrowser
from pathlib import Path


def _configure_bundled_paths() -> None:
    bundle_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    os.environ["PATH"] = str(bundle_dir) + os.pathsep + os.environ.get("PATH", "")

    if sys.platform.startswith("win"):
        font = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "Nirmala.ttf"
        if not font.exists():
            print("[WARN] Nirmala.ttf not found; install Noto Sans Devanagari for Hindi captions.")


def main() -> int:
    _configure_bundled_paths()
    from app.studio_ui import build_ui

    demo = build_ui()
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:7860")).start()
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
