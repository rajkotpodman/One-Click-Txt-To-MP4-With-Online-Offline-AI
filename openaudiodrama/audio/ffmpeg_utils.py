from __future__ import annotations

import shutil
import subprocess
from typing import Dict


def get_ffmpeg_bin() -> str:
    """Resolve system ffmpeg or fall back to imageio-ffmpeg's bundled binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled:
            return bundled
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg binary not found in PATH and imageio-ffmpeg fallback failed."
        ) from exc

    raise RuntimeError(
        "FFmpeg binary not found. Install system ffmpeg or `pip install imageio-ffmpeg`."
    )


def verify_ffmpeg_capabilities() -> Dict[str, object]:
    """Verify FFmpeg version and required filters/encoders for mastering."""
    ffmpeg_bin = get_ffmpeg_bin()

    ver_proc = subprocess.run(
        [ffmpeg_bin, "-version"],
        capture_output=True,
        text=True,
        check=True,
    )
    first_line = ver_proc.stdout.splitlines()[0] if ver_proc.stdout else ""

    flt_proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=True,
    )
    enc_proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=True,
    )

    return {
        "ffmpeg_bin": ffmpeg_bin,
        "version": first_line,
        "sidechaincompress": "sidechaincompress" in flt_proc.stdout,
        "loudnorm": "loudnorm" in flt_proc.stdout,
        "aac": " aac " in enc_proc.stdout,
        "libmp3lame": "libmp3lame" in enc_proc.stdout,
    }
