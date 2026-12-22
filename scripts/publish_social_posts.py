from __future__ import annotations

import argparse
import json
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional

REPO_URL = "https://github.com/rajkotpodman/open-txt-to-video-studio"
RELEASE_URL = "https://github.com/rajkotpodman/open-txt-to-video-studio/releases/tag/v1.0.3"
WHATSAPP_PRO_URL = "https://wa.me/919898048483"
WHATSAPP_STORE_URL = "https://wa.me/c/919898048483"

DEFAULT_MP4 = Path("workspace/jig2_shorts_karaoke.mp4")
DEFAULT_COVER = Path("workspace/jig2_preview_frame_10s.png")
DEFAULT_QUEUE_PATH = Path("workspace/social_publish/post_queue.json")
DEFAULT_LOG_PATH = Path("workspace/social_publish/published_log.json")


def build_post_queue(
    mp4_path: Path = DEFAULT_MP4,
    cover_path: Path = DEFAULT_COVER,
) -> Dict[str, object]:
    """Generate platform-tailored social launch copy (zero secrets)."""
    return {
        "project": "Open Txt-to-Video Studio",
        "version": "v1.0.3",
        "repo_url": REPO_URL,
        "release_url": RELEASE_URL,
        "media": {
            "mp4_path": str(mp4_path.as_posix()),
            "mp4_exists": mp4_path.exists(),
            "cover_frame_path": str(cover_path.as_posix()),
            "cover_exists": cover_path.exists(),
        },
        "platforms": {
            "facebook": {
                "compose_url": "https://www.facebook.com/",
                "format": "Page / Reels / Post (native MP4 upload)",
                "media_file": str(mp4_path.as_posix()),
                "caption": (
                    "क्या कोई साधारण .txt फ़ाइल सीधे प्रोफेशनल हिंदी पॉडकास्ट और Shorts/Reels वीडियो बन सकती है? 🎙️🎬\n\n"
                    "पेश है Open Txt-to-Video Studio v1.0.3 (MIT Open Source) — अब बिना किसी पेड TTS बिल के:\n"
                    "• Groq फ्री टियर से नेचुरल हिंदी स्क्रिप्ट एक्सपेंशन\n"
                    "• hi-IN-SwaraNeural (edge_tts) + हम-फ्री मूड BGM (-16 LUFS)\n"
                    "• 1080x1920 ब्लैक-स्क्रीन व्हाइट-टू-येलो ऑटो-स्क्रॉलिंग कराओके MP4\n\n"
                    f"डाउनलोड (Windows / Linux / macOS): {RELEASE_URL}\n"
                    f"Pro सेटअप / अपॉइंटमेंट: {WHATSAPP_PRO_URL}\n"
                    f"डिजिटल स्टोर: {WHATSAPP_STORE_URL}\n\n"
                    "#OpenSource #HindiAI #TextToVideo #PodcastStudio #ReelsIndia #ShortsCreator #FFmpeg"
                ),
                "hashtags_count": 7,
            },
            "instagram": {
                "compose_url": "https://www.instagram.com/",
                "format": "Reels",
                "media_file": str(mp4_path.as_posix()),
                "cover_frame_suggestion": str(cover_path.as_posix()),
                "caption": (
                    "Plain .txt ➜ Mastered Hindi Podcast + 1080x1920 Karaoke Reel! 🎙️✨\n"
                    "Open Txt-to-Video Studio v1.0.3 (100% Free & MIT Open Source) — link in bio / GitHub:\n"
                    f"{RELEASE_URL}\n\n"
                    "#OpenSource #HindiReels #AIContentCreator #TextToVideo #PodcastIndia #YouTubeShorts "
                    "#ReelsMaker #FFmpeg #PythonAI #CreatorTools #AudioDrama"
                ),
                "hashtags_count": 11,
            },
            "x_twitter": {
                "compose_url": "https://x.com/compose/post",
                "format": "3-Post Thread",
                "media_file": str(mp4_path.as_posix()),
                "thread": [
                    (
                        "1/3 Just released Open Txt-to-Video Studio v1.0.3 (MIT)! 🎙️🎬\n\n"
                        "Turn any plain .txt script into a -16 LUFS mastered Hindi/multilingual podcast "
                        "+ 1080x1920 white-to-yellow auto-scrolling karaoke Shorts MP4 — 100% locally.\n\n"
                        f"Release & installers: {RELEASE_URL}"
                    ),
                    (
                        "2/3 Zero-billing architecture out of the box:\n"
                        "• LLM: Groq free tier (openai/gpt-oss-120b -> llama-3.3-70b-versatile) or Gemini (AIza)\n"
                        "• TTS: edge_tts (hi-IN-SwaraNeural) default + optional Google Cloud / Azure\n"
                        "• Audio/Video: Hum-free mood BGM, FFmpeg sidechain ducking, standalone Win/Mac/Linux installers"
                    ),
                    (
                        "3/3 Keys stay strictly local in ~/.openaudiodrama/credentials.json (never in the repo).\n\n"
                        f"Star or try it on GitHub: {REPO_URL}\n"
                        "#OpenSource #Python #FFmpeg #AI #YouTubeShorts"
                    ),
                ],
            },
            "linkedin": {
                "compose_url": "https://www.linkedin.com/feed/",
                "format": "Professional Post",
                "media_file": str(mp4_path.as_posix()),
                "text": (
                    "Excited to share Open Txt-to-Video Studio v1.0.3 (MIT Licensed) — an open-source, "
                    "local-first studio built with Python, Gradio, and FFmpeg.\n\n"
                    "It converts any plain .txt script into a -16 LUFS mastered podcast and a 1080x1920 "
                    "30fps karaoke Shorts/Reels MP4 with zero mandatory cloud TTS billing:\n"
                    "• LLM Script Expansion: Groq free tier (openai/gpt-oss-120b -> llama-3.3-70b-versatile) or Gemini (AIza)\n"
                    "• 3-Engine TTS Routing: edge_tts (hi-IN-SwaraNeural) default + optional Google Cloud Chirp 3 HD & Azure SSML\n"
                    "• Audio Mastering: Hum-free procedural mood BGM + FFmpeg sidechaincompress auto-ducking\n"
                    "• Cross-Platform Installers: Standalone Windows .exe, Linux .AppImage, and macOS .zip with SHA256SUMS.txt\n\n"
                    f"GitHub & Releases: {RELEASE_URL}\n\n"
                    "#OpenSource #Python #FFmpeg #Gradio #TTS #AudioEngineering #CreatorTools #HindiAI"
                ),
            },
            "reddit": {
                "subreddits": [
                    {
                        "subreddit": "r/selfhosted",
                        "compose_url": "https://www.reddit.com/r/selfhosted/submit",
                        "title": "Open Txt-to-Video Studio v1.0.3 (MIT): Local Python/Gradio/FFmpeg studio that turns .txt scripts into -16 LUFS podcasts & 1080x1920 karaoke MP4s",
                    },
                    {
                        "subreddit": "r/LocalLLaMA",
                        "compose_url": "https://www.reddit.com/r/LocalLLaMA/submit",
                        "title": "Open Txt-to-Video Studio v1.0.3 (MIT): Automated .txt to -16 LUFS audio + 1080x1920 karaoke MP4 pipeline (offline cleanup or Groq/Gemini + EdgeTTS)",
                    },
                    {
                        "subreddit": "r/opensource",
                        "compose_url": "https://www.reddit.com/r/opensource/submit",
                        "title": "Open Txt-to-Video Studio v1.0.3 (MIT): Cross-platform .txt to mastered podcast & vertical karaoke MP4 studio",
                    },
                ],
                "body": (
                    "I built **Open Txt-to-Video Studio** (MIT), a local-first Python + Gradio + FFmpeg studio "
                    "that converts plain `.txt` scripts into `-16 LUFS` mastered audio and `1080x1920` 30fps "
                    "ASS karaoke MP4s.\n\n"
                    "**Architecture & Privacy:**\n"
                    "- **Read-only input scripts:** Source `.txt` files are never overwritten.\n"
                    "- **Zero-secret storage:** Optional API keys are stored only in `~/.openaudiodrama/credentials.json` (never inside the repo or `run_meta.json`).\n"
                    "- **3-Engine TTS routing:** Defaults to `edge_tts` (`hi-IN-SwaraNeural`), with optional `google_cloud` and `azure_speech` overrides.\n"
                    "- **Audio & Video:** Hum-free procedural mood BGM, FFmpeg `sidechaincompress` + `loudnorm`, and `Nirmala UI` / `Noto Sans Devanagari` rendering.\n"
                    "- **Standalone Releases:** Windows `.exe`, Linux `.AppImage`, and macOS `.zip` with `SHA256SUMS.txt`.\n\n"
                    f"Repo: {REPO_URL}\n"
                    f"Release v1.0.3: {RELEASE_URL}"
                ),
            },
            "devto": {
                "compose_url": "https://dev.to/new",
                "title": "Releasing Open Txt-to-Video Studio v1.0.3: Free .txt to -16 LUFS Podcast & Karaoke Shorts MP4",
                "tags": ["opensource", "python", "ffmpeg", "ai"],
                "body": (
                    f"We just published **Open Txt-to-Video Studio v1.0.3** ([Release Notes]({RELEASE_URL})) "
                    "with standalone installers for Windows, Linux, and macOS (`SHA256SUMS.txt` included).\n\n"
                    "### Highlights\n"
                    "- **Creator Dark Studio UI** (`app/studio_ui.py`) with One-Click `.txt -> MP4`\n"
                    "- **Zero-billing defaults:** `edge_tts` + Groq free tier (`openai/gpt-oss-120b` -> `llama-3.3-70b-versatile`) or offline `--provider none`\n"
                    "- **FFmpeg Mastering:** Hum-free mood BGM, sidechain auto-ducking, `-16 LUFS`, and `1080x1920` ASS karaoke MP4\n\n"
                    f"Check it out on GitHub: {REPO_URL}"
                ),
            },
        },
    }


def _copy_to_clipboard(text: str) -> bool:
    try:
        if sys.platform.startswith("win"):
            subprocess.run(["clip"], input=text, text=True, check=True)
            return True
    except Exception:
        pass
    return False


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate social publish queue and optionally open compose pages."
    )
    parser.add_argument("--queue-out", type=Path, default=DEFAULT_QUEUE_PATH)
    parser.add_argument("--log-out", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--open-browser", action="store_true", help="Open compose URLs in default browser")
    parser.add_argument("--copy", default=None, help="Copy copy for a platform key (e.g. linkedin, facebook)")
    args = parser.parse_args(argv)

    queue = build_post_queue()
    args.queue_out.parent.mkdir(parents=True, exist_ok=True)
    args.queue_out.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SOCIAL] Wrote post queue -> {args.queue_out}")

    if not args.log_out.exists():
        args.log_out.parent.mkdir(parents=True, exist_ok=True)
        args.log_out.write_text(
            json.dumps({"version": "v1.0.3", "entries": []}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[SOCIAL] Initialized published log -> {args.log_out}")

    platforms = queue["platforms"]
    if args.copy and args.copy in platforms:
        entry = platforms[args.copy]
        text_to_copy = entry.get("caption") or entry.get("text") or entry.get("body") or ""
        if not text_to_copy and "thread" in entry:
            text_to_copy = "\n\n---\n\n".join(entry["thread"])
        if text_to_copy and _copy_to_clipboard(text_to_copy):
            print(f"[CLIPBOARD] Copied {args.copy} draft to clipboard.")

    if args.open_browser:
        for name, entry in platforms.items():
            if "compose_url" in entry:
                webbrowser.open(entry["compose_url"])
                print(f"[BROWSER] Opened {name}: {entry['compose_url']} (PAUSE before Publish)")
            elif "subreddits" in entry:
                for sub in entry["subreddits"]:
                    webbrowser.open(sub["compose_url"])
                    print(f"[BROWSER] Opened {sub['subreddit']}: {sub['compose_url']} (PAUSE before Post)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
