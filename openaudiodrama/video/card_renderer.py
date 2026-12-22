from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from openaudiodrama.video.card_templates import (
    ACCENT_PALETTES,
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    render_scene_html,
)
from openaudiodrama.video.scene_planner import ScenePlan, VisualScene

TEMPLATE_VERSION = "2.2.0"

_WINDOWS_BROWSER_CANDIDATES: Tuple[str, ...] = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
)

_DEVANAGARI_FONT_CANDIDATES: Tuple[str, ...] = (
    r"C:\Windows\Fonts\NirmalaB.ttf",
    r"C:\Windows\Fonts\Nirmala.ttf",
    r"C:\Windows\Fonts\mangalb.ttf",
    r"C:\Windows\Fonts\mangal.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/System/Library/Fonts/Kohinoor.ttc",
)


def resolve_devanagari_font(font_path: Optional[Path] = None) -> Optional[Path]:
    """Return a valid Devanagari font path if available on disk."""
    if font_path is not None:
        candidate = Path(font_path)
        if candidate.exists():
            return candidate
    for raw in _DEVANAGARI_FONT_CANDIDATES:
        p = Path(raw)
        if p.exists():
            return p
    return None


def find_browser_cli() -> Optional[str]:
    """Locate Edge/Chrome/Chromium binary for headless CLI screenshot fallback."""
    for name in ("msedge", "chrome", "chromium", "chromium-browser", "google-chrome"):
        found = shutil.which(name)
        if found:
            return found
    for raw in _WINDOWS_BROWSER_CANDIDATES:
        if Path(raw).exists():
            return raw
    return None


def _find_scene_asset_image(stem: str, scene_index: int) -> Optional[Path]:
    assets_dir = Path("workspace") / f"{stem}_assets"
    if not assets_dir.exists():
        return None
    for ext in ("png", "jpg", "jpeg", "webp"):
        candidate = assets_dir / f"scene_{scene_index:02d}.{ext}"
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


def _compute_scene_hash(
    scene: VisualScene,
    backend: str,
    font_path: Optional[Path],
    image_path: Optional[Path] = None,
) -> str:
    payload = {
        "scene": scene.model_dump(mode="json"),
        "template_version": TEMPLATE_VERSION,
        "font_path": str(font_path.resolve()) if font_path else "",
        "image_path": str(image_path.resolve()) if image_path else "",
        "backend": backend,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _verify_png_dimensions(png_path: Path) -> Tuple[int, int]:
    with Image.open(png_path) as img:
        return img.size


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (
        int(cleaned[0:2], 16),
        int(cleaned[2:4], 16),
        int(cleaned[4:6], 16),
    )


def _load_pil_font(font_path: Optional[Path], size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    if font_path and font_path.exists():
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _render_scene_pillow(
    scene: VisualScene,
    png_path: Path,
    font_path: Optional[Path] = None,
) -> None:
    """Deterministic offline Pillow renderer producing a 1080x1920 PNG card."""
    palette = ACCENT_PALETTES.get(scene.accent_color, ACCENT_PALETTES["cyan"])
    accent_rgb = _hex_to_rgb(palette["primary"])
    img = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), (8, 12, 20))
    draw = ImageDraw.Draw(img)

    # Subtle grid lines
    for x in range(0, CANVAS_WIDTH, 54):
        draw.line([(x, 0), (x, CANVAS_HEIGHT)], fill=(20, 29, 46), width=1)
    for y in range(0, CANVAS_HEIGHT, 54):
        draw.line([(0, y), (CANVAS_WIDTH, y)], fill=(20, 29, 46), width=1)

    badge_font = _load_pil_font(font_path, 28)
    head_font = _load_pil_font(font_path, 56)
    sub_font = _load_pil_font(font_path, 34)
    item_font = _load_pil_font(font_path, 32)

    # Badge pill
    draw.rounded_rectangle(
        [(64, 190), (460, 254)],
        radius=28,
        fill=(15, 23, 42),
        outline=accent_rgb,
        width=3,
    )
    draw.text((92, 206), scene.badge.upper(), fill=accent_rgb, font=badge_font)

    # Time range tag
    time_str = f"{scene.start_sec:.1f}s - {scene.end_sec:.1f}s"
    draw.text((780, 208), time_str, fill=(148, 163, 184), font=badge_font)

    # Headline
    y_cursor = 300
    for line in textwrap.wrap(scene.headline, width=26):
        draw.text((64, y_cursor), line, fill=(255, 255, 255), font=head_font)
        y_cursor += 74

    # Main central visual infographic stage (50-65% of canvas)
    card_top = max(y_cursor + 32, 480)
    stage_bottom = CANVAS_HEIGHT - 280
    draw.rounded_rectangle(
        [(56, card_top), (CANVAS_WIDTH - 56, stage_bottom)],
        radius=32,
        fill=(15, 23, 42),
        outline=accent_rgb,
        width=3,
    )

    cx = CANVAS_WIDTH // 2
    cy = (card_top + stage_bottom - 140) // 2
    draw.ellipse([(cx - 220, cy - 220), (cx + 220, cy + 220)], outline=accent_rgb, width=6)
    draw.ellipse([(cx - 140, cy - 140), (cx + 140, cy + 140)], fill=(30, 41, 59), outline=(148, 163, 184), width=3)
    draw.text((cx - 120, cy - 22), scene.template.upper(), fill=(255, 255, 255), font=sub_font)

    # 1-2 compact metric chips at bottom of stage
    chip_y = stage_bottom - 110
    for idx, item in enumerate(scene.items[:2]):
        x0 = 96 + idx * 460
        x1 = x0 + 420
        draw.rounded_rectangle(
            [(x0, chip_y), (x1, chip_y + 72)],
            radius=36,
            fill=(30, 41, 59),
            outline=accent_rgb,
            width=2,
        )
        short_txt = " ".join(item.split()[:4])
        draw.text((x0 + 28, chip_y + 18), short_txt, fill=(248, 250, 252), font=badge_font)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(png_path, format="PNG")


def _render_with_browser_cli(
    browser_bin: str,
    html_text: str,
    png_path: Path,
) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="oad_card_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        html_file = tmp_path / "card.html"
        profile_dir = tmp_path / "profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        html_file.write_text(html_text, encoding="utf-8")

        cmd = [
            browser_bin,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            f"--user-data-dir={profile_dir}",
            f"--window-size={CANVAS_WIDTH},{CANVAS_HEIGHT}",
            f"--screenshot={png_path.resolve()}",
            html_file.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0 or not png_path.exists() or png_path.stat().st_size == 0:
            raise RuntimeError(
                f"Browser CLI screenshot failed (code={proc.returncode}): {proc.stderr.strip()}"
            )

    # Ensure exact 1080x1920 dimensions if browser added chrome/padding
    w, h = _verify_png_dimensions(png_path)
    if (w, h) != (CANVAS_WIDTH, CANVAS_HEIGHT):
        with Image.open(png_path) as img:
            resized = img.resize((CANVAS_WIDTH, CANVAS_HEIGHT), Image.Resampling.LANCZOS)
            resized.save(png_path, format="PNG")


def _try_import_playwright() -> Any:
    from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

    return sync_playwright


def _resolve_backend(requested: str) -> str:
    if requested == "playwright":
        try:
            _try_import_playwright()
            return "playwright"
        except Exception as exc:
            raise RuntimeError("Playwright backend requested but unavailable.") from exc
    if requested == "browser_cli":
        if find_browser_cli():
            return "browser_cli"
        raise RuntimeError("browser_cli backend requested but Edge/Chrome not found.")
    if requested == "pillow":
        return "pillow"

    # auto priority: playwright -> browser_cli -> pillow
    try:
        _try_import_playwright()
        return "playwright"
    except Exception:
        pass
    if find_browser_cli():
        return "browser_cli"
    return "pillow"


def _load_existing_manifest(manifest_path: Path) -> Dict[int, Dict[str, Any]]:
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {
            int(entry["scene_index"]): entry
            for entry in data.get("cards", [])
            if isinstance(entry, dict) and "scene_index" in entry
        }
    except Exception:
        return {}


def render_scene_cards(
    plan_path: Path,
    out_dir: Optional[Path] = None,
    backend: str = "auto",
    font_path: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Render all scenes in a ScenePlan to cached 1080x1920 PNGs."""
    plan = ScenePlan.load(plan_path)
    cards_dir = Path(out_dir) if out_dir else Path("workspace") / f"{plan.stem}_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cards_dir / "render_manifest.json"

    resolved_font = resolve_devanagari_font(font_path)
    active_backend = _resolve_backend(backend)
    existing_by_idx = {} if force else _load_existing_manifest(manifest_path)

    total_scenes = len(plan.scenes)
    records: List[Dict[str, Any]] = []
    t_all_start = time.perf_counter()

    def _run_with_backend(
        chosen_backend: str,
        render_fn: Callable[[VisualScene, Path, Optional[Path]], None],
    ) -> None:
        for scene in plan.scenes:
            png_path = cards_dir / f"scene_{scene.scene_index:02d}.png"
            image_path = (
                Path(scene.local_image_path)
                if scene.local_image_path and Path(scene.local_image_path).exists()
                else _find_scene_asset_image(plan.stem, scene.scene_index)
            )
            content_hash = _compute_scene_hash(
                scene, chosen_backend, resolved_font, image_path=image_path
            )
            cached = existing_by_idx.get(scene.scene_index)

            t0 = time.perf_counter()
            cache_hit = False
            if (
                not force
                and cached is not None
                and cached.get("content_hash") == content_hash
                and png_path.exists()
                and png_path.stat().st_size > 0
                and _verify_png_dimensions(png_path) == (CANVAS_WIDTH, CANVAS_HEIGHT)
            ):
                cache_hit = True
            else:
                render_fn(scene, png_path, image_path)

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            w, h = _verify_png_dimensions(png_path)
            records.append(
                {
                    "scene_index": scene.scene_index,
                    "template": scene.template,
                    "png_path": png_path.as_posix(),
                    "content_hash": content_hash,
                    "backend": chosen_backend,
                    "cache_hit": cache_hit,
                    "width": w,
                    "height": h,
                    "elapsed_ms": elapsed_ms,
                }
            )

    if active_backend == "playwright":
        try:
            sync_playwright = _try_import_playwright()
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                context = browser.new_context(
                    viewport={"width": CANVAS_WIDTH, "height": CANVAS_HEIGHT},
                    device_scale_factor=1,
                )
                page = context.new_page()

                def _pw_render(
                    scene: VisualScene, png_path: Path, image_path: Optional[Path]
                ) -> None:
                    html_doc = render_scene_html(
                        scene,
                        font_path=resolved_font,
                        total_scenes=total_scenes,
                        image_path=image_path,
                    )
                    page.set_content(html_doc, wait_until="networkidle")
                    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
                    page.screenshot(path=str(png_path), full_page=False)

                _run_with_backend("playwright", _pw_render)
                context.close()
                browser.close()
        except Exception:
            if backend == "playwright":
                raise
            records.clear()
            active_backend = "browser_cli" if find_browser_cli() else "pillow"

    if active_backend == "browser_cli" and not records:
        browser_bin = find_browser_cli()
        assert browser_bin is not None
        try:
            def _cli_render(
                scene: VisualScene, png_path: Path, image_path: Optional[Path]
            ) -> None:
                html_doc = render_scene_html(
                    scene,
                    font_path=resolved_font,
                    total_scenes=total_scenes,
                    image_path=image_path,
                )
                _render_with_browser_cli(browser_bin, html_doc, png_path)

            _run_with_backend("browser_cli", _cli_render)
        except Exception:
            if backend == "browser_cli":
                raise
            records.clear()
            active_backend = "pillow"

    if active_backend == "pillow" and not records:
        _run_with_backend(
            "pillow",
            lambda scene, png_path, _img: _render_scene_pillow(scene, png_path, resolved_font),
        )

    total_elapsed_ms = round((time.perf_counter() - t_all_start) * 1000.0, 2)
    avg_ms = round(total_elapsed_ms / max(1, len(records)), 2)

    manifest: Dict[str, Any] = {
        "stem": plan.stem,
        "backend": active_backend,
        "total_scenes": len(records),
        "total_elapsed_ms": total_elapsed_ms,
        "avg_ms_per_card": avg_ms,
        "cards": records,
    }
    tmp_manifest = manifest_path.with_suffix(".tmp")
    tmp_manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_manifest, manifest_path)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render 1080x1920 PNG cards from a ScenePlan JSON."
    )
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="Path to workspace/<stem>_scene_plan.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output cards directory (default: workspace/<stem>_cards)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "playwright", "browser_cli", "pillow"),
        default="auto",
        help="Renderer backend (default: auto)",
    )
    parser.add_argument(
        "--font-path",
        type=Path,
        default=None,
        help="Optional local .ttf/.otf Devanagari font path",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-render all cards ignoring cache",
    )
    args = parser.parse_args(argv)

    manifest = render_scene_cards(
        plan_path=args.plan,
        out_dir=args.out_dir,
        backend=args.backend,
        font_path=args.font_path,
        force=args.force,
    )
    verified_count = sum(
        1
        for c in manifest["cards"]
        if c["width"] == CANVAS_WIDTH and c["height"] == CANVAS_HEIGHT
    )
    cache_hits = sum(1 for c in manifest["cards"] if c["cache_hit"])
    print(
        f"[CARD RENDERER] stem={manifest['stem']} backend={manifest['backend']} "
        f"cards={manifest['total_scenes']} verified_1080x1920={verified_count} "
        f"cache_hits={cache_hits} total_ms={manifest['total_elapsed_ms']} "
        f"avg_ms_per_card={manifest['avg_ms_per_card']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
