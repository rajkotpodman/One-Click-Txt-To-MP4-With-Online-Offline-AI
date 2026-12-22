from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from openaudiodrama.video import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    ScenePlan,
    VisualScene,
    render_scene_cards,
)
from openaudiodrama.video.card_renderer import main as card_renderer_main


def _make_plan(plan_path: Path, count: int = 8) -> Path:
    scenes = [
        VisualScene(
            scene_index=i + 1,
            template="title_hook" if i in (0, count - 1) else "comparison_bars",
            badge="EV WAR",
            headline=f"सीन {i + 1} मुख्य विश्लेषण",
            subline="अमेरिका बनाम चीन टैरिफ असर",
            items=["BYD $20K", "Tesla $50K", "100% Tariff"],
            accent_color="cyan" if i % 2 == 0 else "amber",
            icon_hint="car",
            start_sec=float(i * 10),
            end_sec=float((i + 1) * 10),
        )
        for i in range(count)
    ]
    plan = ScenePlan(
        stem="testdemo",
        audio_duration_sec=float(count * 10),
        generator="offline_fallback",
        scenes=scenes,
    )
    return plan.save(plan_path)


def test_pillow_fallback_cache_hits_and_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path = _make_plan(tmp_path / "testdemo_scene_plan.json", count=8)
    out_dir = tmp_path / "cards"

    # Force auto -> pillow by mocking Playwright & browser CLI unavailable
    monkeypatch.setattr(
        "openaudiodrama.video.card_renderer._try_import_playwright",
        lambda: (_ for _ in ()).throw(ImportError("no playwright")),
    )
    monkeypatch.setattr(
        "openaudiodrama.video.card_renderer.find_browser_cli",
        lambda: None,
    )

    manifest1 = render_scene_cards(plan_path=plan_path, out_dir=out_dir, backend="auto")
    assert manifest1["backend"] == "pillow"
    assert manifest1["total_scenes"] == 8
    assert all(not c["cache_hit"] for c in manifest1["cards"])
    for c in manifest1["cards"]:
        assert Path(c["png_path"]).exists()
        assert (c["width"], c["height"]) == (CANVAS_WIDTH, CANVAS_HEIGHT)

    manifest_file = out_dir / "render_manifest.json"
    assert manifest_file.exists()
    loaded_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert len(loaded_manifest["cards"]) == 8

    # Second run without force -> 100% cache hits
    manifest2 = render_scene_cards(plan_path=plan_path, out_dir=out_dir, backend="auto")
    assert all(c["cache_hit"] for c in manifest2["cards"])

    # CLI with --force -> re-renders all cards
    rc = card_renderer_main(
        ["--plan", str(plan_path), "--out-dir", str(out_dir), "--backend", "auto", "--force"]
    )
    assert rc == 0
    forced_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert all(not c["cache_hit"] for c in forced_manifest["cards"])


def test_browser_cli_fallback_when_playwright_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path = _make_plan(tmp_path / "testdemo_scene_plan.json", count=8)
    out_dir = tmp_path / "cards_cli"

    class _BrokenPW:
        def __call__(self):
            raise RuntimeError("Chromium launch failed")

    monkeypatch.setattr(
        "openaudiodrama.video.card_renderer._try_import_playwright",
        lambda: _BrokenPW(),
    )
    monkeypatch.setattr(
        "openaudiodrama.video.card_renderer.find_browser_cli",
        lambda: "C:/fake/msedge.exe",
    )

    def _fake_cli_render(browser_bin: str, html_text: str, png_path: Path) -> None:
        assert browser_bin == "C:/fake/msedge.exe"
        assert "1080px" in html_text
        png_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), (12, 18, 30)).save(png_path)

    monkeypatch.setattr(
        "openaudiodrama.video.card_renderer._render_with_browser_cli",
        _fake_cli_render,
    )

    manifest = render_scene_cards(plan_path=plan_path, out_dir=out_dir, backend="auto")
    assert manifest["backend"] == "browser_cli"
    assert manifest["total_scenes"] == 8
    assert all(c["width"] == 1080 and c["height"] == 1920 for c in manifest["cards"])
