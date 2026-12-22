from __future__ import annotations

from pathlib import Path

import pytest

from openaudiodrama.video import (
    ACCENT_PALETTES,
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    VisualScene,
    get_icon_svg,
    render_scene_html,
)
from openaudiodrama.video.card_templates import clean_punchy_phrase


@pytest.mark.parametrize(
    ("template", "items", "marker"),
    [
        ("title_hook", ["मुख्य थीसिस", "आर्थिक असर"], "SCENE 01/10"),
        ("comparison_bars", ["BYD $20K / 2000km", "Tesla $50K"], "<rect "),
        ("flowchart_route", ["China -> Mexico -> USA", "100% Tariff"], "stroke-dasharray"),
        ("stat_callout", ["100% टैरिफ", "ईवी आयात पर रोक", "घरेलू सुरक्षा"], "IMPACT METRIC"),
        ("warning_grid", ["Node A", "Node B", "Node C", "Node D"], "CORE"),
        ("timeline_split", ["Phase A", "Phase B"], "THEN / पहले"),
    ],
)
def test_all_six_templates_render_1080x1920(
    template: str, items: list[str], marker: str
) -> None:
    scene = VisualScene(
        scene_index=1,
        template=template,  # type: ignore[arg-type]
        badge="EV TRADE WAR",
        headline="अमेरिका बनाम चीन इलेक्ट्रिक कार जंग",
        subline="100% टैरिफ और डिजिटल सुरक्षा का असर",
        items=items,
        accent_color="cyan",
        icon_hint="car",
        start_sec=0.0,
        end_sec=15.0,
    )
    doc = render_scene_html(scene, total_scenes=10)
    assert f"width: {CANVAS_WIDTH}px;" in doc
    assert f"height: {CANVAS_HEIGHT}px;" in doc
    assert "padding: 275px 56px 220px 56px;" in doc
    assert '"Nirmala UI", "Noto Sans Devanagari"' in doc
    assert "visual-stage" in doc
    assert "data-focus-region=" in doc
    assert "neonGlow" in doc
    assert "blueprintGrid" in doc
    assert marker in doc
    assert "<svg" in doc


@pytest.mark.parametrize("accent", ["cyan", "amber", "red", "emerald"])
def test_accent_palettes_applied(accent: str) -> None:
    scene = VisualScene(
        scene_index=2,
        template="stat_callout",
        badge="KEY METRIC",
        headline="मुख्य आर्थिक आंकड़ा",
        subline="बाजार पर सीधा असर",
        items=["100% Tariff", "BYD $20K"],
        accent_color=accent,  # type: ignore[arg-type]
        icon_hint="chart",
        start_sec=15.0,
        end_sec=30.0,
    )
    doc = render_scene_html(scene)
    assert ACCENT_PALETTES[accent]["primary"] in doc
    assert ACCENT_PALETTES[accent]["border"] in doc


def test_html_escaping_and_optional_font_face(tmp_path: Path) -> None:
    font_file = tmp_path / "NotoSansDevanagari-Bold.ttf"
    font_file.write_bytes(b"\x00\x01\x00\x00")

    scene = VisualScene(
        scene_index=3,
        template="warning_grid",
        badge="<BADGE & TAG>",
        headline='टेस्ट <script>alert("x")</script> शीर्षक',
        subline="सबलाइन & टेस्ट",
        items=['<img src="x"> खतरा', "नंबर 'दो'"],
        accent_color="red",
        icon_hint="nonexistent_icon",
        start_sec=30.0,
        end_sec=45.0,
    )
    doc = render_scene_html(scene, font_path=font_file, image_path=font_file)
    assert "<script>" not in doc
    assert "&lt;script&gt;" in doc
    assert "&lt;BADGE &amp; TAG&gt;" in doc
    assert "&lt;img src=&quot;x&quot;&gt;" in doc
    assert "@font-face" in doc
    assert "CustomDevanagari" in doc
    assert "stage-bg-img" in doc
    assert get_icon_svg("nonexistent_icon").startswith("<svg")


def test_clean_punchy_phrase_removes_hanging_hindi_fragments() -> None:
    assert clean_punchy_phrase("अमेरिका ने चीन पर सीधा हमला कर", max_words=6) == "अमेरिका ने चीन पर सीधा हमला"
    assert clean_punchy_phrase("दूसरा पहलू यह है कि वर्तमान में", max_words=6) == "दूसरा पहलू"
    assert clean_punchy_phrase("अमेरिका ने ताइवान को हथियार और तकनीकी", max_words=6) == "अमेरिका ने ताइवान को हथियार"


def test_custom_svg_code_and_local_image_path_hook(tmp_path: Path) -> None:
    img_file = tmp_path / "scene_bg.png"
    img_file.write_bytes(b"PNGDATA")
    scene = VisualScene(
        scene_index=1,
        template="title_hook",
        visual_type="custom_svg",
        badge="TECH FOCUS",
        headline="नया अंतरिक्ष मिशन शुरू",
        subline="संक्षिप्त विवरण",
        items=["ISRO", "ORBIT"],
        accent_color="cyan",
        icon_hint="globe",
        focus_zones=["wide", "center"],
        svg_code='<svg viewBox="0 0 900 780"><circle cx="450" cy="390" r="140" stroke="#38BDF8" stroke-width="4"/></svg>',
        local_image_path=str(img_file),
        start_sec=0.0,
        end_sec=10.0,
    )
    doc = render_scene_html(scene)
    assert "custom-svg-stage" in doc
    assert 'data-focus-region="wide,center"' in doc
    assert 'r="140"' in doc
    assert "stage-bg-img" in doc
