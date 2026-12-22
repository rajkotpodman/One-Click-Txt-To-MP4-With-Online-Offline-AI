from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from openaudiodrama.video.scene_planner import VisualScene, sanitize_svg_code

CANVAS_WIDTH = 1080
CANVAS_HEIGHT = 1920
SAFE_TOP_PX = 275
SAFE_BOTTOM_PX = 220

FOCUS_ZONES: Dict[str, Tuple[str, ...]] = {
    "title_hook": ("wide", "left", "right", "top-visual", "full"),
    "comparison_bars": ("wide", "left", "right", "center", "full"),
    "flowchart_route": ("wide", "left", "top-visual", "right", "full"),
    "stat_callout": ("center", "top-visual", "wide", "full", "center"),
    "warning_grid": ("wide", "top-visual", "left", "right", "full"),
    "timeline_split": ("wide", "left", "right", "center", "full"),
}

_HANGING_HINDI_TOKENS = frozenset(
    {
        "कर",
        "में",
        "पर",
        "से",
        "को",
        "का",
        "की",
        "के",
        "और",
        "या",
        "है",
        "हैं",
        "था",
        "थे",
        "थी",
        "कि",
        "तो",
        "भी",
        "यह",
        "वह",
        "एक",
        "तक",
        "ही",
        "ने",
    }
)

ACCENT_PALETTES: Dict[str, Dict[str, str]] = {
    "cyan": {
        "primary": "#22d3ee",
        "secondary": "#0891b2",
        "glow": "rgba(34, 211, 238, 0.28)",
        "tint": "rgba(34, 211, 238, 0.14)",
        "border": "rgba(34, 211, 238, 0.48)",
        "text": "#cffafe",
    },
    "amber": {
        "primary": "#fbbf24",
        "secondary": "#d97706",
        "glow": "rgba(251, 191, 36, 0.28)",
        "tint": "rgba(251, 191, 36, 0.14)",
        "border": "rgba(251, 191, 36, 0.48)",
        "text": "#fef3c7",
    },
    "red": {
        "primary": "#f87171",
        "secondary": "#dc2626",
        "glow": "rgba(248, 113, 113, 0.28)",
        "tint": "rgba(248, 113, 113, 0.14)",
        "border": "rgba(248, 113, 113, 0.50)",
        "text": "#fee2e2",
    },
    "emerald": {
        "primary": "#34d399",
        "secondary": "#059669",
        "glow": "rgba(52, 211, 153, 0.28)",
        "tint": "rgba(52, 211, 153, 0.14)",
        "border": "rgba(52, 211, 153, 0.48)",
        "text": "#d1fae5",
    },
}

ICON_SVGS: Dict[str, str] = {
    "car": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M5 17h14v-5l-2.2-5.2A2 2 0 0 0 15 5.5H9a2 2 0 0 0-1.8 1.3L5 12v5z"/>'
        '<circle cx="7.5" cy="17" r="1.8"/><circle cx="16.5" cy="17" r="1.8"/>'
        '<path d="M5 12h14"/></svg>'
    ),
    "shield": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 3l7 3v5c0 4.8-3 8.8-7 10-4-1.2-7-5.2-7-10V6l7-3z"/>'
        '<path d="M9.5 12l1.8 1.8L15 10"/></svg>'
    ),
    "ship": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 17l2 3h14l2-3-9-3-9 3z"/>'
        '<path d="M6 15V8h12v7"/><path d="M9 8V5h6v3"/></svg>'
    ),
    "map": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 6l6-2 6 2 6-2v14l-6 2-6-2-6 2V6z"/>'
        '<path d="M9 4v14"/><path d="M15 6v14"/></svg>'
    ),
    "warning": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M10.3 3.9L2.4 17.5A2 2 0 0 0 4.1 20.5h15.8a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
        '<path d="M12 9v4.5"/><circle cx="12" cy="17" r="0.8" fill="currentColor"/></svg>'
    ),
    "chart": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 20h16"/><rect x="6" y="11" width="3" height="6" rx="0.8"/>'
        '<rect x="11" y="7" width="3" height="10" rx="0.8"/>'
        '<rect x="16" y="4" width="3" height="13" rx="0.8"/></svg>'
    ),
    "cpu": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="7" y="7" width="10" height="10" rx="1.5"/>'
        '<rect x="10" y="10" width="4" height="4"/>'
        '<path d="M9 3v4M15 3v4M9 17v4M15 17v4M3 9h4M3 15h4M17 9h4M17 15h4"/></svg>'
    ),
    "globe": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M3 12h18"/><path d="M12 3a14 14 0 0 1 0 18"/>'
        '<path d="M12 3a14 14 0 0 0 0 18"/></svg>'
    ),
}

_FALLBACK_ICON_SVG = ICON_SVGS["chart"]
_NUM_RE = re.compile(r"(\d+(?:[.,]\d+)?)")
_METRIC_TOKEN_RE = re.compile(r"(\$\s?\d+[KkMmBb]?|\d+\s?%|\d{4}|\d+\s?(?:km|KM))")

_SVG_DEFS_GLOW = (
    "<defs>"
    '  <filter id="neonGlow" x="-25%" y="-25%" width="150%" height="150%">'
    '    <feGaussianBlur stdDeviation="5" result="blur"/>'
    '    <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>'
    "  </filter>"
    '  <pattern id="blueprintGrid" width="45" height="45" patternUnits="userSpaceOnUse">'
    '    <path d="M 45 0 L 0 0 0 45" fill="none" stroke="rgba(148,163,184,0.08)" stroke-width="1"/>'
    "  </pattern>"
    '  <marker id="arrowHead" markerWidth="10" markerHeight="10" refX="7" refY="3.5" orient="auto">'
    '    <polygon points="0 0, 8 3.5, 0 7" fill="var(--accent)"/>'
    "  </marker>"
    "</defs>"
)


def get_icon_svg(icon_hint: str) -> str:
    """Return an inline SVG icon for the given hint, falling back safely."""
    return ICON_SVGS.get((icon_hint or "").strip().lower(), _FALLBACK_ICON_SVG)


def _esc(text: object) -> str:
    return html.escape(str(text or ""), quote=True)


def clean_punchy_phrase(text: str, max_words: int = 6, fallback: str = "मुख्य विश्लेषण") -> str:
    """Trim to <= max_words cleanly at word boundaries without hanging Hindi fragments."""
    raw = re.sub(r"\s+", " ", (text or "").strip())
    if not raw:
        return fallback
    clauses = [
        c.strip()
        for c in re.split(r"[।,;|—]+|\s+(?:यह\s+है\s+कि|है\s+कि)\s+", raw)
        if c.strip()
    ]
    chosen = clauses[0] if clauses and len(clauses[0].split()) >= 2 else raw
    words = chosen.split()[:max_words]
    while len(words) > 2 and words[-1].rstrip(".!?।,:;-") in _HANGING_HINDI_TOKENS:
        words.pop()
    cleaned = " ".join(words).rstrip(".!?।,:;-—")
    return cleaned or fallback


def _short_label(text: str, max_words: int = 4) -> str:
    return clean_punchy_phrase(text, max_words=max_words, fallback="मुख्य बिंदु")


def _headline_font_px(headline: str) -> int:
    length = len(headline.strip())
    if length <= 24:
        return 60
    if length <= 38:
        return 52
    return 44


def _extract_bar_percent(text: str, index: int) -> int:
    match = _NUM_RE.search(text)
    if match:
        try:
            val = float(match.group(1).replace(",", ""))
            if 0 < val <= 100:
                return int(max(28, min(92, round(val))))
        except ValueError:
            pass
    presets = (44, 84, 66, 52)
    return presets[index % len(presets)]


def _extract_hero_metric(scene: VisualScene) -> str:
    for candidate in [scene.items[0], scene.headline, scene.badge]:
        m = _METRIC_TOKEN_RE.search(candidate)
        if m:
            return m.group(1).strip()
    return _short_label(scene.items[0], 2)


def _render_compact_footer_chips(items: Sequence[str], limit: int = 2) -> str:
    chips = "".join(
        f'<div class="metric-chip">{_esc(_short_label(item, 4))}</div>'
        for item in list(items)[:limit]
    )
    return f'<div class="metric-chips">{chips}</div>'


def _render_title_hook(scene: VisualScene, total_scenes: Optional[int]) -> str:
    scene_label = (
        f"SCENE {scene.scene_index:02d}/{total_scenes:02d}"
        if total_scenes
        else f"SCENE {scene.scene_index:02d}"
    )
    # Topic-neutral Dark-Studio Line-Art: orbital neural pulse & dual-ring halo
    svg = (
        '<svg class="stage-svg" viewBox="0 0 900 760" xmlns="http://www.w3.org/2000/svg">'
        f"{_SVG_DEFS_GLOW}"
        '  <rect width="900" height="760" fill="url(#blueprintGrid)" rx="24"/>'
        '  <g data-focus-zone="top-visual">'
        '    <circle cx="450" cy="340" r="245" fill="none" stroke="var(--accent)" stroke-width="2" stroke-dasharray="10 10" opacity="0.45"/>'
        '    <circle cx="450" cy="340" r="180" fill="none" stroke="rgba(148,163,184,0.28)" stroke-width="2"/>'
        '    <ellipse cx="450" cy="340" rx="260" ry="95" fill="none" stroke="var(--accent)" stroke-width="2.5" opacity="0.55" transform="rotate(-22 450 340)"/>'
        '    <ellipse cx="450" cy="340" rx="260" ry="95" fill="none" stroke="#fbbf24" stroke-width="2" opacity="0.45" transform="rotate(22 450 340)"/>'
        "  </g>"
        '  <g data-focus-zone="left">'
        '    <circle cx="205" cy="340" r="36" fill="#090d16" stroke="var(--accent)" stroke-width="3.5" filter="url(#neonGlow)"/>'
        '    <line x1="241" y1="340" x2="365" y2="340" stroke="var(--accent)" stroke-width="3" stroke-dasharray="8 6"/>'
        "  </g>"
        '  <g data-focus-zone="center">'
        '    <circle cx="450" cy="340" r="84" fill="rgba(15,23,42,0.88)" stroke="var(--accent)" stroke-width="4.5" filter="url(#neonGlow)"/>'
        '    <circle cx="450" cy="340" r="42" fill="var(--accent-tint)" stroke="#f8fafc" stroke-width="2.5"/>'
        '    <path d="M140 570 L280 570 L330 520 L380 615 L440 500 L500 595 L550 540 L600 570 L760 570" '
        '          fill="none" stroke="var(--accent)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" filter="url(#neonGlow)"/>'
        "  </g>"
        '  <g data-focus-zone="right">'
        '    <circle cx="695" cy="340" r="36" fill="#090d16" stroke="#fbbf24" stroke-width="3.5" filter="url(#neonGlow)"/>'
        '    <line x1="535" y1="340" x2="659" y2="340" stroke="#fbbf24" stroke-width="3" stroke-dasharray="8 6"/>'
        "  </g>"
        '  <text x="450" y="685" text-anchor="middle" fill="#94a3b8" font-size="22" font-weight="700">'
        f"{_esc(scene_label)}</text>"
        "</svg>"
    )
    return (
        f'<div class="visual-stage" data-focus-region="{",".join(FOCUS_ZONES["title_hook"])}">'
        f"{svg}{_render_compact_footer_chips(scene.items, limit=2)}</div>"
    )


def _render_comparison_bars(scene: VisualScene, total_scenes: Optional[int]) -> str:
    del total_scenes
    items = list(scene.items)[:3]
    colors = ("var(--accent)", "#94a3b8", "#fbbf24")
    bar_width = 156
    spacing = 240 if len(items) <= 3 else 200
    start_x = 450 - ((len(items) - 1) * spacing) // 2 - bar_width // 2

    bars_svg: List[str] = []
    for idx, item in enumerate(items):
        pct = _extract_bar_percent(item, idx)
        bar_h = int(380 * pct / 100.0)
        x = start_x + idx * spacing
        y = 540 - bar_h
        col = colors[idx % len(colors)]
        short_lbl = _esc(_short_label(item, 3))
        zone = "left" if idx == 0 else ("right" if idx == len(items) - 1 else "center")
        bars_svg.append(
            f'<g data-focus-zone="{zone}">'
            f'  <rect x="{x}" y="150" width="{bar_width}" height="390" rx="22" fill="rgba(15,23,42,0.5)" stroke="rgba(148,163,184,0.28)" stroke-width="2" stroke-dasharray="6 6"/>'
            f'  <rect x="{x}" y="{y}" width="{bar_width}" height="{bar_h}" rx="22" fill="rgba(15,23,42,0.65)" stroke="{col}" stroke-width="4.5" filter="url(#neonGlow)"/>'
            f'  <circle cx="{x + bar_width // 2}" cy="{max(95, y - 34)}" r="18" fill="#090d16" stroke="{col}" stroke-width="3.5"/>'
            f'  <text x="{x + bar_width // 2}" y="{max(102, y - 27)}" text-anchor="middle" fill="#f8fafc" font-size="18" font-weight="800">0{idx + 1}</text>'
            f'  <text x="{x + bar_width // 2}" y="594" text-anchor="middle" fill="#f8fafc" font-size="25" font-weight="800">{short_lbl}</text>'
            "</g>"
        )

    svg = (
        '<svg class="stage-svg" viewBox="0 0 900 660" xmlns="http://www.w3.org/2000/svg">'
        f"{_SVG_DEFS_GLOW}"
        '  <rect width="900" height="660" fill="url(#blueprintGrid)" rx="24"/>'
        '  <line x1="80" y1="540" x2="820" y2="540" stroke="rgba(148,163,184,0.5)" stroke-width="3"/>'
        '  <line x1="80" y1="345" x2="820" y2="345" stroke="rgba(148,163,184,0.16)" stroke-width="2" stroke-dasharray="8 8"/>'
        '  <line x1="80" y1="150" x2="820" y2="150" stroke="rgba(148,163,184,0.16)" stroke-width="2" stroke-dasharray="8 8"/>'
        f'  {"".join(bars_svg)}'
        "</svg>"
    )
    return (
        f'<div class="visual-stage" data-focus-region="{",".join(FOCUS_ZONES["comparison_bars"])}">'
        f"{svg}{_render_compact_footer_chips(scene.items, limit=2)}</div>"
    )


def _render_flowchart_route(scene: VisualScene, total_scenes: Optional[int]) -> str:
    del total_scenes
    nodes: List[str] = []
    for item in scene.items:
        parts = [p.strip() for p in re.split(r"\s*(?:->|→)\s*", item) if p.strip()]
        nodes.extend(parts or [item])
    nodes = [_short_label(n, 3) for n in nodes[:3]]
    while len(nodes) < 3:
        nodes.append(["INPUT", "PROCESS", "OUTPUT"][len(nodes)])

    coords = [(170, 470), (450, 220), (730, 470)]
    zones = ("left", "top-visual", "right")
    svg = (
        '<svg class="stage-svg" viewBox="0 0 900 680" xmlns="http://www.w3.org/2000/svg">'
        f"{_SVG_DEFS_GLOW}"
        '  <rect width="900" height="680" fill="url(#blueprintGrid)" rx="24"/>'
        '  <path d="M60 150 Q260 90 460 140 T840 160 L840 580 Q600 620 420 570 T60 580 Z" '
        '        fill="rgba(15,23,42,0.5)" stroke="rgba(148,163,184,0.28)" stroke-width="2"/>'
        '  <path d="M195 405 Q275 240 375 225" fill="none" stroke="var(--accent)" stroke-width="5" stroke-dasharray="12 8" marker-end="url(#arrowHead)" filter="url(#neonGlow)"/>'
        '  <path d="M525 225 Q625 240 705 405" fill="none" stroke="#fbbf24" stroke-width="5" stroke-dasharray="12 8" marker-end="url(#arrowHead)" filter="url(#neonGlow)"/>'
        '  <line x1="250" y1="485" x2="650" y2="485" stroke="#f87171" stroke-width="3.5" stroke-dasharray="8 8" opacity="0.75"/>'
        '  <circle cx="450" cy="485" r="24" fill="#450a0a" stroke="#f87171" stroke-width="3.5"/>'
        '  <text x="450" y="494" text-anchor="middle" fill="#fecaca" font-size="24" font-weight="900">X</text>'
        + "".join(
            f'<g data-focus-zone="{zone}" transform="translate({cx},{cy})">'
            '  <circle cx="0" cy="0" r="76" fill="#090d16" stroke="var(--accent)" stroke-width="4.5" filter="url(#neonGlow)"/>'
            f'  <text x="0" y="-12" text-anchor="middle" fill="var(--accent)" font-size="20" font-weight="900">0{idx + 1}</text>'
            f'  <text x="0" y="20" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="800">{_esc(lbl)}</text>'
            "</g>"
            for idx, ((cx, cy), lbl, zone) in enumerate(zip(coords, nodes, zones))
        )
        + "</svg>"
    )
    return (
        f'<div class="visual-stage" data-focus-region="{",".join(FOCUS_ZONES["flowchart_route"])}">'
        f"{svg}{_render_compact_footer_chips(scene.items, limit=2)}</div>"
    )


def _render_stat_callout(scene: VisualScene, total_scenes: Optional[int]) -> str:
    del total_scenes
    hero_metric = _extract_hero_metric(scene)
    svg = (
        '<svg class="stage-svg" viewBox="0 0 900 680" xmlns="http://www.w3.org/2000/svg">'
        f"{_SVG_DEFS_GLOW}"
        '  <rect width="900" height="680" fill="url(#blueprintGrid)" rx="24"/>'
        '  <g data-focus-zone="center">'
        '    <circle cx="450" cy="300" r="245" fill="none" stroke="var(--accent)" stroke-width="2" stroke-dasharray="6 10" opacity="0.4"/>'
        '    <circle cx="450" cy="300" r="205" fill="rgba(15,23,42,0.75)" stroke="rgba(148,163,184,0.22)" stroke-width="22"/>'
        '    <circle cx="450" cy="300" r="205" fill="none" stroke="var(--accent)" stroke-width="22" '
        '            stroke-linecap="round" stroke-dasharray="960 1320" transform="rotate(-90 450 300)" filter="url(#neonGlow)"/>'
        f'    <text x="450" y="316" text-anchor="middle" fill="#ffffff" font-size="64" font-weight="900">{_esc(hero_metric)}</text>'
        '    <text x="450" y="372" text-anchor="middle" fill="var(--accent)" font-size="22" font-weight="800">IMPACT METRIC</text>'
        "  </g>"
        '  <g data-focus-zone="wide">'
        '    <polyline points="120,610 260,585 400,595 540,540 680,555 790,485" '
        '              fill="none" stroke="var(--accent)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" filter="url(#neonGlow)"/>'
        '    <circle cx="790" cy="485" r="11" fill="var(--accent)"/>'
        "  </g>"
        "</svg>"
    )
    return (
        f'<div class="visual-stage" data-focus-region="{",".join(FOCUS_ZONES["stat_callout"])}">'
        f"{svg}{_render_compact_footer_chips(scene.items, limit=2)}</div>"
    )


def _render_warning_grid(scene: VisualScene, total_scenes: Optional[int]) -> str:
    del total_scenes
    labels = [_short_label(it, 3) for it in scene.items[:4]]
    defaults = ["CORE NODE", "SIGNAL A", "SIGNAL B", "GATEWAY"]
    while len(labels) < 4:
        labels.append(defaults[len(labels)])

    # Topic-neutral Dark-Studio Line-Art: Central Processor / Neural Core & 4 Linked Nodes
    svg = (
        '<svg class="stage-svg" viewBox="0 0 900 700" xmlns="http://www.w3.org/2000/svg">'
        f"{_SVG_DEFS_GLOW}"
        '  <rect width="900" height="700" fill="url(#blueprintGrid)" rx="24"/>'
        '  <g data-focus-zone="top-visual">'
        '    <circle cx="450" cy="350" r="275" fill="none" stroke="var(--accent)" stroke-width="2" stroke-dasharray="10 10" opacity="0.45"/>'
        '    <circle cx="450" cy="350" r="195" fill="none" stroke="var(--accent)" stroke-width="1.8" opacity="0.35"/>'
        "  </g>"
        '  <g data-focus-zone="center">'
        '    <polygon points="450,235 550,292 550,408 450,465 350,408 350,292" fill="rgba(15,23,42,0.88)" stroke="var(--accent)" stroke-width="4.5" filter="url(#neonGlow)"/>'
        '    <circle cx="450" cy="350" r="46" fill="var(--accent-tint)" stroke="#f8fafc" stroke-width="3"/>'
        '    <text x="450" y="357" text-anchor="middle" fill="#ffffff" font-size="20" font-weight="900">CORE</text>'
        "  </g>"
        '  <g data-focus-zone="left">'
        '    <line x1="270" y1="165" x2="365" y2="285" stroke="var(--accent)" stroke-width="3" stroke-dasharray="6 4"/>'
        '    <line x1="270" y1="535" x2="365" y2="415" stroke="#fbbf24" stroke-width="3" stroke-dasharray="6 4"/>'
        '    <rect x="55" y="115" width="225" height="58" rx="14" fill="#090d16" stroke="var(--accent)" stroke-width="3"/>'
        f'    <text x="167" y="152" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="800">{_esc(labels[0])}</text>'
        '    <rect x="55" y="525" width="225" height="58" rx="14" fill="#090d16" stroke="#fbbf24" stroke-width="3"/>'
        f'    <text x="167" y="562" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="800">{_esc(labels[2])}</text>'
        "  </g>"
        '  <g data-focus-zone="right">'
        '    <line x1="630" y1="165" x2="535" y2="285" stroke="var(--accent)" stroke-width="3" stroke-dasharray="6 4"/>'
        '    <line x1="630" y1="535" x2="535" y2="415" stroke="#fbbf24" stroke-width="3" stroke-dasharray="6 4"/>'
        '    <rect x="620" y="115" width="225" height="58" rx="14" fill="#090d16" stroke="var(--accent)" stroke-width="3"/>'
        f'    <text x="732" y="152" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="800">{_esc(labels[1])}</text>'
        '    <rect x="620" y="525" width="225" height="58" rx="14" fill="#090d16" stroke="#fbbf24" stroke-width="3"/>'
        f'    <text x="732" y="562" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="800">{_esc(labels[3])}</text>'
        "  </g>"
        "</svg>"
    )
    return (
        f'<div class="visual-stage" data-focus-region="{",".join(FOCUS_ZONES["warning_grid"])}">'
        f"{svg}{_render_compact_footer_chips(scene.items, limit=2)}</div>"
    )


def _render_timeline_split(scene: VisualScene, total_scenes: Optional[int]) -> str:
    del total_scenes
    then_lbl = _short_label(scene.items[0], 4)
    now_lbl = _short_label(scene.items[-1], 4)
    svg = (
        '<svg class="stage-svg" viewBox="0 0 900 680" xmlns="http://www.w3.org/2000/svg">'
        f"{_SVG_DEFS_GLOW}"
        '  <rect width="900" height="680" fill="url(#blueprintGrid)" rx="24"/>'
        '  <line x1="450" y1="80" x2="450" y2="600" stroke="var(--accent)" stroke-width="5" stroke-dasharray="12 10"/>'
        '  <g data-focus-zone="left">'
        '    <rect x="70" y="130" width="320" height="390" rx="26" fill="rgba(15,23,42,0.72)" stroke="rgba(148,163,184,0.45)" stroke-width="3"/>'
        '    <text x="230" y="195" text-anchor="middle" fill="#94a3b8" font-size="28" font-weight="900">THEN / पहले</text>'
        '    <circle cx="230" cy="305" r="56" fill="#090d16" stroke="#94a3b8" stroke-width="4"/>'
        '    <text x="230" y="316" text-anchor="middle" fill="#e2e8f0" font-size="24" font-weight="900">PHASE A</text>'
        f'    <text x="230" y="435" text-anchor="middle" fill="#f8fafc" font-size="23" font-weight="700">{_esc(then_lbl)}</text>'
        "  </g>"
        '  <g data-focus-zone="right">'
        '    <rect x="510" y="130" width="320" height="390" rx="26" fill="rgba(15,23,42,0.88)" stroke="var(--accent)" stroke-width="4" filter="url(#neonGlow)"/>'
        '    <text x="670" y="195" text-anchor="middle" fill="var(--accent)" font-size="28" font-weight="900">NOW / आज</text>'
        '    <circle cx="670" cy="305" r="56" fill="var(--accent-tint)" stroke="var(--accent)" stroke-width="4"/>'
        '    <text x="670" y="316" text-anchor="middle" fill="#ffffff" font-size="24" font-weight="900">PHASE B</text>'
        f'    <text x="670" y="435" text-anchor="middle" fill="#ffffff" font-size="23" font-weight="700">{_esc(now_lbl)}</text>'
        "  </g>"
        '  <circle cx="450" cy="325" r="22" fill="var(--accent)" filter="url(#neonGlow)"/>'
        "</svg>"
    )
    return (
        f'<div class="visual-stage" data-focus-region="{",".join(FOCUS_ZONES["timeline_split"])}">'
        f"{svg}{_render_compact_footer_chips(scene.items, limit=2)}</div>"
    )


_TEMPLATE_RENDERERS: Dict[str, Callable[[VisualScene, Optional[int]], str]] = {
    "title_hook": _render_title_hook,
    "comparison_bars": _render_comparison_bars,
    "flowchart_route": _render_flowchart_route,
    "stat_callout": _render_stat_callout,
    "warning_grid": _render_warning_grid,
    "timeline_split": _render_timeline_split,
}


def _render_custom_svg_stage(scene: VisualScene, safe_svg: str) -> str:
    zones = ",".join(scene.focus_zones or FOCUS_ZONES.get(scene.template, ("wide", "left", "right", "center")))
    # Ensure class="stage-svg" is attached to root <svg> so it scales into the 50-65% stage
    if 'class="' in safe_svg.split(">", 1)[0]:
        styled_svg = safe_svg
    else:
        styled_svg = safe_svg.replace("<svg", '<svg class="stage-svg"', 1)
    return (
        f'<div class="visual-stage custom-svg-stage" data-focus-region="{_esc(zones)}">'
        f"{styled_svg}{_render_compact_footer_chips(scene.items, limit=2)}</div>"
    )


def render_scene_html(
    scene: VisualScene,
    font_path: Optional[Path] = None,
    total_scenes: Optional[int] = None,
    image_path: Optional[Path] = None,
) -> str:
    """Render a VisualScene into a self-contained 1080x1920 dark-mode Vox infographic HTML document."""
    palette = ACCENT_PALETTES.get(scene.accent_color, ACCENT_PALETTES["cyan"])
    safe_svg = sanitize_svg_code(scene.svg_code)
    effective_img_path = image_path or (
        Path(scene.local_image_path) if scene.local_image_path else None
    )
    if safe_svg is not None:
        body_markup = _render_custom_svg_stage(scene, safe_svg)
    else:
        renderer = _TEMPLATE_RENDERERS[scene.template]
        body_markup = renderer(scene, total_scenes)

    clean_badge = clean_punchy_phrase(scene.badge, max_words=3, fallback="KEY INSIGHT")
    clean_headline = clean_punchy_phrase(scene.headline, max_words=6, fallback="मुख्य विश्लेषण")

    font_face_css = ""
    font_family_stack = (
        '"Nirmala UI", "Noto Sans Devanagari", "Kohinoor Devanagari", sans-serif'
    )
    if font_path is not None:
        resolved = Path(font_path).resolve()
        if resolved.exists():
            font_uri = resolved.as_uri()
            font_face_css = (
                "@font-face {\n"
                '  font-family: "CustomDevanagari";\n'
                f'  src: url("{_esc(font_uri)}");\n'
                "  font-weight: 100 900;\n"
                "  font-style: normal;\n"
                "}\n"
            )
            font_family_stack = f'"CustomDevanagari", {font_family_stack}'

    bg_img_html = ""
    if effective_img_path is not None:
        resolved_img = Path(effective_img_path).resolve()
        if resolved_img.exists():
            bg_img_html = (
                f'<img class="stage-bg-img" src="{_esc(resolved_img.as_uri())}" alt="" />'
            )

    headline_px = _headline_font_px(clean_headline)
    header_icon = get_icon_svg(scene.icon_hint)

    return f"""<!DOCTYPE html>
<html lang="hi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width={CANVAS_WIDTH}, initial-scale=1.0" />
<title>{_esc(clean_badge)} - {_esc(clean_headline)}</title>
<style>
{font_face_css}
:root {{
  --accent: {palette["primary"]};
  --accent-sec: {palette["secondary"]};
  --accent-glow: {palette["glow"]};
  --accent-tint: {palette["tint"]};
  --accent-border: {palette["border"]};
  --accent-text: {palette["text"]};
  --font-main: {font_family_stack};
}}
* {{
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}}
html, body {{
  width: {CANVAS_WIDTH}px;
  height: {CANVAS_HEIGHT}px;
  overflow: hidden;
  background: #080c14;
  color: #f8fafc;
  font-family: var(--font-main);
}}
.canvas {{
  position: relative;
  width: {CANVAS_WIDTH}px;
  height: {CANVAS_HEIGHT}px;
  padding: {SAFE_TOP_PX}px 56px {SAFE_BOTTOM_PX}px 56px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  background:
    radial-gradient(circle at 82% 18%, var(--accent-glow) 0%, transparent 48%),
    radial-gradient(circle at 18% 82%, rgba(30, 41, 59, 0.55) 0%, transparent 50%),
    linear-gradient(180deg, #0b1120 0%, #070a12 100%);
}}
.bg-grid {{
  position: absolute;
  inset: 0;
  background-image:
    linear-gradient(rgba(148, 163, 184, 0.05) 1px, transparent 1px),
    linear-gradient(90deg, rgba(148, 163, 184, 0.05) 1px, transparent 1px);
  background-size: 54px 54px;
  pointer-events: none;
}}
.content-shell {{
  position: relative;
  z-index: 2;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  height: 100%;
  width: 100%;
  gap: 24px;
}}
.header-block {{
  display: flex;
  flex-direction: column;
  gap: 22px;
}}
.top-meta {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}}
.badge {{
  display: inline-flex;
  align-items: center;
  gap: 12px;
  padding: 12px 24px;
  border-radius: 999px;
  background: var(--accent-tint);
  border: 2px solid var(--accent-border);
  color: var(--accent-text);
  font-size: 24px;
  font-weight: 800;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}}
.badge-icon {{
  width: 28px;
  height: 28px;
  color: var(--accent);
  display: inline-flex;
}}
.badge-icon svg {{
  width: 100%;
  height: 100%;
}}
.time-tag {{
  font-size: 22px;
  font-weight: 700;
  color: #94a3b8;
  padding: 10px 18px;
  border-radius: 12px;
  background: rgba(15, 23, 42, 0.85);
  border: 1px solid rgba(148, 163, 184, 0.22);
}}
.headline {{
  font-size: {headline_px}px;
  line-height: 1.22;
  font-weight: 800;
  color: #ffffff;
  text-shadow: 0 4px 24px rgba(0, 0, 0, 0.55);
}}
.visual-stage {{
  position: relative;
  flex: 1 1 auto;
  min-height: 860px;
  background: rgba(15, 23, 42, 0.72);
  border: 2px solid rgba(148, 163, 184, 0.22);
  border-radius: 32px;
  padding: 28px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  align-items: center;
  overflow: hidden;
  box-shadow: 0 28px 70px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.07);
}}
.stage-bg-img {{
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
  opacity: 0.16;
  pointer-events: none;
}}
.stage-svg {{
  position: relative;
  z-index: 2;
  width: 100%;
  height: auto;
  min-height: 760px;
  max-height: 820px;
  filter: drop-shadow(0 0 24px var(--accent-glow));
}}
.custom-svg-stage {{
  background:
    radial-gradient(circle at 50% 48%, var(--accent-glow) 0%, transparent 62%),
    rgba(15, 23, 42, 0.78);
}}
.metric-chips {{
  position: relative;
  z-index: 2;
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 16px;
  width: 100%;
}}
.metric-chip {{
  padding: 14px 26px;
  border-radius: 999px;
  background: var(--accent-tint);
  border: 2px solid var(--accent-border);
  color: #f8fafc;
  font-size: 28px;
  font-weight: 800;
}}
</style>
</head>
<body>
  <div class="canvas">
    <div class="bg-grid"></div>
    {bg_img_html}
    <div class="content-shell">
      <div class="header-block">
        <div class="top-meta">
          <div class="badge">
            <span class="badge-icon">{header_icon}</span>
            <span>{_esc(clean_badge)}</span>
          </div>
          <div class="time-tag">{scene.start_sec:.1f}s – {scene.end_sec:.1f}s</div>
        </div>
        <h1 class="headline">{_esc(clean_headline)}</h1>
      </div>
      {body_markup}
    </div>
  </div>
</body>
</html>
"""
