"""Video generation and 9:16 infographic visual engine for OpenAudioDrama."""

from openaudiodrama.video.card_renderer import (
    find_browser_cli,
    render_scene_cards,
    resolve_devanagari_font,
)
from openaudiodrama.video.card_templates import (
    ACCENT_PALETTES,
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    get_icon_svg,
    render_scene_html,
)
from openaudiodrama.video.scene_planner import (
    ScenePlan,
    VisualScene,
    is_rich_svg,
    plan_scenes,
    probe_audio_duration,
    sanitize_svg_code,
)
from openaudiodrama.video.topic_video_composer import (
    clamp_xfade_duration,
    compose_topic_video,
    compute_segment_plan,
    probe_video_stream,
)

__all__ = [
    "ACCENT_PALETTES",
    "CANVAS_HEIGHT",
    "CANVAS_WIDTH",
    "ScenePlan",
    "VisualScene",
    "clamp_xfade_duration",
    "compose_topic_video",
    "compute_segment_plan",
    "find_browser_cli",
    "get_icon_svg",
    "is_rich_svg",
    "plan_scenes",
    "probe_audio_duration",
    "probe_video_stream",
    "render_scene_cards",
    "render_scene_html",
    "resolve_devanagari_font",
    "sanitize_svg_code",
]
