from pathlib import Path

from openaudiodrama.director import main as director_main
from openaudiodrama.director import parse_script_to_manifest
from openaudiodrama.schema import StoryManifest


def test_preserves_abbreviations_decimals_ellipses_and_timestamps():
    script = (
        "NARRATOR: At 11:45 PM, Dr. Vance met Prof. Reed near St. Jude's Hospital, "
        "e.g. for the 3.14 ratio... and nobody blinked."
    )
    manifest = parse_script_to_manifest(script, project_name="abbr_test")

    assert len(manifest.scenes) == 1
    lines = manifest.scenes[0].lines
    full_text = " ".join(line.text for line in lines)

    assert "11:45 PM" in full_text
    assert "Dr. Vance" in full_text
    assert "Prof. Reed" in full_text
    assert "St. Jude's" in full_text
    assert "e.g." in full_text
    assert "3.14" in full_text
    assert "..." in full_text
    # Ensure 11:45 PM was not mistaken for a speaker prefix
    assert all(line.speaker == "narrator" for line in lines)


def test_max_words_chunking():
    long_sentence = (
        "ELENA: When the old brass clock struck midnight in the empty library, "
        "she noticed the hidden ledger behind the shelf, the torn envelope on the floor, "
        "and the faint footprints leading toward the locked iron door."
    )
    manifest = parse_script_to_manifest(long_sentence, max_words=26)

    lines = manifest.scenes[0].lines
    assert len(lines) >= 2
    for line in lines:
        assert len(line.text.split()) <= 26


def test_speaker_and_emotion_extraction_and_stripping():
    script = (
        "ELENA: [whisper] Don't move a muscle.\n"
        "DR. VANCE: [tense] The vault is already open!\n"
        "Just a plain narrator line [softly] with an inline tag."
    )
    manifest = parse_script_to_manifest(script)
    lines = manifest.scenes[0].lines

    assert len(lines) == 3
    assert lines[0].speaker == "elena"
    assert lines[0].emotion == "whisper"
    assert "[whisper]" not in lines[0].text
    assert lines[0].text == "Don't move a muscle."

    assert lines[1].speaker == "dr. vance"
    assert lines[1].emotion == "tense"
    assert "[tense]" not in lines[1].text
    assert lines[1].text == "The vault is already open!"

    assert lines[2].speaker == "narrator"
    assert lines[2].emotion == "softly"
    assert "[softly]" not in lines[2].text
    assert lines[2].text == "Just a plain narrator line with an inline tag."


def test_punctuation_and_paragraph_pause_calculation():
    script = (
        "NARRATOR: First sentence. Second question? Third exclamation! Fourth trailing...\n\n"
        "NARRATOR: Final paragraph."
    )
    manifest = parse_script_to_manifest(script)
    lines = manifest.scenes[0].lines

    assert len(lines) == 5
    # Within paragraph 1
    assert lines[0].pause_after_ms == 450
    assert lines[1].pause_after_ms == 550
    assert lines[2].pause_after_ms == 500
    # End of paragraph 1 (+450)
    assert lines[3].pause_after_ms == 750 + 450
    # End of paragraph 2 (+450)
    assert lines[4].pause_after_ms == 450 + 450


def test_multi_scene_bgm_mood_and_cli_atomic_save(tmp_path: Path):
    script_path = tmp_path / "story.txt"
    out_path = tmp_path / "out" / "manifest.json"
    script_path.write_text(
        "# Chapter 1: Rainy Night\n"
        "NARRATOR: [sad] The rain and tears fell at midnight in quiet grief.\n"
        "---\n"
        "ELENA: [tense] Footsteps echoed in the shadow near the locked danger zone.\n"
        "[SCENE]\n"
        "NARRATOR: Sunlight warmed the quiet morning garden.\n",
        encoding="utf-8",
    )

    exit_code = director_main(
        [str(script_path), "-o", str(out_path), "--project-name", "cli_test"]
    )
    assert exit_code == 0
    assert out_path.exists()

    loaded = StoryManifest.load(out_path)
    assert loaded.project_name == "cli_test"
    assert len(loaded.scenes) == 3
    assert loaded.scenes[0].bgm_mood == "melancholic slow piano"
    assert loaded.scenes[1].bgm_mood == "tense dark ambient strings"
    assert loaded.scenes[2].bgm_mood == "warm subtle cinematic ambient"
