"""Style DNA: versioned profiles, verbatim instructions, reference analysis."""

from __future__ import annotations

import json

import pytest

from shortgen.errors import ShortgenError
from shortgen.studio.style_dna import StyleStore
from tests.studio_fixtures import QueueClient, VisionClient


def store(tmp_path) -> StyleStore:
    return StyleStore(tmp_path / "styles")


def test_create_and_load(tmp_path) -> None:
    s = store(tmp_path)
    s.create("mine")
    profile = s.load("mine")
    assert profile.name == "mine"
    assert profile.version == 1
    assert profile.visual.style == ""


def test_create_refuses_to_overwrite(tmp_path) -> None:
    s = store(tmp_path)
    s.create("mine")
    with pytest.raises(ShortgenError, match="already exists"):
        s.create("mine")


def test_load_missing_lists_what_exists(tmp_path) -> None:
    s = store(tmp_path)
    with pytest.raises(ShortgenError, match="none"):
        s.load("nope")


def test_instructions_are_stored_verbatim_and_versioned(tmp_path) -> None:
    s = store(tmp_path)
    s.create("mine")
    text = "Every video opens on a black frame.\n\nCaptions are huge and yellow."
    profile = s.import_instructions("mine", text)
    assert profile.version == 2
    assert profile.raw_instructions[0] == "Every video opens on a black frame."
    assert profile.raw_instructions[1] == "Captions are huge and yellow."
    history = tmp_path / "styles" / "mine" / "history"
    assert (history / "v1.yaml").is_file()


def test_update_merges_one_section(tmp_path) -> None:
    s = store(tmp_path)
    s.create("mine")
    profile = s.update("mine", {"visual": {"style": "hand-drawn charcoal"}})
    assert profile.version == 2
    assert profile.visual.style == "hand-drawn charcoal"
    assert profile.captions.font == ""


def test_an_empty_profile_adds_nothing_to_prompts(tmp_path) -> None:
    s = store(tmp_path)
    s.create("empty")
    assert s.load("empty").prompt_block() == ""


def test_a_filled_profile_becomes_a_prompt_block(tmp_path) -> None:
    s = store(tmp_path)
    s.create("mine")
    profile = s.update(
        "mine",
        {"visual": {"style": "charcoal sketch"}, "structure": {"hook_rule": "start mid-action"}},
    )
    block = profile.prompt_block()
    assert "visual style: charcoal sketch" in block
    assert "hook rule: start mid-action" in block


def test_analyze_references_records_measured_facts(tmp_path, monkeypatch) -> None:
    """Without vision, analysis records probe facts and says vision was skipped."""
    from shortgen.studio import style_dna

    class FakeProbe:
        duration_s = 41.0
        width = 1080
        height = 1920
        fps = 30.0

        @property
        def aspect(self) -> str:
            return "9:16"

    monkeypatch.setattr(style_dna, "probe_video", lambda path, ffprobe_bin="ffprobe": FakeProbe())
    monkeypatch.setattr(style_dna, "sample_frames", lambda path, count=6: ["ZmFrZQ=="] * count)

    s = store(tmp_path)
    s.create("mine")
    reference = tmp_path / "ref.mp4"
    reference.write_bytes(b"not a real video; probed by stubs")
    client = QueueClient({})
    profile = s.analyze_references("mine", [reference], client)
    notes = "\n".join(profile.reference_notes)
    assert "1080x1920" in notes
    assert "vision analysis skipped" in notes


def test_analyze_references_uses_vision_when_available(tmp_path, monkeypatch) -> None:
    from shortgen.studio import style_dna

    class FakeProbe:
        duration_s = 20.0
        width = 1080
        height = 1920
        fps = 30.0

        @property
        def aspect(self) -> str:
            return "9:16"

    monkeypatch.setattr(style_dna, "probe_video", lambda path, ffprobe_bin="ffprobe": FakeProbe())
    monkeypatch.setattr(style_dna, "sample_frames", lambda path, count=6: ["ZmFrZQ=="] * count)

    s = store(tmp_path)
    s.create("mine")
    reference = tmp_path / "ref.mp4"
    reference.write_bytes(b"stub")
    answers = {
        "analyze_references": [
            "captions: huge, yellow, centred\npacing: cuts every 2 seconds\nvisual: warm film grade"
        ],
        "structure_findings": [
            json.dumps(
                {
                    "visual": {"style": "warm film grade"},
                    "captions": {"font": "huge yellow, centred"},
                    "motion": {"typical_scene_s": 2.0},
                }
            )
        ],
    }
    profile = s.analyze_references("mine", [reference], VisionClient(answers))
    assert profile.visual.style == "warm film grade"
    assert profile.captions.font == "huge yellow, centred"
    assert profile.motion.typical_scene_s == 2.0
