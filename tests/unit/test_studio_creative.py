"""The creative agents: analysis, story, storyboard, and their honesty checks."""

from __future__ import annotations

import json

import pytest

from shortgen.studio.analysis import AnalysisAgent
from shortgen.studio.contracts import (
    AssignedAgent,
    Finding,
    ResearchDossier,
    ScriptDocument,
    Severity,
    StoryBlueprint,
    Storyboard,
    TargetKind,
)
from shortgen.studio.story import StoryAgent
from shortgen.studio.storyboard import StoryboardAgent
from tests.studio_fixtures import (
    BLUEPRINT,
    NARRATIONS,
    SCRIPT_BAD,
    STORYBOARD_SCENES,
    WIKI_URL,
    QueueClient,
)

BLUEPRINT_ANSWER = json.dumps(BLUEPRINT)
SCRIPT_ANSWER = json.dumps(SCRIPT_BAD)


def make_dossier() -> ResearchDossier:
    """The assembled dossier the story agent would receive, claims already sourced."""
    from shortgen.studio.contracts import Claim, Confidence, SourceRef, TimelineEvent

    return ResearchDossier(
        topic="the night the lighthouse saved a fleet",
        sources=[SourceRef(url=WIKI_URL, title="Moonlight Lighthouse", excerpts=["..."])],
        claims=[
            Claim(
                id="c001",
                text="The Moonlight lighthouse was built in 1853.",
                source_urls=[WIKI_URL],
                confidence=Confidence.HIGH,
            ),
            Claim(
                id="c002",
                text="Keeper Mira lit the lamp during the storm of 1871.",
                source_urls=[WIKI_URL],
                confidence=Confidence.HIGH,
            ),
            Claim(
                id="c003",
                text="Twelve boats were wrecked on that coast before the lamp existed.",
                source_urls=[WIKI_URL],
                confidence=Confidence.MEDIUM,
            ),
        ],
        timeline=[
            TimelineEvent(
                when="1871", what="Mira lit the lamp in the storm", source_urls=[WIKI_URL]
            )
        ],
        figures=["Mira"],
    )


def test_analysis_commits_to_an_angle_and_beats() -> None:
    agent = AnalysisAgent(QueueClient({"blueprint": [BLUEPRINT_ANSWER]}))
    blueprint = agent.analyze(make_dossier())
    assert isinstance(blueprint, StoryBlueprint)
    assert len(blueprint.beats) == 5
    assert blueprint.central_conflict


def test_analysis_rejects_claims_that_do_not_exist() -> None:
    rogue = dict(BLUEPRINT)
    rogue["beats"] = [
        {"purpose": "hook", "goal": "g", "emotional_target": "e", "claim_ids": ["c999"]},
        {"purpose": "setup", "goal": "g", "emotional_target": "e", "claim_ids": ["c000"]},
    ]
    agent = AnalysisAgent(QueueClient({"blueprint": [json.dumps(rogue)]}))
    with pytest.raises(ValueError, match="c999"):
        agent.analyze(make_dossier())


def test_story_writes_beats_with_known_claims() -> None:
    agent = StoryAgent(QueueClient({"write_script": [SCRIPT_ANSWER]}), max_beat_words=40)
    document = agent.write(StoryBlueprint.model_validate(BLUEPRINT), make_dossier())
    assert [beat.id for beat in document.beats] == [f"b00{i}" for i in range(1, 6)]
    assert document.beats[0].claim_ids == ["c002"]


def test_story_rejects_a_citation_of_an_unknown_claim() -> None:
    bad = dict(SCRIPT_BAD)
    bad["beats"] = [{**SCRIPT_BAD["beats"][0], "claim_ids": ["c999"]}]
    agent = StoryAgent(QueueClient({"write_script": [json.dumps(bad)]}))
    with pytest.raises(ValueError, match="c999"):
        agent.write(StoryBlueprint.model_validate(BLUEPRINT), make_dossier())


def test_story_rejects_a_beat_that_cannot_be_one_scene() -> None:
    bad = dict(SCRIPT_BAD)
    long_narration = " ".join(["word"] * 41)
    bad["beats"] = [{**SCRIPT_BAD["beats"][0], "narration": long_narration}]
    agent = StoryAgent(QueueClient({"write_script": [json.dumps(bad)]}), max_beat_words=40)
    with pytest.raises(ValueError, match="one scene"):
        agent.write(StoryBlueprint.model_validate(BLUEPRINT), make_dossier())


def test_storyboard_maps_every_beat_to_exactly_one_scene() -> None:
    agent = StoryboardAgent(
        QueueClient({"plan_scenes": [json.dumps({"scenes": STORYBOARD_SCENES})]})
    )
    document = _document()
    storyboard = agent.plan(document, StoryBlueprint.model_validate(BLUEPRINT))
    assert [scene.scene_id for scene in storyboard.scenes] == [f"s00{i}" for i in range(1, 6)]
    assert [scene.narration for scene in storyboard.scenes] == [
        beat.narration for beat in document.beats
    ]


def test_storyboard_rejects_a_scene_count_mismatch() -> None:
    agent = StoryboardAgent(
        QueueClient({"plan_scenes": [json.dumps({"scenes": STORYBOARD_SCENES[:3]})]})
    )
    with pytest.raises(ValueError, match="scenes for"):
        agent.plan(_document(), StoryBlueprint.model_validate(BLUEPRINT))


def test_storyboard_rejects_an_unknown_camera_move() -> None:
    scenes = [dict(STORYBOARD_SCENES[0])]
    scenes[0]["camera"] = "dolly_zoom_shake"
    agent = StoryboardAgent(QueueClient({"plan_scenes": [json.dumps({"scenes": scenes})]}))
    with pytest.raises(Exception):  # noqa: B017 - pydantic rejects the enum value
        agent.plan(_document(), StoryBlueprint.model_validate(BLUEPRINT))


def _document():
    from shortgen.studio.contracts import ScriptDocument

    return ScriptDocument.model_validate(SCRIPT_BAD)


def test_storyboard_revision_keeps_narration_verbatim() -> None:
    redone = {
        "scene_id": "s001",
        "beat_id": "b001",
        "narration": "whatever the model says",
        "image_prompt": "an unlit lighthouse on a cliff, storm clouds",
        "negative_prompt": "",
        "camera": "pan_left",
        "motion_prompt": "",
        "transition": "",
        "audio_cues": [],
        "continuity": "",
    }
    agent = StoryboardAgent(QueueClient({"revise_scenes": [json.dumps({"scenes": [redone]})]}))
    document = ScriptDocument.model_validate(SCRIPT_BAD)
    storyboard = Storyboard.model_validate({"scenes": STORYBOARD_SCENES})
    finding = Finding(
        id="f1-00",
        severity=Severity.MAJOR,
        dimension="visual_relevance",
        reason="the image does not show the narration",
        fix_instruction="re-plan",
        assigned_agent=AssignedAgent.STORYBOARD,
        scene_id="s001",
        target_kind=TargetKind.STORYBOARD,
    )
    replacement = agent.revise_scene(
        storyboard,
        [finding],
        {"s001": document.beats[0].narration},
    )
    assert len(replacement) == 1
    assert replacement[0].scene_id == "s001"
    assert replacement[0].narration == NARRATIONS["b001"]
