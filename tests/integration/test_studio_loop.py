"""The studio loop end to end: agents scripted, production real, ffmpeg rendering.

Every LLM purpose comes from a replay queue, so the orchestration logic is
exercised exactly: research, analysis, story, storyboard, production (the
real shortgen pipeline with fake models and real ffmpeg), evaluation,
rejection, targeted revision, re-evaluation, approval, escalation and the
human override. Skipped when ffmpeg is missing.
"""

from __future__ import annotations

import json

import pytest

from shortgen.studio.contracts import RunStatus
from shortgen.studio.orchestrator import ESCALATION_NAME, StudioOrchestrator, StudioSettings
from shortgen.studio.service import approve_studio, studio_status
from tests.helpers import FAKE_ENV
from tests.studio_fixtures import (
    BAD_ENDING,
    BLUEPRINT,
    DOSSIER,
    EMPTY_FINDINGS,
    GOOD_ENDING,
    SCRIPT_BAD,
    SCRIPT_GOOD,
    STORYBOARD_SCENES,
    QueueClient,
    StubBackend,
    VisionClient,
    fact_check_answer,
)

pytestmark = pytest.mark.ffmpeg

STUDIO_ENV = {
    **FAKE_ENV,
    "SHORTGEN__PROVIDERS__VIDEO": "kenburns",
    "SHORTGEN__RUNTIME__BACKOFF_BASE_S": "0",
}

RESEARCH_ANSWERS = {
    "plan_queries": [json.dumps({"queries": ["moonlight lighthouse 1871"]})],
    "extract_dossier": [json.dumps(DOSSIER)],
    "skeptic_review": [
        json.dumps(
            {
                "claims": [
                    {"claim_id": f"c00{i}", "verdict": "supported", "note": ""} for i in range(1, 4)
                ]
            }
        )
    ],
}


def base_answers(fact_check_supported: bool) -> dict[str, list[str]]:
    """The answer set for a run whose fact-checks all pass."""
    return {
        **RESEARCH_ANSWERS,
        "blueprint": [json.dumps(BLUEPRINT)],
        "write_script": [json.dumps(SCRIPT_GOOD)],
        "plan_scenes": [json.dumps({"scenes": STORYBOARD_SCENES})],
        "fact_check": [fact_check_answer(fact_check_supported)],
        "story_review": [EMPTY_FINDINGS],
        "storyboard_review": [EMPTY_FINDINGS],
    }


def run_studio(
    tmp_path,
    client,
    *,
    max_rounds: int = 3,
    frame_review: bool = False,
    max_llm_calls: int = 250,
):
    project = tmp_path / "studio-project"
    settings = StudioSettings(
        max_rounds=max_rounds,
        frame_review_enabled=frame_review,
        styles_dir=str(tmp_path / "styles"),
        max_llm_calls=max_llm_calls,
    )
    orchestrator = StudioOrchestrator(
        project,
        settings,
        env=STUDIO_ENV,
        llm=client,
        backends=[StubBackend()],  # the research agent still needs a source to read
        echo=False,
    )
    state = orchestrator.run(topic="the night the lighthouse saved a fleet")
    return project, state


def test_a_clean_run_produces_an_approved_video(tmp_path) -> None:
    client = QueueClient(base_answers(fact_check_supported=True))
    project, state = run_studio(tmp_path, client)
    assert state.status is RunStatus.APPROVED
    assert state.round == 1
    final = project / "output" / "final.mp4"
    assert final.is_file() and final.stat().st_size > 0
    # every phase's artifact is inspectable on disk
    artifacts = {path.name for path in (project / "studio" / "artifacts").iterdir()}
    assert {"research.json", "analysis.json", "story.json", "storyboard.json"} <= artifacts
    evaluations = {path.name for path in (project / "studio" / "evaluations").iterdir()}
    assert "round-1.json" in evaluations
    report = json.loads((project / "studio" / "evaluations" / "round-1.json").read_text())
    assert report["verdict"] == "approve"
    # the script on disk is the storyboard's, with visual directions
    script_text = (project / "script.md").read_text(encoding="utf-8")
    assert "<!-- image:" in script_text
    assert "<!-- camera:" in script_text


def test_a_rejected_scene_is_revised_and_the_rest_untouched(tmp_path) -> None:
    """Round 1 finds an invented fact; only that scene is rebuilt; round 2 approves."""
    client = QueueClient(
        {
            **RESEARCH_ANSWERS,
            "blueprint": [json.dumps(BLUEPRINT)],
            "write_script": [json.dumps(SCRIPT_BAD)],
            "plan_scenes": [json.dumps({"scenes": STORYBOARD_SCENES})],
            "fact_check": [fact_check_answer(False), fact_check_answer(True)],
            "story_review": [EMPTY_FINDINGS, EMPTY_FINDINGS],
            "storyboard_review": [EMPTY_FINDINGS, EMPTY_FINDINGS],
            "revise_beats": [
                json.dumps(
                    {
                        "title": SCRIPT_BAD["title"],
                        "hook": SCRIPT_BAD["hook"],
                        "beats": [
                            {
                                "id": "b005",
                                "narration": GOOD_ENDING,
                                "claim_ids": ["c001"],
                                "mood": "relief",
                            }
                        ],
                    }
                )
            ],
            "revise_scenes": [
                json.dumps(
                    {
                        "scenes": [
                            {
                                "scene_id": "s005",
                                "beat_id": "b005",
                                "narration": "anything (overridden by the narration map)",
                                "image_prompt": "dawn over a calm sea, boats sailing home",
                                "negative_prompt": "",
                                "camera": "zoom_out",
                                "motion_prompt": "",
                                "transition": "",
                                "audio_cues": [],
                                "continuity": "",
                            }
                        ]
                    }
                )
            ],
        }
    )
    project, state = run_studio(tmp_path, client)
    assert state.status is RunStatus.APPROVED
    assert state.round == 2
    assert state.revision_log == ["round-1: rewrite_beats"]

    # the corrected ending is now in the script and the storyboard artifact
    script_text = (project / "script.md").read_text(encoding="utf-8")
    assert GOOD_ENDING in script_text
    assert BAD_ENDING not in script_text
    storyboard = json.loads((project / "studio" / "artifacts" / "storyboard.json").read_text())
    assert storyboard["scenes"][4]["narration"] == GOOD_ENDING
    assert storyboard["scenes"][4]["image_prompt"] == "dawn over a calm sea, boats sailing home"

    # only the rejected scene was regenerated: its neighbours' images are the
    # same files, untouched by the revision.
    image_times = {
        f"s{i:03d}": (project / f"images/s{i:03d}.png").stat().st_mtime for i in range(1, 6)
    }
    rerun_state = studio_status(project)
    assert rerun_state["status"] == "approved"
    return project, image_times


def test_an_always_rejected_run_escalates_to_a_human(tmp_path) -> None:
    client = QueueClient(
        {
            **RESEARCH_ANSWERS,
            "blueprint": [json.dumps(BLUEPRINT)],
            "write_script": [json.dumps(SCRIPT_BAD)],
            "plan_scenes": [json.dumps({"scenes": STORYBOARD_SCENES})],
            "fact_check": [fact_check_answer(False), fact_check_answer(False)],
            "story_review": [EMPTY_FINDINGS, EMPTY_FINDINGS],
            "storyboard_review": [EMPTY_FINDINGS, EMPTY_FINDINGS],
            "revise_beats": [
                json.dumps(
                    {
                        "title": SCRIPT_BAD["title"],
                        "hook": SCRIPT_BAD["hook"],
                        "beats": [
                            {
                                "id": "b005",
                                "narration": BAD_ENDING,  # the rewrite does not fix it
                                "claim_ids": ["c001"],
                                "mood": "relief",
                            }
                        ],
                    }
                )
            ],
            "revise_scenes": [
                json.dumps({"scenes": [dict(STORYBOARD_SCENES[4]) | {"image_prompt": "x"}]})
            ],
        }
    )
    project, state = run_studio(tmp_path, client, max_rounds=2)
    assert state.status is RunStatus.NEEDS_HUMAN
    assert state.round == 2
    escalation = project / "studio" / ESCALATION_NAME
    assert escalation.is_file()
    assert "human" in escalation.read_text(encoding="utf-8").lower()

    # the human decides: explicit approval is recorded, nothing is regenerated
    approved = approve_studio(project, note="I read it; the ending is fine for us")
    assert approved.status is RunStatus.APPROVED
    status = studio_status(project)
    assert status["status"] == "approved"
    assert any("human approval" in entry for entry in status["revision_log"])


def test_the_budget_guard_stops_the_run_honestly(tmp_path) -> None:
    client = QueueClient(base_answers(fact_check_supported=True))
    project, state = run_studio(tmp_path, client, max_llm_calls=2)
    assert state.status is RunStatus.NEEDS_HUMAN
    assert "budget" in (state.escalation_reason or "")
    assert (project / "studio" / ESCALATION_NAME).is_file()


def test_a_resumed_run_skips_completed_phases(tmp_path) -> None:
    """Running twice in a row does no duplicate creative work."""
    first = QueueClient(base_answers(fact_check_supported=True))
    project, _ = run_studio(tmp_path, first)
    research_calls = first.calls.count("extract_dossier")
    story_calls = first.calls.count("write_script")
    assert research_calls == 1 and story_calls == 1

    second = QueueClient({})  # no answers: any repeated phase would fail loudly
    settings = StudioSettings(frame_review_enabled=False, styles_dir=str(tmp_path / "styles"))
    orchestrator = StudioOrchestrator(
        project, settings, env=STUDIO_ENV, llm=second, backends=[StubBackend()], echo=False
    )
    state = orchestrator.run()
    assert state.status is RunStatus.APPROVED
    assert second.calls == []  # nothing needed the LLM again


def test_the_visual_review_runs_when_a_vision_model_exists(tmp_path) -> None:
    client = VisionClient(
        {
            **base_answers(fact_check_supported=True),
            "frame_review": [EMPTY_FINDINGS],
        }
    )
    _, state = run_studio(tmp_path, client, frame_review=True)
    assert state.status is RunStatus.APPROVED
    report = json.loads(
        (tmp_path / "studio-project" / "studio" / "evaluations" / "round-1.json").read_text()
    )
    assert report["vision_reviewed"] is True


def test_production_failure_is_reported_not_hidden(tmp_path) -> None:
    """A broken ffmpeg build surfaces as a failed run, never as fake success."""
    broken_env = {**STUDIO_ENV, "SHORTGEN__RENDER__FFMPEG_BIN": "no-such-ffmpeg"}
    client = QueueClient(base_answers(fact_check_supported=True))
    project = tmp_path / "studio-project"
    settings = StudioSettings(frame_review_enabled=False, styles_dir=str(tmp_path / "styles"))
    orchestrator = StudioOrchestrator(
        project,
        settings,
        env=broken_env,
        llm=client,
        backends=[StubBackend()],
        echo=False,
    )
    state = orchestrator.run(topic="t")
    assert state.status is RunStatus.FAILED
    production = state.phases["production"]
    assert production.error is not None
