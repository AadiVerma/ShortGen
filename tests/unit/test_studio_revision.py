"""The Revision Agent: findings become the smallest safe repair plan."""

from __future__ import annotations

from shortgen.studio.contracts import (
    AssignedAgent,
    EvaluationReport,
    Finding,
    Severity,
    TargetKind,
)
from shortgen.studio.revision import RevisionAgent


def finding(
    severity=Severity.MAJOR, target=TargetKind.SCRIPT, scene="s002", agent=AssignedAgent.STORY
):
    return Finding(
        id="f1-01",
        severity=severity,
        target_kind=target,
        scene_id=scene,
        dimension="test",
        reason="r",
        fix_instruction="fix",
        assigned_agent=agent,
    )


def report(findings: list[Finding], round_number: int = 1) -> EvaluationReport:
    return EvaluationReport(
        round=round_number, subject="round deliverable", findings=findings, verdict="reject"
    )


def test_no_findings_means_no_plan() -> None:
    plan = RevisionAgent().route(report([]))
    assert plan.directives == []
    assert plan.regenerate_scene_ids == []


def test_story_findings_rewrite_only_the_named_beats() -> None:
    plan = RevisionAgent().route(report([finding(scene="s001"), finding(scene="s003")]))
    assert [d.action for d in plan.directives] == ["rewrite_beats"]
    assert plan.regenerate_scene_ids == ["s001", "s003"]


def test_storyboard_findings_replan_only_the_named_scenes() -> None:
    f = finding(target=TargetKind.STORYBOARD, agent=AssignedAgent.STORYBOARD, scene="s004")
    plan = RevisionAgent().route(report([f]))
    assert [d.action for d in plan.directives] == ["restoryboard_scene"]
    assert plan.regenerate_scene_ids == ["s004"]


def test_a_storyboard_finding_without_a_scene_escalates() -> None:
    f = finding(target=TargetKind.STORYBOARD, agent=AssignedAgent.STORYBOARD, scene=None)
    plan = RevisionAgent().route(report([f]))
    assert plan.escalate is True
    assert "human" in plan.escalation_reason.lower()


def test_rendered_output_findings_rebuild_those_scenes() -> None:
    f = finding(
        severity=Severity.CRITICAL,
        target=TargetKind.SCENE_IMAGE,
        agent=AssignedAgent.PRODUCTION,
        scene="s000",
    )
    plan = RevisionAgent().route(report([f]))
    assert [d.action for d in plan.directives] == ["regenerate_scenes"]
    assert plan.regenerate_scene_ids == ["s000"]


def test_a_research_finding_sends_everything_back_to_research() -> None:
    f = finding(target=TargetKind.RESEARCH, agent=AssignedAgent.RESEARCH, scene=None)
    plan = RevisionAgent().route(report([f]))
    assert [d.action for d in plan.directives] == ["re_research"]
    assert plan.regenerate_scene_ids == []  # the whole creative chain restarts instead


def test_mixed_findings_group_into_their_agents() -> None:
    plan = RevisionAgent().route(
        report(
            [
                finding(scene="s001", agent=AssignedAgent.STORY, target=TargetKind.SCRIPT),
                finding(
                    scene="s002",
                    agent=AssignedAgent.STORYBOARD,
                    target=TargetKind.STORYBOARD,
                ),
                finding(
                    severity=Severity.MINOR,
                    scene=None,
                    agent=AssignedAgent.PRODUCTION,
                    target=TargetKind.FINAL_VIDEO,
                ),
            ]
        )
    )
    assert [d.action for d in plan.directives] == [
        "rewrite_beats",
        "restoryboard_scene",
        "rerender_project",
    ]
    assert plan.regenerate_scene_ids == ["s001", "s002"]
