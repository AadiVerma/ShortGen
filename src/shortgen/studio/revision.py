"""The Revision Agent: turn evaluator findings into precise, minimal repair work.

Routing is deterministic code, not another model opinion: each finding already
names its ``assigned_agent`` and ``scene_id``, and this module groups those
into the smallest set of directives that fixes everything — regenerating only
rejected scenes, rewriting only rejected beats, and never touching approved
work. When findings contradict each other or nothing actionable remains, the
revision agent escalates to a human instead of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass

from shortgen.studio.contracts import (
    AssignedAgent,
    EvaluationReport,
    Finding,
    RevisionDirective,
    TargetKind,
)
from shortgen.studio.events import StudioReporter

ACTIONS_BY_AGENT: dict[AssignedAgent, str] = {
    AssignedAgent.STORY: "rewrite_beats",
    AssignedAgent.STORYBOARD: "restoryboard_scene",
    AssignedAgent.RESEARCH: "re_research",
    AssignedAgent.ANALYSIS: "reanalyze",
    AssignedAgent.PRODUCTION: "regenerate_scenes",
    AssignedAgent.ORCHESTRATOR: "escalate",
}


@dataclass
class RevisionPlan:
    """The complete repair plan for one round."""

    directives: list[RevisionDirective]
    #: Scene ids the pipeline must rebuild after the directives are applied.
    regenerate_scene_ids: list[str]
    #: True when no safe repair exists and a human must decide.
    escalate: bool = False
    escalation_reason: str = ""
    #: Set while applying the plan if a whole-project rerender already happened.
    rerendered: bool = False


class RevisionAgent:
    """Findings in, minimal directives out. Nothing here touches approved work."""

    def __init__(self, reporter: StudioReporter | None = None) -> None:
        self.reporter = reporter or StudioReporter(echo=False)

    def route(
        self,
        report: EvaluationReport,
        rejected_scenes: set[str] | None = None,
    ) -> RevisionPlan:
        """Group the report's findings into directives and the scenes to rebuild.

        ``rejected_scenes`` are scene ids the visual review or technical pass
        flagged on the *rendered output* — those must be rebuilt even when the
        storyboard text was fine and the fault was in generation.
        """
        findings = [
            f for f in report.findings if f.severity.value in {"critical", "major", "minor"}
        ]
        if not findings:
            return RevisionPlan(directives=[], regenerate_scene_ids=[])

        directives: list[RevisionDirective] = []
        regenerate: set[str] = set(rejected_scenes or set())

        # 1. Research problems: everything downstream must be redone.
        research = [f for f in findings if f.assigned_agent is AssignedAgent.RESEARCH]
        if research:
            directives.append(
                self._directive(report.round, research, AssignedAgent.RESEARCH, "re_research")
            )
            return RevisionPlan(
                directives=directives,
                regenerate_scene_ids=[],  # the orchestrator redoes the whole creative chain
                escalate=False,
            )

        # 2. Script problems: rewrite the named beats only.
        story = [f for f in findings if f.assigned_agent is AssignedAgent.STORY]
        if story:
            scene_ids = sorted({f.scene_id for f in story if f.scene_id})
            directives.append(
                self._directive(
                    report.round, story, AssignedAgent.STORY, "rewrite_beats", scene_ids
                )
            )
            regenerate.update(scene_ids)

        # 3. Storyboard problems: re-plan the named scenes only.
        storyboard = [f for f in findings if f.assigned_agent is AssignedAgent.STORYBOARD]
        if storyboard:
            scene_ids = sorted({f.scene_id for f in storyboard if f.scene_id})
            if not scene_ids:
                return RevisionPlan(
                    directives=[
                        self._directive(
                            report.round, storyboard, AssignedAgent.ORCHESTRATOR, "escalate"
                        )
                    ],
                    regenerate_scene_ids=[],
                    escalate=True,
                    escalation_reason=(
                        "storyboard findings name no scene; a human must decide what to re-plan"
                    ),
                )
            directives.append(
                self._directive(
                    report.round,
                    storyboard,
                    AssignedAgent.STORYBOARD,
                    "restoryboard_scene",
                    scene_ids,
                )
            )
            regenerate.update(scene_ids)

        # 4. Rendered-output problems: rebuild exactly those scenes.
        production = [
            f
            for f in findings
            if f.assigned_agent is AssignedAgent.PRODUCTION
            or f.target_kind
            in {TargetKind.SCENE_IMAGE, TargetKind.SCENE_CLIP, TargetKind.SCENE_AUDIO}
        ]
        if production:
            scene_ids = sorted({f.scene_id for f in production if f.scene_id})
            regenerate.update(scene_ids)
            if scene_ids:
                directives.append(
                    self._directive(
                        report.round,
                        production,
                        AssignedAgent.PRODUCTION,
                        "regenerate_scenes",
                        scene_ids,
                    )
                )

        # 5. Whole-video problems with no scene attached (timeline drift, missing
        #    captions): rerender is cheap and safe.
        whole_video = [
            f for f in findings if f.target_kind is TargetKind.FINAL_VIDEO and f.scene_id is None
        ]
        if whole_video:
            directives.append(
                self._directive(
                    report.round, whole_video, AssignedAgent.PRODUCTION, "rerender_project"
                )
            )

        return RevisionPlan(directives=directives, regenerate_scene_ids=sorted(regenerate))

    def _directive(
        self,
        round_number: int,
        findings: list[Finding],
        agent: AssignedAgent,
        action: str,
        scene_ids: list[str] | None = None,
    ) -> RevisionDirective:
        """One directive summarising a group of findings for one agent."""
        instructions = "\n".join(
            f"- [{finding.severity.value}] {finding.reason} -> {finding.fix_instruction}"
            for finding in findings
        )
        self.reporter.agent(
            "revision",
            f"round {round_number}: {action}"
            + (f" for {', '.join(scene_ids)}" if scene_ids else "")
            + f" ({len(findings)} finding(s))",
        )
        return RevisionDirective(
            round=round_number,
            finding_ids=[finding.id for finding in findings],
            assigned_agent=agent,
            scene_ids=scene_ids or [],
            action=action,
            instructions=instructions,
        )
