"""The studio's data contracts: what every agent hands to the next.

Like :mod:`shortgen.domain.models`, these are deliberately dumb: validation
only, no behaviour that needs a model or a filesystem. They serialise into the
project's ``studio/`` directory as JSON, so every intermediate product can be
inspected, diffed and resumed after a restart.

Two rules shape the whole design:

- **The evaluator is independent.** Its verdicts (:class:`Finding`,
  :class:`EvaluationReport`) are produced by a different agent than the work
  they judge, and a single ``critical`` finding rejects the work no matter
  what the overall score says.
- **Research never invents.** A :class:`Claim` without at least one source is
  invalid, and the validator refuses it.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from shortgen.domain.models import CameraMove, FrozenModel, StrictModel


def utc_now() -> datetime:
    """The current UTC time; one place so records are consistent."""
    return datetime.now(UTC)


class Severity(StrEnum):
    """How badly a finding blocks approval.

    ``critical`` means factually wrong, incoherent or unwatchable: one such
    finding rejects the work regardless of the overall score.
    """

    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"


class TargetKind(StrEnum):
    """What a finding or a revision directive points at."""

    RESEARCH = "research"
    BLUEPRINT = "blueprint"
    SCRIPT = "script"
    STORYBOARD = "storyboard"
    SCENE_IMAGE = "scene_image"
    SCENE_CLIP = "scene_clip"
    SCENE_AUDIO = "scene_audio"
    SUBTITLES = "subtitles"
    FINAL_VIDEO = "final_video"
    PROJECT_CONFIG = "project_config"


class AssignedAgent(StrEnum):
    """Which agent a revision directive is routed to."""

    RESEARCH = "research"
    ANALYSIS = "analysis"
    STORY = "story"
    STORYBOARD = "storyboard"
    PRODUCTION = "production"  # the shortgen pipeline: speech, image, video, render
    ORCHESTRATOR = "orchestrator"  # only the human can decide


class Confidence(StrEnum):
    """How strongly the sources back a claim."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


# --- Research ----------------------------------------------------------------


class SourceRef(FrozenModel):
    """One retrieved source, kept so every claim can be traced."""

    url: str
    title: str
    publisher: str = ""
    retrieved_at: datetime = Field(default_factory=utc_now)
    #: Short verbatim excerpts used by fact-checking; keep them small.
    excerpts: list[str] = Field(default_factory=list)


class Claim(FrozenModel):
    """One factual statement the story may rely on, with its sources.

    A claim with no sources cannot exist: the validator raises, so research
    can never quietly turn an invention into a fact.
    """

    id: str = Field(pattern=r"^c\d{3,}$")
    text: str = Field(min_length=1)
    source_urls: list[str] = Field(default_factory=list)
    confidence: Confidence = Confidence.MEDIUM
    #: Set when sources disagree; see :class:`ResearchDossier.conflicts`.
    disputed: bool = False

    @model_validator(mode="after")
    def _sourced(self) -> Self:
        if not self.source_urls:
            raise ValueError(f"claim {self.id} has no sources; research must never invent")
        return self


class TimelineEvent(FrozenModel):
    """One dated event on the story's timeline."""

    when: str  # ISO date, a year, or an honest range like "c. 1847"
    what: str
    source_urls: list[str] = Field(min_length=1)


class ResearchDossier(FrozenModel):
    """Everything the research agent established about the topic.

    This is the only thing downstream agents may treat as true. Anything not
    in here must not appear in the story as fact.
    """

    topic: str
    queries: list[str] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    timeline: list[TimelineEvent] = Field(default_factory=list)
    #: People worth naming in the story, each grounded in a claim.
    figures: list[str] = Field(default_factory=list)
    #: Where sources disagree, stated as "what" vs "but" with both sources.
    conflicts: list[str] = Field(default_factory=list)
    #: What could not be established, so the story agent avoids it.
    open_questions: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


# --- Analysis ----------------------------------------------------------------


class BeatIntent(FrozenModel):
    """What one act of the story must accomplish for the viewer."""

    purpose: str  # "hook", "setup", "rising", "turn", "climax", "resolution", ...
    goal: str
    emotional_target: str  # "curiosity", "dread", "wonder", ...
    claim_ids: list[str] = Field(default_factory=list)


class StoryBlueprint(FrozenModel):
    """The structured story plan the analysis agent produces.

    It decides what the story is *about* before anyone writes a word: the
    angle, the conflict, the arc, and which research claims carry it.
    """

    topic: str
    angle: str  # the specific story within the topic
    logline: str
    why_watch: str
    central_conflict: str
    stakes: str
    beats: list[BeatIntent] = Field(min_length=2)
    #: Claims the story must not contradict, and should use.
    load_bearing_claims: list[str] = Field(default_factory=list)
    #: Anything the blueprint demands that research could not establish.
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


# --- Story -------------------------------------------------------------------


class ScriptBeat(FrozenModel):
    """One narrated paragraph of the script: exactly one scene later on."""

    id: str = Field(pattern=r"^b\d{3,}$")
    narration: str = Field(min_length=1)
    #: Claims this narration relies on, for the fact-checker.
    claim_ids: list[str] = Field(default_factory=list)
    mood: str = ""


class ScriptDocument(FrozenModel):
    """The complete narration, beat by beat, with its research links."""

    title: str
    hook: str  # the first beat's job, written out for review
    beats: list[ScriptBeat] = Field(min_length=1)
    closing_note: str = ""
    created_at: datetime = Field(default_factory=utc_now)

    @property
    def word_count(self) -> int:
        """Total narrated words."""
        return sum(len(beat.narration.split()) for beat in self.beats)


# --- Storyboard ----------------------------------------------------------------


class ScenePlan(FrozenModel):
    """One scene of the storyboard: what is said, shown, heard and how it moves.

    ``scene_id`` matches shortgen's scene ids (``s000``...) one-to-one with
    :attr:`ScriptDocument.beats`.
    """

    scene_id: str = Field(pattern=r"^s\d{3,}$")
    beat_id: str = Field(pattern=r"^b\d{3,}$")
    narration: str = Field(min_length=1)
    image_prompt: str = Field(min_length=1)
    negative_prompt: str = ""
    camera: CameraMove = CameraMove.STATIC
    motion_prompt: str = ""
    #: How this scene hands over to the next ("cut on motion", "fade to black").
    transition: str = ""
    #: Non-voice audio this scene needs ("low drone", "rain on glass").
    audio_cues: list[str] = Field(default_factory=list)
    #: Expected visual continuity with the previous scene.
    continuity: str = ""


class Storyboard(FrozenModel):
    """The full scene plan, in order, ready for the scene builder."""

    scenes: list[ScenePlan] = Field(min_length=1)
    style_name: str = ""
    created_at: datetime = Field(default_factory=utc_now)


# --- Evaluation --------------------------------------------------------------


class Verdict(StrEnum):
    """The evaluator's decision for one round."""

    APPROVE = "approve"
    REJECT = "reject"


class CheckResult(FrozenModel):
    """The outcome of one evaluation check."""

    name: str
    passed: bool
    detail: str = ""
    #: Scene or timestamp the detail refers to, when it has one.
    scene_id: str | None = None
    at_s: float | None = None


class Finding(FrozenModel):
    """One concrete, actionable problem the evaluator found.

    A finding is only useful if it says exactly where, why, and what to do;
    the revision agent routes it using those three things.
    """

    id: str  # f<round>-<n>
    severity: Severity
    target_kind: TargetKind
    scene_id: str | None = None
    #: Where in the final video, in seconds, when the finding is about the timeline.
    at_s: float | None = None
    dimension: str  # "factual_accuracy", "visual_relevance", "pacing", ...
    reason: str
    evidence: str = ""
    fix_instruction: str
    assigned_agent: AssignedAgent

    @property
    def is_critical(self) -> bool:
        """Whether this finding alone blocks approval."""
        return self.severity is Severity.CRITICAL


class EvaluationReport(FrozenModel):
    """One full evaluation pass over the work of a round.

    ``verdict`` is ``reject`` when any finding is critical or the score is
    below the configured threshold, so a high score can never hide a critical
    factual or visual error.
    """

    round: int
    subject: str  # what was evaluated: "round deliverable"
    checks: list[CheckResult] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    #: 0-100; advisory only, findings decide the verdict.
    overall_score: float = Field(default=0.0, ge=0, le=100)
    verdict: Verdict = Verdict.REJECT
    #: False when no vision model was available; never pretended.
    vision_reviewed: bool = False
    notes: str = ""
    evaluated_at: datetime = Field(default_factory=utc_now)

    @property
    def critical_findings(self) -> list[Finding]:
        """Findings that block approval by themselves."""
        return [finding for finding in self.findings if finding.is_critical]


class RevisionDirective(FrozenModel):
    """What the revision agent decided must happen for one group of findings."""

    round: int
    finding_ids: list[str] = Field(min_length=1)
    assigned_agent: AssignedAgent
    scene_ids: list[str] = Field(default_factory=list)
    action: str  # "re_research", "rewrite_beats", "restoryboard_scene", "regenerate_scenes", ...
    instructions: str
    #: Set only for actions that change the script or storyboard.
    replacement_beats: list[ScriptBeat] = Field(default_factory=list)
    replacement_scenes: list[ScenePlan] = Field(default_factory=list)


# --- Orchestration state -----------------------------------------------------


class PhaseName(StrEnum):
    """The studio's production phases, in execution order."""

    RESEARCH = "research"
    ANALYSIS = "analysis"
    STORY = "story"
    STORYBOARD = "storyboard"
    PRODUCTION = "production"
    EVALUATION = "evaluation"
    REVISION = "revision"


class PhaseStatus(StrEnum):
    """Lifecycle of one phase within a run."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class RunStatus(StrEnum):
    """Where the whole run stands; terminal values end the run."""

    RUNNING = "running"
    APPROVED = "approved"
    NEEDS_HUMAN = "needs_human"
    FAILED = "failed"


class PhaseRecord(StrictModel):
    """One phase's state in the run, persisted for resumability."""

    name: PhaseName
    status: PhaseStatus = PhaseStatus.PENDING
    attempts: int = 0
    artifact: str | None = None  # project-relative path of the phase's JSON output
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class BudgetUsage(StrictModel):
    """What the run has spent so far, counted honestly."""

    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    search_calls: int = 0
    started_at: datetime = Field(default_factory=utc_now)


class StudioState(StrictModel):
    """The persisted state of one studio run inside its project directory.

    Everything the orchestrator needs to resume after a restart is here; the
    heavy artifacts live beside it in ``studio/`` as separate JSON files.
    """

    schema_version: int = 1
    project_dir: str
    topic: str | None = None
    script_file: str | None = None  # project-relative, when run from a script
    style_name: str = ""
    status: RunStatus = RunStatus.RUNNING
    phases: dict[str, PhaseRecord] = Field(default_factory=dict)
    round: int = 0  # evaluation/revision round counter
    latest_evaluation: str | None = None  # project-relative path
    evaluation_history: list[str] = Field(default_factory=list)
    revision_log: list[str] = Field(default_factory=list)
    budget: BudgetUsage = Field(default_factory=BudgetUsage)
    escalation_reason: str | None = None
    updated_at: datetime = Field(default_factory=utc_now)

    def phase(self, name: PhaseName) -> PhaseRecord:
        """The record of one phase, created pending on first touch."""
        if name.value not in self.phases:
            self.phases[name.value] = PhaseRecord(name=name)
        return self.phases[name.value]
