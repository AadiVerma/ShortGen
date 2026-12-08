"""The Independent Evaluator: inspect everything, approve nothing by friendship.

Three layers, in order:

1. **Technical inspection** (pure code, no LLM): does the video exist, is it
   the right shape and length, is every scene's audio/image/clip present, is
   the timeline continuous, are there black or frozen spans across the whole
   file, is the audio silent, do the subtitles exist. This layer can never be
   fooled by a chatty model.
2. **Text reviews** (LLM): fact-check every beat against the research claims;
   review the story against the blueprint; review the storyboard's visual
   relevance, continuity and consistency.
3. **Visual review** (vision LLM): sample frames across the timeline —
   representative frames of every scene plus the suspicious moments layer 1
   flagged — and judge relevance, artifacts, stray text and style consistency.
   When no vision model is configured this layer is *skipped and marked*, not
   faked: ``vision_reviewed`` stays False.

The verdict is mechanical: any critical finding rejects, otherwise the
overall score (findings subtract points) must clear the configured threshold.
The score can never rescue a critical error.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from shortgen.domain.models import AssetKind
from shortgen.domain.subtitles import Cue, CueSheet
from shortgen.pipeline.manifest import ManifestStore
from shortgen.pipeline.stage import StageName
from shortgen.pipeline.workspace import Workspace
from shortgen.studio.contracts import (
    AssignedAgent,
    CheckResult,
    EvaluationReport,
    Finding,
    ResearchDossier,
    ScriptDocument,
    Severity,
    StoryBlueprint,
    Storyboard,
    TargetKind,
    Verdict,
)
from shortgen.studio.events import EventLog, StudioReporter
from shortgen.studio.llm import LLMClient
from shortgen.studio.pipeline_probe import detect_events, frame_at, probe_video

log = logging.getLogger(__name__)

FRAMES_PER_SCENE = 3
MAX_FRAMES_TOTAL = 24


class EvaluationConfig(BaseModel):
    """Tunables for one evaluation pass; all come from configuration."""

    score_threshold: float = 75.0
    frames_per_scene: int = FRAMES_PER_SCENE
    max_frames_total: int = MAX_FRAMES_TOTAL
    duration_tolerance_s: float = 1.0
    min_scene_audio_s: float = 0.8
    require_captions: bool = True
    fact_check_enabled: bool = True
    frame_review_enabled: bool = True


@dataclass
class SceneSpan:
    """Where one scene lives on the final timeline."""

    scene_id: str
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class Evaluator:
    """The only judge. Independent of every producing agent by construction."""

    llm: LLMClient
    config: EvaluationConfig = field(default_factory=EvaluationConfig)
    reporter: StudioReporter | None = None
    event_log: EventLog | None = None

    def evaluate(
        self,
        project_dir: Path,
        dossier: ResearchDossier,
        blueprint: StoryBlueprint,
        document: ScriptDocument,
        storyboard: Storyboard,
        round_number: int,
        style_block: str = "",
    ) -> EvaluationReport:
        """One full pass over the current deliverable. Never raises on findings."""
        report = self.reporter or StudioReporter(echo=False)
        checks: list[CheckResult] = []
        findings: list[Finding] = []

        report.agent("evaluator", "layer 1: technical inspection of the project")
        spans = self._read_timeline(project_dir, storyboard)
        checks += self._technical_checks(project_dir, storyboard, spans)
        technical_events = detect_events(Workspace(project_dir).resolve("output/final.mp4"))
        checks += self._event_checks(technical_events)

        report.agent("evaluator", "layer 2: fact-check and story review")
        if self.config.fact_check_enabled:
            fact_findings = self._fact_check(document, dossier)
            findings += fact_findings
        findings += self._story_review(document, blueprint, style_block)
        findings += self._storyboard_review(storyboard, document, style_block)

        vision_reviewed = False
        if self.config.frame_review_enabled:
            report.agent("evaluator", "layer 3: visual review of sampled frames")
            frame_findings, vision_reviewed = self._frame_review(
                project_dir, storyboard, spans, technical_events, style_block
            )
            findings += frame_findings
        else:
            checks.append(
                CheckResult(name="frame_review", passed=True, detail="disabled by configuration")
            )

        report_findings = self._number(round_number, findings)
        score = self._score(report_findings)
        verdict = self._verdict(report_findings, score)
        for finding in report_findings:
            if self.event_log is not None:
                self.event_log.finding(
                    finding.severity.value,
                    finding.target_kind.value,
                    finding.scene_id,
                    finding.reason,
                )
        if self.event_log is not None:
            self.event_log.verdict(round_number, verdict.value, score, len(report_findings))
        report.agent(
            "evaluator",
            f"verdict: {verdict.value} (score {score:.0f}, "
            f"{len(report_findings)} findings, vision: {'yes' if vision_reviewed else 'no'})",
        )
        return EvaluationReport(
            round=round_number,
            subject="round deliverable",
            checks=checks,
            findings=report_findings,
            overall_score=score,
            verdict=verdict,
            vision_reviewed=vision_reviewed,
            notes="" if vision_reviewed else "visual review unavailable: no vision model",
        )

    # --- layer 1: technical --------------------------------------------------

    def _read_timeline(self, project_dir: Path, storyboard: Storyboard) -> list[SceneSpan]:
        """Each scene's place on the timeline, from its measured narration."""
        workspace = Workspace(project_dir)
        manifest = ManifestStore(workspace).load()
        spans: list[SceneSpan] = []
        cursor = 0.0
        for scene in storyboard.scenes:
            asset = manifest.asset(StageName.ALIGN.value, scene.scene_id, AssetKind.ALIGNMENT)
            alignment = json.loads(workspace.resolve(asset.path).read_text(encoding="utf-8"))
            duration = float(alignment.get("duration_s", 0.0))
            spans.append(SceneSpan(scene.scene_id, cursor, cursor + duration))
            cursor += duration
        return spans

    def _technical_checks(
        self, project_dir: Path, storyboard: Storyboard, spans: list[SceneSpan]
    ) -> list[CheckResult]:
        """Everything ffprobe and the filesystem can prove or disprove."""

        workspace = Workspace(project_dir)
        checks: list[CheckResult] = []
        final = workspace.resolve(Workspace.final_video)
        if not final.is_file():
            checks.append(CheckResult(name="final_video_exists", passed=False, detail=str(final)))
            return checks

        probe = probe_video(final)
        checks.append(
            CheckResult(
                name="final_video_probe",
                passed=probe.width > 0 and probe.duration_s > 0,
                detail=(
                    f"{probe.width}x{probe.height} @ {probe.fps:.1f}fps, "
                    f"{probe.duration_s:.1f}s, aspect {probe.aspect}"
                ),
            )
        )
        expected = spans[-1].end_s if spans else 0.0
        drift = abs(probe.duration_s - expected)
        checks.append(
            CheckResult(
                name="timeline_matches_audio",
                passed=drift <= self.config.duration_tolerance_s,
                detail=(
                    f"video is {probe.duration_s:.2f}s, narrated timeline is {expected:.2f}s "
                    f"({drift:.2f}s drift)"
                ),
            )
        )
        checks += self._scene_asset_checks(workspace, storyboard)
        checks += self._caption_checks(workspace, spans)
        return checks

    def _scene_asset_checks(
        self, workspace: Workspace, storyboard: Storyboard
    ) -> list[CheckResult]:
        """Every scene must have narration audio long enough and an image."""
        from shortgen.media import wav_duration

        checks: list[CheckResult] = []
        for scene in storyboard.scenes:
            audio = workspace.resolve(Workspace.audio(scene.scene_id))
            image = workspace.resolve(Workspace.image(scene.scene_id))
            if not audio.is_file():
                checks.append(
                    CheckResult(
                        name="scene_audio_exists",
                        passed=False,
                        scene_id=scene.scene_id,
                        detail=f"missing {audio.name}",
                    )
                )
                continue
            duration = wav_duration(audio)
            checks.append(
                CheckResult(
                    name="scene_audio_length",
                    passed=duration >= self.config.min_scene_audio_s,
                    scene_id=scene.scene_id,
                    detail=f"{duration:.2f}s of narration",
                )
            )
            checks.append(
                CheckResult(
                    name="scene_image_exists",
                    passed=image.is_file(),
                    scene_id=scene.scene_id,
                    detail=image.name if image.is_file() else f"missing {image.name}",
                )
            )
        return checks

    def _caption_checks(self, workspace: Workspace, spans: list[SceneSpan]) -> list[CheckResult]:
        """Captions must exist and cover the narration when they are required."""
        if not self.config.require_captions:
            return []
        cues_path = workspace.resolve(Workspace.subtitles_cues)
        if not cues_path.is_file():
            return [CheckResult(name="captions_exist", passed=False, detail="no captions file")]
        try:
            sheet = CueSheet.model_validate_json(cues_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            return [CheckResult(name="captions_exist", passed=False, detail=str(exc))]
        total = spans[-1].end_s if spans else sheet.duration_s
        covered = self._caption_coverage(sheet.cues, total_s=total)
        return [
            CheckResult(
                name="captions_cover_narration",
                passed=covered >= 0.9,
                detail=f"{covered:.0%} of the narrated timeline carries captions",
            )
        ]

    def _caption_coverage(self, cues: list[Cue], total_s: float) -> float:
        """Fraction of the timeline inside at least one caption cue."""
        if total_s <= 0:
            return 0.0
        covered = 0.0
        last = 0.0
        for cue in cues:
            start = max(cue.start, last)
            end = cue.end
            if end > start:
                covered += min(end, total_s) - start
                last = max(last, end)
        return min(1.0, covered / total_s)

    def _event_checks(self, events: dict[str, list[tuple[float, float]]]) -> list[CheckResult]:
        """Black or frozen spans are suspicious; report each as a failed check."""
        checks: list[CheckResult] = []
        for kind, spans in events.items():
            if not spans:
                checks.append(CheckResult(name=f"no_{kind}_spans", passed=True, detail="clean"))
                continue
            for start, end in spans:
                checks.append(
                    CheckResult(
                        name=f"{kind}_span_detected",
                        passed=False,
                        at_s=start,
                        detail=f"{kind} span {start:.1f}s-{end:.1f}s",
                    )
                )
        return checks

    # --- layer 2: text reviews ----------------------------------------------

    def _fact_check(self, document: ScriptDocument, dossier: ResearchDossier) -> list[Finding]:
        """Every beat's factual content, checked claim by claim. Invented = critical."""
        claims_by_id = {claim.id: claim for claim in dossier.claims}
        beats_payload = []
        for beat in document.beats:
            beats_payload.append(
                {
                    "beat_id": beat.id,
                    "narration": beat.narration,
                    "available_claims": {
                        claim_id: claims_by_id[claim_id].text
                        for claim_id in beat.claim_ids
                        if claim_id in claims_by_id
                    },
                }
            )
        response = self.llm.complete_json(
            FactCheckVerdicts,
            agent="evaluator",
            purpose="fact_check",
            system=FACT_CHECK_SYSTEM,
            user=json.dumps(beats_payload, ensure_ascii=False),
            temperature=0.1,
        )
        findings: list[Finding] = []
        for verdict in response.beats:
            for statement in verdict.statements:
                if statement.verdict == "unsupported":
                    findings.append(
                        Finding(
                            id="pending",
                            severity=Severity.CRITICAL,
                            target_kind=TargetKind.SCRIPT,
                            scene_id=_scene_for(verdict.beat_id),
                            dimension="factual_accuracy",
                            reason=(
                                f"the narration states '{statement.text}', which no research "
                                "claim supports"
                            ),
                            evidence=f"beat {verdict.beat_id}",
                            fix_instruction=(
                                f"rewrite beat {verdict.beat_id} so it only states supported "
                                "facts, or drop the sentence"
                            ),
                            assigned_agent=AssignedAgent.STORY,
                        )
                    )
        return findings

    def _story_review(
        self, document: ScriptDocument, blueprint: StoryBlueprint, style_block: str
    ) -> list[Finding]:
        """Storytelling quality against the blueprint: hook, arc, pacing, voice."""
        response = self.llm.complete_json(
            ReviewFindings,
            agent="evaluator",
            purpose="story_review",
            system=STORY_REVIEW_SYSTEM,
            user=json.dumps(
                {
                    "blueprint": blueprint.model_dump(mode="json"),
                    "script": {
                        "hook": document.hook,
                        "beats": [beat.model_dump(mode="json") for beat in document.beats],
                    },
                    **({"channel_style": style_block} if style_block else {}),
                },
                ensure_ascii=False,
            ),
            temperature=0.2,
        )
        return self._to_findings(response, TargetKind.SCRIPT, AssignedAgent.STORY)

    def _storyboard_review(
        self, storyboard: Storyboard, document: ScriptDocument, style_block: str
    ) -> list[Finding]:
        """Does every scene's plan illustrate its narration and keep continuity?"""
        beats_text = {f"b{i:03d}": beat.narration for i, beat in enumerate(document.beats)}
        response = self.llm.complete_json(
            ReviewFindings,
            agent="evaluator",
            purpose="storyboard_review",
            system=STORYBOARD_REVIEW_SYSTEM,
            user=json.dumps(
                {
                    "scenes": [scene.model_dump(mode="json") for scene in storyboard.scenes],
                    "beat_narrations": beats_text,
                    **({"channel_style": style_block} if style_block else {}),
                },
                ensure_ascii=False,
            ),
            temperature=0.2,
        )
        return self._to_findings(response, TargetKind.STORYBOARD, AssignedAgent.STORYBOARD)

    # --- layer 3: visual review ---------------------------------------------

    def _frame_review(
        self,
        project_dir: Path,
        storyboard: Storyboard,
        spans: list[SceneSpan],
        events: dict[str, list[tuple[float, float]]],
        style_block: str,
    ) -> tuple[list[Finding], bool]:
        """Sample frames per scene plus suspicious moments; judge them with vision.

        Returns findings and whether vision was actually available. Without
        vision support this returns ([], False) — an honest skip, not a pass.
        """
        if not self.llm.supports_vision:
            log.info("no vision model; frame review skipped")
            return [], False
        final = Workspace(project_dir).resolve(Workspace.final_video)
        samples = self._plan_samples(spans, events)
        images: list[str] = []
        labels: list[str] = []
        for sample in samples:
            frame = frame_at(final, sample.at_s)
            if frame:
                images.append(frame)
                labels.append(f"{sample.label} @ {sample.at_s:.1f}s")
            if len(images) >= self.config.max_frames_total:
                break
        if not images:
            return [], False
        scene_context = {
            scene.scene_id: {
                "narration": scene.narration,
                "should_show": scene.image_prompt,
                "start_s": next(
                    (span.start_s for span in spans if span.scene_id == scene.scene_id), None
                ),
            }
            for scene in storyboard.scenes
        }
        response = self.llm.complete_json(
            ReviewFindings,
            agent="evaluator",
            purpose="frame_review",
            system=FRAME_REVIEW_SYSTEM,
            user=json.dumps(
                {
                    "frames_in_order": labels,
                    "scene_context": scene_context,
                    **({"channel_style": style_block} if style_block else {}),
                },
                ensure_ascii=False,
            ),
            images_base64=images,
            temperature=0.2,
        )
        findings = self._to_findings(response, TargetKind.FINAL_VIDEO, AssignedAgent.STORYBOARD)
        return findings, True

    def _plan_samples(
        self, spans: list[SceneSpan], events: dict[str, list[tuple[float, float]]]
    ) -> list[FrameSample]:
        """Representative moments: mid-scene everywhere, plus flagged spans."""
        samples: list[FrameSample] = []
        for span in spans:
            samples.append(
                FrameSample(at_s=(span.start_s + span.end_s) / 2, label=f"scene {span.scene_id}")
            )
        for kind, event_spans in events.items():
            for start, end in event_spans:
                samples.append(FrameSample(at_s=(start + end) / 2, label=f"{kind} span"))
        return samples

    # --- aggregation ---------------------------------------------------------

    def _to_findings(
        self, response: ReviewFindings, target: TargetKind, owner: AssignedAgent
    ) -> list[Finding]:
        """Turn a review model's raw findings into contract objects."""
        findings: list[Finding] = []
        for raw in response.findings:
            findings.append(
                Finding(
                    id="pending",
                    severity=_enum_or(raw.severity or "minor", Severity, Severity.MINOR),
                    target_kind=_enum_or(raw.target or target.value, TargetKind, target),
                    scene_id=raw.scene_id or _scene_for(raw.beat_id or "") or None,
                    dimension=raw.dimension,
                    reason=raw.reason,
                    evidence=raw.evidence,
                    fix_instruction=raw.fix_instruction,
                    assigned_agent=owner,
                )
            )
        return findings

    def _number(self, round_number: int, findings: list[Finding]) -> list[Finding]:
        """Assign stable ids, f<round>-<n>."""
        return [
            finding.model_copy(update={"id": f"f{round_number}-{index:02d}"})
            for index, finding in enumerate(findings)
        ]

    def _score(self, findings: list[Finding]) -> float:
        """Start at 100 and subtract; the score is advisory, findings decide."""
        penalty = 0.0
        for finding in findings:
            penalty += {
                Severity.CRITICAL: 40.0,
                Severity.MAJOR: 12.0,
                Severity.MINOR: 4.0,
            }[finding.severity]
        return max(0.0, 100.0 - penalty)

    def _verdict(self, findings: list[Finding], score: float) -> Verdict:
        """Approve only when nothing critical remains and the score clears the bar."""
        if any(finding.is_critical for finding in findings):
            return Verdict.REJECT
        if score < self.config.score_threshold:
            return Verdict.REJECT
        return Verdict.APPROVE


class FrameSample:
    """One moment on the timeline to look at."""

    def __init__(self, at_s: float, label: str) -> None:
        self.at_s = at_s
        self.label = label


# --- response schemas ---------------------------------------------------------


class FactStatement(BaseModel):
    """One factual statement extracted from a beat.

    ``claim_id`` is null for unsupported statements: no claim covers them.
    """

    text: str
    verdict: str  # "supported" | "unsupported"
    claim_id: str | None = None


class FactBeatVerdict(BaseModel):
    """The fact-check verdict for one beat."""

    beat_id: str
    statements: list[FactStatement]


class FactCheckVerdicts(BaseModel):
    """All beats' fact-check verdicts."""

    beats: list[FactBeatVerdict]


class RawFinding(BaseModel):
    """One finding as a review returns it, before it becomes a contract object."""

    severity: str  # critical | major | minor
    target: str | None = None  # script | storyboard | final_video | scene_image | ...
    beat_id: str | None = None
    scene_id: str | None = None
    dimension: str
    reason: str
    evidence: str = ""
    fix_instruction: str


class ReviewFindings(BaseModel):
    """A review's complete output."""

    findings: list[RawFinding]


# --- prompts -------------------------------------------------------------------

FACT_CHECK_SYSTEM = (
    "You are a hostile fact-checker. For each beat you get the narration and the claims "
    "(with their exact texts) the writer was allowed to use. Extract every factual "
    "statement in the narration and judge it: 'supported' only if it is stated in one of "
    "the available claims (paraphrase is fine, numbers/names/dates must match); anything "
    "beyond the claims — an invented name, date, number, quote or causal claim — is "
    "'unsupported'. Pure framing, questions and emotion are not factual statements; do "
    "not extract them. In 'text' quote at most 10 words of the statement, never the "
    "whole narration. Output every beat of the input, in order, until the list is "
    "complete."
)

STORY_REVIEW_SYSTEM = (
    "You are a demanding story editor for short documentary videos. Review the script "
    "against its blueprint: does the hook earn attention in the first two seconds? does "
    "each beat do its job and hit its emotional target? is the arc coherent, is pacing "
    "tight, is the ending a landing and not a fade-out? Report only concrete, fixable "
    "problems, each with severity, dimension, reason and a precise fix instruction. If "
    "the script is strong, return an empty findings list — do not invent problems."
)

STORYBOARD_REVIEW_SYSTEM = (
    "You are a storyboard supervisor. For each scene check: does the image prompt show "
    "what the narration talks about (visual relevance)? is the camera move sensible for "
    "the content? does the continuity note connect with the previous scene? is anything "
    "visually impossible or off-tone? Report only concrete, fixable problems with "
    "scene_id set. If the storyboard is sound, return an empty findings list."
)

FRAME_REVIEW_SYSTEM = (
    "You are a visual QC inspector looking at frames sampled from a finished video. You "
    "get each frame's timestamp and the context of the scene it belongs to (its "
    "narration and what it should show). For each frame judge: does the image match the "
    "scene's subject? any visible artifacts, warped faces/hands, gibberish text or "
    "watermarks? any style break against the other frames? is a caption visible when "
    "expected? Report only concrete problems; set scene_id from the frame's context "
    "when known. If everything looks right, return an empty findings list."
)


def _scene_for(beat_id: str) -> str | None:
    """b003 -> s003; anything else stays None."""
    if beat_id.startswith("b") and beat_id[1:].isdigit():
        return f"s{beat_id[1:]}"
    return None


def _enum_or(value: str, enum_type: type, default: Any) -> Any:
    """Parse an enum value from a model answer; unknown means default, not crash.

    The pydantic contract re-validates whatever lands in a Finding, so ``Any``
    here stays honest at the boundary.
    """
    try:
        return enum_type(value)
    except ValueError:
        return default
